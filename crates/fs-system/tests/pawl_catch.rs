//! The catch (`frankensim-rc-1109-root-3gc12.13.1`, O2b and O3b): a platform that falls on a rail
//! is caught by a pawl on a ladder of tooth plates, from generic elements, against hand
//! calculations; and the same platform hung on a rope, cut loose by a latch that frees the rope.
//!
//! The constants and the hand plan are `otis/plan.rs`, which fs-runtime's `elevator` test shares
//! against the same catch written as a `.fsim` (O4f2). Every part is a box of the A36 card
//! (`steel-a36-onlinemetals-reference`), its mass and the pawl's inertia formed from the box as
//! the lowering forms them. The platform (`M = 1.951 kg`) slides down a rail whose shoes press it
//! with `N = 5 N` (a `Slider` with the Katsivardi 2025 card's `mu_s = 0.371`, `mu_k = 0.195`,
//! measured at that `N` only) under its weight, so it falls at `a = g - mu_k N / M`. A pawl turns
//! about a pivot on the platform, its centre of mass at the pivot, pushed out by a leaf spring
//! (rest at turn 0) from its retracted turn 0.6 rad to a stop at 0.3 rad, where its tip is
//! straight below the pivot: a strut. The stop is a heel against a face parallel to the rail, so
//! its gap does not depend on the fall. Four thin tooth plates, each a bounded `PoseGap` under a
//! lossy Hertz contact, stand beside the tip's path. Each Hertz law is `K = (4/3) E* sqrt(R*)`
//! from the card at a declared tip radius, with a loss from a declared restitution: modelling
//! choices, no source. Every heat port joins one heat capacity.
//!
//! Hand calculations: the swing `theta(t) = 0.6 cos(omega t)` gives the steps at which the tip
//! enters the plates' span and the heel meets the stop; the fall gives the plate the tip is above
//! at entry (it passes under the first, behind its band) and the step of contact; the impact's
//! first integral `M v dv/d delta = M a - K delta^1.5 (1 + chi v)`, integrated in `delta`
//! (fourth-order Runge-Kutta, checked against the closed form at `a = 0`), gives the deepest
//! penetration, the peak load on the pawl and the plate's heat at the arrest. Until the catch the
//! platform falls at `a`; up to the arrest the rail's heat is `mu_k N` times the fall; at the
//! arrest the stores of every node and the heat sum to nothing.
//!
//! The rope (O3b) is tied to the pawl 5 mm beside the pivot, on the retracted side, and runs up to
//! a fitting held by a latch (an open mechanical `IdealSwitch`). It holds the platform's weight,
//! and its torque holds the pawl on a retract stop (a second heel) against the leaf. It is a
//! lossless one-sided linear spring on a `PoseGap`, `K = E A / L`: `E` = 8.1e6 psi, AISI's rated
//! modulus of 8x19 fibre-core elevator rope as US 4,887,422 quotes it (the area it is on is not
//! stated there), on the metallic area `0.357 d^2` of a 3 mm rope (PFEIFER, 6x19M-FC, whose
//! smallest size it is), both the rope card's; the fitting is an A36 box of the rope's mass. The
//! length, 1.05 m, is chosen so that every event of the cut is at least 0.1 of a step from a
//! step's end at both step lengths, as asserted. The platform hangs
//! at rest for 32 steps; then a scheduled event closes the latch, which frees the fitting. The
//! release to the rope's slack is the same laws by RK4 at a hundredth of a step, the platform held
//! until the first step whose mean rope force puts the rail's load past `mu_s N`, as the `Slider`
//! decides; from the slack, the swing and the fall above start from the release's state. The
//! patent's toggles are assembly edits: without the leaf, or without the pawl (the rope tied to
//! the platform), no plate closes and the platform falls at `a` from the slack past the plates.
//!
//! No claim: the pawl's centre of mass is at its pivot (no coupled mass matrix), the tip has no
//! friction, the plates have no flanks or backs as faces, one pawl. The rope is vertical, its mass
//! is lumped in the fitting (no waves), the cut takes no time and the falling fitting meets
//! nothing (it stays above the platform through the arrest, asserted); the drum is O4.

#[path = "otis/hand.rs"]
mod hand;
#[path = "otis/plan.rs"]
mod plan;

use hand::{Edits, catch};
use plan::{
    CUT_S, DEPTH_M, DT_S, EVENTS, RETRACT, RETRACTED, ROPE, ROPE_M, plan, release, second_order,
};

#[test]
fn a_falling_platform_is_caught_by_the_plate_the_hand_calculation_names() {
    let plan = plan([0.0, RETRACTED, 0.0, 0.0, 0.0]);
    let falls = Edits {
        rope: false,
        leaf: true,
        pawl: true,
    };
    let runs = [DT_S, DT_S / 2.0].map(|dt| (dt, catch(&plan, dt, falls)));
    for (dt, run) in &runs {
        let at = |t: f64| Some((t / dt).ceil() as usize);
        let mut events = [None; EVENTS];
        (events[0], events[1], events[2]) = (Some(1), at(plan.entry_s), at(plan.stop_s));
        events[3 + plan.plate] = at(plan.contact_s);
        assert_eq!(
            run.events, events,
            "dt {dt}: break-away, entry, stop and each plate's contact"
        );
        assert!(
            run.deepest_m <= DEPTH_M / 4.0,
            "dt {dt}: {} m",
            run.deepest_m
        );
        assert!(
            run.travel_m <= DEPTH_M / 100.0,
            "dt {dt}: {} m",
            run.travel_m
        );
    }
    let (at_dt, at_half) = (&runs[0].1, &runs[1].1);
    second_order([(&plan, at_dt), (&plan, at_half)]);
    println!(
        "plate {} closes at step {:?} (t_c / dt = {:.3}); deepest {:.3e} m and longest tip move \
         {:.3e} m in a step, against a band {DEPTH_M:e} m deep",
        plan.plate,
        at_dt.events[3 + plan.plate],
        plan.contact_s / DT_S,
        at_dt.deepest_m,
        at_dt.travel_m,
    );
}

#[test]
fn a_platform_cut_loose_from_its_rope_is_caught_where_the_release_and_the_fall_put_it() {
    let hung = Edits {
        rope: true,
        leaf: true,
        pawl: true,
    };
    let releases = [DT_S, DT_S / 2.0].map(release);
    // Both runs slide from the same instant (the break at `dt / 2` is in the first half of the
    // break at `dt`), so the two references are one up to their RK4 error.
    assert_eq!(2 * releases[0].step - 1, releases[1].step);
    let plans = releases.each_ref().map(|release| plan(release.end));
    let mut runs = Vec::new();
    for ((dt, release), plan) in [DT_S, DT_S / 2.0].into_iter().zip(&releases).zip(&plans) {
        // Each event is at least 0.1 of a step from a step's end.
        let (step, edge) = (release.step, release.fraction.min(1.0 - release.fraction));
        println!("dt {dt:e}: the break-away in step {step}, {edge:.3} of a step from either end");
        assert!(edge >= 0.1, "dt {dt}: the break at {edge}");
        let held = (CUT_S / dt) as usize;
        let at = |t: f64| {
            let (steps, into) = (t / dt, (t / dt).fract());
            println!("dt {dt:e}: an event {steps:.3} steps after the cut");
            assert!(into.min(1.0 - into) >= 0.1, "dt {dt}: {steps} steps");
            Some(held + steps.ceil() as usize)
        };
        let mut events = [None; EVENTS];
        events[0] = Some(held + release.step);
        (events[1], events[2]) = (at(plan.entry_s), at(plan.stop_s));
        events[3 + plan.plate] = at(plan.contact_s);
        (events[RETRACT], events[ROPE]) = (at(release.leave_s), at(release.slack_s));
        let run = catch(plan, dt, hung);
        // Before the cut nothing moves: the platform and the fitting within the solve's 1e-12
        // m/s, and the pawl not at all; the rail makes no heat.
        let moved = run.held[0].max(run.held[1]);
        assert!(moved <= 1.0e-12, "dt {dt}: {:?}", run.held);
        assert_eq!(run.held[2..], [0.0; 2], "dt {dt}");
        assert_eq!(run.events, events, "dt {dt}");
        assert!(run.deepest_m <= DEPTH_M / 4.0 && run.travel_m <= DEPTH_M / 100.0);
        // The fitting falls faster than the platform, and is above it at the arrest.
        let gain_m = run.gain_m;
        println!("dt {dt:e}: the fitting fell {gain_m:.6e} m further than the platform");
        assert!(gain_m > 0.0 && gain_m < ROPE_M[1]);
        runs.push(run);
    }
    second_order([(&plans[0], &runs[0]), (&plans[1], &runs[1])]);
    let no_leaf = Edits {
        leaf: false,
        ..hung
    };
    let no_pawl = Edits {
        pawl: false,
        ..no_leaf
    };
    for edits in [no_leaf, no_pawl] {
        let run = catch(&plans[0], DT_S, edits);
        let none = run.events[1..RETRACT].iter().all(Option::is_none);
        assert!(none && run.events[ROPE].is_some(), "{:?}", run.events);
    }
}
