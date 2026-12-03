//! O3b's catch built by hand from generic elements, shared by fs-system's `pawl_catch` and
//! fs-runtime's `elevator` test (`#[path]`, beside `plan.rs`), which runs it beside the same
//! catch lowered from a `.fsim`.

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_dcontact::Obstacle;
use fs_dcontact::component::{ContactInterface, ContactSolve, ContactState};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_ports::PortKind;
use fs_system::elements::{
    Force, HeatCapacity, IdealSwitch, Mass, Motion, Pose, PoseGap, Slider, Slip, SourceAccount,
    Spring, Waveform,
};
use fs_system::{Ledger, NodeId, SolveConfig, System, SystemBuilder};

use crate::plan::{
    ARM_M, CUT_S, DEPTH_M, FIRST_M, G_M_S2, HEEL_M, INNER_M, LEAF_N_M_RAD, LEVER_M, MASS_KG, MU_K,
    MU_S, NORMAL_N, OUTER_M, PAWL_KG_M2, PITCH_M, Plan, RETRACT, RETRACTED, ROPE, Run, STOP_LAW,
    STRUT, TEETH, TOOTH_LAW, hertz, hung, tip, top_m, vertex,
};

pub const SOLVE: ContactSolve = ContactSolve {
    max_iterations: 100,
    maximum_force_n: 1.0e6,
    maximum_penetration_m: 1.0e-3,
    force_absolute_tolerance_n: 1.0e-9,
    force_relative_tolerance: 1.0e-12,
};

pub fn with_cx<T>(f: impl FnOnce(&Cx<'_>) -> T) -> T {
    let gate = CancelGate::new_clock_free();
    let pool = ArenaPool::new(ArenaConfig::default());
    pool.scope(|arena| {
        let key = StreamKey {
            seed: 7,
            kernel_id: 8,
            tile: 9,
            iteration: 10,
        };
        f(&Cx::new(
            &gate,
            arena,
            key,
            Budget::INFINITE,
            ExecMode::Deterministic,
        ))
    })
}

pub fn contact(name: &str, alpha: f64, [stiffness, loss]: [f64; 2]) -> ContactInterface {
    let law = Obstacle::new(
        vec![-1.0],
        1,
        1,
        vec![0.0],
        vec![1.0],
        stiffness,
        alpha,
        name.into(),
    );
    let law = law.unwrap().with_internal_loss(loss).unwrap();
    ContactInterface::new(law, SOLVE).unwrap()
}

/// The assembly's edits: the rope and its cut, the leaf, the pawl with its stops.
#[derive(Clone, Copy)]
pub struct Edits {
    pub rope: bool,
    pub leaf: bool,
    pub pawl: bool,
}

/// The sealed catch and its nodes: the gaps (with the pawl the heel's first, then the plates',
/// the retract stop's and the rope's) with their event slots and contacts, the shapes of the
/// gaps and the pose they start at. The platform's and the fitting's coordinates are `up` times
/// their rise, the fitting's from `lift_m`: by hand `1` from 0, lowered (falls) `-1`.
pub struct Catch {
    pub system: System,
    pub bodies: [NodeId; 2],
    pub fitting: Option<NodeId>,
    pub nodes: Vec<(usize, NodeId, NodeId)>,
    pub shapes: Vec<PoseGap>,
    pub start: Pose,
    pub up: f64,
    pub lift_m: f64,
}

/// The gaps: with the pawl the heel's and the plates', with the rope too the retract stop's;
/// with the rope, last, the rope's from its tie to its face at `face_m`.
pub fn shapes(edits: Edits, face_m: f64) -> Vec<PoseGap> {
    let (sin, cos) = STRUT.sin_cos();
    let carried = |point, face, normal| PoseGap::new([0.0; 2], [0.0, -1.0], point, face, normal);
    let mut shapes = Vec::new();
    if edits.pawl {
        shapes.push(carried([HEEL_M * sin, HEEL_M * cos], [0.0; 2], [-1.0, 0.0]).unwrap());
        for k in 0..TEETH {
            let plate = carried([-ARM_M * sin, -ARM_M * cos], [0.0, top_m(k)], [0.0, 1.0]).unwrap();
            shapes.push(plate.bounded([-INNER_M, OUTER_M], DEPTH_M).unwrap());
        }
    }
    let (sin, cos) = RETRACTED.sin_cos();
    if edits.pawl && edits.rope {
        shapes.push(carried([HEEL_M * sin, HEEL_M * cos], [0.0; 2], [1.0, 0.0]).unwrap());
    }
    if edits.rope {
        let tie = [LEVER_M * cos, -LEVER_M * sin];
        shapes.push(carried(tie, [0.0, face_m], [0.0, 1.0]).unwrap());
    }
    shapes
}

/// The rope's far end: the fitting under its weight, held by the latch until the cut frees it.
pub fn hang(b: &mut SystemBuilder, fitting_kg: f64, rope: NodeId, rest: Motion) -> NodeId {
    let p = |b: &SystemBuilder, node, name| b.port(node, name).unwrap();
    let body = b.add_with_tangent("fitting", Mass::new(fitting_kg).unwrap(), rest);
    let weight = Force::new(Waveform::constant(-fitting_kg * G_M_S2).unwrap());
    let weight = b.add_with_tangent("fitting weight", weight, SourceAccount::default());
    let latch = IdealSwitch::in_domain(PortKind::MechanicalForceVelocity).unwrap();
    let latch = b.add_on_line("latch", latch, ()).unwrap();
    let (body, weight) = (body.unwrap(), weight.unwrap());
    let held = [p(b, weight, "p"), p(b, latch, "p"), p(b, rope, "b")];
    b.common_flow(p(b, body, "p"), &held).unwrap();
    let cut = |time: f64, _: f64, out: &mut [f64]| out[0] = f64::from(time >= CUT_S);
    b.scheduled_boundary(p(b, latch, "closed"), Box::new(cut), vec![CUT_S])
        .unwrap();
    body
}

pub fn assemble(edits: Edits) -> Catch {
    let rotational = PortKind::RotationalTorqueAngularVelocity;
    let rest = Motion {
        position_m: 0.0,
        velocity_m_s: 0.0,
    };
    let [stiffness, fitting_kg, theta, face_m] = hung(edits.leaf);
    // The platform's velocity is up, and what is joined to it receives minus it: the pose's `s`
    // is the fall, along an axis that points down. The turn is the leaf's extension.
    let start = Pose {
        s_m: 0.0,
        theta_rad: if edits.rope { theta } else { RETRACTED },
    };
    let shapes = shapes(edits, face_m);
    let mut b = SystemBuilder::new();
    let body = Mass::new(MASS_KG).unwrap();
    let platform = b.add_with_tangent("platform", body, rest).unwrap();
    let weight = Force::new(Waveform::constant(-MASS_KG * G_M_S2).unwrap());
    let gravity = b
        .add_with_tangent("gravity", weight, SourceAccount::default())
        .unwrap();
    let shoes = Slider::new(NORMAL_N, MU_S, MU_K).unwrap();
    let rail = b.add_on_line("rail", shoes, Slip::stuck()).unwrap();
    let inertia = Mass::in_domain(rotational, PAWL_KG_M2).unwrap();
    let (pawl, leaf) = (edits.pawl, edits.leaf && edits.pawl);
    let pawl = pawl.then(|| b.add_with_tangent("pawl", inertia, rest).unwrap());
    let spring = Spring::in_domain(rotational, LEAF_N_M_RAD, 0.0).unwrap();
    let leaf = leaf.then(|| b.add_with_tangent("leaf", spring, start.theta_rad).unwrap());
    let capacity = HeatCapacity::new(1.0e3).unwrap();
    let sink = b.add_with_tangent("sink", capacity, 300.0).unwrap();
    let mut nodes = Vec::new();
    let first = if edits.pawl { 2 } else { ROPE };
    for (i, shape) in shapes.iter().enumerate() {
        let law = match first + i {
            ROPE => contact("rope", 1.0, [stiffness, 0.0]),
            2 | RETRACT => contact("face", 1.5, hertz(STOP_LAW)),
            _ => contact("face", 1.5, hertz(TOOTH_LAW)),
        };
        let closure = ContactState::at(-shape.gap_m(&start));
        let gap = b.add_with_tangent(&format!("gap {i}"), shape.clone(), start);
        let touch = b.add_on_line(&format!("contact {i}"), law, closure);
        nodes.push((first + i, gap.unwrap(), touch.unwrap()));
    }
    let p = |b: &SystemBuilder, node, name| b.port(node, name).unwrap();
    let still = || Box::new(|_: f64, _: f64, v: &mut [f64]| v[0] = 0.0);
    let mut fall = vec![p(&b, gravity, "p"), p(&b, rail, "a")];
    let mut turn: Vec<_> = leaf.iter().map(|&leaf| p(&b, leaf, "a")).collect();
    let mut heat = vec![p(&b, rail, "heat")];
    let mut fitting = None;
    for &(slot, gap, touch) in &nodes {
        fall.push(p(&b, gap, "s"));
        turn.push(p(&b, gap, "theta"));
        b.bond(p(&b, touch, "a"), p(&b, gap, "gap")).unwrap();
        if slot == ROPE {
            fitting = Some(hang(&mut b, fitting_kg, touch, rest));
        } else {
            heat.push(p(&b, touch, "heat"));
            b.boundary(p(&b, touch, "b"), still()).unwrap();
        }
    }
    b.common_flow(p(&b, platform, "p"), &fall).unwrap();
    if let Some(pawl) = pawl {
        b.common_flow(p(&b, pawl, "p"), &turn).unwrap();
    } else {
        // Without the pawl the rope is tied to the platform where its tie was.
        for port in turn {
            b.boundary(port, still()).unwrap();
        }
    }
    b.boundary(p(&b, rail, "b"), still()).unwrap();
    if let Some(leaf) = leaf {
        b.boundary(p(&b, leaf, "b"), still()).unwrap();
    }
    b.common_effort(p(&b, sink, "heat"), &heat).unwrap();
    let mut system = b.seal().unwrap();
    for &port in &heat {
        system.guess(port, &[300.0]);
    }
    // At one step of the impact at `dt / 2` the default solve leaves the sink's heat rate 6.7e-13
    // W open at 25 iterations and at 100, so each unknown is allowed 1e-12 in its own unit.
    if edits.rope {
        system.set_config(SolveConfig {
            absolute_tolerance: 1.0e-12,
            ..SolveConfig::default()
        });
    }
    Catch {
        system,
        bodies: [platform, rail],
        fitting,
        nodes,
        shapes,
        start,
        up: 1.0,
        lift_m: 0.0,
    }
}

pub fn catch(plan: &Plan, dt: f64, edits: Edits) -> Run {
    watch(assemble(edits), plan, dt, edits)
}

/// Steps a catch, hand-built or lowered, against the plan.
pub fn watch(caught: Catch, plan: &Plan, dt: f64, edits: Edits) -> Run {
    let Catch {
        mut system,
        bodies: [platform, rail],
        fitting,
        nodes,
        shapes,
        start,
        up,
        lift_m,
    } = caught;
    let caught = 3 + plan.plate;
    let held = if edits.rope { (CUT_S / dt) as u32 } else { 0 };
    // The rounding each step adds to a closure and to the gap evaluated at the pose, of the size
    // of the gap's terms; and to the kernel's energy, of the size of the energy moved.
    let scale_m = top_m(TEETH - 1).abs() + 2.0 * ARM_M + OUTER_M;
    let energy_j = MASS_KG * G_M_S2 * scale_m + 0.5 * LEAF_N_M_RAD * RETRACTED * RETRACTED;
    // A run with no catch ends when the tip is past the last plate's band.
    let past_m = FIRST_M + PITCH_M * (TEETH - 1) as f64 + DEPTH_M;
    let mut run = Run::default();
    let (mut closures, mut loads, mut arrest) = (Vec::new(), Vec::new(), None);
    // From the step that ends with the rope slack (from the start, with none) the platform's
    // velocity drops by `a dt` a step.
    let mut free = (!edits.rope).then_some((0.0, 0.0));
    let mut last = tip(start.theta_rad);
    with_cx(|cx| {
        for k in 1..=held + (4.0 * plan.contact_s / dt) as u32 {
            system.step(dt, cx).unwrap();
            let t = f64::from(k) * dt;
            let ledger = system.ledger();
            let account = |node: NodeId| &ledger.nodes[node.index()];
            let rounding = |size: f64, count: u32| 16.0 * f64::EPSILON * size * f64::from(count);
            let pose = *system.state::<Pose>(nodes[0].1).unwrap();
            // The fitting's height and velocity, up.
            let lift = fitting.map_or([0.0; 2], |body| {
                let motion = system.state::<Motion>(body).unwrap();
                [up * (motion.position_m - lift_m), up * motion.velocity_m_s]
            });
            if edits.pawl {
                let [x, y] = tip(pose.theta_rad);
                let here = [x, y - pose.s_m];
                let moved_m = (here[0] - last[0]).hypot(here[1] - last[1]);
                (run.travel_m, last) = (run.travel_m.max(moved_m), here);
                if x <= INNER_M {
                    run.events[1].get_or_insert(k as usize);
                }
            }
            for (&(slot, gap, touch), shape) in nodes.iter().zip(&shapes) {
                let own = system.state::<Pose>(gap).unwrap();
                let closure_m = system.state::<ContactState>(touch).unwrap().closure_m;
                // The rope's closure is its gap's less the fitting's fall.
                let far_m = if slot == ROPE { lift[0] } else { 0.0 };
                let off = closure_m + shape.gap_m(own) - far_m;
                assert!(off.abs() <= rounding(scale_m, k + 1), "{k} {slot}: {off}");
                if (closure_m > 0.0) == (shape.gap_m(&start) >= 0.0) {
                    run.events[slot].get_or_insert(k as usize);
                }
            }
            if !system.state::<Slip>(rail).unwrap().is_stuck() {
                run.events[0].get_or_insert(k as usize);
            }
            let v = up * system.state::<Motion>(platform).unwrap().velocity_m_s;
            let rail_j = account(rail).dissipated_j.value();
            if k <= held {
                let turned = (pose.theta_rad - start.theta_rad).abs();
                let moved = [v.abs(), lift[1].abs(), turned, rail_j.abs()];
                run.held = std::array::from_fn(|i| run.held[i].max(moved[i]));
            }
            if free.is_none() && run.events[ROPE].is_some() {
                free = Some((t, v));
            }
            if run.events[caught].is_none() {
                if let Some((from_s, from_m_s)) = free.filter(|&(from_s, _)| t > from_s) {
                    let off = v - from_m_s + plan.accel_m_s2 * (t - from_s);
                    let allowed = rounding(plan.accel_m_s2 * t, k);
                    assert!(off.abs() <= allowed, "step {k}: falls {off}");
                }
            } else {
                let plate = system
                    .state::<ContactState>(nodes[1 + plan.plate].2)
                    .unwrap();
                closures.push(plate.closure_m);
                loads.push(plate.reaction_n);
            }
            if arrest.is_none() && run.events[caught].is_some() && v >= 0.0 {
                (arrest, run.arrest) = (Some(k), Some(k as usize));
                arrested(ledger, dt, k, energy_j);
                run.impact[2] = account(nodes[1 + plan.plate].2).dissipated_j.value();
                run.gain_m = -lift[0] - pose.s_m;
            } else if arrest.is_none() && run.events[0].is_some() {
                let off = rail_j - MU_K * NORMAL_N * pose.s_m;
                let allowed = rounding(MU_K * NORMAL_N * pose.s_m, k);
                assert!(off.abs() <= allowed, "step {k}: rail heat {off} J off");
            }
            if arrest.is_some_and(|step| k > step + 1) || pose.s_m > past_m {
                break;
            }
        }
    });
    if arrest.is_none() {
        return run;
    }
    run.deepest_m = closures.iter().copied().fold(0.0, f64::max);
    run.impact[0] = vertex(&closures);
    run.impact[1] = vertex(&loads);
    run
}

/// At the arrest the stores of every node and the heat (in a node, or sent to a sink) sum to
/// nothing, to the rounding of the energy moved; each node's account is printed.
pub fn arrested(ledger: &Ledger, dt: f64, k: u32, energy_j: f64) {
    let stored: f64 = ledger.nodes.iter().map(|n| n.stored_change_j.value()).sum();
    let total = stored + ledger.sinks.iter().map(|s| s.heat_j.value()).sum::<f64>();
    let allowed = 64.0 * f64::EPSILON * energy_j * f64::from(k);
    assert!(
        total.abs() <= allowed,
        "at the arrest: {total} J of {allowed}"
    );
    println!("dt {dt:e}, arrest at step {k}: stored change, heat [J]; sum {total:.3e}");
    for node in &ledger.nodes {
        let stored = node.stored_change_j.value();
        let heat = node.dissipated_j.value();
        println!("  {}: {stored:.6e}, {heat:.6e}", node.name);
    }
}
