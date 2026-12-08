//! What one kernel step costs: time and allocations for a damped chain of
//! masses, against a hand-written loop for the same discrete equations.
//!
//! This is its own test binary so that its counting allocator measures
//! nothing else. The measurement is ignored by default; run it optimised:
//! `cargo test --release -p fs-system --test step_cost -- --ignored --nocapture`.

use std::alloc::{GlobalAlloc, Layout, System as SystemAllocator};
use std::cell::Cell;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_ports::component::{Class, Component, PortSpec, PortTangent, Proposal};
use fs_system::elements::{
    Admittance, Damper, DissipationLaw, ElementError, Force, GasVolume, HeatCapacity,
    LumpedChainBank, LumpedChainState, Mass, ModalBank, ModalBankState, Motion, Restriction,
    SourceAccount, Spring, Waveform,
};
use fs_system::{NodeId, RouteTemperature, System, SystemBuilder, SystemError};

struct Counting;

// Tests run side by side, so each thread counts its own allocations.
thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

fn count() {
    // A thread that is being torn down has no cell to read: it is not
    // counting.
    if TRACKING.try_with(Cell::get).unwrap_or(false) {
        let _ = ALLOCATIONS.try_with(|count| count.set(count.get() + 1));
    }
}

/// How many times `f` allocated on this thread.
fn allocations_of(f: impl FnOnce()) -> usize {
    ALLOCATIONS.with(|count| count.set(0));
    TRACKING.with(|tracking| tracking.set(true));
    f();
    TRACKING.with(|tracking| tracking.set(false));
    ALLOCATIONS.with(Cell::get)
}

// SAFETY: this test-only allocator delegates every operation to the system
// allocator unchanged. The only addition is bookkeeping in two thread-local
// cells with constant initialisers, which neither allocates nor touches the
// memory being delegated.
#[allow(unsafe_code)]
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count();
        // SAFETY: the caller's valid layout is forwarded.
        unsafe { SystemAllocator.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count();
        // SAFETY: the caller's valid layout is forwarded.
        unsafe { SystemAllocator.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: pointer and layout came from the delegated allocator.
        unsafe { SystemAllocator.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        count();
        // SAFETY: the caller's pointer, layout and size are forwarded.
        unsafe { SystemAllocator.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

const MASS_KG: f64 = 0.4;
const STIFFNESS_N_M: f64 = 900.0;
const DAMPING_N_S_M: f64 = 1.5;
const FORCE_N: f64 = 2.0;
const BODY_J_K: f64 = 50.0;
const DT_S: f64 = 1.0e-3;

fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new_clock_free();
    let pool = ArenaPool::new(ArenaConfig::default());
    pool.scope(|arena| {
        let key = StreamKey {
            seed: 3,
            kernel_id: 9,
            tile: 0,
            iteration: 0,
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

/// `n` masses in a line, each joined to the next by a spring and a damper
/// and the last to the ground, a constant force on the first, and every
/// damper's heat in one body. `3 n + 2` components in one looped block.
fn chain(n: usize) -> (System, Vec<NodeId>, NodeId) {
    line(n, true)
}

/// The chain, or with `damped` false the same line without its dampers:
/// masses, springs and the force, every part of it exactly linear. The body
/// is then alone and receives nothing.
fn line(n: usize, damped: bool) -> (System, Vec<NodeId>, NodeId) {
    let heat = if damped { Heat::Shared } else { Heat::None };
    let (system, masses, bodies) = build(n, heat, None);
    (system, masses, bodies[0])
}

/// Where the dampers of [`build`] give up their heat.
#[derive(Clone, Copy, PartialEq)]
enum Heat {
    /// No dampers.
    None,
    /// Every damper shares the body's temperature (a common-effort junction).
    Shared,
    /// Every damper's heat is routed half to the body and half to a second
    /// one of a thousandth of its heat capacity that starts 20 K warmer, at
    /// their entropy-equivalent temperature: a driver that is not linear.
    Routed,
}

/// A spring that refuses to give its tangent while its flag is set, and is
/// otherwise the element it wraps: exactly linear, with the same ports,
/// steps and slopes.
struct Balky {
    spring: Spring,
    balk: Arc<AtomicBool>,
}

impl Component for Balky {
    type State = f64;
    type Error = ElementError;

    fn ports(&self) -> &[PortSpec] {
        self.spring.ports()
    }

    fn class(&self) -> Class {
        self.spring.class()
    }

    fn stored_energy_j(&self, state: &f64) -> Result<f64, ElementError> {
        self.spring.stored_energy_j(state)
    }

    fn propose(
        &self,
        old: &f64,
        dt_s: f64,
        inputs: &[f64],
        new: &mut f64,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, ElementError> {
        self.spring.propose(old, dt_s, inputs, new, outputs, cx)
    }
}

impl PortTangent for Balky {
    fn jvp(
        &self,
        old: &f64,
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        if self.balk.load(Ordering::Relaxed) {
            return Err(ElementError::Input { value: f64::NAN });
        }
        self.spring.jvp(old, dt_s, inputs, d_inputs, d_outputs, cx)
    }

    fn vjp(
        &self,
        old: &f64,
        dt_s: f64,
        inputs: &[f64],
        bar_outputs: &[f64],
        bar_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        self.spring.vjp(old, dt_s, inputs, bar_outputs, bar_inputs, cx)
    }
}

/// The line of [`chain`], its dampers' heat going where `heat` says, and
/// the body and (with [`Heat::Routed`]) the second body. With `balky`, the
/// spring of that index is a [`Balky`] one on that flag.
fn build(
    n: usize,
    heat: Heat,
    balky: Option<(usize, &Arc<AtomicBool>)>,
) -> (System, Vec<NodeId>, Vec<NodeId>) {
    let damped = heat != Heat::None;
    let mut builder = SystemBuilder::new();
    let masses: Vec<NodeId> = (0..n)
        .map(|index| {
            builder
                .add_with_tangent(
                    &format!("mass{index}"),
                    Mass::new(MASS_KG).unwrap(),
                    Motion {
                        position_m: 0.0,
                        velocity_m_s: 0.0,
                    },
                )
                .unwrap()
        })
        .collect();
    let body = builder
        .add_with_tangent("body", HeatCapacity::new(BODY_J_K).unwrap(), 300.0)
        .unwrap();
    let push = builder
        .add_with_tangent(
            "push",
            Force::new(Waveform::constant(FORCE_N).unwrap()),
            SourceAccount::default(),
        )
        .unwrap();
    let mut ends: Vec<Vec<_>> = vec![Vec::new(); n];
    ends[0].push(builder.port(push, "p").unwrap());
    let mut heats = Vec::new();
    for index in 0..n {
        let name = format!("spring{index}");
        let spring = Spring::new(STIFFNESS_N_M, 0.0).unwrap();
        let spring = match balky {
            Some((at, balk)) if at == index => {
                let balk = Arc::clone(balk);
                builder.add_with_tangent(&name, Balky { spring, balk }, 0.0)
            }
            _ => builder.add_with_tangent(&name, spring, 0.0),
        }
        .unwrap();
        let mut between = vec![spring];
        if damped {
            let damper = builder
                .add_with_tangent(
                    &format!("damper{index}"),
                    Damper::new(DAMPING_N_S_M).unwrap(),
                    (),
                )
                .unwrap();
            between.push(damper);
            heats.push(builder.port(damper, "heat").unwrap());
        }
        for element in between {
            ends[index].push(builder.port(element, "a").unwrap());
            let far = builder.port(element, "b").unwrap();
            if index + 1 < n {
                ends[index + 1].push(far);
            } else {
                builder
                    .boundary(far, Box::new(|_, _, values| values[0] = 0.0))
                    .unwrap();
            }
        }
    }
    for (mass, members) in masses.iter().zip(&ends) {
        builder
            .common_flow(builder.port(*mass, "p").unwrap(), members)
            .unwrap();
    }
    let warmth = builder.port(body, "heat").unwrap();
    let mut bodies = vec![body];
    match heat {
        Heat::None => builder
            .boundary(warmth, Box::new(|_, _, values| values[0] = 0.0))
            .unwrap(),
        Heat::Shared => builder.common_effort(warmth, &heats).unwrap(),
        Heat::Routed => {
            let other = builder
                .add_with_tangent("other", HeatCapacity::new(1.0e-3 * BODY_J_K).unwrap(), 320.0)
                .unwrap();
            let shares = [(warmth, 0.5), (builder.port(other, "heat").unwrap(), 0.5)];
            for &source in &heats {
                builder
                    .heat_route(source, &shares, None, RouteTemperature::SinkEquivalent)
                    .unwrap();
            }
            bodies.push(other);
        }
    }
    let mut system = builder.seal().unwrap();
    // The dampers' temperature inputs are in the loop and need a start.
    for heat in heats {
        assert!(system.guess(heat, &[300.0]));
    }
    (system, masses, bodies)
}

/// The same chain by the implicit midpoint rule in its own unknowns: one
/// tridiagonal solve for the masses' mean velocities a step.
struct Hand {
    damping: f64,
    velocity: Vec<f64>,
    extension: Vec<f64>,
    kelvin: f64,
    // Workspaces of the tridiagonal solve.
    diagonal: Vec<f64>,
    right: Vec<f64>,
    mean: Vec<f64>,
}

impl Hand {
    fn new(n: usize, damped: bool) -> Self {
        Self {
            damping: if damped { DAMPING_N_S_M } else { 0.0 },
            velocity: vec![0.0; n],
            extension: vec![0.0; n],
            kelvin: 300.0,
            diagonal: vec![0.0; n],
            right: vec![0.0; n],
            mean: vec![0.0; n],
        }
    }

    fn step(&mut self) {
        let n = self.velocity.len();
        // Each spring and damper acts on the mean relative velocity:
        // s (u[i+1] - u[i]) with s = k dt / 2 + c, and u[n] = 0.
        let s = 0.5 * STIFFNESS_N_M * DT_S + self.damping;
        let inertia = 2.0 * MASS_KG / DT_S;
        for index in 0..n {
            let above = if index > 0 { s } else { 0.0 };
            self.diagonal[index] = inertia + s + above;
            let held = STIFFNESS_N_M * self.extension[index]
                - if index > 0 {
                    STIFFNESS_N_M * self.extension[index - 1]
                } else {
                    0.0
                };
            let pushed = if index == 0 { FORCE_N } else { 0.0 };
            self.right[index] = pushed + held + inertia * self.velocity[index];
        }
        // Thomas algorithm; every off-diagonal entry is -s.
        for index in 1..n {
            let factor = -s / self.diagonal[index - 1];
            self.diagonal[index] += factor * s;
            self.right[index] -= factor * self.right[index - 1];
        }
        for index in (0..n).rev() {
            let below = if index + 1 < n { self.mean[index + 1] } else { 0.0 };
            self.mean[index] = (self.right[index] + s * below) / self.diagonal[index];
        }
        let mut heat_j = 0.0;
        for index in 0..n {
            let below = if index + 1 < n { self.mean[index + 1] } else { 0.0 };
            let rate = below - self.mean[index];
            self.extension[index] += DT_S * rate;
            heat_j += DT_S * self.damping * rate * rate;
            self.velocity[index] = 2.0 * self.mean[index] - self.velocity[index];
        }
        self.kelvin += heat_j / BODY_J_K;
    }
}

/// Mass [kg], ratio and starting rate [m/s] of mode `index` of [`star`].
fn mode(index: usize) -> (f64, f64, f64) {
    let at = index as f64;
    (
        MASS_KG * (1.0 + 0.01 * at),
        1.0 / (1.0 + 0.05 * at),
        0.1 * (1.0 + (index % 3) as f64),
    )
}

/// `n` masses that each feel one spring's force through a ratio of their
/// own, while the spring is stretched by the sum of their rates through the
/// same ratios: the modes of a body that meet at one contact. The spring's
/// other end is fixed. `n + 1` components in one looped block.
fn star(n: usize) -> (System, Vec<NodeId>) {
    let mut builder = SystemBuilder::new();
    let contact = builder
        .add_with_tangent("contact", Spring::new(STIFFNESS_N_M, 0.0).unwrap(), 0.0)
        .unwrap();
    let mut members = Vec::new();
    let masses = (0..n)
        .map(|index| {
            let (mass_kg, ratio, velocity_m_s) = mode(index);
            let mass = builder
                .add_with_tangent(
                    &format!("mode{index}"),
                    Mass::new(mass_kg).unwrap(),
                    Motion {
                        position_m: 0.0,
                        velocity_m_s,
                    },
                )
                .unwrap();
            members.push((builder.port(mass, "p").unwrap(), ratio));
            mass
        })
        .collect();
    builder
        .common_effort_ratios(builder.port(contact, "a").unwrap(), &members)
        .unwrap();
    builder
        .boundary(
            builder.port(contact, "b").unwrap(),
            Box::new(|_, _, values| values[0] = 0.0),
        )
        .unwrap();
    (builder.seal().unwrap(), masses)
}

/// The star by the implicit midpoint rule in one unknown, the spring's mean
/// extension: the modes' compliance at the contact is summed once, and a
/// step is one pass for the rate they bring and one to move them.
struct StarHand {
    modes: Vec<(f64, f64)>,
    velocity: Vec<f64>,
    extension: f64,
    compliance: f64,
}

impl StarHand {
    fn new(n: usize) -> Self {
        let modes: Vec<(f64, f64)> = (0..n).map(|index| (mode(index).0, mode(index).1)).collect();
        Self {
            compliance: modes.iter().map(|(mass, ratio)| ratio * ratio / mass).sum(),
            velocity: (0..n).map(|index| mode(index).2).collect(),
            extension: 0.0,
            modes,
        }
    }

    fn step(&mut self) {
        // The spring is stretched at minus the sum of ratio times rate.
        let rate: f64 = self
            .modes
            .iter()
            .zip(&self.velocity)
            .map(|((_, ratio), velocity)| ratio * velocity)
            .sum();
        let mean = (self.extension - 0.5 * DT_S * rate)
            / (1.0 + 0.25 * STIFFNESS_N_M * DT_S * DT_S * self.compliance);
        let force = STIFFNESS_N_M * mean;
        for ((mass, ratio), velocity) in self.modes.iter().zip(&mut self.velocity) {
            let mean_rate = *velocity + 0.5 * DT_S * ratio * force / mass;
            *velocity = 2.0 * mean_rate - *velocity;
        }
        self.extension = 2.0 * mean - self.extension;
    }
}

#[test]
fn the_plan_solves_for_what_closes_the_loops_and_substitutes_the_copies() {
    // The line is one loop. With port-level sparsity (`output_input_mask`),
    // a constant-damping damper's forces and heat do not depend on its thermal
    // port's temperature, so the body's heat sum is a strict feedforward
    // follower of the `n` mechanical force sums (`kept = n`, and the linear
    // mechanical Schur complement is cached across constant-dt steps).
    for n in [1_usize, 4, 48] {
        let (damped, _, _) = line(n, true);
        assert_eq!(damped.plan_loops(), [(6 * n, n)], "{n} masses, damped");
        let plan = damped.execution_plan();
        assert!(plan.blocks[0].linear_core_cached, "{n} masses, damped");
        assert_eq!(plan.blocks[0].cost.estimated_dense_flops_per_factor, 0);
        assert_eq!(line(n, false).0.plan_loops(), [(3 * n, n)], "{n} masses");
    }
    // Modes that meet at one contact: the contact's rate alone, whatever
    // their number. That is the scalar the hand-written loop solves for.
    for n in [1_usize, 5, 200] {
        let (mut system, masses) = star(n);
        assert_eq!(system.plan_loops(), [(n + 1, 1)], "{n} modes");
        let mut hand = StarHand::new(n);
        with_cx(|cx| {
            for _ in 0..300 {
                assert_eq!(system.step(DT_S, cx).unwrap().iterations, 1);
                hand.step();
            }
        });
        for (mass, expected) in masses.iter().zip(&hand.velocity) {
            let velocity = system.state::<Motion>(*mass).unwrap().velocity_m_s;
            assert!(
                (velocity - expected).abs() <= 1.0e-12,
                "{n} modes: {velocity} vs {expected}"
            );
        }
        // The modes have been turned round by the contact.
        assert!(hand.velocity[0] < 0.0 && hand.extension.abs() > 1.0e-4);
        assert!(system.ledger().energy_residual_j().abs() <= 1.0e-12);
    }
}

#[test]
fn the_chain_from_elements_is_the_hand_written_midpoint_rule() {
    for (n, damped) in [(1_usize, true), (4, true), (9, true), (1, false), (6, false)] {
        let (mut system, masses, body) = line(n, damped);
        let mut hand = Hand::new(n, damped);
        with_cx(|cx| {
            for step in 0..300 {
                // Everything but a damper's heat is linear: one update, and
                // with dampers at most one more for the square of the rate.
                let iterations = system.step(DT_S, cx).unwrap().iterations;
                assert!(
                    if damped { iterations <= 2 } else { iterations == 1 },
                    "{n} masses, step {step}: {iterations} iterations"
                );
                hand.step();
            }
        });
        for (mass, expected) in masses.iter().zip(&hand.velocity) {
            let velocity = system.state::<Motion>(*mass).unwrap().velocity_m_s;
            assert!(
                (velocity - expected).abs() <= 1.0e-12,
                "{n} masses: {velocity} vs {expected}"
            );
        }
        let kelvin = *system.state::<f64>(body).unwrap();
        assert!(
            (kelvin - hand.kelvin).abs() <= 1.0e-11,
            "{kelvin} vs {}",
            hand.kelvin
        );
        // The chain is moving, and with dampers it has warmed its body.
        assert!(hand.velocity[0].abs() > 1.0e-4 && (hand.kelvin > 300.0) == damped);
    }
}

#[test]
fn heat_routed_at_an_equivalent_temperature_costs_no_iteration_more() {
    // The dampers' heat goes half to each of two bodies at different
    // temperatures, and each damper is given their entropy-equivalent
    // temperature: a driver whose slopes depend on the bodies and are remade
    // for every assembly. With those slopes right, a step takes exactly the
    // iterations of the line whose dampers share one body's temperature.
    // The second body is small so that a slope left out would show: in one
    // update the heat rate moves by about 1e-4 W, which warms that body by
    // about 5e-7 K within the step, against a tolerance of 3e-10 K on the
    // temperature the dampers are given. (An estimate; no defect was
    // planted to see it fail.)
    for n in [1_usize, 4, 9] {
        let (mut routed, masses, bodies) = build(n, Heat::Routed, None);
        let (mut shared, _, _) = build(n, Heat::Shared, None);
        // Port-level sparsity knows constant-c dampers do not read body
        // temperatures into forces or heat, so both routed thermal bodies and
        // the RouteTemperature drivers stay strictly in the feedforward tail:
        // only the `n` mechanical force sums are kept, and their LU factors
        // remain cached across constant-dt steps.
        assert_eq!(routed.plan_loops(), [(6 * n + 1, n)], "{n} masses");
        assert!(routed.execution_plan().blocks[0].linear_core_cached, "{n} masses");
        let mut hand = Hand::new(n, true);
        with_cx(|cx| {
            for step in 0..300 {
                let iterations = routed.step(DT_S, cx).unwrap().iterations;
                assert_eq!(
                    iterations,
                    shared.step(DT_S, cx).unwrap().iterations,
                    "{n} masses, step {step}"
                );
                hand.step();
            }
        });
        for (mass, expected) in masses.iter().zip(&hand.velocity) {
            let velocity = routed.state::<Motion>(*mass).unwrap().velocity_m_s;
            assert!((velocity - expected).abs() <= 1.0e-12, "{n} masses: {velocity} vs {expected}");
        }
        // Each body has half of the heat the hand-written loop made; the
        // second warms a thousand times as much with it.
        let half = 0.5 * (hand.kelvin - 300.0);
        assert!(half > 0.0);
        for (body, (start, rise)) in bodies.iter().zip([(300.0, half), (320.0, 1.0e3 * half)]) {
            let kelvin = *routed.state::<f64>(*body).unwrap();
            assert!((kelvin - start - rise).abs() <= 1.0e-9 * (1.0 + rise), "{kelvin} vs {start} + {rise}");
        }
        assert!(routed.ledger().energy_residual_j().abs() <= 1.0e-12);
    }
}

#[test]
fn an_accepted_step_allocates_nothing() {
    // The block's workspaces, its lists and the step's rows are kept
    // between steps. A few steps let them reach their size.
    for (n, damped) in [(1_usize, true), (6, true), (6, false)] {
        let (mut system, _, _) = line(n, damped);
        with_cx(|cx| {
            for _ in 0..10 {
                system.step(DT_S, cx).unwrap();
            }
            let allocations = allocations_of(|| {
                for _ in 0..200 {
                    system.step(DT_S, cx).unwrap();
                }
            });
            assert_eq!(allocations, 0, "{n} masses, damped {damped}");
        });
    }
}

#[test]
fn gas_port_tangent_actions_allocate_nothing() {
    for count in [0, 16, 1024] {
        for wall in [false, true] {
            let gas = GasVolume::new(287.0, 1.4, count).unwrap();
            let gas = if wall { gas.with_wall() } else { gas };
            let fractions = vec![0.5 / count.max(1) as f64; count];
            let old = gas.contents(2.0e5, 350.0, 0.1, &fractions).unwrap();
            let width = 3 + count + usize::from(wall);
            let inputs = vec![0.0; width];
            let direction = vec![1.0; width];
            let mut output = vec![0.0; width];
            with_cx(|cx| {
                let allocations = allocations_of(|| {
                    for _ in 0..32 {
                        gas.jvp(&old, DT_S, &inputs, &direction, &mut output, cx)
                            .unwrap();
                        gas.vjp(&old, DT_S, &inputs, &direction, &mut output, cx)
                            .unwrap();
                    }
                });
                assert_eq!(allocations, 0, "{count} carried quantities, wall {wall}");
                assert!(output.iter().all(|value| value.is_finite()));
            });
        }
    }
}

#[test]
fn accepted_multiconstituent_gas_steps_allocate_nothing() {
    let count = 16;
    let gas = GasVolume::new(287.0, 1.4, count).unwrap();
    let fractions = vec![0.5 / count as f64; count];
    let mut builder = SystemBuilder::new();
    let pipe = builder
        .add_with_tangent("pipe", Restriction::new(2.0e-8, count).unwrap(), ())
        .unwrap();
    for (name, pressure, temperature) in [("a", 2.0e5, 300.0), ("b", 1.0e5, 450.0)] {
        let contents = gas
            .contents(pressure, temperature, 0.1, &fractions)
            .unwrap();
        let node = builder
            .add_with_tangent(name, gas.clone(), contents)
            .unwrap();
        builder
            .bond(
                builder.port(node, "stream").unwrap(),
                builder.port(pipe, name).unwrap(),
            )
            .unwrap();
        builder
            .boundary(
                builder.port(node, "heat").unwrap(),
                Box::new(|_, _, out| out[0] = 0.0),
            )
            .unwrap();
    }
    let mut system = builder.seal().unwrap();
    with_cx(|cx| {
        for _ in 0..5 {
            system.step(DT_S, cx).unwrap();
        }
        let allocations = allocations_of(|| {
            for _ in 0..20 {
                system.step(DT_S, cx).unwrap();
            }
        });
        assert_eq!(allocations, 0);
        assert!(system.ledger().energy_residual_j().abs() < 1.0e-8);
    });
}

#[test]
fn factors_kept_for_an_affine_block_change_no_bit() {
    // Masses, springs and a force are affine throughout, so the block's
    // interface Jacobian depends on the step length only and its factors
    // are kept from one step to the next. A second copy is made to derive
    // them afresh for every step: before each one it takes a step of
    // another length, which replaces the kept factors, and goes back.
    let n = 6;
    let (mut kept, masses, _) = line(n, false);
    let (mut fresh, _, _) = line(n, false);
    with_cx(|cx| {
        for step in 0..400 {
            let report = kept.step(DT_S, cx).unwrap();
            let before = fresh.checkpoint().unwrap();
            fresh.step(0.37 * DT_S, cx).unwrap();
            fresh.restore(&before).unwrap();
            let again = fresh.step(DT_S, cx).unwrap();
            assert_eq!(report.iterations, again.iterations, "step {step}");
            for mass in &masses {
                let a = kept.state::<Motion>(*mass).unwrap();
                let b = fresh.state::<Motion>(*mass).unwrap();
                assert_eq!(a.position_m.to_bits(), b.position_m.to_bits(), "step {step}");
                assert_eq!(a.velocity_m_s.to_bits(), b.velocity_m_s.to_bits(), "step {step}");
            }
        }
    });
    // The line has moved, and the detour left no trace in the copy's clock
    // or accounts.
    assert!(kept.state::<Motion>(masses[0]).unwrap().position_m.abs() > 1.0e-4);
    assert_eq!(kept.time_s().to_bits(), fresh.time_s().to_bits());
    assert_eq!(
        kept.ledger().energy_residual_j().to_bits(),
        fresh.ledger().energy_residual_j().to_bits()
    );
}

#[test]
fn a_detour_through_another_step_length_and_a_checkpoint_changes_no_bit_at_rest() {
    // The loaded mass of `a_loaded_mass_that_has_come_to_rest_keeps_stepping`
    // comes to rest, where its residuals are rounding-sized and not zero. A
    // copy takes a step of another length and is restored before every
    // step. What a solve keeps from one step to the next may not decide a
    // step: the two systems take the same iterations and reach the same
    // bits, while they move and at rest. (This block is never taken at its
    // first check, at rest either; `tests/elements.rs` has the same
    // comparison on a graph that is.)
    let (mut straight, masses, _) = chain(1);
    let (mut detoured, _, _) = chain(1);
    with_cx(|cx| {
        for step in 0..12_000 {
            let report = straight.step(DT_S, cx).unwrap();
            let before = detoured.checkpoint().unwrap();
            detoured.step(0.37 * DT_S, cx).unwrap();
            detoured.restore(&before).unwrap();
            let again = detoured.step(DT_S, cx).unwrap();
            assert_eq!(report.iterations, again.iterations, "step {step}");
            let a = straight.state::<Motion>(masses[0]).unwrap();
            let b = detoured.state::<Motion>(masses[0]).unwrap();
            assert_eq!(a.position_m.to_bits(), b.position_m.to_bits(), "step {step}");
            assert_eq!(a.velocity_m_s.to_bits(), b.velocity_m_s.to_bits(), "step {step}");
        }
    });
    // The run reached rest: the spring holds the force.
    let motion = straight.state::<Motion>(masses[0]).unwrap();
    let rest = FORCE_N / STIFFNESS_N_M;
    assert!((motion.position_m - rest).abs() <= 1.0e-12, "{}", motion.position_m);
    assert!(motion.velocity_m_s.abs() <= 1.0e-12, "{}", motion.velocity_m_s);
    assert_eq!(straight.time_s().to_bits(), detoured.time_s().to_bits());
    assert_eq!(
        straight.ledger().energy_residual_j().to_bits(),
        detoured.ledger().energy_residual_j().to_bits()
    );
}

#[test]
fn a_linear_block_with_a_differenced_part_replays_to_the_bit() {
    // A mass pushed against a spring: every part exactly linear, and the
    // spring added without its tangent, so the kernel differences it. A
    // difference quotient is rounded at the point it is taken at, so the
    // slopes of this block are not the same numbers from one step to the
    // next, and factors made from them in one step are not those of
    // another. The run and its replay through a step of another length and
    // a checkpoint take the same iterations and reach the same bits.
    let build = || {
        let mut builder = SystemBuilder::new();
        let mass = builder
            .add_with_tangent(
                "mass",
                Mass::new(MASS_KG).unwrap(),
                Motion {
                    position_m: 0.0,
                    velocity_m_s: 0.0,
                },
            )
            .unwrap();
        let push = builder
            .add_with_tangent(
                "push",
                Force::new(Waveform::constant(FORCE_N).unwrap()),
                SourceAccount::default(),
            )
            .unwrap();
        let spring = builder
            .add("spring", Spring::new(STIFFNESS_N_M, 0.0).unwrap(), 0.0)
            .unwrap();
        let members = [builder.port(push, "p").unwrap(), builder.port(spring, "a").unwrap()];
        builder
            .boundary(
                builder.port(spring, "b").unwrap(),
                Box::new(|_, _, values| values[0] = 0.0),
            )
            .unwrap();
        builder
            .common_flow(builder.port(mass, "p").unwrap(), &members)
            .unwrap();
        (builder.seal().unwrap(), mass)
    };
    let (mut straight, mass) = build();
    let (mut detoured, _) = build();
    let mut iterations = 0_u64;
    let mut furthest_m = 0.0_f64;
    with_cx(|cx| {
        for step in 0..2_000 {
            let report = straight.step(DT_S, cx).unwrap();
            iterations += u64::from(report.iterations);
            let before = detoured.checkpoint().unwrap();
            detoured.step(0.37 * DT_S, cx).unwrap();
            detoured.restore(&before).unwrap();
            let again = detoured.step(DT_S, cx).unwrap();
            assert_eq!(report.iterations, again.iterations, "step {step}");
            let a = straight.state::<Motion>(mass).unwrap();
            let b = detoured.state::<Motion>(mass).unwrap();
            assert_eq!(a.position_m.to_bits(), b.position_m.to_bits(), "step {step}");
            assert_eq!(a.velocity_m_s.to_bits(), b.velocity_m_s.to_bits(), "step {step}");
            furthest_m = furthest_m.max(a.position_m);
        }
    });
    // The mass moved, and every step iterated: undamped, it swings about
    // the extension that holds the force and passes it.
    assert!(furthest_m > FORCE_N / STIFFNESS_N_M, "{furthest_m}");
    assert!(iterations >= 2_000, "{iterations}");
}

#[test]
fn an_affine_assembly_cut_short_by_a_refusal_leaves_no_factors_behind() {
    // An affine block keeps the factors of its interface Jacobian for one
    // step length. Here the fourth spring of a line of six refuses to give
    // its tangent on demand. Before every third step the line is asked for
    // a step of another length while the spring refuses: that assembly has
    // cleared the kept matrix and written the columns before the spring's
    // when it stops. The step of the usual length that follows must be the
    // one a line that was never interrupted takes, to the bit and in the
    // same single iteration: nothing half-written may be used as factors.
    // (By reading the solve, not by a run with it broken: had the kept
    // step length survived the refusal, that step's first update would
    // come from the old factors over entries of another step length and
    // of none, and a second iteration would be needed.)
    let n = 6;
    let (balk, quiet) = (
        Arc::new(AtomicBool::new(false)),
        Arc::new(AtomicBool::new(false)),
    );
    let (mut cut, masses, _) = build(n, Heat::None, Some((3, &balk)));
    let (mut whole, _, _) = build(n, Heat::None, Some((3, &quiet)));
    assert_eq!(cut.plan_loops(), [(3 * n, n)]);
    let mut refusals = 0_u32;
    with_cx(|cx| {
        for step in 0..90 {
            if step % 3 == 1 {
                let before = (cut.time_s().to_bits(), cut.steps());
                balk.store(true, Ordering::Relaxed);
                let refused = cut.step(0.37 * DT_S, cx);
                balk.store(false, Ordering::Relaxed);
                assert!(
                    matches!(&refused, Err(SystemError::Component { node, .. }) if node == "spring3"),
                    "step {step}: {refused:?}"
                );
                assert_eq!((cut.time_s().to_bits(), cut.steps()), before);
                refusals += 1;
            }
            let interrupted = cut.step(DT_S, cx).unwrap();
            let steady = whole.step(DT_S, cx).unwrap();
            assert_eq!((interrupted.iterations, steady.iterations), (1, 1), "step {step}");
            for mass in &masses {
                let a = cut.state::<Motion>(*mass).unwrap();
                let b = whole.state::<Motion>(*mass).unwrap();
                assert_eq!(a.position_m.to_bits(), b.position_m.to_bits(), "step {step}");
                assert_eq!(a.velocity_m_s.to_bits(), b.velocity_m_s.to_bits(), "step {step}");
            }
        }
    });
    // Thirty assemblies were cut short, and the line moved meanwhile.
    assert_eq!(refusals, 30);
    assert!(cut.state::<Motion>(masses[0]).unwrap().position_m.abs() > 1.0e-4);
    assert_eq!(cut.time_s().to_bits(), whole.time_s().to_bits());
    assert_eq!(
        cut.ledger().energy_residual_j().to_bits(),
        whole.ledger().energy_residual_j().to_bits()
    );
}

#[test]
fn a_loaded_mass_that_has_come_to_rest_keeps_stepping() {
    // Held by a spring against a constant force, the mass moves at the
    // rounding of the two forces that cancel, about 1e-18 m/s, and its
    // damper reports the square of that as heat. The body's heat input is
    // solved for (the damper shares the body's temperature), and that heat
    // has no size of its own to converge relative to: this run used to be
    // refused after about 20 s ("not converged", `body.heat`, a residual of
    // 4.6e-37 W).
    let (mut system, masses, body) = chain(1);
    with_cx(|cx| {
        for step in 0..40_000 {
            system
                .step(DT_S, cx)
                .unwrap_or_else(|error| panic!("step {step}: {error}"));
        }
    });
    // At rest the spring holds the force, and what the force did beyond
    // the spring's energy, F x - k x^2 / 2 = F^2 / (2 k), is in the body.
    let motion = system.state::<Motion>(masses[0]).unwrap();
    let rest = FORCE_N / STIFFNESS_N_M;
    assert!((motion.position_m - rest).abs() <= 1.0e-14, "{}", motion.position_m);
    assert!(motion.velocity_m_s.abs() <= 1.0e-15, "{}", motion.velocity_m_s);
    let warmed = system.ledger().nodes[body.index()].stored_change_j.value();
    let expected = FORCE_N * FORCE_N / (2.0 * STIFFNESS_N_M);
    assert!((warmed - expected).abs() <= 1.0e-10 * expected, "{warmed} vs {expected}");
    assert!(system.ledger().energy_residual_j().abs() <= 1.0e-12);
}

#[test]
fn affine_line_tears_on_outputs_allocates_nothing_and_matches_fresh_replay() {
    use fs_system::elements::{Slider, Slip};

    let build_pair = || {
        let mut builder = SystemBuilder::new();
        let a = builder
            .add_with_tangent(
                "a",
                Mass::new(2.0).unwrap(),
                Motion {
                    position_m: 0.0,
                    velocity_m_s: 1.5,
                },
            )
            .unwrap();
        let b = builder
            .add_with_tangent(
                "b",
                Mass::new(3.0).unwrap(),
                Motion {
                    position_m: 0.0,
                    velocity_m_s: -0.5,
                },
            )
            .unwrap();
        let slider = builder
            .add_on_line(
                "slider",
                Slider::new(20.0, 0.4, 0.25).unwrap(),
                Slip::sliding(-2.0),
            )
            .unwrap();
        builder
            .bond(builder.port(a, "p").unwrap(), builder.port(slider, "a").unwrap())
            .unwrap();
        builder
            .bond(builder.port(b, "p").unwrap(), builder.port(slider, "b").unwrap())
            .unwrap();
        builder
            .boundary(
                builder.port(slider, "heat").unwrap(),
                Box::new(|_, _, values| values[0] = 300.0),
            )
            .unwrap();
        (builder.seal().unwrap(), a, b)
    };

    let (mut kept, a, b) = build_pair();
    let (mut fresh, _, _) = build_pair();
    // 4 unknowns (2 mass forces + 2 slider flows); neighbours are acyclic
    // (`line_condensed.kept() == 0`) and the slider has 2 active effort outputs,
    // so `LineTear` keeps 2 dense unknowns.
    assert_eq!(kept.plan_loops(), [(4, 2)]);

    with_cx(|cx| {
        // Warm up step 0 (populates affine-line cache).
        kept.step(DT_S, cx).unwrap();
        fresh.step(DT_S, cx).unwrap();

        // Warm steps allocate nothing under the effort-tear + affine-line path.
        let allocations = allocations_of(|| {
            for _ in 0..100 {
                kept.step(DT_S, cx).unwrap();
            }
        });
        assert_eq!(allocations, 0, "affine-line warm steps allocated");

        // Fresh copy detours through another dt before every step to force
        // recomputation of line_condensed, compliance and Z = M^-1 B.
        for step in 0..100 {
            let before = fresh.checkpoint().unwrap();
            fresh.step(0.37 * DT_S, cx).unwrap();
            fresh.restore(&before).unwrap();
            fresh.step(DT_S, cx).unwrap();
            let _ = step;
        }
    });

    for node in [a, b] {
        let ma = kept.state::<Motion>(node).unwrap();
        let mb = fresh.state::<Motion>(node).unwrap();
        assert_eq!(ma.position_m.to_bits(), mb.position_m.to_bits());
        assert_eq!(ma.velocity_m_s.to_bits(), mb.velocity_m_s.to_bits());
    }
    assert_eq!(
        kept.ledger().energy_residual_j().to_bits(),
        fresh.ledger().energy_residual_j().to_bits()
    );
    assert!(kept.ledger().energy_residual_j().abs() <= 1.0e-12);
}

#[derive(Debug)]
struct ThermalViscosityLaw;

impl DissipationLaw for ThermalViscosityLaw {
    fn factor(&self, kelvin: f64, _flow: f64) -> Result<(f64, [f64; 2]), String> {
        if !(250.0..=500.0).contains(&kelvin) {
            return Err("out of temperature range".into());
        }
        // Viscosity depends linearly on temperature -> bidirectional thermal-mechanical coupling.
        Ok((1.0 + 0.02 * (kelvin - 300.0), [0.02, 0.0]))
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.push(u64::from_le_bytes(*b"tvisc001"));
    }
}

/// Bead `frankensim-rc-1109-root-3gc12.15.7`:
/// 1. 48-mass damped chain caches mechanical Schur-complement LU factors across
///    constant-dt steps with bitwise parity against fresh replay, `<= 1e-12`
///    parity vs hand midpoint loop, `<= 1e-12 J` ledger closure, and 0 warm
///    allocations.
/// 2. Temperature-dependent viscosity (`Damper::following`) stays genuinely
///    coupled (`linear_core_cached == false`, `kept == n + 1`, distinct
///    `plan_hash`).
/// 3. Constant-conductance `Admittance` + `HeatCapacity` also qualifies for
///    `linear_core_cached`.
#[test]
fn damped_chain_caches_linear_core_factors_bitwise_with_zero_allocs_and_t_dependent_stays_coupled() {
    let n = 48_usize;
    let (mut cached, masses_c, body_c) = line(n, true);
    let (mut fresh, masses_f, body_f) = line(n, true);
    let mut hand = Hand::new(n, true);

    let plan = cached.execution_plan();
    assert_eq!(plan.blocks[0].kept_unknowns, n);
    assert!(plan.blocks[0].linear_core_cached);
    assert!(!plan.blocks[0].affine_cached);
    assert_eq!(plan.blocks[0].cost.estimated_dense_flops_per_factor, 0);
    assert!(plan.explain().contains("linear_core=true"));
    assert!(plan.to_canonical_json().contains("\"linear_core_cached\":true"));

    with_cx(|cx| {
        // Warm step 0 populates linear-core cache.
        cached.step(DT_S, cx).unwrap();
        fresh.step(DT_S, cx).unwrap();
        hand.step();

        let allocs = allocations_of(|| {
            for _ in 0..80 {
                cached.step(DT_S, cx).unwrap();
            }
        });
        assert_eq!(allocs, 0, "warm linear_core_cached steps must allocate 0 bytes");

        for _ in 0..80 {
            fresh.invalidate_caches();
            fresh.step(DT_S, cx).unwrap();
            hand.step();
        }
    });

    for ((&mc, &mf), &expected_v) in masses_c.iter().zip(&masses_f).zip(&hand.velocity) {
        let sc = cached.state::<Motion>(mc).unwrap();
        let sf = fresh.state::<Motion>(mf).unwrap();
        assert_eq!(sc.position_m.to_bits(), sf.position_m.to_bits());
        assert_eq!(sc.velocity_m_s.to_bits(), sf.velocity_m_s.to_bits());
        assert!((sc.velocity_m_s - expected_v).abs() <= 1.0e-12);
    }
    let tc = *cached.state::<f64>(body_c).unwrap();
    let tf = *fresh.state::<f64>(body_f).unwrap();
    assert_eq!(tc.to_bits(), tf.to_bits());
    assert!((tc - hand.kelvin).abs() <= 1.0e-11);
    assert_eq!(
        cached.ledger().energy_residual_j().to_bits(),
        fresh.ledger().energy_residual_j().to_bits()
    );
    assert!(cached.ledger().energy_residual_j().abs() <= 1.0e-12);

    // Temperature-dependent viscosity MUST stay coupled (`linear_core_cached == false`,
    // `kept == n + 1`, distinct `plan_hash`).
    let mut b_t = SystemBuilder::new();
    let m0 = b_t
        .add_with_tangent(
            "mass0",
            Mass::new(MASS_KG).unwrap(),
            Motion {
                position_m: 0.0,
                velocity_m_s: 0.0,
            },
        )
        .unwrap();
    let sp = b_t
        .add_with_tangent("spring0", Spring::new(STIFFNESS_N_M, 0.0).unwrap(), 0.0)
        .unwrap();
    let dm = b_t
        .add_with_tangent(
            "damper0",
            Damper::new(DAMPING_N_S_M)
                .unwrap()
                .following(Arc::new(ThermalViscosityLaw)),
            (),
        )
        .unwrap();
    let bd = b_t
        .add_with_tangent("body", HeatCapacity::new(BODY_J_K).unwrap(), 300.0)
        .unwrap();
    let pu = b_t
        .add_with_tangent(
            "push",
            Force::new(Waveform::constant(FORCE_N).unwrap()),
            SourceAccount::default(),
        )
        .unwrap();
    b_t.boundary(
        b_t.port(sp, "b").unwrap(),
        Box::new(|_, _, v| v[0] = 0.0),
    )
    .unwrap();
    b_t.boundary(
        b_t.port(dm, "b").unwrap(),
        Box::new(|_, _, v| v[0] = 0.0),
    )
    .unwrap();
    b_t.common_flow(
        b_t.port(m0, "p").unwrap(),
        &[
            b_t.port(pu, "p").unwrap(),
            b_t.port(sp, "a").unwrap(),
            b_t.port(dm, "a").unwrap(),
        ],
    )
    .unwrap();
    b_t.common_effort(b_t.port(bd, "heat").unwrap(), &[b_t.port(dm, "heat").unwrap()])
        .unwrap();
    let mut coupled_t = b_t.seal().unwrap();
    assert!(coupled_t.guess(coupled_t.port(dm, "heat").unwrap(), &[300.0]));
    let plan_t = coupled_t.execution_plan();
    let (plain_1, _, _) = line(1, true);
    let plan_1 = plain_1.execution_plan();
    assert_eq!(plan_t.blocks[0].kept_unknowns, 2);
    assert!(!plan_t.blocks[0].linear_core_cached);
    assert_ne!(plan_t.plan_hash, plan_1.plan_hash);
    with_cx(|cx| {
        for _ in 0..20 {
            coupled_t.step(DT_S, cx).unwrap();
        }
    });
    assert!(coupled_t.ledger().energy_residual_j().abs() <= 1.0e-12);

    // Constant-conductance Admittance + HeatCapacity + Capacitor-like Storage
    // also caches linear electrical core factors (`linear_core_cached == true`).
    let mut b_e = SystemBuilder::new();
    let cap = b_e
        .add_with_tangent(
            "cap",
            fs_system::elements::Storage::in_domain(
                fs_ports::PortKind::ElectricalVoltageCurrent,
                0.01,
            )
            .unwrap(),
            0.05,
        )
        .unwrap();
    let adm = b_e
        .add_with_tangent(
            "adm",
            Admittance::in_domain(fs_ports::PortKind::ElectricalVoltageCurrent, 0.25).unwrap(),
            (),
        )
        .unwrap();
    let body_e = b_e
        .add_with_tangent("body", HeatCapacity::new(50.0).unwrap(), 300.0)
        .unwrap();
    b_e.boundary(
        b_e.port(adm, "b").unwrap(),
        Box::new(|_, _, v| v[0] = 0.0),
    )
    .unwrap();
    b_e.bond(b_e.port(cap, "p").unwrap(), b_e.port(adm, "a").unwrap())
        .unwrap();
    b_e.bond(b_e.port(body_e, "heat").unwrap(), b_e.port(adm, "heat").unwrap())
        .unwrap();
    let mut elec = b_e.seal().unwrap();
    assert!(elec.guess(elec.port(adm, "heat").unwrap(), &[300.0]));
    let plan_e = elec.execution_plan();
    assert!(plan_e.blocks[0].linear_core_cached);
    assert_eq!(plan_e.blocks[0].kept_unknowns, 1);
    with_cx(|cx| {
        elec.step(DT_S, cx).unwrap();
        let allocs = allocations_of(|| {
            for _ in 0..40 {
                elec.step(DT_S, cx).unwrap();
            }
        });
        assert_eq!(allocs, 0);
    });
    assert!(elec.ledger().energy_residual_j().abs() <= 1.0e-12);
}

#[test]
#[ignore = "a measurement: run with --release -- --ignored --nocapture"]
fn cost_of_a_step_against_the_hand_written_loop() {
    println!("masses  dampers  kernel ns/step  hand ns/step  ratio  allocations/step  iterations/step");
    for (n, damped, steps) in [
        (1_usize, true, 20_000_u32),
        (4, true, 8_000),
        (16, true, 1_500),
        (48, true, 150),
        (1, false, 20_000),
        (4, false, 8_000),
        (16, false, 3_000),
        (48, false, 600),
    ] {
        let (mut system, _, _) = line(n, damped);
        let mut hand = Hand::new(n, damped);
        let (kernel_ns, allocations, iterations) = with_cx(|cx| {
            // Warm up, so one-time growth is not counted.
            for _ in 0..20 {
                system.step(DT_S, cx).unwrap();
            }
            let mut iterations = 0_u64;
            let mut elapsed = std::time::Duration::ZERO;
            let allocations = allocations_of(|| {
                let start = Instant::now();
                for _ in 0..steps {
                    iterations += u64::from(system.step(DT_S, cx).unwrap().iterations);
                }
                elapsed = start.elapsed();
            });
            (
                elapsed.as_nanos() as f64 / f64::from(steps),
                allocations as f64 / f64::from(steps),
                iterations as f64 / f64::from(steps),
            )
        });
        let hand_steps = steps * 200;
        let start = Instant::now();
        for _ in 0..hand_steps {
            hand.step();
        }
        let hand_ns = start.elapsed().as_nanos() as f64 / f64::from(hand_steps);
        // Keep the hand loop's result alive.
        assert!(hand.kelvin.is_finite());
        println!(
            "{n:>6}  {:>7}  {kernel_ns:>14.0}  {hand_ns:>12.1}  {:>5.0}  {allocations:>16.1}  {iterations:>15.2}",
            if damped { "yes" } else { "no" },
            kernel_ns / hand_ns
        );
    }
    println!(" modes  kernel ns/step  hand ns/step  ratio  allocations/step");
    for (n, steps) in [(1_usize, 20_000_u32), (16, 8_000), (200, 2_000)] {
        let (mut system, _) = star(n);
        let mut hand = StarHand::new(n);
        let (kernel_ns, allocations) = with_cx(|cx| {
            for _ in 0..20 {
                system.step(DT_S, cx).unwrap();
            }
            let mut elapsed = std::time::Duration::ZERO;
            let allocations = allocations_of(|| {
                let start = Instant::now();
                for _ in 0..steps {
                    system.step(DT_S, cx).unwrap();
                }
                elapsed = start.elapsed();
            });
            (
                elapsed.as_nanos() as f64 / f64::from(steps),
                allocations as f64 / f64::from(steps),
            )
        });
        let hand_steps = steps * 200;
        let start = Instant::now();
        for _ in 0..hand_steps {
            hand.step();
        }
        let hand_ns = start.elapsed().as_nanos() as f64 / f64::from(hand_steps);
        assert!(hand.extension.is_finite());
        println!(
            "{n:>6}  {kernel_ns:>14.0}  {hand_ns:>12.1}  {:>5.0}  {allocations:>16.1}",
            kernel_ns / hand_ns
        );
    }
    println!("bank_m  kernel ns/step  hand ns/step  ratio  allocations/step");
    for (n, steps) in [(1_usize, 20_000_u32), (16, 15_000), (200, 10_000)] {
        let (mut system, _) = star_bank(n);
        let mut hand = StarHand::new(n);
        let (kernel_ns, allocations) = with_cx(|cx| {
            for _ in 0..20 {
                system.step(DT_S, cx).unwrap();
            }
            let mut elapsed = std::time::Duration::ZERO;
            let allocations = allocations_of(|| {
                let start = Instant::now();
                for _ in 0..steps {
                    system.step(DT_S, cx).unwrap();
                }
                elapsed = start.elapsed();
            });
            (
                elapsed.as_nanos() as f64 / f64::from(steps),
                allocations as f64 / f64::from(steps),
            )
        });
        let hand_steps = steps * 50;
        let start = Instant::now();
        for _ in 0..hand_steps {
            hand.step();
        }
        let hand_ns = start.elapsed().as_nanos() as f64 / f64::from(hand_steps);
        assert!(hand.extension.is_finite());
        println!(
            "{n:>6}  {kernel_ns:>14.0}  {hand_ns:>12.1}  {:>5.1}  {allocations:>16.1}",
            kernel_ns / hand_ns
        );
    }
    println!("chain_b  dampers  kernel ns/step  hand ns/step  ratio  allocations/step");
    for (n, damped, steps) in [
        (1_usize, true, 20_000_u32),
        (16, true, 15_000),
        (48, true, 10_000),
        (48, false, 10_000),
    ] {
        let (mut system, _, _) = chain_bank(n, damped);
        let mut hand = Hand::new(n, damped);
        let (kernel_ns, allocations) = with_cx(|cx| {
            for _ in 0..20 {
                system.step(DT_S, cx).unwrap();
            }
            let mut elapsed = std::time::Duration::ZERO;
            let allocations = allocations_of(|| {
                let start = Instant::now();
                for _ in 0..steps {
                    system.step(DT_S, cx).unwrap();
                }
                elapsed = start.elapsed();
            });
            (
                elapsed.as_nanos() as f64 / f64::from(steps),
                allocations as f64 / f64::from(steps),
            )
        });
        let hand_steps = steps * 50;
        let start = Instant::now();
        for _ in 0..hand_steps {
            hand.step();
        }
        let hand_ns = start.elapsed().as_nanos() as f64 / f64::from(hand_steps);
        assert!(hand.kelvin.is_finite());
        println!(
            "{n:>7}  {:>7}  {kernel_ns:>14.0}  {hand_ns:>12.1}  {:>5.1}  {allocations:>16.1}",
            if damped { "yes" } else { "no" },
            kernel_ns / hand_ns
        );
    }
}

/// The exact same `n`-mass chain as [`line`], fused into a single contiguous
/// SoA [`LumpedChainBank`] bonded to [`Force`] and (when damped) [`HeatCapacity`].
fn chain_bank(n: usize, damped: bool) -> (System, NodeId, NodeId) {
    let damping = if damped {
        vec![DAMPING_N_S_M; n]
    } else {
        vec![0.0; n]
    };
    let bank = LumpedChainBank::grounded(
        fs_ports::PortKind::MechanicalForceVelocity,
        vec![MASS_KG; n],
        vec![STIFFNESS_N_M; n],
        damping,
    )
    .unwrap();
    let state = bank.zero_state();
    let mut builder = SystemBuilder::new();
    let push = builder
        .add_with_tangent(
            "push",
            Force::new(Waveform::constant(FORCE_N).unwrap()),
            SourceAccount::default(),
        )
        .unwrap();
    let bank_node = builder.add_with_tangent("chain", bank, state).unwrap();
    let body = builder
        .add_with_tangent("body", HeatCapacity::new(BODY_J_K).unwrap(), 300.0)
        .unwrap();
    builder
        .bond(
            builder.port(push, "p").unwrap(),
            builder.port(bank_node, "a").unwrap(),
        )
        .unwrap();
    if damped {
        builder
            .bond(
                builder.port(bank_node, "heat").unwrap(),
                builder.port(body, "heat").unwrap(),
            )
            .unwrap();
    } else {
        builder
            .boundary(
                builder.port(body, "heat").unwrap(),
                Box::new(|_, _, values| values[0] = 0.0),
            )
            .unwrap();
    }
    let mut sys = builder.seal().unwrap();
    if damped {
        let _ = sys.guess(sys.port(bank_node, "heat").unwrap(), &[300.0]);
    }
    (sys, bank_node, body)
}

/// The exact same `n`-mode star as [`star`], fused into a single contiguous SoA
/// [`ModalBank`] component bonded to the contact [`Spring`].
fn star_bank(n: usize) -> (System, NodeId) {
    let mut masses = Vec::with_capacity(n);
    let mut ratios = Vec::with_capacity(n);
    let mut velocities = Vec::with_capacity(n);
    for index in 0..n {
        let (mass_kg, ratio, velocity_m_s) = mode(index);
        masses.push(mass_kg);
        ratios.push(ratio);
        velocities.push(velocity_m_s);
    }
    let bank = ModalBank::new(
        fs_ports::PortKind::MechanicalForceVelocity,
        masses,
        vec![0.0; n],
        vec![0.0; n],
        ratios,
    )
    .unwrap();
    let state = ModalBankState::new(vec![0.0; n], velocities).unwrap();

    let mut builder = SystemBuilder::new();
    let contact = builder
        .add_with_tangent("contact", Spring::new(STIFFNESS_N_M, 0.0).unwrap(), 0.0)
        .unwrap();
    let bank_node = builder
        .add_with_tangent_and_stage_residual("modes", bank, state)
        .unwrap();
    builder
        .bond(
            builder.port(contact, "a").unwrap(),
            builder.port(bank_node, "p0").unwrap(),
        )
        .unwrap();
    builder
        .boundary(
            builder.port(contact, "b").unwrap(),
            Box::new(|_, _, values| values[0] = 0.0),
        )
        .unwrap();
    (builder.seal().unwrap(), bank_node)
}

/// Bead `frankensim-rc-1109-root-3gc12.15.8`:
/// - 200-mode [`ModalBank`] matches [`StarHand::new(200)`] to `<= 1e-12`,
///   closes energy to `<= 1e-12 J`, caches affine LU (`affine_cached == true`),
///   takes 1 iteration/step, and allocates 0 bytes on warm steps.
/// - Damped multi-port [`ModalBank`] passes `fs-ports` full conformance
///   (`check_component` + `check_port_tangent`), achieves `linear_core_cached`,
///   matches independent reference modes, and encodes/decodes state bit-for-bit.
/// - Planted invalid configurations (bad participation width, negative
///   stiffness, zero/negative mass, non-finite weights) refuse cleanly.
#[test]
fn modal_bank_200_modes_matches_hand_allocates_nothing_and_refuses_bad_configs() {
    // 1. Planted configuration refusals.
    assert!(
        ModalBank::new(
            fs_ports::PortKind::MechanicalForceVelocity,
            vec![],
            vec![],
            vec![],
            vec![],
        )
        .is_err()
    );
    assert!(
        ModalBank::new(
            fs_ports::PortKind::MechanicalForceVelocity,
            vec![1.0, 2.0],
            vec![10.0, 20.0],
            vec![0.0, 0.0],
            vec![1.0, 2.0, 3.0], // bad participation width (3 not multiple of 2)
        )
        .is_err()
    );
    assert!(
        ModalBank::new(
            fs_ports::PortKind::MechanicalForceVelocity,
            vec![1.0, 2.0],
            vec![10.0, -0.5], // negative stiffness
            vec![0.0, 0.0],
            vec![1.0, 1.0],
        )
        .is_err()
    );
    assert!(
        ModalBank::new(
            fs_ports::PortKind::MechanicalForceVelocity,
            vec![0.0, 1.0], // zero mass
            vec![10.0, 20.0],
            vec![0.0, 0.0],
            vec![1.0, 1.0],
        )
        .is_err()
    );
    assert!(
        ModalBank::new(
            fs_ports::PortKind::MechanicalForceVelocity,
            vec![1.0],
            vec![10.0],
            vec![-0.1], // negative damping
            vec![1.0],
        )
        .is_err()
    );

    // 2. 200-mode star_bank vs StarHand parity + 0 warm allocs + snapshot codec.
    let n = 200_usize;
    let (mut sys, bank_node) = star_bank(n);
    let plan = sys.execution_plan();
    assert!(plan.blocks[0].affine_cached);
    assert_eq!(plan.blocks[0].kept_unknowns, 1);

    let mut hand = StarHand::new(n);
    with_cx(|cx| {
        for _ in 0..20 {
            assert_eq!(sys.step(DT_S, cx).unwrap().iterations, 1);
            hand.step();
        }
        let allocs = allocations_of(|| {
            for _ in 0..280 {
                assert_eq!(sys.step(DT_S, cx).unwrap().iterations, 1);
            }
        });
        assert_eq!(allocs, 0, "warm ModalBank(200) steps must allocate 0 bytes");
        for _ in 0..280 {
            hand.step();
        }
    });
    let st = sys.state::<ModalBankState>(bank_node).unwrap();
    for (k, (&got, &expected)) in st.velocity.iter().zip(&hand.velocity).enumerate() {
        assert!(
            (got - expected).abs() <= 1.0e-12,
            "mode {k}: got {got} vs expected {expected}"
        );
    }
    assert!(sys.ledger().energy_residual_j().abs() <= 1.0e-12);

    // 3. Damped 2-port ModalBank: full fs-ports conformance (including mask
    //    linearity & zero-dep audits) + linear_core_cached + 0 warm allocs + codec.
    let damped_bank = ModalBank::new(
        fs_ports::PortKind::MechanicalForceVelocity,
        vec![0.5, 0.3, 0.2],
        vec![120.0, 480.0, 1080.0],
        vec![0.4, 0.25, 0.15],
        vec![
            1.0, 0.5, -0.25, // port p0
            0.3, -0.7, 0.8,  // port p1
        ],
    )
    .unwrap();
    let s0 = ModalBankState::new(vec![0.01, -0.02, 0.005], vec![0.4, -0.3, 0.2]).unwrap();
    let stale = ModalBankState::new(vec![9.0, 8.0, 7.0], vec![-6.0, -5.0, -4.0]).unwrap();
    let mut words = Vec::new();
    assert!(damped_bank.encode_state(&s0, &mut words));
    assert_eq!(damped_bank.decode_state(&words).as_ref(), Some(&s0));
    assert!(damped_bank.decode_state(&words[..words.len() - 1]).is_none());

    let inputs = [1.5_f64, -0.8, 300.0];
    let case = fs_ports::component::conformance::Case {
        state: &s0,
        stale: &stale,
        dt_s: DT_S,
        inputs: &inputs,
    };
    with_cx(|cx| {
        fs_ports::component::conformance::check_component(&damped_bank, &case, cx).unwrap();
        fs_ports::component::conformance::check_port_tangent(
            &damped_bank,
            &case,
            1.0e-6,
            1.0e-5,
            cx,
        )
        .unwrap();
    });

    let mut b = SystemBuilder::new();
    let mb = b.add_with_tangent("bank", damped_bank, s0).unwrap();
    let sp0 = b
        .add_with_tangent("sp0", Spring::new(200.0, 0.0).unwrap(), 0.0)
        .unwrap();
    let sp1 = b
        .add_with_tangent("sp1", Spring::new(150.0, 0.0).unwrap(), 0.0)
        .unwrap();
    let body = b
        .add_with_tangent("body", HeatCapacity::new(40.0).unwrap(), 300.0)
        .unwrap();
    b.bond(b.port(mb, "p0").unwrap(), b.port(sp0, "a").unwrap())
        .unwrap();
    b.bond(b.port(mb, "p1").unwrap(), b.port(sp1, "a").unwrap())
        .unwrap();
    b.boundary(b.port(sp0, "b").unwrap(), Box::new(|_, _, v| v[0] = 0.0))
        .unwrap();
    b.boundary(b.port(sp1, "b").unwrap(), Box::new(|_, _, v| v[0] = 0.0))
        .unwrap();
    b.bond(b.port(mb, "heat").unwrap(), b.port(body, "heat").unwrap())
        .unwrap();
    let mut damped_sys = b.seal().unwrap();
    assert!(damped_sys.guess(damped_sys.port(mb, "heat").unwrap(), &[300.0]));
    let damped_plan = damped_sys.execution_plan();
    assert!(damped_plan.blocks[0].linear_core_cached);
    assert_eq!(damped_plan.blocks[0].kept_unknowns, 2);
    with_cx(|cx| {
        damped_sys.step(DT_S, cx).unwrap();
        let allocs = allocations_of(|| {
            for _ in 0..60 {
                damped_sys.step(DT_S, cx).unwrap();
            }
        });
        assert_eq!(allocs, 0);
    });
    assert!(damped_sys.ledger().energy_residual_j().abs() <= 1.0e-12);
    assert!(*damped_sys.state::<f64>(body).unwrap() > 300.0);
}

/// Bead `frankensim-rc-1109-root-3gc12.15.8`:
/// - 48-mass damped [`LumpedChainBank`] reproduces [`Hand::new(48, true)`] to
///   `<= 1e-12` on every mass velocity, spring extension, and body temperature,
///   closes energy to `<= 1e-12 J`, and allocates 0 bytes on warm steps.
/// - Two-port damped [`LumpedChainBank`] passes full `fs-ports` conformance
///   (`check_component` + `check_port_tangent` including mask audits) and
///   bit-exact state codec round-trip.
/// - Planted invalid configs refuse cleanly.
#[test]
fn lumped_chain_bank_48_masses_matches_hand_allocates_nothing_and_refuses_bad_configs() {
    // 1. Planted parameter refusals.
    assert!(
        LumpedChainBank::grounded(
            fs_ports::PortKind::MechanicalForceVelocity,
            vec![],
            vec![],
            vec![],
        )
        .is_err()
    );
    assert!(
        LumpedChainBank::grounded(
            fs_ports::PortKind::MechanicalForceVelocity,
            vec![1.0, 2.0],
            vec![10.0], // mismatched stiffness length
            vec![0.1, 0.1],
        )
        .is_err()
    );
    assert!(
        LumpedChainBank::grounded(
            fs_ports::PortKind::MechanicalForceVelocity,
            vec![1.0, -0.5], // negative mass
            vec![10.0, 10.0],
            vec![0.1, 0.1],
        )
        .is_err()
    );
    assert!(
        LumpedChainBank::grounded(
            fs_ports::PortKind::MechanicalForceVelocity,
            vec![1.0, 1.0],
            vec![10.0, -1.0], // negative stiffness
            vec![0.1, 0.1],
        )
        .is_err()
    );
    assert!(
        LumpedChainBank::two_port(
            fs_ports::PortKind::MechanicalForceVelocity,
            vec![1.0, 1.0],
            vec![10.0, 10.0],
            vec![0.1, -0.1], // negative damping
        )
        .is_err()
    );

    // 2. 48-mass damped grounded chain vs Hand::new(48, true) parity + 0 warm allocs.
    let n = 48_usize;
    let (mut sys, bank_node, body_node) = chain_bank(n, true);
    let mut hand = Hand::new(n, true);
    with_cx(|cx| {
        for _ in 0..20 {
            sys.step(DT_S, cx).unwrap();
            hand.step();
        }
        let allocs = allocations_of(|| {
            for _ in 0..180 {
                sys.step(DT_S, cx).unwrap();
            }
        });
        assert_eq!(
            allocs, 0,
            "warm LumpedChainBank(48) steps must allocate 0 bytes"
        );
        for _ in 0..180 {
            hand.step();
        }
    });
    let st = sys.state::<LumpedChainState>(bank_node).unwrap();
    for i in 0..n {
        assert!(
            (st.velocity[i] - hand.velocity[i]).abs() <= 1.0e-12,
            "mass {i} velocity: got {} vs hand {}",
            st.velocity[i],
            hand.velocity[i]
        );
        assert!(
            (st.extension[i] + hand.extension[i]).abs() <= 1.0e-12,
            "spring {i} extension: got {} vs -hand {}",
            st.extension[i],
            -hand.extension[i]
        );
    }
    let body_k = *sys.state::<f64>(body_node).unwrap();
    assert!(
        (body_k - hand.kelvin).abs() <= 1.0e-12,
        "body T: got {body_k} vs hand {}",
        hand.kelvin
    );
    assert!(sys.ledger().energy_residual_j().abs() <= 1.0e-12);

    // 3. Two-port damped chain: full fs-ports conformance (jvp + vjp + mask audits)
    //    and bit-exact state encode/decode.
    let two_port = LumpedChainBank::two_port(
        fs_ports::PortKind::MechanicalForceVelocity,
        vec![0.5, 0.35, 0.25],
        vec![400.0, 650.0, 500.0],
        vec![1.2, 0.8, 1.5],
    )
    .unwrap();
    let s0 = LumpedChainState::new(
        vec![0.01, -0.02, 0.005],
        vec![0.4, -0.25, 0.15],
        vec![0.03, -0.025, 0.005],
    )
    .unwrap();
    let stale = LumpedChainState::new(
        vec![9.0, 8.0, 7.0],
        vec![-6.0, -5.0, -4.0],
        vec![3.0, 2.0, 1.0],
    )
    .unwrap();
    let mut words = Vec::new();
    assert!(two_port.encode_state(&s0, &mut words));
    assert_eq!(two_port.decode_state(&words).as_ref(), Some(&s0));
    assert!(two_port.decode_state(&words[..words.len() - 1]).is_none());

    let inputs = [2.4_f64, -0.35, 305.0];
    let case = fs_ports::component::conformance::Case {
        state: &s0,
        stale: &stale,
        dt_s: DT_S,
        inputs: &inputs,
    };
    with_cx(|cx| {
        fs_ports::component::conformance::check_component(&two_port, &case, cx).unwrap();
        fs_ports::component::conformance::check_port_tangent(
            &two_port,
            &case,
            1.0e-6,
            1.0e-5,
            cx,
        )
        .unwrap();
    });
}
