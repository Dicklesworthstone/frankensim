//! Fixed-support packet on the shared composition kernel.
//!
//! Four owners advance on a common clock. The leaf sees the accepted
//! contact position at the beginning of a sample. Its load is held for
//! that sample, including the step on which it escapes. This sampled
//! feedback needs no per-mode Newton solve. As in the fixed worklet,
//! support mobility is already in the poles. The one-way board is an
//! observation driven by a separate ideal source. Its work is reported
//! separately so it cannot be mistaken for a second load on the wires.

use super::{
    BLOCK, Bank, LOW, PlateMode, RATE, TransverseMode, WIDTH, WIRES, Wire, compact, transverse,
};
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_ports::StableId;
use fs_ports::component::{Class, Component, PortRole, PortSpec, Proposal, Receipt};
use fs_system::ledger::Sum;
use fs_system::{NodeId, System, SystemBuilder};
use std::cell::RefCell;
use std::num::NonZeroUsize;
use std::rc::Rc;

const DT: f64 = 1. / RATE;
const AMBIENT_K: f64 = 293.15;

fn input(id: &str, n: usize) -> PortSpec {
    PortSpec::signal_in(StableId::new(id).unwrap(), NonZeroUsize::new(n).unwrap())
}

fn output(id: &str, n: usize) -> PortSpec {
    PortSpec::signal_out(StableId::new(id).unwrap(), NonZeroUsize::new(n).unwrap())
}

fn heat() -> PortSpec {
    PortSpec::heat(StableId::new("heat").unwrap(), PortRole::EffortIn).unwrap()
}

fn clock(dt: f64, cx: &Cx<'_>) -> Result<(), &'static str> {
    cx.checkpoint().map_err(|_| "cancelled")?;
    if dt != DT {
        return Err("a prepared modal transition needs its original clock");
    }
    Ok(())
}

// A kinematic controller. Every accepted sample reads (strike velocity,
// key-up, still moving, contact x and y) and publishes (Fx, Fy, drag, gate).
// The geometry is the existing finite cantilever, not a scheduled impulse.
struct Detents([PortSpec; 2]);

impl Component for Detents {
    type State = Vec<Wire>;
    type Error = &'static str;

    fn ports(&self) -> &[PortSpec] {
        &self.0
    }
    fn class(&self) -> Class {
        Class::NonSmooth
    }
    fn stored_energy_j(&self, _: &Self::State) -> Result<f64, Self::Error> {
        Ok(0.)
    }

    fn propose(
        &self,
        old: &Self::State,
        dt: f64,
        inputs: &[f64],
        new: &mut Self::State,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, Self::Error> {
        clock(dt, cx)?;
        for (i, w) in new.iter_mut().enumerate() {
            let event = &inputs[5 * i..][..5];
            let drive = &mut outputs[4 * i..][..4];
            // Candidate slots may contain a refused stroke. The modal
            // vectors were moved to the span owner at admission.
            w.clone_from(&old[i]);
            if event[0] == 0. && event[2] == 0. {
                drive.fill(0.);
                w.active = false;
                continue;
            }
            if event[0] > 0. {
                w.press(event[0]);
            }
            if event[1] != 0. {
                w.held = false;
            }
            let (h, shut) = w.advance_stroke();
            let [x, y] = w.contact_force(h, Some([event[3], event[4]]));
            let may_stop = !w.held && w.travel == 0. && w.age % 256 == 0;
            drive.copy_from_slice(&[x, y, shut, if may_stop { 2. } else { 1. }]);
        }
        Ok(Proposal::Step(Receipt::lossless(0., 0.)))
    }
}

// Each driven body includes an ideal force source. Its stored account
// decreases by F dot delta-x. The work is evaluated at the point of
// application in SI, independently of the two modal energy sums.
// The exact held-force transition and damper can only lose energy in
// coordinates relative to the loaded equilibrium. Reject any gain beyond
// roundoff. A discarded sub-threshold tail is numerical loss, not heat.
fn account(
    before: f64,
    after: f64,
    work: f64,
    discarded: f64,
    source: &mut Sum,
    kelvin: f64,
    heat_w: &mut f64,
) -> Result<Proposal, &'static str> {
    let change = after - before - work;
    let dissipated = -change - discarded;
    let scale = before + after + work.abs() + discarded;
    let rounding = 512. * f64::EPSILON * scale;
    if !scale.is_finite() || dissipated < -rounding || !(kelvin.is_finite() && kelvin > 0.) {
        return Err("nonpassive modal step or invalid heat sink");
    }
    let tolerance = rounding + 8. * f64::EPSILON * source.value().abs();
    source.add(-work);
    let loss = dissipated.max(0.);
    *heat_w = -loss * RATE;
    Ok(Proposal::Step(Receipt {
        dissipated_j: loss,
        numerical_loss_j: discarded,
        entropy_generated_j_per_k: loss / kelvin,
        ..Receipt::lossless(change, tolerance)
    }))
}

struct Span {
    // A cam can be moving before its first contact. Keep clocking the
    // detent, but leave the resting modes implicit until a load arrives.
    active: bool,
    modes: Vec<TransverseMode>,
    contact: Option<[f64; 2]>,
}

impl Span {
    fn displacement(&self) -> [f64; 2] {
        self.contact
            .unwrap_or_else(|| transverse::displacement(&self.modes))
    }
}

impl Clone for Span {
    fn clone(&self) -> Self {
        let mut modes = Vec::with_capacity(self.modes.capacity());
        modes.extend_from_slice(&self.modes);
        Self {
            active: self.active,
            modes,
            contact: self.contact,
        }
    }
}

#[derive(Clone)]
struct SpanState {
    spans: Vec<Span>,
    // Sum of the retained modal energies, measured from the modes themselves
    // in wire order. This travels with the accepted state on swaps and retries.
    mechanical_j: f64,
    source: Sum,
}

struct Spans {
    ports: [PortSpec; 4],
    at_rest: Vec<Vec<TransverseMode>>,
}

impl Component for Spans {
    type State = SpanState;
    type Error = &'static str;

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }
    fn class(&self) -> Class {
        Class::NonSmooth
    }
    fn stored_energy_j(&self, s: &SpanState) -> Result<f64, Self::Error> {
        Ok(s.mechanical_j + s.source.value())
    }

    fn propose(
        &self,
        old: &SpanState,
        dt: f64,
        inputs: &[f64],
        new: &mut SpanState,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, Self::Error> {
        clock(dt, cx)?;
        let (forces, tail) = outputs.split_at_mut(2 * WIRES);
        let mut direct = [0.; 2];
        let (mut work, mut discarded) = (0., 0.);
        let mut retained = -0.0; // Same identity as Sum<f64> for an empty bank.
        for (i, next) in new.spans.iter_mut().enumerate() {
            let drive = &inputs[4 * i..][..4];
            let reaction = &mut forces[2 * i..][..2];
            next.active = drive[3] != 0.;
            next.modes.clear();
            next.contact = None;
            if !next.active {
                reaction.fill(0.);
                continue;
            }
            cx.checkpoint().map_err(|_| "cancelled")?;
            let force = [drive[0], drive[1]];
            let accepted = &old.spans[i];
            let start = if accepted.modes.is_empty() {
                if force == [0.; 2] {
                    reaction.fill(0.);
                    next.active = drive[3] != 2.;
                    if next.active {
                        retained += 0.; // A resting wire has positive zero energy.
                    }
                    continue;
                }
                &self.at_rest[i]
            } else {
                &accepted.modes
            };
            next.modes.extend_from_slice(start);
            let pull = transverse::advance(&mut next.modes, force, drive[2], &mut direct);
            reaction.copy_from_slice(&pull);
            if force != [0.; 2] {
                let a = accepted.displacement();
                let b = transverse::displacement(&next.modes);
                // The next held force starts at the end of this one.
                next.contact = Some(b);
                work += force[0] * (b[0] - a[0]) + force[1] * (b[1] - a[1]);
            }
            let energy = transverse::energy(&next.modes);
            if drive[3] == 2. && energy < 1e-14 {
                discarded += energy;
                next.active = false;
                next.contact = None;
                next.modes.clear();
            } else {
                retained += energy;
            }
        }
        tail[..2].copy_from_slice(&direct);
        new.mechanical_j = retained;
        new.source = old.source;
        account(
            old.mechanical_j,
            new.mechanical_j,
            work,
            discarded,
            &mut new.source,
            inputs[4 * WIRES],
            &mut tail[2],
        )
    }
}

// The packet stores two projections per attachment. Preserve the grouped
// normal/rolling sum from the live solver, including its summation order.
struct Bridge {
    ports: [PortSpec; 2],
    feet: Vec<[[f64; LOW]; 2]>,
}

impl Component for Bridge {
    type State = ();
    type Error = &'static str;

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }
    fn class(&self) -> Class {
        Class::ExactLinear
    }
    fn stored_energy_j(&self, _: &()) -> Result<f64, Self::Error> {
        Ok(0.)
    }

    fn propose(
        &self,
        _: &(),
        dt: f64,
        inputs: &[f64],
        _: &mut (),
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, Self::Error> {
        clock(dt, cx)?;
        outputs.fill(0.);
        for ([n, r], foot) in inputs.as_chunks::<2>().0.iter().zip(&self.feet) {
            if *n != 0. || *r != 0. {
                for (j, f) in outputs.iter_mut().enumerate() {
                    *f += n * foot[0][j] + r * foot[1][j];
                }
            }
        }
        Ok(Proposal::Step(Receipt::lossless(0., 0.)))
    }
}

#[derive(Clone)]
struct BoardState {
    modes: Vec<PlateMode>,
    source: Sum,
    pressure: [f64; 2],
}

impl BoardState {
    fn energy(&self) -> f64 {
        0.5 * self
            .modes
            .iter()
            .map(|m| m.motion.u * m.motion.u + m.motion.v * m.motion.v)
            .sum::<f64>()
    }
}

struct Board([PortSpec; 3]);

impl Component for Board {
    type State = BoardState;
    type Error = &'static str;

    fn ports(&self) -> &[PortSpec] {
        &self.0
    }
    fn class(&self) -> Class {
        Class::Smooth
    }
    fn stored_energy_j(&self, s: &BoardState) -> Result<f64, Self::Error> {
        Ok(s.energy() + s.source.value())
    }

    fn propose(
        &self,
        old: &BoardState,
        dt: f64,
        inputs: &[f64],
        new: &mut BoardState,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, Self::Error> {
        clock(dt, cx)?;
        new.pressure = [inputs[LOW], inputs[LOW + 1]];
        new.modes.copy_from_slice(&old.modes);
        let mut work = 0.;
        for (mode, &force) in new.modes.iter_mut().zip(inputs) {
            let start = mode.motion.u;
            mode.step(force, &mut new.pressure);
            work += (force / mode.w) * (mode.motion.u - start);
        }
        new.source = old.source;
        account(
            old.energy(),
            new.energy(),
            work,
            0.,
            &mut new.source,
            inputs[LOW + 2],
            &mut outputs[0],
        )
    }
}

/// An admitted fixed-support packet. All four mechanical/observation owners
/// publish together. Only the receiver delay lines live outside the graph.
pub struct Performance {
    system: System,
    detents: NodeId,
    spans: NodeId,
    board: NodeId,
    commands: Rc<RefCell<Vec<[f64; 5]>>>,
    room: compact::Reflections<2>,
    gate: CancelGate,
    pool: ArenaPool,
    seed: u64,
}

impl Performance {
    /// Admit the same 112 construction rows and fixed-bridge coefficients
    /// as the six-entry worklet. Moving-end and stop tables are not supported.
    pub fn load(geometry: &[f64], ports: &[f32], seed: u64) -> Result<Self, String> {
        let mut bank = Bank::allocate();
        if geometry.len() != WIRES * WIDTH || ports.len() > bank.ports.len() {
            return Err("incorrect geometry or mobility table length".into());
        }
        bank.geometry.copy_from_slice(geometry);
        bank.ports[..ports.len()].copy_from_slice(ports);
        if !bank.prepare(ports.len()) {
            return Err("invalid fixed-support construction".into());
        }
        Self::compose(bank, seed).map_err(|e| format!("modal assembly: {e:?}"))
    }

    fn compose(mut bank: Bank, seed: u64) -> Result<Self, fs_system::AdmissionError> {
        let mut b = SystemBuilder::new();
        let at_rest: Vec<_> = bank
            .wires
            .iter_mut()
            .map(|w| std::mem::take(&mut w.modes))
            .collect();
        let spans = at_rest
            .iter()
            .map(|row| Span {
                active: false,
                modes: Vec::with_capacity(row.len()),
                contact: None,
            })
            .collect();
        let drive = b.add(
            "detents",
            Detents([input("stroke", WIRES * 5), output("drive", WIRES * 4)]),
            bank.wires,
        )?;
        let wires = b.add(
            "spans",
            Spans {
                ports: [
                    input("drive", WIRES * 4),
                    output("reaction", WIRES * 2),
                    output("direct", 2),
                    heat(),
                ],
                at_rest,
            },
            SpanState {
                spans,
                mechanical_j: -0.0,
                source: Sum::default(),
            },
        )?;
        let bridge = b.add(
            "bridge",
            Bridge {
                ports: [input("reaction", WIRES * 2), output("loads", LOW)],
                feet: bank.feet,
            },
            (),
        )?;
        let board = b.add(
            "board",
            Board([input("loads", LOW), input("direct", 2), heat()]),
            BoardState {
                modes: bank.board,
                pressure: [0.; 2],
                source: Sum::default(),
            },
        )?;
        for (from, to, signal) in [
            (drive, wires, "drive"),
            (wires, bridge, "reaction"),
            (bridge, board, "loads"),
            (wires, board, "direct"),
        ] {
            b.signal(b.port(from, signal)?, b.port(to, signal)?)?;
        }
        for node in [wires, board] {
            b.boundary(b.port(node, "heat")?, Box::new(|_, _, t| t[0] = AMBIENT_K))?;
        }
        let commands = Rc::new(RefCell::new(vec![[0.; 5]; WIRES]));
        let sampled = commands.clone();
        b.boundary(
            b.port(drive, "stroke")?,
            Box::new(move |_, _, out| {
                out.copy_from_slice(sampled.borrow().as_flattened());
            }),
        )?;
        Ok(Self {
            system: b.seal()?,
            detents: drive,
            spans: wires,
            board,
            commands,
            room: bank.room,
            gate: CancelGate::new_clock_free(),
            pool: ArenaPool::new(ArenaConfig::default()),
            seed,
        })
    }

    /// Latch a strike or release for the next accepted sample. A release on
    /// the strike frame still lets the leaf finish its stroke.
    pub fn key(&self, midi: usize, velocity: f64, ranks: u32) -> Result<(), &'static str> {
        if !(midi == 0 || (36..36 + WIRES / 2).contains(&midi))
            || !(0.0..=1.).contains(&velocity)
            || ranks > 3
        {
            return Err("invalid key, velocity or register");
        }
        for (i, event) in self.commands.borrow_mut().iter_mut().enumerate() {
            if midi == 0 || i / 2 + 36 == midi {
                if midi != 0 && velocity > 0. && ranks & (1 << (i % 2)) != 0 {
                    event[0] = velocity;
                    event[1] = 0.;
                } else {
                    event[1] = 1.;
                }
            }
        }
        Ok(())
    }

    /// Render up to 128 frames, with one fixed 3 Pa full scale per channel.
    /// On a rejected step, preserve the accepted prefix and silence the rest.
    pub fn render(&mut self, left: &mut [f32], right: &mut [f32]) -> Result<(), String> {
        if left.len() != right.len() || left.len() > BLOCK {
            return Err("expected equal channels of at most 128 samples".into());
        }
        if left.is_empty() {
            return Ok(());
        }
        let mut direct = [[0.; 2]; BLOCK];
        let mut used = 0;
        let result = self.pool.scope(|arena| {
            let key = StreamKey {
                seed: self.seed,
                kernel_id: 208,
                tile: self.system.steps(),
                iteration: 0,
            };
            let cx = Cx::new(
                &self.gate,
                arena,
                key,
                Budget::INFINITE,
                ExecMode::Deterministic,
            );
            for p in &mut direct[..left.len()] {
                // The contact point is sampled before the held-force update.
                // Latch it once so every trial sees the same accepted state.
                let spans = self.system.state::<SpanState>(self.spans).unwrap();
                let detents = self.system.state::<Vec<Wire>>(self.detents).unwrap();
                for ((cmd, s), w) in self
                    .commands
                    .borrow_mut()
                    .iter_mut()
                    .zip(&spans.spans)
                    .zip(detents)
                {
                    cmd[2] = if s.active { 1. } else { 0. };
                    let point = if cmd[0] > 0. || w.loaded {
                        s.displacement()
                    } else {
                        [0.; 2]
                    };
                    cmd[3..].copy_from_slice(&point);
                }
                self.system
                    .step(DT, &cx)
                    .map_err(|e| format!("sample {}: {e:?}", self.system.steps()))?;
                *p = self
                    .system
                    .state::<BoardState>(self.board)
                    .unwrap()
                    .pressure;
                used += 1;
                if used == 1 {
                    for cmd in self.commands.borrow_mut().iter_mut() {
                        cmd[..2].fill(0.);
                    }
                }
            }
            Ok(())
        });
        assert!(self.room.receive(&mut direct[..used]));
        for (i, (l, r)) in left.iter_mut().zip(right).enumerate() {
            *l = (direct[i][0] / 3.) as f32;
            *r = (direct[i][1] / 3.) as f32;
        }
        result
    }

    /// Accepted kernel for ledger inspection and performance attribution.
    pub fn system(&self) -> &System {
        &self.system
    }

    /// Mechanical energies, corresponding drive work, dissipated energy,
    /// discarded tails and the kernel's signed balance defect, all in J.
    pub fn energies_j(&self) -> [f64; 7] {
        let wires = self.system.state::<SpanState>(self.spans).unwrap();
        let board = self.system.state::<BoardState>(self.board).unwrap();
        let ledger = self.system.ledger();
        [
            wires.mechanical_j,
            board.energy(),
            -wires.source.value(),
            -board.source.value(),
            ledger.total_dissipated_j(),
            ledger.numerical_loss_j(),
            ledger.energy_residual_j(),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::CONSTRUCTION;

    fn fixture() -> (Bank, Performance) {
        let mut original = Bank::allocate();
        for row in original.geometry.chunks_exact_mut(WIDTH) {
            row.copy_from_slice(&CONSTRUCTION);
        }
        for (j, pole) in original.ports[..LOW * 6].chunks_exact_mut(6).enumerate() {
            pole.copy_from_slice(&[2000. + j as f32, 2., 0.02, 0., 0., 0.01]);
        }
        original.ports[6 * LOW] = 1.;
        original.ports[8 * LOW + 1] = 0.25;
        let fixed = LOW * (6 + 2 * WIRES);
        let modes = Wire::new(&CONSTRUCTION, &mut &original.ports[fixed..])
            .unwrap()
            .modes
            .len();
        let count = fixed + WIRES * 12 * modes;
        let k = Performance::load(&original.geometry, &original.ports[..count], 9).unwrap();
        assert!(original.prepare(count));
        (original, k)
    }

    #[test]
    fn g0_retry_drops_a_stale_stroke_and_transfer() {
        use fs_ports::component::conformance::{Case, check_component};
        let (reference, k) = fixture();
        let old = k.system.state::<Vec<Wire>>(k.detents).unwrap();
        let mut candidate = old.clone();
        candidate[0].press(1.);
        candidate[0].advance_stroke();
        let controller = Detents([input("stroke", WIRES * 5), output("drive", WIRES * 4)]);
        let bridge = Bridge {
            ports: [input("reaction", WIRES * 2), output("loads", LOW)],
            feet: reference.feet,
        };
        let mut reaction = [0.; 2 * WIRES];
        reaction[..2].copy_from_slice(&[0.3, -0.4]);
        k.pool.scope(|arena| {
            let cx = Cx::new(
                &k.gate,
                arena,
                StreamKey {
                    seed: 9,
                    kernel_id: 208,
                    tile: 0,
                    iteration: 0,
                },
                Budget::INFINITE,
                ExecMode::Deterministic,
            );
            let mut drive = [f64::NAN; WIRES * 4];
            controller
                .propose(old, DT, &[0.; WIRES * 5], &mut candidate, &mut drive, &cx)
                .unwrap();
            assert!(!candidate[0].held && !candidate[0].loaded);
            assert_eq!(candidate[0].travel, 0.);
            assert_eq!(drive, [0.; WIRES * 4]);
            check_component(
                &bridge,
                &Case {
                    state: &(),
                    stale: &(),
                    dt_s: DT,
                    inputs: &reaction,
                },
                &cx,
            )
            .unwrap();
        });
    }

    #[test]
    fn g3_g5_same_packet_contact_escape_decay_and_restrike() {
        let (mut reference, mut k) = fixture();
        assert_eq!(k.system().plan_shape(), (4, 0));
        let mut seen = [false; 2];
        let mut ringing = false;
        for (v, ranks, frames) in [(0.7, 1, 2500), (0., 1, 1711), (0.9, 3, 2300)] {
            reference.key(36, v, ranks);
            k.key(36, v, ranks).unwrap();
            let mut remaining = frames;
            while remaining > 0 {
                let n = remaining.min(BLOCK);
                let free = reference.wires[..2].iter().all(|w| !w.loaded);
                let previous = k.energies_j()[0];
                reference.render(n);
                let mut l = [0.; BLOCK];
                let mut r = [0.; BLOCK];
                for (x, y) in l[..n].chunks_mut(37).zip(r[..n].chunks_mut(37)) {
                    k.render(x, y).unwrap();
                }
                assert_eq!(&l[..n], &reference.output[..n]);
                assert_eq!(&r[..n], &reference.output[BLOCK..BLOCK + n]);
                for (active, channel) in seen.iter_mut().zip([l, r]) {
                    *active |= channel.iter().any(|x| x.abs() > 1e-8);
                }
                let [e, b, a, f, heat, discarded, defect] = k.energies_j();
                let measured: f64 = reference
                    .wires
                    .iter()
                    .filter(|w| w.active)
                    .map(Wire::energy)
                    .sum();
                assert_eq!(e.to_bits(), measured.to_bits());
                assert!((a + f - e - b - heat - discarded).abs() < 1e-12);
                assert!(defect.abs() < 1e-12);
                if free && previous > 1e-9 {
                    ringing = true;
                    assert!(
                        e <= previous,
                        "undriven span gained energy: {previous} -> {e}"
                    );
                }
                remaining -= n;
            }
        }
        assert_eq!(seen, [true; 2]);
        assert!(ringing);
        assert_eq!(k.system().steps(), 6511);
    }

    #[test]
    fn g5_sixty_four_wires_keep_the_live_sum_order() {
        let (mut reference, mut k) = fixture();
        for key in 36..68 {
            reference.key(key, 0.7, 3);
            k.key(key, 0.7, 3).unwrap();
        }
        // Instant is unavailable on wasm32-unknown-unknown. The audio and
        // energy checks apply to the browser kernel as well as native builds.
        let timed = !cfg!(target_arch = "wasm32");
        k.system.set_block_timing_enabled(timed);
        let mut total_ns = 0;
        let mut left = [0.; BLOCK];
        let mut right = left;
        for _ in 0..24 {
            reference.render(BLOCK);
            let start = timed.then(std::time::Instant::now);
            k.render(&mut left, &mut right).unwrap();
            if let Some(start) = start {
                total_ns += start.elapsed().as_nanos();
            }
            assert_eq!(left, reference.output[..BLOCK]);
            assert_eq!(right, reference.output[BLOCK..2 * BLOCK]);
        }
        assert!(k.energies_j()[0] > 0.);
        if timed {
            let owners = k.system.block_timings_ns();
            assert_eq!(owners.len(), 4);
            eprintln!(
                "64 wires, {} frames, detents/spans/bridge/board {owners:?} ns, total {total_ns} ns",
                24 * BLOCK
            );
        }
    }

    #[test]
    fn g4_refused_and_cancelled_intervals_preserve_publication() {
        let (_, mut k) = fixture();
        assert!(k.key(36, f64::NAN, 1).is_err());
        k.key(36, 0.8, 3).unwrap();
        assert!(k.render(&mut [0.; 1], &mut [0.; 2]).is_err());
        k.render(&mut [], &mut []).unwrap();
        assert_eq!(k.system().steps(), 0);
        k.render(&mut [0.; BLOCK], &mut [0.; BLOCK]).unwrap();
        let spans = &k.system.state::<SpanState>(k.spans).unwrap().spans;
        assert!(spans[..2].iter().all(|s| s.active && s.modes.is_empty()));
        assert!(spans[2..].iter().all(|s| !s.active));
        for _ in 1..9 {
            k.render(&mut [0.; BLOCK], &mut [0.; BLOCK]).unwrap();
        }
        let energies = k.energies_j();
        assert!(energies[0] > 0.);
        k.gate.request();
        let mut l = [1.; BLOCK];
        let mut r = l;
        assert!(k.render(&mut l, &mut r).is_err());
        assert_eq!(l, [0.; BLOCK]);
        assert_eq!(r, l);
        assert_eq!(k.system().steps(), (9 * BLOCK) as u64);
        assert_eq!(k.energies_j(), energies);
    }
}
