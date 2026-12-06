//! Durable snapshots (bead rc-1109 .5.4, item 4): a system sealed in an
//! fs-exec v2 envelope resumes in another process on the trajectory it would
//! have followed, forks into systems that go on alone, and is refused, with
//! nothing changed, by a system of another problem.

use std::fmt::Write as _;
use std::io::{Read as _, Write as _};
use std::marker::PhantomData;
use std::process::{Command, Stdio};
use std::sync::LazyLock;

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_blake3::identity::{
    Admitted, AuthorityAdmitter, AuthorityRef, AuthorityVerifier, CanonicalLimits, CanonicalSchema,
    ContentId, ExternalAnchorRef, FieldSpec, IdentityReceipt, KeyPolicyId, Presented,
    StrongIdentity, Verified, VerifierId, WireType,
};
use fs_exec::solver::SolverStateV2;
use fs_exec::solver::snapshot_v2::{
    self, ExpectedResumeContextV2, PausedSnapshotBoundaryV2, SnapshotAlgorithmIdV2,
    SnapshotAuthoritySubjectIdV2, SnapshotBudgetStateIdV2, SnapshotDecoderV2,
    SnapshotDeterminismV2, SnapshotEncoderV2, SnapshotExecutionFingerprintIdV2, SnapshotLimitsV2,
    SnapshotPauseRequestIdV2, SnapshotProvenanceIdV2, SnapshotRngCounterIdV2,
    SnapshotStateCodecIdV2, SnapshotStateSchemaIdV2, SnapshotStateTypeIdV2, SnapshotV2Error,
    StateIdentityCharterV2,
};
use fs_exec::{Budget, CancelGate, Cx, DrainTracker, ExecMode, RunId, StreamKey};
use fs_ports::PortKind;
use fs_ports::component::{Class, Component, EndOfStep, PortSpec, PortTangent, Proposal, Receipt};
use fs_system::elements::{
    Admittance, Conductance, Damper, FlowSource, Force, GasContents, GasVolume, Gyrator,
    HeatCapacity, Heater, Mass, Motion, Restriction, SourceAccount, Spring, Storage, Waveform,
};
use fs_system::ledger::Sum;
use fs_system::{NodeId, PortRef, RouteTemperature, System, SystemBuilder, SystemImage, heat_sink};

/// The variable that makes a run of this binary the resumed child.
const CHILD: &str = "FS_SYSTEM_SNAPSHOT_CHILD";

#[path = "snapshots/element_codecs.rs"]
mod element_codecs;

fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let pool = ArenaPool::new(ArenaConfig::default());
    pool.scope(|arena| {
        let gate = CancelGate::new_clock_free();
        let key = StreamKey {
            seed: 13,
            kernel_id: 37,
            tile: 0,
            iteration: 0,
        };
        let cx = Cx::new(&gate, arena, key, Budget::INFINITE, ExecMode::Deterministic);
        f(&cx)
    })
}

fn limits() -> SnapshotLimitsV2 {
    SnapshotLimitsV2::new(
        1 << 22,
        4_096,
        CanonicalLimits::new(16_384, 4_096, 32, 32, 64),
        1 << 16,
        1 << 22,
        4_096,
    )
}

/// The pause boundary of a run whose one worker drained, as the executor
/// mints it. The same run and counts give the same boundary in any process.
fn paused() -> PausedSnapshotBoundaryV2 {
    let gate = CancelGate::new_clock_free();
    let tracker = DrainTracker::new(RunId(17), &gate);
    let worker = tracker.register_worker().expect("worker registers");
    gate.request();
    drop(worker);
    let report = tracker.finalize().expect("run drained");
    PausedSnapshotBoundaryV2::from_drain_report(
        report,
        SnapshotPauseRequestIdV2::from_bytes([0x5A; 32]),
        1,
    )
}

/// The context a snapshot of `system` is sealed and opened under.
fn context(system: &System) -> ExpectedResumeContextV2 {
    context_as::<SystemImage>(system)
}

/// The same context for a state type `S`.
fn context_as<S: SolverStateV2>(system: &System) -> ExpectedResumeContextV2 {
    ExpectedResumeContextV2::for_paused_state::<S>(
        SnapshotAlgorithmIdV2::from_bytes([0xA1; 32]),
        1,
        system.problem_id(),
        SnapshotRngCounterIdV2::from_bytes([0; 32]),
        SnapshotDeterminismV2::Deterministic,
        SnapshotExecutionFingerprintIdV2::from_bytes([0xE1; 32]),
        SnapshotBudgetStateIdV2::from_bytes([0xB1; 32]),
        SnapshotProvenanceIdV2::from_bytes([0xC1; 32]),
        paused(),
    )
}

/// Open by the root the sealer kept: the route inside one process.
fn opened_here(
    sealed: &snapshot_v2::SealedSnapshotV2,
) -> snapshot_v2::OpenedSnapshotV2<SystemImage> {
    SystemImage::unseal_v2_expected(sealed.bytes(), &sealed.expectation(), limits(), || false)
        .expect("the kept root opens the snapshot")
}

// ---------------------------------------------------------------------------
// Test members for missing-codec and owner-decoder refusal paths
// ---------------------------------------------------------------------------

/// Deliberately hide an element's codec so that NoCodec remains covered
/// after the native elements all acquire their own codecs.
struct Uncoded<C> {
    element: C,
}

impl<C: Component> Component for Uncoded<C> {
    type State = C::State;
    type Error = C::Error;

    fn ports(&self) -> &[PortSpec] {
        self.element.ports()
    }

    fn class(&self) -> Class {
        self.element.class()
    }

    fn stored_energy_j(&self, state: &C::State) -> Result<f64, C::Error> {
        self.element.stored_energy_j(state)
    }

    fn stored_mass_kg(&self, state: &C::State) -> Result<Option<f64>, C::Error> {
        self.element.stored_mass_kg(state)
    }

    fn stored_entropy_j_per_k(&self, state: &C::State) -> Result<Option<f64>, C::Error> {
        self.element.stored_entropy_j_per_k(state)
    }

    fn stored_carried_quantity(
        &self,
        state: &C::State,
        carried: usize,
    ) -> Result<Option<f64>, C::Error> {
        self.element.stored_carried_quantity(state, carried)
    }

    fn limit_dt_s(&self, state: &C::State, proposed_s: f64) -> Result<f64, C::Error> {
        self.element.limit_dt_s(state, proposed_s)
    }

    fn next_event_s(&self, state: &C::State) -> Option<f64> {
        self.element.next_event_s(state)
    }

    fn end_of_step(&self, port: usize) -> EndOfStep {
        self.element.end_of_step(port)
    }

    fn propose(
        &self,
        old: &C::State,
        dt_s: f64,
        inputs: &[f64],
        new: &mut C::State,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, C::Error> {
        self.element.propose(old, dt_s, inputs, new, outputs, cx)
    }

    fn admit(&self, old: &C::State, new: &C::State, receipt: &Receipt) -> Result<(), C::Error> {
        self.element.admit(old, new, receipt)
    }
}

impl<C: PortTangent> PortTangent for Uncoded<C> {
    fn jvp(
        &self,
        old: &C::State,
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), C::Error> {
        self.element.jvp(old, dt_s, inputs, d_inputs, d_outputs, cx)
    }

    fn vjp(
        &self,
        old: &C::State,
        dt_s: f64,
        inputs: &[f64],
        bar_outputs: &[f64],
        bar_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), C::Error> {
        self.element
            .vjp(old, dt_s, inputs, bar_outputs, bar_inputs, cx)
    }
}

#[derive(Debug, PartialEq, Eq)]
struct Refused;

/// A member without ports that records the bits of every accepted step
/// length: a state whose number of words grows with the run.
struct Recorder;

impl Component for Recorder {
    type State = Vec<u64>;
    type Error = Refused;

    fn ports(&self) -> &[PortSpec] {
        &[]
    }

    fn class(&self) -> Class {
        Class::ExactLinear
    }

    fn stored_energy_j(&self, _state: &Vec<u64>) -> Result<f64, Refused> {
        Ok(0.0)
    }

    fn propose(
        &self,
        old: &Vec<u64>,
        dt_s: f64,
        _inputs: &[f64],
        new: &mut Vec<u64>,
        _outputs: &mut [f64],
        _cx: &Cx<'_>,
    ) -> Result<Proposal, Refused> {
        new.clone_from(old);
        new.push(dt_s.to_bits());
        Ok(Proposal::Step(Receipt::lossless(0.0, 0.0)))
    }

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-system::tests::snapshots",
        state_family: "recorder",
        schema_grammar: "the bits of each accepted step length, in order",
        codec_grammar: "one u64 word per step",
        codec_version: 1,
    });

    fn encode_state(&self, state: &Vec<u64>, words: &mut Vec<u64>) -> bool {
        words.extend(state);
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<Vec<u64>> {
        Some(words.to_vec())
    }
}

/// The charter of a [`Window`].
trait Tag {
    const CHARTER: StateIdentityCharterV2;
}

enum TagA {}
enum TagB {}

impl Tag for TagA {
    const CHARTER: StateIdentityCharterV2 = StateIdentityCharterV2 {
        owner: "fs-system::tests::snapshots",
        state_family: "window-a",
        schema_grammar: "width u64 values",
        codec_grammar: "width u64 words",
        codec_version: 1,
    };
}

impl Tag for TagB {
    const CHARTER: StateIdentityCharterV2 = StateIdentityCharterV2 {
        owner: "fs-system::tests::snapshots",
        state_family: "window-b",
        schema_grammar: "width u64 values",
        codec_grammar: "width u64 words",
        codec_version: 1,
    };
}

/// A member holding `width` words that leaves its width out of its
/// identity on purpose, so that a system of another width is of the same
/// problem and only the member's own decode can refuse.
struct Window<T> {
    width: usize,
    tag: PhantomData<T>,
}

impl<T> Window<T> {
    fn new(width: usize) -> Self {
        Self {
            width,
            tag: PhantomData,
        }
    }
}

impl<T: Tag> Component for Window<T> {
    type State = Vec<u64>;
    type Error = Refused;

    fn ports(&self) -> &[PortSpec] {
        &[]
    }

    fn class(&self) -> Class {
        Class::ExactLinear
    }

    fn stored_energy_j(&self, _state: &Vec<u64>) -> Result<f64, Refused> {
        Ok(0.0)
    }

    fn propose(
        &self,
        old: &Vec<u64>,
        _dt_s: f64,
        _inputs: &[f64],
        new: &mut Vec<u64>,
        _outputs: &mut [f64],
        _cx: &Cx<'_>,
    ) -> Result<Proposal, Refused> {
        new.clone_from(old);
        Ok(Proposal::Step(Receipt::lossless(0.0, 0.0)))
    }

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(T::CHARTER);

    fn encode_state(&self, state: &Vec<u64>, words: &mut Vec<u64>) -> bool {
        words.extend(state);
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<Vec<u64>> {
        (words.len() == self.width).then(|| words.to_vec())
    }
}

// ---------------------------------------------------------------------------
// The two graphs
// ---------------------------------------------------------------------------

/// A graph that runs, shows everything it holds, and is rebuilt the same in
/// any process.
trait Graph {
    /// The step after which it is sealed, and the step it runs to.
    const SPLIT: usize;
    const END: usize;
    fn build() -> Self;
    fn system(&mut self) -> &mut System;
    fn dt(index: usize) -> f64;
    /// Everything the system shows, exactly: float bits and the ledger's
    /// `Debug`, whose sums print their running value and compensation.
    fn shown(&self) -> String;
}

/// Which members the driven, dissipative device is built with.
#[derive(Clone, Copy)]
struct Variant {
    stiffness: f64,
    window: usize,
    tag_b: bool,
    coded_body: bool,
}

impl Default for Variant {
    fn default() -> Self {
        Self {
            stiffness: 60.0,
            window: 2,
            tag_b: false,
            coded_body: true,
        }
    }
}

/// The device of tests/checkpoints.rs: a mass on a spring whose far end is
/// a moving support, driven by a sine force whose account holds a clock,
/// and a damper whose heat a route gives 0.8 to a body and the rest to the
/// ambient sink; with a recorder and a window.
struct Device {
    system: System,
    mass: NodeId,
    spring: NodeId,
    source: NodeId,
    body: NodeId,
    recorder: NodeId,
    window: NodeId,
    ports: Vec<PortRef>,
}

impl Device {
    fn with(variant: Variant) -> Self {
        let mut builder = SystemBuilder::new();
        let mass = builder
            .add_with_tangent(
                "mass",
                Mass::new(0.8).unwrap(),
                Motion {
                    position_m: 0.07,
                    velocity_m_s: 0.34,
                },
            )
            .unwrap();
        let spring = builder
            .add_with_tangent(
                "spring",
                Spring::new(variant.stiffness, 0.0).unwrap(),
                -0.07,
            )
            .unwrap();
        let damper = builder
            .add_with_tangent("damper", Damper::new(1.1).unwrap(), ())
            .unwrap();
        let source = builder
            .add_with_tangent(
                "source",
                Force::new(Waveform::sine(1.2, 1.7, 0.3, 0.2).unwrap()),
                SourceAccount::default(),
            )
            .unwrap();
        let body = if variant.coded_body {
            builder.add_with_tangent("body", HeatCapacity::new(4.0).unwrap(), 300.0)
        } else {
            builder.add_with_tangent(
                "body",
                Uncoded {
                    element: HeatCapacity::new(4.0).unwrap(),
                },
                300.0,
            )
        }
        .unwrap();
        let recorder = builder.add("recorder", Recorder, Vec::new()).unwrap();
        let held = vec![7; variant.window];
        let window = if variant.tag_b {
            builder.add("window", Window::<TagB>::new(variant.window), held)
        } else {
            builder.add("window", Window::<TagA>::new(variant.window), held)
        }
        .unwrap();
        let ports = [
            (mass, "p"),
            (spring, "a"),
            (spring, "b"),
            (damper, "a"),
            (damper, "b"),
            (damper, "heat"),
            (body, "heat"),
            (source, "p"),
        ]
        .map(|(node, name)| builder.port(node, name).unwrap());
        builder
            .common_flow(ports[0], &[ports[1], ports[3], ports[7]])
            .unwrap();
        builder
            .boundary(
                ports[2],
                Box::new(|t0, dt, value| value[0] = 0.05 + 0.02 * (t0 + 0.5 * dt)),
            )
            .unwrap();
        builder
            .boundary(ports[4], Box::new(|_, _, value| value[0] = 0.0))
            .unwrap();
        builder
            .heat_route(
                ports[5],
                &[(ports[6], 0.8)],
                Some(heat_sink("ambient", 300.0).unwrap()),
                RouteTemperature::Fixed(300.0),
            )
            .unwrap();
        Self {
            system: builder.seal().unwrap(),
            mass,
            spring,
            source,
            body,
            recorder,
            window,
            ports: ports.to_vec(),
        }
    }
}

/// The bits of what every port in `ends` last received and returned.
fn wires(system: &System, ends: &[PortRef]) -> Vec<(Vec<u64>, Vec<u64>)> {
    let bits = |values: &[f64]| values.iter().map(|value| value.to_bits()).collect();
    ends.iter()
        .map(|&port| {
            (
                bits(system.last_input(port)),
                bits(system.last_output(port)),
            )
        })
        .collect()
}

impl Graph for Device {
    const SPLIT: usize = 73;
    const END: usize = 257;

    fn build() -> Self {
        Self::with(Variant::default())
    }

    fn system(&mut self) -> &mut System {
        &mut self.system
    }

    fn dt(index: usize) -> f64 {
        [0.003, 0.0017, 0.0023, 0.0009][index % 4]
    }

    fn shown(&self) -> String {
        let system = &self.system;
        let motion = system.state::<Motion>(self.mass).unwrap();
        let mut out = String::new();
        let _ = write!(
            out,
            "t {:016x} n {} x {:016x} v {:016x} spring {:016x} source {:?} body {:016x} \
             recorder {:?} window {:?} wires {:?} ledger {:?}",
            system.time_s().to_bits(),
            system.steps(),
            motion.position_m.to_bits(),
            motion.velocity_m_s.to_bits(),
            system.state::<f64>(self.spring).unwrap().to_bits(),
            system.state::<SourceAccount>(self.source).unwrap(),
            system.state::<f64>(self.body).unwrap().to_bits(),
            system.state::<Vec<u64>>(self.recorder).unwrap(),
            system.state::<Vec<u64>>(self.window).unwrap(),
            wires(system, &self.ports),
            system.ledger(),
        );
        out
    }
}

const AIR_J_KG_K: f64 = 287.0;
const RATIO: f64 = 1.4;

fn alternate_heat(t: f64) -> [f64; 2] {
    if t < 1.0 {
        [800.0, 0.0]
    } else if t < 2.0 {
        [0.0, 4_000.0]
    } else {
        [0.0, 0.0]
    }
}

/// The flow that turns round of tests/elements.rs: two vessels of air
/// carrying two quantities, joined by a restriction that reports the
/// entropy of its pressure drop; `a` is heated first and `b` after.
struct Vessels {
    system: System,
    nodes: [NodeId; 2],
    ends: Vec<PortRef>,
}

impl Vessels {
    fn with(gas_constant: f64, conductance: f64) -> Self {
        let air = || GasVolume::new(gas_constant, RATIO, 2).unwrap();
        let start = [
            air().contents(2.0e5, 300.0, 0.01, &[0.3, 0.0]).unwrap(),
            air().contents(2.0e5, 300.0, 0.03, &[0.0, 0.6]).unwrap(),
        ];
        let mut builder = SystemBuilder::new();
        let pipe = builder
            .add_with_tangent(
                "pipe",
                Restriction::for_gas(conductance, &air()).unwrap(),
                (),
            )
            .unwrap();
        let mut nodes = Vec::new();
        let mut ends = vec![
            builder.port(pipe, "a").unwrap(),
            builder.port(pipe, "b").unwrap(),
        ];
        for (side, (name, contents)) in ["a", "b"].into_iter().zip(start).enumerate() {
            let node = builder.add_with_tangent(name, air(), contents).unwrap();
            builder
                .bond(
                    builder.port(node, "stream").unwrap(),
                    builder.port(pipe, name).unwrap(),
                )
                .unwrap();
            let port = builder.port(node, "heat").unwrap();
            builder
                .boundary(
                    port,
                    Box::new(move |t0, dt, values| {
                        values[0] = alternate_heat(t0 + 0.5 * dt)[side];
                    }),
                )
                .unwrap();
            ends.extend([builder.port(node, "stream").unwrap(), port]);
            nodes.push(node);
        }
        Self {
            system: builder.seal().unwrap(),
            nodes: [nodes[0], nodes[1]],
            ends,
        }
    }
}

impl Graph for Vessels {
    /// Sealed at t = 1.25 s, while `b` is heated and the flow turns.
    const SPLIT: usize = 250;
    const END: usize = 600;

    fn build() -> Self {
        Self::with(AIR_J_KG_K, 2.0e-8)
    }

    fn system(&mut self) -> &mut System {
        &mut self.system
    }

    fn dt(_index: usize) -> f64 {
        3.0 / 600.0
    }

    fn shown(&self) -> String {
        let system = &self.system;
        let held: Vec<Vec<u64>> = self
            .nodes
            .iter()
            .map(|&node| {
                let contents = system.state::<GasContents>(node).unwrap();
                [contents.mass_kg, contents.energy_j, contents.volume_m3]
                    .iter()
                    .chain(&contents.carried_kg)
                    .map(|value| value.to_bits())
                    .collect()
            })
            .collect();
        let mut out = String::new();
        let _ = write!(
            out,
            "t {:016x} n {} held {:?} wires {:?} ledger {:?}",
            system.time_s().to_bits(),
            system.steps(),
            held,
            wires(system, &self.ends),
            system.ledger(),
        );
        out
    }
}

/// What the graph shows after each step from `start` to its end.
fn run<G: Graph>(graph: &mut G, start: usize, end: usize) -> Vec<String> {
    with_cx(|cx| {
        (start..end)
            .map(|index| {
                graph
                    .system()
                    .step(G::dt(index), cx)
                    .unwrap_or_else(|error| panic!("step {index}: {error:?}"));
                graph.shown()
            })
            .collect()
    })
}

/// What an uninterrupted run shows after its split and after every later
/// step, in that order.
fn uninterrupted<G: Graph>() -> Vec<String> {
    let mut graph = G::build();
    let mut shown = run(&mut graph, 0, G::SPLIT).split_off(G::SPLIT - 1);
    shown.extend(run(&mut graph, G::SPLIT, G::END));
    shown
}

// ---------------------------------------------------------------------------
// Kill and resume in another process
// ---------------------------------------------------------------------------

/// The authorized route's verifier: it accepts only the subject the parent
/// kept and passed on.
struct Kept([u8; 32]);

enum KeptSchema {}
impl CanonicalSchema for KeptSchema {
    const DOMAIN: &'static str = "org.frankensim.fs-system.tests.snapshots.verifier.v1";
    const NAME: &'static str = "kept-subject-verifier";
    const VERSION: u32 = 1;
    const CONTEXT: &'static str = "the subject id the sealing process kept";
    const FIELDS: &'static [FieldSpec] = &[FieldSpec::required("version", WireType::U64)];
}

enum OpenPolicySchema {}
impl CanonicalSchema for OpenPolicySchema {
    const DOMAIN: &'static str = "org.frankensim.fs-system.tests.snapshots.policy.v1";
    const NAME: &'static str = "resume-in-a-child-policy";
    const VERSION: u32 = 1;
    const CONTEXT: &'static str = "a child process resumes what its parent sealed";
    const FIELDS: &'static [FieldSpec] = &[FieldSpec::required("version", WireType::U64)];
}

type Subject<S> = AuthorityRef<SnapshotAuthoritySubjectIdV2, KeptSchema, OpenPolicySchema, S>;

impl AuthorityVerifier<SnapshotAuthoritySubjectIdV2, KeptSchema, OpenPolicySchema> for Kept {
    type Error = &'static str;

    fn verify(&self, presented: &Subject<Presented>) -> Result<(), &'static str> {
        if presented.receipt().id().as_bytes() == &self.0 {
            Ok(())
        } else {
            Err("the subject is not the one the sealing process kept")
        }
    }
}

struct OpenPolicy;

impl AuthorityAdmitter<SnapshotAuthoritySubjectIdV2, KeptSchema, OpenPolicySchema> for OpenPolicy {
    type Error = &'static str;

    fn admit(&self, _verified: &Subject<Verified>) -> Result<(), &'static str> {
        Ok(())
    }
}

/// Present the subject of the bytes received, verified against `kept`.
fn admitted(
    receipt: IdentityReceipt<SnapshotAuthoritySubjectIdV2>,
    kept: [u8; 32],
) -> Result<Subject<Admitted>, &'static str> {
    let verifier = VerifierId::<KeptSchema>::parse_slice(&[0x22; 32]).unwrap();
    let policy = KeyPolicyId::<OpenPolicySchema>::parse_slice(&[0x33; 32]).unwrap();
    let anchor = ExternalAnchorRef::presented(ContentId::of_bytes(&kept));
    Subject::<Presented>::present(receipt, anchor, verifier, policy)
        .verify(&Kept(kept))?
        .admit(&OpenPolicy)
}

/// The child: build the graph, refuse a wrong subject and a flipped byte
/// with nothing changed, resume, and print what it shows at every step.
fn resume_here<G: Graph>(kept: [u8; 32], bytes: &[u8]) {
    let mut graph = G::build();
    let fresh = graph.shown();
    let context = context(graph.system());
    let receipt = snapshot_v2::inspect(bytes, limits(), || false)
        .expect("the envelope is whole")
        .authority_subject_receipt();
    // Everything printed goes out at the end in one write, from a line of
    // its own: libtest has printed the test's name without a newline.
    let mut out = String::from("\n");
    let mut wrong = kept;
    wrong[0] ^= 1;
    let refused = admitted(receipt, wrong).expect_err("a subject the parent did not keep");
    assert_eq!(graph.shown(), fresh);
    let _ = writeln!(out, "REFUSED wrong subject: {refused}");
    let authority = admitted(receipt, kept).expect("the subject the parent kept");
    let mut flipped = bytes.to_vec();
    let last = flipped.len() - 1;
    flipped[last] ^= 1;
    let refused =
        SystemImage::unseal_v2_authorized(&flipped, &authority, &context, limits(), || false)
            .expect_err("a flipped byte is refused");
    assert_eq!(graph.shown(), fresh);
    let _ = writeln!(out, "REFUSED flipped byte: {refused:?}");
    let opened = SystemImage::unseal_v2_authorized(bytes, &authority, &context, limits(), || false)
        .expect("opened by the authorized route");
    graph.system().resume(&opened).expect("resumed");
    let _ = writeln!(out, "STEP {} {}", G::SPLIT, graph.shown());
    for (offset, shown) in run(&mut graph, G::SPLIT, G::END).into_iter().enumerate() {
        let _ = writeln!(out, "STEP {} {shown}", G::SPLIT + 1 + offset);
    }
    let mut stdout = std::io::stdout().lock();
    stdout.write_all(out.as_bytes()).unwrap();
    stdout.flush().unwrap();
}

#[test]
#[ignore = "the child process of the kill-and-resume tests, which run it with --ignored"]
fn child_resumes_from_stdin() {
    let graph = std::env::var(CHILD).expect("run only as the child of a kill-and-resume test");
    let mut input = Vec::new();
    std::io::stdin().read_to_end(&mut input).unwrap();
    let (kept, bytes) = input.split_at(32);
    let kept: [u8; 32] = kept.try_into().unwrap();
    match graph.as_str() {
        "device" => resume_here::<Device>(kept, bytes),
        "vessels" => resume_here::<Vessels>(kept, bytes),
        other => panic!("no graph {other}"),
    }
}

/// Seal at the split, drop the sealing system, and resume in a child that
/// receives only the envelope bytes and the subject id on its stdin.
fn across_processes<G: Graph>(name: &str) {
    let want = uninterrupted::<G>();
    let mut first = G::build();
    run(&mut first, 0, G::SPLIT);
    let system = first.system();
    let sealed = system
        .snapshot(&context(system), limits(), || false)
        .expect("sealed");
    drop(first);
    let kept = *sealed.authority_subject_receipt().id().as_bytes();
    let mut child = Command::new(std::env::current_exe().unwrap())
        .args([
            "child_resumes_from_stdin",
            "--exact",
            "--ignored",
            "--nocapture",
            "--test-threads",
            "1",
        ])
        .env(CHILD, name)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    {
        let mut stdin = child.stdin.take().unwrap();
        stdin.write_all(&kept).unwrap();
        stdin.write_all(sealed.bytes()).unwrap();
    }
    let output = child.wait_with_output().unwrap();
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(
        output.status.success(),
        "child failed: {}\n{}",
        stdout,
        String::from_utf8_lossy(&output.stderr)
    );
    let refused: Vec<&str> = stdout
        .lines()
        .filter(|line| line.starts_with("REFUSED "))
        .collect();
    assert_eq!(refused.len(), 2, "{stdout}");
    let steps: Vec<&str> = stdout
        .lines()
        .filter_map(|line| line.strip_prefix("STEP "))
        .collect();
    assert_eq!(steps.len(), want.len(), "steps the child printed");
    for (offset, (got, shown)) in steps.iter().zip(&want).enumerate() {
        let index = G::SPLIT + offset;
        assert_eq!(*got, format!("{index} {shown}"), "step {index}");
    }
    eprintln!(
        "{name}: {} envelope bytes; the child refused [{}]; then {} steps from {} to {} the \
         same to the bit",
        sealed.bytes().len(),
        refused.join("; "),
        want.len() - 1,
        G::SPLIT,
        G::END
    );
}

#[test]
fn a_device_killed_and_resumed_in_another_process_follows_the_uninterrupted_run() {
    across_processes::<Device>("device");
}

#[test]
fn a_turning_gas_flow_killed_and_resumed_in_another_process_follows_the_uninterrupted_run() {
    across_processes::<Vessels>("vessels");
}

// ---------------------------------------------------------------------------
// Fork, rewind and refusals, in this process
// ---------------------------------------------------------------------------

#[test]
fn one_snapshot_forks_into_systems_that_go_on_alone_and_rewinds_its_writer() {
    let want = uninterrupted::<Device>();
    let mut writer = Device::build();
    run(&mut writer, 0, Device::SPLIT);
    let sealed = writer
        .system
        .snapshot(&context(&writer.system), limits(), || false)
        .expect("sealed");
    let opened = opened_here(&sealed);
    let (mut left, mut right) = (Device::build(), Device::build());
    left.system().resume(&opened).unwrap();
    right.system().resume(&opened).unwrap();
    assert_eq!(left.shown(), want[0]);
    assert_eq!(right.shown(), want[0]);
    // Stepping one leaves the other to the bit.
    let ahead = run(&mut left, Device::SPLIT, Device::SPLIT + 20);
    assert_eq!(right.shown(), want[0]);
    assert_eq!(ahead[..], want[1..=20]);
    // Both go on to the uninterrupted trajectory.
    assert_eq!(run(&mut right, Device::SPLIT, Device::END)[..], want[1..]);
    assert_eq!(
        run(&mut left, Device::SPLIT + 20, Device::END)[..],
        want[21..]
    );
    // The writer, run on to the end, is rewound by its own snapshot and
    // replays the same steps.
    assert_eq!(run(&mut writer, Device::SPLIT, Device::END)[..], want[1..]);
    writer.system().resume(&opened).unwrap();
    assert_eq!(writer.shown(), want[0]);
    assert_eq!(run(&mut writer, Device::SPLIT, Device::END)[..], want[1..]);
}

/// Resume `opened` into `graph` after it ran five steps: the refusal must
/// be `expected`, and the graph must show what it showed before.
fn refused<G: Graph>(
    mut graph: G,
    opened: &snapshot_v2::OpenedSnapshotV2<SystemImage>,
    expected: &str,
) {
    run(&mut graph, 0, 5);
    let before = graph.shown();
    let error = graph.system().resume(opened).expect_err(expected);
    assert_eq!(format!("{error:?}"), expected);
    assert_eq!(graph.shown(), before, "{expected}");
}

#[test]
fn every_refusal_leaves_the_system_as_it_was() {
    let mut writer = Device::build();
    run(&mut writer, 0, Device::SPLIT);
    let sealed = writer
        .system
        .snapshot(&context(&writer.system), limits(), || false)
        .expect("sealed");
    let opened = opened_here(&sealed);

    // Another graph.
    refused(Vessels::build(), &opened, "ForeignProblem");
    // The same graph with the spring stiffer by one ulp.
    let stiffer = Variant {
        stiffness: 60.0_f64.next_up(),
        ..Variant::default()
    };
    assert_ne!(
        Device::with(stiffer).system.problem_id(),
        writer.system.problem_id()
    );
    refused(Device::with(stiffer), &opened, "ForeignProblem");
    // A member whose codec has another charter.
    let other_tag = Variant {
        tag_b: true,
        ..Variant::default()
    };
    refused(Device::with(other_tag), &opened, "ForeignProblem");
    // A member without a codec cannot be resumed into or sealed.
    let uncoded = Variant {
        coded_body: false,
        ..Variant::default()
    };
    refused(Device::with(uncoded), &opened, "ForeignProblem");
    let plain = Device::with(uncoded);
    let error = plain
        .system
        .snapshot(&context(&plain.system), limits(), || false)
        .expect_err("a member without a codec");
    assert_eq!(format!("{error:?}"), r#"NoCodec { node: "body" }"#);
    // The last member refuses words of another width; the members before
    // it decoded, and none of them is published.
    let wider = Variant {
        window: 3,
        ..Variant::default()
    };
    assert_eq!(
        Device::with(wider).system.problem_id(),
        writer.system.problem_id()
    );
    refused(Device::with(wider), &opened, r#"Decode { node: "window" }"#);
    // A context of another problem seals nothing.
    let other = Vessels::build();
    let error = writer
        .system
        .snapshot(&context(&other.system), limits(), || false)
        .expect_err("another problem's context");
    assert_eq!(format!("{error:?}"), "ForeignProblem");

    // Truncated or flipped bytes never open.
    let bytes = sealed.bytes();
    let expectation = sealed.expectation();
    let open = |bytes: &[u8]| {
        SystemImage::unseal_v2_expected(bytes, &expectation, limits(), || false).err()
    };
    assert!(open(&bytes[..bytes.len() - 1]).is_some(), "truncated");
    for at in [0, bytes.len() / 2, bytes.len() - 1] {
        let mut flipped = bytes.to_vec();
        flipped[at] ^= 0x10;
        assert!(open(&flipped).is_some(), "byte {at} flipped");
    }
    // The writer itself is where it was.
    let mut again = Device::build();
    run(&mut again, 0, Device::SPLIT);
    assert_eq!(writer.shown(), again.shown());
}

#[test]
fn the_gas_elements_are_of_their_parameters_to_the_ulp() {
    let opened = {
        let mut writer = Vessels::build();
        run(&mut writer, 0, 40);
        let sealed = writer
            .system
            .snapshot(&context(&writer.system), limits(), || false)
            .expect("sealed");
        opened_here(&sealed)
    };
    refused(
        Vessels::with(AIR_J_KG_K, 2.0e-8_f64.next_up()),
        &opened,
        "ForeignProblem",
    );
    refused(
        Vessels::with(AIR_J_KG_K.next_down(), 2.0e-8),
        &opened,
        "ForeignProblem",
    );
    refused(Device::build(), &opened, "ForeignProblem");
    // The contents' codec: every bit back, and words no volume holds are
    // refused.
    let gas = GasVolume::new(AIR_J_KG_K, RATIO, 2).unwrap();
    let contents = gas.contents(2.0e5, 300.0, 0.01, &[0.3, 0.0]).unwrap();
    let mut words = Vec::new();
    assert!(gas.encode_state(&contents, &mut words));
    assert_eq!(words.len(), 5);
    let back = gas.decode_state(&words).unwrap();
    assert_eq!(format!("{back:?}"), format!("{contents:?}"));
    assert!(gas.decode_state(&words[..4]).is_none(), "too few words");
    let mut empty = words.clone();
    empty[0] = 0.0_f64.to_bits();
    assert!(gas.decode_state(&empty).is_none(), "no mass");
    let restriction = Restriction::for_gas(2.0e-8, &gas).unwrap();
    let mut none = Vec::new();
    assert!(restriction.encode_state(&(), &mut none));
    assert!(none.is_empty());
    assert!(
        restriction.decode_state(&[1]).is_none(),
        "a word for no state"
    );
}

/// A small, fully connected boundary-driven system for identity/refusal
/// checks. The mechanical process/replay tests above exercise the coupled path.
fn isolated<C>(component: C, state: C::State) -> System
where
    C: Component + 'static,
    C::State: 'static,
{
    let ports = component.ports().to_vec();
    let mut builder = SystemBuilder::new();
    let node = builder.add("element", component, state).unwrap();
    for spec in &ports {
        if spec.input_width() > 0 {
            let port = builder.port(node, spec.id().as_str()).unwrap();
            builder
                .boundary(port, Box::new(|_, _, values| values.fill(0.0)))
                .unwrap();
        }
    }
    builder.seal().unwrap()
}

fn parameters_refuse<C>(original: C, changed: C, state: C::State)
where
    C: Component + 'static,
    C::State: 'static,
{
    // Every core type also has an exact codec, including stateless elements.
    let mut words = Vec::new();
    assert!(original.encode_state(&state, &mut words));
    let decoded = original.decode_state(&words).expect("native state codec");
    let mut again = Vec::new();
    assert!(original.encode_state(&decoded, &mut again));
    assert_eq!(words, again, "all state bits survive");
    let mut extra = words.clone();
    extra.push(0);
    assert!(
        original.decode_state(&extra).is_none(),
        "extra word refused"
    );
    if !words.is_empty() {
        assert!(original.decode_state(&words[..words.len() - 1]).is_none());
    }

    let writer = isolated(original, state.clone());
    let mut other = isolated(changed, state);
    let sealed = writer
        .snapshot(&context(&writer), limits(), || false)
        .unwrap();
    let opened = opened_here(&sealed);
    assert_ne!(
        writer.problem_id(),
        other.problem_id(),
        "changed physical parameters"
    );
    let before = format!("{:?}", other.ledger());
    assert!(matches!(
        other.resume(&opened),
        Err(fs_system::CheckpointError::ForeignProblem)
    ));
    assert_eq!(format!("{:?}", other.ledger()), before);
    assert_eq!(other.steps(), 0);
}

#[test]
fn native_element_snapshots_bind_every_physical_parameter() {
    let mechanical = PortKind::MechanicalForceVelocity;
    let electrical = PortKind::ElectricalVoltageCurrent;
    let up = 2.0_f64.next_up();
    parameters_refuse(
        Mass::new(2.0).unwrap(),
        Mass::new(up).unwrap(),
        Motion {
            position_m: -0.0,
            velocity_m_s: -0.3,
        },
    );
    parameters_refuse(Storage::new(2.0).unwrap(), Storage::new(up).unwrap(), -0.0);
    parameters_refuse(
        Spring::new(2.0, 0.3).unwrap(),
        Spring::new(up, 0.3).unwrap(),
        -0.1,
    );
    parameters_refuse(
        Spring::new(2.0, 0.3).unwrap(),
        Spring::new(2.0, 0.3_f64.next_up()).unwrap(),
        -0.1,
    );
    parameters_refuse(Damper::new(2.0).unwrap(), Damper::new(up).unwrap(), ());
    parameters_refuse(
        Admittance::new(2.0).unwrap(),
        Admittance::new(up).unwrap(),
        (),
    );
    parameters_refuse(
        HeatCapacity::new(2.0).unwrap(),
        HeatCapacity::new(up).unwrap(),
        300.0,
    );
    parameters_refuse(
        Conductance::new(2.0).unwrap(),
        Conductance::new(up).unwrap(),
        (),
    );
    parameters_refuse(
        Gyrator::new(mechanical, electrical, 2.0).unwrap(),
        Gyrator::new(mechanical, electrical, up).unwrap(),
        (),
    );

    // Domains and optional signal ports belong to the graph identity too.
    parameters_refuse(
        Storage::new(2.0).unwrap(),
        Storage::in_domain(electrical, 2.0).unwrap(),
        0.2,
    );
    parameters_refuse(
        HeatCapacity::new(2.0).unwrap(),
        HeatCapacity::new(2.0).unwrap().publishing(),
        300.0,
    );

    let wave = || Waveform::constant(2.0).unwrap();
    let changed = || Waveform::constant(up).unwrap();
    let mut account = SourceAccount::starting_at(1.0e16);
    account.clock_s.add(1.0);
    account.energy_in_j = -0.0;
    assert_ne!(
        account.clock_s.to_words()[1],
        0,
        "clock has low bits to preserve"
    );
    parameters_refuse(Force::new(wave()), Force::new(changed()), account);
    parameters_refuse(FlowSource::new(wave()), FlowSource::new(changed()), account);
    parameters_refuse(
        Heater::new(wave()).unwrap(),
        Heater::new(changed()).unwrap(),
        account,
    );
}

#[test]
fn source_snapshot_identity_includes_waveform_shape_and_every_coefficient() {
    let base: [f64; 4] = [0.8, 1.3, 0.2, 2.0];
    let sine = |p: [f64; 4]| Waveform::sine(p[0], p[1], p[2], p[3]).unwrap();
    for index in 0..4 {
        let mut changed = base;
        changed[index] = changed[index].next_up();
        parameters_refuse(
            Force::new(sine(base)),
            Force::new(sine(changed)),
            SourceAccount::default(),
        );
    }
    let knots = [(0.0, 1.0), (0.2, 2.0), (0.4, 3.0)];
    for index in 0..knots.len() {
        for time in [false, true] {
            let mut changed = knots;
            let coefficient: &mut f64 = if time {
                &mut changed[index].0
            } else {
                &mut changed[index].1
            };
            *coefficient = coefficient.next_up();
            parameters_refuse(
                Force::new(Waveform::table(knots.to_vec()).unwrap()),
                Force::new(Waveform::table(changed.to_vec()).unwrap()),
                SourceAccount::default(),
            );
        }
    }
    parameters_refuse(
        Force::new(Waveform::constant(2.0).unwrap()),
        Force::new(Waveform::table(vec![(0.0, 2.0)]).unwrap()),
        SourceAccount::default(),
    );
}

#[test]
fn native_codecs_refuse_nonfinite_and_unphysical_states_without_appending_words() {
    fn refused<C: Component>(element: &C, state: &C::State, bad_words: &[u64]) {
        let mut words = vec![0x1234];
        assert!(!element.encode_state(state, &mut words));
        assert_eq!(words, [0x1234]);
        assert!(element.decode_state(bad_words).is_none());
    }
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, f64::MAX] {
        let mass = Mass::new(2.0).unwrap();
        let motion = Motion {
            position_m: 0.0,
            velocity_m_s: value,
        };
        refused(&mass, &motion, &[0.0_f64.to_bits(), value.to_bits()]);
        refused(&Storage::new(2.0).unwrap(), &value, &[value.to_bits()]);
        refused(&Spring::new(2.0, 0.3).unwrap(), &value, &[value.to_bits()]);
        refused(&HeatCapacity::new(2.0).unwrap(), &value, &[value.to_bits()]);
    }
    let mass = Mass::new(2.0).unwrap();
    let bad_position = Motion {
        position_m: f64::NAN,
        velocity_m_s: 0.0,
    };
    refused(&mass, &bad_position, &[f64::NAN.to_bits(), 0]);
    for kelvin in [0.0_f64, -0.0, -1.0] {
        refused(
            &HeatCapacity::new(2.0).unwrap(),
            &kelvin,
            &[kelvin.to_bits()],
        );
    }
    let source = Force::new(Waveform::constant(1.0).unwrap());
    for index in 0..3 {
        let mut words = [0_u64; 3];
        words[index] = f64::NAN.to_bits();
        let state = SourceAccount {
            clock_s: Sum::from_words([words[0], words[1]]),
            energy_in_j: f64::from_bits(words[2]),
        };
        refused(&source, &state, &words);
    }
    let words = [f64::MAX.to_bits(), f64::MAX.to_bits(), 0];
    let overflowing = SourceAccount {
        clock_s: Sum::from_words([words[0], words[1]]),
        energy_in_j: 0.0,
    };
    refused(&source, &overflowing, &words);
}

#[test]
fn the_image_charter_derives_its_pinned_identities() {
    let charter = SystemImage::charter().expect("a chartered family");
    let hex = |bytes: &[u8; 32]| {
        bytes.iter().fold(String::new(), |mut out, byte| {
            let _ = write!(out, "{byte:02x}");
            out
        })
    };
    assert_eq!(
        SystemImage::STATE_TYPE_ID_V2,
        charter.state_type_id(),
        "derived {}",
        hex(charter.state_type_id().as_bytes())
    );
    assert_eq!(
        SystemImage::STATE_SCHEMA_ID_V2,
        charter.state_schema_id(),
        "derived {}",
        hex(charter.state_schema_id().as_bytes())
    );
    assert_eq!(
        SystemImage::STATE_CODEC_ID_V2,
        charter.state_codec_id(),
        "derived {}",
        hex(charter.state_codec_id().as_bytes())
    );
    assert!(snapshot_v2::verify_state_charter::<SystemImage>().is_ok());
    // Codec version 1 (7a35133254) wrote each ledger account as a sum and
    // its compensation. The carried (06a4a2d4ba) and entropy (17c5438df5)
    // accounts entered under v2, and v3 moved the codec. Version 4 adds
    // accepted controller & accelerator state words, moving both schema and
    // codec ids while keeping the state type id so older snapshots are refused.
    assert_eq!(charter.codec_version, 4);
    assert_eq!(
        hex(charter.state_type_id().as_bytes()),
        "48da3c2f4172ca570c03fff02710ddf757ba2074a03c78d8265692ceb22c76f3"
    );
    assert_eq!(
        hex(charter.state_schema_id().as_bytes()),
        "be1bce76a9f296ccfb2c751b816f6d751e27bb0fbbd5695688fbe591ca3503d2"
    );
    assert_ne!(hex(charter.state_codec_id().as_bytes()), PREVIOUS_CODEC);
    assert_ne!(
        hex(charter.state_codec_id().as_bytes()),
        "c68f72c2de249fb3b4196e9d3a5abd79ade35bae36315ee7a4d905da9d55c02a"
    );
    assert_ne!(
        hex(charter.state_schema_id().as_bytes()),
        "c6babd96283371b55c6ebb51d1f09277f3bd70366818671fa3e5e69d522ab499"
    );
    assert_ne!(
        hex(charter.state_schema_id().as_bytes()),
        "f0d2f972a050c8f399866e4b59fc4b6d95a75f73198f1dc5ef3bcb84b6ed7e8e"
    );
    assert_ne!(
        hex(charter.state_codec_id().as_bytes()),
        "d1db2647a701d3f951fa8e8af095a92d1404bdef940ad975ea277598a385d4e3"
    );
    assert_ne!(
        hex(charter.state_codec_id().as_bytes()),
        "f8584656769c289057c35efaf340f217ea9b24fb5b089151fd6c7af7f32ea3e8"
    );
}

/// The image codec identity of version 2, which version 3 replaced.
const PREVIOUS_CODEC: &str = "f8584656769c289057c35efaf340f217ea9b24fb5b089151fd6c7af7f32ea3e8";

/// `SystemImage`'s charter at codec version 2 (before controller words entered in v4).
static PREVIOUS_CHARTER: LazyLock<StateIdentityCharterV2> = LazyLock::new(|| {
    let mut charter = *SystemImage::charter().expect("a chartered family");
    charter.schema_grammar = "problem: [u8; 32]; members: per component in index order, \
        {state type id [u8; 32], state schema id [u8; 32], state codec id [u8; 32], \
        codec version u32, words: [u64]}; accepted inputs: [f64]; accepted outputs: [f64]; \
        clock: sum and compensation as two u64 bits; steps: u64; config: relative_tolerance f64, \
        absolute_tolerance f64, max_iterations u32, max_shortenings u32, \
        interface_energy_tolerance f64; ledger: [u64], every account as the hi and lo \
        bits of its normalized double-double total, the absolute defect accounts beside \
        the signed ones, steps u64, and the window duration as sum and compensation bits";
    charter.codec_version = 2;
    charter
});

/// An image sealed as a binary of codec version 2 sealed it: the type,
/// schema, codec identity and version number of version 2. The words are
/// a current image's, so only the identity it is sealed under is old.
struct PreviousImage(SystemImage);

impl SolverStateV2 for PreviousImage {
    const STATE_TYPE_ID_V2: SnapshotStateTypeIdV2 = SystemImage::STATE_TYPE_ID_V2;
    const STATE_SCHEMA_ID_V2: SnapshotStateSchemaIdV2 = SnapshotStateSchemaIdV2::from_bytes([
        0xf0, 0xd2, 0xf9, 0x72, 0xa0, 0x50, 0xc8, 0xf3, 0x99, 0x86, 0x6e, 0x4b, 0x59, 0xfc, 0x4b,
        0x6d, 0x95, 0xa7, 0x5f, 0x73, 0x19, 0x8f, 0x1d, 0xc5, 0xef, 0x3b, 0xcb, 0x84, 0xb6, 0xed,
        0x7e, 0x8e,
    ]);
    const STATE_CODEC_ID_V2: SnapshotStateCodecIdV2 = SnapshotStateCodecIdV2::from_bytes([
        0xf8, 0x58, 0x46, 0x56, 0x76, 0x9c, 0x28, 0x90, 0x57, 0xc3, 0x5e, 0xfa, 0xf3, 0x40, 0xf2,
        0x17, 0xea, 0x9b, 0x24, 0xfb, 0x5b, 0x08, 0x91, 0x51, 0xfd, 0x6c, 0x7a, 0xf7, 0xf3, 0x2e,
        0xa3, 0xe8,
    ]);
    const STATE_CODEC_VERSION_V2: u32 = 2;

    fn charter() -> Option<&'static StateIdentityCharterV2> {
        Some(&PREVIOUS_CHARTER)
    }

    fn encode_v2(&self, encoder: &mut SnapshotEncoderV2<'_>) -> Result<(), SnapshotV2Error> {
        self.0.encode_v2(encoder)
    }

    fn decode_v2(decoder: &mut SnapshotDecoderV2<'_, '_>) -> Result<Self, SnapshotV2Error> {
        SystemImage::decode_v2(decoder).map(Self)
    }
}

#[test]
fn an_image_of_codec_version_2_is_refused_before_its_words_are_read() {
    let mut device = Device::build();
    run(&mut device, 0, Device::SPLIT);
    let shown = device.shown();
    let sealed = device
        .system
        .snapshot(&context(&device.system), limits(), || false)
        .expect("sealed");
    let current = opened_here(&sealed);
    let previous = PreviousImage(current.state().clone())
        .seal_v2(
            &context_as::<PreviousImage>(&device.system),
            limits(),
            || false,
        )
        .expect("version 2's identity still seals");
    let (bytes, expectation) = (previous.bytes(), previous.expectation());
    // The bytes are whole: read as version 2, they open.
    assert!(PreviousImage::unseal_v2_expected(bytes, &expectation, limits(), || false).is_ok());
    // A current reader refuses them at the identity gate, before decoding
    // words that would have decoded.
    let Err(refused) = SystemImage::unseal_v2_expected(bytes, &expectation, limits(), || false)
    else {
        panic!("an image of codec version 2 opened as version 3");
    };
    assert!(
        matches!(refused, SnapshotV2Error::WrongStateSchema),
        "{refused:?}"
    );
    // The current image resumes, and the system that sealed both is as it
    // was.
    let mut resumed = Device::build();
    resumed.system.resume(&current).expect("version 3 resumes");
    assert_eq!(resumed.shown(), shown);
    assert_eq!(device.shown(), shown);
}
