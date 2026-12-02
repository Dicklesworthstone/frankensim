//! Direct verification of bead `frankensim-rc-1109-root-3gc12.10.4`:
//! one cancellation idiom (`fs_exec::Cx`) and one refusal path (`Result`) at
//! the kernel boundary — G4 cancellation storm across every driver solve mode
//! and analysis path, verbatim mid-Newton/mid-GMRES/mid-HB owner refusal
//! propagation (never masked as `NaN` or `NotConverged`), `Cx::cancel_predicate`
//! boundary adapter check, and zero refusal latches in `fs-system/src`.

#![deny(unsafe_code)]

use core::fmt;
use core::num::NonZeroUsize;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_orbit::{HbAnchor, HbBudget, HbScales};
use fs_ports::component::{
    Class, Component, PortRole, PortSpec, PortTangent, Proposal, Receipt, StageResidual,
};
use fs_ports::{PortKind, StableId};
use fs_solver::{LinearOp, OperatorApplyError};
use fs_system::elements::{Damper, Force, Mass, Motion, SourceAccount, Waveform};
use fs_system::{
    AnalysisError, BlockSolveMode, BlockSolverPolicy, NodeId, PeriodicHbConfig, SensitivityConfig,
    StateMap, StationaryConfig, StepObjective, System, SystemBuilder, SystemError,
};

fn with_cx<R>(gate: &CancelGate, seed: u64, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let pool = ArenaPool::new(ArenaConfig::default());
    pool.scope(|arena| {
        let cx = Cx::new(
            gate,
            arena,
            StreamKey {
                seed,
                kernel_id: 1004,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        f(&cx)
    })
}

fn id(s: &str) -> StableId {
    StableId::new(s).expect("valid port id")
}

fn mech_port(name: &str, role: PortRole) -> PortSpec {
    PortSpec::power(
        id(name),
        PortKind::MechanicalForceVelocity,
        role,
        NonZeroUsize::MIN,
    )
    .expect("mech port")
}

fn roundoff(scale: f64) -> f64 {
    64.0 * f64::EPSILON * scale.max(1.0)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HookStage {
    Propose,
    Jvp,
    Vjp,
    Residual,
    JvpZ,
    VjpZ,
    Accept,
}

impl HookStage {
    const fn label(self) -> &'static str {
        match self {
            Self::Propose => "propose",
            Self::Jvp => "jvp",
            Self::Vjp => "vjp",
            Self::Residual => "residual",
            Self::JvpZ => "jvp_z",
            Self::VjpZ => "vjp_z",
            Self::Accept => "accept",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct OwnerDomainRefusal {
    code: u32,
    stage: &'static str,
}

impl fmt::Display for OwnerDomainRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "owner refusal #{} at {} (pressure below cavitation floor)",
            self.code, self.stage
        )
    }
}

#[derive(Default)]
struct FaultHook {
    calls_total: AtomicUsize,
    stage_calls: [AtomicUsize; 7],
    refuse_on: Mutex<Option<(HookStage, usize, u32)>>,
    cancel_on: Mutex<Option<(usize, Arc<CancelGate>)>>,
}

impl FaultHook {
    fn reset(&self) {
        self.calls_total.store(0, Ordering::SeqCst);
        for c in &self.stage_calls {
            c.store(0, Ordering::SeqCst);
        }
        *self.refuse_on.lock().expect("lock") = None;
        *self.cancel_on.lock().expect("lock") = None;
    }

    fn arm_refusal(&self, stage: HookStage, call_index: usize, code: u32) {
        self.reset();
        *self.refuse_on.lock().expect("lock") = Some((stage, call_index, code));
    }

    fn arm_cancel(&self, call_index: usize, gate: Arc<CancelGate>) {
        self.reset();
        *self.cancel_on.lock().expect("lock") = Some((call_index, gate));
    }

    fn total_calls(&self) -> usize {
        self.calls_total.load(Ordering::SeqCst)
    }

    fn stage_idx(stage: HookStage) -> usize {
        match stage {
            HookStage::Propose => 0,
            HookStage::Jvp => 1,
            HookStage::Vjp => 2,
            HookStage::Residual => 3,
            HookStage::JvpZ => 4,
            HookStage::VjpZ => 5,
            HookStage::Accept => 6,
        }
    }

    fn touch(&self, stage: HookStage, cx: &Cx<'_>) -> Result<(), OwnerDomainRefusal> {
        let global_idx = self.calls_total.fetch_add(1, Ordering::SeqCst);
        let local_idx = self.stage_calls[Self::stage_idx(stage)].fetch_add(1, Ordering::SeqCst);

        if let Some((target_idx, gate)) = self.cancel_on.lock().expect("lock").as_ref()
            && global_idx == *target_idx
        {
            gate.request();
        }
        if cx.checkpoint().is_err() {
            return Err(OwnerDomainRefusal {
                code: 0,
                stage: "cancelled",
            });
        }
        if let Some((target_stage, target_call, code)) = *self.refuse_on.lock().expect("lock")
            && target_stage == stage
            && local_idx >= target_call
        {
            return Err(OwnerDomainRefusal {
                code,
                stage: stage.label(),
            });
        }
        Ok(())
    }
}

/// Nonlinear cubic spring (`k x + cubic x^3`) with exact `Component + PortTangent
/// + StageResidual` plus deterministic call-indexed refusal and G4 cancel hooks.
struct InstrumentedSpring {
    k: f64,
    cubic: f64,
    ports: [PortSpec; 2],
    hook: Arc<FaultHook>,
}

impl InstrumentedSpring {
    fn new(k: f64, cubic: f64, hook: Arc<FaultHook>) -> Self {
        Self {
            k,
            cubic,
            ports: [
                mech_port("a", PortRole::FlowIn),
                mech_port("b", PortRole::FlowIn),
            ],
            hook,
        }
    }

    fn discrete_force(&self, a: f64, b: f64) -> f64 {
        0.5 * self.k * (a + b) + 0.25 * self.cubic * (a + b) * (a * a + b * b)
    }

    fn discrete_slope(&self, a: f64, b: f64) -> f64 {
        0.5 * self.k + 0.25 * self.cubic * (a * a + 2.0 * a * b + 3.0 * b * b)
    }
}

impl Component for InstrumentedSpring {
    type State = f64;
    type Error = OwnerDomainRefusal;

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn stored_energy_j(&self, x: &f64) -> Result<f64, OwnerDomainRefusal> {
        Ok(0.5 * self.k * x * x + 0.25 * self.cubic * x * x * x * x)
    }

    fn propose(
        &self,
        old: &f64,
        dt_s: f64,
        inputs: &[f64],
        new: &mut f64,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, OwnerDomainRefusal> {
        self.hook.touch(HookStage::Propose, cx)?;
        *new = old + dt_s * (inputs[0] - inputs[1]);
        let f = self.discrete_force(*old, *new);
        outputs[0] = f;
        outputs[1] = -f;
        let de = f * (*new - old);
        let scale = self.stored_energy_j(old)? + self.stored_energy_j(new)? + de.abs();
        Ok(Proposal::Step(Receipt::lossless(de, roundoff(scale))))
    }
}

impl PortTangent for InstrumentedSpring {
    fn jvp(
        &self,
        old: &f64,
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), OwnerDomainRefusal> {
        self.hook.touch(HookStage::Jvp, cx)?;
        let new = old + dt_s * (inputs[0] - inputs[1]);
        let df = self.discrete_slope(*old, new) * dt_s * (d_inputs[0] - d_inputs[1]);
        d_outputs[0] = df;
        d_outputs[1] = -df;
        Ok(())
    }

    fn vjp(
        &self,
        old: &f64,
        dt_s: f64,
        inputs: &[f64],
        bar_outputs: &[f64],
        bar_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), OwnerDomainRefusal> {
        self.hook.touch(HookStage::Vjp, cx)?;
        let new = old + dt_s * (inputs[0] - inputs[1]);
        let df = self.discrete_slope(*old, new) * dt_s * (bar_outputs[0] - bar_outputs[1]);
        bar_inputs[0] = df;
        bar_inputs[1] = -df;
        Ok(())
    }
}

impl StageResidual for InstrumentedSpring {
    fn unknowns(&self) -> usize {
        1
    }

    fn initial_guess(
        &self,
        old: &f64,
        dt_s: f64,
        inputs: &[f64],
        z: &mut [f64],
    ) -> Result<(), OwnerDomainRefusal> {
        z[0] = old + dt_s * (inputs[0] - inputs[1]);
        Ok(())
    }

    fn residual(
        &self,
        old: &f64,
        dt_s: f64,
        inputs: &[f64],
        z: &[f64],
        r: &mut [f64],
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), OwnerDomainRefusal> {
        self.hook.touch(HookStage::Residual, cx)?;
        r[0] = z[0] - old - dt_s * (inputs[0] - inputs[1]);
        let f = self.discrete_force(*old, z[0]);
        outputs[0] = f;
        outputs[1] = -f;
        Ok(())
    }

    fn jvp_z(
        &self,
        old: &f64,
        _dt_s: f64,
        _inputs: &[f64],
        z: &[f64],
        dz: &[f64],
        dr: &mut [f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), OwnerDomainRefusal> {
        self.hook.touch(HookStage::JvpZ, cx)?;
        dr[0] = dz[0];
        let df = self.discrete_slope(*old, z[0]) * dz[0];
        d_outputs[0] = df;
        d_outputs[1] = -df;
        Ok(())
    }

    fn vjp_z(
        &self,
        old: &f64,
        _dt_s: f64,
        _inputs: &[f64],
        z: &[f64],
        bar_r: &[f64],
        bar_outputs: &[f64],
        bar_z: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), OwnerDomainRefusal> {
        self.hook.touch(HookStage::VjpZ, cx)?;
        let s = self.discrete_slope(*old, z[0]);
        bar_z[0] = bar_r[0] + s * (bar_outputs[0] - bar_outputs[1]);
        Ok(())
    }

    fn accept(
        &self,
        old: &f64,
        _dt_s: f64,
        _inputs: &[f64],
        z: &[f64],
        new: &mut f64,
        cx: &Cx<'_>,
    ) -> Result<Receipt, OwnerDomainRefusal> {
        self.hook.touch(HookStage::Accept, cx)?;
        *new = z[0];
        let f = self.discrete_force(*old, *new);
        let de = f * (*new - old);
        let scale = self.stored_energy_j(old)? + self.stored_energy_j(new)? + de.abs();
        Ok(Receipt::lossless(de, roundoff(scale)))
    }
}

struct OscMap {
    spring: NodeId,
    mass: NodeId,
}

impl StateMap for OscMap {
    fn dim(&self) -> usize {
        2
    }

    fn read(&self, system: &System, out: &mut [f64]) -> Result<(), AnalysisError> {
        out[0] = *system
            .state::<f64>(self.spring)
            .ok_or(AnalysisError::Invalid {
                what: "missing spring state",
            })?;
        out[1] = system
            .state::<Motion>(self.mass)
            .ok_or(AnalysisError::Invalid {
                what: "missing mass state",
            })?
            .velocity_m_s;
        Ok(())
    }

    fn write(&self, system: &mut System, x: &[f64]) -> Result<(), AnalysisError> {
        system.set_accepted_state(self.spring, x[0])?;
        system.set_accepted_state(
            self.mass,
            Motion {
                position_m: x[0],
                velocity_m_s: x[1],
            },
        )?;
        Ok(())
    }
}

/// Build a coupled damped Duffing oscillator: `Mass` + `InstrumentedSpring` +
/// `Damper` + constant or harmonic `Force` on one `common_flow` loop.
fn build_duffing_system(
    hook: Arc<FaultHook>,
    x0: f64,
    v0: f64,
    drive: Waveform,
) -> (System, NodeId, NodeId) {
    let mut b = SystemBuilder::new();
    let mass = b
        .add_with_tangent_and_stage_residual(
            "mass",
            Mass::new(1.5).unwrap(),
            Motion {
                position_m: x0,
                velocity_m_s: v0,
            },
        )
        .unwrap();
    let spring = b
        .add_with_tangent_and_stage_residual(
            "spring",
            InstrumentedSpring::new(40.0, 250.0, hook),
            x0,
        )
        .unwrap();
    let damper = b
        .add_with_tangent_and_stage_residual("damper", Damper::new(1.2).unwrap(), ())
        .unwrap();
    let force = b
        .add_with_tangent_and_stage_residual("drive", Force::new(drive), SourceAccount::default())
        .unwrap();
    let mp = b.port(mass, "p").unwrap();
    let sa = b.port(spring, "a").unwrap();
    let sb = b.port(spring, "b").unwrap();
    let da = b.port(damper, "a").unwrap();
    let db = b.port(damper, "b").unwrap();
    let dh = b.port(damper, "heat").unwrap();
    let fp = b.port(force, "p").unwrap();
    b.common_flow(mp, &[sa, da, fp]).unwrap();
    b.boundary(sb, Box::new(|_, _, out| out[0] = 0.0)).unwrap();
    b.boundary(db, Box::new(|_, _, out| out[0] = 0.0)).unwrap();
    b.heat_route(
        dh,
        &[],
        Some(fs_system::heat_sink("ambient", 300.0).unwrap()),
        fs_system::RouteTemperature::Fixed(300.0),
    )
    .unwrap();
    let sys = b.seal().unwrap();
    assert_eq!(
        sys.block_modes(),
        vec![BlockSolveMode::MonolithicNewtonKrylov]
    );
    (sys, spring, mass)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct StateBits {
    x: u64,
    pos: u64,
    vel: u64,
    time: u64,
    energy_res: u64,
}

fn snapshot_bits(sys: &System, spring: NodeId, mass: NodeId) -> StateBits {
    let x = *sys.state::<f64>(spring).unwrap();
    let m = *sys.state::<Motion>(mass).unwrap();
    StateBits {
        x: x.to_bits(),
        pos: m.position_m.to_bits(),
        vel: m.velocity_m_s.to_bits(),
        time: sys.time_s().to_bits(),
        energy_res: sys.ledger().energy_residual_j().to_bits(),
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn mid_newton_owner_refusal_propagates_verbatim_across_driver_and_analyses() {
    let hook = Arc::new(FaultHook::default());
    let gate = CancelGate::new_clock_free();
    let dt = 0.02;

    // 1. MonolithicNewtonKrylov: refuse mid-Newton inside StageResidual::residual
    //    (call #2 = after initial residual evaluation).
    let (mut sys, spring, mass) = build_duffing_system(
        Arc::clone(&hook),
        0.35,
        0.8,
        Waveform::constant(6.0).unwrap(),
    );
    let before = snapshot_bits(&sys, spring, mass);
    hook.arm_refusal(HookStage::Residual, 2, 42);
    let err = with_cx(&gate, 1, |cx| sys.step(dt, cx)).expect_err("mid-Newton refusal");
    match err {
        SystemError::Component { node, error, .. } => {
            assert_eq!(node, "spring");
            assert_eq!(
                error.downcast_ref::<OwnerDomainRefusal>(),
                Some(&OwnerDomainRefusal {
                    code: 42,
                    stage: "residual",
                }),
                "owner refusal must propagate verbatim, never NaN-masked"
            );
        }
        other => panic!("expected verbatim SystemError::Component, got {other:?}"),
    }
    assert_eq!(snapshot_bits(&sys, spring, mass), before);

    // 2. InterfaceNewton: refuse mid-Newton inside Component::propose (call #2).
    sys.set_solver_policy(BlockSolverPolicy::InterfaceNewton);
    assert_eq!(sys.block_modes(), vec![BlockSolveMode::InterfaceNewton]);
    hook.arm_refusal(HookStage::Propose, 2, 43);
    let err = with_cx(&gate, 2, |cx| sys.step(dt, cx)).expect_err("mid-interface-Newton refusal");
    match err {
        SystemError::Component { node, error, .. } => {
            assert_eq!(node, "spring");
            assert_eq!(
                error.downcast_ref::<OwnerDomainRefusal>(),
                Some(&OwnerDomainRefusal {
                    code: 43,
                    stage: "propose",
                })
            );
        }
        other => panic!("expected verbatim SystemError::Component, got {other:?}"),
    }
    assert_eq!(snapshot_bits(&sys, spring, mass), before);

    // 3. Stationary Newton-Krylov (`solve_stationary`): refuse mid-Newton
    //    on call #3.
    sys.set_solver_policy(BlockSolverPolicy::default());
    let map = OscMap { spring, mass };
    hook.arm_refusal(HookStage::Residual, 3, 44);
    let err = with_cx(&gate, 3, |cx| {
        sys.solve_stationary(&map, StationaryConfig::default(), cx)
    })
    .expect_err("mid-stationary-Newton refusal");
    match err {
        AnalysisError::System(SystemError::Component { node, error, .. }) => {
            assert_eq!(node, "spring");
            assert_eq!(
                error.downcast_ref::<OwnerDomainRefusal>(),
                Some(&OwnerDomainRefusal {
                    code: 44,
                    stage: "residual",
                })
            );
        }
        other => panic!("expected verbatim AnalysisError::System(Component), got {other:?}"),
    }
    assert_eq!(snapshot_bits(&sys, spring, mass), before);

    // 4. Forward tangent GMRES (`step_sensitivity_tangent`): refuse mid-GMRES
    //    inside `PortTangent::jvp` (call #1 — second GMRES operator apply,
    //    proving latch-free `FallibleLinearOp` propagation without NaN).
    hook.arm_refusal(HookStage::Jvp, 1, 45);
    let n_b = sys.boundary_scalar_count();
    let d_b = vec![1.0; n_b];
    let err = with_cx(&gate, 4, |cx| {
        sys.step_sensitivity_tangent(dt, &d_b, SensitivityConfig::default(), cx)
    })
    .expect_err("mid-GMRES tangent refusal");
    match err {
        AnalysisError::System(SystemError::Component { node, error, .. }) => {
            assert_eq!(node, "spring");
            assert_eq!(
                error.downcast_ref::<OwnerDomainRefusal>(),
                Some(&OwnerDomainRefusal {
                    code: 45,
                    stage: "jvp",
                })
            );
        }
        other => panic!("expected verbatim tangent owner refusal, got {other:?}"),
    }
    assert_eq!(snapshot_bits(&sys, spring, mass), before);

    // 5. Matrix-free IFT adjoint GMRES (`step_sensitivity_adjoint`): refuse
    //    mid-GMRES inside `PortTangent::vjp` (call #1 — second transposed
    //    operator apply, proving latch-free `ift_gradient_matfree_fallible`).
    hook.arm_refusal(HookStage::Vjp, 1, 46);
    let obj = StepObjective {
        dj_du: vec![1.0; sys.input_len()],
        dj_dy: Vec::new(),
        dj_db: vec![0.0; n_b],
    };
    let err = with_cx(&gate, 5, |cx| {
        sys.step_sensitivity_adjoint(dt, &obj, SensitivityConfig::default(), cx)
    })
    .expect_err("mid-GMRES adjoint refusal");
    match err {
        AnalysisError::System(SystemError::Component { node, error, .. }) => {
            assert_eq!(node, "spring");
            assert_eq!(
                error.downcast_ref::<OwnerDomainRefusal>(),
                Some(&OwnerDomainRefusal {
                    code: 46,
                    stage: "vjp",
                })
            );
        }
        other => panic!("expected verbatim adjoint owner refusal, got {other:?}"),
    }
    assert_eq!(snapshot_bits(&sys, spring, mass), before);

    // 6. Harmonic balance (`find_periodic_orbit_hb`): refuse mid-HB inside
    //    `try_island` (call #5, proving latch-free `FallibleOrbitProblem`).
    let omega = 4.0;
    let harmonic_drive = Waveform::sine(0.0, 5.0, omega, 0.0).unwrap();
    let (mut hb_sys, hb_spring, hb_mass) =
        build_duffing_system(Arc::clone(&hook), 0.0, 0.0, harmonic_drive);
    let hb_before = snapshot_bits(&hb_sys, hb_spring, hb_mass);
    let hb_map = OscMap {
        spring: hb_spring,
        mass: hb_mass,
    };
    let hb_cfg = PeriodicHbConfig {
        anchor: HbAnchor::Forced { omega },
        budget: HbBudget {
            harmonics: 2,
            max_newton: 8,
            tolerance: 1.0e-8,
            deflate_equilibrium: false,
        },
        scales: HbScales {
            states: vec![1.0, 1.0],
            equations: vec![1.0, 1.0],
            angular_frequency: omega,
        },
        probe_dt_s: 1.0e-3,
        seed: None,
    };
    hook.arm_refusal(HookStage::Residual, 5, 47);
    let err = with_cx(&gate, 6, |cx| {
        hb_sys.solve_periodic_hb(&hb_map, hb_cfg.clone(), cx)
    })
    .expect_err("mid-HB owner refusal");
    match err {
        AnalysisError::System(SystemError::Component { node, error, .. }) => {
            assert_eq!(node, "spring");
            assert_eq!(
                error.downcast_ref::<OwnerDomainRefusal>(),
                Some(&OwnerDomainRefusal {
                    code: 47,
                    stage: "residual",
                })
            );
        }
        other => panic!("expected verbatim HB owner refusal, got {other:?}"),
    }
    assert_eq!(snapshot_bits(&hb_sys, hb_spring, hb_mass), hb_before);
}

#[test]
#[allow(clippy::too_many_lines)]
fn g4_cancellation_storm_across_driver_modes_and_analyses() {
    let dt = 0.02;

    // A. Deterministic call-by-call cancellation sweep on MonolithicNewtonKrylov
    //    and InterfaceNewton: cancel on every single hook touch k = 0..total_calls,
    //    verifying exact Cancelled error, bit-identical rollback, and bit-identical
    //    resumption against an uninterrupted reference.
    for policy in [
        BlockSolverPolicy::default(),
        BlockSolverPolicy::InterfaceNewton,
    ] {
        let hook = Arc::new(FaultHook::default());
        let (mut ref_sys, ref_spring, ref_mass) = build_duffing_system(
            Arc::clone(&hook),
            0.35,
            0.8,
            Waveform::constant(6.0).unwrap(),
        );
        ref_sys.set_solver_policy(policy);
        let clean_gate = CancelGate::new_clock_free();
        with_cx(&clean_gate, 10, |cx| ref_sys.step(dt, cx)).expect("reference step succeeds");
        let total_touches = hook.total_calls();
        assert!(
            total_touches >= 3,
            "expected multiple Newton touches under {policy:?}, got {total_touches}"
        );
        let ref_bits = snapshot_bits(&ref_sys, ref_spring, ref_mass);

        let (mut sys, spring, mass) = build_duffing_system(
            Arc::clone(&hook),
            0.35,
            0.8,
            Waveform::constant(6.0).unwrap(),
        );
        sys.set_solver_policy(policy);
        let initial_bits = snapshot_bits(&sys, spring, mass);

        for k in 0..total_touches {
            let storm_gate = Arc::new(CancelGate::new_clock_free());
            hook.arm_cancel(k, Arc::clone(&storm_gate));
            let res = with_cx(&storm_gate, 10, |cx| sys.step(dt, cx));
            assert!(
                matches!(res, Err(SystemError::Cancelled)),
                "policy={policy:?} cancel_on={k}/{total_touches}: expected Cancelled, got {res:?}"
            );
            assert_eq!(
                snapshot_bits(&sys, spring, mass),
                initial_bits,
                "policy={policy:?} cancel_on={k}: state mutated on cancel"
            );
        }

        // Resume with clean Cx and prove bit-identity to uninterrupted run.
        hook.reset();
        with_cx(&clean_gate, 10, |cx| sys.step(dt, cx)).expect("resumed step succeeds");
        assert_eq!(snapshot_bits(&sys, spring, mass), ref_bits);
    }

    // B. Deterministic cancellation sweep on tangent GMRES, adjoint GMRES,
    //    stationary equilibrium, and harmonic balance.
    {
        let hook = Arc::new(FaultHook::default());
        let (mut sys, spring, mass) = build_duffing_system(
            Arc::clone(&hook),
            0.35,
            0.8,
            Waveform::constant(6.0).unwrap(),
        );
        let before = snapshot_bits(&sys, spring, mass);
        let n_b = sys.boundary_scalar_count();
        let d_b = vec![1.0; n_b];
        let obj = StepObjective {
            dj_du: vec![1.0; sys.input_len()],
            dj_dy: Vec::new(),
            dj_db: vec![0.0; n_b],
        };
        let map = OscMap { spring, mass };

        for k in 0..6 {
            let g = Arc::new(CancelGate::new_clock_free());
            hook.arm_cancel(k, Arc::clone(&g));
            let err = with_cx(&g, 20, |cx| {
                sys.step_sensitivity_tangent(dt, &d_b, SensitivityConfig::default(), cx)
            })
            .expect_err("tangent storm must cancel");
            assert!(matches!(err, AnalysisError::Cancelled), "k={k}: {err:?}");
            assert_eq!(snapshot_bits(&sys, spring, mass), before);

            let g2 = Arc::new(CancelGate::new_clock_free());
            hook.arm_cancel(k, Arc::clone(&g2));
            let err2 = with_cx(&g2, 21, |cx| {
                sys.step_sensitivity_adjoint(dt, &obj, SensitivityConfig::default(), cx)
            })
            .expect_err("adjoint storm must cancel");
            assert!(matches!(err2, AnalysisError::Cancelled), "k={k}: {err2:?}");
            assert_eq!(snapshot_bits(&sys, spring, mass), before);

            let g3 = Arc::new(CancelGate::new_clock_free());
            hook.arm_cancel(k, Arc::clone(&g3));
            let err3 = with_cx(&g3, 22, |cx| {
                sys.solve_stationary(&map, StationaryConfig::default(), cx)
            })
            .expect_err("stationary storm must cancel");
            assert!(matches!(err3, AnalysisError::Cancelled), "k={k}: {err3:?}");
            assert_eq!(snapshot_bits(&sys, spring, mass), before);
        }

        // Harmonic balance cancellation storm.
        let omega = 4.0;
        let (mut hb_sys, hb_spring, hb_mass) = build_duffing_system(
            Arc::clone(&hook),
            0.0,
            0.0,
            Waveform::sine(0.0, 5.0, omega, 0.0).unwrap(),
        );
        let hb_before = snapshot_bits(&hb_sys, hb_spring, hb_mass);
        let hb_map = OscMap {
            spring: hb_spring,
            mass: hb_mass,
        };
        let hb_cfg = PeriodicHbConfig {
            anchor: HbAnchor::Forced { omega },
            budget: HbBudget {
                harmonics: 2,
                max_newton: 8,
                tolerance: 1.0e-8,
                deflate_equilibrium: false,
            },
            scales: HbScales {
                states: vec![1.0, 1.0],
                equations: vec![1.0, 1.0],
                angular_frequency: omega,
            },
            probe_dt_s: 1.0e-3,
            seed: None,
        };
        for k in [0, 1, 4, 9] {
            let g4 = Arc::new(CancelGate::new_clock_free());
            hook.arm_cancel(k, Arc::clone(&g4));
            let err4 = with_cx(&g4, 23, |cx| {
                hb_sys.solve_periodic_hb(&hb_map, hb_cfg.clone(), cx)
            })
            .expect_err("HB storm must cancel");
            assert!(matches!(err4, AnalysisError::Cancelled), "k={k}: {err4:?}");
            assert_eq!(snapshot_bits(&hb_sys, hb_spring, hb_mass), hb_before);
        }
    }

    // C. Concurrent cross-thread G4 cancellation storm on multi-step trajectory:
    //    run N steps continuously while a peer thread requests cancellation at
    //    varied microsecond delays; every cancelled run must leave accepted
    //    state bit-identical to the exact completed-step reference and resume
    //    to bit-identical final state.
    let total_steps: usize = 60;
    let clean_hook = Arc::new(FaultHook::default());
    let (mut ref_sys, ref_s, ref_m) = build_duffing_system(
        Arc::clone(&clean_hook),
        0.35,
        0.8,
        Waveform::constant(6.0).unwrap(),
    );
    let clean_gate = CancelGate::new_clock_free();
    let mut checkpoints = Vec::with_capacity(total_steps + 1);
    checkpoints.push(snapshot_bits(&ref_sys, ref_s, ref_m));
    for _ in 0..total_steps {
        with_cx(&clean_gate, 99, |cx| ref_sys.step(0.01, cx)).expect("ref step");
        checkpoints.push(snapshot_bits(&ref_sys, ref_s, ref_m));
    }

    let mut observed_mid_run_cancel = false;
    for trial in 0..10_u64 {
        let storm_gate = Arc::new(CancelGate::new_clock_free());
        let trigger_gate = Arc::clone(&storm_gate);
        let delay_us = (trial % 5) * 40 + 10;
        let trigger = thread::spawn(move || {
            thread::sleep(Duration::from_micros(delay_us));
            trigger_gate.request();
        });

        let (mut sys, s, m) = build_duffing_system(
            Arc::clone(&clean_hook),
            0.35,
            0.8,
            Waveform::constant(6.0).unwrap(),
        );
        let mut completed = 0_usize;
        while completed < total_steps {
            match with_cx(&storm_gate, 99, |cx| sys.step(0.01, cx)) {
                Ok(_) => completed += 1,
                Err(SystemError::Cancelled) => {
                    observed_mid_run_cancel = true;
                    break;
                }
                Err(other) => panic!("unexpected non-Cancelled error in storm: {other:?}"),
            }
        }
        trigger.join().expect("storm thread joins");

        // Accepted state after cancellation MUST match exact completed step bits.
        assert_eq!(
            snapshot_bits(&sys, s, m),
            checkpoints[completed],
            "trial={trial} completed={completed}: cancelled step leaked state"
        );

        // Resume remaining steps on fresh uncancelled Cx and verify bit-identical finish.
        for _ in completed..total_steps {
            with_cx(&clean_gate, 99, |cx| sys.step(0.01, cx)).expect("resumed step");
        }
        assert_eq!(snapshot_bits(&sys, s, m), checkpoints[total_steps]);
    }
    let _ = observed_mid_run_cancel;
}

#[test]
fn cx_boundary_adapter_and_zero_refusal_latches_in_kernel() {
    // 1. Verify Cx::cancel_predicate adapts &Cx to unmigrated closure-based
    //    LinearOp::apply_controlled without duplicating CancelGate plumbing.
    struct DiagOp;
    impl LinearOp for DiagOp {
        fn n(&self) -> usize {
            2
        }
        fn apply(&self, x: &[f64], y: &mut [f64]) {
            y[0] = 2.0 * x[0];
            y[1] = 3.0 * x[1];
        }
        fn apply_transpose(&self, x: &[f64], y: &mut [f64]) {
            // Diagonal operator is symmetric.
            self.apply(x, y);
        }
    }
    let op = DiagOp;
    let gate = CancelGate::new_clock_free();
    let mut y = [0.0; 2];
    with_cx(&gate, 7, |cx| {
        let mut pred = cx.cancel_predicate();
        op.apply_controlled(&[1.0, 2.0], &mut y, &mut pred)
            .expect("uncancelled apply succeeds");
    });
    assert_eq!(y[0].to_bits(), 2.0_f64.to_bits());
    assert_eq!(y[1].to_bits(), 6.0_f64.to_bits());

    gate.request();
    with_cx(&gate, 7, |cx| {
        let mut pred = cx.cancel_predicate();
        let err = op
            .apply_controlled(&[1.0, 2.0], &mut y, &mut pred)
            .expect_err("cancelled predicate interrupts apply");
        assert_eq!(err, OperatorApplyError::Interrupted);
    });

    // 2. Verify no RefCell refusal latches remain anywhere in crates/fs-system/src.
    let src_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut stack = vec![src_root];
    let mut forbidden_hits = Vec::new();
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir).expect("read src dir") {
            let path = entry.expect("dir entry").path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().and_then(|e| e.to_str()) == Some("rs") {
                let text = std::fs::read_to_string(&path).expect("read rs file");
                for (lineno, line) in text.lines().enumerate() {
                    if line.contains("RefCell<Option<") || line.contains("latch_refusal") {
                        forbidden_hits.push(format!("{}:{}: {}", path.display(), lineno + 1, line));
                    }
                }
            }
        }
    }
    assert!(
        forbidden_hits.is_empty(),
        "RefCell refusal latches found in fs-system/src:\n{}",
        forbidden_hits.join("\n")
    );
}
