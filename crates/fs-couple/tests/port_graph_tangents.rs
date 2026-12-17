//! G1/G3 scalar interface checks against the midpoint owner equations.

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_couple::port_graph::{JunctionProblem, JunctionRefusal, PortGraphBuilder};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_ports::{
    CoordinateBinding, JunctionLaw, PortKind, PortOrientation, PortSchema, PortTimestamp, StableId,
};
use fs_solver::{FallibleNonlinearProblem, NewtonKrylovConfig, solve_fallible_newton_krylov};
use fs_system::constitutive::{CapacitorChargeCurve, NonlinearCapacitor};
use fs_system::elements::{ModalBank, ModalBankState, Storage};

const KIND: PortKind = PortKind::MechanicalForceVelocity;

fn id(name: &str) -> StableId {
    StableId::new(name).unwrap()
}

fn port(name: &str) -> PortSchema {
    KIND.scalar_seed_schema(
        id(name),
        CoordinateBinding::new(id("si"), id("axis"), PortOrientation::OutwardFromOwner),
        PortTimestamp::new(id("step"), 0),
    )
    .unwrap()
}

fn run(test: impl FnOnce(&Cx<'_>, &CancelGate)) {
    let gate = CancelGate::new();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 164,
                kernel_id: 1,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        test(&cx, &gate);
    });
}

#[test]
fn assembled_jacobian_matches_central_fd() {
    let mut builder = PortGraphBuilder::default();
    let a = builder.node(&[port("p0")]).unwrap();
    let b = builder.node(&[port("p0"), port("p1")]).unwrap();
    let c = builder.node(&[port("p0")]).unwrap();
    // The first junction visits nodes in reverse order and uses b's second port.
    builder
        .connect(
            id("right"),
            &[(c, 0), (b, 1)],
            JunctionLaw::CommonEffort {
                flow_signs: vec![1, -1],
            },
        )
        .unwrap();
    builder
        .connect(
            id("left"),
            &[(b, 0), (a, 0)],
            JunctionLaw::CommonEffort {
                flow_signs: vec![1, 1],
            },
        )
        .unwrap();
    let graph = builder.build().unwrap();
    let bank = |mass, phi| ModalBank::new(KIND, vec![mass], vec![0.0], vec![0.0], phi).unwrap();
    let owners = [
        bank(1.0, vec![1.0]),
        bank(2.0, vec![1.0, 2.0]),
        bank(4.0, vec![1.0]),
    ];
    let states = [0.3, -0.1, 0.2].map(|v| ModalBankState::new(vec![0.0], vec![v]).unwrap());
    let mut problem = JunctionProblem::new(&graph, 0.2).unwrap();
    for (i, node) in [(2, c), (0, a), (1, b)] {
        problem.bind(node, &owners[i], &states[i]).unwrap();
    }
    run(|cx, _| {
        // Midpoint mobility is dt/(2m). The middle body's signed
        // participation in junction order is [-2, 1].
        // The graph sums outward flows, opposite to owner velocities.
        let expected = [[-0.225, 0.1], [0.1, -0.15]];
        let x = [0.7_f64, -0.3];
        for j in 0..2 {
            let mut unit = [0.0; 2];
            unit[j] = 1.0;
            let mut column = [0.0; 2];
            problem.jacobian_apply(&x, &unit, &mut column, cx).unwrap();
            let h = f64::EPSILON.cbrt() * (1.0 + x[j].abs());
            let residual = |step| {
                let mut trial = x;
                trial[j] += step;
                let mut out = [0.0; 2];
                problem.residual(&trial, &mut out, cx).unwrap();
                out
            };
            let (plus, minus) = (residual(h), residual(-h));
            for i in 0..2 {
                let fd = (plus[i] - minus[i]) / (2.0 * h);
                assert!((column[i] - fd).abs() < 1e-8);
                assert!((column[i] - expected[i][j]).abs() < 1e-14);
            }
        }
        let config = NewtonKrylovConfig {
            absolute_tolerance: 1e-14,
            relative_tolerance: 0.0,
            forcing_maximum: 1e-9,
            linear_restart: 2,
            max_linear_cycles: 2,
            ..NewtonKrylovConfig::default()
        };
        let solved = solve_fallible_newton_krylov(&problem, x.to_vec(), config, 4, cx).unwrap();
        assert!(solved.report.converged, "{:?}", solved.report);
        assert!(solved.jacobian_evaluations > 0);
        // Direct two-by-two solve against the initial outward flows [-0.4, -0.2].
        let det = 0.225 * 0.15 - 0.1 * 0.1;
        assert!((solved.x[0] + 0.08 / det).abs() < 1e-12);
        assert!((solved.x[1] + 0.085 / det).abs() < 1e-12);
    });
}

#[test]
fn fd_reference_is_itself_converging() {
    // A linear node would give only rounding noise on this ladder. Cross
    // a slope change in V(q) so the discrete mean includes a 1/current term.
    let kind = PortKind::ElectricalVoltageCurrent;
    let terminal = kind
        .scalar_seed_schema(
            id("p"),
            CoordinateBinding::new(id("si"), id("lead"), PortOrientation::OutwardFromOwner),
            PortTimestamp::new(id("step"), 0),
        )
        .unwrap();
    let mut builder = PortGraphBuilder::default();
    let a = builder.node(std::slice::from_ref(&terminal)).unwrap();
    let b = builder.node(&[terminal]).unwrap();
    builder
        .connect(
            id("loop"),
            &[(a, 0), (b, 0)],
            JunctionLaw::CommonFlow {
                effort_signs: vec![1, -1],
            },
        )
        .unwrap();
    let graph = builder.build().unwrap();
    let curve = CapacitorChargeCurve::try_new(vec![(-0.1, -0.1), (0.0, 0.0), (0.1, 0.3)]).unwrap();
    let capacitor = NonlinearCapacitor::new(curve);
    let linear = Storage::in_domain(kind, 2.0).unwrap();
    let mut problem = JunctionProblem::new(&graph, 1.0).unwrap();
    problem.bind(a, &capacitor, &-0.02).unwrap();
    problem.bind(b, &linear, &0.0).unwrap();
    run(|cx, _| {
        let current = -0.04_f64;
        let mut derivative = [0.0];
        problem
            .jacobian_apply(&[current], &[1.0], &mut derivative, cx)
            .unwrap();
        // For t = -current the signed mean voltage is 1.75t - 0.06 + 0.0004/t.
        assert!((derivative[0] + 1.5).abs() < 1e-14);
        let value = |i| {
            let mut out = [0.0];
            problem.residual(&[i], &mut out, cx).unwrap();
            out[0]
        };
        let h = f64::EPSILON.cbrt() * (1.0 + current.abs());
        let errors = [h, h / 2.0, h / 4.0].map(|step| {
            let fd = (value(current + step) - value(current - step)) / (2.0 * step);
            (fd - derivative[0]).abs()
        });
        assert!(errors[0] < 1e-8, "{errors:?}");
        for pair in errors.windows(2) {
            assert!((3.8..4.2).contains(&(pair[0] / pair[1])), "{errors:?}");
        }
        let mut out = [7.0];
        assert!(
            matches!(problem.residual(&[-1.0], &mut out, cx), Err(JunctionRefusal::Owner(node, _)) if node == a)
        );
        assert_eq!(out, [7.0]);
        assert!((value(current) - 0.02).abs() < 1e-14);
    });
}

#[test]
fn common_flow_respects_orientation_and_refusals_leave_output_intact() {
    let mut builder = PortGraphBuilder::default();
    let a = builder.node(&[port("p")]).unwrap();
    let b = builder.node(&[port("p")]).unwrap();
    builder
        .connect(
            id("joint"),
            &[(a, 0), (b, 0)],
            JunctionLaw::CommonFlow {
                effort_signs: vec![1, -1],
            },
        )
        .unwrap();
    let graph = builder.build().unwrap();
    let storage = Storage::new(2.0).unwrap();
    let wrong = ModalBank::new(KIND, vec![1.0], vec![0.0], vec![0.0], vec![1.0]).unwrap();
    let state = wrong.zero_state();
    assert!(JunctionProblem::new(&graph, 0.0).is_err());
    let mut problem = JunctionProblem::new(&graph, 0.5).unwrap();
    assert!(matches!(
        problem.bind(a, &wrong, &state),
        Err(JunctionRefusal::IncompatiblePort(_, 0))
    ));
    problem.bind(a, &storage, &2.0).unwrap();
    assert!(problem.bind(a, &storage, &2.0).is_err());
    run(|cx, gate| {
        let mut out = [42.0];
        assert!(problem.residual(&[1.0], &mut out, cx).is_err());
        assert_eq!(out, [42.0]);
        problem.bind(b, &storage, &1.0).unwrap();
        problem.residual(&[1.0], &mut out, cx).unwrap();
        assert_eq!(out, [0.25]);
        problem
            .jacobian_apply(&[1.0], &[-2.0], &mut out, cx)
            .unwrap();
        assert_eq!(out, [0.5]);
        assert!(problem.jacobian_apply(&[1.0], &[], &mut out, cx).is_err());
        assert!(problem.residual(&[f64::NAN], &mut out, cx).is_err());
        gate.request();
        assert!(matches!(
            problem.residual(&[1.0], &mut out, cx),
            Err(JunctionRefusal::Cancelled)
        ));
        assert_eq!(out, [0.5]);
    });
}
