//! Sparse port-Hamiltonian Component conformance, sparse-vs-dense parity,
//! large sparse 256-state chain stepping, and `fs-system` composition.

use core::num::NonZeroUsize;

use fs_couple::sparse_phs::SparsePortHamiltonianComponent;
use fs_exec::{CancelGate, Cx};
use fs_phs::sparse::{SparsePhsSolveConfig, SparsePortHamiltonian};
use fs_phs::{PortHamiltonian, QuadraticStorage};
use fs_ports::component::conformance::{
    Case, check_component, check_port_tangent, check_stage_residual,
};
use fs_ports::component::{Component, PortRole, PortSpec, Proposal};
use fs_ports::{PortKind, StableId};
use fs_sparse::Coo;
use fs_system::SystemBuilder;
use fs_system::elements::HeatCapacity;

fn with_cx<R>(run: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new();
    let pool = fs_alloc::ArenaPool::new(fs_alloc::ArenaConfig::default());
    pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            fs_exec::StreamKey {
                seed: 512,
                kernel_id: 9,
                tile: 0,
                iteration: 0,
            },
            fs_exec::Budget::INFINITE,
            fs_exec::ExecMode::Deterministic,
        );
        run(&cx)
    })
}

fn mechanical_port(name: &str) -> PortSpec {
    PortSpec::power(
        StableId::new(name).unwrap(),
        PortKind::MechanicalForceVelocity,
        PortRole::EffortIn,
        NonZeroUsize::MIN,
    )
    .unwrap()
}

#[test]
fn sparse_phs_component_matches_dense_phs_step_and_passes_full_conformance_kit() {
    // 2-mass coupled damped oscillator (4 states: [q1, p1, q2, p2], 2 force ports).
    let n = 4;
    let m = 2;
    let (k1, k12, k2) = (40.0, 15.0, 25.0);
    let (m1, m2) = (1.5, 2.0);
    let (c1, c12, c2) = (0.3, 0.2, 0.5);

    #[rustfmt::skip]
    let j_dense = vec![
        0.0,  1.0,  0.0,  0.0,
       -1.0,  0.0,  0.0,  0.0,
        0.0,  0.0,  0.0,  1.0,
        0.0,  0.0, -1.0,  0.0,
    ];
    #[rustfmt::skip]
    let r_dense = vec![
        0.0,  0.0,       0.0,  0.0,
        0.0,  c1 + c12,  0.0, -c12,
        0.0,  0.0,       0.0,  0.0,
        0.0, -c12,       0.0,  c2 + c12,
    ];
    #[rustfmt::skip]
    let q_dense = vec![
        k1 + k12, 0.0,      -k12,      0.0,
        0.0,      1.0 / m1,  0.0,      0.0,
       -k12,      0.0,       k2 + k12, 0.0,
        0.0,      0.0,       0.0,      1.0 / m2,
    ];
    #[rustfmt::skip]
    let g_dense = vec![
        0.0, 0.0,
        1.0, 0.0,
        0.0, 0.0,
        0.0, 1.0,
    ];

    let dense_phs = PortHamiltonian::new(
        n,
        m,
        j_dense.clone(),
        r_dense.clone(),
        g_dense.clone(),
        Box::new(QuadraticStorage::new(q_dense.clone(), n).unwrap()),
    )
    .unwrap();
    let sparse_phs =
        SparsePortHamiltonian::from_dense(n, m, &j_dense, &r_dense, &q_dense, &g_dense).unwrap();
    let component = SparsePortHamiltonianComponent::new(
        sparse_phs,
        vec![mechanical_port("left"), mechanical_port("right")],
        SparsePhsSolveConfig::default(),
    )
    .unwrap();

    let state = vec![0.12, -0.35, -0.08, 0.25];
    let stale = vec![-0.4, 0.9, 0.3, -0.7];
    let inputs = [1.8, -0.9, 300.0];
    let dt_s = 0.01;

    // 1. Parity against dense `fs_phs::step` (Gonzalez discrete gradient reduces
    //    to midpoint for quadratic storage).
    let dense_record = fs_phs::step(&dense_phs, &state, &[inputs[0], inputs[1]], dt_s).unwrap();

    with_cx(|cx| {
        let mut sparse_next = stale.clone();
        let mut sparse_out = [f64::NAN; 3];
        let Proposal::Step(receipt) = component
            .propose(&state, dt_s, &inputs, &mut sparse_next, &mut sparse_out, cx)
            .unwrap()
        else {
            panic!("expected full step");
        };

        for (a, b) in sparse_next.iter().zip(&dense_record.x) {
            assert!(
                (a - b).abs() < 1e-12 * b.abs().max(1.0),
                "state mismatch: sparse={a}, dense={b}"
            );
        }
        for (a, b) in sparse_out[..m].iter().zip(&dense_record.y) {
            assert!(
                (a - b).abs() < 1e-12 * b.abs().max(1.0),
                "port output mismatch: sparse={a}, dense={b}"
            );
        }
        assert!(
            (receipt.dissipated_j - dense_record.dissipated).abs()
                < 1e-12 * dense_record.dissipated.abs().max(1.0)
        );
        let dense_delta_h = dense_phs.hamiltonian(&dense_record.x) - dense_phs.hamiltonian(&state);
        assert!(
            (receipt.stored_change_j - dense_delta_h).abs()
                < 1e-12 * dense_delta_h.abs().max(1.0)
        );

        // 2. Full conformance kit: Component, PortTangent, StageResidual.
        let case = Case {
            state: &state,
            stale: &stale,
            dt_s,
            inputs: &inputs,
        };
        check_component(&component, &case, cx).expect("check_component must pass");
        check_port_tangent(&component, &case, 1e-5, 1e-9, cx)
            .expect("check_port_tangent must pass");
        let z_sol = component.solve_stage(&state, dt_s, &inputs, cx).unwrap();
        check_stage_residual(&component, &case, &z_sol, 1e-5, 1e-9, cx)
            .expect("check_stage_residual must pass");

        // 3. State codec & identity words round-trip.
        let mut words = Vec::new();
        assert!(component.encode_state(&state, &mut words));
        assert_eq!(component.decode_state(&words), Some(state.clone()));
        let mut id_words = Vec::new();
        component.identity_words(&mut id_words);
        assert!(!id_words.is_empty());
    });
}

#[test]
fn large_sparse_256_state_chain_conforms_and_steps_inside_fs_system() {
    // 128 coupled masses = 256 states (a dense 256x256 system would allocate
    // 65,536 floats per matrix; here every operator is O(n) sparse CSR).
    let masses = 128;
    let n = 2 * masses;
    let stiffness = 20.0;
    let damping = 0.25;

    let mut j_coo = Coo::new(n, n);
    let mut r_coo = Coo::new(n, n);
    let mut q_coo = Coo::new(n, n);
    let mut g_coo = Coo::new(n, 2);

    for k in 0..masses {
        let qi = 2 * k;
        let pi = 2 * k + 1;
        j_coo.push(qi, pi, 1.0);
        j_coo.push(pi, qi, -1.0);
        r_coo.push(pi, pi, damping);
        q_coo.push(pi, pi, 1.0);
        q_coo.push(qi, qi, 2.0 * stiffness);
        if k + 1 < masses {
            let qn = 2 * (k + 1);
            q_coo.push(qi, qn, -stiffness);
            q_coo.push(qn, qi, -stiffness);
        }
    }
    g_coo.push(1, 0, 1.0);
    g_coo.push(2 * (masses - 1) + 1, 1, 1.0);

    let sparse = SparsePortHamiltonian::new(
        j_coo.assemble(),
        r_coo.assemble(),
        q_coo.assemble(),
        g_coo.assemble(),
    )
    .unwrap();
    assert!(sparse.nnz_total() < 1500);

    let component = SparsePortHamiltonianComponent::new(
        sparse,
        vec![mechanical_port("left"), mechanical_port("right")],
        SparsePhsSolveConfig::default(),
    )
    .unwrap();

    let state: Vec<f64> = (0..n)
        .map(|i| if i % 2 == 0 { 0.01 * ((i as f64) * 0.1).sin() } else { 0.02 * ((i as f64) * 0.07).cos() })
        .collect();
    let stale: Vec<f64> = state.iter().map(|v| -0.5 * v + 0.003).collect();
    let inputs = [2.5, -1.25, 300.0];
    let dt_s = 0.005;

    with_cx(|cx| {
        let case = Case {
            state: &state,
            stale: &stale,
            dt_s,
            inputs: &inputs,
        };
        check_component(&component, &case, cx).expect("256-state check_component");
        check_port_tangent(&component, &case, 1e-5, 1e-8, cx)
            .expect("256-state check_port_tangent");
        let z_sol = component.solve_stage(&state, dt_s, &inputs, cx).unwrap();
        check_stage_residual(&component, &case, &z_sol, 1e-5, 1e-8, cx)
            .expect("256-state check_stage_residual");

        // Compose inside fs-system::System with a finite thermal capacity and prescribed drives.
        let mut builder = SystemBuilder::new();
        let chain_id = builder
            .add_with_tangent_and_stage_residual("chain", component, state.clone())
            .unwrap();
        let body_id = builder
            .add_with_tangent("thermal_body", HeatCapacity::new(50.0).unwrap(), 300.0)
            .unwrap();
        let heat = builder.port(chain_id, "heat").unwrap();
        builder
            .bond(builder.port(body_id, "heat").unwrap(), heat)
            .unwrap();
        builder
            .boundary(
                builder.port(chain_id, "left").unwrap(),
                Box::new(|_, _, values| values[0] = 2.5),
            )
            .unwrap();
        builder
            .boundary(
                builder.port(chain_id, "right").unwrap(),
                Box::new(|_, _, values| values[0] = -1.25),
            )
            .unwrap();
        let mut system = builder.seal().unwrap();
        assert!(system.guess(heat, &[300.0]));
        for _ in 0..5 {
            system.step(dt_s, cx).unwrap();
        }
        let dissipated = system.ledger().nodes[chain_id.index()].dissipated_j.value();
        let thermal_gain = system.ledger().nodes[body_id.index()]
            .stored_change_j
            .value();
        assert!(dissipated > 0.0);
        assert!(
            (dissipated - thermal_gain).abs() < 1e-11 * dissipated.max(1.0),
            "First Law mismatch between sparse PHS dissipation {dissipated} and thermal body gain {thermal_gain}"
        );
    });
}
