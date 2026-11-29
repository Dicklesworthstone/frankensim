//! Charge continuity must remain an equation when capacitor charges are pC.

use fs_phs::circuit::{Branch, CircuitGraph, assemble_circuit};

#[test]
fn picofarad_rc_does_not_accept_a_frozen_charge_at_voltage_scale_tolerance() {
    for capacitance in [1.0_f64, 1e-9, 1e-12, 1e-15] {
        let graph = CircuitGraph {
            node_count: 2,
            branches: vec![
                (
                    1,
                    0,
                    Branch::Resistor {
                        ohms: capacitance.recip(),
                    },
                ),
                (
                    1,
                    0,
                    Branch::Capacitor {
                        farads: capacitance,
                    },
                ),
            ],
            transformers: vec![],
        };
        let circuit = assemble_circuit(&graph).unwrap();
        // This already-consistent physical state avoids an unrelated algebraic
        // initialization transient masking the missing charge convergence test.
        let before = vec![capacitance, 1.0, -capacitance];
        assert_eq!(
            circuit.consistent_initial_state(&before, &[]).unwrap(),
            before
        );
        let dt = 0.01;
        let (step, defect) = circuit.step_audited(&before, &[], dt).unwrap();
        let expected = capacitance * (1.0 - dt / 2.0) / (1.0 + dt / 2.0);
        assert!(
            (step.x[0] / expected - 1.0).abs() < 2e-12,
            "C={capacitance:e}: q1={:e}, expected={expected:e}",
            step.x[0]
        );
        assert!(
            defect / capacitance < 2e-13,
            "C={capacitance:e}, defect={defect:e}"
        );
    }
}

#[test]
fn a_farad_scale_branch_cannot_hide_a_picocoulomb_branch_in_the_same_dae() {
    let small = 1e-12_f64;
    let graph = CircuitGraph {
        node_count: 3,
        branches: vec![
            (1, 0, Branch::Capacitor { farads: small }),
            (2, 0, Branch::Capacitor { farads: 1.0 }),
            (
                1,
                0,
                Branch::Resistor {
                    ohms: small.recip(),
                },
            ),
            (2, 0, Branch::Resistor { ohms: 1.0 }),
        ],
        transformers: vec![],
    };
    let circuit = assemble_circuit(&graph).unwrap();
    let before = vec![small, 1.0, 1.0, 1.0, -small, -1.0];
    let (step, _) = circuit.step_audited(&before, &[], 0.01).unwrap();
    let expected = 0.995 / 1.005;
    assert!((step.x[0] / small - expected).abs() < 2e-12);
    assert!((step.x[1] - expected).abs() < 2e-12);
}

#[test]
fn a_femtoampere_source_is_not_discarded_at_a_volt_biased_capacitor_node() {
    let capacitance = 1e-12;
    let current = 1e-15;
    let graph = CircuitGraph {
        node_count: 2,
        branches: vec![
            (
                1,
                0,
                Branch::Capacitor {
                    farads: capacitance,
                },
            ),
            (1, 0, Branch::CurrentSource { port: 0 }),
        ],
        transformers: vec![],
    };
    let circuit = assemble_circuit(&graph).unwrap();
    // Capacitor/source were at equilibrium before the source switched on.
    let before = vec![capacitance, 1.0, 0.0];
    let (step, defect) = circuit.step_audited(&before, &[current], 1.0).unwrap();
    assert!((step.x[0] / (capacitance + current) - 1.0).abs() < 2e-13);
    let work = current * (1.0 + 0.5 * current / capacitance);
    assert!((step.supplied / work - 1.0).abs() < 2e-13);
    assert!(defect < 1e-25);
}

#[test]
fn a_nearly_cancelled_ac_voltage_does_not_hide_femtoampere_charge_continuity() {
    let capacitance = 1e-12;
    let current = 1e-15;
    let graph = CircuitGraph {
        node_count: 3,
        branches: vec![
            (1, 0, Branch::VoltageSource { port: 0 }),
            (2, 0, Branch::Capacitor { farads: capacitance }),
            (2, 0, Branch::CurrentSource { port: 1 }),
        ],
        transformers: vec![],
    };
    let circuit = assemble_circuit(&graph).unwrap();
    let mut initial = vec![0.0; circuit.system.state_dim()];
    initial[circuit.charge_index[0]] = capacitance;
    let before = circuit.consistent_initial_state(&initial, &[1.0, 0.0]).unwrap();
    // The source's next endpoint has opposite sign and order-one-volt
    // magnitude, so its midpoint cannot resolve the requested 1e-18 V.
    // That row needs its own endpoint roundoff allowance; the independent
    // current/charge rows still resolve
    // this actual femtoampere drive at the original physical accuracy.
    let (step, defect) = circuit.step_audited(&before, &[1e-18, current], 1.0).unwrap();
    let added_charge = step.x[circuit.charge_index[0]] - capacitance;
    assert!((added_charge / current - 1.0).abs() < 2e-12);
    let work = current * (1.0 + 0.5 * current / capacitance);
    assert!((step.supplied / work - 1.0).abs() < 2e-13);
    assert!(defect < 1e-25);
}

#[test]
fn zero_volt_source_release_converges_across_arbitrary_resistor_values() {
    // Regression for frankensim-ua08k: on a 0 V release (gu[row] == 0), a
    // homogeneous algebraic clamp row v_1 = 0 has |res| / |row terms| == 1.0
    // for any nonzero LU roundoff down to subnormal underflow unless scaled by
    // its coupled column balance.
    let current = 51.203_298_557_328_914;
    let dt = 0.1;
    for ohms in [
        1.0 / 1.271_709_598_866_180_4,
        1.0 / 1.189_452_014_036_090_7,
        0.7,
        1e-3,
        1e6,
    ] {
        let circuit = assemble_circuit(&CircuitGraph {
            node_count: 3,
            branches: vec![
                (1, 0, Branch::VoltageSource { port: 0 }),
                (1, 2, Branch::Resistor { ohms }),
                (2, 0, Branch::CurrentSource { port: 1 }),
            ],
            transformers: vec![],
        })
        .unwrap();
        let seed = vec![0.0; circuit.system.state_dim()];
        let input = [0.0, -current];
        let x0 = circuit.consistent_initial_state(&seed, &input).unwrap();
        let (step, defect) = circuit.step_audited(&x0, &input, dt).unwrap();
        assert!(
            step.newton_iters <= 2,
            "R={ohms:e}: expected fast linear convergence, got {} iters",
            step.newton_iters
        );
        let expected_v2 = -ohms * current;
        let expected_diss = dt * ohms * current * current;
        assert!((step.y[0] - current).abs() <= 1e-11 * current);
        assert!((step.y[1] - expected_v2).abs() <= 1e-11 * expected_v2.abs());
        assert!((step.dissipated - expected_diss).abs() <= 1e-11 * expected_diss);
        assert!(defect <= 1e-11 * expected_diss);
    }

    // Two-node ungrounded 0 V clamp (v_1 - v_2 = 0) with both nodes at 0 V.
    let two_node = assemble_circuit(&CircuitGraph {
        node_count: 4,
        branches: vec![
            (1, 0, Branch::VoltageSource { port: 0 }),
            (1, 2, Branch::VoltageSource { port: 1 }),
            (2, 3, Branch::Resistor { ohms: 1.0 / 1.271_709_598_866_180_4 }),
            (3, 0, Branch::CurrentSource { port: 2 }),
        ],
        transformers: vec![],
    })
    .unwrap();
    let seed = vec![0.0; two_node.system.state_dim()];
    let input = [0.0, 0.0, -current];
    let x0 = two_node.consistent_initial_state(&seed, &input).unwrap();
    let (step, defect) = two_node.step_audited(&x0, &input, dt).unwrap();
    assert!(step.newton_iters <= 2);
    assert!((step.y[0] - current).abs() <= 1e-11 * current);
    assert!(defect <= 1e-11 * step.dissipated);

    // Negative check: a 0 V clamp still refuses an incompatible charged capacitor.
    let clamped = assemble_circuit(&CircuitGraph {
        node_count: 2,
        branches: vec![
            (1, 0, Branch::VoltageSource { port: 0 }),
            (1, 0, Branch::Capacitor { farads: 1e-6 }),
            (1, 0, Branch::Resistor { ohms: 10.0 }),
        ],
        transformers: vec![],
    })
    .unwrap();
    let mut bad = vec![0.0; clamped.system.state_dim()];
    bad[clamped.charge_index[0]] = 12e-6;
    assert!(clamped.consistent_initial_state(&bad, &[0.0]).is_err());
}
