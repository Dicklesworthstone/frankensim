//! G1/G3 physical modal transfer: independent field, momentum and energy checks.
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_modal::ModePair;
use fs_modal::time::ModalAcousticState;
use fs_modal::transfer::{
    ModalMassTransferControls, ModalTransferControls, ModalTransferError,
    rigid_body_basis, transfer_modal_state, transfer_modal_state_with_mass_change,
};
use fs_sparse::{Coo, Csr};

fn with_cx<R>(gate: &CancelGate, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        f(&Cx::new(gate, arena,
            StreamKey { seed: 34, kernel_id: 34, tile: 0, iteration: 0 },
            Budget::INFINITE, ExecMode::Deterministic))
    })
}
fn diagonal(values: &[f64]) -> Csr {
    let mut matrix = Coo::new(values.len(), values.len());
    for (i, &value) in values.iter().enumerate() { matrix.push(i, i, value); }
    matrix.assemble()
}
fn mode(lambda: f64, phi: &[f64]) -> ModePair {
    ModePair { lambda, phi: phi.to_vec(), residual: 0.0, interval: (lambda, lambda) }
}
fn state(q: f64, v: f64) -> ModalAcousticState {
    ModalAcousticState { displacement_m_sqrt_kg: q, velocity_m_sqrt_kg_per_s: v }
}
fn controls() -> ModalTransferControls {
    ModalTransferControls {
        maximum_dofs: 16,
        maximum_modes: 16,
        maximum_factor_bytes: 1 << 20,
        maximum_mass_orthogonality_error: 1e-11,
        maximum_relative_eigen_residual: 1e-11,
        maximum_displacement_residual_m_sqrt_kg: 1e-12,
        maximum_kinetic_residual_j: 1e-20,
        maximum_elastic_residual_j: 1e-20,
        maximum_abs_parameter_work_j: 1000.0,
        energy_tolerance_j: 1e-10,
    }
}
fn close(a: f64, b: f64) {
    assert!((a-b).abs() < 1e-11 * a.abs().max(b.abs()).max(1.0), "{a} != {b}");
}

#[test]
fn sign_and_order_changes_preserve_physical_fields_and_canonical_momentum() {
    let mass = diagonal(&[4.0, 9.0]);
    let stiffness = diagonal(&[16.0, 81.0]);
    let old = [mode(4.0, &[0.5, 0.0]), mode(9.0, &[0.0, 1.0/3.0])];
    let new = [mode(9.0, &[0.0, -1.0/3.0]), mode(4.0, &[0.5, 0.0])];
    let states = [state(2.0, 4.0), state(-3.0, 5.0)];
    with_cx(&CancelGate::new(), |cx| {
        let transfer = transfer_modal_state(&mass, &stiffness, &old, &new,
            &states, &[0.0, 0.0], controls(), cx).unwrap();
        // The physical state is u=[1,-1], v=[2,5/3], p=Mv=[8,15].
        // Reordering the amplitudes by sorted frequency alone is incorrect.
        close(transfer.states[0].displacement_m_sqrt_kg, 3.0);
        close(transfer.states[0].velocity_m_sqrt_kg_per_s, -5.0);
        close(transfer.states[1].displacement_m_sqrt_kg, 2.0);
        close(transfer.states[1].velocity_m_sqrt_kg_per_s, 4.0);
        close(0.5 * transfer.states[1].displacement_m_sqrt_kg, 1.0);
        close(-transfer.states[0].displacement_m_sqrt_kg / 3.0, -1.0);
        close(4.0 * 0.5 * transfer.states[1].velocity_m_sqrt_kg_per_s, 8.0);
        close(-3.0 * transfer.states[0].velocity_m_sqrt_kg_per_s, 15.0);
        close(transfer.previous_modal_energy_j, 69.0);
        close(transfer.target_full_energy_j, 69.0);
        close(transfer.retained_modal_energy_j, 69.0);
        close(transfer.parameter_work_j, 0.0);
        assert!(transfer.displacement_residual_m_sqrt_kg < 1e-12);
        assert!(transfer.kinetic_residual_j < 1e-20);
        assert!(transfer.elastic_residual_j < 1e-20);
        let replay = transfer_modal_state(&mass, &stiffness, &old, &new,
            &states, &[0.0, 0.0], controls(), cx).unwrap();
        assert_eq!(transfer.states, replay.states);
        assert_eq!(transfer.target_full_energy_j.to_bits(), replay.target_full_energy_j.to_bits());
        assert_eq!(states, [state(2.0, 4.0), state(-3.0, 5.0)]);
    });
}

#[test]
fn degenerate_subspace_rotation_transfers_motion_without_mode_matching() {
    let mass = diagonal(&[1.0, 1.0, 1.0]);
    let stiffness = diagonal(&[25.0, 25.0, 81.0]);
    let old = [mode(25.0, &[1.0, 0.0, 0.0]), mode(25.0, &[0.0, 1.0, 0.0]),
        mode(81.0, &[0.0, 0.0, 1.0])];
    let new = [mode(81.0, &[0.0, 0.0, 1.0]), mode(25.0, &[0.6, 0.8, 0.0]),
        mode(25.0, &[-0.8, 0.6, 0.0])];
    let states = [state(2.0, 0.3), state(-1.0, -0.4), state(0.5, 0.8)];
    with_cx(&CancelGate::new(), |cx| {
        let transfer = transfer_modal_state(&mass, &stiffness, &old, &new,
            &states, &[0.0; 3], controls(), cx).unwrap();
        for (actual, expected) in transfer.states.iter()
            .zip([state(0.5, 0.8), state(0.4, -0.14), state(-2.2, -0.48)]) {
            close(actual.displacement_m_sqrt_kg, expected.displacement_m_sqrt_kg);
            close(actual.velocity_m_sqrt_kg_per_s, expected.velocity_m_sqrt_kg_per_s);
        }
        // Independent physical-coordinate storage:
        // (0.3²+0.4²+0.8² + 25*(2²+1²) + 81*0.5²)/2.
        close(transfer.previous_modal_energy_j, 73.07);
        close(transfer.retained_modal_energy_j, 73.07);
        close(transfer.parameter_work_j, 0.0);
        assert!(transfer.displacement_residual_m_sqrt_kg < 1e-12);
        assert!(transfer.projection_energy_residual_j.abs() < 1e-10);
    });
}

#[test]
fn shifted_equilibrium_and_changed_stiffness_report_independent_parameter_work() {
    let mass = diagonal(&[4.0, 9.0]);
    let stiffness = diagonal(&[100.0, 144.0]);
    let old = [mode(4.0, &[0.5, 0.0]), mode(9.0, &[0.0, 1.0/3.0])];
    let new = [mode(25.0, &[0.5, 0.0]), mode(16.0, &[0.0, 1.0/3.0])];
    let states = [state(2.0, 4.0), state(-3.0, 5.0)];
    with_cx(&CancelGate::new(), |cx| {
        let transfer = transfer_modal_state(&mass, &stiffness, &old, &new,
            &states, &[0.25, 0.5], controls(), cx).unwrap();
        // u_new-relative=[1.25,-0.5], while physical velocity is unchanged.
        close(transfer.states[0].displacement_m_sqrt_kg, 2.5);
        close(transfer.states[1].displacement_m_sqrt_kg, -1.5);
        close(transfer.states[0].velocity_m_sqrt_kg_per_s, 4.0);
        close(transfer.states[1].velocity_m_sqrt_kg_per_s, 5.0);
        // Kinetic=20.5; target elastic=(100*1.25²+144*0.5²)/2=96.125.
        close(transfer.previous_modal_energy_j, 69.0);
        close(transfer.target_full_energy_j, 116.625);
        close(transfer.retained_modal_energy_j, 116.625);
        close(transfer.parameter_work_j, 47.625);
        let mut tight = controls();
        tight.maximum_abs_parameter_work_j = 47.0;
        assert!(matches!(transfer_modal_state(&mass, &stiffness, &old, &new,
            &states, &[0.25, 0.5], tight, cx), Err(ModalTransferError::Limit {
                quantity: "absolute parameter work", ..
            })));
        assert_eq!(states, [state(2.0, 4.0), state(-3.0, 5.0)]);
    });
}

#[test]
fn truncation_requires_explicit_displacement_and_energy_allowances() {
    let mass = diagonal(&[1.0, 1.0]);
    let stiffness = diagonal(&[4.0, 9.0]);
    let old = [mode(4.0, &[1.0, 0.0]), mode(9.0, &[0.0, 1.0])];
    let states = [state(0.5, 3.0), state(2.0, -4.0)];
    with_cx(&CancelGate::new(), |cx| {
        assert!(matches!(transfer_modal_state(&mass, &stiffness, &old, &old[..1],
            &states, &[0.0; 2], controls(), cx), Err(ModalTransferError::Limit { .. })));
        let mut allowed = controls();
        allowed.maximum_displacement_residual_m_sqrt_kg = 2.0;
        allowed.maximum_kinetic_residual_j = 8.0;
        allowed.maximum_elastic_residual_j = 18.0;
        let transfer = transfer_modal_state(&mass, &stiffness, &old, &old[..1],
            &states, &[0.0; 2], allowed, cx).unwrap();
        assert_eq!(transfer.states, vec![state(0.5, 3.0)]);
        close(transfer.previous_modal_energy_j, 31.0);
        close(transfer.target_full_energy_j, 31.0);
        close(transfer.retained_modal_energy_j, 5.0);
        close(transfer.parameter_work_j, 0.0);
        close(transfer.displacement_residual_m_sqrt_kg, 2.0);
        close(transfer.kinetic_residual_j, 8.0);
        close(transfer.elastic_residual_j, 18.0);
        close(transfer.projection_energy_residual_j, 0.0);
        assert_eq!(states, [state(0.5, 3.0), state(2.0, -4.0)]);
    });
}

#[test]
fn malformed_basis_state_operator_budgets_and_cancellation_refuse() {
    let mass = diagonal(&[1.0, 1.0]);
    let stiffness = diagonal(&[4.0, 9.0]);
    let modes = [mode(4.0, &[1.0, 0.0]), mode(9.0, &[0.0, 1.0])];
    let states = [state(0.5, 3.0), state(2.0, -4.0)];
    with_cx(&CancelGate::new(), |cx| {
        let wrong = [mode(5.0, &[1.0, 0.0]), mode(9.0, &[0.0, 1.0])];
        assert!(matches!(transfer_modal_state(&mass, &stiffness, &modes, &wrong,
            &states, &[0.0; 2], controls(), cx), Err(ModalTransferError::Limit {
                quantity: "target eigen residual", ..
            })));
        let bad_basis = [mode(4.0, &[2.0, 0.0]), mode(9.0, &[0.0, 1.0])];
        assert!(transfer_modal_state(&mass, &stiffness, &bad_basis, &modes,
            &states, &[0.0; 2], controls(), cx).is_err());
        assert!(transfer_modal_state(&mass, &stiffness, &modes, &modes,
            &[state(f64::NAN, 0.0), states[1]], &[0.0; 2], controls(), cx).is_err());
        assert!(transfer_modal_state(&mass, &stiffness, &modes, &modes,
            &states, &[f64::INFINITY, 0.0], controls(), cx).is_err());
        assert!(transfer_modal_state(&diagonal(&[-1.0, 1.0]), &stiffness, &modes, &modes,
            &states, &[0.0; 2], controls(), cx).is_err());
        let mut asymmetric = Coo::new(2, 2);
        asymmetric.push(0, 0, 4.0);
        asymmetric.push(1, 1, 9.0);
        asymmetric.push(0, 1, 0.1);
        assert!(transfer_modal_state(&mass, &asymmetric.assemble(), &modes, &modes,
            &states, &[0.0; 2], controls(), cx).is_err());
        let mut limited = controls();
        limited.maximum_dofs = 1;
        assert!(matches!(transfer_modal_state(&mass, &stiffness, &modes, &modes,
            &states, &[0.0; 2], limited, cx), Err(ModalTransferError::Budget { .. })));
        assert!(transfer_modal_state(&mass, &stiffness, &modes, &modes,
            &states[..1], &[0.0; 2], controls(), cx).is_err());
    });
    let cancelled = CancelGate::new();
    cancelled.request();
    with_cx(&cancelled, |cx| {
        assert!(matches!(transfer_modal_state(&mass, &stiffness, &modes, &modes,
            &states, &[0.0; 2], controls(), cx), Err(ModalTransferError::Cancelled)));
    });
    assert_eq!(states, [state(0.5, 3.0), state(2.0, -4.0)]);
}

fn mass_controls() -> ModalMassTransferControls {
    ModalMassTransferControls {
        transfer: controls(),
        maximum_relative_momentum_residual: 1e-12,
    }
}

#[test]
fn changed_scalar_inertia_preserves_displacement_and_momentum_with_signed_work() {
    let previous_mass = diagonal(&[4.0]);
    let stiffness = diagonal(&[16.0]);
    let old = [mode(4.0, &[0.5])];
    let states = [state(2.0, 6.0)];
    // Independently: u=1 m, p=12 kg m/s, E_old=26 J. The same
    // stiffness under a new inertia has E_new=p²/(2m)+ku²/2.
    with_cx(&CancelGate::new(), |cx| {
        for target_m in [1.0_f64, 4.0, 9.0] {
            let target_mass = diagonal(&[target_m]);
            let new = [mode(16.0 / target_m, &[1.0 / target_m.sqrt()])];
            let result = transfer_modal_state_with_mass_change(
                &previous_mass,
                &target_mass,
                &stiffness,
                &old,
                &new,
                &states,
                &[0.0],
                mass_controls(),
                cx,
            )
            .unwrap();
            let transfer = result.transfer;
            close(
                transfer.states[0].displacement_m_sqrt_kg / target_m.sqrt(),
                1.0,
            );
            close(
                transfer.states[0].velocity_m_sqrt_kg_per_s * target_m.sqrt(),
                12.0,
            );
            close(transfer.previous_modal_energy_j, 26.0);
            close(transfer.target_full_energy_j, 72.0 / target_m + 8.0);
            close(transfer.retained_modal_energy_j, 72.0 / target_m + 8.0);
            close(transfer.parameter_work_j, 72.0 / target_m - 18.0);
            assert!(result.relative_momentum_residual <= 1e-12);
            assert!(transfer.kinetic_residual_j < 1e-20);
        }
        let mut limited = mass_controls();
        limited.transfer.maximum_abs_parameter_work_j = 9.0;
        assert!(matches!(
            transfer_modal_state_with_mass_change(
                &previous_mass,
                &diagonal(&[9.0]),
                &stiffness,
                &old,
                &[mode(16.0 / 9.0, &[1.0 / 3.0])],
                &states,
                &[0.0],
                limited,
                cx
            ),
            Err(ModalTransferError::Limit {
                quantity: "absolute parameter work",
                ..
            })
        ));
    });
    assert_eq!(states, [state(2.0, 6.0)]);
}

#[test]
fn dense_changed_mass_and_rotated_degenerate_modes_preserve_physical_state() {
    let previous_mass = diagonal(&[1.0, 1.0]);
    let old = [mode(9.0, &[1.0, 0.0]), mode(16.0, &[0.0, 1.0])];
    let states = [state(0.4, 2.0), state(-0.3, -1.0)];
    let mut mass = Coo::new(2, 2);
    let mut stiffness = Coo::new(2, 2);
    for (i, j, value) in [(0, 0, 2.0), (0, 1, 1.0), (1, 0, 1.0), (1, 1, 2.0)] {
        mass.push(i, j, value);
        stiffness.push(i, j, 25.0 * value);
    }
    let a = 1.0 / 6.0_f64.sqrt();
    let b = 1.0 / 2.0_f64.sqrt();
    // Rotate the entire mass-orthonormal repeated-eigenvalue subspace;
    // neither mode indices nor coordinate-wise mass scaling can do this.
    let new = [
        mode(25.0, &[0.6 * a + 0.8 * b, 0.6 * a - 0.8 * b]),
        mode(25.0, &[-0.8 * a + 0.6 * b, -0.8 * a - 0.6 * b]),
    ];
    with_cx(&CancelGate::new(), |cx| {
        let mass = mass.assemble();
        let stiffness = stiffness.assemble();
        let result = transfer_modal_state_with_mass_change(
            &previous_mass,
            &mass,
            &stiffness,
            &old,
            &new,
            &states,
            &[0.0; 2],
            mass_controls(),
            cx,
        )
        .unwrap();
        let transfer = &result.transfer;
        let mut u = [0.0; 2];
        let mut v = [0.0; 2];
        for (mode, state) in new.iter().zip(&transfer.states) {
            for i in 0..2 {
                u[i] += mode.phi[i] * state.displacement_m_sqrt_kg;
                v[i] += mode.phi[i] * state.velocity_m_sqrt_kg_per_s;
            }
        }
        close(u[0], 0.4);
        close(u[1], -0.3);
        close(v[0], 5.0 / 3.0);
        close(v[1], -4.0 / 3.0);
        close(2.0 * v[0] + v[1], 2.0);
        close(v[0] + 2.0 * v[1], -1.0);
        close(transfer.previous_modal_energy_j, 3.94);
        close(transfer.target_full_energy_j, 67.0 / 12.0);
        close(transfer.retained_modal_energy_j, 67.0 / 12.0);
        close(transfer.parameter_work_j, 67.0 / 12.0 - 3.94);
        assert!(result.relative_momentum_residual < 1e-12);
        let replay = transfer_modal_state_with_mass_change(
            &previous_mass,
            &mass,
            &stiffness,
            &old,
            &new,
            &states,
            &[0.0; 2],
            mass_controls(),
            cx,
        )
        .unwrap();
        assert_eq!(transfer.states, replay.transfer.states);
        assert_eq!(
            result.relative_momentum_residual.to_bits(),
            replay.relative_momentum_residual.to_bits()
        );
    });
}

#[test]
fn changed_mass_truncation_accounts_for_target_velocity_energy() {
    let previous_mass = diagonal(&[4.0, 9.0]);
    let mass = diagonal(&[1.0, 4.0]);
    let stiffness = diagonal(&[4.0, 36.0]);
    let old = [mode(4.0, &[0.5, 0.0]), mode(9.0, &[0.0, 1.0 / 3.0])];
    let new = [mode(4.0, &[1.0, 0.0])];
    let states = [state(2.0, 4.0), state(3.0, 6.0)];
    with_cx(&CancelGate::new(), |cx| {
        assert!(matches!(
            transfer_modal_state_with_mass_change(
                &previous_mass,
                &mass,
                &stiffness,
                &old,
                &new,
                &states,
                &[0.0; 2],
                mass_controls(),
                cx
            ),
            Err(ModalTransferError::Limit { .. })
        ));
        let mut permitted = mass_controls();
        permitted.transfer.maximum_displacement_residual_m_sqrt_kg = 2.0;
        permitted.transfer.maximum_kinetic_residual_j = 40.5;
        permitted.transfer.maximum_elastic_residual_j = 18.0;
        let transfer = transfer_modal_state_with_mass_change(
            &previous_mass,
            &mass,
            &stiffness,
            &old,
            &new,
            &states,
            &[0.0; 2],
            permitted,
            cx,
        )
        .unwrap()
        .transfer;
        assert_eq!(transfer.states, vec![state(1.0, 8.0)]);
        close(transfer.previous_modal_energy_j, 74.5);
        close(transfer.target_full_energy_j, 92.5);
        close(transfer.retained_modal_energy_j, 34.0);
        close(transfer.parameter_work_j, 18.0);
        close(transfer.displacement_residual_m_sqrt_kg, 2.0);
        close(transfer.kinetic_residual_j, 40.5);
        close(transfer.elastic_residual_j, 18.0);
        close(transfer.projection_energy_residual_j, 0.0);
    });
}

#[test]
fn changed_mass_refuses_bad_mass_space_source_normalization_and_solve_budget() {
    let mass = diagonal(&[4.0]);
    let stiffness = diagonal(&[16.0]);
    let old = [mode(4.0, &[0.5])];
    let new = [mode(16.0 / 9.0, &[1.0 / 3.0])];
    let states = [state(2.0, 6.0)];
    with_cx(&CancelGate::new(), |cx| {
        for target in [diagonal(&[-9.0]), diagonal(&[0.0]), diagonal(&[9.0, 9.0])] {
            assert!(
                transfer_modal_state_with_mass_change(
                    &mass,
                    &target,
                    &stiffness,
                    &old,
                    &new,
                    &states,
                    &[0.0],
                    mass_controls(),
                    cx
                )
                .is_err()
            );
        }
        // Source normalization belongs to the OLD mass, never the target mass.
        assert!(matches!(
            transfer_modal_state_with_mass_change(
                &mass,
                &diagonal(&[9.0]),
                &stiffness,
                &[mode(4.0, &[1.0 / 3.0])],
                &new,
                &states,
                &[0.0],
                mass_controls(),
                cx
            ),
            Err(ModalTransferError::Limit {
                quantity: "mass orthogonality",
                ..
            })
        ));
        for tolerance in [-1.0, 1.0, f64::NAN, f64::INFINITY] {
            let mut invalid = mass_controls();
            invalid.maximum_relative_momentum_residual = tolerance;
            assert!(matches!(
                transfer_modal_state_with_mass_change(
                    &mass,
                    &diagonal(&[9.0]),
                    &stiffness,
                    &old,
                    &new,
                    &states,
                    &[0.0],
                    invalid,
                    cx
                ),
                Err(ModalTransferError::Invalid(_))
            ));
        }
    });
    let cancelled = CancelGate::new();
    cancelled.request();
    with_cx(&cancelled, |cx| {
        assert!(matches!(
            transfer_modal_state_with_mass_change(
                &mass,
                &diagonal(&[9.0]),
                &stiffness,
                &old,
                &new,
                &states,
                &[0.0],
                mass_controls(),
                cx
            ),
            Err(ModalTransferError::Cancelled)
        ));
    });
    assert_eq!(states, [state(2.0, 6.0)]);
}

/// G1. A free inspection frame with six point masses. A side impulse at
/// the +x station carries both momentum and a moment about the mass centre.
#[test]
fn rigid_frame_impulse_recovers_translation_and_spin_in_a_shifted_frame() {
    let sites = [[2.,0.,0.],[-2.,0.,0.],[0.,1.,0.],[0.,-1.,0.],[0.,0.,1.],[0.,0.,-1.]];
    let kg = [1., 1., 2., 2., 3., 3.];
    let mass = diagonal(&kg.iter().flat_map(|&m| [m; 3]).collect::<Vec<_>>());
    with_cx(&CancelGate::new_clock_free(), |cx| {
        for origin in [[0.,0.,0.], [10.,-3.,5.]] {
            let nodes = sites.map(|p| std::array::from_fn(|j| p[j] + origin[j]));
            let basis = rigid_body_basis(&nodes, &mass, 18, cx).unwrap();
            assert_eq!(basis.len(), 6);
            // Jy = 3 N s, Lz = 6 N m s. M = 12 kg, Izz = 12 kg m².
            let mut velocity = [0.0; 18];
            let mut energy = 0.;
            for shape in &basis {
                let rate = 3. * shape[1];
                energy += 0.5 * rate * rate;
                for (v, phi) in velocity.iter_mut().zip(shape) {
                    *v += rate * phi;
                }
            }
            for ([x, y, _], v) in sites.iter().zip(velocity.chunks_exact(3)) {
                close(v[0], -0.5 * y);
                close(v[1], 0.25 + 0.5 * x);
                close(v[2], 0.);
            }
            close(energy, 0.5 * (3. * 0.25 + 6. * 0.5));
        }
    });
}

#[test]
fn rigid_basis_refuses_collapsed_axes_missing_dofs_and_cancellation() {
    let mass = diagonal(&[1.; 9]);
    let mut nodes = [[0.,0.,0.],[1.,1.,1.],[2.,2.,2.]];
    let gate = CancelGate::new_clock_free();
    with_cx(&gate, |cx| {
        assert!(rigid_body_basis(&nodes, &mass, 9, cx).is_err());
        nodes[2][2] = 3.;
        assert!(rigid_body_basis(&nodes, &diagonal(&[1.; 8]), 9, cx).is_err());
        assert!(matches!(rigid_body_basis(&nodes, &mass, 8, cx), Err(ModalTransferError::Budget{..})));
        assert_eq!(rigid_body_basis(&nodes, &mass, 9, cx).unwrap().len(), 6);
        gate.request();
        assert!(matches!(rigid_body_basis(&nodes, &mass, 9, cx), Err(ModalTransferError::Cancelled)));
    });
}

fn rigid_controls() -> fs_modal::transfer::ModalRigidTransferControls {
    fs_modal::transfer::ModalRigidTransferControls {
        transfer: ModalMassTransferControls {
            transfer: controls(), maximum_relative_momentum_residual: 1e-12,
        },
        maximum_border_entries: 1024,
        maximum_relative_rigid_residual: 1e-12,
    }
}
fn dense3(values: [f64;9]) -> Csr {
    let mut matrix=Coo::new(3,3);
    for i in 0..3 {for j in 0..3 {matrix.push(i,j,values[3*i+j]);}}
    matrix.assemble()
}
fn free_body() -> (Csr,Csr,Vec<ModePair>) {
    let mass=dense3([2.0,1.0,0.0,1.0,2.0,0.0,0.0,0.0,4.0]);
    let k=dense3([9.0,-9.0,0.0,-9.0,9.0,0.0,0.0,0.0,0.0]);
    let a=1.0/6.0_f64.sqrt(); let b=1.0/2.0_f64.sqrt();
    let modes=vec![mode(0.0,&[a,a,0.0]),mode(0.0,&[0.0,0.0,0.5]),
        mode(18.0,&[b,-b,0.0])];
    (mass,k,modes)
}
fn reconstruct(modes:&[ModePair],states:&[ModalAcousticState]) -> ([f64;3],[f64;3]) {
    let u=std::array::from_fn(|i| modes.iter().zip(states)
        .map(|(m,s)|m.phi[i]*s.displacement_m_sqrt_kg).sum());
    let v=std::array::from_fn(|i| modes.iter().zip(states)
        .map(|(m,s)|m.phi[i]*s.velocity_m_sqrt_kg_per_s).sum());
    (u,v)
}

#[test]
fn rigid_translation_rotation_and_free_flight_keep_physical_motion_without_springs() {
    use fs_modal::transfer::transfer_modal_state_with_rigid_modes;
    let (mass,k,old)=free_body();
    let new=vec![mode(18.0,&old[2].phi.iter().map(|v|-v).collect::<Vec<_>>()),
        mode(0.0,&(0..3).map(|i|0.6*old[0].phi[i]+0.8*old[1].phi[i]).collect::<Vec<_>>()),
        mode(0.0,&(0..3).map(|i|-0.8*old[0].phi[i]+0.6*old[1].phi[i]).collect::<Vec<_>>())];
    let states=[state(2.0,0.3),state(-1.0,0.4),state(0.5,-0.2)];
    with_cx(&CancelGate::new(),|cx| {
        // The original strictly positive-frequency API retains its admission.
        assert!(transfer_modal_state(&mass,&k,&old,&new,&states,&[0.0;3],controls(),cx).is_err());
        let result=transfer_modal_state_with_rigid_modes(&mass,&mass,&k,&old,&new,
            &states,&[0.0;3],rigid_controls(),cx).unwrap();
        let transfer=&result.transfer;
        let (u0,v0)=reconstruct(&old,&states);let (u1,v1)=reconstruct(&new,&transfer.states);
        for i in 0..3 {close(u0[i],u1[i]);close(v0[i],v1[i]);}
        for (actual,expected) in transfer.states.iter().zip([
            state(-0.5,0.2),state(0.4,0.5),state(-2.2,0.0)]) {
            close(actual.displacement_m_sqrt_kg,expected.displacement_m_sqrt_kg);
            close(actual.velocity_m_sqrt_kg_per_s,expected.velocity_m_sqrt_kg_per_s);
        }
        close(transfer.previous_modal_energy_j,2.395);
        close(transfer.retained_modal_energy_j,2.395);
        close(transfer.parameter_work_j,0.0);
        assert!(result.relative_momentum_residual<1e-12);
        // Removing the real elastic spring leaves three exact free coordinates.
        let fully_free=old.iter().map(|m| mode(0.0,&m.phi)).collect::<Vec<_>>();
        let release=transfer_modal_state_with_rigid_modes(&mass,&mass,&dense3([0.0;9]),
            &old,&fully_free,&states,&[0.0;3],rigid_controls(),cx).unwrap();
        close(release.transfer.target_full_energy_j,0.145);
        close(release.transfer.parameter_work_j,-2.25);
        for (actual,expected) in release.transfer.states.iter().zip(states) {
            close(actual.displacement_m_sqrt_kg,expected.displacement_m_sqrt_kg);
            close(actual.velocity_m_sqrt_kg_per_s,expected.velocity_m_sqrt_kg_per_s);
        }
    });
}

#[test]
fn changing_consistent_inertia_preserves_rigid_and_elastic_momentum_and_reversible_work() {
    use fs_modal::transfer::transfer_modal_state_with_rigid_modes;
    let (mass,k,old)=free_body();
    let target=dense3([5.0,1.0,0.0,1.0,5.0,0.0,0.0,0.0,9.0]);
    let a=1.0/12.0_f64.sqrt(); let b=1.0/8.0_f64.sqrt();
    let new=[mode(0.0,&[a,a,0.0]),mode(0.0,&[0.0,0.0,1.0/3.0]),mode(4.5,&[b,-b,0.0])];
    let states=[state(2.0,0.3),state(-1.0,0.4),state(0.5,-0.2)];
    with_cx(&CancelGate::new(),|cx| {
        let result=transfer_modal_state_with_rigid_modes(&mass,&target,&k,&old,&new,
            &states,&[0.0;3],rigid_controls(),cx).unwrap();
        let (u0,v0)=reconstruct(&old,&states);let (u1,v1)=reconstruct(&new,&result.transfer.states);
        let (mut p0,mut p1)=([0.0;3],[0.0;3]);mass.spmv(&v0,&mut p0);target.spmv(&v1,&mut p1);
        for i in 0..3 {close(u0[i],u1[i]);close(p0[i],p1[i]);}
        for ((actual,previous),ratio) in result.transfer.states.iter().zip(states).zip([2.0_f64.sqrt(),1.5,2.0]) {
            close(actual.displacement_m_sqrt_kg,ratio*previous.displacement_m_sqrt_kg);
            close(actual.velocity_m_sqrt_kg_per_s,previous.velocity_m_sqrt_kg_per_s/ratio);
        }
        let kinetic=0.5*(0.3_f64.powi(2)/2.0+0.4_f64.powi(2)/2.25+0.2_f64.powi(2)/4.0);
        close(result.transfer.target_full_energy_j,kinetic+2.25);
        close(result.transfer.parameter_work_j,kinetic-0.145);
        let back=transfer_modal_state_with_rigid_modes(&target,&mass,&k,&new,&old,
            &result.transfer.states,&[0.0;3],rigid_controls(),cx).unwrap();
        close(result.transfer.parameter_work_j+back.transfer.parameter_work_j,0.0);
        for (actual,expected) in back.transfer.states.iter().zip(states) {
            close(actual.displacement_m_sqrt_kg,expected.displacement_m_sqrt_kg);
            close(actual.velocity_m_sqrt_kg_per_s,expected.velocity_m_sqrt_kg_per_s);
        }
    });
}

#[test]
fn rigid_admission_detects_missing_nullspace_instability_and_bounded_truncation() {
    use fs_modal::transfer::transfer_modal_state_with_rigid_modes as transfer;
    let (mass,k,modes)=free_body();
    let states=[state(2.0,0.3),state(-1.0,0.4),state(0.5,-0.2)];
    with_cx(&CancelGate::new(),|cx| {
        let run=|target_k:&Csr,target_modes:&[ModePair],control|transfer(&mass,&mass,target_k,
            &modes,target_modes,&states,&[0.0;3],control,cx);
        assert!(run(&k,&modes[1..],rigid_controls()).is_err());
        let false_null=[modes[0].clone(),modes[1].clone(),mode(0.0,&modes[2].phi)];
        assert!(matches!(run(&k,&false_null,rigid_controls()),Err(ModalTransferError::Limit {
            quantity:"target rigid residual",..
        })));
        let unstable=dense3([-9.0,9.0,0.0,9.0,-9.0,0.0,0.0,0.0,0.0]);
        assert!(matches!(run(&unstable,&modes[..2],rigid_controls()),Err(ModalTransferError::Invalid(_))));
        let mut capacity=rigid_controls();capacity.maximum_border_entries=20;
        assert!(matches!(run(&k,&modes,capacity),Err(ModalTransferError::Budget {
            quantity:"rigid border entries",..
        })));
        let mut capacity=rigid_controls();capacity.transfer.transfer.maximum_factor_bytes=1;
        assert!(matches!(run(&k,&modes,capacity),Err(ModalTransferError::Factor(_))));
        assert!(run(&k,&modes[..2],rigid_controls()).is_err());
        let mut allowed=rigid_controls();
        allowed.transfer.transfer.maximum_displacement_residual_m_sqrt_kg=0.500001;
        allowed.transfer.transfer.maximum_kinetic_residual_j=0.020001;
        allowed.transfer.transfer.maximum_elastic_residual_j=2.250001;
        let reduced=run(&k,&modes[..2],allowed).unwrap();
        close(reduced.transfer.displacement_residual_m_sqrt_kg,0.5);
        close(reduced.transfer.kinetic_residual_j,0.02);
        close(reduced.transfer.elastic_residual_j,2.25);
        close(reduced.transfer.retained_modal_energy_j,0.125);
        close(reduced.transfer.parameter_work_j,0.0);
    });
    let gate=CancelGate::new();gate.request();
    with_cx(&gate,|cx|assert!(matches!(transfer(&mass,&mass,&k,&modes,&modes,&states,
        &[0.0;3],rigid_controls(),cx),Err(ModalTransferError::Cancelled))));
    assert_eq!(states,[state(2.0,0.3),state(-1.0,0.4),state(0.5,-0.2)]);
}

fn runtime_for_basis(
    modes: &[ModePair],
    rates: &[f64],
    sample_rate: u32,
) -> fs_modal::time::ModalAcousticTimeModel {
    use fs_modal::time::{ModalAcousticMode, ModalAcousticTimeBudget, ModalAcousticTimeModel};
    ModalAcousticTimeModel::try_new_with_damping_rates(
        sample_rate,
        modes.iter().map(|mode| ModalAcousticMode {
            angular_frequency_rad_s: mode.lambda.sqrt(),
            damping_ratio: 0.0,
            pressure_per_modal_velocity: fs_math::c64::C64::ZERO,
        }).collect(),
        rates,
        ModalAcousticTimeBudget {
            maximum_abs_displacement_m_sqrt_kg: 1.0e4,
            maximum_abs_velocity_m_sqrt_kg_per_s: 1.0e6,
            ..ModalAcousticTimeBudget::audible_reference()
        },
    ).unwrap()
}

#[test]
fn live_runtime_inertia_update_preserves_momentum_and_installs_new_damped_dynamics() {
    use fs_modal::time::ModalBasisChange;
    let old_mass = diagonal(&[4.0]);
    let new_mass = diagonal(&[9.0]);
    let new_stiffness = diagonal(&[81.0]);
    let old = [mode(4.0, &[0.5])];
    let new = [mode(9.0, &[1.0 / 3.0])];
    let mut live = runtime_for_basis(&old, &[0.1], 48_000);
    live.restore_states(&[state(2.0, 4.0)]).unwrap();
    let original = live.clone();
    let target = runtime_for_basis(&new, &[0.6], 48_000);
    let mut independent = target.clone();
    // x=1 and canonical p=8 survive. New v=8/9, hence q=3, qdot=8/3.
    independent.restore_states(&[state(3.0, 8.0 / 3.0)]).unwrap();
    with_cx(&CancelGate::new(), |cx| {
        let report = live.transfer_basis(target, ModalBasisChange {
            previous_mass: &old_mass,
            target_mass: &new_mass,
            target_stiffness: &new_stiffness,
            previous_modes: &old,
            target_modes: &new,
            equilibrium_offset_m: &[0.0],
        }, rigid_controls(), cx).unwrap();
        close(live.states()[0].displacement_m_sqrt_kg / 3.0, 1.0);
        close(3.0 * live.states()[0].velocity_m_sqrt_kg_per_s, 8.0);
        close(report.previous_runtime_energy_j, 16.0);
        close(report.retained_runtime_energy_j, 40.5 + 32.0 / 9.0);
        close(report.physical.transfer.parameter_work_j, 24.5 + 32.0 / 9.0);
        close(report.runtime_energy_residual_j, 0.0);
        assert_eq!(live.damping_rates_per_s(), &[0.6]);
        let got = live.step_duration(&[0.7], 0.13).unwrap();
        let expected = independent.step_duration(&[0.7], 0.13).unwrap();
        close(live.states()[0].displacement_m_sqrt_kg,
            independent.states()[0].displacement_m_sqrt_kg);
        close(live.states()[0].velocity_m_sqrt_kg_per_s,
            independent.states()[0].velocity_m_sqrt_kg_per_s);
        close(got.input_work_j, expected.input_work_j);
        close(got.viscous_dissipation_j, expected.viscous_dissipation_j);
        assert!(got.viscous_dissipation_j > 0.0);
    });
    assert_eq!(original.states(), &[state(2.0, 4.0)]);
    assert_eq!(original.damping_rates_per_s(), &[0.1]);
}

#[test]
fn live_runtime_crossing_and_degenerate_rotation_keep_the_original_physical_motion() {
    use fs_modal::time::ModalBasisChange;
    let mass = diagonal(&[1.0; 3]);
    let stiffness = diagonal(&[25.0, 25.0, 81.0]);
    let old = [mode(25.0, &[1.0, 0.0, 0.0]), mode(25.0, &[0.0, 1.0, 0.0]),
        mode(81.0, &[0.0, 0.0, 1.0])];
    let new = [mode(81.0, &[0.0, 0.0, -1.0]), mode(25.0, &[0.6, 0.8, 0.0]),
        mode(25.0, &[-0.8, 0.6, 0.0])];
    let states = [state(2.0, 0.3), state(-1.0, -0.4), state(0.5, 0.8)];
    let mut live = runtime_for_basis(&old, &[0.0; 3], 48_000);
    live.restore_states(&states).unwrap();
    let mut original = live.clone();
    with_cx(&CancelGate::new(), |cx| {
        let report = live.transfer_basis(runtime_for_basis(&new, &[0.0; 3], 48_000),
            ModalBasisChange {
                previous_mass: &mass, target_mass: &mass, target_stiffness: &stiffness,
                previous_modes: &old, target_modes: &new, equilibrium_offset_m: &[0.0; 3],
            }, rigid_controls(), cx).unwrap();
        close(report.physical.transfer.parameter_work_j, 0.0);
        let before = reconstruct(&old, &states);
        let after = reconstruct(&new, live.states());
        for i in 0..3 { close(before.0[i], after.0[i]); close(before.1[i], after.1[i]); }
        // Evolution commutes with a basis rotation of the degenerate eigenspace.
        original.step_duration(&[0.0; 3], 0.19).unwrap();
        live.step_duration(&[0.0; 3], 0.19).unwrap();
        let before = reconstruct(&old, original.states());
        let after = reconstruct(&new, live.states());
        for i in 0..3 { close(before.0[i], after.0[i]); close(before.1[i], after.1[i]); }
    });
}

#[test]
fn live_runtime_truncation_and_free_release_keep_loss_and_parameter_work_separate() {
    use fs_modal::time::ModalBasisChange;
    let mass = diagonal(&[1.0; 2]);
    let stiffness = diagonal(&[4.0, 9.0]);
    let old = [mode(4.0, &[1.0, 0.0]), mode(9.0, &[0.0, 1.0])];
    let mut live = runtime_for_basis(&old, &[0.0; 2], 48_000);
    live.restore_states(&[state(2.0, 0.3), state(0.5, 0.4)]).unwrap();
    let mut allowed = rigid_controls();
    allowed.transfer.transfer.maximum_displacement_residual_m_sqrt_kg = 0.500001;
    allowed.transfer.transfer.maximum_kinetic_residual_j = 0.080001;
    allowed.transfer.transfer.maximum_elastic_residual_j = 1.125001;
    with_cx(&CancelGate::new(), |cx| {
        let report = live.transfer_basis(runtime_for_basis(&old[..1], &[0.0], 48_000),
            ModalBasisChange {
                previous_mass: &mass, target_mass: &mass, target_stiffness: &stiffness,
                previous_modes: &old, target_modes: &old[..1], equilibrium_offset_m: &[0.0; 2],
            }, allowed, cx).unwrap();
        close(report.physical.transfer.parameter_work_j, 0.0);
        close(report.physical.transfer.kinetic_residual_j, 0.08);
        close(report.physical.transfer.elastic_residual_j, 1.125);
        close(report.previous_runtime_energy_j - report.retained_runtime_energy_j, 1.205);
        close(report.runtime_energy_residual_j, 0.0);
        let frame = live.step_duration(&[0.0], 0.1).unwrap();
        assert_eq!(frame.viscous_dissipation_j, 0.0);

        // Releasing physical stiffness does not erase motion or create a tiny spring.
        let mass = diagonal(&[1.0]);
        let zero_stiffness = diagonal(&[0.0]);
        let bound = [mode(4.0, &[1.0])];
        let free = [mode(0.0, &[1.0])];
        let mut released = runtime_for_basis(&bound, &[0.0], 48_000);
        released.restore_states(&[state(2.0, 3.0)]).unwrap();
        let report = released.transfer_basis(runtime_for_basis(&free, &[0.0], 48_000),
            ModalBasisChange {
                previous_mass: &mass, target_mass: &mass, target_stiffness: &zero_stiffness,
                previous_modes: &bound, target_modes: &free, equilibrium_offset_m: &[0.0],
            }, rigid_controls(), cx).unwrap();
        close(report.physical.transfer.parameter_work_j, -8.0);
        assert_eq!(released.states(), &[state(2.0, 3.0)]);
        let frame = released.step_duration(&[0.0], 0.25).unwrap();
        close(released.states()[0].displacement_m_sqrt_kg, 2.75);
        close(released.states()[0].velocity_m_sqrt_kg_per_s, 3.0);
        close(frame.total_modal_energy_j, 4.5);
        assert_eq!(frame.viscous_dissipation_j, 0.0);
    });
}

#[test]
fn stiffness_switching_drives_parametric_resonance_with_all_growth_paid_as_parameter_work() {
    use fs_modal::time::ModalBasisChange;
    let mass = diagonal(&[1.0]);
    let soft_k = diagonal(&[1.0]);
    let hard_k = diagonal(&[4.0]);
    let soft = [mode(1.0, &[1.0])];
    let hard = [mode(4.0, &[1.0])];
    let mut live = runtime_for_basis(&soft, &[0.0], 48_000);
    live.restore_states(&[state(1.0, 0.0)]).unwrap();
    with_cx(&CancelGate::new(), |cx| {
        let mut work = 0.0;
        for cycle in 1..=4 {
            // Raise stiffness at maximum displacement, lower it at zero displacement.
            // Two exact quarter-period flights multiply displacement by -omega_h/omega_l.
            for (previous, next, k, duration) in [
                (&soft[..], &hard[..], &hard_k, core::f64::consts::PI / 4.0),
                (&hard[..], &soft[..], &soft_k, core::f64::consts::PI / 2.0),
            ] {
                let report = live.transfer_basis(runtime_for_basis(next, &[0.0], 48_000),
                    ModalBasisChange {
                        previous_mass: &mass, target_mass: &mass, target_stiffness: k,
                        previous_modes: previous, target_modes: next, equilibrium_offset_m: &[0.0],
                    }, rigid_controls(), cx).unwrap();
                work += report.physical.transfer.parameter_work_j;
                let frame = live.step_duration(&[0.0], duration).unwrap();
                assert_eq!(frame.input_work_j, 0.0);
                assert_eq!(frame.viscous_dissipation_j, 0.0);
                close(frame.total_modal_energy_j, 0.5 + work);
            }
            close(live.states()[0].displacement_m_sqrt_kg, (-2.0_f64).powi(cycle));
            close(live.states()[0].velocity_m_sqrt_kg_per_s, 0.0);
            close(work, 0.5 * (4.0_f64.powi(cycle) - 1.0));
        }
    });
}

#[test]
fn refused_live_basis_updates_preserve_the_complete_original_runtime() {
    use fs_modal::time::{ModalAcousticTimeBudget, ModalAcousticTimeModel,
        ModalBasisChange, ModalRuntimeTransferError};
    let mass = diagonal(&[1.0]);
    let stiffness = diagonal(&[9.0]);
    let old = [mode(4.0, &[1.0])];
    let new = [mode(9.0, &[1.0])];
    let binding = ModalBasisChange {
        previous_mass: &mass, target_mass: &mass, target_stiffness: &stiffness,
        previous_modes: &old, target_modes: &new, equilibrium_offset_m: &[0.0],
    };
    let mut live = runtime_for_basis(&old, &[0.2], 48_000);
    live.restore_states(&[state(2.0, 0.5)]).unwrap();
    let mut original = live.clone();
    with_cx(&CancelGate::new(), |cx| {
        assert!(matches!(live.transfer_basis(runtime_for_basis(&new, &[0.7], 48_001),
            binding, rigid_controls(), cx), Err(ModalRuntimeTransferError::Invalid(_))));
        assert!(matches!(live.transfer_basis(runtime_for_basis(&new, &[0.7], 48_000),
            ModalBasisChange { previous_modes: &new, ..binding }, rigid_controls(), cx),
            Err(ModalRuntimeTransferError::Invalid(_))));
        assert!(matches!(live.transfer_basis(runtime_for_basis(&old, &[0.7], 48_000),
            binding, rigid_controls(), cx), Err(ModalRuntimeTransferError::Invalid(_))));
        let mut nonzero = runtime_for_basis(&new, &[0.7], 48_000);
        nonzero.restore_states(&[state(0.1, 0.0)]).unwrap();
        assert!(matches!(live.transfer_basis(nonzero, binding, rigid_controls(), cx),
            Err(ModalRuntimeTransferError::Invalid(_))));
        let mut too_little_work = rigid_controls();
        too_little_work.transfer.transfer.maximum_abs_parameter_work_j = 1.0;
        assert!(matches!(live.transfer_basis(runtime_for_basis(&new, &[0.7], 48_000),
            binding, too_little_work, cx), Err(ModalRuntimeTransferError::Transfer(_))));
        let target = runtime_for_basis(&new, &[0.7], 48_000);
        let too_small = ModalAcousticTimeModel::try_new_with_damping_rates(48_000,
            target.modes().to_vec(), &[0.7], ModalAcousticTimeBudget::audible_reference()).unwrap();
        assert!(matches!(live.transfer_basis(too_small, binding, rigid_controls(), cx),
            Err(ModalRuntimeTransferError::Runtime(_))));
    });
    let gate = CancelGate::new(); gate.request();
    with_cx(&gate, |cx| {
        assert!(matches!(live.transfer_basis(runtime_for_basis(&new, &[0.7], 48_000),
            binding, rigid_controls(), cx),
            Err(ModalRuntimeTransferError::Transfer(ModalTransferError::Cancelled))));
    });
    assert_eq!(live.states(), original.states());
    assert_eq!(live.modes(), original.modes());
    assert_eq!(live.damping_rates_per_s(), original.damping_rates_per_s());
    assert_eq!(live.step(&[0.3]).unwrap(), original.step(&[0.3]).unwrap());
    assert_eq!(live.states(), original.states());
}
