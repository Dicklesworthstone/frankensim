//! Frozen `Component` v1 conformance and zero-allocation tests for
//! `fs_nuclear::component::PointReactor` (`3gc12.11.21.3`).

#![cfg(feature = "component")]
#![deny(unsafe_code)]

use core::cell::Cell;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::Arc;

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_nuclear::component::{
    POWER_DECAY_W, POWER_ESCAPED_W, POWER_FISSION_W, POWER_NEUTRON_POP, PointReactor,
    PointReactorError,
};
use fs_nuclear::kinetics::{
    DelayedNeutronGroup, KineticsBudget, PointKineticsModel, TemperatureFeedback,
    TemperatureFeedbackLaw,
};
use fs_nuclear::{DecayHeatGroup, EnergyChannels, FissionBudget, FissionModel};
use fs_ports::component::Component;
use fs_ports::component::conformance::{Case, check_component, check_zero_alloc_propose};

struct CountingAllocator;

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

// SAFETY: Forwarding counting allocator using `const` static TLS (zero heap allocations).
#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = TRACKING.try_with(|t| {
            if t.get() {
                let _ = ALLOC_COUNT.try_with(|c| c.set(c.get().saturating_add(1)));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = TRACKING.try_with(|t| {
            if t.get() {
                let _ = ALLOC_COUNT.try_with(|c| c.set(c.get().saturating_add(1)));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

fn count_allocs(f: &mut dyn FnMut()) -> usize {
    ALLOC_COUNT.with(|c| c.set(0));
    TRACKING.with(|t| t.set(true));
    f();
    TRACKING.with(|t| t.set(false));
    ALLOC_COUNT.with(Cell::get)
}

fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new_clock_free();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        f(&Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 2026,
                kernel_id: 213,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        ))
    })
}

fn build_reactor(with_feedback: bool) -> PointReactor {
    let kin = Arc::new(
        PointKineticsModel::new(
            "synthetic-u235-6g-component-test".into(),
            1.0e-4,
            vec![
                DelayedNeutronGroup {
                    delayed_fraction: 0.000_215,
                    decay_constant_s_inv: 0.0124,
                },
                DelayedNeutronGroup {
                    delayed_fraction: 0.001_424,
                    decay_constant_s_inv: 0.0305,
                },
                DelayedNeutronGroup {
                    delayed_fraction: 0.001_274,
                    decay_constant_s_inv: 0.111,
                },
                DelayedNeutronGroup {
                    delayed_fraction: 0.002_568,
                    decay_constant_s_inv: 0.301,
                },
                DelayedNeutronGroup {
                    delayed_fraction: 0.000_748,
                    decay_constant_s_inv: 1.14,
                },
                DelayedNeutronGroup {
                    delayed_fraction: 0.000_273,
                    decay_constant_s_inv: 3.01,
                },
            ],
        )
        .unwrap(),
    );
    let fiss = Arc::new(
        FissionModel::new(
            "synthetic-fission-component-test".into(),
            EnergyChannels {
                deposited_j: 2.90e-11,
                radiation_j: 0.0,
                escaped_j: 1.40e-12,
            },
            vec![
                DecayHeatGroup {
                    decay_constant_s_inv: 0.5,
                    energy_per_fission: EnergyChannels {
                        deposited_j: 1.0e-12,
                        radiation_j: 0.0,
                        escaped_j: 2.0e-13,
                    },
                },
                DecayHeatGroup {
                    decay_constant_s_inv: 0.05,
                    energy_per_fission: EnergyChannels {
                        deposited_j: 1.5e-12,
                        radiation_j: 0.0,
                        escaped_j: 0.0,
                    },
                },
            ],
        )
        .unwrap(),
    );
    let fb = with_feedback.then(|| {
        TemperatureFeedback::new(
            "synthetic-doppler".into(),
            900.0,
            300.0,
            2500.0,
            TemperatureFeedbackLaw::Linear {
                coefficient_per_kelvin: -2.5e-5,
            },
        )
        .unwrap()
    });
    let kb = KineticsBudget {
        max_delayed_groups: 8,
        max_squarings: 48,
        max_taylor_terms: 48,
        population_tolerance: 1.0e-6,
        integral_tolerance_population_s: 1.0e-6,
    };
    let fb_budget = FissionBudget {
        max_decay_groups: 24,
        energy_tolerance_j: 1.0e-6,
        fuel_tolerance_nuclei: 1.0,
    };
    PointReactor::from_reference_power_w(kin, fiss, fb, 50_000.0, 0.0, kb, 1.0e-8, fb_budget)
        .unwrap()
}

#[test]
fn point_reactor_passes_component_conformance_and_zero_alloc_propose() {
    for with_feedback in [true, false] {
        let reactor = build_reactor(with_feedback);
        let state = reactor.equilibrium_state(1.0, 1.0e24, true).unwrap();
        let stale = reactor.equilibrium_state(2.5, 5.0e23, false).unwrap();
        let inputs = [920.0_f64, 0.001_f64];
        let case = Case {
            state: &state,
            stale: &stale,
            dt_s: 0.05,
            inputs: &inputs,
        };
        with_cx(|cx| {
            check_component(&reactor, &case, cx)
                .unwrap_or_else(|e| panic!("with_feedback={with_feedback}: {e:?}"));
            check_zero_alloc_propose(&reactor, &case, 2, 16, count_allocs, cx)
                .unwrap_or_else(|e| panic!("zero-alloc with_feedback={with_feedback}: {e:?}"));
        });

        // Verify escaped neutrino power is reported on `power` while excluded from energy ledger.
        let mut next = state.clone();
        let mut outputs = [0.0; 5];
        let old_e = reactor.stored_energy_j(&state).unwrap();
        with_cx(|cx| {
            let prop = reactor
                .propose(&state, 0.05, &inputs, &mut next, &mut outputs, cx)
                .unwrap();
            let fs_ports::component::Proposal::Step(receipt) = prop else {
                panic!("expected accepted step");
            };
            assert!(outputs[0] < 0.0, "heat flows out of reactor");
            assert!(outputs[1 + POWER_FISSION_W] > 0.0);
            assert!(outputs[1 + POWER_DECAY_W] > 0.0);
            assert!(outputs[1 + POWER_NEUTRON_POP] > 0.0);
            assert!(
                outputs[1 + POWER_ESCAPED_W] > 0.0,
                "neutrino power must be reported on power port"
            );
            let new_e = reactor.stored_energy_j(&next).unwrap();
            let port_in = outputs[0] * 0.05;
            assert!(
                ((new_e - old_e) - port_in).abs() <= receipt.energy_tolerance_j,
                "escaped neutrino energy leaked into thermal ledger: dE={} port_in={}",
                new_e - old_e,
                port_in
            );
            assert!((receipt.dissipated_j + port_in).abs() <= receipt.energy_tolerance_j);
        });
    }
}

#[test]
fn point_reactor_decay_power_after_shutdown_matches_closed_form() {
    let reactor = build_reactor(true);
    let e0 = [1.0e5_f64, 4.0e5_f64];
    let mut state = reactor
        .initial_state(0.0, vec![0.0; 6], 1.0e24, e0.to_vec())
        .unwrap();
    let mut next = state.clone();
    let mut outputs = [0.0; 5];
    let groups = reactor.fission_model().decay_groups();
    let f_dep = [
        groups[0].energy_per_fission.deposited_j / groups[0].energy_per_fission.total_j(),
        groups[1].energy_per_fission.deposited_j / groups[1].energy_per_fission.total_j(),
    ];
    let lambdas = [
        groups[0].decay_constant_s_inv,
        groups[1].decay_constant_s_inv,
    ];

    let mut elapsed = 0.0;
    with_cx(|cx| {
        for dt in [0.5_f64, 1.5, 4.0, 10.0, 20.0] {
            reactor
                .propose(&state, dt, &[600.0, -0.06], &mut next, &mut outputs, cx)
                .unwrap();
            state = next.clone();
            elapsed += dt;
            let expected_decay_w = f_dep[0] * lambdas[0] * e0[0] * (-lambdas[0] * elapsed).exp()
                + f_dep[1] * lambdas[1] * e0[1] * (-lambdas[1] * elapsed).exp();
            let actual = outputs[1 + POWER_DECAY_W];
            let rel = (actual - expected_decay_w).abs() / expected_decay_w;
            assert!(
                rel <= 1.0e-12,
                "t={elapsed}: actual={actual:.15e}, expected={expected_decay_w:.15e}, rel={rel:.3e}"
            );
            assert_eq!(outputs[1 + POWER_FISSION_W], 0.0);
            assert_eq!(
                state.source_energy_j(),
                0.0,
                "source account untouched during shutdown"
            );
        }
    });
}

#[test]
fn point_reactor_refuses_nonzero_radiation_and_out_of_domain_temperature() {
    let kin = Arc::new(PointKineticsModel::new("k".into(), 1.0e-3, vec![]).unwrap());
    let fiss_rad = Arc::new(
        FissionModel::new(
            "rad".into(),
            EnergyChannels {
                deposited_j: 1.0,
                radiation_j: 0.1,
                escaped_j: 0.0,
            },
            vec![],
        )
        .unwrap(),
    );
    let kb = KineticsBudget {
        max_delayed_groups: 4,
        max_squarings: 32,
        max_taylor_terms: 32,
        population_tolerance: 1.0e-6,
        integral_tolerance_population_s: 1.0e-6,
    };
    let fb = FissionBudget {
        max_decay_groups: 4,
        energy_tolerance_j: 1.0e-6,
        fuel_tolerance_nuclei: 1.0,
    };
    assert!(matches!(
        PointReactor::new(kin, fiss_rad, None, 1.0, 0.0, kb, 1.0e-8, fb),
        Err(PointReactorError::Invalid(_))
    ));

    let reactor = build_reactor(true);
    let state = reactor.equilibrium_state(1.0, 1.0e24, false).unwrap();
    let mut next = state.clone();
    let mut outputs = [0.0; 5];
    with_cx(|cx| {
        assert!(
            reactor
                .propose(&state, 0.01, &[299.0, 0.0], &mut next, &mut outputs, cx)
                .is_err()
        );
        assert!(
            reactor
                .propose(&state, 0.01, &[2501.0, 0.0], &mut next, &mut outputs, cx)
                .is_err()
        );
        assert!(matches!(
            reactor.propose(&state, 0.01, &[0.0, 0.0], &mut next, &mut outputs, cx),
            Err(PointReactorError::TemperatureOutOfDomain(_))
        ));
    });
}
