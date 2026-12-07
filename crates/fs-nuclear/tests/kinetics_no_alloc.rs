//! Zero-allocation regression tests for `fs_nuclear::kinetics` and in-place
//! `fs_la::decay::reaction` preparation/application (`3gc12.11.21.1`).

use core::cell::Cell;
use fs_la::decay::DecayLimits;
use fs_la::decay::reaction::source::ReactionSourcePlan;
use fs_la::decay::reaction::{ReactionAdvance, ReactionEdge, ReactionPlan, ReactionScratch};
use fs_nuclear::kinetics::{
    DelayedNeutronGroup, KineticsBudget, PointKineticsModel, PointKineticsState,
    PointKineticsWorkspace,
};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::Arc;

struct CountingAllocator;

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

fn record_alloc(size: usize) {
    let _ = TRACKING.try_with(|flag| {
        if flag.get() {
            let _ = ALLOC_COUNT.try_with(|c| c.set(c.get().saturating_add(1)));
            let _ = ALLOC_BYTES.try_with(|b| b.set(b.get().saturating_add(size)));
        }
    });
}

// SAFETY: Thin counting wrapper forwarding directly to `std::alloc::System` with identical
// layout/pointer preconditions; test-only binary to assert zero warm heap allocations on the
// calling thread without cross-thread libtest noise (`const` static TLS never heap-allocates).
#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_alloc(layout.size());
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_alloc(new_size);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

fn measure_allocs<T>(f: impl FnOnce() -> T) -> (T, usize, usize) {
    ALLOC_COUNT.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    TRACKING.with(|t| t.set(true));
    let result = f();
    TRACKING.with(|t| t.set(false));
    let count = ALLOC_COUNT.with(Cell::get);
    let bytes = ALLOC_BYTES.with(Cell::get);
    (result, count, bytes)
}

fn make_model(generation_s: f64, groups: &[(f64, f64)]) -> Arc<PointKineticsModel> {
    Arc::new(
        PointKineticsModel::new(
            "no-alloc-verification-v1".into(),
            generation_s,
            groups
                .iter()
                .map(
                    |&(delayed_fraction, decay_constant_s_inv)| DelayedNeutronGroup {
                        delayed_fraction,
                        decay_constant_s_inv,
                    },
                )
                .collect(),
        )
        .unwrap(),
    )
}

#[test]
fn point_kinetics_warm_and_preallocated_steps_zero_alloc() {
    let cases: &[(&str, f64, &[(f64, f64)])] = &[
        ("zero-group", 0.05, &[]),
        ("one-group", 0.01, &[(0.0065, 0.08)]),
        ("two-group", 0.01, &[(0.0025, 0.05), (0.0040, 0.4)]),
        (
            "six-group-keepin",
            1.0e-4,
            &[
                (0.000_215, 0.0124),
                (0.001_424, 0.0305),
                (0.001_274, 0.111),
                (0.002_568, 0.301),
                (0.000_748, 1.14),
                (0.000_273, 3.01),
            ],
        ),
    ];

    for &(label, gen_s, groups) in cases {
        let model = make_model(gen_s, groups);
        let beta = model.delayed_fraction();
        let eq = model.equilibrium_precursors(1.0).unwrap();
        let base_state = PointKineticsState::new(Arc::clone(&model), 1.0, eq).unwrap();

        // Cover every yield branch (rho < 0, rho == 0, 0 < rho < beta, rho == beta,
        // beta < rho < 2*beta, rho >= 2*beta) for both homogeneous and forced steps.
        let schedule = [
            (0.02, -0.5 * beta.max(0.01), 0.0),
            (0.05, 0.0, 0.0),
            (0.03, 0.4 * beta, 0.0),
            (0.01, beta, 0.0),
            (0.005, 1.5 * beta, 0.0),
            (0.002, 2.5 * beta.max(0.005), 0.0),
            (0.02, -0.3 * beta.max(0.01), 2.5),
            (0.05, 0.0, 1.2),
            (0.03, 0.5 * beta, 0.8),
            (0.002, 2.2 * beta.max(0.005), 0.4),
            (0.0, 0.0, 0.0),
        ];

        // 1. Pre-allocated workspace allocates zero bytes from the very first step.
        let mut pre_ws = PointKineticsWorkspace::with_delayed_groups(groups.len());
        let mut pre_state = base_state.clone();
        let mut pre_out = base_state.clone();
        let ((), pre_count, pre_bytes) = measure_allocs(|| {
            for &(dt, rho, src) in &schedule {
                let scale = pre_state.neutron_population()
                    + pre_state.precursor_populations().iter().sum::<f64>()
                    + src * dt
                    + 1.0;
                let budget = KineticsBudget {
                    max_delayed_groups: 8,
                    max_squarings: 48,
                    max_taylor_terms: 48,
                    population_tolerance: scale * 1.0e-5,
                    integral_tolerance_population_s: scale * dt.max(1.0) * 1.0e-5,
                };
                pre_state
                    .trial_into(dt, rho, src, budget, &mut pre_ws, &mut pre_out, || Ok(()))
                    .unwrap_or_else(|e| {
                        panic!("{label} trial_into({dt}, {rho}, {src}) failed: {e}")
                    });
                pre_state
                    .advance_with_workspace(dt, rho, src, budget, &mut pre_ws, || Ok(()))
                    .unwrap_or_else(|e| panic!("{label} advance({dt}, {rho}, {src}) failed: {e}"));
            }
        });
        assert_eq!(
            (pre_count, pre_bytes),
            (0, 0),
            "{label}: pre-allocated workspace performed {pre_count} allocs ({pre_bytes} bytes)"
        );

        // 2. Lazily initialized workspace allocates zero bytes after one warm-up cycle.
        let mut lazy_ws = PointKineticsWorkspace::new();
        let mut lazy_state = base_state.clone();
        for &(dt, rho, src) in &schedule {
            let scale = lazy_state.neutron_population()
                + lazy_state.precursor_populations().iter().sum::<f64>()
                + src * dt
                + 1.0;
            let budget = KineticsBudget {
                max_delayed_groups: 8,
                max_squarings: 48,
                max_taylor_terms: 48,
                population_tolerance: scale * 1.0e-5,
                integral_tolerance_population_s: scale * dt.max(1.0) * 1.0e-5,
            };
            lazy_state
                .advance_with_workspace(dt, rho, src, budget, &mut lazy_ws, || Ok(()))
                .unwrap();
        }
        let mut warm_state = base_state.clone();
        let ((), warm_count, warm_bytes) = measure_allocs(|| {
            for &(dt, rho, src) in &schedule {
                let scale = warm_state.neutron_population()
                    + warm_state.precursor_populations().iter().sum::<f64>()
                    + src * dt
                    + 1.0;
                let budget = KineticsBudget {
                    max_delayed_groups: 8,
                    max_squarings: 48,
                    max_taylor_terms: 48,
                    population_tolerance: scale * 1.0e-5,
                    integral_tolerance_population_s: scale * dt.max(1.0) * 1.0e-5,
                };
                warm_state
                    .advance_with_workspace(dt, rho, src, budget, &mut lazy_ws, || Ok(()))
                    .unwrap();
            }
        });
        assert_eq!(
            (warm_count, warm_bytes),
            (0, 0),
            "{label}: warm workspace performed {warm_count} allocs ({warm_bytes} bytes)"
        );
    }
}

#[test]
fn fs_la_reaction_reprepare_into_matches_fresh_prepare_and_zero_alloc() {
    let rates = [65.0, 0.0124, 0.301];
    let edges = [
        ReactionEdge {
            parent: 0,
            daughter: 0,
            yield_per_removal: 0.4,
        },
        ReactionEdge {
            parent: 0,
            daughter: 1,
            yield_per_removal: 0.35,
        },
        ReactionEdge {
            parent: 0,
            daughter: 2,
            yield_per_removal: 0.65,
        },
        ReactionEdge {
            parent: 1,
            daughter: 0,
            yield_per_removal: 1.0,
        },
        ReactionEdge {
            parent: 2,
            daughter: 0,
            yield_per_removal: 1.0,
        },
    ];
    let initial = [1.5, 40.0, 12.0];
    let injected = [0.7, 0.0, 0.0];
    let limits = DecayLimits::default();

    let fresh_h =
        ReactionPlan::prepare_with_population_integrals(&rates, &edges, 0.25, limits, || false)
            .unwrap();
    let fresh_h_adv = fresh_h.apply(&initial).unwrap();
    let fresh_h_int = fresh_h.integrate_populations(&initial).unwrap();

    let fresh_s =
        ReactionSourcePlan::prepare_with_population_integrals(&rates, &edges, 0.25, limits, || {
            false
        })
        .unwrap();
    let fresh_s_adv = fresh_s.apply(&initial, &injected).unwrap();
    let fresh_s_int = fresh_s.integrate_populations(&initial, &injected).unwrap();

    let mut plan_h = ReactionPlan::with_capacity(3);
    let mut plan_s = ReactionSourcePlan::with_capacity(3);
    let mut scratch = ReactionScratch::with_capacity(3);
    let mut out_h = ReactionAdvance {
        populations: Vec::with_capacity(3),
        removals: Vec::with_capacity(3),
        balance_residuals: Vec::with_capacity(3),
        population_balance_residual: 0.0,
    };
    let mut out_s = ReactionAdvance {
        populations: Vec::with_capacity(3),
        removals: Vec::with_capacity(3),
        balance_residuals: Vec::with_capacity(3),
        population_balance_residual: 0.0,
    };
    let mut int_h = Vec::with_capacity(3);
    let mut int_s = Vec::with_capacity(3);

    let ((), count, bytes) = measure_allocs(|| {
        // Also cover a mid-preparation failure (squarings=0) and confirm recovery preserves capacity.
        let tight = DecayLimits {
            maximum_squarings: 0,
            ..limits
        };
        assert!(
            plan_h
                .reprepare_with_population_integrals_into(
                    &rates,
                    &edges,
                    0.25,
                    tight,
                    &mut scratch,
                    || false,
                )
                .is_err()
        );
        assert_eq!(plan_h.node_count(), 0);

        plan_h
            .reprepare_with_population_integrals_into(
                &rates,
                &edges,
                0.25,
                limits,
                &mut scratch,
                || false,
            )
            .unwrap();
        plan_h.apply_into(&initial, &mut out_h, || false).unwrap();
        plan_h
            .integrate_populations_into(&initial, &mut int_h, || false)
            .unwrap();

        plan_s
            .reprepare_with_population_integrals_into(
                &rates,
                &edges,
                0.25,
                limits,
                &mut scratch,
                || false,
            )
            .unwrap();
        plan_s
            .apply_into(&initial, &injected, &mut out_s, || false)
            .unwrap();
        plan_s
            .integrate_populations_into(&initial, &injected, &mut int_s, || false)
            .unwrap();
    });
    assert_eq!((count, bytes), (0, 0), "fs-la in-place path allocated");
    assert_eq!(out_h, fresh_h_adv);
    assert_eq!(int_h, fresh_h_int);
    assert_eq!(out_s, fresh_s_adv);
    assert_eq!(int_s, fresh_s_int);
}
