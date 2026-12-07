//! Zero-heap-allocation probe for the analytic primitive narrowphase (bead
//! `frankensim-mujoco-robotics-k6d9k.15`).
//!
//! A separate integration-test binary, so its test-only counting global
//! allocator cannot mix measurements with the broader gauntlet. Counting is
//! per thread: only allocations made by the thread running the dispatch
//! loop are recorded.

use fs_contact::primitives::{
    ColliderPose, ColliderShape, ContactPoint, ContactQuery, MAX_PRIMITIVE_CONTACTS,
    PosedPrimitive, collide,
};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

struct CountingAllocation;

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static COUNT: Cell<usize> = const { Cell::new(0) };
}

fn record_allocation() {
    // `try_with` so allocations during thread-local teardown are ignored
    // instead of panicking inside the allocator.
    let tracking = TRACKING.try_with(Cell::get).unwrap_or(false);
    if tracking {
        let _ = COUNT.try_with(|c| c.set(c.get() + 1));
    }
}

// SAFETY: this test-only allocator delegates every operation to `System`
// unchanged. The sole instrumentation is const-initialized thread-local
// `Cell` bookkeeping, which neither allocates nor touches the allocation
// being delegated.
#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAllocation {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_allocation();
        // SAFETY: `GlobalAlloc::alloc` forwards the caller's valid layout.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_allocation();
        // SAFETY: `GlobalAlloc::alloc_zeroed` forwards the valid layout.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: pointer and layout came from the delegated system allocator.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_allocation();
        // SAFETY: pointer/layout/new-size preserve `GlobalAlloc::realloc`'s
        // caller-provided contract and are delegated unchanged.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocation = CountingAllocation;

fn pose(position: [f64; 3], axis: [f64; 3], angle: f64) -> ColliderPose {
    ColliderPose::from_axis_angle(position, axis, angle).expect("pose")
}

fn posed(shape: ColliderShape, pose: ColliderPose) -> PosedPrimitive {
    PosedPrimitive::new(shape, pose).expect("admits")
}

/// Touching configurations covering all 13 analytic pairs, both argument
/// orders, the capsule-box depth shift and the 8-point box-box manifold.
fn configurations() -> Vec<(PosedPrimitive, PosedPrimitive)> {
    let plane = posed(
        ColliderShape::Plane,
        pose([0.0, 0.0, 0.0], [1.0, 0.2, 0.0], 0.3),
    );
    let sphere = |c: [f64; 3]| {
        posed(
            ColliderShape::Sphere { radius: 0.3 },
            pose(c, [0.0, 0.0, 1.0], 0.7),
        )
    };
    let capsule = |c: [f64; 3], angle: f64| {
        posed(
            ColliderShape::Capsule {
                radius: 0.1,
                half_length: 0.6,
            },
            pose(c, [0.0, 1.0, 0.0], angle),
        )
    };
    let ellipsoid = posed(
        ColliderShape::Ellipsoid {
            radii: [0.5, 0.3, 0.2],
        },
        pose([0.1, 0.0, 0.1], [0.3, 0.1, 1.0], 0.4),
    );
    let cylinder = posed(
        ColliderShape::Cylinder {
            radius: 0.4,
            half_length: 0.25,
        },
        pose([0.0, 0.05, 0.2], [0.0, 1.0, 0.0], 0.2),
    );
    let cube = posed(
        ColliderShape::Box {
            half_extents: [1.0, 0.5, 0.3],
        },
        pose([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 0.0),
    );
    let lower = posed(
        ColliderShape::Box {
            half_extents: [0.5, 0.5, 0.05],
        },
        pose([0.0; 3], [0.0, 0.0, 1.0], 0.0),
    );
    let upper = posed(
        ColliderShape::Box {
            half_extents: [0.5, 0.5, 0.05],
        },
        pose(
            [0.0, 0.0, 0.099],
            [0.0, 0.0, 1.0],
            core::f64::consts::FRAC_PI_4,
        ),
    );
    let half_pi = core::f64::consts::FRAC_PI_2;
    vec![
        (plane, sphere([0.0, 0.0, 0.2])),
        (plane, capsule([0.0, 0.0, 0.05], half_pi)),
        (plane, ellipsoid),
        (plane, cylinder),
        (plane, cube),
        (sphere([0.0; 3]), sphere([0.0, 0.0, 0.5])),
        (sphere([0.0; 3]), sphere([0.0; 3])),
        (sphere([0.0, 0.0, 0.3]), capsule([0.0; 3], half_pi)),
        (sphere([0.5, 0.0, 0.1]), ellipsoid),
        (sphere([0.0, 0.0, 0.5]), cylinder),
        (sphere([0.0, 0.0, 0.5]), cube),
        (
            capsule([0.0; 3], half_pi),
            capsule([0.0, 0.0, 0.15], half_pi),
        ),
        (capsule([0.0; 3], half_pi), capsule([0.0, 0.0, 0.15], 0.3)),
        (capsule([0.0, 0.0, 0.399], half_pi), cube),
        (capsule([0.0; 3], half_pi), cube),
        (lower, upper),
        (cube, lower),
    ]
}

#[test]
fn analytic_dispatch_never_touches_the_heap() {
    let configs = configurations();
    let queries = [
        ContactQuery::EXACT,
        ContactQuery::new(0.05),
        ContactQuery::hinted(0.01, [0.6, 0.8, 0.0]),
    ];
    let mut out = [ContactPoint::ZERO; MAX_PRIMITIVE_CONTACTS];
    let mut contacts = 0_usize;
    let mut checksum = 0.0_f64;

    COUNT.with(|c| c.set(0));
    TRACKING.with(|t| t.set(true));
    for (a, b) in &configs {
        for q in &queries {
            for (first, second) in [(a, b), (b, a)] {
                let n = collide(first, second, q, &mut out).expect("analytic pair");
                contacts += n;
                for c in &out[..n] {
                    checksum += c.distance + c.normal[2] + c.tangent1[0];
                }
            }
        }
    }
    TRACKING.with(|t| t.set(false));
    let allocations = COUNT.with(Cell::get);

    assert!(checksum.is_finite());
    assert!(
        contacts >= 6 * configs.len(),
        "only {contacts} contacts exercised"
    );
    assert_eq!(
        allocations, 0,
        "{allocations} heap allocations during dispatch"
    );
}
