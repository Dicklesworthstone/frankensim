//! Dedicated zero-allocation verification binary for `fs-rep-mesh::exact_ray`
//! (bead `frankensim-physika-uplift-root-0vyf4.1`, Gauntlet G5).
//!
//! Runs in its own integration test binary with a thread-local counting
//! `GlobalAlloc` so `0` heap allocations are proven across 10,000 queries
//! including heavy Shewchuk expansion-fallback triggers and full BVH traversal.

#![allow(unsafe_code)]

use core::alloc::{GlobalAlloc, Layout};
use core::cell::Cell;
use fs_geom::{Point3, Vec3};
use fs_rep_mesh::shapes::icosphere;
use fs_rep_mesh::{
    Bvh, ray_triangle_exact_volume, ray_triangle_exact_volume_classified, signed_volume_exact,
};
use std::alloc::System;

struct CountingAlloc;

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static ALLOC_CALLS: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        TRACKING.with(|on| {
            if on.get() {
                ALLOC_CALLS.with(|c| c.set(c.get() + 1));
                ALLOC_BYTES.with(|b| b.set(b.get() + layout.size()));
            }
        });
        // SAFETY: forwards caller's valid `Layout` directly to the system allocator.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        TRACKING.with(|on| {
            if on.get() {
                ALLOC_CALLS.with(|c| c.set(c.get() + 1));
                ALLOC_BYTES.with(|b| b.set(b.get() + layout.size()));
            }
        });
        // SAFETY: forwards caller's valid `Layout` directly to the system allocator.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: forwards pointer and layout directly to the system allocator.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        TRACKING.with(|on| {
            if on.get() {
                ALLOC_CALLS.with(|c| c.set(c.get() + 1));
                ALLOC_BYTES.with(|b| b.set(b.get() + new_size));
            }
        });
        // SAFETY: forwards pointer, layout, and new_size directly to the system allocator.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize) {
    ALLOC_CALLS.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    TRACKING.with(|on| on.set(true));
    let out = f();
    TRACKING.with(|on| on.set(false));
    let calls = ALLOC_CALLS.with(Cell::get);
    let bytes = ALLOC_BYTES.with(Cell::get);
    (out, calls, bytes)
}

#[test]
fn g5_exact_ray_and_bvh_traversal_zero_heap_allocations() {
    let origin = Point3::new(0.0, 0.0, 0.0);
    let ico = icosphere(origin, 1.0, 2);
    let (bvh, _) = Bvh::build_sah_veb(&ico).expect("sah_veb build");

    // Pre-build 10,000 ray queries mixing:
    //  - exact edge & vertex grazing rays (triggers Shewchuk expansion fallback),
    //  - catastrophic cancellation near-coplanar `1e8 + 1e-8` rays,
    //  - extreme mismatched scale `1e150` vs `1e-150` signed volume evaluations.
    let base: f64 = 134_217_728.0; // 2^27
    let eps: f64 = f64::from_bits(((1023 - 25) as u64) << 52); // 2^-25 ~ 2.98e-8
    let mut queries = Vec::with_capacity(10_000);
    for i in 0..10_000_usize {
        let [a, b, _] = ico.tri(i % ico.triangles.len());
        let u = ((i % 97) as f64) / 96.0;
        let target = Point3::new(
            a.x + u * (b.x - a.x),
            a.y + u * (b.y - a.y),
            a.z + u * (b.z - a.z),
        );
        queries.push((origin, target.delta_from(origin)));
    }

    let ((hits, checksum), alloc_calls, alloc_bytes) = measure_allocs(|| {
        let mut hits = 0usize;
        let mut acc = 0.0f64;

        // 10,000 direct ray_triangle_exact_volume + expansion-triggering signed_volume_exact calls.
        for (i, &(o, d)) in queries.iter().enumerate() {
            let [a, b, c] = ico.tri(i % ico.triangles.len());
            if let Some(t) = ray_triangle_exact_volume(o, d, a, b, c, 0.0, f64::INFINITY) {
                acc += t;
                hits += 1;
            }
            // Explicit catastrophic-cancellation fallback trigger.
            let k = ((i % 7) as f64) * eps;
            acc += signed_volume_exact(
                [base + k, base + eps, base],
                [base + 2.0 * eps, base + 2.0 * k, base + eps],
                [base, base, base],
                [1.0e-150, 2.0e-150, 3.0e-150],
                [0.0; 3],
            )
            .signum();

            // Full BVH exact traversal query.
            if let Some(h) = bvh.raycast_exact_classified(&ico, o, d, 0.0, f64::INFINITY) {
                acc += h.t;
            }
        }

        // Also test `ray_triangle_exact_volume_classified` directly on exact vertex.
        let [a, b, c] = ico.tri(0);
        if let Some(h) =
            ray_triangle_exact_volume_classified(origin, a.delta_from(origin), a, b, c, 0.0, 10.0)
        {
            acc += h.t;
        }

        (hits, acc)
    });

    assert!(hits > 0 && checksum.is_finite());
    assert_eq!(
        alloc_calls, 0,
        "expected 0 heap allocation calls during 10,000 exact-ray + BVH queries, got {alloc_calls} ({alloc_bytes} bytes)"
    );
    assert_eq!(
        alloc_bytes, 0,
        "expected 0 heap bytes allocated during 10,000 exact-ray + BVH queries, got {alloc_bytes}"
    );
}
