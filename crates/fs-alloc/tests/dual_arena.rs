//! Gauntlet G0 integration tests for [`DualArena`], [`StackMark`],
//! [`StackScope`], and [`AtomicDualScope`].

#![forbid(unsafe_code)]

use fs_alloc::{ArenaRegion, AtomicDualScope, DUAL_ARENA_ALIGN, DualArena};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::thread;

fn assert_send_sync<T: Send + Sync>() {}

#[test]
fn g0_dual_arena_types_are_send_and_sync() {
    assert_send_sync::<DualArena<u8>>();
    assert_send_sync::<DualArena<f64>>();
    assert_send_sync::<DualArena<[f64; 3]>>();
    assert_send_sync::<AtomicDualScope>();
    assert_send_sync::<ArenaRegion>();
}

#[test]
fn g0_backing_and_slice_alignment_policy() {
    #[cfg(target_arch = "aarch64")]
    assert_eq!(DUAL_ARENA_ALIGN, 128);
    #[cfg(not(target_arch = "aarch64"))]
    assert_eq!(DUAL_ARENA_ALIGN, 64);
    assert!(DUAL_ARENA_ALIGN.is_power_of_two());

    let mut bytes = DualArena::<u8>::try_with_byte_capacity(1024).unwrap();
    assert_eq!(bytes.base_addr() % DUAL_ARENA_ALIGN, 0);
    assert_eq!(bytes.capacity_elems(), 1024);
    assert_eq!(bytes.capacity_bytes(), 1024);

    let first = bytes.alloc_arena(3).unwrap();
    assert_eq!((first.as_ptr() as usize) % DUAL_ARENA_ALIGN, 0);
    let aligned_arena = bytes.alloc_arena_aligned(17, 64).unwrap();
    assert_eq!((aligned_arena.as_ptr() as usize) % 64, 0);
    let aligned_128 = bytes.alloc_arena_aligned(9, 128).unwrap();
    assert_eq!((aligned_128.as_ptr() as usize) % 128, 0);

    {
        let mut mark = bytes.mark_stack();
        let _ = mark.alloc_stack(5).unwrap();
        let s64 = mark.alloc_stack_aligned(11, 64).unwrap();
        assert_eq!((s64.as_ptr() as usize) % 64, 0);
        let s128 = mark.alloc_stack_aligned(19, 128).unwrap();
        assert_eq!((s128.as_ptr() as usize) % 128, 0);
        assert!(mark.alloc_stack_aligned(4, 0).is_none());
        assert!(mark.alloc_stack_aligned(4, 3).is_none());
    }
    assert!(bytes.alloc_arena_aligned(4, 0).is_none());
    assert!(bytes.alloc_arena_aligned(4, 48).is_none());

    let scalars = DualArena::<f64>::new(64);
    assert_eq!(scalars.base_addr() % DUAL_ARENA_ALIGN, 0);

    let vec3s = DualArena::<[f64; 3]>::new(32);
    assert_eq!(vec3s.base_addr() % DUAL_ARENA_ALIGN, 0);
    assert_eq!(vec3s.capacity_bytes(), 32 * 24);
}

#[test]
fn g0_rejects_zst_and_handles_zero_capacity_cleanly() {
    assert!(DualArena::<()>::try_new(16).is_none());
    assert!(DualArena::<()>::try_new(0).is_none());

    let mut zero = DualArena::<f64>::try_new(0).unwrap();
    assert_eq!(zero.base_addr(), 0);
    assert_eq!(zero.capacity_elems(), 0);
    assert_eq!(zero.free_elems(), 0);
    assert_eq!(zero.alloc_arena(0).unwrap().len(), 0);
    assert!(zero.alloc_arena(1).is_none());
    assert_eq!(zero.alloc_arena_aligned(0, 64).unwrap().len(), 0);
    assert!(zero.alloc_arena_aligned(1, 64).is_none());
    assert!(zero.alloc_arena_aligned(0, 3).is_none());

    {
        let mut mark = zero.mark_stack();
        assert_eq!(mark.alloc_stack(0).unwrap().len(), 0);
        assert!(mark.alloc_stack(1).is_none());
        assert_eq!(mark.alloc_stack_aligned(0, 64).unwrap().len(), 0);
        assert!(mark.alloc_stack_aligned(1, 64).is_none());
    }
    zero.stack_scope(|scope| {
        assert_eq!(scope.alloc_stack(0).unwrap().len(), 0);
        assert!(scope.alloc_stack(1).is_none());
        assert_eq!(scope.alloc_stack_aligned(0, 64).unwrap().len(), 0);
        assert!(scope.alloc_stack_aligned(1, 64).is_none());
    });
    zero.thread_lock(|scope| {
        assert_eq!(scope.try_bump_arena(0).unwrap().len_elems, 0);
        assert!(scope.try_bump_arena(1).is_none());
        assert_eq!(scope.try_bump_stack(0).unwrap().len_elems, 0);
        assert!(scope.try_bump_stack(1).is_none());
    });
}

#[test]
fn g0_exact_boundary_exhaustion_returns_none_without_corrupting_cursors() {
    let mut arena = DualArena::<u64>::new(16);
    {
        let a = arena.alloc_arena(6).unwrap();
        for (i, slot) in a.iter_mut().enumerate() {
            *slot = (i + 1) as u64;
        }
    }
    assert_eq!(arena.arena_used_elems(), 6);
    assert_eq!(arena.free_elems(), 10);

    {
        let mut mark = arena.mark_stack();
        let s = mark.alloc_stack(10).unwrap();
        assert_eq!(s.len(), 10);
        for (i, slot) in s.iter_mut().enumerate() {
            *slot = 100 + i as u64;
        }
        assert_eq!(mark.free_bytes(), 0);
        assert_eq!(mark.stack_used_bytes(), 10 * 8);

        // +1 element must return None and leave stack cursor intact.
        assert!(mark.alloc_stack(1).is_none());
        assert_eq!(mark.free_bytes(), 0);
        assert_eq!(mark.stack_used_bytes(), 10 * 8);
    }

    // Stack frame reclaimed; exact remaining fill from arena side.
    assert_eq!(arena.stack_used_elems(), 0);
    assert_eq!(arena.free_elems(), 10);
    assert!(arena.alloc_arena(11).is_none());
    assert_eq!(arena.arena_used_elems(), 6);

    let tail = arena.alloc_arena(10).unwrap();
    assert_eq!(tail.len(), 10);
    assert_eq!(arena.free_elems(), 0);
    assert!(arena.alloc_arena(1).is_none());
    assert_eq!(arena.arena_used_elems(), 16);

    // Zeroed arena allocation after reset overwrites stale data.
    arena.reset();
    let zeroed = arena.alloc_arena_zeroed(16).unwrap();
    assert!(zeroed.iter().all(|&v| v == 0));
}

#[test]
fn g0_raii_nested_marks_unwind_reclaim_and_hrtb_stack_scope() {
    let mut arena = DualArena::<f64>::new(64);
    let _ = arena.alloc_arena(8).unwrap();
    assert_eq!(arena.mark_depth(), 0);

    {
        let mut outer = arena.mark_stack();
        assert_eq!(outer.depth(), 1);
        let _ = outer.alloc_stack(12).unwrap();
        assert_eq!(outer.stack_used_bytes(), 12 * 8);
        {
            let mut inner = outer.mark_nested();
            assert_eq!(inner.depth(), 2);
            let _ = inner.alloc_stack(20).unwrap();
            assert_eq!(inner.stack_used_bytes(), 32 * 8);
        }
        assert_eq!(outer.stack_used_bytes(), 12 * 8);

        // HRTB nested stack_scope hands out multiple simultaneously live disjoint slices.
        outer.stack_scope(|scope| {
            let a = scope.alloc_stack(10).unwrap();
            let b = scope.alloc_stack_aligned(8, 64).unwrap();
            assert_eq!((b.as_ptr() as usize) % 64, 0);
            a.fill(1.25);
            b.fill(-3.5);
            assert!(a.iter().all(|&x| x.to_bits() == 1.25_f64.to_bits()));
            assert!(b.iter().all(|&x| x.to_bits() == (-3.5_f64).to_bits()));
            let a_lo = a.as_ptr() as usize;
            let a_hi = a_lo + std::mem::size_of_val(a);
            let b_lo = b.as_ptr() as usize;
            let b_hi = b_lo + std::mem::size_of_val(b);
            assert!(b_hi <= a_lo || a_hi <= b_lo);
        });
        assert_eq!(outer.stack_used_bytes(), 12 * 8);
    }
    assert_eq!(arena.mark_depth(), 0);
    assert_eq!(arena.stack_used_elems(), 0);

    // Unwind safety: panic inside StackMark and StackScope reclaims stack cleanly.
    let res = catch_unwind(AssertUnwindSafe(|| {
        let mut mark = arena.mark_stack();
        let _ = mark.alloc_stack(16).unwrap();
        panic!("intentional unwind inside StackMark");
    }));
    assert!(res.is_err());
    assert_eq!(arena.mark_depth(), 0);
    assert_eq!(arena.stack_used_elems(), 0);

    let res2 = catch_unwind(AssertUnwindSafe(|| {
        arena.stack_scope(|scope| {
            let _ = scope.alloc_stack(24).unwrap();
            panic!("intentional unwind inside StackScope");
        });
    }));
    assert!(res2.is_err());
    assert_eq!(arena.mark_depth(), 0);
    assert_eq!(arena.stack_used_elems(), 0);
}

#[test]
fn g0_high_water_telemetry_persists_across_pop_and_reset() {
    let mut arena = DualArena::<u8>::new(256);
    let _ = arena.alloc_arena(40).unwrap();
    {
        let mut mark = arena.mark_stack();
        let _ = mark.alloc_stack(90).unwrap();
    }
    assert_eq!(arena.arena_used_bytes(), 40);
    assert_eq!(arena.stack_used_bytes(), 0);
    assert_eq!(arena.maxuse_arena_bytes(), 40);
    assert_eq!(arena.maxuse_stack_bytes(), 90);
    assert_eq!(arena.maxuse_total_bytes(), 130);

    // Grow arena to 100 while stack is empty: total stays 130, arena peak rises to 100.
    let _ = arena.alloc_arena(60).unwrap();
    assert_eq!(arena.maxuse_arena_bytes(), 100);
    assert_eq!(arena.maxuse_stack_bytes(), 90);
    assert_eq!(arena.maxuse_total_bytes(), 130);

    // Reset clears cursors but retains high-water diagnostics.
    arena.reset();
    assert_eq!(arena.arena_used_bytes(), 0);
    assert_eq!(arena.stack_used_bytes(), 0);
    assert_eq!(arena.maxuse_arena_bytes(), 100);
    assert_eq!(arena.maxuse_stack_bytes(), 90);
    assert_eq!(arena.maxuse_total_bytes(), 130);

    // reset_high_water drops peaks down to current live usage.
    let _ = arena.alloc_arena(24).unwrap();
    arena.reset_high_water();
    assert_eq!(arena.maxuse_arena_bytes(), 24);
    assert_eq!(arena.maxuse_stack_bytes(), 0);
    assert_eq!(arena.maxuse_total_bytes(), 24);
}

#[test]
fn g0_multithread_thread_lock_yields_strictly_disjoint_aligned_regions() {
    let mut arena = DualArena::<u8>::new(16 * 1024);

    let regions: Vec<ArenaRegion> = arena.thread_lock_stack(|scope| {
        thread::scope(|s| {
            let mut handles = Vec::new();
            for tid in 0..8usize {
                handles.push(s.spawn(move || {
                    let mut local = Vec::new();
                    for iter in 0..64usize {
                        let align = if (tid + iter) % 2 == 0 { 64 } else { 16 };
                        let len = 13 + ((tid * 7 + iter * 5) % 41);
                        let reg = if iter % 2 == 0 {
                            scope.try_bump_arena_aligned(len, align)
                        } else {
                            scope.try_bump_stack_aligned(len, align)
                        };
                        if let Some(r) = reg {
                            assert_eq!(r.len_elems, len);
                            assert_eq!(r.byte_len, len);
                            assert_eq!(r.addr % align, 0);
                            local.push(r);
                        }
                    }
                    local
                }));
            }
            let mut all = Vec::new();
            for h in handles {
                all.extend(h.join().unwrap());
            }
            all
        })
    });

    assert!(!regions.is_empty());
    // thread_lock_stack pops transient stack bumps but retains persistent arena bumps
    // and both peak high-water marks.
    assert_eq!(arena.stack_used_bytes(), 0);
    assert!(arena.arena_used_bytes() > 0);
    assert!(arena.maxuse_stack_bytes() > 0);
    assert!(arena.maxuse_arena_bytes() >= arena.arena_used_bytes());
    assert!(arena.maxuse_total_bytes() <= arena.capacity_bytes());

    // Pairwise disjointness across every reserved region (arena + stack combined).
    for i in 0..regions.len() {
        let a = regions[i];
        assert!(a.elem_range().end <= arena.capacity_elems());
        assert!(arena.region(a).is_some());
        for b in &regions[i + 1..] {
            assert!(
                !a.overlaps(*b),
                "overlapping concurrent regions: {a:?} vs {b:?}"
            );
        }
    }

    // thread_lock (non-popping) commits both arena and stack cursors.
    let before_arena = arena.arena_used_bytes();
    let mut stack_reg = None;
    arena.thread_lock(|scope| {
        let _ = scope.try_bump_arena(32);
        stack_reg = scope.try_bump_stack(48);
    });
    if let Some(r) = stack_reg {
        assert_eq!(arena.stack_used_bytes(), 48);
        arena.region_mut(r).unwrap().fill(0xA5);
        assert!(arena.region(r).unwrap().iter().all(|&b| b == 0xA5));
    }
    assert!(arena.arena_used_bytes() >= before_arena);
}
