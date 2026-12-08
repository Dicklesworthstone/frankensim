//! Single-buffer dual-ended arena + transient scratch stack (`DualArena`).
//!
//! Inspired by MuJoCo 4.1.1 `engine_memory.c:107-337`, implemented in **100% safe
//! Rust** (`#![forbid(unsafe_code)]`) with zero unregistered unsafe capsules:
//! - One contiguous backing allocation aligned to [`DUAL_ARENA_ALIGN`] (**128 B
//!   on `aarch64` / Apple Silicon, 64 B on `x86_64` and other targets**).
//! - **Upward persistent arena** (`alloc_arena`, `alloc_arena_aligned`) growing
//!   from offset `0` toward the stack cursor; returns `None` on exhaustion with
//!   no panic or reallocation.
//! - **Downward transient scratch stack** growing from `capacity` toward the
//!   arena cursor, with:
//!   - RAII [`StackMark`] guard (`Drop` pops the frame automatically and checks
//!     LIFO nesting depth in debug builds), and
//!   - HRTB [`StackScope`] (`stack_scope`) yielding multiple simultaneously live
//!     disjoint `&mut [T]` slices with compile-time no-escape enforcement and
//!     automatic unwind-safe reclaim.
//! - **Atomic concurrent bump mode** (`thread_lock` / `thread_lock_stack`),
//!   packing `(parena, pstack)` into a single lock-free `AtomicU64` (falling
//!   back to a `Mutex` only when `capacity > u32::MAX`) so worker threads
//!   carve strictly disjoint [`ArenaRegion`] ranges without per-thread stack
//!   shards or overshoot races.
//! - **High-water diagnostics**: `maxuse_arena_bytes`, `maxuse_stack_bytes`,
//!   `maxuse_total_bytes`, `reset()` (clears cursors, retains peak telemetry),
//!   and `reset_high_water()`.

#![forbid(unsafe_code)]

use core::mem::{align_of, size_of};
use core::ops::Range;
use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;

/// Target cache-line alignment for [`DualArena`] backing storage:
/// 128 bytes on `aarch64` (Apple Silicon M-series and ARM64) and 64 bytes on
/// `x86_64` and other targets.
#[cfg(target_arch = "aarch64")]
pub const DUAL_ARENA_ALIGN: usize = 128;

/// Target cache-line alignment for [`DualArena`] backing storage:
/// 128 bytes on `aarch64` (Apple Silicon M-series and ARM64) and 64 bytes on
/// `x86_64` and other targets.
#[cfg(not(target_arch = "aarch64"))]
pub const DUAL_ARENA_ALIGN: usize = 64;

const fn gcd_usize(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

fn align_up_elem(
    base_addr: usize,
    elem_size: usize,
    idx: usize,
    align_bytes: usize,
) -> Option<usize> {
    if !align_bytes.is_power_of_two() || elem_size == 0 {
        return None;
    }
    let mask = align_bytes - 1;
    let byte_off = idx.checked_mul(elem_size)?;
    let addr = base_addr.checked_add(byte_off)?;
    let rem = addr & mask;
    if rem == 0 {
        return Some(idx);
    }
    if (align_bytes % elem_size) == 0 {
        let pad_bytes = align_bytes - rem;
        return if pad_bytes % elem_size == 0 {
            idx.checked_add(pad_bytes / elem_size)
        } else {
            None
        };
    }
    let g = gcd_usize(elem_size, align_bytes);
    if rem % g != 0 {
        return None;
    }
    let period = align_bytes / g;
    for step in 1..period {
        let cand = idx.checked_add(step)?;
        let cand_addr = base_addr.checked_add(cand.checked_mul(elem_size)?)?;
        if (cand_addr & mask) == 0 {
            return Some(cand);
        }
    }
    None
}

fn align_down_elem(
    base_addr: usize,
    elem_size: usize,
    idx: usize,
    align_bytes: usize,
) -> Option<usize> {
    if !align_bytes.is_power_of_two() || elem_size == 0 {
        return None;
    }
    let mask = align_bytes - 1;
    let byte_off = idx.checked_mul(elem_size)?;
    let addr = base_addr.checked_add(byte_off)?;
    let rem = addr & mask;
    if rem == 0 {
        return Some(idx);
    }
    if (align_bytes % elem_size) == 0 {
        return if rem % elem_size == 0 {
            idx.checked_sub(rem / elem_size)
        } else {
            None
        };
    }
    let g = gcd_usize(elem_size, align_bytes);
    if rem % g != 0 {
        return None;
    }
    let period = align_bytes / g;
    for step in 1..period {
        let cand = idx.checked_sub(step)?;
        let cand_addr = base_addr.checked_add(cand.checked_mul(elem_size)?)?;
        if (cand_addr & mask) == 0 {
            return Some(cand);
        }
    }
    None
}

/// Disjoint element/byte reservation returned by [`AtomicDualScope`] inside
/// [`DualArena::thread_lock`] or [`DualArena::thread_lock_stack`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArenaRegion {
    /// Starting element index relative to the aligned base of the arena.
    pub offset_elems: usize,
    /// Number of reserved elements of `T`.
    pub len_elems: usize,
    /// Starting byte offset relative to the aligned base of the arena.
    pub byte_offset: usize,
    /// Reserved size in bytes (`len_elems * size_of::<T>()`).
    pub byte_len: usize,
    /// Absolute aligned start address (`arena.base_addr() + byte_offset`).
    pub addr: usize,
}

impl ArenaRegion {
    /// Half-open element range `offset_elems..offset_elems + len_elems`.
    #[must_use]
    pub const fn elem_range(self) -> Range<usize> {
        self.offset_elems..self.offset_elems + self.len_elems
    }

    /// Half-open byte range `byte_offset..byte_offset + byte_len`.
    #[must_use]
    pub const fn byte_range(self) -> Range<usize> {
        self.byte_offset..self.byte_offset + self.byte_len
    }

    /// Returns `true` when two non-empty byte ranges overlap.
    #[must_use]
    pub const fn overlaps(self, other: Self) -> bool {
        if self.byte_len == 0 || other.byte_len == 0 {
            return false;
        }
        let a_end = self.byte_offset + self.byte_len;
        let b_end = other.byte_offset + other.byte_len;
        self.byte_offset < b_end && other.byte_offset < a_end
    }
}

/// Single contiguous dual-ended buffer hosting an upward persistent arena and
/// a downward transient scratch stack, aligned to [`DUAL_ARENA_ALIGN`].
///
/// The backing allocation is created once in [`Self::new`] / [`Self::try_new`]
/// and never reallocated. Zero-sized types are refused.
#[derive(Debug)]
pub struct DualArena<T = u8> {
    storage: Vec<T>,
    base_idx: usize,
    capacity: usize,
    parena: usize,
    pstack: usize,
    maxuse_arena_bytes: usize,
    maxuse_stack_bytes: usize,
    maxuse_total_bytes: usize,
    mark_depth: usize,
}

impl<T: Default> DualArena<T> {
    /// Allocate a dual arena holding `capacity_elems` elements of `T`, aligned
    /// to [`DUAL_ARENA_ALIGN`] (128 B on `aarch64`, 64 B on `x86_64`).
    ///
    /// # Panics
    /// Panics if `T` is zero-sized, alignment padding cannot be satisfied in
    /// safe memory, or the backing allocation fails/overflows. Prefer
    /// [`Self::try_new`] for soft refusal.
    #[must_use]
    pub fn new(capacity_elems: usize) -> Self {
        Self::try_new(capacity_elems).expect("DualArena allocation or alignment failed")
    }

    /// Fallible constructor returning `None` for zero-sized `T`, integer
    /// overflow, unsatisfiable cache-line phase, or allocator OOM.
    #[must_use]
    pub fn try_new(capacity_elems: usize) -> Option<Self> {
        let elem_size = size_of::<T>();
        if elem_size == 0 {
            return None;
        }
        if capacity_elems == 0 {
            return Some(Self {
                storage: Vec::new(),
                base_idx: 0,
                capacity: 0,
                parena: 0,
                pstack: 0,
                maxuse_arena_bytes: 0,
                maxuse_stack_bytes: 0,
                maxuse_total_bytes: 0,
                mark_depth: 0,
            });
        }
        let _ = capacity_elems.checked_mul(elem_size)?;
        let g = gcd_usize(elem_size, DUAL_ARENA_ALIGN);
        let pad_elems = (DUAL_ARENA_ALIGN / g).saturating_sub(1);
        let total_elems = capacity_elems.checked_add(pad_elems)?;
        let _ = total_elems.checked_mul(elem_size)?;
        let mut storage = Vec::new();
        storage.try_reserve_exact(total_elems).ok()?;
        storage.resize_with(total_elems, T::default);
        let raw_addr = storage.as_ptr() as usize;
        let base_idx = align_up_elem(raw_addr, elem_size, 0, DUAL_ARENA_ALIGN)?;
        if base_idx.checked_add(capacity_elems)? > storage.len() {
            return None;
        }
        debug_assert_eq!(
            (raw_addr + base_idx * elem_size) % DUAL_ARENA_ALIGN,
            0,
            "DualArena aligned base must satisfy DUAL_ARENA_ALIGN"
        );
        debug_assert_eq!(
            (raw_addr + base_idx * elem_size) % align_of::<T>(),
            0,
            "DualArena aligned base must satisfy align_of::<T>()"
        );
        Some(Self {
            storage,
            base_idx,
            capacity: capacity_elems,
            parena: 0,
            pstack: capacity_elems,
            maxuse_arena_bytes: 0,
            maxuse_stack_bytes: 0,
            maxuse_total_bytes: 0,
            mark_depth: 0,
        })
    }
}

impl DualArena<u8> {
    /// Allocate a byte-addressed dual arena with `capacity_bytes` usable bytes
    /// aligned to [`DUAL_ARENA_ALIGN`].
    #[must_use]
    pub fn try_with_byte_capacity(capacity_bytes: usize) -> Option<Self> {
        Self::try_new(capacity_bytes)
    }
}

impl<T> DualArena<T> {
    /// Aligned base address of the usable region (`% DUAL_ARENA_ALIGN == 0`
    /// whenever `capacity_elems() > 0`).
    #[must_use]
    pub fn base_addr(&self) -> usize {
        if self.capacity == 0 {
            0
        } else {
            (self.storage.as_ptr() as usize) + self.base_idx * size_of::<T>()
        }
    }

    /// Total usable capacity in elements of `T`.
    #[must_use]
    pub const fn capacity_elems(&self) -> usize {
        self.capacity
    }

    /// Total usable capacity in bytes.
    #[must_use]
    pub const fn capacity_bytes(&self) -> usize {
        self.capacity * size_of::<T>()
    }

    /// Persistent upward arena usage in elements of `T`.
    #[must_use]
    pub const fn arena_used_elems(&self) -> usize {
        self.parena
    }

    /// Persistent upward arena usage in bytes.
    #[must_use]
    pub const fn arena_used_bytes(&self) -> usize {
        self.parena * size_of::<T>()
    }

    /// Transient downward stack usage in elements of `T`.
    #[must_use]
    pub const fn stack_used_elems(&self) -> usize {
        self.capacity - self.pstack
    }

    /// Transient downward stack usage in bytes.
    #[must_use]
    pub const fn stack_used_bytes(&self) -> usize {
        (self.capacity - self.pstack) * size_of::<T>()
    }

    /// Remaining free elements between the persistent arena and stack cursors.
    #[must_use]
    pub const fn free_elems(&self) -> usize {
        self.pstack - self.parena
    }

    /// Remaining free bytes between the persistent arena and stack cursors.
    #[must_use]
    pub const fn free_bytes(&self) -> usize {
        (self.pstack - self.parena) * size_of::<T>()
    }

    /// Peak persistent upward arena bytes ever allocated in this buffer.
    #[must_use]
    pub const fn maxuse_arena_bytes(&self) -> usize {
        self.maxuse_arena_bytes
    }

    /// Peak transient downward stack bytes ever live in this buffer.
    #[must_use]
    pub const fn maxuse_stack_bytes(&self) -> usize {
        self.maxuse_stack_bytes
    }

    /// Peak combined `(arena_used + stack_used)` bytes simultaneously live.
    #[must_use]
    pub const fn maxuse_total_bytes(&self) -> usize {
        self.maxuse_total_bytes
    }

    /// Current active [`StackMark`] nesting depth.
    #[must_use]
    pub const fn mark_depth(&self) -> usize {
        self.mark_depth
    }

    fn record_high_water(&mut self) {
        let arena_b = self.arena_used_bytes();
        let stack_b = self.stack_used_bytes();
        let total_b = arena_b + stack_b;
        if arena_b > self.maxuse_arena_bytes {
            self.maxuse_arena_bytes = arena_b;
        }
        if stack_b > self.maxuse_stack_bytes {
            self.maxuse_stack_bytes = stack_b;
        }
        if total_b > self.maxuse_total_bytes {
            self.maxuse_total_bytes = total_b;
        }
    }

    /// Bump-allocate `len` elements upward in the persistent arena.
    /// Returns `None` on exhaustion without mutating cursors or panicking.
    pub fn alloc_arena(&mut self, len: usize) -> Option<&mut [T]> {
        let end = self.parena.checked_add(len)?;
        if end > self.pstack {
            return None;
        }
        let start = self.parena;
        self.parena = end;
        self.record_high_water();
        Some(&mut self.storage[self.base_idx + start..self.base_idx + end])
    }

    /// Bump-allocate `len` elements upward in the persistent arena aligned to
    /// power-of-two `align_bytes`. Returns `None` if `align_bytes` is invalid,
    /// unsatisfiable, or would collide with the stack cursor.
    pub fn alloc_arena_aligned(&mut self, len: usize, align_bytes: usize) -> Option<&mut [T]> {
        if !align_bytes.is_power_of_two() {
            return None;
        }
        if self.capacity == 0 {
            return if len == 0 {
                Some(&mut self.storage[..0])
            } else {
                None
            };
        }
        let start = align_up_elem(self.base_addr(), size_of::<T>(), self.parena, align_bytes)?;
        let end = start.checked_add(len)?;
        if end > self.pstack {
            return None;
        }
        self.parena = end;
        self.record_high_water();
        Some(&mut self.storage[self.base_idx + start..self.base_idx + end])
    }

    /// Bump-allocate `len` elements upward in the persistent arena and fill
    /// every slot with `T::default()`.
    pub fn alloc_arena_zeroed(&mut self, len: usize) -> Option<&mut [T]>
    where
        T: Default,
    {
        let slice = self.alloc_arena(len)?;
        for slot in slice.iter_mut() {
            *slot = T::default();
        }
        Some(slice)
    }

    /// Open a safe RAII downward stack frame. Dropping the returned
    /// [`StackMark`] automatically restores `pstack` to its saved position and
    /// asserts LIFO nesting order in debug builds.
    pub fn mark_stack(&mut self) -> StackMark<'_, T> {
        let saved_pstack = self.pstack;
        self.mark_depth += 1;
        let expected_depth = self.mark_depth;
        StackMark {
            arena: self,
            saved_pstack,
            expected_depth,
        }
    }

    /// Open a scoped downward stack frame allowing **multiple simultaneously
    /// live** disjoint `&mut [T]` slices (`for<'s>` prevents escape at compile
    /// time). All stack allocations made inside `f` are reclaimed automatically
    /// on return or unwind, while high-water telemetry is preserved.
    pub fn stack_scope<R>(&mut self, f: impl for<'s> FnOnce(&mut StackScope<'s, T>) -> R) -> R {
        self.mark_depth += 1;
        let expected_depth = self.mark_depth;
        let base_addr = self.base_addr();
        let parena = self.parena;
        let initial_stack_used = self.capacity - self.pstack;
        let start = self.base_idx + self.parena;
        let end = self.base_idx + self.pstack;

        struct DepthGuard<'d> {
            depth: &'d mut usize,
            expected: usize,
        }
        impl Drop for DepthGuard<'_> {
            fn drop(&mut self) {
                debug_assert_eq!(
                    *self.depth, self.expected,
                    "DualArena stack_scope exited out of LIFO order"
                );
                *self.depth = self.depth.saturating_sub(1);
            }
        }

        let _guard = DepthGuard {
            depth: &mut self.mark_depth,
            expected: expected_depth,
        };
        let mut scope = StackScope {
            free: &mut self.storage[start..end],
            base_addr,
            parena,
            arena_used_bytes: parena * size_of::<T>(),
            stack_used_elems: initial_stack_used,
            maxuse_stack_bytes: &mut self.maxuse_stack_bytes,
            maxuse_total_bytes: &mut self.maxuse_total_bytes,
        };
        f(&mut scope)
    }

    /// Enter atomic concurrent bump mode (`&AtomicDualScope` is `Send + Sync`).
    ///
    /// Multiple worker threads (e.g. under `std::thread::scope`) may call
    /// [`AtomicDualScope::try_bump_arena`] and [`AtomicDualScope::try_bump_stack`]
    /// concurrently and receive strictly disjoint [`ArenaRegion`] reservations.
    /// On exit (or unwind), updated `(parena, pstack)` cursors and high-water
    /// marks are committed back to `self`.
    pub fn thread_lock<R>(&mut self, f: impl FnOnce(&AtomicDualScope) -> R) -> R {
        self.run_thread_lock(false, f)
    }

    /// Same as [`Self::thread_lock`], except any downward stack bumps made
    /// inside `f` are automatically popped on exit while preserving high-water
    /// `maxuse_stack_bytes` / `maxuse_total_bytes` and any upward persistent
    /// arena bumps.
    pub fn thread_lock_stack<R>(&mut self, f: impl FnOnce(&AtomicDualScope) -> R) -> R {
        self.run_thread_lock(true, f)
    }

    fn run_thread_lock<R>(&mut self, pop_stack: bool, f: impl FnOnce(&AtomicDualScope) -> R) -> R {
        let saved_pstack = self.pstack;
        let state = if self.capacity <= u32::MAX as usize {
            AtomicCursorState::Packed(AtomicU64::new(pack_cursors(self.parena, self.pstack)))
        } else {
            AtomicCursorState::Wide(Mutex::new((self.parena, self.pstack)))
        };
        let scope = AtomicDualScope {
            state,
            base_addr: self.base_addr(),
            elem_size: size_of::<T>(),
            capacity: self.capacity,
            maxuse_arena_bytes: AtomicUsize::new(self.maxuse_arena_bytes),
            maxuse_stack_bytes: AtomicUsize::new(self.maxuse_stack_bytes),
            maxuse_total_bytes: AtomicUsize::new(self.maxuse_total_bytes),
        };

        struct CommitGuard<'a, 's, T> {
            arena: &'a mut DualArena<T>,
            scope: &'s AtomicDualScope,
            saved_pstack: usize,
            pop_stack: bool,
        }
        impl<T> Drop for CommitGuard<'_, '_, T> {
            fn drop(&mut self) {
                let (parena, pstack) = self.scope.load_cursors();
                self.arena.parena = parena;
                self.arena.pstack = if self.pop_stack {
                    self.saved_pstack
                } else {
                    pstack
                };
                self.arena.maxuse_arena_bytes = self
                    .arena
                    .maxuse_arena_bytes
                    .max(self.scope.maxuse_arena_bytes.load(Ordering::Acquire));
                self.arena.maxuse_stack_bytes = self
                    .arena
                    .maxuse_stack_bytes
                    .max(self.scope.maxuse_stack_bytes.load(Ordering::Acquire));
                self.arena.maxuse_total_bytes = self
                    .arena
                    .maxuse_total_bytes
                    .max(self.scope.maxuse_total_bytes.load(Ordering::Acquire));
            }
        }

        let _commit = CommitGuard {
            arena: self,
            scope: &scope,
            saved_pstack,
            pop_stack,
        };
        f(&scope)
    }

    /// Borrow a previously reserved [`ArenaRegion`] immutably if in bounds.
    #[must_use]
    pub fn region(&self, region: ArenaRegion) -> Option<&[T]> {
        let end = region.offset_elems.checked_add(region.len_elems)?;
        if end > self.capacity {
            return None;
        }
        Some(&self.storage[self.base_idx + region.offset_elems..self.base_idx + end])
    }

    /// Borrow a previously reserved [`ArenaRegion`] mutably if in bounds.
    #[must_use]
    pub fn region_mut(&mut self, region: ArenaRegion) -> Option<&mut [T]> {
        let end = region.offset_elems.checked_add(region.len_elems)?;
        if end > self.capacity {
            return None;
        }
        Some(&mut self.storage[self.base_idx + region.offset_elems..self.base_idx + end])
    }

    /// Reset both arena (`parena = 0`) and stack (`pstack = capacity`) cursors
    /// in O(1) without releasing backing storage. High-water marks are retained
    /// for sizing diagnostics; call [`Self::reset_high_water`] to clear them.
    pub fn reset(&mut self) {
        debug_assert_eq!(
            self.mark_depth, 0,
            "DualArena::reset called with active StackMark"
        );
        self.parena = 0;
        self.pstack = self.capacity;
    }

    /// Reset `maxuse_arena_bytes`, `maxuse_stack_bytes`, and
    /// `maxuse_total_bytes` to the current live usage.
    pub fn reset_high_water(&mut self) {
        self.maxuse_arena_bytes = self.arena_used_bytes();
        self.maxuse_stack_bytes = self.stack_used_bytes();
        self.maxuse_total_bytes = self.maxuse_arena_bytes + self.maxuse_stack_bytes;
    }
}

/// RAII downward transient stack frame guard returned by
/// [`DualArena::mark_stack`] or [`StackMark::mark_nested`].
///
/// Automatically restores the saved stack cursor on [`Drop`] and asserts LIFO
/// nesting order in debug builds.
pub struct StackMark<'a, T> {
    arena: &'a mut DualArena<T>,
    saved_pstack: usize,
    expected_depth: usize,
}

impl<T> StackMark<'_, T> {
    /// Allocate `len` elements downward from the transient scratch stack.
    /// Returns `None` on exhaustion without modifying cursors or panicking.
    pub fn alloc_stack(&mut self, len: usize) -> Option<&mut [T]> {
        let new_pstack = self.arena.pstack.checked_sub(len)?;
        if new_pstack < self.arena.parena {
            return None;
        }
        let end = self.arena.pstack;
        self.arena.pstack = new_pstack;
        self.arena.record_high_water();
        Some(&mut self.arena.storage[self.arena.base_idx + new_pstack..self.arena.base_idx + end])
    }

    /// Allocate `len` elements downward from the transient scratch stack
    /// aligned to power-of-two `align_bytes`. Returns `None` if `align_bytes`
    /// is invalid, unsatisfiable, or collides with the persistent arena.
    pub fn alloc_stack_aligned(&mut self, len: usize, align_bytes: usize) -> Option<&mut [T]> {
        if !align_bytes.is_power_of_two() {
            return None;
        }
        if self.arena.capacity == 0 {
            return if len == 0 {
                Some(&mut self.arena.storage[..0])
            } else {
                None
            };
        }
        let raw_start = self.arena.pstack.checked_sub(len)?;
        let aligned_start = align_down_elem(
            self.arena.base_addr(),
            size_of::<T>(),
            raw_start,
            align_bytes,
        )?;
        if aligned_start < self.arena.parena {
            return None;
        }
        let end = aligned_start + len;
        self.arena.pstack = aligned_start;
        self.arena.record_high_water();
        Some(
            &mut self.arena.storage[self.arena.base_idx + aligned_start..self.arena.base_idx + end],
        )
    }

    /// Open a nested child RAII stack frame (reclaimed before this parent frame).
    pub fn mark_nested(&mut self) -> StackMark<'_, T> {
        self.arena.mark_stack()
    }

    /// Open a scoped sub-frame yielding multiple simultaneously live disjoint
    /// stack slices.
    pub fn stack_scope<R>(&mut self, f: impl for<'s> FnOnce(&mut StackScope<'s, T>) -> R) -> R {
        self.arena.stack_scope(f)
    }

    /// Current total stack usage in bytes across this frame and outer frames.
    #[must_use]
    pub const fn stack_used_bytes(&self) -> usize {
        self.arena.stack_used_bytes()
    }

    /// Remaining free bytes between persistent arena and transient stack.
    #[must_use]
    pub const fn free_bytes(&self) -> usize {
        self.arena.free_bytes()
    }

    /// Nesting depth of this mark (`1` for outermost).
    #[must_use]
    pub const fn depth(&self) -> usize {
        self.expected_depth
    }
}

impl<T> Drop for StackMark<'_, T> {
    fn drop(&mut self) {
        debug_assert_eq!(
            self.arena.mark_depth, self.expected_depth,
            "DualArena StackMark popped out of LIFO order"
        );
        self.arena.mark_depth = self.arena.mark_depth.saturating_sub(1);
        self.arena.pstack = self.saved_pstack;
    }
}

/// Scoped downward transient scratch allocator yielding multiple simultaneously
/// live disjoint `&'s mut [T]` slices inside [`DualArena::stack_scope`].
pub struct StackScope<'s, T> {
    free: &'s mut [T],
    base_addr: usize,
    parena: usize,
    arena_used_bytes: usize,
    stack_used_elems: usize,
    maxuse_stack_bytes: &'s mut usize,
    maxuse_total_bytes: &'s mut usize,
}

impl<'s, T> StackScope<'s, T> {
    fn record(&mut self) {
        let stack_b = self.stack_used_elems * size_of::<T>();
        let total_b = self.arena_used_bytes + stack_b;
        if stack_b > *self.maxuse_stack_bytes {
            *self.maxuse_stack_bytes = stack_b;
        }
        if total_b > *self.maxuse_total_bytes {
            *self.maxuse_total_bytes = total_b;
        }
    }

    /// Allocate `len` elements downward; the returned slice may coexist with
    /// subsequent allocations from the same [`StackScope`].
    pub fn alloc_stack(&mut self, len: usize) -> Option<&'s mut [T]> {
        let split = self.free.len().checked_sub(len)?;
        let window = core::mem::take(&mut self.free);
        let (rest, slot) = window.split_at_mut(split);
        self.free = rest;
        self.stack_used_elems += len;
        self.record();
        Some(slot)
    }

    /// Allocate `len` elements downward aligned to power-of-two `align_bytes`.
    pub fn alloc_stack_aligned(&mut self, len: usize, align_bytes: usize) -> Option<&'s mut [T]> {
        if !align_bytes.is_power_of_two() {
            return None;
        }
        let end = self.free.len();
        if end == 0 && self.base_addr == 0 {
            return if len == 0 {
                Some(core::mem::take(&mut self.free))
            } else {
                None
            };
        }
        let raw_local = end.checked_sub(len)?;
        let raw_global = self.parena + raw_local;
        let aligned_global =
            align_down_elem(self.base_addr, size_of::<T>(), raw_global, align_bytes)?;
        let aligned_local = aligned_global.checked_sub(self.parena)?;
        let window = core::mem::take(&mut self.free);
        let (rest, tail) = window.split_at_mut(aligned_local);
        let (slot, _pad) = tail.split_at_mut(len);
        self.free = rest;
        self.stack_used_elems += end - aligned_local;
        self.record();
        Some(slot)
    }

    /// Remaining free elements inside this scope.
    #[must_use]
    pub const fn free_elems(&self) -> usize {
        self.free.len()
    }

    /// Remaining free bytes inside this scope.
    #[must_use]
    pub const fn free_bytes(&self) -> usize {
        self.free.len() * size_of::<T>()
    }
}

#[inline]
const fn pack_cursors(parena: usize, pstack: usize) -> u64 {
    ((parena as u64) << 32) | (pstack as u32 as u64)
}

#[inline]
const fn unpack_cursors(packed: u64) -> (usize, usize) {
    ((packed >> 32) as usize, (packed & 0xFFFF_FFFF) as usize)
}

enum AtomicCursorState {
    Packed(AtomicU64),
    Wide(Mutex<(usize, usize)>),
}

/// Thread-safe lock-free (for `capacity <= u32::MAX`) concurrent bump scope
/// exposed by [`DualArena::thread_lock`] and [`DualArena::thread_lock_stack`].
pub struct AtomicDualScope {
    state: AtomicCursorState,
    base_addr: usize,
    elem_size: usize,
    capacity: usize,
    maxuse_arena_bytes: AtomicUsize,
    maxuse_stack_bytes: AtomicUsize,
    maxuse_total_bytes: AtomicUsize,
}

impl AtomicDualScope {
    fn load_cursors(&self) -> (usize, usize) {
        match &self.state {
            AtomicCursorState::Packed(atom) => unpack_cursors(atom.load(Ordering::Acquire)),
            AtomicCursorState::Wide(lock) => *lock.lock().unwrap_or_else(|e| e.into_inner()),
        }
    }

    fn record_high_water(&self, parena: usize, pstack: usize) {
        let arena_b = parena * self.elem_size;
        let stack_b = (self.capacity - pstack) * self.elem_size;
        let total_b = arena_b + stack_b;
        self.maxuse_arena_bytes.fetch_max(arena_b, Ordering::AcqRel);
        self.maxuse_stack_bytes.fetch_max(stack_b, Ordering::AcqRel);
        self.maxuse_total_bytes.fetch_max(total_b, Ordering::AcqRel);
    }

    fn make_region(&self, offset_elems: usize, len_elems: usize) -> ArenaRegion {
        let byte_offset = offset_elems * self.elem_size;
        let byte_len = len_elems * self.elem_size;
        ArenaRegion {
            offset_elems,
            len_elems,
            byte_offset,
            byte_len,
            addr: self.base_addr + byte_offset,
        }
    }

    /// Atomically reserve `len_elems` upward in the persistent arena.
    /// Returns `None` on exhaustion without advancing either cursor.
    pub fn try_bump_arena(&self, len_elems: usize) -> Option<ArenaRegion> {
        self.try_bump_arena_aligned(len_elems, 1)
    }

    /// Atomically reserve `len_elems` upward in the persistent arena aligned
    /// to power-of-two `align_bytes`.
    pub fn try_bump_arena_aligned(
        &self,
        len_elems: usize,
        align_bytes: usize,
    ) -> Option<ArenaRegion> {
        if !align_bytes.is_power_of_two() {
            return None;
        }
        if self.capacity == 0 {
            return (len_elems == 0).then(|| self.make_region(0, 0));
        }
        let step = |parena: usize, pstack: usize| -> Option<(usize, usize, usize)> {
            let start = if align_bytes <= 1 {
                parena
            } else {
                align_up_elem(self.base_addr, self.elem_size, parena, align_bytes)?
            };
            let new_parena = start.checked_add(len_elems)?;
            if new_parena > pstack {
                return None;
            }
            Some((start, new_parena, pstack))
        };
        let (start, new_parena, pstack) = match &self.state {
            AtomicCursorState::Packed(atom) => {
                let mut cur = atom.load(Ordering::Acquire);
                loop {
                    let (parena, pstack) = unpack_cursors(cur);
                    let (start, new_parena, pstack) = step(parena, pstack)?;
                    let next = pack_cursors(new_parena, pstack);
                    match atom.compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
                    {
                        Ok(_) => break (start, new_parena, pstack),
                        Err(actual) => cur = actual,
                    }
                }
            }
            AtomicCursorState::Wide(lock) => {
                let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                let (start, new_parena, pstack) = step(guard.0, guard.1)?;
                guard.0 = new_parena;
                (start, new_parena, pstack)
            }
        };
        self.record_high_water(new_parena, pstack);
        Some(self.make_region(start, len_elems))
    }

    /// Atomically reserve `len_elems` downward from the transient stack.
    /// Returns `None` on exhaustion without modifying either cursor.
    pub fn try_bump_stack(&self, len_elems: usize) -> Option<ArenaRegion> {
        self.try_bump_stack_aligned(len_elems, 1)
    }

    /// Atomically reserve `len_elems` downward from the transient stack aligned
    /// to power-of-two `align_bytes`.
    pub fn try_bump_stack_aligned(
        &self,
        len_elems: usize,
        align_bytes: usize,
    ) -> Option<ArenaRegion> {
        if !align_bytes.is_power_of_two() {
            return None;
        }
        if self.capacity == 0 {
            return (len_elems == 0).then(|| self.make_region(0, 0));
        }
        let step = |parena: usize, pstack: usize| -> Option<(usize, usize)> {
            let raw_start = pstack.checked_sub(len_elems)?;
            let start = if align_bytes <= 1 {
                raw_start
            } else {
                align_down_elem(self.base_addr, self.elem_size, raw_start, align_bytes)?
            };
            if start < parena {
                return None;
            }
            Some((parena, start))
        };
        let (parena, new_pstack) = match &self.state {
            AtomicCursorState::Packed(atom) => {
                let mut cur = atom.load(Ordering::Acquire);
                loop {
                    let (parena, pstack) = unpack_cursors(cur);
                    let (parena, new_pstack) = step(parena, pstack)?;
                    let next = pack_cursors(parena, new_pstack);
                    match atom.compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
                    {
                        Ok(_) => break (parena, new_pstack),
                        Err(actual) => cur = actual,
                    }
                }
            }
            AtomicCursorState::Wide(lock) => {
                let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                let (parena, new_pstack) = step(guard.0, guard.1)?;
                guard.1 = new_pstack;
                (parena, new_pstack)
            }
        };
        self.record_high_water(parena, new_pstack);
        Some(self.make_region(new_pstack, len_elems))
    }

    /// Snapshot of persistent arena bytes currently reserved.
    #[must_use]
    pub fn arena_used_bytes(&self) -> usize {
        self.load_cursors().0 * self.elem_size
    }

    /// Snapshot of transient stack bytes currently reserved.
    #[must_use]
    pub fn stack_used_bytes(&self) -> usize {
        (self.capacity - self.load_cursors().1) * self.elem_size
    }

    /// Snapshot of remaining free bytes.
    #[must_use]
    pub fn free_bytes(&self) -> usize {
        let (parena, pstack) = self.load_cursors();
        (pstack - parena) * self.elem_size
    }

    /// Peak persistent arena bytes observed so far.
    #[must_use]
    pub fn maxuse_arena_bytes(&self) -> usize {
        self.maxuse_arena_bytes.load(Ordering::Acquire)
    }

    /// Peak transient stack bytes observed so far.
    #[must_use]
    pub fn maxuse_stack_bytes(&self) -> usize {
        self.maxuse_stack_bytes.load(Ordering::Acquire)
    }

    /// Peak combined `(arena + stack)` bytes observed so far.
    #[must_use]
    pub fn maxuse_total_bytes(&self) -> usize {
        self.maxuse_total_bytes.load(Ordering::Acquire)
    }
}
