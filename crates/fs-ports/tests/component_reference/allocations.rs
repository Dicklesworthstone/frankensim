//! Test-binary allocation counter for the Component conformance kit.
//! Only allocations by the thread running the measured call contribute.

use std::alloc::{GlobalAlloc, Layout, System as SysAlloc};
use std::cell::Cell;

struct CountingAlloc;

thread_local! {
    static COUNTING_ENABLED: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

fn record_alloc() {
    if COUNTING_ENABLED.try_with(Cell::get).unwrap_or(false) {
        let _ = ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

// SAFETY: every operation passes its original pointer, layout and size
// directly to System. The counter uses only non-allocating thread locals.
#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_alloc();
        unsafe { SysAlloc.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_alloc();
        unsafe { SysAlloc.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_alloc();
        unsafe { SysAlloc.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { SysAlloc.dealloc(ptr, layout) }
    }
}

pub(super) fn allocations_of<F: FnOnce()>(f: F) -> usize {
    ALLOC_COUNT.with(|c| c.set(0));
    COUNTING_ENABLED.with(|t| t.set(true));
    f();
    COUNTING_ENABLED.with(|t| t.set(false));
    ALLOC_COUNT.with(Cell::get)
}
