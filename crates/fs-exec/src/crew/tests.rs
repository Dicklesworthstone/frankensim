//! Unit tests for the crew, kept outside the registered capsule (`crew.rs`)
//! so the capsule holds only the facade and its one lifetime erasure.
use super::*;
use asupersync::cx::cap;
use std::sync::atomic::{AtomicU64, Ordering};

fn crewed<R>(workers: usize, f: impl FnOnce(&Crew<cap::All>) -> R) -> R {
    let crew: Crew<cap::All> = Crew::new(workers);
    std::thread::scope(|s| {
        let _guard = CrewShutdown(&crew);
        for w in 0..workers {
            let crew = &crew;
            s.spawn(move || crew.park_loop(w, None));
        }
        f(&crew)
    })
}

#[test]
fn every_worker_runs_each_dispatched_job_and_borrows_locals() {
    crewed(4, |crew| {
        let hits: Vec<AtomicU64> = (0..4).map(|_| AtomicU64::new(0)).collect();
        for round in 1..=3u64 {
            crew.dispatch(&|w, _cpu| {
                hits[w].fetch_add(round, Ordering::Relaxed);
            });
            for h in &hits {
                assert_eq!(h.load(Ordering::Relaxed), round * (round + 1) / 2);
            }
        }
    });
}

#[test]
fn job_panic_is_captured_and_the_latch_still_completes() {
    crewed(3, |crew| {
        let refusal = crew.dispatch(&|w, _cpu| {
            assert!(w != 1, "crew invariant probe");
        });
        let (worker, message) = refusal.expect("panic captured");
        assert_eq!(worker, 1);
        assert!(message.contains("crew invariant probe"), "{message}");
        // The crew survives an invariant panic: next dispatch is clean.
        assert!(crew.dispatch(&|_w, _cpu| {}).is_none());
    });
}

#[test]
fn unwinding_through_the_owner_scope_releases_parked_workers() {
    let outcome = std::panic::catch_unwind(|| {
        crewed(2, |crew| {
            crew.dispatch(&|_w, _cpu| {});
            panic!("owner body unwinds mid-session");
        })
    });
    // The proof is termination: CrewShutdown released the parked
    // workers during unwind, so the scope joined instead of hanging.
    assert!(outcome.is_err(), "the owner panic propagates");
}

#[test]
fn shutdown_is_idempotent_and_workers_exit_cleanly() {
    crewed(2, |crew| {
        crew.dispatch(&|_w, _cpu| {});
        crew.shutdown();
        crew.shutdown();
    });
}
