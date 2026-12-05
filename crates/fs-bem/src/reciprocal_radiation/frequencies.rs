use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::sync::mpsc::{RecvTimeoutError, channel};
use std::time::Duration;

use crate::helmholtz::{HelmholtzError, dense_workers, with_dense_workers};

/// Keep the blocked LU path available when a large reciprocal sweep would
/// otherwise give each frequency one worker. The threshold is the smallest
/// native matrix with a measured gain from four workers per solve.
pub(crate) fn reciprocal_frequency_workers(unknowns: usize, frequencies: usize) -> usize {
    const BLOCKED_SWEEP_MIN_UNKNOWNS: usize = 3_818;
    const WORKERS_PER_LARGE_FACTOR: usize = 4;

    let workers = dense_workers();
    let concurrent = workers.min(frequencies);
    if unknowns >= BLOCKED_SWEEP_MIN_UNKNOWNS && concurrent > 1 && workers / concurrent == 1 {
        (workers / WORKERS_PER_LARGE_FACTOR).max(1)
    } else {
        concurrent
    }
}

/// Solve on scoped workers and return outcomes in frequency order through
/// the first failure. Higher frequencies can stop at that failure while
/// earlier ones finish. The caller monitors cancellation and drains the workers.
pub(crate) fn on_frequency_workers<T: Send, E: From<HelmholtzError> + Send>(
    omegas: &[f64],
    workers: usize,
    cancelled: &mut impl FnMut() -> bool,
    solve: &(impl Fn(usize, f64, &mut dyn FnMut() -> bool) -> Result<T, E> + Sync),
) -> Result<Vec<Result<T, E>>, E> {
    on_ordered_workers(omegas.len(), workers, cancelled, &|index, cancelled| {
        solve(index, omegas[index], cancelled)
    })
}

/// Compute independent jobs on scoped workers and return in index order
/// through the first failure.
pub(super) fn on_ordered_workers<T: Send, E: From<HelmholtzError> + Send>(
    count: usize,
    workers: usize,
    cancelled: &mut impl FnMut() -> bool,
    solve: &(impl Fn(usize, &mut dyn FnMut() -> bool) -> Result<T, E> + Sync),
) -> Result<Vec<Result<T, E>>, E> {
    let next = AtomicUsize::new(0);
    let first_failure = AtomicUsize::new(usize::MAX);
    let stop = AtomicBool::new(false);
    let (next, first_failure, stop) = (&next, &first_failure, &stop);
    let inner_workers = dense_workers() / workers;
    let mut outcomes: Vec<Option<Result<T, E>>> = (0..count).map(|_| None).collect();
    std::thread::scope(|scope| {
        // The channel disconnects once all workers finish.
        let (running, finished) = channel::<()>();
        let handles: Vec<_> = (0..workers)
            .map(|_| {
                let running = running.clone();
                scope.spawn(move || {
                    let _running = running;
                    let mut mine = Vec::new();
                    loop {
                        let index = next.fetch_add(1, Relaxed);
                        if index >= count || index > first_failure.load(Relaxed) {
                            break mine;
                        }
                        let outcome = with_dense_workers(inner_workers, || {
                            solve(index, &mut || {
                                stop.load(Relaxed) || index > first_failure.load(Relaxed)
                            })
                        });
                        if outcome.is_err() {
                            first_failure.fetch_min(index, Relaxed);
                        }
                        mine.push((index, outcome));
                    }
                })
            })
            .collect();
        drop(running);
        loop {
            if !stop.load(Relaxed) && cancelled() {
                stop.store(true, Relaxed);
            }
            if let Err(RecvTimeoutError::Disconnected) =
                finished.recv_timeout(Duration::from_millis(20))
            {
                break;
            }
        }
        for handle in handles {
            let mine = handle
                .join()
                .unwrap_or_else(|panic| std::panic::resume_unwind(panic));
            for (index, outcome) in mine {
                outcomes[index] = Some(outcome);
            }
        }
    });
    if stop.load(Relaxed) {
        return Err(HelmholtzError::Cancelled.into());
    }
    let mut ordered = Vec::with_capacity(count);
    for outcome in outcomes {
        let outcome = outcome.expect("every job below the first failure ran");
        let failed = outcome.is_err();
        ordered.push(outcome);
        if failed {
            break;
        }
    }
    Ok(ordered)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn large_frequency_sweeps_keep_workers_for_blocked_lu() {
        assert_eq!(reciprocal_frequency_workers(7_994, 5), 1);
        with_dense_workers(4, || {
            assert_eq!(reciprocal_frequency_workers(3_817, 3), 3);
            assert_eq!(reciprocal_frequency_workers(3_818, 1), 1);
            assert_eq!(reciprocal_frequency_workers(3_818, 2), 2);
            assert_eq!(reciprocal_frequency_workers(3_818, 3), 1);
            assert_eq!(reciprocal_frequency_workers(7_994, 5), 1);
        });
        with_dense_workers(8, || {
            assert_eq!(reciprocal_frequency_workers(7_994, 3), 3);
            assert_eq!(reciprocal_frequency_workers(7_994, 5), 2);
        });
    }
}
