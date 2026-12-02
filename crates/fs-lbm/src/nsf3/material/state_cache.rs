//! Bounded exact reuse for numerical gas-state queries from one source owner.

use std::{
    fmt,
    sync::{Arc, Mutex},
};

use fs_material::gas::GasState;

const SLOTS: usize = 256;

#[derive(Clone, Copy)]
struct Entry {
    coordinates: [u64; 2],
    state: GasState,
}

/// Clones of the same immutable gas source share the cache. Source receipts
/// still use the full evaluator. Entries contain only successful numerical
/// results and require both requested coordinate bit patterns to match.
#[derive(Clone)]
pub(super) struct GasStateCache(Arc<Mutex<Box<[Option<Entry>]>>>);

impl Default for GasStateCache {
    fn default() -> Self {
        Self(Arc::new(Mutex::new(vec![None; SLOTS].into_boxed_slice())))
    }
}

impl fmt::Debug for GasStateCache {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GasStateCache")
            .finish_non_exhaustive()
    }
}

fn slot([temperature, pressure]: [u64; 2]) -> usize {
    let combined = temperature ^ pressure.rotate_left(32);
    let mixed = (combined ^ (combined >> 32)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    ((mixed ^ (mixed >> 29)) as usize) & (SLOTS - 1)
}

impl GasStateCache {
    pub(super) fn resolve<E>(
        &self,
        temperature: f64,
        pressure: f64,
        evaluate: impl FnOnce() -> Result<GasState, E>,
    ) -> Result<GasState, E> {
        let coordinates = [temperature.to_bits(), pressure.to_bits()];
        let index = slot(coordinates);
        if let Ok(entries) = self.0.try_lock()
            && let Some(entry) = entries[index]
            && entry.coordinates == coordinates
        {
            return Ok(entry.state);
        }

        let state = evaluate()?;
        if let Ok(mut entries) = self.0.try_lock() {
            entries[index] = Some(Entry { coordinates, state });
        }
        Ok(state)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_material::gas::GasSpec;

    #[test]
    fn matches_both_coordinate_bits_and_rechecks_after_eviction() {
        let cache = GasStateCache::default();
        let source = GasSpec::dry_air_ussa1976();
        let pressure: f64 = 95_000.0;
        let temperature: f64 = 300.0;
        let index = slot([temperature.to_bits(), pressure.to_bits()]);
        let collision = (1..4096)
            .map(|offset| f64::from_bits(temperature.to_bits() + offset))
            .find(|other| slot([other.to_bits(), pressure.to_bits()]) == index)
            .expect("a colliding valid temperature");
        let resolve = |temperature, pressure| {
            let expected = GasState::try_new(&source, temperature, pressure).unwrap();
            let observed = cache
                .resolve(temperature, pressure, || {
                    GasState::try_new(&source, temperature, pressure)
                })
                .unwrap();
            assert_eq!(observed, expected);
            observed
        };
        let expected = resolve(temperature, pressure);
        assert_eq!(
            cache
                .clone()
                .resolve::<()>(temperature, pressure, || panic!("warm hit")),
            Ok(expected)
        );
        assert_ne!(resolve(collision, pressure), expected);
        assert_eq!(resolve(temperature, pressure), expected);
        assert_ne!(resolve(temperature, pressure.next_up()), expected);
    }

    #[test]
    fn refusals_and_lock_contention_follow_the_original_evaluator() {
        let cache = GasStateCache::default();
        let source = GasSpec::dry_air_ussa1976();
        let expected = GasState::try_new(&source, 300.0, 95_000.0).unwrap();
        assert!(
            cache
                .resolve(300.0, 95_000.0, || Err::<GasState, _>("refused"))
                .is_err()
        );
        let entries = cache.0.lock().unwrap();
        assert_eq!(
            cache.resolve::<()>(300.0, 95_000.0, || Ok(expected)),
            Ok(expected)
        );
        assert!(entries.iter().all(Option::is_none));
    }
}
