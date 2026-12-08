//! Frequency-independent triangle moments in canonical upper-triangle order.

use super::{Facet, HelmholtzError, Pair, bad, frequencies, pair, poll, zeroed};
use crate::helmholtz::dense_workers;

type PairTerms = (Pair, [f64; 3], [f64; 3]);

pub(super) fn assemble(
    facets: &[Facet],
    vertices: usize,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<(Vec<Pair>, Vec<f64>), HelmholtzError> {
    let panels = facets.len();
    let mut pairs = Vec::new();
    pairs
        .try_reserve_exact(panels * (panels + 1) / 2)
        .map_err(|_| HelmholtzError::AllocationFailed {
            what: "reciprocal static triangle pairs",
        })?;
    let mut k0 = zeroed(panels * vertices, 0.0)?;
    let workers = if cfg!(target_arch = "wasm32") {
        1
    } else {
        dense_workers().min(panels).min(32)
    };
    if workers == 1 {
        for i in 0..panels {
            let updates = (i..panels).map(|j| {
                poll(cancelled)?;
                integrate(&facets[i], &facets[j], i == j)
            });
            append_row(facets, vertices, i, &mut pairs, &mut k0, updates)?;
        }
        return Ok((pairs, k0));
    }

    // Workers integrate independent pairs. Only one row per worker is held
    // at a time. Both the diagonal mass subtraction and the shared-vertex
    // additions are committed in the original order.
    for first in (0..panels).step_by(workers) {
        let count = (panels - first).min(workers);
        let integrate_row = |row, cancelled: &mut dyn FnMut() -> bool| {
            let i = first + row;
            let mut updates = Vec::new();
            updates.try_reserve_exact(panels - i).map_err(|_| {
                HelmholtzError::AllocationFailed {
                    what: "reciprocal static pair row",
                }
            })?;
            for j in i..panels {
                if cancelled() {
                    return Err(HelmholtzError::Cancelled);
                }
                updates.push(integrate(&facets[i], &facets[j], i == j)?);
            }
            Ok(updates)
        };
        let rows = frequencies::on_ordered_workers(count, count, cancelled, &integrate_row)?;
        for (row, updates) in rows.into_iter().enumerate() {
            poll(cancelled)?;
            append_row(
                facets,
                vertices,
                first + row,
                &mut pairs,
                &mut k0,
                updates?.into_iter().map(Ok),
            )?;
        }
    }
    Ok((pairs, k0))
}

fn integrate(a: &Facet, b: &Facet, same: bool) -> Result<PairTerms, HelmholtzError> {
    let (pair, forward, back) = pair(a, b, same);
    if !pair.single.is_finite()
        || pair
            .shape
            .iter()
            .flatten()
            .chain(&forward)
            .chain(&back)
            .any(|v| !v.is_finite())
    {
        return Err(bad("nonfinite reciprocal static triangle moments"));
    }
    Ok((pair, forward, back))
}

fn append_row(
    facets: &[Facet],
    vertices: usize,
    i: usize,
    pairs: &mut Vec<Pair>,
    k0: &mut [f64],
    updates: impl IntoIterator<Item = Result<PairTerms, HelmholtzError>>,
) -> Result<(), HelmholtzError> {
    for a in facets[i].ids {
        k0[i * vertices + a] -= facets[i].area / 6.0;
    }
    for (j, update) in (i..facets.len()).zip(updates) {
        let (pair, forward, back) = update?;
        for a in 0..3 {
            k0[i * vertices + facets[j].ids[a]] += forward[a];
            if i != j {
                k0[j * vertices + facets[i].ids[a]] += back[a];
            }
        }
        pairs.push(pair);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::{Budget, Prepared, ReciprocalPreparation, SpherePanels};
    use super::*;
    use crate::helmholtz::with_dense_workers;

    #[test]
    fn parallel_static_moments_match_streamed_cache_after_cancellation() {
        let surface = SpherePanels::icosphere(1.0, 1).unwrap();
        let budget = Budget {
            maximum_unknowns: 256,
            maximum_cache_bytes: 32 << 20,
            maximum_work: 200_000_000_000,
            angular_refinement: 0,
        };
        let serial =
            with_dense_workers(1, || Prepared::new(&surface, 0.8, budget, || false)).unwrap();
        let admitted = ReciprocalPreparation::admit(&surface, 0.8, budget, || false).unwrap();
        let mut polls = 0;
        let cancelled = with_dense_workers(3, || {
            admitted.build(|| {
                polls += 1;
                polls == 6
            })
        });
        assert!(matches!(cancelled, Err(HelmholtzError::Cancelled)));
        let parallel =
            with_dense_workers(3, || Prepared::new(&surface, 0.8, budget, || false)).unwrap();
        assert_eq!(serial.cache_bytes(), parallel.cache_bytes());
        assert_eq!(serial.pairs.len(), parallel.pairs.len());
        for (a, b) in serial.pairs.iter().zip(&parallel.pairs) {
            assert_eq!(a.single.to_bits(), b.single.to_bits());
            assert_eq!(
                a.shape.map(|row| row.map(f64::to_bits)),
                b.shape.map(|row| row.map(f64::to_bits))
            );
        }
        assert!(
            serial
                .k0
                .iter()
                .map(|x| x.to_bits())
                .eq(parallel.k0.iter().map(|x| x.to_bits()))
        );
    }
}
