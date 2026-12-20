//! Frequency-local POD for broadband soundboard preparation.
//!
//! The columns are supported on disjoint octave intervals of the physical FE
//! spectrum. Reserving a direction in each driven octave prevents all of the
//! available playback coordinates from being spent on the lower resonances.
use std::ops::Range;

/// Octaves descend from the highest source eigenfrequency. Squared angular
/// frequency changes by a factor of four per octave. Equal poles stay together.
pub(super) fn octave_blocks(lambda: &[f64], keep: usize) -> Vec<Range<usize>> {
    let mut end = lambda.len();
    let mut blocks = Vec::new();
    let mut edge = lambda.last().copied().unwrap_or(0.0) * 0.25;
    while end > keep {
        let start = keep + lambda[keep..end].partition_point(|&value| value <= edge);
        if start < end {
            blocks.push(start..end);
            end = start;
        }
        edge *= 0.25;
    }
    blocks.reverse();
    blocks
}

/// Work coefficients match the full POD bound. Restricting each covariance
/// to a single frequency range drops off-block quadratic and cubic work.
pub(super) fn covariance_work(blocks: &[Range<usize>], snapshots: f64) -> f64 {
    blocks.iter().map(|block| {
        let t = block.len() as f64;
        snapshots * t * t + 40.0 * t * t * t
    }).sum()
}

struct Direction {
    block: usize,
    energy: f64,
    shape: Vec<f64>,
}

/// Each input snapshot has already been normalized in the full mass norm.
/// A mono- or stereo-specific arbitrary gain never enters the structural basis.
pub(super) fn columns(
    n: usize,
    blocks: &[Range<usize>],
    snapshots: &[Vec<f64>],
    budget: usize,
) -> Result<Vec<Vec<f64>>, String> {
    let mut directions = Vec::new();
    for (block, range) in blocks.iter().enumerate() {
        let size = range.len();
        let mut gram = vec![0.0; size * size];
        for snapshot in snapshots {
            let v = &snapshot[range.clone()];
            for (i, &a) in v.iter().enumerate() {
                for (j, &b) in v[..=i].iter().enumerate() {
                    gram[i * size + j] += a * b;
                }
            }
        }
        let mut identity = vec![0.0; size * size];
        for i in 0..size {
            identity[i * size + i] = 1.0;
            for j in 0..i {
                gram[j * size + i] = gram[i * size + j];
            }
        }
        if (0..size).all(|i| gram[i * size + i] == 0.0) {
            continue;
        }
        let pairs = fs_modal::eigh_gen_dense(&gram, &identity, size)
            .map_err(|e| format!("octave POD covariance eigensolve: {e}"))?;
        for pair in pairs.into_iter().rev().take(budget.max(1)) {
            directions.push(Direction { block, energy: pair.lambda, shape: pair.phi });
        }
    }
    directions.sort_by(|a, b| b.energy.total_cmp(&a.energy));
    let floor = directions.first().map_or(0.0, |d| d.energy * 64.0 * f64::EPSILON * n as f64);
    directions.retain(|d| d.energy > floor);
    let mut represented = vec![false; blocks.len()];
    let mut selected = vec![false; directions.len()];
    let mut count = 0;
    for (i, direction) in directions.iter().enumerate() {
        if !represented[direction.block] {
            represented[direction.block] = true;
            selected[i] = true;
            count += 1;
        }
    }
    if count > budget {
        return Err(format!("octave POD needs at least {count} unprotected coordinates for driven octaves, got {budget}"));
    }
    for use_direction in &mut selected {
        if count == budget { break; }
        if !*use_direction {
            *use_direction = true;
            count += 1;
        }
    }
    let mut columns = Vec::with_capacity(count);
    for (direction, take) in directions.into_iter().zip(selected) {
        if take {
            let mut column = vec![0.0; n];
            column[blocks[direction.block].clone()].copy_from_slice(&direction.shape);
            columns.push(column);
        }
    }
    Ok(columns)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_a_weak_high_octave_even_when_two_low_directions_dominate() {
        let lambda = [1.0, 2.0, 3.0, 65.0];
        let blocks = octave_blocks(&lambda, 1);
        assert_eq!(blocks, [1..3, 3..4]);
        let snapshots = vec![vec![0., 1., 0., 0.], vec![0., 0., 1., 0.], vec![0., 0., 0., 0.01]];
        assert!(covariance_work(&blocks, 3.) < covariance_work(&[1..4], 3.));
        let result = columns(4, &blocks, &snapshots, 2).unwrap();
        assert_eq!(result.len(), 2);
        assert!(result.iter().any(|v| (v[3].abs() - 1.).abs() < 1e-12));
        assert!(result.iter().all(|v| v[0] == 0.));
        assert!(columns(4, &blocks, &snapshots, 1).is_err());
    }

    #[test]
    fn silent_octaves_use_no_coordinates_and_equal_poles_stay_together() {
        let lambda = [1., 4., 4., 16., 16.];
        let blocks = octave_blocks(&lambda, 0);
        assert_eq!(blocks, [0..1, 1..3, 3..5]);
        let result = columns(5, &blocks, &[vec![0., 0., 0., 1., 0.]], 1).unwrap();
        assert_eq!(result.len(), 1);
        assert!((result[0][3].abs() - 1.).abs() < 1e-12);
    }
}
