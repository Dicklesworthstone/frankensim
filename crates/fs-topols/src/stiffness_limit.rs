//! A displacement field that shows how stiff any layout could be.
//!
//! For every layout `Ω` of area at most `A`, and every displacement `u` that
//! vanishes on the clamp, minimum potential energy gives
//! `C(Ω) >= 2 L(u) - ∫_Ω e(u)`, where `L` is the work of the load and `e` the
//! stress times strain of solid material. `Ω` is unknown, but whatever it is,
//! `∫_Ω e(u) <= m A + ∫_square max(e(u) - m, 0)` for any `m >= 0`. Scaling `u`
//! to its best size leaves
//!
//! `C(Ω) >= L(u)² / (m A + ∫_square max(e(u) - m, 0))`.
//!
//! The right-hand side holds for ANY `u` and `m`, so neither has to be trusted:
//! `fs-checker` recomputes it with outward rounding. This module only supplies
//! good ones. It solves a plate whose thickness may vary from cell to cell, with
//! the same total material. That problem is convex, and its displacement makes
//! the limit nearly as high as the plate's own compliance.

use crate::optimize::{
    Cantilever, OptimizeSettings, cantilever_support, invalid_input,
    validated_plane_strain_material,
};
use fs_cutfem::{CutFemError, EdgeBand};
use fs_sparse::Coo;
use fs_sparse::direct::{DirectOrdering, LdltOptions, SymbolicLdlt};

/// Thickness updates. The limit moves by about 0.2 % between 15 and 60.
const UPDATES: usize = 15;
/// Thinnest cell, as a fraction of solid; it keeps every solve well posed.
const THINNEST: f64 = 1e-3;

/// A displacement and threshold for the limit above.
#[derive(Debug, Clone)]
pub struct LimitField {
    /// Cells per side of the lattice the displacement lives on.
    pub cells: usize,
    /// Nodal displacement in metres, row by row from the bottom, x fastest;
    /// exactly zero on the clamped left edge and bilinear in every cell.
    pub displacement: Vec<[f64; 2]>,
    /// The threshold `m`, in the units of stress.
    pub threshold: f64,
}

/// Solve the variable-thickness plate that has the clamp, load and material of
/// `fixture` and `settings` and the total material `area` (of the unit square).
///
/// # Errors
/// Refuses an invalid fixture or material, a level outside `1..=8`, an area
/// outside `(0, 1]`, and a failed factorization.
pub fn limit_field(
    fixture: Cantilever,
    settings: OptimizeSettings,
    area: f64,
) -> Result<LimitField, CutFemError> {
    let support = cantilever_support(fixture)?;
    let (_, lambda, mu) = validated_plane_strain_material(settings)?;
    if !(1..=8).contains(&settings.level) {
        return Err(invalid_input(
            "the compliance limit needs a grid level in 1..=8",
        ));
    }
    if !(area.is_finite() && area > 0.0 && area <= 1.0) {
        return Err(invalid_input(
            "the compliance limit needs a material area in (0, 1]",
        ));
    }
    let n = 1usize << settings.level;
    let element = cell_stiffness(lambda, mu);
    let load = edge_load(n, fixture.load, support);
    let mut thickness = vec![area; n * n];
    let mut symbolic = None;
    let mut displacement = Vec::new();
    let mut energy = Vec::new();
    for update in 0..=UPDATES {
        let matrix = assemble(n, &element, &thickness);
        if symbolic.is_none() {
            symbolic = Some(SymbolicLdlt::analyze(&matrix, DirectOrdering::Amd).map_err(failed)?);
        }
        let factor = symbolic
            .as_ref()
            .expect("analyzed above")
            .factor(&matrix, &LdltOptions::default())
            .map_err(failed)?;
        displacement = with_clamp(n, &factor.solve(&load));
        energy = cell_energies(n, &element, &displacement);
        if energy.iter().any(|e| !e.is_finite()) {
            return Err(invalid_input(
                "the variable-thickness plate gave a non-finite energy",
            ));
        }
        if update < UPDATES {
            redistribute(&mut thickness, &energy, area);
        }
    }
    // The best threshold leaves exactly `area` of the square above it.
    energy.sort_by(f64::total_cmp);
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    let below = ((1.0 - area) * energy.len() as f64) as usize;
    #[allow(clippy::cast_precision_loss)]
    let threshold = if below == 0 {
        0.0
    } else {
        energy[below] * (n * n) as f64
    };
    Ok(LimitField {
        cells: n,
        displacement,
        threshold,
    })
}

fn failed(error: impl std::fmt::Display) -> CutFemError {
    invalid_input(format!(
        "the variable-thickness plate could not be solved: {error}"
    ))
}

/// Corner `c` of a cell, counterclockwise from the lower left, as `(dx, dy)`.
const CORNERS: [[usize; 2]; 4] = [[0, 0], [1, 0], [1, 1], [0, 1]];

/// Stiffness of one solid square cell in plane strain, `(x, y)` per corner.
/// It does not depend on the size of the cell.
fn cell_stiffness(lambda: f64, mu: f64) -> [[f64; 8]; 8] {
    let gauss = 0.5 / 3f64.sqrt();
    let mut k = [[0.0; 8]; 8];
    for [x, y] in [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]] {
        let (x, y) = (0.5 + gauss * x, 0.5 + gauss * y);
        let gradient = [[y - 1.0, x - 1.0], [1.0 - y, -x], [y, x], [-y, 1.0 - x]];
        for a in 0..4 {
            for b in 0..4 {
                let (g, h) = (gradient[a], gradient[b]);
                let dot = g[0] * h[0] + g[1] * h[1];
                for i in 0..2 {
                    for j in 0..2 {
                        let same = if i == j { dot } else { 0.0 };
                        k[2 * a + i][2 * b + j] +=
                            0.25 * (lambda * g[i] * h[j] + mu * (g[j] * h[i] + same));
                    }
                }
            }
        }
    }
    k
}

/// Unknown number of a lattice node, or `None` on the clamp.
fn unknown(n: usize, i: usize, j: usize) -> Option<usize> {
    (i > 0).then(|| 2 * (i - 1 + j * n))
}

/// Downward traction on the band of the right edge, integrated exactly.
fn edge_load(n: usize, traction: f64, support: EdgeBand) -> Vec<f64> {
    let mut load = vec![0.0; 2 * n * (n + 1)];
    #[allow(clippy::cast_precision_loss)]
    let h = 1.0 / n as f64;
    for j in 0..n {
        #[allow(clippy::cast_precision_loss)]
        let bottom = j as f64;
        let from = (support.start() / h - bottom).clamp(0.0, 1.0);
        let to = (support.end() / h - bottom).clamp(0.0, 1.0);
        let upper = 0.5 * (to * to - from * from);
        for (node, share) in [(j, to - from - upper), (j + 1, upper)] {
            load[unknown(n, n, node).expect("right edge is free") + 1] -= traction * h * share;
        }
    }
    load
}

fn assemble(n: usize, element: &[[f64; 8]; 8], thickness: &[f64]) -> fs_sparse::Csr {
    let size = 2 * n * (n + 1);
    let mut matrix = Coo::with_capacity(size, size, 64 * n * n);
    for (cell, &t) in thickness.iter().enumerate() {
        let nodes = CORNERS.map(|[dx, dy]| unknown(n, cell % n + dx, cell / n + dy));
        for (a, row) in nodes.iter().enumerate() {
            for (b, column) in nodes.iter().enumerate() {
                let (Some(row), Some(column)) = (row, column) else {
                    continue;
                };
                for i in 0..2 {
                    for j in 0..2 {
                        matrix.push(row + i, column + j, t * element[2 * a + i][2 * b + j]);
                    }
                }
            }
        }
    }
    matrix.assemble()
}

fn with_clamp(n: usize, unknowns: &[f64]) -> Vec<[f64; 2]> {
    let mut nodes = Vec::with_capacity((n + 1) * (n + 1));
    for j in 0..=n {
        for i in 0..=n {
            nodes.push(unknown(n, i, j).map_or([0.0; 2], |at| [unknowns[at], unknowns[at + 1]]));
        }
    }
    nodes
}

/// Stress times strain integrated over each cell, as if it were solid.
fn cell_energies(n: usize, element: &[[f64; 8]; 8], nodes: &[[f64; 2]]) -> Vec<f64> {
    (0..n * n)
        .map(|cell| {
            let mut u = [0.0; 8];
            for (c, [dx, dy]) in CORNERS.into_iter().enumerate() {
                let node = nodes[cell % n + dx + (cell / n + dy) * (n + 1)];
                u[2 * c..2 * c + 2].copy_from_slice(&node);
            }
            element
                .iter()
                .zip(u)
                .map(|(row, a)| a * row.iter().zip(u).map(|(k, b)| k * b).sum::<f64>())
                .sum()
        })
        .collect()
}

/// Thicken the cells that work hard and thin the others, keeping the total.
fn redistribute(thickness: &mut [f64], energy: &[f64], area: f64) {
    let updated = |scale: f64| {
        thickness
            .iter()
            .zip(energy)
            .map(|(t, e)| (t * (e.max(0.0) * scale).sqrt()).clamp(THINNEST, 1.0))
            .collect::<Vec<_>>()
    };
    let peak = energy.iter().fold(0.0f64, |m, e| m.max(*e));
    if peak <= 0.0 {
        return;
    }
    #[allow(clippy::cast_precision_loss)]
    let wanted = area * thickness.len() as f64;
    // From every cell at its thinnest to every working cell solid.
    let (mut low, mut high) = ((1e-6 / peak).ln(), (1e12 / peak).ln());
    for _ in 0..60 {
        let middle = 0.5 * (low + high);
        if updated(middle.exp()).iter().sum::<f64>() < wanted {
            low = middle;
        } else {
            high = middle;
        }
    }
    let next = updated(high.exp());
    thickness.copy_from_slice(&next);
}
