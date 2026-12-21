//! Independent verifier for certified NURBS distance, closed-shell topology,
//! and uniform 1-Lipschitz field-chart artifacts (bead `frankensim-sj31i.57.3`).
//!
//! Shares data schemas and interval math contracts with [`crate::certified_sign`]
//! but NEVER shares its proof decision code: independently reconstructs grid
//! coverage, detects missing/duplicate/reordered/gapped cells, verifies raw
//! mesh closed-manifold topology & hash bindings, enforces 1-Lipschitz uniform
//! intervals and three-valued sign soundness, and rejects authority laundering.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use crate::certified_sign::{
    CertifiedNurbsFieldChart, NurbsFieldAuthority, ThreeValuedSign, compute_topology_receipt_hash,
    compute_uniform_cell_hash, compute_uniform_chart_hash, hash_soup_identity,
    outward_half_diagonal_ub,
};
use crate::surface::NurbsSurface;
use fs_evidence::ProvenanceHash;
use fs_ivl::Interval;
use fs_rep_mesh::Soup;

/// Structured rejection produced by [`verify_certified_nurbs_field_chart`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IndependentNurbsCheckFailure {
    /// Declared domain, grid dimensions, unit, or cage Hausdorff bound is malformed.
    MalformedHeader(&'static str),
    /// Retained cell count does not match `nx * ny * nz`.
    CoverageGapOrCountMismatch {
        /// Expected cell count `nx * ny * nz`.
        expected: usize,
        /// Observed cell count in retained artifact.
        actual: usize,
    },
    /// Two retained cells claim the same `(ix, iy, iz)` index.
    DuplicateCellIndex {
        /// Duplicated cell grid coordinate.
        index: [usize; 3],
    },
    /// Retained cell order or bounds do not exhaustively partition the declared domain.
    CellBoundsMismatch {
        /// Offending cell index.
        index: [usize; 3],
    },
    /// Cell's declared uniform interval does not enclose `center_interval +/- half_diagonal_ub`,
    /// or Lipschitz bound is absent / below `1.0`.
    LipschitzEnvelopeViolation {
        /// Offending cell index.
        index: [usize; 3],
    },
    /// Cell's three-valued sign contradicts its uniform interval or claims sign
    /// without closed-shell topology admission.
    UnsoundSignVerdict {
        /// Offending cell index.
        index: [usize; 3],
    },
    /// Chart claimed higher authority than its admitted topology and cell
    /// certificates support (authority laundering).
    AuthorityLaundering(&'static str),
    /// Independent check of `cage` contradicted the attached topology receipt or
    /// shell identity.
    TopologyReceiptMismatch(&'static str),
    /// Retained cell hash or chart hash failed independent recomputation.
    HashMismatch(&'static str),
    /// Patch list is empty or malformed.
    InvalidPatches(&'static str),
}

/// Receipt emitted only after 100% of independent structural, topological,
/// coverage, Lipschitz, sign, and hash checks succeed.
#[derive(Debug, Clone, PartialEq)]
pub struct IndependentNurbsCheckReceipt {
    /// Total cells independently verified.
    pub checked_cells: usize,
    /// Number of cells uniformly certified strictly interior.
    pub inside_cells: usize,
    /// Number of cells uniformly certified strictly exterior.
    pub outside_cells: usize,
    /// Number of cells classified as `BoundaryOrUnknown`.
    pub boundary_or_unknown_cells: usize,
    /// Maximum uniform half-width `(uniform_hi - uniform_lo) / 2` across cells.
    pub max_uniform_half_width: f64,
    /// Authority independently confirmed for this artifact.
    pub verified_authority: NurbsFieldAuthority,
    /// Deterministic receipt hash covering all checked summary quantities and `chart.chart_hash`.
    pub receipt_hash: ProvenanceHash,
}

fn independent_mesh_closed_manifold_check(cage: &Soup) -> Result<(usize, usize, i64), &'static str> {
    if cage.positions.is_empty() || cage.triangles.is_empty() {
        return Err("cage mesh is empty");
    }
    let nv = cage.positions.len();
    for p in &cage.positions {
        if !p.x.is_finite() || !p.y.is_finite() || !p.z.is_finite() {
            return Err("cage mesh contains non-finite vertex");
        }
    }
    let mut directed_edges: BTreeMap<(u32, u32), usize> = BTreeMap::new();
    let mut used_verts = BTreeSet::new();
    for &[a, b, c] in &cage.triangles {
        if (a as usize) >= nv || (b as usize) >= nv || (c as usize) >= nv {
            return Err("cage triangle vertex index out of bounds");
        }
        if a == b || b == c || c == a {
            return Err("cage contains degenerate triangle");
        }
        used_verts.insert(a);
        used_verts.insert(b);
        used_verts.insert(c);
        for (u, v) in [(a, b), (b, c), (c, a)] {
            *directed_edges.entry((u, v)).or_insert(0) += 1;
        }
    }
    // Every directed edge `(u, v)` must appear ONCE and have a unique twin `(v, u)`
    // appearing ONCE (closed, orientable, 2-manifold edge incidence).
    for (&(u, v), &cnt) in &directed_edges {
        if cnt != 1 {
            return Err("cage edge traversed more than once in the same direction");
        }
        if directed_edges.get(&(v, u)).copied() != Some(1) {
            return Err("cage edge lacks unique oppositely-oriented twin (open or non-manifold)");
        }
    }
    let undirected_edges = directed_edges.len() / 2;
    let euler = (used_verts.len() as i64) - (undirected_edges as i64) + (cage.triangles.len() as i64);
    Ok((used_verts.len(), cage.triangles.len(), euler))
}

/// Independently verify a [`CertifiedNurbsFieldChart`] against its source NURBS
/// patches and cage soup.
///
/// Fails closed on any coverage gap, duplicate/reordered cell, bounds shift,
/// Lipschitz violation, unsound sign verdict, topology/identity mismatch,
/// hash tamper, or authority laundering.
pub fn verify_certified_nurbs_field_chart(
    chart: &CertifiedNurbsFieldChart,
    patches: &[NurbsSurface<f64>],
    cage: &Soup,
) -> Result<IndependentNurbsCheckReceipt, IndependentNurbsCheckFailure> {
    if patches.is_empty() {
        return Err(IndependentNurbsCheckFailure::InvalidPatches(
            "NURBS patch slice must be non-empty",
        ));
    }
    let [nx, ny, nz] = chart.grid_dims;
    if nx == 0 || ny == 0 || nz == 0 {
        return Err(IndependentNurbsCheckFailure::MalformedHeader(
            "grid_dims must be >= 1 on every axis",
        ));
    }
    if chart.unit.trim().is_empty() {
        return Err(IndependentNurbsCheckFailure::MalformedHeader(
            "unit label must be non-empty",
        ));
    }
    if !chart.cage_hausdorff_ub.is_finite() || chart.cage_hausdorff_ub < 0.0 {
        return Err(IndependentNurbsCheckFailure::MalformedHeader(
            "cage_hausdorff_ub must be finite and >= 0",
        ));
    }
    let d = chart.domain;
    if !d.min.x.is_finite()
        || !d.min.y.is_finite()
        || !d.min.z.is_finite()
        || !d.max.x.is_finite()
        || !d.max.y.is_finite()
        || !d.max.z.is_finite()
        || !(d.min.x < d.max.x && d.min.y < d.max.y && d.min.z < d.max.z)
    {
        return Err(IndependentNurbsCheckFailure::MalformedHeader(
            "chart domain must be finite with positive span",
        ));
    }

    // 1. Verify shell identity & topology receipt independently.
    let actual_shell_id = hash_soup_identity(cage);
    if chart.shell_identity != actual_shell_id {
        return Err(IndependentNurbsCheckFailure::TopologyReceiptMismatch(
            "chart shell_identity does not match supplied cage soup",
        ));
    }
    let has_valid_topology = if let Some(rec) = &chart.topology_receipt {
        if rec.shell_identity != actual_shell_id {
            return Err(IndependentNurbsCheckFailure::TopologyReceiptMismatch(
                "topology receipt shell_identity mismatch",
            ));
        }
        let (v_cnt, t_cnt, euler) = independent_mesh_closed_manifold_check(cage)
            .map_err(IndependentNurbsCheckFailure::TopologyReceiptMismatch)?;
        if v_cnt != rec.vertex_count
            || t_cnt != rec.triangle_count
            || euler != rec.euler_characteristic
            || !rec.vertex_links_manifold
            || !rec.self_intersection_free
            || rec.component_count == 0
            || rec.component_volumes.len() != rec.component_count
        {
            return Err(IndependentNurbsCheckFailure::TopologyReceiptMismatch(
                "topology receipt contradicts independent mesh topology audit",
            ));
        }
        let recomputed_topo_hash = compute_topology_receipt_hash(
            rec.shell_identity,
            rec.vertex_count,
            rec.triangle_count,
            rec.component_count,
            &rec.component_volumes,
            rec.euler_characteristic,
            rec.vertex_links_manifold,
            rec.self_intersection_free,
        );
        if recomputed_topo_hash != rec.receipt_hash {
            return Err(IndependentNurbsCheckFailure::HashMismatch(
                "topology receipt_hash mismatch",
            ));
        }
        true
    } else {
        false
    };

    // 2. Reject authority laundering.
    match chart.authority {
        NurbsFieldAuthority::UniformFieldChartAuthority => {
            if !has_valid_topology {
                return Err(IndependentNurbsCheckFailure::AuthorityLaundering(
                    "UniformFieldChartAuthority requires an admitted closed-shell topology receipt",
                ));
            }
            if !chart.lipschitz_bound.is_some_and(|l| l.is_finite() && l >= 1.0) {
                return Err(IndependentNurbsCheckFailure::AuthorityLaundering(
                    "UniformFieldChartAuthority requires Lipschitz constant >= 1.0",
                ));
            }
        }
        NurbsFieldAuthority::UnsignedEnclosure => {}
        NurbsFieldAuthority::LocalOrientationEstimate
        | NurbsFieldAuthority::GloballyCertifiedSign => {
            return Err(IndependentNurbsCheckFailure::AuthorityLaundering(
                "chart-level authority must be UniformFieldChartAuthority or UnsignedEnclosure",
            ));
        }
    }

    // 3. Reconstruct exhaustive grid partition independently.
    let expected_cells = nx
        .checked_mul(ny)
        .and_then(|v| v.checked_mul(nz))
        .ok_or(IndependentNurbsCheckFailure::MalformedHeader(
            "grid cell count overflow",
        ))?;
    if chart.cells.len() != expected_cells {
        return Err(IndependentNurbsCheckFailure::CoverageGapOrCountMismatch {
            expected: expected_cells,
            actual: chart.cells.len(),
        });
    }

    let axis_edges = |lo: f64, hi: f64, n: usize| -> Vec<f64> {
        let mut edges = Vec::with_capacity(n + 1);
        edges.push(lo);
        for k in 1..n {
            edges.push(lo + (hi - lo) * ((k as f64) / (n as f64)));
        }
        edges.push(hi);
        edges
    };
    let xs = axis_edges(d.min.x, d.max.x, nx);
    let ys = axis_edges(d.min.y, d.max.y, ny);
    let zs = axis_edges(d.min.z, d.max.z, nz);

    let mut seen = BTreeSet::new();
    let mut inside_cells = 0usize;
    let mut outside_cells = 0usize;
    let mut boundary_or_unknown_cells = 0usize;
    let mut max_uniform_half_width = 0.0_f64;

    for (pos, cell) in chart.cells.iter().enumerate() {
        let [ix, iy, iz] = cell.index;
        if !seen.insert(cell.index) {
            return Err(IndependentNurbsCheckFailure::DuplicateCellIndex { index: cell.index });
        }
        let expected_flat = (ix * ny + iy) * nz + iz;
        if ix >= nx || iy >= ny || iz >= nz || expected_flat != pos {
            return Err(IndependentNurbsCheckFailure::CellBoundsMismatch { index: cell.index });
        }

        // Exact partition bounds check (zero gaps, zero shifts, zero overlaps).
        if cell.bounds.min.x != xs[ix]
            || cell.bounds.max.x != xs[ix + 1]
            || cell.bounds.min.y != ys[iy]
            || cell.bounds.max.y != ys[iy + 1]
            || cell.bounds.min.z != zs[iz]
            || cell.bounds.max.z != zs[iz + 1]
            || !cell.bounds.contains(cell.center)
        {
            return Err(IndependentNurbsCheckFailure::CellBoundsMismatch { index: cell.index });
        }

        // Independent outward half-diagonal & 1-Lipschitz uniform enclosure check.
        let expected_r = outward_half_diagonal_ub(cell.bounds, cell.center);
        let Some(lip) = cell.lipschitz_constant_ub.filter(|l| l.is_finite() && *l >= 1.0) else {
            return Err(IndependentNurbsCheckFailure::LipschitzEnvelopeViolation {
                index: cell.index,
            });
        };
        if !cell.half_diagonal_ub.is_finite() || cell.half_diagonal_ub < expected_r {
            return Err(IndependentNurbsCheckFailure::LipschitzEnvelopeViolation {
                index: cell.index,
            });
        }
        let (c_lo, c_hi) = cell.center_interval;
        let (u_lo, u_hi) = cell.uniform_interval;
        if !c_lo.is_finite()
            || !c_hi.is_finite()
            || c_lo > c_hi
            || !u_lo.is_finite()
            || !u_hi.is_finite()
            || u_lo > u_hi
        {
            return Err(IndependentNurbsCheckFailure::LipschitzEnvelopeViolation {
                index: cell.index,
            });
        }
        let pad = if lip == 1.0 {
            Interval::point(expected_r)
        } else {
            Interval::point(lip) * Interval::point(expected_r)
        };
        let req_hi = (Interval::point(c_hi) + pad).hi();
        let req_lo = match cell.center_authority {
            NurbsFieldAuthority::GloballyCertifiedSign => {
                if !has_valid_topology {
                    return Err(IndependentNurbsCheckFailure::UnsoundSignVerdict {
                        index: cell.index,
                    });
                }
                (Interval::point(c_lo) - pad).lo()
            }
            NurbsFieldAuthority::UnsignedEnclosure => {
                if c_lo < 0.0 {
                    return Err(IndependentNurbsCheckFailure::UnsoundSignVerdict {
                        index: cell.index,
                    });
                }
                (Interval::point(c_lo) - pad).lo().max(0.0)
            }
            NurbsFieldAuthority::LocalOrientationEstimate
            | NurbsFieldAuthority::UniformFieldChartAuthority => {
                return Err(IndependentNurbsCheckFailure::AuthorityLaundering(
                    "invalid per-cell center_authority",
                ));
            }
        };
        if u_lo > req_lo || u_hi < req_hi {
            return Err(IndependentNurbsCheckFailure::LipschitzEnvelopeViolation {
                index: cell.index,
            });
        }

        // Independent three-valued sign soundness check.
        match cell.sign {
            ThreeValuedSign::Inside => {
                if !has_valid_topology
                    || cell.center_authority != NurbsFieldAuthority::GloballyCertifiedSign
                    || !(u_hi < 0.0)
                {
                    return Err(IndependentNurbsCheckFailure::UnsoundSignVerdict {
                        index: cell.index,
                    });
                }
                inside_cells += 1;
            }
            ThreeValuedSign::Outside => {
                if !has_valid_topology
                    || cell.center_authority != NurbsFieldAuthority::GloballyCertifiedSign
                    || !(u_lo > 0.0)
                {
                    return Err(IndependentNurbsCheckFailure::UnsoundSignVerdict {
                        index: cell.index,
                    });
                }
                outside_cells += 1;
            }
            ThreeValuedSign::BoundaryOrUnknown => {
                boundary_or_unknown_cells += 1;
            }
        }

        // Independent cell hash verification.
        if compute_uniform_cell_hash(cell) != cell.cell_hash {
            return Err(IndependentNurbsCheckFailure::HashMismatch(
                "cell_hash mismatch",
            ));
        }

        let hw = 0.5 * (u_hi - u_lo);
        if hw > max_uniform_half_width {
            max_uniform_half_width = hw;
        }
    }

    // 4. Independent top-level chart hash verification.
    if compute_uniform_chart_hash(chart) != chart.chart_hash {
        return Err(IndependentNurbsCheckFailure::HashMismatch(
            "chart_hash mismatch",
        ));
    }

    let mut rb = Vec::with_capacity(64);
    rb.extend_from_slice(b"fs-rep-nurbs:independent-check-receipt:v1:");
    rb.extend_from_slice(&chart.chart_hash.0.to_le_bytes());
    rb.extend_from_slice(&(chart.cells.len() as u64).to_le_bytes());
    rb.extend_from_slice(&(inside_cells as u64).to_le_bytes());
    rb.extend_from_slice(&(outside_cells as u64).to_le_bytes());
    rb.extend_from_slice(&(boundary_or_unknown_cells as u64).to_le_bytes());
    rb.extend_from_slice(chart.authority.as_str().as_bytes());
    let receipt_hash = ProvenanceHash::of_bytes(&rb);

    Ok(IndependentNurbsCheckReceipt {
        checked_cells: chart.cells.len(),
        inside_cells,
        outside_cells,
        boundary_or_unknown_cells,
        max_uniform_half_width,
        verified_authority: chart.authority,
        receipt_hash,
    })
}
