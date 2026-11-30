//! Tiled parallel BDM1–P0 Navier–Stokes / Stokes assembly over `fs_exec::TilePool`
//! (`frankensim-rc-1109-root-3gc12.15.2`).
//!
//! Fixed cell and face tile sizes (`CELL_TILE`, `FACE_TILE`) partition the
//! volume, interior/boundary SIP, and upwind DG convection passes into a
//! single `TilePool` dispatch whose output chunks arrive in exact global
//! insertion order. Triplets are emitted directly into disjoint row bands and
//! finalized via [`fs_sparse::assemble_banded_tiles`], while RHS updates fold
//! in the exact serial left-associative IEEE-754 order. Results are therefore
//! bit-identical to the serial assembler at every worker count.

use core::cell::Cell;
use core::ops::ControlFlow;
use std::sync::OnceLock;

use super::boundary::{AdmittedBoundary, OpenBoundaryPolicy};
use super::porous::CellResistance;
use super::{
    FluxParams, FluxSystem, convection_boundary_trace, convection_cell_matrix,
    convection_edge_quadrature, positive_viscosity, total_traction_dof_load, viscous_normal,
};
use crate::bdm::{edge_gauss_pub, eval_basis, tri_quad};
use fs_exec::{CancelGate, Cancelled, Cx, ExecMode, PoolConfig, RunError, TileKernel, TilePlan, TilePool};
use fs_sparse::{Csr, TripletBand, assemble_banded_tiles};

/// Fixed triangle count per executor tile (independent of worker count).
pub const CELL_TILE: usize = 256;

/// Fixed edge count per executor tile (independent of worker count).
pub const FACE_TILE: usize = 256;

thread_local! {
    static ASSEMBLY_WORKERS: Cell<usize> = const { Cell::new(1) };
}

/// Active thread-local worker count for tiled `fs-flux` field assembly.
///
/// Defaults to `1` (exact serial path, zero thread-pool overhead).
#[must_use]
pub fn assembly_workers() -> usize {
    ASSEMBLY_WORKERS.with(Cell::get)
}

struct WorkerGuard {
    prev: usize,
}

impl Drop for WorkerGuard {
    fn drop(&mut self) {
        ASSEMBLY_WORKERS.with(|slot| slot.set(self.prev));
    }
}

/// Execute `f` with `workers` parallel assembly workers enabled on this thread.
///
/// Restores the previous worker count even if `f` unwinds. Worker counts below
/// `1` are clamped to `1`.
pub fn with_assembly_workers<R>(workers: usize, f: impl FnOnce() -> R) -> R {
    let clamped = workers.max(1);
    let prev = ASSEMBLY_WORKERS.with(|slot| slot.replace(clamped));
    let _guard = WorkerGuard { prev };
    f()
}

/// Execute `f` with `workers` enabled for both `fs-flux` tiled assembly and
/// `fs-solver` parallel sparse Krylov products/dot products.
///
/// Deterministic mode guarantees bit-identical matrices, right-hand sides, and
/// FGMRES iterates across worker counts.
pub fn with_parallel_workers<R>(workers: usize, f: impl FnOnce() -> R) -> R {
    with_assembly_workers(workers, || fs_solver::op::with_solver_workers(workers, f))
}

fn cached_host_pool(workers: usize) -> TilePool {
    static BASE_CONFIG: OnceLock<PoolConfig> = OnceLock::new();
    let mut cfg = BASE_CONFIG
        .get_or_init(|| {
            let mut base = PoolConfig::for_host(1, 0);
            base.mode = ExecMode::Deterministic;
            base
        })
        .clone();
    cfg.workers = workers.max(1);
    cfg.quantum_weights = vec![1; cfg.workers];
    TilePool::new(cfg)
}

#[inline]
fn band_bounds(nrows: usize, num_bands: usize) -> Vec<usize> {
    let nb = num_bands.max(1).min(nrows.max(1));
    let mut bounds = Vec::with_capacity(nb + 1);
    for b in 0..=nb {
        bounds.push((b * nrows) / nb);
    }
    bounds
}

#[inline]
fn band_of_row(row: usize, nrows: usize, num_bands: usize) -> usize {
    let b = ((row + 1) * num_bands - 1) / nrows;
    b.min(num_bands - 1)
}

#[inline]
fn push_banded(
    bands: &mut [TripletBand],
    row: usize,
    col: usize,
    val: f64,
    nrows: usize,
    num_bands: usize,
    init_cap: usize,
) {
    let band = band_of_row(row, nrows, num_bands);
    let tb = &mut bands[band];
    if tb.rows.is_empty() && init_cap > 0 {
        tb.rows.reserve(init_cap);
        tb.cols.reserve(init_cap);
        tb.vals.reserve(init_cap);
    }
    tb.push(row, col, val);
}

struct FluxTileChunk {
    bands: Vec<TripletBand>,
    rhs_deltas: Vec<(usize, f64)>,
}

/// Run `FluxSystem::assemble_operator_with_inertia` over fixed cell and face
/// tiles on `TilePool`, returning `None` only if worker spawn fails so the
/// caller can fall back to the serial path.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(super) fn assemble_operator_with_inertia_tiled(
    system: &FluxSystem<'_>,
    params: FluxParams,
    viscosity: Option<&dyn Fn(usize, [f64; 2]) -> f64>,
    f: &dyn Fn(usize, [f64; 2]) -> [f64; 2],
    g: &dyn Fn([f64; 2]) -> [f64; 2],
    advect: Option<&[f64]>,
    inv_dt: f64,
    uprev: Option<&[f64]>,
    history_rotation: Option<[f64; 2]>,
    boundary: Option<&AdmittedBoundary>,
    resistance: Option<CellResistance<'_>>,
    inertia_weights: Option<&[[f64; 6]]>,
    workers: usize,
) -> Option<(Csr, Vec<f64>)> {
    let mesh = system.mesh;
    let n_tris = mesh.tris.len();
    let n_edges = mesh.edges.len();
    let n = system.n;
    let symmetric_stress = viscosity.is_some();

    // 1. Constraints (exact serial order).
    let mut con: Vec<Option<f64>> = vec![None; n];
    // Pre-sample non-Sync `g` on boundary edges (O(sqrt(N)) edges) when
    // `boundary` is absent so face & convection tiles stay completely Sync.
    let mut boundary_g: Vec<Option<[[f64; 2]; 2]>> = if boundary.is_none() {
        vec![None; n_edges]
    } else {
        Vec::new()
    };
    for (e, edge) in mesh.edges.iter().enumerate() {
        if edge.tris.1 != usize::MAX {
            continue;
        }
        let (va, vb) = (mesh.verts[edge.verts.0], mesh.verts[edge.verts.1]);
        let gauss = edge_gauss_pub(va, vb);
        if boundary.is_none() {
            boundary_g[e] = Some([g(gauss[0].0), g(gauss[1].0)]);
        }
        if boundary.is_some_and(|data| data.is_traction(e)) {
            continue;
        }
        let nrm = edge.normal;
        let mut m0 = 0.0;
        let mut m1 = 0.0;
        for (q, (gx, w)) in gauss.into_iter().enumerate() {
            let gv = match boundary {
                Some(data) => data.velocity(e, q),
                None => boundary_g[e].expect("sampled boundary edge")[q],
            };
            let gn = gv[0] * nrm[0] + gv[1] * nrm[1];
            let sl = ((gx[0] - va[0]) * (vb[0] - va[0]) + (gx[1] - va[1]) * (vb[1] - va[1]))
                / (edge.len * edge.len)
                - 0.5;
            m0 += w * gn / edge.len;
            m1 += w * gn * sl / edge.len;
        }
        con[2 * e] = Some(m0);
        con[2 * e + 1] = Some(m1);
    }
    for (component, &root) in system.pressure_roots.iter().enumerate() {
        if boundary.is_none_or(|data| !data.has_traction[component]) {
            con[system.n_u + root] = Some(0.0);
        }
    }

    // 2. Pre-sample non-Sync `viscosity` and `f` in exact serial per-cell order
    //    so tile kernels operate on pure `&[...]` Sync slices while preserving
    //    exact callback ordering and single `tri_quad` evaluation per cell.
    let mut cell_viscosity: Option<Vec<f64>> = viscosity.map(|_| Vec::with_capacity(n_tris));
    let mut cell_f: Vec<[[f64; 2]; 6]> = Vec::with_capacity(n_tris);
    for t in 0..n_tris {
        let area = mesh.areas[t];
        let p: [[f64; 2]; 3] = core::array::from_fn(|k| mesh.verts[mesh.tris[t][k]]);
        let quad = tri_quad(p, area);
        if let (Some(field), Some(out)) = (viscosity, cell_viscosity.as_mut()) {
            out.push(
                quad.into_iter()
                    .map(|(q, w)| w * positive_viscosity(field(t, q)))
                    .sum::<f64>(),
            );
        }
        cell_f.push(core::array::from_fn(|q| f(t, quad[q].0)));
    }
    let edge_viscosity: Option<Vec<[[f64; 2]; 2]>> = viscosity.map(|field| {
        mesh.edges
            .iter()
            .enumerate()
            .map(|(e, edge)| {
                let (t0, t1) = edge.tris;
                let (va, vb) = (mesh.verts[edge.verts.0], mesh.verts[edge.verts.1]);
                let gauss = edge_gauss_pub(va, vb);
                if t1 == usize::MAX {
                    if boundary.is_some_and(|data| {
                        data.is_traction(e) || data.tangential_resistance(e).is_some()
                    }) {
                        [[0.0; 2]; 2]
                    } else {
                        [
                            [positive_viscosity(field(t0, gauss[0].0)), 0.0],
                            [positive_viscosity(field(t0, gauss[1].0)), 0.0],
                        ]
                    }
                } else {
                    [
                        [
                            positive_viscosity(field(t0, gauss[0].0)),
                            positive_viscosity(field(t1, gauss[0].0)),
                        ],
                        [
                            positive_viscosity(field(t0, gauss[1].0)),
                            positive_viscosity(field(t1, gauss[1].0)),
                        ],
                    ]
                }
            })
            .collect()
    });

    let host = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
    let active_workers = workers.max(1).min(host);
    let num_bands = active_workers.min(n).max(1);

    let n_cell_tiles = n_tris.div_ceil(CELL_TILE);
    let n_face_tiles = n_edges.div_ceil(FACE_TILE);
    let n_conv_cell_tiles = if advect.is_some() { n_cell_tiles } else { 0 };
    let n_conv_face_tiles = if advect.is_some() { n_face_tiles } else { 0 };
    let total_tiles = n_cell_tiles + n_face_tiles + n_conv_cell_tiles + n_conv_face_tiles;

    struct FluxAssembleKernel<'a> {
        system: &'a FluxSystem<'a>,
        params: FluxParams,
        symmetric_stress: bool,
        con: &'a [Option<f64>],
        boundary: Option<&'a AdmittedBoundary>,
        boundary_g: &'a [Option<[[f64; 2]; 2]>],
        cell_viscosity: Option<&'a [f64]>,
        cell_f: &'a [[[f64; 2]; 6]],
        edge_viscosity: Option<&'a [[[f64; 2]; 2]]>,
        resistance: Option<CellResistance<'a>>,
        inertia_weights: Option<&'a [[f64; 6]]>,
        inv_dt: f64,
        uprev: Option<&'a [f64]>,
        history_rotation: Option<[f64; 2]>,
        advect: Option<&'a [f64]>,
        n_cell_tiles: usize,
        n_face_tiles: usize,
        n_conv_cell_tiles: usize,
        total_tiles: usize,
        num_bands: usize,
    }

    impl FluxAssembleKernel<'_> {
        fn run_cell_tile(&self, tile_idx: usize) -> FluxTileChunk {
            let sys = self.system;
            let mesh = sys.mesh;
            let n_tris = mesh.tris.len();
            let lo = (tile_idx * CELL_TILE).min(n_tris);
            let hi = (lo + CELL_TILE).min(n_tris);
            let len = hi - lo;
            let nb = self.num_bands;
            let n = sys.n;
            let init_cap = (len * 48).max(64);
            let mut bands: Vec<TripletBand> = (0..nb).map(|_| TripletBand::with_capacity(0)).collect();
            let mut rhs_deltas = Vec::with_capacity(len * 6);
            let nu = self.params.nu;

            for t in lo..hi {
                let basis = &sys.bases[t];
                let area = mesh.areas[t];
                let p: [[f64; 2]; 3] = core::array::from_fn(|k| mesh.verts[mesh.tris[t][k]]);
                let integrated_nu = match self.cell_viscosity {
                    Some(cv) => cv[t],
                    None => nu * area,
                };
                let drag_terms = self
                    .resistance
                    .map(|law| law.local_matrix_and_load(t, basis, p, area));
                let base_quad = tri_quad(p, area);
                let mut mass_quadrature = base_quad;
                if let Some(weights) = self.inertia_weights {
                    for (q, (_, weight)) in mass_quadrature.iter_mut().enumerate() {
                        *weight = weights[t][q];
                    }
                }
                if sys.coriolis_parameter_s_inv != 0.0 {
                    let mut coriolis = [[0.0; 6]; 6];
                    for (point, weight) in mass_quadrature {
                        let values: [[f64; 2]; 6] =
                            core::array::from_fn(|i| eval_basis(basis, i, point));
                        let scaled_weight = weight * sys.coriolis_parameter_s_inv;
                        for i in 0..6 {
                            for j in (i + 1)..6 {
                                coriolis[i][j] += scaled_weight
                                    * (values[i][1] * values[j][0] - values[i][0] * values[j][1]);
                            }
                        }
                    }
                    for (i, row) in coriolis.iter().enumerate() {
                        for (j, &value) in row.iter().enumerate().skip(i + 1) {
                            if value != 0.0 {
                                let (gi, gj) = (sys.dof(t, i), sys.dof(t, j));
                                if self.con[gi].is_none() {
                                    push_banded(&mut bands, gi, gj, value, n, nb, init_cap);
                                }
                                if self.con[gj].is_none() {
                                    push_banded(&mut bands, gj, gi, -value, n, nb, init_cap);
                                }
                            }
                        }
                    }
                }
                let rotated_history = self.history_rotation.zip(self.uprev).map(|([c, s], previous)| {
                    let mut load = [0.0; 6];
                    for (q, weight) in mass_quadrature {
                        let mut old = [0.0; 2];
                        let values: [[f64; 2]; 6] =
                            core::array::from_fn(|j| eval_basis(basis, j, q));
                        for (j, value) in values.iter().enumerate() {
                            let coefficient = previous[sys.dof(t, j)];
                            old[0] += coefficient * value[0];
                            old[1] += coefficient * value[1];
                        }
                        let rotated = [
                            c.mul_add(old[0], -s * old[1]),
                            s.mul_add(old[0], c * old[1]),
                        ];
                        for (i, value) in values.iter().enumerate() {
                            load[i] +=
                                self.inv_dt * weight * (value[0] * rotated[0] + value[1] * rotated[1]);
                        }
                    }
                    load
                });
                let fv_samples = &self.cell_f[t];
                for i in 0..6 {
                    let gi = sys.dof(t, i);
                    let mut fi = 0.0;
                    for (q_idx, &(q, w)) in base_quad.iter().enumerate() {
                        let v = eval_basis(basis, i, q);
                        let fv = fv_samples[q_idx];
                        fi += w * (fv[0] * v[0] + fv[1] * v[1]);
                    }
                    rhs_deltas.push((gi, fi));
                    if let Some((_, load)) = &drag_terms {
                        if load[i] != 0.0 {
                            rhs_deltas.push((gi, load[i]));
                        }
                    }
                    if self.con[gi].is_none() {
                        for j in 0..6 {
                            let gj = sys.dof(t, j);
                            let mut visc = 0.0;
                            for r in 0..2 {
                                for c in 0..2 {
                                    visc += basis.grad[i][r][c] * basis.grad[j][r][c];
                                    if self.symmetric_stress {
                                        visc += basis.grad[i][r][c] * basis.grad[j][c][r];
                                    }
                                }
                            }
                            let value = integrated_nu * visc;
                            let entry = drag_terms
                                .as_ref()
                                .map_or(value, |(drag, _)| value + drag[i][j]);
                            push_banded(&mut bands, gi, gj, entry, n, nb, init_cap);
                        }
                    }
                    if i % 2 == 0 {
                        let (edge, sign) = mesh.tri_edges[t][i / 2];
                        let integrated_div = sign * mesh.edges[edge].len;
                        let pdof = sys.n_u + t;
                        if self.con[pdof].is_none() {
                            push_banded(&mut bands, pdof, gi, -integrated_div, n, nb, init_cap);
                        }
                        if self.con[gi].is_none() {
                            push_banded(&mut bands, gi, pdof, -integrated_div, n, nb, init_cap);
                        }
                    }
                    if self.inv_dt > 0.0 && self.con[gi].is_none() {
                        for j in 0..6 {
                            let gj = sys.dof(t, j);
                            let mut mij = 0.0;
                            for (q, w) in mass_quadrature {
                                let bi = eval_basis(basis, i, q);
                                let bj = eval_basis(basis, j, q);
                                mij += w * (bi[0] * bj[0] + bi[1] * bj[1]);
                            }
                            push_banded(&mut bands, gi, gj, self.inv_dt * mij, n, nb, init_cap);
                            if self.history_rotation.is_none() {
                                if let Some(up) = self.uprev {
                                    rhs_deltas.push((gi, self.inv_dt * mij * up[gj]));
                                }
                            }
                        }
                        if let Some(load) = &rotated_history {
                            rhs_deltas.push((gi, load[i]));
                        }
                    }
                }
            }
            FluxTileChunk { bands, rhs_deltas }
        }

        fn run_face_tile(&self, tile_idx: usize) -> FluxTileChunk {
            let sys = self.system;
            let mesh = sys.mesh;
            let n_edges = mesh.edges.len();
            let lo = (tile_idx * FACE_TILE).min(n_edges);
            let hi = (lo + FACE_TILE).min(n_edges);
            let len = hi - lo;
            let nb = self.num_bands;
            let n = sys.n;
            let init_cap = (len * 144).max(64);
            let mut bands: Vec<TripletBand> = (0..nb).map(|_| TripletBand::with_capacity(0)).collect();
            let mut rhs_deltas = Vec::new();
            let nu = self.params.nu;

            for e in lo..hi {
                let edge = &mesh.edges[e];
                let (t0, t1) = edge.tris;
                let h = edge.len;
                let nrm = edge.normal;
                let (va, vb) = (mesh.verts[edge.verts.0], mesh.verts[edge.verts.1]);
                let gauss = edge_gauss_pub(va, vb);
                if t1 == usize::MAX {
                    if let Some(data) = self.boundary.filter(|data| data.is_traction(e)) {
                        for (q, (gx, w)) in gauss.into_iter().enumerate() {
                            let traction = data.traction(e, q);
                            for i in 0..6 {
                                let gi = sys.dof(t0, i);
                                if self.con[gi].is_none() {
                                    rhs_deltas.push((
                                        gi,
                                        total_traction_dof_load(
                                            e,
                                            gi,
                                            q,
                                            w,
                                            nrm,
                                            traction,
                                            &sys.bases[t0],
                                            i,
                                            gx,
                                        ),
                                    ));
                                }
                            }
                        }
                        continue;
                    }
                    if let Some(beta) = self.boundary.and_then(|data| data.tangential_resistance(e)) {
                        if beta == 0.0 {
                            continue;
                        }
                        let tangent = [-nrm[1], nrm[0]];
                        for (q, (gx, w)) in gauss.into_iter().enumerate() {
                            let wall = self.boundary.expect("admitted slip").velocity(e, q);
                            let wall_t = wall[0] * tangent[0] + wall[1] * tangent[1];
                            let weight_beta = w * beta;
                            let traces = core::array::from_fn::<_, 6, _>(|i| {
                                let v = eval_basis(&sys.bases[t0], i, gx);
                                v[0] * tangent[0] + v[1] * tangent[1]
                            });
                            for (i, &vi_t) in traces.iter().enumerate() {
                                let gi = sys.dof(t0, i);
                                if self.con[gi].is_none() {
                                    for (j, &vj_t) in traces.iter().enumerate() {
                                        let gj = sys.dof(t0, j);
                                        push_banded(
                                            &mut bands,
                                            gi,
                                            gj,
                                            weight_beta * vi_t * vj_t,
                                            n,
                                            nb,
                                            init_cap,
                                        );
                                    }
                                }
                                rhs_deltas.push((gi, weight_beta * wall_t * vi_t));
                            }
                        }
                        continue;
                    }
                    for (q, (gx, w)) in gauss.into_iter().enumerate() {
                        let gval = match self.boundary {
                            Some(data) => data.velocity(e, q),
                            None => self.boundary_g[e].expect("sampled boundary edge")[q],
                        };
                        let local_nu = match self.edge_viscosity {
                            Some(ev) => ev[e][q][0],
                            None => nu,
                        };
                        let normal_height = if self.symmetric_stress {
                            2.0 * mesh.areas[t0] / h
                        } else {
                            h
                        };
                        let penalty = self.params.sigma * local_nu / normal_height;
                        for i in 0..6 {
                            let gi = sys.dof(t0, i);
                            let vi = eval_basis(&sys.bases[t0], i, gx);
                            let gni =
                                viscous_normal(sys.bases[t0].grad[i], nrm, self.symmetric_stress);
                            if self.con[gi].is_none() {
                                for j in 0..6 {
                                    let gj = sys.dof(t0, j);
                                    let vj = eval_basis(&sys.bases[t0], j, gx);
                                    let gnj = viscous_normal(
                                        sys.bases[t0].grad[j],
                                        nrm,
                                        self.symmetric_stress,
                                    );
                                    let val = -local_nu * (gnj[0] * vi[0] + gnj[1] * vi[1])
                                        - local_nu * (gni[0] * vj[0] + gni[1] * vj[1])
                                        + penalty * (vi[0] * vj[0] + vi[1] * vj[1]);
                                    push_banded(&mut bands, gi, gj, w * val, n, nb, init_cap);
                                }
                            }
                            let val = -local_nu * (gni[0] * gval[0] + gni[1] * gval[1])
                                + penalty * (vi[0] * gval[0] + vi[1] * gval[1]);
                            rhs_deltas.push((gi, w * val));
                        }
                    }
                } else {
                    let cells = [t0, t1];
                    let side_sign = [1.0f64, -1.0f64];
                    for (q, (gx, w)) in gauss.into_iter().enumerate() {
                        let (traction_scale, penalty) = match self.edge_viscosity {
                            None => ([0.5 * nu; 2], self.params.sigma * nu / h),
                            Some(ev) => {
                                let nus = ev[e][q];
                                let delta = core::array::from_fn::<_, 2, _>(|s| {
                                    nus[s] * h / (2.0 * mesh.areas[cells[s]])
                                });
                                let scale = delta[0].max(delta[1]);
                                let d = delta.map(|value| value / scale);
                                let weights = [d[1] / (d[0] + d[1]), d[0] / (d[0] + d[1])];
                                let harmonic =
                                    2.0 * delta[0].min(delta[1]) / (1.0 + d[0].min(d[1]));
                                (
                                    [weights[0] * nus[0], weights[1] * nus[1]],
                                    self.params.sigma * harmonic,
                                )
                            }
                        };
                        for (sa, &ta) in cells.iter().enumerate() {
                            for i in 0..6 {
                                let gi = sys.dof(ta, i);
                                if self.con[gi].is_some() {
                                    continue;
                                }
                                let va_ = eval_basis(&sys.bases[ta], i, gx);
                                let ga_ = viscous_normal(
                                    sys.bases[ta].grad[i],
                                    nrm,
                                    self.symmetric_stress,
                                );
                                let jump_v = side_sign[sa];
                                for (sb, &tb) in cells.iter().enumerate() {
                                    let jump_u = side_sign[sb];
                                    for j in 0..6 {
                                        let gj = sys.dof(tb, j);
                                        let vb_ = eval_basis(&sys.bases[tb], j, gx);
                                        let gb_ = viscous_normal(
                                            sys.bases[tb].grad[j],
                                            nrm,
                                            self.symmetric_stress,
                                        );
                                        let val = -traction_scale[sb]
                                            * (gb_[0] * va_[0] + gb_[1] * va_[1])
                                            * jump_v
                                            - traction_scale[sa]
                                                * (ga_[0] * vb_[0] + ga_[1] * vb_[1])
                                                * jump_u
                                            + penalty
                                                * (va_[0] * vb_[0] + va_[1] * vb_[1])
                                                * jump_v
                                                * jump_u;
                                        push_banded(&mut bands, gi, gj, w * val, n, nb, init_cap);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            FluxTileChunk { bands, rhs_deltas }
        }

        fn run_conv_cell_tile(&self, tile_idx: usize) -> FluxTileChunk {
            let sys = self.system;
            let mesh = sys.mesh;
            let wfield = self.advect.expect("convection active");
            let n_tris = mesh.tris.len();
            let lo = (tile_idx * CELL_TILE).min(n_tris);
            let hi = (lo + CELL_TILE).min(n_tris);
            let len = hi - lo;
            let nb = self.num_bands;
            let n = sys.n;
            let init_cap = (len * 36).max(64);
            let mut bands: Vec<TripletBand> = (0..nb).map(|_| TripletBand::with_capacity(0)).collect();

            for t in lo..hi {
                let p: [[f64; 2]; 3] = core::array::from_fn(|k| mesh.verts[mesh.tris[t][k]]);
                let dofs: [usize; 6] = core::array::from_fn(|i| sys.dof(t, i));
                let matrix = convection_cell_matrix(
                    &sys.bases[t],
                    p,
                    mesh.areas[t],
                    dofs.map(|dof| wfield[dof]),
                );
                for (row, &gi) in matrix.iter().zip(&dofs) {
                    if self.con[gi].is_none() {
                        for (&value, &gj) in row.iter().zip(&dofs) {
                            push_banded(&mut bands, gi, gj, value, n, nb, init_cap);
                        }
                    }
                }
            }
            FluxTileChunk {
                bands,
                rhs_deltas: Vec::new(),
            }
        }

        fn run_conv_face_tile(&self, tile_idx: usize) -> FluxTileChunk {
            let sys = self.system;
            let mesh = sys.mesh;
            let wfield = self.advect.expect("convection active");
            let n_edges = mesh.edges.len();
            let lo = (tile_idx * FACE_TILE).min(n_edges);
            let hi = (lo + FACE_TILE).min(n_edges);
            let len = hi - lo;
            let nb = self.num_bands;
            let n = sys.n;
            let init_cap = (len * 72).max(64);
            let mut bands: Vec<TripletBand> = (0..nb).map(|_| TripletBand::with_capacity(0)).collect();
            let mut rhs_deltas = Vec::new();

            let w_at = |t: usize, x: [f64; 2]| -> [f64; 2] {
                let mut v = [0.0f64; 2];
                for i in 0..6 {
                    let d = sys.dof(t, i);
                    let b = eval_basis(&sys.bases[t], i, x);
                    v[0] += wfield[d] * b[0];
                    v[1] += wfield[d] * b[1];
                }
                v
            };

            for edge_id in lo..hi {
                let edge = &mesh.edges[edge_id];
                let (t0, t1) = edge.tris;
                let nrm = edge.normal;
                let (va, vb) = (mesh.verts[edge.verts.0], mesh.verts[edge.verts.1]);
                let open_policy = self.boundary.and_then(|data| data.open_policy(edge_id));
                let reservoir = self
                    .boundary
                    .and_then(|data| data.reservoir_velocity(edge_id));
                let slip = self
                    .boundary
                    .and_then(|data| data.tangential_resistance(edge_id))
                    .is_some();
                let prescribed = (t1 == usize::MAX && open_policy.is_none() && !slip).then(|| {
                    match self.boundary {
                        Some(data) => [data.velocity(edge_id, 0), data.velocity(edge_id, 1)],
                        None => self.boundary_g[edge_id].expect("sampled boundary edge"),
                    }
                });
                for (gx, wq, fraction) in convection_edge_quadrature(
                    va,
                    vb,
                    [wfield[2 * edge_id], wfield[2 * edge_id + 1]],
                ) {
                    let wv = w_at(t0, gx);
                    let wn = wv[0] * nrm[0] + wv[1] * nrm[1];
                    if t1 == usize::MAX {
                        for i in 0..6 {
                            let gi = sys.dof(t0, i);
                            if self.con[gi].is_some() {
                                continue;
                            }
                            let vi = eval_basis(&sys.bases[t0], i, gx);
                            if wn >= 0.0 || slip || (open_policy.is_some() && reservoir.is_none()) {
                                let normal_flux = match open_policy {
                                    Some(OpenBoundaryPolicy::DissipativeBackflow) => wn.max(0.0),
                                    _ => wn,
                                };
                                for j in 0..6 {
                                    let gj = sys.dof(t0, j);
                                    let uj = eval_basis(&sys.bases[t0], j, gx);
                                    push_banded(
                                        &mut bands,
                                        gi,
                                        gj,
                                        wq * normal_flux * (uj[0] * vi[0] + uj[1] * vi[1]),
                                        n,
                                        nb,
                                        init_cap,
                                    );
                                }
                            } else {
                                let gval = convection_boundary_trace(
                                    reservoir.or(prescribed).expect("admitted inflow samples"),
                                    fraction,
                                );
                                rhs_deltas
                                    .push((gi, -(wq * wn * (gval[0] * vi[0] + gval[1] * vi[1]))));
                            }
                        }
                        continue;
                    }
                    let up = if wn >= 0.0 { t0 } else { t1 };
                    let cells = [t0, t1];
                    let side_sign = [1.0f64, -1.0f64];
                    for (sa, &ta) in cells.iter().enumerate() {
                        for i in 0..6 {
                            let gi = sys.dof(ta, i);
                            if self.con[gi].is_some() {
                                continue;
                            }
                            let vi = eval_basis(&sys.bases[ta], i, gx);
                            for j in 0..6 {
                                let gj = sys.dof(up, j);
                                let uj = eval_basis(&sys.bases[up], j, gx);
                                push_banded(
                                    &mut bands,
                                    gi,
                                    gj,
                                    wq * wn * (uj[0] * vi[0] + uj[1] * vi[1]) * side_sign[sa],
                                    n,
                                    nb,
                                    init_cap,
                                );
                            }
                        }
                    }
                }
            }
            FluxTileChunk { bands, rhs_deltas }
        }
    }

    impl TileKernel for FluxAssembleKernel<'_> {
        type Out = Vec<FluxTileChunk>;

        fn tiles(&self) -> TilePlan {
            TilePlan::new("fs-flux:bdm1-p0-assemble", self.total_tiles as u64)
        }

        fn run(&self, tile: u64, _cx: &Cx<'_>) -> ControlFlow<Cancelled, Self::Out> {
            let idx = tile as usize;
            let chunk = if idx < self.n_cell_tiles {
                self.run_cell_tile(idx)
            } else if idx < self.n_cell_tiles + self.n_face_tiles {
                self.run_face_tile(idx - self.n_cell_tiles)
            } else if idx < self.n_cell_tiles + self.n_face_tiles + self.n_conv_cell_tiles {
                self.run_conv_cell_tile(idx - self.n_cell_tiles - self.n_face_tiles)
            } else {
                self.run_conv_face_tile(
                    idx - self.n_cell_tiles - self.n_face_tiles - self.n_conv_cell_tiles,
                )
            };
            ControlFlow::Continue(vec![chunk])
        }
    }

    let kernel = FluxAssembleKernel {
        system,
        params,
        symmetric_stress,
        con: &con,
        boundary,
        boundary_g: &boundary_g,
        cell_viscosity: cell_viscosity.as_deref(),
        cell_f: &cell_f,
        edge_viscosity: edge_viscosity.as_deref(),
        resistance,
        inertia_weights,
        inv_dt,
        uprev,
        history_rotation,
        advect,
        n_cell_tiles,
        n_face_tiles,
        n_conv_cell_tiles,
        total_tiles,
        num_bands,
    };

    let pool = cached_host_pool(active_workers);
    let gate = CancelGate::new();
    let (result, _report) = pool.run_with_gate(&kernel, &gate);
    let chunks = match result {
        Ok(chunks) => chunks,
        Err(RunError::WorkerSpawn { .. }) => return None,
        Err(other) => panic!("unexpected TilePool refusal during fs-flux assembly: {other}"),
    };

    // Fold RHS in exact serial tile order, then apply strong constraints last.
    let mut rhs = vec![0.0f64; n];
    for chunk in &chunks {
        for &(row, delta) in &chunk.rhs_deltas {
            rhs[row] += delta;
        }
    }
    let mut con_bands: Vec<TripletBand> =
        (0..num_bands).map(|_| TripletBand::with_capacity(0)).collect();
    for (d, c) in con.iter().enumerate() {
        if let Some(v) = c {
            push_banded(&mut con_bands, d, d, 1.0, n, num_bands, 32);
            rhs[d] = *v;
        }
    }

    // Finalize banded CSR in exact global serial insertion order.
    let bounds = band_bounds(n, num_bands);
    let mut tile_refs: Vec<&[TripletBand]> = Vec::with_capacity(chunks.len() + 1);
    for chunk in &chunks {
        tile_refs.push(chunk.bands.as_slice());
    }
    tile_refs.push(con_bands.as_slice());
    let matrix = assemble_banded_tiles(n, n, &bounds, &tile_refs);
    Some((matrix, rhs))
}
