//! Tiled parallel tetrahedral assembly and SoA matrix-free elastic operator
//! (`frankensim-rc-1109-root-3gc12.15.2`).
//!
//! - **Tiled assembly (`assemble_reference_mass_tiled`):** partitions elements
//!   into fixed [`ASSEMBLY_TILE`] tiles executed on [`fs_exec::TilePool`]
//!   (reusing a once-probed host [`fs_exec::PoolConfig`]) under the caller's
//!   [`fs_exec::Cx::cancel_gate`]. Each tile emits pre-banded SoA triplets
//!   (`TripletBand`) in ascending element order, and
//!   [`fs_sparse::assemble_banded_tiles_with_checkpoint`] finalizes row bands
//!   cooperatively on the caller's thread with zero flat-COO copy —
//!   bit-identical to serial assembly at every worker count.
//! - **SoA matrix-free operator ([`TetElasticSoaOperator`]):** stores element
//!   volumes, the three independent nodal shape gradients, symmetric 6×6 Mandel
//!   stiffness entries, and reduced DOF indices in structure-of-arrays buffers
//!   partitioned into fixed element shards (`num_shards = f(num_elements)` only,
//!   never dependent on worker count). Each shard accumulates into its own
//!   contiguous L2-local `[dof_lo..dof_hi)` slice and disjoint row bands merge
//!   shards in ascending shard order — bit-identical across worker counts on
//!   the same ISA.

use core::cell::Cell;
use core::ops::ControlFlow;
use std::sync::OnceLock;

use fs_exec::{Cancelled, Cx, PoolConfig, RunError, TileKernel, TilePlan, TilePool};
use fs_solver::op::{solver_workers, with_solver_workers};
use fs_solver::{LinearOp, OperatorApplyError};
use fs_sparse::{Csr, SparseBuildLimits, TripletBand, assemble_banded_tiles_with_checkpoint};

use super::{
    TetElasticAssembly, TetElasticError, TetGeometry, TetLinearElasticProblem, element_stiffness,
    free_dof_map, p1_tet_mass_scale, sparse_assembly_error, validate_connectivity,
};

/// Fixed element count per executor tile (independent of worker count so
/// tile plans and reductions stay deterministic across thread sweeps).
pub const ASSEMBLY_TILE: usize = 512;

/// Target elements per fixed SoA shard (pure function of mesh size, never of
/// worker count).
const SOA_SHARD_TARGET_ELEMS: usize = 2048;

/// Cap on fixed SoA shards so shard-merge memory stays small and L2-resident.
const SOA_MAX_SHARDS: usize = 32;

/// Sentinel stored in [`TetElasticSoaOperator`] for strongly fixed DOFs.
const FIXED_DOF: u32 = u32::MAX;

/// Symmetric 6×6 Mandel upper-triangle indexing (`21` independent scalars).
const SYM6_PAIRS: [(usize, usize); 21] = [
    (0, 0),
    (0, 1),
    (0, 2),
    (0, 3),
    (0, 4),
    (0, 5),
    (1, 1),
    (1, 2),
    (1, 3),
    (1, 4),
    (1, 5),
    (2, 2),
    (2, 3),
    (2, 4),
    (2, 5),
    (3, 3),
    (3, 4),
    (3, 5),
    (4, 4),
    (4, 5),
    (5, 5),
];

std::thread_local! {
    static ASSEMBLY_WORKERS: Cell<usize> = const { Cell::new(1) };
}

pub(super) fn cached_host_pool(workers: usize) -> TilePool {
    static HOST_CONFIG: OnceLock<PoolConfig> = OnceLock::new();
    let mut cfg = HOST_CONFIG
        .get_or_init(|| PoolConfig::for_host(1, 0))
        .clone();
    cfg.workers = workers.max(1);
    cfg.quantum_weights.clear();
    TilePool::new(cfg)
}

/// Run `f` with `workers` (at least 1) threads declared for tiled tetrahedral
/// assembly on this thread, restoring the previous count on return or unwind.
///
/// This is a scheduling budget only: every assembled CSR entry, mass total,
/// volume, quality metric, and refusal error is bit-identical across worker
/// counts on the same ISA.
pub fn with_assembly_workers<R>(workers: usize, f: impl FnOnce() -> R) -> R {
    struct Restore(usize);
    impl Drop for Restore {
        fn drop(&mut self) {
            ASSEMBLY_WORKERS.with(|slot| slot.set(self.0));
        }
    }
    let normalized = workers.max(1);
    let _restore = Restore(ASSEMBLY_WORKERS.with(|slot| slot.replace(normalized)));
    f()
}

/// Active assembly worker count on this thread (`1` when undeclared).
#[must_use]
pub fn assembly_workers() -> usize {
    ASSEMBLY_WORKERS.with(Cell::get)
}

/// Run `f` with `workers` (at least 1) threads active for BOTH tiled solid
/// assembly and downstream `fs-solver` Krylov SpMV/inner products, restoring
/// both budgets on return or unwind.
pub fn with_parallel_workers<R>(workers: usize, f: impl FnOnce() -> R) -> R {
    with_assembly_workers(workers, || with_solver_workers(workers, f))
}

#[inline]
pub(super) fn band_bounds(nrows: usize, num_bands: usize) -> Vec<usize> {
    let mut bounds = Vec::with_capacity(num_bands + 1);
    for b in 0..=num_bands {
        let bound = ((b as u128) * (nrows as u128)).div_ceil(num_bands as u128) as usize;
        bounds.push(bound);
    }
    bounds
}

#[inline]
pub(super) fn band_of_row(row: usize, nrows: usize, num_bands: usize) -> usize {
    (((row as u128) * (num_bands as u128)) / (nrows as u128)) as usize
}

struct AssembleTileChunk {
    first_error: Option<TetElasticError>,
    stiff_bands: Vec<TripletBand>,
    mass_bands: Vec<TripletBand>,
    volumes: Vec<f64>,
    element_masses: Vec<f64>,
    touched_nodes: Vec<usize>,
    min_scaled_jacobian: f64,
}

struct TetAssembleKernel<'a> {
    problem: &'a TetLinearElasticProblem<'a>,
    nodal_density: Option<&'a [f64]>,
    reduced_of: &'a [Option<usize>],
    n_free: usize,
    num_bands: usize,
}

impl TileKernel for TetAssembleKernel<'_> {
    type Out = Vec<AssembleTileChunk>;

    fn tiles(&self) -> TilePlan {
        let count = self.problem.tetrahedra.len().div_ceil(ASSEMBLY_TILE);
        TilePlan::new("fs-solid:tet-linear-elastic-assemble", count as u64)
    }

    fn run(&self, tile: u64, cx: &Cx<'_>) -> ControlFlow<Cancelled, Self::Out> {
        if cx.checkpoint().is_err() {
            return ControlFlow::Break(Cancelled);
        }
        let ne = self.problem.tetrahedra.len();
        let lo = (tile as usize).saturating_mul(ASSEMBLY_TILE).min(ne);
        let hi = lo.saturating_add(ASSEMBLY_TILE).min(ne);
        let len = hi - lo;
        let nb = self.num_bands;
        let nf = self.n_free;

        let mut chunk = AssembleTileChunk {
            first_error: None,
            stiff_bands: (0..nb)
                .map(|_| TripletBand::with_capacity((len * 96) / nb + 64))
                .collect(),
            mass_bands: (0..nb)
                .map(|_| TripletBand::with_capacity((len * 48) / nb + 32))
                .collect(),
            volumes: Vec::with_capacity(len),
            element_masses: Vec::with_capacity(len),
            touched_nodes: Vec::with_capacity(len * 4),
            min_scaled_jacobian: f64::INFINITY,
        };

        for (offset, element) in (lo..hi).enumerate() {
            if offset % 64 == 0 && cx.checkpoint().is_err() {
                return ControlFlow::Break(Cancelled);
            }
            let tet = &self.problem.tetrahedra[element];
            if let Err(err) = validate_connectivity(element, tet, self.problem.nodes_m.len()) {
                chunk.first_error = Some(err);
                break;
            }
            chunk.touched_nodes.extend_from_slice(tet);
            let points = tet.map(|node| self.problem.nodes_m[node]);
            let geometry = match TetGeometry::try_new(
                element,
                points,
                self.problem.budget.minimum_scaled_jacobian,
            ) {
                Ok(g) => g,
                Err(err) => {
                    chunk.first_error = Some(err);
                    break;
                }
            };
            chunk.min_scaled_jacobian = chunk.min_scaled_jacobian.min(geometry.scaled_jacobian);
            chunk.volumes.push(geometry.volume);

            let material = self.problem.materials.at(element);
            let ke = element_stiffness(&geometry, material);
            let graded_mass = match self.nodal_density {
                Some(density) => match crate::inertia::p1_tet_nodal_mass(
                    geometry.volume,
                    tet.map(|node| density[node]),
                ) {
                    Ok(local) => Some(local),
                    Err(_) => {
                        chunk.first_error = Some(TetElasticError::InvalidMaterial {
                            what: "nodal density yields unrepresentable consistent reference mass",
                        });
                        break;
                    }
                },
                None => None,
            };
            let uniform_mass_scale = p1_tet_mass_scale(geometry.volume, material.density_kg_m3);
            let elem_mass = graded_mass.as_ref().map_or(
                material.density_kg_m3 * geometry.volume,
                |local| local.mass_kg,
            );
            chunk.element_masses.push(elem_mass);

            for local_row in 0..12 {
                let full_row = 3 * tet[local_row / 3] + local_row % 3;
                let Some(row) = self.reduced_of[full_row] else {
                    continue;
                };
                let b = band_of_row(row, nf, nb);
                let sb = &mut chunk.stiff_bands[b];
                let mb = &mut chunk.mass_bands[b];
                for local_col in 0..12 {
                    let full_col = 3 * tet[local_col / 3] + local_col % 3;
                    let Some(col) = self.reduced_of[full_col] else {
                        continue;
                    };
                    let stiffness_value = ke[local_row][local_col];
                    if stiffness_value != 0.0 {
                        sb.push(row, col, stiffness_value);
                    }
                    let mass_value = if local_row % 3 != local_col % 3 {
                        0.0
                    } else if let Some(local) = &graded_mass {
                        local.coefficients[local_row / 3][local_col / 3]
                    } else {
                        uniform_mass_scale * if local_row == local_col { 2.0 } else { 1.0 }
                    };
                    if mass_value != 0.0 {
                        mb.push(row, col, mass_value);
                    }
                }
            }
        }

        ControlFlow::Continue(vec![chunk])
    }
}

pub(super) fn assemble_reference_mass_tiled(
    problem: &TetLinearElasticProblem<'_>,
    nodal_density: Option<&[f64]>,
    workers: usize,
    cx: &Cx<'_>,
) -> Result<TetElasticAssembly, TetElasticError> {
    cx.checkpoint().map_err(|_| TetElasticError::Cancelled)?;
    problem.validate_budget()?;
    problem.materials.validate(problem.tetrahedra.len())?;
    if let Some(densities) = nodal_density {
        if densities.len() != problem.nodes_m.len() {
            return Err(TetElasticError::InvalidMaterial {
                what: "one reference density per mesh node required",
            });
        }
        for (node, &density) in densities.iter().enumerate() {
            if node % 256 == 0 {
                cx.checkpoint().map_err(|_| TetElasticError::Cancelled)?;
            }
            if !density.is_finite() || density <= 0.0 {
                return Err(TetElasticError::InvalidMaterial {
                    what: "nodal reference densities must be positive and finite",
                });
            }
        }
    }

    let (free_dofs, reduced_of) = free_dof_map(
        problem.nodes_m.len(),
        problem.fixed_dofs,
        problem.budget.maximum_free_dofs,
    )?;
    if free_dofs.is_empty() {
        return Err(TetElasticError::NoFreeDofs);
    }

    let n = free_dofs.len();
    let host = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
    let active_workers = workers.max(1).min(host);
    let num_bands = active_workers.min(n).max(1);

    let kernel = TetAssembleKernel {
        problem,
        nodal_density,
        reduced_of: &reduced_of,
        n_free: n,
        num_bands,
    };
    let pool = cached_host_pool(active_workers);
    let (result, _report) = pool.run_with_gate(&kernel, cx.cancel_gate());
    let chunks = match result {
        Ok(chunks) => chunks,
        Err(RunError::Cancelled { .. }) => return Err(TetElasticError::Cancelled),
        Err(RunError::WorkerSpawn { .. }) => {
            return problem.assemble_reference_mass_serial(nodal_density, cx);
        }
        Err(other) => {
            panic!("unexpected TilePool refusal during tetrahedral assembly: {other}");
        }
    };

    // Pass 1: preserve exact element-order error reporting & mass accumulation
    // so refusals match the serial assembler identically.
    let mut total_mass_kg = 0.0_f64;
    let mut minimum_scaled_jacobian = f64::INFINITY;
    let mut incident = vec![false; problem.nodes_m.len()];
    let mut element_volumes_m3 = Vec::with_capacity(problem.tetrahedra.len());
    for chunk in &chunks {
        for &m in &chunk.element_masses {
            total_mass_kg += m;
            if nodal_density.is_some() && !total_mass_kg.is_finite() {
                return Err(TetElasticError::InvalidMaterial {
                    what: "total reference mass is unrepresentable",
                });
            }
        }
        if let Some(err) = &chunk.first_error {
            return Err(err.clone());
        }
        minimum_scaled_jacobian = minimum_scaled_jacobian.min(chunk.min_scaled_jacobian);
        for &node in &chunk.touched_nodes {
            incident[node] = true;
        }
        element_volumes_m3.extend_from_slice(&chunk.volumes);
    }

    if let Some(node) = incident.iter().position(|seen| !seen) {
        return Err(TetElasticError::UnreferencedNode { node });
    }
    cx.checkpoint().map_err(|_| TetElasticError::Cancelled)?;

    // Pass 2: finalize stiffness and mass cooperatively from per-tile row bands
    // (zero flat-COO copy; ascending tile order preserves exact duplicate
    // accumulation sequence). Publish only the complete, uncancelled pair.
    let bounds = band_bounds(n, num_bands);
    let stiff_refs: Vec<&[TripletBand]> = chunks.iter().map(|c| c.stiff_bands.as_slice()).collect();
    let mass_refs: Vec<&[TripletBand]> = chunks.iter().map(|c| c.mass_bands.as_slice()).collect();
    let (stiffness, mass) =
        finalize_reference_mass_bands(n, &bounds, &stiff_refs, &mass_refs, || {
            cx.checkpoint().map_err(|_| TetElasticError::Cancelled)
        })?;

    Ok(TetElasticAssembly {
        stiffness,
        mass,
        free_dofs,
        total_mass_kg,
        minimum_scaled_jacobian,
        element_volumes_m3,
    })
}

fn finalize_reference_mass_bands(
    n: usize,
    bounds: &[usize],
    stiffness_tiles: &[&[TripletBand]],
    mass_tiles: &[&[TripletBand]],
    mut checkpoint: impl FnMut() -> Result<(), TetElasticError>,
) -> Result<(Csr, Csr), TetElasticError> {
    // TetAssemblyBudget admits mesh structure, not sparse payload bytes or work.
    let limits = SparseBuildLimits::UNLIMITED;
    let stiffness = assemble_banded_tiles_with_checkpoint(
        n,
        n,
        bounds,
        stiffness_tiles,
        limits,
        &mut checkpoint,
    )
    .map_err(sparse_assembly_error)?;
    checkpoint()?;
    let mass =
        assemble_banded_tiles_with_checkpoint(n, n, bounds, mass_tiles, limits, &mut checkpoint)
            .map_err(sparse_assembly_error)?;
    checkpoint()?;
    Ok((stiffness, mass))
}

/// Fixed element shard geometry for [`TetElasticSoaOperator`].
///
/// Determined solely by element count and mesh connectivity (never by worker
/// count), so shard-local accumulation followed by ascending-shard merge is
/// bit-identical across all worker counts.
#[derive(Debug, Clone, Copy)]
struct SoaShard {
    elem_lo: usize,
    elem_hi: usize,
    dof_lo: usize,
    dof_hi: usize,
}

/// Structure-of-Arrays (SoA) matrix-free 3-D tetrahedral elastic stiffness
/// operator (`y = K u`), evaluating element internal forces over fixed shards
/// with L2-local accumulators and parallel row-band reduction.
///
/// Implements [`LinearOp`] directly (including cooperative
/// [`LinearOp::apply_controlled`]) so Krylov solvers (`CgState`, `checked_cg`,
/// `MinresState`, `FgmresState`) can solve large linear-elastic systems
/// without assembling a global CSR matrix. Shard count and merge order depend
/// solely on the mesh, making [`LinearOp::apply`] bit-identical across worker
/// counts on the same ISA.
#[derive(Debug, Clone)]
pub struct TetElasticSoaOperator {
    n_free: usize,
    num_elements: usize,
    free_dofs: Vec<usize>,
    volumes: Vec<f64>,
    /// Independent shape gradients for local vertices 1, 2, 3 (vertex 0 follows
    /// from partition of unity, cutting gradient traffic by 25%).
    gx: [Vec<f64>; 3],
    gy: [Vec<f64>; 3],
    gz: [Vec<f64>; 3],
    /// Symmetric upper triangle of each element's 6×6 Mandel stiffness tensor.
    mandel_sym: [Vec<f64>; 21],
    /// Reduced free-DOF index per local DOF (`0..12`), or `u32::MAX` if fixed.
    dofs: [Vec<u32>; 12],
    /// Fixed element shards with contiguous `[dof_lo..dof_hi)` bounding spans.
    shards: Vec<SoaShard>,
}

impl TetElasticSoaOperator {
    /// Build a validated SoA matrix-free operator from a
    /// [`TetLinearElasticProblem`].
    ///
    /// Applies the exact same budget, connectivity, quality, and
    /// unreferenced-node checks as [`TetLinearElasticProblem::assemble`].
    ///
    /// # Errors
    /// Propagates any [`TetElasticError`] from geometry, budget, material, or
    /// cancellation checks.
    pub fn try_from_problem(
        problem: &TetLinearElasticProblem<'_>,
        cx: &Cx<'_>,
    ) -> Result<Self, TetElasticError> {
        cx.checkpoint().map_err(|_| TetElasticError::Cancelled)?;
        problem.validate_budget()?;
        problem.materials.validate(problem.tetrahedra.len())?;

        let (free_dofs, reduced_of) = free_dof_map(
            problem.nodes_m.len(),
            problem.fixed_dofs,
            problem.budget.maximum_free_dofs,
        )?;
        if free_dofs.is_empty() {
            return Err(TetElasticError::NoFreeDofs);
        }
        if u32::try_from(free_dofs.len()).is_err() || free_dofs.len() == FIXED_DOF as usize {
            return Err(TetElasticError::SizeOverflow);
        }

        let ne = problem.tetrahedra.len();
        let mut incident = vec![false; problem.nodes_m.len()];
        let mut volumes = Vec::with_capacity(ne);
        let mut gx: [Vec<f64>; 3] = core::array::from_fn(|_| Vec::with_capacity(ne));
        let mut gy: [Vec<f64>; 3] = core::array::from_fn(|_| Vec::with_capacity(ne));
        let mut gz: [Vec<f64>; 3] = core::array::from_fn(|_| Vec::with_capacity(ne));
        let mut mandel_sym: [Vec<f64>; 21] = core::array::from_fn(|_| Vec::with_capacity(ne));
        let mut dofs: [Vec<u32>; 12] = core::array::from_fn(|_| Vec::with_capacity(ne));

        for (element, tet) in problem.tetrahedra.iter().enumerate() {
            if element % ASSEMBLY_TILE == 0 {
                cx.checkpoint().map_err(|_| TetElasticError::Cancelled)?;
            }
            validate_connectivity(element, tet, problem.nodes_m.len())?;
            for &node in tet {
                incident[node] = true;
            }
            let points = tet.map(|node| problem.nodes_m[node]);
            let geometry =
                TetGeometry::try_new(element, points, problem.budget.minimum_scaled_jacobian)?;
            volumes.push(geometry.volume);
            for a in 0..3 {
                gx[a].push(geometry.gradients[a + 1][0]);
                gy[a].push(geometry.gradients[a + 1][1]);
                gz[a].push(geometry.gradients[a + 1][2]);
            }
            let d = problem.materials.at(element).stiffness_mandel_pa;
            for (slot, &(r, c)) in SYM6_PAIRS.iter().enumerate() {
                mandel_sym[slot].push(d[r][c]);
            }
            for local_dof in 0..12 {
                let full_dof = 3 * tet[local_dof / 3] + local_dof % 3;
                let reduced = reduced_of[full_dof].map_or(FIXED_DOF, |idx| idx as u32);
                dofs[local_dof].push(reduced);
            }
        }
        if let Some(node) = incident.iter().position(|seen| !seen) {
            return Err(TetElasticError::UnreferencedNode { node });
        }

        let num_shards = (ne.div_ceil(SOA_SHARD_TARGET_ELEMS)).clamp(1, SOA_MAX_SHARDS);
        let elems_per_shard = ne.div_ceil(num_shards);
        let mut shards = Vec::with_capacity(num_shards);
        let mut elem_lo = 0usize;
        while elem_lo < ne {
            let elem_hi = (elem_lo + elems_per_shard).min(ne);
            let mut min_dof = usize::MAX;
            let mut max_dof = 0usize;
            for e in elem_lo..elem_hi {
                for dof_col in &dofs {
                    let idx = dof_col[e];
                    if idx != FIXED_DOF {
                        let u = idx as usize;
                        min_dof = min_dof.min(u);
                        max_dof = max_dof.max(u + 1);
                    }
                }
            }
            let (dof_lo, dof_hi) = if min_dof == usize::MAX {
                (0, 0)
            } else {
                (min_dof, max_dof)
            };
            shards.push(SoaShard {
                elem_lo,
                elem_hi,
                dof_lo,
                dof_hi,
            });
            elem_lo = elem_hi;
        }

        Ok(Self {
            n_free: free_dofs.len(),
            num_elements: ne,
            free_dofs,
            volumes,
            gx,
            gy,
            gz,
            mandel_sym,
            dofs,
            shards,
        })
    }

    /// Number of stored tetrahedral elements.
    #[must_use]
    pub const fn element_count(&self) -> usize {
        self.num_elements
    }

    /// Free displacement DOFs mapped by this operator.
    #[must_use]
    pub fn free_dofs(&self) -> &[usize] {
        &self.free_dofs
    }

    #[inline]
    fn accumulate_shard(&self, shard: SoaShard, x: &[f64], buf: &mut [f64]) {
        let inv_sqrt2 = core::f64::consts::FRAC_1_SQRT_2;
        let dof_lo = shard.dof_lo;
        for e in shard.elem_lo..shard.elem_hi {
            let mut d_idx = [FIXED_DOF; 12];
            let mut u = [0.0_f64; 12];
            for k in 0..12 {
                let idx = self.dofs[k][e];
                d_idx[k] = idx;
                if idx != FIXED_DOF {
                    u[k] = x[idx as usize];
                }
            }

            let mut eps = [0.0_f64; 6];
            for a in 0..3 {
                let gxa = self.gx[a][e];
                let gya = self.gy[a][e];
                let gza = self.gz[a][e];
                let node = a + 1;
                let dux = u[3 * node] - u[0];
                let duy = u[3 * node + 1] - u[1];
                let duz = u[3 * node + 2] - u[2];
                eps[0] = gxa.mul_add(dux, eps[0]);
                eps[1] = gya.mul_add(duy, eps[1]);
                eps[2] = gza.mul_add(duz, eps[2]);
                eps[3] = (gya * inv_sqrt2).mul_add(dux, (gxa * inv_sqrt2).mul_add(duy, eps[3]));
                eps[4] = (gza * inv_sqrt2).mul_add(duy, (gya * inv_sqrt2).mul_add(duz, eps[4]));
                eps[5] = (gza * inv_sqrt2).mul_add(dux, (gxa * inv_sqrt2).mul_add(duz, eps[5]));
            }

            let mut sig = [0.0_f64; 6];
            for (slot, &(r, c)) in SYM6_PAIRS.iter().enumerate() {
                let coeff = self.mandel_sym[slot][e];
                sig[r] = coeff.mul_add(eps[c], sig[r]);
                if r != c {
                    sig[c] = coeff.mul_add(eps[r], sig[c]);
                }
            }

            let vol = self.volumes[e];
            let mut f = [0.0_f64; 12];
            for a in 0..3 {
                let gxa = self.gx[a][e];
                let gya = self.gy[a][e];
                let gza = self.gz[a][e];
                let node = a + 1;
                let fx = vol
                    * gxa.mul_add(
                        sig[0],
                        (gya * inv_sqrt2).mul_add(sig[3], (gza * inv_sqrt2) * sig[5]),
                    );
                let fy = vol
                    * gya.mul_add(
                        sig[1],
                        (gxa * inv_sqrt2).mul_add(sig[3], (gza * inv_sqrt2) * sig[4]),
                    );
                let fz = vol
                    * gza.mul_add(
                        sig[2],
                        (gya * inv_sqrt2).mul_add(sig[4], (gxa * inv_sqrt2) * sig[5]),
                    );
                f[3 * node] = fx;
                f[3 * node + 1] = fy;
                f[3 * node + 2] = fz;
                f[0] -= fx;
                f[1] -= fy;
                f[2] -= fz;
            }
            for k in 0..12 {
                let idx = d_idx[k];
                if idx != FIXED_DOF {
                    buf[idx as usize - dof_lo] += f[k];
                }
            }
        }
    }

    fn apply_serial_fixed_shards(&self, x: &[f64], y: &mut [f64]) {
        y.fill(0.0);
        let max_span = self
            .shards
            .iter()
            .map(|s| s.dof_hi - s.dof_lo)
            .max()
            .unwrap_or(0);
        let mut scratch = vec![0.0_f64; max_span];
        for &shard in &self.shards {
            let span = shard.dof_hi - shard.dof_lo;
            if span == 0 {
                continue;
            }
            let buf = &mut scratch[..span];
            buf.fill(0.0);
            self.accumulate_shard(shard, x, buf);
            for (dst, &val) in y[shard.dof_lo..shard.dof_hi].iter_mut().zip(buf.iter()) {
                *dst += val;
            }
        }
    }

    /// Matrix-free stiffness action `y = K x` with an explicit worker count.
    ///
    /// Bit-identical across all worker counts `workers >= 1`.
    pub fn apply_with_workers(&self, x: &[f64], y: &mut [f64], workers: usize) {
        assert_eq!(x.len(), self.n_free, "soa apply: x length mismatch");
        assert_eq!(y.len(), self.n_free, "soa apply: y length mismatch");
        if self.num_elements == 0 {
            y.fill(0.0);
            return;
        }
        let host = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
        let active_workers = workers.max(1).min(self.shards.len()).min(host);
        if active_workers <= 1 {
            self.apply_serial_fixed_shards(x, y);
            return;
        }

        // Phase 1: compute each fixed shard into its own L2-local contiguous
        // slice in parallel across scoped workers (zero topology re-probe).
        let mut shard_bufs: Vec<Vec<f64>> = self
            .shards
            .iter()
            .map(|s| vec![0.0_f64; s.dof_hi - s.dof_lo])
            .collect();
        let shards_per_worker = self.shards.len().div_ceil(active_workers);
        std::thread::scope(|scope| {
            let mut rest = shard_bufs.as_mut_slice();
            let mut s_lo = 0usize;
            while s_lo < self.shards.len() {
                let s_hi = (s_lo + shards_per_worker).min(self.shards.len());
                let (mine, tail) = rest.split_at_mut(s_hi - s_lo);
                rest = tail;
                let shard_slice = &self.shards[s_lo..s_hi];
                scope.spawn(move || {
                    for (&shard, buf) in shard_slice.iter().zip(mine.iter_mut()) {
                        if !buf.is_empty() {
                            self.accumulate_shard(shard, x, buf);
                        }
                    }
                });
                s_lo = s_hi;
            }
        });

        // Phase 2: fold shards in ascending shard index order over disjoint
        // contiguous row slices of `y` in parallel.
        let merge_workers = active_workers.min(self.n_free.max(1));
        let rows_per_worker = self.n_free.div_ceil(merge_workers);
        std::thread::scope(|scope| {
            let mut rest = y;
            let mut r_lo = 0usize;
            while r_lo < self.n_free {
                let r_hi = (r_lo + rows_per_worker).min(self.n_free);
                let (mine, tail) = rest.split_at_mut(r_hi - r_lo);
                rest = tail;
                let shards_ref = &self.shards;
                let bufs_ref = &shard_bufs;
                scope.spawn(move || {
                    mine.fill(0.0);
                    for (shard, buf) in shards_ref.iter().zip(bufs_ref.iter()) {
                        let ov_lo = r_lo.max(shard.dof_lo);
                        let ov_hi = r_hi.min(shard.dof_hi);
                        if ov_lo < ov_hi {
                            let dst = &mut mine[(ov_lo - r_lo)..(ov_hi - r_lo)];
                            let src = &buf[(ov_lo - shard.dof_lo)..(ov_hi - shard.dof_lo)];
                            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                                *d += s;
                            }
                        }
                    }
                });
                r_lo = r_hi;
            }
        });
    }
}

impl LinearOp for TetElasticSoaOperator {
    fn n(&self) -> usize {
        self.n_free
    }

    fn apply(&self, x: &[f64], y: &mut [f64]) {
        let workers = solver_workers().max(assembly_workers());
        self.apply_with_workers(x, y, workers);
    }

    fn apply_controlled(
        &self,
        x: &[f64],
        y: &mut [f64],
        cancelled: &mut dyn FnMut() -> bool,
    ) -> Result<(), OperatorApplyError> {
        if x.len() != self.n_free {
            return Err(OperatorApplyError::DimensionMismatch {
                buffer: "input",
                expected: self.n_free,
                actual: x.len(),
            });
        }
        if y.len() != self.n_free {
            return Err(OperatorApplyError::DimensionMismatch {
                buffer: "output",
                expected: self.n_free,
                actual: y.len(),
            });
        }
        if cancelled() {
            return Err(OperatorApplyError::Interrupted);
        }
        let max_span = self
            .shards
            .iter()
            .map(|s| s.dof_hi - s.dof_lo)
            .max()
            .unwrap_or(0);
        let mut staged = vec![0.0_f64; self.n_free];
        let mut scratch = vec![0.0_f64; max_span];
        for &shard in &self.shards {
            if cancelled() {
                return Err(OperatorApplyError::Interrupted);
            }
            let span = shard.dof_hi - shard.dof_lo;
            if span == 0 {
                continue;
            }
            let buf = &mut scratch[..span];
            buf.fill(0.0);
            self.accumulate_shard(shard, x, buf);
            for (dst, &val) in staged[shard.dof_lo..shard.dof_hi]
                .iter_mut()
                .zip(buf.iter())
            {
                *dst += val;
            }
        }
        if cancelled() {
            return Err(OperatorApplyError::Interrupted);
        }
        y.copy_from_slice(&staged);
        Ok(())
    }

    fn apply_transpose(&self, x: &[f64], y: &mut [f64]) {
        // Linear elastic stiffness K = sum_e V_e B_e^T C_e B_e is symmetric
        // because every admitted Mandel tensor C_e is symmetric.
        self.apply(x, y);
    }

    fn apply_transpose_controlled(
        &self,
        x: &[f64],
        y: &mut [f64],
        cancelled: &mut dyn FnMut() -> bool,
    ) -> Result<(), OperatorApplyError> {
        self.apply_controlled(x, y, cancelled)
    }
}

#[cfg(test)]
mod tests {
    use super::super::{
        TetAssemblyBudget, TetElasticMaterial, TetMaterialField, finalize_reference_mass_coo,
    };
    use super::*;
    use fs_alloc::{ArenaConfig, ArenaPool};
    use fs_exec::{Budget, CancelGate, ExecMode, StreamKey};
    use fs_sparse::{Coo, assemble_banded_tiles};

    fn with_cx<R>(gate: &CancelGate, f: impl FnOnce(&Cx<'_>) -> R) -> R {
        let pool = ArenaPool::new(ArenaConfig::default());
        pool.scope(|arena| {
            let cx = Cx::new(
                gate,
                arena,
                StreamKey {
                    seed: 0,
                    kernel_id: 0,
                    tile: 0,
                    iteration: 0,
                },
                Budget::INFINITE,
                ExecMode::Deterministic,
            );
            f(&cx)
        })
    }

    fn assert_same_csr(actual: &Csr, expected: &Csr) {
        assert_eq!(
            (actual.nrows(), actual.ncols()),
            (expected.nrows(), expected.ncols())
        );
        assert_eq!(actual.row_ptr(), expected.row_ptr());
        assert_eq!(actual.col_idx(), expected.col_idx());
        let bits = |matrix: &Csr| {
            matrix
                .values()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        };
        assert_eq!(bits(actual), bits(expected));
    }

    #[test]
    fn reference_mass_finalizers_preserve_bits_and_late_cancellation() {
        // Two adjoining tetrahedra share matrix entries and exercise duplicate
        // reduction after support elimination, with uniform and graded mass.
        let nodes = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
        ];
        let tets = [[0, 1, 2, 3], [1, 2, 3, 4]];
        let density = [2100.0, 2300.0, 2700.0, 3100.0, 3700.0];
        let material = TetElasticMaterial::try_new(2700.0, 70.0e9, 0.27, [7; 32]).unwrap();
        let problem = TetLinearElasticProblem {
            nodes_m: &nodes,
            tetrahedra: &tets,
            materials: TetMaterialField::Uniform(&material),
            fixed_dofs: &[0, 1, 2],
            budget: TetAssemblyBudget::standard(),
        };
        let (free_dofs, reduced_of) = free_dof_map(nodes.len(), problem.fixed_dofs, 15).unwrap();
        let n = free_dofs.len();
        let bounds = band_bounds(n, 2);
        for nodal_density in [None, Some(density.as_slice())] {
            let kernel = TetAssembleKernel {
                problem: &problem,
                nodal_density,
                reduced_of: &reduced_of,
                n_free: n,
                num_bands: 2,
            };
            let chunks = match with_cx(&CancelGate::new(), |cx| kernel.run(0, cx)) {
                ControlFlow::Continue(chunks) => chunks,
                ControlFlow::Break(_) => panic!("live fixture cancelled"),
            };
            assert!(chunks.iter().all(|chunk| chunk.first_error.is_none()));
            let stiff_refs: Vec<&[TripletBand]> =
                chunks.iter().map(|c| c.stiff_bands.as_slice()).collect();
            let mass_refs: Vec<&[TripletBand]> =
                chunks.iter().map(|c| c.mass_bands.as_slice()).collect();
            let mut stiffness_coo = Coo::new(n, n);
            let mut mass_coo = Coo::new(n, n);
            for (tiles, coo) in [
                (&stiff_refs, &mut stiffness_coo),
                (&mass_refs, &mut mass_coo),
            ] {
                for tile in tiles {
                    for band in *tile {
                        for ((&row, &col), &value) in
                            band.rows.iter().zip(&band.cols).zip(&band.vals)
                        {
                            coo.push(row, col, value);
                        }
                    }
                }
            }
            let expected_stiffness = stiffness_coo.assemble();
            let expected_mass = mass_coo.assemble();
            assert_same_csr(
                &assemble_banded_tiles(n, n, &bounds, &stiff_refs),
                &expected_stiffness,
            );
            assert_same_csr(
                &assemble_banded_tiles(n, n, &bounds, &mass_refs),
                &expected_mass,
            );
            let serial = with_cx(&CancelGate::new(), |cx| {
                problem.assemble_reference_mass_serial(nodal_density, cx)
            })
            .unwrap();
            assert_same_csr(&serial.stiffness, &expected_stiffness);
            assert_same_csr(&serial.mass, &expected_mass);

            for banded in [false, true] {
                let mut stiffness_polls = 0;
                let count_stiffness = || {
                    stiffness_polls += 1;
                    Ok::<(), TetElasticError>(())
                };
                if banded {
                    assemble_banded_tiles_with_checkpoint(
                        n,
                        n,
                        &bounds,
                        &stiff_refs,
                        SparseBuildLimits::UNLIMITED,
                        count_stiffness,
                    )
                    .unwrap();
                } else {
                    stiffness_coo
                        .assemble_with_checkpoint(SparseBuildLimits::UNLIMITED, count_stiffness)
                        .unwrap();
                }
                let finalize = |checkpoint: &mut dyn FnMut() -> Result<(), TetElasticError>| {
                    if banded {
                        finalize_reference_mass_bands(
                            n,
                            &bounds,
                            &stiff_refs,
                            &mass_refs,
                            checkpoint,
                        )
                    } else {
                        finalize_reference_mass_coo(&stiffness_coo, &mass_coo, checkpoint)
                    }
                };
                let mut total_polls = 0;
                let (stiffness, mass) = finalize(&mut || {
                    total_polls += 1;
                    Ok(())
                })
                .unwrap();
                assert_same_csr(&stiffness, &expected_stiffness);
                assert_same_csr(&mass, &expected_mass);
                let mass_polls = total_polls - stiffness_polls - 2;
                assert!(stiffness_polls >= 4 && mass_polls >= 4);
                // Each stop is after construction has begun: inside stiffness,
                // between the matrices, inside mass, and at pair publication.
                for stop in [
                    stiffness_polls / 2,
                    stiffness_polls + 1,
                    stiffness_polls + 1 + mass_polls / 2,
                    total_polls,
                ] {
                    let gate = CancelGate::new();
                    let mut polls = 0;
                    let refused = with_cx(&gate, |cx| {
                        finalize(&mut || {
                            polls += 1;
                            if polls == stop {
                                gate.request();
                            }
                            cx.checkpoint().map_err(|_| TetElasticError::Cancelled)
                        })
                    });
                    assert_eq!(refused.unwrap_err(), TetElasticError::Cancelled);
                    assert_eq!(polls, stop);
                }
                let (stiffness, mass) = finalize(&mut || Ok(())).unwrap();
                assert_same_csr(&stiffness, &expected_stiffness);
                assert_same_csr(&mass, &expected_mass);
            }
        }
    }

    #[test]
    fn reference_mass_finalizers_refuse_invalid_storage_and_overflow() {
        let mut valid = TripletBand::with_capacity(1);
        valid.push(0, 0, 1.0);
        let mut invalid = TripletBand::with_capacity(1);
        invalid.push(0, 1, 1.0);
        // Stiffness succeeds; malformed mass must still refuse the entire pair.
        let error =
            finalize_reference_mass_bands(1, &[0, 1], &[&[valid]], &[&[invalid]], || Ok(()))
                .unwrap_err();
        assert!(matches!(
            error,
            TetElasticError::InvalidSparseGeometry { .. }
        ));
        assert_eq!(
            finalize_reference_mass_bands(usize::MAX, &[0, usize::MAX], &[], &[], || Ok(()))
                .unwrap_err(),
            TetElasticError::SizeOverflow,
        );
        let oversized = Coo::new(usize::MAX, usize::MAX);
        assert_eq!(
            finalize_reference_mass_coo(&oversized, &oversized, || Ok(())).unwrap_err(),
            TetElasticError::SizeOverflow,
        );
    }
}
