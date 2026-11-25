//! The shared isoparametric integration/assembly path for tetrahedra and hexes.
//! Local upper triangles, Mandel arithmetic and COO insertion retain the
//! original TET10 operation order. Geometry and reference rules are inputs.
use core::ops::ControlFlow;

use super::parallel::{assembly_workers, band_bounds, band_of_row, cached_host_pool};
use super::{
    QuadraticThermalStrainField, TetAssemblyBudget, TetElasticAssembly, TetElasticError,
    TetMaterialField, TetThermalLoad, free_dof_map, hash_usize,
};
use crate::linear::Formulation;
use fs_blake3::DomainHasher;
use fs_exec::{Cancelled, Cx, RunError, TileKernel, TilePlan};
use fs_sparse::{Coo, TripletBand, assemble_banded_tiles};

/// Fixed element count per executor tile for higher-order isoparametric
/// assembly (`hex8`, `tet10`, `hex20`, `hex27`). Pure function of element
/// family, never of worker count.
const ISOPARAMETRIC_ASSEMBLY_TILE: usize = 32;

pub(super) mod acceleration;
pub(super) mod thermal_field;

pub(super) struct Point<const N: usize> {
    pub shapes: [f64; N],
    pub gradients: [[f64; 3]; N],
    pub determinant: f64,
    pub scaled_jacobian: f64,
}

pub(super) fn assemble<const N: usize, const D: usize, R: Copy + Sync>(
    nodes_m: &[[f64; 3]],
    elements: &[[usize; N]],
    materials: TetMaterialField<'_>,
    material_samples: Option<QuadraticThermalStrainField<'_>>,
    fixed_dofs: &[usize],
    budget: TetAssemblyBudget,
    stiffness_rule: &[(R, f64)],
    mass_rule: &[(R, f64)],
    evaluate: impl Fn([[f64; 3]; N], R, usize, usize) -> Result<Point<N>, TetElasticError> + Sync,
    reference_density: impl Fn(usize, R) -> Option<f64> + Sync,
    cx: &Cx<'_>,
) -> Result<TetElasticAssembly, TetElasticError> {
    assemble_with_formulation::<N, D, R>(
        nodes_m,
        elements,
        materials,
        material_samples,
        fixed_dofs,
        budget,
        Formulation::Standard,
        stiffness_rule,
        mass_rule,
        evaluate,
        reference_density,
        cx,
    )
}

/// The optional B-bar projection changes only the strain columns; material
/// coupling, upper-triangle assembly, constraint elimination and mass retain
/// the same owners. The Standard branch retains its original arithmetic.
///
/// When [`super::with_assembly_workers`] declares multiple workers on this
/// thread, elements are integrated over fixed [`ISOPARAMETRIC_ASSEMBLY_TILE`]
/// tiles on `fs_exec::TilePool` and finalized via
/// [`fs_sparse::assemble_banded_tiles`], producing bit-identical matrices,
/// volumes, mass totals, and refusal ordering across all worker counts.
#[allow(clippy::too_many_arguments)]
pub(super) fn assemble_with_formulation<const N: usize, const D: usize, R: Copy + Sync>(
    nodes_m: &[[f64; 3]],
    elements: &[[usize; N]],
    materials: TetMaterialField<'_>,
    material_samples: Option<QuadraticThermalStrainField<'_>>,
    fixed_dofs: &[usize],
    budget: TetAssemblyBudget,
    formulation: Formulation,
    stiffness_rule: &[(R, f64)],
    mass_rule: &[(R, f64)],
    evaluate: impl Fn([[f64; 3]; N], R, usize, usize) -> Result<Point<N>, TetElasticError> + Sync,
    reference_density: impl Fn(usize, R) -> Option<f64> + Sync,
    cx: &Cx<'_>,
) -> Result<TetElasticAssembly, TetElasticError> {
    debug_assert_eq!(D, 3 * N);
    let workers = assembly_workers();
    if workers > 1 && elements.len() > ISOPARAMETRIC_ASSEMBLY_TILE {
        return assemble_with_formulation_tiled::<N, D, R>(
            nodes_m,
            elements,
            materials,
            material_samples,
            fixed_dofs,
            budget,
            formulation,
            stiffness_rule,
            mass_rule,
            &evaluate,
            &reference_density,
            workers,
            cx,
        );
    }
    assemble_with_formulation_serial::<N, D, R>(
        nodes_m,
        elements,
        materials,
        material_samples,
        fixed_dofs,
        budget,
        formulation,
        stiffness_rule,
        mass_rule,
        &evaluate,
        &reference_density,
        cx,
    )
}

#[allow(clippy::too_many_arguments)]
fn assemble_with_formulation_serial<const N: usize, const D: usize, R: Copy>(
    nodes_m: &[[f64; 3]],
    elements: &[[usize; N]],
    materials: TetMaterialField<'_>,
    material_samples: Option<QuadraticThermalStrainField<'_>>,
    fixed_dofs: &[usize],
    budget: TetAssemblyBudget,
    formulation: Formulation,
    stiffness_rule: &[(R, f64)],
    mass_rule: &[(R, f64)],
    evaluate: &impl Fn([[f64; 3]; N], R, usize, usize) -> Result<Point<N>, TetElasticError>,
    reference_density: &impl Fn(usize, R) -> Option<f64>,
    cx: &Cx<'_>,
) -> Result<TetElasticAssembly, TetElasticError> {
    debug_assert_eq!(D, 3 * N);
    cx.checkpoint().map_err(|_| TetElasticError::Cancelled)?;
    if let Some(field) = material_samples {
        field.validate(elements.len(), stiffness_rule.len())?;
    }
    let (free_dofs, reduced) = free_dof_map(nodes_m.len(), fixed_dofs, budget.maximum_free_dofs)?;
    let n = free_dofs.len();
    let mut stiffness = Coo::new(n, n);
    let mut mass = Coo::new(n, n);
    let mut total_mass_kg = 0.0;
    let mut minimum_scaled_jacobian = f64::INFINITY;
    let mut element_volumes_m3 = Vec::with_capacity(elements.len());
    for (element, connectivity) in elements.iter().enumerate() {
        cx.checkpoint().map_err(|_| TetElasticError::Cancelled)?;
        let nodes = connectivity.map(|i| nodes_m[i]);
        let material = materials.at(element);
        let mut ke = [[0.0; D]; D];
        let mut me = [[0.0; D]; D];
        let mut volume = 0.0;
        let mut integrated_mass = 0.0;
        let mut has_density_profile = false;
        let projection =
            StrainProjection::prepare(nodes, element, formulation, stiffness_rule, &evaluate, cx)?;
        for (point, &(reference, weight)) in stiffness_rule.iter().enumerate() {
            cx.checkpoint().map_err(|_| TetElasticError::Cancelled)?;
            let compatible_point;
            let p = if let Some(prepared) = projection.point(point) {
                prepared
            } else {
                compatible_point = evaluate(nodes, reference, element, point)?;
                &compatible_point
            };
            minimum_scaled_jacobian = minimum_scaled_jacobian.min(p.scaled_jacobian);
            let stiffness_material = match &material_samples {
                Some(field) => field.material_at(material, element, point)?,
                None => material,
            };
            let b = projection.columns::<D>(p);
            let mut cb = [[0.0; D]; 6];
            for i in 0..6 {
                for j in 0..D {
                    for k in 0..6 {
                        cb[i][j] += stiffness_material.stiffness_mandel_pa[i][k] * b[k][j];
                    }
                }
            }
            let dv = weight * p.determinant;
            for i in 0..D {
                for j in i..D {
                    let entry: f64 = (0..6).map(|k| b[k][i] * cb[k][j]).sum();
                    ke[i][j] += dv * entry;
                }
            }
        }
        for (point, &(reference, weight)) in mass_rule.iter().enumerate() {
            cx.checkpoint().map_err(|_| TetElasticError::Cancelled)?;
            let p = evaluate(nodes, reference, element, stiffness_rule.len() + point)?;
            minimum_scaled_jacobian = minimum_scaled_jacobian.min(p.scaled_jacobian);
            let dv = weight * p.determinant;
            volume += dv;
            let density = reference_density(element, reference);
            let rho = density.unwrap_or(material.density_kg_m3);
            if !(rho.is_finite() && rho > 0.0) {
                return Err(TetElasticError::InvalidMaterial {
                    what: "quadratic reference density must be finite and positive",
                });
            }
            has_density_profile |= density.is_some();
            integrated_mass += rho * dv;
            for a in 0..N {
                for b in a..N {
                    let v = rho * dv * p.shapes[a] * p.shapes[b];
                    for c in 0..3 {
                        me[3 * a + c][3 * b + c] += v;
                    }
                }
            }
        }
        for i in 0..D {
            for j in i..D {
                if !ke[i][j].is_finite() || !me[i][j].is_finite() {
                    return Err(TetElasticError::InvalidMaterial {
                        what: "nonfinite quadratic element matrix",
                    });
                }
                ke[j][i] = ke[i][j];
                me[j][i] = me[i][j];
            }
        }
        for i in 0..D {
            let Some(row) = reduced[3 * connectivity[i / 3] + i % 3] else {
                continue;
            };
            for j in 0..D {
                let Some(col) = reduced[3 * connectivity[j / 3] + j % 3] else {
                    continue;
                };
                if ke[i][j] != 0.0 {
                    stiffness.push(row, col, ke[i][j]);
                }
                if me[i][j] != 0.0 {
                    mass.push(row, col, me[i][j]);
                }
            }
        }
        element_volumes_m3.push(volume);
        // Retain the original scalar-density operation tree. A graded field
        // must instead use the same physical quadrature as its consistent mass,
        // before constrained rows and columns are removed.
        total_mass_kg += if has_density_profile {
            integrated_mass
        } else {
            material.density_kg_m3 * volume
        };
    }
    if !(total_mass_kg.is_finite() && total_mass_kg > 0.0) {
        return Err(TetElasticError::InvalidMaterial {
            what: "nonfinite quadratic total mass",
        });
    }
    let stiffness = stiffness.assemble();
    cx.checkpoint().map_err(|_| TetElasticError::Cancelled)?;
    let mass = mass.assemble();
    cx.checkpoint().map_err(|_| TetElasticError::Cancelled)?;
    if (0..n).any(|row| {
        stiffness
            .row(row)
            .1
            .iter()
            .chain(mass.row(row).1)
            .any(|v| !v.is_finite())
    }) {
        return Err(TetElasticError::InvalidMaterial {
            what: "nonfinite assembled quadratic matrix",
        });
    }
    Ok(TetElasticAssembly {
        stiffness,
        mass,
        free_dofs,
        total_mass_kg,
        minimum_scaled_jacobian,
        element_volumes_m3,
    })
}

struct IsoTileChunk {
    first_error: Option<TetElasticError>,
    stiff_bands: Vec<TripletBand>,
    mass_bands: Vec<TripletBand>,
    volumes: Vec<f64>,
    element_masses: Vec<f64>,
    min_scaled_jacobian: f64,
}

#[allow(clippy::too_many_arguments)]
fn assemble_with_formulation_tiled<const N: usize, const D: usize, R: Copy + Sync>(
    nodes_m: &[[f64; 3]],
    elements: &[[usize; N]],
    materials: TetMaterialField<'_>,
    material_samples: Option<QuadraticThermalStrainField<'_>>,
    fixed_dofs: &[usize],
    budget: TetAssemblyBudget,
    formulation: Formulation,
    stiffness_rule: &[(R, f64)],
    mass_rule: &[(R, f64)],
    evaluate: &(impl Fn([[f64; 3]; N], R, usize, usize) -> Result<Point<N>, TetElasticError> + Sync),
    reference_density: &(impl Fn(usize, R) -> Option<f64> + Sync),
    workers: usize,
    cx: &Cx<'_>,
) -> Result<TetElasticAssembly, TetElasticError> {
    cx.checkpoint().map_err(|_| TetElasticError::Cancelled)?;
    if let Some(field) = material_samples {
        field.validate(elements.len(), stiffness_rule.len())?;
    }
    let (free_dofs, reduced) = free_dof_map(nodes_m.len(), fixed_dofs, budget.maximum_free_dofs)?;
    let n = free_dofs.len();
    if n == 0 {
        return assemble_with_formulation_serial::<N, D, R>(
            nodes_m,
            elements,
            materials,
            material_samples,
            fixed_dofs,
            budget,
            formulation,
            stiffness_rule,
            mass_rule,
            evaluate,
            reference_density,
            cx,
        );
    }

    let host = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
    let active_workers = workers.max(1).min(host);
    let num_bands = active_workers.min(n).max(1);

    struct IsoAssembleKernel<'a, const N: usize, const D: usize, R: Copy + Sync, E, Rho> {
        nodes_m: &'a [[f64; 3]],
        elements: &'a [[usize; N]],
        materials: TetMaterialField<'a>,
        material_samples: Option<QuadraticThermalStrainField<'a>>,
        reduced: &'a [Option<usize>],
        formulation: Formulation,
        stiffness_rule: &'a [(R, f64)],
        mass_rule: &'a [(R, f64)],
        evaluate: &'a E,
        reference_density: &'a Rho,
        n_free: usize,
        num_bands: usize,
    }

    impl<const N: usize, const D: usize, R, E, Rho> TileKernel
        for IsoAssembleKernel<'_, N, D, R, E, Rho>
    where
        R: Copy + Sync,
        E: Fn([[f64; 3]; N], R, usize, usize) -> Result<Point<N>, TetElasticError> + Sync,
        Rho: Fn(usize, R) -> Option<f64> + Sync,
    {
        type Out = Vec<IsoTileChunk>;

        fn tiles(&self) -> TilePlan {
            let count = self.elements.len().div_ceil(ISOPARAMETRIC_ASSEMBLY_TILE);
            TilePlan::new("fs-solid:isoparametric-elastic-assemble", count as u64)
        }

        fn run(&self, tile: u64, tile_cx: &Cx<'_>) -> ControlFlow<Cancelled, Self::Out> {
            if tile_cx.checkpoint().is_err() {
                return ControlFlow::Break(Cancelled);
            }
            let ne = self.elements.len();
            let lo = (tile as usize)
                .saturating_mul(ISOPARAMETRIC_ASSEMBLY_TILE)
                .min(ne);
            let hi = lo.saturating_add(ISOPARAMETRIC_ASSEMBLY_TILE).min(ne);
            let len = hi - lo;
            let nb = self.num_bands;
            let nf = self.n_free;

            let stiff_init_cap = (len * D * D) / 2 + 64;
            let mass_init_cap = (len * N * N * 3) / 2 + 32;
            let mut chunk = IsoTileChunk {
                first_error: None,
                stiff_bands: (0..nb).map(|_| TripletBand::with_capacity(0)).collect(),
                mass_bands: (0..nb).map(|_| TripletBand::with_capacity(0)).collect(),
                volumes: Vec::with_capacity(len),
                element_masses: Vec::with_capacity(len),
                min_scaled_jacobian: f64::INFINITY,
            };

            for element in lo..hi {
                if tile_cx.checkpoint().is_err() {
                    return ControlFlow::Break(Cancelled);
                }
                let connectivity = &self.elements[element];
                let nodes = connectivity.map(|i| self.nodes_m[i]);
                let material = self.materials.at(element);
                let mut ke = [[0.0; D]; D];
                let mut me = [[0.0; D]; D];
                let mut volume = 0.0;
                let mut integrated_mass = 0.0;
                let mut has_density_profile = false;
                let projection = match StrainProjection::prepare(
                    nodes,
                    element,
                    self.formulation,
                    self.stiffness_rule,
                    self.evaluate,
                    tile_cx,
                ) {
                    Ok(p) => p,
                    Err(TetElasticError::Cancelled) => return ControlFlow::Break(Cancelled),
                    Err(err) => {
                        chunk.first_error = Some(err);
                        break;
                    }
                };
                for (point, &(reference, weight)) in self.stiffness_rule.iter().enumerate() {
                    if tile_cx.checkpoint().is_err() {
                        return ControlFlow::Break(Cancelled);
                    }
                    let compatible_point;
                    let p = if let Some(prepared) = projection.point(point) {
                        prepared
                    } else {
                        compatible_point = match (self.evaluate)(nodes, reference, element, point) {
                            Ok(p) => p,
                            Err(TetElasticError::Cancelled) => {
                                return ControlFlow::Break(Cancelled);
                            }
                            Err(err) => {
                                chunk.first_error = Some(err);
                                break;
                            }
                        };
                        &compatible_point
                    };
                    chunk.min_scaled_jacobian = chunk.min_scaled_jacobian.min(p.scaled_jacobian);
                    let stiffness_material = match &self.material_samples {
                        Some(field) => match field.material_at(material, element, point) {
                            Ok(m) => m,
                            Err(err) => {
                                chunk.first_error = Some(err);
                                break;
                            }
                        },
                        None => material,
                    };
                    let b = projection.columns::<D>(p);
                    let mut cb = [[0.0; D]; 6];
                    for i in 0..6 {
                        for j in 0..D {
                            for k in 0..6 {
                                cb[i][j] +=
                                    stiffness_material.stiffness_mandel_pa[i][k] * b[k][j];
                            }
                        }
                    }
                    let dv = weight * p.determinant;
                    for i in 0..D {
                        for j in i..D {
                            let entry: f64 = (0..6).map(|k| b[k][i] * cb[k][j]).sum();
                            ke[i][j] += dv * entry;
                        }
                    }
                }
                if chunk.first_error.is_some() {
                    break;
                }
                for (point, &(reference, weight)) in self.mass_rule.iter().enumerate() {
                    if tile_cx.checkpoint().is_err() {
                        return ControlFlow::Break(Cancelled);
                    }
                    let p = match (self.evaluate)(
                        nodes,
                        reference,
                        element,
                        self.stiffness_rule.len() + point,
                    ) {
                        Ok(p) => p,
                        Err(TetElasticError::Cancelled) => return ControlFlow::Break(Cancelled),
                        Err(err) => {
                            chunk.first_error = Some(err);
                            break;
                        }
                    };
                    chunk.min_scaled_jacobian = chunk.min_scaled_jacobian.min(p.scaled_jacobian);
                    let dv = weight * p.determinant;
                    volume += dv;
                    let density = (self.reference_density)(element, reference);
                    let rho = density.unwrap_or(material.density_kg_m3);
                    if !(rho.is_finite() && rho > 0.0) {
                        chunk.first_error = Some(TetElasticError::InvalidMaterial {
                            what: "quadratic reference density must be finite and positive",
                        });
                        break;
                    }
                    has_density_profile |= density.is_some();
                    integrated_mass += rho * dv;
                    for a in 0..N {
                        for b in a..N {
                            let v = rho * dv * p.shapes[a] * p.shapes[b];
                            for c in 0..3 {
                                me[3 * a + c][3 * b + c] += v;
                            }
                        }
                    }
                }
                if chunk.first_error.is_some() {
                    break;
                }
                for i in 0..D {
                    for j in i..D {
                        if !ke[i][j].is_finite() || !me[i][j].is_finite() {
                            chunk.first_error = Some(TetElasticError::InvalidMaterial {
                                what: "nonfinite quadratic element matrix",
                            });
                            break;
                        }
                        ke[j][i] = ke[i][j];
                        me[j][i] = me[i][j];
                    }
                    if chunk.first_error.is_some() {
                        break;
                    }
                }
                if chunk.first_error.is_some() {
                    break;
                }
                for i in 0..D {
                    let Some(row) = self.reduced[3 * connectivity[i / 3] + i % 3] else {
                        continue;
                    };
                    let band = band_of_row(row, nf, nb);
                    let sb = &mut chunk.stiff_bands[band];
                    if sb.rows.is_empty() {
                        sb.rows.reserve(stiff_init_cap);
                        sb.cols.reserve(stiff_init_cap);
                        sb.vals.reserve(stiff_init_cap);
                    }
                    let mb = &mut chunk.mass_bands[band];
                    if mb.rows.is_empty() {
                        mb.rows.reserve(mass_init_cap);
                        mb.cols.reserve(mass_init_cap);
                        mb.vals.reserve(mass_init_cap);
                    }
                    for j in 0..D {
                        let Some(col) = self.reduced[3 * connectivity[j / 3] + j % 3] else {
                            continue;
                        };
                        if ke[i][j] != 0.0 {
                            sb.push(row, col, ke[i][j]);
                        }
                        if me[i][j] != 0.0 {
                            mb.push(row, col, me[i][j]);
                        }
                    }
                }
                chunk.volumes.push(volume);
                chunk.element_masses.push(if has_density_profile {
                    integrated_mass
                } else {
                    material.density_kg_m3 * volume
                });
            }

            ControlFlow::Continue(vec![chunk])
        }
    }

    let kernel = IsoAssembleKernel::<N, D, R, _, _> {
        nodes_m,
        elements,
        materials,
        material_samples,
        reduced: &reduced,
        formulation,
        stiffness_rule,
        mass_rule,
        evaluate,
        reference_density,
        n_free: n,
        num_bands,
    };
    let pool = cached_host_pool(active_workers);
    let (result, _report) = pool.run_with_gate(&kernel, cx.cancel_gate());
    let chunks = match result {
        Ok(chunks) => chunks,
        Err(RunError::Cancelled { .. }) => return Err(TetElasticError::Cancelled),
        Err(RunError::WorkerSpawn { .. }) => {
            return assemble_with_formulation_serial::<N, D, R>(
                nodes_m,
                elements,
                materials,
                material_samples,
                fixed_dofs,
                budget,
                formulation,
                stiffness_rule,
                mass_rule,
                evaluate,
                reference_density,
                cx,
            );
        }
        Err(other) => {
            panic!("unexpected TilePool refusal during isoparametric assembly: {other}");
        }
    };

    let mut total_mass_kg = 0.0;
    let mut minimum_scaled_jacobian = f64::INFINITY;
    let mut element_volumes_m3 = Vec::with_capacity(elements.len());
    for chunk in &chunks {
        if let Some(err) = &chunk.first_error {
            return Err(err.clone());
        }
        for &m in &chunk.element_masses {
            total_mass_kg += m;
        }
        minimum_scaled_jacobian = minimum_scaled_jacobian.min(chunk.min_scaled_jacobian);
        element_volumes_m3.extend_from_slice(&chunk.volumes);
    }
    if !(total_mass_kg.is_finite() && total_mass_kg > 0.0) {
        return Err(TetElasticError::InvalidMaterial {
            what: "nonfinite quadratic total mass",
        });
    }

    let bounds = band_bounds(n, num_bands);
    let stiff_refs: Vec<&[TripletBand]> = chunks.iter().map(|c| c.stiff_bands.as_slice()).collect();
    let mass_refs: Vec<&[TripletBand]> = chunks.iter().map(|c| c.mass_bands.as_slice()).collect();
    let stiffness = assemble_banded_tiles(n, n, &bounds, &stiff_refs);
    cx.checkpoint().map_err(|_| TetElasticError::Cancelled)?;
    let mass = assemble_banded_tiles(n, n, &bounds, &mass_refs);
    cx.checkpoint().map_err(|_| TetElasticError::Cancelled)?;
    if (0..n).any(|row| {
        stiffness
            .row(row)
            .1
            .iter()
            .chain(mass.row(row).1)
            .any(|v| !v.is_finite())
    }) {
        return Err(TetElasticError::InvalidMaterial {
            what: "nonfinite assembled quadratic matrix",
        });
    }
    Ok(TetElasticAssembly {
        stiffness,
        mass,
        free_dofs,
        total_mass_kg,
        minimum_scaled_jacobian,
        element_volumes_m3,
    })
}
pub(super) fn mandel_b<const N: usize, const D: usize>(gradients: [[f64; 3]; N]) -> [[f64; D]; 6] {
    let mut b = [[0.0; D]; 6];
    for (a, g) in gradients.iter().enumerate() {
        let c = 3 * a;
        let s = core::f64::consts::FRAC_1_SQRT_2;
        b[0][c] = g[0];
        b[1][c + 1] = g[1];
        b[2][c + 2] = g[2];
        b[3][c] = s * g[1];
        b[3][c + 1] = s * g[0];
        b[4][c + 1] = s * g[2];
        b[4][c + 2] = s * g[1];
        b[5][c] = s * g[2];
        b[5][c + 2] = s * g[0];
    }
    b
}

/// The same element geometry and strain projection in stiffness, source loads
/// and physical response. Standard retains its original point-evaluation and
/// arithmetic order; B-bar retains its prepared geometry and weighted mean.
pub(super) struct StrainProjection<const N: usize> {
    points: Vec<Point<N>>,
    mean_gradients: Option<[[f64; 3]; N]>,
}

impl<const N: usize> StrainProjection<N> {
    pub(super) fn prepare<R: Copy>(
        nodes: [[f64; 3]; N],
        element: usize,
        formulation: Formulation,
        rule: &[(R, f64)],
        evaluate: impl Fn([[f64; 3]; N], R, usize, usize) -> Result<Point<N>, TetElasticError>,
        cx: &Cx<'_>,
    ) -> Result<Self, TetElasticError> {
        if formulation == Formulation::Standard {
            return Ok(Self {
                points: Vec::new(),
                mean_gradients: None,
            });
        }
        let mut points = Vec::with_capacity(rule.len());
        let mut volume = 0.0;
        for (point, &(reference, weight)) in rule.iter().enumerate() {
            cx.checkpoint().map_err(|_| TetElasticError::Cancelled)?;
            let p = evaluate(nodes, reference, element, point)?;
            let dv = weight * p.determinant;
            if !(dv.is_finite() && dv > 0.0) {
                return Err(TetElasticError::InvalidGeometryUpdate {
                    what: "B-bar integration volume must be finite and positive",
                });
            }
            volume += dv;
            points.push(p);
        }
        if !(volume.is_finite() && volume > 0.0) {
            return Err(TetElasticError::InvalidGeometryUpdate {
                what: "B-bar element volume must be finite and positive",
            });
        }
        let mut mean_gradients = [[0.0; 3]; N];
        for (p, &(_, weight)) in points.iter().zip(rule) {
            let fraction = weight * p.determinant / volume;
            for (mean, gradient) in mean_gradients.iter_mut().zip(p.gradients) {
                for axis in 0..3 {
                    mean[axis] = fraction.mul_add(gradient[axis], mean[axis]);
                }
            }
        }
        Ok(Self {
            points,
            mean_gradients: Some(mean_gradients),
        })
    }

    pub(super) fn point(&self, point: usize) -> Option<&Point<N>> {
        self.points.get(point)
    }

    pub(super) fn columns<const D: usize>(&self, point: &Point<N>) -> [[f64; D]; 6] {
        let mut b = mandel_b::<N, D>(point.gradients);
        if let Some(mean) = &self.mean_gradients {
            for a in 0..N {
                for component in 0..3 {
                    let correction = (mean[a][component] - point.gradients[a][component]) / 3.0;
                    for row in &mut b[..3] {
                        row[3 * a + component] += correction;
                    }
                }
            }
        }
        b
    }
}

/// The same reference geometry and Mandel weak form as elastic assembly:
/// `f_th = integral B^T C epsilon_free dV`, hence `K u = f_ext + f_th`.
/// The reference mass is constant per element. Local stiffness and integrated
/// eigenstrain may both vary over the SAME stiffness quadrature. Full rows
/// include constrained DOFs so downstream support reactions are not discarded.
pub(super) fn thermal_load<const N: usize, const D: usize, R: Copy>(
    nodes_m: &[[f64; 3]],
    elements: &[[usize; N]],
    materials: TetMaterialField<'_>,
    thermal_strains: QuadraticThermalStrainField<'_>,
    fixed_dofs: &[usize],
    budget: TetAssemblyBudget,
    stiffness_rule: &[(R, f64)],
    mass_rule: &[(R, f64)],
    evaluate: impl Fn([[f64; 3]; N], R, usize, usize) -> Result<Point<N>, TetElasticError>,
    cx: &Cx<'_>,
) -> Result<TetThermalLoad, TetElasticError> {
    thermal_load_with_formulation::<N, D, R>(
        nodes_m,
        elements,
        materials,
        thermal_strains,
        fixed_dofs,
        budget,
        Formulation::Standard,
        stiffness_rule,
        mass_rule,
        evaluate,
        cx,
    )
}

pub(super) fn thermal_load_with_formulation<const N: usize, const D: usize, R: Copy>(
    nodes_m: &[[f64; 3]],
    elements: &[[usize; N]],
    materials: TetMaterialField<'_>,
    thermal_strains: QuadraticThermalStrainField<'_>,
    fixed_dofs: &[usize],
    budget: TetAssemblyBudget,
    formulation: Formulation,
    stiffness_rule: &[(R, f64)],
    mass_rule: &[(R, f64)],
    evaluate: impl Fn([[f64; 3]; N], R, usize, usize) -> Result<Point<N>, TetElasticError>,
    cx: &Cx<'_>,
) -> Result<TetThermalLoad, TetElasticError> {
    debug_assert_eq!(D, 3 * N);
    cx.checkpoint().map_err(|_| TetElasticError::Cancelled)?;
    if formulation == Formulation::BBar && !thermal_strains.is_elementwise() {
        return Err(TetElasticError::InvalidThermalStrain {
            what: "B-bar thermal loading requires elementwise integrated free strain",
        });
    }
    thermal_strains.validate(elements.len(), stiffness_rule.len())?;
    let (free_dofs, _) = free_dof_map(nodes_m.len(), fixed_dofs, budget.maximum_free_dofs)?;
    let full_dofs = nodes_m
        .len()
        .checked_mul(3)
        .ok_or(TetElasticError::SizeOverflow)?;
    let mut full_equivalent_force_n = vec![0.0; full_dofs];
    let mut identity = DomainHasher::new("org.frankensim.fs-solid.isoparametric-thermal-load.v1");
    if formulation == Formulation::BBar {
        identity.update(b"three-dimensional-bbar-v1");
    }
    for count in [
        N,
        nodes_m.len(),
        elements.len(),
        free_dofs.len(),
        stiffness_rule.len(),
        mass_rule.len(),
    ] {
        hash_usize(&mut identity, count)?;
    }
    for (index, coordinates) in nodes_m.iter().enumerate() {
        if index % 256 == 0 {
            cx.checkpoint().map_err(|_| TetElasticError::Cancelled)?;
        }
        for coordinate in coordinates {
            identity.update(&coordinate.to_bits().to_le_bytes());
        }
    }
    for (index, &dof) in free_dofs.iter().enumerate() {
        if index % 256 == 0 {
            cx.checkpoint().map_err(|_| TetElasticError::Cancelled)?;
        }
        hash_usize(&mut identity, dof)?;
    }
    for (element, connectivity) in elements.iter().enumerate() {
        cx.checkpoint().map_err(|_| TetElasticError::Cancelled)?;
        let reference_material = materials.at(element);
        let material = thermal_strains.material_at(reference_material, element, 0)?;
        let thermal = thermal_strains.at(element, 0);
        if thermal.elastic_material_state_identity != material.material_state_identity {
            return Err(TetElasticError::ThermalElasticStateMismatch { element });
        }
        for &node in connectivity {
            hash_usize(&mut identity, node)?;
        }
        identity.update(&material.material_state_identity);
        identity.update(thermal.identity.as_bytes());
        if !thermal_strains.is_elementwise() {
            // Distinguish pointwise input while retaining the original identity
            // and arithmetic for all element-constant callers.
            identity.update(b"quadrature-thermal-strain-v1");
        }
        for coefficient in material.stiffness_mandel_pa.iter().flatten() {
            identity.update(&coefficient.to_bits().to_le_bytes());
        }
        let mut free_stress = [0.0; 6];
        for (row, stress) in free_stress.iter_mut().enumerate() {
            for column in 0..6 {
                *stress +=
                    material.stiffness_mandel_pa[row][column] * thermal.free_strain_mandel[column];
            }
        }
        if free_stress.iter().any(|value| !value.is_finite()) {
            return Err(TetElasticError::NonFiniteThermalLoad {
                element,
                local_dof: None,
            });
        }
        let nodes = connectivity.map(|node| nodes_m[node]);
        let projection =
            StrainProjection::prepare(nodes, element, formulation, stiffness_rule, &evaluate, cx)?;
        let mut local_force = [0.0; D];
        for (point, &(reference, weight)) in stiffness_rule.iter().enumerate() {
            cx.checkpoint().map_err(|_| TetElasticError::Cancelled)?;
            if !thermal_strains.is_elementwise() {
                let sample = thermal_strains.at(element, point);
                let material = thermal_strains.material_at(reference_material, element, point)?;
                if sample.elastic_material_state_identity != material.material_state_identity {
                    return Err(TetElasticError::ThermalElasticStateMismatch { element });
                }
                identity.update(sample.identity.as_bytes());
                if thermal_strains.has_local_materials() {
                    identity.update(b"quadrature-thermomechanical-material-v1");
                    identity.update(&material.material_state_identity);
                    for coefficient in material.stiffness_mandel_pa.iter().flatten() {
                        identity.update(&coefficient.to_bits().to_le_bytes());
                    }
                }
                free_stress.fill(0.0);
                for (row, stress) in free_stress.iter_mut().enumerate() {
                    for column in 0..6 {
                        *stress += material.stiffness_mandel_pa[row][column]
                            * sample.free_strain_mandel[column];
                    }
                }
                if free_stress.iter().any(|value| !value.is_finite()) {
                    return Err(TetElasticError::NonFiniteThermalLoad {
                        element,
                        local_dof: None,
                    });
                }
            }
            let compatible_point;
            let p = if let Some(prepared) = projection.point(point) {
                prepared
            } else {
                compatible_point = evaluate(nodes, reference, element, point)?;
                &compatible_point
            };
            let b = projection.columns::<D>(p);
            let dv = weight * p.determinant;
            identity.update(&weight.to_bits().to_le_bytes());
            identity.update(&p.determinant.to_bits().to_le_bytes());
            for gradient in p.gradients.iter().flatten() {
                identity.update(&gradient.to_bits().to_le_bytes());
            }
            for (dof, force) in local_force.iter_mut().enumerate() {
                let density: f64 = (0..6)
                    .map(|component| b[component][dof] * free_stress[component])
                    .sum();
                *force += dv * density;
            }
        }
        // Preserve the elastic owner's geometry-admission domain even where
        // its mass rule samples points absent from the stiffness/load rule.
        for (point, &(reference, _)) in mass_rule.iter().enumerate() {
            cx.checkpoint().map_err(|_| TetElasticError::Cancelled)?;
            evaluate(nodes, reference, element, stiffness_rule.len() + point)?;
        }
        for (local_dof, &force) in local_force.iter().enumerate() {
            let full_dof = 3 * connectivity[local_dof / 3] + local_dof % 3;
            full_equivalent_force_n[full_dof] += force;
            if !force.is_finite() || !full_equivalent_force_n[full_dof].is_finite() {
                return Err(TetElasticError::NonFiniteThermalLoad {
                    element,
                    local_dof: Some(local_dof),
                });
            }
        }
    }
    let mut reduced_force_n = Vec::with_capacity(free_dofs.len());
    for (index, &dof) in free_dofs.iter().enumerate() {
        if index % 256 == 0 {
            cx.checkpoint().map_err(|_| TetElasticError::Cancelled)?;
        }
        reduced_force_n.push(full_equivalent_force_n[dof]);
    }
    cx.checkpoint().map_err(|_| TetElasticError::Cancelled)?;
    Ok(TetThermalLoad {
        full_equivalent_force_n,
        reduced_force_n,
        free_dofs,
        identity: identity.finalize(),
    })
}

// Quadratic thermal equilibrium and integrated stress/energy/support response.
pub(super) mod thermal_response;

// Public P1 support-motion methods reuse the private linear3 assembly/solve owners.
mod prescribed;

// Full-row P1 dynamic response reuses the same canonical element kernels.
mod response;

// Material-scale derivatives reuse the canonical P1 tiles.
mod material_gradient;

// Stress observations transpose the same P1 B and constitutive tensors.
mod stress_gradient;
