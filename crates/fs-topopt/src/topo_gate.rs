//! Topological validity gate wiring L2 `fs-topo` (voxel Betti numbers,
//! elder-rule 0D persistent homology, exact `orient3d` self-intersection proof,
//! and manifoldness verification) onto `fs-topopt` 3D SDF and marquee outputs
//! (Alien-Artifact Family 36; bead `frankensim-alien-w2-root-wbmsu.14`).
//!
//! Catches three structural/manufacturing defects that scalar compliance or
//! volume constraints cannot see:
//! 1. **Disconnected floating material islands** (`beta_0 > max_components`),
//!    quantified with exact 0D persistence lifetimes (`fs_topo::cubical::Bar`)
//!    so numerical noise speckles are distinguished from genuine islands.
//! 2. **Trapped unmanufacturable internal cavities/powder voids** (`beta_2 > 0`).
//! 3. **Self-intersecting or non-manifold extracted surface shells** via exact
//!    arithmetic `fs_topo::self_intersection_certificate` and
//!    `fs_topo::manifold_certificate`.

use fs_rep_mesh::Soup;
use fs_topo::cubical::{Bar, VoxelField, betti, count_persistent, persistence0};
use fs_topo::{manifold_certificate, self_intersection_certificate};

/// Default maximum voxel count (`64^3 = 262,144`) enforced before allocation.
pub const DEFAULT_MAX_TOPO_VOXELS: usize = 262_144;

/// Default maximum extracted surface triangle count admitted by the gate.
pub const DEFAULT_MAX_TOPO_TRIANGLES: usize = 100_000;

/// Explicit memory and work bounds for topological verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TopoGateBudget {
    /// Maximum voxel grid cells (`nx * ny * nz <= max_voxels`).
    pub max_voxels: usize,
    /// Maximum boundary mesh triangles checked for self-intersection/manifoldness.
    pub max_triangles: usize,
}

impl Default for TopoGateBudget {
    fn default() -> Self {
        Self {
            max_voxels: DEFAULT_MAX_TOPO_VOXELS,
            max_triangles: DEFAULT_MAX_TOPO_TRIANGLES,
        }
    }
}

/// Caller-defined manufacturability / topological acceptance policy.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TopologyAcceptancePolicy {
    /// Maximum allowed connected solid components (`beta_0 <= max_components`, default `1`).
    pub max_components: u32,
    /// Whether enclosed internal cavities (`beta_2 > 0`) are permitted (default `false`).
    pub allow_internal_cavities: bool,
    /// Minimum 0D persistence lifetime required to classify a secondary
    /// connected component as a significant floating island (filters grid noise).
    pub min_island_persistence: f64,
    /// Isosurface level separating solid (`value < iso_level`) from void (`value >= iso_level`).
    pub iso_level: f64,
    /// Whether an extracted boundary soup must pass manifoldness and exact
    /// self-intersection certification when supplied.
    pub require_clean_mesh: bool,
}

impl Default for TopologyAcceptancePolicy {
    fn default() -> Self {
        Self {
            max_components: 1,
            allow_internal_cavities: false,
            min_island_persistence: 1e-3,
            iso_level: 0.0,
            require_clean_mesh: true,
        }
    }
}

/// One concrete topological or geometric defect uncovered by the gate.
#[derive(Debug, Clone, PartialEq)]
pub enum TopologyDefect {
    /// Disconnected solid components exceeded `policy.max_components`.
    DisconnectedIsland {
        /// Measured `beta_0` at `iso_level`.
        components: u32,
        /// Allowed maximum components.
        max_allowed: u32,
        /// Number of 0D persistence bars with lifetime `>= min_island_persistence`.
        significant_bars: usize,
    },
    /// Enclosed internal cavity detected (`beta_2 > 0`) under no-void policy.
    InternalVoid {
        /// Measured enclosed cavity count `beta_2`.
        cavities: u32,
    },
    /// Empty solid (`beta_0 == 0` — nothing survived at `iso_level`).
    EmptySolid,
    /// Extracted boundary soup failed exact self-intersection certification.
    SelfIntersection {
        /// Number of intersecting/touching triangle pairs witnessed.
        witness_pairs: usize,
    },
    /// Extracted boundary soup had manifoldness defects (open boundary edges,
    /// non-manifold fins, or orientation defects).
    NonManifoldMesh {
        /// Number of manifoldness defects reported by `fs_topo::manifold_certificate`.
        defect_count: usize,
    },
}

/// Binary pass/fail gate verdict with structured defect witnesses.
#[derive(Debug, Clone, PartialEq)]
pub enum TopologyVerdict {
    /// All voxel Betti, 0D-persistence, and optional mesh checks satisfied policy.
    Pass,
    /// One or more topological/geometric invariants were violated.
    Fail(Vec<TopologyDefect>),
}

/// Refusal returned prior to evaluation when inputs violate admission or budget.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TopoGateError {
    /// Zero dimension, invalid spacing, or invalid policy parameter.
    InvalidInput(&'static str),
    /// Non-finite SDF value encountered during sampling.
    NonFiniteFieldValue,
    /// Voxel or triangle count exceeded [`TopoGateBudget`].
    BudgetExceeded {
        /// Requested item count.
        requested: usize,
        /// Configured ceiling.
        max_allowed: usize,
    },
}

/// Compiled topological validity certificate emitted for a 3D SDF design.
#[derive(Debug, Clone, PartialEq)]
pub struct TopologyValidityCertificate {
    /// Exact voxel Betti numbers `(beta_0, beta_1, beta_2)` at `policy.iso_level`.
    pub betti: (u32, u32, u32),
    /// Voxel grid dimensions `[nx, ny, nz]`.
    pub voxel_dims: [u32; 3],
    /// Physical cell widths `[hx, hy, hz]`.
    pub voxel_spacing: [f64; 3],
    /// Explicit resolution honesty caveat (features thinner than `max(hx,hy,hz)`
    /// are resolution-bounded, never continuum-certified by voxel homology alone).
    pub resolution_caveat: String,
    /// Complete 0D persistence barcode returned by `fs_topo::cubical::persistence0`.
    pub persistent_bars: Vec<Bar>,
    /// Number of 0D features exceeding `policy.min_island_persistence`.
    pub significant_0d_features: usize,
    /// Result of exact `fs_topo::self_intersection_certificate` when a soup was supplied.
    pub mesh_self_intersection_pass: Option<bool>,
    /// Count of manifoldness defects when a soup was supplied.
    pub manifold_defect_count: Option<usize>,
    /// Final pass/fail validity verdict.
    pub verdict: TopologyVerdict,
}

/// Sample a caller-supplied 3D signed-distance field `sdf(x, y, z)` (negative
/// inside solid, positive outside) over box `[min, max]` with grid dimensions
/// `dims = [nx, ny, nz]` and evaluate the full [`TopologyValidityCertificate`],
/// optionally checking an extracted boundary [`Soup`].
pub fn verify_sdf_topology(
    min: [f64; 3],
    max: [f64; 3],
    dims: [u32; 3],
    mut sdf: impl FnMut([f64; 3]) -> f64,
    surface_soup: Option<&Soup>,
    policy: TopologyAcceptancePolicy,
    budget: TopoGateBudget,
) -> Result<TopologyValidityCertificate, TopoGateError> {
    if dims[0] == 0 || dims[1] == 0 || dims[2] == 0 {
        return Err(TopoGateError::InvalidInput("voxel dims must be positive"));
    }
    if !policy.iso_level.is_finite()
        || !policy.min_island_persistence.is_finite()
        || policy.min_island_persistence < 0.0
    {
        return Err(TopoGateError::InvalidInput("invalid acceptance policy"));
    }
    let total_voxels = (dims[0] as usize)
        .checked_mul(dims[1] as usize)
        .and_then(|v| v.checked_mul(dims[2] as usize))
        .ok_or(TopoGateError::InvalidInput("voxel count overflow"))?;
    if total_voxels > budget.max_voxels {
        return Err(TopoGateError::BudgetExceeded {
            requested: total_voxels,
            max_allowed: budget.max_voxels,
        });
    }
    if let Some(soup) = surface_soup
        && soup.triangles.len() > budget.max_triangles
    {
        return Err(TopoGateError::BudgetExceeded {
            requested: soup.triangles.len(),
            max_allowed: budget.max_triangles,
        });
    }

    let mut spacing = [0.0f64; 3];
    for a in 0..3 {
        let span = max[a] - min[a];
        if !min[a].is_finite() || !max[a].is_finite() || !span.is_finite() || span <= 0.0 {
            return Err(TopoGateError::InvalidInput(
                "bounding box min/max must be finite with min < max",
            ));
        }
        spacing[a] = span / (dims[a] as f64);
    }

    // Sample cell centers in `fs_topo::cubical::VoxelField` order (`x` fastest).
    let mut values = Vec::with_capacity(total_voxels);
    for kz in 0..dims[2] {
        let z = min[2] + (f64::from(kz) + 0.5) * spacing[2];
        for ky in 0..dims[1] {
            let y = min[1] + (f64::from(ky) + 0.5) * spacing[1];
            for kx in 0..dims[0] {
                let x = min[0] + (f64::from(kx) + 0.5) * spacing[0];
                let v = sdf([x, y, z]);
                if !v.is_finite() {
                    return Err(TopoGateError::NonFiniteFieldValue);
                }
                values.push(v);
            }
        }
    }

    let h = spacing[0].max(spacing[1]).max(spacing[2]);
    let field = VoxelField { dims, values, h };
    verify_voxel_field_topology(&field, spacing, surface_soup, policy, budget)
}

/// Evaluate the topological validity gate directly on an already-sampled
/// [`VoxelField`] plus optional extracted surface [`Soup`].
pub fn verify_voxel_field_topology(
    field: &VoxelField,
    voxel_spacing: [f64; 3],
    surface_soup: Option<&Soup>,
    policy: TopologyAcceptancePolicy,
    budget: TopoGateBudget,
) -> Result<TopologyValidityCertificate, TopoGateError> {
    let total_voxels = (field.dims[0] as usize)
        .checked_mul(field.dims[1] as usize)
        .and_then(|v| v.checked_mul(field.dims[2] as usize))
        .ok_or(TopoGateError::InvalidInput("voxel dims overflow"))?;
    if total_voxels == 0 || field.values.len() != total_voxels {
        return Err(TopoGateError::InvalidInput(
            "VoxelField length does not match dims",
        ));
    }
    if total_voxels > budget.max_voxels {
        return Err(TopoGateError::BudgetExceeded {
            requested: total_voxels,
            max_allowed: budget.max_voxels,
        });
    }

    let (b0, b1, b2) = betti(field, policy.iso_level);
    let persistent_bars = persistence0(field);
    let significant_0d_features = count_persistent(&persistent_bars, policy.min_island_persistence);

    let mut defects = Vec::new();
    if b0 == 0 {
        defects.push(TopologyDefect::EmptySolid);
    } else if b0 > policy.max_components {
        defects.push(TopologyDefect::DisconnectedIsland {
            components: b0,
            max_allowed: policy.max_components,
            significant_bars: significant_0d_features,
        });
    }
    if !policy.allow_internal_cavities && b2 > 0 {
        defects.push(TopologyDefect::InternalVoid { cavities: b2 });
    }

    let (mesh_self_intersection_pass, manifold_defect_count) = if let Some(soup) = surface_soup {
        if soup.triangles.len() > budget.max_triangles {
            return Err(TopoGateError::BudgetExceeded {
                requested: soup.triangles.len(),
                max_allowed: budget.max_triangles,
            });
        }
        let si_report = self_intersection_certificate(soup);
        let si_pass = si_report.proven_free();
        if policy.require_clean_mesh && !si_pass {
            defects.push(TopologyDefect::SelfIntersection {
                witness_pairs: si_report.intersections.len(),
            });
        }
        let mf_report = manifold_certificate(soup, None);
        let mf_defects = mf_report.defects.len();
        if policy.require_clean_mesh && !mf_report.combinatorially_certified() {
            defects.push(TopologyDefect::NonManifoldMesh {
                defect_count: mf_defects,
            });
        }
        (Some(si_pass), Some(mf_defects))
    } else {
        (None, None)
    };

    let h_max = voxel_spacing[0]
        .max(voxel_spacing[1])
        .max(voxel_spacing[2]);
    let resolution_caveat = format!(
        "Voxel cubical homology at grid {:?} (max cell width {:.6}); geometric features thinner than {:.6} are resolution-bounded and not continuum-certified.",
        field.dims, h_max, h_max
    );

    let verdict = if defects.is_empty() {
        TopologyVerdict::Pass
    } else {
        TopologyVerdict::Fail(defects)
    };

    Ok(TopologyValidityCertificate {
        betti: (b0, b1, b2),
        voxel_dims: field.dims,
        voxel_spacing,
        resolution_caveat,
        persistent_bars,
        significant_0d_features,
        mesh_self_intersection_pass,
        manifold_defect_count,
        verdict,
    })
}

/// Evaluate the topological validity gate directly on an adaptive 3-D CutFEM
/// SIMP density field (`Octant3` leaves paired with projected densities
/// `projected_rho` on physical box `[domain_lo, domain_hi]`).
///
/// Rasterizes each active octree leaf onto the exact finest dyadic lattice
/// (`side = 2^max_level`, inactive leaves outside the cut domain treated as
/// void `rho = 0.0`), converts to the signed field
/// `v = density_threshold - projected_rho` (`v < 0` inside solid where
/// `projected_rho > density_threshold`, preserving 0-D persistence contrast in
/// density units), and delegates to [`verify_voxel_field_topology`].
///
/// Fails closed on empty/mismatched slices, non-finite densities or bounds,
/// overlapping or out-of-range octants, or voxel/triangle budget exhaustion.
#[cfg(feature = "cutfem-marquee")]
#[allow(clippy::too_many_arguments)]
pub fn verify_octree_density_topology(
    domain_lo: [f64; 3],
    domain_hi: [f64; 3],
    leaves: &[fs_cutfem::octree3::Octant3],
    projected_rho: &[f64],
    density_threshold: f64,
    surface_soup: Option<&Soup>,
    policy: TopologyAcceptancePolicy,
    budget: TopoGateBudget,
) -> Result<TopologyValidityCertificate, TopoGateError> {
    if leaves.is_empty() {
        return Err(TopoGateError::InvalidInput("octree leaves must be non-empty"));
    }
    if leaves.len() != projected_rho.len() {
        return Err(TopoGateError::InvalidInput(
            "projected_rho length must match octree leaves",
        ));
    }
    if !density_threshold.is_finite() || !(0.0..=1.0).contains(&density_threshold) {
        return Err(TopoGateError::InvalidInput(
            "density_threshold must be finite and in [0, 1]",
        ));
    }
    if !policy.iso_level.is_finite()
        || !policy.min_island_persistence.is_finite()
        || policy.min_island_persistence < 0.0
    {
        return Err(TopoGateError::InvalidInput("invalid acceptance policy"));
    }
    let mut spans = [0.0f64; 3];
    for a in 0..3 {
        let span = domain_hi[a] - domain_lo[a];
        if !domain_lo[a].is_finite()
            || !domain_hi[a].is_finite()
            || !span.is_finite()
            || span <= 0.0
        {
            return Err(TopoGateError::InvalidInput(
                "domain_lo/domain_hi must be finite with domain_lo < domain_hi",
            ));
        }
        spans[a] = span;
    }

    let max_level = leaves.iter().map(|c| c.level()).max().unwrap_or(0);
    // Guard shift before allocating: max_level >= 10 already exceeds 10^9 voxels.
    let total_voxels = 1usize
        .checked_shl(3 * u32::from(max_level))
        .ok_or(TopoGateError::BudgetExceeded {
            requested: usize::MAX,
            max_allowed: budget.max_voxels,
        })?;
    if total_voxels > budget.max_voxels {
        return Err(TopoGateError::BudgetExceeded {
            requested: total_voxels,
            max_allowed: budget.max_voxels,
        });
    }
    let side_u32 = 1u32 << max_level;
    let side = side_u32 as usize;

    let mut densities = vec![0.0_f64; total_voxels];
    let mut assigned = vec![false; total_voxels];
    for (&leaf, &rho) in leaves.iter().zip(projected_rho.iter()) {
        if !rho.is_finite() {
            return Err(TopoGateError::NonFiniteFieldValue);
        }
        let level = leaf.level();
        let level_side = 1u32 << level;
        let idx = leaf.index();
        if idx[0] >= level_side || idx[1] >= level_side || idx[2] >= level_side {
            return Err(TopoGateError::InvalidInput("octant index out of range for its level"));
        }
        let stride = 1usize << (max_level - level);
        let x0 = (idx[0] as usize) * stride;
        let y0 = (idx[1] as usize) * stride;
        let z0 = (idx[2] as usize) * stride;
        for dz in 0..stride {
            let z = z0 + dz;
            for dy in 0..stride {
                let y = y0 + dy;
                let row_base = (z * side + y) * side + x0;
                for dx in 0..stride {
                    let slot = row_base + dx;
                    if assigned[slot] {
                        return Err(TopoGateError::InvalidInput(
                            "overlapping octree leaves supplied to topology gate",
                        ));
                    }
                    assigned[slot] = true;
                    densities[slot] = rho;
                }
            }
        }
    }

    let values: Vec<f64> = densities
        .into_iter()
        .map(|rho| density_threshold - rho)
        .collect();
    let spacing = [
        spans[0] / f64::from(side_u32),
        spans[1] / f64::from(side_u32),
        spans[2] / f64::from(side_u32),
    ];
    let h = spacing[0].max(spacing[1]).max(spacing[2]);
    let field = VoxelField {
        dims: [side_u32, side_u32, side_u32],
        values,
        h,
    };
    verify_voxel_field_topology(&field, spacing, surface_soup, policy, budget)
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_geom::Point3;
    use fs_rep_mesh::shapes::icosphere;

    #[test]
    fn topo_gate_solid_cantilever_and_torus_betti() {
        // Solid cantilever box inside [-1.5, 1.5]^3 => Betti (1, 0, 0) -> Pass!
        let box_sdf = |p: [f64; 3]| {
            let dx = p[0].abs() - 0.9;
            let dy = p[1].abs() - 0.4;
            let dz = p[2].abs() - 0.4;
            dx.max(dy).max(dz)
        };
        let cert = verify_sdf_topology(
            [-1.5, -1.5, -1.5],
            [1.5, 1.5, 1.5],
            [24, 24, 24],
            box_sdf,
            None,
            TopologyAcceptancePolicy::default(),
            TopoGateBudget::default(),
        )
        .expect("cantilever");
        assert_eq!(cert.betti, (1, 0, 0));
        assert_eq!(cert.verdict, TopologyVerdict::Pass);

        // Torus (major R=0.75, minor r=0.25) => Betti (1, 1, 0) -> Pass!
        let torus_sdf = |p: [f64; 3]| {
            let rho = (p[0] * p[0] + p[1] * p[1]).sqrt();
            let qx = rho - 0.75;
            (qx * qx + p[2] * p[2]).sqrt() - 0.25
        };
        let cert_t = verify_sdf_topology(
            [-1.5, -1.5, -1.5],
            [1.5, 1.5, 1.5],
            [28, 28, 28],
            torus_sdf,
            None,
            TopologyAcceptancePolicy::default(),
            TopoGateBudget::default(),
        )
        .expect("torus");
        assert_eq!(cert_t.betti, (1, 1, 0));
        assert_eq!(cert_t.verdict, TopologyVerdict::Pass);
    }

    #[test]
    fn topo_gate_catches_floating_island_and_internal_void() {
        // Main sphere at (-0.6, 0, 0) r=0.35 PLUS disconnected floating island at (+0.7, 0, 0) r=0.25!
        let island_sdf = |p: [f64; 3]| {
            let d1 = ((p[0] + 0.6) * (p[0] + 0.6) + p[1] * p[1] + p[2] * p[2]).sqrt() - 0.35;
            let d2 = ((p[0] - 0.7) * (p[0] - 0.7) + p[1] * p[1] + p[2] * p[2]).sqrt() - 0.25;
            d1.min(d2)
        };
        let cert = verify_sdf_topology(
            [-1.4, -1.0, -1.0],
            [1.4, 1.0, 1.0],
            [28, 20, 20],
            island_sdf,
            None,
            TopologyAcceptancePolicy::default(),
            TopoGateBudget::default(),
        )
        .expect("island");
        assert_eq!(cert.betti.0, 2);
        assert!(cert.significant_0d_features >= 2);
        assert!(matches!(
            cert.verdict,
            TopologyVerdict::Fail(ref d) if d.iter().any(|x| matches!(x, TopologyDefect::DisconnectedIsland { components: 2, .. }))
        ));

        // Hollow thick spherical shell (0.45 < r < 0.95) => internal cavity beta_2 == 1!
        let hollow_sdf = |p: [f64; 3]| {
            let r = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
            (r - 0.95).max(0.45 - r)
        };
        let cert_h = verify_sdf_topology(
            [-1.3, -1.3, -1.3],
            [1.3, 1.3, 1.3],
            [26, 26, 26],
            hollow_sdf,
            None,
            TopologyAcceptancePolicy::default(),
            TopoGateBudget::default(),
        )
        .expect("hollow");
        assert_eq!(cert_h.betti, (1, 0, 1));
        assert!(matches!(
            cert_h.verdict,
            TopologyVerdict::Fail(ref d) if d.iter().any(|x| matches!(x, TopologyDefect::InternalVoid { cavities: 1 }))
        ));
    }

    #[test]
    fn topo_gate_self_intersecting_mesh_refusal_and_budget_cap_e2e() {
        // Clean watertight icosphere soup passes exact self-intersection + manifoldness!
        let clean_soup = icosphere(Point3::new(0.0, 0.0, 0.0), 1.0, 1);
        let sphere_sdf = |p: [f64; 3]| {
            (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt() - 0.95
        };
        let cert_ok = verify_sdf_topology(
            [-1.4, -1.4, -1.4],
            [1.4, 1.4, 1.4],
            [20, 20, 20],
            sphere_sdf,
            Some(&clean_soup),
            TopologyAcceptancePolicy::default(),
            TopoGateBudget::default(),
        )
        .expect("clean");
        assert_eq!(cert_ok.verdict, TopologyVerdict::Pass);
        assert_eq!(cert_ok.mesh_self_intersection_pass, Some(true));
        assert_eq!(cert_ok.manifold_defect_count, Some(0));

        // Piercing/self-intersecting two-triangle soup must fail closed!
        let piercing = Soup {
            positions: vec![
                Point3::new(-1.0, -1.0, 0.0),
                Point3::new(1.0, -1.0, 0.0),
                Point3::new(0.0, 1.0, 0.0),
                Point3::new(0.0, 0.0, -1.0),
                Point3::new(0.0, 0.0, 1.0),
                Point3::new(0.5, 0.0, 0.0),
            ],
            triangles: vec![[0, 1, 2], [3, 4, 5]],
        };
        let cert_bad = verify_sdf_topology(
            [-1.4, -1.4, -1.4],
            [1.4, 1.4, 1.4],
            [16, 16, 16],
            sphere_sdf,
            Some(&piercing),
            TopologyAcceptancePolicy::default(),
            TopoGateBudget::default(),
        )
        .expect("piercing");
        assert_eq!(cert_bad.mesh_self_intersection_pass, Some(false));
        assert!(matches!(
            cert_bad.verdict,
            TopologyVerdict::Fail(ref d) if d.iter().any(|x| matches!(x, TopologyDefect::SelfIntersection { .. }))
        ));

        // Budget refusal test.
        let tiny_budget = TopoGateBudget {
            max_voxels: 100,
            max_triangles: 10,
        };
        assert!(matches!(
            verify_sdf_topology(
                [-1.0; 3],
                [1.0; 3],
                [10, 10, 10],
                sphere_sdf,
                None,
                TopologyAcceptancePolicy::default(),
                tiny_budget,
            ),
            Err(TopoGateError::BudgetExceeded { .. })
        ));

        eprintln!(
            "TOPO_GATE_E2E clean_betti={:?} clean_si={:?} bad_si={:?}",
            cert_ok.betti,
            cert_ok.mesh_self_intersection_pass,
            cert_bad.mesh_self_intersection_pass,
        );
    }

    #[cfg(feature = "cutfem-marquee")]
    #[test]
    fn octree_density_topology_gate_catches_floating_island_and_trapped_cavity() {
        use fs_cutfem::octree3::Octree3;
        use std::ops::ControlFlow;

        // Build an adaptively refined 2:1-balanced octree (level 2 with one corner refined to level 3 => 8^3 lattice).
        let base = Octree3::uniform(2, 3, 512).expect("uniform octree");
        let corner = *base
            .leaves()
            .iter()
            .find(|c| c.index() == [0, 0, 0])
            .expect("corner leaf");
        let tree = base
            .refined(&[corner], || ControlFlow::Continue(()))
            .expect("refined 2:1 octree");
        let leaves: Vec<_> = tree.leaves().iter().copied().collect();

        // Helper: octant center in [0, 1]^3.
        let center = |c: fs_cutfem::octree3::Octant3| -> [f64; 3] {
            let h = 1.0 / f64::from(1u32 << c.level());
            let idx = c.index();
            [
                (f64::from(idx[0]) + 0.5) * h,
                (f64::from(idx[1]) + 0.5) * h,
                (f64::from(idx[2]) + 0.5) * h,
            ]
        };

        // 1) Connected solid cantilever (all active leaves solid) => Pass, Betti (1, 0, 0).
        let solid_rho = vec![0.95; leaves.len()];
        let cert_solid = verify_octree_density_topology(
            [0.0; 3],
            [1.0; 3],
            &leaves,
            &solid_rho,
            0.5,
            None,
            TopologyAcceptancePolicy::default(),
            TopoGateBudget::default(),
        )
        .expect("solid adaptive octree");
        assert_eq!(cert_solid.voxel_dims, [8, 8, 8]);
        assert_eq!(cert_solid.betti, (1, 0, 0));
        assert_eq!(cert_solid.verdict, TopologyVerdict::Pass);

        // 2) Disconnected floating island: solid near x < 0.25 AND solid near x > 0.75, void in middle.
        let island_rho: Vec<f64> = leaves
            .iter()
            .map(|&c| {
                let x = center(c)[0];
                if !(0.25..=0.75).contains(&x) { 0.9 } else { 0.05 }
            })
            .collect();
        let cert_island = verify_octree_density_topology(
            [0.0; 3],
            [1.0; 3],
            &leaves,
            &island_rho,
            0.5,
            None,
            TopologyAcceptancePolicy::default(),
            TopoGateBudget::default(),
        )
        .expect("island adaptive octree");
        assert_eq!(cert_island.betti.0, 2);
        assert!(matches!(
            cert_island.verdict,
            TopologyVerdict::Fail(ref d) if d.iter().any(|x| matches!(x, TopologyDefect::DisconnectedIsland { components: 2, .. }))
        ));

        // 3) Trapped internal cavity on uniform level-2 octree (4^3): solid everywhere except center cell [1,1,1].
        let uniform_leaves: Vec<_> = base.leaves().iter().copied().collect();
        let cavity_rho: Vec<f64> = uniform_leaves
            .iter()
            .map(|&c| if c.index() == [1, 1, 1] { 0.05 } else { 0.95 })
            .collect();
        let cert_cavity = verify_octree_density_topology(
            [0.0; 3],
            [2.0; 3],
            &uniform_leaves,
            &cavity_rho,
            0.5,
            None,
            TopologyAcceptancePolicy::default(),
            TopoGateBudget::default(),
        )
        .expect("cavity octree");
        assert_eq!(cert_cavity.betti, (1, 0, 1));
        assert!(matches!(
            cert_cavity.verdict,
            TopologyVerdict::Fail(ref d) if d.iter().any(|x| matches!(x, TopologyDefect::InternalVoid { cavities: 1 }))
        ));

        // 4) Refusals: duplicate overlapping leaf, mismatched lengths, tight voxel budget.
        let dup_leaves = [uniform_leaves[0], uniform_leaves[0]];
        assert!(matches!(
            verify_octree_density_topology(
                [0.0; 3],
                [1.0; 3],
                &dup_leaves,
                &[0.9, 0.9],
                0.5,
                None,
                TopologyAcceptancePolicy::default(),
                TopoGateBudget::default(),
            ),
            Err(TopoGateError::InvalidInput(_))
        ));
        assert!(matches!(
            verify_octree_density_topology(
                [0.0; 3],
                [1.0; 3],
                &uniform_leaves,
                &[0.9],
                0.5,
                None,
                TopologyAcceptancePolicy::default(),
                TopoGateBudget::default(),
            ),
            Err(TopoGateError::InvalidInput(_))
        ));
        assert!(matches!(
            verify_octree_density_topology(
                [0.0; 3],
                [1.0; 3],
                &leaves,
                &solid_rho,
                0.5,
                None,
                TopologyAcceptancePolicy::default(),
                TopoGateBudget {
                    max_voxels: 64,
                    max_triangles: 0,
                },
            ),
            Err(TopoGateError::BudgetExceeded { requested: 512, max_allowed: 64 })
        ));
    }
}
