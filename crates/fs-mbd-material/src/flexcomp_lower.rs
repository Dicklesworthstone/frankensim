//! Direct MJCF `<flexcomp>` lowering into executable K5+K3+K6+H2 deformable solids.
//!
//! Bridges [`fs_io::MjcfFlexComp`] / [`fs_io::MjcfDocument`] into
//! [`fs_solid::flex_contact_step::CompiledFlexCompSolid`], preserving exact
//! body-hierarchy pose composition, grid centering, MuJoCo `GridID` pinning,
//! total physical mass, isotropic continuum elasticity (`E`, `nu`, Rayleigh damping),
//! and metric-carried passive contact settings (`friction`, `margin`, `solref`).

#![forbid(unsafe_code)]

use core::fmt;
use std::collections::BTreeMap;

use fs_contact::flex_passive_contact::FlexPassiveContactConfig;
use fs_io::mjcf::{
    MjcfBody, MjcfDocument, MjcfFlexComp, MjcfFlexCompType, MjcfFlexDof, MjcfFlexElastic2d,
    MjcfFlexSelfCollide, MjcfMeshAsset, MjcfPose, MjcfSolRef,
};
use fs_math::det;
use fs_solid::edge_hyper::{EdgeHyperMaterial, EdgeTetConstitutive};
use fs_solid::flex_contact_step::{
    CompiledFlexCompRod, CompiledFlexCompShell, CompiledFlexCompSolid, FlexCompDirectSolidSpec,
    FlexCompEmbeddedSolidSpec, FlexCompGridDof, FlexCompGridSpec, FlexCompPinSelector,
    FlexCompRodSpec, FlexCompShellElastic2d, FlexCompShellSpec, FlexCompShellTopology,
    FlexContactStepError, compile_flexcomp_direct_solid, compile_flexcomp_embedded_solid,
    compile_flexcomp_grid_solid, compile_flexcomp_rod, compile_flexcomp_shell,
};
use fs_solid::flex_interp::FlexInterpMode;

use crate::robot_import::{mjcf_mesh_transform, transform_mjcf_mesh_vertices};

/// Refusal errors when lowering an MJCF `<flexcomp>` into a [`CompiledFlexCompSolid`].
#[derive(Clone, Debug, PartialEq)]
pub enum FlexCompLowerError {
    /// Unsupported `<flexcomp>` topology, dimensionality, or DOF parameterization.
    Unsupported {
        /// Flexcomp name.
        name: String,
        /// Human-readable reason.
        reason: &'static str,
    },
    /// Missing or non-physical material parameter (e.g. missing `<elasticity young="..."/>`).
    InvalidMaterial {
        /// Flexcomp name.
        name: String,
        /// Human-readable reason.
        reason: &'static str,
    },
    /// Downstream `fs-solid` compilation refusal.
    Compile {
        /// Flexcomp name.
        name: String,
        /// Underlying `fs-solid` error.
        source: FlexContactStepError,
    },
}

impl fmt::Display for FlexCompLowerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsupported { name, reason } => {
                write!(f, "unsupported MJCF <flexcomp name={name:?}>: {reason}")
            }
            Self::InvalidMaterial { name, reason } => {
                write!(
                    f,
                    "invalid material on MJCF <flexcomp name={name:?}>: {reason}"
                )
            }
            Self::Compile { name, source } => {
                write!(f, "failed to compile MJCF <flexcomp name={name:?}>: {source}")
            }
        }
    }
}

impl std::error::Error for FlexCompLowerError {}

/// Translate one parsed [`MjcfFlexComp`] and its parent world pose into a pure-physics
/// [`FlexCompGridSpec`].
///
/// # Errors
/// Refuses non-3D flexcomps, unsupported generator/DOF variants, missing/non-positive
/// Young's modulus, or invalid grid counts.
pub fn mjcf_flexcomp_to_grid_spec(
    fc: &MjcfFlexComp,
    parent_world_pose: MjcfPose,
    gravity_m_s2: [f64; 3],
) -> Result<FlexCompGridSpec, FlexCompLowerError> {
    if fc.dim != 3 {
        return Err(FlexCompLowerError::Unsupported {
            name: fc.name.clone(),
            reason: "only 3D tetrahedral solid <flexcomp dim=\"3\"> is supported by CompiledFlexCompSolid",
        });
    }
    if !matches!(
        fc.comp_type,
        MjcfFlexCompType::Grid | MjcfFlexCompType::Box
    ) {
        return Err(FlexCompLowerError::Unsupported {
            name: fc.name.clone(),
            reason: "only procedural type=\"grid\" and type=\"box\" lower to FlexCompGridSpec",
        });
    }
    let dof = match fc.dof {
        MjcfFlexDof::Full => FlexCompGridDof::Full,
        MjcfFlexDof::Trilinear => FlexCompGridDof::Trilinear,
        MjcfFlexDof::Quadratic => FlexCompGridDof::Quadratic,
        MjcfFlexDof::Radial | MjcfFlexDof::TwoD => {
            return Err(FlexCompLowerError::Unsupported {
                name: fc.name.clone(),
                reason: "only dof=\"full|trilinear|quadratic\" lower to 3D solid cage",
            });
        }
    };

    let Some(el) = fc.elasticity else {
        return Err(FlexCompLowerError::InvalidMaterial {
            name: fc.name.clone(),
            reason: "missing <elasticity young=\"...\" poisson=\"...\"/> child element",
        });
    };
    if !el.young.is_finite() || el.young <= 0.0 {
        return Err(FlexCompLowerError::InvalidMaterial {
            name: fc.name.clone(),
            reason: "<elasticity young=\"...\"/> must be strictly positive",
        });
    }
    let material = EdgeHyperMaterial {
        young_modulus: el.young,
        poisson_ratio: el.poisson,
        damping: el.damping,
    };

    let mut contact_config = FlexPassiveContactConfig::default();
    let mut friction_coeff = 1.0_f64;
    let mut contact_margin_m = 0.0_f64;
    if let Some(ct) = fc.contact {
        friction_coeff = ct.friction[0];
        contact_margin_m = ct.margin.max(0.0);
        match ct.solref {
            MjcfSolRef::DirectStiffnessDamping { stiffness, .. } if stiffness > 0.0 => {
                contact_config.omega2 = stiffness;
            }
            MjcfSolRef::TimeConstDampRatio {
                timeconst_s,
                dampratio,
            } => {
                let default_sr = MjcfSolRef::default();
                if ct.solref != default_sr && timeconst_s > 0.0 && dampratio > 0.0 {
                    let omega = 1.0 / (timeconst_s * dampratio);
                    contact_config.omega2 = omega * omega;
                }
            }
            _ => {}
        }
    }

    let mut pins = Vec::new();
    for pin in &fc.pins {
        for &id in &pin.id {
            pins.push(FlexCompPinSelector::Id(id as usize));
        }
        for pair in pin.range.chunks_exact(2) {
            pins.push(FlexCompPinSelector::Range(
                pair[0] as usize,
                pair[1] as usize,
            ));
        }
        if fc.dim == 2 {
            for pair in pin.grid.chunks_exact(2) {
                pins.push(FlexCompPinSelector::Grid([
                    pair[0] as usize,
                    pair[1] as usize,
                    0,
                ]));
            }
            for quad in pin.gridrange.chunks_exact(4) {
                pins.push(FlexCompPinSelector::GridRange(
                    [quad[0] as usize, quad[1] as usize, 0],
                    [quad[2] as usize, quad[3] as usize, 0],
                ));
            }
        } else {
            for triple in pin.grid.chunks_exact(3) {
                pins.push(FlexCompPinSelector::Grid([
                    triple[0] as usize,
                    triple[1] as usize,
                    triple[2] as usize,
                ]));
            }
            for sextet in pin.gridrange.chunks_exact(6) {
                pins.push(FlexCompPinSelector::GridRange(
                    [sextet[0] as usize, sextet[1] as usize, sextet[2] as usize],
                    [sextet[3] as usize, sextet[4] as usize, sextet[5] as usize],
                ));
            }
        }
    }

    let world_pose = parent_world_pose.compose(fc.pose);

    Ok(FlexCompGridSpec {
        count: fc.count,
        cellcount: fc.cellcount,
        spacing_m: fc.spacing,
        pos_m: world_pose.pos,
        quat_wxyz: world_pose.quat,
        total_mass_kg: fc.mass,
        contact_radius_m: fc.radius,
        contact_margin_m,
        friction_coeff,
        dof,
        material,
        constitutive: EdgeTetConstitutive::StableNeoHookean,
        stretch_yield_strain: el.stress_yield.and_then(|[s, _]| (s > 0.0).then_some(s)),
        gravity_m_s2,
        contact_config,
        pins,
    })
}

fn resolve_flexcomp_mesh_geometry(
    fc: &MjcfFlexComp,
    meshes: &[MjcfMeshAsset],
) -> Result<(Vec<[f64; 3]>, Vec<[usize; 3]>), FlexCompLowerError> {
    if !fc.scale.iter().all(|v| v.is_finite() && *v > 0.0) {
        return Err(FlexCompLowerError::InvalidMaterial {
            name: fc.name.clone(),
            reason: "mesh flexcomp scale components must be finite and > 0",
        });
    }
    let asset = if let Some(ref mesh_name) = fc.mesh {
        meshes.iter().find(|m| m.name == *mesh_name).ok_or_else(|| {
            FlexCompLowerError::Unsupported {
                name: fc.name.clone(),
                reason: "flexcomp type=\"mesh\" references unknown <asset><mesh> name",
            }
        })?
    } else if let Some(ref raw_file) = fc.file {
        let stem = raw_file
            .rsplit('/')
            .next()
            .unwrap_or(raw_file)
            .split('.')
            .next()
            .unwrap_or(raw_file);
        meshes
            .iter()
            .find(|m| m.file.as_deref() == Some(raw_file.as_str()) || m.name == stem)
            .ok_or_else(|| FlexCompLowerError::Unsupported {
                name: fc.name.clone(),
                reason: "flexcomp type=\"mesh\" file=\"...\" has no matching decoded mesh asset",
            })?
    } else {
        return Err(FlexCompLowerError::Unsupported {
            name: fc.name.clone(),
            reason: "flexcomp type=\"mesh\" requires mesh=\"...\" or file=\"...\"",
        });
    };

    if asset.vertices.len() < 3 || asset.faces.is_empty() {
        return Err(FlexCompLowerError::Unsupported {
            name: fc.name.clone(),
            reason: "referenced <asset><mesh> has no decoded vertices/faces",
        });
    }
    let xform = mjcf_mesh_transform(asset);
    let aligned = transform_mjcf_mesh_vertices(&asset.vertices, &xform).map_err(|_| {
        FlexCompLowerError::InvalidMaterial {
            name: fc.name.clone(),
            reason: "invalid <asset><mesh> scale/refpos/refquat or non-finite vertex",
        }
    })?;
    let [sx, sy, sz] = fc.scale;
    let points: Vec<[f64; 3]> = aligned
        .into_iter()
        .map(|p| [p[0] * sx, p[1] * sy, p[2] * sz])
        .collect();
    let flip_winding = asset.scale[0] * asset.scale[1] * asset.scale[2] < 0.0;
    let triangles: Vec<[usize; 3]> = asset
        .faces
        .iter()
        .map(|&[a, b, c]| {
            if flip_winding {
                [a as usize, c as usize, b as usize]
            } else {
                [a as usize, b as usize, c as usize]
            }
        })
        .collect();
    Ok((points, triangles))
}

/// Translate a 3D unstructured [`MjcfFlexComp`] (`dim == 3`, `type="direct"` or
/// star-shaped `type="mesh"` with `origin="..."`) into a [`FlexCompDirectSolidSpec`].
///
/// # Errors
/// Refuses non-3D flexcomps, non-`full` DOFs, missing/invalid elasticity, missing
/// `origin` on `type="mesh"`, malformed inline point/element arrays, or invalid scales.
pub fn mjcf_flexcomp_to_direct_solid_spec(
    fc: &MjcfFlexComp,
    meshes: &[MjcfMeshAsset],
    parent_world_pose: MjcfPose,
    gravity_m_s2: [f64; 3],
) -> Result<FlexCompDirectSolidSpec, FlexCompLowerError> {
    if fc.dim != 3 {
        return Err(FlexCompLowerError::Unsupported {
            name: fc.name.clone(),
            reason: "direct/mesh 3D solid lowering requires dim=\"3\"",
        });
    }
    if !matches!(fc.dof, MjcfFlexDof::Full) {
        return Err(FlexCompLowerError::Unsupported {
            name: fc.name.clone(),
            reason: "direct/mesh 3D tetrahedral solid requires dof=\"full\"",
        });
    }
    let Some(el) = fc.elasticity else {
        return Err(FlexCompLowerError::InvalidMaterial {
            name: fc.name.clone(),
            reason: "missing <elasticity young=\"...\" poisson=\"...\"/> child element",
        });
    };
    if !el.young.is_finite() || el.young <= 0.0 {
        return Err(FlexCompLowerError::InvalidMaterial {
            name: fc.name.clone(),
            reason: "<elasticity young=\"...\"/> must be strictly positive",
        });
    }

    let (points, tets) = match fc.comp_type {
        MjcfFlexCompType::Direct | MjcfFlexCompType::Gmsh => {
            if !fc.scale.iter().all(|v| v.is_finite() && *v > 0.0) {
                return Err(FlexCompLowerError::InvalidMaterial {
                    name: fc.name.clone(),
                    reason: "direct/gmsh 3D solid scale components must be finite and > 0",
                });
            }
            if fc.point.len() < 12 || fc.point.len() % 3 != 0 {
                return Err(FlexCompLowerError::Unsupported {
                    name: fc.name.clone(),
                    reason: "direct/gmsh 3D solid requires point attribute with 3*N coordinates (N >= 4)",
                });
            }
            if fc.element.len() < 4 || fc.element.len() % 4 != 0 {
                return Err(FlexCompLowerError::Unsupported {
                    name: fc.name.clone(),
                    reason: "direct/gmsh 3D solid requires element attribute with 4*T vertex indices",
                });
            }
            let [sx, sy, sz] = fc.scale;
            let pts: Vec<[f64; 3]> = fc
                .point
                .chunks_exact(3)
                .map(|c| [c[0] * sx, c[1] * sy, c[2] * sz])
                .collect();
            let elems: Vec<[usize; 4]> = fc
                .element
                .chunks_exact(4)
                .map(|c| [c[0] as usize, c[1] as usize, c[2] as usize, c[3] as usize])
                .collect();
            (pts, elems)
        }
        MjcfFlexCompType::Mesh => {
            let Some(origin) = fc.origin else {
                return Err(FlexCompLowerError::Unsupported {
                    name: fc.name.clone(),
                    reason: "3D flexcomp type=\"mesh\" requires origin=\"x y z\" interior apex point",
                });
            };
            if !origin.iter().all(|v| v.is_finite()) {
                return Err(FlexCompLowerError::InvalidMaterial {
                    name: fc.name.clone(),
                    reason: "3D flexcomp type=\"mesh\" origin must contain finite coordinates",
                });
            }
            let (mut pts, tris) = resolve_flexcomp_mesh_geometry(fc, meshes)?;
            let origin_vid = pts.len();
            pts.push(origin);
            let elems: Vec<[usize; 4]> = tris
                .into_iter()
                .map(|[a, b, c]| [a, b, c, origin_vid])
                .collect();
            (pts, elems)
        }
        _ => {
            return Err(FlexCompLowerError::Unsupported {
                name: fc.name.clone(),
                reason: "direct 3D solid spec requires type=\"direct\" or type=\"mesh\"",
            });
        }
    };

    let (contact_config, friction_coeff, contact_margin_m, pins) = lower_contact_and_pins(fc);
    let world_pose = parent_world_pose.compose(fc.pose);

    Ok(FlexCompDirectSolidSpec {
        points,
        tets,
        pos_m: world_pose.pos,
        quat_wxyz: world_pose.quat,
        total_mass_kg: fc.mass,
        contact_radius_m: fc.radius,
        contact_margin_m,
        friction_coeff,
        material: EdgeHyperMaterial {
            young_modulus: el.young,
            poisson_ratio: el.poisson,
            damping: el.damping,
        },
        constitutive: EdgeTetConstitutive::StableNeoHookean,
        stretch_yield_strain: el.stress_yield.and_then(|[s, _]| (s > 0.0).then_some(s)),
        gravity_m_s2,
        contact_config,
        pins,
    })
}

/// Translate a 3D embedded-mesh or `dof="radial"` [`MjcfFlexComp`] into a
/// [`FlexCompEmbeddedSolidSpec`] using coarse `FlexInterpCage` (`trilinear` / `quadratic`
/// solid or shrink-wrapped `ShellTfi` hollow cage) with FCM cut-cell quadrature (`Q2`).
///
/// # Errors
/// Refuses invalid materials, unsupported DOFs, or missing/empty mesh assets.
pub fn mjcf_flexcomp_to_embedded_solid_spec(
    fc: &MjcfFlexComp,
    meshes: &[MjcfMeshAsset],
    parent_world_pose: MjcfPose,
    gravity_m_s2: [f64; 3],
) -> Result<FlexCompEmbeddedSolidSpec, FlexCompLowerError> {
    if fc.dim != 3 {
        return Err(FlexCompLowerError::Unsupported {
            name: fc.name.clone(),
            reason: "embedded solid lowering requires dim=\"3\"",
        });
    }
    let Some(el) = fc.elasticity else {
        return Err(FlexCompLowerError::InvalidMaterial {
            name: fc.name.clone(),
            reason: "missing <elasticity young=\"...\" poisson=\"...\"/> child element",
        });
    };
    if !el.young.is_finite() || el.young <= 0.0 {
        return Err(FlexCompLowerError::InvalidMaterial {
            name: fc.name.clone(),
            reason: "<elasticity young=\"...\"/> must be strictly positive",
        });
    }
    let mode = match fc.dof {
        MjcfFlexDof::Trilinear => FlexInterpMode::Solid { order: 1 },
        MjcfFlexDof::Quadratic => FlexInterpMode::Solid { order: 2 },
        MjcfFlexDof::Radial => FlexInterpMode::ShellTfi { order: 1 },
        MjcfFlexDof::Full | MjcfFlexDof::TwoD => {
            return Err(FlexCompLowerError::Unsupported {
                name: fc.name.clone(),
                reason: "embedded solid lowering requires dof=\"trilinear|quadratic|radial\"",
            });
        }
    };
    let (vertices, triangles) = match fc.comp_type {
        MjcfFlexCompType::Mesh => resolve_flexcomp_mesh_geometry(fc, meshes)?,
        MjcfFlexCompType::Grid | MjcfFlexCompType::Box => {
            let [nx, ny, nz] = fc.count;
            if nx < 2 || ny < 2 || nz < 2 {
                return Err(FlexCompLowerError::InvalidMaterial {
                    name: fc.name.clone(),
                    reason: "3D grid/box count must be >= [2, 2, 2]",
                });
            }
            let half = [
                0.5 * ((nx - 1) as f64) * fc.spacing[0],
                0.5 * ((ny - 1) as f64) * fc.spacing[1],
                0.5 * ((nz - 1) as f64) * fc.spacing[2],
            ];
            let mut verts = Vec::with_capacity(nx * ny * nz);
            for ix in 0..nx {
                for iy in 0..ny {
                    for iz in 0..nz {
                        verts.push([
                            -half[0] + (ix as f64) * fc.spacing[0],
                            -half[1] + (iy as f64) * fc.spacing[1],
                            -half[2] + (iz as f64) * fc.spacing[2],
                        ]);
                    }
                }
            }
            let idx = |i: usize, j: usize, k: usize| -> usize { i * ny * nz + j * nz + k };
            let mut tris = Vec::new();
            for ix in 0..(nx - 1) {
                for iy in 0..(ny - 1) {
                    tris.push([idx(ix, iy, 0), idx(ix + 1, iy + 1, 0), idx(ix + 1, iy, 0)]);
                    tris.push([idx(ix, iy, 0), idx(ix, iy + 1, 0), idx(ix + 1, iy + 1, 0)]);
                    tris.push([
                        idx(ix, iy, nz - 1),
                        idx(ix + 1, iy, nz - 1),
                        idx(ix + 1, iy + 1, nz - 1),
                    ]);
                    tris.push([
                        idx(ix, iy, nz - 1),
                        idx(ix + 1, iy + 1, nz - 1),
                        idx(ix, iy + 1, nz - 1),
                    ]);
                }
            }
            for ix in 0..(nx - 1) {
                for iz in 0..(nz - 1) {
                    tris.push([idx(ix, 0, iz), idx(ix + 1, 0, iz), idx(ix + 1, 0, iz + 1)]);
                    tris.push([idx(ix, 0, iz), idx(ix + 1, 0, iz + 1), idx(ix, 0, iz + 1)]);
                    tris.push([
                        idx(ix, ny - 1, iz),
                        idx(ix + 1, ny - 1, iz + 1),
                        idx(ix + 1, ny - 1, iz),
                    ]);
                    tris.push([
                        idx(ix, ny - 1, iz),
                        idx(ix, ny - 1, iz + 1),
                        idx(ix + 1, ny - 1, iz + 1),
                    ]);
                }
            }
            for iy in 0..(ny - 1) {
                for iz in 0..(nz - 1) {
                    tris.push([idx(0, iy, iz), idx(0, iy + 1, iz + 1), idx(0, iy + 1, iz)]);
                    tris.push([idx(0, iy, iz), idx(0, iy, iz + 1), idx(0, iy + 1, iz + 1)]);
                    tris.push([
                        idx(nx - 1, iy, iz),
                        idx(nx - 1, iy + 1, iz),
                        idx(nx - 1, iy + 1, iz + 1),
                    ]);
                    tris.push([
                        idx(nx - 1, iy, iz),
                        idx(nx - 1, iy + 1, iz + 1),
                        idx(nx - 1, iy, iz + 1),
                    ]);
                }
            }
            (verts, tris)
        }
        _ => {
            return Err(FlexCompLowerError::Unsupported {
                name: fc.name.clone(),
                reason: "embedded solid lowering supports type=\"mesh|grid|box\"",
            });
        }
    };
    let (contact_config, friction_coeff, contact_margin_m, pins) = lower_contact_and_pins(fc);
    let world_pose = parent_world_pose.compose(fc.pose);
    let cell_counts = fc.cellcount.unwrap_or([2, 2, 2]);
    Ok(FlexCompEmbeddedSolidSpec {
        vertices,
        triangles,
        mode,
        cell_counts,
        fcm_quad_order: 3,
        pos_m: world_pose.pos,
        quat_wxyz: world_pose.quat,
        total_mass_kg: fc.mass,
        contact_radius_m: fc.radius,
        contact_margin_m,
        friction_coeff,
        material: EdgeHyperMaterial {
            young_modulus: el.young,
            poisson_ratio: el.poisson,
            damping: el.damping,
        },
        constitutive: EdgeTetConstitutive::StableNeoHookean,
        stretch_yield_strain: el.stress_yield.and_then(|[s, _]| (s > 0.0).then_some(s)),
        gravity_m_s2,
        contact_config,
        pins,
    })
}

/// Compile one parsed 3D [`MjcfFlexComp`] (`type="grid|box|direct|mesh|gmsh"`) into an
/// executable [`CompiledFlexCompSolid`], resolving `<asset><mesh>` references from `meshes`.
///
/// # Errors
/// Propagates translation or `fs-solid` compilation refusals.
pub fn compile_mjcf_flexcomp_with_meshes(
    fc: &MjcfFlexComp,
    meshes: &[MjcfMeshAsset],
    parent_world_pose: MjcfPose,
    gravity_m_s2: [f64; 3],
) -> Result<CompiledFlexCompSolid, FlexCompLowerError> {
    let mut compiled = match fc.comp_type {
        MjcfFlexCompType::Mesh
            if matches!(
                fc.dof,
                MjcfFlexDof::Trilinear | MjcfFlexDof::Quadratic | MjcfFlexDof::Radial
            ) =>
        {
            let spec =
                mjcf_flexcomp_to_embedded_solid_spec(fc, meshes, parent_world_pose, gravity_m_s2)?;
            compile_flexcomp_embedded_solid(&spec).map_err(|source| {
                FlexCompLowerError::Compile {
                    name: fc.name.clone(),
                    source,
                }
            })?
        }
        MjcfFlexCompType::Grid | MjcfFlexCompType::Box
            if matches!(fc.dof, MjcfFlexDof::Radial) =>
        {
            let spec =
                mjcf_flexcomp_to_embedded_solid_spec(fc, meshes, parent_world_pose, gravity_m_s2)?;
            compile_flexcomp_embedded_solid(&spec).map_err(|source| {
                FlexCompLowerError::Compile {
                    name: fc.name.clone(),
                    source,
                }
            })?
        }
        MjcfFlexCompType::Direct | MjcfFlexCompType::Mesh | MjcfFlexCompType::Gmsh => {
            let spec =
                mjcf_flexcomp_to_direct_solid_spec(fc, meshes, parent_world_pose, gravity_m_s2)?;
            compile_flexcomp_direct_solid(&spec).map_err(|source| FlexCompLowerError::Compile {
                name: fc.name.clone(),
                source,
            })?
        }
        _ => {
            let spec = mjcf_flexcomp_to_grid_spec(fc, parent_world_pose, gravity_m_s2)?;
            compile_flexcomp_grid_solid(&spec).map_err(|source| FlexCompLowerError::Compile {
                name: fc.name.clone(),
                source,
            })?
        }
    };
    if fc.rigid {
        compiled.pinned.fill(true);
    }
    Ok(compiled)
}

/// Compile one parsed [`MjcfFlexComp`] into an executable [`CompiledFlexCompSolid`].
///
/// # Errors
/// Propagates translation or `fs-solid` compilation refusals.
pub fn compile_mjcf_flexcomp(
    fc: &MjcfFlexComp,
    parent_world_pose: MjcfPose,
    gravity_m_s2: [f64; 3],
) -> Result<CompiledFlexCompSolid, FlexCompLowerError> {
    compile_mjcf_flexcomp_with_meshes(fc, &[], parent_world_pose, gravity_m_s2)
}

fn collect_body_flexcomps(
    body: &MjcfBody,
    meshes: &[MjcfMeshAsset],
    parent_pose: MjcfPose,
    gravity_m_s2: [f64; 3],
    out: &mut Vec<(String, CompiledFlexCompSolid)>,
) -> Result<(), FlexCompLowerError> {
    let body_pose = parent_pose.compose(body.pose);
    for fc in &body.flexcomps {
        let compiled = compile_mjcf_flexcomp_with_meshes(fc, meshes, body_pose, gravity_m_s2)?;
        out.push((fc.name.clone(), compiled));
    }
    for child in &body.children {
        collect_body_flexcomps(child, meshes, body_pose, gravity_m_s2, out)?;
    }
    Ok(())
}

/// Lower every `<flexcomp>` in `doc` (both `<worldbody>` and nested `<body>` subtrees,
/// composing static/initial body poses deterministically in declaration order) into
/// executable K5+K3+K6+H2 [`CompiledFlexCompSolid`] instances.
///
/// # Errors
/// Refuses the document fail-closed if any `<flexcomp>` fails admission or compilation.
pub fn compile_mjcf_document_flexcomps(
    doc: &MjcfDocument,
) -> Result<Vec<(String, CompiledFlexCompSolid)>, FlexCompLowerError> {
    let gravity = doc.option.gravity_m_s2;
    let meshes = &doc.assets.meshes;
    let mut out = Vec::new();
    for fc in &doc.world_flexcomps {
        let compiled =
            compile_mjcf_flexcomp_with_meshes(fc, meshes, MjcfPose::default(), gravity)?;
        out.push((fc.name.clone(), compiled));
    }
    for body in &doc.bodies {
        collect_body_flexcomps(body, meshes, MjcfPose::default(), gravity, &mut out)?;
    }
    Ok(out)
}

/// Unified compiled deformable returned when lowering a mixed-dimension MJCF document
/// containing 3D tetrahedral solids and/or 2D $CR_1$ + membrane shells.
#[derive(Clone, Debug)]
pub enum CompiledMjcfFlexComp {
    /// Executable 3D tetrahedral solid (`dim="3"`).
    Solid3d(Box<CompiledFlexCompSolid>),
    /// Executable 2D curved-rest $CR_1$ + `EdgeTriMesh` + dynamic-BVH shell (`dim="2"`).
    Shell2d(Box<CompiledFlexCompShell>),
    /// Executable 1D Bergou/Bishop-frame Discrete Elastic Rod (`dim="1"`).
    Rod1d(Box<CompiledFlexCompRod>),
}

fn lower_contact_and_pins(
    fc: &MjcfFlexComp,
) -> (FlexPassiveContactConfig, f64, f64, Vec<FlexCompPinSelector>) {
    let mut contact_config = FlexPassiveContactConfig::default();
    let mut friction_coeff = 1.0_f64;
    let mut contact_margin_m = 0.0_f64;
    if let Some(ct) = fc.contact {
        friction_coeff = ct.friction[0];
        contact_margin_m = ct.margin.max(0.0);
        match ct.solref {
            MjcfSolRef::DirectStiffnessDamping { stiffness, .. } if stiffness > 0.0 => {
                contact_config.omega2 = stiffness;
            }
            MjcfSolRef::TimeConstDampRatio {
                timeconst_s,
                dampratio,
            } => {
                let default_sr = MjcfSolRef::default();
                if ct.solref != default_sr && timeconst_s > 0.0 && dampratio > 0.0 {
                    let omega = 1.0 / (timeconst_s * dampratio);
                    contact_config.omega2 = omega * omega;
                }
            }
            _ => {}
        }
    }
    let mut pins = Vec::new();
    for pin in &fc.pins {
        for &id in &pin.id {
            pins.push(FlexCompPinSelector::Id(id as usize));
        }
        for pair in pin.range.chunks_exact(2) {
            pins.push(FlexCompPinSelector::Range(
                pair[0] as usize,
                pair[1] as usize,
            ));
        }
        if fc.dim == 2 {
            for pair in pin.grid.chunks_exact(2) {
                pins.push(FlexCompPinSelector::Grid([
                    pair[0] as usize,
                    pair[1] as usize,
                    0,
                ]));
            }
            for quad in pin.gridrange.chunks_exact(4) {
                pins.push(FlexCompPinSelector::GridRange(
                    [quad[0] as usize, quad[1] as usize, 0],
                    [quad[2] as usize, quad[3] as usize, 0],
                ));
            }
        } else {
            for triple in pin.grid.chunks_exact(3) {
                pins.push(FlexCompPinSelector::Grid([
                    triple[0] as usize,
                    triple[1] as usize,
                    triple[2] as usize,
                ]));
            }
            for sextet in pin.gridrange.chunks_exact(6) {
                pins.push(FlexCompPinSelector::GridRange(
                    [sextet[0] as usize, sextet[1] as usize, sextet[2] as usize],
                    [sextet[3] as usize, sextet[4] as usize, sextet[5] as usize],
                ));
            }
        }
    }
    (contact_config, friction_coeff, contact_margin_m, pins)
}

/// Build a watertight outward-oriented closed 2D manifold shell from the boundary
/// faces of an `[nx, ny, nz]` lattice mapped through `map_vertex(u_in_unit_cube, half_extents)`.
///
/// Vertices are ordered in `(iz, ix, iy)` order so the entire bottom face (`iz == 0`)
/// occupies contiguous indices `0 .. nx * ny` and the top face occupies the final `nx * ny`.
fn build_closed_procedural_shell<F>(
    name: &str,
    count: [usize; 3],
    spacing: [f64; 3],
    map_vertex: F,
) -> Result<(Vec<[f64; 3]>, Vec<[usize; 3]>, BTreeMap<(usize, usize, usize), usize>), FlexCompLowerError>
where
    F: Fn([f64; 3], [f64; 3]) -> [f64; 3],
{
    let [nx, ny, nz] = count;
    if nx < 2 || ny < 2 || nz < 2 {
        return Err(FlexCompLowerError::Unsupported {
            name: name.to_owned(),
            reason: "closed 2D box/ellipsoid/cylinder shell requires count >= [2, 2, 2]",
        });
    }
    if !spacing.iter().all(|v| v.is_finite() && *v > 0.0) {
        return Err(FlexCompLowerError::InvalidMaterial {
            name: name.to_owned(),
            reason: "flexcomp spacing components must be finite and > 0",
        });
    }
    let half_extents = [
        0.5 * ((nx - 1) as f64) * spacing[0],
        0.5 * ((ny - 1) as f64) * spacing[1],
        0.5 * ((nz - 1) as f64) * spacing[2],
    ];
    let mut points = Vec::new();
    let mut index_map = BTreeMap::new();
    for iz in 0..nz {
        let uz = -1.0 + 2.0 * (iz as f64) / ((nz - 1) as f64);
        for ix in 0..nx {
            let ux = -1.0 + 2.0 * (ix as f64) / ((nx - 1) as f64);
            for iy in 0..ny {
                let is_boundary = ix == 0
                    || ix + 1 == nx
                    || iy == 0
                    || iy + 1 == ny
                    || iz == 0
                    || iz + 1 == nz;
                if !is_boundary {
                    continue;
                }
                let uy = -1.0 + 2.0 * (iy as f64) / ((ny - 1) as f64);
                let vid = points.len();
                points.push(map_vertex([ux, uy, uz], half_extents));
                index_map.insert((ix, iy, iz), vid);
            }
        }
    }

    let n_quads = 2 * ((nx - 1) * (ny - 1) + (nx - 1) * (nz - 1) + (ny - 1) * (nz - 1));
    let mut triangles = Vec::with_capacity(2 * n_quads);
    let vid = |ix: usize, iy: usize, iz: usize| -> usize { index_map[&(ix, iy, iz)] };

    // -Z face (iz = 0, outward normal -Z) and +Z face (iz = nz - 1, outward normal +Z).
    for ix in 0..(nx - 1) {
        for iy in 0..(ny - 1) {
            let v00 = vid(ix, iy, 0);
            let v10 = vid(ix + 1, iy, 0);
            let v01 = vid(ix, iy + 1, 0);
            let v11 = vid(ix + 1, iy + 1, 0);
            triangles.push([v00, v01, v11]);
            triangles.push([v00, v11, v10]);

            let t00 = vid(ix, iy, nz - 1);
            let t10 = vid(ix + 1, iy, nz - 1);
            let t01 = vid(ix, iy + 1, nz - 1);
            let t11 = vid(ix + 1, iy + 1, nz - 1);
            triangles.push([t00, t10, t11]);
            triangles.push([t00, t11, t01]);
        }
    }
    // -Y face (iy = 0, outward normal -Y) and +Y face (iy = ny - 1, outward normal +Y).
    for ix in 0..(nx - 1) {
        for iz in 0..(nz - 1) {
            let v00 = vid(ix, 0, iz);
            let v10 = vid(ix + 1, 0, iz);
            let v01 = vid(ix, 0, iz + 1);
            let v11 = vid(ix + 1, 0, iz + 1);
            triangles.push([v00, v10, v11]);
            triangles.push([v00, v11, v01]);

            let t00 = vid(ix, ny - 1, iz);
            let t10 = vid(ix + 1, ny - 1, iz);
            let t01 = vid(ix, ny - 1, iz + 1);
            let t11 = vid(ix + 1, ny - 1, iz + 1);
            triangles.push([t00, t01, t11]);
            triangles.push([t00, t11, t10]);
        }
    }
    // -X face (ix = 0, outward normal -X) and +X face (ix = nx - 1, outward normal +X).
    for iy in 0..(ny - 1) {
        for iz in 0..(nz - 1) {
            let v00 = vid(0, iy, iz);
            let v10 = vid(0, iy + 1, iz);
            let v01 = vid(0, iy, iz + 1);
            let v11 = vid(0, iy + 1, iz + 1);
            triangles.push([v00, v01, v11]);
            triangles.push([v00, v11, v10]);

            let t00 = vid(nx - 1, iy, iz);
            let t10 = vid(nx - 1, iy + 1, iz);
            let t01 = vid(nx - 1, iy, iz + 1);
            let t11 = vid(nx - 1, iy + 1, iz + 1);
            triangles.push([t00, t10, t11]);
            triangles.push([t00, t11, t01]);
        }
    }

    Ok((points, triangles, index_map))
}

/// Build an open planar circular/elliptical 2D membrane in the XY plane (`z = 0`)
/// using the singularity-free elliptical-grid diffeomorphism `[-1,1]^2 -> unit disk`.
fn build_disc_procedural_shell(
    name: &str,
    count: [usize; 3],
    spacing: [f64; 3],
) -> Result<(Vec<[f64; 3]>, Vec<[usize; 3]>, BTreeMap<(usize, usize, usize), usize>), FlexCompLowerError>
{
    if count[2] > 1 {
        return Err(FlexCompLowerError::Unsupported {
            name: name.to_owned(),
            reason: "2D disc shell requires count[2] == 1",
        });
    }
    let [nx, ny, _] = count;
    if nx < 2 || ny < 2 {
        return Err(FlexCompLowerError::Unsupported {
            name: name.to_owned(),
            reason: "2D disc shell requires count[0] >= 2 and count[1] >= 2",
        });
    }
    if !(spacing[0].is_finite() && spacing[0] > 0.0 && spacing[1].is_finite() && spacing[1] > 0.0) {
        return Err(FlexCompLowerError::InvalidMaterial {
            name: name.to_owned(),
            reason: "2D disc spacing[0..2] must be finite and > 0",
        });
    }
    let rx = 0.5 * ((nx - 1) as f64) * spacing[0];
    let ry = 0.5 * ((ny - 1) as f64) * spacing[1];
    let mut points = Vec::with_capacity(nx * ny);
    let mut index_map = BTreeMap::new();
    for ix in 0..nx {
        let ux = -1.0 + 2.0 * (ix as f64) / ((nx - 1) as f64);
        let sy = det::sqrt((1.0 - 0.5 * ux * ux).max(0.0));
        for iy in 0..ny {
            let uy = -1.0 + 2.0 * (iy as f64) / ((ny - 1) as f64);
            let sx = det::sqrt((1.0 - 0.5 * uy * uy).max(0.0));
            let vid = points.len();
            points.push([rx * ux * sx, ry * uy * sy, 0.0]);
            index_map.insert((ix, iy, 0), vid);
        }
    }
    let mut triangles = Vec::with_capacity(2 * (nx - 1) * (ny - 1));
    for ix in 0..(nx - 1) {
        for iy in 0..(ny - 1) {
            let v00 = ix * ny + iy;
            let v10 = (ix + 1) * ny + iy;
            let v01 = ix * ny + (iy + 1);
            let v11 = (ix + 1) * ny + (iy + 1);
            triangles.push([v00, v10, v11]);
            triangles.push([v00, v11, v01]);
        }
    }
    Ok((points, triangles, index_map))
}

fn resolve_procedural_shell_pins(
    name: &str,
    dims: [usize; 3],
    index_map: &BTreeMap<(usize, usize, usize), usize>,
    pins: Vec<FlexCompPinSelector>,
) -> Result<Vec<FlexCompPinSelector>, FlexCompLowerError> {
    let [nx, ny, nz] = dims;
    let mut resolved = Vec::with_capacity(pins.len());
    for pin in pins {
        match pin {
            FlexCompPinSelector::Id(_) | FlexCompPinSelector::Range(_, _) => resolved.push(pin),
            FlexCompPinSelector::Grid([ix, iy, iz]) => {
                if ix >= nx || iy >= ny || iz >= nz {
                    return Err(FlexCompLowerError::Unsupported {
                        name: name.to_owned(),
                        reason: "2D procedural shell pin grid coordinate out of bounds",
                    });
                }
                if let Some(&vid) = index_map.get(&(ix, iy, iz)) {
                    resolved.push(FlexCompPinSelector::Id(vid));
                }
            }
            FlexCompPinSelector::GridRange([i0, j0, k0], [i1, j1, k1]) => {
                if i0 > i1 || j0 > j1 || k0 > k1 || i1 >= nx || j1 >= ny || k1 >= nz {
                    return Err(FlexCompLowerError::Unsupported {
                        name: name.to_owned(),
                        reason: "2D procedural shell pin gridrange out of bounds",
                    });
                }
                for ix in i0..=i1 {
                    for iy in j0..=j1 {
                        for iz in k0..=k1 {
                            if let Some(&vid) = index_map.get(&(ix, iy, iz)) {
                                resolved.push(FlexCompPinSelector::Id(vid));
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(resolved)
}

/// Translate one parsed 2D [`MjcfFlexComp`]
/// (`dim == 2`, `type="grid|square|box|ellipsoid|cylinder|disc|direct|mesh"`)
/// and its parent world pose into a pure-physics [`FlexCompShellSpec`], resolving
/// `<asset><mesh>` references from `meshes`.
///
/// Closed procedural shapes (`box`, `ellipsoid`, `cylinder`) and closed `<asset><mesh>`
/// manifolds compile directly into K7 Sherman-Morrison pneumatic cavities as well as $CR_1$ shells.
///
/// # Errors
/// Refuses non-2D flexcomps, unsupported generator/DOF variants, missing/non-positive
/// Young's modulus, invalid scale/spacing, unresolved mesh references, malformed inline
/// direct meshes, or invalid grid counts.
pub fn mjcf_flexcomp_to_shell_spec_with_meshes(
    fc: &MjcfFlexComp,
    meshes: &[MjcfMeshAsset],
    parent_world_pose: MjcfPose,
    gravity_m_s2: [f64; 3],
) -> Result<FlexCompShellSpec, FlexCompLowerError> {
    if fc.dim != 2 {
        return Err(FlexCompLowerError::Unsupported {
            name: fc.name.clone(),
            reason: "only 2D shell <flexcomp dim=\"2\"> is supported by CompiledFlexCompShell",
        });
    }
    if !matches!(fc.dof, MjcfFlexDof::Full | MjcfFlexDof::TwoD) {
        return Err(FlexCompLowerError::Unsupported {
            name: fc.name.clone(),
            reason: "2D shell lowering supports dof=\"full\" or dof=\"2d\"",
        });
    }
    let Some(el) = fc.elasticity else {
        return Err(FlexCompLowerError::InvalidMaterial {
            name: fc.name.clone(),
            reason: "missing <elasticity young=\"...\" poisson=\"...\"/> child element",
        });
    };
    if !el.young.is_finite() || el.young <= 0.0 {
        return Err(FlexCompLowerError::InvalidMaterial {
            name: fc.name.clone(),
            reason: "<elasticity young=\"...\"/> must be strictly positive",
        });
    }

    let mut procedural_index_map: Option<([usize; 3], BTreeMap<(usize, usize, usize), usize>)> =
        None;
    let topology = match fc.comp_type {
        MjcfFlexCompType::Grid | MjcfFlexCompType::Square => {
            if fc.count[2] > 1 {
                return Err(FlexCompLowerError::Unsupported {
                    name: fc.name.clone(),
                    reason: "2D grid/square shell requires count[2] == 1",
                });
            }
            FlexCompShellTopology::Grid {
                count: [fc.count[0], fc.count[1]],
                spacing_m: [fc.spacing[0], fc.spacing[1]],
            }
        }
        MjcfFlexCompType::Box => {
            let (points, triangles, map) =
                build_closed_procedural_shell(&fc.name, fc.count, fc.spacing, |u, h| {
                    [u[0] * h[0], u[1] * h[1], u[2] * h[2]]
                })?;
            procedural_index_map = Some((fc.count, map));
            FlexCompShellTopology::Direct { points, triangles }
        }
        MjcfFlexCompType::Ellipsoid => {
            let (points, triangles, map) =
                build_closed_procedural_shell(&fc.name, fc.count, fc.spacing, |u, h| {
                    let inv = 1.0 / det::sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
                    [h[0] * u[0] * inv, h[1] * u[1] * inv, h[2] * u[2] * inv]
                })?;
            procedural_index_map = Some((fc.count, map));
            FlexCompShellTopology::Direct { points, triangles }
        }
        MjcfFlexCompType::Cylinder => {
            let (points, triangles, map) =
                build_closed_procedural_shell(&fc.name, fc.count, fc.spacing, |u, h| {
                    let sx = det::sqrt((1.0 - 0.5 * u[1] * u[1]).max(0.0));
                    let sy = det::sqrt((1.0 - 0.5 * u[0] * u[0]).max(0.0));
                    [h[0] * u[0] * sx, h[1] * u[1] * sy, h[2] * u[2]]
                })?;
            procedural_index_map = Some((fc.count, map));
            FlexCompShellTopology::Direct { points, triangles }
        }
        MjcfFlexCompType::Disc => {
            let (points, triangles, map) =
                build_disc_procedural_shell(&fc.name, fc.count, fc.spacing)?;
            procedural_index_map = Some(([fc.count[0], fc.count[1], 1], map));
            FlexCompShellTopology::Direct { points, triangles }
        }
        MjcfFlexCompType::Direct => {
            if !fc.scale.iter().all(|v| v.is_finite() && *v > 0.0) {
                return Err(FlexCompLowerError::InvalidMaterial {
                    name: fc.name.clone(),
                    reason: "direct 2D shell scale components must be finite and > 0",
                });
            }
            if fc.point.len() < 9 || fc.point.len() % 3 != 0 {
                return Err(FlexCompLowerError::Unsupported {
                    name: fc.name.clone(),
                    reason: "direct 2D shell requires point attribute with 3*N coordinates (N >= 3)",
                });
            }
            if fc.element.len() < 3 || fc.element.len() % 3 != 0 {
                return Err(FlexCompLowerError::Unsupported {
                    name: fc.name.clone(),
                    reason: "direct 2D shell requires element attribute with 3*T vertex indices",
                });
            }
            let [sx, sy, sz] = fc.scale;
            let points: Vec<[f64; 3]> = fc
                .point
                .chunks_exact(3)
                .map(|c| [c[0] * sx, c[1] * sy, c[2] * sz])
                .collect();
            let triangles: Vec<[usize; 3]> = fc
                .element
                .chunks_exact(3)
                .map(|c| [c[0] as usize, c[1] as usize, c[2] as usize])
                .collect();
            FlexCompShellTopology::Direct { points, triangles }
        }
        MjcfFlexCompType::Mesh => {
            let (points, triangles) = resolve_flexcomp_mesh_geometry(fc, meshes)?;
            FlexCompShellTopology::Direct { points, triangles }
        }
        _ => {
            return Err(FlexCompLowerError::Unsupported {
                name: fc.name.clone(),
                reason: "only type=\"grid|square|box|ellipsoid|cylinder|disc|direct|mesh\" lower to FlexCompShellSpec",
            });
        }
    };

    let elastic_mode = match el.elastic2d {
        MjcfFlexElastic2d::Stretch => FlexCompShellElastic2d::Stretch,
        MjcfFlexElastic2d::Bend => FlexCompShellElastic2d::Bend,
        MjcfFlexElastic2d::Both | MjcfFlexElastic2d::None => FlexCompShellElastic2d::Both,
    };
    let thickness_m = el
        .thickness
        .unwrap_or_else(|| if fc.radius > 0.0 { 2.0 * fc.radius } else { 0.005 });
    let (contact_config, friction_coeff, contact_margin_m, raw_pins) = lower_contact_and_pins(fc);
    let pins = if let Some((dims, ref map)) = procedural_index_map {
        resolve_procedural_shell_pins(&fc.name, dims, map, raw_pins)?
    } else {
        raw_pins
    };
    let enable_self_collision_bvh = fc
        .contact
        .map_or(true, |ct| !matches!(ct.selfcollide, MjcfFlexSelfCollide::None));
    let world_pose = parent_world_pose.compose(fc.pose);

    Ok(FlexCompShellSpec {
        topology,
        pos_m: world_pose.pos,
        quat_wxyz: world_pose.quat,
        total_mass_kg: fc.mass,
        thickness_m,
        contact_radius_m: fc.radius,
        contact_margin_m,
        friction_coeff,
        material: EdgeHyperMaterial {
            young_modulus: el.young,
            poisson_ratio: el.poisson,
            damping: el.damping,
        },
        elastic_mode,
        shear_modulus_pa: (el.shear > 0.0).then_some(el.shear),
        stretch_yield_strain: el.stress_yield.and_then(|[s, _]| (s > 0.0).then_some(s)),
        bend_yield_strain: el.stress_yield.and_then(|[_, b]| (b > 0.0).then_some(b)),
        gravity_m_s2,
        contact_config,
        pins,
        enable_self_collision_bvh,
    })
}

/// Translate one parsed 2D [`MjcfFlexComp`] (`dim == 2`) without external `<asset><mesh>` table.
///
/// # Errors
/// Propagates [`mjcf_flexcomp_to_shell_spec_with_meshes`] refusals.
pub fn mjcf_flexcomp_to_shell_spec(
    fc: &MjcfFlexComp,
    parent_world_pose: MjcfPose,
    gravity_m_s2: [f64; 3],
) -> Result<FlexCompShellSpec, FlexCompLowerError> {
    mjcf_flexcomp_to_shell_spec_with_meshes(fc, &[], parent_world_pose, gravity_m_s2)
}

/// Compile one parsed 2D [`MjcfFlexComp`] into an executable [`CompiledFlexCompShell`],
/// resolving `<asset><mesh>` references from `meshes`.
///
/// # Errors
/// Propagates translation or `fs-solid` compilation refusals.
pub fn compile_mjcf_flexcomp_shell_with_meshes(
    fc: &MjcfFlexComp,
    meshes: &[MjcfMeshAsset],
    parent_world_pose: MjcfPose,
    gravity_m_s2: [f64; 3],
) -> Result<CompiledFlexCompShell, FlexCompLowerError> {
    let spec =
        mjcf_flexcomp_to_shell_spec_with_meshes(fc, meshes, parent_world_pose, gravity_m_s2)?;
    let mut compiled =
        compile_flexcomp_shell(&spec).map_err(|source| FlexCompLowerError::Compile {
            name: fc.name.clone(),
            source,
        })?;
    if fc.rigid {
        compiled.pinned.fill(true);
    }
    Ok(compiled)
}

/// Compile one parsed 2D [`MjcfFlexComp`] into an executable [`CompiledFlexCompShell`].
///
/// # Errors
/// Propagates translation or `fs-solid` compilation refusals.
pub fn compile_mjcf_flexcomp_shell(
    fc: &MjcfFlexComp,
    parent_world_pose: MjcfPose,
    gravity_m_s2: [f64; 3],
) -> Result<CompiledFlexCompShell, FlexCompLowerError> {
    compile_mjcf_flexcomp_shell_with_meshes(fc, &[], parent_world_pose, gravity_m_s2)
}

/// Translate one parsed 1D [`MjcfFlexComp`] (`dim == 1`, `type="grid|direct"`) and its
/// parent world pose into a pure-physics [`FlexCompRodSpec`] backed by `fs-solid::der_rod`.
///
/// # Errors
/// Refuses non-1D flexcomps, unsupported generator/DOF variants, missing/non-positive
/// elasticity or cross-section radius, malformed direct polylines, or out-of-range pins.
pub fn mjcf_flexcomp_to_rod_spec(
    fc: &MjcfFlexComp,
    parent_world_pose: MjcfPose,
    gravity_m_s2: [f64; 3],
) -> Result<FlexCompRodSpec, FlexCompLowerError> {
    if fc.dim != 1 {
        return Err(FlexCompLowerError::Unsupported {
            name: fc.name.clone(),
            reason: "only 1D rod/cable <flexcomp dim=\"1\"> is supported by CompiledFlexCompRod",
        });
    }
    if fc.dof != MjcfFlexDof::Full {
        return Err(FlexCompLowerError::Unsupported {
            name: fc.name.clone(),
            reason: "only dof=\"full\" is supported for 1D DER rods",
        });
    }
    let Some(el) = fc.elasticity else {
        return Err(FlexCompLowerError::InvalidMaterial {
            name: fc.name.clone(),
            reason: "missing <elasticity young=\"...\" poisson=\"...\"/> child element",
        });
    };
    if !el.young.is_finite() || el.young <= 0.0 {
        return Err(FlexCompLowerError::InvalidMaterial {
            name: fc.name.clone(),
            reason: "<elasticity young=\"...\"/> must be strictly positive",
        });
    }
    if !fc.mass.is_finite() || fc.mass <= 0.0 {
        return Err(FlexCompLowerError::InvalidMaterial {
            name: fc.name.clone(),
            reason: "<flexcomp mass=\"...\"/> must be strictly positive",
        });
    }
    if !fc.radius.is_finite() || fc.radius <= 0.0 {
        return Err(FlexCompLowerError::InvalidMaterial {
            name: fc.name.clone(),
            reason: "1D DER rod requires strictly positive radius",
        });
    }

    let world_pose = parent_world_pose.compose(fc.pose);
    let transform_pt = |local: [f64; 3]| -> [f64; 3] {
        let [w, x, y, z] = world_pose.quat;
        let qn = det::sqrt(w * w + x * x + y * y + z * z);
        let (qw, qx, qy, qz) = if qn > 0.0 {
            (w / qn, x / qn, y / qn, z / qn)
        } else {
            (1.0, 0.0, 0.0, 0.0)
        };
        let tx = 2.0 * (qy * local[2] - qz * local[1]);
        let ty = 2.0 * (qz * local[0] - qx * local[2]);
        let tz = 2.0 * (qx * local[1] - qy * local[0]);
        [
            world_pose.pos[0] + local[0] + qw * tx + (qy * tz - qz * ty),
            world_pose.pos[1] + local[1] + qw * ty + (qz * tx - qx * tz),
            world_pose.pos[2] + local[2] + qw * tz + (qx * ty - qy * tx),
        ]
    };

    let local_positions: Vec<[f64; 3]> = match fc.comp_type {
        MjcfFlexCompType::Grid => {
            let n = fc.count[0];
            if n < 3 {
                return Err(FlexCompLowerError::Unsupported {
                    name: fc.name.clone(),
                    reason: "1D grid rod requires count[0] >= 3 vertices",
                });
            }
            if !fc.spacing[0].is_finite() || fc.spacing[0] <= 0.0 {
                return Err(FlexCompLowerError::InvalidMaterial {
                    name: fc.name.clone(),
                    reason: "1D grid rod requires strictly positive spacing[0]",
                });
            }
            let half = 0.5 * ((n - 1) as f64);
            (0..n)
                .map(|i| [((i as f64) - half) * fc.spacing[0], 0.0, 0.0])
                .collect()
        }
        MjcfFlexCompType::Direct => {
            if fc.point.len() < 9 || !fc.point.len().is_multiple_of(3) {
                return Err(FlexCompLowerError::Unsupported {
                    name: fc.name.clone(),
                    reason: "1D direct rod requires at least 3 points (9 coordinates)",
                });
            }
            for &s in &fc.scale {
                if !s.is_finite() || s <= 0.0 {
                    return Err(FlexCompLowerError::InvalidMaterial {
                        name: fc.name.clone(),
                        reason: "1D direct rod scale entries must be finite and > 0",
                    });
                }
            }
            let raw: Vec<[f64; 3]> = fc
                .point
                .chunks_exact(3)
                .map(|c| [c[0] * fc.scale[0], c[1] * fc.scale[1], c[2] * fc.scale[2]])
                .collect();
            if !fc.element.is_empty() {
                if !fc.element.len().is_multiple_of(2) || fc.element.len() / 2 != raw.len() - 1 {
                    return Err(FlexCompLowerError::Unsupported {
                        name: fc.name.clone(),
                        reason: "1D direct rod element list must define an open chain of n_vert - 1 edges",
                    });
                }
                for (e, seg) in fc.element.chunks_exact(2).enumerate() {
                    if seg[0] as usize != e || seg[1] as usize != e + 1 {
                        return Err(FlexCompLowerError::Unsupported {
                            name: fc.name.clone(),
                            reason: "1D direct rod element indices must form sequential chain [0,1, 1,2, ...]",
                        });
                    }
                }
            }
            raw
        }
        _ => {
            return Err(FlexCompLowerError::Unsupported {
                name: fc.name.clone(),
                reason: "only type=\"grid\" and type=\"direct\" lower to 1D DER rods",
            });
        }
    };

    let n_vert = local_positions.len();
    let rest_positions: Vec<[f64; 3]> = local_positions.into_iter().map(transform_pt).collect();
    let (contact_config, friction_coeff, contact_margin_m, pin_selectors) =
        lower_contact_and_pins(fc);

    let mut pinned_vertices = Vec::new();
    for pin in pin_selectors {
        match pin {
            FlexCompPinSelector::Id(v) => {
                if v >= n_vert {
                    return Err(FlexCompLowerError::Unsupported {
                        name: fc.name.clone(),
                        reason: "1D rod pin id out of bounds",
                    });
                }
                if !pinned_vertices.contains(&v) {
                    pinned_vertices.push(v);
                }
            }
            FlexCompPinSelector::Range(lo, hi) => {
                if lo > hi || hi >= n_vert {
                    return Err(FlexCompLowerError::Unsupported {
                        name: fc.name.clone(),
                        reason: "1D rod pin range out of bounds",
                    });
                }
                for v in lo..=hi {
                    if !pinned_vertices.contains(&v) {
                        pinned_vertices.push(v);
                    }
                }
            }
            FlexCompPinSelector::Grid(_) | FlexCompPinSelector::GridRange(_, _) => {
                return Err(FlexCompLowerError::Unsupported {
                    name: fc.name.clone(),
                    reason: "grid pin selectors are unsupported on 1D rods",
                });
            }
        }
    }

    Ok(FlexCompRodSpec {
        rest_positions,
        radius_m: fc.radius,
        total_mass_kg: fc.mass,
        young_modulus_pa: el.young,
        poisson_ratio: el.poisson,
        shear_modulus_pa: (el.shear > 0.0).then_some(el.shear),
        bend_yield_stress_pa: el.stress_yield.and_then(|[s, b]| {
            let y = if b > 0.0 { b } else { s };
            (y > 0.0).then_some(y * el.young)
        }),
        damping_beta_s: el.damping.max(0.0),
        damping_alpha_per_s: 0.0,
        gravity_m_s2,
        contact_margin_m,
        friction_coeff,
        contact_config,
        pinned_vertices,
    })
}

/// Compile one parsed 1D [`MjcfFlexComp`] (`dim == 1`) into an executable [`CompiledFlexCompRod`].
pub fn compile_mjcf_flexcomp_rod(
    fc: &MjcfFlexComp,
    parent_world_pose: MjcfPose,
    gravity_m_s2: [f64; 3],
) -> Result<CompiledFlexCompRod, FlexCompLowerError> {
    let spec = mjcf_flexcomp_to_rod_spec(fc, parent_world_pose, gravity_m_s2)?;
    let mut compiled = compile_flexcomp_rod(&spec).map_err(|source| FlexCompLowerError::Compile {
        name: fc.name.clone(),
        source,
    })?;
    if fc.rigid {
        compiled.pinned.fill(true);
    }
    Ok(compiled)
}

/// Compile any supported 1D DER rod, 2D shell, or 3D solid [`MjcfFlexComp`] into
/// [`CompiledMjcfFlexComp`], resolving `<asset><mesh>` references from `meshes`.
///
/// # Errors
/// Refuses unsupported dimensions or invalid specifications fail-closed.
pub fn compile_mjcf_flexcomp_any_with_meshes(
    fc: &MjcfFlexComp,
    meshes: &[MjcfMeshAsset],
    parent_world_pose: MjcfPose,
    gravity_m_s2: [f64; 3],
) -> Result<CompiledMjcfFlexComp, FlexCompLowerError> {
    match fc.dim {
        3 => compile_mjcf_flexcomp_with_meshes(fc, meshes, parent_world_pose, gravity_m_s2)
            .map(|s| CompiledMjcfFlexComp::Solid3d(Box::new(s))),
        2 => compile_mjcf_flexcomp_shell_with_meshes(fc, meshes, parent_world_pose, gravity_m_s2)
            .map(|s| CompiledMjcfFlexComp::Shell2d(Box::new(s))),
        1 => compile_mjcf_flexcomp_rod(fc, parent_world_pose, gravity_m_s2)
            .map(|r| CompiledMjcfFlexComp::Rod1d(Box::new(r))),
        _ => Err(FlexCompLowerError::Unsupported {
            name: fc.name.clone(),
            reason: "only dim=\"1\" rods, dim=\"2\" shells, and dim=\"3\" solids are supported",
        }),
    }
}

/// Compile any supported 1D rod, 2D shell, or 3D solid [`MjcfFlexComp`] into [`CompiledMjcfFlexComp`].
///
/// # Errors
/// Refuses unsupported dimensions or invalid specifications fail-closed.
pub fn compile_mjcf_flexcomp_any(
    fc: &MjcfFlexComp,
    parent_world_pose: MjcfPose,
    gravity_m_s2: [f64; 3],
) -> Result<CompiledMjcfFlexComp, FlexCompLowerError> {
    compile_mjcf_flexcomp_any_with_meshes(fc, &[], parent_world_pose, gravity_m_s2)
}

fn collect_body_flexcomps_any(
    body: &MjcfBody,
    meshes: &[MjcfMeshAsset],
    parent_pose: MjcfPose,
    gravity_m_s2: [f64; 3],
    out: &mut Vec<(String, CompiledMjcfFlexComp)>,
) -> Result<(), FlexCompLowerError> {
    let body_pose = parent_pose.compose(body.pose);
    for fc in &body.flexcomps {
        let compiled =
            compile_mjcf_flexcomp_any_with_meshes(fc, meshes, body_pose, gravity_m_s2)?;
        out.push((fc.name.clone(), compiled));
    }
    for child in &body.children {
        collect_body_flexcomps_any(child, meshes, body_pose, gravity_m_s2, out)?;
    }
    Ok(())
}

/// Lower every 2D shell and 3D solid `<flexcomp>` in `doc` (both `<worldbody>` and
/// nested `<body>` subtrees) in declaration order into [`CompiledMjcfFlexComp`].
///
/// # Errors
/// Fails closed if any `<flexcomp>` in the document is unsupported or invalid.
pub fn compile_mjcf_document_flexcomps_any(
    doc: &MjcfDocument,
) -> Result<Vec<(String, CompiledMjcfFlexComp)>, FlexCompLowerError> {
    let gravity = doc.option.gravity_m_s2;
    let meshes = &doc.assets.meshes;
    let mut out = Vec::new();
    for fc in &doc.world_flexcomps {
        let compiled =
            compile_mjcf_flexcomp_any_with_meshes(fc, meshes, MjcfPose::default(), gravity)?;
        out.push((fc.name.clone(), compiled));
    }
    for body in &doc.bodies {
        collect_body_flexcomps_any(body, meshes, MjcfPose::default(), gravity, &mut out)?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_io::parse_mjcf_str;

    #[test]
    fn mjcf_flexcomp_grid_drop_converges_to_exact_weight_equilibrium() {
        let xml = r#"
<mujoco model="soft_block_drop">
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <worldbody>
    <flexcomp name="sponge" type="grid" dim="3" count="3 3 3" cellcount="1 1 1"
              spacing="0.05 0.05 0.05" pos="0 0 0.060" mass="1.2" radius="0.004"
              dof="trilinear">
      <elasticity young="250000" poisson="0.30" damping="0.04"/>
      <contact friction="0.7" passive="true"/>
    </flexcomp>
  </worldbody>
</mujoco>
"#;
        let doc = parse_mjcf_str(xml).expect("parse flexcomp MJCF");
        let mut solids = compile_mjcf_document_flexcomps(&doc).expect("compile flexcomps");
        assert_eq!(solids.len(), 1);
        assert_eq!(solids[0].0, "sponge");
        let solid = &mut solids[0].1;

        // Exact mass conservation against XML mass="1.2".
        assert!((solid.total_mass_kg() - 1.2).abs() < 1.0e-12);
        // Trilinear cellcount="1 1 1" -> 2x2x2 = 8 coarse cage nodes.
        assert_eq!(solid.state.flex_pos.len(), 8);

        let dt = doc.option.timestep_s;
        let mut last_receipt = None;
        for _ in 0..250 {
            let rec = solid
                .step_with_ground_plane(dt, 0.0, None)
                .expect("coupled implicit flexcomp step");
            assert!(rec.pcg.converged, "PCG must converge at every step");
            last_receipt = Some(rec);
        }
        let rec = last_receipt.unwrap();
        let expected_weight_n = 1.2 * 9.81;
        let rel_err = (rec.total_normal_force_n - expected_weight_n).abs() / expected_weight_n;
        assert!(
            rel_err < 0.05,
            "settled ground normal force {} N should match exact weight {} N (rel_err={rel_err})",
            rec.total_normal_force_n,
            expected_weight_n
        );
        let z_min = solid
            .state
            .flex_pos
            .iter()
            .map(|p| p[2])
            .fold(f64::INFINITY, f64::min);
        assert!(
            z_min > -0.005,
            "deformable block must stay supported on z=0 plane (z_min={z_min})"
        );
    }

    #[test]
    fn mjcf_flexcomp_body_attached_cantilever_pins_root_face_and_deflects_free_tip() {
        let xml = r#"
<mujoco model="soft_cantilever">
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <worldbody>
    <body name="fixture" pos="0.5 0.0 1.0">
      <flexcomp name="beam" type="grid" dim="3" count="4 2 2"
                spacing="0.06 0.04 0.04" pos="0.1 0 0" mass="0.8"
                dof="full">
        <elasticity young="180000" poisson="0.28" damping="0.05"/>
        <pin gridrange="0 0 0 0 1 1"/>
      </flexcomp>
    </body>
  </worldbody>
</mujoco>
"#;
        let doc = parse_mjcf_str(xml).expect("parse cantilever MJCF");
        let mut solids = compile_mjcf_document_flexcomps(&doc).expect("compile cantilever");
        assert_eq!(solids.len(), 1);
        let solid = &mut solids[0].1;

        // Inherited pose: fixture (0.5, 0, 1.0) + flexcomp (0.1, 0, 0) = (0.6, 0, 1.0).
        let com0 = solid.center_of_mass_m();
        assert!((com0[0] - 0.6).abs() < 1.0e-12);
        assert!((com0[2] - 1.0).abs() < 1.0e-12);
        // 4x2x2 = 16 nodes; ix=0 face has 2x2 = 4 pinned nodes.
        assert_eq!(solid.state.flex_pos.len(), 16);
        assert_eq!(solid.pinned.iter().filter(|&&p| p).count(), 4);

        for _ in 0..80 {
            let rec = solid
                .step_with_contacts(doc.option.timestep_s, &[], None)
                .expect("cantilever step");
            assert!(rec.pcg.converged);
        }

        // Every pinned node stays identically at its world rest position.
        for (i, &is_pinned) in solid.pinned.iter().enumerate() {
            if is_pinned {
                assert_eq!(solid.state.flex_pos[i], solid.world_rest_nodes[i]);
                assert_eq!(solid.state.flex_vel[i], [0.0; 3]);
            }
        }
        // Free tip (ix=3) sags downward under gravity while staying finite and bounded.
        let tip_idx = 3 * 2 * 2;
        let tip_dz = solid.state.flex_pos[tip_idx][2] - solid.world_rest_nodes[tip_idx][2];
        assert!(
            tip_dz < -1.0e-4 && tip_dz > -0.15,
            "cantilever free tip must sag cleanly under gravity, got dz={tip_dz}"
        );
    }

    #[test]
    fn mjcf_flexcomp_lowering_refuses_missing_elasticity_and_2d_shell() {
        let no_elast = parse_mjcf_str(
            r#"<mujoco><worldbody><flexcomp name="x" dim="3" count="2 2 2"/></worldbody></mujoco>"#,
        )
        .unwrap();
        assert!(matches!(
            compile_mjcf_document_flexcomps(&no_elast),
            Err(FlexCompLowerError::InvalidMaterial { .. })
        ));

        let shell_2d = parse_mjcf_str(
            r#"<mujoco><worldbody><flexcomp name="s" dim="2" count="3 3 1"><elasticity young="1e5"/></flexcomp></worldbody></mujoco>"#,
        )
        .unwrap();
        assert!(matches!(
            compile_mjcf_document_flexcomps(&shell_2d),
            Err(FlexCompLowerError::Unsupported { .. })
        ));
    }

    #[test]
    fn mjcf_mixed_2d_shell_and_3d_solid_document_lowers_and_simulates_end_to_end() {
        let xml = r#"
<mujoco model="mixed_cloth_and_sponge">
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <worldbody>
    <flexcomp name="napkin" type="grid" dim="2" count="4 4 1"
              spacing="0.06 0.06 0.01" pos="0 0 0.012" mass="0.4" radius="0.002" dof="2d">
      <elasticity young="400000" poisson="0.30" damping="0.03" thickness="0.003" elastic2d="both"/>
      <contact friction="0.6" selfcollide="bvh" passive="true"/>
    </flexcomp>
    <body name="rack" pos="0.5 0 0.8">
      <flexcomp name="folded_panel" type="direct" dim="2" mass="0.25" radius="0.002"
                point="0 0 0 0.12 0 0 0 0.12 0 0.12 0.12 0.05"
                element="0 1 2 1 3 2">
        <elasticity young="1000000" poisson="0.28" damping="0.02" thickness="0.004" elastic2d="both"/>
        <pin id="0 2"/>
      </flexcomp>
    </body>
    <flexcomp name="sponge" type="grid" dim="3" count="2 2 2" cellcount="1 1 1"
              spacing="0.08 0.08 0.08" pos="-0.5 0 0.2" mass="0.5" dof="trilinear">
      <elasticity young="200000" poisson="0.30" damping="0.02"/>
    </flexcomp>
  </worldbody>
</mujoco>
"#;
        let doc = parse_mjcf_str(xml).expect("parse mixed flexcomp MJCF");
        let mut items =
            compile_mjcf_document_flexcomps_any(&doc).expect("compile mixed 2D+3D flexcomps");
        assert_eq!(items.len(), 3);
        assert_eq!(items[0].0, "napkin");
        assert_eq!(items[1].0, "sponge");
        assert_eq!(items[2].0, "folded_panel");

        // 1. 2D napkin drops onto z=0 plane and settles to exact weight 0.4 * 9.81 = 3.924 N.
        let CompiledMjcfFlexComp::Shell2d(napkin) = &mut items[0].1 else {
            panic!("expected Shell2d for napkin");
        };
        assert!((napkin.total_mass_kg() - 0.4).abs() < 1.0e-12);
        let mut last_napkin = None;
        for _ in 0..220 {
            let rec = napkin
                .step_with_ground_plane(doc.option.timestep_s, 0.0, None)
                .expect("napkin step");
            assert!(rec.pcg.converged);
            last_napkin = Some(rec);
        }
        let w_napkin = 0.4 * 9.81;
        let rel = (last_napkin.unwrap().total_normal_force_n - w_napkin).abs() / w_napkin;
        assert!(
            rel < 0.05,
            "2D napkin settled weight rel_err={rel} (got {} vs {w_napkin})",
            last_napkin.unwrap().total_normal_force_n
        );

        // 2. 3D sponge compiles alongside 2D shells in the same document.
        let CompiledMjcfFlexComp::Solid3d(sponge) = &mut items[1].1 else {
            panic!("expected Solid3d for sponge");
        };
        assert!((sponge.total_mass_kg() - 0.5).abs() < 1.0e-12);
        let rs = sponge.step_with_contacts(0.002, &[], None).expect("sponge step");
        assert!(rs.pcg.converged);

        // 3. Curved-rest direct 2D shell inside a child body has exact zero bending energy at rest
        //    and pins vertices 0,2!
        let CompiledMjcfFlexComp::Shell2d(panel) = &mut items[2].1 else {
            panic!("expected Shell2d for folded_panel");
        };
        assert!((panel.total_mass_kg() - 0.25).abs() < 1.0e-12);
        assert_eq!(panel.pinned, vec![true, false, true, false]);
        // At zero gravity, curved rest shell must stay strictly at rest (zero rest-state force)!
        panel.gravity_m_s2 = [0.0; 3];
        let r_rest = panel
            .step_with_contacts(0.002, &[], None, None)
            .expect("curved-rest equilibrium step");
        assert!(r_rest.pcg.converged);
        assert!(
            r_rest.bending_energy_j < 1.0e-20 && r_rest.membrane_energy_j < 1.0e-20,
            "curved-rest shell must have zero rest elastic energy: bend={}, mem={}",
            r_rest.bending_energy_j,
            r_rest.membrane_energy_j
        );
        // Under gravity, pinned edge stays fixed while free vertices deflect downward.
        panel.gravity_m_s2 = doc.option.gravity_m_s2;
        for _ in 0..30 {
            let r = panel.step_with_contacts(0.002, &[], None, None).unwrap();
            assert!(r.pcg.converged);
        }
        assert_eq!(panel.pos[0], panel.world_rest_nodes[0]);
        assert_eq!(panel.pos[2], panel.world_rest_nodes[2]);
        assert!(panel.pos[3][2] < panel.world_rest_nodes[3][2]);
    }

    #[test]
    fn mjcf_elasticity_yield_wires_k4_3d_clay_and_k2_2d_cardboard_plasticity() {
        let xml = r#"
<mujoco model="plastic_clay_and_cardboard">
  <option timestep="0.002" gravity="0 0 0"/>
  <worldbody>
    <flexcomp name="clay_block" type="grid" dim="3" count="2 2 2" spacing="0.10 0.10 0.10"
              pos="0 0 0.2" mass="0.5" radius="0.005" dof="full">
      <elasticity young="120000" poisson="0.30" damping="0.03" yield="0.005"/>
      <pin gridrange="0 0 0 1 1 0"/>
    </flexcomp>
    <flexcomp name="cardboard" type="grid" dim="2" count="3 2 1" spacing="0.10 0.10 0.10"
              pos="0 0 0.6" mass="0.4" radius="0.002">
      <elasticity young="2000000" poisson="0.30" damping="0.03" thickness="0.006" elastic2d="both" yield="0.002"/>
      <pin gridrange="0 0 0 1"/>
    </flexcomp>
  </worldbody>
</mujoco>"#;
        let doc = parse_mjcf_str(xml).expect("parse plastic flexcomp MJCF");
        let mut items =
            compile_mjcf_document_flexcomps_any(&doc).expect("compile plastic flexcomps");
        assert_eq!(items.len(), 2);

        // 1. 3D clay block lowers yield="0.005" -> stretch_yield_strain = Some(0.005) and yields permanently under shear/compression!
        let CompiledMjcfFlexComp::Solid3d(clay) = &mut items[0].1 else {
            panic!("expected Solid3d for clay_block");
        };
        assert_eq!(clay.stretch_yield_strain, Some(0.005));
        let mut ext_clay = vec![[0.0; 3]; clay.state.flex_pos.len()];
        // Push unpinned top face (z-index 1) strongly in +X shear & -Z compression.
        for (i, &is_pinned) in clay.pinned.iter().enumerate() {
            if !is_pinned {
                ext_clay[i] = [80.0, 0.0, -40.0];
            }
        }
        let mut total_clay_j = 0.0_f64;
        let mut total_clay_tets = 0usize;
        for _ in 0..35 {
            let rec = clay
                .step_with_contacts(0.002, &[], Some(&ext_clay))
                .expect("clay step");
            assert!(rec.pcg.converged);
            total_clay_j += rec.plastic_dissipated_j;
            total_clay_tets += rec.yielded_tets;
        }
        assert!(
            total_clay_tets > 0 && total_clay_j > 0.0,
            "3D clay must yield plastically with positive First-Law dissipation (tets={total_clay_tets}, J={total_clay_j})"
        );
        assert!(
            clay.plastic
                .offsets()
                .iter()
                .flat_map(|o| o.iter())
                .any(|&v| v.abs() > 1.0e-5),
            "permanent isochoric edge-metric plastic strain must be retained"
        );

        // 2. 2D cardboard sheet lowers single yield="0.002" -> bend_yield_strain = Some(0.002)
        //    and properly pins gridrange="0 0 0 1" (indices 0, 1) while creasing permanently!
        let CompiledMjcfFlexComp::Shell2d(card) = &mut items[1].1 else {
            panic!("expected Shell2d for cardboard");
        };
        assert_eq!(
            card.pinned,
            vec![true, true, false, false, false, false],
            "2D <pin gridrange=\"0 0 0 1\"/> must pin ix=0 edge vertices 0 and 1"
        );
        let tip_load = vec![
            [0.0; 3],
            [0.0; 3],
            [0.0; 3],
            [0.0; 3],
            [0.0, 0.0, -5.0],
            [0.0, 0.0, -5.0],
        ];
        let mut total_card_j = 0.0_f64;
        let mut total_card_edges = 0usize;
        for _ in 0..35 {
            let rec = card
                .step_with_contacts(0.002, &[], Some(&tip_load), None)
                .expect("cardboard step");
            assert!(rec.pcg.converged);
            total_card_j += rec.plastic_dissipated_j;
            total_card_edges += rec.yielded_edges;
        }
        assert!(
            total_card_edges > 0 && total_card_j > 0.0,
            "2D cardboard must yield plastically with positive First-Law dissipation (edges={total_card_edges}, J={total_card_j})"
        );
    }

    #[test]
    fn mjcf_procedural_2d_box_ellipsoid_cylinder_disc_and_scaled_direct_shells_are_watertight_and_pneumatic()
    {
        use fs_solid::cavity_gas::{ClosedCavityMesh, PolytropicGasCard, cavity_volume_and_grad_into};

        let xml = r#"
<mujoco model="procedural_2d_shells">
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <worldbody>
    <flexcomp name="cushion" type="box" dim="2" count="3 3 2" spacing="0.08 0.06 0.05"
              pos="0 0 0.20" mass="0.20" radius="0.003" dof="full">
      <elasticity young="100000" poisson="0.30" damping="0.04" thickness="0.003" elastic2d="both"/>
      <pin gridrange="0 0 2 2"/>
    </flexcomp>
    <flexcomp name="balloon" type="ellipsoid" dim="2" count="4 4 4" spacing="0.04 0.03 0.03"
              pos="0.4 0 0.25" mass="0.15" radius="0.003" dof="full">
      <elasticity young="80000" poisson="0.30" damping="0.04" thickness="0.003" elastic2d="both"/>
    </flexcomp>
    <flexcomp name="bellows" type="cylinder" dim="2" count="4 4 3" spacing="0.04 0.04 0.05"
              pos="-0.4 0 0.25" mass="0.22" radius="0.003" dof="full">
      <elasticity young="120000" poisson="0.30" damping="0.04" thickness="0.003" elastic2d="both"/>
      <pin gridrange="0 0 3 3"/>
    </flexcomp>
    <flexcomp name="drumhead" type="disc" dim="2" count="4 4 1" spacing="0.04 0.04 0.01"
              pos="0 0.4 0.20" mass="0.12" radius="0.003" dof="full">
      <elasticity young="90000" poisson="0.28" damping="0.04" thickness="0.003" elastic2d="both"/>
      <pin grid="0 0 0 3 3 0 3 3"/>
    </flexcomp>
    <flexcomp name="scaled_patch" type="direct" dim="2" scale="2.0 3.0 1.0"
              pos="0 -0.4 0.20" mass="0.10" radius="0.003" dof="full"
              point="0 0 0  0.05 0 0  0 0.05 0  0.05 0.05 0"
              element="0 1 3  0 3 2">
      <elasticity young="90000" poisson="0.28" damping="0.04" thickness="0.003" elastic2d="both"/>
    </flexcomp>
  </worldbody>
</mujoco>"#;

        let doc = parse_mjcf_str(xml).expect("parse procedural shells MJCF");
        let mut items =
            compile_mjcf_document_flexcomps_any(&doc).expect("compile procedural 2D shells");
        assert_eq!(items.len(), 5);

        // 1. Box cushion: exact closed volume = (2*0.08) * (2*0.06) * (1*0.05) = 0.00096 m^3,
        //    all 9 bottom-face vertices (iz=0) pinned by gridrange="0 0 2 2"!
        let CompiledMjcfFlexComp::Shell2d(cushion) = &mut items[0].1 else {
            panic!("expected box Shell2d");
        };
        assert_eq!(cushion.pos.len(), 18);
        assert_eq!(cushion.pinned.iter().filter(|&&p| p).count(), 9);
        assert!(cushion.pinned[0..9].iter().all(|&p| p));
        let cm_box = ClosedCavityMesh::new(cushion.pos.len(), cushion.triangles.clone())
            .expect("box shell must be a watertight closed 2-manifold");
        let mut grad = vec![[0.0; 3]; cushion.pos.len()];
        let vol_box = cavity_volume_and_grad_into(&cm_box, &cushion.pos, &mut grad).unwrap();
        assert!(
            (vol_box - 0.16 * 0.12 * 0.05).abs() < 1.0e-12,
            "box cavity volume exact: got {vol_box}"
        );

        // 2. Ellipsoid balloon: watertight closed manifold, every vertex lies exactly on
        //    (x/rx)^2 + (y/ry)^2 + (z/rz)^2 = 1, and inflates under K7 pneumatic overpressure!
        let CompiledMjcfFlexComp::Shell2d(balloon) = &mut items[1].1 else {
            panic!("expected ellipsoid Shell2d");
        };
        let (rx, ry, rz) = (0.06_f64, 0.045_f64, 0.045_f64);
        for p in &balloon.pos {
            let dx = (p[0] - 0.4) / rx;
            let dy = p[1] / ry;
            let dz = (p[2] - 0.25) / rz;
            assert!(
                ((dx * dx + dy * dy + dz * dz) - 1.0).abs() < 1.0e-12,
                "ellipsoid vertex must lie strictly on exact ellipsoid surface: {p:?}"
            );
        }
        let cm_ell = ClosedCavityMesh::new(balloon.pos.len(), balloon.triangles.clone())
            .expect("ellipsoid shell must be watertight");
        let mut grad_e = vec![[0.0; 3]; balloon.pos.len()];
        let v0_ell = cavity_volume_and_grad_into(&cm_ell, &balloon.pos, &mut grad_e).unwrap();
        let analytic_ell = (4.0 / 3.0) * core::f64::consts::PI * rx * ry * rz;
        assert!(
            v0_ell > 0.70 * analytic_ell && v0_ell < analytic_ell,
            "coarse cube-sphere ellipsoid volume must approach analytic: {v0_ell} vs {analytic_ell}"
        );
        // Attach +15 kPa overpressure gas card & confirm zero-gravity radial inflation!
        balloon.gravity_m_s2 = [0.0; 3];
        balloon
            .attach_cavity_gas(PolytropicGasCard {
                reference_pressure_pa: 116_325.0,
                ambient_pressure_pa: 101_325.0,
                polytropic_index: 1.4,
                reference_volume_m3: v0_ell,
            })
            .expect("attach K7 gas to procedural ellipsoid balloon");
        for _ in 0..40 {
            let rec = balloon.step_with_contacts(0.002, &[], None, None).unwrap();
            assert!(rec.pcg.converged);
        }
        let gas_after = balloon.cavity_gas_state().unwrap().unwrap();
        assert!(
            gas_after.volume_m3 > v0_ell * 1.005,
            "pressurized procedural ellipsoid balloon must expand: {} vs {v0_ell}",
            gas_after.volume_m3
        );

        // 3. Cylinder bellows: watertight closed manifold, rim vertices sit exactly on r = 0.06,
        //    all 16 bottom cap vertices pinned by gridrange="0 0 3 3"!
        let CompiledMjcfFlexComp::Shell2d(bellows) = &mut items[2].1 else {
            panic!("expected cylinder Shell2d");
        };
        assert_eq!(bellows.pinned.iter().filter(|&&p| p).count(), 16);
        let cm_cyl = ClosedCavityMesh::new(bellows.pos.len(), bellows.triangles.clone())
            .expect("cylinder shell must be watertight");
        let mut grad_c = vec![[0.0; 3]; bellows.pos.len()];
        let v0_cyl = cavity_volume_and_grad_into(&cm_cyl, &bellows.pos, &mut grad_c).unwrap();
        let analytic_cyl = core::f64::consts::PI * 0.06 * 0.06 * 0.10;
        assert!(
            v0_cyl > 0.80 * analytic_cyl && v0_cyl < analytic_cyl,
            "cylinder volume must approach pi*r^2*h: {v0_cyl} vs {analytic_cyl}"
        );

        // 4. Disc drumhead: open planar circular sheet with 4 corner pins on boundary radius 0.06 m.
        let CompiledMjcfFlexComp::Shell2d(drum) = &mut items[3].1 else {
            panic!("expected disc Shell2d");
        };
        assert_eq!(drum.pos.len(), 16);
        assert_eq!(drum.pinned.iter().filter(|&&p| p).count(), 4);
        for p in &drum.pos {
            let dx = p[0];
            let dy = p[1] - 0.4;
            assert!((p[2] - 0.20).abs() < 1.0e-12);
            assert!(
                det::sqrt(dx * dx + dy * dy) <= 0.06 + 1.0e-12,
                "disc vertex outside circle radius: {p:?}"
            );
        }

        // 5. Direct shell applies scale="2.0 3.0 1.0" -> corner (0.05, 0.05, 0) becomes (0.10, 0.15, 0)!
        let CompiledMjcfFlexComp::Shell2d(patch) = &mut items[4].1 else {
            panic!("expected scaled direct Shell2d");
        };
        assert!((patch.pos[3][0] - 0.10).abs() < 1.0e-12);
        assert!((patch.pos[3][1] - (-0.4 + 0.15)).abs() < 1.0e-12);
    }

    #[test]
    fn mjcf_flexcomp_mesh_2d_shell_mesh_3d_origin_and_direct_3d_tet_lower_and_settle() {
        use fs_solid::cavity_gas::{ClosedCavityMesh, cavity_volume_and_grad_into};

        let xml = r#"
<mujoco model="mesh_and_direct_flex">
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <asset>
    <!-- Closed octahedron surface mesh (6 verts, 8 outward faces) -->
    <mesh name="octa" scale="0.06 0.06 0.06"
          vertex="1 0 0  -1 0 0  0 1 0  0 -1 0  0 0 1  0 0 -1"
          face="0 2 4  2 1 4  1 3 4  3 0 4  2 0 5  1 2 5  3 1 5  0 3 5"/>
  </asset>
  <worldbody>
    <!-- 1. 2D closed pneumatic shell directly from <asset><mesh> -->
    <flexcomp name="octa_balloon" type="mesh" mesh="octa" dim="2" pos="0 0 0.20"
              mass="0.18" radius="0.003" dof="full">
      <elasticity young="120000" poisson="0.30" damping="0.04" thickness="0.003" elastic2d="both"/>
    </flexcomp>
    <!-- 2. 3D star-shaped tetrahedral solid directly from <asset><mesh> + origin="0 0 0" -->
    <flexcomp name="octa_solid" type="mesh" mesh="octa" dim="3" origin="0 0 0" pos="0.3 0 0.070"
              mass="0.60" radius="0.004" dof="full">
      <elasticity young="240000" poisson="0.30" damping="0.04"/>
      <contact friction="0.7" passive="true"/>
    </flexcomp>
    <!-- 3. 3D custom inline tetrahedral mesh (single regular-ish pyramid of 2 tets) -->
    <flexcomp name="direct_tet" type="direct" dim="3" scale="0.08 0.08 0.08" pos="-0.3 0 0.25"
              mass="0.40" radius="0.004" dof="full"
              point="0 0 0  1 0 0  0 1 0  0 0 1  1 1 1"
              element="0 1 2 3  1 2 3 4">
      <elasticity young="200000" poisson="0.28" damping="0.04"/>
      <pin id="0 1 2"/>
    </flexcomp>
  </worldbody>
</mujoco>"#;

        let doc = parse_mjcf_str(xml).expect("parse mesh/direct flexcomp MJCF");
        let mut items =
            compile_mjcf_document_flexcomps_any(&doc).expect("compile mesh + direct flexcomps");
        assert_eq!(items.len(), 3);

        // 1. 2D mesh shell is a watertight closed octahedron with exact volume (4/3)*r^3!
        let CompiledMjcfFlexComp::Shell2d(balloon) = &mut items[0].1 else {
            panic!("expected Shell2d for octa_balloon");
        };
        assert_eq!(balloon.pos.len(), 6);
        assert_eq!(balloon.triangles.len(), 8);
        let cm = ClosedCavityMesh::new(balloon.pos.len(), balloon.triangles.clone())
            .expect("octahedron mesh shell must be watertight");
        let mut grad = vec![[0.0; 3]; 6];
        let vol = cavity_volume_and_grad_into(&cm, &balloon.pos, &mut grad).unwrap();
        let exact_octa_vol = (4.0 / 3.0) * 0.06_f64.powi(3);
        assert!((vol - exact_octa_vol).abs() < 1.0e-12, "got vol={vol} vs {exact_octa_vol}");

        // 2. 3D star-shaped mesh solid has 7 nodes (6 surface + 1 origin) and 8 tets,
        //    conserves exact mass 0.60 kg, and settles cleanly on z = 0 ground plane!
        let CompiledMjcfFlexComp::Solid3d(octa_solid) = &mut items[1].1 else {
            panic!("expected Solid3d for octa_solid");
        };
        assert_eq!(octa_solid.state.flex_pos.len(), 7);
        assert_eq!(octa_solid.mesh.elements().len(), 8);
        assert!((octa_solid.total_mass_kg() - 0.60).abs() < 1.0e-12);
        let mut last_rec = None;
        for _ in 0..180 {
            let rec = octa_solid.step_with_ground_plane(0.002, 0.0, None).unwrap();
            assert!(rec.pcg.converged);
            last_rec = Some(rec);
        }
        let expected_w = 0.60 * 9.81;
        let rel = (last_rec.unwrap().total_normal_force_n - expected_w).abs() / expected_w;
        assert!(rel < 0.08, "3D mesh solid settled ground force rel_err={rel}");

        // 3. Direct 3D tetrahedral solid applies scale="0.08 0.08 0.08", pins base 0..=2,
        //    and sags free apex nodes under gravity!
        let CompiledMjcfFlexComp::Solid3d(dtet) = &mut items[2].1 else {
            panic!("expected Solid3d for direct_tet");
        };
        assert_eq!(dtet.state.flex_pos.len(), 5);
        assert_eq!(dtet.mesh.elements().len(), 2);
        assert_eq!(dtet.pinned, vec![true, true, true, false, false]);
        assert!((dtet.total_mass_kg() - 0.40).abs() < 1.0e-12);
        for _ in 0..40 {
            let rec = dtet.step_with_contacts(0.002, &[], None).unwrap();
            assert!(rec.pcg.converged);
        }
        assert_eq!(dtet.state.flex_pos[0], dtet.world_rest_nodes[0]);
        assert!(dtet.state.flex_pos[4][2] < dtet.world_rest_nodes[4][2]);
    }

    #[test]
    fn mjcf_flexcomp_dim1_der_rod_cantilever_sag_twist_and_ground_contact() {
        let xml = r#"
<mujoco model="der_cable_bench">
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <worldbody>
    <flexcomp name="cantilever_cable" type="grid" dim="1" count="9 1 1"
              spacing="0.05 0.05 0.05" pos="0 0 0.5" mass="0.25" radius="0.008" dof="full">
      <elasticity young="5000000" poisson="0.30" damping="0.005"/>
      <pin id="0 1"/>
      <contact friction="0.6" passive="true"/>
    </flexcomp>
    <flexcomp name="drop_rope" type="direct" dim="1" pos="0 0.2 0.03"
              mass="0.30" radius="0.01" dof="full"
              point="-0.12 0 0  -0.06 0 0  0 0 0  0.06 0 0  0.12 0 0">
      <elasticity young="2000000" poisson="0.30" damping="0.01"/>
      <contact friction="0.7" passive="true"/>
    </flexcomp>
  </worldbody>
</mujoco>"#;
        let doc = parse_mjcf_str(xml).expect("parse dim=1 flexcomp MJCF");
        let mut items =
            compile_mjcf_document_flexcomps_any(&doc).expect("compile dim=1 DER rods");
        assert_eq!(items.len(), 2);

        // 1. Cantilever rod: exact mass conservation, clamped root stays fixed, tip sags & twists!
        let CompiledMjcfFlexComp::Rod1d(cant) = &mut items[0].1 else {
            panic!("expected Rod1d for cantilever_cable");
        };
        assert_eq!(cant.state.positions.len(), 9);
        assert!((cant.total_mass_kg() - 0.25).abs() < 1.0e-12);
        assert!(cant.pinned[0] && cant.pinned[1] && !cant.pinned[8]);
        let p0_rest = cant.state.positions[0];
        let p1_rest = cant.state.positions[1];
        let tip_z0 = cant.state.positions[8][2];
        let mut edge_torques = vec![0.0_f64; cant.component.edge_count()];
        edge_torques[7] = 0.05;
        for _ in 0..120 {
            let rec = cant
                .step_with_contacts_and_torques(0.002, &[], None, &edge_torques, None)
                .expect("cantilever DER step");
            assert!(rec.der.linear_residual_inf < 1.0e-9);
        }
        assert_eq!(cant.state.positions[0], p0_rest);
        assert_eq!(cant.state.positions[1], p1_rest);
        assert!(
            cant.state.positions[8][2] < tip_z0 - 0.005,
            "cantilever tip must sag under gravity: {} vs {tip_z0}",
            cant.state.positions[8][2]
        );
        assert!(
            cant.state.twist[7] > 0.01,
            "axial tip torque must twist DER cable: twist[7]={}",
            cant.state.twist[7]
        );
        // 0-ULP checkpoint/restore round-trip!
        let words = cant.encode_state_words();
        let mut clone_rod = cant.clone();
        clone_rod.reset_to_rest();
        clone_rod.restore_state_words(&words).expect("restore rod");
        assert!(cant.state.bit_eq(&clone_rod.state));

        // 2. Direct free rope drops onto ground plane z = 0 and settles at exact weight equilibrium!
        let CompiledMjcfFlexComp::Rod1d(rope) = &mut items[1].1 else {
            panic!("expected Rod1d for drop_rope");
        };
        assert_eq!(rope.state.positions.len(), 5);
        assert!((rope.total_mass_kg() - 0.30).abs() < 1.0e-12);
        let mut last_rec = None;
        for _ in 0..240 {
            let rec = rope
                .step_with_ground_plane(0.002, 0.0, None)
                .expect("rope ground step");
            last_rec = Some(rec);
        }
        let settled = last_rec.unwrap();
        let expected_w = 0.30 * 9.81;
        let rel = (settled.total_normal_force_n - expected_w).abs() / expected_w;
        assert!(
            rel < 0.08,
            "settled 1D DER rope ground force {} N must match weight {} N (rel={rel})",
            settled.total_normal_force_n,
            expected_w
        );
        for &p in &rope.state.positions {
            assert!(p[2] > 0.004, "rope centerline must stay above floor z=0: {p:?}");
        }
    }
}
