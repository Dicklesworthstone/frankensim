//! Direct MJCF `<flexcomp>` lowering into executable K5+K3+K6+H2 deformable solids.
//!
//! Bridges [`fs_io::MjcfFlexComp`] / [`fs_io::MjcfDocument`] into
//! [`fs_solid::flex_contact_step::CompiledFlexCompSolid`], preserving exact
//! body-hierarchy pose composition, grid centering, MuJoCo `GridID` pinning,
//! total physical mass, isotropic continuum elasticity (`E`, `nu`, Rayleigh damping),
//! and metric-carried passive contact settings (`friction`, `margin`, `solref`).

#![forbid(unsafe_code)]

use core::fmt;

use fs_contact::flex_passive_contact::FlexPassiveContactConfig;
use fs_io::mjcf::{
    MjcfBody, MjcfDocument, MjcfFlexComp, MjcfFlexCompType, MjcfFlexDof, MjcfFlexElastic2d,
    MjcfFlexSelfCollide, MjcfPose, MjcfSolRef,
};
use fs_solid::edge_hyper::{EdgeHyperMaterial, EdgeTetConstitutive};
use fs_solid::flex_contact_step::{
    CompiledFlexCompShell, CompiledFlexCompSolid, FlexCompGridDof, FlexCompGridSpec,
    FlexCompPinSelector, FlexCompShellElastic2d, FlexCompShellSpec, FlexCompShellTopology,
    FlexContactStepError, compile_flexcomp_grid_solid, compile_flexcomp_shell,
};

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

/// Compile one parsed [`MjcfFlexComp`] into an executable [`CompiledFlexCompSolid`].
///
/// # Errors
/// Propagates translation or `fs-solid` compilation refusals.
pub fn compile_mjcf_flexcomp(
    fc: &MjcfFlexComp,
    parent_world_pose: MjcfPose,
    gravity_m_s2: [f64; 3],
) -> Result<CompiledFlexCompSolid, FlexCompLowerError> {
    let spec = mjcf_flexcomp_to_grid_spec(fc, parent_world_pose, gravity_m_s2)?;
    compile_flexcomp_grid_solid(&spec).map_err(|source| FlexCompLowerError::Compile {
        name: fc.name.clone(),
        source,
    })
}

fn collect_body_flexcomps(
    body: &MjcfBody,
    parent_pose: MjcfPose,
    gravity_m_s2: [f64; 3],
    out: &mut Vec<(String, CompiledFlexCompSolid)>,
) -> Result<(), FlexCompLowerError> {
    let body_pose = parent_pose.compose(body.pose);
    for fc in &body.flexcomps {
        let compiled = compile_mjcf_flexcomp(fc, body_pose, gravity_m_s2)?;
        out.push((fc.name.clone(), compiled));
    }
    for child in &body.children {
        collect_body_flexcomps(child, body_pose, gravity_m_s2, out)?;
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
    let mut out = Vec::new();
    for fc in &doc.world_flexcomps {
        let compiled = compile_mjcf_flexcomp(fc, MjcfPose::default(), gravity)?;
        out.push((fc.name.clone(), compiled));
    }
    for body in &doc.bodies {
        collect_body_flexcomps(body, MjcfPose::default(), gravity, &mut out)?;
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
    (contact_config, friction_coeff, contact_margin_m, pins)
}

/// Translate one parsed 2D [`MjcfFlexComp`] (`dim == 2`, `type="grid|square|direct"`)
/// and its parent world pose into a pure-physics [`FlexCompShellSpec`].
///
/// # Errors
/// Refuses non-2D flexcomps, unsupported generator/DOF variants, missing/non-positive
/// Young's modulus, malformed inline direct meshes, or invalid grid counts.
pub fn mjcf_flexcomp_to_shell_spec(
    fc: &MjcfFlexComp,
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
        MjcfFlexCompType::Direct => {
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
            let points: Vec<[f64; 3]> = fc
                .point
                .chunks_exact(3)
                .map(|c| [c[0], c[1], c[2]])
                .collect();
            let triangles: Vec<[usize; 3]> = fc
                .element
                .chunks_exact(3)
                .map(|c| [c[0] as usize, c[1] as usize, c[2] as usize])
                .collect();
            FlexCompShellTopology::Direct { points, triangles }
        }
        _ => {
            return Err(FlexCompLowerError::Unsupported {
                name: fc.name.clone(),
                reason: "only type=\"grid\", \"square\", or \"direct\" lower to FlexCompShellSpec",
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
    let (contact_config, friction_coeff, contact_margin_m, pins) = lower_contact_and_pins(fc);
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
        bend_yield_strain: el.stress_yield.and_then(|[_, b]| (b > 0.0).then_some(b)),
        gravity_m_s2,
        contact_config,
        pins,
        enable_self_collision_bvh,
    })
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
    let spec = mjcf_flexcomp_to_shell_spec(fc, parent_world_pose, gravity_m_s2)?;
    compile_flexcomp_shell(&spec).map_err(|source| FlexCompLowerError::Compile {
        name: fc.name.clone(),
        source,
    })
}

/// Compile any supported 2D shell or 3D solid [`MjcfFlexComp`] into [`CompiledMjcfFlexComp`].
///
/// # Errors
/// Refuses unsupported dimensions (`dim == 1`) or invalid specifications fail-closed.
pub fn compile_mjcf_flexcomp_any(
    fc: &MjcfFlexComp,
    parent_world_pose: MjcfPose,
    gravity_m_s2: [f64; 3],
) -> Result<CompiledMjcfFlexComp, FlexCompLowerError> {
    match fc.dim {
        3 => compile_mjcf_flexcomp(fc, parent_world_pose, gravity_m_s2)
            .map(|s| CompiledMjcfFlexComp::Solid3d(Box::new(s))),
        2 => compile_mjcf_flexcomp_shell(fc, parent_world_pose, gravity_m_s2)
            .map(|s| CompiledMjcfFlexComp::Shell2d(Box::new(s))),
        _ => Err(FlexCompLowerError::Unsupported {
            name: fc.name.clone(),
            reason: "only dim=\"2\" shells and dim=\"3\" solids are currently lowered",
        }),
    }
}

fn collect_body_flexcomps_any(
    body: &MjcfBody,
    parent_pose: MjcfPose,
    gravity_m_s2: [f64; 3],
    out: &mut Vec<(String, CompiledMjcfFlexComp)>,
) -> Result<(), FlexCompLowerError> {
    let body_pose = parent_pose.compose(body.pose);
    for fc in &body.flexcomps {
        let compiled = compile_mjcf_flexcomp_any(fc, body_pose, gravity_m_s2)?;
        out.push((fc.name.clone(), compiled));
    }
    for child in &body.children {
        collect_body_flexcomps_any(child, body_pose, gravity_m_s2, out)?;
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
    let mut out = Vec::new();
    for fc in &doc.world_flexcomps {
        let compiled = compile_mjcf_flexcomp_any(fc, MjcfPose::default(), gravity)?;
        out.push((fc.name.clone(), compiled));
    }
    for body in &doc.bodies {
        collect_body_flexcomps_any(body, MjcfPose::default(), gravity, &mut out)?;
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

        // 2. 2D cardboard sheet lowers single yield="0.002" -> bend_yield_strain = Some(0.002) and creases permanently!
        let CompiledMjcfFlexComp::Shell2d(card) = &mut items[1].1 else {
            panic!("expected Shell2d for cardboard");
        };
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
}
