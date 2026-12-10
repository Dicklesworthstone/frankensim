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
    MjcfBody, MjcfDocument, MjcfFlexComp, MjcfFlexCompType, MjcfFlexDof, MjcfPose, MjcfSolRef,
};
use fs_solid::edge_hyper::{EdgeHyperMaterial, EdgeTetConstitutive};
use fs_solid::flex_contact_step::{
    CompiledFlexCompSolid, FlexCompGridDof, FlexCompGridSpec, FlexCompPinSelector,
    FlexContactStepError, compile_flexcomp_grid_solid,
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
}
