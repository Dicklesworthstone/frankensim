//! E4 electromagnetic forces, torques, demagnetization margins, loss ownership,
//! guaranteed Prager–Synge force enclosure, TEAM 20 static force envelope, and
//! D8 shape-derivative adjoint verification (`frankensim-ext-em-forces-losses-o9im`,
//! `e4.em_force_torque_loss`).

mod common;

use common::{config, limits, material};
use fs_em::{
    force::{
        MaxwellForceLimits,
        audit::{
            CrossCheckStatus, DeformationConvention, DemagnetizationStatus, ForceAuthority,
            ForceClaimDeclaration, HeldCurrentShapeMode, HeldElectricalVariable, VirtualMotion,
            audit_planar_demagnetization, compute_planar_force_enclosure,
            cross_check_planar_force, cross_check_spatial_nonlinear_force, format_force_claim_tag,
            planar_virtual_work_shape_adjoint,
        },
    },
    loss::{
        BertottiModelCard, CoreLossAuthority, CoreLossValidityEnvelope, LossError, LossMechanism,
        LossOwnershipLedger, LossOwnershipReceipt, LossResolution, SteinmetzModelCard,
        WaveformClass,
    },
    planar::{
        MagneticError, PlanarMagnetostatics,
        permanent::{PlanarMagneticMaterial, PlanarRecoilMaterial},
    },
    spatial::{
        MagneticPotentialFace, SpatialMagneticBoundary, SpatialMagneticControls,
        force::SpatialMaxwellForceLimits,
        nonlinear::{
            SpatialNonlinearControls, SpatialNonlinearMagnetostatics, SpatialNonlinearMaterial,
        },
    },
    transfer::PlanarFrame,
};
use fs_evidence::ValidityDomain;
use fs_ga::Se3;
use fs_matdb::{
    ClaimSet, InterpolationPolicy, MaterialCard, MaterialStateId, PropertyClaim, PropertyKey,
    PropertyValue, Provenance, QueryPoint, UncertaintyModel,
};
use fs_material::{
    field_storage::{
        MAGNETIC_PERMEABILITY_DIMS,
        nonlinear::{REVERSIBLE_FIELD_STRENGTH_PROPERTY, ReversibleMagneticMaterial},
        permanent::{
            FIELD_STRENGTH_DIMS, FLUX_DENSITY_DIMS, RECOIL_MAXIMUM_PARALLEL_FIELD_PROPERTY,
            RECOIL_MAXIMUM_TRANSVERSE_FIELD_PROPERTY, RECOIL_MINIMUM_PARALLEL_FIELD_PROPERTY,
            RECOIL_PERMEABILITY_PROPERTY, REMANENT_FLUX_DENSITY_PROPERTY, ResolvedRecoilMaterial,
        },
    },
    state_point::MaterialPropertySelection,
};
use fs_qty::{Dims, QuantitySpec};
use fs_rep_mesh::{Metric2, TriComplex2};
use fs_solver::CheckedCgConfig;

const MU0: f64 = 4.0 * core::f64::consts::PI * 1.0e-7;
const TEMPERATURE_DIMS: Dims = Dims([0, 0, 0, 1, 0, 0]);

fn planar_grid(n: usize, depth: f64) -> (Vec<[f64; 2]>, Vec<[u32; 3]>, TriComplex2) {
    let h = 1.0 / n as f64;
    let mut verts = Vec::with_capacity((n + 1) * (n + 1));
    for j in 0..=n {
        for i in 0..=n {
            verts.push([i as f64 * h, j as f64 * h]);
        }
    }
    let vid = |i: usize, j: usize| (j * (n + 1) + i) as u32;
    let mut faces = Vec::with_capacity(2 * n * n);
    for j in 0..n {
        for i in 0..n {
            let a = vid(i, j);
            let b = vid(i + 1, j);
            let c = vid(i + 1, j + 1);
            let d = vid(i, j + 1);
            // D2 quadrant-mirrored diagonals preserve exact discrete mirror symmetry across both x = 0.5 and y = 0.5.
            if (i < n / 2) == (j < n / 2) {
                faces.push([a, b, c]);
                faces.push([a, c, d]);
            } else {
                faces.push([a, b, d]);
                faces.push([b, c, d]);
            }
        }
    }
    let mesh = TriComplex2::from_indexed_triangles(
        "o9im-planar-force",
        verts.clone(),
        faces.clone(),
        Metric2::planar(depth).unwrap(),
    )
    .unwrap();
    (verts, faces, mesh)
}

fn outer_zero_boundary(n: usize) -> Vec<(usize, f64)> {
    let mut bnd = Vec::new();
    for j in 0..=n {
        for i in 0..=n {
            if i == 0 || i == n || j == 0 || j == n {
                bnd.push((j * (n + 1) + i, 0.0));
            }
        }
    }
    bnd
}

struct AttractingArmatureFixture {
    problem: PlanarMagnetostatics,
    currents: Vec<f64>,
    boundary: Vec<(usize, f64)>,
    enclosed_cells: Vec<usize>,
    u_translate_x: Vec<[f64; 2]>,
    u_rotate_center: Vec<[f64; 2]>,
}

/// Builds a planar attracting ferromagnetic armature next to a fixed stator winding:
/// - Stator coil: x in [0.125, 0.25], y in [0.25, 0.75], J_z = +j0, mu = mu0
/// - Ferromagnetic target armature: x in [0.50, 0.75], y in [0.25, 0.75], J_z = 0, mu = mu_rel * mu0
/// - Enclosed contour box: x in [0.375, 0.875], y in [0.125, 0.875] (pure current-free air on both sides!)
/// - Smooth linear virtual-displacement ramp across the air collar around the armature.
fn build_attracting_armature(
    n: usize,
    mu_rel: f64,
    j0: f64,
    depth: f64,
) -> AttractingArmatureFixture {
    assert!(n % 8 == 0, "grid resolution must be a multiple of 8");
    let (verts, faces, mesh) = planar_grid(n, depth);
    let air = material(MU0);
    let iron = material(mu_rel * MU0);

    let mut mats = Vec::with_capacity(faces.len());
    let mut currents = Vec::with_capacity(faces.len());
    let mut enclosed_cells = Vec::new();
    for (cell, f) in faces.iter().enumerate() {
        let cx = (verts[f[0] as usize][0] + verts[f[1] as usize][0] + verts[f[2] as usize][0]) / 3.0;
        let cy = (verts[f[0] as usize][1] + verts[f[1] as usize][1] + verts[f[2] as usize][1]) / 3.0;
        let in_coil = cx > 0.125 && cx < 0.25 && cy > 0.25 && cy < 0.75;
        let in_iron = cx > 0.50 && cx < 0.75 && cy > 0.25 && cy < 0.75;
        let in_enclosed = cx > 0.375 && cx < 0.875 && cy > 0.125 && cy < 0.875;
        mats.push(if in_iron { iron.clone() } else { air.clone() });
        currents.push(if in_coil { j0 } else { 0.0 });
        if in_enclosed {
            enclosed_cells.push(cell);
        }
    }

    // Continuous piecewise-linear plateau weight:
    // w = 1 on target [0.50, 0.75] x [0.25, 0.75], w = 0 outside [0.375, 0.875] x [0.125, 0.875].
    let weight_at = |p: [f64; 2]| -> f64 {
        let wx = if p[0] <= 0.375 || p[0] >= 0.875 {
            0.0
        } else if p[0] < 0.50 {
            (p[0] - 0.375) / 0.125
        } else if p[0] <= 0.75 {
            1.0
        } else {
            (0.875 - p[0]) / 0.125
        };
        let wy = if p[1] <= 0.125 || p[1] >= 0.875 {
            0.0
        } else if p[1] < 0.25 {
            (p[1] - 0.125) / 0.125
        } else if p[1] <= 0.75 {
            1.0
        } else {
            (0.875 - p[1]) / 0.125
        };
        wx * wy
    };

    let rot_origin = [0.625, 0.50];
    let mut u_translate_x = Vec::with_capacity(verts.len());
    let mut u_rotate_center = Vec::with_capacity(verts.len());
    for &p in &verts {
        let w = weight_at(p);
        u_translate_x.push([w, 0.0]);
        u_rotate_center.push([w * -(p[1] - rot_origin[1]), w * (p[0] - rot_origin[0])]);
    }

    let problem = PlanarMagnetostatics::new(mesh, mats, limits(), &mut || false).unwrap();
    let boundary = outer_zero_boundary(n);
    AttractingArmatureFixture {
        problem,
        currents,
        boundary,
        enclosed_cells,
        u_translate_x,
        u_rotate_center,
    }
}

fn default_declaration(origin: [f64; 3], deformation: DeformationConvention) -> ForceClaimDeclaration {
    ForceClaimDeclaration {
        held_variable: HeldElectricalVariable::ConstantCurrentCoenergy,
        deformation,
        frame_name: "stator_lab_frame".to_string(),
        moment_origin_m: origin,
        material_scope: "induced_linear_air_collar".to_string(),
        gauge_scope: "dirichlet_outer_az_zero".to_string(),
    }
}

#[test]
fn g0_dual_method_consistency_refinement_and_discrepancy_localization() {
    let frame = PlanarFrame::new([0.1, -0.2, 0.05], [0.6, 0.8, 0.0], [-0.8, 0.6, 0.0]).unwrap();
    let decl = default_declaration(
        [0.3, -0.1, 0.0],
        DeformationConvention::RigidTargetNonDeformingLinearExterior,
    );
    let mf_limits = MaxwellForceLimits {
        max_cells: 10_000,
        max_edges: 20_000,
    };

    // Solve at n = 8 (coarse) and n = 32 (refined).
    let fix8 = build_attracting_armature(8, 10.0, 2.0e5, 0.05);
    let field8 = fix8
        .problem
        .solve(&fix8.currents, &fix8.boundary, config(), &mut || false)
        .unwrap();
    let fix16 = build_attracting_armature(32, 10.0, 2.0e5, 0.05);
    let field16 = fix16
        .problem
        .solve(&fix16.currents, &fix16.boundary, config(), &mut || false)
        .unwrap();

    // 1. Consistent regime on n=32: agreement MUST stay ImplementationConsistencyEstimate, NEVER Verified!
    let rcpt16 = cross_check_planar_force(
        &field16,
        &fix16.enclosed_cells,
        &fix16.u_translate_x,
        VirtualMotion::Translation {
            direction_local: [1.0, 0.0],
        },
        &frame,
        decl.clone(),
        mf_limits,
        0.15,
        1.0e-9,
        &mut || false,
    )
    .unwrap();
    assert_eq!(rcpt16.status, CrossCheckStatus::Consistent);
    assert_eq!(
        rcpt16.authority,
        ForceAuthority::ImplementationConsistencyEstimate
    );
    assert!(
        !rcpt16.authority.is_verified(),
        "BANNED SHORTCUT (a): method agreement must NEVER promote to Verified"
    );
    assert!(
        !ForceAuthority::DwrEstimate.is_verified(),
        "BANNED SHORTCUT (b): ordinary DWR must NEVER promote to Verified"
    );
    assert!(
        rcpt16.virtual_work_j < -1.0e-5 && rcpt16.maxwell_generalized_work_j < -1.0e-5,
        "ferromagnetic armature must be attracted in -x toward left coil: vw={}, mw={}",
        rcpt16.virtual_work_j,
        rcpt16.maxwell_generalized_work_j
    );

    // 2. Refinement shrinks the Maxwell-vs-virtual-work discretization gap!
    let rcpt8_strict = cross_check_planar_force(
        &field8,
        &fix8.enclosed_cells,
        &fix8.u_translate_x,
        VirtualMotion::Translation {
            direction_local: [1.0, 0.0],
        },
        &frame,
        decl.clone(),
        mf_limits,
        1.0e-4, // tight tolerance triggers DisagreedDemoted on coarse mesh!
        1.0e-12,
        &mut || false,
    )
    .unwrap();
    assert!(
        rcpt16.rel_discrepancy < rcpt8_strict.rel_discrepancy,
        "mesh refinement must shrink Maxwell vs virtual-work gap: n16={} vs n8={}",
        rcpt16.rel_discrepancy,
        rcpt8_strict.rel_discrepancy
    );
    assert_eq!(rcpt8_strict.status, CrossCheckStatus::DisagreedDemoted);
    assert_eq!(rcpt8_strict.authority, ForceAuthority::DemotedUncertain);
    assert!(
        !rcpt8_strict.localized_hotspots.is_empty(),
        "disagreement must localize offending contour edges"
    );
    // Verify hotspots are strictly sorted descending by traction_jump_n and top hotspot lies on the
    // left contour side (x = 0.375) facing the high-field coil gap!
    for w in rcpt8_strict.localized_hotspots.windows(2) {
        assert!(w[0].traction_jump_n >= w[1].traction_jump_n);
    }
    let top_edge = fix8.problem.mesh().edges()[rcpt8_strict.localized_hotspots[0].entity_id];
    let p0 = fix8.problem.mesh().vertices()[top_edge[0] as usize];
    let p1 = fix8.problem.mesh().vertices()[top_edge[1] as usize];
    let mid_x = 0.5 * (p0[0] + p1[0]);
    assert!(
        mid_x < 0.55,
        "localized top hotspot should sit near the high-gradient gap facing the coil (mid_x={mid_x})"
    );

    // 3. Rotational virtual work vs projected Maxwell torque under rotated PlanarFrame & shifted origin:
    //    (a) symmetric about y = 0.5 -> torque about [0.625, 0.50] must vanish to ~roundoff!
    let rot_rcpt = cross_check_planar_force(
        &field16,
        &fix16.enclosed_cells,
        &fix16.u_rotate_center,
        VirtualMotion::Rotation {
            origin_local_m: [0.625, 0.50],
        },
        &frame,
        decl.clone(),
        mf_limits,
        1.0e-2,
        1.0e-7,
        &mut || false,
    )
    .unwrap();
    assert_eq!(rot_rcpt.status, CrossCheckStatus::Consistent);
    assert!(rot_rcpt.virtual_work_j.abs() < 1.0e-7);
    assert!(rot_rcpt.maxwell_generalized_work_j.abs() < 1.0e-7);

    //    (b) off-center rotation origin [0.625, 0.30] (lever arm dy = +0.20 m) produces nonzero +z torque!
    let u_rot_off: Vec<[f64; 2]> = fix16
        .problem
        .mesh()
        .vertices()
        .iter()
        .zip(&fix16.u_translate_x)
        .map(|(&p, &ut)| {
            let w = ut[0];
            [w * -(p[1] - 0.30), w * (p[0] - 0.625)]
        })
        .collect();
    let off_rot_rcpt = cross_check_planar_force(
        &field16,
        &fix16.enclosed_cells,
        &u_rot_off,
        VirtualMotion::Rotation {
            origin_local_m: [0.625, 0.30],
        },
        &frame,
        decl,
        mf_limits,
        0.15,
        1.0e-7,
        &mut || false,
    )
    .unwrap();
    assert_eq!(off_rot_rcpt.status, CrossCheckStatus::Consistent);
    assert!(
        off_rot_rcpt.virtual_work_j > 1.0e-5 && off_rot_rcpt.maxwell_generalized_work_j > 1.0e-5,
        "off-center torque about [0.625, 0.30] must be strictly positive CCW: vw={}, mw={}",
        off_rot_rcpt.virtual_work_j,
        off_rot_rcpt.maxwell_generalized_work_j
    );

    println!(
        "O9IM_CROSSCHECK tag={} n8_rel={:.4e} n16_rel={:.4e} force_n={:.6e} top_hotspot_x={mid_x:.3}",
        format_force_claim_tag(&rcpt16.declaration, rcpt16.authority),
        rcpt8_strict.rel_discrepancy,
        rcpt16.rel_discrepancy,
        rcpt16.virtual_work_j
    );
}

#[test]
fn g1_guaranteed_prager_synge_functional_force_enclosure() {
    // High-resolution reference solution on n = 32 to check enclosure containment.
    let fix_ref = build_attracting_armature(32, 10.0, 1.5e5, 0.05);
    let field_ref = fix_ref
        .problem
        .solve(&fix_ref.currents, &fix_ref.boundary, config(), &mut || false)
        .unwrap();
    let f_ref = field_ref
        .virtual_work(&fix_ref.u_translate_x, &mut || false)
        .unwrap();

    let decl = default_declaration(
        [0.0; 3],
        DeformationConvention::RigidTargetNonDeformingLinearExterior,
    );
    let eq_cg = CheckedCgConfig {
        tolerance: 1.0e-12,
        max_iterations: 4_000,
        max_corrections: 2,
    };

    let mut widths = Vec::new();
    let mut majorants = Vec::new();
    for n in [8usize, 16] {
        let fix = build_attracting_armature(n, 10.0, 1.5e5, 0.05);
        let field = fix
            .problem
            .solve(&fix.currents, &fix.boundary, config(), &mut || false)
            .unwrap();
        let enc = compute_planar_force_enclosure(
            &field,
            &fix.boundary,
            &fix.u_translate_x,
            decl.clone(),
            eq_cg,
            &mut || false,
        )
        .unwrap();
        assert_eq!(
            enc.authority,
            ForceAuthority::VerifiedFunctionalEnclosure {
                reliability_constant: 1.0
            }
        );
        assert!(enc.authority.is_verified());
        assert!(
            enc.max_rt0_divergence_defect_a < 1.0e-8,
            "RT0 equilibrated flux must satisfy div(q_eq) == J_z: defect={:e}",
            enc.max_rt0_divergence_defect_a
        );
        assert!(
            enc.lower_bound_j <= f_ref && f_ref <= enc.upper_bound_j,
            "guaranteed enclosure [{:.6e}, {:.6e}] MUST enclose reference force {:.6e} on n={n}",
            enc.lower_bound_j,
            enc.upper_bound_j,
            f_ref
        );
        widths.push(enc.half_width_j);
        majorants.push(enc.energy_majorant_j_sqrt);
    }
    assert!(
        widths[1] < widths[0] && majorants[1] < majorants[0],
        "guaranteed enclosure half-width and Prager-Synge majorant must shrink with refinement: widths={widths:?}, majorants={majorants:?}"
    );

    // Cancellation publishes no enclosure.
    let fix8 = build_attracting_armature(8, 10.0, 1.5e5, 0.05);
    let field8 = fix8
        .problem
        .solve(&fix8.currents, &fix8.boundary, config(), &mut || false)
        .unwrap();
    assert!(matches!(
        compute_planar_force_enclosure(
            &field8,
            &fix8.boundary,
            &fix8.u_translate_x,
            decl,
            eq_cg,
            &mut || true,
        ),
        Err(MagneticError::Cancelled)
    ));
    println!(
        "O9IM_ENCLOSURE f_ref={f_ref:.6e} widths=({:.6e}, {:.6e}) majorants=({:.6e}, {:.6e})",
        widths[0], widths[1], majorants[0], majorants[1]
    );
}

fn temperature_dependent_ndfeb_card() -> MaterialCard {
    let valid_t = ValidityDomain::unconstrained().with_quantity(
        "T",
        QuantitySpec::dimensional(TEMPERATURE_DIMS),
        280.0,
        460.0,
    );
    let mut claims = ClaimSet::new();
    let add_curve = |claims: &mut ClaimSet, name: &str, dims: Dims, knots: Vec<(f64, f64)>| {
        claims
            .insert_claim(PropertyClaim {
                key: PropertyKey::new(name, dims),
                value: PropertyValue::Curve {
                    abscissa: "T".into(),
                    abscissa_dims: TEMPERATURE_DIMS,
                    knots,
                    dims,
                },
                validity: valid_t.clone(),
                interpolation: InterpolationPolicy::LinearInside,
                uncertainty: UncertaintyModel::Unstated,
                observations: vec![],
                provenance: Provenance {
                    source: "NdFeB-N42SH temperature-dependent recoil knee fixture".into(),
                    license: "test-only".into(),
                    artifact: None,
                },
            })
            .unwrap();
    };
    add_curve(
        &mut claims,
        RECOIL_PERMEABILITY_PROPERTY,
        MAGNETIC_PERMEABILITY_DIMS,
        vec![(280.0, 1.05 * MU0), (460.0, 1.05 * MU0)],
    );
    add_curve(
        &mut claims,
        REMANENT_FLUX_DENSITY_PROPERTY,
        FLUX_DENSITY_DIMS,
        vec![(280.0, 1.28), (300.0, 1.25), (420.0, 1.05), (460.0, 0.98)],
    );
    // Irreversible knee degrades steeply with temperature: -800 kA/m at 300 K -> -180 kA/m at 420 K!
    add_curve(
        &mut claims,
        RECOIL_MINIMUM_PARALLEL_FIELD_PROPERTY,
        FIELD_STRENGTH_DIMS,
        vec![
            (280.0, -850_000.0),
            (300.0, -800_000.0),
            (420.0, -180_000.0),
            (460.0, -100_000.0),
        ],
    );
    add_curve(
        &mut claims,
        RECOIL_MAXIMUM_PARALLEL_FIELD_PROPERTY,
        FIELD_STRENGTH_DIMS,
        vec![(280.0, 800_000.0), (460.0, 800_000.0)],
    );
    add_curve(
        &mut claims,
        RECOIL_MAXIMUM_TRANSVERSE_FIELD_PROPERTY,
        FIELD_STRENGTH_DIMS,
        vec![(280.0, 900_000.0), (460.0, 900_000.0)],
    );
    MaterialCard::assemble(
        MaterialStateId {
            chemistry: "NdFeB-N42SH".into(),
            phase: "solid".into(),
            process: "sintered".into(),
            revision: 0,
        },
        claims,
        vec![],
    )
    .unwrap()
}

#[test]
fn g1_demagnetization_margin_at_ambient_and_elevated_temperature() {
    let card = temperature_dependent_ndfeb_card();
    let q_ambient = QueryPoint::new()
        .with_quantity("T", QuantitySpec::dimensional(TEMPERATURE_DIMS), 300.0)
        .unwrap();
    let q_hot = QueryPoint::new()
        .with_quantity("T", QuantitySpec::dimensional(TEMPERATURE_DIMS), 420.0)
        .unwrap();
    let law_300k = ResolvedRecoilMaterial::resolve(
        &card,
        &q_ambient,
        MaterialPropertySelection::SingleClaimOnly,
    )
    .unwrap();
    let law_420k = law_300k.at_query_point(&card, &q_hot).unwrap();
    let recoil_300k = PlanarRecoilMaterial::new(law_300k, [1.0, 0.0]).unwrap();

    // Build an 8x8 planar problem with a central magnet block [0.375, 0.625]^2 magnetized in +x
    // plus an opposing stator slot carrying current that creates a demagnetizing H_x < 0 inside the magnet.
    let n = 8usize;
    let (verts, faces, mesh) = planar_grid(n, 0.05);
    let air = material(MU0);
    let mut models = Vec::with_capacity(faces.len());
    let mut currents = Vec::with_capacity(faces.len());
    let mut enclosed = Vec::new();
    for (cell, f) in faces.iter().enumerate() {
        let cx = (verts[f[0] as usize][0] + verts[f[1] as usize][0] + verts[f[2] as usize][0]) / 3.0;
        let cy = (verts[f[0] as usize][1] + verts[f[1] as usize][1] + verts[f[2] as usize][1]) / 3.0;
        let in_mag = cx > 0.375 && cx < 0.625 && cy > 0.375 && cy < 0.625;
        let in_top_coil = cy > 0.875 && cy < 1.0 && cx > 0.25 && cx < 0.75;
        let in_bot_coil = cy > 0.0 && cy < 0.125 && cx > 0.25 && cx < 0.75;
        models.push(if in_mag {
            PlanarMagneticMaterial::Recoil(recoil_300k.clone())
        } else {
            PlanarMagneticMaterial::Linear(air.clone())
        });
        // Opposing coil pair creates H_x < 0 across the central magnet with a pure air buffer around contour y in [0.25, 0.75].
        currents.push(if in_top_coil {
            -2.5e6
        } else if in_bot_coil {
            2.5e6
        } else {
            0.0
        });
        if cx > 0.25 && cx < 0.75 && cy > 0.25 && cy < 0.75 {
            enclosed.push(cell);
        }
    }
    let problem =
        PlanarMagnetostatics::new_with_material_models(mesh, models, limits(), &mut || false)
            .unwrap();
    let field = problem
        .solve(&currents, &outer_zero_boundary(n), config(), &mut || false)
        .unwrap();

    // 1. Ambient 300 K: every magnet element is strictly inside the recoil envelope!
    let amb = audit_planar_demagnetization(&field, None, Some(300.0), &mut || false).unwrap();
    assert_eq!(amb.status, DemagnetizationStatus::WithinRecoilEnvelope);
    assert!(amb.min_margin_a_m > 1.0e5);
    assert_eq!(amb.element_margins.len(), 8);

    // 2. Elevated 420 K: reduced thermal knee breaches demagnetization envelope and localizes cells!
    let hot =
        audit_planar_demagnetization(&field, Some(&law_420k), Some(420.0), &mut || false).unwrap();
    assert!(
        matches!(hot.status, DemagnetizationStatus::KneeBreached { ref breached_cells } if !breached_cells.is_empty()),
        "elevated 420 K knee must detect demagnetization breach: min_margin={}",
        hot.min_margin_a_m
    );
    assert!(hot.min_margin_a_m < 0.0);

    // 3. Cross-check rigid_magnet_virtual_work vs Maxwell stress on the permanent magnet!
    let u_rigid_x: Vec<[f64; 2]> = verts
        .iter()
        .map(|&p| {
            let wx = if p[0] <= 0.25 || p[0] >= 0.75 {
                0.0
            } else if p[0] < 0.375 {
                (p[0] - 0.25) / 0.125
            } else if p[0] <= 0.625 {
                1.0
            } else {
                (0.75 - p[0]) / 0.125
            };
            let wy = if p[1] <= 0.25 || p[1] >= 0.75 {
                0.0
            } else if p[1] < 0.375 {
                (p[1] - 0.25) / 0.125
            } else if p[1] <= 0.625 {
                1.0
            } else {
                (0.75 - p[1]) / 0.125
            };
            [wx * wy, 0.0]
        })
        .collect();
    let frame = PlanarFrame::new([0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]).unwrap();
    let pm_rcpt = cross_check_planar_force(
        &field,
        &enclosed,
        &u_rigid_x,
        VirtualMotion::Translation {
            direction_local: [1.0, 0.0],
        },
        &frame,
        default_declaration(
            [0.5, 0.5, 0.0],
            DeformationConvention::RigidMaterialCarriedRecoilMagnets,
        ),
        MaxwellForceLimits {
            max_cells: 10_000,
            max_edges: 20_000,
        },
        0.1,
        1.0e-6,
        &mut || false,
    )
    .unwrap();
    assert_eq!(pm_rcpt.status, CrossCheckStatus::Consistent);
    assert!(!pm_rcpt.authority.is_verified());

    println!(
        "O9IM_DEMAG amb_min_margin_a_m={:.1} hot_min_margin_a_m={:.1} worst_cell={}",
        amb.min_margin_a_m, hot.min_margin_a_m, hot.worst_cell
    );
}

#[test]
fn g1_core_loss_maps_and_loss_ownership_double_counting_refusal() {
    let envelope = CoreLossValidityEnvelope {
        material_id: "M19-29ga-NOES".to_string(),
        source_provenance: "Epstein-frame sinusoidal catalog dataset".to_string(),
        frequency_range_hz: [20.0, 1_000.0],
        peak_flux_density_range_t: [0.0, 1.8],
        temperature_range_k: [290.0, 430.0],
        waveform: WaveformClass::Sinusoidal,
    };
    let steinmetz = SteinmetzModelCard {
        k_w_m3: 18.5,
        alpha: 1.35,
        beta: 1.92,
        envelope: envelope.clone(),
    };
    let bertotti = BertottiModelCard {
        k_h: 140.0,
        k_c: 0.42,
        k_e: 1.85,
        alpha_h: 1.75,
        envelope,
    };

    let b_cells = [0.8_f64, 1.2, 1.45, 0.95];
    let vols = [2.5e-5_f64, 2.5e-5, 2.5e-5, 2.5e-5];

    // 1. Valid evaluations inside envelope.
    let s_rcpt = steinmetz
        .evaluate_cells(
            &b_cells,
            &vols,
            200.0,
            340.0,
            WaveformClass::Sinusoidal,
            "stator_core",
            "stator_core.steinmetz",
            &mut || false,
        )
        .unwrap();
    assert_eq!(s_rcpt.authority, CoreLossAuthority::ValidatedPostProcessing);
    assert!(s_rcpt.total_loss_w > 0.0);

    let b_200 = bertotti
        .evaluate_cells(
            &b_cells,
            &vols,
            200.0,
            340.0,
            WaveformClass::Sinusoidal,
            "stator_core",
            "stator_core.bertotti",
            &mut || false,
        )
        .unwrap();
    let b_400 = bertotti
        .evaluate_cells(
            &b_cells,
            &vols,
            400.0,
            340.0,
            WaveformClass::Sinusoidal,
            "stator_core",
            "stator_core.bertotti_400",
            &mut || false,
        )
        .unwrap();
    // Exact frequency scaling laws: hysteresis ~ f (2x), classical eddy ~ f^2 (4x)!
    let h_ratio = b_400.hysteresis_loss_w.unwrap() / b_200.hysteresis_loss_w.unwrap();
    let c_ratio = b_400.classical_eddy_loss_w.unwrap() / b_200.classical_eddy_loss_w.unwrap();
    assert!((h_ratio - 2.0).abs() < 1.0e-12);
    assert!((c_ratio - 4.0).abs() < 1.0e-12);

    // 2. Hostile out-of-envelope & waveform mismatches MUST refuse!
    assert!(matches!(
        steinmetz.evaluate_cells(
            &b_cells,
            &vols,
            1_500.0,
            340.0,
            WaveformClass::Sinusoidal,
            "stator_core",
            "bad_f",
            &mut || false,
        ),
        Err(LossError::OutOfValidityEnvelope {
            parameter: "frequency_hz",
            ..
        })
    ));
    assert!(matches!(
        steinmetz.evaluate_cells(
            &[2.1],
            &[1.0e-5],
            200.0,
            340.0,
            WaveformClass::Sinusoidal,
            "stator_core",
            "bad_b",
            &mut || false,
        ),
        Err(LossError::OutOfValidityEnvelope {
            parameter: "peak_flux_density_t",
            ..
        })
    ));
    assert!(matches!(
        steinmetz.evaluate_cells(
            &b_cells,
            &vols,
            200.0,
            340.0,
            WaveformClass::PwmWithHarmonics,
            "stator_core",
            "bad_wave",
            &mut || false,
        ),
        Err(LossError::WaveformMismatch { .. })
    ));

    // 3. PO-2 LossOwnershipLedger anti-double-counting & thermal-credit reconciliation!
    let mut ledger = LossOwnershipLedger::new(1.0e-9).unwrap();
    // Field physics resolves classical eddy currents in "stator_core".
    ledger
        .record(LossOwnershipReceipt {
            loss_id: "stator_core.field_eddy".to_string(),
            region_id: "stator_core".to_string(),
            mechanism: LossMechanism::CoreEddy,
            resolved_or_modelled: LossResolution::ResolvedFieldPhysics,
            upstream_debit_w: 1.25,
            thermal_credit_w: 1.25,
            exclusions: vec!["steinmetz_total_and_bertotti_classical_eddy_excluded".to_string()],
        })
        .unwrap();

    // ADVERSARIAL DOUBLE COUNT #1: Steinmetz total on the SAME region MUST be refused!
    assert!(matches!(
        ledger.record(s_rcpt.ownership.clone()),
        Err(LossError::DoubleCountedLoss {
            mechanism: LossMechanism::CoreSteinmetzTotal,
            ..
        })
    ));

    // Legal complement: Bertotti with classical eddy EXCLUDED posts ONLY hysteresis + excess!
    for split in b_200.split_bertotti_ownership(true, false, true).unwrap() {
        ledger.record(split).unwrap();
    }

    // Winding copper reconciliation across distinct active-slot vs end-winding regions.
    ledger
        .reconcile_winding_copper_loss("stator_slot", "stator_end_winding", 18.4, 6.2)
        .unwrap();

    // ADVERSARIAL DOUBLE COUNT #2: Lumped I^2 R on "stator_slot" MUST be refused!
    assert!(matches!(
        ledger.record(LossOwnershipReceipt {
            loss_id: "stator_slot.lumped_duplicate".to_string(),
            region_id: "stator_slot".to_string(),
            mechanism: LossMechanism::CopperOhmic,
            resolved_or_modelled: LossResolution::LumpedCircuitElement,
            upstream_debit_w: 18.4,
            thermal_credit_w: 18.4,
            exclusions: vec![],
        }),
        Err(LossError::DoubleCountedLoss {
            mechanism: LossMechanism::CopperOhmic,
            ..
        })
    ));

    // ADVERSARIAL THERMAL IMBALANCE #3: upstream debit != thermal credit MUST be refused!
    assert!(matches!(
        ledger.record(LossOwnershipReceipt {
            loss_id: "stray.unbalanced".to_string(),
            region_id: "housing".to_string(),
            mechanism: LossMechanism::StrayLoad,
            resolved_or_modelled: LossResolution::ModelledPostProcessing,
            upstream_debit_w: 2.0,
            thermal_credit_w: 1.5,
            exclusions: vec![],
        }),
        Err(LossError::ThermalBalanceMismatch { .. })
    ));

    let audit = ledger.audit().unwrap();
    assert_eq!(audit.channel_count, 5);
    assert!(audit.accounting_discrepancy_w <= 1.0e-12);
    assert!((audit.resolved_physics_w - (1.25 + 18.4)).abs() < 1.0e-12);
    assert!((audit.lumped_circuit_w - 6.2).abs() < 1.0e-12);
}

#[test]
fn g1_shape_derivative_adjoint_vs_independent_fd_gate() {
    let n = 8usize;
    let depth = 0.05;
    let j0 = 1.8e5;
    let mu_rel = 15.0;
    let fix = build_attracting_armature(n, mu_rel, j0, depth);
    let tight_cg = CheckedCgConfig {
        tolerance: 1.0e-13,
        max_iterations: 4_000,
        max_corrections: 3,
    };
    let field = fix
        .problem
        .solve(&fix.currents, &fix.boundary, tight_cg, &mut || false)
        .unwrap();

    // Smooth nontrivial interior mesh perturbation velocity V (vanishes on outer boundary).
    let base_verts = fix.problem.mesh().vertices().to_vec();
    let faces = fix.problem.mesh().faces().to_vec();
    let velocity: Vec<[f64; 2]> = base_verts
        .iter()
        .map(|&p| {
            let sx = (core::f64::consts::PI * p[0]).sin();
            let sy = (core::f64::consts::PI * p[1]).sin();
            let s2x = (2.0 * core::f64::consts::PI * p[0]).sin();
            [0.08 * sx * sy, 0.05 * s2x * sy]
        })
        .collect();

    let eval_at = |eps: f64, mode: HeldCurrentShapeMode| -> f64 {
        let shifted_verts: Vec<[f64; 2]> = base_verts
            .iter()
            .zip(&velocity)
            .map(|(p, v)| [p[0] + eps * v[0], p[1] + eps * v[1]])
            .collect();
        let mesh = TriComplex2::from_indexed_triangles(
            "o9im-fd-shifted",
            shifted_verts,
            faces.clone(),
            Metric2::planar(depth).unwrap(),
        )
        .unwrap();
        let mats = fix.problem.materials().to_vec();
        let prob = PlanarMagnetostatics::new(mesh, mats, limits(), &mut || false).unwrap();
        let currents = match mode {
            HeldCurrentShapeMode::HeldCurrentDensity => fix.currents.clone(),
            HeldCurrentShapeMode::HeldIntegratedCurrent => fix
                .currents
                .iter()
                .enumerate()
                .map(|(cell, &j_orig)| {
                    let v_orig = fix.problem.mesh().face_measure(cell).unwrap();
                    let v_new = prob.mesh().face_measure(cell).unwrap();
                    j_orig * (v_orig / v_new)
                })
                .collect(),
        };
        let f = prob
            .solve(&currents, &fix.boundary, tight_cg, &mut || false)
            .unwrap();
        f.virtual_work(&fix.u_translate_x, &mut || false).unwrap()
    };

    let eps = 1.0e-5;
    for mode in [
        HeldCurrentShapeMode::HeldIntegratedCurrent,
        HeldCurrentShapeMode::HeldCurrentDensity,
    ] {
        let adj = planar_virtual_work_shape_adjoint(
            &field,
            &fix.boundary,
            &fix.u_translate_x,
            &velocity,
            mode,
            limits(),
            tight_cg,
            &mut || false,
        )
        .unwrap();
        let fd = (eval_at(eps, mode) - eval_at(-eps, mode)) / (2.0 * eps);
        let rel = (adj.total_shape_derivative_j - fd).abs() / fd.abs().max(1.0e-12);
        println!(
            "O9IM_ADJOINT_D8 mode={mode:?} adj={:.10e} fd={:.10e} rel={rel:.3e}",
            adj.total_shape_derivative_j, fd
        );
        assert!(
            fd.abs() > 1.0e-6 && rel < 1.0e-7,
            "D8 gate failed for {mode:?}: adj={} fd={} rel={rel}",
            adj.total_shape_derivative_j,
            fd
        );
    }
}

fn team20_steel_curve() -> ReversibleMagneticMaterial {
    let knots = vec![
        (0.0, 0.0),
        (0.4, 0.4 / (800.0 * MU0)),
        (0.8, 0.8 / (800.0 * MU0)),
        (1.2, 1.2 / (650.0 * MU0)),
        (1.5, 1.5 / (250.0 * MU0)),
        (1.8, 1.8 / (45.0 * MU0)),
        (2.1, 2.1 / (12.0 * MU0)),
        (6.0, 2.1 / (12.0 * MU0) + (6.0 - 2.1) / MU0),
    ];
    let mut claims = ClaimSet::new();
    claims
        .insert_claim(PropertyClaim {
            key: PropertyKey::new(REVERSIBLE_FIELD_STRENGTH_PROPERTY, FIELD_STRENGTH_DIMS),
            value: PropertyValue::Curve {
                abscissa: "B".into(),
                abscissa_dims: FLUX_DENSITY_DIMS,
                knots,
                dims: FIELD_STRENGTH_DIMS,
            },
            validity: ValidityDomain::unconstrained().with_quantity(
                "B",
                QuantitySpec::dimensional(FLUX_DENSITY_DIMS),
                0.0,
                6.0,
            ),
            interpolation: InterpolationPolicy::LinearInside,
            uncertainty: UncertaintyModel::Unstated,
            observations: vec![],
            provenance: Provenance {
                source: "TEAM-20 nonlinear static-force steel curve envelope".into(),
                license: "test-only".into(),
                artifact: None,
            },
        })
        .unwrap();
    let card = MaterialCard::assemble(
        MaterialStateId {
            chemistry: "team20-low-carbon-steel".into(),
            phase: "solid".into(),
            process: "pinned-envelope".into(),
            revision: 0,
        },
        claims,
        vec![],
    )
    .unwrap();
    let query = QueryPoint::new()
        .with_quantity("B", QuantitySpec::dimensional(FLUX_DENSITY_DIMS), 0.0)
        .unwrap();
    ReversibleMagneticMaterial::resolve(
        &card,
        &query,
        "B",
        6.0,
        MaterialPropertySelection::SingleClaimOnly,
    )
    .unwrap()
}

/// Runs the 3-D TEAM 20 nonlinear static-force pinned envelope (fixed saturating steel pole +
/// air gap + movable saturating steel armature, cross-checking 3-D Maxwell surface wrench vs
/// 3-D eggshell distributed virtual-work wrench at low and saturated drives).
fn run_team20_static_force_envelope() -> (f64, f64, f64, f64) {
    let (nx, ny, nz) = (6usize, 6, 7);
    let h = 0.02_f64;
    let mut positions = Vec::with_capacity((nx + 1) * (ny + 1) * (nz + 1));
    for k in 0..=nz {
        for j in 0..=ny {
            for i in 0..=nx {
                positions.push([i as f64 * h, j as f64 * h, k as f64 * h]);
            }
        }
    }
    let vid = |i: usize, j: usize, k: usize| ((k * (ny + 1) + j) * (nx + 1) + i) as u32;
    let air = material(MU0);
    let steel = team20_steel_curve();
    let mut tets = Vec::new();
    let mut mats = Vec::new();
    let mut enclosed_cells = Vec::new();
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let (a, b, c, d) = (
                    vid(i, j, k),
                    vid(i + 1, j, k),
                    vid(i, j + 1, k),
                    vid(i + 1, j + 1, k),
                );
                let (e, f, g, hh) = (
                    vid(i, j, k + 1),
                    vid(i + 1, j, k + 1),
                    vid(i, j + 1, k + 1),
                    vid(i + 1, j + 1, k + 1),
                );
                let in_fixed_pole = (2..4).contains(&i) && (2..4).contains(&j) && k == 0;
                let in_armature = (2..4).contains(&i) && (2..4).contains(&j) && k == 3;
                let in_enclosed =
                    (1..5).contains(&i) && (1..5).contains(&j) && (2..5).contains(&k);
                let mat = if in_fixed_pole || in_armature {
                    SpatialNonlinearMaterial::Reversible(steel.clone())
                } else {
                    SpatialNonlinearMaterial::Linear(air.clone())
                };
                for tet in [
                    [a, b, d, hh],
                    [a, d, c, hh],
                    [a, c, g, hh],
                    [a, g, e, hh],
                    [a, e, f, hh],
                    [a, f, b, hh],
                ] {
                    let cid = tets.len();
                    tets.push(tet);
                    mats.push(mat.clone());
                    if in_enclosed {
                        enclosed_cells.push(cid);
                    }
                }
            }
        }
    }

    let sp_limits = fs_feec::weighted::WeightedAssemblyLimits {
        max_cells: 4_000,
        max_dofs: 4_000,
        max_triplets: 120_000,
    };
    let problem =
        SpatialNonlinearMagnetostatics::new(positions, tets, mats, sp_limits, &mut || false)
            .unwrap();

    // Eggshell P1 weights: 1 on armature vertices (i in 2..=4, j in 2..=4, k in 3..=4),
    // 0 on all exterior boundary vertices and on fixed pole (k <= 1), 0.5 on intermediate air collar!
    let mut weights = vec![0.0_f64; problem.positions_m().len()];
    for k in 0..=nz {
        for j in 0..=ny {
            for i in 0..=nx {
                let idx = vid(i, j, k) as usize;
                let on_armature =
                    (2..=4).contains(&i) && (2..=4).contains(&j) && (3..=4).contains(&k);
                let on_collar =
                    (1..=5).contains(&i) && (1..=5).contains(&j) && (2..=5).contains(&k);
                weights[idx] = if on_armature {
                    1.0
                } else if on_collar {
                    0.5
                } else {
                    0.0
                };
            }
        }
    }
    let force_limits = SpatialMaxwellForceLimits {
        max_cells: 4_000,
        max_faces: 12_000,
    };
    let eggshell = problem
        .prepare_eggshell(&weights, force_limits, &mut || false)
        .unwrap();

    let solve_at_mmf = |mmf_a: f64| {
        let lz = nz as f64 * h;
        let mut pot_faces = Vec::new();
        for face in problem.exterior_faces() {
            let verts = problem.mesh().faces[face];
            let z_mean = verts
                .iter()
                .map(|&v| problem.positions_m()[v as usize][2])
                .sum::<f64>()
                / 3.0;
            if z_mean < 1.0e-9 {
                pot_faces.push(MagneticPotentialFace {
                    face,
                    potential_a: [0.0; 3],
                });
            } else if (z_mean - lz).abs() < 1.0e-9 {
                pot_faces.push(MagneticPotentialFace {
                    face,
                    potential_a: [mmf_a; 3],
                });
            }
        }
        let init: Vec<f64> = problem
            .positions_m()
            .iter()
            .map(|p| mmf_a * (p[2] / lz))
            .collect();
        let bnd = SpatialMagneticBoundary {
            potential: pot_faces,
            flux: vec![],
        };
        let ctrl = SpatialNonlinearControls {
            field: SpatialMagneticControls {
                cg: CheckedCgConfig {
                    tolerance: 1.0e-11,
                    max_iterations: 2_500,
                    max_corrections: 2,
                },
                flux_tolerance_wb: 1.0e-9,
                energy_tolerance_j: 1.0e-7,
            },
            relative_residual_tolerance: 1.0e-9,
            maximum_newton_iterations: 35,
            maximum_backtracks: 35,
        };
        let field = problem.solve(&bnd, &init, ctrl, &mut || false).unwrap();
        let decl = ForceClaimDeclaration {
            held_variable: HeldElectricalVariable::ConstantCurrentCoenergy,
            deformation: DeformationConvention::RigidTargetNonDeformingLinearExterior,
            frame_name: "team20_global".to_string(),
            moment_origin_m: [0.06, 0.06, 0.07],
            material_scope: "reversible_steel_air_collar".to_string(),
            gauge_scope: "scalar_potential_z_ends".to_string(),
        };
        let rcpt = cross_check_spatial_nonlinear_force(
            &field,
            &enclosed_cells,
            &eggshell,
            [0.0, 0.0, 1.0],
            &Se3::identity(),
            decl,
            force_limits,
            0.35,
            1.0e-6,
            &mut || false,
        )
        .unwrap();
        assert!(!rcpt.authority.is_verified());
        (rcpt.virtual_work_j, rcpt.maxwell_generalized_work_j, rcpt.rel_discrepancy)
    };

    let (fz_low_egg, fz_low_mw, _rel_low) = solve_at_mmf(4_000.0);
    let (fz_high_egg, fz_high_mw, rel_high) = solve_at_mmf(40_000.0);
    // Attractive z-force pulls armature downward (-z) toward the fixed steel pole at k=0!
    assert!(
        fz_low_egg < -1.0e-3 && fz_low_mw < -1.0e-3 && fz_high_egg < fz_low_egg,
        "TEAM 20 armature must experience attractive -z force increasing with MMF: low=({fz_low_egg}, {fz_low_mw}) high=({fz_high_egg}, {fz_high_mw})"
    );
    // In a purely linear medium, 10x MMF produces 100x force; steel saturation MUST soften this ratio below 90x!
    let force_ratio = fz_high_egg / fz_low_egg;
    assert!(
        force_ratio > 10.0 && force_ratio < 95.0,
        "TEAM 20 saturating steel must soften force growth below quadratic 100x: ratio={force_ratio:.2}"
    );
    (fz_low_egg, fz_high_egg, force_ratio, rel_high)
}

#[test]
fn g2_team20_3d_static_force_pinned_envelope() {
    let (fz_low, fz_high, ratio, rel) = run_team20_static_force_envelope();
    println!(
        "TEAM20_STATIC_FORCE fz_low_n={fz_low:.4} fz_high_n={fz_high:.4} sat_ratio={ratio:.3} mw_egg_rel={rel:.4}"
    );
}

#[test]
fn e4_em_force_torque_loss_end_to_end_gate() {
    // 1. Dual-method Maxwell vs virtual-work consistency + bit-exact replay + guaranteed enclosure.
    let frame = PlanarFrame::new([0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]).unwrap();
    let decl = default_declaration(
        [0.0; 3],
        DeformationConvention::RigidTargetNonDeformingLinearExterior,
    );
    let mf_limits = MaxwellForceLimits {
        max_cells: 10_000,
        max_edges: 20_000,
    };
    let fix = build_attracting_armature(32, 10.0, 1.5e5, 0.05);
    let f1 = fix
        .problem
        .solve(&fix.currents, &fix.boundary, config(), &mut || false)
        .unwrap();
    let f2 = fix
        .problem
        .solve(&fix.currents, &fix.boundary, config(), &mut || false)
        .unwrap();
    let c1 = cross_check_planar_force(
        &f1,
        &fix.enclosed_cells,
        &fix.u_translate_x,
        VirtualMotion::Translation {
            direction_local: [1.0, 0.0],
        },
        &frame,
        decl.clone(),
        mf_limits,
        0.15,
        1.0e-9,
        &mut || false,
    )
    .unwrap();
    let c2 = cross_check_planar_force(
        &f2,
        &fix.enclosed_cells,
        &fix.u_translate_x,
        VirtualMotion::Translation {
            direction_local: [1.0, 0.0],
        },
        &frame,
        decl.clone(),
        mf_limits,
        0.15,
        1.0e-9,
        &mut || false,
    )
    .unwrap();
    let replay_exact = c1.virtual_work_j.to_bits() == c2.virtual_work_j.to_bits()
        && c1.maxwell_generalized_work_j.to_bits() == c2.maxwell_generalized_work_j.to_bits();
    assert!(replay_exact && c1.status == CrossCheckStatus::Consistent && !c1.authority.is_verified());

    let eq_cg = CheckedCgConfig {
        tolerance: 1.0e-12,
        max_iterations: 4_000,
        max_corrections: 2,
    };
    let enc = compute_planar_force_enclosure(
        &f1,
        &fix.boundary,
        &fix.u_translate_x,
        decl,
        eq_cg,
        &mut || false,
    )
    .unwrap();
    assert!(enc.authority.is_verified() && enc.max_rt0_divergence_defect_a < 1.0e-8);

    // 2. Elevated-temperature demagnetization check.
    let card = temperature_dependent_ndfeb_card();
    let law_300 = ResolvedRecoilMaterial::resolve(
        &card,
        &QueryPoint::new()
            .with_quantity("T", QuantitySpec::dimensional(TEMPERATURE_DIMS), 300.0)
            .unwrap(),
        MaterialPropertySelection::SingleClaimOnly,
    )
    .unwrap();
    let law_420 = law_300
        .at_query_point(
            &card,
            &QueryPoint::new()
                .with_quantity("T", QuantitySpec::dimensional(TEMPERATURE_DIMS), 420.0)
                .unwrap(),
        )
        .unwrap();
    let recoil_300 = PlanarRecoilMaterial::new(law_300, [1.0, 0.0]).unwrap();
    let (v8, faces8, mesh8) = planar_grid(8, 0.05);
    let air = material(MU0);
    let mut models = Vec::with_capacity(faces8.len());
    let mut j_pm = Vec::with_capacity(faces8.len());
    for f in &faces8 {
        let cx = (v8[f[0] as usize][0] + v8[f[1] as usize][0] + v8[f[2] as usize][0]) / 3.0;
        let cy = (v8[f[0] as usize][1] + v8[f[1] as usize][1] + v8[f[2] as usize][1]) / 3.0;
        models.push(if cx > 0.375 && cx < 0.625 && cy > 0.375 && cy < 0.625 {
            PlanarMagneticMaterial::Recoil(recoil_300.clone())
        } else {
            PlanarMagneticMaterial::Linear(air.clone())
        });
        j_pm.push(if cy > 0.75 && cy < 0.875 && cx > 0.25 && cx < 0.75 {
            -1.2e6
        } else if cy > 0.125 && cy < 0.25 && cx > 0.25 && cx < 0.75 {
            1.2e6
        } else {
            0.0
        });
    }
    let pm_prob =
        PlanarMagnetostatics::new_with_material_models(mesh8, models, limits(), &mut || false)
            .unwrap();
    let pm_field = pm_prob
        .solve(&j_pm, &outer_zero_boundary(8), config(), &mut || false)
        .unwrap();
    let hot_demag =
        audit_planar_demagnetization(&pm_field, Some(&law_420), Some(420.0), &mut || false)
            .unwrap();
    let demag_hot_breached = matches!(hot_demag.status, DemagnetizationStatus::KneeBreached { .. });
    assert!(demag_hot_breached);

    // 3. D8 shape-derivative adjoint vs central FD.
    let tight_cg = CheckedCgConfig {
        tolerance: 1.0e-13,
        max_iterations: 4_000,
        max_corrections: 3,
    };
    let fix8 = build_attracting_armature(8, 15.0, 1.8e5, 0.05);
    let field8 = fix8
        .problem
        .solve(&fix8.currents, &fix8.boundary, tight_cg, &mut || false)
        .unwrap();
    let vel8: Vec<[f64; 2]> = fix8
        .problem
        .mesh()
        .vertices()
        .iter()
        .map(|&p| {
            [
                0.08 * (core::f64::consts::PI * p[0]).sin() * (core::f64::consts::PI * p[1]).sin(),
                0.05 * (2.0 * core::f64::consts::PI * p[0]).sin()
                    * (core::f64::consts::PI * p[1]).sin(),
            ]
        })
        .collect();
    let adj = planar_virtual_work_shape_adjoint(
        &field8,
        &fix8.boundary,
        &fix8.u_translate_x,
        &vel8,
        HeldCurrentShapeMode::HeldIntegratedCurrent,
        limits(),
        tight_cg,
        &mut || false,
    )
    .unwrap();
    let eval_fd = |eps: f64| -> f64 {
        let sv: Vec<[f64; 2]> = fix8
            .problem
            .mesh()
            .vertices()
            .iter()
            .zip(&vel8)
            .map(|(p, v)| [p[0] + eps * v[0], p[1] + eps * v[1]])
            .collect();
        let m = TriComplex2::from_indexed_triangles(
            "o9im-gate-fd",
            sv,
            fix8.problem.mesh().faces().to_vec(),
            Metric2::planar(0.05).unwrap(),
        )
        .unwrap();
        let p = PlanarMagnetostatics::new(
            m,
            fix8.problem.materials().to_vec(),
            limits(),
            &mut || false,
        )
        .unwrap();
        let j_adj: Vec<f64> = fix8
            .currents
            .iter()
            .enumerate()
            .map(|(c, &j)| {
                j * (fix8.problem.mesh().face_measure(c).unwrap()
                    / p.mesh().face_measure(c).unwrap())
            })
            .collect();
        p.solve(&j_adj, &fix8.boundary, tight_cg, &mut || false)
            .unwrap()
            .virtual_work(&fix8.u_translate_x, &mut || false)
            .unwrap()
    };
    let fd = (eval_fd(1.0e-5) - eval_fd(-1.0e-5)) / 2.0e-5;
    let adjoint_fd_rel = (adj.total_shape_derivative_j - fd).abs() / fd.abs();
    assert!(adjoint_fd_rel < 1.0e-7);

    // 4. Loss ownership ledger + 3/3 hostile twin refusals.
    let env = CoreLossValidityEnvelope {
        material_id: "M19-29ga-NOES".to_string(),
        source_provenance: "Epstein-frame sinusoidal dataset".to_string(),
        frequency_range_hz: [20.0, 1_000.0],
        peak_flux_density_range_t: [0.0, 1.8],
        temperature_range_k: [290.0, 430.0],
        waveform: WaveformClass::Sinusoidal,
    };
    let stein = SteinmetzModelCard {
        k_w_m3: 18.5,
        alpha: 1.35,
        beta: 1.92,
        envelope: env.clone(),
    };
    let s_rcpt = stein
        .evaluate_cells(
            &[1.1, 1.3],
            &[2.0e-5, 2.0e-5],
            200.0,
            340.0,
            WaveformClass::Sinusoidal,
            "stator_core",
            "stator_core.steinmetz",
            &mut || false,
        )
        .unwrap();
    let mut ledger = LossOwnershipLedger::new(1.0e-9).unwrap();
    ledger
        .record(LossOwnershipReceipt {
            loss_id: "stator_core.eddy".to_string(),
            region_id: "stator_core".to_string(),
            mechanism: LossMechanism::CoreEddy,
            resolved_or_modelled: LossResolution::ResolvedFieldPhysics,
            upstream_debit_w: 1.2,
            thermal_credit_w: 1.2,
            exclusions: vec!["steinmetz_excluded".to_string()],
        })
        .unwrap();
    let h1_refused = matches!(
        ledger.record(s_rcpt.ownership),
        Err(LossError::DoubleCountedLoss { .. })
    );
    let h2_refused = matches!(
        stein.evaluate_cells(
            &[2.2],
            &[1.0e-5],
            200.0,
            340.0,
            WaveformClass::Sinusoidal,
            "stator_core",
            "over_b",
            &mut || false,
        ),
        Err(LossError::OutOfValidityEnvelope { .. })
    );
    let h3_refused = matches!(
        ledger.record(LossOwnershipReceipt {
            loss_id: "bad_bal".to_string(),
            region_id: "frame".to_string(),
            mechanism: LossMechanism::StrayLoad,
            resolved_or_modelled: LossResolution::ModelledPostProcessing,
            upstream_debit_w: 3.0,
            thermal_credit_w: 2.0,
            exclusions: vec![],
        }),
        Err(LossError::ThermalBalanceMismatch { .. })
    );
    assert!(h1_refused && h2_refused && h3_refused);
    let loss_audit = ledger.audit().unwrap();

    // 5. TEAM 20 3-D static force envelope.
    let (_fz_low, fz_high, _ratio, _rel) = run_team20_static_force_envelope();

    println!(
        "E4_EM_FORCE_TORQUE_LOSS_OK case=e4.em_force_torque_loss seed=0 vw_maxwell_rel={:.3e} enclosure_verified={} enclosure_width={:.3e} demag_hot_breached={} adjoint_fd_rel={:.3e} team20_force_n={:.4} loss_ledger_residual_w={:.3e} replay_exact={} hostile_refused=3/3",
        c1.rel_discrepancy,
        enc.authority.is_verified(),
        enc.half_width_j,
        demag_hot_breached,
        adjoint_fd_rel,
        fz_high,
        loss_audit.accounting_discrepancy_w,
        replay_exact
    );
}
