//! Tests for assembly-lowering geometry services (`frankensim-rc-1109-root-3gc12.11.3`):
//! 1. Closed-form bodies (sphere, hollow cylinder, gear blank) tetrahedral-mesh
//!    mass properties converging at 2nd order with conservative `MeshMomentBounds`.
//! 2. Rigid-transform (`Se3`) and uniform unit-rescaling invariance across
//!    mesh moments, surface patches, interface pairs, transformer ratios, and clearances.
//! 3. Interface area/centroid/normal + piston, annular piston, gear, and lever
//!    transformer ratios derived directly from geometry.
//! 4. Broad-phase contact candidates (`fs_contact`) + certified clearances
//!    (`fs_query`) + uniform thermal dilation shrinking clearances by `α ΔT`.

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_contact::broad_phase::SweepConfig;
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_ga::{Se3, So3, So3Tangent, Vec3};
use fs_mbd_material::VolumeMoments;
use fs_mbd_material::lowering_services::{
    InterfaceGeometry, PositionedConvexPart, SurfacePatch, TransformerKind, TransformerRatio,
    contact_candidates, part_clearance,
};

fn close_rel(actual: f64, expected: f64, rel_tol: f64) {
    let scale = expected.abs().max(1.0);
    assert!(
        (actual - expected).abs() <= rel_tol * scale,
        "actual={actual} expected={expected} diff={:e} rel_tol={rel_tol:e}",
        (actual - expected).abs()
    );
}

/// Build an exact tetrahedral mesh of an inscribed n-gon hollow cylinder (or
/// solid cylinder when `r_in == 0.0`) of radii `(r_in, r_out)` and length `len`.
fn build_cylinder_tet_mesh(
    n: usize,
    r_in: f64,
    r_out: f64,
    len: f64,
) -> (Vec<Vec3>, Vec<[usize; 4]>, f64) {
    let hz = 0.5 * len;
    let mut verts = Vec::new();
    let mut tets = Vec::new();
    let dtheta = 2.0 * core::f64::consts::PI / (n as f64);

    if r_in == 0.0 {
        // 0: bottom center, 1: top center
        verts.push(Vec3::new(0.0, 0.0, -hz));
        verts.push(Vec3::new(0.0, 0.0, hz));
        for k in 0..n {
            let a = (k as f64) * dtheta;
            verts.push(Vec3::new(r_out * a.cos(), r_out * a.sin(), -hz));
            verts.push(Vec3::new(r_out * a.cos(), r_out * a.sin(), hz));
        }
        for k in 0..n {
            let next = (k + 1) % n;
            let b0 = 2 + 2 * k;
            let t0 = b0 + 1;
            let b1 = 2 + 2 * next;
            let t1 = b1 + 1;
            tets.push([0, b0, b1, 1]);
            tets.push([b0, b1, 1, t0]);
            tets.push([b1, 1, t0, t1]);
        }
        // Inscribed n-gon radial sagitta bound: r_out * (1 - cos(pi / n)).
        let eps_h = r_out * (1.0 - (core::f64::consts::PI / (n as f64)).cos());
        (verts, tets, eps_h)
    } else {
        // Per sector: 4 vertices at angle k: (in_bot, in_top, out_bot, out_top)
        for k in 0..n {
            let a = (k as f64) * dtheta;
            let (ca, sa) = (a.cos(), a.sin());
            verts.push(Vec3::new(r_in * ca, r_in * sa, -hz));
            verts.push(Vec3::new(r_in * ca, r_in * sa, hz));
            verts.push(Vec3::new(r_out * ca, r_out * sa, -hz));
            verts.push(Vec3::new(r_out * ca, r_out * sa, hz));
        }
        for k in 0..n {
            let next = (k + 1) % n;
            let ib0 = 4 * k;
            let it0 = ib0 + 1;
            let ob0 = ib0 + 2;
            let ot0 = ib0 + 3;
            let ib1 = 4 * next;
            let it1 = ib1 + 1;
            let ob1 = ib1 + 2;
            let ot1 = ib1 + 3;
            // Decompose each sector hex into 2 triangular prisms -> 6 tetrahedra.
            // Prism 1: (ib0, ob0, ob1) <-> (it0, ot0, ot1)
            tets.push([ib0, ob0, ob1, it0]);
            tets.push([ob0, ob1, it0, ot0]);
            tets.push([ob1, it0, ot0, ot1]);
            // Prism 2: (ib0, ob1, ib1) <-> (it0, ot1, it1)
            tets.push([ib0, ob1, ib1, it0]);
            tets.push([ob1, ib1, it0, ot1]);
            tets.push([ib1, it0, ot1, it1]);
        }
        let eps_h = r_out * (1.0 - (core::f64::consts::PI / (n as f64)).cos());
        (verts, tets, eps_h)
    }
}

/// Build an inscribed icosphere-like (uv-lat/lon) tetrahedral mesh of a solid
/// sphere of radius `r` around the origin.
fn build_sphere_tet_mesh(n_lat: usize, n_lon: usize, r: f64) -> (Vec<Vec3>, Vec<[usize; 4]>, f64) {
    let mut verts = Vec::new();
    let mut tets = Vec::new();
    // 0: center, 1: south pole, 2: north pole
    verts.push(Vec3::new(0.0, 0.0, 0.0));
    verts.push(Vec3::new(0.0, 0.0, -r));
    verts.push(Vec3::new(0.0, 0.0, r));
    let rings = n_lat - 1;
    for i in 1..n_lat {
        let phi =
            -0.5 * core::f64::consts::PI + core::f64::consts::PI * (i as f64) / (n_lat as f64);
        let (sp, cp) = (phi.sin(), phi.cos());
        for j in 0..n_lon {
            let theta = 2.0 * core::f64::consts::PI * (j as f64) / (n_lon as f64);
            verts.push(Vec3::new(
                r * cp * theta.cos(),
                r * cp * theta.sin(),
                r * sp,
            ));
        }
    }
    let ring_idx = |ring: usize, lon: usize| 3 + ring * n_lon + (lon % n_lon);
    // South & north polar caps
    for j in 0..n_lon {
        tets.push([0, 1, ring_idx(0, j), ring_idx(0, j + 1)]);
        tets.push([0, 2, ring_idx(rings - 1, j + 1), ring_idx(rings - 1, j)]);
    }
    // Mid-latitude bands
    for i in 0..(rings - 1) {
        for j in 0..n_lon {
            let a = ring_idx(i, j);
            let b = ring_idx(i, j + 1);
            let c = ring_idx(i + 1, j);
            let d = ring_idx(i + 1, j + 1);
            tets.push([0, a, b, d]);
            tets.push([0, a, d, c]);
        }
    }
    // Maximum chordal sagitta on inscribed spherical triangle: R (1 - cos(max_angle)).
    let max_dphi = core::f64::consts::PI / (n_lat as f64);
    let max_dtheta = 2.0 * core::f64::consts::PI / (n_lon as f64);
    let half_diag = 0.5 * (max_dphi * max_dphi + max_dtheta * max_dtheta).sqrt();
    let eps_h = r * (1.0 - half_diag.cos());
    (verts, tets, eps_h)
}

#[test]
fn closed_form_sphere_hollow_cylinder_and_gear_blank_converge_at_second_order_with_bounds() {
    // 1. Solid sphere mesh convergence + error bound enclosure
    let r = 0.45;
    let exact_sphere = VolumeMoments::sphere(r).unwrap();
    let (v1, t1, e1) = build_sphere_tet_mesh(12, 24, r);
    let (v2, t2, e2) = build_sphere_tet_mesh(24, 48, r);
    let (m1, b1) = VolumeMoments::tetrahedral_mesh_with_error_bound(&v1, &t1, e1).unwrap();
    let (m2, b2) = VolumeMoments::tetrahedral_mesh_with_error_bound(&v2, &t2, e2).unwrap();
    let err_v1 = (exact_sphere.volume_m3() - m1.volume_m3()).abs();
    let err_v2 = (exact_sphere.volume_m3() - m2.volume_m3()).abs();
    let err_i1 = (exact_sphere.inertia_m5().m[0] - m1.inertia_m5().m[0]).abs();
    let err_i2 = (exact_sphere.inertia_m5().m[0] - m2.inertia_m5().m[0]).abs();
    assert!(
        err_v1 <= b1.volume_error_bound_m3 && err_v2 <= b2.volume_error_bound_m3,
        "sphere volume error must lie inside conservative bound"
    );
    assert!(
        err_i1 <= b1.inertia_error_bound_m5 && err_i2 <= b2.inertia_error_bound_m5,
        "sphere inertia error must lie inside conservative bound"
    );
    let sphere_order_v = (err_v1 / err_v2).log2();
    let sphere_order_i = (err_i1 / err_i2).log2();
    assert!(
        (sphere_order_v - 2.0).abs() < 0.12,
        "sphere vol order={sphere_order_v}"
    );
    assert!(
        (sphere_order_i - 2.0).abs() < 0.12,
        "sphere I order={sphere_order_i}"
    );

    // 2. Hollow cylinder (gear blank with central bore!) mesh convergence + error bound
    let (r_in, r_out, len) = (0.18, 0.52, 0.14);
    let exact_blank = VolumeMoments::hollow_cylinder(r_in, r_out, len).unwrap();
    let (cv1, ct1, ce1) = build_cylinder_tet_mesh(32, r_in, r_out, len);
    let (cv2, ct2, ce2) = build_cylinder_tet_mesh(64, r_in, r_out, len);
    let (cm1, cb1) = VolumeMoments::tetrahedral_mesh_with_error_bound(&cv1, &ct1, ce1).unwrap();
    let (cm2, cb2) = VolumeMoments::tetrahedral_mesh_with_error_bound(&cv2, &ct2, ce2).unwrap();
    let c_err_v1 = (exact_blank.volume_m3() - cm1.volume_m3()).abs();
    let c_err_v2 = (exact_blank.volume_m3() - cm2.volume_m3()).abs();
    let c_err_iz1 = (exact_blank.inertia_m5().m[8] - cm1.inertia_m5().m[8]).abs();
    let c_err_iz2 = (exact_blank.inertia_m5().m[8] - cm2.inertia_m5().m[8]).abs();
    assert!(c_err_v1 <= cb1.volume_error_bound_m3 && c_err_v2 <= cb2.volume_error_bound_m3);
    assert!(c_err_iz1 <= cb1.inertia_error_bound_m5 && c_err_iz2 <= cb2.inertia_error_bound_m5);
    assert!(((c_err_v1 / c_err_v2).log2() - 2.0).abs() < 0.05);
    assert!(((c_err_iz1 / c_err_iz2).log2() - 2.0).abs() < 0.05);
}

#[test]
fn rigid_transform_and_unit_rescaling_invariance_across_all_lowering_services() {
    let rot = So3::exp(So3Tangent::new(Vec3::new(0.42, -0.71, 0.35))).unwrap();
    let trans = Vec3::new(1.75, -0.85, 2.40);
    let pose = Se3::from_parts(rot, trans).unwrap();
    let r_mat = pose.rotation().matrix();
    let scale = 1000.0; // metres -> millimetres rescaling check!

    // 1. SurfacePatch + InterfaceGeometry
    let verts_a = [
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(0.4, 0.0, 0.0),
        Vec3::new(0.4, 0.3, 0.0),
        Vec3::new(0.0, 0.3, 0.0),
    ];
    let tris = [[0, 1, 2], [0, 2, 3]];
    let patch_a = SurfacePatch::from_triangles("piston_crown", &verts_a, &tris).unwrap();
    close_rel(patch_a.area_m2(), 0.12, 1e-14);
    assert!(patch_a.planarity_defect_rad() < 1e-14);
    close_rel(patch_a.unit_normal().z, 1.0, 1e-14);

    // Mating opposing patch B at z = +0.05 m (normal = -z)
    let verts_b = [
        Vec3::new(0.0, 0.0, 0.05),
        Vec3::new(0.0, 0.3, 0.05),
        Vec3::new(0.4, 0.3, 0.05),
        Vec3::new(0.4, 0.0, 0.05),
    ];
    let patch_b = SurfacePatch::from_triangles("cylinder_head", &verts_b, &tris).unwrap();
    let iface = InterfaceGeometry::from_surface_pair(&patch_a, &patch_b).unwrap();
    close_rel(iface.effective_area_m2, 0.12, 1e-14);
    close_rel(iface.normal_alignment_cos, -1.0, 1e-14);
    close_rel(iface.normal_gap_m, 0.05, 1e-14);

    // Rigid SE(3) transform leaves area, alignment, and normal gap strictly invariant!
    let iface_rot = InterfaceGeometry::from_surface_pair(
        &patch_a.transformed(pose),
        &patch_b.transformed(pose),
    )
    .unwrap();
    close_rel(iface_rot.effective_area_m2, iface.effective_area_m2, 1e-13);
    close_rel(
        iface_rot.normal_alignment_cos,
        iface.normal_alignment_cos,
        1e-13,
    );
    close_rel(iface_rot.normal_gap_m, iface.normal_gap_m, 1e-13);

    // Unit rescaling: area * s^2, gap * s, unit normal unchanged
    let scaled_a: Vec<Vec3> = verts_a.iter().map(|v| v.scale(scale)).collect();
    let scaled_b: Vec<Vec3> = verts_b.iter().map(|v| v.scale(scale)).collect();
    let p_a_s = SurfacePatch::from_triangles("piston_crown", &scaled_a, &tris).unwrap();
    let p_b_s = SurfacePatch::from_triangles("cylinder_head", &scaled_b, &tris).unwrap();
    let iface_s = InterfaceGeometry::from_surface_pair(&p_a_s, &p_b_s).unwrap();
    close_rel(
        iface_s.effective_area_m2,
        iface.effective_area_m2 * scale * scale,
        1e-12,
    );
    close_rel(iface_s.normal_gap_m, iface.normal_gap_m * scale, 1e-12);
    close_rel(iface_s.unit_normal.dot(iface.unit_normal), 1.0, 1e-14);

    // 2. Transformer ratios: piston, annular piston, gears, and 3D lever arm
    let p_bore = TransformerRatio::piston_from_bore_radius(0.05).unwrap();
    assert_eq!(p_bore.kind, TransformerKind::PistonAreaM2);
    close_rel(p_bore.ratio, core::f64::consts::PI * 0.0025, 1e-14);

    let p_ann = TransformerRatio::annular_piston(0.02, 0.05).unwrap();
    assert_eq!(p_ann.kind, TransformerKind::AnnularPistonAreaM2);
    close_rel(
        p_ann.ratio,
        core::f64::consts::PI * (0.0025 - 0.0004),
        1e-14,
    );

    let p_surf = TransformerRatio::piston_from_surface(&patch_a);
    close_rel(p_surf.ratio, 0.12, 1e-14);

    let g_teeth = TransformerRatio::gear_from_tooth_counts(18, 54).unwrap();
    close_rel(g_teeth.ratio, 3.0, 1e-15);

    let g_pitch = TransformerRatio::gear_from_pitch_radii(0.04, 0.12).unwrap();
    let g_pitch_scaled =
        TransformerRatio::gear_from_pitch_radii(0.04 * scale, 0.12 * scale).unwrap();
    close_rel(g_pitch.ratio, 3.0, 1e-15);
    close_rel(g_pitch_scaled.ratio, g_pitch.ratio, 1e-15);

    let pivot = Vec3::new(0.1, -0.2, 0.3);
    let attach = Vec3::new(0.6, -0.2, 0.3); // r = (0.5, 0, 0)
    let axis = Vec3::new(0.0, 0.0, 1.0);
    let force = Vec3::new(0.0, 1.0, 0.0);
    let lever = TransformerRatio::lever_arm(pivot, axis, attach, force).unwrap();
    close_rel(lever.ratio, 0.5, 1e-14);
    let lever_rot = TransformerRatio::lever_arm(
        r_mat.apply(pivot) + trans,
        r_mat.apply(axis),
        r_mat.apply(attach) + trans,
        r_mat.apply(force),
    )
    .unwrap();
    close_rel(lever_rot.ratio, lever.ratio, 1e-13);
    let lever_scaled =
        TransformerRatio::lever_arm(pivot.scale(scale), axis, attach.scale(scale), force).unwrap();
    close_rel(lever_scaled.ratio, lever.ratio * scale, 1e-13);
}

#[test]
fn clearance_and_contact_candidates_track_exact_thermal_dilation_alpha_dt() {
    // Two unit cubes centered at x = 0 and x = 1.10 -> reference face-to-face gap = 0.10 m!
    let cube_verts = [
        Vec3::new(-0.5, -0.5, -0.5),
        Vec3::new(0.5, -0.5, -0.5),
        Vec3::new(-0.5, 0.5, -0.5),
        Vec3::new(0.5, 0.5, -0.5),
        Vec3::new(-0.5, -0.5, 0.5),
        Vec3::new(0.5, -0.5, 0.5),
        Vec3::new(-0.5, 0.5, 0.5),
        Vec3::new(0.5, 0.5, 0.5),
    ];
    let pose_a = Se3::from_parts(So3::identity(), Vec3::new(0.0, 0.0, 0.0)).unwrap();
    let pose_b = Se3::from_parts(So3::identity(), Vec3::new(1.10, 0.0, 0.0)).unwrap();
    let pose_far = Se3::from_parts(So3::identity(), Vec3::new(5.0, 0.0, 0.0)).unwrap();
    let origin = Vec3::new(0.0, 0.0, 0.0);

    let a_cold = PositionedConvexPart::new(1, "block_a", &cube_verts, pose_a, origin, 0.0).unwrap();
    let b_cold = PositionedConvexPart::new(2, "block_b", &cube_verts, pose_b, origin, 0.0).unwrap();
    let c_far =
        PositionedConvexPart::new(3, "block_c", &cube_verts, pose_far, origin, 0.0).unwrap();

    // Broad-phase candidate sweep with 0.06 m padding finds (1, 2) and prunes 3!
    let sweep = contact_candidates(
        &[a_cold.clone(), b_cold.clone(), c_far],
        0.06,
        SweepConfig {
            max_candidates: 16,
            max_comparisons: 64,
        },
        || false,
    )
    .unwrap();
    assert_eq!(sweep.pairs.len(), 1);
    assert_eq!((sweep.pairs[0].id_a, sweep.pairs[0].id_b), (1, 2));

    // Certified narrow-phase clearance at reference temperature = 0.10 m
    let gate = CancelGate::new_clock_free();
    let pool = ArenaPool::new(ArenaConfig::default());
    let key = StreamKey {
        seed: 7,
        kernel_id: 11,
        tile: 0,
        iteration: 0,
    };
    pool.scope(|arena| {
        let cx = Cx::new(&gate, arena, key, Budget::INFINITE, ExecMode::Deterministic);
        let cold_gap = part_clearance(&a_cold, &b_cold, 256, &cx).unwrap();
        assert!(cold_gap.separation_proven);
        assert!(cold_gap.gap_lo_m <= 0.10 + 1e-9 && cold_gap.gap_hi_m >= 0.10 - 1e-9);
        assert!((cold_gap.gap_hi_m - 0.10).abs() < 1e-4);

        // Rigid SE(3) rotation + translation preserves certified clearance identically!
        let rot = So3::exp(So3Tangent::new(Vec3::new(0.3, -0.5, 0.6))).unwrap();
        let shift = Se3::from_parts(rot, Vec3::new(-3.2, 4.1, 1.9)).unwrap();
        let a_rot = PositionedConvexPart::new(
            1,
            "block_a",
            &cube_verts,
            shift.compose(pose_a).unwrap(),
            origin,
            0.0,
        )
        .unwrap();
        let b_rot = PositionedConvexPart::new(
            2,
            "block_b",
            &cube_verts,
            shift.compose(pose_b).unwrap(),
            origin,
            0.0,
        )
        .unwrap();
        let rot_gap = part_clearance(&a_rot, &b_rot, 256, &cx).unwrap();
        assert!(rot_gap.separation_proven);
        assert!((rot_gap.gap_hi_m - 0.10).abs() < 1e-4);

        // Apply uniform thermal dilation: alpha = 1.2e-5 /K, dT = 1000 K => strain = 0.012 on both cubes!
        // Each half-length 0.5 m grows by 0.5 * alpha * dT = 0.006 m -> gap closes by 0.012 m -> 0.088 m!
        let alpha = 1.2e-5;
        let dt = 1000.0;
        let strain = alpha * dt;
        let expected_hot_gap = 0.10 - (0.5 * strain + 0.5 * strain);
        let a_hot =
            PositionedConvexPart::new(1, "block_a", &cube_verts, pose_a, origin, strain).unwrap();
        let b_hot =
            PositionedConvexPart::new(2, "block_b", &cube_verts, pose_b, origin, strain).unwrap();
        let hot_gap = part_clearance(&a_hot, &b_hot, 256, &cx).unwrap();
        assert!(hot_gap.separation_proven);
        assert!(
            (hot_gap.gap_hi_m - expected_hot_gap).abs() < 1e-4,
            "hot gap {} vs expected {} (alpha*dT = {})",
            hot_gap.gap_hi_m,
            expected_hot_gap,
            strain
        );

        // SurfacePatch dilation scales area by (1 + alpha*dT)^2
        let face_verts = [
            Vec3::new(0.5, -0.5, -0.5),
            Vec3::new(0.5, 0.5, -0.5),
            Vec3::new(0.5, 0.5, 0.5),
            Vec3::new(0.5, -0.5, 0.5),
        ];
        let face =
            SurfacePatch::from_triangles("face_x", &face_verts, &[[0, 1, 2], [0, 2, 3]]).unwrap();
        let face_hot = face.dilated(origin, strain).unwrap();
        close_rel(
            face_hot.area_m2(),
            face.area_m2() * (1.0 + strain).powi(2),
            1e-14,
        );
        close_rel(face_hot.centroid_m().x, 0.5 * (1.0 + strain), 1e-14);
    });
}

#[test]
fn non_manifold_tet_mesh_and_overflowing_surface_patch_are_refused() {
    // 3 tetrahedra sharing the same face (0, 1, 2) -> non-manifold!
    let verts = [
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
        Vec3::new(0.0, 0.0, -1.0),
        Vec3::new(0.2, 0.2, 2.0),
    ];
    let tets = [[0, 1, 2, 3], [0, 2, 1, 4], [0, 1, 2, 5]];
    assert!(
        VolumeMoments::tetrahedral_mesh_with_error_bound(&verts, &tets, 1e-3).is_err(),
        "face shared by 3 tetrahedra must be refused as non-manifold"
    );

    // Huge triangle coordinates that overflow cross product / area must be refused cleanly.
    let huge = [
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(1e200, 0.0, 0.0),
        Vec3::new(0.0, 1e200, 0.0),
    ];
    assert!(
        SurfacePatch::from_triangles("overflow", &huge, &[[0, 1, 2]]).is_err(),
        "overflowing surface patch area must be refused"
    );
}
