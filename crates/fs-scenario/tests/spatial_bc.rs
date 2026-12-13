//! Focused G0/G3/metamorphic tests for geometry-bound spatial boundary-condition
//! fields (`fs_scenario::spatial_bc`, bead `frankensim-sj31i.40`).

#![forbid(unsafe_code)]

use std::ops::ControlFlow;

use fs_ga::{Quat, Vec3};
use fs_qty::{Dims, QtyAny};
use fs_scenario::frame::{Frame, FrameMotion, FrameTree, RATE_DIMS, WORLD};
use fs_scenario::payload::{OrientationParity, PayloadId};
use fs_scenario::spatial_bc::{
    BoundaryPatchSample, BoundarySupport, ChartSeamPair, ComponentFrame, ComponentProfile,
    NormalConvention, SpatialBoundaryField, SpatialValueRank, TimeModulation, WorldSpatialValue,
    admit_spatial_bc, certify_profile_integral, conservative_transfer_to_support,
    normalize_profile_to_total, verify_chart_seam_consistency,
};
use fs_scenario::{BcKind, FrameId, Physics};

const VELOCITY: Dims = Dims([1, 0, -1, 0, 0, 0]);
const PRESSURE: Dims = Dims([-1, 1, -2, 0, 0, 0]);
const HEAT_FLUX: Dims = Dims([0, 1, -3, 0, 0, 0]);
const DISPLACEMENT: Dims = Dims([1, 0, 0, 0, 0, 0]);
const TEMPERATURE: Dims = Dims([0, 0, 0, 1, 0, 0]);

fn pid(s: &str) -> PayloadId {
    PayloadId::new(s).expect("valid payload id")
}

fn flat_xy_support(region: &str, chart: &str, frame: FrameId, nx: usize, ny: usize, width: f64, height: f64) -> BoundarySupport {
    let mut samples = Vec::with_capacity(nx * ny);
    let dx = width / (nx as f64);
    let dy = height / (ny as f64);
    let w = dx * dy;
    for ix in 0..nx {
        let u = -1.0 + 2.0 * ((ix as f64 + 0.5) / (nx as f64));
        let x = 0.5 * width * u;
        for iy in 0..ny {
            let v = -1.0 + 2.0 * ((iy as f64 + 0.5) / (ny as f64));
            let y = 0.5 * height * v;
            samples.push(BoundaryPatchSample {
                position_m: [x, y, 0.0],
                outward_normal: [0.0, 0.0, 1.0],
                tangent_1: [1.0, 0.0, 0.0],
                tangent_2: [0.0, 1.0, 0.0],
                weight_measure_m2: w,
                chart_u: u,
                chart_v: v,
            });
        }
    }
    BoundarySupport::new(pid(region), pid(chart), frame, samples).expect("valid support")
}

#[test]
fn g0_admission_rejects_wrong_rank_dims_parity_total_vs_density_and_missing_geometry() {
    let support = flat_xy_support("inlet", "chart/main", WORLD, 4, 4, 1.0, 1.0);

    // 1. Missing geometry -> refused with structured diagnostic naming geometry requirement.
    let vel_field = SpatialBoundaryField::new(
        SpatialValueRank::Vector,
        VELOCITY,
        ComponentFrame::WorldCartesian,
        NormalConvention::OutwardUnit,
        OrientationParity::Even,
        vec![
            ComponentProfile::Constant(0.0),
            ComponentProfile::Constant(0.0),
            ComponentProfile::Chebyshev1D(vec![1.0, 0.0, -0.5]),
        ],
        TimeModulation::Static,
    )
    .expect("valid field");
    let err_nogeom =
        admit_spatial_bc(Physics::IncompressibleFlow, BcKind::Dirichlet, vel_field.clone(), None)
            .expect_err("missing geometry must be refused");
    assert_eq!(err_nogeom.code, "spatial-bc-geometry-required");
    assert_eq!(err_nogeom.expected_rank, Some(SpatialValueRank::Vector));
    assert_eq!(err_nogeom.expected_dims, Some(VELOCITY.0));

    // 2. Scalar laundering into vector velocity Dirichlet -> refused!
    let scalar_vel = SpatialBoundaryField::new(
        SpatialValueRank::Scalar,
        VELOCITY,
        ComponentFrame::WorldCartesian,
        NormalConvention::OutwardUnit,
        OrientationParity::Even,
        vec![ComponentProfile::Constant(2.0)],
        TimeModulation::Static,
    )
    .expect("valid scalar field");
    let err_rank = admit_spatial_bc(
        Physics::IncompressibleFlow,
        BcKind::Dirichlet,
        scalar_vel,
        Some(support.clone()),
    )
    .expect_err("scalar laundering into vector velocity must be refused");
    assert_eq!(err_rank.code, "spatial-bc-rank-mismatch");
    assert_eq!(err_rank.expected_rank, Some(SpatialValueRank::Vector));

    // 3. Wrong dimensions (temperature into elasticity Dirichlet displacement) -> refused!
    let wrong_dims = SpatialBoundaryField::new(
        SpatialValueRank::Vector,
        TEMPERATURE,
        ComponentFrame::WorldCartesian,
        NormalConvention::OutwardUnit,
        OrientationParity::Even,
        vec![
            ComponentProfile::Constant(300.0),
            ComponentProfile::Constant(0.0),
            ComponentProfile::Constant(0.0),
        ],
        TimeModulation::Static,
    )
    .expect("field");
    let err_dims = admit_spatial_bc(
        Physics::Elasticity,
        BcKind::Dirichlet,
        wrong_dims,
        Some(support.clone()),
    )
    .expect_err("temperature into displacement must be refused");
    assert_eq!(err_dims.code, "spatial-bc-dims-mismatch");
    assert_eq!(err_dims.expected_dims, Some(DISPLACEMENT.0));

    // 4. Total MassFlowInlet kept distinct from pointwise spatial density -> refused!
    let err_total = admit_spatial_bc(
        Physics::IncompressibleFlow,
        BcKind::MassFlowInlet,
        vel_field.clone(),
        Some(support.clone()),
    )
    .expect_err("MassFlowInlet must remain distinct from pointwise density");
    assert_eq!(err_total.code, "spatial-bc-unsupported-pair");

    // 5. Odd parity on ordinary thermal heat-flux vector -> refused!
    let odd_flux = SpatialBoundaryField::new(
        SpatialValueRank::Vector,
        HEAT_FLUX,
        ComponentFrame::WorldCartesian,
        NormalConvention::OutwardUnit,
        OrientationParity::Odd,
        vec![
            ComponentProfile::Constant(0.0),
            ComponentProfile::Constant(0.0),
            ComponentProfile::Constant(100.0),
        ],
        TimeModulation::Static,
    )
    .expect("odd field");
    let err_parity = admit_spatial_bc(
        Physics::Thermal,
        BcKind::Neumann,
        odd_flux,
        Some(support.clone()),
    )
    .expect_err("odd parity on heat flux must be refused");
    assert_eq!(err_parity.code, "spatial-bc-parity-mismatch");

    // 6. Malformed support (non-orthonormal triad) -> refused!
    let bad_support = BoundarySupport::new(
        pid("bad"),
        pid("c"),
        WORLD,
        vec![BoundaryPatchSample {
            position_m: [0.0; 3],
            outward_normal: [0.0, 0.0, 2.0], // non-unit
            tangent_1: [1.0, 0.0, 0.0],
            tangent_2: [0.0, 1.0, 0.0],
            weight_measure_m2: 1.0,
            chart_u: 0.0,
            chart_v: 0.0,
        }],
    );
    assert_eq!(
        bad_support.expect_err("non-unit normal must fail").code,
        "spatial-support-nonorthonormal-triad"
    );

    // 7. Valid admission + canonical wire round-trip (exact bit equality).
    let token = admit_spatial_bc(
        Physics::IncompressibleFlow,
        BcKind::Dirichlet,
        vel_field.clone(),
        Some(support),
    )
    .expect("valid admission");
    let wire = token.field().to_canonical_bytes();
    let decoded = SpatialBoundaryField::from_canonical_bytes(&wire).expect("decode canonical");
    assert_eq!(*token.field(), decoded);
    assert_eq!(token.field().content_hash(), decoded.content_hash());
}

#[test]
fn g0_rotated_frame_metamorphic_equivalence_normal_reversal_and_tensor_traction() {
    let mut frames = FrameTree::new();
    // Frame 1: rotated +90 deg about Z and translated by (5, -2, 3) m (translation must not alter free vectors/tensors).
    let fid = FrameId(1);
    frames.add(Frame {
        id: fid,
        name: "rotated_patch".to_owned(),
        parent: WORLD,
        motion: FrameMotion::Fixed {
            orientation: Quat::from_axis_angle(
                Vec3::new(0.0, 0.0, 1.0),
                core::f64::consts::FRAC_PI_2,
            ),
            translation: Vec3::new(5.0, -2.0, 3.0),
        },
    });

    let support_world = flat_xy_support("face", "c0", WORLD, 3, 3, 2.0, 2.0);
    // In frame 1 (rotated +90 deg about Z), local vector (1, 0, 0) equals WORLD (0, 1, 0).
    let local_vec = SpatialBoundaryField::new(
        SpatialValueRank::Vector,
        HEAT_FLUX,
        ComponentFrame::NamedFrame(fid),
        NormalConvention::OutwardUnit,
        OrientationParity::Even,
        vec![
            ComponentProfile::Constant(10.0),
            ComponentProfile::Constant(2.0),
            ComponentProfile::Constant(5.0),
        ],
        TimeModulation::LinearTable {
            times_s: vec![0.0, 2.0],
            scales: vec![1.0, 3.0],
        },
    )
    .expect("local vec");
    let world_vec = SpatialBoundaryField::new(
        SpatialValueRank::Vector,
        HEAT_FLUX,
        ComponentFrame::WorldCartesian,
        NormalConvention::OutwardUnit,
        OrientationParity::Even,
        vec![
            ComponentProfile::Constant(-2.0),
            ComponentProfile::Constant(10.0),
            ComponentProfile::Constant(5.0),
        ],
        TimeModulation::LinearTable {
            times_s: vec![0.0, 2.0],
            scales: vec![1.0, 3.0],
        },
    )
    .expect("world vec");

    let tok_local = admit_spatial_bc(
        Physics::Thermal,
        BcKind::Neumann,
        local_vec,
        Some(support_world.clone()),
    )
    .unwrap();
    let tok_world = admit_spatial_bc(
        Physics::Thermal,
        BcKind::Neumann,
        world_vec,
        Some(support_world.clone()),
    )
    .unwrap();

    let mut noop = || ControlFlow::Continue(());
    let ev_l = tok_local.evaluate_world_at(&frames, 1.0, &mut noop).unwrap();
    let ev_w = tok_world.evaluate_world_at(&frames, 1.0, &mut noop).unwrap();
    for (a, b) in ev_l.iter().zip(ev_w.iter()) {
        let (WorldSpatialValue::Vector(va), WorldSpatialValue::Vector(vb)) = (a.value, b.value)
        else {
            panic!("expected vectors");
        };
        for k in 0..3 {
            assert!(
                (va[k] - vb[k]).abs() < 1.0e-12,
                "rotated-frame metamorphic mismatch: {va:?} vs {vb:?}"
            );
        }
        // At t = 1.0, modulation scale = 2.0 -> z heat flux = 10.0 W/m^2.
        assert!((a.normal_flux_density().unwrap() - 10.0).abs() < 1.0e-12);
    }

    // Inward vs outward normal reversal flips Cauchy-stress traction sign identically!
    let stress_out = SpatialBoundaryField::new(
        SpatialValueRank::Tensor,
        PRESSURE,
        ComponentFrame::WorldCartesian,
        NormalConvention::OutwardUnit,
        OrientationParity::Even,
        vec![
            ComponentProfile::Constant(100.0),
            ComponentProfile::Constant(0.0),
            ComponentProfile::Constant(25.0),
            ComponentProfile::Constant(0.0),
            ComponentProfile::Constant(200.0),
            ComponentProfile::Constant(-15.0),
            ComponentProfile::Constant(25.0),
            ComponentProfile::Constant(-15.0),
            ComponentProfile::Constant(-500.0),
        ],
        TimeModulation::Static,
    )
    .unwrap();
    let stress_in = SpatialBoundaryField::new(
        SpatialValueRank::Tensor,
        PRESSURE,
        ComponentFrame::WorldCartesian,
        NormalConvention::InwardUnit,
        OrientationParity::Even,
        stress_out.components().to_vec(),
        TimeModulation::Static,
    )
    .unwrap();
    let tok_out = admit_spatial_bc(
        Physics::Elasticity,
        BcKind::Traction,
        stress_out,
        Some(support_world.clone()),
    )
    .unwrap();
    let tok_in = admit_spatial_bc(
        Physics::Elasticity,
        BcKind::Traction,
        stress_in,
        Some(support_world),
    )
    .unwrap();
    let s_out = tok_out.evaluate_world_at(&frames, 0.0, &mut noop).unwrap();
    let s_in = tok_in.evaluate_world_at(&frames, 0.0, &mut noop).unwrap();
    let t_out = s_out[0].contract_traction().unwrap();
    let t_in = s_in[0].contract_traction().unwrap();
    assert!((t_out[0] - 25.0).abs() < 1.0e-12);
    assert!((t_out[1] + 15.0).abs() < 1.0e-12);
    assert!((t_out[2] + 500.0).abs() < 1.0e-12);
    for k in 0..3 {
        assert!((t_out[k] + t_in[k]).abs() < 1.0e-12, "inward reversal must negate traction");
    }
}

#[test]
fn g0_profile_integral_normalization_chart_seams_moving_boundary_and_conservative_remesh() {
    let mut frames = FrameTree::new();
    // Moving rotating boundary frame (angular velocity 1 rad/s about Z).
    let moving_fid = FrameId(1);
    frames.add(Frame {
        id: moving_fid,
        name: "rotating_inlet".to_owned(),
        parent: WORLD,
        motion: FrameMotion::Rotating {
            axis: [0.0, 0.0, 1.0],
            center: Vec3::new(0.0, 0.0, 0.0),
            rate: QtyAny::new(1.0, RATE_DIMS),
        },
    });

    // 1. Parabolic 2D laminar velocity profile on a moving duct face: normalize to exact total mass flow!
    let coarse = flat_xy_support("duct_inlet", "chart/coarse", moving_fid, 6, 6, 0.4, 0.4);
    let parabolic = SpatialBoundaryField::new(
        SpatialValueRank::Vector,
        VELOCITY,
        ComponentFrame::SurfaceNormalTangent,
        NormalConvention::OutwardUnit,
        OrientationParity::Even,
        vec![
            // Normal component: (1 - u^2)(1 - v^2) = (0.5*(T0 - T2))(0.5*(T0 - T2)) in Chebyshev basis!
            ComponentProfile::Chebyshev2D {
                nu: 3,
                nv: 3,
                coeffs: vec![
                    0.25, 0.0, -0.25, // T0(u) * (0.25 T0(v) - 0.25 T2(v))
                    0.0, 0.0, 0.0,    // T1(u)
                    -0.25, 0.0, 0.25, // T2(u) * (-0.25 T0(v) + 0.25 T2(v))
                ],
            },
            ComponentProfile::Constant(0.0),
            ComponentProfile::Constant(0.0),
        ],
        TimeModulation::Static,
    )
    .expect("parabolic");

    let tok_raw = admit_spatial_bc(
        Physics::IncompressibleFlow,
        BcKind::Dirichlet,
        parabolic,
        Some(coarse.clone()),
    )
    .unwrap();
    let mut noop = || ControlFlow::Continue(());
    let rho = 1.225_f64;
    let target_mdot = 0.5_f64; // kg/s
    // Unnormalized fails certification cleanly.
    let err = certify_profile_integral(&tok_raw, &frames, 0.5, rho, target_mdot, 1.0e-6, &mut noop)
        .expect_err("unnormalized profile must refuse");
    assert_eq!(err.code, "spatial-profile-integral-mismatch");

    // Normalize and verify certified integral at t=0.5s (even while boundary moves rigidly!).
    let (tok_norm, factor, cert) =
        normalize_profile_to_total(&tok_raw, &frames, 0.5, rho, target_mdot, &mut noop)
            .expect("normalize");
    assert!(factor > 1.0);
    assert!((cert.observed_integral - target_mdot).abs() < 1.0e-12);
    assert!((cert.support_measure_m2 - 0.16).abs() < 1.0e-12);

    // 2. Conservative remesh transfer from 6x6 coarse to 11x11 fine support preserves total integral!
    let fine = flat_xy_support("duct_inlet", "chart/fine", moving_fid, 11, 11, 0.4, 0.4);
    let (fine_eval, xfer) =
        conservative_transfer_to_support(&tok_norm, &fine, &frames, 0.5, 1.0e-12, &mut noop)
            .expect("conservative transfer");
    assert_eq!(fine_eval.len(), 121);
    assert!(
        xfer.max_conservation_residual < 1.0e-12,
        "conservative remesh must preserve vector integral, residual={}",
        xfer.max_conservation_residual
    );
    // Mismatched target measure must refuse!
    let wrong_area = flat_xy_support("duct_inlet", "chart/bad", moving_fid, 5, 5, 0.5, 0.4);
    assert_eq!(
        conservative_transfer_to_support(&tok_norm, &wrong_area, &frames, 0.5, 1.0e-6, &mut noop)
            .expect_err("mismatched measure must refuse")
            .code,
        "spatial-transfer-measure-mismatch"
    );

    // 3. Multi-chart seam consistency across two adjacent patches meeting along x = 0.
    let patch_left = BoundarySupport::new(
        pid("seam_wall"),
        pid("chart/left"),
        WORLD,
        vec![BoundaryPatchSample {
            position_m: [0.0, 0.0, 0.0],
            outward_normal: [0.0, 0.0, 1.0],
            tangent_1: [1.0, 0.0, 0.0],
            tangent_2: [0.0, 1.0, 0.0],
            weight_measure_m2: 0.5,
            chart_u: 1.0, // right edge of left chart
            chart_v: 0.0,
        }],
    )
    .unwrap();
    let patch_right = BoundarySupport::new(
        pid("seam_wall"),
        pid("chart/right"),
        WORLD,
        vec![BoundaryPatchSample {
            position_m: [0.0, 0.0, 0.0],
            outward_normal: [0.0, 0.0, 1.0],
            tangent_1: [-1.0, 0.0, 0.0], // flipped tangent_1 on right chart!
            tangent_2: [0.0, -1.0, 0.0],
            weight_measure_m2: 0.5,
            chart_u: -1.0, // left edge of right chart
            chart_v: 0.0,
        }],
    )
    .unwrap();
    // Both charts express the SAME physical WORLD vector (3, 0, 5) in their own local SurfaceNormalTangent basis:
    // left:  (n=5, t1=+3, t2=0) -> WORLD (3, 0, 5)
    // right: (n=5, t1=-3, t2=0) -> WORLD (3, 0, 5)
    let f_left = SpatialBoundaryField::new(
        SpatialValueRank::Vector,
        HEAT_FLUX,
        ComponentFrame::SurfaceNormalTangent,
        NormalConvention::OutwardUnit,
        OrientationParity::Even,
        vec![
            ComponentProfile::Constant(5.0),
            ComponentProfile::PiecewiseLinear1D {
                knots_u: vec![-1.0, 1.0],
                values: vec![0.0, 3.0],
            },
            ComponentProfile::Constant(0.0),
        ],
        TimeModulation::Static,
    )
    .unwrap();
    let f_right_ok = SpatialBoundaryField::new(
        SpatialValueRank::Vector,
        HEAT_FLUX,
        ComponentFrame::SurfaceNormalTangent,
        NormalConvention::OutwardUnit,
        OrientationParity::Even,
        vec![
            ComponentProfile::Constant(5.0),
            ComponentProfile::Constant(-3.0),
            ComponentProfile::Constant(0.0),
        ],
        TimeModulation::Static,
    )
    .unwrap();
    let f_right_bad = SpatialBoundaryField::new(
        SpatialValueRank::Vector,
        HEAT_FLUX,
        ComponentFrame::SurfaceNormalTangent,
        NormalConvention::OutwardUnit,
        OrientationParity::Even,
        vec![
            ComponentProfile::Constant(5.0),
            ComponentProfile::Constant(3.0), // forgot sign flip across seam!
            ComponentProfile::Constant(0.0),
        ],
        TimeModulation::Static,
    )
    .unwrap();
    let tl = admit_spatial_bc(Physics::Thermal, BcKind::Neumann, f_left, Some(patch_left)).unwrap();
    let tr_ok = admit_spatial_bc(
        Physics::Thermal,
        BcKind::Neumann,
        f_right_ok,
        Some(patch_right.clone()),
    )
    .unwrap();
    let tr_bad =
        admit_spatial_bc(Physics::Thermal, BcKind::Neumann, f_right_bad, Some(patch_right))
            .unwrap();
    let seam = [ChartSeamPair {
        sample_a: 0,
        sample_b: 0,
    }];
    let receipt = verify_chart_seam_consistency(
        &tl, &tr_ok, &seam, &frames, 0.0, 1.0e-12, 1.0e-12, &mut noop,
    )
    .expect("consistent seam passes");
    assert_eq!(receipt.verified_pairs, 1);
    assert!(receipt.max_field_discrepancy < 1.0e-12);

    let bad_err = verify_chart_seam_consistency(
        &tl, &tr_bad, &seam, &frames, 0.0, 1.0e-12, 1.0e-9, &mut noop,
    )
    .expect_err("flipped tangent discontinuity must fail seam check");
    assert_eq!(bad_err.code, "spatial-seam-field-discontinuity");

    // NaN tolerance must NEVER silently bypass seam checks.
    let nan_err = verify_chart_seam_consistency(
        &tl, &tr_bad, &seam, &frames, 0.0, f64::NAN, 1.0e-9, &mut noop,
    )
    .expect_err("NaN seam tolerance must refuse");
    assert_eq!(nan_err.code, "spatial-profile-malformed");

    // 4. Cancellation boundary test.
    let mut cancel_now = || ControlFlow::Break(());
    let cancel_err = tok_norm
        .evaluate_world_at(&frames, 0.5, &mut cancel_now)
        .expect_err("cancelled checkpoint must refuse");
    assert_eq!(cancel_err.code, "spatial-cancelled");

    // 5. Fresh-eyes regressions:
    // (a) Non-finite evaluation time refused even on static WORLD support.
    let world_sup = flat_xy_support("world_patch", "chart/world", WORLD, 2, 2, 1.0, 1.0);
    let nan_time_err = world_sup
        .sample_world_at(0, &frames, f64::NAN)
        .expect_err("NaN time must fail closed even on WORLD support");
    assert_eq!(nan_time_err.code, "spatial-support-time");

    // (b) InwardUnit + SurfaceNormalTangent tensor evaluation preserves right-handed SO(3)
    //     orientation (trace and determinant invariant under R * T_local * R^T).
    let tensor_inward = SpatialBoundaryField::new(
        SpatialValueRank::Tensor,
        PRESSURE,
        ComponentFrame::SurfaceNormalTangent,
        NormalConvention::InwardUnit,
        OrientationParity::Even,
        vec![
            ComponentProfile::Constant(10.0),
            ComponentProfile::Constant(2.0),
            ComponentProfile::Constant(3.0),
            ComponentProfile::Constant(2.0),
            ComponentProfile::Constant(20.0),
            ComponentProfile::Constant(4.0),
            ComponentProfile::Constant(3.0),
            ComponentProfile::Constant(4.0),
            ComponentProfile::Constant(30.0),
        ],
        TimeModulation::Static,
    )
    .unwrap();
    let tok_tensor = admit_spatial_bc(
        Physics::Elasticity,
        BcKind::Traction,
        tensor_inward,
        Some(world_sup.clone()),
    )
    .unwrap();
    let eval_t = tok_tensor
        .evaluate_world_at(&frames, 0.0, &mut noop)
        .unwrap();
    match eval_t[0].value {
        WorldSpatialValue::Tensor(m) => {
            let trace = m[0][0] + m[1][1] + m[2][2];
            assert!((trace - 60.0).abs() < 1.0e-12);
            // Local triad for world_sup (outward_n=+z, t1=+x, t2=+y) with InwardUnit is
            // R = [ -e_z, +e_x, -e_y ] (det(R) = +1). So R * T_loc * R^T puts:
            //   m[0][0] = T_11 = 20, m[1][1] = T_22 = 30, m[2][2] = T_00 = 10,
            //   m[2][0] = (-1)*(+1)*T_01 = -2, m[2][1] = (-1)*(-1)*T_02 = +3.
            assert!((m[0][0] - 20.0).abs() < 1.0e-12);
            assert!((m[1][1] - 30.0).abs() < 1.0e-12);
            assert!((m[2][2] - 10.0).abs() < 1.0e-12);
            assert!((m[2][0] - (-2.0)).abs() < 1.0e-12);
            assert!((m[2][1] - 3.0).abs() < 1.0e-12);
        }
        other => panic!("expected Tensor, got {other:?}"),
    }

    // (c) Overflowing extreme coordinates fail closed in conservative transfer instead of NaN.
    let huge_src = BoundarySupport::new(
        pid("huge_src"),
        pid("chart/huge_src"),
        WORLD,
        vec![BoundaryPatchSample {
            position_m: [-1.0e200, 0.0, 0.0],
            outward_normal: [0.0, 0.0, 1.0],
            tangent_1: [1.0, 0.0, 0.0],
            tangent_2: [0.0, 1.0, 0.0],
            weight_measure_m2: 1.0,
            chart_u: 0.0,
            chart_v: 0.0,
        }],
    )
    .unwrap();
    let huge_dst = BoundarySupport::new(
        pid("huge_dst"),
        pid("chart/huge_dst"),
        WORLD,
        vec![BoundaryPatchSample {
            position_m: [1.0e200, 0.0, 0.0],
            outward_normal: [0.0, 0.0, 1.0],
            tangent_1: [1.0, 0.0, 0.0],
            tangent_2: [0.0, 1.0, 0.0],
            weight_measure_m2: 1.0,
            chart_u: 0.0,
            chart_v: 0.0,
        }],
    )
    .unwrap();
    let tok_huge = admit_spatial_bc(
        Physics::Thermal,
        BcKind::Dirichlet,
        SpatialBoundaryField::new(
            SpatialValueRank::Scalar,
            TEMPERATURE,
            ComponentFrame::WorldCartesian,
            NormalConvention::OutwardUnit,
            OrientationParity::Even,
            vec![ComponentProfile::Constant(300.0)],
            TimeModulation::Static,
        )
        .unwrap(),
        Some(huge_src),
    )
    .unwrap();
    let huge_err =
        conservative_transfer_to_support(&tok_huge, &huge_dst, &frames, 0.0, 1.0e-9, &mut noop)
            .expect_err("overflowed squared distance must fail closed");
    assert_eq!(huge_err.code, "spatial-profile-malformed");
}
