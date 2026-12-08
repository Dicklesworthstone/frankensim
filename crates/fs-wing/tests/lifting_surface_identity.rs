//! Physical configuration must survive model identity, including the ground
//! image and the strips on which otherwise identical control entries act.

#![cfg(feature = "component")]

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_ports::component::Component;
use fs_wing::component::{
    ControlSurfaceMap, GroundFrame, LiftingSurfaceComponent, LiftingSurfaceConfig,
    ThinAirfoilSection, WorldGroundPlane,
};
use fs_wing::images::{CERT_MAX_RMS_M, CERT_MAX_SLOPE, GroundPlane};
use fs_wing::nonlinear::StripSpec;
use fs_wing::prepared::{GenericPanel, GenericSurface};

type Wing = LiftingSurfaceComponent<ThinAirfoilSection>;

fn wing(config: LiftingSurfaceConfig) -> Wing {
    let mut section = ThinAirfoilSection::inviscid_symmetric(1.0e3, 1.0e8);
    section.cd0 = 0.02;
    let panels = (0..2)
        .map(|strip| {
            let y = strip as f64 - 1.0;
            GenericPanel {
                surface_index: 0,
                a: [0.0, y, 0.0],
                b: [0.0, y + 1.0, 0.0],
                ctrl: [-0.5, y + 0.5, 0.0],
                normal: [0.0, 0.0, -1.0],
                width_m: 1.0,
            }
        })
        .collect();
    let strips: Vec<_> = (0..2)
        .map(|strip| StripSpec {
            panel_indices: vec![strip],
            chord_m: 1.0,
            twist_rad: 0.0,
        })
        .collect();
    Wing::new(
        vec![GenericSurface::new(0, "wing")],
        panels,
        &strips,
        section,
        config,
    )
    .unwrap()
}

fn identity(wing: &Wing) -> Vec<u64> {
    let mut words = Vec::new();
    wing.identity_words(&mut words);
    words
}

fn loads(wing: &Wing, controls: &[f64]) -> [f64; 14] {
    let mut inputs = vec![-20.0, 0.0, -2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 290.0];
    inputs.extend_from_slice(controls);
    let old = wing
        .initial_state([0.0; 3], [1.0, 0.0, 0.0, 0.0], None)
        .unwrap();
    let mut next = old.clone();
    let mut outputs = [0.0; 14];
    let gate = CancelGate::new_clock_free();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 41,
                kernel_id: 2030,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        wing.propose(&old, 0.01, &inputs, &mut next, &mut outputs, &cx)
            .unwrap();
    });
    outputs
}

#[test]
fn ground_image_loads_and_plane_admission_have_distinct_identities() {
    let base = LiftingSurfaceConfig::new(1.225, 1.789e-5);
    let free = wing(base.clone());
    let mut near_config = base.clone();
    near_config.ground = Some(GroundPlane::horizontal(0.5, 0.0, 0.0));
    let near = wing(near_config.clone());
    let mut far_config = base.clone();
    far_config.ground = Some(GroundPlane::horizontal(20.0, 0.0, 0.0));
    let far = wing(far_config);
    assert!((loads(&near, &[])[10] - loads(&far, &[])[10]).abs() > 1.0e-6);
    assert_ne!(identity(&free), identity(&near));
    assert_ne!(identity(&near), identity(&far));
    let mut world_config = near_config.clone();
    world_config.ground_frame = GroundFrame::World;
    assert_ne!(identity(&near), identity(&wing(world_config)));

    for plane in [
        GroundPlane {
            normal: [0.6, 0.0, 0.8],
            offset_m: 0.5,
            certificate_slope: 0.0,
            certificate_rms_m: 0.0,
        },
        GroundPlane::horizontal(0.5, 0.5 * CERT_MAX_SLOPE, 0.0),
        GroundPlane::horizontal(0.5, 0.0, 0.5 * CERT_MAX_RMS_M),
    ] {
        let mut changed = base.clone();
        changed.ground = Some(plane);
        assert_ne!(identity(&near), identity(&wing(changed)), "plane {plane:?}");
    }

    let mut signed_zero = near_config;
    signed_zero.ground = Some(GroundPlane {
        normal: [-0.0, -0.0, 1.0],
        offset_m: 0.5,
        certificate_slope: -0.0,
        certificate_rms_m: -0.0,
    });
    assert_eq!(identity(&near), identity(&wing(signed_zero)));
}

#[test]
fn identical_control_entries_on_different_strips_cannot_alias() {
    let mut left_config = LiftingSurfaceConfig::new(1.225, 1.789e-5);
    left_config.controls = vec![ControlSurfaceMap {
        name: "flap".into(),
        strip_gains: vec![(0, 1.0)],
    }];
    let mut right_config = left_config.clone();
    right_config.controls[0].strip_gains[0].0 = 1;
    let left = wing(left_config.clone());
    let right = wing(right_config);
    // Both maps flatten to [(channel 0, gain 1)]. Moving the flap from one
    // half-span to the other reverses its rolling moment.
    let left_roll = loads(&left, &[0.05])[3];
    let right_roll = loads(&right, &[0.05])[3];
    assert!(left_roll * right_roll < 0.0, "{left_roll} vs {right_roll}");
    assert_ne!(identity(&left), identity(&right));
    assert_eq!(identity(&left), identity(&wing(left_config)));
}

#[test]
fn solver_and_power_acceptance_policies_bind_model_identity() {
    let base = LiftingSurfaceConfig::new(1.225, 1.789e-5);
    let expected = identity(&wing(base.clone()));
    let mut tolerance = base.clone();
    tolerance.newton_tol *= 2.0;
    let mut iterations = base.clone();
    iterations.max_newton_iters += 1;
    let mut power = base;
    power.negative_power_tolerance_w *= 2.0;
    for changed in [tolerance, iterations, power] {
        assert_ne!(expected, identity(&wing(changed)));
    }
}

#[test]
fn world_ground_plane_binds_model_identity_and_refuses_dual_ground() {
    let base = LiftingSurfaceConfig::new(1.225, 1.789e-5);
    let wg = WorldGroundPlane {
        normal_world: [0.0, 0.0, 1.0],
        offset_world_m: 1.5,
        certificate_slope: 0.0,
        certificate_rms_m: 0.0,
        clearance_floor_m: 0.4,
        clearance_band_m: 0.1,
    };
    let mut wg_cfg = base.clone();
    wg_cfg.world_ground = Some(wg);
    let wg_id = identity(&wing(wg_cfg.clone()));
    assert_ne!(wg_id, identity(&wing(base.clone())));

    let mut explicit_world = base.clone();
    explicit_world.ground = Some(GroundPlane::horizontal(1.5, 0.0, 0.0));
    explicit_world.ground_frame = GroundFrame::World;
    assert_ne!(wg_id, identity(&wing(explicit_world)));

    for alt in [
        WorldGroundPlane { offset_world_m: 2.0, ..wg },
        WorldGroundPlane { clearance_floor_m: 0.0, ..wg },
        WorldGroundPlane { clearance_band_m: 0.2, ..wg },
        WorldGroundPlane { certificate_slope: 0.5 * CERT_MAX_SLOPE, ..wg },
    ] {
        let mut cfg = base.clone();
        cfg.world_ground = Some(alt);
        assert_ne!(wg_id, identity(&wing(cfg)));
    }

    let mut signed_zero = base.clone();
    signed_zero.world_ground = Some(WorldGroundPlane {
        normal_world: [-0.0, -0.0, 1.0],
        certificate_slope: -0.0,
        certificate_rms_m: -0.0,
        ..wg
    });
    assert_eq!(wg_id, identity(&wing(signed_zero)));

    let mut both = wg_cfg;
    both.ground = Some(GroundPlane::horizontal(1.5, 0.0, 0.0));
    let mut section = ThinAirfoilSection::inviscid_symmetric(1.0e3, 1.0e8);
    section.cd0 = 0.02;
    let err = Wing::new(
        vec![GenericSurface::new(0, "wing")],
        vec![GenericPanel {
            surface_index: 0,
            a: [0.0, -0.5, 0.0],
            b: [0.0, 0.5, 0.0],
            ctrl: [-0.5, 0.0, 0.0],
            normal: [0.0, 0.0, -1.0],
            width_m: 1.0,
        }],
        &[StripSpec {
            panel_indices: vec![0],
            chord_m: 1.0,
            twist_rad: 0.0,
        }],
        section,
        both,
    );
    assert!(err.is_err(), "ground and world_ground must be mutually exclusive");
}
