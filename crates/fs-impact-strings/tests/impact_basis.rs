//! G1 impulse energy of a dropped mass exciting a flexible test floor.
//! G3 projection at repeated poles, and separation of distant poles.
use fs_impact_strings::{
    impact_basis::{dissipation_overlap, project, request},
    refmods::{
        board_geometry::{PreparedBoard, SurfaceSample},
        linear::BoardMode,
    },
};
use std::f64::consts::TAU;

#[test]
fn g1_vehicle_door_patch_preserves_flux_and_quadratic_kinetic_energy() {
    use fs_impact_strings::refmods::board_geometry::area_points;
    // Area 1 m². The linear normal speed has corner values -2, 1, 4.
    // Its area mean is 1 and its mean square is 5/2 by direct integration.
    let face = [(0., 0.), (2., 0.), (0., 1.)];
    for n in 1..=11 {
        let cap = 1. / (3. * n as f64 - 0.25);
        let q = area_points(face, cap, 3 * n).unwrap();
        assert_eq!(q.len(), 3 * n);
        assert!(q.iter().flatten().all(|&w| w > 0. && w < 1.));
        let velocity = q.iter().map(|p| -2. * p[0] + p[1] + 4. * p[2]);
        assert!((velocity.clone().sum::<f64>() / q.len() as f64 - 1.).abs() < 1e-13);
        assert!((velocity.map(|v| v * v).sum::<f64>() / q.len() as f64 - 2.5).abs() < 1e-13);
        assert!(area_points(face, cap, 3 * n - 1).is_err());
    }
    assert!(area_points(face, f64::NAN, 99).is_err());
    assert!(area_points([(0., 0.); 3], 0.5, 99).is_err());
}

#[test]
fn floor_impact_matches_integrating_two_free_oscillators() {
    // Analytic displacement derivatives, midpoint quadrature in time.
    // This check doesn't solve a covariance or a Lyapunov equation.
    let k = [144.0, 196.0];
    let c = [1.7, 2.3];
    let velocity = |i: usize, t: f64| {
        let alpha: f64 = c[i] * 0.5;
        let w = (k[i] - alpha * alpha).sqrt();
        (-alpha * t).exp() * ((w * t).cos() - alpha * (w * t).sin() / w)
    };
    let h = 0.0001;
    let sum = (0..200_000)
        .map(|j| {
            let t = (j as f64 + 0.5) * h;
            velocity(0, t) * velocity(1, t)
        })
        .sum::<f64>()
        * h
        * (c[0] * c[1]).sqrt();
    assert!((sum - dissipation_overlap(k, c).unwrap()).abs() < 1e-8);
    assert!((dissipation_overlap([k[0]; 2], [c[0]; 2]).unwrap() - 0.5).abs() < 1e-14);
    assert!(dissipation_overlap(k, [0.0, 2.0]).is_err());
}

fn floor() -> PreparedBoard {
    let row = [1.0, 3.0, -4.0, 0.05];
    let modes = [10.0, 100.0, 100.0, 700.0]
        .into_iter()
        .enumerate()
        .map(|(i, hz)| {
            let mut bridge = [0.0; 88];
            bridge[0] = row[i];
            BoardMode {
                frequency_hz: hz,
                damping_ratio: 0.03,
                bridge,
                volume: 2.0 * row[i],
            }
        })
        .collect();
    PreparedBoard {
        surface: vec![SurfaceSample {
            position_m: [0.0; 3],
            area_m2: 2.0,
            mode_shape: row.to_vec(),
        }],
        modes,
        motion: None,
        provenance: String::from("test floor"),
        area_m2: 2.0,
        mass_kg: 1.0,
        frequency_intervals_hz: vec![],
        physical_damping: None,
        reduction: None,
        free_dofs: 4,
    }
}

#[test]
fn degenerate_floor_modes_keep_the_full_inertance_and_surface_work() {
    let floor = floor();
    let result = project(&floor, 3, 1).unwrap();
    assert_eq!(result.modes.len(), 3);
    assert_eq!(result.modes[0].bridge, floor.modes[0].bridge);
    assert_eq!(result.modes[2].bridge, floor.modes[3].bridge);
    let pair = &result.modes[1];
    assert!((pair.frequency_hz - 100.0).abs() < 1e-10);
    assert!((pair.bridge[0].abs() - 5.0).abs() < 1e-10);
    assert_eq!(result.surface[0].mode_shape[1], pair.bridge[0]);
    assert_eq!(pair.volume, 2.0 * pair.bridge[0]);
    assert!((result.damping[4] - 2.0 * 0.03 * TAU * 100.0).abs() < 1e-10);
    assert!(project(&floor, 2, 1).is_err());
    assert!(request("impulse-pod,1,2").is_err());
    assert!(request("impulse-pod,129,2").is_err());
    assert_eq!(request("impulse-pod,3,1").unwrap(), Some((3, 1)));
    assert_eq!(request("octave-pod,3,1,2,100").unwrap(), None);
}

#[test]
fn projected_loss_is_symmetric_passive_and_keeps_cross_terms() {
    let mut floor = floor();
    for (j, m) in floor.modes.iter_mut().enumerate() {
        m.frequency_hz = 100.0 + j as f64;
        m.damping_ratio = 0.01 * (j + 1) as f64;
    }
    let c = project(&floor, 2, 0).unwrap().damping;
    assert!(c[0] > 0.0 && c[3] > 0.0 && c[0] * c[3] > c[1] * c[2]);
    assert_eq!(c[1], c[2]);
    assert!(c[1].abs() > 1e-6);
    floor.surface[0].mode_shape.pop();
    assert!(project(&floor, 2, 0).is_err());
}
