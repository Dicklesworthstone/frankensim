//! Open-loop integrated aircraft force build-up and trim continuation
//! (generic solver hoisted to [`fs_airscrew::open_loop`]; historical 1903
//! Wright Flyer presets live here).

pub use fs_airscrew::open_loop::*;

use crate::dragledger::wright_ledger_v1;
use crate::propcoupling::{CANDIDATE_A, PropDisk};
use fs_airscrew::drive::ShaftDrive;
use fs_airscrew::{BladeStation, Rotor};

/// The registered 1903 rotor stations (E1.6 reconstruction path #2 —
/// same table the fs-airscrew battery pinned).
#[must_use]
pub fn wright_rotor_v1() -> Rotor {
    let deg = core::f64::consts::PI / 180.0;
    Rotor {
        radius_m: 1.2954,
        n_blades: 2,
        camber_ratio: 0.04,
        stations: vec![
            BladeStation {
                r_over_r: 0.30,
                chord_m: 0.13,
                beta_rad: 40.0 * deg,
            },
            BladeStation {
                r_over_r: 0.45,
                chord_m: 0.17,
                beta_rad: 30.0 * deg,
            },
            BladeStation {
                r_over_r: 0.60,
                chord_m: 0.20,
                beta_rad: 23.0 * deg,
            },
            BladeStation {
                r_over_r: 0.75,
                chord_m: 0.21,
                beta_rad: 18.5 * deg,
            },
            BladeStation {
                r_over_r: 0.88,
                chord_m: 0.20,
                beta_rad: 15.5 * deg,
            },
            BladeStation {
                r_over_r: 0.96,
                chord_m: 0.16,
                beta_rad: 14.0 * deg,
            },
        ],
    }
}

/// The registered v1 open-loop design.
#[must_use]
pub fn wright_openloop_v1() -> OpenLoopDesign {
    let rpm_prop = 1025.0 * 8.0 / 23.0; // engine 1025 rpm through 23:8 chain
    let omega = rpm_prop / 60.0 * core::f64::consts::TAU;
    OpenLoopDesign {
        wing_span_m: 12.29,
        wing_chord_m: 1.981,
        wing_gap_m: 1.89,
        canard_span_m: 3.66,
        canard_chord_m: 0.61,
        canard_x_le_m: 2.9, // canard qc ~2.23 m ahead of the wing qc
        // FRD, +z down: both planes BELOW the lower wing, which is not where
        // the drawings have them (0.26 and 0.89 m ABOVE its leading edge,
        // `CANARD_ABOVE_M` in fs-flyer-wasm, which flies them there). Kept
        // for this open-loop screen because its Picard iteration diverges
        // (measured) when the canard's trailing legs pass within ~0.1 m of a
        // wing's bound line. Do not read a real geometry off these values.
        canard_z_m: [1.05, 0.35],
        camber_ratio: 0.05,
        cd0_wing: 0.015,
        oswald_e: 0.7,
        cg_m: [-0.594, 0.0, -0.6], // 30% chord aft of the wing LE, mid-bay
        gross_mass_kg: 340.2,
        disks: [
            PropDisk {
                center_m: [-2.5, -1.7, -1.0],
                omega_rad_s: omega,
            },
            PropDisk {
                center_m: [-2.5, 1.7, -1.0],
                omega_rad_s: omega,
            },
        ],
        rotor: wright_rotor_v1(),
        shaft_drive: ShaftDrive::wright_reference(),
        drive_command: 1.0,
        ledger: wright_ledger_v1(),
        drag_z_m: -0.6,
        drag_geometry: Vec::new(),
        drag_coefficients: Vec::new(),
        coupling: CANDIDATE_A,
        n_span_wing: 8,
        n_chord_wing: 2,
    }
}

#[cfg(test)]
mod induced_drag_tests {
    use super::{PlaneCirculatoryLoads, wright_openloop_v1};
    use fs_ga::Vec3;
    use fs_wing::SurfaceId;

    #[test]
    fn g0_opposing_surface_loads_cannot_cancel_induced_loss() {
        let mut design = wright_openloop_v1();
        design.wing_span_m = 10.0;
        design.canard_span_m = 2.0;
        design.oswald_e = 0.8;
        let mut loads = PlaneCirculatoryLoads::default();
        loads
            .add(SurfaceId::WingLower, Vec3::new(0.0, 0.0, -100.0))
            .unwrap();
        loads
            .add(SurfaceId::CanardLower, Vec3::new(0.0, 0.0, 100.0))
            .unwrap();
        let drag = loads.induced_drag(&design, 10.0, 0.0, 1.2).unwrap();
        let expected =
            100.0_f64.powi(2) * (1.0 / 100.0 + 1.0 / 4.0) / (60.0 * core::f64::consts::PI * 0.8);
        assert!((drag - expected).abs() < 1e-12);
        assert!(
            drag > 0.0,
            "zero total lift must not erase either plane's wake loss"
        );
    }

    #[test]
    fn g3_unequal_plane_loading_increases_loss_at_the_same_total_lift() {
        let design = wright_openloop_v1();
        let mut equal = PlaneCirculatoryLoads::default();
        let mut unequal = PlaneCirculatoryLoads::default();
        equal
            .add(SurfaceId::WingLower, Vec3::new(0.0, 0.0, -100.0))
            .unwrap();
        equal
            .add(SurfaceId::WingUpper, Vec3::new(0.0, 0.0, -100.0))
            .unwrap();
        unequal
            .add(SurfaceId::WingLower, Vec3::new(0.0, 0.0, -200.0))
            .unwrap();
        let equal_drag = equal.induced_drag(&design, 10.0, 0.0, 1.2).unwrap();
        let unequal_drag = unequal.induced_drag(&design, 10.0, 0.0, 1.2).unwrap();
        let legacy_equal = 200.0_f64.powi(2)
            / (2.0 * 60.0 * core::f64::consts::PI * design.oswald_e * design.wing_span_m.powi(2));
        assert!((equal_drag - legacy_equal).abs() < 1e-12);
        assert!((unequal_drag - 2.0 * equal_drag).abs() < 1e-12);
    }
}
