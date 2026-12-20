//! G3. Observing the jet must leave both the bore and receiver untouched.
use fs_jet_column_live::duct::{BranchedDuct, BranchedDuctSpec, GasMedium, TerminationKind};
use fs_jet_column_live::{ColumnSpec, JetAperture, JetColumn, SlotDrive, SuctionBoundary, Voice};
use std::process::Command;

fn test_line(termination: TerminationKind) -> BranchedDuctSpec {
    let air = GasMedium {
        density: 1.2,
        bulk_modulus: 1.2 * 343_f64.powi(2),
        kinematic_viscosity: 1.51e-5,
        prandtl: 0.71,
        gamma: 1.4,
    };
    BranchedDuctSpec {
        length_m: 0.4,
        cells: 40,
        node_areas_m2: vec![4e-4; 41],
        gas_inlet: air,
        gas_outlet: air,
        gas_exterior: air,
        side_ports: vec![],
        corrected_branches: false,
        upstream_stub: None,
        termination,
    }
}

#[test]
fn g0_blind_test_cavity_closes_work_without_any_receiver() {
    let mut cavity = JetColumn::assemble(ColumnSpec {
        duct: test_line(TerminationKind::Closed),
        sheet: None,
        aperture: JetAperture {
            area_m2: 7e-5,
            depth_m: 0.004,
            width_m: 0.009,
            setback_m: 0.,
            contraction: 0.62,
        },
        rate_hz: 40_000,
        substeps: 4,
        seed: 47,
    })
    .unwrap();
    assert_eq!(cavity.outlets_m(), [[0.; 3], [0.4, 0., 0.]]);
    let mut flow = [0.; 2];
    let mut drive = SlotDrive {
        pressure_pa: 0.,
        flight_m: 0.005,
        height_m: 0.00075,
        width_m: 0.007,
        offset_m: 0.0002,
    };
    for _ in 0..128 {
        cavity.advance(drive, &[], &mut flow, false).unwrap();
        assert_eq!(flow, [0., 0.]);
    }
    drive.pressure_pa = 120.;
    for _ in 0..1000 {
        cavity.advance(drive, &[], &mut flow, false).unwrap();
        assert_eq!(flow[1], 0.);
    }
    let [duct, jet, inertia, radiation, separation] = cavity.aperture_work_j();
    assert!(jet > 0. && separation > 0.);
    assert!((duct + jet - inertia - radiation - separation).abs() < jet * 1e-10);
}

#[test]
fn g1_extraction_line_has_finite_transit_time() {
    let line = test_line(TerminationKind::Flanged);
    let dt = 1. / 96_000.;
    let mut duct = BranchedDuct::new(&line, dt);
    let mut port = SuctionBoundary::new(line.gas_inlet, 4e-4, 7e-5, dt, 9).unwrap();
    assert!(port.draw(&mut duct, &[], -1.).is_err());
    let mut volume = 0.;
    for i in 0..400 {
        let q = port.draw(&mut duct, &[], 90.).unwrap();
        if i < line.cells {
            assert_eq!(q, 0.);
        }
        volume += q * dt;
    }
    assert!(volume < 0.);
}

#[test]
fn observing_does_not_drive_the_flute() {
    let result = Command::new("python3")
        .current_dir("../../apps/instrument-lab/tools")
        .args([
            "-c",
            "from flute_live import card
c = card()
a = c['positions'][7]
print(*c['device'], *a['sustain'], *a['pads'])",
        ])
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let values: Vec<f64> = std::str::from_utf8(&result.stdout)
        .unwrap()
        .split_whitespace()
        .map(|s| s.parse().unwrap())
        .collect();
    let drive = values[208..].try_into().unwrap();
    let make = || Voice::new(&values[..203], &values[203..208]).unwrap();
    let (mut view, mut dry) = (make(), make());
    let mut peak = 0.0_f32;
    for i in 0..6000 {
        let (stereo, flux) = view.sample(&drive, i % 128 == 127).unwrap();
        assert_eq!((stereo, flux), dry.sample(&drive, false).unwrap());
        peak = peak.max(stereo[0].abs());
    }
    assert!((0.001..1.).contains(&peak));
}
