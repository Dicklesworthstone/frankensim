//! G3. Observing the jet must leave both the bore and receiver untouched.
use fs_jet_column_live::duct::{BranchedDuct, BranchedDuctSpec, GasMedium, TerminationKind};
use fs_jet_column_live::{ColumnSpec, JetAperture, JetColumn, SlotDrive, SuctionBoundary, Voice};
use std::process::Command;

#[test]
fn g1_g3_air_knife_exit_covariance_and_span_average() {
    use fs_jet_column_live::InletEddies;
    let mut narrow = InletEddies::new(47);
    let mut wide = InletEddies::new(47);
    let mut prev = 0.;
    let (mut mean, mut power, mut lag) = (0., 0., 0.);
    // U=20 m/s, h=2 mm. Independent patches along an 8 mm span
    // give 0.1 m/s rms. Each increment travels half a slot height.
    let n = 65_536;
    for _ in 0..n {
        let x = narrow.velocity(20., 0.002, 0.008, 1.5e-5, 0.000125);
        let y = wide.velocity(20., 0.002, 0.032, 1.5e-5, 0.000125);
        assert_eq!(x, 2. * y);
        mean += x;
        power += x * x;
        lag += x * prev;
        prev = x;
    }
    assert!((mean / n as f64).abs() < 0.005);
    assert!((power / n as f64 - 0.01).abs() < 0.0006);
    assert!((lag / power - (-0.5_f64).exp()).abs() < 0.025);
    for u in [0., 2.] {
        assert_eq!(narrow.velocity(u, 0.002, 0.008, 1.5e-5, 0.000125), 0.);
    }
}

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
fn g1_g3_flanged_aspirator_preserves_volume_and_load_clock() {
    use fs_jet_column_live::SuctionLine;
    let air = test_line(TerminationKind::Flanged).gas_inlet;
    let dt = 1. / 192000.;
    let mut section = [4e-4; 45];
    section[..20].fill(2.5e-4);
    let make = |a: &[f64]| SuctionLine::new(air, 0.17, 7e-5, a, dt, 33);
    let mut hose = make(&section).unwrap();
    let mut split = make(&section).unwrap();
    section[5] = f64::NAN;
    assert!(make(&section).is_err());
    let mut q = [1.; 48];
    let mut halves = [0.; 48];
    hose.interval([0., 0.], &mut q).unwrap();
    assert_eq!(q, halves);
    assert!(hose.interval([0., f64::NAN], &mut q).is_err());
    let mut sum = 0.;
    for i in 0..55 {
        let p = if i < 40 { 90. } else { 0. };
        hose.interval([p, p], &mut q).unwrap();
        for half in halves.chunks_mut(24) {
            split.interval([p, p], half).unwrap();
        }
        assert_eq!(halves, q);
        if i == 40 {
            assert!(q.iter().any(|v| *v != 0.), "line still ringing");
        }
        sum -= q.iter().sum::<f64>() / 48000.;
    }
    let volume = 0.040 * 7e-5 * (180. / air.density).sqrt();
    assert!((sum / volume - 1.).abs() < 0.02);
}

#[test]
fn observing_does_not_drive_the_flute() {
    let result = Command::new("python3")
        .current_dir("../../apps/instrument-lab/tools")
        .args([
            "-c",
            "from flute_live import card
c = card()
a = c['positions'][69 - c['first']]
print(*c['device'], *c['geometry']['ventCover'], *a['sustain'], *a['pads'])",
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
    let mut drive: [f64; 21] = values[210..].try_into().unwrap();
    let mut device = values[..203].to_vec();
    let sheet = &values[203..208];
    let mut bare = Voice::new(&device, sheet).unwrap();
    device.extend_from_slice(&values[208..210]);
    assert!(Voice::new(&device[..204], sheet).is_err());
    let make = || Voice::new(&device, sheet).unwrap();
    let (mut view, mut dry) = (make(), make());
    let mut peak = 0.0_f32;
    for i in 0..6000 {
        let (stereo, flux) = view.sample(&drive, i % 128 == 127).unwrap();
        assert_eq!((stereo, flux), dry.sample(&drive, false).unwrap());
        // The excess moving load vanishes at both stops.
        assert_eq!((stereo, flux), bare.sample(&drive, false).unwrap());
        peak = peak.max(stereo[0].abs());
    }
    assert!((0.001..1.).contains(&peak));
    // G3. Crack a closed valve. The extra inertia of the narrow
    // curtain must reach the receivers, even without a new jet drive.
    assert_eq!(drive[9], 0.);
    drive[9] = 0.015;
    assert!((0..512).any(|_| {
        view.sample(&drive, false).unwrap().0 != bare.sample(&drive, false).unwrap().0
    }));
    device[203] = 0.001;
    assert!(Voice::new(&device, sheet).is_err());
}
