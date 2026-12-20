use fs_jet_bank_live::{Pipe, SupplyLine, chamber, slot::air};

#[test]
fn g3_air_header_supplies_two_pneumatic_tools() {
    // A pressure gauge at an unregulated tee reads the same perturbation
    // with either two intermittent loads or one equivalent downstream flow.
    let line = || SupplyLine::new(1.8, 0.002, air(296.), None, 24, 1. / 48000.).unwrap();
    let (mut tee, mut combined, mut balanced) = (line(), line(), line());
    assert!(tee.step(&[f64::NAN]).is_err());
    assert_eq!(tee.pressure_pa(), 0.);
    for t in 0..1500 {
        let drill = if t < 160 { 1e-4 } else { 0. };
        let ejector = if (80..300).contains(&t) { 2e-4 } else { 0. };
        let total = drill + ejector;
        assert_eq!(tee.step(&[drill, ejector]).unwrap(), total);
        combined.step(&[total]).unwrap();
        balanced.step(&[total, -total]).unwrap();
        assert_eq!(tee.pressure_pa(), combined.pressure_pa());
        assert_eq!(balanced.pressure_pa(), 0.);
        if t == 0 {
            assert!(tee.pressure_pa() < 0.);
        }
    }
}

// G2. The recital's lower-manual E-flat, in SI units. Only geometry,
// environment and wind enter the pipe. Pitch is measured at the receiver.
const EB: [f64; 13] = [
    0.40312182782195527,
    0.031501607101860694,
    0.029698484809835,
    0.0006944879602360873,
    0.011111807363777397,
    0.0005374011537017762,
    0.0028284271247461905,
    0.0007071067811865476,
    240.,
    293.15,
    0.28969052951690843,
    48.,
    2.,
];

#[test]
fn speaking_pipe() {
    let mut pipe = Pipe::new(191, EB).unwrap();
    assert!((0..512).all(|_| pipe.sample() == 0.));
    pipe.press(true);
    let y: Vec<_> = (0..24000).map(|_| pipe.sample()).collect();
    let x = &y[12000..];
    let error = |lag: usize| (0..11000).map(|i| (x[i] - x[i + lag]).powi(2)).sum::<f32>();
    let period = (110..210)
        .min_by(|&a, &b| error(a).total_cmp(&error(b)))
        .unwrap();
    assert!((48000. / period as f32 - 311.13).abs() < 4.);
    assert!(error(period) < 0.05 * error(110));
    assert!(x.iter().any(|p| p.abs() > 0.05));
    pipe.press(false);
    let tail: Vec<_> = (0..48000).map(|_| pipe.sample()).collect();
    assert!(tail[..512].iter().any(|p| p.abs() > 0.01));
    assert!(tail[47000..].iter().all(|p| p.abs() < 0.001));
}

#[test]
fn room_includes_late_reflections() {
    assert_eq!(chamber(), 57600);
}
