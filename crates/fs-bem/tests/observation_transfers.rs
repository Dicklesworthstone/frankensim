//! G0/G1/G2/G3/G5 realization checks. Analytic sphere realization error is
//! separated from BEM spatial error. CQ comparisons use the SAME actual BEM
//! panels/receiver rows on a sphere and an authored lathed finite-wall bell.
use fs_bem::{
    helmholtz::{self, Medium, laplace},
    observation_transfers::*,
    panel3d::SpherePanels,
};
use fs_blake3::hash_domain;
use fs_math::{c64::C64, det};
use fs_mms::{LadderSide, OrderGate, RefinementLadder};
use std::time::Instant;

const RHO: f64 = 1.2;
const C: f64 = 343.0;
const A: f64 = 0.05;
const R: f64 = 3.48;
const FS: f64 = 8000.0;
const PULSE_S: f64 = 0.04;
const ANALYTIC_INPUTS: &str = "analytic:sphere:a=.05:r=3.48:rho=1.2:c=343:pass=1000:stop=3000:latency=64;sin^8 pulse T=.04 SI";
fn medium() -> Medium {
    Medium {
        density: RHO,
        sound_speed: C,
    }
}
fn phase(x: f64) -> C64 {
    C64::new(det::cos(x), det::sin(x))
}
fn declaration() -> TransferDeclaration {
    TransferDeclaration {
        producer_hash: hash_domain(
            "analytic:pulsating-sphere:SI",
            b"a=.05,r=3.48,rho=1.2,c=343",
        ),
        sources: vec![SourceId::StructuralMode(
            "unit outward radial boundary velocity [m/s]".into(),
        )],
        receivers: vec![ReceiverSpec {
            id: "pressure+Cartesian-gradient:SI".into(),
            position_m: [0.0, 0.0, R],
        }],
        fs_hz: FS,
        geometric_delays_s: vec![(R - A) / C],
        pass_band_upper_hz: 1000.0,
        taper_stop_hz: 3000.0,
        filter_latency_samples: 64,
        fft_lengths: vec![128, 256, 512, 1024],
        tail_energy_tolerance: 1e-10,
        dtft_relative_tolerance: 1e-4,
        producer_uncertainty: ProducerUncertainty::ExactAnalytic,
        maximum_frequency_entries: MAX_OBSERVATION_FFT * 4,
    }
}
fn analytic_sphere(s: C64, a: f64, r: f64, delay_s: f64) -> Vec<C64> {
    let st = s.scale(a / C);
    let h = st
        * (C64::ONE + st).recip()
        * phase(-s.im * delay_s).scale(det::exp(-s.re * delay_s) * RHO * C * a / r);
    vec![
        h,
        C64::ZERO,
        C64::ZERO,
        h * (s.scale(-1.0 / C) - C64::from_re(1.0 / r)),
    ]
}
fn analytic_bake(d: &TransferDeclaration) -> ObservationTransferBake {
    bake_observation_transfers(
        |w| Ok(analytic_sphere(C64::new(0.0, -w), A, R, (R - A) / C)),
        d,
        || false,
    )
    .unwrap()
}
fn pulse(t: f64) -> f64 {
    if t <= 0.0 || t >= PULSE_S {
        0.0
    } else {
        det::sin(core::f64::consts::PI * t / PULSE_S).powi(8)
    }
}
// sin^8(theta)=(35-56 cos(2theta)+28 cos(4theta)-8 cos(6theta)+cos(8theta))/128.
// Integrating each harmonic against exp(-t/tau)/tau gives the exact near-field
// memory. This is independent of DFT, vector fit, BEM and the CQ recurrence.
fn sphere_exact(t: f64, a: f64, r: f64) -> [f64; 2] {
    if t <= 0.0 {
        return [0.0, 0.0];
    }
    let tau = a / C;
    let x = t.min(PULSE_S);
    let mut memory = 0.0;
    let mut u = 0.0;
    let mut du = 0.0;
    for (j, coefficient) in [35.0, -56.0, 28.0, -8.0, 1.0].into_iter().enumerate() {
        let w = core::f64::consts::TAU * j as f64 / PULSE_S;
        let b = w * tau;
        let coefficient = coefficient / 128.0;
        let angle = w * x;
        memory += coefficient * (det::cos(angle) + b * det::sin(angle) - det::exp(-x / tau))
            / (1.0 + b * b);
        u += coefficient * det::cos(angle);
        du -= coefficient * w * det::sin(angle);
    }
    if t >= PULSE_S {
        u = 0.0;
        du = 0.0;
        memory *= det::exp(-(t - PULSE_S) / tau);
    }
    let scale = RHO * C * a / r;
    let p = scale * (u - memory);
    let derivative = scale * (du - (u - memory) / tau);
    [p, -p / r - derivative / C]
}
fn relative(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let norm = b.iter().map(|v| v * v).sum::<f64>();
    assert!(norm > 0.0);
    det::sqrt(a.iter().zip(b).map(|(a, b)| (a - b) * (a - b)).sum::<f64>() / norm)
}
fn record(
    case: &str,
    inputs: &str,
    axis: &str,
    rung: usize,
    observed: f64,
    tol: f64,
    elapsed: f64,
) {
    println!(
        "{{\"suite\":\"fs-bem\",\"case\":\"{case}\",\"inputs\":\"{inputs}\",\"axis\":\"{axis}\",\"rung\":{rung},\"observed\":{observed},\"err\":{observed},\"tol\":{tol},\"verdict\":\"{}\",\"elapsed_s\":{elapsed}}}",
        if observed <= tol { "pass" } else { "fail" }
    );
}

#[test]
fn fir_transfer_causal() {
    let start = Instant::now();
    let d = declaration();
    let bake = analytic_bake(&d);
    let mut observer = bake.observer().unwrap();
    let samples = 2048;
    let mut pre = 0.0;
    let mut total = 0.0;
    let first = (d.geometric_delays_s[0] * FS - d.filter_latency_samples as f64)
        .ceil()
        .max(0.0) as usize;
    for n in 0..samples {
        let y = observer.step(&[if n == 0 { 1.0 } else { 0.0 }]).unwrap()[0];
        total += y * y;
        if n < first {
            pre += y * y;
        }
    }
    assert!(total > 0.0);
    let fraction = pre / total;
    record(
        "obs-fir-causal",
        ANALYTIC_INPUTS,
        "pre-arrival-energy",
        1024,
        fraction,
        1e-10,
        start.elapsed().as_secs_f64(),
    );
    assert!(fraction < 1e-10);
    assert!(bake.ladder.last().unwrap().wrap_energy_fraction < 1e-10);
    // Wrong Fourier sign must fail the causal/wrap gates; it cannot be fixed
    // by making a real kernel, delaying it circularly, or clipping its tail.
    let wrong = bake_observation_transfers(
        |w| Ok(analytic_sphere(C64::new(0.0, w), A, R, (R - A) / C)),
        &d,
        || false,
    );
    assert!(
        matches!(wrong, Err(TransferError::NotConverged { .. })),
        "wrong sign admitted"
    );
}

#[test]
fn fir_pulsating_sphere_exact() {
    let start = Instant::now();
    let d = declaration();
    let bake = analytic_bake(&d);
    let mut observer = bake.observer().unwrap();
    let mut actual = [Vec::new(), Vec::new()];
    let mut expected = [Vec::new(), Vec::new()];
    for n in 0..1024 {
        let t = n as f64 / FS;
        let y = observer.step(&[pulse(t)]).unwrap();
        let oracle = sphere_exact(
            t - d.geometric_delays_s[0] - d.filter_latency_samples as f64 / FS,
            A,
            R,
        );
        actual[0].push(y[0]);
        actual[1].push(y[3]);
        expected[0].push(oracle[0]);
        expected[1].push(oracle[1]);
    }
    for c in 0..2 {
        let error = relative(&actual[c], &expected[c]);
        record(
            "obs-fir-sphere-exact",
            ANALYTIC_INPUTS,
            if c == 0 { "p" } else { "gradient" },
            1024,
            error,
            1e-6,
            start.elapsed().as_secs_f64(),
        );
        assert!(error <= 1e-6, "component {c}: {error:e}");
    }
}

#[test]
fn fir_length_ladder_converges() {
    let start = Instant::now();
    let mut d = declaration();
    d.fft_lengths = vec![128, 256, 512, 1024];
    let bake = analytic_bake(&d);
    assert!(
        bake.ladder[0].tail_energy_fraction > d.tail_energy_tolerance,
        "FFT-length axis is dead"
    );
    for row in &bake.ladder {
        println!(
            "{{\"suite\":\"fs-bem\",\"case\":\"obs-fir-length\",\"inputs\":\"analytic sphere a=.05,r=3.48,rho=1.2,c=343,Fs=8000,pass=1000,stop=3000,latency=64\",\"axis\":\"n_fft\",\"rung\":{},\"n_fft\":{},\"tail_energy\":{},\"wrap_energy\":{},\"dtft_rel_change\":{},\"observed\":{},\"tol\":1e-10,\"verdict\":\"{}\",\"elapsed_s\":{}}}",
            row.n_fft,
            row.n_fft,
            row.tail_energy_fraction,
            row.wrap_energy_fraction,
            row.dtft_relative_change
                .map_or("null".to_string(), |v| v.to_string()),
            row.tail_energy_fraction,
            if row.tail_energy_fraction <= 1e-10 {
                "pass"
            } else {
                "fail"
            },
            start.elapsed().as_secs_f64()
        );
    }
    let last = bake.ladder.last().unwrap();
    assert!(last.tail_energy_fraction <= d.tail_energy_tolerance);
    assert!(last.wrap_energy_fraction < 1e-10);
    assert!(last.dtft_relative_change.unwrap() < 1e-4);
    assert!(last.dtft_relative_change.unwrap() < bake.ladder[1].dtft_relative_change.unwrap());
}

#[test]
fn cq_order_ladder() {
    let start = Instant::now();
    let mut hs = Vec::new();
    let mut errors = Vec::new();
    for rate in [2000usize, 4000, 8000, 16000] {
        let steps = rate * 64 / 1000;
        let dt = 1.0 / rate as f64;
        let input: Vec<_> = (0..steps).map(|n| pulse(n as f64 * dt)).collect();
        let nfft = (steps * 2).next_power_of_two();
        let output = cq_time_response(
            |s| Ok(vec![analytic_sphere(s, A, R, 0.0)[0]]),
            &[input],
            1,
            dt,
            nfft,
            20.0,
            || false,
        )
        .unwrap();
        let exact: Vec<_> = (0..steps)
            .map(|n| sphere_exact(n as f64 * dt, A, R)[0])
            .collect();
        let error = relative(&output[0], &exact);
        hs.push(dt);
        errors.push(error);
        record(
            "obs-cq-order",
            "analytic:delay-extracted sphere a=.05,r=3.48,rho=1.2,c=343;sin^8 pulse T=.04 SI;Lubich 1988 BDF2",
            "dt",
            rate,
            error,
            1e-3,
            start.elapsed().as_secs_f64(),
        );
    }
    assert!(errors.windows(2).all(|e| e[1] < e[0]));
    assert!(errors[3] < 1e-3);
    let verdict = OrderGate { theoretical: 2.0 }
        .check(
            "obs-cq-bdf2",
            LadderSide::Primal,
            &RefinementLadder::new(hs, errors).unwrap(),
        )
        .unwrap();
    println!("{}", verdict.json_line(true));
}

// Authored lathed solid bell, finite wall: throat cap, outer flare, annular lip,
// inner flare and mouth-facing throat disc. Geometry alone; no fitted acoustics.
fn bell() -> SpherePanels {
    let around = 8usize;
    let ring = |z: f64, r: f64| {
        (0..around)
            .map(|j| {
                let angle = core::f64::consts::TAU * j as f64 / around as f64;
                [r * det::cos(angle), r * det::sin(angle), z]
            })
            .collect::<Vec<_>>()
    };
    let rings = [
        ring(-0.00004, 0.00006),
        ring(0.00016, 0.00012),
        ring(0.00016, 0.00010),
        ring(0.0, 0.00004),
    ];
    let mut triangles = Vec::new();
    for pair in rings.windows(2) {
        for j in 0..around {
            let k = (j + 1) % around;
            triangles.extend([
                [pair[0][j], pair[0][k], pair[1][j]],
                [pair[0][k], pair[1][k], pair[1][j]],
            ]);
        }
    }
    for j in 0..around {
        let k = (j + 1) % around;
        triangles.push([[0.0, 0.0, -0.00004], rings[0][k], rings[0][j]]);
        triangles.push([[0.0, 0.0, 0.0], rings[3][j], rings[3][k]]);
    }
    SpherePanels::from_triangles(triangles).unwrap()
}

#[test]
fn fir_matches_convolution_quadrature() {
    let start = Instant::now();
    for (name, surface) in [
        ("sphere", SpherePanels::icosphere(0.0001, 1).unwrap()),
        ("lathed-bell", bell()),
    ] {
        let sources = vec![
            SourceId::StructuralMode(format!("{name}:authored unit outward velocity")),
            SourceId::ApertureVolumeFlow(format!("{name}:unit SI volume flow")),
        ];
        // A distinct driven cap, normalized by its physical SI area, exercises
        // aperture flow independently of the body's uniform mode coordinate.
        let cap_area = surface
            .areas()
            .iter()
            .zip(surface.normals())
            .filter(|(_, n)| n[2] > 0.5)
            .map(|(a, _)| a)
            .sum::<f64>();
        assert!(cap_area > 0.0);
        let aperture: Vec<_> = surface
            .normals()
            .iter()
            .map(|n| if n[2] > 0.5 { 1.0 / cap_area } else { 0.0 })
            .collect();
        let traces = vec![vec![1.0; surface.areas().len()], aperture];
        let receivers = vec![ReceiverSpec {
            id: "on-axis p+grad".into(),
            position_m: [0.0, 0.0, 0.01],
        }];
        let producer =
            BemObservation::new(&surface, medium(), &sources, &traces, &receivers, 0.001).unwrap();
        let mut d = declaration();
        d.sources = sources;
        d.receivers = receivers;
        d.producer_hash = producer.operator_hash();
        d.geometric_delays_s = producer.geometric_delays_s();
        d.producer_uncertainty = ProducerUncertainty::Unresolved {
            source_hash: producer.operator_hash(),
        };
        let bake = producer.bake(&d, || false).unwrap();
        let inputs = format!(
            "authored:{name}:panels={}:rho=1.2:c=343:receiver=(0,0,.01):unit mode+area-normalized cap;declaration-blake3={};producer-error=unresolved",
            surface.areas().len(),
            bake.declaration_hash.to_hex()
        );
        let mut observer = bake.observer().unwrap();
        let steps = 1024;
        let mut fir = [Vec::new(), Vec::new()];
        for n in 0..steps {
            let t = n as f64 / FS;
            let y = observer
                .step(&[pulse(t), cap_area * pulse(t - 0.003)])
                .unwrap();
            fir[0].push(y[0]);
            fir[1].push(y[3]);
        }
        let mut hs = Vec::new();
        let mut errors = Vec::new();
        for multiple in [1usize, 2, 4, 8] {
            let dt = 1.0 / (FS * multiple as f64);
            let count = steps * multiple;
            let input: Vec<_> = (0..count).map(|n| pulse(n as f64 * dt)).collect();
            let aperture_input: Vec<_> = (0..count)
                .map(|n| cap_area * pulse(n as f64 * dt - 0.003))
                .collect();
            // Both source coordinates drive both p and its radial gradient.
            // The BEM producer retains all four receiver components; no source
            // column is discarded at this reference comparison seam.
            let output = cq_time_response(
                |s| {
                    let row = producer.laplace_sample(s, &[0.0])?;
                    Ok(vec![row[0], row[3], row[4], row[7]])
                },
                &[input, aperture_input],
                2,
                dt,
                (count * 2).next_power_of_two(),
                20.0,
                || false,
            )
            .unwrap();
            let latency = d.filter_latency_samples;
            let mut error = 0.0_f64;
            for c in 0..2 {
                let aligned: Vec<_> = (0..steps)
                    .map(|n| {
                        if n < latency {
                            0.0
                        } else {
                            output[c][(n - latency) * multiple]
                        }
                    })
                    .collect();
                let component_error = relative(&aligned, &fir[c]);
                error = error.max(component_error);
                record(
                    &format!(
                        "obs-fir-cq-{name}-{}",
                        if c == 0 { "p" } else { "gradient" }
                    ),
                    &inputs,
                    "cq-dt",
                    multiple,
                    component_error,
                    1e-3,
                    start.elapsed().as_secs_f64(),
                );
            }
            hs.push(dt);
            errors.push(error);
            record(
                &format!("obs-fir-cq-{name}"),
                &inputs,
                "cq-dt",
                multiple,
                error,
                1e-3,
                start.elapsed().as_secs_f64(),
            );
        }
        assert!(errors.windows(2).all(|e| e[1] < e[0]), "{name}: {errors:?}");
        assert!(errors[3] < 1e-3, "{name}: {errors:?}");
        let verdict = OrderGate { theoretical: 2.0 }
            .check(
                &format!("obs-cq-bem-{name}"),
                LadderSide::Primal,
                &RefinementLadder::new(hs, errors).unwrap(),
            )
            .unwrap();
        println!("{}", verdict.json_line(true));
    }
}

#[test]
fn fir_transfer_refusals() {
    assert!(admit_observation_fft(MAX_OBSERVATION_FFT).is_ok());
    assert!(matches!(
        admit_observation_fft(MAX_OBSERVATION_FFT + 1),
        Err(TransferError::Cap { .. })
    ));
    let mut cap_decl = declaration();
    cap_decl.fft_lengths = vec![32, 64, 128, 256];
    // This ladder's quarter, 64, must exceed L + L_w. L_w = 21 is the admission's
    // printed requirement for the 1000..3000 Hz window at 8 kHz and 1e-10. The
    // declared 64 no longer fits, so the cap card declares L = L_w, with no
    // margin. A larger ladder would put 4096 sources past the entry cap.
    cap_decl.filter_latency_samples = 21;
    cap_decl.maximum_frequency_entries = 4_194_304;
    cap_decl.sources = (0..4096)
        .map(|i| SourceId::StructuralMode(format!("SI-mode-{i}")))
        .collect();
    cap_decl.geometric_delays_s = vec![0.01; 4096];
    assert_eq!(cap_decl.admit_work().unwrap(), 4096 * 4);
    cap_decl
        .sources
        .push(SourceId::StructuralMode("cap+1".into()));
    assert!(matches!(
        cap_decl.admit_work(),
        Err(TransferError::Cap { .. })
    ));
    cap_decl = declaration();
    cap_decl.receivers = (0..64)
        .map(|i| ReceiverSpec {
            id: format!("SI-receiver-{i}"),
            position_m: [0.0, 0.0, R],
        })
        .collect();
    cap_decl.geometric_delays_s = vec![0.01; 64];
    assert_eq!(cap_decl.admit_work().unwrap(), 256);
    cap_decl.receivers.push(ReceiverSpec {
        id: "cap+1".into(),
        position_m: [0.0, 0.0, R],
    });
    assert!(matches!(
        cap_decl.admit_work(),
        Err(TransferError::Cap { .. })
    ));
    cap_decl = declaration();
    cap_decl.fft_lengths = (0..8).map(|i| 32 << i).collect();
    assert!(cap_decl.admit_work().is_ok());
    cap_decl.fft_lengths.push(8192);
    assert!(matches!(
        cap_decl.admit_work(),
        Err(TransferError::Cap { .. })
    ));
    let mut d = declaration();
    d.fft_lengths = vec![32, 64, 128, 256];
    d.filter_latency_samples = 100;
    // A latency the finest quarter (64) cannot hold, together with the window's
    // own 21, used to be found unconverged at the bake. It is now refused at
    // admission, before any producer call, and the refusal names the rung that
    // would hold it: 4 * (100 + 21 + 1) = 488, so 512.
    assert!(matches!(
        bake_observation_transfers(|_| panic!("refused before the producer"), &d, || false),
        Err(TransferError::WindowUncontained {
            declared_latency_samples: 100,
            required_latency_samples: Some(21),
            finest_fft: 256,
            required_finest_fft: Some(512),
            ..
        })
    ));
    d = declaration();
    d.fft_lengths[3] = MAX_OBSERVATION_FFT + 1;
    assert!(
        bake_observation_transfers(|_| panic!("inadmissible FFT called producer"), &d, || false)
            .is_err()
    );
    assert!(matches!(
        bake_observation_transfers(|_| panic!("cancelled producer"), &declaration(), || true),
        Err(TransferError::Cancelled)
    ));
    assert!(bake_observation_transfers(|_| Ok(vec![C64::ZERO]), &declaration(), || false).is_err());
    let surface = SpherePanels::icosphere(0.0001, 0).unwrap();
    let source = [SourceId::StructuralMode("unit SI".into())];
    let trace = vec![vec![1.0; surface.areas().len()]];
    for point in [[0.0; 3], [0.0, 0.0, 0.0001]] {
        assert!(
            BemObservation::new(
                &surface,
                medium(),
                &source,
                &trace,
                &[ReceiverSpec {
                    id: "refused".into(),
                    position_m: point
                }],
                0.0001
            )
            .is_err()
        );
    }
    let receiver = [ReceiverSpec {
        id: "explicit".into(),
        position_m: [0.0, 0.0, 0.01],
    }];
    assert!(
        BemObservation::new(
            &surface,
            medium(),
            &[SourceId::ApertureVolumeFlow("not normalized".into())],
            &trace,
            &receiver,
            0.001
        )
        .is_err()
    );
    let owner = BemObservation::new(&surface, medium(), &source, &trace, &receiver, 0.001).unwrap();
    assert!(owner.bake(&declaration(), || false).is_err());
    assert!(
        cq_time_response(
            |_| panic!("bad CQ called producer"),
            &[vec![0.0; 33]],
            1,
            1e-4,
            64,
            20.0,
            || false
        )
        .is_err()
    );
    let zero = vec![C64::ZERO; surface.areas().len()];
    let at_cap = vec![zero.as_slice(); 256];
    assert_eq!(
        laplace::solve_radiation_laplace_batch(&surface, C64::new(100.0, 200.0), medium(), &at_cap)
            .unwrap()
            .len(),
        256
    );
    let over_cap = vec![zero.as_slice(); 257];
    assert!(
        laplace::solve_radiation_laplace_batch(
            &surface,
            C64::new(100.0, 200.0),
            medium(),
            &over_cap
        )
        .is_err()
    );
    let solved = laplace::solve_radiation_laplace_batch(
        &surface,
        C64::new(100.0, 200.0),
        medium(),
        &[zero.as_slice()],
    )
    .unwrap();
    assert!(
        laplace::observe_laplace(&surface, &solved[0], &[[0.0, 0.0, 0.01]], 0.001, &[0.01])
            .is_err()
    );
}

#[test]
fn fir_transfer_bitwise_repeat() {
    let d = declaration();
    let a = analytic_bake(&d);
    let b = analytic_bake(&d);
    assert_eq!(a.declaration_hash, b.declaration_hash);
    assert_eq!(a.ladder, b.ladder);
    for (a, b) in a.kernels.iter().zip(&b.kernels) {
        assert_eq!(a.integer_delay_samples, b.integer_delay_samples);
        for (a, b) in a.taps.iter().zip(&b.taps) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
    let mut different = d.clone();
    different.filter_latency_samples += 1;
    assert_ne!(d.declaration_hash(), different.declaration_hash());
}

#[test]
fn fir_ladder_is_scale_invariant_and_rejects_unresolved_tails() {
    // G3: squared physical units may overflow/underflow while the response is
    // finite. Neither event may turn an unresolved tail into a passing gate.
    let d = declaration();
    let reference = analytic_bake(&d);
    for scale in [1e-180, 1e180] {
        let sample = |w: f64| {
            Ok(analytic_sphere(C64::new(0.0, -w), A, R, (R - A) / C)
                .into_iter()
                .map(|z| z.scale(scale))
                .collect())
        };
        let measured = bake_observation_transfers(sample, &d, || false).unwrap();
        let actual = measured.ladder.last().unwrap();
        let expected = reference.ladder.last().unwrap();
        assert!(actual.tail_energy_fraction.is_finite());
        assert!(actual.wrap_energy_fraction.is_finite());
        assert!(
            (actual.tail_energy_fraction - expected.tail_energy_fraction).abs()
                < 1e-3 * expected.tail_energy_fraction + 1e-20
        );
        // The unconverged case at both extreme scales: the coarse 32..256 ladder
        // with L = 100 is now refused at admission (see `fir_transfer_refusals`).
        // So the bake's own refusal is exercised by the unresolved Q = 1000
        // resonance from `zero_by_symmetry_components_are_judged_with_their_gradient_vector`,
        // scaled, on the admitted declaration.
        let resonant = |w: f64| {
            let mut row = analytic_sphere(C64::new(0.0, -w), A, R, (R - A) / C);
            let w0 = core::f64::consts::TAU * 500.0;
            row[1] = row[3].scale(1e-3 * w0 * w0)
                * C64::new(w0 * w0 - w * w, -w * w0 / 1000.0).recip();
            Ok::<_, helmholtz::HelmholtzError>(row.into_iter().map(|z| z.scale(scale)).collect())
        };
        assert!(matches!(
            bake_observation_transfers(resonant, &d, || false),
            Err(TransferError::NotConverged { .. })
        ));
    }
}

#[test]
fn zero_by_symmetry_components_are_judged_with_their_gradient_vector() {
    // An on-axis receiver's transverse gradient vanishes by symmetry; a real BEM
    // producer leaves roundoff there (~1e-17 of |grad p|), whose self-relative
    // tail is ~3/4 at every DFT size. Against the whole gradient vector that
    // roundoff passes, while 1e-3 of an unresolved Q=1000 resonance in the same
    // component is still refused.
    let d = declaration();
    let reference = analytic_bake(&d);
    let expected = reference.ladder.last().unwrap();
    let transverse = |extra: fn(f64, C64) -> C64| {
        move |w: f64| {
            let mut row = analytic_sphere(C64::new(0.0, -w), A, R, (R - A) / C);
            row[1] = extra(w, row[3]);
            Ok::<_, helmholtz::HelmholtzError>(row)
        }
    };
    let roundoff: fn(f64, C64) -> C64 = |w, g| phase(1.0e4 * w).scale(1e-17 * g.abs());
    let baked = bake_observation_transfers(transverse(roundoff), &d, || false).unwrap();
    let actual = baked.ladder.last().unwrap();
    assert!(
        (actual.tail_energy_fraction - expected.tail_energy_fraction).abs()
            < 1e-3 * expected.tail_energy_fraction + 1e-20
    );
    let resonance: fn(f64, C64) -> C64 = |w, g| {
        let w0 = core::f64::consts::TAU * 500.0;
        g.scale(1e-3 * w0 * w0) * C64::new(w0 * w0 - w * w, -w * w0 / 1000.0).recip()
    };
    assert!(matches!(
        bake_observation_transfers(transverse(resonance), &d, || false),
        Err(TransferError::NotConverged { .. })
    ));
}

#[test]
fn damped_boundary_and_receiver_match_the_original_real_frequency_owner() {
    let surface = SpherePanels::icosphere(0.001, 1).unwrap();
    let velocity = vec![C64::ONE; surface.areas().len()];
    let w = 4000.0;
    let point = [[0.0, 0.0, 0.1]];
    let real = helmholtz::solve_radiation(
        &surface,
        w / C,
        medium(),
        &velocity,
        helmholtz::Formulation::BurtonMiller,
    )
    .unwrap();
    let damped =
        laplace::solve_radiation_laplace_batch(&surface, C64::new(0.0, -w), medium(), &[&velocity])
            .unwrap();
    let reference =
        helmholtz::exterior_pressure_at_points(&surface, &real, medium(), &point).unwrap()[0];
    let observed =
        laplace::observe_laplace(&surface, &damped[0], &point, 0.001, &[0.0]).unwrap()[0];
    assert!((observed.pressure_pa - reference).abs() / reference.abs() < 1e-10);
    let eps = 1e-5;
    let plus = [[0.0, 0.0, 0.1 + eps]];
    let minus = [[0.0, 0.0, 0.1 - eps]];
    let derivative = (helmholtz::exterior_pressure_at_points(&surface, &real, medium(), &plus)
        .unwrap()[0]
        - helmholtz::exterior_pressure_at_points(&surface, &real, medium(), &minus).unwrap()[0])
        .scale(0.5 / eps);
    assert!((observed.gradient_pa_per_m[2] - derivative).abs() / derivative.abs() < 1e-6);
    assert!(
        laplace::solve_radiation_laplace_batch(
            &surface,
            C64::new(-1.0, 2.0),
            medium(),
            &[&velocity]
        )
        .is_err()
    );
}

#[test]
fn pressure_vessel_tracks_the_pulsating_sphere_from_both_directions() {
    // G1. Radial speed of one m/s on a spherical vessel. Compare each
    // discretization independently to the outgoing spherical wave.
    let omega = 0.2 * C / A;
    let site = [0.0, 0.0, R];
    let exact = fs_bem::exterior_observer::analytic_pulsating_sphere_transfer(
        A, site, omega, medium(),
    );
    let mut last = [f64::INFINITY; 2];
    for refinement in [1, 2] {
        let surface = SpherePanels::icosphere(A, refinement).unwrap();
        let n = surface.areas().len();
        let obs = BemObservation::new_routed(
            &surface, medium(),
            &[SourceId::StructuralMode("uniform breathing".into())],
            &[vec![1.0; n]],
            &[ReceiverSpec { id: "radial probe".into(), position_m: site }],
            0.02,
            helmholtz::PanelRule::Triangle { max_pairs: n * n },
        ).unwrap();
        let forward = obs.plain_cbie_sample(omega).unwrap()[0];
        let reverse = obs.reciprocal_pressure(0, omega).unwrap()[0];
        let errors = [forward, reverse].map(|p| (p - exact).abs() / exact.abs());
        eprintln!("sphere panels {n}, relative errors {errors:?}");
        assert!(errors.iter().zip(last).all(|(&e, old)| e < old));
        assert!(obs.reciprocal_pressure(1, omega).is_err());
        last = errors;
    }
    assert!(last.into_iter().all(|e| e < 0.03));
}

#[test]
fn baffled_patch_has_a_forward_half_space_and_coherent_image_sum() {
    // G1. One vibrating facet of an otherwise rigid housing. A second
    // forward path one half wavelength longer returns in antiphase.
    let s = SpherePanels::icosphere(A, 0).unwrap();
    let p = s.centroids()[0];
    let n = s.normals()[0];
    let site = |r: f64| std::array::from_fn(|i| p[i] + r * n[i]);
    let mut velocity = vec![0.0; s.areas().len()];
    velocity[0] = -0.2;
    let omega = std::f64::consts::PI * C;
    let pressure = |sites: &[[f64; 3]]| {
        helmholtz::locally_baffled_pressure(&s, medium(), &velocity, sites, omega)
    };
    let expected = C64::new(0., RHO * C * s.areas()[0] * velocity[0] / 2.);
    assert!((pressure(&[site(1.)]).unwrap() - expected).abs() < 1e-13);
    assert!((pressure(&[site(1.), site(2.)]).unwrap() - expected.scale(0.5)).abs() < 1e-13);
    assert_eq!(pressure(&[site(-1.)]).unwrap(), C64::ZERO);
    assert!(pressure(&[p]).is_err());
    assert!(pressure(&[[f64::NAN; 3]]).is_err());
}

#[test]
fn routed_observation_matches_both_loading_formulations_and_keeps_legacy_cq_separate() {
    use fs_bem::helmholtz::{Formulation, PanelRule};
    use fs_bem::radiation_policy::GeometryPolicy;
    // The upper point has only 4.45 panels per wavelength on level 1.
    // Resolve it before testing the change of operator (minimum six).
    let surface = SpherePanels::icosphere(0.1, 2).unwrap();
    let n = surface.areas().len();
    let source = vec![
        SourceId::StructuralMode("signed dipole".into()),
        SourceId::StructuralMode("tangential mode with zero normal trace".into()),
    ];
    let traces = vec![
        surface.normals().iter().map(|normal| normal[2]).collect::<Vec<_>>(),
        vec![0.0; n],
    ];
    let receiver = vec![ReceiverSpec {
        id: "finite receiver".into(),
        position_m: [0.3, -0.2, 0.7],
    }];
    let rule = PanelRule::Triangle { max_pairs: n * n };
    let owner = BemObservation::new_routed(
        &surface, medium(), &source, &traces, &receiver, 0.001, rule,
    ).unwrap();
    let policy = GeometryPolicy::new(&surface).unwrap();
    for (factor, expected) in [(0.5, Formulation::PlainCbie), (1.05, Formulation::BurtonMiller)] {
        let k = factor * policy.plain_cbie_limit();
        let omega = k * C;
        let k = omega / C;
        assert_eq!(policy.formulation(k).unwrap(), expected);
        let fields: Vec<Vec<_>> = traces.iter()
            .map(|row| row.iter().copied().map(C64::from_re).collect()).collect();
        let refs: Vec<_> = fields.iter().map(Vec::as_slice).collect();
        let solved = helmholtz::solve_radiation_batch_with_rule(
            &surface, k, medium(), &refs, expected, rule,
        ).unwrap();
        let mut direct = Vec::new();
        for solution in &solved {
            for field in laplace::observe_frequency(
                &surface, solution, &[receiver[0].position_m], 0.001,
            ).unwrap() {
                direct.push(field.pressure_pa);
                direct.extend(field.gradient_pa_per_m);
            }
        }
        let actual = owner.frequency_sample(omega).unwrap();
        assert_eq!(actual, direct);
        if expected == Formulation::PlainCbie {
            assert_eq!(owner.plain_cbie_sample(omega).unwrap(), direct);
            assert_eq!(owner.reciprocal_pressure(0, omega).unwrap()[1], C64::ZERO);
        } else {
            assert!(owner.plain_cbie_sample(omega).is_err());
            assert!(owner.reciprocal_pressure(0, omega).is_err());
        }
        assert!(actual[..4].iter().any(|z| z.abs() > 0.0));
        assert!(actual[4..].iter().all(|z| z.abs() == 0.0));
    }
    assert!(owner.laplace_sample(C64::new(1.0, 2.0), &[0.0]).is_err());
    // A routed zero normal trace remains a column, without changing legacy admission.
    assert!(BemObservation::new(
        &surface, medium(), &source, &traces, &receiver, 0.001,
    ).is_err());
    let legacy = BemObservation::new(
        &surface, medium(), &source[..1], &traces[..1], &receiver, 0.001,
    ).unwrap();
    let routed = BemObservation::new_routed(
        &surface, medium(), &source[..1], &traces[..1], &receiver, 0.001, rule,
    ).unwrap();
    let centroid = BemObservation::new_routed(
        &surface, medium(), &source[..1], &traces[..1], &receiver, 0.001, PanelRule::Centroid,
    ).unwrap();
    assert_ne!(legacy.operator_hash(), routed.operator_hash());
    assert_ne!(centroid.operator_hash(), routed.operator_hash());
    assert_ne!(legacy.operator_hash(), centroid.operator_hash());
    let w = 100.0;
    let velocity: Vec<_> = traces[0].iter().copied().map(C64::from_re).collect();
    let solution = helmholtz::solve_radiation(
        &surface, w / C, medium(), &velocity, Formulation::BurtonMiller,
    ).unwrap();
    let direct = laplace::observe_frequency(
        &surface, &solution, &[receiver[0].position_m], 0.001,
    ).unwrap();
    let expected = vec![direct[0].pressure_pa, direct[0].gradient_pa_per_m[0],
        direct[0].gradient_pa_per_m[1], direct[0].gradient_pa_per_m[2]];
    assert_eq!(legacy.frequency_sample(w).unwrap(), expected);
    assert!(legacy.plain_cbie_sample(w).is_err());
    assert!(legacy.reciprocal_pressure(0, w).is_err());
    assert!(legacy.laplace_sample(C64::new(1.0, 2.0), &[0.0]).is_ok());
}

#[test]
fn ruled_burton_miller_observation_is_one_operator_across_the_routed_switch() {
    use fs_bem::helmholtz::{Formulation, PanelRule};
    use fs_bem::radiation_policy::GeometryPolicy;
    // Resolve the switch on both sides. Level 1 has 4.67 panels per
    // wavelength here and must be refused before either solve.
    let surface = SpherePanels::icosphere(0.1, 2).unwrap();
    let n = surface.areas().len();
    let source = vec![
        SourceId::StructuralMode("signed dipole".into()),
        SourceId::StructuralMode("tangential mode with zero normal trace".into()),
    ];
    let traces = vec![
        surface
            .normals()
            .iter()
            .map(|normal| normal[2])
            .collect::<Vec<_>>(),
        vec![0.0; n],
    ];
    let receiver = vec![ReceiverSpec {
        id: "finite receiver".into(),
        position_m: [0.3, -0.2, 0.7],
    }];
    let rule = PanelRule::Triangle { max_pairs: n * n };
    let ruled = BemObservation::new_ruled_burton_miller(
        &surface,
        medium(),
        &source,
        &traces,
        &receiver,
        0.001,
        rule,
    )
    .unwrap();
    let routed =
        BemObservation::new_routed(&surface, medium(), &source, &traces, &receiver, 0.001, rule)
            .unwrap();
    let limit = GeometryPolicy::new(&surface).unwrap().plain_cbie_limit();
    // Below the bound, where the routed owner is plain CBIE, this one is ruled Burton-Miller.
    let omega = 0.5 * limit * C;
    let fields: Vec<Vec<_>> = traces
        .iter()
        .map(|row| row.iter().copied().map(C64::from_re).collect())
        .collect();
    let refs: Vec<_> = fields.iter().map(Vec::as_slice).collect();
    let solved = helmholtz::solve_radiation_batch_with_rule(
        &surface,
        omega / C,
        medium(),
        &refs,
        Formulation::BurtonMiller,
        rule,
    )
    .unwrap();
    let mut direct = Vec::new();
    for solution in &solved {
        for field in
            laplace::observe_frequency(&surface, solution, &[receiver[0].position_m], 0.001)
                .unwrap()
        {
            direct.push(field.pressure_pa);
            direct.extend(field.gradient_pa_per_m);
        }
    }
    let actual = ruled.frequency_sample(omega).unwrap();
    assert_eq!(actual, direct);
    assert!(ruled.plain_cbie_sample(omega).is_err());
    assert!(ruled.reciprocal_pressure(0, omega).is_err());
    assert!(actual[4..].iter().all(|z| z.abs() == 0.0));
    // Isolate the one-sided limits of the two operators. A finite sweep
    // also measures the continuous phase change out to the receiver.
    // Leave room for the multiply/divide by c to round on either side.
    let dw = 64.0 * f64::EPSILON;
    let below = limit * (1.0 - dw) * C;
    let above = limit * (1.0 + dw) * C;
    let policy = GeometryPolicy::new(&surface).unwrap();
    assert_eq!(policy.formulation(below / C).unwrap(), Formulation::PlainCbie);
    assert_eq!(policy.formulation(above / C).unwrap(), Formulation::BurtonMiller);
    let jump = |owner: &BemObservation<'_>| {
        let below = owner.frequency_sample(below).unwrap();
        let above = owner.frequency_sample(above).unwrap();
        (below[0] - above[0]).abs() / above[0].abs()
    };
    let (ruled_jump, routed_jump) = (jump(&ruled), jump(&routed));
    assert!(ruled_jump < 1e-6, "ruled {ruled_jump}");
    assert!(
        routed_jump > 1e3 * ruled_jump.max(1e-9),
        "routed {routed_jump}"
    );
    assert!(ruled.laplace_sample(C64::new(1.0, 2.0), &[0.0]).is_err());
    let one = |rule| {
        BemObservation::new_ruled_burton_miller(
            &surface,
            medium(),
            &source[..1],
            &traces[..1],
            &receiver,
            0.001,
            rule,
        )
    };
    let legacy = BemObservation::new(
        &surface,
        medium(),
        &source[..1],
        &traces[..1],
        &receiver,
        0.001,
    )
    .unwrap();
    let routed = BemObservation::new_routed(
        &surface,
        medium(),
        &source[..1],
        &traces[..1],
        &receiver,
        0.001,
        rule,
    )
    .unwrap();
    let hash = one(rule).unwrap().operator_hash();
    assert_ne!(hash, legacy.operator_hash());
    assert_ne!(hash, routed.operator_hash());
    assert_ne!(
        hash,
        one(PanelRule::TriangleNear { max_pairs: n * n })
            .unwrap()
            .operator_hash()
    );
    for empty in [
        PanelRule::Centroid,
        PanelRule::Triangle { max_pairs: 0 },
        PanelRule::TriangleNear { max_pairs: 0 },
    ] {
        assert!(one(empty).is_err());
    }
}

/// Admission (MagentaBadger 12871). The declared C4 window alone must fit its
/// latency and the finest rung's quarter at the declared rate. Row 10's card
/// (120..400 Hz, 1e-10) needs 930 samples at 48 kHz, which is 19.375 ms. The
/// same time is 155 samples at 8 kHz. The latency stays in samples, and the
/// check is rate-aware.
#[test]
fn the_declared_window_must_fit_its_latency_and_finest_rung_at_its_rate() {
    let card = |fs_hz: f64, latency: usize, fft_lengths: Vec<usize>| TransferDeclaration {
        fs_hz,
        pass_band_upper_hz: 120.0,
        taper_stop_hz: 400.0,
        filter_latency_samples: latency,
        fft_lengths,
        ..declaration()
    };
    let ladder = || vec![1024, 2048, 4096, 8192];
    // Row 10's card at 48 kHz refuses at compile and prints what it needs.
    let row10 = card(48_000.0, 256, ladder()).admit_work().unwrap_err();
    let TransferError::WindowUncontained {
        declared_latency_samples,
        required_latency_samples,
        required_latency_s,
        finest_fft,
        required_finest_fft,
        pre_arrival_bound,
    } = row10.clone()
    else {
        panic!("{row10:?}")
    };
    assert_eq!(
        (declared_latency_samples, required_latency_samples, finest_fft, required_finest_fft),
        (256, Some(930), 8192, Some(8192))
    );
    assert_eq!(required_latency_s, Some(930.0 / 48_000.0));
    assert!(pre_arrival_bound > 1e-10, "{pre_arrival_bound}");
    let printed = row10.to_string();
    assert!(
        printed.contains("required_latency_samples: Some(930)") && printed.contains("0.019375"),
        "{printed}"
    );
    // The same window at 8 kHz admits: 256 samples are 32 ms there.
    card(8_000.0, 256, ladder()).admit_work().unwrap();
    // The exact boundary: L_w admits, and L_w - 1 refuses and names L_w.
    card(48_000.0, 930, ladder()).admit_work().unwrap();
    assert!(matches!(
        card(48_000.0, 929, ladder()).admit_work(),
        Err(TransferError::WindowUncontained { required_latency_samples: Some(930), .. })
    ));
    // The rung clause alone. The tail sums from index n/4, so it needs
    // L + L_w < n/4: 1117 + 930 = 2047 admits at 8192, and 1118 refuses and
    // names 16384.
    card(48_000.0, 1117, ladder()).admit_work().unwrap();
    assert!(matches!(
        card(48_000.0, 1118, ladder()).admit_work(),
        Err(TransferError::WindowUncontained {
            declared_latency_samples: 1118,
            required_latency_samples: Some(930),
            finest_fft: 8192,
            required_finest_fft: Some(16384),
            ..
        })
    ));
    // An admissible latency on a ladder whose finest quarter, 512, is short of
    // L + L_w = 1860.
    assert!(matches!(
        card(48_000.0, 930, vec![256, 512, 1024, 2048]).admit_work(),
        Err(TransferError::WindowUncontained {
            required_latency_samples: Some(930),
            finest_fft: 2048,
            required_finest_fft: Some(8192),
            ..
        })
    ));
}

#[test]
fn a_refused_bake_prints_the_latency_and_rung_its_own_kernel_needs() {
    // The window alone needs L_w = 21 here (`fir_transfer_refusals`). The
    // sphere's own high-pass adds pre-arrival energy, so at L = 21 the
    // declaration admits and the bake refuses. From its finest kernel alone,
    // the refusal derives the latency and rung that kernel needs. Re-declared
    // there, the bake passes; one sample under, it is refused again.
    let declared = |latency: usize, finest: usize| TransferDeclaration {
        filter_latency_samples: latency,
        fft_lengths: (0..4).map(|i| finest >> (3 - i)).collect(),
        ..declaration()
    };
    let bake = |d: &TransferDeclaration| {
        bake_observation_transfers(
            |w| Ok(analytic_sphere(C64::new(0.0, -w), A, R, (R - A) / C)),
            d,
            || false,
        )
    };
    let at_window = declared(21, 256);
    at_window.admit_work().unwrap();
    let refusal = bake(&at_window).unwrap_err();
    println!("{refusal}");
    let TransferError::NotConverged {
        tail,
        pre_arrival,
        causal_past_quarter,
        kernel_latency_samples,
        required_latency_samples,
        required_finest_fft,
        ..
    } = refusal.clone()
    else {
        panic!("{refusal}")
    };
    // The refusal is the pre-arrival side. Per quantity the split is the tail
    // exactly; across quantities the worst of each brackets it. Slack: two
    // 256-term sums taken in different orders.
    let rounding = 1.0 + 4.0 * 256.0 * f64::EPSILON;
    assert!(pre_arrival > 1e-10 && causal_past_quarter <= 1e-10, "{refusal}");
    assert!(
        pre_arrival <= tail * rounding && tail <= (pre_arrival + causal_past_quarter) * rounding,
        "{refusal}"
    );
    assert_eq!(
        (kernel_latency_samples, required_latency_samples, required_finest_fft),
        (26, Some(26), Some(256)),
        "{refusal}"
    );
    assert!(
        refusal.to_string().contains("required_latency_samples: Some(26)"),
        "{refusal}"
    );
    // Re-declared at what it printed, the bake passes.
    let (latency, finest) = (26, 256);
    let baked = bake(&declared(latency, finest)).unwrap();
    println!("re-declared at L {latency}, finest {finest}: {:?}", baked.ladder.last());
    // One sample under still holds the window's 21 and admits; the bake refuses.
    let under = declared(latency - 1, finest);
    under.admit_work().unwrap();
    assert!(
        matches!(bake(&under), Err(TransferError::NotConverged { .. })),
        "L {} baked",
        latency - 1
    );
}
