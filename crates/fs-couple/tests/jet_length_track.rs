//! The jet-length track (`GestureTarget::JetLength`, MB 23643) on the committed D4 flute card at the
//! coarse forced-jet row with the Bickley base and the Fletcher swing limit, cut to 1024 output
//! samples of its opening ramp. A track held at the flue row's cut-up renders the card's bits; a
//! moving track moves the jet, the swing limit's lip and the sidecar's rate; a wall-cut window (the
//! D5 whistle's), the island's chain and a zero length refuse it by name.

use fs_couple::flue_loop::JET_LENGTH_NEEDS_LIP_JET;
use fs_couple::flue_loop::network::performance::file::FlueFilePerformance;
use fs_couple::pcm_wav::observation::PressureRenderer;
use fs_exec::CancelGate;
use fs_scenario::gesture::{GestureEvent, GestureSchedule, GestureTarget, GestureTrack, GestureValue};

const FLUTE: &str =
    include_str!("../../../data/instruments/descriptions/flute/flute-d4.performance");
const WHISTLE: &str =
    include_str!("../../../data/instruments/descriptions/tin-whistle/tin-whistle-d5.performance");
const JET: &str = "jet 90 1e-6 3 0\n";
const ROWS: &str =
    "jet_response forced-bickley 0.25 40\njet_spreading bickley\njet_swing_limit fletcher-1976\n";
const OUTPUT: &str = "output 120000 5 1000000\n";
const SHORT: &str = "output 1024 5 1000000\n";

/// `text` cut to 1024 output samples, `rows` after its jet row, and its gesture's opening pressure
/// ramp with `lip` beside it.
fn card(text: &str, rows: &str, lip: Option<GestureTrack>) -> String {
    assert_eq!(text.matches(JET).count(), 1, "the jet row changed; update this test");
    assert_eq!(text.matches(OUTPUT).count(), 1, "the output row changed; update this test");
    let (head, gesture) = text.split_once("\ngesture\n").expect("a gesture section");
    let schedule = GestureSchedule::from_canonical_bytes(gesture.as_bytes()).expect("canonical");
    let mut blow = schedule.tracks()[0].clone();
    assert_eq!(blow.target, GestureTarget::BlowingPressure);
    blow.events.truncate(1);
    let tracks = core::iter::once(blow).chain(lip).collect();
    let schedule = GestureSchedule::try_new(schedule.control_rate_hz, tracks).unwrap();
    let head = head.replace(OUTPUT, SHORT).replace(JET, &format!("{JET}{rows}"));
    format!("{head}\ngesture\n{}", String::from_utf8(schedule.to_canonical_bytes()).unwrap())
}

fn parse(text: &str) -> Result<FlueFilePerformance, String> {
    FlueFilePerformance::from_bytes(text.as_bytes(), 256, &CancelGate::new_clock_free())
        .map_err(|e| format!("{e:?}"))
}

fn lip(initial: f64, events: Vec<GestureEvent>) -> GestureTrack {
    GestureTrack { id: "lip".into(), target: GestureTarget::JetLength,
        initial: GestureValue::LengthM(initial), events }
}

fn render(file: FlueFilePerformance) -> Vec<u64> {
    let mut pressure = vec![0.0; file.info().samples as usize];
    let mut renderer = file.into_renderer();
    for part in pressure.chunks_mut(256) {
        renderer.block(part).unwrap();
    }
    assert!(pressure.iter().all(|p| p.is_finite()));
    pressure.iter().map(|p| p.to_bits()).collect()
}

// G3 tests source history and acoustic work, not window convergence.
// Keep the D4 geometry, propagation and losses. Use the four-cell rung
// for the repeated cold window solves on both sides of each comparison.
fn lip_card(track: Option<GestureTrack>) -> String {
    let text = FLUTE.replace("window embouchure 16 ", "window embouchure 4 ");
    card(&text, ROWS, track)
}

#[test]
fn g3_declared_domain_preserves_the_prefix_when_a_later_note_extends_the_jet() {
    let d = |track| lip_card(track).replace("\ncontrols ", "\njet_length_domain 0.0075 0.008\ncontrols ");
    let held = render(parse(&d(None)).unwrap());
    let travel = |length| lip(0.0075, vec![GestureEvent {
        time_s: 0.01, transition_s: 0.004, value: GestureValue::LengthM(length),
    }]);
    let moving = render(parse(&d(Some(travel(0.008)))).unwrap());
    assert!(held[..480].iter().any(|&x| f64::from_bits(x).abs() > 0.0));
    assert_eq!(held[..480], moving[..480]);
    assert_ne!(held[480..], moving[480..]);
    assert!(parse(&d(Some(travel(0.0081)))).err().unwrap().contains("outside the prepared domain"));
    assert!(parse(&d(None).replace("0.0075 0.008", "0.0076 0.008")).is_err());
}

#[test]
fn g3_free_sheet_width_drives_the_cut_without_resizing_the_window() {
    let width = |target| GestureTrack {
        id: "span".into(), target: GestureTarget::JetWidth, initial: GestureValue::LengthM(0.00618),
        events: vec![GestureEvent { time_s: 0.008, transition_s: 0.004, value: GestureValue::LengthM(target) }],
    };
    let plain = parse(&lip_card(None)).unwrap();
    let mouth = plain.geometry().mouth_area_m2();
    let expected = render(plain);
    let held = parse(&lip_card(Some(width(0.00618)))).unwrap();
    assert_eq!(render(held), expected);
    let moving = parse(&lip_card(Some(width(0.0044)))).unwrap();
    assert_eq!(moving.renderer().jet_width_span_m(), Some((0.0044, 0.00618)));
    let mut renderer = moving.into_renderer();
    let mut samples = vec![0.0; expected.len()];
    for block in samples.chunks_mut(113) { renderer.block(block).unwrap(); }
    assert_eq!(renderer.voice().jet_width_m(), 0.0044);
    assert_eq!(renderer.voice().jet_forcing_area_m2(), mouth);
    let blocks = renderer.voice().diagnostics();
    assert!(blocks.iter().any(|d| d.source_work_j.abs() > 0.0));
    for d in blocks {
        let scale = d.source_work_j.abs() + d.pipe_work_j.abs() + d.stored_delta_j.abs()
            + d.radiation_loss_j + d.numerical_dissipation_j + d.separation_loss_j
            + d.joint_mouth_work_j.abs();
        assert!(d.ledger_defect_j.abs() <= 2e-12 * scale + 1e-30, "{d:?}");
    }
    let actual: Vec<_> = samples.into_iter().map(f64::to_bits).collect();
    assert_eq!(actual[..384], expected[..384]);
    assert_ne!(actual[384..], expected[384..]);
    assert!(parse(&lip_card(Some(width(0.0)))).is_err());
    assert!(parse(&card(WHISTLE, ROWS, Some(width(0.0044)))).is_err());
}

#[test]
fn g3_elliptical_edge_preserves_the_flat_limit_and_moves_the_split() {
    let angle = 39_f64.to_radians();
    let curved = |drive: &str| {
        let text = lip_card(None).replace("jet_spreading bickley",
            &format!("momentum_drive {drive}\njet_spreading bickley"))
            .replace("jet_limits ", "jet_cut_width station\njet_limits ");
        let edge = |theta| text.replace("\ncontrols ", &format!("\njet_edge ellipse {theta}\ncontrols "));
        assert!(parse(&edge(-0.1)).is_err());
        let flat = render(parse(&text).unwrap());
        assert_eq!(render(parse(&edge(0.0)).unwrap()), flat);
        let mut renderer = parse(&edge(angle)).unwrap().into_renderer();
        assert_eq!(renderer.voice().elliptical_jet_edge(), Some(([0.010, 0.012], angle)));
        assert_eq!(renderer.voice().bickley_momentum_drive().is_some(), drive == "bickley-profile");
        let mut samples = vec![0.0; flat.len()];
        for part in samples.chunks_mut(113) { renderer.block(part).unwrap(); }
        let actual: Vec<_> = samples.into_iter().map(f64::to_bits).collect();
        assert_ne!(actual, flat);
        assert_eq!(actual, render(parse(&edge(angle)).unwrap()));
        for d in renderer.voice().diagnostics() {
            let scale = d.source_work_j.abs() + d.pipe_work_j.abs() + d.stored_delta_j.abs()
                + d.radiation_loss_j + d.numerical_dissipation_j + d.separation_loss_j
                + d.joint_mouth_work_j.abs();
            assert!(d.ledger_defect_j.abs() <= 2e-12 * scale + 1e-30, "{d:?}");
        }
        actual
    };
    assert_ne!(curved("1"), curved("bickley-profile"));
}

#[test]
fn g3_acoustic_feedback_changes_the_jet_independent_of_audio_blocks() {
    let original = lip_card(None);
    let feedback = |length| original.replace("\ncontrols ", &format!("\njet_feedback acoustic {length}\ncontrols "));
    let plain = parse(&original).unwrap();
    assert_eq!(plain.renderer().voice().jet_feedback_path(), None);
    let expected = render(plain);
    let card = feedback(0.5);
    let mut renderer = parse(&card).unwrap().into_renderer();
    let (path, samples) = renderer.voice().jet_feedback_path().unwrap();
    assert_eq!(path, 0.5);
    // A one-metre round trip in air at the D4 card's 288 kHz mechanics.
    assert!((800..900).contains(&samples));
    let mut output = vec![0.0; expected.len()];
    for block in output.chunks_mut(113) { renderer.block(block).unwrap(); }
    let actual: Vec<_> = output.into_iter().map(f64::to_bits).collect();
    assert_ne!(actual, expected);
    assert_eq!(actual, render(parse(&card).unwrap()));
    for invalid in [0.0, 0.00001, 1000.0] {
        assert!(parse(&feedback(invalid)).is_err());
    }
}

#[test]
fn g3_height_moves_the_free_sheet_and_preserves_earlier_flow() {
    let height = |value| GestureTrack {
        id: "slit".into(), target: GestureTarget::JetHeight, initial: GestureValue::LengthM(0.00113),
        events: vec![GestureEvent { time_s: 0.008, transition_s: 0.004, value: GestureValue::LengthM(value) }],
    };
    let sheet = |track| lip_card(track).replace("\ncontrols ",
        "\njet_length_domain 0.0075 0.0075\njet_height_min 0.0008\ncontrols ");
    let baseline = parse(&sheet(None)).unwrap();
    let mouth = baseline.geometry().mouth_area_m2();
    let initial = baseline.renderer().voice().cut_half_width_m();
    let expected = render(baseline);
    assert_eq!(render(parse(&sheet(Some(height(0.00113)))).unwrap()), expected);
    let moving = sheet(Some(height(0.0008)));
    let mut renderer = parse(&moving).unwrap().into_renderer();
    let mut samples = vec![0.0; expected.len()];
    for block in samples.chunks_mut(113) { renderer.block(block).unwrap(); }
    let voice = renderer.voice();
    assert_eq!(voice.jet_height_m(), 0.0008);
    assert_eq!(voice.jet_length_m(), 0.0075);
    assert_eq!(voice.jet_forcing_area_m2(), mouth);
    assert_eq!(voice.forced_jet().unwrap().half_width_m(), 0.75 * 0.0008);
    assert!(voice.cut_half_width_m() < initial);
    for d in voice.diagnostics() {
        let scale = d.source_work_j.abs() + d.pipe_work_j.abs() + d.stored_delta_j.abs()
            + d.radiation_loss_j + d.numerical_dissipation_j + d.separation_loss_j
            + d.joint_mouth_work_j.abs();
        assert!(d.ledger_defect_j.abs() <= 2e-12 * scale + 1e-30, "{d:?}");
    }
    let actual: Vec<_> = samples.into_iter().map(f64::to_bits).collect();
    assert_eq!(actual, render(parse(&moving).unwrap()));
    assert_eq!(actual[..384], expected[..384]);
    assert_ne!(actual[384..], expected[384..]);
    assert!(parse(&lip_card(Some(height(0.0008)))).is_err());
    assert!(parse(&sheet(Some(height(0.0007)))).is_err());
    assert!(parse(&sheet(Some(height(0.0012)))).is_err());
    assert!(parse(&moving.replace("jet_height_min 0.0008", "jet_height_min 0")).is_err());
}

// G1 (.20.19). Isolate the pressure sensitivity of the jet from the bore,
// tanh cut, limiter and microphone. One step integration per fingering.
#[test]
#[ignore = "four production-resolution forced jets, run separately"]
fn g1_pf661_jet_pressure_phase() {
    use fs_couple::flue_loop::forced_jet::{
        ForcedJetKernel, JetExit, JetExitLaw, JetSpreadingLaw, PRODUCTION_SPEC,
    };
    // PF-661 gas mixture at 299.30 K, 101325 Pa, per the gas-pack render.
    let rho = 1.1761944522645855;
    let nu = 1.799377759475989e-5 / rho;
    let dt = 1.0 / 288_000.0;
    for (note, hz, pressure, height, length) in [
        ("D4", 293.665, 332.0_f64, 0.00113, 0.00750),
        ("G4", 391.995, 438.0, 0.00098, 0.00625),
        ("A4", 440.0, 478.0, 0.00098, 0.00657),
        ("A5", 880.0, 628.0, 0.00098, 0.00521),
    ] {
        let speed = (2.0 * pressure / rho).sqrt();
        let jet = ForcedJetKernel::new_with_spreading(PRODUCTION_SPEC, JetExitLaw::Kutta,
            JetSpreadingLaw::Bickley, JetExit::UNIFORM, height, length, nu, speed, 1.0, 65536, dt).unwrap();
        let omega = std::f64::consts::TAU * hz;
        for ratio in [0.9_f64, 1.0, 1.1] {
            let bulk = speed * ratio.sqrt();
            let scale = jet.half_width_m() / bulk;
            let response = jet.step_response().transfer(omega * scale).unwrap();
            // Drive both quadratures from before the oldest contributing interval
            // and read displacement at t=0. No phase fitting or FFT bin rounding.
            let [re, im] = [0.0, -std::f64::consts::FRAC_PI_2].map(|shift| {
                let mut run = jet.clone();
                let steps = (jet.step_response().window() * scale / dt).ceil() as usize + 1;
                let mut eta = 0.0;
                for k in (0..=steps).rev() {
                    let velocity = (shift - omega * dt * k as f64).cos();
                    let (known, weight) = run.prepare(bulk).unwrap().unwrap();
                    eta = known + weight * velocity;
                    run.push(velocity);
                }
                eta / scale
            });
            let error = (re - response.re).hypot(im - response.im) / response.re.hypot(response.im);
            eprintln!("{note} {ratio} P: sampled {:.6} deg, integral {:.6} deg, relative error {error:e}",
                im.atan2(re).to_degrees(), response.im.atan2(response.re).to_degrees());
            assert!(error < 1e-4, "{note} at {ratio} P: {error:e}");
        }
    }
}

#[test]
fn a_track_held_at_the_flue_rows_cut_up_renders_the_cards_bits() {
    let plain = parse(&card(FLUTE, ROWS, None)).expect("parses");
    let cut_up = plain.geometry().cut_up_m;
    assert!(!plain.renderer().voice().jet_length_admitted());
    assert_eq!(plain.renderer().voice().forced_jet().unwrap().jet_length_span_m(), None);
    let held = parse(&card(FLUTE, ROWS, Some(lip(cut_up, vec![])))).expect("parses");
    assert!(held.renderer().voice().jet_length_admitted());
    assert_eq!(held.renderer().voice().forced_jet().unwrap().jet_length_span_m(), Some((cut_up, cut_up)));
    assert_eq!(held.renderer().jet_length_rate_m_s(), Some(0.0));
    let expected = render(plain);
    assert!(expected.iter().any(|p| f64::from_bits(*p) != 0.0));
    assert_eq!(render(held), expected);
}

#[test]
fn a_moving_track_moves_the_jet_and_the_swing_limits_lip() {
    let plain = parse(&card(FLUTE, ROWS, None)).expect("parses");
    let cut_up = plain.geometry().cut_up_m;
    let short = cut_up - 5e-4;
    // From the cut-up to 0.5 mm shorter over 10 ms from 5 ms on, then held.
    let moving = parse(&card(FLUTE, ROWS, Some(lip(cut_up, vec![GestureEvent {
        time_s: 5e-3, transition_s: 1e-2, value: GestureValue::LengthM(short) }])))).expect("parses");
    {
        let voice = moving.renderer().voice();
        let kernel = voice.forced_jet().unwrap();
        assert_eq!(kernel.jet_length_span_m(), Some((short, cut_up)));
        assert_eq!(kernel.jet_length_m(), cut_up, "read at the cut-up, inside the span");
        let limit = voice.jet_swing_limit().expect("limit");
        assert_eq!(limit.cut_up_m(), cut_up);
        let rate = moving.renderer().jet_length_rate_m_s().unwrap();
        assert!((rate - 5e-4 / 1e-2).abs() < 1e-9, "{rate:e}");
    }
    let mut pressure = vec![0.0; moving.info().samples as usize];
    let mut renderer = moving.into_renderer();
    for part in pressure.chunks_mut(256) {
        renderer.block(part).unwrap();
    }
    let voice = renderer.voice();
    let kernel = voice.forced_jet().unwrap();
    assert_eq!(kernel.jet_length_m(), short);
    let (beta, _) = kernel.station_spread().unwrap();
    let limit = voice.jet_swing_limit().unwrap();
    assert_eq!(limit.cut_up_m(), short);
    assert_eq!(limit.spread_width_m(), beta * kernel.half_width_m());
    assert!(pressure.iter().all(|p| p.is_finite()));
    let moved: Vec<u64> = pressure.iter().map(|p| p.to_bits()).collect();
    assert_ne!(moved, render(plain), "the jet length must reach the microphone");
}

#[test]
fn a_length_track_is_refused_by_name_off_the_forced_jet_on_an_embouchure() {
    for (text, rows, length, refusal) in [
        (WHISTLE, "", 0.0053, JET_LENGTH_NEEDS_LIP_JET),
        (FLUTE, "", 0.0075, "a jet-length track is refused by the island's convection chain"),
        (FLUTE, ROWS, 0.0, "jet length must be finite and positive"),
    ] {
        match parse(&card(text, rows, Some(lip(length, vec![])))) {
            Ok(_) => panic!("accepted a jet-length track: {refusal}"),
            Err(got) => assert!(got.contains(refusal), "refused as `{got}`, expected `{refusal}`"),
        }
    }
}
