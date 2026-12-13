//! The aperture flow tap observes and never acts (bead
//! `frankensim-irp-v5-instrument-realism-pexfp.104`, H4 test 1): the committed
//! published-Boehm flute D4 performance renders bit-identically with and without
//! it, and the tap holds one finite outward volume flow per observed opening per
//! mechanical frame, in the order its header names them. The labium variant
//! appends the jet displacement and offset to every frame and changes neither
//! the render nor the flows.
use fs_couple::flue_loop::network::performance::aperture_flows::{
    APERTURE_FLOWS_LABIUM_SCHEMA, APERTURE_FLOWS_SCHEMA,
};
use fs_couple::flue_loop::network::performance::file::FlueFilePerformance;
use fs_couple::pcm_wav::observation::PressureRenderer;
use fs_exec::CancelGate;
use std::io::Write;
use std::sync::{Arc, Mutex};

/// 50 ms at the 48 kHz observation clock.
const OUTPUT_SAMPLES: usize = 2400;
const BLOCK: usize = 480;

#[derive(Clone, Default)]
struct Shared(Arc<Mutex<Vec<u8>>>);
impl Write for Shared {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.lock().expect("sink").extend_from_slice(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

struct Run {
    pressure: Vec<f64>,
    frames: Option<u64>,
    outlets: usize,
    mouth: bool,
    ratio: usize,
}

fn render(tap: Option<(Shared, bool)>) -> Run {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../data/instruments/descriptions/flute/flute-d4.performance");
    let bytes = std::fs::read(path).expect("committed flute D4 performance");
    let mut p = FlueFilePerformance::from_bytes(&bytes, 512, &CancelGate::new())
        .expect("flute D4 admits")
        .into_renderer();
    let tapped = tap.is_some();
    if let Some((sink, labium)) = tap {
        p = if labium {
            p.with_aperture_flow_and_labium_tap(Box::new(sink))
        } else {
            p.with_aperture_flow_tap(Box::new(sink))
        }
        .expect("tap attaches");
    }
    let mut pressure = vec![0.0; OUTPUT_SAMPLES];
    for chunk in pressure.chunks_mut(BLOCK) {
        p.block(chunk).expect("flute renders");
    }
    if tapped {
        p.flush_aperture_flow_tap().expect("tap flushes");
    }
    Run {
        pressure,
        frames: p.aperture_flow_frames(),
        outlets: p.outlet_nodes().len(),
        mouth: p.mouth_radiation().is_some(),
        ratio: p.mechanics_per_output(),
    }
}

#[test]
fn aperture_flow_tap_leaves_the_flute_render_bit_identical() {
    let plain = render(None);
    assert_eq!(plain.frames, None);
    assert!(
        plain.pressure.iter().any(|&p| p != 0.0),
        "the window is not silent"
    );

    let sink = Shared::default();
    let tapped = render(Some((sink.clone(), false)));
    let identical = plain
        .pressure
        .iter()
        .zip(&tapped.pressure)
        .all(|(a, b)| a.to_bits() == b.to_bits());
    assert!(identical, "the tap changed the microphone pressure");

    let bytes = sink.0.lock().expect("sink").clone();
    let split = bytes
        .windows(6)
        .position(|w| w == b"\ndata\n")
        .expect("header ends in a data line")
        + 6;
    let header = std::str::from_utf8(&bytes[..split]).expect("text header");
    assert!(header.starts_with(APERTURE_FLOWS_SCHEMA));
    let apertures = header
        .lines()
        .filter(|l| l.starts_with("aperture "))
        .count();
    assert_eq!(
        apertures,
        tapped.outlets + usize::from(tapped.mouth),
        "{header}"
    );
    assert!(tapped.mouth, "the flute file observes its embouchure");

    let frames = (OUTPUT_SAMPLES * tapped.ratio) as u64;
    assert_eq!(tapped.frames, Some(frames));
    let data = &bytes[split..];
    assert_eq!(data.len() as u64, frames * apertures as u64 * 8);
    let flows: Vec<f64> = data
        .chunks_exact(8)
        .map(|b| f64::from_le_bytes(b.try_into().expect("8 bytes")))
        .collect();
    assert!(flows.iter().all(|q| q.is_finite()));
    for a in 0..apertures {
        assert!(
            flows.iter().skip(a).step_by(apertures).any(|&q| q != 0.0),
            "aperture {a} carries flow"
        );
    }
}

// The header and the f64 values of a tap file.
fn split(bytes: &[u8]) -> (String, Vec<f64>) {
    let at = bytes.windows(6).position(|w| w == b"\ndata\n").expect("data line") + 6;
    let values = bytes[at..]
        .chunks_exact(8)
        .map(|b| f64::from_le_bytes(b.try_into().expect("8 bytes")))
        .collect();
    (String::from_utf8(bytes[..at].to_vec()).expect("text header"), values)
}

#[test]
fn labium_tap_appends_eta_and_offset_and_changes_nothing_else() {
    let plain = render(None);
    let (v1, v2) = (Shared::default(), Shared::default());
    render(Some((v1.clone(), false)));
    let tapped = render(Some((v2.clone(), true)));
    assert!(
        plain.pressure.iter().zip(&tapped.pressure).all(|(a, b)| a.to_bits() == b.to_bits()),
        "the labium tap changed the microphone pressure"
    );
    let (h1, flows) = split(&v1.0.lock().expect("sink"));
    let (h2, values) = split(&v2.0.lock().expect("sink"));
    assert!(h2.starts_with(APERTURE_FLOWS_LABIUM_SCHEMA) && !h1.contains("labium"));
    // The v2 header is the v1 header plus its labium lines.
    let without: String = h2
        .lines()
        .filter(|l| !l.starts_with("labium "))
        .map(|l| l.to_owned() + "\n")
        .collect();
    assert_eq!(without.replacen(APERTURE_FLOWS_LABIUM_SCHEMA, APERTURE_FLOWS_SCHEMA, 1), h1);
    let b: f64 = h2
        .lines()
        .find_map(|l| l.strip_prefix("labium cut_half_width_m "))
        .expect("cut half-width")
        .parse()
        .expect("number");
    let apertures = h1.lines().filter(|l| l.starts_with("aperture ")).count();
    let frames = tapped.frames.expect("tapped") as usize;
    assert_eq!(values.len(), frames * (apertures + 2));
    let mut swing: f64 = 0.0;
    for (frame, row) in values.chunks_exact(apertures + 2).enumerate() {
        let v1_row = &flows[frame * apertures..(frame + 1) * apertures];
        assert!(row[..apertures].iter().zip(v1_row).all(|(a, b)| a.to_bits() == b.to_bits()));
        let (eta, offset) = (row[apertures], row[apertures + 1]);
        assert!(eta.is_finite() && offset.is_finite() && b > 0.0);
        swing = swing.max(((eta - offset) / b).abs());
    }
    assert!(swing > 0.0, "the jet moves at the labium");
}

#[test]
fn g3_mouth_work_observes_the_accepted_network_without_changing_pressure() {
    use fs_couple::flue_loop::network::performance::aperture_flows::{
        APERTURE_FLOWS_WORK_SCHEMA, ApertureChannels,
    };
    let text = include_str!("../examples/flue-embouchure.performance");
    let sink = Shared::default();
    let play = |tap: bool| {
        let mut renderer = FlueFilePerformance::from_bytes(
            text.as_bytes(), 256, &CancelGate::new_clock_free(),
        ).unwrap().into_renderer();
        if tap {
            renderer = renderer.record_apertures(Box::new(sink.clone()), ApertureChannels::MouthWork).unwrap();
        }
        let mut pcm = [0.0; 1024];
        for block in pcm.chunks_mut(113) { renderer.block(block).unwrap(); }
        if tap { renderer.flush_aperture_flow_tap().unwrap(); }
        let work: f64 = renderer.voice().diagnostics().iter().map(|d| d.source_work_j).sum();
        (pcm.map(f64::to_bits), work)
    };
    let reference = play(false);
    assert_eq!(play(true), reference);
    let (head, values) = split(&sink.0.lock().unwrap());
    assert!(head.starts_with(APERTURE_FLOWS_WORK_SCHEMA));
    // Two outlets, outward mouth flow and two labium coordinates precede work.
    assert_eq!(values.len(), 2048 * 23);
    let mut total = 0.0;
    let mut separation = 0.0;
    for row in values.chunks_exact(23) {
        assert!(row.iter().all(|v| v.is_finite()));
        let w = &row[5..];
        let qdt = w[0] / 96000.0;
        assert!((row[2] + w[0]).abs() < 1e-15);
        let source = (w[4] + w[5]) * qdt;
        let loss = w[6] * qdt;
        assert!(loss >= 0.0);
        assert!((source - loss - w[9] - w[10] - w[11] - w[12]).abs() < 1e-16);
        assert!((w[1] * qdt - w[12]).abs() < 1e-16);
        assert!(((w[7] + w[8]) * qdt - w[9] - w[10] - w[11]).abs() < 1e-16);
        assert!((w[12] + w[17] - w[13] - w[14] - w[15] - w[16]).abs() < 1e-15);
        total += source;
        separation += loss;
    }
    assert!(separation > 0.0 && total > 0.0);
    assert!((total - reference.1).abs() < 1e-12 * total);
}

#[test]
fn g3_forced_jet_pressure_prefix_survives_a_later_crescendo() {
    let gate = CancelGate::new_clock_free();
    let header = include_str!("../examples/flue-network.performance")
        .split_once("\ngesture\n").unwrap().0
        .replace("output 24000", "output 1024")
        .replace("windway slit 0.015\n", "");
    let score = |reference: &str, later: &str| {
        let row = format!("jet_response forced-bickley 0.25 40{reference}\njet_limits");
        let source = header.replace("jet_limits", &row);
        format!("{source}\ngesture\nfrankensim-gesture-schedule-v1\ncontrol_rate_hz\t1000\n\
                 tracks\t1\ntrack\tblow\tblowing-pressure\ninitial\tpressure-pa\t0e0\nevents\t3\n\
                 event\t0e0\t2e-3\tpressure-pa\t3e2\n\
                 event\t1e-2\t2e-3\tpressure-pa\t{later}\n\
                 event\t1.7e-2\t1e-3\tpressure-pa\t0e0\n")
    };
    let play = |text: &str| {
        let sink = Shared::default();
        let mut run = FlueFilePerformance::from_bytes(text.as_bytes(), 256, &gate)
            .unwrap().into_renderer().with_aperture_flow_and_labium_tap(Box::new(sink.clone())).unwrap();
        let mut pressure = [0.0; 1024];
        for chunk in pressure.chunks_mut(256) {
            run.block(chunk).unwrap();
        }
        assert_eq!(run.voice().jet_speed_m_s(), 0.0);
        let (header, values) = split(&sink.0.lock().unwrap());
        // Both outlet nodes (1 and 3) precede displacement and offset.
        assert_eq!(header.matches("\naperture outlet ").count(), 2);
        assert_eq!(values.len(), 2048 * 4);
        let frames: Vec<_> = values.chunks_exact(4).map(|row| {
            [row[0].to_bits(), row[1].to_bits(), row[2].to_bits(), row[3].to_bits()]
        }).collect();
        (pressure.map(f64::to_bits), header, frames)
    };
    let held = play(&score("", "3e2"));
    let louder = play(&score("", "4e2"));
    // Both the cut geometry and the actual attack must agree through 10 ms.
    assert_eq!(held.1, louder.1);
    assert!(held.0[..480].iter().any(|&p| f64::from_bits(p) != 0.0));
    assert!(held.2[..960].iter().any(|row| f64::from_bits(row[2]) != 0.0));
    assert_eq!(held.0[..480], louder.0[..480]);
    assert_eq!(held.2[..960], louder.2[..960]);
    assert_ne!(held.0[480..], louder.0[480..]);
    assert!(held.2[960..].iter().zip(&louder.2[960..]).any(|(a, b)| a[2] != b[2]));
    assert_eq!(louder, play(&score(" exit kutta reference-pa 300", "4e2")));
    assert_ne!(louder.0[..480], play(&score(" reference-pa 400", "4e2")).0[..480]);
    for reference in [" reference-pa 0", " reference-pa NaN", " reference-pa 300 extra",
                      " exit measured reference-pa 6"] {
        // An admissible reference at 6 Pa cannot waive the measured-exit check at 400 Pa.
        assert!(FlueFilePerformance::from_bytes(score(reference, "4e2").as_bytes(), 256, &gate).is_err());
    }
}

#[test]
fn g3_forced_jet_pressure_prefix_uses_the_initial_dg_hold() {
    use fs_couple::flue_loop::dg::performance::file::FlueDgFilePerformance;

    let steady = include_str!("../examples/flue-dg.performance")
        .replace("output 2048", "output 512")
        .replace("jet_limits", "jet_response forced-bickley 0.25 40\njet_limits")
        .replace("events\t1\nevent\t1e-2\t0e0\tpressure-pa\t0e0", "events\t0");
    let louder = steady.replace("events\t0", "events\t1\nevent\t2e-3\t1e-3\tpressure-pa\t3e1");
    let render = |text: &str, block| {
        let mut run = FlueDgFilePerformance::from_bytes(text.as_bytes(), block, &CancelGate::new_clock_free())
            .unwrap().into_renderer();
        let mut pressure = [0.0; 512];
        for chunk in pressure.chunks_mut(block) {
            run.block(chunk).unwrap();
        }
        (pressure.map(f64::to_bits), run.voice().forced_jet().unwrap().reynolds().to_bits())
    };
    let a = render(&steady, 37);
    let b = render(&louder, 37);
    assert_eq!(a.1, b.1);
    // Compare raw DG inlet pressures through 2 ms at 96 kHz, before decimation.
    assert!(a.0[..192].iter().any(|&p| f64::from_bits(p) != 0.0));
    assert_eq!(a.0[..192], b.0[..192]);
    assert_ne!(a.0[192..], b.0[192..]);
    let explicit = louder.replace("0.25 40\n", "0.25 40 reference-pa 20\n");
    assert_eq!(render(&explicit, 512), b);
}
