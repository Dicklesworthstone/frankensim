//! Authored pressure phrases use the existing reed/TMM solver, not a fixture envelope.
use std::io::Cursor;
use fs_couple::driving_point::regional::RegionalDuct;
use fs_couple::pcm_wav::{encode_pcm16_wav, decimate::Decimator};
use fs_couple::pcm_wav::observation::{DecimatedRenderer, PressureRenderer};
use fs_couple::pcm_wav::stream::{Pcm16WavStream, ScheduledWavProgress, render_pressure_pcm16};
use fs_couple::render::{ReedBoreVoice, ReedObserverParts};
use fs_couple::render::schedule::reed::{ReedPerformance, MAX_REED_PERFORMANCE_BYTES};
use fs_couple::thin_plate::PlateBank;
use fs_duct::{Duct, HoleState, Segment, Termination, WallModel};
use fs_exec::CancelGate;
use fs_material::gas::GasState;
use fs_scenario::{BeatingReed, gesture::{GestureEvent, GestureSchedule, GestureTarget, GestureTrack, GestureValue}};

const INPUT: &str = include_str!("../examples/reed-duct.performance");
fn schedule() -> GestureSchedule {
    let value = |pressure_pa| GestureValue::PressurePa(pressure_pa);
    GestureSchedule::try_new(700, vec![GestureTrack {
        id: "blow".into(), target: GestureTarget::BlowingPressure,
        initial: value(0.0), events: vec![
            GestureEvent { time_s: 0.0, transition_s: 0.01, value: value(2800.0) },
            GestureEvent { time_s: 0.005, transition_s: 0.01, value: value(3500.0) },
            GestureEvent { time_s: 0.02, transition_s: 0.0, value: value(0.0) },
            GestureEvent { time_s: 0.04, transition_s: 0.005, value: value(2800.0) },
            GestureEvent { time_s: 0.06, transition_s: 0.0, value: value(0.0) },
        ],
    }]).unwrap()
}
fn geometry() -> Duct { Duct { segments: vec![Segment::Cylinder { radius: 0.0022, length: 0.5 }] } }
fn reference(rate: u32, samples: usize, duct: &Duct, temp: f64, mass: f64, stiffness: f64) -> Vec<ReedObserverParts> {
    let air = GasState::try_new_moist_air(temp, 101_325.0, 0.0).unwrap();
    let reed = BeatingReed { rest_opening_m: 0.0004, width_m: 0.013,
        closing_pressure_pa: 6000.0, mass_kg: mass, stiffness_n_m: stiffness,
        damping_ratio: 0.35, blowing_pressure_pa: 0.0, attack_s: 0.0 };
    let voice = ReedBoreVoice::new(duct, &air, reed, Termination::UnflangedOpen,
        PlateBank::default(), 1.0, rate, samples, None).unwrap();
    reference_samples(voice, rate, samples)
}
fn reference_samples(mut voice: ReedBoreVoice, rate: u32, samples: usize) -> Vec<ReedObserverParts> {
    let gesture = schedule();
    let mut out = Vec::with_capacity(samples);
    // Independent sample-by-sample application, not the adapter's compiler or
    // callback splitter. Non-divisor control clocks exercise ceil placement.
    for sample in 0..samples as u64 {
        voice.set_blowing_pressure(gesture.sample("blow", sample * 700 / u64::from(rate)).unwrap());
        let mut pressure = [0.0]; voice.step_block(&mut pressure).unwrap();
        out.push(voice.last_observer_parts());
    }
    out
}
fn render(text: &str, block: usize) -> Vec<f64> {
    let mut source = ReedPerformance::from_bytes(text.as_bytes(), block).unwrap();
    let mut out = vec![0.0; source.info().samples as usize];
    for chunk in out.chunks_mut(block) { source.block(chunk).unwrap(); }
    out
}
fn bits(values: &[f64]) -> Vec<u64> { values.iter().map(|v| v.to_bits()).collect() }
/// The performance's observer law (by default ISO 9613-1 for its legacy
/// ambient), rebuilt from its receipt and applied to the radiated part of an
/// unabsorbed reference. The bore pressure travels no distance and passes
/// unfiltered. Re-derived, never re-pinned (rulings 6283, 6498).
fn observed(text: &str, reference: Vec<ReedObserverParts>) -> Vec<f64> {
    let source = ReedPerformance::from_bytes(text.as_bytes(), 37).unwrap();
    let receipt = source.observer().filter;
    assert!(matches!(receipt.absorption.law, fs_couple::air_path::GasAbsorptionModel::Iso9613Air { .. }));
    assert!(source.observer().internal_part_unpropagated);
    let mut law = fs_couple::air_path::ObserverFilter::for_law(receipt.absorption.law,
        source.ambient_gas(), None, receipt.range_m, receipt.sample_rate_hz).unwrap();
    reference.into_iter().map(|parts| parts.internal_pa + law.process(parts.radiated_pa)).collect()
}

#[test]
fn canonical_pressure_phrase_matches_solver_and_preserves_release_across_callbacks() {
    assert_eq!(INPUT.split_once("\nschedule\n").unwrap().1.as_bytes(), schedule().to_canonical_bytes());
    let expected = observed(INPUT, reference(48_000, 4801, &geometry(), 293.15, 0.0, 0.0));
    assert!(expected[3000..].iter().any(|v| v.abs() > 1e-12), "release must not erase bore history");
    for partition in [1, 37, 512] {
        assert_eq!(bits(&render(INPUT, partition)), bits(&expected));
    }
}

#[test]
fn admitted_massive_reed_uses_the_same_retained_structural_dynamics() {
    let input = INPUT.replace("6000 0 0 0.35", "6000 0.00001 500 0.35");
    let source = ReedPerformance::from_bytes(input.as_bytes(), 37).unwrap();
    assert!(source.info().massive_reed);
    let expected = observed(&input, reference(48_000, 4801, &geometry(), 293.15, 1e-5, 500.0));
    assert_eq!(bits(&render(&input, 37)), bits(&expected));
    assert_ne!(bits(&expected), bits(&render(INPUT, 37)), "massive mechanics must not become a static aperture");
}

#[test]
fn supplied_segmented_bore_and_moist_air_owner_control_the_actual_trajectory() {
    let duct = Duct { segments: vec![
        Segment::Cylinder { radius: 0.0022, length: 0.2 },
        Segment::ToneHole { hole_radius: 0.0005, chimney_height: 0.001,
            bore_radius: 0.0022, state: HoleState::Vent(0.5) },
        Segment::Cone { inlet_radius: 0.0022, outlet_radius: 0.00225, length: 0.3 },
    ] };
    let input = INPUT.replace("segments 1\ncylinder 0.0022 0.5",
        "segments 3\ncylinder 0.0022 0.2\nhole 0.0005 0.001 0.0022 0.5\ncone 0.0022 0.00225 0.3")
        .replace("ambient 293.15", "ambient 303.15");
    for (termination, text, humidity) in [
        (Termination::UnflangedOpen, input.clone(), 0.0),
        (Termination::FlangedOpen, input.replace("termination unflanged", "termination flanged")
            .replace("ambient 303.15 101325 0", "ambient 303.15 101325 0.4"), 0.4),
    ] {
        let source = ReedPerformance::from_bytes(text.as_bytes(), 37).unwrap();
        assert_eq!(source.info().segments, 3);
        assert_eq!(source.info().tone_holes, 1);
        let air = GasState::try_new_moist_air(303.15, 101_325.0, humidity).unwrap();
        assert_eq!(*source.ambient_gas(), air);
        let regional = RegionalDuct::new(&duct, &[air; 3]).unwrap();
        let reed = BeatingReed { rest_opening_m: 0.0004, width_m: 0.013, closing_pressure_pa: 6000.0,
            mass_kg: 0.0, stiffness_n_m: 0.0, damping_ratio: 0.35, blowing_pressure_pa: 0.0, attack_s: 0.0 };
        let voice = ReedBoreVoice::new_with_regional_shunts(&regional, reed, termination,
            PlateBank::default(), 1.0, 48_000, 4801, WallModel::from_pin(None)).unwrap();
        let linear = ReedBoreVoice::new_with_regional(&regional, reed, termination,
            PlateBank::default(), 1.0, 48_000, 4801, None).unwrap();
        let expected = bits(&observed(&text, reference_samples(voice, 48_000, 4801)));
        for partition in [1, 37, 512] {
            assert_eq!(bits(&render(&text, partition)), expected, "{termination:?}, block {partition}");
        }
        assert_ne!(expected, bits(&observed(&text, reference_samples(linear, 48_000, 4801))));
        assert_ne!(expected, bits(&render(INPUT, 37)));
    }
}

#[test]
fn complete_window_and_callback_admission_precede_pressure_changes() {
    let mut source = ReedPerformance::from_bytes(INPUT.as_bytes(), 37).unwrap();
    assert_eq!(source.samples_rendered(), 0); assert!(source.renderer().applied_controls().is_empty());
    assert!(source.validate_sample_count(4802).is_err());
    let mut sentinel = [12345.0; 38];
    assert!(source.block(&mut sentinel).is_err()); assert_eq!(sentinel, [12345.0; 38]);
    assert!(source.renderer().applied_controls().is_empty());
    let mut out = vec![0.0; 4800];
    for chunk in out.chunks_mut(37) { source.block(chunk).unwrap(); }
    assert_eq!(source.remaining_samples(), 1);
    assert!(source.block(&mut sentinel[..2]).is_err()); assert_eq!(source.remaining_samples(), 1);
    source.block(&mut sentinel[..1]).unwrap();
    assert!(source.validate_sample_count(1).is_err());
    assert_eq!(source.renderer().pending_controls().len(), 0);
}

#[test]
fn rate_conversion_cancellation_and_retry_retain_the_finite_physical_window() {
    // The unflanged fit has ka <= 1 over the ENTIRE DFT band. Supply a
    // physically narrower bore at 96 kHz; never relax that owner's limit.
    let input = INPUT.replace("audio 48000 4801", "audio 96000 9602")
        .replace("cylinder 0.0022", "cylinder 0.0011");
    let duct = Duct { segments: vec![Segment::Cylinder { radius: 0.0011, length: 0.5 }] };
    let pressure = observed(&input, reference(96_000, 9602, &duct, 293.15, 0.0, 0.0));
    let mut filter = Decimator::new(2, 1).unwrap();
    let expected: Vec<f64> = pressure.chunks_exact(2).map(|block| {
        let value = filter.preview(block).unwrap()[0]; filter.commit(); value
    }).collect();
    let (wav, clips) = encode_pcm16_wav(&expected, 48_000, 20000.0).unwrap();
    let finite = ReedPerformance::from_bytes(input.as_bytes(), 37).unwrap();
    let mut source = DecimatedRenderer::new(finite, 96_000, 48_000, 37).unwrap();
    assert!(source.validate_sample_count(4802).is_err());
    let mut stream = Pcm16WavStream::new(Cursor::new(Vec::new()), 48_000, 20000.0, 37).unwrap();
    let mut scratch = [0.0; 37];
    render_pressure_pcm16(&mut source, &mut stream, &CancelGate::new(), &mut scratch, 37).unwrap();
    let pending = source.source().renderer().pending_controls().to_vec();
    let before = stream.sink().get_ref().clone();
    let gate = CancelGate::new(); gate.request(); scratch.fill(12345.0);
    assert_eq!(render_pressure_pcm16(&mut source, &mut stream, &gate, &mut scratch, 4764).unwrap(),
        ScheduledWavProgress::Cancelled { samples: 0 });
    assert_eq!(scratch, [12345.0; 37]); assert_eq!(stream.sink().get_ref(), &before);
    assert_eq!(source.source().samples_rendered(), 74);
    assert_eq!(source.source().renderer().pending_controls(), pending.as_slice());
    render_pressure_pcm16(&mut source, &mut stream, &CancelGate::new(), &mut scratch, 4764).unwrap();
    let (output, summary) = stream.finish().unwrap();
    assert_eq!(output.into_inner(), wav); assert_eq!(summary.clipped_samples, clips as u64);
    assert_eq!(source.source().remaining_samples(), 0);
}

#[test]
fn malformed_or_unobserved_physics_and_resource_requests_refuse_before_realization() {
    for text in [
        INPUT.replace("segments 1", "segments 18446744073709551615"),
        INPUT.replace("6000 0 0 0.35", "6000 -1 0 0.35"),
        INPUT.replace("ambient 293.15", "ambient NaN"),
        INPUT.replace("ambient 293.15 101325 0", "ambient 293.15 101325 2"),
        INPUT.replace("cylinder 0.0022 0.5", "cylinder 0.0022 0"),
        INPUT.replace("cylinder 0.0022 0.5", "hole 0.0005 0.001 0.0022 1.1"),
        INPUT.replace("termination unflanged", "termination imaginary"),
        INPUT.replace("compile_limits 100000 1024", "compile_limits 0 1024"),
        INPUT.replace("compile_limits 100000 1024", "compile_limits 100000 1"),
        INPUT.replace("events\t5", "events\t18446744073709551615"),
        INPUT.replace("tracks\t1", "tracks\t18446744073709551615"),
        INPUT.replace("control_rate_hz\t700", "control_rate_hz\t0"),
        INPUT.replace("control_rate_hz\t700", "control_rate_hz\t96000"),
        INPUT.replace("event\t6e-2", "event\t2e-1"),
        INPUT.replace("listener_m 1", "listener_m 1 ignored"),
        format!("{INPUT}ignored\n"),
    ] { assert!(ReedPerformance::from_bytes(text.as_bytes(), 37).is_err(), "accepted {text}"); }
    assert!(ReedPerformance::from_bytes(INPUT.as_bytes(), 0).is_err());
    assert!(ReedPerformance::from_bytes(&vec![b'x'; MAX_REED_PERFORMANCE_BYTES + 1], 37).is_err());
}

#[test]
fn open_vent_with_dc_resistance_near_bore_impedance_stays_bounded() {
    // Regression for frankensim-05c2j: an open 0.7 x 0.7 mm register vent
    // (radius 0.35 mm, chimney 0.7 mm, Poiseuille R_dc ~ 2.15e6 Pa s/m^3) in a
    // 4.5 mm bore (Z_0 ~ 6.5e6 Pa s/m^3, R_dc / Z_0 ~ 0.33, inside [0.19, 0.53])
    // must remain finite and bounded under both 0 Pa quiet lead-in (zero
    // one-sided exponential runaway from the initial 5 Pa prime) and active
    // playing pressure with the baffled-outlet register-hole orifice shunt.
    let quiet = "\
frankensim-reed-performance-v1
audio 48000 9600 20
ambient 293.15 101325 0
reed 0.000357 0.0056 17720 2.2e-5 3464 0.114
baffled_outlet 0 0 0.5 8 32 4800
termination flanged
segments 3
cylinder 0.0045 0.08
hole 0.00035 0.0007 0.0045 1
cylinder 0.0045 0.22
compile_limits 100000 1024
schedule
frankensim-gesture-schedule-v1
control_rate_hz\t1000
tracks\t1
track\tblow\tblowing-pressure
initial\tpressure-pa\t0e0
events\t0
";
    let mut perf_quiet = ReedPerformance::from_bytes(quiet.as_bytes(), 256).unwrap();
    let mut out_quiet = vec![0.0; 9600];
    for chunk in out_quiet.chunks_mut(256) {
        perf_quiet.block(chunk).unwrap();
    }
    assert!(out_quiet.iter().all(|v| v.is_finite()), "quiet vent output must stay finite");
    let quiet_peak = out_quiet.iter().fold(0.0_f64, |m, &v| m.max(v.abs()));
    let quiet_tail = out_quiet[7200..].iter().fold(0.0_f64, |m, &v| m.max(v.abs()));
    assert!(
        quiet_peak < 0.1 && quiet_tail < 1.0e-4,
        "0 Pa vent lead-in must decay without one-sided runaway: peak={quiet_peak}, tail={quiet_tail}"
    );

    let blown = "\
frankensim-reed-performance-v1
audio 48000 9600 20
ambient 293.15 101325 0
reed 0.000357 0.0056 17720 2.2e-5 3464 0.114
baffled_outlet 0 0 0.5 8 32 4800
termination flanged
segments 3
cone 0.00087 0.005 0.129
hole 0.00035 0.0007 0.005 1
cone 0.005 0.015 0.45
compile_limits 100000 1024
schedule
frankensim-gesture-schedule-v1
control_rate_hz\t1000
tracks\t1
track\tblow\tblowing-pressure
initial\tpressure-pa\t0e0
events\t1
event\t1e-2\t2e-2\tpressure-pa\t7.4e3
";
    let mut perf_blown = ReedPerformance::from_bytes(blown.as_bytes(), 256).unwrap();
    let mut out_blown = vec![0.0; 9600];
    for chunk in out_blown.chunks_mut(256) {
        perf_blown.block(chunk).unwrap();
    }
    assert!(out_blown.iter().all(|v| v.is_finite()), "conical vent output must stay finite");
    let blown_peak = out_blown.iter().fold(0.0_f64, |m, &v| m.max(v.abs()));
    assert!(
        blown_peak > 1.0 && blown_peak < 30.0,
        "conical 0.7x0.7 mm vent (R_dc/Z_0 ~ 0.41) must speak without runaway: peak={blown_peak}"
    );
    // Verify oscillating waveform (many zero crossings, not one-sided DC blowup).
    let tail = &out_blown[7200..];
    let zc = tail.windows(2).filter(|w| (w[0] > 0.0) != (w[1] > 0.0)).count();
    assert!(zc >= 40, "conical vent tail must oscillate, not grow one-sided: zc={zc}");
}
