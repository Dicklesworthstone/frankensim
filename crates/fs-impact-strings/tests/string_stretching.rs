//! Geometric string extension on the live kernel (`Config::string_stretching`,
//! `src/stretch.rs`): the reference's own strain, storage and file, with exact
//! extension half-flows surrounding the linear/contact step. Active and
//! sympathetic partials share the same axial state. The wider comparison is
//! `examples/validate.rs --string-waves`.
use fs_impact_strings::refmods::{engine, geometry, linear::string_stretching::{Specification, HEADER}, steinway_scale};
use fs_impact_strings::stretch::plain_steel_waves_spec;
use fs_impact_strings::{Config, Description, LivePiano};
pub use fs_impact_strings::refmods;

// Compile the actual private adapter here so its force pullbacks have a
// direct G0 test without exposing implementation state as a public API.
#[path = "../src/stretch.rs"]
#[allow(dead_code)]
mod stretch_adapter;

const RATE: u32 = 48_000;

/// G0: without an axial oscillator the geometry stays constant during the
/// extension flow, so both mean termination forces equal its energy gradient.
/// The adapter's unit tests independently integrate gradients along moving
/// axial trajectories when the band retains those oscillators.
#[test]
fn unresolved_axial_band_keeps_both_physical_termination_gradients() {
    use refmods::linear::string_stretching::{Material, WaveMaterial};
    let band = 100.0;
    {
        let mut model = stretch_adapter::Stretch::new(
            Material { axial_rigidity_n: 150_000.0, maximum_slope: 0.2 },
            Some(WaveMaterial { bandwidth_hz: band, mode_cap: 8, damping_ratio: 0.01, maximum_strain: 0.01 }),
            1.0, 0.006, 500.0, 4, RATE).unwrap();
        assert_eq!(model.axial_modes(), 0);
        let (q, beta) = ([2e-5, -1e-5, 4e-6, 3e-6], [0.02, -0.01, 0.006, -0.004]);
        let (b, axial, h) = (3e-6, -2e-6, 1e-9);
        let kick = model.step(&q, &beta, b, axial, 0.5 / f64::from(RATE), &mut [0.0; 4]).unwrap();
        let transverse = (model.stored(&q, &beta, b + h, axial) - model.stored(&q, &beta, b - h, axial)) / (2.0 * h);
        let longitudinal = (model.stored(&q, &beta, b, axial + h) - model.stored(&q, &beta, b, axial - h)) / (2.0 * h);
        for (got, want) in [(kick.reaction, transverse), (kick.axial_reaction, longitudinal)] {
            assert!((got - want).abs() < 1e-7 * want.abs().max(1e-8), "band {band}: reaction {got:e}, energy gradient {want:e}");
        }
        // A signed two-coordinate row and a separate vertical row pull both
        // gradients back to the same board energy, including opposite signs.
        for (vertical, axial_row) in [(0.4, -0.07), (-0.2, 0.11)] {
            let gradient = (model.stored(&q, &beta, b + h * vertical, axial + h * axial_row)
                - model.stored(&q, &beta, b - h * vertical, axial - h * axial_row)) / (2.0 * h);
            let force = vertical * kick.reaction + axial_row * kick.axial_reaction;
            assert!((force - gradient).abs() < 1e-7 * gradient.abs().max(1e-8));
        }
    }
}

#[test]
fn stretch_without_waves_ignores_an_axial_port_exactly() {
    use refmods::linear::string_stretching::Material;
    let mut a = stretch_adapter::Stretch::new(
        Material { axial_rigidity_n: 150_000.0, maximum_slope: 0.2 },
        None, 1.0, 0.006, 500.0, 4, RATE).unwrap();
    let mut b = a.clone();
    let (q, beta) = ([2e-5, -1e-5, 4e-6, 3e-6], [0.02, -0.01, 0.006, -0.004]);
    let (mut va, mut vb) = ([0.0; 4], [0.0; 4]);
    let ka = a.step(&q, &beta, 3e-6, 0.0, 0.5 / f64::from(RATE), &mut va).unwrap();
    let kb = b.step(&q, &beta, 3e-6, 0.25, 0.5 / f64::from(RATE), &mut vb).unwrap();
    assert_eq!(va.map(f64::to_bits), vb.map(f64::to_bits));
    assert_eq!(ka.reaction.to_bits(), kb.reaction.to_bits());
    assert_eq!(ka.axial_reaction, 0.0);
    assert_eq!(kb.axial_reaction, 0.0);
    assert_eq!(a.stored(&q, &beta, 3e-6, 0.0).to_bits(), b.stored(&q, &beta, 3e-6, 0.25).to_bits());
}

fn scale() -> Vec<geometry::Course> {
    geometry::read_scale(fs_impact_strings::kernel::SCALE_CSV).unwrap()
}

fn single(midi: u8) -> (geometry::Course, Description) {
    let course = scale()[usize::from(midi - 21)];
    (course, Description::with_courses(vec![course], 800.0).unwrap())
}

/// `validate.rs`'s isolated-key configuration.
fn config(spec: Option<String>) -> Config {
    let mut cfg = Config::live(RATE);
    cfg.max_partials = 256;
    cfg.course_mode_budget = usize::MAX / 4;
    cfg.static_attachment = false;
    cfg.damper_points = 1;
    cfg.string_stretching = spec;
    cfg
}

fn bridge_velocities(piano: &mut LivePiano, midi: u8, steps: usize) -> Vec<f64> {
    (0..steps).map(|_| {
        piano.step();
        piano.bridge_velocity(midi).unwrap()
    }).collect()
}

fn struck(desc: &Description, spec: Option<String>, midi: u8, velocity: f64) -> LivePiano {
    let mut piano = LivePiano::new(desc, config(spec)).unwrap();
    piano.note_on(midi, velocity).unwrap();
    piano.apply_pending_notes();
    piano
}

#[test]
fn plain_steel_rows_follow_the_scale_and_wound_strings_stay_linear() {
    let scale = scale();
    let spec = Specification::read(&plain_steel_waves_spec(&scale, 10_000.0, 0.01, 0.05), &scale).unwrap();
    // The graded A3 file (axial-a3.fspx) has EA 166505 N from the same rule (d = 1.030 mm).
    let a3 = spec.courses[&57].unwrap().axial_rigidity_n;
    assert!((a3 / 166_505.0 - 1.0).abs() < 1e-3, "A3 EA {a3}");
    // The wound bass (core about a third of the mass) stays linear; MIDI 41-108 are plain steel.
    let waves: Vec<u8> = spec.waves.keys().copied().collect();
    assert_eq!(waves, (41..=108).collect::<Vec<u8>>());
    assert!(spec.courses[&40].is_none());
}

#[test]
fn an_all_linear_file_keeps_the_linear_strings_bit_for_bit() {
    let (_, desc) = single(57);
    let mut plain = struck(&desc, None, 57, 4.5);
    let mut linear = struck(&desc, Some(format!("{HEADER}\nlinear,57\n")), 57, 4.5);
    for _ in 0..4800 {
        assert_eq!(plain.step().to_bits(), linear.step().to_bits());
    }
}

/// G0: the shared file already admits critical damping; live preparation and
/// sounding playback must preserve that physical domain without a singular flow.
#[test]
fn a_critically_damped_axial_file_prepares_and_renders() {
    let (course, desc) = single(57);
    let text = plain_steel_waves_spec(&[course], 10_000.0, 1.0, 0.05);
    let mut piano = struck(&desc, Some(text), 57, 2.0);
    for _ in 0..1200 {
        assert!(piano.step().is_finite());
    }
    assert!(piano.take_error().is_none());
    assert_eq!(piano.counters.stretch_out_of_domain, 0);
    let ledger = piano.close_ledger();
    assert!(ledger.string_loss_j > 0.0);
    assert!(ledger.residual_j.abs() < 1e-11 * ledger.input_j, "{ledger:?}");
}

#[test]
fn a3_waves_follow_the_reference_engine_and_close_the_ledger() {
    let (course, desc) = single(57);
    let text = plain_steel_waves_spec(&[course], 10_000.0, 0.01, 0.05);
    let axial = &desc.bridge_axial_rows[&57];
    assert_eq!(axial.len(), desc.board.len());
    assert!(axial.iter().any(|a| a.abs() > 1e-8));
    assert!(axial.iter().zip(&desc.board).any(|(a, mode)|
        (*a - 0.06 * mode.bridge[36]).abs() > 1e-8), "geometry must replace the former authored scalar");
    let material = steinway_scale::hammer_material(&course).unwrap();
    let mut reference = engine::Instrument::new_with_string_damping(vec![course], &desc.board, RATE, 1, 256, true,
        vec![material], Some(steinway_scale::link_geometry()), None, None, false).unwrap();
    if let Some(c) = &desc.damping {
        reference.configure_bare_board_damping(c).unwrap();
    }
    // The reference and live engine consume the same geometry-derived axial
    // termination motion, including the bridge's retained rotations.
    let mut material_spec = Specification::read(&text, &[course]).unwrap();
    let rows = material_spec.waves.keys().map(|&key| {
        (key, desc.bridge_axial_rows[&key].clone())
    }).collect();
    material_spec.set_bridge_axial_rows(rows).unwrap();
    reference.configure_string_stretching(&material_spec).unwrap();
    reference.note_on(57, 4.5).unwrap();
    let mut live = struck(&desc, Some(text), 57, 4.5);
    let mut linear = struck(&desc, None, 57, 4.5);
    let row = reference.bank.strings[0].bridge.clone();
    let n = reference.bank.modes.len();
    let (mut peak, mut to_reference, mut to_linear) = (0.0_f64, 0.0_f64, 0.0_f64);
    for _ in 0..4800 {
        reference.step().unwrap();
        let want: f64 = row.iter().zip(&reference.bank.v[n..]).map(|(g, v)| g * v).sum();
        live.step();
        linear.step();
        let got = live.bridge_velocity(57).unwrap();
        peak = peak.max(want.abs());
        to_reference = to_reference.max((got - want).abs());
        to_linear = to_linear.max((linear.bridge_velocity(57).unwrap() - want).abs());
    }
    // Compare the two integration methods against the waves' own effect.
    // The acceptance bounds are unchanged from the original scalar-port test.
    assert!(to_reference < 2e-3 * peak, "live vs reference {:.3e}", to_reference / peak);
    assert!(to_linear > 5e-2 * peak, "waves changed the motion by only {:.3e}", to_linear / peak);
    let ledger = live.close_ledger();
    assert!(ledger.residual_j.abs() < 1e-12 * ledger.input_j, "residual {:e} J", ledger.residual_j);
    // The method's own work must stay far below the strike's.
    assert!(ledger.coupling_j.abs() < 1e-3 * ledger.input_j, "coupling {:e} J", ledger.coupling_j);
    assert_eq!(live.counters.stretch_out_of_domain, 0);
}

#[test]
fn a_clone_continues_the_stretching_strings_bit_for_bit() {
    let courses = scale().into_iter().filter(|c| [45, 57].contains(&c.midi)).collect();
    let desc = Description::with_courses(courses, 800.0).unwrap();
    let mut cfg = Config::live(RATE);
    cfg.string_stretching = Some(plain_steel_waves_spec(&desc.courses, 10_000.0, 0.01, 0.05));
    let mut piano = LivePiano::new(&desc, cfg).unwrap();
    piano.note_on(45, 5.0).unwrap();
    piano.note_on(57, 4.0).unwrap();
    for _ in 0..2000 {
        piano.step();
    }
    let mut copy = piano.clone();
    for _ in 0..4000 {
        assert_eq!(piano.step().to_bits(), copy.step().to_bits());
    }
    assert_eq!(piano.close_ledger().residual_j.to_bits(), copy.close_ledger().residual_j.to_bits());
}

/// G0. Large convergence studies cannot quietly raise the playable budget.
#[cfg(not(target_arch = "wasm32"))]
#[test]
fn offline_board_preserves_the_live_limit_and_bounds_the_shape_array() {
    let mut small = Description::embedded().unwrap();
    let original = small.board_bytes();
    let loaded = Description::from_offline_board(small.courses.clone(), &original).unwrap();
    assert_eq!(loaded.board_bytes(), original);
    small.surface.truncate(2);
    small.board.resize(129, small.board[0].clone());
    small.damping = None;
    for cell in &mut small.surface {
        cell.mode_shape.resize(129, 0.0);
    }
    for row in small.bridge_axial_rows.values_mut().chain(small.bridge_lateral_rows.values_mut()) {
        row.resize(129, 0.0);
    }
    let mut data = small.board_bytes();
    assert!(Description::from_board(&data).is_err());
    let large = Description::from_offline_board(small.courses.clone(), &data).unwrap();
    assert_eq!(large.board_bytes(), data);
    for (modes, cells) in [(1025_u32, 1_u32), (512, 65_537)] {
        data[8..12].copy_from_slice(&modes.to_le_bytes());
        data[16..20].copy_from_slice(&cells.to_le_bytes());
        let err = Description::from_offline_board(small.courses.clone(), &data).err().unwrap();
        assert!(err.contains("header is out of range"), "{err}");
    }
}

/// G3. Padding the board with silent, uncoupled modes leaves the pressure
/// unchanged, even when the only radiating motion is column 129.
#[cfg(not(target_arch = "wasm32"))]
#[test]
fn radiating_last_column_is_neither_dropped_nor_double_counted() {
    let mut desc = Description::embedded().unwrap();
    desc.courses.retain(|c| c.midi == 57);
    desc.surface.truncate(8);
    desc.board.truncate(1);
    desc.board[0].frequency_hz = 850.;
    desc.board[0].bridge[57 - 21] = 0.2;
    desc.damping = None;
    desc.bridge_axial_rows.clear();
    desc.bridge_lateral_rows.clear();
    for p in &mut desc.surface {
        p.mode_shape = vec![1.];
    }
    let render = |desc: &Description| {
        let mut live = LivePiano::new(desc, config(None)).unwrap();
        live.note_on(57, 3.).unwrap();
        (0..1280).map(|_| live.step()).collect::<Vec<_>>()
    };
    let reference = render(&desc);
    let sole = desc.board[0].clone();
    desc.board.resize(129, sole);
    for (i, b) in desc.board[..128].iter_mut().enumerate() {
        b.frequency_hz = 100. + i as f64 * 4.;
        b.bridge.fill(0.);
    }
    for p in &mut desc.surface {
        p.mode_shape = vec![0.; 129];
        p.mode_shape[128] = 1.;
    }
    let wide = render(&desc);
    let peak = reference.iter().copied().map(f64::abs).fold(0., f64::max);
    let error = reference.iter().zip(&wide).map(|(a, b)| (a - b).abs()).fold(0., f64::max);
    assert!(peak > 1e-12 && error < 1e-8 * peak, "peak {peak:e}, error {error:e}");
}

/// G0: legacy FSLPBRD1 board files keep their original linear interpretation.
/// They cannot invent a longitudinal bridge port, while `stretch` needs none.
#[test]
fn legacy_board_keeps_linear_and_stretch_but_refuses_waves_without_geometry() {
    let mut legacy_source = Description::embedded().unwrap();
    legacy_source.bridge_axial_rows.clear();
    let v1_bytes = legacy_source.board_bytes();
    assert_eq!(&v1_bytes[..8], b"FSLPBRD1");
    let mut desc = Description::from_board_bytes(legacy_source.courses, &v1_bytes).unwrap();
    desc.courses.retain(|c| c.midi == 57);
    assert!(desc.bridge_axial_rows.is_empty());
    assert!(LivePiano::new(&desc, config(None)).is_ok());
    assert!(LivePiano::new(&desc, config(Some(format!("{HEADER}\nstretch,57,166505,0.2\n")))).is_ok());
    let waves = plain_steel_waves_spec(&desc.courses, 10_000.0, 0.01, 0.05);
    let error = LivePiano::new(&desc, config(Some(waves))).err().unwrap();
    assert!(error.contains("key 57") && error.contains("geometry-derived axial bridge row"), "{error}");
}

/// G0/G3: the shipped embedded Model D board carries FSLPBRD2 geometry-derived
/// per-mode axial bridge rows for all 88 keys and runs longitudinal string waves
/// directly without any authored scalar fallback, closing the energy ledger.
#[test]
fn embedded_board_ships_fslpbrd2_axial_rows_and_plays_waves_closing_ledger() {
    assert_eq!(&fs_impact_strings::kernel::BOARD_BIN[..8], b"FSLPBRD2");
    let mut desc = Description::embedded().unwrap();
    let r = desc.board.len();
    assert_eq!(desc.bridge_axial_rows.len(), 88);
    for midi in 21u8..=108 {
        let row = desc.bridge_axial_rows.get(&midi).expect("all 88 keys have axial rows");
        assert_eq!(row.len(), r);
        assert!(row.iter().all(|v| v.is_finite()));
    }
    let a3_row = &desc.bridge_axial_rows[&57];
    assert!(
        a3_row.iter().any(|v| v.abs() > 1e-8),
        "A3 embedded axial bridge row must be non-trivial"
    );
    assert!(
        a3_row
            .iter()
            .zip(&desc.board)
            .any(|(a, mode)| (*a - 0.06 * mode.bridge[36]).abs() > 1e-8),
        "embedded axial row must come from bridge geometry, not the retired 0.06 scalar"
    );
    desc.courses.retain(|c| c.midi == 57);
    let waves = plain_steel_waves_spec(&desc.courses, 10_000.0, 0.01, 0.05);
    let mut with_waves = struck(&desc, Some(waves), 57, 4.5);
    let mut linear = struck(&desc, None, 57, 4.5);
    let (mut peak, mut diff) = (0.0_f64, 0.0_f64);
    for _ in 0..4800 {
        with_waves.step();
        linear.step();
        let vw = with_waves.bridge_velocity(57).unwrap();
        let vl = linear.bridge_velocity(57).unwrap();
        peak = peak.max(vw.abs());
        diff = diff.max((vw - vl).abs());
    }
    assert!(
        diff > 1e-2 * peak,
        "embedded FSLPBRD2 waves must measurably alter A3 motion: diff/peak={:.3e}",
        diff / peak.max(1e-30)
    );
    assert!(with_waves.take_error().is_none());
    assert_eq!(with_waves.counters.stretch_out_of_domain, 0);
    let ledger = with_waves.close_ledger();
    assert!(
        ledger.residual_j.abs() < 1e-12 * ledger.input_j,
        "embedded board waves ledger residual {:e} J",
        ledger.residual_j
    );
}

/// G0/G3: a serialized board carries signed modal axial motion exactly, and
/// the existing exact-prefix truncation carries the same coordinates along.
#[test]
fn axial_board_rows_round_trip_and_truncate_with_their_modal_basis() {
    let mut desc = Description::embedded().unwrap();
    let r = desc.board.len();
    let row: Vec<f64> = (0..r).map(|i| (i as f64 - 7.0) * 0.0125).collect();
    desc.bridge_axial_rows.insert(57, row.clone());
    desc.bridge_axial_rows.insert(60, vec![0.0; r]);
    let bytes = desc.board_bytes();
    assert_eq!(&bytes[..8], b"FSLPBRD2");
    let back = Description::from_board_bytes(desc.courses.clone(), &bytes).unwrap();
    assert_eq!(back.bridge_axial_rows, desc.bridge_axial_rows);
    assert_eq!(back.board_bytes(), bytes);
    let prefix = back.truncated(4).unwrap();
    assert_eq!(prefix.bridge_axial_rows[&57], row[..4]);
    assert_eq!(prefix.bridge_axial_rows[&60], vec![0.0; 4]);
    assert!(Description::from_board_bytes(desc.courses.clone(), &bytes[..bytes.len() - 1]).is_err());
    desc.bridge_axial_rows.get_mut(&57).unwrap().pop();
    let error = LivePiano::new(&desc, config(None)).err().unwrap();
    assert!(error.contains("one finite coefficient per board coordinate"), "{error}");
}

/// G3: an independent axial port changes the actual rendered mechanics. A
/// zero geometric row is accepted as zero, never replaced with a heuristic.
#[test]
fn geometric_axial_motion_reaches_sounding_strings_and_clone_rebuilds() {
    let courses = scale().into_iter().filter(|c| [57, 60].contains(&c.midi)).collect();
    let desc = Description::with_courses(courses, 800.0).unwrap();
    let text = plain_steel_waves_spec(&desc.courses, 10_000.0, 0.01, 0.05);
    let bytes = desc.board_bytes();
    let mut zero = Description::from_board_bytes(desc.courses.clone(), &bytes).unwrap();
    for row in zero.bridge_axial_rows.values_mut() { row.fill(0.0); }
    let mut linked = struck(&desc, Some(text.clone()), 57, 4.5);
    let mut unlinked = struck(&zero, Some(text), 57, 4.5);
    let mut difference = 0.0_f64;
    for _ in 0..1200 {
        linked.step(); unlinked.step();
        difference = difference.max((linked.bridge_velocity(57).unwrap() - unlinked.bridge_velocity(57).unwrap()).abs());
    }
    assert!(difference > 1e-10, "axial geometry did not reach the sounding string: {difference:e}");
    let mut copy = linked.clone();
    for piano in [&mut linked, &mut copy] {
        piano.note_on(60, 2.0).unwrap();
        piano.apply_pending_notes();
    }
    for _ in 0..2400 {
        assert_eq!(linked.step().to_bits(), copy.step().to_bits());
    }
    for piano in [&mut linked, &mut copy] {
        assert!(piano.take_error().is_none());
        let ledger = piano.close_ledger();
        assert!(ledger.residual_j.abs() < 1e-11 * ledger.input_j, "residual {:e} J", ledger.residual_j);
    }
}

fn sympathetic_fixture(bank_band: f64) -> (Description, Config) {
    let mut desc = Description::embedded().unwrap().truncated(4).unwrap();
    desc.courses.retain(|c| [57, 69].contains(&c.midi));
    for course in &mut desc.courses {
        course.unison = 1;
        course.detune_cents = 0.0;
        course.duplex_length_m = 0.0;
    }
    // Explicit manufactured axial ports in the original board basis. No
    // production geometry or fitted vertical-to-axial multiplier is inferred.
    desc.bridge_axial_rows.insert(57, vec![0.03, -0.02, 0.01, -0.005]);
    desc.bridge_axial_rows.insert(69, vec![-0.01, 0.025, 0.015, 0.008]);
    let mut cfg = Config::live(RATE);
    cfg.max_partials = 8;
    cfg.course_mode_budget = 8;
    cfg.max_dynamic_modes = 16;
    cfg.max_courses = 2;
    cfg.duplex = false;
    cfg.partial_band_hz = 2400.0;
    cfg.silent_bank_hz = bank_band;
    cfg.retire_ringing_j = 0.0;
    cfg.retire_damped_j = 0.0;
    cfg.string_stretching = Some(plain_steel_waves_spec(&desc.courses, 10_000.0, 0.01, 0.05));
    (desc, cfg)
}

/// G5. Stop on a ringing pair with a moving guide. Continue across
/// braking, a second impact and a change of modal basis.
#[test]
fn saved_motion_resumes_the_receiver_and_moving_support_bit_exactly() {
    use fs_impact_strings::kernel::continuation::Recording;
    let (desc, mut cfg) = sympathetic_fixture(900.);
    cfg.damper_guide = Some(fs_impact_strings::concert_guide());
    cfg.partitioned_receiver = true;
    cfg.active_coefficients = true;
    cfg.rt0425_hammer_stiffness = true;
    cfg.rt0425_hammer_dissipation = true;
    let fresh = || LivePiano::new(&desc, cfg.clone()).unwrap();
    let mut p = fresh();
    let mut rec = Recording::new(&p, [1; 32]).unwrap();
    p.set_sustain(1.).unwrap();
    p.note_on(57, 2.7).unwrap();
    assert!(rec.save(&p).is_err());
    for n in 0..8192 {
        if n == 7000 {
            p.note_off(57);
        }
        if n == 8010 {
            p.set_sustain(0.).unwrap();
        }
        p.step();
        rec.observe(&p).unwrap();
    }
    let bytes = rec.save(&p).unwrap();
    assert!(Recording::resume(fresh(), [2; 32], &bytes).is_err());
    assert!(Recording::resume(fresh(), [1; 32], &bytes[..bytes.len() - 1]).is_err());
    let (mut q, mut next) = Recording::resume(fresh(), [1; 32], &bytes).unwrap();
    let mut peak = 0.0_f64;
    for n in 0..12288 {
        for x in [&mut p, &mut q] {
            match n {
                2000 => x.note_on(69, 1.8).unwrap(),
                3600 => x.set_sustain(0.45).unwrap(),
                4400 => x.note_on(57, 2.1).unwrap(),
                _ => (),
            }
        }
        let pressure = p.step();
        if n < 256 {
            peak = peak.max(pressure.abs());
        }
        assert_eq!(pressure.to_bits(), q.step().to_bits(), "frame {n}");
        assert_eq!(p.damper_height_m(57), q.damper_height_m(57));
        rec.observe(&p).unwrap();
        next.observe(&q).unwrap();
    }
    assert!(peak > 0.);
    assert!(p.take_error().is_none() && q.take_error().is_none());
    assert!(rec.save(&p).unwrap() == next.save(&q).unwrap());
}

/// G5. What the observers receive never acts back on the board: visited once
/// a block they read what they read step by step, across two impacts that
/// each change the basis inside a block, and at a saved boundary.
#[test]
fn observers_visited_in_blocks_read_the_same_motion() {
    use fs_impact_strings::kernel::{Observed, continuation::Recording};
    let (desc, mut cfg) = sympathetic_fixture(900.);
    cfg.damper_guide = Some(fs_impact_strings::concert_guide());
    let mut step = LivePiano::new(&desc, cfg).unwrap();
    let mut block = step.clone();
    block.observe_in_blocks(64);
    let (mut one, mut many) = (Recording::new(&step, [1; 32]).unwrap(), Recording::new(&block, [1; 32]).unwrap());
    let (mut pressure, mut velocity) = (Vec::new(), Vec::new());
    let (mut heard, mut all) = (Observed::default(), Observed::default());
    let mut row = vec![0.0; desc.board.len()];
    let mut saved = 0;
    for n in 0..6300 {
        for p in [&mut step, &mut block] {
            match n {
                100 => p.note_on(57, 2.7).unwrap(),
                2500 => p.note_off(57),
                2611 => p.note_on(69, 1.8).unwrap(),
                _ => (),
            }
        }
        pressure.push(step.step());
        step.board_velocities(&mut row).unwrap();
        velocity.extend(row.iter().map(|v| *v as f32));
        assert_eq!(block.step(), 0.0);
        block.take_observed(&mut heard);
        all.pressure_pa.extend(&heard.pressure_pa);
        all.velocity.extend(&heard.velocity);
        let (a, b) = (step.strike_probe(57), block.strike_probe(57));
        if let (Some(a), Some(b)) = (a, b) {
            assert_eq!(a.force_n, b.force_n);
            assert!((a.bridge_m_s - b.bridge_m_s).abs() < 1e-12, "frame {n}");
        }
        let ready = [one.observe(&step).unwrap(), many.observe_block(&block, &heard.motion).unwrap()];
        assert_eq!(ready[0], ready[1], "frame {n}");
        if ready[0] {
            assert!(one.save(&step).unwrap() == many.save(&block).unwrap());
            saved += 1;
        }
    }
    block.observe_in_blocks(1);
    block.take_observed(&mut heard);
    all.pressure_pa.extend(&heard.pressure_pa);
    all.velocity.extend(&heard.velocity);
    assert!(saved > 0 && pressure.iter().any(|p| p.abs() > 0.0));
    assert!(all.pressure_pa.iter().map(|p| p[0]).eq(pressure));
    assert_eq!(all.velocity, velocity);
}

/// G1/G3. Two equal guy wires on opposite sides of a mast pull equally
/// when a separate cable shakes the head vertically. Only the fourth
/// support coordinate admits horizontal motion. Breaking symmetry by
/// shortening one guy must excite it.
#[test]
fn opposite_spans_cancel_their_axial_reactions_at_a_symmetric_support() {
    let peak = |ratio: f64| {
        let (mut desc, mut cfg) = sympathetic_fixture(2400.0);
        cfg.duplex = true;
        desc.damping = None;
        desc.board[3].bridge.fill(0.0);
        desc.bridge_axial_rows.insert(57, vec![0.0; 4]);
        desc.bridge_axial_rows.insert(69, vec![0.0, 0.0, 0.0, 0.2]);
        let guys = &mut desc.courses[1];
        guys.duplex_length_m = ratio * guys.length_m;
        let mut system = LivePiano::new(&desc, cfg).unwrap();
        system.set_sustain(1.0).unwrap();
        system.note_on(57, 3.0).unwrap();
        let mut horizontal = 0.0_f64;
        let mut q = [0.0; 4];
        for _ in 0..2400 {
            system.step();
            system.board_coordinates(&mut q);
            horizontal = horizontal.max(q[3].abs());
        }
        assert!(system.take_error().is_none());
        assert!(system.string_extension_energy_j(69).unwrap() > 0.0);
        let ledger = system.close_ledger();
        assert!(ledger.residual_j.abs() < 1e-10 * ledger.input_j);
        horizontal
    };
    let symmetric = peak(1.0);
    let asymmetric = peak(0.75);
    assert!(asymmetric > 1e-16);
    assert!(symmetric < asymmetric * 1e-8, "{symmetric:e} vs {asymmetric:e}");
}

/// G1/G3. A round guy on a flexible mast contributes two orthogonal,
/// independent scalar wave impedances. Replace its sideways component
/// by a third, separate guy projected on that axis. The head motion must
/// agree, including after an isotropic brake is applied.
#[test]
fn lateral_guy_equals_a_separate_transverse_span() {
    let (mut desc, mut cfg) = sympathetic_fixture(2400.0);
    cfg.string_stretching = None;
    cfg.lateral_bank_hz = 2400.0;
    assert!(LivePiano::new(&desc, cfg.clone()).err().unwrap().contains("lateral bridge row"));
    let side = [0.3, -0.2, 0.4, 0.9];
    desc.bridge_lateral_rows.insert(57, vec![0.0; 4]);
    desc.bridge_lateral_rows.insert(69, side.to_vec());
    let bytes = desc.board_bytes();
    assert_eq!(&bytes[..8], b"FSLPBRD3");
    let back = Description::from_board_bytes(desc.courses.clone(), &bytes).unwrap();
    assert_eq!(back.board_bytes(), bytes);
    assert_eq!(back.truncated(2).unwrap().bridge_lateral_rows[&69], side[..2]);
    let mut pair = LivePiano::new(&desc, cfg.clone()).unwrap();
    cfg.lateral_bank_hz = 0.0;
    let mut scalar = LivePiano::new(&desc, cfg.clone()).unwrap();
    let mut cross = desc.courses[1];
    cross.midi = 70;
    desc.courses.push(cross);
    for (mode, projection) in desc.board.iter_mut().zip(side) {
        mode.bridge[70 - 21] = projection;
    }
    let mut separate = LivePiano::new(&desc, cfg).unwrap();
    for system in [&mut pair, &mut separate, &mut scalar] {
        system.set_sustain(1.0).unwrap();
        system.note_on(57, 3.0).unwrap();
    }
    let (mut signal, mut error, mut effect) = (0.0, 0.0, 0.0);
    for tick in 0..2400 {
        if tick == 1200 {
            for system in [&mut pair, &mut separate, &mut scalar] {
                system.set_sustain(0.35).unwrap();
            }
        }
        let pressure = pair.step();
        error += (pressure - separate.step()).powi(2);
        effect += (pressure - scalar.step()).powi(2);
        signal += pressure.powi(2);
    }
    assert!(signal > 0.0 && effect > 1e-9 * signal);
    assert!(error < 1e-12 * signal, "{error:e} / {signal:e}");
    for system in [&mut pair, &mut separate, &mut scalar] {
        assert!(system.take_error().is_none());
        let ledger = system.close_ledger();
        assert!(ledger.residual_j.abs() < 1e-10 * ledger.input_j);
    }
    // G5. Rebuild while both transverse components are in motion.
    let mut copy = pair.clone();
    for system in [&mut pair, &mut copy] { system.note_on(69, 1.5).unwrap(); }
    for _ in 0..512 { assert_eq!(pair.step().to_bits(), copy.step().to_bits()); }
    assert!(pair.take_error().is_none());
}

fn compare_ringing(a: &mut LivePiano, b: &mut LivePiano, samples: usize) {
    let (mut difference, mut signal) = (0.0, 0.0);
    for _ in 0..samples {
        let (x, y) = (a.step(), b.step());
        difference += (x - y).powi(2);
        signal += x * x;
    }
    assert!(signal > 0.0);
    assert!(difference < 1e-12 * signal,
        "ownership changed the retained nonlinear trajectory: {difference:e} / {signal:e}");
    for piano in [a, b] {
        assert!(piano.take_error().is_none());
        let ledger = piano.close_ledger();
        assert!(ledger.residual_j.abs() < 1e-9 * ledger.input_j, "{ledger:?}");
    }
}

/// G3: a receiving string already rings nonlinearly before its key is held.
/// Borrowing a prefix or the entire bank changes only ownership, including the
/// remaining tail's geometric strain and both reciprocal termination forces.
#[test]
fn a_ringing_nonlinear_bank_and_its_active_prefix_have_the_same_trajectory() {
    let (desc, cfg) = sympathetic_fixture(2400.0);
    let mut bank = LivePiano::new(&desc, cfg).unwrap();
    bank.set_sustain(1.0).unwrap();
    bank.note_on(57, 0.8).unwrap();
    for _ in 0..2048 { bank.step(); }
    let initial_extension = bank.string_extension_energy_j(69).unwrap();
    assert!(initial_extension > 0.0, "the unplayed receiver must retain nonlinear motion");
    for grant in [1, 8] {
        let mut reference = bank.clone();
        let mut borrowed = bank.clone();
        borrowed.set_quality(grant, 2400.0, 16).unwrap();
        let union = borrowed.bank_modes() + borrowed.dynamic_modes();
        let before = borrowed.stored_energy_j();
        let work = borrowed.ledger.coupling_j;
        borrowed.silent_key_down(69).unwrap();
        borrowed.apply_pending_notes();
        assert_eq!(borrowed.bank_modes() + borrowed.dynamic_modes(), union);
        assert!((borrowed.stored_energy_j() - before).abs() < 1e-11 * before);
        assert!((borrowed.string_extension_energy_j(69).unwrap() - initial_extension).abs()
            < 1e-10 * initial_extension);
        assert_eq!(borrowed.ledger.coupling_j.to_bits(), work.to_bits());
        assert_eq!(borrowed.ledger.retired_j, 0.0);
        compare_ringing(&mut reference, &mut borrowed, 4096);
    }
}

/// G3: retiring the active prefix into an identical retained bank must keep
/// longitudinal resonance alive, then reuse it on a later physical strike.
#[test]
fn longitudinal_motion_survives_bank_retirement_and_restrike() {
    let (desc, cfg) = sympathetic_fixture(2400.0);
    let mut retire_cfg = cfg.clone();
    // Force a representation handoff as soon as the hammer is clear. The
    // bank still retains every partial of this intentionally bounded fixture.
    retire_cfg.retire_ringing_j = 1.0;
    retire_cfg.retire_damped_j = 1.0;
    let mut reference = LivePiano::new(&desc, cfg).unwrap();
    let mut retiring = LivePiano::new(&desc, retire_cfg).unwrap();
    for piano in [&mut reference, &mut retiring] {
        piano.set_sustain(1.0).unwrap();
        piano.note_on(69, 0.8).unwrap();
    }
    compare_ringing(&mut reference, &mut retiring, 12_288);
    assert!(retiring.counters.retirements > 0);
    assert_eq!(retiring.sounding_keys(), 0);
    assert_eq!(reference.sounding_keys(), 1);
    let kept = reference.string_extension_energy_j(69).unwrap();
    assert!(kept > 0.0);
    assert!((retiring.string_extension_energy_j(69).unwrap() - kept).abs() < 1e-8 * kept);
    assert!(retiring.ledger.retired_j.abs() < 1e-12 * retiring.ledger.input_j,
        "the retained bank must not discard axial storage: {:?}", retiring.ledger);
    compare_ringing(&mut reference, &mut retiring, 2048);
    for piano in [&mut reference, &mut retiring] {
        piano.note_on(69, 0.6).unwrap();
        piano.apply_pending_notes();
    }
    compare_ringing(&mut reference, &mut retiring, 2048);
}

/// G0/G4: a failed expansion must restore the old nonlinear prefix, its axial
/// coordinates, potential baseline, cached rows and energy ledger.
#[test]
fn a_refused_prefix_expansion_preserves_the_ringing_nonlinear_bank() {
    let (desc, cfg) = sympathetic_fixture(800.0);
    let mut piano = LivePiano::new(&desc, cfg).unwrap();
    piano.set_sustain(1.0).unwrap();
    piano.note_on(57, 0.8).unwrap();
    for _ in 0..2048 { piano.step(); }
    assert!(piano.string_extension_energy_j(69).unwrap() > 0.0);
    let mut reference = piano.clone();
    let before = piano.stored_energy_j();
    let work = piano.ledger.coupling_j;
    piano.fail_next_rebuild();
    piano.silent_key_down(69).unwrap();
    piano.apply_pending_notes();
    assert!(piano.take_error().is_some());
    assert_eq!(piano.stored_energy_j().to_bits(), before.to_bits());
    assert_eq!(piano.ledger.coupling_j.to_bits(), work.to_bits());
    assert_eq!(piano.string_extension_energy_j(69).unwrap().to_bits(),
        reference.string_extension_energy_j(69).unwrap().to_bits());
    for _ in 0..4096 {
        assert_eq!(piano.step().to_bits(), reference.step().to_bits());
    }
}

/// G0/G3. A guy cable between an anchor and a moving support. At the
/// zero crossing the transverse energy is kinetic: that cable is not at
/// rest. At zero transverse amplitude a displaced anchor still loads the
/// EA/L spring even if no axial resonance falls in band: that cable may
/// sleep, and pulls on as before.
#[test]
fn a_cable_sleeps_at_zero_deflection_only_without_speed_and_keeps_its_load() {
    use refmods::linear::string_stretching::{Material, WaveMaterial};
    let mut span = stretch_adapter::Stretch::new(
        Material { axial_rigidity_n: 100_000., maximum_slope: 0.1 },
        Some(WaveMaterial { bandwidth_hz: 100., mode_cap: 1, damping_ratio: 0.01, maximum_strain: 0.01 }),
        1., 0.01, 100., 1, RATE,
    ).unwrap();
    assert_eq!(span.axial_modes(), 0);
    let dt = 0.5 / f64::from(RATE);
    for (speed, extension) in [(0.002, 0.), (0., 1e-6), (0., -1e-6)] {
        let mut moving = span.clone();
        let kick = moving.step_gated(&[0.], &[0.], 0., extension, dt, &mut [speed], false, 1e-6).unwrap();
        assert_eq!(moving.is_dormant(), speed == 0., "v={speed}, extension={extension}");
        assert!(kick.retired.abs() < 1e-22);
        assert!((kick.axial_reaction - 100_000. * extension).abs() < 1e-15);
        let stored = moving.stored(&[0.], &[0.], 0., extension);
        assert!((stored - 50_000. * extension * extension).abs() < 1e-18);
        if moving.is_dormant() {
            let held = moving.hold(extension);
            assert!((held.axial_reaction - 100_000. * extension).abs() < 1e-15);
            assert!(held.work.abs() < 1e-22 && held.loss == 0.);
        }
    }
    span.step_gated(&[0.], &[0.], 0., 0., dt, &mut [0.], false, 1e-6).unwrap();
    assert!(span.is_dormant());
}

/// G0/G3/G5: amplitude-gated dormancy (`stretch_dormancy_ratio = 1e-6`) holds
/// quiet silent-bank segments dormant at rest, wakes struck plain-steel strings
/// cleanly, sleeps decaying strings back into dormancy, stays bit-identical
/// across `clone()`, and closes the energy ledger to roundoff.
#[test]
fn amplitude_gate_sleeps_silent_bank_and_decaying_strings_closing_ledger() {
    let desc = Description::embedded().unwrap();
    let waves = plain_steel_waves_spec(&desc.courses, 10_000.0, 0.01, 0.05);
    // Negative or non-finite dormancy ratios must refuse cleanly.
    for bad in [-1e-6, f64::NAN, f64::INFINITY] {
        let mut bad_cfg = Config::live(RATE);
        bad_cfg.string_stretching = Some(waves.clone());
        bad_cfg.stretch_dormancy_ratio = bad;
        assert!(LivePiano::new(&desc, bad_cfg).is_err(), "ratio {bad:?} must refuse");
    }

    let mut cfg = Config::live(RATE);
    cfg.silent_bank_hz = 600.0;
    cfg.string_stretching = Some(waves);
    cfg.stretch_dormancy_ratio = 1e-6;
    let mut piano = LivePiano::new(&desc, cfg).unwrap();
    assert_eq!(piano.stretch_waves_keys(), 68);
    assert_eq!(piano.stretch_active_segments(), 0);
    assert!(
        piano.stretch_dormant_segments() >= 90,
        "silent-bank plain-steel segments must start dormant, got {}",
        piano.stretch_dormant_segments()
    );
    let info = fs_impact_strings::describe(&piano);
    assert!(info.contains("\"stringStretchingSelected\":true"), "{info}");
    assert!(info.contains("\"stretchWavesKeys\":68"), "{info}");
    assert!(info.contains("\"stretchLinearKeys\":20"), "{info}");
    assert!(info.contains("\"stretchDormancyRatio\":1e-6"), "{info}");

    // Strike A3 at 4.5 m/s: its speaking strings wake promptly while the
    // quiet silent-bank keys stay dormant.
    piano.note_on(57, 4.5).unwrap();
    let mut copy = piano.clone();
    let mut peak_active = 0usize;
    for i in 0..4800 {
        if i == 1200 {
            piano.note_off(57);
            copy.note_off(57);
        }
        let a = piano.step();
        let b = copy.step();
        assert_eq!(a.to_bits(), b.to_bits(), "clone diverged at sample {i}");
        peak_active = peak_active.max(piano.stretch_active_segments());
    }
    assert!(peak_active >= 3, "A3 speaking strings must wake on strike, peak_active={peak_active}");
    assert!(
        piano.stretch_dormant_segments() >= 80,
        "most silent-bank segments should remain dormant during isolated A3"
    );
    assert!(piano.take_error().is_none());
    let loud_ledger = piano.close_ledger();
    assert!(
        loud_ledger.residual_j.abs() < 1e-12 * loud_ledger.input_j,
        "loud gated ledger must close to roundoff: {loud_ledger:?}"
    );

    // A softer strike (0.5 m/s, dT/T ~ 2.5e-5 > 1e-6) wakes A3's speaking
    // strings and then sleeps them back to dormancy once damped below 2.5e-7.
    let mut soft_cfg = Config::live(RATE);
    soft_cfg.silent_bank_hz = 600.0;
    soft_cfg.string_stretching = Some(plain_steel_waves_spec(&desc.courses, 10_000.0, 0.01, 0.05));
    soft_cfg.stretch_dormancy_ratio = 1e-6;
    let mut soft = LivePiano::new(&desc, soft_cfg).unwrap();
    soft.note_on(57, 0.5).unwrap();
    let mut soft_peak = 0usize;
    for i in 0..48_000 {
        if i == 1200 {
            soft.note_off(57);
        }
        soft.step();
        soft_peak = soft_peak.max(soft.stretch_active_segments());
        if i > 1200 && soft_peak >= 3 && soft.stretch_active_segments() == 0 {
            break;
        }
    }
    assert!(soft_peak >= 3, "0.5 m/s A3 must wake speaking strings, got {soft_peak}");
    assert_eq!(
        soft.stretch_active_segments(),
        0,
        "damped A3 segments should return to dormancy after decay"
    );
    assert!(soft.take_error().is_none());
    let ledger = soft.close_ledger();
    assert!(
        ledger.residual_j.abs() < 1e-12 * ledger.input_j,
        "gated sleep ledger must close to roundoff: {ledger:?}"
    );
}

/// Band share `2-4 kHz` relative to `50 Hz-16 kHz` [dB] via real DFT on a
/// uniform time series sampled at `RATE` (exact Parseval band energies).
fn band_share_2_4khz_db(samples: &[f64]) -> f64 {
    use std::f64::consts::TAU;
    let n = samples.len();
    let df = f64::from(RATE) / n as f64;
    let k_lo = (50.0 / df).ceil() as usize;
    let k_hi = (16_000.0 / df).floor() as usize;
    let k_2k = (2_000.0 / df).ceil() as usize;
    let k_4k = (4_000.0 / df).floor() as usize;
    // Hann window removes step-edge leakage identically on reference and live.
    let inv_n = 1.0 / (n.saturating_sub(1).max(1) as f64);
    let windowed: Vec<f64> = samples
        .iter()
        .enumerate()
        .map(|(i, &x)| x * 0.5 * (1.0 - (TAU * i as f64 * inv_n).cos()))
        .collect();
    // Evaluate bin energies via Goertzel recursion (O(N) per bin, exact).
    let bin_power = |k: usize| -> f64 {
        let w = TAU * k as f64 / n as f64;
        let coeff = 2.0 * w.cos();
        let (mut s1, mut s2) = (0.0_f64, 0.0_f64);
        for &x in &windowed {
            let s0 = x + coeff * s1 - s2;
            s2 = s1;
            s1 = s0;
        }
        (s1 * s1 + s2 * s2 - coeff * s1 * s2).max(0.0)
    };
    let (mut total, mut band) = (0.0_f64, 0.0_f64);
    for k in k_lo..=k_hi {
        let p = bin_power(k);
        total += p;
        if (k_2k..=k_4k).contains(&k) {
            band += p;
        }
    }
    10.0 * (band / total.max(1e-300)).log10()
}

/// G1/G3 (frankensim-9117h): live A3 with longitudinal waves at 4.5 and 8.0 m/s
/// matches the offline reference engine's 2-4 kHz energy share within 0.5 dB,
/// both ungated and with the browser's `1e-6` dormancy gate.
#[test]
fn a3_waves_2_to_4khz_share_matches_reference_at_4p5_and_8_m_s() {
    let (course, desc) = single(57);
    let text = plain_steel_waves_spec(&[course], 10_000.0, 0.01, 0.05);
    let samples = 4800; // 0.1 s (df = 10 Hz, clean 2-4 kHz / 50 Hz-16 kHz resolution)
    for velocity in [4.5, 8.0] {
        let material = steinway_scale::hammer_material(&course).unwrap();
        let mut reference = engine::Instrument::new_with_string_damping(
            vec![course],
            &desc.board,
            RATE,
            1,
            256,
            true,
            vec![material],
            Some(steinway_scale::link_geometry()),
            None,
            None,
            false,
        )
        .unwrap();
        if let Some(c) = &desc.damping {
            reference.configure_bare_board_damping(c).unwrap();
        }
        let mut material_spec = Specification::read(&text, &[course]).unwrap();
        let rows = material_spec
            .waves
            .keys()
            .map(|&key| (key, desc.bridge_axial_rows[&key].clone()))
            .collect();
        material_spec.set_bridge_axial_rows(rows).unwrap();
        reference.configure_string_stretching(&material_spec).unwrap();
        reference.note_on(57, velocity).unwrap();
        let row = reference.bank.strings[0].bridge.clone();
        let n = reference.bank.modes.len();
        let ref_v: Vec<f64> = (0..samples)
            .map(|_| {
                reference.step().unwrap();
                row.iter().zip(&reference.bank.v[n..]).map(|(g, v)| g * v).sum()
            })
            .collect();
        let ref_db = band_share_2_4khz_db(&ref_v);

        for dormancy in [0.0, 1e-6] {
            let mut cfg = config(Some(text.clone()));
            cfg.stretch_dormancy_ratio = dormancy;
            let mut live = LivePiano::new(&desc, cfg).unwrap();
            live.note_on(57, velocity).unwrap();
            live.apply_pending_notes();
            let live_v = bridge_velocities(&mut live, 57, samples);
            let live_db = band_share_2_4khz_db(&live_v);
            assert!(
                (live_db - ref_db).abs() < 0.5,
                "A3 v={velocity} m/s dormancy={dormancy:e}: live {live_db:.3} dB vs ref {ref_db:.3} dB"
            );
            let ledger = live.close_ledger();
            assert!(ledger.residual_j.abs() < 1e-12 * ledger.input_j, "{ledger:?}");
        }
    }
}
