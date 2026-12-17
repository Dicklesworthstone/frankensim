//! Stateful bow performance: real modal physics, no synthetic signal generator.
use fs_couple::bowed_string::runtime::{BowedRenderOutcome, BowedSample, BowedStringState};
use fs_couple::bowed_string::{
    BowGesture, BowedRunConfig, BowedRunError, BowedStringCard, FrictionIsland, Termination,
    run_bowed,
};
use fs_couple::stribeck_friction::StribeckFriction;
use fs_exec::CancelGate;

fn config() -> BowedRunConfig {
    BowedRunConfig {
        card: BowedStringCard {
            length_m: 0.65,
            tension_n: 60.0,
            linear_density_kg_m: 6.0e-4,
            bending_stiffness_n_m2: 0.0,
            viscous_bending_n_m2_s: 0.0,
            mode_count: 16,
            zetas: (0..16)
                .map(|k| 1.0e-3 * (1.0 + 0.55 * f64::from(k)))
                .collect(),
            sample_rate_hz: 48_000,
        },
        island: FrictionIsland::Stribeck(StribeckFriction::try_new(0.8, 0.4, 0.04, 0.04).unwrap()),
        gesture: BowGesture::admit(0.45, 3.9, 0.11).unwrap(),
        steps: 1024,
        subsamples: 16,
        termination: Termination::Rigid,
        listener_m: 1.0,
    }
}

fn mechanical_bits(sample: BowedSample) -> [u64; 8] {
    [
        sample.bow_point_velocity_m_s.to_bits(),
        sample.relative_velocity_m_s.to_bits(),
        sample.bridge_force_n.to_bits(),
        sample.total_modal_energy_j.to_bits(),
        sample.string_work_j.to_bits(),
        sample.string_viscous_loss_j.to_bits(),
        sample
            .body_volume_velocity_m3_s
            .unwrap_or_default()
            .to_bits(),
        sample.radiated_pressure_pa.unwrap_or_default().to_bits(),
    ]
}

#[test]
fn batch_and_block_collectors_preserve_every_endpoint() {
    let cfg = config();
    let batch = run_bowed(&cfg).unwrap();
    assert!(batch.bridge_force_n.iter().any(|v| v.abs() > 1e-8));
    for partition in [1, 37, 256, 1024] {
        let mut state = BowedStringState::new(&cfg, 1024).unwrap();
        let mut samples = vec![BowedSample::default(); cfg.steps];
        for block in samples.chunks_mut(partition) {
            state.block(block).unwrap();
        }
        for (i, sample) in samples.iter().enumerate() {
            assert_eq!(
                sample.bow_point_velocity_m_s.to_bits(),
                batch.bow_point_velocity_m_s[i].to_bits()
            );
            assert_eq!(
                sample.relative_velocity_m_s.to_bits(),
                batch.relative_velocity_m_s[i].to_bits()
            );
            assert_eq!(
                sample.bridge_force_n.to_bits(),
                batch.bridge_force_n[i].to_bits()
            );
            assert_eq!(sample.radiated_pressure_pa, None);
        }
        assert_eq!(state.samples_rendered(), cfg.steps as u64);
        assert_eq!(
            state.total_modal_energy_j().to_bits(),
            batch.final_total_energy_j.to_bits()
        );
        assert_eq!(
            state.peak_modal_energy_j().to_bits(),
            batch.peak_total_energy_j.to_bits()
        );
    }
}

#[test]
fn first_sample_matches_independent_oscillator_solution() {
    let mut cfg = config();
    cfg.card.mode_count = 1;
    cfg.card.zetas = vec![0.01];
    cfg.subsamples = 1;
    cfg.gesture = BowGesture::admit(0.2, 1.0, 0.2).unwrap();
    cfg.island = FrictionIsland::ViscousOnly {
        viscous_n_s_per_m: 0.01,
    };
    let kappa = core::f64::consts::PI / cfg.card.length_m;
    let omega = kappa * (cfg.card.tension_n / cfg.card.linear_density_kg_m).sqrt();
    let decay = 0.01 * omega;
    let wd = (omega * omega - decay * decay).sqrt();
    let norm = (cfg.card.linear_density_kg_m * cfg.card.length_m * 0.5).sqrt();
    let phi = (core::f64::consts::PI * 0.2).sin() / norm;
    let dt = 1.0 / 48_000.0;
    // v(dt)=unit_v*phi*traction and traction=c*(speed-phi*v(dt)).
    // Eliminate traction with the exact held-force oscillator response.
    let unit_v = (-decay * dt).exp() * (wd * dt).sin() / wd;
    let traction = 0.01 * 0.2 / (1.0 + 0.01 * phi * phi * unit_v);
    let force = traction * phi;
    let q = force / (omega * omega)
        * (1.0 - (-decay * dt).exp() * ((wd * dt).cos() + decay / wd * (wd * dt).sin()));
    let v = force * unit_v;
    let sample = BowedStringState::new(&cfg, 1).unwrap().step().unwrap();
    assert!((sample.bow_point_velocity_m_s - phi * v).abs() < 1e-12);
    assert!((sample.bridge_force_n - cfg.card.tension_n * kappa / norm * q).abs() < 1e-12);
    assert!((sample.total_modal_energy_j - 0.5 * (v * v + omega * omega * q * q)).abs() < 1e-16);
}

/// G1: the original bow runtime accepts each affine shared law and drives its
/// original exact oscillator with the independently eliminated contact force.
#[test]
fn affine_bow_laws_match_the_original_modal_load_line() {
    for slope in [None, Some(-0.25), Some(0.25)] {
        let mut cfg = config();
        cfg.card.mode_count = 1;
        cfg.card.zetas = vec![0.0];
        cfg.subsamples = 1;
        cfg.gesture = BowGesture::admit(0.2, 0.025, 0.2).unwrap();
        cfg.island = FrictionIsland::Constitutive(match slope {
            None => fs_tribo::FrictionLaw::Coulomb { static_mu: 0.8, kinetic_mu: 0.2 },
            Some(slope_per_speed) => fs_tribo::FrictionLaw::VelocityDependent {
                static_mu: 0.8, mu_zero: 0.2, slope_per_speed,
            },
        });
        let kappa = core::f64::consts::PI / cfg.card.length_m;
        let omega = kappa * (cfg.card.tension_n / cfg.card.linear_density_kg_m).sqrt();
        let norm = (cfg.card.linear_density_kg_m * cfg.card.length_m * 0.5).sqrt();
        let phi = (core::f64::consts::PI * 0.2).sin() / norm;
        let unit_v = (omega / 48000.0).sin() / omega;
        let mobility = phi * phi * unit_v;
        let relative = (0.2 - mobility * 0.025 * 0.2)
            / (1.0 + mobility * 0.025 * slope.unwrap_or(0.0));
        let traction = 0.025 * (0.2 + slope.unwrap_or(0.0) * relative);
        let sample = BowedStringState::new(&cfg, 1).unwrap().step().unwrap();
        assert!((sample.relative_velocity_m_s - relative).abs() < 1e-13);
        assert!((sample.bow_point_velocity_m_s - mobility * traction).abs() < 1e-13);
        assert_eq!(sample.contact.branch,
            fs_couple::stribeck_friction::ContactBranch::SlidingLow { positive: true });
        assert_eq!((sample.contact.roots, sample.contact.selected), (1, 0));
        assert!(sample.total_modal_energy_j > 0.0);
    }
}

#[test]
fn lifting_bow_preserves_ringdown_and_removes_even_viscous_contact() {
    let mut cfg = config();
    cfg.island = FrictionIsland::ViscousOnly {
        viscous_n_s_per_m: 0.01,
    };
    let mut a = BowedStringState::new(&cfg, 512).unwrap();
    let mut b = BowedStringState::new(&cfg, 512).unwrap();
    for _ in 0..512 {
        a.step().unwrap();
        b.step().unwrap();
    }
    let energy = a.total_modal_energy_j();
    assert!(energy > 1e-10);
    a.set_bow(9.0, 0.0, 0.11).unwrap();
    b.set_bow(-9.0, 0.0, 0.11).unwrap();
    assert_eq!(a.total_modal_energy_j().to_bits(), energy.to_bits());
    assert_eq!(a.samples_rendered(), 512);
    let mut previous = energy;
    let mut audible_motion = false;
    for _ in 0..512 {
        let x = a.step().unwrap();
        let y = b.step().unwrap();
        assert_eq!(x.bridge_force_n.to_bits(), y.bridge_force_n.to_bits());
        assert_eq!(
            x.bow_point_velocity_m_s.to_bits(),
            y.bow_point_velocity_m_s.to_bits()
        );
        assert_eq!(
            x.total_modal_energy_j.to_bits(),
            y.total_modal_energy_j.to_bits()
        );
        assert!(x.total_modal_energy_j <= previous + 1e-12 * energy);
        previous = x.total_modal_energy_j;
        audible_motion |= x.bow_point_velocity_m_s.abs() > 1e-8;
    }
    assert!(audible_motion, "release must not silence the string");
}

#[test]
fn bow_reversal_station_change_and_reentry_do_not_reset_physics() {
    let render = |partition: usize| {
        let mut state = BowedStringState::new(&config(), 512).unwrap();
        let mut samples = Vec::new();
        for (v, force, station) in [(0.45, 3.9, 0.11), (0.0, 0.0, 0.11), (-0.3, 2.0, 0.2)] {
            let before = state.total_modal_energy_j().to_bits();
            state.set_bow(v, force, station).unwrap();
            assert_eq!(before, state.total_modal_energy_j().to_bits());
            let mut phase = vec![BowedSample::default(); 512];
            for block in phase.chunks_mut(partition) {
                state.block(block).unwrap();
            }
            samples.extend(phase.into_iter().map(mechanical_bits));
        }
        samples
    };
    assert_eq!(render(512), render(37));
}

#[test]
fn cancelled_state_resumes_without_restarting_contact() {
    let cfg = config();
    let mut state = BowedStringState::new(&cfg, 37).unwrap();
    let mut prefix = vec![BowedSample::default(); 83];
    assert_eq!(
        state
            .render_under_gate(&CancelGate::new(), &mut prefix, 37)
            .unwrap(),
        BowedRenderOutcome::Completed { samples: 83 }
    );
    let before = state.total_modal_energy_j().to_bits();
    let sentinel = BowedSample {
        bridge_force_n: 12345.0,
        ..BowedSample::default()
    };
    let mut suffix = vec![sentinel; 119];
    let cancelled = CancelGate::new();
    cancelled.request();
    assert_eq!(
        state
            .render_under_gate(&cancelled, &mut suffix, 37)
            .unwrap(),
        BowedRenderOutcome::Cancelled { samples: 0 }
    );
    assert_eq!(suffix, vec![sentinel; 119]);
    assert_eq!(state.samples_rendered(), 83);
    assert_eq!(state.total_modal_energy_j().to_bits(), before);
    state
        .render_under_gate(&CancelGate::new(), &mut suffix, 37)
        .unwrap();
    let mut direct = BowedStringState::new(&cfg, 202).unwrap();
    let mut expected = vec![BowedSample::default(); 202];
    direct.block(&mut expected).unwrap();
    prefix.extend(suffix);
    assert_eq!(
        prefix.into_iter().map(mechanical_bits).collect::<Vec<_>>(),
        expected
            .into_iter()
            .map(mechanical_bits)
            .collect::<Vec<_>>()
    );
}

#[test]
fn invalid_controls_and_blocks_are_transactional() {
    let mut state = BowedStringState::new(&config(), 8).unwrap();
    let mut direct = BowedStringState::new(&config(), 8).unwrap();
    state.step().unwrap();
    direct.step().unwrap();
    for (v, force, station) in [
        (f64::NAN, 1.0, 0.1),
        (0.1, -1.0, 0.1),
        (0.1, f64::INFINITY, 0.1),
        (0.1, 1.0, 1.0),
        (0.1, 1.0, 0.0),
    ] {
        assert!(state.set_bow(v, force, station).is_err());
    }
    assert!(state.block(&mut []).is_err());
    let sentinel = BowedSample {
        bridge_force_n: 123.0,
        ..BowedSample::default()
    };
    let mut out = [sentinel; 9];
    assert!(state.block(&mut out).is_err());
    assert_eq!(out, [sentinel; 9]);
    let mut pressure = [123.0; 8];
    assert!(state.pressure_block(&mut pressure).is_err());
    assert_eq!(pressure, [123.0; 8]);
    for _ in 0..8 {
        assert_eq!(
            mechanical_bits(state.step().unwrap()),
            mechanical_bits(direct.step().unwrap())
        );
    }
}

#[test]
fn failed_substep_poisons_voice_and_prevents_partial_resume() {
    let mut cfg = config();
    cfg.island = FrictionIsland::ViscousOnly {
        viscous_n_s_per_m: f64::MAX,
    };
    let mut state = BowedStringState::new(&cfg, 8).unwrap();
    assert!(state.step().is_err());
    assert!(matches!(state.step(), Err(BowedRunError::Poisoned)));
    assert!(matches!(
        state.set_bow(0.0, 0.0, 0.11),
        Err(BowedRunError::Poisoned)
    ));
    let mut untouched = [BowedSample::default(); 8];
    assert!(matches!(
        state.block(&mut untouched),
        Err(BowedRunError::Poisoned)
    ));
    assert_eq!(untouched, [BowedSample::default(); 8]);
}

mod transition {
    use super::{
        BowedRunError, BowedSample, BowedStringState, FrictionIsland, config, mechanical_bits,
    };
    use fs_couple::bowed_string::runtime::schedule::{
        BowedScheduleError, ScheduledBowedRenderer, file,
    };
    use fs_scenario::gesture::{
        GestureEvent, GestureSchedule, GestureTarget, GestureTrack, GestureValue,
    };

    fn bow(velocity_m_per_s: f64, normal_force_n: f64, station: f64) -> GestureValue {
        GestureValue::Bow {
            velocity_m_per_s,
            normal_force_n,
            station,
        }
    }

    // G3/G5. Keep the Explorer A3 string, friction, body and acoustic delay.
    // Compare the same signed return stroke after motion, silence and a cold start.
    fn cello_reversal(
        change_ms: usize,
        ramp_ms: usize,
        window_ms: usize,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let card = include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../data/instruments/descriptions/cello/arco-open-A3.performance"
        ));
        let (header, score) = card
            .split_once("\nschedule\n")
            .ok_or("missing A3 schedule")?;
        let source = GestureSchedule::from_canonical_bytes(score.as_bytes())?;
        let mut track = source.tracks()[0].clone();
        let GestureValue::Bow {
            velocity_m_per_s,
            normal_force_n,
            station,
        } = track.events[0].value.clone()
        else {
            return Err("expected an A3 bow stroke".into());
        };
        let ramp = ramp_ms as f64 / 1000.0;
        track.events[0].transition_s = ramp;
        track.events[1].value = bow(-velocity_m_per_s, 0.0, station);
        track.events.insert(
            1,
            GestureEvent {
                time_s: (change_ms - ramp_ms) as f64 / 1000.0,
                transition_s: ramp,
                value: track.initial.clone(),
            },
        );
        track.events.insert(
            2,
            GestureEvent {
                time_s: change_ms as f64 / 1000.0,
                transition_s: ramp,
                value: bow(-velocity_m_per_s, normal_force_n, station),
            },
        );
        let score = GestureSchedule::try_new(source.control_rate_hz, vec![track])?;
        let mut input = format!("{header}\nschedule\n").into_bytes();
        input.extend(score.to_canonical_bytes());
        let renderer = file::BowedPerformance::from_bytes(&input, 4096)?.into_renderer();
        let mut played = renderer
            .context()
            .bowed_performance(0)
            .ok_or("A3 performance missing from renderer")?
            .fork()?;
        let mut cold = played.state().clone();
        let mut rested = played.state().clone();
        let change = change_ms * 48;
        let mut scratch = vec![BowedSample::default(); 4096];
        for start in (0..change).step_by(4096) {
            let block = &mut scratch[..4096.min(change - start)];
            played.block(block)?;
            rested.block(block)?;
        }
        let initial = played.state().total_modal_energy_j();
        assert!(initial > 0.0);
        assert_eq!(rested.total_modal_energy_j(), 0.0);
        let mut resumed = played.fork()?;
        let mut direct = vec![BowedSample::default(); window_ms * 48];
        played.block(&mut direct)?;
        let mut split = vec![BowedSample::default(); direct.len()];
        for block in split.chunks_mut(37) {
            resumed.block(block)?;
        }
        assert_eq!(played.pending_controls(), resumed.pending_controls());
        // Replay the compiled controls verbatim. Re-timing a decimal ramp at
        // zero can change its sampled speed by a few ulps.
        let mut controls = played
            .applied_controls()
            .iter()
            .filter(|c| c.sample >= change as u64)
            .peekable();
        assert_eq!(controls.peek().unwrap().sample, change as u64);
        let (mut work, mut heat, mut contrast) = (0.0, 0.0, 0.0);
        let mut before = initial;
        for (i, (&a, b)) in direct.iter().zip(split).enumerate() {
            assert_eq!(mechanical_bits(a), mechanical_bits(b));
            assert_eq!(a, b);
            if let Some(c) = controls.next_if(|c| c.sample == (change + i) as u64) {
                for voice in [&mut cold, &mut rested] {
                    voice.set_bow(c.velocity_m_s, c.normal_force_n, c.station)?;
                }
            }
            let fresh = cold.step()?;
            assert_eq!(fresh, rested.step()?);
            let delta = a.radiated_pressure_pa.unwrap() - fresh.radiated_pressure_pa.unwrap();
            contrast += delta * delta;
            let after = a.total_modal_energy_j;
            let defect = (after - before) - (a.string_work_j - a.string_viscous_loss_j);
            let scale = before + after + a.string_work_j.abs() + a.string_viscous_loss_j;
            assert!(a.string_viscous_loss_j >= 0.0);
            assert!(
                defect.abs() <= 16.0 * 256.0 * f64::EPSILON * scale,
                "{i}: {defect} J"
            );
            work += a.string_work_j;
            heat += a.string_viscous_loss_j;
            before = after;
        }
        let rms = (contrast / direct.len() as f64).sqrt();
        assert!(rms > 0.0 && heat > 0.0 && work != 0.0);
        eprintln!(
            "A3 after {change} frames, {} return frames: initial={initial:e} J, \
            work={work:e} J, loss={heat:e} J, final={before:e} J, contrast={rms:e} Pa RMS",
            direct.len()
        );
        Ok(())
    }

    #[test]
    fn predecessor_survives_transition() -> Result<(), Box<dyn std::error::Error>> {
        cello_reversal(12, 4, 8)
    }

    #[test]
    #[ignore = "full Explorer timing, 60,000 samples per history at 90 modes and 16 substeps"]
    fn predecessor_survives_transition_explorer() -> Result<(), Box<dyn std::error::Error>> {
        cello_reversal(1250, 150, 80)
    }

    // G3 negative control. Let a damped mode ring down for more than 40
    // amplitude time constants without resetting or injecting any motion.
    #[test]
    fn predecessor_fades_after_a_long_lift() {
        let mut cfg = config();
        cfg.card.mode_count = 1;
        cfg.card.zetas = vec![0.1];
        cfg.subsamples = 1;
        let mut voice = BowedStringState::new(&cfg, 1).unwrap();
        let mut cold = voice.clone();
        for _ in 0..96 {
            voice.step().unwrap();
        }
        let initial = voice.total_modal_energy_j();
        assert!(initial > 0.0);
        voice.set_bow(0.0, 0.0, 0.11).unwrap();
        let mut heat = 0.0;
        for _ in 0..14_400 {
            let frame = voice.step().unwrap();
            assert_eq!(frame.string_work_j, 0.0);
            heat += frame.string_viscous_loss_j;
        }
        assert!(voice.total_modal_energy_j() < initial * f64::EPSILON * f64::EPSILON);
        assert!((heat - initial).abs() <= 14_400.0 * f64::EPSILON * initial);
        for state in [&mut voice, &mut cold] {
            state.set_bow(-0.3, 2.0, 0.11).unwrap();
        }
        for _ in 0..96 {
            let a = voice.step().unwrap();
            let b = cold.step().unwrap();
            assert!((a.bridge_force_n - b.bridge_force_n).abs() <= 1e-12 * cfg.card.tension_n);
        }
    }

    #[test]
    fn failed_callback_cannot_fork() {
        let mut cfg = config();
        cfg.island = FrictionIsland::ViscousOnly {
            viscous_n_s_per_m: f64::MAX,
        };
        let schedule = GestureSchedule::try_new(
            1000,
            vec![GestureTrack {
                id: "bow".into(),
                target: GestureTarget::BowStroke { string: 0 },
                initial: bow(0.45, 3.9, 0.11),
                events: Vec::new(),
            }],
        )
        .unwrap();
        let mut render = ScheduledBowedRenderer::new(
            BowedStringState::new(&cfg, 8).unwrap(),
            &schedule,
            "bow",
            8,
            1000,
            64,
        )
        .unwrap();
        assert!(render.block(&mut [BowedSample::default(); 8]).is_err());
        assert!(matches!(
            render.fork(),
            Err(BowedScheduleError::Voice(BowedRunError::Poisoned))
        ));
    }
}
