//! G0/G5 tests for the open `Voice` trait and dimensioned generic controls
//! (IRP M5.4-W1, bead `frankensim-irp-v5-instrument-realism-pexfp.173`).

use core::any::Any;

#[cfg(feature = "resolved-spatial")]
use fs_couple::bowed_string::runtime::BowedStringState;
#[cfg(feature = "resolved-spatial")]
use fs_couple::bowed_string::runtime::schedule::ScheduledBowedRenderer;
#[cfg(feature = "resolved-spatial")]
use fs_couple::bowed_string::{
    BowGesture, BowedRunConfig, BowedStringCard, FrictionIsland, Termination as BowTermination,
};
use fs_couple::modal_acoustic_time::{
    ModalAcousticMode, ModalAcousticState, ModalAcousticTimeBudget, ModalAcousticTimeModel,
};
use fs_couple::pcm_wav::observation::ensemble::{PressureEnsemble, PressureEnsembleConfig};
use fs_couple::pcm_wav::observation::{DecimatedRenderer, PressureRenderer};
use fs_couple::render::schedule::force::coupled::contact::friction::{
    FrictionDrive, FrictionModalSystem, ModalFrictionConfig, ModalFrictionPort,
};
use fs_couple::render::schedule::force::coupled::contact::multiple::{
    MultiContactConfig, MultiContactModalSystem,
};
use fs_couple::render::schedule::force::coupled::contact::{
    ContactModalSystem, ModalContact, ModalContactConfig,
};
use fs_couple::render::schedule::force::coupled::render::CoupledModalVoice;
use fs_couple::render::schedule::force::coupled::render::contact::ContactModalVoice;
use fs_couple::render::schedule::force::coupled::render::contact::multiple::MultiContactModalVoice;
use fs_couple::render::schedule::force::coupled::render::friction::FrictionModalVoice;
use fs_couple::render::schedule::force::coupled::{
    CoupledModalSystem, ModalAttachment, ModalConnection, ModalCouplingConfig,
};
use fs_couple::render::schedule::force::ensemble::{EnsembleConfig, EnsembleRenderer};
use fs_couple::render::schedule::{ScheduledControl, ScheduledRenderer};
use fs_couple::render::{
    CompactPlateVoice, Control, ControlDelta, ControlDimension, ControlSpec, ControlTarget,
    GestureValue, ModalStringVoice, PORT_BLOWING_PRESSURE, PORT_FRICTION_DRIVE, PORT_MODAL_FORCE,
    PORT_PLATE_FORCE, PORT_REED_CLOSING_FORCE, PlateVoiceConfig, ReedBoreVoice, RenderContext,
    RenderError, RenderVoice, Voice,
};
#[cfg(feature = "resolved-spatial")]
use fs_couple::stribeck_friction::StribeckFriction;
use fs_couple::thin_plate::{CompactBody, PlateBank};
use fs_dcontact::Obstacle;
use fs_duct::{Duct, Segment, Termination};
use fs_exec::CancelGate;
use fs_material::gas::{GasSpec, GasState};
use fs_math::c64::C64;
use fs_math::dd::Dd;
use fs_qty::{Force, Pressure, Velocity};
#[cfg(feature = "resolved-spatial")]
use fs_scenario::gesture::{
    GestureEvent, GestureSchedule, GestureTarget, GestureTrack,
    GestureValue as ScenarioGestureValue,
};
use fs_scenario::{BeatingReed, RadiatingPlate};
use fs_tribo::FrictionLaw;

const RATE: u32 = 48_000;
const BLOCK: usize = 64;

fn air() -> GasState {
    GasState::try_new(&GasSpec::dry_air_ussa1976(), 293.15, 101_325.0).expect("dry air")
}

fn clarinet_duct() -> Duct {
    Duct {
        segments: vec![Segment::Cylinder {
            radius: 0.0022,
            length: 0.50,
        }],
    }
}

fn static_reed() -> BeatingReed {
    BeatingReed {
        rest_opening_m: 4.0e-4,
        width_m: 0.013,
        closing_pressure_pa: 6_000.0,
        blowing_pressure_pa: 2_800.0,
        attack_s: 0.004,
        mass_kg: 0.0,
        stiffness_n_m: 0.0,
        damping_ratio: 0.35,
    }
}

fn massive_reed() -> BeatingReed {
    BeatingReed {
        rest_opening_m: 4.0e-4,
        width_m: 0.013,
        closing_pressure_pa: 6_000.0,
        blowing_pressure_pa: 2_800.0,
        attack_s: 0.0,
        mass_kg: 1.5e-5,
        stiffness_n_m: 800.0,
        damping_ratio: 0.25,
    }
}

fn make_reed_voice(reed: BeatingReed) -> ReedBoreVoice {
    ReedBoreVoice::new(
        &clarinet_duct(),
        &air(),
        reed,
        Termination::UnflangedOpen,
        PlateBank::default(),
        1.0,
        RATE,
        4_800,
        None,
    )
    .expect("reed voice admits")
}

fn make_modal_string_voice() -> ModalStringVoice {
    let mut model = ModalAcousticTimeModel::try_new(
        RATE,
        vec![
            ModalAcousticMode {
                angular_frequency_rad_s: core::f64::consts::TAU * 330.0,
                damping_ratio: 0.01,
                pressure_per_modal_velocity: C64::new(1.0, 0.0),
            },
            ModalAcousticMode {
                angular_frequency_rad_s: core::f64::consts::TAU * 660.0,
                damping_ratio: 0.015,
                pressure_per_modal_velocity: C64::new(0.4, 0.0),
            },
        ],
        ModalAcousticTimeBudget::audible_reference(),
    )
    .expect("modal model admits");
    model
        .restore_states(&[
            ModalAcousticState {
                displacement_m_sqrt_kg: 0.0,
                velocity_m_sqrt_kg_per_s: 0.2,
            },
            ModalAcousticState {
                displacement_m_sqrt_kg: 0.0,
                velocity_m_sqrt_kg_per_s: -0.05,
            },
        ])
        .expect("restore modal states");
    ModalStringVoice::new(model, vec![0.05, -0.02]).expect("modal string voice admits")
}

fn make_compact_plate_voice() -> CompactPlateVoice {
    let mut a = CompactBody::from_radiator(RadiatingPlate {
        area_m2: 0.03,
        mass_kg: 0.2,
        frequency_hz: 220.0,
        damping_ratio: 0.02,
    })
    .expect("plate a");
    let mut b = CompactBody::from_radiator(RadiatingPlate {
        area_m2: 0.01,
        mass_kg: 0.1,
        frequency_hz: 371.0,
        damping_ratio: 0.03,
    })
    .expect("plate b");
    a.drive_participation = 0.7;
    b.drive_participation = -0.4;
    b.area_m2 = -0.01;
    CompactPlateVoice::from_radiators(
        vec![a, b],
        1.0,
        PlateVoiceConfig {
            sample_rate_hz: RATE,
            max_modes: 8,
            nyquist_guard_fraction: 0.9,
            gas: air(),
            listener_m: 1.0,
            maximum_abs_force_n: 100.0,
            maximum_abs_pressure_pa: 1e6,
        },
    )
    .expect("compact plate voice admits")
}

fn coupling_config() -> ModalCouplingConfig {
    ModalCouplingConfig {
        max_modes: 8,
        max_connections: 4,
        max_setup_terms: 4096,
        nyquist_guard_fraction: 0.9,
        maximum_total_energy_j: 100.0,
        maximum_abs_pressure_pa: 1e6,
        maximum_abs_connection_force_n: 1e6,
        solve_relative_tolerance: 1e-11,
        energy_absolute_tolerance_j: 1e-10,
        energy_relative_tolerance: 1e-8,
    }
}

fn make_coupled_network(v0: f64, with_connection: bool) -> CoupledModalSystem {
    let models: Vec<_> = [800.0, 1100.0]
        .into_iter()
        .enumerate()
        .map(|(i, omega)| {
            let mut m = ModalAcousticTimeModel::try_new(
                RATE,
                vec![ModalAcousticMode {
                    angular_frequency_rad_s: omega,
                    damping_ratio: 0.01,
                    pressure_per_modal_velocity: C64::new(if i == 0 { 0.5 } else { 1.0 }, 0.0),
                }],
                ModalAcousticTimeBudget::audible_reference(),
            )
            .expect("component");
            m.restore_states(&[ModalAcousticState {
                displacement_m_sqrt_kg: 0.0,
                velocity_m_sqrt_kg_per_s: if i == 0 { v0 } else { 0.0 },
            }])
            .expect("restore");
            m
        })
        .collect();
    let connections = if with_connection {
        vec![ModalConnection {
            left: ModalAttachment {
                component: 0,
                shapes: vec![1.0],
            },
            right: ModalAttachment {
                component: 1,
                shapes: vec![1.0],
            },
            stiffness_n_m: 2e5,
            damping_n_s_m: 5.0,
            rest_extension_m: 0.0,
        }]
    } else {
        vec![]
    };
    CoupledModalSystem::new(models, connections, coupling_config(), &CancelGate::new())
        .expect("coupled system admits")
}

fn make_coupled_modal_voice() -> CoupledModalVoice {
    CoupledModalVoice::new(make_coupled_network(0.4, true), vec![1.5, -0.5])
        .expect("coupled modal voice admits")
}

fn make_contact_pair() -> (ModalContact, ModalContactConfig) {
    (
        ModalContact {
            left: ModalAttachment {
                component: 0,
                shapes: vec![1.0],
            },
            right: ModalAttachment {
                component: 1,
                shapes: vec![1.0],
            },
            law: Obstacle::new(
                vec![-1.0],
                1,
                1,
                vec![0.0005],
                vec![1.0],
                3e8,
                1.5,
                "authored:voice-trait-contact".into(),
            )
            .expect("obstacle")
            .with_internal_loss(0.2)
            .expect("loss"),
        },
        ModalContactConfig {
            max_iterations: 80,
            maximum_force_n: 1e5,
            maximum_penetration_m: 0.002,
            force_absolute_tolerance_n: 1e-10,
            force_relative_tolerance: 1e-10,
        },
    )
}

fn make_contact_modal_voice() -> ContactModalVoice {
    let (contact, cfg) = make_contact_pair();
    let sys = ContactModalSystem::new(
        make_coupled_network(1.0, false),
        contact,
        cfg,
        &CancelGate::new(),
    )
    .expect("contact modal system admits");
    ContactModalVoice::new(sys, vec![0.0, 0.0]).expect("contact modal voice admits")
}

fn make_multi_contact_modal_voice() -> MultiContactModalVoice {
    let pair = make_contact_pair();
    let sys = MultiContactModalSystem::new(
        make_coupled_network(1.0, false),
        vec![pair],
        MultiContactConfig {
            max_contacts: 2,
            max_sweeps: 8,
            max_setup_terms: 4096,
        },
        &CancelGate::new(),
    )
    .expect("multi-contact modal system admits");
    MultiContactModalVoice::new(sys, vec![0.0, 0.0]).expect("multi-contact modal voice admits")
}

fn make_friction_modal_voice() -> FrictionModalVoice {
    let attach = |component: usize| {
        let mass: f64 = if component == 0 { 0.002 } else { 0.01 };
        ModalAttachment {
            component,
            shapes: vec![mass.sqrt().recip()],
        }
    };
    let models = vec![
        ModalAcousticTimeModel::try_new(
            RATE,
            vec![ModalAcousticMode {
                angular_frequency_rad_s: 800.0,
                damping_ratio: 0.0,
                pressure_per_modal_velocity: C64::new(1.0, 0.0),
            }],
            ModalAcousticTimeBudget::audible_reference(),
        )
        .expect("m0"),
        ModalAcousticTimeModel::try_new(
            RATE,
            vec![ModalAcousticMode {
                angular_frequency_rad_s: 1100.0,
                damping_ratio: 0.0,
                pressure_per_modal_velocity: C64::new(1.0, 0.0),
            }],
            ModalAcousticTimeBudget::audible_reference(),
        )
        .expect("m1"),
    ];
    let network = CoupledModalSystem::new(
        models,
        vec![ModalConnection {
            left: attach(0),
            right: attach(1),
            stiffness_n_m: 1e4,
            damping_n_s_m: 0.2,
            rest_extension_m: 0.0,
        }],
        coupling_config(),
        &CancelGate::new(),
    )
    .expect("friction network");
    let sys = FrictionModalSystem::new(
        network,
        ModalFrictionPort {
            left: attach(0),
            right: None,
            law: FrictionLaw::Stribeck {
                static_mu: 0.8,
                kinetic_mu: 0.4,
                characteristic_speed: 0.04,
                viscous_per_speed: 0.0,
            },
        },
        ModalFrictionConfig {
            max_iterations: 80,
            maximum_force_n: 100.0,
            maximum_slip_speed_m_s: 10.0,
            force_absolute_tolerance_n: 1e-11,
            force_relative_tolerance: 1e-10,
            sticking_tolerance_m: 1e-12,
        },
        &CancelGate::new(),
    )
    .expect("friction system");
    FrictionModalVoice::new(
        sys,
        vec![0.02, -0.03],
        FrictionDrive {
            speed_m_s: 0.3,
            normal_force_n: 1.0,
        },
    )
    .expect("friction voice admits")
}

#[cfg(feature = "resolved-spatial")]
fn make_bowed_voice(horizon: u64, capacity: usize) -> ScheduledBowedRenderer {
    let cfg = BowedRunConfig {
        card: BowedStringCard {
            length_m: 0.65,
            tension_n: 60.0,
            linear_density_kg_m: 6e-4,
            bending_stiffness_n_m2: 0.0,
            viscous_bending_n_m2_s: 0.0,
            mode_count: 8,
            zetas: (0..8).map(|k| 1e-3 * (1.0 + 0.55 * f64::from(k))).collect(),
            sample_rate_hz: RATE,
        },
        island: FrictionIsland::Stribeck(
            StribeckFriction::try_new(0.8, 0.4, 0.04, 0.04).expect("stribeck"),
        ),
        gesture: BowGesture::admit(0.45, 3.9, 0.11).expect("gesture"),
        steps: 256,
        subsamples: 8,
        listener_m: 1.0,
        termination: BowTermination::PlateOnePort {
            body: Box::new(
                CompactBody::from_radiator(RadiatingPlate {
                    area_m2: 3e-3,
                    mass_kg: 0.15,
                    frequency_hz: 280.0,
                    damping_ratio: 0.02,
                })
                .expect("plate"),
            ),
            ambient: air(),
        },
    };
    let bow = |v, f, station| ScenarioGestureValue::Bow {
        velocity_m_per_s: v,
        normal_force_n: f,
        station,
    };
    let schedule = GestureSchedule::try_new(
        700,
        vec![GestureTrack {
            id: "bow".into(),
            target: GestureTarget::BowStroke { string: 0 },
            initial: bow(0.45, 3.9, 0.11),
            events: vec![GestureEvent {
                time_s: 0.0,
                transition_s: 5.0 / 700.0,
                value: bow(-0.3, 2.0, 0.2),
            }],
        }],
    )
    .expect("bow schedule");
    ScheduledBowedRenderer::new(
        BowedStringState::new(&cfg, capacity).expect("bow state"),
        &schedule,
        "bow",
        horizon,
        10_000,
        200,
    )
    .expect("scheduled bow")
}

fn render_two_blocks(ctx: &mut RenderContext) -> Vec<u64> {
    let mut out = vec![0.0; BLOCK * 2];
    ctx.block(&mut out[..BLOCK]).expect("block 0");
    ctx.block(&mut out[BLOCK..]).expect("block 1");
    out.into_iter().map(f64::to_bits).collect()
}

fn assert_bitwise_voice_parity<V: Voice<RenderError> + 'static>(
    name: &str,
    make_legacy: impl Fn() -> RenderVoice,
    make_direct: impl Fn() -> V,
    expected_ports: &[&str],
    require_nonzero: bool,
) {
    let mut legacy_ctx = RenderContext::new(vec![make_legacy()], BLOCK);
    let mut trait_ctx = RenderContext::from_voices(vec![Box::new(make_direct())], BLOCK);
    let mut direct_voice = make_direct();

    let legacy_bits = render_two_blocks(&mut legacy_ctx);
    let trait_bits = render_two_blocks(&mut trait_ctx);
    let mut direct_out = vec![0.0; BLOCK * 2];
    direct_voice
        .step_block(&mut direct_out[..BLOCK])
        .expect("direct block 0");
    direct_voice
        .step_block(&mut direct_out[BLOCK..])
        .expect("direct block 1");
    let direct_bits: Vec<u64> = direct_out.iter().map(|&x| (0.0 + x).to_bits()).collect();

    assert_eq!(
        legacy_bits, trait_bits,
        "{name}: RenderContext::new vs RenderContext::from_voices diverged"
    );
    assert_eq!(
        trait_bits, direct_bits,
        "{name}: RenderContext::from_voices vs direct Voice::step_block diverged"
    );
    if require_nonzero {
        assert!(
            direct_out.iter().any(|&p| p.abs() > 0.0),
            "{name}: fixture must produce non-zero pressure"
        );
    }
    let declared: Vec<&str> = trait_ctx
        .voice_controls(0)
        .expect("slot 0 controls")
        .iter()
        .map(|s| s.port)
        .collect();
    assert_eq!(
        declared.as_slice(),
        expected_ports,
        "{name}: declared ports"
    );
}

#[test]
fn every_legacy_voice_renders_bitwise_through_the_trait() {
    assert_bitwise_voice_parity(
        "ReedBore",
        || RenderVoice::ReedBore(make_reed_voice(static_reed())),
        || make_reed_voice(static_reed()),
        &[PORT_BLOWING_PRESSURE, PORT_REED_CLOSING_FORCE],
        true,
    );
    assert_bitwise_voice_parity(
        "ModalString",
        || RenderVoice::ModalString(make_modal_string_voice()),
        make_modal_string_voice,
        &[PORT_MODAL_FORCE],
        true,
    );
    assert_bitwise_voice_parity(
        "CompactPlate",
        || RenderVoice::CompactPlate(make_compact_plate_voice()),
        make_compact_plate_voice,
        &[PORT_PLATE_FORCE],
        false, // 1 m acoustic time-of-flight > 128 samples; tested across longer run below
    );
    assert_bitwise_voice_parity(
        "CoupledModal",
        || RenderVoice::CoupledModal(Box::new(make_coupled_modal_voice())),
        make_coupled_modal_voice,
        &[PORT_MODAL_FORCE],
        true,
    );
    assert_bitwise_voice_parity(
        "ContactModal",
        || RenderVoice::ContactModal(Box::new(make_contact_modal_voice())),
        make_contact_modal_voice,
        &[PORT_MODAL_FORCE],
        true,
    );
    assert_bitwise_voice_parity(
        "MultiContactModal",
        || RenderVoice::MultiContactModal(Box::new(make_multi_contact_modal_voice())),
        make_multi_contact_modal_voice,
        &[PORT_MODAL_FORCE],
        true,
    );
    assert_bitwise_voice_parity(
        "FrictionModal",
        || RenderVoice::FrictionModal(Box::new(make_friction_modal_voice())),
        make_friction_modal_voice,
        &[PORT_FRICTION_DRIVE, PORT_MODAL_FORCE],
        true,
    );
    #[cfg(feature = "resolved-spatial")]
    assert_bitwise_voice_parity(
        "BowedString",
        || RenderVoice::BowedString(Box::new(make_bowed_voice(512, BLOCK))),
        || make_bowed_voice(512, BLOCK),
        &[],
        false, // 1 m acoustic time-of-flight > 128 samples; verified non-zero over 256 samples below
    );

    // CompactPlate and BowedString acoustic arrival at 1 m occurs after ~140 samples;
    // verify non-zero post-arrival bitwise parity for both.
    let mut legacy_plate = RenderContext::new(
        vec![RenderVoice::CompactPlate(make_compact_plate_voice())],
        256,
    );
    let mut trait_plate =
        RenderContext::from_voices(vec![Box::new(make_compact_plate_voice())], 256);
    let mut a = vec![0.0; 256];
    let mut b = vec![0.0; 256];
    legacy_plate.block(&mut a).expect("legacy plate");
    trait_plate.block(&mut b).expect("trait plate");
    assert!(
        a.iter().any(|&p| p.abs() > 1e-8),
        "plate wavefront must arrive within 256 samples"
    );
    assert_eq!(
        a.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        b.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );

    #[cfg(feature = "resolved-spatial")]
    {
        let mut legacy_bow = RenderContext::new(
            vec![RenderVoice::BowedString(Box::new(make_bowed_voice(
                256, 256,
            )))],
            256,
        );
        let mut trait_bow =
            RenderContext::from_voices(vec![Box::new(make_bowed_voice(256, 256))], 256);
        let mut ba = vec![0.0; 256];
        let mut bb = vec![0.0; 256];
        legacy_bow.block(&mut ba).expect("legacy bow");
        trait_bow.block(&mut bb).expect("trait bow");
        assert!(
            ba.iter().any(|&p| p.abs() > 1e-12),
            "bowed string wavefront must arrive within 256 samples"
        );
        assert_eq!(
            ba.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            bb.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
    }
}

#[test]
fn legacy_control_deltas_alias_generic_controls() {
    fn assert_alias_case(
        name: &str,
        make_ctx: impl Fn() -> RenderContext,
        deltas: &[ControlDelta],
        render_len: usize,
    ) {
        let mut legacy = make_ctx();
        let mut generic = make_ctx();
        let mut baseline = make_ctx();

        let controls: Vec<Control> = deltas
            .iter()
            .copied()
            .map(ControlDelta::to_control)
            .collect();

        // Advance one warm-up block, apply controls at boundary, then render.
        let mut a0 = vec![0.0; BLOCK];
        let mut b0 = vec![0.0; BLOCK];
        let mut c0 = vec![0.0; BLOCK];
        legacy.block(&mut a0).expect("legacy warmup");
        generic.block(&mut b0).expect("generic warmup");
        baseline.block(&mut c0).expect("baseline warmup");

        legacy.apply_controls(deltas).expect("legacy apply");
        generic
            .apply_generic_controls(&controls)
            .expect("generic apply");
        assert_eq!(
            legacy.control_log().len(),
            deltas.len(),
            "{name}: legacy log count"
        );
        assert_eq!(
            generic.generic_control_log().len(),
            controls.len(),
            "{name}: generic log count"
        );
        for (rec, ctrl) in generic.generic_control_log().iter().zip(&controls) {
            assert_eq!(rec.block_index, 1);
            assert_eq!(&rec.control, ctrl);
            assert_eq!(rec.lift, "");
        }

        let mut a1 = vec![0.0; render_len];
        let mut b1 = vec![0.0; render_len];
        let mut c1 = vec![0.0; render_len];
        legacy.block(&mut a1).expect("legacy post");
        generic.block(&mut b1).expect("generic post");
        baseline.block(&mut c1).expect("baseline post");

        assert_eq!(
            a1.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            b1.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "{name}: legacy ControlDelta vs generic Control diverged"
        );
        assert_ne!(
            a1.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            c1.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "{name}: control must actually affect rendered pressure"
        );
    }

    assert_alias_case(
        "SetBlowingPressure",
        || RenderContext::from_voices(vec![Box::new(make_reed_voice(static_reed()))], 256),
        &[ControlDelta::SetBlowingPressure {
            voice: 0,
            pressure_pa: 3_600.0,
        }],
        128,
    );
    assert_alias_case(
        "SetReedClosingForce",
        || RenderContext::from_voices(vec![Box::new(make_reed_voice(massive_reed()))], 256),
        &[ControlDelta::SetReedClosingForce {
            voice: 0,
            force_n: 0.08,
        }],
        128,
    );
    assert_alias_case(
        "SetModalForce (ModalString)",
        || RenderContext::from_voices(vec![Box::new(make_modal_string_voice())], 256),
        &[ControlDelta::SetModalForce {
            voice: 0,
            mode: 0,
            force_n_per_sqrt_kg: 12.5,
        }],
        128,
    );
    assert_alias_case(
        "SetModalForce (CoupledModal)",
        || RenderContext::from_voices(vec![Box::new(make_coupled_modal_voice())], 256),
        &[ControlDelta::SetModalForce {
            voice: 0,
            mode: 1,
            force_n_per_sqrt_kg: 25.0,
        }],
        128,
    );
    assert_alias_case(
        "SetPlateForce",
        || RenderContext::from_voices(vec![Box::new(make_compact_plate_voice())], 256),
        &[ControlDelta::SetPlateForce {
            voice: 0,
            force_n: -4.5,
        }],
        256,
    );
    assert_alias_case(
        "SetFrictionDrive + SetModalForce",
        || RenderContext::from_voices(vec![Box::new(make_friction_modal_voice())], 256),
        &[
            ControlDelta::SetFrictionDrive {
                voice: 0,
                speed_m_s: -0.25,
                normal_force_n: 2.2,
            },
            ControlDelta::SetModalForce {
                voice: 0,
                mode: 1,
                force_n_per_sqrt_kg: 1.5,
            },
        ],
        128,
    );
}

#[test]
fn undeclared_control_target_refuses() {
    let mut ctx = RenderContext::from_voices(vec![Box::new(make_modal_string_voice())], BLOCK);
    let mut untouched =
        RenderContext::from_voices(vec![Box::new(make_modal_string_voice())], BLOCK);

    let bogus = Control {
        target: ControlTarget::Slot {
            voice: 0,
            port: "nonexistent_port",
        },
        value: GestureValue::scalar(1.0, Force::DIMS),
    };
    let wrong_voice_port = Control {
        target: ControlTarget::Slot {
            voice: 0,
            port: PORT_BLOWING_PRESSURE,
        },
        value: GestureValue::scalar(2_000.0, Pressure::DIMS),
    };
    let valid = Control {
        target: ControlTarget::IndexedSlot {
            voice: 0,
            port: PORT_MODAL_FORCE,
            index: 0,
        },
        value: GestureValue::scalar(42.0, ControlDimension::ModalForce),
    };

    assert!(matches!(
        ctx.validate_generic_controls(&[bogus.clone()]),
        Err(RenderError::Control { .. })
    ));
    assert!(matches!(
        ctx.apply_generic_controls(&[wrong_voice_port.clone()]),
        Err(RenderError::Control { .. })
    ));
    // Transactional batch: valid followed by undeclared must mutate NOTHING.
    assert!(matches!(
        ctx.apply_generic_controls(&[valid, bogus]),
        Err(RenderError::Control { .. })
    ));
    assert!(ctx.generic_control_log().is_empty());

    // Out-of-range voice slot refuses with UnknownVoice.
    assert!(matches!(
        ctx.apply_generic_controls(&[Control {
            target: ControlTarget::IndexedSlot {
                voice: 5,
                port: PORT_MODAL_FORCE,
                index: 0,
            },
            value: GestureValue::scalar(1.0, ControlDimension::ModalForce),
        }]),
        Err(RenderError::UnknownVoice { index: 5 })
    ));

    // Untouched state renders bitwise-identically to a fresh voice.
    assert_eq!(
        render_two_blocks(&mut ctx),
        render_two_blocks(&mut untouched)
    );
}

#[test]
fn dimension_mismatch_refuses() {
    // 1. Reed blowing pressure with Force dims instead of Pressure dims.
    let mut reed =
        RenderContext::from_voices(vec![Box::new(make_reed_voice(static_reed()))], BLOCK);
    let mut reed_ref =
        RenderContext::from_voices(vec![Box::new(make_reed_voice(static_reed()))], BLOCK);
    let bad_pressure = Control {
        target: ControlTarget::Slot {
            voice: 0,
            port: PORT_BLOWING_PRESSURE,
        },
        value: GestureValue::scalar(2_500.0, Force::DIMS),
    };
    assert!(matches!(
        reed.apply_generic_controls(&[bad_pressure]),
        Err(RenderError::Control { .. })
    ));
    assert!(reed.generic_control_log().is_empty());
    assert_eq!(
        render_two_blocks(&mut reed),
        render_two_blocks(&mut reed_ref)
    );

    // 2. Modal force with SI Force dims instead of ModalForce, and unindexed Slot instead of IndexedSlot.
    let mut modal = RenderContext::from_voices(vec![Box::new(make_modal_string_voice())], BLOCK);
    let mut modal_ref =
        RenderContext::from_voices(vec![Box::new(make_modal_string_voice())], BLOCK);
    for bad in [
        Control {
            target: ControlTarget::IndexedSlot {
                voice: 0,
                port: PORT_MODAL_FORCE,
                index: 0,
            },
            value: GestureValue::scalar(5.0, Force::DIMS),
        },
        Control {
            target: ControlTarget::Slot {
                voice: 0,
                port: PORT_MODAL_FORCE,
            },
            value: GestureValue::scalar(5.0, ControlDimension::ModalForce),
        },
    ] {
        assert!(matches!(
            modal.apply_generic_controls(&[bad]),
            Err(RenderError::Control { .. })
        ));
    }
    assert!(modal.generic_control_log().is_empty());
    assert_eq!(
        render_two_blocks(&mut modal),
        render_two_blocks(&mut modal_ref)
    );

    // 3. Friction drive with swapped (Force, Velocity) dims or scalar instead of pair.
    let mut fric = RenderContext::from_voices(vec![Box::new(make_friction_modal_voice())], BLOCK);
    let mut fric_ref =
        RenderContext::from_voices(vec![Box::new(make_friction_modal_voice())], BLOCK);
    for bad in [
        Control {
            target: ControlTarget::Slot {
                voice: 0,
                port: PORT_FRICTION_DRIVE,
            },
            value: GestureValue::pair(0.3, Force::DIMS, 1.0, Velocity::DIMS),
        },
        Control {
            target: ControlTarget::Slot {
                voice: 0,
                port: PORT_FRICTION_DRIVE,
            },
            value: GestureValue::scalar(0.3, Velocity::DIMS),
        },
    ] {
        assert!(matches!(
            fric.apply_generic_controls(&[bad]),
            Err(RenderError::Control { .. })
        ));
    }
    assert!(fric.generic_control_log().is_empty());
    assert_eq!(
        render_two_blocks(&mut fric),
        render_two_blocks(&mut fric_ref)
    );
}

/// Custom open external `Voice` implementor (not part of `RenderVoice`).
struct CustomConstantVoice {
    dt: f64,
    value: f64,
    fail_after_blocks: Option<usize>,
    blocks_seen: usize,
}

const CUSTOM_GAIN_PORT: &str = "custom_pressure_offset";
const CUSTOM_SPECS: &[ControlSpec] = &[ControlSpec::scalar(
    CUSTOM_GAIN_PORT,
    ControlDimension::Si(Pressure::DIMS),
)];

impl Voice<RenderError> for CustomConstantVoice {
    fn sample_period_s(&self) -> f64 {
        self.dt
    }

    fn accepted_controls(&self) -> &'static [ControlSpec] {
        CUSTOM_SPECS
    }

    fn validate_control(&self, control: &Control) -> Result<(), RenderError> {
        if !CUSTOM_SPECS[0].matches(&control.target, &control.value) {
            return Err(RenderError::Control {
                what: "custom voice only accepts Pressure on custom_pressure_offset",
            });
        }
        Ok(())
    }

    fn apply_control(&mut self, control: &Control) -> Result<&'static str, RenderError> {
        self.validate_control(control)?;
        if let GestureValue::Scalar { value, .. } = control.value {
            self.value = value;
        }
        Ok("custom_lift")
    }

    fn step_block(&mut self, out: &mut [f64]) -> Result<(), RenderError> {
        if self.fail_after_blocks == Some(self.blocks_seen) {
            return Err(RenderError::Control {
                what: "injected voice failure",
            });
        }
        self.blocks_seen += 1;
        out.fill(self.value);
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn into_any(self: Box<Self>) -> Box<dyn Any> {
        self
    }
}

#[test]
fn summation_order_is_slot_order() {
    let dt = f64::from(RATE).recip();
    let v0 = 1.0e16_f64;
    let v1 = 3.25e-2_f64;
    let v2 = -1.0e16_f64;

    let mut ctx = RenderContext::from_voices(
        vec![
            Box::new(CustomConstantVoice {
                dt,
                value: v0,
                fail_after_blocks: None,
                blocks_seen: 0,
            }),
            Box::new(CustomConstantVoice {
                dt,
                value: v1,
                fail_after_blocks: None,
                blocks_seen: 0,
            }),
            Box::new(CustomConstantVoice {
                dt,
                value: v2,
                fail_after_blocks: None,
                blocks_seen: 0,
            }),
        ],
        8,
    );

    let mut out = [0.0; 8];
    ctx.block(&mut out).expect("open voices render");

    let expected = (((Dd::ZERO + Dd::from_f64(v0)) + Dd::from_f64(v1)) + Dd::from_f64(v2)).to_f64();
    assert_eq!(
        expected, v1,
        "Dd summation must preserve quiet source under exact cancellation"
    );
    for sample in out {
        assert_eq!(sample.to_bits(), expected.to_bits());
    }

    // Verify exact slot-order Dd accumulation for values whose rounding depends on order.
    let vals = [1.0e16_f64, 1.0_f64, 1.0e-16_f64, -1.0e16_f64];
    let mut ordered = RenderContext::from_voices(
        vals.iter()
            .map(|&value| {
                Box::new(CustomConstantVoice {
                    dt,
                    value,
                    fail_after_blocks: None,
                    blocks_seen: 0,
                }) as Box<dyn Voice<RenderError>>
            })
            .collect(),
        4,
    );
    let mut got = [0.0; 4];
    ordered.block(&mut got).expect("ordered render");
    let expected_ordered = vals
        .iter()
        .fold(Dd::ZERO, |acc, &x| acc + Dd::from_f64(x))
        .to_f64();
    for sample in got {
        assert_eq!(sample.to_bits(), expected_ordered.to_bits());
    }

    // Open custom voice also accepts its declared generic control.
    ordered
        .apply_generic_controls(&[Control {
            target: ControlTarget::Slot {
                voice: 1,
                port: CUSTOM_GAIN_PORT,
            },
            value: GestureValue::scalar(2.5, Pressure::DIMS),
        }])
        .expect("custom control applies");
    assert_eq!(ordered.generic_control_log()[0].lift, "custom_lift");
}

#[test]
fn poisoned_context_refuses_continuation() {
    let dt = f64::from(RATE).recip();
    let mut ctx = RenderContext::from_voices(
        vec![Box::new(CustomConstantVoice {
            dt,
            value: 1.5,
            fail_after_blocks: Some(1),
            blocks_seen: 0,
        })],
        8,
    );

    let mut first = [0.0; 8];
    ctx.block(&mut first).expect("block 0 succeeds");
    assert!(first.iter().all(|&x| x == 1.5));

    let mut failing = [0.0; 8];
    assert!(matches!(
        ctx.block(&mut failing),
        Err(RenderError::Control {
            what: "injected voice failure"
        })
    ));

    // Context is now poisoned: every continuation and control path refuses without mutating output.
    let mut sentinel = [9.25; 8];
    assert!(matches!(
        ctx.block(&mut sentinel),
        Err(RenderError::Poisoned)
    ));
    assert_eq!(sentinel, [9.25; 8]);
    assert!(matches!(
        ctx.validate_controls(&[]),
        Err(RenderError::Poisoned)
    ));
    assert!(matches!(
        ctx.apply_controls(&[]),
        Err(RenderError::Poisoned)
    ));
    assert!(matches!(
        ctx.validate_generic_controls(&[]),
        Err(RenderError::Poisoned)
    ));
    assert!(matches!(
        ctx.apply_generic_controls(&[]),
        Err(RenderError::Poisoned)
    ));
}

#[test]
fn pressure_renderer_forwards_generic_controls() {
    // 1. ScheduledRenderer via &mut dyn PressureRenderer matches legacy apply_controls bitwise,
    //    preserving scheduled event timing.
    let make_sched = || {
        ScheduledRenderer::new(
            RenderContext::from_voices(vec![Box::new(make_modal_string_voice())], BLOCK),
            vec![ScheduledControl {
                sample: 19,
                delta: ControlDelta::SetModalForce {
                    voice: 0,
                    mode: 1,
                    force_n_per_sqrt_kg: 3.0,
                },
            }],
            4,
        )
        .expect("scheduled")
    };
    let live_delta = ControlDelta::SetModalForce {
        voice: 0,
        mode: 0,
        force_n_per_sqrt_kg: 8.0,
    };
    let mut sched_legacy = make_sched();
    let mut sched_generic = make_sched();
    sched_legacy
        .apply_controls(&[live_delta])
        .expect("legacy live");
    {
        let dyn_renderer: &mut dyn PressureRenderer = &mut sched_generic;
        dyn_renderer
            .apply_generic_controls(&[live_delta.to_control()])
            .expect("generic live through dyn PressureRenderer");
    }
    let mut a = [0.0; BLOCK];
    let mut b = [0.0; BLOCK];
    sched_legacy.block(&mut a).expect("sched a");
    sched_generic.block(&mut b).expect("sched b");
    assert_eq!(a.map(f64::to_bits), b.map(f64::to_bits));
    assert_eq!(sched_generic.applied_controls().len(), 1);

    // 2. EnsembleRenderer forwards generic controls on joined slots.
    let make_ens = || {
        EnsembleRenderer::from_parts(
            vec![make_sched(), make_sched()],
            EnsembleConfig {
                sample_rate_hz: RATE,
                max_block: BLOCK,
                samples: BLOCK as u64,
                max_voices: 2,
                max_events: 8,
            },
        )
        .expect("ensemble")
    };
    let ens_delta = ControlDelta::SetModalForce {
        voice: 1,
        mode: 0,
        force_n_per_sqrt_kg: -6.0,
    };
    let mut ens_legacy = make_ens();
    let mut ens_generic = make_ens();
    ens_legacy.apply_controls(&[ens_delta]).expect("ens legacy");
    {
        let dyn_ens: &mut dyn PressureRenderer = &mut ens_generic;
        dyn_ens
            .apply_generic_controls(&[ens_delta.to_control()])
            .expect("ens generic");
    }
    let mut ea = [0.0; BLOCK];
    let mut eb = [0.0; BLOCK];
    ens_legacy.block(&mut ea).expect("ea");
    ens_generic.block(&mut eb).expect("eb");
    assert_eq!(ea.map(f64::to_bits), eb.map(f64::to_bits));

    // 3. DecimatedRenderer forwards generic controls to its source PressureRenderer.
    let mut sched_for_dec = make_sched();
    sched_for_dec
        .apply_controls(&[live_delta])
        .expect("dec source legacy");
    let mut dec_legacy =
        DecimatedRenderer::new(sched_for_dec, RATE, RATE / 2, BLOCK / 2).expect("dec legacy");
    let mut dec_generic =
        DecimatedRenderer::new(make_sched(), RATE, RATE / 2, BLOCK / 2).expect("dec generic");
    {
        let dyn_dec: &mut dyn PressureRenderer = &mut dec_generic;
        dyn_dec
            .apply_generic_controls(&[live_delta.to_control()])
            .expect("dec generic");
    }
    let mut da = [0.0; BLOCK / 2];
    let mut db = [0.0; BLOCK / 2];
    dec_legacy.block(&mut da).expect("da");
    dec_generic.block(&mut db).expect("db");
    assert_eq!(da.map(f64::to_bits), db.map(f64::to_bits));

    // 4. PressureEnsemble forwards generic controls by part slot and refuses unknown part slots.
    let mut pe = PressureEnsemble::new(
        vec![
            DecimatedRenderer::new(make_sched(), RATE, RATE, BLOCK).expect("pe part 0"),
            DecimatedRenderer::new(make_sched(), RATE, RATE, BLOCK).expect("pe part 1"),
        ],
        PressureEnsembleConfig {
            sample_rate_hz: RATE,
            max_block: BLOCK,
            samples: BLOCK as u64,
            max_parts: 2,
        },
    )
    .expect("pressure ensemble");
    {
        let dyn_pe: &mut dyn PressureRenderer = &mut pe;
        assert!(matches!(
            dyn_pe.validate_generic_controls(&[Control {
                target: ControlTarget::IndexedSlot {
                    voice: 2,
                    port: PORT_MODAL_FORCE,
                    index: 0,
                },
                value: GestureValue::scalar(1.0, ControlDimension::ModalForce),
            }]),
            Err(RenderError::UnknownVoice { index: 2 })
        ));
        dyn_pe
            .apply_generic_controls(&[Control {
                target: ControlTarget::IndexedSlot {
                    voice: 1,
                    port: PORT_MODAL_FORCE,
                    index: 0,
                },
                value: GestureValue::scalar(5.0, ControlDimension::ModalForce),
            }])
            .expect("pe part 1 control");
    }
    let mut pe_out = [0.0; BLOCK];
    pe.block(&mut pe_out).expect("pe block");
    assert!(pe_out.iter().any(|&x| x.abs() > 0.0));
}
