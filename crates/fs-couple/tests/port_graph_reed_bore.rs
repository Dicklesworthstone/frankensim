use fs_couple::port_graph::PortGraphBuilder;
use fs_couple::render::{
    GatedRenderOutcome, ReedBoreVoice, RenderContext, RenderVoice, render_under_gate,
};
use fs_couple::thin_plate::{CompactBody, PlateBank};
use fs_duct::{Duct, Segment, Termination};
use fs_exec::CancelGate;
use fs_material::gas::GasState;
use fs_ports::{
    CoordinateBinding, CoupleError, JunctionLaw, ModuleWindowAudit, PortKind, PortOrientation,
    PortSchema, PortTimestamp, PortedModule, StableId,
};
use fs_scenario::{BeatingReed, RadiatingPlate};

const RATE: u32 = 48_000;
const SAMPLES: usize = 12_000;

fn reed() -> BeatingReed {
    BeatingReed {
        rest_opening_m: 4e-4,
        width_m: 0.013,
        closing_pressure_pa: 6000.,
        blowing_pressure_pa: 2800.,
        attack_s: 0.008,
        mass_kg: 0.,
        stiffness_n_m: 0.,
        damping_ratio: 0.35,
    }
}

fn gas(temperature: f64) -> GasState {
    GasState::try_new_moist_air(temperature, 101_325.0, 0.0).unwrap()
}

fn duct(sections: usize) -> Duct {
    Duct {
        segments: vec![
            Segment::Cylinder {
                radius: 0.0022,
                length: 0.5 / sections as f64,
            };
            sections
        ],
    }
}

fn legacy(spec: BeatingReed, plates: PlateBank) -> ReedBoreVoice {
    ReedBoreVoice::new(
        &duct(1),
        &gas(293.15),
        spec,
        Termination::UnflangedOpen,
        plates,
        1.0,
        RATE,
        SAMPLES,
        None,
    )
    .unwrap()
}

fn assert_same_bits(a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len());
    for (sample, (&reference, &graph)) in a.iter().zip(b).enumerate() {
        assert_eq!(reference.to_bits(), graph.to_bits(), "sample {sample}");
    }
}

fn assert_parity(mut direct: ReedBoreVoice, mut graph: ReedBoreVoice, samples: usize) {
    assert!(direct.port_graph().is_none());
    graph.enable_port_graph().unwrap();
    let junctions = graph.port_graph().unwrap().junctions();
    assert_eq!(junctions.len(), 1);
    let junction = &junctions[0];
    assert_eq!(junction.ports().len(), 2);
    assert_ne!(junction.ports()[0].id(), junction.ports()[1].id());
    let mut a = vec![0.0; samples];
    let mut b = vec![0.0; samples];
    direct.step_block(&mut a).unwrap();
    for chunk in b.chunks_mut(113) {
        graph.step_block(chunk).unwrap();
    }
    assert_same_bits(&a, &b);
    assert_eq!(direct.last_observer_parts(), graph.last_observer_parts());
    assert_eq!(direct.samples_rendered(), graph.samples_rendered());
}

#[test]
fn graph_reed_bore_bitwise_equals_hand_wired() {
    assert_parity(
        legacy(reed(), PlateBank::default()),
        legacy(reed(), PlateBank::default()),
        SAMPLES,
    );
}

#[test]
fn graph_dynamic_reed_bitwise() {
    let spec = BeatingReed {
        mass_kg: 1e-5,
        ..reed()
    };
    let mut direct = legacy(spec, PlateBank::default());
    let mut graph = legacy(spec, PlateBank::default());
    graph.enable_port_graph().unwrap();
    direct.set_closing_force(3.0);
    graph.set_closing_force(3.0);
    let (mut closed_direct, mut closed_graph) = ([0.0; 512], [0.0; 512]);
    direct.step_block(&mut closed_direct).unwrap();
    graph.step_block(&mut closed_graph).unwrap();
    assert_same_bits(&closed_direct, &closed_graph);
    direct.set_closing_force(0.0);
    graph.set_closing_force(0.0);
    let (mut released_direct, mut released_graph) = ([0.0; 4096], [0.0; 4096]);
    direct.step_block(&mut released_direct).unwrap();
    graph.step_block(&mut released_graph).unwrap();
    assert_same_bits(&released_direct, &released_graph);
    assert!(released_graph.iter().any(|sample| sample.abs() > 1.0));
}

#[test]
fn graph_regional_gas_bitwise() {
    let voice = || {
        ReedBoreVoice::new_with_segment_gases(
            &duct(2),
            &[gas(293.15), gas(301.15)],
            reed(),
            Termination::UnflangedOpen,
            PlateBank::default(),
            1.0,
            RATE,
            SAMPLES,
            None,
        )
        .unwrap()
    };
    assert_parity(voice(), voice(), 4096);
}

#[test]
fn graph_refusal_matches_hand_wired() {
    let voice = || {
        let mut bank = PlateBank::default();
        bank.linear.push(
            CompactBody::from_radiator(RadiatingPlate {
                area_m2: 1e-5,
                mass_kg: 0.05,
                frequency_hz: 550.0,
                damping_ratio: 0.03,
            })
            .unwrap(),
        );
        legacy(reed(), bank)
    };
    let (mut direct, mut graph, mut control) = (voice(), voice(), voice());
    graph.enable_port_graph().unwrap();
    for voice in [&mut direct, &mut graph, &mut control] {
        voice.step_block(&mut [0.0; 512]).unwrap();
    }
    let observed = control.last_observer_parts();
    assert_ne!(observed.radiated_pa, 0.0);
    let refuse = |voice: &mut ReedBoreVoice| {
        voice.set_blowing_pressure(f64::NAN);
        let mut out = [23.0];
        let error = voice.step_block(&mut out).unwrap_err();
        assert_eq!(out, [23.0]);
        assert_eq!(voice.samples_rendered(), 512);
        assert_eq!(voice.last_observer_parts(), observed);
        voice.set_blowing_pressure(reed().blowing_pressure_pa);
        error
    };
    assert_eq!(refuse(&mut direct), refuse(&mut graph));
    let (mut a, mut b, mut c) = ([0.0; 128], [0.0; 128], [0.0; 128]);
    direct.step_block(&mut a).unwrap();
    graph.step_block(&mut b).unwrap();
    control.step_block(&mut c).unwrap();
    assert_same_bits(&c, &a);
    assert_same_bits(&c, &b);
}

#[test]
fn graph_ledger_closes_to_voice_tolerance() {
    let mut graph = legacy(reed(), PlateBank::default());
    graph.enable_port_graph().unwrap();
    graph.step_block(&mut [0.0; 2048]).unwrap();
    let ModuleWindowAudit::Available(report) = graph.audit_last_window().unwrap() else {
        panic!("missing accepted graph bore audit");
    };
    assert!(report.is_green(), "{:?}", report.violations());
    assert!(
        report.residuals().first_law().value().abs() <= report.spec().tolerances().energy().value()
    );
}

#[test]
fn cancelled_graph_block_leaves_clock_and_output_intact() {
    let mut graph = legacy(reed(), PlateBank::default());
    graph.enable_port_graph().unwrap();
    let mut rendered = RenderContext::new(vec![RenderVoice::ReedBore(graph)], 64);
    let gate = CancelGate::new_clock_free();
    gate.request();
    let mut out = [23.0; 64];
    assert_eq!(
        render_under_gate(&mut rendered, &gate, &mut out, 64, 1).unwrap(),
        GatedRenderOutcome::Cancelled { blocks: 0 },
    );
    assert_eq!(out, [23.0; 64]);
    assert_eq!(rendered.reed_voice(0).unwrap().samples_rendered(), 0);
}

fn id(name: &str) -> StableId {
    StableId::new(name).unwrap()
}

fn endpoint(kind: PortKind, orientation: PortOrientation) -> PortSchema {
    kind.scalar_seed_schema(
        id("local/port"),
        CoordinateBinding::new(id("si"), id("inlet"), orientation),
        PortTimestamp::new(id("same-clock"), 0),
    )
    .unwrap()
}

#[test]
fn build_refuses_nonconjugate_and_dangling_endpoints() {
    let pressure = endpoint(
        PortKind::FluidPressureFlux,
        PortOrientation::OutwardFromOwner,
    );
    let mechanical = endpoint(
        PortKind::MechanicalForceVelocity,
        PortOrientation::OutwardFromOwner,
    );
    let along = endpoint(PortKind::FluidPressureFlux, PortOrientation::AlongFrame);
    let law = || JunctionLaw::CommonEffort {
        flow_signs: vec![1, 1],
    };
    for bad in [mechanical, along] {
        let mut builder = PortGraphBuilder::default();
        let a = builder.node(std::slice::from_ref(&pressure)).unwrap();
        let b = builder.node(&[bad]).unwrap();
        assert!(matches!(
            builder.connect(id("junction"), &[(a, 0), (b, 0)], law()),
            Err(CoupleError::IncompatiblePortSchemas { .. }),
        ));
        assert!(matches!(
            builder.build(),
            Err(CoupleError::InvalidJunction {
                field: "unconnected_port"
            })
        ));
    }
    let mut builder = PortGraphBuilder::default();
    let a = builder.node(std::slice::from_ref(&pressure)).unwrap();
    let b = builder.node(&[pressure]).unwrap();
    assert!(
        builder
            .connect(id("junction"), &[(a, 0), (b, 1)], law())
            .is_err()
    );
    builder
        .connect(id("junction"), &[(a, 0), (b, 0)], law())
        .unwrap();
    assert_eq!(builder.build().unwrap().junctions().len(), 1);
}
