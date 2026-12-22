//! Option B core tests for `fs-runtime` loading real `.fsim` assemblies:
//! full 10-example `.fsim` sweep against the shared `fs-cli` lowering registry,
//! live `set_input` work booking, `seed_override`, `render_f32` halt/silence,
//! inline probe target guards, `from_system` per-step latch checks, the weight
//! along a vertical prismatic joint, a revolute child's swing, its corner's strike, and a car
//! hung on a rope.

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_dcontact::component::ContactState;
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_fsim::{PackCatalog, admit_assembly_source};
use fs_runtime::AssemblyRuntime;
use fs_scenario::assembly::draft::{PhysicsDomain, ProbeDecl, ProbeKind};
use fs_system::acoustic::AcousticMicrophone;
use fs_system::elements::{Motion, Pose};
use fs_system::lowering::Observed;
use fs_system::{LoweredSystem, LoweringRegistry, ParameterProvenance};

#[path = "runtime_core/checkpoint.rs"]
mod checkpoint;

#[path = "runtime_core/spatial_inputs.rs"]
mod spatial_inputs;

const FORCED_FSIM: &[u8] = include_bytes!("../../../examples/assemblies/forced_oscillator.fsim");
const TWO_MASS_FSIM: &[u8] = include_bytes!("../../../examples/assemblies/two_mass_chain.fsim");
const CONDUCTION_FSIM: &[u8] =
    include_bytes!("../../../examples/assemblies/two_body_conduction.fsim");
const SRM_FSIM: &[u8] = include_bytes!("../../../examples/assemblies/srm1453_slab.fsim");
const BELT_FSIM: &[u8] = include_bytes!("../../../examples/assemblies/block_on_belt.fsim");
const GAS_FSIM: &[u8] = include_bytes!("../../../examples/assemblies/gas_piston.fsim");
const FILM_FSIM: &[u8] = include_bytes!("../../../examples/assemblies/shear_film_pair.fsim");
const RUB288_FSIM: &[u8] =
    include_bytes!("../../../examples/assemblies/rubber_mount_creep_288k.fsim");
const RUB298_FSIM: &[u8] =
    include_bytes!("../../../examples/assemblies/rubber_mount_creep_298k.fsim");
const SLIDER_FSIM: &[u8] = include_bytes!("../../../examples/assemblies/thermo_mech_slider.fsim");
const DRUM_FSIM: &[u8] = include_bytes!("../../../examples/assemblies/drum_strike.fsim");
const ELEVATOR_FSIM: &[u8] = include_bytes!("../../../examples/assemblies/elevator.fsim");
const A36_PACK: &[u8] =
    include_bytes!("../../../examples/assemblies/packs/steel-a36-onlinemetals-reference.fsmcdpk");

fn bouncing_runtime(height: f64, velocity: f64, gravity: f64) -> AssemblyRuntime {
    use fs_runtime::{ProbeBinding, ProbeDescriptor};
    use fs_system::elements::{BouncingBody, BouncingState};
    use fs_system::{RouteTemperature, SystemBuilder, heat_sink};

    let mut builder = SystemBuilder::new();
    let ball = builder
        .add_with_tangent(
            "ball",
            BouncingBody::new(1.0, 0.0, 0.5).unwrap(),
            BouncingState::new(height, velocity),
        )
        .unwrap();
    let motion = builder.port(ball, "p").unwrap();
    let heat = builder.port(ball, "heat").unwrap();
    builder
        .boundary(motion, Box::new(move |_, _, out| out[0] = -gravity))
        .unwrap();
    builder
        .heat_route(
            heat,
            &[],
            Some(heat_sink("floor", 300.0).unwrap()),
            RouteTemperature::SinkEquivalent,
        )
        .unwrap();
    let mut system = builder.seal().unwrap();
    assert!(system.has_event_guards());
    assert!(system.guess(heat, &[300.0]));
    let probe = ProbeBinding {
        descriptor: ProbeDescriptor {
            index: 0,
            name: "height".to_owned(),
            kind: "custom".to_owned(),
            target: "ball".to_owned(),
            quantity: "position".to_owned(),
            unit: "m".to_owned(),
            dims: [1, 0, 0, 0, 0, 0],
            offset: 0,
            len: 1,
            shape: Vec::new(),
        },
        reader: Box::new(move |system, out| {
            out[0] = system.state::<BouncingState>(ball).unwrap().position_m;
        }),
    };
    AssemblyRuntime::from_system("bounce", system, Vec::new(), vec![probe], 58).unwrap()
}

fn hybrid_limits() -> fs_runtime::EventSetConfig {
    fs_runtime::EventSetConfig {
        time_tolerance_s: 1.0e-12,
        max_bisections: 64,
    }
}

#[test]
fn hybrid_runtime_completes_bouncing_interval_and_routes_restitution_heat() {
    let mut runtime = bouncing_runtime(0.2, -1.0, 10.0);
    assert_eq!(runtime.event_config(), None);
    assert_eq!(runtime.step(0.3).unwrap_err().code, "event-config-required");
    assert_eq!(runtime.time_s(), 0.0);
    assert_eq!(runtime.steps(), 0);
    assert!(!runtime.is_halted());
    runtime.set_event_config(hybrid_limits()).unwrap();
    for tolerance in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let invalid = fs_runtime::EventSetConfig {
            time_tolerance_s: tolerance,
            ..hybrid_limits()
        };
        assert_eq!(
            runtime.set_event_config(invalid).unwrap_err().code,
            "invalid-event-config"
        );
        assert_eq!(runtime.event_config(), Some(hybrid_limits()));
    }
    assert!(
        runtime
            .set_event_config(fs_runtime::EventSetConfig {
                max_bisections: 0,
                ..hybrid_limits()
            })
            .is_err()
    );

    let report = runtime.step(0.3).unwrap();
    assert_eq!(report.time_s, 0.3);
    assert!((report.dt_s - 0.3).abs() < 1.0e-15);
    assert!(runtime.steps() >= 2);
    // Free flight reaches the floor at v = -sqrt(v0^2 + 2 g h).
    // Restitution halves that speed, then the remaining interval is ballistic.
    let speed = 5.0_f64.sqrt();
    let impact_time = (speed - 1.0) / 10.0;
    let remaining = 0.3 - impact_time;
    let expected_height = 0.5 * speed * remaining - 5.0 * remaining * remaining;
    let mut value = [0.0];
    runtime.read_probes(&mut value).unwrap();
    assert!((value[0] - expected_height).abs() < 2.0e-10);
    let heat = 0.5 * (1.0 - 0.5_f64.powi(2)) * speed * speed;
    assert!((runtime.ledger().sink_heat_j() - heat).abs() < 2.0e-10);
    assert!((runtime.ledger().total_dissipated_j() - heat).abs() < 2.0e-10);
    assert!(runtime.ledger().energy_residual_j().abs() < 1.0e-10);
}

#[test]
fn hybrid_runtime_accepts_a_reset_at_entry_without_losing_requested_time() {
    let mut runtime = bouncing_runtime(0.0, -2.0, 0.0);
    runtime.set_event_config(hybrid_limits()).unwrap();
    let report = runtime.step(0.1).unwrap();
    assert_eq!(report.time_s, 0.1);
    assert_eq!(report.dt_s, 0.1);
    let mut value = [0.0];
    runtime.read_probes(&mut value).unwrap();
    assert!((value[0] - 0.1).abs() < 1.0e-12);
    assert!((runtime.ledger().sink_heat_j() - 1.5).abs() < 1.0e-12);
    assert!(runtime.ledger().energy_residual_j().abs() < 1.0e-12);
}

#[test]
fn hybrid_runtime_event_budget_refusal_preserves_state_and_silences_render() {
    let mut runtime = bouncing_runtime(0.2, -1.0, 10.0);
    runtime
        .set_event_config(fs_runtime::EventSetConfig {
            max_bisections: 1,
            ..hybrid_limits()
        })
        .unwrap();
    assert_eq!(runtime.step(0.3).unwrap_err().code, "kernel-event-refused");
    assert_eq!(runtime.time_s(), 0.0);
    assert_eq!(runtime.steps(), 0);
    let mut value = [0.0];
    runtime.read_probes(&mut value).unwrap();
    assert_eq!(value[0], 0.2);
    assert_eq!(runtime.ledger().sink_heat_j(), 0.0);
    assert_eq!(runtime.take_refusal().unwrap().code, "kernel-event-refused");
    assert!(runtime.take_refusal().is_none());
    let mut samples = [1.0_f32; 4];
    assert_eq!(runtime.render_f32(0, 0.3, 1, &mut samples), 0);
    assert_eq!(samples, [0.0; 4]);

    let mut unconfigured = bouncing_runtime(0.2, -1.0, 10.0);
    samples.fill(1.0);
    assert_eq!(unconfigured.render_f32(0, 0.3, 1, &mut samples), 0);
    assert!(unconfigured.is_halted());
    assert_eq!(samples, [0.0; 4]);
    assert_eq!(
        unconfigured.take_refusal().unwrap().code,
        "event-config-required"
    );
}

#[test]
fn hybrid_runtime_render_preserves_sample_clock_across_impacts() {
    let mut reference = bouncing_runtime(0.2, -1.0, 10.0);
    let mut rendered = bouncing_runtime(0.2, -1.0, 10.0);
    reference.set_event_config(hybrid_limits()).unwrap();
    rendered.set_event_config(hybrid_limits()).unwrap();
    let mut expected = [0.0_f32; 6];
    let mut probe = [0.0];
    for sample in &mut expected {
        reference.step(0.05).unwrap();
        reference.read_probes(&mut probe).unwrap();
        *sample = probe[0] as f32;
    }
    let mut actual = [0.0_f32; 6];
    assert_eq!(rendered.render_f32(0, 0.05, 1, &mut actual), actual.len());
    assert_eq!(actual, expected);
    assert_eq!(rendered.time_s(), reference.time_s());
    assert!((rendered.time_s() - 0.3).abs() < 1.0e-15);
    assert_eq!(
        rendered.ledger().sink_heat_j(),
        reference.ledger().sink_heat_j()
    );
}

const STEEL_PACK: &[u8] = include_bytes!(
    "../../../examples/assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk"
);
const AL_PACK: &[u8] =
    include_bytes!("../../../examples/assemblies/packs/aluminum-pure-thermal-nbs-c447.fsmcdpk");
const ATKINS_PACK: &[u8] =
    include_bytes!("../../../examples/system/atkins1964/al6061t6-lathe-0p30um-vacuum.fsintpk");
const SENS_PACK: &[u8] = include_bytes!(
    "../../../examples/assemblies/packs/aluminum-pure-nbs-c447-sensible-heat.fsmcdpk"
);
const PG50_PACK: &[u8] =
    include_bytes!("../../../examples/assemblies/packs/dowfrost-pg50-40-60c.fsmcdpk");
const SRM_PACK: &[u8] =
    include_bytes!("../../../examples/assemblies/packs/eps-nist-srm1453-2013.fsmcdpk");
const N2_PACK: &[u8] =
    include_bytes!("../../../examples/assemblies/packs/nitrogen-n2-mcbride2002-lemmon2004.fsmcdpk");
const KATS_PACK: &[u8] = include_bytes!(
    "../../../examples/assemblies/packs/katsivardi-2025-pla-metal-dry-air-interface.fsintpk"
);
const RUBBER_PACK: &[u8] = include_bytes!(
    "../../../examples/assemblies/packs/rouleau-2015-self-adhesive-rubber-shear.fsintpk"
);
const HICKORY_PACK: &[u8] =
    include_bytes!("../../fs-vkplate/packs/stick-hickory-shagbark-fpl-gtr282.fsmatpk");
const MYLAR_PACK: &[u8] =
    include_bytes!("../../fs-vkplate/packs/head-film-pet-mylar-dupont-matsuzawa1959.fsmatpk");
const ROPE_PACK: &[u8] = include_bytes!(
    "../../../examples/assemblies/packs/wire-rope-6x19m-fc-aisi-us4887422-pfeifer.fsmcdpk"
);

const INLINE_THERMAL_FSIM: &str = r#"(assembly "inline_thermal"
  (version 1) (units "SI") (seed 0x11)
  (versions (constellation "2026-07") (workspace "gallery-v1"))
  (budget (wall 60s) (mem 64MiB))
  (capability :cores 1cores :mem 64MiB :wall 60s :ops (assembly.*))
  (reference-state assembled)
  (environment :ambient-temp 293.15K :ambient-pressure 101325Pa)
  (time-plan :horizon 1.0s :dt 0.05s :sample-rate 20Hz)
  (part "hot" :kind solid :geometry (box 0.06m 0.05m 0.05m)
    :material "aluminum-pure-nbs-c447" :query-temp 293.15K
    :physics (thermal) :fidelity lumped)
  (source "heater" :part "hot" :port "thermal" :history (constant 500W))
  (probe "hot_temp" :kind thermocouple :target "hot" :sample-rate 20Hz)
)"#;

fn cli_registry() -> LoweringRegistry {
    let mut reg = LoweringRegistry::with_kernel_defaults();
    fs_system::lowering::owners::register_owner_defaults(&mut reg);
    reg
}

/// The value a receipt's `sources` record for `name`.
fn source(sources: &[ParameterProvenance], name: &str) -> f64 {
    sources.iter().find(|p| p.parameter == name).unwrap().value
}

fn direct_probe_value(
    lowered: &LoweredSystem,
    draft: &fs_scenario::assembly::draft::DraftAssembly,
    decl: &ProbeDecl,
) -> f64 {
    let (eid, qty) = match &decl.kind {
        ProbeKind::Thermocouple { location, .. } => (*location, "temperature"),
        ProbeKind::FieldQuantity {
            target, quantity, ..
        } => (*target, quantity.name.as_str()),
        other => panic!("unexpected probe kind {other:?}"),
    };
    let obs = lowered.observers.get(&eid).and_then(|f| f(&lowered.system));
    let nodes = lowered
        .entity_nodes
        .get(&eid)
        .map_or(&[][..], Vec::as_slice);
    let is_th = draft
        .input()
        .parts
        .iter()
        .any(|p| p.entity == eid && p.physics.contains(&PhysicsDomain::Thermal));
    match qty {
        "position" | "displacement" | "angle" => nodes
            .iter()
            .find_map(|&n| lowered.system.state::<Motion>(n).map(|m| m.position_m))
            .unwrap(),
        "velocity" | "angular-velocity" => nodes
            .iter()
            .find_map(|&n| lowered.system.state::<Motion>(n).map(|m| m.velocity_m_s))
            .unwrap(),
        "temperature" => match obs {
            Some(Observed::Cell(t)) => t,
            Some(Observed::VoxelCht {
                peak_temperature_k, ..
            }) => peak_temperature_k,
            Some(Observed::Gas { temperature_k, .. }) => temperature_k,
            _ if is_th => nodes
                .iter()
                .find_map(|&n| lowered.system.state::<f64>(n).copied())
                .unwrap(),
            _ => panic!("no temperature for {}", decl.name),
        },
        "pressure" | "volume" | "internal-energy" => match obs {
            Some(Observed::Gas {
                pressure_pa,
                volume_m3,
                internal_energy_j,
                ..
            }) => match qty {
                "pressure" => pressure_pa,
                "volume" => volume_m3,
                _ => internal_energy_j,
            },
            _ => panic!("no gas state for {}", decl.name),
        },
        "heat_rate" => match obs {
            Some(Observed::HeatRate(q)) => q,
            Some(Observed::VoxelCht { base_heat_w, .. }) => base_heat_w,
            _ => panic!("no heat_rate for {}", decl.name),
        },
        other => {
            let Some(Observed::Body {
                velocity_m_s: v,
                angular_velocity_rad_s: w,
            }) = obs
            else {
                panic!("no body observer for {other}");
            };
            let vals = [v[0], v[1], v[2], w[0], w[1], w[2]];
            let idx = [
                "velocity-x",
                "velocity-y",
                "velocity-z",
                "angular-velocity-x",
                "angular-velocity-y",
                "angular-velocity-z",
            ]
            .iter()
            .position(|k| *k == other)
            .unwrap();
            vals[idx]
        }
    }
}

fn assert_registry_parity(
    tag: &str,
    fsim: &[u8],
    packs: &[&[u8]],
    seed_override: Option<u64>,
    dt: f64,
    steps: usize,
    expected_inputs: &[&str],
) -> AssemblyRuntime {
    let mut rt = AssemblyRuntime::load(fsim, packs, seed_override).unwrap_or_else(|e| {
        panic!("{tag}: load failed: {e:?}");
    });
    let names: Vec<&str> = rt.inputs().iter().map(|i| i.name.as_str()).collect();
    assert_eq!(names, expected_inputs, "{tag} live inputs");
    let admitted =
        admit_assembly_source(fsim, &PackCatalog::from_raw_bytes(packs).unwrap()).unwrap();
    let mut direct = cli_registry()
        .lower(&admitted.draft, &admitted.card_store)
        .unwrap();
    assert_eq!(rt.block_modes(), direct.system.block_modes(), "{tag} modes");
    let (pool, gate) = (
        ArenaPool::new(ArenaConfig::default()),
        CancelGate::new_clock_free(),
    );
    let key = StreamKey {
        seed: seed_override.unwrap_or(admitted.seed),
        kernel_id: 119,
        tile: 0,
        iteration: 0,
    };
    let mut buf = vec![0.0; rt.snapshot_len()];
    let decls = &admitted.draft.input().probes;
    let mut expected: Vec<_> = decls
        .iter()
        .map(|decl| direct_probe_value(&direct, &admitted.draft, decl))
        .collect();
    rt.read_probes(&mut buf).unwrap();
    assert_eq!(buf, expected, "{tag} initial probes");
    for k in 0..steps {
        let before_s = direct.system.time_s();
        rt.step(dt).unwrap();
        pool.scope(|a| {
            let cx = Cx::new(&gate, a, key, Budget::INFINITE, ExecMode::Deterministic);
            direct.system.step(dt, &cx).unwrap();
        });
        rt.read_probes(&mut buf).unwrap();
        for (pi, decl) in decls.iter().enumerate() {
            let off = rt.probes().probes[pi].offset;
            let got = buf[off];
            let raw = direct_probe_value(&direct, &admitted.draft, decl);
            expected[pi] = match &decl.kind {
                ProbeKind::Thermocouple {
                    time_constant: Some(tau),
                    ..
                } => {
                    let elapsed_s = direct.system.time_s() - before_s;
                    expected[pi] + (1.0 - (-elapsed_s / tau.value).exp()) * (raw - expected[pi])
                }
                _ => raw,
            };
            assert_eq!(
                got.to_bits(),
                expected[pi].to_bits(),
                "{tag} probe {} step {k}",
                decl.name
            );
        }
    }
    assert_eq!(
        rt.ledger().energy_residual_j().to_bits(),
        direct.system.ledger().energy_residual_j().to_bits(),
        "{tag} ledger residual"
    );
    rt
}

#[cfg(feature = "cht-slices")]
#[test]
fn fin_base_power_and_temperature_follow_the_same_accepted_steps() {
    let rt = assert_registry_parity(
        "fin-base",
        include_bytes!("../../../examples/assemblies/pires_fonseca_laminar_fin_cht.fsim"),
        &[include_bytes!(
            "../../../examples/assemblies/packs/aluminum-pure-thermal-nbs-c447.fsmcdpk"
        )],
        None,
        2.0,
        2,
        &[],
    );
    assert_eq!(rt.probes().probes[1].unit, "W");
}

#[cfg(feature = "conduction-slices")]
#[test]
fn fe_contact_transfers_heat_between_nonmatching_meshes_in_the_runtime() {
    let assembly = include_bytes!("../../../examples/assemblies/nonmatching_thermal_pair.fsim");
    let rt = assert_registry_parity(
        "nonmatching_thermal_pair",
        assembly,
        &[AL_PACK, ATKINS_PACK],
        None,
        0.05,
        2,
        &[],
    );
    let mut temperatures = [0.0; 2];
    rt.read_probes(&mut temperatures).unwrap();
    let [hot, cold] = temperatures;
    assert!(290.0 < cold && cold < hot && hot < 305.0);
    // Identical materials and volumes give equal heat capacities on both meshes.
    assert!((hot + cold - 595.0).abs() < 1e-8);
}

#[test]
fn all_ten_example_assemblies_match_cli_registry() {
    type SweepCase<'a> = (&'a str, &'a [u8], &'a [&'a [u8]], f64, usize, &'a [&'a str]);
    let cases: &[SweepCase<'_>] = &[
        (
            "forced_oscillator",
            FORCED_FSIM,
            &[STEEL_PACK],
            1.0e-3,
            20,
            &["load"],
        ),
        (
            "two_mass_chain",
            TWO_MASS_FSIM,
            &[STEEL_PACK],
            1.0e-3,
            20,
            &["load"],
        ),
        (
            "gas_piston",
            GAS_FSIM,
            &[STEEL_PACK, N2_PACK],
            5.0e-4,
            15,
            &["ambient_pressure"],
        ),
        (
            "two_body_conduction",
            CONDUCTION_FSIM,
            &[AL_PACK, ATKINS_PACK],
            0.05,
            15,
            &[],
        ),
        ("srm1453_slab", SRM_FSIM, &[SRM_PACK], 0.01, 10, &[]),
        (
            "block_on_belt",
            BELT_FSIM,
            &[STEEL_PACK, KATS_PACK],
            1.0e-3,
            20,
            &[],
        ),
        (
            "shear_film_pair",
            FILM_FSIM,
            &[SENS_PACK, PG50_PACK],
            0.01,
            15,
            &[],
        ),
        (
            "rubber_mount_creep_288k",
            RUB288_FSIM,
            &[STEEL_PACK, SENS_PACK, RUBBER_PACK],
            0.25,
            2,
            &[],
        ),
        (
            "rubber_mount_creep_298k",
            RUB298_FSIM,
            &[STEEL_PACK, SENS_PACK, RUBBER_PACK],
            0.25,
            2,
            &[],
        ),
        (
            "thermo_mech_slider",
            SLIDER_FSIM,
            &[STEEL_PACK],
            1.0e-3,
            50,
            &[],
        ),
        // Past the latch's cut at step 32.
        (
            "elevator",
            ELEVATOR_FSIM,
            &[A36_PACK, ROPE_PACK, KATS_PACK],
            1.0 / 1_048_576.0,
            40,
            &[],
        ),
    ];
    for &(tag, fsim, packs, dt, steps, ins) in cases {
        assert_registry_parity(tag, fsim, packs, None, dt, steps, ins);
    }
    // Omitting the time constant keeps the original instantaneous observer.
    let no_lag = std::str::from_utf8(SLIDER_FSIM)
        .unwrap()
        .replace(" :time-constant 0.005s", "");
    assert_registry_parity(
        "thermo_mech_slider_no_lag",
        no_lag.as_bytes(),
        &[STEEL_PACK],
        None,
        1.0e-3,
        15,
        &[],
    );
}

/// G0/G2: pressure/volume/energy are the accepted gas state, not a fixed-Cv
/// reconstruction. The probes close the ideal-gas and independent system-work
/// identities during compression, and match the CLI's direct registry path.
#[test]
fn gas_state_probes_obey_the_gas_law_and_first_law() {
    let original = std::str::from_utf8(GAS_FSIM).unwrap();
    let prefix = original.trim_end().strip_suffix(')').unwrap();
    let text = format!(
        r#"{prefix}
  (probe "gas_p" :kind field-quantity :target "gas" :quantity "pressure" :dims (-1 1 -2 0 0 0) :sample-rate 2000Hz)
  (probe "gas_v" :kind field-quantity :target "gas" :quantity "volume" :dims (3 0 0 0 0 0) :sample-rate 2000Hz)
  (probe "gas_u" :kind field-quantity :target "gas" :quantity "internal-energy" :dims (2 1 -2 0 0 0) :sample-rate 2000Hz)
  (probe "gas_tc" :kind thermocouple :target "gas" :time-constant 0.01s :sample-rate 2000Hz)
)"#
    )
    .replace("-6361.725123519331N", "-6861.725123519331N");
    let packs = &[STEEL_PACK, N2_PACK];
    assert_registry_parity(
        "gas observables",
        text.as_bytes(),
        packs,
        None,
        5.0e-4,
        20,
        &["ambient_pressure"],
    );
    let mut rt = AssemblyRuntime::load(text.as_bytes(), packs, None).unwrap();
    let find = |name: &str| rt.probes().probes.iter().find(|p| p.name == name).unwrap();
    for (name, unit) in [("gas_p", "Pa"), ("gas_v", "m^3"), ("gas_u", "J")] {
        assert_eq!(find(name).unit, unit);
    }
    let [x, vel, temp, pressure, volume, energy, sensor] = [
        "piston_pos",
        "piston_vel",
        "gas_temp",
        "gas_p",
        "gas_v",
        "gas_u",
        "gas_tc",
    ]
    .map(|name| find(name).offset);
    let mut values = vec![0.0; rt.snapshot_len()];
    rt.read_probes(&mut values).unwrap();
    let area = std::f64::consts::PI * 0.15_f64.powi(2);
    let (volume0, energy0) = (area * 0.20, values[energy]);
    let invariant = 90_000.0 * volume0 / 300.0;
    assert!((values[pressure] - 90_000.0).abs() < 1.0e-9);
    assert!((values[volume] - volume0).abs() < 1.0e-15);
    assert_eq!(values[sensor], values[temp]);
    for step in 1..=20 {
        rt.step(5.0e-4).unwrap();
        rt.read_probes(&mut values).unwrap();
        let pv_t = values[pressure] * values[volume] / values[temp];
        assert!((pv_t / invariant - 1.0).abs() < 2.0e-14, "step {step}");
        assert!((values[volume] - volume0 - area * values[x]).abs() < 1.0e-13);
        let stored = values[energy] - energy0 + 0.5 * 7.8 * values[vel].powi(2);
        let work = -6861.725123519331 * values[x];
        assert!(
            (stored - work).abs() < 2.0e-9,
            "step {step}: {stored} != {work}"
        );
        assert!(values[sensor] >= 300.0 && values[sensor] <= values[temp]);
    }
    assert!(values[pressure] > 90_000.0 && values[volume] < volume0);
    assert!(values[energy] > energy0 && values[temp] > values[sensor]);

    for bad in [
        text.replace(
            ":quantity \"pressure\" :dims (-1 1 -2 0 0 0)",
            ":quantity \"pressure\" :dims (0 0 0 1 0 0)",
        ),
        text.replace(
            "\"gas_p\" :kind field-quantity :target \"gas\"",
            "\"gas_p\" :kind field-quantity :target \"piston\"",
        ),
        text.replace(
            ":quantity \"velocity\" :dims (1 0 -1 0 0 0)",
            ":quantity \"angular-velocity\" :dims (0 0 -1 0 0 0)",
        ),
    ] {
        let err = AssemblyRuntime::load(bad.as_bytes(), packs, None)
            .err()
            .unwrap();
        assert_eq!(err.code, "probe-unlowered");
    }
}

/// G1: a first-order sensor observing the endpoints of a uniform temperature
/// ramp has a closed-form geometric-series response; polling cannot change it.
#[test]
fn thermocouple_lag_matches_the_ramp_response_and_reads_are_idempotent() {
    let fsim = INLINE_THERMAL_FSIM.replace(
        "(probe \"hot_temp\" :kind thermocouple :target \"hot\" :sample-rate 20Hz)",
        "(probe \"hot_temp\" :kind thermocouple :target \"hot\" :sample-rate 20Hz :time-constant 0.2s)\n\
         (probe \"raw\" :kind thermocouple :target \"hot\" :sample-rate 20Hz)",
    );
    let mut rt = AssemblyRuntime::load(fsim.as_bytes(), &[AL_PACK], None).unwrap();
    let mut values = [0.0; 2];
    rt.read_probes(&mut values).unwrap();
    let initial = values[0];
    assert_eq!(values[0].to_bits(), values[1].to_bits());
    let (dt, tau) = (0.05_f64, 0.2_f64);
    let r = (-dt / tau).exp();
    let mut increment = 0.0;
    for n in 1..=20 {
        rt.step(dt).unwrap();
        rt.read_probes(&mut values).unwrap();
        if n == 1 {
            increment = values[1] - initial;
            assert!(increment > 0.0);
        }
        let expected = initial + increment * (f64::from(n) - r * (1.0 - r.powi(n)) / (1.0 - r));
        assert!(
            (values[0] - expected).abs() < 2.0e-11,
            "step {n}: {values:?}"
        );
        assert!(
            values[0] < values[1],
            "the sensor must lag the rising temperature"
        );
        let mut reread = [0.0; 2];
        rt.read_probes(&mut reread).unwrap();
        assert_eq!(values.map(f64::to_bits), reread.map(f64::to_bits));
    }
    let before = values.map(f64::to_bits);
    assert!(rt.step(-dt).is_err());
    rt.read_probes(&mut values).unwrap();
    assert_eq!(values.map(f64::to_bits), before);
    for tau in ["0s", "-0.2s"] {
        let invalid = fsim.replace(":time-constant 0.2s", &format!(":time-constant {tau}"));
        assert!(AssemblyRuntime::load(invalid.as_bytes(), &[AL_PACK], None).is_err());
    }
}

/// A source knot splits a requested runtime interval. The sensor must observe
/// both accepted temperatures, exactly as an explicitly stepped CLI trace does.
#[test]
fn thermocouple_lag_observes_each_accepted_event_substep() {
    let fsim = INLINE_THERMAL_FSIM
        .replace("(constant 500W)", "(table (0s 500W) (0.02s 500W) (0.05s 500W))")
        .replace(
            "(probe \"hot_temp\" :kind thermocouple :target \"hot\" :sample-rate 20Hz)",
            "(probe \"hot_temp\" :kind thermocouple :target \"hot\" :sample-rate 20Hz :time-constant 0.2s)",
        );
    let mut whole = AssemblyRuntime::load(fsim.as_bytes(), &[AL_PACK], None).unwrap();
    let mut split = AssemblyRuntime::load(fsim.as_bytes(), &[AL_PACK], None).unwrap();
    whole.step(0.05).unwrap();
    split.step(0.02).unwrap();
    split.step(0.05 - split.time_s()).unwrap();
    assert_eq!(whole.steps(), 2);
    assert_eq!(whole.steps(), split.steps());
    let (mut actual, mut expected) = ([0.0], [0.0]);
    whole.read_probes(&mut actual).unwrap();
    split.read_probes(&mut expected).unwrap();
    assert_eq!(actual.map(f64::to_bits), expected.map(f64::to_bits));
    assert_eq!(
        whole.ledger().energy_residual_j().to_bits(),
        split.ledger().energy_residual_j().to_bits(),
    );
}

#[test]
fn forced_oscillator_live_work_seed_override_and_no_source_parity() {
    let mut rt = assert_registry_parity(
        "forced_oscillator",
        FORCED_FSIM,
        &[STEEL_PACK],
        None,
        1.0e-3,
        50,
        &["load"],
    );
    assert!(rt.probes_json().contains("\"name\":\"mass_pos\""));
    assert_eq!(rt.inputs()[0].unit, "N");

    let drive_work = |r: &AssemblyRuntime| {
        let a = r
            .ledger()
            .nodes
            .iter()
            .find(|n| n.name == "runtime.runtime_input:load")
            .unwrap();
        (a.port_energy_in_j.value(), a.stored_change_j.value())
    };
    let (p0, s0) = drive_work(&rt);
    rt.step(1.0e-3).unwrap();
    assert!(rt.ledger().energy_residual_j().abs() < 1.0e-12);
    rt.set_input_by_name("load", -5.0).unwrap();
    rt.step(1.0e-3).unwrap();
    assert!(rt.ledger().energy_residual_j().abs() < 1.0e-12);
    for _ in 0..29 {
        rt.step(1.0e-3).unwrap();
    }
    let (p1, s1) = drive_work(&rt);
    assert!((p1 - p0).abs() > 1.0e-3 && ((p1 - p0) - (s1 - s0)).abs() < 1.0e-12);
    assert!(rt.ledger().energy_residual_j().abs() < 1.0e-12);
    assert!(rt.ledger_json().contains("frankensim.window_ledger.v1"));

    // Seed override re-admits cleanly and matches direct stepping under the overridden seed.
    assert_registry_parity(
        "forced_seed_override",
        FORCED_FSIM,
        &[STEEL_PACK],
        Some(0x9999),
        1.0e-3,
        10,
        &["load"],
    );

    // Graph with no constant source keeps identical solve modes & zero live inputs.
    let no_src: String = std::str::from_utf8(FORCED_FSIM)
        .unwrap()
        .lines()
        .filter(|l| !l.contains("(source \"load\""))
        .collect::<Vec<_>>()
        .join("\n");
    assert_registry_parity(
        "forced_no_source",
        no_src.as_bytes(),
        &[STEEL_PACK],
        None,
        1.0e-3,
        10,
        &[],
    );
}

#[test]
fn render_f32_parity_halt_and_probe_target_guards() {
    let (mut stepped, mut rendered) = (
        AssemblyRuntime::load(FORCED_FSIM, &[STEEL_PACK], None).unwrap(),
        AssemblyRuntime::load(FORCED_FSIM, &[STEEL_PACK], None).unwrap(),
    );
    stepped.set_input(0, 8.0).unwrap();
    rendered.set_input(0, 8.0).unwrap();
    let (mut block, mut buf) = ([0.0_f32; 16], [0.0_f64; 2]);
    assert_eq!(rendered.render_f32(0, 1.0e-3, 2, &mut block), 16);
    for s in block {
        stepped.step(1.0e-3).unwrap();
        stepped.step(1.0e-3).unwrap();
        stepped.read_probes(&mut buf).unwrap();
        assert_eq!(s.to_bits(), (buf[0] as f32).to_bits());
    }
    let mut bad = [1.0_f32; 4];
    assert_eq!(rendered.render_f32(0, -1.0, 1, &mut bad), 0);
    assert!(bad.iter().all(|s| s.to_bits() == 0) && rendered.is_halted());
    assert_eq!(rendered.take_refusal().unwrap().code, "invalid-dt");
    assert!(rendered.take_refusal().is_none());

    // Inline thermal fixture: thermal-only part refuses `position`; 1D part refuses `velocity-x`.
    assert!(AssemblyRuntime::load(INLINE_THERMAL_FSIM.as_bytes(), &[AL_PACK], None).is_ok());
    let bad_th = INLINE_THERMAL_FSIM.replace(
        "(probe \"hot_temp\" :kind thermocouple :target \"hot\" :sample-rate 20Hz)",
        "(probe \"p\" :kind field-quantity :target \"hot\" :quantity \"position\" :dims (1 0 0 0 0 0) :sample-rate 20Hz)",
    );
    assert_eq!(
        AssemblyRuntime::load(bad_th.as_bytes(), &[AL_PACK], None)
            .err()
            .unwrap()
            .code,
        "probe-unlowered"
    );
    let bad_vx = std::str::from_utf8(FORCED_FSIM).unwrap().replace(
        ":quantity \"velocity\" :dims (1 0 -1 0 0 0)",
        ":quantity \"velocity-x\" :dims (1 0 -1 0 0 0)",
    );
    assert_eq!(
        AssemblyRuntime::load(bad_vx.as_bytes(), &[STEEL_PACK], None)
            .err()
            .unwrap()
            .code,
        "probe-unlowered"
    );
}

fn scheduled_mass_runtime(events_s: Vec<f64>) -> AssemblyRuntime {
    let mut builder = fs_system::SystemBuilder::new();
    let mass = builder
        .add_with_tangent(
            "mass",
            fs_system::elements::Mass::new(2.0).unwrap(),
            Motion {
                position_m: 0.0,
                velocity_m_s: 1.0,
            },
        )
        .unwrap();
    builder
        .scheduled_boundary(
            builder.port(mass, "p").unwrap(),
            Box::new(|t, _, out| {
                out[0] = if t < 0.25 {
                    2.0
                } else if t < 0.75 {
                    -1.0
                } else {
                    4.0
                };
            }),
            events_s,
        )
        .unwrap();
    AssemblyRuntime::from_system(
        "scheduled mass",
        builder.seal().unwrap(),
        vec![],
        vec![fs_runtime::ProbeBinding {
            descriptor: fs_runtime::ProbeDescriptor {
                index: 0,
                name: "position".into(),
                kind: "field-quantity".into(),
                target: "mass".into(),
                quantity: "position".into(),
                unit: "m".into(),
                dims: [1, 0, 0, 0, 0, 0],
                offset: 0,
                len: 1,
                shape: Vec::new(),
            },
            reader: Box::new(move |s, out| {
                out[0] = s.state::<Motion>(mass).unwrap().position_m;
            }),
        }],
        7,
    )
    .unwrap()
}

/// G1: integrate a piecewise-constant force exactly at its declared jumps.
/// A rendered frame consumes its whole physical interval, even across events.
#[test]
fn scheduled_events_preserve_runtime_and_render_sample_clocks() {
    let mut runtime = scheduled_mass_runtime(vec![0.25, 0.75]);
    let report = runtime.step(1.0).unwrap();
    assert_eq!(report.time_s, 1.0);
    assert_eq!(report.dt_s, 1.0);
    assert_eq!(runtime.steps(), 3);
    let mut position = [0.0];
    runtime.read_probes(&mut position).unwrap();
    assert!((position[0] - 1.15625).abs() < 1.0e-14);
    assert!(runtime.ledger().energy_residual_j().abs() < 1.0e-13);

    let mut rendered = scheduled_mass_runtime(vec![0.25, 0.75]);
    let mut samples = [0.0; 2];
    assert_eq!(rendered.render_f32(0, 1.0, 1, &mut samples), 2);
    assert_eq!(rendered.time_s(), 2.0);
    assert_eq!(samples, [1.15625, 3.65625]);
}

#[test]
fn runtime_refuses_unrepresentable_intervals_before_stepping() {
    let mut runtime = scheduled_mass_runtime(vec![0.25, 0.75]);
    runtime.step(1.0).unwrap();
    let steps = runtime.steps();
    let refusal = runtime.step(f64::MIN_POSITIVE).unwrap_err();
    assert_eq!(refusal.code, "invalid-time-range");
    assert_eq!(runtime.steps(), steps);
    assert_eq!(runtime.time_s(), 1.0);
    assert!(runtime.is_halted());
    assert_eq!(runtime.take_refusal(), Some(refusal));
    assert!(runtime.take_refusal().is_none());
}

#[test]
fn runtime_bounds_internal_steps_and_retains_the_accepted_prefix() {
    let events = (1..=4097).map(|i| f64::from(i) / 8192.0).collect();
    let mut runtime = scheduled_mass_runtime(events);
    let mut samples = [1.0; 2];
    assert_eq!(runtime.render_f32(0, 1.0, 1, &mut samples), 0);
    assert_eq!(runtime.steps(), 4096);
    assert_eq!(runtime.time_s(), 0.5);
    assert_eq!(samples, [0.0; 2]);
    assert_eq!(runtime.take_refusal().unwrap().code, "runtime-step-limit");
    assert!(runtime.is_halted());
}

#[test]
fn microphone_samples_completed_intervals_across_kernel_events() {
    // Identical constant force, but with an authored knot halfway through a
    // mechanical sample. Explicitly split the reference physics at that knot,
    // sampling the reference microphone only at complete mechanical intervals.
    let source = std::str::from_utf8(DRUM_FSIM).unwrap().replace(
        "(constant -8938.319931279862N)",
        "(table (0s -8938.319931279862N) (0.000010416666666666666s -8938.319931279862N))",
    );
    let mut runtime = AssemblyRuntime::load(
        source.as_bytes(),
        &[MYLAR_PACK, HICKORY_PACK, N2_PACK],
        None,
    )
    .unwrap();
    let catalog = PackCatalog::from_raw_bytes(&[MYLAR_PACK, HICKORY_PACK, N2_PACK]).unwrap();
    let admitted = admit_assembly_source(source.as_bytes(), &catalog).unwrap();
    let mut direct = cli_registry()
        .lower(&admitted.draft, &admitted.card_store)
        .unwrap();
    let dt = 1.0 / 48_000.0;
    let mut microphone = AcousticMicrophone::from_draft_and_lowered(
        &admitted.draft.input().probes[0],
        &admitted.draft,
        &direct,
        dt,
    )
    .unwrap();
    let mut samples = [0.0; 96];
    assert_eq!(runtime.render_f32(0, dt, 1, &mut samples), samples.len());
    let pool = ArenaPool::new(ArenaConfig::default());
    let gate = CancelGate::new_clock_free();
    pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: admitted.seed,
                kernel_id: 119,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        for (i, sample) in samples.iter().enumerate() {
            if i == 0 {
                direct.system.step(dt / 2.0, &cx).unwrap();
                direct.system.step(dt / 2.0, &cx).unwrap();
            } else {
                direct.system.step(dt, &cx).unwrap();
            }
            let expected = microphone.advance(&direct.system).unwrap().unwrap() as f32;
            assert_eq!(sample.to_bits(), expected.to_bits(), "microphone frame {i}");
        }
    });
    assert_eq!(runtime.time_s().to_bits(), direct.system.time_s().to_bits());
    assert_eq!(runtime.steps(), 97);
    assert!(samples.iter().any(|p| p.abs() > 0.1));
    assert!(!runtime.is_halted());
    assert!(runtime.take_refusal().is_none());
}

#[test]
fn from_system_latches_inputs_per_step_and_rejects_bad_bindings() {
    let rendered = AssemblyRuntime::load(FORCED_FSIM, &[STEEL_PACK], None).unwrap();
    let (admitted, cell) = (
        admit_assembly_source(
            FORCED_FSIM,
            &PackCatalog::from_raw_bytes(&[STEEL_PACK]).unwrap(),
        )
        .unwrap(),
        std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0)),
    );
    let sys = || {
        cli_registry()
            .lower(&admitted.draft, &admitted.card_store)
            .unwrap()
            .system
    };
    let good_in = rendered.inputs()[0].clone();
    let mut latched_rt = AssemblyRuntime::from_system(
        "latch",
        sys(),
        vec![fs_runtime::InputBinding {
            descriptor: good_in.clone(),
            cell: std::sync::Arc::clone(&cell),
        }],
        vec![],
        1,
    )
    .unwrap();
    assert_eq!(
        cell.load(std::sync::atomic::Ordering::Relaxed),
        good_in.default_value.to_bits()
    );
    latched_rt.set_input(0, 42.0).unwrap();
    assert_eq!(
        cell.load(std::sync::atomic::Ordering::Relaxed),
        good_in.default_value.to_bits()
    );
    latched_rt.step(1.0e-3).unwrap();
    assert_eq!(
        cell.load(std::sync::atomic::Ordering::Relaxed),
        42.0_f64.to_bits()
    );
    let mut bad_in = good_in;
    bad_in.width = 0;
    let ins = vec![fs_runtime::InputBinding {
        descriptor: bad_in,
        cell,
    }];
    assert_eq!(
        AssemblyRuntime::from_system("a", sys(), ins, vec![], 1)
            .err()
            .unwrap()
            .code,
        "invalid-input"
    );
    let mut bad_pr = rendered.probes().probes[0].clone();
    (bad_pr.len, bad_pr.shape) = (2, vec![3]);
    let prs = vec![fs_runtime::ProbeBinding {
        descriptor: bad_pr,
        reader: Box::new(|_, d| d.fill(0.0)),
    }];
    assert_eq!(
        AssemblyRuntime::from_system("a", sys(), vec![], prs, 1)
            .err()
            .unwrap()
            .code,
        "invalid-probe"
    );
}

/// The child of a vertical prismatic joint takes its weight `m (g . n)`, which
/// the joint's receipt records. Free, it falls at `a = g . n` with `x = a t^2 /
/// 2`, exact to rounding because the midpoint rule is exact for a constant
/// force. On a spring of 200 N/m, damped near critically, it settles at the sag
/// `m (g . n) / k`.
#[test]
fn a_vertical_prismatic_child_falls_free_and_sags_on_a_spring() {
    let fsim = |joint: &str| {
        format!(
            r#"(assembly "vertical"
  (version 1) (units "SI") (seed 0x23)
  (versions (constellation "2026-07") (workspace "gallery-v1"))
  (budget (wall 60s) (mem 64MiB))
  (capability :cores 1cores :mem 64MiB :wall 60s :ops (assembly.*))
  (reference-state unloaded) (environment earth-lab-air)
  (time-plan :horizon 5s :dt 0.01s :sample-rate 100Hz)
  (part "mass" :kind rigid-body :geometry (box 0.1m 0.05m 0.05m)
    :material "steel-music-wire-ligo-p1400229" :query-temp 293.15K
    :physics (mechanics) :fidelity lumped)
  (joint "slide" :kind prismatic :parent root :child "mass" :axis (0 0 1){joint})
  (probe "mass_pos" :kind field-quantity :target "mass"
    :quantity "position" :dims (1 0 0 0 0 0) :sample-rate 100Hz)
)"#
        )
    };
    let (dt, a, k) = (0.01, -9.806_65, 200.0);
    let packs = PackCatalog::from_raw_bytes(&[STEEL_PACK]).unwrap();
    for (joint, steps) in [("", 100), (" :damping 40N*s/m :stiffness 200N/m", 500)] {
        let text = fsim(joint);
        let admitted = admit_assembly_source(text.as_bytes(), &packs).unwrap();
        let lowered = cli_registry().lower(&admitted.draft, &admitted.card_store);
        let receipt = &lowered.unwrap().receipt.joints[0].parameter_sources;
        let value = |name: &str| receipt.iter().find(|p| p.parameter == name).unwrap().value;
        let m = value("mass");
        let recorded = [value("gravity[2]"), value("axis_unit[2]"), value("weight")];
        let bits = |v: [f64; 3]| v.map(f64::to_bits);
        assert_eq!(bits(recorded), bits([a, 1.0, m * a]), "{recorded:?}");
        let mut rt = AssemblyRuntime::load(text.as_bytes(), &[STEEL_PACK], None).unwrap();
        let (mut buf, at) = (vec![0.0; rt.snapshot_len()], rt.probes().probes[0].offset);
        let near = |x: f64, exact: f64| (x - exact).abs() <= 1.0e-12 * exact.abs();
        for step in 1..=steps {
            rt.step(dt).unwrap();
            rt.read_probes(&mut buf).unwrap();
            let t = f64::from(step) * dt;
            let fall = a * t * t / 2.0;
            if joint.is_empty() {
                assert!(near(buf[at], fall), "step {step}: {} m", buf[at]);
            }
        }
        let sag = m * a / k;
        if !joint.is_empty() {
            assert!(near(buf[at], sag), "sag {sag} m: {} m", buf[at]);
        }
        assert!(rt.ledger().energy_residual_j().abs() < 1.0e-9, "{joint}");
    }
}

/// A revolute box turns about its centroid with the receipt's `rho n^T J n`. On
/// a spring at rest at its turn `theta0` it swings `theta_n = theta0 + (w0 /
/// omega) sin(n phi)`, `tan(phi / 2) = omega dt / 2`, also on a falling platform.
#[test]
fn a_revolute_child_swings_about_its_centroid_on_a_torsional_spring() {
    let ([lx, ly, lz], half, w0, dt) = ([0.5, 0.4, 0.1], 0.3_f64, 10.0, 0.001);
    let fsim = |n: [f64; 3], parent: &str, extra: &str| {
        let v = |s: f64, unit: &str| n.map(|a| format!("{:?}{unit}", s * a)).join(" ");
        let (axis, spin) = (v(1.0, ""), v(w0, "rad/s"));
        let turn = format!("{:?} {}", half.cos(), v(half.sin(), ""));
        format!(
            r#"(assembly "rotor"
  (version 1) (units "SI") (seed 0x23)
  (versions (constellation "2026-07") (workspace "gallery-v1"))
  (budget (wall 60s) (mem 64MiB))
  (capability :cores 1cores :mem 64MiB :wall 60s :ops (assembly.*))
  (reference-state unloaded) (environment earth-lab-air)
  (time-plan :horizon 1s :dt 0.001s :sample-rate 1000Hz)
  (part "rotor" :kind rigid-body :geometry (box {lx}m {ly}m {lz}m)
    :material "steel-music-wire-ligo-p1400229" :query-temp 293.15K
    :physics (mechanics) :fidelity lumped
    :initial (:position (0m 0m 0m) :orientation ({turn})
      :linear-velocity (0m/s 0m/s 0m/s) :angular-velocity ({spin})))
  (probe "turn" :kind field-quantity :target "rotor"
    :quantity "angle" :dims (0 0 0 0 0 0) :sample-rate 1000Hz){extra}
  (joint "pin" :kind revolute :parent {parent} :child "rotor" :axis ({axis})
    :stiffness 2000N*m/rad)
  (probe "spin" :kind field-quantity :target "rotor"
    :quantity "angular-velocity" :dims (0 0 -1 0 0 0) :sample-rate 1000Hz)
)"#
        )
    };
    let platform = r#"
  (part "platform" :kind rigid-body :geometry (box 0.1m 0.05m 0.05m)
    :material "steel-music-wire-ligo-p1400229" :query-temp 293.15K
    :physics (mechanics) :fidelity lumped)
  (joint "slide" :kind prismatic :parent root :child "platform" :axis (0 0 1))
  (probe "fall" :kind field-quantity :target "platform"
    :quantity "position" :dims (1 0 0 0 0 0) :sample-rate 1000Hz)"#;
    let packs = PackCatalog::from_raw_bytes(&[STEEL_PACK]).unwrap();
    let lower = |text: &str| {
        let admitted = admit_assembly_source(text.as_bytes(), &packs).unwrap();
        cli_registry().lower(&admitted.draft, &admitted.card_store)
    };
    let (x, y, z) = ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]);
    let sums = [ly * ly + lz * lz, lx * lx + lz * lz, lx * lx + ly * ly];
    let on = "\"platform\"";
    for (i, n, parent, extra) in [(0, x, "root", ""), (1, y, "root", ""), (2, z, on, platform)] {
        let text = fsim(n, parent, extra);
        let receipt = lower(&text).unwrap().receipt;
        let rotor = &receipt.components[0].parameter_sources;
        let value = |name: &str| rotor.iter().find(|p| p.parameter == name).unwrap().value;
        let [rho, v, inertia] = ["density", "volume", "moment_of_inertia"].map(value);
        let exact = rho * (v * sums[i] / 12.0);
        assert_eq!(inertia.to_bits(), exact.to_bits(), "{n:?}");
        let (theta0, omega) = (value("initial_turn_rad"), (2000.0 / inertia).sqrt());
        assert!((theta0 - 2.0 * half).abs() <= 1.0e-15, "{n:?}: {theta0}");
        let phi = 2.0 * (omega * dt / 2.0).atan();
        let mut rt = AssemblyRuntime::load(text.as_bytes(), &[STEEL_PACK], None).unwrap();
        let mut buf = vec![0.0; rt.snapshot_len()];
        let at: Vec<usize> = rt.probes().probes.iter().map(|p| p.offset).collect();
        let spin = rt
            .probes()
            .probes
            .iter()
            .find(|p| p.name == "spin")
            .unwrap();
        assert_eq!(spin.unit, "rad/s");
        let spin_at = spin.offset;
        let fall_at = rt
            .probes()
            .probes
            .iter()
            .find(|p| p.name == "fall")
            .map(|p| p.offset);
        for step in 1..=500_u32 {
            let refusal = rt.step(dt).err();
            assert!(refusal.is_none(), "{n:?} {step}: {refusal:?}");
            rt.read_probes(&mut buf).unwrap();
            let k = f64::from(step);
            let theta = theta0 + w0 / omega * (k * phi).sin();
            let (got, tol) = (buf[at[0]], 16.0 * f64::EPSILON * (theta0 + w0 / omega) * k);
            assert!((got - theta).abs() <= tol, "{n:?} {step}: {got}");
            let spin = w0 * (k * phi).cos();
            assert!((buf[spin_at] - spin).abs() <= 32.0 * f64::EPSILON * w0 * k);
            if let Some(j) = fall_at {
                let (fell, fall) = (buf[j], -9.806_65 * (k * dt) * (k * dt) / 2.0);
                assert!((fell / fall - 1.0).abs() <= 1.0e-12, "{step}: {fell}");
            }
        }
        assert!(rt.ledger().energy_residual_j().abs() < 1.0e-9, "{n:?}");
    }
    let refused = |text: &str, why: &str| {
        let refusal = format!("{:?}", lower(text).err().unwrap());
        assert!(refusal.contains(why), "{refusal}");
    };
    let slid = platform.replace(":child \"platform\"", ":child \"rotor\"");
    refused(&fsim(z, "root", &slid), "prismatic joint `slide`");
    let turning = platform.replace("prismatic", "revolute");
    let turning = turning.replace("(0 0 1))", "(0 0 1) :stiffness 1N*m/rad)");
    refused(&fsim(z, on, &turning), "its parent turns");
    let off = fsim(x, "root", "").replace(":axis (1.0 0.0 0.0)", ":axis (0.0 1.0 0.0)");
    refused(&off, "it refuses initial.orientation");
    let angled = platform.replace("\"position\" :dims (1", "\"angle\" :dims (0");
    let angle = fsim(z, on, &angled);
    let place = fsim(z, "root", "").replace("\"angle\" :dims (0", "\"position\" :dims (1");
    let spun = place.replace("\"position\" :dims (1 0 0", "\"velocity\" :dims (1 0 -1");
    for text in [angle, place, spun] {
        let load = AssemblyRuntime::load(text.as_bytes(), &[STEEL_PACK], None);
        assert_eq!(load.err().unwrap().code, "probe-unlowered");
    }
}

/// A revolute box's receipt inertia is `rho n^T J n` for the unit vector `n` of
/// its joint's axis: about the oblique `(0 0.6 0.8)` it is `0.36 J_y + 0.64 J_z`,
/// and about `(0 0 2)` and `(0 0 -1)` it is the inertia about `(0 0 1)`.
#[test]
fn a_revolute_childs_inertia_is_the_quadratic_form_of_its_unit_axis() {
    let [lx, ly, lz] = [0.5, 0.4, 0.1];
    let packs = PackCatalog::from_raw_bytes(&[STEEL_PACK]).unwrap();
    let lowered = |axis: &str| {
        let text = format!(
            r#"(assembly "rotor"
  (version 1) (units "SI") (seed 0x23)
  (versions (constellation "2026-07") (workspace "gallery-v1"))
  (budget (wall 60s) (mem 64MiB))
  (capability :cores 1cores :mem 64MiB :wall 60s :ops (assembly.*))
  (reference-state unloaded) (environment earth-lab-air)
  (time-plan :horizon 1s :dt 0.001s :sample-rate 1000Hz)
  (part "rotor" :kind rigid-body :geometry (box {lx}m {ly}m {lz}m)
    :material "steel-music-wire-ligo-p1400229" :query-temp 293.15K
    :physics (mechanics) :fidelity lumped)
  (joint "pin" :kind revolute :parent root :child "rotor" :axis ({axis})
    :stiffness 2000N*m/rad)
)"#
        );
        let admitted = admit_assembly_source(text.as_bytes(), &packs).unwrap();
        let lowered = cli_registry().lower(&admitted.draft, &admitted.card_store);
        let receipt = lowered.unwrap().receipt;
        let rotor = &receipt.components[0].parameter_sources;
        let value = |name: &str| rotor.iter().find(|p| p.parameter == name).unwrap().value;
        ["density", "moment_of_inertia"].map(value)
    };
    let [rho, oblique] = lowered("0 0.6 0.8");
    let [j_y, j_z] = [lx * lx + lz * lz, lx * lx + ly * ly].map(|s| lx * ly * lz * s / 12.0);
    let (exact, tol) = (rho * (0.36 * j_y + 0.64 * j_z), 1.0e-15);
    assert!((oblique / exact - 1.0).abs() <= tol, "{oblique} {exact}");
    let unit = lowered("0 0 1")[1];
    for axis in ["0 0 2", "0 0 -1"] {
        assert_eq!(lowered(axis)[1].to_bits(), unit.to_bits(), "{axis}");
    }
}

/// A 15 g pawl (0.04 x 0.004 x 0.011 82 m) on 0.05 N m/rad, whose stage slope
/// I / dt is far below one, swings like the box above at 1 ms and at 0.1 ms.
/// While the monolithic solve floored that slope at one, its audit refused step
/// 33 at 1 ms and step 7 at 0.1 ms.
#[test]
fn a_pawl_sized_revolute_child_swings_on_a_soft_torsional_spring() {
    let ([lx, ly, lz], half, w0, stiffness) = ([0.04, 0.004, 0.011_82], 0.3_f64, 10.0, 0.05);
    let fsim = |dt: f64, rate: &str| {
        let (c, s) = (half.cos(), half.sin());
        format!(
            r#"(assembly "pawl"
  (version 1) (units "SI") (seed 0x23)
  (versions (constellation "2026-07") (workspace "gallery-v1"))
  (budget (wall 60s) (mem 64MiB))
  (capability :cores 1cores :mem 64MiB :wall 60s :ops (assembly.*))
  (reference-state unloaded) (environment earth-lab-air)
  (time-plan :horizon 1s :dt {dt:?}s :sample-rate {rate}Hz)
  (part "pawl" :kind rigid-body :geometry (box {lx}m {ly}m {lz}m)
    :material "steel-music-wire-ligo-p1400229" :query-temp 293.15K
    :physics (mechanics) :fidelity lumped
    :initial (:position (0m 0m 0m) :orientation ({c:?} {s:?} 0.0 0.0)
      :linear-velocity (0m/s 0m/s 0m/s) :angular-velocity ({w0:?}rad/s 0.0rad/s 0.0rad/s)))
  (probe "turn" :kind field-quantity :target "pawl"
    :quantity "angle" :dims (0 0 0 0 0 0) :sample-rate {rate}Hz)
  (joint "pin" :kind revolute :parent root :child "pawl" :axis (1.0 0.0 0.0)
    :stiffness {stiffness:?}N*m/rad)
)"#
        )
    };
    let packs = PackCatalog::from_raw_bytes(&[STEEL_PACK]).unwrap();
    for (dt, rate) in [(0.001, "1000"), (0.000_1, "10000")] {
        let text = fsim(dt, rate);
        let admitted = admit_assembly_source(text.as_bytes(), &packs).unwrap();
        let lowered = cli_registry()
            .lower(&admitted.draft, &admitted.card_store)
            .unwrap();
        let sources = &lowered.receipt.components[0].parameter_sources;
        let rho = sources
            .iter()
            .find(|p| p.parameter == "density")
            .unwrap()
            .value;
        let inertia = rho * (lx * ly * lz) * (ly * ly + lz * lz) / 12.0;
        let omega = (stiffness / inertia).sqrt();
        let (theta0, phi) = (2.0 * half, 2.0 * (omega * dt / 2.0).atan());
        let mut rt = AssemblyRuntime::load(text.as_bytes(), &[STEEL_PACK], None).unwrap();
        let mut buf = vec![0.0; rt.snapshot_len()];
        let at = rt.probes().probes[0].offset;
        for step in 1..=500_u32 {
            let refusal = rt.step(dt).err();
            assert!(refusal.is_none(), "{dt} {step}: {refusal:?}");
            rt.read_probes(&mut buf).unwrap();
            let k = f64::from(step);
            let theta = theta0 + w0 / omega * (k * phi).sin();
            let tol = 16.0 * f64::EPSILON * (theta0 + w0 / omega) * k;
            assert!((buf[at] - theta).abs() <= tol, "{dt} {step}: {}", buf[at]);
        }
        assert!(rt.ledger().energy_residual_j().abs() < 1.0e-9, "{dt}");
    }
}

/// The pawl-sized child on a leaf that rests at its joint's `:rest`, not at the start turn:
/// O3b's leaf rests at 0 while its pawl starts retracted at 0.6 rad. The spring starts at the
/// rest less the start turn, bit for bit, and the receipt records the rest; the turn is the
/// discrete oscillator about the rest, `rest + (theta0 - rest) cos(k phi) + w0 / omega sin(k
/// phi)`, `phi = 2 atan(omega dt / 2)`, within 16 eps a step.
#[test]
fn a_revolute_childs_leaf_rests_at_its_joints_rest_not_at_its_start() {
    let ([lx, ly, lz], half, stiffness, dt) = ([0.04, 0.004, 0.011_82], 0.3_f64, 0.05, 1.0e-4);
    let fsim = |w0: f64, rest: f64| {
        let (c, s) = (half.cos(), half.sin());
        format!(
            r#"(assembly "pawl"
  (version 1) (units "SI") (seed 0x23)
  (versions (constellation "2026-07") (workspace "gallery-v1"))
  (budget (wall 60s) (mem 64MiB))
  (capability :cores 1cores :mem 64MiB :wall 60s :ops (assembly.*))
  (reference-state unloaded) (environment earth-lab-air)
  (time-plan :horizon 1s :dt {dt:?}s :sample-rate 10000Hz)
  (part "pawl" :kind rigid-body :geometry (box {lx}m {ly}m {lz}m)
    :material "steel-music-wire-ligo-p1400229" :query-temp 293.15K
    :physics (mechanics) :fidelity lumped
    :initial (:position (0m 0m 0m) :orientation ({c:?} {s:?} 0.0 0.0)
      :linear-velocity (0m/s 0m/s 0m/s) :angular-velocity ({w0:?}rad/s 0.0rad/s 0.0rad/s)))
  (probe "turn" :kind field-quantity :target "pawl"
    :quantity "angle" :dims (0 0 0 0 0 0) :sample-rate 10000Hz)
  (joint "pin" :kind revolute :parent root :child "pawl" :axis (1.0 0.0 0.0)
    :stiffness {stiffness:?}N*m/rad :rest {rest:?}rad)
)"#
        )
    };
    let packs = PackCatalog::from_raw_bytes(&[STEEL_PACK]).unwrap();
    for (w0, rest) in [(0.0, 0.0), (10.0, 0.25)] {
        let text = fsim(w0, rest);
        let admitted = admit_assembly_source(text.as_bytes(), &packs).unwrap();
        let lowered = cli_registry()
            .lower(&admitted.draft, &admitted.card_store)
            .unwrap();
        let part = &lowered.receipt.components[0].parameter_sources;
        let (rho, theta0) = (source(part, "density"), source(part, "initial_turn_rad"));
        let declared = source(&lowered.receipt.joints[0].parameter_sources, "rest");
        assert_eq!(declared.to_bits(), rest.to_bits(), "the receipt's rest");
        let leaf = lowered.node_map["joint.pin.spring"];
        let stretch = *lowered.system.state::<f64>(leaf).unwrap();
        let want = (rest - theta0).to_bits();
        assert_eq!(stretch.to_bits(), want, "{rest}: the start stretch");
        let inertia = rho * (lx * ly * lz) * (ly * ly + lz * lz) / 12.0;
        let omega = (stiffness / inertia).sqrt();
        let phi = 2.0 * (omega * dt / 2.0).atan();
        let mut rt = AssemblyRuntime::load(text.as_bytes(), &[STEEL_PACK], None).unwrap();
        let mut buf = vec![0.0; rt.snapshot_len()];
        let at = rt.probes().probes[0].offset;
        let size = rest.abs() + (theta0 - rest).abs() + w0 / omega;
        for step in 1..=500_u32 {
            let refusal = rt.step(dt).err();
            assert!(refusal.is_none(), "{rest} {step}: {refusal:?}");
            rt.read_probes(&mut buf).unwrap();
            let k = f64::from(step);
            let swing = (theta0 - rest) * (k * phi).cos() + w0 / omega * (k * phi).sin();
            let tol = 16.0 * f64::EPSILON * size * k;
            let off = (buf[at] - rest - swing).abs();
            assert!(off <= tol, "{rest} {step}: {}", buf[at]);
        }
    }
}

/// A revolute joint with neither stiffness nor damping is free (a zero-effort member, receipted
/// as `free_effort`): its child turns on the inertia its part lowers, as O3b's pawl does without
/// its leaf. The rotor's turn grows by its spin each step, within 4 eps a step; its corner
/// strikes a lossless ground plate and it leaves spinning back at its spin, within 1e-6. With no
/// interface acting on it, it still lowers, and coasts.
#[test]
fn a_bare_revolute_joint_lets_its_child_turn_on_its_inertia_alone() {
    let (w0, dt) = (2.0, ROTOR_DT);
    let theta0 = 2.0 * ROTOR_HALF.sin().atan2(ROTOR_HALF.cos());
    let face = rotor_tip_x(theta0) + 2.5e-4;
    let text = pinned_rotor(w0, 2.5e-4, Some(""));
    let lowered = lower_rotor(&text).unwrap();
    let joint = &lowered.receipt.joints[0].parameter_sources;
    assert_eq!(source(joint, "free_effort").to_bits(), 0.0_f64.to_bits());
    let turn = rotor_turns(&text, theta0, 3000);
    let free = |k: u32| theta0 + w0 * dt * f64::from(k);
    let open = (1_u32..3000).take_while(|&k| rotor_tip_x(free(k)) < face);
    let open = open.last().unwrap_or(0);
    assert!(open > 100, "{open} free steps");
    for (k, theta) in (0..=open).zip(&turn) {
        let tol = 4.0 * f64::EPSILON * f64::from(k);
        assert!((theta - free(k)).abs() <= tol, "free at {k}: {theta}");
    }
    let back = (turn[3000] - turn[2999]) / dt;
    let off = (back + w0).abs();
    assert!(off <= 1.0e-6 * w0, "struck back at {back} rad/s");
    let coast = lower_rotor(&pinned_rotor(w0, 2.5e-4, None));
    assert!(coast.is_ok(), "{:?}", coast.err());
}

/// A pressed start is declared: the rotor's corner overlaps the plate by `c` at rest, and the
/// contact's `:initial-closure` states it to 1e-6 of the pose's closure; undeclared, or 2e-6
/// of it off, the overlap is refused. The contact starts at the pose's closure (minus the
/// receipt's start gap, bit for bit), and lossless it gives the rotor back the energy it
/// stores, `(2/5) K c^(5/2)`, `K = (4/3) E* sqrt(R*)`: the rotor leaves at minus
/// `sqrt(2 E / I)`, within 1e-6.
#[test]
fn a_declared_pressed_start_gives_the_rotor_back_the_energy_the_contact_stores() {
    let c = 1.0e-4;
    let theta0 = 2.0 * ROTOR_HALF.sin().atan2(ROTOR_HALF.cos());
    let declared = |c: f64| format!(":initial-closure {c:?}m");
    let undeclared = pinned_rotor(0.0, -c, Some(""));
    let why = lower_rotor(&undeclared).err().unwrap_or_default();
    assert!(why.contains("undeclared"), "{why}");
    let off = pinned_rotor(0.0, -c, Some(&declared(c * (1.0 + 2.0e-6))));
    let why = lower_rotor(&off).err().unwrap_or_default();
    assert!(why.contains("not the pose's"), "{why}");
    let text = pinned_rotor(0.0, -c, Some(&declared(c)));
    let receipt = lower_rotor(&text).unwrap().receipt;
    let hit = &receipt.interfaces[0].parameter_sources;
    let names = ["start_gap", "initial_closure", "declared_closure"];
    let [g0, start, said] = names.map(|n| source(hit, n));
    assert_eq!(start.to_bits(), (-g0).to_bits(), "the pose's closure");
    assert_eq!(said.to_bits(), c.to_bits(), "the declared closure");
    let [e_star, r_star] = ["effective_modulus", "effective_radius"].map(|n| source(hit, n));
    let mut parts = receipt.components.iter().map(|r| &r.parameter_sources[..]);
    let has = |s: &&[ParameterProvenance]| s.iter().any(|p| p.parameter == "moment_of_inertia");
    let inertia = source(parts.find(has).unwrap(), "moment_of_inertia");
    let stored = 0.4 * (4.0 / 3.0) * e_star * r_star.sqrt() * start.powf(2.5);
    let leave = -(2.0 * stored / inertia).sqrt();
    let turn = rotor_turns(&text, theta0, 4000);
    let open = rotor_tip_x(turn[4000]) < rotor_tip_x(theta0) - c;
    assert!(open, "the corner has not left");
    let rate = (turn[4000] - turn[3999]) / ROTOR_DT;
    let off = (rate - leave).abs() / leave.abs();
    assert!(off <= 1.0e-6, "{rate} rad/s, not {leave}");
}

/// Half the rotor's start turn about z [rad], and the step of its runs [s].
const ROTOR_HALF: f64 = 0.25;
const ROTOR_DT: f64 = 1.0e-5;

/// The x of the rotor's corner `(0.25 -0.2 0)` [m] at the turn `t` about z.
fn rotor_tip_x(t: f64) -> f64 {
    0.25 * t.cos() + 0.2 * t.sin()
}

/// A hickory box on a bare revolute pin about z at the origin, at the turn `2 ROTOR_HALF` and
/// spin `w0`, whose corner is `gap` [m] before a ground PET plate's face (an overlap if
/// negative). The Hertz contact between them takes the extra `keys`; `None` drops it.
fn pinned_rotor(w0: f64, gap: f64, keys: Option<&str>) -> String {
    let theta0 = 2.0 * ROTOR_HALF.sin().atan2(ROTOR_HALF.cos());
    let (lx, face) = (0.02, rotor_tip_x(theta0) + gap);
    let wood = r#":material "carya-ovata" :query-at (T 293.15K moisture_content 0.12)
    :physics (mechanics) :fidelity lumped"#;
    let hit = keys.map_or(String::new(), |keys| {
        format!(
            r#"(interface "hit" :kind hertz-contact :a "rotor" :b "plate"
    :point (0.25m -0.2m 0m) :normal (-1 0 0) :tip-radius 0.0004m
    :maximum-force 100000N :maximum-penetration 0.001m {keys})"#
        )
    });
    format!(
        r#"(assembly "free"
  (version 1) (units "SI") (seed 0x23)
  (versions (constellation "2026-07") (workspace "gallery-v1"))
  (budget (wall 60s) (mem 64MiB))
  (capability :cores 1cores :mem 64MiB :wall 60s :ops (assembly.*))
  (reference-state unloaded) (environment earth-lab-air)
  (time-plan :horizon 0.1s :dt {ROTOR_DT:?}s :sample-rate 100000Hz)
  (part "rotor" :kind rigid-body :geometry (box 0.5m 0.4m 0.1m) {wood}
    :initial (:position (0m 0m 0m) :orientation ({c:?} 0 0 {s:?})
      :linear-velocity (0m/s 0m/s 0m/s) :angular-velocity (0rad/s 0rad/s {w0:?}rad/s)))
  (part "plate" :kind driven-body :geometry (box {lx:?}m 0.1m 0.1m)
    :material "polyethylene-terephthalate" :query-temp 293.15K :physics (mechanics) :fidelity lumped
    :initial (:position ({px:?}m -0.07m 0m) :orientation (1 0 0 0)
      :linear-velocity (0m/s 0m/s 0m/s) :angular-velocity (0rad/s 0rad/s 0rad/s)))
  (probe "turn" :kind field-quantity :target "rotor"
    :quantity "angle" :dims (0 0 0 0 0 0) :sample-rate 100000Hz)
  (joint "pin" :kind revolute :parent root :child "rotor" :axis (0 0 1))
  {hit}
)"#,
        c = ROTOR_HALF.cos(),
        s = ROTOR_HALF.sin(),
        px = face + lx / 2.0,
    )
}

/// Lowers a `pinned_rotor` text, the refusal as its text.
fn lower_rotor(text: &str) -> Result<LoweredSystem, String> {
    let catalog = PackCatalog::from_raw_bytes(&[HICKORY_PACK, MYLAR_PACK]).unwrap();
    let admitted = admit_assembly_source(text.as_bytes(), &catalog).unwrap();
    let lowered = cli_registry().lower(&admitted.draft, &admitted.card_store);
    lowered.map_err(|e| e.to_string())
}

/// The rotor's turn at the start and after each of `steps` steps of `ROTOR_DT` [rad].
fn rotor_turns(text: &str, theta0: f64, steps: usize) -> Vec<f64> {
    let packs = [HICKORY_PACK, MYLAR_PACK];
    let mut rt = AssemblyRuntime::load(text.as_bytes(), &packs, None).unwrap();
    let mut buf = vec![0.0; rt.snapshot_len()];
    let at = rt.probes().probes[0].offset;
    let mut turn = vec![theta0];
    for _ in 0..steps {
        rt.step(ROTOR_DT).unwrap();
        rt.read_probes(&mut buf).unwrap();
        turn.push(buf[at]);
    }
    turn
}

/// A box on a pin, carried by a slide, strikes a ground plate with its corner `d`; the receipt
/// holds the `.fsim`'s face, tip and start. Each step the pose is the bodies' coordinates bit for
/// bit and the closure minus the gap at them within 16 eps a step, terms under 1 m (`PoseGap`
/// gives the exact secant). The rebound is `e` to the step error, plus 1e-6 for turn and springs.
#[test]
fn a_turning_box_strikes_a_ground_plate_with_its_corner() {
    let (x0, v0, e, d, lx, half) = (-0.05, 0.5, 0.8, [0.25, -0.2], 0.02, 0.25_f64);
    let theta0 = 2.0 * half.sin().atan2(half.cos());
    let tip = |t: f64| {
        let (c, s) = (t.cos(), t.sin());
        [d[0] * c - d[1] * s, d[0] * s + d[1] * c]
    };
    let px = tip(theta0)[0] + 2.5e-4 + lx / 2.0;
    let ax = px - lx / 2.0;
    let gap = |s: f64, t: f64| ax - (s - x0 + tip(t)[0]);
    let wood = r#":material "carya-ovata" :query-at (T 293.15K moisture_content 0.12)
    :physics (mechanics) :fidelity lumped"#;
    let still = |v: f64| {
        format!(":linear-velocity ({v:?}m/s 0m/s 0m/s) :angular-velocity (0rad/s 0rad/s 0rad/s)")
    };
    let text = format!(
        r#"(assembly "corner"
  (version 1) (units "SI") (seed 0x23)
  (versions (constellation "2026-07") (workspace "gallery-v1"))
  (budget (wall 60s) (mem 64MiB))
  (capability :cores 1cores :mem 64MiB :wall 60s :ops (assembly.*))
  (reference-state unloaded) (environment earth-lab-air)
  (time-plan :horizon 0.01s :dt 0.00001s :sample-rate 100000Hz)
  (part "platform" :kind rigid-body :geometry (box 0.1m 0.05m 0.05m) {wood}
    :initial (:position ({x0:?}m 0m 0m) :orientation (1 0 0 0) {go}))
  (part "rotor" :kind rigid-body :geometry (box 0.5m 0.4m 0.1m) {wood}
    :initial (:position (0m 0m 0m) :orientation ({c:?} 0 0 {s:?}) {stop}))
  (part "plate" :kind driven-body :geometry (box {lx:?}m 0.1m 0.1m)
    :material "polyethylene-terephthalate" :query-temp 293.15K :physics (mechanics) :fidelity lumped
    :initial (:position ({px:?}m -0.07m 0m) :orientation (1 0 0 0) {stop}))
  (joint "slide" :kind prismatic :parent root :child "platform" :axis (1 0 0)
    :stiffness 0.000001N/m)
  (joint "pin" :kind revolute :parent "platform" :child "rotor" :axis (0 0 1) :stiffness 20N*m/rad)
  (interface "hit" :kind hertz-contact :a "rotor" :b "plate" :point (0.25m -0.2m 0m)
    :normal (-1 0 0) :tip-radius 0.0004m :restitution {e:?} :approach-speed {v0:?}m/s
    :maximum-force 100000N :maximum-penetration 0.001m)
)"#,
        c = half.cos(),
        s = half.sin(),
        go = still(v0),
        stop = still(0.0),
    );
    let packs = PackCatalog::from_raw_bytes(&[HICKORY_PACK, MYLAR_PACK]).unwrap();
    let admitted = admit_assembly_source(text.as_bytes(), &packs).unwrap();
    let lower = || cli_registry().lower(&admitted.draft, &admitted.card_store);
    let lowered = lower().unwrap();
    let receipt = &lowered.receipt.interfaces[0].parameter_sources;
    let value = |name: &str| receipt.iter().find(|p| p.parameter == name).unwrap().value;
    let names = "face_point[0] face_point[1] face_span face_depth face_normal[0] face_normal[1] \
        tip_offset[0] tip_offset[1] pivot_at_s0[0] pivot_at_s0[1] slide_axis[0] slide_axis[1] \
        start_s start_turn start_gap effective_radius";
    let g0 = gap(x0, theta0);
    let want = [
        ax, -0.07, 0.1, lx, -1.0, 0.0, d[0], d[1], -x0, 0.0, 1.0, 0.0, x0, theta0, g0, 4.0e-4,
    ];
    let tol = 4.0 * f64::EPSILON;
    for (name, want) in names.split_whitespace().zip(want) {
        let got = value(name);
        assert!((got - want).abs() <= tol, "receipt {name}: {got}");
    }
    let pool = ArenaPool::new(ArenaConfig::default());
    let gate = CancelGate::new_clock_free();
    let key = StreamKey {
        seed: admitted.seed,
        kernel_id: 119,
        tile: 0,
        iteration: 0,
    };
    let rebound = |dt: f64| {
        let mut lowered = lower().unwrap();
        let names = ["platform", "rotor", "interface.hit", "interface.hit.pose"];
        let [slide, pin, hit, pose] = names.map(|n| lowered.node_map[n]);
        let mut touched = false;
        for k in 1..=4000_u32 {
            pool.scope(|a| {
                let cx = Cx::new(&gate, a, key, Budget::INFINITE, ExecMode::Deterministic);
                lowered.system.step(dt, &cx).unwrap();
            });
            let sys = &lowered.system;
            let [x, w] = [slide, pin].map(|n| sys.state::<Motion>(n).unwrap());
            let q = sys.state::<Pose>(pose).unwrap();
            let bits = [q.s_m, q.theta_rad, x.position_m, w.position_m].map(f64::to_bits);
            assert!(bits[..2] == bits[2..], "pose at step {k}: {q:?}");
            let closure = sys.state::<ContactState>(hit).unwrap().closure_m;
            let g = gap(x.position_m, w.position_m);
            let tol = 16.0 * f64::EPSILON * f64::from(k);
            let off = closure + g;
            assert!(off.abs() <= tol, "closure at step {k}: off by {off:e}");
            touched |= closure > 0.0;
            if touched && closure < 0.0 {
                return (w.velocity_m_s * tip(w.position_m)[1] - x.velocity_m_s) / v0;
            }
        }
        panic!("no rebound in 4000 steps of {dt} s");
    };
    let (coarse, fine) = (rebound(1.0e-5), rebound(5.0e-6));
    let why = format!("rebound {coarse} at dt, {fine} at dt/2, declared {e}");
    assert!((fine - e).abs() <= (coarse - fine).abs() + 1.0e-6, "{why}");
}

/// The rope tests' hoist: a car on a vertical slide, started at `z0`, hangs from a ground beam
/// 1 m up by a 3 mm rope of the wire-rope card, which breaks at `fmax` newtons.
fn hoist(z0: f64, fmax: f64) -> String {
    format!(
        r#"(assembly "hoist"
  (version 1) (units "SI") (seed 0x23)
  (versions (constellation "2026-07") (workspace "gallery-v1"))
  (budget (wall 60s) (mem 64MiB))
  (capability :cores 1cores :mem 64MiB :wall 60s :ops (assembly.*))
  (reference-state unloaded) (environment earth-lab-air)
  (time-plan :horizon 0.1s :dt 0.0001s :sample-rate 10000Hz)
  (part "car" :kind rigid-body :geometry (box 0.1m 0.05m 0.05m) {steel}
    :initial (:position ({z0:?}m 0m 0m) :orientation (1 0 0 0) {still}))
  (part "beam" :kind driven-body :geometry (box 0.1m 0.1m 0.1m) {steel}
    :initial (:position (0m 0m 1m) :orientation (1 0 0 0) {still}))
  (joint "shaft" :kind prismatic :parent root :child "car" :axis (0 0 1))
  (interface "rope" :kind rope :a "car" :b "beam" :point (0m 0m 0.025m) :normal (0 0 1)
    :diameter 0.003m :length 0.95m :maximum-force {fmax:?}N :material "wire-rope-6x19m-fc")
  (probe "car_pos" :kind field-quantity :target "car"
    :quantity "position" :dims (1 0 0 0 0 0) :sample-rate 10000Hz)
)"#,
        steel = r#":material "steel-music-wire-ligo-p1400229" :query-temp 293.15K
    :physics (mechanics) :fidelity lumped"#,
        still = ":linear-velocity (0m/s 0m/s 0m/s) :angular-velocity (0rad/s 0rad/s 0rad/s)",
    )
}

/// The hoist's car hangs by its rope, whose receipt holds `K = E f d^2 / L` from the card's
/// numbers. Started at the stretch `m g / K`, it stays put. Dropped from a slack `delta`, it falls
/// free until the rope is taut, then stretches to `x = (m g + sqrt((m g)^2 + 2 K m g delta)) / K`,
/// where its weight's work is the rope's energy: to the step error, which falls as `dt^2`. Below
/// its peak pull, a breaking force refuses a step.
#[test]
fn a_car_hangs_on_a_rope_and_a_drop_stretches_it_to_the_energy_bound() {
    let packs = [STEEL_PACK, ROPE_PACK];
    let catalog = PackCatalog::from_raw_bytes(&packs).unwrap();
    let admitted = admit_assembly_source(hoist(0.0, 4890.0).as_bytes(), &catalog).unwrap();
    let lowered = cli_registry().lower(&admitted.draft, &admitted.card_store);
    let receipt = lowered.unwrap().receipt;
    let m = source(&receipt.joints[0].parameter_sources, "mass");
    let rope = &receipt.interfaces[0].parameter_sources;
    let k = source(rope, "rope_stiffness");
    // E = 8.1e6 psi on the metallic area 0.357 d^2.
    let want = 8.1e6 * 6_894.757_293_168_361 * 0.357 * 0.003 * 0.003 / 0.95;
    let tol = 4.0 * f64::EPSILON * want;
    assert!((k - want).abs() <= tol, "K {k} N/m, from the card {want}");
    let ceiling = source(rope, "maximum_penetration");
    assert_eq!(ceiling.to_bits(), (4890.0 / k).to_bits());
    // The far end is the beam's place, the face 0.95 m below it, the tie 25 mm above the car,
    // which slides along +z, the plane's second axis.
    let (gap, eps4) = (0.025 - (1.0 - 0.95), 4.0 * f64::EPSILON);
    let names = "far_end start_s start_gap slide_axis[1]";
    for (name, want) in names.split(' ').zip([1.0, 0.0, gap, 1.0]) {
        let got = source(rope, name);
        assert!((got - want).abs() <= eps4, "receipt {name}: {got}");
    }
    let (g, delta) = (9.806_65_f64, 1.0e-3_f64);
    let weight = m * g;
    let run = |z0: f64, dt: f64, steps: u32| {
        let mut rt = AssemblyRuntime::load(hoist(z0, 4890.0).as_bytes(), &packs, None).unwrap();
        let (mut buf, at) = (vec![0.0; rt.snapshot_len()], rt.probes().probes[0].offset);
        let mut z = Vec::new();
        for _ in 0..steps {
            rt.step(dt).unwrap();
            rt.read_probes(&mut buf).unwrap();
            z.push(buf[at]);
        }
        assert!(rt.ledger().energy_residual_j().abs() < 1.0e-9, "{z0}");
        z
    };
    let z0 = 0.025 - weight / k;
    for (step, z) in run(z0, 1.0e-4, 1000).into_iter().enumerate() {
        assert!((z - z0).abs() <= 1.0e-12, "hung, step {step}: {z} m");
    }
    // The stretch is `0.025 m - z`; its peak is the vertex of the parabola through the largest
    // sample and the two beside it.
    let taut = (2.0 * delta / g).sqrt();
    let peak = |dt: f64, steps: u32| {
        let z0 = 0.025 + delta;
        let z = run(z0, dt, steps);
        for (n, z) in (1..=steps).zip(&z) {
            let t = f64::from(n) * dt;
            let fall = z0 - g * t * t / 2.0;
            if t < taut {
                assert!((z - fall).abs() <= 1.0e-12, "slack at {t} s: {z} m");
            }
        }
        let x: Vec<f64> = z.iter().map(|z| 0.025 - z).collect();
        let i = (1..x.len() - 1)
            .max_by(|&a, &b| x[a].total_cmp(&x[b]))
            .unwrap();
        let (a, b, c) = (x[i - 1], x[i], x[i + 1]);
        b - (c - a) * (c - a) / (8.0 * (c - 2.0 * b + a))
    };
    let exact = (weight + (weight * weight + 2.0 * k * weight * delta).sqrt()) / k;
    let (coarse, fine) = (peak(1.0e-4, 400), peak(5.0e-5, 800));
    let why = format!("peak stretch {coarse} at dt, {fine} at dt/2, energy {exact} m");
    let step_error = (coarse - fine).abs() + 1.0e-12;
    assert!((fine - exact).abs() <= step_error, "{why}");
    // The same drop on a rope that breaks at 50 N, under its peak pull: a step is refused.
    assert!(k * exact > 50.0, "peak pull {} N", k * exact);
    let text = hoist(0.025 + delta, 50.0);
    let mut rt = AssemblyRuntime::load(text.as_bytes(), &packs, None).unwrap();
    let refused = (0..400).find_map(|_| rt.step(1.0e-4).err());
    let why = format!("{refused:?}");
    let names = ["maximum_force_n", "maximum_penetration_m"];
    assert!(names.iter().any(|c| why.contains(c)), "{why}");
}

/// The hoist's rope refuses to lower, by name: a 2 mm rope, under the card's 3-12 mm; a rope off
/// a world axis; the car on a slide across the rope (sprung, so that the slide itself lowers);
/// side `a` on the beam, which is on neither a pin nor a slide.
#[test]
fn a_rope_refuses_to_lower_by_name() {
    let catalog = PackCatalog::from_raw_bytes(&[STEEL_PACK, ROPE_PACK]).unwrap();
    let text = hoist(0.0, 4890.0);
    let across = ":axis (0 1 0) :stiffness 1N/m";
    let (ab, ba) = (r#":a "car" :b "beam""#, r#":a "beam" :b "car""#);
    for (from, to, needle) in [
        (":diameter 0.003m", ":diameter 0.002m", "NoClaimInDomain"),
        (":normal (0 0 1)", ":normal (0 1 1)", ":normal is not a"),
        (":axis (0 0 1)", across, "a's slide is not a root"),
        (ab, ba, "side a is on neither"),
    ] {
        assert_eq!(text.matches(from).count(), 1, "{from}");
        let off = admit_assembly_source(text.replace(from, to).as_bytes(), &catalog).unwrap();
        let refused = cli_registry().lower(&off.draft, &off.card_store).err();
        let why = format!("{refused:?}");
        assert!(why.contains(needle), "{from} -> {to}: {why}");
    }
}

/// A rope from a car to a block, each on its own vertical slide, both falling from rest with the
/// rope stretched `x0`: the pull on the two is equal and opposite, so their centre of mass falls
/// free, and the stretch is `x0 cos(n phi)`, `tan(phi / 2) = omega dt / 2`, `omega^2 = K / mu`
/// (`mu` the pair's reduced mass), until the rope goes slack. With the block on a slide across
/// the rope (sprung, so that the slide itself lowers), the rope refuses to lower, by name.
#[test]
fn a_rope_between_two_falling_slides_pulls_them_equally_and_oppositely() {
    let (x0, top, dt) = (1.0e-4, 0.975 + 1.0e-4, 1.0e-5);
    let text = format!(
        r#"(assembly "pair"
  (version 1) (units "SI") (seed 0x23)
  (versions (constellation "2026-07") (workspace "gallery-v1"))
  (budget (wall 60s) (mem 64MiB))
  (capability :cores 1cores :mem 64MiB :wall 60s :ops (assembly.*))
  (reference-state unloaded) (environment earth-lab-air)
  (time-plan :horizon 0.01s :dt 0.00001s :sample-rate 100000Hz)
  (part "car" :kind rigid-body :geometry (box 0.1m 0.05m 0.05m) {steel}
    :initial (:position (0m 0m 0m) :orientation (1 0 0 0) {still}))
  (part "block" :kind rigid-body :geometry (box 0.1m 0.1m 0.1m) {steel}
    :initial (:position ({top:?}m 0m 0m) :orientation (1 0 0 0) {still}))
  (joint "shaft" :kind prismatic :parent root :child "car" :axis (0 0 1))
  (joint "lift" :kind prismatic :parent root :child "block" :axis (0 0 1))
  (interface "rope" :kind rope :a "car" :b "block" :point (0m 0m 0.025m) :normal (0 0 1)
    :diameter 0.003m :length 0.95m :maximum-force 4890N :material "wire-rope-6x19m-fc")
  (probe "car_pos" :kind field-quantity :target "car"
    :quantity "position" :dims (1 0 0 0 0 0) :sample-rate 100000Hz)
  (probe "block_pos" :kind field-quantity :target "block"
    :quantity "position" :dims (1 0 0 0 0 0) :sample-rate 100000Hz)
)"#,
        steel = r#":material "steel-music-wire-ligo-p1400229" :query-temp 293.15K
    :physics (mechanics) :fidelity lumped"#,
        still = ":linear-velocity (0m/s 0m/s 0m/s) :angular-velocity (0rad/s 0rad/s 0rad/s)",
    );
    let packs = [STEEL_PACK, ROPE_PACK];
    let catalog = PackCatalog::from_raw_bytes(&packs).unwrap();
    let admitted = admit_assembly_source(text.as_bytes(), &catalog).unwrap();
    let lowered = cli_registry().lower(&admitted.draft, &admitted.card_store);
    let receipt = lowered.unwrap().receipt;
    let [m1, m2] = [0, 1].map(|j| source(&receipt.joints[j].parameter_sources, "mass"));
    let k = source(&receipt.interfaces[0].parameter_sources, "rope_stiffness");
    let omega = (k * (m1 + m2) / (m1 * m2)).sqrt();
    let phi = 2.0 * (omega * dt / 2.0).atan();
    let mut rt = AssemblyRuntime::load(text.as_bytes(), &packs, None).unwrap();
    let mut buf = vec![0.0; rt.snapshot_len()];
    let at: Vec<usize> = rt.probes().probes.iter().map(|p| p.offset).collect();
    let com0 = m2 * top / (m1 + m2);
    let mut n = 0_u32;
    while f64::from(n + 1) * phi < std::f64::consts::FRAC_PI_2 {
        n += 1;
        rt.step(dt).unwrap();
        rt.read_probes(&mut buf).unwrap();
        let (s, z) = (buf[at[0]], buf[at[1]]);
        let t = f64::from(n) * dt;
        let com = (m1 * s + m2 * z) / (m1 + m2);
        let fall = com0 - 9.806_65 * t * t / 2.0;
        let tol = 16.0 * f64::EPSILON * f64::from(n);
        assert!((com - fall).abs() <= tol, "centre of mass at {n}: {com}");
        let (x, want) = (z - s - 0.975, x0 * (f64::from(n) * phi).cos());
        let off = (x - want).abs() - tol;
        assert!(off <= 1.0e-9 * x0, "stretch at step {n}: {x} m, {want} m");
    }
    assert!(n > 100, "{n} steps taut");
    assert!(rt.ledger().energy_residual_j().abs() < 1.0e-9);
    let lift = r#""block" :axis (0 0 1)"#;
    assert_eq!(text.matches(lift).count(), 1);
    let across = text.replace(lift, r#""block" :axis (0 1 0) :stiffness 1N/m"#);
    let off = admit_assembly_source(across.as_bytes(), &catalog).unwrap();
    let refused = cli_registry().lower(&off.draft, &off.card_store).err();
    let why = format!("{refused:?}");
    assert!(why.contains("side b is neither ground"), "{why}");
}

/// The latch tests' assembly: a car on a vertical slide hangs by the hoist's rope from a fitting
/// on its own vertical slide `top` up, which a latch holds to a ground beam until the source
/// `cut` steps the latch's `closed` from 0 to 1 (`0%` to `100%`: a bare number is not a
/// quantity) at `cut_s` (no source with `None`).
fn latched(top: f64, cut_s: Option<f64>) -> String {
    let cut = cut_s.map_or(String::new(), |t| {
        format!(r#"(source "cut" :interface "latch" :port "closed" :history (step :t {t:?}s"#)
            + " :before 0% :after 100%))"
    });
    format!(
        r#"(assembly "latched"
  (version 1) (units "SI") (seed 0x23)
  (versions (constellation "2026-07") (workspace "gallery-v1"))
  (budget (wall 60s) (mem 64MiB))
  (capability :cores 1cores :mem 64MiB :wall 60s :ops (assembly.*))
  (reference-state unloaded) (environment earth-lab-air)
  (time-plan :horizon 0.01s :dt 0.00001s :sample-rate 100000Hz)
  (part "car" :kind rigid-body :geometry (box 0.1m 0.05m 0.05m) {steel}
    :initial (:position (0m 0m 0m) :orientation (1 0 0 0) {still}))
  (part "fitting" :kind rigid-body :geometry (box 0.05m 0.05m 0.05m) {steel}
    :initial (:position ({top:?}m 0m 0m) :orientation (1 0 0 0) {still}))
  (part "beam" :kind driven-body :geometry (box 0.1m 0.1m 0.1m) {steel}
    :initial (:position (0m 0m 2m) :orientation (1 0 0 0) {still}))
  (joint "shaft" :kind prismatic :parent root :child "car" :axis (0 0 1))
  (joint "lift" :kind prismatic :parent root :child "fitting" :axis (0 0 1))
  (interface "latch" :kind latch :a "fitting" :b "beam")
  (interface "rope" :kind rope :a "car" :b "fitting" :point (0m 0m 0.025m) :normal (0 0 1)
    :diameter 0.003m :length 0.95m :maximum-force 4890N :material "wire-rope-6x19m-fc")
  {cut}
  (probe "car_pos" :kind field-quantity :target "car"
    :quantity "position" :dims (1 0 0 0 0 0) :sample-rate 100000Hz)
  (probe "fitting_pos" :kind field-quantity :target "fitting"
    :quantity "position" :dims (1 0 0 0 0 0) :sample-rate 100000Hz)
)"#,
        steel = r#":material "steel-music-wire-ligo-p1400229" :query-temp 293.15K
    :physics (mechanics) :fidelity lumped"#,
        still = ":linear-velocity (0m/s 0m/s 0m/s) :angular-velocity (0rad/s 0rad/s 0rad/s)",
    )
}

/// A car hangs at rest by a rope from a fitting that a latch holds, until a source steps the
/// latch's `closed` to 1 at `held` steps: before it neither moves, past the solve's 1e-12 m.
/// After it the pair's centre of mass falls free from rest, and the stretch is `x_c cos(n phi)`,
/// the two slides' discrete oscillator, up to the step at which it would pass zero; a step later
/// the rope is slack and the pair closes.
#[test]
fn a_latch_holds_a_hung_car_until_a_source_cuts_it_and_the_pair_falls_free() {
    let (dt, held, free, g) = (1.0e-5, 200_u32, 400_u32, 9.806_65);
    let cut_s = Some(f64::from(held) * dt);
    let packs = [STEEL_PACK, ROPE_PACK];
    let catalog = PackCatalog::from_raw_bytes(&packs).unwrap();
    let probe = admit_assembly_source(latched(1.0, cut_s).as_bytes(), &catalog).unwrap();
    let lowered = cli_registry().lower(&probe.draft, &probe.card_store);
    let receipt = lowered.unwrap().receipt;
    let [m1, m2] = [0, 1].map(|j| source(&receipt.joints[j].parameter_sources, "mass"));
    let k = source(&receipt.interfaces[1].parameter_sources, "rope_stiffness");
    let lift = source(&receipt.interfaces[0].parameter_sources, "slide_axis[2]");
    assert_eq!(lift.to_bits(), 1.0_f64.to_bits(), "the latch holds `lift`");
    let top = 0.975 + m1 * g / k;
    let mut rt = AssemblyRuntime::load(latched(top, cut_s).as_bytes(), &packs, None).unwrap();
    let mut buf = vec![0.0; rt.snapshot_len()];
    let at: Vec<usize> = rt.probes().probes.iter().map(|p| p.offset).collect();
    let mut stretch = Vec::new();
    let (mut com_c, mut x_c) = (0.0, 0.0);
    for n in 1..=held + free {
        rt.step(dt).unwrap();
        rt.read_probes(&mut buf).unwrap();
        let (s, z) = (buf[at[0]], buf[at[1]]);
        let (x, com) = (z - s - 0.975, (m1 * s + m2 * z) / (m1 + m2));
        if n <= held {
            let moved = s.abs().max((z - top).abs());
            assert!(moved <= 1.0e-12, "held at {n}: {s} m, {z} m");
            (com_c, x_c) = (com, x);
            continue;
        }
        let (t, tol) = (f64::from(n - held) * dt, 16.0 * f64::EPSILON * f64::from(n));
        let off = com - (com_c - g * t * t / 2.0);
        assert!(off.abs() <= tol, "centre of mass at {n}: off by {off:e}");
        stretch.push((x, tol));
    }
    assert!(rt.ledger().energy_residual_j().abs() < 1.0e-9);
    let omega = (k * (m1 + m2) / (m1 * m2)).sqrt();
    let phi = 2.0 * (omega * dt / 2.0).atan();
    let quarter = std::f64::consts::FRAC_PI_2;
    let slack = (1..free).find(|&n| f64::from(n) * phi >= quarter).unwrap();
    assert!(slack > 100 && slack + 2 < free, "{slack} steps taut");
    for (n, &(x, tol)) in (1..slack).zip(&stretch) {
        let want = x_c * (f64::from(n) * phi).cos();
        let off = (x - want).abs() - tol;
        assert!(off <= 1.0e-9 * x_c, "stretch {n} after the cut: {x} m");
    }
    let i = slack as usize;
    let (a, b) = (stretch[i].0, stretch[i + 1].0);
    assert!(a < 0.0 && b < a, "slack at {slack}: {a} m, {b} m");
}

/// The latch refuses to lower, by name: side `a` on no slide, side `b` not ground, and with no
/// source on its `closed`, the port unconnected; the codec refuses a latch with a card.
#[test]
fn a_latch_refuses_by_name() {
    let catalog = PackCatalog::from_raw_bytes(&[STEEL_PACK, ROPE_PACK]).unwrap();
    let text = latched(1.0, Some(2.0e-3));
    let latch = r#":kind latch :a "fitting" :b "beam""#;
    let uncut = latched(1.0, None);
    let beam = r#":kind latch :a "beam" :b "fitting""#;
    let car = r#":kind latch :a "fitting" :b "car""#;
    for (text, to, needle) in [
        (&text, beam, "a is not on a root slide"),
        (&text, car, "side b is not ground"),
        (&uncut, latch, "closed"),
    ] {
        assert_eq!(text.matches(latch).count(), 1);
        let off = admit_assembly_source(text.replace(latch, to).as_bytes(), &catalog).unwrap();
        let refused = cli_registry().lower(&off.draft, &off.card_store).err();
        let why = format!("{refused:?}");
        assert!(why.contains(needle), "{to}: {why}");
    }
    let carded = text.replace(latch, &format!("{latch} :card \"x\""));
    let refused = admit_assembly_source(carded.as_bytes(), &catalog).err();
    let why = format!("{refused:?}");
    assert!(why.contains("a latch takes no card or state"), "{why}");
}

/// G3. Changing the block stride must never silently repeat or skip a pressure frame.
#[test]
fn microphone_clock_guards_both_sides_of_the_admitted_stride() {
    let model = include_bytes!("../../../examples/assemblies/diaphragm_pressure_step.fsim");
    let mut rt = AssemblyRuntime::load(model, &[MYLAR_PACK], None).unwrap();
    let (dt, ratio) = rt.microphone_clock(1).unwrap();
    assert_eq!((dt, ratio), (1.0 / 192_000.0, 4));
    assert_eq!(rt.microphone_clock(0), Some((dt, ratio)));
    assert_eq!(rt.microphone_clock(2), None);
    assert_eq!(bouncing_runtime(1.0, 0.0, 9.81).microphone_clock(0), None);
    let cold = rt.checkpoint().unwrap();
    for stride in [1, 8] {
        let mut out = [1.0_f32; 8];
        assert_eq!(rt.render_f32(1, dt, stride, &mut out), 0);
        assert_eq!(rt.steps(), 0);
        assert_eq!(out, [0.0; 8]);
        assert_eq!(
            rt.take_refusal().unwrap().code,
            "microphone-substeps-mismatch"
        );
        assert!(rt.take_refusal().is_none());
        rt.restore(&cold).unwrap();
    }
    let mut out = [0.0_f32; 320];
    assert_eq!(rt.render_f32(1, dt, ratio, &mut out), out.len());
    assert!(out.iter().any(|&p| p != 0.0));
    assert_eq!(rt.steps(), 1280);
}

/// G1. A baffled point source with linearly growing flow. Even a rear-facing
/// cardioid has a signal, from radial particle velocity's reactive term alone.
#[test]
fn microphone_direction_preserves_reactive_velocity_at_the_retarded_midpoint() {
    use fs_system::acoustic::{RadiatingPatch, decimate::Decimator};
    let model = include_str!("../../../examples/assemblies/diaphragm_pressure_step.fsim");
    let packs = PackCatalog::from_raw_bytes(&[MYLAR_PACK]).unwrap();
    for (pattern, direction, pressure, velocity) in [
        ("cardioid", "0 0 2", 0.5, -0.5),
        ("figure-eight", "0 0 -1", 0.0, 1.0),
        ("supercardioid", "0 0 -3", 0.37, 0.63),
        ("figure-eight", "1 0 0", 0.0, 0.0),
    ] {
        let source = model.replacen(
            ":kind microphone",
            &format!(":kind microphone :pattern {pattern} :direction ({direction})"),
            1,
        );
        let adm = admit_assembly_source(source.as_bytes(), &packs).unwrap();
        let input = adm.draft.input();
        let probe = input.probes.iter().find(|p| p.name == "near").unwrap();
        let lowered = cli_registry().lower(&adm.draft, &adm.card_store).unwrap();
        let mut surface = lowered.radiating_surfaces.into_values().next().unwrap();
        surface.samples = vec![RadiatingPatch {
            xy_m: [0.0; 2],
            area_m2: 0.01,
            shapes: vec![1.0],
        }];
        let (rate, r) = (48_000.0, 0.75);
        let dt = 1.0 / (4.0 * rate);
        let (mut mic, air, ratio) =
            AcousticMicrophone::from_probe(probe, &input.environment, &surface, dt).unwrap();
        let lag = Decimator::new(ratio, 1).unwrap().delay_output_frames();
        let gain = air.density * 0.01 / (std::f64::consts::TAU * r);
        for frame in 1..=512 {
            let end = f64::from(frame) / rate;
            let p = mic
                .step_velocities(&[end - 3. * dt, end - 2. * dt, end - dt, end])
                .unwrap();
            if frame >= 384 {
                let t = end - lag / rate - r / air.sound_speed - 0.5 * dt;
                let expected = gain * (pressure + velocity * (1. + air.sound_speed * t / r));
                assert!(
                    (p - expected).abs() < 1e-12,
                    "{pattern} {direction}: {p} vs {expected}"
                );
            }
        }
    }
}

/// G3. Reversing a cardioid cancels its velocity term in the sum and
/// cancels pressure in the difference, including during wave arrival.
#[test]
fn microphone_pair_recovers_pressure_and_particle_velocity() {
    let model = include_bytes!("../../../examples/assemblies/diaphragm_pickups.fsim");
    let mut rt = AssemblyRuntime::load(model, &[MYLAR_PACK], None).unwrap();
    let (dt, ratio) = rt.microphone_clock(0).unwrap();
    let offsets = ["front", "rear", "pressure", "figure_eight", "supercardioid"].map(|name| {
        let p = rt.probes().probes.iter().find(|p| p.name == name).unwrap();
        assert_eq!((p.kind.as_str(), p.unit.as_str()), ("microphone", "Pa"));
        p.offset
    });
    let mut buf = vec![0.0; rt.snapshot_len()];
    let mut peak = [0.0_f64; 2];
    for _ in 0..640 {
        for _ in 0..ratio {
            rt.step(dt).unwrap();
        }
        rt.read_probes(&mut buf).unwrap();
        let [front, rear, p, dipole, supercardioid] = offsets.map(|i| buf[i]);
        assert!((front + rear - p).abs() < 1e-12);
        assert!((front - rear - dipole).abs() < 1e-12);
        assert!((0.37 * p + 0.63 * dipole - supercardioid).abs() < 1e-12);
        peak[0] = peak[0].max(front.abs());
        peak[1] = peak[1].max(rear.abs());
    }
    assert!(peak[0] > peak[1] && peak[1] > 1e-6, "{peak:?}");
}

/// G1. A pressure step on a taut circular diaphragm, with no impact or cavity.
/// For the first axisymmetric shape J0(j r/R), the squared area integral
/// divided by the modal mass and the disk area is 4/(j² ρ h). A uniform
/// resultant F therefore gives volume acceleration 4F/(j² ρ h) at rest.
#[test]
fn diaphragm_pressure_step_predicts_frequency_and_axial_pressure() {
    const MODEL: &[u8] =
        include_bytes!("../../../examples/assemblies/diaphragm_pressure_step.fsim");
    const J: f64 = 2.404_825_557_695_773;
    const R: f64 = 0.1;
    const MASS_PER_AREA: f64 = 1390.0 * 0.0001;
    const RATE: f64 = 48_000.0;
    let f0 = J * (800.0 / MASS_PER_AREA).sqrt() / (std::f64::consts::TAU * R);
    let force = std::f64::consts::PI * R * R; // 1 Pa
    let volume_accel = 4.0 * force / (J * J * MASS_PER_AREA);

    let mut rt = AssemblyRuntime::load(MODEL, &[MYLAR_PACK], None).unwrap();
    let offsets = ["near", "far"].map(|name| {
        let p = rt.probes().probes.iter().find(|p| p.name == name).unwrap();
        assert_eq!((p.kind.as_str(), p.unit.as_str()), ("microphone", "Pa"));
        p.offset
    });
    let mut buf = vec![0.0; rt.snapshot_len()];
    let mut pressures = [[0.0; 1536]; 2];
    for i in 0..1536 {
        for _ in 0..4 {
            rt.step(1.0 / (4.0 * RATE)).unwrap();
        }
        rt.read_probes(&mut buf).unwrap();
        for (row, offset) in pressures.iter_mut().zip(offsets) {
            row[i] = buf[offset];
        }
    }
    // Dry air at 293.15 K and one atmosphere. The thin membrane and
    // far-field limits omit bending, polygonal boundary and aperture errors.
    for (p, distance) in pressures.iter().zip([0.75, 1.5]) {
        let arrival = p.iter().position(|&x| x != 0.0).unwrap();
        assert!((arrival as f64 - distance * RATE / 343.2).abs() < 1.0);
        // The positive step drives the face toward the microphones. Allow
        // 44 frames of filter delay and sample inside the first quarter cycle.
        assert!(p[arrival + 44 + 12] > 0.0);
        // Exclude flight time and the anti-alias filter's startup transient.
        let tail = &p[480..];
        let crossings: Vec<_> = tail
            .windows(2)
            .enumerate()
            .filter_map(|(i, w)| (w[0] <= 0.0 && w[1] > 0.0).then_some(i))
            .collect();
        assert!(crossings.len() >= 4);
        let span = crossings.last().unwrap() - crossings[0];
        let hz = RATE * (crossings.len() - 1) as f64 / span as f64;
        let peak = tail.iter().map(|v| v.abs()).fold(0.0, f64::max);
        let expected_pa = 1.204 * volume_accel / (std::f64::consts::TAU * distance);
        assert!((hz / f0 - 1.0).abs() < 0.03, "{distance} m, {hz} Hz");
        assert!(
            (peak / expected_pa - 1.0).abs() < 0.05,
            "{distance} m, {peak} Pa"
        );
    }
}

#[test]
fn drum_strike_matches_cli_registry_and_audio_block_parity() {
    let packs: &[&[u8]] = &[MYLAR_PACK, HICKORY_PACK, N2_PACK];
    let dt = 1.0 / 48_000.0;
    let mut rt = AssemblyRuntime::load(DRUM_FSIM, packs, None).unwrap();
    let ins: Vec<&str> = rt.inputs().iter().map(|i| i.name.as_str()).collect();
    assert_eq!(ins, ["amb1", "amb2"]);
    assert!(rt.inputs().iter().all(|i| i.unit == "N"));
    let p_mb = rt.probes().probes.iter().find(|p| p.name == "mb").unwrap();
    let p_mr = rt.probes().probes.iter().find(|p| p.name == "mr").unwrap();
    for p in [p_mb, p_mr] {
        assert_eq!((p.kind.as_str(), p.unit.as_str()), ("microphone", "Pa"));
    }
    let (mb_idx, mb_off, mr_off) = (p_mb.index, p_mb.offset, p_mr.offset);

    let adm =
        admit_assembly_source(DRUM_FSIM, &PackCatalog::from_raw_bytes(packs).unwrap()).unwrap();
    let mut dir = cli_registry().lower(&adm.draft, &adm.card_store).unwrap();
    assert_eq!(rt.block_modes(), dir.system.block_modes());
    let mk = |i| {
        let p = &adm.draft.input().probes[i];
        AcousticMicrophone::from_draft_and_lowered(p, &adm.draft, &dir, dt).unwrap()
    };
    let (mut d_mb, mut d_mr) = (mk(0), mk(1));
    let c = dir.receipt.acoustic_members[0]
        .parameter_sources
        .iter()
        .find(|p| p.parameter == "exterior_air_sound_speed")
        .unwrap()
        .value;

    let (pool, gate) = (
        ArenaPool::new(ArenaConfig::default()),
        CancelGate::new_clock_free(),
    );
    let key = StreamKey {
        seed: adm.seed,
        kernel_id: 119,
        tile: 0,
        iteration: 0,
    };
    let (mut buf, mut mb_s, mut mr_s) = (
        vec![0.0; rt.snapshot_len()],
        Vec::with_capacity(240),
        Vec::with_capacity(240),
    );
    for k in 0..240 {
        rt.step(dt).unwrap();
        pool.scope(|a| {
            let cx = Cx::new(&gate, a, key, Budget::INFINITE, ExecMode::Deterministic);
            dir.system.step(dt, &cx).unwrap();
        });
        let (eb, er) = (
            d_mb.advance(&dir.system).unwrap().unwrap(),
            d_mr.advance(&dir.system).unwrap().unwrap(),
        );
        rt.read_probes(&mut buf).unwrap();
        assert_eq!(buf[mb_off].to_bits(), eb.to_bits(), "mb step {k}");
        assert_eq!(buf[mr_off].to_bits(), er.to_bits(), "mr step {k}");
        mb_s.push(buf[mb_off]);
        mr_s.push(buf[mr_off]);
    }
    let res = rt.ledger().energy_residual_j();
    assert_eq!(
        res.to_bits(),
        dir.system.ledger().energy_residual_j().to_bits()
    );
    assert!(res.abs() < 1.0e-10);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let sil = ((0.35 / c) * 48_000.0).floor() as usize;
    assert!(mb_s[..sil].iter().all(|v| v.to_bits() == 0));
    assert!(mr_s[..sil].iter().all(|v| v.to_bits() == 0));
    let first = |xs: &[f64]| {
        let pk = xs.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        *xs.iter().find(|v| v.abs() > 1.0e-3 * pk).unwrap()
    };
    assert!(first(&mb_s) < 0.0 && first(&mr_s) > 0.0);

    let mut rt2 = AssemblyRuntime::load(DRUM_FSIM, packs, None).unwrap();
    for _ in 0..100 {
        rt2.step(dt).unwrap();
    }
    let mut blk = [0.0_f32; 16];
    assert_eq!(rt2.render_f32(mb_idx, dt, 1, &mut blk), 16);
    for (i, s) in blk.iter().enumerate() {
        assert_eq!(s.to_bits(), (mb_s[100 + i] as f32).to_bits());
    }
    assert!((mb_s[238] - (-18.529_363_842_422_068)).abs() <= 1.0e-10);
    assert!((mr_s[238] - (-12.804_742_462_304_35)).abs() <= 1.0e-10);
    assert_eq!(blk[15].to_bits(), 0x41de_6933);
}

#[test]
fn forced_oscillator_native_bits_match_wasm_pins() {
    let mut rt = AssemblyRuntime::load(FORCED_FSIM, &[STEEL_PACK], None).unwrap();
    let desc = rt.probes();
    let pos = desc.probes.iter().find(|p| p.name == "mass_pos").unwrap();
    let vel = desc.probes.iter().find(|p| p.name == "mass_vel").unwrap();
    let (pos_off, pos_idx, vel_off) = (pos.offset, pos.index, vel.offset);

    for _ in 0..50 {
        rt.step(1.0e-3).unwrap();
    }
    let mut snap50 = vec![0.0; rt.snapshot_len()];
    rt.read_probes(&mut snap50).unwrap();

    rt.set_input_by_name("load", -5.0).unwrap();
    for _ in 0..25 {
        rt.step(1.0e-3).unwrap();
    }
    let mut snap75 = vec![0.0; rt.snapshot_len()];
    rt.read_probes(&mut snap75).unwrap();

    let mut block = [0.0_f32; 8];
    assert_eq!(rt.render_f32(pos_idx, 1.0e-3, 1, &mut block), 8);
    assert!(rt.ledger().energy_residual_j().abs() < 1.0e-12);

    assert_eq!(snap50[pos_off].to_bits(), 0x3f78_d8c3_5603_6c4c, "pos50");
    assert_eq!(snap50[vel_off].to_bits(), 0x3fcd_e0a2_9744_0182, "vel50");
    assert_eq!(snap75[pos_off].to_bits(), 0x3f85_f471_fa9d_6702, "pos75");
    assert_eq!(snap75[vel_off].to_bits(), 0x3fc1_a15b_df0f_7a34, "vel75");
    assert_eq!(block[7].to_bits(), 0x3c3f_9dbb, "f32_7");
}
