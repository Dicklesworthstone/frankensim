//! Zero-allocation proof for `set_input`, `step`, `read_probes`, and `render_f32`,
//! plus `from_system` binding validation and `render_f32` non-finite overflow silencing.

use std::alloc::{GlobalAlloc, Layout, System as SystemAllocator};
use std::cell::Cell;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_fsim::{PackCatalog, admit_assembly_source};
use fs_ports::PortKind;
use fs_runtime::{AssemblyRuntime, InputBinding, InputDescriptor, ProbeBinding, ProbeDescriptor};
use fs_scenario::assembly::draft::StepPolicy;
use fs_system::elements::{ControlledSource, Mass, Motion, SourceAccount};
use fs_system::{LoweringRegistry, NodeId, System, SystemBuilder};

struct Counting;
// `const`-initialized thread-local cells compile to native TLS without lazy
// heap initialization, keeping allocation counting thread-isolated under
// parallel `cargo test` runs.
thread_local! {
    static TRACK: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
}
fn note() {
    if TRACK.get() {
        ALLOCS.set(ALLOCS.get() + 1);
    }
}
fn start_counting() {
    ALLOCS.set(0);
    TRACK.set(true);
}
fn stop_counting() -> usize {
    TRACK.set(false);
    ALLOCS.get()
}
#[allow(unsafe_code)]
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        note();
        unsafe { SystemAllocator.alloc(l) }
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        note();
        unsafe { SystemAllocator.alloc_zeroed(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { SystemAllocator.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        note();
        unsafe { SystemAllocator.realloc(p, l, n) }
    }
}
#[global_allocator]
static ALLOCATOR: Counting = Counting;

fn osc_sys(cell: Arc<AtomicU64>) -> (System, NodeId) {
    let mut b = SystemBuilder::new();
    let m0 = Motion {
        position_m: 0.0,
        velocity_m_s: 0.0,
    };
    let m = b
        .add_with_tangent("m", Mass::new(1.0).unwrap(), m0)
        .unwrap();
    let src = ControlledSource::effort(PortKind::MechanicalForceVelocity);
    let f = b
        .add_with_tangent("f", src, SourceAccount::default())
        .unwrap();
    let (mp, fp, fc) = (
        b.port(m, "p").unwrap(),
        b.port(f, "p").unwrap(),
        b.port(f, "command").unwrap(),
    );
    b.common_flow(mp, &[fp]).unwrap();
    b.scheduled_boundary(
        fc,
        Box::new(move |_, _, o| o[0] = f64::from_bits(cell.load(Ordering::Relaxed))),
        vec![0.0015, 0.01],
    )
    .unwrap();
    (b.seal().unwrap(), m)
}

#[test]
fn hot_path_zero_alloc_and_binding_and_overflow_guards() {
    let cell = Arc::new(AtomicU64::new(999.0_f64.to_bits()));
    let (sys, m) = osc_sys(Arc::clone(&cell));
    let in0 = InputDescriptor {
        index: 0,
        name: "force".into(),
        target: "m".into(),
        port: "p".into(),
        unit: "N".into(),
        dims: [1, 1, -2, 0, 0, 0],
        width: 1,
        default_value: 0.0,
    };
    let pr0 = ProbeDescriptor {
        index: 0,
        name: "pos".into(),
        kind: "field-quantity".into(),
        target: "m".into(),
        quantity: "position".into(),
        unit: "m".into(),
        dims: [1, 0, 0, 0, 0, 0],
        offset: 0,
        len: 1,
        shape: Vec::new(),
    };
    let ins = vec![InputBinding {
        descriptor: in0.clone(),
        cell: Arc::clone(&cell),
    }];
    let prs = vec![ProbeBinding {
        descriptor: pr0.clone(),
        reader: Box::new(move |s, d| d[0] = s.state::<Motion>(m).unwrap().position_m),
    }];
    let mut rt = AssemblyRuntime::from_system("no_alloc_osc", sys, ins, prs, 7).unwrap();
    assert_eq!(cell.load(Ordering::Relaxed), 0.0_f64.to_bits());
    rt.step(1.0e-3).unwrap();
    let (mut probe_buf, mut audio_buf) = ([0.0_f64; 1], [0.0_f32; 128]);
    start_counting();
    rt.set_input(0, 5.0).unwrap();
    for _ in 0..32 {
        rt.step(1.0e-3).unwrap();
        rt.read_probes(&mut probe_buf).unwrap();
    }
    assert_eq!(rt.render_f32(0, 1.0 / 48_000.0, 2, &mut audio_buf), 128);
    assert_eq!(stop_counting(), 0);
    assert!(audio_buf[127].abs() > 0.0);

    let p3 = ProbeBinding {
        descriptor: pr0,
        reader: Box::new(|_, d| d[0] = 1.0e40),
    };
    let mut ovf = AssemblyRuntime::from_system("a", osc_sys(cell).0, vec![], vec![p3], 1).unwrap();
    let mut out = [1.0_f32; 4];
    assert_eq!(ovf.render_f32(0, 1.0e-3, 1, &mut out), 0);
    assert!(out.iter().all(|s| s.to_bits() == 0) && ovf.is_halted());
    assert_eq!(ovf.take_refusal().unwrap().code, "non-finite-probe");
}

#[test]
fn modal_head_microphone_hot_path_zero_alloc() {
    let mylar: &[u8] =
        include_bytes!("../../fs-vkplate/packs/head-film-pet-mylar-dupont-matsuzawa1959.fsmatpk");
    let hickory: &[u8] =
        include_bytes!("../../fs-vkplate/packs/stick-hickory-shagbark-fpl-gtr282.fsmatpk");
    let src = "(assembly \"mic_no_alloc\" (version 1) (units \"SI\") (seed 0x7) \
        (versions (constellation \"2026-07\") (workspace \"t\")) \
        (budget (wall 60s) (mem 64MiB)) \
        (capability :cores 1cores :mem 64MiB :wall 60s :ops (assembly.*)) \
        (reference-state assembled) \
        (environment :ambient-temp 293.15K :ambient-pressure 101325Pa :relative-humidity 0) \
        (time-plan :horizon 0.01s :dt 0.000010416666666666666s :sample-rate 96000Hz) \
        (part \"stick\" :kind rigid-body :geometry (sphere 0.015m) :material \"carya-ovata\" \
          :query-at (T 293.15K moisture_content 0.12) :physics (mechanics) :fidelity lumped \
          :initial (:position (0m 0m 0m) :orientation (1 0 0 0) \
            :linear-velocity (-2m/s 0m/s 0m/s) :angular-velocity (0rad/s 0rad/s 0rad/s))) \
        (part \"batter\" :kind shell :geometry (tensioned-disk :radius 0.1778m :thickness 0.00025m \
          :tension 2500N/m :radial-intervals 6 :azimuths 24) \
          :material \"polyethylene-terephthalate\" :query-temp 293.15K :physics (mechanics) :fidelity (modal 3)) \
        (interface \"hit\" :kind hertz-contact :a \"stick\" :b \"batter\" \
          :maximum-force 100000N :maximum-penetration 0.01m :gap 0.0002m) \
        (probe \"mic\" :kind microphone :target \"batter\" :position (0.08m 0.05m 0.35m) :sample-rate 48000Hz))";
    let dt = 1.0 / 96_000.0;
    let mut rt = AssemblyRuntime::load(src.as_bytes(), &[mylar, hickory], None).unwrap();
    assert_eq!(rt.probes().probes[0].unit, "Pa");
    rt.step(dt).unwrap();
    rt.step(dt).unwrap();
    let (mut probe_buf, mut audio) = ([0.0_f64; 1], [0.0_f32; 220]);
    start_counting();
    for _ in 0..8 {
        rt.step(dt).unwrap();
        rt.read_probes(&mut probe_buf).unwrap();
    }
    assert_eq!(rt.render_f32(0, dt, 2, &mut audio), 220);
    assert_eq!(stop_counting(), 0);
    assert!(audio.iter().map(|v| v.abs()).fold(0.0_f32, f32::max) > 0.1);
}

#[test]
fn thermocouple_lag_hot_path_zero_alloc() {
    let pack =
        include_bytes!("../../../examples/assemblies/packs/aluminum-pure-thermal-nbs-c447.fsmcdpk");
    let source = r#"(assembly "lag_no_alloc"
      (version 1) (units "SI") (seed 0x11)
      (versions (constellation "2026-07") (workspace "gallery-v1"))
      (budget (wall 60s) (mem 64MiB))
      (capability :cores 1cores :mem 64MiB :wall 60s :ops (assembly.*))
      (reference-state assembled)
      (environment :ambient-temp 293.15K :ambient-pressure 101325Pa)
      (time-plan :horizon 1s :dt 0.05s :sample-rate 20Hz)
      (part "hot" :kind solid :geometry (box 0.06m 0.05m 0.05m)
        :material "aluminum-pure-nbs-c447" :query-temp 293.15K
        :physics (thermal) :fidelity lumped)
      (source "heater" :part "hot" :port "thermal" :history (constant 500W))
      (probe "sensor" :kind thermocouple :target "hot" :sample-rate 20Hz
        :time-constant 0.2s))"#;
    let mut rt = AssemblyRuntime::load(source.as_bytes(), &[pack], None).unwrap();
    rt.step(0.05).unwrap();
    let (mut values, mut rendered) = ([0.0], [0.0; 8]);
    start_counting();
    for _ in 0..8 {
        rt.step(0.05).unwrap();
        rt.read_probes(&mut values).unwrap();
    }
    let frames = rt.render_f32(0, 0.05, 1, &mut rendered);
    assert_eq!(stop_counting(), 0);
    assert_eq!(frames, rendered.len());
    assert!(rendered[7] > rendered[0]);
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

struct GalleryCase {
    name: &'static str,
    fsim_rel: &'static str,
    packs_rel: &'static [&'static str],
    warmup_steps: usize,
    measured_steps: usize,
}

fn measure_gallery_case(root: &Path, case: &GalleryCase) -> (usize, usize) {
    let fsim_bytes = std::fs::read(root.join(case.fsim_rel))
        .unwrap_or_else(|e| panic!("read {}: {e}", case.fsim_rel));
    let pack_bufs: Vec<Vec<u8>> = case
        .packs_rel
        .iter()
        .map(|rel| std::fs::read(root.join(rel)).unwrap_or_else(|e| panic!("read {rel}: {e}")))
        .collect();
    let pack_slices: Vec<&[u8]> = pack_bufs.iter().map(Vec::as_slice).collect();
    let catalog = PackCatalog::from_raw_bytes(&pack_slices)
        .unwrap_or_else(|e| panic!("{}: pack catalog: {}", case.name, e.what));
    let admitted = admit_assembly_source(&fsim_bytes, &catalog)
        .unwrap_or_else(|e| panic!("{}: admit: {}: {}", case.name, e.code, e.what));
    let mut reg = LoweringRegistry::with_kernel_defaults().with_precision(admitted.precision);
    fs_system::lowering::owners::register_owner_defaults(&mut reg);
    let mut lowered = reg
        .lower(&admitted.draft, &admitted.card_store)
        .unwrap_or_else(|e| panic!("{}: lower: {e}", case.name));
    let StepPolicy::Fixed { dt } = admitted.draft.input().time_plan.step_policy else {
        panic!("{}: expected fixed step policy", case.name);
    };
    let dt_s = dt.value;
    let pool = ArenaPool::new(ArenaConfig::default());
    let gate = CancelGate::new_clock_free();
    let mut warm_allocs = 0usize;
    pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: admitted.seed,
                kernel_id: 151,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        for s in 0..case.warmup_steps {
            lowered
                .system
                .step(dt_s, &cx)
                .unwrap_or_else(|e| panic!("{}: warmup step {s}: {e}", case.name));
        }
        start_counting();
        for s in 0..case.measured_steps {
            lowered
                .system
                .step(dt_s, &cx)
                .unwrap_or_else(|e| panic!("{}: measured step {s}: {e}", case.name));
        }
        warm_allocs = stop_counting();
    });
    (warm_allocs, case.measured_steps)
}

#[test]
fn tracked_gallery_assemblies_allocate_zero_bytes_per_warm_step() {
    const STEEL: &str = "examples/assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk";
    const ALUM: &str = "examples/assemblies/packs/aluminum-pure-thermal-nbs-c447.fsmcdpk";
    const SENS: &str = "examples/assemblies/packs/aluminum-pure-nbs-c447-sensible-heat.fsmcdpk";
    const PG50: &str = "examples/assemblies/packs/dowfrost-pg50-40-60c.fsmcdpk";
    const ATKINS: &str = "examples/system/atkins1964/al6061t6-lathe-0p30um-vacuum.fsintpk";
    const N2: &str = "examples/assemblies/packs/nitrogen-n2-mcbride2002-lemmon2004.fsmcdpk";
    const KATS: &str = "examples/assemblies/packs/katsivardi-2025-pla-metal-dry-air-interface.fsintpk";
    const RUBBER: &str = "examples/assemblies/packs/rouleau-2015-self-adhesive-rubber-shear.fsintpk";
    const MYLAR: &str = "crates/fs-vkplate/packs/head-film-pet-mylar-dupont-matsuzawa1959.fsmatpk";
    const HICKORY: &str = "crates/fs-vkplate/packs/stick-hickory-shagbark-fpl-gtr282.fsmatpk";
    const A36: &str = "examples/assemblies/packs/steel-a36-onlinemetals-reference.fsmcdpk";
    const ROPE: &str = "examples/assemblies/packs/wire-rope-6x19m-fc-aisi-us4887422-pfeifer.fsmcdpk";
    const OIL: &str = "examples/assemblies/packs/shell-heat-transfer-oil-s2-2011.fsmcdpk";
    const BOUGOFFA: &str = "examples/assemblies/packs/bougoffa-2024-100cr6-cuzn37pb2-neutral100-oil.fsintpk";
    const NICKEL: &str = "examples/system/nickel200/nickel-200-annealed.fsmcdpk";
    const STEEL316: &str = "examples/system/steel316/stainless-316-nasa.fsmcdpk";
    const WATER: &str = "examples/assemblies/packs/water-liquid-iapws-sr6-08.fsmcdpk";
    const AL2024: &str = "examples/assemblies/packs/aluminum-2024-t3-nasa-tn-d6448.fsmcdpk";
    const GEAR_ISO: &str = "examples/assemblies/packs/iso1996-method-c-spur-20t-40t.fsintpk";

    let mut cases = vec![
        GalleryCase {
            name: "forced_oscillator",
            fsim_rel: "examples/assemblies/forced_oscillator.fsim",
            packs_rel: &[STEEL],
            warmup_steps: 2,
            measured_steps: 20,
        },
        GalleryCase {
            name: "two_body_conduction",
            fsim_rel: "examples/assemblies/two_body_conduction.fsim",
            packs_rel: &[ALUM, ATKINS],
            warmup_steps: 2,
            measured_steps: 20,
        },
        GalleryCase {
            name: "thermo_mech_slider",
            fsim_rel: "examples/assemblies/thermo_mech_slider.fsim",
            packs_rel: &[STEEL],
            warmup_steps: 2,
            measured_steps: 20,
        },
        GalleryCase {
            name: "shear_film_pair",
            fsim_rel: "examples/assemblies/shear_film_pair.fsim",
            packs_rel: &[SENS, PG50],
            warmup_steps: 2,
            measured_steps: 20,
        },
        GalleryCase {
            name: "two_mass_chain",
            fsim_rel: "examples/assemblies/two_mass_chain.fsim",
            packs_rel: &[STEEL],
            warmup_steps: 2,
            measured_steps: 20,
        },
        GalleryCase {
            name: "gas_piston",
            fsim_rel: "examples/assemblies/gas_piston.fsim",
            packs_rel: &[STEEL, N2],
            warmup_steps: 2,
            measured_steps: 20,
        },
        GalleryCase {
            name: "gas_piston_double_acting",
            fsim_rel: "examples/assemblies/gas_piston_double_acting.fsim",
            packs_rel: &[STEEL, N2],
            warmup_steps: 2,
            measured_steps: 20,
        },
        GalleryCase {
            name: "gas_pressure_regulator",
            fsim_rel: "examples/assemblies/gas_pressure_regulator.fsim",
            packs_rel: &[N2],
            warmup_steps: 2,
            measured_steps: 20,
        },
        GalleryCase {
            name: "block_on_belt",
            fsim_rel: "examples/assemblies/block_on_belt.fsim",
            packs_rel: &[STEEL, KATS],
            warmup_steps: 2,
            measured_steps: 20,
        },
        GalleryCase {
            name: "rubber_mount_creep_288k",
            fsim_rel: "examples/assemblies/rubber_mount_creep_288k.fsim",
            packs_rel: &[STEEL, SENS, RUBBER],
            warmup_steps: 1,
            measured_steps: 1,
        },
        GalleryCase {
            name: "rubber_mount_creep_298k",
            fsim_rel: "examples/assemblies/rubber_mount_creep_298k.fsim",
            packs_rel: &[STEEL, SENS, RUBBER],
            warmup_steps: 1,
            measured_steps: 1,
        },
        GalleryCase {
            name: "servo_mass",
            fsim_rel: "examples/assemblies/servo_mass.fsim",
            packs_rel: &[STEEL],
            warmup_steps: 2,
            measured_steps: 20,
        },
        GalleryCase {
            name: "thermostat_pair",
            fsim_rel: "examples/assemblies/thermostat_pair.fsim",
            packs_rel: &[ALUM, ATKINS],
            warmup_steps: 2,
            measured_steps: 20,
        },
        GalleryCase {
            name: "drum_strike",
            fsim_rel: "examples/assemblies/drum_strike.fsim",
            packs_rel: &[MYLAR, HICKORY, N2],
            warmup_steps: 10,
            measured_steps: 30,
        },
        GalleryCase {
            name: "balance_hairspring",
            fsim_rel: "examples/assemblies/balance_hairspring.fsim",
            packs_rel: &[STEEL],
            warmup_steps: 2,
            measured_steps: 20,
        },
        GalleryCase {
            name: "elevator",
            fsim_rel: "examples/assemblies/elevator.fsim",
            packs_rel: &[A36, ROPE, KATS],
            warmup_steps: 2,
            measured_steps: 20,
        },
        GalleryCase {
            name: "pocket_watch_escapement",
            fsim_rel: "examples/assemblies/pocket_watch_escapement.fsim",
            packs_rel: &[STEEL, OIL, BOUGOFFA],
            warmup_steps: 2,
            measured_steps: 20,
        },
        GalleryCase {
            name: "joule_heated_wire",
            fsim_rel: "examples/assemblies/joule_heated_wire.fsim",
            packs_rel: &[NICKEL],
            warmup_steps: 2,
            measured_steps: 10,
        },
        GalleryCase {
            name: "sommerfeld_journal_bearing",
            fsim_rel: "examples/assemblies/sommerfeld_journal_bearing.fsim",
            packs_rel: &[ALUM, OIL],
            warmup_steps: 2,
            measured_steps: 10,
        },
        GalleryCase {
            name: "eddy_current_brake",
            fsim_rel: "examples/assemblies/eddy_current_brake.fsim",
            packs_rel: &[NICKEL],
            warmup_steps: 2,
            measured_steps: 10,
        },
        GalleryCase {
            name: "luikov_conjugate_plate",
            fsim_rel: "examples/assemblies/luikov_conjugate_plate.fsim",
            packs_rel: &[STEEL316],
            warmup_steps: 2,
            measured_steps: 10,
        },
        GalleryCase {
            name: "neumann_stefan_melting_front",
            fsim_rel: "examples/assemblies/neumann_stefan_melting_front.fsim",
            packs_rel: &[WATER],
            warmup_steps: 2,
            measured_steps: 10,
        },
        GalleryCase {
            name: "zener_thermoelastic_beam",
            fsim_rel: "examples/assemblies/zener_thermoelastic_beam.fsim",
            packs_rel: &[AL2024],
            warmup_steps: 2,
            measured_steps: 10,
        },
        GalleryCase {
            name: "involute_gear_pair",
            fsim_rel: "examples/assemblies/involute_gear_pair.fsim",
            packs_rel: &[A36, GEAR_ISO],
            warmup_steps: 2,
            measured_steps: 20,
        },
        GalleryCase {
            name: "double_pendulum",
            fsim_rel: "examples/assemblies/double_pendulum.fsim",
            packs_rel: &[STEEL],
            warmup_steps: 2,
            measured_steps: 20,
        },
        GalleryCase {
            name: "articulated_arm_7dof",
            fsim_rel: "examples/assemblies/articulated_arm_7dof.fsim",
            packs_rel: &[STEEL],
            warmup_steps: 2,
            measured_steps: 10,
        },
    ];
    #[cfg(feature = "conduction-slices")]
    {
        cases.push(GalleryCase {
            name: "nonmatching_thermal_pair",
            fsim_rel: "examples/assemblies/nonmatching_thermal_pair.fsim",
            packs_rel: &[ALUM, ATKINS],
            warmup_steps: 2,
            measured_steps: 10,
        });
        cases.push(GalleryCase {
            name: "steel316_heated_bar",
            fsim_rel: "examples/assemblies/steel316_heated_bar.fsim",
            packs_rel: &[STEEL316],
            warmup_steps: 1,
            measured_steps: 4,
        });
    }
    #[cfg(feature = "cht-slices")]
    {
        cases.push(GalleryCase {
            name: "pires_fonseca_laminar_fin_cht",
            fsim_rel: "examples/assemblies/pires_fonseca_laminar_fin_cht.fsim",
            packs_rel: &[ALUM],
            warmup_steps: 2,
            measured_steps: 4,
        });
        cases.push(GalleryCase {
            name: "turek_hron_fsi",
            fsim_rel: "examples/assemblies/turek_hron_fsi.fsim",
            packs_rel: &[WATER],
            warmup_steps: 2,
            measured_steps: 4,
        });
    }
    #[cfg(feature = "nuclear-slices")]
    {
        const UO2: &str = "examples/assemblies/packs/uo2-solid-fink2000-iaea1496.fsmcdpk";
        const SPERT3: &str =
            "examples/assemblies/packs/point-reactor-spert3-ecore-u235-thermal.fsmcdpk";
        const PWR_COOL: &str =
            "examples/assemblies/packs/pwr-uo2-pin-to-coolant-vera-dittus-boelter.fsintpk";
        cases.push(GalleryCase {
            name: "fuel_pin_reactivity_step",
            fsim_rel: "examples/assemblies/fuel_pin_reactivity_step.fsim",
            packs_rel: &[UO2, SPERT3, PWR_COOL],
            warmup_steps: 2,
            measured_steps: 20,
        });
    }
    #[cfg(feature = "aero-slices")]
    {
        const BASSWOOD: &str =
            "examples/assemblies/packs/basswood-american-fpl-gtr282.fsmcdpk";
        const NACA0012: &str =
            "examples/assemblies/packs/airfoil-naca0012-sheldahl-klimas-1981.fsmcdpk";
        cases.push(GalleryCase {
            name: "rotor_spinup_bearing",
            fsim_rel: "examples/assemblies/rotor_spinup_bearing.fsim",
            packs_rel: &[BASSWOOD, NACA0012, ALUM, OIL],
            warmup_steps: 2,
            measured_steps: 20,
        });
    }
    #[cfg(feature = "aero-slices")]
    {
        const BALSA: &str = "examples/assemblies/packs/balsa-fpl-gtr282.fsmcdpk";
        const NACA0012: &str =
            "examples/assemblies/packs/airfoil-naca0012-sheldahl-klimas-1981.fsmcdpk";
        cases.push(GalleryCase {
            name: "glider_phugoid",
            fsim_rel: "examples/assemblies/glider_phugoid.fsim",
            packs_rel: &[BALSA, ALUM, NACA0012],
            warmup_steps: 2,
            measured_steps: 10,
        });
    }

    let root = repo_root();
    let mut failures = Vec::new();
    for case in &cases {
        let (allocs, steps) = measure_gallery_case(&root, case);
        eprintln!(
            "GALLERY_ALLOC {:<32} warm_allocs={:<6} steps={:<3} per_step={:.3}",
            case.name,
            allocs,
            steps,
            allocs as f64 / steps as f64
        );
        if allocs != 0 {
            failures.push(format!("{}: {allocs} allocs over {steps} warm steps", case.name));
        }
    }
    assert!(
        failures.is_empty(),
        "gallery assemblies allocated on warm accepted steps:\n{}",
        failures.join("\n")
    );
}

#[test]
fn articulated_tree_runtime_step_and_read_probes_allocate_zero_bytes_when_warm() {
    let root = repo_root();
    let steel =
        std::fs::read(root.join("examples/assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk"))
            .expect("read steel pack");
    let packs = [steel.as_slice()];
    for (rel, dt, n_probes) in [
        ("examples/assemblies/double_pendulum.fsim", 0.0005, 3usize),
        ("examples/assemblies/articulated_arm_7dof.fsim", 0.001, 3usize),
    ] {
        let fsim = std::fs::read(root.join(rel)).expect("read articulated fsim");
        let mut rt = fs_runtime::AssemblyRuntime::load(&fsim, &packs, None).expect("load");
        let mut buf = [0.0_f64; 3];
        for _ in 0..2 {
            rt.step(dt).expect("warmup step");
            assert_eq!(rt.read_probes(&mut buf).expect("warmup read"), n_probes);
        }
        start_counting();
        for _ in 0..10 {
            rt.step(dt).expect("measured step");
            assert_eq!(rt.read_probes(&mut buf).expect("measured read"), n_probes);
        }
        let allocs = stop_counting();
        assert_eq!(
            allocs, 0,
            "{rel}: expected 0 warm step+read_probes allocations, got {allocs}"
        );
        assert!(
            buf[..n_probes].iter().all(|v| v.is_finite()),
            "{rel}: expected finite articulated probe samples, got {:?}",
            &buf[..n_probes]
        );
        assert!(
            buf[..n_probes].iter().any(|&v| v.abs() > 0.0),
            "{rel}: expected nonzero articulated probe motion after 12 steps, got {:?}",
            &buf[..n_probes]
        );
    }
}
