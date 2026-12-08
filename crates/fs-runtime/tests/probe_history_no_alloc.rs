//! Zero-allocation proof for `step`, `read_probes` and `render_f32` with probe
//! history channels attached (delayed, interpolated and multi-rate readouts).

use std::alloc::{GlobalAlloc, Layout, System as SystemAllocator};
use std::cell::Cell;

use fs_ports::PortKind;
use fs_runtime::{
    AssemblyRuntime, HistoryChannelSpec, HistoryInterp, ProbeBinding, ProbeDescriptor,
};
use fs_system::elements::{ControlledSource, Mass, Motion, SourceAccount};
use fs_system::{NodeId, System, SystemBuilder};

struct Counting;
thread_local! {
    static TRACK: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
}
fn note() {
    if TRACK.get() {
        ALLOCS.set(ALLOCS.get() + 1);
    }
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

fn pushed_mass() -> (System, NodeId) {
    let mut builder = SystemBuilder::new();
    let mass = builder
        .add_with_tangent(
            "m",
            Mass::new(1.0).unwrap(),
            Motion {
                position_m: 0.0,
                velocity_m_s: 0.0,
            },
        )
        .unwrap();
    let source = builder
        .add_with_tangent(
            "f",
            ControlledSource::effort(PortKind::MechanicalForceVelocity),
            SourceAccount::default(),
        )
        .unwrap();
    builder
        .common_flow(
            builder.port(mass, "p").unwrap(),
            &[builder.port(source, "p").unwrap()],
        )
        .unwrap();
    builder
        .boundary(
            builder.port(source, "command").unwrap(),
            Box::new(|t0, _, values| values[0] = (40.0 * t0).sin()),
        )
        .unwrap();
    (builder.seal().unwrap(), mass)
}

fn probe(name: &str, mass: NodeId) -> ProbeBinding {
    ProbeBinding {
        descriptor: ProbeDescriptor {
            index: 0,
            name: name.to_owned(),
            kind: "field-quantity".to_owned(),
            target: "m".to_owned(),
            quantity: "velocity".to_owned(),
            unit: "m/s".to_owned(),
            dims: [1, 0, -1, 0, 0, 0],
            offset: 0,
            len: 1,
            shape: Vec::new(),
        },
        reader: Box::new(move |system, out| {
            out[0] = system
                .state::<Motion>(mass)
                .map_or(f64::NAN, |m| m.velocity_m_s);
        }),
    }
}

#[test]
fn probe_history_hot_path_allocates_nothing() {
    let (system, mass) = pushed_mass();
    let probes = ["raw", "bus", "imu", "smooth"].map(|name| probe(name, mass));
    let mut runtime =
        AssemblyRuntime::from_system("history_no_alloc", system, Vec::new(), probes.into(), 3)
            .unwrap();
    let dt = 1.0e-3;
    let channels = [
        (
            1,
            HistoryChannelSpec::new(1, 8, 3.0 * dt, 0.0, 0.0, HistoryInterp::ZeroOrderHold),
        ),
        (
            2,
            HistoryChannelSpec::new(1, 4, 0.0, 5.0 * dt, 0.0, HistoryInterp::ZeroOrderHold),
        ),
        (
            3,
            HistoryChannelSpec::new(1, 16, 2.5 * dt, 0.0, 0.0, HistoryInterp::CubicHermite),
        ),
    ];
    for (index, spec) in channels {
        runtime
            .set_probe_history(index, Some(spec.unwrap()))
            .unwrap();
    }
    for _ in 0..20 {
        runtime.step(dt).unwrap();
    }
    let (mut probes_out, mut audio) = ([0.0_f64; 4], [0.0_f32; 64]);
    ALLOCS.set(0);
    TRACK.set(true);
    for _ in 0..200 {
        runtime.step(dt).unwrap();
        runtime.read_probes(&mut probes_out).unwrap();
    }
    assert_eq!(runtime.render_f32(3, dt, 2, &mut audio), 64);
    TRACK.set(false);
    assert_eq!(ALLOCS.get(), 0);
    assert!(probes_out.iter().all(|v| v.is_finite()));
    // The readouts are real: the delayed and held probes lag the raw one.
    assert_ne!(probes_out[0], probes_out[1]);
    assert!(audio.iter().any(|v| *v != 0.0));
}
