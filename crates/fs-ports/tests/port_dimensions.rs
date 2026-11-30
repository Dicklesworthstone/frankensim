//! Declared `fs-qty` dimensions on ports: power dimensions admit only a watt
//! product, the accessors default to each carrier's canonical units, a typed
//! signal never matches an untyped one, and transformer ratios and power-map
//! entries get the dimensions their equations require.

use core::num::NonZeroUsize;

use fs_ports::component::{ContractViolation, DualityMetric, PortRole, PortSpec, PowerDimensions};
use fs_ports::{PortKind, StableId};
use fs_qty::Dims;

const AREA: Dims = Dims([2, 0, 0, 0, 0, 0]);
const PRESSURE: Dims = Dims([-1, 1, -2, 0, 0, 0]);
const VELOCITY: Dims = Dims([1, 0, -1, 0, 0, 0]);
const FORCE: Dims = Dims([1, 1, -2, 0, 0, 0]);
const POWER: Dims = Dims([2, 1, -3, 0, 0, 0]);
const KELVIN: Dims = Dims([0, 0, 0, 1, 0, 0]);

fn id(name: &str) -> StableId {
    StableId::new(name).expect("id")
}

fn power(name: &str, kind: PortKind, role: PortRole) -> PortSpec {
    PortSpec::power(id(name), kind, role, NonZeroUsize::MIN).expect("power port")
}

fn metric() -> DualityMetric {
    DualityMetric::new(
        NonZeroUsize::new(2).expect("width"),
        vec![2.0, 0.0, 0.0, 2.0],
    )
    .expect("positive-definite metric")
}

#[test]
fn power_dimensions_admit_only_a_watt_product() {
    // Traction [Pa] times velocity [m/s] on a surface metric [m^2] is power.
    let traction = PowerDimensions::new(PRESSURE, VELOCITY, AREA).expect("Pa * m^2 * m/s = W");
    assert_eq!(
        (traction.effort(), traction.flow(), traction.metric()),
        (PRESSURE, VELOCITY, AREA)
    );
    for metric in [Dims::NONE, Dims([1, 0, 0, 0, 0, 0])] {
        let refused = PowerDimensions::new(PRESSURE, VELOCITY, metric).unwrap_err();
        assert!(
            matches!(refused, ContractViolation::PortDimensions { .. }),
            "{refused:?}"
        );
    }
}

#[test]
fn accessors_default_to_the_carriers_canonical_units() {
    let mechanical = power("m", PortKind::MechanicalForceVelocity, PortRole::EffortIn);
    assert_eq!(mechanical.effort_dims(), Some(FORCE));
    assert_eq!(mechanical.flow_dims(), Some(VELOCITY));
    assert_eq!(mechanical.metric_dims(), Some(Dims::NONE));
    assert_eq!(mechanical.signal_dims(), None);

    let heat = PortSpec::heat(id("h"), PortRole::EffortIn).expect("heat port");
    assert_eq!(heat.effort_dims(), Some(KELVIN));
    assert_eq!(heat.flow_dims(), Some(POWER));
    assert_eq!(heat.metric_dims(), None);

    let signal = PortSpec::signal_in(id("s"), NonZeroUsize::MIN);
    assert_eq!(
        (
            signal.effort_dims(),
            signal.flow_dims(),
            signal.signal_dims()
        ),
        (None, None, None)
    );
}

#[test]
fn a_typed_signal_matches_only_the_same_dimensions() {
    let typed = PortSpec::signal_in_with_dims(id("a"), NonZeroUsize::MIN, PRESSURE);
    let same = PortSpec::signal_out_with_dims(id("b"), NonZeroUsize::MIN, PRESSURE);
    let other = PortSpec::signal_out_with_dims(id("c"), NonZeroUsize::MIN, VELOCITY);
    let untyped_out = PortSpec::signal_out(id("d"), NonZeroUsize::MIN);
    let untyped_in = PortSpec::signal_in(id("e"), NonZeroUsize::MIN);
    assert_eq!(typed.signal_dims(), Some(PRESSURE));
    assert!(typed.dimensions_compatible(&same));
    assert!(!typed.dimensions_compatible(&other));
    // `None` is not a wildcard for a typed signal.
    assert!(!typed.dimensions_compatible(&untyped_out));
    assert!(untyped_in.dimensions_compatible(&untyped_out));
}

#[test]
fn field_ports_compare_declared_against_canonical_dimensions() {
    let kind = PortKind::MechanicalForceVelocity;
    let canonical = PortSpec::field_power_with_dims(
        id("a"),
        kind,
        PortRole::EffortIn,
        metric(),
        PowerDimensions::from_kind(kind),
    )
    .expect("field port");
    let plain =
        PortSpec::field_power(id("b"), kind, PortRole::FlowIn, metric()).expect("field port");
    assert!(canonical.dimensions_compatible(&plain));
    assert_eq!(
        canonical,
        PortSpec::field_power(id("a"), kind, PortRole::EffortIn, metric()).unwrap()
    );

    let traction = PowerDimensions::new(PRESSURE, VELOCITY, AREA).expect("watt product");
    let surface =
        PortSpec::field_power_with_dims(id("c"), kind, PortRole::FlowIn, metric(), traction)
            .expect("field port");
    assert_eq!(surface.effort_dims(), Some(PRESSURE));
    assert_eq!(surface.metric_dims(), Some(AREA));
    assert!(!canonical.dimensions_compatible(&surface));
}

#[test]
fn transformer_ratios_and_power_maps_get_the_dimensions_their_equations_need() {
    let mechanical = power("m", PortKind::MechanicalForceVelocity, PortRole::EffortIn);
    let fluid = power("f", PortKind::FluidPressureFlux, PortRole::FlowIn);
    // e_a = r e_b: N = r Pa, and f_b = -r f_a: m^3/s = r m/s; both give r in m^2.
    assert_eq!(mechanical.transformer_ratio_dims(&fluid), Some(AREA));
    assert_eq!(mechanical.power_map_dims(&fluid), Some(AREA));

    let same = power("n", PortKind::MechanicalForceVelocity, PortRole::FlowIn);
    assert_eq!(mechanical.transformer_ratio_dims(&same), Some(Dims::NONE));
    assert_eq!(mechanical.power_map_dims(&same), Some(Dims::NONE));

    // A metric mismatch has no scalar ratio; a heat or signal port has no ratio at all.
    let traction = PowerDimensions::new(PRESSURE, VELOCITY, AREA).expect("watt product");
    let surface = PortSpec::field_power_with_dims(
        id("s"),
        PortKind::MechanicalForceVelocity,
        PortRole::FlowIn,
        metric(),
        traction,
    )
    .expect("field port");
    assert_eq!(mechanical.transformer_ratio_dims(&surface), None);
    let heat = PortSpec::heat(id("h"), PortRole::FlowIn).expect("heat port");
    assert_eq!(mechanical.transformer_ratio_dims(&heat), None);
    assert_eq!(mechanical.power_map_dims(&heat), None);
    let signal = PortSpec::signal_in(id("x"), NonZeroUsize::MIN);
    assert_eq!(mechanical.power_map_dims(&signal), None);
}
