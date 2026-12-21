//! Owner lowering for power-preserving [`fs_kinematics`] transmission
//! Components ([`PlanarFourBarTransmission`] and [`CamFollowerTransmission`])
//! under `feature = "machine-slices"`.
//!
//! Lowers `MechanicalContact` interfaces carrying card families
//! [`PLANAR_FOUR_BAR_FAMILY`] (`"planar-four-bar"`) and
//! [`CAM_FOLLOWER_FAMILY`] (`"cam-follower"`) directly onto the exact
//! lossless modulated transformers in [`crate::machine_slices`], preserving
//! instantaneous power invariance (`tau_in * omega_in + effort_out * flow_out == 0`)
//! and closed-form Grashof / cam-profile geometry provenance.

use core::f64::consts::{FRAC_PI_2, TAU};

use fs_kinematics::graph::{BranchSign, PlanarFourBar};
use fs_kinematics::joints::CamProfileLaw;
use fs_machine::elements::{RollingBearingKind, RollingBearingSpec};
use fs_machine::gears::{InvoluteGearSpec, InvolutePairSpec};
use fs_machine::{FailureModeCard, FailureModeValidityEnvelope, MachineFrameSpec};
use fs_ports::PortKind;
use fs_ports::component::{Carrier, PortRole};
use fs_qty::Dims;
use fs_scenario::assembly::draft::DraftInterfaceKind;

use crate::elements::Spring;
use crate::lowering::{
    ComponentOracleRow, InterfaceKindTag, InterfaceLoweringContext, InterfaceLoweringKey,
    LoweredInterfaceOutput, LoweringError, LoweringGraph, LoweringRegistry, OracleKind,
    ProvenanceRecorder,
};
use crate::machine_slices::{
    CamFollowerTransmission, DEFAULT_MIN_TRANSMISSION_SIN, MachineMonitorState,
    PlanarFourBarTransmission, RotatingMachineMonitor,
};

/// Canonical Rust component path for [`PlanarFourBarTransmission`].
pub const PLANAR_FOUR_BAR_COMPONENT: &str =
    "fs_system::machine_slices::kinematics_linkage::PlanarFourBarTransmission";

/// Canonical Rust component path for [`CamFollowerTransmission`].
pub const CAM_FOLLOWER_COMPONENT: &str =
    "fs_system::machine_slices::kinematics_linkage::CamFollowerTransmission";

/// Canonical Rust component path for [`crate::machine_slices::RotatingMachineMonitor`].
pub const ROTATING_MACHINE_MONITOR_COMPONENT: &str =
    "fs_system::machine_slices::machine_diagnostics::RotatingMachineMonitor";

/// Interface card family lowered onto [`PlanarFourBarTransmission`].
pub const PLANAR_FOUR_BAR_FAMILY: &str = "planar-four-bar";

/// Interface card family lowered onto [`CamFollowerTransmission`].
pub const CAM_FOLLOWER_FAMILY: &str = "cam-follower";

/// Interface card family lowered onto [`RotatingMachineMonitor`].
pub const ROTATING_MACHINE_MONITOR_FAMILY: &str = "rotating-machine-monitor";

const LENGTH_DIMS: Dims = Dims([1, 0, 0, 0, 0, 0]);
const ANGULAR_VEL_DIMS: Dims = Dims([0, 0, -1, 0, 0, 0]);
const TEMPERATURE_DIMS: Dims = Dims([0, 0, 0, 1, 0, 0]);
const FORCE_DIMS: Dims = Dims([1, 1, -2, 0, 0, 0]);
const ROTATIONAL_STIFFNESS_DIMS: Dims = Dims([2, 1, -2, 0, 0, 0]);
const LINEAR_STIFFNESS_DIMS: Dims = Dims([0, 1, -2, 0, 0, 0]);
const SPRING_COMPONENT: &str = "fs_system::elements::Spring";
const RAD_PER_S_TO_RPM: f64 = 60.0 / TAU;

/// Register validated oracle rows for `machine-slices` Components.
///
/// # Errors
/// Returns [`LoweringError::MissingOracleRow`] if oracle metadata validation fails.
pub fn register_machine_slice_oracles(
    registry: &mut LoweringRegistry,
) -> Result<(), LoweringError> {
    registry.register_oracle_row(ComponentOracleRow {
        component: PLANAR_FOUR_BAR_COMPONENT.to_owned(),
        oracle_kind: OracleKind::ClosedForm,
        counts_as_validation: true,
        expected_order: 2.0,
        observed_order: 2.0,
        tolerance: 0.2,
        test_path: "crates/fs-system/tests/kinematics_machine_components.rs::planar_four_bar_conformance_zero_alloc_power_invariance_and_coupled_system".to_owned(),
    })?;
    registry.register_oracle_row(ComponentOracleRow {
        component: CAM_FOLLOWER_COMPONENT.to_owned(),
        oracle_kind: OracleKind::ClosedForm,
        counts_as_validation: true,
        expected_order: 2.0,
        observed_order: 2.0,
        tolerance: 0.2,
        test_path: "crates/fs-system/tests/kinematics_machine_components.rs::cam_follower_conformance_zero_alloc_and_coupled_spring_system".to_owned(),
    })?;
    registry.register_oracle_row(ComponentOracleRow {
        component: ROTATING_MACHINE_MONITOR_COMPONENT.to_owned(),
        oracle_kind: OracleKind::ClosedForm,
        counts_as_validation: true,
        expected_order: 2.0,
        observed_order: 2.0,
        tolerance: 0.2,
        test_path: "crates/fs-system/tests/kinematics_machine_components.rs::rotating_machine_monitor_conformance_diagnostics_and_fail_closed_envelope".to_owned(),
    })?;
    Ok(())
}

/// Register the `planar-four-bar` and `cam-follower` interface lowerings into
/// `registry`.
///
/// # Errors
/// Returns [`LoweringError`] if oracle validation or slot registration fails.
pub fn register_machine_slice_components(
    registry: &mut LoweringRegistry,
) -> Result<(), LoweringError> {
    register_machine_slice_oracles(registry)?;
    // One explicit call per family so the static site inventory counted by
    // `xtask check-docs` matches the live registry row for row.
    registry.register_interface_verified(
        InterfaceLoweringKey::new(InterfaceKindTag::MechanicalContact, PLANAR_FOUR_BAR_FAMILY),
        &[PLANAR_FOUR_BAR_COMPONENT, SPRING_COMPONENT],
        lower_planar_four_bar,
    )?;
    registry.register_interface_verified(
        InterfaceLoweringKey::new(InterfaceKindTag::MechanicalContact, CAM_FOLLOWER_FAMILY),
        &[CAM_FOLLOWER_COMPONENT, SPRING_COMPONENT],
        lower_cam_follower,
    )?;
    registry.register_interface_verified(
        InterfaceLoweringKey::new(
            InterfaceKindTag::MechanicalContact,
            ROTATING_MACHINE_MONITOR_FAMILY,
        ),
        &[ROTATING_MACHINE_MONITOR_COMPONENT],
        lower_rotating_machine_monitor,
    )?;
    Ok(())
}

fn lower_planar_four_bar(
    ctx: &InterfaceLoweringContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredInterfaceOutput, LoweringError> {
    let scope = format!("interface:{}", ctx.interface.name);
    let inv = |detail: String| LoweringError::Invalid {
        item: scope.clone(),
        detail,
    };
    let DraftInterfaceKind::MechanicalContact { state, .. } = &ctx.interface.kind else {
        return Err(inv(
            "planar-four-bar requires a mechanical-contact interface".to_owned(),
        ));
    };

    let req_length = |name: &str| -> Result<f64, LoweringError> {
        let (_, q) = state
            .iter()
            .find(|(k, _)| k.name == name)
            .ok_or_else(|| inv(format!("planar-four-bar requires `{name}` length [m]")))?;
        if q.dims != LENGTH_DIMS || !(q.value.is_finite() && q.value > 0.0) {
            return Err(inv(format!(
                "planar-four-bar `{name}` must be a positive finite length [m]"
            )));
        }
        Ok(q.value)
    };
    let req_dimless = |name: &str, label: &str| -> Result<f64, LoweringError> {
        let (_, q) = state
            .iter()
            .find(|(k, _)| k.name == name)
            .ok_or_else(|| inv(format!("planar-four-bar requires `{name}` ({label})")))?;
        if q.dims != Dims::NONE || !q.value.is_finite() {
            return Err(inv(format!(
                "planar-four-bar `{name}` must be finite and dimensionless/angle ({label})"
            )));
        }
        Ok(q.value)
    };
    let opt_dimless = |name: &str| -> Result<Option<f64>, LoweringError> {
        let Some((_, q)) = state.iter().find(|(k, _)| k.name == name) else {
            return Ok(None);
        };
        if q.dims != Dims::NONE || !q.value.is_finite() {
            return Err(inv(format!(
                "planar-four-bar `{name}` must be finite and dimensionless/angle"
            )));
        }
        Ok(Some(q.value))
    };

    let l1_ground = req_length("l1_ground")?;
    let l2_crank = req_length("l2_crank")?;
    let l3_coupler = req_length("l3_coupler")?;
    let l4_rocker = req_length("l4_rocker")?;
    let init_theta2 = req_dimless("initial_crank_angle", "angle [rad]")?;
    let branch_raw = req_dimless("branch_sign", "+1 (Plus) or -1 (Minus)")?;
    let branch = if (branch_raw - 1.0).abs() <= 1.0e-9 {
        BranchSign::Plus
    } else if (branch_raw + 1.0).abs() <= 1.0e-9 {
        BranchSign::Minus
    } else {
        return Err(inv(
            "planar-four-bar `branch_sign` must be +1 (Plus) or -1 (Minus)".to_owned(),
        ));
    };
    // Optional numerical singularity guard threshold; only recorded in
    // provenance if explicitly declared in `:query-at`.
    let declared_min_sin = opt_dimless("min_transmission_sin")?;
    let min_sin = match declared_min_sin {
        Some(v) if v > 0.0 && v < 1.0 => v,
        Some(_) => {
            return Err(inv(
                "planar-four-bar `min_transmission_sin` must satisfy 0 < value < 1".to_owned(),
            ));
        }
        None => DEFAULT_MIN_TRANSMISSION_SIN,
    };

    let linkage = PlanarFourBar {
        l1_ground,
        l2_crank,
        l3_coupler,
        l4_rocker,
    };
    let comp = PlanarFourBarTransmission::new(linkage, branch, min_sin)
        .map_err(|e| inv(format!("PlanarFourBarTransmission refused parameters: {e}")))?;
    let init_state = comp
        .initial_state(init_theta2)
        .map_err(|e| inv(format!("PlanarFourBarTransmission infeasible initial angle: {e}")))?;

    let mut rec = ProvenanceRecorder::default();
    for (name, val, dims, field) in [
        ("l1_ground", l1_ground, LENGTH_DIMS, "state.l1_ground"),
        ("l2_crank", l2_crank, LENGTH_DIMS, "state.l2_crank"),
        ("l3_coupler", l3_coupler, LENGTH_DIMS, "state.l3_coupler"),
        ("l4_rocker", l4_rocker, LENGTH_DIMS, "state.l4_rocker"),
        (
            "initial_crank_angle",
            init_theta2,
            Dims::NONE,
            "state.initial_crank_angle",
        ),
        ("branch_sign", branch_raw, Dims::NONE, "state.branch_sign"),
    ] {
        rec.record_declared_field(name, val, dims, &scope, field);
    }
    if let Some(v) = declared_min_sin {
        rec.record_declared_field(
            "min_transmission_sin",
            v,
            Dims::NONE,
            &scope,
            "state.min_transmission_sin",
        );
    }

    let node_name = format!("machine_four_bar:{}", ctx.interface.name);
    let node = graph.add_with_tangent(&node_name, Some(ctx.interface.entity), comp, init_state)?;
    let p_crank = graph.port(node, "crank")?;
    let p_rocker = graph.port(node, "rocker")?;

    let cat = &ctx.draft.input().catalog;
    let fa = graph
        .resolve_entity_port(cat, ctx.interface.feature_a, "rotation")
        .ok_or_else(|| LoweringError::MissingPort {
            item: scope.clone(),
            entity: ctx.interface.feature_a,
            port: "rotation".to_owned(),
        })?;
    if graph.port_meta(fa)
        != Some((
            Carrier::Power(PortKind::RotationalTorqueAngularVelocity),
            PortRole::EffortIn,
        ))
    {
        return Err(inv(
            "planar-four-bar side a must resolve to a rotational EffortIn crank port".to_owned(),
        ));
    }
    // The linkage's ratio depends on the crank angle, so its angle must turn with the body.
    // A common-flow member receives `-ratio * flow`; ratio -1 hands over the body's own spin.
    graph.attach_common_flow(fa, p_crank, -1.0);

    let fb = graph
        .resolve_entity_port(cat, ctx.interface.feature_b, "rotation")
        .ok_or_else(|| LoweringError::MissingPort {
            item: scope.clone(),
            entity: ctx.interface.feature_b,
            port: "rotation".to_owned(),
        })?;
    let mut created_nodes = vec![node_name];
    match graph.port_meta(fb) {
        Some((
            Carrier::Power(PortKind::RotationalTorqueAngularVelocity),
            PortRole::FlowIn,
        )) => {
            if state.iter().any(|(k, _)| k.name == "coupler_stiffness") {
                return Err(inv(
                    "planar-four-bar `coupler_stiffness` is only valid when side b is an EffortIn rotational inertia; side b is FlowIn and connects directly"
                        .to_owned(),
                ));
            }
            graph.attach_common_flow(p_rocker, fb, 1.0);
        }
        Some((
            Carrier::Power(PortKind::RotationalTorqueAngularVelocity),
            PortRole::EffortIn,
        )) => {
            // Both `four_bar.rocker` and `fb` (a rigid-body inertia) are EffortIn flow
            // sources. Bond-graph causality requires an explicit elastic rotational
            // coupler shaft (`Spring`, FlowIn on both ends) declared by the author via
            // `coupler_stiffness` [N*m/rad]; never insert a silent default compliance.
            let (_, q) = state
                .iter()
                .find(|(k, _)| k.name == "coupler_stiffness")
                .ok_or_else(|| {
                    inv(
                        "planar-four-bar connected to an EffortIn rotational inertia on side b requires explicit `coupler_stiffness` [N*m/rad] in `:query-at` (no default compliance is inserted)"
                            .to_owned(),
                    )
                })?;
            if q.dims != ROTATIONAL_STIFFNESS_DIMS || !(q.value.is_finite() && q.value > 0.0) {
                return Err(inv(
                    "planar-four-bar `coupler_stiffness` must be positive finite torque/angle [N*m/rad]"
                        .to_owned(),
                ));
            }
            let k_coupler = q.value;
            rec.record_declared_field(
                "coupler_stiffness",
                k_coupler,
                ROTATIONAL_STIFFNESS_DIMS,
                &scope,
                "state.coupler_stiffness",
            );
            let spring = Spring::in_domain(
                PortKind::RotationalTorqueAngularVelocity,
                k_coupler,
                0.0,
            )
            .map_err(|e| inv(format!("planar-four-bar coupler spring refused: {e}")))?;
            let sp_name = format!("machine_four_bar_coupler:{}", ctx.interface.name);
            let sp_node = graph.add_with_tangent(&sp_name, None, spring, 0.0)?;
            let sp_a = graph.port(sp_node, "a")?;
            let sp_b = graph.port(sp_node, "b")?;
            graph.attach_common_flow(p_rocker, sp_a, 1.0);
            graph.attach_common_flow(fb, sp_b, 1.0);
            created_nodes.push(sp_name);
        }
        _ => {
            return Err(inv(
                "planar-four-bar side b must resolve to a rotational power port".to_owned(),
            ));
        }
    }

    let (property_receipts, parameter_sources) = rec.finish();
    Ok(LoweredInterfaceOutput {
        created_nodes,
        property_receipts,
        parameter_sources,
    })
}

fn lower_cam_follower(
    ctx: &InterfaceLoweringContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredInterfaceOutput, LoweringError> {
    let scope = format!("interface:{}", ctx.interface.name);
    let inv = |detail: String| LoweringError::Invalid {
        item: scope.clone(),
        detail,
    };
    let DraftInterfaceKind::MechanicalContact { state, .. } = &ctx.interface.kind else {
        return Err(inv(
            "cam-follower requires a mechanical-contact interface".to_owned(),
        ));
    };

    let req_length = |name: &str| -> Result<f64, LoweringError> {
        let (_, q) = state
            .iter()
            .find(|(k, _)| k.name == name)
            .ok_or_else(|| inv(format!("cam-follower requires `{name}` length [m]")))?;
        if q.dims != LENGTH_DIMS || !(q.value.is_finite() && q.value > 0.0) {
            return Err(inv(format!(
                "cam-follower `{name}` must be a positive finite length [m]"
            )));
        }
        Ok(q.value)
    };
    let req_dimless = |name: &str, label: &str| -> Result<f64, LoweringError> {
        let (_, q) = state
            .iter()
            .find(|(k, _)| k.name == name)
            .ok_or_else(|| inv(format!("cam-follower requires `{name}` ({label})")))?;
        if q.dims != Dims::NONE || !q.value.is_finite() {
            return Err(inv(format!(
                "cam-follower `{name}` must be finite and dimensionless/angle ({label})"
            )));
        }
        Ok(q.value)
    };

    let lift_m = req_length("lift_m")?;
    let rise_angle_rad = req_dimless("rise_angle_rad", "angle [rad]")?;
    let init_angle = req_dimless("initial_cam_angle", "angle [rad]")?;
    let profile_kind_raw = req_dimless(
        "profile_kind",
        "0=Harmonic, 1=Cycloidal, 2=Polynomial345",
    )?;
    let profile_kind_int = if (profile_kind_raw - profile_kind_raw.round()).abs() <= 1.0e-9 {
        profile_kind_raw.round() as i64
    } else {
        return Err(inv(
            "cam-follower `profile_kind` must be an exact integer: 0 (Harmonic), 1 (Cycloidal), or 2 (Polynomial345)"
                .to_owned(),
        ));
    };
    let profile = match profile_kind_int {
        0 => CamProfileLaw::Harmonic {
            lift_m,
            rise_angle_rad,
        },
        1 => CamProfileLaw::Cycloidal {
            lift_m,
            rise_angle_rad,
        },
        2 => CamProfileLaw::Polynomial345 {
            lift_m,
            rise_angle_rad,
        },
        _ => {
            return Err(inv(
                "cam-follower `profile_kind` must be 0 (Harmonic), 1 (Cycloidal), or 2 (Polynomial345)"
                    .to_owned(),
            ));
        }
    };

    let comp = CamFollowerTransmission::new(profile)
        .map_err(|e| inv(format!("CamFollowerTransmission refused parameters: {e}")))?;
    let init_state = comp
        .initial_state(init_angle)
        .map_err(|e| inv(format!("CamFollowerTransmission infeasible initial angle: {e}")))?;

    let mut rec = ProvenanceRecorder::default();
    for (name, val, dims, field) in [
        ("lift_m", lift_m, LENGTH_DIMS, "state.lift_m"),
        (
            "rise_angle_rad",
            rise_angle_rad,
            Dims::NONE,
            "state.rise_angle_rad",
        ),
        (
            "initial_cam_angle",
            init_angle,
            Dims::NONE,
            "state.initial_cam_angle",
        ),
        (
            "profile_kind",
            profile_kind_int as f64,
            Dims::NONE,
            "state.profile_kind",
        ),
    ] {
        rec.record_declared_field(name, val, dims, &scope, field);
    }

    let node_name = format!("machine_cam_follower:{}", ctx.interface.name);
    let node = graph.add_with_tangent(&node_name, Some(ctx.interface.entity), comp, init_state)?;
    let p_cam = graph.port(node, "cam")?;
    let p_follower = graph.port(node, "follower")?;

    let cat = &ctx.draft.input().catalog;
    let fa = graph
        .resolve_entity_port(cat, ctx.interface.feature_a, "rotation")
        .ok_or_else(|| LoweringError::MissingPort {
            item: scope.clone(),
            entity: ctx.interface.feature_a,
            port: "rotation".to_owned(),
        })?;
    if graph.port_meta(fa)
        != Some((
            Carrier::Power(PortKind::RotationalTorqueAngularVelocity),
            PortRole::EffortIn,
        ))
    {
        return Err(inv(
            "cam-follower side a must resolve to a rotational EffortIn cam port".to_owned(),
        ));
    }
    // The lift law reads the cam angle, so it must turn with the body (see the four-bar's crank).
    graph.attach_common_flow(fa, p_cam, -1.0);

    let fb = graph
        .resolve_entity_port(cat, ctx.interface.feature_b, "mechanics")
        .ok_or_else(|| LoweringError::MissingPort {
            item: scope.clone(),
            entity: ctx.interface.feature_b,
            port: "mechanics".to_owned(),
        })?;
    let mut created_nodes = vec![node_name];
    match graph.port_meta(fb) {
        Some((Carrier::Power(PortKind::MechanicalForceVelocity), PortRole::FlowIn)) => {
            if state.iter().any(|(k, _)| k.name == "pushrod_stiffness") {
                return Err(inv(
                    "cam-follower `pushrod_stiffness` is only valid when side b is an EffortIn translational mass; side b is FlowIn and connects directly"
                        .to_owned(),
                ));
            }
            graph.attach_common_flow(p_follower, fb, 1.0);
        }
        Some((Carrier::Power(PortKind::MechanicalForceVelocity), PortRole::EffortIn)) => {
            let (_, q) = state
                .iter()
                .find(|(k, _)| k.name == "pushrod_stiffness")
                .ok_or_else(|| {
                    inv(
                        "cam-follower connected to an EffortIn translational mass on side b requires explicit `pushrod_stiffness` [N/m] in `:query-at` (no default compliance is inserted)"
                            .to_owned(),
                    )
                })?;
            if q.dims != LINEAR_STIFFNESS_DIMS || !(q.value.is_finite() && q.value > 0.0) {
                return Err(inv(
                    "cam-follower `pushrod_stiffness` must be positive finite stiffness [N/m]"
                        .to_owned(),
                ));
            }
            let k_pushrod = q.value;
            rec.record_declared_field(
                "pushrod_stiffness",
                k_pushrod,
                LINEAR_STIFFNESS_DIMS,
                &scope,
                "state.pushrod_stiffness",
            );
            let spring =
                Spring::in_domain(PortKind::MechanicalForceVelocity, k_pushrod, 0.0)
                    .map_err(|e| inv(format!("cam-follower pushrod spring refused: {e}")))?;
            let sp_name = format!("machine_cam_pushrod:{}", ctx.interface.name);
            let sp_node = graph.add_with_tangent(&sp_name, None, spring, 0.0)?;
            let sp_a = graph.port(sp_node, "a")?;
            let sp_b = graph.port(sp_node, "b")?;
            graph.attach_common_flow(p_follower, sp_a, 1.0);
            graph.attach_common_flow(fb, sp_b, 1.0);
            created_nodes.push(sp_name);
        }
        _ => {
            return Err(inv(
                "cam-follower side b must resolve to a translational mechanical power port"
                    .to_owned(),
            ));
        }
    }

    let (property_receipts, parameter_sources) = rec.finish();
    Ok(LoweredInterfaceOutput {
        created_nodes,
        property_receipts,
        parameter_sources,
    })
}

fn lower_rotating_machine_monitor(
    ctx: &InterfaceLoweringContext<'_>,
    graph: &mut LoweringGraph,
) -> Result<LoweredInterfaceOutput, LoweringError> {
    let scope = format!("interface:{}", ctx.interface.name);
    let inv = |detail: String| LoweringError::Invalid {
        item: scope.clone(),
        detail,
    };
    let DraftInterfaceKind::MechanicalContact {
        law_card, state, ..
    } = &ctx.interface.kind
    else {
        return Err(inv(
            "rotating-machine-monitor requires a mechanical-contact interface".to_owned(),
        ));
    };

    let find_qty = |name: &str, expected: Dims, label: &str| -> Result<Option<f64>, LoweringError> {
        let Some((_, q)) = state.iter().find(|(k, _)| k.name == name) else {
            return Ok(None);
        };
        if q.dims != expected || !q.value.is_finite() {
            return Err(inv(format!(
                "rotating-machine-monitor `{name}` must be a finite {label}"
            )));
        }
        Ok(Some(q.value))
    };
    let req_qty = |name: &str, expected: Dims, label: &str| -> Result<f64, LoweringError> {
        find_qty(name, expected, label)?
            .ok_or_else(|| inv(format!("rotating-machine-monitor requires `{name}` ({label})")))
    };
    let req_exact_usize =
        |name: &str, min_val: usize, label: &str| -> Result<usize, LoweringError> {
            let v = req_qty(name, Dims::NONE, label)?;
            let rounded = v.round();
            if (v - rounded).abs() > 1.0e-9 || rounded < min_val as f64 {
                return Err(inv(format!(
                    "rotating-machine-monitor `{name}` must be an exact integer >= {min_val}"
                )));
            }
            Ok(rounded as usize)
        };

    // Core validity envelope and nominal loading — all strictly SI-typed and
    // explicitly declared with zero silent defaults.
    let temp_k_min = req_qty("temp_k_min", TEMPERATURE_DIMS, "temperature [K]")?;
    let temp_k_max = req_qty("temp_k_max", TEMPERATURE_DIMS, "temperature [K]")?;
    let speed_min_rad_s = req_qty("speed_min", ANGULAR_VEL_DIMS, "angular velocity [rad/s]")?;
    let speed_max_rad_s = req_qty("speed_max", ANGULAR_VEL_DIMS, "angular velocity [rad/s]")?;
    let load_n_min = req_qty("load_n_min", FORCE_DIMS, "force [N]")?;
    let load_n_max = req_qty("load_n_max", FORCE_DIMS, "force [N]")?;
    let primary_limit_n = req_qty("primary_limit_n", FORCE_DIMS, "force [N]")?;
    let nominal_radial_load_n = req_qty("nominal_radial_load_n", FORCE_DIMS, "force [N]")?;
    let nominal_axial_load_n = req_qty("nominal_axial_load_n", FORCE_DIMS, "force [N]")?;
    let ambient_temp_k = req_qty("ambient_temp_k", TEMPERATURE_DIMS, "temperature [K]")?;

    let speed_rpm_min = speed_min_rad_s * RAD_PER_S_TO_RPM;
    let speed_rpm_max = speed_max_rad_s * RAD_PER_S_TO_RPM;

    let failure_card = FailureModeCard {
        card_id: format!("{ROTATING_MACHINE_MONITOR_FAMILY}:{}", ctx.interface.name),
        mode_name: "rotating_machine_envelope".to_owned(),
        citation: format!("interface card `{ROTATING_MACHINE_MONITOR_FAMILY}` ({law_card})"),
        validity: FailureModeValidityEnvelope {
            temp_k_range: (temp_k_min, temp_k_max),
            speed_rpm_range: (speed_rpm_min, speed_rpm_max),
            load_n_range: (load_n_min, load_n_max),
        },
        primary_limit: primary_limit_n,
        empirical_only: true,
    };

    let mut rec = ProvenanceRecorder::default();
    for (name, val, dims, field) in [
        ("temp_k_min", temp_k_min, TEMPERATURE_DIMS, "state.temp_k_min"),
        ("temp_k_max", temp_k_max, TEMPERATURE_DIMS, "state.temp_k_max"),
        (
            "speed_min",
            speed_min_rad_s,
            ANGULAR_VEL_DIMS,
            "state.speed_min",
        ),
        (
            "speed_max",
            speed_max_rad_s,
            ANGULAR_VEL_DIMS,
            "state.speed_max",
        ),
        ("load_n_min", load_n_min, FORCE_DIMS, "state.load_n_min"),
        ("load_n_max", load_n_max, FORCE_DIMS, "state.load_n_max"),
        (
            "primary_limit_n",
            primary_limit_n,
            FORCE_DIMS,
            "state.primary_limit_n",
        ),
        (
            "nominal_radial_load_n",
            nominal_radial_load_n,
            FORCE_DIMS,
            "state.nominal_radial_load_n",
        ),
        (
            "nominal_axial_load_n",
            nominal_axial_load_n,
            FORCE_DIMS,
            "state.nominal_axial_load_n",
        ),
        (
            "ambient_temp_k",
            ambient_temp_k,
            TEMPERATURE_DIMS,
            "state.ambient_temp_k",
        ),
    ] {
        rec.record_declared_field(name, val, dims, &scope, field);
    }

    let gear_keys = [
        "pinion_teeth",
        "gear_teeth",
        "module_m",
        "face_width_m",
        "pressure_angle_rad",
    ];
    let has_any_gear_key = gear_keys
        .iter()
        .any(|name| state.iter().any(|(k, _)| k.name == *name));
    let gear_pair = if has_any_gear_key {
        let z1 = req_exact_usize("pinion_teeth", 1, "tooth count")?;
        let z2 = req_exact_usize("gear_teeth", 1, "tooth count")?;
        let module_m = req_qty("module_m", LENGTH_DIMS, "length [m]")?;
        let face_width_m = req_qty("face_width_m", LENGTH_DIMS, "length [m]")?;
        let pressure_angle_rad = req_qty("pressure_angle_rad", Dims::NONE, "angle [rad]")?;
        if !(pressure_angle_rad > 0.0 && pressure_angle_rad < FRAC_PI_2) {
            return Err(inv(
                "rotating-machine-monitor `pressure_angle_rad` must lie in (0, pi/2) [rad]"
                    .to_owned(),
            ));
        }
        rec.record_declared_field(
            "pinion_teeth",
            z1 as f64,
            Dims::NONE,
            &scope,
            "state.pinion_teeth",
        );
        rec.record_declared_field(
            "gear_teeth",
            z2 as f64,
            Dims::NONE,
            &scope,
            "state.gear_teeth",
        );
        rec.record_declared_field("module_m", module_m, LENGTH_DIMS, &scope, "state.module_m");
        rec.record_declared_field(
            "face_width_m",
            face_width_m,
            LENGTH_DIMS,
            &scope,
            "state.face_width_m",
        );
        rec.record_declared_field(
            "pressure_angle_rad",
            pressure_angle_rad,
            Dims::NONE,
            &scope,
            "state.pressure_angle_rad",
        );
        Some(InvolutePairSpec {
            pinion: InvoluteGearSpec {
                id: format!("{}_pinion", ctx.interface.name),
                frame: MachineFrameSpec::default(),
                teeth: z1,
                module_m,
                pressure_angle_rad,
                profile_shift: 0.0,
                addendum_coeff: 1.0,
                dedendum_coeff: 1.25,
                face_width_m,
                is_internal: false,
            },
            wheel: InvoluteGearSpec {
                id: format!("{}_wheel", ctx.interface.name),
                frame: MachineFrameSpec::default(),
                teeth: z2,
                module_m,
                pressure_angle_rad,
                profile_shift: 0.0,
                addendum_coeff: 1.0,
                dedendum_coeff: 1.25,
                face_width_m,
                is_internal: false,
            },
            center_distance_override_m: None,
            center_distance_tol_m: 0.0,
            tooth_thinning_m: 0.0,
        })
    } else {
        None
    };

    let bearing_keys = [
        "bearing_elements",
        "bearing_pitch_diameter_m",
        "bearing_element_diameter_m",
        "bearing_contact_angle_rad",
        "bearing_diametral_clearance_m",
        "bearing_contact_stiffness_n_per_m3_2",
        "bearing_dynamic_load_rating_n",
    ];
    let has_any_bearing_key = bearing_keys
        .iter()
        .any(|name| state.iter().any(|(k, _)| k.name == *name));
    let bearing = if has_any_bearing_key {
        let num_elements = req_exact_usize("bearing_elements", 3, "rolling element count")?;
        let pitch_diameter_m = req_qty("bearing_pitch_diameter_m", LENGTH_DIMS, "length [m]")?;
        let element_diameter_m =
            req_qty("bearing_element_diameter_m", LENGTH_DIMS, "length [m]")?;
        let contact_angle_rad = req_qty("bearing_contact_angle_rad", Dims::NONE, "angle [rad]")?;
        if !(0.0..FRAC_PI_2).contains(&contact_angle_rad) {
            return Err(inv(
                "rotating-machine-monitor `bearing_contact_angle_rad` must lie in [0, pi/2) [rad]"
                    .to_owned(),
            ));
        }
        let diametral_clearance_m =
            req_qty("bearing_diametral_clearance_m", LENGTH_DIMS, "length [m]")?;
        if diametral_clearance_m < 0.0 {
            return Err(inv(
                "rotating-machine-monitor `bearing_diametral_clearance_m` must be >= 0 [m]"
                    .to_owned(),
            ));
        }
        // Hertzian ball point-contact stiffness K_n has SI unit N / m^(3/2) =
        // kg * m^(-1/2) * s^(-2). Because fs_qty::Dims stores integer base-unit
        // exponents ([i8; 6]), a half-integer length exponent (-1/2) cannot be
        // typed directly in Dims; the unit suffix `_n_per_m3_2` carries the
        // explicit SI scaling and we enforce strict positivity here.
        let contact_stiffness_kn = req_qty(
            "bearing_contact_stiffness_n_per_m3_2",
            Dims::NONE,
            "Hertzian point-contact stiffness [N/m^(3/2)] (fractional SI length exponent -1/2)",
        )?;
        if !(contact_stiffness_kn > 0.0) {
            return Err(inv(
                "rotating-machine-monitor `bearing_contact_stiffness_n_per_m3_2` must be > 0 [N/m^(3/2)]"
                    .to_owned(),
            ));
        }
        let dynamic_load_rating_n =
            req_qty("bearing_dynamic_load_rating_n", FORCE_DIMS, "force [N]")?;
        if !(dynamic_load_rating_n > 0.0) {
            return Err(inv(
                "rotating-machine-monitor `bearing_dynamic_load_rating_n` must be > 0 [N]"
                    .to_owned(),
            ));
        }

        rec.record_declared_field(
            "bearing_elements",
            num_elements as f64,
            Dims::NONE,
            &scope,
            "state.bearing_elements",
        );
        rec.record_declared_field(
            "bearing_pitch_diameter_m",
            pitch_diameter_m,
            LENGTH_DIMS,
            &scope,
            "state.bearing_pitch_diameter_m",
        );
        rec.record_declared_field(
            "bearing_element_diameter_m",
            element_diameter_m,
            LENGTH_DIMS,
            &scope,
            "state.bearing_element_diameter_m",
        );
        rec.record_declared_field(
            "bearing_contact_angle_rad",
            contact_angle_rad,
            Dims::NONE,
            &scope,
            "state.bearing_contact_angle_rad",
        );
        rec.record_declared_field(
            "bearing_diametral_clearance_m",
            diametral_clearance_m,
            LENGTH_DIMS,
            &scope,
            "state.bearing_diametral_clearance_m",
        );
        rec.record_declared_field(
            "bearing_contact_stiffness_n_per_m3_2",
            contact_stiffness_kn,
            Dims::NONE,
            &scope,
            "state.bearing_contact_stiffness_n_per_m3_2",
        );
        rec.record_declared_field(
            "bearing_dynamic_load_rating_n",
            dynamic_load_rating_n,
            FORCE_DIMS,
            &scope,
            "state.bearing_dynamic_load_rating_n",
        );
        Some(RollingBearingSpec {
            id: format!("{}_bearing", ctx.interface.name),
            frame: MachineFrameSpec::default(),
            kind: RollingBearingKind::BallPointContact,
            num_elements,
            pitch_diameter_m,
            element_diameter_m,
            contact_angle_rad,
            diametral_clearance_m,
            contact_stiffness_kn,
            dynamic_load_rating_n,
            failure_card: failure_card.clone(),
        })
    } else {
        None
    };

    let comp = RotatingMachineMonitor::new(
        ctx.interface.name.clone(),
        failure_card,
        nominal_radial_load_n,
        nominal_axial_load_n,
        gear_pair,
        bearing,
    )
    .map_err(|e| inv(format!("RotatingMachineMonitor refused parameters: {e}")))?;
    let init_state = MachineMonitorState::new(ambient_temp_k);

    let node_name = format!("machine_monitor:{}", ctx.interface.name);
    let node = graph.add_with_tangent(&node_name, Some(ctx.interface.entity), comp, init_state)?;
    let p_shaft = graph.port(node, "shaft")?;
    let p_housing = graph.port(node, "housing")?;

    let cat = &ctx.draft.input().catalog;
    let fa = graph
        .resolve_entity_port(cat, ctx.interface.feature_a, "rotation")
        .ok_or_else(|| LoweringError::MissingPort {
            item: scope.clone(),
            entity: ctx.interface.feature_a,
            port: "rotation".to_owned(),
        })?;
    if graph.port_meta(fa)
        != Some((
            Carrier::Power(PortKind::RotationalTorqueAngularVelocity),
            PortRole::EffortIn,
        ))
    {
        return Err(inv(
            "rotating-machine-monitor side a must resolve to a rotational EffortIn shaft port"
                .to_owned(),
        ));
    }
    // The monitor integrates a signed shaft angle: hand it the shaft's own spin.
    graph.attach_common_flow(fa, p_shaft, -1.0);

    let fb = graph
        .resolve_entity_port(cat, ctx.interface.feature_b, "thermal")
        .ok_or_else(|| LoweringError::MissingPort {
            item: scope.clone(),
            entity: ctx.interface.feature_b,
            port: "thermal".to_owned(),
        })?;
    if graph.port_meta(fb) != Some((Carrier::Heat, PortRole::FlowIn)) {
        return Err(inv(
            "rotating-machine-monitor side b must resolve to a thermal FlowIn housing heat port"
                .to_owned(),
        ));
    }
    graph.attach_common_effort(fb, p_housing, 1.0);

    let (property_receipts, parameter_sources) = rec.finish();
    Ok(LoweredInterfaceOutput {
        created_nodes: vec![node_name],
        property_receipts,
        parameter_sources,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn machine_slices_lowering_registers_four_bar_cam_and_monitor() {
        let mut registry = LoweringRegistry::new();
        register_machine_slice_components(&mut registry)
            .expect("machine-slices lowering must register cleanly");

        let fb_key =
            InterfaceLoweringKey::new(InterfaceKindTag::MechanicalContact, PLANAR_FOUR_BAR_FAMILY);
        let cam_key =
            InterfaceLoweringKey::new(InterfaceKindTag::MechanicalContact, CAM_FOLLOWER_FAMILY);
        let mon_key = InterfaceLoweringKey::new(
            InterfaceKindTag::MechanicalContact,
            ROTATING_MACHINE_MONITOR_FAMILY,
        );
        assert!(registry.registered_interface_keys().contains(&&fb_key));
        assert!(registry.registered_interface_keys().contains(&&cam_key));
        assert!(registry.registered_interface_keys().contains(&&mon_key));
        assert!(
            registry
                .oracle_table()
                .require_validated(PLANAR_FOUR_BAR_COMPONENT)
                .is_ok()
        );
        assert!(
            registry
                .oracle_table()
                .require_validated(CAM_FOLLOWER_COMPONENT)
                .is_ok()
        );
        assert!(
            registry
                .oracle_table()
                .require_validated(ROTATING_MACHINE_MONITOR_COMPONENT)
                .is_ok()
        );
    }
}
