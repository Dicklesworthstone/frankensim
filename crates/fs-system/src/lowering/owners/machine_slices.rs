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

use fs_kinematics::graph::{BranchSign, PlanarFourBar};
use fs_kinematics::joints::CamProfileLaw;
use fs_ports::PortKind;
use fs_ports::component::{Carrier, PortRole};
use fs_qty::Dims;
use fs_scenario::assembly::draft::DraftInterfaceKind;

use crate::lowering::{
    ComponentOracleRow, InterfaceKindTag, InterfaceLoweringContext, InterfaceLoweringKey,
    LoweredInterfaceOutput, LoweringError, LoweringGraph, LoweringRegistry, OracleKind,
    ProvenanceRecorder,
};
use crate::machine_slices::{
    CamFollowerTransmission, DEFAULT_MIN_TRANSMISSION_SIN, PlanarFourBarTransmission,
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

const LENGTH_DIMS: Dims = Dims([1, 0, 0, 0, 0, 0]);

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
        &[PLANAR_FOUR_BAR_COMPONENT],
        lower_planar_four_bar,
    )?;
    registry.register_interface_verified(
        InterfaceLoweringKey::new(InterfaceKindTag::MechanicalContact, CAM_FOLLOWER_FAMILY),
        &[CAM_FOLLOWER_COMPONENT],
        lower_cam_follower,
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
    let init_theta2 = opt_dimless("initial_crank_angle")?.unwrap_or(0.6);
    let branch = match opt_dimless("branch_sign")? {
        Some(v) if v < 0.0 => BranchSign::Minus,
        _ => BranchSign::Plus,
    };
    let min_sin = opt_dimless("min_transmission_sin")?.unwrap_or(DEFAULT_MIN_TRANSMISSION_SIN);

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
    ] {
        rec.record_declared_field(name, val, dims, &scope, field);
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
    graph.attach_common_flow(fa, p_crank, 1.0);

    let fb = graph
        .resolve_entity_port(cat, ctx.interface.feature_b, "rotation")
        .ok_or_else(|| LoweringError::MissingPort {
            item: scope.clone(),
            entity: ctx.interface.feature_b,
            port: "rotation".to_owned(),
        })?;
    match graph.port_meta(fb) {
        Some((
            Carrier::Power(PortKind::RotationalTorqueAngularVelocity),
            PortRole::FlowIn,
        )) => {
            graph.attach_common_flow(p_rocker, fb, 1.0);
        }
        Some((
            Carrier::Power(PortKind::RotationalTorqueAngularVelocity),
            PortRole::EffortIn,
        )) => {
            graph.attach_common_effort(fb, p_rocker, 1.0);
        }
        _ => {
            return Err(inv(
                "planar-four-bar side b must resolve to a rotational power port".to_owned(),
            ));
        }
    }

    let (property_receipts, parameter_sources) = rec.finish();
    Ok(LoweredInterfaceOutput {
        created_nodes: vec![node_name],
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
    let opt_dimless = |name: &str| -> Result<Option<f64>, LoweringError> {
        let Some((_, q)) = state.iter().find(|(k, _)| k.name == name) else {
            return Ok(None);
        };
        if q.dims != Dims::NONE || !q.value.is_finite() {
            return Err(inv(format!(
                "cam-follower `{name}` must be finite and dimensionless/angle"
            )));
        }
        Ok(Some(q.value))
    };

    let lift_m = req_length("lift_m")?;
    let rise_angle_rad = opt_dimless("rise_angle_rad")?
        .ok_or_else(|| inv("cam-follower requires `rise_angle_rad` [rad]".to_owned()))?;
    let init_angle = opt_dimless("initial_cam_angle")?.unwrap_or(0.2);
    let profile = match opt_dimless("profile_kind")?.map(|v| v.round() as i64) {
        Some(0) => CamProfileLaw::Harmonic {
            lift_m,
            rise_angle_rad,
        },
        Some(1) => CamProfileLaw::Cycloidal {
            lift_m,
            rise_angle_rad,
        },
        _ => CamProfileLaw::Polynomial345 {
            lift_m,
            rise_angle_rad,
        },
    };

    let comp = CamFollowerTransmission::new(profile)
        .map_err(|e| inv(format!("CamFollowerTransmission refused parameters: {e}")))?;
    let init_state = comp
        .initial_state(init_angle)
        .map_err(|e| inv(format!("CamFollowerTransmission infeasible initial angle: {e}")))?;

    let mut rec = ProvenanceRecorder::default();
    rec.record_declared_field("lift_m", lift_m, LENGTH_DIMS, &scope, "state.lift_m");
    rec.record_declared_field(
        "rise_angle_rad",
        rise_angle_rad,
        Dims::NONE,
        &scope,
        "state.rise_angle_rad",
    );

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
    graph.attach_common_flow(fa, p_cam, 1.0);

    let fb = graph
        .resolve_entity_port(cat, ctx.interface.feature_b, "mechanics")
        .ok_or_else(|| LoweringError::MissingPort {
            item: scope.clone(),
            entity: ctx.interface.feature_b,
            port: "mechanics".to_owned(),
        })?;
    match graph.port_meta(fb) {
        Some((Carrier::Power(PortKind::MechanicalForceVelocity), PortRole::FlowIn)) => {
            graph.attach_common_flow(p_follower, fb, 1.0);
        }
        Some((Carrier::Power(PortKind::MechanicalForceVelocity), PortRole::EffortIn)) => {
            graph.attach_common_effort(fb, p_follower, 1.0);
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
        created_nodes: vec![node_name],
        property_receipts,
        parameter_sources,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn machine_slices_lowering_registers_four_bar_and_cam_follower() {
        let mut registry = LoweringRegistry::new();
        register_machine_slice_components(&mut registry)
            .expect("machine-slices lowering must register cleanly");

        let fb_key =
            InterfaceLoweringKey::new(InterfaceKindTag::MechanicalContact, PLANAR_FOUR_BAR_FAMILY);
        let cam_key =
            InterfaceLoweringKey::new(InterfaceKindTag::MechanicalContact, CAM_FOLLOWER_FAMILY);
        assert!(registry.registered_interface_keys().contains(&&fb_key));
        assert!(registry.registered_interface_keys().contains(&&cam_key));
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
