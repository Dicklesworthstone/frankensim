//! Drop-in multi-rung solid fidelity Component bridge (bead `.11.5`).
//!
//! Turns any [`fs_solid::craig_bampton::ReducedSolidBlock`] (`Rigid`,
//! `Reduced`, or `FullFe`) directly into a structurally passive
//! [`crate::sparse_phs::SparsePortHamiltonianComponent`] sharing identical
//! power ports and `heat` outlet across all rungs, so a live build and an
//! offline reference run the exact same [`fs_system::System`] wiring.

use fs_phs::sparse::SparsePhsSolveConfig;
use fs_ports::component::PortSpec;
use fs_solid::craig_bampton::{CraigBamptonError, ReducedSolidBlock};

use crate::sparse_phs::SparsePortHamiltonianComponent;

/// Lower any realized solid fidelity rung (`Rigid`, `Reduced`, or `FullFe`)
/// onto a drop-in [`SparsePortHamiltonianComponent`] (`Component` +
/// `PortTangent` + `StageResidual`).
///
/// Every rung exposes the exact same `power_ports` plus mandatory `heat` port,
/// enabling rung swaps and live-vs-reference runs without changing system
/// topology or introducing a second model.
///
/// # Errors
/// Propagates [`CraigBamptonError`] from PHS lowering or port-layout admission.
pub fn solid_rung_component(
    block: &ReducedSolidBlock,
    power_ports: Vec<PortSpec>,
    config: SparsePhsSolveConfig,
) -> Result<SparsePortHamiltonianComponent, CraigBamptonError> {
    let sparse_phs = block.to_sparse_phs()?;
    Ok(SparsePortHamiltonianComponent::new(
        sparse_phs,
        power_ports,
        config,
    )?)
}
