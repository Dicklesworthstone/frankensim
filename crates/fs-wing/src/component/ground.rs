//! World-ground geometry sampled at the accepted start of a coupling window.
//!
//! Only transient workspaces own mutable influence factors. Frozen geometry
//! over each window leaves the component's input JVP and VJP exact, while the
//! evolving image operator is a first-order explicit treatment in time.

use std::sync::Arc;

use super::{LiftingSurfaceError, StripGeom, dot};
use crate::images::GroundPlane;
use crate::nonlinear::StripSpec;
use crate::prepared::{GenericPanel, GenericSurface, PreparedLattice};
use fs_exec::Cx;

/// Coordinate frame in which a component's configured ground plane is fixed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GroundFrame {
    /// Fixed relative to the panel geometry, as in a prescribed wind-tunnel model.
    #[default]
    Body,
    /// Fixed in world coordinates; reposed from the accepted shadow pose each window.
    World,
}

/// Immutable geometry needed to reconstruct a transient moving-ground operator.
#[derive(Debug)]
pub(super) struct GroundGeometry {
    pub(super) surfaces: Vec<GenericSurface>,
    pub(super) panels: Vec<GenericPanel>,
    pub(super) strips: Vec<StripSpec>,
    pub(super) wake_dir_body: [f64; 3],
}

/// Neither checkpoint state nor shared mutable component state.
#[derive(Debug)]
pub(super) struct GroundWorkspace {
    geometry: Arc<GroundGeometry>,
    geometry_digest: [u8; 32],
    lattice: PreparedLattice,
    row_slots: Vec<f64>,
    pub(super) panel_ratios: Vec<f64>,
    pub(super) downwash: Vec<f64>,
    requested_wake: Option<[f64; 3]>,
    ready: bool,
}

impl Clone for GroundWorkspace {
    fn clone(&self) -> Self {
        Self::new(Arc::clone(&self.geometry))
            .expect("world-ground geometry already admitted at construction")
    }
}

impl GroundWorkspace {
    pub(super) fn new(geometry: Arc<GroundGeometry>) -> Result<Self, LiftingSurfaceError> {
        let lattice = PreparedLattice::new(
            geometry.surfaces.clone(),
            geometry.panels.clone(),
            &geometry.strips,
            geometry.wake_dir_body,
            None,
        )?;
        let n_p = lattice.panel_count();
        let n_s = lattice.strip_count();
        Ok(Self {
            geometry,
            geometry_digest: lattice.geometry_digest(),
            lattice,
            row_slots: vec![0.0; n_p],
            panel_ratios: vec![0.0; n_p],
            downwash: vec![0.0; n_s * n_s],
            requested_wake: None,
            ready: false,
        })
    }

    pub(super) fn matches(&self, geometry_digest: [u8; 32]) -> bool {
        self.geometry_digest == geometry_digest
    }

    pub(super) fn midpoint_vel(&self) -> &[[f64; 3]] {
        self.lattice.midpoint_vel()
    }

    pub(super) fn refresh(
        &mut self,
        wake: [f64; 3],
        ground: GroundPlane,
        strips: &[StripGeom],
        cx: &Cx<'_>,
    ) -> Result<(), LiftingSurfaceError> {
        cx.checkpoint()
            .map_err(|_| LiftingSurfaceError::Cancelled)?;
        // Coupling trials and Jacobian columns share the same accepted pose.
        // Reuse is valid only after the entire previous refresh succeeded.
        if self.ready && self.lattice.ground() == Some(ground) && self.requested_wake == Some(wake)
        {
            return Ok(());
        }
        self.ready = false;
        self.lattice
            .reprepare_ground(wake, ground, cx)
            .map_err(|e| {
                if e.code == "cancelled" {
                    LiftingSurfaceError::Cancelled
                } else {
                    LiftingSurfaceError::Wing(e)
                }
            })?;
        self.lattice
            .unit_normal_row_ratios_into(&mut self.row_slots)?;
        let offsets = self.lattice.strip_offsets();
        let panels = self.lattice.strip_panels();
        let trailing = self.lattice.trailing_vel();
        let n_p = self.lattice.panel_count();
        let n_s = strips.len();
        for (slot, &panel) in panels.iter().enumerate() {
            self.panel_ratios[panel] = self.row_slots[slot];
        }
        for (s, strip) in strips.iter().enumerate() {
            cx.checkpoint()
                .map_err(|_| LiftingSurfaceError::Cancelled)?;
            let row = &trailing[s * n_p..(s + 1) * n_p];
            for k in 0..n_s {
                let mut sum = 0.0;
                for slot in offsets[k]..offsets[k + 1] {
                    sum += dot(row[panels[slot]], strip.up_dir) * self.row_slots[slot];
                }
                if !sum.is_finite() {
                    return Err(LiftingSurfaceError::NonFinite);
                }
                self.downwash[s * n_s + k] = sum;
            }
        }
        cx.checkpoint()
            .map_err(|_| LiftingSurfaceError::Cancelled)?;
        // Compare the requested direction, not its re-normalized image in the
        // lattice: roundoff in a second normalization must not defeat reuse.
        self.requested_wake = Some(wake);
        self.ready = true;
        Ok(())
    }
}
