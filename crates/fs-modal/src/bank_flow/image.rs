//! Plain, owned operators for a partitioned mechanical system.
//!
//! Independent groups of mass-normalized coordinates connect to a common
//! movable foundation. Each group shares one support displacement projection.
//! A consumer can predict the next contact-free state and return the force-port
//! positions to the caller for unilateral contact detection and rollback.
//! No geometry, device identity, event controller, or signal path is required.

use std::ops::Range;

#[derive(Clone, Copy, Debug)]
pub struct ModeImage {
    pub port: usize,
    /// Elastic cross coefficient and signed participation in support motion.
    pub a: f64,
    pub beta: f64,
    /// Displacement at the contact per unit modal displacement.
    pub contact_shape: f64,
}

#[derive(Clone, Debug)]
pub struct PortImage {
    pub modes: Range<usize>,
    pub support: Vec<f64>,
    pub contact_lift: f64,
}

#[derive(Clone, Debug)]
pub struct BankImage {
    /// Local coordinates followed by support coordinates.
    pub n: usize,
    pub r: usize,
    /// Each zero-order-hold map is [qq, qv, vq, vv, bq, bv].
    pub transition: Vec<[f64; 6]>,
    pub modes: Vec<ModeImage>,
    pub omega2: Vec<f64>,
    pub ports: Vec<PortImage>,
    /// Contiguous port ranges with identical support projections.
    pub groups: Vec<Range<usize>>,
    pub schur_inverse: Vec<f64>,
    pub support_half_damping: Option<Vec<f64>>,
    pub drag: Option<LossImage>,
    pub contact_ports: Vec<usize>,
    pub contact_response: Vec<f64>,
    pub support_stiffness: Vec<f64>,
    pub q: Vec<f64>,
    pub v: Vec<f64>,
}

/// Per-mode rates and midpoint responses, per-port endpoint resistance,
/// support Schur inverse and interval for a reciprocal loss half-step.
#[derive(Clone, Debug)]
pub struct LossImage {
    pub mass_rate: Vec<f64>,
    pub strain_rate: Vec<f64>,
    pub endpoint_drag: Vec<f64>,
    pub duration_s: f64,
    pub inverse: Vec<f64>,
    pub cross_response: Vec<f64>,
    pub schur_inverse: Vec<f64>,
}

/// Distributed resistances in the same mass-normalized coordinates.
#[derive(Clone, Debug)]
pub struct DamperImage {
    pub support_start: usize,
    pub gram: Vec<f64>,
    pub pads: Vec<PadImage>,
}

#[derive(Clone, Debug)]
pub struct PadImage {
    pub actuator: usize,
    pub modes: Range<usize>,
    pub support: Vec<f64>,
    pub support_norm2: f64,
    /// Spatial quadrature rows. Each row spans the local mode range.
    pub shape: Vec<Vec<f64>>,
    pub lift: Vec<f64>,
    pub norm: Vec<f64>,
    pub factor: Vec<f64>,
    /// Forward and reverse traversals of the same physical pad.
    pub unit: [UnitImage; 2],
}

#[derive(Clone, Debug)]
pub struct UnitImage {
    pub alpha: f64,
    pub loss: f64,
    pub speed: Vec<f64>,
    pub change: Vec<f64>,
}
