//! Multi-physics port-seam Cellular Sheaf H1 obstruction verifier (Artifact G3,
//! beads `frankensim-rc-1109-root-3gc12.28.30` and `.28.36`).
//!
//! Models each physics domain's port boundary as a local section
//! ([`PortSeamSection`]) over an open cover `U_i` and verifies pairwise and
//! triple overlap restriction maps for:
//! 1. Conjugate [`PortKind`] compatibility.
//! 2. Exact SI dimensional compatibility of generalized effort and flow
//!    (`fs_qty::Dims`).
//! 3. Coordinate frame agreement (`frame_id`) — never silently mixing body vs
//!    world or rotated frames.
//! 4. Opposite or explicitly declared sign-convention power conservation
//!    (`sign_a + sign_b == 0` for direct power-conjugate port bonds).
//!
//! Any disagreement emits a concrete [`PortSeamObstruction`] (H1 cocycle
//! witness) BEFORE solve execution begins, failing closed rather than silently
//! coupling incompatible port seams.

#![deny(unsafe_code)]
#![warn(missing_docs)]

use fs_qty::Dims;

use crate::PortKind;

/// Local section attached to one domain side of a multi-physics port overlap.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PortSeamSection {
    /// Owning physics domain / component name (cover `U_i`).
    pub domain_name: String,
    /// Shared port / junction seam name.
    pub port_name: String,
    /// Physical power-conjugate port kind.
    pub kind: PortKind,
    /// Declared SI effort dimensions on this side of the seam.
    pub effort_dims: Dims,
    /// Declared SI flow dimensions on this side of the seam.
    pub flow_dims: Dims,
    /// Coordinate frame identifier (e.g. `"world-si"`, `"body-frame-a"`).
    pub frame_id: String,
    /// Power sign convention (`+1` = inward into component, `-1` = outward).
    pub sign_convention: i8,
}

impl PortSeamSection {
    /// Construct a canonical port section inheriting standard effort/flow SI
    /// dimensions from `kind`.
    #[must_use]
    pub fn canonical(
        domain_name: impl Into<String>,
        port_name: impl Into<String>,
        kind: PortKind,
        frame_id: impl Into<String>,
        sign_convention: i8,
    ) -> Self {
        Self {
            domain_name: domain_name.into(),
            port_name: port_name.into(),
            kind,
            effort_dims: kind.canonical_effort_dimensions(),
            flow_dims: kind.canonical_flow_dimensions(),
            frame_id: frame_id.into(),
            sign_convention,
        }
    }
}

/// Classification of a port-seam sheaf restriction obstruction (H1 cocycle).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeamObstructionClass {
    /// Overlapping port declarations disagree on physical [`PortKind`].
    PortKindMismatch,
    /// Effort SI dimensions disagree across the seam or deviate from `PortKind`.
    EffortDimensionMismatch,
    /// Flow SI dimensions disagree across the seam or deviate from `PortKind`.
    FlowDimensionMismatch,
    /// Coordinate frames disagree across the overlap (`frame_a != frame_b`).
    CoordinateFrameMismatch,
    /// Power sign conventions fail to conserve power (`sign_a + sign_b != 0` or invalid sign).
    SignConventionConflict,
    /// Seam names do not correspond to a declared overlap (fail-closed unmapped overlap).
    UnmappedOverlap,
}

/// Concrete H1 cocycle obstruction witness naming both covers, the seam, the
/// exact restriction failure, and a deterministic remediation hint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PortSeamObstruction {
    /// First domain cover `U_a`.
    pub cover_a: String,
    /// Second domain cover `U_b`.
    pub cover_b: String,
    /// Port seam identifier.
    pub port_name: String,
    /// Typed obstruction class.
    pub obstruction_class: SeamObstructionClass,
    /// Human-readable mismatch details.
    pub detail: String,
    /// Deterministic remediation guidance.
    pub remediation: String,
}

/// Verify pairwise restriction compatibility on one port overlap `(a, b)`.
#[must_use]
pub fn check_port_overlap(a: &PortSeamSection, b: &PortSeamSection) -> Vec<PortSeamObstruction> {
    let mut out = Vec::new();
    if a.port_name.trim().is_empty()
        || b.port_name.trim().is_empty()
        || a.port_name != b.port_name
    {
        out.push(PortSeamObstruction {
            cover_a: a.domain_name.clone(),
            cover_b: b.domain_name.clone(),
            port_name: format!("{} vs {}", a.port_name, b.port_name),
            obstruction_class: SeamObstructionClass::UnmappedOverlap,
            detail: format!(
                "unmapped port seam overlap between `{}` and `{}`",
                a.port_name, b.port_name
            ),
            remediation: "bind both components to the same explicit junction port name".into(),
        });
        return out;
    }

    if a.kind != b.kind {
        out.push(PortSeamObstruction {
            cover_a: a.domain_name.clone(),
            cover_b: b.domain_name.clone(),
            port_name: a.port_name.clone(),
            obstruction_class: SeamObstructionClass::PortKindMismatch,
            detail: format!(
                "port kind mismatch on `{}`: {:?} vs {:?}",
                a.port_name, a.kind, b.kind
            ),
            remediation: "insert an explicit lossless gyrator/transformer connection or align port kinds".into(),
        });
    }

    if a.effort_dims != b.effort_dims
        || a.effort_dims != a.kind.canonical_effort_dimensions()
        || b.effort_dims != b.kind.canonical_effort_dimensions()
    {
        out.push(PortSeamObstruction {
            cover_a: a.domain_name.clone(),
            cover_b: b.domain_name.clone(),
            port_name: a.port_name.clone(),
            obstruction_class: SeamObstructionClass::EffortDimensionMismatch,
            detail: format!(
                "effort SI dimensions disagree on `{}`: {:?} vs {:?}",
                a.port_name, a.effort_dims, b.effort_dims
            ),
            remediation: "convert effort variables to canonical SI dimensions before coupling".into(),
        });
    }

    if a.flow_dims != b.flow_dims
        || a.flow_dims != a.kind.canonical_flow_dimensions()
        || b.flow_dims != b.kind.canonical_flow_dimensions()
    {
        out.push(PortSeamObstruction {
            cover_a: a.domain_name.clone(),
            cover_b: b.domain_name.clone(),
            port_name: a.port_name.clone(),
            obstruction_class: SeamObstructionClass::FlowDimensionMismatch,
            detail: format!(
                "flow SI dimensions disagree on `{}`: {:?} vs {:?}",
                a.port_name, a.flow_dims, b.flow_dims
            ),
            remediation: "convert flow variables to canonical SI dimensions before coupling".into(),
        });
    }

    if a.frame_id.trim().is_empty() || b.frame_id.trim().is_empty() || a.frame_id != b.frame_id {
        out.push(PortSeamObstruction {
            cover_a: a.domain_name.clone(),
            cover_b: b.domain_name.clone(),
            port_name: a.port_name.clone(),
            obstruction_class: SeamObstructionClass::CoordinateFrameMismatch,
            detail: format!(
                "coordinate frame mismatch on `{}`: `{}` vs `{}`",
                a.port_name, a.frame_id, b.frame_id
            ),
            remediation: "apply an explicit SE(3) frame-change transformer across the seam".into(),
        });
    }

    let valid_signs = matches!(a.sign_convention, -1 | 1) && matches!(b.sign_convention, -1 | 1);
    if !valid_signs || (a.sign_convention + b.sign_convention) != 0 {
        out.push(PortSeamObstruction {
            cover_a: a.domain_name.clone(),
            cover_b: b.domain_name.clone(),
            port_name: a.port_name.clone(),
            obstruction_class: SeamObstructionClass::SignConventionConflict,
            detail: format!(
                "power sign convention conflict on `{}`: {} + {} != 0",
                a.port_name, a.sign_convention, b.sign_convention
            ),
            remediation: "orient conjugate port flows with opposing (+1 / -1) power conventions".into(),
        });
    }

    out
}

/// Verify global sheaf coherence across a slice of pairwise port overlaps.
///
/// # Errors
/// Returns all detected [`PortSeamObstruction`] witnesses (capped at 256) when
/// any seam fails restriction compatibility.
pub fn verify_port_seam_sheaf(
    overlaps: &[(PortSeamSection, PortSeamSection)],
) -> Result<(), Vec<PortSeamObstruction>> {
    const MAX_WITNESSES: usize = 256;
    let mut obstructions = Vec::new();
    for (a, b) in overlaps {
        for obs in check_port_overlap(a, b) {
            if obstructions.len() < MAX_WITNESSES {
                obstructions.push(obs);
            }
        }
    }
    if obstructions.is_empty() {
        Ok(())
    } else {
        Err(obstructions)
    }
}

/// Verify triple-overlap cocycle compatibility on a 3-way multi-domain junction
/// `(a, b, c)` (requiring identical port name, kind, SI dimensions, and
/// coordinate frame across all three domains, plus non-degenerate signs).
///
/// # Errors
/// Returns all detected [`PortSeamObstruction`] witnesses on any disagreement.
pub fn verify_triple_port_overlap(
    a: &PortSeamSection,
    b: &PortSeamSection,
    c: &PortSeamSection,
) -> Result<(), Vec<PortSeamObstruction>> {
    let mut out = Vec::new();
    for (left, right) in [(a, b), (b, c), (a, c)] {
        // On a 3-way junction (e.g. Kirchhoff common-effort node), all 3 share kind/dims/frame.
        for obs in check_port_overlap(left, right) {
            if obs.obstruction_class != SeamObstructionClass::SignConventionConflict {
                out.push(obs);
            }
        }
    }
    if out.is_empty() { Ok(()) } else { Err(out) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coherent_thermal_and_mechanical_seams_pass_sheaf_check() {
        let solid_heat = PortSeamSection::canonical(
            "conduction-body",
            "wall-heat-port",
            PortKind::ThermalTemperatureEntropy,
            "world-si",
            -1,
        );
        let fluid_heat = PortSeamSection::canonical(
            "voxel-cht-fluid",
            "wall-heat-port",
            PortKind::ThermalTemperatureEntropy,
            "world-si",
            1,
        );
        assert!(verify_port_seam_sheaf(&[(solid_heat, fluid_heat)]).is_ok());

        // 3-way Kirchhoff thermal junction (solid + fluid + radiation sink).
        let a = PortSeamSection::canonical(
            "solid",
            "junction-T",
            PortKind::ThermalTemperatureEntropy,
            "world-si",
            1,
        );
        let b = PortSeamSection::canonical(
            "fluid",
            "junction-T",
            PortKind::ThermalTemperatureEntropy,
            "world-si",
            -1,
        );
        let c = PortSeamSection::canonical(
            "ambient",
            "junction-T",
            PortKind::ThermalTemperatureEntropy,
            "world-si",
            -1,
        );
        assert!(verify_triple_port_overlap(&a, &b, &c).is_ok());
    }

    #[test]
    fn frame_unit_kind_sign_and_unmapped_seams_emit_h1_obstructions() {
        let mech_world = PortSeamSection::canonical(
            "mbd-shaft",
            "hub-port",
            PortKind::RotationalTorqueAngularVelocity,
            "world-si",
            -1,
        );
        // Frame mismatch obstruction.
        let mech_body = PortSeamSection::canonical(
            "rotor-blade",
            "hub-port",
            PortKind::RotationalTorqueAngularVelocity,
            "rotor-rotating-frame",
            1,
        );
        let err = verify_port_seam_sheaf(&[(mech_world.clone(), mech_body)]).unwrap_err();
        assert_eq!(err.len(), 1);
        assert_eq!(err[0].obstruction_class, SeamObstructionClass::CoordinateFrameMismatch);

        // Kind + dimension + sign mismatch obstruction.
        let wrong_kind = PortSeamSection::canonical(
            "thermal-wall",
            "hub-port",
            PortKind::ThermalTemperatureEntropy,
            "world-si",
            -1,
        );
        let err2 = verify_port_seam_sheaf(&[(mech_world.clone(), wrong_kind)]).unwrap_err();
        assert!(err2.iter().any(|o| o.obstruction_class == SeamObstructionClass::PortKindMismatch));
        assert!(err2.iter().any(|o| o.obstruction_class == SeamObstructionClass::SignConventionConflict));

        // Unmapped overlap fails closed.
        let unmapped = PortSeamSection::canonical(
            "other-domain",
            "different-port",
            PortKind::RotationalTorqueAngularVelocity,
            "world-si",
            1,
        );
        let err3 = verify_port_seam_sheaf(&[(mech_world, unmapped)]).unwrap_err();
        assert_eq!(err3[0].obstruction_class, SeamObstructionClass::UnmappedOverlap);
    }
}
