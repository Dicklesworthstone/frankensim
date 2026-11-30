//! Fixed, arbitrarily oriented disks with three-dimensional actuator wash.
//!
//! This is an explicit model choice: unlike the original spanwise gate, the
//! radial distance is measured in each disk's actual plane. The retained
//! axial factor and finite 2R window are unchanged. This is still an axial,
//! quasi-steady BEMT model, not a blade-resolved crossflow or skew-wake model.

use super::disk_wash::{self, DiskWash};
use super::{
    CoupledStep, IncidentInflow, InfluenceOperator, Panel, PropCouplingSolverSpec, PropDisk,
    Refusal, Rotor, SectionClosure, SectionFrame, StripSpec, coupled_step_impl, hash_domain,
    wash_factor,
};

/// Prepared positive-thrust directions in the same frame as the panels/disks.
/// Spin-axis signs and blade handedness are separate mechanical inputs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DiskAxes {
    directions: [[f64; 3]; 2],
}

fn invalid(message: &str) -> Refusal {
    Refusal {
        code: "spatial-disk-invalid",
        message: message.into(),
        ranked_repairs: vec!["supply finite geometry and explicit unit thrust directions".into()],
    }
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    let xy = a[0] * b[0] + a[1] * b[1];
    xy + a[2] * b[2]
}

impl DiskAxes {
    /// Admit two unit directions without silently normalizing them.
    ///
    /// # Errors
    /// `spatial-disk-invalid` for nonfinite or nonunit directions.
    pub fn new(directions: [[f64; 3]; 2]) -> Result<Self, Refusal> {
        if directions.iter().any(|axis| {
            !axis.iter().all(|x| x.is_finite()) || (dot(*axis, *axis) - 1.0).abs() > 1e-12
        }) {
            return Err(invalid("disk directions must be finite unit vectors"));
        }
        Ok(Self { directions })
    }

    /// Admitted positive-thrust axes, left then right.
    #[must_use]
    pub fn directions(&self) -> [[f64; 3]; 2] {
        self.directions
    }

    /// Spatial wash factors at a physical point. Radial distance includes
    /// both transverse directions; no vertical overlap is inferred from span.
    ///
    /// # Errors
    /// `spatial-disk-invalid` for unrepresentable geometry or invalid radius.
    pub fn wash_factors(
        &self,
        point: [f64; 3],
        centers: [[f64; 3]; 2],
        radius_m: f64,
    ) -> Result<[f64; 2], Refusal> {
        if !radius_m.is_finite()
            || radius_m <= 0.0
            || !point
                .iter()
                .chain(centers.iter().flatten())
                .all(|x| x.is_finite())
        {
            return Err(invalid("disk radius and sample geometry are invalid"));
        }
        let mut factors = [0.0; 2];
        for k in 0..2 {
            let offset = core::array::from_fn(|j| point[j] - centers[k][j]);
            // Scale the displacement before projection. Both the raw dot
            // product and the raw perpendicular distance can overflow for
            // very large geometry even when the normalized disk coordinates
            // are finite and lie inside the wash window.
            let relative = offset.map(|x| x / radius_m);
            let axial_ratio = dot(relative, self.directions[k]);
            let radial_ratio = core::array::from_fn::<_, 3, _>(|j| {
                relative[j] - axial_ratio * self.directions[k][j]
            });
            let radial_ratio = fs_math::det::hypot(
                fs_math::det::hypot(radial_ratio[0], radial_ratio[1]),
                radial_ratio[2],
            );
            if !axial_ratio.is_finite() || !radial_ratio.is_finite() {
                return Err(invalid("disk-relative geometry overflow"));
            }
            factors[k] = wash_factor(axial_ratio, radial_ratio, 1.0);
        }
        Ok(factors)
    }

    pub(crate) fn wash_map(
        &self,
        strips: &[StripSpec],
        panels: &[Panel],
        disks: &[PropDisk; 2],
        radius: f64,
    ) -> Result<Vec<[f64; 2]>, Refusal> {
        let centers = [disks[0].center_m, disks[1].center_m];
        strips
            .iter()
            .map(|strip| {
                let panel = &panels[strip.panel_indices[0]];
                let point = core::array::from_fn(|j| 0.5 * panel.a[j] + 0.5 * panel.b[j]);
                self.wash_factors(point, centers, radius)
            })
            .collect()
    }

    /// Area-averaged other-disk wash, prepared once per fixed geometry.
    /// A disk's own induction is owned by its blade/momentum law, never here.
    pub(crate) fn disk_wash_map(
        &self,
        disks: &[PropDisk; 2],
        radius: f64,
    ) -> Result<[[DiskWash; 2]; 2], Refusal> {
        let mut factors = [[DiskWash::default(); 2]; 2];
        for k in 0..2 {
            let other = 1 - k;
            factors[k][other] = disk_wash::between(
                disks[other].center_m,
                self.directions[other],
                disks[k].center_m,
                self.directions[k],
                radius,
            )
            .map_err(invalid)?;
        }
        Ok(factors)
    }

    pub(crate) fn velocity(
        &self,
        incident: [f64; 3],
        factors: [f64; 2],
        induction: [f64; 2],
    ) -> [f64; 3] {
        let left = factors[0] * induction[0];
        let right = factors[1] * induction[1];
        core::array::from_fn(|j| {
            let increment = left * self.directions[0][j] + right * self.directions[1][j];
            incident[j] + increment
        })
    }

    pub(crate) fn axial(&self, disk: usize, incident: [f64; 3], induced: [f64; 3]) -> f64 {
        dot(
            core::array::from_fn(|j| incident[j] + induced[j]),
            self.directions[disk],
        )
    }

    pub(super) fn digest(&self, spec: &PropCouplingSolverSpec) -> String {
        let mut bytes = spec.digest().into_bytes();
        for x in self.directions.iter().flatten() {
            bytes.extend_from_slice(&x.to_bits().to_le_bytes());
        }
        hash_domain("org.frankensim.fs-flyer.spatial-disk-coupling.v1", &bytes).to_hex()
    }
}

/// Native two-way wing/BEMT solve for spatially mounted disks.
///
/// The local incident air, native wing-induced velocity and other-disk wash
/// are projected onto each positive-thrust axis. The scalar momentum root supplies a
/// vector wash along that axis at every actual 3D strip location. The two
/// disks may have different axes and spin rates. Only disk-average axial
/// inflow is modeled. Other-disk wash is averaged over the receiving disk:
/// exact circular overlap for parallel axes, a fixed 32 x 64 area rule for
/// canted axes. Intra-disk blade loading, swirl and wake contraction remain
/// outside this tier; the axial field still has its original finite 2R window.
///
/// # Errors
/// Native wing/BEMT/coupling refusals, `spatial-disk-invalid` for geometry,
/// or `disk-inflow-invalid` for reversed/nonfinite projected throughflow.
#[allow(clippy::too_many_arguments)]
pub fn coupled_step(
    axes: &DiskAxes,
    op: &InfluenceOperator,
    panels: &[Panel],
    strips: &[StripSpec],
    closure: SectionClosure<'_>,
    rotor: &Rotor,
    disks: &[PropDisk; 2],
    freestream: [f64; 3],
    rho: f64,
    spec: &PropCouplingSolverSpec,
    warm: Option<[f64; 2]>,
    incident: IncidentInflow<'_>,
) -> Result<CoupledStep, Refusal> {
    if incident.strip_velocity_mps.len() != strips.len() {
        return Err(invalid("provide exactly one incident velocity per strip"));
    }
    coupled_step_impl(
        op,
        panels,
        strips,
        closure,
        rotor,
        disks,
        freestream,
        rho,
        spec,
        warm,
        Some(incident),
        Some(*axes),
        None,
    )
}

/// Two-way spatial disk/wing solve with explicit local section planes.
///
/// Each strip receives its complete incident velocity plus the current vector
/// prop wash before the nonlinear section law evaluates incidence and speed.
/// The frame's normal-plane chord is supplied by `StripSpec::chord_m`;
/// spanwise velocity does not inflate the two-dimensional section speed.
/// All physical velocity components remain in the returned accepted force
/// field and in the wing-induced flow seen by both disks.
///
/// This enables canted/vertical lifting surfaces in the actual two-way
/// coupling. The old `coupled_step` retains its body-xz section model and
/// arithmetic. This model choice and its ordered frames enter `spec_digest`.
///
/// # Errors
/// Existing spatial/wing/coupling refusals, including invalid section frames,
/// incompatible owned panels or reversed section chordwise flow.
#[allow(clippy::too_many_arguments)]
pub fn coupled_step_with_section_frames(
    axes: &DiskAxes,
    op: &InfluenceOperator,
    panels: &[Panel],
    strips: &[StripSpec],
    closure: SectionClosure<'_>,
    frames: &[SectionFrame],
    rotor: &Rotor,
    disks: &[PropDisk; 2],
    freestream: [f64; 3],
    rho: f64,
    spec: &PropCouplingSolverSpec,
    warm: Option<[f64; 2]>,
    incident: IncidentInflow<'_>,
) -> Result<CoupledStep, Refusal> {
    coupled_step_impl(
        op,
        panels,
        strips,
        closure,
        rotor,
        disks,
        freestream,
        rho,
        spec,
        warm,
        Some(incident),
        Some(*axes),
        Some(frames),
    )
}

#[cfg(test)]
mod tests {
    use super::DiskAxes;

    #[test]
    fn wash_is_invariant_under_uniform_geometric_scaling() {
        let axes = DiskAxes::new([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]).unwrap();
        let point = [0.5, 0.25, 0.125];
        let expected = axes.wash_factors(point, [[0.0; 3]; 2], 1.0).unwrap();
        for scale in [1.0e-150, 1.0, 1.0e155] {
            let actual = axes
                .wash_factors(point.map(|x| x * scale), [[0.0; 3]; 2], scale)
                .unwrap();
            for i in 0..2 {
                assert!((expected[i] - actual[i]).abs() < 1.0e-12);
            }
        }
    }

    #[test]
    fn invalid_wash_geometry_still_refuses() {
        let axes = DiskAxes::new([[1.0, 0.0, 0.0]; 2]).unwrap();
        for radius in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(axes.wash_factors([0.0; 3], [[0.0; 3]; 2], radius).is_err());
        }
        assert!(axes.wash_factors([f64::NAN; 3], [[0.0; 3]; 2], 1.0).is_err());
    }
}
