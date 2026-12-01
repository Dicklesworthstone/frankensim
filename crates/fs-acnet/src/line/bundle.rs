//! Straight bundle segments: the conductors of one cable or raceway run,
//! placed in its cross-section, and their series impedance over one straight
//! length, ready to stamp as one coupled [`ElementKind::Series`].
//!
//! Every co-routed conductor is an explicit row of the matrix: phases,
//! neutral, equipment grounding conductor, and a nonmagnetic raceway
//! modelled as a conductor. A Manhattan route is stamped as one segment per
//! maximal straight run. Consecutive perpendicular runs have zero mutual
//! partial inductance, so only couplings between non-adjacent parallel runs
//! are left out, and for a bundle whose currents close inside it those
//! largely cancel. Splitting one straight run into pieces without their
//! mutuals is not exact: it drifts by about `(n - 1)(D - r) mu0 / pi` (the
//! kernel test `o1_segmentation_without_mutuals`). [`bundle_current_imbalance`]
//! reports, per segment, how far a solved bundle is from closing.
//!
//! Resistivity is an input. The caller resolves each conductor's material
//! card at the operating temperature. This module never chooses a metal, a
//! temperature or an arrangement.

use super::{Filament, LineError, RoundSegment, check_positive, series_impedance_matrix};
use crate::{Element, ElementKind};
use fs_math::c64::C64;

/// One conductor of a straight bundle segment.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BundleConductor {
    /// Axis position in the cross-section, `[u, v]` [m]. The segment runs
    /// perpendicular to it.
    pub position_m: [f64; 2],
    /// Conductor radius [m].
    pub radius_m: f64,
    /// Resistivity at the operating temperature [ohm m], resolved by the
    /// caller from the conductor's material card.
    pub resistivity_ohm_m: f64,
}

/// Series impedance of one straight bundle segment, in the caller's
/// conductor order.
#[derive(Debug, Clone, PartialEq)]
pub struct SegmentImpedance {
    /// Segment length [m].
    pub length_m: f64,
    /// Frequency [Hz].
    pub frequency_hz: f64,
    /// `k x k` series impedance [ohm], row-major: `j w L` plus each
    /// conductor's skin-effect internal impedance on the diagonal.
    pub z_ohm: Vec<C64>,
    /// Each conductor's DC resistance `rho l / (pi r^2)` [ohm].
    pub r_dc_ohm: Vec<f64>,
}

impl SegmentImpedance {
    /// Number of conductors `k`.
    #[must_use]
    pub fn conductors(&self) -> usize {
        self.r_dc_ohm.len()
    }

    /// Series impedance per unit length [ohm/m], `k x k`, row-major. It
    /// keeps the segment's own end terms: per-unit-length impedance of a
    /// finite segment depends on its length.
    #[must_use]
    pub fn per_metre(&self) -> Vec<C64> {
        self.z_ohm
            .iter()
            .map(|z| z.scale(1.0 / self.length_m))
            .collect()
    }

    /// This segment as one coupled `Series` element: conductor `i` runs
    /// from `from[i]` to `to[i]`, with no shunt admittance.
    ///
    /// # Errors
    /// [`LineError::ShapeMismatch`] when `from` or `to` does not name one
    /// node per conductor.
    pub fn series_element(
        &self,
        id: &str,
        from: Vec<String>,
        to: Vec<String>,
    ) -> Result<Element, LineError> {
        let k = self.conductors();
        for (what, nodes) in [("from", &from), ("to", &to)] {
            if nodes.len() != k {
                return Err(LineError::ShapeMismatch {
                    what,
                    expected: k,
                    found: nodes.len(),
                });
            }
        }
        Ok(Element {
            id: id.to_string(),
            kind: ElementKind::Series {
                from,
                to,
                z: self.z_ohm.clone(),
                shunt_half: None,
            },
        })
    }
}

/// Series impedance of a straight segment of `length_m` carrying
/// `conductors` side by side, at `frequency_hz`.
///
/// # Errors
/// [`LineError::NotPositive`] for an empty bundle (`conductors`) and for a
/// non-positive length, radius, resistivity or frequency;
/// [`LineError::NonFinite`] for any non-finite input;
/// [`LineError::IntersectingConductors`] when two conductors overlap in the
/// cross-section (their axes closer than the sum of their radii); and the
/// other refusals of [`series_impedance_matrix`].
pub fn segment_impedance(
    conductors: &[BundleConductor],
    length_m: f64,
    frequency_hz: f64,
) -> Result<SegmentImpedance, LineError> {
    if conductors.is_empty() {
        return Err(LineError::NotPositive {
            field: "conductors",
            segment: None,
            value: 0.0,
        });
    }
    check_positive("length_m", length_m, None)?;
    for (index, conductor) in conductors.iter().enumerate() {
        if !conductor.position_m.iter().all(|v| v.is_finite()) {
            return Err(LineError::NonFinite {
                field: "position_m",
                segment: Some(index),
            });
        }
    }
    let segments: Vec<RoundSegment> = conductors
        .iter()
        .map(|c| {
            let [u, v] = c.position_m;
            RoundSegment {
                axis: Filament {
                    start: [u, v, 0.0],
                    end: [u, v, length_m],
                },
                radius_m: c.radius_m,
            }
        })
        .collect();
    let resistivity: Vec<f64> = conductors.iter().map(|c| c.resistivity_ohm_m).collect();
    let z_ohm = series_impedance_matrix(&segments, &resistivity, frequency_hz)?;
    let r_dc_ohm = conductors
        .iter()
        .map(|c| c.resistivity_ohm_m * length_m / (core::f64::consts::PI * c.radius_m * c.radius_m))
        .collect();
    Ok(SegmentImpedance {
        length_m,
        frequency_hz,
        z_ohm,
        r_dc_ohm,
    })
}

/// FS-K3's per-segment diagnostic `|sum_k i_k| / max_k |i_k|` over one
/// segment's conductor currents (positive from `from` to `to`). It is zero
/// when the bundle's currents close inside it, where per-segment stamps and
/// the GMD loop forms hold, and it approaches one when current leaves the
/// bundle through a return outside it. `None` when every current is zero or
/// any is non-finite.
#[must_use]
pub fn bundle_current_imbalance(currents: &[C64]) -> Option<f64> {
    if !currents
        .iter()
        .all(|i| i.re.is_finite() && i.im.is_finite())
    {
        return None;
    }
    let largest = currents.iter().map(|i| i.abs()).fold(0.0, f64::max);
    if largest == 0.0 {
        return None;
    }
    let sum = currents.iter().fold(C64::ZERO, |sum, &i| sum + i);
    Some(sum.abs() / largest)
}
