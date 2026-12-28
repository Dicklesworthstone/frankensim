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
//! **Stranding** is the caller's geometric statement, never chosen here
//! ([`Stranding`]): the conducting area `A_eff` sets the DC resistance, and
//! the geometric mean radius `GMR = k r` sets the self term. A solid round
//! conductor (no stranding) uses the exact Bessel internal impedance
//! instead.
//!
//! **Arrangements.** [`flat_positions`], [`triplexed_positions`] and
//! [`cradled_positions`] place touching insulated conductors from their
//! centre spacing ([`touching_pitch`]). Twisting (lay) is not modelled: the
//! conductors are straight and parallel. There is no default arrangement:
//! the caller chooses one, or gives positions.
//!
//! Resistivity is an input. The caller resolves each conductor's material
//! card at the operating temperature. This module never chooses a metal, a
//! temperature or an arrangement.

use super::proximity::reaction;
use super::{
    Filament, LineError, RoundSegment, check_positive, internal_impedance,
    partial_inductance_matrix, self_inductance,
};
use crate::{Element, ElementKind};
use core::f64::consts::PI;
use fs_math::c64::C64;
use fs_math::det;

/// A stranded conductor's geometry, as the caller states it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Stranding {
    /// Conducting cross-section `A_eff` [m^2]: `R_dc = rho l / A_eff`. At
    /// most the outer circle's area.
    pub area_eff_m2: f64,
    /// Geometric mean radius over the outer radius, `0 < k <= 1` (`e^(-1/4)`
    /// for a solid round conductor).
    pub gmr_factor: f64,
}

impl Stranding {
    fn check(&self, radius_m: f64, conductor: usize) -> Result<(), LineError> {
        check_positive("area_eff_m2", self.area_eff_m2, Some(conductor))?;
        check_positive("gmr_factor", self.gmr_factor, Some(conductor))?;
        let what = if self.area_eff_m2 > PI * radius_m * radius_m {
            "area_exceeds_outer_circle"
        } else if self.gmr_factor > 1.0 {
            "gmr_factor_above_one"
        } else {
            return Ok(());
        };
        Err(LineError::InvalidStranding {
            segment: conductor,
            what,
        })
    }
}

/// One conductor of a straight bundle segment.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BundleConductor {
    /// Axis position in the cross-section, `[u, v]` [m]. The segment runs
    /// perpendicular to it.
    pub position_m: [f64; 2],
    /// Outer radius of the metal [m]: spacing checks, side-by-side
    /// distances, and the solid conductor's skin effect.
    pub radius_m: f64,
    /// Resistivity at the operating temperature [ohm m], resolved by the
    /// caller from the conductor's material card.
    pub resistivity_ohm_m: f64,
    /// `None` for a solid round conductor; otherwise the caller's stranding.
    pub stranding: Option<Stranding>,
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
    /// conductor's internal impedance on the diagonal.
    pub z_ohm: Vec<C64>,
    /// Each conductor's DC resistance [ohm]: `rho l / (pi r^2)` when solid,
    /// `rho l / A_eff` when stranded.
    pub r_dc_ohm: Vec<f64>,
    /// The stranding each conductor was computed with, as given.
    pub stranding: Vec<Option<Stranding>>,
    /// The proximity effect, where the caller asked for it
    /// ([`segment_impedance_with`]). `z_ohm` then holds it.
    pub proximity: Option<ProximityEffect>,
}

/// Whether a segment's impedance holds the proximity effect.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ProximityModel {
    /// Skin effect alone.
    #[default]
    NotModelled,
    /// The multipole reaction of straight, parallel, round conductors
    /// (`line/proximity.rs`), to the order that resolves it.
    Multipole,
}

/// The proximity effect in one segment.
#[derive(Debug, Clone, PartialEq)]
pub struct ProximityEffect {
    /// The order the field around each conductor was taken to; 0 for a
    /// conductor without neighbours.
    pub order: usize,
    /// `k` Hermitian `k x k` forms [ohm], one after the other: conductor
    /// `i`'s loss in the currents of the whole segment.
    loss_ohm: Vec<C64>,
    /// Each conductor's resistance with the skin effect alone [ohm].
    skin_ohm: Vec<f64>,
}

/// How many roundings of the network's largest voltage a current may amount
/// to and still not be told from none ([`SegmentImpedance::idle_current_a`]).
/// A solve leaves a few of them in an idle segment. At 120 V this many drive
/// 0.03 microampere through a milliohm.
pub const IDLE_CURRENT_ROUNDINGS: f64 = 1024.0;

impl SegmentImpedance {
    /// The largest current that rounding can leave in an idle conductor of
    /// this segment, in a network whose largest node voltage is
    /// `largest_voltage_v`: what [`IDLE_CURRENT_ROUNDINGS`] roundings of that
    /// voltage drive through the segment's own impedance. Zero for a singular
    /// impedance, which no solve carries.
    #[must_use]
    pub fn idle_current_a(&self, largest_voltage_v: f64) -> f64 {
        let k = self.conductors();
        let Some(admittance) = crate::solve::invert(&self.z_ohm, k) else {
            return 0.0;
        };
        let largest_row = admittance
            .chunks(k.max(1))
            .map(|row| row.iter().map(|y| y.abs()).sum::<f64>())
            .fold(0.0_f64, f64::max);
        IDLE_CURRENT_ROUNDINGS * f64::EPSILON * largest_voltage_v.abs() * largest_row
    }

    /// [`gmd_validity`] of this segment's solved currents, where currents all
    /// at or below [`SegmentImpedance::idle_current_a`] are
    /// [`GmdValidity::NoCurrent`]. A segment without a load still has the
    /// rounding of its end voltages in its conductors, and those currents
    /// close on nothing.
    ///
    /// # Errors
    /// Those of [`gmd_validity`], and [`LineError::NonFinite`] for a
    /// non-finite voltage.
    pub fn solved_gmd_validity(
        &self,
        currents: &[C64],
        largest_voltage_v: f64,
        tolerance: f64,
    ) -> Result<GmdValidity, LineError> {
        let validity = gmd_validity(currents, tolerance)?;
        if !largest_voltage_v.is_finite() {
            return Err(LineError::NonFinite {
                field: "largest_voltage_v",
                segment: None,
            });
        }
        let idle = self.idle_current_a(largest_voltage_v);
        Ok(if currents.iter().all(|i| i.abs() <= idle) {
            GmdValidity::NoCurrent
        } else {
            validity
        })
    }

    /// Each conductor's loss through the proximity effect [W] at RMS
    /// `currents`, positive from `from` to `to`. It adds to the
    /// `|I|^2 R` of the skin effect, and a conductor without current has it
    /// too. `None` where the effect is not modelled, and for currents that
    /// are not one finite number per conductor.
    #[must_use]
    pub fn proximity_loss_w(&self, currents: &[C64]) -> Option<Vec<f64>> {
        let k = self.conductors();
        let finite = |i: &C64| i.re.is_finite() && i.im.is_finite();
        if currents.len() != k || !currents.iter().all(finite) {
            return None;
        }
        let effect = self.proximity.as_ref()?;
        let loss = |form: &[C64]| -> f64 {
            form.iter()
                .enumerate()
                .map(|(e, z)| (currents[e / k].conj() * *z * currents[e % k]).re)
                .sum()
        };
        Some(effect.loss_ohm.chunks(k * k).map(loss).collect())
    }

    /// Each conductor's whole loss, skin and proximity effect, as `k`
    /// Hermitian `k x k` forms [ohm] one after the other: conductor `i`
    /// loses `sum conj(I_p) form[i k k + p k + q] I_q` watts at RMS currents
    /// `I`. A harmonic study takes them as its [`crate::LossAt`]. `None`
    /// where the proximity effect is not modelled: `|I_i|^2 R_i` is the loss
    /// then.
    #[must_use]
    pub fn conductor_loss_forms(&self) -> Option<Vec<C64>> {
        let k = self.conductors();
        let effect = self.proximity.as_ref()?;
        let mut forms = effect.loss_ohm.clone();
        for (i, r) in effect.skin_ohm.iter().enumerate() {
            let own = &mut forms[(i * k + i) * k + i];
            *own = *own + C64::from_re(*r);
        }
        Some(forms)
    }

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
/// A solid conductor is [`super::series_impedance_matrix`]'s: its external
/// self term at its radius, and the exact Bessel internal impedance. A
/// stranded conductor's self term is taken at its geometric mean radius,
/// which already holds its low-frequency internal inductance. Its internal
/// impedance then adds only the skin-effect resistance of the solid round
/// conductor of equal area, `Re(R_dc / F)`. The frequency dependence of
/// its internal inductance is not modelled. For the equal-area solid
/// conductor that dependence is below `rv^4 / 300` of the internal
/// reactance.
///
/// # Errors
/// - [`LineError::NotPositive`] for an empty bundle (`conductors`), and
///   for a non-positive length, radius, resistivity, frequency, stranding
///   area or GMR factor.
/// - [`LineError::NonFinite`] for any non-finite input.
/// - [`LineError::InvalidStranding`] for an area beyond the outer circle or
///   a GMR factor above one.
/// - [`LineError::IntersectingConductors`] when two conductors overlap in
///   the cross-section (their axes are closer than the sum of their radii).
/// - The other refusals of [`partial_inductance_matrix`].
pub fn segment_impedance(
    conductors: &[BundleConductor],
    length_m: f64,
    frequency_hz: f64,
) -> Result<SegmentImpedance, LineError> {
    segment_impedance_with(
        conductors,
        length_m,
        frequency_hz,
        ProximityModel::NotModelled,
    )
}

fn outer_area(c: &BundleConductor) -> f64 {
    PI * c.radius_m * c.radius_m
}

fn conducting_area(c: &BundleConductor) -> f64 {
    c.stranding.map_or(outer_area(c), |s| s.area_eff_m2)
}

/// Add the conductors' reaction on each other to `z_ohm`, which holds the
/// skin effect alone.
fn add_proximity(
    conductors: &[BundleConductor],
    length_m: f64,
    omega: f64,
    z_ohm: &mut [C64],
) -> Result<ProximityEffect, LineError> {
    let positions: Vec<[f64; 2]> = conductors.iter().map(|c| c.position_m).collect();
    let radii: Vec<f64> = conductors.iter().map(|c| c.radius_m).collect();
    // Uniform over the outer circle, at the stated DC resistance.
    let spread: Vec<f64> = conductors
        .iter()
        .map(|c| c.resistivity_ohm_m * outer_area(c) / conducting_area(c))
        .collect();
    let near = reaction(&positions, &radii, &spread, omega)?;
    let skin_ohm = (0..conductors.len())
        .map(|i| z_ohm[i * conductors.len() + i].re)
        .collect();
    for (z, added) in z_ohm.iter_mut().zip(&near.z) {
        *z = *z + added.scale(length_m);
    }
    Ok(ProximityEffect {
        order: near.order,
        loss_ohm: near.loss.iter().map(|z| z.scale(length_m)).collect(),
        skin_ohm,
    })
}

/// [`segment_impedance`] with a stated [`ProximityModel`].
///
/// With [`ProximityModel::Multipole`] the reaction of the conductors on each
/// other, computed for infinitely long ones, is added over the segment's
/// length. A stranded conductor counts as one round conductor of its outer
/// radius and its DC resistance.
///
/// # Errors
/// Those of [`segment_impedance`], and for the multipole model
/// [`LineError::ProximityOutsideRange`], [`LineError::ProximityNotResolved`]
/// (bare conductors that touch, or nearly) and [`LineError::TooMany`].
pub fn segment_impedance_with(
    conductors: &[BundleConductor],
    length_m: f64,
    frequency_hz: f64,
    proximity: ProximityModel,
) -> Result<SegmentImpedance, LineError> {
    if conductors.is_empty() {
        return Err(LineError::NotPositive {
            field: "conductors",
            segment: None,
            value: 0.0,
        });
    }
    check_positive("length_m", length_m, None)?;
    check_positive("frequency_hz", frequency_hz, None)?;
    for (index, conductor) in conductors.iter().enumerate() {
        if !conductor.position_m.iter().all(|v| v.is_finite()) {
            return Err(LineError::NonFinite {
                field: "position_m",
                segment: Some(index),
            });
        }
        check_positive("radius_m", conductor.radius_m, Some(index))?;
        check_positive(
            "resistivity_ohm_m",
            conductor.resistivity_ohm_m,
            Some(index),
        )?;
        if let Some(stranding) = conductor.stranding {
            stranding.check(conductor.radius_m, index)?;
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
    let k = segments.len();
    let mut inductance = partial_inductance_matrix(&segments)?;
    for (i, (segment, conductor)) in segments.iter().zip(conductors).enumerate() {
        if let Some(stranding) = conductor.stranding {
            inductance[i * k + i] = self_inductance(
                segment.axis.length(),
                stranding.gmr_factor * conductor.radius_m,
            );
        }
    }
    let omega = 2.0 * PI * frequency_hz;
    let mut z_ohm: Vec<C64> = inductance
        .iter()
        .map(|&l| C64::new(0.0, omega * l))
        .collect();
    for (i, (segment, conductor)) in segments.iter().zip(conductors).enumerate() {
        let rho = conductor.resistivity_ohm_m;
        let internal = match conductor.stranding {
            None => internal_impedance(segment.radius_m, rho, omega, i)?,
            Some(stranding) => {
                let equal_area_radius = det::sqrt(stranding.area_eff_m2 / PI);
                C64::from_re(internal_impedance(equal_area_radius, rho, omega, i)?.re)
            }
        };
        z_ohm[i * k + i] = z_ohm[i * k + i] + internal.scale(segment.axis.length());
    }
    let proximity = match proximity {
        ProximityModel::NotModelled => None,
        ProximityModel::Multipole => Some(add_proximity(conductors, length_m, omega, &mut z_ohm)?),
    };
    let r_dc_ohm = conductors
        .iter()
        .map(|c| c.resistivity_ohm_m * length_m / conducting_area(c))
        .collect();
    Ok(SegmentImpedance {
        length_m,
        frequency_hz,
        z_ohm,
        r_dc_ohm,
        stranding: conductors.iter().map(|c| c.stranding).collect(),
        proximity,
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
    let sum = currents.iter().fold(C64::ZERO, |sum, &i| sum + i);
    let sum_abs = sum.abs();
    if largest > 0.0
        && largest.is_finite()
        && sum.re.is_finite()
        && sum.im.is_finite()
        && sum_abs.is_finite()
    {
        return Some(sum_abs / largest);
    }
    let peak = currents
        .iter()
        .fold(0.0_f64, |m, i| m.max(i.re.abs()).max(i.im.abs()));
    if peak == 0.0 {
        return None;
    }
    let mut scaled_largest = 0.0_f64;
    let mut scaled_sum = C64::ZERO;
    for &i in currents {
        let s = C64::new(i.re / peak, i.im / peak);
        let mag = s.abs();
        if mag > scaled_largest {
            scaled_largest = mag;
        }
        scaled_sum = scaled_sum + s;
    }
    let ratio = scaled_sum.abs() / scaled_largest;
    ratio.is_finite().then_some(ratio)
}

/// A model statement carried on a result, as `(key, value)` in FE's
/// vocabulary.
pub type Label = (&'static str, &'static str);

/// The segment's impedance leaves the proximity effect out.
pub const PROXIMITY_NOT_MODELLED: Label = ("proximity", "not_modelled");

/// The segment's impedance holds the proximity effect
/// ([`ProximityModel::Multipole`]).
pub const PROXIMITY_MULTIPOLE: Label = ("proximity", "multipole");

/// AC resistance is the skin effect alone.
pub const AC_RESISTANCE_SKIN_ONLY: Label = ("ac_resistance", "skin_only");

/// AC resistance is the skin and the proximity effect.
pub const AC_RESISTANCE_SKIN_AND_PROXIMITY: Label = ("ac_resistance", "skin_and_proximity");

/// Each straight segment is stamped alone: no mutual coupling to the
/// route's other segments.
pub const INTER_SEGMENT_COUPLING_NOT_STAMPED: Label = ("inter_segment_coupling", "not_stamped");

/// A remote return stamped by [`remote_return_bound`]: its resistance, with
/// zero mutual coupling to anything, until B-W2-LINE-REMOTE.
pub const REMOTE_RETURN_BOUND_RESISTIVE_ONLY: Label =
    ("remote_return_inductance", "bound_resistive_only");

impl SegmentImpedance {
    /// The labels every bundle segment carries.
    #[must_use]
    pub fn labels(&self) -> [Label; 3] {
        let [proximity, resistance] = match self.proximity {
            None => [PROXIMITY_NOT_MODELLED, AC_RESISTANCE_SKIN_ONLY],
            Some(_) => [PROXIMITY_MULTIPOLE, AC_RESISTANCE_SKIN_AND_PROXIMITY],
        };
        [proximity, resistance, INTER_SEGMENT_COUPLING_NOT_STAMPED]
    }

    /// How conductor `i`'s internal inductance is modelled:
    /// `"bessel_exact"` for a solid conductor, `"gmr_low_frequency"` for a
    /// stranded one. `None` past the last conductor.
    #[must_use]
    pub fn internal_inductance_model(&self, i: usize) -> Option<&'static str> {
        self.stranding.get(i).map(|stranding| match stranding {
            None => "bessel_exact",
            Some(_) => "gmr_low_frequency",
        })
    }
}

/// A declared remote return (a bonded water pipe, building steel, another
/// raceway, the earth path) from `a` to `b` as a labelled resistive bound:
/// an `Impedance` of `resistance_ohm` with no reactance and no mutual
/// coupling, carrying [`REMOTE_RETURN_BOUND_RESISTIVE_ONLY`].
///
/// # Errors
/// [`LineError::NotPositive`] or [`LineError::NonFinite`] for the
/// resistance.
pub fn remote_return_bound(
    id: &str,
    a: &str,
    b: &str,
    resistance_ohm: f64,
) -> Result<(Element, Label), LineError> {
    check_positive("resistance_ohm", resistance_ohm, None)?;
    Ok((
        Element {
            id: id.to_string(),
            kind: ElementKind::Impedance {
                a: a.to_string(),
                b: b.to_string(),
                z: C64::from_re(resistance_ohm),
            },
        },
        REMOTE_RETURN_BOUND_RESISTIVE_ONLY,
    ))
}

/// Whether a solved segment's currents close inside its bundle, which the
/// per-segment stamps and the GMD loop forms need.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GmdValidity {
    /// `bundle_current_imbalance <= tolerance`.
    Closes {
        /// The imbalance.
        imbalance: f64,
    },
    /// Current leaves the bundle beyond `tolerance`. The loop inductance
    /// then depends on the return's geometry outside the segment. A check
    /// that needs it is `unsupported_configuration(remote_return_inductive_coupling)`
    /// until B-W2-LINE-REMOTE.
    LeavesBundle {
        /// The imbalance.
        imbalance: f64,
        /// The tolerance it exceeds.
        tolerance: f64,
    },
    /// Every current is zero, or no larger than rounding leaves in an idle
    /// segment ([`SegmentImpedance::solved_gmd_validity`]): nothing to check.
    NoCurrent,
}

/// The GMD validity check of one solved segment: its conductor currents
/// (positive from `from` to `to`) against the caller's `tolerance` on
/// [`bundle_current_imbalance`].
///
/// # Errors
/// [`LineError::NonFinite`] for a non-finite current or tolerance, and
/// [`LineError::NotPositive`] for a non-positive tolerance.
pub fn gmd_validity(currents: &[C64], tolerance: f64) -> Result<GmdValidity, LineError> {
    check_positive("tolerance", tolerance, None)?;
    if let Some(index) = currents
        .iter()
        .position(|i| !(i.re.is_finite() && i.im.is_finite()))
    {
        return Err(LineError::NonFinite {
            field: "currents",
            segment: Some(index),
        });
    }
    Ok(match bundle_current_imbalance(currents) {
        None => GmdValidity::NoCurrent,
        Some(imbalance) if imbalance <= tolerance => GmdValidity::Closes { imbalance },
        Some(imbalance) => GmdValidity::LeavesBundle {
            imbalance,
            tolerance,
        },
    })
}

/// Centre spacing of two touching insulated conductors [m]: the metal
/// diameter plus twice the insulation thickness (zero for bare conductors).
///
/// # Errors
/// [`LineError::NotPositive`] for a non-positive diameter or a negative
/// thickness, and [`LineError::NonFinite`].
pub fn touching_pitch(
    conductor_diameter_m: f64,
    insulation_thickness_m: f64,
) -> Result<f64, LineError> {
    check_positive("conductor_diameter_m", conductor_diameter_m, None)?;
    if !insulation_thickness_m.is_finite() {
        return Err(LineError::NonFinite {
            field: "insulation_thickness_m",
            segment: None,
        });
    }
    if insulation_thickness_m < 0.0 {
        return Err(LineError::NotPositive {
            field: "insulation_thickness_m",
            segment: None,
            value: insulation_thickness_m,
        });
    }
    Ok(conductor_diameter_m + 2.0 * insulation_thickness_m)
}

/// `count` conductors in a row at centre spacing `pitch_m`: `[i s, 0]`.
///
/// # Errors
/// [`LineError::NotPositive`] for no conductors or a non-positive pitch,
/// [`LineError::NonFinite`], and [`LineError::TooMany`] beyond
/// [`super::MAX_LINE_SEGMENTS`].
pub fn flat_positions(count: usize, pitch_m: f64) -> Result<Vec<[f64; 2]>, LineError> {
    if count == 0 {
        return Err(LineError::NotPositive {
            field: "count",
            segment: None,
            value: 0.0,
        });
    }
    if count > super::MAX_LINE_SEGMENTS {
        return Err(LineError::TooMany {
            count,
            limit: super::MAX_LINE_SEGMENTS,
        });
    }
    check_positive("pitch_m", pitch_m, None)?;
    Ok((0..count).map(|i| [i as f64 * pitch_m, 0.0]).collect())
}

/// Three conductors touching in a triangle (a triplexed cable, or the
/// triangular configuration in a raceway): an equilateral triangle of side
/// `pitch_m`, two at the bottom, `[0, 0]`, `[s, 0]`, `[s/2, s sqrt(3)/2]`.
///
/// # Errors
/// [`LineError::NotPositive`] or [`LineError::NonFinite`] for the pitch.
pub fn triplexed_positions(pitch_m: f64) -> Result<[[f64; 2]; 3], LineError> {
    check_positive("pitch_m", pitch_m, None)?;
    Ok([
        [0.0, 0.0],
        [pitch_m, 0.0],
        [0.5 * pitch_m, 0.5 * pitch_m * det::sqrt(3.0)],
    ])
}

/// Three conductors cradled side by side on the bottom of a round raceway
/// of inner diameter `raceway_inner_diameter_m`, each touching the wall and
/// its neighbour. Their centres lie on a circle of radius `R = (D - s)/2`
/// about the raceway's centre (the origin): the middle conductor at the
/// bottom, the others `2 asin(s / (2R))` to either side.
///
/// # Errors
/// [`LineError::NotPositive`] or [`LineError::NonFinite`] for either input,
/// and [`LineError::UnsupportedArrangement`] (`cradled_does_not_fit`) when
/// the outer pair would overlap, which happens for `D < s (1 + 2/sqrt(3))`.
pub fn cradled_positions(
    pitch_m: f64,
    raceway_inner_diameter_m: f64,
) -> Result<[[f64; 2]; 3], LineError> {
    check_positive("pitch_m", pitch_m, None)?;
    check_positive("raceway_inner_diameter_m", raceway_inner_diameter_m, None)?;
    let radius = 0.5 * (raceway_inner_diameter_m - pitch_m);
    if radius * det::sqrt(3.0) < pitch_m {
        return Err(LineError::UnsupportedArrangement {
            what: "cradled_does_not_fit",
        });
    }
    let (sin, cos) = det::sin_cos(2.0 * det::asin(pitch_m / (2.0 * radius)));
    Ok([
        [-radius * sin, -radius * cos],
        [0.0, -radius],
        [radius * sin, -radius * cos],
    ])
}
