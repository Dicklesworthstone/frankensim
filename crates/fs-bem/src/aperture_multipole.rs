//! Compact retarded aperture loads calibrated against the closed-body Galerkin
//! owner. Each port uses the actual signed P0 velocity trace on its triangles.
//!
//! The reactive part retains the two-anchor static body reaction and adds the
//! regular part of the outgoing free-space Green function. Modes on the same
//! aperture chart use distributed quadrature at every degree. The resistance
//! is a positively weighted angular Gram of the retarded trace moments.
//! Qualification compares the full complex matrix with Galerkin at held-out
//! frequencies.

use core::f64::consts::{PI, TAU};

use super::super::iterative::RADON7;
use super::super::{HelmholtzError, Medium, dot, gauss_legendre, norm, sub};
use super::{
    Aperture, ApertureError, ApertureImpedance, ApertureRoute, ApertureRow, admit_apertures,
    aperture_declaration, aperture_impedance, bad, band_declaration, finite, galerkin_declaration,
    mix, reciprocity_and_passivity,
};
use crate::panel3d::SpherePanels;
use crate::reciprocal_radiation::{Budget, MAX_ANGULAR_REFINEMENT};
use fs_exec::CancelGate;
use fs_math::{c64::C64, det};

const MAX_ANCHOR_KD: f64 = 0.1;
const MAX_KD: f64 = 1.0;
const MAX_KB: f64 = 0.1;
const POWER_FLOOR: f64 = -1.0e-12;
const RECIPROCITY_LIMIT: f64 = 1.0e-12;

/// Strict relative Frobenius ceiling for the full complex impedance.
pub const COMPACT_ERROR_LIMIT: f64 = 1.0e-2;

/// Highest spatial moment included in the candidate.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum MomentDegree {
    /// Volume-flow moment.
    Monopole,
    /// Adds the first signed moment.
    Dipole,
    /// Adds the second signed moment.
    Quadrupole,
    /// Adds the third signed moment.
    Octupole,
}

impl MomentDegree {
    fn route(self) -> &'static str {
        match self {
            Self::Monopole => "compact-L0",
            Self::Dipole => "compact-L1",
            Self::Quadrupole => "compact-L2",
            Self::Octupole => "compact-L3",
        }
    }
}

/// Choices for recovering the static reaction on a matching Galerkin grid.
#[derive(Clone, Copy, Debug)]
pub struct Calibration {
    /// Two row indices in increasing frequency order. Both must have kD ≤ 0.1
    /// and their frequencies must differ by at least a factor of sqrt(2).
    pub anchor_rows: [usize; 2],
    /// Angular refinement used to produce the reference artifact.
    pub angular_refinement: u32,
    /// Cap on the number of distinct sample pairs integrated at preparation.
    /// The count includes samples for every port carrying a nonzero trace.
    pub maximum_quadrature_pairs: u64,
}

/// A held-out sample that met the requested full complex tolerance.
#[derive(Clone, Copy, Debug)]
pub struct QualifiedSample {
    /// Angular frequency [rad/s].
    pub omega: f64,
    /// Relative Frobenius error across all entries of the complex matrix.
    pub relative_error: f64,
}

/// Held-out comparison of a principal block of the real radiation resistance.
#[derive(Clone, Copy, Debug)]
pub struct ResistanceComparison<'a> {
    /// Distinct port indices in ascending order.
    pub ports: &'a [usize],
    /// Strict relative Frobenius tolerance for the selected resistance block.
    pub relative_tolerance: f64,
}

#[derive(Clone, Copy)]
struct Sample {
    offset: [f64; 3],
    weight: f64,
}

#[derive(Default)]
struct Moments {
    flow: f64,
    first: [f64; 3],
    second: [[f64; 3]; 3],
    third: [[[f64; 3]; 3]; 3],
}

impl Moments {
    fn add(&mut self, sample: Sample) {
        let Sample { offset, weight } = sample;
        for i in 0..3 {
            let first = weight * offset[i];
            self.first[i] += first;
            for j in 0..3 {
                let second = first * offset[j];
                self.second[i][j] += second;
                for l in 0..3 {
                    self.third[i][j][l] += second * offset[l];
                }
            }
        }
    }

    fn second_along(&self, u: [f64; 3]) -> [f64; 3] {
        self.second.map(|row| dot(row, u))
    }

    fn third_along(&self, u: [f64; 3]) -> f64 {
        dot(
            u,
            self.third.map(|plane| dot(u, plane.map(|row| dot(u, row)))),
        )
    }

    fn second_trace(&self) -> f64 {
        (0..3).map(|i| self.second[i][i]).sum()
    }

    fn third_trace_along(&self, u: [f64; 3]) -> f64 {
        (0..3)
            .map(|i| u[i] * (0..3).map(|j| self.third[i][j][j]).sum::<f64>())
            .sum()
    }

    fn amplitude(&self, u: [f64; 3], k: f64, degree: MomentDegree) -> C64 {
        let mut amplitude = C64::from_re(self.flow);
        if degree as u8 >= 1 {
            amplitude.im = k * dot(self.first, u);
        }
        if degree as u8 >= 2 {
            amplitude.re -= 0.5 * k * k * dot(u, self.second_along(u));
        }
        if degree as u8 >= 3 {
            amplitude.im -= k * k * k / 6.0 * self.third_along(u);
        }
        amplitude
    }
}

struct Port {
    center: [f64; 3],
    normal: [f64; 3],
    radius: f64,
    moments: Moments,
}

impl Port {
    fn shares_chart(&self, other: &Self) -> bool {
        self.center == other.center && self.normal == other.normal
    }
}

/// Contractions of the pair's difference moments about the center separation.
struct Mutual {
    distance: f64,
    zeroth: f64,
    first: f64,
    axial_second: f64,
    transverse_second: f64,
    axial_third: f64,
    mixed_third: f64,
}

impl Mutual {
    fn new(a: &Port, b: &Port, center_delta: [f64; 3], distance: f64) -> Self {
        let u = center_delta.map(|x| x / distance);
        let (a, b) = (&a.moments, &b.moments);
        let (qa, qb) = (a.flow, b.flow);
        let (a1, b1) = (dot(u, a.first), dot(u, b.first));
        let (amu, bmu) = (a.second_along(u), b.second_along(u));
        let (a2, b2) = (dot(u, amu), dot(u, bmu));
        let (at, bt) = (a.second_trace(), b.second_trace());
        let axial_second = a2 * qb + b2 * qa - 2.0 * a1 * b1;
        let axial_third =
            a.third_along(u) * qb - b.third_along(u) * qa - 3.0 * a2 * b1 + 3.0 * b2 * a1;
        Self {
            distance,
            zeroth: qa * qb,
            first: a1 * qb - b1 * qa,
            axial_second,
            transverse_second: at * qb + bt * qa - 2.0 * dot(a.first, b.first) - axial_second,
            axial_third,
            mixed_third: a.third_trace_along(u) * qb
                - b.third_trace_along(u) * qa
                - at * b1
                - 2.0 * dot(amu, b.first)
                + bt * a1
                + 2.0 * dot(bmu, a.first)
                - axial_third,
        }
    }

    fn regular(&self, k: f64, degree: MomentDegree) -> f64 {
        let distance = self.distance;
        let [d0, d1, d2, d3] = regular_derivatives(k * distance);
        let mut value = d0 * self.zeroth / distance;
        if degree as u8 >= 1 {
            value += d1 * self.first / (distance * distance);
        }
        if degree as u8 >= 2 {
            value +=
                (d2 * self.axial_second + d1 * self.transverse_second) / (2.0 * distance.powi(3));
        }
        if degree as u8 >= 3 {
            value += (d3 * self.axial_third + 3.0 * (d2 - d1) * self.mixed_third)
                / (6.0 * distance.powi(4));
        }
        value
    }
}

/// R^(m+1) times the m-th radial derivative of (cos(kR)-1)/R.
/// Each cosine-series term is proportional to R^(2j-1) before differentiation.
fn regular_derivatives(kr: f64) -> [f64; 4] {
    let squared = kr * kr;
    let mut term = -0.5 * squared;
    let mut derivatives = [0.0; 4];
    for j in 1..=9 {
        let power = f64::from(2 * j - 1);
        let mut differentiated = term;
        for (m, derivative) in derivatives.iter_mut().enumerate() {
            *derivative += differentiated;
            differentiated *= power - m as f64;
        }
        term *= -squared / f64::from((2 * j + 1) * (2 * j + 2));
    }
    derivatives
}

fn cancel(gate: &CancelGate) -> Result<(), HelmholtzError> {
    if gate.is_requested() {
        return Err(HelmholtzError::Cancelled);
    }
    Ok(())
}

fn radial_moments(
    a: &[Sample],
    b: &[Sample],
    delta: [f64; 3],
    diagonal: bool,
    gate: &CancelGate,
) -> Result<[f64; 3], HelmholtzError> {
    let mut sums = [0.0; 3];
    for (index, left) in a.iter().enumerate() {
        cancel(gate)?;
        let right_samples = if diagonal { &b[..index] } else { b };
        let center = core::array::from_fn(|i| left.offset[i] + delta[i]);
        let weight = if diagonal {
            2.0 * left.weight
        } else {
            left.weight
        };
        for right in right_samples {
            let difference = sub(center, right.offset);
            let squared = dot(difference, difference);
            let first = weight * right.weight * squared.sqrt();
            let third = first * squared;
            sums[0] += first;
            sums[1] += third;
            sums[2] += third * squared;
        }
    }
    Ok(sums)
}

fn distributed_regular([first, third, fifth]: [f64; 3], k: f64) -> f64 {
    let squared = k * k;
    squared * (-0.5 * first + squared * (third / 24.0 - squared * fifth / 720.0))
}

struct Pair {
    static_mass: f64,
    reactive: Reactive,
}

struct CalibratedResistance {
    scales: Vec<f64>,
    ports: Vec<usize>,
    tolerance: f64,
    maximum_error: f64,
}

enum Reactive {
    Distributed([f64; 3]),
    Mutual(Mutual),
}

fn matrix_norm_sq(values: &[C64]) -> f64 {
    values.iter().map(|value| value.norm_sq()).sum()
}

fn reference_binding(
    surface: &SpherePanels,
    apertures: &[Aperture],
    medium: Medium,
    angular_refinement: u32,
) -> Result<(u64, Vec<f64>), HelmholtzError> {
    admit_apertures(surface, apertures)?;
    if !(medium.density.is_finite()
        && medium.density > 0.0
        && medium.sound_speed.is_finite()
        && medium.sound_speed > 0.0)
        || angular_refinement > MAX_ANGULAR_REFINEMENT
    {
        return Err(bad(
            "invalid compact radiation medium or angular refinement",
        ));
    }
    let volume_gains: Vec<f64> = apertures
        .iter()
        .map(|port| {
            port.shape
                .iter()
                .zip(surface.areas())
                .map(|(shape, area)| shape * area)
                .sum()
        })
        .collect();
    if volume_gains.iter().any(|gain| !gain.is_finite()) {
        return Err(bad("compact volume gains must be finite"));
    }
    Ok((aperture_declaration(surface, apertures), volume_gains))
}

fn reference_fingerprint(
    geometry: u64,
    medium: Medium,
    volume_gains: &[f64],
    reference: &ApertureImpedance,
    angular_refinement: u32,
    gate: &CancelGate,
) -> Result<u64, HelmholtzError> {
    let n = volume_gains.len();
    let frequencies = reference.rows.iter().map(|row| row.omega);
    let declaration = galerkin_declaration(
        band_declaration(geometry, frequencies, medium),
        angular_refinement,
    );
    if reference.declaration != declaration
        || reference.apertures != n
        || reference.volume_gains.len() != n
        || reference
            .volume_gains
            .iter()
            .zip(volume_gains)
            .any(|(a, b)| a.to_bits() != b.to_bits())
        || reference.rows.is_empty()
        || reference
            .rows
            .windows(2)
            .any(|pair| pair[1].omega <= pair[0].omega)
    {
        return Err(bad(
            "compact reference must match the Galerkin geometry, ports, medium and band",
        ));
    }
    let mut fingerprint = declaration;
    for row in &reference.rows {
        cancel(gate)?;
        if !(row.omega.is_finite() && row.omega > 0.0)
            || row.route != "galerkin"
            || row.impedance.len() != n * n
            || row.impedance.iter().any(|&z| !finite(z))
            || !(row.reciprocity_defect >= 0.0 && row.reciprocity_defect <= 1.0e-10)
            || !row.passivity_margin.is_finite()
            || row.passivity_margin < POWER_FLOOR
        {
            return Err(bad("invalid compact Galerkin reference row"));
        }
        fingerprint = mix(fingerprint, row.reciprocity_defect.to_bits());
        fingerprint = mix(fingerprint, row.passivity_margin.to_bits());
        for value in &row.impedance {
            fingerprint = mix(mix(fingerprint, value.re.to_bits()), value.im.to_bits());
        }
    }
    Ok(fingerprint)
}

/// Check that a Galerkin reference binds the supplied surface, ordered traces,
/// medium and angular refinement. Checks the row shape and stored diagnostics.
/// A consumer admitting an externally stored row can recompute its diagnostics.
///
/// # Errors
/// Refuses incompatible bindings, invalid reference rows and cancellation.
pub fn validate_galerkin_reference_binding(
    surface: &SpherePanels,
    apertures: &[Aperture],
    medium: Medium,
    angular_refinement: u32,
    reference: &ApertureImpedance,
    gate: &CancelGate,
) -> Result<(), HelmholtzError> {
    cancel(gate)?;
    let (geometry, volume_gains) =
        reference_binding(surface, apertures, medium, angular_refinement)?;
    reference_fingerprint(
        geometry,
        medium,
        &volume_gains,
        reference,
        angular_refinement,
        gate,
    )?;
    Ok(())
}

/// Combine disjoint Galerkin reference banks with the same ordered apertures.
///
/// The rows retain their exact impedance and diagnostics. They are sorted by
/// angular frequency, with a declaration for the combined band. This permits
/// compact calibration to reuse solved rows when adding an anchor or a hold-out.
///
/// # Errors
/// Refuses empty inputs, duplicate frequencies, incompatible geometry, medium
/// or angular refinement, invalid reference rows, and cancellation.
pub fn combine_galerkin_references(
    surface: &SpherePanels,
    apertures: &[Aperture],
    medium: Medium,
    angular_refinement: u32,
    references: &[&ApertureImpedance],
    gate: &CancelGate,
) -> Result<ApertureImpedance, HelmholtzError> {
    cancel(gate)?;
    if references.is_empty() {
        return Err(bad("at least one Galerkin reference is required"));
    }
    let (geometry, volume_gains) =
        reference_binding(surface, apertures, medium, angular_refinement)?;
    let mut rows = Vec::new();
    for reference in references {
        reference_fingerprint(
            geometry,
            medium,
            &volume_gains,
            reference,
            angular_refinement,
            gate,
        )?;
        rows.extend(reference.rows.iter());
    }
    rows.sort_unstable_by(|left, right| left.omega.total_cmp(&right.omega));
    if rows.windows(2).any(|pair| pair[0].omega == pair[1].omega) {
        return Err(bad("Galerkin references contain a duplicate frequency"));
    }
    let declaration = galerkin_declaration(
        band_declaration(geometry, rows.iter().map(|row| row.omega), medium),
        angular_refinement,
    );
    let rows = rows
        .into_iter()
        .map(|row| {
            cancel(gate)?;
            Ok(row.clone())
        })
        .collect::<Result<_, HelmholtzError>>()?;
    Ok(ApertureImpedance {
        declaration,
        apertures: apertures.len(),
        volume_gains,
        rows,
    })
}

fn sample_port(
    aperture: &Aperture,
    triangles: &[[[f64; 3]; 3]],
    areas: &[f64],
    flow: f64,
    gate: &CancelGate,
) -> Result<(Port, Vec<Sample>), HelmholtzError> {
    let center = aperture.reference_point;
    let mut radius: f64 = 0.0;
    let mut moments = Moments {
        flow,
        ..Moments::default()
    };
    let mut samples = Vec::new();
    for ((&shape, &area), triangle) in aperture.shape.iter().zip(areas).zip(triangles) {
        if shape == 0.0 {
            continue;
        }
        cancel(gate)?;
        let offsets = triangle.map(|point| sub(point, center));
        for offset in offsets {
            let length = norm(offset);
            if !length.is_finite() {
                return Err(bad("compact support radius is not finite"));
            }
            radius = radius.max(length);
        }
        for (barycentric, weight) in RADON7 {
            let sample = Sample {
                offset: core::array::from_fn(|i| {
                    barycentric[0] * offsets[0][i]
                        + barycentric[1] * offsets[1][i]
                        + barycentric[2] * offsets[2][i]
                }),
                weight: (shape * area) * weight,
            };
            moments.add(sample);
            samples.push(sample);
        }
    }
    Ok((
        Port {
            center,
            normal: aperture.normal,
            radius,
            moments,
        },
        samples,
    ))
}

fn angular_rule() -> Vec<([f64; 3], f64)> {
    const POLAR: usize = 12;
    const AZIMUTH: usize = 2 * POLAR;
    let (nodes, weights) = gauss_legendre(POLAR);
    let mut rule = Vec::with_capacity(POLAR * AZIMUTH);
    for (z, weight) in nodes.into_iter().zip(weights) {
        let radial = det::sqrt(1.0 - z * z);
        for i in 0..AZIMUTH {
            let (sin, cos) = det::sin_cos(TAU * i as f64 / AZIMUTH as f64);
            rule.push((
                [radial * cos, radial * sin, z],
                weight / (2.0 * AZIMUTH as f64),
            ));
        }
    }
    rule
}

/// Reusable traces and static reaction for one ordered port geometry and gas.
pub struct PreparedApertureMultipoles {
    geometry: u64,
    reference_fingerprint: u64,
    medium: Medium,
    volume_gains: Vec<f64>,
    anchors: [f64; 2],
    angular_refinement: u32,
    quadrature_pairs: u64,
    diameter: f64,
    maximum_radius: f64,
    ports: Vec<Port>,
    pairs: Vec<Pair>,
    directions: Vec<([f64; 3], f64)>,
}

impl PreparedApertureMultipoles {
    /// Recover a static reaction from two low-frequency Galerkin rows and
    /// compute signed panel moments. The preparation is independent of the
    /// moment degree and is shared by the held-out fits.
    ///
    /// # Errors
    /// Refuses a mismatched reference, invalid supports or overlapping support
    /// balls on distinct charts, unsuitable anchors, excessive work, or cancellation.
    pub fn prepare(
        surface: &SpherePanels,
        apertures: &[Aperture],
        medium: Medium,
        reference: &ApertureImpedance,
        calibration: Calibration,
        gate: &CancelGate,
    ) -> Result<Self, HelmholtzError> {
        cancel(gate)?;
        let (geometry, volume_gains) =
            reference_binding(surface, apertures, medium, calibration.angular_refinement)?;
        let areas = surface.areas();
        let triangles = surface
            .triangles()
            .ok_or(bad("compact radiation needs retained triangles"))?;
        let reference_fingerprint = reference_fingerprint(
            geometry,
            medium,
            &volume_gains,
            reference,
            calibration.angular_refinement,
            gate,
        )?;
        let [low, high] = calibration.anchor_rows;
        let (Some(low), Some(high)) = (reference.rows.get(low), reference.rows.get(high)) else {
            return Err(bad("compact calibration anchor is outside the reference"));
        };
        let ratio_sq = (low.omega / high.omega).powi(2);
        if !(ratio_sq > 0.0 && ratio_sq <= 0.5) {
            return Err(bad(
                "compact calibration anchors must be ordered and sufficiently separated",
            ));
        }
        let sample_count = apertures
            .iter()
            .try_fold(0_u64, |count, port| {
                let panels =
                    u64::try_from(port.shape.iter().filter(|&&shape| shape != 0.0).count()).ok()?;
                count.checked_add(panels.checked_mul(RADON7.len() as u64)?)
            })
            .ok_or(bad("compact quadrature sample count overflow"))?;
        let quadrature_pairs = sample_count
            .checked_mul(sample_count.saturating_sub(1))
            .ok_or(bad("compact quadrature work estimate overflow"))?
            / 2;
        if quadrature_pairs > calibration.maximum_quadrature_pairs {
            return Err(bad(
                "compact static calibration exceeds the quadrature work allowance",
            ));
        }

        let (ports, samples): (Vec<_>, Vec<_>) = apertures
            .iter()
            .zip(&volume_gains)
            .map(|(aperture, &flow)| sample_port(aperture, triangles, areas, flow, gate))
            .collect::<Result<Vec<_>, _>>()?
            .into_iter()
            .unzip();
        let maximum_radius = ports.iter().map(|port| port.radius).fold(0.0, f64::max);
        let mut diameter = 2.0 * maximum_radius;
        for (a, left) in ports.iter().enumerate() {
            for right in &ports[..a] {
                if left.shares_chart(right) {
                    continue;
                }
                let distance = norm(sub(left.center, right.center));
                let extent = left.radius + right.radius;
                if !(distance.is_finite() && distance > extent) {
                    return Err(bad("compact aperture support balls must be disjoint"));
                }
                diameter = diameter.max(distance + extent);
            }
        }
        let ks = [
            low.omega / medium.sound_speed,
            high.omega / medium.sound_speed,
        ];
        if !(ks[0] > 0.0 && diameter > 0.0 && ks[1] * diameter <= MAX_ANCHOR_KD) {
            return Err(bad(
                "compact calibration anchors exceed the quasistatic kD limit",
            ));
        }

        let n = ports.len();
        let rho_over_4pi = medium.density / (4.0 * PI);
        let mut pairs = Vec::with_capacity(n * (n + 1) / 2);
        for (a, left) in ports.iter().enumerate() {
            for (b, right) in ports[..=a].iter().enumerate() {
                let delta = sub(left.center, right.center);
                let radial = radial_moments(&samples[a], &samples[b], delta, a == b, gate)?;
                let anchor_mass = |row: &ApertureRow, k: f64| {
                    let reactance =
                        0.5 * row.impedance[a * n + b].im + 0.5 * row.impedance[b * n + a].im;
                    -reactance / row.omega - rho_over_4pi * distributed_regular(radial, k)
                };
                // Extrapolate M(omega) to zero through the leading omega^2 term.
                let static_mass = (anchor_mass(low, ks[0]) - ratio_sq * anchor_mass(high, ks[1]))
                    / (1.0 - ratio_sq);
                if !static_mass.is_finite() || radial.iter().any(|value| !value.is_finite()) {
                    return Err(bad("compact static reaction is not finite"));
                }
                let reactive = if left.shares_chart(right) {
                    Reactive::Distributed(radial)
                } else {
                    Reactive::Mutual(Mutual::new(left, right, delta, norm(delta)))
                };
                pairs.push(Pair {
                    static_mass,
                    reactive,
                });
            }
        }
        let mut mass = vec![C64::ZERO; n * n];
        let mut pair_index = 0;
        for a in 0..n {
            for b in 0..=a {
                let value = C64::from_re(pairs[pair_index].static_mass);
                mass[a * n + b] = value;
                mass[b * n + a] = value;
                pair_index += 1;
            }
        }
        checked_diagnostics(&mass, n)?;
        cancel(gate)?;
        Ok(Self {
            geometry,
            reference_fingerprint,
            medium,
            volume_gains,
            anchors: [low.omega, high.omega],
            angular_refinement: calibration.angular_refinement,
            quadrature_pairs,
            diameter,
            maximum_radius,
            ports,
            pairs,
            directions: angular_rule(),
        })
    }

    /// Pair quadrature count incurred when preparing the model.
    #[must_use]
    pub fn quadrature_pairs(&self) -> u64 {
        self.quadrature_pairs
    }

    /// Evaluate one compact candidate inside the geometric limits kD ≤ 1 and
    /// kb ≤ 0.1. Use [`Self::qualify`] before dispatching it as a load.
    ///
    /// # Errors
    /// Refuses invalid or out-of-range frequencies, failed power diagnostics,
    /// and cancellation.
    pub fn estimate(
        &self,
        omega: f64,
        degree: MomentDegree,
        gate: &CancelGate,
    ) -> Result<ApertureRow, HelmholtzError> {
        self.estimate_with_scales(omega, degree, None, gate)
    }

    fn estimate_with_scales(
        &self,
        omega: f64,
        degree: MomentDegree,
        resistance_scales: Option<&[f64]>,
        gate: &CancelGate,
    ) -> Result<ApertureRow, HelmholtzError> {
        cancel(gate)?;
        let k = omega / self.medium.sound_speed;
        if !(k > 0.0 && k * self.diameter <= MAX_KD && k * self.maximum_radius <= MAX_KB) {
            return Err(bad(
                "compact aperture sample exceeds the geometric kb or kD limit",
            ));
        }
        let n = self.ports.len();
        let mut impedance = vec![C64::ZERO; n * n];
        let mut amplitudes = vec![C64::ZERO; n];
        let scale = self.medium.density / (4.0 * PI);
        let phase_origin = self.ports[0].center;
        for &(direction, weight) in &self.directions {
            cancel(gate)?;
            for (amplitude, port) in amplitudes.iter_mut().zip(&self.ports) {
                let phase = k * dot(direction, sub(port.center, phase_origin));
                let (sin, cos) = det::sin_cos(phase);
                *amplitude = C64::new(cos, sin) * port.moments.amplitude(direction, k, degree);
            }
            for a in 0..n {
                for b in 0..=a {
                    impedance[a * n + b].re += weight * (amplitudes[a] * amplitudes[b].conj()).re;
                }
            }
        }
        let mut pair_index = 0;
        for a in 0..n {
            for b in 0..=a {
                let pair = &self.pairs[pair_index];
                let regular = match &pair.reactive {
                    Reactive::Distributed(radial) => distributed_regular(*radial, k),
                    Reactive::Mutual(mutual) => mutual.regular(k, degree),
                };
                let entry = &mut impedance[a * n + b];
                entry.re *= scale * omega * k;
                entry.im = -omega * (pair.static_mass + scale * regular);
                impedance[b * n + a] = *entry;
                pair_index += 1;
            }
        }
        let route = if let Some(scales) = resistance_scales {
            // A positive diagonal congruence preserves the Gram's passivity.
            for (a, &left) in scales.iter().enumerate() {
                for (b, &right) in scales[..=a].iter().enumerate() {
                    let real = (impedance[a * n + b].re * left) * right;
                    impedance[a * n + b].re = real;
                    impedance[b * n + a].re = real;
                }
            }
            "compact-resistance-calibrated"
        } else {
            degree.route()
        };
        let (reciprocity_defect, passivity_margin) = checked_diagnostics(&impedance, n)?;
        Ok(ApertureRow {
            omega,
            impedance,
            route,
            reciprocity_defect,
            passivity_margin,
        })
    }

    /// Bind a degree to particular held-out rows of the same Galerkin reference.
    /// The row indices must be distinct and in increasing frequency order.
    ///
    /// # Errors
    /// Refuses missing, changed, or reused calibration rows, a tolerance above
    /// [`COMPACT_ERROR_LIMIT`], any sample failing the full complex error or
    /// power gate, and cancellation.
    pub fn qualify(
        self,
        reference: &ApertureImpedance,
        rows: &[usize],
        degree: MomentDegree,
        tolerance: f64,
        gate: &CancelGate,
    ) -> Result<QualifiedApertureMultipoles, HelmholtzError> {
        self.qualify_inner(reference, rows, degree, tolerance, None, gate)
    }

    /// Calibrate resolved radiation resistance at the upper static anchor
    /// and check the requested principal block at every held-out frequency.
    ///
    /// Only the resistance is scaled, by a positive diagonal congruence.
    /// Anchor diagonals at or below the resolution floor retain unit scale.
    /// The original complex impedance and power gates also apply.
    ///
    /// # Errors
    /// Refuses an invalid comparison block, an unresolved resistance anchor
    /// for the block, or any held-out resistance error at or above the given
    /// tolerance, in addition to the usual qualification errors.
    pub fn qualify_with_resistance(
        self,
        reference: &ApertureImpedance,
        rows: &[usize],
        degree: MomentDegree,
        tolerance: f64,
        comparison: ResistanceComparison<'_>,
        gate: &CancelGate,
    ) -> Result<QualifiedApertureMultipoles, HelmholtzError> {
        self.qualify_inner(reference, rows, degree, tolerance, Some(comparison), gate)
    }

    fn qualify_inner(
        self,
        reference: &ApertureImpedance,
        rows: &[usize],
        degree: MomentDegree,
        tolerance: f64,
        comparison: Option<ResistanceComparison<'_>>,
        gate: &CancelGate,
    ) -> Result<QualifiedApertureMultipoles, HelmholtzError> {
        cancel(gate)?;
        if reference_fingerprint(
            self.geometry,
            self.medium,
            &self.volume_gains,
            reference,
            self.angular_refinement,
            gate,
        )? != self.reference_fingerprint
        {
            return Err(bad(
                "compact qualification reference changed after calibration",
            ));
        }
        if rows.is_empty()
            || rows.windows(2).any(|pair| pair[0] >= pair[1])
            || !(tolerance > 0.0 && tolerance <= COMPACT_ERROR_LIMIT)
        {
            return Err(bad(
                "compact qualification needs an ordered holdout set and a valid tolerance",
            ));
        }
        let mut resistance = comparison
            .map(|comparison| self.calibrate_resistance(reference, degree, comparison, gate))
            .transpose()?;
        let mut samples = Vec::with_capacity(rows.len());
        for &index in rows {
            let row = reference
                .rows
                .get(index)
                .ok_or(bad("compact holdout is outside the reference"))?;
            if self.anchors.contains(&row.omega) {
                return Err(bad(
                    "compact qualification cannot reuse a calibration frequency",
                ));
            }
            let resistance_scales = resistance.as_ref().map(|fit| fit.scales.as_slice());
            let estimated =
                self.estimate_with_scales(row.omega, degree, resistance_scales, gate)?;
            let relative_error = relative_error(&estimated.impedance, &row.impedance);
            if !(relative_error < tolerance) {
                return Err(bad(
                    "compact aperture sample exceeds the held-out complex error gate",
                ));
            }
            if let Some(fit) = &mut resistance {
                let error = resistance_error(
                    &estimated.impedance,
                    &row.impedance,
                    self.ports.len(),
                    &fit.ports,
                );
                if !(error < fit.tolerance) {
                    return Err(bad(
                        "compact aperture sample exceeds the held-out resistance error gate",
                    ));
                }
                fit.maximum_error = fit.maximum_error.max(error);
            }
            samples.push(QualifiedSample {
                omega: row.omega,
                relative_error,
            });
        }
        Ok(QualifiedApertureMultipoles {
            prepared: self,
            degree,
            tolerance,
            samples,
            resistance,
        })
    }

    fn calibrate_resistance(
        &self,
        reference: &ApertureImpedance,
        degree: MomentDegree,
        comparison: ResistanceComparison<'_>,
        gate: &CancelGate,
    ) -> Result<CalibratedResistance, HelmholtzError> {
        let n = self.ports.len();
        let ports = comparison.ports;
        if ports.last().is_none_or(|&port| port >= n)
            || ports.windows(2).any(|pair| pair[0] >= pair[1])
            || !comparison.relative_tolerance.is_finite()
            || comparison.relative_tolerance <= 0.0
        {
            return Err(bad(
                "compact resistance comparison needs an ordered port set and a positive tolerance",
            ));
        }
        let anchor = reference
            .rows
            .iter()
            .find(|row| row.omega == self.anchors[1])
            .ok_or(bad(
                "compact resistance calibration anchor is outside the reference",
            ))?;
        let estimate = self.estimate(anchor.omega, degree, gate)?;
        let floor = -POWER_FLOOR * det::sqrt(matrix_norm_sq(&anchor.impedance));
        let mut scales = vec![1.0; n];
        let mut resolved = false;
        for (a, scale) in scales.iter_mut().enumerate() {
            let observed = anchor.impedance[a * n + a].re;
            let predicted = estimate.impedance[a * n + a].re;
            if observed > floor && predicted > floor {
                *scale = det::sqrt(observed) / det::sqrt(predicted);
                if !(scale.is_finite() && *scale > 0.0) {
                    return Err(bad("compact resistance scale must be finite and positive"));
                }
                resolved |= ports.binary_search(&a).is_ok();
            }
        }
        if !resolved {
            return Err(bad(
                "compact resistance anchor does not resolve the selected ports",
            ));
        }
        Ok(CalibratedResistance {
            scales,
            ports: ports.to_vec(),
            tolerance: comparison.relative_tolerance,
            maximum_error: 0.0,
        })
    }
}

fn checked_diagnostics(impedance: &[C64], n: usize) -> Result<(f64, f64), HelmholtzError> {
    let squared = matrix_norm_sq(impedance);
    if !(squared.is_finite() && squared > 0.0) {
        return Err(bad(
            "compact aperture matrix must have a finite nonzero norm",
        ));
    }
    let (reciprocity, passivity) = reciprocity_and_passivity(impedance, n);
    if !(reciprocity <= RECIPROCITY_LIMIT && passivity >= POWER_FLOOR) {
        return Err(bad(
            "compact aperture matrix failed reciprocity or passivity",
        ));
    }
    Ok((reciprocity, passivity))
}

fn relative_error(estimated: &[C64], reference: &[C64]) -> f64 {
    let denominator = matrix_norm_sq(reference);
    if !(denominator.is_finite() && denominator > 0.0) {
        return f64::NAN;
    }
    let squared = estimated
        .iter()
        .zip(reference)
        .map(|(&a, &b)| (a - b).norm_sq())
        .sum::<f64>();
    det::sqrt(squared / denominator)
}

fn resistance_error(estimated: &[C64], reference: &[C64], n: usize, ports: &[usize]) -> f64 {
    let mut squared = 0.0;
    let mut denominator = 0.0;
    for &a in ports {
        for &b in ports {
            let index = a * n + b;
            let expected = reference[index].re;
            squared += (estimated[index].re - expected).powi(2);
            denominator += expected * expected;
        }
    }
    if !(denominator.is_finite() && denominator > 0.0) {
        return f64::NAN;
    }
    det::sqrt(squared / denominator)
}

/// A compact model qualified for one geometry, port order, gas and exact set
/// of held-out frequencies.
pub struct QualifiedApertureMultipoles {
    prepared: PreparedApertureMultipoles,
    degree: MomentDegree,
    tolerance: f64,
    samples: Vec<QualifiedSample>,
    resistance: Option<CalibratedResistance>,
}

impl QualifiedApertureMultipoles {
    /// Compared frequencies and their full complex relative errors.
    #[must_use]
    pub fn samples(&self) -> &[QualifiedSample] {
        &self.samples
    }

    /// The selected block and its maximum held-out relative resistance error.
    #[must_use]
    pub fn resistance_comparison(&self) -> Option<(ResistanceComparison<'_>, f64)> {
        self.resistance.as_ref().map(|fit| {
            let comparison = ResistanceComparison {
                ports: &fit.ports,
                relative_tolerance: fit.tolerance,
            };
            (comparison, fit.maximum_error)
        })
    }

    /// Return the ordinary aperture impedance artifact. The whole request
    /// uses Galerkin if its geometry, ordered traces, gas or any frequency is
    /// outside the qualified set. A comparison at an exact frequency supplies
    /// no certificate for the intervening band.
    ///
    /// # Errors
    /// Invalid input, cancellation, a failed compact diagnostic, or a refusal
    /// from the original Galerkin route.
    pub fn bake_or_galerkin(
        &self,
        surface: &SpherePanels,
        apertures: &[Aperture],
        omegas: &[f64],
        medium: Medium,
        budget: Budget,
        gate: &CancelGate,
    ) -> Result<ApertureImpedance, ApertureError> {
        cancel(gate)?;
        let prepared = &self.prepared;
        let geometry = aperture_declaration(surface, apertures);
        if geometry != prepared.geometry
            || medium != prepared.medium
            || apertures.len() != prepared.ports.len()
            || omegas.is_empty()
            || omegas.windows(2).any(|pair| pair[0] >= pair[1])
            || omegas.iter().any(|omega| {
                self.samples
                    .binary_search_by(|sample| sample.omega.total_cmp(omega))
                    .is_err()
            })
        {
            return aperture_impedance(
                surface,
                apertures,
                omegas,
                medium,
                &ApertureRoute::Galerkin { budget },
                gate,
            );
        }
        let mut declaration = band_declaration(geometry, omegas.iter().copied(), medium);
        declaration = mix(declaration, 0x434f_4d50_4143_5401);
        declaration = mix(declaration, prepared.reference_fingerprint);
        declaration = mix(declaration, self.degree as u64);
        declaration = mix(declaration, self.tolerance.to_bits());
        for omega in prepared.anchors {
            declaration = mix(declaration, omega.to_bits());
        }
        if let Some(fit) = &self.resistance {
            declaration = mix(declaration, 0x5245_5349_5354_0001);
            declaration = mix(declaration, fit.tolerance.to_bits());
            declaration = mix(declaration, fit.ports.len() as u64);
            for &port in &fit.ports {
                declaration = mix(declaration, port as u64);
            }
            for &scale in &fit.scales {
                declaration = mix(declaration, scale.to_bits());
            }
        }
        let resistance_scales = self.resistance.as_ref().map(|fit| fit.scales.as_slice());
        let rows = omegas
            .iter()
            .map(|&omega| {
                prepared.estimate_with_scales(omega, self.degree, resistance_scales, gate)
            })
            .collect::<Result<_, _>>()?;
        Ok(ApertureImpedance {
            declaration,
            apertures: prepared.ports.len(),
            volume_gains: prepared.volume_gains.clone(),
            rows,
        })
    }
}

#[cfg(test)]
#[path = "aperture_multipole_tests.rs"]
mod tests;
