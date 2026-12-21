//! Finite-source illumination of closed rigid or admittance scatterers.
//!
//! For exp(-i omega t), a monopole with outward volume velocity Q has
//! `p=-i*omega*rho*Q*exp(ikr)/(4*pi*r)` and
//! `v=Q*exp(ikr)/(4*pi*r)*(1/r-i*k)*r_hat`. The reactive 1/r² velocity
//! is retained: a nearby emitter is not a plane wave aimed at a centroid.
//! A compact force ON the fluid F [N] has `p=-F.grad(G)` and
//! `u=-Hessian(G)F/(i*omega*rho)`. Its pressure contains no extra density;
//! its angular derivative retains velocity even at a pressure-directivity null.
//! A physical stress quadrupole Q [N m] has p=Q:Hessian(G); its analytic
//! third derivatives supply the full particle velocity, including transverse
//! motion at pressure nulls. Source stress, not a squared velocity phasor, is
//! the input. The original body solve supplies the boundary response once.
//! On a stationary wall, `v_total=-Y*p_total`, hence the scattered solve's
//! drive is `-v_incident-Y*p_incident` through the declared boundary owner.
//!
//! The source may be outside any number of admitted closed components.
//! Interior sources, surface-touching sources and singular receivers refuse.
//! This is homogeneous lossless scalar acoustics, not a finite-size radiator,
//! a fluid/solid transmission model or a calibrated anatomical HRTF.

use super::*;
use crate::{ComplexSum, near_field};
use std::f64::consts::PI;

#[path = "helmholtz_incident_traces.rs"]
mod traces;
pub use traces::IncidentTraces;

#[path = "helmholtz_incident_quadrupole.rs"]
mod quadrupole;
pub use quadrupole::StressQuadrupole;

/// Maximum number of coherent point sources in one incident field.
pub const MAX_MONOPOLES: usize = near_field::MAX_RECEIVERS;

/// Maximum total number of coherent plane-wave, volume, force and stress terms.
pub const MAX_INCIDENT_SOURCES: usize = MAX_MONOPOLES;

/// Ideal point emitter in the same stationary medium as the scatterer.
#[derive(Clone, Copy, Debug)]
pub struct Monopole {
    /// Physical source position [m].
    pub position_m: [f64; 3],
    /// Complex outward volume flow [m³/s], with exp(-i omega t).
    pub volume_velocity_m3_s: C64,
}

fn source_separation<K: WaveNumber>(
    k: K,
    point: [f64; 3],
    source: [f64; 3],
    what: &'static str,
) -> Result<([f64; 3], f64), HelmholtzError> {
    let delta = sub(point, source);
    let radius = norm(delta);
    let scale = point
        .into_iter()
        .chain(source)
        .fold(0.0_f64, |m, v| m.max(v.abs()));
    if !radius.is_finite()
        || radius <= 128.0 * f64::EPSILON * scale
        || !finite(k.value().scale(radius))
    {
        return Err(bad(what));
    }
    Ok((delta, radius))
}

/// Nineteen equal shares of a uniform elliptical opening. Supply the two
/// physical semi-axis vectors, including their lengths, in the opening plane.
/// Equal lengths give a disk. The affine map also permits an oblique frame.
///
/// The central cell covers 1/19 of the area. The next 6 and outer 12
/// sectors are sampled at their midpoints in squared radius. The central
/// sample is at the centre, so the second radial moment is approximate.
/// The caller owns the opening geometry and clearance to other surfaces.
#[must_use]
pub fn ellipse_points(centre_m: [f64; 3], axes_m: [[f64; 3]; 2]) -> [[f64; 3]; 19] {
    use core::f64::consts::TAU;
    let mut points = [centre_m; 19];
    for (first, n, radius, start) in [
        (1, 6, (4.0_f64 / 19.0).sqrt(), 0.0),
        (7, 12, (13.0_f64 / 19.0).sqrt(), TAU / 24.0),
    ] {
        for i in 0..n {
            let t = start + TAU * i as f64 / n as f64;
            let (c, s) = (det::cos(t), det::sin(t));
            points[first + i] = core::array::from_fn(|a| {
                centre_m[a] + (axes_m[0][a] * radius) * c + (axes_m[1][a] * radius) * s
            });
        }
    }
    points
}

/// One volume flow split equally among coherent point sources. Its
/// conjugate effort is the mean pressure at those same positions.
#[derive(Clone, Copy, Debug)]
pub struct UniformVolumePort<'a> {
    points_m: &'a [[f64; 3]],
    fraction: f64,
}

impl<'a> UniformVolumePort<'a> {
    /// The points are equal shares of the total flow, in reduction order.
    pub fn new(points_m: &'a [[f64; 3]]) -> Result<Self, HelmholtzError> {
        if points_m.is_empty()
            || points_m
                .iter()
                .flatten()
                .any(|v| !v.is_finite() || v.abs() > 1e9)
        {
            return Err(bad("expected finite, resolved volume source positions"));
        }
        Ok(Self {
            points_m,
            fraction: 1.0 / points_m.len() as f64,
        })
    }

    /// Pressure [Pa] conjugate to total flow [m³/s]. Only use pressure
    /// from other fields, such as a reflected field. The point sources'
    /// singular free-space self pressure has no finite value here.
    pub fn mean_pressure(self, pressure_pa: &[C64]) -> Result<C64, HelmholtzError> {
        if pressure_pa.len() != self.points_m.len() {
            return Err(bad("expected one pressure per volume source"));
        }
        let sum = pressure_pa.iter().fold(C64::ZERO, |a, b| a + *b);
        let mean = sum * C64::from_re(self.fraction);
        if !finite(mean) {
            return Err(bad("nonfinite volume port pressure"));
        }
        Ok(mean)
    }

    /// Scattered normal velocity per unit total flow [1/m²] at the panel
    /// centroids of a rigid wall. Project the negative incident velocity
    /// directly onto each normal, retaining the reactive near field.
    /// The caller admits exterior source locations. This trace alone does
    /// not check enclosure or solve the scattered pressure.
    pub fn rigid_drive(
        self,
        surface: &SpherePanels,
        k: f64,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<Vec<C64>, HelmholtzError> {
        if !k.is_finite() || k <= 0.0 {
            return Err(bad("expected a finite positive wavenumber"));
        }
        let mut drive = Vec::with_capacity(surface.centroids().len());
        for (&x, &n) in surface.centroids().iter().zip(surface.normals()) {
            let mut sum = C64::ZERO;
            for group in self.points_m.chunks(MAX_MONOPOLES) {
                if cancelled() {
                    return Err(HelmholtzError::Cancelled);
                }
                for &point in group {
                    let (d, r) = source_separation(
                        k,
                        x,
                        point,
                        "unresolved volume source at a panel centroid",
                    )?;
                    let cos_n = dot(d, n) / r;
                    let gradient = k.outgoing(r) * k.radial_factor(r);
                    sum = sum + gradient * C64::from_re(cos_n * self.fraction / (4.0 * PI * r));
                }
            }
            if !finite(sum) {
                return Err(bad("nonfinite scattered normal velocity"));
            }
            drive.push(sum);
        }
        Ok(drive)
    }
}

/// Geometry of an infinite rigid image plane. Its normal points into the
/// physical fluid. The reflected scalar acoustic field has even parity.
#[derive(Clone, Copy, Debug)]
pub struct RigidImagePlane {
    point_m: [f64; 3],
    normal: [f64; 3],
}

impl RigidImagePlane {
    /// Bind a finite point on the plane and a unit inward fluid normal.
    ///
    /// # Errors
    /// Refuses nonfinite input and normals whose squared length differs
    /// from one by more than 64 machine epsilons.
    pub fn new(point_m: [f64; 3], normal: [f64; 3]) -> Result<Self, HelmholtzError> {
        let length_squared = normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2];
        if point_m.iter().any(|x| !x.is_finite())
            || !length_squared.is_finite()
            || (length_squared - 1.0).abs() > 64.0 * f64::EPSILON
        {
            return Err(HelmholtzError::BadParameter {
                what: "rigid image plane requires a finite point and a unit normal",
            });
        }
        Ok(Self { point_m, normal })
    }

    /// Signed distance, positive on the physical side, in metres.
    pub fn distance_m(self, p: [f64; 3]) -> f64 {
        (p[0] - self.point_m[0]) * self.normal[0]
            + (p[1] - self.point_m[1]) * self.normal[1]
            + (p[2] - self.point_m[2]) * self.normal[2]
    }

    /// Reflect a point in the plane without changing the coordinate origin.
    pub fn image_point(self, p: [f64; 3]) -> [f64; 3] {
        let d = self.distance_m(p);
        std::array::from_fn(|i| p[i] - 2.0 * d * self.normal[i])
    }

    /// Reflect a panel and reverse the winding so the normal stays outward.
    pub fn image_triangle(self, triangle: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
        let [a, b, c] = triangle.map(|p| self.image_point(p));
        [a, c, b]
    }
}

/// Ideal compact force source in the same stationary fluid as the scatterer.
/// Compactness and the physical origin of the force remain caller obligations.
#[derive(Clone, Copy, Debug)]
pub struct ForceDipole {
    /// Physical source position [m].
    pub position_m: [f64; 3],
    /// Cartesian complex peak force ON the fluid [N], exp(-i omega t).
    /// This is neither force per span nor its time derivative.
    pub force_on_fluid_n: [C64; 3],
}

/// One analytic source term at the common incident frequency. Combining
/// plane waves and nearby emitters retains their complex interference.
#[derive(Clone, Copy, Debug)]
pub enum IncidentSource {
    PlaneWave(PlaneWave),
    Monopole(Monopole),
    ForceDipole(ForceDipole),
    /// Physical symmetric Lighthill stress moment [N m], including its trace.
    StressQuadrupole(StressQuadrupole),
}

/// Coherent incident field. Sources are summed before scattering; their
/// phases and physical source coordinates are not replaced by source power.
#[derive(Clone, Copy)]
pub enum IncidentField<'a> {
    /// Unbounded incident plane wave with pressure amplitude [Pa].
    PlaneWave(PlaneWave),
    /// Coherent finite emitters with individually specified volume flows.
    Monopoles(&'a [Monopole]),
    /// Coherent compact sources with physical Cartesian forces on the fluid.
    ForceDipoles(&'a [ForceDipole]),
    /// A coherent mixture of plane waves and finite-distance emitters.
    Sources(&'a [IncidentSource]),
}

/// Pressure and Euler particle velocity of the unscattered incident field.
#[derive(Clone, Copy, Debug)]
pub struct IncidentSample {
    /// Complex pressure [Pa], exp(-i omega t).
    pub pressure_pa: C64,
    /// Cartesian fluid particle velocity [m/s].
    pub velocity_m_s: [C64; 3],
}

pub(super) fn validate_frequency(k: f64, medium: Medium) -> Result<(), HelmholtzError> {
    let omega_rho = k * medium.sound_speed * medium.density;
    let rho_c = medium.sound_speed * medium.density;
    if !k.is_finite()
        || k <= 0.0
        || !medium.density.is_finite()
        || medium.density <= 0.0
        || !medium.sound_speed.is_finite()
        || medium.sound_speed <= 0.0
        || !omega_rho.is_finite()
        || omega_rho <= 0.0
        || !rho_c.is_finite()
        || rho_c <= 0.0
    {
        return Err(bad(
            "incident field requires finite positive k, density and sound speed",
        ));
    }
    Ok(())
}

impl IncidentField<'_> {
    pub(crate) fn validate(self) -> Result<(), HelmholtzError> {
        match self {
            Self::PlaneWave(plane) => {
                if plane.direction.iter().any(|v| !v.is_finite())
                    || (dot(plane.direction, plane.direction) - 1.0).abs() > 1e-10
                    || !finite(plane.amplitude_pa)
                {
                    return Err(bad(
                        "incident plane wave requires a finite amplitude and unit direction",
                    ));
                }
            }
            Self::Monopoles(sources) => {
                if sources.is_empty()
                    || sources.len() > MAX_MONOPOLES
                    || sources.iter().any(|s| {
                        s.position_m.iter().any(|v| !v.is_finite() || v.abs() > 1e9)
                            || !finite(s.volume_velocity_m3_s)
                    })
                {
                    return Err(bad(
                        "incident monopoles require a nonempty bounded finite source array",
                    ));
                }
            }
            Self::ForceDipoles(sources) => {
                if sources.is_empty()
                    || sources.len() > MAX_INCIDENT_SOURCES
                    || sources.iter().any(|s| {
                        s.position_m.iter().any(|v| !v.is_finite() || v.abs() > 1e9)
                            || s.force_on_fluid_n.iter().any(|&v| !finite(v))
                    })
                {
                    return Err(bad(
                        "incident force dipoles require a nonempty bounded finite source array",
                    ));
                }
            }
            Self::Sources(sources) => {
                if sources.is_empty() || sources.len() > MAX_INCIDENT_SOURCES {
                    return Err(bad("coherent source array must be nonempty and bounded"));
                }
                for source in sources {
                    match source {
                        IncidentSource::PlaneWave(plane) => Self::PlaneWave(*plane).validate()?,
                        IncidentSource::Monopole(source) => {
                            Self::Monopoles(std::slice::from_ref(source)).validate()?;
                        }
                        IncidentSource::ForceDipole(source) => {
                            Self::ForceDipoles(std::slice::from_ref(source)).validate()?;
                        }
                        IncidentSource::StressQuadrupole(source) => source.validate()?,
                    }
                }
            }
        }
        Ok(())
    }

    /// Exact analytic incident pressure and velocity at a nonsingular point.
    /// This evaluates free space; exterior-to-scatterer admission belongs to
    /// `solve_scattering` and its batch form.
    pub fn pressure_velocity_at(
        self,
        k: f64,
        medium: Medium,
        position_m: [f64; 3],
    ) -> Result<IncidentSample, HelmholtzError> {
        validate_frequency(k, medium)?;
        self.validate()?;
        self.sample(k, medium, position_m)
    }

    fn sample(
        self,
        k: f64,
        medium: Medium,
        point: [f64; 3],
    ) -> Result<IncidentSample, HelmholtzError> {
        self.sample_wave(
            k,
            k * medium.sound_speed * medium.density,
            Some(medium.density * medium.sound_speed),
            point,
            &mut || false,
        )
    }

    /// The same analytic source engine on the original WaveNumber seam.
    /// Momentum uses the caller's physical rho*omega, independently of k.
    /// The optional real impedance preserves the lossless plane-wave operation
    /// graph; dispersive media use k/(rho*omega) instead.
    pub(crate) fn sample_wave<K: WaveNumber>(
        self,
        k: K,
        omega_rho: f64,
        lossless_impedance: Option<f64>,
        point: [f64; 3],
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<IncidentSample, HelmholtzError> {
        if cancelled() {
            return Err(HelmholtzError::Cancelled);
        }
        if point.iter().any(|v| !v.is_finite() || v.abs() > 1e9) {
            return Err(bad(
                "incident receiver must have finite resolved coordinates",
            ));
        }
        let mut out = IncidentSample {
            pressure_pa: C64::ZERO,
            velocity_m_s: [C64::ZERO; 3],
        };
        match self {
            Self::PlaneWave(plane) => {
                let distance = dot(plane.direction, point);
                if !finite(k.value().scale(distance)) {
                    return Err(bad("incident plane-wave phase overflow"));
                }
                out.pressure_pa = plane.amplitude_pa * k.outgoing(distance);
                out.velocity_m_s = plane.direction.map(|d| match lossless_impedance {
                    Some(rho_c) => out.pressure_pa.scale(d / rho_c),
                    None => (out.pressure_pa * k.value()).scale(d / omega_rho),
                });
            }
            Self::Monopoles(sources) => {
                let mut pressure = ComplexSum::default();
                let mut velocity = [ComplexSum::default(); 3];
                for source in sources {
                    if cancelled() {
                        return Err(HelmholtzError::Cancelled);
                    }
                    let (delta, radius) = source_separation(
                        k,
                        point,
                        source.position_m,
                        "monopole receiver coincides with its source or is unresolved",
                    )?;
                    let flow_green = source.volume_velocity_m3_s
                        * k.outgoing(radius).scale(1.0 / (4.0 * PI * radius));
                    pressure.add(flow_green * C64::new(0.0, -omega_rho));
                    let radial = flow_green * -k.radial_factor(radius);
                    for (component, distance) in velocity.iter_mut().zip(delta) {
                        component.add(radial.scale(distance / radius));
                    }
                }
                out.pressure_pa = pressure.finish();
                out.velocity_m_s = velocity.map(ComplexSum::finish);
            }
            Self::ForceDipoles(sources) => {
                let inverse_momentum = C64::new(0.0, -1.0 / omega_rho);
                let mut pressure = ComplexSum::default();
                let mut velocity = [ComplexSum::default(); 3];
                for source in sources {
                    if cancelled() {
                        return Err(HelmholtzError::Cancelled);
                    }
                    let (delta, radius) = source_separation(
                        k,
                        point,
                        source.position_m,
                        "force-dipole receiver coincides with its source or is unresolved",
                    )?;
                    let (_, gp, gpp) = green_radial_derivatives(k, radius);
                    let direction = delta.map(|d| d / radius);
                    let mut radial_force = ComplexSum::default();
                    for (force, direction) in source.force_on_fluid_n.iter().zip(direction) {
                        radial_force.add(force.scale(direction));
                    }
                    let radial_force = radial_force.finish();
                    pressure.add(-gp * radial_force);
                    // -H(G)F = -G'' n(n.F) - G'/r [F - n(n.F)].
                    // The second term is essential at a dipole pressure null.
                    for (axis, component) in velocity.iter_mut().enumerate() {
                        let axial = radial_force.scale(direction[axis]);
                        let gradient = -gpp * axial
                            - gp.scale(1.0 / radius) * (source.force_on_fluid_n[axis] - axial);
                        component.add(gradient * inverse_momentum);
                    }
                }
                out.pressure_pa = pressure.finish();
                out.velocity_m_s = velocity.map(ComplexSum::finish);
            }
            Self::Sources(sources) => {
                let mut pressure = ComplexSum::default();
                let mut velocity = [ComplexSum::default(); 3];
                for source in sources {
                    let sample = match source {
                        IncidentSource::PlaneWave(plane) => Self::PlaneWave(*plane)
                            .sample_wave(k, omega_rho, lossless_impedance, point, cancelled)?,
                        IncidentSource::Monopole(source) => Self::Monopoles(std::slice::from_ref(source))
                            .sample_wave(k, omega_rho, lossless_impedance, point, cancelled)?,
                        IncidentSource::ForceDipole(source) => Self::ForceDipoles(std::slice::from_ref(source))
                            .sample_wave(k, omega_rho, lossless_impedance, point, cancelled)?,
                        IncidentSource::StressQuadrupole(source) => {
                            if cancelled() {
                                return Err(HelmholtzError::Cancelled);
                            }
                            source.sample_wave(k, omega_rho, point)?
                        }
                    };
                    pressure.add(sample.pressure_pa);
                    for (component, value) in velocity.iter_mut().zip(sample.velocity_m_s) {
                        component.add(value);
                    }
                }
                out.pressure_pa = pressure.finish();
                out.velocity_m_s = velocity.map(ComplexSum::finish);
            }
        }
        if !finite(out.pressure_pa) || out.velocity_m_s.iter().any(|v| !finite(*v)) {
            return Err(bad("incident pressure or velocity overflow"));
        }
        Ok(out)
    }

    pub(crate) fn source_count(self) -> usize {
        match self {
            Self::PlaneWave(_) => 1,
            Self::Monopoles(sources) => sources.len(),
            Self::ForceDipoles(sources) => sources.len(),
            Self::Sources(sources) => sources.len(),
        }
    }

    /// Only finite source positions need body-interior/clearance admission.
    pub(crate) fn source_positions(self) -> Vec<[f64; 3]> {
        match self {
            Self::PlaneWave(_) => Vec::new(),
            Self::Monopoles(sources) => sources.iter().map(|s| s.position_m).collect(),
            Self::ForceDipoles(sources) => sources.iter().map(|s| s.position_m).collect(),
            Self::Sources(sources) => sources
                .iter()
                .filter_map(|s| match s {
                    IncidentSource::Monopole(s) => Some(s.position_m),
                    IncidentSource::ForceDipole(s) => Some(s.position_m),
                    IncidentSource::StressQuadrupole(s) => Some(s.position_m),
                    IncidentSource::PlaneWave(_) => None,
                })
                .collect(),
        }
    }

    fn boundary_drive(
        self,
        surface: &SpherePanels,
        k: f64,
        medium: Medium,
        law: Admittance<'_>,
        minimum_source_clearance_m: f64,
    ) -> Result<(Vec<C64>, Vec<C64>, Vec<C64>), HelmholtzError> {
        self.validate()?;
        if !minimum_source_clearance_m.is_finite() || minimum_source_clearance_m <= 0.0 {
            return Err(bad("incident source clearance must be positive and finite"));
        }
        if let Self::PlaneWave(plane) = self {
            // Preserve the established plane-wave arithmetic and regression bits.
            let (pressure, drive) = scattering_drive(surface, k, medium, law, plane)?;
            let velocity = plane_wave_normal_velocity(surface, medium, plane, &pressure);
            return Ok((pressure, velocity, drive));
        }
        let traces =
            IncidentTraces::from_field(surface, k, medium, self, minimum_source_clearance_m)?;
        let drive = traces.drive(law)?;
        let (pressure, velocity) = traces.into_boundary_traces();
        Ok((pressure, velocity, drive))
    }
}

/// Exact coherent free-space pressure and velocity of the declared sources.
/// Body-source clearance is admitted by [`IncidentTraces::from_sources`].
pub fn sample_incident_sources(
    k: f64,
    medium: Medium,
    sources: &[IncidentSource],
    point_m: [f64; 3],
) -> Result<IncidentSample, HelmholtzError> {
    IncidentField::Sources(sources).pressure_velocity_at(k, medium, point_m)
}

/// One solved scattering problem with its immutable incident-source and body
/// identity. The outgoing scattered trace is kept separate from total pressure.
pub struct ScatteredField<'s, 'i> {
    surface: &'s SpherePanels,
    incident: IncidentField<'i>,
    solution: ScatteringSolution,
}

impl ScatteredField<'_, '_> {
    /// Original outgoing boundary solution and total-wall absorption.
    pub fn solution(&self) -> &ScatteringSolution {
        &self.solution
    }

    /// Physical incident+diffracted pressure at finite exterior receivers.
    /// Quadrature estimates cover the scattered representation only, not its
    /// spatial discretization or the ideal point-source model.
    pub fn total_pressure_at(
        &self,
        points_m: &[[f64; 3]],
        minimum_receiver_clearance_m: f64,
        options: near_field::Options,
    ) -> Result<near_field::Observation, HelmholtzError> {
        let trace = &self.solution.scattered;
        if points_m.is_empty() || points_m.len() > near_field::MAX_RECEIVERS {
            return Err(bad(
                "total receiver array exceeds the near-field cardinality limit",
            ));
        }
        // Refuse source collisions before the more expensive BEM quadrature.
        let incident: Vec<_> = points_m
            .iter()
            .map(|&x| self.incident.sample(trace.k, trace.medium, x))
            .collect::<Result<_, _>>()?;
        let geometry =
            near_field::Geometry::new(self.surface, points_m, minimum_receiver_clearance_m)?;
        let mut observation = geometry
            .prepare(trace.k, trace.medium, options)?
            .evaluate(trace)?;
        for (p, source) in observation.pressure.iter_mut().zip(incident) {
            *p = *p + source.pressure_pa;
            if !finite(*p) {
                return Err(bad("total scattering receiver pressure overflow"));
            }
        }
        Ok(observation)
    }

    /// Co-located total pressure [Pa] and particle velocity [m/s]. The same
    /// adaptive Green quadrature resolves pressure and all three derivatives;
    /// the exact coherent incident field is added to both quantities.
    ///
    /// Returned discrepancies cover only the scattered-field quadrature.
    /// They do not bound spatial discretization, incident-source error or
    /// floating-point cancellation between incident and scattered waves.
    pub fn total_pressure_velocity_at(
        &self,
        points_m: &[[f64; 3]],
        minimum_receiver_clearance_m: f64,
        options: near_field::Options,
    ) -> Result<near_field::VectorObservation, HelmholtzError> {
        let trace = &self.solution.scattered;
        if points_m.is_empty() || points_m.len() > near_field::MAX_RECEIVERS {
            return Err(bad(
                "total vector receiver array exceeds the near-field cardinality limit",
            ));
        }
        let incident: Vec<_> = points_m
            .iter()
            .map(|&point| self.incident.sample(trace.k, trace.medium, point))
            .collect::<Result<_, _>>()?;
        let geometry =
            near_field::Geometry::new(self.surface, points_m, minimum_receiver_clearance_m)?;
        let mut observation = geometry
            .prepare_velocity(trace.k, trace.medium, options)?
            .evaluate_velocity(trace)?;
        for ((pressure, velocity), source) in observation
            .scalar
            .pressure
            .iter_mut()
            .zip(&mut observation.particle_velocity_m_s)
            .zip(incident)
        {
            *pressure = *pressure + source.pressure_pa;
            for (value, direct) in velocity.iter_mut().zip(source.velocity_m_s) {
                *value = *value + direct;
            }
            if !finite(*pressure) || velocity.iter().any(|&value| !finite(value)) {
                return Err(bad(
                    "total scattering receiver pressure or velocity overflow",
                ));
            }
        }
        Ok(observation)
    }

    /// Ideal first-order microphones observing the total diffracted field.
    /// Each receiver declares its own pressure fraction and front axis.
    /// The existing pressure/velocity projection retains reactive proximity
    /// response and wave interference; it assumes no plane-wave relation
    /// between local pressure and velocity.
    ///
    /// Outputs and propagated quadrature discrepancies are Pa-equivalent.
    /// There is no diaphragm, calibration or probe-backreaction model.
    pub fn total_first_order_at(
        &self,
        points_m: &[[f64; 3]],
        receivers: &[near_field::FirstOrder],
        minimum_receiver_clearance_m: f64,
        options: near_field::Options,
    ) -> Result<near_field::Observation, HelmholtzError> {
        if receivers.len() != points_m.len() {
            return Err(HelmholtzError::ShapeMismatch {
                what: "one first-order microphone law per receiver point",
            });
        }
        if receivers
            .iter()
            .all(|receiver| receiver.pressure_fraction() == 1.0)
        {
            // Omnidirectional arrays need no derivative rows and retain the
            // original pressure-only quadrature and arithmetic exactly.
            return self.total_pressure_at(points_m, minimum_receiver_clearance_m, options);
        }
        let field =
            self.total_pressure_velocity_at(points_m, minimum_receiver_clearance_m, options)?;
        let medium = self.solution.scattered.medium;
        let rho_c = medium.density * medium.sound_speed;
        let mut observation = field.scalar;
        for (index, &receiver) in receivers.iter().enumerate() {
            observation.pressure[index] = receiver.observe(
                observation.pressure[index],
                field.particle_velocity_m_s[index],
                medium,
            )?;
            let alpha = receiver.pressure_fraction();
            let axial_error: f64 = receiver
                .front_axis()
                .iter()
                .zip(field.quadrature_error_estimate_m_s[index])
                .map(|(axis, error)| axis.abs() * error)
                .sum();
            let error = alpha * observation.quadrature_error_estimate_pa[index]
                + (1.0 - alpha) * rho_c * axial_error;
            if !error.is_finite() {
                return Err(bad("total first-order receiver discrepancy overflow"));
            }
            observation.quadrature_error_estimate_pa[index] = error;
        }
        Ok(observation)
    }

    /// Outgoing incident+scattered amplitude F [Pa*m], with p~F exp(ikr)/r.
    /// A plane wave has no outgoing 1/r total far field and is refused here.
    pub fn total_far_field(&self, direction: [f64; 3]) -> Result<C64, HelmholtzError> {
        if matches!(self.incident, IncidentField::PlaneWave(_))
            || matches!(self.incident, IncidentField::Sources(sources)
                if sources.iter().any(|s| matches!(s, IncidentSource::PlaneWave(_))))
        {
            return Err(bad(
                "a plane wave has no outgoing total far-field amplitude",
            ));
        }
        if direction.iter().any(|v| !v.is_finite()) || (norm(direction) - 1.0).abs() > 1e-10 {
            return Err(bad("total far field requires a unit direction"));
        }
        // Use the same canonical direction for direct and boundary phases.
        let direction = crate::helmholtz::far_field_unit_direction(direction);
        let trace = &self.solution.scattered;
        let mut sum = ComplexSum::default();
        sum.add(far_field_integrated(self.surface, trace, trace.medium, &[direction])[0]);
        let factor = C64::new(
            0.0,
            -trace.k * trace.medium.sound_speed * trace.medium.density / (4.0 * PI),
        );
        let mut add_source = |source: IncidentSource| {
            let (position, amplitude) = match source {
                IncidentSource::Monopole(source) => {
                    (source.position_m, factor * source.volume_velocity_m3_s)
                }
                IncidentSource::ForceDipole(source) => {
                    let mut axial = ComplexSum::default();
                    for (force, direction) in source.force_on_fluid_n.iter().zip(direction) {
                        axial.add(force.scale(direction));
                    }
                    (
                        source.position_m,
                        C64::new(0.0, -trace.k / (4.0 * PI)) * axial.finish(),
                    )
                }
                IncidentSource::StressQuadrupole(source) => {
                    (source.position_m, source.far_field_unphased(trace.k, direction))
                }
                IncidentSource::PlaneWave(_) => unreachable!("plane waves refused above"),
            };
            sum.add(amplitude * expik(-trace.k * dot(direction, position)));
        };
        match self.incident {
            IncidentField::Monopoles(sources) => sources
                .iter()
                .for_each(|&source| add_source(IncidentSource::Monopole(source))),
            IncidentField::ForceDipoles(sources) => sources
                .iter()
                .for_each(|&source| add_source(IncidentSource::ForceDipole(source))),
            IncidentField::Sources(sources) => {
                for &source in sources {
                    add_source(source);
                }
            }
            IncidentField::PlaneWave(_) => unreachable!("plane waves refused above"),
        }
        let value = sum.finish();
        if !finite(value) {
            return Err(bad("total far-field amplitude overflow"));
        }
        Ok(value)
    }
}

/// Solve exact finite-source illumination through the existing dense Robin
/// owner. The body may include disconnected scatterers; their interaction is
/// retained by one combined boundary solve, not by independent shadow factors.
pub fn solve_scattering<'s, 'i>(
    surface: &'s SpherePanels,
    k: f64,
    medium: Medium,
    law: Admittance<'_>,
    incident: IncidentField<'i>,
    minimum_source_clearance_m: f64,
    formulation: Formulation,
) -> Result<ScatteredField<'s, 'i>, HelmholtzError> {
    Ok(solve_scattering_batch(
        surface,
        k,
        medium,
        law,
        &[incident],
        minimum_source_clearance_m,
        formulation,
    )?
    .remove(0))
}

impl<'s> PreparedBoundary<'s> {
    /// Scatter a new analytic field using this existing factorization, while
    /// retaining its source identity for coherent finite receiver observations.
    pub fn scatter_field<'i>(
        &self,
        incident: IncidentField<'i>,
        minimum_source_clearance_m: f64,
    ) -> Result<ScatteredField<'s, 'i>, HelmholtzError> {
        let (pressure, velocity, drive) = incident.boundary_drive(
            self.surface,
            self.k,
            self.medium,
            self.law,
            minimum_source_clearance_m,
        )?;
        let solution = self.solve(&drive)?;
        Ok(ScatteredField {
            surface: self.surface,
            incident,
            solution: finish_scattering(self.surface, solution, pressure, velocity, self.law)?,
        })
    }
}

/// Finite-source or mixed illumination through the existing FMM/GMRES owner.
/// Source admission supports its original surface range; finite receivers
/// retain their independent dense observer cap. The original convergence,
/// cancellation and work receipts remain authoritative.
#[allow(clippy::too_many_arguments)]
pub fn solve_scattering_iterative<'s, 'i>(
    surface: &'s SpherePanels,
    k: f64,
    medium: Medium,
    law: Admittance<'_>,
    incident: IncidentField<'i>,
    minimum_source_clearance_m: f64,
    formulation: Formulation,
    options: &IterativeOptions,
    gate: &CancelGate,
) -> Result<
    (
        ScatteredField<'s, 'i>,
        fs_solver::krylov::SolveReport,
        ResourceReceipt,
    ),
    IterativeError,
> {
    if gate.is_requested() {
        return Err(IterativeError::Cancelled { matvecs: 0 });
    }
    law.validate(surface.areas().len())?;
    let traces = IncidentTraces::from_field_controlled(
        surface,
        k,
        medium,
        incident,
        minimum_source_clearance_m,
        Some(gate),
    )?;
    let (solution, report, receipt) =
        solve_incident_bc_iterative(surface, k, medium, law, &traces, formulation, options, gate)?;
    if gate.is_requested() {
        return Err(IterativeError::Cancelled {
            matvecs: receipt.matvecs,
        });
    }
    Ok((
        ScatteredField {
            surface,
            incident,
            solution,
        },
        report,
        receipt,
    ))
}

/// Independent incident fields through one boundary assembly and LU. Source
/// admission precedes assembly; all RHS pass the original boundary work checks.
/// Dense assembly/LU inherit the original owner's cancellation limitation.
pub fn solve_scattering_batch<'s, 'i>(
    surface: &'s SpherePanels,
    k: f64,
    medium: Medium,
    law: Admittance<'_>,
    incidents: &[IncidentField<'i>],
    minimum_source_clearance_m: f64,
    formulation: Formulation,
) -> Result<Vec<ScatteredField<'s, 'i>>, HelmholtzError> {
    validate_frequency(k, medium)?;
    if incidents.is_empty() || incidents.len() > MAX_RADIATION_FIELDS_PER_BATCH {
        return Err(bad(
            "incident field batch must be nonempty and within the radiation batch cap",
        ));
    }
    admit_resolution(surface, k)?;
    validate_closed(surface)?;
    law.validate(surface.areas().len())?;
    let traces: Vec<_> = incidents
        .iter()
        .map(|&field| field.boundary_drive(surface, k, medium, law, minimum_source_clearance_m))
        .collect::<Result<_, _>>()?;
    let drives: Vec<_> = traces.iter().map(|(_, _, v)| v.as_slice()).collect();
    let solved = solve_radiation_bc_batch(surface, k, medium, &drives, law, formulation)?;
    solved
        .into_iter()
        .zip(traces)
        .zip(incidents)
        .map(|((solution, (p, v, _)), &incident)| {
            Ok(ScatteredField {
                surface,
                incident,
                solution: finish_scattering(surface, solution, p, v, law)?,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g1_vent_drive_cancels_the_incident_normal_field_and_returns_mean_pressure() {
        // An elliptical transducer in the yz plane, facing a rigid vessel.
        let centre = [0.6, 0.05, -0.07];
        let points = ellipse_points(centre, [[0., 0.08, 0.], [0., 0., 0.04]]);
        let port = UniformVolumePort::new(&points).unwrap();
        let surface = SpherePanels::icosphere(0.5, 1).unwrap();
        let flow = C64::new(0.3, -0.2);
        let sources = points.map(|position_m| Monopole {
            position_m,
            volume_velocity_m3_s: flow.scale(1. / 19.),
        });
        let incident = IncidentField::Monopoles(&sources);
        for k in [0.02, 12.] {
            let drive = port.rigid_drive(&surface, k, || false).unwrap();
            assert_eq!(drive.len(), 80);
            for (i, v) in drive.iter().enumerate() {
                let sample = incident
                    .pressure_velocity_at(k, Medium::air(), surface.centroids()[i])
                    .unwrap();
                let flux = (0..3).fold(C64::ZERO, |q, a| {
                    q + sample.velocity_m_s[a].scale(surface.normals()[i][a])
                });
                assert!((flux + *v * flow).abs() < 2e-14 * (1.0 + flux.abs()));
            }
        }
        // Linear pressure on a uniform opening averages to its centre value.
        let field = |x: [f64; 3]| C64::new(3. * x[1] + x[0], 2. - 8. * x[2]);
        let mean = port.mean_pressure(&points.map(field)).unwrap();
        assert!((mean - field(centre)).abs() < 2e-15);
        let work = points
            .iter()
            .map(|&p| (field(p) * flow.conj()).re / 19.)
            .sum::<f64>();
        assert!((work - (mean * flow.conj()).re).abs() < 1e-15);
        assert!(port.mean_pressure(&[C64::ZERO]).is_err());
        assert!(matches!(
            port.rigid_drive(&surface, 1., || true),
            Err(HelmholtzError::Cancelled)
        ));
        let singular = UniformVolumePort::new(&surface.centroids()[..1]).unwrap();
        assert!(singular.rigid_drive(&surface, 1., || false).is_err());
    }

    #[test]
    fn image_floor_matches_closed_form() {
        let floor = RigidImagePlane::new([0.0, 0.0, -0.25], [0.0, 0.0, 1.0]).unwrap();
        let real = source([0.04, -0.07, 0.5]);
        let image = Monopole {
            position_m: floor.image_point(real.position_m),
            ..real
        };
        let medium = Medium::air();
        let k = 12.0;
        let pair = [real, image];
        let field = IncidentField::Monopoles(&pair);
        for point in [[0.12, 0.08, 0.45], [-0.17, 0.21, -0.25]] {
            let green = |source_z: f64| {
                let r = ((point[0] - 0.04_f64).powi(2)
                    + (point[1] + 0.07_f64).powi(2)
                    + (point[2] - source_z).powi(2))
                .sqrt();
                let (sin, cos) = fs_math::det::sin_cos(k * r);
                C64::new(cos, sin).scale(1.0 / (4.0 * PI * r))
            };
            let exact = (green(0.5) + green(-1.0))
                * real.volume_velocity_m3_s
                * C64::new(0.0, -k * medium.sound_speed * medium.density);
            let got = field.pressure_velocity_at(k, medium, point).unwrap();
            assert!((got.pressure_pa - exact).abs() / exact.abs() <= 1e-6);
            if point[2] == -0.25 {
                let velocity_scale = exact.abs() / (medium.density * medium.sound_speed);
                assert!(got.velocity_m_s[2].abs() / velocity_scale <= 1e-6);
            }
        }

        let triangle = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let mesh = SpherePanels::from_triangles(vec![triangle, floor.image_triangle(triangle)])
            .unwrap();
        assert_eq!(mesh.normals(), &[[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]]);
        let tilted = RigidImagePlane::new([1.0, 0.0, 0.0], [0.6, 0.0, 0.8]).unwrap();
        assert!((tilted.distance_m(tilted.image_point([1.3, 0.1, 0.4])) + 0.5).abs() < 1e-14);
        assert!(RigidImagePlane::new([0.0; 3], [0.0, 0.0, 2.0]).is_err());
    }

    fn source(position_m: [f64; 3]) -> Monopole {
        Monopole {
            position_m,
            volume_velocity_m3_s: C64::new(1e-4, -3e-5),
        }
    }

    fn same_bits(a: &[C64], b: &[C64]) {
        assert_eq!(a.len(), b.len());
        for (a, b) in a.iter().zip(b) {
            assert_eq!(a.re.to_bits(), b.re.to_bits());
            assert_eq!(a.im.to_bits(), b.im.to_bits());
        }
    }

    /// G0: the exact spherical field obeys Euler's equation, and its static
    /// volume flux has the declared positive outward sign. Omitting 1/(kr)
    /// in the velocity or borrowing the opposite phasor convention fails.
    #[test]
    fn monopole_keeps_reactive_velocity_and_outward_volume_flux() {
        let medium = Medium::air();
        let sources = [source([0.1, -0.2, 0.3])];
        let incident = IncidentField::Monopoles(&sources);
        let point = [0.7, 0.4, 0.6];
        let k = 3.0;
        let sample = incident.pressure_velocity_at(k, medium, point).unwrap();
        for axis in 0..3 {
            let mut plus = point;
            let mut minus = point;
            plus[axis] += 1e-6;
            minus[axis] -= 1e-6;
            let gradient = (incident
                .pressure_velocity_at(k, medium, plus)
                .unwrap()
                .pressure_pa
                - incident
                    .pressure_velocity_at(k, medium, minus)
                    .unwrap()
                    .pressure_pa)
                .scale(0.5e6);
            let momentum =
                sample.velocity_m_s[axis] * C64::new(0.0, k * medium.sound_speed * medium.density);
            assert!((gradient - momentum).abs() < 2e-9 * gradient.abs());
        }
        let radius = 0.02;
        let low = incident
            .pressure_velocity_at(1e-6, medium, [0.1 + radius, -0.2, 0.3])
            .unwrap();
        let flux =
            low.velocity_m_s[0].scale(4.0 * PI * radius * radius) / sources[0].volume_velocity_m3_s;
        assert!((flux - C64::ONE).abs() < 2e-14, "outward flux: {flux:?}");
        let pressure_over_flow = low.pressure_pa / sources[0].volume_velocity_m3_s;
        assert!(pressure_over_flow.im < 0.0);
    }

    /// G1/G3: total velocity and directional microphone response agree with
    /// an independent physical displacement of the total pressure receiver.
    /// The incident mixture contains both spherical and plane-wave phases.
    #[test]
    fn total_vector_and_first_order_receivers_follow_pressure_gradient() {
        let surface = SpherePanels::icosphere(0.025, 0).unwrap();
        let medium = Medium::air();
        let omega = 2.0 * PI * 700.0;
        let k = omega / medium.sound_speed;
        let point_source = source([0.02, 0.01, 0.09]);
        let sources = [
            IncidentSource::Monopole(point_source),
            IncidentSource::PlaneWave(PlaneWave {
                direction: [0.0, 0.0, -1.0],
                amplitude_pa: C64::new(0.2, 0.1),
            }),
        ];
        let incident = IncidentField::Sources(&sources);
        let field = solve_scattering(
            &surface,
            k,
            medium,
            Admittance::Rigid,
            incident,
            1e-3,
            Formulation::BurtonMiller,
        )
        .unwrap();
        let point = [-0.03, 0.02, -0.08];
        let options = near_field::Options {
            relative_tolerance: 1e-9,
            ..near_field::Options::default()
        };
        let vector = field
            .total_pressure_velocity_at(&[point], 1e-3, options)
            .unwrap();
        let h = 2e-6;
        let mut displaced = vec![point];
        for axis in 0..3 {
            let mut plus = point;
            let mut minus = point;
            plus[axis] += h;
            minus[axis] -= h;
            displaced.extend([plus, minus]);
        }
        let pressure = field
            .total_pressure_at(&displaced, 1e-3, options)
            .unwrap()
            .pressure;
        let momentum = C64::new(0.0, omega * medium.density);
        let gradient: [C64; 3] = std::array::from_fn(|axis| {
            (pressure[1 + 2 * axis] - pressure[2 + 2 * axis]).scale(0.5 / h)
        });
        assert!((vector.scalar.pressure[0] - pressure[0]).abs() < 2e-8 * pressure[0].abs());
        for axis in 0..3 {
            assert!(
                (momentum * vector.particle_velocity_m_s[0][axis] - gradient[axis]).abs()
                    < 5e-5 * gradient[axis].abs(),
                "Euler pressure-gradient relation failed on axis {axis}"
            );
        }
        let direct = incident.pressure_velocity_at(k, medium, point).unwrap();
        let scattered_velocity: f64 = (0..3)
            .map(|axis| {
                (vector.particle_velocity_m_s[0][axis] - direct.velocity_m_s[axis]).norm_sq()
            })
            .sum();
        assert!(
            scattered_velocity
                > 1e-8 * direct.velocity_m_s.iter().map(|v| v.norm_sq()).sum::<f64>(),
            "the obstacle must alter the total vector field"
        );

        let microphones = [1.0, 0.5, 0.0]
            .map(|alpha| near_field::FirstOrder::new(alpha, [0.0, 0.0, 1.0]).unwrap());
        let omni = field
            .total_first_order_at(
                &[point],
                &[near_field::FirstOrder::default()],
                1e-3,
                options,
            )
            .unwrap();
        same_bits(&omni.pressure, &pressure[..1]);
        let observed = field
            .total_first_order_at(&[point; 3], &microphones, 1e-3, options)
            .unwrap();
        for (index, alpha) in [1.0, 0.5, 0.0].into_iter().enumerate() {
            let expected = pressure[0].scale(alpha)
                - (gradient[2] / momentum)
                    .scale((1.0 - alpha) * medium.density * medium.sound_speed);
            assert!(
                (observed.pressure[index] - expected).abs() < 5e-5 * expected.abs(),
                "total microphone response must use actual local velocity"
            );
            assert!(observed.quadrature_error_estimate_pa[index].is_finite());
            assert!(observed.quadrature_error_estimate_pa[index] >= 0.0);
        }
        assert!(
            field
                .total_pressure_velocity_at(&[point_source.position_m], 1e-3, options)
                .is_err()
        );
        assert!(
            field
                .total_pressure_velocity_at(
                    &vec![point; near_field::MAX_RECEIVERS + 1],
                    1e-3,
                    options,
                )
                .is_err()
        );
        assert!(matches!(
            field.total_first_order_at(&[point], &[], 1e-3, options),
            Err(HelmholtzError::ShapeMismatch { .. })
        ));
    }

    #[test]
    fn finite_sources_refuse_interior_surface_and_singular_receiver() {
        let surface = SpherePanels::icosphere(1.0, 0).unwrap();
        let medium = Medium::air();
        for position in [[0.0; 3], surface.centroids()[0]] {
            let sources = [source(position)];
            assert!(
                solve_scattering(
                    &surface,
                    0.6,
                    medium,
                    Admittance::Rigid,
                    IncidentField::Monopoles(&sources),
                    0.01,
                    Formulation::BurtonMiller
                )
                .is_err()
            );
        }
        let sources = [source([0.0, 0.0, 3.0])];
        let field = solve_scattering(
            &surface,
            0.6,
            medium,
            Admittance::Rigid,
            IncidentField::Monopoles(&sources),
            0.01,
            Formulation::BurtonMiller,
        )
        .unwrap();
        assert!(
            field
                .total_pressure_at(
                    &[sources[0].position_m],
                    0.01,
                    near_field::Options::default()
                )
                .is_err()
        );
        let too_many = vec![sources[0]; MAX_MONOPOLES + 1];
        assert!(
            IncidentField::Monopoles(&too_many)
                .pressure_velocity_at(0.6, medium, [0.0, 0.0, 2.0])
                .is_err()
        );
    }

    /// G5: sharing the factorization must not change any boundary result,
    /// including passive Robin work and the historical plane-wave solution.
    #[test]
    fn diffraction_batch_preserves_single_rhs_and_plane_wave_bits() {
        let surface = SpherePanels::icosphere(1.0, 1).unwrap();
        let medium = Medium::air();
        let a = [source([0.0, 0.0, 3.0])];
        let b = [source([2.7, 0.4, 0.0])];
        let plane = PlaneWave {
            direction: [0.0, 0.0, 1.0],
            amplitude_pa: C64::new(0.7, 0.2),
        };
        let incidents = [
            IncidentField::Monopoles(&a),
            IncidentField::Monopoles(&b),
            IncidentField::PlaneWave(plane),
        ];
        let beta = vec![C64::new(0.4, 0.2); surface.areas().len()];
        for law in [
            Admittance::Rigid,
            Admittance::Local {
                beta: &beta,
                declared_active: false,
            },
        ] {
            let batch = solve_scattering_batch(
                &surface,
                0.7,
                medium,
                law,
                &incidents,
                0.01,
                Formulation::BurtonMiller,
            )
            .unwrap();
            for (result, &incident) in batch.iter().zip(&incidents) {
                let single = solve_scattering(
                    &surface,
                    0.7,
                    medium,
                    law,
                    incident,
                    0.01,
                    Formulation::BurtonMiller,
                )
                .unwrap();
                same_bits(
                    &result.solution.scattered.pressure,
                    &single.solution.scattered.pressure,
                );
                same_bits(
                    &result.solution.scattered.velocity,
                    &single.solution.scattered.velocity,
                );
                assert_eq!(
                    result.solution.absorbed_power_w.to_bits(),
                    single.solution.absorbed_power_w.to_bits()
                );
            }
            let old =
                solve_scattering_bc(&surface, 0.7, medium, law, plane, Formulation::BurtonMiller)
                    .unwrap();
            same_bits(
                &batch[2].solution.scattered.pressure,
                &old.scattered.pressure,
            );
        }
    }

    // Independent spherical-Bessel recurrences for a rigid sphere, not the
    // BEM's Green quadrature. NIST DLMF 10.60.1-2 supply the addition theorem:
    // G=ik/(4pi) sum (2l+1) j_l(kr_<) h_l(kr_>) P_l(cos gamma).
    // https://dlmf.nist.gov/10.60
    // The source is on +z, outside the unit sphere.
    fn spherical(x: f64, maximum: usize) -> (Vec<f64>, Vec<f64>) {
        let top = maximum + 48;
        let mut raw = vec![0.0; top + 2];
        raw[top] = 1.0;
        for n in (1..=top).rev() {
            raw[n - 1] = (2 * n + 1) as f64 / x * raw[n] - raw[n + 1];
        }
        let scale = det::sin(x) / x / raw[0];
        let j: Vec<_> = raw[..=maximum].iter().map(|v| v * scale).collect();
        let mut y = vec![-det::cos(x) / x, -det::cos(x) / (x * x) - det::sin(x) / x];
        for n in 1..maximum {
            y.push((2 * n + 1) as f64 / x * y[n] - y[n - 1]);
        }
        (j, y)
    }

    fn sphere_pressure(k: f64, medium: Medium, source: Monopole, receiver: [f64; 3]) -> C64 {
        let maximum = 24;
        let radius = norm(receiver);
        let mu = receiver[2] / radius;
        let (j, y) = spherical(k, maximum + 1);
        let (js, ys) = spherical(k * source.position_m[2], maximum);
        let (jr, yr) = spherical(k * radius, maximum);
        let mut previous = 1.0;
        let mut legendre = 1.0;
        let mut scattered = C64::ZERO;
        for n in 0..=maximum {
            if n == 1 {
                legendre = mu;
            } else if n > 1 {
                let next =
                    ((2 * n - 1) as f64 * mu * legendre - (n - 1) as f64 * previous) / n as f64;
                previous = legendre;
                legendre = next;
            }
            let jp = if n == 0 {
                -j[1]
            } else {
                j[n - 1] - (n + 1) as f64 / k * j[n]
            };
            let yp = if n == 0 {
                -y[1]
            } else {
                y[n - 1] - (n + 1) as f64 / k * y[n]
            };
            scattered = scattered
                - C64::new(js[n], ys[n]) * C64::new(jr[n], yr[n]) / C64::new(jp, yp)
                    * C64::from_re(jp * (2 * n + 1) as f64 * legendre);
        }
        let incident = IncidentField::Monopoles(&[source])
            .pressure_velocity_at(k, medium, receiver)
            .unwrap()
            .pressure_pa;
        incident
            + scattered
                * source
                    .volume_velocity_m3_s
                    .scale(k * k * medium.sound_speed * medium.density / (4.0 * PI))
    }

    /// G1/G2: an exterior finite source's complex total field converges to the
    /// separated spherical-wave solution on lit, side and shadow receivers.
    #[test]
    fn finite_source_diffraction_converges_to_rigid_sphere_series() {
        let medium = Medium::air();
        let k = 0.7;
        let sources = [source([0.0, 0.0, 3.0])];
        let receivers = [[0.0, 0.0, 2.0], [2.0, 0.0, 0.0], [0.0, 0.0, -2.0]];
        let exact = receivers.map(|x| sphere_pressure(k, medium, sources[0], x));
        let mut errors = Vec::new();
        for rung in 0..=2 {
            let surface = SpherePanels::icosphere(1.0, rung).unwrap();
            let solved = solve_scattering(
                &surface,
                k,
                medium,
                Admittance::Rigid,
                IncidentField::Monopoles(&sources),
                0.01,
                Formulation::PlainCbie,
            )
            .unwrap();
            let pressure = solved
                .total_pressure_at(&receivers, 0.01, near_field::Options::default())
                .unwrap()
                .pressure;
            let error = pressure
                .iter()
                .zip(exact)
                .map(|(&a, b)| (a - b).norm_sq())
                .sum::<f64>()
                .sqrt()
                / exact.iter().map(|p| p.norm_sq()).sum::<f64>().sqrt();
            errors.push(error);
        }
        assert!(
            errors.windows(2).all(|pair| pair[1] < pair[0]),
            "sphere refinement: {errors:?}"
        );
        assert!(
            errors[2] < 0.02,
            "finite-source complex sphere error: {errors:?}"
        );
    }

    #[test]
    fn rigid_cbie_incident_path_preserves_neumann_pressure_and_rigid_work() {
        let surface = SpherePanels::icosphere(1.0, 3).unwrap();
        let k = 0.7;
        let medium = Medium::air();
        let sources = [source([0.0, 0.0, 3.0])];
        let incident = IncidentField::Monopoles(&sources);
        let options = IterativeOptions {
            tol: 1e-10,
            leaf_capacity: 32,
            ..IterativeOptions::default()
        };
        let gate = CancelGate::new_clock_free();
        let (scattered, report, _) = solve_scattering_iterative(
            &surface,
            k,
            medium,
            Admittance::Rigid,
            incident,
            0.01,
            Formulation::PlainCbie,
            &options,
            &gate,
        )
        .unwrap();
        let drive = IncidentTraces::from_field(&surface, k, medium, incident, 0.01)
            .unwrap()
            .drive(Admittance::Rigid)
            .unwrap();
        let (direct, _, _) = crate::helmholtz::solve_radiation_iterative(
            &surface,
            k,
            medium,
            &drive,
            Formulation::PlainCbie,
            &options,
            &gate,
        )
        .unwrap();

        assert!(report.converged);
        same_bits(&scattered.solution.scattered.pressure, &direct.pressure);
        assert_eq!(scattered.solution.absorbed_power_w, 0.0);
        assert!(
            scattered
                .solution
                .total_normal_velocity_m_s()
                .iter()
                .all(|&v| v == C64::ZERO)
        );
    }

    /// G3: a reciprocal rigid obstacle cannot depend on which endpoint is
    /// called the emitter. This checks source/receiver signs and diffraction.
    #[test]
    fn finite_source_diffraction_is_reciprocal() {
        let surface = SpherePanels::icosphere(1.0, 2).unwrap();
        let medium = Medium::air();
        let a = [source([0.2, 0.1, 2.3])];
        let b = [source([-2.4, 0.4, -0.7])];
        let incidents = [IncidentField::Monopoles(&a), IncidentField::Monopoles(&b)];
        let fields = solve_scattering_batch(
            &surface,
            0.8,
            medium,
            Admittance::Rigid,
            &incidents,
            0.01,
            Formulation::PlainCbie,
        )
        .unwrap();
        let ab = fields[0]
            .total_pressure_at(&[b[0].position_m], 0.01, near_field::Options::default())
            .unwrap()
            .pressure[0];
        let ba = fields[1]
            .total_pressure_at(&[a[0].position_m], 0.01, near_field::Options::default())
            .unwrap()
            .pressure[0];
        assert!(
            (ab - ba).abs() / ab.abs() < 1e-3,
            "reciprocity: {ab:?}, {ba:?}"
        );
    }

    /// G3: the source and scattered fields share one outgoing phase and one
    /// geometric spreading factor. This also catches a missing direct source.
    #[test]
    fn total_far_field_matches_finite_receiver_limit() {
        let surface = SpherePanels::icosphere(1.0, 1).unwrap();
        let medium = Medium::air();
        let sources = [source([0.0, 0.0, 3.0])];
        let k = 0.7;
        let field = solve_scattering(
            &surface,
            k,
            medium,
            Admittance::Rigid,
            IncidentField::Monopoles(&sources),
            0.01,
            Formulation::PlainCbie,
        )
        .unwrap();
        let direction = [0.0, 0.0, -1.0];
        let radius = 5000.0;
        let expected = field.total_far_field(direction).unwrap();
        let measured = field
            .total_pressure_at(
                &[direction.map(|x| x * radius)],
                0.01,
                near_field::Options::default(),
            )
            .unwrap()
            .pressure[0]
            * expik(-k * radius).scale(radius);
        assert!((measured - expected).abs() / expected.abs() < 1e-3);
    }

    /// G2/G4: changing the solve route preserves the original finite-source
    /// Robin field and reports convergence; a pre-cancelled request does no
    /// source admission or operator work. This small direct-near tree isolates
    /// the source adapter from the separately tested FMM truncation ladder.
    #[test]
    fn iterative_finite_source_matches_dense_and_honors_cancellation() {
        let surface = SpherePanels::icosphere(1.0, 1).unwrap();
        let medium = Medium::air();
        let sources = [source([0.0, 0.0, 3.0])];
        let incident = IncidentField::Monopoles(&sources);
        let beta = vec![C64::new(0.3, -0.1); surface.areas().len()];
        let law = Admittance::Local {
            beta: &beta,
            declared_active: false,
        };
        let options = IterativeOptions {
            tol: 1e-10,
            ..IterativeOptions::default()
        };
        let gate = CancelGate::new_clock_free();
        let dense = solve_scattering(
            &surface,
            0.7,
            medium,
            law,
            incident,
            0.01,
            Formulation::BurtonMiller,
        )
        .unwrap();
        let (iterative, report, receipt) = solve_scattering_iterative(
            &surface,
            0.7,
            medium,
            law,
            incident,
            0.01,
            Formulation::BurtonMiller,
            &options,
            &gate,
        )
        .unwrap();
        assert!(report.converged);
        assert!(receipt.matvecs > 0);
        let exact = &dense.solution.scattered.pressure;
        let error = iterative
            .solution
            .scattered
            .pressure
            .iter()
            .zip(exact)
            .map(|(&a, &b)| (a - b).norm_sq())
            .sum::<f64>()
            .sqrt()
            / exact.iter().map(|p| p.norm_sq()).sum::<f64>().sqrt();
        assert!(error < 1e-8, "finite-source dense/iterative error: {error}");
        gate.request();
        assert!(matches!(
            solve_scattering_iterative(
                &surface,
                f64::NAN,
                medium,
                law,
                incident,
                0.01,
                Formulation::BurtonMiller,
                &options,
                &gate,
            ),
            Err(IterativeError::Cancelled { matvecs: 0 })
        ));
    }
}
