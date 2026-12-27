//! Linear acoustics of a rigid circular cylinder, with optional moving end
//! surfaces and a uniform-flow aperture at the negative end. The origin is
//! on the positive end, with the opposite face at z = −depth. The spatially
//! uniform mode belongs to the lumped [crate::Cavity].

pub use crate::pressure_basis::{MAX_MODES, MAX_PROJECTION_COEFFICIENTS};
use crate::opening_waves::{Grip, Mouth, MouthShape};
use crate::pressure_basis::{PressureBasis, PressureMode, WallIntegrals};
use crate::radiation::bessel_j;
use crate::{GasState, Instrument, Port};
use std::f64::consts::PI;

/// One acoustic mode of a rigid closed cylinder of radius `a` and depth `L`:
/// `psi = J_m(alpha r / a) {cos, sin}(m theta) cos(p pi z / L)`, `J_m'(alpha) = 0`, at angular frequency
/// `c sqrt((alpha / a)^2 + (p pi / L)^2)`. `lambda` is the volume mean of `psi^2`.
#[derive(Clone, Copy, Debug)]
pub struct CylinderAirMode {
    pub m: usize,
    pub n: usize,
    pub p: usize,
    pub sine: bool,
    pub alpha: f64,
    pub omega: f64,
    pub lambda: f64,
}

/// The positive zeros of `J_m'` below `x_max` (for `m = 0`, those of `J_1`), by a 0.005 scan and bisection.
pub fn bessel_jprime_zeros(m: usize, x_max: f64) -> Vec<f64> {
    if !x_max.is_finite() || x_max <= m as f64 || x_max > MAX_RADIAL_ARGUMENT {
        return vec![];
    }
    let d = |x: f64| {
        if m == 0 {
            -bessel_j(1, x)
        } else {
            0.5 * (bessel_j(m - 1, x) - bessel_j(m + 1, x))
        }
    };
    let mut out = vec![];
    let start = if m == 0 { 1e-3 } else { m as f64 }; // J_m' > 0 on (0, j'_m1) and j'_m1 > m
    let (mut x0, mut f0) = (start, d(start));
    let mut x = x0;
    while x < x_max {
        x += 5e-3;
        let f1 = d(x);
        if f0 == 0.0 || f0.signum() != f1.signum() {
            let (mut lo, mut hi, mut flo) = (x0, x, f0);
            for _ in 0..200 {
                let mid = 0.5 * (lo + hi);
                if mid <= lo || mid >= hi {
                    break;
                }
                let fm = d(mid);
                if fm.signum() == flo.signum() {
                    lo = mid;
                    flo = fm;
                } else {
                    hi = mid;
                }
            }
            let z = 0.5 * (lo + hi);
            if z < x_max {
                out.push(z);
            }
        }
        x0 = x;
        f0 = f1;
    }
    out
}

/// The work limits are independent of the physical geometry or medium.
pub const MAX_RADIAL_ARGUMENT: f64 = 128.0;

/// Geometry in metres. The gas and truncation frequency are supplied by the caller.
#[derive(Clone, Copy, Debug)]
pub struct Cylinder {
    pub radius: f64,
    pub depth: f64,
}

/// Compatibility query. Invalid or over-budget inputs return no modes.
/// Use [Cylinder::modes] to distinguish an empty band from a refusal.
pub fn cylinder_air_modes(
    radius: f64,
    depth: f64,
    sound_speed: f64,
    f_max: f64,
) -> Vec<CylinderAirMode> {
    Cylinder { radius, depth }
        .modes(sound_speed, f_max)
        .unwrap_or_default()
}

impl Cylinder {
    /// Closed-cylinder pressure modes up to the declared cutoff in Hz, sorted
    /// by frequency. Both angular partners are retained for m >= 1.
    pub fn modes(self, sound_speed: f64, f_max: f64) -> Result<Vec<CylinderAirMode>, String> {
        let Self { radius, depth } = self;
        let kmax = 2.0 * PI * f_max / sound_speed;
        let volume = PI * radius * radius * depth;
        if [radius, depth, sound_speed, f_max, volume, kmax * kmax]
            .iter()
            .any(|v| !v.is_finite() || *v <= 0.0)
        {
            return Err(
                "cylinder dimensions, volume, sound speed and cutoff must be finite and positive"
                    .into(),
            );
        }
        if kmax * radius > MAX_RADIAL_ARGUMENT || kmax * depth / PI >= (MAX_MODES + 1) as f64 {
            return Err("cylinder radial scan or axial order exceeds the mode budget".into());
        }
        let mut out = vec![];
        for m in 0.. {
            let mut alphas: Vec<(usize, f64)> = bessel_jprime_zeros(m, kmax * radius)
                .into_iter()
                .enumerate()
                .map(|(i, a)| (i + 1, a))
                .collect();
            if m == 0 {
                alphas.insert(0, (0, 0.0));
            }
            if alphas.is_empty() {
                break;
            }
            for &(n, alpha) in &alphas {
                let radial = if m == 0 {
                    if n == 0 {
                        1.0
                    } else {
                        bessel_j(0, alpha).powi(2)
                    }
                } else {
                    0.5 * (1.0 - (m * m) as f64 / (alpha * alpha)) * bessel_j(m, alpha).powi(2)
                };
                for p in 0.. {
                    let kz = p as f64 * PI / depth;
                    let k2 = (alpha / radius).powi(2) + kz * kz;
                    if k2 > kmax * kmax {
                        break;
                    }
                    if m == 0 && n == 0 && p == 0 {
                        continue;
                    }
                    let axial = if p == 0 { 1.0 } else { 0.5 };
                    let omega = sound_speed * k2.sqrt();
                    let lambda = radial * axial;
                    if !(lambda > 0.0 && omega.is_finite() && omega > 0.0) {
                        return Err("nonrepresentable cylindrical mode".into());
                    }
                    for &sine in if m == 0 {
                        &[false][..]
                    } else {
                        &[false, true][..]
                    } {
                        if out.len() == MAX_MODES {
                            return Err("cylinder mode budget exceeded".into());
                        }
                        out.push(CylinderAirMode {
                            m,
                            n,
                            p,
                            sine,
                            alpha,
                            omega,
                            lambda,
                        });
                    }
                }
            }
        }
        out.sort_by(|a, b| {
            a.omega
                .total_cmp(&b.omega)
                .then(a.m.cmp(&b.m))
                .then(a.p.cmp(&b.p))
                .then(a.sine.cmp(&b.sine))
        });
        Ok(out)
    }
}

impl Cylinder {
    /// `int psi^2 dS` [m^2] over the flat face at the height `y = level` that spans the tube from wall to wall and
    /// from end to end: the top of whatever lies in a tube on its side.
    ///
    /// # Errors
    /// Refuses a height outside the tube.
    pub fn flat_face_sq(self, mode: &CylinderAirMode, level: f64) -> Result<f64, String> {
        let half = self.half_width(level)?;
        let (x, w) = fs_math::quadrature::gauss_legendre(48);
        let across: f64 = x.iter().zip(&w).map(|(x, w)| {
            let (r, th) = ((half * x).hypot(level), level.atan2(half * x));
            let turn = mode.m as f64 * th;
            let ang = if mode.m == 0 { 1.0 } else if mode.sine { turn.sin() } else { turn.cos() };
            w * (bessel_j(mode.m, mode.alpha * r / self.radius) * ang).powi(2)
        }).sum();
        Ok(half * across * if mode.p == 0 { self.depth } else { 0.5 * self.depth })
    }

    /// `int psi^2 dS` [m^2] over the part of the tube's round wall that lies higher than `y = level`; all of it for a
    /// level of minus the radius.
    ///
    /// # Errors
    /// Refuses a height outside the tube.
    pub fn round_wall_sq(self, mode: &CylinderAirMode, level: f64) -> Result<f64, String> {
        if !(level.abs() <= self.radius) {
            return Err(format!("a height of {level} m does not lie on a tube of radius {} m", self.radius));
        }
        let from = (level / self.radius).asin();
        let (to, m) = (PI - from, mode.m as f64);
        let turned = if mode.m == 0 {
            to - from
        } else {
            let swing = ((2.0 * m * to).sin() - (2.0 * m * from).sin()) / (4.0 * m);
            0.5 * (to - from) + if mode.sine { -swing } else { swing }
        };
        let at_wall = bessel_j(mode.m, mode.alpha).powi(2);
        Ok(at_wall * self.radius * turned.max(0.0) * if mode.p == 0 { self.depth } else { 0.5 * self.depth })
    }

    /// The share of the tube's volume that lies below the height `y = level`.
    ///
    /// # Errors
    /// Refuses a height outside the tube.
    pub fn share_below(self, level: f64) -> Result<f64, String> {
        Ok(self.mean_depth_below(level)? * 2.0 * self.half_width(level)? / (PI * self.radius * self.radius))
    }

    /// The mean depth [m] of what fills the tube up to the height `y = level`.
    ///
    /// # Errors
    /// Refuses a height outside the tube.
    pub fn mean_depth_below(self, level: f64) -> Result<f64, String> {
        let half = self.half_width(level)?;
        let angle = (-level / self.radius).acos();
        Ok(self.radius * self.radius * (angle - angle.sin() * angle.cos()) / (2.0 * half))
    }

    fn half_width(self, level: f64) -> Result<f64, String> {
        if !(level.abs() < self.radius) {
            return Err(format!("a flat face at {level} m does not lie inside a tube of radius {} m", self.radius));
        }
        Ok((self.radius * self.radius - level * level).sqrt())
    }
}

/// Mean pressure coefficient over a circular, uniform-flow aperture
/// at the negative end. Graf's addition theorem leaves only J_0 on the local
/// azimuthal average. Integrating r J_0 gives 2 J_1(k_r b)/(k_r b).
/// References: DLMF 10.23.7 and 10.22.1. The sign includes axial parity.
pub fn cylinder_port_shape(mode: &CylinderAirMode, radius: f64, port: &Port) -> f64 {
    let radial_wave_number = mode.alpha / radius;
    let r = port.pos[0].hypot(port.pos[1]);
    let theta = port.pos[1].atan2(port.pos[0]);
    let angular = if mode.m == 0 {
        1.0
    } else if mode.sine {
        (mode.m as f64 * theta).sin()
    } else {
        (mode.m as f64 * theta).cos()
    };
    let z = radial_wave_number * (port.area / PI).sqrt();
    let average = if z.abs() < 1e-4 {
        // 2 J_1(z)/z, including the exact axial-mode and vanishing-hole limit.
        1.0 - z * z / 8.0 + z.powi(4) / 192.0
    } else {
        2.0 * bessel_j(1, z) / z
    };
    let axial = if mode.p % 2 == 0 { 1.0 } else { -1.0 };
    axial * bessel_j(mode.m, radial_wave_number * r) * angular * average
}

/// Viscothermal decay rate sigma [1/s] of a rigid-cylinder acoustic mode
/// (Q = omega / (2 sigma)). Both ends count as rigid isothermal walls.
///
/// A. D. Pierce, Acoustics: An Introduction to Its Physical Principles and Applications (McGraw-Hill
/// 1981, ASA reprint 1989), Sec. 10-4, Eq. (10-4.16). Power lost per unit area of an isothermal wall:
/// `(omega rho mu / 2)^(1/2) <v_T^2> + (gamma - 1) (omega rho kappa / (2 c_p))^(1/2) <p^2> / (rho c)^2`.
/// v_T is the tangential velocity and p the pressure just outside the layers (p. 594 of the retypeset
/// PDF at jontalle.web.engr.illinois.edu/Public/BOOKS/Pierce-Acoustics.81.pdf).
///
/// Take p = A psi cos(omega t), so v = A grad(psi) sin(omega t) / (rho omega), and the stored energy
/// A^2 int psi^2 dV / (2 rho c^2). The energy balance gives
/// `sigma = [(c / omega)^2 (omega rho mu / 2)^(1/2) int_S |grad_T psi|^2 dS
/// + (gamma - 1) (omega rho kappa / (2 c_p))^(1/2) int_S psi^2 dS] / (2 rho int psi^2 dV)`.
///
/// - At r = a, use psi^2 and its azimuthal and axial gradients.
/// - At z = 0 and z = −L, int psi^2 dA = R Theta, and int |grad psi|^2 dA = (alpha / a)^2 R Theta,
///   by Green's identity with the Neumann rim. Here R = int_0^a J_m^2 r dr =
///   a^2 (1 − m^2 / alpha^2) J_m(alpha)^2 / 2, or a^2 / 2 for the axial modes.
///
/// No wall motion inside the layers is included. Zero viscosity and conductivity give sigma = 0.
pub fn cylinder_mode_wall_sigma(
    md: &CylinderAirMode,
    radius: f64,
    depth: f64,
    gas: &GasState,
) -> Result<f64, String> {
    let (viscous, thermal, scale) = wall_integrals(md, radius, depth, 2.0)?.terms(md.omega, gas)?;
    Ok((viscous + thermal) / scale)
}

/// Contributions to sigma [1/s] from tangential velocity (kinetic energy) and
/// pressure (potential energy). [crate::AirLayers] steps each share with its half-order law.
pub fn cylinder_mode_wall_sigma_parts(
    md: &CylinderAirMode,
    radius: f64,
    depth: f64,
    gas: &GasState,
) -> Result<(f64, f64), String> {
    let (viscous, thermal, scale) = wall_integrals(md, radius, depth, 2.0)?.terms(md.omega, gas)?;
    Ok((viscous / scale, thermal / scale))
}

/// Spatial integrals for the wall-loss law of Eq. (10-4.16).
/// The walls are the tube and `ends` flat ends: two, or one where the other is open.
pub(crate) fn wall_integrals(md: &CylinderAirMode, radius: f64, depth: f64, ends: f64) -> Result<WallIntegrals, String> {
    let m = md.m as f64;
    let axial_only = md.m == 0 && md.n == 0;
    if !(radius > 0.0
        && depth > 0.0
        && md.omega.is_finite()
        && md.omega > 0.0
        && (0.0..=MAX_RADIAL_ARGUMENT).contains(&md.alpha)
        && if axial_only {
            md.alpha == 0.0 && md.p > 0
        } else {
            md.alpha > m
        })
    {
        return Err(format!(
            "cavity wall loss: mode {md:?} in a {radius} x {depth} m cylinder is out of range"
        ));
    }
    let jm2 = if axial_only {
        1.0
    } else {
        bessel_j(md.m, md.alpha).powi(2)
    };
    // int over theta of cos^2 (or sin^2) m theta, and of the derivative's sin^2 (or cos^2): equal for m >= 1
    let theta = if md.m == 0 { 2.0 * PI } else { PI };
    let (zc, zs) = if md.p == 0 {
        (depth, 0.0)
    } else {
        (0.5 * depth, 0.5 * depth)
    };
    let rr = if axial_only {
        0.5 * radius * radius
    } else {
        0.5 * radius * radius * (1.0 - m * m / (md.alpha * md.alpha)) * jm2
    };
    let (kr, kz) = (md.alpha / radius, md.p as f64 * PI / depth);
    let volume_sq = rr * theta * zc;
    let surface_sq = jm2 * radius * theta * zc + ends * rr * theta;
    let surface_grad = jm2 * radius * theta * ((m / radius).powi(2) * zc + kz * kz * zs)
        + ends * kr * kr * rr * theta;
    Ok(WallIntegrals {
        volume_sq,
        surface_sq,
        surface_grad,
    })
}

impl Cylinder {
    /// Connect the gas to the outward displacements of the existing cavity's
    /// planar end patches. Their z coordinates and outward normals determine
    /// the axial phase. A fixed end contributes no moving patches. The optional
    /// vent contributes its area-mean shape to the same reciprocal projection.
    /// A vent as wide as the tube also lets the gas sway sideways through it
    /// ([crate::opening_waves]); behind a narrower one the end stays a wall
    /// for the waves that move no net volume.
    /// Returns the new [crate::AirModes] index and basis in solver order.
    ///
    /// This must precede the first step. A failed preparation leaves the
    /// trajectory, vent inertia and all existing pressure bases unchanged.
    pub fn attach(
        self,
        ins: &mut Instrument,
        index: usize,
        f_max: f64,
        wall_loss: bool,
    ) -> Result<(usize, Vec<CylinderAirMode>), String> {
        let Self {
            radius: a,
            depth: l,
        } = self;
        let volume = PI * a * a * l;
        let cavity = PressureBasis::cavity(ins, index, volume)?;
        if !ins.rate.is_finite() || f_max >= 0.5 * ins.rate {
            return Err("cavity modes: cutoff must be below the solver Nyquist frequency".into());
        }
        for &body in &cavity.heads {
            let b = &ins.bodies[body];
            let far = b.facing == -1.0;
            let z = if far { -l } else { 0.0 };
            if b.facing.abs() != 1.0
                || !b.origin.iter().all(|x| x.is_finite())
                || (b.origin[2] - z).abs() > 64.0 * f64::EPSILON * l
                || b.xy.len() != b.n
                || b.xy.iter().any(|xy| {
                    let r = (b.origin[0] + xy[0]).hypot(b.origin[1] + xy[1]);
                    !r.is_finite() || r > a + 0.5 * b.h
                })
            {
                return Err(
                    "cavity modes: expected distinct outward surfaces on the cylinder ends".into(),
                );
            }
        }
        let modes = self.modes(ins.gas.sound_speed, f_max)?;
        if modes.is_empty() {
            return Err(format!("cavity modes: none below {f_max} Hz"));
        }
        let aperture = if let Some(port) = &cavity.port {
            if !port.area.is_finite()
                || port.area <= 0.0
                || !port.pos.iter().all(|x| x.is_finite())
                || (port.pos[2] + l).abs() > 64.0 * f64::EPSILON * l
                || port.pos[0].hypot(port.pos[1]) + (port.area / PI).sqrt() > a
            {
                return Err("cavity modes: the circular vent must fit the negative end and have positive area and inertance length".into());
            }
            Some(
                modes
                    .iter()
                    .map(|mode| cylinder_port_shape(mode, a, port))
                    .collect(),
            )
        } else {
            None
        };
        let grips = match &cavity.port {
            Some(port) if (port.area / PI).sqrt() >= a * (1.0 - 1e-9) => Some(self.grips(&modes, ins.gas.sound_speed)?),
            _ => None,
        };
        // Axial orders share one transverse shape. Preserve first-occurrence
        // order in all products and store the parity of each mode separately.
        let mut keys = vec![];
        let mut transverse = std::collections::BTreeMap::new();
        let projected = modes
            .iter()
            .map(|md| PressureMode {
                omega: md.omega,
                mean_square: md.lambda,
                shape: *transverse.entry((md.m, md.n, md.sine)).or_insert_with(|| {
                    keys.push((md.m, md.sine, md.alpha));
                    keys.len() - 1
                }),
            })
            .collect();
        let walls = if wall_loss {
            Some(
                modes
                    .iter()
                    .map(|md| wall_integrals(md, a, l, if grips.is_some() { 1.0 } else { 2.0 }))
                    .collect::<Result<_, _>>()?,
            )
        } else {
            None
        };
        let basis = PressureBasis {
            volume,
            modes: projected,
            aperture,
            walls,
        };
        let before = grips.is_some().then(|| ins.clone());
        let slot = basis.attach(
            ins,
            index,
            |b, s, i| {
                let (m, sine, alpha) = keys[s];
                let (x, y) = (b.origin[0] + b.xy[i][0], b.origin[1] + b.xy[i][1]);
                let r = (x * x + y * y).sqrt().min(a);
                let th = y.atan2(x);
                let ang = if m == 0 {
                    1.0
                } else if sine {
                    (m as f64 * th).sin()
                } else {
                    (m as f64 * th).cos()
                };
                b.h * b.h * bessel_j(m, alpha * r / a) * ang
            },
            |b, m| {
                if b.facing == -1.0 && modes[m].p % 2 == 1 {
                    -1.0
                } else {
                    1.0
                }
            },
        )?;
        if let (Some(grips), Some(before)) = (grips, before) {
            if let Err(why) = ins.attach_opening_waves(slot, Mouth { radius: a, center: [0.0, 0.0, -l], facing: -1.0 }, grips) {
                *ins = before;
                return Err(why);
            }
        }
        Ok((slot, modes))
    }

    /// What the waves do on the sideways shapes of the open negative end. A
    /// shape meets only the waves of its own radial number, with the sign of
    /// their axial order, and the whole gas opposes it as a mass of
    /// `rho A a / (alpha tanh(alpha l / a))`.
    fn grips(self, modes: &[CylinderAirMode], sound_speed: f64) -> Result<Vec<Grip>, String> {
        let (a, l) = (self.radius, self.depth);
        let highest = modes.iter().fold(0.0f64, |w, md| w.max(md.omega)) * a / sound_speed;
        let orders = modes.iter().map(|md| md.m + 1).max().unwrap_or(0);
        let mut grips = vec![];
        for order in 0..orders {
            for shape in MouthShape::below(order, highest)? {
                let area = shape.area() * a * a;
                let rim = area * bessel_j(order, shape.alpha);
                let still = area * a / (shape.alpha * (shape.alpha * l / a).tanh());
                for sine in [false, true] {
                    let own = |md: &CylinderAirMode| (md.m, md.n, md.sine) == (order, shape.nth, sine);
                    if modes.iter().any(own) {
                        let grip = |md: &CylinderAirMode| match (own(md), md.p % 2 == 0) {
                            (false, _) => 0.0,
                            (true, true) => rim,
                            (true, false) => -rim,
                        };
                        grips.push(Grip { shape, sine, waves: modes.iter().map(grip).collect(), still });
                    }
                }
            }
        }
        Ok(grips)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Body, Cavity, Edge, Nonlinear, PlateSpec};

    #[test]
    fn pneumatic_calibration_tube_recovers_axial_pressure_and_end_parity() {
        // G1. In a slender duct below the first transverse cutoff, the
        // longitudinal standing waves have f_p = p c/(2L), norm 1/2.
        let mut ins = Instrument::new(48_000.0);
        let cylinder = Cylinder {
            radius: 0.03,
            depth: 1.0,
        };
        let c = ins.gas.sound_speed;
        assert!(cylinder.modes(c, f64::INFINITY).is_err());
        assert!(cylinder.modes(c, 1e30).is_err());
        let spec = PlateSpec {
            radius: cylinder.radius,
            hole: 0.0,
            grid: 0.005,
            edge: Edge::Clamped,
            thickness: &|_| 0.0001,
            rest_height: &|_| 0.0,
            young: 2.2e9,
            poisson: 0.35,
            density: 1200.0,
            tension: 0.0,
            bending: true,
            nonlinear: Nonlinear::None,
            t60: [(0.0, 0.0); 2],
            support: None,
            muffle: None,
        };
        // Only one end moves. The opposite end is rigid.
        let mut membrane = Body::plate_without_surface_loss("pressure transducer", &spec).unwrap();
        membrane.facing = -1.0;
        membrane.origin[2] = -cylinder.depth;
        let id = ins.add(membrane);
        let volume = PI * cylinder.radius.powi(2) * cylinder.depth;
        ins.cavities.push(Cavity {
            heads: vec![id],
            volume,
            port: None,
        });
        assert!(cylinder.attach(&mut ins, 1, 400.0, false).is_err());
        assert!(ins.air_modes.is_empty());
        let (slot, modes) = cylinder.attach(&mut ins, 0, 400.0, false).unwrap();
        assert_eq!(modes.len(), 2);
        let air = &ins.air_modes[slot];
        assert_eq!(air.shape, [0, 0]);
        let (body, g, sign) = &air.heads[0];
        assert_eq!(*body, id);
        assert_eq!(*sign, [-1.0, 1.0]);
        assert!(g.iter().all(|v| *v == spec.grid.powi(2)));
        for (i, mode) in modes.iter().enumerate() {
            assert_eq!((mode.m, mode.n, mode.p), (0, 0, i + 1));
            assert_eq!(mode.lambda, 0.5);
            let hz = mode.omega / (2.0 * PI);
            assert!((hz - (i + 1) as f64 * c / (2.0 * cylinder.depth)).abs() < 1e-12);
        }
        assert!(cylinder.attach(&mut ins, 0, 400.0, false).is_err());
        assert_eq!(ins.air_modes.len(), 1);
        ins.air_modes[slot].x[0] = 1.0e-10;
        ins.air_modes[slot].xp[0] = 1.0e-10;
        ins.try_step(&mut []).unwrap();
        let expected = -2.0 * ins.gas.density * c * c * 1.0e-10 / volume * spec.grid.powi(2);
        let b = &ins.bodies[id];
        let centre = b.node_at(0.0, 0.0).unwrap();
        let reaction = b.mass[centre] * b.w[centre] * ins.rate.powi(2);
        assert!(
            (reaction / expected - 1.0).abs() < 1e-12,
            "{reaction} vs {expected}"
        );
    }
}
