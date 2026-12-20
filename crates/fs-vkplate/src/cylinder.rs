//! Linear acoustics of a rigid circular cylinder, with optional moving end
//! surfaces and a uniform-flow aperture at the negative end. The origin is
//! on the positive end, with the opposite face at z = −depth. The spatially
//! uniform mode belongs to the lumped [crate::Cavity].

use crate::radiation::bessel_j;
use crate::{AirLayers, AirModes, GasState, Instrument, Port};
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
pub const MAX_MODES: usize = 65_536;
pub const MAX_PROJECTION_COEFFICIENTS: usize = 16_777_216;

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
    let (viscous, thermal, scale) = cylinder_mode_wall_terms(md, radius, depth, gas)?;
    Ok((viscous + thermal) / scale)
}

/// Contributions to sigma [1/s] from tangential velocity (kinetic energy) and
/// pressure (potential energy). [AirLayers] steps each share with its half-order law.
pub fn cylinder_mode_wall_sigma_parts(
    md: &CylinderAirMode,
    radius: f64,
    depth: f64,
    gas: &GasState,
) -> Result<(f64, f64), String> {
    let (viscous, thermal, scale) = cylinder_mode_wall_terms(md, radius, depth, gas)?;
    Ok((viscous / scale, thermal / scale))
}

/// The wall-loss integrals of Eq. (10-4.16) and their common divisor `2 rho int psi^2 dV`.
fn cylinder_mode_wall_terms(
    md: &CylinderAirMode,
    radius: f64,
    depth: f64,
    gas: &GasState,
) -> Result<(f64, f64, f64), String> {
    let (rho, c) = (gas.density, gas.sound_speed);
    let (mu, kap, cp, gamma) = (
        gas.dynamic_viscosity,
        gas.thermal_conductivity,
        gas.specific_heat_cp,
        gas.gamma,
    );
    for (name, v) in [("dynamic viscosity", mu), ("thermal conductivity", kap)] {
        if !(v.is_finite() && v >= 0.0) {
            return Err(format!(
                "cavity wall loss: the gas record's {name} {v} must be finite and not negative"
            ));
        }
    }
    if !(rho.is_finite()
        && rho > 0.0
        && c.is_finite()
        && c > 0.0
        && cp.is_finite()
        && cp > 0.0
        && gamma.is_finite()
        && gamma >= 1.0)
    {
        return Err(format!(
            "cavity wall loss: gas density {rho}, sound speed {c}, c_p {cp}, gamma {gamma} out of range"
        ));
    }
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
    let surface_sq = jm2 * radius * theta * zc + 2.0 * rr * theta;
    let surface_grad = jm2 * radius * theta * ((m / radius).powi(2) * zc + kz * kz * zs)
        + 2.0 * kr * kr * rr * theta;
    let w = md.omega;
    let viscous = (c / w).powi(2) * (w * rho * mu / 2.0).sqrt() * surface_grad;
    let thermal = (gamma - 1.0) * (w * rho * kap / (2.0 * cp)).sqrt() * surface_sq;
    let scale = 2.0 * rho * volume_sq;
    if !(scale.is_finite() && scale > 0.0 && ((viscous + thermal) / scale).is_finite()) {
        return Err("cavity wall loss: nonrepresentable energy or decay rate".into());
    }
    Ok((viscous, thermal, scale))
}

impl Cylinder {
    /// Connect the gas to the outward displacements of the existing cavity's
    /// planar end patches. Their z coordinates and outward normals determine
    /// the axial phase. A fixed end contributes no moving patches. The optional
    /// vent contributes its area-mean shape to the same reciprocal projection.
    /// Returns the new [AirModes] index and basis in solver order.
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
        if ins.step_index != 0 || ins.contact_failure.is_some() {
            return Err(
                "cavity modes: attach the pressure basis before the first integration step".into(),
            );
        }
        let cavity = ins
            .cavities
            .get(index)
            .ok_or("cavity modes: missing cavity")?;
        let Self {
            radius: a,
            depth: l,
        } = self;
        let volume = PI * a * a * l;
        if !cavity.volume.is_finite()
            || (cavity.volume - volume).abs() > 64.0 * f64::EPSILON * volume
        {
            return Err("cavity modes: uniform and modal volumes must agree".into());
        }
        if !ins.rate.is_finite() || f_max >= 0.5 * ins.rate {
            return Err("cavity modes: cutoff must be below the solver Nyquist frequency".into());
        }
        if cavity.heads.is_empty() && cavity.port.is_none() {
            return Err("cavity modes: no moving boundary or vent".into());
        }
        let mut ends = Vec::new();
        for &body in &cavity.heads {
            let b = ins
                .bodies
                .get(body)
                .ok_or("cavity modes: missing surface")?;
            let far = b.facing == -1.0;
            let z = if far { -l } else { 0.0 };
            if b.facing.abs() != 1.0
                || !b.origin.iter().all(|x| x.is_finite())
                || (b.origin[2] - z).abs() > 64.0 * f64::EPSILON * l
                || !(b.h.is_finite() && b.h > 0.0 && b.n > 0)
                || b.xy.len() != b.n
                || b.xy.iter().any(|xy| {
                    let r = (b.origin[0] + xy[0]).hypot(b.origin[1] + xy[1]);
                    !r.is_finite() || r > a + 0.5 * b.h
                })
                || ends.iter().any(|&(id, _)| id == body)
            {
                return Err(
                    "cavity modes: expected distinct outward surfaces on the cylinder ends".into(),
                );
            }
            ends.push((body, far));
        }
        if ins.air_modes.iter().any(|air| {
            air.ports.iter().any(|(c, _)| *c == index)
                || (!ends.is_empty()
                    && air.heads.len() == ends.len()
                    && air.heads.iter().all(|(id, _, _)| cavity.heads.contains(id)))
        }) {
            return Err("cavity modes: attach the pressure basis only once".into());
        }
        let gas = &ins.gas;
        let (rho, c) = (gas.density, gas.sound_speed);
        let modes = self.modes(c, f_max)?;
        if modes.is_empty() {
            return Err(format!("cavity modes: none below {f_max} Hz"));
        }
        let mut ports = vec![];
        if let Some(port) = &cavity.port {
            if !port.area.is_finite()
                || port.area <= 0.0
                || !port.length.is_finite()
                || port.length <= 0.0
                || !port.interior_end_correction.is_finite()
                || port.interior_end_correction < 0.0
                || port.length - port.interior_end_correction <= 0.0
                || !port.pos.iter().all(|x| x.is_finite())
                || (port.pos[2] + l).abs() > 64.0 * f64::EPSILON * l
                || port.pos[0].hypot(port.pos[1]) + (port.area / PI).sqrt() > a
            {
                return Err("cavity modes: the circular vent must fit the negative end and have positive area and inertance length".into());
            }
            let shape: Vec<f64> = modes
                .iter()
                .map(|mode| cylinder_port_shape(mode, a, port))
                .collect();
            if shape.iter().any(|g| !g.is_finite()) {
                return Err("cavity modes: vent pressure projection is not representable".into());
            }
            ports.push((index, shape));
        }
        // Axial orders share one transverse shape. Preserve first-occurrence
        // order in all products and store the parity of each mode separately.
        let nm = modes.len();
        let mut keys = vec![];
        let mut transverse = std::collections::BTreeMap::new();
        let shape = modes
            .iter()
            .map(|md| {
                *transverse.entry((md.m, md.n, md.sine)).or_insert_with(|| {
                    keys.push((md.m, md.sine, md.alpha));
                    keys.len() - 1
                })
            })
            .collect();
        let ns = keys.len();
        let mut heads = vec![];
        let mut budget = MAX_PROJECTION_COEFFICIENTS;
        for (body, far) in ends {
            let b = &ins.bodies[body];
            budget = budget
                .checked_sub(ns.saturating_mul(b.n).saturating_add(nm))
                .ok_or("cavity modes: projection exceeds coefficient budget")?;
            let mut g = vec![0.0; ns * b.n];
            for (s, &(m, sine, alpha)) in keys.iter().enumerate() {
                for i in 0..b.n {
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
                    g[s * b.n + i] = b.h * b.h * bessel_j(m, alpha * r / a) * ang;
                }
            }
            if !g.iter().all(|v| v.is_finite()) {
                return Err("cavity modes: nonrepresentable pressure projection".into());
            }
            let sign = modes
                .iter()
                .map(|md| if far && md.p % 2 == 1 { -1.0 } else { 1.0 })
                .collect();
            heads.push((body, g, sign));
        }
        let k = 1.0 / ins.rate;
        let kappa: Vec<f64> = modes
            .iter()
            .map(|md| rho * c * c / (volume * md.lambda))
            .collect();
        let wt2: Vec<f64> = modes
            .iter()
            .map(|md| (2.0 - 2.0 * (md.omega * k).cos()) / (k * k))
            .collect();
        if kappa
            .iter()
            .chain(&wt2)
            .any(|v| !v.is_finite() || *v <= 0.0)
        {
            return Err("cavity modes: nonrepresentable stiffness or modal clock".into());
        }
        let mut sigma = vec![];
        let layers = if wall_loss {
            let (mut sv, mut st) = (Vec::with_capacity(nm), Vec::with_capacity(nm));
            for md in &modes {
                let (v, t, scale) = cylinder_mode_wall_terms(md, a, l, gas)?;
                sigma.push((v + t) / scale);
                sv.push(v / scale);
                st.push(t / scale);
            }
            Some(
                AirLayers::new(k, &kappa, &wt2, &sv, &st)
                    .map_err(|e| format!("cavity wall loss: {e}"))?,
            )
        } else {
            None
        };
        // Mode m contributes kappa_m g_m^2 / wt2_m to vent inertia. Remove
        // the inner correction once, after all fallible admission, to avoid
        // counting the same air twice as the pressure basis converges.
        if let Some(port) = &mut ins.cavities[index].port {
            port.length -= port.interior_end_correction;
            port.interior_end_correction = 0.0;
        }
        let slot = ins.air_modes.len();
        ins.air_modes.push(AirModes {
            kappa,
            wt2,
            shape,
            heads,
            ports,
            sigma,
            layers,
            x: vec![0.0; nm],
            xp: vec![0.0; nm],
            y: vec![0.0; nm],
            q: vec![0.0; ns],
        });
        Ok((slot, modes))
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
