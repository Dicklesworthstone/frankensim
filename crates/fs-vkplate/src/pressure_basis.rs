//! Nonuniform pressure in a closed volume with moving boundaries and an
//! optional vent. The geometry supplies rigid-wall eigenfunctions. The
//! uniform volume spring remains in [Cavity].

use crate::{AirLayers, AirModes, Body, Cavity, GasState, Instrument};
use std::f64::consts::PI;

pub const MAX_MODES: usize = 65_536;
pub const MAX_PROJECTION_COEFFICIENTS: usize = 16_777_216;

/// One nonconstant real pressure eigenfunction ψ. Modes may share the same
/// boundary shape up to a scalar multiplier on each moving surface.
#[derive(Clone, Copy, Debug)]
pub struct PressureMode {
    /// Angular frequency in the assembly gas [rad/s].
    pub omega: f64,
    /// Volume mean of ψ², dimensionless and positive.
    pub mean_square: f64,
    /// Index into the distinct boundary shapes, numbered from zero.
    pub shape: usize,
}

/// Rigid isothermal wall integrals of one mode, in the same normalization
/// as its boundary projection. Include all cavity walls.
#[derive(Clone, Copy, Debug)]
pub struct WallIntegrals {
    /// ∫ ψ² dV [m³].
    pub volume_sq: f64,
    /// ∫ ψ² dS [m²].
    pub surface_sq: f64,
    /// ∫ |∇_T ψ|² dS [dimensionless].
    pub surface_grad: f64,
}

impl WallIntegrals {
    /// Pierce §10-4. Return both loss numerators and their common energy
    /// denominator so the total and each share need only one division.
    pub(crate) fn terms(self, w: f64, gas: &GasState) -> Result<(f64, f64, f64), String> {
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
        let viscous = (c / w).powi(2) * (w * rho * mu / 2.0).sqrt() * self.surface_grad;
        let thermal = (gamma - 1.0) * (w * rho * kap / (2.0 * cp)).sqrt() * self.surface_sq;
        let scale = 2.0 * rho * self.volume_sq;
        if !(w > 0.0
            && w.is_finite()
            && self.surface_grad >= 0.0
            && self.surface_sq >= 0.0
            && scale.is_finite()
            && scale > 0.0
            && ((viscous + thermal) / scale).is_finite())
        {
            return Err("cavity wall loss: nonrepresentable energy or decay rate".into());
        }
        Ok((viscous, thermal, scale))
    }
}

/// Rigid-wall pressure modes of one enclosure. The caller supplies mutually
/// orthogonal modes for the actual geometry and gas. No eigenproblem or
/// completeness check is performed here.
#[derive(Clone, Debug)]
pub struct PressureBasis {
    /// Enclosed volume [m³], also used by the uniform pressure term.
    pub volume: f64,
    pub modes: Vec<PressureMode>,
    /// One signed area mean of ψ per mode, required exactly when vented.
    pub aperture: Option<Vec<f64>>,
    /// One set of integrals per mode, or None for a lossless enclosure.
    pub walls: Option<Vec<WallIntegrals>>,
}

impl PressureBasis {
    pub(crate) fn cavity(ins: &Instrument, index: usize, volume: f64) -> Result<&Cavity, String> {
        if ins.step_index != 0 || ins.contact_failure.is_some() {
            return Err(
                "cavity modes: attach the pressure basis before the first integration step".into(),
            );
        }
        let cavity = ins
            .cavities
            .get(index)
            .ok_or("cavity modes: missing cavity")?;
        if !volume.is_finite()
            || volume <= 0.0
            || !cavity.volume.is_finite()
            || (cavity.volume - volume).abs() > 64.0 * f64::EPSILON * volume
        {
            return Err("cavity modes: uniform and modal volumes must agree".into());
        }
        if cavity.heads.is_empty() && cavity.port.is_none() {
            return Err("cavity modes: no moving boundary or vent".into());
        }
        for (i, &body) in cavity.heads.iter().enumerate() {
            let b = ins
                .bodies
                .get(body)
                .ok_or("cavity modes: missing surface")?;
            if b.n == 0
                || !(b.h > 0.0 && (b.h * b.h).is_finite() && b.h * b.h > 0.0)
                || cavity.heads[..i].contains(&body)
            {
                return Err("cavity modes: need distinct surfaces with positive cell area".into());
            }
        }
        if ins.air_modes.iter().any(|air| {
            air.ports.iter().any(|(c, _)| *c == index)
                || (!cavity.heads.is_empty()
                    && air.heads.len() == cavity.heads.len()
                    && air.heads.iter().all(|(id, _, _)| cavity.heads.contains(id)))
        }) {
            return Err("cavity modes: attach the pressure basis only once".into());
        }
        Ok(cavity)
    }

    /// Bind the pressure basis before stepping. At node i of each body,
    /// the integral of ψ_m over the cell [m²] is the supplied boundary
    /// weight for (body, shape[m], i) times factor(body, m). For independent
    /// modes use shape[m] = m and a unit factor. The uniform term uses h²
    /// per node. The same integral returns pressure forces to all nodes.
    ///
    /// Returns the [AirModes] index. A vent's lumped interior end correction
    /// is replaced by the modal inertance exactly once on success. The
    /// coupled assembly still needs its usual stability check.
    pub fn attach(
        self,
        ins: &mut Instrument,
        index: usize,
        mut weight: impl FnMut(&Body, usize, usize) -> f64,
        mut factor: impl FnMut(&Body, usize) -> f64,
    ) -> Result<usize, String> {
        let cavity = Self::cavity(ins, index, self.volume)?;
        let nm = self.modes.len();
        if nm == 0 || nm > MAX_MODES || self.walls.as_ref().is_some_and(|w| w.len() != nm) {
            return Err("cavity modes: invalid mode or wall integral count".into());
        }
        let mut ports = vec![];
        match (&cavity.port, self.aperture) {
            (None, None) => {}
            (Some(p), Some(g))
                if g.len() == nm
                    && g.iter().all(|x| x.is_finite())
                    && p.area.is_finite()
                    && p.area > 0.0
                    && p.length.is_finite()
                    && p.interior_end_correction >= 0.0
                    && p.length > p.interior_end_correction =>
            {
                ports.push((index, g));
            }
            _ => return Err("cavity modes: invalid vent inertia or aperture projection".into()),
        }
        let (rho, c) = (ins.gas.density, ins.gas.sound_speed);
        let k = 1.0 / ins.rate;
        let mut shape = Vec::with_capacity(nm);
        let mut kappa = Vec::with_capacity(nm);
        let mut wt2 = Vec::with_capacity(nm);
        let mut used = vec![false; nm];
        for md in &self.modes {
            if !(md.omega > 0.0
                && md.omega < PI * ins.rate
                && md.shape < nm
                && md.mean_square > 0.0
                && c > 0.0)
            {
                return Err(
                    "cavity modes: need a valid shape, positive norm and frequency below Nyquist"
                        .into(),
                );
            }
            let stiffness = rho * c * c / (self.volume * md.mean_square);
            let clock = (2.0 - 2.0 * (md.omega * k).cos()) / (k * k);
            if !(stiffness.is_finite() && stiffness > 0.0 && clock.is_finite() && clock > 0.0) {
                return Err("cavity modes: nonrepresentable stiffness or modal clock".into());
            }
            used[md.shape] = true;
            shape.push(md.shape);
            kappa.push(stiffness);
            wt2.push(clock);
        }
        let ns = used.iter().filter(|&&u| u).count();
        if used[..ns].contains(&false) {
            return Err("cavity modes: boundary shapes must be numbered consecutively".into());
        }
        // The existing stability check also assembles one shape Gram
        // matrix per moving surface, even for a single-node piston.
        if ns.saturating_mul(ns).saturating_mul(cavity.heads.len()) > MAX_PROJECTION_COEFFICIENTS {
            return Err("cavity modes: shape Gram matrices exceed coefficient budget".into());
        }
        let mut heads = vec![];
        let mut budget = MAX_PROJECTION_COEFFICIENTS;
        for &body in &cavity.heads {
            let b = &ins.bodies[body];
            budget = budget
                .checked_sub(ns.saturating_mul(b.n).saturating_add(nm))
                .ok_or("cavity modes: projection exceeds coefficient budget")?;
            let mut g = Vec::with_capacity(ns * b.n);
            for s in 0..ns {
                for i in 0..b.n {
                    g.push(weight(b, s, i));
                }
            }
            let sign: Vec<_> = (0..nm).map(|m| factor(b, m)).collect();
            if !g.iter().chain(&sign).all(|v| v.is_finite()) {
                return Err("cavity modes: nonrepresentable pressure projection".into());
            }
            heads.push((body, g, sign));
        }
        let mut sigma = vec![];
        let layers = if let Some(walls) = self.walls {
            let (mut sv, mut st) = (Vec::with_capacity(nm), Vec::with_capacity(nm));
            for (md, wall) in self.modes.iter().zip(walls) {
                // Integrating the squared mode and multiplying its mean by
                // volume may round differently. They describe one energy.
                let norm = self.volume * md.mean_square;
                if (wall.volume_sq - norm).abs() > 64.0 * f64::EPSILON * norm {
                    return Err("cavity modes: wall and pressure normalizations differ".into());
                }
                let (v, t, scale) = wall.terms(md.omega, &ins.gas)?;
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
        Ok(slot)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Port;

    // A square-section calibration chamber with one piston at each end.
    // The first longitudinal eigenfunction is a cos(pi z/L). Both pistons
    // move outward in their local positive coordinates.
    fn chamber(a: f64) -> (Instrument, PressureBasis) {
        let mut ins = Instrument::new(48_000.0);
        let (side, length) = (0.12, 0.5);
        let mut heads = Vec::new();
        for (z, sign) in [(0.0, -1.0), (length, 1.0)] {
            let mut piston = Body::point("piston", 0.02);
            piston.h = side;
            piston.origin[2] = z;
            piston.facing = sign;
            heads.push(ins.add(piston));
        }
        let volume = side * side * length;
        ins.cavities.push(Cavity {
            heads,
            volume,
            port: None,
        });
        let basis = PressureBasis {
            volume,
            modes: vec![PressureMode {
                omega: PI * ins.gas.sound_speed / length,
                mean_square: 0.5 * a * a,
                shape: 0,
            }],
            walls: None,
            aperture: None,
        };
        (ins, basis)
    }

    #[test]
    fn g1_g3_rectangular_pistons_exchange_pressure_independent_of_normalization() {
        for a in [1.0, -2.0] {
            let (mut ins, basis) = chamber(a);
            let slot = basis
                .attach(&mut ins, 0, |b, _, _| b.h * b.h * a, |b, _| -b.facing)
                .unwrap();
            let area = 0.12 * 0.12;
            let d = 1e-6;
            // Equal and opposite volume changes leave the lumped spring idle.
            for (b, x) in ins.bodies.iter_mut().zip([d, -d]) {
                b.w[0] = x;
                b.wp[0] = x;
            }
            let bulk = ins.gas.density * ins.gas.sound_speed.powi(2);
            let force = 4.0 * bulk * area * area * d / ins.cavities[0].volume;
            let phase = PI * ins.gas.sound_speed / (0.5 * ins.rate);
            ins.try_step(&mut []).unwrap();
            for (b, expected) in ins.bodies.iter().zip([-force, force]) {
                let reaction = b.mass[0] * (b.w[0] - b.wp[0]) * ins.rate.powi(2);
                assert!((reaction / expected - 1.0).abs() < 1e-10);
            }
            let air = &ins.air_modes[slot];
            let expected = 8.0 * (0.5 * phase).sin().powi(2) * a * area * d;
            assert!((air.x[0] / expected - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn g0_bad_wall_or_projection_preserves_vent_inertia() {
        let (mut ins, mut basis) = chamber(1.0);
        let port = Port::new(0.01, 0.002, [0.0, 0.0, 0.25], 1.0);
        let before = (port.length, port.interior_end_correction);
        ins.cavities[0].port = Some(port);
        // Side aperture centred on the pressure node.
        basis.aperture = Some(vec![0.0]);
        let side_integral = 0.5 * 4.0 * 0.12 * 0.5;
        let wall = WallIntegrals {
            volume_sq: 0.5 * basis.volume,
            surface_sq: 2.0 * 0.12 * 0.12 + side_integral,
            surface_grad: (PI / 0.5).powi(2) * side_integral,
        };
        let weight = |b: &Body, _: usize, _: usize| b.h * b.h;
        let sign = |b: &Body, _: usize| -b.facing;
        basis.walls = Some(vec![WallIntegrals {
            surface_grad: -1.0,
            ..wall
        }]);
        assert!(basis.clone().attach(&mut ins, 0, weight, sign).is_err());
        basis.walls = Some(vec![WallIntegrals {
            volume_sq: basis.volume,
            ..wall
        }]);
        assert!(basis.clone().attach(&mut ins, 0, weight, sign).is_err());
        basis.walls = Some(vec![wall]);
        assert!(
            basis
                .clone()
                .attach(&mut ins, 0, |_, _, _| f64::NAN, sign)
                .is_err()
        );
        let port = ins.cavities[0].port.as_ref().unwrap();
        assert_eq!((port.length, port.interior_end_correction), before);
        assert!(ins.air_modes.is_empty());
        let slot = basis.attach(&mut ins, 0, weight, sign).unwrap();
        assert!(ins.air_modes[slot].sigma[0] > 0.0);
        let port = ins.cavities[0].port.as_ref().unwrap();
        assert_eq!(port.length, before.0 - before.1);
        assert_eq!(port.interior_end_correction, 0.0);
    }
}
