//! Normal and tangential contact of parallel thin surfaces.

use crate::{Body, Contact, Friction, Instrument, Law};
use std::ops::Range;

/// Geometry and constitutive data at one pair of facing material points.
/// The normal law gives force per node pair, including its tributary area.
#[derive(Clone, Copy, Debug)]
pub struct FacePatch {
    pub lower_thickness_m: f64,
    pub upper_thickness_m: f64,
    /// Additional signed clearance from local surface relief [m].
    pub clearance_offset_m: f64,
    pub normal: Law,
    /// Dry Coulomb coefficient, independent of normal impact loss.
    pub friction: f64,
}

impl Instrument {
    /// Couple the upper face of `lower` to the lower face of `upper`.
    /// Both fields advance along +z on the same transverse lattice. The
    /// profile sees local [x,y] in metres at shared nodes, in upper-body
    /// order. Return `None` off the contact patch. Negative gap means
    /// initial compression. Returns the range of new normal contacts.
    ///
    /// Assemble before stepping. A rejected patch leaves both lists intact.
    pub fn attach_face_contacts(
        &mut self,
        lower: usize,
        upper: usize,
        profile: impl Fn([f64; 2]) -> Option<FacePatch>,
    ) -> Result<Range<usize>, String> {
        self.attach_faces(lower, upper, profile, false)
    }

    /// Sample contact at selected upper nodes on parallel +z surfaces with
    /// independent pitches and xy origins. The profile receives upper-local
    /// coordinates. Each normal law includes the upper sample's physical
    /// tributary area. A selected point must have complete support below it.
    /// Bilinear weights interpolate the lower midplane and its nodal rotations
    /// and distribute the corresponding normal loads and friction moments.
    pub fn attach_projected_face_contacts(
        &mut self,
        lower: usize,
        upper: usize,
        profile: impl Fn([f64; 2]) -> Option<FacePatch>,
    ) -> Result<Range<usize>, String> {
        self.attach_faces(lower, upper, profile, true)
    }

    fn attach_faces(
        &mut self,
        lower: usize,
        upper: usize,
        profile: impl Fn([f64; 2]) -> Option<FacePatch>,
        project: bool,
    ) -> Result<Range<usize>, String> {
        let (Some(a), Some(b)) = (self.bodies.get(lower), self.bodies.get(upper)) else {
            return Err("missing contact surface".into());
        };
        let surface = |s: &Body| {
            s.n > 1
                && s.xy.len() == s.n
                && s.rest_z.len() == s.n
                && s.h.is_finite()
                && s.h > 0.0
                && s.facing == 1.0
                && s.origin.iter().all(|v| v.is_finite())
        };
        if self.prepared || self.step_index != 0 || lower == upper || !surface(a) || !surface(b) {
            return Err("need two unstepped +z surfaces".into());
        }
        if !project && (a.h != b.h || a.origin[..2] != b.origin[..2]) {
            return Err("need matching grid pitch and xy origin".into());
        }
        let start = self.contacts.len();
        let mut normal = Vec::new();
        let mut shear = Vec::new();
        for (ib, &[x, y]) in b.xy.iter().enumerate() {
            let u = x + (b.origin[0] - a.origin[0]);
            let v = y + (b.origin[1] - a.origin[1]);
            let near = a.node_at(u, v);
            let exact = near.filter(|&i| a.xy.get(i) == Some(&[u, v]));
            if !project && exact.is_none() {
                if near.is_some() {
                    return Err("contact nodes do not coincide".into());
                }
                continue;
            }
            let Some(p) = profile([x, y]) else { continue };
            let trace = if let Some(i) = exact {
                vec![(i, 1.0)]
            } else {
                a.bilinear_footprint(u, v)
                    .ok_or_else(|| format!("unsupported lower face at [{u}, {v}] m"))?
            };
            let (ta, tb) = (p.lower_thickness_m, p.upper_thickness_m);
            let Law::Power { k, alpha, mu } = p.normal;
            let top = b.origin[2] + b.rest_z[ib];
            let bottom = a.origin[2] + trace.iter().map(|&(i, w)| w * a.rest_z[i]).sum::<f64>();
            let gap = top - bottom - 0.5 * (tb + ta) + p.clearance_offset_m;
            if !gap.is_finite()
                || ta <= 0.0
                || tb <= 0.0
                || !k.is_finite()
                || k <= 0.0
                || !alpha.is_finite()
                || alpha < 1.0
                || !mu.is_finite()
                || mu < 0.0
                || !p.friction.is_finite()
                || p.friction < 0.0
            {
                return Err(format!(
                    "invalid face geometry or contact law at [{x}, {y}] m"
                ));
            }
            let contact = Contact::new(
                trace.into_iter().map(|(i, w)| (lower, i, w)).collect(),
                vec![(upper, ib, 1.0)],
                gap,
                p.normal,
            );
            if p.friction > 0.0 {
                shear.push(Friction::from_patches(
                    &self.bodies,
                    start + normal.len(),
                    &contact.a,
                    ta,
                    &contact.b,
                    tb,
                    p.friction,
                ));
            }
            normal.push(contact);
        }
        if normal.is_empty() {
            return Err("no supported nodes in the selected contact patch".into());
        }
        self.contacts.extend(normal);
        self.frictions.extend(shear);
        Ok(start..self.contacts.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Edge, Nonlinear, PlateSpec};

    const STOP: FacePatch = FacePatch {
        lower_thickness_m: 0.001,
        upper_thickness_m: 0.002,
        clearance_offset_m: 0.0,
        normal: Law::Power {
            k: 4.0e6,
            alpha: 1.5,
            mu: 0.0,
        },
        friction: 0.2,
    };

    // A flexible diaphragm closing against a smaller backing plate.
    fn valve() -> Instrument {
        valve_on(0.01)
    }

    fn valve_on(lower_pitch: f64) -> Instrument {
        let mut model = Instrument::new(48_000.0);
        for (radius, t, z, grid) in [
            (0.035, 0.002, 0.00152, 0.01),
            (0.055, 0.001, 0.0, lower_pitch),
        ] {
            let spec = PlateSpec {
                radius,
                hole: 0.0,
                grid,
                edge: Edge::Clamped,
                thickness: &|_| t,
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
            let mut b = Body::plate_without_surface_loss("sheet", &spec).unwrap();
            b.origin[2] = z;
            model.add(b);
        }
        model
    }

    #[test]
    fn g3_diaphragm_stop_transfers_impulse_only_after_clearance_closes() {
        let mut model = valve();
        let dt = model.k();
        let u = model.bodies[0].node_at(0., 0.).unwrap();
        let l = model.bodies[1].node_at(0., 0.).unwrap();
        assert_ne!(l, u);
        model.bodies[1].wp.fill(-2.0 * dt);
        let mut open = model.clone();
        for (m, relief) in [(&mut model, 0.), (&mut open, 50e-6)] {
            let patch = FacePatch {
                clearance_offset_m: relief,
                ..STOP
            };
            m.attach_face_contacts(1, 0, |p| (p == [0.; 2]).then_some(patch))
                .unwrap();
            assert!((m.contacts[0].gap - (20e-6 + relief)).abs() < 1e-17);
            m.try_step(&mut []).unwrap();
        }
        assert_eq!(open.contacts[0].force, 0.0);
        let impulse = dt * model.contacts[0].force;
        assert!(impulse > 0.0);
        for (body, node, sign) in [(0, u, 1.0), (1, l, -1.0)] {
            let b = &model.bodies[body];
            let delta_v = (b.w[node] - open.bodies[body].w[node]) / dt;
            assert!((b.mass[node] * delta_v - sign * impulse).abs() < 1e-16);
        }
    }

    #[test]
    fn g3_offset_valve_preserves_force_moment_and_rotation_work() {
        let mut m = valve_on(0.0125);
        let (x, y) = (0.003125, -0.005);
        m.bodies[1].origin = [-x, -y, 0.0];
        // A sloping seat samples zero height directly below the upper centre.
        let seat = &mut m.bodies[1];
        for (z, &[u, v]) in seat.rest_z.iter_mut().zip(&seat.xy) {
            *z = 0.01 * (u - x) - 0.02 * (v - y);
        }
        let dt = m.k();
        m.bodies[1].wp.fill(-2.0 * dt);
        let centre = |p| (p == [0.; 2]).then_some(STOP);
        m.attach_projected_face_contacts(1, 0, centre).unwrap();
        assert_eq!(m.contacts[0].a.len(), 4);
        for axis in 0..2 {
            let arm: f64 = m.contacts[0]
                .a
                .iter()
                .map(|&(body, i, w)| {
                    let b = &m.bodies[body];
                    w * (b.origin[axis] + b.xy[i][axis])
                })
                .sum();
            assert!(arm.abs() < 1e-17);
        }
        assert!((m.contacts[0].gap - 20e-6).abs() < 1e-17);
        // Virtual work for a unit horizontal traction on an affine deflection.
        let rotation = |row: &[(usize, usize, f64)]| {
            row.iter()
                .map(|&(b, i, w)| {
                    let [u, v] = m.bodies[b].xy[i];
                    let slope = if b == 1 { 2. } else { -0.25 };
                    w * slope * (u - 3. * v)
                })
                .sum::<f64>()
        };
        let moment = 0.5 * (2. * STOP.lower_thickness_m - 0.25 * STOP.upper_thickness_m);
        assert!((rotation(&m.frictions[0].sx) - moment).abs() < 1e-17);
        assert!((rotation(&m.frictions[0].sy) + 3. * moment).abs() < 1e-17);
        let mut open = m.clone();
        open.contacts[0].gap += 50e-6;
        open.try_step(&mut []).unwrap();
        m.try_step(&mut []).unwrap();
        let impulse = dt * m.contacts[0].force;
        assert!(impulse > 0.0 && open.contacts[0].force == 0.0);
        for (body, sign) in [(0, 1.0), (1, -1.0)] {
            let b = &m.bodies[body];
            let mut total = 0.;
            for i in 0..b.n {
                total += b.mass[i] * (b.w[i] - open.bodies[body].w[i]) / dt;
            }
            assert!((total - sign * impulse).abs() < 1e-16);
        }
    }

    #[test]
    fn g0_bad_patch_cannot_leave_partial_connections() {
        let mut m = valve();
        assert!(m.attach_face_contacts(0, 0, |_| Some(STOP)).is_err());
        assert!(m.attach_face_contacts(1, 0, |_| None).is_err());
        let last = *m.bodies[0].xy.last().unwrap();
        let bad = FacePatch {
            friction: -0.1,
            ..STOP
        };
        assert!(
            m.attach_face_contacts(1, 0, |p| Some(if p == last { bad } else { STOP }))
                .is_err()
        );
        assert!(m.contacts.is_empty() && m.frictions.is_empty());
        m.bodies[0].origin[0] = 0.002;
        assert!(m.attach_face_contacts(1, 0, |_| Some(STOP)).is_err());
        assert!(
            m.attach_projected_face_contacts(0, 1, |_| Some(STOP))
                .is_err()
        );
        assert!(m.contacts.is_empty() && m.frictions.is_empty());
    }
}
