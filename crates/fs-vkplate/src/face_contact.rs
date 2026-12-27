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

/// The smoothest closed curve through heights taken at equal steps round a circle, the first at angle 0: the relief
/// of a flange, a lid's lip or a wheel's tread as a dial gauge reads it in so many places. Its value at `angle` [rad].
pub fn round_the_rim(heights: &[f64], angle: f64) -> f64 {
    let count = heights.len();
    let mean = heights.iter().sum::<f64>() / count.max(1) as f64;
    let step = std::f64::consts::TAU / count.max(1) as f64;
    // A place's share of the curve at an angle `a` from it: the waves of 1 to count/2 turns, each counted twice, the
    // last of an even count once.
    let share = |a: f64| -> f64 {
        (1..=count / 2)
            .map(|turns| if 2 * turns == count { 1.0 } else { 2.0 } * (turns as f64 * a).cos())
            .sum::<f64>()
            / count as f64
    };
    mean + heights.iter().enumerate().map(|(i, z)| (z - mean) * share(angle - step * i as f64)).sum::<f64>()
}

/// A place on a thin sheet read through its nodes: how much each counts in the height there, and in the two slopes.
type SheetTrace = [Vec<(usize, f64)>; 3];

impl Body {
    /// The height and the slopes of the sheet at a place on it or just past its last nodes, as weights on the nodes
    /// around: the plane that fits them best, nearer ones counting more. A sheet that lies in a plane is read exactly
    /// wherever the place is, so a load handed back through the same weights keeps its force and both its moments.
    /// None where fewer than three nodes off one line are in reach.
    fn plane_trace(&self, x: f64, y: f64) -> Option<SheetTrace> {
        let reach = 2.2;
        let near: Vec<(usize, [f64; 3], f64)> = self.xy.iter().enumerate().filter_map(|(i, p)| {
            let (dx, dy) = ((p[0] - x) / self.h, (p[1] - y) / self.h);
            let left = 1.0 - (dx * dx + dy * dy) / (reach * reach);
            (left > 0.0).then(|| (i, [1.0, dx, dy], left * left))
        }).collect();
        let mut m = [[0.0_f64; 3]; 3];
        for (_, at, weight) in &near {
            for (row, a) in m.iter_mut().zip(at) {
                for (entry, b) in row.iter_mut().zip(at) { *entry += weight * a * b; }
            }
        }
        let minor = |r: usize, c: usize| {
            let (r1, r2, c1, c2) = ((r + 1) % 3, (r + 2) % 3, (c + 1) % 3, (c + 2) % 3);
            m[r1][c1] * m[r2][c2] - m[r1][c2] * m[r2][c1]
        };
        let det: f64 = (0..3).map(|c| m[0][c] * minor(0, c)).sum();
        if near.len() < 3 || !(det > 1e-9 * m[0][0].powi(3)) { return None; }
        // The matrix is symmetric, so its cofactors need no transposition.
        let read = |row: usize, unit: f64| -> Vec<(usize, f64)> {
            let back = [0, 1, 2].map(|c| minor(row, c) / det * unit);
            near.iter().map(|(i, at, weight)| (*i, weight * (back[0] * at[0] + back[1] * at[1] + back[2] * at[2]))).collect()
        };
        Some([read(0, 1.0), read(1, 1.0 / self.h), read(2, 1.0 / self.h)])
    }
}

/// `count` places at equal steps round a circle [m], each standing for the arc half way to its neighbours; the first
/// half a step from the x axis, so that none is favoured by a grid's own axes.
#[must_use]
pub fn places_round(radius: f64, count: usize) -> Vec<[f64; 2]> {
    let step = std::f64::consts::TAU / count.max(1) as f64;
    (0..count).map(|i| step * (i as f64 + 0.5)).map(|a| [radius * a.cos(), radius * a.sin()]).collect()
}

impl Instrument {
    /// Lay relief on the contacts already set between two faces: `relief` takes the upper face's own [x, y] and gives
    /// the clearance added there [m]. No flange, lid or pair of rims is flat to the last tenth of a millimetre, and
    /// pressed faces that touch in some places only can still slip and strike in the others.
    ///
    /// Assemble before stepping. Returns how many contacts there are between the two.
    ///
    /// # Errors
    /// A model that has stepped, relief that is not finite, or no contact between the two faces.
    pub fn add_face_relief(&mut self, lower: usize, upper: usize, relief: impl Fn([f64; 2]) -> f64) -> Result<usize, String> {
        if self.prepared || self.step_index != 0 {
            return Err("relief belongs to faces that have not moved yet".into());
        }
        let mut found = Vec::new();
        for (i, c) in self.contacts.iter().enumerate() {
            let on = |side: &[(usize, usize, f64)], body: usize| !side.is_empty() && side.iter().all(|&(b, _, _)| b == body);
            if on(&c.b, upper) && on(&c.a, lower) {
                // A contact at a node is at that node; one between nodes is where its weights balance.
                let at = match c.b.as_slice() {
                    &[(_, node, _)] => self.bodies[upper].xy[node],
                    spread => [0, 1].map(|axis| spread.iter().map(|&(_, node, w)| w * self.bodies[upper].xy[node][axis]).sum()),
                };
                let rise = relief(at);
                if !rise.is_finite() {
                    return Err(format!("relief of {rise} m at {at:?} m"));
                }
                found.push((i, rise));
            }
        }
        if found.is_empty() {
            return Err("no contact between these two faces".into());
        }
        for &(i, rise) in &found {
            self.contacts[i].gap += rise;
        }
        Ok(found.len())
    }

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

    /// Let the upper face of `lower` and the lower face of `upper` meet along a line: the rims of two lids pressed
    /// together, a cover on its seat, a flange on a pipe's end. `line` holds places of it in `upper`'s own [x, y] [m],
    /// close enough together to stand for the line; `patch` gives each the law and the friction of its share of the
    /// length, and as its clearance the whole distance between the two faces there at rest [m], negative where they
    /// start pressed. The places need no node of either grid, and the grids may differ.
    ///
    /// Faces that touch at shared nodes ([`Instrument::attach_face_contacts`]) meet along a line only where the
    /// lattice happens to run through it: a few places, and between them stretches of rim that are free to move.
    ///
    /// Assemble before stepping. A refused line leaves both lists as they were. Returns the new contacts' range.
    ///
    /// # Errors
    /// A model that has stepped, one body named twice, an empty line, a place out of either sheet's reach, or a law,
    /// thickness, friction or clearance that is not physical.
    pub fn attach_line_contacts(
        &mut self,
        lower: usize,
        upper: usize,
        line: &[[f64; 2]],
        patch: impl Fn([f64; 2]) -> FacePatch,
    ) -> Result<Range<usize>, String> {
        let (Some(a), Some(b)) = (self.bodies.get(lower), self.bodies.get(upper)) else {
            return Err("missing contact surface".into());
        };
        let flat = |s: &Body| s.n > 1 && s.xy.len() == s.n && s.h > 0.0 && s.facing == 1.0;
        if self.prepared || self.step_index != 0 || lower == upper || !flat(a) || !flat(b) || line.is_empty() {
            return Err("need two unstepped +z surfaces and a line on both".into());
        }
        let start = self.contacts.len();
        let (mut normal, mut shear) = (Vec::with_capacity(line.len()), Vec::new());
        for &[x, y] in line {
            let p = patch([x, y]);
            let Law::Power { k, alpha, mu } = p.normal;
            let physical = |v: f64, least: f64| v.is_finite() && v >= least;
            if !(physical(p.lower_thickness_m, f64::MIN_POSITIVE) && physical(p.upper_thickness_m, f64::MIN_POSITIVE)
                && physical(k, f64::MIN_POSITIVE) && physical(alpha, 1.0) && physical(mu, 0.0)
                && physical(p.friction, 0.0) && p.clearance_offset_m.is_finite())
            {
                return Err(format!("invalid contact at [{x}, {y}] m"));
            }
            let under = [x + (b.origin[0] - a.origin[0]), y + (b.origin[1] - a.origin[1])];
            let (Some([low, low_x, low_y]), Some([high, high_x, high_y])) = (a.plane_trace(under[0], under[1]), b.plane_trace(x, y)) else {
                return Err(format!("a sheet does not reach [{x}, {y}] m"));
            };
            if p.friction > 0.0 {
                // The faces slip by half of each thickness times its sheet's slope (see `Friction`).
                let slip = |low: &[(usize, f64)], high: &[(usize, f64)]| -> Vec<(usize, usize, f64)> {
                    let side = |body: usize, t: f64, trace: &[(usize, f64)]| -> Vec<(usize, usize, f64)> {
                        trace.iter().map(|&(i, w)| (body, i, 0.5 * t * w)).collect()
                    };
                    [side(lower, p.lower_thickness_m, low), side(upper, p.upper_thickness_m, high)].concat()
                };
                shear.push(Friction {
                    contact: start + normal.len(),
                    sx: slip(&low_x, &high_x),
                    sy: slip(&low_y, &high_y),
                    mu: p.friction,
                    force: 0.0,
                    stuck: false,
                });
            }
            normal.push(Contact::new(
                low.into_iter().map(|(i, w)| (lower, i, w)).collect(),
                high.into_iter().map(|(i, w)| (upper, i, w)).collect(),
                p.clearance_offset_m,
                p.normal,
            ));
        }
        self.contacts.extend(normal);
        self.frictions.extend(shear);
        Ok(start..self.contacts.len())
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
    fn g0_a_curve_round_a_rim_meets_every_height_and_a_pure_wave_exactly() {
        let tau = std::f64::consts::TAU;
        for count in [1, 2, 3, 8, 11] {
            let heights: Vec<f64> = (0..count).map(|i| ((7 * i * i + 3) % 11) as f64 * 1e-5).collect();
            for (i, z) in heights.iter().enumerate() {
                let met = round_the_rim(&heights, tau * i as f64 / count as f64);
                assert!((met - z).abs() < 1e-15, "{count} heights, place {i}: {met} for {z}");
            }
        }
        // Three lobes seen in ten places are three lobes everywhere between them.
        let lobes = |a: f64| 2e-4 + 1e-4 * (3.0 * a - 0.7).cos();
        let seen: Vec<f64> = (0..10).map(|i| lobes(tau * i as f64 / 10.0)).collect();
        for i in 0..97 {
            let a = tau * i as f64 / 97.0;
            assert!((round_the_rim(&seen, a) - lobes(a)).abs() < 1e-15);
        }
    }

    #[test]
    fn g3_a_lid_with_relief_first_meets_its_seat_at_the_high_places() {
        let mut model = valve();
        let flat: Vec<f64> = {
            let mut m = model.clone();
            m.attach_face_contacts(1, 0, |_| Some(STOP)).unwrap();
            m.contacts.iter().map(|c| c.gap).collect()
        };
        assert!(model.add_face_relief(1, 0, |_| 0.0).is_err(), "nothing touches yet");
        model.attach_face_contacts(1, 0, |_| Some(STOP)).unwrap();
        // Two lobes: high places on the x axis, 60 um of clearance on the y axis.
        let two = |[x, y]: [f64; 2]| if x == 0.0 && y == 0.0 { 30e-6 } else { round_the_rim(&[0.0, 60e-6, 0.0, 60e-6], y.atan2(x)) };
        assert_eq!(model.add_face_relief(1, 0, two).unwrap(), flat.len());
        for (c, was) in model.contacts.iter().zip(&flat) {
            let at = model.bodies[0].xy[c.b[0].1];
            assert!((c.gap - was - two(at)).abs() < 1e-18);
        }
        assert!(model.add_face_relief(1, 0, |_| f64::NAN).is_err());
        assert!(model.add_face_relief(0, 1, two).is_err(), "the faces are named the other way round");
        // The seat rises 2 um a step, from 20 um below the lid: the x axis meets it first, the y axis 60 um later.
        let dt = model.k();
        model.bodies[1].wp.fill(-0.1 * dt);
        let mut touched = [0.0_f64; 2];
        while model.contacts.iter().all(|c| c.force == 0.0) {
            model.step(&mut []);
            assert!(model.step_index < 200, "nothing ever touched");
        }
        for _ in 0..3 {
            for c in &model.contacts {
                let [x, y] = model.bodies[0].xy[c.b[0].1];
                touched[0] += if y == 0.0 && x != 0.0 { c.force } else { 0.0 };
                touched[1] += if x == 0.0 && y != 0.0 { c.force } else { 0.0 };
            }
            model.step(&mut []);
        }
        assert!(touched[0] > 0.0 && touched[1] == 0.0, "{touched:?}");
        assert!(model.add_face_relief(1, 0, two).is_err(), "it has moved");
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

    /// A round steel cover on a heavy seat, pressed at its middle until it lies still: how far the middle has gone
    /// down below the rim [m]. `seat` lays the contacts.
    fn pressed_cover(pitch: f64, seat: impl Fn(&mut Instrument, f64)) -> f64 {
        let (radius, t, young, nu, density) = (0.30, 0.012, 2.0e11, 0.3, 7850.0);
        let sheet = |grid: f64, t: f64, young: f64, density: f64| {
            let spec = PlateSpec {
                radius: radius + if t > 0.02 { 0.06 } else { 0.0 }, hole: 0.0, grid, edge: Edge::Free, thickness: &|_| t, rest_height: &|_| 0.0,
                young, poisson: nu, density, tension: 0.0, bending: true, nonlinear: Nonlinear::None,
                t60: [(0.0, 0.0); 2], support: None, muffle: None,
            };
            Body::plate_without_surface_loss("sheet", &spec).unwrap()
        };
        let mut model = Instrument::new(240_000.0);
        // The seat is so heavy and stiff that it stays where it is within the time looked at.
        let mut ground = sheet(0.04, 0.2, 2.0e11, 7.85e7);
        ground.origin[2] = -0.106;
        let ground = model.add(ground);
        let mut cover = sheet(pitch, t, young, density);
        cover.s0.fill(400.0);
        let cover = model.add(cover);
        assert_eq!((ground, cover), (0, 1));
        seat(&mut model, radius);
        let middle = model.bodies[cover].node_at(0.0, 0.0).unwrap();
        let load = 2000.0;
        model.drives.push(crate::Drive { body: cover, node: middle, knots: vec![(0.0, 0.0), (0.02, -load), (1e9, -load)] });
        for _ in 0..24_000 { model.step(&mut []); }
        let borne: f64 = model.contacts.iter().map(|c| c.force).sum();
        assert!((borne / load - 1.0).abs() < 0.01, "the seat bears {borne} N of {load}");
        let rim: f64 = places_round(radius, 60).iter()
            .map(|p| model.bodies[cover].plane_trace(p[0], p[1]).unwrap()[0].iter().map(|&(i, w)| w * model.bodies[cover].w[i]).sum::<f64>())
            .sum::<f64>() / 60.0;
        rim - model.bodies[cover].w[middle]
    }

    /// Oracle: a manhole cover lies on its seat all round, and a load at its middle bends it as Timoshenko's plate on a
    /// simple support, F a^2 (3 + nu) / (16 pi D (1 + nu)), in the limit of a fine grid. A free sheet counts its bending
    /// only at nodes with all their neighbours, so its rim is too soft by about the pitch over the radius. The same cover
    /// solved at rest, apart from this code, goes down 1.1256, 1.0712, 1.0432, 1.0281 and 1.0160 times Timoshenko's
    /// way at pitches of 27, 20.5, 13.7, 10.3 and 6.9 mm. The two coarsest are asked for here.
    #[test]
    fn g2_a_cover_on_its_seat_bends_as_a_plate_on_a_simple_support() {
        let (radius, t, young, nu) = (0.30_f64, 0.012_f64, 2.0e11, 0.3);
        let stiffness = young * t.powi(3) / (12.0 * (1.0 - nu * nu));
        let exact = 2000.0 * radius * radius * (3.0 + nu) / (16.0 * std::f64::consts::PI * stiffness * (1.0 + nu));
        let patch = |share: f64| FacePatch {
            lower_thickness_m: 0.2, upper_thickness_m: 0.012, clearance_offset_m: 0.0,
            normal: Law::Power { k: 4.0e12 * share, alpha: 1.5, mu: 0.0 }, friction: 0.0,
        };
        for (pitch, share) in [(0.027, 1.1256), (0.0205, 1.0712)] {
            let given = pressed_cover(pitch, |model, radius| {
                let line = places_round(radius, 72);
                model.attach_line_contacts(0, 1, &line, |_| patch(1.0 / 72.0)).unwrap();
            });
            assert!((given / (share * exact) - 1.0).abs() < 0.005, "pitch {pitch}: {given:e} m against {share} of {exact:e} m");
        }
    }

    #[test]
    fn g0_a_place_past_the_last_node_reads_any_plane_exactly_and_loads_keep_their_moments() {
        let model = valve();
        let sheet = &model.bodies[1];
        let plane = |x: f64, y: f64| 3e-4 - 0.02 * x + 0.05 * y;
        for at in places_round(0.055, 17) {
            let [height, along_x, along_y] = sheet.plane_trace(at[0], at[1]).unwrap();
            let read = |trace: &[(usize, f64)]| trace.iter().map(|&(i, w)| w * plane(sheet.xy[i][0], sheet.xy[i][1])).sum::<f64>();
            assert!((read(&height) - plane(at[0], at[1])).abs() < 1e-15);
            assert!((read(&along_x) + 0.02).abs() < 1e-12 && (read(&along_y) - 0.05).abs() < 1e-12);
            let moment = |c: usize| height.iter().map(|&(i, w)| w * sheet.xy[i][c]).sum::<f64>();
            assert!((moment(0) - at[0]).abs() < 1e-14 && (moment(1) - at[1]).abs() < 1e-14);
        }
        assert!(sheet.plane_trace(0.09, 0.0).is_none(), "nothing of the sheet is near");
    }

    #[test]
    fn a_line_out_of_reach_or_with_a_bad_law_is_refused_whole_and_relief_finds_its_places() {
        let mut m = valve();
        let line = places_round(0.034, 12);
        assert!(m.attach_line_contacts(1, 0, &[], |_| STOP).is_err());
        assert!(m.attach_line_contacts(0, 0, &line, |_| STOP).is_err());
        assert!(m.attach_line_contacts(1, 0, &[line[0], [0.08, 0.0]], |_| STOP).is_err());
        for bad in [FacePatch { friction: -0.1, ..STOP }, FacePatch { clearance_offset_m: f64::NAN, ..STOP }, FacePatch { upper_thickness_m: 0.0, ..STOP }] {
            let last = line[11];
            assert!(m.attach_line_contacts(1, 0, &line, |p| if p == last { bad } else { STOP }).is_err());
        }
        assert!(m.contacts.is_empty() && m.frictions.is_empty());
        assert_eq!(m.attach_line_contacts(1, 0, &line, |_| FacePatch { clearance_offset_m: 1e-4, ..STOP }).unwrap(), 0..12);
        assert_eq!((m.frictions.len(), m.frictions[5].contact), (12, 5));
        let lobes = |[x, y]: [f64; 2]| 2e-5 * (1.0 + (2.0 * y.atan2(x)).cos());
        assert_eq!(m.add_face_relief(1, 0, lobes).unwrap(), 12);
        for (c, &at) in m.contacts.iter().zip(&line) {
            assert!((c.gap - 1e-4 - lobes(at)).abs() < 1e-15);
        }
    }
}
