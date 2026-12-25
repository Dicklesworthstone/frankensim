//! Many small contacts pressed and rubbing at once, solved one after another: tread blocks on a road, the leaves of
//! a spring, a lid's rim on its pot. Block Gauss-Seidel over the contacts (Jean, Comput. Methods Appl. Mech. Eng.
//! 177, 235, 1999): each takes its normal force from its own law and its friction from Coulomb's disk while the others
//! hold theirs, and the sweep repeats until no force moves by more than the tolerance. The last step's forces are the
//! first guess, so contacts that stay pressed need few sweeps.
//!
//! The joint Newton solve (`friction_response`) meets every law to ten digits and forms its linear systems anew at each
//! step. Here the pose always obeys the forces that were applied, so momentum is exact, and what the tolerance leaves
//! open is only how well each force meets its own law.
//!
//! Slip is read between the new place and the last two, the older one weighted by [`OLDER`]. At 1 that is the centred
//! velocity of the joint solve, which a stuck contact holds at zero while its surface goes on stepping to and fro at
//! half the clock; a little below 1 such stepping dies away, and slip itself changes by a part of the clock's step.
//! The price: in the step in which a surface turns round, its centred displacement may point the other way than this
//! slip while it is under a tenth of the last step's, and friction then gives that step a little energy back.
//! `friction_work_j` is booked with its sign, so such steps show in it; `dissipated_j` counts the heat alone.

use super::{Body, Contact, ContactQueue, Friction, contact_response};
use crate::contact_island::{SolveError, SolveReport as NormalReport};
use crate::friction_island::SolveReport;

/// Share of the older of the last two places in the slip, against the newer: a stuck surface's stepping to and fro
/// falls by this factor at each step.
const OLDER: f64 = 0.9;

/// How far to sweep over touching contacts at each step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactSweeps {
    /// Sweeps after which the forces are taken as they stand, at least one. The step's reports then carry the last
    /// change over the tolerance as their residual, above one where the sweeps did not settle.
    pub most: usize,
    /// The largest change of a force in the last sweep, as a part of the hardest pressed contact's force.
    pub tolerance: f64,
}

/// One body with a stretch energy: a force on it moves every node through one shared number.
#[derive(Clone, Copy, Default)]
struct Shared {
    body: usize,
    inverse: f64,
    moved: f64,
}

#[derive(Clone, Default)]
pub(crate) struct Workspace {
    shared: Vec<Shared>,
    /// Index into `shared` by body, `usize::MAX` for a body whose nodes answer alone.
    of: Vec<usize>,
    /// By contact slot: the friction that rides on it, its three compliances, and its forces [N].
    friction: Vec<usize>,
    give: Vec<[f64; 2]>,
    force: Vec<[f64; 3]>,
    pose: Vec<f64>,
}

type Terms = [(usize, usize, f64)];

impl Workspace {
    /// The displacement a footprint reads at the forces applied so far.
    #[inline]
    fn read(&self, bodies: &[Body], terms: &Terms) -> f64 {
        let mut sum = 0.0;
        for &(b, i, w) in terms {
            let body = &bodies[b];
            sum += w * match self.of[b] {
                usize::MAX => body.wn[i],
                s => body.wn[i] + body.g[i] * body.cf[i][0] * self.shared[s].moved,
            };
        }
        sum
    }

    /// Apply a force against the footprint.
    #[inline]
    fn push(&mut self, bodies: &mut [Body], terms: &Terms, force: f64, k: f64) {
        for &(b, i, w) in terms {
            let body = &mut bodies[b];
            let moved = body.compliance(i, k) * w * force;
            body.wn[i] -= moved;
            if self.of[b] != usize::MAX {
                let shared = &mut self.shared[self.of[b]];
                shared.moved += body.g[i] * moved * shared.inverse;
            }
        }
    }

    /// What a footprint gives way under a unit force on itself [m/N].
    fn compliance(&self, bodies: &[Body], sides: [&Terms; 2], k: f64) -> f64 {
        let mut own = 0.0;
        let mut through = [(usize::MAX, 0.0); 4];
        for &(b, i, w) in sides.into_iter().flatten() {
            let give = bodies[b].compliance(i, k);
            own += w * w * give;
            let s = self.of[b];
            if s != usize::MAX {
                if let Some(slot) = through.iter_mut().find(|t| t.0 == s || t.0 == usize::MAX) {
                    slot.0 = s;
                    slot.1 += w * bodies[b].g[i] * give;
                }
            }
        }
        own - through.iter().take_while(|t| t.0 != usize::MAX).map(|&(s, sum)| sum * sum * self.shared[s].inverse).sum::<f64>()
    }
}

/// The force of one contact whose penetration is `free` without it and falls by `give` per newton.
fn pressed(c: &Contact, crush: Option<&super::Crush>, free: f64, give: f64, start: f64, previous: f64, tolerance: f64, k: f64) -> f64 {
    if free <= 0.0 && previous <= 0.0 { return 0.0; }
    let mut force = start;
    for _ in 0..6 {
        let (value, slope) = contact_response::law(c, previous, crush, free - give * force, k);
        let next = (force - (force - value) / (1.0 + give * slope)).max(0.0);
        let close = (next - force).abs() <= 0.1 * tolerance * next;
        force = next;
        if close { return force; }
    }
    contact_response::composed_force(c, crush, free, give, previous, k)
}

/// Solve and publish one step's contacts, or `None` where a touched body answers through more than its nodes' own
/// inertia and one stretch energy (an air load), or a joint keeps a history: those need the joint solve.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve(
    bodies: &mut [Body],
    contacts: &mut [Contact],
    frictions: &mut [Friction],
    queue: &mut ContactQueue,
    normal: &mut contact_response::Workspace,
    work: &mut Workspace,
    applied: &mut Vec<[f64; 2]>,
    k: f64,
    sweeps: ContactSweeps,
) -> Option<Result<(NormalReport, SolveReport), SolveError>> {
    if sweeps.most == 0 || !(sweeps.tolerance > 0.0 && sweeps.tolerance.is_finite()) {
        return Some(Err(SolveError::InvalidInput("contact sweeps need at least one sweep and a positive tolerance")));
    }
    let of = |one: &Terms, other: &Terms, bodies: &[Body]| one.iter().chain(other).all(|&(b, i, _)| {
        bodies.get(b).is_some_and(|body| i < body.n
            && (!body.nonlocal_response() || (body.sav && body.air_mass == 0.0 && body.head_radiation.is_none())))
    });
    if contacts.iter().any(|c| c.active && !of(&c.a, &c.b, bodies)) { return None; }
    let rubs = |fr: &Friction| fr.mu > 0.0 && contacts.get(fr.contact).is_some_and(|c| c.active);
    if frictions.iter().any(|fr| rubs(fr) && !of(&fr.sx, &fr.sy, bodies)) { return None; }
    if let Err(error) = contact_response::prepare::<false>(bodies, contacts, queue, normal, k) { return Some(Err(error)); }
    let count = normal.indices.len();
    applied.resize(frictions.len(), [0.0; 2]);
    // The friction that rides on each contact, and the bodies that share a stretch energy.
    work.friction.clear();
    work.friction.resize(contacts.len(), usize::MAX);
    for (index, fr) in frictions.iter_mut().enumerate() {
        fr.force = 0.0;
        fr.stuck = false;
        if fr.mu > 0.0 && contacts.get(fr.contact).is_some_and(|c| c.active) { work.friction[fr.contact] = index; }
    }
    work.of.clear();
    work.of.resize(bodies.len(), usize::MAX);
    work.shared.clear();
    for (b, body) in bodies.iter().enumerate().filter(|(_, body)| body.sav) {
        let own: f64 = body.g.iter().zip(&body.cf).map(|(g, c)| g * g * c[0]).sum();
        work.of[b] = work.shared.len();
        work.shared.push(Shared { body: b, inverse: 1.0 / (4.0 + own), moved: 0.0 });
    }
    work.give.clear();
    work.force.clear();
    for slot in 0..count {
        let c = &contacts[normal.indices[slot]];
        let give = work.compliance(bodies, [&c.a, &c.b], k);
        let (mut shear, mut force) = (0.0, [normal.previous_force[slot], 0.0, 0.0]);
        if let Some(fr) = frictions.get(work.friction[normal.indices[slot]]) {
            shear = work.compliance(bodies, [&fr.sx, &[]], k).max(work.compliance(bodies, [&fr.sy, &[]], k));
            let last = applied[work.friction[normal.indices[slot]]];
            if force[0] > 0.0 { force = [force[0], -last[0], -last[1]]; }
        }
        work.give.push([give, shear]);
        work.force.push(force);
    }
    for slot in 0..count {
        let [n, x, y] = work.force[slot];
        if n == 0.0 { continue; }
        let c = &contacts[normal.indices[slot]];
        work.push(bodies, &c.a, n, k);
        work.push(bodies, &c.b, -n, k);
        if let Some(fr) = frictions.get(work.friction[normal.indices[slot]]) {
            work.push(bodies, &fr.sx, x, k);
            work.push(bodies, &fr.sy, y, k);
        }
    }
    work.pose.clear();
    work.pose.resize(count, 0.0);
    let (mut spent, mut change) = (0, f64::INFINITY);
    while spent < sweeps.most && change > sweeps.tolerance {
        let hardest = work.force.iter().map(|f| f[0]).fold(0.0, f64::max);
        change = 0.0;
        let mut most = hardest;
        for step in 0..count {
            let slot = if spent % 2 == 0 { step } else { count - 1 - step };
            let ci = normal.indices[slot];
            let c = &contacts[ci];
            let [n, x, y] = work.force[slot];
            let [give, shear] = work.give[slot];
            let free = work.read(bodies, &c.a) - work.read(bodies, &c.b) - c.gap + give * n;
            let now = pressed(c, normal.crush[slot].as_ref(), free, give, n, normal.previous[slot], sweeps.tolerance, k);
            if now != n {
                work.push(bodies, &c.a, now - n, k);
                work.push(bodies, &c.b, n - now, k);
            }
            most = most.max(now);
            let mut moved = (now - n).abs();
            let mut held = [now, 0.0, 0.0];
            if now > 0.0 || x != 0.0 || y != 0.0 {
                if let Some(fr) = frictions.get_mut(work.friction[ci]) {
                    let slip = |work: &Workspace, bodies: &[Body], terms: &Terms| {
                        work.read(bodies, terms) - terms.iter().map(|&(b, i, w)| {
                            let (now, before) = (bodies[b].w[i], bodies[b].wp[i]);
                            w * (now + OLDER * (before - now))
                        }).sum::<f64>()
                    };
                    let (sx, sy) = (slip(work, bodies, &fr.sx), slip(work, bodies, &fr.sy));
                    let (mut tx, mut ty) = if shear > 0.0 { (x + sx / shear, y + sy / shear) } else { (0.0, 0.0) };
                    let (size, limit) = ((tx * tx + ty * ty).sqrt(), fr.mu * now);
                    fr.stuck = size <= limit;
                    if !fr.stuck { (tx, ty) = (tx * limit / size, ty * limit / size); }
                    fr.force = size.min(limit);
                    work.push(bodies, &fr.sx, tx - x, k);
                    work.push(bodies, &fr.sy, ty - y, k);
                    moved = moved.max((tx - x).abs()).max((ty - y).abs());
                    held = [now, tx, ty];
                }
            }
            work.force[slot] = held;
            change = change.max(moved);
        }
        change = if change == 0.0 { 0.0 } else { change / most.max(1e-9) };
        spent += 1;
    }
    // A contact solved early in the last sweep has been moved by the later ones: read all of them at the end.
    for slot in 0..count {
        let c = &contacts[normal.indices[slot]];
        let pose = work.read(bodies, &c.a) - work.read(bodies, &c.b) - c.gap;
        work.pose[slot] = pose;
    }
    for shared in &work.shared {
        let body = &mut bodies[shared.body];
        if shared.moved != 0.0 {
            for ((next, g), c) in body.wn.iter_mut().zip(&body.g).zip(&body.cf) { *next += g * c[0] * shared.moved; }
        }
    }
    applied.fill([0.0; 2]);
    let left = change / sweeps.tolerance;
    let mut report = SolveReport { newton_iterations: spent, normal_residual: left, friction_residual: left, ..Default::default() };
    for (slot, &ci) in normal.indices.iter().enumerate() {
        let [n, x, y] = work.force[slot];
        if !(n.is_finite() && x.is_finite() && y.is_finite()) { return Some(Err(SolveError::InvalidResponse)); }
        let c = &mut contacts[ci];
        c.force = n;
        c.peak_force = c.peak_force.max(n);
        c.d_now = work.pose[slot];
        c.crush = normal.crush[slot];
        if let Some(fr) = frictions.get(work.friction[ci]) {
            applied[work.friction[ci]] = [-x, -y];
            let slip = |terms: &Terms| terms.iter().map(|&(b, i, w)| w * (bodies[b].wn[i] - bodies[b].wp[i])).sum::<f64>();
            let heat = 0.5 * (x * slip(&fr.sx) + y * slip(&fr.sy));
            report.friction_work_j -= heat;
            report.dissipated_j += heat.max(0.0);
        }
    }
    Some(Ok((NormalReport { newton_iterations: spent, force_residual: left, ..Default::default() }, report)))
}

#[cfg(test)]
mod tests {
    use super::ContactSweeps;
    use crate::{Body, Contact, Drive, Edge, FacePatch, Friction, Instrument, Law, Nonlinear, PlateSpec};

    const CLOSE: ContactSweeps = ContactSweeps { most: 200, tolerance: 1e-9 };

    #[test]
    fn a_crate_on_a_floor_slides_as_far_as_its_speed_allows_and_stays() {
        // v^2 / (2 mu g) with nothing entered but the weight, the speed and the coefficient.
        let (mass, mu, speed, g) = (4.0, 0.3, 1.2, 9.81);
        let mut m = Instrument::new(8000.0);
        m.contact_sweeps = Some(CLOSE);
        let (height, along, across) = (m.add(Body::point("height", mass)), m.add(Body::point("along", mass)), m.add(Body::point("across", mass)));
        let mut floor = Contact::new(vec![], vec![(height, 0, 1.0)], 0.0, Law::Power { k: 1e8, alpha: 1.5, mu: 0.5 });
        floor.active = true;
        m.contacts.push(floor);
        m.frictions.push(Friction { contact: 0, sx: vec![(along, 0, 1.0)], sy: vec![(across, 0, 1.0)], mu, force: 0.0, stuck: false });
        m.drives.push(Drive { body: height, node: 0, knots: vec![(0.0, -mass * g), (1e9, -mass * g)] });
        let sunk = (mass * g / 1e8_f64).powf(2.0 / 3.0);
        m.bodies[height].w[0] = -sunk;
        m.bodies[height].wp[0] = -sunk;
        let (ux, uy) = (0.6 * speed, 0.8 * speed);
        m.bodies[along].wp[0] = -ux * m.k();
        m.bodies[across].wp[0] = -uy * m.k();
        let stop = speed / (mu * g);
        for _ in 0..(1.5 * stop * 8000.0) as usize { m.try_step(&mut []).unwrap(); }
        let far = [m.bodies[along].w[0], m.bodies[across].w[0]];
        let way = speed * speed / (2.0 * mu * g);
        assert!((far[0].hypot(far[1]) / way - 1.0).abs() < 2e-3, "{far:?} m against {way}");
        assert!((far[0] / far[1] - ux / uy).abs() < 1e-6, "friction turned the crate aside");
        assert!(m.frictions[0].stuck);
        for _ in 0..200 {
            m.try_step(&mut []).unwrap();
            assert!((m.bodies[along].w[0] - far[0]).abs() < 1e-12, "it creeps by {:e} m", m.bodies[along].w[0] - far[0]);
        }
        assert!((m.contacts[0].force / (mass * g) - 1.0).abs() < 1e-3);
    }

    /// Two free lids, rim on rim, the upper one pulled down.
    fn lids(sweeps: Option<ContactSweeps>) -> Instrument {
        let mut m = Instrument::new(48_000.0);
        m.contact_sweeps = sweeps;
        for (z, up) in [(0.0, -1.0), (0.0012, 1.0)] {
            let spec = PlateSpec {
                radius: 0.09, hole: 0.0, grid: 0.018, edge: Edge::Free, thickness: &|_| 0.001,
                rest_height: &|r| up * 0.008 * (1.0 - (r / 0.09).powi(2)), young: 7e10, poisson: 0.33, density: 2700.0, tension: 0.0,
                bending: true, nonlinear: Nonlinear::VonKarman, t60: [(300.0, 2.0), (3000.0, 0.5)], support: Some((0.0, 0.03, 2e6, 2e3)), muffle: None,
            };
            let mut lid = Body::plate("lid", &spec).unwrap();
            lid.origin[2] = z;
            m.add(lid);
        }
        let centre = m.bodies[1].node_at(0.0, 0.0).unwrap();
        m.drives.push(Drive { body: 1, node: centre, knots: vec![(0.0, 0.0), (0.004, -60.0), (1e9, -60.0)] });
        let rim = FacePatch { lower_thickness_m: 0.001, upper_thickness_m: 0.001, clearance_offset_m: 0.0, normal: Law::Power { k: 1e9, alpha: 1.5, mu: 0.2 }, friction: 0.4 };
        m.attach_face_contacts(0, 1, |[x, y]| (x.hypot(y) > 0.07).then_some(rim)).unwrap();
        m
    }

    #[test]
    fn sweeps_that_do_not_settle_say_so_and_empty_controls_are_refused() {
        let worst = |sweeps| {
            let mut m = lids(Some(sweeps));
            (0..600).fold(0.0_f64, |most, _| {
                m.try_step(&mut []).unwrap();
                assert_eq!(m.contact_solve_report().force_residual, m.friction_solve_report().friction_residual);
                most.max(m.contact_solve_report().force_residual)
            })
        };
        assert!(worst(ContactSweeps { most: 1, tolerance: 1e-9 }) > 1.0, "one sweep cannot settle a rim");
        assert!(worst(ContactSweeps { most: 200, tolerance: 1e-3 }) <= 1.0);
        for wrong in [ContactSweeps { most: 0, tolerance: 1e-3 }, ContactSweeps { most: 9, tolerance: f64::NAN }, ContactSweeps { most: 9, tolerance: 0.0 }] {
            assert!(lids(Some(wrong)).try_step(&mut []).is_err(), "{wrong:?}");
        }
    }

    #[test]
    fn two_lids_pressed_rim_on_rim_move_as_the_joint_solve_moves_them() {
        let run = |sweeps| {
            let mut m = lids(sweeps);
            let centre = m.bodies[1].node_at(0.0, 0.0).unwrap();
            let (mut path, mut heat, mut rubbed) = (vec![], 0.0_f64, 0);
            for _ in 0..1200 {
                m.try_step(&mut []).unwrap();
                path.push(m.bodies[1].w[centre]);
                heat += m.friction_report.dissipated_j;
                rubbed += m.frictions.iter().filter(|f| f.force > 0.0).count();
            }
            assert!(rubbed > 1200, "the lids never rub");
            (path, heat, m.contacts.iter().map(|c| c.force).sum::<f64>())
        };
        let (exact, heat, load) = run(None);
        let largest = exact.iter().fold(0.0_f64, |a, x| a.max(x.abs()));
        for (sweeps, within) in [(CLOSE, 1e-4), (ContactSweeps { most: 12, tolerance: 1e-3 }, 1e-2)] {
            let (path, lost, pressed) = run(Some(sweeps));
            let apart = exact.iter().zip(&path).fold(0.0_f64, |a, (x, y)| a.max((x - y).abs()));
            assert!(apart < within * largest, "{sweeps:?}: {:.2e} of the travel apart", apart / largest);
            assert!((lost / heat - 1.0).abs() < 30.0 * within, "{sweeps:?}: {lost} J of heat against {heat}");
            assert!((pressed / load - 1.0).abs() < 30.0 * within, "{sweeps:?}: {pressed} N against {load}");
        }
    }
}
