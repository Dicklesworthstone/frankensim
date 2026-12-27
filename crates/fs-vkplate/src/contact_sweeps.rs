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

/// One node of a footprint, with what its body makes of it in this step.
#[derive(Clone, Copy)]
struct Term {
    /// Index into the flat poses.
    place: usize,
    /// Index into the stretch energies: slot 0 stands for a body whose nodes answer alone, and nothing moves it.
    shared: usize,
    weight: f64,
    /// The node's way under a unit force on itself, and under one on the footprint.
    give: f64,
    way: f64,
    /// What the node's way adds to the shared number, and the node's way when that number moves by one.
    pull: f64,
    lean: f64,
}

/// One contact in this step.
#[derive(Clone, Copy)]
struct Touch {
    /// Where the terms of its two faces begin and end, and those of its friction's two directions once it has rubbed.
    faces: [usize; 3],
    slides: [usize; 3],
    friction: usize,
    /// What it gives way pressed and rubbed [m/N]: NaN until the surfaces meet, as most of a rim's never do in a step.
    give: [f64; 2],
    /// Where its slip is counted from.
    behind: [f64; 2],
    force: [f64; 3],
}

/// The step's footprints, laid out one after another: the sweeps read each of them several times.
#[derive(Clone, Default)]
pub(crate) struct Workspace {
    /// By body, how many of its nodes a contact may touch here: none where the joint solve is needed.
    limits: Vec<usize>,
    shared: Vec<Shared>,
    /// By body: where its nodes begin among `poses`, `usize::MAX` while untouched, and which of `shared` it moves.
    of: Vec<(usize, usize)>,
    /// The next places of the touched bodies' nodes, without what their shared numbers add.
    poses: Vec<f64>,
    terms: Vec<Term>,
    touches: Vec<Touch>,
    /// By contact, the friction that rides on it.
    friction: Vec<usize>,
}

type Terms = [(usize, usize, f64)];

/// What a footprint gives way under a unit force on itself [m/N].
fn compliance(terms: &[Term], shared: &[Shared]) -> f64 {
    let mut own = 0.0;
    let mut through = [(0, 0.0); 4];
    for t in terms {
        own += t.weight * t.weight * t.give;
        if t.shared != 0 {
            if let Some(slot) = through.iter_mut().find(|slot| slot.0 == t.shared || slot.0 == 0) {
                slot.0 = t.shared;
                slot.1 += t.weight * t.pull * t.give;
            }
        }
    }
    own - through.iter().take_while(|slot| slot.0 != 0).map(|&(s, sum)| sum * sum * shared[s].inverse).sum::<f64>()
}

impl Workspace {
    /// Lay two footprints out for this step, with the bodies they are the first to touch. Returns where they begin and end.
    fn lay(&mut self, bodies: &[Body], parts: [&Terms; 2], k: f64) -> [usize; 3] {
        let mut at = [self.terms.len(); 3];
        for (part, terms) in parts.into_iter().enumerate() {
            for &(b, i, weight) in terms {
                let body = &bodies[b];
                if self.of[b].0 == usize::MAX {
                    self.of[b] = (self.poses.len(), if body.sav { self.shared.len() } else { 0 });
                    self.poses.extend_from_slice(&body.wn);
                    if body.sav {
                        let own: f64 = body.g.iter().zip(&body.cf).map(|(g, c)| g * g * c[0]).sum();
                        self.shared.push(Shared { body: b, inverse: 1.0 / (4.0 + own), moved: 0.0 });
                    }
                }
                let ((start, shared), give) = (self.of[b], body.compliance(i, k));
                let (pull, lean) = if shared == 0 { (0.0, 0.0) } else { (body.g[i], body.g[i] * body.cf[i][0]) };
                self.terms.push(Term { place: start + i, shared, weight, give, way: give * weight, pull, lean });
            }
            at[part + 1] = self.terms.len();
        }
        at
    }

    /// The displacement a footprint reads at the forces applied so far.
    #[inline]
    fn read(&self, at: [usize; 3], part: usize) -> f64 {
        let mut sum = 0.0;
        for t in &self.terms[at[part]..at[part + 1]] { sum += t.weight * (self.poses[t.place] + t.lean * self.shared[t.shared].moved); }
        sum
    }

    /// Apply a force against the footprint.
    #[inline]
    fn push(&mut self, at: [usize; 3], part: usize, force: f64) {
        for t in &self.terms[at[part]..at[part + 1]] {
            let moved = t.way * force;
            self.poses[t.place] -= moved;
            let shared = &mut self.shared[t.shared];
            shared.moved += t.pull * moved * shared.inverse;
        }
    }

    /// How far the contact's faces are into each other.
    #[inline]
    fn depth(&self, slot: usize, gap: f64) -> f64 {
        let faces = self.touches[slot].faces;
        self.read(faces, 0) - self.read(faces, 1) - gap
    }

    /// What the contact gives way pressed.
    fn give(&mut self, slot: usize) -> f64 {
        let touch = &mut self.touches[slot];
        if touch.give[0].is_nan() { touch.give[0] = compliance(&self.terms[touch.faces[0]..touch.faces[2]], &self.shared); }
        touch.give[0]
    }

    /// Lay out what the contact rubs with, the first time in a step that it does.
    fn grip(&mut self, slot: usize, fr: &Friction, bodies: &[Body], k: f64) -> Touch {
        if self.touches[slot].give[1].is_nan() {
            let slides = self.lay(bodies, [&fr.sx, &fr.sy], k);
            let touch = &mut self.touches[slot];
            touch.slides = slides;
            touch.give[1] = compliance(&self.terms[slides[0]..slides[1]], &self.shared).max(compliance(&self.terms[slides[1]..slides[2]], &self.shared));
            touch.behind = [&fr.sx, &fr.sy].map(|terms| terms.iter().map(|&(b, i, w)| {
                let (now, before) = (bodies[b].w[i], bodies[b].wp[i]);
                w * (now + OLDER * (before - now))
            }).sum::<f64>());
        }
        self.touches[slot]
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
    work.limits.clear();
    work.limits.extend(bodies.iter().map(|body| {
        if !body.nonlocal_response() || (body.sav && body.air_mass == 0.0 && body.head_radiation.is_none()) { body.n } else { 0 }
    }));
    let within = |terms: &Terms| terms.iter().all(|&(b, i, _)| work.limits.get(b).is_some_and(|&n| i < n));
    if contacts.iter().any(|c| c.active && !(within(&c.a) && within(&c.b))) { return None; }
    let rubs = |fr: &Friction| fr.mu > 0.0 && contacts.get(fr.contact).is_some_and(|c| c.active);
    if frictions.iter().any(|fr| rubs(fr) && !(within(&fr.sx) && within(&fr.sy))) { return None; }
    if let Err(error) = contact_response::prepare::<false>(bodies, contacts, queue, normal, k) { return Some(Err(error)); }
    let count = normal.indices.len();
    applied.resize(frictions.len(), [0.0; 2]);
    // The friction that rides on each contact.
    work.friction.clear();
    work.friction.resize(contacts.len(), usize::MAX);
    for (index, fr) in frictions.iter_mut().enumerate() {
        fr.force = 0.0;
        fr.stuck = false;
        if fr.mu > 0.0 && contacts.get(fr.contact).is_some_and(|c| c.active) { work.friction[fr.contact] = index; }
    }
    work.of.clear();
    work.of.resize(bodies.len(), (usize::MAX, 0));
    work.shared.clear();
    work.shared.push(Shared::default());
    work.poses.clear();
    work.terms.clear();
    work.touches.clear();
    for (slot, &ci) in normal.indices.iter().enumerate() {
        let c = &contacts[ci];
        let (faces, friction, n) = (work.lay(bodies, [&c.a, &c.b], k), work.friction[ci], normal.previous_force[slot]);
        work.touches.push(Touch { faces, slides: [0; 3], friction, give: [f64::NAN; 2], behind: [0.0; 2], force: [n, 0.0, 0.0] });
        if n == 0.0 { continue; }
        work.push(faces, 0, n);
        work.push(faces, 1, -n);
        if let Some(fr) = frictions.get(friction) {
            let (slides, [x, y]) = (work.grip(slot, fr, bodies, k).slides, applied[friction].map(|last| -last));
            work.push(slides, 0, x);
            work.push(slides, 1, y);
            work.touches[slot].force = [n, x, y];
        }
    }
    let (mut spent, mut change) = (0, f64::INFINITY);
    while spent < sweeps.most && change > sweeps.tolerance {
        let hardest = work.touches.iter().map(|t| t.force[0]).fold(0.0, f64::max);
        change = 0.0;
        let mut most = hardest;
        for step in 0..count {
            let slot = if spent % 2 == 0 { step } else { count - 1 - step };
            let c = &contacts[normal.indices[slot]];
            let (depth, Touch { faces, friction, force: [n, x, y], .. }) = (work.depth(slot, c.gap), work.touches[slot]);
            // Two surfaces that were apart, are apart and carry nothing: all that follows would leave them so.
            if depth <= 0.0 && normal.previous[slot] <= 0.0 && [n, x, y] == [0.0; 3] { continue; }
            let give = work.give(slot);
            let now = pressed(c, normal.crush[slot].as_ref(), depth + give * n, give, n, normal.previous[slot], sweeps.tolerance, k);
            if now != n {
                work.push(faces, 0, now - n);
                work.push(faces, 1, n - now);
            }
            most = most.max(now);
            let mut moved = (now - n).abs();
            let mut held = [now, 0.0, 0.0];
            if now > 0.0 || x != 0.0 || y != 0.0 {
                if let Some(fr) = frictions.get_mut(friction) {
                    let Touch { slides, give: [_, shear], behind, .. } = work.grip(slot, fr, bodies, k);
                    let (sx, sy) = (work.read(slides, 0) - behind[0], work.read(slides, 1) - behind[1]);
                    let (mut tx, mut ty) = if shear > 0.0 { (x + sx / shear, y + sy / shear) } else { (0.0, 0.0) };
                    let (size, limit) = ((tx * tx + ty * ty).sqrt(), fr.mu * now);
                    fr.stuck = size <= limit;
                    if !fr.stuck { (tx, ty) = (tx * limit / size, ty * limit / size); }
                    fr.force = size.min(limit);
                    work.push(slides, 0, tx - x);
                    work.push(slides, 1, ty - y);
                    moved = moved.max((tx - x).abs()).max((ty - y).abs());
                    held = [now, tx, ty];
                }
            }
            work.touches[slot].force = held;
            change = change.max(moved);
        }
        change = if change == 0.0 { 0.0 } else { change / most.max(1e-9) };
        spent += 1;
    }
    for (body, &(start, _)) in bodies.iter_mut().zip(&work.of).filter(|(_, of)| of.0 != usize::MAX) {
        let n = body.wn.len();
        body.wn.copy_from_slice(&work.poses[start..start + n]);
    }
    for shared in work.shared[1..].iter().filter(|shared| shared.moved != 0.0) {
        let body = &mut bodies[shared.body];
        for ((next, g), c) in body.wn.iter_mut().zip(&body.g).zip(&body.cf) { *next += g * c[0] * shared.moved; }
    }
    applied.fill([0.0; 2]);
    let left = change / sweeps.tolerance;
    let mut report = SolveReport { newton_iterations: spent, normal_residual: left, friction_residual: left, ..Default::default() };
    for (slot, &ci) in normal.indices.iter().enumerate() {
        let Touch { friction, force: [n, x, y], .. } = work.touches[slot];
        if !(n.is_finite() && x.is_finite() && y.is_finite()) { return Some(Err(SolveError::InvalidResponse)); }
        let c = &mut contacts[ci];
        c.force = n;
        c.peak_force = c.peak_force.max(n);
        // A contact solved early in the last sweep has been moved by the later ones: its pose is read after all of them.
        c.d_now = work.depth(slot, c.gap);
        c.crush = normal.crush[slot];
        if let Some(fr) = frictions.get(friction) {
            applied[friction] = [-x, -y];
            if x == 0.0 && y == 0.0 { continue; } // no shear, no work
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
