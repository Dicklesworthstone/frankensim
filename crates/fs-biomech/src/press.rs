//! Small excursions of an articulated digit about a prepared grasp.
//! All quantities in SI, positive normal into the touched surface. Planar
//! flexion, no adhesion. The operator chooses a reach and muscle drives.
//! No music, pitch or duration of a touch is known to this module.

use std::f64::consts::PI;

use crate::pulp::{Relaxing, SeriesPad};

#[path = "grasp.rs"]
pub mod grasp;

/// Index to little finger, then thumb. All columns in mm.
///
/// * 0..3: [three lengths including the pad, p. 41](https://dergipark.org.tr/tr/download/article-file/5883851#page=5).
/// * 3..8: [deep (MCP, PIP, DIP) and superficial (MCP, PIP) moment arms,
///   Franko et al., table 1](https://doi.org/10.1016/j.jbiomech.2011.04.025).
/// * 8: assumed mean radius.
/// * 9..12: [radiographic phalanges, tables 1–3](https://journalmsr.com/radiological-analysis-of-finger-length-ratio-and-dimensional-profile-of-finger-anatomy-morphology/).
///
/// For the opposing thumb use assumed metacarpal and phalanx lengths,
/// [long and short flexor arms at CMC, MCP and IP, table III](https://graphics.cs.cmu.edu/nsp/course/16848-s22/lectures/03.humanHand.pdf#page=42).
/// The final three zeros indicate no radiographic thumb model.
pub const HAND_MM: [[f64; 12]; 5] = include!("../../../data/anatomy/human/press.json");

const fn bones(i: usize) -> [f64; 3] {
    let row = HAND_MM[i];
    [row[9], row[10], row[11]]
}

pub const BONES_MM: [[f64; 3]; 4] = [bones(0), bones(1), bones(2), bones(3)];

include!("../../../data/anatomy/human/pressing_tissue.rs");

/// Small-signal resistance (N s/m) of the supported pulp under a
/// nonnegative normal force (N). The assumed 25 ms relaxation time
/// multiplies the local tangent stiffness of the short-contact pad.
pub fn pad_impedance(force: f64) -> f64 {
    0.025 / PAD.compliance(force)
}

/// Reduction in fixed-end velocity reflection for a taut line bearing
/// on the pad. Supply positive line impedance (N s/m). This applies to
/// guided thread, a drive belt or a cable held against a support.
/// The caller supplies the actual share of the wave that hits the pad.
pub fn pad_return_loss(force: f64, line: f64) -> f64 {
    2. * line / (line + pad_impedance(force))
}

/// The same reduction where the pad holds the line against a hard rest:
/// a belt pressed onto its guide, a cable in a saddle, a cord under a thumb.
/// `seated` is the share (0 to 1) of the line's load that has reached the
/// rest. There the line ends on the rest, which does not give, and the pad
/// behind it takes up nothing. The mean returned wave is that of the rest
/// for this share and that of the free pad for what is left.
///
/// Measured: 134 plucks on four steel strings pressed onto an ebony board,
/// 860 partials, lose no more at the fingertip than at an open string's own
/// end (-0.03 dB a return, Iowa 2012, `cello-plucked-decay-iowa-2012.tsv`).
pub fn held_return_loss(force: f64, line: f64, seated: f64) -> f64 {
    (1. - seated.clamp(0., 1.)) * pad_return_loss(force, line)
}

/// Coupled finger joints and a two-layer pad for sliding along a surface under
/// load. The controller supplies the instantaneous contact geometry.
/// Use one state per digit even when a pad bears on two supports.
#[derive(Clone, Copy)]
pub struct Flexor {
    angle: [f64; 3],
    arms: [f64; 4],
    radius: f64,
    inertia: f64,
    curl: f64,
    speed: f64,
    pull: [f64; 4],
    loads: [f64; 4],
    recruited: bool,
    pub force: f64,
    pub seated: f64,
    pub contact_time: f64,
}

impl Flexor {
    /// The knuckle-to-contact distance is in the plane of the surface.
    /// Supply a finger index in 0..4 and the unloaded reach in metres.
    pub fn new(i: usize, reach: f64) -> Self {
        let mut state = Self {
            angle: [0.; 3],
            arms: [0.; 4],
            radius: 0.,
            inertia: 0.,
            curl: 0.,
            speed: 0.,
            pull: [0.; 4],
            loads: [0.; 4],
            recruited: false,
            force: 0.,
            seated: 0.,
            contact_time: 0.,
        };
        state.configure(i, reach);
        state
    }

    /// Short-contact model using the four paths of [Finger]. A spring
    /// switch, parallel belt guides and the triggers of a hand tool can
    /// all use this drive. Positive excursion shortens a resting tendon.
    /// The default [Self::new] uses one flexible cable and a passive return.
    pub fn recruited(i: usize, reach: f64) -> Self {
        Self {
            recruited: true,
            ..Self::new(i, reach)
        }
    }

    /// Change the unloaded posture without resetting activation or speed.
    /// Both work and displacement use the same contact Jacobian. Saturate
    /// the cosine at full extension in this reduced model.
    pub fn configure(&mut self, i: usize, r: f64) {
        let [a, b, c] = BONES_MM[i].map(|mm| mm * 0.001);
        let height = 0.031 - REST;
        let tip = 1.44_f64;
        let u = r - (c + 0.005) * tip.cos();
        let v = height - (c + 0.005) * tip.sin();
        let pip = ((u * u + v * v - a * a - b * b) / (2. * a * b))
            .clamp(-1., 1.)
            .acos();
        let base = v.atan2(u) - (b * pip.sin()).atan2(a + b * pip.cos());
        self.angle = [base, pip, tip - base - pip];
        let joints = [0., a * base.cos(), a * base.cos() + b * (base + pip).cos()];
        self.radius = 0.;
        let finger = Finger::from_card(std::array::from_fn(|j| HAND_MM[i][j] * 0.001), None, false)
            .expect("finger measurements in metres");
        self.arms = finger.excursions(CURL);
        self.inertia = 0.;
        let mut rate = 0.;
        for j in 0..3 {
            self.radius += (r - joints[j]) * CURL[j];
            rate += CURL[j];
            let centre = (joints[j] + joints.get(j + 1).copied().unwrap_or(r)) * 0.5;
            let jac = (0..=j).map(|k| (centre - joints[k]) * CURL[k]).sum::<f64>();
            let length = rate * BONES_MM[i][j] * 0.001;
            self.inertia += [0.011, 0.006, 0.004][j] * (jac * jac + length.powi(2) / 12.);
        }
        self.inertia += 0.006 * self.radius * self.radius;
    }

    pub fn angles(&self) -> [f64; 3] {
        std::array::from_fn(|j| self.angle[j] + self.curl * CURL[j])
    }

    /// Deep flexor tension in N.
    pub fn tension(&self) -> f64 {
        self.loads[0]
    }

    /// Tensile loads in N, ordered deep, superficial, extensor, intrinsic.
    pub fn tensions(&self) -> [f64; 4] {
        self.loads
    }

    /// Gap above the unloaded surface in metres. Use the same projected
    /// displacement as the contact solve, including recoil after release.
    pub fn clearance(&self) -> f64 {
        (REST - self.curl * self.radius).max(0.)
    }

    /// The parallel supports have combined stiffness in N/m, available
    /// travel in m and one or two contact patches. Effort (N per patch)
    /// is the requested squeeze beyond seating. Zero releases the finger.
    pub fn step(&mut self, stiffness: f64, gap: f64, effort: f64, pads: f64, dt: f64) {
        let goal = if effort > 0. {
            stiffness * gap / pads + effort
        } else {
            0.
        };
        self.touch(stiffness, gap, goal, pads, dt);
    }

    /// Request absolute load per patch (N), also below the seating force.
    /// A light touch can deflect a taut line without bottoming it out.
    pub fn touch(&mut self, stiffness: f64, gap: f64, goal: f64, pads: f64, dt: f64) {
        let seat = stiffness * gap;
        let [skin, pulp] = PAD.layers(goal);
        let travel = gap.min(goal * pads / stiffness);
        let bend = (REST + travel + (skin + pulp)) / self.radius;
        let mut torque = if self.recruited {
            // The normal reaction and each tendon have the same moment
            // arm for work as for excursion. On release the relaxing
            // extensor takes up its slack while the digit is still bent.
            let target = if goal > 0. {
                let needed = goal * pads * self.radius + self.restraint(bend);
                recruitment(self.arms, bend, needed)
            } else {
                [0.; 4]
            };
            let mut torque = 0.;
            for j in 0..4 {
                self.pull[j] += (target[j] - self.pull[j]) * (dt / 0.004);
                self.loads[j] = SERIES[j] * (self.pull[j] - self.curl * self.arms[j]).max(0.);
                torque += self.loads[j] * self.arms[j];
            }
            torque
        } else {
            let lever = self.arms[0];
            let target = if goal > 0. {
                bend * lever + (goal * pads * self.radius + 0.066 * bend) / (TENDON * lever)
            } else {
                0.
            };
            self.pull[0] += (target - self.pull[0]) * (dt / 0.004);
            self.loads[0] = TENDON * (self.pull[0] - self.curl * lever).max(0.);
            let mut torque = self.loads[0] * lever;
            if goal == 0. {
                torque -= 1.2 * self.curl;
            }
            torque
        };
        torque = self.after_restraint(torque, self.curl);
        let x = (self.curl * self.radius - REST).max(0.);
        let floating = PAD.force(x, pads / stiffness);
        self.force = if floating * pads <= seat {
            floating
        } else {
            PAD.force(x - gap, 0.)
        };
        self.seated = if seat > 0. {
            (self.force * pads / seat).min(1.)
        } else {
            0.
        };
        self.contact_time = if self.force > 0. {
            self.contact_time + dt
        } else {
            0.
        };
        torque -= self.radius * self.force * pads;
        let drag = 0.007
            + if x > 0. {
                7. * self.radius * self.radius
            } else {
                0.
            };
        self.speed = (self.inertia * self.speed + dt * torque) / (self.inertia + dt * drag);
        self.curl += dt * self.speed;
    }

    fn restraint(&self, curl: f64) -> f64 {
        -self.after_restraint(0., curl)
    }

    fn after_restraint(&self, mut torque: f64, curl: f64) -> f64 {
        for (j, ratio) in CURL.into_iter().enumerate() {
            let d = curl * ratio;
            let q = self.angle[j] + d;
            let over = q - q.clamp([-0.68, 0., -0.25][j], [1.55, 1.98, 1.48][j]);
            torque -= ratio * ([0.058, 0.036, 0.020][j] * d + 3.0 * over);
        }
        torque
    }
}

#[derive(Clone, Copy)]
pub struct Finger {
    pub length: [f64; 3],
    pub radius: f64,
    pub deep: [f64; 3],
    pub superficial: [f64; 2],
    /// The thumb chain starts one joint earlier, at the CMC.
    pub thumb: bool,
    /// Bearing on the palm side of the middle link, measured from
    /// the proximal interphalangeal joint along and normal to the bone.
    /// None uses the distal pulp instead.
    pub middle: Option<[f64; 2]>,
}

impl Finger {
    /// Geometry and tendon moment arms in metres, in link-card order.
    pub fn from_card(card: [f64; 9], middle: Option<[f64; 2]>, thumb: bool) -> Option<Self> {
        if !card.iter().all(|x| (0.001..0.1).contains(x)) {
            return None;
        }
        let [a, b, c, r, s, t, u, v, radius] = card;
        Some(Self {
            thumb,
            length: [a, b, c],
            radius,
            deep: [r, s, t],
            superficial: [u, v],
            middle,
        })
    }

    /// Relative joint angles at a specified normal distance below the
    /// knuckle. Flexion of the middle joint shortens the knuckle-tip
    /// chord monotonically in the permitted range. Solve for it before
    /// rotating the whole chain towards the contact.
    pub fn pose(&self, across: f64, down: f64) -> Option<[f64; 3]> {
        let [a, b, c] = self.length;
        let chord2 = across * across + down * down;
        if let Some([s, h]) = self.middle {
            // An eccentric point rigidly attached to link two. The
            // finger curls *over* the support. Its free distal link
            // still has mass and follows the DIP/PIP coupling.
            if !(across > 0. && 0. < s && s <= b && h > 0. && h <= self.radius) {
                return None;
            }
            let l = s.hypot(h);
            let cosine = (chord2 - a * a - l * l) / (2. * a * l);
            if cosine.abs() >= 1. {
                return None;
            }
            let elbow = cosine.acos();
            let pip = elbow - h.atan2(s);
            if !(0.0..=110_f64.to_radians()).contains(&pip) {
                return None;
            }
            let base = down.atan2(across) - (l * elbow.sin()).atan2(a + l * cosine);
            return Some([base, pip, COUPLING * pip]);
        }
        if !(across > 0. && down > 0. && chord2 < (a + b + c).powi(2)) {
            return None;
        }
        let end = |q: f64| {
            let (s, t) = q.sin_cos();
            let (u, v) = ((1. + COUPLING) * q).sin_cos();
            (a + b * t + c * v, b * s + c * u)
        };
        let (mut lo, mut hi) = (0., 110_f64.to_radians());
        let (x, y) = end(hi);
        if x * x + y * y > chord2 {
            return None;
        }
        for _ in 0..26 {
            let q = (lo + hi) / 2.;
            let (x, y) = end(q);
            if x * x + y * y > chord2 {
                lo = q;
            } else {
                hi = q;
            }
        }
        let pip = (lo + hi) / 2.;
        let (x, y) = end(pip);
        let base = down.atan2(across) - y.atan2(x);
        Some([base, pip, COUPLING * pip])
    }

    fn excursions(&self, derivative: [f64; 3]) -> [f64; 4] {
        // Thumb extension and opposition arms from the same Table III
        // as the two thumb flexors on the hand card.
        let (extensor, intrinsic) = if self.thumb {
            ([-0.0081, -0.0089, -0.0041], [0.0129, 0., 0.])
        } else {
            ([-0.0086, -0.0026, -0.0019], [0.010, -0.004, -0.002])
        };
        let moment = [
            self.deep,
            [self.superficial[0], self.superficial[1], 0.],
            extensor,
            intrinsic,
        ];
        moment.map(|r| (0..3).map(|j| r[j] * derivative[j]).sum::<f64>())
    }

    /// Linearise the linkage in the direction of travel, with the
    /// transverse position set by the arm. Joint rates follow from the
    /// inverse 2×2 contact Jacobian. Project segment inertia, ligament
    /// stiffness and tendon excursions onto the same coordinate.
    pub fn mechanics(&self, across: f64, down: f64) -> Option<Mechanics> {
        let q = self.pose(across, down)?;
        let mut angle = 0.;
        let links = std::array::from_fn::<_, 3, _>(|j| {
            angle += q[j];
            (self.length[j] * angle.cos(), self.length[j] * angle.sin())
        });
        let (dx, dy) = if self.middle.is_some() {
            // Rotate the offset from the PIP to the *bearing point*.
            (links[0].1 - down, across - links[0].0)
        } else {
            (
                -links[1].1 - (1. + COUPLING) * links[2].1,
                links[1].0 + (1. + COUPLING) * links[2].0,
            )
        };
        let det = -down * dy - across * dx;
        if det < 1e-6 {
            return None;
        }
        let derivative = [-dx / det, -down / det, -COUPLING * down / det];
        let (mut mass, mut dissipation, mut elastic, mut collagen) = (0., 0., 0., 0.);
        let (mut u, mut v, mut rate) = (0., 0., 0.);
        for j in 0..3 {
            let r = derivative[j];
            dissipation += VISCOUS[j] * r * r;
            elastic += LIGAMENT[j] * r * r;
            // Nonlinear end restraint by the joint capsule.
            collagen += 5. * LIGAMENT[j] * r.powi(4);
            rate += r;
            let (a, b) = (-rate * links[j].1, rate * links[j].0);
            let radius = self.radius * [1., 0.92, 0.8][j];
            let m = 1080. * PI * radius * radius * self.length[j];
            mass += m
                * ((u + a / 2.).powi(2)
                    + (v + b / 2.).powi(2)
                    + rate * rate * (self.length[j].powi(2) / 12. + radius * radius / 4.));
            u += a;
            v += b;
        }
        debug_assert!((-down * derivative[0] + dx * derivative[1]).abs() < 1e-6);
        debug_assert!((across * derivative[0] + dy * derivative[1] - 1.).abs() < 1e-6);
        let excursion = self.excursions(derivative);
        // Tensile drives alone must be able to press in this posture.
        if !excursion.iter().any(|&r| r > 0.) {
            return None;
        }
        let scale = self.radius / INDEX_RADIUS;
        let pad = Relaxing {
            relaxed: INDEX_PAD.relaxed * scale,
            transient: INDEX_PAD.transient * scale,
            cubic: INDEX_PAD.cubic / scale,
            limit_m: INDEX_PAD.limit_m * scale,
            ..INDEX_PAD
        };
        Some(Mechanics {
            mass,
            dissipation,
            elastic,
            collagen,
            excursion,
            pad,
            gain: None,
        })
    }
}

/// A line over a rigid backing. Zero tension lets a slack cord travel
/// freely down to the backing. Zero action gives a rigid grip. The pad
/// acts in series with the surface, as on a cable, belt or taut net.
#[derive(Clone, Copy, Debug)]
pub struct Surface {
    pub gap: f64,
    pub action: f64,
    pub tension: f64,
    pub left: f64,
    pub right: f64,
}

impl Surface {
    pub fn reaction(self, displacement: f64) -> f64 {
        self.tension
            * displacement
            * (1. / self.left.hypot(displacement) + 1. / self.right.hypot(displacement))
    }

    /// At a light touch only the two taut spans support the pad.
    /// Their reaction increases with travel until the backing takes
    /// the extra load. A rigid grip has zero travel at every load.
    fn travel(self, goal: f64) -> f64 {
        if goal >= self.reaction(self.action) {
            return self.action;
        }
        let (mut lo, mut hi) = (0., self.action);
        for _ in 0..24 {
            let x = (lo + hi) / 2.;
            if self.reaction(x) < goal {
                lo = x;
            } else {
                hi = x;
            }
        }
        (lo + hi) / 2.
    }

    fn touch(self, pad: Relaxing, movement: f64, memory: f64) -> Touch {
        let travel = movement - self.gap;
        if travel <= 0. {
            return Touch::default();
        }
        let force = pad.force(travel - self.action, memory, 0.);
        if force >= self.reaction(self.action) {
            // On a slack line both forces can be zero before seating.
            // Only travel beyond the backing compresses the pad.
            let displacement = travel.min(self.action);
            return Touch {
                force,
                displacement,
                depth: travel - displacement,
            };
        }
        // Unseated equilibrium, monotone even on a rapid withdrawal.
        let (mut lo, mut hi) = (0., travel.min(self.action));
        for _ in 0..24 {
            let x = (lo + hi) / 2.;
            if pad.force(travel - x, memory, 0.) > self.reaction(x) {
                lo = x;
            } else {
                hi = x;
            }
        }
        let displacement = (lo + hi) / 2.;
        Touch {
            force: self.reaction(displacement),
            displacement,
            depth: travel - displacement,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Touch {
    pub displacement: f64,
    pub depth: f64,
    pub force: f64,
}

#[derive(Clone, Copy)]
pub struct Mechanics {
    mass: f64,
    dissipation: f64,
    elastic: f64,
    collagen: f64,
    excursion: [f64; 4],
    pad: Relaxing,
    gain: Option<fn(f64) -> f64>,
}

impl Mechanics {
    /// For a loaded grip, scale active tension by a force–velocity
    /// curve. Its argument is the rate of change of path length [m/s],
    /// negative on shortening. Use unit gain at rest and nonnegative
    /// gain everywhere. A passive tendon alone has no such scaling.
    pub fn muscle(&mut self, gain: fn(f64) -> f64) {
        self.gain = Some(gain);
    }

    fn restraint(&self, y: f64) -> f64 {
        (self.elastic + self.collagen * y * y) * y
    }

    /// Inverse statics for the muscle command, before activation delay.
    /// The positive part gives tensile tendons only. The force actually
    /// transmitted must still emerge from the inertia and contact solve.
    pub fn command(self, surface: Surface, goal: f64) -> [f64; 4] {
        if goal <= 0. {
            return [0.; 4];
        }
        let depth = self.pad.indentation(goal, None, self.pad.limit_m, 22);
        let position = surface.gap + surface.travel(goal) + depth;
        let needed = self.restraint(position) + goal;
        recruitment(self.excursion, position, needed)
    }
}

// Least squared tendon tensions subject to balance and tensile force.
// Each excursion is per unit of the same coordinate as position, so
// needed is force for normal travel or torque for coupled rotation.
fn recruitment(excursion: [f64; 4], position: f64, needed: f64) -> [f64; 4] {
    let active = excursion.map(|r| if needed < 0. { r.min(0.) } else { r.max(0.) });
    let norm: f64 = active.map(|r| r.powi(2)).iter().sum();
    assert!(norm > 0.);
    std::array::from_fn(|j| {
        let pull = active[j] * needed / norm;
        // Negative commands lengthen the resting path of antagonists.
        excursion[j] * position + pull / SERIES[j]
    })
}

#[derive(Clone, Default)]
pub struct Motion {
    pub y: f64,
    pub speed: f64,
    memory: f64,
    excitation: [f64; 4],
    drive: [f64; 4],
    pub tension: [f64; 4],
}

impl Motion {
    /// One motor control frame, including all four contact substeps.
    pub fn millisecond(&mut self, system: Mechanics, surface: Surface, goal: f64) -> Touch {
        let command = system.command(surface, goal);
        let mut touch = Touch::default();
        for _ in 0..4 {
            touch = self.step(system, surface, command, 0.00025);
        }
        touch
    }

    /// Inverse, quasistatic support at an opposed pad. The grasp gives
    /// the compressive reaction. Recover its indentation and least-norm
    /// tensile effort. Keep the pulp relaxation across changes of load.
    /// This is a force balance, not a second prescribed grip force.
    pub fn support(&mut self, system: Mechanics, force: f64, dt: f64) -> Touch {
        let pad = system.pad;
        let depth = pad.indentation(force, Some(self.memory), pad.limit_m, 22);
        self.speed = (depth - self.y) / dt;
        self.y = depth;
        self.memory = pad.relax(self.memory, depth, dt);
        let effort = force + system.restraint(depth);
        let flex = system.excursion.map(|r| r.max(0.));
        let norm: f64 = flex.iter().map(|r| r * r).sum();
        self.tension = flex.map(|r| effort * r / norm);
        Touch {
            depth,
            displacement: 0.,
            force,
        }
    }

    fn push(&mut self, system: Mechanics, touch: Touch, half: f64) {
        let mut force = -system.restraint(self.y) - touch.force;
        for (j, r) in system.excursion.into_iter().enumerate() {
            self.tension[j] = SERIES[j] * (self.drive[j] - r * self.y).max(0.);
            if let Some(gain) = system.gain {
                self.tension[j] *= gain(-r * self.speed);
            }
            force += r * self.tension[j];
        }
        let drag = half * system.dissipation / 2.;
        self.speed = ((system.mass - drag) * self.speed + half * force) / (system.mass + drag);
    }

    /// Centred kick-drift-kick, with trapezoidal viscous damping in
    /// both half-kicks. Do not add dt*K as numerical damping: it can
    /// swallow the first impact entirely on a short touch.
    pub fn step(
        &mut self,
        system: Mechanics,
        surface: Surface,
        command: [f64; 4],
        dt: f64,
    ) -> Touch {
        let before = surface.touch(system.pad, self.y, self.memory);
        self.push(system, before, dt / 2.);
        self.y += self.speed * dt;
        for j in 0..4 {
            // Recruitment reaches the contractile element gradually.
            // Integrate the two first-order lags in cascade, using the
            // time-centred excitation as the input to the second.
            let change = (command[j] - self.excitation[j]) * dt / (0.005 + dt / 2.);
            let input = self.excitation[j] + change / 2.;
            self.excitation[j] += change;
            let tau = if input.abs() > self.drive[j].abs() {
                0.009
            } else {
                0.014
            };
            self.drive[j] += (input - self.drive[j]) * dt / (tau + dt / 2.);
        }
        let touch = surface.touch(system.pad, self.y, self.memory);
        let mean_depth = 0.5 * (before.depth + touch.depth);
        self.memory = system.pad.relax(self.memory, mean_depth, dt);
        let after = surface.touch(system.pad, self.y, self.memory);
        self.push(system, after, dt / 2.);
        after
    }
}

#[test]
fn g1_held_cable_dissipates_the_incident_minus_reflected_power() {
    for force in [0.05, 0.7, 2.4] {
        let travel = |p| PAD.layers(p).iter().sum::<f64>();
        let resistance = 0.025 * 2e-5 / (travel(force + 1e-5) - travel(force - 1e-5));
        for line in [0.12, 1.7, 45.] {
            let incident = 0.08;
            let reflected = incident * (pad_return_loss(force, line) - 1.);
            let flux = line * (incident * incident - reflected * reflected);
            let heat = resistance * (incident + reflected).powi(2);
            assert!(flux > 0. && (heat - flux).abs() < 1e-8 * flux);
        }
    }
}

/// A towing cable clamped by a soft jaw onto a steel saddle. It rattles: for
/// some of the time it lies on the saddle and returns the wave whole, for the
/// rest it hangs in the jaw. The mean of the two returned waves, counted
/// event by event, is the law. Fully down it keeps everything, and no share
/// can hand back more than came.
#[test]
fn g1_a_cable_on_a_hard_saddle_keeps_its_wave() {
    for force in [0.05, 0.7, 2.4] {
        for line in [0.12, 1.7, 45.] {
            let resistance = pad_impedance(force);
            let hanging = (line - resistance) / (line + resistance);
            for down in 0..=20 {
                let returned: f64 = (0..20)
                    .map(|k| if k < down { -1. } else { hanging })
                    .sum::<f64>()
                    / 20.;
                let loss = held_return_loss(force, line, f64::from(down) / 20.);
                assert!((loss - 1. - returned).abs() < 1e-12);
                assert!((loss - 1.).abs() <= 1.);
            }
            assert_eq!(held_return_loss(force, line, 1.), 0.);
        }
    }
}
