//! A pivoted, tensioned web crossing one moving support. A spring
//! scraper, a belt on a guide roller and a wire-brush carrier all
//! exchange normal momentum through this port. Small rotations, SI.
//!
//! Use the two actual elastic strips for compliance. Their moving seats
//! track clearance against the opposing guide. A separate spring for
//! the static sag would count the same stretch twice.
use crate::RATE;
use crate::moving_span::{Contact, MovingSpan};
use crate::wave_ports::DampedMode;
use fs_biomech::rocker::{Pivot, Rocker};

/// The carrier rotates about the handle. Positive angle lifts the strip.
/// Its inertia includes the material carried in rigid rotation. Neglect
/// the inertial cross term between that rotation and local strip flexure.
#[derive(Clone)]
pub struct RockingGuide {
    bar: Rocker,
    pivot: Pivot,
    bend: Option<Flexure>,
    previous_m: f64,
    far_origin: bool,
}

/// Effective mass distribution of a shaft pivoting in a grip. All
/// lengths in m, masses in kg. The total includes both taut strips.
pub struct Carrier {
    pub mass: f64,
    pub balance_arm: f64,
    pub web_mass: f64,
    pub length: f64,
    pub overhang: f64,
    pub midspan_n_m: f64,
    pub quality: f64,
}

#[derive(Clone)]
struct Flexure {
    mode: DampedMode<1>,
    eta: f64,
    inverse_mass: f64,
    support_mass: f64,
    velocity: f64,
    tip: f64,
}

impl Carrier {
    // Uniform shaft, point head, remainder at pivot. Recover the
    // first and second moments after removing the two strips once.
    fn mode(&self, inertia: f64) -> Option<Flexure> {
        let (l, h, web) = (self.length, self.overhang, self.web_mass);
        let r = l - h;
        if [
            self.mass,
            self.balance_arm,
            l,
            r,
            self.quality,
            self.midspan_n_m,
        ]
        .iter()
        .any(|v| !v.is_normal() || *v <= 0.)
            || h < 0.
            || web < 0.
        {
            return None;
        }
        let first = self.mass * self.balance_arm;
        let a = (first - web * (l / 2. - h)) / r;
        let b = (inertia - web * (l * l / 3. - l * h + h * h)) / (r * r);
        let shaft = 6. * (a - b);
        let head = 3. * b - 2. * a;
        if shaft <= 0. || head < 0. || shaft + head + web > self.mass {
            return None;
        }
        // Rayleigh-Ritz shape s²(3-s)/2 on the shaft, s on the web.
        // Eliminate the cross inertia by using angle + eta * tip
        // as the rigid coordinate. No second copy of the shaft mass.
        let cross = r * (11. * shaft / 40. + head) + web * (l / 3. - h / 2.);
        let eta = cross / inertia;
        let mass = 33. * shaft / 140. + head + web / 3. - eta * cross;
        if !mass.is_normal() || mass <= 0. {
            return None;
        }
        // 48 EI/l³ for a supported centre load, 3 EI/r³ at the tip.
        let stiffness = self.midspan_n_m / 16. * (l / r).powi(3);
        let omega = (stiffness / mass).sqrt();
        Some(Flexure {
            mode: DampedMode::new(omega, omega / self.quality, [1.], RATE).ok()?,
            eta,
            inverse_mass: mass.recip(),
            support_mass: 3. * shaft / 8. + head + web / 2. - first * eta,
            velocity: 0.,
            tip: 0.,
        })
    }
}

/// Optional grasp. Support the running web at rest, tip it towards
/// the surface, balance it on first contact, then catch it on return.
#[derive(Clone)]
pub(crate) struct Suspension {
    pub guide: RockingGuide,
    pub lift: f64,
    pub response: f64,
    pub mass: f64,
    pub thumb: f64,
    pub length: f64,
}

#[derive(Clone)]
pub(crate) struct Throw {
    guide: RockingGuide,
    pub station: usize,
    pub arm: f64,
    pub drive: f64,
    pub returned: bool,
    pub touched: bool,
    committed: bool,
    force_sum: f64,
    moment_sum: f64,
    last_momentum: f64,
    count: usize,
}

impl Throw {
    pub fn release(card: &Suspension, station: usize, arm: f64) -> Option<Self> {
        let mut guide = card.guide.clone();
        if arm * RockingGuide::SWING <= card.lift {
            return None;
        }
        guide.pivot.angle += card.lift / arm;
        Some(Self {
            guide,
            station,
            arm,
            drive: 0.,
            returned: false,
            touched: false,
            committed: false,
            force_sum: 0.,
            moment_sum: 0.,
            last_momentum: 0.,
            count: 0,
        })
    }

    /// On a fast repeat retain both the actual height and momentum.
    /// A different support will establish its own gap.
    pub fn repeat(&mut self, station: usize) {
        if self.station != station {
            self.guide.previous_m = 0.;
            self.station = station;
        }
        self.touched = false;
        self.committed = false;
        self.returned = false;
    }

    pub fn lift(&self, card: &Suspension) -> f64 {
        let fraction = (self.arm + card.thumb) / card.length;
        self.guide.height(self.arm, fraction).max(0.)
    }

    pub fn angle(&self) -> f64 {
        self.guide.grip_angle_rad()
    }

    pub fn deflection(&self) -> f64 {
        self.guide.tip_m()
    }

    /// Signed goal about the supporting pad. At the bottom of the
    /// bounce the grip balances gravity, leaving the web to recover.
    pub fn target(&mut self, card: &Suspension, load: f64, compliance: f64) -> f64 {
        let inertia = self.guide.bar.inertia_kg_m2;
        if !self.touched {
            // Plan the work of the drop against the estimated elastic
            // energy at full deflection. This controls the muscle drive
            // only. The two moving seats determine the actual peak.
            let work = 0.5 * compliance * load * load;
            // The moment doesn't vanish on command. Account for the
            // remaining angular impulse over the two activation lags
            // in Motion::step before the next command to relax.
            let stored = self.drive.max(0.) * (0.005 + 0.014);
            let momentum = stored - inertia * self.guide.speed_rad_s();
            self.committed |= momentum > 0. && momentum >= (2. * inertia * work).sqrt();
            if self.committed {
                return 0.;
            }
            return work * self.arm / card.lift;
        }
        let speed = self.guide.speed_rad_s();
        if !self.returned && speed <= 0. {
            return 0.;
        }
        // A critically damped hand reaching back to its ready angle.
        let delta = self.guide.angle_rad() - card.lift / self.arm;
        inertia * (delta / card.response + 2. * speed) / card.response
    }

    pub fn last_load(&mut self, first: f64) -> (f64, f64) {
        let n = self.count.max(1) as f64;
        let momentum = self
            .guide
            .bend
            .as_ref()
            .map_or(0., |b| b.support_mass * b.velocity);
        let inertial = first * self.moment_sum / self.guide.bar.inertia_kg_m2
            + (momentum - self.last_momentum) * RATE;
        let mean = (self.force_sum / n, inertial / n);
        self.last_momentum = momentum;
        self.force_sum = 0.;
        self.moment_sum = 0.;
        self.count = 0;
        mean
    }

    pub fn step(
        &mut self,
        strips: &mut [MovingSpan; 2],
        ports: [[Contact; 2]; 4],
    ) -> Option<[[f64; 4]; 2]> {
        let loads = self
            .guide
            .advance(strips, ports[self.station], self.arm, self.drive)?;
        let force = loads[0] + loads[1];
        self.count += 1;
        self.force_sum += force;
        self.moment_sum += force * self.arm - self.drive;
        self.touched |= force > 0.;
        // A vibrating wire can touch the falling web briefly before
        // the main impact. Only an ascending carrier can be caught.
        self.returned |= self.touched
            && self.guide.speed_rad_s() > 0.
            && self
                .guide
                .height(self.arm, self.guide.share(ports[self.station][0].fraction))
                > 0.
            && force == 0.;
        let mut reactions = [[0.; 4]; 2];
        reactions[0][self.station] = loads[0];
        reactions[1][self.station] = loads[1];
        Some(reactions)
    }
}

impl RockingGuide {
    // Travel stops protect the small-angle mounting on either side of
    // the undeflected plane. The shared rocker counts from the low stop.
    const SWING: f64 = 0.15;

    pub fn new(inertia_kg_m2: f64, angle_rad: f64, speed_rad_s: f64) -> Option<Self> {
        if !inertia_kg_m2.is_normal()
            || inertia_kg_m2 <= 0.
            || angle_rad.abs() >= Self::SWING
            || !angle_rad.is_finite()
            || !speed_rad_s.is_finite()
        {
            return None;
        }
        Some(Self {
            bar: Rocker {
                inertia_kg_m2,
                return_nm: 0.,
                drag_nm_s: 0.,
                limit_rad: 2. * Self::SWING,
            },
            pivot: Pivot {
                angle: Self::SWING + angle_rad,
                speed: speed_rad_s,
            },
            bend: None,
            previous_m: 0.,
            far_origin: false,
        })
    }

    /// Hold the carrier at the other end of the strips. Their stations
    /// are then counted from its free end.
    pub fn held_at_far_end(mut self) -> Self {
        self.far_origin = true;
        self
    }

    /// Share of the strip between the grip's end and a station.
    fn share(&self, station: f64) -> f64 {
        if self.far_origin {
            1. - station
        } else {
            station
        }
    }

    /// Install a flexing shaft at rest. Its resting shape includes
    /// the static sag under weight and the balanced handle torque.
    pub fn flexible(mut self, carrier: Carrier) -> Option<Self> {
        self.bend = Some(carrier.mode(self.bar.inertia_kg_m2)?);
        Some(self)
    }

    /// Angle of the rigid coordinate carrying the angular momentum.
    pub fn angle_rad(&self) -> f64 {
        self.pivot.angle - Self::SWING
    }

    pub fn speed_rad_s(&self) -> f64 {
        self.pivot.speed
    }

    pub fn grip_angle_rad(&self) -> f64 {
        self.angle_rad() - self.bend.as_ref().map_or(0., |b| b.eta * b.tip)
    }

    pub fn tip_m(&self) -> f64 {
        self.bend.as_ref().map_or(0., |b| b.tip)
    }

    fn height(&self, arm: f64, fraction: f64) -> f64 {
        self.grip_angle_rad() * arm + self.tip_m() * fraction
    }

    /// One 96 kHz step. Positive applied torque presses the carrier
    /// down. Each strip receives the velocity of its own support plus
    /// the carrier lift, including the sweep of the moment arm. Advance
    /// the pivot with the opposite moment of the two actual reactions.
    /// The host supplies two spans at RATE and one occupied crossing.
    /// A rejected step invalidates the pair, as for MovingSpan::try_press.
    pub fn advance(
        &mut self,
        strips: &mut [MovingSpan; 2],
        contacts: [Contact; 2],
        arm_m: f64,
        applied_nm: f64,
    ) -> Option<[f64; 2]> {
        if !arm_m.is_normal() || arm_m <= 0. || !applied_nm.is_finite() {
            return None;
        }
        if self.bend.is_some() && contacts[0].fraction != contacts[1].fraction {
            return None;
        }
        let fraction = self.share(contacts[0].fraction);
        let height = self.height(arm_m, fraction);
        let rising = (height - self.previous_m) * RATE;
        let mut loads = [0.; 2];
        for ((strip, port), load) in strips.iter_mut().zip(contacts).zip(&mut loads) {
            // Retain the seat even at zero load. Its unilateral solve
            // determines both the first impact and subsequent separation.
            let seat = Contact {
                drive: 0.,
                free: port.free + rising,
                ..port
            };
            *load = strip.try_press([seat], Some(0))?[0];
        }
        self.previous_m = height;
        let reaction = (loads[0] + loads[1]) * arm_m;
        if let Some(b) = &mut self.bend {
            // Transpose of height and grip angle. Use the same torque
            // for rotation and bending about the balanced posture.
            let drive = fraction * (loads[0] + loads[1]) - b.eta * (reaction - applied_nm);
            b.velocity = b.mode.accept(drive) * b.inverse_mass;
            b.tip += b.velocity / RATE;
            if !b.tip.is_finite() {
                return None;
            }
        }
        self.pivot
            .advance(self.bar, reaction, applied_nm, 1. / RATE);
        (self.pivot.angle.is_finite() && self.pivot.speed.is_finite()).then_some(loads)
    }
}
