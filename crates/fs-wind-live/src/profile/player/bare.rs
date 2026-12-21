//! Bare fingers over a cylindrical duct, and a sealed, windway-fed mouth.
//! No note names, pitches or timing. The host advances one sample at a time
//! and returns the actual volume flux taken by the air column.

use super::*;
use crate::intake::Intake;
use fs_biomech::airway::{Chest, OralSeal, Thorax};

const H: f64 = 1. / SAMPLE_RATE as f64;
// Holes numbered up from the foot. The two thumbs oppose the fingers.
// The lower little finger steadies the tube. The upper one floats clear.
const DIGIT: [usize; 6] = [7, 6, 5, 3, 2, 1];
pub const PROBES: usize = 144;

/// Outer surface and drill centres and radii in metres, from foot to head.
pub struct Cylinder {
    pub radius: f64,
    pub length: f64,
    pub holes: [[f64; 2]; 6],
}

struct Grasp {
    hand: [Linkage; N],
    digits: [Curl; N],
    from: [f64; 6],
    to: [f64; 6],
    support: Support,
    thumbs: [f64; 2],
    lip: f64,
}

/// Weight normal to the bore (N), centre of mass and mouth fulcrum (m).
#[derive(Clone, Copy)]
pub struct Support {
    pub weight: f64,
    pub centre: f64,
    pub mouth: f64,
}

impl Grasp {
    fn new(
        radius: f64,
        length: f64,
        holes: [[f64; 2]; 6],
        support: Support,
    ) -> Result<Self, Refusal> {
        if !(0.004..=0.016).contains(&radius)
            || !(0.15..=0.8).contains(&length)
            || !(0.0..=4.).contains(&support.weight)
            || !(-0.08..0.).contains(&support.mouth)
            || !(support.mouth..=length).contains(&support.centre)
            || holes[5][0] < 0.010
            || holes.iter().any(|&[x, r]| {
                !(0.001..=0.0045).contains(&r) || r >= radius || !(r..length - r).contains(&x)
            })
            || holes.windows(2).enumerate().any(|(i, pair)| {
                !(0.014..=if i == 2 { 0.100 } else { 0.039 }).contains(&(pair[0][0] - pair[1][0]))
            })
            || length - holes[0][0] < 0.018
        {
            return Err(Refusal::Pads);
        }
        let hand = std::array::from_fn(|i| {
            let lower = i >= 5;
            let id = if lower { (i - 4) % 5 } else { i };
            let palm = if lower { holes[1][0] } else { holes[4][0] };
            let base = palm
                + if id == 0 {
                    -0.012
                } else {
                    (id as f64 - 2.) * 0.019
                };
            let [x, r] = match i {
                0 | 9 => [palm - 0.007, 0.],
                4 => [base, 0.],
                8 => [(holes[0][0] + 0.018).min(length - 0.006), 0.],
                _ => holes[if lower { 7 - i } else { 6 - i }],
            };
            let mut f = Linkage::new(
                id,
                [x, if lower { -1. } else { 1. }, radius],
                base,
                if id == 0 { -1. } else { 1. },
                r,
                // The open curtain at h=r/2 has the same area as the drill.
                if r == 0. { 0.001 } else { r / 2. },
            );
            // A close grip. Rest the unused little finger on the player's
            // side of the upper hand, away from the other index finger.
            f.lift = [0., 0.0015, 0.003, 0.001, 0.002][id];
            if i == 4 {
                f.origin[1] += 0.015;
            }
            f
        });
        Ok(Self {
            hand,
            digits: [Curl::default(); N],
            from: [0.; 6],
            to: [0.; 6],
            support,
            thumbs: [0.002; 2],
            lip: 0.,
        })
    }

    // Static target for a held tool. Two balance equations leave one
    // freedom. Prefer the share of the weight under the beak, constrained
    // by a light opposed grip at both thumbs. Feedback acts on tendon
    // demand, not on observed contact. Unbalanced transients are carried
    // by the fixed pose constraint. Axial slip is outside this reduction.
    fn balance(&mut self, poses: &[Pose; N]) {
        let x = |i: usize| {
            let f = &self.hand[i];
            let (sn, cs) = self.digits[i].spread.sin_cos();
            f.origin[0] + poses[i].reach * (cs * f.plane[0] + sn * f.plane[1])
        };
        let Support {
            weight,
            centre,
            mouth,
        } = self.support;
        let (l, r) = (x(0), x(9));
        let mut total = weight;
        let mut moment = weight * centre;
        for i in 1..9 {
            let load = self.digits[i].force;
            total += load;
            moment += load * x(i);
        }
        let preload = 0.15 * (r - l);
        let preferred = weight * ((l - centre) / (l - mouth)).clamp(0., 1.);
        let low = (preload + l * total - moment) / (l - mouth);
        let high = (r * total - moment - preload) / (r - mouth);
        let beak = preferred.max(low).min(high);
        self.lip += DT / 0.016 * (beak - self.lip);
        let right = (moment - l * total + (l - mouth) * beak) / (r - l);
        for (j, target) in [total - beak - right, right].into_iter().enumerate() {
            let error = target.max(0.15) - self.digits[9 * j].force;
            // Limit motor shortening in angle space. A short thumb has
            // less travel for the same unloaded flexion command.
            let limit = self.hand[9 * j].lever * 0.20;
            self.thumbs[j] = (self.thumbs[j] + DT * 0.083 * error).clamp(0., limit);
        }
    }

    fn advance(&mut self, strokes: [f64; 6]) {
        let poses: [Pose; N] = std::array::from_fn(|i| self.hand[i].pose_at(self.digits[i].q));
        self.balance(&poses);
        let mut loads = [Load::default(); N];
        for j in [1, 2, 3, 5, 6, 7] {
            let i = j + 1;
            let (before, after) = loads.split_at_mut(i);
            let web = 0.036 * (self.digits[i].q - self.digits[j].q);
            before[j].web += web;
            after[0].web -= web;
            neighbours(
                &FingerAxis::new(&self.hand[j], &poses[j], &self.digits[j]),
                &FingerAxis::new(&self.hand[i], &poses[i], &self.digits[i]),
                &mut before[j],
                &mut after[0],
            );
        }
        for i in 0..N {
            let (touch, intent) = match i {
                0 | 9 => (Touch::Rest(self.thumbs[i / 9]), 0.),
                8 => (Touch::Rest(0.002), 0.),
                4 => (Touch::Rim, 1.),
                _ => {
                    let bit = if i < 5 { 6 - i } else { 7 - i };
                    (Touch::Rim, 0.85 * strokes[bit])
                }
            };
            // Open holes vent to atmosphere. Acoustic pressure loading of
            // a closed fingertip is neglected in this one-way boundary.
            self.digits[i].step(&self.hand[i], &poses[i], intent, 0., touch, loads[i]);
        }
        self.from = self.to;
        self.to = DIGIT.map(|i| self.digits[i].clearance);
    }
}

/// Dimensioned windway and gas, in SI. h0 and h1 are inlet and outlet.
#[derive(Clone, Copy)]
pub struct Channel {
    pub width: f64,
    pub h0: f64,
    pub h1: f64,
    pub length: f64,
    pub rho: f64,
    pub nu: f64,
}

impl Channel {
    // Pressure sharing between the tongue slot and the developing duct.
    // This is a mean-flow estimate of just the *upstream* loss. Momentum
    // of the actual jet is integrated once, on the duct side of the port.
    fn pressure(self, head: f64, area: f64) -> f64 {
        if head <= 0. || area <= 0. {
            return 0.;
        }
        let h = 0.5 * (self.h0 + self.h1);
        let dh = 2. * self.width * h / (self.width + h);
        let loss = 0.5 * self.rho * (self.width * self.h1 / (0.68 * area)).powi(2);
        let mut u = (2. * head / (self.rho * 1.25)).sqrt();
        for _ in 0..3 {
            let visc = 12. * self.rho * self.nu * self.length / (h * h)
                * (1. + 0.044 * (u * dh * dh / (self.nu * self.length)).sqrt());
            u = 2. * head / (visc + (visc * visc + 4. * (loss + 0.625 * self.rho) * head).sqrt());
        }
        (head - loss * u * u).max(0.)
    }
}

/// One articulated player per wind instrument. Muscle commands are
/// constant for a control packet, contact evolves independently at 4 kHz.
pub struct Body {
    grasp: Grasp,
    mouth: OralSeal,
    lungs: Thorax,
    intake: Intake,
    channel: Channel,
    phase: usize,
    strokes: [f64; 6],
    effort: f64,
    closure: f64,
    pressure: [f64; 2],
    corners: [f64; 2],
    support: [f64; 2],
    outgoing: f64,
    sound: f64,
    ready: bool,
}

impl Body {
    /// The supported cylinder and receiver distance are in metres.
    pub fn new(
        tube: Cylinder,
        distance: f64,
        channel: Channel,
        chest: Chest,
        mouth: OralSeal,
        support: Support,
    ) -> Result<Self, Refusal> {
        if !(0.1..=5.).contains(&distance) {
            return Err(Refusal::Distance);
        }
        if !(0.001..=0.024).contains(&channel.width)
            || !(0.0003..=0.005).contains(&channel.h0)
            || !(0.0003..=0.005).contains(&channel.h1)
            || !(0.003..=0.080).contains(&channel.length)
            || !(0.9..=1.4).contains(&channel.rho)
            || !(1e-5..=2.5e-5).contains(&channel.nu)
        {
            return Err(Refusal::Opening);
        }
        let mut intake = Intake::new();
        intake.position([distance; 2]);
        Ok(Self {
            grasp: Grasp::new(tube.radius, tube.length, tube.holes, support)?,
            mouth,
            lungs: Thorax::new(chest).ok_or(Refusal::Pressure)?,
            intake,
            channel,
            phase: 0,
            strokes: [0.; 6],
            effort: 0.,
            closure: 0.,
            pressure: [0.; 2],
            corners: [0.; 2],
            support: [0.; 2],
            outgoing: 0.,
            sound: 0.,
            ready: false,
        })
    }

    /// Hole lift bit set means extend. Positive pressure in Pa blows,
    /// negative pressure draws air at the mouth corners. Tongue 1 seals.
    pub fn command(&mut self, mask: u32, effort: f64, closure: f64) -> Result<(), Refusal> {
        if mask >= 64 {
            return Err(Refusal::Pads);
        }
        self.gesture(
            std::array::from_fn(|i| f64::from((mask >> i) & 1)),
            effort,
            closure,
        )
    }

    /// Independent extensor demands from flexed (0) to lifted (1), ordered
    /// as the vents. A partial stroke rolls the pad under the existing
    /// tendon and web loads. Its clearance is an output, never the demand.
    pub fn gesture(&mut self, strokes: [f64; 6], effort: f64, closure: f64) -> Result<(), Refusal> {
        if strokes.iter().any(|s| !(0.0..=1.).contains(s)) {
            return Err(Refusal::Pads);
        }
        if !(-3000.0..=2500.).contains(&effort) {
            return Err(Refusal::Pressure);
        }
        if !(0.0..=1.).contains(&closure) {
            return Err(Refusal::Tongue);
        }
        if !self.ready {
            // Seat the initial grip and lips before the first acoustic
            // sample. No pre-roll of the bore and no starting excitation.
            for _ in 0..800 {
                self.grasp.advance(strokes);
                self.mouth.support = self.grasp.lip;
                self.mouth.step(DT, 0., closure);
            }
            self.ready = true;
        }
        self.strokes = strokes;
        self.effort = effort;
        self.closure = closure;
        Ok(())
    }

    /// First half of an audio step. Return the upstream pressure (Pa).
    pub fn advance(&mut self) -> f64 {
        if self.phase == STEP {
            self.phase = 0;
        }
        if self.phase == 0 {
            self.grasp.advance(self.strokes);
            self.mouth.support = self.grasp.lip;
            // One signed pressure across the respiratory port. The
            // assumed muscle rate permits a 3 kPa reversal in 17 ms.
            let previous = self.support[1];
            let limit = 180_000. * DT;
            // Respiratory activation smooths the *command* during a
            // catch. A discontinuity in its derivative would radiate as
            // a click when the side orifices close.
            let fraction = if previous < 0. || self.effort < 0. {
                DT / 0.004
            } else {
                1.
            };
            let step = ((self.effort - previous) * fraction).clamp(-limit, limit);
            let effort = (previous + step).min(self.lungs.limit());
            self.support = [previous, effort];
            self.mouth.step(DT, effort, self.closure);
            let drive = self.channel.pressure(effort, self.mouth.airway) * self.mouth.seal();
            self.pressure = [self.pressure[1], drive];
            self.corners = [self.corners[1], self.mouth.corners];
        }
        self.phase += 1;
        self.drive()
    }

    fn drive(&self) -> f64 {
        self.interpolate(self.pressure)
            .min(self.interpolate(self.support).max(0.))
    }

    fn interpolate(&self, [a, b]: [f64; 2]) -> f64 {
        a + (b - a) * (self.phase as f64 / STEP as f64)
    }

    pub fn opening(&self, i: usize) -> f64 {
        self.interpolate([self.grasp.from[i], self.grasp.to[i]])
    }

    /// Close the step with the actual jet flux in m³/s. Return the delayed
    /// pressure from the separate respiratory opening at this microphone.
    pub fn exchange(&mut self, flux: f64) -> f64 {
        let opening = self.interpolate(self.corners);
        let support = self.interpolate(self.support);
        let series = self.mouth.intake_area(opening);
        let incoming = self.lungs.inspiration((-support).max(0.), series);
        self.outgoing = flux;
        self.lungs
            .advance(H, flux, incoming, support.max(0.), series);
        // Radiation originates at the actual lip opening. The effective
        // area including the tongue is only for the internal pressure loss.
        self.sound = self.intake.radiate(incoming, opening.max(1e-6), true)[0];
        self.sound
    }

    pub fn skeleton(&self) -> [[f64; 15]; N] {
        self.grasp.hand.map(Linkage::coordinates)
    }

    /// Same finger columns as Player. 80..98 holds lip, tongue and jaw
    /// kinematics, forces, flow and pressure. 128..144 covers respiration,
    /// drive and the six clearances at the actual sample.
    pub fn observe(&self) -> [f32; PROBES] {
        let mut row = [0.; PROBES];
        for (i, c) in self.grasp.digits.iter().enumerate() {
            row[i * 8..i * 8 + 8].copy_from_slice(
                &[
                    c.q,
                    c.compression * 1e3,
                    c.coverage,
                    c.force,
                    c.flex,
                    c.ext,
                    c.passive * 1e3,
                    self.grasp.hand[i].lever * c.speed,
                ]
                .map(|x| x as f32),
            );
            row[98 + 2 * i] = c.spread as f32;
            row[99 + 2 * i] = c.seated as f32;
            row[118 + i] = c.flank as f32;
        }
        let m = &self.mouth;
        row[80..98].copy_from_slice(
            &[
                m.lower.inward * 1e3,
                m.lower.compression * 1e3,
                m.lower.force,
                m.airway * 1e6,
                m.jaw.x,
                m.tongue.v,
                m.contact,
                self.interpolate(self.corners) * 1e6,
                m.upper.inward * 1e3,
                m.upper.compression * 1e3,
                m.upper.force,
                m.tongue.x * 1e3,
                self.interpolate(self.support).max(0.),
                self.outgoing * 1e6,
                m.seal(),
                (-self.interpolate(self.support)).max(0.),
                self.intake.flow * 1e6,
                self.sound,
            ]
            .map(|x| x as f32),
        );
        let l = &self.lungs;
        row[128..138].copy_from_slice(
            &[
                l.left * 1e6,
                l.right * 1e6,
                l.net * 1e6,
                l.recoil,
                l.muscle,
                1e3 * l.descent(),
                self.drive(),
                self.effort,
                self.closure,
                l.limit(),
            ]
            .map(|x| x as f32),
        );
        for i in 0..6 {
            row[138 + i] = self.opening(i) as f32;
        }
        row
    }
}

// Each WebAssembly instance owns its state. The observer and skeleton
// buffers never follow host pointers and never move during a performance.
#[cfg(target_arch = "wasm32")]
#[allow(unsafe_code)] // export names only
mod wasm {
    use super::*;
    use std::cell::RefCell;

    struct Instance {
        body: Body,
        rig: [[f64; 15]; N],
        pose: [[f32; PROBES]; 16],
    }

    thread_local! {
        static PLAYER: RefCell<Option<Box<Instance>>> = const { RefCell::new(None) };
    }

    fn using<T>(f: impl FnOnce(&mut Instance) -> T) -> T {
        PLAYER.with_borrow_mut(|p| f(p.as_deref_mut().expect("initialise player first")))
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn body_init(
        radius: f64,
        length: f64,
        distance: f64,
        width: f64,
        h0: f64,
        h1: f64,
        channel: f64,
        rho: f64,
        nu: f64,
        a: f64,
        ra: f64,
        b: f64,
        rb: f64,
        c: f64,
        rc: f64,
        d: f64,
        rd: f64,
        e: f64,
        re: f64,
        f: f64,
        rf: f64,
        capacity: f64,
        initial: f64,
        resting: f64,
        compliance: f64,
        left_fraction: f64,
        rl: f64,
        rr: f64,
        diaphragm_fraction: f64,
        diaphragm_area: f64,
        lever: f64,
        gap: f64,
        tongue_width: f64,
        corner_width: f64,
        weight: f64,
        centre: f64,
        fulcrum: f64,
    ) -> *const f64 {
        let holes = [[a, ra], [b, rb], [c, rc], [d, rd], [e, re], [f, rf]];
        let Some(mouth) = OralSeal::new(lever, gap, tongue_width, corner_width) else {
            return std::ptr::null();
        };
        let Ok(body) = Body::new(
            Cylinder {
                radius,
                length,
                holes,
            },
            distance,
            Channel {
                width,
                h0,
                h1,
                length: channel,
                rho,
                nu,
            },
            Chest {
                capacity,
                initial,
                resting,
                compliance,
                left_fraction,
                resistance: [rl, rr],
                diaphragm_fraction,
                diaphragm_area,
            },
            mouth,
            Support {
                weight,
                centre,
                mouth: fulcrum,
            },
        ) else {
            return std::ptr::null();
        };
        let rig = body.skeleton();
        PLAYER.set(Some(Box::new(Instance {
            body,
            rig,
            pose: [[0.; PROBES]; 16],
        })));
        using(|p| p.rig[0].as_ptr())
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn body_command(mask: u32, effort: f64, closure: f64) -> bool {
        using(|p| p.body.command(mask, effort, closure).is_ok())
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn body_gesture(
        a: f64,
        b: f64,
        c: f64,
        d: f64,
        e: f64,
        f: f64,
        effort: f64,
        closure: f64,
    ) -> bool {
        using(|p| p.body.gesture([a, b, c, d, e, f], effort, closure).is_ok())
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn body_advance() -> f64 {
        using(|p| p.body.advance())
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn body_port(i: usize) -> f64 {
        using(|p| p.body.opening(i))
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn body_exchange(flow: f64, sample: usize) -> f64 {
        using(|p| {
            let sound = p.body.exchange(flow);
            if sample % 8 == 0 {
                p.pose[sample / 8] = p.body.observe();
            }
            sound
        })
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn body_pose() -> *const f32 {
        using(|p| p.pose[0].as_ptr())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn setup() -> Body {
        Body::new(
            Cylinder {
                radius: 0.0064,
                length: 0.2673,
                holes: [
                    [0.2296, 0.003305],
                    [0.2046, 0.0033],
                    [0.1861, 0.002485],
                    [0.1631, 0.002725],
                    [0.1400, 0.003015],
                    [0.1203, 0.00247],
                ],
            },
            0.5,
            Channel {
                width: 0.008,
                h0: 0.002,
                h1: 0.00148,
                length: 0.02455,
                rho: 1.132,
                nu: 1.655e-5,
            },
            Chest {
                capacity: 0.005,
                initial: 0.004,
                resting: 0.0014,
                compliance: 0.0001 / 98.0665,
                left_fraction: 0.45,
                resistance: [300_000., 250_000.],
                diaphragm_fraction: 0.6,
                diaphragm_area: 0.03,
            },
            OralSeal::new(0.095, 0.0055, 0.020, 0.012).unwrap(),
            Support {
                weight: 0.318,
                centre: 0.099,
                mouth: -0.027,
            },
        )
        .unwrap()
    }

    #[test]
    fn g3_partial_release_and_regrip_of_a_vented_handle() {
        let mut grip = setup();
        grip.command(0, 0., 0.).unwrap();
        let mut strokes = [0.; 6];
        strokes[5] = 0.4;
        grip.gesture(strokes, 0., 0.).unwrap();
        for bad in [f64::NAN, -0.01, 1.01] {
            let mut rejected = strokes;
            rejected[4] = bad;
            assert!(grip.gesture(rejected, 0., 0.).is_err());
            assert_eq!(grip.strokes, strokes);
        }
        assert_eq!(grip.opening(5), 0.);
        for _ in 0..6000 {
            grip.advance();
            grip.exchange(0.);
        }
        let gap = grip.opening(5);
        assert!(gap > 0. && gap < 1., "clearance {gap}");
        assert!(grip.grasp.digits[1].spread > 0.);
        assert!((0..5).all(|i| grip.opening(i) == 0.));
        grip.command(0, 0., 0.).unwrap();
        for _ in 0..6000 {
            grip.advance();
            grip.exchange(0.);
        }
        assert_eq!(grip.opening(5), 0.);
    }

    #[test]
    fn g3_each_release_moves_a_mass_and_reseals_the_actual_rim() {
        let mut p = setup();
        p.command(0, 240., 0.).unwrap();
        for i in 0..6 {
            let mut last = 0.;
            for target in [1, 0] {
                p.command(target << i, 240., 0.).unwrap();
                for _ in 0..4800 {
                    p.advance();
                    p.exchange(0.0002);
                    let area = p.opening(i);
                    assert!((area - last).abs() < 0.03);
                    last = area;
                }
                for j in 0..6 {
                    let c = p.grasp.digits[DIGIT[j]];
                    if j == i && target == 1 {
                        assert_eq!(p.opening(j), 1.);
                        assert_eq!(c.seated, 0);
                    } else {
                        assert_eq!(p.opening(j), 0.);
                        assert_eq!(c.seated, 4095);
                        assert!((0.05..2.5).contains(&c.force));
                    }
                }
            }
        }
    }

    #[test]
    fn g1_opposing_digits_balance_weight_and_pitch_moment_at_rest() {
        let mut b = setup();
        for mask in [0, 31, 63, 7] {
            b.command(mask, 0., 0.).unwrap();
            for _ in 0..24_000 {
                b.advance();
                b.exchange(0.);
            }
            let g = &b.grasp;
            let lip = b.mouth.lower.force - b.mouth.upper.force;
            let mut force = lip - g.support.weight;
            let mut moment = lip * g.support.mouth - g.support.weight * g.support.centre;
            for (f, c) in g.hand.iter().zip(g.digits) {
                let (sn, cs) = c.spread.sin_cos();
                let x = f.origin[0] + f.pose_at(c.q).reach * (cs * f.plane[0] + sn * f.plane[1]);
                force -= c.force * f.side;
                moment -= c.force * f.side * x;
            }
            assert!(
                force.abs() < 1e-3 && moment.abs() < 1e-4,
                "mask {mask} residual {force} N {moment} N m"
            );
            assert!(g.digits[0].force > 0.14 && g.digits[9].force > 0.14);
        }
    }

    #[test]
    fn g0_air_balance_suction_radiation_and_tongue_stop() {
        let mut p = setup();
        let mut volume = p.lungs.left + p.lungs.right;
        let mut peak = 0.0_f64;
        for (pressure, closure, out) in [
            (500., 0., 0.00025),
            (500., 1., 0.),
            (-1600., 0., 0.),
            (0., 0., 0.),
        ] {
            p.command(0, pressure, closure).unwrap();
            let mut drive = 0.;
            for _ in 0..7200 {
                drive = p.advance();
                peak = peak.max(p.exchange(out).abs());
                assert!(drive == 0. || p.intake.flow == 0.);
                assert!(p.mouth.airway > 0. || p.intake.flow == 0.);
                volume += (p.intake.flow - out) * H;
            }
            assert!((volume - p.lungs.left - p.lungs.right).abs() < 1e-13);
            if closure == 1. {
                assert_eq!(drive, 0.);
                assert!(p.mouth.contact > 0.);
            } else if pressure > 0. {
                assert!((450.0..500.).contains(&drive));
                assert_eq!(peak, 0.);
            } else if pressure < 0. {
                assert!(volume > 0.0041 && volume <= 0.005);
                assert!(p.intake.flow > 0. && peak > 0. && peak.is_finite());
                assert_eq!(drive, 0.);
            }
        }
    }
}
