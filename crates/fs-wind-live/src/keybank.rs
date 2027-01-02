//! Fingertips on spring-return buttons. The player asks for key positions.
//! Only mechanical travel opens the corresponding branches of the bore.
use super::{SAMPLE_RATE, Voice};
use fs_biomech::{
    flexion::{Press, TravelLimits},
    pulp::Relaxing,
};
use fs_control::actuators::muscle::MuscleDynParams;

// Match the shared touch player's 4 kHz contact step. Average neural
// excitation over the interval, including a reversal inside the step.
const STRIDE: usize = SAMPLE_RATE / 4000;
const STEP: f64 = STRIDE as f64 / SAMPLE_RATE as f64;
type Posture = [f64; 5];

/// Highest that a waiting finger goes (m). It and the pace are assumed.
const REACH: f64 = 0.012;
const RISE: TravelLimits = TravelLimits {
    lower_m: 0.,
    upper_m: REACH,
    speed_m_s: 0.25,
    speed_increment_m_s: 8. * STEP,
};

#[derive(Clone, Copy, Default)]
pub(super) struct Link {
    pub thumb: bool,
    pub opens: bool,
}

type Spec = (usize, f64, f64, f64, Link);

struct Button {
    port: usize,
    opens: bool,
    press: Press,
    seat: f64,
    muscle: MuscleDynParams,
    target: f64,
    excitation: f64,
    /// Clearance wanted while the button is let go, and the clearance (m)
    /// and speed (m/s) at which the hand now carries the finger.
    aim: f64,
    raised: [f64; 2],
    sum: [f64; 2],
    from: Posture,
    to: Posture,
}

impl Button {
    fn new((port, scale, tau, spring, link): Spec, voice: &Voice) -> Self {
        // One height per key: the finger moves the cup exactly as far as the
        // air column sees it rise. A longer throw here would leave the hole
        // half shut to the air while the finger is already most of the way.
        // The approach gap and the moving mass are shared player estimates.
        let stroke = voice.geometry.holes[port].rise;
        let mut b = Self {
            port,
            opens: link.opens,
            press: Press::new(scale, link.thumb, spring, 0.0003, stroke, 0.004),
            seat: 0.,
            muscle: MuscleDynParams {
                tau_act_s: tau,
                tau_deact_s: 0.016,
                ..MuscleDynParams::default()
            },
            target: 0.,
            excitation: 0.,
            aim: 0.,
            raised: [0.; 2],
            sum: [0.; 2],
            from: [0.; 5],
            to: [0.; 5],
        };
        // Short fingers must still overcome the spring at the quietest
        // touch. Compute that floor once from the full throw and preload.
        b.seat = b.hold(1.).max(0.30);
        if !link.opens {
            b.excitation = b.seat + 0.05;
        }
        // Let the fingers find the seats before there is any breath.
        for _ in 0..1200 {
            b.step([b.excitation, 0.]);
        }
        b.to = b.posture();
        b.from = b.to;
        b
    }

    // For a partial vent, invert the static load at the requested travel
    // to get flexor recruitment. This is a feed-forward command. During
    // movement the slider can miss the mark or arrive late.
    fn hold(&self, fraction: f64) -> f64 {
        let mut d = self.press;
        let k = d.lever;
        let load = k.preload_n * (1. + k.spring_rise_fraction * fraction);
        let skin = Relaxing {
            relaxed: k.relaxed_n_m,
            transient: k.transient_n_m,
            cubic: k.cubic_n_m3,
            limit_m: f64::INFINITY,
            floor: 1.,
            relax_s: k.relaxation_s,
            rate_s_m: 0.,
        };
        let q = (k.gap_m + fraction * k.travel_m + skin.relaxed_depth(load)) / k.jacobian_m_rad;
        d.state.angle_rad = q;
        let torque = load * k.jacobian_m_rad + d.ligament_nm() - d.extensor.torque_nm(q, 0.);
        let f = d.flexor;
        let stretch = torque / (f.arm_m * f.stiffness_n_m);
        ((stretch - f.prestretch_m + f.arm_m * q) / f.excursion_m).clamp(0., 1.)
    }

    fn step(&mut self, drive: [f64; 2]) {
        if self.aim != 0. || self.raised != [0.; 2] {
            let [height, speed] = &mut self.raised;
            RISE.track(height, speed, self.aim, STEP.recip());
            self.press.withdraw(*height);
        }
        self.press
            .advance(drive, STEP, |u, a| self.muscle.activation_rate(u, a));
    }

    // Same units and order as tools/player/touch.rs. Advance relative to
    // the free button (m), button travel (m), reaction and flexor tension
    // (N), passive joint torque (N m).
    fn posture(&self) -> Posture {
        let d = &self.press;
        let q = d.state.angle_rad;
        [
            d.lever.jacobian_m_rad * q - d.lever.gap_m,
            d.state.slider_m,
            d.state.contact_n,
            d.flexor_tension_n(),
            d.ligament_nm(),
        ]
    }

    fn sample(&mut self, phase: usize) -> f64 {
        self.sum[0] += self.excitation;
        if self.depression(self.target) == 0. {
            self.sum[1] += (self.press.flex * 3.).min(1.);
        }
        if phase == STRIDE {
            self.step(self.sum.map(|x| x / STRIDE as f64));
            self.sum = [0.; 2];
            self.from = self.to;
            self.to = self.posture();
        }
        let x = self.read(phase, 1);
        self.depression(x / self.press.lever.travel_m).clamp(0., 1.)
    }

    // A spring seats some pads and lifts others. This same reciprocal
    // linkage converts aperture to stroke and stroke back to aperture.
    fn depression(&self, fraction: f64) -> f64 {
        if self.opens { fraction } else { 1. - fraction }
    }

    /// Stroke that these pads want of this button.
    fn wanted(&self, pads: u32, shade: Option<(usize, f64)>) -> f64 {
        match shade {
            Some((i, u)) if i == self.port => u,
            _ => f64::from((pads >> self.port) & 1),
        }
    }

    fn read(&self, phase: usize, j: usize) -> f64 {
        let t = (phase % STRIDE) as f64 / STRIDE as f64;
        self.from[j] + t * (self.to[j] - self.from[j])
    }
}

/// Rigid linkages at the pad stops. One actuator drives opposite ends
/// of a floating lever. A second button decides where it bears. Bars
/// shared by several buttons stop at the first one they touch.
#[derive(Clone, Copy)]
pub(super) struct Relay {
    pub rocker: [usize; 3], // drive, alternate outlet, selector
    pub bars: &'static [(usize, &'static [usize])],
}

impl Relay {
    fn command(self, pads: u32) -> u32 {
        let [drive, alternate, _] = self.rocker;
        pads | (((pads >> alternate) & 1) << drive)
    }

    fn transmit(self, lifts: &mut [f64]) {
        let [drive, alternate, selector] = self.rocker;
        let stroke = lifts[drive];
        lifts[drive] = stroke * lifts[selector];
        lifts[alternate] = stroke - lifts[drive];
        for &(out, contacts) in self.bars {
            lifts[out] = contacts.iter().map(|&i| lifts[i]).fold(1., f64::min);
        }
    }
}

#[cfg(test)]
#[test]
fn curved_duct_floating_relay() {
    // A slotted beam operates two pneumatic exhausts. Similar triangles
    // split a 3 mm stroke 1:3 with the bearing 1/4 along the span.
    // A common stop under two independent rods meets the nearer rod.
    let relay = Relay {
        rocker: [0, 1, 2],
        bars: &[(5, &[3, 4])],
    };
    assert_eq!(relay.command(2) & 1, 1);
    assert_eq!(relay.command(4) & 1, 0);
    for (bearing, first, second) in [(0., 0., 3.), (0.25, 0.75, 2.25), (1., 3., 0.)] {
        let mut stops = [0.75, 1., bearing, 0.875, 0.375, 1.];
        relay.transmit(&mut stops);
        assert_eq!(
            stops,
            [first / 4., second / 4., bearing, 0.875, 0.375, 0.375]
        );
    }
}

pub(super) struct KeyBank<const N: usize> {
    keys: [Button; N],
    mask: u32,
    phase: usize,
    relay: Option<Relay>,
}

impl<const N: usize> KeyBank<N> {
    pub fn new(voice: &Voice, button: [Spec; N]) -> Self {
        let mut mask = 0;
        let keys = button.map(|spec| {
            assert!(spec.0 < voice.geometry.ports && mask & (1 << spec.0) == 0);
            mask |= 1 << spec.0;
            Button::new(spec, voice)
        });
        Self {
            keys,
            mask,
            phase: 0,
            relay: None,
        }
    }

    /// Moving mass reflected at a button, in kg. Directly covered
    /// holes keep the original fingertip load when the key stock changes.
    pub fn slider(&mut self, port: usize, kg: f64) {
        assert!(kg.is_finite() && kg > 0.);
        let b = self.keys.iter_mut().find(|b| b.port == port).unwrap();
        b.press.lever.slider_kg = kg;
    }

    pub fn link(mut self, relay: Relay, kg: f64) -> Self {
        assert!(kg.is_finite() && kg > 0.);
        for b in &mut self.keys {
            b.press.lever.slider_kg = kg;
        }
        self.mask |= 1 << relay.rocker[1];
        for &(out, _) in relay.bars {
            self.mask |= 1 << out;
        }
        self.relay = Some(relay);
        self
    }

    pub fn command(&mut self, pads: u32, shade: Option<(usize, f64)>, strength: f64) {
        let pads = self.relay.map_or(pads, |r| r.command(pads));
        for b in &mut self.keys {
            let lift = b.wanted(pads, shade);
            let down = b.depression(lift);
            if down != 0. {
                b.aim = 0.;
            }
            if down == 1. {
                // The velocity gesture recruits more or less flexor.
                b.excitation = (b.seat + 0.10 * strength).min(1.);
            } else if lift != b.target {
                b.excitation = if down == 0. { 0. } else { b.hold(down) };
            }
            b.target = lift;
        }
    }

    /// Which fingers these pads leave with nothing to press.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn free(&self, pads: u32, shade: Option<(usize, f64)>) -> [bool; N] {
        let pads = self.relay.map_or(pads, |r| r.command(pads));
        std::array::from_fn(|i| {
            let b = &self.keys[i];
            b.depression(b.wanted(pads, shade)) == 0.
        })
    }

    /// Carry each finger that presses nothing this far (m) clear of its
    /// button. Bring it back before it is wanted: it starts late if not.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn raise(&mut self, clearance_m: [f64; N]) {
        for (b, x) in self.keys.iter_mut().zip(clearance_m) {
            let free = b.depression(b.target) == 0.;
            b.aim = if free { x.clamp(0., REACH) } else { 0. };
        }
    }

    pub fn advance(&mut self, voice: &mut Voice) {
        voice.slew_pads(self.mask);
        self.phase += 1;
        for b in &mut self.keys {
            voice.lifts[b.port] = b.sample(self.phase);
        }
        if let Some(relay) = self.relay {
            relay.transmit(&mut voice.lifts);
        }
        self.phase %= STRIDE;
    }

    pub fn observe(&self, out: &mut [f32]) {
        for (chunk, b) in out.chunks_exact_mut(5).zip(&self.keys) {
            for (i, x) in chunk.iter_mut().enumerate() {
                *x = b.read(self.phase, i) as f32;
            }
        }
    }
}

// G0/G3. Check the shared contact, the port mapping and the optical
// position in the same transitions. No frequency is an input here.
#[cfg(test)]
#[test]
fn spring_returns_and_partial_seating() {
    use super::{Setup, profile};
    let mut v = Voice::build::<false>(Setup {
        description: profile::CONSERVATOIRE_SOAKED,
        tapered_reed: false,
        ..Setup::default()
    })
    .unwrap();
    let card = include!("../../../data/instruments/descriptions/oboe/touch.rs");
    let mut bank = KeyBank::new(&v, card);
    let mut row = [0.; 45];
    let mask = bank.mask;
    for (pads, shade, strength) in [
        (mask, None, 0.5),
        (0, None, 0.0),
        (mask, Some((16, 0.6)), 1.0),
        (mask, Some((12, 0.88)), 0.5),
        (mask, Some((20, 0.68)), 0.5),
        (0, None, 1.0),
    ] {
        bank.command(pads, shade, strength);
        let before = *v.lifts();
        bank.advance(&mut v);
        for b in &bank.keys {
            assert!((before[b.port] - v.lifts[b.port]).abs() < 0.001);
        }
        for _ in 0..24_000 {
            bank.advance(&mut v);
            bank.observe(&mut row);
            for (b, d) in bank.keys.iter().zip(row.chunks_exact(5)) {
                assert!(d.iter().all(|x| x.is_finite()) && d[2] >= 0.);
                let x = v.lifts[b.port];
                assert!((0.0..=1.0).contains(&x));
                let pressed = d[1] as f64 / b.press.lever.travel_m;
                let expected = if b.port == 2 { pressed } else { 1. - pressed };
                assert!((x - expected).abs() < 1e-6);
            }
        }
        for b in &bank.keys {
            let x = v.lifts[b.port];
            assert!(
                (x - b.target).abs() < 0.002,
                "port {}: {x} vs {}",
                b.port,
                b.target
            );
            let down = if b.port == 2 {
                b.target > 0.
            } else {
                b.target < 1.
            };
            assert_eq!(b.press.state.contact_n > 0., down);
        }
    }
}

// G0/G3. A finger sent up while it waits stays off its key, moves
// nothing there, and closes it when one that never left does.
#[cfg(test)]
#[test]
fn a_raised_finger_clears_its_key_and_returns_in_time() {
    use super::{Setup, profile};
    let mut v = Voice::build::<false>(Setup {
        description: profile::CONSERVATOIRE_SOAKED,
        tapered_reed: false,
        ..Setup::default()
    })
    .unwrap();
    let card = || include!("../../../data/instruments/descriptions/oboe/touch.rs");
    let mut closed = [[0_usize; 6]; 2];
    for (raised, closed) in [false, true].into_iter().zip(&mut closed) {
        let mut bank = KeyBank::new(&v, card());
        let (open, mut row) = (bank.mask, [0.; 45]);
        bank.command(open, None, 0.5);
        assert_eq!(bank.free(open, None)[..6], [true; 6]);
        bank.advance(&mut v);
        for _ in 0..SAMPLE_RATE / 2 {
            bank.advance(&mut v);
        }
        if raised {
            bank.raise([0.008; 9]);
        }
        for _ in 0..SAMPLE_RATE / 2 {
            bank.advance(&mut v);
            assert!(bank.keys[..6].iter().all(|b| v.lifts[b.port] > 0.998));
        }
        bank.observe(&mut row);
        for d in row.chunks_exact(5).take(6) {
            let height = f64::from(d[1] - d[0]);
            let near = if raised { 0.0075..0.0085 } else { 0.0..0.001 };
            assert!(near.contains(&height), "{height}");
        }
        bank.raise([0.; 9]);
        for _ in 0..SAMPLE_RATE * 15 / 100 {
            bank.advance(&mut v);
        }
        bank.command(0, None, 0.5);
        for n in 1..=SAMPLE_RATE / 10 {
            bank.advance(&mut v);
            for (t, b) in closed.iter_mut().zip(&bank.keys) {
                if *t == 0 && v.lifts[b.port] < 0.5 {
                    *t = n;
                }
            }
        }
    }
    for (kept, sent) in closed[0].iter().zip(closed[1]) {
        assert!(*kept > 0 && kept.abs_diff(sent) < SAMPLE_RATE / 2000);
    }
}
