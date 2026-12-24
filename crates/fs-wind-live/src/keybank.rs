//! Fingertips on spring-return buttons. The player asks for key positions.
//! Only mechanical travel opens the corresponding branches of the bore.
use super::{SAMPLE_RATE, Voice};
use fs_biomech::{flexion::Press, pulp::Relaxing};
use fs_control::actuators::muscle::MuscleDynParams;

// Match the shared touch player's 4 kHz contact step. Average neural
// excitation over the interval, including a reversal inside the step.
const STRIDE: usize = SAMPLE_RATE / 4000;
const STEP: f64 = STRIDE as f64 / SAMPLE_RATE as f64;
type Posture = [f64; 5];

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
            d.flexor.tension_n(q, d.flex),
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

    fn read(&self, phase: usize, j: usize) -> f64 {
        let t = (phase % STRIDE) as f64 / STRIDE as f64;
        self.from[j] + t * (self.to[j] - self.from[j])
    }
}

pub(super) struct KeyBank<const N: usize> {
    keys: [Button; N],
    mask: u32,
    phase: usize,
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
        }
    }

    pub fn command(&mut self, pads: u32, shade: Option<(usize, f64)>, strength: f64) {
        for b in &mut self.keys {
            let lift = match shade {
                Some((i, u)) if i == b.port => u,
                _ => f64::from((pads >> b.port) & 1),
            };
            let down = b.depression(lift);
            if down == 1. {
                // The velocity gesture recruits more or less flexor.
                b.excitation = (b.seat + 0.10 * strength).min(1.);
            } else if lift != b.target {
                b.excitation = if down == 0. { 0. } else { b.hold(down) };
            }
            b.target = lift;
        }
    }

    pub fn advance(&mut self, voice: &mut Voice) {
        voice.slew_pads(self.mask);
        self.phase += 1;
        for b in &mut self.keys {
            voice.lifts[b.port] = b.sample(self.phase);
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
