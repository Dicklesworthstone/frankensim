//! A person who supplies the pressure, holds the gate shut with the tongue
//! and works the pistons with the fingers.
//!
//! The person is told what to want: a breath, a tongue up or down, a piston
//! down or up. Lungs, jaw, tongue and fingers are the shared tissue of
//! `fs-biomech`, driven by the muscle activation of `fs-control`, so what is
//! wanted arrives late, takes time and can fall short. Nothing here knows
//! what sounds.

use crate::{Diverter, Drive, SAMPLE_RATE};
use fs_biomech::airway::{AdultAirway, OralSeal, Thorax, bounded_draw};
use fs_biomech::flexion::Press;
use fs_control::actuators::muscle::MuscleDynParams;

/// Frames between two steps of the body, 4 kHz.
pub const STRIDE: usize = SAMPLE_RATE / 4000;
const STEP: f64 = STRIDE as f64 / SAMPLE_RATE as f64;

/// Most pistons one hand works here.
pub const FINGERS: usize = 4;
/// Values of [`Body::observe`] for the trunk and head.
pub const TRUNK: usize = 11;
/// Values of [`Body::observe`] for each finger.
pub const DIGIT: usize = 6;

/// Greatest mouth pressure at full lungs `[Pa]`: 233 cm of water. Trumpet
/// players reach 234.6 +- 53.9 (Fiz and others 1993, Chest 104, 1203).
const STRENGTH_PA: f64 = 22_800.0;
/// Open area `[m^2]` and resistance `[Pa s/m^3]` of a nose (estimates).
const NOSE_M2: f64 = 2.0e-4;
const NOSE_PA_S_M3: f64 = 2.5e5;
/// Time in which a draw of breath comes to full speed `[s]` (estimate).
const DRAW_S: f64 = 0.045;
/// The tongue presses at least this much harder than shut, and enough to
/// keep a margin over the breath behind it: closure for each newton, breath
/// carried by the blade for each pascal, and the margin `[N]`.
const LEAST_PRESS: f64 = 0.015;
const PRESS_PER_N: f64 = 0.015 / 0.35;
const BLADE_M2: f64 = 3.5e-5;
const MARGIN_N: f64 = 0.15;

/// Finger lengths over the index finger's, for pistons from the valve end:
/// ring, middle, index, and a little finger for a fourth (estimates).
const SPAN: [f64; FINGERS] = [1.0, 1.07, 1.0, 0.85];
/// Rise and fall of a finger muscle's activation `[s]`, as for the shared
/// key player.
const ACTIVATION_S: [f64; 2] = [0.010, 0.016];
/// Clearance of the resting pad `[m]` (estimate).
const PAD_GAP_M: f64 = 0.3e-3;
/// Tendon paths over a long stroke. `Press::new` has those of a key that
/// moves 3 mm. Pushed five times as far, the flexor must be drawn in
/// further, and the resting extensor must pay out before it resists.
const FLEXOR_REACH_M: f64 = 7.0e-3;
const EXTENSOR_REACH_M: f64 = 5.5e-3;
const EXTENSOR_SLACK_M: f64 = -2.4e-3;
/// A stroke: all the flexor has for this long `[s]`, then what holds the
/// piston down and this much more.
const PUSH_S: f64 = 0.022;
const FIRM: f64 = 0.12;
/// A release: the flexor lets go while the extensor lifts, this hard and
/// for this long `[s]`.
const LIFT: f64 = 0.50;
const LIFT_S: f64 = 0.060;

/// Spring-loaded button on top of a piston.
#[derive(Clone, Copy, Debug)]
pub struct Button {
    /// Spring force with the piston up, less the weight it carries `[N]`.
    pub preload_n: f64,
    /// Part by which that force grows over the stroke.
    pub rise_fraction: f64,
    /// Mass that moves `[kg]`.
    pub mass_kg: f64,
    /// Drag of the oil film `[N s/m]`.
    pub drag_n_s_m: f64,
}

/// What the person wants at one instant.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Orders {
    /// Pressure asked of the lungs above the room `[Pa]`. A negative one
    /// draws breath, through the mouth unless the nose is open.
    pub effort_pa: f64,
    /// Tongue, 0 lowered and 1 shut against the ridge behind the teeth.
    pub closure: f64,
    /// Nose, 0 shut and 1 open to the lungs.
    pub nose: f64,
    /// Open area of the glottis `[m^2]`.
    pub inlet_m2: f64,
    /// Moving mass of the flaps `[kg]`.
    pub mass_kg: f64,
    /// Stiffness of the flaps `[N/m]`.
    pub stiffness_n_m: f64,
    /// Rest position of a flap edge `[m]`.
    pub rest_m: [f64; 2],
    /// Pistons wanted down, from the valve end: above one half is yes.
    pub down: [f64; FINGERS],
}

impl Orders {
    /// Number of values in [`Self::from_values`].
    pub const LEN: usize = 12;

    /// Orders in the sequence of the fields.
    #[must_use]
    pub fn from_values(v: &[f64; Self::LEN]) -> Self {
        Self {
            effort_pa: v[0],
            closure: v[1],
            nose: v[2],
            inlet_m2: v[3],
            mass_kg: v[4],
            stiffness_n_m: v[5],
            rest_m: [v[6], v[7]],
            down: [v[8], v[9], v[10], v[11]],
        }
    }
}

#[derive(Clone)]
struct Finger {
    press: Press,
    seat: f64,
    down: bool,
    since_s: f64,
}

impl Finger {
    fn new(span: f64, button: &Button, travel_m: f64) -> Self {
        let mut press = Press::new(
            span,
            false,
            button.preload_n,
            PAD_GAP_M,
            travel_m,
            button.mass_kg,
        );
        press.lever.spring_rise_fraction = button.rise_fraction;
        press.lever.drag_n_s_m = button.drag_n_s_m;
        press.flexor.excursion_m = FLEXOR_REACH_M;
        press.extensor.excursion_m = EXTENSOR_REACH_M;
        press.extensor.prestretch_m = EXTENSOR_SLACK_M;
        Self {
            seat: (press.hold(1.0) + FIRM).min(1.0),
            press,
            down: false,
            since_s: LIFT_S,
        }
    }

    fn step(&mut self, down: bool, muscle: &MuscleDynParams) {
        if down != self.down {
            (self.down, self.since_s) = (down, 0.0);
        }
        let drive = match (down, self.since_s) {
            (true, t) if t < PUSH_S => [1.0, 0.0],
            (true, _) => [self.seat, 0.0],
            (false, t) if t < LIFT_S => [0.0, LIFT],
            (false, _) => [0.0, 0.0],
        };
        self.since_s += STEP;
        self.press
            .advance(drive, STEP, |u, a| muscle.activation_rate(u, a));
    }

    fn travel(&self) -> f64 {
        self.press.state.slider_m / self.press.lever.travel_m
    }
}

/// What the body does to the device, at its own steps.
#[derive(Clone, Copy, Default)]
struct Posture {
    reservoir_pa: f64,
    gate_m2: f64,
    pistons: [f64; FINGERS],
}

/// The body and its state.
pub struct Body {
    lungs: Thorax,
    lung_pa_s_m3: f64,
    reserve_m3: f64,
    draw_rate: f64,
    inward_m3_s: f64,
    outward_m3_s: f64,
    mouth: OralSeal,
    mouth_width_m: f64,
    fingers: Vec<Finger>,
    muscle: MuscleDynParams,
    phase: usize,
    supplied: f64,
    from: Posture,
    to: Posture,
}

impl Body {
    /// Take up the posture that the first orders ask for, before there is
    /// any breath.
    ///
    /// # Errors
    /// Says when the anatomy or the buttons cannot be used.
    pub fn new(
        button: &Button,
        pistons: &[Diverter],
        first: &Orders,
    ) -> Result<Self, &'static str> {
        let positive = |x: f64| x.is_finite() && x > 0.0;
        if !positive(button.mass_kg)
            || !positive(button.preload_n)
            || !(0.0..=10.0).contains(&button.rise_fraction)
            || !(0.0..=100.0).contains(&button.drag_n_s_m)
            || pistons.len() > FINGERS
        {
            return Err("a hand needs at most four buttons with a spring and a mass");
        }
        let adult = AdultAirway::load().ok_or("unreadable airway card")?;
        let lungs = Thorax::from_mep(adult.chest, STRENGTH_PA).ok_or("unusable chest")?;
        let mouth = OralSeal::new(
            adult.mandible_lever_m,
            adult.tongue_rest_gap_m,
            adult.tongue_width_m,
            adult.corner_width_m,
        )
        .ok_or("unusable mouth")?;
        let [left, right] = adult.chest.resistance;
        // Both corners of the mouth with the jaw dropped by a centimetre.
        let wide = 2.0 * adult.corner_width_m * 0.010;
        let mut body = Self {
            draw_rate: lungs.inspiration(1500.0, wide) / DRAW_S,
            lungs,
            lung_pa_s_m3: left * right / (left + right),
            reserve_m3: adult.chest.initial,
            inward_m3_s: 0.0,
            outward_m3_s: 0.0,
            mouth,
            mouth_width_m: adult.tongue_width_m,
            fingers: pistons
                .iter()
                .zip(SPAN)
                .map(|(d, span)| Finger::new(span, button, d.stroke_m))
                .collect(),
            muscle: MuscleDynParams {
                tau_act_s: ACTIVATION_S[0],
                tau_deact_s: ACTIVATION_S[1],
                ..MuscleDynParams::default()
            },
            phase: 0,
            supplied: 0.0,
            from: Posture::default(),
            to: Posture::default(),
        };
        for _ in 0..1200 {
            body.mouth.step(STEP, 0.0, first.closure);
            body.reach(first);
        }
        body.to = body.posture(0.0);
        body.from = body.to;
        Ok(body)
    }

    fn reach(&mut self, orders: &Orders) {
        for (finger, down) in self.fingers.iter_mut().zip(orders.down) {
            finger.step(down > 0.5, &self.muscle);
        }
    }

    fn posture(&self, reservoir_pa: f64) -> Posture {
        let mut pistons = [0.0; FINGERS];
        for (p, finger) in pistons.iter_mut().zip(&self.fingers) {
            *p = finger.travel();
        }
        Posture {
            reservoir_pa,
            gate_m2: self.mouth.airway,
            pistons,
        }
    }

    // `out` is the mean flow that left the lungs into the passage.
    fn step(&mut self, orders: &Orders, out: f64) {
        let asked = orders.effort_pa;
        let nose = orders.nose.clamp(0.0, 1.0);
        let blow = asked.max(0.0);
        // Through the nose the mouth stays as it is.
        let through_mouth = if nose > 0.0 { blow } else { asked };
        let harder = LEAST_PRESS.max(PRESS_PER_N * (BLADE_M2 * blow + MARGIN_N));
        self.mouth
            .step(STEP, through_mouth, orders.closure * (1.0 + harder));

        let area = if asked >= 0.0 {
            0.0
        } else if nose > 0.0 {
            NOSE_M2 * nose
        } else {
            self.mouth.intake_area(self.mouth.corners)
        };
        let lungs = &mut self.lungs;
        let missing = self.reserve_m3 - (lungs.left + lungs.right);
        self.inward_m3_s = bounded_draw(
            lungs.inspiration(-asked, area),
            self.inward_m3_s,
            missing,
            self.draw_rate,
            STEP,
        );
        // At rest with the nose open, recoil lets the breath go.
        let sigh = if asked == 0.0 && nose > 0.0 {
            lungs.recoil.max(0.0) / (self.lung_pa_s_m3 + NOSE_PA_S_M3 / nose)
        } else {
            0.0
        };
        self.outward_m3_s = out + sigh;
        let given = blow.min(lungs.limit());
        lungs.advance(STEP, self.outward_m3_s, self.inward_m3_s, given, area);

        self.reach(orders);
        self.from = self.to;
        self.to = self.posture(given);
    }

    /// Advance one output frame. `supplied_m3_s` is the flow that left the
    /// lungs into the passage during the frame before.
    pub fn frame(&mut self, orders: &Orders, supplied_m3_s: f64) -> Drive {
        self.supplied += supplied_m3_s;
        if self.phase == 0 {
            let out = std::mem::take(&mut self.supplied) / STRIDE as f64;
            self.step(orders, out);
        }
        self.phase += 1;
        let t = self.phase as f64 / STRIDE as f64;
        self.phase %= STRIDE;
        self.drive(orders, t)
    }

    /// The device's controls in the posture the body has now.
    #[must_use]
    pub fn rest(&self, orders: &Orders) -> Drive {
        self.drive(orders, 1.0)
    }

    fn drive(&self, orders: &Orders, t: f64) -> Drive {
        let mix = |a: f64, b: f64| a + t * (b - a);
        let (a, b) = (&self.from, &self.to);
        Drive {
            reservoir_pa: mix(a.reservoir_pa, b.reservoir_pa),
            inlet_m2: orders.inlet_m2,
            gate_m2: mix(a.gate_m2, b.gate_m2),
            mass_kg: orders.mass_kg,
            stiffness_n_m: orders.stiffness_n_m,
            rest_m: orders.rest_m,
            pistons: std::array::from_fn(|i| mix(a.pistons[i], b.pistons[i])),
        }
    }

    /// Time from the order to the middle of the travel, down and up `[s]`.
    /// A person knows this of the own hand and orders that much earlier.
    #[must_use]
    pub fn lag_s(&self, piston: usize) -> [f64; 2] {
        let Some(finger) = self.fingers.get(piston) else {
            return [0.0; 2];
        };
        let mut finger = finger.clone();
        let mut until = |down: bool| {
            let mut n = 0;
            while (finger.travel() > 0.5) != down && n < 4000 {
                finger.step(down, &self.muscle);
                n += 1;
            }
            // Come to rest at that end before the next stroke.
            for _ in 0..1600 {
                finger.step(down, &self.muscle);
            }
            f64::from(n) * STEP
        };
        until(false);
        [until(true), until(false)]
    }

    /// Present state for a view. Lungs left and right (mL), recoil and
    /// muscle pressure (Pa), descent of the diaphragm (mm), flow out and in
    /// (mL/s), jaw (rad), gap over the tongue (mm), its force on the ridge
    /// (N) and opening of the mouth's corners (mm²). Then for each piston:
    /// pad and piston (mm), force between them, flexor and extensor tension
    /// (N) and curl of the finger (rad).
    pub fn observe(&self, out: &mut Vec<f32>) {
        let (l, m) = (&self.lungs, &self.mouth);
        let trunk: [f64; TRUNK] = [
            l.left * 1e6,
            l.right * 1e6,
            l.recoil,
            l.muscle,
            l.descent() * 1e3,
            self.outward_m3_s * 1e6,
            self.inward_m3_s * 1e6,
            m.jaw.x,
            m.airway / self.mouth_width_m * 1e3,
            m.contact,
            m.corners * 1e6,
        ];
        out.extend(trunk.map(|x| x as f32));
        for finger in &self.fingers {
            let p = &finger.press;
            let q = p.state.angle_rad;
            let digit: [f64; DIGIT] = [
                (p.lever.jacobian_m_rad * q - p.lever.gap_m) * 1e3,
                p.state.slider_m * 1e3,
                p.state.contact_n,
                p.flexor.tension_n(q, p.flex),
                p.extensor.tension_n(q, p.extend),
                q,
            ];
            out.extend(digit.map(|x| x as f32));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::duct::GasMedium;
    use crate::duct::finite_line::LineSpec;

    const BUTTON: Button = Button {
        preload_n: 2.2,
        rise_fraction: 0.4,
        mass_kg: 0.045,
        drag_n_s_m: 0.5,
    };

    fn pistons(n: usize) -> Vec<Diverter> {
        let gas = GasMedium {
            density: 1.2,
            bulk_modulus: 1.42e5,
            kinematic_viscosity: 1.5e-5,
            prandtl: 0.71,
            gamma: 1.4,
        };
        (0..n)
            .map(|i| Diverter {
                name: format!("loop{i}"),
                loop_line: LineSpec {
                    stations_m: vec![[0.0, 0.006], [0.1, 0.006]],
                    gas: [gas, gas],
                },
                hole_radius_m: 0.006,
                stroke_m: 0.0165,
                passage_m: 0.002,
                bore_m: 0.0165,
            })
            .collect()
    }

    fn idle() -> Orders {
        Orders {
            effort_pa: 0.0,
            closure: 1.0,
            nose: 0.0,
            inlet_m2: 8e-5,
            mass_kg: 1e-4,
            stiffness_n_m: 1000.0,
            rest_m: [0.0, 1e-4],
            down: [0.0; FINGERS],
        }
    }

    fn volume(b: &Body) -> f64 {
        b.lungs.left + b.lungs.right
    }

    // Filling a balloon through a hose: what the chest loses is what went
    // through the hose, and what a breath brings back is what came in.
    #[test]
    fn g1_air_is_neither_made_nor_lost() {
        let mut b = Body::new(&BUTTON, &pistons(3), &idle()).unwrap();
        let start = volume(&b);
        let flow = 2.0e-4;
        let blow = Orders {
            effort_pa: 4000.0,
            closure: 0.0,
            ..idle()
        };
        for _ in 0..2 * SAMPLE_RATE {
            b.frame(&blow, flow);
        }
        // The chest is billed once a stride: let it settle the last one.
        for _ in 0..STRIDE {
            b.frame(&blow, 0.0);
        }
        let after = volume(&b);
        assert!((start - after - 2.0 * flow).abs() < 1e-12);
        let draw = Orders {
            effort_pa: -2200.0,
            closure: 0.0,
            ..idle()
        };
        let mut came = 0.0;
        for n in 0..SAMPLE_RATE / 4 {
            b.frame(&draw, 0.0);
            if n % STRIDE == 0 {
                came += b.inward_m3_s * STEP;
            }
        }
        assert!((volume(&b) - after - came).abs() < 1e-12);
        assert!(came > 1.5e-4, "a quarter of a second drew {came} m3");
        assert!(volume(&b) <= start + 1e-9);
    }

    // A pressure gauge with the outlet shut: the muscles give what is asked
    // and never more than they have.
    #[test]
    fn g1_pressure_stops_at_the_strength_of_the_chest() {
        let mut b = Body::new(&BUTTON, &pistons(0), &idle()).unwrap();
        let mut read = |ask: f64| {
            let o = Orders {
                effort_pa: ask,
                ..idle()
            };
            (0..SAMPLE_RATE / 10).fold(0.0, |_, _| b.frame(&o, 0.0).reservoir_pa)
        };
        assert!((read(9000.0) - 9000.0).abs() < 1e-6);
        let most = read(60_000.0);
        assert!((12_000.0..=STRENGTH_PA).contains(&most), "{most}");
    }

    // The tongue holds against the breath behind it and then lets it go.
    #[test]
    fn g1_a_shut_mouth_does_not_leak() {
        let mut b = Body::new(&BUTTON, &pistons(0), &idle()).unwrap();
        for ask in [3000.0, 9000.0, 15_000.0] {
            let mut o = Orders {
                effort_pa: ask,
                ..idle()
            };
            let mut gate = 0.0;
            for _ in 0..SAMPLE_RATE / 4 {
                gate = b.frame(&o, 0.0).gate_m2;
            }
            assert_eq!(gate, 0.0, "leaks at {ask} Pa");
            o.closure = 0.0;
            for _ in 0..SAMPLE_RATE / 4 {
                gate = b.frame(&o, 0.0).gate_m2;
            }
            assert!(gate > 9e-5, "opens to {gate} m2");
        }
    }

    // A finger is slow, reaches both ends, and does what it said it would.
    #[test]
    fn g1_strokes_take_the_time_the_hand_expects() {
        let mut b = Body::new(&BUTTON, &pistons(3), &idle()).unwrap();
        for k in 0..3 {
            let lag = b.lag_s(k);
            for (down, lag) in [(1.0, lag[0]), (0.0, lag[1])] {
                assert!((0.008..0.060).contains(&lag), "finger {k}: {lag} s");
                let mut o = idle();
                o.down[k] = down;
                let (mut crossed, mut last, mut fastest) = (None, None, 0.0_f64);
                for n in 0..SAMPLE_RATE / 2 {
                    let x = b.frame(&o, 0.0).pistons[k];
                    if crossed.is_none() && (x > 0.5) == (down > 0.5) {
                        crossed = Some(n as f64 / SAMPLE_RATE as f64);
                    }
                    if let Some(before) = last {
                        let rate: f64 = (x - before) * SAMPLE_RATE as f64;
                        fastest = fastest.max(rate.abs() * 0.0165);
                    }
                    last = Some(x);
                }
                let crossed = crossed.expect("the piston never crossed");
                assert!((crossed - lag).abs() < 2.0 * STEP, "{crossed} for {lag}");
                assert!((last.unwrap() - down).abs() < 1e-9);
                assert!((0.3..4.0).contains(&fastest), "{fastest} m/s");
            }
        }
    }

    // A hand that has too little strength for the spring does not get there.
    #[test]
    fn g1_a_spring_can_be_too_stiff() {
        let stiff = Button {
            preload_n: 90.0,
            ..BUTTON
        };
        let mut b = Body::new(&stiff, &pistons(1), &idle()).unwrap();
        let mut o = idle();
        o.down[0] = 1.0;
        let x = (0..SAMPLE_RATE).fold(0.0, |_, _| b.frame(&o, 0.0).pistons[0]);
        assert!(x < 0.5, "{x}");
    }
}
