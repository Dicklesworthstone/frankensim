//! A single live press. MIDI and the screen specify an effort, or the
//! speed of the blow that a practised effort would give. There
//! is no fingering in conventional MIDI, so the operator specifies the
//! digit. Keys in a chord are independent. On repetition a new finger
//! can meet the same moving lever before it reaches the back rail. The
//! controller timestamps let-off, as it would with two key sensors.
//! Do not delay sound by the approach time a second time.
use fs_biomech::normal_press::{Forces, Limb, Mechanism, State};
#[path = "../../fs-biomech/blocks/driven_lever.rs"]
mod driven_lever;
use driven_lever::{Motion, Samples, ease};
use fs_time::adaptive::{
    AdaptiveState, PiController,
    events::{
        EventDirection, InitialEvent,
        multiple::{
            EventOrder, EventSetAdvance, EventSetOptions, EventSpec, rk45_until_any_event_observed,
        },
    },
};

#[path = "../../../data/instruments/descriptions/piano/action.rs"]
mod action;

/// State of the player's finger on first contact. Conventional note-on
/// velocity specifies effort, so it does not uniquely specify this state.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Approach {
    #[default]
    Natural,
    Pressed,
    Struck,
}

/// Mechanical observations at release of the jack. The force and
/// compression maxima need not coincide with this instant.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Throw {
    /// Lever at finger contact, positive down. Before roller pickup.
    pub pickup_m: f64,
    pub pickup_m_s: f64,
    pub approach_m_s: f64,
    pub hammer_m_s: f64,
    pub elapsed_s: f64,
    /// Mean commanded speed over a nominal dip. The actual jack
    /// release time depends on tissue compression and lever dynamics.
    pub motor_m_s: f64,
    pub peak_normal_n: f64,
    pub peak_flexor_n: f64,
    pub peak_extensor_n: f64,
    pub peak_compression_m: f64,
    pub depth_m: f64,
}

/// One physical observation. The fields use the same SI layout as the
/// concert action: bone and lever positions and speeds, pressure-patch
/// load, skin and pulp compression, area, two cable pulls and ligament
/// moment. Time is relative to the start of this phase of the stroke.
#[derive(Clone, Copy, Debug)]
pub struct TouchSample {
    pub elapsed_s: f64,
    pub state: State,
    pub forces: Forces,
}

impl TouchSample {
    pub fn fields(self) -> [f32; 11] {
        let u = self.state;
        let f = self.forces;
        let p = f.patch;
        [u[0], u[1], u[2], u[3], p.force, p.skin_m, p.pulp_m, p.area_m2,
            f.flexor, f.extensor, f.ligament_nm].map(|x| x as f32)
    }
}

/// What the player brings to the key.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Intent {
    /// The linear 0..4.5 m/s controller scale, before transmission through
    /// flesh and the key. The speed of the blow is what comes out of it.
    Effort(f64),
    /// Speed of the hammer at let-off [m/s]. A key sensor reports, and a
    /// score asks for, the blow and not the contraction behind it.
    Hammer(f64),
}

/// Effort uses the linear 0..4.5 m/s controller scale, before transmission
/// through flesh and the key. No inverse fitting to a desired strike speed.
/// Return None if the launch cannot be physically realized.
pub fn press(midi: u8, digit: usize, effort: f64, head_kg: f64) -> Option<Throw> {
    launch(midi, digit, contraction(effort)?, head_kg, Approach::Natural, (0., 0.), None).map(|(t, _, _)| t)
}

/// The same press by a player who has practised the blow.
pub fn strike(midi: u8, digit: usize, hammer_m_s: f64, head_kg: f64) -> Option<Throw> {
    rehearse(midi, digit, hammer_m_s, head_kg, Approach::Natural, (0., 0.), &mut Vec::new()).map(|(t, _, _)| t)
}

/// Keys to the bottom per second, at piano and at forte.
const TEMPO: [f64; 2] = [1. / 0.160, 1. / 0.025];
/// Peak speed of a striking fingertip at forte [m/s].
const STRUCK: f64 = 0.748;

/// Mean speed commanded over the nominal dip, and the speed at which a
/// striking fingertip arrives with that contraction [m/s].
fn contraction(effort: f64) -> Option<(f64, f64)> {
    if !(effort > 0. && effort <= crate::MIDI_MAXIMUM_VELOCITY_M_S) {
        return None;
    }
    // Goebl, Bresin & Galembo (JASA 118, 2005), p. 1154, citing
    // Askenfelt & Jansson: about 160 ms to bottom at piano, 25 ms
    // at forte. Use those tempos to set the scale of the player's
    // contraction, with uniform acceleration from rest and a linear
    // tempo control. Neither the actual travel time nor the speed
    // at let-off is prescribed. A step in motor velocity excites
    // an oscillation that can reverse adjacent soft MIDI dynamics.
    let fraction = effort / crate::MIDI_MAXIMUM_VELOCITY_M_S;
    let speed = action::WHITE_DIP * (TEMPO[0] + (TEMPO[1] - TEMPO[0]) * fraction);
    // Furuya et al., BMC Neurosci. 11, 82 (2010), table 1,
    // doi:10.1186/1471-2202-11-82. Their mean struck-forte peak
    // fingertip speed sets the scale. Arrival at that peak and
    // proportional scaling by controller effort are player estimates.
    Some((speed, STRUCK * effort / crate::MIDI_MAXIMUM_VELOCITY_M_S))
}

/// Find the contraction with which this digit, on this station of this key
/// and with the lever where it is now, lets the jack go at the wanted speed.
/// Flesh, lever and hammer still decide everything else, the time the key
/// takes included. Slower than the 160 ms of a quiet touch is allowed.
/// Within 2 % (0.17 dB), a sixth of the scatter of a pianist's fingers in a
/// running line. A blow softer or harder than this finger can make becomes
/// the softest or the hardest it can.
fn rehearse(midi: u8, digit: usize, hammer_m_s: f64, head_kg: f64, approach: Approach, pickup: (f64, f64),
    attack: &mut Vec<TouchSample>)
    -> Option<(Throw, Mechanism, State)> {
    if !(hammer_m_s > 0. && hammer_m_s <= 8.) {
        return None;
    }
    let drive = |speed: f64| (speed, STRUCK * ((speed / action::WHITE_DIP - TEMPO[0]) / (TEMPO[1] - TEMPO[0])).clamp(0., 1.));
    // The first try and the slope of the next ones come from the middle of
    // the keyboard. They decide the number of tries and where inside the
    // 2 % the search ends, nothing else.
    let slope = 0.0404 + 0.0083 * hammer_m_s;
    let mut speed = 0.034 + (0.0404 + 0.00415 * hammer_m_s) * hammer_m_s;
    let (mut slow, mut fast) = (0., f64::INFINITY);
    let mut nearest: Option<(f64, f64)> = None;
    for _ in 0..12 {
        attack.clear();
        let thrown = launch(midi, digit, drive(speed), head_kg, approach, pickup, Some(&mut *attack));
        let error = match &thrown {
            Some((t, _, _)) => t.hammer_m_s - hammer_m_s,
            // Too weak to lift the hammer to let-off, or too hard for the flesh.
            None if speed < 0.1 => f64::NEG_INFINITY,
            None => f64::INFINITY,
        };
        if error.abs() <= 0.02 * hammer_m_s {
            return thrown;
        }
        if thrown.is_some() && nearest.is_none_or(|(e, _)| error.abs() < e) {
            nearest = Some((error.abs(), speed));
        }
        if error < 0. { slow = speed } else { fast = speed }
        if fast - slow < 0.01 * fast {
            break;
        }
        let next = speed - error * slope;
        speed = if next > slow && next < fast { next } else if fast.is_finite() { 0.5 * (slow + fast) } else { 1.3 * slow };
    }
    attack.clear();
    launch(midi, digit, drive(nearest?.1), head_kg, approach, pickup, Some(attack))
}

/// Nominal finger stations [mm behind the white key front], ordered
/// thumb to little on white then raised keys. Same relaxed hand as
/// steinway_fingering.plan before its score-specific wrist solve.
/// MIDI has no longitudinal contact coordinate. This is player intent.
pub const TOUCH_STATIONS_MM: [[u8; 5]; 2] = [[22, 36, 39, 36, 28], [60, 73, 77, 72, 63]];

fn launch(midi: u8, digit: usize, (speed, struck): (f64, f64), head_kg: f64, approach: Approach,
    pickup: (f64, f64), mut attack: Option<&mut Vec<TouchSample>>)
    -> Option<(Throw, Mechanism, State)> {
    if !(21..=108).contains(&midi)
        || !(0.002..=0.020).contains(&head_kg)
    {
        return None;
    }
    let black = matches!(midi % 12, 1 | 3 | 6 | 8 | 10);
    let station = TOUCH_STATIONS_MM[usize::from(black)].get(digit.checked_sub(1)?)?;
    let depth_m = f64::from(*station) * 0.001;
    let limb = Limb::finger(digit, action::posture(digit, 0.), 0.)?;
    let m = action::assemble(limb, depth_m, head_kg, Some(midi))?;
    let acceleration = 2. * speed * speed / action::WHITE_DIP;
    let approach_m_s = match approach {
        Approach::Natural => action::approach(speed),
        Approach::Pressed => 0.,
        Approach::Struck => struck,
    };
    let initial = action::pickup(&m, pickup.0, pickup.1, approach_m_s);
    let drive = |t: f64| (initial[0] + 0.5 * t * t * acceleration, t * acceleration);
    if let Some(trace) = &mut attack {
        trace.push(TouchSample { elapsed_s: 0., state: initial, forces: m.forces(&initial, drive(0.)) });
    }
    let mut state = AdaptiveState::new(0., &initial, 0.00005);
    let mut peak = [0_f64; 4];
    let mut u = [0.; 4];
    let result = rk45_until_any_event_observed(
        &mut state,
        &|t, u, du| m.derivative(u, drive(t), du),
        &|_, _, u| u[2] - action::ESCAPE,
        &[EventSpec {
            id: 0,
            direction: EventDirection::Rising,
            initial: InitialEvent::Ignore,
        }],
        0.55,
        2e-5,
        1e-8,
        &PiController::default(),
        4096,
        &EventSetOptions {
            max_step: 0.0006,
            scan_substeps: 1,
            time_tolerance: 1.0e-9,
            max_iterations: 40,
            order: EventOrder::RequireSeparated,
        },
        &mut || false,
        &mut |step, cut| {
            step.evaluate_into(cut, &mut u)?;
            let f = m.forces(&u, drive(cut));
            if let Some(trace) = &mut attack {
                trace.push(TouchSample { elapsed_s: cut, state: u, forces: f });
            }
            peak[0] = peak[0].max(f.patch.force);
            peak[1] = peak[1].max(f.flexor);
            peak[2] = peak[2].max(f.extensor);
            peak[3] = peak[3].max(u[0] - m.lever.arm * u[2]);
            Ok(())
        },
    ).ok()?;
    let hammer_m_s = state.u[3] * action::RATIO;
    if !matches!(result, EventSetAdvance::Event(_))
        || !limb.pad.admissible(peak[3])
        || !(hammer_m_s > 0. && hammer_m_s <= 8.)
    {
        return None;
    }
    let result = Throw {
        pickup_m: pickup.0,
        pickup_m_s: pickup.1,
        approach_m_s,
        hammer_m_s,
        elapsed_s: state.t,
        motor_m_s: speed,
        peak_normal_n: peak[0],
        peak_flexor_n: peak[1],
        peak_extensor_n: peak[2],
        peak_compression_m: peak[3],
        depth_m,
    };
    Some((result, m, state.u.as_slice().try_into().ok()?))
}

/// Only commands call the ODE solver. While rendering, the key and
/// damper read the same dense trajectory on the mechanical clock.
/// The final held equilibrium is retained until an actual release.
#[derive(Clone)]
pub(crate) struct LeverMotion {
    mechanism: Mechanism,
    trajectory: Samples,
    position: f64,
    escape_target: f64,
    drive: (f64, f64, f64),
    pub(crate) attack: Vec<TouchSample>,
}

impl LeverMotion {
    const HZ: f64 = 2000.;

    /// Controller time already denotes let-off. Use the available return
    /// state as the boundary of the incoming press. If the message outruns
    /// the jack, take the first reset crossing on that same solved return.
    /// Never advance the audible clock or lower the intervening dampers here.
    fn pickup(&self) -> Result<(f64, f64), String> {
        if self.position >= (self.trajectory.data.len() - 1) as f64 {
            return Ok((0., 0.));
        }
        let mut a = self.state();
        if a[2] <= action::REPEAT {
            return Ok((a[2], a[3]));
        }
        for (b, _) in &self.trajectory.data[self.position as usize + 1..] {
            if b[2] <= action::REPEAT {
                let t = (action::REPEAT - a[2]) / (b[2] - a[2]);
                return Ok((action::REPEAT, a[3] + t * (b[3] - a[3])));
            }
            a = *b;
        }
        Err("lever did not clear the repetition jack".into())
    }

    pub(crate) fn down(midi: u8, digit: usize, intent: Intent, head_kg: f64, approach: Approach,
        returning: Option<&Self>)
        -> Result<(Throw, Self), String> {
        let pickup = returning.map(Self::pickup).transpose()?.unwrap_or_default();
        let mut attack = Vec::with_capacity(128);
        let (t, mut m, u) = match intent {
            Intent::Effort(effort) => contraction(effort)
                .and_then(|drive| launch(midi, digit, drive, head_kg, approach, pickup, Some(&mut attack))),
            Intent::Hammer(speed) => rehearse(midi, digit, speed, head_kg, approach, pickup, &mut attack),
        }.ok_or("press did not reach let-off")?;
        m.lever.mass_kg -= action::reflected_head(head_kg) * action::RATIO * action::RATIO;
        let hold = action::WHITE_DIP * m.lever.arm + 0.0021;
        let mut motion = Self {
            mechanism: m,
            trajectory: Samples { rate: Self::HZ, data: Vec::new() },
            position: 0.,
            drive: (0., 0., 0.),
            attack,
            escape_target: m.lever.arm * pickup.0 + (t.motor_m_s * t.elapsed_s).powi(2) / action::WHITE_DIP,
        };
        motion.solve(u, motion.escape_target, hold, 0.012, 0.100)?;
        Ok((t, motion))
    }

    fn solve(&mut self, initial: State, from: f64, to: f64, duration: f64, end: f64) -> Result<(), String> {
        let mut state = AdaptiveState::new(0., &initial, 0.00005);
        let mut next = Samples { rate: Self::HZ, data: Vec::with_capacity((end * Self::HZ) as usize + 1) };
        self.mechanism.advance(&mut state, end, None, |t| ease(from, to, t, duration), Some(&mut next))?;
        if next.data.is_empty() || next.data.iter().any(|(u, _)| {
            !u.iter().all(|v| v.is_finite()) ||
            !self.mechanism.limb.pad.admissible(u[0] - self.mechanism.lever.arm * u[2])
        }) {
            return Err("contact beyond soft tissue travel".into());
        }
        self.trajectory = next;
        self.drive = (from, to, duration);
        self.position = 0.;
        Ok(())
    }

    fn state(&self) -> State {
        let i = self.position as usize;
        let a = self.trajectory.data[i].0;
        if let Some((b, _)) = self.trajectory.data.get(i + 1) {
            let x = self.position - i as f64;
            std::array::from_fn(|j| a[j] + x * (b[j] - a[j]))
        } else {
            a
        }
    }

    pub(crate) fn withdraw(&mut self, seconds: f64) -> Result<(), String> {
        let u = self.state();
        let hold = action::WHITE_DIP * self.mechanism.lever.arm + 0.0021;
        let (from, _) = ease(self.escape_target, hold, self.position / Self::HZ, 0.012);
        // Follow the motion through the rebounds on the back rail. With
        // a compliant cloth the key can still be well clear of it
        // 125 ms after a brisk release. Do not freeze that excursion.
        self.solve(u, from, -0.004, seconds, seconds + 0.220)
    }

    pub(crate) fn dip(&self) -> f64 { self.state()[2] }

    pub(crate) fn contact(&self) -> TouchSample {
        let state = self.state();
        let elapsed_s = self.position / Self::HZ;
        let (from, to, duration) = self.drive;
        let forces = self.mechanism.forces(&state, ease(from, to, elapsed_s, duration));
        TouchSample { elapsed_s, state, forces }
    }

    pub(crate) fn advance(&mut self, dt: f64) -> (f64, bool) {
        let end = (self.trajectory.data.len() - 1) as f64;
        self.position = (self.position + dt * Self::HZ).min(end);
        let fraction = (self.dip() - action::LIFT) / (action::WHITE_DIP - action::LIFT);
        (fraction.clamp(0., 1.), self.position < end)
    }
}
