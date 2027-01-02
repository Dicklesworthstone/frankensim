//! Bounded network of tensioned spans driven by moving friction contacts.
//! The browser ABI is a host for this assembly. Compile the owner's leaves
//! directly here, as in fs-wind-live, so the worklet needs no JS imports,
//! native executor or calibration/history allocation.
mod assembly;
mod cycle_loss;
use assembly::{Assembly, CAPACITY};
pub use assembly::{Band, Cable, Invalid, Pivot};
#[path = "../../fs-vfit/src/waveguide/causal_transit.rs"]
pub mod causal_transit;
#[path = "../../fs-vfit/src/waveguide/flexural.rs"]
pub mod flexural;
mod grip;
#[path = "../../fs-vfit/src/waveguide/hysteretic.rs"]
pub mod hysteretic;
#[path = "../../fs-vfit/src/impedance.rs"]
pub mod impedance;
#[path = "../../fs-modal/src/moving_span.rs"]
pub mod moving_span;
pub mod passing;
mod player;
#[path = "../../fs-vfit/src/quadratic_loss.rs"]
pub mod quadratic_loss;
pub mod rebound;
pub mod record;
#[path = "../../fs-tribo/src/rosin_thermal/finite_memory.rs"]
pub mod rosin;
#[path = "../../fs-vfit/src/waveguide/section.rs"]
pub mod section;
#[path = "../../fs-vfit/src/waveguide/short_span.rs"]
pub mod short_span;
mod string;
#[path = "../../fs-modal/src/wave_ports.rs"]
pub mod wave_ports;
#[path = "../../fs-vfit/src/waveguide/error.rs"]
pub mod waveguide;
use fs_biomech::digit::{self, Digit};
use passing::Passing;
use player::{Attack, Stroke};
use rosin::Law;
use std::cell::RefCell;
use string::{PivotBar, StringState, Wrist};
use wave_ports::ModalJunction;

/// Integration rate in Hz. Each delay line is admitted at this rate.
pub const RATE: f64 = 96000.;
const FRAMES: usize = 128;
const PROBES: usize = 7;
const CHANNEL: usize = FRAMES + PROBES;
/// Tangential ports 0–3 followed by normal ports 4–7.
pub type Ports = [f64; 8];

/// A moving bundle in contact with tensioned cables on a flexible support.
/// All port variables are in SI units. No player or acoustic sink is needed.
#[derive(Clone)]
pub struct SpanNetwork {
    assembly: Assembly,
    shell: ModalJunction<8>,
    pivot: PivotBar,
    ribbon: [moving_span::MovingSpan; 2],
    rocking: Option<usize>,
    strings: Vec<StringState>,
    law: std::sync::Arc<Law>,
    step: usize,
    failed: bool,
}

/// Collocated port observations of a single integration step. Positive
/// support power is force times speed. Unconnected channels are zero.
#[derive(Debug)]
pub struct Response {
    pub force_n: Ports,
    pub velocity_m_s: Ports,
    pub normal_reaction_n: [f64; 4],
    pub traction_n: [f64; 4],
    pub temperature_rise_k: [f64; 4],
}

#[derive(Clone)]
struct LiveControl {
    system: SpanNetwork,
    player: player::Player,
    grip: Option<grip::Grip>,
    elapsed: f64,
    rocking: Option<[f64; 2]>,
    roll_phase: f64,
    filter: [Ports; 16],
    velocity: Ports,
    draw_speed: f64,
    vibrato: f64,
    pressure: f64,
    bearing: [f64; 4],
    active: bool,
    tail: usize,
    ring_frames: Option<usize>,
    pending: u8,
    // The plucking finger and its passes under way, one per string.
    finger: Option<Digit>,
    passes: [Option<Passing>; 4],
}
impl SpanNetwork {
    /// Each mass-normalized mode supplies ω in rad/s, viscous loss in
    /// 1/s, then signed participation at each of the eight support ports.
    /// Up to four cable crossings and 2048 modes fit the coefficient buffer.
    pub fn new(
        band: Band,
        pivot: Pivot,
        cables: &[Cable],
        modes: &[[f64; 10]],
        coating: rosin::Layer,
    ) -> Result<Self, Invalid> {
        let assembly = Assembly::mechanical(band, pivot, cables)?;
        Self::prepare(assembly, modes.as_flattened(), coating, None)
    }

    /// Allow each round cable to roll in a groove. Supply the lateral
    /// centring stiffness in N/m per occupied slot (zero for a flat
    /// support). Requires resolved twist travel on both sides.
    pub fn guided(
        band: Band,
        pivot: Pivot,
        cables: &[Cable],
        modes: &[[f64; 10]],
        coating: rosin::Layer,
        stiffness_n_m: [f64; 4],
    ) -> Result<Self, Invalid> {
        let assembly = Assembly::mechanical(band, pivot, cables)?;
        Self::prepare(assembly, modes.as_flattened(), coating, Some(stiffness_n_m))
    }

    /// Resolve cyclic loss on the long torsional returns. Preflight
    /// every active line before changing one. Only valid at rest.
    pub fn resolve_twist(&mut self) -> Result<(), Invalid> {
        if self.step != 0 || self.failed {
            return Err(Invalid::Drive);
        }
        let laws = self
            .strings
            .iter()
            .map(|s| s.cycle_loss(self.assembly.supports))
            .collect::<Result<Vec<_>, _>>()?;
        for (s, law) in self.strings.iter_mut().zip(laws) {
            s.cycles = law;
        }
        Ok(())
    }

    fn prepare(
        assembly: Assembly,
        modes: &[f64],
        coating: rosin::Layer,
        rolling: Option<[f64; 4]>,
    ) -> Result<Self, Invalid> {
        assembly.check_modes(modes)?;
        let support = assembly.supports;
        let strings: Vec<_> = assembly.wires[..support.count]
            .iter()
            .enumerate()
            .map(|(i, &wire)| {
                StringState::new(wire, assembly.strip, support, rolling.map(|k| k[i]))
            })
            .collect::<Result<_, _>>()?;
        // The two spans at each port contribute in parallel. Unused ports
        // have zero participation, zero incident waves and no physical load.
        let z = std::array::from_fn(|i| {
            strings.get(i % 4).map_or(1., |s| {
                if i < 4 {
                    s.lateral_impedance()
                } else {
                    2. * s.z
                }
            })
        });
        let shell = ModalJunction::new(modes, z, RATE).map_err(|_| Invalid::Singular)?;
        Ok(Self {
            strings,
            shell,
            pivot: PivotBar::new(support, &assembly.wires)?,
            ribbon: std::array::from_fn(|_| {
                let mut strip = assembly.strip.span();
                // Allocate the contact seats before the real-time callback.
                strip.press_contacts([OPEN; 4]);
                strip
            }),
            rocking: None,
            assembly,
            law: std::sync::Arc::new(Law::prepare(RATE, coating).ok_or(Invalid::Singular)?),
            step: 0,
            failed: false,
        })
    }

    /// Advance one step at a prescribed band position and tangential speed,
    /// under the supplied normal forces. The contact position on each cable
    /// stays fixed. The caller supplies consistent motion and work.
    ///
    /// Invalid controls leave the state unchanged. A refused internal solve
    /// latches the failure, requiring a reset before continuing.
    pub fn advance(
        &mut self,
        position_m: f64,
        speed_m_s: f64,
        normal_n: &[f64],
    ) -> Result<Response, Invalid> {
        if self.failed {
            return Err(Invalid::Singular);
        }
        if normal_n.len() != self.strings.len()
            || !(speed_m_s * RATE).is_finite()
            || normal_n.iter().any(|&x| !x.is_finite() || x < 0.)
            || self.assembly.wires[..normal_n.len()].iter().any(|w| {
                let x = position_m + w.offset;
                !(x > 0. && x < self.assembly.strip.length)
            })
        {
            return Err(Invalid::Drive);
        }
        self.failed = true;
        for (s, &load) in self.strings.iter_mut().zip(normal_n) {
            s.drive(position_m, speed_m_s, load).ok_or(Invalid::Drive)?;
            s.reactions = [0.; 2];
        }
        let (force_n, velocity_m_s) = self
            .solve(Some([1.; 4]), false, None)
            .ok_or(Invalid::Singular)?;
        let mut result = Response {
            force_n,
            velocity_m_s,
            normal_reaction_n: [0.; 4],
            traction_n: [0.; 4],
            temperature_rise_k: [0.; 4],
        };
        for (i, s) in self.strings.iter().enumerate() {
            result.normal_reaction_n[i] = s.reactions.iter().sum();
            result.traction_n[i] = s.traction;
            result.temperature_rise_k[i] = s.rise();
        }
        self.failed = false;
        Ok(result)
    }

    /// Clear mechanical and thermal storage without rebuilding the modal basis.
    pub fn reset(&mut self) -> Result<(), Invalid> {
        self.step = 0;
        self.rocking = None;
        self.shell.clear();
        for strip in &mut self.ribbon {
            strip.clear();
        }
        self.pivot = PivotBar::new(self.assembly.supports, &self.assembly.wires)?;
        for (s, wire) in self.strings.iter_mut().zip(self.assembly.wires) {
            let resolved = s.cycles.is_some();
            *s = StringState::new(
                wire,
                self.assembly.strip,
                self.assembly.supports,
                s.rolling(),
            )?;
            if resolved {
                s.cycles = s.cycle_loss(self.assembly.supports)?;
            }
        }
        self.failed = false;
        Ok(())
    }

    /// Let the contact go further out than the band is drawn, up to
    /// `far_m` from the support. Every cable must still resolve the way
    /// to its nearest stop. At rest only. A refusal changes nothing.
    pub fn extend(&mut self, far_m: f64) -> Result<(), Invalid> {
        if !far_m.is_finite() {
            return Err(Invalid::Drive);
        }
        self.workspace(assembly::Supports {
            far: far_m,
            ..self.assembly.supports
        })
    }

    fn workspace(&mut self, support: assembly::Supports) -> Result<(), Invalid> {
        let old = self.assembly.supports;
        if self.step != 0 || self.failed || old.board == 0. {
            return Err(Invalid::Drive);
        }
        let strip = self.assembly.strip;
        let refused = self.assembly.wires[..support.count]
            .iter()
            .position(|w| !string::resolved(w, strip, support));
        self.assembly.supports = support;
        let done = match refused {
            Some(i) => Err(Invalid::Wire(i)),
            None => self.reset(),
        };
        if done.is_err() {
            self.assembly.supports = old;
            self.reset()?;
        }
        done
    }

    /// Force (N) of a body other than the band on a cable at its contact,
    /// sideways along the band's travel and in the sense of the band's
    /// load. It holds until the next call or a reset.
    pub fn push(&mut self, cable: usize, force_n: [f64; 2]) -> Result<(), Invalid> {
        let s = self.strings.get_mut(cable).ok_or(Invalid::Drive)?;
        if force_n.iter().any(|f| !f.is_finite()) {
            return Err(Invalid::Drive);
        }
        s.outside = force_n;
        Ok(())
    }

    /// Speed (m/s) of a cable at its contact in the last step, in the
    /// directions of `push`.
    pub fn moving(&self, cable: usize) -> Option<[f64; 2]> {
        self.strings.get(cable).map(StringState::moving)
    }
}

impl LiveControl {
    fn new(
        card: &[f64],
        coating: rosin::Layer,
        rolling: Option<[f64; 4]>,
    ) -> Result<Self, Invalid> {
        let (assembly, modes) = Assembly::read(card, true)?;
        Ok(Self {
            player: player::Player::new(&assembly),
            grip: None,
            system: SpanNetwork::prepare(assembly, modes, coating, rolling)?,
            elapsed: 0.,
            rocking: None,
            roll_phase: 0.,
            filter: [[0.; 8]; 16],
            velocity: [0.; 8],
            draw_speed: 0.13 + 0.47 * 0.58,
            vibrato: 0.64,
            pressure: 1.,
            bearing: [1.; 4],
            active: false,
            tail: 0,
            ring_frames: None,
            pending: 0,
            finger: None,
            passes: [const { None }; 4],
        })
    }

    fn sample(&mut self) -> bool {
        let step = self.system.step;
        if step.is_multiple_of(8) {
            let dt = 8. / RATE;
            self.elapsed += dt;
            let wrist = if let Some([amplitude, hz]) = self.rocking {
                self.roll_phase = (self.roll_phase + dt * hz).fract();
                Wrist::rocking(self.roll_phase, amplitude * self.vibrato)
            } else {
                Wrist::at(self.elapsed, self.vibrato)
            };
            // Split the player's kinetic energy between independent draws.
            let count = self.pending.count_ones();
            let mut stroke = self.draw_speed;
            let mut crossing = f64::INFINITY;
            if let Some(hand) = self.grip.as_ref().filter(|_| self.player.enabled) {
                let mut drag = [0.; 4];
                for (i, s) in self.system.strings.iter().enumerate() {
                    let g = self.player.gesture[i];
                    if g.load > 0. {
                        drag[i] = s.z * s.ratio * self.system.assembly.wires[i].propagation[0]
                            / g.station
                            * self.player.planned_bearing(self.pressure * self.bearing[i]);
                    }
                }
                stroke = stroke.min(hand.cruise(self.player.gesture[0].position, drag));
                let ([position, _], _, _) = self.player.contact();
                crossing = hand.crossing_rate(position);
            }
            let draw = stroke / (count.max(1) as f64).sqrt();
            let descending = self
                .grip
                .as_ref()
                .is_some_and(|h| h.launch || h.flight.as_ref().is_some_and(|f| !f.touched));
            if self.player.enabled
                && self
                    .player
                    .step(stroke, self.pressure, crossing, descending)
                    .is_none()
            {
                return false;
            }
            let strike = std::mem::take(&mut self.player.strike);
            if let Some(finger) = self.finger {
                for (i, pass) in self.passes.iter_mut().enumerate() {
                    if strike & (1 << i) != 0 {
                        let effort = self.pressure * self.bearing[i];
                        *pass = Passing::new(finger, player::Player::pluck(stroke, effort));
                        self.system.strings[i].plucked = true;
                    }
                }
            }
            // Independent draws can give the top voice more speed.
            let duet = count == 2 && !self.player.enabled;
            let mut grips = [0.; 4];
            for (i, string) in self.system.strings.iter_mut().enumerate() {
                let balance = if !duet || self.pending & (1 << i) == 0 {
                    0.
                } else if self.pending >> i == 1 {
                    0.24
                } else {
                    -0.16
                };
                let Some(grip) = string.hand(
                    draw,
                    &wrist,
                    self.pressure,
                    dt,
                    balance,
                    self.player.enabled.then_some(self.player.gesture[i]),
                ) else {
                    return false;
                };
                let effort = if self.player.enabled {
                    self.player.grip(i, grip)
                } else {
                    grip
                };
                grips[i] = effort * self.bearing[i];
            }
            // Keep the requested balance as more fingers join a chord.
            let requested = grips.iter().sum::<f64>();
            let effort = (requested / self.system.assembly.supports.load).max(1.);
            if let Some(hand) = self.grip.as_mut().filter(|_| self.player.enabled) {
                let (position, roll, opposite) = self.player.contact();
                if step.is_multiple_of(96) {
                    let preparation = self.player.prepare_grip();
                    if hand
                        .advance(
                            grips.map(|g| g / effort),
                            preparation,
                            position,
                            roll,
                            opposite,
                        )
                        .is_none()
                    {
                        return false;
                    }
                } else {
                    hand.track(position[0]);
                }
                // Retain the player's roll as contacts come and go within
                // a motor frame. A lifted handle never loads a free span.
                for (i, (s, grip)) in self.system.strings.iter_mut().zip(grips).enumerate() {
                    let share = if requested > 0. { grip / requested } else { 0. };
                    if let Some(f) = &hand.flight {
                        // Already averaged over a muscle interval. A
                        // second follower here would smear the lift.
                        s.pressure = if i == f.station && f.touched {
                            hand.load()
                        } else {
                            0.
                        };
                    } else {
                        s.load(hand.load() * share, dt);
                    }
                }
            } else {
                for (s, grip) in self.system.strings.iter_mut().zip(grips) {
                    s.load(grip / effort, dt);
                }
            }
        }
        for (i, (s, pass)) in self
            .system
            .strings
            .iter_mut()
            .zip(&mut self.passes)
            .enumerate()
        {
            s.clearance = None;
            let Some(p) = pass else { continue };
            // The finger pulls toward the handle, against a positive draw,
            // and rises away from the board, against the load.
            let away = s.moving().map(|v| -v);
            s.outside = p.step(1. / RATE, away).map(|f| -f);
            s.clearance = p.clearance();
            if p.released() {
                self.player.plucked |= 1 << i;
            }
            if p.over() {
                *pass = None;
            }
        }
        self.player.passing = self.passes.iter().any(Option::is_some);
        let engagement = self.player.enabled.then(|| self.player.contact_weights());
        let free = self.pending == 0 && self.ring_frames.is_some();
        let mut flight = self.grip.as_mut().and_then(|hand| hand.flight.as_mut());
        let catch = flight.as_ref().is_some_and(|f| !f.returned);
        let Some((loads, velocity)) = self.system.solve(engagement, free, flight.as_deref_mut())
        else {
            return false;
        };
        self.velocity = velocity;
        if catch
            && flight.is_some_and(|f| f.returned)
            && self.grip.as_ref().is_some_and(|h| !h.launch)
        {
            self.player.catch();
        }
        self.filter[step & 15] = loads;
        if self.player.enabled {
            for s in &self.system.strings {
                self.player.react(s.traction);
            }
        }
        true
    }
}

impl SpanNetwork {
    fn solve(
        &mut self,
        engagement: Option<[f64; 4]>,
        free: bool,
        flight: Option<&mut rebound::Throw>,
    ) -> Option<(Ports, Ports)> {
        let head = self.step & (string::HISTORY - 1);
        if !self.pivot.step(&mut self.strings, head) {
            return None;
        }
        let incoming = std::array::from_fn::<_, 8, _>(|i| {
            self.strings
                .get_mut(i % 4)
                .map_or((0., 0.), |s| s.incident(i / 4, head))
        });
        let mut free_ports = incoming.map(|(a, b)| a + b);
        for (s, x) in self.strings.iter_mut().zip(&mut free_ports) {
            *x = s.guide_incident(head, *x);
        }
        let (loads, v) = self.shell.step(free_ports);
        // Close all normal gaps on the common band before advancing
        // tangential tractions. Independent followers use local drives.
        let ports: [_; 4] = std::array::from_fn(|i| {
            self.strings.get_mut(i).map_or([OPEN; 2], |s| {
                s.contact_ports(head, engagement.map_or(0., |e| e[i]), free)
            })
        });
        let rocking = flight.as_ref().map(|f| f.station);
        let reactions: [_; 2] = if self.rocking != rocking {
            // Crossing to a different support or leaving the moving
            // pivot. Release every seat for one step, preserving all
            // free strip motion but no gap from an unrelated crossing.
            self.rocking = rocking;
            [
                self.ribbon[0].try_press([OPEN; 4], None)?,
                self.ribbon[1].try_press([OPEN; 4], None)?,
            ]
        } else if let Some(f) = flight {
            f.step(&mut self.ribbon, ports)?
        } else if engagement.is_some() {
            [
                self.ribbon[0].try_press(ports.map(|p| p[0]), None)?,
                self.ribbon[1].try_press(ports.map(|p| p[1]), None)?,
            ]
        } else {
            let independent: [_; 4] = std::array::from_fn(|i| {
                self.strings
                    .get_mut(i)
                    .map_or([0.; 2], |s| s.press_independent(ports[i]))
            });
            std::array::from_fn(|k| independent.map(|p| p[k]))
        };
        for (i, s) in self.strings.iter_mut().enumerate() {
            let axis = s.axis_velocity(head, v[i], loads[i]);
            if !s.advance(
                head,
                &self.law,
                [axis, v[i + 4]],
                [incoming[i], incoming[i + 4]],
                [reactions[0][i], reactions[1][i]],
            ) {
                return None;
            }
        }
        self.step = self.step.wrapping_add(1);
        Some((loads, v))
    }
}

impl LiveControl {
    // 96 -> 48 kHz Hamming-windowed half-band FIR, common to both hosts.
    fn forces(&self) -> Ports {
        let k = (self.system.step & 15) + 16;
        std::array::from_fn(|j| {
            let x = |back: usize| self.filter[(k - 1 - back) & 15][j];
            0.501872920 * x(7) + 0.304947517 * (x(6) + x(8)) - 0.068411777 * (x(4) + x(10))
                + 0.016179253 * (x(2) + x(12))
                - 0.003651454 * (x(0) + x(14))
        })
    }

    fn render(&mut self, out: &mut [f32], n: usize) -> bool {
        if !self.active {
            out.fill(0.);
            return true;
        }
        // Sleep at the exact release sample even if it splits the host block.
        let frames = if self.pending == 0 {
            n.min(self.tail)
        } else {
            n
        };
        for s in &mut self.system.strings {
            s.reactions = [0.; 2];
        }
        for i in 0..frames {
            if !self.sample() || !self.sample() {
                out.fill(0.);
                self.active = false;
                return false;
            }
            for (j, y) in self.forces().into_iter().enumerate() {
                if !y.is_finite() || y.abs() > 100. {
                    out.fill(0.);
                    self.active = false;
                    return false;
                }
                out[j * CHANNEL + i] = y as f32;
            }
        }
        for i in 0..8 {
            if i % 4 >= self.system.strings.len() {
                out[i * CHANNEL..(i + 1) * CHANNEL].fill(0.);
                continue;
            }
            if frames < n {
                // The rest of this channel, including its end probes, is idle.
                out[i * CHANNEL + frames..(i + 1) * CHANNEL].fill(0.);
                continue;
            }
            if i >= 4 {
                // Two 96 kHz solves per audio frame. Measure contact,
                // including lift-off, independently of the hand command.
                let mean = self.system.strings[i - 4]
                    .reactions
                    .map(|f| (f / (2 * n) as f64) as f32);
                let start = i * CHANNEL + FRAMES;
                out[start..start + 2].copy_from_slice(&mean);
                continue;
            }
            let s = &self.system.strings[i];
            let start = i * CHANNEL + FRAMES;
            let force = out[i * CHANNEL + n - 1];
            out[start..start + PROBES].copy_from_slice(&[
                s.ratio as f32,
                s.speed as f32,
                s.pressure as f32,
                s.position as f32,
                s.contact as f32,
                s.rise() as f32,
                force,
            ]);
        }
        if self.pending == 0 {
            self.tail = self.tail.saturating_sub(n);
            if self.tail == 0 {
                self.active = false;
                self.elapsed = 0.;
                self.roll_phase = 0.;
                self.filter.fill([0.; 8]);
                self.passes = [const { None }; 4];
                // Use the admitted snapshot, never mutable host input.
                if self.system.reset().is_err() {
                    return false;
                }
                let mut fresh = player::Player::new(&self.system.assembly);
                if self.player.recruited {
                    fresh.recruit();
                }
                fresh.enabled = self.player.enabled;
                fresh.pad_twist = self.player.pad_twist;
                fresh.firmness = self.player.firmness;
                fresh.station_m = self.player.station_m;
                fresh.attack = self.player.attack;
                fresh.set_rate(self.player.rate());
                fresh.rest = self.player.rest;
                fresh.release = self.player.release;
                fresh.follow = self.player.follow;
                fresh.trail = self.player.trail;
                fresh.reach = self.player.reach;
                self.player = fresh;
                if let Some(hand) = &mut self.grip {
                    hand.reset();
                    self.player.pickup(hand.from_handle);
                }
            }
        }
        true
    }
}

const OPEN: moving_span::Contact = moving_span::Contact {
    fraction: 0.5,
    drive: 0.,
    free: 0.,
    mobility: 1.,
};

// One worklet owns one Wasm instance. The host copies coefficient rows
// before initialization. The first four rows carry lateral forces and
// probes. The next four carry normal forces with the same channel stride.
thread_local! {
    static POSE:RefCell<[f32;48]>=const {RefCell::new([0.;48])};
    static LIMBS:RefCell<[f32;84]>=const {RefCell::new([0.;84])};
    static PLUCK:RefCell<[f32;24]>=const {RefCell::new([0.;24])};
    static GAUGES:RefCell<[f32;81]>=const {RefCell::new([0.;81])};
    static CARD:RefCell<[f64;CAPACITY]>=const {RefCell::new([0.;CAPACITY])};
    static ENGINE:RefCell<Option<LiveControl>>=const {RefCell::new(None)};
    static BLOCK:RefCell<[f32;CHANNEL*8]>=const {RefCell::new([0.;CHANNEL*8])};
}

#[unsafe(no_mangle)]
pub extern "C" fn bones() -> *const f64 {
    player::BONES.as_ptr().cast()
}

/// Load a grip from the coefficient buffer after initialization. Admission
/// is atomic and only allowed at rest. Geometry is copied into the engine.
#[unsafe(no_mangle)]
pub extern "C" fn grasp(bytes: usize, from_handle: u32) -> bool {
    ENGINE.with_borrow_mut(|engine| {
        let Some(v) = engine.as_mut().filter(|v| !v.active) else {
            return false;
        };
        if bytes != grip::VALUES * 8 || from_handle > 1 || v.grip.is_some() {
            return false;
        }
        let hand = CARD.with_borrow(|c| {
            grip::Grip::read(&c[..grip::VALUES], &v.system.assembly, from_handle == 1)
        });
        let Some(hand) = hand else { return false };
        v.player.pickup(hand.from_handle);
        v.grip = Some(hand);
        true
    })
}

/// Give the drawing hand a finger to pluck with, at a place `reach_m`
/// from the support. The coefficient buffer holds the finger's card and
/// its pose (three joint angles, azimuth, muscle tone, roll) as
/// `fs_biomech::digit` takes them. At rest, with a player. A refusal
/// changes nothing.
#[unsafe(no_mangle)]
pub extern "C" fn pluck_with(bytes: usize, reach_m: f64) -> bool {
    ENGINE.with_borrow_mut(|engine| {
        let Some(v) = engine.as_mut().filter(|v| !v.active && v.player.enabled) else {
            return false;
        };
        if bytes != (digit::DIM + 6) * 8 {
            return false;
        }
        let finger = CARD.with_borrow(|c| {
            let (card, pose) = c[..digit::DIM + 6].split_at(digit::DIM);
            Digit::new(card, pose.try_into().ok()?, false, false)
        });
        if finger.is_none() || v.system.extend(reach_m).is_err() {
            return false;
        }
        v.finger = finger;
        v.player.reach = reach_m;
        true
    })
}

/// 24 floats, six for each string: the middle of the plucking pad from
/// the string at rest, along its way toward the handle and above it, the
/// string's own displacement in the same directions (m), and the force on
/// the string (N). All zero while no finger is near.
#[unsafe(no_mangle)]
pub extern "C" fn pluck() -> *const f32 {
    PLUCK.with_borrow_mut(|out| {
        out.fill(0.);
        ENGINE.with_borrow(|v| {
            let passes = v.iter().flat_map(|v| &v.passes);
            for (row, pass) in out.chunks_exact_mut(6).zip(passes) {
                if let Some(p) = pass {
                    let now = [p.centre(), p.line(), p.force()];
                    for (to, from) in row.iter_mut().zip(now.as_flattened()) {
                        *to = *from as f32;
                    }
                }
            }
        });
        out.as_ptr()
    })
}

/// Slew a free line's contact section to a distance in m from
/// the support. Zero brings it back to the common drawing section.
#[unsafe(no_mangle)]
pub extern "C" fn auxiliary(i: usize, at: f64) -> bool {
    ENGINE.with_borrow_mut(|engine| {
        engine.as_mut().is_some_and(|v| {
            v.passes.get(i).is_some_and(Option::is_none) && v.player.auxiliary(i, at)
        })
    })
}

/// Strike an unoccupied line opposite a rigid guide. Speed (m/s)
/// and reach (m) refer to the unloaded digit. The gap is in m.
#[unsafe(no_mangle)]
pub extern "C" fn strike(i: usize, speed: f64, reach: f64, clearance: f64) -> bool {
    free_digit(i, |digit| {
        Passing::strike(
            digit,
            passing::Blow {
                speed,
                reach,
                clearance,
            },
        )
    })
}

/// Lead a free digit past an unoccupied cable while holding the band
/// on another. The coupled network supplies the opposing velocity. The
/// auxiliary finger acts at the currently resolved contact station.
#[unsafe(no_mangle)]
pub extern "C" fn brush(i: usize, speed: f64, hook: f64) -> bool {
    if !(0.05..=2.).contains(&speed) {
        return false;
    }
    free_digit(i, |digit| {
        Passing::new(
            digit,
            passing::Course {
                hook,
                speed,
                ..player::Player::pluck(0., 1.)
            },
        )
    })
}

fn free_digit(i: usize, pass: impl FnOnce(Digit) -> Option<Passing>) -> bool {
    ENGINE.with_borrow_mut(|engine| {
        let Some(v) = engine.as_mut().filter(|v| v.player.enabled) else {
            return false;
        };
        let Some(finger) = v.finger else { return false };
        if i >= v.system.strings.len() || v.pending & (1 << i) != 0 || v.passes[i].is_some() {
            return false;
        }
        let Some(pass) = pass(finger) else {
            return false;
        };
        v.passes[i] = Some(pass);
        v.system.strings[i].plucked = true;
        v.active = true;
        v.tail = v.ring_frames.unwrap_or(96000);
        true
    })
}

/// Prepare a fresh catch in flight and recruit for the predicted lever
/// arm. Select after mounting the grip and before the first draw.
#[unsafe(no_mangle)]
pub extern "C" fn anticipate_grip() -> bool {
    ENGINE.with_borrow_mut(|engine| {
        let Some(hand) = engine
            .as_mut()
            .filter(|v| !v.active)
            .and_then(|v| v.grip.as_mut())
        else {
            return false;
        };
        hand.anticipate = true;
        true
    })
}

/// Optional wrist speed (m/s) and reach beyond the thumb (m). Configure
/// on a mounted, resting grip. The same limit survives free decay.
#[unsafe(no_mangle)]
pub extern "C" fn crossing_speed(speed: f64, reach: f64) -> bool {
    ENGINE.with_borrow_mut(|engine| {
        engine
            .as_mut()
            .filter(|v| !v.active)
            .and_then(|v| v.grip.as_mut())
            .is_some_and(|hand| hand.limit_crossing(speed, reach))
    })
}

/// Select the four-path drive for the stopping hand before playing.
/// The one-cable drive remains the default for existing hosts.
#[unsafe(no_mangle)]
pub extern "C" fn recruit() -> bool {
    ENGINE.with_borrow_mut(|engine| {
        let Some(v) = engine.as_mut().filter(|v| !v.active) else {
            return false;
        };
        v.player.recruit();
        true
    })
}

/// 84 floats. Lanes and spreads in metres, then (with grasp enabled)
/// six digits (opposed pad, four pressing digits, opposed pad), requested
/// and delivered load in N, then four stopping pad clearances in metres.
/// Each digit has three angles in radians, indentation in m, normal force
/// in N and four tendon tensions in N. The last 16 floats are the stopping
/// fingers' deep, superficial, extensor and intrinsic tensions in N, in
/// index-to-little order. The original 68 floats keep their offsets.
#[unsafe(no_mangle)]
pub extern "C" fn limbs() -> *const f32 {
    LIMBS.with_borrow_mut(|out| {
        out.fill(0.);
        ENGINE.with_borrow(|engine| {
            if let Some(v) = engine.as_ref().filter(|v| v.player.enabled) {
                v.player.lanes(out);
                if let Some(hand) = &v.grip {
                    hand.readout(out.first_chunk_mut().unwrap());
                }
            }
        });
        out.as_ptr()
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn pose() -> *const f32 {
    POSE.with_borrow_mut(|out| {
        ENGINE.with_borrow(|v| {
            if let Some(v) = v {
                v.player.read(out);
                if let Some(hand) = &v.grip {
                    out[6] = hand.contact(out[6] as u8) as f32;
                }
            }
        });
        out.as_ptr()
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn bowed() -> u8 {
    contact_mask(player::Player::sounding)
}
#[unsafe(no_mangle)]
pub extern "C" fn landed() -> u8 {
    contact_mask(player::Player::speaking)
}
/// Fraction of the hand's journey from the band to the passing pad.
/// The distance along the cable can be clipped by a high stop.
#[unsafe(no_mangle)]
pub extern "C" fn transfer_fraction() -> f64 {
    ENGINE.with_borrow(|v| v.as_ref().map_or(0., |v| v.player.transfer_fraction()))
}
fn contact_mask(read: fn(&player::Player) -> u8) -> u8 {
    ENGINE.with_borrow(|v| {
        v.as_ref().map_or(0, |v| {
            let mask = read(&v.player);
            v.grip.as_ref().map_or(mask, |g| g.contact(mask))
        })
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn card() -> *mut f64 {
    CARD.with_borrow_mut(|x| x.as_mut_ptr())
}
#[unsafe(no_mangle)]
pub extern "C" fn buffer() -> *mut f32 {
    BLOCK.with_borrow_mut(|x| x.as_mut_ptr())
}
#[unsafe(no_mangle)]
pub extern "C" fn capacity() -> usize {
    CAPACITY * std::mem::size_of::<f64>()
}
#[unsafe(no_mangle)]
pub extern "C" fn init(bytes: usize) -> bool {
    initialize(bytes, rosin::Layer::reference(), None)
}

/// Use the effective effusivity of the coated stationary substrate
/// (W √s / m² K). The moving strip and film remain the reference pair.
#[unsafe(no_mangle)]
pub extern "C" fn init_coated(bytes: usize, effusivity: f64) -> bool {
    let mut layer = rosin::Layer::reference();
    layer.effusivity[0] = effusivity;
    initialize(bytes, layer, None)
}

/// Let round cables roll without slipping at the support, with the
/// rotation fixed at the far end of the return leg. Supply groove
/// stiffnesses in N/m, in the order of the mechanical card.
#[unsafe(no_mangle)]
pub extern "C" fn init_rolling(
    bytes: usize,
    effusivity: f64,
    k0: f64,
    k1: f64,
    k2: f64,
    k3: f64,
) -> bool {
    let mut layer = rosin::Layer::reference();
    layer.effusivity[0] = effusivity;
    initialize(bytes, layer, Some([k0, k1, k2, k3]))
}

fn initialize(bytes: usize, layer: rosin::Layer, rolling: Option<[f64; 4]>) -> bool {
    ENGINE.with_borrow_mut(|v| {
        // Free the old bank before packing the next one. Memory growth
        // would detach a host's already-mapped audio and pose buffers.
        *v = None;
        BLOCK.with_borrow_mut(|block| block.fill(0.));
        POSE.with_borrow_mut(|pose| pose.fill(0.));
        if bytes > capacity() || !bytes.is_multiple_of(8) {
            return false;
        }
        *v = CARD.with_borrow(|card| LiveControl::new(&card[..bytes / 8], layer, rolling).ok());
        v.is_some()
    })
}
// Legacy standalone hosts use independent bows until they opt in.
#[unsafe(no_mangle)]
pub extern "C" fn musician(firmness: f64) {
    ENGINE.with_borrow_mut(|v| {
        if let Some(v) = v
            && firmness.is_finite()
        {
            if v.pending == 0 {
                if firmness <= 0. && v.system.assembly.supports.travel.is_some() {
                    return;
                }
                if v.player.enabled != (firmness > 0.) {
                    for strip in &mut v.system.ribbon {
                        strip.clear();
                    }
                }
                v.player.enabled = firmness > 0.;
                if !v.player.enabled
                    && let Some(hand) = &mut v.grip
                {
                    hand.flight = None;
                    hand.launch = false;
                }
            }
            if firmness > 0. {
                v.player.firmness = firmness.clamp(0.1, 2.);
            }
        }
    });
}
/// Mount a handle with rotational inertia about the opposing thumb
/// (kg m²), lift in m, return time in s, mass in kg, supported
/// midpoint stiffness in N/m and dimensionless modal Q. At rest only.
#[unsafe(no_mangle)]
pub extern "C" fn suspension(
    inertia: f64,
    lift: f64,
    response: f64,
    mass: f64,
    midspan_n_m: f64,
    quality: f64,
) -> bool {
    ENGINE.with_borrow_mut(|engine| {
        let Some(v) = engine.as_mut().filter(|v| !v.active) else {
            return false;
        };
        let Some(hand) = v.grip.as_mut() else {
            return false;
        };
        if !(0.001..=0.05).contains(&inertia)
            || !(0.0001..=0.006).contains(&lift)
            || !(0.018..=0.1).contains(&response)
            || !(0.005..=0.5).contains(&mass)
        {
            return false;
        }
        let strip = v.system.assembly.strip;
        let carrier = rebound::Carrier {
            mass,
            balance_arm: hand.balance,
            web_mass: 2. * strip.mass,
            length: strip.length,
            overhang: hand.thumb,
            midspan_n_m,
            quality,
        };
        let Some(mut guide) =
            rebound::RockingGuide::new(inertia, 0., 0.).and_then(|g| g.flexible(carrier))
        else {
            return false;
        };
        if !hand.from_handle {
            guide = guide.held_at_far_end();
        }
        hand.suspension = Some(rebound::Suspension {
            guide,
            lift,
            response,
            mass,
            thumb: hand.thumb,
            length: strip.length,
        });
        true
    })
}
fn read_flight(rest: f64, read: fn(&rebound::Throw, &rebound::Suspension) -> f64) -> f64 {
    ENGINE.with_borrow(|v| {
        v.as_ref()
            .and_then(|v| v.grip.as_ref())
            .and_then(|h| h.flight.as_ref().zip(h.suspension.as_ref()))
            .map_or(rest, |(f, c)| read(f, c))
    })
}

/// Normal clearance at the moving bearing in metres. A negative value
/// selects the ordinary supported draw and its prescribed resting gap.
#[unsafe(no_mangle)]
pub extern "C" fn clearance() -> f64 {
    read_flight(-1., rebound::Throw::lift)
}
/// Signed inclination of the handle above the contact plane, radians.
#[unsafe(no_mangle)]
pub extern "C" fn inclination() -> f64 {
    read_flight(0., |f, _| f.angle())
}
/// Elastic tip motion from the balanced posture, in m.
#[unsafe(no_mangle)]
pub extern "C" fn tip_flex() -> f64 {
    read_flight(0., |f, _| f.deflection())
}
/// Distance along the strip from the handle to the moving support, in m.
#[unsafe(no_mangle)]
pub extern "C" fn crossing_m() -> f64 {
    read_flight(0., |f, c| f.arm + c.thumb)
}
/// Select the next draw. Slurs carry the current plan unless explicitly
/// returning to ordinary motion from a short or alternating stroke.
/// Returns extra preparation in 48 kHz output frames or -1 on error.
#[unsafe(no_mangle)]
pub extern "C" fn articulation(kind: u32) -> i32 {
    ENGINE.with_borrow_mut(|engine| {
        let Some(v) = engine else { return -1 };
        v.player.attack = match kind {
            0 => Attack::Ordinary,
            1 => Attack::Detache,
            2 => Attack::Martele,
            3 => Attack::Staccato,
            4 => Attack::Portato,
            5 => Attack::Tremolo,
            6 if v.grip.as_ref().is_some_and(|h| h.suspension.is_some()) => Attack::Spiccato,
            7 if v.finger.is_some() => Attack::Pizzicato,
            _ => return -1,
        };
        v.player.attack.preparation()
    })
}
/// Single strokes per second, not round trips. Keeps the active phase.
#[unsafe(no_mangle)]
pub extern "C" fn tremolo_rate(strokes_per_s: f64) -> bool {
    ENGINE.with_borrow_mut(|engine| {
        let Some(v) = engine else { return false };
        if !(5.0..=13.0).contains(&strokes_per_s) {
            return false;
        }
        v.player.set_rate(strokes_per_s);
        true
    })
}
/// Upgrade twist loss before taking the first sample.
#[unsafe(no_mangle)]
pub extern "C" fn twist_cycles() -> bool {
    ENGINE.with_borrow_mut(|engine| {
        let Some(v) = engine else { return false };
        v.system.resolve_twist().is_ok()
    })
}
/// Apply the pad's tangential impedance also to torsional surface motion.
#[unsafe(no_mangle)]
pub extern "C" fn pad_twist(enabled: bool) {
    ENGINE.with_borrow_mut(|v| {
        if let Some(v) = v {
            v.player.pad_twist = enabled;
        }
    });
}
/// Opt into longer shifts while the mounted hand is at rest. Reserve a
/// clear length (m) from band centre to stop at every position. Both
/// flights must still be causal, including flexure and material losses.
#[unsafe(no_mangle)]
pub extern "C" fn travel(limit: f64, near_m: f64, clearance_m: f64) -> bool {
    ENGINE.with_borrow_mut(|v| {
        let Some(v) = v.as_mut().filter(|v| !v.active && v.player.enabled) else {
            return false;
        };
        let mut support = v.system.assembly.supports;
        if !(12. ..=48.).contains(&limit)
            || !(0. ..=0.018 * support.station_scale()).contains(&near_m)
            || !(clearance_m > 0. && clearance_m.is_finite())
            || v.player.station_m.is_some_and(|x| x < near_m)
        {
            return false;
        }
        support.travel = Some(assembly::Travel {
            limit,
            near_m,
            clearance_m,
        });
        if v.system.workspace(support).is_err() {
            return false;
        }
        v.player.supports = support;
        true
    })
}

/// Aim the unloaded stopping hand at this offset from the nut in metres.
/// The next step advances the arm at its usual reach-limited speed.
#[unsafe(no_mangle)]
pub extern "C" fn approach(origin_m: f64) -> bool {
    ENGINE.with_borrow_mut(|v| v.as_mut().is_some_and(|v| v.player.approach(origin_m)))
}

/// Return the lifted band. Distance (m) from its held end at the
/// centreline, and zero-based lane or fractional plane for a pair.
#[unsafe(no_mangle)]
pub extern "C" fn retake(distance_m: f64, lane: f64) -> bool {
    ENGINE.with_borrow_mut(|v| {
        v.as_mut()
            .is_some_and(|v| v.player.retake(distance_m, lane))
    })
}

/// Request travel (m) on separate draws. The arm chooses the longer
/// direction when the next turn would run out of room. A value of -1
/// restores the usual alternating strokes and unit bearing estimate.
#[unsafe(no_mangle)]
pub extern "C" fn reserve(distance_m: f64) -> bool {
    ENGINE.with_borrow_mut(|v| v.as_mut().is_some_and(|v| v.player.reserve(distance_m)))
}

/// Carry motion through a slur. Keep a receding contact available to
/// the coupled normal solve while the arm rolls off its plane.
#[unsafe(no_mangle)]
pub extern "C" fn follow() -> bool {
    ENGINE.with_borrow_mut(|engine| {
        let Some(v) = engine.as_mut().filter(|v| !v.active && v.player.enabled) else {
            return false;
        };
        v.player.follow = true;
        true
    })
}

/// Preferred palm position for subsequent stops, in m from the nut.
/// A value of -1 restores the nearest-position rule.
#[unsafe(no_mangle)]
pub extern "C" fn aim(origin_m: f64) -> bool {
    ENGINE.with_borrow_mut(|v| v.as_mut().is_some_and(|v| v.player.aim(origin_m)))
}

/// Command a wrist excursion on an extended board. Keep the phase through
/// speed changes. 1.19 times the maximum reach fits the 6 mm travel reserve.
/// A zero cycle rate restores the standard player.
#[unsafe(no_mangle)]
pub extern "C" fn rock(reach_m: f64, hz: f64) -> bool {
    ENGINE.with_borrow_mut(|v| {
        let Some(v) = v.as_mut() else { return false };
        if !v.player.enabled
            || v.player.supports.travel.is_none()
            || !(0. ..=0.005).contains(&reach_m)
            || !(0. ..=9.).contains(&hz)
        {
            return false;
        }
        v.rocking = (hz > 0.).then_some([reach_m, hz]);
        true
    })
}

#[unsafe(no_mangle)]
/// Command the common contact distance from the support in metres.
/// Zero restores the automatic pressure-dependent hand path.
pub extern "C" fn station(distance_m: f64) -> bool {
    ENGINE.with_borrow_mut(|v| {
        let Some(v) = v else { return false };
        let support = v.system.assembly.supports;
        let scale = support.station_scale();
        let low = support.travel.map_or(0.020 * scale, |r| r.near_m);
        if !v.player.enabled || (distance_m != 0. && !(low..=0.042 * scale).contains(&distance_m)) {
            return false;
        }
        v.player.station_m = (distance_m != 0.).then_some(distance_m);
        true
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn controls(dynamic: f64, vibrato: f64, pressure: f64) {
    if dynamic.is_finite() {
        draw(0.13 + 0.47 * dynamic.clamp(0., 1.), vibrato, pressure);
    }
}
/// Nominal speed in m/s before the arm accelerates or reverses.
/// At zero the player can hold the ribbon still under load.
#[unsafe(no_mangle)]
pub extern "C" fn draw(speed: f64, vibrato: f64, pressure: f64) -> bool {
    ENGINE.with_borrow_mut(|v| {
        if let Some(v) = v
            && (0.0..=0.6).contains(&speed)
            && vibrato.is_finite()
            && pressure.is_finite()
        {
            v.draw_speed = speed;
            v.vibrato = vibrato.clamp(0., 1.);
            v.pressure = pressure.clamp(0.5, 1.5);
            return true;
        }
        false
    })
}
#[unsafe(no_mangle)]
/// Relative hand effort on one cable. In a double stop the two
/// requests still share the same arm, ribbon and normal force limit.
pub extern "C" fn bearing(i: usize, effort: f64) -> bool {
    ENGINE.with_borrow_mut(|v| {
        let Some(v) = v else { return false };
        if i >= v.system.strings.len() || !(0.5..=1.5).contains(&effort) {
            return false;
        }
        v.bearing[i] = effort;
        true
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn note(i: usize, stop: f64, weight: f64, slide: bool) {
    change(i, stop, weight, slide, Stroke::Standard);
}
// A slur keeps the draw. An explicit slide also favours the same finger.
#[unsafe(no_mangle)]
pub extern "C" fn melody(i: usize, stop: f64, slide: bool, join: bool) {
    let stroke = if join { Stroke::Slur } else { Stroke::Separate };
    change(i, stop, 1., slide, stroke);
}
fn change(i: usize, stop: f64, weight: f64, slide: bool, stroke: Stroke) {
    if i >= 4 || !stop.is_finite() || !weight.is_finite() {
        return;
    }
    ENGINE.with_borrow_mut(|v| {
        if let Some(v) = v {
            if i >= v.system.strings.len() {
                return;
            }
            let w = weight.clamp(0., 1.);
            let stop = stop.clamp(0., v.player.stop_limit());
            if v.player.enabled {
                if !v.active && w > 0. {
                    match v.player.attack {
                        Attack::Spiccato => v.player.lift_at_middle(),
                        Attack::Pizzicato => v.player.wait_to_pluck(),
                        _ => {}
                    }
                }
                v.player.request(i, stop, w > 0., slide, stroke);
                if let Some(hand) = &mut v.grip
                    && w > 0.
                {
                    if !v.player.bouncing() {
                        hand.launch = false;
                        hand.flight = None;
                    } else if stroke != Stroke::Slur && !slide {
                        hand.launch = true;
                    }
                }
            }
            let joined = stroke == Stroke::Slur && v.player.enabled;
            v.system.strings[i].stop(stop, w, slide || joined);
            if w > 0. {
                v.active = true;
                v.pending |= 1 << i;
            } else {
                v.pending &= !(1 << i);
            }
            v.tail = v.ring_frames.unwrap_or(96000);
        }
    });
}
/// Resolve free vibration in both planes after the player lifts. Supply
/// the release budget in 48 kHz frames while idle. Zero restores the
/// original two-second, rigid-normal termination for reference replays.
#[unsafe(no_mangle)]
pub extern "C" fn ring_down(frames: usize) -> bool {
    if frames != 0 && !(96000..=12 * 48000).contains(&frames) {
        return false;
    }
    ENGINE.with_borrow_mut(|v| {
        let Some(v) = v.as_mut().filter(|v| !v.active) else {
            return false;
        };
        v.ring_frames = (frames > 0).then_some(frames);
        v.player.rest = None;
        v.player.release = None;
        true
    })
}
/// While idle, ask the player to touch each span lightly after a pause
/// in 48 kHz frames. Set the release budget first. Zero load cancels.
#[unsafe(no_mangle)]
pub extern "C" fn rest_after(frames: usize, load_n: f64) -> bool {
    ENGINE.with_borrow_mut(|v| {
        let Some(v) = v.as_mut().filter(|v| !v.active) else {
            return false;
        };
        if !(0.0..=1.0).contains(&load_n)
            || frames >= v.ring_frames.unwrap_or(0)
            || !v.player.can_rest()
        {
            return false;
        }
        v.player.rest = (load_n > 0.).then_some((frames.div_ceil(4), load_n));
        v.player.release = None;
        true
    })
}
/// After rest_after, keep the last stop as the moving band lifts, then
/// ease the flexor load to zero. Both durations are in 48 kHz frames.
#[unsafe(no_mangle)]
pub extern "C" fn let_go(hold: u32, unload: u32) -> bool {
    ENGINE.with_borrow_mut(|v| {
        let Some(v) = v.as_mut().filter(|v| !v.active) else {
            return false;
        };
        let Some((delay, _)) = v.player.rest else {
            return false;
        };
        let (a, b) = (hold.div_ceil(4) as usize, unload.div_ceil(4) as usize);
        if b == 0 || a + b > delay {
            return false;
        }
        v.player.release = Some((a, b));
        true
    })
}
/// Let the pad of a finished stop stay on its span with this share of its
/// last load while the hand goes on to another one, for this many 48 kHz
/// frames. It rides with the hand and leaves at once if the next stop
/// needs the same finger. Zero frames switch this off, which is the start.
#[unsafe(no_mangle)]
pub extern "C" fn trail(share: f64, frames: u32) -> bool {
    ENGINE.with_borrow_mut(|v| {
        let Some(v) = v.as_mut().filter(|v| !v.active) else {
            return false;
        };
        if !(share > 0. && share <= 1.) || frames > 48000 {
            return false;
        }
        v.player.trail = (frames > 0).then_some((share, frames.div_ceil(4) as usize));
        true
    })
}
/// Start the interactive release clock before the first load. Useful
/// for moving an arm or accelerating an unloaded drive during a lead-in.
/// A second call during the same run cannot postpone the release horizon.
#[unsafe(no_mangle)]
pub extern "C" fn pre_roll() -> bool {
    ENGINE.with_borrow_mut(|engine| {
        let Some(v) = engine.as_mut().filter(|v| !v.active) else {
            return false;
        };
        v.tail = v.ring_frames.unwrap_or(96000);
        v.active = true;
        true
    })
}

/// 80 instantaneous probes in the order of `Sample::meters`, followed
/// by the two-bit states, all from the final 96 kHz step. No stepping.
#[unsafe(no_mangle)]
pub extern "C" fn gauges() -> *const f32 {
    GAUGES.with_borrow_mut(|dst| {
        ENGINE.with_borrow(|v| {
            if let Some(v) = v.as_ref().filter(|v| v.active && v.system.step > 0) {
                let s = record::read(v);
                dst[..80].copy_from_slice(&s.meters());
                dst[80] = record::states(&s.contact).into();
            } else {
                dst.fill(0.);
            }
        });
        dst.as_ptr()
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn render(n: usize) -> bool {
    if n == 0 || n > FRAMES {
        return false;
    }
    ENGINE.with_borrow_mut(|v| {
        v.as_mut()
            .is_some_and(|v| BLOCK.with_borrow_mut(|b| v.render(b, n)))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g3_long_span_visits_a_high_stop_and_returns_to_rest() {
        let mut card = [
            1., 0.69, 0.0073, 0.014, 0.22, 6.93e-5, 1210., 6., 0.61, 0.013, 0.0031, 1100., 35.,
            145., 9e9, 1.146e6, 20., 64., // moving band and pivot
            0.69, 131.58, 0.01614, 0.00062, 0., 0., 0.059, 0., 0., 0., 0., 0.116, 0., 0., 0.999,
            0.999, 0.995, 0.13, // heavy cable without a twist channel
            800., 4., 0.4, 0., 0., 0., 0.5, 0., 0., 0.,
        ];
        let bytes = std::mem::size_of_val(&card);
        CARD.with_borrow_mut(|s| s[..card.len()].copy_from_slice(&card));
        assert!(!init_coated(bytes, f64::NAN));
        assert!(!init_coated(bytes, -1.));
        assert!(init_coated(bytes, 1700.));
        #[cfg(not(target_arch = "wasm32"))]
        {
            // G3/G5. Refuse a non-causal high stop, accept a shorter
            // shift. A native trial on the ringing line must neither
            // change nor approximate the next live block.
            musician(1.);
            assert!(!travel(44., 0.021, 0.070));
            assert!(travel(28., 0.021, 0.070));
            assert!(!station(0.019) && station(0.023));
            assert!(!rock(0.0051, 4.) && !rock(0.003, f64::NAN));
            assert!(rock(0.005, 5.) && rock(0., 0.));
            assert!(!aim(0.8) && !aim(-0.5) && aim(0.4) && aim(-1.));
            assert!(!approach(0.8) && approach(0.4) && aim(0.4));
            assert!(draw(0.31, 0., 1.));
            assert!(pre_roll() && !pre_roll() && render(83));
            gauges();
            GAUGES.with_borrow(|x| assert_eq!(x[80], 0.));
            melody(0, 27., false, false);
            assert!(!approach(0.) && !travel(26., 0.018, 0.08));
            for _ in 0..192 {
                assert!(render(128));
            }
            assert_eq!(landed(), 1);
            let saved = record::checkpoint().unwrap();
            assert_eq!(saved.line(0).unwrap()[0], 0.69);
            assert!(saved.line(1).is_none());
            assert!(render(128));
            let baseline = std::array::from_fn::<_, 8, _>(|i| record::channel(i).unwrap());
            assert!(baseline[0].iter().any(|v| v.abs() > 1e-6));
            let posture = record::posture();
            gauges();
            let snapshot = GAUGES.with_borrow(|x| *x);
            saved.restore();
            for k in 0..128 {
                let (pair, forces) = record::frame().unwrap();
                if k == 127 {
                    assert_eq!(snapshot[..80], pair[1].meters());
                    assert_eq!(snapshot[80], f32::from(record::states(&pair[1].contact)));
                }
                for s in pair {
                    assert!((s.contact[0].length_fraction - (-27_f64 / 12.).exp2()).abs() < 1e-4);
                    assert_eq!(record::states(&s.contact) >> 4, 0);
                }
                for (row, x) in baseline.iter().zip(forces) {
                    assert_eq!(row[k].to_bits(), x.to_bits());
                }
            }
            assert_eq!(record::posture(), posture);
            // One full cycle at a stationary, seated stop. A 4 mm
            // excursion either side of centre sweeps 8 mm of cable.
            assert!(rock(0.004, 5.) && draw(0.31, 1., 1.));
            let (mut lo, mut hi) = (1.0_f64, 0.0_f64);
            for _ in 0..9600 {
                let (pair, _) = record::frame().unwrap();
                let length = pair[0].contact[0].length_fraction * 0.69;
                lo = lo.min(length);
                hi = hi.max(length);
            }
            assert!((hi - lo - 0.008).abs() < 0.0001, "{lo}..{hi}");
            assert!(init_coated(bytes, 1700.));
        }
        assert!(!ring_down(1) && !ring_down(12 * 48000 + 1));
        assert!(ring_down(12 * 48000) && ring_down(0));
        assert!(!station(0.059));
        musician(1.);
        assert_eq!(articulation(2), 1152);
        assert_eq!(articulation(3), 432);
        assert_eq!(articulation(6), -1);
        ENGINE.with_borrow(|slot| {
            assert!(slot.as_ref().unwrap().player.attack == Attack::Staccato);
        });
        assert_eq!(articulation(4), 864);
        assert_eq!(articulation(5), 0);
        assert!(tremolo_rate(5.) && tremolo_rate(13.));
        assert!(!tremolo_rate(4.99) && !tremolo_rate(13.01) && !tremolo_rate(f64::NAN));
        ENGINE.with_borrow(|slot| assert_eq!(slot.as_ref().unwrap().player.rate(), 13.));
        assert_eq!(articulation(1), 0);
        assert_eq!(articulation(0), 0);
        assert!(station(0.043) && !station(0.042));
        assert!(bearing(0, 1.25) && !bearing(1, 1.) && !bearing(0, f64::NAN));
        assert!(draw(0., 0., 1.));
        assert!(!draw(0.61, 0., 1.));
        melody(0, 13., false, false);
        assert!(!ring_down(96000), "cannot change decay during a draw");
        for _ in 0..120 {
            assert!(render(128));
        }
        assert_eq!(landed(), 1);
        BLOCK.with_borrow(|out| {
            // Normal engagement still excites the ribbon, whose
            // reaction can move the compliant arm at zero command.
            assert!(out[FRAMES + 1].abs() < 1e-6);
            assert!(out[FRAMES + 2] > 0.);
        });
        controls(0.55, 0., 1.);
        for _ in 0..180 {
            assert!(render(128));
        }
        assert_eq!(landed(), 1);
        BLOCK.with_borrow(|out| {
            assert!((out[FRAMES] - (-13_f32 / 12.).exp2()).abs() < 1e-4);
            assert!((out[FRAMES + 4] - 0.043).abs() < 1e-5);
            assert!(out[..FRAMES].iter().any(|x| x.abs() > 1e-4));
        });
        note(0, 0., 0., false);
        for _ in 0..750 {
            assert!(render(128));
        }
        assert_eq!(landed(), 0);
        assert!(render(83));
        BLOCK.with_borrow(|out| assert!(out.iter().all(|x| *x == 0.)));
        ENGINE.with_borrow(|slot| assert_eq!(slot.as_ref().unwrap().player.station_m, Some(0.043)));
        // G0. A free release runs to the admitted frame, including when
        // its last frame is in the middle of the host's next request.
        assert!(!rest_after(0, 0.25));
        assert!(ring_down(96001));
        assert!(!rest_after(96001, 0.25) && !rest_after(0, f64::NAN));
        assert!(rest_after(4800, 0.25));
        melody(0, 0., false, false);
        assert!(!rest_after(0, 0.));
        for _ in 0..120 {
            assert!(render(128));
        }
        note(0, 0., 0., false);
        for block in 0..750 {
            assert!(render(128));
            if block == 35 || block == 110 {
                ENGINE.with_borrow(|slot| {
                    let g = &slot.as_ref().unwrap().player.gesture[0];
                    assert_eq!(g.load, 0.);
                    if block == 35 {
                        assert_eq!(g.pad_force, 0.);
                    } else {
                        assert!(g.pad_force > 0. && g.seating > 0. && g.seating < 1.);
                    }
                });
            }
        }
        assert!(!ring_down(0));
        assert!(render(83));
        BLOCK.with_borrow(|out| {
            assert!(
                out.chunks_exact(CHANNEL)
                    .all(|p| p[1..].iter().all(|x| *x == 0.))
            );
        });
        assert!(ring_down(0));
        // G3. A stopped stroke releases the hair at the end of a
        // measured draw. Reducing speed prolongs contact. The finger
        // remains down until the separate release command.
        let short = |speed| {
            assert!(init_coated(bytes, 1700.));
            musician(1.);
            assert_eq!(articulation(3), 432);
            assert!(draw(speed, 0., 1.));
            melody(0, 3., false, false);
            let mut contact = false;
            for ms in 1..=1000 {
                assert!(render(48));
                if landed() == 1 {
                    contact = true;
                } else if contact && bowed() == 0 {
                    let pose = ENGINE.with_borrow(|slot| {
                        let mut pose = [0.; 48];
                        slot.as_ref().unwrap().player.read(&mut pose);
                        pose
                    });
                    assert_eq!(pose[7], 1.);
                    assert!((0..4).any(|i| pose[8 + 10 * i + 6] > 0.));
                    return ms;
                }
            }
            panic!("a short stroke must speak and lift")
        };
        assert!(short(0.20) > short(0.40) + 90);
        // Start a connected group explicitly after the spent stroke.
        assert_eq!(articulation(0), 0);
        melody(0, 4., false, true);
        for _ in 0..220 {
            assert!(render(48));
        }
        assert_eq!(landed(), 1);
        card[25] = 758.;
        let admit = |row: &[f64]| LiveControl::new(row, rosin::Layer::reference(), None);
        assert!(matches!(admit(&card), Err(Invalid::Wire(0))));
        card[25] = 0.;
        card[20] = 0.04;
        assert!(admit(&card).is_ok(), "a 2310-step return now fits");
        card[20] = 0.14;
        assert!(matches!(admit(&card), Err(Invalid::Wire(0))));
    }

    #[test]
    fn g3_passing_finger_sounds_a_stopped_span_without_the_band() {
        let card = [
            1., 0.69, 0.0073, 0.014, 0.22, 6.93e-5, 1210., 6., 0.61, 0.013, 0.0031, 1100., 35.,
            145., 9e9, 1.146e6, 20., 64., // moving band and pivot
            0.69, 131.58, 0.01614, 0.00062, 0., 0., 0.059, 0., 0., 0., 0., 0.116, 0., 0., 0.999,
            0.998, 0.995, 0.13, // heavy cable without a twist channel
            800., 4., 0.4, 0., 0., 0., 0.5, 0., 0., 0.,
        ];
        let finger = [
            0.045, 0.025, 0.020, 0.01927, 0.00603, 0.00613, 0.0154, 0.0107, 0.0076, 0.0167, 0.009,
            0., 0.0074, 0.00111, 0.0046, 0.00052, 3e9, 0.0042, 0.00063, 0.00024,
            0.69, // digit
            -0.35, -0.95, -1.3, -0.606, 1.2, 0., // pose, pulling back
        ];
        let hand = |reach| {
            CARD.with_borrow_mut(|s| s[..finger.len()].copy_from_slice(&finger));
            pluck_with(size_of_val(&finger), reach)
        };
        let start = || {
            CARD.with_borrow_mut(|s| s[..card.len()].copy_from_slice(&card));
            assert!(init_coated(size_of_val(&card), 1700.));
        };
        start();
        assert!(!hand(0.15), "nobody plays yet");
        musician(1.);
        assert_eq!(articulation(7), -1);
        // At .40 m the nearest stop would lie behind the finger.
        assert!(!hand(0.4) && !hand(f64::NAN) && !pluck_with(8, 0.15));
        assert_eq!(articulation(7), -1);
        assert!(hand(0.15) && ring_down(96000) && draw(0.4, 0., 1.));
        assert_eq!(articulation(7), 0);
        let near = || {
            pluck();
            PLUCK.with_borrow(|p| *p)
        };
        // Milliseconds until the note speaks, never under the band.
        let speak = |limit: usize| {
            let mut pull = 0_f32;
            for ms in 1..limit {
                assert!(render(48));
                assert_eq!(bowed(), 0);
                BLOCK.with_borrow(|out| {
                    let normal = 4 * CHANNEL + FRAMES;
                    assert_eq!(out[normal..normal + 2], [0.; 2]);
                });
                pull = pull.max(near()[2]);
                if landed() == 1 {
                    assert!(pull > 1e-3 && pull < 6e-3, "pulled {pull} m");
                    return ms;
                }
            }
            panic!("the finger must let go of the string")
        };
        melody(0, 5., false, false);
        let pull = speak(400);
        assert!((20..200).contains(&pull));
        BLOCK.with_borrow(|out| assert!((out[FRAMES + 4] - 0.15).abs() < 5e-4));
        // The stopped length sets the pitch of the ring.
        for _ in 0..50 {
            assert!(render(48));
        }
        assert_eq!(near(), [0.; 24]);
        // Asked twice more at once, one finger goes past, returns as fast
        // as it came and goes past again.
        melody(0, 5., false, false);
        let mut runs = vec![0; 1];
        let mut asked = false;
        for _ in 0..400 {
            assert!(render(48));
            let under_way = near() != [0.; 24];
            if under_way && !asked {
                asked = true;
                melody(0, 5., false, false);
            }
            if under_way == (runs.len() % 2 == 1) {
                runs.push(0);
            }
            *runs.last_mut().unwrap() += 1;
        }
        assert_eq!(runs.len(), 5, "two passes: {runs:?}");
        assert!(runs[2] + 2 >= runs[1], "the way back: {runs:?}");
        let mut ring = Vec::new();
        for _ in 0..200 {
            assert!(render(120));
            BLOCK.with_borrow(|out| ring.extend(out[..120].iter().map(|x| f64::from(*x))));
        }
        let level = |hz: f64| {
            let (mut re, mut im) = (0., 0.);
            for (i, f) in ring.iter().enumerate() {
                let t = i as f64 / ring.len() as f64;
                let (s, c) = (std::f64::consts::TAU * hz * i as f64 / 48000.).sin_cos();
                let window = (std::f64::consts::PI * t).sin().powi(2);
                re += window * f * c;
                im += window * f * s;
            }
            re.hypot(im)
        };
        // Second partial, a semitone away on either side for contrast.
        let hz = (131.58_f64 / 0.01614).sqrt() / 0.69 * (5_f64 / 12.).exp2();
        let semitone = (1_f64 / 12.).exp2();
        assert!(level(hz) > 5. * level(hz * semitone).max(level(hz / semitone)));
        // The band comes back to its own path before it bears again.
        assert_eq!(articulation(0), 0);
        melody(0, 5., false, false);
        let mut moving = transfer_fraction();
        assert_eq!(moving, 1.);
        let mut away = 0;
        while bowed() == 0 {
            assert!(render(48));
            assert!((0.0..=moving).contains(&transfer_fraction()));
            moving = transfer_fraction();
            away += 1;
            assert!(away < 400, "the band must return");
        }
        assert_eq!(moving, 0.);
        assert!(away > 80);
        BLOCK.with_borrow(|out| assert!(out[FRAMES + 4] < 0.0785));
        for _ in 0..200 {
            assert!(render(48));
        }
        // And out again to the finger's place, with the string still
        // sounding under it. The hand holds the band's end: its way there
        // is along the cable and along the band drawn so far.
        assert_eq!(articulation(7), 0);
        melody(0, 7., false, false);
        let way = BLOCK.with_borrow(|out| (0.15 - out[FRAMES + 4]).hypot(out[FRAMES + 3]));
        let there = (1000. * way / 0.9) as usize;
        let spoke = speak(900);
        assert!(
            (there..there + pull + 40).contains(&spoke),
            "{way} m away, spoke after {spoke} ms"
        );
        note(0, 0., 0., false);
        // The release budget ends with block 750. The next one is silent.
        for _ in 0..751 {
            assert!(render(128));
        }
        BLOCK.with_borrow(|out| assert!(out[..FRAMES].iter().all(|x| *x == 0.)));
        assert_eq!(articulation(7), 0, "the finger stays after a rest");
    }

    #[test]
    fn g3_pad_left_behind_quiets_the_span_it_played() {
        // Two guide cables on one support. A draw on the first, stopped
        // under a pad, is followed by one on the second. The first is
        // no longer driven. Compare its force on the support with the
        // hand leaving at once and with the pad riding along.
        let cable = |tension: f64, offset: f64| {
            [
                0.69, tension, 0.01614, 0.00062, 0., 0., 0.059, 0., 0., 0., offset, 0.116, 0., 0.,
                0.999, 0.999, 0.995, 0.13,
            ]
        };
        let mut card = vec![
            2., 0.69, 0.0073, 0.014, 0.22, 6.93e-5, 1210., 6., 0.61, 0.013, 0.0031, 1100., 35.,
            145., 9e9, 1.146e6, 20., 64.,
        ];
        card.extend(cable(131.58, 0.));
        card.extend(cable(295., 0.016));
        card.extend([800., 4., 0.4, 0., 0., 0., 0.5, 0., 0., 0.]);
        CARD.with_borrow_mut(|s| s[..card.len()].copy_from_slice(&card));
        let after = |stop: f64, trailing: bool| {
            assert!(init_coated(size_of_val(&card[..]), 1700.));
            musician(1.);
            assert!(ring_down(12 * 48000) && rest_after(28800, 0.25) && let_go(7920, 9120));
            assert!(!trail(0., 4080) && !trail(f64::NAN, 4080) && !trail(0.42, 48001));
            assert!(trail(0.42, if trailing { 4080 } else { 0 }));
            assert!(draw(0.2, 0., 1.));
            let force = |blocks: usize| {
                let mut sum = 0.;
                for _ in 0..blocks {
                    assert!(render(128));
                    sum += BLOCK.with_borrow(|out| {
                        out[..FRAMES]
                            .iter()
                            .map(|x| f64::from(*x).powi(2))
                            .sum::<f64>()
                    });
                }
                sum
            };
            melody(0, 3., false, false);
            force(150);
            let bowed_level = force(75);
            assert!(!trail(0.42, 4080), "cannot change during a draw");
            note(0, 0., 0., false);
            melody(1, stop, false, false);
            force(150);
            assert_eq!(landed(), 2);
            force(75) / bowed_level
        };
        // The next stop needs another finger, then the same one.
        for stop in [5., 3.] {
            let (free, held) = (after(stop, false), after(stop, true));
            assert!(
                held < 0.25 * free,
                "stop {stop}: {held} of the driven power left, {free} without the pad"
            );
        }
    }
}
