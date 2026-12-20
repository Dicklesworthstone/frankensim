//! Live bow and passive eight-port instrument. Build as a standalone cdylib.
#[path = "../../../../tools/moving_span.rs"]
#[allow(dead_code)]
mod moving_span;
mod player;
mod rosin;
mod shell;
mod string;
use player::Stroke;
use rosin::Law;
use shell::{Ports, Shell};
use std::cell::RefCell;
use string::{StringState, Tailpiece, Wrist};

const RATE: f64 = 96000.;
const FRAMES: usize = 128;
const COUNT: usize = 40 + 178 * 10;
const PROBES: usize = 7;
const CHANNEL: usize = FRAMES + PROBES;
struct Violin {
    player: player::Player,
    shell: Shell,
    tailpiece: Tailpiece,
    ribbon: [moving_span::MovingSpan; 2],
    strings: [StringState; 4],
    law: Law,
    step: usize,
    elapsed: f64,
    filter: [Ports; 16],
    dynamic: f64,
    vibrato: f64,
    pressure: f64,
    active: bool,
    tail: usize,
    pending: u8,
}
impl Violin {
    fn new(card: &[f64; COUNT]) -> Self {
        let strings = std::array::from_fn(|i| StringState::new(&card[i * 10..][..10], i));
        let shell = Shell::new(&card[40..], std::array::from_fn(|i| strings[i % 4].z));
        Self {
            player: player::Player::new(card),
            strings,
            shell,
            tailpiece: Tailpiece::new(card),
            ribbon: std::array::from_fn(|_| string::ribbon_strip()),
            law: Law::new(),
            step: 0,
            elapsed: 0.,
            filter: [[0.; 8]; 16],
            dynamic: 0.58,
            vibrato: 0.64,
            pressure: 1.,
            active: false,
            tail: 0,
            pending: 0,
        }
    }

    fn sample(&mut self) -> bool {
        let step = self.step;
        let head = step & 511;
        if step.is_multiple_of(8) {
            let dt = 8. / RATE;
            self.elapsed += dt;
            let wrist = Wrist::at(self.elapsed, self.vibrato);
            // Split the player's kinetic energy between independent draws.
            let count = self.pending.count_ones();
            let stroke = 0.13 + 0.47 * self.dynamic;
            let draw = stroke / (count.max(1) as f64).sqrt();
            if self.player.enabled {
                self.player.step(stroke, self.pressure);
            }
            // Independent draws can give the top voice more speed.
            let duet = count == 2 && !self.player.enabled;
            let grips = std::array::from_fn::<_, 4, _>(|i| {
                let balance = if !duet || self.pending & (1 << i) == 0 {
                    0.
                } else if self.pending >> i == 1 {
                    0.24
                } else {
                    -0.16
                };
                self.strings[i].hand(
                    draw,
                    &wrist,
                    self.pressure,
                    dt,
                    balance,
                    self.player.enabled.then_some(self.player.gesture[i]),
                )
            });
            // The Concert player has up to 2.3 N to share between strings.
            // Keep the requested balance as more fingers join a chord.
            let effort = (grips.iter().sum::<f64>() / 2.3).max(1.);
            for (s, grip) in self.strings.iter_mut().zip(grips) {
                s.load(grip / effort, dt);
            }
        }
        self.tailpiece.step(&mut self.strings, head);
        let incoming =
            std::array::from_fn::<_, 8, _>(|i| self.strings[i % 4].incident(i / 4, head));
        let (loads, v) = self.shell.step(incoming.map(|(a, b)| a + b));
        self.filter[step & 15] = loads;
        // Solve each strip across the whole bow before any traction
        // advances. One bow has at most two loaded strings per strip.
        let ports: [_; 4] = std::array::from_fn(|i| {
            self.strings[i].contact_ports(head, self.player.gesture[i].load)
        });
        let reactions: [_; 2] = if self.player.enabled {
            std::array::from_fn(|k| self.ribbon[k].press_contacts(ports.map(|p| p[k])))
        } else {
            let independent: [_; 4] =
                std::array::from_fn(|i| self.strings[i].press_independent(ports[i]));
            std::array::from_fn(|k| independent.map(|p| p[k]))
        };
        for (i, s) in self.strings.iter_mut().enumerate() {
            if !s.advance(
                head,
                &self.law,
                [v[i], v[i + 4]],
                [incoming[i], incoming[i + 4]],
                [reactions[0][i], reactions[1][i]],
            ) {
                return false;
            }
            if self.player.enabled {
                self.player.react(s.traction);
            }
        }
        self.step = step.wrapping_add(1);
        true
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
        for s in &mut self.strings {
            s.reactions = [0.; 2];
        }
        for i in 0..frames {
            if !self.sample() || !self.sample() {
                out.fill(0.);
                self.active = false;
                return false;
            }
            // 96 -> 48 kHz Hamming-windowed half-band FIR.
            let k = (self.step & 15) + 16;
            for j in 0..8 {
                let x = |back: usize| self.filter[(k - 1 - back) & 15][j];
                let y = 0.501872920 * x(7) + 0.304947517 * (x(6) + x(8))
                    - 0.068411777 * (x(4) + x(10))
                    + 0.016179253 * (x(2) + x(12))
                    - 0.003651454 * (x(0) + x(14));
                if !y.is_finite() || y.abs() > 100. {
                    out.fill(0.);
                    self.active = false;
                    return false;
                }
                out[j * CHANNEL + i] = y as f32;
            }
        }
        for i in 0..8 {
            if frames < n {
                // The rest of this channel, including its end probes, is idle.
                out[i * CHANNEL + frames..(i + 1) * CHANNEL].fill(0.);
                continue;
            }
            if i >= 4 {
                // Two 96 kHz solves per audio frame. Measure contact,
                // including lift-off, independently of the hand command.
                let mean = self.strings[i - 4]
                    .reactions
                    .map(|f| (f / (2 * n) as f64) as f32);
                let start = i * CHANNEL + FRAMES;
                out[start..start + 2].copy_from_slice(&mean);
                continue;
            }
            let s = &self.strings[i];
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
                self.step = 0;
                self.elapsed = 0.;
                self.shell.clear();
                for strip in &mut self.ribbon {
                    strip.clear();
                }
                self.filter.fill([0.; 8]);
                CARD.with_borrow(|card| {
                    self.tailpiece = Tailpiece::new(card);
                    let mut fresh = player::Player::new(card);
                    fresh.enabled = self.player.enabled;
                    fresh.firmness = self.player.firmness;
                    self.player = fresh;
                    for (i, s) in self.strings.iter_mut().enumerate() {
                        *s = StringState::new(&card[i * 10..][..10], i);
                    }
                });
            }
        }
        true
    }
}

// One worklet owns one Wasm instance. The host copies coefficient rows
// before initialization. The first four rows carry lateral forces and
// probes. The next four carry normal forces with the same channel stride.
thread_local! {
    static POSE:RefCell<[f32;48]>=const {RefCell::new([0.;48])};
    static CARD:RefCell<[f64;COUNT]>=const {RefCell::new([0.;COUNT])};
    static ENGINE:RefCell<Option<Violin>>=const {RefCell::new(None)};
    static BLOCK:RefCell<[f32;CHANNEL*8]>=const {RefCell::new([0.;CHANNEL*8])};
}

#[unsafe(no_mangle)]
pub extern "C" fn bones() -> *const f64 {
    player::BONES.as_ptr().cast()
}
#[unsafe(no_mangle)]
pub extern "C" fn pose() -> *const f32 {
    POSE.with_borrow_mut(|out| {
        ENGINE.with_borrow(|v| {
            if let Some(v) = v {
                v.player.read(out);
            }
        });
        out.as_ptr()
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn bowed() -> u8 {
    ENGINE.with_borrow(|v| v.as_ref().map_or(0, |v| v.player.sounding()))
}
#[unsafe(no_mangle)]
pub extern "C" fn landed() -> u8 {
    ENGINE.with_borrow(|v| v.as_ref().map_or(0, |v| v.player.landed()))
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
pub extern "C" fn init() {
    ENGINE.with_borrow_mut(|v| {
        // Free the old bank before packing the next one. Memory growth
        // would detach a host's already-mapped audio and pose buffers.
        *v = None;
        *v = Some(CARD.with_borrow(Violin::new));
    });
}
// Legacy standalone hosts use independent bows until they opt in.
#[unsafe(no_mangle)]
pub extern "C" fn musician(firmness: f64) {
    ENGINE.with_borrow_mut(|v| {
        if let Some(v) = v
            && firmness.is_finite()
        {
            if v.pending == 0 {
                if v.player.enabled != (firmness > 0.) {
                    for strip in &mut v.ribbon {
                        strip.clear();
                    }
                }
                v.player.enabled = firmness > 0.;
            }
            if firmness > 0. {
                v.player.firmness = firmness.clamp(0.1, 2.);
            }
        }
    });
}
#[unsafe(no_mangle)]
pub extern "C" fn controls(dynamic: f64, vibrato: f64, pressure: f64) {
    ENGINE.with_borrow_mut(|v| {
        if let Some(v) = v
            && dynamic.is_finite()
            && vibrato.is_finite()
            && pressure.is_finite()
        {
            v.dynamic = dynamic.clamp(0., 1.);
            v.vibrato = vibrato.clamp(0., 1.);
            v.pressure = pressure.clamp(0.5, 1.5);
        }
    });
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
            let w = weight.clamp(0., 1.);
            if v.player.enabled {
                v.player
                    .request(i, stop.clamp(0., 12.), w > 0., slide, stroke);
            }
            let joined = stroke == Stroke::Slur && v.player.enabled;
            v.strings[i].stop(stop.clamp(0., 12.), w, slide || joined);
            if w > 0. {
                v.active = true;
                v.pending |= 1 << i;
            } else {
                v.pending &= !(1 << i);
            }
            v.tail = 96000;
        }
    });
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
