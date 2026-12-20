//! Live bow and passive four-port instrument. Build as a standalone cdylib.
mod rosin;
mod shell;
mod string;
use rosin::Law;
use shell::{Four, Shell};
use std::cell::RefCell;
use string::StringState;

const RATE: f64 = 96000.;
const FRAMES: usize = 128;
const COUNT: usize = 40 + 178 * 6;
const PROBES: usize = 7;
const CHANNEL: usize = FRAMES + PROBES;
struct Violin {
    shell: Shell,
    strings: [StringState; 4],
    law: Law,
    step: usize,
    filter: [Four; 16],
    dynamic: f64,
    vibrato: f64,
    pressure: f64,
    active: bool,
    tail: usize,
    pending: u8,
}
impl Violin {
    fn new(card: &[f64; COUNT]) -> Self {
        let strings = std::array::from_fn(|i| StringState::new(&card[i * 10..][..10]));
        let shell = Shell::new(&card[40..], strings.each_ref().map(|s| s.z));
        Self {
            strings,
            shell,
            law: Law::new(),
            step: 0,
            filter: [[0.; 4]; 16],
            dynamic: 0.58,
            vibrato: 0.4,
            pressure: 1.,
            active: false,
            tail: 0,
            pending: 0,
        }
    }

    fn sample(&mut self) {
        let step = self.step;
        let head = step & 511;
        if step % 8 == 0 {
            for s in &mut self.strings {
                s.hand(self.dynamic, self.vibrato, self.pressure, 8. / RATE);
            }
        }
        let incoming = self.strings.each_ref().map(|s| s.incident(head));
        let (loads, v) = self.shell.step(incoming.map(|(a, b)| a + b));
        self.filter[step & 15] = loads;
        for (i, s) in self.strings.iter_mut().enumerate() {
            s.advance(head, &self.law, v[i], incoming[i]);
        }
        self.step = step.wrapping_add(1);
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
        for i in 0..frames {
            self.sample();
            self.sample();
            // 96 -> 48 kHz Hamming-windowed half-band FIR.
            let k = (self.step & 15) + 16;
            for j in 0..4 {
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
        for (i, s) in self.strings.iter().enumerate() {
            if frames < n {
                // The rest of this channel, including its end probes, is idle.
                out[i * CHANNEL + frames..(i + 1) * CHANNEL].fill(0.);
                continue;
            }
            let start = i * CHANNEL + FRAMES;
            let force = out[i * CHANNEL + n - 1];
            out[start..start + PROBES].copy_from_slice(&[
                s.ratio as f32,
                s.speed as f32,
                s.pressure as f32,
                s.position as f32,
                s.contact as f32,
                s.rosin.rise as f32,
                force,
            ]);
        }
        if self.pending == 0 {
            self.tail = self.tail.saturating_sub(n);
            if self.tail == 0 {
                self.active = false;
                self.step = 0;
                self.shell.clear();
                self.filter.fill([0.; 4]);
                CARD.with_borrow(|card| {
                    for (i, s) in self.strings.iter_mut().enumerate() {
                        *s = StringState::new(&card[i * 10..][..10]);
                    }
                });
            }
        }
        true
    }
}

// One worklet owns one Wasm instance. The host copies coefficient rows
// before initialization. Output and probes are fixed-size planar buffers.
thread_local! {
    static CARD:RefCell<[f64;COUNT]>=const {RefCell::new([0.;COUNT])};
    static ENGINE:RefCell<Option<Violin>>=const {RefCell::new(None)};
    static BLOCK:RefCell<[f32;CHANNEL*4]>=const {RefCell::new([0.;CHANNEL*4])};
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
    ENGINE.with_borrow_mut(|v| *v = Some(CARD.with_borrow(Violin::new)));
}
#[unsafe(no_mangle)]
pub extern "C" fn controls(dynamic: f64, vibrato: f64, pressure: f64) {
    ENGINE.with_borrow_mut(|v| {
        if let Some(v) = v {
            if dynamic.is_finite() && vibrato.is_finite() && pressure.is_finite() {
                v.dynamic = dynamic.clamp(0., 1.);
                v.vibrato = vibrato.clamp(0., 1.);
                v.pressure = pressure.clamp(0.5, 1.5);
            }
        }
    });
}
#[unsafe(no_mangle)]
pub extern "C" fn note(i: usize, stop: f64, weight: f64, slide: bool) {
    if i >= 4 || !stop.is_finite() || !weight.is_finite() {
        return;
    }
    ENGINE.with_borrow_mut(|v| {
        if let Some(v) = v {
            let w = weight.clamp(0., 1.);
            v.strings[i].stop(stop.clamp(0., 12.), w, slide);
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
