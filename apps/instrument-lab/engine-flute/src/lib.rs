//! The recital instrument behind a frame-clocked buffer API. No I/O,
//! MIDI, pitch, note loops or PCM data in the solver.
use std::cell::RefCell;

#[path = "../../../../tools/player/touch.rs"]
mod touch;

// The borrowed turbulence module imports fs_rand::{StreamKey, Stream}.
// Select fs-rand's fast Gaussian explicitly for interactive builds only.
// Same bank and target variances, different draws. The default build
// keeps the native Box–Muller sequence for replay comparisons.
#[cfg(not(feature = "live-noise"))]
extern crate random as fs_rand;
#[cfg(feature = "live-noise")]
extern crate self as fs_rand;

#[cfg(feature = "live-noise")]
#[derive(Clone, Debug)]
struct Stream(random::Stream);

#[cfg(feature = "live-noise")]
impl Stream {
    fn next_normal(&mut self) -> f64 {
        self.0.next_normal_ziggurat()
    }
}

#[cfg(feature = "live-noise")]
struct StreamKey {
    seed: u64,
    kernel: u32,
    tile: u32,
}

#[cfg(feature = "live-noise")]
impl StreamKey {
    fn stream(self) -> Stream {
        Stream(
            random::StreamKey {
                seed: self.seed,
                kernel: self.kernel,
                tile: self.tile,
            }
            .stream(),
        )
    }
}

include!("../../../../tools/jet_pipe/voice.rs");

const BLOCK: usize = 128;
const VENTS: usize = 16;
const N: usize = VENTS + 2;
const DEVICE: usize = 11 + 128 + 4 * VENTS;
const MIC: usize = 2;
const RING: usize = 512;
type Drive = [f64; 5 + VENTS];

/// Direct cardioid pair on the gallery arc. One fractional delay per
/// outlet and ear. Keep the distance, air and level of the recital.
/// Reflections are separate from this free-field observation.
struct Receiver {
    taps: [[(usize, f64, f64); N]; MIC],
    history: Vec<[f64; N]>,
    last: [f64; N],
    cursor: usize,
}

impl Receiver {
    fn new(spec: &BranchedDuctSpec) -> Self {
        let gas = spec.gas_exterior;
        let taps = [28_f64, 34.].map(|angle| {
            let sin = angle.to_radians().sin();
            std::array::from_fn(|i| {
                let x = match i {
                    0 => 0.,
                    1 => spec.length_m,
                    _ => spec.side_ports[i - 2].x_m,
                };
                let r = (1.524_f64.powi(2) + x * x - 2. * 1.524 * x * sin).sqrt();
                let gain = gas.density * 0.5 * (1. + (1.524 - x * sin) / r) / (4. * PI * r);
                let delay = r * RATE as f64 / gas.sound_speed();
                let k = delay as usize;
                assert!(k + 1 < RING);
                (k, gain * (1. - delay.fract()), gain * delay.fract())
            })
        });
        Self {
            taps,
            history: vec![[0.; N]; RING],
            last: [0.; N],
            cursor: 0,
        }
    }

    fn pressure(&mut self, flow: &[f64; N]) -> [f32; MIC] {
        let t = self.cursor;
        for (j, &q) in flow.iter().enumerate() {
            self.history[t][j] = (q - self.last[j]) * RATE as f64;
        }
        self.last = *flow;
        self.cursor = (t + 1) % RING;
        std::array::from_fn(|ear| {
            let mut p = 0.;
            for (j, &(k, a, b)) in self.taps[ear].iter().enumerate() {
                let now = (RING + t - k) % RING;
                p += a * self.history[now][j] + b * self.history[(now + RING - 1) % RING][j];
            }
            (p / 2.) as f32
        })
    }
}

pub struct Voice {
    pipe: Instrument,
    mic: Receiver,
}

impl Voice {
    pub fn new(device: &[f64], sheet: &[f64]) -> Result<Self, &'static str> {
        if device.len() != DEVICE || device[..3] != [128., 4., 16.] || device[3] > 1. {
            return Err("expected concert flute geometry");
        }
        let pipe = instrument(device, Some(sheet), "transport")?;
        let mic = Receiver::new(&pipe.geometry);
        Ok(Self { pipe, mic })
    }

    pub fn sample(
        &mut self,
        u: &Drive,
        observe: bool,
    ) -> Result<([f32; MIC], [f64; N]), &'static str> {
        let Instrument {
            geometry,
            bore,
            mouth,
            law,
            sub,
            dt,
            throat,
            depth,
        } = &mut self.pipe;
        let drive = u[..5].try_into().unwrap();
        let jet = AuvrayJet::new(law.clone(), u[2], u[1])?;
        let mut flux = [0.; N];
        for tick in 0..*sub {
            bore.step(&u[5..], |p, z| {
                let q = mouth.step(
                    p,
                    z,
                    geometry.gas_inlet,
                    *dt,
                    &jet,
                    drive,
                    *throat,
                    *depth,
                    observe && tick + 1 == *sub,
                )[0];
                flux[0] += q;
                q
            });
            flux[1] += bore.end_flow();
            for (j, q) in flux[2..].iter_mut().enumerate() {
                *q += bore.port_flow(j);
            }
        }
        for q in &mut flux {
            *q /= *sub as f64;
        }
        let audio = self.mic.pressure(&flux);
        if !audio[0].is_finite() || !audio[1].is_finite() {
            return Err("nonfinite receiver pressure");
        }
        Ok((audio, flux))
    }
}

const PROBES: usize = 129 + 13 + N;
struct Buffers {
    config: [f64; DEVICE + 5],
    pose: Drive,
    loads: [f32; 9],
    control: [Drive; BLOCK],
    audio: [[f32; MIC]; BLOCK],
    probes: [f32; PROBES],
    // Mouth volume flux for comparisons before propagation.
    inlet: [f32; BLOCK],
    reflected_sources: [[f32; BLOCK]; 4],
    previous: [f64; 4],
}

thread_local! {
    static BUFFERS: RefCell<Buffers> = const { RefCell::new(Buffers {
        config: [0.; DEVICE + 5], pose: [0.; 21], loads: [0.;9], control: [[0.; 21]; BLOCK],
        audio: [[0.; MIC]; BLOCK], probes: [0.; PROBES], inlet: [0.; BLOCK],
        reflected_sources: [[0.; BLOCK]; 4], previous: [0.; 4],
    }) };
    static VOICE: RefCell<Option<Voice>> = const { RefCell::new(None) };
    static PLAYER: RefCell<Option<touch::Player>> = const { RefCell::new(None) };
}

// Wasm instance-local linear memory. The host writes only config before
// setup, one pose per player knot and n control rows per block.
#[cfg(feature = "live-noise")]
#[unsafe(no_mangle)]
pub extern "C" fn live_noise() -> bool {
    true
}

#[unsafe(no_mangle)]
pub extern "C" fn buffer(which: u32) -> usize {
    BUFFERS.with_borrow_mut(|b| match which {
        0 => b.config.as_mut_ptr() as usize,
        1 => b.control.as_mut_ptr() as usize,
        2 => b.audio.as_ptr() as usize,
        3 => b.probes.as_ptr() as usize,
        4 => b.inlet.as_ptr() as usize,
        5 => b.reflected_sources.as_ptr() as usize,
        6 => b.pose.as_mut_ptr() as usize,
        7 => b.loads.as_ptr() as usize,
        _ => 0,
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn setup() -> bool {
    PLAYER.set(None);
    let voice = BUFFERS.with_borrow(|b| Voice::new(&b.config[..DEVICE], &b.config[DEVICE..]).ok());
    let ok = voice.is_some();
    BUFFERS.with_borrow_mut(|b| b.previous.fill(0.));
    VOICE.set(voice);
    ok
}

/// Resolve buffer 6 in place at 1 kHz. Return whether a key is moving.
#[unsafe(no_mangle)]
pub extern "C" fn touch() -> bool {
    PLAYER.with_borrow_mut(|state| {
        BUFFERS.with_borrow_mut(|b| {
            let commands = touch::commands(&b.pose);
            let player = state.get_or_insert_with(|| touch::Player::new(&b.pose));
            let moving = player.step(&mut b.pose, commands);
            b.loads = player.loads();
            moving
        })
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn render(n: usize, observe: bool) -> bool {
    VOICE.with_borrow_mut(|state| {
        let Some(voice) = state else { return false };
        if n == 0 || n > BLOCK {
            return false;
        }
        BUFFERS.with_borrow_mut(|b| {
            for i in 0..n {
                let last = observe && i + 1 == n;
                let Ok((audio, flow)) = voice.sample(&b.control[i], last) else {
                    return false;
                };
                b.audio[i] = audio;
                b.inlet[i] = flow[0] as f32;
                // Group only distant reflected paths. q[0] is the mouth,
                // q[1] the foot, then 16 vents in increasing axial order.
                let groups = [
                    flow[0],
                    flow[2..8].iter().sum(),
                    flow[8..14].iter().sum(),
                    flow[1] + flow[14..].iter().sum::<f64>(),
                ];
                for (j, q) in groups.into_iter().enumerate() {
                    b.reflected_sources[j][i] = ((q - b.previous[j]) * RATE as f64 / 2.) as f32;
                    b.previous[j] = q;
                }
                if last {
                    for j in 0..129 {
                        b.probes[j] = voice.pipe.bore.pressure(j) as f32;
                    }
                    for j in 0..13 {
                        b.probes[129 + j] = voice.pipe.mouth.centres[j] as f32;
                    }
                    for j in 0..N {
                        b.probes[142 + j] = flow[j] as f32;
                    }
                }
            }
            true
        })
    })
}
