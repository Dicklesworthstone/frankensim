//! Slot-driven duct and single-instance browser adapter.
//! The physical interface is JetColumn::advance. Only the host adapter
//! fixes the vent count, acquisition geometry and digit-to-valve linkage.
use fs_biomech::respiration::FreeBreath;
use std::cell::RefCell;

pub mod actuation;
#[path = "../../../tools/player/touch.rs"]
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

include!("column.rs");

const BLOCK: usize = 128;
const VENTS: usize = 16;
const N: usize = VENTS + 2;
const DEVICE: usize = 11 + 128 + 4 * VENTS;
const MIC: usize = 2;
type Drive = [f64; 5 + VENTS];

pub struct Voice {
    pipe: JetColumn,
    mic: [FlowReceiver; MIC],
}

impl Voice {
    pub fn new(device: &[f64], sheet: &[f64]) -> Result<Self, &'static str> {
        if ![DEVICE, DEVICE + 2].contains(&device.len()) || device[..3] != [128., 4., 16.] {
            return Err("geometry does not fit the 128-cell, 16-vent browser packet");
        }
        let pipe = JetColumn::experiment(device, Some(sheet), "shear")?;
        let mut sites = pipe
            .outlets_m()
            .into_iter()
            .map(|p| p[0])
            .collect::<Vec<_>>();
        // The open lips radiate separately from the embouchure.
        sites.push(-0.008);
        let gas = pipe.geometry.gas_exterior;
        // Both gallery capsules face the inlet. Reflections are separate.
        let gallery = |degrees: f64| {
            FlowReceiver::radial(
                &sites,
                1.524,
                degrees.to_radians().sin(),
                gas.density,
                gas.sound_speed(),
                RATE as f64,
            )
        };
        let mic = [gallery(28.)?, gallery(34.)?];
        Ok(Self { pipe, mic })
    }

    pub fn sample(
        &mut self,
        u: &Drive,
        observe: bool,
    ) -> Result<([f32; MIC], [f64; N]), &'static str> {
        self.frame(u, 0., observe)
    }

    fn frame(
        &mut self,
        u: &Drive,
        lip_flow_m3_s: f64,
        observe: bool,
    ) -> Result<([f32; MIC], [f64; N]), &'static str> {
        let inlet = SlotDrive {
            pressure_pa: u[0],
            flight_m: u[1],
            height_m: u[2],
            width_m: u[3],
            offset_m: u[4],
        };
        let mut flux = [0.; N];
        self.pipe.advance(inlet, &u[5..], &mut flux, observe)?;
        let [left, right] = &mut self.mic;
        let mut radiators = [0.; N + 1];
        radiators[..N].copy_from_slice(&flux);
        radiators[N] = lip_flow_m3_s;
        let audio =
            [left.pressure(&radiators)?, right.pressure(&radiators)?].map(|pa| (pa / 2.) as f32);
        if !audio[0].is_finite() || !audio[1].is_finite() {
            return Err("nonfinite receiver pressure");
        }
        Ok((audio, flux))
    }
}

const PROBES: usize = 129 + 13 + N;
struct Buffers {
    config: [f64; DEVICE + 5],
    cover: [f64; 2],
    pose: Drive,
    loads: [f32; 9],
    posture: [f32; 50],
    travel: [f32; 3],
    body: [f64; 16],
    breath: [f32; 16],
    tract: [f64; 47],
    suction_pa: f64,
    lips: [f64; RATE / 1000],
    inspired: [f64; BLOCK],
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
        config: [0.; DEVICE + 5], cover: [0.; 2],
        pose: [0.; 21], loads: [0.; 9], posture: [0.; 50], travel: [0.; 3],
        body: [0.; 16], breath: [0.; 16],
        tract: [0.; 47], suction_pa: 0., lips: [0.; RATE / 1000], inspired: [0.; BLOCK],
        control: [[0.; 21]; BLOCK],
        audio: [[0.; MIC]; BLOCK], probes: [0.; PROBES], inlet: [0.; BLOCK],
        reflected_sources: [[0.; BLOCK]; 4], previous: [0.; 4],
    }) };
    static VOICE: RefCell<Option<Voice>> = const { RefCell::new(None) };
    static PLAYER: RefCell<Option<touch::Player>> = const { RefCell::new(None) };
    static BODY: RefCell<Option<(FreeBreath, SuctionLine)>> = const { RefCell::new(None) };
}

// Wasm instance-local linear memory. The host writes only config before
// setup, one pose per player knot and n control rows per block.
#[cfg(feature = "live-noise")]
#[cfg_attr(target_arch = "wasm32", unsafe(no_mangle))]
pub extern "C" fn live_noise() -> bool {
    true
}

#[cfg_attr(target_arch = "wasm32", unsafe(no_mangle))]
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
        8 => b.posture.as_ptr() as usize,
        9 => b.body.as_mut_ptr() as usize,
        10 => b.breath.as_ptr() as usize,
        11 => b.tract.as_mut_ptr() as usize,
        12 => b.lips.as_ptr() as usize,
        13 => b.inspired.as_mut_ptr() as usize,
        14 => b.cover.as_mut_ptr() as usize,
        15 => b.travel.as_ptr() as usize,
        _ => 0,
    })
}

#[cfg_attr(target_arch = "wasm32", unsafe(no_mangle))]
pub extern "C" fn setup() -> bool {
    PLAYER.set(None);
    let voice = BUFFERS.with_borrow(|b| {
        // Keep the original device + sheet packet intact for replay.
        let (device, sheet) = b.config.split_at(DEVICE);
        if b.cover == [0.; 2] {
            return Voice::new(device, sheet).ok();
        }
        let mut covered = [0.; DEVICE + 2];
        covered[..DEVICE].copy_from_slice(device);
        covered[DEVICE..].copy_from_slice(&b.cover);
        Voice::new(&covered, sheet).ok()
    });
    let ok = BUFFERS.with_borrow_mut(|b| {
        BODY.set(None);
        b.previous.fill(0.);
        b.suction_pa = 0.;
        b.lips.fill(0.);
        b.inspired.fill(0.);
        b.breath.fill(0.);
        let Some(v) = &voice else { return false };
        // Archived inlet trajectories do not require a body.
        if b.body == [0.; 16] && b.tract == [0.; 47] {
            return true;
        }
        let Some(body) = FreeBreath::new(b.body) else {
            return false;
        };
        if b.body[13] != b.tract[1] {
            return false;
        }
        let Ok(line) = SuctionLine::new(
            v.pipe.geometry.gas_exterior,
            b.tract[0],
            b.tract[1],
            &b.tract[2..],
            1. / (4 * RATE) as f64,
            14,
        ) else {
            return false;
        };
        BODY.set(Some((body, line)));
        true
    });
    VOICE.set(if ok { voice } else { None });
    ok
}

/// After the 1 kHz finger and embouchure step, resolve a single breath
/// knot in place. Archived trajectories already contain the outlet
/// pressure and gap and can enter render() without this step.
#[cfg_attr(target_arch = "wasm32", unsafe(no_mangle))]
pub extern "C" fn breathe(activation: f64) -> bool {
    BODY.with_borrow_mut(|state| {
        let Some((body, line)) = state else {
            return false;
        };
        BUFFERS.with_borrow_mut(|b| {
            let Ok(m) = body.advance_ms(b.pose[0], activation, b.pose[2], b.pose[3]) else {
                return false;
            };
            let suction = line.port.restriction.pressure_drop_pa(m.intake_m3_s);
            if line.interval([b.suction_pa, suction], &mut b.lips).is_err() {
                return false;
            }
            b.suction_pa = suction;
            b.breath = touch::airways(m).map(|x| x as f32);
            b.pose[0] = m.outlet_pa;
            b.pose[2] = m.gap_m;
            true
        })
    })
}

/// Resolve buffer 6 in place at 1 kHz. Return whether a key is moving.
#[cfg_attr(target_arch = "wasm32", unsafe(no_mangle))]
pub extern "C" fn touch() -> bool {
    PLAYER.with_borrow_mut(|state| {
        BUFFERS.with_borrow_mut(|b| {
            let commands = touch::commands(&b.pose);
            let player = state.get_or_insert_with(|| touch::Player::new(&b.pose));
            let moving = player.step(&mut b.pose, commands);
            b.loads = player.loads();
            b.posture = player.posture();
            b.travel = player.travel();
            moving
        })
    })
}

#[cfg_attr(target_arch = "wasm32", unsafe(no_mangle))]
pub extern "C" fn render(n: usize, observe: bool) -> bool {
    VOICE.with_borrow_mut(|state| {
        let Some(voice) = state else { return false };
        if n == 0 || n > BLOCK {
            return false;
        }
        BUFFERS.with_borrow_mut(|b| {
            for i in 0..n {
                let last = observe && i + 1 == n;
                let Ok((audio, flow)) = voice.frame(&b.control[i], b.inspired[i], last) else {
                    return false;
                };
                b.audio[i] = audio;
                b.inlet[i] = flow[0] as f32;
                // Group only distant reflected paths. q[0] is the mouth,
                // q[1] the foot, then 16 vents in increasing axial order.
                let groups = [
                    flow[0] + b.inspired[i],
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
