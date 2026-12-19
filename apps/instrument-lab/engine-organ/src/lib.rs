//! Fixed-rate instrument binding. Geometry enters once. Only pallet commands
//! cross the audio boundary during play. All pointers refer to owned buffers.
#![deny(unsafe_op_in_unsafe_fn)]

#[path = "../../../../crates/fs-duct/src/live_duct.rs"]
#[allow(dead_code)]
mod duct;
#[path = "../../../../crates/fs-aeroac/src/jet_edge.rs"]
#[allow(dead_code)]
mod edge;
#[path = "../../../../crates/fs-aeroac/src/room.rs"]
#[allow(dead_code)]
mod room;

use duct::{
    ApertureReceiver, ApertureReceiverSpec, BranchedDuct, BranchedDuctSpec, GasMedium,
    TerminationKind,
};
use edge::{JetEdgeExciter, JetEdgeMedium, JetEdgeSpec};
use std::{cell::RefCell, f64::consts::PI};

const RATE: usize = 48_000;
const BLOCK: usize = 128;
const MAX: usize = 64;
type Card = [f64; 13];

pub struct Pipe {
    bore: BranchedDuct,
    jet: JetEdgeExciter,
    mic: ApertureReceiver,
    cells: usize,
    sub: usize,
    supply: f64,
    held: bool,
    elapsed: usize,
    start: f64,
    drive: f64,
}

impl Pipe {
    pub fn new(id: usize, card: Card) -> Option<Self> {
        let [
            length,
            radius,
            width,
            height,
            reach,
            offset,
            channel,
            wall,
            pressure,
            temp,
            noise,
            cells,
            sub,
        ] = card;
        if !card.iter().all(|v| v.is_finite() && *v > 0.)
            || temp != 293.15
            || !matches!(cells, 16. | 48.)
            || !matches!(sub, 2. | 4.)
        {
            return None;
        }
        let (cells, sub) = (cells as usize, sub as usize);
        let dt = 1. / (sub * RATE) as f64;
        let rho = 101325. / (287.05 * temp);
        let gas = GasMedium {
            density: rho,
            bulk_modulus: 1.4 * 101325.,
            kinematic_viscosity: 1.716e-5 * (temp / 273.15).powf(1.5) * 383.55
                / (temp + 110.4)
                / rho,
            prandtl: 0.71,
            gamma: 1.4,
        };
        if gas.sound_speed() * dt * cells as f64 >= 0.9 * length {
            return None;
        }
        let medium = JetEdgeMedium {
            density: rho,
            sound_speed: gas.sound_speed(),
            kinematic_viscosity: gas.kinematic_viscosity,
        };
        let mut jet = JetEdgeExciter::new(
            &JetEdgeSpec {
                channel_length_m: channel,
                channel_width_m: width,
                channel_height_in_m: height,
                channel_height_out_m: height,
                cutup_length_m: reach,
                aperture_width_m: width,
                aperture_wall_m: wall,
                edge_offset_m: offset,
                vena_contracta_alpha: 0.6,
                turbulence_gain: noise,
                enable_channel_inertia: true,
                enable_vortex_shedding: true,
                enable_turbulence: true,
                seed: 20261218 + id as u64,
            },
            medium,
            medium,
            dt,
        );
        jet.apply_linear_spreading();
        let bore = BranchedDuct::new(
            &BranchedDuctSpec {
                length_m: length,
                cells,
                node_areas_m2: vec![PI * radius * radius; cells + 1],
                gas_inlet: gas,
                gas_outlet: gas,
                gas_exterior: gas,
                side_ports: vec![],
                corrected_branches: true,
                upstream_stub: None,
                termination: if id / 128 == 2 {
                    TerminationKind::Closed
                } else {
                    TerminationKind::Unflanged
                },
            },
            dt,
        );
        // A compact source for the common room. Include relative flight
        // time and interference between the mouth and top at one metre.
        let mic = ApertureReceiver::new(
            &ApertureReceiverSpec {
                mic_position_m: [0., 1., 0.],
                inlet_position_m: [0., radius, 0.],
                end_position_m: [0., 0., length],
                port_positions_m: vec![],
                exterior: gas,
                multi_aperture: true,
                early_reflections: false,
            },
            dt,
            RATE,
        );
        Some(Self {
            bore,
            jet,
            mic,
            cells,
            sub,
            supply: pressure,
            held: false,
            elapsed: 0,
            start: 0.,
            drive: 0.,
        })
    }

    pub fn press(&mut self, down: bool) {
        if self.held != down {
            self.start = self.drive;
            self.held = down;
            self.elapsed = 0;
        }
    }

    pub fn sample(&mut self) -> f32 {
        let dt = 1. / (self.sub * RATE) as f64;
        for _ in 0..self.sub {
            let t = self.elapsed as f64 * dt;
            self.elapsed = self.elapsed.saturating_add(1);
            self.drive = if self.held {
                let lift = 125. / 360. * (t / 0.009).min(1.)
                    + 235. / 360. * ((t - 0.009) / 0.036).clamp(0., 1.);
                self.start + (self.supply - self.start) * lift
            } else {
                self.start * (1. - t / 0.0105).max(0.)
            };
            let mut edge = edge::JetEdgeReading::default();
            self.bore.step(&[], |p, z| {
                edge = self.jet.step(self.drive, p, z);
                edge.aperture_flow
            });
            self.mic
                .step(&self.bore, edge.aperture_flow, edge.direct_noise_at_1m);
        }
        self.mic.decimated_pressure() as f32
    }
}

#[derive(Default)]
struct Bank {
    pipes: Vec<Pipe>,
    config: Card,
    audio: Vec<f32>,
    probes: Vec<f32>,
    impulse: Vec<f32>,
}

thread_local! { static BANK: RefCell<Bank> = RefCell::new(Bank::default()); }

// Setup and room construction precede all JS views into Wasm memory.
// No allocation or host pointer dereference on the render path.
#[unsafe(no_mangle)]
pub extern "C" fn buffer(which: u32) -> usize {
    BANK.with_borrow_mut(|b| match which {
        0 => b.config.as_mut_ptr() as usize,
        1 => b.audio.as_ptr() as usize,
        2 => b.probes.as_ptr() as usize,
        3 => b.impulse.as_ptr() as usize,
        _ => 0,
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn add_pipe(id: usize) -> bool {
    BANK.with_borrow_mut(|b| {
        if b.pipes.len() >= MAX {
            return false;
        }
        let Some(pipe) = Pipe::new(id, b.config) else {
            return false;
        };
        b.pipes.push(pipe);
        b.audio.resize(BLOCK, 0.);
        b.probes.resize(b.pipes.len() * 18, 0.);
        true
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn press(index: usize, down: bool) {
    BANK.with_borrow_mut(|b| {
        if let Some(pipe) = b.pipes.get_mut(index) {
            pipe.press(down);
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn render(frames: usize) -> bool {
    BANK.with_borrow_mut(|b| {
        if frames == 0 || frames > b.audio.len() {
            return false;
        }
        b.audio[..frames].fill(0.);
        for (pipe, probe) in b.pipes.iter_mut().zip(b.probes.chunks_exact_mut(18)) {
            // Continue ringing through release. Only park a quiet pipe,
            // retaining its state on reattack.
            if !pipe.held
                && (pipe.start == 0. || (pipe.elapsed > RATE * pipe.sub / 10 && probe[0] < 0.01))
            {
                probe.fill(0.);
                continue;
            }
            let mut energy = 0.;
            for y in &mut b.audio[..frames] {
                *y += pipe.sample();
                energy += pipe.bore.pressure(pipe.cells / 2).powi(2);
            }
            probe[0] = (energy / frames as f64).sqrt() as f32;
            for j in 0..=16 {
                probe[j + 1] = pipe.bore.pressure(pipe.cells * j / 16) as f32;
            }
        }
        b.audio[..frames].iter().all(|v| v.is_finite())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn chamber() -> usize {
    use room::{MicPlacement, MicPolar, RoomSpec, SourcePlacement, compute_room_impulse};
    let spec = RoomSpec {
        size_m: [12., 21., 10.],
        wall_reflection: [[0.88, 0.88], [0.89, 0.89], [0.91, 0.91]],
        sound_speed_m_s: 343.23,
        ir_seconds: 1.2,
        scatter_sigma: 0.,
        fractional_delay: true,
        damping_segments: vec![],
        provenance: "Live organ recital chamber, assumed walls".into(),
    };
    BANK.with_borrow_mut(|b| {
        b.impulse.clear();
        for side in [-1., 1.] {
            let src = SourcePlacement {
                position_m: [6., 2., 2.35],
                directivity: None,
            };
            let mic = MicPlacement {
                position_m: [6. + side * 0.085, 4.8, 2.38],
                polar: MicPolar::cardioid([side * 0.819152, -0.573576, 0.]),
            };
            let Ok(ir) = compute_room_impulse(&spec, src, mic, RATE as u32, 0) else {
                return 0;
            };
            // The direct path ends just after its first arrival. Zero-extend
            // that shorter FIR so we keep the entire image-source tail.
            for (j, echo) in ir.reflected_ir.iter().enumerate() {
                b.impulse
                    .push((echo + ir.direct_ir.get(j).copied().unwrap_or_default()) as f32);
            }
        }
        b.impulse.len() / 2
    })
}
