//! Pneumatic supply, staged valves and slot-driven tubes.
//! The browser packet adapter provides the rack and chamber geometry.
#![deny(unsafe_op_in_unsafe_fn)]

#[path = "../../fs-duct/src/live_duct.rs"]
#[allow(dead_code)]
pub mod duct;
#[path = "../../fs-aeroac/src/jet_edge.rs"]
#[allow(dead_code)]
pub mod edge;
#[path = "../../fs-aeroac/src/room.rs"]
#[allow(dead_code)]
mod room;
pub mod slot;

use duct::{
    ApertureReceiver, ApertureReceiverSpec, BranchedDuct, BranchedDuctSpec, GasMedium,
    StubCavitySpec, TerminationKind,
};
use edge::JetEdgeExciter;
use slot::{SHORT_STROKE, SlotTube, ValveStroke, air, discharge};
use std::cell::RefCell;

const RATE: usize = 48_000;
const BLOCK: usize = 128;
const MAX: usize = 64;
const CHEST_PA: f64 = 240.;
type Card = [f64; 13];

/// A feed pipe opening into a constant-pressure reservoir. Independent
/// consumers share one junction. Pressure is relative to the undisturbed
/// supply, and a positive demand draws air out of the junction.
pub struct SupplyLine(BranchedDuct);

impl SupplyLine {
    pub fn new(
        length_m: f64,
        area_m2: f64,
        gas: GasMedium,
        pocket: Option<StubCavitySpec>,
        cells: usize,
        dt_s: f64,
    ) -> Result<Self, &'static str> {
        let positive = |x: f64| x.is_finite() && x > 0.;
        if !(8..=512).contains(&cells)
            || ![
                length_m,
                area_m2,
                dt_s,
                gas.density,
                gas.bulk_modulus,
                gas.kinematic_viscosity,
                gas.prandtl,
                gas.gamma,
            ]
            .into_iter()
            .all(positive)
            || gas.sound_speed() * dt_s * cells as f64 >= 0.9 * length_m
            || pocket.is_some_and(|s| {
                ![s.length_m, s.area_near_m2, s.area_far_m2]
                    .into_iter()
                    .all(positive)
            })
        {
            return Err("invalid feed line or unstable time step");
        }
        let spec = BranchedDuctSpec {
            length_m,
            cells,
            node_areas_m2: vec![area_m2; cells + 1],
            gas_inlet: gas,
            gas_outlet: gas,
            gas_exterior: gas,
            side_ports: vec![],
            corrected_branches: true,
            upstream_stub: pocket,
            termination: TerminationKind::Unflanged,
        };
        Ok(Self(BranchedDuct::new(&spec, dt_s)))
    }

    pub fn pressure_pa(&self) -> f64 {
        self.0.pressure(0)
    }

    /// Apply each load's mean volume flow over the same elapsed interval.
    pub fn step(&mut self, demands_m3_s: &[f64]) -> Result<f64, &'static str> {
        let draw = demands_m3_s.iter().sum::<f64>();
        if !draw.is_finite() {
            return Err("nonfinite demand");
        }
        let pressure = self.0.step(&[], |_, _| draw);
        if !pressure.is_finite() {
            return Err("nonfinite supply pressure");
        }
        Ok(draw)
    }
}

// The browser rack has a 49.8 L pocket. See bwv525.md.
fn trunk() -> SupplyLine {
    SupplyLine::new(
        2.60,
        0.222 * 0.098,
        air(293.15),
        Some(StubCavitySpec {
            length_m: 1.66,
            area_near_m2: 0.030,
            area_far_m2: 0.030,
        }),
        32,
        1. / RATE as f64,
    )
    .expect("valid rack dimensions")
}

pub struct Pipe {
    bore: BranchedDuct,
    jet: JetEdgeExciter,
    mic: ApertureReceiver,
    cells: usize,
    sub: usize,
    supply: f64,
    connected: bool,
    stroke: ValveStroke,
    held: bool,
    elapsed: usize,
    start: f64,
    drive: f64,
}

impl Pipe {
    pub fn from_slot(
        tube: SlotTube,
        termination: TerminationKind,
        stroke: ValveStroke,
        connected: bool,
        seed: u64,
        microphone_m: [f64; 3],
    ) -> Result<Self, &'static str> {
        if ![stroke.first_s, stroke.second_s, stroke.release_s]
            .iter()
            .all(|t| t.is_finite() && *t > 0.)
            || !(0.0..=1.).contains(&stroke.first_fraction)
        {
            return Err("invalid valve stroke");
        }
        let (spec, jet, dt) = tube.assemble(RATE, termination, seed, true)?;
        let bore = BranchedDuct::new(&spec, dt);
        // A compact source for the common room. Include relative flight
        // time and interference between the mouth and top at one metre.
        let mic = ApertureReceiver::new(
            &ApertureReceiverSpec {
                mic_position_m: microphone_m,
                inlet_position_m: [0., tube.radius_m, 0.],
                end_position_m: [0., 0., tube.length_m],
                port_positions_m: vec![],
                exterior: spec.gas_exterior,
                multi_aperture: true,
                enclosure: None,
            },
            dt,
            RATE,
        )?;
        Ok(Self {
            bore,
            jet,
            mic,
            cells: tube.cells,
            sub: tube.substeps,
            supply: tube.feed_pa,
            connected,
            stroke,
            held: false,
            elapsed: 0,
            start: 0.,
            drive: 0.,
        })
    }

    /// Compatibility adapter for the 13-number rack description.
    pub fn new(id: usize, card: Card) -> Option<Self> {
        let tube = SlotTube::read(card).ok()?;
        if tube.kelvin != 293.15
            || !matches!(tube.cells, 16 | 48)
            || !matches!(tube.substeps, 2 | 4 | 8)
        {
            return None;
        }
        let termination = if id / 128 == 2 {
            TerminationKind::Closed
        } else {
            TerminationKind::Unflanged
        };
        Self::from_slot(
            tube,
            termination,
            SHORT_STROKE,
            id / 128 != 4,
            20261218_u64.checked_add(id as u64)?,
            [0., 1., 0.],
        )
        .ok()
    }

    pub fn press(&mut self, down: bool) {
        if self.held != down {
            self.start = self.drive;
            self.held = down;
            self.elapsed = 0;
        }
    }

    pub fn sample(&mut self) -> f32 {
        self.advance(0.).0
    }

    /// Receiver pressure in Pa and the mean supply demand in m³/s.
    pub fn advance(&mut self, delta_pa: f64) -> (f32, f64) {
        let dt = 1. / (self.sub * RATE) as f64;
        let mut draw = 0.;
        for _ in 0..self.sub {
            let t = self.elapsed as f64 * dt;
            self.elapsed = self.elapsed.saturating_add(1);
            self.drive = self
                .stroke
                .pressure_pa(t, self.start, self.supply, self.held);
            // The commanded fraction remains independent of the supply.
            // A shut valve must block even a large pressure fluctuation.
            let foot = if self.connected {
                self.drive + (self.drive / self.supply) * delta_pa
            } else {
                self.drive
            };
            let edge = discharge(&mut self.bore, &mut self.jet, foot);
            draw += edge.jet_flow;
            self.mic.step(&self.bore, edge.aperture_flow);
        }
        (self.mic.decimated_pressure() as f32, draw / self.sub as f64)
    }
}

#[derive(Default)]
struct Bank {
    pipes: Vec<Pipe>,
    config: Card,
    audio: Vec<f32>,
    probes: Vec<f32>,
    impulse: Vec<f32>,
    shared: bool,
    trunk: Option<SupplyLine>,
    wind: [f32; 3],
}

thread_local! { static BANK: RefCell<Bank> = RefCell::new(Bank::default()); }

// Setup and room construction precede all JS views into Wasm memory.
// No allocation or host pointer dereference on the render path.
#[cfg_attr(target_arch = "wasm32", unsafe(no_mangle))]
pub extern "C" fn buffer(which: u32) -> usize {
    BANK.with_borrow_mut(|b| match which {
        0 => b.config.as_mut_ptr() as usize,
        1 => b.audio.as_ptr() as usize,
        2 => b.probes.as_ptr() as usize,
        3 => b.impulse.as_ptr() as usize,
        4 => b.wind.as_ptr() as usize,
        _ => 0,
    })
}

#[cfg_attr(target_arch = "wasm32", unsafe(no_mangle))]
pub extern "C" fn add_pipe(id: usize) -> bool {
    BANK.with_borrow_mut(|b| {
        // The lower manual's 2′ rank has its own high-pressure feed.
        // Reject mismatched cards before setting up any worklet buffers.
        let supply = if id / 128 == 4 { 360. } else { CHEST_PA };
        if b.pipes.len() >= MAX || b.config[8] != supply {
            return false;
        }
        let Some(pipe) = Pipe::new(id, b.config) else {
            return false;
        };
        b.trunk.get_or_insert_with(trunk);
        b.pipes.push(pipe);
        b.audio.resize(BLOCK, 0.);
        b.probes.resize(b.pipes.len() * 18, 0.);
        true
    })
}

#[cfg_attr(target_arch = "wasm32", unsafe(no_mangle))]
pub extern "C" fn press(index: usize, down: bool) {
    BANK.with_borrow_mut(|b| {
        if let Some(pipe) = b.pipes.get_mut(index) {
            pipe.press(down);
        }
    })
}

#[cfg_attr(target_arch = "wasm32", unsafe(no_mangle))]
pub extern "C" fn shared_wind(enabled: bool) {
    BANK.with_borrow_mut(|b| b.shared = enabled);
}

#[cfg_attr(target_arch = "wasm32", unsafe(no_mangle))]
pub extern "C" fn render(frames: usize) -> bool {
    BANK.with_borrow_mut(|b| {
        if frames == 0 || frames > b.audio.len() {
            return false;
        }
        let Some(trunk) = b.trunk.as_mut() else {
            return false;
        };
        let mut active = [0; MAX];
        let mut n = 0;
        let mut energy = [0.; MAX];
        for (i, pipe) in b.pipes.iter().enumerate() {
            let probe = &mut b.probes[18 * i..18 * i + 18];
            // Continue ringing through release. Only park a quiet pipe,
            // retaining its state on reattack.
            if !pipe.held
                && (pipe.start == 0. || (pipe.elapsed > RATE * pipe.sub / 10 && probe[0] < 0.01))
            {
                probe.fill(0.);
                continue;
            }
            active[n] = i;
            n += 1;
        }
        let mut low = f64::INFINITY;
        let mut high = f64::NEG_INFINITY;
        let mut sum = 0.;
        for y in &mut b.audio[..frames] {
            let pressure = trunk.pressure_pa();
            let delta = if b.shared { pressure } else { 0. };
            low = low.min(pressure);
            high = high.max(pressure);
            *y = 0.;
            let mut demands = [0.; MAX];
            for (j, &i) in active[..n].iter().enumerate() {
                let pipe = &mut b.pipes[i];
                let (sound, flow) = pipe.advance(delta);
                *y += sound;
                if pipe.connected {
                    demands[j] = flow;
                }
                energy[i] += pipe.bore.pressure(pipe.cells / 2).powi(2);
            }
            // Positive inlet flow leaves the trunk. Sum all substep
            // volumes before advancing, so key order cannot privilege a pipe.
            // Track the load even on fixed wind for a continuous switch.
            let Ok(draw) = trunk.step(&demands[..n]) else {
                return false;
            };
            sum += draw;
        }
        b.wind = [low as f32, high as f32, (sum / frames as f64) as f32];
        for &i in &active[..n] {
            let pipe = &b.pipes[i];
            let probe = &mut b.probes[i * 18..i * 18 + 18];
            probe[0] = (energy[i] / frames as f64).sqrt() as f32;
            for j in 0..=16 {
                probe[j + 1] = pipe.bore.pressure(pipe.cells * j / 16) as f32;
            }
        }
        b.audio[..frames].iter().all(|v| v.is_finite())
    })
}

#[cfg_attr(target_arch = "wasm32", unsafe(no_mangle))]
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
