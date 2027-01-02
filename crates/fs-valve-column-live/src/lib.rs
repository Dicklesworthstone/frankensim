//! A flap valve that oscillates on the pressure across it, fed through a
//! passage from a pressurised reservoir and discharging into a chain of
//! ducts. Sliding pistons route the chain through side loops, or an axial
//! slide lengthens a uniform reach of the duct itself.
//!
//! The caller supplies pressures, areas, stiffness, rest positions and
//! piston travel, or tells a [`body::Body`] what to want and lets its lungs,
//! tongue and fingers supply them. It never supplies a frequency to sound:
//! what sounds is whatever the valve and the ducts settle on together.
#![deny(unsafe_code)]

/// Shared duct physics.
#[allow(dead_code)]
#[path = "../../fs-duct/src/live_duct.rs"]
pub mod duct;
/// Shared source of sound in a jet that breaks up.
#[allow(dead_code)]
#[path = "../../fs-couple/src/turbulence_noise.rs"]
mod turbulence_noise;
/// Shared overlap law of a drilled piston in its casing.
#[allow(dead_code)]
#[path = "../../fs-duct/src/valve_port.rs"]
mod valve_port;

pub mod body;
mod description;
#[cfg(feature = "intake")]
pub mod intake;
pub mod stream;
pub use body::{Body, Button, Grip, Orders};
pub use description::Description;

use duct::GasMedium;
use duct::finite_line::{LineNetwork, LineSpec, PortSpec, WallMode};
use duct::flap_valve::{FlapReading, FlapSetting, FlapSpec, FlapValve};
use std::ops::Range;
use turbulence_noise::{ConstrictionNoise, ConstrictionNoiseCard};

/// Output frames per second.
pub const SAMPLE_RATE: usize = 48_000;

/// A side loop and the drilled piston that puts it into the path.
#[derive(Clone, Debug)]
pub struct Diverter {
    /// What the description calls the loop.
    pub name: String,
    /// The loop, entrance to exit.
    pub loop_line: LineSpec,
    /// Radius of the holes in piston and casing `[m]`.
    pub hole_radius_m: f64,
    /// Travel from the straight passage to the loop `[m]`.
    pub stroke_m: f64,
    /// Length of the gas that crosses from casing to piston as one lump
    /// where their holes meet `[m]`, at least one cell.
    pub passage_m: f64,
    /// Length of a passage through the piston `[m]`. Gas crosses the skin of
    /// the piston at both ends of it: twice on the straight way, four times
    /// through the loop. Lumped into one hole, a passage has too little
    /// inertia for its loss, and a piston that shuts on a tone knocks.
    pub bore_m: f64,
}

/// Passage between the reservoir and the valve.
#[derive(Clone, Debug)]
pub struct Supply {
    /// The passage, reservoir end first.
    pub passage: LineSpec,
    /// Length of the constriction at the reservoir end `[m]`.
    pub inlet_length_m: f64,
    /// Largest area of that constriction `[m^2]`.
    pub inlet_area_m2: f64,
    /// Volume between the last constriction and the flaps `[m^3]`.
    pub pocket_m3: f64,
    /// Largest area of the last constriction `[m^2]`.
    pub gate_area_m2: f64,
    /// Its length `[m]`.
    pub gate_length_m: f64,
}

/// Everything that is fixed while the device runs.
#[derive(Clone, Debug)]
pub struct Device {
    /// Steps per output frame.
    pub substeps: usize,
    /// Cell length over the distance sound travels in one step.
    pub headroom: f64,
    /// Supply passage.
    pub supply: Supply,
    /// Geometry of the flaps.
    pub flaps: FlapSpec,
    /// Seed of the turbulence in the jet behind the flaps, or none for a
    /// jet that breaks up in silence.
    pub turbulence_seed: Option<u64>,
    /// Ducts from the valve to the open end.
    pub chain: Vec<LineSpec>,
    /// `diverters[i]` sits between `chain[i]` and `chain[i + 1]`.
    pub diverters: Vec<Diverter>,
    /// Buttons on the pistons, where a hand works them.
    pub button: Option<Button>,
    /// Axial slide and optional hand working it, instead of diverters.
    pub slide: Option<Slide>,
    /// How the person grasps a slide.
    pub grip: Option<Grip>,
    /// Independent open draw path for the sound of refilling the reservoir.
    #[cfg(feature = "intake")]
    pub intake: Option<intake::Profile>,
    /// Air outside.
    pub exterior: GasMedium,
    /// Wall motion coupled to the last duct of the chain, with node
    /// positions given along that duct `[m]`.
    pub walls: Vec<WallMode>,
}

/// A translating part lengthens the gas path by a multiple of its travel.
#[derive(Clone, Copy, Debug)]
pub struct Slide {
    /// Limits of the uniform stretch along the closed duct [m].
    pub span_m: [f64; 2],
    /// Length gained per metre travelled.
    pub ratio: f64,
    /// Limit of travel [m].
    pub stroke_m: f64,
    /// Moving load [kg] and guide friction [N s/m].
    pub mass_kg: f64,
    pub drag_n_s_m: f64,
}

impl Slide {
    fn valid(&self) -> bool {
        let [a, b] = self.span_m;
        0.0 < a
            && a < b
            && b.is_finite()
            && self.ratio > 0.0
            && self.stroke_m > 0.0
            && (self.ratio * self.stroke_m + b).is_finite()
            && self.mass_kg > 0.0
            && self.mass_kg.is_finite()
            && self.drag_n_s_m >= 0.0
            && self.drag_n_s_m.is_finite()
    }
}

/// Controls at one instant.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Drive {
    /// Reservoir pressure above the room `[Pa]`.
    pub reservoir_pa: f64,
    /// Open area of the reservoir constriction `[m^2]`.
    pub inlet_m2: f64,
    /// Open area of the gate just before the flaps `[m^2]`.
    pub gate_m2: f64,
    /// Moving mass of the flaps `[kg]`.
    pub mass_kg: f64,
    /// Stiffness of the flaps `[N/m]`.
    pub stiffness_n_m: f64,
    /// Rest position of a flap edge `[m]`.
    pub rest_m: [f64; 2],
    /// Piston travel, 0 straight through, 1 through the loop. For an
    /// axial slide the first value is instead its displacement [m].
    pub pistons: [f64; 4],
}

impl Drive {
    /// Number of values in [`Self::from_values`].
    pub const LEN: usize = 11;

    /// Controls in the order of the fields.
    #[must_use]
    pub fn from_values(v: &[f64; Self::LEN]) -> Self {
        Self {
            reservoir_pa: v[0],
            inlet_m2: v[1],
            gate_m2: v[2],
            mass_kg: v[3],
            stiffness_n_m: v[4],
            rest_m: [v[5], v[6]],
            pistons: [v[7], v[8], v[9], v[10]],
        }
    }

    /// The fields in order.
    #[must_use]
    pub fn values(&self) -> [f64; Self::LEN] {
        let ([x, y], [a, b, c, d]) = (self.rest_m, self.pistons);
        [
            self.reservoir_pa,
            self.inlet_m2,
            self.gate_m2,
            self.mass_kg,
            self.stiffness_n_m,
            x,
            y,
            a,
            b,
            c,
            d,
        ]
    }
}

/// One output frame.
#[derive(Clone, Copy, Debug, Default)]
pub struct Frame {
    /// Outward flow of the open end, band limited `[m^3/s]`.
    pub outlet_m3_s: f64,
    /// Twice the flow of the wave that reaches the open end from inside,
    /// band limited `[m^3/s]`.
    pub arriving_m3_s: f64,
    /// Pressure just behind the flaps `[Pa]`.
    pub inlet_pa: f64,
    /// Pressure just before the flaps `[Pa]`.
    pub pocket_pa: f64,
    /// Mean flow out of the reservoir `[m^3/s]`.
    pub supply_m3_s: f64,
    /// Flap edge along and across the stream `[m]`.
    pub edge_m: [f64; 2],
    /// Flows and forces of the last step.
    pub flaps: FlapReading,
}

// Windowed sinc, cut at 0.45 of the output rate. The steps in between
// carry shocks far above the audio band that must not fold back.
struct Decimator {
    taps: Vec<f64>,
    line: Vec<f64>,
    at: usize,
}

impl Decimator {
    fn new(factor: usize) -> Self {
        let half = 16 * factor;
        let mut taps: Vec<f64> = (0..=2 * half)
            .map(|i| {
                let t = i as f64 - half as f64;
                let x = std::f64::consts::PI * t * 0.9 / factor as f64;
                let sinc = if t == 0.0 { 1.0 } else { x.sin() / x };
                let u = std::f64::consts::PI * i as f64 / half as f64;
                sinc * (0.358_75 - 0.488_29 * u.cos() + 0.141_28 * (2.0 * u).cos()
                    - 0.011_68 * (3.0 * u).cos())
            })
            .collect();
        let sum: f64 = taps.iter().sum();
        taps.iter_mut().for_each(|t| *t /= sum);
        Self {
            line: vec![0.0; 2 * taps.len()],
            taps,
            at: 0,
        }
    }

    fn push(&mut self, x: f64) {
        let n = self.taps.len();
        self.at = if self.at == 0 { n - 1 } else { self.at - 1 };
        self.line[self.at] = x;
        self.line[self.at + n] = x;
    }

    fn read(&self) -> f64 {
        let n = self.taps.len();
        self.line[self.at..self.at + n]
            .iter()
            .zip(&self.taps)
            .map(|(a, b)| a * b)
            .sum()
    }
}

struct Piston {
    straight: [usize; 2],
    loop_ports: [usize; 4],
    hole_radius_m: f64,
    stroke_m: f64,
}

// A shut loop whose waves have sunk below this rests until a piston moves:
// 80 dB under the 5 kPa of a strong wave in the inlet. Looked for once in
// so many frames.
const QUIET_PA: f64 = 0.5;
const SETTLE_FRAMES: u32 = 256;

/// The assembled device and its state.
pub struct Column {
    net: LineNetwork,
    until_settle: u32,
    flaps: FlapValve,
    substeps: usize,
    dt: f64,
    source: usize,
    supply_nodes: Range<usize>,
    pocket: usize,
    inlet_port: usize,
    gate_port: usize,
    chain: Vec<Range<usize>>,
    loops: Vec<Range<usize>>,
    pistons: Vec<Piston>,
    extension: Option<(usize, Slide)>,
    reaction_n: f64,
    outlet: usize,
    drive: Drive,
    decimators: [Decimator; 2],
    viscosity: f64,
    turbulence: Option<ConstrictionNoise>,
    mouth_m2: f64,
    last: FlapReading,
}

impl Column {
    /// Assemble a device at rest.
    ///
    /// # Errors
    /// Says which part of the description cannot be built.
    pub fn new(device: &Device, at: Drive) -> Result<Self, &'static str> {
        if device.chain.len() != device.diverters.len() + 1 || device.diverters.len() > 4 {
            return Err(
                "a chain needs one duct more than it has diverters, and at most four of those",
            );
        }
        if !(1..=16).contains(&device.substeps) {
            return Err("invalid number of substeps");
        }
        let dt = 1.0 / (SAMPLE_RATE * device.substeps) as f64;
        let mut net = LineNetwork::new(dt);
        let s = &device.supply;
        let warm = s.passage.gas[0];
        // The reservoir is a chamber whose pressure the caller holds.
        let source = net.add_chamber(1.0e-3, 0.0, warm);
        let supply_nodes = net.add_line(&s.passage, device.headroom)?;
        let pocket = net.add_chamber(
            s.pocket_m3,
            6.0 * s.pocket_m3.powf(2.0 / 3.0),
            s.passage.gas[1],
        );
        let inlet_port = net.add_port(PortSpec {
            from: source,
            to: supply_nodes.start,
            length_m: s.inlet_length_m,
            area_m2: s.inlet_area_m2,
            duct_area_m2: section(&s.passage, 0).max(1.01 * s.inlet_area_m2),
            contraction: 0.9,
        })?;
        let gate_port = net.add_port(PortSpec {
            from: supply_nodes.end - 1,
            to: pocket,
            length_m: s.gate_length_m,
            area_m2: s.gate_area_m2,
            duct_area_m2: section(&s.passage, 1).max(s.gate_area_m2),
            contraction: 0.7,
        })?;
        let mut chain: Vec<Range<usize>> = Vec::new();
        let mut loops = Vec::new();
        let mut pistons = Vec::new();
        for line in &device.chain {
            chain.push(net.add_line(line, device.headroom)?);
        }
        for (i, d) in device.diverters.iter().enumerate() {
            let around = net.add_line(&d.loop_line, device.headroom)?;
            let area = std::f64::consts::PI * d.hole_radius_m * d.hole_radius_m;
            let cell = device.headroom * device.chain[i].gas[1].sound_speed() * dt;
            let passage = d.passage_m.max(cell);
            // The way through keeps its length on any mesh.
            let tube = LineSpec {
                stations_m: vec![
                    [0.0, d.hole_radius_m],
                    [d.bore_m + d.passage_m - 2.0 * passage, d.hole_radius_m],
                ],
                gas: d.loop_line.gas,
            };
            let through = net.add_line(&tube, device.headroom)?;
            let entry = net.add_line(&tube, device.headroom)?;
            let exit = net.add_line(&tube, device.headroom)?;
            let (a, b) = (chain[i].end - 1, chain[i + 1].start);
            // A duct meets one passage or the other, so its share of the
            // gas between casing and piston is counted once.
            net.enlarge(a, 0.5 * passage * area);
            net.enlarge(b, 0.5 * passage * area);
            for line in [&around, &through, &entry, &exit] {
                net.enlarge(line.start, 0.5 * passage * area);
                net.enlarge(line.end - 1, 0.5 * passage * area);
            }
            let mut join = |from, to| {
                net.add_port(PortSpec {
                    from,
                    to,
                    length_m: passage,
                    area_m2: area,
                    duct_area_m2: area * (1.0 + 1.0e-9),
                    contraction: 0.62,
                })
            };
            pistons.push(Piston {
                straight: [join(a, through.start)?, join(through.end - 1, b)?],
                loop_ports: [
                    join(a, entry.start)?,
                    join(entry.end - 1, around.start)?,
                    join(around.end - 1, exit.start)?,
                    join(exit.end - 1, b)?,
                ],
                hole_radius_m: d.hole_radius_m,
                stroke_m: d.stroke_m,
            });
            loops.push(around);
        }
        let last = chain.last().ok_or("empty chain")?.clone();
        let end = device.chain[chain.len() - 1]
            .stations_m
            .last()
            .ok_or("empty duct")?[1];
        let outlet = net.add_open_end(last.end - 1, end, device.exterior);
        let length = device.chain[chain.len() - 1].length_m();
        let extension = if let Some(slide) = device.slide {
            let [a, b] = slide.span_m;
            if !slide.valid() || b >= length || !pistons.is_empty() || device.button.is_some() {
                return Err("a slide needs a positive stroke inside one unbroken line");
            }
            let dx = length / (last.len() - 1) as f64;
            let lo = (a / dx).ceil() as usize;
            let hi = (b / dx).floor() as usize;
            if hi <= lo {
                return Err("sliding section shorter than a cell");
            }
            let initial = at.pistons[0].clamp(0.0, slide.stroke_m);
            let id =
                net.add_extension(last.start + lo..last.start + hi + 1, initial * slide.ratio)?;
            Some((id, slide))
        } else {
            None
        };
        for wall in &device.walls {
            let mut wall = wall.clone();
            // Spread each sample of the shape over the nodes of the mesh.
            let cells = last.len() - 1;
            let dx = length / cells as f64;
            let shape = std::mem::take(&mut wall.swept_m2);
            let pitch = length / shape.len().max(1) as f64;
            for (i, a) in shape {
                // A mode local to the last few centimetres of a long
                // pipe has no pressure or flow port upstream of its foot.
                if a == 0.0 {
                    continue;
                }
                let x = (i as f64 + 0.5) * pitch / dx;
                let k = (x.floor() as usize).min(cells - 1);
                let f = x - k as f64;
                wall.swept_m2.push((last.start + k, a * (1.0 - f)));
                wall.swept_m2.push((last.start + k + 1, a * f));
            }
            net.add_wall_mode(wall);
        }
        let flaps = FlapValve::new(
            device.flaps,
            FlapSetting {
                mass_kg: at.mass_kg,
                stiffness_n_m: at.stiffness_n_m,
                rest_m: at.rest_m,
            },
        )?;
        // The duct the jet opens into sets how much of its noise it hears.
        let mouth_m2 = section(&device.chain[0], 0);
        let turbulence = match device.turbulence_seed {
            Some(seed) => Some(ConstrictionNoise::new_fricative(
                ConstrictionNoiseCard {
                    seed,
                    duct_radius_m: (mouth_m2 / std::f64::consts::PI).sqrt(),
                },
                dt,
            )?),
            None => None,
        };
        Ok(Self {
            net,
            until_settle: SETTLE_FRAMES,
            flaps,
            substeps: device.substeps,
            dt,
            source,
            supply_nodes,
            pocket,
            inlet_port,
            gate_port,
            chain,
            loops,
            pistons,
            extension,
            reaction_n: 0.0,
            outlet,
            drive: at,
            decimators: std::array::from_fn(|_| Decimator::new(device.substeps)),
            viscosity: warm.kinematic_viscosity,
            turbulence,
            mouth_m2,
            last: FlapReading::default(),
        })
    }

    /// Use the tangent of the gas law at rest, for a paired comparison.
    pub fn set_finite_amplitude(&mut self, on: bool) {
        self.net.set_finite_amplitude(on);
    }

    /// Advance one output frame while the controls move linearly from where
    /// they were to `next`.
    pub fn frame(&mut self, next: Drive) -> Frame {
        let from = self.drive;
        let mut out = Frame::default();
        self.reaction_n = 0.0;
        for k in 0..self.substeps {
            let t = (k as f64 + 0.5) / self.substeps as f64;
            let mix = |a: f64, b: f64| a + t * (b - a);
            self.net
                .set_port_area(self.inlet_port, mix(from.inlet_m2, next.inlet_m2));
            self.net
                .set_port_area(self.gate_port, mix(from.gate_m2, next.gate_m2));
            for (i, p) in self.pistons.iter().enumerate() {
                let u = mix(from.pistons[i], next.pistons[i]).clamp(0.0, 1.0);
                let open =
                    |offset: f64| valve_port::circular_lens_overlap_area(p.hole_radius_m, offset);
                let through = open(u * p.stroke_m);
                for port in p.straight {
                    self.net.set_port_area(port, through);
                }
                let around = open((1.0 - u) * p.stroke_m);
                for port in p.loop_ports {
                    self.net.set_port_area(port, around);
                }
            }
            self.net
                .hold(self.source, mix(from.reservoir_pa, next.reservoir_pa));
            self.net.begin();
            if let Some((id, s)) = self.extension {
                let x = mix(from.pistons[0], next.pistons[0]).clamp(0.0, s.stroke_m);
                let force = self.net.extend(id, s.ratio * x).unwrap_or(f64::NAN);
                self.reaction_n += s.ratio * force / self.substeps as f64;
            }
            let inlet = self.chain[0].start;
            let at = FlapSetting {
                mass_kg: mix(from.mass_kg, next.mass_kg),
                stiffness_n_m: mix(from.stiffness_n_m, next.stiffness_n_m),
                rest_m: [
                    mix(from.rest_m[0], next.rest_m[0]),
                    mix(from.rest_m[1], next.rest_m[1]),
                ],
            };
            let density = self.net.density(self.pocket);
            let (jet, slit) = (self.flaps.jet_m3_s(), self.flaps.jet_area_m2());
            let mouth = self.mouth_m2;
            let unsteady = self.turbulence.as_mut().map_or(0.0, |noise| {
                noise.record(jet);
                noise.pressure_pa_stevens_scaled(jet, slit, mouth)
            });
            let r = self.flaps.step(
                self.dt,
                &at,
                density,
                self.viscosity,
                self.net.load(self.pocket),
                self.net.load(inlet),
                unsteady,
            );
            let flow = r.jet_m3_s + r.swept_m3_s;
            self.net.inject(self.pocket, -flow);
            self.net.inject(inlet, flow);
            self.net.finish();
            self.decimators[0].push(self.net.outlet_flow(self.outlet));
            self.decimators[1].push(self.net.outlet_wave(self.outlet));
            out.supply_m3_s += self.net.port_flow(self.inlet_port) / self.substeps as f64;
            self.last = r;
        }
        self.drive = next;
        self.until_settle -= 1;
        if self.until_settle == 0 {
            self.until_settle = SETTLE_FRAMES;
            self.net.settle(QUIET_PA);
        }
        out.outlet_m3_s = self.decimators[0].read();
        out.arriving_m3_s = self.decimators[1].read();
        out.inlet_pa = self.net.pressures()[self.chain[0].start];
        out.pocket_pa = self.net.pressures()[self.pocket];
        out.edge_m = self.flaps.position_m;
        out.flaps = self.last;
        out
    }

    /// Controls at the end of the last frame.
    #[must_use]
    pub fn drive(&self) -> Drive {
        self.drive
    }

    /// Mean axial pressure force at the handle over the last frame [N].
    #[must_use]
    pub fn reaction_n(&self) -> f64 {
        self.reaction_n
    }

    /// The duct network, for probes.
    #[must_use]
    pub fn network(&self) -> &LineNetwork {
        &self.net
    }

    /// Nodes of the chain, valve end first.
    #[must_use]
    pub fn chain_nodes(&self) -> &[Range<usize>] {
        &self.chain
    }

    /// Nodes of the side loops.
    #[must_use]
    pub fn loop_nodes(&self) -> &[Range<usize>] {
        &self.loops
    }

    /// Nodes of the supply passage.
    #[must_use]
    pub fn supply_nodes(&self) -> Range<usize> {
        self.supply_nodes.clone()
    }
}

fn section(line: &LineSpec, end: usize) -> f64 {
    let r = if end == 0 {
        line.stations_m[0][1]
    } else {
        line.stations_m[line.stations_m.len() - 1][1]
    };
    std::f64::consts::PI * r * r
}
