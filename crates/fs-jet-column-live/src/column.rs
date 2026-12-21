// Shared by the offline Cargo script and the browser binding.
// Only the caller supplies files, a player clock and a receiver.
#[allow(dead_code)]
#[path = "../../fs-duct/src/live_duct.rs"]
pub mod duct;
#[allow(dead_code)]
#[path = "../../fs-couple/src/turbulence_noise.rs"]
mod noise;
#[allow(dead_code)]
#[path = "../../fs-couple/src/flue_loop/auvray_jet.rs"]
mod transfer;
use duct::*;
use noise::{ButterworthBandGaussian, FLUE_JET_NOISE_KERNEL};
use std::f64::consts::PI;
use transfer::{AuvrayJet, AuvraySpec};

const RATE: usize = 48000;
const HISTORY: usize = 4096;

/// A constriction backed by an incident flow wave and anechoic line.
/// The steady pressure drop determines the shear-layer load. Both the
/// fluctuation and its mean flow feed the implicit duct boundary.
pub struct SuctionBoundary {
    area_m2: f64,
    throat_m2: f64,
    resistance: f64,
    impedance: f64,
    turbulence: noise::ConstrictionNoise,
}

impl SuctionBoundary {
    pub fn new(
        gas: GasMedium,
        area_m2: f64,
        throat_m2: f64,
        dt_s: f64,
        seed: u64,
    ) -> Result<Self, &'static str> {
        if ![gas.density, gas.bulk_modulus, area_m2, throat_m2, dt_s]
            .iter()
            .all(|x| x.is_finite() && *x > 0.)
            || throat_m2 > area_m2
        {
            return Err("invalid restriction, gas or timestep");
        }
        Ok(Self {
            area_m2,
            throat_m2,
            resistance: 0.5 * gas.density / throat_m2.powi(2),
            impedance: gas.density * gas.sound_speed() / throat_m2,
            turbulence: noise::ConstrictionNoise::new_fricative(
                noise::ConstrictionNoiseCard {
                    seed,
                    duct_radius_m: (area_m2 / PI).sqrt(),
                },
                dt_s,
            )?,
        })
    }

    /// Draw from a branched duct. A positive suction is a pressure drop
    /// across the restriction. The continuing line damps residual motion
    /// when the imposed mean flow returns to zero.
    pub fn draw(
        &mut self,
        duct: &mut BranchedDuct,
        openings: &[f64],
        suction_pa: f64,
    ) -> Result<f64, &'static str> {
        if !suction_pa.is_finite()
            || suction_pa < 0.
            || openings.iter().any(|x| !(0.0..=1.).contains(x))
        {
            return Err("invalid suction or opening fraction");
        }
        let mean = (suction_pa / self.resistance).sqrt();
        let drive = if suction_pa > 0. {
            self.turbulence
                .pressure_pa_stevens_scaled(mean, self.throat_m2, self.area_m2)
        } else {
            0.
        };
        self.turbulence.record(mean);
        let pressure = duct.step(openings, |free, z| {
            solve_quadratic_flow(
                free + suction_pa + self.impedance * mean + drive,
                z + self.impedance,
                self.resistance,
            )
        });
        if !pressure.is_finite() || !duct.end_flow().is_finite() {
            return Err("invalid suction response");
        }
        Ok(duct.end_flow())
    }
}

/// An extraction hose, aspirator or vacuum inlet ending in a flange.
/// Profile samples are nodal areas from the restriction to the open end.
pub struct SuctionLine {
    duct: BranchedDuct,
    port: SuctionBoundary,
    undisturbed: bool,
}

impl SuctionLine {
    pub fn new(
        air: GasMedium,
        length_m: f64,
        throat_m2: f64,
        areas_m2: &[f64],
        dt: f64,
        seed: u64,
    ) -> Result<Self, &'static str> {
        if areas_m2.len() < 3
            || areas_m2.iter().any(|&a| !a.is_finite() || a <= 0.)
            || !length_m.is_finite()
            || !air.kinematic_viscosity.is_finite()
            || air.kinematic_viscosity <= 0.
            || !air.prandtl.is_finite()
            || air.prandtl <= 0.
            || !air.gamma.is_finite()
            || air.gamma <= 1.
        {
            return Err("invalid suction line profile");
        }
        let cells = areas_m2.len() - 1;
        let port = SuctionBoundary::new(air, areas_m2[0], throat_m2, dt, seed)?;
        if air.sound_speed() * dt * cells as f64 >= length_m {
            return Err("unresolved suction line");
        }
        let duct = BranchedDuct::new(
            &BranchedDuctSpec {
                length_m,
                cells,
                node_areas_m2: areas_m2.to_vec(),
                gas_inlet: air,
                gas_outlet: air,
                gas_exterior: air,
                side_ports: vec![],
                corrected_branches: false,
                upstream_stub: None,
                termination: TerminationKind::Flanged,
            },
            dt,
        );
        Ok(Self {
            duct,
            port,
            undisturbed: true,
        })
    }

    /// Interpolate a pair of suction knots in Pa at four steps per
    /// sample. Return mean outward flow in m³/s at the open end.
    pub fn interval(&mut self, pa: [f64; 2], out: &mut [f64]) -> Result<(), &'static str> {
        if out.is_empty() || pa.iter().any(|&p| !p.is_finite() || p < 0.) {
            return Err("invalid suction interval");
        }
        // Zero is an exact fixed point until first drive. No eddies
        // are drawn at zero mean flow. Once the pressure has moved,
        // propagate the outgoing wave even on zero-pressure intervals.
        if self.undisturbed && pa == [0.; 2] {
            out.fill(0.);
            return Ok(());
        }
        self.undisturbed = false;
        let steps = 4. * out.len() as f64;
        for (i, q) in out.iter_mut().enumerate() {
            let mut flux = 0.;
            for j in 0..4 {
                let p = pa[0] + (pa[1] - pa[0]) * (4 * i + j) as f64 / steps;
                flux += self.port.draw(&mut self.duct, &[], p)?;
            }
            *q = flux / 4.;
        }
        Ok(())
    }
}

// Characteristics on a moving span. In the coordinate s = x / W assume
// the mean stretch of the jet follows the lips. Then ds/dt = gamma U/W.
// Retard by travelled distance, never (current length / current speed)
// ticks into the past. In particular a slowing jet cannot replay a tongue
// attack backwards. Keep the clock independent of the observation windows.
struct Flight {
    path: [f64; HISTORY],
    now: f64,
    count: usize,
}

impl Flight {
    fn stream(&self, pos: usize, history: &[f64; HISTORY], s: f64) -> f64 {
        if self.count == 0 {
            return 0.;
        }
        // Walk the retained path just once from shortest to longest
        // delay. Each ray sees the same midpoint quadrature as the
        // fixed-speed control. Values newer than one tick are held.
        let mut age = 1;
        let mut right = (pos + HISTORY - 1) % HISTORY;
        let mut total = 0.;
        for i in (0..12).rev() {
            let target = self.now - s / (0.3 + 0.2 * (i as f64 + 0.5) / 12.);
            while self.path[right] > target {
                if age == self.count {
                    // No incident wave has arrived on this or slower rays.
                    return total / 12.;
                }
                age += 1;
                right = (right + HISTORY - 1) % HISTORY;
            }
            let mut v = history[right];
            if age > 1 {
                let next = (right + 1) % HISTORY;
                let frac = (target - self.path[right]) / (self.path[next] - self.path[right]);
                v += frac * (history[next] - v);
            }
            total += v;
        }
        total / 12.
    }

    fn advance(&mut self, pos: usize, distance: f64) {
        if distance == 0. {
            // A closed tongue breaks the jet, but not the sounding bore.
            self.count = 0;
            self.now = 0.;
            return;
        }
        self.path[pos] = self.now;
        self.count = (self.count + 1).min(HISTORY);
        self.now += distance;
    }
}

/// Span-averaged transverse velocity at a slot exit, as in a ventilation
/// grille, an air knife or a narrow leak feeding a cavity. A plane-jet
/// experiment (Deo, Mi & Nathan, 2008, Fig. 3b) finds about 1% *axial*
/// intensity on the centreline near the exit. Isotropy and a correlation
/// length of one slot height are hypotheses. Span averaging reduces
/// variance by the number of independent patches, not its square.
pub struct InletEddies {
    stream: fs_rand::Stream,
    fluctuation: f64,
}

impl InletEddies {
    /// The nozzle and the downstream obstacle have separate streams.
    pub fn new(seed: u64) -> Self {
        Self {
            stream: fs_rand::StreamKey {
                seed,
                kernel: 0x73686561,
                tile: 0,
            }
            .stream(),
            fluctuation: 0.,
        }
    }

    /// One substep in seconds. Pass a nonnegative speed (m/s), positive
    /// height and span (m) and kinematic viscosity (m²/s). Returns m/s.
    pub fn velocity(&mut self, u: f64, h: f64, span: f64, nu: f64, dt: f64) -> f64 {
        let draw = self.stream.next_normal();
        if u == 0. {
            self.fluctuation = 0.;
            return 0.;
        }
        // Exact OU transition over the distance travelled in slot
        // heights. A changed speed cannot amplify retained randomness.
        let memory = (-0.4 * u * dt / h).exp();
        self.fluctuation = memory * self.fluctuation + (1. - memory * memory).sqrt() * draw;
        // Assume a linear transition between the low-Re cut-off of the
        // jet-noise model and the lowest Re in the plane-jet experiment.
        let fraction = ((u * h / nu - 700.) / 800.).clamp(0., 1.);
        0.01 * u * fraction * (h / span).min(1.).sqrt() * self.fluctuation
    }
}

struct Mouth {
    port: JetAperture,
    flow: f64,
    cut: f64,
    rim: RadiationRim,
    noise: ButterworthBandGaussian,
    obstacle: Option<noise::ConstrictionNoise>,
    impact: Option<f64>,
    footprint: bool,
    inlet_eddies: Option<InletEddies>,
    past: [f64; HISTORY],
    flight: Option<Box<Flight>>,
    pos: usize,
    spread: bool,
    strip: bool,
    exposed_source: bool,
    finite_angle: bool,
    vena: bool,
    momentum_area: Option<f64>,
    image: Option<GasMedium>,
    baffle: bool,
    work: [f64; 5],
    centres: [f64; 13],
}

impl Mouth {
    // Aperture velocity, positive outwards. Auvray's delayed dipole drives
    // the aperture mass. Use the *same* midpoint flux for the duct, radiation
    // load and delayed velocity. No state changes ownership at a key change.
    fn step(
        &mut self,
        free: f64,
        z: f64,
        gas: GasMedium,
        dt: f64,
        jet: &AuvrayJet,
        drive: [f64; 5],
        observe: bool,
    ) -> [f64; 4] {
        let [p, w, h, span, offset] = drive;
        let throat = self.port.area_m2;
        let depth = self.port.depth_m;
        let rho = gas.density;
        let speed = (2.0 * p / rho).sqrt();
        let travel = jet.transit_s(speed) / dt;
        let sample = |delay: f64| {
            // pos is the next write slot. For a flight shorter than a
            // substep, hold the last completed sample instead of blending
            // it with the velocity from one entire ring ago.
            if delay < 1.0 {
                self.past[(self.pos + HISTORY - 1) % HISTORY]
            } else if delay < (HISTORY - 1) as f64 {
                let i = (self.pos + HISTORY - delay.floor() as usize) % HISTORY;
                let prev = self.past[(i + HISTORY - 1) % HISTORY];
                self.past[i] + delay.fract() * (prev - self.past[i])
            } else {
                0.0
            }
        };
        // Sensitivity to a finite spread of convection speeds. Midpoint
        // quadrature over de la Cuadra's two limiting channel classes.
        // The distribution inside these bounds is an assumption.
        let transverse = |s: f64| {
            if let Some(flight) = &self.flight {
                return flight.stream(self.pos, &self.past, s);
            }
            let travel = s * travel;
            if self.spread {
                (0..12)
                    .map(|i| sample(travel * 0.4 / (0.3 + 0.2 * (i as f64 + 0.5) / 12.0)))
                    .sum::<f64>()
                    / 12.0
            } else {
                sample(travel)
            }
        };
        let velocity = transverse(1.);
        // The linear receptivity uses the small-angle slope v/U. A finite
        // parcel heading has transverse direction cosine v/|(U,v)| instead.
        // Keep the measured small-signal coefficient and zero at rest.
        let incident = if self.finite_angle && speed > 0. {
            speed.hypot(velocity)
        } else {
            speed
        };
        let eta = jet.receptivity_s(incident) * velocity;
        if observe {
            // Sample along the jet with the same history, transport and
            // growth law, before inserting the latest mouth velocity.
            // At the exit use the last known velocity, never ring slot pos.
            for (j, centre) in self.centres[..12].iter_mut().enumerate() {
                let s = j as f64 / 12.;
                *centre = if speed == 0. {
                    0.
                } else {
                    let v = if j == 0 { sample(1.) } else { transverse(s) };
                    let incident = if self.finite_angle {
                        speed.hypot(v)
                    } else {
                        speed
                    };
                    h * jet.growth().powf(s) * v / incident
                };
            }
            self.centres[12] = eta;
        }
        let b = jet.half_width_m();
        let v = ((eta - offset) / b).tanh();
        let cut = b * span * speed * (1.0 + v);
        let strip_area = throat.min(self.port.width_m * w);
        let source_area = if self.exposed_source {
            strip_area
        } else {
            w * span
        };
        let volume = rho * jet.source_length_m() * (cut - self.cut) / (source_area * dt);
        // Thwaites & Fletcher (1983) eq. 1. Use the Bickley momentum
        // integral, subtracting the quiescent flux at the *current* aim.
        // Integral of sech^4(u) du = tanh(u) - tanh(u)^3/3.
        let momentum = self.momentum_area.map_or(0., |area| {
            let integral = |y: f64| {
                let v = ((y - offset) / b).tanh();
                v - v.powi(3) / 3.
            };
            rho * speed.powi(2) * b * span * (integral(eta) - integral(0.)) / area
        });
        let dipole = volume + momentum;
        self.cut = cut;
        // The obstacle sees a strip of the Bickley jet centred on the
        // knife. Integrating sech² between d−1 and d+1 and dividing by
        // two gives tanh(1) (1−v²)/(1−tanh²(1) v²), v = tanh(d).
        // The smaller experiments use the point speed or the full jet.
        let turbulence = if let Some(bank) = &mut self.obstacle {
            let area = 2. * b * span;
            let speed = if self.footprint {
                let a = 1_f64.tanh();
                speed * a * (1. - v * v) / (1. - a * a * v * v)
            } else if self.impact.is_some() {
                speed * (1. - v.powi(2))
            } else {
                speed
            };
            let flux = speed * area;
            let source = bank.pressure_pa_stevens_scaled(flux, area, self.impact.unwrap_or(throat));
            bank.record(flux);
            source
        } else if speed * h / gas.kinematic_viscosity >= 700.0 {
            1.3e-3 * p * self.noise.step(0.045 * speed / h, 0.115 * speed / h, dt)
        } else {
            self.noise.skip();
            0.0
        };
        let mass = 2.0 * rho * depth / (throat * dt);
        if let Some(ext) = self.image {
            // Quasi-static, baffled equal-area piston (8r/3pi), plus
            // its low-ka image across the adjacent reflecting plane.
            // Carry the inertive flow through the change of coverage.
            let r = (strip_area / PI).sqrt();
            let (end, coeff) = if self.baffle {
                (
                    8. * r / (3. * PI) + strip_area / (2. * PI * (w + 2. * self.port.setback_m)),
                    1.,
                )
            } else {
                (0.42 * strip_area.sqrt(), 0.45)
            };
            let old_flow = self.rim.flow;
            self.rim = RadiationRim::new(r, end, coeff, ext, dt);
            self.rim.flow = old_flow;
        }
        let rim = self.rim.step_impedance();
        // Lip coverage does not shrink the riser, but it constricts the
        // vena contracta. Charge the loss on the same area the jet senses.
        let opening = if self.vena { strip_area } else { throat };
        let separation = 0.5 * rho / (self.port.contraction * opening).powi(2);
        let q = solve_quadratic_flow(
            free + dipole + turbulence + mass * self.flow + rim * self.rim.flow,
            mass + z + rim,
            separation,
        );
        // Multiply the midpoint port balance by displaced volume. Positive
        // duct work leaves the pipe. This local balance excludes jet supply
        // formation and the duct interior, and is not a whole-system audit.
        for (total, pressure) in self.work.iter_mut().zip([
            free - z * q,
            dipole + turbulence,
            mass * (q - self.flow),
            rim * (q - self.rim.flow),
            separation * q.abs() * q,
        ]) {
            *total += pressure * q * dt;
        }
        self.flow = 2.0 * q - self.flow;
        self.rim.flow += self.rim.mass_step * rim * (q - self.rim.flow);
        // Flow at the jet exits through the uncovered part of the window.
        // Approximate that strip by the projected front width times reach.
        self.past[self.pos] = q / if self.strip { strip_area } else { throat };
        if let Some(eddies) = &mut self.inlet_eddies {
            self.past[self.pos] += eddies.velocity(speed, h, span, gas.kinematic_viscosity, dt);
        }
        if let Some(flight) = &mut self.flight {
            flight.advance(self.pos, dt * speed / w);
        }
        self.pos = (self.pos + 1) % HISTORY;
        [q, eta, dipole, turbulence]
    }
}

/// A moving planar jet driving a duct through a radiating aperture.
/// The gas, profile, compliant wall, valves and free jet evolve without
/// a receiver. The same boundary can exhaust into a test plenum or a pipe.
pub struct JetColumn {
    geometry: BranchedDuctSpec,
    bore: BranchedDuct,
    mouth: Mouth,
    law: AuvraySpec,
    sub: usize,
    dt: f64,
}

/// Physical dimensions of an edge aperture. The edge strip can only
/// expose the smaller of the throat area and the projected open strip.
#[derive(Clone, Copy)]
pub struct JetAperture {
    pub area_m2: f64,
    pub depth_m: f64,
    pub width_m: f64,
    pub setback_m: f64,
    pub contraction: f64,
}

/// Independent of microphone, key layout and the 48 kHz packet adapter.
pub struct ColumnSpec {
    pub duct: BranchedDuctSpec,
    pub sheet: Option<ElasticSheet>,
    pub aperture: JetAperture,
    pub rate_hz: usize,
    pub substeps: usize,
    pub seed: u64,
}

/// Supply and free-jet geometry at a single instant, in SI units.
#[derive(Clone, Copy)]
pub struct SlotDrive {
    pub pressure_pa: f64,
    pub flight_m: f64,
    pub height_m: f64,
    pub width_m: f64,
    pub offset_m: f64,
}

impl JetColumn {
    /// A moving sheet of gas over a sharp aperture feeding an arbitrary
    /// supported axial duct. The optional wall and gas move together.
    pub fn assemble(spec: ColumnSpec) -> Result<Self, &'static str> {
        assemble(spec, "transport")
    }

    /// Construct from the flat geometry interchange. The first three
    /// entries give the spatial cells, steps per sample and valve count.
    pub fn new(spec: &[f64], sheet: Option<&[f64]>) -> Result<Self, &'static str> {
        column(spec, sheet, "transport")
    }

    /// Read a legacy geometry and one named experimental closure.
    pub fn experiment(
        spec: &[f64],
        sheet: Option<&[f64]>,
        closure: &str,
    ) -> Result<Self, &'static str> {
        column(spec, sheet, closure)
    }

    pub fn geometry(&self) -> &BranchedDuctSpec {
        &self.geometry
    }

    pub fn duct(&self) -> &BranchedDuct {
        &self.bore
    }

    pub fn substeps(&self) -> usize {
        self.sub
    }

    pub fn step_seconds(&self) -> f64 {
        self.dt
    }

    /// Last observed sheet centreline offsets in metres.
    pub fn profile_m(&self) -> [f64; 13] {
        self.mouth.centres
    }

    /// Opening and end followed by the side branches, in input order.
    pub fn outlets_m(&self) -> Vec<[f64; 3]> {
        let mut sites = vec![[0.; 3], [self.geometry.length_m, 0., 0.]];
        sites.extend(self.geometry.side_ports.iter().map(|p| [p.x_m, 0., 0.]));
        sites
    }

    /// Mean outward volume flow through each boundary over one output interval.
    /// The observer can request the last convected jet profile without
    /// affecting any flow. No allocations occur on the step path.
    pub fn advance(
        &mut self,
        inlet: SlotDrive,
        openings: &[f64],
        flow_m3_s: &mut [f64],
        observe: bool,
    ) -> Result<(), &'static str> {
        self.advance_frame(inlet, openings, flow_m3_s, observe, false, |_, _, _, _| {
            Ok(())
        })
    }

    /// Sample each completed mechanical state. The observer receives the
    /// substep index, duct, last profile, and aperture flow (m³/s), jet tip
    /// (m), dipole pressure and turbulent pressure (Pa). Enable observation
    /// for a fresh profile on the final tick, or every tick if requested.
    /// An observer error stops after the current substep, invalidating the
    /// incomplete frame. The observer cannot drive either constituent.
    pub fn advance_frame<E: From<&'static str>>(
        &mut self,
        inlet: SlotDrive,
        openings: &[f64],
        flow_m3_s: &mut [f64],
        observe: bool,
        every_tick: bool,
        mut probe: impl FnMut(usize, &BranchedDuct, &[f64; 13], [f64; 4]) -> Result<(), E>,
    ) -> Result<(), E> {
        let drive = [
            inlet.pressure_pa,
            inlet.flight_m,
            inlet.height_m,
            inlet.width_m,
            inlet.offset_m,
        ];
        if openings.len() != self.geometry.side_ports.len()
            || flow_m3_s.len() != openings.len() + 2
            || openings.iter().any(|v| !(0.0..=1.).contains(v))
            || !drive.iter().all(|v| v.is_finite())
            || inlet.pressure_pa < 0.
            || inlet.width_m <= 0.
        {
            return Err("invalid inlet, vent fractions or outlet count".into());
        }
        let jet = AuvrayJet::new(self.law.clone(), inlet.height_m, inlet.flight_m)?;
        flow_m3_s.fill(0.);
        for tick in 0..self.sub {
            let mut signal = [0.; 4];
            self.bore.step(openings, |p, z| {
                signal = self.mouth.step(
                    p,
                    z,
                    self.geometry.gas_inlet,
                    self.dt,
                    &jet,
                    drive,
                    observe && (every_tick || tick + 1 == self.sub),
                );
                signal[0]
            });
            probe(tick, &self.bore, &self.mouth.centres, signal)?;
            flow_m3_s[0] += signal[0];
            flow_m3_s[1] += self.bore.end_flow();
            for (j, q) in flow_m3_s[2..].iter_mut().enumerate() {
                *q += self.bore.port_flow(j);
            }
        }
        for q in flow_m3_s {
            *q /= self.sub as f64;
            if !q.is_finite() {
                return Err("nonfinite outlet flow".into());
            }
        }
        Ok(())
    }

    /// Signed work in joules at the duct, jet, inertia, radiation and separation.
    pub fn aperture_work_j(&self) -> [f64; 5] {
        self.mouth.work
    }
}

fn column(spec: &[f64], sheet: Option<&[f64]>, mode: &str) -> Result<JetColumn, &'static str> {
    if spec.len() < 10
        || spec
            .iter()
            .enumerate()
            .any(|(i, v)| !v.is_finite() || *v < 0. || (*v == 0. && i != 2))
        || spec[..3].iter().any(|v| v.fract() != 0.)
    {
        return Err("invalid device geometry");
    }
    let mut fields = spec.iter().copied();
    let mut get = || fields.next().expect("validated device dimensions");
    let cells = get() as usize;
    let sub = get() as usize;
    let count = get() as usize;
    let length = get();
    let stub = get();
    let throat = get();
    let depth = get();
    let gas = GasMedium {
        density: get(),
        bulk_modulus: get(),
        kinematic_viscosity: get(),
        prandtl: 0.71,
        gamma: 1.4,
    };
    let ext = GasMedium {
        density: 1.20410543,
        bulk_modulus: 1.20410543 * 343.233814_f64.powi(2),
        kinematic_viscosity: 1.51e-5,
        prandtl: 0.71,
        gamma: 1.4,
    };
    if !(8..=512).contains(&cells)
        || !(2..=12).contains(&sub)
        || count > 32
        || spec.len() != 11 + cells + 4 * count
    {
        return Err("invalid grid, substep count or branch dimensions");
    }
    let areas: Vec<_> = (0..=cells).map(|_| PI * get().powi(2)).collect();
    let ports: Vec<_> = (0..count)
        .map(|_| SideBranchPortSpec {
            x_m: get(),
            radius_m: get(),
            chimney_m: get(),
            main_radius_m: get(),
            radiation_coeff: 0.38,
        })
        .collect();
    let geometry = BranchedDuctSpec {
        length_m: length,
        cells,
        gas_inlet: gas,
        gas_outlet: gas,
        gas_exterior: ext,
        upstream_stub: Some(StubCavitySpec {
            length_m: stub,
            area_near_m2: areas[0],
            area_far_m2: areas[0],
        }),
        node_areas_m2: areas,
        side_ports: ports,
        corrected_branches: true,
        termination: TerminationKind::Unflanged,
    };
    let sheet = if let Some(values) = sheet {
        let &[density, young, poisson, loss, thickness] = values else {
            return Err("expected density, modulus, Poisson ratio, loss and thickness");
        };
        Some(ElasticSheet {
            density,
            young,
            poisson,
            loss,
            thickness,
        })
    } else {
        None
    };
    // Legacy geometry interchange for the instrument description. The
    // original fixed cut and plate dimensions live only in this adapter.
    assemble(
        ColumnSpec {
            duct: geometry,
            sheet,
            aperture: JetAperture {
                area_m2: throat,
                depth_m: depth,
                width_m: 0.0118488,
                setback_m: 0.0018,
                contraction: 0.6,
            },
            rate_hz: RATE,
            substeps: sub,
            seed: 14,
        },
        mode,
    )
}

fn assemble(spec: ColumnSpec, mode: &str) -> Result<JetColumn, &'static str> {
    let shear = mode == "shear";
    let transport = mode == "transport" || shear;
    let footprint = mode == "footprint" || transport;
    let impact = mode == "impact" || footprint;
    let obstacle = mode == "obstacle" || impact;
    let mode = if obstacle { "lip" } else { mode };
    if !matches!(
        mode,
        "single" | "spread" | "strip" | "source" | "angle" | "vena" | "momentum" | "face" | "lip"
    ) {
        return Err("unknown jet experiment");
    }
    let ColumnSpec {
        duct: geometry,
        sheet,
        aperture: port,
        rate_hz,
        substeps: sub,
        seed,
    } = spec;
    let positive = |x: f64| x.is_finite() && x > 0.;
    let valid_air = |g: GasMedium| {
        [
            g.density,
            g.bulk_modulus,
            g.kinematic_viscosity,
            g.prandtl,
            g.gamma,
        ]
        .into_iter()
        .all(positive)
    };
    let dt = 1.
        / rate_hz
            .checked_mul(sub)
            .ok_or("mechanical clock overflow")? as f64;
    if !(1..=64).contains(&sub)
        || !positive(dt)
        || !(8..=512).contains(&geometry.cells)
        || ![
            geometry.length_m,
            port.area_m2,
            port.depth_m,
            port.width_m,
            port.contraction,
        ]
        .into_iter()
        .all(positive)
        || !port.setback_m.is_finite()
        || port.setback_m < 0.
        || port.contraction > 1.
        || ![
            geometry.gas_inlet,
            geometry.gas_outlet,
            geometry.gas_exterior,
        ]
        .into_iter()
        .all(valid_air)
        || geometry.node_areas_m2.len() != geometry.cells + 1
        || !geometry.node_areas_m2.iter().copied().all(positive)
        || geometry.upstream_stub.is_some_and(|s| {
            ![s.length_m, s.area_near_m2, s.area_far_m2]
                .into_iter()
                .all(positive)
        })
    {
        return Err("invalid aperture or duct geometry");
    }
    let c = geometry
        .gas_inlet
        .sound_speed()
        .max(geometry.gas_outlet.sound_speed());
    if c * dt >= 0.8 * geometry.length_m / geometry.cells as f64 {
        return Err("unstable grid, increase substeps");
    }
    if geometry.side_ports.iter().any(|p| {
        !(0.0..=geometry.length_m).contains(&p.x_m)
            || ![p.radius_m, p.chimney_m, p.main_radius_m, p.radiation_coeff]
                .into_iter()
                .all(positive)
    }) {
        return Err(if sheet.is_some() {
            "invalid elastic duct port"
        } else {
            "invalid duct port"
        });
    }
    let inlet = geometry.node_areas_m2[0];
    let ext = geometry.gas_exterior;
    let throat = port.area_m2;
    let bore = if let Some(sheet) = sheet {
        BranchedDuct::elastic(&geometry, dt, sheet)?
    } else {
        BranchedDuct::new(&geometry, dt)
    };
    let mouth = Mouth {
        port,
        flow: 0.,
        cut: 0.,
        rim: RadiationRim::new((throat / PI).sqrt(), 0.42 * throat.sqrt(), 0.45, ext, dt),
        noise: ButterworthBandGaussian::new(seed, FLUE_JET_NOISE_KERNEL),
        impact: impact.then_some(inlet),
        footprint,
        inlet_eddies: shear.then(|| InletEddies::new(seed)),
        obstacle: if obstacle {
            Some(noise::ConstrictionNoise::new(
                noise::ConstrictionNoiseCard {
                    seed,
                    duct_radius_m: (throat / PI).sqrt(),
                },
                dt,
            )?)
        } else {
            None
        },
        past: [0.; HISTORY],
        flight: transport.then(|| {
            Box::new(Flight {
                path: [0.; HISTORY],
                count: 0,
                now: 0.,
            })
        }),
        pos: 0,
        spread: mode != "single",
        strip: !matches!(mode, "single" | "spread"),
        finite_angle: matches!(mode, "angle" | "vena" | "momentum" | "face" | "lip"),
        vena: matches!(mode, "vena" | "momentum" | "face" | "lip"),
        image: matches!(mode, "face" | "lip").then_some(ext),
        baffle: mode == "face",
        momentum_area: (mode == "momentum").then_some(inlet),
        exposed_source: mode == "source",
        work: [0.; 5],
        centres: [0.; 13],
    };
    let law = AuvraySpec::new(0.3, 0.4, "Auvray2014-TableI")?;
    Ok(JetColumn {
        geometry,
        bore,
        mouth,
        law,
        sub,
        dt,
    })
}
