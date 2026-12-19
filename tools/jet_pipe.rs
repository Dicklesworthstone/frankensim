---
[package]
edition = "2024"
[dependencies]
fs-math = { path = "../crates/fs-math" }
fs-rand = { path = "../crates/fs-rand" }
---
#![forbid(unsafe_code)]
//! Offline moving-port experiment. Compose the actual leaf sources, without
//! pulling the full flagship workspace into the standalone Cargo script.
//! The input is geometry and pressure/slot/pad trajectories, never pitches.
#[allow(dead_code)]
#[path = "../crates/fs-duct/src/live_duct.rs"]
mod duct;
#[allow(dead_code)]
#[path = "../crates/fs-couple/src/turbulence_noise.rs"]
mod noise;
#[allow(dead_code)]
#[path = "../crates/fs-couple/src/flue_loop/auvray_jet.rs"]
mod transfer;
use duct::*;
use noise::{ButterworthBandGaussian, FLUE_JET_NOISE_KERNEL};
use std::{
    env,
    f64::consts::PI,
    fs::File,
    io::{BufWriter, Write},
    path::Path,
};
use transfer::{AuvrayJet, AuvraySpec};

const RATE: usize = 48000;
const HISTORY: usize = 4096;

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

struct Mouth {
    flow: f64,
    cut: f64,
    rim: RadiationRim,
    noise: ButterworthBandGaussian,
    obstacle: Option<noise::ConstrictionNoise>,
    impact: Option<f64>,
    footprint: bool,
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
        throat: f64,
        depth: f64,
        observe: bool,
    ) -> [f64; 4] {
        let [p, w, h, span, offset] = drive;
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
        let strip_area = throat.min(0.0118488 * w);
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
            // its low-ka image across the plane 1.8 mm behind the lip.
            // Carry the inertive flow through the change of coverage.
            let r = (strip_area / PI).sqrt();
            let (end, coeff) = if self.baffle {
                (
                    8. * r / (3. * PI) + strip_area / (2. * PI * (w + 0.0036)),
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
        let separation = 0.5 * rho / (0.6 * opening).powi(2);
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
        if let Some(flight) = &mut self.flight {
            flight.advance(self.pos, dt * speed / w);
        }
        self.pos = (self.pos + 1) % HISTORY;
        [q, eta, dipole, turbulence]
    }
}

fn write(out: &mut impl Write, x: f64) -> std::io::Result<()> {
    if !(x as f32).is_finite() {
        return Err(std::io::Error::other("nonfinite probe"));
    }
    out.write_all(&(x as f32).to_le_bytes())
}

// An independently driven open airway. Positive suction draws flow out
// of the proximal node. The distal lip aperture is a flanged termination.
// The only coupling to the instrument is through the common exterior.
fn intake(dir: &Path, air: GasMedium) -> Result<(), Box<dyn std::error::Error>> {
    let spec = std::fs::read_to_string(dir.join("tract.txt"))?
        .split_whitespace()
        .map(str::parse)
        .collect::<Result<Vec<f64>, _>>()?;
    let [length, constriction, area] = spec[..] else {
        return Err("expected length, constriction and open area".into());
    };
    let bytes = std::fs::read(dir.join("suction.f32"))?;
    let load = bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()) as f64)
        .collect::<Vec<_>>();
    if bytes.len() % 4 != 0
        || load.len() < 2
        || !(0.14..=0.25).contains(&length)
        || !(1e-5..=area).contains(&constriction)
        || !(1e-5..=1e-3).contains(&area)
        || load.iter().any(|p| !(0.0..=3000.0).contains(p))
    {
        return Err("invalid intake dimensions or pressure".into());
    }
    let dt = 1.0 / (4 * RATE) as f64;
    let mut duct = BranchedDuct::new(
        &BranchedDuctSpec {
            length_m: length,
            cells: 44,
            node_areas_m2: vec![area; 45],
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
    let mut turbulence = noise::ConstrictionNoise::new_fricative(
        noise::ConstrictionNoiseCard {
            seed: 14,
            duct_radius_m: (area / PI).sqrt(),
        },
        dt,
    )?;
    let loss = 0.5 * air.density / constriction.powi(2);
    // Terminate the proximal port in an incident flow wave plus the
    // impedance of a continuing airway. Without that impedance a bare
    // Bernoulli resistance vanishes at rest: the whole column keeps
    // coasting into the lungs long after the player has resumed blowing.
    let load_z = air.density * air.sound_speed() / constriction;
    let mut out = BufWriter::new(File::create_new(dir.join("intake.f32"))?);
    for (ms, pair) in load.windows(2).enumerate() {
        if ms % 100 == 0 && dir.join("STOP").exists() {
            return Err("cancelled".into());
        }
        for i in 0..48 {
            let mut flux = 0.;
            for j in 0..4 {
                let p = pair[0] + (pair[1] - pair[0]) * (4 * i + j) as f64 / 192.;
                // Evaluate the speech jet/obstacle model on the mean
                // Bernoulli flow, never on its own random fluctuation.
                let mean = (p / loss).sqrt();
                let drive = if p > 0. {
                    turbulence.pressure_pa_stevens_scaled(mean, constriction, area)
                } else {
                    0.
                };
                turbulence.record(mean);
                duct.step(&[], |free, z| {
                    solve_quadratic_flow(free + p + load_z * mean + drive, z + load_z, loss)
                });
                flux += duct.end_flow();
            }
            write(&mut out, flux / 4.)?;
        }
    }
    out.flush()?;
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let arg = env::args().nth(1).ok_or("give a fresh run directory")?;
    let dir = Path::new(&arg);
    let mode = env::args().nth(2).unwrap_or_else(|| "angle".into());
    if mode == "intake" {
        return intake(
            dir,
            GasMedium {
                density: 1.20410543,
                bulk_modulus: 1.20410543 * 343.233814_f64.powi(2),
                kinematic_viscosity: 1.51e-5,
                prandtl: 0.71,
                gamma: 1.4,
            },
        );
    }
    let transport = mode == "transport";
    let footprint = mode == "footprint" || transport;
    let impact = mode == "impact" || footprint;
    let obstacle = mode == "obstacle" || impact;
    let mode = if obstacle { "lip".to_owned() } else { mode };
    if !matches!(
        mode.as_str(),
        "single" | "spread" | "strip" | "source" | "angle" | "vena" | "momentum" | "face" | "lip"
    ) {
        return Err("unknown jet experiment".into());
    }
    let input = std::fs::read_to_string(dir.join("device.txt"))?;
    let spec: Vec<f64> = input
        .split_whitespace()
        .map(str::parse)
        .collect::<Result<_, _>>()?;
    if spec.len() < 10
        || spec.iter().any(|v| !v.is_finite() || *v <= 0.)
        || spec[..3].iter().any(|v| v.fract() != 0.)
    {
        return Err("invalid device geometry".into());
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
        return Err("invalid grid, substep count or branch dimensions".into());
    }
    let dt = 1.0 / (RATE * sub) as f64;
    if gas.sound_speed() * dt >= 0.8 * length / cells as f64 {
        return Err("unstable grid, increase substeps".into());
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
    let mut mic = ApertureReceiver::new(
        &ApertureReceiverSpec {
            mic_position_m: [0., 1.524, 0.],
            inlet_position_m: [0., 0., 0.],
            end_position_m: [length, 0., 0.],
            port_positions_m: ports.iter().map(|p| [p.x_m, 0., 0.]).collect(),
            exterior: ext,
            multi_aperture: true,
            early_reflections: false,
        },
        dt,
        RATE,
    );
    let inlet = areas[0];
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
    let sheet = dir.join("sheet.txt");
    let mut wall_motion = None;
    let mut bore = if sheet.try_exists()? {
        let values = std::fs::read_to_string(sheet)?
            .split_whitespace()
            .map(str::parse)
            .collect::<Result<Vec<f64>, _>>()?;
        let [density, young, poisson, loss, thickness] = values[..] else {
            return Err("expected density, modulus, Poisson ratio, loss and thickness".into());
        };
        let duct = BranchedDuct::elastic(
            &geometry,
            dt,
            ElasticSheet {
                density,
                young,
                poisson,
                loss,
                thickness,
            },
        )?;
        wall_motion = Some(BufWriter::new(File::create_new(dir.join("motion.f32"))?));
        duct
    } else {
        BranchedDuct::new(&geometry, dt)
    };
    let mut mouth = Mouth {
        flow: 0.,
        cut: 0.,
        rim: RadiationRim::new((throat / PI).sqrt(), 0.42 * throat.sqrt(), 0.45, ext, dt),
        noise: ButterworthBandGaussian::new(14, FLUE_JET_NOISE_KERNEL),
        impact: impact.then_some(inlet),
        footprint,
        obstacle: if obstacle {
            Some(noise::ConstrictionNoise::new(
                noise::ConstrictionNoiseCard {
                    seed: 14,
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
        strip: !matches!(mode.as_str(), "single" | "spread"),
        finite_angle: matches!(
            mode.as_str(),
            "angle" | "vena" | "momentum" | "face" | "lip"
        ),
        vena: matches!(mode.as_str(), "vena" | "momentum" | "face" | "lip"),
        image: matches!(mode.as_str(), "face" | "lip").then_some(ext),
        baffle: mode == "face",
        momentum_area: (mode == "momentum").then_some(inlet),
        exposed_source: mode == "source",
        work: [0.; 5],
        centres: [0.; 13],
    };
    let law = AuvraySpec::new(0.3, 0.4, "Auvray2014-TableI")?;
    let mut taps = BufWriter::new(File::create_new(dir.join("ports.f32"))?);
    let mut field = BufWriter::new(File::create_new(dir.join("field.f32"))?);
    let mut envelope = BufWriter::new(File::create_new(dir.join("rms.f32"))?);
    let mut power = vec![0.; cells + 1];
    let mut flux = vec![0.; count + 2];
    let controls = std::fs::read(dir.join("controls.f32"))?;
    let stride = 5 + count;
    if controls.len() % (4 * stride) != 0 || controls.len() < 8 * stride {
        return Err("invalid gesture dimensions".into());
    }
    let knots: Vec<_> = controls
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()) as f64)
        .collect();
    let mut u = vec![0.; stride];
    if knots.chunks_exact(stride).any(|row| {
        row.iter().any(|v| !v.is_finite())
            || row[0] < 0.
            || row[1..4].iter().any(|v| *v <= 0.)
            || row[5..].iter().any(|v| !(0.0..=1.0).contains(v))
    }) {
        return Err("invalid pressure, jet geometry or key opening".into());
    }
    let mut signal = [0.; 4];
    // Optional 24 ms microscope exposures. No note or frequency is passed
    // through the observation interface. One record per 48 kHz interval
    // plus the jet profile on each intervening solver tick.
    let windows = dir.join("windows.txt");
    let schedule = if windows.try_exists()? {
        std::fs::read_to_string(windows)?
            .split_whitespace()
            .map(str::parse)
            .collect::<Result<Vec<usize>, _>>()?
    } else {
        vec![]
    };
    if schedule.windows(2).any(|s| s[1].saturating_sub(s[0]) < 24)
        || schedule
            .last()
            .is_some_and(|a| a.saturating_add(24) >= knots.len() / stride)
    {
        return Err("overlapping or incomplete microscope windows".into());
    }
    let mut window = 0;
    let mut scope = BufWriter::new(File::create_new(dir.join("scope.f32"))?);
    let mut axial = BufWriter::new(File::create_new(dir.join("axial.f32"))?);
    // Retain the intermediate station histories separately. The last
    // tick is already in scope, simultaneous with the mouth probe.
    let mut flight = BufWriter::new(File::create_new(dir.join("flight.f32"))?);
    // velocity() reports edge volume flux divided by the inlet area.
    // Collocate the flux with the pressure node and use the local area.
    // Velocities live half a time step before the updated pressure.
    let velocity = |bore: &BranchedDuct, i: usize| {
        let j = (i * cells + 16) / 32;
        let left = j.saturating_sub(1);
        let right = j.min(cells - 1);
        0.5 * (bore.velocity(left) + bore.velocity(right)) * inlet / geometry.node_areas_m2[j]
    };
    let mut previous = [0.; 33];
    // Continuous views must not depend on the sparse 24 ms microscope.
    // Sample velocity alongside field.f32 and integrate both travelling
    // characteristics and the five work terms over each 120 Hz exposure.
    let mut live = if transport && wall_motion.is_some() {
        Some(BufWriter::new(File::create_new(dir.join("live.f32"))?))
    } else {
        None
    };
    let impedance = (gas.density * gas.bulk_modulus).sqrt();
    let mut initial_work = mouth.work;
    let mut axial_sample = [0.; 33];
    let mut waves = [[0.; 33]; 2];
    for (ms, pair) in knots.windows(2 * stride).step_by(stride).enumerate() {
        if ms % 100 == 0 && dir.join("STOP").exists() {
            return Err("cancelled".into());
        }
        if window < schedule.len() && ms >= schedule[window] + 24 {
            window += 1;
        }
        let expose = window < schedule.len() && ms >= schedule[window];
        for s in 0..48 {
            let a = s as f64 / 48.;
            for (j, x) in u.iter_mut().enumerate() {
                *x = pair[j] + a * (pair[stride + j] - pair[j]);
            }
            let drive = u[..5].try_into().unwrap();
            let jet = AuvrayJet::new(law.clone(), u[2], u[1])?;
            flux.fill(0.);
            let before = mouth.work;
            let record = expose;
            for tick in 0..sub {
                if (record || live.is_some()) && tick + 1 == sub {
                    for (i, x) in previous.iter_mut().enumerate() {
                        *x = bore.pressure((i * cells + 16) / 32);
                    }
                }
                bore.step(&u[5..], |p, z| {
                    signal = mouth.step(p, z, gas, dt, &jet, drive, throat, depth, record);
                    signal[0]
                });
                if record && tick + 1 < sub {
                    for x in mouth.centres {
                        write(&mut flight, x)?;
                    }
                }
                mic.step(&bore, signal[0], 0.);
                // Integrate volume through each aperture over the output
                // interval for the image-source receiver. Do not sum rms.
                flux[0] += signal[0];
                flux[1] += bore.end_flow();
                for (j, q) in flux[2..].iter_mut().enumerate() {
                    *q += bore.port_flow(j);
                }
            }
            let t = ms * 48 + s;
            if let Some(out) = &mut live {
                for (i, prev) in previous.iter().enumerate() {
                    let p = 0.5 * (prev + bore.pressure((i * cells + 16) / 32));
                    let v = velocity(&bore, i);
                    if t % 400 == 0 {
                        axial_sample[i] = v;
                    }
                    waves[0][i] += (0.5 * (p + impedance * v)).powi(2);
                    waves[1][i] += (0.5 * (p - impedance * v)).powi(2);
                }
                if t % 400 == 399 {
                    for (sum, old) in mouth.work.iter().zip(initial_work) {
                        write(out, (sum - old) * RATE as f64 / 400.)?;
                    }
                    initial_work = mouth.work;
                    for v in axial_sample {
                        write(out, v)?;
                    }
                    for x in waves.iter_mut().flatten() {
                        write(out, (*x / 400.).sqrt())?;
                        *x = 0.;
                    }
                }
            }
            if record {
                for (i, &p) in previous.iter().enumerate() {
                    write(&mut scope, 0.5 * (p + bore.pressure((i * cells + 16) / 32)))?;
                    write(&mut axial, velocity(&bore, i))?;
                }
                for x in mouth.centres {
                    write(&mut scope, x)?;
                }
                for (sum, old) in mouth.work.iter().zip(before) {
                    write(&mut scope, (sum - old) * RATE as f64)?;
                }
            }
            write(&mut taps, mic.decimated_pressure())?;
            write(&mut taps, flux[0] / sub as f64)?;
            for &x in &signal[1..] {
                write(&mut taps, x)?;
            }
            for &x in &flux[1..] {
                write(&mut taps, x / sub as f64)?;
            }
            for (i, p) in power.iter_mut().enumerate() {
                *p += bore.pressure(i).powi(2);
            }
            if t % 400 == 0 {
                if let Some(w) = &mut wall_motion {
                    for i in 0..=cells {
                        write(w, bore.radial_displacement(i).ok_or("missing wall")?)?;
                    }
                    for i in 0..count {
                        write(w, bore.cover_displacement(i).ok_or("missing cover")?)?;
                    }
                }
                for x in &u {
                    write(&mut field, *x)?;
                }
                for i in 0..=cells {
                    write(&mut field, bore.pressure(i))?;
                }
            }
            if t % 400 == 399 {
                for p in &mut power {
                    write(&mut envelope, (*p / 400.).sqrt())?;
                    *p = 0.;
                }
            }
        }
    }
    field.flush()?;
    envelope.flush()?;
    taps.flush()?;
    scope.flush()?;
    axial.flush()?;
    flight.flush()?;
    if let Some(mut out) = live {
        out.flush()?;
    }
    if let Some(mut w) = wall_motion {
        w.flush()?;
    }
    let [duct, jet, inertia, radiation, separation] = mouth.work;
    let residual = duct + jet - inertia - radiation - separation;
    println!(
        "mouth J: duct={duct:e} jet={jet:e} inertia={inertia:e} radiation={radiation:e} separation={separation:e} residual={residual:e}"
    );
    if !residual.is_finite() || separation < 0. || residual.abs() > 1e-10 * (1. + jet.abs()) {
        return Err("mouth work imbalance".into());
    }
    Ok(())
}
