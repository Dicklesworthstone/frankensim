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
include!("jet_pipe/voice.rs");
use std::{
    env,
    fs::File,
    io::{BufWriter, Write},
    path::Path,
};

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
    let read = |name| -> Result<Vec<f64>, Box<dyn std::error::Error>> {
        Ok(std::fs::read_to_string(dir.join(name))?
            .split_whitespace()
            .map(str::parse)
            .collect::<Result<_, _>>()?)
    };
    let sheet = dir
        .join("sheet.txt")
        .try_exists()?
        .then(|| read("sheet.txt"))
        .transpose()?;
    let Instrument {
        geometry,
        mut bore,
        mut mouth,
        law,
        sub,
        dt,
        throat,
        depth,
    } = instrument(&read("device.txt")?, sheet.as_deref(), &mode)?;
    let cells = geometry.cells;
    let count = geometry.side_ports.len();
    let inlet = geometry.node_areas_m2[0];
    let gas = geometry.gas_inlet;
    let transport = mode == "transport";
    let mut wall_motion = if sheet.is_some() {
        Some(BufWriter::new(File::create_new(dir.join("motion.f32"))?))
    } else {
        None
    };
    let mut mic = ApertureReceiver::new(
        &ApertureReceiverSpec {
            mic_position_m: [0., 1.524, 0.],
            inlet_position_m: [0., 0., 0.],
            end_position_m: [geometry.length_m, 0., 0.],
            port_positions_m: geometry
                .side_ports
                .iter()
                .map(|p| [p.x_m, 0., 0.])
                .collect(),
            exterior: geometry.gas_exterior,
            multi_aperture: true,
            early_reflections: false,
        },
        dt,
        RATE,
    );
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
