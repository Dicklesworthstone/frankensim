---
[package]
edition = "2024"
[dependencies]
fs-math = { path = "../crates/fs-math" }
---
#![forbid(unsafe_code)]
//! Offline bank of independent pressure-driven, open cylindrical ducts.
//! Same leaf sources as the live device, without its key slew or room taps.
//! One row per physical resonator, not per note. Controls in integer audio
//! samples, all geometry in metres. See data/instruments/phrases/bwv525.md.
#[path = "../crates/fs-duct/src/live_duct.rs"]
#[allow(dead_code)]
mod duct;
#[path = "../crates/fs-aeroac/src/jet_edge.rs"]
#[allow(dead_code)]
mod edge;

use duct::{BranchedDuct, BranchedDuctSpec, GasMedium, TerminationKind};
use edge::{JetEdgeExciter, JetEdgeMedium, JetEdgeReading, JetEdgeSpec};
use std::{
    env,
    f64::consts::PI,
    fs::File,
    io::{self, BufWriter, Write},
    path::Path,
};

const RATE: usize = 48000;

fn record(writer: &mut impl Write, values: &[f64]) -> io::Result<()> {
    for &x in values {
        let y = x as f32;
        if !y.is_finite() {
            return Err(io::Error::other("nonfinite flue probe"));
        }
        writer.write_all(&y.to_le_bytes())?;
    }
    Ok(())
}

fn solve(row: &str, dir: &Path) -> io::Result<()> {
    let mut fields = row.split_whitespace();
    let id: usize = fields.next().unwrap().parse().unwrap();
    let mut read = || {
        fields
            .next()
            .expect("short duct card")
            .parse::<f64>()
            .unwrap()
    };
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
    ] = std::array::from_fn(|_| read());
    let [cells, sub, count]: [usize; 3] = std::array::from_fn(|_| read() as usize);
    assert!((8..=512).contains(&cells) && (2..=8).contains(&sub) && count <= RATE * 300);
    assert!(
        [
            length, radius, width, height, reach, channel, wall, pressure, temp
        ]
        .iter()
        .all(|&v| v.is_finite() && v > 0.)
    );
    let dt = 1. / (sub * RATE) as f64;
    // Ideal dry air, SI. Dynamic viscosity from Sutherland's law.
    let rho = 101325. / (287.05 * temp);
    let nu = 1.716e-5 * (temp / 273.15).powf(1.5) * 383.55 / (temp + 110.4) / rho;
    let gas = GasMedium {
        density: rho,
        bulk_modulus: 1.4 * 101325.,
        kinematic_viscosity: nu,
        prandtl: 0.71,
        gamma: 1.4,
    };
    assert!(gas.sound_speed() * dt * (cells as f64) < 0.9 * length);
    let medium = JetEdgeMedium {
        density: rho,
        sound_speed: gas.sound_speed(),
        kinematic_viscosity: nu,
    };
    let mut bore = BranchedDuct::new(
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
            termination: TerminationKind::Unflanged,
        },
        dt,
    );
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
    let controls: Vec<usize> = fields.map(|s| s.parse().unwrap()).collect();
    assert!(
        controls.len() >= 2 && controls.len() % 2 == 0 && controls.windows(2).all(|w| w[0] < w[1])
    );
    let mut flows = BufWriter::new(File::create_new(dir.join(format!("{id}.ports")))?);
    let mut view = BufWriter::new(File::create_new(dir.join(format!("{id}.field")))?);
    let mut edge = JetEdgeReading::default();
    let mut event = 0;
    let mut start = 0.;
    let mut drive = 0.;
    let mut energy = 0.;
    for frame in 0..count {
        if controls.get(event) == Some(&frame) {
            start = drive;
            event += 1;
        }
        for k in 0..sub {
            if event > 0 {
                let t = ((frame - controls[event - 1]) * sub + k) as f64 * dt;
                // Measured short attack of Castellengo's foot and the
                // release ramp from the matching performance card.
                drive = if event % 2 == 1 {
                    let open = 125. / 360. * (t / 0.009).min(1.)
                        + 235. / 360. * ((t - 0.009) / 0.036).clamp(0., 1.);
                    start + (pressure - start) * open
                } else {
                    start * (1. - t / 0.0105).max(0.)
                };
            }
            bore.step(&[], |p, z| {
                edge = jet.step(drive, p, z);
                edge.aperture_flow
            });
            record(
                &mut flows,
                &[edge.aperture_flow, bore.end_flow(), edge.direct_noise_at_1m],
            )?;
            energy += bore.pressure(cells / 2).powi(2);
        }
        if (frame + 1) % (RATE / 100) == 0 {
            record(
                &mut view,
                &[
                    drive,
                    edge.jet_speed,
                    edge.jet_flow,
                    edge.aperture_flow,
                    bore.end_flow(),
                    edge.force_jet_dipole,
                    edge.force_vortex,
                    (energy / (sub * RATE / 100) as f64).sqrt(),
                ],
            )?;
            energy = 0.;
            for i in 0..=16 {
                record(&mut view, &[bore.pressure((cells * i + 8) / 16)])?;
            }
            for i in 0..=8 {
                record(&mut view, &[jet.jet_profile()[3 * i]])?;
            }
        }
    }
    flows.flush()?;
    view.flush()
}

fn main() -> io::Result<()> {
    let dir = env::args().nth(1).expect("supply a run directory");
    let dir = Path::new(&dir);
    let cards = std::fs::read_to_string(dir.join("ducts.txt"))?;
    for row in cards.lines() {
        solve(row, dir)?;
    }
    Ok(())
}

// G0: test the aperture work ledger independently of the resonator,
// with a resistive load, including opening and closure. The return
// stream at the port has the opposite sign to the duct's outward flow.
#[test]
fn aperture_work_closes() {
    let dt = 1. / 96000.;
    let air = JetEdgeMedium {
        density: 1.2,
        sound_speed: 343.,
        kinematic_viscosity: 1.5e-5,
    };
    let card = JetEdgeSpec {
        channel_length_m: 0.002,
        channel_width_m: 0.021,
        channel_height_in_m: 0.00025,
        channel_height_out_m: 0.00025,
        cutup_length_m: 0.010,
        aperture_width_m: 0.021,
        aperture_wall_m: 0.0005,
        edge_offset_m: 0.00066568,
        vena_contracta_alpha: 0.6,
        turbulence_gain: 1.,
        enable_channel_inertia: true,
        enable_vortex_shedding: true,
        enable_turbulence: true,
        seed: 42,
    };
    let mut jet = JetEdgeExciter::new(&card, air, air, dt);
    let area = card.cutup_length_m * card.aperture_width_m;
    let mass = air.density * area * (card.aperture_wall_m + 0.43 * area.sqrt());
    let damping = 4. * PI * air.kinematic_viscosity * mass / area;
    let (mut speed, mut work, mut throughput) = (0., 0., 0.);
    for n in 0..48000 {
        let e = jet.step(
            if n < 36000 { 360. } else { 0. },
            0.,
            air.density * air.sound_speed / area,
        );
        let v = e.aperture_flow / area;
        let f = e.force_duct
            + e.force_jet_dipole
            + e.force_vortex
            + e.force_radiation
            + e.force_turbulence
            - damping * v;
        assert!((f - e.force_net).abs() < 1e-12);
        assert!(e.force_vortex * v <= 0. && e.force_duct * v <= 0.);
        speed = 2. * v - speed;
        work += dt * v * f;
        throughput += dt * (v * e.force_duct).abs();
    }
    assert!(throughput > 0.);
    assert!((work - 0.5 * mass * speed * speed).abs() < 1e-9 * throughput);
}
