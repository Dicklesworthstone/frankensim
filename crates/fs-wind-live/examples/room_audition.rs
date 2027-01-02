//! One-way audition of bandlimited volume sources. No microphone input.
//! Usage: room_audition club|lined|recital|stand|direct|left|right|cross|balcony IN.dbr.flux NEW.f32 [--intake]
//! Or room_audition near-l|near-r|seat-l|seat-r|loft-l|loft-r IN.flux NEW.f32 --folded
//! Use seat-l|seat-r --paths NEW.f32 --folded for the 25 instrument impulse responses.
#![deny(unsafe_code)]
// Reuse the standalone radix-2 plan without importing the native executor.
#[path = "../../fs-fft/src/toroidal_conv2d.rs"]
#[allow(dead_code)]
mod transform;
use fs_wind_live::{SAMPLE_RATE, profile, room::*};
use std::fs::File;
use std::io::{self, Read, Write};
use transform::Radix2Plan;

const N: usize = 131072;
const BLOCK: usize = N / 2;
const PORTS: usize = 24;

struct Spectrum {
    real: Vec<f64>,
    imag: Vec<f64>,
}

impl Spectrum {
    fn empty() -> Self {
        Self {
            real: vec![0.; N],
            imag: vec![0.; N],
        }
    }
    fn forward(&mut self, plan: &Radix2Plan) {
        plan.fft(&mut self.real, &mut self.imag, false);
    }
    fn accumulate(&mut self, x: &Self, y: &Self) {
        for j in 0..N {
            self.real[j] += x.real[j] * y.real[j] - x.imag[j] * y.imag[j];
            self.imag[j] += x.real[j] * y.imag[j] + x.imag[j] * y.real[j];
        }
    }
}

fn main() -> io::Result<()> {
    let args: Vec<_> = std::env::args().collect();
    let folded = args.len() == 5 && args[4] == "--folded";
    let intake = folded || (args.len() == 5 && args[4] == "--intake");
    let seat = matches!(
        args.get(1).map(String::as_str),
        Some("near-l" | "near-r" | "seat-l" | "seat-r" | "loft-l" | "loft-r")
    );
    if (args.len() != 4 && !intake) || folded != seat {
        return Err(io::Error::other(
            "room_audition club|lined|recital|stand|direct|left|right|cross|balcony IN.dbr.flux NEW.f32 [--intake]",
        ));
    }
    let channels = PORTS + usize::from(intake) + usize::from(folded);
    let mut impulses = if folded && args[1].starts_with("seat-") && args[2] == "--paths" {
        Some(io::BufWriter::new(File::create_new(&args[3])?))
    } else {
        None
    };
    let fluxes = if impulses.is_none() {
        let input = File::open(&args[2])?;
        let bytes = input.metadata()?.len() as usize;
        if bytes == 0 || !bytes.is_multiple_of(channels * 4 * SAMPLE_RATE) {
            return Err(io::Error::other(format!(
                "expected whole seconds of {channels} interleaved 48 kHz fluxes"
            )));
        }
        Some((input, bytes))
    } else {
        None
    };
    let mut room = RoomSpec::small_club();
    room.scatter_sigma = 0.;
    match args[1].as_str() {
        "club" => {}
        // Alternative lining on the long side walls. Authored pressure
        // reflection estimate, all other faces and positions unchanged.
        "lined" => room.wall_reflection[1] = [0.60, 0.60],
        // A shoebox with the plan, height and occupied reverberation of the
        // Wigmore Hall in London (Wulfrank & Orlowski 2006: 12.3 x 22.9 m, a
        // vault up to 10.7 m, 542 seats of 5.3 m3, about 1.5 s). The three
        // absorption estimates are authored to give that decay. The vault,
        // cupola and rear balcony are not drawn.
        "left" | "right" | "near-l" | "near-r" | "seat-l" | "seat-r" | "loft-l" | "loft-r" => {
            room.size_m = [12.3, 22.9, 10.2];
            room.wall_reflection = [
                [0.86_f64.sqrt(); 2],
                [0.86_f64.sqrt(); 2],
                [0.45_f64.sqrt(), 0.94_f64.sqrt()],
            ];
            room.ir_seconds = 1.3;
            if let Some(last) = room.damping_segments.last_mut() {
                last.end_s = 1.3;
            }
            room.provenance = "published plan and decay, authored absorption: Wigmore Hall".into();
        }
        "recital" | "stand" | "direct" | "cross" | "balcony" => {
            // Same timber room dimensions and energy absorption estimates
            // as instrument-lab/tools/tosca_room.py. Approximate specular
            // pressure reflection by sqrt(1 - alpha) at every incidence.
            room.size_m = [8.6, 12.7, 5.7];
            room.wall_reflection = [
                [0.84_f64.sqrt(); 2],
                [0.84_f64.sqrt(); 2],
                [0.90_f64.sqrt(), 0.78_f64.sqrt()],
            ];
            room.provenance = "authored-estimate timber recital room".into();
        }
        _ => {
            return Err(io::Error::other(
                "expected club, lined, recital, stand, direct, left, right, cross or balcony",
            ));
        }
    }
    let route = folded.then(profile::folded::Route::assemble);
    let p = if folded {
        profile::folded::FOLDED
    } else {
        profile::CONSERVATOIRE_WET
    }
    .lower(false);
    assert_eq!(p.ports + 1 + usize::from(intake), channels);
    let hall = matches!(args[1].as_str(), "left" | "right");
    let bell = if hall {
        [6.4, 3.4, 1.05]
    } else {
        [2.4, 2.75, 1.05]
    };
    let mic = MicPlacement {
        position_m: match args[1].as_str() {
            side if folded => {
                // Listener facing -y, 17 cm ear spacing. Keep the stage,
                // instrument pose, enclosure and calibration fixed.
                let ear = if side.ends_with("-l") { -0.085 } else { 0.085 };
                if side.starts_with("near") {
                    [6.40 + ear, 3.97, 1.16]
                } else if side.starts_with("seat") {
                    [6.80 + ear, 5.54, 1.38]
                } else {
                    [4.84 + ear, 11.48, 3.90]
                }
            }
            "stand" | "direct" => [2.05, 2.75, 1.25],
            // Two independent omnis, 17 cm apart, for a listener who faces
            // the player from 1.73 m beyond the bell and 1.2 m above it.
            "left" => [7.451, 4.082, 2.25],
            "right" => [7.349, 4.218, 2.25],
            "cross" => [2.35, 2.75, 1.55],
            "balcony" => [3.4, 3.5, 2.25],
            _ => [3.9, 2.75, 1.12],
        },
        polar: MicPolar::omni(),
    };
    let plan = Radix2Plan::new(N);
    let mut paths = Vec::new();
    for i in 0..channels {
        if i > p.ports && impulses.is_some() {
            break;
        }
        let position_m = if let Some(route) = &route {
            route.source(&p, i)
        } else {
            let [x, y, z] = match i {
                PORTS => [0.; 3], // lip corners at the inlet
                _ if i == p.ports => [p.length, 0., 0.],
                _ => p.holes[i].centre(),
            };
            [bell[0] + x - p.length, bell[1] + y, bell[2] + z]
        };
        let source = SourcePlacement {
            position_m,
            directivity: None,
        };
        let ir = compute_room_impulse(&room, source, mic, SAMPLE_RATE as u32, 7).unwrap();
        if i == p.ports {
            eprintln!(
                "bell distance {:.4} m, {} images, Eyring {:.3} s",
                ir.receipt.direct_distance_m, ir.receipt.image_count, ir.receipt.eyring_rt60_s
            );
        }
        assert!(ir.reflected_ir.len() <= BLOCK && ir.direct_ir.len() <= BLOCK);
        let mut path = Spectrum::empty();
        for samples in
            std::iter::once(ir.direct_ir).chain((args[1] != "direct").then_some(ir.reflected_ir))
        {
            for (slot, v) in path.real.iter_mut().zip(samples) {
                *slot += v;
            }
        }
        if let Some(sink) = &mut impulses {
            for v in &path.real[..(room.ir_seconds * SAMPLE_RATE as f64) as usize] {
                sink.write_all(&(*v as f32).to_le_bytes())?;
            }
            continue;
        }
        path.forward(&plan);
        paths.push(path);
    }
    if let Some(mut sink) = impulses {
        return sink.flush();
    }
    let (mut input, bytes) = fluxes.expect("flux input");
    let mut out = io::BufWriter::new(File::create_new(&args[3])?);
    let mut buffer = vec![0; BLOCK * channels * 4];
    let mut previous = [0.; PORTS + 2];
    let mut carry = vec![0.; BLOCK];
    let mut src = Spectrum::empty();
    let mut sum = Spectrum::empty();
    // Overlap-add with no circular wrap. Each row of the input is one
    // 48 kHz frame, in m³/s. Use p = rho/(4 pi r) dQ/dt, rho at 20 C.
    for start in (0..bytes).step_by(buffer.len()) {
        let length = buffer.len().min(bytes - start);
        input.read_exact(&mut buffer[..length])?;
        let count = length / (4 * channels);
        sum.real.fill(0.);
        sum.imag.fill(0.);
        for (i, path) in paths.iter().enumerate() {
            for (q, frame) in src
                .real
                .iter_mut()
                .zip(buffer[..length].chunks_exact(4 * channels))
            {
                let flow = f32::from_le_bytes(frame[i * 4..i * 4 + 4].try_into().unwrap()) as f64;
                *q = (flow - previous[i])
                    * (SAMPLE_RATE as f64 * 1.204 / (4. * std::f64::consts::PI));
                previous[i] = flow;
            }
            src.real[count..].fill(0.);
            src.imag.fill(0.);
            src.forward(&plan);
            sum.accumulate(&src, path);
        }
        plan.fft(&mut sum.real, &mut sum.imag, true);
        for (i, tail) in carry.iter_mut().enumerate().take(count) {
            let pressure = (sum.real[i] + *tail) as f32;
            if !pressure.is_finite() {
                return Err(io::Error::other("non-finite room pressure"));
            }
            out.write_all(&pressure.to_le_bytes())?;
            *tail = sum.real[i + BLOCK];
        }
    }
    // The input performance includes its own release and room drain.
    out.flush()
}
