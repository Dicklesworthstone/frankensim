//! A stereo listener in a room of plane reflectors. Feed each solved
//! monopole separately. Paths are independent of the moving hardware and
//! carry the same acoustic calibration for every room and material.
#![deny(unsafe_code)]
#[path = "../../fs-fft/src/toroidal_conv2d.rs"]
#[allow(dead_code)]
mod transform;

use fs_wind_live::{SAMPLE_RATE, profile, room::*};
use std::fs::File;
use std::io::{self, BufWriter, Read, Write};
use transform::Radix2Plan;

const N: usize = 131072;
const HALF: usize = N / 2;
const PORTS: usize = profile::HOLES + 2;

struct Spectrum {
    re: Vec<f64>,
    im: Vec<f64>,
}

impl Spectrum {
    fn new() -> Self {
        Self {
            re: vec![0.; N],
            im: vec![0.; N],
        }
    }

    fn transform(&mut self, plan: &Radix2Plan, inverse: bool) {
        plan.fft(&mut self.re, &mut self.im, inverse);
    }

    fn add(&mut self, source: &Self, path: &Self) {
        for i in 0..N {
            self.re[i] += source.re[i] * path.re[i] - source.im[i] * path.im[i];
            self.im[i] += source.re[i] * path.im[i] + source.im[i] * path.re[i];
        }
    }
}

fn paths(space: &str, seat: &str) -> io::Result<Vec<[Spectrum; 2]>> {
    let mut room = RoomSpec::small_club();
    // Estimated pressure-reflection coefficients. The two smaller
    // spaces hold the same listeners but change wall absorption.
    let (dimensions, walls) = match space {
        "salon" => ([8.6, 12.7, 5.7], [[0.89, 0.91], [0.85, 0.81], [0.94, 0.82]]),
        "lined" => ([8.6, 12.7, 5.7], [[0.67, 0.72], [0.70, 0.62], [0.92, 0.70]]),
        "hall" => (
            [13.6, 21.9, 9.1],
            [[0.92, 0.93], [0.89, 0.80], [0.90, 0.91]],
        ),
        _ => return Err(io::Error::other("expected salon, lined or hall")),
    };
    room.provenance = format!("authored {space}");
    room.size_m = dimensions;
    room.wall_reflection = walls;
    room.scatter_sigma = 0.;
    let [across, forward, above] = match seat {
        "front" | "direct" => [0., 1.38, 1.48],
        "stalls" => [0., 2.30, 1.48],
        "keys" => [0.54, 0.37, 1.36],
        "bell" => [-0.21, 0.73, 1.29],
        "house" => [-1.2, 5.8, 1.16],
        _ => {
            return Err(io::Error::other(
                "expected front, direct, stalls, keys, bell or house",
            ));
        }
    };
    let p = profile::CURVED.lower(false);
    let middle = dimensions[0] * 0.5 - 0.25;
    let mut paths = Vec::with_capacity(PORTS);
    for j in 0..PORTS {
        let ([x, y, z], [fx, fy, fz]) = profile::outlet_pose(&p, j)
            .ok_or_else(|| io::Error::other(format!("outlet {j} outside the room axis")))?;
        let source = SourcePlacement {
            position_m: [middle + z, 2.55 + x, 1.59 + y],
            directivity: (j == p.ports).then(|| BellDirectivity {
                bell_radius_m: p.pieces.last().unwrap().r1,
                aim: [fz, fx, fy],
                reference_hz: 1200.,
                min_gain: 0.10,
            }),
        };
        let mut pair = [Spectrum::new(), Spectrum::new()];
        for (ear, path) in [-0.085, 0.085].into_iter().zip(&mut pair) {
            let mic = MicPlacement {
                position_m: [middle + across + ear, 2.55 + forward, above],
                polar: MicPolar::omni(),
            };
            let ir = compute_room_impulse(&room, source, mic, SAMPLE_RATE as u32, 7)
                .map_err(|e| io::Error::other(format!("room: {e:?}")))?;
            if j == p.ports {
                eprintln!(
                    "ear {ear} m, bell {:.3} m, Eyring {:.3} s, {} images",
                    ir.receipt.direct_distance_m, ir.receipt.eyring_rt60_s, ir.receipt.image_count
                );
            }
            assert!(ir.direct_ir.len() <= HALF && ir.reflected_ir.len() <= HALF);
            for impulse in
                std::iter::once(ir.direct_ir).chain((seat != "direct").then_some(ir.reflected_ir))
            {
                for (v, s) in path.re.iter_mut().zip(impulse) {
                    *v += s;
                }
            }
        }
        paths.push(pair);
    }
    Ok(paths)
}

// Transfer the very same paths to the streaming receiver. The live
// player supplies the 24 chimneys and bell, without a mouth source.
fn export_paths(space: &str, seat: &str, file: &str) -> io::Result<()> {
    let paths = paths(space, seat)?;
    let outlets = &paths[..PORTS - 1];
    let mut frames = 0;
    for path in outlets.iter().flatten() {
        if path.re[..256].iter().any(|&h| h != 0.) {
            return Err(io::Error::other("choose a more distant seat"));
        }
        let last = path.re.iter().rposition(|&h| h != 0.).unwrap_or_default();
        frames = frames.max(last + 1);
    }
    let mut output = BufWriter::new(File::create_new(file)?);
    for ear in 0..2 {
        for pair in outlets {
            for &h in &pair[ear].re[..frames] {
                output.write_all(&(h as f32).to_le_bytes())?;
            }
        }
    }
    eprintln!("{} sources, two ears, {frames} frames each", outlets.len());
    output.flush()
}

fn main() -> io::Result<()> {
    let args: Vec<_> = std::env::args().collect();
    let [_, space, seat, flux, stereo] = args.as_slice() else {
        return Err(io::Error::other(
            "valve_room SPACE SEAT flux.f32 stereo.f32 | SPACE SEAT --paths impulses.f32",
        ));
    };
    if flux == "--paths" {
        return export_paths(space, seat, stereo);
    }
    let mut input = File::open(flux)?;
    let bytes = usize::try_from(input.metadata()?.len()).map_err(io::Error::other)?;
    if bytes == 0 || !bytes.is_multiple_of(4 * PORTS) {
        return Err(io::Error::other(
            "expected whole frames of 26 volume sources",
        ));
    }
    let plan = Radix2Plan::new(N);
    let mut paths = paths(space, seat)?;
    for path in paths.iter_mut().flatten() {
        path.transform(&plan, false);
    }
    let mut output = BufWriter::new(File::create_new(stereo)?);
    let mut last = [0.; PORTS];
    let mut tails = vec![[0.; 2]; HALF];
    let mut pair = [Spectrum::new(), Spectrum::new()];
    let mut src = Spectrum::new();
    let mut block = vec![0u8; 4 * PORTS * HALF];
    let mut peak = 0.0_f32;
    // Overlap-add, with one forward transform per physical source for
    // both ears. The input includes the release and the room drain.
    for start in (0..bytes).step_by(block.len()) {
        let n = (bytes - start).min(block.len());
        input.read_exact(&mut block[..n])?;
        let frames = n / (4 * PORTS);
        for ear in &mut pair {
            ear.re.fill(0.);
            ear.im.fill(0.);
        }
        for (j, path) in paths.iter().enumerate() {
            let mut quiet = true;
            for (v, row) in src.re.iter_mut().zip(block[..n].chunks_exact(4 * PORTS)) {
                let q = f32::from_le_bytes(row[4 * j..4 * j + 4].try_into().unwrap()) as f64;
                *v = (q - last[j]) * (1.204 * SAMPLE_RATE as f64 / std::f64::consts::TAU / 2.);
                quiet &= *v == 0.;
                last[j] = q;
            }
            if quiet {
                continue;
            }
            src.re[frames..].fill(0.);
            src.im.fill(0.);
            src.transform(&plan, false);
            for (ear, h) in pair.iter_mut().zip(path) {
                ear.add(&src, h);
            }
        }
        for ear in &mut pair {
            ear.transform(&plan, true);
        }
        for (i, carry) in tails[..frames].iter_mut().enumerate() {
            for (ear, tail) in pair.iter().zip(carry) {
                let pa = (ear.re[i] + *tail) as f32;
                if !pa.is_finite() {
                    return Err(io::Error::other("nonfinite pressure"));
                }
                peak = peak.max(pa.abs());
                output.write_all(&pa.to_le_bytes())?;
                *tail = ear.re[i + HALF];
            }
        }
    }
    eprintln!("peak {peak:.4} Pa");
    output.flush()
}
