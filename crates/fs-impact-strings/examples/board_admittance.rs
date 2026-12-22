//! A bridge-informed board reduction against the FE slice it reduces (run NATIVELY).
//!
//! For each reduction spec and each listed key's bridge point, in octave bands
//! from 125 Hz to 8 kHz, in dB against the complete source slice:
//! - G: driving-point conductance Re Y (Y = bridge velocity per bridge force,
//!   averaged over linear frequency), the power a string can feed the board;
//! - P: Rayleigh half-space pressure per bridge force, mean-square over the
//!   listed microphones (default: the live engine's), what the board radiates.
//!
//! and the mass line sum(b_j^2): above every board mode a unit bridge force
//! accelerates the bridge by it, so it sets G and P above the slice's band.
//! Both models carry the source damping: the slice its modal ratios, the
//! reduction its full projected matrix.
//!
//! usage: board_admittance [--mesh 16,0.03|preset] [--band HZ] [--keys 33,45,...]
//!        [--mics X,Y,Z;X,Y,Z;...] [--acoustic-refinement-levels 0..3]
//!        [--transfer-sweep lower_hz,upper_hz,points] SPEC...
//! Both source and reduced pressure use the same refined acoustic quadrature.
//!
//! With --transfer-sweep, stdout is CSV for an inclusive logarithmic grid.
//! Each row gives bare-board driving-point mobility and signed complex pressure
//! per newton of vertical bridge force at one microphone. Mic indices are zero
//! based. The phasor convention is exp(-i omega t). The baffled Rayleigh image
//! uses 20 C air (343.2 m/s, 1.2041 kg/m^3). It includes geometric flight phase.
//! The sweep is independent of --band, which selects the structural source
//! slice. A point above its last mode probes the truncated board's forced response.
//! No string, hammer, receiver FIR, digital filter latency or room is in this FRF.
use fs_la::eigen_complex::lu_complex;
use fs_impact_strings::refmods::{board_geometry, geometry, linear::BoardMode, steinway_d};
use fs_impact_strings::Config;
use fs_math::c64::C64;
use std::f64::consts::TAU;

/// Air at 20 C. The pressure ratios depend on it only through travel phases.
const SOUND_SPEED_M_S: f64 = 343.2;
const AIR_DENSITY_KG_M3: f64 = 1.2041;
const OCTAVES_HZ: [f64; 7] = [125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0];
const POINTS_PER_OCTAVE: usize = 48;

/// Bare-board transfer for a unit vertical bridge force, using exp(-i omega t).
struct PortResponse {
    compliance: C64,
    // Signed Rayleigh surface acceleration integral at each microphone.
    acceleration_integrals: Vec<C64>,
}

impl PortResponse {
    fn mobility(&self, hz: f64) -> C64 {
        let w = TAU * hz;
        C64::new(w * self.compliance.im, -w * self.compliance.re)
    }

    fn pressure_pa_per_n(&self) -> impl Iterator<Item = C64> + '_ {
        self.acceleration_integrals.iter().map(|integral| integral.scale(AIR_DENSITY_KG_M3 / TAU))
    }

    fn mean_square_integral(&self) -> f64 {
        self.acceleration_integrals.iter().map(|p| p.norm_sq()).sum::<f64>()
            / self.acceleration_integrals.len() as f64
    }
}

enum Damping {
    /// Each FE eigenmode has its own viscous rate [1/s].
    Modal(Vec<f64>),
    /// The full Galerkin-projected C [1/s], including off-diagonal entries.
    Projected(Vec<f64>),
}

/// One board in mass-normalized coordinates: stiffness, damping, bridge
/// coefficients per key, and each microphone's radiation weight per mode at
/// each analysis frequency.
struct Board {
    lambda: Vec<f64>,
    damping: Damping,
    bridge: Vec<[f64; 88]>,
    /// [microphone][frequency][mode]
    radiation: Vec<Vec<Vec<C64>>>,
}

impl Board {
    fn new(modes: &[BoardMode], damping: Option<&[f64]>, surface: &[board_geometry::SurfaceSample],
        mics: &[[f64; 3]], hz: &[f64]) -> Self {
        let r = modes.len();
        let lambda: Vec<f64> = modes.iter().map(|m| (TAU * m.frequency_hz).powi(2)).collect();
        let damping = match damping {
            Some(c) => Damping::Projected(c.to_vec()),
            None => Damping::Modal(modes.iter().zip(&lambda).map(|(m, k)| {
                2.0 * m.damping_ratio * k.sqrt()
            }).collect()),
        };
        // Rayleigh: p ~ sum_s A_s a_s exp(i k R_s) / R_s (exp(-i w t)); constants cancel in the ratios.
        let radiation = mics.iter().map(|mic| {
            let distance: Vec<f64> = surface.iter().map(|s| {
                let d = [s.position_m[0] - mic[0], s.position_m[1] - mic[1], s.position_m[2] - mic[2]];
                (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
            }).collect();
            hz.iter().map(|&f| {
                let k = TAU * f / SOUND_SPEED_M_S;
                let mut w = vec![C64::ZERO; r];
                for (s, &d) in surface.iter().zip(&distance) {
                    let (sin, cos) = (k * d).sin_cos();
                    let g = C64::new(cos, sin).scale(s.area_m2 / d);
                    for (wj, &shape) in w.iter_mut().zip(&s.mode_shape) { *wj = *wj + g.scale(shape); }
                }
                w
            }).collect()
        }).collect();
        Self { lambda, damping, bridge: modes.iter().map(|m| m.bridge).collect(), radiation }
    }

    /// Complex displacement and signed radiation integrals for unit bridge forces.
    fn responses(&self, keys: &[usize], at: usize, hz: f64) -> Result<Vec<PortResponse>, String> {
        let r = self.lambda.len();
        let w = TAU * hz;
        match &self.damping {
            Damping::Modal(rates) => {
                let diagonal: Vec<_> = self.lambda.iter().zip(rates)
                    .map(|(k, c)| C64::new(k - w * w, -w * c))
                    .collect();
                for (j, d) in diagonal.iter().enumerate() {
                    if !d.re.is_finite() || !d.im.is_finite() || (d.re == 0.0 && d.im == 0.0) {
                        return Err(format!("singular or non-finite board dynamic stiffness at {hz} Hz, mode {j}"));
                    }
                }
                Ok(self.port_responses(keys, at, w, |x| {
                    // Divide each RHS directly so a representable ratio is retained even
                    // if the reciprocal of a very small modal denominator would overflow.
                    for (value, d) in x.iter_mut().zip(&diagonal) { *value = *value / *d; }
                }))
            }
            Damping::Projected(c) => {
                let mut a: Vec<_> = c.iter().map(|&d| C64::new(0.0, -w * d)).collect();
                for j in 0..r { a[j * r + j].re = self.lambda[j] - w * w; }
                if a.iter().any(|z| !z.re.is_finite() || !z.im.is_finite()) {
                    return Err(format!("non-finite board dynamic stiffness at {hz} Hz"));
                }
                let lu = lu_complex(&a, r).map_err(|_| format!("singular board dynamic stiffness at {hz} Hz"))?;
                Ok(self.port_responses(keys, at, w, |x| lu.solve(x)))
            }
        }
    }

    fn port_responses(&self, keys: &[usize], at: usize, w: f64, solve: impl Fn(&mut [C64])) -> Vec<PortResponse> {
        let r = self.lambda.len();
        keys.iter().map(|&key| {
            let mut x: Vec<C64> = self.bridge.iter().map(|b| C64::from_re(b[key])).collect();
            solve(&mut x);
            let h = (0..r).fold(C64::ZERO, |h, j| h + x[j].scale(self.bridge[j][key]));
            let acceleration_integrals = self.radiation.iter().map(|mic| {
                (0..r).fold(C64::ZERO, |p, j| p + x[j] * mic[at][j]).scale(-w * w)
            }).collect();
            PortResponse { compliance: h, acceleration_integrals }
        }).collect()
    }

    fn mass_line(&self, key: usize) -> f64 { self.bridge.iter().map(|b| b[key] * b[key]).sum() }
}

/// Per key, octave-band means of conductance and of mean-square pressure, both over linear frequency.
fn bands(board: &Board, keys: &[usize], hz: &[f64]) -> Result<Vec<(Vec<f64>, Vec<f64>)>, String> {
    let mut out = vec![(vec![0.0; OCTAVES_HZ.len()], vec![0.0; OCTAVES_HZ.len()]); keys.len()];
    let mut weight = vec![0.0; OCTAVES_HZ.len()];
    for (at, &f) in hz.iter().enumerate() {
        let band = at / POINTS_PER_OCTAVE;
        // Log-spaced samples: weight by f for a mean over linear frequency.
        weight[band] += f;
        for ((g, p), response) in out.iter_mut().zip(board.responses(keys, at, f)?) {
            g[band] += f * TAU * f * response.compliance.im; // Re(-i w H)
            p[band] += f * response.mean_square_integral();
        }
    }
    for (g, p) in &mut out {
        for b in 0..weight.len() { g[b] /= weight[b]; p[b] /= weight[b]; }
    }
    Ok(out)
}

/// Inclusive logarithmic frequency grid for complex transfer measurements.
fn transfer_grid(spec: &str) -> Result<Vec<f64>, String> {
    let invalid = "expected --transfer-sweep lower_hz,upper_hz,points (0 < lower < upper, finite frequencies, 2..512 points)";
    let mut fields = spec.split(',');
    let mut next = || fields.next().ok_or(invalid);
    let low: f64 = next()?.parse().map_err(|_| invalid)?;
    let high: f64 = next()?.parse().map_err(|_| invalid)?;
    let count: usize = next()?.parse().map_err(|_| invalid)?;
    if fields.next().is_some() || !(low > 0.0 && low < high && (TAU * high).powi(2).is_finite())
        || !(2..=512).contains(&count) {
        return Err(invalid.into());
    }
    let mut hz: Vec<_> = (0..count).map(|i| {
        (low.ln() + (high.ln() - low.ln()) * (i as f64 / (count - 1) as f64)).exp()
    }).collect();
    hz[0] = low;
    hz[count - 1] = high;
    if hz.windows(2).any(|pair| pair[1] <= pair[0]) {
        return Err("frequency sweep points are not distinct at this precision".into());
    }
    Ok(hz)
}

fn print_transfer_sweep(
    source: &Board, reduced: &[(String, Board)], keys: &[u8], mics: &[[f64; 3]],
    frequencies: &[f64], source_band_hz: f64,
) -> Result<(), String> {
    use std::io::{self, Write};
    let ports: Vec<usize> = keys.iter().map(|&key| usize::from(key - 21)).collect();
    let mut output = io::BufWriter::new(io::stdout().lock());
    let io_error = |err: io::Error| err.to_string();
    writeln!(output, "model,source_band_hz,coordinates,midi,mic_index,mic_x_m,mic_y_m,mic_z_m,hz,mobility_re_m_per_ns,mobility_im_m_per_ns,pressure_re_pa_per_n,pressure_im_pa_per_n")
        .map_err(io_error)?;
    let models = std::iter::once(("source", source))
        .chain(reduced.iter().map(|(label, board)| (label.as_str(), board)));
    for (label, board) in models {
        for (at, &hz) in frequencies.iter().enumerate() {
            let responses = board.responses(&ports, at, hz)?;
            for (&key, response) in keys.iter().zip(responses) {
                let y = response.mobility(hz);
                for (mic, (position, pressure)) in mics.iter().zip(response.pressure_pa_per_n()).enumerate() {
                    if [y.re, y.im, pressure.re, pressure.im].iter().any(|x| !x.is_finite()) {
                        return Err(format!("non-finite transfer at {hz} Hz, key {key}, mic {mic} in {label}"));
                    }
                    let [x_m, y_m, z_m] = *position;
                    writeln!(output, "{label},{source_band_hz},{},{key},{mic},{x_m},{y_m},{z_m},{hz},{},{},{},{}",
                        board.lambda.len(), y.re, y.im, pressure.re, pressure.im).map_err(io_error)?;
                }
            }
        }
    }
    output.flush().map_err(io_error)
}

fn db(ratio: f64) -> f64 { 10.0 * ratio.log10() }

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (mut mesh, mut band, mut keys, mut specs) = ("16,0.03".to_owned(), 2400.0, vec![33u8, 45, 57, 60, 72, 84, 96], Vec::new());
    let mut sweep = None;
    let mut acoustic_levels = 0;
    let mut mics = vec![Config::live(48_000).microphone_m];
    let mut i = 0;
    while i < args.len() {
        let value = |i: usize| args.get(i + 1).cloned().ok_or(format!("{} needs a value", args[i]));
        match args[i].as_str() {
            "--acoustic-refinement-levels" => {
                acoustic_levels = value(i)?.parse().map_err(|_| "invalid --acoustic-refinement-levels")?;
                i += 1;
            }
            "--transfer-sweep" => {
                if sweep.is_some() { return Err("duplicate --transfer-sweep".into()); }
                sweep = Some(transfer_grid(&value(i)?)?);
                i += 1;
            }
            "--mesh" => { mesh = value(i)?; i += 1; }
            "--band" => { band = value(i)?.parse().map_err(|_| "invalid --band")?; i += 1; }
            "--keys" => {
                keys = value(i)?.split(',').map(|k| k.parse().ok().filter(|m| (21..=108).contains(m))
                    .ok_or("a key is a MIDI note 21-108")).collect::<Result<_, _>>()?;
                i += 1;
            }
            "--mics" => {
                mics = value(i)?.split(';').map(|m| {
                    let v: Vec<f64> = m.split(',').map(|x| x.parse().map_err(|_| "invalid microphone")).collect::<Result<_, _>>()?;
                    <[f64; 3]>::try_from(v).map_err(|_| "a microphone is X,Y,Z")
                }).collect::<Result<_, _>>()?;
                i += 1;
            }
            s if s.starts_with("--") => return Err(format!("unknown option {s}")),
            s => specs.push(s.to_owned()),
        }
        i += 1;
    }
    let preset = if mesh == "preset" { steinway_d::build(8)? } else {
        let (d, s) = mesh.split_once(',').ok_or("--mesh is DIVISIONS,STEP or preset")?;
        steinway_d::build_resolved(d.parse().map_err(|_| "divisions")?, s.parse().map_err(|_| "rib-normal step")?, true)?
    };
    let courses = geometry::read_scale(fs_impact_strings::kernel::SCALE_CSV)?;
    let all: Vec<u8> = courses.iter().map(|c| c.midi).collect();
    let transfer_mode = sweep.is_some();
    if transfer_mode && (mics.is_empty() || mics.iter().flatten().any(|coord| !coord.is_finite())) {
        return Err("transfer sweep requires finite microphone coordinates".into());
    }
    let hz: Vec<f64> = sweep.unwrap_or_else(|| (0..OCTAVES_HZ.len() * POINTS_PER_OCTAVE).map(|n| {
        OCTAVES_HZ[0] * 2f64.powf((n as f64 + 0.5) / POINTS_PER_OCTAVE as f64 - 0.5)
    }).collect());
    let start = std::time::Instant::now();
    let geometry = board_geometry::BoardGeometry::read(&preset.geometry)?.with_acoustic_refinement(acoustic_levels)?;
    let source = geometry.prepare_source_slice(&all, band)?;
    let reference = Board::new(&source.modes, source.physical_damping.as_deref(), &source.surface, &mics, &hz);
    if !transfer_mode {
        println!("source slice: {} modes to {:.0} Hz, {} surface points, {} microphone(s) ({:.1} s)", source.modes.len(),
            source.modes.last().map_or(0.0, |m| m.frequency_hz), source.surface.len(), mics.len(), start.elapsed().as_secs_f64());
    }
    // Normal impact reduction uses the very same source slice as the reference.
    let source = specs.iter().any(|s| s.starts_with("impulse-pod,")).then_some(source);
    // Rows are labelled #spec-number/coordinates.
    let reduced: Vec<(String, Board)> = specs.iter().enumerate().map(|(s, spec)| {
        use fs_impact_strings::impact_basis;
        if let Some((r, keep)) = impact_basis::request(spec)? {
            let basis = impact_basis::project(source.as_ref().ok_or("missing source slice")?, r, keep)?;
            let n = basis.modes.len();
            if !transfer_mode {
                println!("#{} {spec}: {n} normal impact coordinates ({keep} protected)", s + 1);
            }
            return Ok((format!("#{}/{n}", s + 1), Board::new(&basis.modes,
                Some(&basis.damping), &basis.surface, &mics, &hz)));
        }
        let options = board_geometry::ritz::RitzOptions::parse(spec)?;
        let prepared = geometry.prepare_reduced(&all, band, false, false, false, false, &options)?;
        let damping = prepared.physical_damping.as_deref().ok_or("reduced soundboard requires its full projected material damping")?;
        let n = prepared.modes.len();
        if !transfer_mode {
            let top = prepared.modes.iter().map(|m| m.frequency_hz).fold(0.0, f64::max);
            let exact = prepared.reduction.as_ref().map_or(0, |report| report.protected_low_modes);
            println!("#{} {spec}: {n} coordinates ({exact} exact), top {top:.0} Hz", s + 1);
        }
        Ok((format!("#{}/{n}", s + 1), Board::new(&prepared.modes, Some(damping), &prepared.surface, &mics, &hz)))
    }).collect::<Result<_, String>>()?;
    if transfer_mode {
        return print_transfer_sweep(&reference, &reduced, &keys, &mics, &hz, band);
    }
    let header: Vec<String> = OCTAVES_HZ.iter().map(|f| format!("{:>6}", if *f < 1000.0 { format!("{f:.0}") } else { format!("{:.0}k", f / 1000.0) })).collect();
    println!("dB against the source slice; G = driving-point conductance, P = microphone pressure; mass = sum b^2");
    // Tilt: pressure in the 2k-8k octaves over the 250-1k octaves (about 1.4-11 kHz over 0.18-1.4 kHz).
    println!("key  #/N     | G {} | P {} | mass  P 2k-8k/250-1k", header.join(""), header.join(""));
    let index: Vec<usize> = keys.iter().map(|&m| usize::from(m - 21)).collect();
    let source_bands = bands(&reference, &index, &hz)?;
    let reduced_bands: Vec<_> = reduced.iter().map(|(_, board)| bands(board, &index, &hz)).collect::<Result<_, _>>()?;
    let tilt = |p: &[f64]| db((p[4] + p[5] + p[6]) / (p[1] + p[2] + p[3]));
    let cells = |x: &[f64], x0: &[f64]| x.iter().zip(x0).map(|(a, b)| format!("{:>6.1}", db(a / b))).collect::<String>();
    for (k, &midi) in keys.iter().enumerate() {
        let (g0, p0) = &source_bands[k];
        for ((label, board), spectra) in reduced.iter().zip(&reduced_bands) {
            let (g, p) = &spectra[k];
            println!("{midi:<4} {label:<7} | G {} | P {} | {:>5.1} {:>6.1}", cells(g, g0), cells(p, p0),
                db(board.mass_line(index[k]) / reference.mass_line(index[k])), tilt(p) - tilt(p0));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resonant_unit_force_preserves_absolute_pressure_and_flight_phase() {
        // At resonance, unit modal mass and participation give q/F = i/(2 zeta w^2)
        // using exp(-iwt). A unit area patch lies a quarter and a half wavelength
        // from the two receivers. Its signed pressures are real and imaginary.
        let frequency = SOUND_SPEED_M_S / 4.0;
        let mode = BoardMode { frequency_hz: frequency, damping_ratio: 0.125,
            bridge: [1.0; 88], volume: 1.0 };
        let patch = board_geometry::SurfaceSample { position_m: [0.0; 3],
            area_m2: 1.0, mode_shape: vec![1.0] };
        let board = Board::new(&[mode], None, &[patch], &[[0.0, 0.0, 1.0], [0.0, 0.0, 2.0]], &[frequency]);
        let response = board.responses(&[0], 0, frequency).unwrap().remove(0);
        let scale = AIR_DENSITY_KG_M3 / TAU;
        let expected = [C64::from_re(4.0 * scale), C64::new(0.0, 2.0 * scale)];
        for (actual, expected) in response.pressure_pa_per_n().zip(expected) {
            assert!((actual - expected).norm_sq() < 1e-24);
        }
        let mobility = response.mobility(frequency);
        assert!((mobility.re - 4.0 / (TAU * frequency)).abs() < 1e-12);
        assert!(mobility.im.abs() < 1e-12);
    }

    #[test]
    fn modal_division_matches_projected_dense_solve_for_multiple_keys_and_receivers() {
        let mut modes = [
            BoardMode { frequency_hz: 210.0, damping_ratio: 0.013, bridge: [1.0; 88], volume: 0.0 },
            BoardMode { frequency_hz: 1400.0, damping_ratio: 0.022, bridge: [-0.4; 88], volume: 0.0 },
        ];
        modes[0].bridge[5] = -0.25;
        modes[1].bridge[5] = 0.84;
        let rates = modes.each_ref().map(|m| 2.0 * m.damping_ratio * (TAU * m.frequency_hz));
        let dense = [rates[0], 0.0, 0.0, rates[1]];
        let patches = [
            board_geometry::SurfaceSample { position_m: [0.0; 3], area_m2: 0.6, mode_shape: vec![0.2, -0.9] },
            board_geometry::SurfaceSample { position_m: [0.08, 0.0, 0.0], area_m2: 0.9, mode_shape: vec![0.8, 1.3] },
        ];
        let mics = [[0.1, 0.0, 1.0], [1.0, 0.3, 0.1]];
        let hz = [80.0, 210.0, 800.0, 1400.0, 12000.0];
        let modal = Board::new(&modes, None, &patches, &mics, &hz);
        let projected = Board::new(&modes, Some(&dense), &patches, &mics, &hz);
        let close = |a: C64, b: C64| assert!((a - b).abs() <= 1e-12 * b.abs());
        for (at, &f) in hz.iter().enumerate() {
            let a = modal.responses(&[0, 5], at, f).unwrap();
            let b = projected.responses(&[0, 5], at, f).unwrap();
            for (a, b) in a.iter().zip(&b) {
                close(a.mobility(f), b.mobility(f));
                for (p, q) in a.pressure_pa_per_n().zip(b.pressure_pa_per_n()) { close(p, q); }
            }
        }
    }

    #[test]
    fn exact_pole_refuses_but_representable_tiny_force_ratio_survives() {
        let natural = 1e-155 / TAU;
        let b = 1e-310;
        let mode = BoardMode { frequency_hz: natural, damping_ratio: 0.0, bridge: [b; 88], volume: 0.0 };
        let hz = [natural, natural * 0.5];
        let board = Board::new(&[mode], None, &[], &[], &hz);
        assert!(board.responses(&[0], 0, hz[0]).is_err());
        let response = board.responses(&[0], 1, hz[1]).unwrap().remove(0);
        let denominator = board.lambda[0] - (TAU * hz[1]).powi(2);
        assert!(denominator.recip().is_infinite());
        assert!((response.compliance.re / b - b / denominator).abs() < 1e-12);
        assert_eq!(response.compliance.im, 0.0);
    }

    #[test]
    fn sweep_covers_its_requested_grid_and_rejects_invalid_ranges() {
        let grid = transfer_grid("100,10000,3").unwrap();
        assert_eq!((grid[0], grid[2]), (100.0, 10000.0));
        assert!((grid[1] - 1000.0).abs() < 1e-10);
        for bad in ["0,12000,3", "8000,4000,3", "100,inf,3", "nan,8000,3", "1,8000,1", "1,8000,513", "1,8000,3,"] {
            assert!(transfer_grid(bad).is_err(), "{bad}");
        }
    }
}
