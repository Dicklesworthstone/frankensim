//! Deterministic 3-D Allen–Berkley image-source room & spaced stereo microphone
//! audition observer (bead `frankensim-brass-realism-qbn7x.2`).
//!
//! # Audition-Only Boundary (Operating Rule 2)
//! Outputs of this module are **room-stage audition signals** for listening to
//! solo or ensemble instrument renders in a modelled space. They MUST NOT
//! replace raw calibrated anechoic pressure inside
//! `data/instruments/grade-ledger.jsonl`.
//!
//! # Physical Model
//! - Exact 3-D rectangular shoebox mirror-image lattice (Allen & Berkley 1979):
//!   separates the direct arrival `(sample, gain)` from reflected arrivals so
//!   callers can toggle or adjust reflections independently without regenerating
//!   the room.
//! - Deterministic SplitMix64/Box–Muller scattering jitter on higher-order
//!   bounces (`bounces > 2`, configurable `scatter_sigma`; `0.0` gives exact
//!   specular reciprocity to IEEE-754 rounding).
//! - Optional source bell directivity `D(ka, θ) = 2 J_1(x) / x` with
//!   `x = k a sin(θ)` (baffled circular piston forward-beaming rolloff,
//!   modelling high-frequency off-axis darkening of brass bells).
//! - First-order directional microphone polar pattern `(1 - α) + α cos(φ)`
//!   (`α = 0` omni, `0.5` cardioid, `0.63` supercardioid, `1.0` figure-8).
//! - Click-free time-segmented 2-pole Butterworth low-pass damping representing
//!   cumulative wall & air absorption (filtering each window `[begin..finish)`
//!   across the full remaining buffer `[begin..length)` so no segment-boundary
//!   discontinuity occurs).
//! - Sabine and Eyring `RT60` estimators returned inside [`RoomReceipt`].

#![allow(missing_docs)]

use core::f64::consts::{FRAC_1_SQRT_2, PI, TAU};
use fs_math::det;

/// Distributed normal acceleration, retarded observation and finite screens.
#[path = "room/aperture.rs"]
pub mod aperture;
/// Allocation-free blocks of compact-source images in a rectangular cavity.
#[path = "room/compact.rs"]
pub mod compact;
/// Shared wall counts and mirror coordinates for image-source paths.
#[path = "room/lattice.rs"]
pub mod lattice;
/// Full-aperture first reflections and directional higher images.
#[path = "room/sector.rs"]
pub mod sector;

/// Maximum admitted room impulse response length [s] (guards memory per RULE 1.1).
pub const MAX_IR_SECONDS: f64 = 6.0;
/// Maximum admitted sample rate [Hz].
pub const MAX_SAMPLE_RATE_HZ: u32 = 384_000;

/// Fail-closed validation error for [`RoomSpec`], [`SourcePlacement`], or [`MicPlacement`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RoomError {
    pub detail: String,
}

impl RoomError {
    fn new(detail: impl Into<String>) -> Self {
        Self {
            detail: detail.into(),
        }
    }
}

impl core::fmt::Display for RoomError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(&self.detail)
    }
}

impl std::error::Error for RoomError {}

/// One time-windowed low-pass absorption segment over `[start_s, end_s)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DampingSegment {
    pub start_s: f64,
    pub end_s: f64,
    pub cutoff_hz: f64,
}

/// Rectangular room geometry, speed of sound, per-wall reflection amplitudes,
/// scattering jitter, and progressive high-frequency damping segments.
#[derive(Debug, Clone, PartialEq)]
pub struct RoomSpec {
    /// Interior dimensions `[Lx, Ly, Lz]` [m], all strictly positive.
    pub size_m: [f64; 3],
    /// Amplitude reflection coefficients `[[r_x0, r_xL], [r_y0, r_yL], [r_z0, r_zL]]` in `[0, 1)`.
    pub wall_reflection: [[f64; 2]; 3],
    /// Speed of sound `c` [m/s] (e.g. `343.2` for dry air at `293.15 K`).
    pub sound_speed_m_s: f64,
    /// Duration of the image-source early/mid reflection buffer [s].
    pub ir_seconds: f64,
    /// Relative Gaussian distance jitter applied for `bounces > 2` (`0.0` = exact specular).
    pub scatter_sigma: f64,
    /// Whether to apply 4-tap Lagrange fractional-sample insertion for accurate stereo ITD.
    pub fractional_delay: bool,
    /// Progressive time-windowed low-pass damping bands (empty = flat/undamped reflections).
    pub damping_segments: Vec<DampingSegment>,
    /// Explicit provenance tag (e.g. `"authored-estimate small-club"`).
    pub provenance: String,
}

impl RoomSpec {
    /// Reference small-club audition room (`9.0 x 6.5 x 3.2 m`, carpeted floor,
    /// progressive wall/air damping `9 -> 6 -> 4 -> 2.8 kHz`, `0.9 s` IR).
    #[must_use]
    pub fn small_club() -> Self {
        Self {
            size_m: [9.0, 6.5, 3.2],
            wall_reflection: [[0.88, 0.88], [0.88, 0.85], [0.70, 0.82]],
            sound_speed_m_s: 343.2,
            ir_seconds: 0.9,
            scatter_sigma: 0.012,
            fractional_delay: true,
            damping_segments: vec![
                DampingSegment { start_s: 0.00, end_s: 0.03, cutoff_hz: 9000.0 },
                DampingSegment { start_s: 0.03, end_s: 0.08, cutoff_hz: 6000.0 },
                DampingSegment { start_s: 0.08, end_s: 0.20, cutoff_hz: 4000.0 },
                DampingSegment { start_s: 0.20, end_s: 0.90, cutoff_hz: 2800.0 },
            ],
            provenance: "authored-estimate audition-only small club (never for grading)".into(),
        }
    }

    /// Room interior volume `V = Lx Ly Lz` [m^3].
    #[must_use]
    pub fn volume_m3(&self) -> f64 {
        self.size_m[0] * self.size_m[1] * self.size_m[2]
    }

    /// Total interior surface area `S` [m^2].
    #[must_use]
    pub fn surface_area_m2(&self) -> f64 {
        let [lx, ly, lz] = self.size_m;
        2.0 * (lx * ly + ly * lz + lz * lx)
    }

    /// Equivalent absorption area `A = sum_i S_i (1 - r_i^2)` [m^2 Sabin].
    #[must_use]
    pub fn sabine_absorption_m2(&self) -> f64 {
        let [lx, ly, lz] = self.size_m;
        let areas = [ly * lz, lx * lz, lx * ly];
        let mut total = 0.0;
        for axis in 0..3 {
            let [r0, r1] = self.wall_reflection[axis];
            total += areas[axis] * ((1.0 - r0 * r0) + (1.0 - r1 * r1));
        }
        total
    }

    /// Sabine `RT60 = (24 ln 10 / c) * V / A` [s] (stays finite `> 0` even at `A == S`;
    /// use [`Self::eyring_rt60_s`] for the free-field `RT60 = 0` limit).
    #[must_use]
    pub fn sabine_rt60_s(&self) -> f64 {
        let a = self.sabine_absorption_m2();
        if a <= 0.0 {
            return f64::INFINITY;
        }
        let coeff = (24.0 * det::ln(10.0)) / self.sound_speed_m_s;
        coeff * self.volume_m3() / a
    }

    /// Eyring `RT60 = (24 ln 10 / c) * V / (-S ln(1 - alpha_bar))` [s].
    #[must_use]
    pub fn eyring_rt60_s(&self) -> f64 {
        let s = self.surface_area_m2();
        let alpha_bar = self.sabine_absorption_m2() / s;
        if alpha_bar >= 1.0 - 1e-15 {
            return 0.0;
        }
        if alpha_bar <= 0.0 {
            return f64::INFINITY;
        }
        let coeff = (24.0 * det::ln(10.0)) / self.sound_speed_m_s;
        coeff * self.volume_m3() / (-s * det::ln(1.0 - alpha_bar))
    }

    /// Strict fail-closed validation.
    pub fn validate(&self) -> Result<(), RoomError> {
        for (axis, &dim) in self.size_m.iter().enumerate() {
            if !(dim.is_finite() && dim > 0.0) {
                return Err(RoomError::new(format!(
                    "room dimension axis {axis} must be positive finite, got {dim}"
                )));
            }
        }
        for axis in 0..3 {
            for (side, &r) in self.wall_reflection[axis].iter().enumerate() {
                if !(r.is_finite() && (0.0..1.0).contains(&r)) {
                    return Err(RoomError::new(format!(
                        "wall_reflection[{axis}][{side}] must be in [0, 1), got {r}"
                    )));
                }
            }
        }
        if !(self.sound_speed_m_s.is_finite() && self.sound_speed_m_s > 0.0) {
            return Err(RoomError::new("sound_speed_m_s must be positive finite"));
        }
        if !(self.ir_seconds.is_finite() && self.ir_seconds > 0.0 && self.ir_seconds <= MAX_IR_SECONDS) {
            return Err(RoomError::new(format!(
                "ir_seconds must be in (0, {MAX_IR_SECONDS}], got {}",
                self.ir_seconds
            )));
        }
        if !(self.scatter_sigma.is_finite() && (0.0..=0.25).contains(&self.scatter_sigma)) {
            return Err(RoomError::new("scatter_sigma must be in [0, 0.25]"));
        }
        for (idx, seg) in self.damping_segments.iter().enumerate() {
            if !(seg.start_s.is_finite() && seg.end_s.is_finite() && seg.cutoff_hz.is_finite()) {
                return Err(RoomError::new(format!("damping_segments[{idx}] is non-finite")));
            }
            if seg.start_s < 0.0 || seg.end_s <= seg.start_s {
                return Err(RoomError::new(format!(
                    "damping_segments[{idx}] needs 0 <= start_s < end_s"
                )));
            }
            if seg.cutoff_hz <= 0.0 {
                return Err(RoomError::new(format!(
                    "damping_segments[{idx}].cutoff_hz must be positive"
                )));
            }
            if idx > 0 && seg.start_s < self.damping_segments[idx - 1].end_s {
                return Err(RoomError::new(format!(
                    "damping_segments[{idx}].start_s ({}) overlaps prior segment end ({})",
                    seg.start_s,
                    self.damping_segments[idx - 1].end_s
                )));
            }
        }
        Ok(())
    }

    fn check_inside(&self, pt: [f64; 3], label: &str) -> Result<(), RoomError> {
        for axis in 0..3 {
            let v = pt[axis];
            if !(v.is_finite() && v > 0.0 && v < self.size_m[axis]) {
                return Err(RoomError::new(format!(
                    "{label}[{axis}]={v} must lie strictly inside (0, {})",
                    self.size_m[axis]
                )));
            }
        }
        Ok(())
    }
}

/// Optional baffled-piston forward directivity for an instrument bell.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BellDirectivity {
    /// Bell exit radius `a` [m] (e.g. `0.061` trumpet, `0.155` horn, `0.225` tuba).
    pub bell_radius_m: f64,
    /// Unit aim vector `[dx, dy, dz]` pointing out of the bell.
    pub aim: [f64; 3],
    /// Reference frequency [Hz] for broad-band image weighting (e.g. `1200.0` Hz).
    pub reference_hz: f64,
    /// Minimum diffuse floor `in [0, 1]` preventing complete back-lobe null.
    pub min_gain: f64,
}

impl BellDirectivity {
    /// Evaluate baffled circular piston directivity `|2 J_1(k a sin θ) / (k a sin θ)|`
    /// clamped below by `min_gain`, with smooth rear-hemisphere attenuation.
    #[must_use]
    pub fn gain_for_cos_angle(&self, cos_theta: f64, sound_speed_m_s: f64, freq_hz: f64) -> f64 {
        let c = cos_theta.clamp(-1.0, 1.0);
        let sin_theta = det::sqrt((1.0 - c * c).max(0.0));
        let k = TAU * freq_hz / sound_speed_m_s;
        let x = k * self.bell_radius_m * sin_theta;
        let piston = if x < 1e-6 {
            1.0 - x * x / 8.0
        } else {
            (2.0 * bessel_j1(x) / x).abs()
        };
        // Rear hemisphere diffraction shelter around the bell flare.
        let hemi = if c >= 0.0 {
            1.0
        } else {
            let back = 1.0 + 0.55 * c;
            back.max(0.35)
        };
        (piston * hemi).clamp(self.min_gain, 1.0)
    }

    fn validate(&self) -> Result<[f64; 3], RoomError> {
        if !(self.bell_radius_m.is_finite() && self.bell_radius_m > 0.0) {
            return Err(RoomError::new("bell_radius_m must be positive finite"));
        }
        if !(self.reference_hz.is_finite() && self.reference_hz > 0.0) {
            return Err(RoomError::new("reference_hz must be positive finite"));
        }
        if !(self.min_gain.is_finite() && (0.0..=1.0).contains(&self.min_gain)) {
            return Err(RoomError::new("min_gain must be in [0, 1]"));
        }
        normalize3(self.aim, "bell.aim")
    }
}

/// Source location and optional bell directivity.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SourcePlacement {
    pub position_m: [f64; 3],
    pub directivity: Option<BellDirectivity>,
}

/// First-order microphone polar pattern `(1 - alpha) + alpha * cos(phi)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MicPolar {
    /// Pattern coefficient `alpha in [0, 1]` (`0` = omni, `0.5` = cardioid, `1` = figure-8).
    pub alpha: f64,
    /// Unit aim vector `[dx, dy, dz]` pointing along on-axis `+0°`.
    pub aim: [f64; 3],
}

impl MicPolar {
    #[must_use]
    pub const fn omni() -> Self {
        Self { alpha: 0.0, aim: [1.0, 0.0, 0.0] }
    }

    #[must_use]
    pub const fn cardioid(aim: [f64; 3]) -> Self {
        Self { alpha: 0.5, aim }
    }

    #[must_use]
    pub const fn figure_eight(aim: [f64; 3]) -> Self {
        Self { alpha: 1.0, aim }
    }

    #[must_use]
    pub fn gain_for_cos_angle(&self, cos_phi: f64) -> f64 {
        (1.0 - self.alpha) + self.alpha * cos_phi.clamp(-1.0, 1.0)
    }

    fn validate(&self) -> Result<[f64; 3], RoomError> {
        if !(self.alpha.is_finite() && (0.0..=1.0).contains(&self.alpha)) {
            return Err(RoomError::new("mic polar alpha must be in [0, 1]"));
        }
        if self.alpha == 0.0 {
            return Ok([1.0, 0.0, 0.0]);
        }
        normalize3(self.aim, "mic.aim")
    }
}

/// Microphone position and polar pickup pattern.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MicPlacement {
    pub position_m: [f64; 3],
    pub polar: MicPolar,
}

/// Provenance and summary receipt returned alongside an image-source response.
#[derive(Debug, Clone, PartialEq)]
pub struct RoomReceipt {
    pub audition_only: bool,
    pub sample_rate_hz: u32,
    pub seed: u64,
    pub direct_distance_m: f64,
    pub direct_delay_samples: f64,
    pub direct_gain: f64,
    pub image_count: usize,
    pub sabine_rt60_s: f64,
    pub eyring_rt60_s: f64,
    pub reflected_energy: f64,
    pub provenance: String,
}

/// Split direct + reflected impulse response for one `(source, mic)` pair.
#[derive(Debug, Clone)]
pub struct RoomImpulse {
    /// Exact fractional direct delay [samples].
    pub direct_delay_samples: f64,
    /// Direct path amplitude gain (`source_dir * mic_polar / distance_m`).
    pub direct_gain: f64,
    /// Direct-only FIR kernel (non-zero near `direct_delay_samples`).
    pub direct_ir: Vec<f64>,
    /// Reflected-only IR (`bounces >= 1`), progressively damped.
    pub reflected_ir: Vec<f64>,
    /// Audit/provenance metadata.
    pub receipt: RoomReceipt,
}

/// Deterministic SplitMix64 + Box–Muller normal generator (zero global state).
struct DetRng {
    state: u64,
}

impl DetRng {
    fn new(seed: u64) -> Self {
        Self { state: seed ^ 0x9E37_79B9_7F4A_7C15 }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn uniform(&mut self) -> f64 {
        let top = self.next_u64() >> 11;
        (top as f64) * (1.0 / ((1_u64 << 53) as f64))
    }

    fn normal(&mut self) -> f64 {
        let u1 = (1.0 - self.uniform()).max(1e-15);
        let u2 = self.uniform();
        det::sqrt(-2.0 * det::ln(u1)) * det::cos(TAU * u2)
    }
}

fn normalize3(v: [f64; 3], label: &str) -> Result<[f64; 3], RoomError> {
    if !v.iter().all(|x| x.is_finite()) {
        return Err(RoomError::new(format!("{label} must be finite")));
    }
    let n = det::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    if n <= 1e-15 {
        return Err(RoomError::new(format!("{label} must be non-zero")));
    }
    Ok([v[0] / n, v[1] / n, v[2] / n])
}

/// Deterministic Bessel function `J_1(x)` (series for small `x`, Hankel asymptotic for large `x`).
#[must_use]
pub fn bessel_j1(x: f64) -> f64 {
    let ax = x.abs();
    if ax == 0.0 {
        return 0.0;
    }
    let val = if ax <= 12.0 {
        let half = 0.5 * ax;
        let hh = -half * half;
        let mut term = half;
        let mut sum = term;
        for k in 1..=40 {
            let kf = k as f64;
            term *= hh / (kf * (kf + 1.0));
            sum += term;
            if term.abs() <= 1e-16 * sum.abs() {
                break;
            }
        }
        sum
    } else {
        // Hankel asymptotic expansion (accurate < 1e-10 for x > 12).
        let inv = 1.0 / ax;
        let inv2 = inv * inv;
        let p = 1.0 + 0.117_187_5 * inv2 - 0.144_195_556_640_625 * inv2 * inv2;
        let q = 0.375 * inv - 0.102_539_062_5 * inv * inv2;
        let theta = ax - 0.75 * PI;
        det::sqrt(2.0 / (PI * ax)) * (p * det::cos(theta) - q * det::sin(theta))
    };
    if x < 0.0 { -val } else { val }
}

/// Insert an impulse of amplitude `gain` at fractional sample index `pos`.
fn add_impulse(buf: &mut [f64], pos: f64, gain: f64, fractional: bool) {
    if !fractional {
        let idx = pos.round() as isize;
        if idx >= 0 && (idx as usize) < buf.len() {
            buf[idx as usize] += gain;
        }
        return;
    }
    // 4-tap cubic Lagrange interpolation around `i = floor(pos)` using taps `i-1..=i+2`.
    let base = pos.floor() as isize;
    let f = pos - (base as f64);
    let w_m1 = -f * (f - 1.0) * (f - 2.0) / 6.0;
    let w_0 = (f + 1.0) * (f - 1.0) * (f - 2.0) / 2.0;
    let w_1 = -(f + 1.0) * f * (f - 2.0) / 2.0;
    let w_2 = (f + 1.0) * f * (f - 1.0) / 6.0;
    for (off, w) in [(-1_isize, w_m1), (0, w_0), (1, w_1), (2, w_2)] {
        let idx = base + off;
        if idx >= 0 && (idx as usize) < buf.len() {
            buf[idx as usize] += gain * w;
        }
    }
}

struct AxisImage {
    offset: f64,
    gain: f64,
    bounces: u32,
    flipped: bool,
}

/// Compute the deterministic split direct + reflected 3-D image-source response.
pub fn compute_room_impulse(
    room: &RoomSpec,
    source: SourcePlacement,
    mic: MicPlacement,
    sample_rate_hz: u32,
    seed: u64,
) -> Result<RoomImpulse, RoomError> {
    room.validate()?;
    if sample_rate_hz == 0 || sample_rate_hz > MAX_SAMPLE_RATE_HZ {
        return Err(RoomError::new(format!(
            "sample_rate_hz must be in 1..={MAX_SAMPLE_RATE_HZ}, got {sample_rate_hz}"
        )));
    }
    room.check_inside(source.position_m, "source.position_m")?;
    room.check_inside(mic.position_m, "mic.position_m")?;
    let bell_aim = match source.directivity {
        Some(ref bd) => Some(bd.validate()?),
        None => None,
    };
    let mic_aim = mic.polar.validate()?;

    let direct_vec = [
        mic.position_m[0] - source.position_m[0],
        mic.position_m[1] - source.position_m[1],
        mic.position_m[2] - source.position_m[2],
    ];
    let direct_dist = det::sqrt(
        direct_vec[0] * direct_vec[0]
            + direct_vec[1] * direct_vec[1]
            + direct_vec[2] * direct_vec[2],
    );
    if direct_dist < 1e-4 {
        return Err(RoomError::new("source and mic are coincident (< 0.1 mm apart)"));
    }

    let rate = f64::from(sample_rate_hz);
    let length = (room.ir_seconds * rate).floor() as usize;
    if length < 4 {
        return Err(RoomError::new("ir_seconds is too short for sample_rate_hz"));
    }

    let farthest = room.ir_seconds * room.sound_speed_m_s * (1.0 + 4.0 * room.scatter_sigma);
    let mut axes: [Vec<AxisImage>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for axis in 0..3 {
        let dim = room.size_m[axis];
        let reach = (farthest / (2.0 * dim)).floor() as i32 + 1;
        let [near, far] = room.wall_reflection[axis];
        let list = &mut axes[axis];
        for flipped_i in [0_i32, 1_i32] {
            let flipped = flipped_i == 1;
            let sign = 1.0 - 2.0 * f64::from(flipped_i);
            for n in -reach..=reach {
                let [b_near, b_far] = lattice::wall_hits(n, flipped);
                let gain = det::powi(near, b_near as i32) * det::powi(far, b_far as i32);
                if gain == 0.0 && (b_near + b_far) > 0 {
                    continue;
                }
                let img_coord = sign * source.position_m[axis] + 2.0 * f64::from(n) * dim;
                list.push(AxisImage {
                    offset: img_coord - mic.position_m[axis],
                    gain,
                    bounces: b_near + b_far,
                    flipped,
                });
            }
        }
    }

    // Compute exact direct arrival unconditionally so short `ir_seconds` never zeroes it out.
    let inv_direct = 1.0 / direct_dist;
    let direct_offset = [-direct_vec[0], -direct_vec[1], -direct_vec[2]];
    let direct_cos_mic = (direct_offset[0] * mic_aim[0]
        + direct_offset[1] * mic_aim[1]
        + direct_offset[2] * mic_aim[2])
        * inv_direct;
    let direct_mic_w = mic.polar.gain_for_cos_angle(direct_cos_mic);
    let direct_src_w = match (source.directivity, bell_aim) {
        (Some(bd), Some(aim)) => {
            let cos_src =
                (direct_vec[0] * aim[0] + direct_vec[1] * aim[1] + direct_vec[2] * aim[2])
                    * inv_direct;
            bd.gain_for_cos_angle(cos_src, room.sound_speed_m_s, bd.reference_hz)
        }
        _ => 1.0,
    };
    let direct_delay_samples = (direct_dist / room.sound_speed_m_s) * rate;
    let direct_gain = direct_mic_w * direct_src_w * inv_direct;

    let mut raw_reflected = vec![0.0_f64; length];
    let mut rng = DetRng::new(seed);
    let mut image_count = 0_usize;

    for ix in &axes[0] {
        for iy in &axes[1] {
            let xy2 = ix.offset * ix.offset + iy.offset * iy.offset;
            if xy2 > farthest * farthest {
                continue;
            }
            for iz in &axes[2] {
                let bounces = ix.bounces + iy.bounces + iz.bounces;
                if bounces == 0 {
                    continue;
                }
                let base_gain = ix.gain * iy.gain * iz.gain;
                if base_gain == 0.0 {
                    continue;
                }
                let dist = det::sqrt(xy2 + iz.offset * iz.offset);
                if dist > farthest || dist <= 0.0 {
                    continue;
                }
                // Ray from image -> mic is `-offset / dist`; ray from mic -> image is `+offset / dist`.
                let inv_d = 1.0 / dist;
                let cos_mic = (ix.offset * mic_aim[0] + iy.offset * mic_aim[1] + iz.offset * mic_aim[2]) * inv_d;
                let mic_w = mic.polar.gain_for_cos_angle(cos_mic);

                let src_w = match (source.directivity, bell_aim) {
                    (Some(bd), Some(aim)) => {
                        // Mirror the bell aim vector across flipped axes.
                        let ax = if ix.flipped { -aim[0] } else { aim[0] };
                        let ay = if iy.flipped { -aim[1] } else { aim[1] };
                        let az = if iz.flipped { -aim[2] } else { aim[2] };
                        let cos_src = -(ix.offset * ax + iy.offset * ay + iz.offset * az) * inv_d;
                        bd.gain_for_cos_angle(cos_src, room.sound_speed_m_s, bd.reference_hz)
                    }
                    _ => 1.0,
                };

                let total_gain = base_gain * mic_w * src_w * inv_d;
                let jittered_dist = if bounces > 2 && room.scatter_sigma > 0.0 {
                    (dist * (1.0 + room.scatter_sigma * rng.normal())).max(direct_dist)
                } else {
                    dist
                };
                let arrival = (jittered_dist / room.sound_speed_m_s) * rate;
                if arrival < (length as f64) {
                    add_impulse(&mut raw_reflected, arrival, total_gain, room.fractional_delay);
                    image_count += 1;
                }
            }
        }
    }

    let direct_len = (direct_delay_samples.ceil() as usize + 4).max(4);
    let mut direct_ir = vec![0.0_f64; direct_len];
    add_impulse(&mut direct_ir, direct_delay_samples, direct_gain, room.fractional_delay);

    // Click-free time-segmented 2-pole Butterworth low-pass damping:
    // each segment filters `[begin..finish)` into the full remaining tail `[begin..length)`.
    // Any gap before/between segments passes through raw (zero silently dropped reflections),
    // and the final segment extends to `length` if `ir_seconds` exceeds its declared `end_s`.
    let reflected_ir = if room.damping_segments.is_empty() {
        raw_reflected
    } else {
        let mut out = vec![0.0_f64; length];
        let mut cursor = 0_usize;
        let seg_count = room.damping_segments.len();
        for (seg_idx, seg) in room.damping_segments.iter().enumerate() {
            let begin = ((seg.start_s * rate).floor() as usize).min(length);
            if begin > cursor {
                for i in cursor..begin {
                    out[i] += raw_reflected[i];
                }
            }
            let raw_finish = ((seg.end_s * rate).floor() as usize).min(length);
            let finish = if seg_idx + 1 == seg_count && raw_finish < length {
                length
            } else {
                raw_finish
            };
            if begin >= finish {
                cursor = cursor.max(finish);
                continue;
            }
            cursor = finish;
            let fc = seg.cutoff_hz.min(0.45 * rate);
            let w = TAU * fc / rate;
            let (sin_w, cos_w) = det::sin_cos(w);
            let alpha = sin_w * FRAC_1_SQRT_2;
            let a0 = 1.0 + alpha;
            let b0 = 0.5 * (1.0 - cos_w) / a0;
            let b1 = (1.0 - cos_w) / a0;
            let a1 = -2.0 * cos_w / a0;
            let a2 = (1.0 - alpha) / a0;
            let (mut x1, mut x2, mut y1, mut y2) = (0.0, 0.0, 0.0, 0.0);
            for i in begin..length {
                let x = if i < finish { raw_reflected[i] } else { 0.0 };
                let y = b0 * x + b1 * x1 + b0 * x2 - a1 * y1 - a2 * y2;
                x2 = x1;
                x1 = x;
                y2 = y1;
                y1 = y;
                out[i] += y;
            }
        }
        out
    };

    let reflected_energy = reflected_ir.iter().map(|v| v * v).sum();
    let receipt = RoomReceipt {
        audition_only: true,
        sample_rate_hz,
        seed,
        direct_distance_m: direct_dist,
        direct_delay_samples,
        direct_gain,
        image_count,
        sabine_rt60_s: room.sabine_rt60_s(),
        eyring_rt60_s: room.eyring_rt60_s(),
        reflected_energy,
        provenance: room.provenance.clone(),
    };

    Ok(RoomImpulse {
        direct_delay_samples,
        direct_gain,
        direct_ir,
        reflected_ir,
        receipt,
    })
}

/// Deterministic band-limited exponential diffuse late-reverb tail (unit L2 energy: `sum h[n]^2 == 1`).
pub fn generate_late_tail(
    rt60_s: f64,
    predelay_s: f64,
    low_cut_hz: f64,
    high_cut_hz: f64,
    sample_rate_hz: u32,
    seed: u64,
) -> Result<Vec<f64>, RoomError> {
    if !(rt60_s.is_finite() && rt60_s > 0.0 && rt60_s <= MAX_IR_SECONDS) {
        return Err(RoomError::new("rt60_s must be in (0, MAX_IR_SECONDS]"));
    }
    if !(predelay_s.is_finite() && predelay_s >= 0.0 && predelay_s <= MAX_IR_SECONDS) {
        return Err(RoomError::new("predelay_s must be in [0, MAX_IR_SECONDS]"));
    }
    if !(low_cut_hz.is_finite() && high_cut_hz.is_finite() && low_cut_hz > 0.0 && high_cut_hz > low_cut_hz) {
        return Err(RoomError::new("need 0 < low_cut_hz < high_cut_hz"));
    }
    if sample_rate_hz == 0 || sample_rate_hz > MAX_SAMPLE_RATE_HZ {
        return Err(RoomError::new("invalid sample_rate_hz"));
    }
    let rate = f64::from(sample_rate_hz);
    let len = ((rt60_s * 1.2 + predelay_s) * rate).floor() as usize;
    let mut tail = vec![0.0_f64; len.max(1)];
    let lc = 1.0 - det::exp(-TAU * low_cut_hz.min(0.45 * rate) / rate);
    let hc = 1.0 - det::exp(-TAU * high_cut_hz.min(0.45 * rate) / rate);
    let decay = det::ln(1000.0) / rt60_s; // -60 dB amplitude = 1/1000
    let mut rng = DetRng::new(seed);
    let (mut low, mut high, mut energy) = (0.0, 0.0, 0.0);
    for (i, slot) in tail.iter_mut().enumerate() {
        high += (rng.normal() - high) * hc;
        low += (high - low) * lc;
        let t = (i as f64) / rate - predelay_s;
        if t >= 0.0 {
            let v = (high - low) * det::exp(-decay * t);
            *slot = v;
            energy += v * v;
        }
    }
    if energy > 0.0 {
        let inv = 1.0 / det::sqrt(energy);
        for slot in &mut tail {
            *slot *= inv;
        }
    }
    Ok(tail)
}

/// Convolve one mono source signal `mono` into an existing stereo `(left, right)` bus
/// with separate `direct_scale` and `reflection_scale` gains (time-domain exact).
pub fn accumulate_stereo_stem(
    mono: &[f64],
    left_ir: &RoomImpulse,
    right_ir: &RoomImpulse,
    direct_scale: f64,
    reflection_scale: f64,
    left_out: &mut [f64],
    right_out: &mut [f64],
) {
    accumulate_fir(mono, &left_ir.direct_ir, direct_scale, left_out);
    accumulate_fir(mono, &right_ir.direct_ir, direct_scale, right_out);
    if reflection_scale != 0.0 {
        accumulate_fir(mono, &left_ir.reflected_ir, reflection_scale, left_out);
        accumulate_fir(mono, &right_ir.reflected_ir, reflection_scale, right_out);
    }
}

fn accumulate_fir(input: &[f64], ir: &[f64], scale: f64, out: &mut [f64]) {
    if scale == 0.0 || input.is_empty() || ir.is_empty() || out.is_empty() {
        return;
    }
    let out_len = out.len();
    for (k, &h) in ir.iter().enumerate() {
        if h == 0.0 || k >= out_len {
            continue;
        }
        let hs = h * scale;
        let max_n = input.len().min(out_len - k);
        for n in 0..max_n {
            out[n + k] += input[n] * hs;
        }
    }
}

/// Mix a multi-voice ensemble (`(mono_signal, placement)`) into a spaced stereo pair.
pub fn mix_ensemble_stereo(
    room: &RoomSpec,
    mics: [MicPlacement; 2],
    voices: &[(&[f64], SourcePlacement)],
    direct_scale: f64,
    reflection_scale: f64,
    sample_rate_hz: u32,
    base_seed: u64,
) -> Result<(Vec<f64>, Vec<f64>, Vec<RoomReceipt>), RoomError> {
    room.validate()?;
    if sample_rate_hz == 0 || sample_rate_hz > MAX_SAMPLE_RATE_HZ {
        return Err(RoomError::new(format!(
            "sample_rate_hz must be in 1..={MAX_SAMPLE_RATE_HZ}, got {sample_rate_hz}"
        )));
    }
    if !(direct_scale.is_finite() && reflection_scale.is_finite()) {
        return Err(RoomError::new("direct_scale and reflection_scale must be finite"));
    }
    for (idx, mic) in mics.iter().enumerate() {
        room.check_inside(mic.position_m, if idx == 0 { "mics[0].position_m" } else { "mics[1].position_m" })?;
        mic.polar.validate()?;
    }
    let ir_len = (room.ir_seconds * f64::from(sample_rate_hz)).floor() as usize;
    let mut pairs = Vec::with_capacity(voices.len());
    let mut total = ir_len;
    for (idx, &(sig, src)) in voices.iter().enumerate() {
        let seed_l = base_seed.wrapping_add((idx as u64) * 2 + 1);
        let seed_r = base_seed.wrapping_add((idx as u64) * 2 + 2);
        let ir_l = compute_room_impulse(room, src, mics[0], sample_rate_hz, seed_l)?;
        let ir_r = compute_room_impulse(room, src, mics[1], sample_rate_hz, seed_r)?;
        let needed = sig.len()
            + ir_l
                .reflected_ir
                .len()
                .max(ir_l.direct_ir.len())
                .max(ir_r.direct_ir.len());
        if needed > total {
            total = needed;
        }
        pairs.push((sig, ir_l, ir_r));
    }
    let mut left = vec![0.0_f64; total];
    let mut right = vec![0.0_f64; total];
    let mut receipts = Vec::with_capacity(voices.len() * 2);
    for (sig, ir_l, ir_r) in pairs {
        accumulate_stereo_stem(
            sig,
            &ir_l,
            &ir_r,
            direct_scale,
            reflection_scale,
            &mut left,
            &mut right,
        );
        receipts.push(ir_l.receipt);
        receipts.push(ir_r.receipt);
    }
    Ok((left, right, receipts))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn free_field_has_zero_reflections_and_exact_direct_delay_and_gain() {
        let room = RoomSpec {
            size_m: [10.0, 8.0, 4.0],
            wall_reflection: [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
            sound_speed_m_s: 340.0,
            ir_seconds: 0.2,
            scatter_sigma: 0.0,
            fractional_delay: false,
            damping_segments: vec![],
            provenance: "free-field oracle".into(),
        };
        let src = SourcePlacement { position_m: [2.0, 4.0, 1.5], directivity: None };
        let mic = MicPlacement { position_m: [5.4, 4.0, 1.5], polar: MicPolar::omni() };
        let ir = compute_room_impulse(&room, src, mic, 10_000, 1).unwrap();
        assert!(ir.receipt.audition_only);
        assert_eq!(ir.receipt.image_count, 0);
        assert_eq!(ir.receipt.reflected_energy, 0.0);
        assert!((ir.direct_delay_samples - 100.0).abs() <= 1e-12); // 3.4 m / 340 m/s * 10 kHz = 100
        assert!((ir.direct_gain - (1.0 / 3.4)).abs() <= 1e-14);
        assert_eq!(room.eyring_rt60_s(), 0.0);
    }

    #[test]
    fn specular_omni_room_obeys_acoustic_reciprocity_to_machine_precision() {
        let room = RoomSpec {
            size_m: [6.0, 5.0, 3.0],
            wall_reflection: [[0.8, 0.75], [0.82, 0.7], [0.65, 0.85]],
            sound_speed_m_s: 343.0,
            ir_seconds: 0.12,
            scatter_sigma: 0.0,
            fractional_delay: true,
            damping_segments: vec![
                DampingSegment { start_s: 0.0, end_s: 0.04, cutoff_hz: 6000.0 },
                DampingSegment { start_s: 0.04, end_s: 0.12, cutoff_hz: 3000.0 },
            ],
            provenance: "reciprocity oracle".into(),
        };
        let a = [1.3, 2.1, 1.1];
        let b = [4.2, 3.4, 1.7];
        let ab = compute_room_impulse(
            &room,
            SourcePlacement { position_m: a, directivity: None },
            MicPlacement { position_m: b, polar: MicPolar::omni() },
            24_000,
            7,
        )
        .unwrap();
        let ba = compute_room_impulse(
            &room,
            SourcePlacement { position_m: b, directivity: None },
            MicPlacement { position_m: a, polar: MicPolar::omni() },
            24_000,
            7,
        )
        .unwrap();
        assert!((ab.direct_delay_samples - ba.direct_delay_samples).abs() <= 1e-13);
        assert!((ab.direct_gain - ba.direct_gain).abs() <= 1e-14);
        let max_diff = ab
            .reflected_ir
            .iter()
            .zip(&ba.reflected_ir)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_diff <= 1e-13, "reciprocity max_diff={max_diff}");
    }

    #[test]
    fn single_wall_reflection_matches_analytic_mirror_distance_and_gain() {
        let r_wall = 0.72;
        let room = RoomSpec {
            size_m: [10.0, 10.0, 10.0],
            wall_reflection: [[r_wall, 0.0], [0.0, 0.0], [0.0, 0.0]],
            sound_speed_m_s: 340.0,
            ir_seconds: 0.08,
            scatter_sigma: 0.0,
            fractional_delay: false,
            damping_segments: vec![],
            provenance: "single-wall oracle".into(),
        };
        let src = SourcePlacement { position_m: [1.0, 5.0, 5.0], directivity: None };
        let mic = MicPlacement { position_m: [2.4, 5.0, 5.0], polar: MicPolar::omni() };
        // Mirror of x=1 across x=0 is x=-1 -> distance to x=2.4 is 3.4 m -> sample 100 at 10 kHz.
        let ir = compute_room_impulse(&room, src, mic, 10_000, 1).unwrap();
        assert_eq!(ir.receipt.image_count, 1);
        assert!((ir.reflected_ir[100] - r_wall / 3.4).abs() <= 1e-14);
    }

    #[test]
    fn bell_directivity_and_mic_polar_patterns_obey_physical_limits() {
        let trumpet_bell = BellDirectivity {
            bell_radius_m: 0.0611,
            aim: [1.0, 0.0, 0.0],
            reference_hz: 3000.0,
            min_gain: 0.05,
        };
        // Low frequency (ka << 1) approaches omnidirectional forward gain ~1.
        let g_low_side = trumpet_bell.gain_for_cos_angle(0.0, 343.2, 100.0);
        assert!(g_low_side > 0.99, "g_low_side={g_low_side}");
        // High frequency (3 kHz) beams forward strongly compared to 90 deg off-axis.
        let g_hi_axis = trumpet_bell.gain_for_cos_angle(1.0, 343.2, 3000.0);
        let g_hi_side = trumpet_bell.gain_for_cos_angle(0.0, 343.2, 3000.0);
        assert!((g_hi_axis - 1.0).abs() <= 1e-12);
        assert!(g_hi_side < 0.45, "expected off-axis darkening, got {g_hi_side}");

        // Cardioid rear null at 180 deg; figure-8 side null at 90 deg.
        let card = MicPolar::cardioid([1.0, 0.0, 0.0]);
        assert!(card.gain_for_cos_angle(-1.0).abs() <= 1e-15);
        assert!((card.gain_for_cos_angle(0.0) - 0.5).abs() <= 1e-15);
        let fig8 = MicPolar::figure_eight([1.0, 0.0, 0.0]);
        assert!(fig8.gain_for_cos_angle(0.0).abs() <= 1e-15);
    }

    #[test]
    fn determinism_decay_late_tail_and_brass_quintet_stereo_itd() {
        let mut room = RoomSpec::small_club();
        room.ir_seconds = 0.25;
        room.damping_segments.last_mut().unwrap().end_s = 0.25;
        let mics = [
            MicPlacement { position_m: [5.0, 2.95, 1.4], polar: MicPolar::cardioid([-1.0, 0.0, 0.0]) },
            MicPlacement { position_m: [5.0, 3.65, 1.4], polar: MicPolar::cardioid([-1.0, 0.0, 0.0]) },
        ];
        let left_tpt = SourcePlacement {
            position_m: [3.5, 2.0, 1.5],
            directivity: Some(BellDirectivity {
                bell_radius_m: 0.061,
                aim: [1.0, 0.0, 0.0],
                reference_hz: 1800.0,
                min_gain: 0.1,
            }),
        };
        let ir1 = compute_room_impulse(&room, left_tpt, mics[0], 16_000, 99).unwrap();
        let ir2 = compute_room_impulse(&room, left_tpt, mics[0], 16_000, 99).unwrap();
        assert_eq!(ir1.reflected_ir, ir2.reflected_ir);
        assert!(ir1.receipt.sabine_rt60_s > 0.2 && ir1.receipt.eyring_rt60_s < ir1.receipt.sabine_rt60_s);

        // Energy decays from early quarter to final quarter.
        let n = ir1.reflected_ir.len();
        let e_early: f64 = ir1.reflected_ir[..n / 4].iter().map(|v| v * v).sum();
        let e_late: f64 = ir1.reflected_ir[3 * n / 4..].iter().map(|v| v * v).sum();
        assert!(e_early > e_late * 2.0, "early={e_early}, late={e_late}");

        // Late diffuse tail is normalized to unit energy and deterministic.
        let t1 = generate_late_tail(1.0, 0.03, 250.0, 5500.0, 16_000, 12).unwrap();
        let t2 = generate_late_tail(1.0, 0.03, 250.0, 5500.0, 16_000, 12).unwrap();
        assert_eq!(t1, t2);
        let te: f64 = t1.iter().map(|v| v * v).sum();
        assert!((te - 1.0).abs() <= 1e-12, "tail energy={te}");

        // Left-placed trumpet arrives earlier and louder at left mic (y=2.95) than right mic (y=3.65).
        let pulse = vec![1.0, 0.0, 0.0, 0.0];
        let (l, r, recs) =
            mix_ensemble_stereo(&room, mics, &[(&pulse, left_tpt)], 1.0, 0.6, 16_000, 7).unwrap();
        assert_eq!(recs.len(), 2);
        assert!(recs[0].direct_delay_samples < recs[1].direct_delay_samples);
        assert!(recs[0].direct_gain > recs[1].direct_gain);
        assert!(l.iter().all(|x| x.is_finite()) && r.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn fail_closed_refusals() {
        let mut bad = RoomSpec::small_club();
        bad.wall_reflection[0][0] = 1.0;
        let s = SourcePlacement { position_m: [1.0, 1.0, 1.0], directivity: None };
        let m = MicPlacement { position_m: [2.0, 2.0, 1.0], polar: MicPolar::omni() };
        assert!(compute_room_impulse(&bad, s, m, 48_000, 1).is_err());

        let good = RoomSpec::small_club();
        let out_s = SourcePlacement { position_m: [9.5, 1.0, 1.0], directivity: None };
        assert!(compute_room_impulse(&good, out_s, m, 48_000, 1).is_err());
        assert!(compute_room_impulse(&good, s, MicPlacement { position_m: s.position_m, polar: MicPolar::omni() }, 48_000, 1).is_err());

        // Overlapping damping segments must refuse.
        let mut overlap = RoomSpec::small_club();
        overlap.damping_segments = vec![
            DampingSegment { start_s: 0.0, end_s: 0.05, cutoff_hz: 6000.0 },
            DampingSegment { start_s: 0.04, end_s: 0.10, cutoff_hz: 3000.0 },
        ];
        assert!(overlap.validate().is_err());

        // Excessive predelay in generate_late_tail must refuse (OOM guard).
        assert!(generate_late_tail(0.5, MAX_IR_SECONDS + 1.0, 200.0, 4000.0, 16_000, 1).is_err());

        // Empty ensemble still validates room, mics, and non-finite scales.
        assert!(mix_ensemble_stereo(&bad, [m, m], &[], 1.0, 1.0, 16_000, 1).is_err());
        assert!(mix_ensemble_stereo(&good, [m, m], &[], f64::NAN, 1.0, 16_000, 1).is_err());
    }

    #[test]
    fn short_ir_preserves_direct_arrival_and_bessel_j1_is_continuous_at_12() {
        // Direct distance 6.8 m at 340 m/s = 0.02 s, longer than ir_seconds = 0.005 s.
        let mut room = RoomSpec::small_club();
        room.size_m = [10.0, 6.0, 4.0];
        room.sound_speed_m_s = 340.0;
        room.ir_seconds = 0.005;
        room.scatter_sigma = 0.0;
        room.damping_segments.clear();
        let src = SourcePlacement { position_m: [1.0, 3.0, 2.0], directivity: None };
        let mic = MicPlacement { position_m: [7.8, 3.0, 2.0], polar: MicPolar::omni() };
        let ir = compute_room_impulse(&room, src, mic, 10_000, 1).unwrap();
        assert!((ir.direct_delay_samples - 200.0).abs() <= 1e-12);
        assert!((ir.direct_gain - (1.0 / 6.8)).abs() <= 1e-14);
        let pulse = [1.0];
        let (l, _r, _) = mix_ensemble_stereo(&room, [mic, mic], &[(&pulse, src)], 1.0, 0.0, 10_000, 1).unwrap();
        assert!(l.len() > 200 && (l[200] - (1.0 / 6.8)).abs() <= 1e-12);

        // Extended ir_seconds past last damping segment keeps tail reflections alive.
        let mut ext = RoomSpec::small_club();
        ext.ir_seconds = 0.25;
        ext.damping_segments = vec![DampingSegment { start_s: 0.0, end_s: 0.04, cutoff_hz: 5000.0 }];
        let ir_ext = compute_room_impulse(&ext, src, mic, 8_000, 3).unwrap();
        let late_e: f64 = ir_ext.reflected_ir[800..].iter().map(|v| v * v).sum();
        assert!(late_e > 0.0, "tail after segment end_s must not be silently zeroed");

        // Series vs Hankel asymptotic continuity of bessel_j1 across x = 12.0.
        let j_lo = bessel_j1(12.0 - 1e-9);
        let j_hi = bessel_j1(12.0 + 1e-9);
        assert!((j_lo - j_hi).abs() < 1e-8, "j_lo={j_lo}, j_hi={j_hi}");
    }
}
