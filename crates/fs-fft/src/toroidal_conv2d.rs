//! Generic 2D planned radix-2 FFT toroidal convolution and continuous
//! isotropic-kernel reaction-diffusion / Lenia field stepper.
//!
//! Computes exact 2D circular convolutions `K * a` in `O(N² log N)` using
//! precomputed twiddle/bit-reversal tables, cache-line-padded row strides,
//! cache-blocked square transposes, and a transpose-sparing two-pass half-FFT
//! path for transpose-symmetric (`k(x, y) = k(y, x)`) kernels.
//!
//! Consolidated from the legacy single-demo `fs-lenia-wasm` crate into
//! FrankenSim's universal `fs-fft` transform crate.

use core::fmt::Write as _;

/// Kernel identifier for deterministic provenance envelopes.
pub const KERNEL_VERSION: &str = "fs-fft::toroidal_conv2d 0.2.0";

const LUT_SIZE: usize = 2048;

/// Row padding for FFT working planes in `f64` slots (one cache line) to avoid
/// power-of-two cache-set aliasing during square transposes.
pub const ROW_PAD: usize = 8;

/// Typed refusal returned on invalid toroidal convolution or stepper inputs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToroidalConvRefusal {
    /// Stable machine-readable refusal code.
    pub code: &'static str,
    /// Human-readable diagnostic message.
    pub message: String,
    /// Ordered remediation hints.
    pub ranked_repairs: Vec<&'static str>,
}

fn escape_json_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

impl ToroidalConvRefusal {
    /// Render the refusal as a canonical JSON envelope.
    #[must_use]
    pub fn to_json(&self) -> String {
        let repairs: Vec<String> = self
            .ranked_repairs
            .iter()
            .map(|r| format!("\"{}\"", escape_json_string(r)))
            .collect();
        format!(
            "{{\"refusal\":{{\"code\":\"{}\",\"message\":\"{}\",\"ranked_repairs\":[{}]}}}}",
            self.code,
            escape_json_string(&self.message),
            repairs.join(",")
        )
    }
}

/// Precomputed radix-2 Cooley-Tukey plan with bit-reversal and per-stage twiddle tables.
#[derive(Debug, Clone)]
pub struct Radix2Plan {
    n: usize,
    bitrev: Vec<u32>,
    tw_re: Vec<f64>,
    tw_im: Vec<f64>,
}

impl Radix2Plan {
    /// Construct a plan for power-of-two transform length `n >= 2`.
    #[must_use]
    pub fn new(n: usize) -> Self {
        debug_assert!(n.is_power_of_two() && n >= 2);
        let mut bitrev = vec![0u32; n];
        let mut j = 0usize;
        for slot in bitrev.iter_mut().skip(1) {
            let mut bit = n >> 1;
            while j & bit != 0 {
                j ^= bit;
                bit >>= 1;
            }
            j |= bit;
            *slot = j as u32;
        }
        let mut tw_re = Vec::with_capacity(n - 1);
        let mut tw_im = Vec::with_capacity(n - 1);
        let mut len = 2usize;
        while len <= n {
            let half = len / 2;
            for k in 0..half {
                let angle = -core::f64::consts::TAU * k as f64 / len as f64;
                tw_re.push(angle.cos());
                tw_im.push(angle.sin());
            }
            len <<= 1;
        }
        Self {
            n,
            bitrev,
            tw_re,
            tw_im,
        }
    }

    /// Transform length `n`.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.n
    }

    /// Always `false` since `n >= 2`.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// Execute an in-place forward (`invert = false`) or inverse (`invert = true`) 1D FFT.
    pub fn fft(&self, re: &mut [f64], im: &mut [f64], invert: bool) {
        let n = self.n;
        debug_assert!(re.len() == n && im.len() == n);

        for i in 1..n {
            let j = self.bitrev[i] as usize;
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }

        let mut tw_base = 0usize;
        let mut len = 2usize;
        while len <= n {
            let half = len / 2;
            let mut block = 0usize;
            while block < n {
                for k in 0..half {
                    let w_re = self.tw_re[tw_base + k];
                    let w_im = if invert {
                        -self.tw_im[tw_base + k]
                    } else {
                        self.tw_im[tw_base + k]
                    };
                    let a = block + k;
                    let b = a + half;
                    let u_re = re[a];
                    let u_im = im[a];
                    let v_re = re[b] * w_re - im[b] * w_im;
                    let v_im = re[b] * w_im + im[b] * w_re;
                    re[a] = u_re + v_re;
                    im[a] = u_im + v_im;
                    re[b] = u_re - v_re;
                    im[b] = u_im - v_im;
                }
                block += len;
            }
            tw_base += half;
            len <<= 1;
        }

        if invert {
            let inv = 1.0 / n as f64;
            for v in re.iter_mut() {
                *v *= inv;
            }
            for v in im.iter_mut() {
                *v *= inv;
            }
        }
    }
}

/// Cache-blocked in-place square transpose of the `n × n` prefix of a `stride`-row plane.
pub fn transpose_square(m: &mut [f64], n: usize, stride: usize) {
    const B: usize = 32;
    let mut ii = 0usize;
    while ii < n {
        let i_end = (ii + B).min(n);
        for i in ii..i_end {
            for j in (i + 1)..i_end {
                m.swap(i * stride + j, j * stride + i);
            }
        }
        let mut jj = i_end;
        while jj < n {
            let j_end = (jj + B).min(n);
            for i in ii..i_end {
                for j in jj..j_end {
                    m.swap(i * stride + j, j * stride + i);
                }
            }
            jj += B;
        }
        ii += B;
    }
}

/// Transpose-sparing half of a 2D FFT: FFT rows, transpose, FFT rows again.
pub fn fft2d_half(
    re: &mut [f64],
    im: &mut [f64],
    n: usize,
    stride: usize,
    invert: bool,
    plan: &Radix2Plan,
) {
    for row in 0..n {
        let start = row * stride;
        plan.fft(&mut re[start..start + n], &mut im[start..start + n], invert);
    }
    transpose_square(re, n, stride);
    transpose_square(im, n, stride);
    for row in 0..n {
        let start = row * stride;
        plan.fft(&mut re[start..start + n], &mut im[start..start + n], invert);
    }
}

/// Full 2D FFT preserving spatial orientation.
pub fn fft2d(
    re: &mut [f64],
    im: &mut [f64],
    n: usize,
    stride: usize,
    invert: bool,
    plan: &Radix2Plan,
) {
    fft2d_half(re, im, n, stride, invert, plan);
    transpose_square(re, n, stride);
    transpose_square(im, n, stride);
}

/// Toroidal 2D scalar field coupled to an FFT-diagonalized isotropic ring kernel
/// and Gaussian growth mapping (`a <- clamp(a + dt * G(K * a), 0, 1)`).
#[derive(Debug, Clone)]
pub struct ToroidalFieldCore {
    /// Grid side length (power of two).
    pub n: usize,
    /// Padded row-to-row stride of spectral working buffers (`n + ROW_PAD`).
    pub stride: usize,
    /// Ring kernel support radius in grid cells.
    pub radius: f64,
    /// Dense `n × n` scalar field values in `[0, 1]`.
    pub field: Vec<f64>,
    /// Spectral real scratch buffer (holds `K * a` in its `n × n` prefix after [`Self::convolve`]).
    pub re: Vec<f64>,
    im: Vec<f64>,
    plan: Radix2Plan,
    kr: Vec<f64>,
    ki: Vec<f64>,
    lut: Vec<f64>,
    lut_key: Option<(u64, u64)>,
}

impl ToroidalFieldCore {
    /// Allocate a toroidal `n × n` field with normalized radial Gaussian ring kernel.
    #[must_use]
    pub fn new_ring_kernel(n: usize, radius: f64, ring_r0: f64, ring_sigma: f64) -> Self {
        let stride = n + ROW_PAD;
        let padded = n * stride;
        let plan = Radix2Plan::new(n);
        let mut kr = vec![0.0_f64; padded];
        let mut ki = vec![0.0_f64; padded];

        let mut total = 0.0_f64;
        for y in 0..n {
            let dy = if y > n / 2 {
                (n - y) as f64
            } else {
                y as f64
            };
            for x in 0..n {
                let dx = if x > n / 2 {
                    (n - x) as f64
                } else {
                    x as f64
                };
                let dist = (dx * dx + dy * dy).sqrt();
                if dist <= radius {
                    let d = (dist / radius - ring_r0) / ring_sigma;
                    let w = (-0.5 * d * d).exp();
                    kr[y * stride + x] = w;
                    total += w;
                }
            }
        }
        let inv_total = 1.0 / total.max(f64::MIN_POSITIVE);
        for w in &mut kr {
            *w *= inv_total;
        }
        fft2d(&mut kr, &mut ki, n, stride, false, &plan);

        Self {
            n,
            stride,
            radius,
            field: vec![0.0; n * n],
            re: vec![0.0; padded],
            im: vec![0.0; padded],
            plan,
            kr,
            ki,
            lut: vec![0.0; LUT_SIZE + 1],
            lut_key: None,
        }
    }

    /// Zero all cells of the scalar field.
    pub fn clear(&mut self) {
        self.field.fill(0.0);
    }

    /// Additively seed a hollow Gaussian ring centered at `(cx, cy)` in grid coordinates.
    pub fn seed_ring(
        &mut self,
        cx: f64,
        cy: f64,
        radius: f64,
        ring_frac: f64,
        width: f64,
        intensity: f64,
    ) {
        let n = self.n as i64;
        let r = radius.ceil() as i64;
        let cxi = cx.round() as i64;
        let cyi = cy.round() as i64;
        for dy in -r..=r {
            for dx in -r..=r {
                let dist = ((dx * dx + dy * dy) as f64).sqrt();
                if dist <= radius {
                    let x = ((cxi + dx) % n + n) % n;
                    let y = ((cyi + dy) % n + n) % n;
                    let arg = (dist - radius * ring_frac) / width;
                    let ring = (-arg * arg).exp();
                    let idx = (y * n + x) as usize;
                    self.field[idx] = (self.field[idx] + ring * intensity).min(1.0);
                }
            }
        }
    }

    fn rebuild_lut(&mut self, mu: f64, sigma: f64) {
        let key = (mu.to_bits(), sigma.to_bits());
        if self.lut_key == Some(key) {
            return;
        }
        let inv_sigma = 1.0 / sigma.max(1e-4);
        for (i, slot) in self.lut.iter_mut().enumerate() {
            let u = i as f64 / LUT_SIZE as f64;
            let d = (u - mu) * inv_sigma;
            *slot = 2.0 * (-0.5 * d * d).exp() - 1.0;
        }
        self.lut_key = Some(key);
    }

    /// Compute the exact toroidal convolution `u = K * field` into `self.re`.
    pub fn convolve(&mut self) {
        let n = self.n;
        let stride = self.stride;
        for row in 0..n {
            self.re[row * stride..row * stride + n]
                .copy_from_slice(&self.field[row * n..row * n + n]);
        }
        self.im.fill(0.0);
        fft2d_half(&mut self.re, &mut self.im, n, stride, false, &self.plan);
        for row in 0..n {
            let base = row * stride;
            for i in base..base + n {
                let ar = self.re[i];
                let ai = self.im[i];
                let br = self.kr[i];
                let bi = self.ki[i];
                self.re[i] = ar * br - ai * bi;
                self.im[i] = ar * bi + ai * br;
            }
        }
        fft2d_half(&mut self.re, &mut self.im, n, stride, true, &self.plan);
    }

    /// Advance one explicit Euler step and return `(interface_fraction, mean_mass)`.
    pub fn step(&mut self, mu: f64, sigma: f64, dt: f64) -> (f64, f64) {
        self.rebuild_lut(mu, sigma);
        self.convolve();

        let n = self.n;
        let stride = self.stride;
        let cells = n * n;
        let scale = LUT_SIZE as f64;
        let mut active = 0usize;
        let mut mass = 0.0_f64;
        for y in 0..n {
            let pot_base = y * stride;
            let row_base = y * n;
            for x in 0..n {
                let u = self.re[pot_base + x].clamp(0.0, 1.0);
                let t = u * scale;
                let idx = t as usize;
                let frac = t - idx as f64;
                let g =
                    self.lut[idx] + (self.lut[(idx + 1).min(LUT_SIZE)] - self.lut[idx]) * frac;
                let updated = (self.field[row_base + x] + dt * g).clamp(0.0, 1.0);
                self.field[row_base + x] = updated;
                mass += updated;
                if updated > 0.08 && updated < 0.92 {
                    active += 1;
                }
            }
        }
        (active as f64 / cells as f64, mass / cells as f64)
    }
}

/// Dual-resolution toroidal field pair (display + downsampled evaluation grid)
/// with an internal bioluminescent RGBA8 colormap buffer.
#[derive(Debug, Clone)]
pub struct ToroidalFieldSession {
    /// Primary display field.
    pub display: ToroidalFieldCore,
    /// Downsampled rollout evaluation field.
    pub eval: ToroidalFieldCore,
    eval_seed: Vec<f64>,
    rgba: Vec<u8>,
}

impl ToroidalFieldSession {
    /// Construct a validated session (`size` in `64..=512`, `eval_size >= 32` dividing `size`).
    ///
    /// # Errors
    /// Returns [`ToroidalConvRefusal`] on non-finite or out-of-range dimensions/radius.
    pub fn new(size: u32, eval_size: u32, rel_radius: f64) -> Result<Self, ToroidalConvRefusal> {
        if !rel_radius.is_finite() {
            return Err(ToroidalConvRefusal {
                code: "input-non-finite",
                message: format!("rel_radius must be finite, got {rel_radius}"),
                ranked_repairs: vec!["pass a finite number"],
            });
        }
        let size = size as usize;
        let eval_size = eval_size as usize;
        if !size.is_power_of_two() || !(64..=512).contains(&size) {
            return Err(ToroidalConvRefusal {
                code: "size-out-of-range",
                message: format!("size must be a power of two in 64..=512, got {size}"),
                ranked_repairs: vec!["use 64, 128, 256, or 512"],
            });
        }
        if !eval_size.is_power_of_two() || eval_size < 32 || size % eval_size != 0 {
            return Err(ToroidalConvRefusal {
                code: "eval-size-invalid",
                message: format!(
                    "eval_size must be a power of two >= 32 dividing size, got {eval_size}"
                ),
                ranked_repairs: vec!["use size / 2"],
            });
        }
        if !(0.01..=0.25).contains(&rel_radius) {
            return Err(ToroidalConvRefusal {
                code: "rel-radius-out-of-range",
                message: format!("rel_radius must lie in 0.01..=0.25, got {rel_radius}"),
                ranked_repairs: vec!["use a relative kernel radius in 0.01..=0.25"],
            });
        }
        let display = ToroidalFieldCore::new_ring_kernel(size, size as f64 * rel_radius, 0.5, 0.18);
        let eval =
            ToroidalFieldCore::new_ring_kernel(eval_size, eval_size as f64 * rel_radius, 0.5, 0.18);
        Ok(Self {
            display,
            eval,
            eval_seed: vec![0.0; eval_size * eval_size],
            rgba: vec![0u8; size * size * 4],
        })
    }

    /// Box-average `display` into the frozen `eval_seed` buffer.
    pub fn snapshot_eval_seed(&mut self) {
        let n = self.display.n;
        let m = self.eval.n;
        let factor = n / m;
        let inv = 1.0 / (factor * factor) as f64;
        for ey in 0..m {
            for ex in 0..m {
                let mut sum = 0.0;
                for sy in 0..factor {
                    for sx in 0..factor {
                        sum += self.display.field[(ey * factor + sy) * n + ex * factor + sx];
                    }
                }
                self.eval_seed[ey * m + ex] = sum * inv;
            }
        }
    }

    /// Evaluate `mean(interface - 2 * |mass - 0.25|)` over `steps` from the frozen seed.
    pub fn eval_score(&mut self, mu: f64, sigma: f64, dt: f64, steps: usize) -> f64 {
        self.eval.field.copy_from_slice(&self.eval_seed);
        let mut sum = 0.0;
        let count = steps.max(1);
        for _ in 0..count {
            let (interface, mass) = self.eval.step(mu, sigma, dt);
            sum += interface - (mass - 0.25).abs() * 2.0;
        }
        sum / count as f64
    }

    /// Colormap the display field into the internal RGBA8 buffer.
    pub fn render_rgba(&mut self) {
        for (i, &v) in self.display.field.iter().enumerate() {
            let o = i * 4;
            let (r, g, b) = if v < 0.015 {
                (3u8, 7u8, 18u8)
            } else if v < 0.35 {
                let t = v / 0.35;
                (
                    (3.0 + t * 45.0) as u8,
                    (7.0 + t * 180.0) as u8,
                    (18.0 + t * 210.0) as u8,
                )
            } else if v < 0.7 {
                let t = (v - 0.35) / 0.35;
                (
                    (48.0 + t * 155.0) as u8,
                    (187.0 - t * 85.0) as u8,
                    (228.0 + t * 15.0) as u8,
                )
            } else {
                let t = (v - 0.7) / 0.3;
                (
                    (203.0 + t * 52.0) as u8,
                    (102.0 + t * 150.0) as u8,
                    (243.0 + t * 12.0) as u8,
                )
            };
            self.rgba[o] = r;
            self.rgba[o + 1] = g;
            self.rgba[o + 2] = b;
            self.rgba[o + 3] = 255;
        }
    }

    /// Borrow the RGBA8 framebuffer (`4 * size * size` bytes).
    #[must_use]
    pub fn rgba_bytes(&self) -> &[u8] {
        &self.rgba
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_field(n: usize, seed: u64) -> Vec<f64> {
        let mut state = seed;
        (0..n * n)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((state >> 33) as f64 / (1u64 << 31) as f64).fract().abs()
            })
            .collect()
    }

    #[test]
    fn fft_round_trips_and_matches_direct_dft() {
        let n = 32usize;
        let plan = Radix2Plan::new(n);
        let src_re = test_field(8, 11)[..n].to_vec();
        let src_im = test_field(8, 13)[..n].to_vec();

        let mut dft_re = vec![0.0_f64; n];
        let mut dft_im = vec![0.0_f64; n];
        for (k, (dr, di)) in dft_re.iter_mut().zip(dft_im.iter_mut()).enumerate() {
            for j in 0..n {
                let angle = -core::f64::consts::TAU * (k * j) as f64 / n as f64;
                let (c, s) = (angle.cos(), angle.sin());
                *dr += src_re[j] * c - src_im[j] * s;
                *di += src_re[j] * s + src_im[j] * c;
            }
        }

        let mut re = src_re.clone();
        let mut im = src_im.clone();
        plan.fft(&mut re, &mut im, false);
        for i in 0..n {
            assert!((re[i] - dft_re[i]).abs() < 1e-10, "re[{i}] vs DFT");
            assert!((im[i] - dft_im[i]).abs() < 1e-10, "im[{i}] vs DFT");
        }
        plan.fft(&mut re, &mut im, true);
        for i in 0..n {
            assert!((re[i] - src_re[i]).abs() < 1e-10);
            assert!((im[i] - src_im[i]).abs() < 1e-10);
        }
    }

    #[test]
    fn blocked_transpose_is_exact() {
        for pad in [0usize, ROW_PAD] {
            let n = 48usize;
            let stride = n + pad;
            let mut m: Vec<f64> = (0..n * stride).map(|i| i as f64).collect();
            let original = m.clone();
            transpose_square(&mut m, n, stride);
            for i in 0..n {
                for j in 0..n {
                    assert_eq!(m[i * stride + j], original[j * stride + i]);
                }
            }
        }
    }

    #[test]
    fn fft_convolution_matches_direct_convolution() {
        let n = 32usize;
        let radius = 3.3_f64;
        let mut core = ToroidalFieldCore::new_ring_kernel(n, radius, 0.5, 0.18);
        core.field = test_field(n, 42);

        let r = radius.ceil() as i64;
        let mut weights = Vec::new();
        let mut total = 0.0;
        for dy in -r..=r {
            for dx in -r..=r {
                let dist = ((dx * dx + dy * dy) as f64).sqrt();
                if dist <= radius {
                    let d = (dist / radius - 0.5) / 0.18;
                    let w = (-0.5 * d * d).exp();
                    weights.push((dx, dy, w));
                    total += w;
                }
            }
        }
        let ni = n as i64;
        let mut direct = vec![0.0_f64; n * n];
        for y in 0..ni {
            for x in 0..ni {
                let mut acc = 0.0;
                for &(dx, dy, w) in &weights {
                    let sx = ((x + dx) % ni + ni) % ni;
                    let sy = ((y + dy) % ni + ni) % ni;
                    acc += core.field[(sy * ni + sx) as usize] * w;
                }
                direct[(y * ni + x) as usize] = acc / total;
            }
        }

        core.convolve();
        let mut max_diff = 0.0_f64;
        for y in 0..n {
            for x in 0..n {
                max_diff = max_diff.max((core.re[y * core.stride + x] - direct[y * n + x]).abs());
            }
        }
        assert!(max_diff < 1e-10, "FFT vs direct diff {max_diff}");
    }

    #[test]
    fn session_validation_downsampling_replay_and_render() {
        assert_eq!(
            ToroidalFieldSession::new(100, 50, 0.052).unwrap_err().code,
            "size-out-of-range"
        );
        assert_eq!(
            ToroidalFieldSession::new(256, 96, 0.052).unwrap_err().code,
            "eval-size-invalid"
        );
        assert_eq!(
            ToroidalFieldSession::new(256, 128, 0.5).unwrap_err().code,
            "rel-radius-out-of-range"
        );

        let mut sim = ToroidalFieldSession::new(64, 32, 0.052).unwrap();
        sim.display.field.fill(0.37);
        sim.snapshot_eval_seed();
        assert!(sim.eval_seed.iter().all(|v| (v - 0.37).abs() < 1e-12));

        sim.display.clear();
        sim.display.seed_ring(30.0, 30.0, 8.0, 0.55, 1.8, 0.9);
        sim.snapshot_eval_seed();
        let a = sim.eval_score(0.152, 0.038, 0.22, 18);
        let b = sim.eval_score(0.152, 0.038, 0.22, 18);
        assert_eq!(a.to_bits(), b.to_bits());

        sim.display.field[5] = 1.0;
        sim.render_rgba();
        assert_eq!(&sim.rgba_bytes()[0..4], &[3, 7, 18, 255]);
        assert_eq!(sim.rgba_bytes()[5 * 4 + 3], 255);
    }
}
