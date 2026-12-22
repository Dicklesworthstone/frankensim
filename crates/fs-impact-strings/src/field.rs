//! Retarded pressure at a pair of points from a moving modal surface.
//!
//! A plate, a machine cover or a vibrating duct wall can share this observer.
//! Each column is the spatial radiation integral for *one mode*, at the
//! propagation times of its surface elements. The columns multiply the
//! instantaneous generalized VELOCITIES of the structure. Differentiate the
//! two sums once to obtain pressure [Pa]. The field never feeds back a force.
//!
//! We can plan partitions in physical flight time. For a span of B frames,
//! the first partition starts no earlier than B. Once a complete source block
//! is known, its earliest contribution is therefore still in the future.
//! For paths starting at 2B we have another B samples to share out the work.
//! There is no extra block of latency, including for non-aligned host calls.
use fs_couple::pcm_wav::decimate::Decimator;
use fs_fft::C64;
use std::sync::Arc;

const MIN_FLIGHT: usize = 64;
const MAX_WEIGHTS: usize = 6_000_000;

/// A radiating structure's prepared, immutable spatial quadrature and
/// the independent time history of this observation.
#[derive(Clone)]
pub struct FieldPair {
    bands: Vec<Band>,
    derivative: Decimator,
    modes: usize,
    frames: usize,
}

impl FieldPair {
    /// Delay-major weights [lag][mode][left, right], in Pa per unit
    /// generalized acceleration. Lag zero is the current source time.
    pub fn new(hz: u32, modes: usize, weights: &[f32]) -> Result<Self, &'static str> {
        if !(1..=128).contains(&modes)
            || !weights.len().is_multiple_of(2 * modes)
            || weights.len() > MAX_WEIGHTS
            || weights.len() <= MIN_FLIGHT * 2 * modes
            || weights.len() > 131072 * 2 * modes
            || weights[..MIN_FLIGHT * 2 * modes].iter().any(|&x| x != 0.)
            || !weights.iter().all(|x| x.is_finite())
        {
            return Err("invalid spatial quadrature, budget, or first arrival before 64 frames");
        }
        let derivative = Decimator::new_differentiating(1, 2, hz)?;
        let frames = weights.len() / (2 * modes);
        let mut bands = Vec::new();
        for (size, first, end) in [
            (64, 1, 512),
            (256, 2, 2048),
            (1024, 2, 8192),
            (4096, 2, 131072),
        ] {
            if frames <= size * first {
                break;
            }
            let span = &weights[2 * modes * size * first..2 * modes * frames.min(end)];
            if span.iter().any(|&x| x != 0.) {
                bands.push(Band::new(size, first == 1, modes, span));
            }
        }
        if bands.is_empty() {
            return Err("empty acoustic surface");
        }
        Ok(Self {
            bands,
            derivative,
            modes,
            frames,
        })
    }

    /// Number of source frames covered by the spatial paths.
    pub fn support(&self) -> usize {
        self.frames
    }
    /// Numerical delay, excluding physical travel and material dispersion.
    pub fn filter_delay(&self) -> f64 {
        self.derivative.delay_output_frames()
    }
    /// Upper bound for real multiplications in the spatial products and
    /// differentiator, averaged over a period. Excludes FFT butterflies.
    pub fn products(&self) -> usize {
        self.derivative.multiplies_per_output_frame()
            + self
                .bands
                .iter()
                .map(|b| (8 * b.modes * b.pending.len() * (b.size + 1)).div_ceil(b.size))
                .sum::<usize>()
    }

    /// Advance both observation points one mechanical frame. Inputs are in
    /// the same mode order, signs and mass normalization as the surface.
    pub fn step(&mut self, velocity: &[f64]) -> Result<[f64; 2], &'static str> {
        if velocity.len() != self.modes || !velocity.iter().all(|v| v.is_finite()) {
            return Err("field needs one finite velocity per surface mode");
        }
        let mut pair = [0.; 2];
        for band in &mut self.bands {
            let x = band.advance(velocity);
            pair[0] += x.re;
            pair[1] += x.im;
        }
        let v = self.derivative.preview(&pair)?;
        let pressure = [v[0], v[1]];
        self.derivative.commit();
        Ok(pressure)
    }
}

// Pair two real transforms in one complex transform. For F = FFT(a + ib),
// F[k] = A[k] + iB[k], conj(F[-k]) = A[k] - iB[k].
fn separate(f: &[C64], k: usize) -> [C64; 2] {
    let u = f[k];
    let v = f[(f.len() - k) & (f.len() - 1)];
    [
        C64::new(0.5 * (u.re + v.re), 0.5 * (u.im - v.im)),
        C64::new(0.5 * (u.im + v.im), 0.5 * (v.re - u.re)),
    ]
}

// The short receiver transform uses ordinary multiply/add, including on
// targets that emulate a fused f64 multiply-add in software. Factor the
// longer blocks into two of those same plans. For N = rows * cols,
// t = j*cols+k and f = p+rows*q, the cross term is exp(-2πi k p/N).
// The plans own the normalization on inverse, once along each dimension.
struct SurfaceFft {
    across: fs_fft::SmallFft,
    down: Option<fs_fft::SmallFft>,
    cols: usize,
    twiddle: Vec<C64>,
}

impl SurfaceFft {
    fn new(n: usize) -> Self {
        let rows = if n <= 256 {
            1
        } else {
            1usize << (n.trailing_zeros() / 2)
        };
        let cols = n / rows;
        let across = fs_fft::SmallFft::new(cols);
        let down = (rows > 1).then(|| fs_fft::SmallFft::new(rows));
        let twiddle = (0..if rows == 1 { 0 } else { n })
            .map(|idx| {
                let kp = (idx / cols) * (idx % cols);
                let (s, c) = fs_math::det::sin_cos(-std::f64::consts::TAU * kp as f64 / n as f64);
                C64::new(c, s)
            })
            .collect();
        Self {
            across,
            down,
            cols,
            twiddle,
        }
    }

    fn run(&self, x: &mut [C64], tmp: &mut [C64], inverse: bool) {
        let transform = |plan: &fs_fft::SmallFft, data: &mut [C64]| {
            if inverse {
                plan.inverse(data);
            } else {
                plan.forward(data);
            }
        };
        let Some(down) = &self.down else {
            return transform(&self.across, x);
        };
        let cols = self.cols;
        let rows = x.len() / cols;
        for (k, col) in tmp.chunks_exact_mut(rows).enumerate() {
            for (dst, src) in col.iter_mut().zip(x.chunks_exact(cols)) {
                *dst = src[k];
            }
            transform(down, col);
        }
        for (p, (row, phases)) in x
            .chunks_exact_mut(cols)
            .zip(self.twiddle.chunks_exact(cols))
            .enumerate()
        {
            for ((z, w), col) in row.iter_mut().zip(phases).zip(tmp.chunks_exact(rows)) {
                let a = col[p];
                let b = if inverse { -w.im } else { w.im };
                *z = C64::new(a.re * w.re - a.im * b, a.re * b + a.im * w.re);
            }
            transform(&self.across, row);
        }
        for (q, dst) in tmp.chunks_exact_mut(rows).enumerate() {
            for (v, row) in dst.iter_mut().zip(x.chunks_exact(cols)) {
                *v = row[q];
            }
        }
        x.copy_from_slice(tmp);
    }
}

#[derive(Clone)]
struct Band {
    size: usize,
    immediate: bool,
    modes: usize,
    plan: Arc<SurfaceFft>,
    weights: Arc<Vec<[C64; 2]>>,
    pending: Vec<Vec<[C64; 2]>>,
    source: Vec<f64>,
    previous: Vec<f64>,
    buf: Vec<C64>,
    scratch: Vec<C64>,
    split: Vec<[C64; 2]>,
    ready: Vec<C64>,
    carry: Vec<C64>,
    pos: usize,
    head: usize,
}

impl Band {
    fn new(size: usize, immediate: bool, modes: usize, taps: &[f32]) -> Self {
        let plan = Arc::new(SurfaceFft::new(2 * size));
        let mut buf = vec![C64::default(); 2 * size];
        let mut scratch = buf.clone();
        let chunks = taps.chunks(2 * modes * size);
        let partitions = chunks.len();
        let mut weights = Vec::with_capacity(partitions * modes * (size + 1));
        for block in chunks {
            for m in 0..modes {
                buf.fill(C64::default());
                for (x, tap) in buf.iter_mut().zip(block.chunks_exact(2 * modes)) {
                    *x = C64::new(tap[2 * m] as f64, tap[2 * m + 1] as f64);
                }
                plan.run(&mut buf, &mut scratch, false);
                weights.extend((0..=size).map(|k| separate(&buf, k)));
            }
        }
        let split = vec![[C64::default(); 2]; size + 1];
        let pending = vec![split.clone(); partitions];
        let ready = vec![C64::default(); size];
        let source = vec![0.; modes * size];
        Self {
            size,
            immediate,
            modes,
            plan,
            weights: Arc::new(weights),
            pending,
            previous: source.clone(),
            source,
            buf,
            scratch,
            split,
            carry: ready.clone(),
            ready,
            pos: 0,
            head: 0,
        }
    }

    fn advance(&mut self, v: &[f64]) -> C64 {
        let out = self.ready[self.pos];
        self.source[self.pos * self.modes..][..self.modes].copy_from_slice(v);
        let pairs = self.modes.div_ceil(2);
        if !self.immediate {
            for j in self.pos * pairs / self.size..(self.pos + 1) * pairs / self.size {
                self.scatter(2 * j);
            }
        }
        self.pos += 1;
        if self.pos == self.size {
            std::mem::swap(&mut self.previous, &mut self.source);
            if self.immediate {
                for j in 0..pairs {
                    self.scatter(2 * j);
                }
            }
            self.emit();
            self.pos = 0;
        }
        out
    }

    fn scatter(&mut self, mode: usize) {
        let b = self.size;
        let n = self.modes;
        for (x, v) in self.buf[..b].iter_mut().zip(self.previous.chunks_exact(n)) {
            *x = C64::new(v[mode], if mode + 1 < n { v[mode + 1] } else { 0. });
        }
        self.buf[b..].fill(C64::default());
        self.plan.run(&mut self.buf, &mut self.scratch, false);
        for (k, v) in self.split.iter_mut().enumerate() {
            *v = separate(&self.buf, k);
        }
        let mut dst = self.head;
        for chunk in self.weights.chunks_exact(n * (b + 1)) {
            for m in 0..(n - mode).min(2) {
                let h = &chunk[(mode + m) * (b + 1)..][..b + 1];
                for ((y, w), x) in self.pending[dst].iter_mut().zip(h).zip(&self.split) {
                    let v = x[m];
                    for ear in 0..2 {
                        y[ear].re += v.re * w[ear].re - v.im * w[ear].im;
                        y[ear].im += v.re * w[ear].im + v.im * w[ear].re;
                    }
                }
            }
            dst += 1;
            if dst == self.pending.len() {
                dst = 0;
            }
        }
    }

    fn emit(&mut self) {
        let b = self.size;
        let spectrum = &mut self.pending[self.head];
        for (k, &[l, r]) in spectrum.iter().enumerate() {
            self.buf[k] = C64::new(l.re - r.im, l.im + r.re);
            if k != 0 && k != b {
                self.buf[2 * b - k] = C64::new(l.re + r.im, r.re - l.im);
            }
        }
        spectrum.fill([C64::default(); 2]);
        self.head = (self.head + 1) % self.pending.len();
        self.plan.run(&mut self.buf, &mut self.scratch, true);
        for j in 0..b {
            self.ready[j] = C64::new(
                self.buf[j].re + self.carry[j].re,
                self.buf[j].im + self.carry[j].im,
            );
            self.carry[j] = self.buf[b + j];
        }
    }
}
