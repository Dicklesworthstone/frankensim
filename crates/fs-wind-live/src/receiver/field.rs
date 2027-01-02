//! Causal stereo propagation from a distributed array of volume
//! sources. Examples include a duct grille, a compressor rack and the
//! outlets of a ventilation manifold. An impulse response for each
//! source and ear supplies 1/r, flight time and all reflected paths.
//!
//! A partition of length P starts at a physical delay of at least 2P.
//! Collect P inputs, spread their transforms over the next P samples
//! and overlap-add into the future. No scheduling delay in the sound.
//! The short flights recur often. Long ones use much larger partitions.
#[allow(dead_code)]
#[path = "../../../fs-fft/src/toroidal_conv2d.rs"]
mod transform;
use std::f64::consts::PI;
use transform::Radix2Plan;

const HOP: usize = 128;
const RING: usize = 32768;

#[derive(Default)]
struct Bins {
    re: Vec<f32>,
    im: Vec<f32>,
}
impl Bins {
    fn zeros(count: usize) -> Self {
        Self {
            re: vec![0.; count],
            im: vec![0.; count],
        }
    }
    fn add_product(&mut self, x: &Self, h: &Self) {
        for (((((a, b), r), i), u), v) in self
            .re
            .iter_mut()
            .zip(&mut self.im)
            .zip(&x.re)
            .zip(&x.im)
            .zip(&h.re)
            .zip(&h.im)
        {
            *a += r * u - i * v;
            *b += r * v + i * u;
        }
    }
}

struct Band {
    first: usize,
    width: usize,
    plan: Radix2Plan,
    impulse: Vec<[Bins; 2]>,
    future: Vec<[Bins; 2]>,
    batch: Vec<f64>,
    filling: Vec<f64>,
    re: Vec<f64>,
    im: Vec<f64>,
    split: [Bins; 2],
    slot: usize,
}

impl Band {
    fn new<const S: usize>(
        paths: &[f32],
        length: usize,
        first: usize,
        last: usize,
        p: usize,
    ) -> Self {
        let plan = Radix2Plan::new(2 * p);
        let mut re = vec![0.; 2 * p];
        let mut im = re.clone();
        let parts = (last - first).div_ceil(p);
        let mut impulse = Vec::with_capacity(S * parts);
        for source in 0..S {
            for part in 0..parts {
                impulse.push(std::array::from_fn(|ear| {
                    let start = first + part * p;
                    let offset = (ear * S + source) * length;
                    re.fill(0.);
                    im.fill(0.);
                    for (x, h) in re
                        .iter_mut()
                        .zip(&paths[offset + start..offset + last.min(start + p)])
                    {
                        *x = f64::from(*h);
                    }
                    plan.fft(&mut re, &mut im, false);
                    Bins {
                        re: re[..=p].iter().map(|&v| v as f32).collect(),
                        im: im[..=p].iter().map(|&v| v as f32).collect(),
                    }
                }));
            }
        }
        let spectra = || std::array::from_fn(|_| Bins::zeros(p + 1));
        Self {
            first,
            width: p,
            plan,
            impulse,
            re,
            im,
            slot: 0,
            batch: vec![0.; p * S],
            filling: vec![0.; p * S],
            split: spectra(),
            future: (0..parts).map(|_| spectra()).collect(),
        }
    }

    // Two real sources travel in a single complex FFT. Separate their
    // positive frequencies using conjugate symmetry before propagation.
    fn pair<const S: usize>(&mut self, j: usize) {
        let p = self.width;
        self.re[..p].copy_from_slice(&self.batch[j * p..(j + 1) * p]);
        self.re[p..].fill(0.);
        self.im.fill(0.);
        if j + 1 < S {
            self.im[..p].copy_from_slice(&self.batch[(j + 1) * p..(j + 2) * p]);
        }
        self.plan.fft(&mut self.re, &mut self.im, false);
        let [a, b] = &mut self.split;
        for k in 0..=p {
            let other = (2 * p - k) & (2 * p - 1);
            a.re[k] = (0.5 * (self.re[k] + self.re[other])) as f32;
            a.im[k] = (0.5 * (self.im[k] - self.im[other])) as f32;
            b.re[k] = (0.5 * (self.im[k] + self.im[other])) as f32;
            b.im[k] = (0.5 * (self.re[other] - self.re[k])) as f32;
        }
        let len = self.future.len();
        for (i, x) in self.split.iter().take((S - j).min(2)).enumerate() {
            for d in 0..len {
                let slot = (self.slot + d) % len;
                let h = &self.impulse[(j + i) * len + d];
                for (dest, kernel) in self.future[slot].iter_mut().zip(h) {
                    dest.add_product(x, kernel);
                }
            }
        }
    }

    fn emit(&mut self, arrival: usize, out: &mut [[f64; 2]]) {
        let p = self.width;
        // Complete the spectra and take both inverse transforms at once.
        let [l, r] = &mut self.future[self.slot];
        for k in 0..2 * p {
            let (i, sign) = if k <= p { (k, 1.) } else { (2 * p - k, -1.) };
            self.re[k] = f64::from(l.re[i] - sign * r.im[i]);
            self.im[k] = f64::from(r.re[i] + sign * l.im[i]);
        }
        for x in &mut self.future[self.slot] {
            x.re.fill(0.);
            x.im.fill(0.);
        }
        self.slot = (self.slot + 1) % self.future.len();
        self.plan.fft(&mut self.re, &mut self.im, true);
        for i in 0..2 * p {
            let dest = &mut out[(arrival + i) % RING];
            dest[0] += self.re[i];
            dest[1] += self.im[i];
        }
    }

    fn step<const S: usize>(&mut self, t: usize, x: &[f64; S], out: &mut [[f64; 2]]) {
        let p = self.width;
        let i = t % p;
        for (row, &v) in self.filling.chunks_exact_mut(p).zip(x) {
            row[i] = v;
        }
        if (i + 1) % HOP != 0 {
            return;
        }
        if t >= p {
            let jobs = S.div_ceil(2);
            for pair in i / HOP * HOP * jobs / p..(i + 1) * jobs / p {
                self.pair::<S>(pair * 2);
            }
            if i + 1 == p {
                self.emit(t + 1 + self.first - 2 * p, out);
            }
        }
        if i + 1 == p {
            std::mem::swap(&mut self.filling, &mut self.batch);
        }
    }
}

pub(super) struct Field<const S: usize> {
    bands: Vec<Band>,
    previous: [f64; S],
    pressure: Vec<[f64; 2]>,
    t: usize,
}

impl<const S: usize> Field<S> {
    /// Two consecutive ears, S consecutive impulse responses per ear.
    /// A source at rest until sample zero has zero preceding flux.
    pub fn new(paths: &[f32]) -> Option<Self> {
        if !(1..=32).contains(&S) || !paths.len().is_multiple_of(2 * S) {
            return None;
        }
        let length = paths.len() / (2 * S);
        if !(257..=65536).contains(&length)
            || paths
                .chunks_exact(length)
                .any(|h| h[..256].iter().any(|&v| v != 0.))
            || paths.iter().any(|&v| !v.is_finite() || v.abs() > 2.)
        {
            return None;
        }
        let bands = [
            (256, 1024, 128),
            (1024, 4096, 512),
            (4096, 16384, 2048),
            (16384, 65536, 4096),
        ]
        .into_iter()
        .take_while(|&(a, _, _)| length > a)
        .map(|(a, b, p)| Band::new::<S>(paths, length, a, b.min(length), p))
        .collect();
        Some(Self {
            bands,
            previous: [0.; S],
            pressure: vec![[0.; 2]; RING],
            t: 0,
        })
    }
    /// Bandlimited volume flow m³/s in, left and right pressure Pa out.
    pub fn receive(&mut self, q: &[f64; S]) -> [f32; 2] {
        let x: [f64; S] = std::array::from_fn(|i| {
            let v = f64::from(q[i] as f32);
            let delta = v - self.previous[i];
            self.previous[i] = v;
            delta * (48_000. * 1.204 / (4. * PI))
        });
        for band in &mut self.bands {
            band.step(self.t, &x, &mut self.pressure);
        }
        let p = std::mem::take(&mut self.pressure[self.t % RING]);
        self.t += 1;
        // The ring is a multiple of every partition. Stay past the
        // initial fill when wrapping, even on a 32-bit sample clock.
        if self.t == 2 * RING {
            self.t = RING;
        }
        p.map(|v| v as f32)
    }
}

#[test]
fn three_vents_deliver_opposite_pulses_across_partitions_and_wrap() {
    // Imposed steps in three independent grille fluxes give impulses
    // in dQ/dt. Check flight, splitting, wall returns and ring wrap
    // against direct summation at the individual, authored flight times.
    let len = 62400;
    let mut paths = vec![0.; 6 * len];
    let taps = [
        256,
        337,
        1023,
        1024,
        3999,
        4096,
        16383,
        16384,
        32770,
        len - 1,
    ];
    let mut expected = vec![[0.; 2]; 98000];
    for v in 0..6 {
        for (j, d) in taps.iter().enumerate() {
            let h = (j + v + 1) as f32 * 0.004;
            paths[v * len + d] = h;
            for (at, sgn) in [(129, 1.), (33207, -1.)] {
                expected[d + at + v % 3][v / 3] +=
                    sgn * f64::from(h) * 1e-5 * (48000. * 1.204 / (4. * PI));
            }
        }
    }
    let mut field = Field::<3>::new(&paths).unwrap();
    for (i, reference) in expected.into_iter().enumerate() {
        let q = std::array::from_fn(|j| {
            if (129 + j..33207 + j).contains(&i) {
                1e-5
            } else {
                0.
            }
        });
        let value = field.receive(&q);
        for k in 0..2 {
            assert!(
                (f64::from(value[k]) - reference[k]).abs() < 1e-8,
                "ear {k} sample {i}"
            );
        }
    }
    paths[255] = 1.;
    assert!(Field::<3>::new(&paths).is_none());
}
