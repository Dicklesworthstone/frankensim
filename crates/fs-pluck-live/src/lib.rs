//! Live double-course plucked instrument. All times are on the 48 kHz audio clock.
#[allow(dead_code)]
#[path = "../../../tools/finite_pick.rs"]
mod finite_pick;
#[cfg(feature = "soundbox")]
mod soundbox;
use finite_pick::Leaf;
use std::f64::consts::{PI, TAU};

const RATE: f64 = 48_000.;
const BLOCK: usize = 128;
const WIRES: usize = 112;
const WIDTH: usize = 13;
const LOW: usize = 128;
const STROKE: usize = 1920;
const DAMPER_LIFT: f64 = 0.00075;

#[derive(Default, Clone, Copy)]
struct Axis {
    // State in energy coordinates (omega*q, velocity).
    u: f64,
    v: f64,
    a: f64,
    b: f64,
    d: f64,
    // Complex pressure per unit modal speed at the two receivers.
    l: [f64; 2],
    r: [f64; 2],
}

impl Axis {
    fn new(w: f64, loss: f64, reaction: f64, port: &[f32]) -> Self {
        // Mean power into the board is Re(Y) times mean squared bridge force.
        let gamma = (loss + reaction * reaction * f64::from(port[0])) * 0.5;
        let w = w - reaction * reaction * f64::from(port[1]) * 0.5;
        let wd = (w * w - gamma * gamma).sqrt();
        let (s, c) = (wd / RATE).sin_cos();
        let r = (-gamma / RATE).exp();
        let h = r * s / wd;
        let p = |i: usize| f64::from(port[i]) * reaction;
        Self {
            a: r * c + gamma * h,
            b: w * h,
            d: r * c - gamma * h,
            l: [p(2), p(3)],
            r: [p(4), p(5)],
            ..Self::default()
        }
    }

    #[cfg(any(test, not(all(target_arch = "wasm32", target_feature = "simd128"))))]
    #[inline(always)]
    fn step(&mut self, equilibrium: f64, pad: f64, out: &mut [f64; 2]) {
        let q = self.u - equilibrium;
        let v = self.v * pad;
        self.u = self.a * q + self.b * v + equilibrium;
        self.v = self.d * v - self.b * q;
        out[0] += self.l[0] * self.u + self.l[1] * self.v;
        out[1] += self.r[0] * self.u + self.r[1] * self.v;
    }
}

struct Partial {
    reaction: f64,
    shape: f64,
    pad: f64,
    vertical: Axis,
    lateral: Axis,
}

struct Wire {
    leaf: Leaf,
    modes: Vec<Partial>,
    lift: f64,
    clearance: f64,
    travel: f64,
    rise: f64,
    held: bool,
    loaded: bool,
    active: bool,
    age: usize,
    force: f64,
}

impl Wire {
    fn new(row: &[f64], table: &mut &[f32]) -> Self {
        let [
            length,
            mu,
            ei,
            tension,
            x,
            diameter,
            overlap,
            lift,
            clearance,
            leaf_len,
            width,
            thickness,
            modulus,
        ] = <[f64; WIDTH]>::try_from(row).unwrap();
        let leaf = Leaf::rectangular(leaf_len, overlap, width, thickness, modulus);
        let scale = (2. / (mu * length)).sqrt();
        let mut modes = Vec::new();
        for n in 1..=80 {
            let k = n as f64 * PI / length;
            let stiffness = tension + ei * k * k;
            let w = k * (stiffness / mu).sqrt();
            if w >= TAU * 16_500. {
                break;
            }
            let drag = PI * diameter * (2. * 1.204 * 18.1e-6 * w).sqrt() / mu;
            let loss = drag + 0.001 * w * ei * k * k / stiffness;
            let reaction = mu * scale * w / k * if n % 2 == 1 { 1. } else { -1. };
            let shape = scale * (k * x).sin();
            // Diagonal projection of drag at the pluck point. A finite 8 mm
            // felt spreads the load about that point, including at nodes.
            let width = k * 0.008;
            let weight = (1. - (2. * k * x).cos() * width.sin() / width) / (mu * length);
            modes.push(Partial {
                reaction,
                shape: shape / w,
                pad: (-0.25 * weight / RATE).exp(),
                vertical: Axis::new(w, loss, reaction, &table[..6]),
                lateral: Axis::new(w, loss, reaction, &table[6..12]),
            });
            *table = &table[12..];
        }
        Self {
            leaf,
            modes,
            lift,
            clearance,
            travel: 0.,
            rise: 0.,
            held: false,
            loaded: false,
            active: false,
            age: 0,
            force: 0.,
        }
    }

    fn press(&mut self, velocity: f64) {
        // A rapid restrike keeps the ringing string. Restart only the cam.
        self.held = true;
        self.loaded = true;
        self.active = true;
        self.age = 0;
        self.travel = 0.;
        self.rise = 1. / (RATE * (0.038 - 0.022 * velocity.clamp(0., 1.)));
    }

    fn energy(&self) -> f64 {
        let e = |q: Axis| q.u * q.u + q.v * q.v;
        self.modes
            .iter()
            .map(|m| e(m.vertical) + e(m.lateral))
            .sum::<f64>()
            * 0.5
    }

    fn height(&self) -> f64 {
        Self::curve(self.travel)
    }

    fn curve(travel: f64) -> f64 {
        travel * travel * (3. - 2. * travel)
    }

    fn advance_key(&self, travel: f64, age: usize) -> f64 {
        // Even a tap completes the stroke before damping.
        if self.held || age < STROKE {
            (travel + self.rise).min(1.)
        } else {
            (travel - 1. / 1440.).max(0.)
        }
    }

    // Before the quill arrives and again before the pad returns, the
    // wire rings freely. Commit travel only for a wholly free interval.
    fn free_block(&mut self, frames: usize) -> bool {
        if !self.loaded && self.travel == 0. {
            return false;
        }
        // A held key at the stop cannot move until a key event.
        if !self.loaded && self.held && self.travel == 1. {
            return true;
        }
        let mut travel = self.travel;
        for i in 1..=frames {
            let age = self.age + i;
            travel = self.advance_key(travel, age);
            let h = Self::curve(travel) * self.lift;
            if (self.loaded && h > self.clearance)
                || (!self.held && age >= STROKE && h < DAMPER_LIFT)
            {
                return false;
            }
        }
        self.travel = travel;
        true
    }

    // With zero drive and constant damping, modes evolve independently.
    // Keep one mode in registers across a quantum. Contributions
    // still reach each sample in vertical, lateral, ascending mode order.
    fn ring<const DAMPED: bool>(&mut self, out: &mut [[f64; 2]], pull: &mut [[f64; 2]]) {
        self.force = 0.;
        self.age += out.len();
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        for m in &mut self.modes {
            // Evolve the two polarizations side by side. Project onto stereo
            // lanes before accumulation to retain scalar summation order.
            use core::arch::wasm32::*;
            let x = &mut m.vertical;
            let y = &mut m.lateral;
            let a = f64x2(x.a, y.a);
            let b = f64x2(x.b, y.b);
            let decay = f64x2(x.d, y.d);
            let x0 = f64x2(x.l[0], x.r[0]);
            let x1 = f64x2(x.l[1], x.r[1]);
            let y0 = f64x2(y.l[0], y.r[0]);
            let y1 = f64x2(y.l[1], y.r[1]);
            let r = f64x2_splat(m.reaction);
            let pad = f64x2_splat(1. - (1. - m.pad));
            let mut u = f64x2(x.u, y.u);
            let mut v = f64x2(x.v, y.v);
            let pair = |z| [f64x2_extract_lane::<0>(z), f64x2_extract_lane::<1>(z)];
            for (p, f) in out.iter_mut().zip(pull.iter_mut()) {
                if DAMPED {
                    v = f64x2_mul(v, pad);
                }
                let q = f64x2_add(f64x2_mul(a, u), f64x2_mul(b, v));
                v = f64x2_sub(f64x2_mul(decay, v), f64x2_mul(b, u));
                u = q;
                let xout = f64x2_add(
                    f64x2_mul(x0, i64x2_shuffle::<0, 0>(u, u)),
                    f64x2_mul(x1, i64x2_shuffle::<0, 0>(v, v)),
                );
                let yout = f64x2_add(
                    f64x2_mul(y0, i64x2_shuffle::<1, 1>(u, u)),
                    f64x2_mul(y1, i64x2_shuffle::<1, 1>(v, v)),
                );
                *p = pair(f64x2_add(f64x2_add(f64x2(p[0], p[1]), xout), yout));
                *f = pair(f64x2_add(f64x2(f[0], f[1]), f64x2_mul(r, u)));
            }
            [x.u, y.u] = pair(u);
            [x.v, y.v] = pair(v);
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        for m in &mut self.modes {
            for (p, f) in out.iter_mut().zip(pull.iter_mut()) {
                let pad = if DAMPED { 1. - (1. - m.pad) } else { 1. };
                m.vertical.step(0., pad, p);
                m.lateral.step(0., pad, p);
                f[0] += m.reaction * m.vertical.u;
                f[1] += m.reaction * m.lateral.u;
            }
        }
    }

    #[inline]
    fn step(&mut self, out: &mut [f64; 2]) -> [f64; 2] {
        self.age += 1;
        self.travel = self.advance_key(self.travel, self.age);
        let h = self.height() * self.lift;
        let mut force = [0.; 2];
        if self.loaded && h > self.clearance {
            let mut pos = [0.; 2];
            for m in &self.modes {
                pos[0] += m.vertical.u * m.shape;
                pos[1] += m.lateral.u * m.shape;
            }
            // A restrike outside the small-slope contact domain bypasses
            // the string, just as a leaf that has already passed does.
            let span = self.leaf.length - self.leaf.overlap + pos[1];
            if span <= 0. || h - self.clearance - pos[0] >= 0.55 * span {
                self.loaded = false;
            } else {
                let c = self.leaf.touch(h - self.clearance, pos);
                self.loaded = !c.released;
                force = c.force;
            }
        }
        self.force = force[0];
        let shut = if !self.held && self.age >= STROKE {
            (1. - h / DAMPER_LIFT).max(0.).powi(2)
        } else {
            0.
        };
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        let pull = {
            use core::arch::wasm32::*;
            // The drive and reaction lanes are vertical and lateral.
            // Only the receiver sum uses left and right lanes.
            let drive = f64x2(force[0], force[1]);
            let mut reaction = f64x2_splat(0.);
            let mut p = f64x2(out[0], out[1]);
            for m in &mut self.modes {
                let pad = f64x2_splat(1. - shut * (1. - m.pad));
                let x = &mut m.vertical;
                let y = &mut m.lateral;
                let bias = f64x2_mul(f64x2_splat(m.shape), drive);
                let q = f64x2_sub(f64x2(x.u, y.u), bias);
                let v = f64x2_mul(f64x2(x.v, y.v), pad);
                let b = f64x2(x.b, y.b);
                let u = f64x2_add(
                    f64x2_add(f64x2_mul(f64x2(x.a, y.a), q), f64x2_mul(b, v)),
                    bias,
                );
                let v = f64x2_sub(f64x2_mul(f64x2(x.d, y.d), v), f64x2_mul(b, q));
                x.u = f64x2_extract_lane::<0>(u);
                x.v = f64x2_extract_lane::<0>(v);
                y.u = f64x2_extract_lane::<1>(u);
                y.v = f64x2_extract_lane::<1>(v);
                for axis in [x, y] {
                    let displacement = f64x2_mul(f64x2(axis.l[0], axis.r[0]), f64x2_splat(axis.u));
                    let velocity = f64x2_mul(f64x2(axis.l[1], axis.r[1]), f64x2_splat(axis.v));
                    p = f64x2_add(p, f64x2_add(displacement, velocity));
                }
                reaction = f64x2_add(reaction, f64x2_mul(f64x2_splat(m.reaction), u));
            }
            *out = [f64x2_extract_lane::<0>(p), f64x2_extract_lane::<1>(p)];
            [
                f64x2_extract_lane::<0>(reaction),
                f64x2_extract_lane::<1>(reaction),
            ]
        };
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        let pull = {
            let mut pull = [0.; 2];
            for m in &mut self.modes {
                let pad = 1. - shut * (1. - m.pad);
                m.vertical.step(m.shape * force[0], pad, out);
                m.lateral.step(m.shape * force[1], pad, out);
                pull[0] += m.reaction * m.vertical.u;
                pull[1] += m.reaction * m.lateral.u;
            }
            pull
        };
        self.retire();
        pull
    }

    fn retire(&mut self) {
        // Fixed sample boundaries keep retirement independent of render size.
        if !self.held && self.travel == 0. && self.age % 256 == 0 && self.energy() < 1e-14 {
            self.active = false;
            for m in &mut self.modes {
                m.vertical.u = 0.;
                m.vertical.v = 0.;
                m.lateral.u = 0.;
                m.lateral.v = 0.;
            }
        }
    }
}

struct PlateMode {
    motion: Axis,
    w: f64,
    mic: [f64; 4],
}

impl PlateMode {
    fn step(&mut self, force: f64, p: &mut [f64; 2]) {
        let a = &mut self.motion;
        let bias = force / self.w;
        let q = a.u - bias;
        let v = a.v;
        a.u = a.a * q + a.b * v + bias;
        a.v = a.d * v - a.b * q;
        let acceleration = (a.v - v) * RATE;
        let quadrature = -0.5 * self.w * (a.v + v);
        p[0] += self.mic[0] * acceleration + self.mic[1] * quadrature;
        p[1] += self.mic[2] * acceleration + self.mic[3] * quadrature;
    }
}

// Image sources above the baffle in the 6.8 × 9.4 × 3.65 m salon.
// Use the two near-field samples as a monopole estimate for remote images.
// Panel coverage is treated as perfectly absorbing, the exposed wall as
// diffuse. The direct field retains the separate cell projections.
struct Salon {
    paths: Vec<(usize, usize, f64)>,
    outgoing: Vec<f64>,
    at: usize,
    remaining: usize,
}

impl Salon {
    fn new() -> Self {
        let mut paths = Vec::new();
        let mut longest = 0;
        for i in -4_i32..=4 {
            for j in -4_i32..=4 {
                for k in 0..=4 {
                    let n = i.abs() + j.abs() + k;
                    if !(1..=4).contains(&n) {
                        continue;
                    }
                    let image = |id: i32, size: f64, source: f64, offset: f64| {
                        let p = source + offset;
                        id as f64 * size + if id % 2 == 0 { p } else { size - p } - source
                    };
                    let end = (j.abs() + i32::from(j > 0)) / 2;
                    let gain = 0.86_f64.sqrt().powi(n - k / 2)
                        * 0.91_f64.sqrt().powi(k / 2)
                        * 0.65_f64.powi(i.abs())
                        * 0.50_f64.powi(end)
                        * 0.60_f64.powi((k + 1) / 2);
                    for (ch, x) in [0.13_f64, 0.31].into_iter().enumerate() {
                        let r = image(i, 6.8, 2.86, x)
                            .hypot(image(j, 9.4, 3.6, 0.))
                            .hypot(image(k, 3.65, 0., 0.46));
                        let delay = ((r - x.hypot(0.46)) * RATE / 343.).round() as usize;
                        longest = longest.max(delay);
                        paths.push((ch, delay, gain / r));
                    }
                }
            }
        }
        Self {
            paths,
            outgoing: vec![0.; longest + BLOCK],
            at: 0,
            remaining: 0,
        }
    }
    fn receive(&mut self, pressure: &mut [[f64; 2]]) {
        let len = self.outgoing.len();
        let start = self.at;
        for p in pressure.iter() {
            self.outgoing[self.at] =
                0.5 * (p[0] * 0.13_f64.hypot(0.46) + p[1] * 0.31_f64.hypot(0.46));
            self.at += 1;
            if self.at == len {
                self.at = 0;
            }
        }
        // The delay line has room for both the longest flight and the
        // new block. Add each path to consecutive frames in image order.
        for &(ch, d, gain) in &self.paths {
            let read = if start >= d {
                start - d
            } else {
                start + len - d
            };
            let first = (len - read).min(pressure.len());
            let (a, b) = pressure.split_at_mut(first);
            for (p, &sample) in a.iter_mut().zip(&self.outgoing[read..]) {
                p[ch] += gain * sample;
            }
            for (p, &sample) in b.iter_mut().zip(&self.outgoing) {
                p[ch] += gain * sample;
            }
        }
    }
}

struct Bank {
    salon: Salon,
    wires: Vec<Wire>,
    board: Vec<PlateMode>,
    loads: Vec<[f64; LOW]>,
    feet: Vec<[[f64; LOW]; 2]>,
    // The JS host fills these buffers once, before prepare.
    geometry: Vec<f64>,
    ports: Vec<f32>,
    output: Vec<f32>,
}

impl Bank {
    fn allocate() -> Self {
        Self {
            salon: Salon::new(),
            wires: Vec::with_capacity(WIRES),
            board: Vec::with_capacity(LOW),
            loads: vec![[0.; LOW]; BLOCK],
            feet: vec![[[0.; LOW]; 2]; WIRES],
            geometry: vec![0.; WIRES * WIDTH],
            ports: vec![0.; LOW * (6 + 2 * WIRES) + WIRES * 80 * 12],
            output: vec![0.; BLOCK * 2 + WIRES * 3],
        }
    }
    fn prepare(&mut self, count: usize) -> bool {
        self.wires.clear();
        self.board.clear();
        for row in self.ports[..LOW * 6].chunks_exact(6) {
            let w = f64::from(row[0]);
            let motion = Axis::new(w, f64::from(row[1]), 0., &[0.; 6]);
            self.board.push(PlateMode {
                motion,
                w,
                mic: std::array::from_fn(|j| f64::from(row[j + 2])),
            });
        }
        // The file interleaves normal and rolling coefficients as f32.
        // Deinterleave and widen once, so the audio loop streams both rows.
        for (foot, rows) in self
            .feet
            .iter_mut()
            .zip(self.ports[LOW * 6..].chunks_exact(2 * LOW))
        {
            for (k, pair) in rows.chunks_exact(2).enumerate() {
                foot[0][k] = f64::from(pair[0]);
                foot[1][k] = f64::from(pair[1]);
            }
        }
        let mut data = &self.ports[LOW * (6 + 2 * WIRES)..];
        for row in self.geometry.chunks_exact(WIDTH) {
            self.wires.push(Wire::new(row, &mut data));
        }
        self.ports.len() - data.len() == count
    }
    fn key(&mut self, midi: usize, velocity: f64, ranks: u32) {
        for (j, w) in self.wires.iter_mut().enumerate() {
            if midi == 0 || j / 2 + 36 == midi {
                if midi != 0 && velocity > 0. && ranks & (1 << (j % 2)) != 0 {
                    w.press(velocity);
                } else {
                    w.held = false;
                }
            }
        }
    }
    fn render(&mut self, frames: usize) -> usize {
        if frames > BLOCK {
            return 0;
        }
        // A zero-length split has no last sample. In particular, do not
        // enter ring() and clear the force of a still-loaded quill.
        if frames == 0 {
            return self.wires.iter().filter(|w| w.active).count()
                + usize::from(self.salon.remaining > 0);
        }
        let mut pressure = [[0.; 2]; BLOCK];
        let mut active = 0;
        let data = &mut self.output;
        let loads = &mut self.loads[..frames];
        loads.fill([0.; LOW]);
        for (i, w) in self.wires.iter_mut().enumerate() {
            if w.active {
                let foot = &self.feet[i];
                let mut pull = [[0.; 2]; BLOCK];
                if w.free_block(frames) {
                    w.ring::<false>(&mut pressure[..frames], &mut pull[..frames]);
                } else if !w.held && !w.loaded && w.travel == 0. && w.age >= STROKE {
                    // A fully seated damper has constant drag. Never step past
                    // the exact sample at which a quiet wire can retire.
                    let mut i = 0;
                    while i < frames && w.active {
                        let end = frames.min(i + 256 - w.age % 256);
                        w.ring::<true>(&mut pressure[i..end], &mut pull[i..end]);
                        w.retire();
                        i = end;
                    }
                } else {
                    let mut i = 0;
                    while i < frames && w.active {
                        let loaded = w.loaded;
                        pull[i] = w.step(&mut pressure[i]);
                        i += 1;
                        // Escape can fall anywhere in the block. The escape
                        // sample itself still belongs to the contact solver.
                        if loaded && !w.loaded && w.active && i < frames && w.free_block(frames - i)
                        {
                            w.ring::<false>(&mut pressure[i..frames], &mut pull[i..frames]);
                            break;
                        }
                    }
                }
                // Reuse each modal coefficient for two adjacent frames.
                let (pairs, rest) = loads.as_chunks_mut::<2>();
                for ([a, b], forces) in pairs.iter_mut().zip(pull.as_chunks::<2>().0) {
                    let [[n0, r0], [n1, r1]] = *forces;
                    for k in 0..LOW {
                        let n = foot[0][k];
                        let r = foot[1][k];
                        a[k] += n0 * n + r0 * r;
                        b[k] += n1 * n + r1 * r;
                    }
                }
                if let [last] = rest {
                    let [normal, roll] = pull[frames - 1];
                    for (k, f) in last.iter_mut().enumerate() {
                        *f += normal * foot[0][k] + roll * foot[1][k];
                    }
                }
                active += usize::from(w.active);
            }
            data[BLOCK * 2 + i] = w.height() as f32;
            data[BLOCK * 2 + WIRES + i] = if w.active { w.energy() as f32 } else { 0. };
            data[BLOCK * 2 + 2 * WIRES + i] = w.force as f32;
        }
        for (i, pair) in pressure[..frames].iter_mut().enumerate() {
            for (m, &force) in self.board.iter_mut().zip(&loads[i]) {
                m.step(force, pair);
            }
        }
        self.salon.receive(&mut pressure[..frames]);
        for (i, pair) in pressure[..frames].iter().enumerate() {
            // One fixed calibration for every construction, with chord headroom.
            data[i] = (pair[0] / 3.) as f32;
            data[BLOCK + i] = (pair[1] / 3.) as f32;
        }
        if active != 0
            || self
                .board
                .iter()
                .any(|m| m.motion.u * m.motion.u + m.motion.v * m.motion.v > 1e-17)
        {
            self.salon.remaining = self.salon.outgoing.len() - (BLOCK - 1);
        } else {
            self.salon.remaining = self.salon.remaining.saturating_sub(frames);
        }
        active + usize::from(self.salon.remaining > 0)
    }
}

// Unique unmangled ABI names in this standalone cdylib. No foreign pointers
// enter Rust. Host views use stable storage after construction.
#[allow(unsafe_code)]
mod abi {
    use super::*;
    use std::cell::RefCell;
    thread_local! { static BANK: RefCell<Bank> = RefCell::new(Bank::allocate()); }
    #[unsafe(no_mangle)]
    pub extern "C" fn pluck_geometry() -> *const f64 {
        BANK.with_borrow(|b| b.geometry.as_ptr())
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn pluck_ports() -> *const f32 {
        BANK.with_borrow(|b| b.ports.as_ptr())
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn pluck_prepare(count: usize) -> bool {
        BANK.with_borrow_mut(|b| b.prepare(count))
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn pluck_key(key: usize, velocity: f64, ranks: u32) {
        BANK.with_borrow_mut(|b| b.key(key, velocity, ranks));
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn pluck_output() -> *const f32 {
        BANK.with_borrow(|b| b.output.as_ptr())
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn pluck_render(frames: usize) -> usize {
        BANK.with_borrow_mut(|b| b.render(frames))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g1_damped_pole() {
        let w = TAU * 440.;
        let gamma = 1.5;
        let mut a = Axis::new(w, 2. * gamma, 0., &[0.; 6]);
        a.v = 1.;
        let wd = (w * w - gamma * gamma).sqrt();
        for i in 1..=4800 {
            a.step(0., 1., &mut [0.; 2]);
            let t = i as f64 / RATE;
            let expected = w / wd * (-gamma * t).exp() * (wd * t).sin();
            assert!((a.u - expected).abs() < 1e-11);
        }
    }

    fn pluck() -> Wire {
        let data = [0.; 12 * 80];
        Wire::new(
            &[
                0.653,
                0.000518508,
                7.18129e-5,
                60.53274,
                0.081,
                0.00029,
                0.00038,
                0.007,
                0.0015,
                0.006,
                0.00125,
                0.00041369,
                3.6e9,
            ],
            &mut data.as_slice(),
        )
    }

    #[test]
    fn g3_tap_rings_then_damps_and_can_restrike() {
        let mut wire = pluck();
        for n in 0..2 {
            wire.press(0.7);
            wire.held = false;
            let mut contact = false;
            for _ in 0..1920 {
                wire.step(&mut [0.; 2]);
                contact |= wire.force > 0.;
            }
            assert!(contact && !wire.loaded && wire.energy() > 1e-9);
            if n == 0 {
                continue;
            }
            for _ in 0..48000 {
                if !wire.active {
                    break;
                }
                wire.step(&mut [0.; 2]);
            }
            assert!(!wire.active);
            assert_eq!(wire.energy(), 0.);
        }
    }

    #[test]
    fn g5_empty_block_preserves_loaded_quill() {
        let mut b = Bank::allocate();
        b.wires.push(pluck());
        b.key(36, 0.7, 1);
        for _ in 0..STROKE / 32 {
            let active = b.render(32);
            if b.output[2 * BLOCK + 2 * WIRES] > 0. {
                let before = b.output.clone();
                assert_eq!(b.render(0), active);
                assert_eq!(b.output, before);
                return;
            }
        }
        panic!("expected a loaded quill");
    }

    #[test]
    fn g5_pressure_independent_of_block_size() {
        let render = |size: usize| {
            let mut b = Bank::allocate();
            b.wires.push(pluck());
            b.wires.push(pluck());
            b.feet[0][0][0] = 1.;
            b.board.push(PlateMode {
                motion: Axis::new(2000., 8., 0., &[0.; 6]),
                w: 2000.,
                mic: [1., 0., 0., 0.],
            });
            b.key(36, 0.7, 1);
            let mut p = Vec::new();
            while p.len() < 8192 {
                if p.len() == 1321 {
                    b.key(36, 0., 1);
                }
                let end = if p.len() < 1321 { 1321 } else { 8192 };
                let n = size.min(end - p.len());
                b.render(n);
                p.extend_from_slice(&b.output[..n]);
            }
            assert!(p.iter().any(|v| v.abs() > 1e-7));
            assert_eq!(b.wires[1].energy(), 0.);
            p
        };
        assert_eq!(render(128), render(37));
    }
}
