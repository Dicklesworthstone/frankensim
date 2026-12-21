//! Real-time, two-axis flexural detents coupled to tensioned spans and a
//! compliant structure. The packet adapter supplies a 48 kHz clock.
#[path = "../../fs-aeroac/src/room/compact.rs"]
mod compact;
#[allow(dead_code)]
#[path = "../../fs-aeroac/src/cylinder_flow.rs"]
mod cylinder_flow;
mod description;
#[allow(dead_code)]
#[path = "../../fs-tribo/src/flexural_detent.rs"]
mod flexural_detent;
#[path = "../../fs-aeroac/src/room/lattice.rs"]
mod lattice;
#[path = "../../fs-modal/src/time/linear_step.rs"]
mod linear_step;
#[allow(dead_code)]
#[path = "../../fs-modal/src/pinned_span.rs"]
mod pinned_span;
#[cfg(feature = "soundbox")]
mod soundbox;
#[path = "../../fs-modal/src/time/transverse.rs"]
mod transverse;
use description::{
    BAND_HZ, BENDING_LOSS, BLOCK, DAMPER_DRAG_N_S_M, DAMPER_LIFT, DAMPER_WIDTH_M, HARMONICS, LOW,
    RATE, RHO_KG_M3, STROKE, VISCOSITY_PA_S, WIDTH, WIRES,
};
use flexural_detent::Leaf;
use linear_step::EnergyStep;
use pinned_span::PinnedSpan;
#[cfg(feature = "soundbox")]
use std::f64::consts::PI;
use std::f64::consts::TAU;
use transverse::{Axis, TransverseMode};

impl Axis {
    #[cfg(any(test, feature = "soundbox"))]
    fn new(w: f64, loss: f64, reaction: f64, port: &[f32]) -> Self {
        Self::try_new(w, loss, reaction, port).expect("passive loaded mode")
    }

    fn try_new(w: f64, loss: f64, reaction: f64, port: &[f32]) -> Option<Self> {
        let &[real, imag, l0, l1, r0, r1] = port.first_chunk::<6>()?;
        let map =
            EnergyStep::on_support(w, loss, RATE, reaction, [f64::from(real), f64::from(imag)])?;
        let p = |x: f32| f64::from(x) * reaction;
        Self::projected(map, [[p(l0), p(l1)], [p(r0), p(r1)]])
    }
}

struct Wire {
    leaf: Leaf,
    modes: Vec<TransverseMode>,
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
    fn new(row: &[f64], table: &mut &[f32]) -> Option<Self> {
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
        ] = <[f64; WIDTH]>::try_from(row).ok()?;
        if !row.iter().all(|x| x.is_finite())
            || !(x > 0. && x < length && tension > 0. && lift > 0. && clearance >= 0.)
        {
            return None;
        }
        let leaf = Leaf::try_rectangular(leaf_len, overlap, width, thickness, modulus)?;
        let span = PinnedSpan {
            length_m: length,
            line_mass_kg_m: mu,
            preload_n: tension,
            rigidity_n_m2: ei,
        };
        let mut modes = Vec::new();
        for n in 1..=HARMONICS {
            let mode = span.mode(n)?;
            let (w, k) = (mode.omega, mode.k);
            if w >= TAU * BAND_HZ {
                break;
            }
            let drag = cylinder_flow::thin_layer(diameter, w, RHO_KG_M3, VISCOSITY_PA_S)? / mu;
            let loss = drag + BENDING_LOSS * w * ei * k * k / mode.restoring_n;
            let reaction = mode.end_reaction();
            let shape = mode.shape(x);
            // Diagonal projection of drag at the pluck point. A finite 8 mm
            // felt spreads the load about that point, including at nodes.
            let weight = mode.mean_square(x, DAMPER_WIDTH_M);
            let (pair, rest) = table.split_first_chunk::<12>()?;
            modes.push(TransverseMode::new(
                shape / w,
                reaction,
                (-DAMPER_DRAG_N_S_M * weight / RATE).exp(),
                [
                    Axis::try_new(w, loss, reaction, &pair[..6])?,
                    Axis::try_new(w, loss, reaction, &pair[6..])?,
                ],
            )?);
            *table = rest;
        }
        if modes.is_empty() {
            return None;
        }
        Some(Self {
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
        })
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
        transverse::energy(&self.modes)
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

    // The contact schedule permits one unforced block.
    fn ring<const DAMPED: bool>(&mut self, out: &mut [[f64; 2]], pull: &mut [[f64; 2]]) {
        self.force = 0.;
        self.age += out.len();
        transverse::coast::<DAMPED>(&mut self.modes, out, pull);
    }

    #[inline]
    fn step(&mut self, out: &mut [f64; 2]) -> [f64; 2] {
        self.age += 1;
        self.travel = self.advance_key(self.travel, self.age);
        let h = self.height() * self.lift;
        let mut force = [0.; 2];
        if self.loaded && h > self.clearance {
            let pos = transverse::displacement(&self.modes);
            // A restrike outside the small-slope contact domain bypasses
            // the string, just as a leaf that has already passed does.
            if let Some(c) = self.leaf.try_touch(h - self.clearance, pos) {
                self.loaded = !c.released;
                force = c.force;
            } else {
                self.loaded = false;
            }
        }
        self.force = force[0];
        let shut = if !self.held && self.age >= STROKE {
            (1. - h / DAMPER_LIFT).max(0.).powi(2)
        } else {
            0.
        };
        let pull = transverse::advance(&mut self.modes, force, shut, out);
        self.retire();
        pull
    }

    fn retire(&mut self) {
        // Fixed sample boundaries keep retirement independent of render size.
        if !self.held && self.travel == 0. && self.age % 256 == 0 && self.energy() < 1e-14 {
            self.active = false;
            transverse::clear(&mut self.modes);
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
        let v = a.v;
        let step = EnergyStep {
            a: a.a,
            b: a.b,
            d: a.d,
        };
        [a.u, a.v] = step.advance(a.u, v, bias);
        let acceleration = (a.v - v) * RATE;
        let quadrature = -0.5 * self.w * (a.v + v);
        p[0] += self.mic[0] * acceleration + self.mic[1] * quadrature;
        p[1] += self.mic[2] * acceleration + self.mic[3] * quadrature;
    }
}

struct Bank {
    room: compact::Reflections<2>,
    remaining: usize,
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
            room: description::room(),
            remaining: 0,
            wires: Vec::new(),
            board: Vec::new(),
            loads: vec![[0.; LOW]; BLOCK],
            feet: vec![[[0.; LOW]; 2]; WIRES],
            geometry: vec![0.; WIRES * WIDTH],
            ports: vec![0.; LOW * (6 + 2 * WIRES) + WIRES * HARMONICS * 12],
            output: vec![0.; BLOCK * 2 + WIRES * 3],
        }
    }
    fn prepare(&mut self, count: usize) -> bool {
        const FIXED: usize = LOW * (6 + 2 * WIRES);
        if !(FIXED..=self.ports.len()).contains(&count)
            || !self.ports[..count].iter().all(|x| x.is_finite())
        {
            return false;
        }
        // A failed hot reload must leave the currently ringing bank intact.
        let mut board = Vec::with_capacity(LOW);
        for row in self.ports[..LOW * 6].chunks_exact(6) {
            let w = f64::from(row[0]);
            let Some(motion) = Axis::try_new(w, f64::from(row[1]), 0., &[0.; 6]) else {
                return false;
            };
            board.push(PlateMode {
                motion,
                w,
                mic: std::array::from_fn(|j| f64::from(row[j + 2])),
            });
        }
        let mut data = &self.ports[FIXED..count];
        let mut wires = Vec::with_capacity(WIRES);
        for row in self.geometry.chunks_exact(WIDTH) {
            let Some(wire) = Wire::new(row, &mut data) else {
                return false;
            };
            wires.push(wire);
        }
        if !data.is_empty() {
            return false;
        }
        self.board = board;
        self.wires = wires;
        self.room.clear();
        self.remaining = 0;
        // The file interleaves normal and rolling coefficients as f32.
        // Deinterleave and widen once, so the audio loop streams both rows.
        for (foot, rows) in self
            .feet
            .iter_mut()
            .zip(self.ports[LOW * 6..FIXED].chunks_exact(2 * LOW))
        {
            for (k, pair) in rows.chunks_exact(2).enumerate() {
                foot[0][k] = f64::from(pair[0]);
                foot[1][k] = f64::from(pair[1]);
            }
        }
        true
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
                + usize::from(self.remaining > 0);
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
        assert!(self.room.receive(&mut pressure[..frames]));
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
            self.remaining = self.room.tail_frames();
        } else {
            self.remaining = self.remaining.saturating_sub(frames);
        }
        active + usize::from(self.remaining > 0)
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

    const CONSTRUCTION: [f64; WIDTH] = [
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
    ];

    fn pluck() -> Wire {
        let data = [0.; 12 * 80];
        Wire::new(&CONSTRUCTION, &mut data.as_slice()).unwrap()
    }

    #[test]
    fn g5_refused_construction_keeps_pressure_and_motion() {
        let configured = || {
            let mut bank = Bank::allocate();
            for row in bank.geometry.chunks_exact_mut(WIDTH) {
                row.copy_from_slice(&CONSTRUCTION);
            }
            for row in bank.ports[..6 * LOW].chunks_exact_mut(6) {
                row[0] = 2000.;
            }
            bank.ports[2] = 1.;
            bank.ports[6 * LOW] = 1.;
            let count = LOW * (6 + 2 * WIRES) + WIRES * 12 * pluck().modes.len();
            assert!(bank.prepare(count));
            bank.key(36, 0.7, 1);
            for _ in 0..10 {
                bank.render(BLOCK);
            }
            assert!(bank.output[..BLOCK].iter().any(|&p| p != 0.));
            (bank, count)
        };
        let (mut reference, _) = configured();
        let (mut live, count) = configured();
        for size in [0, count - 1, count + 1, usize::MAX] {
            assert!(!live.prepare(size));
        }
        live.ports[6 * LOW] = 0.;
        live.ports[count - 6] = -1.;
        assert!(!live.prepare(count));
        live.ports[count - 6] = 0.;
        live.ports[count - 1] = f32::NAN;
        assert!(!live.prepare(count));
        live.ports[count - 1] = 0.;
        live.geometry[WIRES * WIDTH - 1] = 0.;
        assert!(!live.prepare(count));
        assert_eq!(reference.output, live.output);
        for _ in 0..16 {
            assert_eq!(reference.render(BLOCK), live.render(BLOCK));
            assert_eq!(reference.output, live.output);
        }
        // A valid replacement starts a new construction in a quiet room.
        live.geometry[WIRES * WIDTH - 1] = CONSTRUCTION[WIDTH - 1];
        assert!(live.prepare(count));
        for _ in 0..=live.room.tail_frames() / BLOCK {
            assert_eq!(live.render(BLOCK), 0);
            assert!(live.output.iter().all(|&v| v == 0.));
        }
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
