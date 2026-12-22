//! Real-time, two-axis flexural detents coupled to tensioned spans and a
//! compliant structure. The packet adapter supplies a 48 kHz clock.
mod action;
#[path = "../../fs-aeroac/src/room/compact.rs"]
mod compact;
#[allow(dead_code)]
#[path = "../../fs-aeroac/src/cylinder_flow.rs"]
mod cylinder_flow;
mod description;
#[allow(dead_code)]
#[path = "../../fs-tribo/src/flexural_detent.rs"]
mod flexural_detent;
#[cfg(feature = "kernel")]
pub mod kernel;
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

#[derive(Clone)]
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
    end: Option<Support>,
}

// Elastic modal coordinates move relative to the straight chord.
// The support carries the residual point force and chord stiffness.
#[derive(Clone, Default)]
struct Support {
    station: f64,
    residual: f64,
    stiffness: f64,
    position: [f64; 2],
    before: [f64; 2],
}

impl Support {
    fn shift(&mut self, modes: &mut [TransverseMode], next: [f64; 2]) {
        let old = std::mem::replace(&mut self.position, next);
        self.before = transverse::rebase(modes, [next[0] - old[0], next[1] - old[1]]);
    }

    fn reaction(&self, after: [f64; 2], force: [f64; 2]) -> [f64; 2] {
        std::array::from_fn(|i| {
            0.5 * (self.before[i] + after[i]) + self.residual * force[i]
                - self.stiffness * self.position[i]
        })
    }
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
            end: None,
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
        let (h, shut) = self.advance_stroke();
        let pull = self.contact(h, shut, out);
        self.retire();
        pull
    }

    fn advance_stroke(&mut self) -> (f64, f64) {
        self.age += 1;
        self.travel = self.advance_key(self.travel, self.age);
        let h = self.height() * self.lift;
        let shut = if !self.held && self.age >= STROKE {
            (1. - h / DAMPER_LIFT).max(0.).powi(2)
        } else {
            0.
        };
        (h, shut)
    }

    #[inline]
    fn contact_force(&mut self, h: f64, point: Option<[f64; 2]>) -> [f64; 2] {
        let mut force = [0.; 2];
        if self.loaded && h > self.clearance {
            let mut pos = point.unwrap_or_else(|| transverse::displacement(&self.modes));
            if let Some(end) = &self.end {
                for (p, h) in pos.iter_mut().zip(end.position) {
                    *p += end.station * h;
                }
            }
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
        force
    }

    #[inline]
    fn contact(&mut self, h: f64, shut: f64, out: &mut [f64; 2]) -> [f64; 2] {
        let force = self.contact_force(h, None);
        let pull = transverse::advance(&mut self.modes, force, shut, out);
        match &self.end {
            Some(end) if self.held => end.reaction(pull, force),
            _ => pull,
        }
    }

    fn retire(&mut self) {
        // Fixed sample boundaries keep retirement independent of render size.
        if !self.held && self.travel == 0. && self.age % 256 == 0 && self.energy() < 1e-14 {
            self.active = false;
            transverse::clear(&mut self.modes);
            if let Some(end) = &mut self.end {
                end.position = [0.; 2];
            }
        }
    }
}

#[derive(Clone, Copy)]
struct PlateMode {
    motion: Axis,
    w: f64,
    mic: [f64; 4],
}

impl PlateMode {
    fn read(row: &[f32]) -> Option<Self> {
        let w = f64::from(row[0]);
        let motion = Axis::try_new(w, f64::from(row[1]), 0., &[0.; 6])?;
        Some(Self {
            motion,
            w,
            mic: std::array::from_fn(|i| f64::from(row[2 + i])),
        })
    }

    fn step(&mut self, force: f64, p: &mut [f64; 2]) {
        self.move_by(force / self.w, 0., p);
    }

    fn move_by(&mut self, bias: f64, impulse: f64, p: &mut [f64; 2]) {
        let a = &mut self.motion;
        let v = a.v;
        let step = EnergyStep {
            a: a.a,
            b: a.b,
            d: a.d,
        };
        [a.u, a.v] = step.advance(a.u, v + impulse, bias);
        let acceleration = (a.v - v) * RATE;
        let quadrature = -0.5 * self.w * (a.v + v);
        p[0] += self.mic[0] * acceleration + self.mic[1] * quadrature;
        p[1] += self.mic[2] * acceleration + self.mic[3] * quadrature;
    }
}

// At each sample read the same board position at every active port.
// The transpose returns their total impulse before the free plate step.
struct Coupling<'a> {
    modes: &'a mut [PlateMode],
    feet: &'a [[[f64; LOW]; 2]],
}

impl Coupling<'_> {
    fn read(&self, wires: &mut [Wire], active: &[usize]) {
        let q: [f64; LOW] = std::array::from_fn(|j| self.modes[j].motion.u / self.modes[j].w);
        for &k in active {
            for i in [2 * k, 2 * k + 1] {
                let span = &mut wires[i];
                if !span.held {
                    continue;
                }
                if let Some(end) = &mut span.end {
                    let pos = self.feet[i]
                        .each_ref()
                        .map(|row| row.iter().zip(&q).map(|(s, x)| s * x).sum());
                    end.shift(&mut span.modes, pos);
                }
            }
        }
    }

    fn advance(&mut self, keys: &[action::Action], active: &[usize], t: usize, out: &mut [f64; 2]) {
        let mut load = [0.; LOW];
        for &k in active {
            for (i, block) in keys[k].pulls.iter().enumerate() {
                let foot = &self.feet[2 * k + i];
                let [n, r] = block[t];
                if n == 0. && r == 0. {
                    continue;
                }
                for j in 0..LOW {
                    load[j] += n * foot[0][j] + r * foot[1][j];
                }
            }
        }
        for (mode, f) in self.modes.iter_mut().zip(load) {
            mode.move_by(0., f / RATE, out);
        }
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
    hand: Vec<f64>,
    manual: Option<action::Manual>,
    mobile: bool,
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
            hand: vec![0.; action::TABLE + action::POSE + 2],
            manual: None,
            mobile: false,
            ports: vec![0.; LOW * (6 + 2 * WIRES) + WIRES * HARMONICS * 12],
            output: vec![0.; action::SUPPORT + 4],
        }
    }
    fn attach(&mut self, count: usize) -> bool {
        let Some(manual) = action::Manual::read(&self.hand, &self.geometry) else {
            return false;
        };
        if !self.prepare(count) {
            return false;
        }
        self.manual = Some(manual);
        true
    }
    // Only for mass-normalised ports whose local mobility excludes the
    // explicitly advanced modes. Older tables already include that load.
    fn connect(&mut self, count: usize, stop_len: usize) -> bool {
        let Some(stations) = self.ports.get(count..count.saturating_add(stop_len)) else {
            return false;
        };
        let Some(stop) = action::Stop::read(stations) else {
            return false;
        };
        if !self.attach(count) {
            return false;
        }
        self.manual.as_mut().unwrap().stop = stop;
        for (w, row) in self.wires.iter_mut().zip(self.geometry.chunks_exact(WIDTH)) {
            let span = PinnedSpan {
                length_m: row[0],
                line_mass_kg_m: row[1],
                rigidity_n_m2: row[2],
                preload_n: row[3],
            };
            let station = row[4] / span.length_m;
            let mut residual = station;
            for i in 1..=w.modes.len() {
                let mode = span.mode(i).expect("mode admitted at attach");
                residual -= mode.support_lifts()[1] * mode.shape(row[4]);
            }
            w.end = Some(Support {
                station,
                residual,
                stiffness: span.preload_n / span.length_m,
                ..Support::default()
            });
        }
        self.room = description::chamber();
        self.mobile = true;
        true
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
            let Some(mode) = PlateMode::read(row) else {
                return false;
            };
            board.push(mode);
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
        self.manual = None;
        if self.mobile {
            self.room = description::room();
            self.mobile = false;
        }
        self.output.fill(0.);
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
        self.gesture(midi, velocity, ranks, 0.55, 0.);
    }
    fn gesture(&mut self, midi: usize, velocity: f64, ranks: u32, lift: f64, pressure: f64) {
        if !velocity.is_finite() {
            return;
        }
        if let Some(manual) = &mut self.manual {
            if midi == 0 {
                for key in &mut manual.keys {
                    key.release(lift, true);
                }
            } else if (36..36 + WIRES / 2).contains(&midi) {
                if velocity > 0. {
                    manual.strike(
                        midi - 36,
                        velocity,
                        ranks,
                        &self.hand[action::TABLE..],
                        pressure,
                    );
                    let start = 2 * (midi - 36);
                    manual.keys[midi - 36].prime(&mut self.wires[start..start + 2]);
                } else {
                    manual.keys[midi - 36].release(lift, false);
                }
            }
            return;
        }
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
            let busy = self.manual.as_ref().is_some_and(action::Manual::busy);
            return self.wires.iter().filter(|w| w.active).count()
                + usize::from(self.remaining > 0 || busy);
        }
        let mut pressure = [[0.; 2]; BLOCK];
        let mut active = 0;
        let data = &mut self.output;
        let loads = &mut self.loads[..frames];
        loads.fill([0.; LOW]);
        if let Some(manual) = &mut self.manual {
            manual.operate(
                &mut self.wires,
                &mut pressure[..frames],
                &mut data[action::SUPPORT..],
                self.mobile.then_some(Coupling {
                    modes: &mut self.board,
                    feet: &self.feet,
                }),
            );
        }
        for (k, pair) in self.wires.chunks_mut(2).enumerate() {
            let action = self.manual.as_ref().map(|m| &m.keys[k]);
            let driven = action.is_some_and(|a| a.driven);
            if let Some(a) = action {
                let start = BLOCK * 2 + WIRES * 3 + k * action::PROBES;
                data[start..start + action::PROBES].copy_from_slice(&a.probes);
            }
            for (j, w) in pair.iter_mut().enumerate() {
                let i = k * 2 + j;
                if self.mobile {
                    active += usize::from(w.active);
                } else if w.active || driven {
                    let foot = &self.feet[i];
                    let mut cam = [[0.; 2]; BLOCK];
                    let pull = if let Some(a) = action {
                        &a.pulls[j]
                    } else {
                        let pull = &mut cam;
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
                                if loaded
                                    && !w.loaded
                                    && w.active
                                    && i < frames
                                    && w.free_block(frames - i)
                                {
                                    w.ring::<false>(&mut pressure[i..frames], &mut pull[i..frames]);
                                    break;
                                }
                            }
                        }
                        &cam
                    };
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
                data[BLOCK * 2 + i] = if driven { w.travel } else { w.height() } as f32;
                data[BLOCK * 2 + WIRES + i] = if w.active { w.energy() as f32 } else { 0. };
                data[BLOCK * 2 + 2 * WIRES + i] = w.force as f32;
            }
        }
        if !self.mobile {
            for (i, pair) in pressure[..frames].iter_mut().enumerate() {
                for (m, &force) in self.board.iter_mut().zip(&loads[i]) {
                    m.step(force, pair);
                }
            }
        }
        assert!(self.room.receive(&mut pressure[..frames]));
        for (i, pair) in pressure[..frames].iter().enumerate() {
            // One fixed calibration for every construction, with chord headroom.
            data[i] = (pair[0] / 3.) as f32;
            data[BLOCK + i] = (pair[1] / 3.) as f32;
        }
        if active != 0
            || self.manual.as_ref().is_some_and(|m| m.stop.moving())
            || self
                .board
                .iter()
                .any(|m| m.motion.u * m.motion.u + m.motion.v * m.motion.v > 1e-17)
        {
            self.remaining = self.room.tail_frames();
        } else {
            self.remaining = self.remaining.saturating_sub(frames);
        }
        active
            + usize::from(
                self.remaining > 0 || self.manual.as_ref().is_some_and(action::Manual::busy),
            )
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
    pub extern "C" fn pluck_hand() -> *const f64 {
        BANK.with_borrow(|b| b.hand.as_ptr())
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn pluck_attach(count: usize) -> bool {
        BANK.with_borrow_mut(|b| b.attach(count))
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn pluck_connect(count: usize, stop_len: usize) -> bool {
        BANK.with_borrow_mut(|b| b.connect(count, stop_len))
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn pluck_arm(upper: f64, forearm: f64, mass: f64) -> bool {
        BANK.with_borrow_mut(|b| {
            b.manual
                .as_mut()
                .is_some_and(|m| m.support(upper, forearm, mass))
        })
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn pluck_gesture(
        key: usize,
        velocity: f64,
        ranks: u32,
        lift: f64,
        pressure: f64,
    ) {
        BANK.with_borrow_mut(|b| b.gesture(key, velocity, ranks, lift, pressure));
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn pluck_pressure(key: usize, force: f64) {
        BANK.with_borrow_mut(|b| {
            if let Some(manual) = &mut b.manual
                && (36..36 + WIRES / 2).contains(&key)
            {
                manual.keys[key - 36].pressure(force);
            }
        });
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

    pub(super) const CONSTRUCTION: [f64; WIDTH] = [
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

    fn operated() -> Bank {
        let mut bank = Bank::allocate();
        // One study index repeated in the five anatomy slots.
        for card in bank.hand[..action::CARDS].chunks_exact_mut(21) {
            card.copy_from_slice(&[
                0.045, 0.025, 0.020, 0.01927, 0.00603, 0.00613, 0.0154, 0.0107, 0.0076, 0.0167,
                0.009, 0., 0.0074, 0.00111, 0.0046, 0.00052, 3e9, 0.0042, 0.00063, 0.00024, 0.69,
            ]);
        }
        bank.hand[action::CARDS] = 0.0015;
        for row in bank.hand[action::CARDS + 1..action::TABLE].chunks_exact_mut(5) {
            row.copy_from_slice(&[0.116, 0.000195, 0.0025, 0.0008, 0.004]);
        }
        bank.hand[action::TABLE..][..action::POSE]
            .copy_from_slice(&[1., 0.105, 0.18, -0.76, -1.39, 1.55, 1.6, 0.]);
        for row in bank.geometry.chunks_exact_mut(WIDTH) {
            row.copy_from_slice(&CONSTRUCTION);
        }
        for row in bank.ports[..LOW * 6].chunks_exact_mut(6) {
            row[0] = 2000.;
        }
        bank.ports[2] = 1.;
        bank.ports[6 * LOW] = 1.;
        let n = LOW * (6 + 2 * WIRES) + WIRES * 12 * pluck().modes.len();
        assert!(bank.attach(n));
        bank
    }

    #[test]
    fn g3_common_stop_speaks_only_when_a_follower_loads_it() {
        let mut bank = operated();
        let n = LOW * (6 + 2 * WIRES) + WIRES * 12 * pluck().modes.len();
        let len = 6 + WIRES;
        // Silence the body receiver. A single beam mode above the
        // followers can be heard directly at the left receiver.
        bank.ports[2] = 0.;
        bank.ports[n..n + 3].copy_from_slice(&[800., 15., 0.002]);
        assert!(!bank.connect(n, len - 1));
        for projection in [0., 1.] {
            bank.ports[n + 6..n + 8].fill(projection);
            assert!(bank.connect(n, len));
            bank.key(36, 1., 3);
            let mut peak = 0_f32;
            for _ in 0..40 {
                bank.render(BLOCK);
                for x in &bank.output[..BLOCK] {
                    assert!(x.is_finite());
                    peak = peak.max(x.abs());
                }
            }
            assert_eq!(bank.manual.as_ref().unwrap().stop.moving(), projection > 0.);
            assert_eq!(peak > 0., projection > 0.);
        }
    }

    #[test]
    fn g3_raised_unstruck_span_answers_only_through_the_shared_support() {
        let play = |transfer: f32, block| {
            let mut bank = operated();
            let n = LOW * (6 + 2 * WIRES) + WIRES * 12 * bank.wires[0].modes.len();
            // Two tensile spans clamped to the same flexible bracket.
            // Remove the second projection to break the mechanical path.
            bank.ports[6 * LOW + 2 * LOW] = transfer;
            assert!(bank.connect(n, 0));
            bank.key(36, 0.7, 1);
            let mut trace = Vec::new();
            let mut peak = 0_f64;
            for duration in [6533_usize, 17411] {
                let mut left = duration;
                while left > 0 {
                    let m = left.min(block);
                    bank.render(m);
                    trace.extend_from_slice(&bank.output[..m]);
                    left -= m;
                    assert_eq!(bank.wires[1].force, 0.);
                    peak = peak.max(bank.wires[1].energy());
                }
                bank.key(36, 0., 1);
            }
            assert!(!bank.wires.iter().any(|w| w.held));
            assert!(trace.iter().all(|v| v.is_finite()));
            (trace, peak)
        };
        let (linked, energy) = play(1., BLOCK);
        assert!(energy > 1e-14);
        let (apart, energy) = play(0., BLOCK);
        assert_eq!(energy, 0.);
        assert_ne!(linked, apart);
        for n in [1, 37, 83] {
            let (split, _) = play(1., n);
            assert_eq!(linked.iter().zip(split).position(|(&a, b)| a != b), None);
        }
    }

    #[test]
    fn g3_reaction_crosses_digits_only_on_the_same_arm() {
        let chord = |second: Option<f64>| {
            let mut bank = operated();
            let manual = bank.manual.as_mut().unwrap();
            assert!(!manual.support(0.30, 0.28, f64::NAN));
            assert!(manual.support(0.30, 0.28, 0.45));
            bank.hand[action::TABLE + action::POSE..].copy_from_slice(&[0.27, 0.30]);
            bank.key(36, 0.7, 3);
            if let Some(id) = second {
                bank.hand[action::TABLE] = id;
                bank.key(37, 0.7, 3);
            }
            let mut peak = 0_f32;
            for _ in 0..40 {
                bank.render(64);
                let load = bank.output[action::SUPPORT + 1];
                let digit = BLOCK * 2 + WIRES * 3 + 7;
                let sum = bank.output[digit] + bank.output[digit + action::PROBES];
                assert!((load + bank.output[action::SUPPORT + 3] - sum).abs() < 1e-5);
                peak = peak.max(-bank.output[action::SUPPORT]);
            }
            (peak, bank.wires[0].energy())
        };
        let one = chord(None);
        assert!(one.0 > 0. && one.1 > 0.);
        assert_eq!(one, chord(Some(6.)));
        let two = chord(Some(2.));
        assert!(two.0 > one.0 && two.1 > 0. && two.1 != one.1);
    }

    #[test]
    fn g5_wrist_and_sounding_chord_at_arbitrary_block_boundaries() {
        let play = |block: usize| {
            let mut bank = operated();
            assert!(bank.manual.as_mut().unwrap().support(0.30, 0.28, 0.45));
            let mut samples = Vec::new();
            for (key, v, duration) in [
                (36, 0.45, 1573),
                (39, 0.8, 1909),
                (36, 0., 3251),
                (39, 0., 9421),
            ] {
                bank.hand[action::TABLE] = if key == 36 { 1. } else { 2. };
                bank.hand[action::TABLE + action::POSE..].copy_from_slice(&[0.27, 0.30]);
                bank.key(key, v, 3);
                let mut left = duration;
                while left > 0 {
                    let n = left.min(block);
                    bank.render(n);
                    samples.extend_from_slice(&bank.output[..n]);
                    left -= n;
                }
                samples.extend_from_slice(&bank.output[action::SUPPORT..]);
            }
            assert!(
                !bank
                    .manual
                    .as_ref()
                    .unwrap()
                    .keys
                    .iter()
                    .any(action::Action::busy)
            );
            samples
        };
        let full = play(BLOCK);
        for n in [1, 37, 83] {
            assert_eq!(play(n), full);
        }
    }

    #[test]
    fn g3_load_pressure_lift_and_restrike() {
        let mut both = operated();
        let mut solo = operated();
        both.gesture(36, 0.7, 3, 0.5, 0.);
        solo.gesture(36, 0.7, 1, 0.5, 0.);
        let row = 2 * BLOCK + 3 * WIRES;
        let mut split = false;
        for _ in 0..60 {
            both.render(BLOCK);
            solo.render(BLOCK);
            split |= both.output[row] != solo.output[row] && both.output[row + 7] > 0.;
        }
        assert!(split && both.wires[1].energy() > 1e-10);
        assert_eq!(solo.wires[1].energy(), 0.);
        let resting = both.output[row + 7];
        both.manual.as_mut().unwrap().keys[0].pressure(1.);
        for _ in 0..32 {
            both.render(BLOCK);
        }
        assert!(resting > 0.4 && both.output[row + 7] > resting + 0.5);
        both.gesture(36, 0., 3, 1., 0.);
        solo.gesture(36, 0., 1, 0., 0.);
        for _ in 0..10 {
            both.render(BLOCK);
            solo.render(BLOCK);
        }
        assert!(both.output[row] < solo.output[row]);
        both.gesture(36, 0.45, 2, 0., 0.);
        both.gesture(36, 0., 2, 1., 0.);
        let mut second = false;
        for _ in 0..400 {
            both.render(64);
            second |= both.wires[1].force > 0.;
        }
        assert!(second && !both.manual.unwrap().keys[0].busy());
    }

    #[test]
    fn g3_two_taps_delivered_together_still_rearm_both_followers() {
        let mut bank = operated();
        bank.key(36, 0.7, 1);
        bank.key(36, 0., 1);
        bank.key(36, 0.6, 2);
        bank.key(36, 0., 2);
        let mut touch = [None; 2];
        let mut returned = false;
        for sample in (0..15000).step_by(17) {
            bank.render(17);
            if bank.wires[0].force > 0. {
                touch[0].get_or_insert(sample);
                assert!(bank.wires[1].travel > 0.);
            } else if touch[0].is_some() && bank.wires.iter().take(2).all(|w| w.travel < 0.05) {
                returned = true;
            }
            if bank.wires[1].force > 0. {
                assert!(returned);
                touch[1].get_or_insert(sample);
            }
        }
        assert!(touch[1].unwrap() > touch[0].unwrap());
        assert!(!bank.manual.unwrap().keys[0].busy());
    }

    #[test]
    fn g5_dual_release_at_arbitrary_block_boundaries() {
        let play = |block| {
            let mut b = operated();
            let mut samples = Vec::new();
            for (velocity, ranks, n) in [
                (0.45, 3, 1195),
                (0., 3, 696),
                (0.87, 1, 1530),
                (0., 1, 19001),
            ] {
                b.key(36, velocity, ranks);
                let mut left = n;
                while left > 0 {
                    let frames = left.min(block);
                    b.render(frames);
                    samples.extend_from_slice(&b.output[..frames]);
                    left -= frames;
                }
            }
            assert!(samples.iter().any(|p| p.abs() > 1e-8));
            samples
        };
        let full = play(BLOCK);
        for n in [1, 37, 83] {
            assert_eq!(play(n), full);
        }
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
