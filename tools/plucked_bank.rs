---
[package]
edition = "2024"

[dependencies]
fs-modal = { path = "../crates/fs-modal" }
fs-exec = { path = "../crates/fs-exec" }
fs-alloc = { path = "../crates/fs-alloc" }

[profile.release.package."*"]
opt-level = 0
[profile.release.package.fs-modal]
opt-level = 3
---
#![forbid(unsafe_code)]
//! Offline finite-pick performance. Read SI assembly and control tables,
//! never audio. See data/instruments/phrases/k208.md.
#[allow(dead_code)]
#[path = "../crates/fs-aeroac/src/cylinder_flow.rs"]
mod cylinder_flow;
#[path = "../crates/fs-tribo/src/flexural_detent.rs"]
mod flexural_detent;
mod vented_sheet;
use flexural_detent::Leaf;
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_modal::pinned_span::PinnedSpan;
use fs_modal::shared_pad::PadPoint;
use fs_modal::time::{ModalAcousticMode, ModalAcousticTimeBudget, ModalAcousticTimeModel};
use std::{
    env,
    f64::consts::{PI, TAU},
    fs,
    io::{BufWriter, Write},
};

const RATE: usize = 48000;
const DT: f64 = 1. / RATE as f64;

// A gravity follower between a prescribed cam and a padded stop. Both
// contacts are unilateral. A falling follower can lose its lower support.
#[derive(Clone, Copy, Default)]
struct Follower {
    height: f64,
    speed: f64,
}
impl Follower {
    fn advance(
        &mut self,
        cam: f64,
        rate: f64,
        top: f64,
        top_rate: f64,
        reaction: f64,
        mass: f64,
    ) -> f64 {
        assert!(mass > 0.);
        const K: f64 = 6000.;
        const DRAG: f64 = 6.;
        let pad = |d: f64, v: f64| {
            if d > 0. {
                (d * K + v * DRAG).max(0.)
            } else {
                0.
            }
        };
        let push = pad(cam + mass * 9.80665 / K - self.height, rate - self.speed);
        let stop = pad(self.height - top, self.speed - top_rate);
        self.speed += DT * ((push - stop - reaction) / mass - 9.80665);
        self.height += DT * self.speed;
        stop
    }

    // The recording window can end during a rebound. With no commanded
    // stroke the cam stays at zero, but gravity and both stops still act.
    fn follow(
        &mut self,
        drive: Option<[f64; 2]>,
        top: f64,
        rail: Option<&mut Rail>,
        index: usize,
        reaction: f64,
        mass: f64,
    ) {
        let [cam, next] = drive.unwrap_or([0.; 2]);
        let (cap, speed) = rail
            .as_ref()
            .map_or((0., 0.), |s| (s.height(index), s.speed(index)));
        let pressure = self.advance(cam, (next - cam) / DT, top + cap, speed, reaction, mass);
        if pressure > 0.
            && let Some(s) = rail
        {
            s.apply(index, pressure);
        }
    }
}

// Bilinear translation and the derivative of that same interpolant.
// The transpose spreads a load plus a couple to the four plate nodes.
#[derive(Clone, Copy)]
struct Foot([(usize, [f64; 2]); 4]);
impl Foot {
    fn new(g: &Grid, x: f64, y: f64, arm: f64) -> Self {
        let (u, v) = (x / g.h, y / g.h);
        let base = (v as usize + 2) * g.nx + u as usize + 2;
        let (a, b) = (u.fract(), v.fract());
        let r = arm / g.h;
        let s = Self([
            (base, [(1. - a) * (1. - b), -r * (1. - b)]),
            (base + 1, [a * (1. - b), r * (1. - b)]),
            (base + g.nx, [(1. - a) * b, -r * b]),
            (base + g.nx + 1, [a * b, r * b]),
        ]);
        assert!(s.0.iter().all(|&(i, _)| g.mass[i] > 0.));
        s
    }
    fn sample(self, x: &[f64]) -> [f64; 2] {
        let mut out = [0.; 2];
        for (i, [u, v]) in self.0 {
            out[0] += u * x[i];
            out[1] += v * x[i];
        }
        out
    }
    fn load(self, f: &mut [f64], [a, b]: [f64; 2]) {
        for (i, [u, v]) in self.0 {
            f[i] += u * a + v * b;
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Stroke {
    index: usize,
    wire: usize,
    on: usize,
    off: usize,
    rise: usize,
}
impl Stroke {
    fn motion(self, t: usize) -> f64 {
        let u = if t < self.off {
            ((t - self.on) as f64 / self.rise as f64).min(1.)
        } else {
            (1. - (t - self.off) as f64 / 1440.).max(0.)
        };
        u * u * (3. - 2. * u)
    }
}

struct Map {
    qq: f64,
    qv: f64,
    vq: f64,
    vv: f64,
    bq: f64,
    bv: f64,
    w2: f64,
    beta: f64,
    shape: f64,
    k2_mu: f64,
}

struct Span {
    compliance_inv: f64,
    inv_length: f64,
    extra: f64,
    maps: Vec<Map>,
    q: [Vec<f64>; 2],
    v: [Vec<f64>; 2],
    pad: PadPoint,
    pad_fraction: f64,
    k_static: f64,
    foot: usize,
    stroke: Option<Stroke>,
    passed: bool,
    lift: f64,
    near_lift: f64,
    near: f64,
    near_force: f64,
    work: f64,
    clearance: f64,
}
impl Span {
    fn new([x, l, d, mu, ei, t, pluck, clearance]: [f64; 8], p: &[f64; 25], grid: &Grid) -> Self {
        let at = pluck / l;
        assert!(at > 0. && at < 1. && t > 0. && mu > 0. && ei > 0.);
        let mut modes = Vec::new();
        let mut shapes = Vec::new();
        let mut lift = at;
        let mut beta = Vec::new();
        let span = PinnedSpan {
            length_m: l,
            line_mass_kg_m: mu,
            preload_n: t,
            rigidity_n_m2: ei,
        };
        for i in 1..=512 {
            let mode = span.mode(i).expect("stable pinned span");
            let (w, k) = (mode.omega, mode.k);
            if w > TAU * p[1] {
                break;
            }
            // Oscillating cylinder boundary layer (high Stokes number),
            // plus loss acting on the bending fraction of stored energy.
            let drag = cylinder_flow::thin_layer(d, w, p[22], p[24]).unwrap() / mu;
            let zeta = 0.5 * (drag / w + p[21] * ei * k * k / mode.restoring_n);
            modes.push(ModalAcousticMode {
                angular_frequency_rad_s: w,
                damping_ratio: zeta,
                pressure_per_modal_velocity: Default::default(),
            });
            let s = mode.shape(pluck);
            // Project the affine moving end x/L on the pinned basis.
            let b = mode.support_lifts()[1];
            lift -= b * s;
            shapes.push(s);
            beta.push(b);
        }
        let n = modes.len();
        let model = ModalAcousticTimeModel::try_new(
            RATE as u32,
            modes,
            ModalAcousticTimeBudget::audible_reference(),
        )
        .unwrap();
        let maps = (0..n)
            .map(|i| {
                let (qq, qv, vq, vv, bq, bv) = model.probe_linear_map(i);
                Map {
                    qq,
                    qv,
                    vq,
                    vv,
                    bq,
                    bv,
                    w2: model.modes()[i].angular_frequency_rad_s.powi(2),
                    beta: beta[i],
                    shape: shapes[i],
                    k2_mu: (PI * (i + 1) as f64 / l).powi(2) / mu,
                }
            })
            .collect();
        let mut pad = PadPoint {
            norm_string: shapes.iter().map(|s| s * s).sum(),
            shape: shapes,
            lift: 0.,
            norm: 0.,
            coef: 0.,
        };
        pad.prepare(p[20], 0., DT);
        let foot = grid.node(x, l);
        assert!(grid.mass[foot] > 0. && grid.mass[foot - 1] > 0.);
        Self {
            maps,
            compliance_inv: 16. * ei / (d * d * l),
            inv_length: 1. / l,
            extra: 0.,
            q: [vec![0.; n], vec![0.; n]],
            v: [vec![0.; n], vec![0.; n]],
            near_lift: 1. - at - shapes_at_nut(&pad, &beta),
            pad,
            pad_fraction: 1.,
            k_static: t / l,
            foot,
            stroke: None,
            passed: true,
            lift,
            near: 0.,
            near_force: 0.,
            work: 0.,
            clearance,
        }
    }

    fn engage_pad(&mut self, height: f64, gap: f64, drag: f64, soft: bool) -> bool {
        // Reuse the map at full contact and while the pad is clear.
        if soft {
            let fraction = (1. - height / gap).clamp(0., 1.);
            if fraction != self.pad_fraction {
                self.pad.prepare(drag * fraction.powf(1.5), 0., DT);
                self.pad_fraction = fraction;
            }
        }
        height < gap
    }

    fn position(&self, axis: usize, b: f64) -> f64 {
        self.maps
            .iter()
            .zip(&self.q[axis])
            .map(|(m, q)| m.shape * q)
            .sum::<f64>()
            + self.lift * b
            + if axis == 0 {
                self.near_lift * self.near
            } else {
                0.
            }
    }

    // Leading arc length excess, 1/2 integral of both squared slopes.
    // In the mass-normalised sine basis the affine part is orthogonal.
    // Quasistatic axial compliance EA/L, with A/I = 16/d².
    fn extension(&self, ends: [f64; 2]) -> f64 {
        let mut s = self.inv_length * ((ends[0] - self.near).powi(2) + ends[1] * ends[1]);
        for ((m, &a), &b) in self.maps.iter().zip(&self.q[0]).zip(&self.q[1]) {
            let x = a - m.beta * ends[0] - m.beta.abs() * self.near;
            let y = b - m.beta * ends[1];
            s += m.k2_mu * (x * x + y * y);
        }
        s / 2.
    }
    // U = T (b-a)²/(2L) + sum w²(q - beta b - |beta| a)²/2
    //   + EA extension²/(2L). Split off the nonlinear potential as a
    // kick to both ports before the damped linear step. Holding this
    // restoring force for the entire step pumps energy into high modes.
    // The derivative wrt b is applied back at the very same support.
    fn step(&mut self, axis: usize, b: f64, force: f64, damped: bool) -> f64 {
        let q = &mut self.q[axis];
        let v = &mut self.v[axis];
        if damped {
            self.pad.apply::<f64>(v, &mut [], 0.);
        }
        let a = if axis == 0 { self.near } else { 0. };
        let line = self.k_static + self.extra * self.inv_length;
        let mut reaction = self.lift * force - line * (b - a);
        let mut near = self.near_lift * force + line * (b - a);
        for ((m, q), v) in self.maps.iter().zip(q).zip(v) {
            let offset = m.beta * b + m.beta.abs() * a;
            let stretch = self.extra * m.k2_mu * (*q - offset);
            *v -= DT * stretch;
            let f = m.w2 * offset + m.shape * force;
            let next = m.qq * *q + m.qv * *v + m.bq * f;
            *v = m.vq * *q + m.vv * *v + m.bv * f;
            let pull = m.w2 * m.beta * (0.5 * (*q + next) - offset) + stretch * m.beta;
            reaction += pull;
            if axis == 0 {
                near += if m.beta > 0. { pull } else { -pull };
            }
            *q = next;
        }
        if axis == 0 {
            self.near_force = near;
        }
        reaction
    }

    fn energy(&self, ends: [f64; 2]) -> f64 {
        let mut e = if self.extra == 0. {
            0.
        } else {
            self.extension(ends).powi(2) * self.compliance_inv
        };
        for (axis, b) in ends.into_iter().enumerate() {
            let a = if axis == 0 { self.near } else { 0. };
            e += self.k_static * (b - a).powi(2);
            for ((m, &q), &v) in self.maps.iter().zip(&self.q[axis]).zip(&self.v[axis]) {
                e += m.w2 * (q - m.beta * b - m.beta.abs() * a).powi(2) + v * v;
            }
        }
        0.5 * e
    }
}

fn shapes_at_nut(pad: &PadPoint, beta: &[f64]) -> f64 {
    pad.shape.iter().zip(beta).map(|(s, b)| s * b.abs()).sum()
}

// Simply supported rectangular beam, used here for the transverse tuning
// plank. The same mass-normalized rows interpolate and transpose the ports.
struct Rail {
    shape: Vec<Vec<f64>>,
    force: Vec<f64>,
    q: Vec<f64>,
    v: Vec<f64>,
    response: Vec<(f64, f64, f64, f64, f64, f64)>,
    start: usize,
}
impl Rail {
    const WIDTH: f64 = 0.094;
    fn new(
        g: &mut Grid,
        wires: &[[f64; 8]],
        p: &[f64; 25],
        rail: [f64; 3],
        width: f64,
        h: f64,
    ) -> Self {
        let len = wires.last().unwrap()[0] + 3. * p[2];
        let [rho, e, loss] = rail;
        let mass = rho * h * width;
        let stiffness = e * width * h.powi(3) / 12.;
        let mut modes = Vec::new();
        for id in 1..128 {
            let k = PI * id as f64 / len;
            let w = k * k * (stiffness / mass).sqrt();
            if w > TAU * p[1] {
                break;
            }
            let efficiency = (w / (p[23] * k)).powi(2).min(1.);
            modes.push(ModalAcousticMode {
                angular_frequency_rad_s: w,
                damping_ratio: 0.5 * (loss + efficiency * p[22] * p[23] / (rho * h * w)),
                pressure_per_modal_velocity: Default::default(),
            });
        }
        let n = modes.len();
        let model = ModalAcousticTimeModel::try_new(
            RATE as u32,
            modes,
            ModalAcousticTimeBudget::audible_reference(),
        )
        .unwrap();
        let response = (0..n).map(|i| model.probe_linear_map(i)).collect();
        let shape = wires
            .iter()
            .map(|w| {
                (1..=n)
                    .map(|i| (2. / (mass * len)).sqrt() * (PI * i as f64 * w[0] / len).sin())
                    .collect()
            })
            .collect();
        let start = g.f.len();
        g.f.resize(start + wires.len(), 0.);
        Self {
            shape,
            force: vec![0.; n],
            q: vec![0.; n],
            v: vec![0.; n],
            response,
            start,
        }
    }
    fn height(&self, i: usize) -> f64 {
        self.shape[i].iter().zip(&self.q).map(|(s, q)| s * q).sum()
    }
    fn speed(&self, i: usize) -> f64 {
        self.shape[i].iter().zip(&self.v).map(|(s, v)| s * v).sum()
    }
    fn apply(&mut self, i: usize, force: f64) {
        for (f, s) in self.force.iter_mut().zip(&self.shape[i]) {
            *f += s * force;
        }
    }
    fn advance(&mut self, g: &mut Grid) {
        for (k, &(a, b, c, d, f, h)) in self.response.iter().enumerate() {
            let (q, v) = (self.q[k], self.v[k]);
            self.q[k] = a * q + b * v + f * self.force[k];
            self.v[k] = c * q + d * v + h * self.force[k];
            self.force[k] = (self.v[k] - v) / DT;
        }
        for (i, s) in self.shape.iter().enumerate() {
            g.f[self.start + i] = s.iter().zip(&self.force).map(|(a, b)| a * b).sum();
        }
        self.force.fill(0.);
    }
}

// A clamped orthotropic Kirchhoff sheet. Two zero ghost layers support
// the symmetric fourth differences even along the curved edge.
struct Grid {
    nx: usize,
    h: f64,
    cells: Vec<usize>,
    mass: Vec<f64>,
    q: Vec<f64>,
    v: Vec<f64>,
    f: Vec<f64>,
    integrated: Vec<f64>,
    loss: Vec<f64>,
    k: [f64; 3],
    visc: [f64; 2],
    impedance: f64,
    relax: f64,
    curvatures: Vec<[(usize, f64); 12]>,
    beam_k: f64,
    ribs: Vec<([usize; 3], f64)>,
}
impl Grid {
    fn node(&self, x: f64, y: f64) -> usize {
        ((y / self.h).round() as usize + 2) * self.nx + (x / self.h).round() as usize + 2
    }
    fn new(wires: &[[f64; 8]], p: &[f64; 25], ei: f64) -> Self {
        let h = p[0];
        let nx = ((wires.last().unwrap()[0] + 3. * p[2]) / h).ceil() as usize + 5;
        let ny = ((wires[0][1] + p[4]) / h).ceil() as usize + 5;
        let n = nx * ny;
        let mass = p[5] * p[7] * h * h;
        let dl = p[8] * p[5].powi(3) / (12. * (1. - p[11] * p[11] * p[9]));
        let dr = dl * p[9];
        let dlr = dr * p[11] + 2. * p[10] * p[8] * p[5].powi(3) / 12.;
        let k = [dr / (h * h), dl / (h * h), 2. * dlr / (h * h)];
        assert!(
            DT * DT * 16. * k.iter().sum::<f64>() / mass < 3.5,
            "refine time step"
        );
        // eta * sqrt(D * areal mass) times negative velocity Laplacian:
        // correct loss angle on either principal axis in the continuum.
        let visc = [dr, dl].map(|d| p[12] * (d * mass).sqrt() / h);
        // Local outgoing-air impedance, one relaxation matching a baffled
        // equal-area piston at low ka (R/rho c ~ (ka)^2/2).
        let mut g = Self {
            nx,
            h,
            cells: vec![],
            mass: vec![0.; n],
            q: vec![0.; n],
            v: vec![0.; n],
            f: vec![0.; n],
            integrated: vec![0.; n],
            loss: vec![0.; n],
            k,
            visc,
            impedance: p[22] * p[23] * h * h,
            relax: (-(2. * PI).sqrt() * p[23] * DT / h).exp(),
            beam_k: 0.,
            curvatures: vec![],
            ribs: vec![],
        };
        for ix in 1..nx - 5 {
            let x = ix as f64 * h;
            let j = wires.partition_point(|w| w[0] < x).saturating_sub(1);
            let tail = wires[j][1] + p[4];
            for iy in 1..ny - 4 {
                if iy as f64 * h > tail {
                    break;
                }
                let i = nx * (iy + 2) + ix + 2;
                g.mass[i] = mass;
                g.cells.push(i);
            }
        }
        for (j, w) in wires.iter().enumerate() {
            let i = g.node(w[0], w[1]);
            if j > 0 {
                let last = wires[j - 1];
                let m = 0.5 * p[6] * (w[1] - last[1]).hypot(w[0] - last[0]);
                let a = g.node(last[0], last[1]);
                g.mass[i] += m;
                g.mass[a] += m;
            }
        }
        // Bending energy of a bonded strip. Sample its centreline on
        // equally spaced arc stations. Apply the transpose interpolation
        // to spread the reactions. Linear displacement in arc length
        // costs no energy. Curved beams neglect twist and axial strain.
        let step: f64 = 0.044;
        g.beam_k = ei / step.powi(3);
        let mut samples = Vec::new();
        let mut next = 0.;
        for pair in wires.windows(2) {
            let a = pair[0];
            let dx = pair[1][0] - a[0];
            let dy = pair[1][1] - a[1];
            let len = dx.hypot(dy);
            assert!(dx > 0.);
            while next < len {
                let x = (a[0] + dx * next / len) / h;
                let y = (a[1] + dy * next / len) / h;
                let i = (y as usize + 2) * nx + x as usize + 2;
                let u = x.fract();
                let v = y.fract();
                samples.push([
                    (i, (1. - u) * (1. - v)),
                    (i + 1, u * (1. - v)),
                    (i + nx, (1. - u) * v),
                    (i + nx + 1, u * v),
                ]);
                next += step;
            }
            next -= len;
        }
        for triple in samples.windows(3) {
            g.curvatures.push(std::array::from_fn(|j| {
                let (i, w) = triple[j / 4][j % 4];
                assert!(g.mass[i] > 0.);
                (i, w * [1., -2., 1.][j / 4])
            }));
        }
        g
    }
    // Transverse bonded strips, one mass per station. Use wide second
    // differences for the beam, sampling every station with its tributary
    // length. Taper the section toward both ends.
    fn reinforce(&mut self, ribs: &[[f64; 5]], rho: f64, e: f64) {
        for &[y, x0, x1, w, d] in ribs {
            let left = self.node(x0, y);
            let right = self.node(x1, y);
            assert!(right > left + 6 && left / self.nx == right / self.nx);
            for i in left..=right {
                assert!(self.mass[i] > 0.);
                let t = d * ((i - left).min(right - i) as f64 * self.h / 0.065).min(1.);
                self.mass[i] += rho * w * t * self.h;
                if i >= left + 3 && i + 3 <= right {
                    let k = e * w * t.powi(3) * self.h / (12. * (3. * self.h).powi(4));
                    self.ribs.push(([i - 3, i, i + 3], k));
                }
            }
        }
    }
    // Probe the same dry elastic operator for the visualisation. Each
    // column starts at rest, before air or string loads are attached.
    // By construction neither viscosity nor radiation contributes at v=0.
    fn dry_columns(&mut self, cx: &Cx<'_>, dir: &str) {
        let mut out = BufWriter::new(fs::File::create_new(format!("{dir}/dry.f64")).unwrap());
        for &i in &self.cells {
            out.write_all(&self.mass[i].to_le_bytes()).unwrap();
        }
        for col in 0..self.cells.len() {
            if col % 16 == 0 {
                cx.checkpoint().expect("interrupted dry analysis");
            }
            self.q.fill(0.);
            self.v.fill(0.);
            self.f.fill(0.);
            self.q[self.cells[col]] = 1.;
            self.step();
            for &i in &self.cells {
                let k = -self.mass[i] * self.f[i];
                out.write_all(&k.to_le_bytes()).unwrap();
            }
        }
        out.flush().unwrap();
    }
    fn step(&mut self) {
        let [kx, ky, kxy] = self.k;
        let [cx, cy] = self.visc;
        let n = self.nx;
        let q = &self.q;
        let v = &self.v;
        for &([a, b, c], k) in &self.ribs {
            let force = k * (q[a] - 2. * q[b] + q[c]);
            self.f[a] -= force;
            self.f[b] += 2. * force;
            self.f[c] -= force;
        }
        for stencil in &self.curvatures {
            let force = self.beam_k * stencil.iter().map(|&(i, w)| q[i] * w).sum::<f64>();
            for &(i, w) in stencil {
                self.f[i] -= w * force;
            }
        }
        for &i in &self.cells {
            let xx = q[i + 1] + q[i - 1];
            let yy = q[i + n] + q[i - n];
            let xy = q[i + n + 1] + q[i + n - 1] + q[i - n + 1] + q[i - n - 1];
            let elastic = kx * (q[i + 2] + q[i - 2] - 4. * xx + 6. * q[i])
                + ky * (q[i + 2 * n] + q[i - 2 * n] - 4. * yy + 6. * q[i])
                + kxy * (xy - 2. * (xx + yy) + 4. * q[i]);
            let drag =
                cx * (2. * v[i] - v[i + 1] - v[i - 1]) + cy * (2. * v[i] - v[i + n] - v[i - n]);
            let rel = v[i] - self.loss[i];
            self.loss[i] += (1. - self.relax) * rel;
            self.f[i] = (self.f[i] - elastic - drag - self.impedance * rel) / self.mass[i];
        }
        for &i in &self.cells {
            self.v[i] += DT * self.f[i];
            self.q[i] += DT * self.v[i];
            self.integrated[i] += self.v[i] * self.v[i];
        }
    }
}

// Retarded Rayleigh surface integral. The direct capsule and each of
// the five outgoing sectors have separate cell-to-receiver distances.
struct Path {
    tap: usize,
    early: f64,
    late: f64,
}
struct Observer {
    rays: Vec<[Path; 6]>,
    ring: Vec<[f64; 2048]>,
    images: [Vec<Path>; 5],
    scatter: Vec<f64>,
}

// Image of a point in a length-l interval, measured from the left edge.
fn mirror(index: i32, x: f64, l: f64) -> f64 {
    l * index as f64 + if index % 2 == 0 { x } else { l - x }
}

const WALL: f64 = 0.86; // assumed pressure reflection of partly furnished walls
const ORDER: i32 = 16;

impl Observer {
    fn new(g: &Grid, p: &[f64; 25]) -> Self {
        // 6 x 8 m room, ceiling 2.4 m over the radiator, point
        // (0.29,0.38,1.05) relative to the nut corner. Rigid baffle below.
        let probes = [
            [0.29, 0.38, 1.05],
            [-4.29, 0.38, 1.05],
            [7.71, 0.38, 1.05],
            [0.29, -5.38, 1.05],
            [0.29, 10.62, 1.05],
            [0.29, 0.38, 3.75],
        ];
        let rays = g
            .cells
            .iter()
            .map(|i| {
                let x = (i % g.nx - 2) as f64 * g.h;
                let y = (i / g.nx - 2) as f64 * g.h;
                probes.map(|[a, b, c]| {
                    let r = ((x - a).powi(2) + (y - b).powi(2) + c * c).sqrt();
                    let delay = r / (p[23] * DT);
                    let scale = g.h * g.h * p[22] / (TAU * r);
                    assert!(delay < 2047.);
                    Path {
                        tap: delay as usize,
                        early: scale * (1. - delay.fract()),
                        late: scale * delay.fract(),
                    }
                })
            })
            .collect();
        // Higher orders use a far-field approximation. Transport the
        // nearest outgoing angular sample with 1/r spreading. No path
        // reads the direct capsule. The floor is the radiating baffle.
        let mut images: [Vec<Path>; 5] = std::array::from_fn(|_| Vec::new());
        for i in -ORDER..=ORDER {
            for j in -ORDER..=ORDER {
                for k in 0..=ORDER {
                    let order = i.abs() + j.abs() + k;
                    if !(2..=ORDER).contains(&order) {
                        continue;
                    }
                    let x = mirror(i, 2.29, 6.) - 2.29;
                    let y = mirror(j, 2.88, 8.) - 2.88;
                    let z = mirror(k, 1.05, 2.4);
                    let r = x.hypot(y).hypot(z);
                    let distances = [-x, x, -y, y, z];
                    let mut dir = 0;
                    for d in 1..5 {
                        if distances[d] > distances[dir] {
                            dir = d;
                        }
                    }
                    let [a, b, c] = probes[dir + 1];
                    let r0 = (a - 0.29).hypot(b - 0.38).hypot(c);
                    let delay = (r - r0) / (p[23] * DT);
                    assert!((0.0..32766.).contains(&delay));
                    let gain = WALL.powi(order) * r0 / r;
                    images[dir].push(Path {
                        tap: delay as usize,
                        early: gain * (1. - delay.fract()),
                        late: gain * delay.fract(),
                    });
                }
            }
        }
        Self {
            rays,
            ring: vec![[0.; 2048]; 6],
            images,
            scatter: vec![0.; 32768],
        }
    }

    fn hear(&mut self, g: &Grid, t: usize) -> [f64; 2] {
        for (ray, &i) in self.rays.iter().zip(&g.cells) {
            let a = g.f[i];
            for (j, r) in ray.iter().enumerate() {
                let ring = &mut self.ring[j];
                ring[(t + r.tap) & 2047] += a * r.early;
                ring[(t + r.tap + 1) & 2047] += a * r.late;
            }
        }
        let now = t & 2047;
        for (paths, sector) in self.images.iter().zip(&self.ring[1..]) {
            let a = sector[now];
            self.scatter[t & 32767] += WALL * a;
            for path in paths {
                self.scatter[(t + path.tap) & 32767] += a * path.early;
                self.scatter[(t + path.tap + 1) & 32767] += a * path.late;
            }
        }
        let v = [self.ring[0][now], self.scatter[t & 32767]];
        self.scatter[t & 32767] = 0.;
        for r in &mut self.ring {
            r[now] = 0.;
        }
        v
    }
}

fn file(dir: &str, name: &str) -> BufWriter<fs::File> {
    BufWriter::new(fs::File::create_new(format!("{dir}/{name}")).unwrap())
}
fn floats(f: &mut impl Write, vals: &[f64]) {
    for &v in vals {
        assert!((v as f32).is_finite(), "nonfinite probe");
        f.write_all(&(v as f32).to_le_bytes()).unwrap();
    }
}

// A finite plane, hinged parallel to y. Coordinates along its surface
// are u (away from the hinge) and y. Knots describe the curved end.
struct Panel {
    hinge: f64,
    front: f64,
    end: Vec<(f64, f64)>,
    sin: f64,
    cos: f64,
}
impl Panel {
    fn covers(&self, x: f64, y: f64) -> bool {
        let u = x / self.cos;
        y >= self.front
            && self.end.windows(2).any(|ab| {
                let [(a, h), (b, k)] = [ab[0], ab[1]];
                a <= u && u <= b && y <= h + (k - h) * (u - a) / (b - a)
            })
    }

    // The projected incident segment either hits a rigid patch, misses
    // the edge, or lies in its shadow. A far direction uses parallel rays
    // to a reference wavefront. No diffraction or elastic lid response.
    fn paths(
        &self,
        x: f64,
        y: f64,
        [a, b, z]: [f64; 3],
        far: bool,
        direct: f64,
    ) -> (bool, Option<f64>) {
        let f = x * self.sin + self.hinge * self.cos;
        let g = a * self.sin - z * self.cos + if far { 0. } else { self.hinge * self.cos };
        if g <= 0. {
            if far && g == 0. {
                return (true, None);
            }
            let (dx, dy, t) = if far {
                (a, b, -f / g)
            } else {
                (a - x, b - y, f / (f - g))
            };
            return (!self.covers(x + dx * t, y + dy * t), None);
        }
        let ix = x - 2. * f * self.sin;
        let iz = 2. * f * self.cos;
        let (dx, dy, t, r) = if far {
            (a, b, f / g, direct + 2. * f * g)
        } else {
            (
                a - ix,
                b - y,
                f / (f + g),
                (a - ix).hypot(b - y).hypot(z - iz),
            )
        };
        (true, self.covers(ix + dx * t, y + dy * t).then_some(r))
    }
}

#[test]
fn g1_finite_panel_image_time_and_shadow() {
    let (sin, cos) = (PI / 4.).sin_cos();
    let panel = Panel {
        hinge: 0.,
        front: 0.,
        end: vec![(0., 2.), (2., 1.)],
        sin,
        cos,
    };
    // Mirror of (1,0.5,0) in z=x is (0,0.5,1).
    let (open, image) = panel.paths(1., 0.5, [2., 0.5, 1.], false, 2_f64.sqrt());
    assert!(open && (image.unwrap() - 2.).abs() < 1e-12);
    assert_eq!(panel.paths(1., 0.5, [0., 0., 1.], true, 1.), (false, None));
    assert_eq!(panel.paths(1., 1.9, [0., 0., 1.], true, 1.), (true, None));
    assert_eq!(panel.paths(1., -0.5, [1., 0., 0.], true, 1.), (true, None));
    assert!((panel.paths(1., 0.5, [1., 0., 0.], true, 1.).1.unwrap() - 2.).abs() < 1e-12);
}

// The room consumes outgoing angular samples of normal acceleration,
// never one of the three listener tracks. Cells radiate into a baffled
// half-space. Far channels are referenced to the wavefront at 1 m.
struct Aperture {
    paths: Vec<(usize, [(usize, f64, f64); 13])>,
    delay: Box<[[f64; 512]; 13]>,
    images: [Vec<(usize, usize, f64, f64)>; 13],
    echo: Box<[[f64; 512]; 13]>,
}
impl Aperture {
    fn new(
        g: &Grid,
        p: &[f64; 25],
        wires: &[[f64; 8]],
        beams: [Option<&Rail>; 2],
        side: bool,
        panel: Option<Panel>,
    ) -> Self {
        let mut sources: Vec<_> = g
            .cells
            .iter()
            .map(|&i| {
                let x = (i % g.nx - 2) as f64 * g.h;
                let y = (i / g.nx - 2) as f64 * g.h;
                (i, x, y, g.h * g.h)
            })
            .collect();
        for (row, beam) in beams.into_iter().enumerate() {
            let Some(beam) = beam else { continue };
            for (j, w) in wires.iter().enumerate() {
                let left = if j == 0 {
                    0.
                } else {
                    (w[0] + wires[j - 1][0]) / 2.
                };
                let right = if j + 1 == wires.len() {
                    w[0] + 3. * p[2]
                } else {
                    (w[0] + wires[j + 1][0]) / 2.
                };
                sources.push((
                    beam.start + j,
                    w[0],
                    if row == 0 { -0.5 * Rail::WIDTH } else { w[6] },
                    (right - left) * if row == 0 { Rail::WIDTH } else { STOP_WIDTH },
                ));
            }
        }
        let mut images: [Vec<_>; 13] = std::array::from_fn(|_| Vec::new());
        let paths = sources
            .into_iter()
            .map(|(i, x, y, area)| {
                let rays = std::array::from_fn(|k| {
                    let far = (3..12).contains(&k);
                    let receiver = if k == 12 {
                        [0.41, -0.67, 0.53]
                    } else if k < 3 {
                        if side {
                            [[0.51, 0.32, 0.46], [1.40, 0.255, 0.72], [1.40, 0.465, 0.72]][k]
                        } else {
                            [[0.29, 0.38, 1.05], [0.185, 0.28, 1.58], [0.395, 0.28, 1.58]][k]
                        }
                    } else {
                        let phi = TAU * (k - 3) as f64 / 8.;
                        let horiz = if k == 11 {
                            0.
                        } else {
                            (1. - 0.35_f64.powi(2)).sqrt()
                        };
                        [
                            horiz * phi.cos(),
                            horiz * phi.sin(),
                            if k == 11 { 1. } else { 0.35 },
                        ]
                    };
                    let [a, b, z] = receiver;
                    let travel = if far {
                        1. - (a * (x - 0.29) + b * (y - 0.55))
                    } else {
                        (a - x).hypot(b - y).hypot(z)
                    };
                    let kernel = |distance: f64| {
                        let t = distance / (p[23] * DT);
                        assert!((0.0..511.).contains(&t));
                        let scale = area * p[22] / (TAU * if far { 1. } else { distance });
                        (t as usize, scale * (1. - t.fract()), scale * t.fract())
                    };
                    if let Some(lid) = &panel {
                        let (open, image) = lid.paths(x, y, receiver, far, travel);
                        if !open {
                            return (0, 0., 0.);
                        }
                        if let Some(distance) = image {
                            let (dt, l, r) = kernel(distance);
                            images[k].push((i, dt, l, r));
                        }
                    }
                    kernel(travel)
                });
                (i, rays)
            })
            .collect();
        Self {
            paths,
            delay: Box::new([[0.; 512]; 13]),
            images,
            echo: Box::new([[0.; 512]; 13]),
        }
    }
    fn push(&mut self, g: &Grid, t: usize) -> ([f64; 13], [f64; 13]) {
        for (i, rays) in &self.paths {
            let a = g.f[*i];
            for (buf, &(k, b, c)) in self.delay.iter_mut().zip(rays) {
                buf[(t + k) & 511] += a * b;
                buf[(t + k + 1) & 511] += a * c;
            }
        }
        for (buf, paths) in self.echo.iter_mut().zip(&self.images) {
            for &(i, k, b, c) in paths {
                let a = g.f[i];
                buf[(t + k) & 511] += a * b;
                buf[(t + k + 1) & 511] += a * c;
            }
        }
        let echo = std::array::from_fn(|i| std::mem::take(&mut self.echo[i][t & 511]));
        (
            std::array::from_fn(|i| std::mem::take(&mut self.delay[i][t & 511]) + echo[i]),
            echo,
        )
    }
}

// Back jacks lie on the key pitch, front jacks between them. In a
// single-register trial every jack is a back jack, including odd indices.
fn front_register(x: f64, first: f64, pitch: f64) -> bool {
    let key = (x - first) / pitch;
    (key - key.round()).abs() > 1e-10
}

const STOP_WIDTH: f64 = 0.028;
fn solve(cx: &Cx<'_>, dir: &str, limit: usize) {
    let input = fs::read_to_string(format!("{dir}/assembly.txt")).unwrap();
    let (text, geometry) =
        input
            .split_once("\ngeometry ")
            .map_or((input.as_str(), None), |(body, line)| {
                let spec: [f64; 4] = line
                    .split_whitespace()
                    .map(|s| s.parse().unwrap())
                    .collect::<Vec<_>>()
                    .try_into()
                    .expect("pivot, hinge, overhang, angle");
                assert!(spec.iter().all(|&a| a.is_finite() && a > 0.) && spec[3] < PI / 2.);
                (body, Some(spec))
            });
    // Optional builder's row keeps older bench assemblies byte-compatible.
    // Plank rho, E and loss, follower mass, vent ordinate, leaf gauges at
    // the extremes, thickness ratio on the second register and proof stress.
    // Default plank is sugar maple (FPL GTR-282 and Ono 1996).
    let (assembly, mechanism) = text.split_once("\nmechanism ").map_or(
        (
            text,
            [
                705.6,
                13.86e9,
                0.0109,
                0.004,
                0.553,
                0.00047,
                0.00034,
                0.92,
                f64::MAX,
            ],
        ),
        |(body, line)| {
            let spec: [f64; 9] = line
                .split_whitespace()
                .map(|s| s.parse::<f64>().unwrap())
                .collect::<Vec<_>>()
                .try_into()
                .expect("mechanism values");
            assert!(spec.iter().all(|&a| a.is_finite() && a > 0.));
            (body, spec)
        },
    );
    let [
        rho,
        young,
        loss,
        follower_mass,
        vent_y,
        thick,
        thin,
        second,
        proof,
    ] = mechanism;
    let mut numbers = assembly
        .split_whitespace()
        .map(|s| s.parse::<f64>().unwrap());
    let mut take = || numbers.next().unwrap();
    let n = take() as usize;
    let count = take() as usize;
    let duration = take() as usize;
    assert!((1..=128).contains(&n) && count <= 20000 && duration <= RATE * 600);
    let p: [f64; 25] = std::array::from_fn(|_| take());
    let ei = take();
    assert!(ei.is_finite() && ei >= 0.);
    assert!(p.iter().all(|x| x.is_finite() && *x > 0.) && (0.01..=0.05).contains(&p[0]));
    let wires: Vec<[f64; 8]> = (0..n).map(|_| std::array::from_fn(|_| take())).collect();
    let front = |w: &[f64; 8]| front_register(w[0], wires[0][0], p[2]);
    let strokes: Vec<_> = (0..count)
        .map(|index| Stroke {
            index,
            wire: take() as usize,
            on: take() as usize,
            off: take() as usize,
            rise: take() as usize,
        })
        .collect();
    let mut ribs = Vec::new();
    while let Some(y) = numbers.next() {
        ribs.push([
            y,
            numbers.next().unwrap(),
            numbers.next().unwrap(),
            numbers.next().unwrap(),
            numbers.next().unwrap(),
        ]);
    }
    assert!(strokes.windows(2).all(|p| p[0].on <= p[1].on));
    assert!(
        strokes
            .iter()
            .all(|e| e.wire < n && e.on + e.rise <= e.off && e.rise > 0 && e.off + 1440 < duration)
    );
    let mut grid = Grid::new(&wires, &p, ei);
    // Ribbed assemblies use the complete solve unless a specific ablation
    // is requested. Older controls had no trailing rows.
    const COMPLETE: &str =
        "air,mutual,foot,opposed,ribs,tails,voice,fall,pad,rays,probes,rail,gauge";
    let options = env::args().nth(3).unwrap_or_else(|| {
        if ribs.is_empty() {
            String::new()
        } else {
            COMPLETE.to_owned()
        }
    });
    let mut options = options;
    if geometry.is_some() && env::args().nth(3).is_none() {
        options.push_str(",pivot,side,panel,stretch,stop");
    }
    for token in options.split(',').filter(|s| !s.is_empty()) {
        assert!(
            COMPLETE.split(',').any(|k| k == token)
                || (geometry.is_some()
                    && matches!(token, "pivot" | "side" | "panel" | "stretch" | "stop")),
            "unknown trial option {token}"
        );
    }
    let run = |s: &str| options.split(',').any(|k| k == s);
    assert!(
        !run("ribs") || !ribs.is_empty(),
        "reinforcement data required"
    );
    assert!(
        !run("probes") || run("foot"),
        "power needs motion at the contact"
    );
    let foot = run("foot");
    let mut followers: Vec<_> = (0..n).map(|_| Follower::default()).collect();
    let fall = run("fall");
    let voiced = run("voice");
    let return_samples = if fall { 2304 } else { 1440 };
    assert!(strokes.iter().all(|e| e.off + return_samples < duration));
    let feet: Vec<_> = wires
        .iter()
        .map(|w| {
            Foot::new(
                &grid,
                w[0],
                w[1],
                if front(w) && run("opposed") {
                    -p[3]
                } else {
                    p[3]
                },
            )
        })
        .collect();
    if run("ribs") {
        grid.reinforce(&ribs, p[7], p[8]);
    }
    if env::args().nth(2).as_deref() == Some("--board") {
        grid.dry_columns(cx, dir);
        return;
    }
    let mut air = run("air").then(|| {
        vented_sheet::Air::new(
            &grid,
            &p,
            [0.111, 0.223, vent_y, 0.060, 0.55],
            run("mutual"),
        )
    });
    if run("mutual") {
        assert!(air.is_some());
        grid.impedance = 0.;
    }
    let mut air_frames = file(dir, "air.f32");
    let mut bank: Vec<_> = wires.iter().map(|&w| Span::new(w, &p, &grid)).collect();
    let mut tails = if run("tails") {
        wires
            .iter()
            .map(|w| {
                let mut a = *w;
                a[1] = 0.072;
                a[6] = a[1] / 2.;
                Span::new(a, &p, &grid)
            })
            .collect::<Vec<_>>()
    } else {
        Vec::new()
    };
    let mut observer = Observer::new(&grid, &p);
    let mut rail = run("rail").then(|| {
        Rail::new(
            &mut grid,
            &wires,
            &p,
            [rho, young, loss],
            Rail::WIDTH,
            0.038,
        )
    });
    let mut stop = run("stop")
        .then(|| Rail::new(&mut grid, &wires, &p, [rho, young, loss], STOP_WIDTH, 0.024));
    let stretch = run("stretch");
    let travel: Vec<_> = wires
        .iter()
        .enumerate()
        .map(|(j, w)| {
            if run("pivot") && front(w) {
                let pivot = geometry.unwrap()[0];
                assert!(j > 0 && !front(&wires[j - 1]));
                p[18] * (pivot + w[6]) / (pivot + wires[j - 1][6])
            } else {
                p[18]
            }
        })
        .collect();
    let panel = run("panel").then(|| {
        let [_, hinge, overhang, angle] = geometry.unwrap();
        let (sin, cos) = angle.sin_cos();
        let last = wires.last().unwrap();
        let mut end = vec![(0., wires[0][1] + p[4])];
        end.extend(
            wires
                .iter()
                .filter(|w| !front(w))
                .map(|w| (w[0], w[1] + p[4])),
        );
        end.push(((end.len() + 4) as f64 * p[2], last[1] + p[4]));
        Panel {
            hinge,
            front: -overhang,
            end,
            sin,
            cos,
        }
    });
    let mut aperture = run("rays").then(|| {
        Aperture::new(
            &grid,
            &p,
            &wires,
            [rail.as_ref(), stop.as_ref()],
            run("side"),
            panel,
        )
    });
    let mut incident = file(dir, "contact.f32");
    let mut echoes = file(dir, "echo.f32");
    let mut radiation = file(dir, "radiation.f32");
    let mut exchange = file(dir, "exchange.f32");
    let mut player = file(dir, "player.f32");
    let mut cycles = file(dir, "cycles.f32");
    let mut ports = vec![[0.; 2]; n];
    let mut transfer = vec![[0.; 3]; n];
    let mut shapes = file(dir, "shapes.f32");
    let mut launch = vec![None; n];
    let probes = run("probes");
    let soft = run("pad");
    let leaf = Leaf::rectangular(p[13], p[14], p[15], p[16], p[17]);
    let picks: Vec<_> = wires
        .iter()
        .map(|w| {
            if !voiced {
                return leaf;
            }
            let fraction = (w[0] - wires[0][0]) / (wires[n - 1][0] - wires[0][0]);
            let taper = if proof == f64::MAX {
                0.00013
            } else {
                thick - thin
            };
            let thickness = (thick - taper * fraction) * if front(w) { second } else { 1. };
            let overlap = if run("gauge") {
                w[2] * p[14] / 0.00029
            } else {
                p[14]
            };
            Leaf::rectangular(p[13], overlap, p[15], thickness, p[17])
        })
        .collect();
    let section: Vec<_> = picks
        .iter()
        .map(|pck| {
            let h = (12. * pck.rigidity / (p[15] * p[17])).cbrt();
            p[15] * h * h / 6.
        })
        .collect();
    let mut peak_stress = 0.0_f64;
    let mut peak_wire = 0.0_f64;
    let stress: Vec<_> = wires.iter().map(|w| 4. / (PI * w[2] * w[2])).collect();
    let arm = p[3] / grid.h;
    let mut sound = file(dir, "pressure.f32");
    let mut frames = file(dir, "frames.f32");
    let mut detail = file(dir, "action.f32");
    let mut log = file(dir, "escapes.tsv");
    let mut nodes = file(dir, "nodes.tsv");
    for &i in &grid.cells {
        writeln!(nodes, "{}\t{}", i % grid.nx - 2, i / grid.nx - 2).unwrap();
    }
    eprintln!(
        "{} cells; {} modes; {count} strokes",
        grid.cells.len(),
        bank.iter().map(|s| s.maps.len() * 2).sum::<usize>()
    );
    let mut next = 0;
    let mut releases = 0;
    let mut peak: f64 = 0.;
    let mut energy = vec![0.; bank.len()];
    for t in 0..duration.min(limit) {
        if t % 800 == 0 {
            cx.checkpoint().expect("cancelled at tile boundary");
        }
        while next < count && strokes[next].on == t {
            let stroke = strokes[next];
            let span = &mut bank[stroke.wire];
            assert!(span.stroke.is_none(), "action not returned at {next}");
            span.stroke = Some(stroke);
            span.passed = false;
            span.work = 0.;
            next += 1;
        }
        grid.f.fill(0.);
        for (idx, span) in bank.iter_mut().enumerate() {
            if let Some(r) = &rail {
                span.near = r.height(idx);
            }
            let i = span.foot;
            let ends = if foot {
                feet[idx].sample(&grid.q)
            } else {
                [grid.q[i], arm * (grid.q[i] - grid.q[i - 1])]
            };
            let mut height = 0.;
            if stretch {
                span.extra = span.extension(ends) * span.compliance_inv;
            }
            if stretch {
                peak_wire = peak_wire.max((wires[idx][5] + span.extra) * stress[idx]);
            }
            let mut load = [0.; 2];
            if let Some(e) = span.stroke {
                let leaf = picks[idx];
                let cam = e.motion(t) * travel[idx];
                let next_cam = e.motion(t + 1) * travel[idx];
                height = if fall { followers[idx].height } else { cam };
                let pos = [span.position(0, ends[0]), span.position(1, ends[1])];
                let contact = if span.passed {
                    Default::default()
                } else {
                    leaf.touch(height - span.clearance, pos)
                };
                load = contact.force;
                if load[0] > 0. {
                    // Root moment of the transverse contact on the bent leaf.
                    let arm = leaf.length - leaf.overlap + pos[1];
                    let stress = (load[0] * arm + load[1] * contact.bend) / section[idx];
                    peak_stress = peak_stress.max(stress);
                    assert!(
                        stress < proof,
                        "leaf root at stroke {}: {} Pa",
                        e.index,
                        stress
                    );
                }
                if probes && t - e.on <= 1920 {
                    floats(
                        &mut incident,
                        &[
                            e.index as f64,
                            (t - e.on) as f64,
                            height,
                            pos[0],
                            pos[1],
                            contact.bend,
                            contact.station,
                            load[0],
                            load[1],
                            span.extra,
                        ],
                    );
                }
                let end_height = if fall {
                    followers[idx].follow(
                        Some([cam, next_cam]),
                        p[18],
                        stop.as_mut(),
                        idx,
                        load[0],
                        follower_mass,
                    );
                    followers[idx].height
                } else {
                    next_cam
                };
                span.work += load[0] * (end_height - height);
                if contact.released {
                    span.passed = true;
                    launch[idx] = Some((e.index, t));
                    releases += 1;
                    writeln!(
                        log,
                        "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                        e.index,
                        t,
                        idx,
                        pos[0],
                        pos[1],
                        contact.bend,
                        span.work,
                        span.energy(ends)
                    )
                    .unwrap();
                }
                if (t - e.on) % 6 == 0
                    && (t <= e.on + 1920 || (e.off..=e.off + return_samples).contains(&t))
                {
                    floats(
                        &mut detail,
                        &[
                            e.index as f64,
                            (t - e.on) as f64,
                            height,
                            pos[0],
                            pos[1],
                            contact.bend,
                            contact.station,
                            load[0],
                            load[1],
                        ],
                    );
                }
                if t >= e.off + return_samples {
                    assert!(span.passed, "stroke {} failed to escape", e.index);
                    span.stroke = None;
                }
            } else if fall {
                height = followers[idx].height;
                followers[idx].follow(None, p[18], stop.as_mut(), idx, 0., follower_mass);
            }
            if probes && let Some((index, start)) = launch[idx] {
                let tick = t - start;
                if tick % 6 == 0 {
                    floats(
                        &mut shapes,
                        &[
                            index as f64,
                            tick as f64,
                            ends[0],
                            ends[1],
                            span.near,
                            span.maps.len() as f64,
                        ],
                    );
                    floats(&mut shapes, &span.q[0]);
                    floats(&mut shapes, &span.q[1]);
                }
                if tick > 768 {
                    launch[idx] = None;
                }
            }
            let damped = span.engage_pad(height, 0.5 * p[19], p[20], soft);
            let mut normal = span.step(0, ends[0], load[0], damped);
            if let Some(r) = &mut rail {
                r.apply(idx, span.near_force);
            }
            let mut side = span.step(1, ends[1], load[1], damped);
            if let Some(tail) = tails.get_mut(idx) {
                if stretch {
                    tail.extra = tail.extension(ends) * tail.compliance_inv;
                }
                normal += tail.step(0, ends[0], 0., false);
                side += tail.step(1, ends[1], 0., false);
            }
            if probes {
                ports[idx] = [normal, side];
            }
            if foot {
                feet[idx].load(&mut grid.f, [normal, side])
            } else {
                grid.f[i] += normal + side * arm;
                grid.f[i - 1] -= side * arm;
            }
            if t % 40 == 39 {
                energy[idx] += span.energy(ends);
            }
            if t % 800 == 799 {
                floats(&mut frames, &[height, energy[idx] / 20., normal]);
                energy[idx] = 0.;
            }
        }
        if let Some(a) = &mut air {
            a.couple(&mut grid);
        }
        grid.step();
        if let Some(r) = &mut rail {
            r.advance(&mut grid);
        }
        if let Some(s) = &mut stop {
            s.advance(&mut grid);
        }
        if probes {
            assert!(foot);
            for (j, contact) in feet.iter().enumerate() {
                let u = contact.sample(&grid.v);
                let [a, b] = ports[j];
                let row = &mut transfer[j];
                if let Some((event, start)) = launch[j] {
                    // End forces on this step, collocated with the two
                    // bridge velocities used in the slower work meter.
                    floats(
                        &mut cycles,
                        &[event as f64, (t - start) as f64, a, b, u[0], u[1]],
                    );
                }
                row[0] += a * u[0];
                row[1] += b * u[1];
                row[2] += a * a;
                if t % 800 == 799 {
                    floats(
                        &mut exchange,
                        &[row[0] / 800., row[1] / 800., (row[2] / 800.).sqrt()],
                    );
                    *row = [0.; 3];
                }
            }
            if t % 800 == 799 {
                for &i in &grid.cells {
                    floats(&mut exchange, &[grid.v[i]]);
                }
            }
        }
        if let Some(a) = &mut air {
            a.advance(&grid);
            a.radiators(&mut grid);
            if t % 800 == 799 {
                a.save(&mut air_frames);
            }
        }
        let [direct, reflected] = if let Some(capsules) = &mut aperture {
            let (field, echo) = capsules.push(&grid, t);
            if probes {
                floats(&mut echoes, &echo[..3]);
            }
            floats(&mut radiation, &field[..12]);
            floats(&mut player, &field[12..]);
            [field[1], field[2]]
        } else {
            observer.hear(&grid, t)
        };
        peak = peak.max(direct.abs()).max(if aperture.is_some() {
            reflected.abs()
        } else {
            (direct + reflected).abs()
        });
        floats(&mut sound, &[direct, reflected]);
        if t % 800 == 799 {
            for &i in &grid.cells {
                floats(&mut frames, &[(grid.integrated[i] / 800.).sqrt()]);
                grid.integrated[i] = 0.;
            }
        }
    }
    eprintln!("peak leaf root bending stress {peak_stress} Pa");
    if stretch {
        eprintln!("peak speaking wire axial stress {peak_wire} Pa");
        assert!(peak_wire < proof);
    }
    if limit >= duration {
        assert_eq!(releases, count);
    }
    for f in [
        &mut sound,
        &mut frames,
        &mut log,
        &mut detail,
        &mut nodes,
        &mut air_frames,
        &mut radiation,
        &mut exchange,
        &mut shapes,
        &mut cycles,
        &mut player,
        &mut incident,
        &mut echoes,
    ] {
        f.flush().unwrap();
    }
    eprintln!("releases={releases}/{count}, peak pair={peak:.5} Pa");
}

#[test]
fn g3_removing_front_register_preserves_back_voicing_and_orientation() {
    let pitch = 0.0135;
    for k in 0..56 {
        let back = (k + 3) as f64 * pitch;
        assert!(!front_register(back, 3. * pitch, pitch));
        assert!(front_register(back + 0.0055, 3. * pitch, pitch));
    }
}

#[test]
fn g1_image_lattice_has_correct_wall_distances() {
    for i in -4..=4 {
        let x = mirror(i, 2.29, 6.);
        assert!((mirror(-i, 6. - 2.29, 6.) + x - 6.).abs() < 1e-12);
        assert!((x - 2.29).abs() <= (i.abs() + 1) as f64 * 6.);
    }
    assert!((mirror(1, 1.05, 2.4) - 3.75).abs() < 1e-12);
}

fn main() {
    let dir = env::args().nth(1).expect("assembly directory");
    let limit = env::args()
        .nth(2)
        .filter(|s| s != "--board")
        .map_or(usize::MAX, |s| s.parse().unwrap());
    let gate = CancelGate::new();
    let arenas = fs_alloc::ArenaPool::new(fs_alloc::ArenaConfig::default());
    arenas.scope(|arena| {
        solve(
            &Cx::new(
                &gate,
                arena,
                StreamKey {
                    seed: 0,
                    kernel_id: 208,
                    tile: 0,
                    iteration: 0,
                },
                Budget::INFINITE,
                ExecMode::Deterministic,
            ),
            &dir,
            limit,
        )
    });
}

// A fixed-end bench separates work at the two contact ports from the
// moving plate discretisation. Nothing in this fixture supplies a release.
#[cfg(test)]
mod battery {
    use super::*;

    fn fixture() -> (Span, Grid, Leaf) {
        let p = [
            0.0175, 16500., 0.0135, 0.012, 0.112, 0.0036, 0.09, 448., 11.88e9, 0.078, 0.064, 0.372,
            0.0059, 0.006, 0.00038, 0.00125, 0.00042, 3.6e9, 0.007, 0.0015, 0.25, 0.001, 1.204,
            343., 1.81e-5,
        ];
        let wire = [
            0.12, 0.405, 0.00026, 0.000417, 0.000046, 52.97, 0.066, 0.0015,
        ];
        let mut other = wire;
        other[0] += 0.18;
        let grid = Grid::new(&[wire, other], &p, 17.424);
        (
            Span::new(wire, &p, &grid),
            grid,
            Leaf::rectangular(p[13], p[14], p[15], p[16], p[17]),
        )
    }

    #[test]
    fn g1_arc_length_and_g3_polarization() {
        let (mut wire, _, _) = fixture();
        let span = 0.405;
        let mass = span * 0.000417;
        let amplitude = 0.00045;
        let expected = (PI * amplitude).powi(2) / (4. * span);
        wire.q[0][0] = amplitude * (mass / 2_f64).sqrt();
        assert!((wire.extension([0.; 2]) - expected).abs() < 1e-18);
        wire.q[1][0] = wire.q[0][0];
        assert!((wire.extension([0.; 2]) - 2. * expected).abs() < 1e-18);
        // A sustained deflection must not grow under a restoring force.
        wire.extra = wire.extension([0.; 2]) * wire.compliance_inv;
        let initial = wire.energy([0.; 2]);
        for _ in 0..24000 {
            wire.extra = wire.extension([0.; 2]) * wire.compliance_inv;
            for axis in 0..2 {
                wire.step(axis, 0., 0., false);
            }
            assert!(wire.energy([0.; 2]) <= initial * 1.001);
        }
        assert!(wire.energy([0.; 2]) < initial && wire.q[0] == wire.q[1]);
    }

    #[test]
    fn g1_free_flight_after_losing_support() {
        let mut jack = Follower {
            height: 0.006,
            speed: 0.,
        };
        let duration = 0.020;
        for _ in 0..(duration * RATE as f64) as usize {
            jack.advance(0., 0., 0.007, 0., 0., 0.004);
        }
        let exact = 0.006 - 9.80665 * duration * duration / 2.;
        assert!((jack.height - exact).abs() < 9.81 * duration * DT);
        assert!((jack.speed + 9.80665 * duration).abs() < 1e-11);
        for _ in 0..2400 {
            jack.advance(0., 0., 0.007, 0., 0., 0.004);
        }
        assert!(jack.height.abs() < 1e-7);
    }
    #[test]
    fn g3_ending_the_trace_keeps_the_rebound_and_restores_pad_drag() {
        let (mut wire, _, _) = fixture();
        let full = wire.pad.coef;
        let mut jack = Follower {
            height: 0.007,
            speed: 0.,
        };
        let stroke = Stroke {
            off: 0,
            ..Stroke::default()
        };
        for t in 0..=2304 {
            let drive = [stroke.motion(t) * 0.007, stroke.motion(t + 1) * 0.007];
            jack.follow(Some(drive), 0.007, None, 0, 0., 0.004);
        }
        let mut uninterrupted = jack;
        assert!(jack.height > 0.);
        assert!(wire.engage_pad(jack.height, 0.00075, 0.25, true));
        assert!(wire.pad.coef.abs() < full.abs());
        for _ in 0..4800 {
            jack.follow(None, 0.007, None, 0, 0., 0.004);
            uninterrupted.advance(0., 0., 0.007, 0., 0., 0.004);
            assert_eq!(jack.height.to_bits(), uninterrupted.height.to_bits());
        }
        assert!(jack.height.abs() < 1e-12 && jack.speed.abs() < 1e-12);
        assert!(wire.engage_pad(jack.height, 0.00075, 0.25, true));
        assert!((wire.pad.coef - full).abs() < 1e-12);
    }
    #[test]
    fn g1_affine_translation_roll_and_g3_reciprocity() {
        let (_, mut g, _) = fixture();
        for &k in &g.cells {
            g.v[k] = 0.4 + g.h * (2. * (k % g.nx - 2) as f64 - 3. * (k / g.nx - 2) as f64);
        }
        for arm in [-0.012, 0.012] {
            let pt = Foot::new(&g, 0.128, 0.207, arm);
            let [translation, roll] = pt.sample(&g.v);
            assert!((translation - (0.4 + 2. * 0.128 - 3. * 0.207)).abs() < 1e-12);
            assert!((roll - 2. * arm).abs() < 1e-12);
            g.f.fill(0.);
            pt.load(&mut g.f, [0.17, -0.035]);
            let power: f64 = g.v.iter().zip(&g.f).map(|(v, f)| v * f).sum();
            assert!((power - 0.17 * translation + 0.035 * roll).abs() < 1e-12);
            assert!((power - 0.17 * translation).abs() > 1e-4);
        }
    }
    #[test]
    fn g1_contact_work_and_g3_key_rate() {
        let mut energies = vec![];
        for rise in [1104, 1680, 2208] {
            let (mut wire, _, leaf) = fixture();
            let stroke = Stroke {
                rise,
                off: 4800,
                ..Default::default()
            };
            let mut input = 0.;
            let mut dissipation = 0.;
            for i in 0..rise {
                let pos = [wire.position(0, 0.), wire.position(1, 0.)];
                let root = stroke.motion(i) * 0.007 - 0.0015;
                let c = leaf.touch(root, pos);
                if c.released {
                    let at_edge = 1.5 * leaf.rigidity * c.bend.powi(2)
                        / (leaf.length - leaf.overlap + pos[1]).powi(3);
                    let e = wire.energy([0.; 2]);
                    let residual = input - e - at_edge - dissipation;
                    eprintln!(
                        "rise={rise} escape={i} work={input} stored={e} slip_loss={at_edge} drag={dissipation} residual={residual}"
                    );
                    assert!(e > 0. && at_edge > 0. && dissipation >= 0.);
                    assert!(residual.abs() < 0.012 * input);
                    energies.push(e);
                    break;
                }
                let before = wire.energy([0.; 2]);
                for a in 0..2 {
                    wire.step(a, 0., c.force[a], false);
                }
                let after = [wire.position(0, 0.), wire.position(1, 0.)];
                let work = c.force[0] * (after[0] - pos[0]) + c.force[1] * (after[1] - pos[1]);
                let heat = work - (wire.energy([0.; 2]) - before);
                assert!(heat >= -1e-15);
                dissipation += heat;
                input += c.force[0] * 0.007 * (stroke.motion(i + 1) - stroke.motion(i));
            }
        }
        assert_eq!(energies.len(), 3);
        assert!((energies[2] / energies[0] - 1.).abs() < 0.1);
    }
    #[test]
    fn g0_bond_and_damper_power_and_g1_ray() {
        let (mut wire, mut plate, _) = fixture();
        assert!(!plate.curvatures.is_empty());
        for row in &plate.curvatures {
            for f in [0, 1, 2] {
                let affine: f64 = row
                    .iter()
                    .map(|&(i, w)| w * [1, i % plate.nx, i / plate.nx][f] as f64)
                    .sum();
                assert!(affine.abs() < 1e-10);
            }
        }
        wire.v[0][0] = 0.023;
        let before = wire.energy([0.; 2]);
        let (_, heat) = wire.pad.apply::<f64>(&mut wire.v[0], &mut [], 0.);
        assert!(heat > 0. && (wire.energy([0.; 2]) + heat - before).abs() < 1e-16);
        let p = [
            0.0175, 16500., 0.0135, 0.012, 0.112, 0.0036, 0.09, 448., 11.88e9, 0.078, 0.064, 0.372,
            0.0059, 0.006, 0.00038, 0.00125, 0.00042, 3.6e9, 0.007, 0.0015, 0.25, 0.001, 1.204,
            343., 1.81e-5,
        ];
        let mut receiver = Observer::new(&plate, &p);
        let r = (0.29 - plate.h).hypot(0.38 - plate.h).hypot(1.05);
        let mut sum = 0.;
        let mut moment = 0.;
        for i in 0..250 {
            plate.f[plate.cells[0]] = if i == 0 { 1. } else { 0. };
            let [direct, reflected] = receiver.hear(&plate, i);
            sum += direct;
            moment += direct * i as f64;
            assert_eq!(reflected, 0.);
        }
        assert!((moment / sum * 343. * DT - r).abs() < 1e-12);
        assert!((sum * TAU * r - plate.h.powi(2) * 1.204).abs() < 1e-14);
    }
}
