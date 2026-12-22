---
[package]
edition = "2024"

[dependencies]
fs-biomech = { path = "../crates/fs-biomech" }
fs-modal = { path = "../crates/fs-modal" }
fs-plate = { path = "../crates/fs-plate" }
fs-exec = { path = "../crates/fs-exec" }
fs-alloc = { path = "../crates/fs-alloc" }

[profile.release.package."*"]
opt-level = 0
[profile.release.package.fs-modal]
opt-level = 3
[profile.release.package.fs-plate]
opt-level = 3
[profile.release.package.fs-biomech]
opt-level = 3
---
#![forbid(unsafe_code)]
//! Offline finite-pick performance. Read SI assembly and control tables,
//! never audio. See data/instruments/phrases/k208.md.
#[path = "../crates/fs-aeroac/src/room/aperture.rs"]
mod aperture;
#[allow(dead_code)]
#[path = "../crates/fs-aeroac/src/cylinder_flow.rs"]
mod cylinder_flow;
#[path = "../crates/fs-tribo/src/flexural_detent.rs"]
mod flexural_detent;
#[allow(dead_code)]
#[path = "../crates/fs-aeroac/src/room/lattice.rs"]
mod lattice;
#[path = "../crates/fs-aeroac/src/room/sector.rs"]
mod sector;
mod vented_sheet;
use aperture::{BaffledArray, Medium, Patch, Receiver, Screen};
use flexural_detent::{Leaf, Mount, Pawl, Return};
use fs_biomech::digit::{DIM, Digit};
use fs_biomech::limb::{Arm, Reach as Guide, STUDY_ARM, Travel};
use fs_biomech::rocker::{Cushion, Follower, Pivot, Reach, Rocker, Touch};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_modal::pinned_span::PinnedSpan;
use fs_modal::shared_pad::PadPoint;
use fs_modal::time::ports::ModalPorts;
use fs_modal::time::supported_span::{Ends, SupportedSpan};
use fs_modal::time::{ModalAcousticMode, ModalAcousticTimeBudget, ModalAcousticTimeModel};
use fs_plate::grid::{ClampedGrid, Footprint, Orthotropic};
use std::{
    env,
    f64::consts::{PI, TAU},
    fs,
    io::{BufWriter, Write},
};

const RATE: usize = 48000;
const DT: f64 = 1. / RATE as f64;

const FELT: [f64; 2] = [6000., 6.]; // N/m, N s/m

// The recording window can end during a rebound. Gravity and both
// stops still act. Return the lower reaction to the driving lever.
fn follow(
    follower: &mut Follower,
    support: [f64; 2],
    top: f64,
    rail: Option<&mut Rail>,
    index: usize,
    reaction: f64,
    mass: f64,
) -> f64 {
    let (cap, speed) = rail
        .as_ref()
        .map_or((0., 0.), |s| (s.height(index), s.speed(index)));
    let [push, pressure] = follower.advance(support, [top + cap, speed], reaction, mass, FELT, DT);
    if pressure > 0.
        && let Some(s) = rail
    {
        s.apply(index, pressure);
    }
    push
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

// Save the approach and the first rebound at the same sample clock.
const TRANSIENT: usize = RATE * 64 / 1000;

struct Handle {
    bar: Rocker,
    pivot: Pivot,
    arms: [f64; 2],
    moment: f64,
    stroke: Option<Stroke>,
}

// The tail of each bar can land on one common padded crosspiece.
// Only changes from the weight of the resting assembly move the beam.
struct Rest {
    beam: Rail,
    pads: Vec<Cushion>,
    width: f64,
    ordinate: f64,
}

// The assembly supplies two followers per bar. Only the finger receives
// a motion command. Both supports read one pose before either load is
// reflected through the pivot. The falling bar outlives the touch.
struct Operator {
    handles: Vec<Handle>,
    plan: Vec<(usize, Reach)>,
    fingers: [Touch; 10],
    trace: BufWriter<fs::File>,
    backing: Option<Backing>,
}

// Linearize each arm along the common pressing normal at a new
// grasp. Keep its small motion and motor correction between grasps.
struct Backing {
    guide: Vec<Guide>,
    active: [Option<Guide>; 2],
    travel: [Travel; 2],
    trace: BufWriter<fs::File>,
}

impl Backing {
    fn read(dir: &str, spec: &str, count: usize) -> Self {
        let mut data = spec.split_whitespace().map(|s| s.parse::<f64>().unwrap());
        let arm = Arm {
            upper: data.next().unwrap(),
            forearm: data.next().unwrap(),
            ..STUDY_ARM
        };
        let mass = data.next().unwrap();
        let guide = (0..count)
            .map(|_| {
                let down = data.next().unwrap();
                let radius = data.next().unwrap();
                arm.reach(down, radius, PI / 2., mass)
                    .expect("arm outside reach")
            })
            .collect();
        assert!(data.next().is_none());
        Self {
            guide,
            active: [None; 2],
            travel: [Travel::default(); 2],
            trace: file(dir, "backing.f32"),
        }
    }

    fn advance(&mut self, t: usize, loads: [f64; 2], effort: [f64; 2]) {
        if t.is_multiple_of(48) {
            floats(
                &mut self.trace,
                &[
                    self.travel[0].position,
                    loads[0],
                    self.travel[1].position,
                    loads[1],
                ],
            );
        }
        for (side, load) in loads.into_iter().enumerate() {
            if let Some(reach) = self.active[side] {
                // The surface pushes up on the whole hand. All digits
                // saw the same displacement at the start of this step.
                self.travel[side].bear(reach, 0., effort[side], -load * DT, DT);
            }
        }
    }
}

impl Operator {
    fn read(dir: &str, data: &str, wires: &[[f64; 8]], strokes: &[Stroke], lift: f64) -> Self {
        assert!(wires.len().is_multiple_of(2) && strokes.len().is_multiple_of(2));
        let (data, backing) = data
            .split_once("\nbacking ")
            .map_or((data, None), |(a, b)| {
                (a, Some(Backing::read(dir, b, strokes.len() / 2)))
            });
        let mut values = data.split_whitespace().map(|s| s.parse::<f64>().unwrap());
        let mut read = || {
            values
                .next()
                .filter(|x| x.is_finite())
                .expect("finite manual input")
        };
        let cards: [[f64; DIM]; 5] = std::array::from_fn(|_| std::array::from_fn(|_| read()));
        let allowance = read();
        assert!((0.0..=0.003).contains(&allowance));
        let handles: Vec<_> = wires
            .chunks_exact(2)
            .map(|pair| {
                let balance = read();
                let arms = [balance + pair[0][6], balance + pair[1][6]];
                let bar = Rocker {
                    inertia_kg_m2: read(),
                    return_nm: read(),
                    drag_nm_s: read(),
                    limit_rad: (lift + allowance) / arms[0],
                };
                assert!(
                    arms[0] > arms[1]
                        && arms[1] > 0.
                        && bar.inertia_kg_m2 > 0.
                        && bar.return_nm > 0.
                        && bar.drag_nm_s >= 0.
                );
                Handle {
                    bar,
                    arms,
                    pivot: Pivot::default(),
                    moment: 0.,
                    stroke: None,
                }
            })
            .collect();
        let mut free = [0; 10];
        let plan = strokes
            .chunks_exact(2)
            .map(|pair| {
                let [a, b] = [pair[0], pair[1]];
                assert!(
                    a.wire % 2 == 0
                        && b.wire == a.wire + 1
                        && (a.on, a.off, a.rise) == (b.on, b.off, b.rise)
                );
                let id = read();
                assert!(id.fract() == 0. && (0.0..10.).contains(&id));
                let digit = id as usize;
                let arm = read();
                let pressure = read();
                let lift_s = read();
                let hold = read();
                let settle_s = read();
                assert!(
                    arm > 0.
                        && (0.0..=8.).contains(&pressure)
                        && (0.0..=0.048).contains(&lift_s)
                        && lift_s > 0.
                );
                assert!(hold > 0. && hold <= pressure && settle_s > 0.);
                assert!(
                    a.on >= free[digit],
                    "finger {digit} occupied at stroke {}",
                    a.index
                );
                free[digit] = a.off + (lift_s * RATE as f64).ceil() as usize;
                let pose = std::array::from_fn(|_| read());
                // Both palms face down. Use the leading, uncallused posture
                // of Digit for both, mirroring the grasp in the input pose.
                let finger =
                    Digit::new(&cards[digit % 5], pose, digit % 5 == 0, false).expect("grasp");
                let limit = lift / handles[a.wire / 2].arms[0];
                let mut reach =
                    Reach::prepare(finger, arm, limit, pressure, a.rise as f64 * DT, lift_s);
                reach.settle(hold, settle_s);
                (digit, reach)
            })
            .collect();
        assert!(values.next().is_none());
        Self {
            handles,
            plan,
            fingers: [Touch::default(); 10],
            trace: file(dir, "touch.f32"),
            backing,
        }
    }

    fn begin(&mut self, stroke: Stroke) {
        if stroke.index % 2 == 0 {
            self.handles[stroke.wire / 2].stroke = Some(stroke);
            let (id, reach) = self.plan[stroke.index / 2];
            self.fingers[id].digit = reach.digit;
            if let Some(b) = &mut self.backing {
                b.active[id / 5] = Some(b.guide[stroke.index / 2]);
            }
        }
    }

    fn advance(&mut self, t: usize, rest: &mut Option<Rest>) {
        let mut pressing = [false; 10];
        let mut loads = [0.; 2];
        let mut effort = [0.; 2];
        for (k, handle) in self.handles.iter_mut().enumerate() {
            let load = std::mem::take(&mut handle.moment);
            let mut torque = 0.;
            if let Some(s) = handle.stroke {
                let (id, reach) = self.plan[s.index / 2];
                let age = t - s.on;
                let since_lift = t.saturating_sub(s.off) as f64 * DT;
                let mut row = [0.; 13];
                row[0] = (s.index / 2) as f64;
                row[1] = age as f64;
                row[2] = handle.pivot.angle;
                row[3] = load;
                if since_lift < reach.lift_s {
                    let finger = &mut self.fingers[id];
                    let mut command = reach.command(age as f64 * DT, since_lift);
                    if let Some(b) = &self.backing {
                        command += b.travel[id / 5].position;
                        effort[id / 5] += reach.effort(age as f64 * DT, since_lift);
                    }
                    let q = [finger.state[0], finger.state[1], finger.state[2]];
                    let p = finger.advance(command, handle.pivot.angle * reach.arm_m, DT);
                    torque = p.normal_n * reach.arm_m;
                    loads[id / 5] += p.normal_n;
                    pressing[id] = true;
                    row[4..].copy_from_slice(&[
                        command,
                        q[0],
                        q[1],
                        q[2],
                        p.indent_m,
                        p.normal_n,
                        p.deep_n,
                        p.shallow_n,
                        p.ligament_nm,
                    ]);
                }
                // 1 kHz over the two transients, 50 Hz over the hold.
                if (t < s.off && age % 48 == 0 && (age <= 3840 || age % 960 == 0))
                    || (t >= s.off && (t - s.off) % 48 == 0)
                {
                    floats(&mut self.trace, &row);
                }
                if t >= s.off + TRANSIENT {
                    handle.stroke = None;
                }
            } else if rest.is_none() && handle.pivot.angle == 0. && handle.pivot.speed == 0. {
                continue;
            }
            if let Some(r) = rest {
                let i = 2 * k;
                let frame = [r.beam.height(i), r.beam.speed(i)];
                let force = handle
                    .pivot
                    .seat(handle.bar, torque, load, r.pads[k], frame, DT);
                r.beam.apply(i, force);
            } else {
                handle.pivot.advance(handle.bar, torque, load, DT);
            }
        }
        if let Some(b) = &mut self.backing {
            b.advance(t, loads, effort);
        }
        for (finger, active) in self.fingers.iter_mut().zip(pressing) {
            if !active && finger.state.iter().any(|&q| q.abs() > 1e-12) {
                // Retain recoil, tendon state and the pad's relaxing
                // strain between notes, even when changing handles.
                finger.advance(-0.02, 0., DT);
            }
        }
    }
}

struct Span {
    motion: SupportedSpan,
    axial_n_m: f64,
    extra: f64,
    pad: PadPoint,
    pad_fraction: f64,
    foot: usize,
    stroke: Option<Stroke>,
    passed: bool,
    near: f64,
    near_force: f64,
    work: f64,
    clearance: f64,
}
impl Span {
    fn new([_, l, d, mu, ei, t, pluck, clearance]: [f64; 8], p: &[f64; 25], foot: usize) -> Self {
        assert!(pluck > 0. && pluck < l && t > 0. && mu > 0. && ei > 0.);
        let mut modes = Vec::new();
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
        }
        let model = ModalAcousticTimeModel::try_new(
            RATE as u32,
            modes,
            ModalAcousticTimeBudget::audible_reference(),
        )
        .unwrap();
        let motion = SupportedSpan::prepare(span, pluck, &model).expect("loaded span");
        let shapes: Vec<_> = motion.shapes().collect();
        let mut pad = PadPoint {
            norm_string: shapes.iter().map(|s| s * s).sum(),
            shape: shapes,
            lift: 0.,
            norm: 0.,
            coef: 0.,
        };
        pad.prepare(p[20], 0., DT);
        Self {
            motion,
            // EA/L for a solid circular section, A/I = 16/d².
            axial_n_m: 16. * ei / (d * d * l),
            extra: 0.,
            pad,
            pad_fraction: 1.,
            foot,
            stroke: None,
            passed: true,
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

    fn supports(&self, foot: [f64; 2]) -> Ends {
        [[self.near, 0.], foot]
    }

    fn position(&self, foot: [f64; 2]) -> [f64; 2] {
        self.motion.position(self.supports(foot))
    }

    fn tension_increment(&self, foot: [f64; 2]) -> f64 {
        self.motion.extension(self.supports(foot)) * self.axial_n_m
    }

    fn step(&mut self, foot: [f64; 2], load: [f64; 2], damped: bool) -> [f64; 2] {
        if damped {
            for v in self.motion.velocities_mut() {
                self.pad.apply::<f64>(v, &mut [], 0.);
            }
        }
        let [near, far] = self.motion.advance(self.supports(foot), load, self.extra);
        self.near_force = near[0];
        far
    }

    fn energy(&self, foot: [f64; 2]) -> f64 {
        let axial = if self.extra == 0. { 0. } else { self.axial_n_m };
        self.motion.energy_j(self.supports(foot), axial)
    }
}

// Simply supported rectangular beam, used here for the transverse tuning
// plank. The same mass-normalized rows interpolate and transpose the ports.
struct Rail {
    motion: ModalPorts,
    loads: Vec<f64>,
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
        let beam = PinnedSpan {
            length_m: len,
            line_mass_kg_m: mass,
            rigidity_n_m2: stiffness,
            preload_n: 0.,
        };
        let mut modes = Vec::new();
        for id in 1..128 {
            let mode = beam.mode(id).expect("stable plank");
            let (w, k) = (mode.omega, mode.k);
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
        let rows = wires
            .iter()
            .map(|w| beam.point_row(w[0], n).unwrap())
            .collect();
        let start = g.f.len();
        g.f.resize(start + wires.len(), 0.);
        Self {
            motion: ModalPorts::prepare(&model, rows).unwrap(),
            loads: vec![0.; wires.len()],
            start,
        }
    }
    fn height(&self, i: usize) -> f64 {
        self.motion.displacement(i).unwrap()
    }
    fn speed(&self, i: usize) -> f64 {
        self.motion.velocity(i).unwrap()
    }
    fn apply(&mut self, i: usize, force: f64) {
        self.loads[i] += force;
    }
    fn advance(&mut self, g: &mut Grid) {
        let a = self
            .motion
            .advance(&self.loads)
            .expect("finite beam motion");
        g.f[self.start..self.start + a.len()].copy_from_slice(a);
        self.loads.fill(0.);
    }
}

const BOND_PITCH: f64 = 0.044;

// Either a point on the sheet or two sparse rows on the reinforcement.
// Motion and loading must use exactly the same map, including arm signs.
enum Landing {
    Sheet(Footprint),
    Strip(Vec<(usize, [f64; 2])>),
}

impl Landing {
    fn sample(&self, field: &[f64]) -> [f64; 2] {
        match self {
            Self::Sheet(pt) => pt.sample(field),
            Self::Strip(rows) => rows.iter().fold([0.; 2], |[x, y], &(i, [a, b])| {
                [x + a * field[i], y + b * field[i]]
            }),
        }
    }

    fn load(&self, field: &mut [f64], force: [f64; 2]) {
        match self {
            Self::Sheet(pt) => pt.load(field, force),
            Self::Strip(rows) => {
                for &(i, [a, b]) in rows {
                    field[i] += a * force[0] + b * force[1];
                }
            }
        }
    }
}

// Match the arc stations and half-open segments in ClampedGrid::bond_strip.
fn stations(wires: &[[f64; 8]]) -> Vec<[f64; 2]> {
    let mut points = Vec::new();
    let mut next = 0.;
    for pair in wires.windows(2) {
        let [x, y, ..] = pair[0];
        let (dx, dy) = (pair[1][0] - x, pair[1][1] - y);
        let length = dx.hypot(dy);
        while next < length {
            points.push([x + dx * next / length, y + dy * next / length]);
            next += BOND_PITCH;
        }
        next -= length;
    }
    assert!(points.len() >= 3, "a bending strip needs three stations");
    points
}

// Cut the outline, place the bonded strips and collect motion probes.
// The active-node order also defines the dry matrix and radiation channels.
struct Grid {
    nx: usize,
    h: f64,
    sheet: ClampedGrid,
    f: Vec<f64>,
    integrated: Vec<f64>,
}

impl Grid {
    // Quadratic B-spline. On each cell its second derivative is exactly
    // the curvature used by bond_strip. Continue linearly at the free ends.
    fn strip_port(&self, pts: &[[f64; 2]], s: f64, pin: [f64; 2], arm: f64) -> Landing {
        let u = s / BOND_PITCH;
        let j = (u.round() as usize).clamp(1, pts.len() - 2);
        let r = u - j as f64;
        let (basis, slope) = if r < -0.5 {
            ([-r, 1. + r, 0.], [-1., 1., 0.])
        } else if r > 0.5 {
            ([0., 1. - r, r], [0., -1., 1.])
        } else {
            (
                [
                    0.5 * (0.5 - r).powi(2),
                    0.75 - r * r,
                    0.5 * (0.5 + r).powi(2),
                ],
                [r - 0.5, -2. * r, r + 0.5],
            )
        };
        let points = &pts[j - 1..=j + 1];
        let sum = |w: [f64; 3]| -> [f64; 2] {
            std::array::from_fn(|k| (0..3).map(|i| w[i] * points[i][k]).sum())
        };
        let [x, y] = sum(basis);
        let [tx, ty] = sum(slope);
        let norm2 = tx * tx + ty * ty;
        assert!(norm2 > 0., "collapsed strip tangent");
        // The tangent rotation follows the strip. The perpendicular
        // rotation still comes from the sheet. Transport back to the
        // physical pin so a rigid tilt is exact even on a curved path.
        let row = |base: f64, dx: f64, dy: f64| {
            let along = (dx * tx + dy * ty) / norm2;
            let across = [dx - along * tx, dy - along * ty];
            let mut weights = vec![0.; self.f.len()];
            for i in 0..3 {
                self.sheet
                    .footprint(points[i], across)
                    .expect("supported strip station")
                    .load(&mut weights, [base * basis[i] + along * slope[i], basis[i]]);
            }
            weights
        };
        let heave = row(1., pin[0] - x, pin[1] - y);
        let roll = row(0., arm, 0.);
        Landing::Strip(
            heave
                .into_iter()
                .zip(roll)
                .enumerate()
                .filter_map(|(i, (a, b))| (a != 0. || b != 0.).then_some((i, [a, b])))
                .collect(),
        )
    }

    fn node(&self, x: f64, y: f64) -> usize {
        ((y / self.h).round() as usize + 2) * self.nx + (x / self.h).round() as usize + 2
    }

    fn new(wires: &[[f64; 8]], p: &[f64; 25], ei: f64) -> Self {
        assert!(wires.windows(2).all(|pair| pair[1][0] > pair[0][0]));
        let h = p[0];
        let nx = ((wires.last().unwrap()[0] + 3. * p[2]) / h).ceil() as usize + 5;
        let ny = ((wires[0][1] + p[4]) / h).ceil() as usize + 5;
        let mut cells = Vec::new();
        for ix in 1..nx - 5 {
            let x = ix as f64 * h;
            let j = wires.partition_point(|w| w[0] < x).saturating_sub(1);
            let tail = wires[j][1] + p[4];
            for iy in 1..ny - 4 {
                if iy as f64 * h > tail {
                    break;
                }
                cells.push(nx * (iy + 2) + ix + 2);
            }
        }
        let material = Orthotropic {
            thickness_m: p[5],
            density_kg_m3: p[7],
            e_y_pa: p[8],
            ex_over_ey: p[9],
            gxy_over_ey: p[10],
            nu_yx: p[11],
        };
        let mut sheet = ClampedGrid::new([nx, ny], h, DT, cells, material, [p[12]; 2])
            .expect("clamped sheet and time step");
        // One relaxation matching a baffled equal-area piston at low ka.
        sheet
            .relaxing_load(
                p[22] * p[23] * h * h,
                (-(2. * PI).sqrt() * p[23] * DT / h).exp(),
            )
            .unwrap();
        if wires.len() > 1 {
            let path: Vec<_> = wires.iter().map(|w| [w[0], w[1]]).collect();
            sheet
                .bond_strip(&path, p[6], ei, BOND_PITCH, 4096)
                .expect("bonded bridge");
        }
        Self {
            nx,
            h,
            sheet,
            f: vec![0.; nx * ny],
            integrated: vec![0.; nx * ny],
        }
    }

    fn plane(&mut self, [left, right]: [f64; 2]) {
        let width = (self.nx - 5) as f64;
        let thickness: Vec<_> = (0..self.nx)
            .map(|col| {
                let x = ((col as f64 - 2.) / width).clamp(0., 1.);
                left * (1. - x) + right * x
            })
            .collect();
        self.sheet.grade(&thickness).expect("planed sheet");
    }

    // Taper the section at both ends. Sample the curvature at a stride
    // of three pitches, with a single pitch of mass at each station.
    fn reinforce(&mut self, ribs: &[[f64; 5]], rho: f64, e: f64) {
        for &[y, x0, x1, w, d] in ribs {
            let left = self.node(x0, y);
            let right = self.node(x1, y);
            assert!(right > left + 6 && left / self.nx == right / self.nx);
            for i in left..=right {
                let t = d * ((i - left).min(right - i) as f64 * self.h / 0.065).min(1.);
                self.sheet.add_mass(i, rho * w * t * self.h).unwrap();
                if i >= left + 3 && i + 3 <= right {
                    let k = e * w * t.powi(3) * self.h / (12. * (3. * self.h).powi(4));
                    self.sheet.add_curvature([i - 3, i, i + 3], k).unwrap();
                }
            }
        }
    }

    // Each column starts at rest, so neither viscosity nor the relaxing
    // load contributes. No cavity, strings or other drives are attached.
    fn dry_columns(&mut self, cx: &Cx<'_>, dir: &str) {
        let mut out = BufWriter::new(fs::File::create_new(format!("{dir}/dry.f64")).unwrap());
        for &i in self.sheet.nodes() {
            out.write_all(&self.sheet.mass()[i].to_le_bytes()).unwrap();
        }
        for col in 0..self.sheet.nodes().len() {
            if col % 16 == 0 {
                cx.checkpoint().expect("interrupted dry analysis");
            }
            self.sheet.clear_motion();
            self.f.fill(0.);
            self.sheet
                .set_motion(self.sheet.nodes()[col], 1., 0.)
                .unwrap();
            self.sheet.advance(&mut self.f).unwrap();
            for &i in self.sheet.nodes() {
                let k = -self.sheet.mass()[i] * self.f[i];
                out.write_all(&k.to_le_bytes()).unwrap();
            }
        }
        out.flush().unwrap();
    }

    fn step(&mut self) {
        self.sheet.advance(&mut self.f).expect("sheet step");
        let v = self.sheet.velocity();
        for &i in self.sheet.nodes() {
            self.integrated[i] += v[i] * v[i];
        }
    }
}

// The bench assembly puts a rigid baffle at the bottom of a 6 x 8 m
// enclosure. The assumed pressure reflection ratio is 0.86 per encounter.
fn bench_field(g: &Grid, p: &[f64; 25]) -> sector::SectorField {
    sector::Enclosure {
        lower_xy_m: [-2., -2.5],
        size_m: [6., 8., 2.4],
        receiver_m: [0.29, 0.38, 1.05],
    }
    .prepare(medium(p), &plate_patches(g), 16, [2048, 32768], |hits| {
        0.86_f64.powi(hits.iter().flatten().sum::<u32>() as i32)
    })
    .expect("bench enclosure")
}

#[cfg(test)]
fn mirror(index: i32, x: f64, l: f64) -> f64 {
    lattice::coordinate(index, l, x)
}

fn file(dir: &str, name: &str) -> BufWriter<fs::File> {
    BufWriter::with_capacity(
        256 * 1024,
        fs::File::create_new(format!("{dir}/{name}")).unwrap(),
    )
}
fn floats(f: &mut impl Write, vals: &[f64]) {
    for &v in vals {
        assert!((v as f32).is_finite(), "nonfinite probe");
        f.write_all(&(v as f32).to_le_bytes()).unwrap();
    }
}

// Geometry and receiver channels for this assembly. Outgoing angular
// samples have their own paths, independent of the four microphones.
fn medium(p: &[f64; 25]) -> Medium {
    Medium {
        density_kg_m3: p[22],
        speed_m_s: p[23],
        dt_s: DT,
    }
}

fn plate_patches(g: &Grid) -> Vec<Patch> {
    g.sheet
        .nodes()
        .iter()
        .map(|&index| Patch {
            index,
            xy_m: [
                (index % g.nx - 2) as f64 * g.h,
                (index / g.nx - 2) as f64 * g.h,
            ],
            area_m2: g.h * g.h,
        })
        .collect()
}

fn aperture(
    g: &Grid,
    p: &[f64; 25],
    wires: &[[f64; 8]],
    beams: [Option<&Rail>; 2],
    rest: Option<&Rest>,
    side: bool,
    screen: Option<Screen>,
) -> BaffledArray<13> {
    let mut sources = plate_patches(g);
    for (beam, width, ordinate) in [
        (beams[0], Rail::WIDTH, Some(-0.5 * Rail::WIDTH)),
        (beams[1], STOP_WIDTH, None),
        rest.map_or((None, 0., None), |r| {
            (Some(&r.beam), r.width, Some(r.ordinate))
        }),
    ] {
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
            sources.push(Patch {
                index: beam.start + j,
                xy_m: [w[0], ordinate.unwrap_or(w[6])],
                area_m2: (right - left) * width,
            });
        }
    }
    let probes = if side {
        [[0.51, 0.32, 0.46], [1.40, 0.255, 0.72], [1.40, 0.465, 0.72]]
    } else {
        [[0.29, 0.38, 1.05], [0.185, 0.28, 1.58], [0.395, 0.28, 1.58]]
    };
    let receivers = std::array::from_fn(|k| match k {
        0..=2 => Receiver::Point(probes[k]),
        12 => Receiver::Point([0.41, -0.67, 0.53]),
        _ => {
            let phi = TAU * (k - 3) as f64 / 8.;
            let z = if k == 11 { 1.0_f64 } else { 0.35 };
            let horiz = (1. - z.powi(2)).sqrt();
            Receiver::FarField {
                direction: [horiz * phi.cos(), horiz * phi.sin(), z],
                origin_m: [0.29, 0.55],
                range_m: 1.,
            }
        }
    });
    BaffledArray::prepare(medium(p), &sources, receivers, screen.as_ref(), 512)
        .expect("panel observation")
}

// Radiation is one-way. Stream bounded tiles to a single receiver in
// chronological order. No reduction is split or reordered. Three tiles
// cover production, transit and consumption even on a long performance.
struct Radiation<'a> {
    worker: std::thread::ScopedJoinHandle<'a, f64>,
    submit: std::sync::mpsc::SyncSender<Vec<f64>>,
    recycle: std::sync::mpsc::Receiver<Vec<f64>>,
    tile: Vec<f64>,
}

impl<'a> Radiation<'a> {
    const ROWS: usize = 64;
    fn start(
        scope: &'a std::thread::Scope<'a, '_>,
        gate: &'a CancelGate,
        dir: &'a str,
        mut aperture: BaffledArray<13>,
        width: usize,
        probes: bool,
    ) -> Self {
        let (submit, ready) = std::sync::mpsc::sync_channel::<Vec<f64>>(2);
        let (done, recycle) = std::sync::mpsc::sync_channel(3);
        let fresh = || Vec::with_capacity(width * Self::ROWS);
        for _ in 0..2 {
            done.send(fresh()).unwrap();
        }
        let worker = scope.spawn(move || {
            let mut sound = file(dir, "pressure.f32");
            let mut echoes = file(dir, "echo.f32");
            let mut radiation = file(dir, "radiation.f32");
            let mut player = file(dir, "player.f32");
            let mut peak = 0_f64;
            for mut tile in ready {
                assert!(!gate.is_requested(), "cancelled at radiation tile");
                for acceleration in tile.chunks_exact(width) {
                    let (field, echo) = aperture.step(acceleration).expect("surface acceleration");
                    if probes {
                        floats(&mut echoes, &echo[..3]);
                    }
                    floats(&mut radiation, &field[..12]);
                    floats(&mut player, &field[12..]);
                    floats(&mut sound, &field[1..3]);
                    peak = peak.max(field[1].abs()).max(field[2].abs());
                }
                tile.clear();
                // A producer unwinding on cancellation can drop its end.
                if done.send(tile).is_err() {
                    break;
                }
            }
            for mut f in [sound, echoes, radiation, player] {
                f.flush().unwrap();
            }
            peak
        });
        Self {
            worker,
            submit,
            recycle,
            tile: fresh(),
        }
    }
    fn push(&mut self, acceleration: &[f64]) {
        self.tile.extend_from_slice(acceleration);
        if self.tile.len() == Self::ROWS * acceleration.len() {
            self.submit.send(std::mem::take(&mut self.tile)).unwrap();
            self.tile = self.recycle.recv().unwrap();
        }
    }
    fn finish(self) -> f64 {
        if !self.tile.is_empty() {
            self.submit.send(self.tile).unwrap();
        }
        drop(self.submit);
        self.worker.join().unwrap()
    }
}

// Back jacks lie on the key pitch, front jacks between them. In a
// single-register trial every jack is a back jack, including odd indices.
fn front_register(x: f64, first: f64, pitch: f64) -> bool {
    let key = (x - first) / pitch;
    (key - key.round()).abs() > 1e-10
}

const STOP_WIDTH: f64 = 0.028;
fn solve<'a>(cx: &Cx<'a>, dir: &'a str, limit: usize, scope: &'a std::thread::Scope<'a, '_>) {
    let input = fs::read_to_string(format!("{dir}/assembly.txt")).unwrap();
    let (input, hinge) =
        input
            .split_once("\nhinge ")
            .map_or((input.as_str(), None), |(text, spec)| {
                let values: [f64; 5] = spec
                    .split_whitespace()
                    .map(|x| x.parse().unwrap())
                    .collect::<Vec<_>>()
                    .try_into()
                    .expect("hinge rise, inertia, stiffness, preload, drag");
                assert!(values.iter().all(|v| v.is_finite() && *v > 0.));
                let [
                    rise_m,
                    inertia_kg_m2,
                    stiffness_nm_rad,
                    preload_nm,
                    drag_nm_s,
                ] = values;
                (
                    text,
                    Some(Pawl {
                        rise_m,
                        inertia_kg_m2,
                        stiffness_nm_rad,
                        preload_nm,
                        drag_nm_s,
                    }),
                )
            });
    let (input, rest) = input
        .split_once("\nrest ")
        .map_or((input, None), |(text, spec)| {
            let values: [f64; 5] = spec
                .split_whitespace()
                .map(|s| s.parse().unwrap())
                .collect::<Vec<_>>()
                .try_into()
                .expect("rest width, height, ordinate, stiffness, drag");
            assert!(values.iter().all(|v| v.is_finite() && *v > 0.));
            (text, Some(values))
        });
    let (input, manual) = input
        .split_once("\nmanual ")
        .map_or((input, None), |(a, b)| (a, Some(b)));
    let (input, mount) = input
        .split_once("\nmount ")
        .map_or((input, None), |(body, row)| (body, Some(row)));
    let (input, taper) = input
        .split_once("\nsections ")
        .map_or((input, None), |(body, t)| {
            let ends: [f64; 2] = t
                .split_whitespace()
                .map(|v| v.parse().unwrap())
                .collect::<Vec<_>>()
                .try_into()
                .unwrap();
            (body, Some(ends))
        });
    let (text, geometry) = input
        .split_once("\ngeometry ")
        .map_or((input, None), |(body, line)| {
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
    if let Some(ends) = taper {
        grid.plane(ends);
    }
    // Ribbed assemblies use the complete solve unless a specific ablation
    // is requested. Older controls had no trailing rows.
    const COMPLETE: &str =
        "air,mutual,foot,opposed,ribs,tails,voice,fall,pad,rays,probes,rail,gauge";
    let mut strip = false;
    let mut pair = None;
    let mut selection = None;
    for arg in env::args().skip(3) {
        if arg == "--strip" {
            strip = true;
        } else if let Some(wire) = arg.strip_prefix("--pair=") {
            let back: usize = wire.parse().expect("zero-based back wire index");
            assert!(pair.replace(back).is_none(), "select just one pair");
        } else {
            assert!(selection.replace(arg).is_none(), "one ablation list");
        }
    }
    let default_solve = selection.is_none();
    let options = selection.unwrap_or_else(|| {
        if ribs.is_empty() {
            String::new()
        } else {
            COMPLETE.to_owned()
        }
    });
    let mut options = options;
    if geometry.is_some() && default_solve {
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
    let probes = run("probes");
    if let Some(i) = pair {
        assert!(
            probes && i < n - 1 && !front(&wires[i]) && front(&wires[i + 1]),
            "--pair needs probes and consecutive back and front wires"
        );
    }
    assert!(
        !strip || (foot && ei > 0.),
        "--strip needs a reinforced assembly"
    );
    let mut followers: Vec<_> = (0..n).map(|_| Follower::default()).collect();
    let fall = run("fall");
    let voiced = run("voice");
    let attack_samples = if manual.is_some() { TRANSIENT } else { 1920 };
    let return_samples = if manual.is_some() {
        TRANSIENT
    } else if fall {
        2304
    } else {
        1440
    };
    assert!(strokes.iter().all(|e| e.off + return_samples < duration));
    let stations = strip.then(|| stations(&wires));
    let mut arc = 0.;
    let feet: Vec<_> = wires
        .iter()
        .enumerate()
        .map(|(j, w)| {
            let arm = if front(w) && run("opposed") {
                -p[3]
            } else {
                p[3]
            };
            if let Some(pts) = &stations {
                if j > 0 {
                    arc += (w[0] - wires[j - 1][0]).hypot(w[1] - wires[j - 1][1]);
                }
                return grid.strip_port(pts, arc, [w[0], w[1]], arm);
            }
            Landing::Sheet(
                grid.sheet
                    .footprint([w[0], w[1]], [arm, 0.])
                    .expect("supported bridge foot"),
            )
        })
        .collect();
    if run("ribs") {
        grid.reinforce(&ribs, p[7], p[8]);
    }
    if env::args().nth(2).as_deref() == Some("--board") {
        assert!(pair.is_none(), "--pair needs a performance");
        grid.dry_columns(cx, dir);
        return;
    }
    let mut operator = manual.map(|data| {
        assert!(fall && run("pivot"));
        Operator::read(dir, data, &wires, &strokes, p[18])
    });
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
        grid.sheet.relaxing_load(0., 0.).unwrap();
    }
    let mut air_frames = file(dir, "air.f32");
    let mut bank: Vec<_> = wires
        .iter()
        .map(|&w| {
            let foot = grid.node(w[0], w[1]);
            let mass = grid.sheet.mass();
            assert!(mass[foot] > 0. && mass[foot - 1] > 0.);
            Span::new(w, &p, foot)
        })
        .collect();
    let mut tails = if run("tails") {
        wires
            .iter()
            .zip(&bank)
            .map(|(w, span)| {
                let mut a = *w;
                a[1] = 0.072;
                a[6] = a[1] / 2.;
                // The afterlength ends at the same support. Its length
                // is not a second coordinate on the panel.
                Span::new(a, &p, span.foot)
            })
            .collect::<Vec<_>>()
    } else {
        Vec::new()
    };
    let mut observer = (!run("rays")).then(|| bench_field(&grid, &p));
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
    let mut rest = rest.map(|[width, height, ordinate, stiffness_n_m, drag_n_s_m]| {
        let weight = follower_mass * 9.80665;
        let pads = operator
            .as_ref()
            .expect("rest needs levers")
            .handles
            .iter()
            .enumerate()
            .map(|(k, h)| {
                let [a, b] = h.arms;
                let arm_m = a - wires[2 * k][6] + ordinate;
                assert!(arm_m > 0. && arm_m <= a);
                Cushion {
                    arm_m,
                    resting_nm: h.bar.return_nm + (a * weight + b * weight),
                    stiffness_n_m,
                    drag_n_s_m,
                }
            })
            .collect();
        Rest {
            beam: Rail::new(&mut grid, &wires, &p, [rho, young, loss], width, height),
            pads,
            width,
            ordinate,
        }
    });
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
        let last = wires.last().unwrap();
        let mut end = vec![[0., -overhang, wires[0][1] + p[4]]];
        end.extend(
            wires
                .iter()
                .filter(|w| !front(w))
                .map(|w| [w[0], -overhang, w[1] + p[4]]),
        );
        end.push([(end.len() + 4) as f64 * p[2], -overhang, last[1] + p[4]]);
        Screen::new(hinge, angle, end).expect("finite rigid cover")
    });
    let aperture = run("rays").then(|| {
        aperture(
            &grid,
            &p,
            &wires,
            [rail.as_ref(), stop.as_ref()],
            rest.as_ref(),
            run("side"),
            panel,
        )
    });
    let mut incident = file(dir, "contact.f32");
    let mut exchange = file(dir, "exchange.f32");
    let mut cycles = file(dir, "cycles.f32");
    let mut pins = pair.map(|_| file(dir, "pins.f32"));
    let mut ports = vec![[0.; 2]; n];
    let mut transfer = vec![[0.; 3]; n];
    let mut shapes = file(dir, "shapes.f32");
    let mut launch = vec![None; n];
    let soft = run("pad");
    let leaf = Leaf::rectangular(p[13], p[14], p[15], p[16], p[17]);
    let mounts = mount.map(|row| {
        let mut input = row.split_whitespace().map(|x| x.parse::<f64>().unwrap());
        let list: Vec<_> = (0..n)
            .map(|_| {
                let [slope, width, depth] = std::array::from_fn(|_| input.next().expect("mount"));
                Mount::linear(slope, [width, depth]).expect("cantilever orientation and taper")
            })
            .collect();
        assert!(input.next().is_none());
        list
    });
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
    let mut hinges = vec![Return::default(); n];
    let mut backs = hinge.map(|_| {
        assert!(
            fall && mounts.is_none(),
            "return requires a follower with a level leaf"
        );
        file(dir, "flyback.f32")
    });
    let mut brushed = 0;
    let mut balance = rest.as_ref().map(|_| file(dir, "pivot.f32"));
    let mut peak_wire = 0.0_f64;
    let stress: Vec<_> = wires.iter().map(|w| 4. / (PI * w[2] * w[2])).collect();
    let arm = p[3] / grid.h;
    let mut rays =
        aperture.map(|a| Radiation::start(scope, cx.cancel_gate(), dir, a, grid.f.len(), probes));
    let mut sound = rays.is_none().then(|| {
        for name in ["echo.f32", "radiation.f32", "player.f32"] {
            file(dir, name);
        }
        file(dir, "pressure.f32")
    });
    let mut frames = file(dir, "frames.f32");
    let mut detail = file(dir, "action.f32");
    let mut log = file(dir, "escapes.tsv");
    let mut nodes = file(dir, "nodes.tsv");
    for &i in grid.sheet.nodes() {
        writeln!(nodes, "{}\t{}", i % grid.nx - 2, i / grid.nx - 2).unwrap();
    }
    eprintln!(
        "{} cells; {} modes; {count} strokes",
        grid.sheet.nodes().len(),
        bank.iter()
            .map(|s| s.motion.shapes().len() * 2)
            .sum::<usize>()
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
            if let Some(op) = &mut operator {
                op.begin(stroke);
            }
            let span = &mut bank[stroke.wire];
            assert!(span.stroke.is_none(), "action not returned at {next}");
            if hinge.is_some() {
                let tongue = &mut hinges[stroke.wire];
                assert_eq!(tongue.joint.angle, 0., "pawl not reseated at stroke {next}");
                *tongue = Return::default();
            }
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
            let q = grid.sheet.displacement();
            let ends = if foot {
                feet[idx].sample(q)
            } else {
                [q[i], arm * (q[i] - q[i - 1])]
            };
            let mut height = 0.;
            if stretch {
                span.extra = span.tension_increment(ends);
            }
            if stretch {
                peak_wire = peak_wire.max((wires[idx][5] + span.extra) * stress[idx]);
            }
            let mut load = [0.; 2];
            if let Some(e) = span.stroke {
                let leaf = picks[idx];
                let [cam, rate] = if let Some(op) = &operator {
                    let h = &op.handles[idx / 2];
                    h.pivot.at(h.arms[idx % 2])
                } else {
                    let cam = e.motion(t) * travel[idx];
                    [cam, (e.motion(t + 1) * travel[idx] - cam) / DT]
                };
                height = if fall { followers[idx].height } else { cam };
                let pos = span.position(ends);
                let mut angle = 0.;
                let returning = span.passed;
                let contact = if let Some(pawl) = hinge
                    && returning
                {
                    let tongue = &mut hinges[idx];
                    angle = tongue.joint.angle;
                    let thickness = (6. * section[idx] / p[15]).sqrt();
                    let gap = height - span.clearance - pos[0] - thickness - wires[idx][2];
                    let c = tongue
                        .step(pawl, leaf, gap, pos[1], DT)
                        .expect("underside contact beyond small-slope domain");
                    brushed += usize::from(c.released);
                    c
                } else if span.passed {
                    Default::default()
                } else if let Some(frames) = &mounts {
                    frames[idx]
                        .try_touch(leaf, height - span.clearance, pos)
                        .expect("leaf beyond small-slope domain")
                } else {
                    leaf.touch(height - span.clearance, pos)
                };
                load = contact.force;
                if load != [0.; 2] {
                    let moment = if let Some(pawl) = hinge
                        && returning
                    {
                        let (s, c) = angle.sin_cos();
                        let x = leaf.length - leaf.overlap + pos[1] + pawl.rise_m * s;
                        let y = pos[0] + wires[idx][2] + (6. * section[idx] / p[15]).sqrt()
                            - (height - span.clearance)
                            + pawl.rise_m * (1. - c);
                        (x * load[0] - y * load[1]).abs()
                    } else if let Some(frames) = &mounts {
                        frames[idx]
                            .bending(leaf, height - span.clearance, pos, load)
                            .expect("section moment")
                    } else {
                        let arm = leaf.length - leaf.overlap + pos[1];
                        load[0] * arm + load[1] * contact.bend
                    };
                    let stress = moment / section[idx];
                    peak_stress = peak_stress.max(stress);
                    assert!(
                        stress < proof,
                        "leaf section at stroke {}: {} Pa",
                        e.index,
                        stress
                    );
                }
                if probes && t - e.on <= attack_samples {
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
                    let push = follow(
                        &mut followers[idx],
                        [cam, rate],
                        p[18],
                        stop.as_mut(),
                        idx,
                        load[0],
                        follower_mass,
                    );
                    if let Some(op) = &mut operator {
                        let h = &mut op.handles[idx / 2];
                        h.moment += push * h.arms[idx % 2];
                    }
                    followers[idx].height
                } else {
                    e.motion(t + 1) * travel[idx]
                };
                span.work += load[0] * (end_height - height);
                if contact.released && !returning {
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
                    && (t <= e.on + attack_samples || (e.off..=e.off + return_samples).contains(&t))
                {
                    if let Some(out) = &mut backs {
                        floats(out, &[angle]);
                    }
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
                    if hinge.is_some() {
                        assert!(
                            hinges[idx].cleared,
                            "stroke {} failed to clear underside",
                            e.index
                        );
                    }
                    span.stroke = None;
                }
            } else if fall {
                if let Some(pawl) = hinge
                    && !hinges[idx].ready()
                    && hinges[idx].joint.angle > 0.
                {
                    pawl.advance(&mut hinges[idx].joint, 0., DT);
                }
                height = followers[idx].height;
                let h = operator.as_mut().map(|op| &mut op.handles[idx / 2]);
                let support = h.as_ref().map_or([0.; 2], |h| h.pivot.at(h.arms[idx % 2]));
                let push = follow(
                    &mut followers[idx],
                    support,
                    p[18],
                    stop.as_mut(),
                    idx,
                    0.,
                    follower_mass,
                );
                if let Some(h) = h {
                    h.moment += push * h.arms[idx % 2];
                }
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
                            span.motion.shapes().len() as f64,
                        ],
                    );
                    floats(&mut shapes, span.motion.coordinates()[0]);
                    floats(&mut shapes, span.motion.coordinates()[1]);
                }
                if tick > 768 {
                    launch[idx] = None;
                }
            }
            let damped = span.engage_pad(height, 0.5 * p[19], p[20], soft);
            let [mut normal, mut side] = span.step(ends, load, damped);
            if let Some(r) = &mut rail {
                r.apply(idx, span.near_force);
            }
            if let Some(tail) = tails.get_mut(idx) {
                if stretch {
                    tail.extra = tail.tension_increment(ends);
                }
                let [x, y] = tail.step(ends, [0.; 2], false);
                normal += x;
                side += y;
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
        if let Some(op) = &mut operator {
            // The whole row can move on the lower beam, including
            // unplayed keys and those past the close-up return window.
            if t % 800 == 799
                && let Some(trace) = &mut balance
            {
                for h in &op.handles {
                    floats(trace, &[h.pivot.angle]);
                }
            }
            op.advance(t, &mut rest);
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
        if let Some(r) = &mut rest {
            r.beam.advance(&mut grid);
        }
        if probes {
            assert!(foot);
            for (j, contact) in feet.iter().enumerate() {
                let u = contact.sample(grid.sheet.velocity());
                let [a, b] = ports[j];
                let row = &mut transfer[j];
                // The 60 Hz work meter cannot resolve phase at a string
                // fundamental. Keep both ports through the whole decay.
                if let (Some(i), Some(out)) = (pair, &mut pins)
                    && (i == j || i + 1 == j)
                {
                    floats(out, &[a, b, u[0], u[1]]);
                }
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
                for &i in grid.sheet.nodes() {
                    floats(&mut exchange, &[grid.sheet.velocity()[i]]);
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
        if let Some(rays) = &mut rays {
            rays.push(&grid.f);
        } else {
            let [direct, reflected] = observer
                .as_mut()
                .unwrap()
                .step(&grid.f)
                .expect("bench pressure");
            peak = peak.max(direct.abs()).max((direct + reflected).abs());
            floats(sound.as_mut().unwrap(), &[direct, reflected]);
        }
        if t % 800 == 799 {
            for &i in grid.sheet.nodes() {
                floats(&mut frames, &[(grid.integrated[i] / 800.).sqrt()]);
                grid.integrated[i] = 0.;
            }
        }
    }
    eprintln!("peak leaf bending stress estimate {peak_stress} Pa");
    if hinge.is_some() {
        eprintln!("return escapes={brushed}/{count}");
    }
    if stretch {
        eprintln!("peak speaking wire axial stress {peak_wire} Pa");
        assert!(peak_wire < proof);
    }
    if limit >= duration {
        assert_eq!(releases, count);
        if hinge.is_some() {
            assert_eq!(brushed, count);
        }
    }
    for trace in [backs.as_mut(), balance.as_mut(), pins.as_mut()]
        .into_iter()
        .flatten()
    {
        trace.flush().unwrap();
    }
    if let Some(rays) = rays {
        peak = rays.finish();
    }
    if let Some(mut f) = sound {
        f.flush().unwrap();
    }
    for f in [
        &mut frames,
        &mut log,
        &mut detail,
        &mut nodes,
        &mut air_frames,
        &mut exchange,
        &mut shapes,
        &mut cycles,
        &mut incident,
    ] {
        f.flush().unwrap();
    }
    if let Some(op) = &mut operator {
        op.trace.flush().unwrap();
        if let Some(b) = &mut op.backing {
            b.trace.flush().unwrap();
        }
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
        std::thread::scope(|scope| {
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
                scope,
            )
        })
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
            Span::new(wire, &p, grid.node(wire[0], wire[1])),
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
        wire.motion.coordinates_mut()[0][0] = amplitude * (mass / 2_f64).sqrt();
        assert!((wire.motion.extension([[0.; 2]; 2]) - expected).abs() < 1e-18);
        wire.motion.coordinates_mut()[1][0] = wire.motion.coordinates()[0][0];
        assert!((wire.motion.extension([[0.; 2]; 2]) - 2. * expected).abs() < 1e-18);
        // A sustained deflection must not grow under a restoring force.
        wire.extra = wire.tension_increment([0.; 2]);
        let initial = wire.energy([0.; 2]);
        for _ in 0..24000 {
            wire.extra = wire.tension_increment([0.; 2]);
            wire.step([0.; 2], [0.; 2], false);
            assert!(wire.energy([0.; 2]) <= initial * 1.001);
        }
        assert!(
            wire.energy([0.; 2]) < initial
                && wire.motion.coordinates()[0] == wire.motion.coordinates()[1]
        );
    }

    #[test]
    fn g1_free_flight_after_losing_support() {
        let mut jack = Follower {
            height: 0.006,
            speed: 0.,
        };
        let duration = 0.020;
        for _ in 0..(duration * RATE as f64) as usize {
            jack.advance([0.; 2], [0.007, 0.], 0., 0.004, FELT, DT);
        }
        let exact = 0.006 - 9.80665 * duration * duration / 2.;
        assert!((jack.height - exact).abs() < 9.81 * duration * DT);
        assert!((jack.speed + 9.80665 * duration).abs() < 1e-11);
        for _ in 0..2400 {
            jack.advance([0.; 2], [0.007, 0.], 0., 0.004, FELT, DT);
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
            follow(
                &mut jack,
                [drive[0], (drive[1] - drive[0]) / DT],
                0.007,
                None,
                0,
                0.,
                0.004,
            );
        }
        let mut uninterrupted = jack;
        assert!(jack.height > 0.);
        assert!(wire.engage_pad(jack.height, 0.00075, 0.25, true));
        assert!(wire.pad.coef.abs() < full.abs());
        for _ in 0..4800 {
            follow(&mut jack, [0.; 2], 0.007, None, 0, 0., 0.004);
            uninterrupted.advance([0.; 2], [0.007, 0.], 0., 0.004, FELT, DT);
            assert_eq!(jack.height.to_bits(), uninterrupted.height.to_bits());
        }
        assert!(jack.height.abs() < 1e-12 && jack.speed.abs() < 1e-12);
        assert!(wire.engage_pad(jack.height, 0.00075, 0.25, true));
        assert!((wire.pad.coef - full).abs() < 1e-12);
    }
    #[test]
    fn g1_affine_translation_roll_and_g3_reciprocity() {
        let (_, mut g, _) = fixture();
        let mut v = vec![0.; g.f.len()];
        for &k in g.sheet.nodes() {
            v[k] = 0.4 + g.h * (2. * (k % g.nx - 2) as f64 - 3. * (k / g.nx - 2) as f64);
        }
        for arm in [-0.012, 0.012] {
            let pt = g.sheet.footprint([0.128, 0.207], [arm, 0.]).unwrap();
            let [translation, roll] = pt.sample(&v);
            assert!((translation - (0.4 + 2. * 0.128 - 3. * 0.207)).abs() < 1e-12);
            assert!((roll - 2. * arm).abs() < 1e-12);
            g.f.fill(0.);
            pt.load(&mut g.f, [0.17, -0.035]);
            let power: f64 = v.iter().zip(&g.f).map(|(v, f)| v * f).sum();
            assert!((power - 0.17 * translation + 0.035 * roll).abs() < 1e-12);
            assert!((power - 0.17 * translation).abs() > 1e-4);
        }
    }
    #[test]
    fn g1_curved_strip_carries_rigid_tilt_and_g3_preserves_port_work() {
        let (_, mut g, _) = fixture();
        let mut path = [[0.; 8]; 3];
        for (w, p) in path
            .iter_mut()
            .zip([[0.1, 0.28], [0.18, 0.24], [0.30, 0.20]])
        {
            w[..2].copy_from_slice(&p);
        }
        let pts = stations(&path);
        let mut v = vec![0.; g.f.len()];
        for &i in g.sheet.nodes() {
            v[i] = 0.4 + g.h * (2. * (i % g.nx - 2) as f64 - 3. * (i / g.nx - 2) as f64);
        }
        let bent: Vec<_> = (0..g.f.len()).map(|i| (i as f64).sin()).collect();
        let mut s = 0.;
        for (i, &[x, y, ..]) in path.iter().enumerate() {
            if i > 0 {
                s += (x - path[i - 1][0]).hypot(y - path[i - 1][1]);
            }
            for arm in [-0.012, 0.012] {
                let pt = g.strip_port(&pts, s, [x, y], arm);
                let [translation, roll] = pt.sample(&v);
                assert!((translation - (0.4 + 2. * x - 3. * y)).abs() < 1e-12);
                assert!((roll - 2. * arm).abs() < 1e-12);
                let [z, r] = pt.sample(&bent);
                g.f.fill(0.);
                pt.load(&mut g.f, [0.17, -0.035]);
                let power: f64 = bent.iter().zip(&g.f).map(|(v, f)| v * f).sum();
                assert!((power - 0.17 * z + 0.035 * r).abs() < 1e-12);
            }
        }
    }
    #[test]
    fn g1_paired_roll_integrates_the_bonded_curvature() {
        let (_, g, _) = fixture();
        let d = BOND_PITCH;
        let pts: [_; 5] = std::array::from_fn(|i| [0.12 + i as f64 * d, 0.207]);
        let v: Vec<_> = (0..g.f.len()).map(|i| (i as f64).sin()).collect();
        let w = pts.map(|p| g.sheet.footprint(p, [0.; 2]).unwrap().sample(&v)[0]);
        let curvature = (w[1] - 2. * w[2] + w[3]) / d.powi(2);
        let arm = 0.01825;
        let roll = |s| g.strip_port(&pts, s, [0.12 + s, 0.207], arm).sample(&v)[1];
        // Two pins inside one bending interval, separated by less than one mesh pitch.
        let a = 1.78 * d;
        let b = a + 0.0055;
        assert!(curvature.abs() > 1.);
        assert!((roll(b) - roll(a) - arm * (b - a) * curvature).abs() < 1e-12);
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
                let pos = wire.position([0.; 2]);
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
                wire.step([0.; 2], c.force, false);
                let after = wire.position([0.; 2]);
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
    fn g0_damper_power_and_g1_ray() {
        let (mut wire, mut plate, _) = fixture();
        wire.motion.velocities_mut()[0][0] = 0.023;
        let before = wire.energy([0.; 2]);
        let (_, heat) = wire
            .pad
            .apply::<f64>(wire.motion.velocities_mut()[0], &mut [], 0.);
        assert!(heat > 0. && (wire.energy([0.; 2]) + heat - before).abs() < 1e-16);
        let p = [
            0.0175, 16500., 0.0135, 0.012, 0.112, 0.0036, 0.09, 448., 11.88e9, 0.078, 0.064, 0.372,
            0.0059, 0.006, 0.00038, 0.00125, 0.00042, 3.6e9, 0.007, 0.0015, 0.25, 0.001, 1.204,
            343., 1.81e-5,
        ];
        let mut receiver = bench_field(&plate, &p);
        let r = (0.29 - plate.h).hypot(0.38 - plate.h).hypot(1.05);
        let mut sum = 0.;
        let mut moment = 0.;
        for i in 0..250 {
            plate.f[plate.sheet.nodes()[0]] = if i == 0 { 1. } else { 0. };
            let [direct, reflected] = receiver.step(&plate.f).unwrap();
            sum += direct;
            moment += direct * i as f64;
            assert_eq!(reflected, 0.);
        }
        assert!((moment / sum * 343. * DT - r).abs() < 1e-12);
        assert!((sum * TAU * r - plate.h.powi(2) * 1.204).abs() < 1e-14);
    }
}
