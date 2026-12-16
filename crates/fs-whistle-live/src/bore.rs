//! Staggered finite-volume Webster bore + tapered 8 mm upstream pocket +
//! 5-pole Kirchhoff thermoviscous wall losses + 6 continuous-lift Lefebvre–Scavone
//! tone holes + Levine–Schwinger unflanged thin-walled open foot.

use crate::geometry::{Gas, Hole, WhistleGeometry, HOLES};
use std::f64::consts::{PI, TAU};

const POLES: usize = 5;

/// Positive-real 5-pole diffusive quadrature of `sqrt(s)` for Kirchhoff
/// thermoviscous wall boundary layers spanning 5 Hz .. 50 kHz.
struct Wall {
    rate: [f64; POLES],
    weight: [f64; POLES],
    sum: f64,
}

impl Wall {
    fn new(dt: f64) -> Self {
        let mut wall = Self {
            rate: [0.0; POLES],
            weight: [0.0; POLES],
            sum: 0.0,
        };
        let mut decade = 1.0;
        for j in 0..POLES {
            let pole = TAU * 5.0 * decade;
            let g = 1.0 / (1.0 + 0.5 * dt * pole);
            wall.rate[j] = dt * pole * g;
            wall.weight[j] = g * pole.sqrt() * 10.0_f64.ln() / PI;
            wall.sum += wall.weight[j];
            decade *= 10.0;
        }
        wall
    }
}

/// One staggered pressure node or flow edge with 5-pole wall memory.
struct Storage {
    y: f64,
    gain: f64,
    drag: f64,
    memories: [f64; POLES],
}

impl Storage {
    fn new(size: f64, factor: f64, wall: &Wall, dt: f64) -> Self {
        let scale = dt / (1.0 + 0.5 * dt * factor * wall.sum);
        Self {
            y: 0.0,
            gain: scale / size,
            drag: factor * scale,
            memories: [0.0; POLES],
        }
    }

    #[inline]
    fn loss(&self, wall: &Wall) -> f64 {
        let mut sum = 0.0;
        for i in 0..POLES {
            sum += wall.weight[i] * (self.memories[i] - self.y);
        }
        self.drag * sum
    }

    #[inline]
    fn advance(&mut self, dy: f64, wall: &Wall) {
        let mid = self.y + 0.5 * dy;
        for i in 0..POLES {
            self.memories[i] += wall.rate[i] * (mid - self.memories[i]);
        }
        self.y += dy;
    }
}

/// Solve `quad * q * |q| + linear * q = force` exactly for signed `q`.
#[inline]
pub(crate) fn solve_quadratic_flow(force: f64, linear: f64, quad: f64) -> f64 {
    if quad <= 0.0 {
        return force / linear;
    }
    let abs_f = force.abs();
    let disc = (linear * linear + 4.0 * quad * abs_f).sqrt();
    // Numerically stable form avoiding cancellation when `quad * abs_f << linear^2`.
    let mag = (2.0 * abs_f) / (linear + disc);
    force.signum() * mag
}

/// Low-ka compact radiation load (inertance in parallel with radiation resistance).
/// Matches `Im(Z/Zc) = end*k` and `Re(Z/Zc) = coeff * (k r)^2`.
pub(crate) struct RadiationRim {
    pub(crate) mass_step: f64,
    pub(crate) resistance: f64,
    pub(crate) flow: f64,
}

impl RadiationRim {
    pub(crate) fn new(radius: f64, end_correction: f64, coeff: f64, dt: f64) -> Self {
        let air = Gas::room();
        let area = PI * radius * radius;
        let ratio = end_correction / radius;
        Self {
            mass_step: dt * area / (air.density * end_correction),
            resistance: air.c() * air.density / area * (ratio * ratio) / coeff,
            flow: 0.0,
        }
    }
}

/// One drilled brass tone hole with exact Lefebvre–Scavone (2012) inner,
/// outer, curved-wall matching, and series mass corrections, plus continuous
/// finger lift/seal and sharp-edged vena-contracta orifice loss.
struct ToneHoleBranch {
    node: usize,
    fraction: f64,
    incoming: f64,
    pressure: f64,
    out: f64,
    mass: f64,
    neck: f64,
    compress: f64,
    finger_loss: f64,
    inner_drag: f64,
    rim: RadiationRim,
    impedance: f64,
}

impl ToneHoleBranch {
    fn new(
        h: Hole,
        air: Gas,
        dx: f64,
        dt: f64,
        corrected: bool,
        series: &mut [f64],
    ) -> Self {
        let (b, t, a) = (h.radius, h.chimney, h.bore);
        let area = PI * b * b;
        let position = h.x / dx;
        let node = (position.floor() as usize).clamp(1, series.len().saturating_sub(2));
        let frac = (position - node as f64).clamp(0.0, 1.0);
        let d = b / a;
        let d2 = d * d;
        let d3 = d2 * d;

        // Lefebvre & Scavone (2012) JASA 131(5), Eqs. 8, 11, 31, 34.
        let (matching, inner, end) = if corrected {
            let series_m = (-0.12 - 0.17 * (2.4 * t / b).tanh()) * b * d2;
            let correction = air.density * series_m / (PI * a * a);
            for (idx, weight) in [
                (node - 1, 0.5 * (1.0 - frac)),
                (node, 0.5),
                (node + 1, 0.5 * frac),
            ] {
                if idx < series.len() {
                    series[idx] += correction * weight;
                }
            }
            let tm = b * d * (1.0 + 0.207 * d3) / 8.0;
            let ti = b * (0.822
                + d * (-0.095 + d * (-1.566 + d * (2.138 + d * (-1.64 + d * 0.502)))));
            let tr = b * (0.822 - 0.47 * (b / (a + t)).powf(0.8));
            (tm, ti, tr)
        } else {
            (0.0, 0.0, 0.8216 * b)
        };

        let length = (t + matching).max(0.0002);
        // Thin-wall circular hole in a cylindrical tube radiates closer to an
        // unflanged-to-semi-baffled monopole (`coeff = 0.35`, intermediate between
        // 0.25 free-end and 0.50 infinite baffle).
        let rim = RadiationRim::new(b, end, 0.38, dt);
        let impedance = rim.resistance / (1.0 + 0.5 * rim.mass_step * rim.resistance);
        let mass = dt * area / (air.density * (0.5 * length + inner));

        Self {
            node,
            fraction: frac,
            incoming: 0.0,
            pressure: 0.0,
            out: 0.0,
            mass,
            neck: air.density * 0.5 * length / (dt * area),
            compress: dt * air.bulk / (area * length),
            // Sharp-edged drilled brass hole vena-contracta loss (1/C_vc^2 = 2.69).
            finger_loss: 0.5 * 2.69 * air.density / (area * area),
            inner_drag: 8.0 * air.nu * air.density * length / (b * b * area),
            rim,
            impedance,
        }
    }

    #[inline]
    fn step(&mut self, p_bore: f64, lift: f64) {
        // Unconditionally A-stable simultaneous 2x2 trapezoidal solve of the T-cell
        // (inner bore->chimney inertance + ultra-thin 0.30 mm chimney compliance +
        // outer aperture vena-contracta orifice loss + parallel-RL radiation load).
        //
        // Inner branch (midpoint):
        //   (2*L_in/dt + R_in) * q_in_mid = (2*L_in/dt)*q_in_old + p_bore - p_mid
        //   => q_in_mid = q_in_0 - p_mid / z_in
        let two_l_in = 2.0 / self.mass;
        let z_in = two_l_in + self.inner_drag;
        let q_in_0 = (two_l_in * self.incoming + p_bore) / z_in;

        // Cavity compliance (midpoint):
        //   p_mid = p_old + 0.5*compress*(q_in_mid - q_out_mid)
        // Substitute q_in_mid to get the exact Thévenin equivalent seen by the outer aperture:
        //   p_mid = p_th - z_th * q_out_mid
        let half_c = 0.5 * self.compress;
        let alpha = 1.0 / (1.0 + half_c / z_in);
        let p_th = alpha * (self.pressure + half_c * q_in_0);
        let z_th = alpha * half_c;

        let q_out_mid = if lift > 1e-4 {
            let force = 2.0 * self.neck * self.out + p_th + self.impedance * self.rim.flow;
            let mean = solve_quadratic_flow(
                force,
                2.0 * self.neck + z_th + self.impedance,
                self.finger_loss / (lift * lift),
            );
            self.rim.flow += self.rim.mass_step * self.impedance * (mean - self.rim.flow);
            self.out = 2.0 * mean - self.out;
            mean
        } else {
            self.out = 0.0;
            self.rim.flow = 0.0;
            0.0
        };

        let p_mid = p_th - z_th * q_out_mid;
        let q_in_mid = q_in_0 - p_mid / z_in;
        self.incoming = 2.0 * q_in_mid - self.incoming;
        self.pressure += self.compress * (q_in_mid - q_out_mid);
    }
}

/// Tapered `8 mm` dead-end upstream pocket under the flue channel (`2` cells, CFL = 0.34).
const POCKET_CELLS: usize = 2;

struct UpstreamPocket {
    nodes: [Storage; POCKET_CELLS],
    edges: [Storage; POCKET_CELLS],
    enabled: bool,
}

impl UpstreamPocket {
    fn new(geom: &WhistleGeometry, dt: f64, room_air: bool, wall: &Wall, enabled: bool) -> Self {
        let len = geom.pocket_length + 0.5 * geom.window_length; // 10.65 mm total to window center
        let dx = len / POCKET_CELLS as f64;
        let air = geom.medium(0.0, room_air);

        let nodes = std::array::from_fn(|i| {
            // Integrate average cross-sectional area across cell `i` via 4-point midpoint quadrature.
            let mut area_sum = 0.0;
            for k in 0..4 {
                let x = -((i as f64 + (k as f64 + 0.5) * 0.25) * dx);
                area_sum += geom.bore_area(x, true);
            }
            let area = (0.25 * area_sum).max(2.5e-5);
            let r = (area / PI).sqrt();
            let viscous = 2.0 * air.nu.sqrt() / r;
            let thermal = viscous * (air.gamma - 1.0) / air.prandtl.sqrt();
            Storage::new(area * dx / air.bulk, thermal, wall, dt)
        });
        let edges = std::array::from_fn(|i| {
            let x = -((i as f64 + 0.25) * dx);
            let area = geom.bore_area(x, true).max(3.5e-5);
            let r = (area / PI).sqrt();
            let viscous = 2.0 * air.nu.sqrt() / r;
            Storage::new(air.density * dx / area, viscous, wall, dt)
        });
        Self { nodes, edges, enabled }
    }

    /// Advance the pocket given the pressure at window node `0`; returns flow
    /// drawn FROM window node `0` into the pocket (`> 0` flows toward `-x`).
    #[inline]
    fn step(&mut self, p_mouth_bore: f64, wall: &Wall) -> f64 {
        if !self.enabled {
            return 0.0;
        }
        // Edge 0 connects window node (p_mouth_bore) to pocket node 0.
        let mut p_up = p_mouth_bore;
        for i in 0..POCKET_CELLS {
            let dp = p_up - self.nodes[i].y;
            let dq = self.edges[i].gain * dp + self.edges[i].loss(wall);
            self.edges[i].advance(dq, wall);
            p_up = self.nodes[i].y;
        }
        // Closed back wall at node POCKET_CELLS - 1 (q_back = 0).
        for i in 0..POCKET_CELLS {
            let q_in = self.edges[i].y;
            let q_out = if i + 1 < POCKET_CELLS {
                self.edges[i + 1].y
            } else {
                0.0
            };
            let dp = self.nodes[i].gain * (q_in - q_out) + self.nodes[i].loss(wall);
            self.nodes[i].advance(dp, wall);
        }
        self.edges[0].y
    }
}

/// Main finite-volume acoustic air column from window (`node 0`) to open foot (`node CELLS`).
pub(crate) struct BoreColumn {
    nodes: Vec<Storage>,
    edges: Vec<Storage>,
    shunt: Vec<f64>,
    branches: [ToneHoleBranch; HOLES],
    pocket: UpstreamPocket,
    wall: Wall,
    foot: RadiationRim,
    pub foot_flow: f64,
    pub mouth_area: f64,
}

impl BoreColumn {
    pub fn new(
        geom: &WhistleGeometry,
        cells: usize,
        dt: f64,
        corrected_holes: bool,
        room_air: bool,
        exact_mouth_geom: bool,
    ) -> Self {
        let dx = geom.length / cells as f64;
        let wall = Wall::new(dt);

        // Pre-compute cell cross-sectional areas and series hole mass corrections.
        let mut edge_inertance = vec![0.0; cells];
        let mut edge_viscous = vec![0.0; cells];
        for i in 0..cells {
            let xm = (i as f64 + 0.5) * dx;
            let area = geom.bore_area(xm, exact_mouth_geom);
            let r = (area / PI).sqrt();
            let air = geom.medium(xm, room_air);
            edge_inertance[i] = air.density * dx / area;
            edge_viscous[i] = 2.0 * air.nu.sqrt() / r;
        }

        let branches = std::array::from_fn(|j| {
            let h = geom.holes[j];
            let air = geom.medium(h.x, room_air);
            ToneHoleBranch::new(h, air, dx, dt, corrected_holes, &mut edge_inertance)
        });

        let mut nodes = Vec::with_capacity(cells + 1);
        for i in 0..=cells {
            let x = i as f64 * dx;
            let area = geom.bore_area(x, exact_mouth_geom);
            let r = (area / PI).sqrt();
            let air = geom.medium(x, room_air);
            // Half-cell volume at the two boundaries (node 0 at window, node `cells` at foot).
            let span = if i == 0 || i == cells { 0.5 * dx } else { dx };
            let compliance = area * span / air.bulk;
            let viscous = 2.0 * air.nu.sqrt() / r;
            let thermal = viscous * (air.gamma - 1.0) / air.prandtl.sqrt();
            nodes.push(Storage::new(compliance, thermal, &wall, dt));
        }

        let mut edges = Vec::with_capacity(cells);
        for i in 0..cells {
            edges.push(Storage::new(edge_inertance[i], edge_viscous[i], &wall, dt));
        }

        // Unflanged thin-walled open foot end (Levine & Schwinger 1948: delta = 0.6133 a, coeff = 0.25).
        let foot_end = 0.6133 * geom.bore_radius;
        let foot = RadiationRim::new(geom.bore_radius, foot_end, 0.25, dt);
        let pocket = UpstreamPocket::new(geom, dt, room_air, &wall, exact_mouth_geom);
        let mouth_area = geom.bore_area(0.0, exact_mouth_geom);

        Self {
            nodes,
            edges,
            shunt: vec![0.0; cells + 1],
            branches,
            pocket,
            wall,
            foot,
            foot_flow: 0.0,
            mouth_area,
        }
    }

    /// Advance the bore by one sub-step (`dt = 1/192_000 s`), calling `mouth_solve(p_free, z_bore)`
    /// to obtain the outward mouth volume flow `q_mouth` (`> 0` leaving bore through window).
    /// Returns the updated bore pressure `p_0` right beneath the window.
    #[inline]
    pub fn step<F>(&mut self, lifts: &[f64; HOLES], mut mouth_solve: F) -> f64
    where
        F: FnMut(f64, f64) -> f64,
    {
        let n = self.edges.len();
        // 1. Advance interior axial volume flows using current pressures.
        for i in 0..n {
            let dp = self.nodes[i].y - self.nodes[i + 1].y;
            let dq = self.edges[i].gain * dp + self.edges[i].loss(&self.wall);
            self.edges[i].advance(dq, &self.wall);
        }

        // 2. Advance all 6 tone-hole branches and accumulate shunt flows onto adjacent nodes.
        self.shunt.fill(0.0);
        for (j, branch) in self.branches.iter_mut().enumerate() {
            let p_interp = (1.0 - branch.fraction) * self.nodes[branch.node].y
                + branch.fraction * self.nodes[branch.node + 1].y;
            branch.step(p_interp, lifts[j]);
            self.shunt[branch.node] += (1.0 - branch.fraction) * branch.incoming;
            self.shunt[branch.node + 1] += branch.fraction * branch.incoming;
        }

        // 3. Advance the 8 mm upstream pocket connected at node 0.
        let q_pocket = self.pocket.step(self.nodes[0].y, &self.wall);

        // 4. Advance open-foot radiation boundary at node `n`.
        let foot_imp = self.foot.resistance / (1.0 + 0.5 * self.foot.mass_step * self.foot.resistance);
        let p_foot_prev = self.nodes[n].y;
        let q_foot_in = self.edges[n - 1].y - self.shunt[n];
        let dp_foot_free = self.nodes[n].gain * q_foot_in + self.nodes[n].loss(&self.wall);
        // Solve implicit coupling between node `n` pressure and parallel-RL foot load:
        //   p_n_new = p_foot_prev + dp_foot_free - gain_n * q_foot
        //   p_n_new = foot_imp * (q_foot - rim.flow)  =>  q_foot = rim.flow + p_n_new / foot_imp
        let denom = 1.0 + self.nodes[n].gain / foot_imp;
        let p_n_new = (p_foot_prev + dp_foot_free - self.nodes[n].gain * self.foot.flow) / denom;
        let q_foot = self.foot.flow + p_n_new / foot_imp;
        self.foot.flow += self.foot.mass_step * foot_imp * (q_foot - self.foot.flow);
        self.foot_flow = q_foot;
        self.nodes[n].advance(p_n_new - p_foot_prev, &self.wall);

        // 5. Advance interior pressure nodes `1..n`.
        for i in 1..n {
            let q_net = self.edges[i - 1].y - self.edges[i].y - self.shunt[i];
            let dp = self.nodes[i].gain * q_net + self.nodes[i].loss(&self.wall);
            self.nodes[i].advance(dp, &self.wall);
        }

        // 6. Couple node 0 (under window) implicitly at the midpoint with the flue-labium solver.
        //    p0_mid = p0_prev + 0.5 * (dp0_free - z0 * q_mouth_mid)
        let q_down = self.edges[0].y + q_pocket + self.shunt[0];
        let dp0_free = -self.nodes[0].gain * q_down + self.nodes[0].loss(&self.wall);
        let z0 = self.nodes[0].gain;
        let p0_mid_free = self.nodes[0].y + 0.5 * dp0_free;
        let q_mouth_mid = mouth_solve(p0_mid_free, 0.5 * z0);
        let dp0 = dp0_free - z0 * q_mouth_mid;
        self.nodes[0].advance(dp0, &self.wall);
        self.nodes[0].y
    }

    #[inline]
    pub fn pressure(&self, index: usize) -> f64 {
        self.nodes[index].y
    }

    #[inline]
    pub fn velocity(&self, index: usize) -> f64 {
        let q = if index < self.edges.len() {
            self.edges[index].y
        } else {
            self.foot_flow
        };
        q / self.mouth_area
    }

    #[inline]
    pub fn hole_flow(&self, hole: usize) -> f64 {
        self.branches[hole].out
    }
}
