//! Thermoviscous lines that carry waves of finite height, joined by ports
//! whose area can change while the gas is moving through them.
//!
//! An exhaust system with a bypass flap, a pneumatic diverter and a
//! manifold whose runner is switched in are the same situation: several
//! ducts of varying section, some of them reached only through a port that
//! slides open, with pressures high enough for a compression to overtake
//! the rarefaction ahead of it.
//!
//! Pressure lives on nodes and volume flow on the edges between them, half
//! a step apart. Each node stores the volume that has been pressed into it.
//! The isentropic law of that stored volume is the only nonlinear term:
//!
//! `p = P0 ((1 - s)^-gamma - 1)`, `s` = volume pressed in / node volume.
//!
//! In coordinates that move with the gas this law is exact, so a wave
//! travelling either way steepens with the full coefficient
//! `(gamma + 1) / 2`. Areas stay where they were drawn: the drift of the
//! gas past the wall within one cycle is left out, as is mean convection.
//! A quadratic bulk viscosity (von Neumann and Richtmyer, 1950,
//! doi:10.1063/1.1699639) spreads a formed shock over about two cells and
//! is second order in the cell size everywhere else.

use super::{GasMedium, WALL_POLES, WallQuadrature};
use std::f64::consts::PI;

/// A duct of circular section, linear between its stations.
#[derive(Clone, Debug)]
pub struct LineSpec {
    /// `[axial position, radius]` in metres. Two stations at one position
    /// are a step in radius.
    pub stations_m: Vec<[f64; 2]>,
    /// Gas at the first and the last station.
    pub gas: [GasMedium; 2],
}

impl LineSpec {
    /// Distance between the first and the last station `[m]`.
    #[must_use]
    pub fn length_m(&self) -> f64 {
        match (self.stations_m.first(), self.stations_m.last()) {
            (Some(a), Some(b)) => b[0] - a[0],
            _ => 0.0,
        }
    }

    // Station pairs are searched from the left, so a step belongs to the
    // side the sample lies on. Samples never fall on a station exactly.
    fn radius(&self, x: f64) -> f64 {
        for pair in self.stations_m.windows(2) {
            let ([x0, r0], [x1, r1]) = (pair[0], pair[1]);
            if x <= x1 && x1 > x0 {
                return r0 + (r1 - r0) * ((x - x0) / (x1 - x0)).clamp(0.0, 1.0);
            }
        }
        self.stations_m.last().map_or(0.0, |s| s[1])
    }
}

/// One passage between two nodes. Its area is a control.
#[derive(Clone, Copy, Debug)]
pub struct PortSpec {
    /// Node the positive flow leaves.
    pub from: usize,
    /// Node the positive flow enters.
    pub to: usize,
    /// Length of the passage `[m]`.
    pub length_m: f64,
    /// Area when fully open `[m^2]`.
    pub area_m2: f64,
    /// Area of the ducts on either side `[m^2]`, for the expansion loss.
    pub duct_area_m2: f64,
    /// Contraction of the jet behind a sharp edge, `(0, 1]`.
    pub contraction: f64,
}

struct Port {
    spec: PortSpec,
    density: f64,
    // Pressure impulse of the gas in the passage. Its flow follows from
    // the present inertance, so a closing port brings its gas to rest.
    impulse: f64,
    flow: f64,
    area: f64,
}

impl Port {
    fn is_open(&self) -> bool {
        self.area >= 1.0e-4 * self.spec.area_m2
    }

    fn step(&mut self, drop: f64, dt: f64) {
        let a = self.area;
        if !self.is_open() {
            self.impulse = 0.0;
            self.flow = 0.0;
            return;
        }
        // End corrections of a hole in a thick partition grow as it closes.
        let r = (a / PI).sqrt();
        let open = (a / self.spec.duct_area_m2).min(1.0);
        let length = self.spec.length_m + 1.7 * r * (1.0 - open.sqrt());
        let inertance = self.density * length / a;
        // Borda-Carnot: the jet of the contracted section mixes out over
        // the duct. The contraction disappears with the edge.
        let jet = a * (self.spec.contraction + (1.0 - self.spec.contraction) * open);
        let expansion = (1.0 / jet - 1.0 / self.spec.duct_area_m2).max(0.0);
        let loss = 0.5 * self.density * expansion * expansion;
        self.flow = super::solve_quadratic_flow(self.impulse + dt * drop, inertance, dt * loss);
        self.impulse = inertance * self.flow;
    }
}

struct Outlet {
    node: usize,
    load: super::open_end::OpenEnd,
    flow: f64,
    wave: f64,
}

/// Motion of a wall that sweeps volume from many nodes at once.
#[derive(Clone, Debug)]
pub struct WallMode {
    /// Natural frequency `[Hz]`.
    pub frequency_hz: f64,
    /// Inverse quality factor.
    pub loss: f64,
    /// Modal mass `[kg]` of the shape below.
    pub mass_kg: f64,
    /// Volume swept per unit modal displacement at each node `[m^2]`.
    pub swept_m2: Vec<(usize, f64)>,
}

struct Wall {
    mode: WallMode,
    x: f64,
    v: f64,
}

// An axial degree of freedom. The cells share the strain, so the grid
// needs neither a changing number of cells nor resampling of wave fronts.
struct Extension {
    nodes: std::ops::Range<usize>,
    length_m: f64,
    added_m: f64,
    area_per_edge: f64,
}

/// Several lines and the ports between them.
pub struct LineNetwork {
    dt: f64,
    wall: WallQuadrature,
    // Stored volume times bulk modulus over node volume: the pressure a
    // linear gas would have.
    y: Vec<f64>,
    p: Vec<f64>,
    q: Vec<f64>,
    node_gain: Vec<f64>,
    node_drag: Vec<f64>,
    edge_gain: Vec<f64>,
    edge_drag: Vec<f64>,
    node_memory: [Vec<f64>; WALL_POLES],
    edge_memory: [Vec<f64>; WALL_POLES],
    // Second and third coefficients of the isentropic law.
    curve: Vec<[f64; 2]>,
    // Density over squared section for the shock viscosity.
    shock: Vec<f64>,
    inflow: Vec<f64>,
    ports: Vec<Port>,
    outlets: Vec<Outlet>,
    walls: Vec<Wall>,
    extensions: Vec<Extension>,
    ranges: Vec<std::ops::Range<usize>>,
    // Original cell spacing [m] of each line. A chamber has no axis.
    spacing: Vec<f64>,
    volumes: Vec<f64>,
    density: Vec<f64>,
    finite: bool,
    asleep: Vec<bool>,
    // The awake lines, neighbours joined: what a step has to visit.
    spans: Vec<std::ops::Range<usize>>,
}

impl LineNetwork {
    /// An empty network on a fixed time step `[s]`.
    #[must_use]
    pub fn new(dt: f64) -> Self {
        Self {
            dt,
            wall: WallQuadrature::fitted(dt),
            y: Vec::new(),
            p: Vec::new(),
            q: Vec::new(),
            node_gain: Vec::new(),
            node_drag: Vec::new(),
            edge_gain: Vec::new(),
            edge_drag: Vec::new(),
            node_memory: std::array::from_fn(|_| Vec::new()),
            edge_memory: std::array::from_fn(|_| Vec::new()),
            curve: Vec::new(),
            shock: Vec::new(),
            inflow: Vec::new(),
            ports: Vec::new(),
            outlets: Vec::new(),
            walls: Vec::new(),
            extensions: Vec::new(),
            ranges: Vec::new(),
            spacing: Vec::new(),
            volumes: Vec::new(),
            density: Vec::new(),
            finite: true,
            asleep: Vec::new(),
            spans: Vec::new(),
        }
    }

    /// Replace the isentropic law by its tangent at rest, for comparison.
    pub fn set_finite_amplitude(&mut self, on: bool) {
        self.finite = on;
    }

    /// Add a line and return its nodes. `headroom` is the ratio of the cell
    /// length to the distance sound travels in one step at rest. It must
    /// leave room for the faster crest of a tall wave.
    ///
    /// # Errors
    /// Refuses a line shorter than two cells, or a station or gas that is
    /// not positive and finite.
    pub fn add_line(
        &mut self,
        spec: &LineSpec,
        headroom: f64,
    ) -> Result<std::ops::Range<usize>, &'static str> {
        let good = |x: f64| x.is_finite() && x > 0.0;
        if spec.stations_m.len() < 2
            || !spec
                .stations_m
                .iter()
                .all(|s| s[0].is_finite() && good(s[1]))
            || !spec.stations_m.windows(2).all(|w| w[1][0] >= w[0][0])
            || !spec.gas.iter().all(|g| {
                good(g.density)
                    && good(g.bulk_modulus)
                    && good(g.prandtl)
                    && g.gamma > 1.0
                    && g.kinematic_viscosity >= 0.0
            })
            || !(headroom.is_finite() && headroom >= 1.0)
        {
            return Err("invalid line");
        }
        let length = spec.length_m();
        let c = spec.gas[0].sound_speed().max(spec.gas[1].sound_speed());
        let cells = (length / (headroom * c * self.dt)).floor();
        if !(cells >= 2.0) {
            return Err("line is shorter than two cells");
        }
        let n = cells as usize;
        let dx = length / cells;
        let x0 = spec.stations_m[0][0];
        const FINE: usize = 32;
        let h = dx / FINE as f64;
        let start = self.y.len();
        for i in 0..=n {
            let gas = GasMedium::lerp(spec.gas[0], spec.gas[1], i as f64 / cells);
            let (mut volume, mut perimeter) = (0.0, 0.0);
            for k in 0..FINE {
                let s = (i as f64 - 0.5) * dx + (k as f64 + 0.5) * h;
                if s > 0.0 && s < length {
                    let r = spec.radius(x0 + s);
                    volume += PI * r * r * h;
                    perimeter += 2.0 * PI * r * h;
                }
            }
            let thermal = gas.kinematic_viscosity.sqrt() * (gas.gamma - 1.0) / gas.prandtl.sqrt()
                * perimeter
                / volume;
            let area = volume / if i == 0 || i == n { 0.5 * dx } else { dx };
            self.push_node(volume, thermal, gas, area);
            if i < n {
                let gas = GasMedium::lerp(spec.gas[0], spec.gas[1], (i as f64 + 0.5) / cells);
                let (mut inverse, mut drag) = (0.0, 0.0);
                for k in 0..FINE {
                    let r = spec.radius(x0 + i as f64 * dx + (k as f64 + 0.5) * h);
                    let w = h / (PI * r * r);
                    inverse += w;
                    drag += w * 2.0 / r;
                }
                let viscous = gas.kinematic_viscosity.sqrt() * drag / inverse;
                self.push_edge(gas.density * inverse, viscous);
            } else {
                self.push_edge(f64::INFINITY, 0.0);
            }
        }
        let range = start..self.y.len();
        self.push_range(range.clone(), dx);
        Ok(range)
    }

    fn push_range(&mut self, range: std::ops::Range<usize>, dx: f64) {
        self.ranges.push(range);
        self.spacing.push(dx);
        self.asleep.push(false);
        // Room for every line on its own, so that no step allocates.
        self.spans.reserve(self.ranges.len());
        self.join_spans();
    }

    fn join_spans(&mut self) {
        self.spans.clear();
        for (range, &asleep) in self.ranges.iter().zip(&self.asleep) {
            if asleep {
                continue;
            }
            match self.spans.last_mut() {
                Some(last) if last.end == range.start => last.end = range.end,
                _ => self.spans.push(range.clone()),
            }
        }
    }

    fn wake(&mut self, node: usize) {
        let line = self.ranges.partition_point(|r| r.end <= node);
        if self.asleep[line] {
            self.asleep[line] = false;
            self.join_spans();
        }
    }

    /// Lay to rest every line that nothing reaches and that has fallen
    /// silent: its ports shut, no opening to the outside, no moving wall
    /// beside it, and no wave in it above `quiet_pa`, whether it stands in
    /// pressure or in flow at this moment. The steady pressure that was shut
    /// in stays. A step passes over such a line until a port opens on it,
    /// gas is injected or a pressure is held there. Meant to be called now
    /// and then, not at every step.
    pub fn settle(&mut self, quiet_pa: f64) {
        for line in 0..self.ranges.len() {
            let range = self.ranges[line].clone();
            let reached = self.ports.iter().any(|p| {
                p.is_open() && (range.contains(&p.spec.from) || range.contains(&p.spec.to))
            }) || self.outlets.iter().any(|o| range.contains(&o.node))
                || self
                    .extensions
                    .iter()
                    .any(|e| range.contains(&e.nodes.start))
                || self
                    .walls
                    .iter()
                    .any(|w| w.mode.swept_m2.iter().any(|(i, _)| range.contains(i)));
            if self.asleep[line] || reached {
                continue;
            }
            let held = self.y[range.clone()].iter().sum::<f64>() / range.len() as f64;
            let limit = quiet_pa * quiet_pa;
            // The flow is weighed as the pressure of a wave that carries it.
            if range.clone().any(|i| {
                (self.y[i] - held).powi(2) > limit
                    || self.q[i] * self.q[i] * self.node_gain[i] > limit * self.edge_gain[i]
            }) {
                continue;
            }
            for i in range.clone() {
                let [a, b] = if self.finite { self.curve[i] } else { [0.0; 2] };
                self.p[i] = held * (1.0 + held * (a + b * held));
            }
            for v in [&mut self.q, &mut self.inflow]
                .into_iter()
                .chain(&mut self.edge_memory)
            {
                v[range.clone()].fill(0.0);
            }
            for v in std::iter::once(&mut self.y).chain(&mut self.node_memory) {
                v[range.clone()].fill(held);
            }
            self.asleep[line] = true;
        }
        self.join_spans();
    }

    /// Nodes that a step visits at present.
    #[must_use]
    pub fn awake_nodes(&self) -> usize {
        self.spans.iter().map(ExactSizeIterator::len).sum()
    }

    /// Add one compact volume and return its node.
    pub fn add_chamber(&mut self, volume_m3: f64, wall_area_m2: f64, gas: GasMedium) -> usize {
        let thermal = gas.kinematic_viscosity.sqrt() * (gas.gamma - 1.0) / gas.prandtl.sqrt()
            * wall_area_m2
            / volume_m3;
        self.push_node(volume_m3, thermal, gas, volume_m3.powf(2.0 / 3.0));
        self.push_edge(f64::INFINITY, 0.0);
        let node = self.y.len() - 1;
        self.push_range(node..node + 1, 0.0);
        node
    }

    fn push_node(&mut self, volume: f64, thermal: f64, gas: GasMedium, area: f64) {
        let scale = self.dt / (1.0 + 0.5 * self.dt * thermal * self.wall.sum);
        self.y.push(0.0);
        self.p.push(0.0);
        self.inflow.push(0.0);
        self.node_gain.push(scale * gas.bulk_modulus / volume);
        self.node_drag.push(thermal * scale);
        let b = gas.bulk_modulus;
        self.curve.push([
            0.5 * (gas.gamma + 1.0) / b,
            (gas.gamma + 1.0) * (gas.gamma + 2.0) / (6.0 * b * b),
        ]);
        self.shock.push(2.0 * gas.density / (area * area));
        self.volumes.push(volume);
        self.density.push(gas.density);
        for m in &mut self.node_memory {
            m.push(0.0);
        }
    }

    fn push_edge(&mut self, inertance: f64, viscous: f64) {
        let scale = self.dt / (1.0 + 0.5 * self.dt * viscous * self.wall.sum);
        self.q.push(0.0);
        self.edge_gain.push(scale / inertance);
        self.edge_drag.push(if inertance.is_finite() {
            viscous * scale
        } else {
            0.0
        });
        for m in &mut self.edge_memory {
            m.push(0.0);
        }
    }

    /// Join two nodes. The gas in the passage has inertia here and no volume:
    /// give each node its half with [`Self::enlarge`], once where several
    /// ports share a cavity. With it, a port one cell long that stands open
    /// between two lines continues them. Without it, a passage that short
    /// answers faster than the step can follow and the pressures run away.
    ///
    /// # Errors
    /// Refuses unknown nodes and dimensions that are not positive.
    pub fn add_port(&mut self, spec: PortSpec) -> Result<usize, &'static str> {
        let good = |x: f64| x.is_finite() && x > 0.0;
        if spec.from >= self.y.len()
            || spec.to >= self.y.len()
            || spec.from == spec.to
            || ![
                spec.length_m,
                spec.area_m2,
                spec.duct_area_m2,
                spec.contraction,
            ]
            .into_iter()
            .all(good)
            || spec.contraction > 1.0
        {
            return Err("invalid port");
        }
        let density = 0.5 * (self.density[spec.from] + self.density[spec.to]);
        self.ports.push(Port {
            spec,
            density,
            impulse: 0.0,
            flow: 0.0,
            area: spec.area_m2,
        });
        Ok(self.ports.len() - 1)
    }

    /// Enlarge a node by the volume of a cavity that opens into it.
    pub fn enlarge(&mut self, node: usize, volume_m3: f64) {
        let old = self.volumes[node];
        let new = old + volume_m3;
        self.node_gain[node] *= old / new;
        self.node_drag[node] *= old / new;
        self.volumes[node] = new;
    }

    /// A section of circular pipe that can change length, as in a
    /// telescoping intake, an expansion joint or a pneumatic strut.
    /// Supply *interior* nodes, including both ends of the moving section.
    /// Their original spacing sets its minimum length. Attach after assembly,
    /// before applying any pressure. The initial extension [m] fills with
    /// gas at rest. Do not enlarge the attached nodes afterwards.
    ///
    /// # Errors
    /// Rejects overlaps, tapers, discontinuities and nonphysical lengths.
    pub fn add_extension(
        &mut self,
        nodes: std::ops::Range<usize>,
        initial_m: f64,
    ) -> Result<usize, &'static str> {
        if nodes.len() < 2 {
            return Err("an extension needs at least one edge");
        }
        let line = self
            .ranges
            .iter()
            .position(|r| r.start < nodes.start && nodes.end < r.end)
            .ok_or("extension must lie inside a single line")?;
        let length_m = (nodes.len() - 1) as f64 * self.spacing[line];
        if !(initial_m >= 0.0 && (length_m + initial_m).is_finite())
            || self
                .extensions
                .iter()
                .any(|e| nodes.start < e.nodes.end && e.nodes.start < nodes.end)
        {
            return Err("invalid moving section");
        }
        let v = self.volumes[nodes.start];
        let area_per_edge = v / length_m;
        if !(area_per_edge > 0.0 && area_per_edge.is_finite())
            || self.volumes[nodes.clone()]
                .iter()
                .any(|u| (u - v).abs() > 1e-9 * v)
        {
            return Err("an extension needs a uniform section");
        }
        self.wake(nodes.start);
        let id = self.extensions.len();
        self.extensions.push(Extension {
            nodes,
            length_m,
            added_m: 0.0,
            area_per_edge,
        });
        self.resize_section(id, initial_m, false);
        Ok(id)
    }

    /// Change the extension [m] once between `begin` and `finish` and
    /// return the conjugate force [N] exerted by the gas, positive out.
    /// An increase in length only lowers the Courant number. As elsewhere
    /// in this line, we neglect convection (slow wall, small gas drift).
    ///
    /// # Errors
    /// Rejects unknown sections, negative and non-finite extensions.
    pub fn extend(&mut self, id: usize, added_m: f64) -> Result<f64, &'static str> {
        let e = self.extensions.get(id).ok_or("unknown extension")?;
        if !(added_m >= 0.0 && (e.length_m + added_m).is_finite()) {
            return Err("invalid extension");
        }
        let p = &self.p[e.nodes.clone()];
        let n = p.len() - 1;
        let force = e.area_per_edge * (0.5 * (p[0] + p[n]) + p[1..n].iter().sum::<f64>());
        self.resize_section(id, added_m, true);
        Ok(force)
    }

    fn resize_section(&mut self, id: usize, added_m: f64, moving: bool) {
        let e = &mut self.extensions[id];
        if e.added_m == added_m {
            return;
        }
        // I dq/dt + q dI/dt = pressure drop. Preserve I q and V y
        // when changing the metric, before adding the swept volume.
        // Resistance/inertance and perimeter/area are unchanged.
        let (old, new) = (e.length_m + e.added_m, e.length_m + added_m);
        let scale = old / new;
        let half = (old + e.length_m) / (new + e.length_m);
        let sweep = if moving {
            e.area_per_edge * (added_m - e.added_m) / self.dt
        } else {
            0.0
        };
        let (a, b) = (e.nodes.start, e.nodes.end - 1);
        for v in [&mut self.q, &mut self.edge_gain] {
            for x in &mut v[a..b] {
                *x *= scale;
            }
        }
        // Each end node owns half of one moving cell and half of a
        // stationary one. The same trapezoid weights occur in the force.
        for v in [&mut self.y, &mut self.node_gain] {
            v[a] *= half;
            v[b] *= half;
            for x in &mut v[a + 1..b] {
                *x *= scale;
            }
        }
        let dv = e.area_per_edge * (added_m - e.added_m);
        for (v, d) in [(&mut self.volumes, dv), (&mut self.inflow, -sweep)] {
            v[a] += 0.5 * d;
            v[b] += 0.5 * d;
            for x in &mut v[a + 1..b] {
                *x += d;
            }
        }
        e.added_m = added_m;
    }

    /// Let a node radiate through an unflanged circular opening.
    pub fn add_open_end(&mut self, node: usize, radius_m: f64, exterior: GasMedium) -> usize {
        self.outlets.push(Outlet {
            node,
            load: super::open_end::OpenEnd::new(radius_m, exterior, self.dt),
            flow: 0.0,
            wave: 0.0,
        });
        self.outlets.len() - 1
    }

    /// Let a wall mode exchange work with the gas beside it.
    pub fn add_wall_mode(&mut self, mode: WallMode) {
        self.walls.push(Wall {
            mode,
            x: 0.0,
            v: 0.0,
        });
    }

    /// Present open area of a port `[m^2]`.
    pub fn set_port_area(&mut self, port: usize, area_m2: f64) {
        let p = &mut self.ports[port];
        p.area = area_m2.clamp(0.0, p.spec.area_m2);
        if p.is_open() {
            let (from, to) = (p.spec.from, p.spec.to);
            self.wake(from);
            self.wake(to);
        }
    }

    /// Hold a node at a pressure `[Pa]` for the coming step, whatever flows
    /// out of it: a reservoir.
    pub fn hold(&mut self, node: usize, pressure_pa: f64) {
        let mut y = pressure_pa;
        if self.finite {
            let [a, b] = self.curve[node];
            for _ in 0..4 {
                y -= (y * (1.0 + y * (a + b * y)) - pressure_pa)
                    / (1.0 + y * (2.0 * a + 3.0 * b * y));
            }
        }
        self.y[node] = y;
        self.wake(node);
    }

    /// Advance the flows by one step from the pressures the last
    /// [`Self::finish`] left. Devices may then read [`Self::load`] and
    /// [`Self::inject`] their own volume flows.
    pub fn begin(&mut self) {
        // Every line ends in an edge that carries nothing, so the stretches
        // of awake lines do not see each other here.
        for span in &self.spans {
            let (span, n) = (span.clone(), span.len());
            let (y, p) = (&self.y[span.clone()], &mut self.p[span.clone()]);
            if self.finite {
                let curve = &self.curve[span.clone()];
                for i in 0..n {
                    let [a, b] = curve[i];
                    p[i] = y[i] * (1.0 + y[i] * (a + b * y[i]));
                }
                // Bulk viscosity where the gas is being compressed.
                let mut left = 0.0;
                let (q, shock) = (&self.q[span.clone()], &self.shock[span.clone()]);
                for ((p, &q), &k) in p.iter_mut().zip(q).zip(shock) {
                    let squeeze = (left - q).max(0.0);
                    *p += k * squeeze * squeeze;
                    left = q;
                }
            } else {
                p.copy_from_slice(y);
            }
            let gain = &self.edge_gain[span.clone()];
            let drag = &self.edge_drag[span.clone()];
            let (w, r) = (&self.wall.weight, &self.wall.rate);
            let [m0, m1, m2, m3, m4] = &mut self.edge_memory;
            let (m0, m1, m2, m3, m4) = (
                &mut m0[span.clone()],
                &mut m1[span.clone()],
                &mut m2[span.clone()],
                &mut m3[span.clone()],
                &mut m4[span.clone()],
            );
            let q = &mut self.q[span.clone()];
            for i in 0..n - 1 {
                let y = q[i];
                let sum = w[0] * (m0[i] - y)
                    + w[1] * (m1[i] - y)
                    + w[2] * (m2[i] - y)
                    + w[3] * (m3[i] - y)
                    + w[4] * (m4[i] - y);
                let dy = gain[i] * (p[i] - p[i + 1]) + drag[i] * sum;
                let mid = y + 0.5 * dy;
                m0[i] += r[0] * (mid - m0[i]);
                m1[i] += r[1] * (mid - m1[i]);
                m2[i] += r[2] * (mid - m2[i]);
                m3[i] += r[3] * (mid - m3[i]);
                m4[i] += r[4] * (mid - m4[i]);
                q[i] = y + dy;
            }
            let mut left = 0.0;
            for (f, &q) in self.inflow[span].iter_mut().zip(&*q) {
                *f = left - q;
                left = q;
            }
        }
        for port in &mut self.ports {
            port.step(self.p[port.spec.from] - self.p[port.spec.to], self.dt);
            self.inflow[port.spec.from] -= port.flow;
            self.inflow[port.spec.to] += port.flow;
        }
        for wall in &mut self.walls {
            let w = std::f64::consts::TAU * wall.mode.frequency_hz;
            let force: f64 = wall.mode.swept_m2.iter().map(|&(i, a)| a * self.p[i]).sum();
            let (c, m) = (w * wall.mode.loss, wall.mode.mass_kg);
            wall.v = (wall.v * (1.0 - 0.5 * self.dt * c) + self.dt * (force / m - w * w * wall.x))
                / (1.0 + 0.5 * self.dt * c);
            wall.x += self.dt * wall.v;
            for &(i, a) in &wall.mode.swept_m2 {
                self.inflow[i] -= a * wall.v;
            }
        }
    }

    /// Pressure this node would have half way through the step if no device
    /// acted on it `[Pa]`, and the rise per unit of injected flow
    /// `[Pa s/m^3]`. Valid between [`Self::begin`] and [`Self::finish`].
    #[must_use]
    pub fn load(&self, node: usize) -> (f64, f64) {
        let y = self.y[node] + 0.5 * self.node_gain[node] * self.inflow[node];
        let half = 0.5 * self.node_gain[node];
        if !self.finite {
            return (y, half);
        }
        let [a, b] = self.curve[node];
        (
            y * (1.0 + y * (a + b * y)),
            half * (1.0 + y * (2.0 * a + 3.0 * b * y)),
        )
    }

    /// Add a volume flow into a node for the present step `[m^3/s]`.
    pub fn inject(&mut self, node: usize, flow_m3_s: f64) {
        self.wake(node);
        self.inflow[node] += flow_m3_s;
    }

    /// Advance the pressures with everything that was injected.
    pub fn finish(&mut self) {
        for out in &mut self.outlets {
            let i = out.node;
            let half = 0.5 * self.node_gain[i];
            let mid = (self.y[i] + half * (self.inflow[i] - out.load.history))
                / (1.0 + half * out.load.conductance);
            out.flow = out.load.accept(mid);
            out.wave = out.flow + out.load.characteristic * mid;
            self.inflow[i] -= out.flow;
        }
        for span in &self.spans {
            let (span, n) = (span.clone(), span.len());
            let gain = &self.node_gain[span.clone()];
            let drag = &self.node_drag[span.clone()];
            let (w, r) = (&self.wall.weight, &self.wall.rate);
            let [m0, m1, m2, m3, m4] = &mut self.node_memory;
            let (m0, m1, m2, m3, m4) = (
                &mut m0[span.clone()],
                &mut m1[span.clone()],
                &mut m2[span.clone()],
                &mut m3[span.clone()],
                &mut m4[span.clone()],
            );
            let (f, u) = (&self.inflow[span.clone()], &mut self.y[span]);
            for i in 0..n {
                let y = u[i];
                let sum = w[0] * (m0[i] - y)
                    + w[1] * (m1[i] - y)
                    + w[2] * (m2[i] - y)
                    + w[3] * (m3[i] - y)
                    + w[4] * (m4[i] - y);
                let dy = gain[i] * f[i] + drag[i] * sum;
                let mid = y + 0.5 * dy;
                m0[i] += r[0] * (mid - m0[i]);
                m1[i] += r[1] * (mid - m1[i]);
                m2[i] += r[2] * (mid - m2[i]);
                m3[i] += r[3] * (mid - m3[i]);
                m4[i] += r[4] * (mid - m4[i]);
                u[i] = y + dy;
            }
        }
    }

    /// Pressure at every node, as the last [`Self::begin`] saw it `[Pa]`.
    #[must_use]
    pub fn pressures(&self) -> &[f64] {
        &self.p
    }

    /// Volume flow on the edge after each node `[m^3/s]`. The edge after
    /// the last node of a line carries nothing.
    #[must_use]
    pub fn flows(&self) -> &[f64] {
        &self.q
    }

    /// Nodes of every line and chamber, in the order they were added.
    #[must_use]
    pub fn ranges(&self) -> &[std::ops::Range<usize>] {
        &self.ranges
    }

    /// Volume of a node `[m^3]`.
    #[must_use]
    pub fn volume_m3(&self, node: usize) -> f64 {
        self.volumes[node]
    }

    /// Gas density at a node `[kg/m^3]`.
    #[must_use]
    pub fn density(&self, node: usize) -> f64 {
        self.density[node]
    }

    /// Flow through a port `[m^3/s]`.
    #[must_use]
    pub fn port_flow(&self, port: usize) -> f64 {
        self.ports[port].flow
    }

    /// Mean outward flow of an open end over the last step `[m^3/s]`.
    #[must_use]
    pub fn outlet_flow(&self, outlet: usize) -> f64 {
        self.outlets[outlet].flow
    }

    /// Flow of an open end plus its pressure over the opening's plane-wave
    /// impedance, over the last step `[m^3/s]`: twice the flow of the wave
    /// that arrives there from inside. An opening wide against the
    /// wavelength beams this wave along its axis; a narrow one hides it
    /// behind the pressure node, and there the plain flow is the source.
    #[must_use]
    pub fn outlet_wave(&self, outlet: usize) -> f64 {
        self.outlets[outlet].wave
    }

    /// Displacement of a wall mode `[m]`.
    #[must_use]
    pub fn wall_displacement(&self, mode: usize) -> f64 {
        self.walls[mode].x
    }

    /// Velocity of a wall mode `[m/s]`.
    #[must_use]
    pub fn wall_velocity(&self, mode: usize) -> f64 {
        self.walls[mode].v
    }

    /// Bring everything to rest without forgetting the geometry.
    pub fn rest(&mut self) {
        for v in [&mut self.y, &mut self.p, &mut self.q, &mut self.inflow] {
            v.fill(0.0);
        }
        for m in self.node_memory.iter_mut().chain(&mut self.edge_memory) {
            m.fill(0.0);
        }
        for port in &mut self.ports {
            port.impulse = 0.0;
            port.flow = 0.0;
        }
        for out in &mut self.outlets {
            out.load.rest();
            out.flow = 0.0;
            out.wave = 0.0;
        }
        for wall in &mut self.walls {
            wall.x = 0.0;
            wall.v = 0.0;
        }
    }
}

#[cfg(test)]
#[path = "finite_line/tests.rs"]
mod tests;
