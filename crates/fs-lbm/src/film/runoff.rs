//! Depth-averaged surface water on a rectangular elevation grid.
//!
//! The conservative variables are h, hu and hv. A face uses one mass flux,
//! two hydrostatic pressure corrections, and an upwind transverse velocity.
//! Dry ground needs neither a precursor film nor a depth floor.
//! See Audusse et al., SIAM J. Sci. Comput. 25 (2004), 2050–2065.

use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;
use std::num::NonZeroUsize;

use fs_exec::Cx;
use fs_exec::solver::snapshot_v2::StateIdentityCharterV2;
use fs_ports::StableId;
use fs_ports::component::{Class, Component, PortRole, PortSpec, Proposal, Receipt, StreamBasis};
use fs_qty::Dims;

/// A uniform surface roughness card. Zero drag is an explicit modeling choice.
#[derive(Debug, Clone)]
pub enum Friction {
    /// Local quadratic bottom drag.
    Manning {
        /// Positive Manning coefficient in s/m^(1/3).
        n: f64,
        /// Citation or explicit modeling assumption for this roughness.
        source: String,
    },
    /// Friction-free controls such as the Ritter dam break.
    Inviscid,
}

/// An entire open edge. All other edges are impermeable slip walls.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Edge {
    /// Minimum x.
    West,
    /// Maximum x.
    East,
    /// Minimum y.
    South,
    /// Maximum y.
    North,
}

/// Piecewise linear rating in (depth above sill [m], flow [m³/s]).
/// Depths above the final knot are outside the card, never extrapolated.
#[derive(Debug, Clone)]
pub struct Outlet {
    /// Zero-based row-major cell index.
    pub cell: usize,
    /// Height above this cell's bed, in metres.
    pub sill_m: f64,
    /// Two or more knots starting at [0, 0] and increasing in both coordinates.
    pub rating: Vec<[f64; 2]>,
}

impl Outlet {
    fn rate(&self, depth_m: f64) -> Result<f64, Refusal> {
        let h = depth_m - self.sill_m;
        if h <= 0.0 {
            return Ok(0.0);
        }
        let i = self.rating.partition_point(|k| k[0] < h);
        let &[b, qb] = self.rating.get(i).ok_or(Refusal::OutsideRating)?;
        let [a, qa] = self.rating[i - 1];
        Ok(qa + (qb - qa) * ((h - a) / (b - a)))
    }
}

/// Row-major horizontal grid, x fastest. Elevations use one vertical datum.
#[derive(Debug, Clone)]
pub struct Surface {
    /// Number of cells along x and y.
    pub shape: [usize; 2],
    /// Constant plan dimensions of a cell in metres.
    pub spacing_m: [f64; 2],
    /// Elevation of each cell's bed above the common datum, in metres.
    pub bed_m: Vec<f64>,
    /// Positive magnitude of gravitational acceleration in m/s².
    pub gravity_m_s2: f64,
    /// Water density used for mass and power conversion, in kg/m³.
    pub density_kg_m3: f64,
    /// Admission requires an explicit law, including for frictionless flow.
    pub friction: Option<Friction>,
    /// A local source of water at rest, in addition to distributed rain.
    pub inlet: Option<usize>,
    /// Open this edge to free discharge. The other edges reflect.
    pub outfall: Option<Edge>,
    /// Optional rated drain, independent of the free edge.
    pub outlet: Option<Outlet>,
}

/// Cell-average water depth and depth-integrated discharge per unit width.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Cell {
    /// Nonnegative vertical water depth above the bed, in metres.
    pub depth_m: f64,
    /// Depth times horizontal velocity [hu, hv] in m²/s. Zero when dry.
    pub discharge_m2_s: [f64; 2],
}

impl Cell {
    /// Horizontal mean velocity, defined as zero on a dry cell.
    #[must_use]
    pub fn velocity_m_s(self) -> [f64; 2] {
        if self.depth_m == 0.0 {
            [0.0; 2]
        } else {
            self.discharge_m2_s.map(|q| q / self.depth_m)
        }
    }

    /// Euclidean length of the mean velocity in m/s.
    #[must_use]
    pub fn speed_m_s(self) -> f64 {
        let [u, v] = self.velocity_m_s();
        u.hypot(v)
    }

    fn valid(self) -> bool {
        self.depth_m.is_finite()
            && self.depth_m >= 0.0
            && (self.depth_m > 0.0 || self.discharge_m2_s == [0.0; 2])
            && self.speed_m_s().is_finite()
    }

    fn kinetic(self) -> f64 {
        let [u, v] = self.velocity_m_s();
        0.5 * (u * self.discharge_m2_s[0] + v * self.discharge_m2_s[1])
    }
}

/// Allocate two slots at setup. Proposals overwrite the supplied candidate.
#[derive(Clone, Debug, PartialEq)]
pub struct State {
    cells: Vec<Cell>,
}

impl State {
    /// Cell averages in the same order as the bed elevations.
    #[must_use]
    pub fn cells(&self) -> &[Cell] {
        &self.cells
    }
}

/// Invalid input, cancellation and loss of numerical admissibility are distinct.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// Grid size, metric, physical constants or state length are invalid.
    Grid,
    /// Missing law, nonpositive Manning coefficient or empty source.
    FrictionCard,
    /// Invalid inlet index, drain placement, sill or rating knots.
    Boundary,
    /// Water depth above the sill exceeds the last rating knot.
    OutsideRating,
    /// The indexed cell has invalid depth or discharge.
    Cell(usize),
    /// No positive finite step can be taken at the requested size.
    Step,
    /// The imposed streams, pressure, bath or buffer dimensions are invalid.
    Ports,
    /// An intermediate quantity left its finite physical domain.
    Arithmetic,
    /// Inventory change and boundary flux disagree beyond summation roundoff.
    VolumeBalance,
    /// Cancellation was observed before acceptance.
    Cancelled,
}

fn positive(x: f64) -> bool {
    x > 0.0 && x.is_finite()
}

fn poll(cx: &Cx<'_>, i: usize) -> Result<(), Refusal> {
    if i % 256 == 0 {
        cx.checkpoint().map_err(|_| Refusal::Cancelled)?;
    }
    Ok(())
}

/// Compensate endpoint and flux sums independently, including nearly dry grids.
#[derive(Default)]
struct Sum(f64, f64);

impl Sum {
    fn add(&mut self, x: f64) {
        let y = x - self.1;
        let next = self.0 + y;
        self.1 = (next - self.0) - y;
        self.0 = next;
    }
}

// Only finite elevations enter the heap.
#[derive(PartialEq)]
struct Level(f64, usize);
impl Eq for Level {}
impl PartialOrd for Level {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Level {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0
            .partial_cmp(&other.0)
            .expect("finite bed")
            .then_with(|| self.1.cmp(&other.1))
    }
}

impl Surface {
    fn neighbor(&self, i: usize, edge: Edge) -> Option<usize> {
        let [nx, ny] = self.shape;
        match edge {
            Edge::West => (i % nx != 0).then(|| i - 1),
            Edge::East => (i % nx + 1 < nx).then_some(i + 1),
            Edge::South => i.checked_sub(nx),
            Edge::North => (i / nx + 1 < ny).then_some(i + nx),
        }
    }

    /// Lowest spill surface over all four-neighbour paths to any exit.
    /// A sill, unlike a sink at bed level, can itself retain water.
    fn spill(&self, cx: &Cx<'_>) -> Result<Vec<f64>, Refusal> {
        let mut level = vec![f64::INFINITY; self.bed_m.len()];
        let mut queue = BinaryHeap::new();
        if let Some(o) = &self.outlet {
            level[o.cell] = self.bed_m[o.cell] + o.sill_m;
            queue.push(Reverse(Level(level[o.cell], o.cell)));
        }
        if let Some(edge) = self.outfall {
            for (i, z) in level.iter_mut().enumerate() {
                poll(cx, i)?;
                if self.neighbor(i, edge).is_none() {
                    *z = self.bed_m[i];
                    queue.push(Reverse(Level(*z, i)));
                }
            }
        }
        let mut seen = 0;
        while let Some(Reverse(Level(z, i))) = queue.pop() {
            poll(cx, seen)?;
            seen += 1;
            if z > level[i] {
                continue;
            }
            for edge in [Edge::West, Edge::East, Edge::South, Edge::North] {
                if let Some(j) = self.neighbor(i, edge) {
                    let head = z.max(self.bed_m[j]);
                    if head < level[j] {
                        level[j] = head;
                        queue.push(Reverse(Level(head, j)));
                    }
                }
            }
        }
        Ok(level)
    }
}

/// An isothermal shallow-water component. No infiltration, evaporation,
/// capillarity, sewer backpressure, or subcell structures are represented.
pub struct Runoff {
    surface: Surface,
    area: f64,
    mean_bed_m: f64,
    spill_m: Vec<f64>,
    ports: Vec<PortSpec>,
}

/// Per-step observations. Storage below the lowest spill path is a geometric
/// inventory, not a prediction of the final state of moving water.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Readings {
    /// Total water inventory in cubic metres.
    pub volume_m3: f64,
    /// Portion below the local escape elevation in cubic metres.
    pub below_spill_m3: f64,
    /// Largest depth on the grid in metres.
    pub max_depth_m: f64,
    /// Fastest cell-average flow in m/s.
    pub max_speed_m_s: f64,
}

impl Runoff {
    /// Admit a surface before any run. The mesh and the rating curve are
    /// bounded by the caller's cell allowance and the component's hard cap.
    pub fn new(s: Surface, max_cells: usize, cx: &Cx<'_>) -> Result<Self, Refusal> {
        poll(cx, 0)?;
        let n = s.bed_m.len();
        let area = s.spacing_m[0] * s.spacing_m[1];
        if n == 0
            || n > max_cells.min(1_048_576)
            || s.shape[0].checked_mul(s.shape[1]) != Some(n)
            || !s.spacing_m.into_iter().all(positive)
            || !positive(area)
            || !positive(area * n as f64)
            || !positive(s.gravity_m_s2)
            || !positive(s.density_kg_m3)
        {
            return Err(Refusal::Grid);
        }
        let mut mean_bed = Sum::default();
        for (i, z) in s.bed_m.iter().enumerate() {
            poll(cx, i)?;
            if !z.is_finite() {
                return Err(Refusal::Grid);
            }
            mean_bed.add(z / n as f64);
        }
        match &s.friction {
            Some(Friction::Manning { n, source }) if positive(*n) && !source.trim().is_empty() => {}
            Some(Friction::Inviscid) => {}
            _ => return Err(Refusal::FrictionCard),
        }
        if s.inlet.is_some_and(|i| i >= n) {
            return Err(Refusal::Boundary);
        }
        if let Some(o) = &s.outlet {
            if o.cell >= n
                || o.sill_m < 0.0
                || !(s.bed_m[o.cell] + o.sill_m).is_finite()
                || !(2..=65_536).contains(&o.rating.len())
                || o.rating[0] != [0.0, 0.0]
            {
                return Err(Refusal::Boundary);
            }
            for (i, pair) in o.rating.windows(2).enumerate() {
                poll(cx, i)?;
                if !(0..2).all(|d| positive(pair[1][d] - pair[0][d])) {
                    return Err(Refusal::Boundary);
                }
            }
        }
        let spill_m = s.spill(cx)?;
        let id = |name| StableId::new(name).expect("static port identity");
        let water = StreamBasis::new(id("water"), id("isothermal-free-surface-si"), vec![])
            .expect("plain water");
        let stream = |name, role| {
            PortSpec::identified_stream(id(name), role, water.clone()).expect("stream")
        };
        let volume = Dims([3, 0, 0, 0, 0, 0]);
        let ports = vec![
            stream("rain", PortRole::FlowIn),
            stream("inlet", PortRole::FlowIn),
            stream("outfall", PortRole::EffortIn),
            stream("outlet", PortRole::EffortIn),
            PortSpec::heat(id("bath"), PortRole::EffortIn).expect("bath"),
            PortSpec::signal_out_with_dims(id("volume"), NonZeroUsize::MIN, volume),
            PortSpec::signal_out_with_dims(id("below_spill"), NonZeroUsize::MIN, volume),
            PortSpec::signal_out_with_dims(id("volume_defect"), NonZeroUsize::MIN, volume),
            PortSpec::signal_out_with_dims(
                id("max_depth"),
                NonZeroUsize::MIN,
                Dims([1, 0, 0, 0, 0, 0]),
            ),
            PortSpec::signal_out_with_dims(
                id("max_speed"),
                NonZeroUsize::MIN,
                Dims([1, 0, -1, 0, 0, 0]),
            ),
        ];
        Ok(Self {
            surface: s,
            area,
            mean_bed_m: mean_bed.0,
            spill_m,
            ports,
        })
    }

    /// Construct an initial or spare state without converting tiny positive
    /// depths to dry cells.
    pub fn state(&self, cells: Vec<Cell>) -> Result<State, Refusal> {
        if cells.len() != self.surface.bed_m.len() {
            return Err(Refusal::Grid);
        }
        if let Some(i) = cells.iter().position(|cell| !cell.valid()) {
            return Err(Refusal::Cell(i));
        }
        Ok(State { cells })
    }

    /// Pack a spatially uniform rain rate and one point inflow at rest.
    /// Specific enthalpies include potential energy relative to the bed datum.
    /// Both exits discharge to the atmosphere (zero gauge pressure).
    pub fn inputs(
        &self,
        rain_m_s: f64,
        inlet_m3_s: f64,
        rain_j_kg: f64,
        inlet_j_kg: f64,
        bath_k: f64,
    ) -> [f64; 9] {
        let rho = self.surface.density_kg_m3;
        let rain = rain_m_s * self.area * self.surface.bed_m.len() as f64 * rho;
        let inlet = inlet_m3_s * rho;
        [
            rain,
            rain * rain_j_kg,
            inlet,
            inlet * inlet_j_kg,
            0.0,
            0.0,
            0.0,
            0.0,
            bath_k,
        ]
    }
}

#[derive(Default)]
struct Inventory {
    volume: Sum,
    trapped: Sum,
    energy: Sum,
    energy_scale: Sum,
    max_depth: f64,
    max_speed: f64,
    spectral_rate: f64,
}

impl Inventory {
    fn readings(&self) -> Readings {
        Readings {
            volume_m3: self.volume.0,
            below_spill_m3: self.trapped.0,
            max_depth_m: self.max_depth,
            max_speed_m_s: self.max_speed,
        }
    }
}

#[derive(Default)]
struct Discharge {
    rate_m3_s: Sum,
    power_w: Sum,
}

impl Runoff {
    fn inventory(&self, state: &State, cx: Option<&Cx<'_>>) -> Result<Inventory, Refusal> {
        let s = &self.surface;
        if state.cells.len() != s.bed_m.len() {
            return Err(Refusal::Grid);
        }
        let mut m = Inventory::default();
        for (i, &cell) in state.cells.iter().enumerate() {
            if let Some(cx) = cx {
                poll(cx, i)?;
            }
            if !cell.valid() {
                return Err(Refusal::Cell(i));
            }
            let h = cell.depth_m;
            if h == 0.0 {
                continue;
            }
            let z = s.bed_m[i];
            m.volume.add(h * self.area);
            m.trapped.add(h.min(self.spill_m[i] - z) * self.area);
            let [u, v] = cell.velocity_m_s();
            m.max_depth = m.max_depth.max(h);
            m.max_speed = m.max_speed.max(u.hypot(v));
            // The front advancing onto dry ground can travel at u + 2c.
            let front = 2.0 * (s.gravity_m_s2 * h).sqrt();
            let rate = (u.abs() + front) / s.spacing_m[0] + (v.abs() + front) / s.spacing_m[1];
            m.spectral_rate = m.spectral_rate.max(rate);
            let p = s.gravity_m_s2 * h * (z + 0.5 * h);
            let k = cell.kinetic();
            let scale = s.density_kg_m3 * self.area;
            m.energy.add(scale * (k + p));
            m.energy_scale.add(scale * (k + p.abs()));
        }
        if ![
            m.volume.0,
            m.trapped.0,
            m.energy.0,
            m.energy_scale.0,
            m.spectral_rate,
        ]
        .into_iter()
        .all(f64::is_finite)
        {
            return Err(Refusal::Arithmetic);
        }
        Ok(m)
    }

    /// Instantaneous measurements, including water below each cell's spill level.
    pub fn readings(&self, state: &State, cx: &Cx<'_>) -> Result<Readings, Refusal> {
        Ok(self.inventory(state, Some(cx))?.readings())
    }

    /// Conservative HLL flux. Subtract the cell's constant hydrostatic
    /// pressure analytically on each face. The two corrections then vanish
    /// identically for equal reconstructed depths and zero velocity.
    fn face(&self, old: &State, next: &mut State, i: usize, j: usize, d: usize, ratio: f64) {
        let s = &self.surface;
        let g = s.gravity_m_s2;
        let sill = s.bed_m[i].max(s.bed_m[j]);
        let at = |k: usize| {
            let cell = old.cells[k];
            let h = (cell.depth_m - (sill - s.bed_m[k])).max(0.0);
            let v = if h == 0.0 {
                [0.0; 2]
            } else {
                cell.velocity_m_s()
            };
            (h, v[d], v[1 - d], (g * h).sqrt())
        };
        let (hl, ul, vl, cl) = at(i);
        let (hr, ur, vr, cr) = at(j);
        if hl == 0.0 && hr == 0.0 {
            return;
        }
        let (slow, fast) = if hr == 0.0 {
            (ul - cl, ul + 2.0 * cl)
        } else if hl == 0.0 {
            (ur - 2.0 * cr, ur + cr)
        } else {
            ((ul - cl).min(ur - cr), (ul + cl).max(ur + cr))
        };
        let (a, b) = ((-slow).max(0.0), fast.max(0.0));
        let left = b / (a + b);
        let right = a / (a + b);
        let ql = hl * ul;
        let qr = hr * ur;
        let volume = ratio * (left * ql + right * qr + left * a * (hl - hr));
        let tangential = volume * if volume >= 0.0 { vl } else { vr };
        let normal = left * ql * ul + right * qr * ur + left * a * (ql - qr);
        let dp = 0.5 * g * (hr - hl) * (hr + hl);
        next.cells[i].depth_m -= volume;
        next.cells[j].depth_m += volume;
        next.cells[i].discharge_m2_s[d] -= ratio * (normal + right * dp);
        next.cells[j].discharge_m2_s[d] += ratio * (normal - left * dp);
        next.cells[i].discharge_m2_s[1 - d] -= tangential;
        next.cells[j].discharge_m2_s[1 - d] += tangential;
    }

    /// Reflect at walls. At an open edge sample the outgoing rarefaction
    /// into vacuum at x/t = 0, including the supercritical branches.
    fn boundary(
        &self,
        old: Cell,
        next: &mut Cell,
        i: usize,
        edge: Edge,
        dt: f64,
        out: &mut Discharge,
    ) {
        let h = old.depth_m;
        if h == 0.0 {
            return;
        }
        let (d, sign) = match edge {
            Edge::West => (0, -1.0),
            Edge::East => (0, 1.0),
            Edge::South => (1, -1.0),
            Edge::North => (1, 1.0),
        };
        let s = &self.surface;
        let g = s.gravity_m_s2;
        let ratio = dt / s.spacing_m[d];
        let velocity = old.velocity_m_s();
        let (u, v) = (sign * velocity[d], velocity[1 - d]);
        let c = (g * h).sqrt();
        if s.outfall != Some(edge) {
            next.discharge_m2_s[d] -= sign * ratio * h * u * (u + u.abs() + c);
            return;
        }
        let (depth, speed) = if u >= c {
            (h, u)
        } else {
            let w = ((u + 2.0 * c) / 3.0).max(0.0);
            (w * w / g, w)
        };
        let flux = depth * speed;
        next.depth_m -= ratio * flux;
        next.discharge_m2_s[d] -=
            sign * ratio * (flux * speed + 0.5 * g * (depth - h) * (depth + h));
        next.discharge_m2_s[1 - d] -= ratio * flux * v;
        let rate = flux * s.spacing_m[1 - d];
        out.rate_m3_s.add(rate);
        out.power_w.add(
            rate * s.density_kg_m3 * (g * (s.bed_m[i] + depth) + 0.5 * (speed * speed + v * v)),
        );
    }

    fn transport(
        &self,
        old: &State,
        next: &mut State,
        dt: f64,
        cx: &Cx<'_>,
    ) -> Result<Discharge, Refusal> {
        let s = &self.surface;
        if next.cells.len() != old.cells.len() {
            return Err(Refusal::Grid);
        }
        for (i, (from, to)) in old
            .cells
            .chunks(256)
            .zip(next.cells.chunks_mut(256))
            .enumerate()
        {
            poll(cx, i * 256)?;
            to.copy_from_slice(from);
        }
        let mut ledger = Discharge::default();
        for (i, &cell) in old.cells.iter().enumerate() {
            poll(cx, i)?;
            for (d, (lo, hi)) in [(Edge::West, Edge::East), (Edge::South, Edge::North)]
                .into_iter()
                .enumerate()
            {
                if s.neighbor(i, lo).is_none() {
                    self.boundary(cell, &mut next.cells[i], i, lo, dt, &mut ledger);
                }
                if let Some(j) = s.neighbor(i, hi) {
                    self.face(old, next, i, j, d, dt / s.spacing_m[d]);
                } else {
                    self.boundary(cell, &mut next.cells[i], i, hi, dt, &mut ledger);
                }
            }
        }
        Ok(ledger)
    }
}

impl Component for Runoff {
    type State = State;
    type Error = Refusal;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-lbm::film::runoff::Runoff",
        state_family: "surface-water-v1",
        schema_grammar: "uniform row-major grid: water depth [m], two discharges per width [m2/s]",
        codec_grammar: "three f64 bits per cell: h, hu, hv; shape in component identity",
        codec_version: 1,
    });

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::NonSmooth
    }

    fn stored_energy_j(&self, state: &State) -> Result<f64, Refusal> {
        Ok(self.inventory(state, None)?.energy.0)
    }

    fn stored_mass_kg(&self, state: &State) -> Result<Option<f64>, Refusal> {
        let mass = self.surface.density_kg_m3 * self.inventory(state, None)?.volume.0;
        mass.is_finite()
            .then_some(Some(mass))
            .ok_or(Refusal::Arithmetic)
    }

    fn limit_dt_s(&self, state: &State, proposed_s: f64) -> Result<f64, Refusal> {
        let dt = proposed_s.min(0.45 / self.inventory(state, None)?.spectral_rate);
        if !positive(proposed_s) || !positive(dt) {
            return Err(Refusal::Step);
        }
        Ok(dt)
    }

    fn propose(
        &self,
        old: &State,
        dt: f64,
        inputs: &[f64],
        new: &mut State,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, Refusal> {
        poll(cx, 0)?;
        let s = &self.surface;
        let &[rain, rain_w, inlet, inlet_w, p_free, _, p_drain, _, bath] = inputs else {
            return Err(Refusal::Ports);
        };
        if outputs.len() != 14
            || !inputs.iter().all(|v| v.is_finite())
            || rain < 0.0
            || inlet < 0.0
            || !positive(bath)
            || (rain == 0.0 && rain_w != 0.0)
            || (inlet == 0.0 && inlet_w != 0.0)
            || (s.inlet.is_none() && inlet != 0.0)
            || p_free != 0.0
            || p_drain != 0.0
        {
            return Err(Refusal::Ports);
        }
        if !positive(dt) {
            return Err(Refusal::Step);
        }
        let start = self.inventory(old, Some(cx))?;
        let stable = 0.45 / start.spectral_rate;
        if dt > stable {
            return Ok(Proposal::Shorten { dt_s: stable });
        }
        let free = self.transport(old, new, dt, cx)?;
        let rho = s.density_kg_m3;
        let g = s.gravity_m_s2;
        let mass_per_m = rho * self.area;
        let n = old.cells.len() as f64;
        let mut transported = Sum::default();
        let mut dissipation = Sum::default();
        let mut filling_work = Sum::default();
        let mut rain_level = Sum::default();
        let mut inlet_level = 0.0;
        let mut drain = 0.0;
        let mut drain_w = 0.0;
        for (i, c) in new.cells.iter_mut().enumerate() {
            poll(cx, i)?;
            if !c.valid() {
                return Err(Refusal::Cell(i));
            }
            let z = s.bed_m[i];
            let h = c.depth_m;
            transported.add(mass_per_m * (c.kinetic() + g * h * (z + 0.5 * h)));
            // A rated point sink takes the local velocity with the water.
            // Limit the withdrawal itself to the inventory over the sill.
            if let Some(o) = &s.outlet
                && o.cell == i
                && h > o.sill_m
            {
                let dh = (dt * o.rate(h)? / self.area).min(h - o.sill_m);
                drain = mass_per_m * dh / dt;
                drain_w = drain * (g * (z + h - 0.5 * dh) + c.kinetic() / h);
                c.depth_m = h - dh;
                c.discharge_m2_s = c.discharge_m2_s.map(|q| q * (c.depth_m / h));
            }
            // Rain and the local supply arrive at rest. Mixing conserves
            // momentum. Its kinetic loss and the Manning work go to the bath.
            let before = c.kinetic();
            let point = s.inlet == Some(i);
            let dh = dt * (rain / n + if point { inlet } else { 0.0 }) / mass_per_m;
            let depth = c.depth_m + 0.5 * dh;
            rain_level.add(depth / n);
            if point {
                inlet_level = depth;
            }
            filling_work.add(mass_per_m * dh * g * (z + depth));
            c.depth_m += dh;
            if let Some(Friction::Manning { n, .. }) = &s.friction
                && c.depth_m > 0.0
                && before > 0.0
            {
                // Solve q' + dt g n² |q'| q' / h^(7/3) = q for the
                // positive scale factor. It cannot reverse the discharge.
                let drag = dt * g * n * n * c.speed_m_s() / (c.depth_m * c.depth_m.cbrt());
                if !drag.is_finite() {
                    return Err(Refusal::Arithmetic);
                }
                let scale = 2.0 / (1.0 + (1.0 + 4.0 * drag).sqrt());
                c.discharge_m2_s = c.discharge_m2_s.map(|q| q * scale);
            }
            dissipation.add(mass_per_m * (before - c.kinetic()));
        }
        let end = self.inventory(new, Some(cx))?;
        let free_kg_s = rho * free.rate_m3_s.0;
        let defect =
            (end.volume.0 - start.volume.0) - dt * ((rain + inlet) - (free_kg_s + drain)) / rho;
        let volume_tol =
            64.0 * f64::EPSILON * (start.volume.0 + end.volume.0 + dt * (rain + inlet) / rho);
        if !defect.is_finite() || defect.abs() > volume_tol {
            return Err(Refusal::VolumeBalance);
        }
        // Identified stream energy includes head relative to z = 0.
        // Heat is positive into the water. Keep the advection defect
        // separate from all physical losses and from boundary work.
        let heat_w = (filling_work.0 - dissipation.0) / dt - rain_w - inlet_w;
        let rain_head = g * (self.mean_bed_m + rain_level.0);
        let inlet_head = s.inlet.map_or(0.0, |i| g * (s.bed_m[i] + inlet_level));
        outputs.copy_from_slice(&[
            rho * g * rain_level.0,
            rain_head,
            rho * g * inlet_level,
            inlet_head,
            -free_kg_s,
            -free.power_w.0,
            -drain,
            -drain_w,
            heat_w,
            end.volume.0,
            end.trapped.0,
            defect,
            end.max_depth,
            end.max_speed,
        ]);
        let energy_scale = start.energy_scale.0
            + end.energy_scale.0
            + transported.0.abs()
            + dt * (rain_w.abs()
                + inlet_w.abs()
                + free.power_w.0.abs()
                + drain_w.abs()
                + heat_w.abs());
        let numerical = start.energy.0 - transported.0 - dt * free.power_w.0;
        if !outputs.iter().all(|x| x.is_finite())
            || !energy_scale.is_finite()
            || !numerical.is_finite()
            || dissipation.0 < 0.0
            || !(dissipation.0 / bath).is_finite()
        {
            return Err(Refusal::Arithmetic);
        }
        poll(cx, 0)?;
        Ok(Proposal::Step(Receipt {
            stored_change_j: end.energy.0 - start.energy.0,
            dissipated_j: dissipation.0,
            numerical_loss_j: numerical,
            entropy_generated_j_per_k: dissipation.0 / bath,
            energy_tolerance_j: 128.0 * f64::EPSILON * energy_scale,
            residual: defect.abs(),
            tolerance: volume_tol,
        }))
    }

    fn encode_state(&self, state: &State, words: &mut Vec<u64>) -> bool {
        if state.cells.len() != self.surface.bed_m.len() || !state.cells.iter().all(|c| c.valid()) {
            return false;
        }
        for c in &state.cells {
            words.push(c.depth_m.to_bits());
            words.extend(c.discharge_m2_s.map(f64::to_bits));
        }
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<State> {
        if words.len() != self.surface.bed_m.len() * 3 {
            return None;
        }
        self.state(
            words
                .chunks_exact(3)
                .map(|v| Cell {
                    depth_m: f64::from_bits(v[0]),
                    discharge_m2_s: [f64::from_bits(v[1]), f64::from_bits(v[2])],
                })
                .collect(),
        )
        .ok()
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        let s = &self.surface;
        words.extend(s.shape.map(|x| x as u64));
        words.extend(s.spacing_m.map(f64::to_bits));
        words.extend([s.gravity_m_s2.to_bits(), s.density_kg_m3.to_bits()]);
        words.extend(s.bed_m.iter().map(|z| z.to_bits()));
        if let Some(Friction::Manning { n, source }) = &s.friction {
            words.extend([n.to_bits(), source.len() as u64]);
            words.extend(source.bytes().map(u64::from));
        } else {
            words.push(0);
        }
        words.push(s.inlet.map_or(u64::MAX, |i| i as u64));
        words.push(s.outfall.map_or(u64::MAX, |e| e as u64));
        if let Some(o) = &s.outlet {
            words.extend([o.cell as u64, o.sill_m.to_bits(), o.rating.len() as u64]);
            for k in &o.rating {
                words.extend(k.map(f64::to_bits));
            }
        } else {
            words.push(u64::MAX);
        }
    }
}
