//! Steady P1 conduction per metre of depth in a tiled rectangular section.
//! Shared material edges are conforming. A specified interface resistance
//! separates the traces and couples their temperature jump by a line mass.

use std::collections::BTreeMap;

use fs_exec::Cx;
use fs_sparse::Coo;

use super::{ASSEMBLY_TILE, DofMap, checkpoint, element, reduce_matrix_and_lift};
use crate::{ConductionError, LinearConfig};

/// A constant, isotropic material on a positive-area rectangle in metres.
#[derive(Debug, Clone, Copy)]
pub struct Region {
    /// Lower left corner [x, y] in metres.
    pub min_m: [f64; 2],
    /// Opposite corner, strictly larger in both coordinates.
    pub max_m: [f64; 2],
    /// Positive scalar conductivity in W/(m K).
    pub conductivity_w_m_k: f64,
}

/// Every exterior edge must have a condition. Contact is interior only.
#[derive(Debug, Clone, Copy)]
pub enum Condition {
    /// No normal heat flux.
    Insulated,
    /// Prescribed surface temperature. A shared corner takes the mean
    /// of the fixed temperatures meeting there.
    Fixed {
        /// Positive absolute temperature in kelvin.
        temperature_k: f64,
    },
    /// Outward heat flux is h(T_surface − T_bath).
    Film {
        /// Positive film coefficient in W/(m² K).
        coefficient_w_m2_k: f64,
        /// Temperature of the environment in kelvin.
        bath_k: f64,
    },
    /// Allow a temperature jump between adjacent regions. Leave a
    /// continuous interface out of the segment list.
    Contact {
        /// Positive area-specific resistance in m² K/W.
        resistance_m2_k_w: f64,
    },
}

/// Horizontal or vertical line in metres, in either orientation.
#[derive(Debug, Clone, Copy)]
pub struct Segment {
    /// First endpoint [x, y] on a region edge.
    pub from_m: [f64; 2],
    /// Second endpoint. Swapping endpoints preserves the heat-flow sign.
    pub to_m: [f64; 2],
    /// A single law along the entire segment.
    pub condition: Condition,
}

/// Select a region explicitly on a discontinuous trace.
#[derive(Debug, Clone, Copy)]
pub struct Probe {
    /// Location [x, y] in metres, including points on the boundary.
    pub point_m: [f64; 2],
    /// Zero-based region index to select one side of a contact.
    pub region: Option<usize>,
}

/// All regions must tile their bounding rectangle without gaps or overlaps.
#[derive(Debug, Clone)]
pub struct Section {
    /// Material rectangles in the order used by probe indices.
    pub regions: Vec<Region>,
    /// Exterior coverage and optional internal resistances.
    pub segments: Vec<Segment>,
    /// Points at which to interpolate the steady temperature.
    pub probes: Vec<Probe>,
    /// Maximum spacing in each coordinate. Every material edge is a grid line.
    pub spacing_m: f64,
    /// Maximum number of grid rectangles before splitting each into two triangles.
    pub max_cells: usize,
    /// Iteration limit and relative residual tolerance on the free nodes.
    pub linear: LinearConfig,
}

/// Steady temperatures and integrated heat flows per metre normal to the section.
#[derive(Debug, Clone)]
pub struct Solution {
    /// Number of nodes, including prescribed nodes and both sides of a contact.
    pub nodes: usize,
    /// Number of triangular elements.
    pub triangles: usize,
    /// Conjugate-gradient steps taken, zero if the free system is trivial.
    pub iterations: usize,
    /// Recomputed relative residual of the reduced linear system.
    pub relative_residual: f64,
    /// Signed sum of all outward exterior flows in W/m.
    pub balance_w_m: f64,
    /// In input order. For contacts, positive is from smaller to larger
    /// coordinate normal to the line. Internal flows cancel in the balance.
    pub flows_w_m: Vec<f64>,
    /// Probe temperatures in kelvin in declaration order.
    pub temperatures_k: Vec<f64>,
}

fn invalid(what: impl Into<String>) -> ConductionError {
    ConductionError::Config {
        parameter: "plane section",
        what: what.into(),
    }
}

fn positive(v: f64) -> bool {
    v.is_finite() && v > 0.0
}

fn poll(cx: &Cx<'_>, at: usize) -> Result<(), ConductionError> {
    if at % ASSEMBLY_TILE == 0 {
        checkpoint(cx, "plane-conduction", at)?;
    }
    Ok(())
}

fn index(axis: &[f64], x: f64) -> Result<usize, ConductionError> {
    axis.binary_search_by(|v| v.partial_cmp(&x).expect("finite coordinate"))
        .map_err(|_| invalid("segment does not lie on the section"))
}

// The four nodes of a cell are ordered by the bits x + 2*y. At a
// T-junction the union across each continuous edge also shares its ends.
fn root(parent: &mut [usize], mut v: usize) -> usize {
    while v != parent[v] {
        parent[v] = parent[parent[v]];
        v = parent[v];
    }
    v
}

struct Trace {
    segment: usize,
    length: f64,
    side: [usize; 2],
    opposite: Option<[usize; 2]>,
}

type Stencil = [(usize, f64); 3];

/// Validated topology, also used by the CLI's validation-only path.
pub struct Mesh<'a> {
    input: &'a Section,
    axes: [Vec<f64>; 2],
    material: Vec<usize>,
    nodes: Vec<usize>,
    traces: Vec<Trace>,
    probes: Vec<Stencil>,
    reference_k: f64,
    node_count: usize,
}

impl Section {
    fn axis(&self, cx: &Cx<'_>, d: usize) -> Result<Vec<f64>, ConductionError> {
        let mut lines = Vec::new();
        for (i, r) in self.regions.iter().enumerate() {
            poll(cx, i)?;
            if !positive(r.max_m[d] - r.min_m[d]) || !positive(r.conductivity_w_m_k) {
                return Err(invalid(
                    "expected increasing bounds and positive conductivity",
                ));
            }
            lines.extend([r.min_m[d], r.max_m[d]]);
        }
        for (i, s) in self.segments.iter().enumerate() {
            poll(cx, i)?;
            if !s.from_m[d].is_finite() || !s.to_m[d].is_finite() {
                return Err(invalid("segment coordinates must be finite"));
            }
            lines.extend([s.from_m[d], s.to_m[d]]);
        }
        lines.sort_by(f64::total_cmp);
        lines.dedup();
        let mut axis = vec![lines[0]];
        for w in lines.windows(2) {
            poll(cx, axis.len())?;
            let length = w[1] - w[0];
            let n = (length / self.spacing_m).ceil().max(1.0) as usize;
            if n > self.max_cells + 1 - axis.len() {
                return Err(invalid("axis exceeds max_cells"));
            }
            for i in 1..n {
                poll(cx, axis.len())?;
                axis.push((i as f64 / n as f64).mul_add(length, w[0]));
            }
            axis.push(w[1]);
        }
        if axis.windows(2).any(|w| !positive(w[1] - w[0])) {
            return Err(invalid(
                "grid spacing is unrepresentable at these coordinates",
            ));
        }
        Ok(axis)
    }

    /// Validate coverage, split all interfaces and locate probes before solving.
    pub fn mesh(&self, cx: &Cx<'_>) -> Result<Mesh<'_>, ConductionError> {
        poll(cx, 0)?;
        if self.regions.is_empty()
            || self.regions.len() > self.max_cells
            || self.max_cells == 0
            || self.max_cells > 262_144
            || self.segments.len() > 4 * self.max_cells
            || self.probes.len() > 65_536
            || !positive(self.spacing_m)
            || self.linear.max_iterations == 0
            || !positive(self.linear.tolerance)
            || self.linear.tolerance >= 1.0
        {
            return Err(invalid(
                "check regions, spacing, solver budget and max_cells (1..=262144)",
            ));
        }
        let axes = [self.axis(cx, 0)?, self.axis(cx, 1)?];
        let dim = [axes[0].len() - 1, axes[1].len() - 1];
        let [nx, ny] = dim;
        if ny > self.max_cells / nx {
            return Err(invalid(format!("mesh {nx} by {ny} exceeds max_cells")));
        }
        let mut material = vec![usize::MAX; nx * ny];
        let mut covered = 0;
        for (i, r) in self.regions.iter().enumerate() {
            let cells = |d: usize| -> Result<_, ConductionError> {
                Ok(index(&axes[d], r.min_m[d])?..index(&axes[d], r.max_m[d])?)
            };
            let xs = cells(0)?;
            for y in cells(1)? {
                for x in xs.clone() {
                    let c = x + nx * y;
                    poll(cx, covered)?;
                    covered += 1;
                    if material[c] != usize::MAX {
                        return Err(invalid(format!(
                            "overlap between regions {} and {i}",
                            material[c]
                        )));
                    }
                    material[c] = i;
                }
            }
        }
        if material.contains(&usize::MAX) {
            return Err(invalid("gap inside the section or segment outside it"));
        }

        let mut edges = BTreeMap::new();
        let mut reference = None;
        for (i, s) in self.segments.iter().enumerate() {
            let d = usize::from(s.from_m[0] != s.to_m[0]);
            let t = 1 - d;
            if s.from_m[d] != s.to_m[d] || s.from_m[t] == s.to_m[t] {
                return Err(invalid(format!(
                    "segment {i} must be axial with positive length"
                )));
            }
            let line = index(&axes[d], s.from_m[d])?;
            let outer = line == 0 || line == dim[d];
            match s.condition {
                Condition::Insulated if outer => {}
                Condition::Fixed { temperature_k } if outer && positive(temperature_k) => {
                    reference.get_or_insert(temperature_k);
                }
                Condition::Film {
                    coefficient_w_m2_k,
                    bath_k,
                } if outer && positive(coefficient_w_m2_k) && positive(bath_k) => {
                    reference.get_or_insert(bath_k);
                }
                Condition::Contact { resistance_m2_k_w }
                    if !outer
                        && positive(resistance_m2_k_w)
                        && positive(resistance_m2_k_w.recip()) => {}
                _ => {
                    return Err(invalid(format!(
                        "invalid condition or placement on segment {i}"
                    )));
                }
            }
            let a = index(&axes[t], s.from_m[t])?;
            let b = index(&axes[t], s.to_m[t])?;
            for j in a.min(b)..a.max(b) {
                poll(cx, edges.len())?;
                if edges.insert((d, line, j), i).is_some() {
                    return Err(invalid(format!(
                        "duplicate boundary or contact at segment {i}"
                    )));
                }
            }
        }
        let reference_k = reference.ok_or_else(|| invalid("no bath or fixed temperature"))?;
        let mut parent: Vec<_> = (0..4 * nx * ny).collect();
        let mut traces = Vec::new();
        for d in 0..2 {
            let t = 1 - d;
            let cell = |i: usize, j: usize| if d == 0 { i + nx * j } else { j + nx * i };
            for line in 0..=dim[d] {
                for j in 0..dim[t] {
                    poll(cx, line * dim[t] + j)?;
                    let edge = |c: usize, side: usize| [4 * c + side, 4 * c + side + (1 << t)];
                    let left = (line > 0).then(|| edge(cell(line - 1, j), 1 << d));
                    let right = (line < dim[d]).then(|| edge(cell(line, j), 0));
                    if let Some(&segment) = edges.get(&(d, line, j)) {
                        if let (Some(a), Some(b)) = (left, right)
                            && material[a[0] / 4] == material[b[0] / 4]
                        {
                            return Err(invalid(format!(
                                "contact {segment} lies inside one region"
                            )));
                        }
                        traces.push(Trace {
                            segment,
                            length: axes[t][j + 1] - axes[t][j],
                            side: left.or(right).expect("one side in section"),
                            opposite: left.and(right),
                        });
                    } else if let (Some(a), Some(b)) = (left, right) {
                        for k in 0..2 {
                            let x = root(&mut parent, a[k]);
                            let y = root(&mut parent, b[k]);
                            parent[x.max(y)] = x.min(y);
                        }
                    } else {
                        return Err(invalid(format!(
                            "uncovered exterior edge on axis {d}, line {line}, cell {j}"
                        )));
                    }
                }
            }
        }
        let mut nodes = vec![usize::MAX; parent.len()];
        let mut node_count = 0;
        for i in 0..nodes.len() {
            poll(cx, i)?;
            let representative = root(&mut parent, i);
            if i == representative {
                nodes[i] = node_count;
                node_count += 1;
            } else {
                nodes[i] = nodes[representative];
            }
        }
        for (i, e) in traces.iter_mut().enumerate() {
            poll(cx, i)?;
            e.side = e.side.map(|v| nodes[v]);
            e.opposite = e.opposite.map(|s| s.map(|v| nodes[v]));
            if e.opposite == Some(e.side) {
                return Err(invalid(format!(
                    "both ends of contact {} are tied, refine its spacing",
                    e.segment
                )));
            }
        }
        let mut mesh = Mesh {
            input: self,
            axes,
            material,
            nodes,
            traces,
            probes: Vec::new(),
            reference_k,
            node_count,
        };
        for (i, p) in self.probes.iter().enumerate() {
            poll(cx, i)?;
            let stencil = mesh.locate(p)?;
            mesh.probes.push(stencil);
        }
        checkpoint(cx, "plane-conduction", node_count)?;
        Ok(mesh)
    }
}

impl Mesh<'_> {
    /// Distinct nodes after merging across continuous interfaces.
    pub fn nodes(&self) -> usize {
        self.node_count
    }

    /// Two linear triangles per grid rectangle.
    pub fn triangles(&self) -> usize {
        2 * self.material.len()
    }

    fn locate(&self, probe: &Probe) -> Result<Stencil, ConductionError> {
        let candidates = |d: usize| {
            let p = probe.point_m[d];
            let a = &self.axes[d];
            let first = a.partition_point(|&v| v < p).saturating_sub(1);
            let end = a.partition_point(|&v| v <= p).min(a.len() - 1);
            first..end
        };
        let mut result: Option<Stencil> = None;
        for y in candidates(1) {
            for x in candidates(0) {
                let cell = y * (self.axes[0].len() - 1) + x;
                if probe.region.is_some_and(|r| r != self.material[cell]) {
                    continue;
                }
                let [u, v] = std::array::from_fn(|d| {
                    let a = &self.axes[d];
                    let i = [x, y][d];
                    (probe.point_m[d] - a[i]) / (a[i + 1] - a[i])
                });
                let node = |i: usize| self.nodes[4 * cell + i];
                let mut stencil = if u + v <= 1.0 {
                    [(node(0), 1.0 - (u + v)), (node(1), u), (node(2), v)]
                } else {
                    [
                        (node(3), u + v - 1.0),
                        (node(2), 1.0 - u),
                        (node(1), 1.0 - v),
                    ]
                };
                // On a continuous edge both incident triangles have the
                // same support. A jump has two different sets of nodes.
                for entry in &mut stencil {
                    if entry.1 == 0.0 {
                        entry.0 = usize::MAX;
                    }
                }
                stencil.sort_by_key(|p| p.0);
                if let Some(previous) = result
                    && previous.map(|p: (usize, f64)| p.0) != stencil.map(|p| p.0)
                {
                    return Err(invalid("probe lies on a contact, select its region"));
                }
                result = Some(stencil);
            }
        }
        result.ok_or_else(|| invalid("probe is outside the section or its selected region"))
    }

    /// Use the three nonzero basis functions of a right P1 triangle. The
    /// fourth basis has zero gradient. The measure is area per unit depth.
    fn bulk(&self, cx: &Cx<'_>, matrix: &mut Coo) -> Result<(), ConductionError> {
        let nx = self.axes[0].len() - 1;
        for (c, &region) in self.material.iter().enumerate() {
            poll(cx, c)?;
            let dx = self.axes[0][c % nx + 1] - self.axes[0][c % nx];
            let dy = self.axes[1][c / nx + 1] - self.axes[1][c / nx];
            let k = self.input.regions[region].conductivity_w_m_k;
            let grad = [
                [-dx.recip(), -dy.recip(), 0.0],
                [dx.recip(), 0.0, 0.0],
                [0.0, dy.recip(), 0.0],
                [0.0; 3],
            ];
            let block = element::stiffness(
                dx * dy * 0.5,
                &grad,
                &[[k, 0.0, 0.0], [0.0, k, 0.0], [0.0, 0.0, k]],
            );
            if !positive(block[1][1]) || !positive(block[2][2]) {
                return Err(invalid("unrepresentable triangular conductance"));
            }
            // Inverting both axes on the other half preserves stiffness.
            for local in [[0, 1, 2], [3, 2, 1]] {
                let ids = local.map(|i| self.nodes[4 * c + i]);
                for a in 0..3 {
                    for b in 0..3 {
                        if block[a][b] != 0.0 {
                            matrix.push(ids[a], ids[b], block[a][b]);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Solve in temperature differences to keep a common Kelvin offset
    /// out of the load, the residual test and the boundary reactions.
    pub fn solve(&self, cx: &Cx<'_>) -> Result<Solution, ConductionError> {
        poll(cx, 0)?;
        let n = self.nodes();
        let mut matrix = Coo::with_capacity(n, n, self.triangles() * 7);
        self.bulk(cx, &mut matrix)?;
        let mut load = vec![0.0; n];
        let mut prescribed = vec![(0.0, 0usize); n];
        for (i, edge) in self.traces.iter().enumerate() {
            poll(cx, i)?;
            let a = edge.side;
            let h = match self.input.segments[edge.segment].condition {
                Condition::Insulated => continue,
                Condition::Fixed { temperature_k } => {
                    for v in a {
                        prescribed[v].0 += temperature_k - self.reference_k;
                        prescribed[v].1 += 1;
                    }
                    continue;
                }
                Condition::Film {
                    coefficient_w_m2_k,
                    bath_k,
                } => {
                    for v in a {
                        load[v] +=
                            coefficient_w_m2_k * edge.length * 0.5 * (bath_k - self.reference_k);
                    }
                    coefficient_w_m2_k
                }
                Condition::Contact { resistance_m2_k_w } => resistance_m2_k_w.recip(),
            };
            // Integral of two linear trace functions, L/6 [[2,1],[1,2]].
            if !positive(h * edge.length / 6.0) {
                return Err(invalid("unrepresentable line conductance"));
            }
            for j in 0..2 {
                for k in 0..2 {
                    let w = h * edge.length / if j == k { 3.0 } else { 6.0 };
                    matrix.push(a[j], a[k], w);
                    if let Some(b) = edge.opposite {
                        matrix.push(b[j], b[k], w);
                        matrix.push(a[j], b[k], -w);
                        matrix.push(b[j], a[k], -w);
                    }
                }
            }
        }
        // A fixed-temperature corner shared by two segments takes their
        // mean. Its reaction is apportioned once across those segments.
        let fixed: Vec<_> = prescribed
            .iter()
            .enumerate()
            .filter(|(_, p)| p.1 != 0)
            .map(|(i, &(sum, count))| (i, sum / count as f64))
            .collect();
        let dofs = DofMap::from_ordered_fixed(&fixed, n)?;
        let matrix = matrix.assemble();
        if matrix.values().iter().chain(&load).any(|v| !v.is_finite()) {
            return Err(invalid("non-finite operator or boundary load"));
        }
        let (delta, iterations, relative_residual) = if dofs.n() == 0 {
            (dofs.scatter(&[]), 0, 0.0)
        } else {
            let (reduced, mut rhs) = reduce_matrix_and_lift(&matrix, &dofs);
            for (r, &v) in rhs.iter_mut().zip(dofs.free()) {
                *r += load[v];
            }
            let (free, proof) =
                crate::adjoint::second_order::solve(cx, &reduced, &rhs, self.input.linear)
                    .map_err(|e| match e {
                        ConductionError::Cancelled { at, .. } => ConductionError::Cancelled {
                            stage: "plane-conduction",
                            at,
                        },
                        e => e,
                    })?;
            (
                dofs.scatter(&free),
                proof.iterations,
                proof.relative_residual,
            )
        };
        if delta.iter().any(|t| !positive(self.reference_k + t)) {
            return Err(invalid("solution outside positive finite Kelvin"));
        }
        let mut applied = vec![0.0; n];
        matrix.spmv(&delta, &mut applied);
        let mut flows = vec![0.0; self.input.segments.len()];
        let mean = |v: [usize; 2]| (delta[v[0]] + delta[v[1]]) * 0.5;
        for (i, e) in self.traces.iter().enumerate() {
            poll(cx, i)?;
            flows[e.segment] += match self.input.segments[e.segment].condition {
                Condition::Insulated => 0.0,
                Condition::Fixed { .. } => e
                    .side
                    .iter()
                    .map(|&v| (load[v] - applied[v]) / prescribed[v].1 as f64)
                    .sum(),
                Condition::Film {
                    coefficient_w_m2_k,
                    bath_k,
                } => coefficient_w_m2_k * e.length * (mean(e.side) - (bath_k - self.reference_k)),
                Condition::Contact { resistance_m2_k_w } => {
                    e.length * (mean(e.side) - mean(e.opposite.expect("interior trace")))
                        / resistance_m2_k_w
                }
            };
        }
        let balance_w_m: f64 = self
            .input
            .segments
            .iter()
            .zip(&flows)
            .filter(|(s, _)| !matches!(s.condition, Condition::Contact { .. }))
            .map(|(_, q)| *q)
            .sum();
        if !balance_w_m.is_finite() || flows.iter().any(|v| !v.is_finite()) {
            return Err(invalid("non-finite boundary flow"));
        }
        let mut temperatures_k = Vec::with_capacity(self.probes.len());
        for (i, stencil) in self.probes.iter().enumerate() {
            poll(cx, i)?;
            let dt: f64 = stencil
                .iter()
                .filter(|p| p.1 != 0.0)
                .map(|&(v, w)| w * delta[v])
                .sum();
            if !positive(self.reference_k + dt) {
                return Err(invalid("invalid probe temperature"));
            }
            temperatures_k.push(self.reference_k + dt);
        }
        checkpoint(cx, "plane-conduction", n)?;
        Ok(Solution {
            nodes: n,
            triangles: self.triangles(),
            iterations,
            relative_residual,
            balance_w_m,
            flows_w_m: flows,
            temperatures_k,
        })
    }
}
