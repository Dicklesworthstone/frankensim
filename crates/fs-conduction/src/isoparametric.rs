//! Steady conduction with constant conductivities on isoparametric elements of any shape and order.
//!
//! [`mod@crate::solve`] works on linear tetrahedra, where the gradient of each shape function is one
//! constant. Here an element is its nodes and a rule: the shape functions, and their derivatives along
//! the reference coordinates, at the points of a quadrature on the reference element. A 10-node
//! tetrahedron, a brick of 8 or 20 nodes and a linear tetrahedron differ in nothing else.
//!
//! For every node `a` with shape function `N_a`,
//!
//! ```text
//!   Σ_b [ ∫ k ∇N_a·∇N_b dV + ∫ h N_a N_b dA ] T_b
//!       = ∫ N_a s dV + ∫ N_a (h T_s + q) dA + Q_a
//! ```
//!
//! with the heat `s` generated per volume, a film `h` to a sink at `T_s`, the flux `q` into the part and
//! the heat `Q_a` put in at the node. A node with a prescribed temperature gives up its equation, and
//! what is left over in it is the heat that enters there. The equations take temperature differences
//! only, so any temperature scale and any consistent set of units will do.
//!
//! The error of the mesh is not estimated here. The accuracy of the integrals is that of the rules the
//! caller gives.

use std::collections::BTreeMap;

use fs_exec::Cx;
use fs_solver::{CheckedCgConfig, CheckedCgError, checked_cg};
use fs_sparse::{Coo, Csr};

use crate::ConductionError;
use crate::solve::{SymmetricCsrRef, spd_preconditioner};

/// One point of a quadrature on a reference element with `D` coordinates.
#[derive(Debug, Clone, PartialEq)]
pub struct RulePoint<const D: usize> {
    /// Each node's shape function at the point.
    pub shapes: Vec<f64>,
    /// Its derivatives along the reference coordinates.
    pub derivatives: Vec<[f64; D]>,
    /// The point's weight.
    pub weight: f64,
}

/// The area of a face and the integral of a nodal field over it.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FaceIntegral {
    /// Area of the face.
    pub area: f64,
    /// Integral over the face of the field its shape functions give.
    pub field: f64,
}

/// Accuracy and work limits of [`IsoparametricHeat::solve`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IsoparametricSolve {
    /// The relative residual aimed at.
    pub goal: f64,
    /// The largest relative residual taken as solved, where rounding keeps the goal out of reach.
    pub limit: f64,
    /// Iterations of the linear solve, corrections included.
    pub maximum_iterations: usize,
}

/// The temperatures, and the heat that enters at each node.
#[derive(Debug, Clone, PartialEq)]
pub struct IsoparametricSolution {
    /// Temperature of each node.
    pub temperature: Vec<f64>,
    /// Conduction and film heat out of each node less the heat put in there. At a node with a
    /// prescribed temperature this is the heat that enters through it; elsewhere it is what the linear
    /// solve left over.
    pub heat_in: Vec<f64>,
    /// Iterations of the linear solve.
    pub iterations: usize,
    /// Recomputed relative residual of the linear solve.
    pub residual: f64,
}

/// The equations of one part, gathered element by element and face by face.
#[derive(Debug, Clone)]
pub struct IsoparametricHeat {
    positions: Vec<[f64; 3]>,
    matrix: Coo,
    /// Heat put in at each node, films included at the temperature of their sink.
    load: Vec<f64>,
    /// `∫ h N_a dA`: the film conductance of each node, the row sum of the matrix.
    film: Vec<f64>,
    /// A node of the same connected piece, itself at the piece's root. `usize::MAX`: in no element.
    piece: Vec<usize>,
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn finite(field: &'static str, value: f64) -> Result<f64, ConductionError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(ConductionError::NonFinite {
            field,
            bits: value.to_bits(),
        })
    }
}

fn poll(cx: &Cx<'_>, stage: &'static str, at: usize) -> Result<(), ConductionError> {
    cx.checkpoint()
        .map_err(|_| ConductionError::Cancelled { stage, at })
}

impl IsoparametricHeat {
    /// No elements yet on the nodes at `positions`.
    ///
    /// # Errors
    /// [`ConductionError::NonFinite`] for a coordinate that is not finite.
    pub fn new(positions: Vec<[f64; 3]>) -> Result<Self, ConductionError> {
        for value in positions.iter().flatten() {
            finite("node position", *value)?;
        }
        let nodes = positions.len();
        Ok(Self {
            positions,
            matrix: Coo::new(nodes, nodes),
            load: vec![0.0; nodes],
            film: vec![0.0; nodes],
            piece: vec![usize::MAX; nodes],
        })
    }

    /// Nodes and rule must belong together, and each node must exist.
    fn admit<const D: usize>(
        &self,
        nodes: &[usize],
        rule: &[RulePoint<D>],
    ) -> Result<(), ConductionError> {
        let what = if let Some(node) = nodes.iter().find(|node| **node >= self.positions.len()) {
            format!(
                "an element or face names node {node} of {}",
                self.positions.len()
            )
        } else if rule.is_empty()
            || rule.iter().any(|point| {
                point.shapes.len() != nodes.len() || point.derivatives.len() != nodes.len()
            })
        {
            format!(
                "a rule does not fit an element or face of {} nodes",
                nodes.len()
            )
        } else {
            return Ok(());
        };
        Err(ConductionError::Mesh {
            what,
            fix: "give each element its nodes and the rule of its own kind".to_owned(),
        })
    }

    /// Position derivatives along the `D` reference coordinates at a point of a rule. Positions are
    /// taken from the first node, so that a part far from the origin loses nothing.
    fn tangents<const D: usize>(&self, nodes: &[usize], point: &RulePoint<D>) -> [[f64; 3]; D] {
        let origin = self.positions[nodes[0]];
        let mut out = [[0.0; 3]; D];
        for (node, along) in nodes.iter().zip(&point.derivatives) {
            let at = self.positions[*node];
            for (tangent, along) in out.iter_mut().zip(along) {
                for c in 0..3 {
                    tangent[c] += along * (at[c] - origin[c]);
                }
            }
        }
        out
    }

    fn root(&self, mut node: usize) -> usize {
        while self.piece[node] != node {
            node = self.piece[node];
        }
        node
    }

    /// Put the symmetric matrix `local`, given by its rows, into the equations of `nodes`.
    fn stage(&mut self, nodes: &[usize], local: &[f64]) {
        for (row, a) in nodes.iter().enumerate() {
            for (column, b) in nodes.iter().enumerate() {
                self.matrix.push(*a, *b, local[row * nodes.len() + column]);
            }
        }
    }

    /// Element number `element` of the caller, with its conductivity and the heat generated per volume
    /// in it. Returns its volume.
    ///
    /// # Errors
    /// [`ConductionError::DegenerateElement`] where the map from the reference element is flat or
    /// turned inside out at a point of the rule, [`ConductionError::Conductivity`] unless the
    /// conductivity is above zero, and refusals of numbers and nodes that do not fit.
    pub fn element(
        &mut self,
        cx: &Cx<'_>,
        element: usize,
        nodes: &[usize],
        rule: &[RulePoint<3>],
        conductivity: f64,
        generation: f64,
    ) -> Result<f64, ConductionError> {
        poll(cx, "isoparametric-elements", element)?;
        self.admit(nodes, rule)?;
        if !(conductivity.is_finite() && conductivity > 0.0) {
            return Err(ConductionError::Conductivity {
                what: format!("the conductivity {conductivity} is not above zero"),
            });
        }
        finite("heat generation", generation)?;
        let width = nodes.len();
        let mut local = vec![0.0; width * width];
        let mut gradients = vec![[0.0; 3]; width];
        let mut volume = 0.0;
        for point in rule {
            let [u, v, w] = self.tangents(nodes, point);
            // The gradient of reference coordinate i is the cross product of the other two
            // tangents over the determinant.
            let across = [cross(v, w), cross(w, u), cross(u, v)];
            let determinant = dot(u, across[0]);
            if !(determinant.is_finite() && determinant > 0.0) {
                return Err(ConductionError::DegenerateElement {
                    element,
                    signed_volume: determinant,
                });
            }
            for (gradient, along) in gradients.iter_mut().zip(&point.derivatives) {
                for c in 0..3 {
                    gradient[c] = (along[0] * across[0][c]
                        + along[1] * across[1][c]
                        + along[2] * across[2][c])
                        / determinant;
                }
            }
            let size = determinant * point.weight;
            volume += size;
            for a in 0..width {
                for b in a..width {
                    local[a * width + b] += conductivity * size * dot(gradients[a], gradients[b]);
                }
            }
            for (node, shape) in nodes.iter().zip(&point.shapes) {
                self.load[*node] += generation * size * shape;
            }
        }
        for a in 0..width {
            for b in 0..a {
                local[a * width + b] = local[b * width + a];
            }
        }
        self.stage(nodes, &local);
        for node in nodes {
            if self.piece[*node] == usize::MAX {
                self.piece[*node] = *node;
            }
            let (one, other) = (self.root(nodes[0]), self.root(*node));
            // The lower number becomes the root, whatever the order of the elements.
            self.piece[one.max(other)] = one.min(other);
            self.piece[*node] = one.min(other);
        }
        Ok(volume)
    }

    /// Walk the points of a face: its shape functions and the area each point stands for.
    fn over_face(
        &self,
        nodes: &[usize],
        rule: &[RulePoint<2>],
        mut visit: impl FnMut(&[f64], f64),
    ) -> Result<(), ConductionError> {
        self.admit(nodes, rule)?;
        for point in rule {
            let [s, t] = self.tangents(nodes, point);
            let normal = cross(s, t);
            visit(
                &point.shapes,
                fs_math::det::sqrt(dot(normal, normal)) * point.weight,
            );
        }
        Ok(())
    }

    /// A film on one face: `coefficient` times the difference between the surface and the sink leaves
    /// through each unit of area.
    ///
    /// # Errors
    /// [`ConductionError::Config`] for a coefficient below zero, and refusals of numbers and nodes that
    /// do not fit.
    pub fn film(
        &mut self,
        nodes: &[usize],
        rule: &[RulePoint<2>],
        coefficient: f64,
        sink: f64,
    ) -> Result<(), ConductionError> {
        if !(coefficient.is_finite() && coefficient >= 0.0) {
            return Err(ConductionError::Config {
                parameter: "film coefficient",
                what: format!("{coefficient} is below zero or not a number"),
            });
        }
        finite("film sink temperature", sink)?;
        let width = nodes.len();
        let mut local = vec![0.0; width * width];
        let mut row = vec![0.0; width];
        self.over_face(nodes, rule, |shapes, area| {
            for a in 0..width {
                row[a] += coefficient * area * shapes[a];
                for b in 0..width {
                    local[a * width + b] += coefficient * area * (shapes[a] * shapes[b]);
                }
            }
        })?;
        self.stage(nodes, &local);
        for (node, conductance) in nodes.iter().zip(row) {
            self.film[*node] += conductance;
            self.load[*node] += conductance * sink;
        }
        Ok(())
    }

    /// A flux `into` the part through each unit of area of one face.
    ///
    /// # Errors
    /// Refusals of numbers and nodes that do not fit.
    pub fn flux(
        &mut self,
        nodes: &[usize],
        rule: &[RulePoint<2>],
        into: f64,
    ) -> Result<(), ConductionError> {
        finite("surface flux", into)?;
        let mut row = vec![0.0; nodes.len()];
        self.over_face(nodes, rule, |shapes, area| {
            for (sum, shape) in row.iter_mut().zip(shapes) {
                *sum += into * area * shape;
            }
        })?;
        for (node, heat) in nodes.iter().zip(row) {
            self.load[*node] += heat;
        }
        Ok(())
    }

    /// Heat put in at one node.
    ///
    /// # Errors
    /// A node that does not exist, or a heat that is not finite.
    pub fn node_heat(&mut self, node: usize, heat: f64) -> Result<(), ConductionError> {
        finite("heat at a node", heat)?;
        let nodes = self.positions.len();
        let load = self
            .load
            .get_mut(node)
            .ok_or_else(|| ConductionError::Mesh {
                what: format!("heat is put in at node {node} of {nodes}"),
                fix: "name a node of the mesh".to_owned(),
            })?;
        *load += heat;
        Ok(())
    }

    /// The area of a face and the integral over it of the nodal field `values`.
    ///
    /// # Errors
    /// Nodes that do not fit the rule or the field.
    pub fn over(
        &self,
        nodes: &[usize],
        rule: &[RulePoint<2>],
        values: &[f64],
    ) -> Result<FaceIntegral, ConductionError> {
        if values.len() != self.positions.len() {
            return Err(ConductionError::FieldLength {
                field: "nodal field",
                expected: self.positions.len(),
                found: values.len(),
            });
        }
        let mut out = FaceIntegral::default();
        self.over_face(nodes, rule, |shapes, area| {
            let value: f64 = nodes
                .iter()
                .zip(shapes)
                .map(|(node, shape)| shape * values[*node])
                .sum();
            out.area += area;
            out.field += area * value;
        })?;
        Ok(out)
    }

    /// Every node must belong to an element, and every connected piece must hold a prescribed
    /// temperature or a film, without which its level is open.
    fn anchored(&self, prescribed: &BTreeMap<usize, f64>) -> Result<(), ConductionError> {
        if let Some(node) = self.piece.iter().position(|piece| *piece == usize::MAX) {
            return Err(ConductionError::Mesh {
                what: format!("node {node} belongs to no element"),
                fix: "leave nodes without an element out of the mesh".to_owned(),
            });
        }
        let mut held = vec![false; self.piece.len()];
        for node in 0..self.piece.len() {
            if self.film[node] > 0.0 || prescribed.contains_key(&node) {
                held[self.root(node)] = true;
            }
        }
        if (0..self.piece.len()).any(|node| self.piece[node] == node && !held[node]) {
            return Err(ConductionError::SingularPureNeumann);
        }
        Ok(())
    }

    /// The temperatures with the nodes of `prescribed` held at theirs.
    ///
    /// # Errors
    /// [`ConductionError::SingularPureNeumann`] when a connected piece has neither a prescribed
    /// temperature nor a film, [`ConductionError::LinearSolveFailed`] when the residual stays above
    /// `config.limit`, [`ConductionError::Cancelled`], and refusals of prescribed nodes and values that
    /// do not fit.
    pub fn solve(
        &self,
        cx: &Cx<'_>,
        prescribed: &BTreeMap<usize, f64>,
        config: IsoparametricSolve,
    ) -> Result<IsoparametricSolution, ConductionError> {
        let nodes = self.positions.len();
        for (node, value) in prescribed {
            finite("prescribed temperature", *value)?;
            if *node >= nodes {
                return Err(ConductionError::Mesh {
                    what: format!("a temperature is prescribed at node {node} of {nodes}"),
                    fix: "name a node of the mesh".to_owned(),
                });
            }
        }
        if !(config.limit.is_finite() && config.goal > 0.0 && config.limit >= config.goal) {
            return Err(ConductionError::Config {
                parameter: "linear solve",
                what: "the goal must be above zero and not above the limit".to_owned(),
            });
        }
        self.anchored(prescribed)?;
        poll(cx, "isoparametric-matrix", 0)?;
        let matrix = self.matrix.assemble();
        // Solve for the difference from one level: a uniform temperature conducts nothing, and
        // leaving it in would bury small differences under its rounding.
        let level = if prescribed.is_empty() {
            let (heat, conductance) = self
                .load
                .iter()
                .zip(&self.film)
                .filter(|(_, film)| **film > 0.0)
                .fold((0.0, 0.0), |sum, (heat, film)| (sum.0 + heat, sum.1 + film));
            finite("mean sink temperature", heat / conductance)?
        } else {
            prescribed.values().sum::<f64>() / prescribed.len() as f64
        };
        let load: Vec<f64> = self
            .load
            .iter()
            .zip(&self.film)
            .map(|(heat, film)| heat - film * level)
            .collect();
        let mut change = vec![0.0; nodes];
        for (node, value) in prescribed {
            change[*node] = value - level;
        }
        let mut flow = vec![0.0; nodes];
        matrix.spmv(&change, &mut flow);
        let free: Vec<usize> = (0..nodes)
            .filter(|node| !prescribed.contains_key(node))
            .collect();
        let (mut iterations, mut residual) = (0, 0.0);
        if !free.is_empty() {
            let right: Vec<f64> = free.iter().map(|node| load[*node] - flow[*node]).collect();
            let reduced = principal(&matrix, &free);
            let solved = checked_cg(
                &SymmetricCsrRef(&reduced),
                &spd_preconditioner(&reduced),
                &right,
                CheckedCgConfig {
                    tolerance: config.goal,
                    max_iterations: config.maximum_iterations,
                    max_corrections: 4,
                },
                |at| poll(cx, "isoparametric-cg", at),
            )
            .map_err(|error| match error {
                CheckedCgError::Interrupted(error) => error,
                CheckedCgError::InvalidInput(what) => ConductionError::Config {
                    parameter: "linear solve",
                    what: what.to_owned(),
                },
            })?;
            iterations = solved.report.iters;
            residual = solved.report.rel_residual;
            if residual.is_nan() || residual > config.limit {
                return Err(ConductionError::LinearSolveFailed {
                    iteration: 0,
                    krylov_iterations: iterations,
                    true_relative_residual: residual,
                    tolerance: config.limit,
                });
            }
            for (node, value) in free.iter().zip(&solved.x) {
                change[*node] = *value;
            }
            matrix.spmv(&change, &mut flow);
        }
        let temperature = (0..nodes)
            .map(|node| {
                prescribed
                    .get(&node)
                    .copied()
                    .unwrap_or(level + change[node])
            })
            .collect();
        Ok(IsoparametricSolution {
            temperature,
            heat_in: flow
                .iter()
                .zip(&load)
                .map(|(flow, load)| flow - load)
                .collect(),
            iterations,
            residual,
        })
    }
}

/// The rows and columns of `matrix` at the increasing indices `keep`.
fn principal(matrix: &Csr, keep: &[usize]) -> Csr {
    let mut place = vec![usize::MAX; matrix.nrows()];
    for (at, node) in keep.iter().enumerate() {
        place[*node] = at;
    }
    let mut starts = Vec::with_capacity(keep.len() + 1);
    let (mut columns, mut values) = (Vec::new(), Vec::new());
    starts.push(0);
    for node in keep {
        let (row, entries) = matrix.row(*node);
        for (column, value) in row.iter().zip(entries) {
            if place[*column] != usize::MAX {
                columns.push(place[*column]);
                values.push(*value);
            }
        }
        starts.push(columns.len());
    }
    Csr::from_parts(keep.len(), keep.len(), starts, columns, values)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bc::{ThermalBc, ThermalBoundaryBuilder};
    use crate::field::ScalarField;
    use crate::fixtures::box_grid;
    use crate::material::ConductivityModel;
    use crate::mesh::ConductionMesh;
    use crate::solve::{
        ConductionProblem, InitialGuess, LinearConfig, Nonlinearity, SolveConfig, StopRule, solve,
    };
    use fs_alloc::{ArenaConfig, ArenaPool};
    use fs_exec::{Budget, CancelGate, ExecMode, StreamKey};

    const CONFIG: IsoparametricSolve = IsoparametricSolve {
        goal: 1e-12,
        limit: 1e-9,
        maximum_iterations: 5_000,
    };

    fn with_cx<R>(gate: &CancelGate, f: impl FnOnce(&Cx<'_>) -> R) -> R {
        ArenaPool::new(ArenaConfig::default()).scope(|arena| {
            let key = StreamKey {
                seed: 7,
                kernel_id: 7,
                tile: 0,
                iteration: 0,
            };
            f(&Cx::new(
                gate,
                arena,
                key,
                Budget::INFINITE,
                ExecMode::Deterministic,
            ))
        })
    }

    /// The linear tetrahedron: constant derivatives, so its midpoint is enough.
    fn tetrahedron() -> Vec<RulePoint<3>> {
        vec![RulePoint {
            shapes: vec![0.25; 4],
            derivatives: vec![
                [-1.0, -1.0, -1.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            weight: 1.0 / 6.0,
        }]
    }

    /// The linear triangle with the midpoints of its edges, exact for a product of two shapes.
    fn triangle() -> Vec<RulePoint<2>> {
        [[0.5, 0.5, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5]]
            .map(|shapes| RulePoint {
                shapes: shapes.to_vec(),
                derivatives: vec![[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]],
                weight: 1.0 / 6.0,
            })
            .to_vec()
    }

    /// The tetrahedra of a box, each turned so that its volume is above zero.
    fn turned(tets: &[[u32; 4]], positions: &[[f64; 3]]) -> Vec<[usize; 4]> {
        tets.iter()
            .map(|tet| {
                let mut nodes = tet.map(|node| node as usize);
                let edge = |k: usize| -> [f64; 3] {
                    core::array::from_fn(|c| positions[nodes[k]][c] - positions[nodes[0]][c])
                };
                if dot(edge(1), cross(edge(2), edge(3))) < 0.0 {
                    nodes.swap(2, 3);
                }
                nodes
            })
            .collect()
    }

    /// G3: on linear tetrahedra this is the discretisation of [`mod@crate::solve`]. A box held at
    /// 350 on one end, with a film on the other, a flux into its top and heat generated inside, has
    /// the same temperature at every node either way, and the same heat enters through the held end.
    #[test]
    fn linear_tetrahedra_give_the_answer_of_the_tetrahedral_solver() {
        let extent = [0.3, 0.2, 0.1];
        let (complex, positions) = box_grid([6, 4, 3], extent);
        let (k, h, sink, into, generation) = (12.0, 40.0, 290.0, 900.0, 5.0e4);
        let tets = turned(&complex.tets, &positions);
        let mesh = ConductionMesh::new(complex, positions.clone()).unwrap();
        let on = |vertices: [u32; 3], axis: usize, at: f64| {
            vertices
                .iter()
                .all(|vertex| (positions[*vertex as usize][axis] - at).abs() < 1e-12)
        };
        let boundary = ThermalBoundaryBuilder::new(&mesh)
            .region(
                "held",
                |face| on(face.vertices, 0, 0.0),
                ThermalBc::Dirichlet {
                    temperature: ScalarField::Uniform(350.0),
                },
            )
            .unwrap()
            .region(
                "film",
                |face| on(face.vertices, 0, extent[0]),
                ThermalBc::robin(h, sink).unwrap(),
            )
            .unwrap()
            .region(
                "flux",
                |face| on(face.vertices, 2, extent[2]),
                ThermalBc::neumann(-into).unwrap(),
            )
            .unwrap()
            .adiabatic_remainder()
            .finish()
            .unwrap();
        let material = ConductivityModel::isotropic_declared(k).unwrap();
        let source = ScalarField::Uniform(generation);
        let gate = CancelGate::new_clock_free();
        let (reference, own, film, volume) = with_cx(&gate, |cx| {
            let reference = solve(
                cx,
                ConductionProblem {
                    mesh: &mesh,
                    boundary: &boundary,
                    material: &material,
                    element_materials: None,
                    source: &source,
                },
                SolveConfig {
                    nonlinearity: Nonlinearity::FixedPoint {
                        relaxation: 1.0,
                        max_backtracks: 8,
                    },
                    stop: StopRule {
                        residual_rtol: 1e-11,
                        residual_atol: 1e-24,
                        step_atol: 0.0,
                        max_iterations: 12,
                    },
                    linear: LinearConfig {
                        tolerance: 1e-13,
                        max_iterations: 20_000,
                        restart: 60,
                    },
                    initial: InitialGuess::DirichletMean,
                },
            )
            .unwrap();
            let mut heat = IsoparametricHeat::new(positions.clone()).unwrap();
            let mut volume = 0.0;
            for (element, nodes) in tets.iter().enumerate() {
                volume += heat
                    .element(cx, element, nodes, &tetrahedron(), k, generation)
                    .unwrap();
            }
            let mut films = Vec::new();
            for face in mesh.boundary() {
                let nodes = face.vertices.map(|node| node as usize);
                if on(face.vertices, 0, extent[0]) {
                    heat.film(&nodes, &triangle(), h, sink).unwrap();
                    films.push(nodes);
                }
                if on(face.vertices, 2, extent[2]) {
                    heat.flux(&nodes, &triangle(), into).unwrap();
                }
            }
            let held = (0..positions.len())
                .filter(|node| positions[*node][0].abs() < 1e-12)
                .map(|node| (node, 350.0))
                .collect();
            let own = heat.solve(cx, &held, CONFIG).unwrap();
            let film: f64 = films
                .iter()
                .map(|nodes| {
                    let face = heat.over(nodes, &triangle(), &own.temperature).unwrap();
                    h * (face.field - sink * face.area)
                })
                .sum();
            (reference, own, film, volume)
        });
        let miss = reference
            .temperature
            .iter()
            .zip(&own.temperature)
            .map(|(one, other)| (one - other).abs())
            .fold(0.0, f64::max);
        assert!(miss < 1e-8, "the temperatures differ by up to {miss}");
        assert!((volume - 0.006).abs() < 1e-15, "volume {volume}");
        // Everything put in, and what enters through the held end, leaves through the film.
        let entering: f64 = own.heat_in.iter().sum();
        let put_in = generation * volume + into * extent[0] * extent[1];
        assert!(
            (entering + put_in - film).abs() < 1e-7 * film.abs(),
            "{entering} + {put_in} against {film}"
        );
        assert!(
            (entering - reference.report.energy.dirichlet_in_w).abs() < 1e-7 * put_in,
            "{entering} against {}",
            reference.report.energy.dirichlet_in_w
        );
    }

    /// A piece whose level nothing fixes is refused, also beside one that is held; so are an element
    /// turned inside out and a request to stop.
    #[test]
    fn what_has_no_answer_is_refused() {
        let positions = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [5.0, 0.0, 0.0],
            [6.0, 0.0, 0.0],
            [5.0, 1.0, 0.0],
            [5.0, 0.0, 1.0],
        ];
        let gate = CancelGate::new_clock_free();
        with_cx(&gate, |cx| {
            let mut heat = IsoparametricHeat::new(positions.clone()).unwrap();
            heat.element(cx, 0, &[0, 1, 2, 3], &tetrahedron(), 2.0, 0.0)
                .unwrap();
            let held = BTreeMap::from([(0, 20.0)]);
            assert!(matches!(
                heat.solve(cx, &held, CONFIG),
                Err(ConductionError::Mesh { .. })
            ));
            heat.element(cx, 1, &[4, 5, 6, 7], &tetrahedron(), 2.0, 0.0)
                .unwrap();
            assert!(matches!(
                heat.solve(cx, &held, CONFIG),
                Err(ConductionError::SingularPureNeumann)
            ));
            // A film on the second piece sets its level: each piece is at its own temperature.
            heat.film(&[4, 5, 7], &triangle(), 3.0, 60.0).unwrap();
            let both = heat.solve(cx, &held, CONFIG).unwrap();
            for (node, value) in both.temperature.iter().enumerate() {
                let expected = if node < 4 { 20.0 } else { 60.0 };
                assert!((value - expected).abs() < 1e-9, "node {node}: {value}");
            }
            assert!(matches!(
                heat.element(cx, 2, &[0, 2, 1, 3], &tetrahedron(), 2.0, 0.0),
                Err(ConductionError::DegenerateElement { element: 2, .. })
            ));
        });
        gate.request();
        with_cx(&gate, |cx| {
            let mut heat = IsoparametricHeat::new(positions).unwrap();
            assert!(matches!(
                heat.element(cx, 0, &[0, 1, 2, 3], &tetrahedron(), 2.0, 0.0),
                Err(ConductionError::Cancelled { .. })
            ));
        });
    }
}
