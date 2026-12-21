//! Moving transverse forces, bending moments, and finite-patch ports on a flat plate.
//!
//! A located stencil uses the containing triangle's P1 barycentric weights for
//! all three nodal fields `(w, wx, wy)`. This is an explicit interface
//! interpolation, not the DKT element's quadratic interior rotation field.
//! Applying the transpose of that same interpolation preserves virtual work
//! and instantaneous power. Physical rotations obey `theta_x = wy` and
//! `theta_y = -wx`, so a Cartesian load `[Fz, Mx, My]` contributes generalized
//! nodal loads `[Fz, -My, Mx]` times each node's weight.
//!
//! Locate at each current path position, then reuse the stencil for load,
//! probe, and load-parameter pullback. Mesh coordinates and support indexing
//! are snapshots: changing either requires a new stencil. Positions are in
//! the undeformed xy plane, with zero prescribed motion at eliminated DOFs.
//! This module does not differentiate the moving path or model contact.

use crate::{PlateError, PlateMesh, PlateModel};

impl PlateMesh {
    // One quadrature rule for pressure loads and swept volumes. Retain
    // element order when evaluating a field directly, even on shared nodes.
    fn visit_p1_areas(&self, mut add: impl FnMut(usize, f64)) -> Result<(), PlateError> {
        if self.tris.is_empty() {
            return Err(PlateError::BadSection {
                what: "empty integration surface",
            });
        }
        for (element, &tri) in self.tris.iter().enumerate() {
            let node = |i| {
                self.nodes.get(i).copied().ok_or(PlateError::BadBoundary {
                    node: i,
                    node_count: self.nodes.len(),
                })
            };
            let (x, y) = node(tri[0])?;
            let (u, v) = node(tri[1])?;
            let (s, t) = node(tri[2])?;
            let twice_area = (u - x) * (t - y) - (s - x) * (v - y);
            let weight = 0.5 * twice_area / 3.0;
            if !weight.is_finite() || weight <= 0.0 {
                return Err(PlateError::DegenerateElement {
                    element,
                    twice_area,
                });
            }
            for i in tri {
                add(i, weight);
            }
        }
        Ok(())
    }

    /// Tributary areas [m²] for a uniform pressure load on a P1 surface.
    /// The dual dot product with normal velocity gives volume flux [m³/s].
    ///
    /// # Errors
    /// Rejects missing, unreferenced or nonfinite nodes, inverted or
    /// degenerate triangles and unrepresentable sums.
    pub fn nodal_areas_m2(&self) -> Result<Vec<f64>, PlateError> {
        let mut areas = vec![0.; self.nodes.len()];
        self.visit_p1_areas(|node, area| areas[node] += area)?;
        if areas.iter().any(|&a| !a.is_finite() || a <= 0.) {
            return Err(PlateError::BadSection {
                what: "need a finite positive area at every node",
            });
        }
        Ok(areas)
    }

    /// Surface integral of a nodal P1 field in mesh order. The field
    /// may read reduced coordinates and return zero for fixed nodes.
    /// Multiplying a displacement by these weights gives swept volume.
    ///
    /// # Errors
    /// Rejects missing nodes, nonpositive facets or nonfinite results.
    pub fn integrate_p1(&self, field: impl Fn(usize) -> f64) -> Result<f64, PlateError> {
        let mut sum = 0.0;
        self.visit_p1_areas(|node, area| sum += area * field(node))?;
        sum.is_finite()
            .then_some(sum)
            .ok_or(PlateError::BadSection {
                what: "nonfinite surface integral",
            })
    }
}

/// Admission bounds, checked before scanning mesh geometry or the DOF map.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlateLoadBudget {
    /// Maximum number of mesh nodes to inspect.
    pub max_nodes: usize,
    /// Maximum number of triangles to inspect.
    pub max_triangles: usize,
}

/// A bounded point- or patch-transfer refusal.
#[derive(Debug, Clone, PartialEq)]
pub enum PlateLoadError {
    /// The caller's bound cannot cover admission and location work.
    Budget {
        /// Bounded item: nodes or triangles.
        what: &'static str,
        /// Required count.
        required: usize,
        /// Caller-supplied maximum.
        limit: usize,
    },
    /// Empty mesh, invalid connectivity, coordinates, or support mapping.
    InvalidMesh(&'static str),
    /// Empty quadrature, nonpositive area, or an unrepresentable patch measure.
    InvalidPatch(&'static str),
    /// Degenerate, inverted, or unrepresentably ill-conditioned triangle.
    InvalidTriangle {
        /// Index in `PlateMesh::tris`.
        triangle: usize,
    },
    /// No triangle contains the point, including the mesh boundary.
    Outside {
        /// Requested undeformed point in metres.
        point: [f64; 2],
    },
    /// A reduced state, seed, or load buffer has the wrong length.
    Dimension {
        /// Reduced model dimension.
        expected: usize,
        /// Supplied length.
        actual: usize,
    },
    /// Nonfinite input or an unrepresentable accumulation.
    NonFinite(&'static str),
}

impl core::fmt::Display for PlateLoadError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "FS-PLATE-LOAD: {self:?}")
    }
}

impl std::error::Error for PlateLoadError {}

/// The applied resultant and the portion on eliminated DOFs.
#[derive(Debug, Clone, PartialEq)]
pub struct PlateAppliedLoad {
    /// `(full_global_dof, generalized_load)` pairs on fixed DOFs only.
    /// At most nine entries for a point; patches aggregate repeated DOFs.
    /// These are applied loads, not complete support
    /// reactions (which also require inertia, damping, and internal forces).
    pub fixed_dof_loads: Vec<(usize, f64)>,
    /// Total Cartesian force `[0, 0, Fz]` in newtons, including fixed DOFs.
    pub force: [f64; 3],
    /// Total Cartesian moment about the undeformed global origin, in N m:
    /// `[Mx + y*Fz, My - x*Fz, 0]`, including fixed DOFs.
    pub moment: [f64; 3],
}

/// Reconstructed point motion, using the same weights as load transfer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlatePointSample {
    /// Transverse displacement in metres.
    pub displacement: f64,
    /// The interpolated nodal slope fields `[wx, wy]` in radians.
    /// They need not equal the gradient of the interpolated P1 displacement.
    pub slopes: [f64; 2],
    /// Transverse velocity in m/s.
    pub velocity: f64,
    /// Physical Cartesian angular velocity `[v_wy, -v_wx, 0]` in rad/s.
    pub angular_velocity: [f64; 3],
}

/// One admitted triangle location and its immutable reduced-index snapshot.
#[derive(Debug, Clone, PartialEq)]
pub struct PlatePointStencil {
    triangle: usize,
    nodes: [usize; 3],
    weights: [f64; 3],
    point: [f64; 2],
    reduced: [[Option<usize>; 3]; 3],
    free: usize,
}

/// One physical area-quadrature point in the undeformed plate plane.
/// The caller supplies the quadrature of its actual contact/load footprint;
/// this is not a contact model or a patch-clipping algorithm.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlatePatchPoint {
    /// Undeformed global xy position, in metres.
    pub point: [f64; 2],
    /// Strictly positive physical quadrature measure, in square metres.
    pub area_m2: f64,
}

/// Four equal-area sites on a uniform circular footprint, ordered +x, +y,
/// −x, −y. The disk has mean x² and y² of R²/4 about its centre, so the
/// sample radius is R/√2. This integrates polynomials through degree three
/// on the disk, with no exactness claim across element boundaries.
///
/// On a conforming planar mesh, an interior centre and clearance to every
/// boundary segment suffice even at a concave corner or around a hole.
/// As for [PlateTraceStencil], mesh topology is the caller's responsibility.
///
/// # Errors
/// Refuses invalid or unrepresentable geometry, insufficient location
/// budget and disks that touch or cross the boundary. No area is clipped.
pub fn uniform_disk(
    mesh: &PlateMesh,
    centre: [f64; 2],
    radius_m: f64,
    budget: PlateLoadBudget,
) -> Result<[PlatePatchPoint; 4], PlateLoadError> {
    let area = std::f64::consts::PI * radius_m * radius_m;
    if !(radius_m > 0.0 && area.is_finite() && area / 4.0 > 0.0) {
        return Err(PlateLoadError::InvalidPatch("invalid disk area"));
    }
    PlateTraceStencil::locate(mesh, centre, budget)?;
    let [x, y] = centre;
    for (a, b) in mesh.boundary_edges() {
        let (x0, y0) = mesh.nodes[a];
        let (x1, y1) = mesh.nodes[b];
        let (dx, dy) = (x1 - x0, y1 - y0);
        let length = dx.hypot(dy);
        let (tx, ty) = (dx / length, dy / length);
        let (rx, ry) = (x - x0, y - y0);
        let along = rx * tx + ry * ty;
        let distance = if along <= 0.0 {
            rx.hypot(ry)
        } else if along >= length {
            (x - x1).hypot(y - y1)
        } else {
            (rx * ty - ry * tx).abs()
        };
        // Do not infer positive clearance from the point locator's
        // shared-edge tolerance or from roundoff at a tangent.
        if !distance.is_finite() || distance - radius_m <= GEOMETRY_TOLERANCE * length {
            return Err(PlateLoadError::InvalidPatch("disk reaches mesh boundary"));
        }
    }
    let r = radius_m / 2.0_f64.sqrt();
    let points = [[x + r, y], [x, y + r], [x - r, y], [x, y - r]];
    if points
        .iter()
        .any(|p| *p == centre || p.iter().any(|v| !v.is_finite()))
    {
        return Err(PlateLoadError::InvalidPatch("unrepresentable disk sites"));
    }
    Ok(points.map(|point| PlatePatchPoint {
        point,
        area_m2: area / 4.0,
    }))
}

/// Bounds on patch storage and each point's geometry/support-map search.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlatePatchBudget {
    /// Maximum number of quadrature points; location work scales with this
    /// bound times the node/triangle bounds, not just the number of triangles.
    pub max_points: usize,
    /// Bounds forwarded to each point location before its mesh scan.
    pub location: PlateLoadBudget,
}

/// A finite footprint crossing any number of admitted triangles/supports.
///
/// Transpose loading and observation share the exact same P1 stencils and
/// area weights. `add_load` distributes a total force/free couple uniformly
/// over the supplied quadrature area; `sample` returns area-averaged material
/// motion. Re-locate after moving the footprint, changing the mesh or changing
/// supports. The velocity is material velocity, not the convective derivative
/// of displacement along a moving load path. Eliminated DOFs remain at rest.
#[derive(Debug, Clone, PartialEq)]
pub struct PlatePatchStencil {
    points: Vec<(PlatePointStencil, f64)>,
    area_m2: f64,
    free: usize,
}

impl PlatePatchStencil {
    /// Locate every physical quadrature point; an outside point refuses the
    /// entire patch instead of silently clipping or renormalizing its area.
    ///
    /// # Errors
    /// Refuses invalid quadrature, exceeded bounds, or any point-location error.
    pub fn locate(
        mesh: &PlateMesh,
        model: &PlateModel,
        quadrature: &[PlatePatchPoint],
        budget: PlatePatchBudget,
    ) -> Result<Self, PlateLoadError> {
        if quadrature.len() > budget.max_points {
            return Err(PlateLoadError::Budget {
                what: "patch points",
                required: quadrature.len(),
                limit: budget.max_points,
            });
        }
        if quadrature.is_empty() {
            return Err(PlateLoadError::InvalidPatch("empty quadrature"));
        }
        let mut area_m2 = 0.0;
        for point in quadrature {
            if !(point.area_m2 > 0.0 && point.area_m2.is_finite()) {
                return Err(PlateLoadError::InvalidPatch(
                    "nonpositive or nonfinite area",
                ));
            }
            area_m2 += point.area_m2;
        }
        if !area_m2.is_finite() {
            return Err(PlateLoadError::InvalidPatch("total area overflows"));
        }
        let mut points = Vec::with_capacity(quadrature.len());
        for point in quadrature {
            let fraction = point.area_m2 / area_m2;
            if fraction == 0.0 {
                return Err(PlateLoadError::InvalidPatch("area fraction underflows"));
            }
            points.push((
                PlatePointStencil::locate(mesh, model, point.point, budget.location)?,
                point.area_m2,
            ));
        }
        Ok(Self {
            points,
            area_m2,
            free: model.free,
        })
    }

    /// Check that this patch still uses the supplied model's support indexing.
    ///
    /// This compares the dimension and every contributing nodal DOF snapshot,
    /// so an equally sized model with different supports cannot silently receive
    /// another model's forces. It does not compare mesh geometry: after moving
    /// nodes or changing connectivity, locate a new patch from that mesh.
    ///
    /// # Errors
    /// Refuses a changed dimension, node count, support set or reduced index.
    pub fn validate_model(&self, model: &PlateModel) -> Result<(), PlateLoadError> {
        if model.free != self.free {
            return Err(PlateLoadError::Dimension {
                expected: self.free,
                actual: model.free,
            });
        }
        for (stencil, _) in &self.points {
            for (local, &node) in stencil.nodes.iter().enumerate() {
                let start = node.checked_mul(3).ok_or(PlateLoadError::InvalidMesh(
                    "patch node DOF index overflows",
                ))?;
                for component in 0..3 {
                    if model.dof_map.get(start + component)
                        != Some(&stencil.reduced[local][component])
                    {
                        return Err(PlateLoadError::InvalidMesh(
                            "patch support/index snapshot differs from model",
                        ));
                    }
                }
            }
        }
        Ok(())
    }

    /// Total physical area represented by the caller's quadrature, in m².
    #[must_use]
    pub fn area_m2(&self) -> f64 {
        self.area_m2
    }

    /// Number of admitted quadrature points.
    #[must_use]
    pub fn point_count(&self) -> usize {
        self.points.len()
    }

    /// Distribute a total `[Fz, Mx, My]` uniformly over the patch area.
    /// The moments are free couples; the returned origin moment also includes
    /// the distributed transverse force's moment arm. The target is unchanged
    /// on any refusal, including overflow at the last quadrature point.
    ///
    /// # Errors
    /// Refuses invalid dimensions, nonfinite loads, or accumulation overflow.
    pub fn add_load(
        &self,
        load: [f64; 3],
        reduced: &mut [f64],
    ) -> Result<PlateAppliedLoad, PlateLoadError> {
        self.add_with(reduced, |_, area| {
            load.map(|value| value * (area / self.area_m2))
        })
    }

    /// Integrate spatially varying `[pressure_z, couple_x, couple_y]` at the
    /// quadrature points. Units are N/m², N·m/m², N·m/m². Each area is applied
    /// once. The target is unchanged if any point refuses.
    ///
    /// # Errors
    /// Refuses wrong point/DOF counts, nonfinite tractions, or overflow.
    pub fn add_tractions(
        &self,
        tractions: &[[f64; 3]],
        reduced: &mut [f64],
    ) -> Result<PlateAppliedLoad, PlateLoadError> {
        if tractions.len() != self.points.len() {
            return Err(PlateLoadError::Dimension {
                expected: self.points.len(),
                actual: tractions.len(),
            });
        }
        self.add_with(reduced, |i, area| tractions[i].map(|value| value * area))
    }

    fn add_with(
        &self,
        reduced: &mut [f64],
        point_load: impl Fn(usize, f64) -> [f64; 3],
    ) -> Result<PlateAppliedLoad, PlateLoadError> {
        if reduced.len() != self.free {
            return Err(PlateLoadError::Dimension {
                expected: self.free,
                actual: reduced.len(),
            });
        }
        let mut trial = reduced.to_vec();
        let mut applied = PlateAppliedLoad {
            fixed_dof_loads: Vec::new(),
            force: [0.0; 3],
            moment: [0.0; 3],
        };
        for (i, (stencil, area)) in self.points.iter().enumerate() {
            let next = stencil.add_load(point_load(i, *area), &mut trial)?;
            for axis in 0..3 {
                applied.force[axis] += next.force[axis];
                applied.moment[axis] += next.moment[axis];
                if !applied.force[axis].is_finite() || !applied.moment[axis].is_finite() {
                    return Err(PlateLoadError::NonFinite("patch resultant"));
                }
            }
            applied.fixed_dof_loads.extend(next.fixed_dof_loads);
        }
        applied.fixed_dof_loads.sort_by_key(|entry| entry.0);
        let mut count = 0;
        for i in 0..applied.fixed_dof_loads.len() {
            let (dof, value) = applied.fixed_dof_loads[i];
            if count > 0 && applied.fixed_dof_loads[count - 1].0 == dof {
                applied.fixed_dof_loads[count - 1].1 += value;
                if !applied.fixed_dof_loads[count - 1].1.is_finite() {
                    return Err(PlateLoadError::NonFinite("fixed patch load"));
                }
            } else {
                applied.fixed_dof_loads[count] = (dof, value);
                count += 1;
            }
        }
        applied.fixed_dof_loads.truncate(count);
        reduced.copy_from_slice(&trial);
        Ok(applied)
    }

    fn interpolate(&self, field: &[f64]) -> Result<[f64; 3], PlateLoadError> {
        let mut result = [0.0; 3];
        for (stencil, area) in &self.points {
            for (sum, value) in result.iter_mut().zip(stencil.interpolate(field)?) {
                *sum += value * (area / self.area_m2);
                if !sum.is_finite() {
                    return Err(PlateLoadError::NonFinite("patch observation"));
                }
            }
        }
        Ok(result)
    }

    /// Observe area-averaged displacement, slopes and material velocities.
    ///
    /// # Errors
    /// Refuses dimension mismatch, nonfinite contributing values or overflow.
    pub fn sample(&self, q: &[f64], v: &[f64]) -> Result<PlatePointSample, PlateLoadError> {
        let q = self.interpolate(q)?;
        let v = self.interpolate(v)?;
        Ok(PlatePointSample {
            displacement: q[0],
            slopes: [q[1], q[2]],
            velocity: v[0],
            angular_velocity: [v[2], -v[1], 0.0],
        })
    }

    /// Pull back a reduced-force seed to the total uniform patch load.
    ///
    /// # Errors
    /// Refuses the same invalid fields as `sample`.
    pub fn load_vjp(&self, seed: &[f64]) -> Result<[f64; 3], PlateLoadError> {
        let field = self.interpolate(seed)?;
        Ok([field[0], field[2], -field[1]])
    }

    /// Instantaneous mechanical power of a uniform total patch load, in W.
    /// This does not integrate work or include prescribed support motion.
    ///
    /// # Errors
    /// Refuses invalid fields/loads or an unrepresentable power.
    pub fn power(&self, load: [f64; 3], velocity: &[f64]) -> Result<f64, PlateLoadError> {
        let flow = self.load_vjp(velocity)?;
        let power = load
            .iter()
            .zip(flow)
            .map(|(effort, rate)| effort * rate)
            .sum::<f64>();
        if !power.is_finite() {
            return Err(PlateLoadError::NonFinite("patch power"));
        }
        Ok(power)
    }
}

/// A P1 transverse trace on the original planar mesh, without a solver's DOF map.
/// The same weights interpolate motion and transpose physical point forces.
/// Coordinates are in the supplied undeformed frame; no frame alignment,
/// nearest-node snapping or extrapolation is performed.
#[derive(Debug, Clone, PartialEq)]
pub struct PlateTraceStencil {
    triangle: usize,
    nodes: [usize; 3],
    weights: [f64; 3],
}

impl PlateTraceStencil {
    /// Locate a trace with the same geometry admission and deterministic edge
    /// tie-breaking as PlatePointStencil::locate. This is P1 interface
    /// interpolation, not recovery of the full DKT interior displacement.
    ///
    /// # Errors
    /// Exhausted bounds, invalid mesh/point, degenerate triangles or no containing
    /// triangle. Mesh overlap remains the caller's topology responsibility.
    pub fn locate(
        mesh: &PlateMesh,
        point: [f64; 2],
        budget: PlateLoadBudget,
    ) -> Result<Self, PlateLoadError> {
        admit_geometry(mesh, point, budget)?;
        Self::locate_admitted(mesh, point)
    }

    fn locate_admitted(mesh: &PlateMesh, point: [f64; 2]) -> Result<Self, PlateLoadError> {
        let mut located = None;
        for (triangle, &nodes) in mesh.tris.iter().enumerate() {
            let geometry = TriangleGeometry::new(mesh, nodes, triangle)?;
            if located.is_none()
                && let Some(weights) = geometry.weights(point)
            {
                located = Some(Self {
                    triangle,
                    nodes,
                    weights,
                });
            }
        }
        located.ok_or(PlateLoadError::Outside { point })
    }

    /// Original containing triangle, with lowest-index ties at shared edges.
    #[must_use]
    pub const fn triangle(&self) -> usize {
        self.triangle
    }

    /// Original mesh node indices, in the containing triangle's order.
    #[must_use]
    pub const fn nodes(&self) -> [usize; 3] {
        self.nodes
    }

    /// Nonnegative partition-of-unity P1 weights in the same node order.
    #[must_use]
    pub const fn weights(&self) -> [f64; 3] {
        self.weights
    }
}

impl PlatePointStencil {
    /// Locate a point without nearest-node snapping.
    ///
    /// All geometry and support-map entries are checked within the explicit
    /// bounds. CCW triangles must have normalized doubled area greater than
    /// `64*EPSILON`. Boundary barycentric coordinates admit roundoff within
    /// `64*EPSILON`, clamp that roundoff, and renormalize. On an edge or shared
    /// vertex, the lowest containing triangle index wins deterministically.
    /// Mesh overlap is not inferred or repaired.
    ///
    /// # Errors
    /// Refuses exhausted bounds, invalid mesh/index maps, nonfinite positions,
    /// degenerate/inverted triangles, or a point outside the mesh.
    pub fn locate(
        mesh: &PlateMesh,
        model: &PlateModel,
        point: [f64; 2],
        budget: PlateLoadBudget,
    ) -> Result<Self, PlateLoadError> {
        admit(mesh, model, point, budget)?;
        let trace = PlateTraceStencil::locate_admitted(mesh, point)?;
        Ok(Self {
            triangle: trace.triangle,
            nodes: trace.nodes,
            weights: trace.weights,
            point,
            reduced: trace
                .nodes
                .map(|node| std::array::from_fn(|component| model.dof_map[3 * node + component])),
            free: model.free,
        })
    }

    /// Index of the containing triangle.
    #[must_use]
    pub fn triangle(&self) -> usize {
        self.triangle
    }

    /// P1 weights in the containing triangle's node order.
    #[must_use]
    pub fn weights(&self) -> [f64; 3] {
        self.weights
    }

    /// Requested point in the undeformed global xy plane, in metres.
    #[must_use]
    pub fn point(&self) -> [f64; 2] {
        self.point
    }

    /// Add `[Fz, Mx, My]` to an existing reduced force vector.
    ///
    /// Load units are N, N m, N m. The reduced vector is unchanged on any
    /// refusal. Repeated calls accumulate loads, so a caller can represent a
    /// distributed patch with its own explicitly bounded quadrature stencil.
    /// Fixed-DOF contributions are returned separately and include zeros.
    ///
    /// # Errors
    /// Refuses a dimension mismatch, nonfinite load, or overflow in the
    /// resultant or any touched reduced-vector entry.
    pub fn add_load(
        &self,
        load: [f64; 3],
        reduced: &mut [f64],
    ) -> Result<PlateAppliedLoad, PlateLoadError> {
        self.check_dimension(reduced)?;
        if load.iter().any(|value| !value.is_finite()) {
            return Err(PlateLoadError::NonFinite("point load"));
        }
        let [fz, mx, my] = load;
        let moment = [mx + self.point[1] * fz, my - self.point[0] * fz, 0.0];
        if moment.iter().any(|value| !value.is_finite()) {
            return Err(PlateLoadError::NonFinite("global moment resultant"));
        }
        let generalized = [fz, -my, mx];
        let mut applied = PlateAppliedLoad {
            fixed_dof_loads: Vec::new(),
            force: [0.0, 0.0, fz],
            moment,
        };
        let mut updates = [[0.0; 3]; 3];
        for (local, (&weight, mapping)) in self.weights.iter().zip(&self.reduced).enumerate() {
            for (component, (&effort, &index)) in generalized.iter().zip(mapping).enumerate() {
                let contribution = weight * effort;
                if let Some(index) = index {
                    updates[local][component] = reduced[index] + contribution;
                    if !updates[local][component].is_finite() {
                        return Err(PlateLoadError::NonFinite("reduced load accumulation"));
                    }
                } else {
                    applied
                        .fixed_dof_loads
                        .push((3 * self.nodes[local] + component, contribution));
                }
            }
        }
        for (mapping, updates) in self.reduced.iter().zip(updates) {
            for (&index, value) in mapping.iter().zip(updates) {
                if let Some(index) = index {
                    reduced[index] = value;
                }
            }
        }
        Ok(applied)
    }

    /// Interpolate displacement, slopes, transverse and angular velocity.
    ///
    /// # Errors
    /// Refuses dimension mismatch or nonfinite contributing/reconstructed
    /// values. Eliminated DOFs have zero prescribed displacement and velocity.
    pub fn sample(&self, q: &[f64], v: &[f64]) -> Result<PlatePointSample, PlateLoadError> {
        let q = self.interpolate(q)?;
        let v = self.interpolate(v)?;
        Ok(PlatePointSample {
            displacement: q[0],
            slopes: [q[1], q[2]],
            velocity: v[0],
            angular_velocity: [v[2], -v[1], 0.0],
        })
    }

    /// Pull a reduced-force seed back to physical `[Fz, Mx, My]`.
    ///
    /// This is the exact load derivative at this fixed point and support
    /// mapping. For load-amplitude parameters, dot it with the physical-load
    /// derivative; it does not include derivatives of the path coordinates.
    ///
    /// # Errors
    /// Refuses a dimension mismatch or nonfinite contributing/returned values.
    pub fn load_vjp(&self, seed: &[f64]) -> Result<[f64; 3], PlateLoadError> {
        let field = self.interpolate(seed)?;
        Ok([field[0], field[2], -field[1]])
    }

    fn check_dimension(&self, field: &[f64]) -> Result<(), PlateLoadError> {
        if field.len() != self.free {
            return Err(PlateLoadError::Dimension {
                expected: self.free,
                actual: field.len(),
            });
        }
        Ok(())
    }

    fn interpolate(&self, field: &[f64]) -> Result<[f64; 3], PlateLoadError> {
        self.check_dimension(field)?;
        let mut values = [0.0; 3];
        for (&weight, mapping) in self.weights.iter().zip(&self.reduced) {
            for (value, &index) in values.iter_mut().zip(mapping) {
                if let Some(index) = index {
                    if !field[index].is_finite() {
                        return Err(PlateLoadError::NonFinite("point field"));
                    }
                    *value += weight * field[index];
                }
            }
        }
        if values.iter().any(|value| !value.is_finite()) {
            return Err(PlateLoadError::NonFinite("interpolated point field"));
        }
        Ok(values)
    }
}

fn admit(
    mesh: &PlateMesh,
    model: &PlateModel,
    point: [f64; 2],
    budget: PlateLoadBudget,
) -> Result<(), PlateLoadError> {
    admit_geometry(mesh, point, budget)?;
    let full = mesh
        .nodes
        .len()
        .checked_mul(3)
        .ok_or(PlateLoadError::InvalidMesh("full DOF count overflows"))?;
    if model.dof_map.len() != full || model.free > full {
        return Err(PlateLoadError::InvalidMesh("support map dimension"));
    }
    let mut seen = vec![false; model.free];
    for &index in model.dof_map.iter().flatten() {
        if index >= model.free || seen[index] {
            return Err(PlateLoadError::InvalidMesh("support map is not one-to-one"));
        }
        seen[index] = true;
    }
    if seen.iter().any(|&present| !present) {
        return Err(PlateLoadError::InvalidMesh(
            "support map has missing free DOFs",
        ));
    }
    Ok(())
}

fn admit_geometry(
    mesh: &PlateMesh,
    point: [f64; 2],
    budget: PlateLoadBudget,
) -> Result<(), PlateLoadError> {
    for (what, required, limit) in [
        ("nodes", mesh.nodes.len(), budget.max_nodes),
        ("triangles", mesh.tris.len(), budget.max_triangles),
    ] {
        if required > limit {
            return Err(PlateLoadError::Budget {
                what,
                required,
                limit,
            });
        }
    }
    if point.iter().any(|value| !value.is_finite()) {
        return Err(PlateLoadError::NonFinite("point coordinates"));
    }
    if mesh.nodes.len() < 3 || mesh.tris.is_empty() {
        return Err(PlateLoadError::InvalidMesh("empty or undersized mesh"));
    }
    if mesh
        .nodes
        .iter()
        .any(|&(x, y)| !x.is_finite() || !y.is_finite())
    {
        return Err(PlateLoadError::InvalidMesh("nonfinite node coordinates"));
    }
    Ok(())
}

const GEOMETRY_TOLERANCE: f64 = 64.0 * f64::EPSILON;

struct TriangleGeometry {
    origin: [f64; 2],
    edge1: [f64; 2],
    edge2: [f64; 2],
    scale: f64,
    determinant: f64,
}

impl TriangleGeometry {
    fn new(mesh: &PlateMesh, nodes: [usize; 3], triangle: usize) -> Result<Self, PlateLoadError> {
        if nodes.iter().any(|&node| node >= mesh.nodes.len()) {
            return Err(PlateLoadError::InvalidTriangle { triangle });
        }
        let (x, y) = mesh.nodes[nodes[0]];
        let (x1, y1) = mesh.nodes[nodes[1]];
        let (x2, y2) = mesh.nodes[nodes[2]];
        let scale = (x1 - x)
            .abs()
            .max((y1 - y).abs())
            .max((x2 - x).abs())
            .max((y2 - y).abs());
        if !(scale > 0.0 && scale.is_finite()) {
            return Err(PlateLoadError::InvalidTriangle { triangle });
        }
        let edge1 = [(x1 - x) / scale, (y1 - y) / scale];
        let edge2 = [(x2 - x) / scale, (y2 - y) / scale];
        let determinant = cross(edge1, edge2);
        if determinant <= GEOMETRY_TOLERANCE {
            return Err(PlateLoadError::InvalidTriangle { triangle });
        }
        Ok(Self {
            origin: [x, y],
            edge1,
            edge2,
            scale,
            determinant,
        })
    }

    fn weights(&self, point: [f64; 2]) -> Option<[f64; 3]> {
        let relative = [
            (point[0] - self.origin[0]) / self.scale,
            (point[1] - self.origin[1]) / self.scale,
        ];
        let weight1 = cross(relative, self.edge2) / self.determinant;
        let weight2 = cross(self.edge1, relative) / self.determinant;
        let mut weights = [1.0 - weight1 - weight2, weight1, weight2];
        if weights
            .iter()
            .any(|&value| !value.is_finite() || value < -GEOMETRY_TOLERANCE)
        {
            return None;
        }
        for weight in &mut weights {
            *weight = weight.max(0.0);
        }
        let sum: f64 = weights.iter().sum();
        for weight in &mut weights {
            *weight /= sum;
        }
        Some(weights)
    }
}

fn cross(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}
