//! Weak-form assembly on the FEEC 0-form (P₁ vertex-hat) space.
//!
//! # The discrete forms
//!
//! With `λ_a` the barycentric hat functions (constant gradients `g_a` on
//! each tet), `V` the element volume, and `A` a boundary-face area:
//!
//! ```text
//!   element conduction   K^e_ab = V · gᵀ_a <K(T_h)>_e g_b
//!   element source       b^e_a  = Σ_b  V (1 + δ_ab)/20 · f_b
//!   face Neumann         b^F_a −= Σ_b  A (1 + δ_ab)/12 · q_b
//!   face Robin (matrix)  R^F_ab = Σ_c h_c ∫_F λ_a λ_b λ_c dA
//!   face Robin (load)    b^F_a += Σ_b R^F_ab · T_ref,b
//! ```
//!
//! `∫ λ_a λ_b dV = V(1+δ_ab)/20` on a tet and `∫ λ_a λ_b dA =
//! A(1+δ_ab)/12` on a triangle are exact, so the source and boundary
//! rules are EXACT for data that is linear on the element/face and
//! second-order accurate otherwise. The Robin rule integrates the cubic
//! barycentric moments exactly, retaining spatial correlation between `h`,
//! wall temperature and reference temperature. It is exact for independently
//! P₁ `h` and `T_ref`. All four rules are stated in `CONTRACT.md`.
//!
//! `<K(T_h)>_e` integrates the retained piecewise-linear material law over
//! the whole P₁ field, including every crossed material knot. A positive
//! B-spline moment rule is polynomial-exact up to roundoff, without geometric
//! subdivision. Constant and single-segment laws retain their fast mean rule.
//! The consistent material tangent uses `<λ_c K'(T_h)>_e` independently for
//! each local column; replacing it by `K'(T̄_e)/4` would be wrong across knots.
//! This removes constitutive integration error, not P₁ spatial discretization
//! error, and does not certify floating-point roundoff.
//!
//! # Cancellation
//!
//! Element and face loops run in tiles of [`ASSEMBLY_TILE`] and poll
//! `Cx` at every tile boundary. A cancelled assembly returns
//! [`crate::ConductionError::Cancelled`] naming the stage and the tile
//! that was about to run; the partially staged `Coo` is dropped, so no
//! half-built operator can escape.

use fs_exec::Cx;
use fs_sparse::{Coo, Csr};

use crate::ConductionError;
use crate::bc::{ThermalBc, ThermalBoundary};
use crate::field::ScalarField;
use crate::interface::ThermalInterfaces;
use crate::material::{ConductivityModel, ElementConductivity, ElementMaterials};
use crate::mesh::ConductionMesh;

mod element;
pub mod plane;

/// Elements (or faces) processed between cancellation polls.
pub const ASSEMBLY_TILE: usize = 512;

/// A full (pre-elimination), frozen physical conduction assembly.
///
/// The public matrix and load support inspection and algebraic elimination.
/// Change physical data by reassembling: mutating either field invalidates the
/// retained centered physical loads used by residual and reaction evaluation.
#[derive(Debug, Clone)]
pub struct AssembledSystem {
    /// `n × n` operator over ALL vertices: conduction plus Robin.
    pub operator: Csr,
    /// Load vector over all vertices: source, Neumann, and Robin terms.
    pub load: Vec<f64>,
    // The same physical operator in a temperature-difference coordinate.
    // Bulk, coating and contact operators annihilate a constant temperature;
    // only the Robin load changes under this translation. Retaining its
    // original quadrature avoids subtracting two large absolute-temperature
    // loads when the actual heat imbalance is small.
    temperature_reference: f64,
    relative_load: Vec<f64>,
}

impl AssembledSystem {
    /// One original physical heat residual, in W, for the frozen assembled
    /// conductivity and boundary data. Material coefficients are always
    /// evaluated at absolute temperature before this numerical translation.
    pub(crate) fn heat_residual_row(&self, vertex: usize, temperature: &[f64]) -> f64 {
        let (transport, load) = self.heat_row_terms(vertex, temperature);
        transport - load
    }

    // Keep the two centered terms separate for consumers that account for
    // interval heat in double-double arithmetic before the final subtraction.
    pub(crate) fn heat_row_terms(&self, vertex: usize, temperature: &[f64]) -> (f64, f64) {
        let (columns, entries) = self.operator.row(vertex);
        let transport: f64 = columns
            .iter()
            .zip(entries)
            .map(|(&column, &entry)| entry * (temperature[column] - self.temperature_reference))
            .sum();
        (transport, self.relative_load[vertex])
    }

    /// The smallest [`Self::heat_residual_row`], in W, that a stored field can
    /// be held to. Temperatures are stored in kelvin, so writing an update back
    /// moves the row by up to `eps * sum |a| |T|`. The row itself is evaluated on
    /// temperature differences: one subtraction, one product and the sum of `m`
    /// terms cost `gamma * (sum |a| |T - T_ref| + |load|)`, `gamma = (m + 3) eps`
    /// to first order. A bound on arithmetic, not on the assembled entries.
    pub(crate) fn heat_row_rounding(&self, vertex: usize, temperature: &[f64]) -> f64 {
        let (columns, entries) = self.operator.row(vertex);
        let mut stored = 0.0f64;
        let mut evaluated = self.relative_load[vertex].abs();
        for (&column, &entry) in columns.iter().zip(entries) {
            let value = temperature[column];
            stored = entry.abs().mul_add(value.abs(), stored);
            evaluated = entry
                .abs()
                .mul_add((value - self.temperature_reference).abs(), evaluated);
        }
        let terms = (columns.len() as f64 + 3.0) * f64::EPSILON;
        f64::EPSILON.mul_add(stored, terms / (1.0 - terms) * evaluated)
    }
}

/// Already integrated physical tensors from an original constitutive owner.
/// Residual-only work stores no unused tangent tensors; Newton reuses its
/// combined moment pass. These replace the entire bulk conductivity, never
/// boundary/contact laws or storage, and cannot also carry scalar multipliers.
#[derive(Clone, Copy)]
pub(crate) enum ElementTensorField<'a> {
    Values(&'a [[[f64; 3]; 3]]),
    Moments(&'a [ElementConductivity]),
}

impl ElementTensorField<'_> {
    pub(crate) fn len(self) -> usize {
        match self {
            Self::Values(values) => values.len(),
            Self::Moments(values) => values.len(),
        }
    }

    pub(crate) fn tensor(self, element: usize) -> [[f64; 3]; 3] {
        match self {
            Self::Values(values) => values[element],
            Self::Moments(values) => values[element].tensor,
        }
    }
}

/// Free/prescribed degree-of-freedom bookkeeping. Built once per
/// boundary partition and reused across nonlinear iterations, so the
/// elimination pattern cannot drift between Newton steps.
#[derive(Debug, Clone, PartialEq)]
pub struct DofMap {
    free: Vec<usize>,
    slot: Vec<usize>,
    prescribed: Vec<f64>,
    fixed: Vec<usize>,
}

impl DofMap {
    /// Build from a boundary partition.
    ///
    /// # Errors
    /// [`ConductionError::NoFreeDofs`] when every vertex is pinned.
    pub fn new(boundary: &ThermalBoundary, vertex_count: usize) -> Result<DofMap, ConductionError> {
        let dofs = Self::new_allow_fully_prescribed(boundary, vertex_count)?;
        if dofs.free.is_empty() {
            return Err(ConductionError::NoFreeDofs);
        }
        Ok(dofs)
    }

    /// Steady flux/reaction and transient storage accounting also need a map
    /// when every temperature is prescribed and no spatial solve remains.
    pub(crate) fn new_allow_fully_prescribed(
        boundary: &ThermalBoundary,
        vertex_count: usize,
    ) -> Result<DofMap, ConductionError> {
        Self::from_ordered_fixed(boundary.dirichlet(), vertex_count)
    }

    fn from_ordered_fixed(
        dirichlet: &[(usize, f64)],
        vertex_count: usize,
    ) -> Result<DofMap, ConductionError> {
        if dirichlet.iter().any(|&(vertex, _)| vertex >= vertex_count) {
            return Err(ConductionError::Config {
                parameter: "prescribed temperature vertex",
                what: "boundary vertex is outside the requested degree-of-freedom map".into(),
            });
        }
        let mut slot = vec![usize::MAX; vertex_count];
        let mut prescribed = vec![0.0f64; vertex_count];
        let mut fixed = Vec::with_capacity(dirichlet.len());
        for &(v, value) in dirichlet {
            slot[v] = usize::MAX;
            prescribed[v] = value;
            fixed.push(v);
        }
        let mut free = Vec::with_capacity(vertex_count - fixed.len());
        for (v, s) in slot.iter_mut().enumerate() {
            if fixed.binary_search(&v).is_err() {
                *s = free.len();
                free.push(v);
            }
        }
        Ok(DofMap {
            free,
            slot,
            prescribed,
            fixed,
        })
    }

    /// Number of unknowns.
    #[must_use]
    pub fn n(&self) -> usize {
        self.free.len()
    }

    /// The free vertices, ascending.
    #[must_use]
    pub fn free(&self) -> &[usize] {
        &self.free
    }

    /// The Dirichlet-pinned vertices, ascending.
    #[must_use]
    pub fn fixed(&self) -> &[usize] {
        &self.fixed
    }

    /// The prescribed value at every vertex (`0.0` on free vertices).
    #[must_use]
    pub fn prescribed(&self) -> &[f64] {
        &self.prescribed
    }

    /// Expand a free-dof vector into a full nodal temperature field.
    #[must_use]
    pub fn scatter(&self, free_values: &[f64]) -> Vec<f64> {
        let mut full = self.prescribed.clone();
        for (i, &v) in self.free.iter().enumerate() {
            full[v] = free_values[i];
        }
        full
    }

    /// Restrict a full nodal vector to the free dofs.
    #[must_use]
    pub fn gather(&self, full: &[f64]) -> Vec<f64> {
        self.free.iter().map(|&v| full[v]).collect()
    }

    /// The free-dof index of a vertex, or `None` when it is prescribed.
    #[must_use]
    pub fn slot_of(&self, vertex: usize) -> Option<usize> {
        let s = self.slot[vertex];
        (s != usize::MAX).then_some(s)
    }
}

fn checkpoint(cx: &Cx<'_>, stage: &'static str, at: usize) -> Result<(), ConductionError> {
    cx.checkpoint()
        .map_err(|_| ConductionError::Cancelled { stage, at })
}

/// The symmetric 4×4 conduction matrix `V · gᵀ_a K g_b` for one tet.
/// `k` is the symmetric physical conductivity or its symmetric differential.
/// The three independent shape gradients determine the constant null mode.
#[must_use]
pub fn element_stiffness(
    mesh: &ConductionMesh,
    element: usize,
    k: &[[f64; 3]; 3],
) -> [[f64; 4]; 4] {
    element::stiffness(
        mesh.element_volume(element),
        &mesh.geometry().grads[element],
        k,
    )
}

/// P1 gradient from nodal differences. Constitutive queries still receive
/// absolute temperatures; only the derivative removes the constant mode.
pub(crate) fn element_gradient(
    mesh: &ConductionMesh,
    element: usize,
    temperature: &[f64],
) -> [f64; 3] {
    element::gradient(
        &mesh.geometry().grads[element],
        mesh.complex().tets[element].map(|v| temperature[v as usize]),
    )
}

/// Matrix-free local conductive load, with zero response to a uniform field.
pub(crate) fn element_conduction_action(
    mesh: &ConductionMesh,
    element: usize,
    k: &[[f64; 3]; 3],
    temperature: &[f64],
) -> [f64; 4] {
    element::action(
        mesh.element_volume(element),
        &mesh.geometry().grads[element],
        k,
        mesh.complex().tets[element].map(|v| temperature[v as usize]),
    )
}

/// Weak residual load `V · gᵀ_a q` for a constant element flux vector `q`.
pub(crate) fn element_weak_load(
    mesh: &ConductionMesh,
    element: usize,
    flux: [f64; 3],
) -> [f64; 4] {
    element::weak_load(
        mesh.element_volume(element),
        &mesh.geometry().grads[element],
        flux,
    )
}

/// Element-mean temperature — for P₁ this IS the exact element average
/// of the discrete field, not an approximation of it.
#[must_use]
pub fn element_temperature(mesh: &ConductionMesh, element: usize, temperature: &[f64]) -> f64 {
    let tet = mesh.complex().tets[element];
    let mut sum = 0.0f64;
    for &v in &tet {
        sum += temperature[v as usize];
    }
    sum / 4.0
}

pub(crate) fn conductivity_model<'a>(
    material: &'a ConductivityModel,
    assigned: Option<&'a ElementMaterials>,
    element: usize,
) -> Result<&'a ConductivityModel, ConductionError> {
    match assigned {
        Some(map) => map.model_for(element),
        None => Ok(material),
    }
}

/// Shared constitutive moments for the operator, its tangent, mean flux and
/// fixed-state material pullbacks. Callers validate the full field length.
/// The model checks every vertex against its source span, admitting the whole
/// linear field without allowing a supported mean to hide an invalid extremum.
pub(crate) fn checked_element_conductivity(
    cx: Option<&Cx<'_>>,
    mesh: &ConductionMesh,
    element: usize,
    material: &ConductivityModel,
    temperature: &[f64],
    with_derivatives: bool,
) -> Result<ElementConductivity, ConductionError> {
    let nodal = mesh.complex().tets[element].map(|vertex| temperature[vertex as usize]);
    material.p1_conductivity(cx, nodal, with_derivatives)
}

/// Assemble `A(T)` and the load `b`.
///
/// # Errors
/// [`ConductionError::Cancelled`] at a tile boundary;
/// [`ConductionError::OutsideTemperatureSpan`] when any element vertex leaves
/// its sampled conductivity span; [`ConductionError::FieldLength`] for a
/// mis-sized field.
pub fn assemble_operator(
    cx: &Cx<'_>,
    mesh: &ConductionMesh,
    boundary: &ThermalBoundary,
    material: &ConductivityModel,
    source: &ScalarField,
    temperature: &[f64],
) -> Result<AssembledSystem, ConductionError> {
    assemble_operator_scaled_with_interfaces(
        cx,
        mesh,
        boundary,
        material,
        source,
        temperature,
        None,
        None,
        None,
    )
}

/// [`assemble_operator`] with an explicitly bound matching-face contact set.
///
/// The contact block is temperature independent and symmetric positive
/// semidefinite.  Every coincident face pair was already checked as complete by
/// [`ThermalInterfaces::new`].
pub fn assemble_operator_with_interfaces(
    cx: &Cx<'_>,
    mesh: &ConductionMesh,
    boundary: &ThermalBoundary,
    material: &ConductivityModel,
    source: &ScalarField,
    temperature: &[f64],
    interfaces: &ThermalInterfaces,
) -> Result<AssembledSystem, ConductionError> {
    assemble_operator_scaled_with_interfaces(
        cx,
        mesh,
        boundary,
        material,
        source,
        temperature,
        None,
        Some(interfaces),
        None,
    )
}

/// [`assemble_operator`] with a checked per-element constitutive assignment.
///
/// `material` is used only if `element_materials` is `None`; after a
/// successful bind every tet uses its named model. `element_scale` is
/// not a material identity.
pub fn assemble_operator_with_element_materials(
    cx: &Cx<'_>,
    mesh: &ConductionMesh,
    boundary: &ThermalBoundary,
    material: &ConductivityModel,
    source: &ScalarField,
    temperature: &[f64],
    element_materials: &ElementMaterials,
) -> Result<AssembledSystem, ConductionError> {
    assemble_operator_scaled_with_interfaces(
        cx,
        mesh,
        boundary,
        material,
        source,
        temperature,
        None,
        None,
        Some(element_materials),
    )
}

/// [`assemble_operator`] with an optional per-element multiplier on the
/// conduction block: `K_e ← ρ_e · <K(T_h)>_e`.
///
/// This is the design-parameterized form the adjoint path differentiates
/// (and the shape a density/SIMP thermal topology study wants). `ρ` does
/// NOT scale the Robin block, the Neumann load, or the source: those are
/// boundary and body data, not conductivity.
///
/// # Errors
/// As [`assemble_operator`], plus [`ConductionError::FieldLength`] when
/// the scale array does not have one entry per element.
pub fn assemble_operator_scaled(
    cx: &Cx<'_>,
    mesh: &ConductionMesh,
    boundary: &ThermalBoundary,
    material: &ConductivityModel,
    source: &ScalarField,
    temperature: &[f64],
    element_scale: Option<&[f64]>,
) -> Result<AssembledSystem, ConductionError> {
    assemble_operator_scaled_with_interfaces(
        cx,
        mesh,
        boundary,
        material,
        source,
        temperature,
        element_scale,
        None,
        None,
    )
}

pub(crate) fn assemble_operator_scaled_with_interfaces(
    cx: &Cx<'_>,
    mesh: &ConductionMesh,
    boundary: &ThermalBoundary,
    material: &ConductivityModel,
    source: &ScalarField,
    temperature: &[f64],
    element_scale: Option<&[f64]>,
    interfaces: Option<&ThermalInterfaces>,
    element_materials: Option<&ElementMaterials>,
) -> Result<AssembledSystem, ConductionError> {
    assemble_operator_with_material_tensors(
        cx,
        mesh,
        boundary,
        material,
        source,
        temperature,
        element_scale,
        interfaces,
        element_materials,
        None,
    )
}

/// The same spatial operator with optional source-integrated bulk tensors.
/// The material owner has already checked its complete source domains and
/// positive principal conductivities. Assembly retains the original geometry,
/// loads, boundary quadrature and contact operators.
#[allow(clippy::too_many_arguments)]
pub(crate) fn assemble_operator_with_material_tensors(
    cx: &Cx<'_>,
    mesh: &ConductionMesh,
    boundary: &ThermalBoundary,
    material: &ConductivityModel,
    source: &ScalarField,
    temperature: &[f64],
    element_scale: Option<&[f64]>,
    interfaces: Option<&ThermalInterfaces>,
    element_materials: Option<&ElementMaterials>,
    tensors: Option<ElementTensorField<'_>>,
) -> Result<AssembledSystem, ConductionError> {
    if let Some(tensors) = tensors {
        if tensors.len() != mesh.element_count() {
            return Err(ConductionError::FieldLength {
                field: "source conductivity tensors",
                expected: mesh.element_count(),
                found: tensors.len(),
            });
        }
        if element_scale.is_some() || element_materials.is_some() {
            return Err(ConductionError::Config {
                parameter: "source conductivity tensors",
                what: "complete source conductivity cannot be multiplied by another material"
                    .into(),
            });
        }
    }
    if let Some(interfaces) = interfaces {
        interfaces.validate_for(mesh, boundary)?;
    } else {
        ThermalInterfaces::require_no_undeclared(mesh)?;
    }
    if let Some(assigned) = element_materials {
        assigned.validate_for(mesh)?;
    }
    let n = mesh.vertex_count();
    if let Some(scale) = element_scale
        && scale.len() != mesh.element_count()
    {
        return Err(ConductionError::FieldLength {
            field: "element conductivity scale",
            expected: mesh.element_count(),
            found: scale.len(),
        });
    }
    if temperature.len() != n {
        return Err(ConductionError::FieldLength {
            field: "temperature iterate",
            expected: n,
            found: temperature.len(),
        });
    }
    source.validate("volumetric source", n)?;

    let ne = mesh.element_count();
    // Sixteen element entries per tet and at most nine per Robin face: the
    // staging buffer is allocated once (coating and interface terms may grow
    // it).
    let mut coo = Coo::with_capacity(n, n, 16 * ne + 9 * mesh.boundary().len());
    let mut load = vec![0.0f64; n];
    let mut start = 0usize;
    while start < ne {
        checkpoint(cx, "assemble-elements", start)?;
        let end = (start + ASSEMBLY_TILE).min(ne);
        for e in start..end {
            let tet = mesh.complex().tets[e];
            let k = match tensors {
                Some(tensors) => tensors.tensor(e),
                None => {
                    let model = conductivity_model(material, element_materials, e)?;
                    checked_element_conductivity(Some(cx), mesh, e, model, temperature, false)?
                        .tensor
                }
            };
            let mut ke = element_stiffness(mesh, e, &k);
            if let Some(scale) = element_scale {
                for row in &mut ke {
                    for v in row.iter_mut() {
                        *v *= scale[e];
                    }
                }
            }
            for a in 0..4 {
                for b in 0..4 {
                    coo.push(tet[a] as usize, tet[b] as usize, ke[a][b]);
                }
            }
            add_element_source(mesh, e, source, &mut load);
        }
        start = end;
    }

    let temperature_reference = temperature.first().copied().unwrap_or(0.0);
    crate::require_finite("assembly temperature reference", temperature_reference)?;
    // Volumetric sources do not depend on the numerical temperature origin.
    // Boundary assembly applies the same statement to Neumann flux and forms
    // each Robin term directly from T_bath - T_reference.
    let mut relative_load = load.clone();
    assemble_boundary(
        cx,
        mesh,
        boundary,
        temperature,
        false,
        &mut coo,
        &mut load,
        Some((temperature_reference, &mut relative_load)),
    )?;
    if let Some(interfaces) = interfaces {
        interfaces.assemble_into(cx, &mut coo)?;
    }

    Ok(AssembledSystem {
        operator: coo.assemble(),
        load,
        temperature_reference,
        relative_load,
    })
}

/// Integrate the original P1 volumetric source without assembling conductivity
/// or boundary terms. Time-dependent power schedules scale only this load.
pub(crate) fn assemble_source_load(
    cx: &Cx<'_>,
    mesh: &ConductionMesh,
    source: &ScalarField,
) -> Result<Vec<f64>, ConductionError> {
    source.validate("volumetric source", mesh.vertex_count())?;
    let mut load = vec![0.0; mesh.vertex_count()];
    for element in 0..mesh.element_count() {
        if element % ASSEMBLY_TILE == 0 {
            checkpoint(cx, "assemble-source", element)?;
        }
        add_element_source(mesh, element, source, &mut load);
    }
    Ok(load)
}

fn add_element_source(
    mesh: &ConductionMesh,
    element: usize,
    source: &ScalarField,
    load: &mut [f64],
) {
    let tet = mesh.complex().tets[element];
    let volume = mesh.element_volume(element);
    for a in 0..4 {
        let mut acc = 0.0f64;
        for (b, &vb) in tet.iter().enumerate() {
            let w = if a == b { volume / 10.0 } else { volume / 20.0 };
            acc = w.mul_add(source.at(vb as usize), acc);
        }
        load[tet[a] as usize] += acc;
    }
}

/// Exact P₁ Robin matrix for a triangle with nodal transfer coefficients.
///
/// The simplex moments are `∫ λ_i³ = A/10`, `∫ λ_i² λ_j = A/30`,
/// and `∫ λ_0 λ_1 λ_2 = A/60`. Nonnegative nodal `h` therefore retains
/// a symmetric positive-semidefinite boundary operator without sampling or
/// replacing the field by its mean. Only a stack-local 3×3 block is needed.
pub(crate) fn robin_face_matrix(area: f64, h: [f64; 3]) -> [[f64; 3]; 3] {
    let mut block = [[0.0; 3]; 3];
    if h[0] == h[1] && h[1] == h[2] {
        // The common uniform case keeps the original consistent face mass.
        for (a, row) in block.iter_mut().enumerate() {
            for (b, entry) in row.iter_mut().enumerate() {
                *entry = h[0] * if a == b { area / 6.0 } else { area / 12.0 };
            }
        }
        return block;
    }
    for a in 0..3 {
        block[a][a] = area * (h[a] / 10.0 + h[(a + 1) % 3] / 30.0 + h[(a + 2) % 3] / 30.0);
        for b in (a + 1)..3 {
            let c = 3 - a - b;
            let entry = area * (h[a] / 30.0 + h[b] / 30.0 + h[c] / 60.0);
            block[a][b] = entry;
            block[b][a] = entry;
        }
    }
    block
}

#[allow(clippy::too_many_arguments)]
fn assemble_boundary(
    cx: &Cx<'_>,
    mesh: &ConductionMesh,
    boundary: &ThermalBoundary,
    temperature: &[f64],
    jacobian: bool,
    coo: &mut Coo,
    load: &mut [f64],
    mut centered: Option<(f64, &mut [f64])>,
) -> Result<(), ConductionError> {
    let nf = mesh.boundary().len();
    let mut start = 0usize;
    while start < nf {
        checkpoint(cx, "assemble-boundary", start)?;
        let end = (start + ASSEMBLY_TILE).min(nf);
        for slot in start..end {
            let face = &mesh.boundary()[slot];
            let Some(condition) = boundary.condition_for(slot) else {
                continue;
            };
            let verts = [
                face.vertices[0] as usize,
                face.vertices[1] as usize,
                face.vertices[2] as usize,
            ];
            let area = face.area;
            match condition {
                ThermalBc::Dirichlet { .. } => {}
                ThermalBc::Neumann { .. } | ThermalBc::NeumannVector { .. } => {
                    let outward_flux = condition.neumann_face_flux(face);
                    for a in 0..3 {
                        let mut acc = 0.0f64;
                        for (b, &value) in outward_flux.iter().enumerate() {
                            let w = if a == b { area / 6.0 } else { area / 12.0 };
                            acc = w.mul_add(value, acc);
                        }
                        load[verts[a]] -= acc;
                        if let Some((_, relative_load)) = &mut centered {
                            relative_load[verts[a]] -= acc;
                        }
                    }
                }
                ThermalBc::Robin { htc, t_ref } => {
                    let block = robin_face_matrix(area, verts.map(|v| htc.at(v)));
                    for a in 0..3 {
                        let mut acc = 0.0f64;
                        for (b, &vb) in verts.iter().enumerate() {
                            coo.push(verts[a], vb, block[a][b]);
                            acc = block[a][b].mul_add(t_ref.at(vb), acc);
                        }
                        load[verts[a]] += acc;
                        if let Some((reference, relative_load)) = &mut centered {
                            let mut relative = 0.0f64;
                            for (b, &vb) in verts.iter().enumerate() {
                                relative = block[a][b]
                                    .mul_add(t_ref.at(vb) - *reference, relative);
                            }
                            relative_load[verts[a]] += relative;
                        }
                    }
                }
            }
        }
        start = end;
    }
    // Coating triangles connect vertices already joined by their owning tet;
    // the CSR graph is unchanged, but COO staging gains nine entries per face.
    let coatings = boundary.surface_heat_conduction();
    if !coatings.is_empty() {
        coatings
            .len()
            .checked_mul(9)
            .and_then(|extra| coo.staged().checked_add(extra))
            .and_then(|count| {
                count.checked_mul(2 * std::mem::size_of::<usize>() + std::mem::size_of::<f64>())
            })
            .filter(|&bytes| bytes <= isize::MAX as usize)
            .ok_or_else(|| ConductionError::Config {
                parameter: "surface conduction staging",
                what: "coating triplet storage exceeds addressable allocation".into(),
            })?;
        for (index, surface) in coatings.iter().enumerate() {
            if index % ASSEMBLY_TILE == 0 {
                checkpoint(cx, "assemble-surface-conduction", index)?;
            }
            let (vertices, block) = surface.matrix_at(cx, mesh, temperature, jacobian)?;
            for a in 0..3 {
                for b in 0..3 {
                    coo.push(vertices[a], vertices[b], block[a][b]);
                }
            }
        }
    }
    Ok(())
}

/// Assemble the Newton Jacobian `J = ∂R/∂T` of `R(T) = A(T)T − b`.
///
/// `J^e_ac = V gᵀ_a <K> g_c + V gᵀ_a <λ_c K'> ∇T_h` plus the
/// (temperature-independent) Robin block and the analogous surface-conduction
/// tangent. The second term is what makes
/// `J` NONSYMMETRIC, which is why the Newton path runs FGMRES rather
/// than CG.
///
/// # Errors
/// As [`assemble_operator`].
pub fn assemble_jacobian(
    cx: &Cx<'_>,
    mesh: &ConductionMesh,
    boundary: &ThermalBoundary,
    material: &ConductivityModel,
    temperature: &[f64],
) -> Result<Csr, ConductionError> {
    assemble_jacobian_with_optional_interfaces(
        cx,
        mesh,
        boundary,
        material,
        temperature,
        None,
        None,
    )
}

/// [`assemble_jacobian`] with the constant matching-face contact block.
pub fn assemble_jacobian_with_interfaces(
    cx: &Cx<'_>,
    mesh: &ConductionMesh,
    boundary: &ThermalBoundary,
    material: &ConductivityModel,
    temperature: &[f64],
    interfaces: &ThermalInterfaces,
) -> Result<Csr, ConductionError> {
    assemble_jacobian_with_optional_interfaces(
        cx,
        mesh,
        boundary,
        material,
        temperature,
        Some(interfaces),
        None,
    )
}

/// [`assemble_jacobian`] with a checked per-element constitutive assignment.
pub fn assemble_jacobian_with_element_materials(
    cx: &Cx<'_>,
    mesh: &ConductionMesh,
    boundary: &ThermalBoundary,
    material: &ConductivityModel,
    temperature: &[f64],
    element_materials: &ElementMaterials,
) -> Result<Csr, ConductionError> {
    assemble_jacobian_with_optional_interfaces(
        cx,
        mesh,
        boundary,
        material,
        temperature,
        None,
        Some(element_materials),
    )
}

pub(crate) fn assemble_jacobian_with_optional_interfaces(
    cx: &Cx<'_>,
    mesh: &ConductionMesh,
    boundary: &ThermalBoundary,
    material: &ConductivityModel,
    temperature: &[f64],
    interfaces: Option<&ThermalInterfaces>,
    element_materials: Option<&ElementMaterials>,
) -> Result<Csr, ConductionError> {
    assemble_transport_jacobian(
        cx,
        mesh,
        boundary,
        material,
        temperature,
        None,
        None,
        None,
        interfaces,
        element_materials,
        None,
    )
}

/// Spatial enthalpy tangent for `K_e = s_e(h) <K_base(T_h(h))>_e`.
///
/// Each conductive entry is `s_e J_T,ac T'_c + r_base,a s'_e,c`, where
/// `r_base = K_base^e T` is the unscaled element conductive residual. The
/// second term remains active on a latent plateau, where `T'_c` can be zero.
/// Robin and contact columns receive `T'_c` only; their transfer laws are
/// never multiplied by `s_e`. Storage mass and the timestep are not included.
/// The four scale derivatives follow the element's local vertex order.
/// Alternatively, an original source supplies the full tensor and its four
/// nodal enthalpy derivatives. Its material term is already dK/dh and is not
/// multiplied by dT/dh; this retains changing anisotropy on a latent plateau.
#[allow(clippy::too_many_arguments)]
pub(crate) fn assemble_enthalpy_jacobian_with_optional_interfaces(
    cx: &Cx<'_>,
    mesh: &ConductionMesh,
    boundary: &ThermalBoundary,
    material: &ConductivityModel,
    temperature: &[f64],
    temperature_derivatives: &[f64],
    element_scales: Option<&[f64]>,
    element_scale_derivatives: Option<&[[f64; 4]]>,
    interfaces: Option<&ThermalInterfaces>,
    element_materials: Option<&ElementMaterials>,
    enthalpy_moments: Option<&[ElementConductivity]>,
) -> Result<Csr, ConductionError> {
    checkpoint(cx, "assemble-enthalpy-jacobian-input", 0)?;
    let n = mesh.vertex_count();
    for (field, found) in [
        ("temperature iterate", temperature.len()),
        (
            "enthalpy temperature derivative",
            temperature_derivatives.len(),
        ),
    ] {
        if found != n {
            return Err(ConductionError::FieldLength {
                field,
                expected: n,
                found,
            });
        }
    }
    if element_scales.is_some() != element_scale_derivatives.is_some() {
        return Err(ConductionError::Config {
            parameter: "enthalpy conductivity scales",
            what: "element scales and their enthalpy derivatives must be supplied together".into(),
        });
    }
    if let Some(moments) = enthalpy_moments {
        if moments.len() != mesh.element_count() {
            return Err(ConductionError::FieldLength {
                field: "source conductivity tangent tensors",
                expected: mesh.element_count(),
                found: moments.len(),
            });
        }
        if element_scales.is_some() || element_materials.is_some() {
            return Err(ConductionError::Config {
                parameter: "source conductivity tangent tensors",
                what: "complete source conductivity cannot be multiplied by another material"
                    .into(),
            });
        }
    }
    if let (Some(scales), Some(derivatives)) = (element_scales, element_scale_derivatives) {
        for (field, found) in [
            ("element conductivity scale", scales.len()),
            ("element conductivity scale derivative", derivatives.len()),
        ] {
            if found != mesh.element_count() {
                return Err(ConductionError::FieldLength {
                    field,
                    expected: mesh.element_count(),
                    found,
                });
            }
        }
        for (element, (&scale, slopes)) in scales.iter().zip(derivatives).enumerate() {
            if element % ASSEMBLY_TILE == 0 {
                checkpoint(cx, "assemble-enthalpy-jacobian-input", element)?;
            }
            crate::require_finite("element conductivity scale", scale)?;
            if scale <= 0.0 {
                return Err(ConductionError::Conductivity {
                    what: format!("element {element} conductivity scale must be positive"),
                });
            }
            for &slope in slopes {
                crate::require_finite("element conductivity scale derivative", slope)?;
            }
        }
    }
    for (vertex, (&t, &slope)) in temperature.iter().zip(temperature_derivatives).enumerate() {
        if vertex % ASSEMBLY_TILE == 0 {
            checkpoint(cx, "assemble-enthalpy-jacobian-input", vertex)?;
        }
        crate::require_finite("temperature iterate", t)?;
        crate::require_finite("enthalpy temperature derivative", slope)?;
        if slope < 0.0 {
            return Err(ConductionError::Config {
                parameter: "enthalpy temperature derivative",
                what: format!("vertex {vertex} temperature derivative must be nonnegative"),
            });
        }
    }
    assemble_transport_jacobian(
        cx,
        mesh,
        boundary,
        material,
        temperature,
        Some(temperature_derivatives),
        element_scales,
        element_scale_derivatives,
        interfaces,
        element_materials,
        enthalpy_moments,
    )
}

// The temperature and enthalpy charts share the same element geometry,
// constitutive Jacobian and boundary/contact owners. Enthalpy/phase laws do not
// enter this assembler: their caller supplies the declared chart derivatives.
#[allow(clippy::too_many_arguments)]
fn assemble_transport_jacobian(
    cx: &Cx<'_>,
    mesh: &ConductionMesh,
    boundary: &ThermalBoundary,
    material: &ConductivityModel,
    temperature: &[f64],
    temperature_derivatives: Option<&[f64]>,
    element_scales: Option<&[f64]>,
    element_scale_derivatives: Option<&[[f64; 4]]>,
    interfaces: Option<&ThermalInterfaces>,
    element_materials: Option<&ElementMaterials>,
    enthalpy_moments: Option<&[ElementConductivity]>,
) -> Result<Csr, ConductionError> {
    if let Some(interfaces) = interfaces {
        interfaces.validate_for(mesh, boundary)?;
    } else {
        ThermalInterfaces::require_no_undeclared(mesh)?;
    }
    if let Some(assigned) = element_materials {
        assigned.validate_for(mesh)?;
    }
    let n = mesh.vertex_count();
    if temperature.len() != n {
        return Err(ConductionError::FieldLength {
            field: "temperature iterate",
            expected: n,
            found: temperature.len(),
        });
    }
    let ne = mesh.element_count();
    // Sixteen conduction entries per tet and at most nine per Robin face; the
    // optional phase, conductivity-derivative and coating terms may grow it.
    let mut coo = Coo::with_capacity(n, n, 16 * ne + 9 * mesh.boundary().len());
    let mut discard = vec![0.0f64; n];
    let mut start = 0usize;
    while start < ne {
        checkpoint(cx, "assemble-jacobian", start)?;
        let end = (start + ASSEMBLY_TILE).min(ne);
        for e in start..end {
            let tet = mesh.complex().tets[e];
            let moments = match enthalpy_moments {
                Some(moments) => moments[e],
                None => {
                    let model = conductivity_model(material, element_materials, e)?;
                    checked_element_conductivity(Some(cx), mesh, e, model, temperature, true)?
                }
            };
            let ke = element_stiffness(mesh, e, &moments.tensor);
            let scale = element_scales.map_or(1.0, |scales| scales[e]);
            let phase_load = element_scale_derivatives
                .map(|_| element_conduction_action(mesh, e, &moments.tensor, temperature));
            for a in 0..4 {
                for b in 0..4 {
                    let mut entry = ke[a][b];
                    if let Some(slopes) = temperature_derivatives {
                        entry *= scale;
                        entry *= slopes[tet[b] as usize];
                        crate::require_finite("enthalpy transport Jacobian", entry)?;
                    }
                    coo.push(tet[a] as usize, tet[b] as usize, entry);
                }
                if let (Some(derivatives), Some(load)) = (element_scale_derivatives, phase_load) {
                    let residual = load[a];
                    for c in 0..4 {
                        let entry = residual * derivatives[e][c];
                        crate::require_finite("enthalpy phase conductivity Jacobian", entry)?;
                        coo.push(tet[a] as usize, tet[c] as usize, entry);
                    }
                }
            }
            if moments.derivatives == [[[0.0; 3]; 3]; 4] {
                continue;
            }
            let g = &mesh.geometry().grads[e];
            let volume = mesh.element_volume(e);
            // ∇T_h on this element (constant).
            let grad_t = element_gradient(mesh, e, temperature);
            // <λ_c K'(T_h)>·∇T_h. Distinct columns are necessary when
            // the P1 field crosses a source knot.
            let mut kpg = [[0.0f64; 3]; 4];
            for (column, kp) in kpg.iter_mut().zip(moments.derivatives) {
                for (i, value) in column.iter_mut().enumerate() {
                    *value = kp[i][0]
                        .mul_add(grad_t[0], kp[i][1].mul_add(grad_t[1], kp[i][2] * grad_t[2]));
                }
            }
            for c in 0..4 {
                let column = element::weak_load(volume, g, kpg[c]);
                for a in 0..4 {
                    let mut entry = column[a];
                    if let Some(slopes) = temperature_derivatives {
                        entry *= scale;
                        // Original phase moments already differentiate K with
                        // respect to h. Multiplying them by T'(h) would erase
                        // the conductivity response on a latent plateau.
                        if enthalpy_moments.is_none() {
                            entry *= slopes[tet[c] as usize];
                        }
                        crate::require_finite("enthalpy conductivity Jacobian", entry)?;
                    }
                    coo.push(tet[a] as usize, tet[c] as usize, entry);
                }
            }
        }
        start = end;
    }
    if let Some(slopes) = temperature_derivatives {
        // Assemble these terms through their unchanged owners, then apply only
        // the temperature chart. A bulk phase multiplier cannot scale a Robin
        // face or a contact transfer law.
        let mut boundary_coo = Coo::new(n, n);
        assemble_boundary(
            cx,
            mesh,
            boundary,
            temperature,
            true,
            &mut boundary_coo,
            &mut discard,
            None,
        )?;
        if let Some(interfaces) = interfaces {
            interfaces.assemble_into(cx, &mut boundary_coo)?;
        }
        let boundary_tangent = boundary_coo.assemble();
        let mut visited = 0usize;
        for row in 0..n {
            if row % ASSEMBLY_TILE == 0 {
                checkpoint(cx, "assemble-enthalpy-jacobian-boundary", row)?;
            }
            let (columns, entries) = boundary_tangent.row(row);
            for (&column, &entry) in columns.iter().zip(entries) {
                if visited % ASSEMBLY_TILE == 0 {
                    checkpoint(cx, "assemble-enthalpy-jacobian-boundary", visited)?;
                }
                let entry = entry * slopes[column];
                crate::require_finite("enthalpy boundary/contact Jacobian", entry)?;
                coo.push(row, column, entry);
                visited += 1;
            }
        }
    } else {
        assemble_boundary(
            cx,
            mesh,
            boundary,
            temperature,
            true,
            &mut coo,
            &mut discard,
            None,
        )?;
        if let Some(interfaces) = interfaces {
            interfaces.assemble_into(cx, &mut coo)?;
        }
    }
    let tangent = coo.assemble();
    if temperature_derivatives.is_some() {
        checkpoint(cx, "assemble-enthalpy-jacobian", n)?;
    }
    Ok(tangent)
}

/// Eliminate the Dirichlet rows/columns: returns `(A_ff, b_f)` with
/// `b_f = rhs_f − A_fd · T_D`.
#[must_use]
pub fn reduce(system: &AssembledSystem, dofs: &DofMap) -> (Csr, Vec<f64>) {
    let (a, b) = reduce_matrix_and_lift(&system.operator, dofs);
    let mut rhs = Vec::with_capacity(dofs.n());
    for (i, &v) in dofs.free().iter().enumerate() {
        rhs.push(system.load[v] + b[i]);
    }
    (a, rhs)
}

/// Eliminate the Dirichlet rows/columns of a bare matrix, returning the
/// reduced matrix and the lift `−A_fd · T_D`.
#[must_use]
pub fn reduce_matrix_and_lift(matrix: &Csr, dofs: &DofMap) -> (Csr, Vec<f64>) {
    let nf = dofs.n();
    // The free-free block holds at most every stored entry of `matrix`.
    let mut coo = Coo::with_capacity(nf, nf, matrix.nnz());
    let mut lift = vec![0.0f64; nf];
    let prescribed = dofs.prescribed();
    for (i, &v) in dofs.free().iter().enumerate() {
        let (cols, vals) = matrix.row(v);
        for (&c, &value) in cols.iter().zip(vals) {
            let s = dofs.slot[c];
            if s == usize::MAX {
                lift[i] -= value * prescribed[c];
            } else {
                coo.push(i, s, value);
            }
        }
    }
    (coo.assemble(), lift)
}

/// The free-dof physical residual `R = (A·T_full − load)|_free`.
/// Uses the original assembly's temperature-difference coordinate so a
/// uniform Kelvin offset does not create internal conductive heat.
#[must_use]
pub fn residual(system: &AssembledSystem, dofs: &DofMap, full_temperature: &[f64]) -> Vec<f64> {
    dofs.free()
        .iter()
        .map(|&v| system.heat_residual_row(v, full_temperature))
        .collect()
}

/// The full-vector residual `A·T_full − load`, whose Dirichlet entries
/// are the nodal reaction fluxes used by the energy balance. Source and Robin
/// terms share the original centered assembly used by the free-node residual.
#[must_use]
pub fn full_residual(system: &AssembledSystem, full_temperature: &[f64]) -> Vec<f64> {
    (0..full_temperature.len())
        .map(|vertex| system.heat_residual_row(vertex, full_temperature))
        .collect()
}
