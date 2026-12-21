//! Flat-facet CST/DKT shells. Nodal coordinates are three displacements and
//! three PHYSICAL axial rotations, not plate slopes. In a local tangent frame
//! the DKT slopes are (w_x,w_y)=(-theta_y,theta_x). Drilling stabilization
//! penalizes rotation relative to membrane spin, preserving rigid motions.
//! Explicit lumped or consistent P1/director mass and the existing fs-modal
//! solver are used. Legacy assembly entry points retain their lumped pencils.
//! Moderate rotations, facet-local material axes; no plastic forming model.

use crate::parallel::{
    SHELL_TILE, assembly_workers, band_bounds, cached_host_pool, push_banded,
};
use crate::{PlateError, PlateSection, dkt_stiffness};
use core::ops::ControlFlow;
use fs_exec::{CancelGate, Cancelled, Cx, RunError, TileKernel, TilePlan};
use fs_modal::{SliceOptions, SliceReport, slice_window};
use fs_sparse::{Coo, Csr, TripletBand, assemble_banded_tiles};

/// Independent effective-sheet membrane and bending sections.
pub mod section;
/// In-plane static response of an arbitrary triangulated flat sheet.
pub mod plane;
pub use section::ShellSection;
use section::Section;
/// Consistent midsurface/director inertia and the numerical drilling gauge.
pub mod inertia;
pub use inertia::{CstDktMass, ReferenceDensityMoments};
use inertia::ReferenceInertia;
/// Full-coordinate loads from uniform reference-frame body acceleration.
pub mod body_acceleration;
use body_acceleration::ShellBodyAcceleration;
/// Physical membrane/bending loss on the original CST/DKT strain field.
pub mod viscosity;
/// Passive hereditary membrane/bending branches on the same physical strains.
pub mod relaxation;

impl ReferenceDensityMoments {
    /// Consume the existing laminate owner's exact mass moments, normalized by
    /// its total reference thickness. Applying these values with thickness `h`
    /// scales every layer and the reference offset by `h/source_thickness`.
    /// Layer fractions and the sign of the source's first moment are retained.
    /// The mesh must represent that declared reference surface and normal.
    ///
    /// This adapter supplies inertia only. CST/DKT stiffness stays independently
    /// declared; full laminate A/B/D and transverse shear use the existing
    /// [`mitc::ShearShellSection::from_laminate`] constitutive path.
    /// # Errors
    /// Unrepresentable normalization or nonpositive mass variance.
    pub fn from_laminate(section: &fs_material::laminate::LaminateSection)
        -> Result<Self, PlateError> {
        let h = section.total_thickness_m();
        Self::new(section.i0_kg_m2() / h, section.i1_kg_m() / h / h,
            section.i2_kg() / h / h / h)
    }
}

/// Radially sampled shells, thickness fields and explicit surface indentations.
pub mod profile;
/// Explicit non-axisymmetric midsurfaces, nodal thickness and facet materials.
pub mod survey;
/// Nonlinear membrane energy projected from the same shell geometry.
pub mod reduction;
/// Original oriented pressure/normal-flow traces on mechanical midsurfaces.
pub mod pressure;
/// Shared work-conjugate point/skin rows on original six-DOF shell nodes.
pub mod point;
/// Circular prestressed films through the existing DKT/membrane assembly.
pub mod head;
/// Bonded 3-D beam reinforcement with reciprocal eccentric stiffness and mass.
pub mod stiffened;
/// Static dead loading and vibrations about the resulting stable equilibrium.
pub mod preload;

/// Shear-deformable triangular shells with condensed rotation enrichment.
pub mod mitc;

/// Declared section/height-map arching and independent graduation fields.
pub mod arching;

/// Work-conjugate dual-mortar ties and eccentric junctions between shell components.
pub mod junction;

/// Finite-thickness compliant-adhesive shear transfer between shells and curved
/// eccentric Timoshenko reinforcements (`frankensim-gok0x`).
pub mod bonded_stiffener;

/// Acoustic fluid-boundary ownership audit and cavity skin closure.
pub mod ownership;

/// Relative membrane-spin stabilization; numerical, not a material property.
pub const DRILLING_ALPHA: f64 = 1e-3;

/// Triangular midsurface, in metres. Each node has (u,v,w,theta_x,theta_y,theta_z).
#[derive(Debug, Clone, PartialEq)]
pub struct ShellMesh {
    /// Cartesian midsurface positions.
    pub nodes: Vec<[f64; 3]>,
    /// Oriented triangle indices.
    pub tris: Vec<[usize; 3]>,
}
impl ShellMesh {
    /// Admit finite coordinates and nondegenerate, in-range triangles.
    /// # Errors
    /// Empty, nonfinite, invalid-index or degenerate mesh.
    pub fn new(nodes: Vec<[f64; 3]>, tris: Vec<[usize; 3]>) -> Result<Self, PlateError> {
        let mesh = Self { nodes, tris };
        mesh.validate()?;
        Ok(mesh)
    }
    /// Number of positions.
    #[must_use]
    pub fn node_count(&self) -> usize { self.nodes.len() }
    /// Number of facets.
    #[must_use]
    pub fn element_count(&self) -> usize { self.tris.len() }
    fn validate(&self) -> Result<(), PlateError> {
        if self.nodes.len() < 3 || self.tris.is_empty()
            || self.nodes.iter().flatten().any(|x| !x.is_finite()) {
            return Err(PlateError::BadSection { what: "shell requires finite nonempty geometry" });
        }
        for e in 0..self.tris.len() { self.facet(e)?; }
        Ok(())
    }
    /// Local orthonormal frame and constant P1 derivatives for one facet.
    /// This same geometry is usable by modal nonlinear membrane reductions.
    /// # Errors
    /// Out-of-range element/node, nonfinite or degenerate geometry.
    pub fn facet(&self, element: usize) -> Result<FacetGeometry, PlateError> {
        let fail = || PlateError::DegenerateElement { element, twice_area: 0.0 };
        let tri = self.tris.get(element).ok_or_else(fail)?;
        for &n in tri {
            if n >= self.nodes.len() { return Err(PlateError::BadBoundary { node: n, node_count: self.nodes.len() }); }
        }
        let a = sub(self.nodes[tri[1]], self.nodes[tri[0]]);
        let b = sub(self.nodes[tri[2]], self.nodes[tri[0]]);
        let length = norm(a);
        let normal = cross(a, b);
        let twice_area = norm(normal);
        if !length.is_finite() || length < 1e-12 || !twice_area.is_finite() || twice_area < 2e-14 { return Err(fail()); }
        let ex = a.map(|v| v / length);
        let ez = normal.map(|v| v / twice_area);
        let ey = cross(ez, ex);
        let x = [0.0, length, dot(b, ex)];
        let y = [0.0, 0.0, dot(b, ey)];
        let gradient = p1_gradient(x, y, twice_area);
        Ok(FacetGeometry { frame: [ex, ey, ez], x, y, area_m2: 0.5*twice_area, gradient })
    }
}
fn sub(a: [f64;3], b: [f64;3]) -> [f64;3] { [a[0]-b[0],a[1]-b[1],a[2]-b[2]] }
fn dot(a: [f64;3], b: [f64;3]) -> f64 { a[0]*b[0]+a[1]*b[1]+a[2]*b[2] }
fn cross(a: [f64;3], b: [f64;3]) -> [f64;3] { [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]] }
fn norm(a: [f64;3]) -> f64 { dot(a,a).sqrt() }

/// Element geometry shared by stiffness and physical modal strain projections.
#[derive(Debug, Clone, Copy)]
pub struct FacetGeometry {
    /// Rows ex, ey, ez mapping Cartesian vectors to local tangent coordinates.
    pub frame: [[f64;3];3],
    /// Local nodal x coordinates [m].
    pub x: [f64;3],
    /// Local nodal y coordinates [m].
    pub y: [f64;3],
    /// Midsurface facet area [m^2].
    pub area_m2: f64,
    /// P1 shape derivatives, [node][x/y], in [1/m].
    pub gradient: [[f64;2];3],
}

/// Strong essential boundary conditions. Compliant supports belong at ports.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShellSupport {
    /// No constrained degrees of freedom (six rigid modes remain).
    Free,
    /// All translations and physical rotations constrained.
    Clamped,
    /// Translations constrained, physical rotations free.
    Pinned,
}
/// Reduced stiffness/mass pencil, with explicit full-to-free coordinate map.
#[derive(Debug, Clone)]
pub struct ShellModel {
    /// Membrane, bending and relative-spin stabilization stiffness.
    pub k: Csr,
    /// Positive translational and rotary inertia in the chosen kinetic model.
    pub m: Csr,
    /// Full DOF (6*node+component) to free coordinate.
    pub dof_map: Vec<Option<usize>>,
    /// Free coordinate count.
    pub free: usize,
}

/// Assemble a homogeneous shell using the same element path as thickness fields.
/// # Errors
/// Invalid geometry, section, boundary, mass or unrepresentable assembly.
pub fn assemble_shell(mesh: &ShellMesh, section: &PlateSection,
    boundary_nodes: &[usize], support: ShellSupport) -> Result<ShellModel, PlateError> {
    assemble(mesh, core::slice::from_ref(section), true, boundary_nodes, support)
}
/// Assemble a homogeneous shell with an explicit relative-spin drilling penalty `drilling_alpha`.
/// # Errors
/// Invalid geometry, section, boundary, drilling penalty, mass or unrepresentable assembly.
pub fn assemble_shell_with_drilling(mesh: &ShellMesh, section: &PlateSection,
    boundary_nodes: &[usize], support: ShellSupport, drilling_alpha: f64) -> Result<ShellModel, PlateError> {
    if !drilling_alpha.is_finite() || drilling_alpha <= 0.0 {
        return Err(PlateError::BadSection { what: "positive finite drilling_alpha required" });
    }
    assemble_with_alpha(mesh, core::slice::from_ref(section), true, boundary_nodes, support, drilling_alpha)
}
/// Assemble one explicit material/thickness section per facet. D is expressed
/// in that facet's ex/ey axes; rotate anisotropic data into those axes beforehand.
/// There is no thickness averaging across facets and no inferred density.
/// # Errors
/// Section count, physical admission, mesh, boundary or finite-set refusal.
pub fn assemble_shell_sections(mesh: &ShellMesh, sections: &[PlateSection],
    boundary_nodes: &[usize], support: ShellSupport) -> Result<ShellModel, PlateError> {
    if sections.len() != mesh.tris.len() {
        return Err(PlateError::SectionCount { expected: mesh.tris.len(), actual: sections.len() });
    }
    assemble(mesh, sections, false, boundary_nodes, support)
}
/// Assemble independently characterized membrane A and bending D on the SAME
/// CST/DKT operators. Both matrices are in each facet's ex/ey frame. There is
/// no inferred solid thickness law or second shell solver.
/// # Errors
/// Section count, physical admission, mesh, boundary or finite-set refusal.
pub fn assemble_shell_materials(mesh: &ShellMesh, sections: &[ShellSection],
    boundary_nodes: &[usize], support: ShellSupport) -> Result<ShellModel, PlateError> {
    if sections.len() != mesh.tris.len() {
        return Err(PlateError::SectionCount { expected: mesh.tris.len(), actual: sections.len() });
    }
    assemble(mesh, sections, false, boundary_nodes, support)
}
/// Homogeneous shell with explicit P1/director or legacy lumped inertia.
/// # Errors
/// The geometry, section, support and arithmetic refusals of [`assemble_shell`].
pub fn assemble_shell_with_mass(mesh: &ShellMesh, section: &PlateSection,
    boundary_nodes: &[usize], support: ShellSupport, mass: CstDktMass) -> Result<ShellModel, PlateError> {
    assemble_with_inertia(mesh, core::slice::from_ref(section), true, boundary_nodes,
        support, DRILLING_ALPHA, mass, None)
}
/// Piecewise material/thickness sections with explicit shell inertia.
/// # Errors
/// The same refusals as [`assemble_shell_sections`].
pub fn assemble_shell_sections_with_mass(mesh: &ShellMesh, sections: &[PlateSection],
    boundary_nodes: &[usize], support: ShellSupport, mass: CstDktMass) -> Result<ShellModel, PlateError> {
    assemble_with_inertia(mesh, sections, false, boundary_nodes, support, DRILLING_ALPHA, mass, None)
}
/// Independent membrane/bending sections with explicit shell inertia.
/// # Errors
/// The same refusals as [`assemble_shell_materials`].
pub fn assemble_shell_materials_with_mass(mesh: &ShellMesh, sections: &[ShellSection],
    boundary_nodes: &[usize], support: ShellSupport, mass: CstDktMass) -> Result<ShellModel, PlateError> {
    assemble_with_inertia(mesh, sections, false, boundary_nodes, support, DRILLING_ALPHA, mass, None)
}

/// Homogeneous stiffness/thickness with an explicit P1 reference-density field.
/// Each facet supplies three positive densities [kg/m³] in its original corner
/// order; neighboring facets need not agree at a material interface. The field
/// replaces the section's scalar density in consistent inertia only.
/// # Errors
/// Invalid sections, geometry, density count/values, support or inertia arithmetic.
pub fn assemble_shell_with_reference_density(mesh: &ShellMesh, section: &PlateSection,
    reference_corner_density_kg_m3: &[[f64;3]], boundary_nodes: &[usize], support: ShellSupport)
    -> Result<ShellModel, PlateError> {
    assemble_with_reference_inertia(mesh, core::slice::from_ref(section), true, boundary_nodes,
        support, DRILLING_ALPHA, CstDktMass::Consistent, None, Some(ReferenceInertia::Density(reference_corner_density_kg_m3)))
}

/// Piecewise stiffness/thickness with the same explicit P1 reference inventory.
/// The original consistent translational/director mass and drilling-rate gauge
/// integrate density locally; cell means do not replace mass or its moments.
/// Density is fixed reference data, not a live mass-transfer or thermal law.
/// # Errors
/// Invalid sections, geometry, density count/values, support or inertia arithmetic.
pub fn assemble_shell_sections_with_reference_density(mesh: &ShellMesh, sections: &[PlateSection],
    reference_corner_density_kg_m3: &[[f64;3]], boundary_nodes: &[usize], support: ShellSupport)
    -> Result<ShellModel, PlateError> {
    assemble_with_reference_inertia(mesh, sections, false, boundary_nodes,
        support, DRILLING_ALPHA, CstDktMass::Consistent, None, Some(ReferenceInertia::Density(reference_corner_density_kg_m3)))
}

/// Independent membrane/bending sections with the same graded reference inertia.
/// No elastic coefficient or effective membrane/bending relation is inferred
/// from density. All mode and pressure-port consumers retain this actual mass.
/// # Errors
/// Invalid sections, geometry, density count/values, support or inertia arithmetic.
pub fn assemble_shell_materials_with_reference_density(mesh: &ShellMesh, sections: &[ShellSection],
    reference_corner_density_kg_m3: &[[f64;3]], boundary_nodes: &[usize], support: ShellSupport)
    -> Result<ShellModel, PlateError> {
    assemble_with_reference_inertia(mesh, sections, false, boundary_nodes,
        support, DRILLING_ALPHA, CstDktMass::Consistent, None, Some(ReferenceInertia::Density(reference_corner_density_kg_m3)))
}

/// Independently declared uniform stiffness/thickness with layered inertia.
/// Three normalized density-moment values per facet are P1 fields in original
/// corner order. Consistent mass retains the signed first moment, including
/// translation/director coupling from an asymmetric coating or reference offset.
/// # Errors
/// Invalid section, geometry, moment count, support, or inertia arithmetic.
pub fn assemble_shell_with_reference_density_moments(mesh: &ShellMesh, section: &PlateSection,
    reference_corner_moments: &[[ReferenceDensityMoments;3]], boundary_nodes: &[usize], support: ShellSupport)
    -> Result<ShellModel, PlateError> {
    assemble_with_reference_inertia(mesh, core::slice::from_ref(section), true, boundary_nodes,
        support, DRILLING_ALPHA, CstDktMass::Consistent, None, Some(ReferenceInertia::Moments(reference_corner_moments)))
}

/// Per-facet elastic sections with the same full reference density moments.
/// The section thickness scales the normalized layer geometry; no elastic
/// modulus or membrane/bending coupling is inferred from these mass moments.
/// # Errors
/// Invalid sections, geometry, moment count, support, or inertia arithmetic.
pub fn assemble_shell_sections_with_reference_density_moments(mesh: &ShellMesh, sections: &[PlateSection],
    reference_corner_moments: &[[ReferenceDensityMoments;3]], boundary_nodes: &[usize], support: ShellSupport)
    -> Result<ShellModel, PlateError> {
    assemble_with_reference_inertia(mesh, sections, false, boundary_nodes,
        support, DRILLING_ALPHA, CstDktMass::Consistent, None, Some(ReferenceInertia::Moments(reference_corner_moments)))
}

/// Independent membrane/bending sections with layered, possibly graded inertia.
/// All original modal and pressure consumers receive this consistent mass.
/// This supplies no laminate B stiffness; use the MITC laminate constitutive
/// adapter when the physical specimen requires that elastic coupling.
/// # Errors
/// Invalid sections, geometry, moment count, support, or inertia arithmetic.
pub fn assemble_shell_materials_with_reference_density_moments(mesh: &ShellMesh, sections: &[ShellSection],
    reference_corner_moments: &[[ReferenceDensityMoments;3]], boundary_nodes: &[usize], support: ShellSupport)
    -> Result<ShellModel, PlateError> {
    assemble_with_reference_inertia(mesh, sections, false, boundary_nodes,
        support, DRILLING_ALPHA, CstDktMass::Consistent, None, Some(ReferenceInertia::Moments(reference_corner_moments)))
}

fn assemble<S: Section>(mesh: &ShellMesh, sections: &[S], uniform: bool,
    boundary_nodes: &[usize], support: ShellSupport) -> Result<ShellModel, PlateError> {
    assemble_with_alpha(mesh, sections, uniform, boundary_nodes, support, DRILLING_ALPHA)
}
fn assemble_with_alpha<S: Section>(mesh: &ShellMesh, sections: &[S], uniform: bool,
    boundary_nodes: &[usize], support: ShellSupport, drilling_alpha: f64) -> Result<ShellModel, PlateError> {
    assemble_with_inertia(mesh, sections, uniform, boundary_nodes, support, drilling_alpha, CstDktMass::Lumped, None)
}
#[allow(clippy::too_many_arguments)] // Same assembler, with an optional measured kinetic thickness field.
fn assemble_with_inertia<S: Section>(mesh: &ShellMesh, sections: &[S], uniform: bool,
    boundary_nodes: &[usize], support: ShellSupport, drilling_alpha: f64, inertia: CstDktMass,
    nodal_thickness: Option<&[f64]>)
    -> Result<ShellModel, PlateError> {
    assemble_with_reference_inertia(mesh, sections, uniform, boundary_nodes, support,
        drilling_alpha, inertia, nodal_thickness, None)
}

#[allow(clippy::too_many_arguments)] // The same assembly with explicit reference fields, never a second mass owner.
fn assemble_with_reference_inertia<S: Section>(mesh: &ShellMesh, sections: &[S], uniform: bool,
    boundary_nodes: &[usize], support: ShellSupport, drilling_alpha: f64, inertia: CstDktMass,
    nodal_thickness: Option<&[f64]>, reference_inertia: Option<ReferenceInertia<'_>>)
    -> Result<ShellModel, PlateError> {
    assemble_with_reference_inertia_and_body_acceleration(mesh, sections, uniform,
        boundary_nodes, support, drilling_alpha, inertia, nodal_thickness,
        reference_inertia, None)
}

// Optional full-load response shares these exact element masses and frame maps.
// Original callers retain their arithmetic and allocate no response cache.
#[allow(clippy::too_many_arguments)]
fn assemble_with_reference_inertia_and_body_acceleration<S: Section>(
    mesh: &ShellMesh, sections: &[S], uniform: bool, boundary_nodes: &[usize],
    support: ShellSupport, drilling_alpha: f64, inertia: CstDktMass,
    nodal_thickness: Option<&[f64]>, reference_inertia: Option<ReferenceInertia<'_>>,
    mut body_acceleration: Option<&mut ShellBodyAcceleration>,
) -> Result<ShellModel, PlateError> {
    mesh.validate()?;
    if let Some(h) = nodal_thickness {
        if h.len() != mesh.nodes.len() || h.iter().any(|v| !v.is_finite() || *v <= 0.0) {
            return Err(PlateError::BadSection { what: "shell inertia requires positive finite thickness at every node" });
        }
    }
    if let Some(field) = reference_inertia {
        field.validate(mesh.tris.len())?;
        if inertia != CstDktMass::Consistent {
            return Err(PlateError::BadSection { what: "graded reference density requires consistent shell inertia" });
        }
    }
    let expected = if uniform { 1 } else { mesh.tris.len() };
    if sections.len() != expected {
        return Err(PlateError::SectionCount { expected, actual: sections.len() });
    }
    for section in sections { section.validate_section()?; }
    let ndof = mesh.nodes.len().checked_mul(6).ok_or(PlateError::BadSection { what: "shell DOF overflow" })?;
    let mut constrained = vec![false; ndof];
    for &node in boundary_nodes {
        if node >= mesh.nodes.len() { return Err(PlateError::BadBoundary { node, node_count: mesh.nodes.len() }); }
        let count = match support { ShellSupport::Free => 0, ShellSupport::Pinned => 3, ShellSupport::Clamped => 6 };
        for c in 0..count { constrained[6*node+c] = true; }
    }
    let mut free = 0;
    let dof_map: Vec<_> = constrained.iter().map(|fixed| if *fixed { None } else { let i=free; free+=1; Some(i) }).collect();
    if free == 0 { return Err(PlateError::BadSection { what: "shell has no free coordinates" }); }
    if let Some(response) = body_acceleration.as_deref_mut() {
        response.initialize(ndof);
    }
    let workers = assembly_workers();
    if workers > 1 && mesh.tris.len() > SHELL_TILE {
        if let Some(result) = assemble_shell_tiled(
            mesh,
            sections,
            uniform,
            drilling_alpha,
            inertia,
            nodal_thickness,
            reference_inertia,
            &dof_map,
            free,
            body_acceleration.as_deref_mut(),
            workers,
        ) {
            return result;
        }
    }
    let mut k = Coo::new(free,free);
    let mut mass = if inertia == CstDktMass::Lumped { vec![0.0;free] } else { Vec::new() };
    let mut consistent = Coo::new(free,free);
    for (e,tri) in mesh.tris.iter().enumerate() {
        let section = &sections[if uniform { 0 } else { e }];
        let g = mesh.facet(e)?;
        let local = local_stiffness_with_alpha(&g,section,e,drilling_alpha)?;
        let local_mass = if inertia == CstDktMass::Consistent {
            Some(match (nodal_thickness, reference_inertia) {
                (thickness, Some(field)) => field.consistent_mass_at(
                    e, &g, section.plate(), thickness.map(|h| tri.map(|i| h[i])))?,
                (Some(h), None) => self::inertia::consistent_mass_with_thickness(&g, section.plate(), tri.map(|i| h[i]))?,
                (None, None) => self::inertia::consistent_mass(&g, section.plate())?,
            })
        } else { None };
        // Transform translations and physical axial rotations with the same R.
        for i in 0..18 {
            let full_i = 6*tri[i/6]+i%6;
            let ri = dof_map[full_i];
            if ri.is_none() && body_acceleration.is_none() { continue; }
            for j in 0..18 {
                let full_j = 6*tri[j/6]+j%6;
                let cj = dof_map[full_j];
                if cj.is_none() && body_acceleration.is_none() { continue; }
                let bi=6*(i/6)+3*((i%6)/3);
                let bj=6*(j/6)+3*((j%6)/3);
                if let (Some(ri), Some(cj)) = (ri, cj) {
                    let mut value=0.0;
                    for p in 0..3 { for q in 0..3 {
                        value += g.frame[p][i%3]*local[(bi+p)*18+bj+q]*g.frame[q][j%3];
                    }}
                    if !value.is_finite() { return Err(PlateError::BadSection { what: "shell stiffness overflow" }); }
                    k.push(ri,cj,value);
                }
                if let Some(me) = &local_mass { if i <= j {
                    let mut value = 0.0;
                    for p in 0..3 { for q in 0..3 {
                        value += g.frame[p][i%3]*me[(bi+p)*18+bj+q]*g.frame[q][j%3];
                    }}
                    if !value.is_finite() {
                        return Err(PlateError::BadSection { what: "shell inertia rotation overflow" });
                    }
                    if value != 0.0 {
                        if let (Some(ri), Some(cj)) = (ri, cj) {
                            consistent.push(ri,cj,value);
                            if i != j { consistent.push(cj,ri,value); }
                        }
                        if let Some(response) = body_acceleration.as_deref_mut() {
                            response.accumulate_symmetric(full_i, full_j, value)?;
                        }
                    }
                }}
            }
        }
        if inertia == CstDktMass::Lumped {
            let section = section.plate();
            let m=section.density*section.thickness*g.area_m2/3.0;
            let jr=m*section.thickness*section.thickness/12.0;
            for &node in tri { for c in 0..6 {
                if let Some(i)=dof_map[6*node+c] { mass[i]+=if c<3 {m} else {jr}; }
                if c < 3 {
                    if let Some(response) = body_acceleration.as_deref_mut() {
                        response.accumulate_symmetric(6*node+c, 6*node+c, m)?;
                    }
                }
            }}
        }
    }
    if inertia == CstDktMass::Consistent {
        let m = consistent.assemble();
        if (0..free).any(|r| !m.get(r,r).is_finite() || m.get(r,r) <= 0.0
            || m.row(r).1.iter().any(|v| !v.is_finite())) {
            return Err(PlateError::BadSection { what: "shell contains unrepresented or overflowing consistent inertia" });
        }
        return Ok(ShellModel { k:k.assemble(),m,dof_map,free });
    }
    let mut m = Coo::new(free,free);
    for (i,&value) in mass.iter().enumerate() {
        // An isolated coordinate is a mesh error, not permission to invent mass.
        if !value.is_finite() || value<=0.0 { return Err(PlateError::BadSection { what: "shell contains unrepresented mass or isolated free nodes" }); }
        m.push(i,i,value);
    }
    Ok(ShellModel { k:k.assemble(),m:m.assemble(),dof_map,free })
}

struct ShellTileChunk {
    first_error: Option<PlateError>,
    k_bands: Vec<TripletBand>,
    m_bands: Vec<TripletBand>,
    lumped_deltas: Vec<(usize, f64)>,
    body_accel_deltas: Vec<(usize, usize, f64)>,
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn assemble_shell_tiled<S: Section>(
    mesh: &ShellMesh,
    sections: &[S],
    uniform: bool,
    drilling_alpha: f64,
    inertia: CstDktMass,
    nodal_thickness: Option<&[f64]>,
    reference_inertia: Option<ReferenceInertia<'_>>,
    dof_map: &[Option<usize>],
    free: usize,
    mut body_acceleration: Option<&mut ShellBodyAcceleration>,
    workers: usize,
) -> Option<Result<ShellModel, PlateError>> {
    let host = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
    let active_workers = workers.max(1).min(host);
    let num_bands = active_workers.min(free).max(1);
    let want_accel = body_acceleration.is_some();

    struct ShellAssembleKernel<'a, S: Section> {
        mesh: &'a ShellMesh,
        sections: &'a [S],
        uniform: bool,
        drilling_alpha: f64,
        inertia: CstDktMass,
        nodal_thickness: Option<&'a [f64]>,
        reference_inertia: Option<ReferenceInertia<'a>>,
        dof_map: &'a [Option<usize>],
        free: usize,
        num_bands: usize,
        want_accel: bool,
    }

    impl<S: Section> TileKernel for ShellAssembleKernel<'_, S> {
        type Out = Vec<ShellTileChunk>;

        fn tiles(&self) -> TilePlan {
            let count = self.mesh.tris.len().div_ceil(SHELL_TILE);
            TilePlan::new("fs-plate:cst-dkt-shell-assemble", count as u64)
        }

        fn run(&self, tile: u64, _cx: &Cx<'_>) -> ControlFlow<Cancelled, Self::Out> {
            let nt = self.mesh.tris.len();
            let lo = (tile as usize).saturating_mul(SHELL_TILE).min(nt);
            let hi = lo.saturating_add(SHELL_TILE).min(nt);
            let len = hi - lo;
            let nb = self.num_bands;
            let free = self.free;
            let k_init_cap = (len * 162).max(64);
            let m_init_cap = if self.inertia == CstDktMass::Consistent {
                (len * 162).max(64)
            } else {
                0
            };

            let mut chunk = ShellTileChunk {
                first_error: None,
                k_bands: (0..nb).map(|_| TripletBand::with_capacity(0)).collect(),
                m_bands: if self.inertia == CstDktMass::Consistent {
                    (0..nb).map(|_| TripletBand::with_capacity(0)).collect()
                } else {
                    Vec::new()
                },
                lumped_deltas: if self.inertia == CstDktMass::Lumped {
                    Vec::with_capacity(len * 18)
                } else {
                    Vec::new()
                },
                body_accel_deltas: Vec::new(),
            };

            'facets: for e in lo..hi {
                let tri = &self.mesh.tris[e];
                let section = &self.sections[if self.uniform { 0 } else { e }];
                let g = match self.mesh.facet(e) {
                    Ok(g) => g,
                    Err(err) => {
                        chunk.first_error = Some(err);
                        break 'facets;
                    }
                };
                let local = match local_stiffness_with_alpha(&g, section, e, self.drilling_alpha) {
                    Ok(l) => l,
                    Err(err) => {
                        chunk.first_error = Some(err);
                        break 'facets;
                    }
                };
                let local_mass = if self.inertia == CstDktMass::Consistent {
                    let res = match (self.nodal_thickness, self.reference_inertia) {
                        (thickness, Some(field)) => field.consistent_mass_at(
                            e,
                            &g,
                            section.plate(),
                            thickness.map(|h| tri.map(|i| h[i])),
                        ),
                        (Some(h), None) => self::inertia::consistent_mass_with_thickness(
                            &g,
                            section.plate(),
                            tri.map(|i| h[i]),
                        ),
                        (None, None) => self::inertia::consistent_mass(&g, section.plate()),
                    };
                    match res {
                        Ok(me) => Some(me),
                        Err(err) => {
                            chunk.first_error = Some(err);
                            break 'facets;
                        }
                    }
                } else {
                    None
                };

                for i in 0..18 {
                    let full_i = 6 * tri[i / 6] + i % 6;
                    let ri = self.dof_map[full_i];
                    if ri.is_none() && !self.want_accel {
                        continue;
                    }
                    for j in 0..18 {
                        let full_j = 6 * tri[j / 6] + j % 6;
                        let cj = self.dof_map[full_j];
                        if cj.is_none() && !self.want_accel {
                            continue;
                        }
                        let bi = 6 * (i / 6) + 3 * ((i % 6) / 3);
                        let bj = 6 * (j / 6) + 3 * ((j % 6) / 3);
                        if let (Some(ri), Some(cj)) = (ri, cj) {
                            let mut value = 0.0;
                            for p in 0..3 {
                                for q in 0..3 {
                                    value += g.frame[p][i % 3]
                                        * local[(bi + p) * 18 + bj + q]
                                        * g.frame[q][j % 3];
                                }
                            }
                            if !value.is_finite() {
                                chunk.first_error = Some(PlateError::BadSection {
                                    what: "shell stiffness overflow",
                                });
                                break 'facets;
                            }
                            push_banded(&mut chunk.k_bands, ri, cj, value, free, nb, k_init_cap);
                        }
                        if let Some(me) = &local_mass {
                            if i <= j {
                                let mut value = 0.0;
                                for p in 0..3 {
                                    for q in 0..3 {
                                        value += g.frame[p][i % 3]
                                            * me[(bi + p) * 18 + bj + q]
                                            * g.frame[q][j % 3];
                                    }
                                }
                                if !value.is_finite() {
                                    chunk.first_error = Some(PlateError::BadSection {
                                        what: "shell inertia rotation overflow",
                                    });
                                    break 'facets;
                                }
                                if value != 0.0 {
                                    if let (Some(ri), Some(cj)) = (ri, cj) {
                                        push_banded(
                                            &mut chunk.m_bands,
                                            ri,
                                            cj,
                                            value,
                                            free,
                                            nb,
                                            m_init_cap,
                                        );
                                        if i != j {
                                            push_banded(
                                                &mut chunk.m_bands,
                                                cj,
                                                ri,
                                                value,
                                                free,
                                                nb,
                                                m_init_cap,
                                            );
                                        }
                                    }
                                    if self.want_accel {
                                        chunk.body_accel_deltas.push((full_i, full_j, value));
                                    }
                                }
                            }
                        }
                    }
                }
                if self.inertia == CstDktMass::Lumped {
                    let section = section.plate();
                    let m = section.density * section.thickness * g.area_m2 / 3.0;
                    let jr = m * section.thickness * section.thickness / 12.0;
                    for &node in tri {
                        for c in 0..6 {
                            if let Some(idx) = self.dof_map[6 * node + c] {
                                chunk.lumped_deltas.push((idx, if c < 3 { m } else { jr }));
                            }
                            if c < 3 && self.want_accel {
                                chunk.body_accel_deltas.push((6 * node + c, 6 * node + c, m));
                            }
                        }
                    }
                }
            }

            ControlFlow::Continue(vec![chunk])
        }
    }

    let kernel = ShellAssembleKernel {
        mesh,
        sections,
        uniform,
        drilling_alpha,
        inertia,
        nodal_thickness,
        reference_inertia,
        dof_map,
        free,
        num_bands,
        want_accel,
    };
    let pool = cached_host_pool(active_workers);
    let gate = CancelGate::new();
    let (result, _report) = pool.run_with_gate(&kernel, &gate);
    let chunks = match result {
        Ok(chunks) => chunks,
        Err(RunError::WorkerSpawn { .. }) => return None,
        Err(other) => panic!("unexpected TilePool refusal during fs-plate shell assembly: {other}"),
    };

    let mut mass = if inertia == CstDktMass::Lumped {
        vec![0.0; free]
    } else {
        Vec::new()
    };
    for chunk in &chunks {
        if let Some(err) = &chunk.first_error {
            return Some(Err(err.clone()));
        }
        if let Some(response) = body_acceleration.as_deref_mut() {
            for &(i, j, v) in &chunk.body_accel_deltas {
                if let Err(err) = response.accumulate_symmetric(i, j, v) {
                    return Some(Err(err));
                }
            }
        }
        for &(idx, v) in &chunk.lumped_deltas {
            mass[idx] += v;
        }
    }

    let bounds = band_bounds(free, num_bands);
    let k_refs: Vec<&[TripletBand]> = chunks.iter().map(|c| c.k_bands.as_slice()).collect();
    if inertia == CstDktMass::Consistent {
        let m_refs: Vec<&[TripletBand]> = chunks.iter().map(|c| c.m_bands.as_slice()).collect();
        let m = assemble_banded_tiles(free, free, &bounds, &m_refs);
        if (0..free).any(|r| {
            !m.get(r, r).is_finite()
                || m.get(r, r) <= 0.0
                || m.row(r).1.iter().any(|v| !v.is_finite())
        }) {
            return Some(Err(PlateError::BadSection {
                what: "shell contains unrepresented or overflowing consistent inertia",
            }));
        }
        let k = assemble_banded_tiles(free, free, &bounds, &k_refs);
        return Some(Ok(ShellModel {
            k,
            m,
            dof_map: dof_map.to_vec(),
            free,
        }));
    }

    let mut m_coo = Coo::new(free, free);
    for (i, &value) in mass.iter().enumerate() {
        if !value.is_finite() || value <= 0.0 {
            return Some(Err(PlateError::BadSection {
                what: "shell contains unrepresented mass or isolated free nodes",
            }));
        }
        m_coo.push(i, i, value);
    }
    let k = assemble_banded_tiles(free, free, &bounds, &k_refs);
    Some(Ok(ShellModel {
        k,
        m: m_coo.assemble(),
        dof_map: dof_map.to_vec(),
        free,
    }))
}
fn local_stiffness_with_alpha<S: Section>(g:&FacetGeometry, s:&S, element:usize, drilling_alpha:f64) -> Result<[f64;324],PlateError> {
    let mut k=[0.0;324];
    // Explicit effective A, or the legacy homogeneous solid-section lowering.
    let a=s.membrane()?;
    let b=membrane_strain_rows(g);
    for i in 0..18 { for j in 0..18 { for p in 0..3 { for q in 0..3 {
        k[i*18+j]+=g.area_m2*b[p][i]*a[3*p+q]*b[q][j];
    }}}}
    let bending = local_bending_stiffness_with_alpha(g, s, element, drilling_alpha)?;
    for (value, extra) in k.iter_mut().zip(bending) { *value += extra; }
    Ok(k)
}

// One CST strain map and one DKT slope-to-physical-rotation convention for
// elastic work and physical viscosity. Neither contains the drilling gauge.
fn membrane_strain_rows(g: &FacetGeometry) -> [[f64; 18]; 3] {
    cst_rows(g.gradient)
}
fn p1_gradient(x: [f64; 3], y: [f64; 3], twice_area: f64) -> [[f64; 2]; 3] {
    [
        [(y[1]-y[2])/twice_area, (x[2]-x[1])/twice_area],
        [(y[2]-y[0])/twice_area, (x[0]-x[2])/twice_area],
        [(y[0]-y[1])/twice_area, (x[1]-x[0])/twice_area],
    ]
}
// Two translations per planar node, or the first two of six shell coordinates.
fn cst_rows<const N: usize>(gradient: [[f64; 2]; 3]) -> [[f64; N]; 3] {
    let mut b=[[0.0;N];3];
    for i in 0..3 {
        let [dx,dy]=gradient[i];
        let u=i*(N/3);
        b[0][u]=dx; b[1][u+1]=dy;
        b[2][u]=dy; b[2][u+1]=dx;
    }
    b
}
const DKT_SHELL_SLOTS: [usize; 9] = [2,4,3,8,10,9,14,16,15];
const DKT_SHELL_SIGNS: [f64; 9] = [1.0,-1.0,1.0,1.0,-1.0,1.0,1.0,-1.0,1.0];
// Project this positive remainder separately from membrane energy. Subtracting
// two nearly equal dense stiffnesses would destroy positive small eigenvalues.
pub(super) fn local_bending_stiffness<S: Section>(g:&FacetGeometry, s:&S, element:usize)
    -> Result<[f64;324],PlateError> {
    local_bending_stiffness_with_alpha(g, s, element, DRILLING_ALPHA)
}
fn local_bending_stiffness_with_alpha<S: Section>(g:&FacetGeometry, s:&S, element:usize, drilling_alpha:f64)
    -> Result<[f64;324],PlateError> {
    let mut k=[0.0;324];
    let a=s.membrane()?;
    let (kb,_) = dkt_stiffness(&g.x,&g.y,&s.plate().d,element)?;
    let slots=DKT_SHELL_SLOTS;
    let signs=DKT_SHELL_SIGNS;
    for i in 0..9 { for j in 0..9 { k[slots[i]*18+slots[j]]+=signs[i]*kb[9*i+j]*signs[j]; }}
    add_drilling_stiffness(g, a[8], drilling_alpha, &mut k);
    Ok(k)
}

// Shared unchanged numerical gauge. Dispersive material consumers retain this
// source contribution directly rather than subtracting large elastic matrices.
fn add_drilling_stiffness(g: &FacetGeometry, membrane_shear: f64, drilling_alpha: f64,
    k: &mut [f64; 324])
{
    // Positive penalty on theta_z - (v_x-u_y)/2. Its lumped three-point
    // integration also controls nonconstant drilling modes without grounding
    // the mean rigid rotation. The old diagonal theta_z spring did not.
    for node in 0..3 {
        let mut spin=[0.0;18];
        spin[6*node+5]=1.0;
        for i in 0..3 { spin[6*i]=0.5*g.gradient[i][1]; spin[6*i+1]=-0.5*g.gradient[i][0]; }
        let scale=drilling_alpha*membrane_shear*g.area_m2/3.0;
        for i in 0..18 { for j in 0..18 { k[18*i+j]+=scale*spin[i]*spin[j]; }}
    }
}

/// Certified generalized modes in the angular-frequency-squared window.
/// # Errors
/// The existing fs-modal eigensolver's refusals.
pub fn modes_shell(model:&ShellModel,window:(f64,f64),opts:&SliceOptions)->Result<SliceReport,PlateError> {
    Ok(slice_window(&model.k,&model.m,window,opts)?)
}

/// Existing cylindrical geometry helper. For checked production profile input,
/// use [`profile::revolve`] instead.
#[must_use]
pub fn generate_cylinder_shell(r:f64,h:f64,n_theta:usize,n_z:usize)->ShellMesh {
    let mut nodes=Vec::with_capacity((n_theta+1)*(n_z+1));
    for j in 0..=n_z { let z=j as f64/n_z as f64*h; for i in 0..n_theta {
        let theta=i as f64/n_theta as f64*2.0*core::f64::consts::PI;
        nodes.push([r*theta.cos(),r*theta.sin(),z]);
    }}
    let mut tris=Vec::with_capacity(2*n_theta*n_z);
    for j in 0..n_z { for i in 0..n_theta {
        let ni=(i+1)%n_theta;
        let (a,b,c,d)=(j*n_theta+i,j*n_theta+ni,(j+1)*n_theta+i,(j+1)*n_theta+ni);
        tris.push([a,b,d]);tris.push([a,d,c]);
    }}
    ShellMesh {nodes,tris}
}
/// Revolve the existing crown-to-lip bell profile, without admission changes.
#[must_use]
pub fn generate_bell_shell(profile:&[(f64,f64)],n_theta:usize)->ShellMesh {
    let mut nodes=Vec::with_capacity(profile.len()*n_theta);
    for &(r,z) in profile { for i in 0..n_theta {
        let theta=i as f64/n_theta as f64*2.0*core::f64::consts::PI;
        nodes.push([r*theta.cos(),r*theta.sin(),z]);
    }}
    let mut tris=Vec::with_capacity(2*(profile.len()-1)*n_theta);
    for j in 0..profile.len()-1 { for i in 0..n_theta {
        let ni=(i+1)%n_theta;
        let(a,b,c,d)=(j*n_theta+i,j*n_theta+ni,(j+1)*n_theta+i,(j+1)*n_theta+ni);
        tris.push([a,b,d]);tris.push([a,d,c]);
    }}
    ShellMesh {nodes,tris}
}
/// Existing normalized church-bell research profile; not a measured specimen.
#[must_use]
pub fn canonical_church_bell_profile(scale_m:f64)->Vec<(f64,f64)> {
    [(0.10,1.00),(0.18,0.88),(0.24,0.72),(0.30,0.55),(0.38,0.38),
        (0.50,0.20),(0.65,0.08),(0.75,0.00)].iter()
        .map(|&(r,z)|(r*scale_m,z*scale_m)).collect()
}
