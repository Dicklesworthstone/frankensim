//! fs-plate — orthotropic thin-plate bending for instrument bodies (bead
//! frankensim-fsim-plates-shells-kj3s0, musical-acoustics program): DKT
//! (discrete Kirchhoff triangle) bending elements with an orthotropic
//! D-matrix from `fs_material::OrthotropicElastic`, membrane-prestress
//! geometric stiffness (drumheads, soundboard downbearing), offset
//! stiffener beams (bracing eccentricity), and modal analysis through
//! `fs_modal::slice_window` so every frequency arrives with a certified
//! interval and an inertia-certified count.
//!
//! DOF CONVENTION (pinned by the constant-curvature patch test, which fails
//! under any other mapping): each node carries `(w, wx, wy)` where `wx =
//! ∂w/∂x` and `wy = ∂w/∂y` are SLOPES, not signed rotations — no
//! rotation-sign zoo. Curvatures are `κ = [∂βx/∂x, ∂βy/∂y, ∂βx/∂y +
//! ∂βy/∂x]` with `β = ∇w` on the discrete Kirchhoff constraint lines, and
//! the bending energy density is `½ κᵀ D κ`.
//!
//! ELEMENT — Batoz's DKT in the compact area-coordinate form: quadratic
//! rotation fields `βx = Hxᵀu`, `βy = Hyᵀu` built from the six quadratic
//! shape functions and the per-edge geometry coefficients (a..e), with
//! Kirchhoff constraints enforced discretely at corners and mid-sides.
//! B-matrices are evaluated at the three mid-side points (degree-2 exact),
//! so `Kₑ = (A/3)·Σ_g BᵀDB` is the exact integral of the quadratic
//! integrand. Verification: rigid-body motions produce zero strain energy
//! to roundoff and a constant-curvature field reproduces `A·κᵀDκ` exactly
//! (both tested per element), the standard FEM patch certificates.
//!
//! Mass is lumped by default (translational `ρhA/3` per node, rotary
//! `ρh³/12·A/3` on slope DOFs). An opt-in exact P1 transverse mass integral
//! retains lumped slope and beam inertia. Both are SPD, as the fs-modal
//! pencil contract requires. Independent consistent Hermite stiffener mass
//! integrates the existing cubic beam displacement exactly. The explicit
//! eccentric beam option also integrates centroid motion and supplied bending
//! rotary inertia. An independent opt-in DKT rotary mass integrates the SAME
//! quadratic rotations as bending stiffness, retaining the displacement/slope
//! cross inertia that controls short-wavelength flexural dispersion. Beam
//! torsional section inertia remains separate. Membrane
//! prestress enters as the standard P1 geometric stiffness `K_G = T·∫∇w·∇w`
//! (drumheads are the K_G-dominated, D→0 limit — tested against continuum
//! membrane frequencies). Stiffeners are 2-node Hermite beams on plate node
//! lines with parallel-axis eccentricity (`EI_eff = EI + EAe²`) plus GJ
//! torsion on the cross-slope.
//!
//! Determinism: assembly through `fs_sparse::Coo` canonical accumulation;
//! everything sequential; repeat runs bitwise (inherited and tested
//! downstream through fs-modal).

/// Sourced directional lumber and plywood/OSB structural panel adapters (B14a).
pub mod directional_panel;
/// Sourced multi-ply Classical Laminate Theory (CLT) & FSDT laminate solver (A05 / B07).
pub mod laminate;
pub mod grid;
pub mod loading;
/// One-way pressure observation of a vibrating plane in a homogeneous fluid.
pub mod radiation;
/// Tiled parallel shell assembly over `fs_exec::TilePool`.
pub mod parallel;
/// Source-bound signed surface stress and streaming fatigue on native DKT plates.
pub mod fatigue;
/// Retained plane-stress plastic histories on the original DKT bending field.
pub mod plastic;
pub mod viscosity;
pub mod shell;
pub use parallel::{SHELL_TILE, assembly_workers, with_assembly_workers};
mod edge_cubic;
mod dkt_kinetic;
mod stiffener_mass;
mod reference_density;
pub use reference_density::PlateSectionMassMoments;
pub use dkt_kinetic::RotaryMass;
use edge_cubic::edge_cubic_mass;
pub use edge_cubic::{
    edge_cubic_transverse_gradient_shape, edge_cubic_transverse_mean_shape,
    edge_cubic_transverse_shape,
};
pub use stiffener_mass::StiffenerMass;
pub use shell::{
    ShellMesh, ShellModel, ShellSupport, assemble_shell, canonical_church_bell_profile,
    generate_bell_shell, generate_cylinder_shell, modes_shell,
};

use fs_material::elastic::OrthotropicElastic;
pub use fs_modal::{ModalError, ModePair, SliceOptions, SliceReport};
pub use fs_qty::{Area as QtyArea, Density, Length, Pressure, SurfaceTension};
use fs_sparse::{Coo, Csr};

/// Second moment of area, m⁴ (beam bending inertia / torsion constant).
pub type SecondMomentOfArea = fs_qty::Qty<4, 0, 0, 0, 0, 0>;

/// Crate version, re-exported for provenance stamping.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Typed refusals. Display strings carry stable `FS-PLATE-*` codes.
#[derive(Debug, Clone, PartialEq)]
pub enum PlateError {
    /// Invalid director or its incident-facet angle envelope.
    BadDirector {
        /// Nodal index, or the first absent index for a count mismatch.
        node: usize,
    },
    /// Invalid support frame, node, or repeated constraint.
    BadConstraint {
        /// Failed invariant.
        what: &'static str,
    },
    /// Explicit shell-work limit exceeded before assembly allocation.
    Budget {
        /// Resource name.
        what: &'static str,
        /// Requested size.
        requested: usize,
        /// Caller limit.
        limit: usize,
    },
    /// The caller cancelled shell assembly.
    Cancelled,
    /// Static stiffness factorization refused.
    StaticFactor(fs_sparse::LdltError),
    /// Stiffness has a negative direction or the solve failed its residual gate.
    StaticSolve {
        /// Failed invariant.
        what: &'static str,
    },
    /// A piecewise section field does not cover exactly the mesh elements.
    SectionCount {
        /// Required number of sections.
        expected: usize,
        /// Supplied number of sections.
        actual: usize,
    },
    /// A material/section parameter is non-positive or non-finite.
    BadSection {
        /// Which parameter refused.
        what: &'static str,
    },
    /// Mesh geometry refused: a triangle is degenerate (near-zero area) or
    /// inverted beyond the quality floor.
    DegenerateElement {
        /// Element index.
        element: usize,
        /// Its doubled signed area.
        twice_area: f64,
    },
    /// A boundary list references a node outside the mesh.
    BadBoundary {
        /// The offending node index.
        node: usize,
        /// Mesh node count.
        node_count: usize,
    },
    /// An EdgeTie slave node is not on a free edge (an edge of one facet) of
    /// its component. The slave side is the edge being joined; the master side
    /// may run along an interior line (a web on a flange, a rib on a skin).
    InteriorTieNode {
        /// Slave component index.
        component: usize,
        /// Node index in that component's mesh.
        node: usize,
    },
    /// A stiffener path references nodes outside the mesh or is too short.
    BadStiffener {
        /// Diagnostic.
        what: &'static str,
    },
    /// Modal stage refusal, forwarded from fs-modal.
    Modal(ModalError),
}

impl core::fmt::Display for PlateError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::BadDirector { node } => write!(f, "FS-PLATE-BAD-DIRECTOR: node {node}"),
            Self::BadConstraint { what } => write!(f, "FS-PLATE-BAD-CONSTRAINT: {what}"),
            Self::Budget {
                what,
                requested,
                limit,
            } => write!(
                f,
                "FS-PLATE-BUDGET: {what} requests {requested}, limit {limit}"
            ),
            Self::Cancelled => write!(f, "FS-PLATE-CANCELLED"),
            Self::StaticFactor(error) => write!(f, "FS-PLATE-STATIC-FACTOR: {error}"),
            Self::StaticSolve { what } => write!(f, "FS-PLATE-STATIC-SOLVE: {what}"),
            PlateError::SectionCount { expected, actual } => write!(
                f,
                "FS-PLATE-SECTION-COUNT: expected {expected} element sections, got {actual}"
            ),
            PlateError::BadSection { what } => write!(f, "FS-PLATE-BAD-SECTION: {what}"),
            PlateError::DegenerateElement {
                element,
                twice_area,
            } => write!(
                f,
                "FS-PLATE-DEGENERATE-ELEMENT: element {element} has 2A = {twice_area:.3e}"
            ),
            PlateError::BadBoundary { node, node_count } => write!(
                f,
                "FS-PLATE-BAD-BOUNDARY: boundary node {node} outside the {node_count}-node mesh"
            ),
            PlateError::InteriorTieNode { component, node } => write!(
                f,
                "FS-PLATE-INTERIOR-TIE-NODE: slave node {node} of component {component} is not on a free edge"
            ),
            PlateError::BadStiffener { what } => write!(f, "FS-PLATE-BAD-STIFFENER: {what}"),
            PlateError::Modal(e) => write!(f, "FS-PLATE-MODAL: {e}"),
        }
    }
}

impl std::error::Error for PlateError {}

impl From<ModalError> for PlateError {
    fn from(e: ModalError) -> PlateError {
        PlateError::Modal(e)
    }
}

// ---------------------------------------------------------------------------
// Section: orthotropic bending rigidity
// ---------------------------------------------------------------------------

/// Plate section: bending rigidity matrix D (3×3, Voigt `[κxx, κyy, 2κ...]`
/// row order `[Mxx, Myy, Mxy]`), thickness, and areal density. Raw fields
/// are coherent SI (Pa, m, kg/m³); the `_qty` constructors are the
/// dimensioned front doors that make unit errors unrepresentable at the
/// boundary.
#[derive(Debug, Clone, Copy)]
pub struct PlateSection {
    /// Bending rigidity `[[D11, D12, 0], [D12, D22, 0], [0, 0, D33]]`
    /// stored dense row-major 3×3 (a full anisotropic D is accepted).
    pub d: [f64; 9],
    /// Thickness h [m].
    pub thickness: f64,
    /// Volumetric density ρ [kg/m³].
    pub density: f64,
}

impl PlateSection {
    fn validate(&self) -> Result<(), PlateError> {
        let bad = || PlateError::BadSection {
            what: "section needs finite positive thickness/density and symmetric positive-definite D",
        };
        if [
            self.thickness,
            self.density,
            self.d[0],
            self.d[4],
            self.d[8],
        ]
        .iter()
        .any(|v| !v.is_finite() || *v <= 0.0)
            || self.d.iter().any(|v| !v.is_finite())
            || self.d[1] != self.d[3]
            || self.d[2] != self.d[6]
            || self.d[5] != self.d[7]
        {
            return Err(bad());
        }
        // Cholesky after diagonal congruence scaling, avoiding products of
        // dimensional stiffnesses that can overflow despite admissible D.
        let s = [self.d[0].sqrt(), self.d[4].sqrt(), self.d[8].sqrt()];
        let a = self.d[1] / s[0] / s[1];
        let b = self.d[2] / s[0] / s[2];
        let c = self.d[5] / s[1] / s[2];
        let pivot = 1.0 - a * a;
        if !(pivot > 0.0) {
            return Err(bad());
        }
        let l = (c - a * b) / pivot.sqrt();
        if !(1.0 - b * b - l * l > 0.0) {
            return Err(bad());
        }
        Ok(())
    }

    /// Orthotropic section with material axes 1,2 aligned to the plate x,y
    /// axes: `D11 = E1h³/12(1−ν12ν21)`, `D22 = E2h³/…`, `D12 = ν12E2h³/…`
    /// (symmetric since `ν21E1 = ν12E2`), `D33 = G12h³/12`. The grain axis
    /// (L) maps to material axis 1 — the matdb axis-convention contract.
    ///
    /// # Errors
    /// [`PlateError::BadSection`] on non-positive thickness/density or a
    /// non-positive-definite reduced stiffness.
    pub fn orthotropic(
        law: &OrthotropicElastic,
        thickness: f64,
        density: f64,
    ) -> Result<PlateSection, PlateError> {
        Self::orthotropic_plane_stress(law.e[0], law.e[1], law.nu[0], law.g[0], thickness, density)
    }

    /// Principal-axis plane-stress section from the four in-plane constants.
    /// No out-of-plane modulus or Poisson ratio is inferred. Reciprocity gives
    /// `nu21 = nu12 E2/E1`; admissibility requires `1 - nu12 nu21 > 0`, not
    /// the isotropic bound `nu12 < 1/2`. Integrating the reduced stiffness
    /// through a homogeneous thickness gives `D = Q h³/12`.
    /// See Roylance, *Laminated Composite Plates*, plane-stress compliance
    /// (4) and through-thickness moment integration:
    /// <https://web.mit.edu/course/3/3.11/www/modules/laminates.pdf>.
    ///
    /// # Errors
    /// Nonfinite/nonpositive moduli or geometry, indefinite reduced compliance,
    /// or unrepresentable bending stiffness refuse with [`PlateError::BadSection`].
    pub fn orthotropic_plane_stress(
        e1: f64,
        e2: f64,
        nu12: f64,
        g12: f64,
        thickness: f64,
        density: f64,
    ) -> Result<PlateSection, PlateError> {
        if [e1, e2, g12].iter().any(|v| !v.is_finite() || *v <= 0.0) || !nu12.is_finite() {
            return Err(PlateError::BadSection {
                what: "in-plane elastic constants must be finite with positive moduli",
            });
        }
        if !(thickness > 0.0 && thickness.is_finite()) {
            return Err(PlateError::BadSection {
                what: "thickness must be positive and finite",
            });
        }
        if !(density > 0.0 && density.is_finite()) {
            return Err(PlateError::BadSection {
                what: "density must be positive and finite",
            });
        }
        let nu21 = nu12 * e2 / e1;
        let denom = 1.0 - nu12 * nu21;
        if !denom.is_finite() || denom <= 0.0 {
            return Err(PlateError::BadSection {
                what: "1 - nu12*nu21 must be positive (reduced stiffness definiteness)",
            });
        }
        let h3 = thickness * thickness * thickness / 12.0;
        let d11 = e1 * h3 / denom;
        let d22 = e2 * h3 / denom;
        let d12 = nu12 * e2 * h3 / denom;
        let d33 = g12 * h3;
        if [d11, d22, d33].iter().any(|v| !v.is_finite() || *v <= 0.0) || !d12.is_finite() {
            return Err(PlateError::BadSection {
                what: "bending stiffness overflows or underflows",
            });
        }
        Ok(PlateSection {
            d: [d11, d12, 0.0, d12, d22, 0.0, 0.0, 0.0, d33],
            thickness,
            density,
        })
    }

    /// Uniform orthotropic plane stress with material axis 1 at `angle_rad`
    /// counterclockwise from mesh x toward y. The constants remain in the
    /// material frame. This introduces bending/twisting coupling, including
    /// D16 and D26; it does not rotate the geometry, loads or supports.
    ///
    /// Engineering curvatures transform as `k_material = T k_mesh`, hence
    /// conservation of strain energy gives `D_mesh = Tᵀ D_material T`.
    /// The factors of two in T follow Roylance's strain transformation (8),
    /// with the same convention as this crate's DKT curvature operator.
    ///
    /// # Errors
    /// As for [`Self::orthotropic_plane_stress`], plus nonfinite angles or
    /// unrepresentable rotated stiffness. Spatially varying grain is not modeled.
    pub fn orthotropic_plane_stress_at_angle(
        e1: f64,
        e2: f64,
        nu12: f64,
        g12: f64,
        thickness: f64,
        density: f64,
        angle_rad: f64,
    ) -> Result<PlateSection, PlateError> {
        let mut section = Self::orthotropic_plane_stress(e1, e2, nu12, g12, thickness, density)?;
        if !angle_rad.is_finite() {
            return Err(PlateError::BadSection {
                what: "material angle must be finite radians",
            });
        }
        // Preserve the aligned path exactly; an isotropic material has no grain.
        if angle_rad == 0.0 || (e1 == e2 && g12 == e1 / (2.0 * (1.0 + nu12))) {
            return Ok(section);
        }
        let (s, c) = angle_rad.sin_cos();
        let (cc, ss, cs) = (c * c, s * s, c * s);
        let t = [[cc, ss, cs], [ss, cc, -cs], [-2.0 * cs, 2.0 * cs, cc - ss]];
        let mut d = [0.0; 9];
        for i in 0..3 {
            for j in i..3 {
                let mut value = 0.0;
                for a in 0..3 {
                    for b in 0..3 {
                        value += t[a][i] * section.d[3 * a + b] * t[b][j];
                    }
                }
                d[3 * i + j] = value;
                d[3 * j + i] = value;
            }
        }
        if d.iter().any(|v| !v.is_finite()) || [d[0], d[4], d[8]].iter().any(|v| *v <= 0.0) {
            return Err(PlateError::BadSection {
                what: "rotated bending stiffness overflows or underflows",
            });
        }
        section.d = d;
        Ok(section)
    }

    /// Dimensioned front door for [`PlateSection::orthotropic`]: thickness
    /// and density arrive as `fs_qty` quantities (coherent SI), so a
    /// caller cannot pass a millimetre thickness or a g/cm³ density
    /// without an explicit, visible conversion. The elastic law's moduli
    /// remain `fs_material`'s raw-Pa contract; ν is dimensionless.
    ///
    /// # Errors
    /// [`PlateError::BadSection`] as for [`PlateSection::orthotropic`].
    pub fn orthotropic_qty(
        law: &OrthotropicElastic,
        thickness: Length,
        density: Density,
    ) -> Result<PlateSection, PlateError> {
        PlateSection::orthotropic(law, thickness.value(), density.value())
    }

    /// Dimensioned front door for [`PlateSection::isotropic`].
    ///
    /// # Errors
    /// [`PlateError::BadSection`] as for [`PlateSection::isotropic`].
    pub fn isotropic_qty(
        e: Pressure,
        nu: f64,
        thickness: Length,
        density: Density,
    ) -> Result<PlateSection, PlateError> {
        PlateSection::isotropic(e.value(), nu, thickness.value(), density.value())
    }

    /// Isotropic convenience: `E`, `ν` with `G = E/2(1+ν)`.
    ///
    /// # Errors
    /// [`PlateError::BadSection`] as for [`PlateSection::orthotropic`].
    pub fn isotropic(
        e: f64,
        nu: f64,
        thickness: f64,
        density: f64,
    ) -> Result<PlateSection, PlateError> {
        if !(e > 0.0 && e.is_finite() && nu > -1.0 && nu < 0.5) {
            return Err(PlateError::BadSection {
                what: "isotropic constants out of range",
            });
        }
        let g = e / (2.0 * (1.0 + nu));
        let law =
            OrthotropicElastic::new([e, e, e], [nu, nu, nu], [g, g, g], 1.0).map_err(|_| {
                PlateError::BadSection {
                    what: "isotropic constants rejected by compliance check",
                }
            })?;
        PlateSection::orthotropic(&law, thickness, density)
    }
}

// ---------------------------------------------------------------------------
// Mesh
// ---------------------------------------------------------------------------

/// Triangle mesh with 3 DOF per node `(w, wx, wy)`.
#[derive(Debug, Clone)]
pub struct PlateMesh {
    /// Node coordinates (x, y).
    pub nodes: Vec<(f64, f64)>,
    /// Triangles as CCW node triples.
    pub tris: Vec<[usize; 3]>,
}

impl PlateMesh {
    /// Structured right-triangle mesh of an a×b rectangle with
    /// `nx`×`ny` CELLS (so `(nx+1)(ny+1)` nodes, `2·nx·ny` triangles).
    /// Node (i, j) sits at `(i·a/nx, j·b/ny)`, index `j·(nx+1)+i`.
    #[must_use]
    pub fn rectangle(a: f64, b: f64, nx: usize, ny: usize) -> PlateMesh {
        let mut nodes = Vec::with_capacity((nx + 1) * (ny + 1));
        for j in 0..=ny {
            for i in 0..=nx {
                nodes.push((a * i as f64 / nx as f64, b * j as f64 / ny as f64));
            }
        }
        let idx = |i: usize, j: usize| j * (nx + 1) + i;
        let mut tris = Vec::with_capacity(2 * nx * ny);
        for j in 0..ny {
            for i in 0..nx {
                tris.push([idx(i, j), idx(i + 1, j), idx(i + 1, j + 1)]);
                tris.push([idx(i, j), idx(i + 1, j + 1), idx(i, j + 1)]);
            }
        }
        PlateMesh { nodes, tris }
    }

    /// Admit an arbitrary unstructured 2D triangular mesh with quality validation.
    ///
    /// # Errors
    /// Returns [`PlateError::DegenerateElement`] if nodes or triangles are empty,
    /// any coordinate is non-finite, any triangle index is out of bounds, or
    /// any triangle has non-positive signed area or inverted winding (`2A <= 1e-15`).
    pub fn from_unstructured(
        nodes: Vec<(f64, f64)>,
        tris: Vec<[usize; 3]>,
    ) -> Result<PlateMesh, PlateError> {
        let mesh = PlateMesh { nodes, tris };
        mesh.validate()?;
        Ok(mesh)
    }

    fn validate(&self) -> Result<(), PlateError> {
        if self.nodes.len() < 3 || self.tris.is_empty() {
            return Err(PlateError::DegenerateElement {
                element: 0,
                twice_area: 0.0,
            });
        }
        for &(x, y) in &self.nodes {
            if !x.is_finite() || !y.is_finite() {
                return Err(PlateError::DegenerateElement {
                    element: 0,
                    twice_area: 0.0,
                });
            }
        }
        let nn = self.nodes.len();
        for (eidx, tri) in self.tris.iter().enumerate() {
            if tri[0] >= nn || tri[1] >= nn || tri[2] >= nn {
                return Err(PlateError::BadBoundary {
                    node: tri[0].max(tri[1]).max(tri[2]),
                    node_count: nn,
                });
            }
            if tri[0] == tri[1] || tri[1] == tri[2] || tri[2] == tri[0] {
                return Err(PlateError::DegenerateElement {
                    element: eidx,
                    twice_area: 0.0,
                });
            }
            let (x0, y0) = self.nodes[tri[0]];
            let (x1, y1) = self.nodes[tri[1]];
            let (x2, y2) = self.nodes[tri[2]];
            let twice_area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0);
            if !twice_area.is_finite() || twice_area <= 1e-15 {
                return Err(PlateError::DegenerateElement {
                    element: eidx,
                    twice_area,
                });
            }
        }
        Ok(())
    }

    /// Structured right-triangle mesh validated through unstructured admission.
    /// Bit-identical to [`PlateMesh::rectangle`].
    ///
    /// # Errors
    /// [`PlateError::DegenerateElement`] if dimensions or divisions are degenerate.
    pub fn structured_equivalent(
        a: f64,
        b: f64,
        nx: usize,
        ny: usize,
    ) -> Result<PlateMesh, PlateError> {
        if a <= 0.0 || b <= 0.0 || nx == 0 || ny == 0 {
            return Err(PlateError::DegenerateElement {
                element: 0,
                twice_area: 0.0,
            });
        }
        let mesh = Self::rectangle(a, b, nx, ny);
        Self::from_unstructured(mesh.nodes, mesh.tris)
    }

    /// Node count.
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Boundary node indices of a [`PlateMesh::rectangle`] mesh.
    #[must_use]
    pub fn rectangle_boundary(nx: usize, ny: usize) -> Vec<usize> {
        let idx = |i: usize, j: usize| j * (nx + 1) + i;
        let mut out = Vec::new();
        for j in 0..=ny {
            for i in 0..=nx {
                if i == 0 || j == 0 || i == nx || j == ny {
                    out.push(idx(i, j));
                }
            }
        }
        out
    }

    /// Extract all unique boundary node indices in ascending sorted order.
    /// A node is on the boundary if it belongs to at least one edge that appears in
    /// exactly one triangle.
    #[must_use]
    pub fn boundary_nodes(&self) -> Vec<usize> {
        let mut edge_counts: std::collections::BTreeMap<(usize, usize), usize> =
            std::collections::BTreeMap::new();
        for tri in &self.tris {
            for k in 0..3 {
                let u = tri[k];
                let v = tri[(k + 1) % 3];
                let key = if u < v { (u, v) } else { (v, u) };
                *edge_counts.entry(key).or_insert(0) += 1;
            }
        }
        let mut b_nodes = std::collections::BTreeSet::new();
        for ((u, v), count) in edge_counts {
            if count == 1 {
                b_nodes.insert(u);
                b_nodes.insert(v);
            }
        }
        b_nodes.into_iter().collect()
    }

    /// Extract all boundary edges as directed pairs `(u, v)` along triangle CCW winding.
    #[must_use]
    pub fn boundary_edges(&self) -> Vec<(usize, usize)> {
        let mut directed_edges = std::collections::BTreeSet::new();
        let mut undirected_counts: std::collections::BTreeMap<(usize, usize), usize> =
            std::collections::BTreeMap::new();
        for tri in &self.tris {
            for k in 0..3 {
                let u = tri[k];
                let v = tri[(k + 1) % 3];
                directed_edges.insert((u, v));
                let key = if u < v { (u, v) } else { (v, u) };
                *undirected_counts.entry(key).or_insert(0) += 1;
            }
        }
        directed_edges
            .into_iter()
            .filter(|&(u, v)| {
                let key = if u < v { (u, v) } else { (v, u) };
                undirected_counts.get(&key).copied() == Some(1)
            })
            .collect()
    }

    /// Total surface area [m²] of all triangles in the mesh.
    #[must_use]
    pub fn total_area(&self) -> f64 {
        self.tris
            .iter()
            .map(|tri| {
                let (x0, y0) = self.nodes[tri[0]];
                let (x1, y1) = self.nodes[tri[1]];
                let (x2, y2) = self.nodes[tri[2]];
                0.5 * ((x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)).abs()
            })
            .sum()
    }
}

/// Labeled sub-region of a plate chart (e.g. "soundboard", "bridge-patch", "bracing").
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlateRegion {
    /// Unique region identifier.
    pub name: String,
    /// Element indices belonging to this region.
    pub triangle_indices: Vec<usize>,
}

/// Plate chart representation for instrument soundboards, backs, and ribs.
/// Combines mid-surface mesh geometry, thickness field or scalar thickness,
/// orthotropic or isotropic plate section, labeled sub-regions, and boundary support.
#[derive(Debug, Clone)]
pub struct PlateChart {
    /// Mid-surface mesh geometry.
    pub mesh: PlateMesh,
    /// Uniform material and thickness section, used when no element field is set.
    pub section: PlateSection,
    element_sections: Option<Vec<PlateSection>>,
    reference_mass: Option<reference_density::ReferenceMass>,
    /// Labeled sub-regions (e.g., soundboard, bridge, braces, rim).
    pub regions: Vec<PlateRegion>,
    /// Boundary nodes identified for support.
    pub boundary_nodes: Vec<usize>,
}

impl PlateChart {
    /// Construct a new plate chart with automatic boundary node detection.
    ///
    /// # Errors
    /// Returns [`PlateError`] if section or mesh is invalid.
    pub fn from_mesh(mesh: PlateMesh, section: PlateSection) -> Result<PlateChart, PlateError> {
        mesh.validate()?;
        section.validate()?;
        let boundary_nodes = mesh.boundary_nodes();
        Ok(PlateChart {
            mesh,
            section,
            element_sections: None,
            reference_mass: None,
            regions: Vec::new(),
            boundary_nodes,
        })
    }

    /// Construct a plate chart with explicit boundary nodes and regions.
    ///
    /// # Errors
    /// Returns [`PlateError::BadBoundary`] if any boundary node is out of range.
    pub fn with_boundary_and_regions(
        mesh: PlateMesh,
        section: PlateSection,
        boundary_nodes: Vec<usize>,
        regions: Vec<PlateRegion>,
    ) -> Result<PlateChart, PlateError> {
        mesh.validate()?;
        section.validate()?;
        let nn = mesh.node_count();
        for &b in &boundary_nodes {
            if b >= nn {
                return Err(PlateError::BadBoundary {
                    node: b,
                    node_count: nn,
                });
            }
        }
        Ok(PlateChart {
            mesh,
            section,
            element_sections: None,
            reference_mass: None,
            regions,
            boundary_nodes,
        })
    }

    /// Total mid-surface area [m²].
    #[must_use]
    pub fn area(&self) -> f64 {
        self.mesh.total_area()
    }

    /// Replace the uniform section by one section per triangle, in mesh order.
    /// Thickness is centered on the shared mid-surface. Each D is already in
    /// mesh coordinates, so material and grain may vary independently by element.
    /// Shared nodes impose a perfectly bonded interface; no laminate offsets,
    /// interfacial slip, delamination or sub-element homogenization are inferred.
    /// An explicitly retained reference density field continues to own inertia.
    ///
    /// # Errors
    /// Missing/extra sections or nonphysical section data refuse.
    pub fn with_element_sections(
        mut self,
        sections: Vec<PlateSection>,
    ) -> Result<Self, PlateError> {
        PlateSectionField::PerElement(&sections).validate(self.mesh.tris.len())?;
        self.element_sections = Some(sections);
        Ok(self)
    }

    /// Constitutive field actually consumed by assembly. Region labels alone
    /// do not alter physics; their triangle indices can be used to build this field.
    #[must_use]
    pub fn section_field(&self) -> PlateSectionField<'_> {
        self.element_sections.as_deref().map_or(
            PlateSectionField::Uniform(&self.section),
            PlateSectionField::PerElement,
        )
    }

    /// Assemble the reduced (K, M) pencil using this chart's geometry, section, and boundary.
    ///
    /// # Errors
    /// Returns [`PlateError`] on assembly failure.
    pub fn assemble(
        &self,
        stiffeners: &[Stiffener],
        opts: &AssemblyOptions,
    ) -> Result<PlateModel, PlateError> {
        assemble_with_sections_inner(
            &self.mesh,
            self.section_field(),
            self.reference_mass.as_ref(),
            &self.boundary_nodes,
            stiffeners,
            opts,
            TransverseMass::Lumped,
            RotaryMass::Lumped,
            StiffenerMass::Lumped,
        )
    }

    /// Assemble with the exact P1 transverse mass integral on each triangle.
    /// Rotary slope inertia and stiffener inertia retain their declared lumped
    /// laws. This is an explicit numerical alternative to the default pencil.
    ///
    /// # Errors
    /// Returns [`PlateError`] on assembly failure.
    pub fn assemble_consistent_transverse_mass(
        &self,
        stiffeners: &[Stiffener],
        opts: &AssemblyOptions,
    ) -> Result<PlateModel, PlateError> {
        assemble_with_sections_inner(
            &self.mesh,
            self.section_field(),
            self.reference_mass.as_ref(),
            &self.boundary_nodes,
            stiffeners,
            opts,
            TransverseMass::Linear,
            RotaryMass::Lumped,
            StiffenerMass::Lumped,
        )
    }

    /// Assemble with an exact integral of a cubic transverse displacement
    /// reconstructed from the nodal values and tangential edge slopes.
    /// The interior cubic bubble is fixed by quadratic completeness; it is
    /// an explicit interpolation choice, not a canonical DKT interior field.
    /// The default pencil and its boundary/support laws are unchanged.
    ///
    /// # Errors
    /// Returns [`PlateError`] on assembly failure.
    pub fn assemble_edge_cubic_transverse_mass(
        &self,
        stiffeners: &[Stiffener],
        opts: &AssemblyOptions,
    ) -> Result<PlateModel, PlateError> {
        assemble_with_sections_inner(
            &self.mesh,
            self.section_field(),
            self.reference_mass.as_ref(),
            &self.boundary_nodes,
            stiffeners,
            opts,
            TransverseMass::EdgeCubic,
            RotaryMass::Lumped,
            StiffenerMass::Lumped,
        )
    }

    /// Assemble the existing plate and beam stiffness with explicit, independent
    /// panel and stiffener translational mass integrals. Rotary panel inertia
    /// remains lumped; no rotary or eccentric axial beam inertia is inferred.
    /// Existing assembly methods retain their original lumped beam law.
    ///
    /// # Errors
    /// Returns [`PlateError`] for invalid geometry, sections or beam inertia.
    pub fn assemble_with_mass(
        &self,
        stiffeners: &[Stiffener],
        opts: &AssemblyOptions,
        transverse_mass: TransverseMass,
        stiffener_mass: StiffenerMass,
    ) -> Result<PlateModel, PlateError> {
        assemble_with_sections_inner(
            &self.mesh,
            self.section_field(),
            self.reference_mass.as_ref(),
            &self.boundary_nodes,
            stiffeners,
            opts,
            transverse_mass,
            RotaryMass::Lumped,
            stiffener_mass,
        )
    }
}

/// A uniform or piecewise-constant material/thickness field on plate triangles.
#[derive(Debug, Clone, Copy)]
pub enum PlateSectionField<'a> {
    /// One section for the entire plate.
    Uniform(&'a PlateSection),
    /// Exactly one section per triangle, in mesh element order.
    PerElement(&'a [PlateSection]),
}

impl<'a> PlateSectionField<'a> {
    fn validate(self, elements: usize) -> Result<(), PlateError> {
        match self {
            Self::Uniform(section) => section.validate(),
            Self::PerElement(sections) => {
                if sections.len() != elements {
                    return Err(PlateError::SectionCount {
                        expected: elements,
                        actual: sections.len(),
                    });
                }
                sections.iter().try_for_each(PlateSection::validate)
            }
        }
    }

    fn at(self, element: usize) -> &'a PlateSection {
        match self {
            Self::Uniform(section) => section,
            Self::PerElement(sections) => &sections[element],
        }
    }
}

/// Discretize a symmetric soundboard outline into an unstructured PlateMesh.
///
/// # Errors
/// Returns [`PlateError::DegenerateElement`] if parameters are non-physical.
pub fn triangulate_soundboard(
    length: f64,
    w_lower: f64,
    w_waist: f64,
    w_upper: f64,
    nx: usize,
    ny: usize,
) -> Result<PlateMesh, PlateError> {
    if length <= 0.0 || w_lower <= 0.0 || w_waist <= 0.0 || w_upper <= 0.0 || nx < 2 || ny < 2 {
        return Err(PlateError::DegenerateElement {
            element: 0,
            twice_area: 0.0,
        });
    }
    let mut nodes = Vec::with_capacity((nx + 1) * (ny + 1));
    for j in 0..=ny {
        let v = j as f64 / ny as f64; // 0 to 1 across width
        let eta = 2.0 * v - 1.0; // -1 to +1
        for i in 0..=nx {
            let s = i as f64 / nx as f64;
            let x = s * length;
            let half_w = if s <= 0.55 {
                let t = s / 0.55;
                let shape = 1.0 - (t - 0.45).powi(2) / 0.35;
                0.5 * (w_waist + (w_lower - w_waist) * shape.max(0.0).sqrt())
            } else {
                let t = (s - 0.55) / 0.45;
                let shape = 1.0 - (t - 0.55).powi(2) / 0.40;
                0.5 * (w_waist + (w_upper - w_waist) * shape.max(0.0).sqrt())
            };
            let y = eta * half_w.max(0.005);
            nodes.push((x, y));
        }
    }
    let idx = |i: usize, j: usize| j * (nx + 1) + i;
    let mut tris = Vec::with_capacity(2 * nx * ny);
    for j in 0..ny {
        for i in 0..nx {
            tris.push([idx(i, j), idx(i + 1, j), idx(i + 1, j + 1)]);
            tris.push([idx(i, j), idx(i + 1, j + 1), idx(i, j + 1)]);
        }
    }
    PlateMesh::from_unstructured(nodes, tris)
}

// ---------------------------------------------------------------------------
// DKT element
// ---------------------------------------------------------------------------

/// Per-edge DKT geometry coefficients for edges 4=(2,3), 5=(3,1), 6=(1,2).
struct EdgeCoeff {
    a: [f64; 3],
    b: [f64; 3],
    c: [f64; 3],
    d: [f64; 3],
    e: [f64; 3],
}

fn edge_coeffs(x: &[f64; 3], y: &[f64; 3]) -> EdgeCoeff {
    let pairs = [(1usize, 2usize), (2, 0), (0, 1)]; // edges 4,5,6 as (i,j)
    let mut c = EdgeCoeff {
        a: [0.0; 3],
        b: [0.0; 3],
        c: [0.0; 3],
        d: [0.0; 3],
        e: [0.0; 3],
    };
    for (k, &(i, j)) in pairs.iter().enumerate() {
        let xij = x[i] - x[j];
        let yij = y[i] - y[j];
        let l2 = xij * xij + yij * yij;
        c.a[k] = -xij / l2;
        c.b[k] = 0.75 * xij * yij / l2;
        c.c[k] = (0.25 * xij * xij - 0.5 * yij * yij) / l2;
        c.d[k] = -yij / l2;
        c.e[k] = (0.25 * yij * yij - 0.5 * xij * xij) / l2;
    }
    c
}

/// The six quadratic shape functions' (ξ, η) derivatives at a point.
fn quad_shape_derivs(xi: f64, eta: f64) -> ([f64; 6], [f64; 6]) {
    let dxi = [
        4.0 * (xi + eta) - 3.0, // N1,ξ
        4.0 * xi - 1.0,         // N2,ξ
        0.0,                    // N3,ξ
        4.0 * eta,              // N4,ξ
        -4.0 * eta,             // N5,ξ
        4.0 * (1.0 - 2.0 * xi - eta),
    ];
    let deta = [
        4.0 * (xi + eta) - 3.0, // N1,η
        0.0,                    // N2,η
        4.0 * eta - 1.0,        // N3,η
        4.0 * xi,               // N4,η
        4.0 * (1.0 - xi - 2.0 * eta),
        -4.0 * xi, // N6,η
    ];
    (dxi, deta)
}

/// Assemble the 9-vectors `Hx,•` and `Hy,•` from quadratic shape-function
/// values OR derivatives `dn` (Batoz compact DKT form; per-node DOF order
/// (w, wx, wy)). Rotary inertia and bending stiffness share this exact basis.
fn h_vectors(cf: &EdgeCoeff, dn: &[f64; 6]) -> ([f64; 9], [f64; 9]) {
    // Corner→edge pairing: node 1 uses edges 5,6; node 2 edges 6,4;
    // node 3 edges 4,5 (edge indices 0,1,2 = DKT edges 4,5,6).
    let mut hx = [0.0f64; 9];
    let mut hy = [0.0f64; 9];
    let corner_edges = [(1usize, 2usize), (2, 0), (0, 1)]; // (m, k) per node: edges m,k
    // Batoz's published tables use DOFs (w, θx = ∂w/∂y, θy = −∂w/∂x); this
    // crate's DOFs are slopes (w, wx, wy) = (w, −θy, θx), so Batoz's
    // θy-columns land in the wx slots NEGATED and his θx-columns land in
    // the wy slots unchanged. The resulting internal rotation fields are
    // βx = −w,x and βy = −w,y — both negated, so the curvature quadratic
    // form is unchanged (verified by the constant-curvature patch test).
    for node in 0..3 {
        let (m, k) = corner_edges[node]; // node 1: (5,6) etc.
        let nm = dn[3 + m];
        let nk = dn[3 + k];
        let ni = dn[node];
        hx[3 * node] = 1.5 * (cf.a[k] * nk - cf.a[m] * nm);
        hx[3 * node + 1] = cf.c[m] * nm + cf.c[k] * nk - ni;
        hx[3 * node + 2] = cf.b[m] * nm + cf.b[k] * nk;
        hy[3 * node] = 1.5 * (cf.d[k] * nk - cf.d[m] * nm);
        hy[3 * node + 1] = cf.b[m] * nm + cf.b[k] * nk;
        hy[3 * node + 2] = cf.e[m] * nm + cf.e[k] * nk - ni;
    }
    (hx, hy)
}

/// DKT bending stiffness (9×9 row-major, DOFs `(w, wx, wy)` per node) plus
/// the doubled area. Exact three-point mid-side integration.
///
/// # Errors
/// [`PlateError::DegenerateElement`] when |2A| falls below `1e-14` of the
/// squared characteristic edge length.
pub fn dkt_stiffness(
    x: &[f64; 3],
    y: &[f64; 3],
    d: &[f64; 9],
    element: usize,
) -> Result<([f64; 81], f64), PlateError> {
    let (curvature, twice_area) = dkt_curvature_quadrature(x, y, element)?;
    let area = 0.5 * twice_area;
    let mut k = [0.0f64; 81];
    // For symmetric D the two entries of BᵀDB are the same integral.
    // Independent accumulation can cancel to zero on only one side, so
    // the sparse matrix loses its transpose entry. The public kernel also
    // accepts general D, for which both contractions are necessary.
    let symmetric = d[1] == d[3] && d[2] == d[6] && d[5] == d[7];
    for b in &curvature {
        let w = area / 3.0;
        for r in 0..9 {
            let first = if symmetric { r } else { 0 };
            for c in first..9 {
                let mut acc = 0.0;
                for p in 0..3 {
                    for q in 0..3 {
                        acc += b[p][r] * d[p * 3 + q] * b[q][c];
                    }
                }
                k[r * 9 + c] += w * acc;
            }
        }
    }
    if symmetric {
        for r in 1..9 {
            for c in 0..r {
                k[r * 9 + c] = k[c * 9 + r];
            }
        }
    }
    Ok((k, twice_area))
}

/// The original three mid-side DKT curvature matrices and signed doubled area.
/// Each 3-by-9 matrix maps `(w, wx, wy)` per node to the engineering bending
/// strains used by [`dkt_stiffness`]. Its area weight is `twice_area / 6`.
/// Constitutive histories must use these SAME rotations and quadrature points;
/// transverse nodal displacement alone does not reconstruct plate curvature.
///
/// # Errors
/// The identical geometry admission as [`dkt_stiffness`]. A physical material
/// quadrature consumer additionally requires positively oriented elements.
pub fn dkt_curvature_quadrature(
    x: &[f64; 3], y: &[f64; 3], element: usize,
) -> Result<([[[f64; 9]; 3]; 3], f64), PlateError> {
    let x21 = x[1] - x[0];
    let x31 = x[2] - x[0];
    let y21 = y[1] - y[0];
    let y31 = y[2] - y[0];
    let twice_area = x21 * y31 - x31 * y21;
    let scale = (x21 * x21 + y21 * y21).max(x31 * x31 + y31 * y31);
    if !twice_area.is_finite() || twice_area.abs() <= 1e-14 * scale {
        return Err(PlateError::DegenerateElement {
            element,
            twice_area,
        });
    }
    let cf = edge_coeffs(x, y);
    let gauss = [(0.5, 0.0), (0.5, 0.5), (0.0, 0.5)];
    let mut curvature = [[[0.0; 9]; 3]; 3];
    for (point, &(xi, eta)) in gauss.iter().enumerate() {
        let (dxi, deta) = quad_shape_derivs(xi, eta);
        let (hx_xi, hy_xi) = h_vectors(&cf, &dxi);
        let (hx_eta, hy_eta) = h_vectors(&cf, &deta);
        // Cartesian curvature rows via the affine map inverse.
        let mut b = [[0.0f64; 9]; 3];
        for c in 0..9 {
            let bx_x = (y31 * hx_xi[c] - y21 * hx_eta[c]) / twice_area;
            let by_y = (-x31 * hy_xi[c] + x21 * hy_eta[c]) / twice_area;
            let bx_y = (-x31 * hx_xi[c] + x21 * hx_eta[c]) / twice_area;
            let by_x = (y31 * hy_xi[c] - y21 * hy_eta[c]) / twice_area;
            b[0][c] = bx_x;
            b[1][c] = by_y;
            b[2][c] = bx_y + by_x;
        }
        curvature[point] = b;
    }
    Ok((curvature, twice_area))
}

// ---------------------------------------------------------------------------
// Assembly
// ---------------------------------------------------------------------------

/// Boundary condition applied to every listed node.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EdgeSupport {
    /// Simply supported: `w = 0`, slopes free.
    SimplySupported,
    /// Clamped: `w = wx = wy = 0`.
    Clamped,
}

/// A straight stiffener along a path of mesh nodes.
#[derive(Debug, Clone)]
pub struct Stiffener {
    /// Node path (consecutive nodes are beam elements).
    pub nodes: Vec<usize>,
    /// Young's modulus [Pa].
    pub e: f64,
    /// Shear modulus [Pa] (torsion).
    pub g: f64,
    /// Cross-section area [m²].
    pub area: f64,
    /// Second moment about the beam's own bending axis [m⁴].
    pub inertia: f64,
    /// Torsion constant J [m⁴].
    pub torsion: f64,
    /// Eccentricity of the beam centroid from the plate midplane [m]
    /// (parallel-axis: effective `EI + EAe²`).
    pub eccentricity: f64,
    /// Density [kg/m³] (translational beam mass, lumped by default).
    pub density: f64,
}

impl Stiffener {
    /// Dimensioned front door: every constant arrives as an `fs_qty`
    /// quantity in coherent SI, closing the mm⁴-vs-m⁴ inertia and
    /// mm-eccentricity error classes at the API boundary.
    #[must_use]
    #[allow(clippy::too_many_arguments)] // mirrors the struct's own field list
    pub fn qty(
        nodes: Vec<usize>,
        e: Pressure,
        g: Pressure,
        area: QtyArea,
        inertia: SecondMomentOfArea,
        torsion: SecondMomentOfArea,
        eccentricity: Length,
        density: Density,
    ) -> Stiffener {
        Stiffener {
            nodes,
            e: e.value(),
            g: g.value(),
            area: area.value(),
            inertia: inertia.value(),
            torsion: torsion.value(),
            eccentricity: eccentricity.value(),
            density: density.value(),
        }
    }
}

/// Assembled reduced pencil (Dirichlet DOFs eliminated) plus bookkeeping.
#[derive(Debug, Clone)]
pub struct PlateModel {
    /// Reduced stiffness (bending + stiffeners + optional prestress K_G).
    pub k: Csr,
    /// Reduced mass (SPD); transverse panel mass may use exact P1 integration.
    pub m: Csr,
    /// For each full DOF (3·node + comp), its reduced index or `None`.
    pub dof_map: Vec<Option<usize>>,
    /// Number of free DOFs.
    pub free: usize,
}

/// Assembly options.
#[derive(Debug, Clone, Copy)]
pub struct AssemblyOptions {
    /// Uniform membrane pre-tension T [N/m] (0 disables `K_G`).
    pub pretension: f64,
    /// Boundary support applied to the caller-supplied boundary nodes.
    pub support: EdgeSupport,
}

impl AssemblyOptions {
    /// Dimensioned front door: membrane pre-tension as an `fs_qty` line
    /// tension (N/m).
    #[must_use]
    pub fn qty(pretension: SurfaceTension, support: EdgeSupport) -> AssemblyOptions {
        AssemblyOptions {
            pretension: pretension.value(),
            support,
        }
    }
}

/// Assemble the reduced (K, M) pencil for a plate mesh: DKT bending +
/// lumped mass + optional membrane-prestress `K_G` + stiffener beams, with
/// the given boundary nodes eliminated per `support`.
///
/// # Errors
/// [`PlateError`] on degenerate elements, bad sections, or bad stiffeners.
#[allow(clippy::too_many_lines)]// one coherent assembly pipeline
pub fn assemble(
    mesh: &PlateMesh,
    section: &PlateSection,
    boundary: &[usize],
    stiffeners: &[Stiffener],
    opts: &AssemblyOptions,
) -> Result<PlateModel, PlateError> {
    assemble_with_sections(
        mesh,
        PlateSectionField::Uniform(section),
        boundary,
        stiffeners,
        opts,
    )
}

/// Assemble the same DKT pencil with a material/thickness section per triangle.
/// Both bending stiffness and translational/rotary mass use that element's
/// section. Uniform prestress and stiffeners retain their existing semantics.
///
/// # Errors
/// Invalid mesh/section data, section counts, supports, or stiffeners refuse.
#[allow(clippy::too_many_lines)]// one coherent assembly pipeline
pub fn assemble_with_sections(
    mesh: &PlateMesh,
    sections: PlateSectionField<'_>,
    boundary: &[usize],
    stiffeners: &[Stiffener],
    opts: &AssemblyOptions,
) -> Result<PlateModel, PlateError> {
    assemble_with_sections_inner(
        mesh,
        sections,
        None,
        boundary,
        stiffeners,
        opts,
        TransverseMass::Lumped,
        RotaryMass::Lumped,
        StiffenerMass::Lumped,
    )
}

/// Translational panel inertia field. Existing mass-only assembly methods keep
/// lumped rotary slopes; [`PlateChart::assemble_with_kinetic_mass`] selects that
/// independent field through [`RotaryMass`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum TransverseMass {
    /// Original nodal lumping, `rho*h*area/3` per vertex.
    #[default]
    Lumped,
    /// Exact integral of the linear barycentric displacement field.
    Linear,
    /// Exact integral of the quadratic-complete cubic edge reconstruction.
    EdgeCubic,
}

#[allow(clippy::too_many_lines, clippy::too_many_arguments)]// one assembly pipeline for all declared kinetic fields
fn assemble_with_sections_inner(
    mesh: &PlateMesh,
    sections: PlateSectionField<'_>,
    reference_mass: Option<&reference_density::ReferenceMass>,
    boundary: &[usize],
    stiffeners: &[Stiffener],
    opts: &AssemblyOptions,
    transverse_mass: TransverseMass,
    rotary_mass: RotaryMass,
    stiffener_mass: StiffenerMass,
) -> Result<PlateModel, PlateError> {
    mesh.validate()?;
    sections.validate(mesh.tris.len())?;
    if let Some(inventory) = reference_mass {
        inventory.validate(mesh.tris.len())?;
    }
    if !opts.pretension.is_finite() {
        return Err(PlateError::BadSection {
            what: "plate pretension must be finite",
        });
    }
    let nn = mesh.node_count();
    let ndof = 3 * nn;
    // DOF elimination map. Out-of-range boundary nodes refuse BY NAME
    // (found by the conformance battery: this used to panic).
    for &node in boundary {
        if node >= nn {
            return Err(PlateError::BadBoundary {
                node,
                node_count: nn,
            });
        }
    }
    let mut fixed = vec![false; ndof];
    for &node in boundary {
        match opts.support {
            EdgeSupport::SimplySupported => fixed[3 * node] = true,
            EdgeSupport::Clamped => {
                fixed[3 * node] = true;
                fixed[3 * node + 1] = true;
                fixed[3 * node + 2] = true;
            }
        }
    }
    let mut dof_map = vec![None; ndof];
    let mut free = 0usize;
    for (dof, slot) in dof_map.iter_mut().enumerate() {
        if !fixed[dof] {
            *slot = Some(free);
            free += 1;
        }
    }

    let mut kc = Coo::new(free, free);
    let mut mc = Coo::new(free, free);
    let push_sym = |coo: &mut Coo, gr: usize, gc: usize, v: f64| {
        if let (Some(r), Some(c)) = (dof_map[gr], dof_map[gc]) {
            coo.push(r, c, v);
        }
    };

    for (eidx, tri) in mesh.tris.iter().enumerate() {
        let section = sections.at(eidx);
        let x = [
            mesh.nodes[tri[0]].0,
            mesh.nodes[tri[1]].0,
            mesh.nodes[tri[2]].0,
        ];
        let y = [
            mesh.nodes[tri[0]].1,
            mesh.nodes[tri[1]].1,
            mesh.nodes[tri[2]].1,
        ];
        let (ke, twice_area) = dkt_stiffness(&x, &y, &section.d, eidx)?;
        let area = 0.5 * twice_area.abs();
        let gdof = |local: usize| 3 * tri[local / 3] + local % 3;
        for r in 0..9 {
            for c in 0..9 {
                let v = ke[r * 9 + c];
                if v != 0.0 {
                    push_sym(&mut kc, gdof(r), gdof(c), v);
                }
            }
        }
        let density = reference_mass
            .and_then(reference_density::ReferenceMass::density)
            .map_or([section.density; 3], |rho| rho[eidx]);
        let moments = reference_mass.and_then(reference_density::ReferenceMass::section_moments);
        let panel_mass = if let Some(moments) = moments {
            Some(reference_density::section_panel_mass(
                &x, &y, moments[eidx], area, transverse_mass, rotary_mass,
            )?)
        } else if density[0] != density[1] || density[1] != density[2] {
            Some(reference_density::panel_mass(
                &x,
                &y,
                density,
                section.thickness,
                area,
                transverse_mass,
                rotary_mass,
            )?)
        } else {
            None
        };
        if let Some(me) = panel_mass {
            for r in 0..9 {
                for c in 0..9 {
                    let value = me[9 * r + c];
                    if value != 0.0 {
                        push_sym(&mut mc, gdof(r), gdof(c), value);
                    }
                }
            }
        } else {
            // Keep the original arithmetic for every uniform reference profile.
            // Transverse P1 mass is exactly ρhA/12 times [[2,1,1],...].
            // The default remains lumped ρhA/3 per node. The rotary choice is
            // independent: legacy nodal slopes or the original quadratic DKT field.
            let h = section.thickness;
            let mt = density[0] * h * area / 3.0;
            let mr = density[0] * h * h * h / 12.0 * area / 3.0;
            if matches!(transverse_mass, TransverseMass::EdgeCubic) {
                let me = edge_cubic_mass(&x, &y, density[0] * h * area);
                for r in 0..9 {
                    for c in 0..9 {
                        push_sym(&mut mc, gdof(r), gdof(c), me[9 * r + c]);
                    }
                }
            }
            if matches!(rotary_mass, RotaryMass::Dkt) {
                let me = dkt_kinetic::rotary_mass(
                    &x, &y, density[0] * h * h * h / 12.0 * area,
                )?;
                for r in 0..9 {
                    for c in 0..9 {
                        push_sym(&mut mc, gdof(r), gdof(c), me[9 * r + c]);
                    }
                }
            }
            for node in 0..3 {
                if matches!(transverse_mass, TransverseMass::Linear) {
                    for other in 0..3 {
                        push_sym(
                            &mut mc,
                            gdof(3 * node),
                            gdof(3 * other),
                            mt * if node == other { 0.5 } else { 0.25 },
                        );
                    }
                } else if matches!(transverse_mass, TransverseMass::Lumped) {
                    push_sym(&mut mc, gdof(3 * node), gdof(3 * node), mt);
                }
                if matches!(rotary_mass, RotaryMass::Lumped) {
                    push_sym(&mut mc, gdof(3 * node + 1), gdof(3 * node + 1), mr);
                    push_sym(&mut mc, gdof(3 * node + 2), gdof(3 * node + 2), mr);
                }
            }
        }
        // Membrane prestress: P1 geometric stiffness on w DOFs,
        // K_G = T·A·(∇N)ᵀ(∇N) with the linear hat gradients.
        if opts.pretension != 0.0 {
            let t = opts.pretension;
            let bg = [
                [
                    (y[1] - y[2]) / twice_area,
                    (y[2] - y[0]) / twice_area,
                    (y[0] - y[1]) / twice_area,
                ],
                [
                    (x[2] - x[1]) / twice_area,
                    (x[0] - x[2]) / twice_area,
                    (x[1] - x[0]) / twice_area,
                ],
            ];
            for r in 0..3 {
                for c in 0..3 {
                    let v = t * area * (bg[0][r] * bg[0][c] + bg[1][r] * bg[1][c]);
                    push_sym(&mut kc, gdof(3 * r), gdof(3 * c), v);
                }
            }
        }
    }

    // Stiffeners: Hermite bending on (w, slope-along) with EI + EAe²,
    // torsion GJ on the cross-slope, selectable physical beam inertia.
    for st in stiffeners {
        if st.nodes.len() < 2 {
            return Err(PlateError::BadStiffener {
                what: "a stiffener needs at least two nodes",
            });
        }
        if !(st.e > 0.0 && st.g > 0.0 && st.area > 0.0 && st.inertia >= 0.0 && st.torsion >= 0.0) {
            return Err(PlateError::BadStiffener {
                what: "stiffener constants must be positive",
            });
        }
        for pair in st.nodes.windows(2) {
            let (n1, n2) = (pair[0], pair[1]);
            if n1 >= nn || n2 >= nn {
                return Err(PlateError::BadStiffener {
                    what: "stiffener node outside the mesh",
                });
            }
            let (x1, y1) = mesh.nodes[n1];
            let (x2, y2) = mesh.nodes[n2];
            let l = ((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1)).sqrt();
            if !l.is_finite() || l <= 0.0 {
                return Err(PlateError::BadStiffener {
                    what: "zero-length stiffener segment",
                });
            }
            let (tx, ty) = ((x2 - x1) / l, (y2 - y1) / l);
            let ei = st.e * (st.inertia + st.area * st.eccentricity * st.eccentricity);
            // Hermite 4-DOF [w1, s1, w2, s2] with s = slope along the beam
            // (= tx·wx + ty·wy).
            let kb = [
                [12.0, 6.0 * l, -12.0, 6.0 * l],
                [6.0 * l, 4.0 * l * l, -6.0 * l, 2.0 * l * l],
                [-12.0, -6.0 * l, 12.0, -6.0 * l],
                [6.0 * l, 2.0 * l * l, -6.0 * l, 4.0 * l * l],
            ];
            let coef = ei / (l * l * l);
            // Map beam DOF b → (global dof, weight) pairs.
            let maps: [Vec<(usize, f64)>; 4] = [
                vec![(3 * n1, 1.0)],
                vec![(3 * n1 + 1, tx), (3 * n1 + 2, ty)],
                vec![(3 * n2, 1.0)],
                vec![(3 * n2 + 1, tx), (3 * n2 + 2, ty)],
            ];
            let consistent_mass = if matches!(stiffener_mass,
                StiffenerMass::ConsistentHermite | StiffenerMass::ConsistentEccentric) {
                if !st.density.is_finite() || st.density < 0.0 {
                    return Err(PlateError::BadStiffener {
                        what: "consistent Hermite beam density must be finite and nonnegative",
                    });
                }
                Some(stiffener_mass::hermite_mass(l, st.density * st.area).ok_or(
                    PlateError::BadStiffener {
                        what: "consistent Hermite beam mass must be finite and nonnegative",
                    },
                )?)
            } else {
                None
            };
            let eccentric_mass = if matches!(stiffener_mass, StiffenerMass::ConsistentEccentric) {
                Some(stiffener_mass::eccentric_inertia(l,st.density,st.area,st.inertia,st.eccentricity)
                    .ok_or(PlateError::BadStiffener {
                        what: "eccentric beam inertia needs finite geometry, nonnegative density and bending inertia",
                    })?)
            } else { None };
            for r in 0..4 {
                for c in 0..4 {
                    let v = coef * kb[r][c];
                    for &(gr, wr) in &maps[r] {
                        for &(gc, wc) in &maps[c] {
                            push_sym(&mut kc, gr, gc, v * wr * wc);
                            if let Some(mass) = &consistent_mass {
                                push_sym(&mut mc, gr, gc, mass[r][c] * wr * wc);
                            }
                            if let Some(mass) = &eccentric_mass {
                                push_sym(&mut mc, gr, gc, mass.along[r][c] * wr * wc);
                            }
                        }
                    }
                }
            }
            // Torsion on the cross-slope q = −ty·wx + tx·wy.
            let gj = st.g * st.torsion / l;
            let tmaps: [Vec<(usize, f64)>; 2] = [
                vec![(3 * n1 + 1, -ty), (3 * n1 + 2, tx)],
                vec![(3 * n2 + 1, -ty), (3 * n2 + 2, tx)],
            ];
            let kt = [[1.0, -1.0], [-1.0, 1.0]];
            for r in 0..2 {
                for c in 0..2 {
                    for &(gr, wr) in &tmaps[r] {
                        for &(gc, wc) in &tmaps[c] {
                            push_sym(&mut kc, gr, gc, gj * kt[r][c] * wr * wc);
                            if let Some(mass) = &eccentric_mass {
                                push_sym(&mut mc, gr, gc, mass.across[r][c] * wr * wc);
                            }
                        }
                    }
                }
            }
            // Replace, never supplement, endpoint lumping with the consistent
            // integral. Every option retains exactly rho*A*l translation mass;
            // eccentric rotation adds kinetic terms, not material or mass.
            if matches!(stiffener_mass, StiffenerMass::Lumped) {
                let mb = st.density * st.area * l / 2.0;
                push_sym(&mut mc, 3 * n1, 3 * n1, mb);
                push_sym(&mut mc, 3 * n2, 3 * n2, mb);
            }
        }
    }

    let mass = mc.assemble();
    if (matches!(rotary_mass, RotaryMass::Dkt)
        || matches!(
            reference_mass,
            Some(reference_density::ReferenceMass::SectionMoments(_))
        ))
        && (0..free).any(|r| mass.row(r).1.iter().any(|v| !v.is_finite()))
    {
        return Err(PlateError::BadSection {
            what: "assembled plate kinetic mass overflow",
        });
    }
    Ok(PlateModel {
        k: kc.assemble(),
        m: mass,
        dof_map,
        free,
    })
}

/// Certified modes of an assembled plate model in the angular-frequency-
/// squared window `(low, high]` — a thin front over
/// [`fs_modal::slice_window`]; every returned mode carries its certified
/// eigenvalue interval, and the count is inertia-certified.
///
/// # Errors
/// [`PlateError::Modal`] forwarding the fs-modal refusal.
pub fn modes(
    model: &PlateModel,
    window: (f64, f64),
    opts: &SliceOptions,
) -> Result<SliceReport, PlateError> {
    Ok(fs_modal::slice_window(&model.k, &model.m, window, opts)?)
}

/// Fraction of each mode's elastic energy in one additive stiffness component.
/// For a mass-normalized mode of `total`, the two half factors cancel and the
/// fraction is φᵀ K_part φ / λ. For example, assemble a skin without ribs or
/// applied tension to isolate loss in the skin. Only the total inertia enters.
///
/// The caller supplies modes of this assembly and a positive semidefinite
/// part in the same coordinates. The per-mode check cannot certify that
/// decomposition or resolve cross terms between nearly degenerate modes.
///
/// # Errors
/// Refuses mismatched reductions, nonpositive frequencies, non-unit modal
/// masses, and nonfinite or out-of-range fractions. No fraction is clipped.
pub fn modal_stiffness_shares(
    total: &PlateModel,
    part: &PlateModel,
    modes: &[ModePair],
) -> Result<Vec<f64>, PlateError> {
    let n = total.free;
    if n == 0
        || part.free != n
        || total.dof_map != part.dof_map
        || [&total.m, &total.k, &part.k]
            .iter()
            .any(|a| a.nrows() != n || a.ncols() != n)
    {
        return Err(PlateError::BadConstraint {
            what: "stiffness component must use the same reduced plate coordinates",
        });
    }
    let mut product = vec![0.0; n];
    // Identical forms give unity even when the Ritz value differs by
    // roundoff from a second evaluation of the full quadratic form.
    let whole = total.k == part.k;
    modes
        .iter()
        .map(|mode| {
            if mode.phi.len() != n || !mode.lambda.is_finite() || mode.lambda <= 0.0 {
                return Err(PlateError::BadConstraint {
                    what: "expected a positive-frequency mode of the full plate",
                });
            }
            let mut quadratic = |operator: &Csr| {
                operator.spmv(&mode.phi, &mut product);
                mode.phi
                    .iter()
                    .zip(&product)
                    .map(|(a, b)| a * b)
                    .sum::<f64>()
            };
            let mass = quadratic(&total.m);
            if !mass.is_finite() || (mass - 1.0).abs() > f64::EPSILON.sqrt() {
                return Err(PlateError::BadConstraint {
                    what: "component energy requires modes normalized to the total mass",
                });
            }
            let energy = quadratic(&part.k);
            if whole {
                if !energy.is_finite() || energy <= 0.0 {
                    return Err(PlateError::BadSection {
                        what: "positive-frequency mode requires positive elastic energy",
                    });
                }
                return Ok(1.0);
            }
            let share = energy / mode.lambda;
            if !(0.0..=1.0).contains(&share) {
                return Err(PlateError::BadSection {
                    what: "modal stiffness fraction outside [0, 1]",
                });
            }
            Ok(share)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn steel_section() -> PlateSection {
        PlateSection::isotropic(200e9, 0.3, 0.002, 7800.0).expect("steel")
    }

    #[test]
    fn g1_piecewise_sections_preserve_energy_and_mass_under_refinement() {
        let left = steel_section();
        let right = PlateSection::orthotropic_plane_stress_at_angle(
            12e9, 0.9e9, 0.3, 0.75e9, 0.004, 450.0, 0.37,
        )
        .unwrap();
        let kappa = [0.7, -0.4, 0.6];
        let density_energy = |s: PlateSection| -> f64 {
            (0..3)
                .flat_map(|i| (0..3).map(move |j| kappa[i] * s.d[3 * i + j] * kappa[j]))
                .sum()
        };
        // Each material occupies half a 1 x 0.7 rectangle. This continuum
        // integral is independent of triangulation and includes twisting D16/26.
        let want_energy = 0.35 * (density_energy(left) + density_energy(right));
        let want_mass = 0.35 * (left.density * left.thickness + right.density * right.thickness);
        let want_rotary = 0.35 / 12.0
            * (left.density * left.thickness.powi(3) + right.density * right.thickness.powi(3));
        for n in [2, 4, 8] {
            let mesh = PlateMesh::rectangle(1.0, 0.7, n, n);
            let sections: Vec<_> = mesh
                .tris
                .iter()
                .map(|t| {
                    if t.iter().map(|&i| mesh.nodes[i].0).sum::<f64>() / 3.0 < 0.5 {
                        left
                    } else {
                        right
                    }
                })
                .collect();
            let chart = PlateChart::with_boundary_and_regions(mesh, left, vec![], vec![])
                .unwrap()
                .with_element_sections(sections)
                .unwrap();
            let model = chart
                .assemble(
                    &[],
                    &AssemblyOptions {
                        support: EdgeSupport::SimplySupported,
                        pretension: 0.0,
                    },
                )
                .unwrap();
            let mut displacement = Vec::new();
            for &(x, y) in &chart.mesh.nodes {
                displacement.extend([
                    0.5 * (kappa[0] * x * x + kappa[1] * y * y + kappa[2] * x * y),
                    kappa[0] * x + 0.5 * kappa[2] * y,
                    kappa[1] * y + 0.5 * kappa[2] * x,
                ]);
            }
            let quadratic = |matrix: &Csr, u: &[f64]| {
                let mut out = vec![0.0; u.len()];
                matrix.spmv(u, &mut out);
                u.iter().zip(out).map(|(a, b)| a * b).sum::<f64>()
            };
            assert!((quadratic(&model.k, &displacement) / want_energy - 1.0).abs() < 1e-9);
            for (dof, want) in [(0, want_mass), (1, want_rotary), (2, want_rotary)] {
                let rigid: Vec<_> = (0..model.free)
                    .map(|i| if i % 3 == dof { 1.0 } else { 0.0 })
                    .collect();
                assert!((quadratic(&model.m, &rigid) / want - 1.0).abs() < 1e-13);
            }
        }
    }

    #[test]
    fn g3_piecewise_uniform_sections_are_bit_identical() {
        let mesh = PlateMesh::rectangle(0.6, 0.35, 5, 4);
        let chart = PlateChart::from_mesh(mesh, steel_section()).unwrap();
        let piecewise = chart
            .clone()
            .with_element_sections(vec![chart.section; chart.mesh.tris.len()])
            .unwrap();
        let opts = AssemblyOptions {
            support: EdgeSupport::Clamped,
            pretension: 200.0,
        };
        let a = chart.assemble(&[], &opts).unwrap();
        let b = piecewise.assemble(&[], &opts).unwrap();
        assert_eq!(a.dof_map, b.dof_map);
        for (x, y) in [(&a.k, &b.k), (&a.m, &b.m)] {
            for i in 0..a.free {
                let (xc, xv) = x.row(i);
                let (yc, yv) = y.row(i);
                assert_eq!(xc, yc);
                assert_eq!(
                    xv.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    yv.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                );
            }
        }
    }

    #[test]
    fn consistent_hermite_mass_maps_oblique_beams_without_changing_stiffness() {
        let mesh = PlateMesh::from_unstructured(
            vec![(0.2, -0.1), (1.4, 0.8), (0.0, 1.2)], vec![[0, 1, 2]],
        ).unwrap();
        let chart = PlateChart::with_boundary_and_regions(mesh, steel_section(), vec![], vec![]).unwrap();
        let opts = AssemblyOptions { support: EdgeSupport::Clamped, pretension: 0.0 };
        let beam = Stiffener { nodes: vec![0, 1], e: 12e9, g: 0.8e9,
            area: 0.004, inertia: 2e-7, torsion: 3e-7, eccentricity: 0.03, density: 500.0 };
        let length = 1.5_f64;
        let (tx, ty) = (0.8, 0.6);
        let energy = |m: &Csr, q: &[f64]| {
            let mut mq = vec![0.0; q.len()];
            m.spmv(q, &mut mq);
            q.iter().zip(mq).map(|(a, b)| a * b).sum::<f64>()
        };
        for panel in [TransverseMass::Lumped, TransverseMass::Linear, TransverseMass::EdgeCubic] {
            let bare = chart.assemble_with_mass(&[], &opts, panel, StiffenerMass::Lumped).unwrap();
            let lumped = chart.assemble_with_mass(std::slice::from_ref(&beam), &opts,
                panel, StiffenerMass::Lumped).unwrap();
            let exact = chart.assemble_with_mass(std::slice::from_ref(&beam), &opts,
                panel, StiffenerMass::ConsistentHermite).unwrap();
            let legacy = match panel {
                TransverseMass::Lumped => chart.assemble(std::slice::from_ref(&beam), &opts),
                TransverseMass::Linear => chart.assemble_consistent_transverse_mass(std::slice::from_ref(&beam), &opts),
                TransverseMass::EdgeCubic => chart.assemble_edge_cubic_transverse_mass(std::slice::from_ref(&beam), &opts),
            }.unwrap();
            for row in 0..exact.free {
                assert_eq!(exact.k.row(row), lumped.k.row(row));
                assert_eq!(legacy.k.row(row), lumped.k.row(row));
                assert_eq!(legacy.m.row(row), lumped.m.row(row));
            }
            // Constant translation, rigid tilt, and a cubic bending velocity.
            // Cross-slope motion is unrelated to this transverse beam inertia.
            for p in [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.3, -0.4, 0.2, 0.1]] {
                let integral: f64 = (0..4).flat_map(|i| (0..4).map(move |j|
                    p[i] * p[j] * length.powi((i + j + 1) as i32) / (i + j + 1) as f64)).sum();
                for cross_slope in [0.0, 0.7] {
                    let mut q = vec![0.0; exact.free];
                    for (node, s) in [(0, 0.0), (1, length)] {
                        let w = p[0] + s * (p[1] + s * (p[2] + s * p[3]));
                        let slope = p[1] + s * (2.0 * p[2] + 3.0 * s * p[3]);
                        q[3 * node..3 * node + 3].copy_from_slice(&[
                            w, tx * slope - ty * cross_slope, ty * slope + tx * cross_slope,
                        ]);
                    }
                    let actual = energy(&exact.m, &q) - energy(&bare.m, &q);
                    let expected = beam.density * beam.area * integral;
                    assert!((actual - expected).abs() < 1e-12 * expected.abs().max(1.0));
                }
            }
            let mut reversed = beam.clone();
            reversed.nodes.reverse();
            let reverse = chart.assemble_with_mass(&[reversed], &opts,
                panel, StiffenerMass::ConsistentHermite).unwrap();
            // Reversing a physical segment changes neither its mass nor its DOF map.
            for row in 0..exact.free { assert_eq!(exact.m.row(row), reverse.m.row(row)); }
        }
        let supported = PlateChart::with_boundary_and_regions(
            chart.mesh.clone(), chart.section, vec![0], vec![],
        ).unwrap().assemble_with_mass(std::slice::from_ref(&beam), &opts,
            TransverseMass::Lumped, StiffenerMass::ConsistentHermite).unwrap();
        let full = chart.assemble_with_mass(std::slice::from_ref(&beam), &opts,
            TransverseMass::Lumped, StiffenerMass::ConsistentHermite).unwrap();
        for row in 0..supported.free { for col in 0..supported.free {
            assert_eq!(supported.m.get(row, col), full.m.get(row + 3, col + 3));
        } }
    }

    #[test]
    fn eccentric_stiffener_inertia_maps_physical_moments_without_changing_stiffness() {
        let mesh = PlateMesh::from_unstructured(
            vec![(0.2,-0.1),(1.4,0.8),(0.0,1.2)],vec![[0,1,2]],
        ).unwrap();
        let chart = PlateChart::with_boundary_and_regions(mesh,steel_section(),vec![],vec![]).unwrap();
        let opts = AssemblyOptions { support: EdgeSupport::Clamped, pretension: 0.0 };
        let beam = Stiffener { nodes: vec![0,1], e: 12e9, g: 0.8e9,
            area: 0.004, inertia: 2e-7, torsion: 3e-7, eccentricity: 0.03, density: 500.0 };
        let length = 1.5_f64;let (tx,ty) = (0.8,0.6);
        let integral = |p: [f64;3]| (0..3).flat_map(|i| (0..3).map(move |j|
            p[i]*p[j]*length.powi((i+j+1) as i32)/(i+j+1) as f64)).sum::<f64>();
        for panel in [TransverseMass::Lumped,TransverseMass::Linear,TransverseMass::EdgeCubic] {
            let old = chart.assemble_with_mass(std::slice::from_ref(&beam),&opts,
                panel,StiffenerMass::ConsistentHermite).unwrap();
            let new = chart.assemble_with_mass(std::slice::from_ref(&beam),&opts,
                panel,StiffenerMass::ConsistentEccentric).unwrap();
            for row in 0..new.free { assert_eq!(new.k.row(row),old.k.row(row)); }
            for p in [[1.0,0.0,0.0,0.0],[0.0,1.0,0.0,0.0],[0.3,-0.4,0.2,0.1]] {
                for [c0,c1] in [[0.0,0.0],[0.7,0.0],[-0.2,0.4]] {
                    let mut q = vec![0.0;new.free];
                    for (node,s) in [(0,0.0),(1,length)] {
                        let w = p[0]+s*(p[1]+s*(p[2]+s*p[3]));
                        let slope = p[1]+s*(2.0*p[2]+3.0*s*p[3]);
                        let cross = c0+c1*s;
                        q[3*node..3*node+3].copy_from_slice(&[
                            w,tx*slope-ty*cross,ty*slope+tx*cross,
                        ]);
                    }
                    let mut actual = 0.0;
                    for r in 0..new.free { for c in 0..new.free {
                        actual += q[r]*(new.m.get(r,c)-old.m.get(r,c))*q[c];
                    } }
                    let offset_inertia = beam.area*beam.eccentricity*beam.eccentricity;
                    let expected = beam.density*((beam.inertia+offset_inertia)
                        *integral([p[1],2.0*p[2],3.0*p[3]])+offset_inertia*integral([c0,c1,0.0]));
                    assert!((actual-expected).abs()<1e-12*beam.density*beam.area*length);
                }
            }
            let mut reversed = beam.clone();reversed.nodes.reverse();
            let reverse = chart.assemble_with_mass(&[reversed],&opts,
                panel,StiffenerMass::ConsistentEccentric).unwrap();
            let mut changed_torsion = beam.clone();changed_torsion.torsion*=7.0;
            let torsion = chart.assemble_with_mass(&[changed_torsion],&opts,
                panel,StiffenerMass::ConsistentEccentric).unwrap();
            for row in 0..new.free {
                assert_eq!(new.m.row(row),reverse.m.row(row));
                assert_eq!(new.m.row(row),torsion.m.row(row),"Saint-Venant J is not a polar mass moment");
            }
            let supported = PlateChart::with_boundary_and_regions(
                chart.mesh.clone(),chart.section,vec![0],vec![],
            ).unwrap().assemble_with_mass(std::slice::from_ref(&beam),&opts,
                panel,StiffenerMass::ConsistentEccentric).unwrap();
            for r in 0..supported.free { for c in 0..supported.free {
                assert_eq!(supported.m.get(r,c),new.m.get(r+3,c+3));
            } }
        }
    }

    #[test]
    fn exact_p1_transverse_mass_preserves_rigid_mass_and_changes_bending_inertia() {
        let section = steel_section();
        let mesh =
            PlateMesh::from_unstructured(vec![(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)], vec![[0, 1, 2]])
                .unwrap();
        let chart = PlateChart::with_boundary_and_regions(mesh, section, vec![], vec![]).unwrap();
        let opts = AssemblyOptions {
            support: EdgeSupport::SimplySupported,
            pretension: 0.0,
        };
        let lumped = chart.assemble(&[], &opts).unwrap();
        let consistent = chart
            .assemble_consistent_transverse_mass(&[], &opts)
            .unwrap();
        let mass = section.density * section.thickness * 0.5;
        let value = |m: &Csr, row: usize, col: usize| {
            let (cols, vals) = m.row(row);
            cols.binary_search(&col).ok().map_or(0.0, |i| vals[i])
        };
        for node in 0..3 {
            let w = 3 * node;
            assert!((value(&lumped.m, w, w) - mass / 3.0).abs() < 1e-12);
            assert!((value(&consistent.m, w, w) - mass / 6.0).abs() < 1e-12);
            for other in 0..3 {
                if node != other {
                    assert_eq!(value(&lumped.m, w, 3 * other), 0.0);
                    assert!((value(&consistent.m, w, 3 * other) - mass / 12.0).abs() < 1e-12);
                }
            }
            for slope in 1..=2 {
                assert_eq!(
                    value(&lumped.m, w + slope, w + slope),
                    value(&consistent.m, w + slope, w + slope)
                );
            }
        }
        let energy = |m: &Csr, w: [f64; 3]| {
            let mut u = vec![0.0; 9];
            for node in 0..3 {
                u[3 * node] = w[node];
            }
            let mut mu = vec![0.0; 9];
            m.spmv(&u, &mut mu);
            u.iter().zip(mu).map(|(a, b)| a * b).sum::<f64>()
        };
        assert!((energy(&lumped.m, [1.0; 3]) - mass).abs() < 1e-12);
        assert!((energy(&consistent.m, [1.0; 3]) - mass).abs() < 1e-12);
        assert!((energy(&lumped.m, [1.0, -1.0, 0.0]) - 2.0 * mass / 3.0).abs() < 1e-12);
        assert!((energy(&consistent.m, [1.0, -1.0, 0.0]) - mass / 6.0).abs() < 1e-12);
        for row in 0..9 {
            let (a_cols, a_vals) = lumped.k.row(row);
            let (b_cols, b_vals) = consistent.k.row(row);
            assert_eq!(a_cols, b_cols);
            assert_eq!(a_vals, b_vals);
        }
    }

    #[test]
    fn g0_piecewise_section_and_mutated_chart_refusals() {
        let chart =
            PlateChart::from_mesh(PlateMesh::rectangle(1.0, 1.0, 2, 2), steel_section()).unwrap();
        let opts = AssemblyOptions {
            support: EdgeSupport::SimplySupported,
            pretension: 0.0,
        };
        assert!(matches!(
            chart.clone().with_element_sections(vec![]),
            Err(PlateError::SectionCount {
                expected: 8,
                actual: 0
            })
        ));
        assert!(matches!(
            chart
                .clone()
                .with_element_sections(vec![steel_section(); 9]),
            Err(PlateError::SectionCount {
                expected: 8,
                actual: 9
            })
        ));
        for defect in 0..6 {
            let mut sections = vec![steel_section(); 8];
            match defect {
                0 => sections[7].density = f64::NAN,
                1 => sections[7].thickness = 0.0,
                2 => sections[7].d[0] = -1.0,
                3 => sections[7].d[1] = sections[7].d[3] + 1.0,
                4 => {
                    sections[7].d[1] = 2.0 * sections[7].d[0];
                    sections[7].d[3] = sections[7].d[1];
                }
                _ => {
                    sections[7].d[2] = 2.0 * sections[7].d[0];
                    sections[7].d[6] = sections[7].d[2];
                }
            }
            assert!(matches!(
                chart.clone().with_element_sections(sections),
                Err(PlateError::BadSection { .. })
            ));
        }
        let mut stale = chart
            .clone()
            .with_element_sections(vec![steel_section(); 8])
            .unwrap();
        stale.mesh.tris.pop();
        assert!(matches!(
            stale.assemble(&[], &opts),
            Err(PlateError::SectionCount {
                expected: 7,
                actual: 8
            })
        ));
        let mut broken = chart;
        broken.mesh.tris[0][0] = usize::MAX;
        assert!(matches!(
            broken.assemble(&[], &opts),
            Err(PlateError::BadBoundary { .. })
        ));
    }

    /// Analytic SS isotropic plate: ω_mn = π²(m²/a² + n²/b²)·√(D/ρh).
    fn ss_omega(d: f64, rho_h: f64, a: f64, b: f64, m: usize, n: usize) -> f64 {
        let pi = std::f64::consts::PI;
        pi * pi * ((m * m) as f64 / (a * a) + (n * n) as f64 / (b * b)) * (d / rho_h).sqrt()
    }

    #[test]
    fn dkt_preserves_unpaired_constitutive_terms() {
        let x = [0.1, 1.3, 0.4];
        let y = [-0.2, 0.1, 0.9];
        let mut d = [0.0; 9];
        d[1] = 1.0;
        let (k, _) = dkt_stiffness(&x, &y, &d, 0).unwrap();
        d.swap(1, 3);
        let (kt, _) = dkt_stiffness(&x, &y, &d, 0).unwrap();
        assert_ne!(k, kt);
        for r in 0..9 {
            for c in 0..9 {
                assert_eq!(k[r * 9 + c], kt[c * 9 + r]);
            }
        }
    }

    #[test]
    fn element_rigid_body_and_constant_curvature_patch_tests() {
        // Deliberately irregular triangle.
        let x = [0.1, 1.3, 0.4];
        let y = [-0.2, 0.1, 0.9];
        let sec = steel_section();
        let (ke, twice_area) = dkt_stiffness(&x, &y, &sec.d, 0).expect("element");
        let area = 0.5 * twice_area;
        // Symmetry.
        for r in 0..9 {
            for c in 0..9 {
                assert_eq!(
                    ke[r * 9 + c].to_bits(),
                    ke[c * 9 + r].to_bits(),
                    "K symmetry at ({r},{c})"
                );
            }
        }
        // Rigid-body motions: w = 1; w = x (wx = 1); w = y (wy = 1) — zero
        // strain energy to roundoff.
        let dscale = sec.d[0];
        for rb in 0..3 {
            let mut u = [0.0f64; 9];
            for node in 0..3 {
                match rb {
                    0 => u[3 * node] = 1.0,
                    1 => {
                        u[3 * node] = x[node];
                        u[3 * node + 1] = 1.0;
                    }
                    _ => {
                        u[3 * node] = y[node];
                        u[3 * node + 2] = 1.0;
                    }
                }
            }
            let mut energy = 0.0;
            for r in 0..9 {
                for c in 0..9 {
                    energy += u[r] * ke[r * 9 + c] * u[c];
                }
            }
            assert!(
                energy.abs() < 1e-9 * dscale,
                "rigid-body mode {rb} stores energy {energy:.3e}"
            );
        }
        // Constant curvature: w = ½(κ1x² + κ2y²) + κ12·x·y with consistent
        // slope DOFs. Energy must equal A·κᵀDκ EXACTLY (quadratic field,
        // exact integration) — the patch certificate that pins every table
        // and the DOF convention.
        let (k1, k2, k12) = (0.7, -0.4, 0.3);
        let mut u = [0.0f64; 9];
        for node in 0..3 {
            let (xi, yi) = (x[node], y[node]);
            u[3 * node] = f64::midpoint(k1 * xi * xi, k2 * yi * yi) + k12 * xi * yi;
            u[3 * node + 1] = k1 * xi + k12 * yi;
            u[3 * node + 2] = k2 * yi + k12 * xi;
        }
        let mut energy = 0.0;
        for r in 0..9 {
            for c in 0..9 {
                energy += u[r] * ke[r * 9 + c] * u[c];
            }
        }
        let kappa = [k1, k2, 2.0 * k12];
        let mut want = 0.0;
        for p in 0..3 {
            for q in 0..3 {
                want += kappa[p] * sec.d[p * 3 + q] * kappa[q];
            }
        }
        want *= area;
        assert!(
            (energy - want).abs() < 1e-9 * want.abs(),
            "constant-curvature energy {energy} vs exact {want}"
        );
        println!("{{\"suite\":\"fs-plate\",\"case\":\"patch-tests\",\"verdict\":\"pass\"}}");
    }

    #[test]
    fn ss_square_frequencies_converge_to_navier() {
        let sec = steel_section();
        let d = sec.d[0];
        let rho_h = sec.density * sec.thickness;
        let a = 1.0;
        let mut errs = Vec::new();
        for nx in [8usize, 16] {
            let mesh = PlateMesh::rectangle(a, a, nx, nx);
            let boundary = PlateMesh::rectangle_boundary(nx, nx);
            let model = assemble(
                &mesh,
                &sec,
                &boundary,
                &[],
                &AssemblyOptions {
                    pretension: 0.0,
                    support: EdgeSupport::SimplySupported,
                },
            )
            .expect("assemble");
            let w11 = ss_omega(d, rho_h, a, a, 1, 1);
            let lam11 = w11 * w11;
            let rep =
                modes(&model, (0.5 * lam11, 1.5 * lam11), &SliceOptions::default()).expect("modes");
            assert_eq!(rep.expected, 1, "isolated fundamental at nx={nx}");
            let got = rep.modes[0].lambda.sqrt();
            errs.push((got - w11).abs() / w11);
        }
        // h² (or better) trend: halving h must cut the error by ≥ ~3×.
        assert!(
            errs[1] < errs[0] / 3.0,
            "convergence trend too slow: {errs:?}"
        );
        assert!(errs[1] < 0.01, "fine-mesh error {:.3e} above 1%", errs[1]);
        println!(
            "{{\"suite\":\"fs-plate\",\"case\":\"ss-navier-convergence\",\"errors\":[{:.3e},{:.3e}],\"verdict\":\"pass\"}}",
            errs[0], errs[1]
        );
    }

    #[test]
    fn orthotropic_navier_and_axis_swap_mutation() {
        // Spruce-like constants (order-of-magnitude): E_L ≫ E_R.
        let law = OrthotropicElastic::new(
            [12.0e9, 0.9e9, 0.5e9],
            [0.35, 0.4, 0.4],
            [0.75e9, 0.6e9, 0.7e9],
            1.0,
        )
        .expect("law");
        let sec = PlateSection::orthotropic(&law, 0.003, 450.0).expect("section");
        let rho_h = sec.density * sec.thickness;
        let (a, b) = (1.0, 0.6);
        let pi = std::f64::consts::PI;
        let navier = |sec: &PlateSection, m: usize, n: usize| -> f64 {
            let (d11, d12, d22, d33) = (sec.d[0], sec.d[1], sec.d[4], sec.d[8]);
            let ma2 = (m as f64) / a * ((m as f64) / a);
            let nb2 = (n as f64) / b * ((n as f64) / b);
            let num = d11 * ma2 * ma2 + 2.0 * (d12 + 2.0 * d33) * ma2 * nb2 + d22 * nb2 * nb2;
            let pi2 = pi * pi;
            (pi2 * pi2 * num / rho_h).sqrt()
        };
        let nx = 20;
        let ny = 12;
        let mesh = PlateMesh::rectangle(a, b, nx, ny);
        let boundary = PlateMesh::rectangle_boundary(nx, ny);
        let model = assemble(
            &mesh,
            &sec,
            &boundary,
            &[],
            &AssemblyOptions {
                pretension: 0.0,
                support: EdgeSupport::SimplySupported,
            },
        )
        .expect("assemble");
        let w11 = navier(&sec, 1, 1);
        let rep = modes(
            &model,
            (0.7 * w11 * w11, 1.4 * w11 * w11),
            &SliceOptions::default(),
        )
        .expect("modes");
        assert_eq!(rep.expected, 1);
        let got = rep.modes[0].lambda.sqrt();
        assert!(
            (got - w11).abs() / w11 < 0.02,
            "orthotropic fundamental {got} vs Navier {w11}"
        );
        // MUTATION: swapping E_L and E_R must shift the fundamental
        // detectably (the wrong-grain-axis error class).
        let swapped = OrthotropicElastic::new(
            [0.9e9, 12.0e9, 0.5e9],
            [0.35 * 0.9 / 12.0, 0.4, 0.4], // keep symmetry admissible
            [0.75e9, 0.6e9, 0.7e9],
            1.0,
        )
        .expect("swapped law");
        let sec_sw = PlateSection::orthotropic(&swapped, 0.003, 450.0).expect("swapped section");
        let w11_sw = navier(&sec_sw, 1, 1);
        assert!(
            (w11_sw - w11).abs() / w11 > 0.10,
            "axis swap must move the fundamental by >10%, got {w11} vs {w11_sw}"
        );
        println!(
            "{{\"suite\":\"fs-plate\",\"case\":\"orthotropic-navier\",\"rel_err\":{:.3e},\"swap_shift\":{:.3},\"verdict\":\"pass\"}}",
            (got - w11).abs() / w11,
            (w11_sw - w11).abs() / w11
        );
    }

    #[test]
    fn g1_plane_stress_section_needs_only_in_plane_constants() {
        // A synthetic, admissible plane with nu12 > 1/2. Duplicating nu12
        // into all three 3-D Poisson ratios would invent an indefinite solid.
        let (e1, e2, nu, g, h, rho) = (12.0e9, 0.9e9, 1.2, 0.75e9, 0.003, 450.0);
        let section = PlateSection::orthotropic_plane_stress(e1, e2, nu, g, h, rho).unwrap();
        let compliance = [1.0 / e1, -nu / e1, 1.0 / e2];
        let determinant = compliance[0] * compliance[2] - compliance[1].powi(2);
        let factor = h.powi(3) / (12.0 * determinant);
        for (got, expected) in [
            (section.d[0], factor * compliance[2]),
            (section.d[1], -factor * compliance[1]),
            (section.d[4], factor * compliance[0]),
            (section.d[8], g * h.powi(3) / 12.0),
        ] {
            assert!((got / expected - 1.0).abs() < 1.0e-14);
        }
        let swapped =
            PlateSection::orthotropic_plane_stress(e2, e1, nu * e2 / e1, g, h, rho).unwrap();
        assert!((swapped.d[0] / section.d[4] - 1.0).abs() < 1.0e-14);
        assert!((swapped.d[1] / section.d[1] - 1.0).abs() < 1.0e-14);
        assert!((swapped.d[4] / section.d[0] - 1.0).abs() < 1.0e-14);
        assert!(PlateSection::orthotropic_plane_stress(e1, e2, 4.0, g, h, rho).is_err());
        assert!(PlateSection::orthotropic_plane_stress(e1, e2, nu, -g, h, rho).is_err());
        assert!(PlateSection::orthotropic_plane_stress(e1, e2, f64::NAN, g, h, rho).is_err());
        assert!(
            PlateSection::orthotropic_plane_stress(e1, e2, nu, g, f64::MIN_POSITIVE, rho).is_err()
        );
    }

    #[test]
    fn g1_grain_rotation_preserves_tensor_energy_and_dkt_curvature() {
        let (e1, e2, nu, g, h, rho) = (12e9, 0.9e9, 1.2, 0.75e9, 0.003, 450.0);
        let angle: f64 = 0.37;
        let sec =
            PlateSection::orthotropic_plane_stress_at_angle(e1, e2, nu, g, h, rho, angle).unwrap();
        assert!(
            sec.d[2].abs() > 1.0 && sec.d[5].abs() > 1.0,
            "bending/twisting coupling survives"
        );
        let x = [0.1, 1.3, 0.4];
        let y = [-0.2, 0.1, 0.9];
        let (ke, twice_area) = dkt_stiffness(&x, &y, &sec.d, 0).unwrap();
        // Independent 2-D Hessian projection onto the actual grain directions;
        // solve the principal compliance directly rather than rotating D again.
        let u = [angle.cos(), angle.sin()];
        let v = [-angle.sin(), angle.cos()];
        for [xx, yy, xy] in [[1.1, -0.4, 0.7], [0.0, 0.0, 1.0], [-0.2, 0.8, -0.3]] {
            let project = |a: [f64; 2], b: [f64; 2]| {
                a[0] * (xx * b[0] + xy * b[1]) + a[1] * (xy * b[0] + yy * b[1])
            };
            let (k1, k2, k12) = (project(u, u), project(v, v), 2.0 * project(u, v));
            let determinant = 1.0 / (e1 * e2) - (nu / e1).powi(2);
            let s1 = (k1 / e2 + nu / e1 * k2) / determinant;
            let s2 = (nu / e1 * k1 + k2 / e1) / determinant;
            let expected = (k1 * s1 + k2 * s2 + g * k12.powi(2)) * h.powi(3) / 12.0;
            let kappa = [xx, yy, 2.0 * xy];
            let mut energy = 0.0;
            for i in 0..3 {
                for j in 0..3 {
                    energy += kappa[i] * sec.d[3 * i + j] * kappa[j];
                }
            }
            assert!((energy / expected - 1.0).abs() < 1e-13);
            let mut dofs = [0.0; 9];
            for i in 0..3 {
                dofs[3 * i] = 0.5 * xx * x[i].powi(2) + xy * x[i] * y[i] + 0.5 * yy * y[i].powi(2);
                dofs[3 * i + 1] = xx * x[i] + xy * y[i];
                dofs[3 * i + 2] = xy * x[i] + yy * y[i];
            }
            let mut fe_energy = 0.0;
            for i in 0..9 {
                for j in 0..9 {
                    fe_energy += dofs[i] * ke[9 * i + j] * dofs[j];
                }
            }
            assert!((fe_energy / (0.5 * twice_area * expected) - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn g3_grain_rotation_is_periodic_and_recovers_aligned_and_isotropic_sections() {
        let (e1, e2, nu, g, h, rho) = (12e9, 0.9e9, 1.2, 0.75e9, 0.003, 450.0);
        let at = |angle| {
            PlateSection::orthotropic_plane_stress_at_angle(e1, e2, nu, g, h, rho, angle).unwrap()
        };
        let aligned = PlateSection::orthotropic_plane_stress(e1, e2, nu, g, h, rho).unwrap();
        assert_eq!(at(0.0).d.map(f64::to_bits), aligned.d.map(f64::to_bits));
        let swapped =
            PlateSection::orthotropic_plane_stress(e2, e1, nu * e2 / e1, g, h, rho).unwrap();
        for (a, b) in [
            (at(core::f64::consts::FRAC_PI_2), swapped),
            (at(0.37), at(0.37 + core::f64::consts::PI)),
        ] {
            for i in 0..9 {
                assert!((a.d[i] - b.d[i]).abs() < 1e-13 * aligned.d[0]);
            }
        }
        let iso = PlateSection::isotropic(70e9, 0.3, h, rho).unwrap();
        for angle in [-0.72, 0.37, core::f64::consts::FRAC_PI_2] {
            let rotated = PlateSection::orthotropic_plane_stress_at_angle(
                70e9,
                70e9,
                0.3,
                70e9 / 2.6,
                h,
                rho,
                angle,
            )
            .unwrap();
            assert_eq!(rotated.d.map(f64::to_bits), iso.d.map(f64::to_bits));
        }
        for angle in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(
                PlateSection::orthotropic_plane_stress_at_angle(e1, e2, nu, g, h, rho, angle)
                    .is_err()
            );
        }
    }

    #[test]
    fn drumhead_prestress_limit_matches_membrane() {
        // K_G-dominated: near-zero D, tension T. Continuum membrane:
        // ω_mn = π√((m/a)² + (n/b)²)·√(T/ρh).
        let sec = PlateSection::isotropic(1.0e3, 0.3, 0.001, 1000.0).expect("floppy");
        let rho_h = sec.density * sec.thickness;
        let t = 2000.0; // N/m
        let a = 1.0;
        let pi = std::f64::consts::PI;
        let w11 = pi * (2.0f64).sqrt() * (t / rho_h).sqrt() / a;
        let mut errs = Vec::new();
        for nx in [10usize, 20] {
            let mesh = PlateMesh::rectangle(a, a, nx, nx);
            let boundary = PlateMesh::rectangle_boundary(nx, nx);
            let model = assemble(
                &mesh,
                &sec,
                &boundary,
                &[],
                &AssemblyOptions {
                    pretension: t,
                    support: EdgeSupport::SimplySupported,
                },
            )
            .expect("assemble");
            let lam = w11 * w11;
            let rep =
                modes(&model, (0.5 * lam, 1.5 * lam), &SliceOptions::default()).expect("modes");
            assert_eq!(rep.expected, 1);
            errs.push((rep.modes[0].lambda.sqrt() - w11).abs() / w11);
        }
        assert!(errs[1] < errs[0] / 2.5, "membrane trend: {errs:?}");
        assert!(errs[1] < 0.02, "fine membrane error {:.3e}", errs[1]);
        println!(
            "{{\"suite\":\"fs-plate\",\"case\":\"drumhead-membrane-limit\",\"errors\":[{:.3e},{:.3e}],\"verdict\":\"pass\"}}",
            errs[0], errs[1]
        );
    }

    #[test]
    fn stiffener_raises_frequencies_and_eccentricity_matters() {
        let sec = steel_section();
        let a = 1.0;
        let nx = 12;
        let mesh = PlateMesh::rectangle(a, a, nx, nx);
        let boundary = PlateMesh::rectangle_boundary(nx, nx);
        // QUARTER-line brace: a midline brace sits on the braced plate's
        // new fundamental nodal line (w = w'' = 0 along it), where neither
        // EI nor eccentricity can act — physically correct and useless as a
        // discriminator. On the quarter line the fundamental bends the
        // beam, so both effects are observable.
        let quarter = nx / 4;
        let path: Vec<usize> = (0..=nx).map(|i| quarter * (nx + 1) + i).collect();
        // A DELIBERATELY WEAK 5 mm square steel brace (EI ≈ 10 N·m² vs
        // plate D ≈ 147 N·m): a stiff brace saturates into a rigid line
        // support — the mode stops bending it and extra rigidity becomes
        // invisible (measured: 13× EI moved the fundamental by 2e-5).
        // In the weak regime the parallel-axis term EAe² ≈ 500 N·m²
        // multiplies the beam's rigidity ~50× and must be clearly visible.
        let brace = |ecc: f64| Stiffener {
            nodes: path.clone(),
            e: 200e9,
            g: 80e9,
            area: 2.5e-5,
            inertia: 5.2e-11,
            torsion: 8.8e-11,
            eccentricity: ecc,
            density: 7800.0,
        };
        let fundamental = |stiffeners: &[Stiffener]| -> f64 {
            let model = assemble(
                &mesh,
                &sec,
                &boundary,
                stiffeners,
                &AssemblyOptions {
                    pretension: 0.0,
                    support: EdgeSupport::SimplySupported,
                },
            )
            .expect("assemble");
            let d = sec.d[0];
            let rho_h = sec.density * sec.thickness;
            let w11 = ss_omega(d, rho_h, a, a, 1, 1);
            // Generous window: a strong midline brace can push the
            // fundamental toward the (1,2)-type mode (~2.5× in ω ⇒ ~6.3×
            // in λ), so search up to 25·λ11 (5× in ω) and take the LOWEST
            // harvested mode.
            let rep = modes(
                &model,
                (0.25 * w11 * w11, 25.0 * w11 * w11),
                &SliceOptions::default(),
            )
            .expect("modes");
            assert!(rep.expected >= 1, "window must contain the fundamental");
            rep.modes[0].lambda.sqrt()
        };
        let bare = fundamental(&[]);
        let flat = fundamental(&[brace(0.0)]);
        let offset = fundamental(&[brace(0.01)]);
        // Rayleigh: adding a PSD beam stiffness cannot lower the
        // fundamental (its tiny lumped mass can, marginally — hence the
        // 0.999 floor), and the weak flat brace stiffens only slightly.
        assert!(flat > bare * 0.999, "flat brace sanity: {bare} → {flat}");
        assert!(
            offset > flat * 1.05,
            "eccentricity must add parallel-axis stiffness: bare {bare}, flat {flat} → offset {offset}"
        );
        println!(
            "{{\"suite\":\"fs-plate\",\"case\":\"stiffener-eccentricity\",\"bare\":{bare:.1},\"flat\":{flat:.1},\"offset\":{offset:.1},\"verdict\":\"pass\"}}"
        );
    }

    #[test]
    fn stiffener_terms_isolated_match_rayleigh_scale() {
        // Term isolation: each stiffener ingredient must act at the scale
        // first-order Rayleigh analysis predicts for the (1,1) mode with a
        // quarter-line brace (bending ≤ +1%, torsion ≤ +1%, mass ≤ −1%).
        // This is the gate that caught a sign error in the Hermite matrix
        // (an asymmetric K inflated the fundamental 64%).
        let sec = steel_section();
        let a = 1.0;
        let nx = 12;
        let mesh = PlateMesh::rectangle(a, a, nx, nx);
        let boundary = PlateMesh::rectangle_boundary(nx, nx);
        let quarter = nx / 4;
        let path: Vec<usize> = (0..=nx).map(|i| quarter * (nx + 1) + i).collect();
        let mk = |inertia: f64, torsion: f64, area: f64| Stiffener {
            nodes: path.clone(),
            e: 200e9,
            g: 80e9,
            area,
            inertia,
            torsion,
            eccentricity: 0.0,
            density: 7800.0,
        };
        let fundamental = |st: &[Stiffener]| -> f64 {
            let model = assemble(
                &mesh,
                &sec,
                &boundary,
                st,
                &AssemblyOptions {
                    pretension: 0.0,
                    support: EdgeSupport::SimplySupported,
                },
            )
            .expect("assemble");
            let d = sec.d[0];
            let rho_h = sec.density * sec.thickness;
            let w11 = ss_omega(d, rho_h, a, a, 1, 1);
            let rep = modes(
                &model,
                (0.25 * w11 * w11, 25.0 * w11 * w11),
                &SliceOptions::default(),
            )
            .expect("modes");
            rep.modes[0].lambda.sqrt()
        };
        let bare = fundamental(&[]);
        let bend_only = fundamental(&[mk(5.2e-11, 0.0, 1e-12)]);
        let tors_only = fundamental(&[mk(0.0, 8.8e-11, 1e-12)]);
        let mass_only = fundamental(&[mk(0.0, 0.0, 2.5e-5)]);
        assert!(
            bend_only > bare && bend_only < bare * 1.012,
            "bending term outside Rayleigh scale: {bare} → {bend_only}"
        );
        assert!(
            tors_only > bare && tors_only < bare * 1.012,
            "torsion term outside Rayleigh scale: {bare} → {tors_only}"
        );
        assert!(
            mass_only < bare && mass_only > bare * 0.988,
            "mass term outside Rayleigh scale: {bare} → {mass_only}"
        );
        println!(
            "{{\"suite\":\"fs-plate\",\"case\":\"stiffener-term-isolation\",\"bare\":{bare:.3},\"bend\":{bend_only:.3},\"torsion\":{tors_only:.3},\"mass\":{mass_only:.3},\"verdict\":\"pass\"}}"
        );
    }

    #[test]
    fn clamped_square_matches_leissa() {
        // Leissa (NASA SP-160) clamped square: λ = ω·a²·√(ρh/D) = 35.992
        // for the fundamental. Exercises the Clamped BC elimination path.
        let sec = steel_section();
        let d = sec.d[0];
        let rho_h = sec.density * sec.thickness;
        let a = 1.0;
        let w1 = 35.992 / (a * a) * (d / rho_h).sqrt();
        let mut errs = Vec::new();
        for nx in [10usize, 20] {
            let mesh = PlateMesh::rectangle(a, a, nx, nx);
            let boundary = PlateMesh::rectangle_boundary(nx, nx);
            let model = assemble(
                &mesh,
                &sec,
                &boundary,
                &[],
                &AssemblyOptions {
                    pretension: 0.0,
                    support: EdgeSupport::Clamped,
                },
            )
            .expect("assemble");
            // Next clamped mode sits at 73.41/35.99 ≈ 2.04× in ω, so a
            // (0.5, 2.5)·λ1 window isolates the fundamental... in λ that
            // next mode is 4.16×λ1, comfortably outside.
            let rep = modes(
                &model,
                (0.5 * w1 * w1, 2.5 * w1 * w1),
                &SliceOptions::default(),
            )
            .expect("modes");
            assert_eq!(rep.expected, 1, "isolated clamped fundamental at nx={nx}");
            errs.push((rep.modes[0].lambda.sqrt() - w1).abs() / w1);
        }
        assert!(errs[1] < errs[0] / 2.5, "clamped trend: {errs:?}");
        assert!(errs[1] < 0.02, "clamped fine-mesh error {:.3e}", errs[1]);
        println!(
            "{{\"suite\":\"fs-plate\",\"case\":\"clamped-leissa\",\"errors\":[{:.3e},{:.3e}],\"verdict\":\"pass\"}}",
            errs[0], errs[1]
        );
    }

    /// Nodal-w samples of a mode shape on the sub-grid of every `step`-th
    /// node of a `rectangle(nx, ny)` mesh (fixed DOFs sample as 0).
    fn sample_w(model: &PlateModel, phi: &[f64], nx: usize, ny: usize, step: usize) -> Vec<f64> {
        let mut out = Vec::new();
        for j in (0..=ny).step_by(step) {
            for i in (0..=nx).step_by(step) {
                let node = j * (nx + 1) + i;
                out.push(match model.dof_map[3 * node] {
                    Some(r) => phi[r],
                    None => 0.0,
                });
            }
        }
        out
    }

    /// Modal assurance criterion between two shape samples.
    fn mac(a: &[f64], b: &[f64]) -> f64 {
        let dot: f64 = a.iter().zip(b).map(|(x, y)| x * y).sum();
        let na: f64 = a.iter().map(|x| x * x).sum();
        let nb: f64 = b.iter().map(|x| x * x).sum();
        dot * dot / (na * nb)
    }

    #[test]
    #[allow(clippy::too_many_lines)]// one coherent literature-case gate
    fn olson_hazell_stiffened_panel_matches_literature() {
        // LITERATURE CASE — Olson & Hazell (1977), the classical clamped
        // square integrally rib-stiffened plate: 203 mm × 203 mm × 1.37 mm,
        // one central rib 6.35 mm wide × 12.7 mm deep, E = 68.7 GPa,
        // ν = 0.3, ρ = 2820 kg/m³. Reference frequencies (Hz) as reproduced
        // in two independent secondary sources (Srivastava, Datta & Sheikh,
        // Shock and Vibration 11 (2004) 9–19, Table 4; Thinh, Binh & Tu,
        // Vietnam J. Mech. 35 (2013) 31–50, Table 1):
        let oh_theory = [718.1, 751.4, 997.4, 1007.1, 1419.8];
        let oh_experiment = [689.0, 725.0, 961.0, 986.0, 1376.0];
        let a = 0.203;
        let h = 1.37e-3;
        let e_al = 68.7e9;
        let rho = 2820.0;
        let sec = PlateSection::isotropic(e_al, 0.3, h, rho).expect("aluminium section");
        // Rib: rectangle 6.35 × 12.7 mm on one face ⇒ centroid offset from
        // the plate midplane e = h/2 + d/2. Torsion constant β·a·b³ with
        // a/b = 2 ⇒ β ≈ 0.229 (Roark). Full-composite parallel-axis model
        // (EI + EAe²) — the crate's stated eccentricity model.
        let (bw, bd) = (6.35e-3, 12.7e-3);
        let rib = |nodes: Vec<usize>| Stiffener {
            nodes,
            e: e_al,
            g: e_al / 2.6,
            area: bw * bd,
            inertia: bw * bd * bd * bd / 12.0,
            torsion: 0.229 * bd * bw * bw * bw,
            eccentricity: f64::midpoint(h, bd),
            density: rho,
        };
        // Three mesh densities (12, 18, 24); 24 = 2*12 so MAC pairing works on
        // shared nodal w samples, and 18 verifies monotonic refinement.
        let (nx_c, nx_m, nx_f) = (12usize, 18usize, 24usize);
        let window = {
            let lo = 2.0 * std::f64::consts::PI * 400.0;
            let hi = 2.0 * std::f64::consts::PI * 1700.0;
            (lo * lo, hi * hi)
        };
        let run = |nx: usize| -> (Vec<f64>, Vec<Vec<f64>>) {
            let mesh = PlateMesh::rectangle(a, a, nx, nx);
            let boundary = PlateMesh::rectangle_boundary(nx, nx);
            let mid = nx / 2;
            let path: Vec<usize> = (0..=nx).map(|i| mid * (nx + 1) + i).collect();
            let model = assemble(
                &mesh,
                &sec,
                &boundary,
                &[rib(path)],
                &AssemblyOptions {
                    pretension: 0.0,
                    support: EdgeSupport::Clamped,
                },
            )
            .expect("assemble");
            let rep = modes(&model, window, &SliceOptions::default()).expect("modes");
            assert!(
                rep.expected >= 5,
                "window must certify at least five modes at nx={nx}, got {}",
                rep.expected
            );
            let freqs = rep
                .modes
                .iter()
                .map(|m| m.lambda.sqrt() / (2.0 * std::f64::consts::PI))
                .collect();
            let shapes = if nx % nx_c == 0 {
                rep.modes
                    .iter()
                    .map(|m| sample_w(&model, &m.phi, nx, nx, nx / nx_c))
                    .collect()
            } else {
                Vec::new()
            };
            (freqs, shapes)
        };
        let (freq_c, shape_c) = run(nx_c);
        let (freq_m, _) = run(nx_m);
        let (freq_f, shape_f) = run(nx_f);
        for m in 0..5 {
            let d_cm = (freq_m[m] - freq_c[m]).abs();
            let d_mf = (freq_f[m] - freq_m[m]).abs();
            assert!(
                d_mf < d_cm,
                "mode {m} must refine monotonically across 12/18/24: c={:.2}, m={:.2}, f={:.2}",
                freq_c[m],
                freq_m[m],
                freq_f[m]
            );
        }
        // MAC pairing table: pair each of the first five fine-mesh modes
        // with its best coarse-mesh partner. The pairing must be
        // order-preserving (no mode crossing between densities) and strong
        // (MAC ≥ 0.90) — this is what certifies that the frequency rows
        // below compare like with like, not accidental neighbors.
        let mut rows = String::new();
        let mut last_pair = None;
        for (m, sf) in shape_f.iter().take(5).enumerate() {
            let (mut best, mut best_mac) = (0usize, -1.0f64);
            for (c, sc) in shape_c.iter().enumerate() {
                let v = mac(sf, sc);
                if v > best_mac {
                    best = c;
                    best_mac = v;
                }
            }
            assert!(
                best_mac >= 0.90,
                "mode {m}: best coarse MAC {best_mac:.3} below 0.90"
            );
            if let Some(prev) = last_pair {
                assert!(
                    best > prev,
                    "MAC pairing must be order-preserving: fine mode {m} pairs to \
                     coarse {best} after {prev}"
                );
            }
            last_pair = Some(best);
            let rel_theory = (freq_f[m] - oh_theory[m]).abs() / oh_theory[m];
            let rel_exp = (freq_f[m] - oh_experiment[m]).abs() / oh_experiment[m];
            // Asserted Level-C acceptance against BOTH the Olson-Hazell theory
            // column and the published holographic experiment column (bead
            // frankensim-rc-1109-root-3gc12.14.3): 8% covers experimental
            // uncertainty plus bending-only DKT eccentric-rib model-form offset.
            assert!(
                rel_theory < 0.08,
                "mode {m}: {:.1} Hz vs Olson–Hazell theory {:.1} Hz ({:.1}%)",
                freq_f[m],
                oh_theory[m],
                100.0 * rel_theory
            );
            assert!(
                rel_exp < 0.08,
                "mode {m}: {:.1} Hz vs Olson–Hazell experiment {:.1} Hz ({:.1}%)",
                freq_f[m],
                oh_experiment[m],
                100.0 * rel_exp
            );
            {
                use core::fmt::Write as _;
                write!(
                    rows,
                    "{}{{\"mode\":{},\"freq_hz\":{:.1},\"medium_hz\":{:.1},\"coarse_hz\":{:.1},\"mac\":{:.4},\
                     \"oh_theory_hz\":{:.1},\"oh_experiment_hz\":{:.1},\
                     \"rel_err_theory\":{:.4},\"rel_err_experiment\":{:.4}}}",
                    if m == 0 { "" } else { "," },
                    m + 1,
                    freq_f[m],
                    freq_m[m],
                    freq_c[best],
                    best_mac,
                    oh_theory[m],
                    oh_experiment[m],
                    rel_theory,
                    rel_exp
                )
                .expect("write to String cannot fail");
            }
        }
        println!(
            "{{\"suite\":\"fs-plate\",\"case\":\"olson-hazell-stiffened-panel\",\
             \"source\":\"Olson & Hazell 1977 via Srivastava 2004 Table 4 + Thinh 2013 Table 1\",\
             \"plate\":\"203x203x1.37mm clamped\",\"rib\":\"6.35x12.7mm central, e=7.035mm\",\
             \"pairs\":[{rows}],\"verdict\":\"pass\"}}"
        );
    }

    #[test]
    #[allow(clippy::float_cmp)]// the front doors must be BIT-identical
    fn dimensioned_front_matches_raw_and_pins_spruce_d_matrix() {
        // Spruce-like constants (the crate's orthotropic fixture). The
        // qty front doors must be bit-identical to the raw constructors.
        let law = OrthotropicElastic::new(
            [12.0e9, 0.9e9, 0.5e9],
            [0.35, 0.4, 0.4],
            [0.75e9, 0.6e9, 0.7e9],
            1.0,
        )
        .expect("law");
        let raw = PlateSection::orthotropic(&law, 0.003, 450.0).expect("raw");
        let qty = PlateSection::orthotropic_qty(&law, Length::new(0.003), Density::new(450.0))
            .expect("qty");
        assert_eq!(raw.d, qty.d);
        assert_eq!(raw.thickness, qty.thickness);
        assert_eq!(raw.density, qty.density);
        // Hand-computed D pins (N·m): with ν21 = 0.35·0.9/12 = 0.02625 and
        // denom = 1 − 0.35·0.02625 = 0.9908125, h³/12 = 2.25e-9 m³:
        //   D11 = 12e9·2.25e-9/denom = 27.2503
        //   D22 = 0.9e9·2.25e-9/denom = 2.04378
        //   D12 = 0.35·D22           = 0.715322
        //   D33 = 0.75e9·2.25e-9     = 1.6875 (exact)
        let pins = [(0usize, 27.2503), (4, 2.04378), (1, 0.715322), (8, 1.6875)];
        for (idx, want) in pins {
            assert!(
                (qty.d[idx] - want).abs() < 5e-4 * want,
                "D[{idx}] = {} vs hand-computed {want}",
                qty.d[idx]
            );
        }
        // Isotropic front door.
        let iso_raw = PlateSection::isotropic(200e9, 0.3, 0.002, 7800.0).expect("iso raw");
        let iso_qty = PlateSection::isotropic_qty(
            Pressure::new(200e9),
            0.3,
            Length::new(0.002),
            Density::new(7800.0),
        )
        .expect("iso qty");
        assert_eq!(iso_raw.d, iso_qty.d);
        // Stiffener and options front doors are field-identical too.
        let st = Stiffener::qty(
            vec![0, 1],
            Pressure::new(200e9),
            Pressure::new(80e9),
            QtyArea::new(2.5e-5),
            SecondMomentOfArea::new(5.2e-11),
            SecondMomentOfArea::new(8.8e-11),
            Length::new(0.01),
            Density::new(7800.0),
        );
        assert_eq!(
            (
                st.e,
                st.g,
                st.area,
                st.inertia,
                st.torsion,
                st.eccentricity,
                st.density
            ),
            (200e9, 80e9, 2.5e-5, 5.2e-11, 8.8e-11, 0.01, 7800.0)
        );
        let opts = AssemblyOptions::qty(SurfaceTension::new(2000.0), EdgeSupport::SimplySupported);
        assert_eq!(opts.pretension, 2000.0);
        println!(
            "{{\"suite\":\"fs-plate\",\"case\":\"qty-front-spruce-d-matrix\",\"d11\":{:.4},\"d22\":{:.5},\"d12\":{:.6},\"d33\":{:.4},\"verdict\":\"pass\"}}",
            qty.d[0], qty.d[4], qty.d[1], qty.d[8]
        );
    }

    /// CONSUMING DEMO (bead frankensim-fsim-instrument-matdb-zwzey): a
    /// quartersawn Sitka-spruce top plate's modes computed from fs-matdb
    /// values ALONE — every elastic constant and the density flow through
    /// the fail-closed ClaimSet insertion path (dims + license gates) and
    /// come back as receipted query answers before they touch fs-plate.
    /// Source values: FPL-GTR-282 Tables 5-1/5-2/5-3a (the committed
    /// spruce-sitka-fpl-gtr282 seed pack carries the same rows).
    #[test]
    #[allow(clippy::too_many_lines)] // one coherent db-to-modes demo
    fn spruce_top_modes_from_matdb_values_alone() {
        use fs_blake3::hash_domain;
        use fs_evidence::ValidityDomain;
        use fs_matdb::{
            ClaimSet, InterpolationPolicy, MaterialCard, MaterialStateId, ObservationDataset,
            PropertyClaim, PropertyKey, PropertyValue, Provenance, QueryPoint, UncertaintyModel,
        };
        use fs_material::state_point::{
            MaterialPropertySelection, OrthotropicRequirementSet, PoissonReciprocityRule,
            resolve_orthotropic_elastic_state_point_from_reference_ratios,
        };
        use fs_qty::Dims;

        const DIMLESS: Dims = Dims([0, 0, 0, 0, 0, 0]);
        const PRESSURE: Dims = Dims([-1, 1, -2, 0, 0, 0]);
        const DENSITY: Dims = Dims([-3, 1, 0, 0, 0, 0]);

        let provenance = Provenance {
            source: "Forest Products Laboratory (2021), Wood Handbook, FPL-GTR-282, \
                     Chapter 5, Tables 5-1, 5-2, and 5-3a (Sitka spruce, 12% MC)"
                .to_string(),
            license: "Work-of-the-US-Government-Public-Use-Permitted".to_string(),
            artifact: None,
        };
        let mut db = ClaimSet::new();
        let observation = db
            .register_observation(ObservationDataset {
                specimen: "Sitka spruce clear straight-grained specimens, ~12% MC".to_string(),
                method: "FPL-GTR-282 chapter 5 tabulated averages".to_string(),
                artifact: hash_domain("fs-plate.demo", b"spruce-sitka-fpl-gtr282"),
                caveats: "E_L = 1.10 x bending MOE (shear-deflection correction); \
                          density = 1000 x SG x 1.12 at 12% MC"
                    .to_string(),
                provenance: provenance.clone(),
            })
            .expect("observation registers");
        let mut insert = |name: &str, dims: Dims, value: f64| {
            db.insert_claim(PropertyClaim {
                key: PropertyKey::new(name, dims),
                value: PropertyValue::Scalar { value, dims },
                validity: ValidityDomain::unconstrained().with("moisture_content", 12.0, 12.0),
                uncertainty: UncertaintyModel::Unstated,
                interpolation: InterpolationPolicy::ConstantWithinValidity,
                observations: vec![observation],
                provenance: provenance.clone(),
            })
            .expect("claim inserts through the fail-closed path");
        };
        // SI values of the committed seed rows: E_L = 1.10 * 10,800 MPa.
        insert("young_modulus_longitudinal", PRESSURE, 1.188e10);
        insert("er_over_el", DIMLESS, 0.078);
        insert("et_over_el", DIMLESS, 0.043);
        insert("glr_over_el", DIMLESS, 0.064);
        insert("glt_over_el", DIMLESS, 0.061);
        insert("grt_over_el", DIMLESS, 0.003);
        insert("nu_lr", DIMLESS, 0.372);
        insert("nu_lt", DIMLESS, 0.467);
        insert("nu_rt", DIMLESS, 0.435);
        insert("density", DENSITY, 448.0);

        let at_12pct = QueryPoint::new()
            .with("moisture_content", 12.0)
            .expect("finite query point");
        let card = MaterialCard::assemble(
            MaterialStateId {
                chemistry: "test-fixture: Sitka spruce source-table demo".into(),
                phase: "clear wood".into(),
                process: "FPL-GTR-282 transcription, 12% MC".into(),
                revision: 0,
            },
            db,
            vec![],
        )
        .unwrap();
        let material = resolve_orthotropic_elastic_state_point_from_reference_ratios(
            &card,
            &at_12pct,
            MaterialPropertySelection::SingleClaimOnly,
            1.0,
            OrthotropicRequirementSet::Full3d,
            PoissonReciprocityRule::MajorRatios,
        )
        .expect("all required sourced constants are present");
        for p in material.resolved().properties() {
            card.claims().verify_receipt(&p.answer().receipt).unwrap();
        }
        let rho = material.density_kg_m3();
        let law = material.law().expect("requested full 3-D law");
        let sec = PlateSection::orthotropic_qty(law, Length::new(0.003), Density::new(rho))
            .expect("section from db values");
        // Independent pre-adapter arithmetic is a test-only control. The
        // consuming path above obtains every value through the new adapter.
        let legacy_law = OrthotropicElastic::new(
            [1.188e10, 1.188e10 * 0.078, 1.188e10 * 0.043],
            [0.372, 0.467, 0.435],
            [1.188e10 * 0.064, 1.188e10 * 0.003, 1.188e10 * 0.061],
            1.0,
        )
        .unwrap();
        let legacy_sec =
            PlateSection::orthotropic_qty(&legacy_law, Length::new(0.003), Density::new(448.0))
                .unwrap();
        assert_eq!(sec.d.map(f64::to_bits), legacy_sec.d.map(f64::to_bits));
        assert_eq!(sec.density.to_bits(), legacy_sec.density.to_bits());
        assert_eq!(sec.thickness.to_bits(), legacy_sec.thickness.to_bits());

        // Guitar-top-proportioned SS rectangle, 0.5 m x 0.4 m x 3 mm.
        let (a, b) = (0.5, 0.4);
        let (nx, ny) = (20usize, 16usize);
        let mesh = PlateMesh::rectangle(a, b, nx, ny);
        let boundary = PlateMesh::rectangle_boundary(nx, ny);
        let model = assemble(
            &mesh,
            &sec,
            &boundary,
            &[],
            &AssemblyOptions {
                pretension: 0.0,
                support: EdgeSupport::SimplySupported,
            },
        )
        .expect("assemble");
        // Independent cross-check: the orthotropic Navier fundamental from
        // the SAME queried constants.
        let pi = std::f64::consts::PI;
        let (d11, d12, d22, d33) = (sec.d[0], sec.d[1], sec.d[4], sec.d[8]);
        let ma2 = 1.0 / (a * a);
        let nb2 = 1.0 / (b * b);
        let num = d11 * ma2 * ma2 + 2.0 * (d12 + 2.0 * d33) * ma2 * nb2 + d22 * nb2 * nb2;
        let w11 = pi * pi * (num / (rho * sec.thickness)).sqrt();
        let rep = modes(
            &model,
            (0.5 * w11 * w11, 1.5 * w11 * w11),
            &SliceOptions::default(),
        )
        .expect("modes");
        let legacy_model = assemble(
            &mesh,
            &legacy_sec,
            &boundary,
            &[],
            &AssemblyOptions {
                pretension: 0.0,
                support: EdgeSupport::SimplySupported,
            },
        )
        .unwrap();
        let legacy_rep = modes(
            &legacy_model,
            (0.5 * w11 * w11, 1.5 * w11 * w11),
            &SliceOptions::default(),
        )
        .unwrap();
        let old_bits: Vec<_> = legacy_rep
            .modes
            .iter()
            .map(|m| m.lambda.to_bits())
            .collect();
        assert_eq!(
            rep.modes
                .iter()
                .map(|m| m.lambda.to_bits())
                .collect::<Vec<_>>(),
            old_bits
        );
        println!(
            "{{\"suite\":\"irp-s0\",\"case\":\"FPL-adapter-bitwise-control\",\"old_section_d_bits\":{:?},\"old_mode_lambda_bits\":{:?},\"verdict\":\"pass\"}}",
            legacy_sec.d.map(f64::to_bits),
            old_bits
        );
        assert_eq!(rep.expected, 1, "isolated fundamental");
        let got = rep.modes[0].lambda.sqrt();
        let rel = (got - w11).abs() / w11;
        assert!(
            rel < 0.05,
            "db-driven FEM fundamental {got:.2} vs Navier {w11:.2} ({rel:.3})"
        );
        println!(
            "{{\"suite\":\"fs-plate\",\"case\":\"spruce-top-from-matdb\",\"source_pack\":\"spruce-sitka-fpl-gtr282\",\"f1_hz\":{:.2},\"navier_hz\":{:.2},\"rel_err\":{rel:.4},\"receipts_verified\":10,\"verdict\":\"pass\"}}",
            got / (2.0 * pi),
            w11 / (2.0 * pi)
        );
    }

    #[test]
    fn structured_equivalent_reproduces_rectangle_bitwise() {
        let (a, b) = (0.6, 0.4);
        let (nx, ny) = (12, 10);
        let rect = PlateMesh::rectangle(a, b, nx, ny);
        let equiv = PlateMesh::structured_equivalent(a, b, nx, ny).expect("structured equivalent");

        assert_eq!(rect.nodes.len(), equiv.nodes.len());
        assert_eq!(rect.tris.len(), equiv.tris.len());
        for (i, (&n1, &n2)) in rect.nodes.iter().zip(equiv.nodes.iter()).enumerate() {
            assert_eq!(
                n1.0.to_bits(),
                n2.0.to_bits(),
                "node {i} x-coord bitwise identical"
            );
            assert_eq!(
                n1.1.to_bits(),
                n2.1.to_bits(),
                "node {i} y-coord bitwise identical"
            );
        }
        for (i, (&t1, &t2)) in rect.tris.iter().zip(equiv.tris.iter()).enumerate() {
            assert_eq!(t1, t2, "triangle {i} connectivity bitwise identical");
        }

        // Boundary node extraction matches rectangle_boundary
        let mut b_rect = PlateMesh::rectangle_boundary(nx, ny);
        b_rect.sort_unstable();
        b_rect.dedup();
        let b_auto = equiv.boundary_nodes();
        assert_eq!(
            b_rect, b_auto,
            "extracted boundary matches rectangle boundary"
        );

        let sec = steel_section();
        let model_rect = assemble(
            &rect,
            &sec,
            &b_rect,
            &[],
            &AssemblyOptions {
                pretension: 0.0,
                support: EdgeSupport::SimplySupported,
            },
        )
        .expect("assemble rect");
        let model_equiv = assemble(
            &equiv,
            &sec,
            &b_auto,
            &[],
            &AssemblyOptions {
                pretension: 0.0,
                support: EdgeSupport::SimplySupported,
            },
        )
        .expect("assemble equiv");

        assert_eq!(model_rect.free, model_equiv.free);
        let rep_rect =
            modes(&model_rect, (100.0, 10000.0), &SliceOptions::default()).expect("modes rect");
        let rep_equiv =
            modes(&model_equiv, (100.0, 10000.0), &SliceOptions::default()).expect("modes equiv");

        assert_eq!(rep_rect.modes.len(), rep_equiv.modes.len());
        for (i, (m1, m2)) in rep_rect
            .modes
            .iter()
            .zip(rep_equiv.modes.iter())
            .enumerate()
        {
            assert_eq!(
                m1.lambda.to_bits(),
                m2.lambda.to_bits(),
                "mode {i} eigenvalue bitwise identical between rectangle and unstructured admission"
            );
        }
    }

    #[test]
    fn soundboard_chart_and_guitar_top_modes() {
        let sec = steel_section();
        let mesh = triangulate_soundboard(0.50, 0.38, 0.24, 0.28, 16, 12).expect("soundboard mesh");
        let chart = PlateChart::from_mesh(mesh, sec).expect("soundboard chart");

        assert!(
            chart.area() > 0.05 && chart.area() < 0.25,
            "soundboard area in realistic acoustic envelope"
        );
        assert!(
            !chart.boundary_nodes.is_empty(),
            "boundary nodes identified"
        );

        let model = chart
            .assemble(
                &[],
                &AssemblyOptions {
                    pretension: 0.0,
                    support: EdgeSupport::Clamped,
                },
            )
            .expect("assemble soundboard chart");

        let rep = modes(&model, (100.0, 20_000_000.0), &SliceOptions::default()).expect("modes");
        assert!(rep.modes.len() >= 3, "multiple modes found in window");
        for mode in &rep.modes {
            assert!(mode.lambda > 0.0, "eigenvalues positive for clamped plate");
        }
    }

    #[test]
    fn unstructured_admission_falsifiers_and_refusals() {
        // Inverted triangle (CW winding)
        let nodes = vec![(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)];
        let cw_tris = vec![[0, 2, 1]];
        assert!(matches!(
            PlateMesh::from_unstructured(nodes.clone(), cw_tris),
            Err(PlateError::DegenerateElement { .. })
        ));

        // Collinear / degenerate triangle
        let col_nodes = vec![(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)];
        let col_tris = vec![[0, 1, 2]];
        assert!(matches!(
            PlateMesh::from_unstructured(col_nodes, col_tris),
            Err(PlateError::DegenerateElement { .. })
        ));

        // Non-finite node coordinate
        let nan_nodes = vec![(f64::NAN, 0.0), (1.0, 0.0), (0.0, 1.0)];
        let valid_tris = vec![[0, 1, 2]];
        assert!(matches!(
            PlateMesh::from_unstructured(nan_nodes, valid_tris.clone()),
            Err(PlateError::DegenerateElement { .. })
        ));

        // Out-of-bounds node index
        let oob_tris = vec![[0, 1, 99]];
        assert!(matches!(
            PlateMesh::from_unstructured(nodes, oob_tris),
            Err(PlateError::BadBoundary { .. })
        ));
    }

    #[test]
    fn named_refusals_fire() {
        // Degenerate element.
        let x = [0.0, 1.0, 2.0];
        let y = [0.0, 0.0, 0.0];
        let sec = steel_section();
        assert!(matches!(
            dkt_stiffness(&x, &y, &sec.d, 7),
            Err(PlateError::DegenerateElement { element: 7, .. })
        ));
        // Bad section.
        assert!(matches!(
            PlateSection::isotropic(200e9, 0.3, -1.0, 7800.0),
            Err(PlateError::BadSection { .. })
        ));
        // Bad stiffener.
        let mesh = PlateMesh::rectangle(1.0, 1.0, 2, 2);
        let boundary = PlateMesh::rectangle_boundary(2, 2);
        let bad = Stiffener {
            nodes: vec![0, 99],
            e: 1.0,
            g: 1.0,
            area: 1.0,
            inertia: 1.0,
            torsion: 1.0,
            eccentricity: 0.0,
            density: 1.0,
        };
        let err = assemble(
            &mesh,
            &sec,
            &boundary,
            &[bad],
            &AssemblyOptions {
                pretension: 0.0,
                support: EdgeSupport::SimplySupported,
            },
        )
        .unwrap_err();
        assert!(err.to_string().contains("FS-PLATE-BAD-STIFFENER"));
    }
}
