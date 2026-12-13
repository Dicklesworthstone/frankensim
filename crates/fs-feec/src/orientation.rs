//! Explicit primal/dual, straight/twisted orientation, and boundary trace contracts.
//!
//! Differential forms in exterior calculus carry two orthogonal orientation tags
//! beyond their degree `k`:
//!
//! - [`FormKind`]: primal (living on the primal mesh complex) vs. dual (living on
//!   the dual complex / test-functional space).
//! - [`FormOrientation`]: straight (inner-oriented / ordinary forms such as
//!   temperature `T`, electric field `E`, magnetic flux `B`) vs. twisted
//!   (outer-oriented / pseudo-forms such as heat flux `q`, current `J`,
//!   charge/mass density `rho`).
//!
//! Under an improper coordinate reflection (`det J < 0`), straight forms pull back
//! with sign `+1` while twisted forms flip sign `-1`. The Hodge star maps a
//! primal `k`-form to a dual `(n - k)`-form and ALWAYS flips straight/twisted
//! orientation (`(Primal, Straight, k) <-> (Dual, Twisted, n - k)`).
//!
//! Boundary trace helpers verify discrete Stokes / divergence orientation
//! coherence directly against [`TriComplex2::boundary_trace`] (2-D) and the
//! geometrically oriented [`TetComplex::d2`] boundary (3-D).

use crate::weighted::WeightedError;
use crate::whitney::{ElementGeometry, sort_parity};
use fs_rep_mesh::{TetComplex, TriComplex2};

/// Whether a cochain lives on the primal cell complex or on its dual / test space.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FormKind {
    /// Primal cochain attached directly to primal `k`-cells.
    Primal,
    /// Dual cochain / test functional attached to dual `(n - k)`-cells.
    Dual,
}

/// Inner (straight) vs. outer (twisted / pseudo-form) orientation parity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FormOrientation {
    /// Ordinary / inner-oriented differential form (invariant under ambient
    /// orientation reversal: reflection sign `+1`).
    Straight,
    /// Pseudo-form / outer-oriented density or flux (flips sign under ambient
    /// orientation reversal: reflection sign `-1`).
    Twisted,
}

/// Canonical boundary-trace pullback convention for a form degree and orientation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TraceConvention {
    /// Pointwise evaluation on boundary vertices (`0`-forms).
    VertexValue,
    /// Tangential line integral along oriented boundary edges (straight `1`-forms).
    TangentialLine,
    /// Normal flux across codimension-1 boundary cells (`2`-forms in 3-D,
    /// twisted `1`-forms in 2-D).
    NormalFlux,
    /// Top-degree volume density (`n`-forms; no codimension-1 boundary trace).
    VolumeDensity,
}

/// Checked orientation and boundary-trace contract for a discrete differential form.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct OrientationContract {
    domain_dim: u8,
    degree: u8,
    kind: FormKind,
    orientation: FormOrientation,
    trace: TraceConvention,
}

impl OrientationContract {
    /// Construct and validate an explicit orientation and trace contract.
    ///
    /// Admits 2-D and 3-D complexes (`domain_dim` in `{2, 3}`), `degree <= domain_dim`,
    /// and trace conventions compatible with `(domain_dim, degree, orientation)`.
    pub fn new(
        domain_dim: u8,
        degree: u8,
        kind: FormKind,
        orientation: FormOrientation,
        trace: TraceConvention,
    ) -> Result<Self, WeightedError> {
        if !matches!(domain_dim, 2 | 3) {
            return Err(WeightedError::InvalidGeometry {
                cell: 0,
                reason: "orientation contract supports only 2-D and 3-D complexes",
            });
        }
        if degree > domain_dim {
            return Err(WeightedError::InvalidDegree(degree));
        }
        let expected = canonical_trace(domain_dim, degree, orientation);
        if trace != expected {
            return Err(WeightedError::InvalidGeometry {
                cell: 0,
                reason: "trace convention disagrees with form dimension, degree, and orientation",
            });
        }
        Ok(Self {
            domain_dim,
            degree,
            kind,
            orientation,
            trace,
        })
    }

    /// Canonical primal straight `k`-form on a `domain_dim`-complex.
    pub fn primal_straight(domain_dim: u8, degree: u8) -> Result<Self, WeightedError> {
        let trace = canonical_trace(domain_dim, degree, FormOrientation::Straight);
        Self::new(
            domain_dim,
            degree,
            FormKind::Primal,
            FormOrientation::Straight,
            trace,
        )
    }

    /// Canonical primal twisted `k`-form on a `domain_dim`-complex.
    pub fn primal_twisted(domain_dim: u8, degree: u8) -> Result<Self, WeightedError> {
        let trace = canonical_trace(domain_dim, degree, FormOrientation::Twisted);
        Self::new(
            domain_dim,
            degree,
            FormKind::Primal,
            FormOrientation::Twisted,
            trace,
        )
    }

    /// Canonical dual twisted `k`-form on a `domain_dim`-complex.
    pub fn dual_twisted(domain_dim: u8, degree: u8) -> Result<Self, WeightedError> {
        let trace = canonical_trace(domain_dim, degree, FormOrientation::Twisted);
        Self::new(
            domain_dim,
            degree,
            FormKind::Dual,
            FormOrientation::Twisted,
            trace,
        )
    }

    /// Canonical dual straight `k`-form on a `domain_dim`-complex.
    pub fn dual_straight(domain_dim: u8, degree: u8) -> Result<Self, WeightedError> {
        let trace = canonical_trace(domain_dim, degree, FormOrientation::Straight);
        Self::new(
            domain_dim,
            degree,
            FormKind::Dual,
            FormOrientation::Straight,
            trace,
        )
    }

    /// Topological dimension of the underlying complex (`2` or `3`).
    #[must_use]
    pub const fn domain_dim(self) -> u8 {
        self.domain_dim
    }

    /// Form degree `k` (`0..=domain_dim`).
    #[must_use]
    pub const fn degree(self) -> u8 {
        self.degree
    }

    /// Primal vs. dual complex membership.
    #[must_use]
    pub const fn kind(self) -> FormKind {
        self.kind
    }

    /// Straight (inner) vs. twisted (outer) orientation.
    #[must_use]
    pub const fn orientation(self) -> FormOrientation {
        self.orientation
    }

    /// Boundary-trace pullback convention.
    #[must_use]
    pub const fn trace(self) -> TraceConvention {
        self.trace
    }

    /// Sign factor under an improper coordinate reflection (`det J < 0`):
    /// `+1` for straight forms, `-1` for twisted forms.
    #[must_use]
    pub const fn reflection_sign(self) -> i8 {
        match self.orientation {
            FormOrientation::Straight => 1,
            FormOrientation::Twisted => -1,
        }
    }

    /// Image of this contract under the discrete Hodge star:
    /// swaps `Primal <-> Dual`, flips `Straight <-> Twisted`, and maps
    /// degree `k -> domain_dim - k`. Strictly involutive (`c.hodge_dual().hodge_dual() == c`).
    #[must_use]
    pub const fn hodge_dual(self) -> Self {
        let degree = self.domain_dim - self.degree;
        let kind = match self.kind {
            FormKind::Primal => FormKind::Dual,
            FormKind::Dual => FormKind::Primal,
        };
        let orientation = match self.orientation {
            FormOrientation::Straight => FormOrientation::Twisted,
            FormOrientation::Twisted => FormOrientation::Straight,
        };
        let trace = canonical_trace(self.domain_dim, degree, orientation);
        Self {
            domain_dim: self.domain_dim,
            degree,
            kind,
            orientation,
            trace,
        }
    }

    /// Image of this contract under the exterior derivative `d_k`:
    /// preserves `Primal`/`Dual` and `Straight`/`Twisted` while incrementing `k -> k + 1`.
    pub fn exterior_derivative(self) -> Result<Self, WeightedError> {
        if self.degree >= self.domain_dim {
            return Err(WeightedError::InvalidDegree(self.degree.saturating_add(1)));
        }
        let degree = self.degree + 1;
        let trace = canonical_trace(self.domain_dim, degree, self.orientation);
        Ok(Self {
            domain_dim: self.domain_dim,
            degree,
            kind: self.kind,
            orientation: self.orientation,
            trace,
        })
    }

    /// Verify that a Galerkin bilinear pairing `⟨test, ★ trial⟩` is orientation-consistent:
    /// same complex dimension, same primal degree, same `FormKind`, and same `FormOrientation`
    /// so that `test ∧ ★ trial` is a twisted top-degree density whose integral over an
    /// outer-oriented volume is invariant under ambient orientation flips.
    pub fn verify_galerkin_pairing(self, test: Self) -> Result<(), WeightedError> {
        if self.domain_dim != test.domain_dim
            || self.degree != test.degree
            || self.kind != test.kind
            || self.orientation != test.orientation
        {
            return Err(WeightedError::InvalidGeometry {
                cell: 0,
                reason: "Galerkin trial and test orientation contracts do not match",
            });
        }
        Ok(())
    }
}

const fn canonical_trace(
    domain_dim: u8,
    degree: u8,
    orientation: FormOrientation,
) -> TraceConvention {
    match (domain_dim, degree, orientation) {
        (_, 0, _) => TraceConvention::VertexValue,
        (2, 1, FormOrientation::Straight) | (3, 1, _) => TraceConvention::TangentialLine,
        (2, 1, FormOrientation::Twisted) | (3, 2, _) => TraceConvention::NormalFlux,
        _ => TraceConvention::VolumeDensity,
    }
}

/// Executable discrete Stokes / boundary-trace coherence report.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TraceSignReport {
    /// Topological dimension of the complex (`2` or `3`).
    pub domain_dim: u8,
    /// Number of codimension-1 boundary cells carrying nonzero net trace sign.
    pub boundary_cell_count: usize,
    /// Number of interior codimension-1 cells whose opposite face/tet incidences cancelled.
    pub cancelled_interior_count: usize,
    /// Oriented sum over boundary cells: `∑_{∂Ω} sign(e) α[e]`.
    pub boundary_integral: f64,
    /// Oriented sum over top cells: `∑_{Ω} orient(c) (d α)[c]`.
    pub interior_d_integral: f64,
    /// Absolute Stokes discrepancy `|boundary_integral - interior_d_integral|`.
    pub stokes_residual: f64,
}

/// Verify discrete 2-D Stokes orientation coherence `∫_{∂Ω} α = ∫_Ω d₁α` on `TriComplex2`.
///
/// Uses [`TriComplex2::boundary_trace`] to read the selected-side oriented boundary
/// edges and compares their signed trace sum against the exact face sum of `d1(alpha)`.
pub fn verify_stokes_trace_2d(
    complex: &TriComplex2,
    one_cochain: &[f64],
) -> Result<TraceSignReport, WeightedError> {
    let n_edges = complex.edges().len();
    if one_cochain.len() != n_edges {
        return Err(WeightedError::InvalidGeometry {
            cell: 0,
            reason: "2-D 1-cochain length does not match complex edge count",
        });
    }
    if one_cochain.iter().any(|v| !v.is_finite()) {
        return Err(WeightedError::NonFiniteEntry);
    }
    let trace = complex
        .boundary_trace()
        .map_err(|_| WeightedError::InvalidGeometry {
            cell: 0,
            reason: "failed to extract oriented 2-D boundary trace",
        })?;
    let mut boundary_integral = 0.0_f64;
    for te in &trace.edges {
        let canonical = complex.edges()[te.global_edge];
        let sign = if te.oriented_vertices == canonical {
            1.0_f64
        } else {
            -1.0_f64
        };
        boundary_integral += sign * one_cochain[te.global_edge];
    }
    let d1 = complex.d1();
    let mut interior_d_integral = 0.0_f64;
    for row in &d1.rows {
        for &(edge, sign) in row {
            interior_d_integral += f64::from(sign) * one_cochain[edge];
        }
    }
    let stokes_residual = (boundary_integral - interior_d_integral).abs();
    if !stokes_residual.is_finite() {
        return Err(WeightedError::NonFiniteEntry);
    }
    let boundary_cell_count = trace.edges.len();
    let cancelled_interior_count = n_edges.saturating_sub(boundary_cell_count);
    Ok(TraceSignReport {
        domain_dim: 2,
        boundary_cell_count,
        cancelled_interior_count,
        boundary_integral,
        interior_d_integral,
        stokes_residual,
    })
}

/// Verify discrete 3-D Gauss/Stokes orientation coherence `∫_{∂Ω} β = ∫_Ω d₂β` on `TetComplex`.
///
/// Accounts for each tetrahedron's geometric orientation relative to `d2`'s
/// canonically sorted vertex ordering (`sign(vol_signed[m]) * sort_parity(tet)`),
/// verifies that every interior face cancels cleanly (`net_sign == 0`) and every
/// boundary face carries unit sign `±1`, and compares the boundary flux integral
/// against the signed volume sum of `d2(beta)`.
pub fn verify_stokes_trace_3d(
    complex: &TetComplex,
    geo: &ElementGeometry,
    two_cochain: &[f64],
) -> Result<TraceSignReport, WeightedError> {
    let n_faces = complex.faces.len();
    let n_tets = complex.tets.len();
    if geo.vol_signed.len() != n_tets {
        return Err(WeightedError::InvalidGeometry {
            cell: 0,
            reason: "3-D geometry array length does not match tetrahedra",
        });
    }
    if two_cochain.len() != n_faces {
        return Err(WeightedError::InvalidGeometry {
            cell: 0,
            reason: "3-D 2-cochain length does not match complex face count",
        });
    }
    if two_cochain.iter().any(|v| !v.is_finite()) {
        return Err(WeightedError::NonFiniteEntry);
    }
    for (cell, tet) in complex.tets.iter().enumerate() {
        for i in 0..4 {
            if tet[i] as usize >= complex.vertex_count || tet[..i].contains(&tet[i]) {
                return Err(WeightedError::InvalidGeometry {
                    cell,
                    reason: "tetrahedron vertex is missing or repeated in Stokes trace check",
                });
            }
            let mut tri = [0u32; 3];
            let mut k = 0;
            for (j, &vert) in tet.iter().enumerate() {
                if j != i {
                    tri[k] = vert;
                    k += 1;
                }
            }
            tri.sort_unstable();
            if complex.faces.binary_search(&tri).is_err() {
                return Err(WeightedError::InvalidGeometry {
                    cell,
                    reason: "tetrahedron face is missing from canonical table in Stokes trace check",
                });
            }
        }
    }

    let d2 = complex.d2();
    let mut face_net_sign = vec![0i32; n_faces];
    let mut face_incidence_count = vec![0u32; n_faces];
    let mut interior_d_integral = 0.0_f64;

    for (cell, (tet, row)) in complex.tets.iter().zip(&d2.rows).enumerate() {
        let vol = geo.vol_signed[cell];
        if !vol.is_finite() || vol == 0.0 {
            return Err(WeightedError::InvalidGeometry {
                cell,
                reason: "degenerate or nonfinite tetrahedron volume in Stokes trace check",
            });
        }
        // Geometric orientation of the sorted vertex order used by `d2()`:
        // `vol_signed` is det(stored)/6; multiplying by `sort_parity` yields
        // the sign of det(sorted)/6, so adjacent tets cancel on shared faces.
        let orient: i32 = if vol * sort_parity(*tet) > 0.0 { 1 } else { -1 };
        let mut cell_div = 0.0_f64;
        for &(face, sign) in row {
            let signed = orient * i32::from(sign);
            face_net_sign[face] += signed;
            face_incidence_count[face] += 1;
            cell_div += f64::from(sign) * two_cochain[face];
        }
        interior_d_integral += f64::from(orient) * cell_div;
    }

    let mut boundary_cell_count = 0usize;
    let mut cancelled_interior_count = 0usize;
    let mut boundary_integral = 0.0_f64;
    for (face, (&net, &count)) in face_net_sign.iter().zip(&face_incidence_count).enumerate() {
        if count == 0 {
            continue;
        }
        if count == 2 && net == 0 {
            cancelled_interior_count += 1;
        } else if count == 1 && (net == 1 || net == -1) {
            boundary_cell_count += 1;
            boundary_integral += f64::from(net) * two_cochain[face];
        } else {
            return Err(WeightedError::InvalidGeometry {
                cell: face,
                reason: "non-manifold or incoherently oriented 3-D face in Stokes trace check",
            });
        }
    }

    let stokes_residual = (boundary_integral - interior_d_integral).abs();
    if !stokes_residual.is_finite() {
        return Err(WeightedError::NonFiniteEntry);
    }
    Ok(TraceSignReport {
        domain_dim: 3,
        boundary_cell_count,
        cancelled_interior_count,
        boundary_integral,
        interior_d_integral,
        stokes_residual,
    })
}
