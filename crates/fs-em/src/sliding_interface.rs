//! Equivariant electromagnetic sliding interface with disjoint compatibility &
//! conservation receipts, exact P1 mortar projection, harmonic/Fourier airgap
//! transfer, A-005 Bloch sector-symmetry legality admission (`fs-symmetry`),
//! and Arkkio/Maxwell airgap torque transfer
//! (`frankensim-ext-sliding-interface-auh5`, `e4.sliding_interface`).
//!
//! **Key architectural discipline (PO-9 / TC02):**
//! Sheaf trace compatibility (`||u_r - T(theta) u_s||`) and interface physical
//! conservation (`<M_r T u_s, q_r> == <u_s, M_s T* q_r>`, normal flux, zero
//! spurious interface power, discrete GCL) are evaluated through DISJOINT paths
//! and reported separately inside [`InterfaceReceipt`]. Orientation sign is
//! stored explicitly (`+1` or `-1`) and never silently inferred.

#![forbid(unsafe_code)]

use core::fmt;
use std::f64::consts::TAU;

use fs_math::det;
use fs_symmetry::{
    ComplexSectorPhase, SectorRepresentationReport, SymmetryError, bloch_cyclic_residual,
    representation_residual_check,
};

use crate::moving_conductor::MU_0_H_M;

/// Maximum number of circumferential nodes on either side of a sliding interface.
pub const MAX_SLIDING_NODES: usize = 2_048;

/// Explicit stored interface orientation sign (never inferred from mesh vertex order).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InterfaceOrientation {
    /// Positive counter-clockwise (+z normal) orientation (`+1`).
    Positive,
    /// Reversed clockwise orientation (`-1`).
    Negative,
}

impl InterfaceOrientation {
    /// Unit orientation multiplier (`+1.0` or `-1.0`).
    #[must_use]
    pub const fn sign(self) -> f64 {
        match self {
            Self::Positive => 1.0,
            Self::Negative => -1.0,
        }
    }
}

/// Discretization lane used by a [`SlidingInterface`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlidingLane {
    /// Exact analytical P1 piecewise-linear mortar L2 projection `T(theta) = M_r^-1 B_rs(theta)`
    /// with conservation-exact dual adjoint `T*(theta) = M_s^-1 B_rs(theta)^T` for general
    /// non-matching circular meshes.
    MortarL2,
    /// Band-limited circular Fourier/harmonic airgap lane with exact analytic phase shift
    /// `e^{-i m theta}` up to `max_harmonic`.
    HarmonicFourier {
        /// Maximum spatial harmonic order `M >= 1` (`2*M < min(n_s, n_r)`).
        max_harmonic: usize,
    },
}

/// Typed refusal surface for sliding electromagnetic interfaces, symmetry admission, and audits.
#[derive(Debug, Clone, PartialEq)]
pub enum SlidingInterfaceError {
    /// Invalid, empty, unsorted, non-finite, or out-of-budget geometry/parameter.
    InvalidInput(&'static str),
    /// Field vector length did not match static or rotating trace node count.
    LengthMismatch {
        /// Expected node count.
        expected: usize,
        /// Actual vector length.
        found: usize,
    },
    /// Underlying `fs-symmetry` kernel failure.
    Symmetry(SymmetryError),
    /// A-005 illegal sector-symmetry reduction caught by `fs-symmetry` representation residual.
    IllegalSectorSymmetry {
        /// Observed spectral representation residual outside declared legal harmonics.
        relative_residual: f64,
        /// Dominant symmetry-breaking harmonic order (if nonzero).
        dominant_forbidden_harmonic: Option<usize>,
        /// Admitted relative tolerance ceiling.
        tolerance: f64,
    },
    /// Spurious interface power injection detected by the disjoint PO-9 conservation audit.
    SpuriousPowerDetected {
        /// Signed interface power discrepancy `P_rotor - P_stator` [W].
        power_defect_w: f64,
        /// Admitted power tolerance [W].
        tolerance_w: f64,
        /// Rotating-side node index with the largest localized power-density defect.
        worst_node: usize,
    },
    /// Cooperative cancellation observed before completion.
    Cancelled,
}

impl fmt::Display for SlidingInterfaceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "sliding interface error: {self:?}")
    }
}

impl std::error::Error for SlidingInterfaceError {}

impl From<SymmetryError> for SlidingInterfaceError {
    fn from(value: SymmetryError) -> Self {
        Self::Symmetry(value)
    }
}

/// Discretized 1-D periodic circular airgap trace mesh (static or rotating side).
#[derive(Debug, Clone, PartialEq)]
pub struct CircularTraceMesh {
    /// Strictly increasing circumferential angles in `[0, 2*pi)` [rad].
    angles_rad: Vec<f64>,
    /// Airgap circle radius `R` [m].
    radius_m: f64,
    /// Per-segment arc lengths `ds[i] = R * delta_phi[i]` [m].
    arc_lengths_m: Vec<f64>,
    /// Consistent P1 cyclic tridiagonal mass diagonal `M[i, i]` [m].
    mass_diag: Vec<f64>,
    /// Consistent P1 cyclic tridiagonal mass off-diagonal `M[i, (i+1)%n]` [m].
    mass_off: Vec<f64>,
    /// True when the mesh nodes are uniform to `< 1e-11` rad.
    is_uniform: bool,
}

impl CircularTraceMesh {
    /// Construct a uniform circular trace mesh with `n` equally spaced nodes `2*pi*i/n`.
    pub fn uniform(n: usize, radius_m: f64) -> Result<Self, SlidingInterfaceError> {
        if !(3..=MAX_SLIDING_NODES).contains(&n) {
            return Err(SlidingInterfaceError::InvalidInput(
                "circular trace node count must lie in 3..=MAX_SLIDING_NODES",
            ));
        }
        let angles: Vec<f64> = (0..n).map(|i| TAU * (i as f64) / (n as f64)).collect();
        Self::from_angles(angles, radius_m)
    }

    /// Construct a general (potentially non-uniform) periodic circular trace mesh from
    /// strictly increasing node angles in `[0, 2*pi)` [rad].
    pub fn from_angles(angles_rad: Vec<f64>, radius_m: f64) -> Result<Self, SlidingInterfaceError> {
        let n = angles_rad.len();
        if !(3..=MAX_SLIDING_NODES).contains(&n) {
            return Err(SlidingInterfaceError::InvalidInput(
                "circular trace node count must lie in 3..=MAX_SLIDING_NODES",
            ));
        }
        if !radius_m.is_finite() || radius_m <= 0.0 {
            return Err(SlidingInterfaceError::InvalidInput(
                "radius_m must be finite positive",
            ));
        }
        for i in 0..n {
            let a = angles_rad[i];
            if !a.is_finite() || !(0.0..TAU).contains(&a) {
                return Err(SlidingInterfaceError::InvalidInput(
                    "trace angles must be finite and lie in [0, 2*pi)",
                ));
            }
            if i > 0 && a <= angles_rad[i - 1] + 1.0e-12 {
                return Err(SlidingInterfaceError::InvalidInput(
                    "trace angles must be strictly increasing",
                ));
            }
        }
        let mut arc_lengths_m = Vec::with_capacity(n);
        let expected_dphi = TAU / (n as f64);
        let mut is_uniform = angles_rad[0].abs() <= 1.0e-11;
        for i in 0..n {
            let dphi = if i + 1 < n {
                angles_rad[i + 1] - angles_rad[i]
            } else {
                TAU - angles_rad[i] + angles_rad[0]
            };
            if dphi <= 1.0e-12 {
                return Err(SlidingInterfaceError::InvalidInput(
                    "degenerate zero-length circular arc segment",
                ));
            }
            if (dphi - expected_dphi).abs() > 1.0e-11 {
                is_uniform = false;
            }
            arc_lengths_m.push(radius_m * dphi);
        }
        let mut mass_diag = Vec::with_capacity(n);
        let mut mass_off = Vec::with_capacity(n);
        for i in 0..n {
            let prev = if i == 0 { n - 1 } else { i - 1 };
            mass_diag.push((arc_lengths_m[prev] + arc_lengths_m[i]) / 3.0);
            mass_off.push(arc_lengths_m[i] / 6.0);
        }
        Ok(Self {
            angles_rad,
            radius_m,
            arc_lengths_m,
            mass_diag,
            mass_off,
            is_uniform,
        })
    }

    /// Number of trace nodes.
    #[must_use]
    pub fn len(&self) -> usize {
        self.angles_rad.len()
    }

    /// Always false for a valid trace mesh (`len >= 3`).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.angles_rad.is_empty()
    }

    /// Node angles in `[0, 2*pi)` [rad].
    #[must_use]
    pub fn angles_rad(&self) -> &[f64] {
        &self.angles_rad
    }

    /// Airgap circle radius `R` [m].
    #[must_use]
    pub const fn radius_m(&self) -> f64 {
        self.radius_m
    }

    /// Whether the mesh is uniform (`phi_i = 2*pi*i/n`).
    #[must_use]
    pub const fn is_uniform(&self) -> bool {
        self.is_uniform
    }

    /// Total discretized circumference `sum_i ds_i` [m].
    #[must_use]
    pub fn total_circumference_m(&self) -> f64 {
        self.arc_lengths_m.iter().sum()
    }

    /// Apply consistent P1 periodic mass matrix `y = M * x`.
    pub fn apply_mass(&self, x: &[f64]) -> Result<Vec<f64>, SlidingInterfaceError> {
        let n = self.len();
        if x.len() != n {
            return Err(SlidingInterfaceError::LengthMismatch {
                expected: n,
                found: x.len(),
            });
        }
        let mut y = vec![0.0_f64; n];
        for i in 0..n {
            let prev = if i == 0 { n - 1 } else { i - 1 };
            let next = if i + 1 == n { 0 } else { i + 1 };
            y[i] = self.mass_off[prev] * x[prev]
                + self.mass_diag[i] * x[i]
                + self.mass_off[i] * x[next];
        }
        Ok(y)
    }

    /// Exact P1 boundary integral `int_0^{2pi} f(phi) R dphi = 1^T M f`.
    pub fn integrate(&self, f: &[f64]) -> Result<f64, SlidingInterfaceError> {
        let mf = self.apply_mass(f)?;
        Ok(mf.iter().sum())
    }

    /// Exact consistent P1 inner product `<a, M b> = int_0^{2pi} a(phi) b(phi) R dphi`.
    pub fn inner_product(&self, a: &[f64], b: &[f64]) -> Result<f64, SlidingInterfaceError> {
        if a.len() != self.len() {
            return Err(SlidingInterfaceError::LengthMismatch {
                expected: self.len(),
                found: a.len(),
            });
        }
        let mb = self.apply_mass(b)?;
        Ok(a.iter().zip(&mb).map(|(&x, &y)| x * y).sum())
    }

    /// Exact `O(n)` cyclic SPD tridiagonal solve `M x = rhs` via Sherman–Morrison over Thomas elimination.
    pub fn solve_mass(&self, rhs: &[f64]) -> Result<Vec<f64>, SlidingInterfaceError> {
        let n = self.len();
        if rhs.len() != n {
            return Err(SlidingInterfaceError::LengthMismatch {
                expected: n,
                found: rhs.len(),
            });
        }
        let b_wrap = self.mass_off[n - 1];
        let gamma = -self.mass_diag[0];
        let mut diag = self.mass_diag.clone();
        diag[0] -= gamma; // = 2 * mass_diag[0] > 0
        diag[n - 1] -= (b_wrap * b_wrap) / gamma; // = mass_diag[n-1] + b_wrap^2 / mass_diag[0] > 0

        let mut u = vec![0.0_f64; n];
        u[0] = gamma;
        u[n - 1] = b_wrap;

        let y = solve_tridiag_sym(&diag, &self.mass_off[..n - 1], rhs);
        let z = solve_tridiag_sym(&diag, &self.mass_off[..n - 1], &u);
        let v_dot_y = y[0] + (b_wrap / gamma) * y[n - 1];
        let v_dot_z = z[0] + (b_wrap / gamma) * z[n - 1];
        let factor = v_dot_y / (1.0 + v_dot_z);
        Ok(y.iter().zip(&z).map(|(&yi, &zi)| yi - factor * zi).collect())
    }
}

fn solve_tridiag_sym(diag: &[f64], off: &[f64], rhs: &[f64]) -> Vec<f64> {
    let n = diag.len();
    let mut d = diag.to_vec();
    let mut b = rhs.to_vec();
    for i in 1..n {
        let m = off[i - 1] / d[i - 1];
        d[i] -= m * off[i - 1];
        b[i] -= m * b[i - 1];
    }
    let mut x = vec![0.0_f64; n];
    x[n - 1] = b[n - 1] / d[n - 1];
    for i in (0..n - 1).rev() {
        x[i] = (b[i] - off[i] * x[i + 1]) / d[i];
    }
    x
}

fn wrap_angle(theta: f64) -> f64 {
    let r = theta.rem_euclid(TAU);
    if r >= TAU { 0.0 } else { r }
}

/// Exact analytical P1 mortar overlap matrix `B_rs(theta)` (`n_r x n_s` dense row-major):
/// `B_rs[j, i] = int_0^{2pi} N^r_j(phi - theta) * N^s_i(phi) * R dphi`
/// computed via exact periodic interval clipping + 2-point Gauss–Legendre quadrature (degree-3 exact
/// on affine-times-affine degree-2 integrands!).
fn build_exact_mortar_overlap(
    stator: &CircularTraceMesh,
    rotor: &CircularTraceMesh,
    theta_rad: f64,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<Vec<f64>, SlidingInterfaceError> {
    let ns = stator.len();
    let nr = rotor.len();
    let r = stator.radius_m();
    let mut b_mat = vec![0.0_f64; nr * ns];

    // Represent each segment a on stator as [s0, s1] in [0, 2*pi] (wrapping segment split into <= 2 pieces)
    // and each rotated rotor segment b as [r0, r1] in [0, 2*pi] (split if crossing 2*pi).
    let mut stator_segs: Vec<(usize, usize, f64, f64, f64, f64)> = Vec::with_capacity(ns + 1);
    for a in 0..ns {
        let a_next = (a + 1) % ns;
        let phi0 = stator.angles_rad[a];
        let dphi = stator.arc_lengths_m[a] / r;
        let phi1 = phi0 + dphi;
        if phi1 <= TAU + 1.0e-14 {
            stator_segs.push((a, a_next, phi0, phi1.min(TAU), phi0, dphi));
        } else {
            stator_segs.push((a, a_next, phi0, TAU, phi0, dphi));
            stator_segs.push((a, a_next, 0.0, phi1 - TAU, phi0 - TAU, dphi));
        }
    }

    let r_rot = rotor.radius_m();
    let mut rotor_segs: Vec<(usize, usize, f64, f64, f64, f64)> = Vec::with_capacity(nr + 1);
    for b in 0..nr {
        let b_next = (b + 1) % nr;
        let phi0 = wrap_angle(rotor.angles_rad[b] + theta_rad);
        let dphi = rotor.arc_lengths_m[b] / r_rot;
        let phi1 = phi0 + dphi;
        if phi1 <= TAU + 1.0e-14 {
            rotor_segs.push((b, b_next, phi0, phi1.min(TAU), phi0, dphi));
        } else {
            rotor_segs.push((b, b_next, phi0, TAU, phi0, dphi));
            rotor_segs.push((b, b_next, 0.0, phi1 - TAU, phi0 - TAU, dphi));
        }
    }

    let inv_sqrt3 = 1.0 / det::sqrt(3.0);
    let gl_pts = [-inv_sqrt3, inv_sqrt3];

    for &(b, b_next, rb0, rb1, r_origin, r_dphi) in &rotor_segs {
        if cancelled() {
            return Err(SlidingInterfaceError::Cancelled);
        }
        for &(a, a_next, sa0, sa1, s_origin, s_dphi) in &stator_segs {
            let lo = rb0.max(sa0);
            let hi = rb1.min(sa1);
            if hi <= lo + 1.0e-15 {
                continue;
            }
            let mid = 0.5 * (lo + hi);
            let half = 0.5 * (hi - lo);
            let w_arc = half * r; // weight * R dphi for each of the 2 GL points (weight = 1 each)
            for &xi in &gl_pts {
                let phi = mid + half * xi;
                let t_s = (phi - s_origin) / s_dphi;
                let t_r = (phi - r_origin) / r_dphi;
                let ns0 = 1.0 - t_s;
                let ns1 = t_s;
                let nr0 = 1.0 - t_r;
                let nr1 = t_r;
                b_mat[b * ns + a] += w_arc * nr0 * ns0;
                b_mat[b * ns + a_next] += w_arc * nr0 * ns1;
                b_mat[b_next * ns + a] += w_arc * nr1 * ns0;
                b_mat[b_next * ns + a_next] += w_arc * nr1 * ns1;
            }
        }
    }
    Ok(b_mat)
}

/// Localized gluing defect hotspot produced by the compatibility (cellular-sheaf) layer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GluingDefectHotspot {
    /// Rotating-side trace node index.
    pub rotating_node: usize,
    /// Angle on the rotating mesh [rad].
    pub angle_rad: f64,
    /// Signed trace mismatch `u_rotor[j] - (T u_stator)[j]`.
    pub signed_defect: f64,
    /// Absolute mismatch magnitude `|signed_defect|`.
    pub abs_defect: f64,
}

/// Compatibility-layer receipt (sheaf-style trace matching & hotspot localization, DISJOINT
/// from the conservation audit per PO-9).
#[derive(Debug, Clone, PartialEq)]
pub struct CompatibilityReceipt {
    /// Consistent P1 L2 norm of trace mismatch `||u_r - T(theta) u_s||_{M_r}`.
    pub trace_l2_mismatch: f64,
    /// Maximum pointwise trace mismatch `||u_r - T(theta) u_s||_inf`.
    pub trace_linf_mismatch: f64,
    /// Deterministically sorted top localized gluing hotspots (descending `abs_defect`, tie by node ID).
    pub hotspots: Vec<GluingDefectHotspot>,
}

/// Conservation-layer receipt (PO-9 / TC02: independently recomputed primal-dual adjointness,
/// constant preservation, normal flux balance, zero spurious interface power, and discrete GCL).
#[derive(Debug, Clone, PartialEq)]
pub struct ConservationReceipt {
    /// Primal-dual adjointness defect `|<M_r (T u_s), q_r> - <u_s, M_s (T* q_r)>|`.
    pub primal_dual_adjointness_defect: f64,
    /// Constant-mode preservation defect `||T(theta) 1 - 1||_inf`.
    pub constant_preservation_defect: f64,
    /// Normal flux balance defect `|int q_r ds - int (T* q_r) ds|`.
    pub normal_flux_defect: f64,
    /// Interface power balance defect `|P_rotor - P_stator|` [W].
    pub interface_power_defect_w: f64,
    /// Discrete Geometric Conservation Law defect `max(|sum M_s - 2piR|, |sum M_r - 2piR|) / (2piR)`.
    pub gcl_defect: f64,
    /// Audited lower inf-sup / norm-preservation stability estimate (`beta_inf_sup` on `T(theta)`).
    pub stability_inf_sup_estimate: f64,
}

/// Combined receipt emitted by [`SlidingInterface::transfer`] with strictly separated
/// compatibility and conservation ledgers (PO-9).
#[derive(Debug, Clone, PartialEq)]
pub struct InterfaceReceipt {
    /// Rotor mechanical rotation angle `theta` [rad].
    pub theta_rad: f64,
    /// Stored orientation sign (`+1.0` or `-1.0`).
    pub orientation_sign: f64,
    /// Discretization lane used (`MortarL2` or `HarmonicFourier`).
    pub lane: SlidingLane,
    /// Cellular-sheaf trace compatibility & hotspot localization.
    pub compatibility: CompatibilityReceipt,
    /// Disjoint physical conservation audit (adjointness, constants, flux, power, GCL).
    pub conservation: ConservationReceipt,
}

/// Equivariant circular electromagnetic sliding interface gluing a static stator trace
/// to a rotating rotor trace at mechanical angle `theta(t)`.
#[derive(Debug, Clone)]
pub struct SlidingInterface {
    static_trace: CircularTraceMesh,
    rotating_trace: CircularTraceMesh,
    orientation: InterfaceOrientation,
    axial_length_m: f64,
    lane: SlidingLane,
}

impl SlidingInterface {
    /// Construct a validated sliding interface sharing a common airgap radius `R`.
    pub fn new(
        static_trace: CircularTraceMesh,
        rotating_trace: CircularTraceMesh,
        orientation: InterfaceOrientation,
        axial_length_m: f64,
        lane: SlidingLane,
    ) -> Result<Self, SlidingInterfaceError> {
        if (static_trace.radius_m() - rotating_trace.radius_m()).abs()
            > 1.0e-12 * static_trace.radius_m().max(1.0)
        {
            return Err(SlidingInterfaceError::InvalidInput(
                "static and rotating traces must lie on the same airgap radius",
            ));
        }
        if !axial_length_m.is_finite() || axial_length_m <= 0.0 {
            return Err(SlidingInterfaceError::InvalidInput(
                "axial_length_m must be finite positive",
            ));
        }
        if let SlidingLane::HarmonicFourier { max_harmonic } = lane {
            if !static_trace.is_uniform() || !rotating_trace.is_uniform() {
                return Err(SlidingInterfaceError::InvalidInput(
                    "HarmonicFourier lane requires uniform circular trace meshes",
                ));
            }
            let min_n = static_trace.len().min(rotating_trace.len());
            if max_harmonic == 0 || 2 * max_harmonic >= min_n {
                return Err(SlidingInterfaceError::InvalidInput(
                    "HarmonicFourier max_harmonic must satisfy 1 <= max_harmonic < min(n_s, n_r) / 2",
                ));
            }
        }
        Ok(Self {
            static_trace,
            rotating_trace,
            orientation,
            axial_length_m,
            lane,
        })
    }

    /// Static trace mesh reference.
    #[must_use]
    pub fn static_trace(&self) -> &CircularTraceMesh {
        &self.static_trace
    }

    /// Rotating trace mesh reference.
    #[must_use]
    pub fn rotating_trace(&self) -> &CircularTraceMesh {
        &self.rotating_trace
    }

    /// Stored explicit orientation.
    #[must_use]
    pub const fn orientation(&self) -> InterfaceOrientation {
        self.orientation
    }

    /// Axial stack length `L_z` [m].
    #[must_use]
    pub const fn axial_length_m(&self) -> f64 {
        self.axial_length_m
    }

    /// Transfer a primal field `u_static` (`stator -> rotor`) and dual flux density `q_rotating`
    /// (`rotor -> stator`) at rotor angle `theta_rad`, returning `(u_transferred_to_rotor, q_adjoint_to_stator, InterfaceReceipt)`
    /// with strictly disjoint compatibility and conservation recomputations (PO-9).
    #[allow(clippy::too_many_arguments)]
    pub fn transfer(
        &self,
        u_static: &[f64],
        u_rotating_reference: Option<&[f64]>,
        q_rotating: &[f64],
        theta_rad: f64,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<(Vec<f64>, Vec<f64>, InterfaceReceipt), SlidingInterfaceError> {
        if cancelled() {
            return Err(SlidingInterfaceError::Cancelled);
        }
        if !theta_rad.is_finite() {
            return Err(SlidingInterfaceError::InvalidInput(
                "theta_rad must be finite",
            ));
        }
        let ns = self.static_trace.len();
        let nr = self.rotating_trace.len();
        if u_static.len() != ns {
            return Err(SlidingInterfaceError::LengthMismatch {
                expected: ns,
                found: u_static.len(),
            });
        }
        if q_rotating.len() != nr {
            return Err(SlidingInterfaceError::LengthMismatch {
                expected: nr,
                found: q_rotating.len(),
            });
        }
        if u_static.iter().any(|v| !v.is_finite()) || q_rotating.iter().any(|v| !v.is_finite()) {
            return Err(SlidingInterfaceError::InvalidInput(
                "interface field entries must be finite",
            ));
        }
        if let Some(ur) = u_rotating_reference {
            if ur.len() != nr {
                return Err(SlidingInterfaceError::LengthMismatch {
                    expected: nr,
                    found: ur.len(),
                });
            }
            if ur.iter().any(|v| !v.is_finite()) {
                return Err(SlidingInterfaceError::InvalidInput(
                    "u_rotating_reference entries must be finite",
                ));
            }
        }

        let (u_to_rotor, q_to_stator, const_defect, inf_sup_est) = match self.lane {
            SlidingLane::MortarL2 => {
                let b_rs = build_exact_mortar_overlap(
                    &self.static_trace,
                    &self.rotating_trace,
                    theta_rad,
                    cancelled,
                )?;
                // Primal transfer: M_r * u_r = B_rs * u_s
                let mut rhs_r = vec![0.0_f64; nr];
                let mut rhs_ones = vec![0.0_f64; nr];
                for j in 0..nr {
                    let row = &b_rs[j * ns..(j + 1) * ns];
                    let mut acc = 0.0_f64;
                    let mut one_acc = 0.0_f64;
                    for i in 0..ns {
                        acc += row[i] * u_static[i];
                        one_acc += row[i];
                    }
                    rhs_r[j] = acc;
                    rhs_ones[j] = one_acc;
                }
                let u_r = self.rotating_trace.solve_mass(&rhs_r)?;
                let t_ones = self.rotating_trace.solve_mass(&rhs_ones)?;
                let const_defect = t_ones
                    .iter()
                    .map(|&v| (v - 1.0).abs())
                    .fold(0.0_f64, f64::max);

                // Conservation-exact dual adjoint: M_s * q_s = B_rs^T * q_r
                let mut rhs_s = vec![0.0_f64; ns];
                for j in 0..nr {
                    let qj = q_rotating[j];
                    let row = &b_rs[j * ns..(j + 1) * ns];
                    for i in 0..ns {
                        rhs_s[i] += row[i] * qj;
                    }
                }
                let q_s = self.static_trace.solve_mass(&rhs_s)?;

                // Stability norm-retention estimate: honest un-clamped ratio ||T(theta) u_s||_{M_r} / ||u_s||_{M_s}
                // (provably <= 1 for exact L2 mortar projection; reporting un-clamped prevents masking instability).
                let norm_s = self
                    .static_trace
                    .inner_product(u_static, u_static)?
                    .max(0.0)
                    .sqrt();
                let norm_r = self.rotating_trace.inner_product(&u_r, &u_r)?.max(0.0).sqrt();
                let inf_sup = if norm_s > 1.0e-15 {
                    norm_r / norm_s
                } else {
                    1.0
                };
                (u_r, q_s, const_defect, inf_sup)
            }
            SlidingLane::HarmonicFourier { max_harmonic } => {
                let u_r = fourier_rotate_transfer(u_static, nr, max_harmonic, theta_rad);
                let ones = vec![1.0_f64; ns];
                let t_ones = fourier_rotate_transfer(&ones, nr, max_harmonic, theta_rad);
                let const_defect = t_ones
                    .iter()
                    .map(|&v| (v - 1.0).abs())
                    .fold(0.0_f64, f64::max);

                // Conservation-exact Fourier adjoint: M_s^{-1} T^T M_r on uniform rings
                // equals scaling by (M_r/M_s) in Fourier domain with exact opposite rotation (-theta)!
                let mr_q = self.rotating_trace.apply_mass(q_rotating)?;
                let adj_raw = fourier_rotate_adjoint_raw(&mr_q, ns, max_harmonic, theta_rad);
                let q_s = self.static_trace.solve_mass(&adj_raw)?;
                let norm_s = self
                    .static_trace
                    .inner_product(u_static, u_static)?
                    .max(0.0)
                    .sqrt();
                let norm_r = self.rotating_trace.inner_product(&u_r, &u_r)?.max(0.0).sqrt();
                let inf_sup = if norm_s > 1.0e-15 {
                    norm_r / norm_s
                } else {
                    1.0
                };
                (u_r, q_s, const_defect, inf_sup)
            }
        };

        // 1. COMPATIBILITY LAYER (sheaf-style trace matching & hotspot localization):
        let mut diff = vec![0.0_f64; nr];
        let mut hotspots = Vec::with_capacity(nr);
        let mut trace_linf = 0.0_f64;
        if let Some(ur_ref) = u_rotating_reference {
            for j in 0..nr {
                let d = ur_ref[j] - u_to_rotor[j];
                let ad = d.abs();
                diff[j] = d;
                trace_linf = trace_linf.max(ad);
                hotspots.push(GluingDefectHotspot {
                    rotating_node: j,
                    angle_rad: self.rotating_trace.angles_rad[j],
                    signed_defect: d,
                    abs_defect: ad,
                });
            }
            hotspots.sort_by(|a, b| {
                b.abs_defect
                    .total_cmp(&a.abs_defect)
                    .then_with(|| a.rotating_node.cmp(&b.rotating_node))
            });
        }
        let trace_l2 = self
            .rotating_trace
            .inner_product(&diff, &diff)?
            .max(0.0)
            .sqrt();
        let compatibility = CompatibilityReceipt {
            trace_l2_mismatch: trace_l2,
            trace_linf_mismatch: trace_linf,
            hotspots,
        };

        // 2. CONSERVATION LAYER (DISJOINT recomputation of adjointness, flux, power, GCL):
        let work_rotor = self.rotating_trace.inner_product(&u_to_rotor, q_rotating)?;
        let work_stator = self.static_trace.inner_product(u_static, &q_to_stator)?;
        let primal_dual_adjointness_defect = (work_rotor - work_stator).abs();

        let flux_rotor = self.rotating_trace.integrate(q_rotating)?;
        let flux_stator = self.static_trace.integrate(&q_to_stator)?;
        let normal_flux_defect = (flux_rotor - flux_stator).abs();

        let sign = self.orientation.sign();
        let p_rotor = sign * self.axial_length_m * work_rotor;
        let p_stator = sign * self.axial_length_m * work_stator;
        if !p_rotor.is_finite()
            || !p_stator.is_finite()
            || !primal_dual_adjointness_defect.is_finite()
            || !normal_flux_defect.is_finite()
        {
            return Err(SlidingInterfaceError::InvalidInput(
                "interface power or flux conservation terms overflowed finite range",
            ));
        }
        let interface_power_defect_w = (p_rotor - p_stator).abs();

        let exact_circ = TAU * self.static_trace.radius_m();
        let gcl_s = (self.static_trace.total_circumference_m() - exact_circ).abs() / exact_circ;
        let gcl_r = (self.rotating_trace.total_circumference_m() - exact_circ).abs() / exact_circ;
        let gcl_defect = gcl_s.max(gcl_r);

        let conservation = ConservationReceipt {
            primal_dual_adjointness_defect,
            constant_preservation_defect: const_defect,
            normal_flux_defect,
            interface_power_defect_w,
            gcl_defect,
            stability_inf_sup_estimate: inf_sup_est,
        };

        Ok((
            u_to_rotor,
            q_to_stator,
            InterfaceReceipt {
                theta_rad,
                orientation_sign: sign,
                lane: self.lane,
                compatibility,
                conservation,
            },
        ))
    }

    /// Independent PO-9 interface power audit checking supplied primal-rate/flux pairs on BOTH sides
    /// (`u_dot_stator, q_stator` vs `u_dot_rotor, q_rotor`) to detect and localize any spurious power
    /// injection (even when compatibility mismatch appears small).
    pub fn audit_interface_power_closure(
        &self,
        u_dot_stator: &[f64],
        q_stator: &[f64],
        u_dot_rotor: &[f64],
        q_rotor: &[f64],
        theta_rad: f64,
        power_tolerance_w: f64,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<f64, SlidingInterfaceError> {
        if cancelled() {
            return Err(SlidingInterfaceError::Cancelled);
        }
        if !power_tolerance_w.is_finite() || power_tolerance_w < 0.0 || !theta_rad.is_finite() {
            return Err(SlidingInterfaceError::InvalidInput(
                "power_tolerance_w must be finite non-negative and theta_rad finite",
            ));
        }
        if u_dot_stator.iter().any(|v| !v.is_finite())
            || q_stator.iter().any(|v| !v.is_finite())
            || u_dot_rotor.iter().any(|v| !v.is_finite())
            || q_rotor.iter().any(|v| !v.is_finite())
        {
            return Err(SlidingInterfaceError::InvalidInput(
                "interface power audit field entries must be finite",
            ));
        }
        let p_stator = self.orientation.sign()
            * self.axial_length_m
            * self.static_trace.inner_product(u_dot_stator, q_stator)?;
        let p_rotor = self.orientation.sign()
            * self.axial_length_m
            * self.rotating_trace.inner_product(u_dot_rotor, q_rotor)?;
        if !p_stator.is_finite() || !p_rotor.is_finite() {
            return Err(SlidingInterfaceError::InvalidInput(
                "interface power overflowed representable finite range",
            ));
        }
        let defect = p_rotor - p_stator;
        if !defect.is_finite() || defect.abs() > power_tolerance_w {
            // Localize worst rotating-side node from primal mismatch; if primal traces agree,
            // fall back to transferring the stator flux discrepancy onto the rotating side.
            let (u_dot_transferred, q_expected_stator, _) =
                self.transfer(u_dot_stator, None, q_rotor, theta_rad, cancelled)?;
            let mut worst_node = 0usize;
            let mut worst_val = -1.0_f64;
            for j in 0..self.rotating_trace.len() {
                let d = ((u_dot_rotor[j] - u_dot_transferred[j]) * q_rotor[j]).abs();
                if d > worst_val {
                    worst_val = d;
                    worst_node = j;
                }
            }
            if worst_val <= 1.0e-15 * defect.abs().max(1.0) {
                let dq_s: Vec<f64> = q_expected_stator
                    .iter()
                    .zip(q_stator)
                    .map(|(a, b)| a - b)
                    .collect();
                let (dq_r, _, _) = self.transfer(&dq_s, None, q_rotor, theta_rad, cancelled)?;
                worst_val = -1.0_f64;
                for j in 0..self.rotating_trace.len() {
                    let d = (u_dot_rotor[j] * dq_r[j]).abs();
                    if d > worst_val {
                        worst_val = d;
                        worst_node = j;
                    }
                }
            }
            return Err(SlidingInterfaceError::SpuriousPowerDetected {
                power_defect_w: defect,
                tolerance_w: power_tolerance_w,
                worst_node,
            });
        }
        Ok(defect)
    }

    /// Compute Arkkio / airgap Maxwell-stress electromagnetic torque [N m] on a trace mesh:
    /// `T_em = orientation_sign * (L_z * R^2 / mu_0) * int_0^{2pi} B_r(phi) B_t(phi) dphi`.
    pub fn airgap_maxwell_torque_nm(
        &self,
        use_rotating_side: bool,
        b_radial_t: &[f64],
        b_tangential_t: &[f64],
    ) -> Result<f64, SlidingInterfaceError> {
        let trace = if use_rotating_side {
            &self.rotating_trace
        } else {
            &self.static_trace
        };
        if b_radial_t.iter().any(|v| !v.is_finite()) || b_tangential_t.iter().any(|v| !v.is_finite())
        {
            return Err(SlidingInterfaceError::InvalidInput(
                "airgap flux density entries must be finite",
            ));
        }
        // `trace.inner_product` integrates `B_r * B_t * R dphi`; multiply by `R * L_z / mu_0`.
        let integral_r_dphi = trace.inner_product(b_radial_t, b_tangential_t)?;
        let torque = self.orientation.sign()
            * (self.axial_length_m * trace.radius_m() / MU_0_H_M)
            * integral_r_dphi;
        if !torque.is_finite() {
            return Err(SlidingInterfaceError::InvalidInput(
                "airgap Maxwell torque overflowed representable finite range",
            ));
        }
        Ok(torque)
    }
}

/// Real truncated Fourier projection `stator (uniform n_s) -> rotor (uniform n_r)` rotated by `theta_rad`:
/// evaluates `u_r[j] = u_s(phi_r[j] + theta_rad)` using harmonics `0..=max_harmonic`.
fn fourier_rotate_transfer(u_s: &[f64], n_r: usize, max_harmonic: usize, theta_rad: f64) -> Vec<f64> {
    let n_s = u_s.len();
    let inv_ns = 1.0 / (n_s as f64);
    let mut c_cos = vec![0.0_f64; max_harmonic + 1];
    let mut c_sin = vec![0.0_f64; max_harmonic + 1];
    c_cos[0] = u_s.iter().sum::<f64>() * inv_ns;
    for m in 1..=max_harmonic {
        let mut a = 0.0_f64;
        let mut b = 0.0_f64;
        let n_s_u128 = n_s as u128;
        for (i, &val) in u_s.iter().enumerate() {
            let idx = (((m as u128) * (i as u128)) % n_s_u128) as f64;
            let ang = TAU * idx * inv_ns;
            a += val * det::cos(ang);
            b += val * det::sin(ang);
        }
        c_cos[m] = 2.0 * a * inv_ns;
        c_sin[m] = 2.0 * b * inv_ns;
    }

    let inv_nr = 1.0 / (n_r as f64);
    let mut u_r = vec![c_cos[0]; n_r];
    for (j, slot) in u_r.iter_mut().enumerate() {
        let phi = TAU * (j as f64) * inv_nr + theta_rad;
        for m in 1..=max_harmonic {
            let ang = (m as f64) * phi;
            *slot += c_cos[m] * det::cos(ang) + c_sin[m] * det::sin(ang);
        }
    }
    u_r
}

/// Exact algebraic transpose `T^T * w` of `fourier_rotate_transfer` so `<w, T u_s> == <T^T w, u_s>`
/// holds to full floating-point precision for EVERY vector `u_s` and `w`!
fn fourier_rotate_adjoint_raw(w_r: &[f64], n_s: usize, max_harmonic: usize, theta_rad: f64) -> Vec<f64> {
    let n_r = w_r.len();
    let inv_nr = 1.0 / (n_r as f64);
    let inv_ns = 1.0 / (n_s as f64);
    let mut a_cos = vec![0.0_f64; max_harmonic + 1];
    let mut a_sin = vec![0.0_f64; max_harmonic + 1];
    a_cos[0] = w_r.iter().sum::<f64>();
    for m in 1..=max_harmonic {
        let mut ac = 0.0_f64;
        let mut as_ = 0.0_f64;
        for (j, &wj) in w_r.iter().enumerate() {
            let ang = (m as f64) * (TAU * (j as f64) * inv_nr + theta_rad);
            ac += wj * det::cos(ang);
            as_ += wj * det::sin(ang);
        }
        a_cos[m] = ac;
        a_sin[m] = as_;
    }

    let n_s_u128 = n_s as u128;
    let mut out = vec![a_cos[0] * inv_ns; n_s];
    for (i, slot) in out.iter_mut().enumerate() {
        for m in 1..=max_harmonic {
            let idx = (((m as u128) * (i as u128)) % n_s_u128) as f64;
            let ang = TAU * idx * inv_ns;
            *slot += 2.0 * inv_ns * (a_cos[m] * det::cos(ang) + a_sin[m] * det::sin(ang));
        }
    }
    out
}

/// A-005 sector-symmetry legality admission receipt produced by the consuming EM adapter
/// via `fs-symmetry` representation-residual and Bloch phase checks.
#[derive(Debug, Clone, PartialEq)]
pub struct SectorSymmetryAdmission {
    /// Declared sector count `k_fold`.
    pub k_fold: usize,
    /// Declared inter-sector Bloch phase factor.
    pub bloch_phase: ComplexSectorPhase,
    /// Full `fs-symmetry` spectral representation audit report.
    pub representation_report: SectorRepresentationReport,
    /// Relative Bloch shift residual `||v(phi + 2pi/k) - phase * v(phi)|| / ||v||`.
    pub bloch_relative_residual: f64,
}

/// Strictly verify A-005 legality of a `k_fold` sector-symmetry reduction on a full-circumference
/// source/field/material vector BEFORE admitting single-sector Bloch reduction.
/// Any broken symmetry (such as a demagnetized magnet pole, eccentric rotor, or faulted winding)
/// is refused with [`SlidingInterfaceError::IllegalSectorSymmetry`].
pub fn admit_sector_symmetry(
    full_circumference_field: &[f64],
    k_fold: usize,
    allowed_harmonics_mod_k: &[usize],
    bloch_phase: ComplexSectorPhase,
    rel_tolerance: f64,
) -> Result<SectorSymmetryAdmission, SlidingInterfaceError> {
    let rep = representation_residual_check(
        full_circumference_field,
        k_fold,
        allowed_harmonics_mod_k,
        rel_tolerance,
    )?;
    if !rep.is_legal {
        return Err(SlidingInterfaceError::IllegalSectorSymmetry {
            relative_residual: rep.relative_residual,
            dominant_forbidden_harmonic: rep.dominant_forbidden_harmonic,
            tolerance: rel_tolerance,
        });
    }
    let bloch = bloch_cyclic_residual(full_circumference_field, k_fold, bloch_phase)?;
    if bloch.relative > rel_tolerance {
        return Err(SlidingInterfaceError::IllegalSectorSymmetry {
            relative_residual: bloch.relative,
            dominant_forbidden_harmonic: rep.dominant_forbidden_harmonic,
            tolerance: rel_tolerance,
        });
    }
    Ok(SectorSymmetryAdmission {
        k_fold,
        bloch_phase,
        representation_report: rep,
        bloch_relative_residual: bloch.relative,
    })
}

/// Expand a single-sector real field (`len = n_full / k_fold`) to the full circumference under
/// a legal real-valued periodic (`+1`) or anti-periodic (`-1`) Bloch sector phase, then perform
/// exact equivariant harmonic transfer at rotor angle `theta_rad`.
pub fn transfer_single_sector_bloch(
    sector_static: &[f64],
    k_fold: usize,
    bloch_phase: ComplexSectorPhase,
    n_rotor_full: usize,
    max_harmonic: usize,
    theta_rad: f64,
) -> Result<Vec<f64>, SlidingInterfaceError> {
    if sector_static.is_empty()
        || k_fold == 0
        || !theta_rad.is_finite()
        || sector_static.iter().any(|v| !v.is_finite())
    {
        return Err(SlidingInterfaceError::InvalidInput(
            "sector_static must be non-empty finite, k_fold >= 1, and theta_rad finite",
        ));
    }
    if bloch_phase.im.abs() > 1.0e-12 || (bloch_phase.re.abs() - 1.0).abs() > 1.0e-12 {
        return Err(SlidingInterfaceError::InvalidInput(
            "real single-sector expansion requires real periodic (+1) or anti-periodic (-1) Bloch phase",
        ));
    }
    if bloch_phase.re < 0.0 && !k_fold.is_multiple_of(2) {
        return Err(SlidingInterfaceError::InvalidInput(
            "anti-periodic Bloch sector phase (-1) requires an even sector count k_fold",
        ));
    }
    let n_sec = sector_static.len();
    let n_full = n_sec
        .checked_mul(k_fold)
        .ok_or(SlidingInterfaceError::InvalidInput("sector count overflow"))?;
    if n_full < 3 || n_full > MAX_SLIDING_NODES || n_rotor_full > MAX_SLIDING_NODES || n_rotor_full < 3 {
        return Err(SlidingInterfaceError::InvalidInput(
            "expanded circumference must lie in 3..=MAX_SLIDING_NODES",
        ));
    }
    if max_harmonic == 0 || 2 * max_harmonic >= n_full.min(n_rotor_full) {
        return Err(SlidingInterfaceError::InvalidInput(
            "invalid max_harmonic for single-sector harmonic transfer",
        ));
    }
    let sign = if bloch_phase.re >= 0.0 { 1.0 } else { -1.0 };
    let mut full = Vec::with_capacity(n_full);
    let mut sector_mult = 1.0_f64;
    for _ in 0..k_fold {
        for &v in sector_static {
            full.push(sector_mult * v);
        }
        sector_mult *= sign;
    }
    Ok(fourier_rotate_transfer(&full, n_rotor_full, max_harmonic, theta_rad))
}
