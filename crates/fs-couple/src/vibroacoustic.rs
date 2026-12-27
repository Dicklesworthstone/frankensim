//! Modal vibroacoustic coupling: structure <-> interior cavity <->
//! exterior radiation (bead frankensim-fsim-vibroacoustic-wgkq7,
//! musical-acoustics program) — fs-couple's first numerical engine.
//!
//! FORMULATION (frequency domain, `e^{-i omega t}`, matching
//! `fs_bem::helmholtz`): the coupled problem is projected onto
//! mass-normalized structural modes `phi_r` (unit modal mass,
//! `phi^T M phi = 1`, as produced by `fs_modal`) and rigid-wall cavity
//! pressure modes `psi_q` with norms `Lambda_q = INT psi_q^2 dV`. With
//! structural modal displacement `b_r` and cavity modal pressure `a_q`:
//!
//! structure row r:
//!   `[omega_r^2 (1 - i eta_s) - omega^2] b_r - SUM_q C_rq a_q
//!      - i omega SUM_s Zm_rs b_s = F_r`
//! cavity row q:
//!   `[omega_q^2 (1 - i eta_a) - omega^2] a_q
//!      - (rho0 c0^2 / Lambda_q) omega^2 SUM_r C_rq b_r
//!      = -i omega (rho0 c0^2 / Lambda_q) Q_q`
//!
//! [`VibroacousticModel::frf_with_sources`] admits prescribed volume injection
//! `Q_q = INT psi_q s dV + INT psi_q v_in dA`, positive INTO the cavity.
//! The same modal pressure performs source work `Re(a_q conj(Q_q))/2`.
//! These are volume-flow projections, not pressures or accelerations. Their
//! structural reaction, exterior radiation and material losses are solved
//! together; a source must not also be included as a driven structural wall.
//!
//! (Under `e^{-i omega t}` the DISSIPATIVE hysteretic stiffness is
//! `k (1 - i eta)`; the opposite sign pumps energy, and the power
//! audit below is the executable proof.)
//!
//! where `C_rq = INT_S phi_r psi_q dA` over the interface with
//! positive structural deflection pointing AWAY from the cavity
//! (toward the exterior — the convention that composes directly with
//! the BEM's outward panel velocities; the sealed-cavity limit
//! `omega_q = 0` then gives `a = -(rho0 c0^2 / Lambda) C^T b`:
//! deflection away from the cavity rarefies it). One convention must
//! be shared by BOTH rows; an inconsistent flip between them is the
//! "sign-flipped interface normal" mutation, exposed by the independent
//! cavity-work audit and the total balance that uses that same cavity loss.
//! `Zm` is the exterior radiation impedance matrix
//! projected onto the structural modes
//! ([`project_radiation_impedance`]; produced upstream by
//! `fs_bem::helmholtz::radiation_impedance_matrix`).
//! [`ModalRadiationLoading`] retains the exact evaluated frequency of every
//! matrix and admits its complete Hermitian work form before attachment.
//! A native BEM/Rayleigh bake supplies a complete sweep without freezing or
//! interpolating its dispersive loading. Hysteretic loss
//! factors `eta_s`, `eta_a` model structural and cavity dissipation.
//! Alternatively, [`VibroacousticModel::with_structural_viscosity`] admits
//! the existing full PSD modal material/joint viscosity instead of `eta_s`:
//! its force is `-i omega C b` on the left, retaining cross-mode damping
//! and exact undamped directions. The structural work audit uses the same
//! owner's passive channels, including in truncated solves.
//!
//! [`VibroacousticModel::with_structural_relaxation`] retains the original
//! Maxwell/Prony strain channels as a full frequency-dependent modal stiffness.
//! Structural frequencies then describe relaxed equilibrium stiffness. Material
//! heat and spring storage are measured separately from cavity/exterior work;
//! the exact spectral image uses the shared material owner and no fitted Q.
//!
//! [`VibroacousticModel::with_cavity_relaxation`] instead binds the cavity to
//! the original gas's molecular reservoirs. Its constitutive bulk modulus
//! `K(omega) = p cp(omega)/cv(omega)` enters the pressure row as
//! `omega_q^2 - omega^2 rho0 c0^2/K(omega)`. The reciprocal interface keeps
//! the original real inertial density and coupling. Molecular heat is
//! `omega Lambda_q Im(1/K) |a_q|^2 / 2`, including the uniform sealed mode.
//! This is homogeneous, quiescent molecular relaxation only: wall boundary
//! layers, shear viscosity and heat diffusion need their own field/boundary
//! operators. A longitudinal propagation loss is not silently made into a
//! uniform-compression viscosity. The pressure weak form follows
//! https://docs.software.vt.edu/abaqusv2025/English/SIMACAETHERefMap/simathe-c-acouststruct.htm
//! with the source-owned complex compressibility in its pressure mass term.
//!
//! [`CavityBoundaryAdmittance`] adds locally reacting cavity boundaries at
//! their original quadrature: outward velocity `v_n = Y p`, specific
//! admittance in `exp(-i omega t)`. Its full modal matrix retains cross-mode
//! coupling. Boundary work is recovered from physical surface pressure,
//! separately from bulk loss, and enters the same reciprocal solve.
//!
//! [`CavityOpeningRadiation`] adds actual outward opening flows to a sealed,
//! rigid-wall cavity basis. One full exterior impedance couples wall motion
//! and all mouths, while native frequency-dependent Bessel neck inertia/loss
//! remain internal. A resolved cavity owns its inner entrance inertia; only a
//! uniform pressure model may add the native compact inner-end correction. Pressure and flow are solved
//! together without dividing by a neck or cavity resonance. Their mutual
//! radiation can reinforce or cancel; no independent-source power sum is used.
//! [`DistributedCavityOpeningRadiation`] retains finite-cylinder scattering
//! and distinct inner/outer flows, including duct compression and thermal
//! loss. Its molecular route binds the SAME original reservoir law to the
//! cavity. No compact approximation, growing transfer matrix or inverse at
//! a pressure/flow node replaces that native two-ended response.
//!
//! POWER ACCOUNTING (the audit surface this module exists to make
//! real): at every solved frequency the response carries the complete
//! per-channel steady-state power breakdown —
//! `input = structural + cavity + opening_necks + radiated` and
//! `interface + acoustic_input = cavity + cavity_openings` — with both residuals reported.
//! `input` includes structural and acoustic source work. The signed interface
//! work may be negative when the cavity drives the structure.
//! The casebook integrates these over one period into an fs-couple
//! [`crate::WindowAuditReport`].
//!
//! TRUNCATION HONESTY: modal truncation error is OBSERVED, not
//! assumed. [`VibroacousticModel::frf_with_convergence`] re-solves on
//! the half-retained bases and compares both active input power and the
//! complex displacement/pressure fields in their reference energy norm.
//! Reactive motion and pressure therefore remain observable when active
//! work vanishes or coherent sources exchange equal and opposite work.
//! Explicit openings also compare their full complex flow vector. Any relative
//! delta exceeding the caller's tolerance refuses convergence.
//!
//! Determinism: dense assembly and solves in fixed traversal order via
//! `fs_la::eigen_complex`; repeat solves are bitwise identical.
//!
//! Deferred with recorded triggers (see CONTRACT): time-domain
//! realization (vector-fitting bead pvv40), non-rectangular cavities
//! beyond the lumped Helmholtz mode (numeric Laplacian cavity bases
//! plug into the same [`CavityModes`] carrier), and modal-density /
//! statistical-energy regimes.

use crate::plate_viscosity::ModalPlateViscosity;
use fs_la::eigen_complex::lu_complex;
use fs_la::factor::svd_jacobi;
use fs_material::gas::{GasSpec, GasState};
use fs_material::relaxation::RelaxationState;
use fs_math::c64::C64;

mod boundary;
pub use boundary::CavityBoundaryAdmittance;
mod radiation;
pub use radiation::ModalRadiationLoading;
/// Full original-coordinate structural reaction through the native FMM/Robin owner.
pub mod iterative;
mod relaxation;
pub use relaxation::ModalStructuralRelaxation;
mod connections;
pub use connections::{CavityCompartmentBasis,CavityDuctConnection,InternalCavityDucts,InternalCavityDuctResponse};
mod openings;
pub use openings::{
    CavityOpeningRadiation, CavityOpeningResponse, CylindricalCavityNeck,
    DistributedCavityOpeningRadiation, DistributedOpeningControls, MAX_CAVITY_OPENINGS,
};

const ROOM_TEMPERATURE_K: f64 = 293.15;
const STANDARD_ATMOSPHERE_PA: f64 = 101_325.0;

/// Typed refusals with stable `FS-COUPLE-VIBRO-*` codes.
#[derive(Debug, Clone, PartialEq)]
pub enum VibroError {
    /// Boundary preparation was cancelled before publishing a load.
    Cancelled,
    /// The original full-Hermitian physical-port loading admission refused.
    Radiation(fs_modal::harmonic::HarmonicResponseError),
    /// A parameter is non-finite, non-positive, or out of range.
    BadParameter {
        /// Which parameter refused.
        what: &'static str,
    },
    /// Input lengths disagree.
    ShapeMismatch {
        /// What disagreed.
        what: &'static str,
    },
    /// A basis is empty.
    EmptyBasis {
        /// Which basis.
        what: &'static str,
    },
    /// The coupled dense system was singular at the requested frequency.
    Singular,
    /// The eigenvalue path failed to converge.
    EigenFailure,
    /// The truncation convergence check exceeded the caller tolerance.
    TruncationNotConverged {
        /// Measured relative delta between full and halved bases.
        relative_delta: f64,
        /// The caller's tolerance.
        tolerance: f64,
    },
}

impl core::fmt::Display for VibroError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            VibroError::Cancelled => write!(f, "FS-COUPLE-VIBRO-CANCELLED"),
            VibroError::Radiation(error) => write!(f, "FS-COUPLE-VIBRO-RADIATION: {error}"),
            VibroError::BadParameter { what } => {
                write!(f, "FS-COUPLE-VIBRO-BAD-PARAMETER: {what}")
            }
            VibroError::ShapeMismatch { what } => {
                write!(f, "FS-COUPLE-VIBRO-SHAPE-MISMATCH: {what}")
            }
            VibroError::EmptyBasis { what } => {
                write!(f, "FS-COUPLE-VIBRO-EMPTY-BASIS: {what}")
            }
            VibroError::Singular => {
                write!(f, "FS-COUPLE-VIBRO-SINGULAR: coupled dense solve refused")
            }
            VibroError::EigenFailure => {
                write!(f, "FS-COUPLE-VIBRO-EIGEN-FAILURE: eigenvalue path refused")
            }
            VibroError::TruncationNotConverged {
                relative_delta,
                tolerance,
            } => write!(
                f,
                "FS-COUPLE-VIBRO-TRUNCATION-NOT-CONVERGED: relative delta \
                 {relative_delta:.3e} exceeds tolerance {tolerance:.3e}"
            ),
        }
    }
}

impl std::error::Error for VibroError {}

/// Mass-normalized structural modes restricted to the coupling
/// interface: `shapes[r][i]` is the transverse component of mode `r`
/// at interface sample point `i` (unit modal mass, `fs_modal`
/// convention `phi^T M phi = 1`).
#[derive(Debug, Clone)]
pub struct StructuralModes {
    /// Natural angular frequencies [rad/s], ascending.
    pub omegas: Vec<f64>,
    /// Interface-sampled mode shapes, one inner vector per mode.
    pub shapes: Vec<Vec<f64>>,
    /// Hysteretic structural loss factor eta_s (>= 0).
    pub loss_factor: f64,
}

/// Rigid-wall cavity pressure modes restricted to the same interface
/// sample points: `interface[q][i]` is `psi_q` at point `i`.
#[derive(Debug, Clone)]
pub struct CavityModes {
    /// Cavity natural angular frequencies [rad/s] (the bulk-compliance
    /// `omega = 0` mode of a sealed cavity is admitted).
    pub omegas: Vec<f64>,
    /// Mode norms `Lambda_q = INT psi_q^2 dV` [m^3].
    pub lambdas: Vec<f64>,
    /// Interface-sampled pressure mode shapes.
    pub interface: Vec<Vec<f64>>,
    /// Hysteretic acoustic loss factor eta_a (>= 0).
    pub loss_factor: f64,
    /// Ambient density rho0 [kg/m^3].
    pub rho0: f64,
    /// Sound speed c0 [m/s].
    pub c0: f64,
}

/// Acoustic medium (SI): ambient density and sound speed.
#[derive(Debug, Clone, Copy)]
pub struct AcousticMedium {
    /// Ambient density rho0 [kg/m^3].
    pub rho0: f64,
    /// Sound speed c0 [m/s].
    pub c0: f64,
}

impl AcousticMedium {
    /// View one original gas, mixture, liquid or nonideal EOS acoustic state.
    /// The material owns density and adiabatic sound speed; the coupled cavity
    /// uses their bulk modulus without substituting an ideal-gas relation.
    /// Source receipts and phase/domain authority remain with that material.
    ///
    /// # Errors
    /// Refuses the original owner's invalid or incoherent acoustic snapshot.
    pub fn try_from_material<M: fs_material::fluid_acoustics::FluidAcoustics + ?Sized>(
        material: &M,
    ) -> Result<Self, VibroError> {
        let state = material
            .acoustic_state()
            .map_err(|_| VibroError::BadParameter {
                what: "acoustic medium requires one coherent material state",
            })?;
        Ok(Self {
            rho0: state.density_kg_m3(),
            c0: state.sound_speed_m_s(),
        })
    }

    /// View one complete material-owned gas without reevaluating its state.
    ///
    /// # Errors
    /// Refuses an incoherent numerical gas snapshot.
    pub fn try_from_gas(gas: &GasState) -> Result<Self, VibroError> {
        Self::try_from_material(gas)
    }

    /// Dry USSA-1976 air at the declared room state of 293.15 K and 101325 Pa.
    /// Parameterized studies should construct their own [`GasState`] for their
    /// actual temperature, pressure, and gas identity instead of using this
    /// convenience.
    #[must_use]
    pub fn air() -> AcousticMedium {
        let gas = GasState::try_new(
            &GasSpec::dry_air_ussa1976(),
            ROOM_TEMPERATURE_K,
            STANDARD_ATMOSPHERE_PA,
        )
        .expect("declared dry-air room state is within GasState's validity window");
        AcousticMedium {
            rho0: gas.density,
            c0: gas.sound_speed,
        }
    }
}

/// Analytic rigid-wall modes of a rectangular cavity `lx x ly x lz`,
/// sampled on the interface plane `z = 0` at the given `(x, y)` points:
/// `psi_lmn = cos(l pi x / lx) cos(m pi y / ly) cos(n pi z / lz)`,
/// `omega = c0 pi sqrt((l/lx)^2 + (m/ly)^2 + (n/lz)^2)`,
/// `Lambda = V / (e_l e_m e_n)` with `e_0 = 1` and `e_k = 2` for
/// `k >= 1`. Modes are returned ascending in `omega` (ties broken by
/// `(l, m, n)` lexicographic order), truncated to `count`.
/// Selection takes `O(count log count)` work and `O(count)` storage,
/// independently of the cavity's aspect ratio. No enclosing index cube
/// or frequency cutoff approximation is used.
///
/// # Errors
/// [`VibroError`] on non-finite/non-positive geometry, zero count, or
/// empty interface.
pub fn rectangular_cavity_modes(
    lx: f64,
    ly: f64,
    lz: f64,
    medium: AcousticMedium,
    loss_factor: f64,
    count: usize,
    interface_points: &[[f64; 2]],
) -> Result<CavityModes, VibroError> {
    let AcousticMedium { rho0, c0 } = medium;
    for (value, what) in [
        (lx, "cavity dimension lx must be positive and finite"),
        (ly, "cavity dimension ly must be positive and finite"),
        (lz, "cavity dimension lz must be positive and finite"),
        (c0, "sound speed must be positive and finite"),
        (rho0, "density must be positive and finite"),
    ] {
        if !(value > 0.0 && value.is_finite()) {
            return Err(VibroError::BadParameter { what });
        }
    }
    if !(loss_factor >= 0.0 && loss_factor.is_finite()) {
        return Err(VibroError::BadParameter {
            what: "cavity loss factor must be finite and non-negative",
        });
    }
    if count == 0 {
        return Err(VibroError::BadParameter {
            what: "cavity mode count must be positive",
        });
    }
    if interface_points.is_empty() {
        return Err(VibroError::EmptyBasis {
            what: "cavity interface sample points",
        });
    }
    let pi = core::f64::consts::PI;
    let all = rectangular_mode_indices([lx, ly, lz], c0, count)?;
    let volume = lx * ly * lz;
    let eps = |k: usize| if k == 0 { 1.0 } else { 2.0 };
    let mut omegas = Vec::with_capacity(count);
    let mut lambdas = Vec::with_capacity(count);
    let mut interface = Vec::with_capacity(count);
    for &(omega, l, m, n) in &all {
        omegas.push(omega);
        lambdas.push(volume / (eps(l) * eps(m) * eps(n)));
        let mut row = Vec::with_capacity(interface_points.len());
        for &[x, y] in interface_points {
            // psi on the z = 0 face: cos(n pi 0 / lz) = 1.
            row.push(det_cos(l as f64 * pi * x / lx) * det_cos(m as f64 * pi * y / ly));
        }
        interface.push(row);
    }
    Ok(CavityModes {
        omegas,
        lambdas,
        interface,
        loss_factor,
        rho0,
        c0,
    })
}

/// Which rigid walls of a rectangular cavity `[0, Lx] x [0, Ly] x [0, Lz]`
/// (with the moving structural interface on `z = 0`) carry a uniform lining.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RectangularWalls {
    /// Bottom face `z = Lz`, opposite the moving structural interface.
    pub bottom: bool,
    /// Side face `x = 0`.
    pub west: bool,
    /// Side face `x = Lx`.
    pub east: bool,
    /// Side face `y = 0`.
    pub south: bool,
    /// Side face `y = Ly`.
    pub north: bool,
}

impl RectangularWalls {
    /// All five rigid faces of the rectangular cavity (excluding the moving top `z = 0`).
    #[must_use]
    pub const fn all_rigid() -> Self {
        Self {
            bottom: true,
            west: true,
            east: true,
            south: true,
            north: true,
        }
    }

    /// True if at least one rigid face is selected.
    #[must_use]
    pub const fn any(self) -> bool {
        self.bottom || self.west || self.east || self.south || self.north
    }

    /// Exact total area [m^2] of the selected walls on a box `(lx, ly, lz)`.
    #[must_use]
    pub fn area_m2(self, lx: f64, ly: f64, lz: f64) -> f64 {
        let mut area = 0.0;
        if self.bottom {
            area += lx * ly;
        }
        if self.west {
            area += ly * lz;
        }
        if self.east {
            area += ly * lz;
        }
        if self.south {
            area += lx * lz;
        }
        if self.north {
            area += lx * lz;
        }
        area
    }
}

/// Exact analytical wall Gram matrix `M_W[j * count + k] = integral_W psi_j psi_k dA`
/// [m^2] on the selected rigid faces of the rectangular cavity used by
/// [`rectangular_cavity_modes`].
///
/// Uses the exact same cosine basis and mode ordering as
/// [`rectangular_cavity_modes`], with `z = 0` on the moving top interface and
/// `z = lz` on the bottom floor.
///
/// # Errors
/// [`VibroError`] on non-positive geometry, zero count, or empty wall selection.
pub fn rectangular_cavity_wall_gram(
    lx: f64,
    ly: f64,
    lz: f64,
    c0: f64,
    count: usize,
    walls: RectangularWalls,
) -> Result<Vec<f64>, VibroError> {
    for (value, what) in [
        (lx, "cavity dimension lx must be positive and finite"),
        (ly, "cavity dimension ly must be positive and finite"),
        (lz, "cavity dimension lz must be positive and finite"),
        (c0, "sound speed must be positive and finite"),
    ] {
        if !(value > 0.0 && value.is_finite()) {
            return Err(VibroError::BadParameter { what });
        }
    }
    if count == 0 {
        return Err(VibroError::BadParameter {
            what: "cavity mode count must be positive",
        });
    }
    if !walls.any() {
        return Err(VibroError::BadParameter {
            what: "cavity wall Gram matrix requires at least one rigid face",
        });
    }
    let all = rectangular_mode_indices([lx, ly, lz], c0, count)?;
    let eps = |k: usize| if k == 0 { 1.0 } else { 2.0 };
    let parity = |a: usize, b: usize| if (a + b).is_multiple_of(2) { 1.0 } else { -1.0 };
    let cells = count
        .checked_mul(count)
        .ok_or(VibroError::BadParameter {
            what: "cavity wall Gram matrix size overflow",
        })?;
    let mut gram = vec![0.0; cells];
    for (j, &(_, lj, mj, nj)) in all.iter().enumerate() {
        for (k, &(_, lk, mk, nk)) in all.iter().enumerate() {
            let mut sum = 0.0;
            if walls.bottom && lj == lk && mj == mk {
                sum += parity(nj, nk) * (lx / eps(lj)) * (ly / eps(mj));
            }
            if walls.west && mj == mk && nj == nk {
                sum += (ly / eps(mj)) * (lz / eps(nj));
            }
            if walls.east && mj == mk && nj == nk {
                sum += parity(lj, lk) * (ly / eps(mj)) * (lz / eps(nj));
            }
            if walls.south && lj == lk && nj == nk {
                sum += (lx / eps(lj)) * (lz / eps(nj));
            }
            if walls.north && lj == lk && nj == nk {
                sum += parity(mj, mk) * (lx / eps(lj)) * (lz / eps(nj));
            }
            gram[j * count + k] = sum;
        }
    }
    Ok(gram)
}

/// A min-heap entry, ordered by the same frequency and lexicographic rule as
/// the public basis. Unrepresentable frontier frequencies are kept as infinity;
/// they cannot be returned as admitted natural frequencies.
#[derive(Clone, Copy, Debug, PartialEq)]
struct RectangularMode {
    omega: f64,
    indices: [usize; 3],
}

impl Eq for RectangularMode {}

impl Ord for RectangularMode {
    fn cmp(&self, other: &Self) -> core::cmp::Ordering {
        other
            .omega
            .total_cmp(&self.omega)
            .then_with(|| other.indices.cmp(&self.indices))
    }
}

impl PartialOrd for RectangularMode {
    fn partial_cmp(&self, other: &Self) -> Option<core::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

fn rectangular_mode_indices(
    lengths: [f64; 3],
    sound_speed: f64,
    count: usize,
) -> Result<Vec<(f64, usize, usize, usize)>, VibroError> {
    let allocation_error = || VibroError::BadParameter {
        what: "requested cavity mode storage is not representable or available",
    };
    let mut selected = Vec::new();
    selected
        .try_reserve_exact(count)
        .map_err(|_| allocation_error())?;
    let mut frontier = std::collections::BinaryHeap::new();
    frontier
        .try_reserve(count.checked_mul(2).ok_or_else(allocation_error)?)
        .map_err(|_| allocation_error())?;
    frontier.push(RectangularMode {
        omega: 0.0,
        indices: [0; 3],
    });
    while selected.len() < count {
        let RectangularMode {
            omega,
            indices: [l, m, n],
        } = frontier
            .pop()
            .expect("each selected mode has an axial successor");
        if !omega.is_finite() {
            return Err(VibroError::BadParameter {
                what: "requested cavity natural frequency is unrepresentable",
            });
        }
        selected.push((omega, l, m, n));
        if selected.len() == count {
            break;
        }
        // Every lattice point has ONE parent: decrement l if l > 0,
        // otherwise m if m > 0, otherwise n. Frequencies and tie-breaking
        // indices never decrease along an edge. Thus the heap minimum is
        // the next global mode, including degeneracies; no visited set or
        // aspect-ratio-dependent bounding cube is needed.
        for axis in 0..3 {
            if (axis == 1 && l != 0) || (axis == 2 && (l != 0 || m != 0)) {
                continue;
            }
            let mut indices = [l, m, n];
            indices[axis] += 1;
            let k2 = (indices[0] as f64 / lengths[0]).powi(2)
                + (indices[1] as f64 / lengths[1]).powi(2)
                + (indices[2] as f64 / lengths[2]).powi(2);
            let omega = sound_speed * core::f64::consts::PI * k2.sqrt();
            frontier.push(RectangularMode {
                omega: if omega.is_finite() {
                    omega
                } else {
                    f64::INFINITY
                },
                indices,
            });
        }
    }
    Ok(selected)
}

fn det_cos(x: f64) -> f64 {
    fs_math::det::cos(x)
}

/// Lumped Helmholtz-resonator mode for a cavity of volume `V` vented
/// through a cylindrical neck (radius `a`, physical length `l_neck`):
/// `omega_h = c0 sqrt(S / (V l_eff))` with `l_eff = l_neck + δ_in + δ_out`
/// from the declared [`fs_phs::NeckEnds`] (the fs-phs owner, DEF-09). A sound
/// hole in a plate is flanged on both sides. (The epic's aperture pilot
/// validated the earlier `2 (8/3π) a` recipe to +1.8 % against Laplace BEM.)
/// Returned as a one-mode [`CavityModes`] with uniform interior
/// pressure (`psi = 1`, `Lambda = V`): the resonator IS the cavity's
/// lowest mode in the modal-coupling picture.
///
/// # Errors
/// [`VibroError::BadParameter`] on non-positive geometry.
pub fn helmholtz_resonator_mode(
    volume: f64,
    neck_radius: f64,
    neck_length: f64,
    ends: fs_phs::NeckEnds,
    medium: AcousticMedium,
    loss_factor: f64,
    interface_count: usize,
) -> Result<CavityModes, VibroError> {
    let AcousticMedium { rho0, c0 } = medium;
    for (value, what) in [
        (volume, "resonator volume must be positive and finite"),
        (neck_radius, "neck radius must be positive and finite"),
        (c0, "sound speed must be positive and finite"),
        (rho0, "density must be positive and finite"),
    ] {
        if !(value > 0.0 && value.is_finite()) {
            return Err(VibroError::BadParameter { what });
        }
    }
    if !(neck_length >= 0.0 && neck_length.is_finite()) {
        return Err(VibroError::BadParameter {
            what: "neck length must be finite and non-negative",
        });
    }
    if !(loss_factor >= 0.0 && loss_factor.is_finite()) {
        return Err(VibroError::BadParameter {
            what: "resonator loss factor must be finite and non-negative",
        });
    }
    if interface_count == 0 {
        return Err(VibroError::EmptyBasis {
            what: "resonator interface sample points",
        });
    }
    let omega =
        fs_phs::helmholtz_natural_frequency(volume, neck_radius, neck_length, rho0, c0, ends)
            .map_err(|_| VibroError::BadParameter {
                what: "Helmholtz neck admission refused by the fs-phs owner",
            })?;
    Ok(CavityModes {
        omegas: vec![omega],
        lambdas: vec![volume],
        interface: vec![vec![1.0; interface_count]],
        loss_factor,
        rho0,
        c0,
    })
}

/// Assemble the modal coupling matrix `C_rq = INT_S phi_r psi_q dA` by
/// the interface quadrature `SUM_i phi_r(i) psi_q(i) A_i`, row-major
/// `n_s x n_a`. The deflection sign convention (positive AWAY from the
/// cavity, matching the module formulation) is carried by the SIGN of
/// the structural shapes; use one convention for every projection
/// touching the same interface.
///
/// # Errors
/// [`VibroError::ShapeMismatch`] when the sample counts disagree.
pub fn assemble_coupling(
    structure: &StructuralModes,
    cavity: &CavityModes,
    node_areas: &[f64],
) -> Result<Vec<f64>, VibroError> {
    let n_i = node_areas.len();
    if structure.shapes.iter().any(|s| s.len() != n_i)
        || cavity.interface.iter().any(|s| s.len() != n_i)
    {
        return Err(VibroError::ShapeMismatch {
            what: "interface sample counts must match node_areas",
        });
    }
    let n_s = structure.shapes.len();
    let n_a = cavity.interface.len();
    let mut c = vec![0.0f64; n_s * n_a];
    for (r, phi) in structure.shapes.iter().enumerate() {
        for (q, psi) in cavity.interface.iter().enumerate() {
            let mut acc = 0.0;
            for i in 0..n_i {
                acc += phi[i] * psi[i] * node_areas[i];
            }
            c[r * n_a + q] = acc;
        }
    }
    Ok(c)
}

/// Project prescribed inward boundary velocity onto original cavity modes.
///
/// `node_areas` [m^2] and `inward_velocity` [m/s] use the same surface
/// quadrature and order as `cavity.interface`. The returned source is
/// `Q_q = sum_i psi_q(i) A_i v_in(i)` [m^3/s], ready for
/// [`VibroacousticModel::frf_with_sources`]. Signed mode shapes are retained;
/// spatially cancelling source projections must not become monopoles.
/// The same quadrature gives the power identity
/// `sum_q a_q conj(Q_q) = sum_i p(i) A_i conj(v_in(i))`.
///
/// This is a prescribed source surface, distinct from any moving wall already
/// included through [`assemble_coupling`]. It adds no inferred source physics.
///
/// # Errors
/// Mismatched shapes, negative/non-finite areas, non-finite mode/velocity
/// samples, or an unrepresentable projection.
pub fn project_cavity_boundary_flow(
    cavity: &CavityModes,
    node_areas: &[f64],
    inward_velocity: &[C64],
) -> Result<Vec<C64>, VibroError> {
    if cavity.interface.len() != cavity.omegas.len()
        || inward_velocity.len() != node_areas.len()
        || cavity
            .interface
            .iter()
            .any(|shape| shape.len() != node_areas.len())
    {
        return Err(VibroError::ShapeMismatch {
            what: "cavity source modes, areas and velocities must share their original quadrature",
        });
    }
    if node_areas
        .iter()
        .any(|&area| !area.is_finite() || area < 0.0)
        || inward_velocity
            .iter()
            .any(|v| !v.re.is_finite() || !v.im.is_finite())
        || cavity
            .interface
            .iter()
            .flatten()
            .any(|value| !value.is_finite())
    {
        return Err(VibroError::BadParameter {
            what: "cavity source samples must be finite and quadrature areas nonnegative",
        });
    }
    cavity
        .interface
        .iter()
        .map(|shape| {
            let mut flow = C64::ZERO;
            for ((&psi, &area), &velocity) in shape.iter().zip(node_areas).zip(inward_velocity) {
                flow = flow + velocity.scale(psi * area);
            }
            if !flow.re.is_finite() || !flow.im.is_finite() {
                return Err(VibroError::BadParameter {
                    what: "cavity boundary volume-flow projection is unrepresentable",
                });
            }
            Ok(flow)
        })
        .collect()
}

/// Project a panel-space radiation impedance matrix (`p = Z v`,
/// row-major over wet panels, from
/// `fs_bem::helmholtz::radiation_impedance_matrix`) onto the
/// structural modes: `Zm_rs = SUM_ij phi_r(i) A_i Z_ij phi_s(j)`, so
/// the modal radiation force is `f_r = -SUM_s Zm_rs v_s` with
/// `v_s = -i omega b_s`.
///
/// # Errors
/// [`VibroError::ShapeMismatch`] when panel counts disagree.
pub fn project_radiation_impedance(
    z_panel: &[C64],
    panel_areas: &[f64],
    shapes_at_panels: &[Vec<f64>],
) -> Result<Vec<C64>, VibroError> {
    let n_p = panel_areas.len();
    if z_panel.len() != n_p * n_p || shapes_at_panels.iter().any(|s| s.len() != n_p) {
        return Err(VibroError::ShapeMismatch {
            what: "radiation panel counts must agree between Z, areas, and shapes",
        });
    }
    let n_s = shapes_at_panels.len();
    let mut zm = vec![C64::ZERO; n_s * n_s];
    // t[j][s] = SUM over columns applied to shapes first: (Z * phi_s)(i).
    for s in 0..n_s {
        for i in 0..n_p {
            let mut acc = C64::ZERO;
            for j in 0..n_p {
                acc = acc + z_panel[i * n_p + j].scale(shapes_at_panels[s][j]);
            }
            let weight = panel_areas[i];
            for (r, shape_r) in shapes_at_panels.iter().enumerate() {
                zm[r * n_s + s] = zm[r * n_s + s] + acc.scale(shape_r[i] * weight);
            }
        }
    }
    Ok(zm)
}

/// Per-frequency steady-state power breakdown [W], with the two audit
/// residuals reported rather than hidden.
#[derive(Debug, Clone, Copy)]
pub struct PowerBreakdown {
    /// Total signed input power, `structural_input + acoustic_input`.
    pub input: f64,
    /// Mechanical source work `1/2 Re SUM F_r conj(v_r)`.
    pub structural_input: f64,
    /// Prescribed cavity-source work `1/2 Re SUM a_q conj(Q_q)`.
    /// Zero for the structural-force-only entry points.
    pub acoustic_input: f64,
    /// Total structural dissipation: hysteretic/viscous work plus hereditary
    /// material heat. Viscous loss is `1/2 Re(v^H C v)`.
    pub structural: f64,
    /// Positive heat from original Maxwell strain channels [W]. Already
    /// included once in `structural`; zero without hereditary material.
    pub structural_relaxation: f64,
    /// Power flowing through the interface into the cavity.
    pub interface: f64,
    /// Total outward cavity power: bulk loss plus `cavity_boundary`.
    pub cavity: f64,
    /// Power delivered to the locally reacting boundary, computed from
    /// surface pressure and `Re(Y)`. Included once in `cavity`; depending on
    /// the supplied boundary owner this may be absorption or outward radiation.
    pub cavity_boundary: f64,
    /// Signed work leaving the cavity through explicit openings [W].
    /// This is an internal transfer, not a second total-system debit.
    pub cavity_openings: f64,
    /// Internal neck/duct absorption [W], excluding exterior radiation.
    /// Distributed ducts retain viscous, thermal and molecular work, including
    /// signed numerical roundoff. Separate from `cavity` loss and debited once.
    pub opening_necks: f64,
    /// Signed net work leaving all compartments through internal ducts [W].
    /// This internal transfer is compared with duct absorption, not debited twice.
    pub cavity_connections: f64,
    /// Internal finite-duct acoustic absorption [W], debited once.
    pub internal_ducts: f64,
    /// Exterior radiated power `1/2 Re (v^H Zm v)` (zero without a
    /// radiation matrix). With openings this is the COMPLETE joint wall/mouth
    /// work, retaining every interference term.
    pub radiated: f64,
    /// `input - structural - cavity - opening_necks - internal_ducts - radiated`, relative to the largest
    /// absolute input or dissipated power (with a finite zero-work floor).
    pub balance_residual: f64,
    /// `interface + acoustic_input - cavity - cavity_openings - cavity_connections`, relative to the largest
    /// absolute term (with a finite zero-work floor).
    pub interface_residual: f64,
}

/// A solved coupled response at one frequency.
#[derive(Debug, Clone)]
pub struct VibroResponse {
    /// Angular frequency [rad/s].
    pub omega: f64,
    /// Structural modal displacements.
    pub b: Vec<C64>,
    /// Cavity modal pressures.
    pub a: Vec<C64>,
    /// Actual opening flows, paired pressures and complete exterior excitation.
    /// None for a sealed cavity without an explicit opening attachment.
    pub openings: Option<CavityOpeningResponse>,
    /// Internal finite connections between original pressure compartments.
    pub internal_ducts: Option<InternalCavityDuctResponse>,
    /// Cycle-mean spring energy in the original relaxing material channels [J].
    /// This excludes equilibrium structural, cavity and exterior-fluid storage.
    pub structural_relaxation_stored_energy_j: f64,
    /// Steady-state power accounting.
    pub power: PowerBreakdown,
}

/// A response whose modal-truncation error was observed by re-solving
/// on the half-retained bases.
#[derive(Debug, Clone)]
pub struct ConvergedResponse {
    /// The full-basis response.
    pub response: VibroResponse,
    /// Maximum of input-power, reference-energy, opening and internal-duct flow deltas.
    pub truncation_delta: f64,
    /// Relative signed input-power delta between full and halved bases,
    /// normalized by `max(|P_full|, 1e-300 W)`.
    pub input_power_delta: f64,
    /// Norm of the complex full-minus-halved response, divided by the full
    /// response norm. Omitted modal coordinates are zero, and the norm squared
    /// is the reference lossless structural plus cavity energy. Thus phase
    /// changes and conservative resonances are visible even at zero active
    /// power. See [`VibroacousticModel::frf_with_convergence`] for the metric.
    pub energy_norm_delta: f64,
    /// Largest relative complex flow-vector change at the inner or outer
    /// opening faces, retaining every original duct in both solves.
    /// Zero without explicit openings.
    pub opening_flow_delta: f64,
    /// Largest inner/outer flow-vector change in the original internal duct graph.
    pub internal_duct_flow_delta: f64,
    /// Mode counts used: (structure full, cavity full, structure half,
    /// cavity half).
    pub mode_counts: (usize, usize, usize, usize),
}

/// The assembled modal vibroacoustic model.
#[derive(Debug, Clone)]
pub struct VibroacousticModel {
    omegas_s: Vec<f64>,
    eta_s: f64,
    structural_viscosity: Option<ModalPlateViscosity>,
    structural_relaxation: Option<ModalStructuralRelaxation>,
    omegas_a: Vec<f64>,
    lambdas: Vec<f64>,
    eta_a: f64,
    rho_c2: f64,
    medium_a: AcousticMedium,
    cavity_relaxation: Option<RelaxationState>,
    cavity_boundary: Option<CavityBoundaryAdmittance>,
    coupling: Vec<f64>,
    z_modal: Option<ModalRadiationLoading>,
    openings: Option<CavityOpeningRadiation>,
    distributed_openings: Option<DistributedCavityOpeningRadiation>,
    internal_ducts: Option<InternalCavityDucts>,
}

impl VibroacousticModel {
    /// Assemble from structural/cavity bases and a coupling matrix
    /// (row-major `n_s x n_a`; see [`assemble_coupling`]). An optional
    /// frequency-qualified modal radiation loading (row-major `n_s x n_s`;
    /// see [`ModalRadiationLoading`]) attaches exterior radiation. Subsequent
    /// FRFs select only exact declared rows. The original structural basis
    /// and mode normalization must match the radiation producer's basis.
    ///
    /// # Errors
    /// [`VibroError`] on empty bases, shape mismatches, or non-finite
    /// parameters.
    pub fn try_new(
        structure: &StructuralModes,
        cavity: &CavityModes,
        coupling: Vec<f64>,
        z_modal: Option<ModalRadiationLoading>,
    ) -> Result<Self, VibroError> {
        let n_s = structure.omegas.len();
        let n_a = cavity.omegas.len();
        if n_s == 0 || structure.shapes.len() != n_s {
            return Err(if n_s == 0 {
                VibroError::EmptyBasis {
                    what: "structural modes",
                }
            } else {
                VibroError::ShapeMismatch {
                    what: "structural omegas and shapes must agree",
                }
            });
        }
        if n_a == 0 || cavity.interface.len() != n_a || cavity.lambdas.len() != n_a {
            return Err(if n_a == 0 {
                VibroError::EmptyBasis {
                    what: "cavity modes",
                }
            } else {
                VibroError::ShapeMismatch {
                    what: "cavity omegas, lambdas, and interface shapes must agree",
                }
            });
        }
        if coupling.len() != n_s * n_a {
            return Err(VibroError::ShapeMismatch {
                what: "coupling matrix must be n_s x n_a",
            });
        }
        if let Some(z) = &z_modal
            && z.mode_count() != n_s
        {
            return Err(VibroError::ShapeMismatch {
                what: "modal radiation impedance must be n_s x n_s",
            });
        }
        for &w in structure.omegas.iter().chain(cavity.omegas.iter()) {
            if !(w >= 0.0 && w.is_finite()) {
                return Err(VibroError::BadParameter {
                    what: "natural frequencies must be finite and non-negative",
                });
            }
        }
        for &l in &cavity.lambdas {
            if !(l > 0.0 && l.is_finite()) {
                return Err(VibroError::BadParameter {
                    what: "cavity mode norms Lambda must be positive and finite",
                });
            }
        }
        for &(eta, what) in &[
            (
                structure.loss_factor,
                "structural loss factor must be finite and non-negative",
            ),
            (
                cavity.loss_factor,
                "cavity loss factor must be finite and non-negative",
            ),
        ] {
            if !(eta >= 0.0 && eta.is_finite()) {
                return Err(VibroError::BadParameter { what });
            }
        }
        if coupling.iter().any(|c| !c.is_finite()) {
            return Err(VibroError::BadParameter {
                what: "coupling entries must be finite",
            });
        }
        let rho_c2 = cavity.rho0 * cavity.c0 * cavity.c0;
        if !(cavity.rho0 > 0.0 && cavity.c0 > 0.0 && rho_c2 > 0.0 && rho_c2.is_finite()) {
            return Err(VibroError::BadParameter {
                what: "acoustic density, sound speed, and bulk modulus must be positive and finite",
            });
        }
        Ok(Self {
            omegas_s: structure.omegas.clone(),
            eta_s: structure.loss_factor,
            structural_viscosity: None,
            structural_relaxation: None,
            omegas_a: cavity.omegas.clone(),
            lambdas: cavity.lambdas.clone(),
            eta_a: cavity.loss_factor,
            rho_c2,
            medium_a: AcousticMedium {
                rho0: cavity.rho0,
                c0: cavity.c0,
            },
            cavity_relaxation: None,
            cavity_boundary: None,
            coupling,
            z_modal,
            openings: None,
            distributed_openings: None,
            internal_ducts: None,
        })
    }

    /// Attach a full passive modal viscosity in this model's structural
    /// coordinate order and mass normalization (`phi^T M phi = I`).
    ///
    /// This consumes the same admitted PSD matrix produced by the material,
    /// plate, shell, or localized-joint owner. It retains off-diagonal terms
    /// and rank-deficient loss: no diagonal damping approximation is made.
    /// Cavity loss and exterior radiation remain their separate owners.
    ///
    /// Set `StructuralModes::loss_factor` to zero before attaching this
    /// viscosity. A nonzero scalar loss is refused so material dissipation
    /// cannot be counted both through the matrix and the hysteretic factor.
    /// To combine several viscous mechanisms, admit their summed matrix
    /// once through `ModalPlateViscosity` before attaching it.
    ///
    /// # Errors
    /// [`VibroError`] when the mode count differs or scalar structural loss
    /// is already active. The caller owns matching the actual mode basis,
    /// not only its size; this method does not reproject between bases.
    pub fn with_structural_viscosity(
        mut self,
        viscosity: ModalPlateViscosity,
    ) -> Result<Self, VibroError> {
        if viscosity.mode_count() != self.omegas_s.len() {
            return Err(VibroError::ShapeMismatch {
                what: "structural viscosity must use the structural mode count and basis",
            });
        }
        if self.eta_s != 0.0 {
            return Err(VibroError::BadParameter {
                what: "structural viscosity and scalar hysteretic loss are exclusive",
            });
        }
        self.structural_viscosity = Some(viscosity);
        Ok(self)
    }

    /// Attach the exact frequency image of the ORIGINAL relaxing structural
    /// material. The supplied natural frequencies must describe its relaxed
    /// equilibrium stiffness; the channels add only their excess stiffness.
    /// Full signed coupling changes both cavity pressure and exterior radiation.
    ///
    /// A scalar hysteretic loss is refused to avoid counting an unspecified
    /// material loss twice. Kelvin viscosity may coexist when it represents a
    /// separately identified physical mechanism. Source bands are checked at
    /// every solved frequency, including truncated and convergence queries.
    ///
    /// # Errors
    /// Basis size mismatch, scalar structural loss, or an existing attachment.
    /// The caller owns the actual source basis identity and normalization.
    pub fn with_structural_relaxation(
        mut self,
        relaxation: ModalStructuralRelaxation,
    ) -> Result<Self, VibroError> {
        if relaxation.mode_count() != self.omegas_s.len() {
            return Err(VibroError::ShapeMismatch {
                what: "structural relaxation must use the original structural mode basis",
            });
        }
        if self.eta_s != 0.0 || self.structural_relaxation.is_some() {
            return Err(VibroError::BadParameter {
                what: "structural relaxation requires zero scalar loss and one complete attachment",
            });
        }
        self.structural_relaxation = Some(relaxation);
        Ok(self)
    }

    /// Original hereditary material selection, without any frequency refit.
    pub fn structural_relaxation(&self) -> Option<&ModalStructuralRelaxation> {
        self.structural_relaxation.as_ref()
    }

    /// Use the cavity gas's own frequency-dependent molecular compressibility.
    ///
    /// The rigid-wall pressure basis must have been built with this exact gas
    /// density and equilibrium sound speed. Shapes and norms remain geometric;
    /// changing gas requires rebuilding the cavity, not scaling an unrelated
    /// mode table. Reservoirs are evaluated once per FRF, outside modal loops.
    /// The law affects cavity pressure, structural backreaction and the same
    /// independent cavity-work account, including all truncated solves.
    ///
    /// Set the scalar cavity loss factor to zero before attaching this owner:
    /// it cannot stand in for an unspecified mixture of molecular and wall
    /// loss. This method supplies molecular relaxation only, not thermoviscous
    /// boundary layers, bulk heat diffusion, mean flow or chemical kinetics.
    /// The equilibrium eigenfrequency diagnostic remains the lossless reference;
    /// dispersive resonances must be obtained from the loaded FRF.
    ///
    /// # Errors
    /// Refuses a different gas state or an already active scalar cavity loss.
    pub fn with_cavity_relaxation(
        mut self,
        relaxation: RelaxationState,
    ) -> Result<Self, VibroError> {
        let medium = AcousticMedium::try_from_gas(relaxation.gas())?;
        if medium.rho0 != self.medium_a.rho0 || medium.c0 != self.medium_a.c0
            || self.openings.as_ref().is_some_and(|openings| openings.gas() != relaxation.gas())
        {
            return Err(VibroError::BadParameter {
                what: "cavity basis and molecular law must use the same gas density and sound speed",
            });
        }
        if self.distributed_openings.as_ref().is_some_and(|openings|
            openings.molecular_state() != Some(&relaxation))
        {
            return Err(VibroError::BadParameter {
                what: "distributed opening and cavity compression must retain the same original molecular state",
            });
        }
        if self.internal_ducts.as_ref().is_some_and(|ducts|ducts.molecular_state()!=Some(&relaxation)) {
            return Err(VibroError::BadParameter {
                what:"internal duct and cavity compression must retain the same original molecular state",
            });
        }
        if self.eta_a != 0.0 {
            return Err(VibroError::BadParameter {
                what: "molecular cavity relaxation and scalar cavity loss are exclusive",
            });
        }
        self.cavity_relaxation = Some(relaxation);
        Ok(self)
    }

    /// Structural mode count.
    #[must_use]
    pub fn structure_count(&self) -> usize {
        self.omegas_s.len()
    }

    /// Cavity mode count.
    #[must_use]
    pub fn cavity_count(&self) -> usize {
        self.omegas_a.len()
    }

    /// Undamped coupled natural frequencies [rad/s], ascending: the
    /// roots of the conservative coupled polynomial problem. They are
    /// the singular values of the energy factor
    /// `H = [[Omega_s, -C sqrt(S)], [0, Omega_a]]`, where
    /// `S = diag(rho0 c0^2 / Lambda_q)`. Factoring `H` directly avoids
    /// squaring its condition number or balancing a nonnormal pressure /
    /// displacement pencil. Rescaling a cavity eigenfunction and its norm
    /// leaves the physical frequencies unchanged. Radiation and loss
    /// factors, hereditary structural loss, boundary admittance and molecular
    /// relaxation and explicit openings are ignored; this is the sealed
    /// equilibrium gas reference. Use the loaded FRF for dissipative/dispersive resonances.
    ///
    /// # Errors
    /// [`VibroError::EigenFailure`] if the factor is not representable or
    /// its Jacobi singular vectors have not converged. No negative or
    /// complex eigenvalue is silently replaced by a zero-frequency mode.
    pub fn undamped_natural_frequencies(&self) -> Result<Vec<f64>, VibroError> {
        let n_s = self.omegas_s.len();
        let n_a = self.omegas_a.len();
        let n = n_s + n_a;
        // For positive Omega_s, the change of coordinates
        // diag(Omega_s, S^{-1/2}) makes B^{-1} A symmetric:
        // [[Omega_s^2, -Omega_s C sqrt(S)],
        //  [-sqrt(S) C^T Omega_s, Omega_a^2 + sqrt(S) C^T C sqrt(S)]].
        // This is H^T H; the characteristic identity extends to zero
        // frequencies by continuity. In particular, a sealed cavity's
        // compliance mode remains a physical zero, not a clipped root.
        let entries = n.checked_mul(n).ok_or(VibroError::EigenFailure)?;
        let mut h = vec![0.0; entries];
        let sqrt_bulk = self.rho_c2.sqrt();
        // A sealed cavity's uniform mode gives H an exact zero row. The
        // one-sided Jacobi solver rotates columns, so assemble H^T in this
        // case. Its zero column stays exactly zero instead of becoming a
        // cancellation residue that cannot be normalized orthogonally.
        let transpose = self.omegas_a.contains(&0.0);
        for r in 0..n_s {
            h[r * n + r] = self.omegas_s[r];
            for q in 0..n_a {
                // Divide out the arbitrary pressure-mode normalization
                // before multiplying by the material scale. Forming S
                // first can overflow despite a well-scaled physical H.
                let index = if transpose {
                    (n_s + q) * n + r
                } else {
                    r * n + n_s + q
                };
                h[index] =
                    -(self.coupling[r * n_a + q] / self.lambdas[q].sqrt()) * sqrt_bulk;
            }
        }
        for q in 0..n_a {
            h[(n_s + q) * n + n_s + q] = self.omegas_a[q];
        }
        if h.iter().any(|x| !x.is_finite()) {
            return Err(VibroError::EigenFailure);
        }
        let scale = h.iter().fold(0.0_f64, |s, x| s.max(x.abs()));
        if scale == 0.0 {
            return Ok(vec![0.0; n]);
        }
        for x in &mut h {
            *x /= scale;
        }
        let svd = svd_jacobi(&h, n, n);
        // The shared SVD has a bounded sweep count. Its normalized left
        // columns must be orthonormal before their norms are accepted as
        // resonances. This checks convergence without forming H^T H.
        let tolerance = 128.0 * f64::EPSILON * n as f64;
        for p in 0..n {
            if svd.sigma[p] == 0.0 {
                continue;
            }
            for q in p..n {
                if svd.sigma[q] == 0.0 {
                    continue;
                }
                let mut dot = 0.0;
                for i in 0..n {
                    dot = svd.u[i * n + p].mul_add(svd.u[i * n + q], dot);
                }
                let expected = if p == q { 1.0 } else { 0.0 };
                if !dot.is_finite() || (dot - expected).abs() > tolerance {
                    return Err(VibroError::EigenFailure);
                }
            }
        }
        let roots: Vec<f64> = svd.sigma.iter().rev().map(|s| s * scale).collect();
        if roots.iter().any(|w| !w.is_finite())
            || (roots[0] == 0.0 && self.omegas_s.iter().chain(&self.omegas_a).all(|w| *w > 0.0))
        {
            return Err(VibroError::EigenFailure);
        }
        Ok(roots)
    }

    /// Solve the coupled frequency response at `omega` for the given
    /// structural modal forces, with the complete power breakdown.
    ///
    /// # Errors
    /// [`VibroError`] on bad frequency, force-shape mismatch, or a
    /// singular coupled system.
    pub fn frf(&self, omega: f64, modal_force: &[C64]) -> Result<VibroResponse, VibroError> {
        self.frf_truncated(omega, modal_force, self.omegas_s.len(), self.omegas_a.len())
    }

    /// Drive the same coupled structure, cavity and exterior with both
    /// structural modal forces and prescribed acoustic volume injection.
    ///
    /// `cavity_volume_flow[q] = integral(psi_q s dV) + integral(psi_q v_in dA)`
    /// uses the ORIGINAL pressure eigenfunction and its normalization, with
    /// distributed source density `s` [1/s] or inward boundary velocity
    /// `v_in` [m/s]. For a compact source at `x`, its contribution is
    /// `psi_q(x) Q` for physical volume flow `Q` [m^3/s]. Rescaling `psi_q`
    /// requires rescaling this projection as well as its norm and coupling.
    /// No division by the mode norm belongs in the supplied source vector.
    ///
    /// A positive source compresses a sealed cavity. Pressure reacts on the
    /// structure through the original reciprocal interface, and may transfer
    /// power OUT of the cavity. Both source powers remain signed, including
    /// an actuator absorbing work from another coherent source. Structural
    /// wall motion already represented in `coupling` must not be supplied
    /// again as volume injection. This is a prescribed linear source; it does
    /// not infer an actuator impedance, nonlinear jet or source mechanism.
    ///
    /// # Errors
    /// As [`Self::frf`], plus a cavity-source shape or non-finite-source refusal.
    pub fn frf_with_sources(
        &self,
        omega: f64,
        modal_force: &[C64],
        cavity_volume_flow: &[C64],
    ) -> Result<VibroResponse, VibroError> {
        self.frf_truncated_with_sources(
            omega,
            modal_force,
            cavity_volume_flow,
            self.omegas_s.len(),
            self.omegas_a.len(),
        )
    }

    /// [`Self::frf`] restricted to the first `keep_s` structural and
    /// `keep_a` cavity modes — the observability hook the convergence
    /// check uses.
    ///
    /// # Errors
    /// As for [`Self::frf`], plus a refusal on zero retained modes.
    pub fn frf_truncated(
        &self,
        omega: f64,
        modal_force: &[C64],
        keep_s: usize,
        keep_a: usize,
    ) -> Result<VibroResponse, VibroError> {
        self.solve_sources(omega, modal_force, None, keep_s, keep_a)
    }

    /// [`Self::frf_with_sources`] on retained prefixes of both original bases.
    /// Both source vectors still name the FULL bases, so changing a retained
    /// count never changes the meaning or normalization of a source entry.
    ///
    /// # Errors
    /// As [`Self::frf_with_sources`], plus invalid retained mode counts.
    pub fn frf_truncated_with_sources(
        &self,
        omega: f64,
        modal_force: &[C64],
        cavity_volume_flow: &[C64],
        keep_s: usize,
        keep_a: usize,
    ) -> Result<VibroResponse, VibroError> {
        self.solve_sources(omega, modal_force, Some(cavity_volume_flow), keep_s, keep_a)
    }

    fn solve_sources(
        &self,
        omega: f64,
        modal_force: &[C64],
        cavity_volume_flow: Option<&[C64]>,
        keep_s: usize,
        keep_a: usize,
    ) -> Result<VibroResponse, VibroError> {
        if !(omega > 0.0 && omega.is_finite()) {
            return Err(VibroError::BadParameter {
                what: "frequency must be positive and finite",
            });
        }
        if self
            .cavity_boundary
            .as_ref()
            .is_some_and(|boundary| boundary.omega != omega)
        {
            return Err(VibroError::BadParameter {
                what: "cavity boundary admittance must be evaluated at the solved angular frequency",
            });
        }
        let z_modal = self
            .z_modal
            .as_ref()
            .map(|loading| loading.at_omega(omega))
            .transpose()?;
        let opening_frequency = match (&self.openings, &self.distributed_openings) {
            (Some(law), None) => Some(openings::CoupledOpeningFrequency::Compact(law.at_frequency(omega)?)),
            (None, Some(law)) => Some(openings::CoupledOpeningFrequency::Distributed(law.at_frequency(omega)?)),
            (None, None) => None,
            _ => return Err(VibroError::BadParameter {
                what: "compact and distributed openings cannot duplicate one exterior",
            }),
        };
        let internal_frequency=self.internal_ducts.as_ref()
            .map(|ducts|ducts.at_frequency(omega)).transpose()?;
        let relaxation = self.structural_relaxation.as_ref()
            .map(|material| material.at_frequency(omega)).transpose()?;
        let n_s_full = self.omegas_s.len();
        let n_a_full = self.omegas_a.len();
        if modal_force.len() != n_s_full {
            return Err(VibroError::ShapeMismatch {
                what: "modal force length must equal the structural mode count",
            });
        }
        if cavity_volume_flow.is_some_and(|flow| flow.len() != n_a_full) {
            return Err(VibroError::ShapeMismatch {
                what: "cavity volume-flow length must equal the cavity mode count",
            });
        }
        if modal_force
            .iter()
            .chain(cavity_volume_flow.unwrap_or(&[]))
            .any(|value| !value.re.is_finite() || !value.im.is_finite())
        {
            return Err(VibroError::BadParameter {
                what: "structural forces and cavity volume flows must be finite",
            });
        }
        if keep_s == 0 || keep_s > n_s_full || keep_a == 0 || keep_a > n_a_full {
            return Err(VibroError::BadParameter {
                what: "retained mode counts must be in 1..=basis size",
            });
        }
        let opening_unknowns = opening_frequency.as_ref().map_or(0, |openings| openings.unknown_count());
        if self.internal_ducts.as_ref().is_some_and(|ducts|keep_a<ducts.basis().compartment_count()) {
            return Err(VibroError::BadParameter {
                what:"connected-cavity truncation must retain every uniform compression coordinate",
            });
        }
        let internal_offset=keep_s+keep_a+opening_unknowns;
        let n = internal_offset + internal_frequency.as_ref().map_or(0,|ducts|ducts.unknown_count());
        let w2 = omega * omega;
        if !w2.is_finite() || w2 == 0.0 {
            return Err(VibroError::BadParameter {
                what: "squared angular frequency is unrepresentable",
            });
        }
        let compliance = self
            .cavity_relaxation
            .as_ref()
            .map(|law| {
                law.caloric_response(omega)
                    .map(|response| response.bulk_modulus_pa.recip())
                    .map_err(|_| VibroError::BadParameter {
                        what: "cavity molecular compressibility is unrepresentable",
                    })
            })
            .transpose()?;
        let acoustic_mass =
            compliance.map_or(C64::from_re(w2), |beta| beta.scale(self.rho_c2).scale(w2));
        if !acoustic_mass.re.is_finite()
            || !acoustic_mass.im.is_finite()
            || acoustic_mass.re <= 0.0
            || acoustic_mass.im < 0.0
        {
            return Err(VibroError::BadParameter {
                what: "cavity dynamic pressure mass must be finite and passive",
            });
        }
        let mut mat = vec![C64::ZERO; n * n];
        for r in 0..keep_s {
            let wr2 = self.omegas_s[r] * self.omegas_s[r];
            // Under e^{-i omega t} the DISSIPATIVE hysteretic stiffness
            // is k (1 - i eta); the +i eta sign feeds energy in (the
            // power audit below is the executable proof).
            mat[r * n + r] = C64::new(wr2 - w2, -wr2 * self.eta_s);
            if let Some(viscosity) = &self.structural_viscosity {
                let c = viscosity.matrix_per_s();
                for s in 0..keep_s {
                    mat[r * n + s] = mat[r * n + s] - C64::new(0.0, omega * c[r * n_s_full + s]);
                }
            }
            for q in 0..keep_a {
                mat[r * n + (keep_s + q)] = C64::from_re(-self.coupling[r * n_a_full + q]);
            }
            if let Some(z) = z_modal {
                // Radiation force -Zm v = i omega Zm b moves to the
                // left as -i omega Zm b.
                for s in 0..keep_s {
                    let zc = z[r * n_s_full + s];
                    mat[r * n + s] = mat[r * n + s] - C64::new(0.0, omega) * zc;
                }
            }
        }
        for q in 0..keep_a {
            let wq2 = self.omegas_a[q] * self.omegas_a[q];
            let row = keep_s + q;
            mat[row * n + row] =
                C64::new(wq2 - acoustic_mass.re, -wq2 * self.eta_a - acoustic_mass.im);
            let scale = self.rho_c2 / self.lambdas[q] * w2;
            for r in 0..keep_s {
                mat[row * n + r] = C64::from_re(-scale * self.coupling[r * n_a_full + q]);
            }
            if let Some(boundary) = &self.cavity_boundary {
                // Q_out = B a replaces prescribed inward Q by Q - B a.
                // The exp(-i omega t) weak boundary term is -i omega B,
                // normalized by the SAME equilibrium K/Lambda as sources.
                let rate = C64::new(0.0, -omega * (self.rho_c2 / self.lambdas[q]));
                for s in 0..keep_a {
                    mat[row * n + keep_s + s] =
                        mat[row * n + keep_s + s] + rate * boundary.matrix[q * n_a_full + s];
                }
            }
        }
        if let Some(openings) = &opening_frequency {
            openings.add_operator(omega, self.rho_c2, &self.lambdas, &mut mat, keep_s, keep_a, n)?;
        }
        if let Some(material) = &relaxation {
            material.add_stiffness(&mut mat, n, keep_s)?;
        }
        if let Some(ducts)=&internal_frequency {
            ducts.add_operator(omega,self.rho_c2,&self.lambdas,&mut mat,keep_s,keep_a,internal_offset,n)?;
        }
        let mut rhs = vec![C64::ZERO; n];
        rhs[..keep_s].copy_from_slice(&modal_force[..keep_s]);
        if let Some(flow) = cavity_volume_flow {
            for q in 0..keep_a {
                // The pressure weak form uses -i omega Q with exp(-i omega t).
                // Scale by equilibrium K/ Lambda just as for the reciprocal
                // structural boundary term; molecular K(omega) is already in
                // the pressure mass and must not be counted a second time.
                rhs[keep_s + q] =
                    C64::new(0.0, -omega) * flow[q].scale(self.rho_c2 / self.lambdas[q]);
                if !rhs[keep_s + q].re.is_finite() || !rhs[keep_s + q].im.is_finite() {
                    return Err(VibroError::BadParameter {
                        what: "cavity source acceleration is unrepresentable",
                    });
                }
            }
        }
        let lu = lu_complex(&mat, n).map_err(|_| VibroError::Singular)?;
        lu.solve(&mut rhs);
        let b: Vec<C64> = rhs[..keep_s].to_vec();
        let a: Vec<C64> = rhs[keep_s..keep_s + keep_a].to_vec();
        let openings = opening_frequency.as_ref().map(|law| {
            law.response(omega, &b, &a, &rhs[keep_s + keep_a..internal_offset])
        }).transpose()?;

        let internal_ducts=internal_frequency.as_ref().map(|ducts|
            ducts.response(&a,&rhs[internal_offset..])).transpose()?;

        // Power accounting (e^{-i omega t}: v_r = -i omega b_r).
        let vel = |b_r: C64| C64::new(0.0, -omega) * b_r;
        let mut structural_input = 0.0;
        let mut structural = 0.0;
        let mut interface = 0.0;
        for r in 0..keep_s {
            let v = vel(b[r]);
            structural_input += 0.5 * (modal_force[r] * v.conj()).re;
            let wr2 = self.omegas_s[r] * self.omegas_s[r];
            structural += 0.5 * omega * self.eta_s * wr2 * b[r].norm_sq();
            // Pressure force on structure = +SUM_q C_rq a_q; power INTO
            // the cavity is minus the power that force delivers to the
            // structure.
            let mut f_p = C64::ZERO;
            for (q, aq) in a.iter().enumerate() {
                f_p = f_p + aq.scale(self.coupling[r * n_a_full + q]);
            }
            interface -= 0.5 * (f_p * v.conj()).re;
        }
        if let Some(viscosity) = &self.structural_viscosity {
            // C = SUM (sqrt(R) h) (sqrt(R) h)^T. Channel squares retain
            // nonnegative work even near a loss nullspace; use the retained
            // prefix of each original channel, exactly as the principal C
            // block assembled above. Scaling before squaring also avoids
            // an arbitrary reference resistance underflowing the work.
            let root_r = viscosity.reference_resistance_n_s_m().sqrt();
            for channel in viscosity.channel_shapes() {
                let mut rate = C64::ZERO;
                for r in 0..keep_s {
                    rate = rate + vel(b[r]).scale(channel[r] * root_r);
                }
                structural += 0.5 * rate.norm_sq();
            }
        }
        let (structural_relaxation_stored_energy_j, structural_relaxation) = relaxation
            .as_ref().map(|material| material.energy_and_heat(&b)).transpose()?
            .unwrap_or((0.0, 0.0));
        structural += structural_relaxation;
        let mut cavity = 0.0;
        let mut acoustic_input = 0.0;
        for (q, aq) in a.iter().enumerate() {
            if let Some(flow) = cavity_volume_flow {
                acoustic_input += 0.5 * (*aq * flow[q].conj()).re;
            }
            // Cavity oscillator mass Lambda_q / (rho0 c0^2 omega^2)
            // in the pressure coordinate: hysteretic dissipation
            // 1/2 omega eta_a (Lambda/(rho c^2)) (omega_q/omega)^2 |a_q|^2.
            let wq2 = self.omegas_a[q] * self.omegas_a[q];
            let coefficient = if let Some(beta) = compliance {
                // Local pressure work from the constitutive compressibility,
                // independent of the interface-force accounting above. Unlike
                // stiffness-proportional loss it includes the uniform mode.
                0.5 * omega * self.lambdas[q] * beta.im
            } else {
                0.5 * self.eta_a * self.lambdas[q] / self.rho_c2 * wq2 / omega
            };
            cavity += coefficient * aq.norm_sq();
        }
        let cavity_boundary = self
            .cavity_boundary
            .as_ref()
            .map_or(0.0, |boundary| boundary.outward_power(&a));
        cavity += cavity_boundary;
        let cavity_openings = openings.as_ref().map_or(0.0, |o| o.cavity_outward_power_w);
        let opening_necks = openings.as_ref().map_or(0.0, |o| o.neck_dissipation_w);
        let radiated = openings.as_ref().map_or_else(
            || z_modal.map_or(0.0, |z| radiation::outward_power(z, n_s_full, omega, &b)),
            |o| o.exterior_power_w,
        );
        let input = structural_input + acoustic_input;
        let cavity_connections=internal_ducts.as_ref().map_or(0.0,|d|d.net_cavity_work_w);
        let internal_duct_heat=internal_ducts.as_ref().map_or(0.0,|d|d.dissipation_w);
        let balance = input - structural - cavity - opening_necks - internal_duct_heat - radiated;
        let denom = input
            .abs()
            .max(structural_input.abs())
            .max(acoustic_input.abs())
            .max(structural.abs() + cavity.abs() + opening_necks.abs() + internal_duct_heat.abs() + radiated.abs())
            .max(1e-300);
        let iface_denom = interface
            .abs()
            .max(acoustic_input.abs())
            .max(cavity.abs())
            .max(cavity_openings.abs())
            .max(cavity_connections.abs())
            .max(1e-300);
        Ok(VibroResponse {
            omega,
            b,
            a,
            openings,
            internal_ducts,
            structural_relaxation_stored_energy_j,
            power: PowerBreakdown {
                input,
                structural_input,
                acoustic_input,
                structural,
                structural_relaxation,
                interface,
                cavity,
                cavity_boundary,
                cavity_openings,
                opening_necks,
                cavity_connections,
                internal_ducts:internal_duct_heat,
                radiated,
                balance_residual: balance / denom,
                interface_residual: (interface + acoustic_input - cavity - cavity_openings - cavity_connections) / iface_denom,
            },
        })
    }

    /// Solve on full and half-retained bases, requiring the relative active
    /// input-power, complex reference-energy and explicit opening-flow deltas
    /// to lie within `tolerance`.
    ///
    /// With missing coordinates extended by zero, the response comparison is
    /// `sqrt(E(full - half) / E(full))`, where the original mass-normalized
    /// structural and cavity bases give the positive reference metric
    ///
    /// ```text
    /// 4 E(b, a) = sum_r (omega^2 + omega_r^2) |b_r|^2
    ///          + sum_q Lambda_q/(rho0 c0^2) (1 + omega_q^2/omega^2) |a_q|^2.
    /// ```
    ///
    /// These are structural kinetic/strain and fluid compression/kinetic
    /// energies of the lossless reference fields, not a sum of displacement
    /// and pressure coefficients with incompatible units. Rescaling a cavity
    /// mode changes `Lambda_q` and `a_q` reciprocally and leaves this norm
    /// unchanged. Comparing the complex difference retains phase error even
    /// when the two solutions have equal energies or zero net source power.
    /// Zero full and half fields have zero relative error. The fluid terms
    /// follow the acoustic volume energies in the [ANSYS Theory Reference].
    ///
    /// This measures sensitivity to this one basis reduction; it does not
    /// bound pointwise pressure, a quiet notch, or modes absent from both
    /// bases. Attached dispersive materials/boundaries and exterior radiation
    /// retain their own storage: this fixed reference norm is not a claim
    /// about their additional stored energy. Explicit openings remain in both
    /// solves and also compare their complete complex volume-flow vectors
    /// separately at their inner and outer faces. Internal finite ducts remain
    /// in both solves, and every physical compartment retains its uniform mode.
    ///
    /// [ANSYS Theory Reference]: https://ansyshelp.ansys.com/public/Views/Secured/corp/v252/en/ans_thry/thyacous_aoq.html
    ///
    /// # Errors
    /// As for [`Self::frf`], plus the truncation refusal.
    pub fn frf_with_convergence(
        &self,
        omega: f64,
        modal_force: &[C64],
        tolerance: f64,
    ) -> Result<ConvergedResponse, VibroError> {
        self.sources_with_convergence(omega, modal_force, None, tolerance)
    }

    /// [`Self::frf_with_sources`] with the same observed full-versus-halved
    /// modal convergence check as [`Self::frf_with_convergence`]. The same
    /// physical force/flow projections drive both solves. Total signed source
    /// power and the complex response energy norm are both compared, including
    /// when coherent structural/acoustic sources exchange cancelling work.
    ///
    /// # Errors
    /// As [`Self::frf_with_sources`], plus the original truncation refusal.
    pub fn frf_with_sources_and_convergence(
        &self,
        omega: f64,
        modal_force: &[C64],
        cavity_volume_flow: &[C64],
        tolerance: f64,
    ) -> Result<ConvergedResponse, VibroError> {
        self.sources_with_convergence(omega, modal_force, Some(cavity_volume_flow), tolerance)
    }

    fn sources_with_convergence(
        &self,
        omega: f64,
        modal_force: &[C64],
        cavity_volume_flow: Option<&[C64]>,
        tolerance: f64,
    ) -> Result<ConvergedResponse, VibroError> {
        if !(tolerance > 0.0 && tolerance.is_finite()) {
            return Err(VibroError::BadParameter {
                what: "truncation tolerance must be positive and finite",
            });
        }
        let n_s = self.omegas_s.len();
        let n_a = self.omegas_a.len();
        let full = self.solve_sources(omega, modal_force, cavity_volume_flow, n_s, n_a)?;
        let half_s = (n_s / 2).max(1);
        let uniform_modes=self.internal_ducts.as_ref().map_or(1,|ducts|ducts.basis().compartment_count());
        let half_a = (n_a / 2).max(uniform_modes);
        let half = self.solve_sources(omega, modal_force, cavity_volume_flow, half_s, half_a)?;
        if !full.power.input.is_finite() || !half.power.input.is_finite() {
            return Err(VibroError::BadParameter {
                what: "modal convergence power comparison is unrepresentable",
            });
        }
        let denom = full.power.input.abs().max(1e-300);
        let input_power_delta = (full.power.input - half.power.input).abs() / denom;
        let energy_norm_delta = self.response_energy_norm_delta(&full, &half)?;
        let opening_flow_delta = openings::flow_delta(full.openings.as_ref(), half.openings.as_ref())?;
        let internal_duct_flow_delta=connections::flow_delta(full.internal_ducts.as_ref(),half.internal_ducts.as_ref())?;
        let truncation_delta = input_power_delta.max(energy_norm_delta).max(opening_flow_delta).max(internal_duct_flow_delta);
        if truncation_delta > tolerance {
            return Err(VibroError::TruncationNotConverged {
                relative_delta: truncation_delta,
                tolerance,
            });
        }
        Ok(ConvergedResponse {
            response: full,
            truncation_delta,
            input_power_delta,
            energy_norm_delta,
            opening_flow_delta,
            internal_duct_flow_delta,
            mode_counts: (n_s, n_a, half_s, half_a),
        })
    }

    fn response_energy_norm_delta(
        &self,
        full: &VibroResponse,
        half: &VibroResponse,
    ) -> Result<f64, VibroError> {
        let mut full_norm = 0.0;
        let mut error_norm = 0.0;
        let mut accumulate = |value: C64, reduced: C64, weight: f64| {
            // Accumulate square-root energy without squaring raw coefficients:
            // cavity normalization and small source amplitudes must not turn
            // representable physical errors into underflowed coefficient squares.
            full_norm = fs_math::det::hypot(full_norm, weight * value.abs());
            error_norm = fs_math::det::hypot(error_norm, weight * (value - reduced).abs());
        };
        for (r, &value) in full.b.iter().enumerate() {
            let weight = fs_math::det::hypot(full.omega, self.omegas_s[r]);
            accumulate(value, half.b.get(r).copied().unwrap_or(C64::ZERO), weight);
        }
        let root_bulk = self.rho_c2.sqrt();
        for (q, &value) in full.a.iter().enumerate() {
            let weight = (self.lambdas[q].sqrt() / root_bulk)
                * fs_math::det::hypot(1.0, self.omegas_a[q] / full.omega);
            accumulate(value, half.a.get(q).copied().unwrap_or(C64::ZERO), weight);
        }
        if !full_norm.is_finite() || !error_norm.is_finite() {
            return Err(VibroError::BadParameter {
                what: "modal convergence energy norm is unrepresentable",
            });
        }
        Ok(if full_norm == 0.0 {
            if error_norm == 0.0 {
                0.0
            } else {
                f64::INFINITY
            }
        } else {
            error_norm / full_norm
        })
    }
}

#[cfg(test)]
fn with_radiation_cx<R>(f: impl FnOnce(&fs_exec::Cx<'_>, &fs_exec::CancelGate) -> R) -> R {
    let gate = fs_exec::CancelGate::new_clock_free();
    let pool = fs_alloc::ArenaPool::new(fs_alloc::ArenaConfig::default());
    pool.scope(|arena| {
        let cx = fs_exec::Cx::new(
            &gate,
            arena,
            fs_exec::StreamKey {
                seed: 19,
                kernel_id: 6,
                tile: 0,
                iteration: 0,
            },
            fs_exec::Budget::INFINITE,
            fs_exec::ExecMode::Deterministic,
        );
        f(&cx, &gate)
    })
}

#[cfg(test)]
fn radiation_sample(omega: f64, modes: usize, matrix: Vec<C64>) -> ModalRadiationLoading {
    with_radiation_cx(|cx, _| ModalRadiationLoading::try_new(omega, modes, matrix, cx).unwrap())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_air() -> AcousticMedium {
        AcousticMedium::air()
    }

    /// Deterministic small model used across tests: n_s structure
    /// modes, n_a cavity modes, fixed synthetic data.
    fn synthetic_model(
        n_s: usize,
        n_a: usize,
        coupling_scale: f64,
        eta_s: f64,
        eta_a: f64,
    ) -> VibroacousticModel {
        let air = test_air();
        let structure = StructuralModes {
            omegas: (0..n_s).map(|r| 100.0 + 60.0 * r as f64).collect(),
            shapes: (0..n_s).map(|r| vec![1.0 + 0.1 * r as f64]).collect(),
            loss_factor: eta_s,
        };
        let cavity = CavityModes {
            omegas: (0..n_a).map(|q| 140.0 + 90.0 * q as f64).collect(),
            lambdas: (0..n_a).map(|q| 0.02 + 0.005 * q as f64).collect(),
            interface: (0..n_a).map(|q| vec![1.0 - 0.05 * q as f64]).collect(),
            loss_factor: eta_a,
            rho0: air.rho0,
            c0: air.c0,
        };
        let coupling: Vec<f64> = (0..n_s * n_a)
            .map(|i| coupling_scale * (1.0 + 0.3 * (i % 5) as f64))
            .collect();
        VibroacousticModel::try_new(&structure, &cavity, coupling, None).expect("model")
    }

    #[test]
    fn coupling_overlap_matches_closed_form() {
        // Plate mode sin(p pi x/a) sin(q pi y/b) against cavity mode
        // cos(l pi x/a) cos(m pi y/b): the overlap factorizes into 1D
        // integrals with the closed form
        // INT_0^L sin(p pi x/L) cos(l pi x/L) dx
        //   = (L p / pi) (1 - (-1)^(p+l)) / (p^2 - l^2)   for p != l,
        //   = 0 for p = l.
        let (a, b) = (0.42, 0.31);
        let air = test_air();
        let one_d = |p: usize, l: usize, len: f64| -> f64 {
            if p == l {
                0.0
            } else {
                let pf = p as f64;
                let lf = l as f64;
                let parity = if (p + l).is_multiple_of(2) { 0.0 } else { 2.0 };
                len * pf * parity / (core::f64::consts::PI * (pf * pf - lf * lf))
            }
        };
        let pi = core::f64::consts::PI;
        let (nx, ny) = (200usize, 200usize);
        let (dx, dy) = (a / nx as f64, b / ny as f64);
        let mut points = Vec::new();
        for i in 0..nx {
            for j in 0..ny {
                points.push([(i as f64 + 0.5) * dx, (j as f64 + 0.5) * dy]);
            }
        }
        let areas = vec![dx * dy; points.len()];
        for &(p, q, l, m) in &[(1usize, 1usize, 0usize, 0usize), (2, 1, 1, 0), (3, 2, 2, 1)] {
            let phi: Vec<f64> = points
                .iter()
                .map(|&[x, y]| {
                    fs_math::det::sin(p as f64 * pi * x / a)
                        * fs_math::det::sin(q as f64 * pi * y / b)
                })
                .collect();
            let psi: Vec<f64> = points
                .iter()
                .map(|&[x, y]| det_cos(l as f64 * pi * x / a) * det_cos(m as f64 * pi * y / b))
                .collect();
            let structure = StructuralModes {
                omegas: vec![1.0],
                shapes: vec![phi],
                loss_factor: 0.0,
            };
            let cavity = CavityModes {
                omegas: vec![1.0],
                lambdas: vec![1.0],
                interface: vec![psi],
                loss_factor: 0.0,
                rho0: air.rho0,
                c0: air.c0,
            };
            let c = assemble_coupling(&structure, &cavity, &areas).expect("coupling");
            let exact = one_d(p, l, a) * one_d(q, m, b);
            let err = (c[0] - exact).abs();
            let scale = exact.abs().max(1e-6);
            assert!(
                err < 1e-4 * scale.max(1e-3),
                "overlap ({p},{q})x({l},{m}): {} vs {exact} (err {err:.2e})",
                c[0]
            );
        }
        println!(
            "{{\"suite\":\"fs-couple-vibro\",\"case\":\"coupling-overlap\",\"verdict\":\"pass\"}}"
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)] // one coherent split gate + mutation arm
    fn two_oscillator_split_matches_closed_form_and_dropped_coupling_is_caught() {
        use core::fmt::Write as _;
        // One plate mode + one cavity mode: the coupled squares solve
        // x^2 - x (ws^2 + wc^2 + K) + ws^2 wc^2 = 0 with
        // K = rho0 c0^2 C^2 / Lambda. The engine's undamped pencil must
        // reproduce both roots to 1e-8 relative across a coupling sweep;
        // the DROPPED-COUPLING mutation (C = 0) collapses the split to
        // the uncoupled frequencies and is caught by the same gate.
        let ws = 2.0 * core::f64::consts::PI * 180.0;
        let wc = 2.0 * core::f64::consts::PI * 210.0;
        let air = test_air();
        let rho0 = air.rho0;
        let c0 = air.c0;
        let lambda = 0.012;
        let mut rows = String::new();
        let mut first = true;
        for &c_val in &[1e-5, 1e-4, 1e-3, 3e-3, 1e-2] {
            let structure = StructuralModes {
                omegas: vec![ws],
                shapes: vec![vec![1.0]],
                loss_factor: 0.0,
            };
            let cavity = CavityModes {
                omegas: vec![wc],
                lambdas: vec![lambda],
                interface: vec![vec![1.0]],
                loss_factor: 0.0,
                rho0,
                c0,
            };
            let model =
                VibroacousticModel::try_new(&structure, &cavity, vec![c_val], None).expect("model");
            let freqs = model.undamped_natural_frequencies().expect("pencil");
            assert_eq!(freqs.len(), 2);
            let k = rho0 * c0 * c0 * c_val * c_val / lambda;
            let s = ws * ws + wc * wc + k;
            let disc = (s * s - 4.0 * ws * ws * wc * wc).sqrt();
            let x_lo = 0.5 * (s - disc);
            let x_hi = f64::midpoint(s, disc);
            let rel_lo = (freqs[0] - x_lo.sqrt()).abs() / x_lo.sqrt();
            let rel_hi = (freqs[1] - x_hi.sqrt()).abs() / x_hi.sqrt();
            assert!(
                rel_lo < 1e-8 && rel_hi < 1e-8,
                "split at C={c_val}: engine ({}, {}) vs closed form ({}, {}) rel ({rel_lo:.2e}, {rel_hi:.2e})",
                freqs[0],
                freqs[1],
                x_lo.sqrt(),
                x_hi.sqrt()
            );
            write!(
                rows,
                "{}{{\"c\":{c_val},\"lo_rel\":{rel_lo:.2e},\"hi_rel\":{rel_hi:.2e}}}",
                if first { "" } else { "," }
            )
            .expect("write");
            first = false;
        }
        // Strong coupling widens the split beyond the uncoupled gap.
        let strong = {
            let structure = StructuralModes {
                omegas: vec![ws],
                shapes: vec![vec![1.0]],
                loss_factor: 0.0,
            };
            let cavity = CavityModes {
                omegas: vec![wc],
                lambdas: vec![lambda],
                interface: vec![vec![1.0]],
                loss_factor: 0.0,
                rho0,
                c0,
            };
            VibroacousticModel::try_new(&structure, &cavity, vec![0.2], None)
                .expect("model")
                .undamped_natural_frequencies()
                .expect("pencil")
        };
        let dropped = {
            let structure = StructuralModes {
                omegas: vec![ws],
                shapes: vec![vec![1.0]],
                loss_factor: 0.0,
            };
            let cavity = CavityModes {
                omegas: vec![wc],
                lambdas: vec![lambda],
                interface: vec![vec![1.0]],
                loss_factor: 0.0,
                rho0,
                c0,
            };
            VibroacousticModel::try_new(&structure, &cavity, vec![0.0], None)
                .expect("model")
                .undamped_natural_frequencies()
                .expect("pencil")
        };
        let split_strong = strong[1] - strong[0];
        let split_dropped = dropped[1] - dropped[0];
        assert!(
            split_strong > 1.2 * (wc - ws),
            "strong coupling must widen the split: {split_strong} vs uncoupled {}",
            wc - ws
        );
        assert!(
            (split_dropped - (wc - ws)).abs() < 1e-8 * wc,
            "dropped coupling must collapse to the uncoupled gap"
        );
        println!(
            "{{\"suite\":\"fs-couple-vibro\",\"case\":\"two-oscillator-split\",\"rows\":[{rows}],\"verdict\":\"pass\"}}"
        );
    }

    #[test]
    fn light_fluid_added_mass_downshift_is_first_order() {
        // Perturbation limit: the structural root of the split
        // polynomial sits at x = ws^2 + K ws^2 / (ws^2 - wc^2) + O(K^2)
        // (a DOWNSHIFT for wc > ws). First-order falsifier: halving K
        // must reduce the defect against the linear formula by ~4x.
        let ws = 2.0 * core::f64::consts::PI * 120.0;
        let wc = 2.0 * core::f64::consts::PI * 400.0;
        let air = test_air();
        let rho0 = air.rho0;
        let c0 = air.c0;
        let lambda = 0.02;
        let defect = |c_val: f64| -> (f64, f64) {
            let structure = StructuralModes {
                omegas: vec![ws],
                shapes: vec![vec![1.0]],
                loss_factor: 0.0,
            };
            let cavity = CavityModes {
                omegas: vec![wc],
                lambdas: vec![lambda],
                interface: vec![vec![1.0]],
                loss_factor: 0.0,
                rho0,
                c0,
            };
            let freqs = VibroacousticModel::try_new(&structure, &cavity, vec![c_val], None)
                .expect("model")
                .undamped_natural_frequencies()
                .expect("pencil");
            let k = rho0 * c0 * c0 * c_val * c_val / lambda;
            let x_linear = ws * ws + k * ws * ws / (ws * ws - wc * wc);
            let x_engine = freqs[0] * freqs[0];
            ((x_engine - x_linear).abs(), k)
        };
        let (d1, k1) = defect(2e-3);
        // K scales as C^2, so C / sqrt(2) halves K and the O(K^2)
        // defect against the LINEAR formula must drop ~4x.
        let (d2, _) = defect(2e-3 / core::f64::consts::SQRT_2);
        // Downshift direction: engine root below the uncoupled one.
        let (base, _) = defect(0.0);
        assert!(base < 1e-9 * ws * ws, "zero coupling must be exact");
        assert!(d1 > 0.0 && d2 > 0.0, "finite-K defects must be nonzero");
        let ratio = d1 / d2;
        assert!(
            (3.0..5.0).contains(&ratio),
            "halving K must reduce the O(K^2) defect ~4x, got {ratio:.2} (d1 {d1:.3e}, d2 {d2:.3e}, K {k1:.3e})"
        );
        println!(
            "{{\"suite\":\"fs-couple-vibro\",\"case\":\"added-mass-first-order\",\"quartering\":{ratio:.2},\"verdict\":\"pass\"}}"
        );
    }

    #[test]
    fn energy_balance_is_exact_and_one_sided_normal_flip_is_caught() {
        use core::fmt::Write as _;
        // The per-frequency identities input = structural + interface
        // and interface = cavity are EXACT for the discrete system (the
        // derivation lives in the power-accounting code), so the
        // residuals must sit at solver roundoff across frequencies and
        // mode subsets. The MUTATION arm rebuilds the 2x2 system with
        // the interface normal flipped in the STRUCTURE row only (the
        // engine's shared coupling matrix makes that inconsistency
        // unrepresentable through the public API, so the arm is
        // hand-assembled here) — its balance residual must blow up.
        let model = synthetic_model(3, 4, 2e-3, 0.02, 0.008);
        let force: Vec<C64> = vec![C64::ONE, C64::new(0.3, 0.2), C64::new(-0.4, 0.1)];
        let mut rows = String::new();
        let mut first = true;
        for &omega in &[60.0, 101.0, 139.5, 220.0, 400.0] {
            let sol = model.frf(omega, &force).expect("frf");
            assert!(
                sol.power.balance_residual.abs() < 1e-10,
                "balance residual {:.3e} at omega {omega}",
                sol.power.balance_residual
            );
            assert!(
                sol.power.interface_residual.abs() < 1e-10,
                "interface residual {:.3e} at omega {omega}",
                sol.power.interface_residual
            );
            assert!(sol.power.input > 0.0 && sol.power.structural >= 0.0);
            write!(
                rows,
                "{}{{\"omega\":{omega},\"balance\":{:.2e},\"interface\":{:.2e}}}",
                if first { "" } else { "," },
                sol.power.balance_residual,
                sol.power.interface_residual
            )
            .expect("write");
            first = false;
        }
        // Hand-assembled 2x2 with a one-sided normal flip. NOTE (a
        // finding from executing this arm): the input-balance identity
        // closes TAUTOLOGICALLY for whatever system was assembled,
        // because the audit's interface power uses the same assembled
        // row — a globally flipped normal is merely the other (equally
        // consistent) convention. What a one-SIDED flip breaks is the
        // cross-row identity interface == cavity dissipation, so THAT
        // residual is the discriminating alarm.
        let air = test_air();
        let (ws, wc, lambda, rho_c2, c_val, eta_s, eta_a, omega) = (
            100.0f64,
            140.0f64,
            0.02f64,
            air.rho0 * air.c0 * air.c0,
            2e-3f64,
            0.02f64,
            0.01f64,
            120.0f64,
        );
        let w2 = omega * omega;
        // Returns (balance_residual, interface_vs_cavity_residual).
        let solve2 = |c_structure_row: f64| -> (f64, f64) {
            let mat = [
                C64::new(ws * ws - w2, -ws * ws * eta_s),
                C64::from_re(-c_structure_row),
                C64::from_re(-rho_c2 / lambda * w2 * c_val),
                C64::new(wc * wc - w2, -wc * wc * eta_a),
            ];
            let lu = lu_complex(&mat, 2).expect("2x2");
            let mut rhs = [C64::ONE, C64::ZERO];
            lu.solve(&mut rhs);
            let (b, aq) = (rhs[0], rhs[1]);
            let v = C64::new(0.0, -omega) * b;
            let input = 0.5 * (C64::ONE * v.conj()).re;
            let structural = 0.5 * omega * eta_s * ws * ws * b.norm_sq();
            let interface = -0.5 * (aq.scale(c_structure_row) * v.conj()).re;
            let cavity = 0.5 * eta_a * lambda / rho_c2 * wc * wc / omega * aq.norm_sq();
            (
                (input - structural - interface) / input.abs().max(1e-300),
                (interface - cavity) / interface.abs().max(cavity.abs()).max(1e-300),
            )
        };
        let (bal_ok, iface_ok) = solve2(c_val);
        let (bal_flip, iface_flip) = solve2(-c_val);
        assert!(
            bal_ok.abs() < 1e-10 && iface_ok.abs() < 1e-10,
            "consistent normals must pass both residuals: {bal_ok:.3e}, {iface_ok:.3e}"
        );
        // The tautological balance stays green even for the mutation —
        // asserted so the finding stays executable...
        assert!(
            bal_flip.abs() < 1e-10,
            "the balance identity alone CANNOT see the one-sided flip"
        );
        // ...and the cross-row residual is the alarm that fires.
        assert!(
            iface_flip.abs() > 0.5,
            "one-sided normal flip must break interface == cavity: {iface_flip:.3e}"
        );
        let flipped = iface_flip.abs();
        println!(
            "{{\"suite\":\"fs-couple-vibro\",\"case\":\"energy-balance\",\"rows\":[{rows}],\"flipped_residual\":{flipped:.2e},\"verdict\":\"pass\"}}"
        );
    }

    #[test]
    fn structural_frf_is_reciprocal() {
        // The cavity-condensed structural dynamic stiffness is complex
        // symmetric, so H_rs = H_sr for unit modal forces.
        let model = synthetic_model(3, 4, 2e-3, 0.015, 0.005);
        let omega = 150.0;
        let unit = |r: usize| -> Vec<C64> {
            let mut f = vec![C64::ZERO; 3];
            f[r] = C64::ONE;
            f
        };
        for r in 0..3 {
            for s in (r + 1)..3 {
                let b_sr = model.frf(omega, &unit(r)).expect("frf").b[s];
                let b_rs = model.frf(omega, &unit(s)).expect("frf").b[r];
                let defect = (b_sr - b_rs).abs() / b_sr.abs().max(1e-300);
                assert!(
                    defect < 1e-10,
                    "reciprocity ({r},{s}): {b_sr:?} vs {b_rs:?} (defect {defect:.2e})"
                );
            }
        }
        println!("{{\"suite\":\"fs-couple-vibro\",\"case\":\"reciprocity\",\"verdict\":\"pass\"}}");
    }

    #[test]
    fn truncation_convergence_is_observed_not_assumed() {
        // Drive near the HIGHEST retained cavity mode: the halved basis
        // cannot represent it, so the observed delta is large and a
        // tight tolerance must REFUSE. The plain frf() path makes no
        // convergence claim — that asymmetry is the API contract, so
        // the "truncation-check disabled" mutation is unrepresentable
        // through frf_with_convergence.
        let model = synthetic_model(2, 6, 3e-3, 0.02, 0.01);
        let force = vec![C64::ONE, C64::ZERO];
        // Highest cavity mode of the synthetic model: 140 + 90*5 = 590.
        let omega_near_top = 589.0;
        let err = model
            .frf_with_convergence(omega_near_top, &force, 1e-9)
            .expect_err("tight tolerance near an unconverged frequency must refuse");
        let VibroError::TruncationNotConverged { relative_delta, .. } = err else {
            panic!("wrong refusal: {err}");
        };
        assert!(relative_delta > 1e-9);
        // Far below every truncated mode the delta is small and the
        // report carries it.
        let ok = model
            .frf_with_convergence(30.0, &force, 0.05)
            .expect("low-frequency solve converges");
        assert!(ok.truncation_delta < 0.05);
        assert_eq!(ok.mode_counts, (2, 6, 1, 3));
        println!(
            "{{\"suite\":\"fs-couple-vibro\",\"case\":\"truncation-honesty\",\"refused_delta\":{relative_delta:.2e},\"low_freq_delta\":{:.2e},\"verdict\":\"pass\"}}",
            ok.truncation_delta
        );
    }

    #[test]
    fn rectangular_cavity_and_resonator_pins() {
        // Cavity: first mode is the omega = 0 bulk mode with Lambda = V;
        // the next is c pi / max_dimension; psi samples match the cosine
        // closed form.
        let (lx, ly, lz) = (0.5, 0.4, 0.3);
        let points = [[0.1, 0.1], [0.25, 0.2], [0.4, 0.35]];
        let air = AcousticMedium::air();
        let cav =
            rectangular_cavity_modes(lx, ly, lz, air, 0.01, 6, &points).expect("cavity modes");
        assert_eq!(cav.omegas.len(), 6);
        assert_eq!(cav.omegas[0].to_bits(), 0);
        assert!((cav.lambdas[0] - lx * ly * lz).abs() < 1e-15);
        let expected_second = air.c0 * core::f64::consts::PI / lx;
        assert!(
            (cav.omegas[1] - expected_second).abs() < 1e-9 * expected_second,
            "second mode {} vs {expected_second}",
            cav.omegas[1]
        );
        // Second mode is (1,0,0): psi = cos(pi x / lx), Lambda = V/2.
        for (i, &[x, _y]) in points.iter().enumerate() {
            let expected = det_cos(core::f64::consts::PI * x / lx);
            assert!((cav.interface[1][i] - expected).abs() < 1e-12);
        }
        assert!((cav.lambdas[1] - lx * ly * lz / 2.0).abs() < 1e-15);
        // Resonator: 1 liter, 5 mm neck radius, 10 mm neck length through a
        // wall (flanged both ends, 2 x 0.8216 a) -> f = omega / 2 pi ~ 113.4 Hz.
        let wall = fs_phs::NeckEnds {
            inner: fs_phs::MouthFlange::Flanged,
            outer: fs_phs::MouthFlange::Flanged,
        };
        let res =
            helmholtz_resonator_mode(1e-3, 0.005, 0.010, wall, air, 0.01, 4).expect("resonator");
        let a = 0.005f64;
        let s_neck = core::f64::consts::PI * a * a;
        let l_eff = 0.010 + 2.0 * 0.8216 * a;
        let omega_expected = air.c0 * (s_neck / (1e-3 * l_eff)).sqrt();
        assert!(
            (res.omegas[0] - omega_expected).abs() < 1e-12 * omega_expected,
            "resonator omega {} vs {omega_expected}",
            res.omegas[0]
        );
        assert!((res.omegas[0] / (2.0 * core::f64::consts::PI) - 113.4).abs() < 1.0);
        println!(
            "{{\"suite\":\"fs-couple-vibro\",\"case\":\"cavity-resonator-pins\",\"resonator_hz\":{:.2},\"verdict\":\"pass\"}}",
            res.omegas[0] / (2.0 * core::f64::consts::PI)
        );
    }

    #[test]
    fn acoustic_medium_air_is_bitwise_the_declared_room_temperature_gas_state() {
        let gas = GasState::try_new(
            &GasSpec::dry_air_ussa1976(),
            ROOM_TEMPERATURE_K,
            STANDARD_ATMOSPHERE_PA,
        )
        .expect("declared dry-air room state");
        let air = AcousticMedium::air();

        assert_eq!(gas.temperature.to_bits(), ROOM_TEMPERATURE_K.to_bits());
        assert_eq!(gas.pressure.to_bits(), STANDARD_ATMOSPHERE_PA.to_bits());
        assert_eq!(air.rho0.to_bits(), gas.density.to_bits());
        assert_eq!(air.c0.to_bits(), gas.sound_speed.to_bits());
    }

    #[test]
    fn named_refusals_fire() {
        let model = synthetic_model(2, 2, 1e-3, 0.01, 0.01);
        let force = vec![C64::ONE, C64::ZERO];
        assert!(
            model
                .frf(-1.0, &force)
                .unwrap_err()
                .to_string()
                .contains("FS-COUPLE-VIBRO-BAD-PARAMETER")
        );
        assert!(
            model
                .frf(100.0, &[C64::ONE])
                .unwrap_err()
                .to_string()
                .contains("FS-COUPLE-VIBRO-SHAPE-MISMATCH")
        );
        assert!(matches!(
            rectangular_cavity_modes(0.0, 1.0, 1.0, AcousticMedium::air(), 0.0, 3, &[[0.1, 0.1]]),
            Err(VibroError::BadParameter { .. })
        ));
        assert!(matches!(
            helmholtz_resonator_mode(
                1e-3,
                -0.01,
                0.01,
                fs_phs::NeckEnds {
                    inner: fs_phs::MouthFlange::Flanged,
                    outer: fs_phs::MouthFlange::Flanged,
                },
                AcousticMedium::air(),
                0.0,
                1
            ),
            Err(VibroError::BadParameter { .. })
        ));
        let structure = StructuralModes {
            omegas: vec![],
            shapes: vec![],
            loss_factor: 0.0,
        };
        let air = test_air();
        let cavity = CavityModes {
            omegas: vec![1.0],
            lambdas: vec![1.0],
            interface: vec![vec![1.0]],
            loss_factor: 0.0,
            rho0: air.rho0,
            c0: air.c0,
        };
        assert!(matches!(
            VibroacousticModel::try_new(&structure, &cavity, vec![], None),
            Err(VibroError::EmptyBasis { .. })
        ));
    }

    #[test]
    fn repeat_solves_are_bitwise_identical() {
        let model = synthetic_model(3, 4, 2e-3, 0.02, 0.008);
        let force: Vec<C64> = vec![C64::ONE, C64::new(0.3, 0.2), C64::new(-0.4, 0.1)];
        let x = model.frf(151.7, &force).expect("frf");
        let y = model.frf(151.7, &force).expect("frf");
        for (p, q) in x.b.iter().zip(y.b.iter()).chain(x.a.iter().zip(y.a.iter())) {
            assert!(p.re.to_bits() == q.re.to_bits() && p.im.to_bits() == q.im.to_bits());
        }
        assert_eq!(
            x.power.balance_residual.to_bits(),
            y.power.balance_residual.to_bits()
        );
    }
}

#[cfg(test)]
mod review_regressions {
    use super::*;
    use fs_la::eigen_complex::det_complex;

    fn conservative_model(ws: Vec<f64>, wa: Vec<f64>, coupling: Vec<f64>) -> VibroacousticModel {
        VibroacousticModel {
            lambdas: vec![1.0; wa.len()],
            omegas_s: ws,
            omegas_a: wa,
            eta_s: 0.0,
            structural_viscosity: None,
            structural_relaxation: None,
            eta_a: 0.0,
            rho_c2: 1.0,
            medium_a: AcousticMedium { rho0: 1.0, c0: 1.0 },
            cavity_relaxation: None,
            cavity_boundary: None,
            coupling,
            z_modal: None,
            openings: None,
            distributed_openings: None,
            internal_ducts: None,
        }
    }

    #[test]
    fn strong_loading_retains_the_small_positive_resonance() {
        // G1: the root product is ws*wa. Recover the low root through
        // that product, independently of the singular-value algorithm;
        // subtracting the two squared roots loses it at large loading.
        for coupling in [1e-8_f64, 1.0, 100.0, 1e6, 1e10] {
            let model = conservative_model(vec![2.0], vec![3.0], vec![coupling]);
            let frequencies = model.undamped_natural_frequencies().unwrap();
            let trace = 13.0 + coupling * coupling;
            let high = (0.5 * (trace + (trace * trace - 144.0).sqrt())).sqrt();
            let low = 6.0 / high;
            assert!((frequencies[0] / low - 1.0).abs() < 2e-13);
            assert!((frequencies[1] / high - 1.0).abs() < 2e-13);
            assert!((frequencies[0] * frequencies[1] / 6.0 - 1.0).abs() < 3e-13);
        }
    }

    #[test]
    fn cavity_basis_normalization_and_sign_do_not_change_resonances() {
        // G3: psi_q -> a_q psi_q means C_rq -> a_q C_rq and
        // Lambda_q -> a_q^2 Lambda_q. These are the SAME physical modes.
        let model = conservative_model(
            vec![90.0, 300.0],
            vec![100.0, 350.0],
            vec![30.0, -10.0, 7.0, 45.0],
        );
        let reference = model.undamped_natural_frequencies().unwrap();
        for factors in [[1e-140, -1e140], [-1e140, 1e-140], [-3.0, 7.0]] {
            let mut rescaled = model.clone();
            for (q, factor) in factors.into_iter().enumerate() {
                rescaled.lambdas[q] *= factor * factor;
                for r in 0..2 {
                    rescaled.coupling[r * 2 + q] *= factor;
                }
            }
            for (actual, expected) in rescaled
                .undamped_natural_frequencies()
                .unwrap()
                .iter()
                .zip(&reference)
            {
                assert!((actual / expected - 1.0).abs() < 3e-13);
            }
        }
    }

    #[test]
    fn frequency_scaling_never_forms_overflowing_or_underflowing_squares() {
        // G3: all entries of the energy factor scale linearly with the
        // frequency unit. Its singular values must do the same, even
        // when the old squared-frequency pencil is unrepresentable.
        let model = conservative_model(
            vec![90.0, 300.0],
            vec![100.0, 350.0],
            vec![30.0, -10.0, 7.0, 45.0],
        );
        let reference = model.undamped_natural_frequencies().unwrap();
        for factor in [1e-200, 1e200] {
            let mut rescaled = model.clone();
            for value in rescaled
                .omegas_s
                .iter_mut()
                .chain(&mut rescaled.omegas_a)
                .chain(&mut rescaled.coupling)
            {
                *value *= factor;
            }
            for (actual, expected) in rescaled
                .undamped_natural_frequencies()
                .unwrap()
                .iter()
                .zip(&reference)
            {
                assert!((actual / factor / expected - 1.0).abs() < 3e-13);
            }
        }
    }

    #[test]
    fn sealed_cavity_and_free_modes_keep_their_actual_nullity() {
        let repeated = conservative_model(vec![0.0, 200.0], vec![0.0, 200.0], vec![0.0; 4]);
        assert_eq!(
            repeated.undamped_natural_frequencies().unwrap(),
            vec![0.0, 0.0, 200.0, 200.0]
        );
        let sealed = conservative_model(vec![200.0], vec![0.0], vec![10.0]);
        let frequencies = sealed.undamped_natural_frequencies().unwrap();
        assert_eq!(frequencies[0], 0.0);
        assert!((frequencies[1] / 200.0_f64.hypot(10.0) - 1.0).abs() < 2e-14);
        let stationary = conservative_model(vec![0.0], vec![0.0], vec![0.0]);
        assert_eq!(
            stationary.undamped_natural_frequencies().unwrap(),
            vec![0.0; 2]
        );
    }

    #[test]
    fn invalid_acoustic_medium_is_refused_before_assembling_resonances() {
        let structure = StructuralModes {
            omegas: vec![100.0],
            shapes: vec![vec![1.0]],
            loss_factor: 0.0,
        };
        for (rho0, c0) in [
            (0.0, 343.0),
            (-1.0, 343.0),
            (1.2, -343.0),
            (f64::NAN, 343.0),
            (1.2, f64::INFINITY),
            (1e200, 1e200),
        ] {
            let cavity = CavityModes {
                omegas: vec![120.0],
                lambdas: vec![1.0],
                interface: vec![vec![1.0]],
                loss_factor: 0.0,
                rho0,
                c0,
            };
            assert!(matches!(
                VibroacousticModel::try_new(&structure, &cavity, vec![0.1], None),
                Err(VibroError::BadParameter { .. })
            ));
        }
    }

    #[test]
    fn elongated_cavity_keeps_its_lowest_axial_modes() {
        // REGRESSION (fresh-eyes review, executed counterexample): the
        // old isotropic index-box heuristic returned (0,0,1)/(0,1,0)
        // modes at ~10776 rad/s as the 5th/6th modes of a 1.0 x 0.1 x
        // 0.1 duct, silently dropping the true (4,0,0) and (5,0,0)
        // axial modes. Exact mode selection must return the
        // pure axial ladder omega_l = l pi c0 / lx.
        let air = AcousticMedium::air();
        let cav = rectangular_cavity_modes(1.0, 0.1, 0.1, air, 0.0, 6, &[[0.25, 0.05]])
            .expect("elongated cavity");
        let pi = core::f64::consts::PI;
        for (l, &omega) in cav.omegas.iter().enumerate() {
            let expected = l as f64 * pi * air.c0;
            assert!(
                (omega - expected).abs() <= 1e-9 * expected.max(1.0),
                "mode {l}: {omega} vs axial ladder {expected}"
            );
        }
        println!(
            "{{\"suite\":\"fs-couple-vibro\",\"case\":\"elongated-cavity-regression\",\"verdict\":\"pass\"}}"
        );
    }

    #[test]
    fn g2_rectangular_mode_frontier_matches_exhaustive_spectrum_and_multiplicities() {
        // Independent finite-box oracle: an index >= count cannot precede
        // the count lower axial indices. Include degenerate cubes and long
        // cavities along different axes to exercise the unique-parent tree.
        let count = 40;
        let c0 = 343.0;
        for lengths in [
            [1.0, 1.0, 1.0],
            [1.0, 0.7, 0.4],
            [20.0, 1.0, 0.5],
            [0.5, 20.0, 1.0],
            [1.0, 0.5, 20.0],
        ] {
            let mut exact = Vec::new();
            for l in 0..count {
                for m in 0..count {
                    for n in 0..count {
                        let k2 = (l as f64 / lengths[0]).powi(2)
                            + (m as f64 / lengths[1]).powi(2)
                            + (n as f64 / lengths[2]).powi(2);
                        exact.push((c0 * core::f64::consts::PI * k2.sqrt(), l, m, n));
                    }
                }
            }
            exact.sort_by(|a, b| {
                a.0.total_cmp(&b.0)
                    .then(a.1.cmp(&b.1))
                    .then(a.2.cmp(&b.2))
                    .then(a.3.cmp(&b.3))
            });
            exact.truncate(count);
            assert_eq!(rectangular_mode_indices(lengths, c0, count).unwrap(), exact);
        }
    }

    #[test]
    fn g2_thousands_of_slender_cavity_modes_retain_physical_norms_and_shapes() {
        // The former enclosing-cube search would require 4097^3 candidates
        // (> 2 TiB of tuple storage). These modes all lie below transverse
        // cutoff, so the exact axial spectrum and normalization are known.
        let air = AcousticMedium::air();
        let length = 10_000.0;
        let points = [[0.37 * length, 0.05]];
        let cavity = rectangular_cavity_modes(length, 0.1, 0.1, air, 0.0, 4096, &points)
            .expect("a slender cavity needs no enclosing index cube");
        for (l, &omega) in cavity.omegas.iter().enumerate() {
            let expected = air.c0 * core::f64::consts::PI * l as f64 / length;
            assert!((omega - expected).abs() <= 2e-15 * expected.max(1.0));
            assert_eq!(cavity.lambdas[l], if l == 0 { 100.0 } else { 50.0 });
            let shape = det_cos(l as f64 * core::f64::consts::PI * points[0][0] / length);
            assert_eq!(cavity.interface[l], [shape]);
        }
    }

    #[test]
    fn multi_mode_pencil_roots_zero_the_independent_determinant() {
        // COVERAGE (fresh-eyes review): every prior pencil test was
        // 1x1, where the C / C^T index arithmetic collapses. Here a
        // 2x2 model with four DISTINCT couplings is checked against an
        // independently assembled determinant of the ORIGINAL
        // (non-linearized) coupled block matrix
        //   D(x) = [[Omega_s^2 - x I, -C], [-s_q x C^T, Omega_a^2 - x I]]
        // — a transpose-index typo in the engine's linearization gives
        // roots that fail to zero this determinant.
        let air = AcousticMedium::air();
        let structure = StructuralModes {
            omegas: vec![100.0, 170.0],
            shapes: vec![vec![1.0], vec![1.0]],
            loss_factor: 0.0,
        };
        let cavity = CavityModes {
            omegas: vec![140.0, 260.0],
            lambdas: vec![0.02, 0.011],
            interface: vec![vec![1.0], vec![1.0]],
            loss_factor: 0.0,
            rho0: air.rho0,
            c0: air.c0,
        };
        // Row-major n_s x n_a with four distinct entries.
        let coupling = vec![2.0e-3, -1.1e-3, 0.7e-3, 1.9e-3];
        let model = VibroacousticModel::try_new(&structure, &cavity, coupling.clone(), None)
            .expect("model");
        let freqs = model.undamped_natural_frequencies().expect("pencil");
        assert_eq!(freqs.len(), 4);
        for pair in freqs.windows(2) {
            assert!(pair[0] <= pair[1], "roots must be ascending");
        }
        let rho_c2 = air.rho0 * air.c0 * air.c0;
        let det_at = |x: f64| -> f64 {
            let n = 4usize;
            let mut d = vec![C64::ZERO; n * n];
            for r in 0..2 {
                d[r * n + r] = C64::from_re(structure.omegas[r] * structure.omegas[r] - x);
                for q in 0..2 {
                    d[r * n + (2 + q)] = C64::from_re(-coupling[r * 2 + q]);
                }
            }
            for q in 0..2 {
                let s_q = rho_c2 / cavity.lambdas[q];
                d[(2 + q) * n + (2 + q)] = C64::from_re(cavity.omegas[q] * cavity.omegas[q] - x);
                for r in 0..2 {
                    d[(2 + q) * n + r] = C64::from_re(-s_q * x * coupling[r * 2 + q]);
                }
            }
            det_complex(&d, n).abs()
        };
        // Scale: determinant magnitude away from any root.
        let scale =
            det_at(f64::midpoint(freqs[0] * freqs[0], freqs[1] * freqs[1])).max(det_at(1.0));
        for &f in &freqs {
            let residual = det_at(f * f) / scale;
            assert!(
                residual < 1e-6,
                "pencil root {f} must zero the independent determinant: {residual:.3e}"
            );
        }
        println!(
            "{{\"suite\":\"fs-couple-vibro\",\"case\":\"multi-mode-pencil\",\"roots\":{freqs:?},\"verdict\":\"pass\"}}"
        );
    }
}

#[cfg(test)]
mod viscosity_tests;

#[cfg(test)]
mod gas_tests;

#[cfg(test)]
mod source_tests;

#[cfg(test)]
mod convergence_tests;
