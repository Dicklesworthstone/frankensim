//! Tensor-product 3D H(curl) Nedelec 1-form complex on hexahedral cavities.
//!
//! Built directly on `fs_feec::highorder::quad1d` Lobatto H1 and Legendre L2
//! polynomial spaces so the discrete de Rham sequence
//! `H^1_0 --(G)--> H_0(curl) --(curl)--> H_0(div)` is **exact** to machine
//! precision (`||K_curl G|| = 0`), preventing spurious curl-free eigenmodes.
//!
//! Order `r = 1` recovers exact lowest-order hexahedral Whitney 1-forms (12
//! edge DOFs per hex); orders `r = 2, 3` deliver high-order Nedelec edge/face
//! elements achieving `< 0.1%` resonant frequency accuracy on tiny coarse grids.

#![forbid(unsafe_code)]

use core::f64::consts::PI;
use core::fmt;

use fs_feec::highorder::quad1d::{element_matrices, gauss_legendre, legendre, lobatto_shapes};
use fs_math::det;
use fs_sparse::{Coo, Csr, ops};

/// Exact SI vacuum speed of light `c_0` [m/s].
pub const SPEED_OF_LIGHT_M_PER_S: f64 = 299_792_458.0;
/// Vacuum magnetic permeability `mu_0` [H/m].
pub const MU_0_H_PER_M: f64 = 4.0e-7 * PI;
/// Vacuum electric permittivity `eps_0 = 1 / (mu_0 c_0^2)` [F/m].
pub const EPS_0_F_PER_M: f64 =
    1.0 / (MU_0_H_PER_M * SPEED_OF_LIGHT_M_PER_S * SPEED_OF_LIGHT_M_PER_S);

/// Standard commercial microwave ISM frequency (2.45 GHz) [Hz].
pub const MICROWAVE_2450_MHZ_HZ: f64 = 2.45e9;
/// Industrial microwave thawing ISM frequency (915 MHz) [Hz].
pub const MICROWAVE_915_MHZ_HZ: f64 = 915.0e6;
/// Mandatory minimum lateral-edge-to-penetration-depth ratio for 1D validity
/// (matches `KM3.1`'s `dielectric_component::MIN_EDGE_TO_PENETRATION_RATIO`).
pub const MIN_EDGE_TO_PENETRATION_RATIO: f64 = 4.0;

/// Maximum supported tensor-product Nedelec polynomial order `r`.
pub const MAX_ELEMENT_ORDER: usize = 3;
/// Hard safety cap on complex free H(curl) 1-form DOFs (`2N <= 12,000` real
/// DOFs) honoring RULE 1.1 memory and runtime discipline.
pub const MAX_FREE_DOFS_3D: usize = 6_000;

/// Structured refusal from the 3D time-harmonic cavity Maxwell solver.
#[derive(Debug, Clone, PartialEq)]
pub enum CavityError {
    /// Invalid cavity box or food geometry parameter.
    InvalidGeometry(&'static str),
    /// Invalid hexahedral grid dimensions or polynomial order.
    InvalidGrid(&'static str),
    /// Non-finite or non-passive material parameter in a cell.
    InvalidMaterial {
        /// Cell index in row-major `(ix, iy, iz)` order.
        cell: usize,
        /// Explanation of the violated physical passivity invariant.
        reason: &'static str,
    },
    /// Invalid or non-positive operating frequency [Hz].
    InvalidFrequency(f64),
    /// Invalid waveguide feed port placement or power specification.
    InvalidPort(&'static str),
    /// Operating frequency lies at or below the TE10 waveguide cutoff frequency.
    WaveguideCutoff {
        /// Requested operating frequency [Hz].
        frequency_hz: f64,
        /// Fundamental TE10 cutoff frequency `c_0 / (2 a_wg)` [Hz].
        cutoff_hz: f64,
    },
    /// Active H(curl) DOF count exceeds [`MAX_FREE_DOFS_3D`].
    DofCapExceeded {
        /// Free complex H(curl) 1-form DOF count requested by the mesh.
        free_dofs: usize,
        /// Hard safety cap [`MAX_FREE_DOFS_3D`].
        max_free_dofs: usize,
    },
    /// Direct sparse LDLT analysis or numeric factorization refusal.
    DirectFactorization(String),
    /// Flexible GMRES outer refinement failed to reach tolerance.
    KrylovFailed {
        /// Completed Krylov iterations.
        iters: usize,
        /// Final true Euclidean relative residual.
        rel_residual: f64,
        /// Structured diagnosis message.
        reason: String,
    },
    /// Empty-cavity eigensolver failure or invalid modal request.
    EigenSolverFailed(&'static str),
    /// Cooperative cancellation observed through `fs_exec::Cx`.
    Cancelled,
}

impl fmt::Display for CavityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidGeometry(msg) => write!(f, "cavity geometry error: {msg}"),
            Self::InvalidGrid(msg) => write!(f, "cavity grid error: {msg}"),
            Self::InvalidMaterial { cell, reason } => {
                write!(f, "cavity cell {cell} invalid material: {reason}")
            }
            Self::InvalidFrequency(freq) => write!(f, "invalid frequency {freq} Hz"),
            Self::InvalidPort(msg) => write!(f, "cavity waveguide port error: {msg}"),
            Self::WaveguideCutoff {
                frequency_hz,
                cutoff_hz,
            } => write!(
                f,
                "waveguide below TE10 cutoff: f={frequency_hz:.3e} Hz <= fc={cutoff_hz:.3e} Hz"
            ),
            Self::DofCapExceeded {
                free_dofs,
                max_free_dofs,
            } => write!(
                f,
                "3D H(curl) free DOFs {free_dofs} exceeds safety cap {max_free_dofs}"
            ),
            Self::DirectFactorization(msg) => write!(f, "sparse LDLT refusal: {msg}"),
            Self::KrylovFailed {
                iters,
                rel_residual,
                reason,
            } => write!(
                f,
                "FGMRES failed after {iters} iters (rel_res={rel_residual:.3e}): {reason}"
            ),
            Self::EigenSolverFailed(msg) => write!(f, "cavity eigensolver error: {msg}"),
            Self::Cancelled => f.write_str("3D cavity Maxwell solve cancelled"),
        }
    }
}

impl std::error::Error for CavityError {}

/// Rectangular metallic cavity dimensions and structured hexahedral grid.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CavityBoxSpec {
    /// Cavity interior X-extent `L_x` [m].
    pub lx_m: f64,
    /// Cavity interior Y-extent `L_y` [m].
    pub ly_m: f64,
    /// Cavity interior Z-extent `L_z` [m].
    pub lz_m: f64,
    /// Number of hexahedral cells along X.
    pub nx: usize,
    /// Number of hexahedral cells along Y.
    pub ny: usize,
    /// Number of hexahedral cells along Z.
    pub nz: usize,
    /// Nedelec H(curl) polynomial order `r` (`1` = Whitney edge elements, `2..=3` = high-order).
    pub order: usize,
}

impl CavityBoxSpec {
    /// Validate cavity dimensions, grid counts, and element order.
    pub fn validate(&self) -> Result<(), CavityError> {
        if !(self.lx_m.is_finite()
            && self.lx_m > 0.0
            && self.ly_m.is_finite()
            && self.ly_m > 0.0
            && self.lz_m.is_finite()
            && self.lz_m > 0.0)
        {
            return Err(CavityError::InvalidGeometry(
                "cavity box extents (lx_m, ly_m, lz_m) must be finite and positive",
            ));
        }
        if self.nx == 0 || self.ny == 0 || self.nz == 0 {
            return Err(CavityError::InvalidGrid(
                "grid cell counts (nx, ny, nz) must each be >= 1",
            ));
        }
        if self.order == 0 || self.order > MAX_ELEMENT_ORDER {
            return Err(CavityError::InvalidGrid(
                "Nedelec polynomial order must lie in 1..=3",
            ));
        }
        let cells = self
            .nx
            .checked_mul(self.ny)
            .and_then(|v| v.checked_mul(self.nz))
            .ok_or(CavityError::InvalidGrid("cell count overflow"))?;
        if cells == 0 {
            return Err(CavityError::InvalidGrid("empty cavity grid"));
        }
        Ok(())
    }

    /// Total number of hexahedral cells `nx * ny * nz`.
    #[must_use]
    pub const fn cell_count(&self) -> usize {
        self.nx * self.ny * self.nz
    }

    /// Cell size along X [m].
    #[must_use]
    pub fn hx(&self) -> f64 {
        self.lx_m / (self.nx as f64)
    }

    /// Cell size along Y [m].
    #[must_use]
    pub fn hy(&self) -> f64 {
        self.ly_m / (self.ny as f64)
    }

    /// Cell size along Z [m].
    #[must_use]
    pub fn hz(&self) -> f64 {
        self.lz_m / (self.nz as f64)
    }

    /// Volume of one uniform hexahedral cell [m^3].
    #[must_use]
    pub fn cell_volume(&self) -> f64 {
        self.hx() * self.hy() * self.hz()
    }

    /// Canonical row-major cell index `(ix * ny + iy) * nz + iz`.
    #[must_use]
    pub const fn cell_index(&self, ix: usize, iy: usize, iz: usize) -> usize {
        (ix * self.ny + iy) * self.nz + iz
    }

    /// Physical centroid `[x, y, z]` [m] of cell `(ix, iy, iz)`.
    #[must_use]
    pub fn cell_center(&self, ix: usize, iy: usize, iz: usize) -> [f64; 3] {
        [
            (ix as f64 + 0.5) * self.hx(),
            (iy as f64 + 0.5) * self.hy(),
            (iz as f64 + 0.5) * self.hz(),
        ]
    }
}

/// Cavity metallic wall hosting the rectangular TE10 waveguide feed aperture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaveguidePortWall {
    /// Side wall `x = 0`: broad dimension along Y, narrow along Z, E-field along Z.
    XMin,
    /// Top wall `z = L_z`: broad dimension along X, narrow along Y, E-field along Y.
    ZMax,
}

/// Rectangular TE10 waveguide feed port aligned to structured cavity cells.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WaveguidePortSpec {
    /// Metallic wall containing the waveguide aperture.
    pub wall: WaveguidePortWall,
    /// Start cell index along the waveguide broad wall (`a_wg`).
    pub broad_cell_start: usize,
    /// Exclusive end cell index along the waveguide broad wall (`a_wg`).
    pub broad_cell_end: usize,
    /// Start cell index along the waveguide narrow wall (`b_wg`).
    pub narrow_cell_start: usize,
    /// Exclusive end cell index along the waveguide narrow wall (`b_wg`).
    pub narrow_cell_end: usize,
    /// Incident TE10 waveguide power `P_inc` [W] (`> 0`).
    pub incident_power_w: f64,
}

impl WaveguidePortSpec {
    /// Validate port bounds against `box_spec` and verify positive power.
    pub fn validate(&self, box_spec: &CavityBoxSpec) -> Result<(), CavityError> {
        if !(self.incident_power_w.is_finite() && self.incident_power_w > 0.0) {
            return Err(CavityError::InvalidPort(
                "incident waveguide power must be finite and positive",
            ));
        }
        let (n_broad, n_narrow) = match self.wall {
            WaveguidePortWall::XMin => (box_spec.ny, box_spec.nz),
            WaveguidePortWall::ZMax => (box_spec.nx, box_spec.ny),
        };
        if self.broad_cell_start >= self.broad_cell_end || self.broad_cell_end > n_broad {
            return Err(CavityError::InvalidPort(
                "waveguide broad-wall cell range out of cavity bounds",
            ));
        }
        if self.narrow_cell_start >= self.narrow_cell_end || self.narrow_cell_end > n_narrow {
            return Err(CavityError::InvalidPort(
                "waveguide narrow-wall cell range out of cavity bounds",
            ));
        }
        // Order-1 requires at least 2 cells across the broad wall so at least
        // one strictly interior tangential H(curl) edge exists on the aperture.
        if box_spec.order == 1 && (self.broad_cell_end - self.broad_cell_start) < 2 {
            return Err(CavityError::InvalidPort(
                "order-1 waveguide port requires at least 2 cells across its broad wall",
            ));
        }
        Ok(())
    }

    /// Physical broad-wall aperture width `a_wg` [m].
    #[must_use]
    pub fn broad_width_m(&self, box_spec: &CavityBoxSpec) -> f64 {
        let h = match self.wall {
            WaveguidePortWall::XMin => box_spec.hy(),
            WaveguidePortWall::ZMax => box_spec.hx(),
        };
        ((self.broad_cell_end - self.broad_cell_start) as f64) * h
    }

    /// Physical narrow-wall aperture height `b_wg` [m].
    #[must_use]
    pub fn narrow_height_m(&self, box_spec: &CavityBoxSpec) -> f64 {
        let h = match self.wall {
            WaveguidePortWall::XMin => box_spec.hz(),
            WaveguidePortWall::ZMax => box_spec.hy(),
        };
        ((self.narrow_cell_end - self.narrow_cell_start) as f64) * h
    }

    /// Fundamental TE10 waveguide cutoff frequency `c_0 / (2 a_wg)` [Hz].
    #[must_use]
    pub fn cutoff_frequency_hz(&self, box_spec: &CavityBoxSpec) -> f64 {
        SPEED_OF_LIGHT_M_PER_S / (2.0 * self.broad_width_m(box_spec))
    }

    /// Compute real TE10 propagation constant `beta_10 = sqrt(k_0^2 - (pi / a_wg)^2)` [rad/m].
    ///
    /// Refuses evanescent / cutoff operation with [`CavityError::WaveguideCutoff`].
    pub fn propagation_beta(
        &self,
        box_spec: &CavityBoxSpec,
        frequency_hz: f64,
    ) -> Result<f64, CavityError> {
        if !(frequency_hz.is_finite() && frequency_hz > 0.0) {
            return Err(CavityError::InvalidFrequency(frequency_hz));
        }
        let fc = self.cutoff_frequency_hz(box_spec);
        if frequency_hz <= fc * (1.0 + 1e-9) {
            return Err(CavityError::WaveguideCutoff {
                frequency_hz,
                cutoff_hz: fc,
            });
        }
        let k0 = 2.0 * PI * frequency_hz / SPEED_OF_LIGHT_M_PER_S;
        let kc = PI / self.broad_width_m(box_spec);
        let diff = k0 * k0 - kc * kc;
        if !(diff.is_finite() && diff > 0.0) {
            return Err(CavityError::WaveguideCutoff {
                frequency_hz,
                cutoff_hz: fc,
            });
        }
        Ok(det::sqrt(diff))
    }
}

/// Passive electromagnetic properties of one hexahedral cavity cell.
///
/// Complex relative permittivity follows the `exp(+j omega t)` convention:
/// `eps_r_tilde = eps_prime - j * (eps_double_prime_dipolar + sigma_ionic / (omega eps_0))`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CellDielectric {
    /// Real relative permittivity `eps'` (`>= 1.0`).
    pub eps_prime: f64,
    /// Dipolar dielectric loss factor `eps''_dipolar` (`>= 0.0`).
    pub eps_double_prime_dipolar: f64,
    /// Ionic Ohmic conductivity `sigma_ionic` [S/m] (`>= 0.0`).
    pub sigma_ionic_s_m: f64,
    /// Relative magnetic permeability `mu_r` (`> 0.0`, `1.0` for non-magnetic foods/air).
    pub mu_r: f64,
}

impl CellDielectric {
    /// Lossless dry cavity air (`eps' = 1`, `eps'' = 0`, `sigma = 0`, `mu_r = 1`).
    #[must_use]
    pub const fn air() -> Self {
        Self {
            eps_prime: 1.0,
            eps_double_prime_dipolar: 0.0,
            sigma_ionic_s_m: 0.0,
            mu_r: 1.0,
        }
    }

    /// Construct a non-magnetic (`mu_r = 1.0`) passive dielectric material.
    #[must_use]
    pub const fn new_passive(
        eps_prime: f64,
        eps_double_prime_dipolar: f64,
        sigma_ionic_s_m: f64,
    ) -> Self {
        Self {
            eps_prime,
            eps_double_prime_dipolar,
            sigma_ionic_s_m,
            mu_r: 1.0,
        }
    }

    /// Validate thermodynamic passivity and finiteness.
    pub fn validate(&self, cell: usize) -> Result<(), CavityError> {
        if !(self.eps_prime.is_finite() && self.eps_prime >= 1.0) {
            return Err(CavityError::InvalidMaterial {
                cell,
                reason: "eps_prime must be finite and >= 1.0",
            });
        }
        if !(self.eps_double_prime_dipolar.is_finite() && self.eps_double_prime_dipolar >= 0.0) {
            return Err(CavityError::InvalidMaterial {
                cell,
                reason: "eps_double_prime_dipolar must be finite and >= 0.0",
            });
        }
        if !(self.sigma_ionic_s_m.is_finite() && self.sigma_ionic_s_m >= 0.0) {
            return Err(CavityError::InvalidMaterial {
                cell,
                reason: "sigma_ionic_s_m must be finite and >= 0.0",
            });
        }
        if !(self.mu_r.is_finite() && self.mu_r > 0.0) {
            return Err(CavityError::InvalidMaterial {
                cell,
                reason: "mu_r must be finite and > 0.0",
            });
        }
        Ok(())
    }

    /// Total effective dielectric loss factor `eps''_eff = eps''_dipolar + sigma / (omega eps_0)`.
    #[must_use]
    pub fn effective_loss_factor(&self, omega_rad_s: f64) -> f64 {
        self.eps_double_prime_dipolar + self.sigma_ionic_s_m / (omega_rad_s * EPS_0_F_PER_M)
    }

    /// True if this cell represents non-air load material.
    #[must_use]
    pub fn is_load(&self) -> bool {
        self.eps_prime > 1.0 || self.eps_double_prime_dipolar > 0.0 || self.sigma_ionic_s_m > 0.0
    }
}

/// 1D reference operators on `[-1, 1]` built directly from `fs_feec::highorder::quad1d`.
#[derive(Debug, Clone)]
pub(crate) struct Reference1dOperators {
    pub(crate) order: usize,
    pub(crate) n_h1: usize,
    pub(crate) n_l2: usize,
    pub(crate) m_h1_ref: Vec<f64>,
    pub(crate) k_h1_ref: Vec<f64>,
    pub(crate) m_l2_ref: Vec<f64>,
    pub(crate) d_ref: Vec<f64>,
}

impl Reference1dOperators {
    pub(crate) fn new(order: usize) -> Self {
        let n_h1 = order + 1;
        let n_l2 = order;
        // `element_matrices(order, 2.0)` evaluates integrals directly on [-1, 1]
        // with Jacobian h/2 = 1.0.
        let (m_h1_ref, k_h1_ref) = element_matrices(order, 2.0);
        let (qx, qw) = gauss_legendre(order + 2);
        let mut m_l2_ref = vec![0.0_f64; n_l2 * n_l2];
        let mut rhs_proj = vec![0.0_f64; n_l2 * n_h1];
        for (&xi, &w) in qx.iter().zip(&qw) {
            let (_, ders) = lobatto_shapes(order, xi);
            let leg: Vec<f64> = (0..n_l2).map(|a| legendre(a, xi).0).collect();
            for a in 0..n_l2 {
                for b in 0..n_l2 {
                    m_l2_ref[a * n_l2 + b] = (w * leg[a]).mul_add(leg[b], m_l2_ref[a * n_l2 + b]);
                }
                for b in 0..n_h1 {
                    rhs_proj[a * n_h1 + b] = (w * leg[a]).mul_add(ders[b], rhs_proj[a * n_h1 + b]);
                }
            }
        }
        // Legendre polynomials are orthogonal on [-1, 1]: M_l2 is diagonal with 2 / (2a + 1).
        let mut d_ref = vec![0.0_f64; n_l2 * n_h1];
        for a in 0..n_l2 {
            let diag = m_l2_ref[a * n_l2 + a];
            for b in 0..n_h1 {
                d_ref[a * n_h1 + b] = rhs_proj[a * n_h1 + b] / diag;
            }
        }
        Self {
            order,
            n_h1,
            n_l2,
            m_h1_ref,
            k_h1_ref,
            m_l2_ref,
            d_ref,
        }
    }

    #[inline]
    pub(crate) fn m_h1(&self, i: usize, j: usize) -> f64 {
        self.m_h1_ref[i * self.n_h1 + j]
    }

    #[inline]
    pub(crate) fn k_h1(&self, i: usize, j: usize) -> f64 {
        self.k_h1_ref[i * self.n_h1 + j]
    }

    #[inline]
    pub(crate) fn m_l2(&self, i: usize, j: usize) -> f64 {
        self.m_l2_ref[i * self.n_l2 + j]
    }

    #[inline]
    pub(crate) fn d(&self, a: usize, b: usize) -> f64 {
        self.d_ref[a * self.n_h1 + b]
    }
}

/// Assembled TE10 waveguide feed port boundary operator and normalized incident excitation.
#[derive(Debug, Clone)]
pub(crate) struct PortAssembly {
    pub(crate) beta_10: f64,
    pub(crate) b_port: Csr,
    pub(crate) e_inc: Vec<f64>,
    pub(crate) f_inc: Vec<f64>,
    pub(crate) e_inc_b_norm_sq: f64,
}

/// Structured 3D hexahedral H(curl) Nedelec 1-form complex for a metallic cavity.
#[derive(Debug, Clone)]
pub struct CavityMesh3d {
    box_spec: CavityBoxSpec,
    port: Option<WaveguidePortSpec>,
    ops_1d: Reference1dOperators,
    n_h1_x: usize,
    n_h1_y: usize,
    n_h1_z: usize,
    n_l2_x: usize,
    n_l2_y: usize,
    n_l2_z: usize,
    ex_free: Vec<Option<usize>>,
    ey_free: Vec<Option<usize>>,
    ez_free: Vec<Option<usize>>,
    h1_free: Vec<Option<usize>>,
    n_free_hcurl: usize,
    n_free_h1: usize,
}

impl CavityMesh3d {
    /// Build a closed all-PEC rectangular cavity H(curl) complex (for `G1` modal analysis).
    pub fn new_pec_cavity(box_spec: CavityBoxSpec) -> Result<Self, CavityError> {
        Self::build(box_spec, None)
    }

    /// Build a waveguide-fed rectangular cavity H(curl) complex (PEC walls + open TE10 port).
    pub fn new_with_waveguide_port(
        box_spec: CavityBoxSpec,
        port: WaveguidePortSpec,
    ) -> Result<Self, CavityError> {
        box_spec.validate()?;
        port.validate(&box_spec)?;
        Self::build(box_spec, Some(port))
    }

    fn build(
        box_spec: CavityBoxSpec,
        port: Option<WaveguidePortSpec>,
    ) -> Result<Self, CavityError> {
        box_spec.validate()?;
        let r = box_spec.order;
        let ((n_h1_x, n_h1_y, n_h1_z), (n_l2_x, n_l2_y, n_l2_z)) =
            precheck_hcurl_capacity(&box_spec, port)?;
        let ops_1d = Reference1dOperators::new(r);

        let mut next_hcurl = 0usize;
        let ex_free = build_ex_free_map(&box_spec, port, (n_l2_x, n_h1_y, n_h1_z), &mut next_hcurl);
        let ey_free = build_ey_free_map(&box_spec, port, (n_h1_x, n_l2_y, n_h1_z), &mut next_hcurl);
        let ez_free = build_ez_free_map(&box_spec, port, (n_h1_x, n_h1_y, n_l2_z), &mut next_hcurl);

        if next_hcurl == 0 {
            return Err(CavityError::InvalidGrid(
                "cavity mesh has zero interior H(curl) degrees of freedom",
            ));
        }
        if next_hcurl > MAX_FREE_DOFS_3D {
            return Err(CavityError::DofCapExceeded {
                free_dofs: next_hcurl,
                max_free_dofs: MAX_FREE_DOFS_3D,
            });
        }

        let (h1_free, n_free_h1) = build_h1_free_map(&box_spec, (n_h1_x, n_h1_y, n_h1_z));

        Ok(Self {
            box_spec,
            port,
            ops_1d,
            n_h1_x,
            n_h1_y,
            n_h1_z,
            n_l2_x,
            n_l2_y,
            n_l2_z,
            ex_free,
            ey_free,
            ez_free,
            h1_free,
            n_free_hcurl: next_hcurl,
            n_free_h1,
        })
    }

    /// Underlying cavity box and grid specification.
    #[must_use]
    pub const fn box_spec(&self) -> &CavityBoxSpec {
        &self.box_spec
    }

    /// Optional waveguide feed port specification.
    #[must_use]
    pub const fn port(&self) -> Option<WaveguidePortSpec> {
        self.port
    }

    /// Number of hexahedral cells.
    #[must_use]
    pub const fn cell_count(&self) -> usize {
        self.box_spec.cell_count()
    }

    /// Number of active complex H(curl) 1-form DOFs after PEC elimination.
    #[must_use]
    pub const fn n_free_hcurl(&self) -> usize {
        self.n_free_hcurl
    }

    /// Number of interior H1 0-form DOFs (dimension of the discrete curl-free gradient space).
    #[must_use]
    pub const fn n_free_h1(&self) -> usize {
        self.n_free_h1
    }

    #[inline]
    fn ex_dof(&self, ax: usize, by: usize, bz: usize) -> Option<usize> {
        self.ex_free[(ax * self.n_h1_y + by) * self.n_h1_z + bz]
    }

    #[inline]
    fn ey_dof(&self, bx: usize, ay: usize, bz: usize) -> Option<usize> {
        self.ey_free[(bx * self.n_l2_y + ay) * self.n_h1_z + bz]
    }

    #[inline]
    fn ez_dof(&self, bx: usize, by: usize, az: usize) -> Option<usize> {
        self.ez_free[(bx * self.n_h1_y + by) * self.n_l2_z + az]
    }

    #[inline]
    fn h1_dof(&self, bx: usize, by: usize, bz: usize) -> Option<usize> {
        self.h1_free[(bx * self.n_h1_y + by) * self.n_h1_z + bz]
    }

    fn cell_axis_h1(&self, cell: usize, n_cells: usize) -> Vec<usize> {
        let r = self.ops_1d.order;
        let mut out = Vec::with_capacity(self.ops_1d.n_h1);
        out.push(cell);
        out.push(cell + 1);
        for b in 2..=r {
            out.push((n_cells + 1) + cell * (r - 1) + (b - 2));
        }
        out
    }

    fn cell_axis_l2(&self, cell: usize) -> Vec<usize> {
        let r = self.ops_1d.order;
        (0..r).map(|a| cell * r + a).collect()
    }

    /// Assemble the symmetric positive semi-definite curl-curl stiffness matrix
    /// `K_curl = int mu_r^-1 (curl w_i) . (curl w_j) dV`.
    #[must_use]
    pub fn assemble_curl_curl(&self, mu_r_per_cell: &[f64]) -> Csr {
        let n = self.n_free_hcurl;
        let mut coo = Coo::new(n, n);
        let (hx, hy, hz) = (self.box_spec.hx(), self.box_spec.hy(), self.box_spec.hz());
        let (sx, sy, sz) = (0.5 * hx, 0.5 * hy, 0.5 * hz);
        let (nx, ny, nz) = (self.box_spec.nx, self.box_spec.ny, self.box_spec.nz);

        for ix in 0..nx {
            let hx_ids = self.cell_axis_h1(ix, nx);
            let lx_ids = self.cell_axis_l2(ix);
            for iy in 0..ny {
                let hy_ids = self.cell_axis_h1(iy, ny);
                let ly_ids = self.cell_axis_l2(iy);
                for iz in 0..nz {
                    let inv_mu = 1.0 / mu_r_per_cell[self.box_spec.cell_index(ix, iy, iz)];
                    let hz_ids = self.cell_axis_h1(iz, nz);
                    let lz_ids = self.cell_axis_l2(iz);
                    let ids = CellAxisIds {
                        hx: &hx_ids,
                        hy: &hy_ids,
                        hz: &hz_ids,
                        lx: &lx_ids,
                        ly: &ly_ids,
                        lz: &lz_ids,
                    };
                    self.push_cell_curl_curl(&mut coo, &ids, [sx, sy, sz], inv_mu);
                }
            }
        }
        ops::symmetrize(&coo.assemble())
    }

    fn push_cell_curl_curl(
        &self,
        coo: &mut Coo,
        ids: &CellAxisIds<'_>,
        scales: [f64; 3],
        inv_mu: f64,
    ) {
        let [sx, sy, sz] = scales;

        // Diagonal blocks: (Ex, Ex), (Ey, Ey), (Ez, Ez).
        let c_ex_y = inv_mu * (sx * sz / sy);
        let c_ex_z = inv_mu * (sx * sy / sz);
        self.push_diag_curl_ex(coo, ids, c_ex_y, c_ex_z);

        let c_ey_x = inv_mu * (sy * sz / sx);
        let c_ey_z = inv_mu * (sx * sy / sz);
        self.push_diag_curl_ey(coo, ids, c_ey_x, c_ey_z);

        let c_ez_x = inv_mu * (sy * sz / sx);
        let c_ez_y = inv_mu * (sx * sz / sy);
        self.push_diag_curl_ez(coo, ids, c_ez_x, c_ez_y);

        // Off-diagonal symmetric cross-component curl couplings.
        self.push_cross_curl_xy(coo, ids, -inv_mu * sz);
        self.push_cross_curl_xz(coo, ids, -inv_mu * sy);
        self.push_cross_curl_yz(coo, ids, -inv_mu * sx);
    }

    fn push_cross_curl_xy(&self, coo: &mut Coo, ids: &CellAxisIds<'_>, coeff: f64) {
        let (nh, nl) = (self.ops_1d.n_h1, self.ops_1d.n_l2);
        for ax in 0..nl {
            for by in 0..nh {
                for bz in 0..nh {
                    let Some(row) = self.ex_dof(ids.lx[ax], ids.hy[by], ids.hz[bz]) else {
                        continue;
                    };
                    for bx in 0..nh {
                        let d_x = self.ops_1d.d(ax, bx) * self.ops_1d.m_l2(ax, ax);
                        if d_x == 0.0 {
                            continue;
                        }
                        for ay in 0..nl {
                            let d_y = self.ops_1d.d(ay, by) * self.ops_1d.m_l2(ay, ay);
                            if d_y == 0.0 {
                                continue;
                            }
                            let xy_prod = coeff * d_x * d_y;
                            for bz2 in 0..nh {
                                let Some(col) = self.ey_dof(ids.hx[bx], ids.ly[ay], ids.hz[bz2])
                                else {
                                    continue;
                                };
                                let val = xy_prod * self.ops_1d.m_h1(bz, bz2);
                                if val != 0.0 {
                                    coo.push(row, col, val);
                                    coo.push(col, row, val);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    fn push_cross_curl_xz(&self, coo: &mut Coo, ids: &CellAxisIds<'_>, coeff: f64) {
        let (nh, nl) = (self.ops_1d.n_h1, self.ops_1d.n_l2);
        for ax in 0..nl {
            for by in 0..nh {
                for bz in 0..nh {
                    let Some(row) = self.ex_dof(ids.lx[ax], ids.hy[by], ids.hz[bz]) else {
                        continue;
                    };
                    for bx in 0..nh {
                        let d_x = self.ops_1d.d(ax, bx) * self.ops_1d.m_l2(ax, ax);
                        if d_x == 0.0 {
                            continue;
                        }
                        for az in 0..nl {
                            let d_z = self.ops_1d.d(az, bz) * self.ops_1d.m_l2(az, az);
                            if d_z == 0.0 {
                                continue;
                            }
                            let xz_prod = coeff * d_x * d_z;
                            for by2 in 0..nh {
                                let Some(col) = self.ez_dof(ids.hx[bx], ids.hy[by2], ids.lz[az])
                                else {
                                    continue;
                                };
                                let val = xz_prod * self.ops_1d.m_h1(by, by2);
                                if val != 0.0 {
                                    coo.push(row, col, val);
                                    coo.push(col, row, val);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    fn push_cross_curl_yz(&self, coo: &mut Coo, ids: &CellAxisIds<'_>, coeff: f64) {
        let (nh, nl) = (self.ops_1d.n_h1, self.ops_1d.n_l2);
        for bx in 0..nh {
            for ay in 0..nl {
                for bz in 0..nh {
                    let Some(row) = self.ey_dof(ids.hx[bx], ids.ly[ay], ids.hz[bz]) else {
                        continue;
                    };
                    for by in 0..nh {
                        let d_y = self.ops_1d.d(ay, by) * self.ops_1d.m_l2(ay, ay);
                        if d_y == 0.0 {
                            continue;
                        }
                        for az in 0..nl {
                            let d_z = self.ops_1d.d(az, bz) * self.ops_1d.m_l2(az, az);
                            if d_z == 0.0 {
                                continue;
                            }
                            let yz_prod = coeff * d_y * d_z;
                            for bx2 in 0..nh {
                                let Some(col) = self.ez_dof(ids.hx[bx2], ids.hy[by], ids.lz[az])
                                else {
                                    continue;
                                };
                                let val = yz_prod * self.ops_1d.m_h1(bx, bx2);
                                if val != 0.0 {
                                    coo.push(row, col, val);
                                    coo.push(col, row, val);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    fn push_diag_curl_ex(&self, coo: &mut Coo, ids: &CellAxisIds<'_>, c_y: f64, c_z: f64) {
        let (nh, nl) = (self.ops_1d.n_h1, self.ops_1d.n_l2);
        for ax in 0..nl {
            let mx = self.ops_1d.m_l2(ax, ax);
            for by1 in 0..nh {
                for bz1 in 0..nh {
                    let Some(row) = self.ex_dof(ids.lx[ax], ids.hy[by1], ids.hz[bz1]) else {
                        continue;
                    };
                    for by2 in 0..nh {
                        let ky = self.ops_1d.k_h1(by1, by2);
                        let my = self.ops_1d.m_h1(by1, by2);
                        for bz2 in 0..nh {
                            let Some(col) = self.ex_dof(ids.lx[ax], ids.hy[by2], ids.hz[bz2])
                            else {
                                continue;
                            };
                            let term = c_y * ky * self.ops_1d.m_h1(bz1, bz2)
                                + c_z * my * self.ops_1d.k_h1(bz1, bz2);
                            let val = mx * term;
                            if val != 0.0 {
                                coo.push(row, col, val);
                            }
                        }
                    }
                }
            }
        }
    }

    fn push_diag_curl_ey(&self, coo: &mut Coo, ids: &CellAxisIds<'_>, c_x: f64, c_z: f64) {
        let (nh, nl) = (self.ops_1d.n_h1, self.ops_1d.n_l2);
        for ay in 0..nl {
            let my = self.ops_1d.m_l2(ay, ay);
            for bx1 in 0..nh {
                for bz1 in 0..nh {
                    let Some(row) = self.ey_dof(ids.hx[bx1], ids.ly[ay], ids.hz[bz1]) else {
                        continue;
                    };
                    for bx2 in 0..nh {
                        let kx = self.ops_1d.k_h1(bx1, bx2);
                        let mx = self.ops_1d.m_h1(bx1, bx2);
                        for bz2 in 0..nh {
                            let Some(col) = self.ey_dof(ids.hx[bx2], ids.ly[ay], ids.hz[bz2])
                            else {
                                continue;
                            };
                            let term = c_x * kx * self.ops_1d.m_h1(bz1, bz2)
                                + c_z * mx * self.ops_1d.k_h1(bz1, bz2);
                            let val = my * term;
                            if val != 0.0 {
                                coo.push(row, col, val);
                            }
                        }
                    }
                }
            }
        }
    }

    fn push_diag_curl_ez(&self, coo: &mut Coo, ids: &CellAxisIds<'_>, c_x: f64, c_y: f64) {
        let (nh, nl) = (self.ops_1d.n_h1, self.ops_1d.n_l2);
        for az in 0..nl {
            let mz = self.ops_1d.m_l2(az, az);
            for bx1 in 0..nh {
                for by1 in 0..nh {
                    let Some(row) = self.ez_dof(ids.hx[bx1], ids.hy[by1], ids.lz[az]) else {
                        continue;
                    };
                    for bx2 in 0..nh {
                        let kx = self.ops_1d.k_h1(bx1, bx2);
                        let mx = self.ops_1d.m_h1(bx1, bx2);
                        for by2 in 0..nh {
                            let Some(col) = self.ez_dof(ids.hx[bx2], ids.hy[by2], ids.lz[az])
                            else {
                                continue;
                            };
                            let term = c_x * kx * self.ops_1d.m_h1(by1, by2)
                                + c_y * mx * self.ops_1d.k_h1(by1, by2);
                            let val = mz * term;
                            if val != 0.0 {
                                coo.push(row, col, val);
                            }
                        }
                    }
                }
            }
        }
    }

    /// Assemble the symmetric weighted H(curl) mass matrix
    /// `M_w = int w(x) w_i . w_j dV`.
    #[must_use]
    pub fn assemble_mass(&self, weight_per_cell: &[f64]) -> Csr {
        let n = self.n_free_hcurl;
        let mut coo = Coo::new(n, n);
        let jacobian = 0.125 * self.box_spec.cell_volume();
        let (nx, ny, nz) = (self.box_spec.nx, self.box_spec.ny, self.box_spec.nz);

        for ix in 0..nx {
            let hx_ids = self.cell_axis_h1(ix, nx);
            let lx_ids = self.cell_axis_l2(ix);
            for iy in 0..ny {
                let hy_ids = self.cell_axis_h1(iy, ny);
                let ly_ids = self.cell_axis_l2(iy);
                for iz in 0..nz {
                    let w = weight_per_cell[self.box_spec.cell_index(ix, iy, iz)];
                    if w == 0.0 {
                        continue;
                    }
                    let hz_ids = self.cell_axis_h1(iz, nz);
                    let lz_ids = self.cell_axis_l2(iz);
                    let ids = CellAxisIds {
                        hx: &hx_ids,
                        hy: &hy_ids,
                        hz: &hz_ids,
                        lx: &lx_ids,
                        ly: &ly_ids,
                        lz: &lz_ids,
                    };
                    self.push_cell_mass(&mut coo, &ids, w * jacobian);
                }
            }
        }
        ops::symmetrize(&coo.assemble())
    }

    fn push_cell_mass(&self, coo: &mut Coo, ids: &CellAxisIds<'_>, scale: f64) {
        let (nh, nl) = (self.ops_1d.n_h1, self.ops_1d.n_l2);
        // Ex mass
        for ax in 0..nl {
            let w_ax = scale * self.ops_1d.m_l2(ax, ax);
            for by1 in 0..nh {
                for bz1 in 0..nh {
                    let Some(row) = self.ex_dof(ids.lx[ax], ids.hy[by1], ids.hz[bz1]) else {
                        continue;
                    };
                    for by2 in 0..nh {
                        let w_y = w_ax * self.ops_1d.m_h1(by1, by2);
                        for bz2 in 0..nh {
                            let Some(col) = self.ex_dof(ids.lx[ax], ids.hy[by2], ids.hz[bz2])
                            else {
                                continue;
                            };
                            let val = w_y * self.ops_1d.m_h1(bz1, bz2);
                            if val != 0.0 {
                                coo.push(row, col, val);
                            }
                        }
                    }
                }
            }
        }
        // Ey mass
        for ay in 0..nl {
            let w_ay = scale * self.ops_1d.m_l2(ay, ay);
            for bx1 in 0..nh {
                for bz1 in 0..nh {
                    let Some(row) = self.ey_dof(ids.hx[bx1], ids.ly[ay], ids.hz[bz1]) else {
                        continue;
                    };
                    for bx2 in 0..nh {
                        let w_x = w_ay * self.ops_1d.m_h1(bx1, bx2);
                        for bz2 in 0..nh {
                            let Some(col) = self.ey_dof(ids.hx[bx2], ids.ly[ay], ids.hz[bz2])
                            else {
                                continue;
                            };
                            let val = w_x * self.ops_1d.m_h1(bz1, bz2);
                            if val != 0.0 {
                                coo.push(row, col, val);
                            }
                        }
                    }
                }
            }
        }
        // Ez mass
        for az in 0..nl {
            let w_az = scale * self.ops_1d.m_l2(az, az);
            for bx1 in 0..nh {
                for by1 in 0..nh {
                    let Some(row) = self.ez_dof(ids.hx[bx1], ids.hy[by1], ids.lz[az]) else {
                        continue;
                    };
                    for bx2 in 0..nh {
                        let w_x = w_az * self.ops_1d.m_h1(bx1, bx2);
                        for by2 in 0..nh {
                            let Some(col) = self.ez_dof(ids.hx[bx2], ids.hy[by2], ids.lz[az])
                            else {
                                continue;
                            };
                            let val = w_x * self.ops_1d.m_h1(by1, by2);
                            if val != 0.0 {
                                coo.push(row, col, val);
                            }
                        }
                    }
                }
            }
        }
    }

    /// Assemble the exact discrete gradient operator `G: H^1_0 -> H_0(curl)`.
    ///
    /// By the exact tensor-product de Rham property, `K_curl * G = 0` to machine
    /// precision for any all-PEC cavity mesh.
    #[must_use]
    pub fn assemble_gradient(&self) -> Csr {
        let mut coo = Coo::new(self.n_free_hcurl, self.n_free_h1);
        let (inv_sx, inv_sy, inv_sz) = (
            2.0 / self.box_spec.hx(),
            2.0 / self.box_spec.hy(),
            2.0 / self.box_spec.hz(),
        );
        let (nx, ny, nz) = (self.box_spec.nx, self.box_spec.ny, self.box_spec.nz);
        let (nh, nl) = (self.ops_1d.n_h1, self.ops_1d.n_l2);

        // Ex = d(phi)/dx
        for ix in 0..nx {
            let hx_ids = self.cell_axis_h1(ix, nx);
            let lx_ids = self.cell_axis_l2(ix);
            for ax in 0..nl {
                for bx in 0..nh {
                    let val = inv_sx * self.ops_1d.d(ax, bx);
                    if val == 0.0 {
                        continue;
                    }
                    for by in 0..self.n_h1_y {
                        for bz in 0..self.n_h1_z {
                            if let (Some(r), Some(c)) = (
                                self.ex_dof(lx_ids[ax], by, bz),
                                self.h1_dof(hx_ids[bx], by, bz),
                            ) {
                                coo.push(r, c, val);
                            }
                        }
                    }
                }
            }
        }
        // Ey = d(phi)/dy
        for iy in 0..ny {
            let hy_ids = self.cell_axis_h1(iy, ny);
            let ly_ids = self.cell_axis_l2(iy);
            for ay in 0..nl {
                for by in 0..nh {
                    let val = inv_sy * self.ops_1d.d(ay, by);
                    if val == 0.0 {
                        continue;
                    }
                    for bx in 0..self.n_h1_x {
                        for bz in 0..self.n_h1_z {
                            if let (Some(r), Some(c)) = (
                                self.ey_dof(bx, ly_ids[ay], bz),
                                self.h1_dof(bx, hy_ids[by], bz),
                            ) {
                                coo.push(r, c, val);
                            }
                        }
                    }
                }
            }
        }
        // Ez = d(phi)/dz
        for iz in 0..nz {
            let hz_ids = self.cell_axis_h1(iz, nz);
            let lz_ids = self.cell_axis_l2(iz);
            for az in 0..nl {
                for bz in 0..nh {
                    let val = inv_sz * self.ops_1d.d(az, bz);
                    if val == 0.0 {
                        continue;
                    }
                    for bx in 0..self.n_h1_x {
                        for by in 0..self.n_h1_y {
                            if let (Some(r), Some(c)) = (
                                self.ez_dof(bx, by, lz_ids[az]),
                                self.h1_dof(bx, by, hz_ids[bz]),
                            ) {
                                coo.push(r, c, val);
                            }
                        }
                    }
                }
            }
        }
        coo.assemble()
    }

    /// Measure the discrete de Rham curl-grad annihilation defect
    /// `||K_curl G phi||_2 / ||G phi||_2` on a deterministic smooth interior 0-form.
    #[must_use]
    pub fn check_discrete_derham_annihilation(&self) -> f64 {
        if self.n_free_h1 == 0 {
            return 0.0;
        }
        let ones = vec![1.0_f64; self.cell_count()];
        let k_curl = self.assemble_curl_curl(&ones);
        let grad = self.assemble_gradient();
        let phi: Vec<f64> = (0..self.n_free_h1)
            .map(|i| det::sin((i as f64 + 1.0) * 0.73) + 0.5 * det::cos((i as f64 + 1.0) * 1.19))
            .collect();
        let mut g_phi = vec![0.0_f64; self.n_free_hcurl];
        grad.spmv(&phi, &mut g_phi);
        let mut kg_phi = vec![0.0_f64; self.n_free_hcurl];
        k_curl.spmv(&g_phi, &mut kg_phi);
        let denom = fs_solver::norm2(&g_phi);
        if denom == 0.0 {
            return 0.0;
        }
        fs_solver::norm2(&kg_phi) / denom
    }

    /// Assemble the TE10 waveguide port boundary mass operator `B_port` and
    /// normalized incident TE10 mode excitation vector `e_inc`, `f_inc = B_port e_inc`.
    pub(crate) fn assemble_port_impedance(
        &self,
        frequency_hz: f64,
    ) -> Result<PortAssembly, CavityError> {
        let port = self.port.ok_or(CavityError::InvalidPort(
            "mesh was constructed without a waveguide feed port",
        ))?;
        let beta_10 = port.propagation_beta(&self.box_spec, frequency_hz)?;
        let omega = 2.0 * PI * frequency_hz;
        let b_port = self.assemble_port_surface_mass(port);
        let mut e_inc = self.project_te10_incident_mode(port)?;

        let mut b_e_inc = vec![0.0_f64; self.n_free_hcurl];
        b_port.spmv(&e_inc, &mut b_e_inc);
        let raw_norm_sq = fs_solver::dot(&e_inc, &b_e_inc);
        if !(raw_norm_sq.is_finite() && raw_norm_sq > 0.0) {
            return Err(CavityError::InvalidPort(
                "projected TE10 incident port mode has zero energy on aperture",
            ));
        }
        let target_norm_sq = 2.0 * omega * MU_0_H_PER_M * port.incident_power_w / beta_10;
        let scale = det::sqrt(target_norm_sq / raw_norm_sq);
        for v in &mut e_inc {
            *v *= scale;
        }
        let mut f_inc = vec![0.0_f64; self.n_free_hcurl];
        b_port.spmv(&e_inc, &mut f_inc);
        let e_inc_b_norm_sq = fs_solver::dot(&e_inc, &f_inc);

        Ok(PortAssembly {
            beta_10,
            b_port,
            e_inc,
            f_inc,
            e_inc_b_norm_sq,
        })
    }

    fn assemble_port_surface_mass(&self, port: WaveguidePortSpec) -> Csr {
        let n = self.n_free_hcurl;
        let mut coo = Coo::new(n, n);
        match port.wall {
            WaveguidePortWall::XMin => self.push_xmin_port_mass(&mut coo, port),
            WaveguidePortWall::ZMax => self.push_zmax_port_mass(&mut coo, port),
        }
        ops::symmetrize(&coo.assemble())
    }

    fn push_xmin_port_mass(&self, coo: &mut Coo, port: WaveguidePortSpec) {
        let (nh, nl) = (self.ops_1d.n_h1, self.ops_1d.n_l2);
        let area_jac = 0.25 * self.box_spec.hy() * self.box_spec.hz();
        for iy in port.broad_cell_start..port.broad_cell_end {
            let hy_ids = self.cell_axis_h1(iy, self.box_spec.ny);
            let ly_ids = self.cell_axis_l2(iy);
            for iz in port.narrow_cell_start..port.narrow_cell_end {
                let hz_ids = self.cell_axis_h1(iz, self.box_spec.nz);
                let lz_ids = self.cell_axis_l2(iz);
                for az in 0..nl {
                    let w_az = area_jac * self.ops_1d.m_l2(az, az);
                    for by1 in 0..nh {
                        let Some(r) = self.ez_dof(0, hy_ids[by1], lz_ids[az]) else {
                            continue;
                        };
                        for by2 in 0..nh {
                            let Some(c) = self.ez_dof(0, hy_ids[by2], lz_ids[az]) else {
                                continue;
                            };
                            let v = w_az * self.ops_1d.m_h1(by1, by2);
                            if v != 0.0 {
                                coo.push(r, c, v);
                            }
                        }
                    }
                }
                for ay in 0..nl {
                    let w_ay = area_jac * self.ops_1d.m_l2(ay, ay);
                    for bz1 in 0..nh {
                        let Some(r) = self.ey_dof(0, ly_ids[ay], hz_ids[bz1]) else {
                            continue;
                        };
                        for bz2 in 0..nh {
                            let Some(c) = self.ey_dof(0, ly_ids[ay], hz_ids[bz2]) else {
                                continue;
                            };
                            let v = w_ay * self.ops_1d.m_h1(bz1, bz2);
                            if v != 0.0 {
                                coo.push(r, c, v);
                            }
                        }
                    }
                }
            }
        }
    }

    fn push_zmax_port_mass(&self, coo: &mut Coo, port: WaveguidePortSpec) {
        let (nh, nl) = (self.ops_1d.n_h1, self.ops_1d.n_l2);
        let area_jac = 0.25 * self.box_spec.hx() * self.box_spec.hy();
        let top_z = self.box_spec.nz;
        for ix in port.broad_cell_start..port.broad_cell_end {
            let hx_ids = self.cell_axis_h1(ix, self.box_spec.nx);
            let lx_ids = self.cell_axis_l2(ix);
            for iy in port.narrow_cell_start..port.narrow_cell_end {
                let hy_ids = self.cell_axis_h1(iy, self.box_spec.ny);
                let ly_ids = self.cell_axis_l2(iy);
                for ay in 0..nl {
                    let w_ay = area_jac * self.ops_1d.m_l2(ay, ay);
                    for bx1 in 0..nh {
                        let Some(r) = self.ey_dof(hx_ids[bx1], ly_ids[ay], top_z) else {
                            continue;
                        };
                        for bx2 in 0..nh {
                            let Some(c) = self.ey_dof(hx_ids[bx2], ly_ids[ay], top_z) else {
                                continue;
                            };
                            let v = w_ay * self.ops_1d.m_h1(bx1, bx2);
                            if v != 0.0 {
                                coo.push(r, c, v);
                            }
                        }
                    }
                }
                for ax in 0..nl {
                    let w_ax = area_jac * self.ops_1d.m_l2(ax, ax);
                    for by1 in 0..nh {
                        let Some(r) = self.ex_dof(lx_ids[ax], hy_ids[by1], top_z) else {
                            continue;
                        };
                        for by2 in 0..nh {
                            let Some(c) = self.ex_dof(lx_ids[ax], hy_ids[by2], top_z) else {
                                continue;
                            };
                            let v = w_ax * self.ops_1d.m_h1(by1, by2);
                            if v != 0.0 {
                                coo.push(r, c, v);
                            }
                        }
                    }
                }
            }
        }
    }

    /// Project the fundamental `TE10` aperture profile `sin(pi * s / a_wg)` onto
    /// the 1D broad-wall Lobatto H1_0 basis and lift to the polarized 1-form DOFs.
    fn project_te10_incident_mode(&self, port: WaveguidePortSpec) -> Result<Vec<f64>, CavityError> {
        let n_broad_cells = port.broad_cell_end - port.broad_cell_start;
        let (h_broad, n_axis_cells) = match port.wall {
            WaveguidePortWall::XMin => (self.box_spec.hy(), self.box_spec.ny),
            WaveguidePortWall::ZMax => (self.box_spec.hx(), self.box_spec.nx),
        };
        let r = self.ops_1d.order;
        // Collect global 1D H1 indices strictly interior to the broad-wall interval.
        let mut interior_h1 = Vec::new();
        for v in (port.broad_cell_start + 1)..port.broad_cell_end {
            interior_h1.push(v);
        }
        for c in port.broad_cell_start..port.broad_cell_end {
            for b in 2..=r {
                interior_h1.push((n_axis_cells + 1) + c * (r - 1) + (b - 2));
            }
        }
        let m = interior_h1.len();
        if m == 0 {
            return Err(CavityError::InvalidPort(
                "waveguide port broad wall has zero interior Lobatto DOFs",
            ));
        }

        // Exact 1D L2 projection of sin(pi * (x - x0) / a_wg) onto the m interior H1 DOFs.
        let (qx, qw) = gauss_legendre(r + 3);
        let a_wg = (n_broad_cells as f64) * h_broad;
        let mut mass = vec![0.0_f64; m * m];
        let mut rhs = vec![0.0_f64; m];
        for c_rel in 0..n_broad_cells {
            let c = port.broad_cell_start + c_rel;
            let local_global = self.cell_axis_h1(c, n_axis_cells);
            let local_pos: Vec<Option<usize>> = local_global
                .iter()
                .map(|g| interior_h1.iter().position(|id| id == g))
                .collect();
            for (&xi, &w) in qx.iter().zip(&qw) {
                let s = ((c_rel as f64) + 0.5 * (1.0 + xi)) * h_broad;
                let g_val = det::sin(PI * s / a_wg);
                let (vals, _) = lobatto_shapes(r, xi);
                for (i_loc, &p_i) in local_pos.iter().enumerate() {
                    let Some(row) = p_i else { continue };
                    rhs[row] += w * g_val * vals[i_loc];
                    for (j_loc, &p_j) in local_pos.iter().enumerate() {
                        let Some(col) = p_j else { continue };
                        mass[row * m + col] += w * vals[i_loc] * vals[j_loc];
                    }
                }
            }
        }
        let coeffs = solve_small_spd(&mass, &rhs, m)?;

        let mut e_inc = vec![0.0_f64; self.n_free_hcurl];
        match port.wall {
            WaveguidePortWall::XMin => {
                // Polarized along Z (L_0 = 1 along every port cell in Z).
                for iz in port.narrow_cell_start..port.narrow_cell_end {
                    let lz0 = iz * r;
                    for (&by, &coeff) in interior_h1.iter().zip(&coeffs) {
                        if let Some(dof) = self.ez_dof(0, by, lz0) {
                            e_inc[dof] = coeff;
                        }
                    }
                }
            }
            WaveguidePortWall::ZMax => {
                // Polarized along Y (L_0 = 1 along every port cell in Y).
                let top_z = self.box_spec.nz;
                for iy in port.narrow_cell_start..port.narrow_cell_end {
                    let ly0 = iy * r;
                    for (&bx, &coeff) in interior_h1.iter().zip(&coeffs) {
                        if let Some(dof) = self.ey_dof(bx, ly0, top_z) {
                            e_inc[dof] = coeff;
                        }
                    }
                }
            }
        }
        Ok(e_inc)
    }

    /// Integrate exact per-cell electromagnetic dissipation `P_e` [W] and
    /// volumetric power density `q'''_e = P_e / V_e` [W/m^3].
    ///
    /// By algebraic identity of cell-mass assembly, `sum_e P_e` equals
    /// `0.5 * omega * eps_0 * (e_re^T M_{eps''} e_re + e_im^T M_{eps''} e_im)`
    /// to machine precision.
    #[must_use]
    pub fn cell_absorbed_powers(
        &self,
        e_re: &[f64],
        e_im: &[f64],
        eps_eff_loss: &[f64],
        omega_rad_s: f64,
    ) -> (Vec<f64>, Vec<f64>) {
        let n_cells = self.cell_count();
        let mut cell_power_w = vec![0.0_f64; n_cells];
        let mut cell_q = vec![0.0_f64; n_cells];
        let vol = self.box_spec.cell_volume();
        let jacobian = 0.125 * vol;
        let prefactor = 0.5 * omega_rad_s * EPS_0_F_PER_M * jacobian;
        let (nx, ny, nz) = (self.box_spec.nx, self.box_spec.ny, self.box_spec.nz);

        for ix in 0..nx {
            let hx_ids = self.cell_axis_h1(ix, nx);
            let lx_ids = self.cell_axis_l2(ix);
            for iy in 0..ny {
                let hy_ids = self.cell_axis_h1(iy, ny);
                let ly_ids = self.cell_axis_l2(iy);
                for iz in 0..nz {
                    let cell = self.box_spec.cell_index(ix, iy, iz);
                    let loss = eps_eff_loss[cell];
                    if loss == 0.0 {
                        continue;
                    }
                    let hz_ids = self.cell_axis_h1(iz, nz);
                    let lz_ids = self.cell_axis_l2(iz);
                    let ids = CellAxisIds {
                        hx: &hx_ids,
                        hy: &hy_ids,
                        hz: &hz_ids,
                        lx: &lx_ids,
                        ly: &ly_ids,
                        lz: &lz_ids,
                    };
                    let energy_sq = (self.cell_field_norm_sq(&ids, e_re)
                        + self.cell_field_norm_sq(&ids, e_im))
                    .max(0.0);
                    let p_w = prefactor * loss * energy_sq;
                    cell_power_w[cell] = p_w;
                    cell_q[cell] = p_w / vol;
                }
            }
        }
        (cell_power_w, cell_q)
    }

    fn cell_field_norm_sq(&self, ids: &CellAxisIds<'_>, field: &[f64]) -> f64 {
        let (nh, nl) = (self.ops_1d.n_h1, self.ops_1d.n_l2);
        let mut sum = 0.0_f64;
        for ax in 0..nl {
            let w_ax = self.ops_1d.m_l2(ax, ax);
            for by1 in 0..nh {
                for bz1 in 0..nh {
                    let Some(r) = self.ex_dof(ids.lx[ax], ids.hy[by1], ids.hz[bz1]) else {
                        continue;
                    };
                    let vr = field[r];
                    for by2 in 0..nh {
                        let w_y = w_ax * vr * self.ops_1d.m_h1(by1, by2);
                        for bz2 in 0..nh {
                            if let Some(c) = self.ex_dof(ids.lx[ax], ids.hy[by2], ids.hz[bz2]) {
                                sum += w_y * self.ops_1d.m_h1(bz1, bz2) * field[c];
                            }
                        }
                    }
                }
            }
        }
        for ay in 0..nl {
            let w_ay = self.ops_1d.m_l2(ay, ay);
            for bx1 in 0..nh {
                for bz1 in 0..nh {
                    let Some(r) = self.ey_dof(ids.hx[bx1], ids.ly[ay], ids.hz[bz1]) else {
                        continue;
                    };
                    let vr = field[r];
                    for bx2 in 0..nh {
                        let w_x = w_ay * vr * self.ops_1d.m_h1(bx1, bx2);
                        for bz2 in 0..nh {
                            if let Some(c) = self.ey_dof(ids.hx[bx2], ids.ly[ay], ids.hz[bz2]) {
                                sum += w_x * self.ops_1d.m_h1(bz1, bz2) * field[c];
                            }
                        }
                    }
                }
            }
        }
        for az in 0..nl {
            let w_az = self.ops_1d.m_l2(az, az);
            for bx1 in 0..nh {
                for by1 in 0..nh {
                    let Some(r) = self.ez_dof(ids.hx[bx1], ids.hy[by1], ids.lz[az]) else {
                        continue;
                    };
                    let vr = field[r];
                    for bx2 in 0..nh {
                        let w_x = w_az * vr * self.ops_1d.m_h1(bx1, bx2);
                        for by2 in 0..nh {
                            if let Some(c) = self.ez_dof(ids.hx[bx2], ids.hy[by2], ids.lz[az]) {
                                sum += w_x * self.ops_1d.m_h1(by1, by2) * field[c];
                            }
                        }
                    }
                }
            }
        }
        sum
    }
}

struct CellAxisIds<'a> {
    hx: &'a [usize],
    hy: &'a [usize],
    hz: &'a [usize],
    lx: &'a [usize],
    ly: &'a [usize],
    lz: &'a [usize],
}

type AxisGridDims = ((usize, usize, usize), (usize, usize, usize));

/// Pre-check exact free H(curl) DOF count and H1 grid volume before allocating
/// index maps so oversized meshes refuse immediately under RULE 1.1.
fn precheck_hcurl_capacity(
    box_spec: &CavityBoxSpec,
    port: Option<WaveguidePortSpec>,
) -> Result<AxisGridDims, CavityError> {
    let r = box_spec.order;
    let (Some(n_l2_x), Some(n_l2_y), Some(n_l2_z)) = (
        box_spec.nx.checked_mul(r),
        box_spec.ny.checked_mul(r),
        box_spec.nz.checked_mul(r),
    ) else {
        return Err(CavityError::DofCapExceeded {
            free_dofs: usize::MAX,
            max_free_dofs: MAX_FREE_DOFS_3D,
        });
    };
    let (Some(n_h1_x), Some(n_h1_y), Some(n_h1_z)) = (
        n_l2_x.checked_add(1),
        n_l2_y.checked_add(1),
        n_l2_z.checked_add(1),
    ) else {
        return Err(CavityError::DofCapExceeded {
            free_dofs: usize::MAX,
            max_free_dofs: MAX_FREE_DOFS_3D,
        });
    };

    let int_x = n_l2_x.saturating_sub(1);
    let int_y = n_l2_y.saturating_sub(1);
    let int_z = n_l2_z.saturating_sub(1);
    let interior_hcurl = n_l2_x
        .saturating_mul(int_y)
        .saturating_mul(int_z)
        .saturating_add(int_x.saturating_mul(n_l2_y).saturating_mul(int_z))
        .saturating_add(int_x.saturating_mul(int_y).saturating_mul(n_l2_z));
    let port_hcurl = match port {
        Some(p) => {
            let nb_l2 = (p.broad_cell_end - p.broad_cell_start).saturating_mul(r);
            let nn_l2 = (p.narrow_cell_end - p.narrow_cell_start).saturating_mul(r);
            nb_l2
                .saturating_mul(nn_l2.saturating_sub(1))
                .saturating_add(nb_l2.saturating_sub(1).saturating_mul(nn_l2))
        }
        None => 0,
    };
    let predicted_hcurl = interior_hcurl.saturating_add(port_hcurl);
    if predicted_hcurl == 0 {
        return Err(CavityError::InvalidGrid(
            "cavity mesh has zero interior H(curl) degrees of freedom",
        ));
    }
    if predicted_hcurl > MAX_FREE_DOFS_3D {
        return Err(CavityError::DofCapExceeded {
            free_dofs: predicted_hcurl,
            max_free_dofs: MAX_FREE_DOFS_3D,
        });
    }
    let h1_grid_nodes = n_h1_x.saturating_mul(n_h1_y).saturating_mul(n_h1_z);
    if h1_grid_nodes > MAX_FREE_DOFS_3D.saturating_mul(64) {
        return Err(CavityError::DofCapExceeded {
            free_dofs: h1_grid_nodes,
            max_free_dofs: MAX_FREE_DOFS_3D,
        });
    }
    Ok(((n_h1_x, n_h1_y, n_h1_z), (n_l2_x, n_l2_y, n_l2_z)))
}

fn is_h1_strictly_interior_cavity(dof: usize, n_cells: usize) -> bool {
    dof != 0 && dof != n_cells
}

fn is_h1_strictly_interior_interval(
    dof: usize,
    n_cells: usize,
    order: usize,
    start_cell: usize,
    end_cell: usize,
) -> bool {
    if dof <= n_cells {
        dof > start_cell && dof < end_cell
    } else if order >= 2 {
        let cell = (dof - (n_cells + 1)) / (order - 1);
        (start_cell..end_cell).contains(&cell)
    } else {
        false
    }
}

fn build_ex_free_map(
    box_spec: &CavityBoxSpec,
    port: Option<WaveguidePortSpec>,
    dims: (usize, usize, usize),
    next_id: &mut usize,
) -> Vec<Option<usize>> {
    let (n_l2_x, n_h1_y, n_h1_z) = dims;
    let r = box_spec.order;
    let mut map = vec![None; n_l2_x * n_h1_y * n_h1_z];
    for ax in 0..n_l2_x {
        let cell_x = ax / r;
        for by in 0..n_h1_y {
            let y_in = is_h1_strictly_interior_cavity(by, box_spec.ny);
            for bz in 0..n_h1_z {
                let z_in = is_h1_strictly_interior_cavity(bz, box_spec.nz);
                let on_zmax_port = matches!(port, Some(p) if p.wall == WaveguidePortWall::ZMax
                && bz == box_spec.nz
                && (p.broad_cell_start..p.broad_cell_end).contains(&cell_x)
                && is_h1_strictly_interior_interval(
                    by,
                    box_spec.ny,
                    r,
                    p.narrow_cell_start,
                    p.narrow_cell_end,
                ));
                if (y_in && z_in) || on_zmax_port {
                    let idx = (ax * n_h1_y + by) * n_h1_z + bz;
                    map[idx] = Some(*next_id);
                    *next_id += 1;
                }
            }
        }
    }
    map
}

fn build_ey_free_map(
    box_spec: &CavityBoxSpec,
    port: Option<WaveguidePortSpec>,
    dims: (usize, usize, usize),
    next_id: &mut usize,
) -> Vec<Option<usize>> {
    let (n_h1_x, n_l2_y, n_h1_z) = dims;
    let r = box_spec.order;
    let mut map = vec![None; n_h1_x * n_l2_y * n_h1_z];
    for bx in 0..n_h1_x {
        let x_in = is_h1_strictly_interior_cavity(bx, box_spec.nx);
        for ay in 0..n_l2_y {
            let cell_y = ay / r;
            for bz in 0..n_h1_z {
                let z_in = is_h1_strictly_interior_cavity(bz, box_spec.nz);
                let on_xmin_port = matches!(port, Some(p) if p.wall == WaveguidePortWall::XMin
                && bx == 0
                && (p.broad_cell_start..p.broad_cell_end).contains(&cell_y)
                && is_h1_strictly_interior_interval(
                    bz,
                    box_spec.nz,
                    r,
                    p.narrow_cell_start,
                    p.narrow_cell_end,
                ));
                let on_zmax_port = matches!(port, Some(p) if p.wall == WaveguidePortWall::ZMax
                    && bz == box_spec.nz
                    && is_h1_strictly_interior_interval(
                        bx,
                        box_spec.nx,
                        r,
                        p.broad_cell_start,
                        p.broad_cell_end,
                    )
                    && (p.narrow_cell_start..p.narrow_cell_end).contains(&cell_y));
                if (x_in && z_in) || on_xmin_port || on_zmax_port {
                    let idx = (bx * n_l2_y + ay) * n_h1_z + bz;
                    map[idx] = Some(*next_id);
                    *next_id += 1;
                }
            }
        }
    }
    map
}

fn build_ez_free_map(
    box_spec: &CavityBoxSpec,
    port: Option<WaveguidePortSpec>,
    dims: (usize, usize, usize),
    next_id: &mut usize,
) -> Vec<Option<usize>> {
    let (n_h1_x, n_h1_y, n_l2_z) = dims;
    let r = box_spec.order;
    let mut map = vec![None; n_h1_x * n_h1_y * n_l2_z];
    for bx in 0..n_h1_x {
        let x_in = is_h1_strictly_interior_cavity(bx, box_spec.nx);
        for by in 0..n_h1_y {
            let y_in = is_h1_strictly_interior_cavity(by, box_spec.ny);
            for az in 0..n_l2_z {
                let cell_z = az / r;
                let on_xmin_port = matches!(port, Some(p) if p.wall == WaveguidePortWall::XMin
                    && bx == 0
                    && is_h1_strictly_interior_interval(
                        by,
                        box_spec.ny,
                        r,
                        p.broad_cell_start,
                        p.broad_cell_end,
                    )
                    && (p.narrow_cell_start..p.narrow_cell_end).contains(&cell_z));
                if (x_in && y_in) || on_xmin_port {
                    let idx = (bx * n_h1_y + by) * n_l2_z + az;
                    map[idx] = Some(*next_id);
                    *next_id += 1;
                }
            }
        }
    }
    map
}

fn build_h1_free_map(
    box_spec: &CavityBoxSpec,
    dims: (usize, usize, usize),
) -> (Vec<Option<usize>>, usize) {
    let (n_h1_x, n_h1_y, n_h1_z) = dims;
    let mut map = vec![None; n_h1_x * n_h1_y * n_h1_z];
    let mut next_id = 0usize;
    for bx in 0..n_h1_x {
        if !is_h1_strictly_interior_cavity(bx, box_spec.nx) {
            continue;
        }
        for by in 0..n_h1_y {
            if !is_h1_strictly_interior_cavity(by, box_spec.ny) {
                continue;
            }
            for bz in 0..n_h1_z {
                if is_h1_strictly_interior_cavity(bz, box_spec.nz) {
                    map[(bx * n_h1_y + by) * n_h1_z + bz] = Some(next_id);
                    next_id += 1;
                }
            }
        }
    }
    (map, next_id)
}

/// Solve a tiny dense symmetric positive-definite system `A x = b` via Cholesky
/// (used for 1D broad-wall TE10 mode projection onto <= 64 Lobatto DOFs).
fn solve_small_spd(a: &[f64], b: &[f64], n: usize) -> Result<Vec<f64>, CavityError> {
    let mut l = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if !(sum.is_finite() && sum > 0.0) {
                    return Err(CavityError::InvalidPort(
                        "1D TE10 projection mass matrix is not positive definite",
                    ));
                }
                l[i * n + j] = det::sqrt(sum);
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    let mut y = vec![0.0_f64; n];
    for i in 0..n {
        let mut sum = b[i];
        for k in 0..i {
            sum -= l[i * n + k] * y[k];
        }
        y[i] = sum / l[i * n + i];
    }
    let mut x = vec![0.0_f64; n];
    for i in (0..n).rev() {
        let mut sum = y[i];
        for k in (i + 1)..n {
            sum -= l[k * n + i] * x[k];
        }
        x[i] = sum / l[i * n + i];
    }
    Ok(x)
}
