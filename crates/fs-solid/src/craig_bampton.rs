//! Component-mode synthesis (Craig--Bampton + Rubin residual flexibility),
//! three-rung solid fidelity policy (`Rigid`, `Reduced`, `FullFe`), energy-
//! conserving rung handover, and `fs-ladder::FidelityGraph` evidence binding
//! (bead `frankensim-rc-1109-root-3gc12.11.5`).
//!
//! One physical `(K, M, C)` finite-element solid description with declared port
//! degrees of freedom lowers cleanly onto any fidelity rung:
//! - [`SolidRung::Rigid`]: static/Guyan port condensation (`k = 0` internal
//!   vibration modes) plus exact static thermal dilation.
//! - [`SolidRung::Reduced`]: Craig--Bampton fixed-interface normal modes plus
//!   static constraint modes at the ports, optionally augmented with
//!   M-orthonormal Rubin inertia-relief residual-flexibility modes.
//! - [`SolidRung::FullFe`]: the full unreduced `(K, M, C)` solid on the exact
//!   same ports.
//!
//! Every rung produces a congruent symmetric `(M_r, C_r, K_r)` block that
//! lowers via an exact symplectic scaling onto a structurally passive
//! [`fs_phs::sparse::SparsePortHamiltonian`], preserving identical physical
//! port velocities/forces and exact First & Second Law accounting.

use core::f64::consts::TAU;
use core::fmt;
use std::collections::BTreeMap;

use fs_blake3::{ContentHash, hash_domain};
use fs_la::factor::{cholesky, lu};
use fs_ladder::{
    ClosedInterval, ContextClause, ContextPredicateSet, CostModelRef, DiscrepancyModelRef,
    EdgeEvidenceResolver, EdgeId, FidelityEdge, FidelityGraph, FidelityNode, GraphError,
    Informativeness, ModelCardRef, ModelId, ModelRecommendation, QoiId, QoiSelector, QueryContext,
    QueryEvidenceRef, RegimeAxis, ResolvedEdgeEvidence, TransferRef, ValidityDomain,
};
use fs_math::c64::C64;
use fs_modal::{ModalError, eigh_gen_dense};
use fs_phs::sparse::{SparsePhsError, SparsePortHamiltonian};
use fs_sparse::{Coo, Csr, DirectOrdering, LdltError, LdltOptions, SymbolicLdlt};

use crate::shell::ShellAssembly;

/// Free-mode MacNeal/Rubin residual port flexibility measurement, surface-motion
/// completion, condensed port feedback, and passive PHS realization (`frankensim-tsul5`).
pub mod free_residual;
pub use free_residual::{
    CondensedModalState, FreeModeCutoff, FreeModeResidualPortModel, PortComplianceAudit,
    ResidualPortStepReceipt,
};

const SYM_TOL: f64 = 1.0e-10;
const RUBIN_ORTH_TOL: f64 = 1.0e-10;

/// Typed refusals from component-mode reduction, handover, and fidelity policy.
#[derive(Debug, Clone, PartialEq)]
pub enum CraigBamptonError {
    /// Invalid geometry, parameter, port selection, mode count, or probe band.
    Invalid {
        /// Diagnostic detail.
        what: &'static str,
    },
    /// Matrix or vector shape mismatch.
    Dimension {
        /// Diagnostic detail.
        what: &'static str,
    },
    /// Non-finite input or intermediate arithmetic value.
    NonFinite {
        /// Offending field.
        what: &'static str,
    },
    /// Symmetric operator check failed.
    Asymmetric {
        /// Operator name.
        what: &'static str,
    },
    /// Dense linear solve or Cholesky factorization failed (singular or non-SPD).
    Factor {
        /// Diagnostic detail.
        what: &'static str,
    },
    /// Sparse LDL^T factorization failed (e.g. singular interior block `K_ii`).
    SparseFactor(LdltError),
    /// Generalized eigenproblem on interior `(K_ii, M_ii)` failed.
    Modal(ModalError),
    /// Sparse port-Hamiltonian admission failed.
    Phs(SparsePhsError),
    /// `fs-ladder` fidelity graph error.
    Ladder(GraphError),
}

impl fmt::Display for CraigBamptonError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid { what } => write!(f, "craig-bampton invalid: {what}"),
            Self::Dimension { what } => write!(f, "craig-bampton dimension mismatch: {what}"),
            Self::NonFinite { what } => write!(f, "craig-bampton non-finite: {what}"),
            Self::Asymmetric { what } => write!(f, "craig-bampton asymmetric matrix: {what}"),
            Self::Factor { what } => write!(f, "craig-bampton factorization refused: {what}"),
            Self::SparseFactor(e) => write!(f, "craig-bampton sparse factor refused: {e}"),
            Self::Modal(e) => write!(f, "craig-bampton modal solve refused: {e:?}"),
            Self::Phs(e) => write!(f, "craig-bampton PHS admission refused: {e}"),
            Self::Ladder(e) => write!(f, "craig-bampton fidelity graph refused: {e}"),
        }
    }
}

impl std::error::Error for CraigBamptonError {}

impl From<LdltError> for CraigBamptonError {
    fn from(error: LdltError) -> Self {
        Self::SparseFactor(error)
    }
}

impl From<ModalError> for CraigBamptonError {
    fn from(error: ModalError) -> Self {
        Self::Modal(error)
    }
}

impl From<SparsePhsError> for CraigBamptonError {
    fn from(error: SparsePhsError) -> Self {
        Self::Phs(error)
    }
}

impl From<GraphError> for CraigBamptonError {
    fn from(error: GraphError) -> Self {
        Self::Ladder(error)
    }
}

/// Thermal expansion data attached to a solid part so the rigid and reduced
/// rungs retain exact static thermal dilation without inventing a second model.
#[derive(Debug, Clone, PartialEq)]
pub struct SolidThermalDilation {
    /// Linear coefficient of thermal expansion `alpha` [1/K].
    pub alpha_per_k: f64,
    /// Stress-free reference temperature [K].
    pub reference_temperature_k: f64,
    /// Characteristic part length [m] (e.g. beam length or plate span).
    pub characteristic_length_m: f64,
    /// Thermoelastic stiffness temperature coefficient `(1/E) dE/dT` [1/K]
    /// (zero if neglected).
    pub modulus_temp_coeff_per_k: f64,
    /// Optional full-space thermal equivalent load vector per Kelvin [N/K or N·m/K],
    /// length `n`. When supplied, `K u_th = f_th_per_k` yields exact per-DOF
    /// static thermal displacement per Kelvin.
    pub thermal_load_per_k: Option<Vec<f64>>,
}

impl SolidThermalDilation {
    /// Validate thermal dilation parameters against full dimension `n`.
    ///
    /// # Errors
    /// Refuses non-finite values, non-positive reference temperature or length,
    /// or a wrong-length thermal load vector.
    pub fn validate(&self, n: usize) -> Result<(), CraigBamptonError> {
        if !self.alpha_per_k.is_finite()
            || !(self.reference_temperature_k.is_finite() && self.reference_temperature_k > 0.0)
            || !(self.characteristic_length_m.is_finite() && self.characteristic_length_m > 0.0)
            || !self.modulus_temp_coeff_per_k.is_finite()
        {
            return Err(CraigBamptonError::Invalid {
                what: "finite thermal expansion parameters and positive reference T/length required",
            });
        }
        if let Some(load) = &self.thermal_load_per_k {
            if load.len() != n {
                return Err(CraigBamptonError::Dimension {
                    what: "thermal_load_per_k length must equal full DOF count",
                });
            }
            if load.iter().any(|v| !v.is_finite()) {
                return Err(CraigBamptonError::NonFinite {
                    what: "thermal_load_per_k",
                });
            }
        }
        Ok(())
    }

    /// Linear thermal dilation `alpha * (T - T_ref) * L` [m].
    #[must_use]
    pub fn linear_dilation_m(&self, temperature_k: f64) -> f64 {
        self.alpha_per_k * (temperature_k - self.reference_temperature_k) * self.characteristic_length_m
    }

    /// Relative stiffness factor `1 + (dE/dT / E + 3 alpha) * (T - T_ref)` for
    /// thin flexural elements whose flexural rigidity `E b h^3 / (12 L)` scales
    /// with both modulus drift and isotropic thermal dilation (`b h^3 / L ~ L^3`).
    #[must_use]
    pub fn flexural_stiffness_factor(&self, temperature_k: f64) -> f64 {
        let dt = temperature_k - self.reference_temperature_k;
        1.0 + (self.modulus_temp_coeff_per_k + 3.0 * self.alpha_per_k) * dt
    }
}

/// One fidelity rung for a solid part.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SolidRung {
    /// Static/Guyan port condensation (`k = 0` interior modes) + thermal dilation.
    Rigid,
    /// Craig--Bampton reduction: `n_b` constraint modes + `fixed_modes`
    /// fixed-interface modes, optionally augmented with Rubin residual-flexibility modes.
    Reduced {
        /// Number of retained fixed-interface normal modes (`0..=n_interior`).
        fixed_modes: usize,
        /// Whether to append M-orthonormal Rubin inertia-relief residual modes.
        residual_flexibility: bool,
    },
    /// Unreduced full finite-element operators `(K, M, C)` on the same ports.
    FullFe,
}

impl SolidRung {
    /// Bounded ASCII label compatible with `fs-ladder` model node naming.
    #[must_use]
    pub fn label(self) -> String {
        match self {
            Self::Rigid => "rigid".to_owned(),
            Self::Reduced {
                fixed_modes,
                residual_flexibility: false,
            } => format!("cb-k{fixed_modes}"),
            Self::Reduced {
                fixed_modes,
                residual_flexibility: true,
            } => format!("cb-k{fixed_modes}-rubin"),
            Self::FullFe => "full-fe".to_owned(),
        }
    }
}

/// Authoritative full finite-element solid description `(K, M, C)` with declared
/// port DOFs and optional thermal dilation. All fidelity rungs derive directly
/// from this single model.
#[derive(Debug, Clone)]
pub struct SolidPartModel {
    name: String,
    n: usize,
    /// Row-major `n x n` symmetric PSD stiffness `K`.
    stiffness: Vec<f64>,
    /// Row-major `n x n` symmetric SPD mass `M`.
    mass: Vec<f64>,
    /// Row-major `n x n` symmetric PSD damping `C`.
    damping: Vec<f64>,
    /// Declared port / boundary DOF indices in `0..n` (unique, non-empty).
    port_dofs: Vec<usize>,
    /// Complementary interior DOF indices in ascending order.
    interior_dofs: Vec<usize>,
    /// Optional thermal dilation specification.
    thermal: Option<SolidThermalDilation>,
}

impl SolidPartModel {
    /// Admit a full FE solid model from row-major symmetric `(K, M, C)` and
    /// declared port DOF indices.
    ///
    /// # Errors
    /// Refuses invalid shapes, non-finite/asymmetric matrices, non-SPD mass,
    /// empty/duplicate/out-of-range port DOFs, or invalid thermal data.
    pub fn new(
        name: impl Into<String>,
        n: usize,
        mut stiffness: Vec<f64>,
        mut mass: Vec<f64>,
        mut damping: Vec<f64>,
        port_dofs: Vec<usize>,
        thermal: Option<SolidThermalDilation>,
    ) -> Result<Self, CraigBamptonError> {
        let name = name.into();
        if name.is_empty() || n == 0 || port_dofs.is_empty() {
            return Err(CraigBamptonError::Invalid {
                what: "non-empty name, positive DOF count, and at least one port DOF required",
            });
        }
        let sq = n.checked_mul(n).ok_or(CraigBamptonError::Dimension {
            what: "n*n overflow",
        })?;
        if stiffness.len() != sq || mass.len() != sq || damping.len() != sq {
            return Err(CraigBamptonError::Dimension {
                what: "K, M, C must be n*n row-major matrices",
            });
        }
        check_dense_symmetric(&stiffness, n, "K")?;
        check_dense_symmetric(&mass, n, "M")?;
        check_dense_symmetric(&damping, n, "C")?;
        symmetrize_in_place(&mut stiffness, n);
        symmetrize_in_place(&mut mass, n);
        symmetrize_in_place(&mut damping, n);
        if cholesky(&mass, n).is_err() {
            return Err(CraigBamptonError::Factor {
                what: "mass matrix M is not symmetric positive definite",
            });
        }
        let mut is_port = vec![false; n];
        for &dof in &port_dofs {
            if dof >= n {
                return Err(CraigBamptonError::Invalid {
                    what: "port DOF index out of range",
                });
            }
            if is_port[dof] {
                return Err(CraigBamptonError::Invalid {
                    what: "duplicate port DOF index",
                });
            }
            is_port[dof] = true;
        }
        let interior_dofs: Vec<usize> = (0..n).filter(|&d| !is_port[d]).collect();
        if let Some(th) = &thermal {
            th.validate(n)?;
        }
        Ok(Self {
            name,
            n,
            stiffness,
            mass,
            damping,
            port_dofs,
            interior_dofs,
            thermal,
        })
    }

    /// Build an exact consistent Euler--Bernoulli clamped-free beam FE model
    /// (`n_elements` equal elements, clamped at root node `0`, 2 DOFs `[w, theta]`
    /// per free node `1..=n_elements`, so `n = 2 * n_elements`) with Rayleigh
    /// damping `C = alpha_m M + beta_k K`.
    ///
    /// Tip transverse displacement DOF is `n - 2`; tip rotation DOF is `n - 1`.
    ///
    /// # Errors
    /// Refuses non-positive geometry/material parameters, zero elements,
    /// negative Rayleigh damping, or invalid port DOFs.
    #[allow(clippy::too_many_arguments)]
    pub fn from_euler_bernoulli_beam(
        name: impl Into<String>,
        n_elements: usize,
        length_m: f64,
        flexural_rigidity_nm2: f64,
        mass_per_length_kg_m: f64,
        rayleigh_alpha_per_s: f64,
        rayleigh_beta_s: f64,
        port_dofs: Vec<usize>,
        thermal: Option<SolidThermalDilation>,
    ) -> Result<Self, CraigBamptonError> {
        if n_elements == 0
            || !(length_m.is_finite() && length_m > 0.0)
            || !(flexural_rigidity_nm2.is_finite() && flexural_rigidity_nm2 > 0.0)
            || !(mass_per_length_kg_m.is_finite() && mass_per_length_kg_m > 0.0)
            || !(rayleigh_alpha_per_s.is_finite() && rayleigh_alpha_per_s >= 0.0)
            || !(rayleigh_beta_s.is_finite() && rayleigh_beta_s >= 0.0)
        {
            return Err(CraigBamptonError::Invalid {
                what: "positive beam parameters and nonnegative Rayleigh damping required",
            });
        }
        let n = 2 * n_elements;
        let le = length_m / (n_elements as f64);
        let le2 = le * le;
        let le3 = le2 * le;
        let k_scale = flexural_rigidity_nm2 / le3;
        let m_scale = mass_per_length_kg_m * le / 420.0;

        #[rustfmt::skip]
        let ke = [
            [ 12.0,       6.0 * le,  -12.0,       6.0 * le ],
            [  6.0 * le,  4.0 * le2,  -6.0 * le,  2.0 * le2],
            [-12.0,      -6.0 * le,   12.0,      -6.0 * le ],
            [  6.0 * le,  2.0 * le2,  -6.0 * le,  4.0 * le2],
        ];
        #[rustfmt::skip]
        let me = [
            [156.0,       22.0 * le,   54.0,      -13.0 * le ],
            [ 22.0 * le,   4.0 * le2,  13.0 * le,  -3.0 * le2],
            [ 54.0,       13.0 * le,  156.0,      -22.0 * le ],
            [-13.0 * le,  -3.0 * le2, -22.0 * le,   4.0 * le2],
        ];

        let mut k = vec![0.0; n * n];
        let mut m = vec![0.0; n * n];
        for elem in 0..n_elements {
            // Node 0 is clamped (DOFs omitted); node `node >= 1` maps to free DOFs 2*(node-1)..+2.
            let local_to_free: [Option<usize>; 4] = if elem == 0 {
                [None, None, Some(0), Some(1)]
            } else {
                let a = 2 * (elem - 1);
                [Some(a), Some(a + 1), Some(a + 2), Some(a + 3)]
            };
            for r in 0..4 {
                let Some(gr) = local_to_free[r] else {
                    continue;
                };
                for c in 0..4 {
                    let Some(gc) = local_to_free[c] else {
                        continue;
                    };
                    k[gr * n + gc] += k_scale * ke[r][c];
                    m[gr * n + gc] += m_scale * me[r][c];
                }
            }
        }
        // Mirror upper to lower for bitwise symmetry.
        for i in 0..n {
            for j in (i + 1)..n {
                let kv = 0.5 * (k[i * n + j] + k[j * n + i]);
                let mv = 0.5 * (m[i * n + j] + m[j * n + i]);
                k[i * n + j] = kv;
                k[j * n + i] = kv;
                m[i * n + j] = mv;
                m[j * n + i] = mv;
            }
        }
        let c: Vec<f64> = m
            .iter()
            .zip(&k)
            .map(|(&mv, &kv)| rayleigh_alpha_per_s * mv + rayleigh_beta_s * kv)
            .collect();
        Self::new(name, n, k, m, c, port_dofs, thermal)
    }

    /// Build from an assembled [`ShellAssembly`] (using its constrained free-DOF
    /// stiffness, mass, and damping, or zero damping when `assembly.damping` is `None`).
    ///
    /// # Errors
    /// Refuses invalid port DOFs or non-admissible shell operators.
    pub fn from_shell_assembly(
        name: impl Into<String>,
        assembly: &ShellAssembly,
        port_dofs: Vec<usize>,
        thermal: Option<SolidThermalDilation>,
    ) -> Result<Self, CraigBamptonError> {
        let n = assembly.stiffness.dimension();
        let k = assembly.stiffness.values().to_vec();
        let m = assembly.mass.values().to_vec();
        let c = match &assembly.damping {
            Some(d) => d.values().to_vec(),
            None => vec![0.0; n * n],
        };
        Self::new(name, n, k, m, c, port_dofs, thermal)
    }

    /// Part semantic name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Full FE DOF count `n`.
    #[must_use]
    pub const fn full_dim(&self) -> usize {
        self.n
    }

    /// Number of declared port DOFs `n_b`.
    #[must_use]
    pub fn port_dim(&self) -> usize {
        self.port_dofs.len()
    }

    /// Number of interior DOFs `n_i = n - n_b`.
    #[must_use]
    pub fn interior_dim(&self) -> usize {
        self.interior_dofs.len()
    }

    /// Declared port DOF indices in `0..n`.
    #[must_use]
    pub fn port_dofs(&self) -> &[usize] {
        &self.port_dofs
    }

    /// Optional thermal dilation data.
    #[must_use]
    pub fn thermal(&self) -> Option<&SolidThermalDilation> {
        self.thermal.as_ref()
    }

    /// Full stiffness matrix (row-major `n x n`).
    #[must_use]
    pub fn stiffness(&self) -> &[f64] {
        &self.stiffness
    }

    /// Full mass matrix (row-major `n x n`).
    #[must_use]
    pub fn mass(&self) -> &[f64] {
        &self.mass
    }

    /// Full damping matrix (row-major `n x n`).
    #[must_use]
    pub fn damping(&self) -> &[f64] {
        &self.damping
    }

    /// Reduce or materialize this solid part at the requested [`SolidRung`].
    ///
    /// - [`SolidRung::Rigid`]: Craig--Bampton with `k = 0` internal modes (Guyan
    ///   condensation) + exact static thermal port dilation.
    /// - [`SolidRung::Reduced`]: Craig--Bampton with `n_b` constraint modes +
    ///   `fixed_modes` fixed-interface modes (+ optional Rubin residual modes).
    /// - [`SolidRung::FullFe`]: identity basis `T = I` (reordered with ports
    ///   first so port DOFs sit identically at `0..n_b` on every rung!).
    ///
    /// # Errors
    /// Refuses `fixed_modes > interior_dim()`, singular interior stiffness `K_ii`,
    /// or non-SPD reduced mass.
    pub fn build_rung(&self, rung: SolidRung) -> Result<ReducedSolidBlock, CraigBamptonError> {
        let n = self.n;
        let nb = self.port_dofs.len();
        let ni = self.interior_dofs.len();

        // Exact static port thermal dilation per K from full K (if thermal load provided).
        let port_thermal_dilation_per_k = self.compute_port_thermal_dilation_per_k()?;

        match rung {
            SolidRung::FullFe => {
                // Permute basis so `port_dofs` are columns 0..nb and `interior_dofs` are nb..n.
                // That way every rung shares the exact same port map B_r = [I_nb; 0]!
                let mut basis = vec![0.0; n * n];
                for (col, &dof) in self.port_dofs.iter().enumerate() {
                    basis[dof * n + col] = 1.0;
                }
                for (offset, &dof) in self.interior_dofs.iter().enumerate() {
                    basis[dof * n + (nb + offset)] = 1.0;
                }
                let k_r = congruent_project(&self.stiffness, n, &basis, n);
                let m_r = congruent_project(&self.mass, n, &basis, n);
                let c_r = congruent_project(&self.damping, n, &basis, n);
                let symplectic_scale = compute_symplectic_scale(&k_r, &m_r, n)?;
                Ok(ReducedSolidBlock {
                    part_name: self.name.clone(),
                    rung,
                    full_dim: n,
                    reduced_dim: n,
                    port_dim: nb,
                    port_dofs: self.port_dofs.clone(),
                    basis,
                    stiffness: k_r,
                    mass: m_r,
                    damping: c_r,
                    symplectic_scale,
                    fixed_interface_frequencies_hz: Vec::new(),
                    residual_flexibility_matrix: vec![0.0; nb * nb],
                    residual_flexibility_ratio: 0.0,
                    rubin_modes_added: 0,
                    thermal: self.thermal.clone(),
                    port_thermal_dilation_per_k,
                })
            }
            SolidRung::Rigid => self.build_craig_bampton(SolidRung::Rigid, 0, false, port_thermal_dilation_per_k),
            SolidRung::Reduced {
                fixed_modes,
                residual_flexibility,
            } => {
                if fixed_modes > ni {
                    return Err(CraigBamptonError::Invalid {
                        what: "requested fixed_modes exceeds interior DOF count",
                    });
                }
                self.build_craig_bampton(rung, fixed_modes, residual_flexibility, port_thermal_dilation_per_k)
            }
        }
    }

    fn compute_port_thermal_dilation_per_k(&self) -> Result<Vec<f64>, CraigBamptonError> {
        let nb = self.port_dofs.len();
        let Some(th) = &self.thermal else {
            return Ok(vec![0.0; nb]);
        };
        let Some(load) = &th.thermal_load_per_k else {
            return Ok(vec![0.0; nb]);
        };
        let factor = lu(&self.stiffness, self.n).map_err(|_| CraigBamptonError::Factor {
            what: "full stiffness K is singular for static thermal dilation solve",
        })?;
        let mut u_th = load.clone();
        factor.solve(&mut u_th);
        if u_th.iter().any(|v| !v.is_finite()) {
            return Err(CraigBamptonError::NonFinite {
                what: "static thermal dilation solution",
            });
        }
        Ok(self.port_dofs.iter().map(|&dof| u_th[dof]).collect())
    }

    #[allow(clippy::too_many_lines)]
    fn build_craig_bampton(
        &self,
        rung: SolidRung,
        fixed_modes: usize,
        add_rubin: bool,
        port_thermal_dilation_per_k: Vec<f64>,
    ) -> Result<ReducedSolidBlock, CraigBamptonError> {
        let n = self.n;
        let nb = self.port_dofs.len();
        let ni = self.interior_dofs.len();

        // Degenerate case: all DOFs are port DOFs (`ni == 0`).
        if ni == 0 {
            let mut basis = vec![0.0; n * nb];
            for (col, &dof) in self.port_dofs.iter().enumerate() {
                basis[dof * nb + col] = 1.0;
            }
            let k_r = congruent_project(&self.stiffness, n, &basis, nb);
            let m_r = congruent_project(&self.mass, n, &basis, nb);
            let c_r = congruent_project(&self.damping, n, &basis, nb);
            let symplectic_scale = compute_symplectic_scale(&k_r, &m_r, nb)?;
            return Ok(ReducedSolidBlock {
                part_name: self.name.clone(),
                rung,
                full_dim: n,
                reduced_dim: nb,
                port_dim: nb,
                port_dofs: self.port_dofs.clone(),
                basis,
                stiffness: k_r,
                mass: m_r,
                damping: c_r,
                symplectic_scale,
                fixed_interface_frequencies_hz: Vec::new(),
                residual_flexibility_matrix: vec![0.0; nb * nb],
                residual_flexibility_ratio: 0.0,
                rubin_modes_added: 0,
                thermal: self.thermal.clone(),
                port_thermal_dilation_per_k,
            });
        }

        // Extract interior sub-blocks K_ii, M_ii, K_ib, M_ib.
        let k_ii = extract_submatrix(&self.stiffness, n, &self.interior_dofs, &self.interior_dofs);
        let m_ii = extract_submatrix(&self.mass, n, &self.interior_dofs, &self.interior_dofs);
        let k_ib = extract_submatrix(&self.stiffness, n, &self.interior_dofs, &self.port_dofs);
        let m_ib = extract_submatrix(&self.mass, n, &self.interior_dofs, &self.port_dofs);

        // Factor K_ii using sparse multifrontal LDL^T for static constraint modes
        // Psi_c = -K_ii^{-1} K_ib and residual flexibility G_res = K_ii^{-1} - G_ret.
        let k_ii_csr = dense_to_csr(ni, ni, &k_ii);
        let sym_k_ii = SymbolicLdlt::analyze(&k_ii_csr, DirectOrdering::Amd)?;
        let fac_k_ii = sym_k_ii.factor(&k_ii_csr, &LdltOptions::default())?;
        if fac_k_ii.inertia().negative > 0 || fac_k_ii.inertia().positive < ni {
            return Err(CraigBamptonError::Factor {
                what: "interior stiffness K_ii is indefinite or singular",
            });
        }

        // Static constraint modes Psi_c (ni x nb, row-major).
        let mut psi_c = vec![0.0; ni * nb];
        for col in 0..nb {
            let rhs: Vec<f64> = (0..ni).map(|row| -k_ib[row * nb + col]).collect();
            let sol = fac_k_ii.solve(&rhs);
            if sol.iter().any(|v| !v.is_finite()) {
                return Err(CraigBamptonError::NonFinite {
                    what: "constraint mode Psi_c",
                });
            }
            for row in 0..ni {
                psi_c[row * nb + col] = sol[row];
            }
        }

        // Solve interior generalized eigenproblem K_ii phi = lambda M_ii phi
        // only when fixed-interface modes are requested (`Rigid` skips the O(ni^3) solve).
        let mut fixed_freqs_hz = Vec::with_capacity(fixed_modes);
        let mut fixed_lambdas = Vec::with_capacity(fixed_modes);
        let mut phi_i: Vec<Vec<f64>> = Vec::with_capacity(fixed_modes);
        if fixed_modes > 0 {
            let pairs = eigh_gen_dense(&k_ii, &m_ii, ni)?;
            for pair in pairs.iter().take(fixed_modes) {
                if !(pair.lambda.is_finite() && pair.lambda > 0.0) {
                    return Err(CraigBamptonError::Factor {
                        what: "interior eigenproblem yielded non-positive fixed-interface eigenvalue",
                    });
                }
                fixed_freqs_hz.push(pair.lambda.sqrt() / TAU);
                fixed_lambdas.push(pair.lambda);
                phi_i.push(pair.phi.clone());
            }
        }

        // Inertial coupling matrix L_ib = M_ib + M_ii Psi_c (ni x nb).
        let mut l_ib = vec![0.0; ni * nb];
        for row in 0..ni {
            for col in 0..nb {
                let mut acc = m_ib[row * nb + col];
                for p in 0..ni {
                    acc += m_ii[row * ni + p] * psi_c[p * nb + col];
                }
                l_ib[row * nb + col] = acc;
            }
        }

        // Exact residual attachment vectors:
        // Psi_res[:, col] = G_res * L_ib[:, col]
        //                 = K_ii^{-1} L_ib[:, col] - sum_{j=0..k} (phi_j^T L_ib[:, col] / lambda_j) phi_j.
        let mut psi_res_cols: Vec<Vec<f64>> = Vec::with_capacity(nb);
        let mut total_dyn_flex_trace = 0.0_f64;
        let mut residual_flex_mat = vec![0.0; nb * nb];

        let mut kinv_l_cols: Vec<Vec<f64>> = Vec::with_capacity(nb);
        for col in 0..nb {
            let l_col: Vec<f64> = (0..ni).map(|row| l_ib[row * nb + col]).collect();
            let kinv_l = fac_k_ii.solve(&l_col);
            total_dyn_flex_trace += dot(&l_col, &kinv_l).max(0.0);
            let mut res_col = kinv_l.clone();
            for (j, phi) in phi_i.iter().enumerate() {
                let lam = fixed_lambdas[j];
                let coeff = dot(phi, &l_col) / lam;
                for row in 0..ni {
                    res_col[row] -= coeff * phi[row];
                }
            }
            kinv_l_cols.push(kinv_l);
            psi_res_cols.push(res_col);
        }
        // Port-projected residual dynamic flexibility R_res = L_ib^T G_res L_ib (nb x nb).
        for a in 0..nb {
            let l_a: Vec<f64> = (0..ni).map(|row| l_ib[row * nb + a]).collect();
            for b in a..nb {
                let val = dot(&l_a, &psi_res_cols[b]);
                residual_flex_mat[a * nb + b] = val;
                residual_flex_mat[b * nb + a] = val;
            }
        }
        let residual_trace: f64 = (0..nb)
            .map(|a| residual_flex_mat[a * nb + a].max(0.0))
            .sum();
        let residual_flexibility_ratio = if total_dyn_flex_trace > 0.0 {
            (residual_trace / total_dyn_flex_trace).clamp(0.0, 1.0)
        } else {
            0.0
        };

        // Optional Rubin residual-flexibility augmentation: M_ii-orthonormalize
        // non-negligible residual attachment vectors against phi_i and each other.
        let mut rubin_cols: Vec<Vec<f64>> = Vec::new();
        if add_rubin && fixed_modes < ni {
            for (col_idx, raw_col) in psi_res_cols.iter().enumerate() {
                let raw_norm = m_norm(&m_ii, ni, raw_col);
                let ref_norm = m_norm(&m_ii, ni, &kinv_l_cols[col_idx]).max(1.0e-30);
                if raw_norm <= RUBIN_ORTH_TOL * ref_norm {
                    continue;
                }
                let mut v = raw_col.clone();
                // Two-pass Modified Gram-Schmidt in the M_ii inner product for numerical stability.
                for _ in 0..2 {
                    for phi in &phi_i {
                        let proj = m_dot(&m_ii, ni, phi, &v);
                        for i in 0..ni {
                            v[i] -= proj * phi[i];
                        }
                    }
                    for prev in &rubin_cols {
                        let proj = m_dot(&m_ii, ni, prev, &v);
                        for i in 0..ni {
                            v[i] -= proj * prev[i];
                        }
                    }
                }
                let v_norm = m_norm(&m_ii, ni, &v);
                if v_norm > RUBIN_ORTH_TOL * ref_norm && v_norm.is_finite() {
                    for entry in &mut v {
                        *entry /= v_norm;
                    }
                    rubin_cols.push(v);
                }
            }
        }
        let rubin_modes_added = rubin_cols.len();

        // Assemble full transformation basis T (n x r), r = nb + fixed_modes + rubin_modes_added.
        let r = nb + fixed_modes + rubin_modes_added;
        let mut basis = vec![0.0; n * r];
        // Boundary rows: [I_nb, 0, 0]
        for (col, &dof) in self.port_dofs.iter().enumerate() {
            basis[dof * r + col] = 1.0;
        }
        // Interior rows: [Psi_c, Phi_i, Phi_rubin]
        for (i_idx, &dof) in self.interior_dofs.iter().enumerate() {
            for col in 0..nb {
                basis[dof * r + col] = psi_c[i_idx * nb + col];
            }
            for (j, phi) in phi_i.iter().enumerate() {
                basis[dof * r + (nb + j)] = phi[i_idx];
            }
            for (j, rv) in rubin_cols.iter().enumerate() {
                basis[dof * r + (nb + fixed_modes + j)] = rv[i_idx];
            }
        }

        // Congruent Galerkin projection: guarantees M_r SPD, K_r PSD, C_r PSD.
        let k_r = congruent_project(&self.stiffness, n, &basis, r);
        let m_r = congruent_project(&self.mass, n, &basis, r);
        let c_r = congruent_project(&self.damping, n, &basis, r);
        let symplectic_scale = compute_symplectic_scale(&k_r, &m_r, r)?;

        Ok(ReducedSolidBlock {
            part_name: self.name.clone(),
            rung,
            full_dim: n,
            reduced_dim: r,
            port_dim: nb,
            port_dofs: self.port_dofs.clone(),
            basis,
            stiffness: k_r,
            mass: m_r,
            damping: c_r,
            symplectic_scale,
            fixed_interface_frequencies_hz: fixed_freqs_hz,
            residual_flexibility_matrix: residual_flex_mat,
            residual_flexibility_ratio,
            rubin_modes_added,
            thermal: self.thermal.clone(),
            port_thermal_dilation_per_k,
        })
    }
}

/// Realized solid part at one [`SolidRung`] (`Rigid`, `Reduced`, or `FullFe`).
///
/// Coordinates `0..port_dim` are ALWAYS the physical port displacements, so
/// every rung shares the exact same port interface and converts into a
/// structurally passive [`SparsePortHamiltonian`].
#[derive(Debug, Clone)]
pub struct ReducedSolidBlock {
    part_name: String,
    rung: SolidRung,
    full_dim: usize,
    reduced_dim: usize,
    port_dim: usize,
    port_dofs: Vec<usize>,
    /// Row-major `full_dim x reduced_dim` basis `T` mapping `u_full = T q_r`.
    basis: Vec<f64>,
    /// Row-major `reduced_dim x reduced_dim` symmetric PSD stiffness `K_r`.
    stiffness: Vec<f64>,
    /// Row-major `reduced_dim x reduced_dim` symmetric SPD mass `M_r`.
    mass: Vec<f64>,
    /// Row-major `reduced_dim x reduced_dim` symmetric PSD damping `C_r`.
    damping: Vec<f64>,
    /// Positive symplectic coordinate scales `s_i` balancing `K_r` and `M_r^{-1}`
    /// in the PHS realization without altering port variables or energy.
    symplectic_scale: Vec<f64>,
    /// Retained fixed-interface natural frequencies [Hz].
    fixed_interface_frequencies_hz: Vec<f64>,
    /// Port-projected residual dynamic flexibility `L_ib^T G_res L_ib` (`nb x nb`).
    residual_flexibility_matrix: Vec<f64>,
    /// Trace fraction `tr(L_ib^T G_res L_ib) / tr(L_ib^T K_ii^{-1} L_ib)` in `[0, 1]`.
    residual_flexibility_ratio: f64,
    /// Number of M-orthonormal Rubin residual modes appended to the basis.
    rubin_modes_added: usize,
    /// Optional thermal dilation metadata.
    thermal: Option<SolidThermalDilation>,
    /// Exact static port displacement per Kelvin `[u_th(port)] / dT`.
    port_thermal_dilation_per_k: Vec<f64>,
}

impl ReducedSolidBlock {
    /// Source part name.
    #[must_use]
    pub fn part_name(&self) -> &str {
        &self.part_name
    }

    /// Fidelity rung this block represents.
    #[must_use]
    pub const fn rung(&self) -> SolidRung {
        self.rung
    }

    /// Full FE DOF count `n`.
    #[must_use]
    pub const fn full_dim(&self) -> usize {
        self.full_dim
    }

    /// Reduced generalized coordinate count `r` (PHS state dimension is `2 * r`).
    #[must_use]
    pub const fn reduced_dim(&self) -> usize {
        self.reduced_dim
    }

    /// Number of external port DOFs `n_b`.
    #[must_use]
    pub const fn port_dim(&self) -> usize {
        self.port_dim
    }

    /// Declared full-space port DOF indices.
    #[must_use]
    pub fn port_dofs(&self) -> &[usize] {
        &self.port_dofs
    }

    /// Basis matrix `T` (row-major `full_dim x reduced_dim`).
    #[must_use]
    pub fn basis(&self) -> &[f64] {
        &self.basis
    }

    /// Reduced stiffness matrix `K_r` (`r x r`).
    #[must_use]
    pub fn stiffness(&self) -> &[f64] {
        &self.stiffness
    }

    /// Reduced mass matrix `M_r` (`r x r`).
    #[must_use]
    pub fn mass(&self) -> &[f64] {
        &self.mass
    }

    /// Reduced damping matrix `C_r` (`r x r`).
    #[must_use]
    pub fn damping(&self) -> &[f64] {
        &self.damping
    }

    /// Retained fixed-interface natural frequencies [Hz].
    #[must_use]
    pub fn fixed_interface_frequencies_hz(&self) -> &[f64] {
        &self.fixed_interface_frequencies_hz
    }

    /// Port-projected residual dynamic flexibility matrix `L_ib^T G_res L_ib` (`nb x nb`).
    #[must_use]
    pub fn residual_flexibility_matrix(&self) -> &[f64] {
        &self.residual_flexibility_matrix
    }

    /// Dimensionless fraction of dynamic inertial-flexibility trace omitted by
    /// fixed-interface truncation (monotonically drops to 0 as modes are added).
    #[must_use]
    pub const fn residual_flexibility_ratio(&self) -> f64 {
        self.residual_flexibility_ratio
    }

    /// Count of M-orthonormal Rubin residual modes added beyond fixed-interface modes.
    #[must_use]
    pub const fn rubin_modes_added(&self) -> usize {
        self.rubin_modes_added
    }

    /// Static thermal dilation displacement at each port DOF at `temperature_k` [K].
    #[must_use]
    pub fn port_thermal_displacement(&self, temperature_k: f64) -> Vec<f64> {
        let Some(th) = &self.thermal else {
            return vec![0.0; self.port_dim];
        };
        let dt = temperature_k - th.reference_temperature_k;
        self.port_thermal_dilation_per_k
            .iter()
            .map(|&per_k| per_k * dt)
            .collect()
    }

    /// Linear thermal dilation `alpha * (T - T_ref) * L` [m], or `0.0` when no
    /// thermal metadata is attached.
    #[must_use]
    pub fn linear_thermal_dilation_m(&self, temperature_k: f64) -> f64 {
        self.thermal
            .as_ref()
            .map_or(0.0, |th| th.linear_dilation_m(temperature_k))
    }

    /// Lowest natural frequency `f_1` [Hz] of this reduced block `(K_r, M_r)`.
    ///
    /// # Errors
    /// Refuses if the generalized eigenproblem fails or yields no positive frequency.
    pub fn fundamental_frequency_hz(&self) -> Result<f64, CraigBamptonError> {
        let pairs = eigh_gen_dense(&self.stiffness, &self.mass, self.reduced_dim)?;
        let max_lambda = pairs
            .iter()
            .filter(|p| p.lambda.is_finite())
            .map(|p| p.lambda)
            .fold(0.0_f64, f64::max);
        let floor = (1.0e-12 * max_lambda).max(0.0);
        let first = pairs
            .iter()
            .find(|p| p.lambda.is_finite() && p.lambda > floor)
            .ok_or(CraigBamptonError::Factor {
                what: "block has no positive natural frequency",
            })?;
        Ok(first.lambda.sqrt() / TAU)
    }

    /// Exact static port compliance matrix `H(0) = B^T K_r^{-1} B` (`nb x nb`).
    ///
    /// # Errors
    /// Refuses if `K_r` is singular.
    pub fn static_port_compliance(&self) -> Result<Vec<f64>, CraigBamptonError> {
        let r = self.reduced_dim;
        let nb = self.port_dim;
        let factor = lu(&self.stiffness, r).map_err(|_| CraigBamptonError::Factor {
            what: "reduced stiffness K_r is singular for static compliance",
        })?;
        let mut comp = vec![0.0; nb * nb];
        let mut rhs = vec![0.0; r];
        for col in 0..nb {
            rhs.fill(0.0);
            rhs[col] = 1.0;
            factor.solve(&mut rhs);
            for row in 0..nb {
                comp[row * nb + col] = rhs[row];
            }
        }
        Ok(comp)
    }

    /// Exact complex port mobility matrix `Y(omega) = i * omega * B^T (K_r - omega^2 M_r + i omega C_r)^{-1} B`
    /// (`nb x nb`, row-major) at frequency `freq_hz` [Hz].
    ///
    /// # Errors
    /// Refuses negative/non-finite frequency or singular dynamic stiffness at `freq_hz`.
    pub fn port_mobility_at(&self, freq_hz: f64) -> Result<Vec<C64>, CraigBamptonError> {
        if !(freq_hz.is_finite() && freq_hz >= 0.0) {
            return Err(CraigBamptonError::Invalid {
                what: "nonnegative finite frequency required",
            });
        }
        let r = self.reduced_dim;
        let nb = self.port_dim;
        if freq_hz == 0.0 {
            return Ok(vec![C64::ZERO; nb * nb]);
        }
        let omega = TAU * freq_hz;
        let omega2 = omega * omega;
        // Real-equivalent 2r x 2r system: [A, -B; B, A] [re; im] = [rhs; 0]
        // where A = K_r - omega^2 M_r, B = omega C_r.
        let dim2 = 2 * r;
        let mut sys = vec![0.0; dim2 * dim2];
        for i in 0..r {
            for j in 0..r {
                let a = self.stiffness[i * r + j] - omega2 * self.mass[i * r + j];
                let b = omega * self.damping[i * r + j];
                sys[i * dim2 + j] = a;
                sys[i * dim2 + (r + j)] = -b;
                sys[(r + i) * dim2 + j] = b;
                sys[(r + i) * dim2 + (r + j)] = a;
            }
        }
        let factor = lu(&sys, dim2).map_err(|_| CraigBamptonError::Factor {
            what: "dynamic stiffness matrix is singular at probe frequency",
        })?;
        let mut mob = vec![C64::ZERO; nb * nb];
        let mut rhs = vec![0.0; dim2];
        for col in 0..nb {
            rhs.fill(0.0);
            rhs[col] = 1.0;
            factor.solve(&mut rhs);
            for row in 0..nb {
                // Receptance H = re + i im -> Mobility Y = i * omega * H = -omega*im + i*(omega*re).
                let re = rhs[row];
                let im = rhs[r + row];
                if !re.is_finite() || !im.is_finite() {
                    return Err(CraigBamptonError::NonFinite {
                        what: "port mobility entry",
                    });
                }
                mob[row * nb + col] = C64::new(-omega * im, omega * re);
            }
        }
        Ok(mob)
    }

    /// Lower this rung into a structurally passive [`SparsePortHamiltonian`]
    /// (`state_dim = 2 * reduced_dim`, `port_dim = self.port_dim`) using exact
    /// symplectic scaling so `K_hat` and `M_hat^{-1}` are well-conditioned while
    /// keeping physical port forces, port velocities, energy, and dissipation exact.
    ///
    /// # Errors
    /// Refuses if `M_r` fails Cholesky inversion or PHS structural admission fails.
    pub fn to_sparse_phs(&self) -> Result<SparsePortHamiltonian, CraigBamptonError> {
        let r = self.reduced_dim;
        let nb = self.port_dim;
        let n2 = 2 * r;
        let m_inv = invert_spd(&self.mass, r)?;

        let mut j_coo = Coo::new(n2, n2);
        let mut r_coo = Coo::new(n2, n2);
        let mut q_coo = Coo::new(n2, n2);
        let mut g_coo = Coo::new(n2, nb);

        // J = [0, I_r; -I_r, 0]
        for i in 0..r {
            j_coo.push(i, r + i, 1.0);
            j_coo.push(r + i, i, -1.0);
        }

        // Q = block_diag(S^{-1} K_r S^{-1}, S M_r^{-1} S)
        // R = block_diag(0, S^{-1} C_r S^{-1})
        for i in 0..r {
            let si = self.symplectic_scale[i];
            for j in 0..r {
                let sj = self.symplectic_scale[j];
                let kh = self.stiffness[i * r + j] / (si * sj);
                if kh != 0.0 {
                    q_coo.push(i, j, kh);
                }
                let mih = m_inv[i * r + j] * (si * sj);
                if mih != 0.0 {
                    q_coo.push(r + i, r + j, mih);
                }
                let ch = self.damping[i * r + j] / (si * sj);
                if ch != 0.0 {
                    r_coo.push(r + i, r + j, ch);
                }
            }
        }

        // G = [0; S^{-1} B_r], where B_r = [I_nb; 0].
        for col in 0..nb {
            g_coo.push(r + col, col, 1.0 / self.symplectic_scale[col]);
        }

        Ok(SparsePortHamiltonian::new(
            j_coo.assemble(),
            r_coo.assemble(),
            q_coo.assemble(),
            g_coo.assemble(),
        )?)
    }

    /// Encode physical reduced generalized displacement `q` and velocity `v`
    /// (both length `reduced_dim`) into the canonical PHS state `x_hat` (length `2 * reduced_dim`).
    ///
    /// # Errors
    /// Refuses wrong vector lengths or non-finite entries.
    pub fn encode_phs_state(&self, q: &[f64], v: &[f64]) -> Result<Vec<f64>, CraigBamptonError> {
        let r = self.reduced_dim;
        if q.len() != r || v.len() != r {
            return Err(CraigBamptonError::Dimension {
                what: "q and v must have length reduced_dim",
            });
        }
        if q.iter().chain(v).any(|x| !x.is_finite()) {
            return Err(CraigBamptonError::NonFinite {
                what: "physical (q, v)",
            });
        }
        let mv = mat_vec(&self.mass, r, r, v);
        let mut x_hat = vec![0.0; 2 * r];
        for i in 0..r {
            x_hat[i] = self.symplectic_scale[i] * q[i];
            x_hat[r + i] = mv[i] / self.symplectic_scale[i];
        }
        if x_hat.iter().any(|x| !x.is_finite()) {
            return Err(CraigBamptonError::NonFinite {
                what: "encoded PHS state",
            });
        }
        Ok(x_hat)
    }

    /// Decode canonical PHS state `x_hat` (length `2 * reduced_dim`) back to
    /// physical reduced generalized `(q, v)`.
    ///
    /// # Errors
    /// Refuses wrong length, non-finite entries, or failed mass solve.
    pub fn decode_phs_state(
        &self,
        x_hat: &[f64],
    ) -> Result<(Vec<f64>, Vec<f64>), CraigBamptonError> {
        let r = self.reduced_dim;
        if x_hat.len() != 2 * r {
            return Err(CraigBamptonError::Dimension {
                what: "PHS state length must equal 2 * reduced_dim",
            });
        }
        if x_hat.iter().any(|x| !x.is_finite()) {
            return Err(CraigBamptonError::NonFinite {
                what: "PHS state",
            });
        }
        let mut q = vec![0.0; r];
        let mut p = vec![0.0; r];
        for i in 0..r {
            q[i] = x_hat[i] / self.symplectic_scale[i];
            p[i] = x_hat[r + i] * self.symplectic_scale[i];
        }
        let chol = cholesky(&self.mass, r).map_err(|_| CraigBamptonError::Factor {
            what: "reduced mass M_r failed Cholesky in decode_phs_state",
        })?;
        let mut v = p;
        chol.solve(&mut v);
        if q.iter().chain(&v).any(|x| !x.is_finite()) {
            return Err(CraigBamptonError::NonFinite {
                what: "decoded physical (q, v)",
            });
        }
        Ok((q, v))
    }

    /// Total physical mechanical energy `1/2 q^T K_r q + 1/2 v^T M_r v` [J] from
    /// a canonical PHS state `x_hat`.
    ///
    /// # Errors
    /// Propagates [`Self::decode_phs_state`] refusals.
    pub fn mechanical_energy_j(&self, x_hat: &[f64]) -> Result<(f64, f64), CraigBamptonError> {
        let (q, v) = self.decode_phs_state(x_hat)?;
        let r = self.reduced_dim;
        let kq = mat_vec(&self.stiffness, r, r, &q);
        let mv = mat_vec(&self.mass, r, r, &v);
        Ok((0.5 * dot(&q, &kq), 0.5 * dot(&v, &mv)))
    }

    /// Expand reduced `(q, v)` to full-space physical `(u_full, v_full)` via `T`.
    ///
    /// # Errors
    /// Refuses wrong lengths.
    pub fn expand_to_full(
        &self,
        q: &[f64],
        v: &[f64],
    ) -> Result<(Vec<f64>, Vec<f64>), CraigBamptonError> {
        if q.len() != self.reduced_dim || v.len() != self.reduced_dim {
            return Err(CraigBamptonError::Dimension {
                what: "reduced vector length mismatch",
            });
        }
        if q.iter().chain(v).any(|x| !x.is_finite()) {
            return Err(CraigBamptonError::NonFinite {
                what: "reduced (q, v) in expand_to_full",
            });
        }
        let u_full = mat_vec(&self.basis, self.full_dim, self.reduced_dim, q);
        let v_full = mat_vec(&self.basis, self.full_dim, self.reduced_dim, v);
        Ok((u_full, v_full))
    }
}

/// Complete energy accounting of switching a solid part's state from one rung
/// to another.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HandoverReceipt {
    /// Potential energy before handover [J].
    pub potential_before_j: f64,
    /// Kinetic energy before handover [J].
    pub kinetic_before_j: f64,
    /// Potential energy on the target rung after handover [J].
    pub potential_after_j: f64,
    /// Kinetic energy on the target rung after handover [J].
    pub kinetic_after_j: f64,
    /// Exact potential energy in the `K`-orthogonal complement omitted on restriction [J] (`>= 0`).
    pub omitted_potential_j: f64,
    /// Exact kinetic energy in the `M`-orthogonal complement omitted on restriction [J] (`>= 0`).
    pub omitted_kinetic_j: f64,
    /// First-law handover closure defect `(E_after + E_omitted) - E_before` [J].
    pub energy_defect_j: f64,
}

impl HandoverReceipt {
    /// Total mechanical energy before handover [J].
    #[must_use]
    pub fn energy_before_j(&self) -> f64 {
        self.potential_before_j + self.kinetic_before_j
    }

    /// Total mechanical energy retained on the target rung [J].
    #[must_use]
    pub fn energy_after_j(&self) -> f64 {
        self.potential_after_j + self.kinetic_after_j
    }

    /// Total energy omitted by projecting onto a coarser subspace [J].
    #[must_use]
    pub fn omitted_energy_j(&self) -> f64 {
        self.omitted_potential_j + self.omitted_kinetic_j
    }
}

/// Transfer a canonical PHS state between any two rungs of the SAME [`SolidPartModel`].
///
/// - **Prolongation (coarser -> finer, e.g. `Rigid -> Reduced -> FullFe`)**:
///   Because subspaces are nested, `u_to == u_from` and `v_to == v_from` identically,
///   so `omitted_potential_j == 0`, `omitted_kinetic_j == 0`, and mechanical energy
///   is conserved to machine precision!
/// - **Restriction (finer -> coarser)**:
///   Uses exact `K`-orthogonal projection for displacements (`K_to q_to = T_to^T K_full u`,
///   falling back to `M`-orthogonal projection if `K_to` is singular) and exact
///   `M`-orthogonal projection for velocities (`M_to v_to = T_to^T M_full v`).
///   By Pythagoras in the energy inner products, `E_after <= E_before` and
///   `E_after + E_omitted == E_before` identically, with `E_omitted >= 0` ready to
///   book to the dissipation/handover ledger!
///
/// # Errors
/// Refuses mismatched source/target solid dimensions or singular mass/projection solves.
pub fn handover_state(
    model: &SolidPartModel,
    from: &ReducedSolidBlock,
    to: &ReducedSolidBlock,
    state_from: &[f64],
) -> Result<(Vec<f64>, HandoverReceipt), CraigBamptonError> {
    if from.full_dim != model.n
        || to.full_dim != model.n
        || from.part_name != model.name
        || to.part_name != model.name
        || from.port_dofs != model.port_dofs
        || to.port_dofs != model.port_dofs
    {
        return Err(CraigBamptonError::Dimension {
            what: "handover source and target rungs must belong to the same solid part",
        });
    }
    let (q_from, v_from) = from.decode_phs_state(state_from)?;
    let (e_pot_before, e_kin_before) = from.mechanical_energy_j(state_from)?;
    let (u_full, v_full) = from.expand_to_full(&q_from, &v_from)?;

    let n = model.n;
    let r_to = to.reduced_dim;

    // Velocity projection: exact M-orthogonal projection `M_to v_to = T_to^T M_full v_full`.
    let m_v_full = mat_vec(&model.mass, n, n, &v_full);
    let mut v_to = mat_t_vec(&to.basis, n, r_to, &m_v_full);
    let chol_m_to = cholesky(&to.mass, r_to).map_err(|_| CraigBamptonError::Factor {
        what: "target reduced mass M_to failed Cholesky during handover",
    })?;
    chol_m_to.solve(&mut v_to);

    // Displacement projection: exact K-orthogonal projection `K_to q_to = T_to^T K_full u_full`
    // (or M-orthogonal fallback if K_to has rigid-body zero modes).
    let q_to = if let Ok(fac_k_to) = lu(&to.stiffness, r_to) {
        let k_u_full = mat_vec(&model.stiffness, n, n, &u_full);
        let mut rhs_q = mat_t_vec(&to.basis, n, r_to, &k_u_full);
        fac_k_to.solve(&mut rhs_q);
        rhs_q
    } else {
        let m_u_full = mat_vec(&model.mass, n, n, &u_full);
        let mut rhs_q = mat_t_vec(&to.basis, n, r_to, &m_u_full);
        chol_m_to.solve(&mut rhs_q);
        rhs_q
    };

    let state_to = to.encode_phs_state(&q_to, &v_to)?;
    let (e_pot_after, e_kin_after) = to.mechanical_energy_j(&state_to)?;

    // Exact residual fields `du = u_full - T_to q_to`, `dv = v_full - T_to v_to`.
    let (u_after, v_after) = to.expand_to_full(&q_to, &v_to)?;
    let du: Vec<f64> = u_full.iter().zip(&u_after).map(|(a, b)| a - b).collect();
    let dv: Vec<f64> = v_full.iter().zip(&v_after).map(|(a, b)| a - b).collect();
    let k_du = mat_vec(&model.stiffness, n, n, &du);
    let m_dv = mat_vec(&model.mass, n, n, &dv);
    let omitted_potential_j = (0.5 * dot(&du, &k_du)).max(0.0);
    let omitted_kinetic_j = (0.5 * dot(&dv, &m_dv)).max(0.0);
    let energy_defect_j =
        (e_pot_after + e_kin_after + omitted_potential_j + omitted_kinetic_j)
            - (e_pot_before + e_kin_before);

    Ok((
        state_to,
        HandoverReceipt {
            potential_before_j: e_pot_before,
            kinetic_before_j: e_kin_before,
            potential_after_j: e_pot_after,
            kinetic_after_j: e_kin_after,
            omitted_potential_j,
            omitted_kinetic_j,
            energy_defect_j,
        },
    ))
}

/// Frequency band over which port mobility discrepancy is measured.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProbeBand {
    /// Lower band edge [Hz] (`> 0`).
    pub f_min_hz: f64,
    /// Upper band edge [Hz] (`>= f_min_hz`).
    pub f_max_hz: f64,
    /// Number of deterministic evenly spaced frequency probes (`>= 2`).
    pub samples: usize,
}

impl ProbeBand {
    /// Validate probe band parameters.
    ///
    /// # Errors
    /// Refuses invalid endpoints or fewer than 2 samples.
    pub fn validate(&self) -> Result<(), CraigBamptonError> {
        if !(self.f_min_hz.is_finite() && self.f_min_hz > 0.0)
            || !(self.f_max_hz.is_finite() && self.f_max_hz >= self.f_min_hz)
            || self.samples < 2
        {
            return Err(CraigBamptonError::Invalid {
                what: "probe band requires 0 < f_min_hz <= f_max_hz and samples >= 2",
            });
        }
        Ok(())
    }

    /// Deterministic probe frequency at sample index `idx` in `0..samples`.
    #[must_use]
    pub fn frequency_at(&self, idx: usize) -> f64 {
        let frac = (idx as f64) / ((self.samples - 1) as f64);
        self.f_min_hz + frac * (self.f_max_hz - self.f_min_hz)
    }
}

/// Measured discrepancy between a coarser rung and a finer reference rung,
/// treated as an explicit model-form error term.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelFormDiscrepancy {
    /// Coarser rung being evaluated.
    pub coarse_rung: SolidRung,
    /// Finer rung used as comparison reference.
    pub fine_rung: SolidRung,
    /// Probe frequency band [Hz].
    pub band: ProbeBand,
    /// Maximum relative Frobenius port-mobility error across the band.
    pub max_relative_mobility_error: f64,
    /// Root-mean-square relative Frobenius port-mobility error across the band.
    pub rms_relative_mobility_error: f64,
    /// Probe frequency where the worst mobility discrepancy occurred [Hz].
    pub worst_frequency_hz: f64,
    /// Relative Frobenius error of static port compliance `H(0)` (0 for Craig--Bampton).
    pub static_compliance_rel_error: f64,
    /// Relative error of the fundamental natural frequency `|f1_coarse - f1_fine| / f1_fine`.
    pub fundamental_frequency_rel_error: f64,
    /// Dimensionless residual dynamic flexibility ratio of the coarse rung.
    pub residual_flexibility_ratio: f64,
}

/// Measure port-mobility, static-compliance, and fundamental-frequency
/// discrepancy between two rungs of the same solid part over `band`.
///
/// # Errors
/// Refuses invalid band, mismatched port dimensions, or failed linear solves.
pub fn measure_rung_discrepancy(
    coarse: &ReducedSolidBlock,
    fine: &ReducedSolidBlock,
    band: ProbeBand,
) -> Result<ModelFormDiscrepancy, CraigBamptonError> {
    band.validate()?;
    if coarse.port_dim != fine.port_dim {
        return Err(CraigBamptonError::Dimension {
            what: "compared rungs must expose the same port dimension",
        });
    }

    let mut max_rel = 0.0_f64;
    let mut worst_freq = band.f_min_hz;
    let mut sum_sq = 0.0_f64;
    for s in 0..band.samples {
        let freq = band.frequency_at(s);
        let y_c = coarse.port_mobility_at(freq)?;
        let y_f = fine.port_mobility_at(freq)?;
        let mut diff_sq = 0.0;
        let mut ref_sq = 0.0;
        for (a, b) in y_c.iter().zip(&y_f) {
            let d = *a - *b;
            diff_sq += d.re * d.re + d.im * d.im;
            ref_sq += b.re * b.re + b.im * b.im;
        }
        let rel = if ref_sq > 0.0 {
            (diff_sq / ref_sq).sqrt()
        } else {
            diff_sq.sqrt()
        };
        if rel > max_rel {
            max_rel = rel;
            worst_freq = freq;
        }
        sum_sq += rel * rel;
    }
    let rms_rel = (sum_sq / (band.samples as f64)).sqrt();

    let static_compliance_rel_error = match (
        coarse.static_port_compliance(),
        fine.static_port_compliance(),
    ) {
        (Ok(hc), Ok(hf)) => {
            let diff_sq: f64 = hc.iter().zip(&hf).map(|(a, b)| (a - b) * (a - b)).sum();
            let ref_sq: f64 = hf.iter().map(|b| b * b).sum();
            if ref_sq > 0.0 {
                (diff_sq / ref_sq).sqrt()
            } else {
                diff_sq.sqrt()
            }
        }
        (Err(_), Err(_)) => 0.0,
        (Ok(_), Err(err)) | (Err(err), Ok(_)) => return Err(err),
    };

    let f1_c = coarse.fundamental_frequency_hz()?;
    let f1_f = fine.fundamental_frequency_hz()?;
    let fundamental_frequency_rel_error = (f1_c - f1_f).abs() / f1_f;

    Ok(ModelFormDiscrepancy {
        coarse_rung: coarse.rung,
        fine_rung: fine.rung,
        band,
        max_relative_mobility_error: max_rel,
        rms_relative_mobility_error: rms_rel,
        worst_frequency_hz: worst_freq,
        static_compliance_rel_error,
        fundamental_frequency_rel_error,
        residual_flexibility_ratio: coarse.residual_flexibility_ratio,
    })
}

/// Error and cost budget governing fidelity rung selection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FidelityBudget {
    /// Maximum tolerated relative port-mobility discrepancy over the probe band.
    pub max_relative_mobility_error: f64,
    /// Optional hard cap on reduced generalized coordinate count `r` for live builds.
    pub max_cost_dofs: Option<usize>,
}

/// Outcome of certifying or escalating a solid part's fidelity rung.
#[derive(Debug, Clone, PartialEq)]
pub enum FidelityVerdict {
    /// Cheapest rung whose measured discrepancy met the error budget.
    Certified {
        /// Selected rung.
        selected: SolidRung,
        /// Measured discrepancy against the next finer/reference rung (zero if `FullFe`).
        discrepancy: ModelFormDiscrepancy,
        /// Coarser rungs rejected with their measured relative mobility errors.
        escalated_from: Vec<(SolidRung, f64)>,
    },
    /// Live budget cap prevented escalating to a rung meeting the accuracy budget;
    /// the same component runs at the capped rung with the exact discrepancy disclosed.
    LiveBudgetCapped {
        /// Highest rung fitting inside `max_cost_dofs`.
        selected: SolidRung,
        /// Measured discrepancy against the finest rung, explicitly disclosed.
        disclosed_discrepancy: ModelFormDiscrepancy,
        /// Accuracy budget that was exceeded.
        requested_tolerance: f64,
    },
}

/// Multi-rung solid fidelity ladder backed by a real `fs-ladder::FidelityGraph`
/// and concrete cost/discrepancy evidence resolver.
pub struct SolidFidelityLadder {
    blocks: Vec<ReducedSolidBlock>,
    model_ids: Vec<ModelId>,
    adjacent_discrepancies: Vec<ModelFormDiscrepancy>,
    reference_discrepancies: Vec<ModelFormDiscrepancy>,
    graph: FidelityGraph,
    edge_evidence: BTreeMap<EdgeId, (CostModelRef, DiscrepancyModelRef, f64, f64, f64, QueryEvidenceRef)>,
    band: ProbeBand,
}

impl SolidFidelityLadder {
    /// Assemble an ordered ladder of rungs from coarsest to finest (must have
    /// at least 2 rungs, typically `[Rigid, Reduced(..), ..., FullFe]`), measure
    /// adjacent and reference discrepancies over `band`, and populate a canonical
    /// [`fs_ladder::FidelityGraph`].
    ///
    /// # Errors
    /// Refuses fewer than 2 rungs, duplicate rungs, invalid band, or graph errors.
    pub fn build(
        model: &SolidPartModel,
        rungs: &[SolidRung],
        band: ProbeBand,
    ) -> Result<Self, CraigBamptonError> {
        band.validate()?;
        if rungs.len() < 2 {
            return Err(CraigBamptonError::Invalid {
                what: "fidelity ladder requires at least two rungs",
            });
        }
        for i in 0..rungs.len() {
            if rungs[(i + 1)..].contains(&rungs[i]) {
                return Err(CraigBamptonError::Invalid {
                    what: "duplicate rung in fidelity ladder",
                });
            }
        }
        let mut blocks = Vec::with_capacity(rungs.len());
        for &rung in rungs {
            blocks.push(model.build_rung(rung)?);
        }
        let finest = blocks.last().expect("at least 2 rungs");

        let mut adjacent_discrepancies = Vec::with_capacity(blocks.len() - 1);
        for pair in blocks.windows(2) {
            adjacent_discrepancies.push(measure_rung_discrepancy(&pair[0], &pair[1], band)?);
        }
        let mut reference_discrepancies = Vec::with_capacity(blocks.len());
        for block in &blocks {
            if block.rung == finest.rung {
                reference_discrepancies.push(ModelFormDiscrepancy {
                    coarse_rung: finest.rung,
                    fine_rung: finest.rung,
                    band,
                    max_relative_mobility_error: 0.0,
                    rms_relative_mobility_error: 0.0,
                    worst_frequency_hz: band.f_min_hz,
                    static_compliance_rel_error: 0.0,
                    fundamental_frequency_rel_error: 0.0,
                    residual_flexibility_ratio: finest.residual_flexibility_ratio,
                });
            } else {
                reference_discrepancies.push(measure_rung_discrepancy(block, finest, band)?);
            }
        }

        // Populate a real fs-ladder FidelityGraph with cost/discrepancy edges
        // scoped to the declared frequency band QoI.
        let graph_name = sanitize_ladder_graph_name(&model.name);
        let mut graph = FidelityGraph::new(graph_name)?;
        let mut model_ids = Vec::with_capacity(blocks.len());
        for block in &blocks {
            let label = block.rung.label();
            let id_seed = format!("{}:{label}:r={}", model.name, block.reduced_dim);
            let card_seed = format!("card:{id_seed}");
            let model_id = ModelId::new(hash_domain("fs-solid.cb.model.v1", id_seed.as_bytes()));
            let card_ref =
                ModelCardRef::new(hash_domain("fs-solid.cb.card.v1", card_seed.as_bytes()));
            graph.add_node(FidelityNode::new(model_id, card_ref, label)?)?;
            model_ids.push(model_id);
        }

        let qoi = QoiId::new("port-mobility")?;
        let freq_axis = RegimeAxis::new("frequency_hz")?;
        let band_interval = ClosedInterval::new(band.f_min_hz, band.f_max_hz)?;
        let clause = ContextClause::new(
            QoiSelector::Exact(qoi),
            [(freq_axis, band_interval)],
        )?;
        let pred = ContextPredicateSet::new(vec![clause])?;
        let validity = ValidityDomain::new(pred.clone());
        let info = Informativeness::new(pred);

        let mut edge_evidence = BTreeMap::new();
        let last_idx = blocks.len() - 1;
        let mut add_rung_edge = |src_idx: usize,
                                 dst_idx: usize,
                                 disc: &ModelFormDiscrepancy,
                                 tag: &str|
         -> Result<(), CraigBamptonError> {
            let src_cost = rung_cost_hint_s(&blocks[src_idx]);
            let dst_cost = rung_cost_hint_s(&blocks[dst_idx]);
            let cost_ref = CostModelRef::new(hash_domain(
                "fs-solid.cb.cost.v1",
                format!(
                    "{}:{tag}:{src_idx}->{dst_idx}:{}->{}",
                    model.name, blocks[src_idx].reduced_dim, blocks[dst_idx].reduced_dim
                )
                .as_bytes(),
            ));
            let disc_ref = DiscrepancyModelRef::new(hash_domain(
                "fs-solid.cb.disc.v1",
                format!(
                    "{}:{tag}:{src_idx}->{dst_idx}:{:.16e}",
                    model.name, disc.max_relative_mobility_error
                )
                .as_bytes(),
            ));
            let transfer_ref = TransferRef::new(hash_domain(
                "fs-solid.cb.handover.v1",
                format!(
                    "{}:{}->{}",
                    model.name,
                    blocks[src_idx].rung.label(),
                    blocks[dst_idx].rung.label()
                )
                .as_bytes(),
            ));
            let edge = FidelityEdge::new(
                model_ids[src_idx],
                model_ids[dst_idx],
                cost_ref,
                disc_ref,
                transfer_ref,
                validity.clone(),
                info.clone(),
            )?;
            let edge_id = edge.id();
            graph.add_edge(edge)?;
            let ev_ref = QueryEvidenceRef::new(ContentHash(
                *hash_domain(
                    "fs-solid.cb.evidence.v1",
                    format!("{}:{tag}:{src_idx}->{dst_idx}:measured", model.name).as_bytes(),
                )
                .as_bytes(),
            ));
            edge_evidence.insert(
                edge_id,
                (
                    cost_ref,
                    disc_ref,
                    src_cost,
                    dst_cost,
                    disc.max_relative_mobility_error,
                    ev_ref,
                ),
            );
            Ok(())
        };
        for idx in 0..last_idx {
            add_rung_edge(idx, idx + 1, &adjacent_discrepancies[idx], "adj")?;
            if idx + 1 < last_idx {
                add_rung_edge(idx, last_idx, &reference_discrepancies[idx], "ref")?;
            }
        }

        Ok(Self {
            blocks,
            model_ids,
            adjacent_discrepancies,
            reference_discrepancies,
            graph,
            edge_evidence,
            band,
        })
    }

    /// Borrow all built rung blocks in order (coarsest to finest).
    #[must_use]
    pub fn blocks(&self) -> &[ReducedSolidBlock] {
        &self.blocks
    }

    /// Look up one built rung block by [`SolidRung`].
    #[must_use]
    pub fn block(&self, rung: SolidRung) -> Option<&ReducedSolidBlock> {
        self.blocks.iter().find(|b| b.rung == rung)
    }

    /// Adjacent-rung measured discrepancies (`blocks[i]` vs `blocks[i+1]`).
    #[must_use]
    pub fn adjacent_discrepancies(&self) -> &[ModelFormDiscrepancy] {
        &self.adjacent_discrepancies
    }

    /// Measured discrepancies of every rung against the finest rung in the ladder.
    #[must_use]
    pub fn reference_discrepancies(&self) -> &[ModelFormDiscrepancy] {
        &self.reference_discrepancies
    }

    /// Borrow the populated [`fs_ladder::FidelityGraph`].
    #[must_use]
    pub fn fidelity_graph(&self) -> &FidelityGraph {
        &self.graph
    }

    /// Query `fs-ladder`'s [`FidelityGraph::cheapest_adequate`] using this ladder's
    /// real measured cost and discrepancy evidence at `probe_freq_hz` within `band`.
    ///
    /// # Errors
    /// Propagates `fs-ladder` query refusals or invalid parameters.
    pub fn query_cheapest_adequate(
        &self,
        probe_freq_hz: f64,
        budget_s: f64,
        max_relative_discrepancy: f64,
    ) -> Result<(SolidRung, ModelRecommendation), CraigBamptonError> {
        let qoi = QoiId::new("port-mobility")?;
        let freq_axis = RegimeAxis::new("frequency_hz")?;
        let context = QueryContext::new(
            qoi,
            [(freq_axis, probe_freq_hz)],
            self.blocks.last().map_or(0, |b| b.full_dim as u64),
            budget_s,
            max_relative_discrepancy,
        )?;
        let rec = self
            .graph
            .cheapest_adequate(self.model_ids[0], &context, self)
            .map_err(|_| CraigBamptonError::Invalid {
                what: "no adequate rung found inside fidelity graph query budget",
            })?;
        let idx = self
            .model_ids
            .iter()
            .position(|&id| id == rec.model)
            .ok_or(CraigBamptonError::Invalid {
                what: "recommended model id not in ladder",
            })?;
        Ok((self.blocks[idx].rung, rec))
    }

    /// Certify-or-escalate policy: select the cheapest rung whose measured
    /// discrepancy against the finest rung (and adjacent rung) is within
    /// `budget.max_relative_mobility_error`, escalating upward when coarser rungs
    /// fail; if `budget.max_cost_dofs` caps a live build before the tolerance is
    /// met, return [`FidelityVerdict::LiveBudgetCapped`] with the exact measured
    /// discrepancy disclosed.
    ///
    /// # Errors
    /// Refuses invalid budget tolerances or a DOF cap below even the coarsest rung.
    pub fn select_rung(&self, budget: FidelityBudget) -> Result<FidelityVerdict, CraigBamptonError> {
        if !(budget.max_relative_mobility_error.is_finite()
            && budget.max_relative_mobility_error >= 0.0)
        {
            return Err(CraigBamptonError::Invalid {
                what: "nonnegative finite max_relative_mobility_error required",
            });
        }
        let mut escalated_from = Vec::new();
        let mut best_live_idx: Option<usize> = None;

        for (idx, block) in self.blocks.iter().enumerate() {
            if let Some(cap) = budget.max_cost_dofs
                && block.reduced_dim > cap
            {
                continue;
            }
            let ref_disc = &self.reference_discrepancies[idx];
            let adj_err = self
                .adjacent_discrepancies
                .get(idx)
                .map_or(0.0, |d| d.max_relative_mobility_error);
            let worst_err = ref_disc.max_relative_mobility_error.max(adj_err);
            let is_better_live = match best_live_idx {
                None => true,
                Some(prev) => {
                    let prev_err = self.reference_discrepancies[prev].max_relative_mobility_error;
                    ref_disc.max_relative_mobility_error < prev_err
                        || (ref_disc.max_relative_mobility_error == prev_err
                            && block.reduced_dim < self.blocks[prev].reduced_dim)
                }
            };
            if is_better_live {
                best_live_idx = Some(idx);
            }
            if worst_err <= budget.max_relative_mobility_error {
                return Ok(FidelityVerdict::Certified {
                    selected: block.rung,
                    discrepancy: ref_disc.clone(),
                    escalated_from,
                });
            }
            escalated_from.push((block.rung, worst_err));
        }

        let Some(live_idx) = best_live_idx else {
            return Err(CraigBamptonError::Invalid {
                what: "max_cost_dofs is smaller than even the coarsest rung",
            });
        };
        Ok(FidelityVerdict::LiveBudgetCapped {
            selected: self.blocks[live_idx].rung,
            disclosed_discrepancy: self.reference_discrepancies[live_idx].clone(),
            requested_tolerance: budget.max_relative_mobility_error,
        })
    }

    /// Probe band used to construct this ladder.
    #[must_use]
    pub const fn band(&self) -> ProbeBand {
        self.band
    }
}

impl EdgeEvidenceResolver for SolidFidelityLadder {
    fn resolve(
        &self,
        edge: &FidelityEdge,
        _context: &QueryContext,
    ) -> Option<ResolvedEdgeEvidence> {
        let &(cost_ref, disc_ref, src_cost, dst_cost, rel_disc, ev_ref) =
            self.edge_evidence.get(&edge.id())?;
        ResolvedEdgeEvidence::new(
            Some(cost_ref),
            Some(disc_ref),
            src_cost,
            dst_cost,
            Some(rel_disc),
            ev_ref,
        )
        .ok()
    }
}

fn rung_cost_hint_s(block: &ReducedSolidBlock) -> f64 {
    // Deterministic O(r^2) per-step cost proxy in seconds scaled at 1 us per DOF^2.
    let r = block.reduced_dim as f64;
    1.0e-6 * r * r
}

fn check_dense_symmetric(a: &[f64], n: usize, what: &'static str) -> Result<(), CraigBamptonError> {
    if a.iter().any(|v| !v.is_finite()) {
        return Err(CraigBamptonError::NonFinite { what });
    }
    let scale = a.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs())).max(1.0);
    for i in 0..n {
        for j in (i + 1)..n {
            if (a[i * n + j] - a[j * n + i]).abs() > SYM_TOL * scale {
                return Err(CraigBamptonError::Asymmetric { what });
            }
        }
    }
    Ok(())
}

fn symmetrize_in_place(a: &mut [f64], n: usize) {
    for i in 0..n {
        for j in (i + 1)..n {
            let avg = 0.5 * (a[i * n + j] + a[j * n + i]);
            a[i * n + j] = avg;
            a[j * n + i] = avg;
        }
    }
}

fn sanitize_ladder_graph_name(part_name: &str) -> String {
    let mut sanitized = String::from("solid-fidelity:");
    for ch in part_name.chars() {
        if sanitized.len() >= 120 {
            break;
        }
        if ch.is_ascii_alphanumeric() || matches!(ch, '.' | '_' | '-' | ':' | '/') {
            sanitized.push(ch);
        } else {
            sanitized.push('-');
        }
    }
    if sanitized.len() == "solid-fidelity:".len() {
        sanitized.push_str("part");
    }
    sanitized
}

fn extract_submatrix(a: &[f64], n: usize, rows: &[usize], cols: &[usize]) -> Vec<f64> {
    let mut out = vec![0.0; rows.len() * cols.len()];
    for (r_idx, &r) in rows.iter().enumerate() {
        for (c_idx, &c) in cols.iter().enumerate() {
            out[r_idx * cols.len() + c_idx] = a[r * n + c];
        }
    }
    out
}

fn dense_to_csr(nrows: usize, ncols: usize, dense: &[f64]) -> Csr {
    let mut coo = Coo::new(nrows, ncols);
    for r in 0..nrows {
        for c in 0..ncols {
            let v = dense[r * ncols + c];
            if v != 0.0 {
                coo.push(r, c, v);
            }
        }
    }
    coo.assemble()
}

fn congruent_project(a: &[f64], n: usize, basis: &[f64], r: usize) -> Vec<f64> {
    // First compute A * T (n x r), then T^T * (A * T) (r x r), mirrored bitwise.
    let mut at = vec![0.0; n * r];
    for i in 0..n {
        for j in 0..r {
            let mut acc = 0.0;
            for k in 0..n {
                acc = a[i * n + k].mul_add(basis[k * r + j], acc);
            }
            at[i * r + j] = acc;
        }
    }
    let mut out = vec![0.0; r * r];
    for i in 0..r {
        for j in i..r {
            let mut acc = 0.0;
            for k in 0..n {
                acc = basis[k * r + i].mul_add(at[k * r + j], acc);
            }
            out[i * r + j] = acc;
            out[j * r + i] = acc;
        }
    }
    out
}

fn invert_spd(m: &[f64], n: usize) -> Result<Vec<f64>, CraigBamptonError> {
    let chol = cholesky(m, n).map_err(|_| CraigBamptonError::Factor {
        what: "matrix failed Cholesky factorization for SPD inversion",
    })?;
    let mut inv = vec![0.0_f64; n * n];
    let mut rhs = vec![0.0_f64; n];
    for col in 0..n {
        rhs.fill(0.0);
        rhs[col] = 1.0;
        chol.solve(&mut rhs);
        for row in 0..n {
            inv[row * n + col] = rhs[row];
        }
    }
    // Mirror for bitwise symmetry.
    for i in 0..n {
        for j in (i + 1)..n {
            let avg = 0.5 * (inv[i * n + j] + inv[j * n + i]);
            inv[i * n + j] = avg;
            inv[j * n + i] = avg;
        }
    }
    if inv.iter().any(|v| !v.is_finite()) {
        return Err(CraigBamptonError::NonFinite {
            what: "inverted SPD mass matrix",
        });
    }
    Ok(inv)
}

fn compute_symplectic_scale(
    k_r: &[f64],
    m_r: &[f64],
    r: usize,
) -> Result<Vec<f64>, CraigBamptonError> {
    let m_inv = invert_spd(m_r, r)?;
    let mut scales = Vec::with_capacity(r);
    for i in 0..r {
        let k_ii = k_r[i * r + i];
        let mi_ii = m_inv[i * r + i];
        if !(mi_ii.is_finite() && mi_ii > 0.0) {
            return Err(CraigBamptonError::Factor {
                what: "non-positive diagonal in M_r^{-1}",
            });
        }
        let s = if k_ii > 0.0 && k_ii.is_finite() {
            (k_ii / mi_ii).powf(0.25)
        } else {
            1.0 / mi_ii.sqrt()
        };
        if !(s.is_finite() && s > 0.0) {
            return Err(CraigBamptonError::NonFinite {
                what: "symplectic scale",
            });
        }
        scales.push(s);
    }
    Ok(scales)
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn mat_vec(a: &[f64], nrows: usize, ncols: usize, x: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; nrows];
    for i in 0..nrows {
        let mut acc = 0.0;
        let row = &a[i * ncols..(i + 1) * ncols];
        for (&aij, &xj) in row.iter().zip(x) {
            acc = aij.mul_add(xj, acc);
        }
        out[i] = acc;
    }
    out
}

fn mat_t_vec(a: &[f64], nrows: usize, ncols: usize, y: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; ncols];
    for i in 0..nrows {
        let yi = y[i];
        let row = &a[i * ncols..(i + 1) * ncols];
        for (o, &aij) in out.iter_mut().zip(row) {
            *o = aij.mul_add(yi, *o);
        }
    }
    out
}

fn m_dot(m: &[f64], n: usize, a: &[f64], b: &[f64]) -> f64 {
    let mb = mat_vec(m, n, n, b);
    dot(a, &mb)
}

fn m_norm(m: &[f64], n: usize, v: &[f64]) -> f64 {
    m_dot(m, n, v, v).max(0.0).sqrt()
}
