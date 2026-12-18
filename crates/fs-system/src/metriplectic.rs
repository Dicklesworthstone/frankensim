//! Ergonomic GENERIC / Metriplectic Port-Hamiltonian composition over
//! [`SystemBuilder`] and [`fs_ports::dirac_egraph`] (Artifact M2, bead
//! `frankensim-rc-1109-root-3gc12.28.2`).
//!
//! Composes `N` [`fs_ports::component::Component`] physics owners without
//! ad-hoc `*_with_*` pairing functions:
//! - Lossless two-port Dirac chains are contracted and translation-validated
//!   via [`fs_ports::dirac_egraph::contract_dirac_expr_validated`], retaining
//!   every pure-data [`TranslationValidationWitness`] for offline solver-free
//!   verification by `fs-checker::dirac_witness` (zero L3 -> L6 dependency).
//! - Algebraic loops in the composed coupling graph are analyzed via
//!   [`fs_ports::dirac_egraph::find_minimal_tear_set`] to identify minimal
//!   feedback-vertex tear sets before sealing.
//! - Discrete GENERIC degeneracy checks (`J^T = -J`, `M = M^T >= 0`,
//!   `J grad S = 0`, `M grad H = 0`) and First/Second Law ledger audits use
//!   compensated `fs_math::eft::two_sum` arithmetic.

#![deny(unsafe_code)]
#![warn(missing_docs)]

use core::fmt;

use fs_math::eft::two_sum;
use fs_ports::component::{Component, PortTangent};
use fs_ports::dirac_egraph::{
    DiracEGraphBudget, DiracEGraphError, DiracExpr, TearSetReport, TranslationValidationWitness,
    contract_dirac_expr_validated, find_minimal_tear_set,
};

use crate::ledger::Ledger;
use crate::system::{BoundaryFn, System, SystemBuilder};
use crate::wiring::{AdmissionError, HeatSink, NodeId, PortRef, RouteTemperature};

/// Default relative First Law conservation tolerance (`1e-12 * H_scale`).
pub const DEFAULT_FIRST_LAW_REL_TOL: f64 = 1.0e-12;
/// Default relative Second Law entropy-generation floor (`-1e-14 * S_scale`).
pub const DEFAULT_SECOND_LAW_REL_TOL: f64 = 1.0e-14;

/// Structured refusal from GENERIC/metriplectic composition or bracket audit.
#[derive(Debug, Clone, PartialEq)]
pub enum MetriplecticError {
    /// Underlying `fs-system` admission refused the port or connection graph.
    Admission(AdmissionError),
    /// Underlying Dirac e-graph contraction or tear-set analysis failed.
    Dirac(DiracEGraphError),
    /// A GENERIC bracket failed skew-symmetry, symmetry, PSD, or degeneracy
    /// orthogonality (`J grad S = 0`, `M grad H = 0`).
    DegeneracyViolated {
        /// Human-readable cause naming the violated algebraic condition.
        detail: String,
    },
    /// Invalid matrix/vector dimensions or non-finite scalar input.
    InvalidInput(&'static str),
    /// A contracted two-port chain is a gyrator or mixed chain that requires a
    /// non-diagonal two-port coupler rather than a scalar transformer ratio.
    UnsupportedDiracTwoPort(&'static str),
}

impl fmt::Display for MetriplecticError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Admission(e) => write!(f, "metriplectic admission refused: {e}"),
            Self::Dirac(e) => write!(f, "metriplectic dirac e-graph refused: {e}"),
            Self::DegeneracyViolated { detail } => {
                write!(f, "GENERIC degeneracy violated: {detail}")
            }
            Self::InvalidInput(msg) => write!(f, "metriplectic invalid input: {msg}"),
            Self::UnsupportedDiracTwoPort(msg) => {
                write!(f, "metriplectic unsupported dirac two-port: {msg}")
            }
        }
    }
}

impl std::error::Error for MetriplecticError {}

impl From<AdmissionError> for MetriplecticError {
    fn from(e: AdmissionError) -> Self {
        Self::Admission(e)
    }
}

impl From<DiracEGraphError> for MetriplecticError {
    fn from(e: DiracEGraphError) -> Self {
        Self::Dirac(e)
    }
}

/// Compensated inner product `sum_i a[i] * b[i]` using Ogita-Rump-Oishi
/// `two_sum` error-free accumulation.
fn compensated_dot(a: &[f64], b: &[f64]) -> f64 {
    let mut sum = 0.0f64;
    let mut comp = 0.0f64;
    for (&x, &y) in a.iter().zip(b) {
        let prod = x * y;
        let (s, e) = two_sum(sum, prod);
        sum = s;
        comp += e;
    }
    sum + comp
}

/// Deterministic Jacobi symmetric eigensolver returning the smallest
/// eigenvalue of an `n x n` symmetric matrix `m` (`n <= 32`).
fn symmetric_min_eigenvalue(m: &[f64], n: usize) -> Option<f64> {
    if n == 0 || n > 32 || m.len() != n * n || m.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let mut a = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..n {
            a[i * n + j] = 0.5 * (m[i * n + j] + m[j * n + i]);
        }
    }
    let max_sweeps = 64 * n * n;
    for _ in 0..max_sweeps {
        let mut p = 0usize;
        let mut q = 0usize;
        let mut max_off = 0.0f64;
        for i in 0..n {
            for j in (i + 1)..n {
                let v = a[i * n + j].abs();
                if v > max_off {
                    max_off = v;
                    p = i;
                    q = j;
                }
            }
        }
        if max_off <= 1.0e-15 {
            break;
        }
        let app = a[p * n + p];
        let aqq = a[q * n + q];
        let apq = a[p * n + q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        for k in 0..n {
            if k == p || k == q {
                continue;
            }
            let akp = a[k * n + p];
            let akq = a[k * n + q];
            let nkp = c * akp - s * akq;
            let nkq = s * akp + c * akq;
            a[k * n + p] = nkp;
            a[p * n + k] = nkp;
            a[k * n + q] = nkq;
            a[q * n + k] = nkq;
        }
        a[p * n + p] = app - t * apq;
        a[q * n + q] = aqq + t * apq;
        a[p * n + q] = 0.0;
        a[q * n + p] = 0.0;
    }
    let mut min_ev = f64::INFINITY;
    for i in 0..n {
        min_ev = min_ev.min(a[i * n + i]);
    }
    min_ev.is_finite().then_some(min_ev)
}

/// Verified GENERIC / Metriplectic algebraic bracket audit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GenericDegeneracyAudit {
    /// `max_{i,j} |J_ij + J_ji|`.
    pub skew_defect: f64,
    /// `max_{i,j} |M_ij - M_ji|`.
    pub symmetry_defect: f64,
    /// Smallest eigenvalue `lambda_min(M)` (must be `>= -tol * scale`).
    pub min_friction_eigenvalue: f64,
    /// `||J grad S||_inf` (reversible flow must preserve entropy).
    pub reversible_entropy_defect: f64,
    /// `||M grad H||_inf` (irreversible friction must preserve total energy).
    pub irreversible_energy_defect: f64,
    /// Entropy production rate `grad S^T M grad S` (must be `>= -tol * scale`).
    pub entropy_production_rate: f64,
}

/// Verify the GENERIC / Metriplectic structure
/// `dx/dt = J(x) grad H(x) + M(x) grad S(x)`:
/// - `J` is skew-symmetric (`J^T = -J`);
/// - `M` is symmetric positive semidefinite (`M = M^T`, `lambda_min(M) >= 0`);
/// - Degeneracy conditions `J grad S = 0` and `M grad H = 0` hold within `tol`.
///
/// # Errors
/// Returns [`MetriplecticError::InvalidInput`] on shape/finiteness mismatches
/// or [`MetriplecticError::DegeneracyViolated`] if any structural law fails.
pub fn verify_generic_degeneracy(
    n: usize,
    j: &[f64],
    m: &[f64],
    grad_h: &[f64],
    grad_s: &[f64],
    tol: f64,
) -> Result<GenericDegeneracyAudit, MetriplecticError> {
    if n == 0
        || n > 32
        || j.len() != n * n
        || m.len() != n * n
        || grad_h.len() != n
        || grad_s.len() != n
        || !tol.is_finite()
        || tol < 0.0
    {
        return Err(MetriplecticError::InvalidInput(
            "GENERIC bracket expects 1 <= n <= 32, n*n matrices J/M, length-n gradients, and finite tol >= 0",
        ));
    }
    if j.iter()
        .chain(m)
        .chain(grad_h)
        .chain(grad_s)
        .any(|v| !v.is_finite())
    {
        return Err(MetriplecticError::InvalidInput(
            "non-finite entry in GENERIC bracket",
        ));
    }

    let mut skew_defect = 0.0f64;
    let mut symmetry_defect = 0.0f64;
    let mut j_scale = 1.0f64;
    let mut m_scale = 1.0f64;
    for r in 0..n {
        for c in 0..n {
            let jrc = j[r * n + c];
            let jcr = j[c * n + r];
            let mrc = m[r * n + c];
            let mcr = m[c * n + r];
            skew_defect = skew_defect.max((jrc + jcr).abs());
            symmetry_defect = symmetry_defect.max((mrc - mcr).abs());
            j_scale = j_scale.max(jrc.abs());
            m_scale = m_scale.max(mrc.abs());
        }
    }
    if skew_defect > tol * j_scale {
        return Err(MetriplecticError::DegeneracyViolated {
            detail: format!("J is not skew-symmetric: ||J + J^T||_inf = {skew_defect:.3e}"),
        });
    }
    if symmetry_defect > tol * m_scale {
        return Err(MetriplecticError::DegeneracyViolated {
            detail: format!("M is not symmetric: ||M - M^T||_inf = {symmetry_defect:.3e}"),
        });
    }

    let min_ev = symmetric_min_eigenvalue(m, n)
        .ok_or(MetriplecticError::InvalidInput("eigensolve on M failed"))?;
    if min_ev < -tol * m_scale {
        return Err(MetriplecticError::DegeneracyViolated {
            detail: format!("M is not positive semidefinite: lambda_min = {min_ev:.3e}"),
        });
    }

    let gh_scale = grad_h
        .iter()
        .map(|v| v.abs())
        .fold(1.0f64, f64::max);
    let gs_scale = grad_s
        .iter()
        .map(|v| v.abs())
        .fold(1.0f64, f64::max);

    let mut j_grad_s_inf = 0.0f64;
    let mut m_grad_h_inf = 0.0f64;
    let mut m_grad_s = vec![0.0f64; n];
    for r in 0..n {
        let j_row = &j[r * n..(r + 1) * n];
        let m_row = &m[r * n..(r + 1) * n];
        j_grad_s_inf = j_grad_s_inf.max(compensated_dot(j_row, grad_s).abs());
        m_grad_h_inf = m_grad_h_inf.max(compensated_dot(m_row, grad_h).abs());
        m_grad_s[r] = compensated_dot(m_row, grad_s);
    }
    if j_grad_s_inf > tol * j_scale * gs_scale {
        return Err(MetriplecticError::DegeneracyViolated {
            detail: format!("||J grad S||_inf = {j_grad_s_inf:.3e} exceeds degeneracy tolerance"),
        });
    }
    if m_grad_h_inf > tol * m_scale * gh_scale {
        return Err(MetriplecticError::DegeneracyViolated {
            detail: format!("||M grad H||_inf = {m_grad_h_inf:.3e} exceeds degeneracy tolerance"),
        });
    }
    let entropy_production_rate = compensated_dot(grad_s, &m_grad_s);
    if entropy_production_rate < -tol * m_scale * gs_scale * gs_scale {
        return Err(MetriplecticError::DegeneracyViolated {
            detail: format!("negative entropy production rate {entropy_production_rate:.3e}"),
        });
    }

    Ok(GenericDegeneracyAudit {
        skew_defect,
        symmetry_defect,
        min_friction_eigenvalue: min_ev,
        reversible_entropy_defect: j_grad_s_inf,
        irreversible_energy_defect: m_grad_h_inf,
        entropy_production_rate,
    })
}

/// First- and Second-Law discrete ledger audit for a stepped metriplectic system.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MetriplecticLedgerAudit {
    /// Absolute First Law energy residual `[J]`.
    pub first_law_defect_j: f64,
    /// Relative First Law defect `|energy_residual_j| / h_scale`.
    pub first_law_rel_defect: f64,
    /// Total irreversible entropy generated `[J/K]`.
    pub entropy_generated_j_per_k: f64,
    /// True iff `first_law_defect_j <= 1e-12 * h_scale` and
    /// `entropy_generated_j_per_k >= -1e-14 * s_scale`.
    pub laws_satisfied: bool,
}

/// Audit a [`Ledger`] against the discrete First and Second Law bounds.
#[must_use]
pub fn audit_metriplectic_ledger(
    ledger: &Ledger,
    h_scale: f64,
    s_scale: f64,
) -> MetriplecticLedgerAudit {
    let hs = h_scale.abs().max(1.0);
    let ss = s_scale.abs().max(1.0);
    let first_law_defect_j = ledger.energy_residual_j().abs();
    let first_law_rel_defect = first_law_defect_j / hs;
    let entropy_generated_j_per_k = ledger.entropy_generated_j_per_k();
    let laws_satisfied = first_law_defect_j <= DEFAULT_FIRST_LAW_REL_TOL * hs
        && entropy_generated_j_per_k >= -DEFAULT_SECOND_LAW_REL_TOL * ss;
    MetriplecticLedgerAudit {
        first_law_defect_j,
        first_law_rel_defect,
        entropy_generated_j_per_k,
        laws_satisfied,
    }
}

/// Receipt emitted by [`MetriplecticBuilder::seal`] carrying minimal
/// feedback-vertex tear-set analysis and every Dirac translation-validation
/// witness for offline sealing/verification.
#[derive(Debug, Clone, PartialEq)]
pub struct MetriplecticCompositionReceipt {
    /// Total composed physics owner count.
    pub node_count: usize,
    /// Directed coupling edges passed to `find_minimal_tear_set`.
    pub coupling_edges: Vec<(usize, usize)>,
    /// Deterministic minimal feedback-vertex tear set for algebraic loops.
    pub tear_set: TearSetReport,
    /// Pure-data Dirac translation-validation witnesses from contracted chains.
    pub dirac_witnesses: Vec<TranslationValidationWitness>,
}

/// Declarative Metriplectic Port-Hamiltonian composer over [`SystemBuilder`]
/// and [`fs_ports::dirac_egraph`].
pub struct MetriplecticBuilder {
    inner: SystemBuilder,
    node_count: usize,
    edges: Vec<(usize, usize)>,
    dirac_witnesses: Vec<TranslationValidationWitness>,
}

impl Default for MetriplecticBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl MetriplecticBuilder {
    /// Start a new empty metriplectic composition builder.
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: SystemBuilder::new(),
            node_count: 0,
            edges: Vec::new(),
            dirac_witnesses: Vec::new(),
        }
    }

    /// Add one [`Component`] physics owner and its initial state.
    ///
    /// # Errors
    /// Propagates [`MetriplecticError::Admission`] on duplicate name or bad layout.
    pub fn add<C>(
        &mut self,
        name: &str,
        component: C,
        initial: C::State,
    ) -> Result<NodeId, MetriplecticError>
    where
        C: Component + 'static,
        C::State: 'static,
    {
        let id = self.inner.add(name, component, initial)?;
        self.node_count = self.node_count.max(id.index() + 1);
        Ok(id)
    }

    /// Add one [`Component`] physics owner that also supplies an exact [`PortTangent`].
    ///
    /// # Errors
    /// Propagates [`MetriplecticError::Admission`] on duplicate name or bad layout.
    pub fn add_with_tangent<C>(
        &mut self,
        name: &str,
        component: C,
        initial: C::State,
    ) -> Result<NodeId, MetriplecticError>
    where
        C: Component + PortTangent + 'static,
        C::State: 'static,
    {
        let id = self.inner.add_with_tangent(name, component, initial)?;
        self.node_count = self.node_count.max(id.index() + 1);
        Ok(id)
    }

    /// Resolve a port handle by owner [`NodeId`] and port name.
    ///
    /// # Errors
    /// Propagates [`MetriplecticError::Admission`] if the port does not exist.
    pub fn port(&self, node: NodeId, id: &str) -> Result<PortRef, MetriplecticError> {
        Ok(self.inner.port(node, id)?)
    }

    /// Connect two conjugate ports directly through a lossless 1:1 bond.
    ///
    /// # Errors
    /// Propagates [`MetriplecticError::Admission`].
    pub fn bond(
        &mut self,
        a_node: NodeId,
        a_port: &str,
        b_node: NodeId,
        b_port: &str,
    ) -> Result<(), MetriplecticError> {
        let a = self.inner.port(a_node, a_port)?;
        let b = self.inner.port(b_node, b_port)?;
        self.inner.bond(a, b)?;
        self.edges.push((a_node.index(), b_node.index()));
        self.edges.push((b_node.index(), a_node.index()));
        Ok(())
    }

    /// Join ports on a lossless common-flow (1-junction).
    ///
    /// # Errors
    /// Propagates [`MetriplecticError::Admission`] or
    /// [`MetriplecticError::InvalidInput`] if fewer than 2 ports are supplied.
    pub fn common_flow(&mut self, members: &[(NodeId, &str)]) -> Result<(), MetriplecticError> {
        if members.len() < 2 {
            return Err(MetriplecticError::InvalidInput(
                "common_flow junction requires at least 2 ports",
            ));
        }
        let mut refs = Vec::with_capacity(members.len());
        for &(n, p) in members {
            refs.push(self.inner.port(n, p)?);
        }
        self.inner.common_flow(refs[0], &refs[1..])?;
        for i in 0..members.len() {
            for j in (i + 1)..members.len() {
                self.edges.push((members[i].0.index(), members[j].0.index()));
                self.edges.push((members[j].0.index(), members[i].0.index()));
            }
        }
        Ok(())
    }

    /// Join ports on a lossless common-effort (0-junction).
    ///
    /// # Errors
    /// Propagates [`MetriplecticError::Admission`] or
    /// [`MetriplecticError::InvalidInput`] if fewer than 2 ports are supplied.
    pub fn common_effort(&mut self, members: &[(NodeId, &str)]) -> Result<(), MetriplecticError> {
        if members.len() < 2 {
            return Err(MetriplecticError::InvalidInput(
                "common_effort junction requires at least 2 ports",
            ));
        }
        let mut refs = Vec::with_capacity(members.len());
        for &(n, p) in members {
            refs.push(self.inner.port(n, p)?);
        }
        self.inner.common_effort(refs[0], &refs[1..])?;
        for i in 0..members.len() {
            for j in (i + 1)..members.len() {
                self.edges.push((members[i].0.index(), members[j].0.index()));
                self.edges.push((members[j].0.index(), members[i].0.index()));
            }
        }
        Ok(())
    }

    /// Contract and translation-validate a lossless two-port [`DiracExpr`]
    /// chain (`Identity`, `Transformer`, `Gyrator` cascades) via
    /// [`contract_dirac_expr_validated`], attach its
    /// [`TranslationValidationWitness`], and wire the resulting lossless
    /// transformer/bond between `(a_node, a_port)` and `(b_node, b_port)`.
    ///
    /// # Errors
    /// Returns [`MetriplecticError::Dirac`] on malformed expressions,
    /// [`MetriplecticError::UnsupportedDiracTwoPort`] if the net transmission
    /// matrix is off-diagonal (requires an explicit gyrator component), or
    /// [`MetriplecticError::Admission`] on incompatible ports.
    #[allow(clippy::too_many_arguments)]
    pub fn dirac_chain(
        &mut self,
        a_node: NodeId,
        a_port: &str,
        b_node: NodeId,
        b_port: &str,
        expr: &DiracExpr,
        budget: DiracEGraphBudget,
        tol: f64,
    ) -> Result<&TranslationValidationWitness, MetriplecticError> {
        let (_report, witness) = contract_dirac_expr_validated(expr, budget, tol)?;
        let m = witness.contracted_matrix;
        let a = self.inner.port(a_node, a_port)?;
        let b = self.inner.port(b_node, b_port)?;
        if m[0][1].abs() <= tol && m[1][0].abs() <= tol && m[0][0].is_finite() && m[0][0] != 0.0 {
            let ratio = m[0][0];
            if (ratio - 1.0).abs() <= tol {
                self.inner.bond(a, b)?;
            } else {
                // `SystemBuilder::transformer(a, b, r)` enforces e_a = r * e_b,
                // whereas Dirac `M[0][0]` maps e_2 = M[0][0] * e_1 -> r = 1 / M[0][0].
                self.inner.transformer(a, b, 1.0 / ratio)?;
            }
        } else {
            return Err(MetriplecticError::UnsupportedDiracTwoPort(
                "off-diagonal gyrator two-port chain requires an explicit Gyrator component",
            ));
        }
        self.edges.push((a_node.index(), b_node.index()));
        self.edges.push((b_node.index(), a_node.index()));
        self.dirac_witnesses.push(witness);
        Ok(self.dirac_witnesses.last().expect("pushed witness"))
    }

    /// Route dissipated heat from a source port into one or more thermal sinks.
    ///
    /// # Errors
    /// Propagates [`MetriplecticError::Admission`].
    pub fn heat_route(
        &mut self,
        src_node: NodeId,
        src_port: &str,
        sinks: &[(NodeId, &str, f64)],
        remainder: Option<HeatSink>,
        temperature: RouteTemperature,
    ) -> Result<(), MetriplecticError> {
        let src = self.inner.port(src_node, src_port)?;
        let mut sink_refs = Vec::with_capacity(sinks.len());
        for &(n, p, frac) in sinks {
            sink_refs.push((self.inner.port(n, p)?, frac));
            self.edges.push((src_node.index(), n.index()));
        }
        self.inner
            .heat_route(src, &sink_refs, remainder, temperature)?;
        Ok(())
    }

    /// Prescribe a time-dependent boundary condition on a port.
    ///
    /// # Errors
    /// Propagates [`MetriplecticError::Admission`].
    pub fn boundary(
        &mut self,
        node: NodeId,
        port: &str,
        value: BoundaryFn,
    ) -> Result<(), MetriplecticError> {
        let p = self.inner.port(node, port)?;
        self.inner.boundary(p, value)?;
        Ok(())
    }

    /// Analyze algebraic-loop tear sets via `find_minimal_tear_set` and seal
    /// the composed [`System`].
    ///
    /// # Errors
    /// Propagates [`MetriplecticError::Dirac`] or [`MetriplecticError::Admission`].
    pub fn seal(self) -> Result<(System, MetriplecticCompositionReceipt), MetriplecticError> {
        let tear_set = find_minimal_tear_set(self.node_count, &self.edges)?;
        let system = self.inner.seal()?;
        let receipt = MetriplecticCompositionReceipt {
            node_count: self.node_count,
            coupling_edges: self.edges,
            tear_set,
            dirac_witnesses: self.dirac_witnesses,
        };
        Ok((system, receipt))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::elements::{Damper, HeatCapacity, Mass, Motion, Spring};
    use fs_alloc::{ArenaConfig, ArenaPool};
    use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};

    #[test]
    fn generic_degeneracy_accepts_thermo_mech_bracket_and_rejects_broken_brackets() {
        // 3-state thermo-mechanical oscillator x = (q, p, S):
        //   H(q, p, S) = 0.5*k*q^2 + p^2/(2m) + U(S), grad H = [k*q, p/m, T] = [2.0, 3.0, 300.0]
        //   grad S = [0.0, 0.0, 1.0]
        //   J = [[0, 1, 0], [-1, 0, 0], [0, 0, 0]] (skew-symmetric, J grad S = 0)
        //   M = c * [[0, 0, 0], [0, T, -v], [0, -v, v^2/T]] (sym PSD, M grad H = 0!)
        let t = 300.0_f64;
        let v = 3.0_f64;
        let c = 0.5_f64;
        let grad_h = [2.0, v, t];
        let grad_s = [0.0, 0.0, 1.0];
        let j = [
            0.0, 1.0, 0.0,
            -1.0, 0.0, 0.0,
            0.0, 0.0, 0.0,
        ];
        let m = [
            0.0, 0.0, 0.0,
            0.0, c * t, -c * v,
            0.0, -c * v, c * v * v / t,
        ];
        let audit = verify_generic_degeneracy(3, &j, &m, &grad_h, &grad_s, 1.0e-12).unwrap();
        assert!(audit.skew_defect <= 1.0e-15);
        assert!(audit.symmetry_defect <= 1.0e-15);
        assert!(audit.min_friction_eigenvalue >= -1.0e-12);
        assert!(audit.reversible_entropy_defect <= 1.0e-15);
        assert!(audit.irreversible_energy_defect <= 1.0e-12);
        assert!(audit.entropy_production_rate > 0.0);

        // Planted negative 1: break M grad H = 0 (spurious energy leak).
        let mut m_leaky = m;
        m_leaky[4] += 1.0;
        assert!(matches!(
            verify_generic_degeneracy(3, &j, &m_leaky, &grad_h, &grad_s, 1.0e-12),
            Err(MetriplecticError::DegeneracyViolated { .. })
        ));

        // Planted negative 2: break PSD (negative friction / Second Law violation).
        let m_neg = m.map(|x| -x);
        assert!(matches!(
            verify_generic_degeneracy(3, &j, &m_neg, &grad_h, &grad_s, 1.0e-12),
            Err(MetriplecticError::DegeneracyViolated { .. })
        ));
    }

    #[test]
    fn metriplectic_builder_composes_coupled_thermo_mech_graph_with_dirac_witness_and_1000x_step_sweep() {
        // Compose Mass + Spring + Damper + HeatCapacity + contracted 4-stage Dirac
        // two-port chain in ~15 declarative lines and sweep dt across 1000x (1e-4..1e-1 s).
        let dirac_chain = DiracExpr::Series(
            Box::new(DiracExpr::Series(
                Box::new(DiracExpr::Transformer { ratio: 2.0 }),
                Box::new(DiracExpr::Gyrator { modulus: 3.0 }),
            )),
            Box::new(DiracExpr::Series(
                Box::new(DiracExpr::Gyrator { modulus: 6.0 }),
                Box::new(DiracExpr::Transformer { ratio: 0.25 }),
            )),
        );
        // Net transmission: T(0.25) * G(6) * G(3) * T(2) = T(0.25) * T(2.0) * T(2.0) = T(1.0) = Identity!

        for dt in [1.0e-4_f64, 1.0e-3, 1.0e-2, 1.0e-1] {
            // Compose Mass + Spring + Damper + HeatCapacity + Idler via contracted
            // 4-stage Dirac two-port chain in ~15 declarative lines.
            let mut b = MetriplecticBuilder::new();
            let m = b
                .add(
                    "mass",
                    Mass::new(2.0).unwrap(),
                    Motion {
                        position_m: 0.0,
                        velocity_m_s: 4.0,
                    },
                )
                .unwrap();
            let sp = b.add("spring", Spring::new(100.0, 0.0).unwrap(), 0.2).unwrap();
            let dp = b.add("damper", Damper::new(5.0).unwrap(), ()).unwrap();
            let hc = b
                .add("sink", HeatCapacity::new(500.0).unwrap(), 300.0)
                .unwrap();
            let idler = b
                .add(
                    "idler",
                    Mass::new(1.0).unwrap(),
                    Motion {
                        position_m: 0.0,
                        velocity_m_s: 0.0,
                    },
                )
                .unwrap();
            b.common_flow(&[(m, "p"), (sp, "a"), (dp, "a")]).unwrap();
            b.boundary(sp, "b", Box::new(|_, _, out| out[0] = 0.0))
                .unwrap();
            b.dirac_chain(
                dp,
                "b",
                idler,
                "p",
                &dirac_chain,
                DiracEGraphBudget::default(),
                1.0e-12,
            )
            .unwrap();
            b.heat_route(
                dp,
                "heat",
                &[(hc, "heat", 1.0)],
                None,
                RouteTemperature::SinkEquivalent,
            )
            .unwrap();

            let (mut sys, receipt) = b.seal().unwrap();
            let dp_heat = sys.port(dp, "heat").unwrap();
            assert!(sys.guess(dp_heat, &[300.0]));
            assert_eq!(receipt.dirac_witnesses.len(), 1);
            assert!(receipt.dirac_witnesses[0].equivalent);
            assert!(!receipt.dirac_witnesses[0].fallback_to_baseline);
            assert!(
                receipt.dirac_witnesses[0].contracted_cost
                    < receipt.dirac_witnesses[0].original_cost
            );
            assert!(!receipt.tear_set.tear_nodes.is_empty());

            let gate = CancelGate::new();
            let pool = ArenaPool::new(ArenaConfig::default());
            pool.scope(|arena| {
                let cx = Cx::new(
                    &gate,
                    arena,
                    StreamKey {
                        seed: 0xA2,
                        kernel_id: 0,
                        tile: 0,
                        iteration: 0,
                    },
                    Budget::unlimited(),
                    ExecMode::Deterministic,
                );
                for _ in 0..10 {
                    sys.step(dt, &cx).unwrap();
                }
            });
            let h0 = 0.5 * 2.0 * 16.0 + 0.5 * 100.0 * 0.04;
            let audit = audit_metriplectic_ledger(sys.ledger(), h0, 1.0);
            assert!(
                audit.laws_satisfied,
                "dt={dt}: First/Second Law violated: {audit:?}"
            );
            assert!(
                audit.entropy_generated_j_per_k > 0.0,
                "dt={dt}: damper dissipation must produce strictly positive entropy"
            );
        }
    }
}
