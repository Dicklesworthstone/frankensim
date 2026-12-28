//! # fs-phs — port-Hamiltonian systems
//!
//! Structural passivity: `dx/dt = (J - R) grad H(x) + G u`,
//! `y = G^T grad H(x)` with `J` skew-symmetric and `R` symmetric
//! positive semidefinite. Passivity is then a property of the
//! FORMULATION — `dH/dt = -gradH^T R gradH + u^T y <= u^T y` — not of
//! an audit after the fact, and ANY power-conjugate interconnection of
//! such systems is again passive by construction.
//!
//! Memoryless dissipative ports ([`bernoulli_volume_flow`],
//! [`quasistatic_aperture_opening`]) are first-class: a valve, a
//! vocal fold, a leaflet, and a beating reed are the same jet plus a 1-DOF
//! [`mass_spring_damper`] or its quasistatic reduction.
//!
//! Three pillars:
//! - **Admission**: `J`/`R` structure is verified at construction
//!   (skewness bound, symmetric eigenvalue check for `R >= 0`) and
//!   re-verified after every composition. No false passivity: refuse,
//!   never repair silently.
//! - **Gonzalez discrete gradients** ([`step`]): the midpoint discrete
//!   gradient satisfies `dg . (x1 - x0) = H(x1) - H(x0)` IDENTICALLY,
//!   so the discrete energy balance
//!   `H1 - H0 = -dt dg^T R dg + dt u^T y` holds exactly (to solver
//!   tolerance) for ANY storage — quadratic or not, damped or driven.
//!   Order 2 (the Gonzalez midpoint choice is pinned; see
//!   [`discrete_gradient`]).
//! - **Structure preservation**: power-preserving interconnection
//!   ([`interconnect`]) and Galerkin reduction ([`reduce_galerkin`])
//!   return systems in the same admitted form.
//!
//! The independent runtime check is the SUPPLY-RATE audit
//! ([`StepRecord::supply_defect`]): `H1 - H0 - dt u^T y <= 0` must
//! hold for a passive system; a symmetrized `J` or sign-flipped `R`
//! smuggled past admission (via [`PortHamiltonian::from_raw_parts`])
//! violates it observably — that is the mutation battery's job.
//!
//! DEFERRED (recorded, v1 is ODE-form): constrained/DAE Dirac
//! structures (rigid interconnection, Kirchhoff laws) wait for their
//! first consumer; fs-time strategy wiring lives with fs-time (L3,
//! above this crate).

// Dense row-major matrix kernels index by (row, col) throughout;
// iterator rewrites of these loops obscure the algebra (same call the
// other numerical crates made — fs-spectral, fs-sos, fs-tropical).
#![allow(clippy::needless_range_loop)]

use fs_la::factor::lu;

/// Original consistent-mass mechanics with nonproportional and Maxwell loss.
pub mod mechanical;

/// Sparse port-Hamiltonian operators for blocks too large for dense storage.
pub mod sparse;

/// Opt-in exact linear evolution and frequency-matched discrete gradients.
pub mod linear_exact;
/// Continuous AC response of complete linear ODE and constrained DAE systems.
pub mod harmonic;
/// Photovoltaic modules: a single-diode circuit fitted to a datasheet.
pub mod pv;
/// Work-conjugate physical coupling of complete subsystems on different clocks.
pub mod multirate;
/// Complete reciprocal physical power-port composition.
mod interconnection;
pub use interconnection::{InterconnectionBudget, interconnect_mapped};
mod modal_bank;
pub use modal_bank::{
    modal_bank_ports_with_damping_matrix, modal_bank_ports_with_damping_rates,
    modal_bank_with_damping_matrix, modal_bank_with_damping_rates,
};
mod vector_field;
pub(crate) use vector_field::port_input_row;
mod parameter;
pub use parameter::{PhsStructureParameterDirection, PreparedPhsParameterDirection};
/// Physical outlet volume flow on the original acoustic-chain state.
pub mod acoustic_outlet;

/// Prepared collective lossless exchange of normalized coordinate banks.
pub mod port_exchange;
pub use port_exchange::{PortExchangeBudget, PortExchangeRecord, PreparedPortExchange};

mod prepared;
pub use prepared::{NonlinearPortPower, PreparedStepError, PreparedStepRecord, StepWorkspace};
mod newton;
use fs_math::c64::C64;
use fs_math::det;
mod relaxation_map;
pub mod rms;
mod port_conductance;
pub use relaxation_map::{
    LogarithmicStrainMap, MappedRelaxationBranch, RelaxationStrainDiscreteGradient,
    RelaxationStrainMap, quadratic_strain_midpoint_energy_remainder,
};

mod gap_flow;
pub use gap_flow::{GapFlowError, GapFlowLaw};
use relaxation_map::RelaxationCoupling;
pub use newton::{
    NewtonSite, SolveBudget, SolveCertificate, admit_default_newton_iterate, admit_newton_iterate,
    arithmetic_rounding_floor,
};

pub mod genset;
pub mod wound_field;
mod zk;
pub use zk::{
    MAX_ZK_DIFFUSIVE_POLES, ZK_MAX_SHEAR, ZK_MIN_SHEAR, ZK_SERIES_SWITCH, ZkDiffusive,
    ZkDiffusiveBasis, ZkDiffusiveTerm, zk_one_minus_f, zwikker_kosten_f,
};

/// A storage-owned symmetric discrete gradient of the ORIGINAL Hamiltonian.
///
/// The rule must account for every stored-energy contribution, satisfy
/// `e(a,b).(b-a) = H(b)-H(a)` and agree with the analytic effort at coincidence.
/// It may preserve physical component work that a global Gonzalez correction
/// cannot distinguish. Callbacks are read-only and allocation-free; invalid
/// source support or unrepresentable arithmetic must produce nonfinite output.
pub trait ConstitutiveDiscreteGradient {
    /// Complete effort at the two endpoints and their represented midpoint.
    fn evaluate(&self, a: &[f64], b: &[f64], midpoint: &[f64], out: &mut [f64]);

    /// Derivative of THIS rule with respect to `b`, applied to `direction`.
    ///
    /// Return false when an analytic action is unavailable. Newton may use
    /// bounded residual probes; explicitly analytic prepared execution refuses
    /// rather than substituting a Gonzalez or midpoint tangent. At a source
    /// kink the owner must document any chosen one-sided Newton representative.
    fn end_jacobian_action(
        &self, _a: &[f64], _b: &[f64], _direction: &[f64], _out: &mut [f64],
    ) -> bool { false }
}

/// Continuous directional derivative of the ORIGINAL storage effort law.
///
/// This capability belongs to the same storage that supplies the Hamiltonian
/// and gradient, so composition and boxing retain the complete physical law.
/// It includes every nonlinear and material-memory contribution in the original
/// coordinate order and units. It is neither a discrete-gradient endpoint
/// Jacobian nor a quadratic approximation to a nonlinear Hamiltonian.
pub trait ContinuousStorageTangent {
    /// Write `D(gradient H)(state) * direction` into every output component.
    ///
    /// Inputs and output must have the complete storage dimension. Return false
    /// for invalid/nonfinite inputs, unsupported source states or unrepresentable
    /// arithmetic. Success requires complete finite output. A declared action
    /// that refuses must not silently switch to numerical differentiation.
    /// Evaluation is deterministic and read-only; the owner documents its work
    /// and scratch requirements. On refusal, output contents are unspecified.
    fn apply(&self, state: &[f64], direction: &[f64], out: &mut [f64]) -> bool;
}

/// Energy storage: the Hamiltonian and its exact gradient.
///
/// Implementations supply ANALYTIC gradients; the discrete-gradient
/// integrator turns them into exact discrete energy accounting.
pub trait Storage {
    /// Optional cold duplicate of an immutable shared law. This does not copy
    /// an evolving state. The default asks the composition owner to establish
    /// sharing once; wrappers return another handle to avoid nested callbacks
    /// when numerical caches are prepared repeatedly.
    fn shared_clone(&self) -> Option<Box<dyn Storage>> { None }

    /// `H(x)` — total stored energy, joules.
    fn hamiltonian(&self, x: &[f64]) -> f64;

    /// Optional absolute roundoff error bound [J] for evaluating `hamiltonian`
    /// at this state, including every stored-energy term and any energy datum.
    ///
    /// A declared bound must be finite and nonnegative. It comes from the
    /// source's evaluation arithmetic and absolute term magnitudes, never an
    /// observed energy-balance defect, source work or solver residual. Consumers
    /// must validate the bound before using it. It does not relax independent
    /// physical energy or passivity admission.
    ///
    /// `None` supplies no additional allowance beyond a consumer's ordinary
    /// arithmetic bound. Owners whose Hamiltonian evaluation cancels large
    /// internal terms must declare a sufficient bound for endpoint audits.
    /// Like the storage law, this callback is deterministic and read-only;
    /// prepared execution retains the owner's allocation behavior.
    fn energy_evaluation_error_bound_j(&self, _state: &[f64]) -> Option<f64> {
        None
    }

    /// `grad H(x)` into `out` (efforts).
    fn gradient(&self, x: &[f64], out: &mut [f64]);

    /// Optional complete continuous derivative of this storage's original
    /// gradient. `None` leaves this capability unavailable; a consumer can still
    /// use separately declared COMPLETE exact-quadratic metadata. A quadratic
    /// part alone is insufficient. Supported actions survive `Box<dyn Storage>`.
    fn continuous_tangent(&self) -> Option<&dyn ContinuousStorageTangent> { None }

    /// Optional complete constitutive discrete gradient. The default retains
    /// the canonical Gonzalez rule. Independent energy accounting still uses
    /// the original Hamiltonian and its stable remainder, never port work.
    fn discrete_gradient_rule(&self) -> Option<&dyn ConstitutiveDiscreteGradient> { None }

    /// Optional numerical magnitude of a stored coordinate in its OWN units,
    /// used only to size finite-difference probes. A bounded constitutive owner
    /// can supply its actual charge/flux support instead of a dimensionless
    /// unit-sized probe. Values must be finite and positive. This neither
    /// rescales physical state nor relaxes tolerances or source-domain checks.
    fn coordinate_scale(&self, _coordinate: usize) -> Option<f64> { None }

    /// Explicit quadratic part in the original state order. `None` refuses
    /// automatic splitting; numerical gradient probes never establish linearity.
    fn quadratic_part(&self) -> Option<linear_exact::QuadraticPart> {
        None
    }

    /// Borrow an exact quadratic Q for allocation-free residual-resolution bounds.
    /// `None` when a nonzero remainder exists or no contiguous view is available.
    /// The matrix has the same symmetric PSD semantics as `QuadraticStorage`.
    fn exact_quadratic_matrix(&self) -> Option<&[f64]> {
        None
    }

    /// Optional cancellation-stable evaluation of the Gonzalez numerator
    /// `H(b)-H(a)-gradient(midpoint).(b-a)`, with the supplied componentwise
    /// midpoint. This is the SAME energy remainder, not a modified potential,
    /// approximate midpoint gradient or algebraic admission allowance.
    ///
    /// Return `None` unless every stored-energy contribution is accounted for.
    /// The default retains the original endpoint-energy subtraction. Callbacks
    /// must be read-only and allocation-free for prepared stepping. An analytic
    /// Newton tangent must use the same numerator as the residual.
    fn midpoint_energy_remainder(&self, _a: &[f64], _b: &[f64], _midpoint: &[f64]) -> Option<f64> {
        None
    }

    /// Appends to `words` the bits of everything this storage is, and returns
    /// true: enough that two storages with the same words return the same
    /// value from every method of this trait. Returns false, appending
    /// nothing, where the storage cannot say that; that is the default. A
    /// caller that tells one system from another by such words (a snapshot's
    /// identity) then has none for a system on this storage. An exact
    /// quadratic part is not enough to return true: a storage may still add
    /// a constant to its energy or declare its own evaluation error bound.
    /// The words start with one that names the kind of storage, so that no
    /// two kinds write the same words. A wrapper that forwards its methods
    /// to another storage must forward this one too, or it has no identity.
    fn identity_words(&self, _words: &mut Vec<u64>) -> bool {
        false
    }
}

/// Quadratic storage `H = x^T Q x / 2` with `Q` symmetric PSD
/// (row-major, verified at construction).
///
/// The evaluations visit only the columns where `Q` or `Q^T` is non-zero, in
/// ascending order. A skipped term is a signed zero for a finite state, and
/// the sums start at `+0.0`, which no exact cancellation can turn negative,
/// so every result is bit-identical to the dense row sums. They differ only
/// for a non-finite state entry in a column `Q` stores nothing in.
#[derive(Debug, Clone, PartialEq)]
pub struct QuadraticStorage {
    n: usize,
    q: Vec<f64>,
    // Row `i`'s non-zero columns are `cols[starts[i]..starts[i + 1]]`.
    starts: Vec<usize>,
    cols: Vec<usize>,
}

impl QuadraticStorage {
    /// Admit a symmetric PSD `Q` (row-major `n x n`).
    ///
    /// # Errors
    /// [`PhsError::NotSymmetric`] / [`PhsError::NotPsd`].
    pub fn new(q: Vec<f64>, n: usize) -> Result<Self, PhsError> {
        require_symmetric(&q, n, "Q")?;
        require_psd(&q, n, "Q")?;
        Ok(QuadraticStorage::admitted(q, n))
    }

    // An already admitted `Q` with its pattern: the union of the patterns of
    // `Q` and `Q^T`, since the remainder reads both and admission tolerates a
    // tiny asymmetry.
    pub(crate) fn admitted(q: Vec<f64>, n: usize) -> Self {
        let mut starts = Vec::with_capacity(n + 1);
        let mut cols = Vec::new();
        starts.push(0);
        for i in 0..n {
            cols.extend((0..n).filter(|&j| q[i * n + j] != 0.0 || q[j * n + i] != 0.0));
            starts.push(cols.len());
        }
        QuadraticStorage { n, q, starts, cols }
    }

    fn row_cols(&self, i: usize) -> &[usize] {
        &self.cols[self.starts[i]..self.starts[i + 1]]
    }

    /// The stiffness/compliance matrix (row-major).
    #[must_use]
    pub fn matrix(&self) -> &[f64] {
        &self.q
    }

    // The original quadratic energy's mean effort, including represented
    // midpoint rounding and the tiny matrix asymmetry allowed by admission.
    // Keep reciprocal off-diagonal energy together instead of splitting it
    // among coordinates or assigning another component's nonlinear work here.
    fn mean_gradient(&self, a: &[f64], b: &[f64], mid: &[f64], out: &mut [f64]) {
        self.gradient(mid, out);
        for (i, value) in out.iter_mut().enumerate().take(self.n) {
            let mut correction = 0.0;
            for &j in self.row_cols(i) {
                let qij = self.q[i * self.n + j];
                let qji = self.q[j * self.n + i];
                let offset = (a[j] - mid[j]) + (b[j] - mid[j]);
                correction += (0.25 * qij + 0.25 * qji) * offset
                    + (0.5 * qji - 0.5 * qij) * mid[j];
            }
            *value += correction;
        }
    }

    fn mean_end_jacobian_action(&self, direction: &[f64], out: &mut [f64]) {
        for (i, value) in out.iter_mut().enumerate().take(self.n) {
            *value = self.row_cols(i).iter().map(|&j| {
                (0.25 * self.q[i * self.n + j] + 0.25 * self.q[j * self.n + i])
                    * direction[j]
            }).sum();
        }
    }
}

impl Storage for QuadraticStorage {
    fn continuous_tangent(&self) -> Option<&dyn ContinuousStorageTangent> { Some(self) }

    fn midpoint_energy_remainder(&self, a: &[f64], b: &[f64], mid: &[f64]) -> Option<f64> {
        // `quadratic_midpoint_remainder` over the stored columns.
        let n = self.n;
        let mut remainder = 0.0;
        for i in 0..n {
            let mut row = 0.0;
            for &j in self.row_cols(i) {
                let qij = self.q[i * n + j];
                let qji = self.q[j * n + i];
                let offset = (a[j] - mid[j]) + (b[j] - mid[j]);
                row += (0.25 * qij + 0.25 * qji) * offset
                    + (0.5 * qji - 0.5 * qij) * mid[j];
            }
            remainder += (b[i] - a[i]) * row;
        }
        Some(remainder)
    }

    fn exact_quadratic_matrix(&self) -> Option<&[f64]> {
        Some(&self.q)
    }

    fn quadratic_part(&self) -> Option<linear_exact::QuadraticPart> {
        Some(linear_exact::QuadraticPart { matrix: self.q.clone(), exact: true })
    }

    /// A word for this kind of storage, the size, then every entry of `Q`.
    /// Every method of this storage reads only the last two and the sparsity
    /// pattern, and it keeps the trait's defaults for the rest (no
    /// evaluation error bound, no discrete gradient rule, no coordinate
    /// scale).
    fn identity_words(&self, words: &mut Vec<u64>) -> bool {
        let Self {
            n,
            q,
            // Derived from `q`: where row `i`'s non-zero columns start.
            starts: _,
            // Derived from `q`: the non-zero columns of `Q` and `Q^T`, by
            // `admitted`, the one place a storage is built.
            cols: _,
        } = self;
        words.extend([u64::from_le_bytes(*b"quadrati"), *n as u64]);
        words.extend(q.iter().map(|entry| entry.to_bits()));
        true
    }

    fn hamiltonian(&self, x: &[f64]) -> f64 {
        let mut acc = 0.0;
        for i in 0..self.n {
            let mut row = 0.0;
            for &j in self.row_cols(i) {
                row += self.q[i * self.n + j] * x[j];
            }
            acc += x[i] * row;
        }
        0.5 * acc
    }

    fn gradient(&self, x: &[f64], out: &mut [f64]) {
        for i in 0..self.n {
            let mut row = 0.0;
            for &j in self.row_cols(i) {
                row += self.q[i * self.n + j] * x[j];
            }
            out[i] = row;
        }
    }
}

impl ContinuousStorageTangent for QuadraticStorage {
    fn apply(&self, state: &[f64], direction: &[f64], out: &mut [f64]) -> bool {
        if state.len() != self.n || direction.len() != self.n || out.len() != self.n
            || state.iter().chain(direction).any(|value| !value.is_finite())
        { return false; }
        // The original Q, including admitted roundoff asymmetry and its sparse
        // row traversal, is the exact derivative of the coded effort law.
        self.gradient(direction, out);
        out.iter().all(|value| value.is_finite())
    }
}

// Shared by original quadratic storage and the declared frequency-matching
// correction. No matrix allocation or repeated positive-semidefinite admission.
fn quadratic_midpoint_remainder(q: &[f64], a: &[f64], b: &[f64], mid: &[f64]) -> f64 {
    // Evaluate H(b)-H(a)-gradH(mid)·(b-a) without subtracting endpoint
    // energies. Retain represented-midpoint rounding and admitted tiny
    // matrix asymmetry. Scale coefficients before sums to avoid overflow.
    let n = a.len();
    let mut remainder = 0.0;
    for i in 0..n {
        let mut row = 0.0;
        for j in 0..n {
            let qij = q[i * n + j];
            let qji = q[j * n + i];
            let offset = (a[j] - mid[j]) + (b[j] - mid[j]);
            row += (0.25 * qij + 0.25 * qji) * offset
                + (0.5 * qji - 0.5 * qij) * mid[j];
        }
        remainder += (b[i] - a[i]) * row;
    }
    remainder
}

/// Separable non-quadratic storage: `H = sum_i h_i(x_i)` with per-state
/// scalar laws — the shape nonlinear springs and nonlinear
/// capacitors take.
pub struct SeparableStorage {
    laws: Vec<ScalarLaw>,
}

/// One scalar energy law `h(x)` with analytic derivative.
pub struct ScalarLaw {
    /// Energy `h(x)`.
    pub h: fn(f64) -> f64,
    /// Derivative `h'(x)`.
    pub dh: fn(f64) -> f64,
}

impl SeparableStorage {
    /// Build from per-state laws.
    #[must_use]
    pub fn new(laws: Vec<ScalarLaw>) -> Self {
        SeparableStorage { laws }
    }
}

impl Storage for SeparableStorage {
    fn hamiltonian(&self, x: &[f64]) -> f64 {
        self.laws.iter().zip(x).map(|(l, &xi)| (l.h)(xi)).sum()
    }

    fn gradient(&self, x: &[f64], out: &mut [f64]) {
        for ((l, &xi), o) in self.laws.iter().zip(x).zip(out.iter_mut()) {
            *o = (l.dh)(xi);
        }
    }
}

/// Direct sum of two storages over a state split (interconnection and
/// reduction compose through this).
pub struct SumStorage {
    /// Left storage and its state dimension.
    pub a: (Box<dyn Storage>, usize),
    /// Right storage and its state dimension.
    pub b: (Box<dyn Storage>, usize),
}

impl Storage for SumStorage {
    fn continuous_tangent(&self) -> Option<&dyn ContinuousStorageTangent> {
        (self.a.0.continuous_tangent().is_some()
            && self.b.0.continuous_tangent().is_some()).then_some(self)
    }

    fn discrete_gradient_rule(&self) -> Option<&dyn ConstitutiveDiscreteGradient> {
        (self.a.0.discrete_gradient_rule().is_some()
            || self.b.0.discrete_gradient_rule().is_some()).then_some(self)
    }

    fn coordinate_scale(&self, coordinate: usize) -> Option<f64> {
        if coordinate < self.a.1 { self.a.0.coordinate_scale(coordinate) }
        else { self.b.0.coordinate_scale(coordinate - self.a.1) }
    }

    fn midpoint_energy_remainder(&self, a: &[f64], b: &[f64], mid: &[f64]) -> Option<f64> {
        let na = self.a.1;
        let left = self.a.0.midpoint_energy_remainder(&a[..na], &b[..na], &mid[..na])?;
        let right = self.b.0.midpoint_energy_remainder(&a[na..], &b[na..], &mid[na..])?;
        Some(left + right)
    }

    fn quadratic_part(&self) -> Option<linear_exact::QuadraticPart> {
        let a = self.a.0.quadratic_part()?;
        let b = self.b.0.quadratic_part()?;
        let (na, nb) = (self.a.1, self.b.1);
        let n = na.checked_add(nb)?;
        if a.matrix.len() != na.checked_mul(na)? || b.matrix.len() != nb.checked_mul(nb)? {
            return None;
        }
        let mut matrix = vec![0.0; n.checked_mul(n)?];
        for i in 0..na {
            matrix[i*n..i*n+na].copy_from_slice(&a.matrix[i*na..(i+1)*na]);
        }
        for i in 0..nb {
            matrix[(na+i)*n+na..(na+i+1)*n].copy_from_slice(&b.matrix[i*nb..(i+1)*nb]);
        }
        Some(linear_exact::QuadraticPart { matrix, exact: a.exact && b.exact })
    }

    fn hamiltonian(&self, x: &[f64]) -> f64 {
        let na = self.a.1;
        self.a.0.hamiltonian(&x[..na]) + self.b.0.hamiltonian(&x[na..])
    }

    fn gradient(&self, x: &[f64], out: &mut [f64]) {
        let na = self.a.1;
        self.a.0.gradient(&x[..na], &mut out[..na]);
        self.b.0.gradient(&x[na..], &mut out[na..]);
    }
}

impl ContinuousStorageTangent for SumStorage {
    fn apply(&self, state: &[f64], direction: &[f64], out: &mut [f64]) -> bool {
        let Some(n) = self.a.1.checked_add(self.b.1) else { return false; };
        if state.len() != n || direction.len() != n || out.len() != n
            || state.iter().chain(direction).any(|value| !value.is_finite())
        { return false; }
        let (Some(a), Some(b)) = (self.a.0.continuous_tangent(), self.b.0.continuous_tangent())
            else { return false; };
        let na = self.a.1;
        out.fill(f64::NAN);
        a.apply(&state[..na], &direction[..na], &mut out[..na])
            && b.apply(&state[na..], &direction[na..], &mut out[na..])
            && out.iter().all(|value| value.is_finite())
    }
}

impl ConstitutiveDiscreteGradient for SumStorage {
    fn evaluate(&self, a: &[f64], b: &[f64], mid: &[f64], out: &mut [f64]) {
        let na = self.a.1;
        discrete_gradient_from_midpoint_unchecked(self.a.0.as_ref(),
            &a[..na], &b[..na], &mid[..na], &mut out[..na], na);
        discrete_gradient_from_midpoint_unchecked(self.b.0.as_ref(),
            &a[na..], &b[na..], &mid[na..], &mut out[na..], self.b.1);
    }

    fn end_jacobian_action(
        &self, a: &[f64], b: &[f64], direction: &[f64], out: &mut [f64],
    ) -> bool {
        let na = self.a.1;
        component_end_jacobian_action(self.a.0.as_ref(), &a[..na], &b[..na],
            &direction[..na], &mut out[..na])
            && component_end_jacobian_action(self.b.0.as_ref(), &a[na..], &b[na..],
                &direction[na..], &mut out[na..])
    }
}

// A direct sum retains each declared rule. An unchanged, exactly symmetric
// quadratic sibling has its original midpoint action. A Gonzalez sibling that
// exposes its continuous storage tangent differentiates the exact Gonzalez
// discrete gradient in place; unlabeled Gonzalez laws retain finite-difference
// execution instead of inventing an analytic tangent.
fn component_end_jacobian_action(
    storage: &dyn Storage, a: &[f64], b: &[f64], direction: &[f64], out: &mut [f64],
) -> bool {
    if let Some(rule) = storage.discrete_gradient_rule() {
        return rule.end_jacobian_action(a, b, direction, out);
    }
    if let Some(q) = storage.exact_quadratic_matrix() {
        let n = a.len();
        if q.len() != n * n {
            return false;
        }
        for i in 0..n {
            for j in 0..n {
                if q[i * n + j] != q[j * n + i] {
                    return false;
                }
            }
            out[i] = (0..n).map(|j| 0.5 * q[i * n + j] * direction[j]).sum();
        }
        return out.iter().all(|value| value.is_finite());
    }
    let Some(tangent) = storage.continuous_tangent() else {
        return false;
    };
    let n = a.len();
    if b.len() != n
        || direction.len() != n
        || out.len() != n
        || a.iter()
            .chain(b)
            .chain(direction)
            .any(|value| !value.is_finite())
    {
        return false;
    }
    let mut mid_stack = [0.0; 64];
    let mut gm_stack = [0.0; 64];
    let mut gb_stack = [0.0; 64];
    let mut mid_heap;
    let mut gm_heap;
    let mut gb_heap;
    let (mid, gm, gb): (&mut [f64], &mut [f64], &mut [f64]) = if n <= 64 {
        (&mut mid_stack[..n], &mut gm_stack[..n], &mut gb_stack[..n])
    } else {
        mid_heap = vec![0.0; n];
        gm_heap = vec![0.0; n];
        gb_heap = vec![0.0; n];
        (&mut mid_heap, &mut gm_heap, &mut gb_heap)
    };
    let mut length2 = 0.0;
    let mut state_scale = f64::MIN_POSITIVE;
    for i in 0..n {
        mid[i] = f64::midpoint(a[i], b[i]);
        let dx = b[i] - a[i];
        length2 += dx * dx;
        state_scale = state_scale.max(a[i].abs()).max(b[i].abs());
    }
    out.fill(0.0);
    if !tangent.apply(mid, direction, out) || out.iter().any(|value| !value.is_finite()) {
        return false;
    }
    let represented = length2 > 0.0 && length2.is_finite();
    let remainder = if represented {
        storage.midpoint_energy_remainder(a, b, mid)
    } else {
        None
    };
    let floor = 1.0e-14 * state_scale;
    let corrected = represented && (remainder.is_some() || length2 > floor * floor);
    if !corrected {
        for value in out.iter_mut() {
            *value *= 0.5;
        }
        return out.iter().all(|value| value.is_finite());
    }
    storage.gradient(mid, gm);
    storage.gradient(b, gb);
    if gm.iter().chain(gb.iter()).any(|value| !value.is_finite()) {
        return false;
    }
    let mid_dot: f64 = gm
        .iter()
        .zip(a)
        .zip(b)
        .map(|((&g, &ai), &bi)| g * (bi - ai))
        .sum();
    let rem =
        remainder.unwrap_or_else(|| storage.hamiltonian(b) - storage.hamiltonian(a) - mid_dot);
    let alpha = rem / length2;
    if !alpha.is_finite() {
        return false;
    }
    let mut h_dot = 0.0;
    let mut dg_dot_v = 0.0;
    let mut dx_dot_v = 0.0;
    for i in 0..n {
        let dx = b[i] - a[i];
        h_dot += out[i] * dx;
        dg_dot_v += (gb[i] - gm[i]) * direction[i];
        dx_dot_v += dx * direction[i];
    }
    let derivative = (dg_dot_v - 0.5 * h_dot - 2.0 * alpha * dx_dot_v) / length2;
    if !derivative.is_finite() {
        return false;
    }
    for i in 0..n {
        out[i] = 0.5 * out[i] + (b[i] - a[i]) * derivative + alpha * direction[i];
    }
    out.iter().all(|value| value.is_finite())
}

/// Typed refusal.
#[derive(Debug, Clone, PartialEq)]
pub enum PhsError {
    /// A non-exact render block exceeded its one-cent temporal band.
    TimeResolution(linear_exact::ResolvedBandError),
    /// Frequency matching crosses the caller's band or the tangent pole.
    FrequencyMatchUnadmitted {
        /// Largest angular frequency times step [rad].
        omega_dt: f64,
    },
    /// Explicit split capacity, storage support, or represented arithmetic failed.
    LinearSplitBudget {
        /// Refused work or unsupported storage.
        what: &'static str,
    },
    /// A structure matrix is not (skew-)symmetric within tolerance.
    NotSymmetric {
        /// Which matrix.
        what: &'static str,
    },
    /// `R` (or `Q`) has a negative eigenvalue beyond tolerance.
    NotPsd {
        /// Which matrix.
        what: &'static str,
    },
    /// A named domain, resolution or convergence refusal. Not a statement about definiteness.
    Unadmitted {
        /// What was refused, in full.
        what: &'static str,
    },
    /// Dimension mismatch between parts.
    Dimension {
        /// What disagreed.
        what: &'static str,
    },
    /// A descriptor evaluation left finite storage support or arithmetic.
    DescriptorDomain {
        /// Refused evaluation, probe, update, or ledger.
        what: &'static str,
    },
    /// A Maxwell memory branch has invalid or unrepresentable coefficients.
    RelaxationParameters,
    /// The implicit step's Newton iteration exhausted its budget.
    NewtonStalled {
        /// Residual norm at exhaustion.
        residual: f64,
    },
    /// Candidate did not satisfy its declared algebraic ceiling.
    NewtonRefused {
        /// Site, observed residual, budgets, floor and iteration counts.
        certificate: SolveCertificate,
    },
    /// An explicit request is tighter than evaluated arithmetic can resolve.
    BudgetBelowRoundingFloor {
        /// Both the requested ceiling and computed floor are retained.
        certificate: SolveCertificate,
    },
    /// Port pairing indices out of range or duplicated.
    BadPortPairing,
    /// The eigenvalue admission solve failed.
    Eigen,
}

impl core::fmt::Display for PhsError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            PhsError::TimeResolution(error) => core::fmt::Display::fmt(error,f),
            PhsError::FrequencyMatchUnadmitted { omega_dt } => write!(f,
                "frequency matching refuses omega*dt={omega_dt}; require the declared band and omega*dt < pi"),
            PhsError::LinearSplitBudget { what } => write!(f, "linear split refused: {what}"),
            PhsError::NotSymmetric { what } => write!(f, "{what} violates its symmetry class"),
            PhsError::NotPsd { what } => write!(f, "{what} is not positive semidefinite"),
            PhsError::Unadmitted { what } => write!(f, "refused: {what}"),
            PhsError::Dimension { what } => write!(f, "dimension mismatch: {what}"),
            PhsError::DescriptorDomain { what } => write!(f, "descriptor domain refused: {what}"),
            PhsError::RelaxationParameters => write!(
                f,
                "relaxation needs finite nonzero strain coupling, positive stiffness, and a representable positive relaxation rate"
            ),
            PhsError::NewtonStalled { residual } => {
                write!(
                    f,
                    "discrete-gradient Newton stalled at residual {residual:.3e}"
                )
            }
            PhsError::NewtonRefused { certificate } => write!(f,
                "Newton {:?} refused residual {:.3e}: requested {:.3e}, effective {:.3e}, rounding floor {:.3e}, iterations {}",
                certificate.site, certificate.residual, certificate.requested_budget,
                certificate.effective_budget, certificate.rounding_floor, certificate.iterations),
            PhsError::BudgetBelowRoundingFloor { certificate } => write!(f,
                "Newton {:?} requested budget {:.3e} below rounding floor {:.3e}",
                certificate.site, certificate.requested_budget, certificate.rounding_floor),
            PhsError::BadPortPairing => write!(f, "port pairing indices invalid"),
            PhsError::Eigen => write!(f, "eigenvalue admission solve failed"),
        }
    }
}

impl std::error::Error for PhsError {}

const SYM_TOL: f64 = 1.0e-10;
const PSD_TOL: f64 = 1.0e-10;

fn matrix_scale(m: &[f64]) -> f64 {
    // Relative floor, not 1.0: an absolute floor silently loosens
    // admission for small-magnitude (SI-unit) matrices (review
    // finding: R entries ~1e-6 with 100% relative asymmetry admitted).
    m.iter()
        .fold(0.0f64, |a, &v| a.max(v.abs()))
        .max(f64::MIN_POSITIVE)
}

fn require_skew(j: &[f64], n: usize, what: &'static str) -> Result<(), PhsError> {
    let scale = matrix_scale(j);
    for i in 0..n {
        for k in 0..=i {
            if (j[i * n + k] + j[k * n + i]).abs() > SYM_TOL * scale {
                return Err(PhsError::NotSymmetric { what });
            }
        }
    }
    Ok(())
}

fn require_symmetric(r: &[f64], n: usize, what: &'static str) -> Result<(), PhsError> {
    let scale = matrix_scale(r);
    for i in 0..n {
        for k in 0..i {
            if (r[i * n + k] - r[k * n + i]).abs() > SYM_TOL * scale {
                return Err(PhsError::NotSymmetric { what });
            }
        }
    }
    Ok(())
}

fn require_psd(r: &[f64], n: usize, what: &'static str) -> Result<(), PhsError> {
    if n == 0 {
        return Ok(());
    }
    let (values, _vectors) = fs_la::eigen::jacobi_eigh(r, n);
    let scale = matrix_scale(r);
    for &lam in &values {
        if !lam.is_finite() {
            return Err(PhsError::Eigen);
        }
        if lam < -PSD_TOL * scale {
            return Err(PhsError::NotPsd { what });
        }
    }
    Ok(())
}

/// An admitted port-Hamiltonian system.
pub struct PortHamiltonian {
    n: usize,
    m: usize,
    j: FlowMatrix,
    r: FlowMatrix,
    g: Vec<f64>,
    storage: Box<dyn Storage>,
    resistance_witness: Option<ResistanceWitness>,
}

use flow_matrix::{FlowMatrix, FlowRevision};

mod flow_matrix {
    use core::ops::{Deref, DerefMut};
    use core::sync::atomic::{AtomicU64, Ordering::Relaxed};

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) struct FlowRevision {
        identity: u64,
        edits: u64,
    }

    // Preserve the original coefficients. Mutable access invalidates their
    // traversal plan. Exhausting either counter disables reuse.
    pub(super) struct FlowMatrix {
        entries: Vec<f64>,
        revision: Option<FlowRevision>,
    }

    impl FlowMatrix {
        pub(super) fn revision(&self) -> Option<FlowRevision> { self.revision }

        pub(super) fn into_entries(self) -> Vec<f64> { self.entries }
    }

    impl From<Vec<f64>> for FlowMatrix {
        fn from(entries: Vec<f64>) -> Self {
            static NEXT_ID: AtomicU64 = AtomicU64::new(0);
            let revision = NEXT_ID
                .try_update(Relaxed, Relaxed, |id| id.checked_add(1))
                .ok()
                .map(|identity| FlowRevision { identity, edits: 0 });
            Self { entries, revision }
        }
    }

    impl Deref for FlowMatrix {
        type Target = Vec<f64>;

        fn deref(&self) -> &Self::Target { &self.entries }
    }

    impl DerefMut for FlowMatrix {
        fn deref_mut(&mut self) -> &mut Self::Target {
            self.revision = self.revision.and_then(|mut revision| {
                revision.edits = revision.edits.checked_add(1)?;
                Some(revision)
            });
            &mut self.entries
        }
    }
}

/// Positive resistor squares retained by their physical source before summing
/// them into `R`. The exact represented matrix stays beside the checked factor:
/// a witness cannot be reused for a different resistance law.
///
/// This carries source evidence through composition and independent heat
/// accounts; it does not change the admitted resistance or clip its eigenvalues.
#[derive(Clone)]
pub struct ResistanceWitness {
    matrix: Vec<f64>,
    root: Vec<f64>,
}

impl ResistanceWitness {
    /// Preserve the original row-major source squares `rows`: physical power
    /// is `sum_k (rows[k] dot effort)^2`. Every row has `n` entries, and `matrix`
    /// is the source's already assembled `n x n` resistance, left unchanged.
    /// Rectangular factors are compressed by the existing positive QR owner;
    /// exact-zero source rows are omitted before deciding whether compression
    /// is needed. Every represented entry must still pass its componentwise
    /// reconstruction gate, and exact loss nullspaces remain present.
    ///
    /// # Errors
    /// Refuses malformed/nonfinite source data, asymmetric resistance, or a
    /// factor that cannot reconstruct the original matrix within roundoff.
    pub fn try_from_source_rows(
        n: usize, matrix: Vec<f64>, mut rows: Vec<f64>,
    ) -> Result<Self, PhsError> {
        let square = n.checked_mul(n).ok_or(PhsError::Dimension {
            what: "source resistance square extent",
        })?;
        if n == 0 || matrix.len() != square || rows.len() % n != 0
            || matrix.iter().chain(&rows).any(|value| !value.is_finite())
        {
            return Err(PhsError::Dimension {
                what: "finite complete source resistance rows and matrix required",
            });
        }
        require_symmetric(&matrix, n, "source resistance R")?;
        if rows.len() / n > n {
            // An unrelated physical link contributes an exactly zero local row
            // when a complete source is restricted to one dynamical island.
            // Such rows carry no power; their count must not force a previously
            // exact source factor through a numerically different QR route.
            // Keep every nonzero row and its order, including arbitrarily weak
            // losses. The original resistance and its entrywise guard are fixed.
            let mut retained = 0;
            for start in (0..rows.len()).step_by(n) {
                if rows[start..start + n].iter().any(|value| *value != 0.0) {
                    rows.copy_within(start..start + n, retained);
                    retained += n;
                }
            }
            rows.truncate(retained);
        }
        let height = rows.len() / n;
        let root = if height > n {
            linear_exact::positive_heat::compress(&rows, height, n)?
        } else {
            rows.resize(square, 0.0);
            rows
        };
        linear_exact::positive_heat::check_source_resistance_root(&matrix, &root, n)?;
        // Source products can differ by an ulp across the diagonal. Apply the
        // SAME reconstruction gate to the lower triangle too; global symmetry
        // admission alone must not hide an unsupported small matrix entry.
        let mut transpose = matrix.clone();
        for i in 0..n {
            for j in 0..i {
                transpose.swap(i * n + j, j * n + i);
            }
        }
        if transpose != matrix {
            linear_exact::positive_heat::check_source_resistance_root(&transpose, &root, n)?;
        }
        Ok(Self { matrix, root })
    }

    /// The checked factor rows, row-major `n x n` (`n` is the dimension of the
    /// resistance this witness was built for): physical power is
    /// `sum_k (rows[k] dot effort)^2` and `R = rows^T rows` within the
    /// componentwise reconstruction gate the witness passed at construction.
    /// Read-only; a producer composing a larger resistance (a monolithic
    /// reference, a block-diagonal assembly) can stack these rows with its own
    /// source squares and build a new witness from them.
    #[must_use]
    pub fn rows(&self) -> &[f64] {
        &self.root
    }
}

fn compose_resistance_witness(
    systems: &[&PortHamiltonian], n: usize, matrix: &[f64],
) -> Result<Option<ResistanceWitness>, PhsError> {
    if !systems.iter().any(|s| s.resistance_witness.is_some()) { return Ok(None); }
    let mut root = vec![0.0; n*n];
    let mut offset = 0;
    for system in systems {
        let factor = match &system.resistance_witness {
            Some(witness) if witness.matrix == system.r.as_slice() => witness.root.clone(),
            _ => linear_exact::positive_heat::factor_resistance(&system.r, system.n)?,
        };
        for i in 0..system.n {
            root[(offset+i)*n+offset..(offset+i)*n+offset+system.n]
                .copy_from_slice(&factor[i*system.n..(i+1)*system.n]);
        }
        offset += system.n;
    }
    linear_exact::positive_heat::check_resistance_root(matrix, &root, n)?;
    Ok(Some(ResistanceWitness { matrix: matrix.to_vec(), root }))
}

/// One Maxwell relaxation arm acting on `strain = projection dot x`.
/// The caller supplies compatible units: `stiffness * strain²` is energy [J].
#[derive(Debug, Clone)]
pub struct RelaxationBranch {
    /// Linear strain map on the original system state, in its original order.
    pub projection: Vec<f64>,
    /// Positive relaxing stiffness, not the equilibrium stiffness already in H.
    pub stiffness: f64,
    /// Positive relaxation time [s].
    pub relaxation_time_s: f64,
}

struct RelaxationStorage {
    base: Box<dyn Storage>,
    base_dim: usize,
    couplings: Vec<RelaxationCoupling>,
    polynomial: Vec<Option<relaxation_map::constitutive::QuadraticStrainImage>>,
    strain_scratch: Option<core::cell::RefCell<relaxation_map::constitutive::StrainScratch>>,
}

impl Storage for RelaxationStorage {
    fn continuous_tangent(&self) -> Option<&dyn ContinuousStorageTangent> {
        self.base.continuous_tangent().map(|_| self as &dyn ContinuousStorageTangent)
    }

    fn discrete_gradient_rule(&self) -> Option<&dyn ConstitutiveDiscreteGradient> {
        self.has_constitutive_rule().then_some(self)
    }

    fn midpoint_energy_remainder(&self, a: &[f64], b: &[f64], mid: &[f64]) -> Option<f64> {
        let mut remainder = self.base.midpoint_energy_remainder(
            &a[..self.base_dim],
            &b[..self.base_dim],
            &mid[..self.base_dim],
        )?;
        // Mapped arms retain their original scalar strain's remainder below.
        // For a linear arm e = coupling.x - z, the midpoint remainder is
        // (e(b)-e(a)) * (e(a)+e(b)-2*e(mid)) / 2. Form both factors
        // from coordinate increments; large stored material energy must not
        // erase the base's small nonlinear restoring force or energy change.
        // The second factor retains rounding of the represented midpoint.
        for (arm, coupling) in self.couplings.iter().enumerate() {
            if let Some(image) = &self.polynomial[arm] {
                let z = self.base_dim + arm;
                remainder += image.remainder(
                    &a[..self.base_dim], &b[..self.base_dim], &mid[..self.base_dim],
                    a[z], b[z], mid[z], coupling.strain(&mid[..self.base_dim]),
                );
                continue;
            }
            let RelaxationCoupling::Linear(row) = coupling else {
                let z=self.base_dim+arm;
                remainder+=coupling.mapped_remainder(&a[..self.base_dim],&b[..self.base_dim],
                    &mid[..self.base_dim],a[z],b[z],mid[z])?;
                continue;
            };
            let z = self.base_dim + arm;
            let mut change = -(b[z] - a[z]);
            let mut offset = -((a[z] - mid[z]) + (b[z] - mid[z]));
            for (i, &coupling) in row.iter().enumerate() {
                change += coupling * (b[i] - a[i]);
                offset += coupling * ((a[i] - mid[i]) + (b[i] - mid[i]));
            }
            remainder += (0.5 * change) * offset;
        }
        Some(remainder)
    }

    fn quadratic_part(&self) -> Option<linear_exact::QuadraticPart> {
        let base = self.base.quadratic_part()?;
        let n = self.base_dim.checked_add(self.couplings.len())?;
        if base.matrix.len() != self.base_dim.checked_mul(self.base_dim)? {
            return None;
        }
        let mut matrix = vec![0.0; n.checked_mul(n)?];
        for i in 0..self.base_dim {
            for j in 0..self.base_dim {
                matrix[i * n + j] = base.matrix[i * self.base_dim + j];
            }
        }
        let mut exact = base.exact;
        for (arm, coupling) in self.couplings.iter().enumerate() {
            let z = self.base_dim + arm;
            match coupling {
                RelaxationCoupling::Linear(b) => {
                    for i in 0..self.base_dim {
                        for j in 0..self.base_dim {
                            matrix[i * n + j] += b[i] * b[j];
                        }
                        matrix[i * n + z] = -b[i];
                        matrix[z * n + i] = -b[i];
                    }
                }
                RelaxationCoupling::Mapped { strain, scale } => {
                    if !strain.is_quadratic_strain() && strain.discrete_gradient_rule().is_none() {
                        return None;
                    }
                    if let Some(row) = strain.is_quadratic_strain()
                        .then(|| strain.zero_constant_linear_strain()).flatten() {
                        if row.len() != self.base_dim || row.iter().any(|v| !v.is_finite()) {
                            return None;
                        }
                        let b: Vec<_> = row.iter().map(|v| scale * v).collect();
                        if b.iter().any(|v| !v.is_finite())
                            || (row.iter().any(|v| *v != 0.0) && b.iter().all(|v| *v == 0.0))
                        {
                            return None;
                        }
                        // Original zero-constant polynomial row, not a tangent
                        // sampled at a trial state. Keep its COMPLETE Maxwell
                        // dyad and reciprocal mechanical/history cross terms.
                        for i in 0..self.base_dim {
                            for j in 0..self.base_dim {
                                matrix[i * n + j] += b[i] * b[j];
                            }
                            matrix[i * n + z] = -b[i];
                            matrix[z * n + i] = -b[i];
                        }
                    }
                    // Unspecified linear rows keep the previous Q bitwise.
                    // Every nonlinear geometric and history coupling stays
                    // in the ORIGINAL implicit storage and stable work owner.
                    exact = false;
                }
            }
            matrix[z * n + z] = 1.0;
        }
        Some(linear_exact::QuadraticPart { matrix, exact })
    }

    fn hamiltonian(&self, x: &[f64]) -> f64 {
        let mut h = self.base.hamiltonian(&x[..self.base_dim]);
        for (k, coupling) in self.couplings.iter().enumerate() {
            let strain = coupling.strain(&x[..self.base_dim]);
            h += 0.5 * (strain - x[self.base_dim + k]).powi(2);
        }
        h
    }

    fn gradient(&self, x: &[f64], out: &mut [f64]) {
        self.base
            .gradient(&x[..self.base_dim], &mut out[..self.base_dim]);
        let mut scratch = self.strain_scratch.as_ref().map(|s| s.borrow_mut());
        for (k, coupling) in self.couplings.iter().enumerate() {
            let strain = coupling.strain(&x[..self.base_dim]);
            let effort = strain - x[self.base_dim + k];
            if let Some(image) = &self.polynomial[k] {
                for (i, value) in out[..self.base_dim].iter_mut().enumerate() {
                    *value += image.gradient(&x[..self.base_dim], i) * effort;
                }
            } else if let (RelaxationCoupling::Mapped { strain, scale }, Some(scratch))
                = (coupling, scratch.as_mut()) {
                scratch.gradient.fill(f64::NAN);
                strain.gradient(&x[..self.base_dim], &mut scratch.gradient);
                for (value, &gradient) in out[..self.base_dim].iter_mut().zip(&scratch.gradient) {
                    *value += (scale * gradient) * effort;
                }
            } else {
                coupling.add_gradient(&x[..self.base_dim], effort, &mut out[..self.base_dim]);
            }
            out[self.base_dim + k] = -effort;
        }
    }
}

impl PortHamiltonian {
    /// Append Maxwell memory to an admitted system without changing its ports.
    ///
    /// `H_new = H_base + sum (sqrt(k) b.x - z)²/2`, `R_zz = 1/tau`.
    /// Thus `z_dot = (sqrt(k) b.x - z)/tau`, and each arm dissipates
    /// `(sqrt(k) b.x - z)²/tau`. The base H must include only equilibrium
    /// stiffness for these arms. This is the internal-strain formulation, with
    /// `z = sqrt(k) strain_viscous` in energy-normalized coordinates.
    /// Original state entries stay first; one z per arm follows in input order.
    /// Initialize a fully relaxed arm to `sqrt(k) b.x`, or explicitly supply
    /// its history. Zero z means zero prior viscous strain, not a relaxed pluck.
    /// Existing stepping, energy accounting and interconnections apply unchanged.
    ///
    /// # Errors
    /// Refuses incompatible dimensions, nonfinite or nonpositive stiffness/time, and
    /// unrepresentable matrices or relaxation rates. No constitutive data,
    /// applicability domain or material authority is inferred here (L2).
    pub fn with_relaxation_branches(
        self,
        branches: Vec<RelaxationBranch>,
    ) -> Result<Self, PhsError> {
        if branches.is_empty() {
            return Ok(self);
        }
        let error = || PhsError::Dimension {
            what: "relaxation branch state dimensions",
        };
        let mut couplings = Vec::with_capacity(branches.len());
        let mut rates = Vec::with_capacity(branches.len());
        for branch in &branches {
            if branch.projection.len() != self.n {
                return Err(error());
            }
            if !branch.stiffness.is_finite()
                || branch.stiffness <= 0.0
                || !branch.relaxation_time_s.is_finite()
                || branch.relaxation_time_s <= 0.0
            {
                return Err(PhsError::RelaxationParameters);
            }
            let scale = det::sqrt(branch.stiffness);
            // A zero projection is an independent relaxing internal energy
            // coordinate. Complete source tensors can contain such directions;
            // they retain storage and heat without adding mechanical stiffness.
            let b: Vec<f64> = branch.projection.iter().map(|b| b * scale).collect();
            let rate = 1.0 / branch.relaxation_time_s;
            if b.iter().any(|v| !v.is_finite())
                || (branch.projection.iter().any(|v| *v != 0.0)
                    && b.iter().all(|v| *v == 0.0))
                || !rate.is_finite()
                || rate <= 0.0
            {
                return Err(PhsError::RelaxationParameters);
            }
            couplings.push(RelaxationCoupling::Linear(b));
            rates.push(rate);
        }
        self.with_relaxation_couplings(couplings, rates)
    }

    // Both linear and geometrically nonlinear strain maps use this SAME
    // internal-strain storage, matrix extension and resistance witness.
    fn with_relaxation_couplings(self, couplings: Vec<RelaxationCoupling>, rates: Vec<f64>)
        -> Result<Self, PhsError>
    {
        // Cache only explicitly declared global quadratic strain derivatives.
        // Unsupported larger/general maps retain their original callback path.
        let polynomial: Vec<_> = couplings.iter().map(|coupling| match coupling {
            RelaxationCoupling::Mapped { strain, scale } => {
                relaxation_map::constitutive::QuadraticStrainImage::prepare(strain.as_ref(), *scale)
            }
            RelaxationCoupling::Linear(_) => None,
        }).collect();
        let strain_scratch = couplings.iter().zip(&polynomial).any(|(coupling, image)| {
            matches!(coupling, RelaxationCoupling::Mapped { strain, .. }
                if image.is_none() && strain.discrete_gradient_rule().is_some())
        }).then(|| core::cell::RefCell::new(
            relaxation_map::constitutive::StrainScratch::new(self.n),
        ));
        let error = || PhsError::Dimension { what: "relaxation branch state dimensions" };
        let dim = self.n.checked_add(couplings.len()).ok_or_else(error)?;
        let square = dim.checked_mul(dim).ok_or_else(error)?;
        let ports = dim.checked_mul(self.m).ok_or_else(error)?;
        let mut j = vec![0.0; square];
        let mut r = vec![0.0; square];
        let mut g = vec![0.0; ports];
        for row in 0..self.n {
            j[row * dim..row * dim + self.n]
                .copy_from_slice(&self.j[row * self.n..(row + 1) * self.n]);
            r[row * dim..row * dim + self.n]
                .copy_from_slice(&self.r[row * self.n..(row + 1) * self.n]);
            g[row * self.m..(row + 1) * self.m]
                .copy_from_slice(&self.g[row * self.m..(row + 1) * self.m]);
        }
        let mut resistance_witness = compose_resistance_witness(&[&self], dim, &r)?;
        for (k, rate) in rates.into_iter().enumerate() {
            r[(self.n + k) * dim + self.n + k] = rate;
            if let Some(witness) = &mut resistance_witness {
                witness.root[(self.n+k)*dim+self.n+k] = det::sqrt(rate);
            }
        }
        if let Some(witness) = &mut resistance_witness {
            witness.matrix = r.clone();
            linear_exact::positive_heat::check_resistance_root(&r, &witness.root, dim)?;
        }
        let storage = RelaxationStorage {
            base: self.storage,
            base_dim: self.n,
            couplings,
            polynomial,
            strain_scratch,
        };
        let mut system = Self::new(dim, self.m, j, r, g, Box::new(storage))?;
        system.resistance_witness = resistance_witness;
        Ok(system)
    }

    /// Admit a system: `J` (`n x n`, skew), `R` (`n x n`, symmetric
    /// PSD), `G` (`n x m`), all row-major.
    ///
    /// # Errors
    /// [`PhsError`] naming the violated structure property.
    pub fn new(
        n: usize,
        m: usize,
        j: Vec<f64>,
        r: Vec<f64>,
        g: Vec<f64>,
        storage: Box<dyn Storage>,
    ) -> Result<Self, PhsError> {
        if j.len() != n * n || r.len() != n * n || g.len() != n * m {
            return Err(PhsError::Dimension {
                what: "J/R/G sizes vs (n, m)",
            });
        }
        require_skew(&j, n, "J")?;
        require_symmetric(&r, n, "R")?;
        require_psd(&r, n, "R")?;
        Ok(PortHamiltonian {
            n,
            m,
            j: j.into(),
            r: r.into(),
            g,
            storage,
            resistance_witness: None,
        })
    }

    /// Retain checked physical source squares for this system's exact original
    /// resistance. The dynamics, storage and ordinary structural admission are
    /// unchanged. Subsequent physical composition retains the witness.
    ///
    /// # Errors
    /// Refuses a witness whose represented matrix differs from this system's R.
    pub fn with_resistance_witness(mut self, witness: ResistanceWitness) -> Result<Self, PhsError> {
        if witness.matrix != self.r.as_slice() || witness.root.len() != self.n * self.n {
            return Err(PhsError::LinearSplitBudget {
                what: "source witness must match the original system resistance",
            });
        }
        self.resistance_witness = Some(witness);
        Ok(self)
    }

    /// Bypass admission — for mutation batteries and trusted callers
    /// ONLY. The supply-rate audit exists precisely to catch a caller
    /// who violates this trust; nothing else in the crate will.
    #[must_use]
    pub fn from_raw_parts(
        n: usize,
        m: usize,
        j: Vec<f64>,
        r: Vec<f64>,
        g: Vec<f64>,
        storage: Box<dyn Storage>,
    ) -> Self {
        PortHamiltonian {
            n,
            m,
            j: j.into(),
            r: r.into(),
            g,
            storage,
            resistance_witness: None,
        }
    }

    /// State dimension.
    #[must_use]
    pub fn state_dim(&self) -> usize {
        self.n
    }

    /// Port count.
    #[must_use]
    pub fn port_dim(&self) -> usize {
        self.m
    }

    /// Stored energy at `x`.
    #[must_use]
    pub fn hamiltonian(&self, x: &[f64]) -> f64 {
        self.storage.hamiltonian(x)
    }

    /// Original storage's optional absolute Hamiltonian evaluation error [J].
    ///
    /// Forwarded unchanged from [`Storage::energy_evaluation_error_bound_j`].
    /// A consumer must validate that a declared bound is finite and nonnegative
    /// and must not use it to relax independent physical energy admission.
    #[must_use]
    pub fn energy_evaluation_error_bound_j(&self, state: &[f64]) -> Option<f64> {
        self.storage.energy_evaluation_error_bound_j(state)
    }

    /// Port output `y = G^T grad H(x)`.
    #[must_use]
    pub fn output(&self, x: &[f64]) -> Vec<f64> {
        let mut e = vec![0.0; self.n];
        self.storage.gradient(x, &mut e);
        self.output_from_effort(&e)
    }

    fn output_from_effort(&self, e: &[f64]) -> Vec<f64> {
        let mut y = vec![0.0; self.m];
        if self.output_from_effort_into(e, &mut y).is_err() {
            y.fill(f64::NAN);
        }
        y
    }

    /// Contract an already evaluated original effort into `y = G^T effort`.
    ///
    /// This allocation-free owner retains product rounding remainders and
    /// compensated signed sums, so cancelling strong contributions do not
    /// erase a weaker physical mode or harmonic. Only exact-zero map entries
    /// are skipped. The original storage, state and port order are unchanged.
    ///
    /// # Errors
    /// Refuses incomplete/nonfinite efforts, wrong output extent, or an
    /// unrepresentable contraction. On arithmetic refusal `out` is scratch
    /// with unspecified contents; transactional callers publish it only on
    /// success. No arbitrary-precision or overflow-cancellation claim is made.
    pub fn output_from_effort_into(&self, effort: &[f64], out: &mut [f64]) -> Result<(), PhsError> {
        port_outputs_into(self.n, self.m, &self.g, effort, out)
    }

    /// Apply the original input map `G u` without allocating or discarding a
    /// weak excitation between opposing strong port inputs.
    ///
    /// # Errors
    /// Requires complete finite inputs and a state-sized output. Arithmetic
    /// refusal leaves `out` as scratch; callers publish it only on success.
    pub fn input_flow_into(&self, input: &[f64], out: &mut [f64]) -> Result<(), PhsError> {
        port_inputs_into(self.n, self.m, &self.g, input, out)
    }

    /// Apply the complete original flow `J e - R e + G u` to an evaluated
    /// storage effort. All products in a row share one compensated accumulator:
    /// rounding the input forcing before cancelling an internal force can
    /// otherwise remove the entire remaining physical motion.
    ///
    /// This method allocates nothing. It neither evaluates nor replaces the
    /// storage law, and retains the original state and port order.
    ///
    /// # Errors
    /// Refuses incomplete/nonfinite data and unrepresentable arithmetic.
    /// `out` is scratch on refusal; transactional owners publish only success.
    pub fn vector_field_from_effort_into(
        &self, effort: &[f64], input: &[f64], out: &mut [f64],
    ) -> Result<(), PhsError> {
        self.vector_field_with_reaction_from_effort_into(effort, input, &[], &[], out)
    }

    /// Apply `J e - R e + G u - S e_boundary` with ONE final rounding per row.
    /// `reaction_columns` is row-major original-state-by-boundary-port. Signed,
    /// repeated or nonorthogonal physical maps need not coincide with G. The
    /// original J/R/G terms and both words of the opposing port reaction share
    /// the original accumulator; a large returned boundary force therefore
    /// cannot erase a small drive by cancellation with a prematurely rounded
    /// internal field. Empty columns/efforts recover the ordinary field.
    ///
    /// This allocates nothing and supplies no boundary law or passivity witness.
    /// The caller owns its actual source, reciprocal flow and exchanged work.
    /// # Errors
    /// Incomplete/nonfinite original data or unrepresentable arithmetic. `out`
    /// remains scratch on refusal; transactional owners publish only success.
    pub fn vector_field_with_reaction_from_effort_into(
        &self, effort: &[f64], input: &[f64], reaction_columns: &[f64],
        reaction_effort: &[f64], out: &mut [f64],
    ) -> Result<(), PhsError> {
        let ports = reaction_effort.len();
        if effort.len() != self.n || input.len() != self.m || out.len() != self.n
            || self.n.checked_mul(self.m) != Some(self.g.len())
            || self.n.checked_mul(self.n) != Some(self.j.len())
            || self.j.len() != self.r.len()
            || self.n.checked_mul(ports) != Some(reaction_columns.len())
        { return Err(PhsError::Dimension { what: "physical vector field extents" }); }
        if effort.iter().chain(input).chain(reaction_columns).chain(reaction_effort)
            .any(|value| !value.is_finite()) {
            return Err(PhsError::Unadmitted { what: "nonfinite physical vector field input" });
        }
        for (row, value) in out.iter_mut().enumerate() {
            *value = vector_field::row(&self.j[row*self.n..(row+1)*self.n],
                &self.r[row*self.n..(row+1)*self.n], effort,
                &self.g[row*self.m..(row+1)*self.m], input,
                &reaction_columns[row*ports..(row+1)*ports], reaction_effort)
                .ok_or(PhsError::Unadmitted { what: "unrepresentable physical vector field" })?;
        }
        Ok(())
    }

    /// Original supplied power `e^T G u`, retaining both words of each input
    /// contraction until the effort contraction is complete. Reconstructing
    /// work from individually rounded port outputs or forcing entries can
    /// incorrectly turn a finite supplied power into zero.
    ///
    /// # Errors
    /// Refuses incomplete/nonfinite data and unrepresentable products or sums.
    /// The calculation allocates nothing; it is not arbitrary precision.
    pub fn supplied_power_from_effort(&self, effort: &[f64], input: &[f64]) -> Result<f64, PhsError> {
        port_work_sum(self.n, self.m, &self.g, effort, input)?.value()
            .ok_or(PhsError::Unadmitted { what: "unrepresentable physical supplied power" })
    }

    /// Original resistive power `effort^T R effort`, without allocating.
    ///
    /// Both words of each resistance-row contraction survive the final effort
    /// contraction. Opposing modal contributions can otherwise erase a weak
    /// dissipative direction even when the original matrix is positive
    /// semidefinite. This uses the original R, not a fitted factor, absolute
    /// value, clipped eigenvalue or difference of supplied and stored energy.
    ///
    /// # Errors
    /// Refuses incomplete/nonfinite efforts and unrepresentable arithmetic.
    /// This is a two-word numerical contraction, not a positivity certificate
    /// or arbitrary-precision/overflow-cancellation guarantee. A raw-parts
    /// system with active resistance retains its signed power.
    pub fn resistance_power_from_effort(&self, effort: &[f64]) -> Result<f64, PhsError> {
        resistance_power_sum(self.n, &self.r, effort, None)?.value()
            .ok_or(PhsError::Unadmitted { what: "unrepresentable physical resistance power" })
    }

    /// Structure matrices (row-major J, R, G) — read-only views.
    #[must_use]
    pub fn structure(&self) -> (&[f64], &[f64], &[f64]) {
        (&self.j, &self.r, &self.g)
    }

    /// Original storage law and its explicitly declared quadratic part.
    /// Read-only physical composition never infers this law by probing gradients.
    #[must_use]
    pub fn storage(&self) -> &dyn Storage {
        self.storage.as_ref()
    }

    /// The checked source-square witness for this system's exact `R`, when its
    /// producer retained one ([`Self::with_resistance_witness`] or a physical
    /// composition). Read-only; `None` means `R` carries no source factor and
    /// exact flows factor it themselves under the componentwise gate.
    #[must_use]
    pub fn resistance_witness(&self) -> Option<&ResistanceWitness> {
        self.resistance_witness.as_ref()
    }

    /// Appends to `words` the bits of everything this system is, for a caller
    /// that must tell one system from another (a snapshot's identity), and
    /// returns true: the two dimensions; every entry of `J`, `R` and `G`; the
    /// storage's own words ([`Storage::identity_words`]); and the resistance
    /// witness, as a tag and then its matrix and its root.
    ///
    /// Returns false, appending nothing, for a storage that cannot name
    /// itself: words for part of a system would name two systems alike. The
    /// fields are written out by a pattern with no rest.
    pub fn identity_words(&self, words: &mut Vec<u64>) -> bool {
        let Self {
            n,
            m,
            j,
            r,
            g,
            storage,
            resistance_witness,
        } = self;
        let mut stored = Vec::new();
        if !storage.identity_words(&mut stored) {
            return false;
        }
        words.extend([*n as u64, *m as u64]);
        for matrix in [j, r, g] {
            words.push(matrix.len() as u64);
            words.extend(matrix.iter().map(|entry| entry.to_bits()));
        }
        words.push(stored.len() as u64);
        words.append(&mut stored);
        match resistance_witness {
            None => words.push(0),
            Some(ResistanceWitness { matrix, root }) => {
                words.push(1);
                for part in [matrix, root] {
                    words.push(part.len() as u64);
                    words.extend(part.iter().map(|entry| entry.to_bits()));
                }
            }
        }
        true
    }

    /// Effort `∇H(x)` — the co-state used by `y = Gᵀ ∇H`.
    #[must_use]
    pub fn effort(&self, x: &[f64]) -> Vec<f64> {
        let mut e = vec![0.0; self.n];
        self.storage.gradient(x, &mut e);
        e
    }
}

/// Descriptor (implicit) port-Hamiltonian system
/// `E ẋ = (J − R) grad H + G u` with possibly singular `E`.
///
/// The last `n - n_diff` coordinates are algebraic. The composite
/// `J` of a 0-junction is a Dirac structure on the extended space
/// `[x_a, x_b, λ]`.
pub struct DescriptorPortHamiltonian {
    n: usize,
    n_diff: usize,
    m: usize,
    j: Vec<f64>,
    r: Vec<f64>,
    g: Vec<f64>,
    storage: Box<dyn Storage>,
    resistance_witness: Option<ResistanceWitness>,
}

// The caller's energy law never sees algebraic multipliers. Its optional
// quadratic declaration is lifted with an exactly zero algebraic block.
struct DifferentialStorage {
    inner: Box<dyn Storage>,
    n: usize,
    n_diff: usize,
    exact_quadratic: Option<Vec<f64>>,
}

fn pad_differential_matrix(matrix: &[f64], n_diff: usize, n: usize) -> Option<Vec<f64>> {
    if matrix.len() != n_diff.checked_mul(n_diff)? || n_diff > n {
        return None;
    }
    let mut result = vec![0.0; n.checked_mul(n)?];
    for i in 0..n_diff {
        result[i * n..i * n + n_diff]
            .copy_from_slice(&matrix[i * n_diff..(i + 1) * n_diff]);
    }
    Some(result)
}

impl Storage for DifferentialStorage {
    fn discrete_gradient_rule(&self) -> Option<&dyn ConstitutiveDiscreteGradient> {
        self.inner.discrete_gradient_rule().map(|_| self as &dyn ConstitutiveDiscreteGradient)
    }

    fn coordinate_scale(&self, coordinate: usize) -> Option<f64> {
        if coordinate < self.n_diff { self.inner.coordinate_scale(coordinate) } else { None }
    }

    fn hamiltonian(&self, x: &[f64]) -> f64 {
        self.inner.hamiltonian(&x[..self.n_diff])
    }

    fn gradient(&self, x: &[f64], out: &mut [f64]) {
        out.fill(0.0);
        self.inner.gradient(&x[..self.n_diff], &mut out[..self.n_diff]);
    }

    fn exact_quadratic_matrix(&self) -> Option<&[f64]> {
        self.exact_quadratic.as_deref()
    }

    fn quadratic_part(&self) -> Option<linear_exact::QuadraticPart> {
        let part = self.inner.quadratic_part()?;
        Some(linear_exact::QuadraticPart {
            matrix: pad_differential_matrix(&part.matrix, self.n_diff, self.n)?,
            exact: part.exact,
        })
    }

    fn midpoint_energy_remainder(&self, a: &[f64], b: &[f64], mid: &[f64]) -> Option<f64> {
        self.inner.midpoint_energy_remainder(
            &a[..self.n_diff], &b[..self.n_diff], &mid[..self.n_diff],
        )
    }
}

impl ConstitutiveDiscreteGradient for DifferentialStorage {
    fn evaluate(&self, a: &[f64], b: &[f64], mid: &[f64], out: &mut [f64]) {
        out.fill(0.0);
        self.inner.discrete_gradient_rule().expect("declared differential rule").evaluate(
            &a[..self.n_diff], &b[..self.n_diff], &mid[..self.n_diff], &mut out[..self.n_diff],
        );
    }

    fn end_jacobian_action(
        &self, a: &[f64], b: &[f64], direction: &[f64], out: &mut [f64],
    ) -> bool {
        out.fill(0.0);
        self.inner.discrete_gradient_rule().expect("declared differential rule").end_jacobian_action(
            &a[..self.n_diff], &b[..self.n_diff], &direction[..self.n_diff], &mut out[..self.n_diff],
        )
    }
}

impl DescriptorPortHamiltonian {
    /// Admit an implicit system with a leading differential block and trailing
    /// algebraic multipliers. `J` and `R` are full `n x n` matrices; `G` is
    /// `n x m`. All entries must be finite, `J` skew and `R` symmetric PSD.
    ///
    /// The storage receives ONLY the first `n_diff` coordinates. Algebraic
    /// multipliers therefore cannot acquire fictitious energy or contribute to
    /// its analytic gradient. The returned read-only storage lifts this law to
    /// the full state, including a zero algebraic quadratic block when declared.
    ///
    /// This allows material/mechanical energy laws to reuse an assembled
    /// circuit's structure. The caller owns state/port maps, analytic gradient,
    /// source support, initial constraint consistency and physical model limits.
    /// Structural admission does not prove nonlinear uniqueness or stability.
    ///
    /// # Errors
    /// Invalid dimensions, nonfinite matrices, non-skew `J` or non-PSD `R`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        n: usize,
        n_diff: usize,
        m: usize,
        j: Vec<f64>,
        r: Vec<f64>,
        g: Vec<f64>,
        differential_storage: Box<dyn Storage>,
    ) -> Result<Self, PhsError> {
        let square = n.checked_mul(n).ok_or(PhsError::Dimension {
            what: "descriptor matrix dimensions overflow",
        })?;
        let ports = n.checked_mul(m).ok_or(PhsError::Dimension {
            what: "descriptor port dimensions overflow",
        })?;
        if n_diff > n || j.len() != square || r.len() != square || g.len() != ports {
            return Err(PhsError::Dimension { what: "descriptor J/R/G sizes and differential prefix" });
        }
        if j.iter().chain(&r).chain(&g).any(|value| !value.is_finite()) {
            return Err(PhsError::Dimension { what: "descriptor structure must be finite" });
        }
        require_skew(&j, n, "J")?;
        require_symmetric(&r, n, "R")?;
        require_psd(&r, n, "R")?;
        let exact_quadratic = differential_storage.exact_quadratic_matrix()
            .map(|matrix| pad_differential_matrix(matrix, n_diff, n).ok_or(PhsError::Dimension {
                what: "declared differential quadratic matrix size",
            }))
            .transpose()?;
        Ok(Self { n, n_diff, m, j, r, g, resistance_witness: None, storage: Box::new(DifferentialStorage {
            inner: differential_storage, n, n_diff, exact_quadratic,
        }) })
    }

    /// Read-only full structure matrices `(J, R, G)` in the original state and
    /// port order. Coupled owners preserve these stamps under an explicit map.
    #[must_use]
    pub fn structure(&self) -> (&[f64], &[f64], &[f64]) {
        (&self.j, &self.r, &self.g)
    }

    /// Original full-state storage and any explicitly declared quadratic data.
    /// Systems made by [`Self::new`] expose the differential law lifted with
    /// zero algebraic storage; assembled circuits retain their original law.
    #[must_use]
    pub fn storage(&self) -> &dyn Storage {
        self.storage.as_ref()
    }

    /// Differential-state count (the leading block of `E = I`).
    #[must_use]
    pub fn differential_dim(&self) -> usize {
        self.n_diff
    }

    /// Full extended-state count, including multipliers.
    #[must_use]
    pub fn state_dim(&self) -> usize {
        self.n
    }

    /// Port count.
    #[must_use]
    pub fn port_dim(&self) -> usize {
        self.m
    }

    /// Composite Dirac `J` (row-major).
    #[must_use]
    pub fn dirac_j(&self) -> &[f64] {
        &self.j
    }

    /// Stored energy (multipliers do not enter `H`).
    #[must_use]
    pub fn hamiltonian(&self, x: &[f64]) -> f64 {
        self.storage.hamiltonian(x)
    }

    /// Port output `y = G^T [grad H_diff, lambda]`, including original
    /// algebraic reactions even though those multipliers store no energy.
    #[must_use]
    pub fn output(&self, x: &[f64]) -> Vec<f64> {
        let mut e = vec![0.0; self.n];
        self.storage.gradient(x, &mut e);
        e[self.n_diff..].copy_from_slice(&x[self.n_diff..]);
        let mut y = vec![0.0; self.m];
        if port_outputs_into(self.n, self.m, &self.g, &e, &mut y).is_err() {
            y.fill(f64::NAN);
        }
        y
    }
}

// Share the existing two-word physical-map accumulator with real and complex
// port observation. A complex effort uses this same real map on each component.
pub(crate) fn port_output_component(
    g: &[f64], m: usize, port: usize, effort: impl Fn(usize) -> f64,
) -> Option<f64> {
    let mut sum = interconnection::accumulation::Sum::default();
    for (i, row) in g.chunks_exact(m).enumerate() {
        if row[port] != 0.0 {
            sum.product(row[port], effort(i))?;
        }
    }
    sum.value()
}

fn port_outputs_into(
    n: usize, m: usize, g: &[f64], effort: &[f64], out: &mut [f64],
) -> Result<(), PhsError> {
    if effort.len() != n || out.len() != m || n.checked_mul(m) != Some(g.len()) {
        return Err(PhsError::Dimension { what: "physical port output extents" });
    }
    if effort.iter().any(|v| !v.is_finite()) {
        return Err(PhsError::Unadmitted { what: "nonfinite physical port effort" });
    }
    for (port, value) in out.iter_mut().enumerate() {
        *value = port_output_component(g, m, port, |i| effort[i])
            .ok_or(PhsError::Unadmitted { what: "unrepresentable physical port output" })?;
    }
    Ok(())
}

// The reciprocal physical input map uses the same signed arithmetic as its
// transpose. Large opposing actuators must not erase a smaller applied load.
fn port_inputs_into(
    n: usize, m: usize, g: &[f64], input: &[f64], out: &mut [f64],
) -> Result<(), PhsError> {
    if input.len() != m || out.len() != n || n.checked_mul(m) != Some(g.len()) {
        return Err(PhsError::Dimension { what: "physical port input extents" });
    }
    if input.iter().any(|value| !value.is_finite()) {
        return Err(PhsError::Unadmitted { what: "nonfinite physical port input" });
    }
    for (row, value) in out.iter_mut().enumerate() {
        *value = interconnection::accumulation::Sum::dot(&g[row*m..(row+1)*m], input)
            .and_then(interconnection::accumulation::Sum::value)
            .ok_or(PhsError::Unadmitted { what: "unrepresentable physical port forcing" })?;
    }
    Ok(())
}

fn port_work_sum(
    n: usize, m: usize, g: &[f64], effort: &[f64], input: &[f64],
) -> Result<interconnection::accumulation::Sum, PhsError> {
    if effort.len() != n || input.len() != m || n.checked_mul(m) != Some(g.len()) {
        return Err(PhsError::Dimension { what: "physical supplied power extents" });
    }
    if effort.iter().chain(input).any(|value| !value.is_finite()) {
        return Err(PhsError::Unadmitted { what: "nonfinite physical supplied power data" });
    }
    let mut power = interconnection::accumulation::Sum::default();
    for (row, &e) in effort.iter().enumerate() {
        let forcing = port_input_row(&g[row*m..(row+1)*m], |p| input[p])
            .ok_or(PhsError::Unadmitted { what: "unrepresentable physical power forcing" })?;
        power.add_scaled(forcing, e)
            .ok_or(PhsError::Unadmitted { what: "unrepresentable physical supplied power" })?;
    }
    Ok(power)
}

// Compute work from the original map and efforts: individually rounded port
// outputs can erase physically supplied power. Keep the retained contraction
// through nonlinear supply and duration scaling, rounding only the final work.
fn port_work_from_effort(
    n: usize, m: usize, g: &[f64], effort: &[f64], input: &[f64],
    duration: f64, other_power: f64,
) -> Result<f64, PhsError> {
    if effort.len() != n || input.len() != m || n.checked_mul(m) != Some(g.len())
        || !duration.is_finite() || duration < 0.0
    {
        return Err(PhsError::Dimension { what: "physical port work extents or duration" });
    }
    if !other_power.is_finite() || effort.iter().chain(input).any(|v| !v.is_finite()) {
        return Err(PhsError::Unadmitted { what: "nonfinite physical port work" });
    }
    if duration == 0.0 { return Ok(0.0); }
    let mut power = port_work_sum(n, m, g, effort, input)?;
    let result = (|| {
        power.product(1.0, other_power)?;
        let mut work = interconnection::accumulation::Sum::default();
        work.add_scaled(power, duration)?;
        work.value()
    })();
    result.ok_or(PhsError::Unadmitted { what: "unrepresentable physical port work" })
}

// Keep the original R contraction through both factors, just as supplied
// power keeps the original G map. Rounding R*effort first is insufficient:
// the final signed effort sum may cancel its leading terms as well.
fn resistance_power_sum(
    n: usize, resistance: &[f64], effort: &[f64],
    support: Option<(&[usize], &[usize])>,
) -> Result<interconnection::accumulation::Sum, PhsError> {
    use interconnection::accumulation::Sum;
    if effort.len() != n || n.checked_mul(n) != Some(resistance.len()) {
        return Err(PhsError::Dimension { what: "physical resistance power extents" });
    }
    if effort.iter().any(|value| !value.is_finite()) {
        return Err(PhsError::Unadmitted { what: "nonfinite physical resistance effort" });
    }
    let mut power = Sum::default();
    for (row, &e) in effort.iter().enumerate() {
        let entries = &resistance[row*n..(row+1)*n];
        let failed_flow = || PhsError::Unadmitted { what: "unrepresentable physical resistance flow" };
        let flow = if let Some((starts, columns)) = support {
            // Prepared flow indices cover every nonzero resistance entry.
            // The ordinary compensated dot already elides exact zero products.
            let mut sum = Sum::default();
            for &col in &columns[starts[row]..starts[row + 1]] {
                let a = entries[col];
                let b = effort[col];
                if a != 0.0 && (b != 0.0 || !a.is_finite()) {
                    sum.product(a, b).ok_or_else(failed_flow)?;
                }
            }
            sum
        } else {
            Sum::dot(entries, effort).ok_or_else(failed_flow)?
        };
        // Normalize first: only the leading word is a physical term whose
        // underflow must refuse. A compensation tail may round below range.
        let (high, low) = flow.components()
            .ok_or(PhsError::Unadmitted { what: "unrepresentable physical resistance flow" })?;
        power.product(high, e).and_then(|()| power.product_remainder(low, e))
            .ok_or(PhsError::Unadmitted { what: "unrepresentable physical resistance power" })?;
    }
    Ok(power)
}

// Native discrete-gradient heat and separately authored nonlinear loss share
// their physical duration before final rounding. No energy-balance correction.
fn resistance_work_from_effort(
    n: usize, resistance: &[f64], effort: &[f64], duration: f64, other_power: f64,
    support: Option<(&[usize], &[usize])>,
) -> Result<f64, PhsError> {
    if !duration.is_finite() || duration < 0.0 || !other_power.is_finite() {
        return Err(PhsError::Unadmitted { what: "invalid physical resistance duration or power" });
    }
    if duration == 0.0 {
        if effort.len() != n || n.checked_mul(n) != Some(resistance.len()) {
            return Err(PhsError::Dimension { what: "physical resistance work extents" });
        }
        if effort.iter().chain(resistance).any(|value| !value.is_finite()) {
            return Err(PhsError::Unadmitted { what: "nonfinite physical resistance work" });
        }
        return Ok(0.0);
    }
    let mut power = resistance_power_sum(n, resistance, effort, support)?;
    let result = (|| {
        power.product(1.0, other_power)?;
        let (high, low) = power.components()?;
        let mut work = interconnection::accumulation::Sum::default();
        work.product(high, duration)?;
        work.product_remainder(low, duration)?;
        work.value()
    })();
    result.ok_or(PhsError::Unadmitted { what: "unrepresentable physical resistance work" })
}

/// Isolated 0-junction of two 1-port systems: `p_a = p_b`, `U_a + U_b = U_ext`.
///
/// This is [`common_effort_star`] of two members. When both ports are
/// admittance-causal (`u` = force, `y` = velocity) the same Dirac is
/// the mechanical 1-junction (common `v`, forces split).
///
/// # Errors
/// [`PhsError::BadPortPairing`] unless both are 1-port; admission
/// errors on the composite `J`/`R`.
pub fn common_effort_dirac(
    a: PortHamiltonian,
    b: PortHamiltonian,
) -> Result<DescriptorPortHamiltonian, PhsError> {
    common_effort_star(vec![a, b])
}

/// Dual reading of [`common_effort_dirac`]: admittance ports share
/// flow and split effort. A string and a plate at one attachment
/// are this junction.
///
/// # Errors
/// As [`common_effort_dirac`].
pub fn common_flow_dirac(
    a: PortHamiltonian,
    b: PortHamiltonian,
) -> Result<DescriptorPortHamiltonian, PhsError> {
    common_effort_dirac(a, b)
}

/// 1-junction on one named port pair; leftover ports stay external.
///
/// `y_a[port_a] = y_b[port_b]` and `u_a[port_a] + u_b[port_b] = 0`.
/// Every other column of `G` is kept, in order (remaining `a`, then
/// remaining `b`). A bow on a string–plate join, a blow on a
/// string–plate–duct, and a side load on a bus are this object.
/// Two 1-port members with no leftover are a closed 1-junction
/// (`m = 0`); [`common_flow_dirac`] is the same join with an
/// external force on the junction.
///
/// # Errors
/// [`PhsError::BadPortPairing`] on a bad index; admission errors
/// on the composite.
pub fn join_port(
    a: PortHamiltonian,
    b: PortHamiltonian,
    port_a: usize,
    port_b: usize,
) -> Result<DescriptorPortHamiltonian, PhsError> {
    if port_a >= a.m || port_b >= b.m {
        return Err(PhsError::BadPortPairing);
    }
    let (na, nb) = (a.n, b.n);
    let n_diff = na + nb;
    let n = n_diff + 1;
    let mut j = vec![0.0; n * n];
    let mut r = vec![0.0; n * n];
    for i in 0..na {
        for k in 0..na {
            j[i * n + k] = a.j[i * na + k];
            r[i * n + k] = a.r[i * na + k];
        }
    }
    for i in 0..nb {
        for k in 0..nb {
            j[(na + i) * n + na + k] = b.j[i * nb + k];
            r[(na + i) * n + na + k] = b.r[i * nb + k];
        }
    }
    let lam = n_diff;
    for i in 0..na {
        let ga = a.g[i * a.m + port_a];
        j[i * n + lam] = ga;
        j[lam * n + i] = -ga;
    }
    for i in 0..nb {
        let gb = b.g[i * b.m + port_b];
        j[(na + i) * n + lam] = -gb;
        j[lam * n + na + i] = gb;
    }
    let ext_a: Vec<usize> = (0..a.m).filter(|&p| p != port_a).collect();
    let ext_b: Vec<usize> = (0..b.m).filter(|&p| p != port_b).collect();
    let m = ext_a.len() + ext_b.len();
    let g = if m == 0 {
        Vec::new()
    } else {
        let mut g = vec![0.0; n * m];
        for (col, &p) in ext_a.iter().enumerate() {
            for i in 0..na {
                g[i * m + col] = a.g[i * a.m + p];
            }
        }
        for (col, &p) in ext_b.iter().enumerate() {
            for i in 0..nb {
                g[(na + i) * m + ext_a.len() + col] = b.g[i * b.m + p];
            }
        }
        g
    };
    require_skew(&j, n, "J")?;
    require_symmetric(&r, n, "R")?;
    require_psd(&r, n, "R")?;
    let resistance_witness = compose_resistance_witness(&[&a, &b], n, &r)?;
    let inner = Box::new(SumStorage {
        a: (a.storage, na),
        b: (b.storage, nb),
    });
    let lambda = Box::new(QuadraticStorage::new(vec![0.0], 1)?);
    let storage = Box::new(SumStorage {
        a: (inner, n_diff),
        b: (lambda, 1),
    });
    Ok(DescriptorPortHamiltonian {
        n,
        n_diff,
        m,
        j,
        r,
        g,
        storage,
        resistance_witness,
    })
}

/// Kirchhoff star of `N ≥ 2` one-port systems: every output `y` is
/// equal and the inputs sum to `u_ext`.
///
/// Extended state `[x_1, …, x_N, λ_1, …, λ_{N-1}]` with
/// `U_i = λ_i` for `i < N`, `U_N = u_ext − Σ λ`, and algebraic
/// rows `y_i = y_N`. A three-pipe wye, a string–plate–cavity
/// pressure node, and a bus of reservoirs are the same object.
///
/// # Errors
/// [`PhsError::BadPortPairing`] unless every member is 1-port and
/// `N ≥ 2`; admission errors on the composite.
pub fn common_effort_star(
    systems: Vec<PortHamiltonian>,
) -> Result<DescriptorPortHamiltonian, PhsError> {
    if systems.len() < 2 || systems.iter().any(|s| s.m != 1) {
        return Err(PhsError::BadPortPairing);
    }
    let n_sys = systems.len();
    let n_lambda = n_sys - 1;
    let mut off = Vec::with_capacity(n_sys);
    let mut n_diff = 0usize;
    for s in &systems {
        off.push(n_diff);
        n_diff += s.n;
    }
    let n = n_diff + n_lambda;
    let mut j = vec![0.0; n * n];
    let mut r = vec![0.0; n * n];
    for (s, &o) in systems.iter().zip(&off) {
        for i in 0..s.n {
            for k in 0..s.n {
                j[(o + i) * n + o + k] = s.j[i * s.n + k];
                r[(o + i) * n + o + k] = s.r[i * s.n + k];
            }
        }
    }
    let last = n_sys - 1;
    let o_last = off[last];
    for ell in 0..n_lambda {
        let lam = n_diff + ell;
        let o = off[ell];
        for i in 0..systems[ell].n {
            j[(o + i) * n + lam] = systems[ell].g[i];
            j[lam * n + o + i] = -systems[ell].g[i];
        }
        for i in 0..systems[last].n {
            j[(o_last + i) * n + lam] = -systems[last].g[i];
            j[lam * n + o_last + i] = systems[last].g[i];
        }
    }
    let mut g = vec![0.0; n];
    g[o_last..o_last + systems[last].n].copy_from_slice(&systems[last].g[..systems[last].n]);
    require_skew(&j, n, "J")?;
    require_symmetric(&r, n, "R")?;
    require_psd(&r, n, "R")?;
    let resistance_witness = compose_resistance_witness(&systems.iter().collect::<Vec<_>>(), n, &r)?;
    let mut acc: Option<(Box<dyn Storage>, usize)> = None;
    for s in systems {
        let piece = (s.storage, s.n);
        acc = Some(match acc {
            None => piece,
            Some(prev) => {
                let dim = prev.1 + piece.1;
                (Box::new(SumStorage { a: prev, b: piece }), dim)
            }
        });
    }
    let (inner, inner_n) = acc.expect("N >= 2");
    let lambda = Box::new(QuadraticStorage::new(
        vec![0.0; n_lambda * n_lambda],
        n_lambda,
    )?);
    let storage = Box::new(SumStorage {
        a: (inner, inner_n),
        b: (lambda, n_lambda),
    });
    Ok(DescriptorPortHamiltonian {
        n,
        n_diff,
        m: 1,
        j,
        r,
        g,
        storage,
        resistance_witness,
    })
}

fn exact_quadratic_dim(q: &[f64], n: usize, n_diff: usize) -> Option<usize> {
    let q_dim = if q.len() == n.checked_mul(n)? {
        n
    } else if q.len() == n_diff.checked_mul(n_diff)? {
        n_diff
    } else {
        return None;
    };
    if q_dim < n_diff || q_dim == 0 || q.iter().any(|v| !v.is_finite()) {
        return None;
    }
    Some(q_dim)
}

// For exact quadratic storage the effort derivative is Q/2 on differential
// coordinates and I/2 on algebraic multipliers. With A=J-R the residual
// Jacobian is I-dt*A*[Q/2, I/2] on differential rows and A*[Q/2, I/2]
// on constraint rows. In particular, constraints must NOT acquire a dt factor
// or fictitious storage, and Q must retain all mutual-inductance entries.
fn descriptor_quadratic_jacobian(sys: &DescriptorPortHamiltonian, dt: f64) -> Option<Vec<f64>> {
    // An exact Q declares the Hamiltonian, not a replacement for a storage's
    // explicit finite-step effort. Its own action (or probes) takes priority.
    if sys.storage.discrete_gradient_rule().is_some() { return None; }
    let n = sys.n;
    let nd = sys.n_diff;
    let q = sys.storage.exact_quadratic_matrix()?;
    let q_dim = exact_quadratic_dim(q, n, nd)?;
    // A tolerated asymmetric Q has a nonzero Gonzalez correction even in exact
    // arithmetic. Keep that law on the original probing path, as well as any
    // noncanonical exact declaration that assigns energy to multipliers.
    for row in 0..q_dim {
        for col in 0..q_dim {
            if q[row * q_dim + col] != q[col * q_dim + row]
                || ((row >= nd || col >= nd) && q[row * q_dim + col] != 0.0)
            {
                return None;
            }
        }
    }
    let mut jac = vec![0.0; n * n];
    for row in 0..n {
        let weight = if row < nd { -0.5 * dt } else { 0.5 };
        for col in 0..n {
            let mut value = if row == col && row < nd { 1.0 } else { 0.0 };
            if weight != 0.0 {
                if col < nd {
                    for k in 0..nd {
                        let coefficient = sys.j[row * n + k] - sys.r[row * n + k];
                        if coefficient != 0.0 && q[k * q_dim + col] != 0.0 {
                            value += (weight * coefficient) * q[k * q_dim + col];
                        }
                    }
                } else {
                    value += weight * (sys.j[row * n + col] - sys.r[row * n + col]);
                }
            }
            if !value.is_finite() {
                return None;
            }
            jac[row * n + col] = value;
        }
    }
    Some(jac)
}

// Differentiate the actual declared storage rule at fixed original endpoint.
// Algebraic coordinates remain midpoint multipliers, with no stored energy.
// Missing actions retain bounded residual probes; no other rule's tangent is
// substituted. Allocation and LU remain with the existing descriptor owner.
fn descriptor_constitutive_jacobian(
    sys: &DescriptorPortHamiltonian, a: &[f64], b: &[f64], dt: f64,
) -> Option<Vec<f64>> {
    let rule = sys.storage.discrete_gradient_rule()?;
    let (n, nd) = (sys.n, sys.n_diff);
    let mut endpoint = b.to_vec();
    endpoint[nd..].copy_from_slice(&a[nd..]);
    let mut direction = vec![0.0; n];
    let mut action = vec![0.0; n];
    let mut jac = vec![0.0; n * n];
    for col in 0..n {
        action.fill(0.0);
        if col < nd {
            direction[col] = 1.0;
            if !rule.end_jacobian_action(a, &endpoint, &direction, &mut action) {
                return None;
            }
            direction[col] = 0.0;
            action[nd..].fill(0.0);
        } else {
            action[col] = 0.5;
        }
        for row in 0..n {
            let mut flow = 0.0;
            for k in 0..n {
                if action[k] != 0.0 {
                    flow += (sys.j[row*n+k] - sys.r[row*n+k]) * action[k];
                }
            }
            let value = if row < nd {
                (if row == col { 1.0 } else { 0.0 }) - dt * flow
            } else { flow };
            if !value.is_finite() { return None; }
            jac[row*n+col] = value;
        }
    }
    Some(jac)
}

/// Implicit descriptor step: constitutive discrete gradient on the differential block,
/// algebraic residual `0 = ((J−R) e + G u)_alg` at the new state
/// with effort `e = [∇H(x), λ]` (multipliers are not stored energy).
///
/// Exact quadratic storage supplies an analytic, fixed Jacobian. Its LU is
/// reused for residual corrections within this step, including all mutual
/// inductance terms and algebraic constraints. The original discrete gradient,
/// residual admission and work/loss ledger still decide acceptance. Nonlinear
/// storage with a declared discrete gradient supplies its actual end-state
/// Jacobian action; other nonlinear laws retain bounded centered probes.
///
/// # Errors
/// Dimension / `dt` refusals; [`PhsError::NewtonStalled`];
/// [`PhsError::DescriptorDomain`] for nonfinite storage, effort, flow, or
/// exhausted bounded attempts to keep Newton probes and updates in support.
#[allow(clippy::too_many_lines)] // one coherent physics stage
pub fn step_descriptor(
    sys: &DescriptorPortHamiltonian,
    x0: &[f64],
    u: &[f64],
    dt: f64,
) -> Result<StepRecord, PhsError> {
    let n = sys.n;
    let n_d = sys.n_diff;
    if x0.len() != n || u.len() != sys.m {
        return Err(PhsError::Dimension {
            what: "descriptor state/input length",
        });
    }
    if !dt.is_finite() || dt < 0.0 {
        return Err(PhsError::Dimension {
            what: "dt must be finite and non-negative",
        });
    }
    if x0.iter().chain(u).any(|v| !v.is_finite()) {
        return Err(PhsError::DescriptorDomain {
            what: "state and held input must be finite",
        });
    }
    let h0 = sys.storage.hamiltonian(x0);
    if !h0.is_finite() {
        return Err(PhsError::DescriptorDomain {
            what: "initial storage is outside its finite support",
        });
    }
    let mut gu = vec![0.0; n];
    port_inputs_into(n, sys.m, &sys.g, u, &mut gu).map_err(|_| PhsError::DescriptorDomain {
        what: "held port forcing is unrepresentable",
    })?;
    // Multipliers are efforts, not stored coordinates: e = [∇H(x), λ].
    // Gonzalez still owns the differential block; λ enters J as itself
    // so Ga λ / −Gb λ actually drive the ports.
    let effort = |x1: &[f64]| -> Option<Vec<f64>> {
        if x1.iter().any(|v| !v.is_finite()) {
            return None;
        }
        // The Gonzalez correction belongs entirely to stored coordinates.
        // Including changes of algebraic multipliers in its norm allocates
        // part of the energy remainder to efforts that are overwritten below.
        // Their magnitudes must not suppress the differential roundoff guard.
        let mut endpoint = x1.to_vec();
        endpoint[n_d..].copy_from_slice(&x0[n_d..]);
        if !sys.storage.hamiltonian(&endpoint).is_finite() {
            return None;
        }
        let mut midpoint: Vec<f64> = x0
            .iter()
            .zip(&endpoint)
            .map(|(&a, &b)| f64::midpoint(a, b))
            .collect();
        if !sys.storage.hamiltonian(&midpoint).is_finite() {
            return None;
        }
        let mut e = vec![0.0; n];
        discrete_gradient_into_prefix_unchecked(
            sys.storage.as_ref(),
            x0,
            &endpoint,
            &mut midpoint,
            &mut e,
            n_d,
        );
        for i in n_d..n {
            e[i] = f64::midpoint(x0[i], x1[i]);
        }
        e.iter().all(|v| v.is_finite()).then_some(e)
    };
    let residual = |x1: &[f64], dg: &[f64]| -> Option<Vec<f64>> {
        let mut res = vec![0.0; n];
        for i in 0..n {
            let mut flow = 0.0;
            for k in 0..n {
                flow += (sys.j[i * n + k] - sys.r[i * n + k]) * dg[k];
            }
            let total_flow = flow + gu[i];
            if !flow.is_finite() || !total_flow.is_finite() {
                return None;
            }
            if i < n_d {
                res[i] = x1[i] - x0[i] - dt * total_flow;
            } else {
                res[i] = total_flow;
            }
            if !res[i].is_finite() {
                return None;
            }
        }
        Some(res)
    };
    let evaluate = |x: &[f64]| -> Option<(Vec<f64>, Vec<f64>)> {
        let dg = effort(x)?;
        let res = residual(x, &dg)?;
        Some((dg, res))
    };
    // Circuit charges/fluxes are driven by multiplier currents/voltages, and
    // capacitive KCL rows balance multiplier currents and source currents.
    // These equations have their OWN physical units: pC or pA defects cannot
    // be admitted against a volt-sized node scale. No uncertain constitutive
    // gradient enters these rows, so their original evaluated operands give
    // a componentwise roundoff floor.
    let direct_rows: Vec<bool> = (0..n).map(|row| {
        (0..n_d).all(|col| sys.j[row * n + col] == 0.0 && sys.r[row * n + col] == 0.0)
    }).collect();
    let mut storage_endpoint = x0.to_vec();
    let mut storage_midpoint = x0.to_vec();
    let constitutive_rule = sys.storage.discrete_gradient_rule().is_some();
    let exact_quadratic = sys
        .storage
        .exact_quadratic_matrix()
        .and_then(|q| exact_quadratic_dim(q, n, n_d).map(|q_dim| (q, q_dim)));
    let mut cached_grad_x0: Option<Vec<f64>> = None;
    let mut grad_x1_scratch = vec![0.0; n];
    let mut endpoint_envelopes = vec![0.0; n_d];
    let mut row_magnitudes = vec![0.0; n];
    let mut row_rounding_magnitudes = vec![0.0; n];
    let mut continuity = |x: &[f64], dg: &[f64], res: &[f64], iterations, stagnant_iterations|
        -> Option<(f64, f64, SolveCertificate)> {
        storage_endpoint[..n_d].copy_from_slice(&x[..n_d]);
        storage_endpoint[n_d..].copy_from_slice(&x0[n_d..]);
        for i in 0..n_d {
            storage_midpoint[i] = f64::midpoint(x0[i], x[i]);
        }
        // An analytic remainder removes the raw endpoint-energy quotient's
        // cancellation noise. Constitutive rows can then retain their OWN
        // evaluated effort/flow scales too. This arithmetic certificate is
        // conditional on the storage callbacks, not a bound on model error or
        // on cancellation inside an independently supplied analytic gradient.
        let analytic_remainder = sys.storage
            .midpoint_energy_remainder(x0, &storage_endpoint, &storage_midpoint)
            .filter(|value| value.is_finite());
        let componentwise_rule =
            constitutive_rule || (analytic_remainder.is_some() && exact_quadratic.is_some());
        let mut correction = 0.0;
        if let Some(remainder) = analytic_remainder {
            // Opposite dynamic endpoints (e.g. a flow reversal) or cancelling
            // off-diagonal Q terms can cancel near zero at the midpoint while
            // retaining their operand rounding scale. Exact quadratic storages
            // derive that envelope from Q once per continuity check with zero
            // extra gradient callbacks; nonlinear storages probe endpoints only
            // when a dynamic coordinate actually cancels at the midpoint.
            if let Some((q, q_dim)) = exact_quadratic {
                for (col, slot) in endpoint_envelopes.iter_mut().enumerate() {
                    let mut env = 0.0;
                    for j in 0..n_d {
                        let q_entry = q[col * q_dim + j].abs();
                        if q_entry != 0.0 {
                            env += q_entry * (0.5 * x0[j].abs() + 0.5 * x[j].abs());
                        }
                    }
                    *slot = env;
                }
            } else if (0..n_d).any(|i| {
                storage_midpoint[i].abs() < 0.25 * (0.5 * x0[i].abs() + 0.5 * x[i].abs())
            }) {
                let grad_x0 = cached_grad_x0.get_or_insert_with(|| {
                    let mut out = vec![0.0; n];
                    sys.storage.gradient(x0, &mut out);
                    out
                });
                grad_x1_scratch.fill(0.0);
                sys.storage.gradient(&storage_endpoint, &mut grad_x1_scratch);
                if grad_x0
                    .iter()
                    .chain(&grad_x1_scratch)
                    .any(|value| !value.is_finite())
                {
                    return None;
                }
                for (col, slot) in endpoint_envelopes.iter_mut().enumerate() {
                    *slot = 0.5 * grad_x0[col].abs() + 0.5 * grad_x1_scratch[col].abs();
                }
            } else {
                endpoint_envelopes.fill(0.0);
            }
            // The endpoint scratch is free after evaluating the remainder.
            // Keep both original DG operands in the arithmetic envelope: a
            // nearly cancelled final effort alone loses their roundoff scale.
            storage_endpoint.fill(0.0);
            sys.storage.gradient(&storage_midpoint, &mut storage_endpoint);
            if !componentwise_rule {
                let mut length2 = 0.0;
                for i in 0..n_d {
                    let change = x[i] - x0[i];
                    length2 += change * change;
                }
                if length2 > 0.0 && length2.is_finite() {
                    correction = remainder / length2;
                }
            }
            if !correction.is_finite()
                || storage_endpoint.iter().any(|value| !value.is_finite()) { return None; }
        }
        row_magnitudes.fill(0.0);
        row_rounding_magnitudes.fill(0.0);
        for row in 0..n {
            let audited = direct_rows[row] || analytic_remainder.is_some();
            if !audited && row < n_d { continue; }
            let factor = if row < n_d { dt } else { 1.0 };
            let mut magnitude = factor * gu[row].abs()
                + if row < n_d { x0[row].abs() + x[row].abs() } else { 0.0 };
            let mut rounding_magnitude = magnitude;
            for col in 0..n {
                let coefficient = factor
                    * (sys.j[row * n + col].abs() + sys.r[row * n + col].abs());
                if coefficient == 0.0 { continue; }
                magnitude += coefficient * dg[col].abs();
                // Opposite endpoints can have an almost-zero midpoint. Its
                // attainable resolution still depends on those SAME coupled
                // endpoints, not on unrelated voltages/currents.
                rounding_magnitude += coefficient * if col < n_d {
                    if analytic_remainder.is_some() {
                        storage_endpoint[col].abs().max(endpoint_envelopes[col]) + if componentwise_rule {
                            // Bound the operands of the actual source-owned or
                            // componentwise quadratic effort, not a global quotient
                            // this storage never used.
                            (dg[col] - storage_endpoint[col]).abs()
                        } else { (correction * (x[col] - x0[col])).abs() }
                    } else {
                        dg[col].abs()
                    }
                } else {
                    0.5 * x0[col].abs() + 0.5 * x[col].abs()
                };
            }
            if !magnitude.is_finite() || !rounding_magnitude.is_finite() {
                if audited {
                    return None;
                }
                continue;
            }
            row_magnitudes[row] = magnitude;
            row_rounding_magnitudes[row] = rounding_magnitude;
        }
        let mut relative = 0.0_f64;
        let mut worst_score = 0.0_f64;
        let mut worst_certificate = SolveBudget::default().certificate(
            NewtonSite::Descriptor, 0.0, 1.0, 0.0, iterations, stagnant_iterations)
            .with_rounding_allowance();
        for row in 0..n {
            if !direct_rows[row] && analytic_remainder.is_none() { continue; }
            let mut magnitude = row_magnitudes[row];
            let mut rounding_magnitude = row_rounding_magnitudes[row];
            // A homogeneous algebraic constraint (such as a 0 V voltage clamp
            // v_1 = 0 or a zero-bias ideal-transformer row v_1 - N v_2 = 0) has
            // gu[row] == 0 and vanishing terms at the exact root. Evaluating
            // |res[row]| / |row terms| then gives ~1.0 for ANY nonzero LU
            // roundoff down to subnormal underflow, rejecting the converged
            // root as worse than an unmoved iterate. Recover a dimensionally
            // consistent effort scale for each coupled algebraic column from
            // its own dissipative balance row (row_scale[col] / R[col, col]),
            // or from lossless peer algebraic rows when R[col, col] == 0.
            // Forced rows (gu[row] != 0) and differential rows are untouched.
            if row >= n_d && gu[row] == 0.0 {
                for col in n_d..n {
                    let c_rc = sys.j[row * n + col].abs() + sys.r[row * n + col].abs();
                    if c_rc == 0.0 { continue; }
                    let r_diag = sys.r[col * n + col];
                    let (coupled_mag, coupled_round) = if col != row && r_diag > 0.0 {
                        (
                            row_magnitudes[col] / r_diag,
                            row_rounding_magnitudes[col] / r_diag,
                        )
                    } else if r_diag == 0.0 {
                        let mut best_mag = f64::INFINITY;
                        let mut best_round = f64::INFINITY;
                        for other in n_d..n {
                            if other == row { continue; }
                            let c_oc = sys.j[other * n + col].abs() + sys.r[other * n + col].abs();
                            if c_oc == 0.0 { continue; }
                            if row_magnitudes[other] > 0.0 {
                                let cm = row_magnitudes[other] / c_oc;
                                if cm.is_finite() && cm < best_mag {
                                    best_mag = cm;
                                }
                            }
                            if row_rounding_magnitudes[other] > 0.0 {
                                let cr = row_rounding_magnitudes[other] / c_oc;
                                if cr.is_finite() && cr < best_round {
                                    best_round = cr;
                                }
                            }
                        }
                        (
                            if best_mag.is_finite() { best_mag } else { 0.0 },
                            if best_round.is_finite() { best_round } else { 0.0 },
                        )
                    } else {
                        (0.0, 0.0)
                    };
                    if coupled_mag.is_finite() && coupled_mag > 0.0 {
                        let scaled = c_rc * coupled_mag;
                        if scaled.is_finite() {
                            magnitude = magnitude.max(scaled);
                        }
                    }
                    if coupled_round.is_finite() && coupled_round > 0.0 {
                        let scaled = c_rc * coupled_round;
                        if scaled.is_finite() {
                            rounding_magnitude = rounding_magnitude.max(scaled);
                        }
                    }
                }
            }
            if !magnitude.is_finite() || !rounding_magnitude.is_finite() { return None; }
            if magnitude > 0.0 {
                relative = relative.max(res[row].abs() / magnitude);
                let certificate = SolveBudget::default().certificate(
                    NewtonSite::Descriptor, res[row].abs(), magnitude,
                    arithmetic_rounding_floor(n.saturating_mul(4).saturating_add(8), rounding_magnitude),
                    iterations, stagnant_iterations).with_rounding_allowance();
                let score = if certificate.effective_budget > 0.0 {
                    certificate.residual / certificate.effective_budget
                } else if certificate.residual == 0.0 { 0.0 } else { f64::INFINITY };
                // Keep each residual paired with ITS OWN allowance. A nearly
                // cancelled voltage row must not excuse a weak-current defect
                // in a different row with a much smaller arithmetic floor.
                if score > worst_score {
                    worst_score = score;
                    worst_certificate = certificate;
                }
            } else if res[row] != 0.0 {
                return None;
            }
        }
        Some((relative, worst_score, worst_certificate))
    };
    let scale = x0
        .iter()
        .map(|v| v.abs())
        .chain(gu.iter().map(|v| (dt * v).abs()))
        .chain(u.iter().map(|v| v.abs()))
        .fold(1.0e-30f64, f64::max);
    if !scale.is_finite() {
        return Err(PhsError::DescriptorDomain {
            what: "descriptor residual scale is nonfinite",
        });
    }
    // Keep the existing full probe/update whenever it is finite. Shrinking
    // only regains the caller's storage support; it never clamps a coordinate,
    // extrapolates material data, or changes the convergence budget.
    let mut x1 = x0.to_vec();
    let mut iters = 0usize;
    let mut stagnant = 0usize;
    let mut best: Option<(Vec<f64>, f64)> = None;
    // Prepare lazily: a zero update must not fail solely because redundant
    // algebraic constraints make the Newton matrix singular. The original IC
    // owner retains its rank-aware consistency solve for those topologies.
    let mut quadratic_factor = None;
    let mut quadratic_factor_attempted = false;
    loop {
        let (dg, res) = evaluate(&x1).ok_or(PhsError::DescriptorDomain {
            what: "current storage, effort, or flow is nonfinite",
        })?;
        let rnorm = res.iter().fold(0.0f64, |a, &v| a.max(v.abs()));
        let (coordinate_residual, coordinate_score, _) = continuity(&x1, &dg, &res, iters, stagnant)
            .ok_or(PhsError::DescriptorDomain {
                what: "descriptor row residual scale is nonfinite",
            })?;
        let score = (rnorm / scale / NEWTON_TOL).max(coordinate_score);
        let improved = best.as_ref().is_none_or(|(_, b)| score < *b);
        if improved {
            best = Some((x1.clone(), score));
        }
        if rnorm <= NEWTON_TOL * scale && coordinate_residual <= NEWTON_TOL {
            break;
        }
        if improved {
            stagnant = 0;
        } else {
            stagnant += 1;
        }
        if stagnant >= 3 || iters >= NEWTON_MAX {
            let (bx, _) = best.expect("at least one iterate");
            let (dg, res) = evaluate(&bx).ok_or(PhsError::DescriptorDomain {
                what: "best Newton iterate is outside finite storage support",
            })?;
            let brnorm = res.iter().fold(0.0_f64, |a, &v| a.max(v.abs()));
            let floor = newton::residual_rounding_floor(sys.storage.as_ref(), x0, &bx,
                &dg, &sys.j, &sys.r, &gu, dt, n_d, &[]);
            admit_default_newton_iterate(SolveBudget::default().certificate(
                NewtonSite::Descriptor, brnorm, scale, floor, iters, stagnant).with_rounding_allowance())?;
            let (_, _, certificate) = continuity(&bx, &dg, &res, iters, stagnant)
                .ok_or(PhsError::DescriptorDomain {
                    what: "descriptor row residual scale is nonfinite",
                })?;
            // The row with the largest residual/allowance ratio controls
            // admission; its certificate retains that row's physical units.
            admit_default_newton_iterate(certificate)?;
            x1 = bx;
            break;
        }
        if !quadratic_factor_attempted {
            quadratic_factor =
                descriptor_quadratic_jacobian(sys, dt).and_then(|jac| lu(&jac, n).ok());
            quadratic_factor_attempted = true;
        }
        let probed_factor;
        let fact = if let Some(fact) = quadratic_factor.as_ref() {
            fact
        } else {
            let jac = if let Some(jac) = descriptor_constitutive_jacobian(sys, x0, &x1, dt) {
                jac
            } else {
                let mut jac = vec![0.0; n * n];
                for col in 0..n {
                    let probe_scale = sys.storage.coordinate_scale(col)
                        .unwrap_or(1.0 + scale + x1[col].abs());
                    if !probe_scale.is_finite() || probe_scale <= 0.0 {
                        return Err(PhsError::DescriptorDomain {
                            what: "stored-coordinate probe scale must be finite and positive",
                        });
                    }
                    let mut h = 1.0e-6 * probe_scale;
                    let mut admitted = false;
                    for _ in 0..=DESCRIPTOR_DOMAIN_HALVINGS {
                        if !h.is_finite() || h <= 0.0 {
                            break;
                        }
                        let mut xp = x1.clone();
                        let mut xm = x1.clone();
                        xp[col] += h;
                        xm[col] -= h;
                        if xp[col] == x1[col] || xm[col] == x1[col] {
                            break;
                        }
                        if let (Some((_, rp)), Some((_, rm))) = (evaluate(&xp), evaluate(&xm)) {
                            let column: Vec<f64> = rp
                                .iter()
                                .zip(&rm)
                                .map(|(p, m)| (p - m) / (2.0 * h))
                                .collect();
                            if column.iter().all(|v| v.is_finite()) {
                                for row in 0..n {
                                    jac[row * n + col] = column[row];
                                }
                                admitted = true;
                                break;
                            }
                        }
                        h *= 0.5;
                    }
                    if !admitted {
                        return Err(PhsError::DescriptorDomain {
                            what: "no finite centered Jacobian probe within 24 halvings",
                        });
                    }
                }
                jac
            };
            let Ok(fact) = lu(&jac, n) else {
                iters += 1;
                continue;
            };
            probed_factor = fact;
            &probed_factor
        };
        let mut dx = res;
        fact.solve(&mut dx);
        if dx.iter().any(|v| !v.is_finite()) {
            return Err(PhsError::DescriptorDomain {
                what: "Newton update is nonfinite",
            });
        }
        let mut weight = 1.0;
        let mut candidate = x1.clone();
        let mut admitted = false;
        for _ in 0..=DESCRIPTOR_DOMAIN_HALVINGS {
            for i in 0..n {
                candidate[i] = x1[i] - weight * dx[i];
            }
            if evaluate(&candidate).is_some() {
                admitted = true;
                break;
            }
            weight *= 0.5;
        }
        if !admitted {
            return Err(PhsError::DescriptorDomain {
                what: "no finite Newton update within 24 halvings",
            });
        }
        x1 = candidate;
        iters += 1;
    }
    let (dg, res) = evaluate(&x1).ok_or(PhsError::DescriptorDomain {
        what: "accepted storage, effort, or flow is nonfinite",
    })?;
    let mut y = vec![0.0; sys.m];
    port_outputs_into(n, sys.m, &sys.g, &dg, &mut y)?;
    let h1 = sys.storage.hamiltonian(&x1);
    let delta_h = storage_energy_change(sys.storage.as_ref(), x0, &x1,
        &mut vec![0.0; n], &mut vec![0.0; n]);
    let dissipated = resistance_work_from_effort(n, &sys.r, &dg, dt, 0.0, None)
        .map_err(|_| PhsError::DescriptorDomain {
            what: "accepted resistance work is unrepresentable",
        })?;
    let supplied = port_work_from_effort(n, sys.m, &sys.g, &dg, u, dt, 0.0)
        .map_err(|_| PhsError::DescriptorDomain {
        what: "accepted port work is unrepresentable",
    })?;
    if y.iter().any(|v| !v.is_finite())
        || !h1.is_finite()
        || !delta_h.is_finite()
        || !dissipated.is_finite()
        || !supplied.is_finite()
    {
        return Err(PhsError::DescriptorDomain {
            what: "accepted port output or energy ledger is nonfinite",
        });
    }
    let solver_residual = res.iter().fold(0.0f64, |a, &v| a.max(v.abs()));
    let floor = newton::residual_rounding_floor(
        sys.storage.as_ref(),
        x0,
        &x1,
        &dg,
        &sys.j,
        &sys.r,
        &gu,
        dt,
        n_d,
        &[],
    );
    let solver_certificate = admit_default_newton_iterate(
        SolveBudget::default()
            .certificate(
                NewtonSite::Descriptor,
                solver_residual,
                scale,
                floor,
                iters,
                stagnant,
            )
            .with_rounding_allowance(),
    )?;
    let (_, _, certificate) = continuity(&x1, &dg, &res, iters, stagnant)
        .ok_or(PhsError::DescriptorDomain {
            what: "accepted descriptor row residual scale is nonfinite",
        })?;
    admit_default_newton_iterate(certificate)?;
    Ok(StepRecord {
        x: x1,
        y,
        delta_h,
        dissipated,
        supplied,
        newton_iters: iters,
        solver_residual,
        solver_certificate: Some(solver_certificate),
    })
}

/// Constitutive discrete gradient, or the default Gonzalez midpoint rule:
/// `dg(a, b) = gradH(m) + [(H(b) - H(a) - gradH(m).(b-a)) / |b-a|^2]
/// (b - a)` with `m = (a+b)/2`; for `b == a` it is `gradH(a)`.
///
/// Both rules satisfy `dg . (b - a) = H(b) - H(a)` in exact arithmetic,
/// the identity underlying the discrete energy balance. A storage may declare
/// a symmetric component-work-preserving rule through
/// [`Storage::discrete_gradient_rule`]; otherwise Gonzalez is unchanged.
/// Symmetry and consistency retain second order in the midpoint step on smooth
/// source segments; source-knot regularity and timestep error remain separate.
#[must_use]
pub fn discrete_gradient(storage: &dyn Storage, a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut mid = vec![0.0; a.len()];
    let mut dg = vec![0.0; a.len()];
    discrete_gradient_into_unchecked(storage, a, b, &mut mid, &mut dg);
    dg
}

// Shared by allocating and prepared execution; callers own dimension checks.
fn discrete_gradient_into_unchecked(
    storage: &dyn Storage,
    a: &[f64],
    b: &[f64],
    mid: &mut [f64],
    dg: &mut [f64],
) {
    let _ = discrete_gradient_into_prefix_unchecked(storage, a, b, mid, dg, a.len());
}

// Descriptor calls freeze the algebraic tail and restrict the correction and
// its cancellation guard to the differential prefix. ODE/prepared calls use
// the complete state and retain exactly the same formula. Return the discrete-
// gradient path actually evaluated so callers can reuse any analytic remainder
// and match the rounding floor without invoking storage callbacks twice.
fn discrete_gradient_into_prefix_unchecked(
    storage: &dyn Storage,
    a: &[f64],
    b: &[f64],
    mid: &mut [f64],
    dg: &mut [f64],
    n_diff: usize,
) -> newton::EvaluatedDiscreteGradient {
    let n = a.len();
    for i in 0..n {
        mid[i] = f64::midpoint(a[i], b[i]);
    }
    discrete_gradient_from_midpoint_unchecked(storage, a, b, mid, dg, n_diff)
}

// Also lets direct-sum wrappers reuse the canonical rule on each original
// storage block without allocating another midpoint or altering its potential.
fn discrete_gradient_from_midpoint_unchecked(
    storage: &dyn Storage,
    a: &[f64],
    b: &[f64],
    mid: &[f64],
    dg: &mut [f64],
    n_diff: usize,
) -> newton::EvaluatedDiscreteGradient {
    dg.fill(0.0);
    if let Some(rule) = storage.discrete_gradient_rule() {
        rule.evaluate(a, b, mid, dg);
        return newton::EvaluatedDiscreteGradient::Pointwise;
    }
    storage.gradient(mid, dg);
    // For an exact quadratic storage H(x) = 1/2 x^T Q x, apply the componentwise
    // quadratic mean-gradient correction instead of projecting one coordinate's
    // 1-ULP midpoint rounding remainder across uncoupled small-amplitude
    // coordinates via the global Gonzalez quotient (remainder / ||dx||^2) * dx.
    if let Some(q) = storage.exact_quadratic_matrix()
        && let Some(q_dim) = exact_quadratic_dim(q, a.len(), n_diff)
        && storage.midpoint_energy_remainder(a, b, mid).is_some()
    {
        for (i, value) in dg.iter_mut().enumerate().take(n_diff) {
            let mut correction = 0.0;
            for j in 0..n_diff {
                let qij = q[i * q_dim + j];
                let qji = q[j * q_dim + i];
                if qij != 0.0 || qji != 0.0 {
                    let offset = (a[j] - mid[j]) + (b[j] - mid[j]);
                    if offset != 0.0 || qij != qji {
                        correction +=
                            (0.25 * qij + 0.25 * qji) * offset + (0.5 * qji - 0.5 * qij) * mid[j];
                    }
                }
            }
            *value += correction;
        }
        return newton::EvaluatedDiscreteGradient::Pointwise;
    }
    let mut dx_norm_sq = 0.0;
    let mut mid_dot = 0.0;
    for i in 0..n_diff {
        let dx = b[i] - a[i];
        dx_norm_sq += dx * dx;
        mid_dot += dg[i] * dx;
    }
    if dx_norm_sq > 0.0 && dx_norm_sq.is_finite() {
        let exact_remainder = storage.midpoint_energy_remainder(a, b, mid);
        let remainder = if let Some(remainder) = exact_remainder {
            // An analytic constitutive remainder has no large endpoint-energy
            // subtraction. A stationary biased branch must not suppress the
            // correction for another branch's resolved small charge change.
            remainder
        } else {
            // Raw endpoint subtraction needs the cancellation guard: below
            // this scale its quotient amplifies eps*|H|/|dx| without bound.
            let state_scale = a[..n_diff]
                .iter()
                .chain(b[..n_diff].iter())
                .fold(f64::MIN_POSITIVE, |acc, &v| acc.max(v.abs()));
            let dx_floor = 1.0e-14 * state_scale;
            if dx_norm_sq <= dx_floor * dx_floor {
                return newton::EvaluatedDiscreteGradient::RawGonzalez;
            }
            storage.hamiltonian(b) - storage.hamiltonian(a) - mid_dot
        };
        let corr = remainder / dx_norm_sq;
        for i in 0..n_diff {
            dg[i] += corr * (b[i] - a[i]);
        }
        exact_remainder.map_or(
            newton::EvaluatedDiscreteGradient::RawGonzalez,
            newton::EvaluatedDiscreteGradient::AnalyticRemainder,
        )
    } else {
        newton::EvaluatedDiscreteGradient::RawGonzalez
    }
}

// Constitutive H(b)-H(a), independent of the update equation, port work and
// dissipation. Owners with an analytic remainder avoid cancellation of large
// arbitrary energy datums. Prepared stepping lends its existing scratch.
fn storage_energy_change(
    storage: &dyn Storage,
    a: &[f64],
    b: &[f64],
    mid: &mut [f64],
    gradient: &mut [f64],
) -> f64 {
    for ((m, &left), &right) in mid.iter_mut().zip(a).zip(b) {
        *m = f64::midpoint(left, right);
    }
    let Some(remainder) = storage.midpoint_energy_remainder(a, b, mid) else {
        return storage.hamiltonian(b) - storage.hamiltonian(a);
    };
    gradient.fill(0.0);
    storage.gradient(mid, gradient);
    let (mut sum, mut tail) = (remainder, 0.0);
    for ((&effort, &left), &right) in gradient.iter().zip(a).zip(b) {
        let term = effort * (right - left);
        let next = sum + term;
        tail += if sum.abs() >= term.abs() { (sum - next) + term } else { (term - next) + sum };
        sum = next;
    }
    sum + tail
}

/// One completed step with its energy ledger.
///
/// `linear_exact::step_split(ExactZoh)` reports time-integrated port output
/// and dissipation; Gonzalez paths report their discrete-gradient counterparts.
#[derive(Debug, Clone)]
pub struct StepRecord {
    /// New state.
    pub x: Vec<f64>,
    /// Step-average power-conjugate output: discrete gradient for Gonzalez,
    /// time integral divided by dt for exact ZOH.
    pub y: Vec<f64>,
    /// `H(x1) - H(x0)`.
    pub delta_h: f64,
    /// Dissipated energy: `dt * dg^T R dg` for Gonzalez, or the independent
    /// time integral of `grad H^T R grad H` for exact ZOH.
    pub dissipated: f64,
    /// `dt * u^T y` — energy supplied through the ports this step.
    pub supplied: f64,
    /// Newton iterations used.
    pub newton_iters: usize,
    /// Residual norm of the ACCEPTED implicit-solve iterate. The
    /// supply audit is blind below `~n * |dg|_inf * solver_residual`
    /// (the ledger inherits this much slack), so audit thresholds must
    /// scale with it — the crate discloses rather than hides the band.
    pub solver_residual: f64,
    /// Algebraic admission of Gonzalez steps, including visible default-floor
    /// allowance. Other propagators explicitly return `None` (no such claim).
    pub solver_certificate: Option<SolveCertificate>,
}

impl StepRecord {
    /// The discrete balance residual
    /// `delta_h + dissipated - supplied` — zero to solver tolerance
    /// for an ADMITTED (skew-J) system, where it restates the update
    /// equation: a SOLVER diagnostic, not a structure audit. Under a
    /// symmetrized J it equals the energy-pumping term `dt dg^T J_sym
    /// dg` instead.
    #[must_use]
    pub fn balance_residual(&self) -> f64 {
        self.delta_h + self.dissipated - self.supplied
    }

    /// The INDEPENDENT passivity audit: `delta_h - supplied` must be
    /// `<= tol` for a passive system (energy never exceeds supply).
    /// This is what catches a symmetrized `J` or sign-flipped `R`
    /// smuggled past admission.
    #[must_use]
    pub fn supply_defect(&self) -> f64 {
        self.delta_h - self.supplied
    }
}

/// Newton tolerance (relative to state scale) and budget for the
/// implicit discrete-gradient solve.
const NEWTON_TOL: f64 = 1.0e-13;
const NEWTON_MAX: usize = 50;
// Bounded attempts to regain descriptor storage support, including probes.
const DESCRIPTOR_DOMAIN_HALVINGS: usize = 24;

/// One canonical discrete-gradient step of size `dt` under held input
/// `u`: solves `x1 = x0 + dt (J - R) dg(x0, x1) + dt G u` by Newton
/// with a declared constitutive end-state action when available, otherwise
/// finite differences, then reports the original energy/work ledger. Declared
/// rules also require convergence in each coordinate's own physical units.
///
/// # Errors
/// [`PhsError::NewtonStalled`] if the implicit solve exhausts its
/// budget; [`PhsError::Dimension`] on input-size mismatch.
pub fn step(sys: &PortHamiltonian, x0: &[f64], u: &[f64], dt: f64) -> Result<StepRecord, PhsError> {
    let n = sys.n;
    if x0.len() != n || u.len() != sys.m {
        return Err(PhsError::Dimension {
            what: "state/input length",
        });
    }
    if !dt.is_finite() || dt < 0.0 {
        return Err(PhsError::Dimension {
            what: "dt must be finite and non-negative",
        });
    }
    let constitutive = sys.storage.discrete_gradient_rule().is_some();
    if constitutive && !sys.storage.hamiltonian(x0).is_finite() {
        return Err(PhsError::Dimension { what: "initial constitutive storage is outside finite support" });
    }
    // Forcing term dt*G*u (held over the step).
    let mut gu = vec![0.0; n];
    sys.input_flow_into(u, &mut gu)?;
    let residual = |x1: &[f64], dg: &[f64]| -> Vec<f64> {
        let mut res = vec![0.0; n];
        for i in 0..n {
            let mut flow = 0.0;
            for k in 0..n {
                flow += (sys.j[i * n + k] - sys.r[i * n + k]) * dg[k];
            }
            res[i] = x1[i] - x0[i] - dt * (flow + gu[i]);
        }
        res
    };
    // State-RELATIVE stopping tolerance: an absolute floor here leaks
    // O(tol) state residual per step straight into the energy ledger
    // (executed: 3e-8 relative H drift on a lossless ladder with
    // millivolt-scale states under an absolute 1e-12). The input term
    // enters as the STATE INCREMENT dt*|G u| (review finding: bare
    // |G u| is a rate and inflates the tolerance by 1/dt).
    let scale = x0
        .iter()
        .map(|v| v.abs())
        .chain(gu.iter().map(|v| (dt * v).abs()))
        .fold(1.0e-30f64, f64::max);
    let mut x1 = x0.to_vec();
    let mut mid = vec![0.0; n];
    let mut dg = vec![0.0; n];
    let mut iters = 0usize;
    let mut stagnant = 0usize;
    let mut previous_norm = f64::INFINITY;
    let mut best: Option<(Vec<f64>, f64)> = None;
    loop {
        if constitutive && !sys.storage.hamiltonian(&x1).is_finite() {
            return Err(PhsError::Dimension { what: "constitutive Newton trial is outside finite support" });
        }
        discrete_gradient_into_unchecked(sys.storage.as_ref(), x0, &x1, &mut mid, &mut dg);
        let res = residual(&x1, &dg);
        let rnorm = res.iter().fold(0.0f64, |a, &v| a.max(v.abs()));
        let rows = newton::constitutive_row_certificate(sys.storage.as_ref(), x0, &x1, &mid,
            &dg, &sys.j, &sys.r, &gu, dt, &[], &res, SolveBudget::default(),
            NewtonSite::Step, iters, stagnant, true)?;
        let progress = rows.as_ref().map_or(rnorm, |rows| {
            (rnorm / (NEWTON_TOL * scale)).max(rows.strict_score)
        });
        let improved = best.as_ref().is_none_or(|(_, b)| progress < *b);
        if improved {
            best = Some((x1.clone(), progress));
        }
        if rnorm <= NEWTON_TOL * scale && rows.as_ref().is_none_or(|rows| rows.strict_score <= 1.0) {
            break;
        }
        // Judge stagnation against the PREVIOUS iterate, while retaining the
        // global best independently. At first impact the initially free-flight
        // residual can be smaller than several converging contact iterates.
        // Counting those as stagnant aborts a recovering Newton solve. The hard
        // update budget and strict convergence target are unchanged. The final
        // algebraic certificate governs every best-iterate fallback.
        if progress < previous_norm {
            stagnant = 0;
        } else {
            stagnant += 1;
        }
        previous_norm = progress;
        if stagnant >= 3 || iters >= NEWTON_MAX {
            let (bx, _) = best.expect("at least one iterate");
            discrete_gradient_into_unchecked(sys.storage.as_ref(), x0, &bx, &mut mid, &mut dg);
            let res = residual(&bx, &dg);
            let brnorm = res.iter().fold(0.0_f64, |a, &v| a.max(v.abs()));
            let floor = newton::residual_rounding_floor(sys.storage.as_ref(), x0, &bx,
                &dg, &sys.j, &sys.r, &gu, dt, n, &[]);
            admit_default_newton_iterate(SolveBudget::default().certificate(
                NewtonSite::Step, brnorm, scale, floor, iters, stagnant).with_rounding_allowance())?;
            if let Some(rows) = newton::constitutive_row_certificate(sys.storage.as_ref(), x0, &bx,
                &mid, &dg, &sys.j, &sys.r, &gu, dt, &[], &res, SolveBudget::default(),
                NewtonSite::Step, iters, stagnant, true)?
                && let Some(certificate) = rows.certificate
            { admit_default_newton_iterate(certificate)?; }
            x1 = bx;
            break;
        }
        // A zero state can still have finite internal force (for example an
        // adhesive gap). The residual is a state increment and supplies a
        // resolvable probe scale without relaxing the convergence target.
        let jac = constitutive_ode_jacobian(sys, x0, &x1, dt)
            .unwrap_or_else(|| fd_jacobian(sys, x0, &x1, scale.max(rnorm), &residual));
        let fact = lu(&jac, n).map_err(|_| PhsError::NewtonStalled { residual: rnorm })?;
        let mut delta = res;
        fact.solve(&mut delta);
        for i in 0..n {
            x1[i] -= delta[i];
        }
        iters += 1;
    }
    // Ledger at the converged discrete gradient.
    let solver_residual = {
        discrete_gradient_into_unchecked(sys.storage.as_ref(), x0, &x1, &mut mid, &mut dg);
        let res = residual(&x1, &dg);
        if let Some(rows) = newton::constitutive_row_certificate(sys.storage.as_ref(), x0, &x1,
            &mid, &dg, &sys.j, &sys.r, &gu, dt, &[], &res, SolveBudget::default(),
            NewtonSite::Step, iters, stagnant, true)?
            && let Some(certificate) = rows.certificate
        { admit_default_newton_iterate(certificate)?; }
        res.iter().fold(0.0f64, |a, &v| a.max(v.abs()))
    };
    let dg = discrete_gradient(sys.storage.as_ref(), x0, &x1);
    let floor = newton::residual_rounding_floor(
        sys.storage.as_ref(),
        x0,
        &x1,
        &dg,
        &sys.j,
        &sys.r,
        &gu,
        dt,
        n,
        &[],
    );
    let solver_certificate = admit_default_newton_iterate(
        SolveBudget::default()
            .certificate(
                NewtonSite::Step,
                solver_residual,
                scale,
                floor,
                iters,
                stagnant,
            )
            .with_rounding_allowance(),
    )?;
    ledger(
        sys,
        x0,
        x1,
        u,
        dt,
        iters,
        solver_residual,
        solver_certificate,
    )
}

/// Assemble the exact per-step energy ledger at the accepted iterate.
#[allow(clippy::too_many_arguments)] // retain the exact admission with the ledger
fn ledger(
    sys: &PortHamiltonian,
    x0: &[f64],
    x1: Vec<f64>,
    u: &[f64],
    dt: f64,
    newton_iters: usize,
    solver_residual: f64,
    solver_certificate: SolveCertificate,
) -> Result<StepRecord, PhsError> {
    let n = sys.n;
    let mut dg = discrete_gradient(sys.storage.as_ref(), x0, &x1);
    let dissipated = resistance_work_from_effort(n, &sys.r, &dg, dt, 0.0, None)?;
    let mut y = vec![0.0; sys.m];
    sys.output_from_effort_into(&dg, &mut y)?;
    let supplied = port_work_from_effort(n, sys.m, &sys.g, &dg, u, dt, 0.0)?;
    let delta_h = storage_energy_change(sys.storage.as_ref(), x0, &x1,
        &mut vec![0.0; n], &mut dg);
    Ok(StepRecord {
        x: x1,
        y,
        delta_h,
        dissipated,
        supplied,
        newton_iters,
        solver_residual,
        solver_certificate: Some(solver_certificate),
    })
}

/// The implicit residual closure shared between the Newton loop and
/// its Jacobian.
type ResidualFn<'a> = &'a dyn Fn(&[f64], &[f64]) -> Vec<f64>;

// Native constitutive actions avoid charge probes sized by unrelated fluxes or
// held biases. Other storage retains its original finite-difference Newton law.
fn constitutive_ode_jacobian(
    sys: &PortHamiltonian, a: &[f64], b: &[f64], dt: f64,
) -> Option<Vec<f64>> {
    let rule = sys.storage.discrete_gradient_rule()?;
    let n = sys.n;
    let mut direction = vec![0.0; n];
    let mut action = vec![0.0; n];
    let mut jac = vec![0.0; n * n];
    for col in 0..n {
        direction[col] = 1.0;
        action.fill(0.0);
        if !rule.end_jacobian_action(a, b, &direction, &mut action)
            || action.iter().any(|value| !value.is_finite()) { return None; }
        direction[col] = 0.0;
        for row in 0..n {
            let mut flow = 0.0;
            for k in 0..n {
                if action[k] != 0.0 {
                    flow += (sys.j[row*n+k] - sys.r[row*n+k]) * action[k];
                }
            }
            let value = (if row == col { 1.0 } else { 0.0 }) - dt * flow;
            if !value.is_finite() { return None; }
            jac[row*n+col] = value;
        }
    }
    Some(jac)
}

/// Central-difference Jacobian of the implicit residual in `x1` (h^2
/// accuracy keeps the approximate-Newton linear-convergence tail
/// short).
fn fd_jacobian(
    sys: &PortHamiltonian,
    x0: &[f64],
    x1: &[f64],
    scale: f64,
    residual: ResidualFn<'_>,
) -> Vec<f64> {
    let n = x0.len();
    let mut jac = vec![0.0; n * n];
    for col in 0..n {
        let probe_scale = if sys.storage.discrete_gradient_rule().is_some() {
            sys.storage.coordinate_scale(col).unwrap_or(scale + x1[col].abs())
        } else { scale + x1[col].abs() };
        let h = 1.0e-6 * probe_scale;
        let mut xp = x1.to_vec();
        let mut xm = x1.to_vec();
        xp[col] += h;
        xm[col] -= h;
        let dgp = discrete_gradient(sys.storage.as_ref(), x0, &xp);
        let dgm = discrete_gradient(sys.storage.as_ref(), x0, &xm);
        let rp = residual(&xp, &dgp);
        let rm = residual(&xm, &dgm);
        for row in 0..n {
            jac[row * n + col] = (rp[row] - rm[row]) / (2.0 * h);
        }
    }
    jac
}

/// Power-preserving interconnection: pair port `pa.0` of `a` with port
/// `pa.1` of `b` (for each pair) through the canonical skew coupling
/// `u_a = -y_b`, `u_b = +y_a`. Unpaired ports of both systems remain
/// external (a's first, then b's). The composite is re-admitted: its
/// `J` must verify skew and its `R` PSD, or the composition refuses.
///
/// # Errors
/// [`PhsError::BadPortPairing`] on invalid indices; admission errors
/// if the composite violates structure (cannot happen for admitted
/// inputs — the check is the no-false-passivity discipline).
pub fn interconnect(
    a: PortHamiltonian,
    b: PortHamiltonian,
    pairs: &[(usize, usize)],
) -> Result<PortHamiltonian, PhsError> {
    interconnection::paired(a, b, pairs)
}

/// Transformer of ratio `n`: `u_a = n y_b`, `u_b = −n y_a`.
///
/// Power is identically zero (`n y_b y_a − n y_a y_b = 0`). A
/// plate area, a hydraulic ram, and a lever are this object:
/// force = `n` × pressure, volume-flow = `n` × velocity.
///
/// # Errors
/// [`PhsError::BadPortPairing`] on a bad port index; [`PhsError::Unadmitted`]
/// on a non-finite ratio; admission errors on the composite.
pub fn transformer(
    a: PortHamiltonian,
    b: PortHamiltonian,
    port_a: usize,
    port_b: usize,
    ratio: f64,
) -> Result<PortHamiltonian, PhsError> {
    interconnection::transformer(a, b, port_a, port_b, ratio)
}

/// Reduced storage: `H_r(xr) = H(V xr)`, gradient `V^T gradH(V xr)`.
struct ReducedStorage {
    v: Vec<f64>,
    n: usize,
    k: usize,
    inner: Box<dyn Storage>,
}

impl ReducedStorage {
    fn lift(&self, xr: &[f64]) -> Vec<f64> {
        let mut x = vec![0.0; self.n];
        for l in 0..self.n {
            let mut acc = 0.0;
            for c in 0..self.k {
                acc += self.v[l * self.k + c] * xr[c];
            }
            x[l] = acc;
        }
        x
    }
}

impl Storage for ReducedStorage {
    fn quadratic_part(&self) -> Option<linear_exact::QuadraticPart> {
        let inner = self.inner.quadratic_part()?;
        if inner.matrix.len()!=self.n.checked_mul(self.n)? {return None;}
        let mut matrix = vec![0.0;self.k.checked_mul(self.k)?];
        for i in 0..self.k {for j in i..self.k {
            let mut value = 0.0;
            for a in 0..self.n {for b in 0..self.n {
                value += self.v[a*self.k+i]*inner.matrix[a*self.n+b]*self.v[b*self.k+j];
            }}
            matrix[i*self.k+j]=value;matrix[j*self.k+i]=value;
        }}
        Some(linear_exact::QuadraticPart {matrix,exact:inner.exact})
    }

    fn hamiltonian(&self, xr: &[f64]) -> f64 {
        self.inner.hamiltonian(&self.lift(xr))
    }
    fn gradient(&self, xr: &[f64], out: &mut [f64]) {
        let x = self.lift(xr);
        let mut e = vec![0.0; self.n];
        self.inner.gradient(&x, &mut e);
        for c in 0..self.k {
            let mut acc = 0.0;
            for l in 0..self.n {
                acc += self.v[l * self.k + c] * e[l];
            }
            out[c] = acc;
        }
    }
}

/// Structure-preserving Galerkin reduction: project onto the columns
/// of `v` (`n x k`, row-major; caller supplies an orthonormal or at
/// least full-rank basis). `J_r = V^T J V` is skew and `R_r = V^T R V`
/// is PSD AUTOMATICALLY — that is the point of Galerkin on a pHS — and
/// the reduced system is re-admitted anyway (no false passivity).
///
/// The reduced storage evaluates `H(V x_r)`: the reduced energy is the
/// full energy of the reconstructed state, so `H_r(x_r(0)) <= H(x(0))`
/// deficit at t = 0 is exactly the energy outside the basis — the
/// honest, certified part of the reduction error story. A-priori
/// trajectory error bounds are a recorded no-claim.
///
/// # Errors
/// [`PhsError::Dimension`]; re-admission failures.
pub fn reduce_galerkin(
    sys: &PortHamiltonian,
    v: &[f64],
    k: usize,
) -> Result<PortHamiltonian, PhsError> {
    let n = sys.n;
    if v.len() != n * k || k > n {
        return Err(PhsError::Dimension {
            what: "basis size vs (n, k) with k <= n",
        });
    }
    let vt_m_v = |mat: &[f64]| -> Vec<f64> {
        // V^T M V for row-major n x n.
        let mut mv = vec![0.0; n * k];
        for i in 0..n {
            for c in 0..k {
                let mut acc = 0.0;
                for l in 0..n {
                    acc += mat[i * n + l] * v[l * k + c];
                }
                mv[i * k + c] = acc;
            }
        }
        let mut out = vec![0.0; k * k];
        for rrow in 0..k {
            for c in 0..k {
                let mut acc = 0.0;
                for l in 0..n {
                    acc += v[l * k + rrow] * mv[l * k + c];
                }
                out[rrow * k + c] = acc;
            }
        }
        out
    };
    let jr = vt_m_v(&sys.j);
    let rr = vt_m_v(&sys.r);
    let mut gr = vec![0.0; k * sys.m];
    for c in 0..k {
        for p in 0..sys.m {
            let mut acc = 0.0;
            for l in 0..n {
                acc += v[l * k + c] * sys.g[l * sys.m + p];
            }
            gr[c * sys.m + p] = acc;
        }
    }
    // The reduction needs the full system's storage; move semantics
    // would consume `sys`, so the reduced system re-uses it through a
    // shared quadratic copy when available. v1 keeps it simple: the
    // caller passes the system by reference and the reduced storage
    // clones the QUADRATIC case; non-quadratic reduction is deferred
    // with the DAE work (first-consumer trigger).
    let inner: Box<dyn Storage> = {
        let mut q = vec![0.0; n * n];
        let mut ok = true;
        for col in 0..n {
            let mut basis = vec![0.0; n];
            basis[col] = 1.0;
            let mut grad = vec![0.0; n];
            sys.storage.gradient(&basis, &mut grad);
            for row in 0..n {
                q[row * n + col] = grad[row];
            }
        }
        // Verify linearity (quadratic H): gradient at a probe point
        // must equal Q times the probe. The tolerance is PER
        // COMPONENT and relative to that row's own magnitudes — an
        // absolute floor here is the same hazard `matrix_scale`
        // documents (a nonlinear storage whose gradients sit below
        // the floor silently passes as quadratic and reduces to a
        // fully wrong surrogate), and even a GLOBAL relative scale
        // leaks the mixed-scale case where one large component (a
        // momentum row) masks a tiny nonlinear one (executed: a
        // 1e-9-stiffness Duffing q-row hid behind an O(1) p-row).
        // The row's absolute-sum dot product bounds its roundoff, so
        // a legitimately cancelling quadratic row still passes.
        let probe: Vec<f64> = (0..n).map(|i| 0.1f64.mul_add(i as f64, 0.3)).collect();
        let mut grad = vec![0.0; n];
        sys.storage.gradient(&probe, &mut grad);
        for i in 0..n {
            let mut acc = 0.0;
            let mut acc_abs = 0.0;
            for l in 0..n {
                let term = q[i * n + l] * probe[l];
                acc += term;
                acc_abs += term.abs();
            }
            if (acc - grad[i]).abs() > 1.0e-8 * (grad[i].abs() + acc_abs) {
                ok = false;
            }
        }
        if !ok {
            return Err(PhsError::Dimension {
                what: "reduction requires quadratic storage in v1 (non-quadratic deferred)",
            });
        }
        Box::new(QuadraticStorage::new(q, n)?)
    };
    let storage = Box::new(ReducedStorage {
        v: v.to_vec(),
        n,
        k,
        inner,
    });
    PortHamiltonian::new(k, sys.m, jr, rr, gr, storage)
}

// ---------------------------------------------------------------------
// The standard zoo
// ---------------------------------------------------------------------

/// Mass-spring-damper as a pHS: state `x = [q, p]`,
/// `H = p^2/(2m) + k q^2/2`, force input on `p`.
///
/// # Errors
/// Admission errors on non-physical parameters (`m <= 0`, `k < 0`,
/// `c < 0`).
pub fn mass_spring_damper(m: f64, k: f64, c: f64) -> Result<PortHamiltonian, PhsError> {
    if m <= 0.0 || k < 0.0 || c < 0.0 {
        return Err(PhsError::Unadmitted {
            what: "msd parameters",
        });
    }
    let q = vec![k, 0.0, 0.0, 1.0 / m];
    let storage = Box::new(QuadraticStorage::new(q, 2)?);
    let j = vec![0.0, 1.0, -1.0, 0.0];
    let r = vec![0.0, 0.0, 0.0, c];
    let g = vec![0.0, 1.0];
    PortHamiltonian::new(2, 1, j, r, g, storage)
}

/// Two mass-spring-dampers coupled by a spring. The state is interleaved
/// `[q1, p1, q2, p2]` (metres, kg m/s), each force input [N] acts on its
/// own momentum, and the outputs are the two velocities [m/s]. The spring
/// adds `kc * (q1 - q2)^2 / 2` joules to the two independent stores.
///
/// # Errors
/// Reject nonpositive masses [kg], negative stiffnesses [N/m] or damping
/// coefficients [N s/m], and nonfinite parameters or matrix entries.
pub fn coupled_mass_spring_damper(
    m1: f64,
    k1: f64,
    c1: f64,
    m2: f64,
    k2: f64,
    c2: f64,
    kc: f64,
) -> Result<PortHamiltonian, PhsError> {
    if [m1, m2].iter().any(|&m| !m.is_finite() || m <= 0.0)
        || [k1, c1, k2, c2, kc]
            .iter()
            .any(|&x| !x.is_finite() || x < 0.0)
        || [k1 + kc, k2 + kc, 1.0 / m1, 1.0 / m2]
            .iter()
            .any(|x| !x.is_finite())
    {
        return Err(PhsError::Unadmitted {
            what: "coupled msd parameters",
        });
    }
    #[rustfmt::skip]
    let q = vec![
        k1 + kc, 0.0,      -kc,     0.0,
        0.0,     1.0 / m1, 0.0,     0.0,
        -kc,     0.0,      k2 + kc, 0.0,
        0.0,     0.0,      0.0,     1.0 / m2,
    ];
    let storage = Box::new(QuadraticStorage::new(q, 4)?);
    #[rustfmt::skip]
    let j = vec![
        0.0, 1.0, 0.0, 0.0,
       -1.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
        0.0, 0.0,-1.0, 0.0,
    ];
    #[rustfmt::skip]
    let r = vec![
        0.0, 0.0, 0.0, 0.0,
        0.0, c1,  0.0, 0.0,
        0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, c2,
    ];
    #[rustfmt::skip]
    let g = vec![
        0.0, 0.0,
        1.0, 0.0,
        0.0, 0.0,
        0.0, 1.0,
    ];
    PortHamiltonian::new(4, 2, j, r, g, storage)
}

/// Declared terminations of a Helmholtz neck (DEF-09). The inner end opens
/// into the cavity, the outer end into the exterior; a wall around either
/// opening is a baffle. Each end's correction is derived from the reactance
/// of [`compact_radiation_impedance`], the same owner that supplies `R`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NeckEnds {
    /// End opening into the cavity.
    pub inner: MouthFlange,
    /// End opening into the exterior; also selects the radiation load.
    pub outer: MouthFlange,
}

/// End correction `δ` [m] of one neck end, read from the low-`ka`
/// reactance of [`compact_radiation_impedance`] (`X = -ω ρ δ / S`):
/// `0.6133 a` unflanged, `0.8216 a` flanged. The fit's reactance is exactly
/// linear in `ka`, so the admitted evaluation point does not matter.
///
/// # Errors
/// [`PhsError::Unadmitted`] on a non-physical radius.
pub fn neck_end_correction(radius: f64, flange: MouthFlange) -> Result<f64, PhsError> {
    let (density, sound_speed) = (1.0, 1.0);
    let omega = 0.5 * sound_speed / radius;
    let (_, reactance) = compact_radiation_impedance(density, sound_speed, radius, omega, flange)?;
    let area = core::f64::consts::PI * radius * radius;
    Ok(-reactance * area / (omega * density))
}

/// Lossless natural angular frequency [rad/s] of a lumped Helmholtz
/// resonator: `ω₀ = c √(S / (V (L + δ_in + δ_out)))`.
///
/// # Errors
/// Admission errors on non-physical geometry or gas.
pub fn helmholtz_natural_frequency(
    volume: f64,
    neck_radius: f64,
    neck_length: f64,
    density: f64,
    sound_speed: f64,
    ends: NeckEnds,
) -> Result<f64, PhsError> {
    let (m_ac, stiffness, _) = helmholtz_parts(
        volume,
        neck_radius,
        neck_length,
        density,
        sound_speed,
        0.0,
        ends,
    )?;
    Ok(det::sqrt(stiffness / m_ac))
}

/// Lumped Helmholtz resonator as a 1-DOF acoustic pHS.
///
/// Acoustic mass `ρ L_eff / S` and compliance `V / (ρ c²)` with
/// `L_eff = L + δ_in + δ_out` from the declared [`NeckEnds`]
/// ([`neck_end_correction`]). State is volume displacement and its
/// momentum; the port is pressure (effort) × volume velocity (flow). A
/// bottle, a vented enclosure, and a Helmholtz cavity are the same object.
///
/// # Errors
/// Admission errors on non-physical geometry or gas.
pub fn helmholtz_resonator(
    volume: f64,
    neck_radius: f64,
    neck_length: f64,
    density: f64,
    sound_speed: f64,
    resistance: f64,
    ends: NeckEnds,
) -> Result<PortHamiltonian, PhsError> {
    let (m_ac, stiffness, resistance) = helmholtz_parts(
        volume,
        neck_radius,
        neck_length,
        density,
        sound_speed,
        resistance,
        ends,
    )?;
    mass_spring_damper(m_ac, stiffness, resistance)
}

/// Flow-driven dual of [`helmholtz_resonator`]: `u` is injected
/// volume velocity, `y` is cavity pressure. A plate monopole dumps
/// `A v` into this port and reads `p` back.
///
/// # Errors
/// Same admission as [`helmholtz_resonator`].
pub fn helmholtz_resonator_flow(
    volume: f64,
    neck_radius: f64,
    neck_length: f64,
    density: f64,
    sound_speed: f64,
    resistance: f64,
    ends: NeckEnds,
) -> Result<PortHamiltonian, PhsError> {
    let (m_ac, stiffness, resistance) = helmholtz_parts(
        volume,
        neck_radius,
        neck_length,
        density,
        sound_speed,
        resistance,
        ends,
    )?;
    let q = vec![stiffness, 0.0, 0.0, 1.0 / m_ac];
    let storage = Box::new(QuadraticStorage::new(q, 2)?);
    let j = vec![0.0, 1.0, -1.0, 0.0];
    let r = vec![0.0, 0.0, 0.0, resistance];
    let g = vec![1.0, 0.0];
    PortHamiltonian::new(2, 1, j, r, g, storage)
}

/// Mouth baffle for the low-`ka` radiation load.
///
/// Coefficients match `fs_duct::Termination` (Levine–Schwinger
/// unflanged, flanged 0.8216). This crate stays L2 and does not
/// depend on the duct TMM; the numbers are the same physical fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MouthFlange {
    /// Unflanged open pipe: `R / Z0 = (ka)²/4`, end correction `0.6133 a`.
    Unflanged,
    /// Infinite-baffle / flanged: `R / Z0 = (ka)²/2`, end correction `0.8216 a`.
    Flanged,
}

/// Compact-piston radiation impedance `(R, X)` [Pa s / m³] under the
/// workspace `e^{-iωt}` convention (mass-like `X < 0`).
///
/// Refused above `ka = 1` — the same ceiling as the duct TMM. This is
/// the resistive *and* reactive load of a compact opening, not a
/// far-field observer model.
///
/// # Errors
/// [`PhsError::Unadmitted`] on non-physical inputs or `ka > 1`.
pub fn compact_radiation_impedance(
    density: f64,
    sound_speed: f64,
    radius: f64,
    omega: f64,
    flange: MouthFlange,
) -> Result<(f64, f64), PhsError> {
    if !(density > 0.0
        && sound_speed > 0.0
        && radius > 0.0
        && omega > 0.0
        && density.is_finite()
        && sound_speed.is_finite()
        && radius.is_finite()
        && omega.is_finite())
    {
        return Err(PhsError::Unadmitted {
            what: "compact radiation parameters",
        });
    }
    let ka = omega / sound_speed * radius;
    if ka > 1.0 {
        return Err(PhsError::Unadmitted {
            what: "compact radiation ka > 1 (low-ka fit ceiling)",
        });
    }
    let area = core::f64::consts::PI * radius * radius;
    let z0 = density * sound_speed / area;
    let (r_over, x_over) = match flange {
        MouthFlange::Unflanged => (0.25 * ka * ka, -0.6133 * ka),
        MouthFlange::Flanged => (0.50 * ka * ka, -0.8216 * ka),
    };
    Ok((r_over * z0, x_over * z0))
}

/// Exact uniform circular-piston acoustic impedance `p/U` [Pa s / m³].
///
/// Infinite rigid baffle, homogeneous inviscid half-space, `e^{-iωt}`:
/// `Z = (ρc/S) [1 - 2J₁(2ka)/(2ka) - i 2H₁(2ka)/(2ka)]`.
/// Multiply by S for mean `p/v`, or S² for mechanical force/velocity.
/// This is the sole piston owner; there is no spatial ring discretization.
/// It does not represent an unbaffled pipe or a nonuniform vibrating face.
///
/// # Errors
/// [`PhsError::Unadmitted`] on non-positive/non-finite parameters or derived
/// values outside the representable finite positive range.
pub fn baffled_piston_impedance(
    density: f64,
    sound_speed: f64,
    radius: f64,
    omega: f64,
) -> Result<(f64, f64), PhsError> {
    if !(density > 0.0
        && sound_speed > 0.0
        && radius > 0.0
        && omega > 0.0
        && density.is_finite()
        && sound_speed.is_finite()
        && radius.is_finite()
        && omega.is_finite())
    {
        return Err(PhsError::Unadmitted {
            what: "baffled piston radiation parameters",
        });
    }
    let ka = omega / sound_speed * radius;
    let area = core::f64::consts::PI * radius * radius;
    let z0 = density * sound_speed / area;
    let x = 2.0 * ka;
    if ![ka, area, z0, x].iter().all(|v| v.is_finite() && *v > 0.0) {
        return Err(PhsError::Unadmitted {
            what: "baffled piston derived scale",
        });
    }
    let r = z0 * fs_math::special::one_minus_two_j1_over_x(x);
    let reactance = -z0 * (2.0 * fs_math::special::struve_h1(x) / x);
    if !(r > 0.0 && r.is_finite() && reactance.is_finite() && reactance < 0.0) {
        return Err(PhsError::Unadmitted {
            what: "baffled piston unrepresentable impedance",
        });
    }
    Ok((r, reactance))
}

/// Inner matching length of a side hole of radius `b` on a bore of
/// radius `a`.
///
/// Isolated disc (`a` missing or `b ≥ a`) is the Laplace-BEM
/// `8/(3π) b`. On a finite bore the polynomial in `d = b/a` below
/// shortens that length — the missing term that left the Ernoult
/// holes systematically flat.
///
/// Source of the polynomial: Lefebvre and Scavone, J. Acoust. Soc.
/// Am. 131(4), 2012, Eq. (13), which attributes it to Dubos et al.
/// 1999, Eq. (73). The paper prints it as `t_i = (0.82 − 0.193 d −
/// 1.09 d² + 1.27 d³ − 0.71 d⁴) b − t_a^(o)/4`; this function omits
/// the last term (the series length is applied separately in the
/// junction). The primary of Dubos et al. was not opened. The same
/// paper's refit (Eq. 31 with Eq. 32 at 400 Hz) differs from this
/// polynomial by at most 3.5 % over `d` = 0.3..0.8.
#[must_use]
pub fn side_hole_inner_length(hole_radius: f64, bore_radius: f64) -> f64 {
    let b = hole_radius;
    if !(b > 0.0 && b.is_finite()) {
        return 0.0;
    }
    let isolated = 8.0 / (3.0 * core::f64::consts::PI) * b;
    if !(bore_radius > b && bore_radius.is_finite()) {
        return isolated;
    }
    let d = b / bore_radius;
    // t_i/b = 0.82 − 0.193 d − 1.09 d² + 1.27 d³ − 0.71 d⁴
    let ti_over_b = (((-0.71 * d + 1.27) * d - 1.09) * d - 0.193) * d + 0.82;
    (ti_over_b.max(0.0) * b).min(isolated)
}

/// Open-hole neck length: chimney plus inner matching plus
/// wall-flanged outer `0.8216 b`. Same `t_eff` the TMM shunt uses.
#[must_use]
pub fn side_hole_neck_length(chimney: f64, hole_radius: f64, bore_radius: f64) -> f64 {
    chimney.max(0.0)
        + side_hole_inner_length(hole_radius, bore_radius)
        + 0.8216 * hole_radius.max(0.0)
}

/// Signed series length of a T-junction on a bore of radius `a`.
///
/// Nederveen compact limit `t_s = −0.37 b²/a` (negative: the main
/// bore loses inertance at an open side branch). Isolated holes
/// (`a` missing or `b ≥ a`) return 0.
#[must_use]
pub fn side_hole_series_length(hole_radius: f64, bore_radius: f64) -> f64 {
    if !(hole_radius > 0.0
        && bore_radius > hole_radius
        && hole_radius.is_finite()
        && bore_radius.is_finite())
    {
        return 0.0;
    }
    -0.37 * hole_radius * hole_radius / bore_radius
}

/// Extra series length on hole `i` from an open neighbor `j`.
///
/// Nederveen-class near-field: `t_m = −0.37 (b_i b_j / a) e^{−s/a}`.
/// Vanishes at large spacing (Ernoult holes sit at `s/a ≫ 1`).
/// Isolated or overlapping (`s = 0`) returns 0.
#[must_use]
pub fn side_hole_mutual_length(hole_i: f64, hole_j: f64, bore_radius: f64, spacing: f64) -> f64 {
    if !(hole_i > 0.0
        && hole_j > 0.0
        && bore_radius > hole_i.max(hole_j)
        && spacing > 0.0
        && hole_i.is_finite()
        && hole_j.is_finite()
        && bore_radius.is_finite()
        && spacing.is_finite())
    {
        return 0.0;
    }
    -0.37 * hole_i * hole_j / bore_radius * (-spacing / bore_radius).exp()
}

fn tap_open_series_length(
    tap: &AcousticTap,
    bore_r: f64,
    taps: &[AcousticTap],
    length: f64,
) -> f64 {
    let sigma = tap.open_fraction.clamp(0.0, 1.0);
    if sigma <= 0.0 {
        return 0.0;
    }
    let b = tap.neck_radius * sigma.sqrt();
    let mut ts = side_hole_series_length(b, bore_r);
    let x = tap.station * length;
    for other in taps {
        let so = other.open_fraction.clamp(0.0, 1.0);
        if so <= 0.0 {
            continue;
        }
        let s = (other.station * length - x).abs();
        if s <= 1.0e-15 {
            continue;
        }
        let bj = other.neck_radius * so.sqrt();
        ts += side_hole_mutual_length(b, bj, bore_r, s);
    }
    ts
}

fn apply_t_junction_series(q: &mut [f64], n: usize, flux: usize, l_add: f64) {
    if !(l_add.is_finite() && q[flux * n + flux] > 0.0) {
        return;
    }
    let l0 = 1.0 / q[flux * n + flux];
    let l_new = (l0 + l_add).max(0.5 * l0);
    q[flux * n + flux] = 1.0 / l_new;
}

// Record the physical positive squares while the acoustic owner stamps them.
// A floating-point diagonal sum alone cannot distinguish a rounded graph
// nullspace from an authored negative ground. The source witness can.
struct SourceResistance {
    n: usize,
    matrix: Vec<f64>,
    terms: Vec<(usize, Option<usize>, f64)>,
}
impl SourceResistance {
    fn new(n: usize) -> Self {
        Self { n, matrix: vec![0.0;n*n], terms: Vec::new() }
    }
    fn ground(&mut self, i: usize, value: f64) {
        self.matrix[i*self.n+i] += value;
        if value != 0.0 { self.terms.push((i,None,value)); }
    }
    fn edge(&mut self, i: usize, j: usize, value: f64) {
        self.matrix[i*self.n+i] += value;
        self.matrix[j*self.n+j] += value;
        self.matrix[i*self.n+j] -= value;
        self.matrix[j*self.n+i] -= value;
        if value != 0.0 { self.terms.push((i,Some(j),value)); }
    }
    fn finish(self) -> Result<(Vec<f64>,Option<ResistanceWitness>),PhsError> {
        // Pure diagonal sources need no extra witness or factor work.
        if self.terms.iter().all(|(_,j,_)| j.is_none()) { return Ok((self.matrix,None)); }
        let count=self.terms.len();
        let mut rows=vec![0.0;count.max(self.n)*self.n];
        for (row,(i,j,value)) in self.terms.into_iter().enumerate() {
            // frankensim-4cfql: a finite negative coefficient makes its rank-one term value·w·wᵀ
            // not positive semidefinite. That is about the term, not a proof that the assembled R
            // is indefinite. A non-finite coefficient is a domain refusal. Zero terms are never
            // recorded.
            if value.is_finite() && value < 0.0 {
                return Err(PhsError::NotPsd {
                    what: "source resistor coefficient",
                });
            }
            if !value.is_finite() || value <= 0.0 {
                return Err(PhsError::Unadmitted {
                    what: "source resistor coefficient",
                });
            }
            let weight=det::sqrt(value);
            rows[row*self.n+i]=weight;
            if let Some(j)=j { rows[row*self.n+j]=-weight; }
        }
        let root=if count>self.n {
            linear_exact::positive_heat::compress(&rows,count,self.n)?
        } else { rows };
        linear_exact::positive_heat::check_resistance_root(&self.matrix,&root,self.n)?;
        let witness=ResistanceWitness { matrix:self.matrix.clone(),root };
        Ok((self.matrix,Some(witness)))
    }
}

/// Compact radiation on the last flux: series `R = Re Z` and
/// added mass `L = −X/ω` from [`compact_radiation_impedance`].
///
/// `scale` is 1 on a physical-`U` line and `x_out²` on a ψ-line
/// so `Z_ψ = x² Z_phys`. Unflanged `X` is the Levine–Schwinger
/// `Δℓ = 0.6133 a`; flanged is `0.8216 a`. A flanged mouth
/// above the fit ceiling uses [`baffled_piston_impedance`].
/// `rad_foster = Some((off, n_br))` replaces the pin `R` with a
/// Foster match of `Re Z(ω)` (mass still comes from pin `X`).
/// Closed ends skip this.
#[allow(clippy::too_many_arguments)]// one coherent physics record/assembler
fn apply_open_mouth_radiation(
    q: &mut [f64],
    r: &mut SourceResistance,
    n: usize,
    last_flux: usize,
    density: f64,
    sound_speed: f64,
    radius: f64,
    omega: f64,
    scale: f64,
    flange: MouthFlange,
    rad_foster: Option<(usize, usize)>,
) -> Result<(), PhsError> {
    let (rr, xx) = mouth_impedance(density, sound_speed, radius, omega, flange)?;
    apply_t_junction_series(q, n, last_flux, (-xx / omega) * scale);
    if let Some((off, n_br)) = rad_foster
        && n_br > 0
    {
        let terms =
            foster_radiation_series(density, sound_speed, radius, omega, scale, flange, n_br)?;
        apply_foster_series_on_flux(q, r, n, last_flux, &terms, off);
        return Ok(());
    }
    r.ground(last_flux, rr * scale);
    Ok(())
}

fn mouth_impedance(
    density: f64,
    sound_speed: f64,
    radius: f64,
    omega: f64,
    flange: MouthFlange,
) -> Result<(f64, f64), PhsError> {
    match compact_radiation_impedance(density, sound_speed, radius, omega, flange) {
        Ok(z) => Ok(z),
        Err(_) if flange == MouthFlange::Flanged => {
            baffled_piston_impedance(density, sound_speed, radius, omega)
        }
        Err(e) => Err(e),
    }
}

fn foster_radiation_series(
    density: f64,
    sound_speed: f64,
    radius: f64,
    omega_pin: f64,
    scale: f64,
    flange: MouthFlange,
    n: usize,
) -> Result<Vec<(f64, f64)>, PhsError> {
    if n == 0 || !(radius > 0.0 && sound_speed > 0.0 && omega_pin > 0.0) {
        return Err(PhsError::Unadmitted {
            what: "radiation Foster window",
        });
    }
    let mut omega_hi = omega_pin * 8.0;
    if flange == MouthFlange::Unflanged {
        omega_hi = omega_hi.min(0.99 * sound_speed / radius);
    }
    let omega_lo = (omega_pin / 8.0).min(omega_hi / 4.0).max(omega_hi / 64.0);
    if !(omega_lo > 0.0 && omega_hi > omega_lo) {
        return Err(PhsError::Unadmitted {
            what: "radiation Foster window",
        });
    }
    let omegas = log_spaced(omega_lo, omega_hi, n);
    let mut samples = Vec::with_capacity(n);
    for &w in &omegas {
        let (rr, _) = mouth_impedance(density, sound_speed, radius, w, flange)?;
        samples.push((w, (rr * scale).max(1.0e-18)));
    }
    if samples.iter().all(|&(_, r)| r < 1.0e-18) {
        return Ok(omegas.into_iter().map(|w| (1.0e-18, w)).collect());
    }
    foster_match_re(&samples, n)
}

/// [`helmholtz_resonator`] whose damper is the outer end's compact radiation
/// resistance at the lossless natural frequency plus the caller's neck
/// viscothermal resistance (fs-duct's exact Bessel series loss on product
/// paths; this L2 crate does not own the duct model).
///
/// The same declared outer end supplies both `Re Z_rad(ω₀)` and its end
/// correction inside [`helmholtz_parts`]. Both resistances are frozen at
/// `ω₀`; frequency-dependent `R(ω)` is the tabulated-impedance path, not
/// this lumped zoo member.
///
/// # Errors
/// Admission errors from the resonator or the radiation fit, including its
/// `ka > 1` refusal; a negative or non-finite neck resistance.
pub fn helmholtz_resonator_radiating(
    volume: f64,
    neck_radius: f64,
    neck_length: f64,
    density: f64,
    sound_speed: f64,
    ends: NeckEnds,
    neck_resistance: f64,
) -> Result<PortHamiltonian, PhsError> {
    if !(neck_resistance >= 0.0 && neck_resistance.is_finite()) {
        return Err(PhsError::Unadmitted {
            what: "neck viscothermal resistance must be finite and non-negative",
        });
    }
    let (m_ac, stiffness, _) = helmholtz_parts(
        volume,
        neck_radius,
        neck_length,
        density,
        sound_speed,
        0.0,
        ends,
    )?;
    let omega0 = det::sqrt(stiffness / m_ac);
    let (r_rad, _) =
        compact_radiation_impedance(density, sound_speed, neck_radius, omega0, ends.outer)?;
    mass_spring_damper(m_ac, stiffness, r_rad + neck_resistance)
}

/// [`helmholtz_resonator`] whose outer end opens onto an exterior load that
/// the caller computes on the actual mouth, such as a boundary-element port
/// on the exterior skin. Only the inner end's correction enters
/// `L_eff = L + δ_in`: the outer end's mass and radiation resistance belong
/// to that exterior owner and are counted there, once. The damper is the
/// caller's neck viscothermal resistance alone.
///
/// # Errors
/// Admission errors on non-physical geometry or gas; a negative or
/// non-finite neck resistance.
pub fn helmholtz_resonator_exterior_mouth(
    volume: f64,
    neck_radius: f64,
    neck_length: f64,
    density: f64,
    sound_speed: f64,
    inner: MouthFlange,
    neck_resistance: f64,
) -> Result<PortHamiltonian, PhsError> {
    if !(neck_resistance >= 0.0 && neck_resistance.is_finite()) {
        return Err(PhsError::Unadmitted {
            what: "neck viscothermal resistance must be finite and non-negative",
        });
    }
    let (m_ac, stiffness, _) = helmholtz_parts_with(
        volume,
        neck_radius,
        neck_length,
        density,
        sound_speed,
        0.0,
        inner,
        None,
    )?;
    mass_spring_damper(m_ac, stiffness, neck_resistance)
}

/// Series connection of two impedance-causal 1-ports: same `u`,
/// `y = y_a + y_b`.
///
/// This is the ODE-form of stacked impedances (`Z = Z_a + Z_b`). It is
/// **not** Kirchhoff common-effort (same `p`, opposite `U`), which
/// remains a deferred DAE Dirac structure. Both systems must expose
/// exactly one port.
///
/// # Errors
/// [`PhsError::BadPortPairing`] unless both are 1-port; admission
/// errors on the composite.
pub fn series_impedance_ports(
    a: PortHamiltonian,
    b: PortHamiltonian,
) -> Result<PortHamiltonian, PhsError> {
    if a.m != 1 || b.m != 1 {
        return Err(PhsError::BadPortPairing);
    }
    let (na, nb) = (a.n, b.n);
    let n = na + nb;
    let mut j = vec![0.0; n * n];
    let mut r = vec![0.0; n * n];
    for i in 0..na {
        for k in 0..na {
            j[i * n + k] = a.j[i * na + k];
            r[i * n + k] = a.r[i * na + k];
        }
    }
    for i in 0..nb {
        for k in 0..nb {
            j[(na + i) * n + na + k] = b.j[i * nb + k];
            r[(na + i) * n + na + k] = b.r[i * nb + k];
        }
    }
    let mut g = vec![0.0; n];
    g[..na].copy_from_slice(&a.g[..na]);
    g[na..na + nb].copy_from_slice(&b.g[..nb]);
    let resistance_witness = compose_resistance_witness(&[&a, &b], n, &r)?;
    let storage = Box::new(SumStorage {
        a: (a.storage, na),
        b: (b.storage, nb),
    });
    let mut system = PortHamiltonian::new(n, 1, j, r, g, storage)?;
    system.resistance_witness = resistance_witness;
    Ok(system)
}

/// Two-port common-effort capacitor: both ports see the same pressure
/// `p = q / C`, and `q̇ = U₁ + U₂`.
///
/// This is the ODE image of a Kirchhoff effort junction with storage.
/// Identifying two *impedance-causal* ports at the same `p` without
/// this capacitor remains a DAE Dirac structure.
///
/// # Errors
/// [`PhsError::Unadmitted`] if `compliance` is not positive and finite.
pub fn common_effort_capacitor(compliance: f64) -> Result<PortHamiltonian, PhsError> {
    if !(compliance > 0.0 && compliance.is_finite()) {
        return Err(PhsError::Unadmitted {
            what: "common-effort compliance",
        });
    }
    let storage = Box::new(QuadraticStorage::new(vec![1.0 / compliance], 1)?);
    PortHamiltonian::new(1, 2, vec![0.0], vec![0.0], vec![1.0, 1.0], storage)
}

/// One implicit step of two 1-port systems sharing effort.
///
/// Finds `U_a` such that `p_a(U_a) = p_b(U_ext − U_a)` by Newton,
/// then commits those Gonzalez steps. This is the index-1 Kirchhoff
/// current law for impedance-causal ports (same `p`, flows sum to
/// `u_ext`). It is **not** a Dirac structure on the composite `J`
/// (that remains DAE). The capacitor [`common_effort_capacitor`] is
/// the ODE regularization of the same junction.
///
/// # Errors
/// [`PhsError::BadPortPairing`] unless both are 1-port;
/// [`PhsError::NewtonStalled`] if the algebraic split does not
/// close; step errors from either system.
pub fn kirchhoff_parallel_step(
    a: &PortHamiltonian,
    xa: &[f64],
    b: &PortHamiltonian,
    xb: &[f64],
    u_ext: f64,
    dt: f64,
) -> Result<(StepRecord, StepRecord), PhsError> {
    if a.m != 1 || b.m != 1 {
        return Err(PhsError::BadPortPairing);
    }
    if !u_ext.is_finite() {
        return Err(PhsError::Dimension {
            what: "external flow must be finite",
        });
    }
    let mut ua = 0.5 * u_ext;
    let mut rec_a = step(a, xa, &[ua], dt)?;
    let mut rec_b = step(b, xb, &[u_ext - ua], dt)?;
    let mut iterations = 0;
    for _ in 0..12 {
        let residual = rec_a.y[0] - rec_b.y[0];
        let scale = 1.0 + rec_a.y[0].abs() + rec_b.y[0].abs();
        if residual.abs() <= 1.0e-8 * scale {
            admit_default_newton_iterate(SolveBudget { relative: 1.0e-8, absolute: 0.0, max_iterations: 12 }
                .certificate(NewtonSite::KirchhoffParallel, residual.abs(), scale,
                    arithmetic_rounding_floor(3, rec_a.y[0].abs()+rec_b.y[0].abs()), iterations, 0)
                .with_rounding_allowance())?;
            return Ok((rec_a, rec_b));
        }
        let h = 1.0e-6 * (1.0 + ua.abs());
        let pa_plus = step(a, xa, &[ua + h], dt)?.y[0];
        let pb_minus = step(b, xb, &[u_ext - ua - h], dt)?.y[0];
        let deriv = (pa_plus - pb_minus - residual) / h;
        if deriv.abs() < 1.0e-18 {
            break;
        }
        ua -= residual / deriv;
        rec_a = step(a, xa, &[ua], dt)?;
        rec_b = step(b, xb, &[u_ext - ua], dt)?;
        iterations += 1;
    }
    let residual = rec_a.y[0] - rec_b.y[0];
    let scale = 1.0 + rec_a.y[0].abs() + rec_b.y[0].abs();
    admit_default_newton_iterate(
        SolveBudget {
            relative: 1.0e-8,
            absolute: 0.0,
            max_iterations: 12,
        }
        .certificate(
            NewtonSite::KirchhoffParallel,
            residual.abs(),
            scale,
            arithmetic_rounding_floor(3, rec_a.y[0].abs() + rec_b.y[0].abs()),
            iterations,
            0,
        )
        .with_rounding_allowance(),
    )?;
    Ok((rec_a, rec_b))
}

/// Regularized Coulomb traction [N]: `F = −μ N tanh(v / v_reg)`.
///
/// Dissipative by construction (`F v ≤ 0`). This is the memoryless
/// friction port — a bow, a brake, and a fault are the same law. The
/// stick reaction at exact rest is the `v_reg → 0` limit, not a
/// complementary constraint.
#[must_use]
pub fn regularized_coulomb(mu: f64, normal_n: f64, velocity: f64, v_reg: f64) -> f64 {
    #[allow(clippy::nonminimal_bool)] // NaN-aware: the "simpler" form drops the NaN refusal
    if !(mu >= 0.0 && v_reg > 0.0 && mu.is_finite() && v_reg.is_finite())
        || !normal_n.is_finite()
        || !velocity.is_finite()
    {
        return 0.0;
    }
    -mu * normal_n.abs() * det::tanh(velocity / v_reg)
}

fn helmholtz_parts(
    volume: f64,
    neck_radius: f64,
    neck_length: f64,
    density: f64,
    sound_speed: f64,
    resistance: f64,
    ends: NeckEnds,
) -> Result<(f64, f64, f64), PhsError> {
    helmholtz_parts_with(
        volume,
        neck_radius,
        neck_length,
        density,
        sound_speed,
        resistance,
        ends.inner,
        Some(ends.outer),
    )
}

/// `outer: None` leaves the outer end's correction to an exterior owner.
#[allow(clippy::too_many_arguments)]
fn helmholtz_parts_with(
    volume: f64,
    neck_radius: f64,
    neck_length: f64,
    density: f64,
    sound_speed: f64,
    resistance: f64,
    inner: MouthFlange,
    outer: Option<MouthFlange>,
) -> Result<(f64, f64, f64), PhsError> {
    if !(volume > 0.0
        && neck_radius > 0.0
        && neck_length >= 0.0
        && density > 0.0
        && sound_speed > 0.0
        && resistance >= 0.0
        && volume.is_finite()
        && neck_radius.is_finite()
        && neck_length.is_finite()
        && density.is_finite()
        && sound_speed.is_finite()
        && resistance.is_finite())
    {
        return Err(PhsError::Unadmitted {
            what: "helmholtz resonator parameters",
        });
    }
    let area = core::f64::consts::PI * neck_radius * neck_radius;
    // Left to right, as before: (L + δ_in) + δ_out.
    let mut l_eff = neck_length + neck_end_correction(neck_radius, inner)?;
    if let Some(outer) = outer {
        l_eff += neck_end_correction(neck_radius, outer)?;
    }
    let m_ac = density * l_eff / area;
    let c_ac = volume / (density * sound_speed * sound_speed);
    Ok((m_ac, 1.0 / c_ac, resistance))
}

/// Lossless LC ladder (discrete transmission line) with `cells` LC
/// cells: states alternate `[q_1, phi_1, q_2, phi_2, ...]` with
/// `H = sum q^2/(2C) + phi^2/(2L)`; the port drives the first cell.
///
/// # Errors
/// Admission errors on non-physical parameters.
pub fn lc_ladder(
    cells: usize,
    inductance: f64,
    capacitance: f64,
) -> Result<PortHamiltonian, PhsError> {
    if cells == 0 || inductance <= 0.0 || capacitance <= 0.0 {
        return Err(PhsError::Dimension {
            what: "lc ladder parameters",
        });
    }
    let n = 2 * cells;
    let mut q = vec![0.0; n * n];
    for cell in 0..cells {
        q[(2 * cell) * n + 2 * cell] = 1.0 / capacitance;
        q[(2 * cell + 1) * n + 2 * cell + 1] = 1.0 / inductance;
    }
    let mut j = vec![0.0; n * n];
    for cell in 0..cells {
        let (qi, pi) = (2 * cell, 2 * cell + 1);
        j[qi * n + pi] = 1.0;
        j[pi * n + qi] = -1.0;
        if cell + 1 < cells {
            let qn = 2 * (cell + 1);
            j[pi * n + qn] = -1.0;
            j[qn * n + pi] = 1.0;
        }
    }
    let r = vec![0.0; n * n];
    let mut g = vec![0.0; n];
    g[0] = 1.0;
    let storage = Box::new(QuadraticStorage::new(q, n)?);
    PortHamiltonian::new(n, 1, j, r, g, storage)
}

/// [`lc_ladder`] with a resistive termination on the last cell's
/// flux — the lumped image of a compact radiation (or any passive
/// load) at the far end of a discrete waveguide. `r_load = 0` is
/// the lossless ladder.
///
/// # Errors
/// Admission errors on non-physical parameters.
pub fn lc_ladder_terminated(
    cells: usize,
    inductance: f64,
    capacitance: f64,
    r_load: f64,
) -> Result<PortHamiltonian, PhsError> {
    if r_load < 0.0 || !r_load.is_finite() {
        return Err(PhsError::Unadmitted {
            what: "lc ladder termination resistance",
        });
    }
    let mut sys = lc_ladder(cells, inductance, capacitance)?;
    if r_load == 0.0 {
        return Ok(sys);
    }
    let n = sys.n;
    let last_p = n - 1;
    sys.r[last_p * n + last_p] = r_load;
    PortHamiltonian::new(n, sys.m, sys.j.into_entries(), sys.r.into_entries(), sys.g, sys.storage)
}

/// Inviscid acoustic cylinder as an LC ladder.
///
/// Per cell: inertance `ρ dx / A`, compliance `A dx /(ρ c²)`.
/// The inlet port is flow-in / effort-out (`u` = volume velocity,
/// `y` = pressure). `inlets = 2` puts two identical columns on the
/// first charge so a blow and a transformer body can share the
/// mouth. An open far end loads the last flux with compact-mouth
/// `Re Z_rad` and the same fit's mass `L = −X/ω` (unflanged
/// `Δℓ = 0.6133 a`) at the quarter-wave pin; a closed end is
/// lossless.
/// A stepped bore is [`acoustic_chain`]. Wall losses are the
/// optional [`ViscothermalPin`] on that chain — not Stokes–
/// Kirchhoff bulk `α` and not ISO 9613.
///
/// # Errors
/// Non-physical geometry, `cells < 2`, `inlets` not in `{1, 2}`,
/// or a radiation-fit refusal.
pub fn acoustic_cylinder(
    length: f64,
    radius: f64,
    density: f64,
    sound_speed: f64,
    cells: usize,
    open: bool,
    inlets: usize,
) -> Result<PortHamiltonian, PhsError> {
    acoustic_waveguide(
        length,
        radius,
        density,
        sound_speed,
        cells,
        open,
        inlets,
        &[],
    )
}

/// Side branch on an [`acoustic_chain`].
///
/// Open (`open_fraction = 1`): a compact neck is one inductor
/// shunted to atmosphere. A long neck (`kℓ > 0.2` or `ℓ > 4b`,
/// `ℓ` = chimney plus Dalmont inner — the flanged `0.8216 b`
/// lives on the last flux) is the same 2-cell LC line plus
/// flanged mouth the TMM chimney already is. A
/// [`ViscothermalPin`] puts the bore's all-regime series `R` on
/// a lumped neck, or the bore's per-cell wall law on a line.
/// Closed (`0`): the TMM cavity compliance `C = V /(ρ c²)` in
/// parallel with the station cell. A fraction `σ ∈ (0, 1)` is
/// `Y = σ Y_open + (1−σ) Y_closed`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AcousticTap {
    /// Station along the total length in `[0, 1]`.
    pub station: f64,
    /// Chimney / neck length [m] (end correction is added when open).
    pub neck_length: f64,
    /// Neck radius [m].
    pub neck_radius: f64,
    /// Opening in `[0, 1]` (`0` sealed, `1` fully open).
    pub open_fraction: f64,
}

/// Exact cylindrical viscothermal pin for an [`acoustic_chain`].
///
/// Zwikker–Kosten Bessel law at one frequency, shear number
/// `r_v = a √(ω ρ / μ)`. Both series inertia/resistance and thermal
/// compliance/conductance come from the same exact cylindrical law.
/// Evaluated at the quarter-wave pin. Zero viscosity is the
/// lossless mutation. `foster_branches > 0` collocates Foster
/// networks to Bessel Zwikker–Kosten `F(r_v)` at every shear
/// number (Poiseuille floor plus the `√ω` rise) and, on an
/// open mouth, to `Re Z_rad(ω)` of the compact / piston load
/// (the pin `X` still supplies the radiation mass). Full-spectrum
/// TMM remains the frequency-by-frequency fallback.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ViscothermalPin {
    /// Dynamic viscosity `μ` [Pa s].
    pub dynamic_viscosity: f64,
    /// Heat-capacity ratio `γ`.
    pub gamma: f64,
    /// Prandtl number `μ c_p / κ`.
    pub prandtl: f64,
    /// Log-spaced Foster branches for wide-tube series `√ω`.
    /// `0` is the lumped quarter-wave pin.
    pub foster_branches: usize,
}

impl Default for ViscothermalPin {
    fn default() -> Self {
        Self {
            dynamic_viscosity: 0.0,
            gamma: 1.4,
            prandtl: 0.71,
            foster_branches: 0,
        }
    }
}

/// Locally reacting wall on an [`acoustic_chain`].
///
/// Specific impedance under `e^{-iωt}` is `Z' = r − iωσ + i K/ω`
/// ([`wall_specific_impedance`]). Acoustic shunt on a cell of wall
/// area `A_w = 2π a dx` (`×√(1+s²)` on a taper) is the same LC the
/// bore already is: `L = σ / A_w`, `C = A_w/K`, series `R = r/A_w`,
/// joined at the cell compliance. `None` is a rigid wall; a
/// non-physical pin (`σ ≤ 0` or `K ≤ 0`) is refused.
/// This is not a plate, not a 3-D shell, and not mean flow.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WallPin {
    /// Surface density `σ` [kg/m²].
    pub surface_density: f64,
    /// Stiffness per unit area `K` [Pa/m].
    pub stiffness_per_area: f64,
    /// Specific resistance `r` [Pa s / m].
    pub resistance: f64,
}

/// Specific wall impedance `Z' = r − iωσ + i K/ω` under `e^{-iωt}`.
///
/// Mass-like reactance is negative imaginary, same as the compact
/// radiation fit. This is the frequency-domain image of the ODE
/// shunt `L = σ/A_w`, `C = A_w/K`, `R = r/A_w`.
///
/// # Errors
/// [`PhsError::Unadmitted`] on a non-physical pin or `ω`.
pub fn wall_specific_impedance(wall: &WallPin, omega: f64) -> Result<C64, PhsError> {
    if !(wall.surface_density > 0.0
        && wall.surface_density.is_finite()
        && wall.stiffness_per_area > 0.0
        && wall.stiffness_per_area.is_finite()
        && wall.resistance >= 0.0
        && wall.resistance.is_finite()
        && omega > 0.0
        && omega.is_finite())
    {
        return Err(PhsError::Unadmitted {
            what: "wall pin and frequency",
        });
    }
    Ok(C64::new(
        wall.resistance,
        -omega * wall.surface_density + wall.stiffness_per_area / omega,
    ))
}

/// Wall shunt admittance per unit length `Y' = 2π a / Z'` [m/Pa s].
///
/// # Errors
/// As [`wall_specific_impedance`], plus a non-physical radius.
pub fn wall_admittance_per_metre(wall: &WallPin, radius: f64, omega: f64) -> Result<C64, PhsError> {
    if !(radius > 0.0 && radius.is_finite()) {
        return Err(PhsError::Unadmitted {
            what: "wall radius",
        });
    }
    let z = wall_specific_impedance(wall, omega)?;
    Ok(z.recip().scale(2.0 * core::f64::consts::PI * radius))
}

/// One cylindrical run in an [`acoustic_chain`].
///
/// A muffler chamber, a constriction, and one slice of a cone
/// approximated by cylinders are this object. `cells` is the LC
/// resolution of this run only.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AcousticSection {
    /// Axial length [m].
    pub length: f64,
    /// Inlet radius [m].
    pub radius: f64,
    /// Outlet radius [m]. Equal to [`Self::radius`] (or `0`) is a cylinder;
    /// otherwise the run is a linear taper sliced into frustum cells by
    /// [`acoustic_chain`].
    pub outlet_radius: f64,
    /// LC cells in this run (`>= 1`; the chain as a whole needs `>= 2`).
    pub cells: usize,
}

impl AcousticSection {
    fn outlet(self) -> f64 {
        if self.outlet_radius > 0.0 {
            self.outlet_radius
        } else {
            self.radius
        }
    }
}

/// Inviscid uniform waveguide with optional open side branches.
///
/// Each compact open tap is a neck inertance shunted to `p = 0`
/// with compact-mouth `Re Z_rad`. A long neck is the 2-cell LC
/// line plus flanged mouth — a tone hole, a relief port, and a
/// side vent are this object. A closed pad adds the TMM cavity
/// compliance to the station cell (no extra state). A stepped
/// bore is [`acoustic_chain`].
///
/// # Errors
/// As [`acoustic_cylinder`], plus a bad tap station or neck.
#[allow(clippy::too_many_arguments)]// one coherent physics record/assembler
pub fn acoustic_waveguide(
    length: f64,
    radius: f64,
    density: f64,
    sound_speed: f64,
    cells: usize,
    open: bool,
    inlets: usize,
    taps: &[AcousticTap],
) -> Result<PortHamiltonian, PhsError> {
    acoustic_chain(
        &[AcousticSection {
            length,
            radius,
            outlet_radius: radius,
            cells,
        }],
        density,
        sound_speed,
        open,
        inlets,
        taps,
        None,
    )
}

/// Truncated cone as a 1-D wave on `ψ = x p`.
///
/// `ψ` obeys the planar wave equation on `[x₁, x₂]` from the
/// virtual apex. Physical variables are `p = ψ/x` and
/// `U = x U_ψ + (α/ρ) ∫ψ dt`. Mass conservation then reduces to the
/// plain ψ line `(α/(ρc²)) ψ_t = −∂ₓU_ψ`: the near-field term enters
/// only where ψ meets physical flow. At an interior tap it cancels,
/// because ψ is continuous; only `U_ψ` jumps, by `U_tap/x`. So the inlet
/// port carries the one Euler near-field shunt, `L = ρ x₁/α`
/// (physically the apex mass `ρ x₁/S₁`). Without it the lossless line
/// would reprint an inlet-radius cylinder (`Z_phys = Z_ψ / x₁²`).
/// Placing that shunt on every ψ-charge instead made the chain diverge
/// under refinement (frankensim-d1j6s).
/// An open mouth is the same compact `(R, X)` as the cylinder, on the
/// last ψ-flux with `Z_ψ = x_out² Z_phys`. Its own near-field term is
/// zero for `p = 0` and is neglected beside the radiation load (second
/// order in `Z_rad`). This is the time-domain image of the spherical
/// `e^{±ikx}/x` TMM, not a frustum LC slice. Equal end radii, and
/// narrowing tapers (whose inlet shunt would be a negative inertance),
/// are refused; [`acoustic_chain`] slices those into frustum cells.
///
/// # Errors
/// Non-physical or narrowing taper, `cells < 2`, `inlets` not in
/// `{1, 2}`, a bad tap, a bad pin, or a radiation-fit refusal.
#[allow(clippy::too_many_arguments)]// one coherent physics record/assembler
pub fn spherical_cone(
    inlet_radius: f64,
    outlet_radius: f64,
    length: f64,
    density: f64,
    sound_speed: f64,
    cells: usize,
    mouth: Option<MouthFlange>,
    inlets: usize,
    taps: &[AcousticTap],
    viscothermal: Option<&ViscothermalPin>,
) -> Result<PortHamiltonian, PhsError> {
    spherical_cone_wall(
        inlet_radius,
        outlet_radius,
        length,
        density,
        sound_speed,
        cells,
        mouth,
        inlets,
        taps,
        viscothermal,
        None,
    )
}

#[allow(clippy::too_many_arguments)] // one coherent physics record/assembler
#[allow(clippy::too_many_lines)] // one coherent physics stage
fn spherical_cone_wall(
    inlet_radius: f64,
    outlet_radius: f64,
    length: f64,
    density: f64,
    sound_speed: f64,
    cells: usize,
    mouth: Option<MouthFlange>,
    inlets: usize,
    taps: &[AcousticTap],
    viscothermal: Option<&ViscothermalPin>,
    wall: Option<&WallPin>,
) -> Result<PortHamiltonian, PhsError> {
    let slope = (outlet_radius - inlet_radius) / length;
    if cells < 2
        || !(inlet_radius > 0.0 && outlet_radius > 0.0 && length > 0.0)
        || slope <= 1.0e-15 * (1.0 + inlet_radius) / length
        || !(density > 0.0 && sound_speed > 0.0)
        || (inlets != 1 && inlets != 2)
    {
        return Err(PhsError::Unadmitted {
            what: "spherical cone parameters",
        });
    }
    if let Some(pin) = viscothermal
        && (!(pin.dynamic_viscosity >= 0.0
            && pin.dynamic_viscosity.is_finite()
            && pin.gamma > 1.0
            && pin.gamma.is_finite()
            && pin.prandtl > 0.0
            && pin.prandtl.is_finite())
            || pin.foster_branches > 8)
    {
        return Err(PhsError::Unadmitted {
            what: "viscothermal pin parameters",
        });
    }
    let x_in = inlet_radius / slope;
    let x_out = outlet_radius / slope;
    let alpha = core::f64::consts::PI * slope * slope;
    let dx = length / cells as f64;
    let n_line = 2 * cells;
    // One inlet near-field state.
    let n_nf = 1;
    let n_br = viscothermal.map_or(0, |p| p.foster_branches);
    let foster = n_br > 0 && viscothermal.is_some_and(|p| p.dynamic_viscosity > 0.0);
    let n_foster = if foster { cells * n_br * 2 } else { 0 };
    let l_psi = density * dx / alpha;
    let c_psi = alpha * dx / (density * sound_speed * sound_speed);
    let mut x_mid = Vec::with_capacity(cells);
    let mut radii = Vec::with_capacity(cells);
    let mut cell_x0 = Vec::with_capacity(cells);
    for i in 0..cells {
        let xa = x_in + dx * i as f64;
        let xb = xa + dx;
        let xm = f64::midpoint(xa, xb);
        x_mid.push(xm);
        radii.push((slope * xm).abs());
        cell_x0.push(dx * i as f64);
    }
    let omega_pin = core::f64::consts::PI * sound_speed / (2.0 * length);
    let (n_tap_states, n_tap_foster) = tap_open_budget(
        taps,
        length,
        &cell_x0,
        &radii,
        omega_pin,
        sound_speed,
        viscothermal,
    )?;
    let n_pad_foster = pad_foster_count(taps, viscothermal);
    let n_rad_foster = rad_foster_count(mouth, viscothermal);
    let n_wall = wall_state_count(cells, wall)?;
    let n = n_line
        + n_nf
        + n_tap_states
        + n_tap_foster
        + n_pad_foster
        + n_rad_foster
        + n_foster
        + n_wall;
    let mut q = vec![0.0; n * n];
    let mut j = vec![0.0; n * n];
    let mut r = SourceResistance::new(n);
    for cell in 0..cells {
        let (qi, pi) = (2 * cell, 2 * cell + 1);
        q[qi * n + qi] = 1.0 / c_psi;
        q[pi * n + pi] = 1.0 / l_psi;
        j[qi * n + pi] = 1.0;
        j[pi * n + qi] = -1.0;
        if cell + 1 < cells {
            let qn = 2 * (cell + 1);
            j[pi * n + qn] = -1.0;
            j[qn * n + pi] = 1.0;
        }
    }
    // The inlet psi-charge (state 0) carries the one near-field shunt.
    let nf = n_line;
    q[nf * n + nf] = alpha / (density * x_in);
    j[nf] = -1.0;
    j[nf * n] = 1.0;
    if let Some(pin) = viscothermal {
        for cell in 0..cells {
            let xm = x_mid[cell];
            let x2 = xm * xm;
            let r_phys = radii[cell];
            let (qi, pi) = (2 * cell, 2 * cell + 1);
            if foster {
                let r0_psi = 8.0 * pin.dynamic_viscosity / (density * r_phys * r_phys) * l_psi;
                r.ground(pi, r0_psi.max(0.0));
                let l_phys = l_psi / x2.abs().max(1.0e-18);
                let c_phys = c_psi * x2.abs();
                let terms_r = foster_bessel_series(
                    l_phys,
                    r_phys,
                    density,
                    pin.dynamic_viscosity,
                    omega_pin / 8.0,
                    omega_pin * 8.0,
                    n_br,
                )?;
                let terms_g = foster_bessel_shunt(
                    c_phys,
                    r_phys,
                    density,
                    pin,
                    omega_pin / 8.0,
                    omega_pin * 8.0,
                    n_br,
                )?;
                let off = n_line
                    + n_nf
                    + n_tap_states
                    + n_tap_foster
                    + n_pad_foster
                    + n_rad_foster
                    + cell * n_br * 2;
                for (k, &(gk, wk)) in terms_r.iter().enumerate() {
                    let lam = off + k;
                    let g_psi = gk * x2.abs();
                    q[lam * n + lam] = wk / g_psi;
                    r.edge(pi, lam, g_psi);
                }
                for (k, &(gk, wk)) in terms_g.iter().enumerate() {
                    let eta = off + n_br + k;
                    let g_psi = gk / x2.abs().max(1.0e-18);
                    q[eta * n + eta] = wk / g_psi;
                    r.edge(qi, eta, g_psi);
                }
            } else {
                let (r_series, g_shunt, l_scale, c_scale) = bessel_series_and_shunt(
                    l_psi / x2.abs().max(1.0e-18),
                    c_psi * x2.abs(),
                    r_phys,
                    density,
                    omega_pin,
                    pin,
                )?;
                q[qi * n + qi] /= c_scale;
                q[pi * n + pi] = 1.0 / (l_psi * l_scale);
                r.ground(qi, g_shunt / x2.abs().max(1.0e-18));
                r.ground(pi, r_series * x2.abs());
            }
        }
    }
    if let Some(flange) = mouth {
        apply_open_mouth_radiation(
            &mut q,
            &mut r,
            n,
            n_line - 1,
            density,
            sound_speed,
            outlet_radius,
            omega_pin,
            (x_out * x_out).abs(),
            flange,
            (n_rad_foster > 0).then_some((
                n_line + n_nf + n_tap_states + n_tap_foster + n_pad_foster,
                n_br,
            )),
        )?;
    }
    let mut open_state = 0usize;
    let mut open_foster = 0usize;
    let mut pad_i = 0usize;
    for tap in taps {
        if !tap_valid(tap) {
            return Err(PhsError::Unadmitted {
                what: "acoustic tap station and neck",
            });
        }
        let cell = tap_cell(tap.station, length, &cell_x0);
        let tap_q = 2 * cell;
        let sigma = tap.open_fraction.clamp(0.0, 1.0);
        if sigma < 1.0 {
            let rem = sealed_remainder(tap);
            let pad_off = (n_pad_foster > 0 && rem.neck_length > 0.0)
                .then_some(n_line + n_nf + n_tap_states + n_tap_foster + pad_i * n_br);
            if n_pad_foster > 0 && rem.neck_length > 0.0 {
                pad_i += 1;
            }
            apply_closed_pad(
                &mut q,
                &mut r,
                n,
                tap_q,
                &rem,
                density,
                sound_speed,
                omega_pin,
                viscothermal,
                pad_off,
            )?;
            if sigma <= 0.0 {
                continue;
            }
        }
        let b_eff = tap.neck_radius * sigma.sqrt();
        let ts = tap_open_series_length(tap, radii[cell], taps, length);
        apply_t_junction_series(&mut q, n, tap_q + 1, density * ts / alpha);
        let scale = 1.0 / x_mid[cell];
        let ell_line = tap.neck_length.max(0.0) + side_hole_inner_length(b_eff, radii[cell]);
        if tap_open_is_line(tap, radii[cell], omega_pin, sound_speed) {
            let base = n_line + n_nf + open_state;
            open_state += TAP_LINE_STATES;
            let tap_off = (n_tap_foster > 0).then_some(n_line + n_nf + n_tap_states + open_foster);
            if n_tap_foster > 0 {
                open_foster += TAP_LINE_STATES * n_br;
            }
            apply_tap_line(
                &mut q,
                &mut j,
                &mut r,
                n,
                tap_q,
                base,
                ell_line,
                b_eff,
                density,
                sound_speed,
                omega_pin,
                scale,
                viscothermal,
                tap_off,
            )?;
            continue;
        }
        let phi = n_line + n_nf + open_state;
        let tap_off = (n_tap_foster > 0).then_some(n_line + n_nf + n_tap_states + open_foster);
        open_state += 1;
        if n_tap_foster > 0 {
            open_foster += n_br;
        }
        let a_h = core::f64::consts::PI * b_eff * b_eff;
        let l_eff = side_hole_neck_length(tap.neck_length, b_eff, radii[cell]);
        let l_h = density * l_eff.max(1.0e-6) / a_h;
        j[tap_q * n + phi] = -scale;
        j[phi * n + tap_q] = scale;
        let r_ac = compact_radiation_impedance(
            density,
            sound_speed,
            b_eff,
            omega_pin,
            MouthFlange::Flanged,
        )
        .map_or(0.0, |(rr, _)| rr);
        apply_tap_neck_wall(
            &mut q,
            &mut r,
            n,
            phi,
            l_h,
            b_eff,
            density,
            omega_pin,
            r_ac,
            viscothermal,
            tap_off,
        )?;
    }
    if let Some(w) = wall {
        let wall_base =
            n_line + n_nf + n_tap_states + n_tap_foster + n_pad_foster + n_rad_foster + n_foster;
        let slant = (1.0 + slope * slope).sqrt();
        for cell in 0..cells {
            let area = 2.0 * core::f64::consts::PI * radii[cell] * dx * slant;
            apply_cell_wall(
                &mut q,
                &mut j,
                &mut r,
                n,
                2 * cell,
                wall_base + 2 * cell,
                area,
                w,
                1.0 / x_mid[cell],
            )?;
        }
    }
    let mut g = vec![0.0; n * inlets];
    let gin = 1.0 / x_in;
    g[0] = gin;
    if inlets == 2 {
        g[1] = gin;
    }
    let (r,resistance_witness)=r.finish()?;
    let mut system=PortHamiltonian::new(n, inlets, j, r, g, Box::new(QuadraticStorage::new(q, n)?))?;
    system.resistance_witness=resistance_witness;
    Ok(system)
}

/// Concatenated LC waveguide, optionally wide-tube lossy.
///
/// Each section has its own `L = ρ dx / A`, `C = A dx /(ρ c²)`.
/// Adjacent runs share the same series `J` as cells inside a run:
/// the interface is the area jump, not a special junction. A
/// tapered section is sliced into frustum cells: each cell's
/// inertance is the exact `∫ ρ/A dx = ρ dx/(π r_a r_b)` of its linear
/// radius and its compliance is the exact frustum volume, so cones,
/// flares and cone/cylinder joints converge to the conical-wave
/// impedance like the cylinder chain does (first order in `dx`, from
/// the inlet half cell). The ψ-line images that tapers used before
/// carried a near-field shunt on every cell and diverged under
/// refinement (frankensim-d1j6s).
/// Open taps sit at a station of the total length. A [`WallPin`]
/// is a locally reacting shunt LC on every cell
/// ([`acoustic_chain_mouth_wall`]). An open far end
/// loads the last flux with compact-mouth `Re Z_rad` and the same
/// fit's mass `L = −X/ω` (unflanged `Δℓ = 0.6133 a`, flanged
/// `0.8216 a`) at the quarter-wave pin of the total length, using
/// the last radius. [`acoustic_chain_mouth`] selects the flange.
/// A [`ViscothermalPin`] adds first-order Zwikker–Kosten `R` on
/// each inertance and thermal `G` on each compliance at that
/// same pin. `foster_branches > 0` replaces wide-tube series `R`
/// and thermal `G` with Foster `√ω` networks (extra states).
/// A [`ViscothermalPin`] also sits on each chimney neck (same
/// all-regime series `R` as the bore). A long neck is a 2-cell
/// LC shunt with that wall law on each chimney cell and a
/// flanged last flux. `foster_branches > 0` adds the bore's
/// Foster series on a lumped neck (extra states), or series
/// plus thermal Foster on each chimney cell of a line, and the
/// bore's thermal Foster on a sealed pad's remaining `C`. An
/// open mouth gets the same Foster count on `Re Z_rad(ω)` so
/// the ODE radiation resistance is not the quarter-wave pin.
/// Full-spectrum TMM remains the Bessel fallback.
///
/// # Errors
/// Empty chain, non-physical geometry, `inlets` not in `{1, 2}`,
/// fewer than two cells in total, a bad tap, a bad pin, or a
/// radiation-fit refusal.
pub fn acoustic_chain(
    sections: &[AcousticSection],
    density: f64,
    sound_speed: f64,
    open: bool,
    inlets: usize,
    taps: &[AcousticTap],
    viscothermal: Option<&ViscothermalPin>,
) -> Result<PortHamiltonian, PhsError> {
    acoustic_chain_mouth(
        sections,
        density,
        sound_speed,
        open.then_some(MouthFlange::Unflanged),
        inlets,
        taps,
        viscothermal,
    )
}

/// [`acoustic_chain`] with an explicit mouth. `None` is a pressure-release
/// far end: `p = 0` behind the last flux, without radiation, i.e. the
/// quarter-wave stop family. This form cannot impose `U = 0`, so it is
/// not a rigid closure (frankensim-gs17m).
/// [`MouthFlange::Unflanged`] is Levine–Schwinger, [`MouthFlange::Flanged`]
/// is the baffled load (`0.8216 a`, or the Rayleigh piston above
/// the compact-`ka` ceiling).
///
/// # Errors
/// As [`acoustic_chain`].
pub fn acoustic_chain_mouth(
    sections: &[AcousticSection],
    density: f64,
    sound_speed: f64,
    mouth: Option<MouthFlange>,
    inlets: usize,
    taps: &[AcousticTap],
    viscothermal: Option<&ViscothermalPin>,
) -> Result<PortHamiltonian, PhsError> {
    acoustic_chain_mouth_wall(
        sections,
        density,
        sound_speed,
        mouth,
        inlets,
        taps,
        viscothermal,
        None,
    )
}

/// [`acoustic_chain_mouth`] with a locally reacting wall.
///
/// # Errors
/// As [`acoustic_chain`], plus a bad wall pin.
#[allow(clippy::too_many_arguments)]// one coherent physics record/assembler
pub fn acoustic_chain_mouth_wall(
    sections: &[AcousticSection],
    density: f64,
    sound_speed: f64,
    mouth: Option<MouthFlange>,
    inlets: usize,
    taps: &[AcousticTap],
    viscothermal: Option<&ViscothermalPin>,
    wall: Option<&WallPin>,
) -> Result<PortHamiltonian, PhsError> {
    acoustic_chain_outlet_wall(
        sections,
        density,
        sound_speed,
        mouth.map_or(ChainOutlet::PressureRelease, ChainOutlet::Radiating),
        inlets,
        taps,
        viscothermal,
        wall,
    )
}

/// Far end of an acoustic chain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChainOutlet {
    /// `p = 0` behind the last flux, without radiation: the quarter-wave
    /// stop family under a flow-driven inlet.
    PressureRelease,
    /// Rigid closure, `U = 0`. The last flux is cut from the last charge, so
    /// the line is `N` charges and `N - 1` fluxes, and a flow-driven inlet
    /// sees the half-wave family. The cut flux stays in the state (at rest
    /// it stays at rest) so that tap and Foster offsets are unchanged.
    Rigid,
    /// Open mouth with the compact radiation load of this flange.
    Radiating(MouthFlange),
}

// Preserve the legacy automatic choice of the spherical psi-line.
fn spherical_chain_section(
    sections: &[AcousticSection],
    outlet: ChainOutlet,
) -> Option<&AcousticSection> {
    match sections {
        [section]
            if outlet != ChainOutlet::Rigid
                && section.outlet() - section.radius > 1.0e-15 * (1.0 + section.radius) =>
        {
            Some(section)
        }
        _ => None,
    }
}

/// [`acoustic_chain_mouth_wall`] with an explicit [`ChainOutlet`], the only
/// form that can impose a rigid closure (frankensim-gs17m).
///
/// # Errors
/// As [`acoustic_chain`], plus a bad wall pin.
#[allow(clippy::too_many_arguments)]// one coherent physics record/assembler
pub fn acoustic_chain_outlet_wall(
    sections: &[AcousticSection],
    density: f64,
    sound_speed: f64,
    outlet: ChainOutlet,
    inlets: usize,
    taps: &[AcousticTap],
    viscothermal: Option<&ViscothermalPin>,
    wall: Option<&WallPin>,
) -> Result<PortHamiltonian, PhsError> {
    let mouth = match outlet {
        ChainOutlet::Radiating(flange) => Some(flange),
        ChainOutlet::PressureRelease | ChainOutlet::Rigid => None,
    };
    // A lone widening taper is the psi-line cone, about ten times more
    // accurate per cell than frustum cells (b159b: -1.3e-2 vs -1.3e-1 at 8
    // cells). Narrowing tapers, multi-run chains with a taper and rigid
    // outlets are frustum cells: in psi variables U = 0 at the outlet needs a
    // negative near-field inertance, which no passive storage can hold.
    if let Some(s) = spherical_chain_section(sections, outlet) {
        return spherical_cone_wall(
            s.radius,
            s.outlet(),
            s.length,
            density,
            sound_speed,
            s.cells,
            mouth,
            inlets,
            taps,
            viscothermal,
            wall,
        );
    }
    acoustic_frustum_chain_outlet_wall(
        sections,
        density,
        sound_speed,
        outlet,
        inlets,
        taps,
        viscothermal,
        wall,
    )
}

/// The original compression-volume/volume-flow frustum chain, selected explicitly.
///
/// Every authored section is discretized using its actual conical cell volume
/// and series inertance, including a single widening cone. Unlike the legacy
/// automatic selection in [`acoustic_chain_outlet_wall`], this never changes to
/// spherical psi coordinates. Its terminal flow participates directly in the
/// same discrete volume balance as the inlet. Radiation, viscothermal, tap and
/// wall owners are unchanged; finite spatial resolution still needs admission.
///
/// # Errors
/// As [`acoustic_chain_outlet_wall`] for the original frustum-chain parameters.
#[allow(clippy::too_many_arguments)] // one coherent physics record/assembler
pub fn acoustic_frustum_chain_outlet_wall(
    sections: &[AcousticSection],
    density: f64,
    sound_speed: f64,
    outlet: ChainOutlet,
    inlets: usize,
    taps: &[AcousticTap],
    viscothermal: Option<&ViscothermalPin>,
    wall: Option<&WallPin>,
) -> Result<PortHamiltonian, PhsError> {
    acoustic_frustum_chain_outlet_wall_in_exterior(
        sections,
        density,
        sound_speed,
        density,
        sound_speed,
        outlet,
        inlets,
        taps,
        viscothermal,
        wall,
        None,
        None,
        None,
    )
}

// One assembly owns both media: the cells retain the interior, while only the
// original terminal radiation load receives the exterior. Separate side-mouth
// media are not represented here, so a distinct exterior with taps refuses.
#[allow(clippy::too_many_arguments)] // one coherent physics record/assembler
#[allow(clippy::too_many_lines)] // one coherent physics stage
fn acoustic_frustum_chain_outlet_wall_in_exterior(
    sections: &[AcousticSection],
    density: f64,
    sound_speed: f64,
    exterior_density: f64,
    exterior_sound_speed: f64,
    outlet: ChainOutlet,
    inlets: usize,
    taps: &[AcousticTap],
    viscothermal: Option<&ViscothermalPin>,
    wall: Option<&WallPin>,
    section_media: Option<&[acoustic_outlet::AcousticSectionMedium]>,
    cell_walls: Option<&[acoustic_outlet::AcousticCellWall]>,
    mut tap_terminals: Option<&mut Vec<acoustic_outlet::AcousticTapTerminal>>,
) -> Result<PortHamiltonian, PhsError> {
    if !(exterior_density.is_finite()
        && exterior_density > 0.0
        && exterior_sound_speed.is_finite()
        && exterior_sound_speed > 0.0)
    {
        return Err(PhsError::Unadmitted {
            what: "acoustic exterior density and sound speed must be positive and finite",
        });
    }
    if !taps.is_empty()
        && (density != exterior_density || sound_speed != exterior_sound_speed)
    {
        return Err(PhsError::Unadmitted {
            what: "distinct acoustic exterior requires separate side-mouth load owners",
        });
    }
    let uniform = acoustic_outlet::AcousticSectionMedium {
        density, sound_speed, viscothermal: viscothermal.copied(),
    };
    if section_media.is_some_and(|media| media.len() != sections.len() || !taps.is_empty()) {
        return Err(PhsError::Unadmitted {
            what: "regional acoustic media require one medium per section and no side taps",
        });
    }
    for medium in section_media.unwrap_or(core::slice::from_ref(&uniform)) {
        if !(medium.density.is_finite() && medium.density > 0.0
            && medium.sound_speed.is_finite() && medium.sound_speed > 0.0) {
            return Err(PhsError::Unadmitted { what: "acoustic medium parameters" });
        }
        if let Some(pin) = &medium.viscothermal
            && (!(pin.dynamic_viscosity >= 0.0 && pin.dynamic_viscosity.is_finite()
                && pin.gamma > 1.0 && pin.gamma.is_finite()
                && pin.prandtl > 0.0 && pin.prandtl.is_finite()) || pin.foster_branches > 8)
        {
            return Err(PhsError::Unadmitted { what: "viscothermal pin parameters" });
        }
    }
    let mouth = match outlet {
        ChainOutlet::Radiating(flange) => Some(flange),
        ChainOutlet::PressureRelease | ChainOutlet::Rigid => None,
    };
    let geometry = acoustic_outlet::acoustic_cell_geometry(sections)?;
    let n_cells = geometry.len();
    let last_radius = sections.last().expect("admitted geometry").outlet();
    if sections.is_empty()
        || n_cells < 2
        || !(density > 0.0 && sound_speed > 0.0)
        || (inlets != 1 && inlets != 2)
    {
        return Err(PhsError::Unadmitted {
            what: "acoustic chain parameters",
        });
    }
    if cell_walls.is_some_and(|walls| walls.len() != n_cells || wall.is_some() || !taps.is_empty()) {
        return Err(PhsError::Unadmitted {
            what: "cell walls require one complete wall per cell, no wall override and no side taps",
        });
    }
    let n_line = n_cells.checked_mul(2).ok_or(PhsError::Unadmitted {
        what: "acoustic state count overflow",
    })?;
    let mut inertances = Vec::with_capacity(n_cells);
    let mut compliances = Vec::with_capacity(n_cells);
    let mut radii = Vec::with_capacity(n_cells);
    let mut cell_x0 = Vec::with_capacity(n_cells);
    let mut cell_media = Vec::with_capacity(n_cells);
    for cell in &geometry {
        let medium = section_media.map_or(uniform, |media| media[cell.section]);
        cell_x0.push(cell.x0);
        inertances.push(medium.density * cell.axial_length / cell.inertance_area);
        compliances.push(cell.compression_area * cell.axial_length / (medium.density * medium.sound_speed * medium.sound_speed));
        cell_media.push(medium);
        radii.push(cell.radius);
    }
    let last = geometry.last().expect("admitted geometry");
    let total_length = last.x0 + last.axial_length;
    let omega_pin = match section_media {
        None => core::f64::consts::PI * sound_speed / (2.0 * total_length),
        Some(media) => {
            let travel_s: f64 = sections.iter().zip(media)
                .map(|(section, medium)| section.length / medium.sound_speed).sum();
            if !travel_s.is_finite() || travel_s <= 0.0 {
                return Err(PhsError::Unadmitted { what: "regional acoustic travel time" });
            }
            core::f64::consts::PI / (2.0 * travel_s)
        }
    };
    let n_br = viscothermal.map_or(0, |p| p.foster_branches);
    let mut cell_foster = vec![false; n_cells];
    for (cell, medium) in cell_media.iter().enumerate() {
        cell_foster[cell] = medium.viscothermal.is_some_and(|pin|
            pin.foster_branches > 0 && pin.dynamic_viscosity > 0.0);
    }
    // Two Foster networks per wide-tube cell: series √ω on the
    // inertance and the dual thermal √ω shunt on the compliance.
    let n_foster = cell_media.iter().zip(&cell_foster).map(|(medium, &active)|
        if active { 2 * medium.viscothermal.as_ref().expect("active pin").foster_branches } else { 0 }
    ).sum::<usize>();
    let (n_tap_states, n_tap_foster) = tap_open_budget(
        taps,
        total_length,
        &cell_x0,
        &radii,
        omega_pin,
        sound_speed,
        viscothermal,
    )?;
    let n_pad_foster = pad_foster_count(taps, viscothermal);
    let n_rad_foster = rad_foster_count(mouth, cell_media[n_cells - 1].viscothermal.as_ref());
    let n_wall = match cell_walls {
        Some(walls) => {
            for wall in walls { wall_state_count(1, Some(&wall.wall))?; }
            n_cells.checked_mul(2).ok_or(PhsError::Unadmitted { what: "wall cell count overflow" })?
        }
        None => wall_state_count(n_cells, wall)?,
    };
    let n = n_line + n_tap_states + n_tap_foster + n_pad_foster + n_rad_foster + n_foster + n_wall;
    let mut foster_off = vec![0usize; n_cells];
    let mut next_foster = n_line + n_tap_states + n_tap_foster + n_pad_foster + n_rad_foster;
    for cell in 0..n_cells {
        foster_off[cell] = next_foster;
        if cell_foster[cell] {
            next_foster += cell_media[cell].viscothermal.as_ref().expect("active pin").foster_branches * 2;
        }
    }
    let mut q = vec![0.0; n * n];
    let mut j = vec![0.0; n * n];
    let mut r = SourceResistance::new(n);
    for cell in 0..n_cells {
        let (qi, pi) = (2 * cell, 2 * cell + 1);
        q[qi * n + qi] = 1.0 / compliances[cell];
        q[pi * n + pi] = 1.0 / inertances[cell];
        j[qi * n + pi] = 1.0;
        j[pi * n + qi] = -1.0;
        if cell + 1 < n_cells {
            let qn = 2 * (cell + 1);
            j[pi * n + qn] = -1.0;
            j[qn * n + pi] = 1.0;
        }
    }
    if outlet == ChainOutlet::Rigid {
        let (q_last, p_last) = (n_line - 2, n_line - 1);
        j[p_last * n + q_last] = 0.0;
        j[q_last * n + p_last] = 0.0;
    }
    for (cell, medium) in cell_media.iter().enumerate() {
        if let Some(pin) = &medium.viscothermal {
            let density = medium.density;
            let n_br = pin.foster_branches;
            let (r_series, g_shunt, l_scale, c_scale) = bessel_series_and_shunt(
                inertances[cell],
                compliances[cell],
                radii[cell],
                density,
                omega_pin,
                pin,
            )?;
            let (qi, pi) = (2 * cell, 2 * cell + 1);
            if cell_foster[cell] {
                let r0 = 8.0 * pin.dynamic_viscosity / (density * radii[cell] * radii[cell])
                    * inertances[cell];
                r.ground(pi, r0.max(0.0));
                let terms_r = foster_bessel_series(
                    inertances[cell],
                    radii[cell],
                    density,
                    pin.dynamic_viscosity,
                    omega_pin / 8.0,
                    omega_pin * 8.0,
                    n_br,
                )?;
                let terms_g = foster_bessel_shunt(
                    compliances[cell],
                    radii[cell],
                    density,
                    pin,
                    omega_pin / 8.0,
                    omega_pin * 8.0,
                    n_br,
                )?;
                for (k, &(gk, wk)) in terms_r.iter().enumerate() {
                    let lam = foster_off[cell] + k;
                    q[lam * n + lam] = wk / gk;
                    r.edge(pi, lam, gk);
                }
                for (k, &(gk, wk)) in terms_g.iter().enumerate() {
                    let eta = foster_off[cell] + n_br + k;
                    q[eta * n + eta] = wk / gk;
                    r.edge(qi, eta, gk);
                }
            } else {
                q[qi * n + qi] /= c_scale;
                q[pi * n + pi] = 1.0 / (inertances[cell] * l_scale);
                r.ground(qi, g_shunt);
                r.ground(pi, r_series);
            }
        }
    }
    if let Some(flange) = mouth {
        apply_open_mouth_radiation(
            &mut q,
            &mut r,
            n,
            n_line - 1,
            exterior_density,
            exterior_sound_speed,
            last_radius,
            omega_pin,
            1.0,
            flange,
            (n_rad_foster > 0)
                .then_some((n_line + n_tap_states + n_tap_foster + n_pad_foster, n_rad_foster)),
        )?;
    }
    let mut open_state = 0usize;
    let mut open_foster = 0usize;
    let mut pad_i = 0usize;
    for (tap_index, tap) in taps.iter().enumerate() {
        if !tap_valid(tap) {
            return Err(PhsError::Unadmitted {
                what: "acoustic tap station and neck",
            });
        }
        let cell = tap_cell(tap.station, total_length, &cell_x0);
        let tap_q = 2 * cell;
        let sigma = tap.open_fraction.clamp(0.0, 1.0);
        if sigma < 1.0 {
            let rem = sealed_remainder(tap);
            let pad_off = (n_pad_foster > 0 && rem.neck_length > 0.0)
                .then_some(n_line + n_tap_states + n_tap_foster + pad_i * n_br);
            if n_pad_foster > 0 && rem.neck_length > 0.0 {
                pad_i += 1;
            }
            apply_closed_pad(
                &mut q,
                &mut r,
                n,
                tap_q,
                &rem,
                density,
                sound_speed,
                omega_pin,
                viscothermal,
                pad_off,
            )?;
            if sigma <= 0.0 {
                continue;
            }
        }
        let b_eff = tap.neck_radius * sigma.sqrt();
        // Capture the coordinate selected by this owner, before any observer
        // sees the complete system. Open area is already in the native L/C;
        // physical volume flow needs only the bore's orientation transform.
        let mut record_terminal = |coordinate| {
            if let Some(terminals) = tap_terminals.as_mut() {
                terminals.push(acoustic_outlet::AcousticTapTerminal {
                    tap_index, station: tap.station, effective_radius_m: b_eff,
                    coordinate, orientation: if cell % 2 == 0 { 1.0 } else { -1.0 },
                });
            }
        };
        let ts = tap_open_series_length(tap, radii[cell], taps, total_length);
        let a_bore = core::f64::consts::PI * radii[cell] * radii[cell];
        apply_t_junction_series(&mut q, n, tap_q + 1, density * ts / a_bore);
        let ell_line = tap.neck_length.max(0.0) + side_hole_inner_length(b_eff, radii[cell]);
        if tap_open_is_line(tap, radii[cell], omega_pin, sound_speed) {
            let base = n_line + open_state;
            open_state += TAP_LINE_STATES;
            let tap_off = (n_tap_foster > 0).then_some(n_line + n_tap_states + open_foster);
            if n_tap_foster > 0 {
                open_foster += TAP_LINE_STATES * n_br;
            }
            apply_tap_line(
                &mut q,
                &mut j,
                &mut r,
                n,
                tap_q,
                base,
                ell_line,
                b_eff,
                density,
                sound_speed,
                omega_pin,
                1.0,
                viscothermal,
                tap_off,
            )?;
            record_terminal(base + 2 * TAP_LINE_CELLS);
            continue;
        }
        let phi = n_line + open_state;
        let tap_off = (n_tap_foster > 0).then_some(n_line + n_tap_states + open_foster);
        open_state += 1;
        if n_tap_foster > 0 {
            open_foster += n_br;
        }
        let a_h = core::f64::consts::PI * b_eff * b_eff;
        let l_eff = side_hole_neck_length(tap.neck_length, b_eff, radii[cell]);
        let l_h = density * l_eff.max(1.0e-6) / a_h;
        j[tap_q * n + phi] = -1.0;
        j[phi * n + tap_q] = 1.0;
        let r_ac = compact_radiation_impedance(
            density,
            sound_speed,
            b_eff,
            omega_pin,
            MouthFlange::Flanged,
        )
        .map_or(0.0, |(rr, _)| rr);
        apply_tap_neck_wall(
            &mut q,
            &mut r,
            n,
            phi,
            l_h,
            b_eff,
            density,
            omega_pin,
            r_ac,
            viscothermal,
            tap_off,
        )?;
        record_terminal(phi);
    }
    let wall_base = n_line + n_tap_states + n_tap_foster + n_pad_foster + n_rad_foster + n_foster;
    if wall.is_some() || cell_walls.is_some() {
        for cell in 0..n_cells {
            let dx = if cell + 1 < n_cells {
                cell_x0[cell + 1] - cell_x0[cell]
            } else {
                total_length - cell_x0[cell]
            };
            let strip = if cell_walls.is_some() { geometry[cell].wall_strip_length } else { dx };
            let area = 2.0 * core::f64::consts::PI * radii[cell] * strip;
            let w = cell_walls.map_or_else(|| wall.expect("admitted numerical wall"), |walls| &walls[cell].wall);
            apply_cell_wall(
                &mut q,
                &mut j,
                &mut r,
                n,
                2 * cell,
                wall_base + 2 * cell,
                area,
                w,
                1.0,
            )?;
        }
    }
    let mut g = vec![0.0; n * inlets];
    g[0] = 1.0;
    if inlets == 2 {
        g[1] = 1.0;
    }
    let (r,resistance_witness)=r.finish()?;
    let mut system=PortHamiltonian::new(n, inlets, j, r, g, Box::new(QuadraticStorage::new(q, n)?))?;
    system.resistance_witness=resistance_witness;
    if let Some(walls) = cell_walls {
        let mut branches = Vec::new();
        for (cell, wall) in walls.iter().enumerate() {
            let area = geometry[cell].wall_area_m2();
            for arm in &wall.relaxation {
                let mut projection = vec![0.0; n];
                projection[wall_base + 2 * cell] = 1.0;
                branches.push(RelaxationBranch {
                    projection, stiffness: arm.stiffness_per_area / area,
                    relaxation_time_s: arm.relaxation_time_s,
                });
            }
        }
        system = system.with_relaxation_branches(branches)?;
    }
    Ok(system)
}

fn tap_valid(tap: &AcousticTap) -> bool {
    tap.station >= 0.0
        && tap.station <= 1.0
        && tap.neck_length >= 0.0
        && tap.neck_radius > 0.0
        && tap.open_fraction.is_finite()
        && (0.0..=1.0).contains(&tap.open_fraction)
}

fn sealed_remainder(tap: &AcousticTap) -> AcousticTap {
    let sigma = tap.open_fraction.clamp(0.0, 1.0);
    let mut sealed = *tap;
    sealed.neck_length *= 1.0 - sigma;
    sealed.open_fraction = 0.0;
    sealed
}

fn tap_cell(station: f64, length: f64, cell_x0: &[f64]) -> usize {
    let pos = station * length;
    let mut cell = 0usize;
    for (i, &x0) in cell_x0.iter().enumerate() {
        if x0 <= pos {
            cell = i;
        }
    }
    cell
}

#[allow(clippy::too_many_arguments)]// one coherent physics record/assembler
fn apply_closed_pad(
    q: &mut [f64],
    r: &mut SourceResistance,
    n: usize,
    tap_q: usize,
    tap: &AcousticTap,
    density: f64,
    sound_speed: f64,
    omega: f64,
    pin: Option<&ViscothermalPin>,
    foster_off: Option<usize>,
) -> Result<(), PhsError> {
    if !(tap.neck_length > 0.0) {
        return Ok(());
    }
    let vol = core::f64::consts::PI * tap.neck_radius * tap.neck_radius * tap.neck_length;
    let c_h = vol / (density * sound_speed * sound_speed);
    if !(c_h > 0.0 && c_h.is_finite()) || q[tap_q * n + tap_q] <= 0.0 {
        return Err(PhsError::Unadmitted {
            what: "closed pad volume",
        });
    }
    let c0 = 1.0 / q[tap_q * n + tap_q];
    q[tap_q * n + tap_q] = 1.0 / (c0 + c_h);
    if let Some(p) = pin {
        if let Some(off) = foster_off
            && p.foster_branches > 0
            && p.dynamic_viscosity > 0.0
        {
            let terms = foster_bessel_shunt(
                c_h,
                tap.neck_radius,
                density,
                p,
                omega / 8.0,
                omega * 8.0,
                p.foster_branches,
            )?;
            apply_foster_series_on_flux(q, r, n, tap_q, &terms, off);
            return Ok(());
        }
        let (_, g, _, c_scale) = bessel_series_and_shunt(0.0, c_h, tap.neck_radius, density, omega, p)?;
        q[tap_q * n + tap_q] = 1.0 / (c0 + c_h * c_scale);
        r.ground(tap_q, g);
    }
    Ok(())
}

/// Series `R` and scaled `L` of a neck inductor under a pin.
fn tap_viscothermal(
    l_h: f64,
    neck_radius: f64,
    density: f64,
    omega: f64,
    pin: Option<&ViscothermalPin>,
) -> Result<(f64, f64), PhsError> {
    let Some(pin) = pin else {
        return Ok((0.0, l_h));
    };
    let (r_series, _, l_scale, _) =
        bessel_series_and_shunt(l_h, 0.0, neck_radius, density, omega, pin)?;
    Ok((r_series, l_h * l_scale))
}

fn tap_foster_count(n_tap: usize, pin: Option<&ViscothermalPin>) -> usize {
    match pin {
        Some(p) if p.foster_branches > 0 && p.dynamic_viscosity > 0.0 => n_tap * p.foster_branches,
        _ => 0,
    }
}

fn rad_foster_count(mouth: Option<MouthFlange>, pin: Option<&ViscothermalPin>) -> usize {
    match (mouth, pin) {
        (Some(_), Some(p)) if p.foster_branches > 0 && p.dynamic_viscosity > 0.0 => {
            p.foster_branches
        }
        _ => 0,
    }
}

fn wall_state_count(n_cells: usize, wall: Option<&WallPin>) -> Result<usize, PhsError> {
    let Some(w) = wall else {
        return Ok(0);
    };
    if !(w.surface_density > 0.0
        && w.surface_density.is_finite()
        && w.stiffness_per_area > 0.0
        && w.stiffness_per_area.is_finite()
        && w.resistance >= 0.0
        && w.resistance.is_finite())
    {
        return Err(PhsError::Unadmitted {
            what: "wall pin surface density, stiffness, and resistance",
        });
    }
    Ok(2 * n_cells)
}

#[allow(clippy::too_many_arguments)]// one coherent physics record/assembler
fn apply_cell_wall(
    q: &mut [f64],
    j: &mut [f64],
    r: &mut SourceResistance,
    n: usize,
    tap_q: usize,
    base: usize,
    area: f64,
    wall: &WallPin,
    junction_scale: f64,
) -> Result<(), PhsError> {
    if !(area > 0.0 && area.is_finite()) {
        return Err(PhsError::Unadmitted {
            what: "wall cell area",
        });
    }
    let c_w = area / wall.stiffness_per_area;
    let l_w = wall.surface_density / area;
    let r_w = wall.resistance / area;
    if !(c_w > 0.0 && l_w > 0.0 && r_w.is_finite()) {
        return Err(PhsError::Unadmitted {
            what: "wall cell LCR",
        });
    }
    let (w_q, w_p) = (base, base + 1);
    q[w_q * n + w_q] = 1.0 / c_w;
    q[w_p * n + w_p] = 1.0 / l_w;
    j[tap_q * n + w_p] = -junction_scale;
    j[w_p * n + tap_q] = junction_scale;
    j[w_q * n + w_p] = 1.0;
    j[w_p * n + w_q] = -1.0;
    r.ground(w_p, r_w.max(0.0));
    Ok(())
}

fn pad_foster_count(taps: &[AcousticTap], pin: Option<&ViscothermalPin>) -> usize {
    match pin {
        Some(p) if p.foster_branches > 0 && p.dynamic_viscosity > 0.0 => {
            taps.iter()
                .filter(|t| t.open_fraction.clamp(0.0, 1.0) < 1.0 && t.neck_length > 0.0)
                .count()
                * p.foster_branches
        }
        _ => 0,
    }
}

fn apply_foster_series_on_flux(
    q: &mut [f64],
    r: &mut SourceResistance,
    n: usize,
    flux: usize,
    terms: &[(f64, f64)],
    off: usize,
) {
    for (k, &(gk, wk)) in terms.iter().enumerate() {
        let lam = off + k;
        q[lam * n + lam] = wk / gk;
        r.edge(flux, lam, gk);
    }
}

/// Chimney cells on a long open tap. Two is the coarsest LC
/// line that can quarter-wave; short necks stay one inductor.
const TAP_LINE_CELLS: usize = 2;
// Two pressure cells and three fluxes: half-length end legs enclose the
// original full compression volume and preserve its total axial inertance.
const TAP_LINE_STATES: usize = 2 * TAP_LINE_CELLS + 1;

/// Open-hole line length: chimney plus Dalmont inner. The
/// wall-flanged `0.8216 b` sits on the last flux, same as TMM.
fn tap_is_line(ell: f64, radius: f64, omega: f64, sound_speed: f64) -> bool {
    radius > 0.0
        && sound_speed > 0.0
        && ell > 0.0
        && (omega / sound_speed * ell > 0.2 || ell > 4.0 * radius)
}

fn tap_open_is_line(tap: &AcousticTap, bore_r: f64, omega: f64, sound_speed: f64) -> bool {
    let ell = tap.neck_length.max(0.0) + side_hole_inner_length(tap.neck_radius, bore_r);
    tap_is_line(ell, tap.neck_radius, omega, sound_speed)
}

fn tap_open_budget(
    taps: &[AcousticTap],
    length: f64,
    cell_x0: &[f64],
    radii: &[f64],
    omega: f64,
    sound_speed: f64,
    pin: Option<&ViscothermalPin>,
) -> Result<(usize, usize), PhsError> {
    let n_br = pin.map_or(0, |p| p.foster_branches);
    let foster_on = n_br > 0 && pin.is_some_and(|p| p.dynamic_viscosity > 0.0);
    let mut n_tap_states = 0usize;
    let mut n_tap_foster = 0usize;
    for tap in taps {
        if !tap_valid(tap) {
            return Err(PhsError::Unadmitted {
                what: "acoustic tap station and neck",
            });
        }
        if tap.open_fraction.clamp(0.0, 1.0) <= 0.0 {
            continue;
        }
        let cell = tap_cell(tap.station, length, cell_x0);
        if tap_open_is_line(tap, radii[cell], omega, sound_speed) {
            n_tap_states += TAP_LINE_STATES;
            if foster_on {
                n_tap_foster += TAP_LINE_STATES * n_br;
            }
        } else {
            n_tap_states += 1;
            n_tap_foster += tap_foster_count(1, pin);
        }
    }
    Ok((n_tap_states, n_tap_foster))
}

/// Two compression cells between half-length inlet/outlet inductors and
/// one full-length interior inductor. The added terminal flux leaves the
/// final compression cell and alone carries the existing flanged mouth load.
/// Thus total axial L/C are unchanged and d(sum q)/dt = U_in - U_out.
#[allow(clippy::too_many_arguments)]// one coherent physics record/assembler
fn apply_tap_line(
    q: &mut [f64],
    j: &mut [f64],
    r: &mut SourceResistance,
    n: usize,
    tap_q: usize,
    base: usize,
    length: f64,
    radius: f64,
    density: f64,
    sound_speed: f64,
    omega: f64,
    junction_scale: f64,
    pin: Option<&ViscothermalPin>,
    foster_off: Option<usize>,
) -> Result<(), PhsError> {
    let dx = length.max(1.0e-6) / TAP_LINE_CELLS as f64;
    let area = core::f64::consts::PI * radius * radius;
    if !(area > 0.0 && density > 0.0 && sound_speed > 0.0) {
        return Err(PhsError::Unadmitted {
            what: "acoustic tap line geometry",
        });
    }
    let l_cell = density * dx / area;
    let c_cell = area * dx / (density * sound_speed * sound_speed);
    for cell in 0..TAP_LINE_CELLS {
        let qi = base + 2 * cell;
        let pi = qi + 1;
        q[qi * n + qi] = 1.0 / c_cell;
        let inertance = if cell == 0 { 0.5 * l_cell } else { l_cell };
        q[pi * n + pi] = 1.0 / inertance;
        j[qi * n + pi] = 1.0;
        j[pi * n + qi] = -1.0;
    }
    // Pressure-driven line: L0 between the station and C0 (the
    // pair already puts C0 on the right of L0). L_k between
    // C_{k-1} and C_k uses the lumped-neck left-side sign so
    // ẋ_L = p_left − p_right. The bore Cauer-II "L_i → next C"
    // link would star L0 onto C0 and C1 at once.
    let p0 = base + 1;
    j[tap_q * n + p0] = -junction_scale;
    j[p0 * n + tap_q] = junction_scale;
    for cell in 1..TAP_LINE_CELLS {
        let qi_prev = base + 2 * (cell - 1);
        let pi = base + 2 * cell + 1;
        j[pi * n + qi_prev] = 1.0;
        j[qi_prev * n + pi] = -1.0;
    }
    let outlet_flux = base + 2 * TAP_LINE_CELLS;
    let last_charge = base + 2 * (TAP_LINE_CELLS - 1);
    q[outlet_flux * n + outlet_flux] = 1.0 / (0.5 * l_cell);
    j[last_charge * n + outlet_flux] = -1.0;
    j[outlet_flux * n + last_charge] = 1.0;
    if let Some(p) = pin {
        let n_br = p.foster_branches;
        for cell in 0..=TAP_LINE_CELLS {
            let terminal = cell == TAP_LINE_CELLS;
            let qi = base + 2 * cell;
            let pi = if terminal { outlet_flux } else { qi + 1 };
            let inertance = if cell == 0 || terminal { 0.5 * l_cell } else { l_cell };
            let compliance = if terminal { 0.0 } else { c_cell };
            if n_br > 0 && p.dynamic_viscosity > 0.0 {
                if let Some(off0) = foster_off {
                    let off = off0 + cell * n_br * 2;
                    let r0 = 8.0 * p.dynamic_viscosity / (density * radius * radius) * inertance;
                    r.ground(pi, r0.max(0.0));
                    let terms_r = foster_bessel_series(
                        inertance,
                        radius,
                        density,
                        p.dynamic_viscosity,
                        omega / 8.0,
                        omega * 8.0,
                        n_br,
                    )?;
                    apply_foster_series_on_flux(q, r, n, pi, &terms_r, off);
                    if !terminal {
                        let terms_g = foster_bessel_shunt(
                            c_cell, radius, density, p, omega / 8.0, omega * 8.0, n_br,
                        )?;
                        apply_foster_series_on_flux(q, r, n, qi, &terms_g, off + n_br);
                    }
                }
            } else {
                let (r_series, g_shunt, l_scale, c_scale) =
                    bessel_series_and_shunt(inertance, compliance, radius, density, omega, p)?;
                if !terminal {
                    q[qi * n + qi] /= c_scale;
                    r.ground(qi, g_shunt);
                }
                q[pi * n + pi] = 1.0 / (inertance * l_scale);
                r.ground(pi, r_series);
            }
        }
    }
    apply_open_mouth_radiation(
        q,
        r,
        n,
        outlet_flux,
        density,
        sound_speed,
        radius,
        omega,
        1.0,
        MouthFlange::Flanged,
        None,
    )
}

/// Lumped all-regime neck `R`, or the same Foster series the bore
/// already uses (`R0` + residual) when `foster_off` is set.
#[allow(clippy::too_many_arguments)]// one coherent physics record/assembler
fn apply_tap_neck_wall(
    q: &mut [f64],
    r: &mut SourceResistance,
    n: usize,
    phi: usize,
    l_h: f64,
    neck_radius: f64,
    density: f64,
    omega: f64,
    r_ac: f64,
    pin: Option<&ViscothermalPin>,
    foster_off: Option<usize>,
) -> Result<(), PhsError> {
    if let (Some(p), Some(off)) = (pin, foster_off)
        && p.foster_branches > 0
        && p.dynamic_viscosity > 0.0
    {
        q[phi * n + phi] = 1.0 / l_h.max(1.0e-18);
        let r0 = 8.0 * p.dynamic_viscosity / (density * neck_radius * neck_radius) * l_h;
        r.ground(phi, r_ac + r0.max(0.0));
        let terms = foster_bessel_series(
            l_h,
            neck_radius,
            density,
            p.dynamic_viscosity,
            omega / 8.0,
            omega * 8.0,
            p.foster_branches,
        )?;
        apply_foster_series_on_flux(q, r, n, phi, &terms, off);
        return Ok(());
    }
    let (r_wall, l_used) = tap_viscothermal(l_h, neck_radius, density, omega, pin)?;
    q[phi * n + phi] = 1.0 / l_used;
    r.ground(phi, r_ac + r_wall);
    Ok(())
}

/// Exact Bessel wall law at a pin: `(R, G, L/L0, C/C0)`.
/// The zero-viscosity mutation is explicitly lossless. Invalid pin values
/// refuse; an unevaluated Bessel response never becomes a zero-loss model.
fn bessel_series_and_shunt(
    inertance: f64,
    compliance: f64,
    radius: f64,
    density: f64,
    omega: f64,
    pin: &ViscothermalPin,
) -> Result<(f64, f64, f64, f64), PhsError> {
    if ![radius, density, omega, pin.prandtl].iter().all(|v| v.is_finite() && *v > 0.0)
        || ![inertance, compliance, pin.dynamic_viscosity].iter().all(|v| v.is_finite() && *v >= 0.0)
        || !(pin.gamma >= 1.0 && pin.gamma.is_finite()) {
        return Err(PhsError::Unadmitted {
            what: "Bessel viscothermal pin parameters",
        });
    }
    if pin.dynamic_viscosity == 0.0 { return Ok((0.0, 0.0, 1.0, 1.0)); }
    let rv = radius * det::sqrt(omega * density / pin.dynamic_viscosity);
    let series = C64::new(0.0, 1.0) / zk_one_minus_f(rv)?;
    let rt = rv * det::sqrt(pin.prandtl);
    let ft = zwikker_kosten_f(rt)?;
    let result = (omega * inertance * series.re,
        -omega * compliance * (pin.gamma - 1.0) * ft.im,
        series.im, 1.0 + (pin.gamma - 1.0) * ft.re);
    if ![result.0,result.1,result.2,result.3].iter().all(|v| v.is_finite() && *v >= 0.0)
        || result.2 <= 0.0 || result.3 <= 0.0 {
        return Err(PhsError::Unadmitted {
            what: "Bessel viscothermal pin response",
        });
    }
    Ok(result)
}

/// Foster terms `g s / (s + ω_k)` for the wall law `gain · √ω`.
///
/// Each term is a parallel RL in series with the cell inertance:
/// `Re Z(jω) = Σ g_k ω² / (ω² + ω_k²)`. Poles are log-spaced on
/// `[ω_lo, ω_hi]`. The residues are the trapezoidal rule in `ln p` of
/// the exact Stieltjes form `√ω (1 - i) = (√2/π) ∫₀^∞ s/(s+p) p^(-1/2) dp`
/// (`s = -iω`), so every residue is positive and the network passive
/// with no fallback. The tails beyond the window go to the end poles
/// (`2√p` each, exact as ω/ω_lo → ∞ and ω/ω_hi → 0). One term
/// collocates at its pole. This is not the Bessel TMM and not a
/// tabulated FIR.
///
/// # Errors
/// Non-physical gain, frequency window, or empty `n`.
pub fn foster_sqrt_omega_terms(
    gain: f64,
    omega_lo: f64,
    omega_hi: f64,
    n: usize,
) -> Result<Vec<(f64, f64)>, PhsError> {
    if n == 0
        || n > 8
        || !(gain > 0.0 && gain.is_finite())
        || !(omega_lo > 0.0)
        || !(omega_hi > omega_lo && omega_hi.is_finite())
    {
        return Err(PhsError::Unadmitted {
            what: "Foster √ω window",
        });
    }
    let omegas = log_spaced(omega_lo, omega_hi, n);
    if n == 1 {
        // g ω²/(ω² + ω²) = gain √ω at the single pole.
        let g = 2.0 * gain * det::sqrt(omegas[0]);
        return Ok(vec![(g, omegas[0])]);
    }
    let h = det::ln(omega_hi / omega_lo) / (n - 1) as f64;
    let scale = gain * core::f64::consts::SQRT_2 / core::f64::consts::PI;
    let terms: Vec<(f64, f64)> = omegas
        .iter()
        .enumerate()
        .map(|(k, &p)| {
            let weight = if k == 0 || k + 1 == n { 0.5 * h + 2.0 } else { h };
            (scale * weight * det::sqrt(p), p)
        })
        .collect();
    if terms.iter().any(|&(g, p)| !(g > 0.0 && g.is_finite() && p.is_finite())) {
        return Err(PhsError::Unadmitted {
            what: "Foster √ω window",
        });
    }
    Ok(terms)
}

/// Collocate a tabulated `Re Z(ω)` with Foster terms `g s/(s+ω)`.
///
/// # Errors
/// Empty samples, a bad window, or a non-physical table.
pub fn foster_match_re(samples: &[(f64, f64)], n: usize) -> Result<Vec<(f64, f64)>, PhsError> {
    if n == 0 || n > 8 || samples.len() != n || samples.iter().any(|&(w, r)| !(w > 0.0 && r >= 0.0))
    {
        return Err(PhsError::Unadmitted {
            what: "Foster match samples",
        });
    }
    let omegas: Vec<f64> = samples.iter().map(|&(w, _)| w).collect();
    let mut mat = vec![0.0; n * n];
    let mut rhs: Vec<f64> = samples.iter().map(|&(_, r)| r).collect();
    for i in 0..n {
        let wi2 = omegas[i] * omegas[i];
        for j in 0..n {
            let wj2 = omegas[j] * omegas[j];
            mat[i * n + j] = wi2 / (wi2 + wj2);
        }
    }
    if let Ok(fact) = lu(&mat, n) {
        fact.solve(&mut rhs);
    } else {
        rhs.fill(0.0);
    }
    if rhs.iter().any(|&gk| !(gk > 0.0 && gk.is_finite())) {
        for (gk, &(_, re)) in rhs.iter_mut().zip(samples) {
            *gk = (2.0 * re / n as f64).max(1.0e-12);
        }
    }
    for gk in &mut rhs {
        if !gk.is_finite() || *gk <= 0.0 {
            *gk = 1.0e-12;
        }
    }
    Ok(omegas.into_iter().zip(rhs).map(|(w, gk)| (gk, w)).collect())
}

fn bessel_series_resistance(inertance: f64, radius: f64, density: f64, mu: f64, omega: f64) -> Result<f64, PhsError> {
    let rv = radius * det::sqrt(omega * density / mu);
    let value = (C64::new(0.0, omega * inertance) / zk_one_minus_f(rv)?).re;
    if !(value >= 0.0 && value.is_finite()) {
        return Err(PhsError::Unadmitted {
            what: "Bessel series resistance",
        });
    }
    Ok(value)
}

fn bessel_shunt_conductance(
    compliance: f64,
    radius: f64,
    density: f64,
    pin: &ViscothermalPin,
    omega: f64,
) -> Result<f64, PhsError> {
    let rv = radius * det::sqrt(omega * density / pin.dynamic_viscosity);
    let rt = rv * det::sqrt(pin.prandtl);
    let f = zwikker_kosten_f(rt)?;
    // Y = j ω C (1 + (γ−1) F_t); Re Y = −ω C (γ−1) Im F_t.
    let value = -omega * compliance * (pin.gamma - 1.0) * f.im;
    if !(value >= 0.0 && value.is_finite()) {
        return Err(PhsError::Unadmitted {
            what: "Bessel shunt conductance",
        });
    }
    Ok(value)
}

fn log_spaced(omega_lo: f64, omega_hi: f64, n: usize) -> Vec<f64> {
    let ratio = omega_hi / omega_lo;
    let denom = (n - 1).max(1) as f64;
    (0..n)
        .map(|k| omega_lo * det::pow(ratio, k as f64 / denom))
        .collect()
}

fn foster_bessel_series(
    inertance: f64,
    radius: f64,
    density: f64,
    mu: f64,
    omega_lo: f64,
    omega_hi: f64,
    n: usize,
) -> Result<Vec<(f64, f64)>, PhsError> {
    let r0 = 8.0 * mu / (density * radius * radius) * inertance;
    let omegas = log_spaced(omega_lo, omega_hi, n);
    let samples: Vec<(f64, f64)> = omegas
        .iter()
        .map(|&w| {
            let re = bessel_series_resistance(inertance, radius, density, mu, w)?;
            Ok((w, (re - r0).max(1.0e-18)))
        })
        .collect::<Result<Vec<_>, PhsError>>()?;
    if samples.iter().all(|&(_, r)| r < 1.0e-18) {
        return Ok(omegas.into_iter().map(|w| (1.0e-18, w)).collect());
    }
    foster_match_re(&samples, n)
}

fn foster_bessel_shunt(
    compliance: f64,
    radius: f64,
    density: f64,
    pin: &ViscothermalPin,
    omega_lo: f64,
    omega_hi: f64,
    n: usize,
) -> Result<Vec<(f64, f64)>, PhsError> {
    let omegas = log_spaced(omega_lo, omega_hi, n);
    let samples: Vec<(f64, f64)> = omegas
        .iter()
        .map(|&w| {
            Ok((
                w,
                bessel_shunt_conductance(compliance, radius, density, pin, w)?,
            ))
        })
        .collect::<Result<Vec<_>, PhsError>>()?;
    if samples.iter().all(|&(_, g)| g < 1.0e-18) {
        return Ok(omegas.into_iter().map(|w| (1.0e-18, w)).collect());
    }
    foster_match_re(&samples, n)
}

/// Piecewise-cylindrical slices of a linear radius taper.
///
/// A truncated cone, a horn flare, and a nozzle are this object:
/// `r(x)` is linear, each slice is an [`AcousticSection`] at the
/// mid-station radius. This is plane-wave LC, not the spherical-wave
/// cone TMM. Equal end radii collapse to one uniform run.
///
/// # Errors
/// Non-physical radii/length or `slices == 0`.
pub fn slice_linear_taper(
    inlet_radius: f64,
    outlet_radius: f64,
    length: f64,
    slices: usize,
) -> Result<Vec<AcousticSection>, PhsError> {
    if !(inlet_radius > 0.0 && outlet_radius > 0.0 && length > 0.0) || slices == 0 {
        return Err(PhsError::Unadmitted {
            what: "linear taper",
        });
    }
    Ok(vec![AcousticSection {
        length,
        radius: inlet_radius,
        outlet_radius,
        cells: slices,
    }])
}

/// Modal bank from mass-normalized modes — the first-class bridge from
/// the eig/plate beads: per mode `i`, `H_i = (p_i^2 + w_i^2 q_i^2)/2`,
/// damping `R = diag(0, 2 zeta_i w_i)` per mode, and the drive port
/// weights `phi_i` (mode shape at the drive point, mass-normalized).
/// Use [`modal_bank_with_damping_rates`] for physical drag on free coordinates,
/// or [`modal_bank_with_damping_matrix`] for coupled modal viscosity.
///
/// # Errors
/// Admission errors on negative damping or mismatched lengths.
pub fn modal_bank(
    omegas: &[f64],
    zetas: &[f64],
    drive: &[f64],
) -> Result<PortHamiltonian, PhsError> {
    modal_bank_ports(omegas, zetas, &[drive])
}

/// Mass-normalized modal bank with one drive column per port.
///
/// A plate that sees both an attachment force and a face pressure
/// is this object: two columns of `φ` at two points.
///
/// # Errors
/// Admission errors on negative damping, empty ports, or mismatched
/// lengths.
pub fn modal_bank_ports(
    omegas: &[f64],
    zetas: &[f64],
    drives: &[&[f64]],
) -> Result<PortHamiltonian, PhsError> {
    let nm = omegas.len();
    let m = drives.len();
    if zetas.len() != nm || m == 0 || drives.iter().any(|d| d.len() != nm) {
        return Err(PhsError::Dimension {
            what: "modal bank lengths",
        });
    }
    let n = 2 * nm;
    let mut q = vec![0.0; n * n];
    let mut j = vec![0.0; n * n];
    let mut r = vec![0.0; n * n];
    let mut g = vec![0.0; n * m];
    for i in 0..nm {
        // frankensim-c2ftg follow-up: written so that a NaN frequency or damping ratio
        // refuses too.
        if !(omegas[i] > 0.0 && zetas[i] >= 0.0) {
            return Err(PhsError::Unadmitted {
                what: "modal parameters",
            });
        }
        let (qi, pi) = (2 * i, 2 * i + 1);
        q[qi * n + qi] = omegas[i] * omegas[i];
        q[pi * n + pi] = 1.0;
        j[qi * n + pi] = 1.0;
        j[pi * n + qi] = -1.0;
        r[pi * n + pi] = 2.0 * zetas[i] * omegas[i];
        for (p, drive) in drives.iter().enumerate() {
            g[pi * m + p] = drive[i];
        }
    }
    let storage = Box::new(QuadraticStorage::new(q, n)?);
    PortHamiltonian::new(n, m, j, r, g, storage)
}

/// Moving-end taut waveguide: free-fixed eigenfunctions
/// `φ_k(x) = √(2/μL) cos((k−½)π x/L)`, 1-port at the free end.
///
/// `φ_k(0) ≠ 0`, so the port output is the attachment velocity.
/// Fixed-fixed sines have `φ(0)=0` and cannot Dirac-join a body.
/// A cable, a stay, and a string on a moving support are this
/// object.
///
/// # Errors
/// Non-physical geometry or damping.
pub fn moving_end_waveguide(
    n_modes: usize,
    length: f64,
    tension: f64,
    lin_density: f64,
    zetas: &[f64],
) -> Result<PortHamiltonian, PhsError> {
    if n_modes == 0
        || zetas.len() != n_modes
        || !(length > 0.0 && tension > 0.0 && lin_density > 0.0)
    {
        return Err(PhsError::Unadmitted {
            what: "moving-end waveguide parameters",
        });
    }
    let c = det::sqrt(tension / lin_density);
    let phi0 = det::sqrt(2.0 / (lin_density * length));
    let pi = core::f64::consts::PI;
    let omegas: Vec<f64> = (0..n_modes)
        .map(|k| (k as f64 + 0.5) * pi * c / length)
        .collect();
    let drive = vec![phi0; n_modes];
    modal_bank(&omegas, zetas, &drive)
}

/// Duffing storage: `H = p^2/(2m) + k q^2/2 + k3 q^4/4` with analytic
/// gradient (parameters baked in; separable laws need 'static fns).
struct DuffingStorage {
    m: f64,
    k: f64,
    k3: f64,
}

impl Storage for DuffingStorage {
    fn continuous_tangent(&self) -> Option<&dyn ContinuousStorageTangent> { Some(self) }

    fn discrete_gradient_rule(&self) -> Option<&dyn ConstitutiveDiscreteGradient> { Some(self) }

    fn quadratic_part(&self) -> Option<linear_exact::QuadraticPart> {
        Some(linear_exact::QuadraticPart {
            // A bistable spring has negative curvature around the barrier.
            // Keep that term in the original nonlinear remainder: Q must be
            // positive semidefinite for the passive linear-exact flow.
            matrix: vec![self.k.max(0.0), 0.0, 0.0, 1.0/self.m],
            exact: self.k3 == 0.0,
        })
    }

    fn hamiltonian(&self, x: &[f64]) -> f64 {
        let (q, p) = (x[0], x[1]);
        p * p / (2.0 * self.m) + 0.5 * self.k * q * q + 0.25 * self.k3 * det::powi(q, 4)
    }
    fn gradient(&self, x: &[f64], out: &mut [f64]) {
        let (q, p) = (x[0], x[1]);
        out[0] = self.k * q + self.k3 * det::powi(q, 3);
        out[1] = p / self.m;
    }

    fn midpoint_energy_remainder(&self, a: &[f64], b: &[f64], mid: &[f64]) -> Option<f64> {
        let dq = b[0] - a[0];
        let half_dq = 0.5 * dq;
        // The represented midpoint may round to an endpoint. Keep its offset
        // from the exact mean; simply k3 * mid_q * dq^3 / 4 would lose the
        // quadratic work and the leading quartic work in that case.
        let q_offset = 0.5 * ((a[0] - mid[0]) + (b[0] - mid[0]));
        let p_offset = 0.5 * ((a[1] - mid[1]) + (b[1] - mid[1]));
        let quartic = self.k3 * (mid[0] * half_dq * half_dq
            + q_offset * (3.0 * mid[0] * mid[0] + 3.0 * mid[0] * q_offset
                + q_offset * q_offset + half_dq * half_dq));
        Some(dq * (self.k * q_offset + quartic) + (b[1] - a[1]) * (p_offset / self.m))
    }
}

impl ContinuousStorageTangent for DuffingStorage {
    fn apply(&self, state: &[f64], direction: &[f64], out: &mut [f64]) -> bool {
        if state.len() != 2 || direction.len() != 2 || out.len() != 2
            || state.iter().chain(direction).any(|value| !value.is_finite())
        { return false; }
        out[0] = (self.k + 3.0 * self.k3 * state[0] * state[0]) * direction[0];
        out[1] = direction[1] / self.m;
        out.iter().all(|value| value.is_finite())
    }
}

impl ConstitutiveDiscreteGradient for DuffingStorage {
    fn evaluate(&self, a: &[f64], b: &[f64], mid: &[f64], out: &mut [f64]) {
        // Polarize each original energy separately. A Gonzalez correction of
        // total H can erase the spring force beside large kinetic storage, or
        // turn its quartic work into an artificial momentum effort.
        let mean_q_squared = f64::midpoint(a[0] * a[0], b[0] * b[0]);
        out[0] = if a[0] == b[0] {
            self.k * a[0] + self.k3 * det::powi(a[0], 3)
        } else {
            self.k * mid[0] + self.k3 * mid[0] * mean_q_squared
        };
        out[1] = mid[1] / self.m;
    }

    fn end_jacobian_action(
        &self, a: &[f64], b: &[f64], direction: &[f64], out: &mut [f64],
    ) -> bool {
        if a.len() != 2 || b.len() != 2 || direction.len() != 2 || out.len() != 2
            || a.iter().chain(b).chain(direction).any(|value| !value.is_finite())
        { return false; }
        let mean_q = f64::midpoint(a[0], b[0]);
        // d/db of (k/2)(a+b) + (k3/4)(a+b)(a^2+b^2).
        // The positive-square form avoids cancellation in a^2+2ab+3b^2.
        out[0] = (0.5 * self.k + self.k3 * (mean_q * mean_q + 0.5 * b[0] * b[0]))
            * direction[0];
        out[1] = 0.5 * (direction[1] / self.m);
        out.iter().all(|value| value.is_finite())
    }
}

/// Nonlinear (Duffing-type) spring-mass: `H = p^2/(2m) + k q^2/2 +
/// k3 q^4/4`. Its symmetric polynomial discrete gradient retains spring
/// work independently of kinetic storage, with allocation-free analytic
/// continuous and endpoint tangents and stable original-energy accounting.
/// Negative `k` is admitted when `k3 > 0`: the bounded double-well potential
/// has equilibria at `q = +/- sqrt(-k/k3)` and a barrier of `k^2/(4 k3)`
/// above either well. Its energy datum remains zero at `q = 0`, so the well
/// energies are negative. The destabilizing quadratic term stays in the
/// nonlinear remainder of a linear-exact split.
///
/// # Errors
/// Admission errors on nonfinite parameters, nonpositive mass, negative
/// quartic stiffness/damping, or negative linear stiffness without a positive
/// quartic term. The admitted potential remains bounded below.
pub fn duffing_oscillator(m: f64, k: f64, k3: f64, c: f64) -> Result<PortHamiltonian, PhsError> {
    if [m, k, k3, c].iter().any(|value| !value.is_finite())
        || m <= 0.0 || k3 < 0.0 || (k < 0.0 && k3 == 0.0) || c < 0.0
    {
        return Err(PhsError::Unadmitted {
            what: "duffing parameters",
        });
    }
    let j = vec![0.0, 1.0, -1.0, 0.0];
    let r = vec![0.0, 0.0, 0.0, c];
    let g = vec![0.0, 1.0];
    PortHamiltonian::new(2, 1, j, r, g, Box::new(DuffingStorage { m, k, k3 }))
}

// ---------------------------------------------------------------------
// Memoryless dissipative ports
// ---------------------------------------------------------------------

/// Two-sided Bernoulli jet through a slit.
///
/// `U = w h sgn(Δp) √(2|Δp|/ρ)` for `h > 0` and `ρ > 0`, else 0.
/// Dissipativity `Δp · U ≥ 0` is a property of the law: backflow
/// reverses with the pressure difference. This is the same port for a
/// relief valve, a vocal fold, a leaflet, or a beating reed — music
/// is not a special case.
///
/// This is the declared **inviscid rung**. A valve path with a channel
/// length and a gas viscosity must use [`GapFlowLaw`] (IRP M3.1-W3,
/// DEF-13), whose inviscid limit is this function bit for bit and which
/// adds the laminar `12 µ L_c U/(w h³)` term and a regular Jacobian at
/// closure.
#[must_use]
pub fn bernoulli_volume_flow(width_m: f64, opening_m: f64, dp_pa: f64, density: f64) -> f64 {
    if !(opening_m > 0.0)
        || !(width_m > 0.0)
        || !(density > 0.0)
        || !width_m.is_finite()
        || !opening_m.is_finite()
        || !dp_pa.is_finite()
        || !density.is_finite()
        || dp_pa.abs() < 1.0e-12
    {
        return 0.0;
    }
    let mag = width_m * opening_m * det::sqrt(2.0 * dp_pa.abs() / density);
    if dp_pa < 0.0 { -mag } else { mag }
}

/// Quasistatic linearly restoring aperture: `h = H max(0, 1 − Δp/P_c)`.
///
/// This is the infinite-stiffness / zero-mass reduction of a 1-DOF
/// [`mass_spring_damper`] whose restoring force balances a
/// `P_c`-scaled pressure on the face. Finite-mass leaflets keep the
/// pHS and feed its opening into [`bernoulli_volume_flow`].
#[must_use]
pub fn quasistatic_aperture_opening(
    rest_opening_m: f64,
    closing_pressure_pa: f64,
    dp_pa: f64,
) -> f64 {
    if !(rest_opening_m > 0.0)
        || !(closing_pressure_pa > 0.0)
        || !rest_opening_m.is_finite()
        || !closing_pressure_pa.is_finite()
        || !dp_pa.is_finite()
    {
        return 0.0;
    }
    let open = (1.0 - dp_pa / closing_pressure_pa).clamp(0.0, 1.0);
    rest_opening_m * open
}

pub mod circuit;
pub mod device;

#[cfg(test)]
mod valve_ports {
    use super::{bernoulli_volume_flow, quasistatic_aperture_opening};

    #[test]
    fn g0_coupled_msd_refuses_invalid_parameters_and_overflow() {
        use super::coupled_mass_spring_damper;

        for (m, k, c, kc) in [
            (0.0, 1.0, 0.0, 0.0),
            (f64::INFINITY, 1.0, 0.0, 0.0),
            (f64::from_bits(1), 1.0, 0.0, 0.0),
            (1.0, -1.0, 0.0, 0.0),
            (1.0, 1.0, f64::NAN, 0.0),
            (1.0, 1.0, 0.0, -1.0),
            (1.0, f64::MAX, 0.0, f64::MAX),
        ] {
            assert!(coupled_mass_spring_damper(m, k, c, 1.0, 2.0, 0.1, kc).is_err());
            assert!(coupled_mass_spring_damper(1.0, 2.0, 0.1, m, k, c, kc).is_err());
        }
    }

    #[test]
    fn g0_coupled_msd_accounts_for_relative_displacement_and_both_ports() {
        use super::{coupled_mass_spring_damper, step};

        let pair = coupled_mass_spring_damper(0.125e-3, 80.0, 0.02, 0.025e-3, 8.0, 0.003, 25.0)
            .expect("two-mass valve");
        let mut x = vec![1.0e-4, 0.0, -0.5e-4, 0.0];
        let expected = 0.5 * (80.0 * 1.0e-8 + 8.0 * 0.25e-8 + 25.0 * 2.25e-8);
        assert!((pair.hamiltonian(&x) - expected).abs() < 1.0e-20);
        for _ in 0..32 {
            let rec = step(&pair, &x, &[0.05, -0.02], 1.0e-4).expect("coupled step");
            assert!(rec.balance_residual().abs() < 1.0e-14);
            assert!(rec.supply_defect() <= 1.0e-14);
            x = rec.x;
        }
    }

    #[test]
    fn g3_zero_coupling_matches_two_independent_oscillators() {
        use super::{coupled_mass_spring_damper, mass_spring_damper, step};

        let pair = coupled_mass_spring_damper(0.5, 40.0, 0.2, 0.25, 15.0, 0.1, 0.0).expect("kc=0");
        let first = mass_spring_damper(0.5, 40.0, 0.2).expect("first");
        let second = mass_spring_damper(0.25, 15.0, 0.1).expect("second");
        let x = [0.01, 0.02, -0.005, 0.01];
        let both = step(&pair, &x, &[0.3, -0.1], 1.0e-3).expect("pair step");
        let a = step(&first, &x[..2], &[0.3], 1.0e-3).expect("first step");
        let b = step(&second, &x[2..], &[-0.1], 1.0e-3).expect("second step");
        for (actual, expected) in both.x.iter().zip(a.x.iter().chain(&b.x)) {
            assert!((actual - expected).abs() < 1.0e-15);
        }
    }

    #[test]
    fn bernoulli_jet_is_odd_dissipative_and_scales_as_sqrt_dp() {
        let u = bernoulli_volume_flow(0.01, 4.0e-4, 100.0, 1.2);
        let back = bernoulli_volume_flow(0.01, 4.0e-4, -100.0, 1.2);
        assert!((u + back).abs() < 1.0e-16);
        assert!(100.0 * u >= 0.0);
        assert!((-100.0) * back >= 0.0);
        let u4 = bernoulli_volume_flow(0.01, 4.0e-4, 400.0, 1.2);
        assert!((u4 / u - 2.0).abs() < 1.0e-12);
        #[allow(clippy::float_cmp)] // EXACT zero-return pin (never weakened for a lint)
        {
            assert_eq!(bernoulli_volume_flow(0.01, 0.0, 100.0, 1.2), 0.0);
        }
    }

    #[test]
    #[allow(clippy::float_cmp)] // EXACT closure pin (never weakened for a lint)
    fn quasistatic_aperture_closes_at_the_named_pressure() {
        assert_eq!(quasistatic_aperture_opening(4.0e-4, 1_000.0, 1_000.0), 0.0);
        assert!((quasistatic_aperture_opening(4.0e-4, 1_000.0, 0.0) - 4.0e-4).abs() < 1.0e-16);
        assert!((quasistatic_aperture_opening(4.0e-4, 1_000.0, 400.0) - 2.4e-4).abs() < 1.0e-16);
    }
}

#[cfg(test)]
mod quadratic_storage_pattern {
    use super::{modal_bank_ports, quadratic_midpoint_remainder, QuadraticStorage, Storage};

    // splitmix64
    struct Draws(u64);

    impl Draws {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        fn unit(&mut self) -> f64 {
            (self.next() >> 11) as f64 / (1u64 << 53) as f64
        }

        // Finite entries over twelve decades and both signs, with exact and
        // negative zeros and subnormals among them.
        fn state(&mut self, n: usize) -> Vec<f64> {
            (0..n)
                .map(|_| match self.next() % 20 {
                    0 => 0.0,
                    1 => -0.0,
                    2 => {
                        let tiny = f64::from_bits(self.next() % (1 << 52));
                        if self.next() % 2 == 0 { tiny } else { -tiny }
                    }
                    _ => (2.0 * self.unit() - 1.0) * 10f64.powf(12.0 * self.unit() - 6.0),
                })
                .collect()
        }
    }

    // The dense row sums the storage evaluated before it kept its pattern.
    fn dense_rows(q: &[f64], x: &[f64]) -> Vec<f64> {
        let n = x.len();
        (0..n)
            .map(|i| {
                let mut row = 0.0;
                for j in 0..n {
                    row += q[i * n + j] * x[j];
                }
                row
            })
            .collect()
    }

    fn dense_hamiltonian(q: &[f64], x: &[f64]) -> f64 {
        let mut acc = 0.0;
        for (i, row) in dense_rows(q, x).into_iter().enumerate() {
            acc += x[i] * row;
        }
        0.5 * acc
    }

    fn assert_bitwise(storage: &dyn Storage, n: usize, draws: &mut Draws, states: usize) {
        let q = storage.exact_quadratic_matrix().unwrap().to_vec();
        let mut gradient = vec![0.0; n];
        for s in 0..states {
            let (a, b, x) = (draws.state(n), draws.state(n), draws.state(n));
            assert_eq!(storage.hamiltonian(&x).to_bits(), dense_hamiltonian(&q, &x).to_bits(), "H, state {s}");
            storage.gradient(&x, &mut gradient);
            for (i, (sparse, dense)) in gradient.iter().zip(dense_rows(&q, &x)).enumerate() {
                assert_eq!(sparse.to_bits(), dense.to_bits(), "gradient {i}, state {s}");
            }
            // the represented midpoint, and an arbitrary one
            let mid: Vec<f64> = a.iter().zip(&b).map(|(&l, &r)| f64::midpoint(l, r)).collect();
            for mid in [mid, x] {
                assert_eq!(
                    storage.midpoint_energy_remainder(&a, &b, &mid).unwrap().to_bits(),
                    quadratic_midpoint_remainder(&q, &a, &b, &mid).to_bits(),
                    "remainder, state {s}"
                );
            }
        }
    }

    #[test]
    fn a_544_state_modal_bank_evaluates_bit_identically_to_the_dense_sums() {
        // the timpani's pole bank size: 272 oscillators from 60 Hz to 13 kHz
        let mut draws = Draws(0x0376_2001);
        let omegas: Vec<f64> = (0..272).map(|k| 2.0 * std::f64::consts::PI * 60.0 * 1.02f64.powi(k)).collect();
        let zetas: Vec<f64> = (0..272).map(|_| 1e-3 * draws.unit()).collect();
        let drive: Vec<f64> = (0..272).map(|_| draws.unit() - 0.5).collect();
        let bank = modal_bank_ports(&omegas, &zetas, &[&drive]).unwrap();
        let q = bank.storage.exact_quadratic_matrix().unwrap().to_vec();
        // diagonal: one stored column per row
        assert_eq!(QuadraticStorage::new(q, 544).unwrap().cols.len(), 544);
        assert_bitwise(bank.storage.as_ref(), 544, &mut draws, 64);
    }

    #[test]
    fn a_coupled_bank_with_an_admitted_asymmetry_evaluates_bit_identically() {
        // 20 oscillators whose displacements couple to their neighbours and the
        // first to the last (diagonally dominant, so PSD), and one coupling
        // stored on one side only, inside admission's relative symmetry tolerance
        let (modes, n) = (20, 40);
        let mut q = vec![0.0; n * n];
        for k in 0..modes {
            let (d, p) = (2 * k, 2 * k + 1);
            q[d * n + d] = (1.0 + k as f64) * 1e4;
            q[p * n + p] = 1.0 + 0.1 * k as f64;
            if k + 1 < modes {
                let c = if k % 2 == 0 { 0.3e4 } else { -0.3e4 };
                q[d * n + d + 2] = c;
                q[(d + 2) * n + d] = c;
            }
        }
        q[38] = 100.0;
        q[38 * n] = 100.0;
        q[3 * n + 1] = 1e-12 * 2e5;
        let storage = QuadraticStorage::new(q, n).unwrap();
        assert!(storage.row_cols(1).contains(&3) && storage.row_cols(3).contains(&1));
        assert!(storage.cols.len() > n && storage.cols.len() < n * n / 4, "{}", storage.cols.len());
        let mut draws = Draws(0x0376_2002);
        assert_bitwise(&storage, n, &mut draws, 400);
    }
}

/// frankensim-4cfql: the scalar domain refusals of this file are `Unadmitted`, displayed
/// `refused: {what}`, and claim nothing about definiteness. Planted negatives: a
/// negative-definite `R` and a negative source-resistor term still report `NotPsd`; a
/// non-finite source-resistor coefficient does not.
#[cfg(test)]
mod system_identity {
    use super::{PortHamiltonian, QuadraticStorage, ResistanceWitness, duffing_oscillator};

    const J: [f64; 4] = [0.0, 1.0, -1.0, 0.0];
    const R: [f64; 4] = [0.4, 0.1, 0.1, 0.5];
    const G: [f64; 2] = [1.0, -0.3];
    const Q: [f64; 4] = [2.0, 0.3, 0.3, 3.0];

    /// Two states, as many ports as `g` has columns, on a quadratic storage.
    fn system(j: [f64; 4], r: [f64; 4], g: &[f64], q: [f64; 4]) -> PortHamiltonian {
        let storage = QuadraticStorage::new(q.to_vec(), 2).unwrap();
        PortHamiltonian::new(
            2,
            g.len() / 2,
            j.to_vec(),
            r.to_vec(),
            g.to_vec(),
            Box::new(storage),
        )
        .unwrap()
    }

    fn scalar() -> PortHamiltonian {
        let storage = QuadraticStorage::new(vec![3.0], 1).unwrap();
        PortHamiltonian::new(1, 1, vec![0.0], vec![2.0], vec![1.0], Box::new(storage)).unwrap()
    }

    fn words(system: &PortHamiltonian) -> Vec<u64> {
        let mut words = Vec::new();
        assert!(system.identity_words(&mut words));
        words
    }

    /// Claims, declared before the first run. A system on a
    /// `QuadraticStorage` names itself: its words are the same for one built
    /// again, and differ for another entry of `J`, of `R`, of `G` or of `Q`,
    /// a second port, another state count, and a resistance witness. A system
    /// on a storage that does not name itself (a Duffing oscillator, with a
    /// cubic term and with none) returns false and writes nothing.
    #[test]
    fn a_system_names_itself_only_on_a_storage_that_names_itself() {
        let unchanged = words(&system(J, R, &G, Q));
        assert_eq!(unchanged, words(&system(J, R, &G, Q)));
        let witness =
            ResistanceWitness::try_from_source_rows(1, vec![2.0], vec![2.0_f64.sqrt()]).unwrap();
        let identities = [
            unchanged,
            words(&system([0.0, 2.0, -2.0, 0.0], R, &G, Q)),
            words(&system(J, [0.4, 0.1, 0.1, 0.6], &G, Q)),
            words(&system(J, R, &[1.0, -0.4], Q)),
            words(&system(J, R, &[1.0, 0.2, -0.3, 0.7], Q)),
            words(&system(J, R, &G, [2.0, 0.3, 0.3, 3.5])),
            words(&scalar()),
            words(&scalar().with_resistance_witness(witness).unwrap()),
        ];
        for (at, later) in identities.iter().enumerate() {
            for earlier in &identities[..at] {
                assert_ne!(later, earlier, "identity {at} is an earlier one");
            }
        }
        for cubic in [5.0, 0.0] {
            let mut none = Vec::new();
            let mut unnamed = duffing_oscillator(1.0, 2.0, cubic, 0.3).unwrap();
            assert!(!unnamed.identity_words(&mut none) && none.is_empty());
            let handle = unnamed.share_storage();
            assert!(!handle.identity_words(&mut none) && none.is_empty());
            assert!(!unnamed.identity_words(&mut none) && none.is_empty());
        }
    }

    /// Claims, declared after the first run of the package had shown the
    /// gap: fs-system's exact owner shares its system's storage, and a
    /// shared handle that did not forward the new method left that system
    /// unnamed. A system that shares its storage, and the copy it shares it
    /// with, have the same words; they are not the bare system's, since a
    /// handle is another kind of storage; and they follow `Q`.
    #[test]
    fn a_shared_storage_handle_is_named_by_the_storage_it_shares() {
        let mut original = system(J, R, &G, Q);
        let bare = words(&original);
        let copy = original.share_storage();
        let shared = words(&original);
        assert_eq!(shared, words(&copy));
        assert_ne!(shared, bare);
        let mut other = system(J, R, &G, [2.0, 0.3, 0.3, 3.5]);
        let _copy = other.share_storage();
        assert_ne!(shared, words(&other));
    }
}

#[cfg(test)]
mod refusal_labels {
    use super::{
        PhsError, PortHamiltonian, QuadraticStorage, SourceResistance, WallPin, duffing_oscillator,
        wall_admittance_per_metre,
    };

    #[test]
    fn domain_refusals_are_unadmitted_and_definiteness_failures_stay_not_psd() {
        let wall = WallPin {
            surface_density: 1.0,
            stiffness_per_area: 1.0,
            resistance: 1.0,
        };
        for (refused, what) in [
            (
                duffing_oscillator(0.0, 1.0, 0.0, 0.0).err(),
                "duffing parameters",
            ),
            (
                wall_admittance_per_metre(&wall, 0.0, 1.0).err(),
                "wall radius",
            ),
        ] {
            assert_eq!(refused, Some(PhsError::Unadmitted { what }));
            let text = refused.unwrap().to_string();
            assert_eq!(text, format!("refused: {what}"));
            assert!(!text.contains("positive semidefinite") && !text.contains("NotPsd"));
        }
        let storage = Box::new(QuadraticStorage::new(vec![1.0, 0.0, 0.0, 1.0], 2).unwrap());
        let bad_r = PortHamiltonian::new(
            2,
            1,
            vec![0.0, 1.0, -1.0, 0.0],
            vec![0.0, 0.0, 0.0, -0.5],
            vec![0.0, 1.0],
            storage,
        );
        assert_eq!(bad_r.err(), Some(PhsError::NotPsd { what: "R" }));
        let mut negative = SourceResistance::new(2);
        negative.edge(0, 1, -1.0);
        assert_eq!(
            negative.finish().err(),
            Some(PhsError::NotPsd {
                what: "source resistor coefficient"
            })
        );
        for value in [f64::NAN, f64::INFINITY] {
            let mut non_finite = SourceResistance::new(2);
            non_finite.edge(0, 1, value);
            assert_eq!(
                non_finite.finish().err(),
                Some(PhsError::Unadmitted {
                    what: "source resistor coefficient"
                })
            );
        }
    }

    /// frankensim-c2ftg follow-up: a non-positive or NaN modal frequency, or a negative or
    /// NaN damping ratio, is refused as `Unadmitted { "modal parameters" }` by both modal
    /// bank constructors, at the first mode and at a later one. Planted positive: an
    /// undamped mode at a positive frequency is still admitted.
    #[test]
    fn modal_bank_refuses_non_positive_negative_and_nan_parameters() {
        for (omega, zeta) in [
            (0.0, 0.0),
            (-1.0, 0.0),
            (1.0, -0.1),
            (f64::NAN, 0.0),
            (1.0, f64::NAN),
        ] {
            let refused = super::modal_bank(&[omega], &[zeta], &[1.0]).err();
            assert_eq!(
                refused,
                Some(PhsError::Unadmitted {
                    what: "modal parameters"
                })
            );
            assert_eq!(refused.unwrap().to_string(), "refused: modal parameters");
            let later = super::modal_bank_ports(&[2.0, omega], &[0.0, zeta], &[&[1.0, 1.0]]).err();
            assert_eq!(
                later,
                Some(PhsError::Unadmitted {
                    what: "modal parameters"
                })
            );
        }
        assert!(super::modal_bank(&[1.0], &[0.0], &[1.0]).is_ok());
    }

    #[test]
    fn descriptor_exact_quadratic_componentwise_dg_does_not_bleed_roundoff_into_idle_branch() {
        // Branch 0 carries a large steady impulse (x0[0] = 10.0) while branch 1 starts
        // idle (x0[1] = 0.0) with a tiny perturbation (1e-10). A global Gonzalez quotient
        // projects branch 0's 1-ULP midpoint rounding remainder onto branch 1 at O(1/||dx||),
        // inflating branch 1's residual score by >1e5 and stalling Newton.
        let n = 3;
        let n_diff = 2;
        let m = 2;
        // 2 independent inertial branches + 1 algebraic node coupling branch 1 via J
        let mut j = vec![0.0; n * n];
        j[1 * n + 2] = 1.0;
        j[2 * n + 1] = -1.0;
        let mut r = vec![0.0; n * n];
        r[0 * n + 0] = 1.0;
        r[1 * n + 1] = 1.0;
        r[2 * n + 2] = 1.0;
        let mut g = vec![0.0; n * m];
        g[0 * m + 0] = 1.0;
        g[1 * m + 1] = 1.0;
        let q = vec![1.0, 0.0, 0.0, 1.0];
        let sys = super::DescriptorPortHamiltonian::new(
            n,
            n_diff,
            m,
            j,
            r,
            g,
            Box::new(super::QuadraticStorage::new(q, n_diff).unwrap()),
        )
        .unwrap();
        let x0 = [10.0, 0.0, 0.0];
        // Tiny perturbation on both branches around steady branch 0 (u0 = 10.0 + 1e-10, u1 = 1e-10)
        let u = [10.0 + 1.0e-10, 1.0e-10];
        let record = super::step_descriptor(&sys, &x0, &u, 1.0).unwrap();
        assert!(record.newton_iters <= 2, "expected direct linear convergence, got {}", record.newton_iters);
        assert!(record.balance_residual().abs() < 1.0e-12);
        // Exact solution for branch 1 with J[1,2]=1, R[2,2]=1 => lambda = -dg1, so
        // x1 = 1 * (u1 - 2 * x1 / 2) => x1 = u1 / 2 = 5e-11 (decoupled from branch 0!).
        assert!((record.x[1] - 0.5e-10).abs() < 1.0e-22, "branch 1 polluted: {}", record.x[1]);
    }

    #[test]
    fn descriptor_exact_quadratic_flow_reversal_keeps_endpoint_rounding_envelope() {
        // Two inertial branches connected in series across a free node (algebraic multiplier):
        // initial flow +1e-4 reverses cleanly to -1e-4 so the midpoint effort cancels near 0
        // while the endpoints retain their O(1e-4) scale.
        let n = 3;
        let n_diff = 2;
        let m = 2;
        let mut j = vec![0.0; n * n];
        // Node 0: branch 0 enters (+1), branch 1 leaves (-1)
        j[0 * n + 2] = 1.0;
        j[2 * n + 0] = -1.0;
        j[1 * n + 2] = -1.0;
        j[2 * n + 1] = 1.0;
        let mut r = vec![0.0; n * n];
        r[0 * n + 0] = 10.0;
        r[1 * n + 1] = 12.0;
        let mut g = vec![0.0; n * m];
        g[0 * m + 0] = 1.0;
        g[1 * m + 1] = 1.0;
        let l0 = 1.0e-2;
        let l1 = 1.3e-2;
        let q = vec![1.0 / l0, 0.0, 0.0, 1.0 / l1];
        let sys = super::DescriptorPortHamiltonian::new(
            n,
            n_diff,
            m,
            j,
            r,
            g,
            Box::new(super::QuadraticStorage::new(q, n_diff).unwrap()),
        )
        .unwrap();
        // Start with both series branches at flow +1e-4; apply a negative pressure
        // difference across the pair so flow reverses across 0 with ~12 digits of
        // midpoint cancellation between unequal inertances l0 and l1.
        let dt = 1.0e-3;
        let flow0 = 1.0e-4;
        let x0 = [l0 * flow0, l1 * flow0, 0.0];
        let drive = -2.0 * (l0 + l1) * flow0 / dt + 1.0e-12;
        let record = super::step_descriptor(&sys, &x0, &[drive, 0.0], dt).unwrap();
        let final_flow0 = record.x[0] / l0;
        let final_flow1 = record.x[1] / l1;
        assert!((final_flow0 + flow0).abs() < 1.0e-12);
        assert!((final_flow1 - final_flow0).abs() < 1.0e-16);
        assert!(record.balance_residual().abs() < 1.0e-15);
    }
}


