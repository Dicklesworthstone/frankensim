//! Classification of a linear equilibrium problem on its admissible DOFs.
//!
//! A failed or indefinite factorization is an algebraic fact. This module says
//! what it means mechanically, or says that it cannot tell.
//!
//! The operator is first scaled to a unit diagonal, `A = E K E`. `A` does not
//! change when lengths, forces or rotations are expressed in other units, so no
//! rank decision made on it can depend on units. Lagrange constraints enter as
//! the saddle-point matrix with unit rows, and their `(m, m)` inertia is removed
//! only after their rank `m` is verified.
//!
//! A mechanism needs a verified null mode. A small pivot alone never makes one.

use super::{SolidError, invalid};
use fs_la::eigen::jacobi_eigh;
use fs_sparse::direct::{LdltFactor, SymbolicLdlt};
use fs_sparse::{Coo, Csr, DirectOrdering, LdltError, LdltOptions};

/// How a solve ended. Linear classes come from [`classify_linear`]; nonlinear
/// owners add theirs, so matches need a wildcard arm.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum TerminationClass {
    /// Equilibrium found, and the admissible tangent is positive definite.
    Converged,
    /// Verified null modes of the admissible tangent.
    Mechanism {
        /// Each independent mode with its kind, at most [`MAX_REPORTED_MODES`].
        modes: Vec<NullMode>,
    },
    /// A resolved positive stiffness that is very soft at the declared scales.
    NearMechanism {
        /// The softest mode, scaled to a largest nondimensional component of 1.
        mode: Vec<f64>,
        /// Unknowns it moves.
        dofs: Vec<usize>,
        /// Energy to move the mode by the declared length, in units of the
        /// declared force times length.
        stiffness: f64,
    },
    /// Constraints that repeat or contradict one another.
    ConstraintDefect {
        /// Redundant or inconsistent.
        kind: ConstraintDefectKind,
        /// Indices of the offending constraint rows.
        constraints: Vec<usize>,
    },
    /// The response cannot be resolved to the declared tolerance.
    IllConditioned {
        /// Condition estimate of the unit-diagonal operator.
        estimate: f64,
    },
    /// Pivoting failed on a matrix that was not shown to be singular.
    FactorizationLimitation {
        /// Unknown at which elimination stopped.
        orig_col: usize,
        /// Pivoting that was permitted.
        strategy: &'static str,
    },
    /// Any other linear failure.
    UnclassifiedLinearFailure {
        /// What was observed.
        reason: String,
    },
    /// Equilibrium may exist, but this symmetric criterion cannot certify it.
    ConvergedStabilityUncertified {
        /// Why no certificate is possible.
        reason: &'static str,
    },
    /// An iterative solve stopped without evidence of a physical instability.
    UnclassifiedNonconvergence {
        /// Last load factor reached.
        last_lambda: f64,
        /// Residual there.
        residual: f64,
        /// What to try next.
        hint: &'static str,
    },
}

/// Physical kind of a verified null mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MechanismKind {
    /// A whole body moves and no support restrains it.
    RigidBody,
    /// A coordinate that no member, spring or constraint stiffens.
    OrphanCoordinate,
    /// The structure changes shape without strain energy.
    DeformationMechanism,
}

/// Defect of a constraint set.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ConstraintDefectKind {
    /// Rows implied by the others, with matching right-hand sides.
    Redundant,
    /// Rows that contradict the others.
    Inconsistent,
}

/// A vector in the admissible space that the operator maps to zero.
#[derive(Debug, Clone, PartialEq)]
pub struct NullMode {
    /// Physical kind.
    pub kind: MechanismKind,
    /// Unknowns it moves.
    pub dofs: Vec<usize>,
    /// Amplitudes in physical units; the largest nondimensional one is 1.
    pub vector: Vec<f64>,
    /// `|A z| / (|A| |z|)` on the unit-diagonal operator.
    pub residual: f64,
}

/// Most null modes returned by one classification. The receipt still counts all.
pub const MAX_REPORTED_MODES: usize = 32;

/// Scales that make the operator nondimensional. Declared by the caller.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeclaredScales {
    /// Characteristic length [m].
    pub length_m: f64,
    /// Characteristic force [N].
    pub force_n: f64,
    /// Characteristic rotation [rad].
    pub rotation_rad: f64,
}

/// Every threshold of the classification. There is no default: the caller states
/// what it is prepared to accept.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClassificationPolicy {
    /// Unit-diagonal eigenvalues below `rank_band[0]` count as zero, above
    /// `rank_band[1]` as nonzero. Between the two the rank is uncertain.
    pub rank_band: [f64; 2],
    /// Largest residual of a verified null mode.
    pub null_residual_tol: f64,
    /// Largest acceptable relative response error from conditioning.
    pub response_tol: f64,
    /// Stiffness, in units of declared force times length, under which the
    /// softest mode is reported as a near-mechanism.
    pub soft_stiffness: f64,
    /// Largest relative asymmetry of an operator treated as symmetric.
    pub symmetry_tol: f64,
    /// Permit symmetric 2x2 pivots.
    pub allow_2x2: bool,
}

/// Rank that depends on where in the declared band the threshold sits.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DiagnosticUncertainty {
    /// Smallest and largest rank inside the band.
    pub rank_interval: [usize; 2],
    /// Smallest eigenvalue magnitude found, on the unit-diagonal operator.
    pub smallest_eigenvalue: f64,
}

/// What the classification did, so that a reader can check it.
#[derive(Debug, Clone, PartialEq)]
pub struct ClassificationReceipt {
    /// `unconstrained` or `lagrange_multipliers`.
    pub formulation: &'static str,
    /// Unknowns offered, including orphan coordinates.
    pub unknowns: usize,
    /// Verified constraint rank.
    pub constraint_rank: usize,
    /// Positive and negative pivots that the constraints alone account for.
    pub expected_constraint_inertia: [usize; 2],
    /// Positive and negative pivots counted, when the factorization finished.
    pub raw_inertia: Option<[usize; 2]>,
    /// Null directions counted at the two ends of the rank band.
    pub nullity: [usize; 2],
    /// Smallest admissible eigenvalue of the unit-diagonal operator.
    pub smallest_eigenvalue: Option<f64>,
    /// Relative response error implied by the conditioning.
    pub response_error: Option<f64>,
    /// Stiffness of the softest mode at the declared scales.
    pub softest_stiffness: Option<f64>,
    /// Elimination ordering.
    pub ordering: &'static str,
    /// Pivots permitted.
    pub pivot_strategy: &'static str,
    /// The thresholds applied.
    pub policy: ClassificationPolicy,
    /// The scales applied.
    pub scales: DeclaredScales,
}

/// Outcome of [`classify_linear`].
#[derive(Debug, Clone, PartialEq)]
pub struct LinearClassification {
    /// The class of the problem as posed.
    pub class: TerminationClass,
    /// With redundant constraints, the class once they are dropped.
    pub without_redundant: Option<TerminationClass>,
    /// Present when the rank is not decided inside the declared band.
    pub uncertainty: Option<DiagnosticUncertainty>,
    /// How the class was reached.
    pub receipt: ClassificationReceipt,
}

/// Linear constraints `B u = g` imposed with Lagrange multipliers.
#[derive(Debug, Clone, Copy)]
pub struct LagrangeConstraints<'a> {
    /// One row per constraint.
    pub rows: &'a Csr,
    /// Right-hand sides.
    pub rhs: &'a [f64],
}

/// A linear equilibrium operator offered for classification.
#[derive(Debug, Clone, Copy)]
pub struct LinearOperator<'a> {
    /// Stiffness on the unknowns.
    pub stiffness: &'a Csr,
    /// Optional multiplier constraints.
    pub constraints: Option<LagrangeConstraints<'a>>,
    /// Whether each unknown is a rotation (scaled by the rotation scale).
    pub rotational: &'a [bool],
    /// Motions the caller expects to be null when nothing resists them. Each is
    /// verified before it is believed.
    pub candidates: &'a [(MechanismKind, Vec<f64>)],
}

/// A factored operator that solves for the original unknowns.
#[derive(Debug, Clone)]
pub(super) struct Factored {
    active: Vec<usize>,
    scale: Vec<f64>,
    factor: LdltFactor,
}

impl Factored {
    /// Solve `K u = f` with two refinement steps on the original operator.
    /// Returns the solution and its final relative residual.
    pub fn solve(&self, stiffness: &Csr, rhs: &[f64]) -> (Vec<f64>, f64) {
        let mut u = vec![0.0; rhs.len()];
        let mut residual = rhs.to_vec();
        let mut product = vec![0.0; rhs.len()];
        for _ in 0..3 {
            let mut z: Vec<f64> = self
                .active
                .iter()
                .zip(&self.scale)
                .map(|(&i, e)| residual[i] * e)
                .collect();
            self.factor.solve_in_place(&mut z);
            for ((&i, e), value) in self.active.iter().zip(&self.scale).zip(z) {
                u[i] += e * value;
            }
            stiffness.spmv(&u, &mut product);
            for ((r, f), p) in residual.iter_mut().zip(rhs).zip(&product) {
                *r = f - p;
            }
        }
        // Scaled norms, so that forces and moments can be compared.
        let size = |v: &[f64]| {
            self.active
                .iter()
                .zip(&self.scale)
                .map(|(&i, e)| (v[i] * e).abs())
                .fold(0.0, f64::max)
        };
        let reference = size(rhs);
        let error = size(&residual);
        (
            u,
            if reference > 0.0 {
                error / reference
            } else {
                error
            },
        )
    }
}

/// The scaled matrix together with what is needed to read vectors on it.
struct Scaled {
    /// Unit-diagonal operator; constraints follow the `active` unknowns.
    a: Csr,
    active: Vec<usize>,
    scale: Vec<f64>,
    norm: f64,
}

impl Scaled {
    fn size(&self) -> usize {
        self.a.nrows()
    }

    fn residual(&self, z: &[f64]) -> f64 {
        let mut out = vec![0.0; z.len()];
        self.a.spmv(z, &mut out);
        euclid(&out) / (self.norm * euclid(z))
    }

    fn shifted(&self, shift: f64) -> Csr {
        let n = self.size();
        let mut coo = Coo::with_capacity(n, n, self.a.nnz());
        for row in 0..n {
            let (cols, values) = self.a.row(row);
            for (&col, &value) in cols.iter().zip(values) {
                coo.push(row, col, if row == col { value + shift } else { value });
            }
        }
        coo.assemble()
    }
}

fn euclid(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

fn inner(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Remove the span of orthonormal `basis` from `v`, twice for roundoff.
fn project_out(v: &mut [f64], basis: &[Vec<f64>]) {
    for _ in 0..2 {
        for q in basis {
            let c = inner(v, q);
            for (x, y) in v.iter_mut().zip(q) {
                *x -= c * y;
            }
        }
    }
}

/// A fixed, generic starting vector: a golden-ratio sequence in `[1, 2)`.
fn start_vector(n: usize, column: usize) -> Vec<f64> {
    (0..n)
        .map(|i| {
            let phase = (i + 1) as f64 * (0.618_033_988_749_895 + 0.137 * column as f64);
            1.0 + phase.fract() * if (i + column) % 3 == 0 { -2.0 } else { 1.0 }
        })
        .collect()
}

fn factor(a: &Csr, zero_pivot_rel: f64, allow_2x2: bool) -> Result<LdltFactor, LdltError> {
    let options = LdltOptions {
        allow_2x2,
        zero_pivot_rel,
        max_factor_bytes: Some(1 << 30),
        ..LdltOptions::default()
    };
    SymbolicLdlt::analyze(a, DirectOrdering::Amd)?.factor(a, &options)
}

/// Eigenvalues of `a` with magnitude under `shift`, by Sylvester's law. The
/// count is `None` when neither shifted matrix can be factored.
fn eigenvalues_within(scaled: &Scaled, shift: f64) -> Option<usize> {
    let negatives = |sign: f64| {
        [1.0, 1.07, 0.94].iter().find_map(|trial| {
            factor(
                &scaled.shifted(sign * shift * trial),
                f64::MIN_POSITIVE,
                true,
            )
            .ok()
            .map(|f| f.inertia().negative)
        })
    };
    Some(negatives(-1.0)?.saturating_sub(negatives(1.0)?))
}

/// Smallest eigenpair of `A z = q W z` by inverse iteration.
fn smallest_mode(scaled: &Scaled, factor: &LdltFactor, weight: &[f64]) -> (f64, Vec<f64>) {
    let mut z = start_vector(scaled.size(), 0);
    let mut product = vec![0.0; z.len()];
    let mut quotient = f64::INFINITY;
    for _ in 0..60 {
        for (x, w) in z.iter_mut().zip(weight) {
            *x *= w;
        }
        factor.solve_in_place(&mut z);
        let size = z
            .iter()
            .zip(weight)
            .map(|(x, w)| w * x * x)
            .sum::<f64>()
            .sqrt();
        if !(size.is_finite() && size > 0.0) {
            break;
        }
        for x in &mut z {
            *x /= size;
        }
        scaled.a.spmv(&z, &mut product);
        let next = inner(&z, &product);
        let settled = (next - quotient).abs() <= 1e-6 * next.abs();
        quotient = next;
        if settled {
            break;
        }
    }
    (quotient, z)
}

struct Reader<'a> {
    scaled: &'a Scaled,
    dof_scale: &'a [f64],
    unknowns: usize,
}

impl Reader<'_> {
    /// Physical amplitudes, nondimensional maximum 1, and the DOFs that move.
    fn physical(&self, z: &[f64]) -> (Vec<f64>, Vec<usize>) {
        let mut vector = vec![0.0; self.unknowns];
        for ((&i, e), x) in self.scaled.active.iter().zip(&self.scaled.scale).zip(z) {
            vector[i] = e * x;
        }
        let mut largest = 0.0_f64;
        for (v, s) in vector.iter().zip(self.dof_scale) {
            if (v / s).abs() > largest.abs() * (1.0 + 1e-9) {
                largest = v / s;
            }
        }
        if largest != 0.0 {
            for v in &mut vector {
                *v /= largest;
            }
        }
        let dofs = vector
            .iter()
            .zip(self.dof_scale)
            .enumerate()
            .filter(|(_, (v, s))| (*v / *s).abs() > 1e-6)
            .map(|(i, _)| i)
            .collect();
        (vector, dofs)
    }
}

/// Classify `K u = f`, optionally with Lagrange constraints.
///
/// # Errors
/// Inconsistent dimensions, non-finite entries, thresholds out of order, or a
/// resource refusal of the sparse factorization. Mechanical outcomes are never
/// errors: they are the returned class.
pub fn classify_linear(
    operator: &LinearOperator<'_>,
    scales: &DeclaredScales,
    policy: &ClassificationPolicy,
) -> Result<LinearClassification, SolidError> {
    classify_and_factor(operator, scales, policy).map(|(classification, _)| classification)
}

#[allow(clippy::too_many_lines)]
pub(super) fn classify_and_factor(
    operator: &LinearOperator<'_>,
    scales: &DeclaredScales,
    policy: &ClassificationPolicy,
) -> Result<(LinearClassification, Option<Factored>), SolidError> {
    let k = operator.stiffness;
    let n = k.nrows();
    let positive = |v: f64| v.is_finite() && v > 0.0;
    if k.ncols() != n || operator.rotational.len() != n {
        return Err(invalid(
            "classification needs a square stiffness and one kind per unknown",
        ));
    }
    if ![scales.length_m, scales.force_n, scales.rotation_rad]
        .into_iter()
        .all(positive)
    {
        return Err(invalid("declared scales must be finite and positive"));
    }
    if ![
        policy.rank_band[0],
        policy.null_residual_tol,
        policy.response_tol,
        policy.soft_stiffness,
        policy.symmetry_tol,
    ]
    .into_iter()
    .all(positive)
        || !(policy.rank_band[0] <= policy.rank_band[1] && policy.rank_band[1] < 1.0)
    {
        return Err(invalid(
            "classification thresholds must be positive, with rank_band ascending below 1",
        ));
    }
    if k.values().iter().any(|v| !v.is_finite()) {
        return Err(invalid("the stiffness holds a non-finite entry"));
    }
    if operator
        .candidates
        .iter()
        .any(|(_, v)| v.len() != n || v.iter().any(|x| !x.is_finite()))
    {
        return Err(invalid(
            "a candidate null motion does not match the unknowns",
        ));
    }
    let pivot_strategy = if policy.allow_2x2 {
        "1x1_and_2x2"
    } else {
        "1x1"
    };
    let mut receipt = ClassificationReceipt {
        formulation: if operator.constraints.is_some() {
            "lagrange_multipliers"
        } else {
            "unconstrained"
        },
        unknowns: n,
        constraint_rank: 0,
        expected_constraint_inertia: [0, 0],
        raw_inertia: None,
        nullity: [0, 0],
        smallest_eigenvalue: None,
        response_error: None,
        softest_stiffness: None,
        ordering: "amd",
        pivot_strategy,
        policy: *policy,
        scales: *scales,
    };

    // Unit-diagonal scaling. A zero diagonal takes the size of its row instead.
    let mut coupled = vec![0.0_f64; n];
    if let Some(constraints) = operator.constraints {
        if constraints.rows.ncols() != n
            || constraints.rows.nrows() != constraints.rhs.len()
            || constraints
                .rows
                .values()
                .iter()
                .chain(constraints.rhs)
                .any(|v| !v.is_finite())
        {
            return Err(invalid("constraints must be finite and match the unknowns"));
        }
        for row in 0..constraints.rows.nrows() {
            let (cols, values) = constraints.rows.row(row);
            for (&col, v) in cols.iter().zip(values) {
                coupled[col] = coupled[col].max(v.abs());
            }
        }
    }
    let mut unit = vec![0.0_f64; n];
    for (row, e) in unit.iter_mut().enumerate() {
        let (_, values) = k.row(row);
        let diagonal = k.get(row, row).abs();
        let largest = values.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let size = if diagonal > 0.0 { diagonal } else { largest };
        *e = if size > 0.0 {
            size.sqrt().recip()
        } else if coupled[row] > 0.0 {
            coupled[row].recip()
        } else {
            0.0
        };
    }
    let asymmetric = (0..n).any(|row| {
        let (cols, values) = k.row(row);
        cols.iter().zip(values).any(|(&col, v)| {
            ((v - k.get(col, row)) * unit[row] * unit[col]).abs() > policy.symmetry_tol
        })
    });
    if asymmetric {
        return Ok((
            LinearClassification {
                class: TerminationClass::ConvergedStabilityUncertified {
                    reason: "nonsymmetric",
                },
                without_redundant: None,
                uncertainty: None,
                receipt,
            },
            None,
        ));
    }

    let (kept, redundant, inconsistent) = match operator.constraints {
        Some(constraints) => constraint_rank(&constraints, &unit, policy.rank_band[1]),
        None => (Vec::new(), Vec::new(), Vec::new()),
    };
    receipt.constraint_rank = kept.len();
    receipt.expected_constraint_inertia = [kept.len(); 2];
    if !inconsistent.is_empty() {
        return Ok((
            LinearClassification {
                class: TerminationClass::ConstraintDefect {
                    kind: ConstraintDefectKind::Inconsistent,
                    constraints: inconsistent,
                },
                without_redundant: None,
                uncertainty: None,
                receipt,
            },
            None,
        ));
    }

    let active: Vec<usize> = (0..n).filter(|&i| unit[i] > 0.0).collect();
    let scaled = scaled_operator(operator, &unit, active, &kept);
    let dof_scale: Vec<f64> = operator
        .rotational
        .iter()
        .map(|r| {
            if *r {
                scales.rotation_rad
            } else {
                scales.length_m
            }
        })
        .collect();
    let mut modes: Vec<NullMode> = (0..n)
        .filter(|&i| unit[i] == 0.0)
        .map(|i| {
            let mut vector = vec![0.0; n];
            vector[i] = dof_scale[i];
            NullMode {
                kind: MechanismKind::OrphanCoordinate,
                dofs: vec![i],
                vector,
                residual: 0.0,
            }
        })
        .collect();
    let orphans = modes.len();
    let (class, uncertainty, factored) = classify_scaled(
        operator,
        &scaled,
        &dof_scale,
        scales,
        policy,
        &mut modes,
        &mut receipt,
    )?;
    receipt.nullity = receipt.nullity.map(|c| c + orphans);
    let class = if modes.is_empty() {
        class
    } else {
        modes.truncate(MAX_REPORTED_MODES);
        TerminationClass::Mechanism { modes }
    };
    let usable = matches!(
        class,
        TerminationClass::Converged | TerminationClass::NearMechanism { .. }
    ) && kept.is_empty();
    let factored = factored.filter(|_| usable).map(|factor| Factored {
        active: scaled.active,
        scale: scaled.scale,
        factor,
    });
    let (class, without_redundant) = if redundant.is_empty() {
        (class, None)
    } else {
        (
            TerminationClass::ConstraintDefect {
                kind: ConstraintDefectKind::Redundant,
                constraints: redundant,
            },
            Some(class),
        )
    };
    Ok((
        LinearClassification {
            class,
            without_redundant,
            uncertainty,
            receipt,
        },
        factored,
    ))
}

/// Independent rows, redundant rows and contradictory rows, in input order.
fn constraint_rank(
    constraints: &LagrangeConstraints<'_>,
    unit: &[f64],
    tolerance: f64,
) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    let (mut kept, mut redundant, mut inconsistent) = (Vec::new(), Vec::new(), Vec::new());
    let mut basis: Vec<(Vec<f64>, f64)> = Vec::new();
    for row in 0..constraints.rows.nrows() {
        let mut dense = vec![0.0; unit.len()];
        let (cols, values) = constraints.rows.row(row);
        for (&col, v) in cols.iter().zip(values) {
            dense[col] = v * unit[col];
        }
        let size = euclid(&dense);
        let mut rhs = constraints.rhs[row];
        let mut rhs_scale = rhs.abs();
        if size > 0.0 {
            rhs /= size;
            rhs_scale /= size;
            for v in &mut dense {
                *v /= size;
            }
            for _ in 0..2 {
                for (q, g) in &basis {
                    let c = inner(&dense, q);
                    for (x, y) in dense.iter_mut().zip(q) {
                        *x -= c * y;
                    }
                    rhs -= c * g;
                    rhs_scale = rhs_scale.max((c * g).abs());
                }
            }
        }
        let left = euclid(&dense);
        if left > tolerance {
            for v in &mut dense {
                *v /= left;
            }
            basis.push((dense, rhs / left));
            kept.push(row);
        } else if rhs.abs() > tolerance.max(1e-12) * rhs_scale {
            inconsistent.push(row);
        } else {
            redundant.push(row);
        }
    }
    (kept, redundant, inconsistent)
}

fn scaled_operator(
    operator: &LinearOperator<'_>,
    unit: &[f64],
    active: Vec<usize>,
    kept: &[usize],
) -> Scaled {
    let k = operator.stiffness;
    let mut position = vec![usize::MAX; unit.len()];
    for (at, &i) in active.iter().enumerate() {
        position[i] = at;
    }
    let size = active.len() + kept.len();
    let mut coo = Coo::with_capacity(size, size, k.nnz() + size);
    for (at, &i) in active.iter().enumerate() {
        let (cols, values) = k.row(i);
        // The diagonal must be stored, because shifts are applied to it.
        coo.push(at, at, 0.0);
        for (&col, v) in cols.iter().zip(values) {
            if position[col] != usize::MAX {
                coo.push(at, position[col], v * unit[i] * unit[col]);
            }
        }
    }
    if let Some(constraints) = operator.constraints {
        for (offset, &row) in kept.iter().enumerate() {
            let at = active.len() + offset;
            let (cols, values) = constraints.rows.row(row);
            let size = cols
                .iter()
                .zip(values)
                .map(|(&c, v)| (v * unit[c]).powi(2))
                .sum::<f64>()
                .sqrt();
            coo.push(at, at, 0.0);
            for (&col, v) in cols.iter().zip(values) {
                if position[col] != usize::MAX {
                    let value = v * unit[col] / size;
                    coo.push(at, position[col], value);
                    coo.push(position[col], at, value);
                }
            }
        }
    }
    let a = coo.assemble();
    let norm = (0..size)
        .map(|r| a.row(r).1.iter().map(|v| v.abs()).sum::<f64>())
        .fold(0.0, f64::max);
    let scale = active.iter().map(|&i| unit[i]).collect();
    Scaled {
        a,
        active,
        scale,
        norm,
    }
}

type ScaledOutcome = (
    TerminationClass,
    Option<DiagnosticUncertainty>,
    Option<LdltFactor>,
);

#[allow(clippy::too_many_lines)]
fn classify_scaled(
    operator: &LinearOperator<'_>,
    scaled: &Scaled,
    dof_scale: &[f64],
    scales: &DeclaredScales,
    policy: &ClassificationPolicy,
    modes: &mut Vec<NullMode>,
    receipt: &mut ClassificationReceipt,
) -> Result<ScaledOutcome, SolidError> {
    let size = scaled.size();
    if size == 0 {
        return Ok((TerminationClass::Converged, None, None));
    }
    let constraints = size - scaled.active.len();
    let reader = Reader {
        scaled,
        dof_scale,
        unknowns: dof_scale.len(),
    };

    // Expected motions first: a rigid body can slip through elimination as a
    // roundoff pivot, but it cannot pass this test by accident.
    let mut found: Vec<Vec<f64>> = Vec::new();
    for (kind, candidate) in operator.candidates {
        let mut z = vec![0.0; size];
        for ((slot, &i), e) in z.iter_mut().zip(&scaled.active).zip(&scaled.scale) {
            *slot = candidate[i] / e;
        }
        let before = euclid(&z);
        if before == 0.0 {
            continue;
        }
        project_out(&mut z, &found);
        let after = euclid(&z);
        if after <= 1e-6 * before {
            continue;
        }
        for x in &mut z {
            *x /= after;
        }
        let residual = scaled.residual(&z);
        if residual <= policy.null_residual_tol {
            let (vector, dofs) = reader.physical(&z);
            modes.push(NullMode {
                kind: *kind,
                dofs,
                vector,
                residual,
            });
            found.push(z);
        }
    }

    let factored = match factor(&scaled.a, policy.rank_band[0], policy.allow_2x2) {
        Ok(f) => {
            let inertia = f.inertia();
            receipt.raw_inertia = Some([inertia.positive, inertia.negative]);
            Ok(f)
        }
        Err(LdltError::PivotBreakdown {
            orig_col,
            two_by_two_enabled,
            ..
        }) => {
            let limitation = TerminationClass::FactorizationLimitation {
                orig_col: scaled.active.get(orig_col).copied().unwrap_or(orig_col),
                strategy: receipt.pivot_strategy,
            };
            if !two_by_two_enabled {
                return Ok((limitation, None, None));
            }
            Err(limitation)
        }
        Err(error) => return Err(invalid(&format!("stiffness factorization: {error}"))),
    };

    let on_unknowns: Vec<f64> = (0..size)
        .map(|i| if i < scaled.active.len() { 1.0 } else { 0.0 })
        .collect();
    let mut smallest = 0.0;
    if let Ok(f) = &factored {
        let (quotient, _) = smallest_mode(scaled, f, &on_unknowns);
        smallest = quotient;
        receipt.smallest_eigenvalue = Some(quotient);
        let expected = f.inertia().negative == constraints;
        // Well separated from the band: the rank is not in question.
        if found.is_empty() && expected && quotient > 100.0 * policy.rank_band[1] {
            return Ok(resolved(&reader, f, scales, policy, quotient, receipt));
        }
    }

    let count = |shift: f64| eigenvalues_within(scaled, shift);
    let (Some(low), Some(high)) = (count(policy.rank_band[0]), count(policy.rank_band[1])) else {
        return Ok((
            TerminationClass::UnclassifiedLinearFailure {
                reason: "the shifted operator could not be factored, so its rank is unknown".into(),
            },
            None,
            None,
        ));
    };
    receipt.nullity = [low, high];
    let uncertainty = (low != high).then_some(DiagnosticUncertainty {
        rank_interval: [size - high, size - low],
        smallest_eigenvalue: smallest,
    });
    if high > 0 {
        null_space(scaled, &reader, policy, high, &mut found, modes);
    }
    if !modes.is_empty() {
        // The caller turns the verified modes into the mechanism class.
        return Ok((TerminationClass::Converged, uncertainty, None));
    }
    let factored = match factored {
        Ok(f) => f,
        Err(limitation) => {
            let class = if high == 0 {
                limitation
            } else {
                TerminationClass::IllConditioned {
                    estimate: policy.rank_band[1].recip() * scaled.norm,
                }
            };
            return Ok((class, uncertainty, None));
        }
    };
    if factored.inertia().negative != constraints {
        let class = if high == 0 {
            TerminationClass::UnclassifiedLinearFailure {
                reason: format!(
                    "the admissible stiffness has {} negative directions",
                    factored.inertia().negative.abs_diff(constraints)
                ),
            }
        } else {
            TerminationClass::IllConditioned {
                estimate: scaled.norm / smallest.abs().max(f64::MIN_POSITIVE),
            }
        };
        return Ok((class, uncertainty, None));
    }
    let (class, _, factor) = resolved(&reader, &factored, scales, policy, smallest, receipt);
    Ok((class, uncertainty, factor))
}

/// A positive definite operator: is the response trustworthy, and is it soft?
fn resolved(
    reader: &Reader<'_>,
    factor: &LdltFactor,
    scales: &DeclaredScales,
    policy: &ClassificationPolicy,
    smallest: f64,
    receipt: &mut ClassificationReceipt,
) -> ScaledOutcome {
    let scaled = reader.scaled;
    let estimate = scaled.norm / smallest;
    let error = f64::EPSILON * estimate;
    receipt.response_error = Some(error);
    if !(error <= policy.response_tol) {
        return (TerminationClass::IllConditioned { estimate }, None, None);
    }
    // The softest mode in the declared scales, not in the unit-diagonal metric.
    let weight: Vec<f64> = (0..scaled.size())
        .map(|at| {
            scaled
                .active
                .get(at)
                .map_or(0.0, |&i| (scaled.scale[at] / reader.dof_scale[i]).powi(2))
        })
        .collect();
    let (_, z) = smallest_mode(scaled, factor, &weight);
    let mut product = vec![0.0; z.len()];
    scaled.a.spmv(&z, &mut product);
    let largest = z
        .iter()
        .zip(&weight)
        .map(|(x, w)| x.abs() * w.sqrt())
        .fold(0.0, f64::max);
    let stiffness = inner(&z, &product) / (largest * largest * scales.force_n * scales.length_m);
    receipt.softest_stiffness = Some(stiffness);
    let class = if stiffness < policy.soft_stiffness {
        let (mode, dofs) = reader.physical(&z);
        TerminationClass::NearMechanism {
            mode,
            dofs,
            stiffness,
        }
    } else {
        TerminationClass::Converged
    };
    (class, None, Some(factor.clone()))
}

/// Verified null modes beyond the ones already found, by inverse subspace
/// iteration on a slightly shifted operator.
fn null_space(
    scaled: &Scaled,
    reader: &Reader<'_>,
    policy: &ClassificationPolicy,
    count: usize,
    found: &mut Vec<Vec<f64>>,
    modes: &mut Vec<NullMode>,
) {
    let size = scaled.size();
    let width = count.min(MAX_REPORTED_MODES + found.len()).min(size);
    let Ok(f) = factor(
        &scaled.shifted(policy.rank_band[1]),
        f64::MIN_POSITIVE,
        true,
    ) else {
        return;
    };
    let mut block: Vec<Vec<f64>> = (0..width).map(|c| start_vector(size, c)).collect();
    for _ in 0..10 {
        let mut next: Vec<Vec<f64>> = Vec::with_capacity(width);
        for mut z in block {
            f.solve_in_place(&mut z);
            let before = euclid(&z);
            project_out(&mut z, &next);
            let after = euclid(&z);
            if after > 1e-12 * before {
                for x in &mut z {
                    *x /= after;
                }
                next.push(z);
            }
        }
        block = next;
    }
    // Rotate to Ritz vectors, so that a null direction is not hidden in a mix.
    let width = block.len();
    let mut images = Vec::with_capacity(width);
    for z in &block {
        let mut out = vec![0.0; size];
        scaled.a.spmv(z, &mut out);
        images.push(out);
    }
    // Squared operator: its small eigenvalues are the null directions even when
    // the operator itself is indefinite.
    let gram: Vec<f64> = (0..width * width)
        .map(|at| inner(&images[at / width], &images[at % width]))
        .collect();
    let (_, vectors) = jacobi_eigh(&gram, width);
    let mut ritz: Vec<Vec<f64>> = (0..width)
        .map(|column| {
            let mut z = vec![0.0; size];
            for (row, q) in block.iter().enumerate() {
                let c = vectors[width * row + column];
                for (x, y) in z.iter_mut().zip(q) {
                    *x += c * y;
                }
            }
            z
        })
        .filter(|z| scaled.residual(z) <= policy.null_residual_tol)
        .collect();
    // What remains after the known motions are removed, largest part first.
    let expected = ritz.len().saturating_sub(found.len());
    for _ in 0..expected {
        let mut best: Option<(f64, usize)> = None;
        for (at, z) in ritz.iter_mut().enumerate() {
            project_out(z, found);
            let left = euclid(z);
            if best.is_none_or(|(most, _)| left > most) {
                best = Some((left, at));
            }
        }
        let Some((left, at)) = best else { break };
        if left < 1e-3 {
            break;
        }
        let mut z = ritz.swap_remove(at);
        for x in &mut z {
            *x /= left;
        }
        let residual = scaled.residual(&z);
        if residual <= policy.null_residual_tol {
            let (vector, dofs) = reader.physical(&z);
            modes.push(NullMode {
                kind: MechanismKind::DeformationMechanism,
                dofs,
                vector,
                residual,
            });
        }
        found.push(z);
    }
}
