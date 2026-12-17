//! Per-prefix minimality certificates for exact component-by-component
//! lattice construction, with an independent checker (bead 6ys.20,
//! certificate tranche).
//!
//! A [`CbcPrefixCertificate`] binds, for one scanned component: the exact
//! reduction root (the committed prefix itself — the products a scan scored
//! against are a pure function of `(n, prefix)`, so declaring the prefix
//! declares them exactly, with no hash indirection), the chosen candidate,
//! the exact winning numerator, the exact runner-up numerator or its
//! absence, the winning equality class, the tie rule, the admissible-set
//! rule, and the common-denominator derivation the numerators drop.
//!
//! The checker is an independent STATE/RECOMPUTATION path: it rebuilds from
//! the declared inputs and never trusts executor state. It deliberately shares
//! the crate's `ExactNat`, kernel, residue, and GCD primitives, so it is not an
//! independent arithmetic oracle; common-mode primitive defects require the
//! separate oracle/theorem ratchets. The checker has two honestly named modes:
//!
//! - [`verify_consistency`] recomputes the winning, tie-class, and
//!   runner-up scores from the declared prefix in `O(n · |claims|)` exact
//!   work: cheap, but it proves the DECLARED candidates score as claimed,
//!   not that no other candidate scores lower.
//! - [`audit_minimality`] rescans every admissible candidate at the
//!   declared prefix (`O(n²)` exact work per certificate): the full
//!   minimality proof by exhaustion.
//! - [`verify_consistency_admitted`] and [`audit_minimality_admitted`] first
//!   require a current certified CBC admission whose problem covers the
//!   declared prefix, then bound every hostile vector length before invoking
//!   the corresponding checker.
//!
//! NO-CLAIM: the legacy checker entry points do not require admission. A
//! receipt supplied to an admitted checker bounds one call's problem shape and
//! hostile vector lengths, but it is not a consumable meter and does not claim
//! checker debit equality with the executor schedule. A compact sub-quadratic
//! minimality proof (branch-and-bound / sheaf-glued sections) is the bead's [M]
//! ratchet, not this tranche; the first component's unit-residue-permutation
//! theorem certificate is the [F] ratchet, so certificates here start at the
//! first SCANNED component. Certificates are plain data with no fs-blake3
//! identity minting; identity governance for durable certificate stores
//! belongs to consumers.

#![forbid(unsafe_code)]

use crate::cbc::{
    CbcAdmission, CbcAdmissionError, CbcBudget, CbcExecutionMode, CbcProblem, euler_totient,
};
use crate::cbc_exec::{
    CBC_EXECUTOR_SCHEMA_VERSION, CbcBoundary, CbcControl, CbcExecError, CbcExecutor, CbcPoll,
    CbcRunReceipt, CbcRunStatus, CbcTileShape, RUN_PROTOCOL_VERSION, poll_contained,
};
use crate::cbc_state::{
    CBC_THEOREM_VERSION, CbcContinuationAuthority, CbcCrossIsaPolicy, CbcLineageReceipt, CbcState,
    CbcStateError, Sha256, admission_digest, generator_digest, schedule_digest,
    sha256_domain_start,
};
use crate::qmc::{ExactNat, Lattice, exact_kernel_numerator, gcd, lattice_residue};

/// Version of the certificate schema and checker semantics.
pub const CBC_CERTIFICATE_SCHEMA_VERSION: u32 = 2;

/// Version of the separately admitted certified-execution and atomic-publication
/// protocol (bead `frankensim-epic-bedrock-6ys.20.9`).
pub const CBC_CERTIFIED_EXECUTION_SCHEMA_VERSION: u32 = 1;

/// Version of the exact unit-residue first-component theorem receipt.
pub const CBC_FIRST_COMPONENT_THEOREM_VERSION: u32 = 1;

/// Version of the metered resumable certificate-checker authority and receipt.
pub const CBC_CHECKER_SCHEMA_VERSION: u32 = 1;

/// Deterministic work units debited for atomic authenticated receipt sealing
/// and publication per scanned component.
pub const CBC_RECEIPT_PUBLICATION_WORK_UNITS: u128 = 8;

/// Explicit no-claim statement carried by every certified execution receipt,
/// checker receipt, chain report, and `.20.10` certificate contribution.
pub const CBC_CERTIFICATE_NO_CLAIM_POLICY: &str = "Separately admitted certified CBC execution proves exact per-prefix winner/tie-class/runner-up selection under explicit certificate and total work/memory ceilings, plus the unit-residue first-component theorem (z[0]=1) and linked prefix-chain integrity. Explicit no-claims: (1) Consistency mode proves only declared-candidate score equality, NOT global minimality; (2) an isolated later certificate proves selection only relative to its declared prefix unless verified through a linked chain anchored at z[0]=1; (3) no compact sub-quadratic minimality proof is claimed (full minimality uses exhaustive rescanning); (4) the checker shares fs-rand ExactNat/kernel/residue/GCD primitives and is NOT an independent arithmetic oracle; (5) allocator rounding, OS RSS, elapsed wall time, cross-ISA memory-estimate equality, and terminal .20.10 E2E/DSR signoff remain explicit no-claims.";

/// The declared tie rule token (the only rule this schema admits).
pub const TIE_RULE_LOWEST_CANDIDATE: &str = "lowest-candidate-wins";

/// The declared admissible-set rule token (units modulo `n`).
pub const ADMISSIBLE_RULE_UNITS: &str = "units-modulo-n";

/// One scanned component's exact selection evidence. Construction is
/// executor-side ([`crate::cbc_exec::CbcExecutor`]); checking is here.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CbcPrefixCertificate {
    /// Number of lattice points `n`.
    pub point_count: u32,
    /// The committed prefix INCLUDING the certified component (which is the
    /// last element). This is the exact reduction root: the scan's products
    /// are a pure function of `(n, prefix[..len-1])`.
    pub prefix: Vec<u32>,
    /// Exact winning-score numerator, normalized little-endian base-2³²
    /// limbs, over the dropped denominator `(6n²)^(prefix.len())`.
    pub winning_score_limbs: Vec<u32>,
    /// Candidates whose exact score equals the winning score, ascending.
    /// Always contains the chosen candidate as its minimum. Mirror symmetry
    /// (`c` and `n−c` share a residue multiset) makes real ties structural,
    /// not exotic.
    pub tie_class: Vec<u32>,
    /// The smallest exact score strictly above the winning score, with its
    /// lowest achieving candidate; `None` when every admissible candidate
    /// ties the winner.
    pub runner_up: Option<(Vec<u32>, u32)>,
    /// Exponent `e` in the dropped common denominator `(6n²)^e` (the number
    /// of kernel factors in every compared numerator at this step).
    pub denominator_exponent: u32,
    /// Tie rule token; must equal [`TIE_RULE_LOWEST_CANDIDATE`].
    pub tie_rule: &'static str,
    /// Admissible-set rule token; must equal [`ADMISSIBLE_RULE_UNITS`].
    pub admissible_rule: &'static str,
}

impl CbcPrefixCertificate {
    /// The certified (chosen) component.
    #[must_use]
    pub fn chosen(&self) -> u32 {
        *self
            .prefix
            .last()
            .expect("a certificate binds a non-empty prefix")
    }
}

/// Checker refusals: every variant names what disagreed. Fail-closed — any
/// tampering with scores, limbs, ties, candidates, or derivation tokens
/// lands in exactly one of these.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CbcCertError {
    /// The supplied CBC receipt is stale, construction-only, or for another
    /// point count.
    AdmissionMismatch,
    /// A public certificate vector exceeds the certified admission's checked
    /// logical envelope and is refused before checker allocation/work.
    AdmissionEnvelopeExceeded {
        /// Stable certificate storage class.
        storage_class: &'static str,
        /// Declared elements.
        required: u128,
        /// Elements covered by the receipt.
        admitted: u128,
    },
    /// The prefix was empty or the certified component is the theorem-fixed
    /// first component (certificates start at the first scanned component).
    MalformedPrefix,
    /// `point_count < 3`, a component out of `1..n`, or a non-coprime
    /// prefix component.
    InadmissiblePrefix,
    /// A rule token differs from the schema's declared rule.
    UnknownRule,
    /// The denominator exponent does not equal the prefix length.
    DenominatorMismatch,
    /// A declared exact score uses a non-canonical little-endian limb
    /// representation (one or more zero high limbs). Canonical zero has no
    /// limbs; interior zero limbs remain significant positions and are valid.
    NonCanonicalScoreLimbs {
        /// Stable score-field label.
        field: &'static str,
    },
    /// The tie class is empty, unsorted, out of range, non-coprime, or its
    /// minimum is not the chosen candidate.
    MalformedTieClass,
    /// A declared tie-class member's recomputed score differs from the
    /// declared winning score.
    TieClassScoreMismatch {
        /// The disagreeing candidate.
        candidate: u32,
    },
    /// The recomputed runner-up score or candidate differs from the
    /// declaration, or the declared runner-up does not score strictly above
    /// the winner.
    RunnerUpMismatch,
    /// Full audit: some admissible candidate scores strictly below the
    /// declared winning score.
    NotMinimal {
        /// The candidate that beats the declared winner.
        candidate: u32,
    },
    /// Full audit: the true equality class differs from the declaration.
    TieClassIncomplete,
    /// First-component theorem violation: `z[0]` must equal `1` under
    /// `units-modulo-n` and `lowest-candidate-wins`.
    FirstComponentTheoremViolation {
        /// Point count `n`.
        point_count: u32,
        /// Declared non-unit or non-minimal first component.
        declared: u32,
    },
    /// Authenticated receipt digest, schema/theorem version, or identity
    /// binding disagreed on verification.
    ReceiptIntegrityMismatch {
        /// Stable field label describing the disagreement.
        field: &'static str,
    },
    /// Linked certificate chain broke inductive prefix continuity or parent
    /// digest chaining.
    ChainLinkMismatch {
        /// Zero-based certificate index in the chain where linkage failed.
        index: usize,
        /// Stable reason label.
        detail: &'static str,
    },
}

fn validate_admission(
    admission: &CbcAdmission,
    certificate: &CbcPrefixCertificate,
) -> Result<(), CbcCertError> {
    if !admission.has_current_authority()
        || admission.mode() != CbcExecutionMode::Certified
        || admission.problem().point_count() != certificate.point_count
        || admission.estimate().certificate_schema_version() != CBC_CERTIFICATE_SCHEMA_VERSION
    {
        return Err(CbcCertError::AdmissionMismatch);
    }
    let estimate = admission.estimate();
    envelope_bound(
        "prefix words",
        certificate.prefix.len(),
        admission.problem().dimension(),
    )?;
    envelope_bound(
        "winning score limbs",
        certificate.winning_score_limbs.len(),
        usize::try_from(estimate.score_capacity_limbs())
            .map_err(|_| CbcCertError::AdmissionMismatch)?,
    )?;
    envelope_bound(
        "tie-class words",
        certificate.tie_class.len(),
        usize::try_from(estimate.admissible_candidates_per_prefix())
            .map_err(|_| CbcCertError::AdmissionMismatch)?,
    )?;
    if let Some((runner_limbs, _)) = &certificate.runner_up {
        envelope_bound(
            "runner-up score limbs",
            runner_limbs.len(),
            usize::try_from(estimate.score_capacity_limbs())
                .map_err(|_| CbcCertError::AdmissionMismatch)?,
        )?;
    }
    Ok(())
}

fn envelope_bound(
    storage_class: &'static str,
    required: usize,
    admitted: usize,
) -> Result<(), CbcCertError> {
    if required > admitted {
        return Err(CbcCertError::AdmissionEnvelopeExceeded {
            storage_class,
            required: u128::try_from(required).map_err(|_| CbcCertError::AdmissionMismatch)?,
            admitted: u128::try_from(admitted).map_err(|_| CbcCertError::AdmissionMismatch)?,
        });
    }
    Ok(())
}

/// Recompute the prefix products (the reduction root) from `(n, prefix)`.
fn products_for(n: u32, prefix: &[u32]) -> Vec<ExactNat> {
    let point_count = usize::try_from(n).expect("checker point count fits usize");
    let mut products = vec![ExactNat::one(); point_count];
    for &component in prefix {
        for (point, product) in products.iter_mut().enumerate() {
            let residue = lattice_residue(point, component, n);
            product.mul_assign_factor(exact_kernel_numerator(n, residue));
        }
    }
    products
}

/// Exact score of `candidate` against `products` (normalized).
fn score_for(n: u32, products: &[ExactNat], candidate: u32) -> ExactNat {
    let mut score = ExactNat::zero();
    for (point, product) in products.iter().enumerate() {
        let residue = lattice_residue(point, candidate, n);
        score.add_mul_factor(product, exact_kernel_numerator(n, residue));
    }
    score.normalize();
    score
}

/// Structural checks shared by both modes. Returns the scan prefix (the
/// declared prefix without its certified last component).
fn structural(certificate: &CbcPrefixCertificate) -> Result<&[u32], CbcCertError> {
    let n = certificate.point_count;
    if n < 3 {
        return Err(CbcCertError::InadmissiblePrefix);
    }
    if certificate.prefix.len() < 2 {
        return Err(CbcCertError::MalformedPrefix);
    }
    if certificate.tie_rule != TIE_RULE_LOWEST_CANDIDATE
        || certificate.admissible_rule != ADMISSIBLE_RULE_UNITS
    {
        return Err(CbcCertError::UnknownRule);
    }
    let expected_exponent =
        u32::try_from(certificate.prefix.len()).map_err(|_| CbcCertError::MalformedPrefix)?;
    if certificate.denominator_exponent != expected_exponent {
        return Err(CbcCertError::DenominatorMismatch);
    }
    if certificate.winning_score_limbs.last() == Some(&0) {
        return Err(CbcCertError::NonCanonicalScoreLimbs {
            field: "winning score",
        });
    }
    if certificate
        .runner_up
        .as_ref()
        .is_some_and(|(limbs, _)| limbs.last() == Some(&0))
    {
        return Err(CbcCertError::NonCanonicalScoreLimbs {
            field: "runner-up score",
        });
    }
    for &component in &certificate.prefix {
        if component == 0 || component >= n || gcd(component, n) != 1 {
            return Err(CbcCertError::InadmissiblePrefix);
        }
    }
    let chosen = certificate.chosen();
    if certificate.tie_class.is_empty()
        || certificate.tie_class.first() != Some(&chosen)
        || !certificate
            .tie_class
            .windows(2)
            .all(|pair| pair[0] < pair[1])
        || certificate
            .tie_class
            .iter()
            .any(|&candidate| candidate == 0 || candidate >= n || gcd(candidate, n) != 1)
    {
        return Err(CbcCertError::MalformedTieClass);
    }
    if let Some((_, runner)) = &certificate.runner_up {
        if *runner == 0 || *runner >= n || gcd(*runner, n) != 1 {
            return Err(CbcCertError::RunnerUpMismatch);
        }
        if certificate.tie_class.contains(runner) {
            return Err(CbcCertError::RunnerUpMismatch);
        }
    }
    Ok(&certificate.prefix[..certificate.prefix.len() - 1])
}

/// Admission-gated compact consistency check. The certified receipt must be
/// current, match `point_count`, cover at least the declared prefix dimension,
/// and bound every public vector before the checker performs allocation or
/// exact arithmetic. The receipt is a conservative problem/input-shape
/// authority, not an assertion that checker work debits equal the executor
/// schedule; certificate input storage is caller-owned and already allocated.
///
/// # Errors
/// [`CbcCertError::AdmissionMismatch`] or
/// [`CbcCertError::AdmissionEnvelopeExceeded`] before checker work, otherwise
/// the first semantic [`CbcCertError`] from [`verify_consistency`].
pub fn verify_consistency_admitted(
    admission: CbcAdmission,
    certificate: &CbcPrefixCertificate,
) -> Result<(), CbcCertError> {
    validate_admission(&admission, certificate)?;
    verify_consistency(certificate)
}

/// Admission-gated full minimality audit. The same certified receipt and
/// hostile-input bounds as [`verify_consistency_admitted`] apply before the
/// exhaustive candidate rescan.
///
/// # Errors
/// Admission/envelope mismatch or the first semantic [`CbcCertError`] from
/// [`audit_minimality`].
pub fn audit_minimality_admitted(
    admission: CbcAdmission,
    certificate: &CbcPrefixCertificate,
) -> Result<(), CbcCertError> {
    validate_admission(&admission, certificate)?;
    audit_minimality(certificate)
}

/// Compact consistency check: recompute the declared candidates' exact
/// scores from the declared reduction root. Proves the declaration is
/// internally exact; does NOT prove global minimality (see
/// [`audit_minimality`]).
///
/// # Errors
/// The first [`CbcCertError`] the certificate fails.
pub fn verify_consistency(certificate: &CbcPrefixCertificate) -> Result<(), CbcCertError> {
    let scan_prefix = structural(certificate)?;
    let n = certificate.point_count;
    let products = products_for(n, scan_prefix);
    for &candidate in &certificate.tie_class {
        let score = score_for(n, &products, candidate);
        if score.limbs() != certificate.winning_score_limbs.as_slice() {
            return Err(CbcCertError::TieClassScoreMismatch { candidate });
        }
    }
    if let Some((declared_limbs, runner)) = &certificate.runner_up {
        let score = score_for(n, &products, *runner);
        if score.limbs() != declared_limbs.as_slice() {
            return Err(CbcCertError::RunnerUpMismatch);
        }
        let mut winning = ExactNat::zero();
        winning.add_mul_factor(&exact_from_limbs(&certificate.winning_score_limbs), 1);
        winning.normalize();
        if score.magnitude_cmp(&winning) != core::cmp::Ordering::Greater {
            return Err(CbcCertError::RunnerUpMismatch);
        }
    }
    Ok(())
}

/// Full minimality audit by exhaustion: rescan every admissible candidate
/// at the declared reduction root and require the declared winner, equality
/// class, and runner-up to be exactly what the scan finds.
///
/// # Errors
/// The first [`CbcCertError`] the certificate fails.
pub fn audit_minimality(certificate: &CbcPrefixCertificate) -> Result<(), CbcCertError> {
    let scan_prefix = structural(certificate)?;
    let n = certificate.point_count;
    let products = products_for(n, scan_prefix);
    let winning = exact_from_limbs(&certificate.winning_score_limbs);
    let mut true_ties = Vec::new();
    let mut true_runner: Option<(ExactNat, u32)> = None;
    for candidate in 1..n {
        if gcd(candidate, n) != 1 {
            continue;
        }
        let score = score_for(n, &products, candidate);
        match score.magnitude_cmp(&winning) {
            core::cmp::Ordering::Less => {
                return Err(CbcCertError::NotMinimal { candidate });
            }
            core::cmp::Ordering::Equal => true_ties.push(candidate),
            core::cmp::Ordering::Greater => {
                let replace = match &true_runner {
                    None => true,
                    Some((best_above, _)) => {
                        score.magnitude_cmp(best_above) == core::cmp::Ordering::Less
                    }
                };
                if replace {
                    true_runner = Some((score, candidate));
                }
            }
        }
    }
    if true_ties != certificate.tie_class {
        return Err(CbcCertError::TieClassIncomplete);
    }
    match (&certificate.runner_up, true_runner) {
        (None, None) => Ok(()),
        (Some((declared_limbs, declared_candidate)), Some((true_score, true_candidate))) => {
            if true_score.limbs() == declared_limbs.as_slice()
                && *declared_candidate == true_candidate
            {
                Ok(())
            } else {
                Err(CbcCertError::RunnerUpMismatch)
            }
        }
        _ => Err(CbcCertError::RunnerUpMismatch),
    }
}

/// Rebuild an [`ExactNat`] from declared limbs (normalizing defensively).
fn exact_from_limbs(limbs: &[u32]) -> ExactNat {
    let mut value = ExactNat::try_from_limbs_with_capacity(limbs, limbs.len())
        .expect("caller-owned certificate limbs fit memory");
    value.normalize();
    value
}

// ============================================================================
// Separately Admitted Certified Execution, Atomic Publication, First-Component
// Theorem, Linked Chain Audit, and Metered Resumable Checker (bead 6ys.20.9)
// ============================================================================

const CHECKER_STRUCTURAL_UNITS: u128 = 16;
const CHECKER_GCD_UNITS: u128 = 4;
const CHECKER_FINALIZE_UNITS: u128 = 8;

/// Explicit budget separating certificate-only marginal work/memory ceilings
/// from total certified-run work/memory ceilings (bead `6ys.20.9`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CbcCertificateBudget {
    max_certificate_work_units: u128,
    max_certificate_memory_bytes: u128,
    max_total_work_units: u128,
    max_total_memory_bytes: u128,
}

impl CbcCertificateBudget {
    /// Explicit unbounded certified budget for tests and controlled callers.
    pub const UNBOUNDED: Self = Self {
        max_certificate_work_units: u128::MAX,
        max_certificate_memory_bytes: u128::MAX,
        max_total_work_units: u128::MAX,
        max_total_memory_bytes: u128::MAX,
    };

    /// Construct a certified execution budget with separate certificate-only
    /// and total work/memory ceilings.
    #[must_use]
    pub const fn new(
        max_certificate_work_units: u128,
        max_certificate_memory_bytes: u128,
        max_total_work_units: u128,
        max_total_memory_bytes: u128,
    ) -> Self {
        Self {
            max_certificate_work_units,
            max_certificate_memory_bytes,
            max_total_work_units,
            max_total_memory_bytes,
        }
    }

    /// Maximum marginal work units dedicated to certificate bookkeeping,
    /// emission, and authenticated receipt publication.
    #[must_use]
    pub const fn max_certificate_work_units(self) -> u128 {
        self.max_certificate_work_units
    }

    /// Maximum marginal requested-capacity logical bytes dedicated to
    /// certificates and authenticated receipt storage.
    #[must_use]
    pub const fn max_certificate_memory_bytes(self) -> u128 {
        self.max_certificate_memory_bytes
    }

    /// Maximum combined construction + certificate + receipt work units.
    #[must_use]
    pub const fn max_total_work_units(self) -> u128 {
        self.max_total_work_units
    }

    /// Maximum combined construction + certificate + receipt logical bytes.
    #[must_use]
    pub const fn max_total_memory_bytes(self) -> u128 {
        self.max_total_memory_bytes
    }
}

/// Checked, allocation-free resource estimate for separately admitted certified
/// CBC execution and atomic receipt publication.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CbcCertifiedEstimate {
    certified_schema_version: u32,
    certificate_schema_version: u32,
    first_component_theorem_version: u32,
    construction_work_units: u128,
    executor_certificate_work_units: u128,
    receipt_publication_work_units: u128,
    certificate_work_units: u128,
    total_work_units: u128,
    construction_memory_bytes: u128,
    certificate_payload_memory_bytes: u128,
    receipt_storage_bytes: u128,
    certificate_memory_bytes: u128,
    total_memory_bytes: u128,
    scanned_prefixes: u128,
    max_tie_class_words: u128,
    score_capacity_limbs: u128,
    product_capacity_limbs: u128,
}

impl CbcCertifiedEstimate {
    /// Certified-execution schema version.
    #[must_use]
    pub const fn certified_schema_version(self) -> u32 {
        self.certified_schema_version
    }

    /// Underlying per-prefix certificate schema version.
    #[must_use]
    pub const fn certificate_schema_version(self) -> u32 {
        self.certificate_schema_version
    }

    /// First-component unit-residue theorem receipt version.
    #[must_use]
    pub const fn first_component_theorem_version(self) -> u32 {
        self.first_component_theorem_version
    }

    /// Base construction-only work units (for exact comparison against
    /// uncertified mode).
    #[must_use]
    pub const fn construction_work_units(self) -> u128 {
        self.construction_work_units
    }

    /// Marginal executor certificate bookkeeping and emission work units.
    #[must_use]
    pub const fn executor_certificate_work_units(self) -> u128 {
        self.executor_certificate_work_units
    }

    /// Deterministic atomic receipt sealing and publication work units.
    #[must_use]
    pub const fn receipt_publication_work_units(self) -> u128 {
        self.receipt_publication_work_units
    }

    /// Total marginal certificate work units (`executor_certificate + receipt`).
    #[must_use]
    pub const fn certificate_work_units(self) -> u128 {
        self.certificate_work_units
    }

    /// Total certified execution work units (`construction + certificate`).
    #[must_use]
    pub const fn total_work_units(self) -> u128 {
        self.total_work_units
    }

    /// Base construction-only logical state bytes.
    #[must_use]
    pub const fn construction_memory_bytes(self) -> u128 {
        self.construction_memory_bytes
    }

    /// Marginal executor certificate payload and runner-up/tie memory bytes.
    #[must_use]
    pub const fn certificate_payload_memory_bytes(self) -> u128 {
        self.certificate_payload_memory_bytes
    }

    /// Pre-reserved authenticated receipt-header storage bytes.
    #[must_use]
    pub const fn receipt_storage_bytes(self) -> u128 {
        self.receipt_storage_bytes
    }

    /// Total marginal certificate logical memory bytes (`payload + receipts`).
    #[must_use]
    pub const fn certificate_memory_bytes(self) -> u128 {
        self.certificate_memory_bytes
    }

    /// Total certified logical memory bytes (`certified_executor + receipts`).
    #[must_use]
    pub const fn total_memory_bytes(self) -> u128 {
        self.total_memory_bytes
    }

    /// Number of scanned prefixes (`dimension - 1`).
    #[must_use]
    pub const fn scanned_prefixes(self) -> u128 {
        self.scanned_prefixes
    }

    /// Worst-case structural tie-class cardinality (`phi(n)`).
    #[must_use]
    pub const fn max_tie_class_words(self) -> u128 {
        self.max_tie_class_words
    }

    /// Admitted score limb capacity per certificate score field.
    #[must_use]
    pub const fn score_capacity_limbs(self) -> u128 {
        self.score_capacity_limbs
    }

    /// Admitted product limb capacity.
    #[must_use]
    pub const fn product_capacity_limbs(self) -> u128 {
        self.product_capacity_limbs
    }
}

/// Typed, allocation-free refusal from [`CbcCertifiedAdmission::admit`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CbcCertifiedAdmissionError {
    /// Underlying base problem or schema-v4 estimation/admission refused.
    BaseAdmission(CbcAdmissionError),
    /// Checked certified-envelope arithmetic overflowed `u128`.
    EstimateOverflow {
        /// Stable label for the overflowing bound.
        quantity: &'static str,
    },
    /// Receipt storage or total certified logical state exceeded target bounds.
    TargetCapacityExceeded {
        /// Stable quantity label.
        quantity: &'static str,
        /// Required elements or bytes.
        required: u128,
        /// Target upper limit.
        limit: u128,
    },
    /// Certificate-only marginal work exceeded `max_certificate_work_units`.
    CertificateWorkBudgetExceeded {
        /// Required marginal certificate work units.
        required: u128,
        /// Caller-supplied certificate work ceiling.
        available: u128,
    },
    /// Certificate-only marginal memory exceeded `max_certificate_memory_bytes`.
    CertificateMemoryBudgetExceeded {
        /// Required marginal certificate bytes.
        required: u128,
        /// Caller-supplied certificate memory ceiling.
        available: u128,
    },
    /// Combined certified work exceeded `max_total_work_units`.
    TotalWorkBudgetExceeded {
        /// Required total work units.
        required: u128,
        /// Caller-supplied total work ceiling.
        available: u128,
    },
    /// Combined certified logical memory exceeded `max_total_memory_bytes`.
    TotalMemoryBudgetExceeded {
        /// Required total logical bytes.
        required: u128,
        /// Caller-supplied total memory ceiling.
        available: u128,
    },
}

impl From<CbcAdmissionError> for CbcCertifiedAdmissionError {
    fn from(error: CbcAdmissionError) -> Self {
        Self::BaseAdmission(error)
    }
}

/// Sealed, separately admitted capability required to construct and run
/// [`CbcCertifiedExecutor`], validate linked certificate chains, or admit
/// metered certificate checking.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CbcCertifiedAdmission {
    base_admission: CbcAdmission,
    budget: CbcCertificateBudget,
    estimate: CbcCertifiedEstimate,
    schedule_digest: [u8; 32],
    base_admission_digest: [u8; 32],
    certified_admission_digest: [u8; 32],
}

impl CbcCertifiedAdmission {
    /// Compute the allocation-free certified estimate without checking budgets.
    ///
    /// # Errors
    /// [`CbcCertifiedAdmissionError::BaseAdmission`],
    /// [`CbcCertifiedAdmissionError::EstimateOverflow`], or
    /// [`CbcCertifiedAdmissionError::TargetCapacityExceeded`].
    #[must_use = "the checked certified estimate feeds budget admission"]
    pub fn estimate_problem(
        problem: CbcProblem,
    ) -> Result<CbcCertifiedEstimate, CbcCertifiedAdmissionError> {
        let construction = problem.estimate_for(CbcExecutionMode::Construction)?;
        let certified = problem.estimate_for(CbcExecutionMode::Certified)?;
        let scanned_prefixes = u128::try_from(problem.dimension().saturating_sub(1)).map_err(
            |_| CbcCertifiedAdmissionError::EstimateOverflow {
                quantity: "scanned prefixes",
            },
        )?;
        let receipt_publication_work_units = scanned_prefixes
            .checked_mul(CBC_RECEIPT_PUBLICATION_WORK_UNITS)
            .ok_or(CbcCertifiedAdmissionError::EstimateOverflow {
                quantity: "receipt publication work",
            })?;
        let executor_certificate_work_units = certified.certificate_work_units();
        let certificate_work_units = executor_certificate_work_units
            .checked_add(receipt_publication_work_units)
            .ok_or(CbcCertifiedAdmissionError::EstimateOverflow {
                quantity: "total certificate marginal work",
            })?;
        let total_work_units = certified
            .work_units()
            .checked_add(receipt_publication_work_units)
            .ok_or(CbcCertifiedAdmissionError::EstimateOverflow {
                quantity: "total certified work",
            })?;

        let receipt_header_size =
            u128::try_from(core::mem::size_of::<CbcCertificateReceiptHeader>()).map_err(|_| {
                CbcCertifiedAdmissionError::EstimateOverflow {
                    quantity: "receipt header size",
                }
            })?;
        let receipt_storage_bytes = scanned_prefixes
            .checked_mul(receipt_header_size)
            .ok_or(CbcCertifiedAdmissionError::EstimateOverflow {
                quantity: "receipt header storage bytes",
            })?;
        let vec_byte_limit = u128::try_from(isize::MAX).map_err(|_| {
            CbcCertifiedAdmissionError::EstimateOverflow {
                quantity: "target isize conversion",
            }
        })?;
        if receipt_storage_bytes > vec_byte_limit {
            return Err(CbcCertifiedAdmissionError::TargetCapacityExceeded {
                quantity: "receipt header array bytes",
                required: receipt_storage_bytes,
                limit: vec_byte_limit,
            });
        }
        let construction_memory_bytes = construction.logical_state_bytes();
        let certificate_payload_memory_bytes = certified
            .logical_state_bytes()
            .saturating_sub(construction_memory_bytes);
        let certificate_memory_bytes = certificate_payload_memory_bytes
            .checked_add(receipt_storage_bytes)
            .ok_or(CbcCertifiedAdmissionError::EstimateOverflow {
                quantity: "total certificate marginal memory",
            })?;
        let total_memory_bytes = certified
            .logical_state_bytes()
            .checked_add(receipt_storage_bytes)
            .ok_or(CbcCertifiedAdmissionError::EstimateOverflow {
                quantity: "total certified memory",
            })?;
        let usize_limit = u128::try_from(usize::MAX).map_err(|_| {
            CbcCertifiedAdmissionError::EstimateOverflow {
                quantity: "target usize conversion",
            }
        })?;
        if let Some(addr_space) = usize_limit.checked_add(1) {
            if total_memory_bytes > addr_space {
                return Err(CbcCertifiedAdmissionError::TargetCapacityExceeded {
                    quantity: "certified logical-state address-space bytes",
                    required: total_memory_bytes,
                    limit: addr_space,
                });
            }
        }
        Ok(CbcCertifiedEstimate {
            certified_schema_version: CBC_CERTIFIED_EXECUTION_SCHEMA_VERSION,
            certificate_schema_version: certified.certificate_schema_version(),
            first_component_theorem_version: CBC_FIRST_COMPONENT_THEOREM_VERSION,
            construction_work_units: construction.work_units(),
            executor_certificate_work_units,
            receipt_publication_work_units,
            certificate_work_units,
            total_work_units,
            construction_memory_bytes,
            certificate_payload_memory_bytes,
            receipt_storage_bytes,
            certificate_memory_bytes,
            total_memory_bytes,
            scanned_prefixes,
            max_tie_class_words: certified.admissible_candidates_per_prefix(),
            score_capacity_limbs: certified.score_capacity_limbs(),
            product_capacity_limbs: certified.product_capacity_limbs(),
        })
    }

    /// Admit a problem under separate certificate-only and total budgets
    /// without allocating.
    ///
    /// # Errors
    /// Refuses structural/overflow/target errors first, then certificate-only
    /// work/memory budgets, then total work/memory budgets.
    #[must_use = "a refused certified admission must not execute"]
    pub fn admit(
        problem: CbcProblem,
        budget: CbcCertificateBudget,
    ) -> Result<Self, CbcCertifiedAdmissionError> {
        let estimate = Self::estimate_problem(problem)?;
        if estimate.certificate_work_units > budget.max_certificate_work_units {
            return Err(CbcCertifiedAdmissionError::CertificateWorkBudgetExceeded {
                required: estimate.certificate_work_units,
                available: budget.max_certificate_work_units,
            });
        }
        if estimate.certificate_memory_bytes > budget.max_certificate_memory_bytes {
            return Err(CbcCertifiedAdmissionError::CertificateMemoryBudgetExceeded {
                required: estimate.certificate_memory_bytes,
                available: budget.max_certificate_memory_bytes,
            });
        }
        if estimate.total_work_units > budget.max_total_work_units {
            return Err(CbcCertifiedAdmissionError::TotalWorkBudgetExceeded {
                required: estimate.total_work_units,
                available: budget.max_total_work_units,
            });
        }
        if estimate.total_memory_bytes > budget.max_total_memory_bytes {
            return Err(CbcCertifiedAdmissionError::TotalMemoryBudgetExceeded {
                required: estimate.total_memory_bytes,
                available: budget.max_total_memory_bytes,
            });
        }
        let base_budget =
            CbcBudget::new(budget.max_total_work_units, budget.max_total_memory_bytes);
        let base_admission = problem.admit_for(CbcExecutionMode::Certified, base_budget)?;
        let sched_digest = schedule_digest(&base_admission);
        let base_digest = admission_digest(&base_admission);
        let cert_digest = compute_certified_admission_digest(
            &estimate,
            &budget,
            &sched_digest,
            &base_digest,
            problem,
        );
        Ok(Self {
            base_admission,
            budget,
            estimate,
            schedule_digest: sched_digest,
            base_admission_digest: base_digest,
            certified_admission_digest: cert_digest,
        })
    }

    /// Revalidate that this receipt matches the current target, schema
    /// versions, base authority, and sealed digest.
    #[must_use]
    pub fn has_current_authority(&self) -> bool {
        if !self.base_admission.has_current_authority()
            || self.base_admission.mode() != CbcExecutionMode::Certified
            || self.estimate.certified_schema_version != CBC_CERTIFIED_EXECUTION_SCHEMA_VERSION
            || self.estimate.certificate_schema_version != CBC_CERTIFICATE_SCHEMA_VERSION
            || self.estimate.first_component_theorem_version != CBC_FIRST_COMPONENT_THEOREM_VERSION
        {
            return false;
        }
        let expected_sched = schedule_digest(&self.base_admission);
        let expected_base = admission_digest(&self.base_admission);
        if self.schedule_digest != expected_sched || self.base_admission_digest != expected_base {
            return false;
        }
        let expected_cert = compute_certified_admission_digest(
            &self.estimate,
            &self.budget,
            &self.schedule_digest,
            &self.base_admission_digest,
            self.base_admission.problem(),
        );
        self.certified_admission_digest == expected_cert
    }

    /// Underlying certified schema-v4 base admission receipt.
    #[must_use]
    pub const fn base_admission(self) -> CbcAdmission {
        self.base_admission
    }

    /// Admitted CBC problem `(n, dim)`.
    #[must_use]
    pub const fn problem(self) -> CbcProblem {
        self.base_admission.problem()
    }

    /// Caller-supplied certificate and total budgets.
    #[must_use]
    pub const fn budget(self) -> CbcCertificateBudget {
        self.budget
    }

    /// Checked certified estimate.
    #[must_use]
    pub const fn estimate(self) -> CbcCertifiedEstimate {
        self.estimate
    }

    /// Sealed SHA-256 digest of the execution debit schedule.
    #[must_use]
    pub const fn schedule_digest(self) -> [u8; 32] {
        self.schedule_digest
    }

    /// Sealed SHA-256 digest of the underlying base admission receipt.
    #[must_use]
    pub const fn base_admission_digest(self) -> [u8; 32] {
        self.base_admission_digest
    }

    /// Sealed SHA-256 digest of this separately admitted certified receipt.
    #[must_use]
    pub const fn certified_admission_digest(self) -> [u8; 32] {
        self.certified_admission_digest
    }
}

fn compute_certified_admission_digest(
    estimate: &CbcCertifiedEstimate,
    budget: &CbcCertificateBudget,
    sched_digest: &[u8; 32],
    base_digest: &[u8; 32],
    problem: CbcProblem,
) -> [u8; 32] {
    let mut h = sha256_domain_start(b"org.frankensim.fs-rand.cbc-certified-admission.v1");
    h.update(&estimate.certified_schema_version.to_le_bytes());
    h.update(&estimate.certificate_schema_version.to_le_bytes());
    h.update(&estimate.first_component_theorem_version.to_le_bytes());
    h.update(&problem.point_count().to_le_bytes());
    h.update(&(problem.dimension() as u64).to_le_bytes());
    h.update(&budget.max_certificate_work_units.to_le_bytes());
    h.update(&budget.max_certificate_memory_bytes.to_le_bytes());
    h.update(&budget.max_total_work_units.to_le_bytes());
    h.update(&budget.max_total_memory_bytes.to_le_bytes());
    h.update(&estimate.construction_work_units.to_le_bytes());
    h.update(&estimate.executor_certificate_work_units.to_le_bytes());
    h.update(&estimate.receipt_publication_work_units.to_le_bytes());
    h.update(&estimate.certificate_work_units.to_le_bytes());
    h.update(&estimate.total_work_units.to_le_bytes());
    h.update(&estimate.construction_memory_bytes.to_le_bytes());
    h.update(&estimate.certificate_payload_memory_bytes.to_le_bytes());
    h.update(&estimate.receipt_storage_bytes.to_le_bytes());
    h.update(&estimate.certificate_memory_bytes.to_le_bytes());
    h.update(&estimate.total_memory_bytes.to_le_bytes());
    h.update(&estimate.scanned_prefixes.to_le_bytes());
    h.update(&estimate.max_tie_class_words.to_le_bytes());
    h.update(&estimate.score_capacity_limbs.to_le_bytes());
    h.update(&estimate.product_capacity_limbs.to_le_bytes());
    h.update(sched_digest);
    h.update(base_digest);
    h.finalize()
}

/// Authenticated receipt proving the exact unit-residue permutation theorem
/// for the first component `z[0] == 1`:
///
/// For every `c` with `gcd(c, n) == 1`, `k -> (k * c) mod n` permutes
/// `{0..n-1}`, so every unit achieves the identical Bernoulli-B₂ numerator sum
/// `sum_{r=0}^{n-1} (7n² + 6r² - 6rn) = 6n³ + n` over common denominator `6n²`.
/// Under `lowest-candidate-wins`, `z[0] = 1` is uniquely minimal across all
/// `phi(n)` tied units.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CbcFirstComponentTheoremReceipt {
    /// Version of this theorem receipt.
    pub theorem_version: u32,
    /// Number of lattice points `n >= 3`.
    pub point_count: u32,
    /// Chosen first component (must equal `1`).
    pub chosen_component: u32,
    /// Number of tied units `phi(n)` achieving the exact same score.
    pub unit_tie_class_size: u32,
    /// Exact common numerator sum `6n³ + n` shared by every unit modulo `n`.
    pub common_numerator_sum: u128,
    /// Dropped common denominator exponent (`1`, denoting `(6n²)^1`).
    pub denominator_exponent: u32,
    /// Tie rule token.
    pub tie_rule: &'static str,
    /// Admissible-set rule token.
    pub admissible_rule: &'static str,
    /// Domain-separated SHA-256 digest binding every field above.
    pub receipt_digest: [u8; 32],
}

impl CbcFirstComponentTheoremReceipt {
    /// Reverify every field and digest of this theorem receipt from scratch.
    ///
    /// # Errors
    /// [`CbcCertError::InadmissiblePrefix`],
    /// [`CbcCertError::FirstComponentTheoremViolation`],
    /// [`CbcCertError::UnknownRule`], [`CbcCertError::DenominatorMismatch`],
    /// or [`CbcCertError::ReceiptIntegrityMismatch`].
    pub fn verify_integrity(&self) -> Result<(), CbcCertError> {
        if self.theorem_version != CBC_FIRST_COMPONENT_THEOREM_VERSION {
            return Err(CbcCertError::ReceiptIntegrityMismatch {
                field: "first_component.theorem_version",
            });
        }
        if self.tie_rule != TIE_RULE_LOWEST_CANDIDATE
            || self.admissible_rule != ADMISSIBLE_RULE_UNITS
        {
            return Err(CbcCertError::UnknownRule);
        }
        if self.denominator_exponent != 1 {
            return Err(CbcCertError::DenominatorMismatch);
        }
        let recomputed = verify_first_component_theorem(self.point_count, self.chosen_component)?;
        if self.unit_tie_class_size != recomputed.unit_tie_class_size
            || self.common_numerator_sum != recomputed.common_numerator_sum
            || self.receipt_digest != recomputed.receipt_digest
        {
            return Err(CbcCertError::ReceiptIntegrityMismatch {
                field: "first_component.receipt_digest",
            });
        }
        Ok(())
    }
}

/// Independently verify the first-component unit-residue permutation theorem
/// for `(point_count, chosen_first)` without allocating.
///
/// # Errors
/// [`CbcCertError::InadmissiblePrefix`] if `point_count < 3`, or
/// [`CbcCertError::FirstComponentTheoremViolation`] if `chosen_first != 1`.
pub fn verify_first_component_theorem(
    point_count: u32,
    chosen_first: u32,
) -> Result<CbcFirstComponentTheoremReceipt, CbcCertError> {
    if point_count < 3 {
        return Err(CbcCertError::InadmissiblePrefix);
    }
    if chosen_first != 1 {
        return Err(CbcCertError::FirstComponentTheoremViolation {
            point_count,
            declared: chosen_first,
        });
    }
    let unit_tie_class_size = euler_totient(point_count);
    let n = u128::from(point_count);
    // Exact identity: sum_{r=0}^{n-1} (7n^2 + 6r^2 - 6rn) = 6n^3 + n.
    // Fits u128 for every u32 n (max 6*(2^32-1)^3 + (2^32-1) < 4.76e29 < 3.40e38).
    let common_numerator_sum = 6_u128 * n * n * n + n;
    let mut h = sha256_domain_start(b"org.frankensim.fs-rand.cbc-first-component-theorem.v1");
    h.update(&CBC_FIRST_COMPONENT_THEOREM_VERSION.to_le_bytes());
    h.update(&point_count.to_le_bytes());
    h.update(&chosen_first.to_le_bytes());
    h.update(&unit_tie_class_size.to_le_bytes());
    h.update(&common_numerator_sum.to_le_bytes());
    h.update(&1_u32.to_le_bytes());
    h.update(&(TIE_RULE_LOWEST_CANDIDATE.len() as u32).to_le_bytes());
    h.update(TIE_RULE_LOWEST_CANDIDATE.as_bytes());
    h.update(&(ADMISSIBLE_RULE_UNITS.len() as u32).to_le_bytes());
    h.update(ADMISSIBLE_RULE_UNITS.as_bytes());
    let receipt_digest = h.finalize();
    Ok(CbcFirstComponentTheoremReceipt {
        theorem_version: CBC_FIRST_COMPONENT_THEOREM_VERSION,
        point_count,
        chosen_component: chosen_first,
        unit_tie_class_size,
        common_numerator_sum,
        denominator_exponent: 1,
        tie_rule: TIE_RULE_LOWEST_CANDIDATE,
        admissible_rule: ADMISSIBLE_RULE_UNITS,
        receipt_digest,
    })
}

/// Fixed-size, allocation-free header sealed atomically alongside each emitted
/// [`CbcPrefixCertificate`] inside [`CbcCertifiedExecutor`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CbcCertificateReceiptHeader {
    /// Certified-execution schema version.
    pub certified_schema_version: u32,
    /// Per-prefix certificate schema version.
    pub certificate_schema_version: u32,
    /// Executor schema version.
    pub executor_schema_version: u32,
    /// Exact CBC theorem semantics version.
    pub theorem_version: u32,
    /// Zero-based index of this scanned certificate (`prefix.len() - 2`).
    pub sequence_index: u32,
    /// Cryptographic chain link to the previous receipt (`first_component.receipt_digest`
    /// for `sequence_index == 0`, else previous `receipt_digest`).
    pub parent_receipt_digest: [u8; 32],
    /// Domain-separated SHA-256 digest of the scan's exact reduction root
    /// `(point_count, prefix[..prefix.len() - 1])`.
    pub prefix_root_digest: [u8; 32],
    /// Domain-separated SHA-256 digest of the sealed execution schedule.
    pub schedule_digest: [u8; 32],
    /// Domain-separated SHA-256 digest of the [`CbcCertifiedAdmission`].
    pub certified_admission_digest: [u8; 32],
    /// Domain-separated SHA-256 digest over the complete certificate payload.
    pub certificate_payload_digest: [u8; 32],
    /// Domain-separated SHA-256 digest authenticating every field above.
    pub receipt_digest: [u8; 32],
}

/// Full authenticated per-prefix certificate receipt binding the certificate
/// payload to its versioned schema/theorem/schedule/admission and parent-chain
/// identity.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CbcCertificateReceipt {
    /// Authenticated cryptographic header and identity bindings.
    pub header: CbcCertificateReceiptHeader,
    /// The bound per-prefix selection evidence.
    pub certificate: CbcPrefixCertificate,
}

impl CbcCertificateReceipt {
    /// Verify receipt versions, sequence-index alignment, prefix-root digest,
    /// payload digest, and outer `receipt_digest` without mutating or trusting
    /// any cached state.
    ///
    /// # Errors
    /// [`CbcCertError::MalformedPrefix`] or
    /// [`CbcCertError::ReceiptIntegrityMismatch`].
    pub fn verify_receipt_integrity(&self) -> Result<(), CbcCertError> {
        let h = &self.header;
        if h.certified_schema_version != CBC_CERTIFIED_EXECUTION_SCHEMA_VERSION {
            return Err(CbcCertError::ReceiptIntegrityMismatch {
                field: "certified_schema_version",
            });
        }
        if h.certificate_schema_version != CBC_CERTIFICATE_SCHEMA_VERSION {
            return Err(CbcCertError::ReceiptIntegrityMismatch {
                field: "certificate_schema_version",
            });
        }
        if h.executor_schema_version != CBC_EXECUTOR_SCHEMA_VERSION {
            return Err(CbcCertError::ReceiptIntegrityMismatch {
                field: "executor_schema_version",
            });
        }
        if h.theorem_version != CBC_THEOREM_VERSION {
            return Err(CbcCertError::ReceiptIntegrityMismatch {
                field: "theorem_version",
            });
        }
        if self.certificate.prefix.len() < 2 {
            return Err(CbcCertError::MalformedPrefix);
        }
        let expected_seq = u32::try_from(self.certificate.prefix.len() - 2)
            .map_err(|_| CbcCertError::MalformedPrefix)?;
        if h.sequence_index != expected_seq {
            return Err(CbcCertError::ReceiptIntegrityMismatch {
                field: "sequence_index",
            });
        }
        let expected_prefix_root = compute_prefix_root_digest(
            self.certificate.point_count,
            &self.certificate.prefix[..self.certificate.prefix.len() - 1],
        );
        if h.prefix_root_digest != expected_prefix_root {
            return Err(CbcCertError::ReceiptIntegrityMismatch {
                field: "prefix_root_digest",
            });
        }
        let expected_payload = compute_certificate_payload_digest(&self.certificate);
        if h.certificate_payload_digest != expected_payload {
            return Err(CbcCertError::ReceiptIntegrityMismatch {
                field: "certificate_payload_digest",
            });
        }
        let expected_digest = compute_receipt_header_digest(
            h.certified_schema_version,
            h.certificate_schema_version,
            h.executor_schema_version,
            h.theorem_version,
            h.sequence_index,
            &h.parent_receipt_digest,
            &h.prefix_root_digest,
            &h.schedule_digest,
            &h.certified_admission_digest,
            &h.certificate_payload_digest,
        );
        if h.receipt_digest != expected_digest {
            return Err(CbcCertError::ReceiptIntegrityMismatch {
                field: "receipt_digest",
            });
        }
        Ok(())
    }

    /// Canonical little-endian bytes of this authenticated receipt for G5
    /// deterministic persistence and replay comparison.
    #[must_use]
    pub fn to_canonical_le_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"FSCBCRT\0");
        out.extend_from_slice(&self.header.certified_schema_version.to_le_bytes());
        out.extend_from_slice(&self.header.certificate_schema_version.to_le_bytes());
        out.extend_from_slice(&self.header.executor_schema_version.to_le_bytes());
        out.extend_from_slice(&self.header.theorem_version.to_le_bytes());
        out.extend_from_slice(&self.header.sequence_index.to_le_bytes());
        out.extend_from_slice(&self.header.parent_receipt_digest);
        out.extend_from_slice(&self.header.prefix_root_digest);
        out.extend_from_slice(&self.header.schedule_digest);
        out.extend_from_slice(&self.header.certified_admission_digest);
        out.extend_from_slice(&self.header.certificate_payload_digest);
        out.extend_from_slice(&self.certificate.point_count.to_le_bytes());
        out.extend_from_slice(&(self.certificate.prefix.len() as u32).to_le_bytes());
        for &w in &self.certificate.prefix {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out.extend_from_slice(&(self.certificate.winning_score_limbs.len() as u32).to_le_bytes());
        for &w in &self.certificate.winning_score_limbs {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out.extend_from_slice(&(self.certificate.tie_class.len() as u32).to_le_bytes());
        for &w in &self.certificate.tie_class {
            out.extend_from_slice(&w.to_le_bytes());
        }
        match &self.certificate.runner_up {
            None => out.push(0),
            Some((limbs, cand)) => {
                out.push(1);
                out.extend_from_slice(&(limbs.len() as u32).to_le_bytes());
                for &w in limbs {
                    out.extend_from_slice(&w.to_le_bytes());
                }
                out.extend_from_slice(&cand.to_le_bytes());
            }
        }
        out.extend_from_slice(&self.certificate.denominator_exponent.to_le_bytes());
        out.extend_from_slice(&(self.certificate.tie_rule.len() as u32).to_le_bytes());
        out.extend_from_slice(self.certificate.tie_rule.as_bytes());
        out.extend_from_slice(&(self.certificate.admissible_rule.len() as u32).to_le_bytes());
        out.extend_from_slice(self.certificate.admissible_rule.as_bytes());
        out.extend_from_slice(&self.header.receipt_digest);
        out
    }

    /// Cryptographically verify canonical little-endian receipt bytes produced
    /// by [`Self::to_canonical_le_bytes`] with zero heap allocations.
    ///
    /// Checks magic, schema/theorem versions, sequence-index alignment, rule
    /// tokens, exact framing with no trailing bytes, recomputed
    /// `prefix_root_digest`, recomputed `certificate_payload_digest`, and
    /// outer `receipt_digest`, returning the verified 32-byte `receipt_digest`.
    ///
    /// # Errors
    /// [`CbcCertError::ReceiptIntegrityMismatch`],
    /// [`CbcCertError::MalformedPrefix`], or [`CbcCertError::UnknownRule`].
    pub fn verify_canonical_le_bytes(bytes: &[u8]) -> Result<[u8; 32], CbcCertError> {
        let mut cursor = 0_usize;
        let read_exact = |cur: &mut usize, n: usize, field: &'static str| -> Result<&[u8], CbcCertError> {
            let end = cur.checked_add(n).ok_or(CbcCertError::ReceiptIntegrityMismatch { field })?;
            let slice = bytes
                .get(*cur..end)
                .ok_or(CbcCertError::ReceiptIntegrityMismatch { field })?;
            *cur = end;
            Ok(slice)
        };
        let read_u32 = |cur: &mut usize, field: &'static str| -> Result<u32, CbcCertError> {
            let s = read_exact(cur, 4, field)?;
            Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
        };
        let read_hash = |cur: &mut usize, field: &'static str| -> Result<[u8; 32], CbcCertError> {
            let s = read_exact(cur, 32, field)?;
            let mut arr = [0_u8; 32];
            arr.copy_from_slice(s);
            Ok(arr)
        };

        if read_exact(&mut cursor, 8, "receipt.magic")? != b"FSCBCRT\0" {
            return Err(CbcCertError::ReceiptIntegrityMismatch {
                field: "receipt.magic",
            });
        }
        let certified_schema_version = read_u32(&mut cursor, "certified_schema_version")?;
        let certificate_schema_version = read_u32(&mut cursor, "certificate_schema_version")?;
        let executor_schema_version = read_u32(&mut cursor, "executor_schema_version")?;
        let theorem_version = read_u32(&mut cursor, "theorem_version")?;
        if certified_schema_version != CBC_CERTIFIED_EXECUTION_SCHEMA_VERSION {
            return Err(CbcCertError::ReceiptIntegrityMismatch {
                field: "certified_schema_version",
            });
        }
        if certificate_schema_version != CBC_CERTIFICATE_SCHEMA_VERSION {
            return Err(CbcCertError::ReceiptIntegrityMismatch {
                field: "certificate_schema_version",
            });
        }
        if executor_schema_version != CBC_EXECUTOR_SCHEMA_VERSION {
            return Err(CbcCertError::ReceiptIntegrityMismatch {
                field: "executor_schema_version",
            });
        }
        if theorem_version != CBC_THEOREM_VERSION {
            return Err(CbcCertError::ReceiptIntegrityMismatch {
                field: "theorem_version",
            });
        }
        let sequence_index = read_u32(&mut cursor, "sequence_index")?;
        let parent_receipt_digest = read_hash(&mut cursor, "parent_receipt_digest")?;
        let prefix_root_digest = read_hash(&mut cursor, "prefix_root_digest")?;
        let schedule_digest = read_hash(&mut cursor, "schedule_digest")?;
        let certified_admission_digest = read_hash(&mut cursor, "certified_admission_digest")?;
        let certificate_payload_digest = read_hash(&mut cursor, "certificate_payload_digest")?;

        let point_count = read_u32(&mut cursor, "certificate.point_count")?;
        let prefix_len = read_u32(&mut cursor, "certificate.prefix_len")?;
        if prefix_len < 2 {
            return Err(CbcCertError::MalformedPrefix);
        }
        if sequence_index != prefix_len - 2 {
            return Err(CbcCertError::ReceiptIntegrityMismatch {
                field: "sequence_index",
            });
        }
        let prefix_bytes_len = usize::try_from(prefix_len)
            .ok()
            .and_then(|n| n.checked_mul(4))
            .ok_or(CbcCertError::ReceiptIntegrityMismatch {
                field: "certificate.prefix",
            })?;
        let prefix_bytes = read_exact(&mut cursor, prefix_bytes_len, "certificate.prefix")?;

        let mut prefix_root_h = sha256_domain_start(b"org.frankensim.fs-rand.cbc-prefix-root.v1");
        prefix_root_h.update(&point_count.to_le_bytes());
        prefix_root_h.update(&u64::from(prefix_len - 1).to_le_bytes());
        prefix_root_h.update(&prefix_bytes[..prefix_bytes_len - 4]);
        if prefix_root_h.finalize() != prefix_root_digest {
            return Err(CbcCertError::ReceiptIntegrityMismatch {
                field: "prefix_root_digest",
            });
        }

        let mut payload_h =
            sha256_domain_start(b"org.frankensim.fs-rand.cbc-prefix-certificate.v2");
        payload_h.update(&CBC_CERTIFICATE_SCHEMA_VERSION.to_le_bytes());
        payload_h.update(&point_count.to_le_bytes());
        payload_h.update(&u64::from(prefix_len).to_le_bytes());
        payload_h.update(prefix_bytes);

        let score_len = read_u32(&mut cursor, "certificate.winning_score_len")?;
        let score_bytes_len = usize::try_from(score_len)
            .ok()
            .and_then(|n| n.checked_mul(4))
            .ok_or(CbcCertError::ReceiptIntegrityMismatch {
                field: "certificate.winning_score_limbs",
            })?;
        let score_bytes =
            read_exact(&mut cursor, score_bytes_len, "certificate.winning_score_limbs")?;
        payload_h.update(&u64::from(score_len).to_le_bytes());
        payload_h.update(score_bytes);

        let tie_len = read_u32(&mut cursor, "certificate.tie_class_len")?;
        let tie_bytes_len = usize::try_from(tie_len)
            .ok()
            .and_then(|n| n.checked_mul(4))
            .ok_or(CbcCertError::ReceiptIntegrityMismatch {
                field: "certificate.tie_class",
            })?;
        let tie_bytes = read_exact(&mut cursor, tie_bytes_len, "certificate.tie_class")?;
        payload_h.update(&u64::from(tie_len).to_le_bytes());
        payload_h.update(tie_bytes);

        let runner_tag = read_exact(&mut cursor, 1, "certificate.runner_up_tag")?[0];
        match runner_tag {
            0 => payload_h.update(&[0]),
            1 => {
                payload_h.update(&[1]);
                let r_len = read_u32(&mut cursor, "certificate.runner_up_len")?;
                let r_bytes_len = usize::try_from(r_len)
                    .ok()
                    .and_then(|n| n.checked_mul(4))
                    .ok_or(CbcCertError::ReceiptIntegrityMismatch {
                        field: "certificate.runner_up_limbs",
                    })?;
                let r_bytes =
                    read_exact(&mut cursor, r_bytes_len, "certificate.runner_up_limbs")?;
                let r_cand = read_exact(&mut cursor, 4, "certificate.runner_up_candidate")?;
                payload_h.update(&u64::from(r_len).to_le_bytes());
                payload_h.update(r_bytes);
                payload_h.update(r_cand);
            }
            _ => {
                return Err(CbcCertError::ReceiptIntegrityMismatch {
                    field: "certificate.runner_up_tag",
                });
            }
        }

        let denom_exp = read_exact(&mut cursor, 4, "certificate.denominator_exponent")?;
        payload_h.update(denom_exp);

        let tie_rule_len = read_u32(&mut cursor, "certificate.tie_rule_len")?;
        let tie_rule_bytes = read_exact(
            &mut cursor,
            usize::try_from(tie_rule_len).map_err(|_| CbcCertError::UnknownRule)?,
            "certificate.tie_rule",
        )?;
        if tie_rule_bytes != TIE_RULE_LOWEST_CANDIDATE.as_bytes() {
            return Err(CbcCertError::UnknownRule);
        }
        payload_h.update(&tie_rule_len.to_le_bytes());
        payload_h.update(tie_rule_bytes);

        let adm_rule_len = read_u32(&mut cursor, "certificate.admissible_rule_len")?;
        let adm_rule_bytes = read_exact(
            &mut cursor,
            usize::try_from(adm_rule_len).map_err(|_| CbcCertError::UnknownRule)?,
            "certificate.admissible_rule",
        )?;
        if adm_rule_bytes != ADMISSIBLE_RULE_UNITS.as_bytes() {
            return Err(CbcCertError::UnknownRule);
        }
        payload_h.update(&adm_rule_len.to_le_bytes());
        payload_h.update(adm_rule_bytes);

        if payload_h.finalize() != certificate_payload_digest {
            return Err(CbcCertError::ReceiptIntegrityMismatch {
                field: "certificate_payload_digest",
            });
        }

        let receipt_digest = read_hash(&mut cursor, "receipt_digest")?;
        if cursor != bytes.len() {
            return Err(CbcCertError::ReceiptIntegrityMismatch {
                field: "receipt.trailing_bytes",
            });
        }

        let expected_digest = compute_receipt_header_digest(
            certified_schema_version,
            certificate_schema_version,
            executor_schema_version,
            theorem_version,
            sequence_index,
            &parent_receipt_digest,
            &prefix_root_digest,
            &schedule_digest,
            &certified_admission_digest,
            &certificate_payload_digest,
        );
        if receipt_digest != expected_digest {
            return Err(CbcCertError::ReceiptIntegrityMismatch {
                field: "receipt_digest",
            });
        }
        Ok(receipt_digest)
    }
}

fn compute_prefix_root_digest(point_count: u32, scan_prefix: &[u32]) -> [u8; 32] {
    let mut h = sha256_domain_start(b"org.frankensim.fs-rand.cbc-prefix-root.v1");
    h.update(&point_count.to_le_bytes());
    h.update(&(scan_prefix.len() as u64).to_le_bytes());
    for &component in scan_prefix {
        h.update(&component.to_le_bytes());
    }
    h.finalize()
}

/// Zero-allocation canonical SHA-256 digest of a [`CbcPrefixCertificate`].
#[must_use]
pub fn compute_certificate_payload_digest(cert: &CbcPrefixCertificate) -> [u8; 32] {
    let mut h = sha256_domain_start(b"org.frankensim.fs-rand.cbc-prefix-certificate.v2");
    h.update(&CBC_CERTIFICATE_SCHEMA_VERSION.to_le_bytes());
    h.update(&cert.point_count.to_le_bytes());
    h.update(&(cert.prefix.len() as u64).to_le_bytes());
    for &w in &cert.prefix {
        h.update(&w.to_le_bytes());
    }
    h.update(&(cert.winning_score_limbs.len() as u64).to_le_bytes());
    for &w in &cert.winning_score_limbs {
        h.update(&w.to_le_bytes());
    }
    h.update(&(cert.tie_class.len() as u64).to_le_bytes());
    for &w in &cert.tie_class {
        h.update(&w.to_le_bytes());
    }
    match &cert.runner_up {
        None => h.update(&[0]),
        Some((limbs, cand)) => {
            h.update(&[1]);
            h.update(&(limbs.len() as u64).to_le_bytes());
            for &w in limbs {
                h.update(&w.to_le_bytes());
            }
            h.update(&cand.to_le_bytes());
        }
    }
    h.update(&cert.denominator_exponent.to_le_bytes());
    h.update(&(cert.tie_rule.len() as u32).to_le_bytes());
    h.update(cert.tie_rule.as_bytes());
    h.update(&(cert.admissible_rule.len() as u32).to_le_bytes());
    h.update(cert.admissible_rule.as_bytes());
    h.finalize()
}

#[allow(clippy::too_many_arguments)]
fn compute_receipt_header_digest(
    certified_schema_version: u32,
    certificate_schema_version: u32,
    executor_schema_version: u32,
    theorem_version: u32,
    sequence_index: u32,
    parent_receipt_digest: &[u8; 32],
    prefix_root_digest: &[u8; 32],
    schedule_digest: &[u8; 32],
    certified_admission_digest: &[u8; 32],
    certificate_payload_digest: &[u8; 32],
) -> [u8; 32] {
    let mut h = sha256_domain_start(b"org.frankensim.fs-rand.cbc-certificate-receipt.v1");
    h.update(&certified_schema_version.to_le_bytes());
    h.update(&certificate_schema_version.to_le_bytes());
    h.update(&executor_schema_version.to_le_bytes());
    h.update(&theorem_version.to_le_bytes());
    h.update(&sequence_index.to_le_bytes());
    h.update(parent_receipt_digest);
    h.update(prefix_root_digest);
    h.update(schedule_digest);
    h.update(certified_admission_digest);
    h.update(certificate_payload_digest);
    h.finalize()
}

fn seal_receipt_header(
    admission: &CbcCertifiedAdmission,
    sequence_index: u32,
    parent_receipt_digest: [u8; 32],
    certificate: &CbcPrefixCertificate,
) -> CbcCertificateReceiptHeader {
    let scan_prefix = if certificate.prefix.is_empty() {
        &[][..]
    } else {
        &certificate.prefix[..certificate.prefix.len() - 1]
    };
    let prefix_root_digest = compute_prefix_root_digest(certificate.point_count, scan_prefix);
    let certificate_payload_digest = compute_certificate_payload_digest(certificate);
    let sched_digest = admission.schedule_digest();
    let cert_adm_digest = admission.certified_admission_digest();
    let receipt_digest = compute_receipt_header_digest(
        CBC_CERTIFIED_EXECUTION_SCHEMA_VERSION,
        CBC_CERTIFICATE_SCHEMA_VERSION,
        CBC_EXECUTOR_SCHEMA_VERSION,
        CBC_THEOREM_VERSION,
        sequence_index,
        &parent_receipt_digest,
        &prefix_root_digest,
        &sched_digest,
        &cert_adm_digest,
        &certificate_payload_digest,
    );
    CbcCertificateReceiptHeader {
        certified_schema_version: CBC_CERTIFIED_EXECUTION_SCHEMA_VERSION,
        certificate_schema_version: CBC_CERTIFICATE_SCHEMA_VERSION,
        executor_schema_version: CBC_EXECUTOR_SCHEMA_VERSION,
        theorem_version: CBC_THEOREM_VERSION,
        sequence_index,
        parent_receipt_digest,
        prefix_root_digest,
        schedule_digest: sched_digest,
        certified_admission_digest: cert_adm_digest,
        certificate_payload_digest,
        receipt_digest,
    }
}

fn try_clone_prefix_certificate(
    cert: &CbcPrefixCertificate,
) -> Result<CbcPrefixCertificate, CbcCertifiedExecError> {
    let mut prefix = Vec::new();
    prefix
        .try_reserve_exact(cert.prefix.len())
        .map_err(|_| CbcCertifiedExecError::ReceiptStorageDenied {
            requested: cert.prefix.len(),
            admitted: cert.prefix.len(),
        })?;
    prefix.extend_from_slice(&cert.prefix);

    let mut winning_score_limbs = Vec::new();
    winning_score_limbs
        .try_reserve_exact(cert.winning_score_limbs.len())
        .map_err(|_| CbcCertifiedExecError::ReceiptStorageDenied {
            requested: cert.winning_score_limbs.len(),
            admitted: cert.winning_score_limbs.len(),
        })?;
    winning_score_limbs.extend_from_slice(&cert.winning_score_limbs);

    let mut tie_class = Vec::new();
    tie_class
        .try_reserve_exact(cert.tie_class.len())
        .map_err(|_| CbcCertifiedExecError::ReceiptStorageDenied {
            requested: cert.tie_class.len(),
            admitted: cert.tie_class.len(),
        })?;
    tie_class.extend_from_slice(&cert.tie_class);

    let runner_up = match &cert.runner_up {
        None => None,
        Some((limbs, cand)) => {
            let mut r_limbs = Vec::new();
            r_limbs.try_reserve_exact(limbs.len()).map_err(|_| {
                CbcCertifiedExecError::ReceiptStorageDenied {
                    requested: limbs.len(),
                    admitted: limbs.len(),
                }
            })?;
            r_limbs.extend_from_slice(limbs);
            Some((r_limbs, *cand))
        }
    };

    Ok(CbcPrefixCertificate {
        point_count: cert.point_count,
        prefix,
        winning_score_limbs,
        tie_class,
        runner_up,
        denominator_exponent: cert.denominator_exponent,
        tie_rule: cert.tie_rule,
        admissible_rule: cert.admissible_rule,
    })
}

/// Typed refusal from [`CbcCertifiedExecutor`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CbcCertifiedExecError {
    /// Certified admission receipt is stale or forged.
    AdmissionAuthorityMismatch,
    /// Underlying transactional executor error.
    Exec(CbcExecError),
    /// Certificate or first-component theorem verification failed.
    Cert(CbcCertError),
    /// Canonical state resume/serialization failure.
    State(CbcStateError),
    /// Fallible pre-reservation of receipt storage was denied by the allocator.
    ReceiptStorageDenied {
        /// Requested elements.
        requested: usize,
        /// Admitted upper bound.
        admitted: usize,
    },
    /// Receipt publication work would exceed the admitted certified schedule.
    ReceiptScheduleOverrun {
        /// Proposed cumulative receipt work units.
        spent: u128,
        /// Admitted receipt publication ceiling.
        admitted: u128,
    },
}

impl From<CbcExecError> for CbcCertifiedExecError {
    fn from(error: CbcExecError) -> Self {
        Self::Exec(error)
    }
}

impl From<CbcCertError> for CbcCertifiedExecError {
    fn from(error: CbcCertError) -> Self {
        Self::Cert(error)
    }
}

impl From<CbcStateError> for CbcCertifiedExecError {
    fn from(error: CbcStateError) -> Self {
        Self::State(error)
    }
}

/// Immutable `.20.10` certificate/checker contribution published by
/// [`CbcCertifiedExecutor::certificate_contribution`].
///
/// This contribution cannot mint terminal E2E or DSR authority.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CbcCertificateContribution {
    /// Admitted problem `(n, dimension)`.
    pub problem: CbcProblem,
    /// Certified-execution schema version.
    pub certified_schema_version: u32,
    /// Per-prefix certificate schema version.
    pub certificate_schema_version: u32,
    /// Metered checker schema version.
    pub checker_schema_version: u32,
    /// Exact CBC theorem semantics version.
    pub theorem_version: u32,
    /// First-component theorem version.
    pub first_component_theorem_version: u32,
    /// Domain-separated SHA-256 digest of the sealed execution schedule.
    pub schedule_digest: [u8; 32],
    /// Domain-separated SHA-256 digest of the underlying base admission.
    pub base_admission_digest: [u8; 32],
    /// Domain-separated SHA-256 digest of the certified admission receipt.
    pub certified_admission_digest: [u8; 32],
    /// Domain-separated SHA-256 digest of the first-component theorem receipt.
    pub first_component_receipt_digest: [u8; 32],
    /// Rolling SHA-256 chain root of all published certificate receipts.
    pub certificate_chain_root: [u8; 32],
    /// Domain-separated SHA-256 digest of the committed generator prefix `(n, z)`.
    pub generator_digest: [u8; 32],
    /// Executor construction + certificate bookkeeping work debited so far.
    pub executor_work_spent: u128,
    /// Authenticated receipt publication work debited so far.
    pub receipt_work_spent: u128,
    /// Combined certified work debited so far.
    pub total_work_spent: u128,
    /// Admitted total certified work budget.
    pub admitted_total_work_units: u128,
    /// Number of atomically published certificate receipts.
    pub published_certificate_count: usize,
    /// Whether the certified construction is complete.
    pub is_complete: bool,
    /// Explicit honesty flag: checker shares crate arithmetic primitives.
    pub shares_crate_arithmetic_primitives: bool,
    /// Explicit no-claim policy statement.
    pub no_claim_boundary: &'static str,
    /// Domain-separated SHA-256 digest authenticating every field above.
    pub contribution_digest: [u8; 32],
}

/// Separately admitted certified CBC executor with atomic per-prefix receipt
/// publication, zero post-construction receipt-header growth, and strict
/// cancellation/allowance/resume/fork invariants (bead `6ys.20.9`).
pub struct CbcCertifiedExecutor {
    admission: CbcCertifiedAdmission,
    first_component: CbcFirstComponentTheoremReceipt,
    inner: CbcExecutor,
    receipt_headers: Vec<CbcCertificateReceiptHeader>,
    receipt_work_spent: u128,
}

impl CbcCertifiedExecutor {
    /// Construct a new separately admitted certified executor.
    ///
    /// Pre-reserves every executor buffer AND the full receipt-header array
    /// fallibly before any work executes.
    ///
    /// # Errors
    /// [`CbcCertifiedExecError::AdmissionAuthorityMismatch`],
    /// [`CbcCertifiedExecError::ReceiptStorageDenied`], or inner executor
    /// storage/authority refusal.
    pub fn new(admission: CbcCertifiedAdmission) -> Result<Self, CbcCertifiedExecError> {
        if !admission.has_current_authority() {
            return Err(CbcCertifiedExecError::AdmissionAuthorityMismatch);
        }
        let n = admission.problem().point_count();
        let scanned_prefixes = admission.problem().dimension().saturating_sub(1);
        let first_component = verify_first_component_theorem(n, 1)?;

        let mut receipt_headers = Vec::new();
        receipt_headers.try_reserve_exact(scanned_prefixes).map_err(|_| {
            CbcCertifiedExecError::ReceiptStorageDenied {
                requested: scanned_prefixes,
                admitted: scanned_prefixes,
            }
        })?;

        let mut inner = CbcExecutor::new(admission.base_admission())?;
        inner.enable_certificates()?;
        Ok(Self {
            admission,
            first_component,
            inner,
            receipt_headers,
            receipt_work_spent: 0,
        })
    }

    /// Resume a certified executor from a verified canonical [`CbcState`] via
    /// [`CbcContinuationAuthority`], enforcing single-use continuation tokens,
    /// non-reissuable budget accounting, and inductive prefix-chain linkage
    /// across every already-published certificate receipt header before
    /// continuing.
    ///
    /// # Errors
    /// Authority mismatch, state verification/token error, receipt storage
    /// denial, or certificate-chain integrity mismatch.
    pub fn resume_from_state(
        admission: CbcCertifiedAdmission,
        state: CbcState,
        authority: &mut CbcContinuationAuthority,
        policy: CbcCrossIsaPolicy,
        deep_audit: bool,
        poll: &mut dyn CbcPoll,
    ) -> Result<(Self, CbcLineageReceipt), CbcCertifiedExecError> {
        if !admission.has_current_authority() {
            return Err(CbcCertifiedExecError::AdmissionAuthorityMismatch);
        }
        if state.mode != CbcExecutionMode::Certified || !state.certifying {
            return Err(CbcCertifiedExecError::AdmissionAuthorityMismatch);
        }
        let n = admission.problem().point_count();
        let scanned_prefixes = admission.problem().dimension().saturating_sub(1);
        let first_component = verify_first_component_theorem(n, 1)?;

        let mut receipt_headers = Vec::new();
        receipt_headers.try_reserve_exact(scanned_prefixes).map_err(|_| {
            CbcCertifiedExecError::ReceiptStorageDenied {
                requested: scanned_prefixes,
                admitted: scanned_prefixes,
            }
        })?;

        let base = admission.base_admission();
        let (inner, _verified_state, lineage_receipt) =
            authority.resume_from_state(state, &base, policy, deep_audit, poll)?;
        if inner.certificates().len() > scanned_prefixes {
            return Err(CbcCertifiedExecError::Cert(
                CbcCertError::AdmissionEnvelopeExceeded {
                    storage_class: "certificate chain records",
                    required: u128::try_from(inner.certificates().len())
                        .map_err(|_| CbcCertError::AdmissionMismatch)?,
                    admitted: u128::try_from(scanned_prefixes)
                        .map_err(|_| CbcCertError::AdmissionMismatch)?,
                },
            ));
        }
        let mut parent = first_component.receipt_digest;
        let mut linked_prefix = Vec::new();
        linked_prefix
            .try_reserve_exact(inner.certificates().len() + 1)
            .map_err(|_| CbcCertifiedExecError::ReceiptStorageDenied {
                requested: inner.certificates().len() + 1,
                admitted: scanned_prefixes + 1,
            })?;
        linked_prefix.push(first_component.chosen_component);
        for (idx, cert) in inner.certificates().iter().enumerate() {
            if cert.prefix.len() != idx + 2 || cert.prefix[..idx + 1] != linked_prefix[..] {
                return Err(CbcCertifiedExecError::Cert(
                    CbcCertError::ChainLinkMismatch {
                        index: idx,
                        detail: "resumed state certificate broke inductive prefix linkage",
                    },
                ));
            }
            let seq = u32::try_from(idx).map_err(|_| CbcCertError::MalformedPrefix)?;
            let header = seal_receipt_header(&admission, seq, parent, cert);
            parent = header.receipt_digest;
            receipt_headers.push(header);
            linked_prefix.push(cert.chosen());
        }
        let receipt_work_spent = (receipt_headers.len() as u128)
            .checked_mul(CBC_RECEIPT_PUBLICATION_WORK_UNITS)
            .ok_or(CbcCertifiedExecError::ReceiptScheduleOverrun {
                spent: u128::MAX,
                admitted: admission.estimate().receipt_publication_work_units(),
            })?;
        if receipt_work_spent > admission.estimate().receipt_publication_work_units() {
            return Err(CbcCertifiedExecError::ReceiptScheduleOverrun {
                spent: receipt_work_spent,
                admitted: admission.estimate().receipt_publication_work_units(),
            });
        }
        Ok((
            Self {
                admission,
                first_component,
                inner,
                receipt_headers,
                receipt_work_spent,
            },
            lineage_receipt,
        ))
    }

    /// Pause this certified executor into a canonical, authenticated
    /// [`CbcState`] via [`CbcContinuationAuthority`] for durable storage,
    /// resume, migration, or budget-partitioned forking.
    ///
    /// # Errors
    /// Propagates [`CbcStateError`].
    pub fn pause_state(
        &self,
        authority: &mut CbcContinuationAuthority,
        lineage_id: Option<[u8; 32]>,
        poll: &mut dyn CbcPoll,
    ) -> Result<(CbcState, CbcLineageReceipt), CbcCertifiedExecError> {
        let base = self.admission.base_admission();
        let paused = authority.pause_executor(&self.inner, &base, lineage_id, poll)?;
        Ok(paused)
    }

    /// Execute tiles until completion, cancellation, allowance shortfall, or
    /// exhaustion under the strict transactional atomic-publication protocol.
    ///
    /// Every certificate emission preflights BOTH the inner certificate
    /// emission units AND [`CBC_RECEIPT_PUBLICATION_WORK_UNITS`] before any
    /// allocation or mutation; inner certificate insertion and authenticated
    /// receipt sealing commit atomically in lockstep.
    ///
    /// # Errors
    /// [`CbcCertifiedExecError::Exec`] on terminal completion/poison/storage/
    /// schedule refusal or [`CbcCertifiedExecError::ReceiptScheduleOverrun`].
    pub fn run_with_receipt(
        &mut self,
        poll: &mut dyn CbcPoll,
        tile: CbcTileShape,
        allowance: u128,
    ) -> Result<(CbcRunStatus, CbcRunReceipt), CbcCertifiedExecError> {
        if let Some(reason) = self.inner.poison_reason() {
            return Err(CbcCertifiedExecError::Exec(CbcExecError::Poisoned {
                reason,
            }));
        }
        if self.inner.is_complete() {
            return Err(CbcCertifiedExecError::Exec(CbcExecError::AlreadyComplete));
        }

        let root_before = self.inner.state_root();
        let total_used_before = self.total_work_spent();
        self.inner.reset_run_transitions();
        let mut extra_transitions: u64 = 0;

        // Entry poll (panic-contained); cancellation precedes zero-allowance exhaustion.
        let cancelled_at_entry = match poll_contained(poll) {
            Ok(CbcControl::Cancel) => true,
            Ok(CbcControl::Continue) => false,
            Err(reason) => {
                self.inner.mark_poisoned(reason);
                return Err(CbcCertifiedExecError::Exec(CbcExecError::Poisoned {
                    reason,
                }));
            }
        };
        let mut polls = 1_u32;
        let mut max_poll_spacing = 0_u64;
        let mut remaining = allowance;
        if cancelled_at_entry || remaining == 0 {
            let receipt = CbcRunReceipt {
                protocol_version: RUN_PROTOCOL_VERSION,
                executor_schema_version: CBC_EXECUTOR_SCHEMA_VERSION,
                allowance_requested: allowance,
                allowance_used: 0,
                allowance_remaining: remaining,
                committed_transitions: 0,
                last_boundary: Some(CbcBoundary::Entry),
                polls,
                max_poll_spacing: 0,
                finalized: true,
                state_root_before: root_before,
                state_root_after: self.inner.state_root(),
            };
            let status = if cancelled_at_entry {
                CbcRunStatus::Cancelled(CbcBoundary::Entry)
            } else {
                CbcRunStatus::AllowanceExhausted(CbcBoundary::Entry)
            };
            return Ok((status, receipt));
        }

        let mut transitions_at_last_poll = 0_u64;
        let max_receipt_work = self.admission.estimate().receipt_publication_work_units();
        let scanned_prefixes = self.admission.problem().dimension().saturating_sub(1);

        let status = loop {
            // Preflight receipt schedule headroom whenever another certificate
            // remains to be published, so even a mid-tile finish_scan cannot
            // encounter receipt overrun after an inner certificate is pushed.
            if self.receipt_headers.len() < scanned_prefixes {
                let proposed_receipt = self
                    .receipt_work_spent
                    .checked_add(CBC_RECEIPT_PUBLICATION_WORK_UNITS)
                    .ok_or(CbcCertifiedExecError::ReceiptScheduleOverrun {
                        spent: u128::MAX,
                        admitted: max_receipt_work,
                    })?;
                if proposed_receipt > max_receipt_work {
                    return Err(CbcCertifiedExecError::ReceiptScheduleOverrun {
                        spent: proposed_receipt,
                        admitted: max_receipt_work,
                    });
                }
            }

            let certs_before = self.inner.certificates().len();
            let boundary = match self.inner.step_tile_contained(
                tile,
                &mut remaining,
                CBC_RECEIPT_PUBLICATION_WORK_UNITS,
            ) {
                Ok(boundary) => boundary,
                Err(CbcExecError::AllowanceShort { minimum, boundary }) => {
                    break CbcRunStatus::NeedAllowance(boundary, minimum);
                }
                Err(err) => return Err(CbcCertifiedExecError::Exec(err)),
            };

            // If finish_scan atomically emitted a certificate, seal its header
            // with ZERO allocation and debit the reserved receipt units now.
            let certs_after = self.inner.certificates().len();
            if certs_after > certs_before {
                debug_assert_eq!(certs_after, certs_before + 1);
                debug_assert_eq!(self.receipt_headers.len(), certs_before);
                let new_receipt_work = self
                    .receipt_work_spent
                    .checked_add(CBC_RECEIPT_PUBLICATION_WORK_UNITS)
                    .ok_or(CbcCertifiedExecError::ReceiptScheduleOverrun {
                        spent: u128::MAX,
                        admitted: max_receipt_work,
                    })?;
                if new_receipt_work > max_receipt_work {
                    return Err(CbcCertifiedExecError::ReceiptScheduleOverrun {
                        spent: new_receipt_work,
                        admitted: max_receipt_work,
                    });
                }
                remaining = remaining
                    .checked_sub(CBC_RECEIPT_PUBLICATION_WORK_UNITS)
                    .expect("finish_scan reserved CBC_RECEIPT_PUBLICATION_WORK_UNITS");
                let parent = self
                    .receipt_headers
                    .last()
                    .map_or(self.first_component.receipt_digest, |h| h.receipt_digest);
                let seq = u32::try_from(certs_before)
                    .expect("admitted certificate index fits u32");
                let cert = &self.inner.certificates()[certs_before];
                let header = seal_receipt_header(&self.admission, seq, parent, cert);
                debug_assert!(self.receipt_headers.len() < self.receipt_headers.capacity());
                self.receipt_headers.push(header);
                self.receipt_work_spent = new_receipt_work;
                extra_transitions = extra_transitions.saturating_add(1);
            }

            let cur_transitions = self
                .inner
                .run_transitions_count()
                .saturating_add(extra_transitions);
            max_poll_spacing =
                max_poll_spacing.max(cur_transitions.saturating_sub(transitions_at_last_poll));
            transitions_at_last_poll = cur_transitions;

            if self.inner.is_complete() {
                break CbcRunStatus::Completed;
            }
            if let Some(reason) = self.inner.poison_reason() {
                return Err(CbcCertifiedExecError::Exec(CbcExecError::Poisoned {
                    reason,
                }));
            }
            let cancelled = match poll_contained(poll) {
                Ok(CbcControl::Cancel) => true,
                Ok(CbcControl::Continue) => false,
                Err(reason) => {
                    self.inner.mark_poisoned(reason);
                    return Err(CbcCertifiedExecError::Exec(CbcExecError::Poisoned {
                        reason,
                    }));
                }
            };
            polls = polls.saturating_add(1);
            if cancelled {
                break CbcRunStatus::Cancelled(boundary);
            }
            if remaining == 0 {
                break CbcRunStatus::AllowanceExhausted(boundary);
            }
        };

        let total_transitions = self
            .inner
            .run_transitions_count()
            .saturating_add(extra_transitions);
        let receipt = CbcRunReceipt {
            protocol_version: RUN_PROTOCOL_VERSION,
            executor_schema_version: CBC_EXECUTOR_SCHEMA_VERSION,
            allowance_requested: allowance,
            allowance_used: self.total_work_spent() - total_used_before,
            allowance_remaining: remaining,
            committed_transitions: total_transitions,
            last_boundary: match &status {
                CbcRunStatus::Completed => None,
                CbcRunStatus::Cancelled(b)
                | CbcRunStatus::AllowanceExhausted(b)
                | CbcRunStatus::NeedAllowance(b, _) => Some(*b),
            },
            polls,
            max_poll_spacing,
            finalized: true,
            state_root_before: root_before,
            state_root_after: self.inner.state_root(),
        };
        Ok((status, receipt))
    }

    /// Convenience wrapper over [`Self::run_with_receipt`].
    ///
    /// # Errors
    /// As [`Self::run_with_receipt`].
    pub fn run(
        &mut self,
        poll: &mut dyn CbcPoll,
        tile: CbcTileShape,
        allowance: u128,
    ) -> Result<CbcRunStatus, CbcCertifiedExecError> {
        self.run_with_receipt(poll, tile, allowance)
            .map(|(status, _)| status)
    }

    /// Certified admission receipt governing this executor.
    #[must_use]
    pub const fn admission(&self) -> CbcCertifiedAdmission {
        self.admission
    }

    /// Verified first-component unit-residue theorem receipt (`z[0] == 1`).
    #[must_use]
    pub const fn first_component_receipt(&self) -> CbcFirstComponentTheoremReceipt {
        self.first_component
    }

    /// Currently committed generator prefix `z`.
    #[must_use]
    pub fn prefix(&self) -> &[u32] {
        self.inner.prefix()
    }

    /// Published authenticated receipt headers (strictly synchronized with
    /// [`Self::certificates`]).
    #[must_use]
    pub fn published_receipt_headers(&self) -> &[CbcCertificateReceiptHeader] {
        &self.receipt_headers
    }

    /// Published per-prefix certificates (strictly synchronized with
    /// [`Self::published_receipt_headers`]).
    #[must_use]
    pub fn certificates(&self) -> &[CbcPrefixCertificate] {
        self.inner.certificates()
    }

    /// Rolling SHA-256 chain root across `first_component` and every published
    /// receipt header.
    #[must_use]
    pub fn certificate_chain_root(&self) -> [u8; 32] {
        self.receipt_headers
            .last()
            .map_or(self.first_component.receipt_digest, |h| h.receipt_digest)
    }

    /// Executor work units spent so far (construction + certificate bookkeeping).
    #[must_use]
    pub const fn executor_work_spent(&self) -> u128 {
        self.inner.work_spent()
    }

    /// Authenticated receipt publication work units spent so far.
    #[must_use]
    pub const fn receipt_work_spent(&self) -> u128 {
        self.receipt_work_spent
    }

    /// Combined total certified work units spent so far.
    #[must_use]
    pub const fn total_work_spent(&self) -> u128 {
        self.inner.work_spent() + self.receipt_work_spent
    }

    /// Whether certified construction is complete.
    #[must_use]
    pub const fn is_complete(&self) -> bool {
        self.inner.is_complete()
    }

    /// Whether the executor entered terminal poison after a contained fault.
    #[must_use]
    pub const fn is_poisoned(&self) -> bool {
        self.inner.is_poisoned()
    }

    /// Fallibly materialize one published [`CbcCertificateReceipt`] by index.
    ///
    /// # Errors
    /// [`CbcCertifiedExecError::ReceiptStorageDenied`] on allocation denial or
    /// [`CbcCertifiedExecError::Cert`] if index is out of range.
    pub fn published_receipt(
        &self,
        index: usize,
    ) -> Result<CbcCertificateReceipt, CbcCertifiedExecError> {
        let header = *self
            .receipt_headers
            .get(index)
            .ok_or(CbcCertError::MalformedPrefix)?;
        let cert = self
            .inner
            .certificates()
            .get(index)
            .ok_or(CbcCertError::MalformedPrefix)?;
        Ok(CbcCertificateReceipt {
            header,
            certificate: try_clone_prefix_certificate(cert)?,
        })
    }

    /// Consume a completed certified executor and move out the final [`Lattice`],
    /// [`CbcFirstComponentTheoremReceipt`], and authenticated [`CbcCertificateReceipt`]
    /// chain without cloning any certificate payload vectors.
    ///
    /// # Errors
    /// [`CbcCertifiedExecError::ReceiptStorageDenied`] on outer vector
    /// reservation denial or [`CbcCertifiedExecError::Cert`] if incomplete.
    pub fn into_certified_result(
        self,
    ) -> Result<
        (
            Lattice,
            CbcFirstComponentTheoremReceipt,
            Vec<CbcCertificateReceipt>,
        ),
        CbcCertifiedExecError,
    > {
        if let Some(reason) = self.inner.poison_reason() {
            return Err(CbcCertifiedExecError::Exec(CbcExecError::Poisoned {
                reason,
            }));
        }
        let Some((lattice, certs)) = self.inner.into_lattice_and_certificates() else {
            return Err(CbcCertifiedExecError::Cert(CbcCertError::MalformedPrefix));
        };
        if certs.len() != self.receipt_headers.len() {
            return Err(CbcCertifiedExecError::Cert(
                CbcCertError::ChainLinkMismatch {
                    index: certs.len().min(self.receipt_headers.len()),
                    detail: "receipt header count disagreed with emitted certificate count",
                },
            ));
        }
        let mut receipts = Vec::new();
        receipts.try_reserve_exact(certs.len()).map_err(|_| {
            CbcCertifiedExecError::ReceiptStorageDenied {
                requested: certs.len(),
                admitted: certs.len(),
            }
        })?;
        for (header, certificate) in self.receipt_headers.into_iter().zip(certs) {
            receipts.push(CbcCertificateReceipt {
                header,
                certificate,
            });
        }
        Ok((lattice, self.first_component, receipts))
    }

    /// Publish the immutable `.20.10` certificate contribution summarizing this
    /// certified executor's identity, chain root, exact debits, and no-claim
    /// boundary.
    #[must_use]
    pub fn certificate_contribution(&self) -> CbcCertificateContribution {
        let problem = self.admission.problem();
        let sched = self.admission.schedule_digest();
        let base_adm = self.admission.base_admission_digest();
        let cert_adm = self.admission.certified_admission_digest();
        let first_digest = self.first_component.receipt_digest;
        let chain_root = self.certificate_chain_root();
        let gen_digest = generator_digest(problem.point_count(), self.inner.prefix());
        let exec_work = self.executor_work_spent();
        let rcpt_work = self.receipt_work_spent();
        let total_work = self.total_work_spent();
        let admitted_total = self.admission.estimate().total_work_units();
        let published = self.receipt_headers.len();
        let complete = self.is_complete();

        let mut h = sha256_domain_start(b"org.frankensim.fs-rand.cbc-certificate-contribution.v1");
        h.update(&problem.point_count().to_le_bytes());
        h.update(&(problem.dimension() as u64).to_le_bytes());
        h.update(&CBC_CERTIFIED_EXECUTION_SCHEMA_VERSION.to_le_bytes());
        h.update(&CBC_CERTIFICATE_SCHEMA_VERSION.to_le_bytes());
        h.update(&CBC_CHECKER_SCHEMA_VERSION.to_le_bytes());
        h.update(&CBC_THEOREM_VERSION.to_le_bytes());
        h.update(&CBC_FIRST_COMPONENT_THEOREM_VERSION.to_le_bytes());
        h.update(&sched);
        h.update(&base_adm);
        h.update(&cert_adm);
        h.update(&first_digest);
        h.update(&chain_root);
        h.update(&gen_digest);
        h.update(&exec_work.to_le_bytes());
        h.update(&rcpt_work.to_le_bytes());
        h.update(&total_work.to_le_bytes());
        h.update(&admitted_total.to_le_bytes());
        h.update(&(published as u64).to_le_bytes());
        h.update(&[u8::from(complete)]);
        h.update(&[1_u8]); // shares_crate_arithmetic_primitives == true
        let contribution_digest = h.finalize();

        CbcCertificateContribution {
            problem,
            certified_schema_version: CBC_CERTIFIED_EXECUTION_SCHEMA_VERSION,
            certificate_schema_version: CBC_CERTIFICATE_SCHEMA_VERSION,
            checker_schema_version: CBC_CHECKER_SCHEMA_VERSION,
            theorem_version: CBC_THEOREM_VERSION,
            first_component_theorem_version: CBC_FIRST_COMPONENT_THEOREM_VERSION,
            schedule_digest: sched,
            base_admission_digest: base_adm,
            certified_admission_digest: cert_adm,
            first_component_receipt_digest: first_digest,
            certificate_chain_root: chain_root,
            generator_digest: gen_digest,
            executor_work_spent: exec_work,
            receipt_work_spent: rcpt_work,
            total_work_spent: total_work,
            admitted_total_work_units: admitted_total,
            published_certificate_count: published,
            is_complete: complete,
            shares_crate_arithmetic_primitives: true,
            no_claim_boundary: CBC_CERTIFICATE_NO_CLAIM_POLICY,
            contribution_digest,
        }
    }
}

// ============================================================================
// Linked Prefix-Chain Validation (No Disconnected History Claims)
// ============================================================================

/// Strength of authority established by a certificate-chain verification run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CbcChainAuthority {
    /// Checked declared-candidate score equality and chain linkage only; does
    /// NOT prove global minimality over unscored candidates.
    ConsistencyOnly,
    /// Exhaustively rescanned every unit modulo `n` at every linked prefix from
    /// the theorem-fixed `z[0] == 1` through the tip of the chain.
    FullMinimalityExhaustive,
}

/// Deterministic report returned by [`verify_certificate_chain_admitted`] and
/// [`audit_certificate_chain_admitted`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CbcChainVerificationReport {
    /// Authority level proven (`ConsistencyOnly` vs `FullMinimalityExhaustive`).
    pub authority: CbcChainAuthority,
    /// Verified lattice point count `n`.
    pub point_count: u32,
    /// Verified complete linked generator prefix `[1, z_1, ..., z_k]`.
    pub verified_prefix: Vec<u32>,
    /// Whether `verified_prefix.len() == admission.problem().dimension()`.
    pub is_complete_lattice_chain: bool,
    /// Terminal digest of the verified chain (`first_component.receipt_digest`
    /// for `dim == 1`, else the final certificate's `receipt_digest`).
    pub chain_root_digest: [u8; 32],
    /// Honest declaration that crate arithmetic primitives were shared.
    pub shares_crate_arithmetic_primitives: bool,
    /// Explicit no-claim statement.
    pub no_claim_boundary: &'static str,
}

/// Verify an inductively linked chain of authenticated certificate receipts
/// rooted at `first_component` (`z[0] == 1`) under compact consistency mode.
///
/// Rejects arbitrary or disconnected prefixes, stale/foreign schedule or
/// admission digests, tampered receipt digests, or broken parent links.
///
/// # Errors
/// First [`CbcCertError`] violated anywhere in the chain.
pub fn verify_certificate_chain_admitted(
    admission: CbcCertifiedAdmission,
    first_component: &CbcFirstComponentTheoremReceipt,
    receipts: &[CbcCertificateReceipt],
) -> Result<CbcChainVerificationReport, CbcCertError> {
    verify_chain_inner(
        admission,
        first_component,
        receipts,
        CbcChainAuthority::ConsistencyOnly,
    )
}

/// Exhaustively audit an inductively linked chain of authenticated certificate
/// receipts rooted at `first_component` (`z[0] == 1`), proving global
/// minimality of every prefix selection in canonical CBC history.
///
/// # Errors
/// First [`CbcCertError`] violated anywhere in the chain.
pub fn audit_certificate_chain_admitted(
    admission: CbcCertifiedAdmission,
    first_component: &CbcFirstComponentTheoremReceipt,
    receipts: &[CbcCertificateReceipt],
) -> Result<CbcChainVerificationReport, CbcCertError> {
    verify_chain_inner(
        admission,
        first_component,
        receipts,
        CbcChainAuthority::FullMinimalityExhaustive,
    )
}

fn verify_chain_inner(
    admission: CbcCertifiedAdmission,
    first_component: &CbcFirstComponentTheoremReceipt,
    receipts: &[CbcCertificateReceipt],
    authority: CbcChainAuthority,
) -> Result<CbcChainVerificationReport, CbcCertError> {
    if !admission.has_current_authority() {
        return Err(CbcCertError::AdmissionMismatch);
    }
    let n = admission.problem().point_count();
    let max_certs = admission.problem().dimension().saturating_sub(1);
    if first_component.point_count != n {
        return Err(CbcCertError::AdmissionMismatch);
    }
    first_component.verify_integrity()?;
    if receipts.len() > max_certs {
        return Err(CbcCertError::AdmissionEnvelopeExceeded {
            storage_class: "certificate chain records",
            required: u128::try_from(receipts.len()).map_err(|_| CbcCertError::AdmissionMismatch)?,
            admitted: u128::try_from(max_certs).map_err(|_| CbcCertError::AdmissionMismatch)?,
        });
    }

    let mut expected_parent = first_component.receipt_digest;
    let mut verified_prefix = Vec::new();
    verified_prefix
        .try_reserve_exact(receipts.len() + 1)
        .map_err(|_| CbcCertError::AdmissionMismatch)?;
    verified_prefix.push(first_component.chosen_component);

    for (idx, receipt) in receipts.iter().enumerate() {
        receipt.verify_receipt_integrity()?;
        if receipt.header.sequence_index as usize != idx {
            return Err(CbcCertError::ChainLinkMismatch {
                index: idx,
                detail: "certificate sequence_index out of order",
            });
        }
        if receipt.header.schedule_digest != admission.schedule_digest() {
            return Err(CbcCertError::ReceiptIntegrityMismatch {
                field: "schedule_digest",
            });
        }
        if receipt.header.certified_admission_digest != admission.certified_admission_digest() {
            return Err(CbcCertError::ReceiptIntegrityMismatch {
                field: "certified_admission_digest",
            });
        }
        if receipt.header.parent_receipt_digest != expected_parent {
            return Err(CbcCertError::ChainLinkMismatch {
                index: idx,
                detail: "parent_receipt_digest broke chain continuity",
            });
        }
        if receipt.certificate.prefix.len() != idx + 2 {
            return Err(CbcCertError::ChainLinkMismatch {
                index: idx,
                detail: "certificate prefix length disagreed with chain index",
            });
        }
        if receipt.certificate.prefix[..idx + 1] != verified_prefix[..] {
            return Err(CbcCertError::ChainLinkMismatch {
                index: idx,
                detail: "certificate prefix root is disconnected from canonical prior history",
            });
        }
        match authority {
            CbcChainAuthority::ConsistencyOnly => {
                verify_consistency_admitted(admission.base_admission(), &receipt.certificate)?;
            }
            CbcChainAuthority::FullMinimalityExhaustive => {
                audit_minimality_admitted(admission.base_admission(), &receipt.certificate)?;
            }
        }
        verified_prefix.push(receipt.certificate.chosen());
        expected_parent = receipt.header.receipt_digest;
    }

    Ok(CbcChainVerificationReport {
        authority,
        point_count: n,
        is_complete_lattice_chain: verified_prefix.len() == admission.problem().dimension(),
        verified_prefix,
        chain_root_digest: expected_parent,
        shares_crate_arithmetic_primitives: true,
        no_claim_boundary: CBC_CERTIFICATE_NO_CLAIM_POLICY,
    })
}

// ============================================================================
// Metered, Resumable, Cancellable, Forkable Checker Authority (Comment #1995)
// ============================================================================

/// Verification mode admitted for a metered [`CbcCheckerRunner`] invocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CbcCheckerMode {
    /// Recompute declared tie-class and runner-up scores only (`O(n * |claims|)`).
    Consistency,
    /// Exhaustively scan every unit modulo `n` (`O(n * phi(n))`).
    FullMinimality,
}

/// Explicit work and logical-memory budget for one certificate checker run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CbcCheckerBudget {
    max_work_units: u128,
    max_memory_bytes: u128,
}

impl CbcCheckerBudget {
    /// Explicit unbounded checker budget for tests and controlled callers.
    pub const UNBOUNDED: Self = Self {
        max_work_units: u128::MAX,
        max_memory_bytes: u128::MAX,
    };

    /// Construct a checker budget with explicit work and logical-memory limits.
    #[must_use]
    pub const fn new(max_work_units: u128, max_memory_bytes: u128) -> Self {
        Self {
            max_work_units,
            max_memory_bytes,
        }
    }

    /// Maximum checker work units.
    #[must_use]
    pub const fn max_work_units(self) -> u128 {
        self.max_work_units
    }

    /// Maximum checker logical-memory bytes.
    #[must_use]
    pub const fn max_memory_bytes(self) -> u128 {
        self.max_memory_bytes
    }
}

/// Closed-form, allocation-free resource estimate for one metered certificate
/// checker invocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CbcCheckerEstimate {
    checker_schema_version: u32,
    mode: CbcCheckerMode,
    product_build_visits: u128,
    gcd_checks: u128,
    scored_candidates: u128,
    score_visits: u128,
    product_visit_units: u128,
    score_visit_units: u128,
    work_units: u128,
    memory_bytes: u128,
    product_capacity_limbs: u128,
    score_capacity_limbs: u128,
    admissible_candidates: u128,
}

impl CbcCheckerEstimate {
    /// Checker schema version.
    #[must_use]
    pub const fn checker_schema_version(self) -> u32 {
        self.checker_schema_version
    }

    /// Admitted checker mode.
    #[must_use]
    pub const fn mode(self) -> CbcCheckerMode {
        self.mode
    }

    /// Number of product-reconstruction point visits `(prefix_len - 1) * n`.
    #[must_use]
    pub const fn product_build_visits(self) -> u128 {
        self.product_build_visits
    }

    /// Number of candidate GCD checks (`0` in consistency mode, `n - 1` in
    /// full minimality mode).
    #[must_use]
    pub const fn gcd_checks(self) -> u128 {
        self.gcd_checks
    }

    /// Number of candidates scored (`|tie_class| + has_runner_up` in
    /// consistency mode, `phi(n)` in full minimality mode).
    #[must_use]
    pub const fn scored_candidates(self) -> u128 {
        self.scored_candidates
    }

    /// Total candidate-point visits (`scored_candidates * n`).
    #[must_use]
    pub const fn score_visits(self) -> u128 {
        self.score_visits
    }

    /// Exact total work units required to verify a valid certificate in this mode.
    #[must_use]
    pub const fn work_units(self) -> u128 {
        self.work_units
    }

    /// Modeled logical-memory bytes retained by [`CbcCheckerRunner`] and its
    /// output [`CbcCheckerReceipt`].
    #[must_use]
    pub const fn memory_bytes(self) -> u128 {
        self.memory_bytes
    }

    /// Product limb capacity reserved per lattice point.
    #[must_use]
    pub const fn product_capacity_limbs(self) -> u128 {
        self.product_capacity_limbs
    }

    /// Score limb capacity reserved for score accumulators.
    #[must_use]
    pub const fn score_capacity_limbs(self) -> u128 {
        self.score_capacity_limbs
    }
}

/// Typed, allocation-free refusal from [`CbcCheckerAdmission::admit`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CbcCheckerAdmissionError {
    /// Underlying certified admission is stale or disagrees with `certificate`.
    AdmissionMismatch,
    /// Certificate input shape exceeds the certified admission envelope or is
    /// structurally too short.
    EnvelopeExceeded(CbcCertError),
    /// Checker estimate arithmetic overflowed `u128`.
    EstimateOverflow {
        /// Overflowing bound label.
        quantity: &'static str,
    },
    /// Required checker storage exceeded target address/vector bounds.
    TargetCapacityExceeded {
        /// Quantity label.
        quantity: &'static str,
        /// Required elements or bytes.
        required: u128,
        /// Target upper bound.
        limit: u128,
    },
    /// Required checker work exceeded `CbcCheckerBudget::max_work_units`.
    WorkBudgetExceeded {
        /// Required checker work units.
        required: u128,
        /// Caller-supplied ceiling.
        available: u128,
    },
    /// Required checker logical memory exceeded `CbcCheckerBudget::max_memory_bytes`.
    MemoryBudgetExceeded {
        /// Required checker logical bytes.
        required: u128,
        /// Caller-supplied ceiling.
        available: u128,
    },
}

/// Sealed capability authorizing one metered [`CbcCheckerRunner`] invocation
/// for a specific certificate payload, mode, and budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CbcCheckerAdmission {
    certified_admission: CbcCertifiedAdmission,
    certificate_digest: [u8; 32],
    mode: CbcCheckerMode,
    budget: CbcCheckerBudget,
    estimate: CbcCheckerEstimate,
    checker_admission_digest: [u8; 32],
}

impl CbcCheckerAdmission {
    /// Compute the allocation-free checker estimate for `(certified_admission,
    /// certificate, mode)`.
    ///
    /// # Errors
    /// [`CbcCheckerAdmissionError::AdmissionMismatch`],
    /// [`CbcCheckerAdmissionError::EnvelopeExceeded`],
    /// [`CbcCheckerAdmissionError::EstimateOverflow`], or
    /// [`CbcCheckerAdmissionError::TargetCapacityExceeded`].
    #[must_use = "the checked checker estimate feeds budget admission"]
    pub fn estimate_for(
        certified_admission: CbcCertifiedAdmission,
        certificate: &CbcPrefixCertificate,
        mode: CbcCheckerMode,
    ) -> Result<CbcCheckerEstimate, CbcCheckerAdmissionError> {
        if !certified_admission.has_current_authority() {
            return Err(CbcCheckerAdmissionError::AdmissionMismatch);
        }
        validate_admission(&certified_admission.base_admission(), certificate)
            .map_err(CbcCheckerAdmissionError::EnvelopeExceeded)?;
        if certificate.prefix.len() < 2 {
            return Err(CbcCheckerAdmissionError::EnvelopeExceeded(
                CbcCertError::MalformedPrefix,
            ));
        }

        let base_est = certified_admission.base_admission().estimate();
        let sched = certified_admission.base_admission().execution_schedule();
        let n = u128::from(certificate.point_count);
        let scan_prefix_len = u128::try_from(certificate.prefix.len() - 1).map_err(|_| {
            CbcCheckerAdmissionError::EstimateOverflow {
                quantity: "checker scan prefix len",
            }
        })?;
        let product_build_visits = scan_prefix_len.checked_mul(n).ok_or(
            CbcCheckerAdmissionError::EstimateOverflow {
                quantity: "checker product build visits",
            },
        )?;
        let admissible_candidates = base_est.admissible_candidates_per_prefix();
        let (gcd_checks, scored_candidates) = match mode {
            CbcCheckerMode::Consistency => {
                let tie_len = u128::try_from(certificate.tie_class.len()).map_err(|_| {
                    CbcCheckerAdmissionError::EstimateOverflow {
                        quantity: "checker tie class len",
                    }
                })?;
                let runner = u128::from(certificate.runner_up.is_some());
                (
                    0_u128,
                    tie_len.checked_add(runner).ok_or(
                        CbcCheckerAdmissionError::EstimateOverflow {
                            quantity: "checker consistency candidate count",
                        },
                    )?,
                )
            }
            CbcCheckerMode::FullMinimality => (
                u128::from(certificate.point_count - 1),
                admissible_candidates,
            ),
        };
        let score_visits = scored_candidates.checked_mul(n).ok_or(
            CbcCheckerAdmissionError::EstimateOverflow {
                quantity: "checker score visits",
            },
        )?;
        let product_visit_units = sched.product_update_visit_units();
        let score_visit_units = sched.candidate_visit_units();

        let work_units = CHECKER_STRUCTURAL_UNITS
            .checked_add(
                product_build_visits
                    .checked_mul(product_visit_units)
                    .ok_or(CbcCheckerAdmissionError::EstimateOverflow {
                        quantity: "checker product build work",
                    })?,
            )
            .and_then(|w| {
                gcd_checks
                    .checked_mul(CHECKER_GCD_UNITS)
                    .and_then(|g| w.checked_add(g))
            })
            .and_then(|w| {
                score_visits
                    .checked_mul(score_visit_units)
                    .and_then(|s| w.checked_add(s))
            })
            .and_then(|w| w.checked_add(CHECKER_FINALIZE_UNITS))
            .ok_or(CbcCheckerAdmissionError::EstimateOverflow {
                quantity: "checker total work",
            })?;

        let product_capacity_limbs = base_est.product_capacity_limbs();
        let score_capacity_limbs = base_est.score_capacity_limbs();
        let runner_inline = u128::try_from(core::mem::size_of::<CbcCheckerRunner>()).map_err(
            |_| CbcCheckerAdmissionError::EstimateOverflow {
                quantity: "checker runner inline bytes",
            },
        )?;
        let receipt_bytes = u128::try_from(core::mem::size_of::<CbcCheckerReceipt>()).map_err(
            |_| CbcCheckerAdmissionError::EstimateOverflow {
                quantity: "checker receipt bytes",
            },
        )?;
        let exact_nat_size = u128::try_from(core::mem::size_of::<ExactNat>()).map_err(|_| {
            CbcCheckerAdmissionError::EstimateOverflow {
                quantity: "checker ExactNat size",
            }
        })?;
        let product_owner_bytes =
            n.checked_mul(exact_nat_size)
                .ok_or(CbcCheckerAdmissionError::EstimateOverflow {
                    quantity: "checker product owner bytes",
                })?;
        let product_payload_bytes = n
            .checked_mul(product_capacity_limbs)
            .and_then(|l| l.checked_mul(4))
            .ok_or(CbcCheckerAdmissionError::EstimateOverflow {
                quantity: "checker product payload bytes",
            })?;
        let scratch_bytes = product_capacity_limbs.checked_mul(4).ok_or(
            CbcCheckerAdmissionError::EstimateOverflow {
                quantity: "checker scratch bytes",
            },
        )?;
        let score_buffers_bytes = score_capacity_limbs
            .checked_mul(4)
            .and_then(|b| b.checked_mul(3))
            .ok_or(CbcCheckerAdmissionError::EstimateOverflow {
                quantity: "checker score buffer bytes",
            })?;
        let true_ties_bytes = match mode {
            CbcCheckerMode::Consistency => 0,
            CbcCheckerMode::FullMinimality => admissible_candidates.checked_mul(4).ok_or(
                CbcCheckerAdmissionError::EstimateOverflow {
                    quantity: "checker true_ties bytes",
                },
            )?,
        };
        let cert_words = u128::try_from(certificate.prefix.len())
            .ok()
            .and_then(|w| w.checked_add(u128::try_from(certificate.winning_score_limbs.len()).ok()?))
            .and_then(|w| w.checked_add(u128::try_from(certificate.tie_class.len()).ok()?))
            .and_then(|w| {
                let r_len = certificate.runner_up.as_ref().map_or(0, |(l, _)| l.len());
                w.checked_add(u128::try_from(r_len).ok()?)
            })
            .ok_or(CbcCheckerAdmissionError::EstimateOverflow {
                quantity: "checker retained certificate words",
            })?;
        let cert_copy_bytes = cert_words.checked_mul(4).ok_or(
            CbcCheckerAdmissionError::EstimateOverflow {
                quantity: "checker retained certificate bytes",
            },
        )?;
        let vec_byte_limit = u128::try_from(isize::MAX).map_err(|_| {
            CbcCheckerAdmissionError::EstimateOverflow {
                quantity: "target isize conversion",
            }
        })?;
        if product_owner_bytes > vec_byte_limit {
            return Err(CbcCheckerAdmissionError::TargetCapacityExceeded {
                quantity: "checker product owner-array bytes",
                required: product_owner_bytes,
                limit: vec_byte_limit,
            });
        }
        if true_ties_bytes > vec_byte_limit {
            return Err(CbcCheckerAdmissionError::TargetCapacityExceeded {
                quantity: "checker true_ties bytes",
                required: true_ties_bytes,
                limit: vec_byte_limit,
            });
        }
        let memory_bytes = runner_inline
            .checked_add(cert_copy_bytes)
            .and_then(|b| b.checked_add(product_owner_bytes))
            .and_then(|b| b.checked_add(product_payload_bytes))
            .and_then(|b| b.checked_add(scratch_bytes))
            .and_then(|b| b.checked_add(score_buffers_bytes))
            .and_then(|b| b.checked_add(true_ties_bytes))
            .and_then(|b| b.checked_add(receipt_bytes))
            .ok_or(CbcCheckerAdmissionError::EstimateOverflow {
                quantity: "checker total logical memory",
            })?;

        let usize_limit = u128::try_from(usize::MAX).map_err(|_| {
            CbcCheckerAdmissionError::EstimateOverflow {
                quantity: "target usize conversion",
            }
        })?;
        if let Some(addr_space) = usize_limit.checked_add(1) {
            if memory_bytes > addr_space {
                return Err(CbcCheckerAdmissionError::TargetCapacityExceeded {
                    quantity: "checker logical-state address-space bytes",
                    required: memory_bytes,
                    limit: addr_space,
                });
            }
        }

        Ok(CbcCheckerEstimate {
            checker_schema_version: CBC_CHECKER_SCHEMA_VERSION,
            mode,
            product_build_visits,
            gcd_checks,
            scored_candidates,
            score_visits,
            product_visit_units,
            score_visit_units,
            work_units,
            memory_bytes,
            product_capacity_limbs,
            score_capacity_limbs,
            admissible_candidates,
        })
    }

    /// Admit one metered certificate checker invocation under `budget` without
    /// allocating.
    ///
    /// # Errors
    /// Refuses authority/shape/overflow/target errors before checking work and
    /// logical-memory ceilings.
    #[must_use = "a refused checker admission must not execute"]
    pub fn admit(
        certified_admission: CbcCertifiedAdmission,
        certificate: &CbcPrefixCertificate,
        mode: CbcCheckerMode,
        budget: CbcCheckerBudget,
    ) -> Result<Self, CbcCheckerAdmissionError> {
        let estimate = Self::estimate_for(certified_admission, certificate, mode)?;
        if estimate.work_units > budget.max_work_units {
            return Err(CbcCheckerAdmissionError::WorkBudgetExceeded {
                required: estimate.work_units,
                available: budget.max_work_units,
            });
        }
        if estimate.memory_bytes > budget.max_memory_bytes {
            return Err(CbcCheckerAdmissionError::MemoryBudgetExceeded {
                required: estimate.memory_bytes,
                available: budget.max_memory_bytes,
            });
        }
        let cert_digest = compute_certificate_payload_digest(certificate);
        let adm_digest = compute_checker_admission_digest(
            &certified_admission,
            &cert_digest,
            mode,
            &budget,
            &estimate,
        );
        Ok(Self {
            certified_admission,
            certificate_digest: cert_digest,
            mode,
            budget,
            estimate,
            checker_admission_digest: adm_digest,
        })
    }

    /// Revalidate current authority and sealed digest.
    #[must_use]
    pub fn has_current_authority(&self) -> bool {
        if !self.certified_admission.has_current_authority()
            || self.estimate.checker_schema_version != CBC_CHECKER_SCHEMA_VERSION
        {
            return false;
        }
        let expected = compute_checker_admission_digest(
            &self.certified_admission,
            &self.certificate_digest,
            self.mode,
            &self.budget,
            &self.estimate,
        );
        self.checker_admission_digest == expected
    }

    /// Bound certified admission.
    #[must_use]
    pub const fn certified_admission(self) -> CbcCertifiedAdmission {
        self.certified_admission
    }

    /// Digest of the exact certificate payload bound to this admission.
    #[must_use]
    pub const fn certificate_digest(self) -> [u8; 32] {
        self.certificate_digest
    }

    /// Admitted checker mode.
    #[must_use]
    pub const fn mode(self) -> CbcCheckerMode {
        self.mode
    }

    /// Caller-supplied checker budget.
    #[must_use]
    pub const fn budget(self) -> CbcCheckerBudget {
        self.budget
    }

    /// Closed-form checker resource estimate.
    #[must_use]
    pub const fn estimate(self) -> CbcCheckerEstimate {
        self.estimate
    }

    /// Domain-separated SHA-256 digest of this checker admission receipt.
    #[must_use]
    pub const fn checker_admission_digest(self) -> [u8; 32] {
        self.checker_admission_digest
    }
}

fn compute_checker_admission_digest(
    certified_admission: &CbcCertifiedAdmission,
    cert_digest: &[u8; 32],
    mode: CbcCheckerMode,
    budget: &CbcCheckerBudget,
    estimate: &CbcCheckerEstimate,
) -> [u8; 32] {
    let mut h = sha256_domain_start(b"org.frankensim.fs-rand.cbc-checker-admission.v1");
    h.update(&estimate.checker_schema_version.to_le_bytes());
    h.update(&CBC_CERTIFICATE_SCHEMA_VERSION.to_le_bytes());
    h.update(&CBC_THEOREM_VERSION.to_le_bytes());
    h.update(&[match mode {
        CbcCheckerMode::Consistency => 1,
        CbcCheckerMode::FullMinimality => 2,
    }]);
    h.update(&certified_admission.certified_admission_digest());
    h.update(cert_digest);
    h.update(&budget.max_work_units.to_le_bytes());
    h.update(&budget.max_memory_bytes.to_le_bytes());
    h.update(&estimate.product_build_visits.to_le_bytes());
    h.update(&estimate.gcd_checks.to_le_bytes());
    h.update(&estimate.scored_candidates.to_le_bytes());
    h.update(&estimate.score_visits.to_le_bytes());
    h.update(&estimate.work_units.to_le_bytes());
    h.update(&estimate.memory_bytes.to_le_bytes());
    h.finalize()
}

/// Reason a metered checker run returned non-authoritative `Unknown` without
/// claiming pass or fail.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CbcCheckerUnknownReason {
    /// Cancellation was observed at entry or a tile boundary.
    Cancelled,
    /// Per-call allowance reached zero at a boundary before completion.
    AllowanceExhausted,
    /// Next atomic checker step requires more allowance than remained.
    NeedAllowance {
        /// Exact minimum allowance needed for the next atomic step.
        minimum: u128,
    },
}

/// Outcome recorded in a [`CbcCheckerReceipt`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CbcCheckerOutcome {
    /// Certificate passed all checks admitted by `mode`.
    Verified,
    /// Certificate failed deterministically with the named [`CbcCertError`].
    Rejected(CbcCertError),
    /// Check did not complete; no authoritative pass/fail claim is minted.
    Unknown(CbcCheckerUnknownReason),
}

/// Deterministic, self-authenticating receipt emitted by [`CbcCheckerRunner`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CbcCheckerReceipt {
    /// Checker schema version.
    pub checker_schema_version: u32,
    /// Certificate schema version.
    pub certificate_schema_version: u32,
    /// Exact CBC theorem semantics version.
    pub theorem_version: u32,
    /// Checker mode (`Consistency` vs `FullMinimality`).
    pub mode: CbcCheckerMode,
    /// Honest arithmetic-oracle disclosure: always `true` because the crate
    /// checker shares `ExactNat`/kernel/residue/GCD primitives.
    pub shares_crate_arithmetic_primitives: bool,
    /// Bound certified admission digest.
    pub certified_admission_digest: [u8; 32],
    /// Bound checker admission digest.
    pub checker_admission_digest: [u8; 32],
    /// Bound certificate payload digest.
    pub certificate_digest: [u8; 32],
    /// Declared checker work budget ceiling.
    pub declared_work_limit: u128,
    /// Declared checker memory budget ceiling.
    pub declared_memory_limit: u128,
    /// Total checker work units debited monotonically up to this receipt.
    pub work_spent: u128,
    /// Work units debited in this call.
    pub call_work_used: u128,
    /// Remaining per-call allowance at return.
    pub call_allowance_remaining: u128,
    /// Outcome (`Verified`, `Rejected(err)`, or resumable `Unknown(reason)`).
    pub outcome: CbcCheckerOutcome,
    /// Explicit no-claim statement.
    pub no_claim_boundary: &'static str,
    /// Domain-separated SHA-256 digest binding every field above.
    pub receipt_digest: [u8; 32],
}

impl CbcCheckerReceipt {
    /// Canonical little-endian bytes of this checker receipt for G5 freezing
    /// and replay comparison.
    #[must_use]
    pub fn to_canonical_le_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"FSCBCHK\0");
        out.extend_from_slice(&self.checker_schema_version.to_le_bytes());
        out.extend_from_slice(&self.certificate_schema_version.to_le_bytes());
        out.extend_from_slice(&self.theorem_version.to_le_bytes());
        out.push(match self.mode {
            CbcCheckerMode::Consistency => 1,
            CbcCheckerMode::FullMinimality => 2,
        });
        out.push(u8::from(self.shares_crate_arithmetic_primitives));
        out.extend_from_slice(&self.certified_admission_digest);
        out.extend_from_slice(&self.checker_admission_digest);
        out.extend_from_slice(&self.certificate_digest);
        out.extend_from_slice(&self.declared_work_limit.to_le_bytes());
        out.extend_from_slice(&self.declared_memory_limit.to_le_bytes());
        out.extend_from_slice(&self.work_spent.to_le_bytes());
        out.extend_from_slice(&self.call_work_used.to_le_bytes());
        out.extend_from_slice(&self.call_allowance_remaining.to_le_bytes());
        encode_checker_outcome_into(&self.outcome, &mut out);
        out.extend_from_slice(&self.receipt_digest);
        out
    }

    /// Reverify this checker receipt's `receipt_digest` and schema versions.
    ///
    /// # Errors
    /// [`CbcCertError::ReceiptIntegrityMismatch`] if any field was altered.
    pub fn verify_integrity(&self) -> Result<(), CbcCertError> {
        if self.checker_schema_version != CBC_CHECKER_SCHEMA_VERSION
            || self.certificate_schema_version != CBC_CERTIFICATE_SCHEMA_VERSION
            || self.theorem_version != CBC_THEOREM_VERSION
            || !self.shares_crate_arithmetic_primitives
        {
            return Err(CbcCertError::ReceiptIntegrityMismatch {
                field: "checker_receipt.version_or_oracle_disclosure",
            });
        }
        let expected = compute_checker_receipt_digest(
            self.mode,
            &self.certified_admission_digest,
            &self.checker_admission_digest,
            &self.certificate_digest,
            self.declared_work_limit,
            self.declared_memory_limit,
            self.work_spent,
            self.call_work_used,
            self.call_allowance_remaining,
            &self.outcome,
        );
        if self.receipt_digest != expected {
            return Err(CbcCertError::ReceiptIntegrityMismatch {
                field: "checker_receipt.receipt_digest",
            });
        }
        Ok(())
    }

    /// Cryptographically verify canonical little-endian checker receipt bytes
    /// produced by [`Self::to_canonical_le_bytes`] with zero heap allocations.
    ///
    /// Checks magic, versions, mode, oracle-disclosure flag, structured
    /// outcome framing with no trailing bytes, and recomputed `receipt_digest`,
    /// returning the verified 32-byte `receipt_digest`.
    ///
    /// # Errors
    /// [`CbcCertError::ReceiptIntegrityMismatch`] if any byte, tag, length, or
    /// digest is malformed or altered.
    pub fn verify_canonical_le_bytes(bytes: &[u8]) -> Result<[u8; 32], CbcCertError> {
        let mut cursor = 0_usize;
        let read_exact = |cur: &mut usize, n: usize, field: &'static str| -> Result<&[u8], CbcCertError> {
            let end = cur.checked_add(n).ok_or(CbcCertError::ReceiptIntegrityMismatch { field })?;
            let slice = bytes
                .get(*cur..end)
                .ok_or(CbcCertError::ReceiptIntegrityMismatch { field })?;
            *cur = end;
            Ok(slice)
        };
        let read_u32 = |cur: &mut usize, field: &'static str| -> Result<u32, CbcCertError> {
            let s = read_exact(cur, 4, field)?;
            Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
        };
        let skip_len_str = |cur: &mut usize, field: &'static str| -> Result<(), CbcCertError> {
            let len = read_u32(cur, field)?;
            let len_usize = usize::try_from(len)
                .map_err(|_| CbcCertError::ReceiptIntegrityMismatch { field })?;
            let _ = read_exact(cur, len_usize, field)?;
            Ok(())
        };

        if read_exact(&mut cursor, 8, "checker_receipt.magic")? != b"FSCBCHK\0" {
            return Err(CbcCertError::ReceiptIntegrityMismatch {
                field: "checker_receipt.magic",
            });
        }
        let checker_schema_version = read_u32(&mut cursor, "checker_receipt.checker_schema")?;
        let certificate_schema_version =
            read_u32(&mut cursor, "checker_receipt.certificate_schema")?;
        let theorem_version = read_u32(&mut cursor, "checker_receipt.theorem_version")?;
        let mode_tag = read_exact(&mut cursor, 1, "checker_receipt.mode")?[0];
        let shares_primitives = read_exact(&mut cursor, 1, "checker_receipt.oracle_flag")?[0];
        if checker_schema_version != CBC_CHECKER_SCHEMA_VERSION
            || certificate_schema_version != CBC_CERTIFICATE_SCHEMA_VERSION
            || theorem_version != CBC_THEOREM_VERSION
            || !matches!(mode_tag, 1 | 2)
            || shares_primitives != 1
        {
            return Err(CbcCertError::ReceiptIntegrityMismatch {
                field: "checker_receipt.version_or_oracle_disclosure",
            });
        }
        let header_payload = read_exact(&mut cursor, 32 * 3 + 16 * 5, "checker_receipt.fields")?;
        let outcome_start = cursor;
        let outcome_tag = read_exact(&mut cursor, 1, "checker_receipt.outcome_tag")?[0];
        match outcome_tag {
            1 => {}
            2 => {
                let err_tag = read_exact(&mut cursor, 1, "checker_receipt.error_tag")?[0];
                match err_tag {
                    1 | 3 | 4 | 5 | 6 | 8 | 10 | 12 => {}
                    2 => {
                        skip_len_str(&mut cursor, "checker_receipt.error_class")?;
                        let _ = read_exact(&mut cursor, 32, "checker_receipt.error_bounds")?;
                    }
                    7 | 14 => {
                        skip_len_str(&mut cursor, "checker_receipt.error_field")?;
                    }
                    9 | 11 => {
                        let _ = read_exact(&mut cursor, 4, "checker_receipt.error_candidate")?;
                    }
                    13 => {
                        let _ = read_exact(&mut cursor, 8, "checker_receipt.error_theorem")?;
                    }
                    15 => {
                        let _ = read_exact(&mut cursor, 8, "checker_receipt.error_index")?;
                        skip_len_str(&mut cursor, "checker_receipt.error_detail")?;
                    }
                    _ => {
                        return Err(CbcCertError::ReceiptIntegrityMismatch {
                            field: "checker_receipt.error_tag",
                        });
                    }
                }
            }
            3 => {
                let reason_tag = read_exact(&mut cursor, 1, "checker_receipt.unknown_tag")?[0];
                match reason_tag {
                    1 | 2 => {}
                    3 => {
                        let _ = read_exact(&mut cursor, 16, "checker_receipt.need_allowance")?;
                    }
                    _ => {
                        return Err(CbcCertError::ReceiptIntegrityMismatch {
                            field: "checker_receipt.unknown_tag",
                        });
                    }
                }
            }
            _ => {
                return Err(CbcCertError::ReceiptIntegrityMismatch {
                    field: "checker_receipt.outcome_tag",
                });
            }
        }
        let outcome_bytes = &bytes[outcome_start..cursor];
        let digest_slice = read_exact(&mut cursor, 32, "checker_receipt.receipt_digest")?;
        if cursor != bytes.len() {
            return Err(CbcCertError::ReceiptIntegrityMismatch {
                field: "checker_receipt.trailing_bytes",
            });
        }
        let mut declared_digest = [0_u8; 32];
        declared_digest.copy_from_slice(digest_slice);

        let mut h = sha256_domain_start(b"org.frankensim.fs-rand.cbc-checker-receipt.v1");
        h.update(&CBC_CHECKER_SCHEMA_VERSION.to_le_bytes());
        h.update(&CBC_CERTIFICATE_SCHEMA_VERSION.to_le_bytes());
        h.update(&CBC_THEOREM_VERSION.to_le_bytes());
        h.update(&[mode_tag]);
        h.update(&[shares_primitives]);
        h.update(header_payload);
        h.update(outcome_bytes);
        if h.finalize() != declared_digest {
            return Err(CbcCertError::ReceiptIntegrityMismatch {
                field: "checker_receipt.receipt_digest",
            });
        }
        Ok(declared_digest)
    }
}

fn encode_checker_outcome_into(outcome: &CbcCheckerOutcome, out: &mut Vec<u8>) {
    match outcome {
        CbcCheckerOutcome::Verified => out.push(1),
        CbcCheckerOutcome::Rejected(err) => {
            out.push(2);
            encode_cert_error_into(err, out);
        }
        CbcCheckerOutcome::Unknown(reason) => {
            out.push(3);
            match reason {
                CbcCheckerUnknownReason::Cancelled => out.push(1),
                CbcCheckerUnknownReason::AllowanceExhausted => out.push(2),
                CbcCheckerUnknownReason::NeedAllowance { minimum } => {
                    out.push(3);
                    out.extend_from_slice(&minimum.to_le_bytes());
                }
            }
        }
    }
}

fn encode_cert_error_into(err: &CbcCertError, out: &mut Vec<u8>) {
    match err {
        CbcCertError::AdmissionMismatch => out.push(1),
        CbcCertError::AdmissionEnvelopeExceeded {
            storage_class,
            required,
            admitted,
        } => {
            out.push(2);
            out.extend_from_slice(&(storage_class.len() as u32).to_le_bytes());
            out.extend_from_slice(storage_class.as_bytes());
            out.extend_from_slice(&required.to_le_bytes());
            out.extend_from_slice(&admitted.to_le_bytes());
        }
        CbcCertError::MalformedPrefix => out.push(3),
        CbcCertError::InadmissiblePrefix => out.push(4),
        CbcCertError::UnknownRule => out.push(5),
        CbcCertError::DenominatorMismatch => out.push(6),
        CbcCertError::NonCanonicalScoreLimbs { field } => {
            out.push(7);
            out.extend_from_slice(&(field.len() as u32).to_le_bytes());
            out.extend_from_slice(field.as_bytes());
        }
        CbcCertError::MalformedTieClass => out.push(8),
        CbcCertError::TieClassScoreMismatch { candidate } => {
            out.push(9);
            out.extend_from_slice(&candidate.to_le_bytes());
        }
        CbcCertError::RunnerUpMismatch => out.push(10),
        CbcCertError::NotMinimal { candidate } => {
            out.push(11);
            out.extend_from_slice(&candidate.to_le_bytes());
        }
        CbcCertError::TieClassIncomplete => out.push(12),
        CbcCertError::FirstComponentTheoremViolation {
            point_count,
            declared,
        } => {
            out.push(13);
            out.extend_from_slice(&point_count.to_le_bytes());
            out.extend_from_slice(&declared.to_le_bytes());
        }
        CbcCertError::ReceiptIntegrityMismatch { field } => {
            out.push(14);
            out.extend_from_slice(&(field.len() as u32).to_le_bytes());
            out.extend_from_slice(field.as_bytes());
        }
        CbcCertError::ChainLinkMismatch { index, detail } => {
            out.push(15);
            out.extend_from_slice(&(*index as u64).to_le_bytes());
            out.extend_from_slice(&(detail.len() as u32).to_le_bytes());
            out.extend_from_slice(detail.as_bytes());
        }
    }
}

fn hash_cert_error(h: &mut Sha256, err: &CbcCertError) {
    match err {
        CbcCertError::AdmissionMismatch => h.update(&[1]),
        CbcCertError::AdmissionEnvelopeExceeded {
            storage_class,
            required,
            admitted,
        } => {
            h.update(&[2]);
            h.update(&(storage_class.len() as u32).to_le_bytes());
            h.update(storage_class.as_bytes());
            h.update(&required.to_le_bytes());
            h.update(&admitted.to_le_bytes());
        }
        CbcCertError::MalformedPrefix => h.update(&[3]),
        CbcCertError::InadmissiblePrefix => h.update(&[4]),
        CbcCertError::UnknownRule => h.update(&[5]),
        CbcCertError::DenominatorMismatch => h.update(&[6]),
        CbcCertError::NonCanonicalScoreLimbs { field } => {
            h.update(&[7]);
            h.update(&(field.len() as u32).to_le_bytes());
            h.update(field.as_bytes());
        }
        CbcCertError::MalformedTieClass => h.update(&[8]),
        CbcCertError::TieClassScoreMismatch { candidate } => {
            h.update(&[9]);
            h.update(&candidate.to_le_bytes());
        }
        CbcCertError::RunnerUpMismatch => h.update(&[10]),
        CbcCertError::NotMinimal { candidate } => {
            h.update(&[11]);
            h.update(&candidate.to_le_bytes());
        }
        CbcCertError::TieClassIncomplete => h.update(&[12]),
        CbcCertError::FirstComponentTheoremViolation {
            point_count,
            declared,
        } => {
            h.update(&[13]);
            h.update(&point_count.to_le_bytes());
            h.update(&declared.to_le_bytes());
        }
        CbcCertError::ReceiptIntegrityMismatch { field } => {
            h.update(&[14]);
            h.update(&(field.len() as u32).to_le_bytes());
            h.update(field.as_bytes());
        }
        CbcCertError::ChainLinkMismatch { index, detail } => {
            h.update(&[15]);
            h.update(&(*index as u64).to_le_bytes());
            h.update(&(detail.len() as u32).to_le_bytes());
            h.update(detail.as_bytes());
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_checker_receipt_digest(
    mode: CbcCheckerMode,
    certified_admission_digest: &[u8; 32],
    checker_admission_digest: &[u8; 32],
    certificate_digest: &[u8; 32],
    declared_work_limit: u128,
    declared_memory_limit: u128,
    work_spent: u128,
    call_work_used: u128,
    call_allowance_remaining: u128,
    outcome: &CbcCheckerOutcome,
) -> [u8; 32] {
    let mut h = sha256_domain_start(b"org.frankensim.fs-rand.cbc-checker-receipt.v1");
    h.update(&CBC_CHECKER_SCHEMA_VERSION.to_le_bytes());
    h.update(&CBC_CERTIFICATE_SCHEMA_VERSION.to_le_bytes());
    h.update(&CBC_THEOREM_VERSION.to_le_bytes());
    h.update(&[match mode {
        CbcCheckerMode::Consistency => 1,
        CbcCheckerMode::FullMinimality => 2,
    }]);
    h.update(&[1_u8]); // shares_crate_arithmetic_primitives == true
    h.update(certified_admission_digest);
    h.update(checker_admission_digest);
    h.update(certificate_digest);
    h.update(&declared_work_limit.to_le_bytes());
    h.update(&declared_memory_limit.to_le_bytes());
    h.update(&work_spent.to_le_bytes());
    h.update(&call_work_used.to_le_bytes());
    h.update(&call_allowance_remaining.to_le_bytes());
    match outcome {
        CbcCheckerOutcome::Verified => h.update(&[1]),
        CbcCheckerOutcome::Rejected(err) => {
            h.update(&[2]);
            hash_cert_error(&mut h, err);
        }
        CbcCheckerOutcome::Unknown(reason) => {
            h.update(&[3]);
            match reason {
                CbcCheckerUnknownReason::Cancelled => h.update(&[1]),
                CbcCheckerUnknownReason::AllowanceExhausted => h.update(&[2]),
                CbcCheckerUnknownReason::NeedAllowance { minimum } => {
                    h.update(&[3]);
                    h.update(&minimum.to_le_bytes());
                }
            }
        }
    }
    h.finalize()
}

/// Typed operational error from [`CbcCheckerRunner`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CbcCheckerError {
    /// Checker admission is stale, forged, or bound to a different certificate.
    AdmissionMismatch,
    /// Fallible pre-reservation of a checker buffer was denied by the allocator.
    AllocationDenied {
        /// Storage class label.
        class: &'static str,
        /// Requested element count.
        requested: usize,
    },
    /// Runner already reached a terminal (`Verified` or `Rejected`) outcome.
    AlreadyComplete,
    /// Runner entered irreversible terminal poison after a contained poll panic.
    Poisoned {
        /// Stable panic class string.
        reason: &'static str,
    },
    /// Internal debit would have exceeded the admitted checker work schedule.
    ScheduleOverrun {
        /// Proposed cumulative checker work units.
        spent: u128,
        /// Admitted checker schedule bound.
        admitted: u128,
    },
}

#[derive(Debug, Clone)]
enum CheckerPhase {
    Structural,
    BuildProducts {
        prefix_idx: usize,
        point: u32,
    },
    ScoreConsistency {
        claim_idx: usize,
        point: u32,
    },
    ScanMinimality {
        candidate: u32,
        gcd_checked: bool,
        point: u32,
    },
    Finalize,
    Done(CbcCheckerOutcome),
    Poisoned {
        reason: &'static str,
    },
}

/// Metered, fallibly preallocated, cancellable, resumable, and forkable
/// certificate checker executing under [`CbcCheckerAdmission`].
///
/// After construction succeeds, [`Self::run`] performs zero heap allocations.
pub struct CbcCheckerRunner {
    admission: CbcCheckerAdmission,
    certificate: CbcPrefixCertificate,
    product_capacity_limbs: usize,
    score_capacity_limbs: usize,
    products: Vec<ExactNat>,
    scratch: Vec<u32>,
    winning_score: ExactNat,
    current_score: ExactNat,
    best_runner_score: ExactNat,
    best_runner_candidate: Option<u32>,
    true_ties: Vec<u32>,
    phase: CheckerPhase,
    work_spent: u128,
}

impl CbcCheckerRunner {
    /// Construct a new metered checker runner, fallibly pre-reserving every
    /// buffer covered by `admission` before any verification work begins.
    ///
    /// # Errors
    /// [`CbcCheckerError::AdmissionMismatch`] if the admission is stale or
    /// bound to another certificate, or [`CbcCheckerError::AllocationDenied`]
    /// on fallible reservation failure.
    pub fn new(
        admission: CbcCheckerAdmission,
        certificate: &CbcPrefixCertificate,
    ) -> Result<Self, CbcCheckerError> {
        if !admission.has_current_authority() {
            return Err(CbcCheckerError::AdmissionMismatch);
        }
        if compute_certificate_payload_digest(certificate) != admission.certificate_digest() {
            return Err(CbcCheckerError::AdmissionMismatch);
        }
        let est = admission.estimate();
        let n = usize::try_from(certificate.point_count)
            .map_err(|_| CbcCheckerError::AdmissionMismatch)?;
        let product_capacity_limbs = usize::try_from(est.product_capacity_limbs())
            .map_err(|_| CbcCheckerError::AdmissionMismatch)?;
        let score_capacity_limbs = usize::try_from(est.score_capacity_limbs())
            .map_err(|_| CbcCheckerError::AdmissionMismatch)?;
        let phi_n = usize::try_from(est.admissible_candidates)
            .map_err(|_| CbcCheckerError::AdmissionMismatch)?;

        let cert_clone = try_clone_prefix_certificate(certificate).map_err(|_| {
            CbcCheckerError::AllocationDenied {
                class: "checker.certificate_copy",
                requested: certificate.prefix.len(),
            }
        })?;

        let mut products = Vec::new();
        products
            .try_reserve_exact(n)
            .map_err(|_| CbcCheckerError::AllocationDenied {
                class: "checker.product_owners",
                requested: n,
            })?;
        for _ in 0..n {
            let p = ExactNat::try_one_with_capacity(product_capacity_limbs).map_err(|_| {
                CbcCheckerError::AllocationDenied {
                    class: "checker.product_limbs",
                    requested: product_capacity_limbs,
                }
            })?;
            products.push(p);
        }
        let mut scratch = Vec::new();
        scratch
            .try_reserve_exact(product_capacity_limbs)
            .map_err(|_| CbcCheckerError::AllocationDenied {
                class: "checker.multiply_scratch",
                requested: product_capacity_limbs,
            })?;
        let winning_score = ExactNat::try_zero_with_capacity(score_capacity_limbs).map_err(
            |_| CbcCheckerError::AllocationDenied {
                class: "checker.winning_score",
                requested: score_capacity_limbs,
            },
        )?;
        let current_score = ExactNat::try_zero_with_capacity(score_capacity_limbs).map_err(
            |_| CbcCheckerError::AllocationDenied {
                class: "checker.current_score",
                requested: score_capacity_limbs,
            },
        )?;
        let best_runner_score = ExactNat::try_zero_with_capacity(score_capacity_limbs).map_err(
            |_| CbcCheckerError::AllocationDenied {
                class: "checker.best_runner_score",
                requested: score_capacity_limbs,
            },
        )?;
        let mut true_ties = Vec::new();
        if matches!(admission.mode(), CbcCheckerMode::FullMinimality) {
            true_ties
                .try_reserve_exact(phi_n)
                .map_err(|_| CbcCheckerError::AllocationDenied {
                    class: "checker.true_ties",
                    requested: phi_n,
                })?;
        }

        Ok(Self {
            admission,
            certificate: cert_clone,
            product_capacity_limbs,
            score_capacity_limbs,
            products,
            scratch,
            winning_score,
            current_score,
            best_runner_score,
            best_runner_candidate: None,
            true_ties,
            phase: CheckerPhase::Structural,
            work_spent: 0,
        })
    }

    /// Deterministically fork this runner at any resumable boundary using
    /// fallible reservations only. Running the fork and the original under
    /// different tile shapes or allowance splits must emit byte-identical
    /// terminal [`CbcCheckerReceipt`]s.
    ///
    /// # Errors
    /// [`CbcCheckerError::Poisoned`] or [`CbcCheckerError::AllocationDenied`].
    pub fn fork(&self) -> Result<Self, CbcCheckerError> {
        if let CheckerPhase::Poisoned { reason } = self.phase {
            return Err(CbcCheckerError::Poisoned { reason });
        }
        let cert_clone = try_clone_prefix_certificate(&self.certificate).map_err(|_| {
            CbcCheckerError::AllocationDenied {
                class: "checker.fork.certificate",
                requested: self.certificate.prefix.len(),
            }
        })?;
        let mut products = Vec::new();
        products
            .try_reserve_exact(self.products.len())
            .map_err(|_| CbcCheckerError::AllocationDenied {
                class: "checker.fork.product_owners",
                requested: self.products.len(),
            })?;
        for prod in &self.products {
            let p = ExactNat::try_from_limbs_with_capacity(
                prod.limbs(),
                self.product_capacity_limbs,
            )
            .map_err(|_| CbcCheckerError::AllocationDenied {
                class: "checker.fork.product_limbs",
                requested: self.product_capacity_limbs,
            })?;
            products.push(p);
        }
        let mut scratch = Vec::new();
        scratch
            .try_reserve_exact(self.product_capacity_limbs)
            .map_err(|_| CbcCheckerError::AllocationDenied {
                class: "checker.fork.scratch",
                requested: self.product_capacity_limbs,
            })?;
        let winning_score = ExactNat::try_from_limbs_with_capacity(
            self.winning_score.limbs(),
            self.score_capacity_limbs,
        )
        .map_err(|_| CbcCheckerError::AllocationDenied {
            class: "checker.fork.winning_score",
            requested: self.score_capacity_limbs,
        })?;
        let current_score = ExactNat::try_from_limbs_with_capacity(
            self.current_score.limbs(),
            self.score_capacity_limbs,
        )
        .map_err(|_| CbcCheckerError::AllocationDenied {
            class: "checker.fork.current_score",
            requested: self.score_capacity_limbs,
        })?;
        let best_runner_score = ExactNat::try_from_limbs_with_capacity(
            self.best_runner_score.limbs(),
            self.score_capacity_limbs,
        )
        .map_err(|_| CbcCheckerError::AllocationDenied {
            class: "checker.fork.best_runner_score",
            requested: self.score_capacity_limbs,
        })?;
        let mut true_ties = Vec::new();
        if matches!(self.admission.mode(), CbcCheckerMode::FullMinimality) {
            let cap = usize::try_from(self.admission.estimate().admissible_candidates)
                .map_err(|_| CbcCheckerError::AdmissionMismatch)?;
            true_ties
                .try_reserve_exact(cap)
                .map_err(|_| CbcCheckerError::AllocationDenied {
                    class: "checker.fork.true_ties",
                    requested: cap,
                })?;
            true_ties.extend_from_slice(&self.true_ties);
        }
        Ok(Self {
            admission: self.admission,
            certificate: cert_clone,
            product_capacity_limbs: self.product_capacity_limbs,
            score_capacity_limbs: self.score_capacity_limbs,
            products,
            scratch,
            winning_score,
            current_score,
            best_runner_score,
            best_runner_candidate: self.best_runner_candidate,
            true_ties,
            phase: self.phase.clone(),
            work_spent: self.work_spent,
        })
    }

    /// Cumulative checker work units debited so far.
    #[must_use]
    pub const fn work_spent(&self) -> u128 {
        self.work_spent
    }

    /// Whether the checker reached a terminal outcome (`Verified` or `Rejected`).
    #[must_use]
    pub const fn is_complete(&self) -> bool {
        matches!(self.phase, CheckerPhase::Done(_))
    }

    /// Whether the checker entered terminal poison after a contained poll panic.
    #[must_use]
    pub const fn is_poisoned(&self) -> bool {
        matches!(self.phase, CheckerPhase::Poisoned { .. })
    }

    /// Execute metered checker tiles up to `allowance`, returning an
    /// authenticated [`CbcCheckerReceipt`] whose outcome is `Verified`,
    /// `Rejected(err)`, or resumable non-authoritative `Unknown(reason)`.
    ///
    /// Performs zero heap allocations.
    ///
    /// # Errors
    /// [`CbcCheckerError::AlreadyComplete`], [`CbcCheckerError::Poisoned`], or
    /// [`CbcCheckerError::ScheduleOverrun`].
    pub fn run(
        &mut self,
        poll: &mut dyn CbcPoll,
        tile: CbcTileShape,
        allowance: u128,
    ) -> Result<CbcCheckerReceipt, CbcCheckerError> {
        match &self.phase {
            CheckerPhase::Poisoned { reason } => {
                return Err(CbcCheckerError::Poisoned { reason });
            }
            CheckerPhase::Done(_) => return Err(CbcCheckerError::AlreadyComplete),
            _ => {}
        }

        let work_before = self.work_spent;
        let mut remaining = allowance;

        // Entry poll (panic-contained); cancel precedes zero-allowance exhaustion.
        match poll_contained(poll) {
            Ok(CbcControl::Cancel) => {
                return Ok(self.build_receipt(
                    0,
                    remaining,
                    CbcCheckerOutcome::Unknown(CbcCheckerUnknownReason::Cancelled),
                ));
            }
            Ok(CbcControl::Continue) => {}
            Err(reason) => {
                self.phase = CheckerPhase::Poisoned { reason };
                return Err(CbcCheckerError::Poisoned { reason });
            }
        }
        if remaining == 0 {
            return Ok(self.build_receipt(
                0,
                0,
                CbcCheckerOutcome::Unknown(CbcCheckerUnknownReason::AllowanceExhausted),
            ));
        }

        let est = self.admission.estimate();
        let admitted_work = est.work_units();
        let n = self.certificate.point_count;
        let scan_prefix_len = self.certificate.prefix.len().saturating_sub(1);
        let point_block = tile.point_block();
        let candidate_block = tile.candidate_block();

        let outcome = loop {
            match self.phase.clone() {
                CheckerPhase::Structural => {
                    if let Some(short) =
                        self.try_debit(&mut remaining, admitted_work, CHECKER_STRUCTURAL_UNITS)?
                    {
                        break short;
                    }
                    match structural(&self.certificate) {
                        Err(err) => {
                            let out = CbcCheckerOutcome::Rejected(err);
                            self.phase = CheckerPhase::Done(out.clone());
                            break out;
                        }
                        Ok(_) => {
                            self.winning_score.limbs_mut().clear();
                            self.winning_score
                                .limbs_mut()
                                .extend_from_slice(&self.certificate.winning_score_limbs);
                            self.phase = CheckerPhase::BuildProducts {
                                prefix_idx: 0,
                                point: 0,
                            };
                        }
                    }
                }
                CheckerPhase::BuildProducts {
                    mut prefix_idx,
                    mut point,
                } => {
                    let mut budget_points = point_block;
                    let mut short_out = None;
                    while budget_points > 0 && prefix_idx < scan_prefix_len {
                        let component = self.certificate.prefix[prefix_idx];
                        if let Some(short) = self.try_debit(
                            &mut remaining,
                            admitted_work,
                            est.product_visit_units,
                        )? {
                            short_out = Some(short);
                            break;
                        }
                        let p_idx = usize::try_from(point)
                            .expect("admitted point index fits usize");
                        let residue = lattice_residue(p_idx, component, n);
                        let factor = exact_kernel_numerator(n, residue);
                        self.products[p_idx]
                            .mul_assign_factor_scratch(
                                factor,
                                self.product_capacity_limbs,
                                &mut self.scratch,
                            )
                            .map_err(|_| CbcCheckerError::ScheduleOverrun {
                                spent: self.work_spent,
                                admitted: admitted_work,
                            })?;
                        point += 1;
                        budget_points -= 1;
                        if point == n {
                            point = 0;
                            prefix_idx += 1;
                        }
                    }
                    if prefix_idx >= scan_prefix_len {
                        self.current_score.limbs_mut().clear();
                        self.phase = match self.admission.mode() {
                            CbcCheckerMode::Consistency => CheckerPhase::ScoreConsistency {
                                claim_idx: 0,
                                point: 0,
                            },
                            CbcCheckerMode::FullMinimality => CheckerPhase::ScanMinimality {
                                candidate: 1,
                                gcd_checked: false,
                                point: 0,
                            },
                        };
                    } else {
                        self.phase = CheckerPhase::BuildProducts { prefix_idx, point };
                    }
                    if let Some(short) = short_out {
                        break short;
                    }
                }
                CheckerPhase::ScoreConsistency {
                    mut claim_idx,
                    mut point,
                } => {
                    let tie_len = self.certificate.tie_class.len();
                    let total_claims = tie_len + usize::from(self.certificate.runner_up.is_some());
                    if claim_idx >= total_claims {
                        self.phase = CheckerPhase::Finalize;
                    } else {
                        let mut budget_points = point_block;
                        let mut short_out = None;
                        let mut rejected = None;
                        while budget_points > 0 && claim_idx < total_claims {
                            let candidate = if claim_idx < tie_len {
                                self.certificate.tie_class[claim_idx]
                            } else {
                                self.certificate
                                    .runner_up
                                    .as_ref()
                                    .expect("runner_up claim present")
                                    .1
                            };
                            if let Some(short) = self.try_debit(
                                &mut remaining,
                                admitted_work,
                                est.score_visit_units,
                            )? {
                                short_out = Some(short);
                                break;
                            }
                            let p_idx = usize::try_from(point)
                                .expect("admitted point index fits usize");
                            let residue = lattice_residue(p_idx, candidate, n);
                            let factor = exact_kernel_numerator(n, residue);
                            self.current_score
                                .add_mul_slice_factor(self.products[p_idx].limbs(), factor);
                            point += 1;
                            budget_points -= 1;
                            if point == n {
                                self.current_score.normalize();
                                if claim_idx < tie_len {
                                    if self.current_score.limbs()
                                        != self.certificate.winning_score_limbs.as_slice()
                                    {
                                        rejected = Some(CbcCertError::TieClassScoreMismatch {
                                            candidate,
                                        });
                                        break;
                                    }
                                } else {
                                    let (declared_limbs, _) = self
                                        .certificate
                                        .runner_up
                                        .as_ref()
                                        .expect("runner_up present");
                                    if self.current_score.limbs() != declared_limbs.as_slice()
                                        || self.current_score.magnitude_cmp(&self.winning_score)
                                            != core::cmp::Ordering::Greater
                                    {
                                        rejected = Some(CbcCertError::RunnerUpMismatch);
                                        break;
                                    }
                                }
                                self.current_score.limbs_mut().clear();
                                point = 0;
                                claim_idx += 1;
                            }
                        }
                        if let Some(err) = rejected {
                            let out = CbcCheckerOutcome::Rejected(err);
                            self.phase = CheckerPhase::Done(out.clone());
                            break out;
                        }
                        if claim_idx >= total_claims {
                            self.phase = CheckerPhase::Finalize;
                        } else {
                            self.phase = CheckerPhase::ScoreConsistency { claim_idx, point };
                        }
                        if let Some(short) = short_out {
                            break short;
                        }
                    }
                }
                CheckerPhase::ScanMinimality {
                    mut candidate,
                    mut gcd_checked,
                    mut point,
                } => {
                    let mut budget_points = point_block;
                    let mut budget_cands = candidate_block;
                    let mut short_out = None;
                    let mut rejected = None;
                    while candidate < n && budget_points > 0 && budget_cands > 0 {
                        if !gcd_checked {
                            if let Some(short) =
                                self.try_debit(&mut remaining, admitted_work, CHECKER_GCD_UNITS)?
                            {
                                short_out = Some(short);
                                break;
                            }
                            if gcd(candidate, n) != 1 {
                                candidate += 1;
                                budget_cands -= 1;
                                continue;
                            }
                            gcd_checked = true;
                            self.current_score.limbs_mut().clear();
                            point = 0;
                        }
                        if let Some(short) =
                            self.try_debit(&mut remaining, admitted_work, est.score_visit_units)?
                        {
                            short_out = Some(short);
                            break;
                        }
                        let p_idx =
                            usize::try_from(point).expect("admitted point index fits usize");
                        let residue = lattice_residue(p_idx, candidate, n);
                        let factor = exact_kernel_numerator(n, residue);
                        self.current_score
                            .add_mul_slice_factor(self.products[p_idx].limbs(), factor);
                        point += 1;
                        budget_points -= 1;
                        if point == n {
                            self.current_score.normalize();
                            match self.current_score.magnitude_cmp(&self.winning_score) {
                                core::cmp::Ordering::Less => {
                                    rejected = Some(CbcCertError::NotMinimal { candidate });
                                    break;
                                }
                                core::cmp::Ordering::Equal => {
                                    debug_assert!(self.true_ties.len() < self.true_ties.capacity());
                                    self.true_ties.push(candidate);
                                }
                                core::cmp::Ordering::Greater => {
                                    let replace = match self.best_runner_candidate {
                                        None => true,
                                        Some(_) => {
                                            self.current_score
                                                .magnitude_cmp(&self.best_runner_score)
                                                == core::cmp::Ordering::Less
                                        }
                                    };
                                    if replace {
                                        self.best_runner_score.limbs_mut().clear();
                                        self.best_runner_score
                                            .limbs_mut()
                                            .extend_from_slice(self.current_score.limbs());
                                        self.best_runner_candidate = Some(candidate);
                                    }
                                }
                            }
                            self.current_score.limbs_mut().clear();
                            candidate += 1;
                            gcd_checked = false;
                            point = 0;
                            budget_cands -= 1;
                        }
                    }
                    if let Some(err) = rejected {
                        let out = CbcCheckerOutcome::Rejected(err);
                        self.phase = CheckerPhase::Done(out.clone());
                        break out;
                    }
                    if candidate >= n {
                        self.phase = CheckerPhase::Finalize;
                    } else {
                        self.phase = CheckerPhase::ScanMinimality {
                            candidate,
                            gcd_checked,
                            point,
                        };
                    }
                    if let Some(short) = short_out {
                        break short;
                    }
                }
                CheckerPhase::Finalize => {
                    if let Some(short) =
                        self.try_debit(&mut remaining, admitted_work, CHECKER_FINALIZE_UNITS)?
                    {
                        break short;
                    }
                    let final_out = match self.admission.mode() {
                        CbcCheckerMode::Consistency => CbcCheckerOutcome::Verified,
                        CbcCheckerMode::FullMinimality => {
                            if self.true_ties != self.certificate.tie_class {
                                CbcCheckerOutcome::Rejected(CbcCertError::TieClassIncomplete)
                            } else {
                                match (&self.certificate.runner_up, self.best_runner_candidate) {
                                    (None, None) => CbcCheckerOutcome::Verified,
                                    (
                                        Some((declared_limbs, declared_cand)),
                                        Some(true_cand),
                                    ) if self.best_runner_score.limbs()
                                        == declared_limbs.as_slice()
                                        && *declared_cand == true_cand =>
                                    {
                                        CbcCheckerOutcome::Verified
                                    }
                                    _ => CbcCheckerOutcome::Rejected(
                                        CbcCertError::RunnerUpMismatch,
                                    ),
                                }
                            }
                        }
                    };
                    self.phase = CheckerPhase::Done(final_out.clone());
                    break final_out;
                }
                CheckerPhase::Done(out) => break out,
                CheckerPhase::Poisoned { reason } => {
                    return Err(CbcCheckerError::Poisoned { reason });
                }
            }

            // Boundary poll (panic-contained); cancel precedes exhaustion.
            match poll_contained(poll) {
                Ok(CbcControl::Cancel) => {
                    break CbcCheckerOutcome::Unknown(CbcCheckerUnknownReason::Cancelled);
                }
                Ok(CbcControl::Continue) => {}
                Err(reason) => {
                    self.phase = CheckerPhase::Poisoned { reason };
                    return Err(CbcCheckerError::Poisoned { reason });
                }
            }
            if remaining == 0 {
                break CbcCheckerOutcome::Unknown(CbcCheckerUnknownReason::AllowanceExhausted);
            }
        };

        let call_used = self.work_spent - work_before;
        Ok(self.build_receipt(call_used, remaining, outcome))
    }

    fn try_debit(
        &mut self,
        remaining: &mut u128,
        admitted_work: u128,
        units: u128,
    ) -> Result<Option<CbcCheckerOutcome>, CbcCheckerError> {
        if *remaining < units {
            return Ok(Some(CbcCheckerOutcome::Unknown(
                CbcCheckerUnknownReason::NeedAllowance { minimum: units },
            )));
        }
        let next = self
            .work_spent
            .checked_add(units)
            .ok_or(CbcCheckerError::ScheduleOverrun {
                spent: u128::MAX,
                admitted: admitted_work,
            })?;
        if next > admitted_work {
            return Err(CbcCheckerError::ScheduleOverrun {
                spent: next,
                admitted: admitted_work,
            });
        }
        *remaining -= units;
        self.work_spent = next;
        Ok(None)
    }

    fn build_receipt(
        &self,
        call_work_used: u128,
        call_allowance_remaining: u128,
        outcome: CbcCheckerOutcome,
    ) -> CbcCheckerReceipt {
        let cert_adm_digest = self
            .admission
            .certified_admission()
            .certified_admission_digest();
        let chk_adm_digest = self.admission.checker_admission_digest();
        let cert_digest = self.admission.certificate_digest();
        let work_limit = self.admission.budget().max_work_units();
        let mem_limit = self.admission.budget().max_memory_bytes();
        let digest = compute_checker_receipt_digest(
            self.admission.mode(),
            &cert_adm_digest,
            &chk_adm_digest,
            &cert_digest,
            work_limit,
            mem_limit,
            self.work_spent,
            call_work_used,
            call_allowance_remaining,
            &outcome,
        );
        CbcCheckerReceipt {
            checker_schema_version: CBC_CHECKER_SCHEMA_VERSION,
            certificate_schema_version: CBC_CERTIFICATE_SCHEMA_VERSION,
            theorem_version: CBC_THEOREM_VERSION,
            mode: self.admission.mode(),
            shares_crate_arithmetic_primitives: true,
            certified_admission_digest: cert_adm_digest,
            checker_admission_digest: chk_adm_digest,
            certificate_digest: cert_digest,
            declared_work_limit: work_limit,
            declared_memory_limit: mem_limit,
            work_spent: self.work_spent,
            call_work_used,
            call_allowance_remaining,
            outcome,
            no_claim_boundary: CBC_CERTIFICATE_NO_CLAIM_POLICY,
            receipt_digest: digest,
        }
    }
}
