//! Tolerance-Slack Provenance Semiring (§8.9, Green–Karvounarakis–Tannen
//! PODS '07) for compositional skip-soundness across `fs-recompute` DAGs.
//!
//! Each node carries a provenance element `(error_bound, evidence_rank, deps)`:
//! - **Additive composition (`oplus`)**:
//!   `(e1, r1, D1) oplus (e2, r2, D2) = (e1 + e2, min(r1, r2), D1 U D2)`.
//! - **Lipschitz propagation (`propagate`)**:
//!   given an upstream perturbation `e_up` amplified by operator Lipschitz
//!   factor `L >= 0` plus local discretization/solver error `e_local`:
//!   `(L * e_up + e_local, min(r_up, r_local), D_up U D_local)`.
//! - **Monotone evidence ceiling**: composing an `Estimate` with a
//!   `CertifiedInterval` ALWAYS yields `Estimate` (`min`), preventing any
//!   DAG skip from laundering weaker evidence into a stronger claim.

#![forbid(unsafe_code)]

use std::collections::BTreeSet;

use fs_ledger::ContentHash;

/// Strictly ordered evidence authority levels for provenance semiring composition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EvidenceRank {
    /// Heuristic or surrogate estimate (lowest authority).
    Estimate = 0,
    /// Numerical solver estimate with verified Euclidean residual.
    NumericalBound = 1,
    /// Outward-rounded interval enclosure.
    CertifiedInterval = 2,
    /// Exact symbolic / algebraic identity (semiring identity for `min`).
    ExactSymbolic = 3,
}

/// Typed refusal for malformed semiring inputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SemiringError {
    /// Error bound, tolerance, or Lipschitz constant must be finite and `>= 0`.
    InvalidNonNegativeScalar,
}

impl core::fmt::Display for SemiringError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "provenance semiring: {self:?}")
    }
}

impl std::error::Error for SemiringError {}

/// Composable provenance semiring element tracking accumulated error bound,
/// monotone evidence ceiling, and transitive upstream node identities.
#[derive(Debug, Clone, PartialEq)]
pub struct SlackProvenance {
    /// Upper bound on accumulated error (`>= 0`, finite).
    pub error_bound: f64,
    /// Weakest evidence rank along the derivation chain.
    pub rank: EvidenceRank,
    /// Canonical set of upstream `ContentHash` dependencies contributing to this value.
    pub upstream_nodes: BTreeSet<ContentHash>,
}

/// Soundness verdict for skipping recomputation under a provenance semiring query.
#[derive(Debug, Clone, PartialEq)]
pub enum SemiringSkipDecision {
    /// Skip is sound: both error bound and evidence authority satisfy the caller.
    Admit {
        /// Remaining error slack `required_tolerance - error_bound >= 0`.
        remaining_slack: f64,
        /// Provenance rank backing the skip (`>= required_rank`).
        rank: EvidenceRank,
    },
    /// Cached/composed error exceeds `required_tolerance` by `deficit`.
    ToleranceDeficit {
        /// Amount by which `error_bound` exceeds `required_tolerance` (`> 0`).
        deficit: f64,
    },
    /// Cached/composed evidence rank is strictly weaker than `required_rank`
    /// (anti-laundering refusal).
    InsufficientAuthority {
        /// Actual weakest rank in the provenance chain.
        actual: EvidenceRank,
        /// Minimum rank demanded by the consumer.
        required: EvidenceRank,
    },
}

impl SlackProvenance {
    /// Additive semiring identity: zero error, exact symbolic authority, no deps.
    #[must_use]
    pub fn zero() -> Self {
        Self {
            error_bound: 0.0,
            rank: EvidenceRank::ExactSymbolic,
            upstream_nodes: BTreeSet::new(),
        }
    }

    /// Construct a validated leaf provenance element.
    ///
    /// # Errors
    /// Returns [`SemiringError::InvalidNonNegativeScalar`] if `error_bound` is
    /// negative or nonfinite.
    pub fn leaf(
        node: ContentHash,
        error_bound: f64,
        rank: EvidenceRank,
    ) -> Result<Self, SemiringError> {
        if !error_bound.is_finite() || error_bound < 0.0 {
            return Err(SemiringError::InvalidNonNegativeScalar);
        }
        let mut upstream_nodes = BTreeSet::new();
        upstream_nodes.insert(node);
        Ok(Self {
            error_bound,
            rank,
            upstream_nodes,
        })
    }

    /// Additive composition `(e1 + e2, min(r1, r2), D1 U D2)`.
    ///
    /// Commutative, associative, with identity [`SlackProvenance::zero`].
    #[must_use]
    pub fn oplus(&self, other: &Self) -> Self {
        let mut upstream_nodes = self.upstream_nodes.clone();
        upstream_nodes.extend(other.upstream_nodes.iter().copied());
        Self {
            error_bound: self.error_bound + other.error_bound,
            rank: self.rank.min(other.rank),
            upstream_nodes,
        }
    }

    /// Propagate upstream provenance through a downstream operator with
    /// Lipschitz sensitivity `lipschitz >= 0` and local error provenance `local`.
    ///
    /// # Errors
    /// Returns [`SemiringError::InvalidNonNegativeScalar`] if `lipschitz` is
    /// negative or nonfinite.
    pub fn propagate(&self, lipschitz: f64, local: &Self) -> Result<Self, SemiringError> {
        if !lipschitz.is_finite() || lipschitz < 0.0 {
            return Err(SemiringError::InvalidNonNegativeScalar);
        }
        let propagated = lipschitz * self.error_bound + local.error_bound;
        if !propagated.is_finite() {
            return Err(SemiringError::InvalidNonNegativeScalar);
        }
        let mut upstream_nodes = self.upstream_nodes.clone();
        upstream_nodes.extend(local.upstream_nodes.iter().copied());
        Ok(Self {
            error_bound: propagated,
            rank: self.rank.min(local.rank),
            upstream_nodes,
        })
    }

    /// Certify whether skipping recomputation is sound for `required_tolerance`
    /// and `required_rank`.
    ///
    /// # Errors
    /// Returns [`SemiringError::InvalidNonNegativeScalar`] if
    /// `required_tolerance` is negative or nonfinite.
    pub fn admit_skip(
        &self,
        required_tolerance: f64,
        required_rank: EvidenceRank,
    ) -> Result<SemiringSkipDecision, SemiringError> {
        if !required_tolerance.is_finite() || required_tolerance < 0.0 {
            return Err(SemiringError::InvalidNonNegativeScalar);
        }
        if self.rank < required_rank {
            return Ok(SemiringSkipDecision::InsufficientAuthority {
                actual: self.rank,
                required: required_rank,
            });
        }
        if self.error_bound <= required_tolerance {
            Ok(SemiringSkipDecision::Admit {
                remaining_slack: required_tolerance - self.error_bound,
                rank: self.rank,
            })
        } else {
            Ok(SemiringSkipDecision::ToleranceDeficit {
                deficit: self.error_bound - required_tolerance,
            })
        }
    }
}

/// Hard cap on the number of minimal contributing witness sets retained in one
/// [`WhyProvenancePolynomial`] (bounded-degree Graveyard 8.9 provenance semiring).
pub const MAX_WHY_WITNESSES: usize = 64;

/// Hard cap on monomial cardinality (witness-set size) retained in one
/// [`WhyProvenancePolynomial`].
pub const MAX_WHY_DEGREE: usize = 8;

/// Bounded-degree monotone Boolean Why-Provenance semiring polynomial
/// (`PosBool[X]`, Green–Karvounarakis–Tannen PODS '07 / Artifact G3, bead
/// `frankensim-rc-1109-root-3gc12.28.30`).
///
/// Represented canonically as a minimal-set-absorbed disjunction of conjunctions
/// (`BTreeSet<BTreeSet<String>>`):
/// - `zero()` = `∅` (empty disjunction — additive identity, multiplicative annihilator)
/// - `one()` = `{∅}` (empty conjunction — multiplicative identity)
/// - `atom(x)` = `{{x}}` (single card, equation, or assumption contributor)
/// - `oplus` (`+`): alternative derivation paths (`A ∨ B`), absorbing supersets
/// - `otimes` (`×`): joint dependency (`A ∧ B`), absorbing supersets
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WhyProvenancePolynomial {
    /// Minimal contributing witness sets (antichain under subset inclusion).
    pub witnesses: BTreeSet<BTreeSet<String>>,
    /// True if truncation occurred because witness count or degree exceeded bounds.
    pub truncated: bool,
}

impl WhyProvenancePolynomial {
    /// Additive identity `0` (no derivation path).
    #[must_use]
    pub fn zero() -> Self {
        Self {
            witnesses: BTreeSet::new(),
            truncated: false,
        }
    }

    /// Multiplicative identity `1` (empty contributor set).
    #[must_use]
    pub fn one() -> Self {
        let mut witnesses = BTreeSet::new();
        witnesses.insert(BTreeSet::new());
        Self {
            witnesses,
            truncated: false,
        }
    }

    /// Single atomic contributor (`{{label}}`).
    #[must_use]
    pub fn atom(label: impl Into<String>) -> Self {
        let mut mono = BTreeSet::new();
        mono.insert(label.into());
        let mut witnesses = BTreeSet::new();
        witnesses.insert(mono);
        Self {
            witnesses,
            truncated: false,
        }
    }

    /// Insert one monomial while maintaining the minimal-set antichain property
    /// (`A ∨ (A ∧ B) = A`) and bounded degree/count caps.
    fn insert_minimal(&mut self, candidate: BTreeSet<String>) {
        if candidate.len() > MAX_WHY_DEGREE {
            self.truncated = true;
            return;
        }
        // If an existing witness is already a subset of `candidate`, `candidate` is absorbed.
        if self.witnesses.iter().any(|w| w.is_subset(&candidate)) {
            return;
        }
        // Remove any existing witness that is a strict superset of `candidate`.
        self.witnesses.retain(|w| !candidate.is_subset(w));
        if self.witnesses.len() >= MAX_WHY_WITNESSES {
            self.truncated = true;
            return;
        }
        self.witnesses.insert(candidate);
    }

    /// Semiring addition (`A ⊕ B`): alternative derivations with minimal-set absorption.
    #[must_use]
    pub fn oplus(&self, other: &Self) -> Self {
        let mut out = Self {
            witnesses: BTreeSet::new(),
            truncated: self.truncated || other.truncated,
        };
        for w in &self.witnesses {
            out.insert_minimal(w.clone());
        }
        for w in &other.witnesses {
            out.insert_minimal(w.clone());
        }
        out
    }

    /// Semiring multiplication (`A ⊗ B`): joint dependencies (Cartesian union
    /// of witness sets with minimal-set absorption).
    #[must_use]
    pub fn otimes(&self, other: &Self) -> Self {
        if self.witnesses.is_empty() || other.witnesses.is_empty() {
            return Self::zero();
        }
        let mut out = Self {
            witnesses: BTreeSet::new(),
            truncated: self.truncated || other.truncated,
        };
        for a in &self.witnesses {
            for b in &other.witnesses {
                let mut combined = a.clone();
                combined.extend(b.iter().cloned());
                out.insert_minimal(combined);
            }
        }
        out
    }

    /// Flattened deterministic list of minimal witness sets for LDFI / L2 cards.
    #[must_use]
    pub fn minimal_witness_sets(&self) -> Vec<Vec<String>> {
        self.witnesses
            .iter()
            .map(|w| w.iter().cloned().collect())
            .collect()
    }

    /// Canonical JSON representation for ledger receipts and Galaxy-Brain L2 cards.
    #[must_use]
    pub fn to_json(&self) -> String {
        let mut out = String::from("{\"witnesses\":[");
        for (wi, w) in self.witnesses.iter().enumerate() {
            if wi > 0 {
                out.push(',');
            }
            out.push('[');
            for (ci, c) in w.iter().enumerate() {
                if ci > 0 {
                    out.push(',');
                }
                out.push('"');
                for ch in c.chars() {
                    if ch == '"' || ch == '\\' {
                        out.push('\\');
                    }
                    out.push(ch);
                }
                out.push('"');
            }
            out.push(']');
        }
        out.push_str("],\"truncated\":");
        out.push_str(if self.truncated { "true" } else { "false" });
        out.push('}');
        out
    }
}

/// Product Provenance Semiring pairing [`SlackProvenance`] (tropical/meet
/// authority + error slack) with [`WhyProvenancePolynomial`] (minimal
/// contributing cards, equations, and assumptions).
#[derive(Debug, Clone, PartialEq)]
pub struct ProvenanceSemiringElement {
    /// Error-slack and monotone evidence-rank component.
    pub slack: SlackProvenance,
    /// Minimal Boolean why-provenance polynomial.
    pub why: WhyProvenancePolynomial,
}

impl ProvenanceSemiringElement {
    /// Construct a validated leaf provenance element with one named contributor.
    pub fn leaf(
        node: ContentHash,
        contributor: impl Into<String>,
        error_bound: f64,
        rank: EvidenceRank,
    ) -> Result<Self, SemiringError> {
        Ok(Self {
            slack: SlackProvenance::leaf(node, error_bound, rank)?,
            why: WhyProvenancePolynomial::atom(contributor),
        })
    }

    /// Additive composition (alternative paths: error adds conservatively,
    /// authority takes meet `min`, why-provenance takes `⊕`).
    #[must_use]
    pub fn oplus(&self, other: &Self) -> Self {
        Self {
            slack: self.slack.oplus(&other.slack),
            why: self.why.oplus(&other.why),
        }
    }

    /// Joint composition (both derivations required: error adds, authority takes
    /// tropical meet `min`, why-provenance takes `⊗`).
    #[must_use]
    pub fn otimes(&self, other: &Self) -> Self {
        Self {
            slack: self.slack.oplus(&other.slack),
            why: self.why.otimes(&other.why),
        }
    }

    /// Tropical/Meet-semilattice authority bound (`min(rank_a, rank_b)`).
    #[must_use]
    pub const fn authority_rank(&self) -> EvidenceRank {
        self.slack.rank
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_ledger::hash_bytes;

    #[test]
    fn why_provenance_polynomial_obeys_semiring_axioms_and_absorption() {
        let a = WhyProvenancePolynomial::atom("card:steel316");
        let b = WhyProvenancePolynomial::atom("eq:fourier-conduction");
        let c = WhyProvenancePolynomial::atom("bc:robin-htc");
        let z = WhyProvenancePolynomial::zero();
        let u = WhyProvenancePolynomial::one();

        // Additive identity & commutativity & associativity.
        assert_eq!(a.oplus(&z), a);
        assert_eq!(a.oplus(&b), b.oplus(&a));
        assert_eq!(a.oplus(&b).oplus(&c), a.oplus(&b.oplus(&c)));

        // Multiplicative identity, annihilator, commutativity, associativity.
        assert_eq!(a.otimes(&u), a);
        assert_eq!(u.otimes(&a), a);
        assert_eq!(a.otimes(&z), z);
        assert_eq!(z.otimes(&a), z);
        assert_eq!(a.otimes(&b), b.otimes(&a));
        assert_eq!(a.otimes(&b).otimes(&c), a.otimes(&b.otimes(&c)));

        // Distributivity: a ⊗ (b ⊕ c) == (a ⊗ b) ⊕ (a ⊗ c).
        let lhs = a.otimes(&b.oplus(&c));
        let rhs = a.otimes(&b).oplus(&a.otimes(&c));
        assert_eq!(lhs, rhs);
        assert_eq!(lhs.minimal_witness_sets().len(), 2);

        // Minimal-set absorption: a ⊕ (a ⊗ b) == a.
        assert_eq!(a.oplus(&a.otimes(&b)), a);

        // Product provenance element combines tropical authority meet with why-polynomial.
        let p1 = ProvenanceSemiringElement::leaf(
            hash_bytes(b"card-1"),
            "card:steel316",
            1.0e-4,
            EvidenceRank::CertifiedInterval,
        )
        .unwrap();
        let p2 = ProvenanceSemiringElement::leaf(
            hash_bytes(b"bc-1"),
            "bc:robin-htc",
            2.0e-4,
            EvidenceRank::Estimate,
        )
        .unwrap();
        let joint = p1.otimes(&p2);
        assert_eq!(joint.authority_rank(), EvidenceRank::Estimate);
        assert_eq!(
            joint.why.minimal_witness_sets(),
            vec![vec!["bc:robin-htc".to_string(), "card:steel316".to_string()]]
        );
        assert!(joint.why.to_json().contains("card:steel316"));
    }

    #[test]
    fn provenance_semiring_laws_and_anti_laundering_skip_gate() {
        let h_geom = hash_bytes(b"geom-v1");
        let h_mesh = hash_bytes(b"mesh-v1");
        let h_surr = hash_bytes(b"surrogate-v1");

        let p_geom = SlackProvenance::leaf(h_geom, 1.0e-5, EvidenceRank::CertifiedInterval).unwrap();
        let p_mesh = SlackProvenance::leaf(h_mesh, 2.0e-5, EvidenceRank::NumericalBound).unwrap();
        let p_surr = SlackProvenance::leaf(h_surr, 5.0e-6, EvidenceRank::Estimate).unwrap();

        // Commutativity and identity of oplus.
        let ab = p_geom.oplus(&p_mesh);
        let ba = p_mesh.oplus(&p_geom);
        assert_eq!(ab, ba);
        assert_eq!(ab.oplus(&SlackProvenance::zero()), ab);
        assert_eq!(ab.rank, EvidenceRank::NumericalBound);
        assert!((ab.error_bound - 3.0e-5).abs() < 1e-18);

        // Lipschitz propagation: L = 2.5 * 3e-5 + 1e-5 = 8.5e-5.
        let p_solve = SlackProvenance::leaf(
            hash_bytes(b"solve-v1"),
            1.0e-5,
            EvidenceRank::NumericalBound,
        )
        .unwrap();
        let total = ab.propagate(2.5, &p_solve).unwrap();
        assert!((total.error_bound - 8.5e-5).abs() < 1e-16);
        assert_eq!(total.upstream_nodes.len(), 3);

        // Skip admissible at tol = 1e-4, rank = NumericalBound.
        assert_eq!(
            total.admit_skip(1.0e-4, EvidenceRank::NumericalBound).unwrap(),
            SemiringSkipDecision::Admit {
                remaining_slack: 1.0e-4 - total.error_bound,
                rank: EvidenceRank::NumericalBound,
            }
        );

        // Tighter tolerance forces recompute with exact deficit.
        assert!(matches!(
            total.admit_skip(5.0e-5, EvidenceRank::NumericalBound).unwrap(),
            SemiringSkipDecision::ToleranceDeficit { deficit } if (deficit - 3.5e-5).abs() < 1e-16
        ));

        // Anti-laundering: combining with an Estimate poisons rank down to Estimate,
        // so requesting NumericalBound MUST refuse even when error is tiny!
        let mixed = total.oplus(&p_surr);
        assert_eq!(mixed.rank, EvidenceRank::Estimate);
        assert_eq!(
            mixed.admit_skip(1.0, EvidenceRank::NumericalBound).unwrap(),
            SemiringSkipDecision::InsufficientAuthority {
                actual: EvidenceRank::Estimate,
                required: EvidenceRank::NumericalBound,
            }
        );
    }
}
