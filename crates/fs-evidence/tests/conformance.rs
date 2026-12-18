//! fs-evidence conformance suite (CONTRACT.md: any reimplementation must
//! pass). G0: conservativeness laws of the composition algebra (composed
//! enclosures contain true propagation; composed validity ⊆ intersection).
//! Plus the acceptance battery: the registration lint, the worked
//! model-discrepancy-dominates example, the out-of-distribution refusal,
//! and deterministic ledger rows. Aggregate verdicts use the canonical fs-obs
//! schema; seeded cases carry their actual input seed.

use fs_evidence::{
    Ambition, Color, ColorRank, DecisionStatus, DiscrepancyModel, EscalationAdvice, Evidence,
    FidelityPair, IntervalOp, ModelBracket, ModelCard, ModelEvidence, ModelRegistry,
    NumericalCertificate, Op, ProvenanceHash, StatisticalCertificate, UncertaintySource,
    ValidityDomain, compose, validate_color_payload,
};
use fs_propcheck::Stream;
use std::collections::{BTreeMap, BTreeSet};

const SUITE: &str = "fs-evidence/conformance";
const FIXED_INPUT_SEED: u64 = 0;

fn verdict(case: &str, pass: bool, detail: &str, seed: u64) {
    let mut emitter = fs_obs::Emitter::new(SUITE, case);
    let event = emitter.emit(
        if pass {
            fs_obs::Severity::Info
        } else {
            fs_obs::Severity::Error
        },
        fs_obs::EventKind::ConformanceCase {
            suite: SUITE.to_string(),
            case: case.to_string(),
            pass,
            detail: detail.to_string(),
            seed,
        },
        None,
    );
    fs_obs::lint_failure_record(&event).expect("evidence verdict must be replayable");
    let line = event.to_jsonl();
    fs_obs::validate_line(&line).expect("evidence verdict must use the fs-obs wire schema");
    println!("{line}");
    assert!(pass, "case {case}: {detail}");
}

/// In-house LCG (high bits — the low-bit period trap is documented in
/// fs-exec's suite).
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0
    }

    fn unit(&mut self) -> f64 {
        ((self.next() >> 11) as f64) / (1u64 << 53) as f64
    }
}

fn pt(pairs: &[(&str, f64)]) -> BTreeMap<String, f64> {
    pairs.iter().map(|&(k, v)| (k.to_string(), v)).collect()
}

#[test]
fn evd_001_g0_composition_conservativeness_battery() {
    const SEED: u64 = 0x0E01_2026_0706_C0DE;
    let mut rng = Lcg(SEED);
    let p = ProvenanceHash::of_bytes(b"g0");
    let mut checked = 0u32;
    for _ in 0..20_000 {
        // Random enclosures around random true values.
        let ta = (rng.unit() - 0.5) * 200.0;
        let tb = (rng.unit() - 0.5) * 200.0;
        let (wa, wb) = (rng.unit() * 5.0, rng.unit() * 5.0);
        let a = Evidence::enclosed(ta, ta - wa, ta + wa, p);
        let b = Evidence::enclosed(tb, tb - wb, tb + wb, p);
        for op in [Op::Add, Op::Sub, Op::Mul, Op::Min, Op::Max] {
            let c = Evidence::combine(op, &a, &b, ());
            // Sample true values inside the operand enclosures; the
            // composed enclosure must contain every propagation.
            for _ in 0..3 {
                let va = ta - wa + 2.0 * wa * rng.unit();
                let vb = tb - wb + 2.0 * wb * rng.unit();
                let true_out = match op {
                    Op::Add => va + vb,
                    Op::Sub => va - vb,
                    Op::Mul => va * vb,
                    Op::Min => va.min(vb),
                    Op::Max => va.max(vb),
                };
                assert!(
                    c.numerical.lo <= true_out && true_out <= c.numerical.hi,
                    "containment broke: {op:?} {true_out} outside \
                     [{}, {}] (seed {SEED:#x})",
                    c.numerical.lo,
                    c.numerical.hi
                );
                checked += 1;
            }
        }
    }
    // Validity conservativeness: composed ⊆ intersection, on a fixed case.
    let ma = ModelEvidence {
        cards: vec!["a".into()],
        assumptions: vec!["assume-a".into()],
        validity: ValidityDomain::unconstrained().with("Re", 1e4, 1e5),
        discrepancy_rel: 0.02,
        in_domain: true,
    };
    let mb = ModelEvidence {
        cards: vec!["b".into()],
        assumptions: vec!["assume-b".into()],
        validity: ValidityDomain::unconstrained().with("Re", 5e4, 2e5),
        discrepancy_rel: 0.03,
        in_domain: true,
    };
    let pa = ProvenanceHash::of_bytes(b"a");
    let ea = Evidence::exact(1.0, pa).with_model(ma);
    let eb = Evidence::exact(2.0, pa).with_model(mb);
    let ec = Evidence::combine(Op::Add, &ea, &eb, ());
    let inside = pt(&[("Re", 7e4)]);
    let outside = pt(&[("Re", 2e4)]);
    let validity_law = ec.model.validity.contains(&inside)
        && !ec.model.validity.contains(&outside)
        && (ec.model.discrepancy_rel - 0.05).abs() < 1e-12
        && ec.model.assumptions == vec!["assume-a".to_string(), "assume-b".to_string()];
    verdict(
        "evd-001",
        checked == 300_000 && validity_law,
        &format!(
            "composed enclosures contain true propagation over {checked} seeded samples \
             (seed {SEED:#x}); validity intersects, assumptions union, bands add"
        ),
        SEED,
    );
}

#[test]
fn evd_002_model_card_registration_lint() {
    let mut reg = ModelRegistry::new();
    let refused = reg
        .register_solver("flux.lbm-les", "les-smagorinsky")
        .is_err();
    reg.register_card(ModelCard::new(
        "les-smagorinsky",
        "1.0.0",
        Ambition::Frontier,
        vec!["resolved-eddy regime".into()],
        ValidityDomain::unconstrained().with("Re", 1e4, 1e6),
        vec!["under-predicts separation".into()],
        0.10,
    ));
    let accepted = reg
        .register_solver("flux.lbm-les", "les-smagorinsky")
        .is_ok();
    // Rows ride the observability schema toward the ledger.
    let mut em = fs_obs::Emitter::new("fs-evidence/conformance", "evd-002/cards");
    let mut rows_valid = true;
    for row in reg.to_ledger_rows_json() {
        let line = em
            .emit(
                fs_obs::Severity::Info,
                fs_obs::EventKind::Custom {
                    name: "fs-evidence-model-card".to_string(),
                    json: row,
                },
                None,
            )
            .to_jsonl();
        rows_valid &= fs_obs::validate_line(&line).is_ok();
        println!("{line}");
    }
    verdict(
        "evd-002",
        refused && accepted && rows_valid,
        "a solver without a card cannot register (teaching refusal); with the card it can; \
         model_cards rows validate through fs-obs",
        FIXED_INPUT_SEED,
    );
}

#[test]
fn evd_003_worked_example_model_discrepancy_dominates() {
    // THE core-argument scenario: mesh error 0.7%, statistical 0.5%,
    // LES closure discrepancy 10% — the drag number is NOT decision-grade
    // at a 5% threshold, and the report must say model-form dominates.
    let p = ProvenanceHash::of_bytes(b"drag-v3");
    let card = ModelCard::new(
        "les-smagorinsky",
        "1.0.0",
        Ambition::Frontier,
        vec!["resolved-eddy regime".into()],
        ValidityDomain::unconstrained().with("Re", 1e4, 1e6),
        vec![],
        0.10,
    );
    let at = pt(&[("Re", 2e5)]);
    let drag = Evidence::enclosed(0.0312, 0.0312 * (1.0 - 0.007), 0.0312 * (1.0 + 0.007), p)
        .with_statistical(StatisticalCertificate::HalfWidth {
            half_width: 0.0312 * 0.005,
            confidence: 0.95,
        })
        .with_model(ModelEvidence::from_card(&card, &at));
    let status = drag.assess(0.05);
    let (dominated, detail) = match &status {
        DecisionStatus::NotDecisionGrade { dominant, detail } => {
            (*dominant == UncertaintySource::ModelForm, detail.clone())
        }
        DecisionStatus::DecisionGrade { .. } => (false, "unexpectedly decision-grade".to_string()),
    };
    let advice_ok = drag.escalation_advice(0.05) == EscalationAdvice::EscalateModelFidelity;
    // The same numbers with a calibrated 2% closure ARE decision-grade —
    // proof the verdict tracks the model band, not the numerics.
    let better_card = ModelCard::new(
        "les-calibrated",
        "1.0.0",
        Ambition::Frontier,
        vec![],
        ValidityDomain::unconstrained().with("Re", 1e4, 1e6),
        vec![],
        0.02,
    );
    let better = drag
        .clone()
        .with_model(ModelEvidence::from_card(&better_card, &at));
    // The rigorous enclosure backing this evidence is what earns the
    // unqualified DecisionGrade tag (bead f85xj.2.9).
    let flips = matches!(
        better.assess(0.05),
        DecisionStatus::DecisionGrade {
            rigor: fs_evidence::NumericalKind::Enclosure
        }
    );
    let mut emitter = fs_obs::Emitter::new(SUITE, "evd-003/drag");
    let event = emitter.emit(
        fs_obs::Severity::Info,
        fs_obs::EventKind::Custom {
            name: "fs-evidence-row".to_string(),
            json: drag.to_ledger_row_json(),
        },
        None,
    );
    fs_obs::lint_failure_record(&event).expect("drag evidence row must be replayable");
    let line = event.to_jsonl();
    fs_obs::validate_line(&line).expect("drag evidence row must use the fs-obs wire schema");
    println!("{line}");
    verdict(
        "evd-003",
        dominated && advice_ok && flips && detail.contains("model-form"),
        &format!("beautifully-certified-wrong caught: {detail}"),
        FIXED_INPUT_SEED,
    );
}

#[test]
fn evd_004_discrepancy_model_flags_out_of_distribution_queries() {
    const SEED: u64 = 0x0E04_D15C_2026_0706;
    let mut rng = Lcg(SEED);
    // Synthetic two-fidelity ledger corpus: panel-method vs LES drag over
    // Re ∈ [1e4, 1e5], lo-fi biased ~6-9%.
    let pairs: Vec<FidelityPair> = (0..50)
        .map(|_| {
            let re = 1e4 + rng.unit() * 9e4;
            let hi = 1.0 + 0.1 * rng.unit();
            FidelityPair {
                params: pt(&[("Re", re)]),
                lo_fi: hi * (1.06 + 0.03 * rng.unit()),
                hi_fi: hi,
            }
        })
        .collect();
    // The corpus supports interpolation only under a DECLARED fill distance
    // (bead f85xj.2.7): a bounding box says nothing about its unvisited
    // interior, so the assumption is explicit and travels in the evidence.
    let model = DiscrepancyModel::fit(&pairs)
        .expect("fit")
        .with_declared_fill_distance(0.05)
        .expect("declared normalized support radius");
    let band = model.query(&pt(&[("Re", 5e4)])).expect("in-domain");
    let band_sane = band.mean_observed_rel > 0.05
        && band.max_observed_rel < 0.12
        && band.max_observed_rel >= band.mean_observed_rel;
    let err = model
        .query(&pt(&[("Re", 1e6)]))
        .expect_err("out-of-distribution must refuse");
    let teaching = err.to_string().contains("extrapolation") && err.param == "Re";
    // The refusal also blocks certification through evidence_at.
    let ood_blocked = model
        .evidence_at("panel-vs-les", &pt(&[("Re", 1e6)]))
        .is_err();
    let unexpected_dimension_blocked = model
        .evidence_at("panel-vs-les", &pt(&[("Re", 5e4), ("Mach", 0.08)]))
        .is_err();
    // An undeclared model admits only exact training points.
    let undeclared_blocked = DiscrepancyModel::fit(&pairs)
        .expect("fit")
        .evidence_at("panel-vs-les", &pt(&[("Re", 5e4)]))
        .is_err();
    let simulated_model = model
        .evidence_at("panel-vs-les", &pt(&[("Re", 5e4)]))
        .expect("supported discrepancy evidence");
    let numerical = NumericalCertificate::enclosure(0.9, 1.1);
    let simulated_color = fs_evidence::color_of(&numerical, &simulated_model);
    // The enclosure is charged its own relative half-width too (bead
    // f85xj.2.5): a rigorous tag never SHRINKS the published spread.
    let expected_dispersion =
        band.max_observed_rel + numerical.rel_half_width(numerical.lo / 2.0 + numerical.hi / 2.0);
    let simulation_stays_estimated = matches!(
        simulated_color,
        fs_evidence::Color::Estimated { dispersion, .. }
            if dispersion.to_bits() == expected_dispersion.to_bits()
                && dispersion > band.max_observed_rel
    );
    verdict(
        "evd-004",
        band_sane
            && teaching
            && ood_blocked
            && unexpected_dimension_blocked
            && undeclared_blocked
            && simulation_stays_estimated,
        &format!(
            "trained on 50 pairs (seed {SEED:#x}): in-domain band mean {:.3}/max {:.3}; \
             out-of-domain and unexpected-dimension queries refused; paired simulations remain \
             Estimated rather than impersonating an experimental anchor",
            band.mean_observed_rel, band.max_observed_rel
        ),
        SEED,
    );
}

#[test]
fn evd_005_bracketing_reports_spread_and_rows_are_deterministic() {
    // The vessel flagship's stated mitigation: bracket contact-angle
    // models, report the objective's sensitivity band.
    let bracket = ModelBracket::new()
        .try_with_member("contact-angle-60", 0.90)
        .expect("valid first bracket member")
        .try_with_member("contact-angle-90", 1.00)
        .expect("valid second bracket member")
        .try_with_member("contact-angle-120", 1.16)
        .expect("valid third bracket member");
    let ev = bracket
        .evidence(ProvenanceHash::of_bytes(b"vessel-lip-v1"))
        .expect("bracket evidence");
    let enclosing = ev.numerical.lo <= 0.90 && ev.numerical.hi >= 1.16;
    let spread_reported = ev.model.discrepancy_rel > 0.2
        && ev
            .sensitivity
            .d_qoi
            .contains_key("model-choice(bracket-spread)");
    // A bracket is honest evidence but NOT certifiable past a threshold
    // that its spread violates.
    let status = ev.assess(0.05);
    let not_decision_grade = matches!(
        &status,
        DecisionStatus::NotDecisionGrade { dominant, .. }
            if *dominant == UncertaintySource::ModelForm
    );
    // Ledger rows: canonical and repeatable (G5-class determinism).
    let row1 = ev.to_ledger_row_json();
    let row2 = ev.to_ledger_row_json();
    let mut em = fs_obs::Emitter::new("fs-evidence/conformance", "evd-005/bracket");
    let line = em
        .emit(
            fs_obs::Severity::Info,
            fs_obs::EventKind::Custom {
                name: "fs-evidence-row".to_string(),
                json: row1.clone(),
            },
            None,
        )
        .to_jsonl();
    let valid = fs_obs::validate_line(&line).is_ok();
    println!("{line}");
    verdict(
        "evd-005",
        enclosing && spread_reported && not_decision_grade && row1 == row2 && valid,
        "bracketed contact-angle models: enclosure spans members, spread carried as the \
         model band, correctly not decision-grade at 5%, rows deterministic + schema-valid",
        FIXED_INPUT_SEED,
    );
}

#[test]
fn evd_006_certified_discipline_composes() {
    let p = ProvenanceHash::of_bytes(b"cert");
    // Rigorous chain: exact times enclosure stays certifiable.
    let a = Evidence::exact(2.0, p);
    let b = Evidence::enclosed(3.0, 2.9, 3.1, p);
    let c = Evidence::combine(Op::Mul, &a, &b, ());
    let chain_ok = c.certified().is_ok();
    // Injecting an estimate anywhere poisons certification downstream.
    let mut est = Evidence::exact(1.0, p);
    est.numerical = NumericalCertificate::estimate(0.9, 1.1);
    let d = Evidence::combine(Op::Add, &est, &b, ());
    let poisoned = d.certified().is_err();
    verdict(
        "evd-006",
        chain_ok && poisoned,
        "Certified discipline survives rigorous composition and refuses estimate-tainted \
         chains (kind severity is monotone)",
        FIXED_INPUT_SEED,
    );
}

fn scalar_value_mismatch_refuses(p: ProvenanceHash) -> bool {
    let mut evidence = Evidence::exact(1.0, p);
    evidence.value = 2.0;
    matches!(
        evidence.certified(),
        Err(fs_evidence::CertifyError::ScalarValueMismatch {
            value: 2.0,
            qoi: 1.0
        })
    )
}

fn impossible_model_validity_refuses(p: ProvenanceHash) -> bool {
    [
        ValidityDomain::unconstrained()
            .with("Re", 1.0, 2.0)
            .intersect(&ValidityDomain::unconstrained().with("Re", 3.0, 4.0)),
        ValidityDomain::unconstrained().with("Re", f64::NAN, 2.0),
        ValidityDomain::unconstrained().with("Re", 1.0, f64::INFINITY),
    ]
    .into_iter()
    .all(|validity| {
        let evidence = Evidence::exact(1.0, p).with_model(ModelEvidence {
            cards: vec!["forged-regime".to_string()],
            assumptions: Vec::new(),
            validity,
            discrepancy_rel: 0.01,
            in_domain: true,
        });
        matches!(
            evidence.clone().certified(),
            Err(fs_evidence::CertifyError::InvalidModelValidity)
        ) && evidence.breakdown().model_rel.is_infinite()
            && matches!(
                evidence.assess(0.05),
                DecisionStatus::NotDecisionGrade { .. }
            )
    })
}

fn certification_round_trip_revalidates(p: ProvenanceHash) -> (bool, bool, bool) {
    let a = Evidence::exact(2.0, p);
    let b = Evidence::enclosed(3.0, 2.9, 3.1, p);
    let certified = Evidence::combine(Op::Mul, &a, &b, 6.0)
        .certified()
        .expect("rigorous chain certifies");
    let readable =
        certified.qoi.to_bits() == 6.0f64.to_bits() && certified.evidence().numerical.lo <= 6.0;
    let mut reopened = certified.into_evidence();
    reopened.numerical = NumericalCertificate::estimate(5.9, 6.1);
    let weakened_refused = matches!(
        reopened.clone().certified(),
        Err(fs_evidence::CertifyError::NotRigorous { .. })
    );
    reopened.numerical = NumericalCertificate::enclosure(5.9, 6.1);
    reopened.value = 7.0;
    reopened.qoi = 7.0;
    let drifted_refused = matches!(
        reopened.certified(),
        Err(fs_evidence::CertifyError::QoiOutsideEnclosure { .. })
    );
    (readable, weakened_refused, drifted_refused)
}

/// gp3.2.1 — the Certified<T> trust boundary: every public forge route
/// is refused with the structured reason; the opaque newtype has no
/// mutable access, so weakening means an EXPLICIT downgrade whose
/// re-certification re-validates (the reconstruction round trip).
#[test]
fn evd_012_certified_is_unforgeable_and_validated() {
    use fs_evidence::{CertifyError, NumericalKind};
    let p = ProvenanceHash::of_bytes(b"adversarial");
    let forge = |numerical: NumericalCertificate, qoi: f64| {
        let mut e = Evidence::exact(0.0, p);
        e.qoi = qoi;
        e.value = qoi;
        e.numerical = numerical;
        e.certified()
    };
    // (a) NaN/infinite "exact" values refuse (Evidence::exact accepts
    // them as EVIDENCE; the certification boundary is where they stop).
    let nan_exact = matches!(
        Evidence::exact(f64::NAN, p).certified(),
        Err(CertifyError::ExactNotFinite { .. })
    );
    let inf_exact = matches!(
        Evidence::exact(f64::INFINITY, p).certified(),
        Err(CertifyError::ExactNotFinite { .. })
    );
    // (b) A hand-built Exact whose bounds contradict its QoI refuses.
    let inconsistent = matches!(
        forge(
            NumericalCertificate {
                kind: NumericalKind::Exact,
                lo: 1.0,
                hi: 2.0,
            },
            1.0,
        ),
        Err(CertifyError::ExactInconsistent { .. })
    );
    // (c) Hand-built inverted / NaN / infinite enclosures refuse: the
    // validator checks the NUMBERS, not the constructor that claimed them.
    let inverted = matches!(
        forge(
            NumericalCertificate {
                kind: NumericalKind::Enclosure,
                lo: 2.0,
                hi: 1.0,
            },
            1.5,
        ),
        Err(CertifyError::InvertedBounds { .. })
    );
    let nan_bound = matches!(
        forge(
            NumericalCertificate {
                kind: NumericalKind::Enclosure,
                lo: f64::NAN,
                hi: 1.0,
            },
            0.5,
        ),
        Err(CertifyError::NonFiniteBounds { .. })
    );
    let inf_bound = matches!(
        forge(
            NumericalCertificate {
                kind: NumericalKind::Enclosure,
                lo: 0.0,
                hi: f64::INFINITY,
            },
            0.5,
        ),
        Err(CertifyError::NonFiniteBounds { .. })
    );
    // (d) A QoI outside its own claimed enclosure refuses.
    let escaped = matches!(
        forge(NumericalCertificate::enclosure(0.0, 1.0), 2.0),
        Err(CertifyError::QoiOutsideEnclosure { .. })
    );
    // (e) Scalar evidence cannot carry one value while certifying another.
    let scalar_mismatch = scalar_value_mismatch_refuses(p);
    // (f) A public ModelEvidence literal cannot override an impossible
    // validity box by merely asserting `in_domain: true`.
    let invalid_model_validity = impossible_model_validity_refuses(p);
    // (g-h) Legitimate composition certifies, while an explicit downgrade
    // loses the mark and every reconstruction re-enters validation.
    let (readable, weakened_refused, drifted_refused) = certification_round_trip_revalidates(p);
    verdict(
        "evd-012",
        nan_exact
            && inf_exact
            && inconsistent
            && inverted
            && nan_bound
            && inf_bound
            && escaped
            && scalar_mismatch
            && invalid_model_validity
            && readable
            && weakened_refused
            && drifted_refused,
        "Certified<T> is opaque: numerical, scalar-value, and model-validity forge routes are \
         refused with structured reasons; rigorous composition still certifies; \
         downgrade-mutate-recertify re-validates",
        FIXED_INPUT_SEED,
    );
}

fn indeterminate_arithmetic_fails_closed(p: ProvenanceHash) -> bool {
    // Public Evidence composition must preserve an honest whole-line
    // enclosure when IEEE arithmetic is indeterminate. In particular,
    // min/max folds must not silently discard the NaN corners of 0 * ±∞.
    let zero = Evidence::exact(0.0, p);
    let whole = Evidence::enclosed(1.0, f64::NEG_INFINITY, f64::INFINITY, p);
    let positive_infinity = Evidence::enclosed(f64::INFINITY, f64::INFINITY, f64::INFINITY, p);
    let negative_infinity =
        Evidence::enclosed(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY, p);
    [
        Evidence::combine(Op::Mul, &zero, &whole, ()),
        Evidence::combine(Op::Add, &positive_infinity, &negative_infinity, ()),
        Evidence::combine(Op::Sub, &positive_infinity, &positive_infinity, ()),
    ]
    .iter()
    .all(|evidence| {
        evidence.numerical.lo == f64::NEG_INFINITY
            && evidence.numerical.hi == f64::INFINITY
            && evidence.breakdown().numerical_rel.is_infinite()
    })
}

fn malformed_statistics_fail_closed(p: ProvenanceHash) -> bool {
    use fs_evidence::CertifyError;

    let malformed_statistics = [
        StatisticalCertificate::EValue {
            e: -1.0,
            alpha: 0.05,
        },
        StatisticalCertificate::EValue {
            e: 1.0,
            alpha: f64::NAN,
        },
        StatisticalCertificate::HalfWidth {
            half_width: -0.1,
            confidence: 0.95,
        },
        StatisticalCertificate::HalfWidth {
            half_width: 0.1,
            confidence: 1.0,
        },
    ];
    let direct_inputs_fail_closed = malformed_statistics.into_iter().all(|statistical| {
        let evidence = Evidence::exact(1.0, p).with_statistical(statistical);
        matches!(
            evidence.clone().certified(),
            Err(CertifyError::InvalidStatistical { .. })
        ) && evidence.breakdown().statistical_rel.is_infinite()
            && matches!(
                evidence.assess(0.05),
                DecisionStatus::NotDecisionGrade { .. }
            )
    });
    let invalid_statistical_operand =
        Evidence::exact(1.0, p).with_statistical(StatisticalCertificate::EValue {
            e: f64::NAN,
            alpha: 0.05,
        });
    let valid_statistical_operand =
        Evidence::exact(1.0, p).with_statistical(StatisticalCertificate::HalfWidth {
            half_width: 0.1,
            confidence: 0.95,
        });
    let composed_statistical = Evidence::combine(
        Op::Add,
        &invalid_statistical_operand,
        &valid_statistical_operand,
        (),
    );
    let statistical_composition_fails_closed = matches!(
        composed_statistical.clone().certified(),
        Err(CertifyError::InvalidStatistical { .. })
    ) && composed_statistical
        .breakdown()
        .statistical_rel
        .is_infinite();
    direct_inputs_fail_closed && statistical_composition_fails_closed
}

fn malformed_model_discrepancies_fail_closed(p: ProvenanceHash) -> bool {
    use fs_evidence::CertifyError;

    let direct_inputs_fail_closed =
        [f64::NAN, -0.1, f64::NEG_INFINITY]
            .into_iter()
            .all(|discrepancy_rel| {
                let mut model = ModelEvidence::none();
                model.discrepancy_rel = discrepancy_rel;
                let evidence = Evidence::exact(1.0, p).with_model(model);
                matches!(
                    evidence.clone().certified(),
                    Err(CertifyError::InvalidModelDiscrepancy { .. })
                ) && evidence.breakdown().model_rel.is_infinite()
                    && matches!(
                        evidence.assess(0.05),
                        DecisionStatus::NotDecisionGrade { .. }
                    )
            });

    // Invalid negative uncertainty must not cancel a valid positive band
    // during composition and emerge as apparently exact model evidence.
    let mut invalid_model = ModelEvidence::none();
    invalid_model.discrepancy_rel = -0.2;
    let invalid_operand = Evidence::exact(1.0, p).with_model(invalid_model);
    let mut valid_model = ModelEvidence::none();
    valid_model.discrepancy_rel = 0.2;
    let valid_operand = Evidence::exact(1.0, p).with_model(valid_model);
    let composed = Evidence::combine(Op::Add, &invalid_operand, &valid_operand, ());
    direct_inputs_fail_closed
        && composed.model.discrepancy_rel == f64::INFINITY
        && matches!(
            composed.assess(0.05),
            DecisionStatus::NotDecisionGrade { .. }
        )
}

#[test]
fn evd_013_malformed_uncertainty_and_indeterminate_arithmetic_fail_closed() {
    let p = ProvenanceHash::of_bytes(b"fail-closed-evidence");

    // Positive infinity is a valid, explicit unbounded model claim. It may
    // retain the Certified integrity mark, but can never be decision-grade.
    let mut unbounded_model = ModelEvidence::none();
    unbounded_model.discrepancy_rel = f64::INFINITY;
    let unbounded = Evidence::exact(1.0, p).with_model(unbounded_model);
    let unbounded_is_honest = unbounded.clone().certified().is_ok()
        && unbounded.breakdown().model_rel == f64::INFINITY
        && matches!(
            unbounded.assess(0.05),
            DecisionStatus::NotDecisionGrade { .. }
        );

    let invalid_threshold_refuses = [f64::NAN, f64::INFINITY, -0.1]
        .into_iter()
        .all(|threshold| {
            matches!(
                Evidence::exact(1.0, p).assess(threshold),
                DecisionStatus::NotDecisionGrade { .. }
            )
        });

    verdict(
        "evd-013",
        indeterminate_arithmetic_fails_closed(p)
            && malformed_statistics_fail_closed(p)
            && malformed_model_discrepancies_fail_closed(p)
            && unbounded_is_honest
            && invalid_threshold_refuses,
        "indeterminate interval arithmetic widens to the whole line; malformed statistical \
         and model uncertainty cannot certify or become decision-grade; an explicit infinite \
         model band remains honest but non-decision-grade",
        FIXED_INPUT_SEED,
    );
}

#[test]
fn evd_007_disjoint_validated_regimes_demote_not_launder() {
    use fs_evidence::{Color, IntervalOp, compose};
    let a = Color::Validated {
        regime: ValidityDomain::unconstrained().with("Re", 1e5, 2e5),
        dataset: "A".into(),
    };
    // Overlapping regimes: stays Validated with the (narrower) intersection.
    let b_overlap = Color::Validated {
        regime: ValidityDomain::unconstrained().with("Re", 1.5e5, 3e5),
        dataset: "B".into(),
    };
    let overlap = compose(&a, &b_overlap, IntervalOp::Add);
    let overlap_ok = if let Color::Validated { regime, dataset } = &overlap {
        let (lo, hi) = regime.bound("Re").unwrap_or((0.0, 0.0));
        (lo - 1.5e5).abs() < 1.0
            && (hi - 2e5).abs() < 1.0
            && dataset == "derived:v2:datasets:1:A+1:B"
    } else {
        false
    };
    // DISJOINT regimes: no state satisfies both anchors, so the composition must
    // NOT stay Validated (previously it laundered a phantom [3e5,3e5] regime).
    let b_disjoint = Color::Validated {
        regime: ValidityDomain::unconstrained().with("Re", 3e5, 4e5),
        dataset: "B".into(),
    };
    let disjoint = compose(&a, &b_disjoint, IntervalOp::Add);
    let demoted = matches!(
        disjoint,
        Color::Estimated { estimator, dispersion }
            if estimator == "derived:v2:disjoint-regimes:1:A+1:B"
                && dispersion.is_infinite()
    );
    verdict(
        "evd-007",
        overlap_ok && demoted,
        "validated⊕validated intersects when overlapping; disjoint regimes demote to \
         Estimated with infinite/no-claim dispersion instead of laundering a phantom point \
         regime or asserting a zero spread",
        FIXED_INPUT_SEED,
    );
}

#[test]
#[allow(clippy::float_cmp)] // exact next_down/next_up bit checks
fn evd_008_verified_compose_stays_a_true_enclosure() {
    use fs_evidence::{Color, IntervalOp, compose};
    // Round-to-nearest a+b can EXCLUDE the exact real sum — 0.1+0.2 is the
    // textbook case (the exact sum lies below the nearest f64). A Verified
    // composition must OUTWARD-round so the interval still brackets the exact
    // result: lo < a+b < hi, strictly.
    let a = Color::Verified { lo: 0.1, hi: 0.1 };
    let b = Color::Verified { lo: 0.2, hi: 0.2 };
    let Color::Verified { lo, hi } = compose(&a, &b, IntervalOp::Add) else {
        panic!("Verified ⊕ Verified must stay Verified");
    };
    let mid = 0.1_f64 + 0.2_f64;
    assert!(
        lo < mid && mid < hi,
        "Add not outward-rounded: [{lo}, {hi}] vs {mid}"
    );
    assert_eq!(lo, mid.next_down());
    assert_eq!(hi, mid.next_up());

    // A 0×∞ product corner is indeterminate and the min/max fold would SILENTLY
    // DROP the NaN, reporting a bogus tight interval — it must degrade to the
    // whole real line instead.
    let zero = Color::Verified { lo: 0.0, hi: 0.0 };
    let whole = Color::Verified {
        lo: f64::NEG_INFINITY,
        hi: f64::INFINITY,
    };
    let Color::Verified { lo, hi } = compose(&zero, &whole, IntervalOp::Mul) else {
        panic!("stays Verified");
    };
    assert!(
        lo == f64::NEG_INFINITY && hi == f64::INFINITY,
        "0×∞ Mul must be the whole real line, got [{lo}, {hi}]"
    );

    verdict(
        "evd-008",
        true,
        "Verified compose is outward-rounded (true enclosure) and NaN-safe",
        FIXED_INPUT_SEED,
    );
}

#[test]
fn evd_009_non_finite_regimes_fail_closed_and_payloads_escape() {
    use fs_evidence::{Color, check_regime, regime_demotion};

    let validated = Color::Validated {
        regime: ValidityDomain::unconstrained().with("Re", 1.0, 10.0),
        dataset: "anchors".to_string(),
    };
    let mut non_finite_states_demote = true;
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let state = pt(&[("Re", value)]);
        let borrowed = regime_demotion(&validated, &state);
        let (checked, flag) = check_regime(&validated, &state);
        non_finite_states_demote &= matches!(
            checked,
            Color::Estimated { dispersion, .. } if dispersion.is_infinite()
        ) && flag
            .as_ref()
            .is_some_and(|d| d.axis == "Re" && !d.value.is_finite())
            && matches!(
                (&borrowed, &flag),
                (Some(left), Some(right))
                    if left.dataset == right.dataset
                        && left.axis == right.axis
                        && left.value.to_bits() == right.value.to_bits()
            );
    }

    let inverted = ValidityDomain::unconstrained()
        .with("Re", 1.0, 2.0)
        .intersect(&ValidityDomain::unconstrained().with("Re", 3.0, 4.0));
    let invalid_regimes = [
        ValidityDomain::unconstrained(),
        ValidityDomain::unconstrained().with("Re", f64::NEG_INFINITY, 10.0),
        ValidityDomain::unconstrained().with("Re", f64::NAN, f64::NAN),
        ValidityDomain::unconstrained().with("Re", f64::NAN, 10.0),
        ValidityDomain::unconstrained().with("Re", 1.0, f64::NAN),
        inverted,
    ];
    let mut invalid_regimes_demote = true;
    for regime in invalid_regimes {
        let invalid = Color::Validated {
            regime,
            dataset: "anchors".to_string(),
        };
        let state = pt(&[("Re", 5.0)]);
        let borrowed = regime_demotion(&invalid, &state);
        let (checked, flag) = check_regime(&invalid, &state);
        invalid_regimes_demote &= matches!(
            checked,
            Color::Estimated { dispersion, .. } if dispersion.is_infinite()
        ) && flag.is_some()
            && matches!(
                (&borrowed, &flag),
                (Some(left), Some(right))
                    if left.dataset == right.dataset
                        && left.axis == right.axis
                        && left.value.to_bits() == right.value.to_bits()
            );
    }

    let hostile = Color::Estimated {
        estimator: "est\"\\\n\r\t\u{0007}".to_string(),
        dispersion: f64::INFINITY,
    };
    let payload = hostile.payload_json();
    let payload_is_escaped = !payload.chars().any(char::is_control)
        && payload.contains(r#"est\"\\\n\r\t\u0007"#)
        && payload.contains(r#""dispersion":"non-finite:inf""#)
        && payload == hostile.payload_json();

    verdict(
        "evd-009",
        non_finite_states_demote && invalid_regimes_demote && payload_is_escaped,
        "NaN and infinite state values, empty/non-finite/inverted regimes all demote \
         with infinite dispersion; hostile payload metadata is escaped deterministically \
         and non-finite floats are tagged strings",
        FIXED_INPUT_SEED,
    );
}

#[test]
fn evd_010_verified_gate_refuses_nan_and_inverted_bounds() {
    use fs_evidence::{Color, color_of, verified_from};
    // exact(NaN) is not an enclosure — the color gate must refuse, not mint
    // Verified{NaN,NaN} (bead wa8i E4).
    assert!(verified_from(&NumericalCertificate::exact(f64::NAN)).is_err());
    // enclosure(NaN, hi) now PROPAGATES the NaN (min/max used to drop it into a
    // razor-thin false interval), so the gate refuses it too.
    assert!(verified_from(&NumericalCertificate::enclosure(f64::NAN, 1.0)).is_err());
    // A valid finite enclosure passes; an out-of-order INPUT is normalized.
    assert!(matches!(
        verified_from(&NumericalCertificate::enclosure(1.0, 5.0)),
        Ok(Color::Verified { lo, hi }) if lo <= 1.0 && hi >= 5.0
    ));
    assert!(matches!(
        verified_from(&NumericalCertificate::enclosure(5.0, 1.0)), // normalized to [1,5]
        Ok(Color::Verified { .. })
    ));
    // Infinite bounds are a valid (loose) enclosure and pass.
    assert!(matches!(
        verified_from(&NumericalCertificate::enclosure(
            f64::NEG_INFINITY,
            f64::INFINITY
        )),
        Ok(Color::Verified { .. })
    ));
    // color_of routes uncarded numerics through the same gate: valid → Verified,
    // NaN → falls through to Estimated (never a false Verified).
    let uncarded = ModelEvidence {
        cards: vec![],
        assumptions: vec![],
        validity: ValidityDomain::unconstrained(),
        discrepancy_rel: 0.0,
        in_domain: true,
    };
    assert_eq!(
        color_of(&NumericalCertificate::enclosure(1.0, 2.0), &uncarded).rank(),
        fs_evidence::ColorRank::Verified
    );
    assert_ne!(
        color_of(&NumericalCertificate::exact(f64::NAN), &uncarded).rank(),
        fs_evidence::ColorRank::Verified
    );
    verdict(
        "evd-010",
        true,
        "verified_from / color_of refuse NaN and inverted bounds (fail closed)",
        FIXED_INPUT_SEED,
    );
}

#[test]
fn evd_011_color_canonical_identity_is_versioned_and_bit_exact() {
    use core::fmt::Write as _;
    use fs_evidence::Color;

    let signed_zero = Color::Verified { lo: 0.0, hi: -0.0 };
    let encoded = signed_zero.canonical_bytes();
    let mut encoded_hex = String::with_capacity(encoded.len() * 2);
    for byte in encoded {
        write!(&mut encoded_hex, "{byte:02x}").expect("writing to String cannot fail");
    }
    assert_eq!(
        encoded_hex, "02000800000000000000000000000000000008000000000000000000000000000080",
        "this vector freezes Color canonical encoding v2"
    );

    let first = Color::Verified { lo: 1.0, hi: 2.0 };
    let next = Color::Verified {
        lo: 1.0f64.next_up(),
        hi: 2.0,
    };
    assert_eq!(first.payload_json(), next.payload_json());
    assert_ne!(first.canonical_bytes(), next.canonical_bytes());

    let forward = Color::Validated {
        regime: ValidityDomain::unconstrained()
            .with("alpha", -0.0, 1.0)
            .with("beta", 2.0, 3.0),
        dataset: "anchors".to_string(),
    };
    let reverse = Color::Validated {
        regime: ValidityDomain::unconstrained()
            .with("beta", 2.0, 3.0)
            .with("alpha", -0.0, 1.0),
        dataset: "anchors".to_string(),
    };
    assert_eq!(forward.canonical_bytes(), reverse.canonical_bytes());

    verdict(
        "evd-011",
        true,
        "Color canonical encoding v2 is frozen, bit-exact for f64 payloads, and \
         deterministic across validity-domain insertion order",
        FIXED_INPUT_SEED,
    );
}

#[test]
#[allow(clippy::too_many_lines)] // one bounded-identity adversarial composition matrix
fn evd_014_color_provenance_composition_is_bounded_without_laundering() {
    use fs_evidence::{
        Color, ColorRank, IntervalOp, MAX_COLOR_IDENTITY_BYTES, color_leaf_identity_reason,
        color_of, compose,
    };

    let source = Color::Estimated {
        estimator: "wedge-proposer-v1".to_string(),
        dispersion: 0.1,
    };
    let repeated = compose(&source, &source, IntervalOp::Hull);
    assert!(matches!(
        &repeated,
        Color::Estimated {
            estimator,
            dispersion,
        } if estimator
            == "derived:v2:composed:17:wedge-proposer-v1+17:wedge-proposer-v1"
            && dispersion.to_bits() == 0.2f64.to_bits()
    ));
    let verified = Color::Verified { lo: 1.0, hi: 1.0 };
    let validated_pass_through = compose(
        &Color::Validated {
            regime: ValidityDomain::unconstrained().with("x", 0.0, 1.0),
            dataset: "dataset-0".to_string(),
        },
        &verified,
        IntervalOp::Mul,
    );
    let Color::Validated { dataset, .. } = validated_pass_through else {
        panic!("a verified transform cannot strengthen or weaken a validated parent")
    };
    assert_eq!(
        dataset,
        "derived:v2:datasets-verified:9:dataset-0+8:verified"
    );
    assert_eq!(
        color_leaf_identity_reason(&dataset),
        Some("derived-identity-requires-lineage")
    );

    let same_estimator_twice = compose(
        &Color::Estimated {
            estimator: "shared".to_string(),
            dispersion: 0.0,
        },
        &Color::Estimated {
            estimator: "shared".to_string(),
            dispersion: 0.0,
        },
        IntervalOp::Hull,
    );
    let estimator_with_verified = compose(
        &Color::Estimated {
            estimator: "shared".to_string(),
            dispersion: 0.0,
        },
        &verified,
        IntervalOp::Hull,
    );
    assert_ne!(
        same_estimator_twice.canonical_bytes(),
        estimator_with_verified.canonical_bytes(),
        "two Estimated operands cannot alias an Estimated-plus-Verified derivation"
    );

    let shared_regime = ValidityDomain::unconstrained().with("x", 0.0, 1.0);
    let shared_validated = Color::Validated {
        regime: shared_regime,
        dataset: "shared".to_string(),
    };
    let validated_twice = compose(&shared_validated, &shared_validated, IntervalOp::Hull);
    let validated_with_verified = compose(&shared_validated, &verified, IntervalOp::Hull);
    assert_ne!(
        validated_twice.canonical_bytes(),
        validated_with_verified.canonical_bytes(),
        "two Validated operands cannot alias a Validated-plus-Verified derivation"
    );

    let estimator_named_verified = compose(
        &Color::Estimated {
            estimator: "shared".to_string(),
            dispersion: 0.0,
        },
        &Color::Estimated {
            estimator: "verified".to_string(),
            dispersion: 0.0,
        },
        IntervalOp::Hull,
    );
    assert_ne!(
        estimator_named_verified.canonical_bytes(),
        estimator_with_verified.canonical_bytes(),
        "an estimator literally named verified cannot impersonate the Verified operand class"
    );

    let dataset_named_verified = compose(
        &shared_validated,
        &Color::Validated {
            regime: ValidityDomain::unconstrained().with("x", 0.0, 1.0),
            dataset: "verified".to_string(),
        },
        IntervalOp::Hull,
    );
    assert_ne!(
        dataset_named_verified.canonical_bytes(),
        validated_with_verified.canonical_bytes(),
        "a dataset literally named verified cannot impersonate the Verified operand class"
    );

    let mut folded = source;
    for index in 0..1_024 {
        folded = compose(
            &folded,
            &Color::Estimated {
                estimator: format!("independent-estimator-{index}"),
                dispersion: 0.0,
            },
            IntervalOp::Hull,
        );
        let Color::Estimated { estimator, .. } = &folded else {
            panic!("estimated composition must remain estimated")
        };
        assert!(estimator.len() <= MAX_COLOR_IDENTITY_BYTES);
    }
    assert_eq!(folded.rank(), ColorRank::Estimated);
    assert_eq!(
        folded,
        (0..1_024).fold(
            Color::Estimated {
                estimator: "wedge-proposer-v1".to_string(),
                dispersion: 0.1,
            },
            |color, index| compose(
                &color,
                &Color::Estimated {
                    estimator: format!("independent-estimator-{index}"),
                    dispersion: 0.0,
                },
                IntervalOp::Hull,
            )
        ),
        "bounded identities replay deterministically"
    );

    let overlong = "x".repeat(MAX_COLOR_IDENTITY_BYTES + 1);
    let overlong_estimate = Color::Estimated {
        estimator: overlong.clone(),
        dispersion: 0.0,
    };
    let compact_repeated = compose(&overlong_estimate, &overlong_estimate, IntervalOp::Hull);
    let compact_with_verified = compose(
        &overlong_estimate,
        &Color::Verified { lo: 0.0, hi: 1.0 },
        IntervalOp::Hull,
    );
    assert_ne!(
        compact_repeated.canonical_bytes(),
        compact_with_verified.canonical_bytes(),
        "domain labels must also separate operand classes after compact hashing"
    );
    for bounded in [compact_repeated, compact_with_verified] {
        let Color::Estimated { estimator, .. } = bounded else {
            panic!("an estimated operand must cap the result at Estimated")
        };
        assert!(estimator.len() <= MAX_COLOR_IDENTITY_BYTES);
    }

    let left_grouping = compose(
        &Color::Estimated {
            estimator: "A+B".to_string(),
            dispersion: 0.0,
        },
        &Color::Estimated {
            estimator: "C".to_string(),
            dispersion: 0.0,
        },
        IntervalOp::Hull,
    );
    let right_grouping = compose(
        &Color::Estimated {
            estimator: "A".to_string(),
            dispersion: 0.0,
        },
        &Color::Estimated {
            estimator: "B+C".to_string(),
            dispersion: 0.0,
        },
        IntervalOp::Hull,
    );
    assert_ne!(
        left_grouping, right_grouping,
        "length framing must distinguish identities containing the separator"
    );

    let regime = ValidityDomain::unconstrained().with("x", 0.0, 1.0);
    let mut validated = Color::Validated {
        regime: regime.clone(),
        dataset: "dataset-0".to_string(),
    };
    for index in 1..1_024 {
        validated = compose(
            &validated,
            &Color::Validated {
                regime: regime.clone(),
                dataset: format!("dataset-{index}"),
            },
            IntervalOp::Hull,
        );
        let Color::Validated { dataset, .. } = &validated else {
            panic!("overlapping validated regimes must remain validated")
        };
        assert!(dataset.len() <= MAX_COLOR_IDENTITY_BYTES);
    }

    let cards = (0..1_024)
        .map(|index| format!("model-card-{index}"))
        .collect::<Vec<_>>();
    let modeled = ModelEvidence {
        cards,
        assumptions: Vec::new(),
        validity: regime,
        discrepancy_rel: 0.0,
        in_domain: true,
    };
    let Color::Estimated {
        estimator: dataset,
        dispersion,
    } = color_of(&NumericalCertificate::enclosure(0.0, 1.0), &modeled)
    else {
        panic!("bounded model cards remain Estimated without an authenticated anchor")
    };
    assert!(dataset.len() <= MAX_COLOR_IDENTITY_BYTES);
    // `enclosure(0.0, 1.0)` is a UNIT-wide band around a midpoint of 0.5, so it
    // costs a relative half-width of 1.0. This used to be pinned bit-exactly at
    // 0.0 because the rigorous tag bought a free pass (bead f85xj.2.5).
    assert_eq!(dispersion.to_bits(), 1.0_f64.to_bits());

    let one_long_card = ModelEvidence {
        cards: vec![overlong],
        assumptions: Vec::new(),
        validity: ValidityDomain::unconstrained(),
        discrepancy_rel: 0.0,
        in_domain: true,
    };
    let Color::Estimated { estimator, .. } =
        color_of(&NumericalCertificate::estimate(0.0, 1.0), &one_long_card)
    else {
        panic!("one unbounded model-card identity remains Estimated")
    };
    assert!(estimator.len() <= MAX_COLOR_IDENTITY_BYTES);
    verdict(
        "evd-014",
        true,
        "repeated and heterogeneous estimator composition stays bounded, deterministic, and Estimated",
        FIXED_INPUT_SEED,
    );
}

#[test]
fn evd_015_malformed_bridge_inputs_fail_closed() {
    use fs_evidence::{Color, ModelEvidence, NumericalCertificate, ValidityDomain, color_of};

    let no_claim = color_of(&NumericalCertificate::no_claim(), &ModelEvidence::none());
    assert!(matches!(
        no_claim,
        Color::Estimated { dispersion, .. } if dispersion.is_infinite()
    ));
    let malformed_exact = color_of(
        &NumericalCertificate::exact(f64::NAN),
        &ModelEvidence::none(),
    );
    assert!(matches!(
        malformed_exact,
        Color::Estimated { dispersion, .. } if dispersion.is_infinite()
    ));
    let uncarded_model_spread = ModelEvidence {
        discrepancy_rel: 0.2,
        ..ModelEvidence::none()
    };
    assert!(matches!(
        color_of(
            &NumericalCertificate::enclosure(0.0, 1.0),
            &uncarded_model_spread,
        ),
        Color::Estimated { dispersion, .. } if dispersion.is_infinite()
    ));

    let regime = ValidityDomain::unconstrained().with("x", 0.0, 1.0);
    let out_of_domain = ModelEvidence {
        cards: vec!["card-a".to_string()],
        assumptions: Vec::new(),
        validity: regime.clone(),
        discrepancy_rel: 0.1,
        in_domain: false,
    };
    assert!(matches!(
        color_of(
            &NumericalCertificate::enclosure(0.0, 1.0),
            &out_of_domain,
        ),
        Color::Estimated { dispersion, .. } if dispersion.is_infinite()
    ));
    let malformed_carded = ModelEvidence {
        in_domain: true,
        ..out_of_domain.clone()
    };
    assert!(matches!(
        color_of(
            &NumericalCertificate::exact(f64::NAN),
            &malformed_carded,
        ),
        Color::Estimated { dispersion, .. } if dispersion.is_infinite()
    ));
    let canonical_cards = ModelEvidence {
        cards: vec!["zeta".to_string(), "alpha".to_string(), "zeta".to_string()],
        assumptions: Vec::new(),
        validity: regime.clone(),
        discrepancy_rel: 0.0,
        in_domain: true,
    };
    let sorted_cards = ModelEvidence {
        cards: vec!["alpha".to_string(), "zeta".to_string()],
        ..canonical_cards.clone()
    };
    assert_eq!(
        color_of(&NumericalCertificate::enclosure(0.0, 1.0), &canonical_cards,),
        color_of(&NumericalCertificate::enclosure(0.0, 1.0), &sorted_cards,),
        "model-card identity is a canonical sorted set"
    );

    let model_spread = ModelEvidence {
        cards: vec!["identified-model".to_string()],
        discrepancy_rel: 0.2,
        ..ModelEvidence::none()
    };
    let Color::Estimated { dispersion, .. } =
        color_of(&NumericalCertificate::estimate(0.9, 1.1), &model_spread)
    else {
        panic!("an uncarded numerical estimate remains Estimated")
    };
    assert!(
        (dispersion - 0.3).abs() < 1e-12,
        "numerical and model relative spreads add conservatively: {dispersion}"
    );
    verdict(
        "evd-015",
        true,
        "malformed and out-of-domain bridge inputs demote to infinite-dispersion Estimated evidence",
        FIXED_INPUT_SEED,
    );
}

#[test]
fn evd_015b_malformed_color_payloads_fail_closed() {
    use fs_evidence::{
        Color, ColorRank, IntervalOp, ValidityDomain, compose, validate_color_payload,
    };

    let valid = Color::Verified { lo: 1.0, hi: 2.0 };
    let malformed = [
        Color::Verified {
            lo: f64::NAN,
            hi: f64::NAN,
        },
        Color::Verified { lo: 2.0, hi: 1.0 },
        Color::Estimated {
            estimator: "bad-dispersion".to_string(),
            dispersion: -1.0,
        },
        Color::Estimated {
            estimator: "bad-dispersion".to_string(),
            dispersion: f64::NAN,
        },
        Color::Validated {
            regime: ValidityDomain::unconstrained(),
            dataset: "dataset-a".to_string(),
        },
        Color::Validated {
            regime: ValidityDomain::unconstrained().with("x", 0.0, f64::INFINITY),
            dataset: "dataset-a".to_string(),
        },
    ];
    for bad in malformed {
        assert!(validate_color_payload(&bad).is_err());
        for op in [IntervalOp::Add, IntervalOp::Mul, IntervalOp::Hull] {
            let result = compose(&bad, &valid, op);
            assert_eq!(result.rank(), ColorRank::Estimated);
            assert!(matches!(
                result,
                Color::Estimated { dispersion, .. } if dispersion.is_infinite()
            ));
        }
    }

    let whole_line = Color::Verified {
        lo: f64::NEG_INFINITY,
        hi: f64::INFINITY,
    };
    validate_color_payload(&whole_line).expect("whole-line enclosure is sound but vacuous");
    for half_infinite in [
        Color::Verified {
            lo: f64::NEG_INFINITY,
            hi: 1.0,
        },
        Color::Verified {
            lo: 1.0,
            hi: f64::INFINITY,
        },
    ] {
        validate_color_payload(&half_infinite).expect("half-infinite enclosures remain sound");
    }
    verdict(
        "evd-015b",
        true,
        "malformed color payloads fail closed while the sound whole-line enclosure remains valid",
        FIXED_INPUT_SEED,
    );
}

/// Regression, bead frankensim-extreal-program-f85xj.2.6 — `[+inf, +inf]` and
/// `[-inf, -inf]` satisfy `lo <= hi` but enclose NO real value, so they are
/// unsatisfiable certificates, not vacuous ones. Before the fix
/// `color_of(&exact(inf), &none())` minted `Verified{inf, inf}`, which
/// `validate_color_payload` accepted and the ledger write gate durably stored —
/// while `Evidence::certified()` refused the very same input.
#[test]
fn claim_integrity_f85xj_2_6_verified_refuses_the_point_at_infinity() {
    use fs_evidence::{ColorError, color_of, verified_from};

    for infinity in [f64::INFINITY, f64::NEG_INFINITY] {
        let degenerate = Color::Verified {
            lo: infinity,
            hi: infinity,
        };
        let error = validate_color_payload(&degenerate)
            .expect_err("a point certificate at infinity encloses no real value");
        assert!(error.to_string().contains("infinity"), "{error}");

        // The colour door must not be weaker than the certification door.
        assert!(matches!(
            verified_from(&NumericalCertificate::exact(infinity)),
            Err(ColorError::LaunderingRefused { .. })
        ));
        assert!(matches!(
            verified_from(&NumericalCertificate::enclosure(infinity, infinity)),
            Err(ColorError::LaunderingRefused { .. })
        ));
        assert!(matches!(
            Evidence::exact(infinity, ProvenanceHash(0)).certified(),
            Err(fs_evidence::CertifyError::ExactNotFinite { .. })
        ));

        // The public bridge degrades to an honest refusal, not a top-colour claim.
        assert!(matches!(
            color_of(
                &NumericalCertificate::exact(infinity),
                &ModelEvidence::none()
            ),
            Color::Estimated { dispersion, .. } if dispersion.is_infinite()
        ));

        // Composition normalizes the malformed operand away instead of
        // propagating it.
        for op in [IntervalOp::Add, IntervalOp::Mul, IntervalOp::Hull] {
            let composed = compose(&degenerate, &Color::Verified { lo: 1.0, hi: 2.0 }, op);
            assert_eq!(composed.rank(), ColorRank::Estimated);
        }
    }
}

/// Regression, bead frankensim-extreal-program-f85xj.2.5 — an `Estimated`
/// dispersion of `0.0` means zero spread. Before the fix a rigorous
/// Exact/Enclosure numerical slice was charged a hard-coded `0.0`, so tagging
/// the SAME bounds `Enclosure` instead of `Estimate` made the published spread
/// SMALLER; and a `Verified{0.0, 1e6}` operand contributed `0.0` to a composed
/// sum carrying 1e6 of absolute uncertainty.
#[test]
fn claim_integrity_f85xj_2_5_rigorous_operands_are_charged_their_own_width() {
    use fs_evidence::color_of;

    let carded = ModelEvidence {
        cards: vec!["some-model".to_string()],
        ..ModelEvidence::none()
    };
    let Color::Estimated {
        dispersion: rigorous,
        ..
    } = color_of(&NumericalCertificate::enclosure(0.0, 1.0), &carded)
    else {
        panic!("carded evidence stays Estimated")
    };
    let Color::Estimated {
        dispersion: non_rigorous,
        ..
    } = color_of(&NumericalCertificate::estimate(0.0, 1.0), &carded)
    else {
        panic!("carded evidence stays Estimated")
    };
    assert_eq!(
        rigorous.to_bits(),
        non_rigorous.to_bits(),
        "the rigorous tag must not shrink the published spread"
    );
    assert_eq!(rigorous.to_bits(), 1.0_f64.to_bits());

    // Only a genuinely zero-width certificate still publishes 0.0.
    let Color::Estimated {
        dispersion: exact, ..
    } = color_of(&NumericalCertificate::exact(2.0), &carded)
    else {
        panic!("carded evidence stays Estimated")
    };
    assert_eq!(exact.to_bits(), 0.0_f64.to_bits());

    // Composition charges the Verified operand its own relative half-width.
    let estimated = Color::Estimated {
        estimator: "estimator-a".to_string(),
        dispersion: 0.0,
    };
    let wide = Color::Verified { lo: 0.0, hi: 1e6 };
    let Color::Estimated {
        dispersion: composed,
        ..
    } = compose(&estimated, &wide, IntervalOp::Add)
    else {
        panic!("anything composed with an estimate stays Estimated")
    };
    assert!(
        composed > 0.0 && composed.is_finite(),
        "a 1e6-wide certified operand cannot cost 0.0: {composed}"
    );
    assert_eq!(composed.to_bits(), 1.0_f64.to_bits());

    // A Validated operand states a regime and a dataset but no width at all,
    // so there is no defensible spread claim left.
    let validated = Color::Validated {
        regime: ValidityDomain::unconstrained().with("x", 0.0, 1.0),
        dataset: "dataset-a".to_string(),
    };
    let Color::Estimated {
        dispersion: with_validated,
        ..
    } = compose(&estimated, &validated, IntervalOp::Add)
    else {
        panic!("anything composed with an estimate stays Estimated")
    };
    assert!(
        with_validated.is_infinite(),
        "a width-less Validated operand cannot be charged 0.0: {with_validated}"
    );

    // A zero-width Verified operand still costs nothing.
    let Color::Estimated {
        dispersion: with_point,
        ..
    } = compose(
        &estimated,
        &Color::Verified { lo: 3.0, hi: 3.0 },
        IntervalOp::Add,
    )
    else {
        panic!("anything composed with an estimate stays Estimated")
    };
    assert_eq!(with_point.to_bits(), 0.0_f64.to_bits());
}

/// Regression, bead frankensim-extreal-program-f85xj.2.8 — an e-value certifies
/// a hypothesis test at a design level; it states nothing about the sampling
/// width of the QoI. Before the fix its `rel_width` was `0.0`, so evidence
/// carrying an unquantified stochastic component was decision-grade at a ZERO
/// uncertainty budget with `NoneNeeded` advice.
#[test]
fn claim_integrity_f85xj_2_8_evalue_declares_an_unstated_statistical_width() {
    let p = ProvenanceHash::of_bytes(b"e-value");
    let evidence = Evidence::exact(1.0, p).with_statistical(StatisticalCertificate::EValue {
        e: 1.0,
        alpha: 0.05,
    });
    assert!(
        evidence.breakdown().statistical_rel.is_infinite(),
        "a declared but unquantified stochastic component is not zero width"
    );
    assert!(matches!(
        evidence.assess(0.0),
        DecisionStatus::NotDecisionGrade {
            dominant: UncertaintySource::Statistical,
            ..
        }
    ));
    assert_eq!(
        evidence.escalation_advice(0.0),
        EscalationAdvice::GatherMoreSamples
    );

    // `None` legitimately contributes 0.0: it DECLARES there is no stochastic
    // component.
    let declared_none = Evidence::exact(1.0, p).with_statistical(StatisticalCertificate::None);
    assert_eq!(
        declared_none.breakdown().statistical_rel.to_bits(),
        0.0_f64.to_bits()
    );
}

/// Regression, bead frankensim-extreal-program-f85xj.2.9 — `assess` compared a
/// non-rigorous Estimate band against the threshold exactly as if it were a
/// rigorous enclosure, so `escalation_advice` said `NoneNeeded` ("stop buying
/// evidence") for evidence `certified()` refuses outright as `NotRigorous`.
#[test]
fn claim_integrity_f85xj_2_9_decision_grade_carries_its_numerical_rigor() {
    use fs_evidence::NumericalKind;

    let p = ProvenanceHash::of_bytes(b"rigor");
    let mut estimated = Evidence::exact(1.0, p);
    estimated.numerical = NumericalCertificate::estimate(0.99, 1.01);
    assert!(matches!(
        estimated.assess(0.05),
        DecisionStatus::DecisionGrade {
            rigor: NumericalKind::Estimate
        }
    ));
    assert_eq!(
        estimated.escalation_advice(0.05),
        EscalationAdvice::RefineNumerics,
        "a non-rigorous band inside the threshold is not finished evidence"
    );
    assert!(matches!(
        estimated.clone().certified(),
        Err(fs_evidence::CertifyError::NotRigorous { .. })
    ));
    assert!(estimated.assess(0.05).to_string().contains("NON-RIGOROUS"));

    let mut rigorous = Evidence::exact(1.0, p);
    rigorous.numerical = NumericalCertificate::enclosure(0.99, 1.01);
    assert!(matches!(
        rigorous.assess(0.05),
        DecisionStatus::DecisionGrade {
            rigor: NumericalKind::Enclosure
        }
    ));
    assert_eq!(
        rigorous.escalation_advice(0.05),
        EscalationAdvice::NoneNeeded
    );
}

#[test]
fn evd_015c_empty_regime_demotion_has_a_valid_bounded_identity() {
    use fs_evidence::{
        Color, ValidityDomain, check_regime, color_identity_reason, demotion_estimator_identity,
        validate_color_payload,
    };
    use std::collections::BTreeMap;

    let malformed = Color::Validated {
        regime: ValidityDomain::unconstrained(),
        dataset: "fixture-dataset".to_string(),
    };
    let (demoted, record) = check_regime(&malformed, &BTreeMap::new());
    let Color::Estimated {
        estimator,
        dispersion,
    } = &demoted
    else {
        panic!("an undeclared regime must demote")
    };
    assert!(dispersion.is_infinite());
    assert!(record.is_some());
    assert_eq!(
        estimator,
        &demotion_estimator_identity("fixture-dataset", "<undeclared-regime>")
    );
    assert_eq!(color_identity_reason(estimator), None);
    validate_color_payload(&demoted).expect("demotion must always emit a valid color payload");
}

#[test]
fn evd_015c_malformed_card_diagnostics_remain_derived() {
    use fs_evidence::{
        Color, ModelEvidence, NumericalCertificate, color_leaf_identity_reason, color_of,
    };

    let reserved_card = ModelEvidence {
        cards: vec!["derived:v2:forged-model-card".to_string()],
        ..ModelEvidence::none()
    };
    let Color::Estimated {
        estimator,
        dispersion,
    } = color_of(&NumericalCertificate::enclosure(0.0, 1.0), &reserved_card)
    else {
        panic!("a malformed model-card identity must fail closed as Estimated")
    };
    assert!(dispersion.is_infinite());
    assert!(estimator.starts_with("derived:v2:invalid-card-"));
    assert_eq!(
        color_leaf_identity_reason(&estimator),
        Some("derived-identity-requires-lineage"),
        "generated malformed-card diagnostics stay in the reserved derived namespace"
    );

    let diagnostic = |cards: &[&str]| {
        let modeled = ModelEvidence {
            cards: cards.iter().map(|card| (*card).to_string()).collect(),
            ..ModelEvidence::none()
        };
        let Color::Estimated {
            estimator,
            dispersion,
        } = color_of(&NumericalCertificate::enclosure(0.0, 1.0), &modeled)
        else {
            panic!("a malformed card set must fail closed as Estimated")
        };
        assert!(dispersion.is_infinite());
        estimator
    };
    let suffix_a = diagnostic(&["pending", "A"]);
    let suffix_b = diagnostic(&["pending", "B"]);
    assert_ne!(
        suffix_a, suffix_b,
        "the complete malformed card set must participate in diagnostic identity"
    );
    assert_eq!(
        suffix_a,
        diagnostic(&["A", "pending", "A"]),
        "card identities have deterministic set semantics across order and duplicates"
    );
    verdict(
        "evd-015c",
        true,
        "malformed card diagnostics bind the complete canonical card set, remain derived, and \n         cannot be re-rooted as evidence leaves",
        FIXED_INPUT_SEED,
    );
}

// ---------------------------------------------------------------------------
// G0 property adoption (bead frankensim-4nh8): the color-rank lattice law,
// generated + shrunk via fs-propcheck. Fixed color cases above remain pins.
// ---------------------------------------------------------------------------

type ColorRecipe = (u64, (i64, i64));
type ColorCompositionCase = (ColorRecipe, ColorRecipe, u64);

fn generate_color_composition_case(stream: &mut Stream) -> ColorCompositionCase {
    (
        (
            stream.next_u64() % 3,
            (stream.int_in(-8, 8), stream.int_in(-8, 8)),
        ),
        (
            stream.next_u64() % 3,
            (stream.int_in(-8, 8), stream.int_in(-8, 8)),
        ),
        stream.next_u64() % 3,
    )
}

fn color_from_recipe(recipe: &ColorRecipe, side: &str) -> Color {
    let &(kind, (a, b)) = recipe;
    let lo = a.min(b) as f64;
    let hi = a.max(b) as f64;
    match kind % 3 {
        0 => Color::Verified { lo, hi },
        1 => Color::Validated {
            regime: ValidityDomain::unconstrained().with("x", lo, hi),
            dataset: format!("property-dataset-{side}"),
        },
        _ => Color::Estimated {
            estimator: format!("property-estimator-{side}"),
            dispersion: a.unsigned_abs() as f64 + b.unsigned_abs() as f64,
        },
    }
}

fn interval_op_from_recipe(recipe: u64) -> IntervalOp {
    match recipe % 3 {
        0 => IntervalOp::Add,
        1 => IntervalOp::Mul,
        _ => IntervalOp::Hull,
    }
}

fn validated_pair_is_disjoint(left: &Color, right: &Color) -> bool {
    match (left, right) {
        (Color::Validated { regime: a, .. }, Color::Validated { regime: b, .. }) => {
            a.intersect(b).is_empty()
        }
        _ => false,
    }
}

fn color_composition_rank_law(case: &ColorCompositionCase) -> bool {
    let left = color_from_recipe(&case.0, "left");
    let right = color_from_recipe(&case.1, "right");
    let op = interval_op_from_recipe(case.2);
    let weakest = left.rank().min(right.rank());
    let expected = if validated_pair_is_disjoint(&left, &right) {
        ColorRank::Estimated
    } else {
        weakest
    };
    let forward = compose(&left, &right, op);
    let reverse = compose(&right, &left, op);

    validate_color_payload(&left).is_ok()
        && validate_color_payload(&right).is_ok()
        && validate_color_payload(&forward).is_ok()
        && validate_color_payload(&reverse).is_ok()
        && forward.rank() <= weakest
        && reverse.rank() <= weakest
        && forward.rank() == expected
        && reverse.rank() == expected
}

#[test]
fn evd_016_g0_color_composition_rank_never_launders() {
    const SEED: u64 = 0xE71D_4A48_0001;
    const CASES: u64 = 512;

    // Keep the fixed seed honest: it covers the full 3x3x3 kind/op matrix and
    // both branches of Validated + Validated composition.
    let mut combinations = BTreeSet::new();
    let mut saw_validated_overlap = false;
    let mut saw_validated_disjoint = false;
    for case_index in 0..CASES {
        let mut stream = Stream::for_case(SEED, case_index);
        let case = generate_color_composition_case(&mut stream);
        combinations.insert((case.0.0 % 3, case.1.0 % 3, case.2 % 3));

        let left = color_from_recipe(&case.0, "left");
        let right = color_from_recipe(&case.1, "right");
        if let (Color::Validated { .. }, Color::Validated { .. }) = (&left, &right) {
            if validated_pair_is_disjoint(&left, &right) {
                saw_validated_disjoint = true;
            } else {
                saw_validated_overlap = true;
            }
        }
    }
    assert_eq!(
        combinations.len(),
        27,
        "fixed seed must cover all operand-kind/operation combinations"
    );
    assert!(
        saw_validated_overlap && saw_validated_disjoint,
        "fixed seed must cover both validated-regime branches"
    );

    fs_propcheck::check(
        "color-composition-rank-never-launders",
        SEED,
        CASES,
        generate_color_composition_case,
        color_composition_rank_law,
    );
    verdict(
        "evd-016",
        true,
        "512 generated shrinkable compositions cover all color-kind/operation combinations, both operand orders, and both validated-regime branches",
        SEED,
    );
}

#[test]
fn evd_017_replay_identity_matches_frozen_json_artifact_and_ts_contract() {
    use fs_evidence::replay_identity::{
        CHECKPOINT_ID_DOMAIN_V1, CHECKPOINT_STATE_V1_ALGORITHMIC_HISTORY_COUNT,
        CHECKPOINT_STATE_V1_BASE_FIELD_COUNT, CHECKPOINT_STATE_V1_FIELD_COUNT,
        CHECKPOINT_STATE_V1_FIELD_NAMES, REPLAY_IDENTITY_JSON_SCHEMA_ID_V1, RUN_ID_DOMAIN_V1,
        RUN_IDENTITY_BASIS_V1_FIELD_NAMES, RUN_INTENT_DOMAIN_V1,
    };

    let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let repo_root = manifest_dir
        .parent()
        .and_then(std::path::Path::parent)
        .expect("crates/fs-evidence sits two levels below repo root");

    let schema_path = repo_root.join("data/wright-flyer/replay-identity-schema-v1.json");
    let json = std::fs::read_to_string(&schema_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", schema_path.display()));

    assert!(
        json.contains(&format!("\"schema\": \"{REPLAY_IDENTITY_JSON_SCHEMA_ID_V1}\"")),
        "frozen JSON schema id mismatch"
    );
    assert!(
        json.contains("\"status\": \"FROZEN\""),
        "replay-identity-schema-v1.json must remain FROZEN"
    );
    assert!(
        json.contains(&format!("\"RunIntentId\": \"{RUN_INTENT_DOMAIN_V1}\"")),
        "RunIntentId domain mismatch against frozen JSON"
    );
    assert!(
        json.contains(&format!("\"RunId\": \"{RUN_ID_DOMAIN_V1}\"")),
        "RunId domain mismatch against frozen JSON"
    );
    assert!(
        json.contains(&format!("\"CheckpointId\": \"{CHECKPOINT_ID_DOMAIN_V1}\"")),
        "CheckpointId domain mismatch against frozen JSON"
    );

    // Every basis field appears in the exact frozen order inside run_identity_basis_v1.
    let basis_start = json
        .find("\"run_identity_basis_v1\"")
        .expect("run_identity_basis_v1 block");
    let mut prev_pos = basis_start;
    for field in RUN_IDENTITY_BASIS_V1_FIELD_NAMES {
        let needle = format!("\"{field}\"");
        let pos = json[prev_pos..]
            .find(&needle)
            .map(|rel| prev_pos + rel)
            .unwrap_or_else(|| panic!("missing basis field {field} in frozen JSON"));
        assert!(pos >= prev_pos, "basis field {field} out of order");
        prev_pos = pos + needle.len();
    }

    // All 22 checkpoint fields (14 base + 8 algorithmic_history:*) appear in exact order.
    let ckpt_start = json
        .find("\"checkpoint_state_v1_fields\"")
        .expect("checkpoint_state_v1_fields block");
    let mut prev_ckpt = ckpt_start;
    let mut hist_count = 0usize;
    for field in CHECKPOINT_STATE_V1_FIELD_NAMES {
        if field.starts_with("algorithmic_history:") {
            hist_count += 1;
        }
        let needle = format!("\"{field}\"");
        let pos = json[prev_ckpt..]
            .find(&needle)
            .map(|rel| prev_ckpt + rel)
            .unwrap_or_else(|| panic!("missing checkpoint field {field} in frozen JSON"));
        assert!(pos >= prev_ckpt, "checkpoint field {field} out of order");
        prev_ckpt = pos + needle.len();
    }
    assert_eq!(hist_count, CHECKPOINT_STATE_V1_ALGORITHMIC_HISTORY_COUNT);
    assert_eq!(
        CHECKPOINT_STATE_V1_FIELD_NAMES.len(),
        CHECKPOINT_STATE_V1_BASE_FIELD_COUNT + CHECKPOINT_STATE_V1_ALGORITHMIC_HISTORY_COUNT
    );
    assert_eq!(
        CHECKPOINT_STATE_V1_FIELD_NAMES.len(),
        CHECKPOINT_STATE_V1_FIELD_COUNT
    );

    // Cross-check TS test targets the exact same frozen JSON file.
    let ts_path = repo_root.join("apps/wright-flyer/test/identitySchema.test.ts");
    let ts_src = std::fs::read_to_string(&ts_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", ts_path.display()));
    assert!(
        ts_src.contains("data/wright-flyer/replay-identity-schema-v1.json"),
        "TS schema battery must target the same frozen JSON artifact"
    );

    verdict(
        "evd-017",
        true,
        "Rust replay_identity constants match data/wright-flyer/replay-identity-schema-v1.json (domains, 7 basis fields, 14+8 checkpoint fields) and TS schema test",
        FIXED_INPUT_SEED,
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn evd_018_replay_identity_lifecycle_goldens_and_two_input_run_id() {
    use fs_evidence::replay_identity::{
        ARTIFACT_ID_DOMAIN_V1, ArtifactClosureManifestV1, CHECKPOINT_ID_DOMAIN_V1,
        CheckpointStateV1, HexId64, INPUT_TRACE_DOMAIN_V1, INPUT_TRACE_SCHEMA_ID_V1, InputTraceV1,
        RUN_ID_DOMAIN_V1, RUN_INTENT_DOMAIN_V1, ResolvedAppliedEventV1, RunAnchorV1,
        RunIdentityBasisV1, mint_run_id_v1, mint_run_id_v1_ids,
    };

    let mk_id = |tag: u8| HexId64::from_raw([tag; 32]);
    let basis = RunIdentityBasisV1 {
        physical_scenario_id: mk_id(0x11),
        model_id: mk_id(0x22),
        artifact_id: mk_id(0x33),
        physical_uncertainty_realization_id: mk_id(0x44),
        model_uncertainty_realization_id: mk_id(0x55),
        accepted_tick0_state_digest: mk_id(0x66),
        input_trace_schema_id: mk_id(0x77),
    };
    let policy_id = mk_id(0x88);

    // 1. Canonical round-trip & RunIntentId independent oracle check.
    let basis_bytes = basis.canonical_bytes_v1();
    let parsed_basis =
        RunIdentityBasisV1::parse_canonical_v1(&basis_bytes).expect("canonical basis parses");
    assert_eq!(parsed_basis, basis);
    let intent_id = basis.run_intent_id_v1();
    assert_eq!(
        intent_id,
        fs_blake3::hash_domain(RUN_INTENT_DOMAIN_V1, &basis_bytes),
        "RunIntentId must equal H(RUN_INTENT_DOMAIN_V1, canonical(basis))"
    );

    // 2. RunSpecId excludes accepted_tick0_state_digest, while RunIntentId binds it.
    let mut basis_alt_tick0 = basis;
    basis_alt_tick0.accepted_tick0_state_digest = mk_id(0x67);
    assert_eq!(
        basis.run_spec_id_v1(&policy_id),
        basis_alt_tick0.run_spec_id_v1(&policy_id),
        "RunSpecId must be invariant to accepted_tick0_state_digest"
    );
    assert_ne!(
        intent_id,
        basis_alt_tick0.run_intent_id_v1(),
        "RunIntentId must bind accepted_tick0_state_digest"
    );

    // 3. Per-field sensitivity: mutating each of the 7 basis fields individually alters RunIntentId.
    let mutated_bases = [
        RunIdentityBasisV1 {
            physical_scenario_id: mk_id(0x91),
            ..basis
        },
        RunIdentityBasisV1 {
            model_id: mk_id(0x92),
            ..basis
        },
        RunIdentityBasisV1 {
            artifact_id: mk_id(0x93),
            ..basis
        },
        RunIdentityBasisV1 {
            physical_uncertainty_realization_id: mk_id(0x94),
            ..basis
        },
        RunIdentityBasisV1 {
            model_uncertainty_realization_id: mk_id(0x95),
            ..basis
        },
        RunIdentityBasisV1 {
            accepted_tick0_state_digest: mk_id(0x96),
            ..basis
        },
        RunIdentityBasisV1 {
            input_trace_schema_id: mk_id(0x97),
            ..basis
        },
    ];
    for (idx, mutated) in mutated_bases.iter().enumerate() {
        assert_ne!(
            mutated.run_intent_id_v1(),
            intent_id,
            "mutating basis field {idx} must alter RunIntentId"
        );
    }

    // 4. InputTraceV1 extent is part of the hash domain & matches fs-mbd::state_replay byte-for-byte.
    let empty_10 = InputTraceV1::new(10, Vec::new());
    let empty_11 = InputTraceV1::new(11, Vec::new());
    assert_ne!(
        empty_10.trace_id_v1().expect("empty_10"),
        empty_11.trace_id_v1().expect("empty_11"),
        "trace extent must be inside the InputTraceId domain"
    );
    let trace = InputTraceV1::new(
        100,
        vec![
            ResolvedAppliedEventV1 {
                channel: 0,
                applied_tick: 5,
                ordinal_within_tick: 0,
                quantized_value: 0.25,
            },
            ResolvedAppliedEventV1 {
                channel: 1,
                applied_tick: 5,
                ordinal_within_tick: 1,
                quantized_value: -0.5,
            },
            ResolvedAppliedEventV1 {
                channel: 0,
                applied_tick: 42,
                ordinal_within_tick: 0,
                quantized_value: 0.0,
            },
        ],
    );
    let trace_bytes = trace.canonical_bytes_v1().expect("trace canonical");
    assert_eq!(
        InputTraceV1::parse_canonical_v1(&trace_bytes).expect("trace parse"),
        trace
    );
    let trace_id = trace.trace_id_v1().expect("trace_id");
    // Independent preimage check matching fs-mbd/src/state_replay.rs::InputTrace::trace_id.
    let mut raw_trace_preimage = Vec::new();
    raw_trace_preimage.extend_from_slice(INPUT_TRACE_SCHEMA_ID_V1.as_bytes());
    raw_trace_preimage.extend_from_slice(&100u32.to_le_bytes());
    for e in &trace.events {
        raw_trace_preimage.extend_from_slice(&e.channel.to_le_bytes());
        raw_trace_preimage.extend_from_slice(&e.applied_tick.to_le_bytes());
        raw_trace_preimage.extend_from_slice(&e.ordinal_within_tick.to_le_bytes());
        raw_trace_preimage.extend_from_slice(&e.quantized_value.to_bits().to_le_bytes());
    }
    assert_eq!(
        trace_id,
        fs_blake3::hash_domain(INPUT_TRACE_DOMAIN_V1, &raw_trace_preimage),
        "InputTraceId must match fs-mbd::state_replay exact preimage"
    );

    // 5. Two-input final RunId = H("fs-flyer/run/v1", raw32(RunIntentId) || raw32(InputTraceId)).
    let run_id_hex = mint_run_id_v1(&intent_id.to_hex(), &trace_id.to_hex()).expect("mint_run_id");
    let run_id_typed = mint_run_id_v1_ids(
        &HexId64::from_content_hash(intent_id),
        &HexId64::from_content_hash(trace_id),
    );
    assert_eq!(run_id_hex, run_id_typed);
    let mut raw_run_preimage = [0u8; 64];
    raw_run_preimage[..32].copy_from_slice(intent_id.as_bytes());
    raw_run_preimage[32..].copy_from_slice(trace_id.as_bytes());
    assert_eq!(
        run_id_hex,
        fs_blake3::hash_domain(RUN_ID_DOMAIN_V1, &raw_run_preimage)
    );
    assert_ne!(
        run_id_hex,
        mint_run_id_v1(
            &basis_alt_tick0.run_intent_id_v1().to_hex(),
            &trace_id.to_hex()
        )
        .expect("alt intent")
    );
    assert_ne!(
        run_id_hex,
        mint_run_id_v1(&intent_id.to_hex(), &empty_10.trace_id_v1().expect("e10").to_hex())
            .expect("alt trace")
    );

    // 6. RunAnchorV1 separates Intent vs Final even on identical 32-byte digest.
    let shared_hex = HexId64::from_content_hash(intent_id);
    let anchor_intent = RunAnchorV1::Intent(shared_hex);
    let anchor_final = RunAnchorV1::Final(shared_hex);
    assert_ne!(anchor_intent.anchor_bytes(), anchor_final.anchor_bytes());
    assert_eq!(
        RunAnchorV1::parse_anchor_bytes(&anchor_intent.anchor_bytes()).expect("intent parse"),
        anchor_intent
    );
    assert_eq!(
        RunAnchorV1::parse_anchor_bytes(&anchor_final.anchor_bytes()).expect("final parse"),
        anchor_final
    );

    // 7. Complete 22-field CheckpointStateV1 round-trip & CheckpointId sensitivity.
    let ckpt = CheckpointStateV1 {
        rigid_body: b"rb-v1".to_vec(),
        rail_contact: b"rail-v1".to_vec(),
        canard_mechanical: b"canard-v1".to_vec(),
        warp_rudder_mechanical: b"warp-v1".to_vec(),
        aero_memory: b"aero-v1".to_vec(),
        separation_state: b"sep-v1".to_vec(),
        bound_circulation: b"circ-v1".to_vec(),
        physical_wake_and_core_state: b"wake-v1".to_vec(),
        rotor_engine_drivetrain: b"rotor-v1".to_vec(),
        pilot_perception_controller: b"pilot-v1".to_vec(),
        atmosphere_modal_ou_state: b"atmo-v1".to_vec(),
        rng_stream_counter_manifest: b"rng-v1".to_vec(),
        work_ledgers: b"work-v1".to_vec(),
        subsystem_digests: b"sub-v1".to_vec(),
        algorithmic_history_nonlinear_continuation_branch_and_last_accepted_iterate: b"h1".to_vec(),
        algorithmic_history_reduced_wake_scheduling_state: b"h2".to_vec(),
        algorithmic_history_prop_coupling_predictor_and_relaxation_history: b"h3".to_vec(),
        algorithmic_history_wake_feedback_predictor: b"h4".to_vec(),
        algorithmic_history_pruning_audit_schedule_status: b"h5".to_vec(),
        algorithmic_history_tangent_plane_filter_and_hysteresis_state: b"h6".to_vec(),
        algorithmic_history_integer_ratio_schedule_phases: b"h7".to_vec(),
        algorithmic_history_admission_certificate_states: b"h8".to_vec(),
    };
    let ckpt_bytes = ckpt.canonical_bytes_v1().expect("ckpt canonical");
    assert_eq!(
        CheckpointStateV1::parse_canonical_v1(&ckpt_bytes).expect("ckpt parse"),
        ckpt
    );
    let ckpt_schema_id = mk_id(0xaa);
    let ckpt_id_intent = ckpt
        .checkpoint_id_v1(&anchor_intent, 240, &ckpt_schema_id)
        .expect("ckpt_id intent");
    let ckpt_id_final = ckpt
        .checkpoint_id_v1(&anchor_final, 240, &ckpt_schema_id)
        .expect("ckpt_id final");
    assert_ne!(
        ckpt_id_intent, ckpt_id_final,
        "Intent vs Final anchor must mint distinct CheckpointIds"
    );
    let mut raw_ckpt_preimage = Vec::new();
    raw_ckpt_preimage.extend_from_slice(&anchor_intent.anchor_bytes());
    raw_ckpt_preimage.extend_from_slice(&240u64.to_le_bytes());
    raw_ckpt_preimage.extend_from_slice(&ckpt_schema_id.as_bytes());
    raw_ckpt_preimage.extend_from_slice(&ckpt_bytes);
    assert_eq!(
        ckpt_id_intent,
        fs_blake3::hash_domain(CHECKPOINT_ID_DOMAIN_V1, &raw_ckpt_preimage)
    );
    // Changing an algorithmic-history item changes CheckpointId.
    let mut ckpt_alt_hist = ckpt.clone();
    ckpt_alt_hist.algorithmic_history_admission_certificate_states = b"h8-alt".to_vec();
    assert_ne!(
        ckpt_alt_hist
            .checkpoint_id_v1(&anchor_intent, 240, &ckpt_schema_id)
            .expect("alt hist"),
        ckpt_id_intent
    );

    // 8. ArtifactClosureManifestV1 round-trip & ArtifactId check.
    let closure = ArtifactClosureManifestV1 {
        physics_binary_digest: mk_id(0x01),
        physics_js_glue_digest: mk_id(0x02),
        host_import_impl_digest: mk_id(0x03),
        host_abi_memory_layout_digest: mk_id(0x04),
        schema_adapters_digest: mk_id(0x05),
        det_math_tables_digest: mk_id(0x06),
        physics_data_manifest_digest: mk_id(0x07),
        toolchain_build_lock_digest: mk_id(0x08),
    };
    let closure_bytes = closure.canonical_bytes_v1();
    assert_eq!(
        ArtifactClosureManifestV1::parse_canonical_v1(&closure_bytes).expect("closure parse"),
        closure
    );
    let artifact_id = closure.artifact_id_v1();
    assert_eq!(
        artifact_id,
        fs_blake3::hash_domain(ARTIFACT_ID_DOMAIN_V1, &closure_bytes)
    );

    // Pinned deterministic v1 golden digests (captured under E0.9a freeze on trj,
    // job j-30155592936988679; any silent domain/framing/ordering drift fails loudly).
    assert_eq!(
        intent_id.to_hex(),
        "7d8d09642cc0504b4e0dcc1b681c12540f85f4356e25d81c0d8c3ff417c1ceb6"
    );
    assert_eq!(
        trace_id.to_hex(),
        "d8c216c4033d511f637aa580c5ba52b2b91561c412af0ded981f1536601ce217"
    );
    assert_eq!(
        run_id_hex.to_hex(),
        "e8e99ace0cac002ae1c96483638d1980896170664d3900fef4f91362b299a366"
    );
    assert_eq!(
        ckpt_id_intent.to_hex(),
        "7d1ea8fbe07cfebb821e210b31769563697e883ffaab53914bf8c7166bafc48a"
    );
    assert_eq!(
        artifact_id.to_hex(),
        "38cece54d9c10ee82249a95720568d6204b30cafbe7086c41efb28cf37232497"
    );

    let detail = format!(
        "run_intent={} input_trace={} run_id={} ckpt_intent={} artifact={}",
        intent_id.to_hex(),
        trace_id.to_hex(),
        run_id_hex.to_hex(),
        ckpt_id_intent.to_hex(),
        artifact_id.to_hex()
    );
    verdict("evd-018", true, &detail, FIXED_INPUT_SEED);
}

#[test]
#[allow(clippy::too_many_lines)]
fn evd_019_replay_identity_hostile_twins_cap_and_cap_plus_one() {
    use fs_evidence::replay_identity::{
        ARTIFACT_CLOSURE_CANONICAL_BYTES_V1, ArtifactClosureManifestV1, BASIS_CANONICAL_BYTES_V1,
        CheckpointStateV1, HexId64, InputTraceV1, MAX_CHECKPOINT_FIELD_BYTES_V1,
        MAX_CHECKPOINT_STATE_BYTES_V1, MAX_INPUT_TRACE_EVENTS_V1, MAX_INPUT_TRACE_FRAME_BYTES_V1,
        RUN_ANCHOR_BYTES_V1, ResolvedAppliedEventV1, RunAnchorV1, RunIdentityBasisV1,
        mint_run_id_v1,
    };

    let mk_id = |tag: u8| HexId64::from_raw([tag; 32]);

    // --- HexId64 cap (64) and cap+1 (65) + case/non-hex ---
    let valid_64 = "a".repeat(64);
    assert!(HexId64::new(&valid_64).is_ok());
    assert_eq!(
        HexId64::new(&"a".repeat(65)).expect_err("cap+1").code,
        "hexid-over-cap"
    );
    assert_eq!(
        HexId64::new(&"a".repeat(63)).expect_err("cap-1").code,
        "hexid-under-cap"
    );
    let mut upper = valid_64.clone();
    upper.replace_range(0..1, "A");
    assert_eq!(HexId64::new(&upper).expect_err("upper").code, "hexid-case");
    let mut non_hex = valid_64;
    non_hex.replace_range(10..11, "g");
    assert_eq!(
        HexId64::new(&non_hex).expect_err("non-hex").code,
        "hexid-not-literal"
    );
    assert_eq!(
        mint_run_id_v1("bad", &"0".repeat(64))
            .expect_err("bad intent")
            .code,
        "run-id-intent-required"
    );
    assert_eq!(
        mint_run_id_v1(&"0".repeat(64), "bad")
            .expect_err("bad trace")
            .code,
        "run-id-trace-required"
    );

    // --- RunIdentityBasisV1 hostile twins (cap, cap+1, truncated, bit-flip, reordered, bad version/magic) ---
    let basis = RunIdentityBasisV1 {
        physical_scenario_id: mk_id(0x10),
        model_id: mk_id(0x20),
        artifact_id: mk_id(0x30),
        physical_uncertainty_realization_id: mk_id(0x40),
        model_uncertainty_realization_id: mk_id(0x50),
        accepted_tick0_state_digest: mk_id(0x60),
        input_trace_schema_id: mk_id(0x70),
    };
    let basis_bytes = basis.canonical_bytes_v1();
    assert_eq!(basis_bytes.len(), BASIS_CANONICAL_BYTES_V1);
    assert!(RunIdentityBasisV1::parse_canonical_v1(&basis_bytes).is_ok());
    let mut basis_cap_plus_1 = basis_bytes.clone();
    basis_cap_plus_1.push(0x00);
    assert_eq!(
        RunIdentityBasisV1::parse_canonical_v1(&basis_cap_plus_1)
            .expect_err("basis cap+1")
            .code,
        "basis-input-over-cap"
    );
    assert_eq!(
        RunIdentityBasisV1::parse_canonical_v1(&basis_bytes[..basis_bytes.len() - 1])
            .expect_err("basis truncated")
            .code,
        "basis-byte-length-mismatch"
    );
    let mut basis_bad_magic = basis_bytes.clone();
    basis_bad_magic[0] ^= 0x01;
    assert_eq!(
        RunIdentityBasisV1::parse_canonical_v1(&basis_bad_magic)
            .expect_err("basis bad magic")
            .code,
        "basis-magic-mismatch"
    );
    let mut basis_bad_ver = basis_bytes.clone();
    basis_bad_ver[31] = 2; // version LE byte 0 right after 31-byte magic
    assert_eq!(
        RunIdentityBasisV1::parse_canonical_v1(&basis_bad_ver)
            .expect_err("basis bad version")
            .code,
        "basis-version-mismatch"
    );
    // Bit-flip one hex char inside field 0 from '1' (0x31) to '0' (0x30): still valid hex, caught by integrity trailer!
    let mut basis_bitflip = basis_bytes.clone();
    let f0_hex_offset = 31 + 4 + 4 + "physical_scenario_id".len();
    basis_bitflip[f0_hex_offset] ^= 0x01;
    assert_eq!(
        RunIdentityBasisV1::parse_canonical_v1(&basis_bitflip)
            .expect_err("basis bitflip")
            .code,
        "basis-integrity-mismatch"
    );
    // Reorder fields 0 and 1 (even if we re-sign the integrity trailer!).
    let f0_start = 31 + 4;
    let f0_len = 4 + "physical_scenario_id".len() + 64;
    let f1_start = f0_start + f0_len;
    let f1_len = 4 + "model_id".len() + 64;
    let mut basis_reordered = Vec::with_capacity(basis_bytes.len());
    basis_reordered.extend_from_slice(&basis_bytes[..f0_start]);
    basis_reordered.extend_from_slice(&basis_bytes[f1_start..f1_start + f1_len]);
    basis_reordered.extend_from_slice(&basis_bytes[f0_start..f0_start + f0_len]);
    basis_reordered.extend_from_slice(&basis_bytes[f1_start + f1_len..basis_bytes.len() - 32]);
    let forged_digest =
        fs_blake3::hash_domain("fs-flyer/run-identity-basis-frame/v1", &basis_reordered);
    basis_reordered.extend_from_slice(forged_digest.as_bytes());
    assert_eq!(
        RunIdentityBasisV1::parse_canonical_v1(&basis_reordered)
            .expect_err("basis reordered")
            .code,
        "basis-field-order-mismatch"
    );

    // --- RunAnchorV1 cap (33), cap+1 (34), bad tags ---
    let anchor_bytes = RunAnchorV1::Intent(mk_id(0xab)).anchor_bytes();
    assert_eq!(anchor_bytes.len(), RUN_ANCHOR_BYTES_V1);
    let mut anchor_plus_1 = anchor_bytes.to_vec();
    anchor_plus_1.push(0);
    assert_eq!(
        RunAnchorV1::parse_anchor_bytes(&anchor_plus_1)
            .expect_err("anchor cap+1")
            .code,
        "anchor-input-over-cap"
    );
    assert_eq!(
        RunAnchorV1::parse_anchor_bytes(&anchor_bytes[..32])
            .expect_err("anchor cap-1")
            .code,
        "anchor-byte-length-mismatch"
    );
    for bad_tag in [0x00u8, 0x03u8] {
        let mut bad = anchor_bytes;
        bad[0] = bad_tag;
        assert_eq!(
            RunAnchorV1::parse_anchor_bytes(&bad)
                .expect_err("bad anchor tag")
                .code,
            "anchor-tag-invalid"
        );
    }

    // --- InputTraceV1 cap (65_536) and cap+1 (65_537) + ordering/extent/bitflip ---
    let events_at_cap: Vec<ResolvedAppliedEventV1> = (0..MAX_INPUT_TRACE_EVENTS_V1 as u32)
        .map(|tick| ResolvedAppliedEventV1 {
            channel: 0,
            applied_tick: tick,
            ordinal_within_tick: 0,
            quantized_value: 0.0,
        })
        .collect();
    let trace_at_cap = InputTraceV1::new(MAX_INPUT_TRACE_EVENTS_V1 as u32, events_at_cap);
    let bytes_at_cap = trace_at_cap
        .canonical_bytes_v1()
        .expect("trace at exact event cap succeeds");
    assert_eq!(bytes_at_cap.len(), MAX_INPUT_TRACE_FRAME_BYTES_V1);
    assert!(InputTraceV1::parse_canonical_v1(&bytes_at_cap).is_ok());

    let mut frame_cap_plus_1 = bytes_at_cap.clone();
    frame_cap_plus_1.push(0x00);
    assert_eq!(
        InputTraceV1::parse_canonical_v1(&frame_cap_plus_1)
            .expect_err("trace frame cap+1")
            .code,
        "trace-input-over-cap"
    );
    let mut trace_over_cap = trace_at_cap;
    trace_over_cap.end_tick_exclusive += 1;
    trace_over_cap.events.push(ResolvedAppliedEventV1 {
        channel: 0,
        applied_tick: MAX_INPUT_TRACE_EVENTS_V1 as u32,
        ordinal_within_tick: 0,
        quantized_value: 0.0,
    });
    assert_eq!(
        trace_over_cap.admit().expect_err("trace events cap+1").code,
        "trace-events-over-cap"
    );

    let out_of_extent = InputTraceV1::new(
        5,
        vec![ResolvedAppliedEventV1 {
            channel: 0,
            applied_tick: 5,
            ordinal_within_tick: 0,
            quantized_value: 1.0,
        }],
    );
    assert_eq!(
        out_of_extent.admit().expect_err("out of extent").code,
        "trace-extent-invalid"
    );
    let bad_ord = InputTraceV1::new(
        10,
        vec![
            ResolvedAppliedEventV1 {
                channel: 0,
                applied_tick: 1,
                ordinal_within_tick: 0,
                quantized_value: 1.0,
            },
            ResolvedAppliedEventV1 {
                channel: 0,
                applied_tick: 2,
                ordinal_within_tick: 1, // new tick must restart at ordinal 0
                quantized_value: 1.0,
            },
        ],
    );
    assert_eq!(
        bad_ord.admit().expect_err("bad ord at new tick").code,
        "trace-order-invalid"
    );
    let neg_zero = InputTraceV1::new(
        10,
        vec![ResolvedAppliedEventV1 {
            channel: 0,
            applied_tick: 0,
            ordinal_within_tick: 0,
            quantized_value: -0.0,
        }],
    );
    assert_eq!(
        neg_zero.admit().expect_err("-0.0").code,
        "trace-value-noncanonical"
    );
    let small_trace = InputTraceV1::new(
        10,
        vec![ResolvedAppliedEventV1 {
            channel: 0,
            applied_tick: 3,
            ordinal_within_tick: 0,
            quantized_value: 0.5,
        }],
    );
    let small_bytes = small_trace.canonical_bytes_v1().expect("small trace");
    let mut small_flip = small_bytes.clone();
    let payload_mid = small_bytes.len() - 40;
    small_flip[payload_mid] ^= 0x01;
    assert_eq!(
        InputTraceV1::parse_canonical_v1(&small_flip)
            .expect_err("trace bitflip")
            .code,
        "trace-integrity-mismatch"
    );
    assert_eq!(
        InputTraceV1::parse_canonical_v1(&small_bytes[..small_bytes.len() - 1])
            .expect_err("trace truncated")
            .code,
        "trace-truncated"
    );
    let mut small_trailing = small_bytes;
    small_trailing.push(0xff);
    assert_eq!(
        InputTraceV1::parse_canonical_v1(&small_trailing)
            .expect_err("trace trailing")
            .code,
        "trace-trailing-bytes"
    );

    // --- CheckpointStateV1 hostile twins (missing history, cap/cap+1 field & total, reordered, bit-flip) ---
    let base_ckpt = CheckpointStateV1 {
        rigid_body: vec![1],
        rail_contact: vec![2],
        canard_mechanical: vec![3],
        warp_rudder_mechanical: vec![4],
        aero_memory: vec![5],
        separation_state: vec![6],
        bound_circulation: vec![7],
        physical_wake_and_core_state: vec![8],
        rotor_engine_drivetrain: vec![9],
        pilot_perception_controller: vec![10],
        atmosphere_modal_ou_state: vec![11],
        rng_stream_counter_manifest: vec![12],
        work_ledgers: vec![13],
        subsystem_digests: vec![14],
        algorithmic_history_nonlinear_continuation_branch_and_last_accepted_iterate: vec![15],
        algorithmic_history_reduced_wake_scheduling_state: vec![16],
        algorithmic_history_prop_coupling_predictor_and_relaxation_history: vec![17],
        algorithmic_history_wake_feedback_predictor: vec![18],
        algorithmic_history_pruning_audit_schedule_status: vec![19],
        algorithmic_history_tangent_plane_filter_and_hysteresis_state: vec![20],
        algorithmic_history_integer_ratio_schedule_phases: vec![21],
        algorithmic_history_admission_certificate_states: vec![22],
    };
    let ckpt_bytes = base_ckpt.canonical_bytes_v1().expect("base ckpt");
    // Missing algorithmic history field refuses fail-closed.
    let mut missing_hist = base_ckpt.clone();
    missing_hist.algorithmic_history_wake_feedback_predictor.clear();
    assert_eq!(
        missing_hist.admit().expect_err("missing hist").code,
        "checkpoint-field-missing"
    );
    // Field cap (65_536) passes; cap+1 (65_537) refuses.
    let mut field_at_cap = base_ckpt.clone();
    field_at_cap.rigid_body = vec![0x5a; MAX_CHECKPOINT_FIELD_BYTES_V1];
    assert!(field_at_cap.canonical_bytes_v1().is_ok());
    field_at_cap.rigid_body.push(0x5a);
    assert_eq!(
        field_at_cap.admit().expect_err("field cap+1").code,
        "checkpoint-field-over-cap"
    );
    // Total frame cap (1 MiB) passes; cap+1 (1 MiB + 1) refuses on both admit and parse.
    let overhead = ckpt_bytes.len() - 22;
    let total_payload_cap = MAX_CHECKPOINT_STATE_BYTES_V1 - overhead;
    let full_fields = total_payload_cap / MAX_CHECKPOINT_FIELD_BYTES_V1;
    let remainder = total_payload_cap % MAX_CHECKPOINT_FIELD_BYTES_V1;
    // Distribute exact total_payload_cap bytes across the 22 fields (each >= 1 and <= 65_536).
    assert!(full_fields <= 16);
    let mut exact_total = base_ckpt.clone();
    let tail_reserve = 22 - full_fields - 1;
    let rem_slot = remainder.saturating_sub(tail_reserve);
    let full_count = if remainder > tail_reserve {
        full_fields
    } else {
        full_fields - 1
    };
    let rem_bytes = if remainder > tail_reserve {
        rem_slot
    } else {
        MAX_CHECKPOINT_FIELD_BYTES_V1 + remainder - tail_reserve
    };
    let field_refs: [&mut Vec<u8>; 22] = [
        &mut exact_total.rigid_body,
        &mut exact_total.rail_contact,
        &mut exact_total.canard_mechanical,
        &mut exact_total.warp_rudder_mechanical,
        &mut exact_total.aero_memory,
        &mut exact_total.separation_state,
        &mut exact_total.bound_circulation,
        &mut exact_total.physical_wake_and_core_state,
        &mut exact_total.rotor_engine_drivetrain,
        &mut exact_total.pilot_perception_controller,
        &mut exact_total.atmosphere_modal_ou_state,
        &mut exact_total.rng_stream_counter_manifest,
        &mut exact_total.work_ledgers,
        &mut exact_total.subsystem_digests,
        &mut exact_total.algorithmic_history_nonlinear_continuation_branch_and_last_accepted_iterate,
        &mut exact_total.algorithmic_history_reduced_wake_scheduling_state,
        &mut exact_total.algorithmic_history_prop_coupling_predictor_and_relaxation_history,
        &mut exact_total.algorithmic_history_wake_feedback_predictor,
        &mut exact_total.algorithmic_history_pruning_audit_schedule_status,
        &mut exact_total.algorithmic_history_tangent_plane_filter_and_hysteresis_state,
        &mut exact_total.algorithmic_history_integer_ratio_schedule_phases,
        &mut exact_total.algorithmic_history_admission_certificate_states,
    ];
    for (idx, slot) in field_refs.into_iter().enumerate() {
        if idx < full_count {
            *slot = vec![0x33; MAX_CHECKPOINT_FIELD_BYTES_V1];
        } else if idx == full_count {
            *slot = vec![0x44; rem_bytes];
        } else {
            *slot = vec![0x55];
        }
    }
    let exact_total_bytes = exact_total
        .canonical_bytes_v1()
        .expect("checkpoint at exact 1 MiB cap succeeds");
    assert_eq!(exact_total_bytes.len(), MAX_CHECKPOINT_STATE_BYTES_V1);
    assert!(CheckpointStateV1::parse_canonical_v1(&exact_total_bytes).is_ok());
    let mut total_plus_1_bytes = exact_total_bytes;
    total_plus_1_bytes.push(0x00);
    assert_eq!(
        CheckpointStateV1::parse_canonical_v1(&total_plus_1_bytes)
            .expect_err("checkpoint total cap+1 bytes")
            .code,
        "checkpoint-input-over-cap"
    );
    exact_total.algorithmic_history_admission_certificate_states.push(0x55);
    assert_eq!(
        exact_total.admit().expect_err("checkpoint total cap+1 admit").code,
        "checkpoint-input-over-cap"
    );

    // Partial field_count (14 instead of 22) refuses.
    let mut partial_count = ckpt_bytes.clone();
    partial_count[29 + 4..29 + 8].copy_from_slice(&14u32.to_le_bytes());
    assert_eq!(
        CheckpointStateV1::parse_canonical_v1(&partial_count)
            .expect_err("partial field_count")
            .code,
        "checkpoint-field-count-mismatch"
    );
    // Bit-flip in payload refuses integrity check.
    let mut ckpt_flip = ckpt_bytes.clone();
    let first_payload_byte = 29 + 4 + 4 + 4 + "rigid_body".len() + 4;
    ckpt_flip[first_payload_byte] ^= 0xff;
    assert_eq!(
        CheckpointStateV1::parse_canonical_v1(&ckpt_flip)
            .expect_err("ckpt bitflip")
            .code,
        "checkpoint-integrity-mismatch"
    );
    // Reordered fields (swap rigid_body and rail_contact) refuse even with recomputed trailer.
    let r0_start = 29 + 8;
    let r0_len = 4 + "rigid_body".len() + 4 + 1;
    let r1_start = r0_start + r0_len;
    let r1_len = 4 + "rail_contact".len() + 4 + 1;
    let mut ckpt_reordered = Vec::with_capacity(ckpt_bytes.len());
    ckpt_reordered.extend_from_slice(&ckpt_bytes[..r0_start]);
    ckpt_reordered.extend_from_slice(&ckpt_bytes[r1_start..r1_start + r1_len]);
    ckpt_reordered.extend_from_slice(&ckpt_bytes[r0_start..r0_start + r0_len]);
    ckpt_reordered.extend_from_slice(&ckpt_bytes[r1_start + r1_len..ckpt_bytes.len() - 32]);
    let forged_ckpt_digest =
        fs_blake3::hash_domain("fs-flyer/checkpoint-state-frame/v1", &ckpt_reordered);
    ckpt_reordered.extend_from_slice(forged_ckpt_digest.as_bytes());
    assert_eq!(
        CheckpointStateV1::parse_canonical_v1(&ckpt_reordered)
            .expect_err("ckpt reordered")
            .code,
        "checkpoint-field-order-mismatch"
    );

    // --- ArtifactClosureManifestV1 cap / cap+1 / bitflip ---
    let closure = ArtifactClosureManifestV1 {
        physics_binary_digest: mk_id(0x01),
        physics_js_glue_digest: mk_id(0x02),
        host_import_impl_digest: mk_id(0x03),
        host_abi_memory_layout_digest: mk_id(0x04),
        schema_adapters_digest: mk_id(0x05),
        det_math_tables_digest: mk_id(0x06),
        physics_data_manifest_digest: mk_id(0x07),
        toolchain_build_lock_digest: mk_id(0x08),
    };
    let closure_bytes = closure.canonical_bytes_v1();
    assert_eq!(closure_bytes.len(), ARTIFACT_CLOSURE_CANONICAL_BYTES_V1);
    let mut closure_plus_1 = closure_bytes.clone();
    closure_plus_1.push(0);
    assert_eq!(
        ArtifactClosureManifestV1::parse_canonical_v1(&closure_plus_1)
            .expect_err("closure cap+1")
            .code,
        "closure-input-over-cap"
    );
    let mut closure_flip = closure_bytes.clone();
    let c0_hex = 29 + 4 + 4 + "physics_binary_digest".len();
    closure_flip[c0_hex] ^= 0x01;
    assert_eq!(
        ArtifactClosureManifestV1::parse_canonical_v1(&closure_flip)
            .expect_err("closure bitflip")
            .code,
        "closure-integrity-mismatch"
    );

    verdict(
        "evd-019",
        true,
        "hostile twins (cap/cap+1, bit-flip, truncation, trailing bytes, reordered fields, missing history, bad magic/version) refused with typed codes across all v1 schemas",
        FIXED_INPUT_SEED,
    );
}

#[test]
fn evd_020_replay_identity_archive_retention_paths_and_mirror_divergence() {
    use fs_evidence::replay_identity::{
        ARCHIVE_OBJECT_CANONICAL_BYTES_V1, ArchiveObjectHeaderV1, HexId64,
        MAX_ARCHIVE_OBJECT_BYTES_V1, RetentionClassV1, verify_archive_copy_bytes,
        verify_mirror_agreement,
    };

    // Retention tagging: permanent vs ephemeral classes.
    assert!(RetentionClassV1::Permanent.is_permanent());
    assert!(!RetentionClassV1::Permanent.is_ephemeral());
    assert_eq!(RetentionClassV1::Permanent.ephemeral_days(), None);
    for (cls, days) in [
        (RetentionClassV1::ReleaseCandidate180d, 180u16),
        (RetentionClassV1::CiCandidate90d, 90),
        (RetentionClassV1::CorruptQuarantine14d, 14),
    ] {
        assert!(cls.is_ephemeral());
        assert_eq!(cls.ephemeral_days(), Some(days));
        assert_eq!(RetentionClassV1::from_tag(cls.tag()).expect("tag"), cls);
    }
    assert_eq!(
        RetentionClassV1::from_tag(0).expect_err("tag 0").code,
        "retention-tag-invalid"
    );
    assert_eq!(
        RetentionClassV1::from_tag(5).expect_err("tag 5").code,
        "retention-tag-invalid"
    );

    // ArchiveObjectHeaderV1 cap / cap+1 / local path safety.
    let payload = b"wright-flyer-v1-archived-object-bytes";
    let obj_id = HexId64::from_content_hash(fs_blake3::hash_bytes(payload));
    let abi_id = HexId64::from_raw([0xc4; 32]);
    let header_at_cap = ArchiveObjectHeaderV1 {
        object_id: obj_id,
        host_abi_manifest_digest: abi_id,
        byte_len: MAX_ARCHIVE_OBJECT_BYTES_V1,
        retention: RetentionClassV1::Permanent,
    };
    let h_bytes = header_at_cap
        .canonical_bytes_v1()
        .expect("header at 64 MiB cap");
    assert_eq!(h_bytes.len(), ARCHIVE_OBJECT_CANONICAL_BYTES_V1);
    assert_eq!(
        ArchiveObjectHeaderV1::parse_canonical_v1(&h_bytes).expect("header parse"),
        header_at_cap
    );
    let mut h_plus_1 = h_bytes.clone();
    h_plus_1.push(0);
    assert_eq!(
        ArchiveObjectHeaderV1::parse_canonical_v1(&h_plus_1)
            .expect_err("header frame cap+1")
            .code,
        "archive-header-over-cap"
    );
    let mut h_flip = h_bytes;
    h_flip[40] ^= 0x01;
    assert_eq!(
        ArchiveObjectHeaderV1::parse_canonical_v1(&h_flip)
            .expect_err("header bitflip")
            .code,
        "archive-header-integrity-mismatch"
    );
    let header_over_cap = ArchiveObjectHeaderV1 {
        byte_len: MAX_ARCHIVE_OBJECT_BYTES_V1 + 1,
        ..header_at_cap
    };
    assert_eq!(
        header_over_cap.admit().expect_err("object cap+1").code,
        "archive-object-over-cap"
    );
    let header_empty = ArchiveObjectHeaderV1 {
        byte_len: 0,
        ..header_at_cap
    };
    assert_eq!(
        header_empty.admit().expect_err("object empty").code,
        "archive-object-empty"
    );

    // Local content-addressed archive path round-trip and traversal/shard refusal.
    let rel = header_at_cap.local_relative_path();
    assert_eq!(
        ArchiveObjectHeaderV1::parse_local_relative_path(&rel).expect("valid rel path"),
        obj_id
    );
    assert_eq!(
        ArchiveObjectHeaderV1::parse_local_relative_path("../objects/00/a.bin")
            .expect_err("traversal")
            .code,
        "archive-path-invalid"
    );
    let wrong_shard = format!(
        "objects/{}/{}.bin",
        if &obj_id.as_str()[..2] == "00" {
            "ff"
        } else {
            "00"
        },
        obj_id.as_str()
    );
    assert_eq!(
        ArchiveObjectHeaderV1::parse_local_relative_path(&wrong_shard)
            .expect_err("wrong shard")
            .code,
        "archive-path-shard-mismatch"
    );

    // Mirror-divergence refusal pair (matching, divergent mirror, both wrong vs logical id).
    let receipt = verify_archive_copy_bytes(&obj_id, payload, payload).expect("mirror match");
    assert_eq!(receipt.logical_object_id, obj_id);
    assert_eq!(receipt.primary_digest, obj_id);
    assert_eq!(receipt.mirror_digest, obj_id);

    let mut tampered_mirror = payload.to_vec();
    tampered_mirror[7] ^= 0x01;
    assert_eq!(
        verify_archive_copy_bytes(&obj_id, payload, &tampered_mirror)
            .expect_err("mirror divergence")
            .code,
        "mirror-digest-divergence"
    );
    let wrong_logical = HexId64::from_raw([0xff; 32]);
    assert_eq!(
        verify_mirror_agreement(&wrong_logical, &obj_id, &obj_id)
            .expect_err("logical mismatch")
            .code,
        "mirror-logical-digest-mismatch"
    );
    assert_eq!(
        verify_archive_copy_bytes(&obj_id, b"", payload)
            .expect_err("empty primary")
            .code,
        "archive-object-empty"
    );

    verdict(
        "evd-020",
        true,
        "permanent/ephemeral retention tags, host-ABI archive header cap/cap+1, local path shard safety, and mirror-divergence refusal pair verified",
        FIXED_INPUT_SEED,
    );
}
