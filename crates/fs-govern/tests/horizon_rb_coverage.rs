//! Horizon trigger A battery (bead `frankensim-epic-addendum-xpck.5.3`):
//! exact 20-percent integer gate (0, one-below, equal, one-above), range
//! guards, expired/unverified models, all-level leaks, order & chunking
//! invariance, cancellation prefix retention, caps, and adversarial mutants.

use fs_blake3::{ContentHash, hash_domain};
use fs_govern::horizon_rb_coverage::{
    CertifiedRbModel, FrozenWedgeDenominator, MAX_TRIGGER_A_QUERY_RECORDS, MAX_TRIGGER_A_RB_MODELS,
    ProposalAPremises, QueryServiceKind, RbCoverageDisposition, TRIGGER_A_NO_CLAIM,
    TRIGGER_A_SCHEMA_VERSION, TriggerARefusal, TriggerAVerdict, WedgeQueryRecord,
    evaluate_trigger_a, evaluate_trigger_a_with_cancel, mint_trigger_a_receipt,
    mint_trigger_a_receipt_with_cancel,
};

fn h(label: &str) -> ContentHash {
    hash_domain("frankensim.test.horizon-rb-coverage.v1", label.as_bytes())
}

fn zero_hash() -> ContentHash {
    ContentHash::from_bytes([0u8; 32])
}

fn rb_model(id: &str, min: f64, max: f64, valid_until: u64, verified: bool) -> CertifiedRbModel {
    CertifiedRbModel {
        model_id: id.into(),
        model_root: h(&format!("model/{id}")),
        independent_checker_root: h(&format!("checker/{id}")),
        certified_bounds_verified: verified,
        param_range_min: min,
        param_range_max: max,
        valid_until_epoch_secs: valid_until,
    }
}

fn denominator(declared: u64) -> FrozenWedgeDenominator {
    FrozenWedgeDenominator {
        inclusion_rules_root: h("inclusion-rules/wedge-v1"),
        closed_beachhead_history_root: h("beachhead-history/knh1.4"),
        window_start_epoch_secs: 1_000,
        window_end_epoch_secs: 2_000,
        declared_denominator: declared,
        excluded_query_count: 3,
    }
}

fn rb_query(id: &str, epoch: u64, param: f64, model_id: &str, leak: bool) -> WedgeQueryRecord {
    WedgeQueryRecord {
        query_id: id.into(),
        observed_epoch_secs: epoch,
        query_param: param,
        service_kind: QueryServiceKind::CertifiedRb,
        rb_model_id: Some(model_id.into()),
        leak_alarm_triggered: leak,
        reported_uncertainty: 0.01,
    }
}

fn coarse_query(id: &str, epoch: u64, param: f64, leak: bool) -> WedgeQueryRecord {
    WedgeQueryRecord {
        query_id: id.into(),
        observed_epoch_secs: epoch,
        query_param: param,
        service_kind: QueryServiceKind::EstimatedCoarseView,
        rb_model_id: None,
        leak_alarm_triggered: leak,
        reported_uncertainty: 0.25,
    }
}

fn build_ratio_case(served: u64, total: u64) -> ProposalAPremises {
    let mut records = Vec::with_capacity(usize::try_from(total).unwrap());
    for i in 0..total {
        let id = format!("q-{i:06}");
        if i < served {
            records.push(rb_query(&id, 1_500, 0.5, "rb-thermal-v1", false));
        } else {
            records.push(coarse_query(&id, 1_500, 5.0, false));
        }
    }
    ProposalAPremises {
        denominator: denominator(total),
        rb_models: vec![rb_model("rb-thermal-v1", 0.0, 1.0, 2_000, true)],
        query_records: records,
    }
}

#[test]
fn boundary_zero_one_below_exact_and_one_above_twenty_percent_without_float_rounding() {
    // 0 / 1000 -> ParkCertification, Estimated coarse views preserved.
    let zero_case = build_ratio_case(0, 1_000);
    let (v0, s0) = evaluate_trigger_a(&zero_case).expect("0/1000");
    assert_eq!(v0, TriggerAVerdict::ParkCertification);
    assert_eq!(s0.served_certified_numerator, 0);
    assert_eq!(s0.estimated_coarse_count, 1_000);
    assert!(!s0.meets_exact_twenty_percent_gate);
    let r0 = mint_trigger_a_receipt(Some(&zero_case));
    assert_eq!(r0.disposition, RbCoverageDisposition::ParkCertification);
    assert!(r0.estimated_coarse_views_preserved);
    assert!(r0.closed_beachhead_history_preserved);
    assert!(!r0.validates_non_rb_or_out_of_range_queries);
    assert_eq!(r0.no_claim, TRIGGER_A_NO_CLAIM);

    // One-below 20%: 1999 / 10000 = 19.99% (exact integer 1999 * 5 = 9995 < 10000) -> MUST Park!
    // Kills any mutant that rounds 19.99% up to 20.0%.
    let one_below = build_ratio_case(1_999, 10_000);
    let (vb, sb) = evaluate_trigger_a(&one_below).expect("1999/10000");
    assert_eq!(vb, TriggerAVerdict::ParkCertification);
    assert_eq!(sb.served_certified_numerator, 1_999);
    assert!(!sb.meets_exact_twenty_percent_gate);

    // Exact 20%: 2000 / 10000 (2000 * 5 == 10000) -> ActivateCertification!
    let exact = build_ratio_case(2_000, 10_000);
    let (ve, se) = evaluate_trigger_a(&exact).expect("2000/10000");
    assert_eq!(ve, TriggerAVerdict::ActivateCertification);
    assert_eq!(se.served_certified_numerator, 2_000);
    assert!(se.meets_exact_twenty_percent_gate);
    let re = mint_trigger_a_receipt(Some(&exact));
    assert_eq!(re.schema_version, TRIGGER_A_SCHEMA_VERSION);
    assert_eq!(re.proposal, "A");
    assert_eq!(re.disposition, RbCoverageDisposition::Activate);
    assert!(!re.validates_non_rb_or_out_of_range_queries);

    // One-above 20%: 2001 / 10000 -> ActivateCertification!
    let one_above = build_ratio_case(2_001, 10_000);
    let (va, sa) = evaluate_trigger_a(&one_above).expect("2001/10000");
    assert_eq!(va, TriggerAVerdict::ActivateCertification);
    assert_eq!(sa.served_certified_numerator, 2_001);
    assert!(sa.meets_exact_twenty_percent_gate);
}

#[test]
fn boundary_expired_models_unverified_bounds_estimated_views_and_all_level_leaks() {
    // Mutant: counting EstimatedCoarseView cannot reach 20%.
    let all_coarse = build_ratio_case(0, 20);
    assert_eq!(
        evaluate_trigger_a(&all_coarse).expect("coarse").0,
        TriggerAVerdict::ParkCertification
    );

    // Expired RB model does not count toward certified numerator -> ParkCertification.
    let mut expired = build_ratio_case(5, 20); // 25% if fresh
    expired.rb_models[0].valid_until_epoch_secs = 1_499; // queries at 1_500 -> expired!
    let (v_exp, s_exp) = evaluate_trigger_a(&expired).expect("expired rb");
    assert_eq!(v_exp, TriggerAVerdict::ParkCertification);
    assert_eq!(s_exp.served_certified_numerator, 0);
    assert_eq!(s_exp.expired_rb_count, 5);

    // Unchecked/unverified RB bounds do not count -> ParkCertification.
    let mut unverified = build_ratio_case(5, 20);
    unverified.rb_models[0].certified_bounds_verified = false;
    let (v_unv, s_unv) = evaluate_trigger_a(&unverified).expect("unverified rb");
    assert_eq!(v_unv, TriggerAVerdict::ParkCertification);
    assert_eq!(s_unv.served_certified_numerator, 0);
    assert_eq!(s_unv.unverified_rb_count, 5);

    // All-level leak alarm: even on a non-RB coarse query (and with 50% RB coverage!),
    // suppressing leaks is forbidden -> MUST ParkCertification.
    let mut leaked_coarse = build_ratio_case(10, 20);
    leaked_coarse.query_records[15].leak_alarm_triggered = true;
    let (v_leak, s_leak) = evaluate_trigger_a(&leaked_coarse).expect("leaked");
    assert_eq!(v_leak, TriggerAVerdict::ParkCertification);
    assert_eq!(s_leak.leak_alarm_count, 1);
    assert!(!s_leak.meets_exact_twenty_percent_gate);
}

#[test]
fn hostile_out_of_range_rb_service_denominator_tampering_empty_pop_and_corrupt_roots_refuse() {
    // Out-of-range RB service refuses (forbids out-of-range service).
    let mut oor = build_ratio_case(5, 20);
    oor.query_records[0].query_param = 1.000_001; // model max is 1.0
    assert_eq!(
        evaluate_trigger_a(&oor),
        Err(TriggerARefusal::OutOfRangeRbService {
            query_id: "q-000000".into(),
            model_id: "rb-thermal-v1".into(),
            param: 1.000_001,
        })
    );
    assert_eq!(
        mint_trigger_a_receipt(Some(&oor)).disposition,
        RbCoverageDisposition::NoData
    );

    // Mutant: altering frozen denominator (declared != observed) refuses.
    let mut tampered_den = build_ratio_case(5, 20);
    tampered_den.denominator.declared_denominator = 19;
    assert_eq!(
        evaluate_trigger_a(&tampered_den),
        Err(TriggerARefusal::DenominatorMismatch {
            declared: 19,
            observed: 20,
        })
    );

    // Empty population refuses.
    let empty = ProposalAPremises {
        denominator: denominator(0),
        rb_models: vec![rb_model("rb-thermal-v1", 0.0, 1.0, 2_000, true)],
        query_records: vec![],
    };
    assert_eq!(
        evaluate_trigger_a(&empty),
        Err(TriggerARefusal::DenominatorMismatch {
            declared: 0,
            observed: 0,
        })
    );

    // Corrupt root refuses.
    let mut bad_root = build_ratio_case(5, 20);
    bad_root.denominator.inclusion_rules_root = zero_hash();
    assert!(matches!(
        evaluate_trigger_a(&bad_root),
        Err(TriggerARefusal::CorruptRoot { .. })
    ));

    // Query outside frozen measurement window refuses.
    let mut outside_win = build_ratio_case(5, 20);
    outside_win.query_records[0].observed_epoch_secs = 2_001;
    assert!(matches!(
        evaluate_trigger_a(&outside_win),
        Err(TriggerARefusal::QueryOutsideWindow { .. })
    ));

    // None input emits NoData while preserving Estimated coarse views and beachhead history.
    let none_r = mint_trigger_a_receipt(None);
    assert_eq!(none_r.disposition, RbCoverageDisposition::NoData);
    assert!(none_r.estimated_coarse_views_preserved);
    assert!(none_r.closed_beachhead_history_preserved);
}

#[test]
fn metamorphic_order_and_chunking_invariance_produce_identical_receipt_hash() {
    let base = build_ratio_case(7, 30);
    let base_receipt = mint_trigger_a_receipt(Some(&base));

    let mut reversed_records = base.query_records.clone();
    reversed_records.reverse();
    let chunked = ProposalAPremises::from_query_chunks(
        base.denominator.clone(),
        base.rb_models.clone(),
        &[
            &reversed_records[..5],
            &reversed_records[5..17],
            &reversed_records[17..],
        ],
    )
    .expect("chunked assembly");
    let chunked_receipt = mint_trigger_a_receipt(Some(&chunked));

    assert_eq!(base_receipt.disposition, chunked_receipt.disposition);
    assert_eq!(base_receipt.verdict, chunked_receipt.verdict);
    assert_eq!(base_receipt.coverage, chunked_receipt.coverage);
    assert_eq!(base_receipt.receipt_hash, chunked_receipt.receipt_hash);
}

#[test]
fn cancellation_retains_exact_prefix_and_caps_refuse_before_allocation() {
    let base = build_ratio_case(6, 20);
    // Cancel after processing exactly 4 query records (1 initial + 1 model + 4 queries = 6 true polls).
    let mut polls = 0usize;
    let err = evaluate_trigger_a_with_cancel(&base, || {
        polls += 1;
        polls <= 6
    });
    assert_eq!(
        err,
        Err(TriggerARefusal::Cancelled {
            processed_prefix: 4,
        })
    );
    let mut receipt_polls = 0usize;
    let cancel_receipt = mint_trigger_a_receipt_with_cancel(Some(&base), || {
        receipt_polls += 1;
        receipt_polls <= 6
    });
    assert_eq!(cancel_receipt.disposition, RbCoverageDisposition::NoData);
    assert_eq!(cancel_receipt.processed_prefix, 4);
    assert!(cancel_receipt.coverage.is_none());
    assert!(cancel_receipt.estimated_coarse_views_preserved);
    assert!(cancel_receipt.closed_beachhead_history_preserved);

    // Model cap refusal.
    let too_many_models = ProposalAPremises {
        denominator: denominator(1),
        rb_models: (0..=MAX_TRIGGER_A_RB_MODELS)
            .map(|i| rb_model(&format!("m-{i:04}"), 0.0, 1.0, 2_000, true))
            .collect(),
        query_records: vec![coarse_query("q-0", 1_500, 0.5, false)],
    };
    assert_eq!(
        evaluate_trigger_a(&too_many_models),
        Err(TriggerARefusal::CapExceeded {
            what: "rb_models",
            observed: MAX_TRIGGER_A_RB_MODELS + 1,
            cap: MAX_TRIGGER_A_RB_MODELS,
        })
    );

    // Chunked query cap refusal before allocation.
    let sample_chunk = vec![coarse_query("q-x", 1_500, 0.5, false); 1_024];
    let chunks: Vec<&[WedgeQueryRecord]> = vec![sample_chunk.as_slice(); 65]; // 66_560 > 65_536
    assert_eq!(
        ProposalAPremises::from_query_chunks(
            denominator(66_560),
            vec![rb_model("rb-thermal-v1", 0.0, 1.0, 2_000, true)],
            &chunks,
        ),
        Err(TriggerARefusal::CapExceeded {
            what: "query_records",
            observed: 66_560,
            cap: MAX_TRIGGER_A_QUERY_RECORDS,
        })
    );
}
