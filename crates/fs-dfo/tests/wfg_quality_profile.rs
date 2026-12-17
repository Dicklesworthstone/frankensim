//! Registered WFG1–WFG9 quality profile conformance, adversarial, and replay
//! battery (`frankensim-epic-ascent-7tv.24.17`).
//!
//! Covers:
//! - Every WFG1–WFG9 family, dimensions/bounds, and exact analytical reference fronts.
//! - Independent metric authority: permutation invariance, scaling equivariance,
//!   duplicate/dominated filtering, exact 2-D and 3-D HV parity vs `fs_dfo::moo::hypervolume`,
//!   and metric disagreement refusal.
//! - Preregistered seed panel and matched-budget paired campaign across all 9
//!   WFG families comparing NSGA-III vs NSGA-II with median, worst, CVaR, HV,
//!   coverage, adverse strata, exact 0.25 tripwire, and distinct 0.05 goal.
//! - Adversarial refusals: reference corruption, seed substitution/cherry-picking,
//!   budget substitution, optional-stopping truncation, tripwire/goal conflation,
//!   cancellation, and byte-exact deterministic replay.

#![forbid(unsafe_code)]

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_dfo::moo::hypervolume as moo_hypervolume;
use fs_dfo::wfg::WfgVariant;
use fs_dfo::wfg_profile::{
    WFG_ASPIRATIONAL_PROFILE_GOAL, WFG_CONFORMANCE_TRIPWIRE, WfgAlgorithm, WfgFamilyProblemSpec,
    WfgProfileError, WfgQualityProfile, compute_report_digest, generate_reference_front,
    independent_coverage, independent_hypervolume_exact, independent_igd_plus,
    independent_nondominated_dedup, run_wfg_quality_profile, validate_reference_front,
    verify_wfg_quality_report,
};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};

const PREREGISTERED_SEEDS: [u64; 3] = [
    0x7766_6731_0000_0001,
    0x7766_6731_0000_0002,
    0x7766_6731_0000_0003,
];

#[test]
fn g0_wfg1_9_reference_fronts_bounds_and_corruption_refusals() {
    for &objectives in &[2usize, 3usize] {
        let k = if objectives == 2 { 2 } else { 4 };
        let l = 4;
        for variant in WfgVariant::ALL {
            let spec = WfgFamilyProblemSpec::new(variant, objectives, k, l)
                .expect("valid canonical WFG1-9 spec");
            let rf = generate_reference_front(&spec, if objectives == 2 { 24 } else { 8 })
                .expect("exact analytical reference front must validate");
            assert!(rf.len() >= 2, "{variant} M={objectives} front too small");

            // Reference front evaluated against itself must give IGD+ = 0 and coverage = 1.
            let scales = spec.objective_scales();
            let self_igd = independent_igd_plus(&rf, &rf, Some(&scales)).unwrap();
            assert!(self_igd <= 1e-15, "{variant} self IGD+ must be 0, got {self_igd}");
            let self_cov = independent_coverage(&rf, &rf, &scales, 1e-12).unwrap();
            assert!((self_cov - 1.0).abs() <= 1e-15);

            // Independent exact HV on the reference front must match moo::hypervolume.
            let hv_ind = independent_hypervolume_exact(&rf, &spec.hv_reference).unwrap();
            let hv_moo = moo_hypervolume(&rf, &spec.hv_reference);
            assert!(
                (hv_ind - hv_moo).abs() <= 1e-9 * hv_ind.max(1.0),
                "{variant} M={objectives} HV mismatch: ind={hv_ind} moo={hv_moo}"
            );
            assert!(hv_ind > 0.0);

            // Corrupt 1: duplicate point -> refused.
            let mut dup = rf.clone();
            dup.push(rf[0].clone());
            assert!(matches!(
                validate_reference_front(&spec, &dup),
                Err(WfgProfileError::CorruptedReferenceFront(_))
            ));

            // Corrupt 2: dominated point added -> refused.
            let mut dom = rf.clone();
            let dominated_pt: Vec<f64> = rf[0].iter().map(|v| v + 0.05).collect();
            dom.push(dominated_pt);
            assert!(matches!(
                validate_reference_front(&spec, &dom),
                Err(WfgProfileError::CorruptedReferenceFront(_))
            ));

            // Corrupt 3: out-of-bounds shifted point -> refused.
            let mut oob = rf.clone();
            oob[0][0] = spec.hv_reference[0] + 1.0;
            assert!(matches!(
                validate_reference_front(&spec, &oob),
                Err(WfgProfileError::CorruptedReferenceFront(_))
            ));

            // Corrupt 4: non-finite coordinate -> refused.
            let mut nan_rf = rf.clone();
            nan_rf[0][0] = f64::NAN;
            assert!(matches!(
                validate_reference_front(&spec, &nan_rf),
                Err(WfgProfileError::CorruptedReferenceFront(_))
            ));

            // Corrupt 5: truncated single-point reference -> refused.
            assert!(matches!(
                validate_reference_front(&spec, &rf[..1]),
                Err(WfgProfileError::CorruptedReferenceFront(_))
            ));
        }
    }

    // Invalid dimensions (odd distance on WFG2/WFG3, 1 objective, non-divisible k) refused.
    assert!(WfgFamilyProblemSpec::new(WfgVariant::Wfg2, 2, 2, 3).is_err());
    assert!(WfgFamilyProblemSpec::new(WfgVariant::Wfg3, 3, 4, 3).is_err());
    assert!(WfgFamilyProblemSpec::new(WfgVariant::Wfg4, 1, 2, 2).is_err());
    assert!(WfgFamilyProblemSpec::new(WfgVariant::Wfg4, 3, 3, 4).is_err());
}

#[test]
fn g3_metric_permutation_scaling_and_nondominated_duplicate_filters() {
    let reference = vec![
        vec![0.0, 4.0],
        vec![0.5, 3.0],
        vec![1.0, 2.0],
        vec![2.0, 0.0],
    ];
    let approx = vec![
        vec![0.2, 4.1],
        vec![0.7, 3.1],
        vec![1.2, 2.1],
        vec![2.1, 0.2],
    ];
    let mut reversed = approx.clone();
    reversed.reverse();
    let scales = [2.0, 4.0];
    let hv_ref = [3.0, 5.0];

    // Permutation invariance of IGD+, HV, and nondominated dedup.
    let igd_a = independent_igd_plus(&approx, &reference, Some(&scales)).unwrap();
    let igd_b = independent_igd_plus(&reversed, &reference, Some(&scales)).unwrap();
    assert!((igd_a - igd_b).abs() <= 1e-15);

    let hv_a = independent_hypervolume_exact(&approx, &hv_ref).unwrap();
    let hv_b = independent_hypervolume_exact(&reversed, &hv_ref).unwrap();
    assert!((hv_a - hv_b).abs() <= 1e-15);

    // Uniform positive scaling equivariance: raw IGD+ scales by s, HV scales by s^M,
    // normalized IGD+ (when scales also multiplied by s) is invariant!
    let factor = 3.5_f64;
    let scaled_approx: Vec<Vec<f64>> = approx
        .iter()
        .map(|p| p.iter().map(|v| v * factor).collect())
        .collect();
    let scaled_ref: Vec<Vec<f64>> = reference
        .iter()
        .map(|p| p.iter().map(|v| v * factor).collect())
        .collect();
    let scaled_axes = [scales[0] * factor, scales[1] * factor];
    let scaled_hv_ref = [hv_ref[0] * factor, hv_ref[1] * factor];

    let raw_igd = independent_igd_plus(&approx, &reference, None).unwrap();
    let raw_igd_scaled = independent_igd_plus(&scaled_approx, &scaled_ref, None).unwrap();
    assert!((raw_igd_scaled - factor * raw_igd).abs() <= 1e-13);

    let norm_igd_scaled =
        independent_igd_plus(&scaled_approx, &scaled_ref, Some(&scaled_axes)).unwrap();
    assert!((norm_igd_scaled - igd_a).abs() <= 1e-14);

    let hv_scaled = independent_hypervolume_exact(&scaled_approx, &scaled_hv_ref).unwrap();
    assert!((hv_scaled - factor * factor * hv_a).abs() <= 1e-12);

    // Duplicate & dominated points must be stripped cleanly without changing IGD+ or HV.
    let mut noisy = approx.clone();
    noisy.push(approx[1].clone()); // exact duplicate
    noisy.push(vec![1.5, 3.8]); // strictly dominated by [0.7, 3.1]
    noisy.push(vec![2.9, 4.9]); // strictly dominated by all
    let filtered = independent_nondominated_dedup(&noisy, 1e-12).unwrap();
    assert_eq!(filtered.len(), approx.len());
    let hv_filtered = independent_hypervolume_exact(&filtered, &hv_ref).unwrap();
    assert!((hv_filtered - hv_a).abs() <= 1e-15);
}

#[test]
fn g1_g5_registered_wfg1_9_profile_campaign_replay_and_adversarial_refusals() {
    let profile = WfgQualityProfile::canonical_wfg1_9(
        2,
        2,
        4,
        12,
        8,
        PREREGISTERED_SEEDS.to_vec(),
    )
    .expect("canonical WFG1-9 profile must validate");
    assert_eq!(profile.problems.len(), 9);
    assert_eq!(profile.matched_evaluation_budget, 12 * 9);
    assert_eq!(profile.conformance_tripwire.to_bits(), WFG_CONFORMANCE_TRIPWIRE.to_bits());
    assert_eq!(profile.aspirational_goal.to_bits(), WFG_ASPIRATIONAL_PROFILE_GOAL.to_bits());
    assert!(profile.wall_time_diagnostic_only);

    let gate = CancelGate::new();
    let pool = ArenaPool::new(ArenaConfig::default());

    let report_a = pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey { seed: 1, kernel_id: 2417, tile: 0, iteration: 0 },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        run_wfg_quality_profile(&profile, &cx).expect("WFG1-9 campaign must execute")
    });
    let report_b = pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey { seed: 1, kernel_id: 2417, tile: 0, iteration: 0 },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        run_wfg_quality_profile(&profile, &cx).expect("deterministic replay must execute")
    });

    // Byte-exact deterministic replay across all 9 families x 2 algorithms x 3 seeds.
    assert_eq!(report_a.report_digest, report_b.report_digest);
    assert_eq!(report_a, report_b);
    assert_eq!(report_a.seed_runs.len(), 9 * 2 * 3);
    assert_eq!(report_a.summaries.len(), 9 * 2);
    assert_eq!(report_a.paired_comparisons.len(), 9);
    assert!(!report_a.strata.is_empty());

    // Independent auditor passes the authentic report.
    verify_wfg_quality_report(&profile, &report_a)
        .expect("authentic WFG1-9 report must pass independent verification");

    // Verify cancellation refuses cleanly with no partial publication.
    let cancel_gate = CancelGate::new();
    cancel_gate.request();
    let cancelled_res = pool.scope(|arena| {
        let cx = Cx::new(
            &cancel_gate,
            arena,
            StreamKey { seed: 1, kernel_id: 2417, tile: 0, iteration: 0 },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        run_wfg_quality_profile(&profile, &cx)
    });
    assert_eq!(cancelled_res, Err(WfgProfileError::Cancelled));

    // Adversarial 1: profile-level seed substitution -> DigestOrIdentityMismatch.
    let mut cherry_profile = profile.clone();
    cherry_profile.seed_panel[2] = 0xDEAD_BEEF_0000_9999;
    assert!(matches!(
        verify_wfg_quality_report(&cherry_profile, &report_a),
        Err(WfgProfileError::DigestOrIdentityMismatch(_))
    ));

    // Adversarial 2: unsealed payload tamper -> DigestOrIdentityMismatch.
    let mut unsealed = report_a.clone();
    unsealed.seed_runs[0].normalized_igd_plus += 0.01;
    assert!(matches!(
        verify_wfg_quality_report(&profile, &unsealed),
        Err(WfgProfileError::DigestOrIdentityMismatch(_))
    ));

    // Adversarial 3: resealed optional-stopping truncation -> IncompletePanelOrOptionalStopping.
    let mut opt_stop = report_a.clone();
    opt_stop.seed_runs.pop();
    opt_stop.report_digest = compute_report_digest(&opt_stop);
    assert!(matches!(
        verify_wfg_quality_report(&profile, &opt_stop),
        Err(WfgProfileError::IncompletePanelOrOptionalStopping(_))
    ));

    // Adversarial 4: resealed seed substitution inside run -> SeedPanelViolation.
    let mut bad_seed = report_a.clone();
    bad_seed.seed_runs[0].seed = 0xBAD5_EED0_0000_0001;
    bad_seed.report_digest = compute_report_digest(&bad_seed);
    assert!(matches!(
        verify_wfg_quality_report(&profile, &bad_seed),
        Err(WfgProfileError::SeedPanelViolation(_))
    ));

    // Adversarial 5: resealed budget substitution on one run -> BudgetViolation.
    let mut bad_budget = report_a.clone();
    bad_budget.seed_runs[0].evaluations_used += 12;
    bad_budget.report_digest = compute_report_digest(&bad_budget);
    assert!(matches!(
        verify_wfg_quality_report(&profile, &bad_budget),
        Err(WfgProfileError::BudgetViolation(_))
    ));

    // Adversarial 6: resealed reference-front corruption -> CorruptedReferenceFront.
    let mut bad_ref = report_a.clone();
    if let Some(dig) = bad_ref.reference_digests.get_mut("WFG4") {
        dig[0] ^= 0xff;
    }
    bad_ref.report_digest = compute_report_digest(&bad_ref);
    assert!(matches!(
        verify_wfg_quality_report(&profile, &bad_ref),
        Err(WfgProfileError::CorruptedReferenceFront(_))
    ));

    // Adversarial 7: resealed independent metric disagreement -> IndependentMetricDisagreement.
    let mut bad_hv = report_a.clone();
    bad_hv.seed_runs[0].hypervolume_moo += 0.5;
    bad_hv.report_digest = compute_report_digest(&bad_hv);
    assert!(matches!(
        verify_wfg_quality_report(&profile, &bad_hv),
        Err(WfgProfileError::IndependentMetricDisagreement(_))
    ));

    // Adversarial 8: resealed flipped conformance tripwire verdict -> InvalidProfileContract.
    let mut bad_verdict = report_a.clone();
    bad_verdict.summaries[0].passes_conformance_tripwire =
        !bad_verdict.summaries[0].passes_conformance_tripwire;
    bad_verdict.report_digest = compute_report_digest(&bad_verdict);
    assert!(matches!(
        verify_wfg_quality_report(&profile, &bad_verdict),
        Err(WfgProfileError::InvalidProfileContract(_))
    ));

    // Adversarial 9: conflating 0.25 tripwire with 0.05 goal -> refused at profile validation.
    let mut bad_tripwire = profile.clone();
    bad_tripwire.conformance_tripwire = 0.05;
    assert!(matches!(
        bad_tripwire.validate(),
        Err(WfgProfileError::InvalidProfileContract(_))
    ));

    // Adversarial 10: unauthorized wall-time claim -> refused at profile validation.
    let mut bad_wall = profile.clone();
    bad_wall.wall_time_diagnostic_only = false;
    assert!(matches!(
        bad_wall.validate(),
        Err(WfgProfileError::InvalidProfileContract(_))
    ));

    // Also verify 3-objective (M=3) exact HV + NSGA-III/NSGA-II paired run on WFG4 & WFG9.
    let mut m3_profile =
        WfgQualityProfile::canonical_wfg1_9(3, 4, 4, 8, 4, PREREGISTERED_SEEDS[..2].to_vec())
            .expect("valid M=3 profile");
    m3_profile.problems.retain(|p| matches!(p.variant, WfgVariant::Wfg4 | WfgVariant::Wfg9));
    let m3_report = pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey { seed: 2, kernel_id: 2417, tile: 0, iteration: 0 },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        run_wfg_quality_profile(&m3_profile, &cx).expect("M=3 WFG4/WFG9 campaign must execute")
    });
    verify_wfg_quality_report(&m3_profile, &m3_report)
        .expect("M=3 WFG4/WFG9 report must pass independent verification");

    let nsga3_tripwire_passes = report_a
        .summaries
        .iter()
        .filter(|s| s.algorithm == WfgAlgorithm::Nsga3 && s.passes_conformance_tripwire)
        .count();
    let nsga3_asp_passes = report_a
        .summaries
        .iter()
        .filter(|s| s.algorithm == WfgAlgorithm::Nsga3 && s.meets_aspirational_goal)
        .count();
    println!(
        "WFG1_9_QUALITY_PROFILE_OK runs={} paired={} strata={} nsga3_tripwire={}/9 nsga3_asp={}/9 digest={:02x}{:02x}{:02x}{:02x}",
        report_a.seed_runs.len(),
        report_a.paired_comparisons.len(),
        report_a.strata.len(),
        nsga3_tripwire_passes,
        nsga3_asp_passes,
        report_a.report_digest[0],
        report_a.report_digest[1],
        report_a.report_digest[2],
        report_a.report_digest[3],
    );
}
