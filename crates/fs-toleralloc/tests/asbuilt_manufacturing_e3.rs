//! Phase E3 canonical verification gate for `frankensim-ext-asbuilt-manufacturing-r58b`
//! (`e3.asbuilt_manufacturing`): correlated tolerance-stack propagation vs deterministic
//! Monte Carlo oracle (catching naive independence failure), canonical content-addressed
//! evaluation logging, dependency-aware grouped allocation, hierarchical/nonlinear
//! mode-switching gear backlash quantile consumption, bit-exact replay, and 4/4 hostile refusals.

use core::f64::consts::PI;
use std::num::NonZeroU64;

use fs_blake3::hash_domain;
use fs_math::det::{cos, ln, sin, sqrt};
use fs_toleralloc::{
    AdmittedCorrelationModel, CORRELATED_STACK_EVALUATION_IDENTITY_DOMAIN_V1, ColorRank,
    CorrelatedStackTerm, CorrelationAdmissionError, DependencyGroup, DependencyGroupId, Feature,
    GearBacklashConsumerDraftV1, GearBacklashLengthUnitV1, GearBacklashProbabilityV1,
    GroupedDependenceIdentity, GroupedDependenceModel, GroupedFeature, InteriorKnotOwner,
    PiecewiseQuadraticLaw, QuadraticResponsePiece, StructuredLawId, StructuredModelIdentity,
    StructuredNodeId, StructuredNodeSpec, StructuredPopulationModel, allocate, allocate_grouped,
    propagate_correlated_stack_logged, propagate_structured_population,
};

fn nz(v: u64) -> NonZeroU64 {
    NonZeroU64::new(v).expect("nonzero fixture constant")
}

/// Deterministic SplitMix64 PRNG for independent Monte Carlo reference verification.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_unit_open(&mut self) -> f64 {
        // Strict open interval (0, 1) using 53-bit mantissa.
        let bits = self.next_u64() >> 11;
        ((bits as f64) + 0.5) * (1.0 / ((1_u64 << 53) as f64))
    }

    fn next_normal_pair(&mut self) -> (f64, f64) {
        let u1 = self.next_unit_open();
        let u2 = self.next_unit_open();
        let r = sqrt(-2.0 * ln(u1));
        let theta = 2.0 * PI * u2;
        (r * cos(theta), r * sin(theta))
    }
}

fn three_axis_gear_correlation_model() -> (AdmittedCorrelationModel, [f64; 9]) {
    let l10 = 0.85_f64;
    let l11 = sqrt(1.0 - l10 * l10);
    let l20 = 0.70_f64;
    let l21 = (0.65 - l10 * l20) / l11;
    let l22 = sqrt(1.0 - l20 * l20 - l21 * l21);
    let factor = [1.0, 0.0, 0.0, l10, l11, 0.0, l20, l21, l22];
    let model = AdmittedCorrelationModel::try_new(
        "gear/housing-thermal-drift",
        nz(1),
        [0x42; 32],
        3,
        factor.to_vec(),
    )
    .expect("valid 3x3 unit-row Cholesky correlation model");
    (model, factor)
}

fn three_axis_terms() -> Vec<CorrelatedStackTerm> {
    vec![
        CorrelatedStackTerm {
            name: "center-distance-bore".to_owned(),
            signed_sensitivity: 1.4,
            sensitivity_color: ColorRank::Verified,
            standard_deviation: 12.0e-6,
        },
        CorrelatedStackTerm {
            name: "pinion-runout".to_owned(),
            signed_sensitivity: 1.0,
            sensitivity_color: ColorRank::Verified,
            standard_deviation: 8.0e-6,
        },
        CorrelatedStackTerm {
            name: "gear-tooth-thickness".to_owned(),
            signed_sensitivity: 0.9,
            sensitivity_color: ColorRank::Estimated,
            standard_deviation: 10.0e-6,
        },
    ]
}

fn gear_backlash_model() -> StructuredPopulationModel {
    let branch = |key: &str, parent: Option<u32>| StructuredNodeSpec::Branch {
        key: key.into(),
        parent: parent.map(StructuredNodeId),
    };
    let leaf = |key: &str, parent: u32, w: u64, raw: f64| StructuredNodeSpec::Leaf {
        key: key.into(),
        parent: StructuredNodeId(parent),
        relative_weight: nz(w),
        raw_clearance: raw,
        law: StructuredLawId(0),
    };
    let law = PiecewiseQuadraticLaw {
        key: "gear-backlash-mode-switch".into(),
        lower_bound: -3.0,
        upper_bound: 3.0,
        knots: vec![-3.0, -1.0, 1.0, 3.0],
        interior_knot_owners: vec![InteriorKnotOwner::UpperPiece, InteriorKnotOwner::LowerPiece],
        pieces: vec![
            QuadraticResponsePiece {
                mode_key: "interference".into(),
                a: -1.0,
                b: -2.0,
                c: -1.0,
            },
            QuadraticResponsePiece {
                mode_key: "nominal-lash".into(),
                a: 0.0,
                b: 0.0,
                c: 0.0,
            },
            QuadraticResponsePiece {
                mode_key: "excess-backlash".into(),
                a: 1.0,
                b: -2.0,
                c: 1.0,
            },
        ],
    };
    StructuredPopulationModel {
        identity: StructuredModelIdentity::try_new("gear/asbuilt-backlash", nz(1), [0x6b; 32])
            .expect("valid structured model identity"),
        nodes: vec![
            branch("fleet", None),
            branch("cast-lot-a", Some(0)),
            leaf("part-tight", 1, 4, -2.0),
            leaf("part-nom-a", 1, 20, 0.0),
            branch("cast-lot-b", Some(0)),
            leaf("part-nom-b", 4, 24, 0.5),
            leaf("part-loose", 4, 12, 2.0),
            leaf("part-extreme", 4, 4, 3.0),
        ],
        laws: vec![law],
    }
}

#[test]
fn correlated_stack_matches_monte_carlo_and_catches_naive_independence() {
    let (model, factor) = three_axis_gear_correlation_model();
    let terms = three_axis_terms();
    let logged = propagate_correlated_stack_logged(&model, &terms).expect("logged evaluation");

    // Independent Monte Carlo reference (100,000 correlated samples from L z).
    let mut rng = SplitMix64(0xE3A5_B017_2026_0001);
    let n_samples = 100_000_usize;
    let a = [
        terms[0].signed_sensitivity * terms[0].standard_deviation,
        terms[1].signed_sensitivity * terms[1].standard_deviation,
        terms[2].signed_sensitivity * terms[2].standard_deviation,
    ];
    let mut sum = 0.0;
    let mut sum_sq = 0.0;
    for _ in 0..n_samples {
        let (z0, z1) = rng.next_normal_pair();
        let (z2, _) = rng.next_normal_pair();
        let x0 = factor[0] * z0;
        let x1 = factor[3] * z0 + factor[4] * z1;
        let x2 = factor[6] * z0 + factor[7] * z1 + factor[8] * z2;
        let y = a[0] * x0 + a[1] * x1 + a[2] * x2;
        sum += y;
        sum_sq += y * y;
    }
    let mean = sum / (n_samples as f64);
    let mc_var = sum_sq / (n_samples as f64) - mean * mean;

    // Exact closed-form variance a^T (L L^T) a == ||L^T a||^2.
    let lta0 = factor[0] * a[0] + factor[3] * a[1] + factor[6] * a[2];
    let lta1 = factor[4] * a[1] + factor[7] * a[2];
    let lta2 = factor[8] * a[2];
    let exact_corr_var = lta0 * lta0 + lta1 * lta1 + lta2 * lta2;

    assert!(
        (logged.correlated_variance() - exact_corr_var).abs() / exact_corr_var < 1.0e-13,
        "correlated variance disagrees with exact quadratic form"
    );
    assert!(
        (mc_var - logged.correlated_variance()).abs() / logged.correlated_variance() < 0.02,
        "MC variance {mc_var:.6e} disagrees with correlated receipt {:.6e}",
        logged.correlated_variance()
    );
    // Naive independence underpredicts true variance by > 45% (demonstrably wrong and caught!).
    let indep_rel_err =
        (logged.independent_variance() - mc_var).abs() / mc_var;
    assert!(
        indep_rel_err > 0.45,
        "expected naive independence error > 45%, got {:.3}",
        indep_rel_err
    );
    assert!(logged.correlation_variance_delta() > 0.0);

    // Content-addressed evaluation log digest independently reconstructed.
    let indep_digest = hash_domain(
        CORRELATED_STACK_EVALUATION_IDENTITY_DOMAIN_V1,
        logged.canonical_preimage(),
    );
    assert_eq!(logged.identity().as_bytes(), indep_digest.as_bytes());
}

#[test]
fn grouped_dependency_allocation_and_backlash_quantiles() {
    // 1. Dependency-aware grouped allocation tightens coherent-group features vs naive independent allocation.
    let f_a = Feature {
        name: "bore-left".to_owned(),
        sensitivity: 1.0,
        sensitivity_color: ColorRank::Verified,
        cost_coeff: 1.0,
        baseline_tolerance: 1.0,
    };
    let f_b = Feature {
        name: "bore-right".to_owned(),
        sensitivity: 1.0,
        sensitivity_color: ColorRank::Verified,
        cost_coeff: 1.0,
        baseline_tolerance: 1.0,
    };
    let f_c = Feature {
        name: "housing-step".to_owned(),
        sensitivity: 2.0,
        sensitivity_color: ColorRank::Verified,
        cost_coeff: 2.0,
        baseline_tolerance: 1.0,
    };
    let budget = 2.0;
    let indep_alloc = allocate(&[f_a.clone(), f_b.clone(), f_c.clone()], budget, 1.0)
        .expect("independent alloc");
    let grouped_model = GroupedDependenceModel {
        identity: GroupedDependenceIdentity::try_new("gear/bore-pair-coherent", nz(1), [0x91; 32])
            .expect("valid group identity"),
        groups: vec![
            DependencyGroup {
                key: "single-setup-bores".to_owned(),
            },
            DependencyGroup {
                key: "independent-step".to_owned(),
            },
        ],
        features: vec![
            GroupedFeature {
                feature: f_a,
                group: DependencyGroupId(0),
            },
            GroupedFeature {
                feature: f_b,
                group: DependencyGroupId(0),
            },
            GroupedFeature {
                feature: f_c,
                group: DependencyGroupId(1),
            },
        ],
    };
    let grp_alloc = allocate_grouped(&grouped_model, budget, 1.0).expect("grouped alloc");
    // Under coherent group variance, naive independent tolerances EXCEED the budget!
    let g0 = indep_alloc.items[0].tolerance + indep_alloc.items[1].tolerance;
    let g1 = 2.0 * indep_alloc.items[2].tolerance;
    let naive_coherent_var = g0 * g0 + g1 * g1;
    assert!(naive_coherent_var > budget * 1.15);
    assert!(grp_alloc.items()[0].tolerance() < indep_alloc.items[0].tolerance);

    // 2. Hierarchical mode-switching backlash consumer reproduces exact rational quantiles.
    let s_model = gear_backlash_model();
    let structured = propagate_structured_population(&s_model).expect("structured propagation");
    let p50 = GearBacklashProbabilityV1::try_new(1, 2).expect("p50");
    let p95 = GearBacklashProbabilityV1::try_new(19, 20).expect("p95");
    let report = GearBacklashConsumerDraftV1 {
        output_unit: GearBacklashLengthUnitV1::Micrometre,
        quantiles: vec![p50, p95],
    }
    .consume(&structured)
    .expect("backlash consumption");
    assert_eq!(report.total_weight(), 64);
    assert_eq!(report.quantiles().len(), 2);
    // Out of weight 64: 4 at -1.0 (interference), 44 at 0.0 (nominal-lash), 12 at 1.0, 4 at 4.0.
    // p50 (rank 32/64) == 0.0 um; p95 (rank 61/64) == 4.0 um!
    assert!((report.quantiles()[0].value().source_value() - 0.0).abs() < 1.0e-15);
    assert!((report.quantiles()[1].value().source_value() - 4.0).abs() < 1.0e-15);
    assert!((report.quantiles()[1].value().metres() - 4.0e-6).abs() < 1.0e-18);
}

#[test]
fn e3_asbuilt_manufacturing_end_to_end_gate() {
    let (model, _) = three_axis_gear_correlation_model();
    let terms = three_axis_terms();
    let log1 = propagate_correlated_stack_logged(&model, &terms).expect("logged run 1");
    let log2 = propagate_correlated_stack_logged(&model, &terms).expect("logged run 2");
    assert_eq!(log1.identity(), log2.identity());
    assert_eq!(log1.canonical_preimage(), log2.canonical_preimage());

    let s_model = gear_backlash_model();
    let structured = propagate_structured_population(&s_model).expect("structured");
    let report = GearBacklashConsumerDraftV1 {
        output_unit: GearBacklashLengthUnitV1::Micrometre,
        quantiles: vec![
            GearBacklashProbabilityV1::try_new(1, 2).expect("p50"),
            GearBacklashProbabilityV1::try_new(15, 16).expect("p9375"),
        ],
    }
    .consume(&structured)
    .expect("backlash report");

    // 4/4 hostile twin refusals:
    // H1: Non-unit-norm correlation factor row refused.
    let h1 = matches!(
        AdmittedCorrelationModel::try_new("gear/bad-norm", nz(1), [1; 32], 2, vec![1.0, 0.0, 0.9, 0.9]),
        Err(CorrelationAdmissionError::NonUnitRow { .. })
    );
    // H2: Non-zero upper-triangle entry refused.
    let h2 = matches!(
        AdmittedCorrelationModel::try_new("gear/bad-upper", nz(1), [1; 32], 2, vec![1.0, 0.1, 0.0, 1.0]),
        Err(CorrelationAdmissionError::InvalidFactorEntry { .. })
    );
    // H3: All-zero semantic digest refused.
    let h3 = matches!(
        AdmittedCorrelationModel::try_new("gear/zero-digest", nz(1), [0; 32], 2, vec![1.0, 0.0, 0.0, 1.0]),
        Err(CorrelationAdmissionError::ZeroDigest)
    );
    // H4: Non-positive / NaN term standard deviation refused.
    let mut bad_terms = terms.clone();
    bad_terms[0].standard_deviation = -1.0e-6;
    let h4 = propagate_correlated_stack_logged(&model, &bad_terms).is_err();

    let refusals = [h1, h2, h3, h4].into_iter().filter(|b| *b).count();
    assert_eq!(refusals, 4);

    println!(
        "E3_ASBUILT_MANUFACTURING_OK corr_std={:.3e} indep_std={:.3e} ratio={:.3} backlash_p94_um={:.3} log_id={} refusals={}/4",
        log1.correlated_standard_deviation(),
        log1.independent_standard_deviation(),
        log1.correlated_standard_deviation() / log1.independent_standard_deviation(),
        report.quantiles()[1].value().source_value(),
        &log1.identity().to_hex()[..16],
        refusals,
    );
}
