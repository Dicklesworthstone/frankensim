//! Integration and policy tests for `KM7.2` commercial-kitchen decision-directed
//! active sensing (`fs-voi::kitchen_sensing`).
//!
//! Verifies:
//! - Hard weekly crew-burden ceiling `<= 3` prompts/week (`MAX_WEEKLY_PROMPTS = 3`).
//! - Global full-menu `EOL < $25/wk` `STOP` gate emitting exactly `0` prompts.
//! - `fs-tropical` schedule slack gating deferring zero-slack bottleneck stations.
//! - Direct `unknowns.tsv` parsing, deterministic bit-identical ranking,
//!   `Color::Estimated` non-promotion, and Law V-L16 OEM brand screening.

#![forbid(unsafe_code)]
#![allow(clippy::too_many_lines)]

use fs_evidence::Color;
use fs_voi::kitchen_sensing::{
    DEFAULT_EOL_STOP_THRESHOLD_USD_PER_WEEK, DeferredUnknownReason, KitchenSensingConfig,
    KitchenSensingError, MAX_WEEKLY_PROMPTS, SENSING_AUTHORITY_TAG,
    SENSING_NO_CERTIFICATION_NOTICE, SensingPlanDecision, SensingPromptKind, UnknownBoundsRow,
    parse_unknowns_tsv, plan_weekly_kitchen_sensing,
};
use fs_voi::{DesignEstimate, Uncertainty};

fn make_candidate(
    id: &str,
    family: &str,
    station: &str,
    kind: SensingPromptKind,
    base_cost_wk: f64,
    base_std_wk: f64,
    alt_cost_wk: f64,
    alt_std_wk: f64,
    labor_cost_usd: f64,
    slack_min: f64,
    req_min: f64,
) -> UnknownBoundsRow {
    UnknownBoundsRow {
        unknown_id: id.to_string(),
        dish_family: family.to_string(),
        station_id: station.to_string(),
        prompt_kind: kind,
        prompt_text: format!("Measure {family} at {station} before T-1 prep close"),
        decision_alternatives: vec![
            DesignEstimate::new(
                "baseline_recipe",
                base_cost_wk,
                Uncertainty {
                    numerical: 0.0,
                    statistical: 0.4 * base_std_wk,
                    model: 0.9 * base_std_wk,
                },
            ),
            DesignEstimate::new(
                "calibrated_adjustment",
                alt_cost_wk,
                Uncertainty {
                    numerical: 0.0,
                    statistical: 0.4 * alt_std_wk,
                    model: 0.9 * alt_std_wk,
                },
            ),
        ],
        target_alternative: "baseline_recipe".to_string(),
        measurement_reduction: 0.75,
        labor_cost_usd,
        schedule_slack_minutes: slack_min,
        station_window_minutes: 60.0,
        required_measurement_minutes: req_min,
    }
}

#[test]
fn kitchen_sensing_hard_cap_at_3_prompts_and_highest_evpi_ranking() {
    assert_eq!(MAX_WEEKLY_PROMPTS, 3);
    assert!((DEFAULT_EOL_STOP_THRESHOLD_USD_PER_WEEK - 25.0).abs() < 1.0e-12);
    assert_eq!(SENSING_AUTHORITY_TAG, "PreOperationalDesignScreen");
    assert!(SENSING_NO_CERTIFICATION_NOTICE.contains("<= 3"));

    // 7 distinct high-EVPI unknowns across kitchen families -> MUST emit <= 3 highest-value prompts!
    let candidates = vec![
        make_candidate(
            "unk-braise-yield",
            "braised_proteins",
            "combi-station-1",
            SensingPromptKind::ManualPassScaleWeighIn,
            1_200.0,
            260.0,
            1_180.0,
            60.0,
            8.0,
            40.0,
            4.0,
        ),
        make_candidate(
            "unk-fry-oil-pickup",
            "fried_breaded",
            "fry-line-1",
            SensingPromptKind::ManualPassScaleWeighIn,
            950.0,
            190.0,
            940.0,
            40.0,
            7.0,
            35.0,
            3.0,
        ),
        make_candidate(
            "unk-walkin-condenser",
            "cold_chain_walkin",
            "walkin-cooler-1",
            SensingPromptKind::WalkInCondenserDeltaTCheck,
            800.0,
            320.0,
            790.0,
            50.0,
            6.0,
            50.0,
            4.0,
        ),
        make_candidate(
            "unk-roast-starch",
            "roasted_starch",
            "deck-oven-1",
            SensingPromptKind::CoreTempProbeCheck,
            600.0,
            95.0,
            595.0,
            25.0,
            8.0,
            30.0,
            4.0,
        ),
        make_candidate(
            "unk-gasket-leak",
            "cold_chain_walkin",
            "walkin-freezer-1",
            SensingPromptKind::DoorGasketCheck,
            700.0,
            110.0,
            695.0,
            30.0,
            9.0,
            25.0,
            5.0,
        ),
        make_candidate(
            "unk-combi-rh",
            "braised_proteins",
            "combi-station-2",
            SensingPromptKind::CombiHumidityVerification,
            500.0,
            85.0,
            495.0,
            20.0,
            10.0,
            20.0,
            5.0,
        ),
        make_candidate(
            "unk-chilled-salad",
            "chilled_salads",
            "garde-manger-1",
            SensingPromptKind::CoreTempProbeCheck,
            400.0,
            75.0,
            395.0,
            15.0,
            10.0,
            45.0,
            3.0,
        ),
    ];

    let plan = plan_weekly_kitchen_sensing(&candidates, &KitchenSensingConfig::default())
        .expect("weekly sensing plan");
    assert!(matches!(plan.color, Color::Estimated { .. }));
    assert_eq!(plan.decision, SensingPlanDecision::Act { prompt_count: 3 });
    assert_eq!(plan.prompts.len(), 3);
    assert_eq!(plan.prompts[0].rank, 1);
    assert_eq!(plan.prompts[1].rank, 2);
    assert_eq!(plan.prompts[2].rank, 3);
    // Highest priority score must be strictly ordered top-to-bottom.
    assert!(plan.prompts[0].priority_score >= plan.prompts[1].priority_score);
    assert!(plan.prompts[1].priority_score >= plan.prompts[2].priority_score);
    // Condenser delta-T (highest EVPI / lowest cost / high slack) must rank #1.
    assert_eq!(plan.prompts[0].unknown_id, "unk-walkin-condenser");
    // Remaining 4 candidates must be transparently recorded as deferred due to the <= 3/wk cap.
    assert_eq!(plan.deferred.len(), 4);
    assert!(
        plan.deferred
            .iter()
            .all(|d| d.reason == DeferredUnknownReason::ExceedsWeeklyPromptCap)
    );
}

#[test]
fn kitchen_sensing_stop_gate_emits_zero_prompts_when_eol_below_25_usd_wk() {
    // Two well-separated decisions where total weekly EOL is far below $25/wk.
    let robust_candidates = vec![
        make_candidate(
            "unk-robust-1",
            "braised_proteins",
            "combi-station-1",
            SensingPromptKind::ManualPassScaleWeighIn,
            1_000.0,
            12.0,
            1_080.0,
            10.0,
            5.0,
            40.0,
            3.0,
        ),
        make_candidate(
            "unk-robust-2",
            "roasted_starch",
            "deck-oven-1",
            SensingPromptKind::CoreTempProbeCheck,
            600.0,
            15.0,
            650.0,
            12.0,
            5.0,
            35.0,
            3.0,
        ),
    ];

    let plan = plan_weekly_kitchen_sensing(&robust_candidates, &KitchenSensingConfig::default())
        .expect("robust STOP plan");
    assert!(
        plan.total_eol_usd_per_week < 25.0,
        "expected total EOL < $25/wk, got ${:.2}/wk",
        plan.total_eol_usd_per_week
    );
    assert!(
        matches!(plan.decision, SensingPlanDecision::Stop { .. }),
        "EOL < $25/wk must trigger explicit STOP decision"
    );
    assert!(
        plan.prompts.is_empty(),
        "STOP gate must emit exactly 0 crew prompts"
    );
    assert_eq!(plan.deferred.len(), 2);
    assert!(
        plan.deferred
            .iter()
            .all(|d| d.reason == DeferredUnknownReason::GlobalEolStopGate)
    );
}

#[test]
fn kitchen_sensing_tropical_schedule_slack_defers_zero_slack_bottleneck_stations() {
    let candidates = vec![
        // Zero-slack critical-path rush station: MUST be deferred despite high EVPI!
        make_candidate(
            "unk-rush-bottleneck",
            "fried_breaded",
            "rush-fryer-bottleneck",
            SensingPromptKind::ManualPassScaleWeighIn,
            1_000.0,
            350.0,
            990.0,
            30.0,
            5.0,
            0.0, // 0 min tropical slack < 5 min required!
            5.0,
        ),
        // High labor cost exceeding EVPI: MUST be deferred as NonPositiveNetValue!
        make_candidate(
            "unk-expensive-check",
            "chilled_salads",
            "garde-manger-1",
            SensingPromptKind::CoreTempProbeCheck,
            500.0,
            45.0,
            495.0,
            10.0,
            80.0, // $80 labor > ~$15 EVPI!
            40.0,
            4.0,
        ),
        // Slack-feasible positive-EVPI T-1 station: selected!
        make_candidate(
            "unk-t1-braise",
            "braised_proteins",
            "prep-table-1",
            SensingPromptKind::ManualPassScaleWeighIn,
            1_100.0,
            220.0,
            1_090.0,
            40.0,
            8.0,
            35.0,
            4.0,
        ),
    ];

    let plan = plan_weekly_kitchen_sensing(&candidates, &KitchenSensingConfig::default())
        .expect("slack-gated plan");
    assert_eq!(plan.decision, SensingPlanDecision::Act { prompt_count: 1 });
    assert_eq!(plan.prompts.len(), 1);
    assert_eq!(plan.prompts[0].unknown_id, "unk-t1-braise");
    assert!(plan.deferred.iter().any(|d| {
        d.unknown_id == "unk-rush-bottleneck"
            && d.reason == DeferredUnknownReason::InsufficientScheduleSlack
    }));
    assert!(plan.deferred.iter().any(|d| {
        d.unknown_id == "unk-expensive-check"
            && d.reason == DeferredUnknownReason::NonPositiveNetValue
    }));
}

#[test]
fn kitchen_sensing_parses_unknowns_tsv_replay_and_refuses_cap_or_oem_violations() {
    let tsv = "\
# Commercial kitchen weekly unknowns bounds (Law V-L16 clean)
unknown_id\tdish_family\tstation_id\tprompt_kind\tprompt_text\tbaseline_cost_usd_wk\tbaseline_std_usd_wk\talt_cost_usd_wk\talt_std_usd_wk\tmeasurement_reduction\tlabor_cost_usd\tschedule_slack_min\trequired_measurement_min
unk-1\tbraised_proteins\tcombi-1\tmanual_pass_scale_weigh_in\tWeigh 1 full pan braised protein post-cook\t1200\t220\t1185\t40\t0.75\t8\t40\t4
unk-2\twalkin_cold_chain\twalkin-1\twalkin_condenser_delta_t_check\tLog condenser air-on and air-off delta-T\t900\t280\t890\t50\t0.80\t6\t45\t4
unk-3\tfried_breaded\tfry-1\tcore_temp_probe_check\tProbe 3 breaded chicken pieces at basket lift\t850\t180\t840\t35\t0.70\t7\t30\t3
unk-4\troasted_starch\toven-1\tcore_temp_probe_check\tVerify pan center temperature at T-1 pull\t700\t140\t695\t30\t0.70\t9\t25\t4
";
    let rows = parse_unknowns_tsv(tsv).expect("parse valid unknowns.tsv");
    assert_eq!(rows.len(), 4);

    let cfg = KitchenSensingConfig::default();
    let plan_a = plan_weekly_kitchen_sensing(&rows, &cfg).expect("plan A");
    let reversed: Vec<UnknownBoundsRow> = rows.iter().rev().cloned().collect();
    let plan_b = plan_weekly_kitchen_sensing(&reversed, &cfg).expect("plan B");
    assert_eq!(
        plan_a.prompts, plan_b.prompts,
        "ranking must be order-independent"
    );
    assert_eq!(plan_a.prompts.len(), 3);

    // Planted negative 1: requesting > 3 prompts/week must refuse.
    let bad_cap = KitchenSensingConfig {
        max_prompts_per_week: 4,
        eol_stop_threshold_usd_per_week: 25.0,
    };
    assert!(matches!(
        plan_weekly_kitchen_sensing(&rows, &bad_cap),
        Err(KitchenSensingError::InvalidConfig(_))
    ));

    // Planted negative 2: OEM brand token in unknowns.tsv must refuse under Law V-L16.
    let oem_tsv = "\
unknown_id\tdish_family\tstation_id\tprompt_kind\tprompt_text\tbaseline_cost_usd_wk\tbaseline_std_usd_wk\talt_cost_usd_wk\talt_std_usd_wk\tmeasurement_reduction\tlabor_cost_usd\tschedule_slack_min\trequired_measurement_min
unk-oem\tbraised_proteins\tcombi-1\tcombi_humidity_verification\tCheck Rational combi humidity sensor\t1000\t200\t990\t40\t0.75\t8\t30\t4
";
    assert!(matches!(
        parse_unknowns_tsv(oem_tsv),
        Err(KitchenSensingError::OemBrandTokenDetected { token, .. }) if token == "rational"
    ));
}
