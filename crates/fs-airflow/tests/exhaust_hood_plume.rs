//! Integration, conformance, ASHRAE 154 / ASTM F1704 oracle, coupled dish-room
//! Type II WBGT spike, and baffle-grease deposition tests for KM4.4
//! `fs-airflow::hood_component` (`#[cfg(feature = "component")]`).
//!
//! Covers:
//! - `G0` mass, `H2O`, `grease_vapor`, and JANAF-298.15K enthalpy conservation
//!   (`< 1e-11`) via `fs_ports::component::conformance::check_component` for both
//!   Type I (with Stokes baffle grease deposition) and Type II (condensate steam)
//!   hoods, plus 7-word `StateIdentityCharterV2` bit-exact codec roundtrip.
//! - `KX-HOOD-01` ASHRAE 154 light/medium/heavy duty capture-CFM sweep, side-panel
//!   capture credit, cross-draft spillage cliff, and MUA negative-pressure backdraft.
//! - Gas-vs-induction range RTU cooling & exhaust CFM savings proving appliance
//!   radiant heat `Q_r` always enters the kitchen room and is never captured by airflow.
//! - End-to-end coupled Type II 180 °F dish-pit booster steam hood +
//!   `TwoZoneCompartmentComponent` proving an undersized hood drives dish-room RH
//!   and coupled indoor WBGT spikes while conserving mass, `H2O`, and enthalpy.
//! - Type I baffle-filter Stokes grease-aerosol deposition, droplet/velocity
//!   monotonicity, Denver `83.5 kPa` altitude scaling, cancellation, and planted negatives.

#![cfg(feature = "component")]
#![allow(clippy::too_many_lines)]

use fs_airflow::component::{
    DENVER_BAROMETRIC_PRESSURE_PA, KITCHEN_GAS_SPECIES_COUNT, SLOT_GAS_CO2, SLOT_GAS_GREASE_VAPOR,
    SLOT_GAS_H2O, SLOT_GAS_N2, SLOT_GAS_O2, STANDARD_ATMOSPHERE_PA, TwoZoneCompartmentComponent,
    TwoZoneCompartmentConfig, kitchen_gas_density_kg_m3, kitchen_gas_relative_humidity,
    kitchen_gas_stream_effort, kitchen_moist_air_wire_fractions, two_zone_ports,
};
use fs_airflow::hood_component::{
    ExhaustHoodComponent, ExhaustHoodConfig, ExhaustHoodError, ExhaustHoodState,
    HOOD_AUTHORITY_TAG, HOOD_NO_CERTIFICATION_NOTICE, HoodBaffleConfig, HoodDutyClass,
    HoodVirtualOriginPolicy, hood_ports,
};
use fs_airflow::hood_plume::{BaffleFilterSpec, HoodGeometry};
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_math::det;
use fs_ports::component::conformance::{Case, Observed, check_component};
use fs_ports::component::{
    Component, Proposal, STREAM_CARRIED, STREAM_ENTHALPY_RATE, STREAM_MASS_RATE, audit_carried_step,
};

const M3_S_TO_CFM: f64 = 2_118.880_003_289_315;

fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new_clock_free();
    let pool = ArenaPool::new(ArenaConfig::default());
    pool.scope(|arena| {
        f(&Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 4401,
                kernel_id: 44,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        ))
    })
}

fn gas_fractions_with_additives(
    y_h2o: f64,
    y_co2_extra: f64,
    y_grease: f64,
) -> [f64; KITCHEN_GAS_SPECIES_COUNT] {
    let rem = 1.0 - y_h2o - y_co2_extra - y_grease;
    assert!(rem > 0.0, "additive fractions must leave positive dry air");
    let mut y = [0.0_f64; KITCHEN_GAS_SPECIES_COUNT];
    y[SLOT_GAS_H2O] = y_h2o;
    y[SLOT_GAS_CO2] = y_co2_extra + rem * 0.0006;
    y[SLOT_GAS_O2] = rem * 0.2330;
    y[SLOT_GAS_N2] = rem * 0.7664;
    y[SLOT_GAS_GREASE_VAPOR] = y_grease;
    y
}

#[allow(clippy::too_many_arguments)]
fn build_hood_inputs(
    comp: &ExhaustHoodComponent,
    plume_effort: &[f64],
    mua_effort: &[f64],
    exhaust_effort: &[f64],
    room_effort: &[f64],
    q_c: f64,
    q_r: f64,
    room_rad_temp_k: f64,
    m_plume_kg_s: f64,
    v_exhaust_m3_s: f64,
    v_mua_m3_s: f64,
    v_crossdraft_m_s: f64,
    p_atm_pa: f64,
    room_mrt_k: f64,
    room_air_speed_m_s: f64,
) -> Vec<f64> {
    let layout = comp.layout();
    let mut inputs = vec![0.0_f64; layout.input_len()];
    inputs[layout.input_range(hood_ports::PLUME_IN)].copy_from_slice(plume_effort);
    inputs[layout.input_range(hood_ports::MUA_IN)].copy_from_slice(mua_effort);
    inputs[layout.input_range(hood_ports::EXHAUST_OUT)].copy_from_slice(exhaust_effort);
    inputs[layout.input_range(hood_ports::ROOM_SPILL_OUT)].copy_from_slice(room_effort);
    inputs[layout.input_range(hood_ports::APPLIANCE_CONV_HEAT)][0] = q_c;
    inputs[layout.input_range(hood_ports::APPLIANCE_RAD_HEAT)][0] = q_r;
    inputs[layout.input_range(hood_ports::ROOM_RADIANT_OUT)][0] = room_rad_temp_k;
    inputs[layout.input_range(hood_ports::OPERATING_INPUTS)].copy_from_slice(&[
        m_plume_kg_s,
        v_exhaust_m3_s,
        v_mua_m3_s,
        v_crossdraft_m_s,
        p_atm_pa,
    ]);
    inputs[layout.input_range(hood_ports::ROOM_WBGT_CONTEXT)]
        .copy_from_slice(&[room_mrt_k, room_air_speed_m_s]);
    inputs
}

#[test]
fn exhaust_hood_g0_conformance_and_codec_roundtrip() {
    assert_eq!(HOOD_AUTHORITY_TAG, "PreOperationalDesignScreen");
    for forbidden_cert in ["UL 710", "UL 1046", "NFPA 96", "UL 300", "OSHA"] {
        assert!(
            HOOD_NO_CERTIFICATION_NOTICE.contains(forbidden_cert),
            "no-certification notice must explicitly mention {forbidden_cert}"
        );
    }

    let charter = ExhaustHoodComponent::STATE_CHARTER.expect("STATE_CHARTER must be Some");
    assert_eq!(charter.owner, "fs-airflow::ExhaustHood");
    assert_eq!(charter.state_family, "exhaust-hood-plume-v1");

    // 1. Type I heavy-duty charbroiler hood with grease aerosol deposition.
    let type_i = ExhaustHoodComponent::new(ExhaustHoodConfig::for_duty_class(
        HoodDutyClass::HeavyDuty,
        0.5,
    ))
    .expect("valid Type I config");
    let room_y = kitchen_moist_air_wire_fractions(301.15, 0.50, STANDARD_ATMOSPHERE_PA)
        .expect("room moist air");
    let mua_y = kitchen_moist_air_wire_fractions(295.15, 0.45, STANDARD_ATMOSPHERE_PA)
        .expect("mua moist air");
    let plume_y = gas_fractions_with_additives(0.06, 0.04, 0.008);

    let plume_eff =
        kitchen_gas_stream_effort(STANDARD_ATMOSPHERE_PA, 460.0, &plume_y).expect("plume effort");
    let mua_eff =
        kitchen_gas_stream_effort(STANDARD_ATMOSPHERE_PA, 295.15, &mua_y).expect("mua effort");
    let room_eff =
        kitchen_gas_stream_effort(STANDARD_ATMOSPHERE_PA, 301.15, &room_y).expect("room effort");

    let inputs_i = build_hood_inputs(
        &type_i,
        &plume_eff,
        &mua_eff,
        &room_eff,
        &room_eff,
        15_000.0,
        12_000.0,
        301.15,
        0.22,
        0.65,
        0.55,
        0.25,
        STANDARD_ATMOSPHERE_PA,
        318.15,
        0.35,
    );
    let init_i = ExhaustHoodState::clean(301.15).expect("clean state");
    let stale_i = ExhaustHoodState {
        elapsed_s: 120.0,
        deposited_grease_kg: 0.05,
        deposited_grease_temp_k: 340.0,
        last_capture_efficiency: 0.85,
        last_baffle_efficiency: 0.25,
        last_room_heat_load_w: 9_000.0,
        last_wbgt_indoor_k: 305.0,
    };

    with_cx(|cx| {
        let obs_i = check_component(
            &type_i,
            &Case {
                state: &init_i,
                stale: &stale_i,
                dt_s: 30.0,
                inputs: &inputs_i,
            },
            cx,
        )
        .expect("Type I ExhaustHoodComponent conformance");
        let Observed::Stepped {
            receipt: rec_i,
            audit: audit_i,
            ..
        } = obs_i
        else {
            panic!("Type I ExhaustHoodComponent must take full 30 s step");
        };
        assert!(
            audit_i.balance_defect_j.abs() <= rec_i.energy_tolerance_j,
            "Type I energy balance defect exceeded tolerance: {audit_i:?}"
        );

        // Also verify G0 First Law closure when accumulating onto existing grease at a different temperature!
        let obs_accum = check_component(
            &type_i,
            &Case {
                state: &stale_i,
                stale: &init_i,
                dt_s: 30.0,
                inputs: &inputs_i,
            },
            cx,
        )
        .expect("Type I ExhaustHoodComponent non-zero grease accumulation conformance");
        assert!(matches!(obs_accum, Observed::Stepped { .. }));

        let mut next = init_i;
        let mut out = vec![0.0_f64; type_i.layout().output_len()];
        let prop = type_i
            .propose(&init_i, 30.0, &inputs_i, &mut next, &mut out, cx)
            .expect("Type I step");
        assert!(matches!(prop, Proposal::Step(_)));
        assert!(
            next.deposited_grease_kg > 0.0,
            "Type I baffle must accumulate positive grease mass"
        );

        for slot in 0..KITCHEN_GAS_SPECIES_COUNT {
            let stored_old = type_i
                .stored_carried_quantity(&init_i, slot)
                .expect("stored_old");
            let stored_new = type_i
                .stored_carried_quantity(&next, slot)
                .expect("stored_new");
            let slot_audit = audit_carried_step(
                type_i.ports(),
                type_i.layout(),
                30.0,
                &inputs_i,
                &out,
                slot,
                stored_old,
                stored_new,
            )
            .expect("carried audit")
            .expect("species slot audited");
            assert!(
                slot_audit.balance_defect.abs() <= slot_audit.tolerance,
                "species {slot} conservation drift: {slot_audit:?}"
            );
        }

        // Exact 7-word codec roundtrip and identity_words determinism.
        let mut words = Vec::new();
        assert!(type_i.encode_state(&next, &mut words));
        assert_eq!(words.len(), 7);
        let decoded = type_i.decode_state(&words).expect("decode state");
        assert_eq!(decoded, next);
        assert!(type_i.decode_state(&words[..6]).is_none());

        let mut id_a = Vec::new();
        let mut id_b = Vec::new();
        type_i.identity_words(&mut id_a);
        type_i.identity_words(&mut id_b);
        assert_eq!(id_a, id_b);
        assert!(!id_a.is_empty());
    });

    // 2. Type II condensate dish-pit steam hood (zero baffle filter).
    let type_ii = ExhaustHoodComponent::new(ExhaustHoodConfig::for_duty_class(
        HoodDutyClass::TypeIICondensate,
        0.0,
    ))
    .expect("valid Type II config");
    let steam_y = gas_fractions_with_additives(0.15, 0.0, 0.0);
    let steam_eff =
        kitchen_gas_stream_effort(STANDARD_ATMOSPHERE_PA, 355.37, &steam_y).expect("steam effort");
    let inputs_ii = build_hood_inputs(
        &type_ii,
        &steam_eff,
        &mua_eff,
        &room_eff,
        &room_eff,
        6_000.0,
        1_200.0,
        301.15,
        0.18,
        0.55,
        0.48,
        0.15,
        STANDARD_ATMOSPHERE_PA,
        304.15,
        0.25,
    );
    let init_ii = ExhaustHoodState::clean(301.15).expect("clean state");
    let stale_ii = ExhaustHoodState {
        elapsed_s: 60.0,
        deposited_grease_kg: 0.0,
        deposited_grease_temp_k: 310.0,
        last_capture_efficiency: 0.90,
        last_baffle_efficiency: 0.0,
        last_room_heat_load_w: 1_500.0,
        last_wbgt_indoor_k: 300.0,
    };

    with_cx(|cx| {
        let obs_ii = check_component(
            &type_ii,
            &Case {
                state: &init_ii,
                stale: &stale_ii,
                dt_s: 20.0,
                inputs: &inputs_ii,
            },
            cx,
        )
        .expect("Type II ExhaustHoodComponent conformance");
        let Observed::Stepped {
            receipt: rec_ii,
            audit: audit_ii,
            ..
        } = obs_ii
        else {
            panic!("Type II ExhaustHoodComponent must take full 20 s step");
        };
        assert!(
            audit_ii.balance_defect_j.abs() <= rec_ii.energy_tolerance_j,
            "Type II energy balance defect exceeded tolerance: {audit_ii:?}"
        );
    });
}

#[test]
fn exhaust_hood_kx_hood_01_ashrae154_duty_class_capture_cfm_sweep() {
    let room_y =
        kitchen_moist_air_wire_fractions(297.15, 0.45, STANDARD_ATMOSPHERE_PA).expect("room air");
    let room_eff =
        kitchen_gas_stream_effort(STANDARD_ATMOSPHERE_PA, 297.15, &room_y).expect("room effort");
    let plume_y = gas_fractions_with_additives(0.04, 0.03, 0.004);
    let plume_eff =
        kitchen_gas_stream_effort(STANDARD_ATMOSPHERE_PA, 430.0, &plume_y).expect("plume effort");

    let cases = [
        (
            "light_oven_steamer",
            HoodDutyClass::LightDuty,
            2_500.0,
            1_000.0,
            350.0,
            550.0,
        ),
        (
            "medium_griddle_fryer",
            HoodDutyClass::MediumDuty,
            7_500.0,
            3_500.0,
            700.0,
            1_050.0,
        ),
        (
            "heavy_charbroiler",
            HoodDutyClass::HeavyDuty,
            15_000.0,
            12_000.0,
            1_000.0,
            1_450.0,
        ),
    ];

    let mut req_cfm_series = Vec::with_capacity(cases.len());

    with_cx(|cx| {
        for &(label, duty, q_c, q_r, cfm_lo, cfm_hi) in &cases {
            let open_hood = ExhaustHoodComponent::new(ExhaustHoodConfig::for_duty_class(duty, 0.0))
                .expect("open hood");
            let paneled_hood =
                ExhaustHoodComponent::new(ExhaustHoodConfig::for_duty_class(duty, 1.0))
                    .expect("side-panel hood");
            let init = ExhaustHoodState::clean(297.15).expect("clean state");

            // Probe required exhaust flow V_req at nominal calm condition.
            let probe_in = build_hood_inputs(
                &open_hood,
                &plume_eff,
                &room_eff,
                &room_eff,
                &room_eff,
                q_c,
                q_r,
                297.15,
                0.08,
                0.50,
                0.42,
                0.0,
                STANDARD_ATMOSPHERE_PA,
                312.15,
                0.25,
            );
            let mut next = init;
            let mut out = vec![0.0_f64; open_hood.layout().output_len()];
            open_hood
                .propose(&init, 10.0, &probe_in, &mut next, &mut out, cx)
                .expect("probe step");
            let diag = &out[open_hood
                .layout()
                .output_range(hood_ports::HOOD_DIAGNOSTICS)];
            let v_req = diag[1];
            let cfm_req = v_req * M3_S_TO_CFM;
            assert!(
                cfm_req >= cfm_lo && cfm_req <= cfm_hi,
                "{label}: V_req={cfm_req:.1} CFM outside expected ASHRAE 154 band [{cfm_lo}, {cfm_hi}]"
            );
            req_cfm_series.push(cfm_req);

            // Sweep starved (0.5x), threshold (1.0x), design (1.35x) exhaust ratios.
            let mut etas = Vec::new();
            for ratio in [0.50_f64, 1.00_f64, 1.35_f64] {
                let v_exh = ratio * v_req;
                let step_in = build_hood_inputs(
                    &open_hood,
                    &plume_eff,
                    &room_eff,
                    &room_eff,
                    &room_eff,
                    q_c,
                    q_r,
                    297.15,
                    0.05,
                    v_exh,
                    0.85 * v_exh,
                    0.0,
                    STANDARD_ATMOSPHERE_PA,
                    312.15,
                    0.25,
                );
                open_hood
                    .propose(&init, 10.0, &step_in, &mut next, &mut out, cx)
                    .expect("sweep step");
                let d = &out[open_hood
                    .layout()
                    .output_range(hood_ports::HOOD_DIAGNOSTICS)];
                let eta = d[0];
                let q_cap = d[3];
                let q_spill = d[4];
                let q_room = d[5];
                assert!(
                    (q_cap + q_spill - q_c).abs() < 1.0e-10 * q_c,
                    "{label}: convective heat split must conserve Q_c"
                );
                assert!(
                    (q_room - (q_spill + q_r)).abs() < 1.0e-10 * (q_c + q_r),
                    "{label}: total room load must equal Q_spill + Q_r"
                );
                etas.push(eta);
            }
            // Exact smooth mass-bounded C&C law from `fs_airflow::hood_plume`:
            // eta(phi) = phi / (1 + phi^k)^(1/k) with k = 4.0, strictly <= min(phi, 1).
            let exact_eta = |phi: f64| phi / det::pow(1.0 + det::pow(phi, 4.0), 0.25);
            for (idx, ratio) in [0.50_f64, 1.00_f64, 1.35_f64].into_iter().enumerate() {
                let expected = exact_eta(ratio);
                assert!(
                    (etas[idx] - expected).abs() < 1.0e-12,
                    "{label}: eta({ratio}) = {} != exact {expected}",
                    etas[idx]
                );
            }
            assert!(
                etas[0] < 0.50 && etas[0] < etas[1] && etas[1] < etas[2] && etas[2] > 0.90,
                "{label}: unexpected C&C curve etas={etas:?}"
            );

            // Side panels strictly reduce required exhaust flow and raise capture at 1.0x open V_req.
            let panel_in = build_hood_inputs(
                &paneled_hood,
                &plume_eff,
                &room_eff,
                &room_eff,
                &room_eff,
                q_c,
                q_r,
                297.15,
                0.05,
                v_req,
                0.85 * v_req,
                0.0,
                STANDARD_ATMOSPHERE_PA,
                312.15,
                0.25,
            );
            let mut p_out = vec![0.0_f64; paneled_hood.layout().output_len()];
            paneled_hood
                .propose(&init, 10.0, &panel_in, &mut next, &mut p_out, cx)
                .expect("side-panel step");
            let p_diag = &p_out[paneled_hood
                .layout()
                .output_range(hood_ports::HOOD_DIAGNOSTICS)];
            assert!(
                p_diag[1] < v_req * 0.85,
                "{label}: full side panels must reduce V_req by > 15%"
            );
            assert!(
                p_diag[0] > etas[1] + 0.05,
                "{label}: full side panels must raise capture efficiency at fixed CFM: {} vs {}",
                p_diag[0],
                etas[1]
            );
        }
    });

    assert!(
        req_cfm_series[0] < req_cfm_series[1] && req_cfm_series[1] < req_cfm_series[2],
        "ASHRAE 154 duty classes must satisfy V_req_light < V_req_medium < V_req_heavy: {req_cfm_series:?}"
    );
}

#[test]
fn exhaust_hood_crossdraft_spillage_cliff_and_mua_backdraft() {
    let hood = ExhaustHoodComponent::new(ExhaustHoodConfig::for_duty_class(
        HoodDutyClass::MediumDuty,
        0.0,
    ))
    .expect("medium hood");
    let room_y =
        kitchen_moist_air_wire_fractions(297.15, 0.45, STANDARD_ATMOSPHERE_PA).expect("room air");
    let room_eff =
        kitchen_gas_stream_effort(STANDARD_ATMOSPHERE_PA, 297.15, &room_y).expect("room effort");
    let plume_y = gas_fractions_with_additives(0.05, 0.03, 0.004);
    let plume_eff =
        kitchen_gas_stream_effort(STANDARD_ATMOSPHERE_PA, 430.0, &plume_y).expect("plume effort");
    let init = ExhaustHoodState::clean(297.15).expect("clean state");

    let q_c = 7_500.0;
    let q_r = 3_500.0;
    let v_exh = 0.56; // ~1,187 CFM (~1.36x calm V_req = 0.4114 m^3/s)

    with_cx(|cx| {
        let mut prev_eta = 1.0_f64;
        let mut prev_q_room = 0.0_f64;
        let mut last_eta = 1.0_f64;
        for &v_cd in &[0.0_f64, 0.35, 0.75, 1.25, 1.80] {
            let inp = build_hood_inputs(
                &hood,
                &plume_eff,
                &room_eff,
                &room_eff,
                &room_eff,
                q_c,
                q_r,
                297.15,
                0.08,
                v_exh,
                0.85 * v_exh,
                v_cd,
                STANDARD_ATMOSPHERE_PA,
                312.15,
                0.25 + v_cd,
            );
            let mut next = init;
            let mut out = vec![0.0_f64; hood.layout().output_len()];
            hood.propose(&init, 10.0, &inp, &mut next, &mut out, cx)
                .expect("cross-draft step");
            let diag = &out[hood.layout().output_range(hood_ports::HOOD_DIAGNOSTICS)];
            let eta = diag[0];
            let q_room = diag[5];
            if v_cd == 0.0 {
                assert!(eta > 0.90, "calm design CFM must capture > 90%, got {eta}");
            } else {
                assert!(
                    eta < prev_eta,
                    "cross-draft {v_cd} m/s must strictly degrade capture: {eta} vs {prev_eta}"
                );
                assert!(
                    q_room > prev_q_room,
                    "cross-draft {v_cd} m/s must strictly raise kitchen room heat load"
                );
            }
            prev_eta = eta;
            prev_q_room = q_room;
            last_eta = eta;
        }
        assert!(
            last_eta < 0.60,
            "strong 1.8 m/s cross-draft must collapse capture below 60%, got {last_eta}"
        );

        // MUA balance: 85% balanced vs 40% starved triggers negative-pressure backdraft warning.
        let mut next = init;
        let mut out_bal = vec![0.0_f64; hood.layout().output_len()];
        let inp_bal = build_hood_inputs(
            &hood,
            &plume_eff,
            &room_eff,
            &room_eff,
            &room_eff,
            q_c,
            q_r,
            297.15,
            0.08,
            0.60,
            0.51, // 85% MUA
            0.0,
            STANDARD_ATMOSPHERE_PA,
            312.15,
            0.25,
        );
        hood.propose(&init, 10.0, &inp_bal, &mut next, &mut out_bal, cx)
            .expect("balanced MUA");
        let d_bal = &out_bal[hood.layout().output_range(hood_ports::HOOD_DIAGNOSTICS)];
        assert_eq!(d_bal[8], 0.0, "balanced 85% MUA must not flag backdraft");

        let mut out_starved = vec![0.0_f64; hood.layout().output_len()];
        let inp_starved = build_hood_inputs(
            &hood,
            &plume_eff,
            &room_eff,
            &room_eff,
            &room_eff,
            q_c,
            q_r,
            297.15,
            0.08,
            0.60,
            0.24, // 40% MUA
            0.0,
            STANDARD_ATMOSPHERE_PA,
            312.15,
            0.25,
        );
        hood.propose(&init, 10.0, &inp_starved, &mut next, &mut out_starved, cx)
            .expect("starved MUA");
        let d_st = &out_starved[hood.layout().output_range(hood_ports::HOOD_DIAGNOSTICS)];
        assert!(
            d_st[6] > 0.35 && d_st[7] > 5.0 && d_st[8] == 1.0,
            "starved 40% MUA must produce > 5 Pa depressurization and backdraft flag: {d_st:?}"
        );
    });
}

#[test]
fn exhaust_hood_gas_vs_induction_rtu_cooling_and_cfm_savings() {
    let hood = ExhaustHoodComponent::new(ExhaustHoodConfig::for_duty_class(
        HoodDutyClass::MediumDuty,
        0.5,
    ))
    .expect("medium hood");
    let room_y =
        kitchen_moist_air_wire_fractions(297.15, 0.45, STANDARD_ATMOSPHERE_PA).expect("room air");
    let room_eff =
        kitchen_gas_stream_effort(STANDARD_ATMOSPHERE_PA, 297.15, &room_y).expect("room effort");
    let init = ExhaustHoodState::clean(297.15).expect("clean state");

    with_cx(|cx| {
        // Gas open-top range: high convective waste + high radiant load.
        let mut next = init;
        let mut out_gas = vec![0.0_f64; hood.layout().output_len()];
        let inp_gas = build_hood_inputs(
            &hood,
            &room_eff,
            &room_eff,
            &room_eff,
            &room_eff,
            7_000.0,
            2_800.0,
            297.15,
            0.10,
            0.60,
            0.51,
            0.0,
            STANDARD_ATMOSPHERE_PA,
            318.15,
            0.25,
        );
        hood.propose(&init, 10.0, &inp_gas, &mut next, &mut out_gas, cx)
            .expect("gas range");
        let d_gas = &out_gas[hood.layout().output_range(hood_ports::HOOD_DIAGNOSTICS)];
        let q_rad_out_gas = out_gas[hood.layout().output_range(hood_ports::ROOM_RADIANT_OUT)][0];
        assert!(
            (q_rad_out_gas + 2_800.0).abs() < 1.0e-12,
            "100% of gas radiant heat must exit on room_radiant_out even at high CFM"
        );

        // Equivalent-cooking-output induction range (~85% efficient vs ~35% gas):
        // ~800 W convective + 250 W radiant waste at equal ~5.2 kW into-pot output.
        let mut out_ind = vec![0.0_f64; hood.layout().output_len()];
        let inp_ind = build_hood_inputs(
            &hood,
            &room_eff,
            &room_eff,
            &room_eff,
            &room_eff,
            800.0,
            250.0,
            297.15,
            0.03,
            0.60,
            0.51,
            0.0,
            STANDARD_ATMOSPHERE_PA,
            300.15,
            0.25,
        );
        hood.propose(&init, 10.0, &inp_ind, &mut next, &mut out_ind, cx)
            .expect("induction range");
        let d_ind = &out_ind[hood.layout().output_range(hood_ports::HOOD_DIAGNOSTICS)];
        let q_rad_out_ind = out_ind[hood.layout().output_range(hood_ports::ROOM_RADIANT_OUT)][0];
        assert!(
            (q_rad_out_ind + 250.0).abs() < 1.0e-12,
            "100% of induction radiant heat must exit on room_radiant_out"
        );

        let cfm_savings_frac = 1.0 - d_ind[1] / d_gas[1];
        let rtu_load_savings_frac = 1.0 - d_ind[5] / d_gas[5];
        assert!(
            cfm_savings_frac > 0.50,
            "induction must cut required hood CFM by > 50%, got {:.1}%",
            100.0 * cfm_savings_frac
        );
        assert!(
            rtu_load_savings_frac > 0.75,
            "induction must cut room RTU thermal load by > 75%, got {:.1}%",
            100.0 * rtu_load_savings_frac
        );

        // Coupled WBGT probe also reflects the lower radiant load of induction.
        let wbgt_gas = out_gas[hood.layout().output_range(hood_ports::WBGT_PROBE)][0];
        let wbgt_ind = out_ind[hood.layout().output_range(hood_ports::WBGT_PROBE)][0];
        assert!(
            wbgt_gas > wbgt_ind + 1.0,
            "gas radiant environment must produce strictly higher WBGT than induction: {wbgt_gas} vs {wbgt_ind}"
        );
    });
}

#[test]
fn exhaust_hood_type_ii_dish_pit_180f_steam_coupled_two_zone_wbgt_spike() {
    let room_cfg = TwoZoneCompartmentConfig::new(12.0, 3.0, 1.5, STANDARD_ATMOSPHERE_PA)
        .expect("dish room config");
    let dish_room = TwoZoneCompartmentComponent::new(room_cfg).expect("dish room component");
    let type_ii = ExhaustHoodComponent::new(ExhaustHoodConfig::for_duty_class(
        HoodDutyClass::TypeIICondensate,
        0.0,
    ))
    .expect("Type II dish hood");

    let init_y = kitchen_moist_air_wire_fractions(297.15, 0.45, STANDARD_ATMOSPHERE_PA)
        .expect("initial dish room air");
    let mua_eff =
        kitchen_gas_stream_effort(STANDARD_ATMOSPHERE_PA, 297.15, &init_y).expect("mua effort");
    // 180 F booster rinse steam entrained with dish-pit air (saturated vapor/air plume
    // carrying 9.5% H2O by mass at 312.15 K + 1.5 kW convective heat, 350 W radiant).
    let steam_y = gas_fractions_with_additives(0.095, 0.0, 0.0);
    let steam_eff = kitchen_gas_stream_effort(STANDARD_ATMOSPHERE_PA, 312.15, &steam_y)
        .expect("dish-pit steam effort");

    let run_dish_cycle = |v_exh_m3_s: f64| -> (f64, f64, f64, f64) {
        let mut room_state = dish_room
            .initial_state(297.15, 297.15, &init_y, &init_y)
            .expect("initial room state");
        let mut hood_state = ExhaustHoodState::clean(297.15).expect("initial hood state");
        let mut last_wbgt = 0.0_f64;
        let mut last_rh_upper = 0.0_f64;
        let mut last_t_upper = 0.0_f64;
        let mut last_eta = 0.0_f64;

        with_cx(|cx| {
            let mut room_out = vec![0.0_f64; dish_room.layout().output_len()];
            let mut hood_out = vec![0.0_f64; type_ii.layout().output_len()];

            let mut cur_upper_eff = mua_eff;

            for _step in 0..15 {
                // Step 1: Evaluate Type II exhaust hood against current dish-room upper layer.
                let hood_in = build_hood_inputs(
                    &type_ii,
                    &steam_eff,
                    &mua_eff,
                    &cur_upper_eff,
                    &cur_upper_eff,
                    1_500.0,
                    350.0,
                    297.15,
                    0.06,
                    v_exh_m3_s,
                    0.90 * v_exh_m3_s, // 90% MUA leaving realistic room entrainment
                    0.15,
                    STANDARD_ATMOSPHERE_PA,
                    303.15,
                    0.25,
                );
                let mut hood_next = hood_state;
                type_ii
                    .propose(
                        &hood_state,
                        10.0,
                        &hood_in,
                        &mut hood_next,
                        &mut hood_out,
                        cx,
                    )
                    .expect("hood step");
                assert_eq!(
                    hood_next.deposited_grease_kg, 0.0,
                    "Type II dish hood must never deposit Type I grease"
                );
                let h_diag = &hood_out[type_ii.layout().output_range(hood_ports::HOOD_DIAGNOSTICS)];
                assert_eq!(h_diag[9], 0.0, "Type II baffle efficiency must be 0.0");
                last_eta = h_diag[0];

                // Step 2: Negate hood's ROOM_SPILL_OUT stream & ROOM_RADIANT_OUT heat into
                // TwoZoneCompartment upper layer, pairing with a steady dish-room pass-through
                // relief vent on the upper layer so total compartment mass stays balanced while
                // spilled steam & heat accumulate cleanly in the dish-pit upper zone.
                let hood_room_flow =
                    &hood_out[type_ii.layout().output_range(hood_ports::ROOM_SPILL_OUT)];
                let q_rad_from_hood =
                    -hood_out[type_ii.layout().output_range(hood_ports::ROOM_RADIANT_OUT)][0];

                let mut upper_in_flow = [0.0_f64; 11];
                for (dst, &src) in upper_in_flow.iter_mut().zip(hood_room_flow.iter()) {
                    *dst = -src;
                }
                let net_mass_into_upper = upper_in_flow[STREAM_MASS_RATE];
                if net_mass_into_upper > 0.0 {
                    // Excess air/steam spills out of dish-room pass-through at current upper state.
                    upper_in_flow[STREAM_MASS_RATE] -= net_mass_into_upper;
                    upper_in_flow[STREAM_ENTHALPY_RATE] -= net_mass_into_upper * cur_upper_eff[1];
                    for i in 0..KITCHEN_GAS_SPECIES_COUNT {
                        upper_in_flow[STREAM_CARRIED + i] -=
                            net_mass_into_upper * cur_upper_eff[STREAM_CARRIED + i];
                    }
                } else {
                    // Ambient makeup air enters dish-room pass-through at mua_eff.
                    let m_in = -net_mass_into_upper;
                    upper_in_flow[STREAM_MASS_RATE] += m_in;
                    upper_in_flow[STREAM_ENTHALPY_RATE] += m_in * mua_eff[1];
                    for i in 0..KITCHEN_GAS_SPECIES_COUNT {
                        upper_in_flow[STREAM_CARRIED + i] += m_in * mua_eff[STREAM_CARRIED + i];
                    }
                }
                let lower_in_flow = [0.0_f64; 11];

                let mut room_in = vec![0.0_f64; dish_room.layout().input_len()];
                room_in[dish_room.layout().input_range(two_zone_ports::UPPER_STREAM)]
                    .copy_from_slice(&upper_in_flow);
                room_in[dish_room.layout().input_range(two_zone_ports::LOWER_STREAM)]
                    .copy_from_slice(&lower_in_flow);
                room_in[dish_room.layout().input_range(two_zone_ports::UPPER_HEAT)][0] =
                    0.5 * q_rad_from_hood;
                room_in[dish_room.layout().input_range(two_zone_ports::LOWER_HEAT)][0] =
                    0.5 * q_rad_from_hood;
                room_in[dish_room
                    .layout()
                    .input_range(two_zone_ports::AMBIENT_PRESSURE)][0] = STANDARD_ATMOSPHERE_PA;
                room_in[dish_room
                    .layout()
                    .input_range(two_zone_ports::RADIANT_CONTEXT)]
                .copy_from_slice(&[303.15, 0.25]);

                let mut room_next = room_state.clone();
                let prop = dish_room
                    .propose(
                        &room_state,
                        10.0,
                        &room_in,
                        &mut room_next,
                        &mut room_out,
                        cx,
                    )
                    .expect("dish room step");
                assert!(matches!(prop, Proposal::Step(_)));

                cur_upper_eff.copy_from_slice(
                    &room_out[dish_room
                        .layout()
                        .output_range(two_zone_ports::UPPER_STREAM)],
                );
                let telem = &room_out[dish_room
                    .layout()
                    .output_range(two_zone_ports::ZONE_TELEMETRY)];
                last_t_upper = telem[1];
                last_rh_upper = telem[7];
                last_wbgt = hood_out[type_ii.layout().output_range(hood_ports::WBGT_PROBE)][0];

                room_state = room_next;
                hood_state = hood_next;
            }
        });
        (last_eta, last_t_upper, last_rh_upper, last_wbgt)
    };

    let (eta_sized, t_sized, rh_sized, wbgt_sized) = run_dish_cycle(0.55);
    let (eta_under, t_under, rh_under, wbgt_under) = run_dish_cycle(0.12);

    assert!(
        eta_sized > 0.95 && eta_under < 0.70,
        "sized Type II must capture > 95% ({eta_sized}) while undersized captures < 70% ({eta_under})"
    );
    assert!(
        rh_under > rh_sized + 0.08,
        "undersized dish hood must spike dish-room RH: under={rh_under:.3} vs sized={rh_sized:.3}"
    );
    assert!(
        t_under > t_sized + 3.0,
        "undersized dish hood must heat dish-room upper layer: under={t_under:.2} K vs sized={t_sized:.2} K"
    );
    assert!(
        wbgt_under > wbgt_sized + 1.5,
        "undersized dish hood must spike coupled indoor WBGT: under={wbgt_under:.2} K vs sized={wbgt_sized:.2} K"
    );
}

#[test]
fn exhaust_hood_type_i_baffle_grease_deposition_and_stokes_monotonicity() {
    let mut cfg_small = ExhaustHoodConfig::for_duty_class(HoodDutyClass::HeavyDuty, 0.5);
    let mut cfg_large = cfg_small;
    cfg_small.baffle_config = Some(HoodBaffleConfig {
        filter_spec: BaffleFilterSpec::new(0.020, 0.35, 2.0),
        slot_area_m2: 0.08,
        droplet_diameter_m: 3.0e-6,
        droplet_density_kg_m3: 915.0,
    });
    cfg_large.baffle_config = Some(HoodBaffleConfig {
        filter_spec: BaffleFilterSpec::new(0.020, 0.35, 2.0),
        slot_area_m2: 0.08,
        droplet_diameter_m: 18.0e-6,
        droplet_density_kg_m3: 915.0,
    });

    let hood_small = ExhaustHoodComponent::new(cfg_small).expect("small droplet hood");
    let hood_large = ExhaustHoodComponent::new(cfg_large).expect("large droplet hood");

    let room_y =
        kitchen_moist_air_wire_fractions(300.15, 0.45, STANDARD_ATMOSPHERE_PA).expect("room air");
    let room_eff =
        kitchen_gas_stream_effort(STANDARD_ATMOSPHERE_PA, 300.15, &room_y).expect("room effort");
    let plume_y = gas_fractions_with_additives(0.05, 0.04, 0.008);
    let plume_eff =
        kitchen_gas_stream_effort(STANDARD_ATMOSPHERE_PA, 450.0, &plume_y).expect("plume effort");

    with_cx(|cx| {
        let mut st_small = ExhaustHoodState::clean(300.15).expect("clean state");
        let mut st_large = ExhaustHoodState::clean(300.15).expect("clean state");
        let mut out_small = vec![0.0_f64; hood_small.layout().output_len()];
        let mut out_large = vec![0.0_f64; hood_large.layout().output_len()];

        let inp_small = build_hood_inputs(
            &hood_small,
            &plume_eff,
            &room_eff,
            &room_eff,
            &room_eff,
            14_000.0,
            10_000.0,
            300.15,
            0.25,
            0.65,
            0.55,
            0.0,
            STANDARD_ATMOSPHERE_PA,
            316.15,
            0.30,
        );
        let inp_large = build_hood_inputs(
            &hood_large,
            &plume_eff,
            &room_eff,
            &room_eff,
            &room_eff,
            14_000.0,
            10_000.0,
            300.15,
            0.25,
            0.65,
            0.55,
            0.0,
            STANDARD_ATMOSPHERE_PA,
            316.15,
            0.30,
        );

        let mut prev_mass = 0.0_f64;
        for _ in 0..10 {
            let mut next_s = st_small;
            let mut next_l = st_large;
            hood_small
                .propose(&st_small, 60.0, &inp_small, &mut next_s, &mut out_small, cx)
                .expect("small droplet step");
            hood_large
                .propose(&st_large, 60.0, &inp_large, &mut next_l, &mut out_large, cx)
                .expect("large droplet step");
            assert!(next_l.deposited_grease_kg > prev_mass);
            prev_mass = next_l.deposited_grease_kg;
            st_small = next_s;
            st_large = next_l;
        }

        let d_small = &out_small[hood_small
            .layout()
            .output_range(hood_ports::HOOD_DIAGNOSTICS)];
        let d_large = &out_large[hood_large
            .layout()
            .output_range(hood_ports::HOOD_DIAGNOSTICS)];
        assert!(
            d_large[9] > d_small[9] + 0.25,
            "18 um grease droplets must capture much more strongly than 3 um droplets: {:.3} vs {:.3}",
            d_large[9],
            d_small[9]
        );
        assert!(
            st_large.deposited_grease_kg > st_small.deposited_grease_kg * 3.0,
            "cumulative baffle deposition must reflect Stokes inertia separation"
        );
        // Exact grease mass conservation across captured plume -> deposited + duct.
        let m_gr_cap = d_large[0] * 0.25 * 0.008;
        assert!(
            ((d_large[10] + d_large[11]) - m_gr_cap).abs() < 1.0e-12,
            "deposited + duct grease must equal captured plume grease identically"
        );
    });
}

#[test]
fn exhaust_hood_denver_altitude_83_5_kpa_scaling() {
    let hood = ExhaustHoodComponent::new(ExhaustHoodConfig::for_duty_class(
        HoodDutyClass::MediumDuty,
        0.0,
    ))
    .expect("medium hood");
    let init = ExhaustHoodState::clean(297.15).expect("clean state");

    let sea_y =
        kitchen_moist_air_wire_fractions(297.15, 0.45, STANDARD_ATMOSPHERE_PA).expect("sea air");
    let den_y = kitchen_moist_air_wire_fractions(297.15, 0.45, DENVER_BAROMETRIC_PRESSURE_PA)
        .expect("denver air");
    let sea_eff =
        kitchen_gas_stream_effort(STANDARD_ATMOSPHERE_PA, 297.15, &sea_y).expect("sea effort");
    let den_eff = kitchen_gas_stream_effort(DENVER_BAROMETRIC_PRESSURE_PA, 297.15, &den_y)
        .expect("denver effort");

    let rho_sea =
        kitchen_gas_density_kg_m3(STANDARD_ATMOSPHERE_PA, 297.15, &sea_y).expect("rho sea");
    let rho_den = kitchen_gas_density_kg_m3(DENVER_BAROMETRIC_PRESSURE_PA, 297.15, &den_y)
        .expect("rho denver");
    assert!(rho_den < rho_sea * 0.85);

    with_cx(|cx| {
        let mut next = init;
        let mut out_sea = vec![0.0_f64; hood.layout().output_len()];
        let mut out_den = vec![0.0_f64; hood.layout().output_len()];
        let inp_sea = build_hood_inputs(
            &hood,
            &sea_eff,
            &sea_eff,
            &sea_eff,
            &sea_eff,
            8_000.0,
            3_000.0,
            297.15,
            0.10,
            0.40,
            0.34,
            0.0,
            STANDARD_ATMOSPHERE_PA,
            312.15,
            0.25,
        );
        let inp_den = build_hood_inputs(
            &hood,
            &den_eff,
            &den_eff,
            &den_eff,
            &den_eff,
            8_000.0,
            3_000.0,
            297.15,
            0.10,
            0.40,
            0.34,
            0.0,
            DENVER_BAROMETRIC_PRESSURE_PA,
            312.15,
            0.25,
        );
        hood.propose(&init, 10.0, &inp_sea, &mut next, &mut out_sea, cx)
            .expect("sea level");
        hood.propose(&init, 10.0, &inp_den, &mut next, &mut out_den, cx)
            .expect("denver");

        let v_req_sea = out_sea[hood.layout().output_range(hood_ports::HOOD_DIAGNOSTICS)][1];
        let v_req_den = out_den[hood.layout().output_range(hood_ports::HOOD_DIAGNOSTICS)][1];
        let m_exh_sea =
            -out_sea[hood.layout().output_range(hood_ports::EXHAUST_OUT)][STREAM_MASS_RATE];
        let m_exh_den =
            -out_den[hood.layout().output_range(hood_ports::EXHAUST_OUT)][STREAM_MASS_RATE];

        assert!(
            v_req_den > v_req_sea * 1.05,
            "Denver 83.5 kPa must require higher volumetric capture flow than sea level: {v_req_den} vs {v_req_sea}"
        );
        assert!(
            m_exh_den < m_exh_sea * 0.85,
            "Denver 83.5 kPa must exhaust less air mass at equal ACFM: {m_exh_den} vs {m_exh_sea}"
        );
        let rh_den = kitchen_gas_relative_humidity(DENVER_BAROMETRIC_PRESSURE_PA, 297.15, &den_y)
            .expect("rh denver");
        assert!((rh_den - 0.45).abs() < 1.0e-6);
    });
}

#[test]
fn exhaust_hood_planted_negatives_and_cancellation() {
    // 1. Type II hood carrying a Type I baffle filter must be refused.
    let mut bad_type_ii = ExhaustHoodConfig::for_duty_class(HoodDutyClass::TypeIICondensate, 0.0);
    bad_type_ii.baffle_config = Some(HoodBaffleConfig::standard_type_i());
    assert!(matches!(
        ExhaustHoodComponent::new(bad_type_ii),
        Err(ExhaustHoodError::InvalidConfig(_))
    ));

    // 2. Virtual origin above hood height must be refused.
    let mut bad_vo = ExhaustHoodConfig::for_duty_class(HoodDutyClass::LightDuty, 0.0);
    bad_vo.virtual_origin_policy = HoodVirtualOriginPolicy::ExplicitMeters(1.50);
    assert!(matches!(
        ExhaustHoodComponent::new(bad_vo),
        Err(ExhaustHoodError::InvalidConfig(_))
    ));

    // 3. Invalid canopy geometry (side_panel_fraction > 1) must be refused.
    let mut bad_geom = ExhaustHoodConfig::for_duty_class(HoodDutyClass::LightDuty, 0.0);
    bad_geom.hood_geometry = HoodGeometry::standard_type_i(1.1, 1.2, 1.0, 0.15, 1.25);
    assert!(matches!(
        ExhaustHoodComponent::new(bad_geom),
        Err(ExhaustHoodError::InvalidConfig(_))
    ));

    // 4. Runtime invalid inputs: negative Q_c, negative cross-draft, low P_atm, bad dt_s, NaN.
    let hood = ExhaustHoodComponent::new(ExhaustHoodConfig::for_duty_class(
        HoodDutyClass::MediumDuty,
        0.5,
    ))
    .expect("valid hood");
    let room_y =
        kitchen_moist_air_wire_fractions(297.15, 0.45, STANDARD_ATMOSPHERE_PA).expect("room air");
    let room_eff =
        kitchen_gas_stream_effort(STANDARD_ATMOSPHERE_PA, 297.15, &room_y).expect("room effort");
    let init = ExhaustHoodState::clean(297.15).expect("clean state");
    let base_in = build_hood_inputs(
        &hood,
        &room_eff,
        &room_eff,
        &room_eff,
        &room_eff,
        5_000.0,
        2_000.0,
        297.15,
        0.05,
        0.40,
        0.34,
        0.0,
        STANDARD_ATMOSPHERE_PA,
        310.15,
        0.25,
    );

    with_cx(|cx| {
        let mut next = init;
        let mut out = vec![0.0_f64; hood.layout().output_len()];

        // Non-positive dt_s.
        assert!(matches!(
            hood.propose(&init, 0.0, &base_in, &mut next, &mut out, cx),
            Err(ExhaustHoodError::InvalidInput(_))
        ));

        // Negative Q_c.
        let mut neg_qc = base_in.clone();
        neg_qc[hood.layout().input_range(hood_ports::APPLIANCE_CONV_HEAT)][0] = -100.0;
        assert!(matches!(
            hood.propose(&init, 10.0, &neg_qc, &mut next, &mut out, cx),
            Err(ExhaustHoodError::InvalidInput(_))
        ));

        // Negative cross-draft.
        let mut neg_cd = base_in.clone();
        neg_cd[hood.layout().input_range(hood_ports::OPERATING_INPUTS)][3] = -0.5;
        assert!(matches!(
            hood.propose(&init, 10.0, &neg_cd, &mut next, &mut out, cx),
            Err(ExhaustHoodError::InvalidInput(_))
        ));

        // Out-of-range barometric pressure.
        let mut bad_p = base_in.clone();
        bad_p[hood.layout().input_range(hood_ports::OPERATING_INPUTS)][4] = 5_000.0;
        assert!(matches!(
            hood.propose(&init, 10.0, &bad_p, &mut next, &mut out, cx),
            Err(ExhaustHoodError::InvalidInput(_))
        ));

        // NaN input.
        let mut nan_in = base_in.clone();
        nan_in[hood.layout().input_range(hood_ports::APPLIANCE_RAD_HEAT)][0] = f64::NAN;
        assert!(matches!(
            hood.propose(&init, 10.0, &nan_in, &mut next, &mut out, cx),
            Err(ExhaustHoodError::InvalidInput(_))
        ));
    });

    // 5. Cancelled Cx gate must refuse immediately with ExhaustHoodError::Cancelled.
    let gate = CancelGate::new_clock_free();
    gate.request();
    let pool = ArenaPool::new(ArenaConfig::default());
    pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 4402,
                kernel_id: 44,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        let mut next = init;
        let mut out = vec![0.0_f64; hood.layout().output_len()];
        assert!(matches!(
            hood.propose(&init, 10.0, &base_in, &mut next, &mut out, &cx),
            Err(ExhaustHoodError::Cancelled)
        ));
        assert_eq!(next, init);
    });
}
