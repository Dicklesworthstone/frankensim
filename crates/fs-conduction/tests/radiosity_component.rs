//! Conformance, G0/G1 analytical, spectral IR, emissivity-shift, heat-lamp
//! mounting-height, and Wave-1 thermal-lethality/Maillard probe tests for KM4.1
//! (`EnclosureRadiosityComponent` + `ThermalLethalityAndSurfaceKineticsProbe`).
//!
//! Run with:
//! `cargo test -p fs-conduction --features component --test radiosity_component --locked`
#![cfg(feature = "component")]

use std::collections::BTreeMap;
use std::f64::consts::PI;

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_blake3::hash_domain;
use fs_conduction::ConductionError;
use fs_conduction::component::{
    COOKWARE_SURFACE_LAW_ID, EnclosureRadiosityComponent, FDA_DANGER_ZONE_HIGH_K,
    FDA_DANGER_ZONE_LOW_K, LethalityBasis, LethalityProbeState, MAILLARD_LAW_ID,
    MaillardKineticsSpec, PASTEURIZATION_LAW_ID, PROBE_AUTHORITY_CLASS,
    PROBE_REGULATORY_DISCLAIMER, PasteurizationSpec, ThermalLethalityAndSurfaceKineticsProbe,
    cookware_emissivity_from_card, heat_lamp_enclosure_view_factors,
    parallel_rectangles_view_factor,
};
use fs_conduction::radiation::{
    STEFAN_BOLTZMANN_W_M2_K4 as SIGMA, ViewFactorEvidence, ViewFactorMatrix, ViewFactorTolerance,
};
use fs_evidence::ValidityDomain;
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_matdb::{ConstitutiveModelCard, InitialStatePolicy, LawId, LawParameter, Provenance};
use fs_math::det;
use fs_ports::component::conformance::{Case, Observed, check_component, check_port_tangent};
use fs_ports::component::{Component, PortTangent, Proposal};
use fs_qty::Dims;

fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new_clock_free();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let key = StreamKey {
            seed: 4101,
            kernel_id: 4101,
            tile: 0,
            iteration: 0,
        };
        f(&Cx::new(
            &gate,
            arena,
            key,
            Budget::INFINITE,
            ExecMode::Deterministic,
        ))
    })
}

fn fourth_power(x: f64) -> f64 {
    let s = x * x;
    s * s
}

fn cookware_card(eps_clean: f64, eps_seasoned: f64) -> ConstitutiveModelCard {
    let src = hash_domain("org.frankensim.test.km41", b"cookware-surface-card");
    ConstitutiveModelCard {
        law: LawId(COOKWARE_SURFACE_LAW_ID.to_string()),
        law_version: 1,
        parameters: BTreeMap::from([
            (
                "emissivity_clean".to_string(),
                LawParameter {
                    value: eps_clean,
                    dims: Dims::NONE,
                },
            ),
            (
                "emissivity_seasoned_oxidized".to_string(),
                LawParameter {
                    value: eps_seasoned,
                    dims: Dims::NONE,
                },
            ),
        ]),
        state_schema_version: 0,
        initial_state: InitialStatePolicy::ZeroInternalState,
        validity: ValidityDomain::unconstrained().with("T", 253.15, 723.15),
        sources: vec![src],
        provenance: Provenance {
            source: "KM0.4 cookware surface fixture".to_string(),
            license: "CC0-1.0".to_string(),
            artifact: Some(src),
        },
    }
}

fn beef_pasteurization_card() -> ConstitutiveModelCard {
    let src = hash_domain("org.frankensim.test.km41", b"usda-beef-card");
    ConstitutiveModelCard {
        law: LawId(PASTEURIZATION_LAW_ID.to_string()),
        law_version: 1,
        parameters: BTreeMap::from([
            (
                "t_ref_k".to_string(),
                LawParameter {
                    value: 333.15,
                    dims: Dims([0, 0, 0, 1, 0, 0]),
                },
            ),
            (
                "d_ref_s".to_string(),
                LawParameter {
                    value: 110.77,
                    dims: Dims([0, 0, 1, 0, 0, 0]),
                },
            ),
            (
                "z_k".to_string(),
                LawParameter {
                    value: 5.56,
                    dims: Dims([0, 0, 0, 1, 0, 0]),
                },
            ),
            (
                "target_log_reduction".to_string(),
                LawParameter {
                    value: 6.5,
                    dims: Dims::NONE,
                },
            ),
            (
                "t_min_lethality_k".to_string(),
                LawParameter {
                    value: 327.59,
                    dims: Dims([0, 0, 0, 1, 0, 0]),
                },
            ),
            (
                "is_c_botulinum_retort_f0".to_string(),
                LawParameter {
                    value: 0.0,
                    dims: Dims::NONE,
                },
            ),
        ]),
        state_schema_version: 1,
        initial_state: InitialStatePolicy::ZeroInternalState,
        validity: ValidityDomain::unconstrained().with("T", 327.59, 373.15),
        sources: vec![src],
        provenance: Provenance {
            source: "USDA FSIS Appendix A cooked beef fixture".to_string(),
            license: "CC0-1.0".to_string(),
            artifact: Some(src),
        },
    }
}

fn maillard_card() -> ConstitutiveModelCard {
    let src = hash_domain("org.frankensim.test.km41", b"maillard-card");
    ConstitutiveModelCard {
        law: LawId(MAILLARD_LAW_ID.to_string()),
        law_version: 1,
        parameters: BTreeMap::from([
            (
                "pre_exponential_a".to_string(),
                LawParameter {
                    value: 1.8e12,
                    dims: Dims([0, 0, -1, 0, 0, 0]),
                },
            ),
            (
                "activation_energy_ea".to_string(),
                LawParameter {
                    value: 118_000.0,
                    dims: Dims([2, 1, -2, 0, 0, -1]),
                },
            ),
            (
                "aw_peak".to_string(),
                LawParameter {
                    value: 0.70,
                    dims: Dims::NONE,
                },
            ),
            (
                "aw_sigma".to_string(),
                LawParameter {
                    value: 0.18,
                    dims: Dims::NONE,
                },
            ),
            (
                "delta_e_max".to_string(),
                LawParameter {
                    value: 58.0,
                    dims: Dims::NONE,
                },
            ),
            (
                "delta_e_scale".to_string(),
                LawParameter {
                    value: 1.35,
                    dims: Dims::NONE,
                },
            ),
            (
                "t_onset_k".to_string(),
                LawParameter {
                    value: 393.15,
                    dims: Dims([0, 0, 0, 1, 0, 0]),
                },
            ),
        ]),
        state_schema_version: 1,
        initial_state: InitialStatePolicy::ZeroInternalState,
        validity: ValidityDomain::unconstrained().with("T", 333.15, 523.15),
        sources: vec![src],
        provenance: Provenance {
            source: "KM0.4 Maillard browning fixture".to_string(),
            license: "CC0-1.0".to_string(),
            artifact: Some(src),
        },
    }
}

#[test]
fn g0_g1_parallel_plates_and_concentric_cylinders_exact_with_conformance_and_tangents() {
    let t1 = 750.0_f64;
    let t2 = 350.0_f64;
    let e1 = 0.82_f64;
    let e2 = 0.25_f64;
    let dt_s = 2.0_f64;

    with_cx(|cx| {
        // 1. Infinite parallel plates with dynamic SignalIn emissivities.
        let area = 0.48_f64;
        let vf_plates = ViewFactorMatrix::infinite_parallel_plates(area).expect("plates vf");
        let comp_plates = EnclosureRadiosityComponent::gray(
            vf_plates,
            &["hot_plate", "cold_plate"],
            vec![e1, e2],
            true,
        )
        .expect("plates component");
        let inputs = [t1, t2, e1, e2];
        let case = Case {
            state: &(),
            stale: &(),
            dt_s,
            inputs: &inputs,
        };
        let obs = check_component(&comp_plates, &case, cx).expect("plates check_component");
        let Observed::Stepped {
            receipt, outputs, ..
        } = obs
        else {
            panic!("expected Stepped");
        };
        let q_exact =
            area * SIGMA * (fourth_power(t1) - fourth_power(t2)) / (1.0 / e1 + 1.0 / e2 - 1.0);
        assert!((outputs[0] - q_exact).abs() < 1.0e-10 * q_exact.abs());
        assert!((outputs[1] + q_exact).abs() < 1.0e-10 * q_exact.abs());
        assert!((outputs[0] + outputs[1]).abs() < 1.0e-12 * q_exact.abs());
        let s_exact = dt_s * q_exact * (1.0 / t2 - 1.0 / t1);
        assert!(receipt.entropy_generated_j_per_k > 0.0);
        assert!((receipt.entropy_generated_j_per_k - s_exact).abs() < 1.0e-12 * s_exact);

        // Full PortTangent check covering BOTH dQ/dT AND dQ/deps.
        // Because `check_port_tangent` uses a single uniform step `max(|x|) * eps^(1/3)`
        // (~4.5e-3 at T1 = 750 K), its central-FD truncation error on `eps2 = 0.25` is ~2.1e-5;
        // verify the conformance harness at 1e-4, properly scaled per-coordinate FD < 1e-9
        // (using optimal central-FD temperature step h_T = 3e-3 K so IEEE-754 cancellation
        // eps*|Q|/(2*h_T) ~ 7e-11 and truncation (h_T/T)^2 ~ 7e-11 both stay << 1e-9), AND
        // exact closed-form analytical derivatives to 1e-13.
        check_port_tangent(&comp_plates, &case, 1.0e-4, 1.0e-6, cx)
            .expect("plates PortTangent (T + dynamic eps)");
        let denom_plates = 1.0 / e1 + 1.0 / e2 - 1.0;
        let analytical_col = [
            area * SIGMA * 4.0 * t1 * t1 * t1 / denom_plates,
            -area * SIGMA * 4.0 * t2 * t2 * t2 / denom_plates,
            q_exact / (denom_plates * e1 * e1),
            q_exact / (denom_plates * e2 * e2),
        ];
        let steps = [3.0e-3_f64, 3.0e-3, 1.0e-6, 1.0e-6];
        for (col, &h) in steps.iter().enumerate() {
            let mut plus = inputs;
            let mut minus = inputs;
            plus[col] += h;
            minus[col] -= h;
            let mut out_p = [0.0; 2];
            let mut out_m = [0.0; 2];
            comp_plates
                .propose(&(), dt_s, &plus, &mut (), &mut out_p, cx)
                .expect("plates plus");
            comp_plates
                .propose(&(), dt_s, &minus, &mut (), &mut out_m, cx)
                .expect("plates minus");
            let mut d_in = [0.0; 4];
            d_in[col] = 1.0;
            let mut jvp = [0.0; 2];
            comp_plates
                .jvp(&(), dt_s, &inputs, &d_in, &mut jvp, cx)
                .expect("plates scaled jvp");
            let exact_pair = [analytical_col[col], -analytical_col[col]];
            for row in 0..2 {
                let fd = (out_p[row] - out_m[row]) / (2.0 * h);
                let scale = fd.abs().max(jvp[row].abs()).max(1.0);
                assert!(
                    (fd - jvp[row]).abs() <= 1.0e-9 * scale,
                    "plates scaled JVP mismatch col={col}, row={row}: fd={fd:e}, jvp={:e}",
                    jvp[row]
                );
                assert!(
                    (exact_pair[row] - jvp[row]).abs() <= 1.0e-13 * scale,
                    "plates exact JVP mismatch col={col}, row={row}: exact={:e}, jvp={:e}",
                    exact_pair[row],
                    jvp[row]
                );
            }
        }

        // 2. Concentric cylinders (static emissivities).
        let r1 = 0.08_f64;
        let r2 = 0.20_f64;
        let len = 0.60_f64;
        let vf_cyl = ViewFactorMatrix::concentric_cylinders(r1, r2, len).expect("cyl vf");
        let comp_cyl = EnclosureRadiosityComponent::gray(
            vf_cyl,
            &["inner_cyl", "outer_cyl"],
            vec![e1, e2],
            false,
        )
        .expect("cyl component");
        let cyl_in = [t1, t2];
        let cyl_case = Case {
            state: &(),
            stale: &(),
            dt_s,
            inputs: &cyl_in,
        };
        let Observed::Stepped {
            receipt: cyl_r,
            outputs: cyl_out,
            ..
        } = check_component(&comp_cyl, &cyl_case, cx).expect("cyl check_component")
        else {
            panic!("expected Stepped");
        };
        let a1 = 2.0 * PI * r1 * len;
        let q_cyl_exact = a1 * SIGMA * (fourth_power(t1) - fourth_power(t2))
            / (1.0 / e1 + (r1 / r2) * (1.0 / e2 - 1.0));
        assert!((cyl_out[0] - q_cyl_exact).abs() < 1.0e-10 * q_cyl_exact.abs());
        assert!((cyl_out[1] + q_cyl_exact).abs() < 1.0e-10 * q_cyl_exact.abs());
        assert!((cyl_out[0] + cyl_out[1]).abs() < 1.0e-12 * q_cyl_exact.abs());
        assert!(cyl_r.entropy_generated_j_per_k > 0.0);
        check_port_tangent(&comp_cyl, &cyl_case, 1.0e-6, 1.0e-6, cx).expect("cyl PortTangent");
    });
}

fn kitchen_cavity_3_surface_vf() -> ViewFactorMatrix {
    ViewFactorMatrix::admit(
        vec![0.25, 0.50, 1.25],
        vec![
            vec![0.0, 0.50, 0.50],
            vec![0.25, 0.0, 0.75],
            vec![0.10, 0.30, 0.60],
        ],
        ViewFactorEvidence::Analytic {
            geometry: "quartz-lamp-pan-oven-cavity-v1".to_string(),
        },
        ViewFactorTolerance::default(),
    )
    .expect("3-surface cavity")
}

#[test]
fn two_band_spectral_kitchen_ir_dynamic_emissivity_and_ss304_vs_cast_iron_shift() {
    let ss304_eps = cookware_emissivity_from_card(&cookware_card(0.20, 0.58), false)
        .expect("bare SS304 emissivity");
    let cast_iron_eps = cookware_emissivity_from_card(&cookware_card(0.84, 0.88), true)
        .expect("seasoned cast iron emissivity");
    assert!((ss304_eps - 0.20).abs() < 1.0e-15);
    assert!((cast_iron_eps - 0.88).abs() < 1.0e-15);

    let comp = EnclosureRadiosityComponent::two_band_kitchen_ir(
        kitchen_cavity_3_surface_vf(),
        &["quartz_lamp", "cookware_pan", "oven_cavity"],
        vec![0.92, 0.45, 0.30],
        vec![0.92, 0.85, 0.25],
        true,
    )
    .expect("2-band spectral component");

    let in_ss304 = [
        1_100.0, 360.0, 330.0, 0.92, ss304_eps, 0.30, 0.92, ss304_eps, 0.25,
    ];
    let in_cast_iron = [
        1_100.0,
        360.0,
        330.0,
        0.92,
        cast_iron_eps,
        0.30,
        0.92,
        cast_iron_eps,
        0.25,
    ];
    let in_selective = [1_100.0, 360.0, 330.0, 0.92, 0.55, 0.30, 0.92, 0.90, 0.25];

    with_cx(|cx| {
        let mut out_ss304 = [0.0; 3];
        let mut out_ci = [0.0; 3];
        let Proposal::Step(r_ss) = comp
            .propose(&(), 1.0, &in_ss304, &mut (), &mut out_ss304, cx)
            .expect("ss304 step")
        else {
            panic!("expected step");
        };
        let Proposal::Step(r_ci) = comp
            .propose(&(), 1.0, &in_cast_iron, &mut (), &mut out_ci, cx)
            .expect("cast iron step")
        else {
            panic!("expected step");
        };

        // Heat INTO enclosure at port 1 is negative when cookware absorbs net radiation.
        assert!(
            out_ci[1] < out_ss304[1],
            "cast iron (0.88) must absorb strictly more than bare SS304 (0.20)"
        );
        assert!(out_ci[1].abs() > 2.5 * out_ss304[1].abs());
        assert!((out_ss304[0] + out_ss304[1] + out_ss304[2]).abs() < 1.0e-12 * out_ss304[0].abs());
        assert!((out_ci[0] + out_ci[1] + out_ci[2]).abs() < 1.0e-12 * out_ci[0].abs());
        assert!(r_ss.entropy_generated_j_per_k > 0.0);
        assert!(r_ci.entropy_generated_j_per_k > 0.0);

        // Full conformance & PortTangent on selective 2-band spectral mode (3 T + 6 dynamic eps).
        let case = Case {
            state: &(),
            stale: &(),
            dt_s: 1.0,
            inputs: &in_selective,
        };
        check_component(&comp, &case, cx).expect("2-band spectral check_component");
        check_port_tangent(&comp, &case, 1.0e-4, 1.0e-5, cx)
            .expect("2-band spectral PortTangent (T + near/far-IR eps)");

        // Snapshot state codec & identity words determinism.
        let mut words = Vec::new();
        assert!(comp.encode_state(&(), &mut words));
        assert!(words.is_empty());
        assert_eq!(comp.decode_state(&words), Some(()));
        assert_eq!(comp.decode_state(&[1]), None);
        let mut id_a = Vec::new();
        let mut id_b = Vec::new();
        comp.identity_words(&mut id_a);
        comp.identity_words(&mut id_b);
        assert_eq!(id_a, id_b);
        assert_eq!(id_a.len(), 4);
    });
}

#[test]
fn heat_lamp_mounting_height_10in_vs_16in_view_factor_and_flux_scaling() {
    let w = 0.30_f64;
    let l = 0.60_f64;
    let h_10in = 10.0 * 0.0254; // 0.254 m
    let h_16in = 16.0 * 0.0254; // 0.4064 m
    let f_10 = parallel_rectangles_view_factor(w, l, h_10in).expect("10-inch view factor");
    let f_16 = parallel_rectangles_view_factor(w, l, h_16in).expect("16-inch view factor");
    assert!(
        f_10 > 0.33 && f_10 < 0.35,
        "expected ~0.3377 at 10 in, got {f_10}"
    );
    assert!(
        f_16 > 0.19 && f_16 < 0.21,
        "expected ~0.2009 at 16 in, got {f_16}"
    );
    assert!(
        f_10 > 1.6 * f_16,
        "10-inch mounting height must yield >1.6x view factor of 16-inch"
    );

    let vf_10 = heat_lamp_enclosure_view_factors(w, l, h_10in, 2.0).expect("vf 10 in");
    let vf_16 = heat_lamp_enclosure_view_factors(w, l, h_16in, 2.0).expect("vf 16 in");
    let c10 = EnclosureRadiosityComponent::two_band_kitchen_ir(
        vf_10,
        &["lamp", "food_pan", "pass_hood"],
        vec![0.90, 0.85, 0.30],
        vec![0.90, 0.92, 0.25],
        false,
    )
    .expect("10 in lamp");
    let c16 = EnclosureRadiosityComponent::two_band_kitchen_ir(
        vf_16,
        &["lamp", "food_pan", "pass_hood"],
        vec![0.90, 0.85, 0.30],
        vec![0.90, 0.92, 0.25],
        false,
    )
    .expect("16 in lamp");

    let temps = [1_050.0, 338.15, 300.15];
    with_cx(|cx| {
        let mut q10 = [0.0; 3];
        let mut q16 = [0.0; 3];
        c10.propose(&(), 1.0, &temps, &mut (), &mut q10, cx)
            .expect("10 in propose");
        c16.propose(&(), 1.0, &temps, &mut (), &mut q16, cx)
            .expect("16 in propose");
        let absorbed_10 = -q10[1];
        let absorbed_16 = -q16[1];
        assert!(
            absorbed_10 > 1.25 * absorbed_16,
            "10 in ({absorbed_10} W) must heat food pan significantly faster than 16 in ({absorbed_16} W)"
        );
        assert!((q10[0] + q10[1] + q10[2]).abs() < 1.0e-12 * q10[0].abs());
        assert!((q16[0] + q16[1] + q16[2]).abs() < 1.0e-12 * q16[0].abs());
    });
}

#[test]
fn wave1_lethality_probe_isothermal_usda_integral_and_maillard() {
    let past_spec =
        PasteurizationSpec::from_matdb_card(&beef_pasteurization_card()).expect("beef USDA card");
    let mail_spec = MaillardKineticsSpec::from_matdb_card(&maillard_card()).expect("Maillard card");
    let probe = ThermalLethalityAndSurfaceKineticsProbe::new(past_spec, mail_spec, 0.70, true)
        .expect("probe");

    let auth = probe.authority_metadata();
    assert_eq!(auth.authority_class, PROBE_AUTHORITY_CLASS);
    assert_eq!(auth.regulatory_disclaimer, PROBE_REGULATORY_DISCLAIMER);
    assert_eq!(
        auth.lethality_basis,
        LethalityBasis::UsdaFsisAppendixAPasteurization
    );

    with_cx(|cx| {
        let stale = LethalityProbeState {
            pasteurization_p_s: 999.0,
            danger_zone_residence_s: 888.0,
            maillard_extent: 7.0,
            elapsed_s: 500.0,
            peak_core_temp_k: 450.0,
            peak_surface_temp_k: 480.0,
        };
        let s0 = LethalityProbeState::fresh();
        assert!((probe.stored_energy_j(&s0).expect("stored energy")).abs() <= f64::EPSILON);

        let inputs_hold = [338.71, 453.15, 0.70]; // 65.56 C core (150 F), 180 C sear crust
        let case = Case {
            state: &s0,
            stale: &stale,
            dt_s: 10.0,
            inputs: &inputs_hold,
        };
        check_component(&probe, &case, cx).expect("lethality probe check_component");

        let mut state = s0;
        let mut out = [0.0; 5];
        for _ in 0..12 {
            let mut next = stale;
            let Proposal::Step(r) = probe
                .propose(&state, 10.0, &inputs_hold, &mut next, &mut out, cx)
                .expect("step")
            else {
                panic!("expected step");
            };
            assert!(r.stored_change_j.abs() <= f64::EPSILON);
            assert!(r.dissipated_j.abs() <= f64::EPSILON);
            state = next;
        }
        let expected_p = 120.0
            * det::exp(core::f64::consts::LN_10 * (338.71 - past_spec.t_ref_k) / past_spec.z_k);
        assert!(
            (state.pasteurization_p_s - expected_p).abs() <= 1.0e-12 * expected_p,
            "isothermal P_Tref^z mismatch: got {}, expected {}",
            state.pasteurization_p_s,
            expected_p
        );
        assert!(state.danger_zone_residence_s.abs() <= f64::EPSILON);
        assert!(state.target_achieved(&past_spec));
        assert!(
            out[4] > 20.0,
            "expected strong Maillard Delta_E*, got {}",
            out[4]
        );
    });
}

#[test]
fn wave1_lethality_probe_danger_zone_codec_and_retort_f0_refusal() {
    let past_spec =
        PasteurizationSpec::from_matdb_card(&beef_pasteurization_card()).expect("beef USDA card");
    let mail_spec = MaillardKineticsSpec::from_matdb_card(&maillard_card()).expect("Maillard card");
    let probe = ThermalLethalityAndSurfaceKineticsProbe::new(past_spec, mail_spec, 0.70, true)
        .expect("probe");

    with_cx(|cx| {
        let dz_temp = 0.5 * (FDA_DANGER_ZONE_LOW_K + FDA_DANGER_ZONE_HIGH_K);
        let s0 = LethalityProbeState::fresh();
        let mut next = s0;
        let mut out = [0.0; 5];
        probe
            .propose(
                &s0,
                600.0,
                &[dz_temp, dz_temp, 0.95],
                &mut next,
                &mut out,
                cx,
            )
            .expect("danger zone step");
        assert!((next.danger_zone_residence_s - 600.0).abs() <= 1.0e-12);
        assert!(next.pasteurization_p_s.abs() <= f64::EPSILON);
        assert!(next.maillard_extent.abs() <= f64::EPSILON);

        let readout = probe.readout(&next);
        assert_eq!(readout.authority.authority_class, PROBE_AUTHORITY_CLASS);
        assert_eq!(
            readout.authority.regulatory_disclaimer,
            PROBE_REGULATORY_DISCLAIMER
        );

        let mut words = Vec::new();
        assert!(probe.encode_state(&next, &mut words));
        assert_eq!(words.len(), 6);
        assert_eq!(probe.decode_state(&words), Some(next));
        assert_eq!(probe.decode_state(&words[..5]), None);
        let mut bad_words = words;
        bad_words[0] = (-1.0_f64).to_bits();
        assert_eq!(probe.decode_state(&bad_words), None);

        // Planted negative: conflating 121.1 C retort F0 with USDA Appendix A basis refuses.
        let bad_basis = PasteurizationSpec {
            t_ref_k: 394.25,
            d_ref_s: 12.6,
            z_k: 10.0,
            target_log_reduction: 12.0,
            t_min_lethality_k: 373.15,
            basis: LethalityBasis::UsdaFsisAppendixAPasteurization,
        };
        assert!(matches!(
            bad_basis.validate(),
            Err(ConductionError::Config { .. })
        ));
    });
}
