//! G3 conformance tests for standard constitutive law registration
//! (`register_standard_laws`) and card-backed `ComponentParameterBlock`
//! (bead `frankensim-rc-1109-root-3gc12.11.4`, Do 1 + Do 2).

#![deny(unsafe_code)]

use std::collections::BTreeMap;

use fs_blake3::hash_bytes;
use fs_evidence::ValidityDomain;
use fs_matdb::{
    ClaimSet, ConstitutiveModelCard, InitialStatePolicy, InterfaceSystemCard, InterpolationPolicy,
    LawId, LawParameter, MaterialCard, MaterialStateId, PropertyClaim, PropertyKey, PropertyValue,
    Provenance, QueryPoint, SurfaceSpec, SystemContext, UncertaintyModel,
};
use fs_material::graph::{
    ComponentParameterBlock, ConstitutiveGraph, GraphError, STANDARD_LAW_IDS,
    check_consistent_tangent, check_free_energy_consistency, check_psd_symmetric_part,
    standard_law_registry,
};
use fs_material::state_point::{
    MaterialPropertySelection, ScalarAdmissibility, ScalarPropertyRequirement,
};
use fs_qty::Dims;

const ONE: Dims = Dims([0, 0, 0, 0, 0, 0]);
const PA: Dims = Dims([-1, 1, -2, 0, 0, 0]);
const SEC: Dims = Dims([0, 0, 1, 0, 0, 0]);
const KELVIN: Dims = Dims([0, 0, 0, 1, 0, 0]);
const INV_KELVIN: Dims = Dims([0, 0, 0, -1, 0, 0]);
const W_PER_M_K: Dims = Dims([1, 1, -3, -1, 0, 0]);
const W_PER_M_K2: Dims = Dims([1, 1, -3, -2, 0, 0]);
const W_PER_M2_K: Dims = Dims([0, 1, -3, -1, 0, 0]);
const KG_PER_M3: Dims = Dims([-3, 1, 0, 0, 0, 0]);
const J_PER_KG: Dims = Dims([2, 0, -2, 0, 0, 0]);
const J_PER_KG_K: Dims = Dims([2, 0, -2, -1, 0, 0]);
const J_PER_KG_K2: Dims = Dims([2, 0, -2, -2, 0, 0]);
const PA_S: Dims = Dims([-1, 1, -1, 0, 0, 0]);
const M_PER_S: Dims = Dims([1, 0, -1, 0, 0, 0]);
const OHM_M: Dims = Dims([3, 1, -3, 0, -2, 0]);
const A_PER_M: Dims = Dims([-1, 0, 0, 0, 1, 0]);
const R_THERMAL: Dims = Dims([0, -1, 3, 1, 0, 0]);

fn test_provenance() -> Provenance {
    Provenance {
        source: "test-reference-11-4".to_string(),
        license: "CC0-1.0".to_string(),
        artifact: None,
    }
}

fn model_card(
    law: &str,
    params: &[(&str, f64, Dims)],
    bounds: &[(&str, f64, f64)],
) -> ConstitutiveModelCard {
    let mut parameters = BTreeMap::new();
    for &(name, value, dims) in params {
        parameters.insert(name.to_string(), LawParameter { value, dims });
    }
    let mut validity = ValidityDomain::unconstrained();
    for &(axis, lo, hi) in bounds {
        validity = validity.with(axis, lo, hi);
    }
    ConstitutiveModelCard {
        law: LawId(law.to_string()),
        law_version: 1,
        parameters,
        state_schema_version: 1,
        initial_state: InitialStatePolicy::ZeroInternalState,
        validity,
        sources: vec![hash_bytes(law.as_bytes())],
        provenance: test_provenance(),
    }
}

#[test]
fn registry_registers_all_sixteen_standard_laws_and_rejects_bad_cards() {
    let registry = standard_law_registry();
    assert_eq!(STANDARD_LAW_IDS.len(), 16);

    // Unknown law and wrong version refuse with UnknownLaw.
    let unknown = model_card("nonexistent-law", &[("x", 1.0, ONE)], &[]);
    assert!(matches!(
        registry.instantiate("u", &unknown),
        Err(GraphError::UnknownLaw { .. })
    ));

    let mut wrong_ver = model_card(
        "isotropic-linear-elastic",
        &[
            ("young_modulus", 200e9, PA),
            ("poisson_ratio", 0.3, ONE),
            ("strain_limit", 0.05, ONE),
        ],
        &[],
    );
    wrong_ver.law_version = 2;
    assert!(matches!(
        registry.instantiate("v2", &wrong_ver),
        Err(GraphError::UnknownLaw { version: 2, .. })
    ));

    // Unrecognized extra parameter refuses with CardMismatch.
    let extra = model_card(
        "isotropic-linear-elastic",
        &[
            ("young_modulus", 200e9, PA),
            ("poisson_ratio", 0.3, ONE),
            ("strain_limit", 0.05, ONE),
            ("rogue_param", 42.0, ONE),
        ],
        &[],
    );
    assert!(matches!(
        registry.instantiate("extra", &extra),
        Err(GraphError::CardMismatch { .. })
    ));

    // Hyperelastic law remains registered inside standard_law_registry.
    let nh = model_card(
        "neo-hookean-log",
        &[
            ("mu", 1.0e6, PA),
            ("lambda", 4.0e6, PA),
            ("stretch_limit", 2.0, ONE),
        ],
        &[],
    );
    let node = registry
        .instantiate("nh", &nh)
        .expect("neo-hookean admitted");
    assert_eq!(node.declaration().law.0, "neo-hookean-log");
}

#[test]
fn elastic_and_prony_viscoelastic_laws_verify_tangents_energy_and_bounds() {
    let registry = standard_law_registry();

    // 1. Isotropic linear elastic solid (steel: E = 200 GPa, nu = 0.30).
    let elastic_card = model_card(
        "isotropic-linear-elastic",
        &[
            ("young_modulus", 200.0e9, PA),
            ("poisson_ratio", 0.3, ONE),
            ("strain_limit", 0.05, ONE),
        ],
        &[],
    );
    let elastic = registry
        .instantiate("steel", &elastic_card)
        .expect("elastic admitted");
    let eps = [1.0e-3, -3.0e-4, -3.0e-4, 2.0e-4, -1.0e-4, 5.0e-5];
    let out = elastic.evaluate(&[], &eps).expect("in-domain strain");
    // Uniaxial eps_xx = 1e-3 with transverse -nu*eps_xx gives sigma_xx = E*eps_xx = 200 MPa.
    assert!((out.outputs[0] - 200.0e6).abs() < 1e-4);
    assert!(out.outputs[1].abs() < 1e-4);
    check_consistent_tangent("steel", elastic.as_ref(), &[], &eps, 1e2)
        .expect("elastic consistent tangent");
    check_free_energy_consistency("steel", elastic.as_ref(), &[], &eps, 1e2)
        .expect("elastic free-energy gradient & symmetry");
    check_psd_symmetric_part("steel", elastic.as_ref(), &[], &eps, 1e-6)
        .expect("elastic SPD Hessian");
    assert!(
        elastic
            .evaluate(&[], &[0.1, 0.0, 0.0, 0.0, 0.0, 0.0])
            .is_err()
    );

    // 2. 1-D Prony viscoelastic solid (2 Maxwell branches).
    let prony_card = model_card(
        "prony-viscoelastic-1d",
        &[
            ("e_inf", 1.0e6, PA),
            ("dt", 0.05, SEC),
            ("strain_limit", 0.1, ONE),
            ("term_count", 2.0, ONE),
            ("e_0", 2.0e6, PA),
            ("tau_0", 0.1, SEC),
            ("e_1", 5.0e5, PA),
            ("tau_1", 0.5, SEC),
        ],
        &[],
    );
    let prony = registry
        .instantiate("mount", &prony_card)
        .expect("prony admitted");
    let s0 = vec![0.0; 3];
    let e1 = [0.01];
    let step1 = prony.evaluate(&s0, &e1).expect("step 1");
    let psi1 = prony.free_energy(&s0, &e1).expect("psi1");
    assert!(step1.outputs[0] > 1.0e6 * 0.01);
    assert!(step1.dissipation_rate.expect("diss") > 0.0);
    check_consistent_tangent("mount", prony.as_ref(), &s0, &e1, 1e-3)
        .expect("prony step-1 tangent");
    // Hold strain constant on step 2: stress relaxes and stored energy drops cleanly into heat.
    let step2 = prony.evaluate(&step1.next_state, &e1).expect("step 2");
    let psi2 = prony.free_energy(&step1.next_state, &e1).expect("psi2");
    let heat2 = step2.dissipation_rate.expect("diss2") * 0.05;
    assert!(step2.outputs[0] < step1.outputs[0]);
    assert!(
        ((psi1 - psi2) - heat2).abs() < 1e-10 * psi1,
        "hold relaxation energy closure: dpsi={}, heat={}",
        psi1 - psi2,
        heat2
    );
    check_consistent_tangent("mount", prony.as_ref(), &step1.next_state, &e1, 1e-3)
        .expect("prony step-2 tangent");
    assert!(prony.evaluate(&s0, &[0.2]).is_err());
}

#[test]
fn thermal_conduction_and_sensible_heat_verify_tangents_and_domain_exit() {
    let registry = standard_law_registry();

    let fourier_card = model_card(
        "fourier-thermal-conduction",
        &[
            ("k_ref", 167.0, W_PER_M_K),
            ("dk_dT", 0.08, W_PER_M_K2),
            ("T_ref", 300.0, KELVIN),
        ],
        &[("T", 250.0, 450.0)],
    );
    let fourier = registry
        .instantiate("al6061_k", &fourier_card)
        .expect("fourier admitted");
    let inp = [50.0, 100.0, -20.0, 10.0];
    let out = fourier.evaluate(&[], &inp).expect("T=350 K in domain");
    assert!((out.outputs[3] - 171.0).abs() < 1e-12);
    assert!((out.outputs[0] + 17100.0).abs() < 1e-10);
    assert!(out.dissipation_rate.expect("diss") > 0.0);
    check_consistent_tangent("al6061_k", fourier.as_ref(), &[], &inp, 1e-6)
        .expect("fourier tangent");
    // Domain exit refuses both below 250 K and above 450 K.
    assert!(fourier.evaluate(&[], &[-60.0, 1.0, 0.0, 0.0]).is_err());
    assert!(fourier.evaluate(&[], &[160.0, 1.0, 0.0, 0.0]).is_err());

    let heat_card = model_card(
        "sensible-heat-capacity",
        &[
            ("density", 2700.0, KG_PER_M3),
            ("cp_ref", 896.0, J_PER_KG_K),
            ("dcp_dT", 0.42, J_PER_KG_K2),
            ("T_ref", 300.0, KELVIN),
        ],
        &[("T", 250.0, 500.0)],
    );
    let heat = registry
        .instantiate("al6061_cp", &heat_card)
        .expect("sensible heat admitted");
    let dtemp = [40.0];
    let hout = heat.evaluate(&[], &dtemp).expect("T=340 K");
    let expected = 2700.0 * (896.0 * 40.0 + 0.5 * 0.42 * 1600.0);
    assert!((hout.outputs[0] - expected).abs() < 1e-6);
    let exact_slope: f64 = 2700.0 * (896.0 + 0.42 * 40.0);
    assert_eq!(
        heat.tangent(&[], &dtemp).expect("tangent")[0].to_bits(),
        exact_slope.to_bits()
    );
    // Relative FD precision at h=1e-6 on ~1e8 J/m^3 is ~1e-2 (4e-9 relative to rho*cp = 2.46e6).
    check_consistent_tangent("al6061_cp", heat.as_ref(), &[], &dtemp, 5e-2)
        .expect("sensible heat tangent");
    check_free_energy_consistency("al6061_cp", heat.as_ref(), &[], &dtemp, 5e-1)
        .expect("sensible heat potential consistency");
    check_psd_symmetric_part("al6061_cp", heat.as_ref(), &[], &dtemp, 1e-6)
        .expect("sensible heat convexity");
    assert!(heat.evaluate(&[], &[-55.0]).is_err());
}

#[test]
fn vft_viscosity_stribeck_friction_and_contact_conductance_match_points_and_refuse_ood() {
    let registry = standard_law_registry();

    // VFT liquid viscosity: mu(T) = mu_0 * exp(B / (T - T_0))
    let vft_card = model_card(
        "vft-viscosity",
        &[
            ("mu_0", 1.2e-4, PA_S),
            ("B", 850.0, KELVIN),
            ("T_0", 160.0, KELVIN),
            ("T_ref", 313.15, KELVIN),
        ],
        &[("T", 273.15, 393.15)],
    );
    let vft = registry
        .instantiate("oil_vft", &vft_card)
        .expect("vft admitted");
    let out_ref = vft.evaluate(&[], &[0.0, 100.0]).expect("T_ref");
    let expected_mu = 1.2e-4 * (850.0_f64 / (313.15 - 160.0)).exp();
    assert!((out_ref.outputs[1] - expected_mu).abs() < 1e-12 * expected_mu);
    assert!((out_ref.outputs[0] - expected_mu * 100.0).abs() < 1e-10);
    assert!(out_ref.dissipation_rate.expect("viscous diss") > 0.0);
    check_consistent_tangent("oil_vft", vft.as_ref(), &[], &[20.0, 250.0], 1e-5)
        .expect("vft tangent");
    assert!(vft.evaluate(&[], &[-50.0, 10.0]).is_err());

    // Stribeck friction curve
    let fric_card = model_card(
        "stribeck-friction",
        &[
            ("mu_k", 0.14, ONE),
            ("mu_s", 0.24, ONE),
            ("v_stribeck", 0.05, M_PER_S),
            ("v_reg", 1e-3, M_PER_S),
            ("p_ref", 1.0e5, PA),
        ],
        &[("normal_pressure", 0.0, 1.0e7), ("sliding_speed", 0.0, 5.0)],
    );
    let fric = registry
        .instantiate("pad_friction", &fric_card)
        .expect("stribeck admitted");
    let f_zero = fric.evaluate(&[], &[0.0, 0.0]).expect("v=0");
    let f_fast = fric.evaluate(&[], &[0.0, 1.0]).expect("v=1 m/s");
    assert!((f_zero.outputs[1] - 0.24).abs() < 1e-12);
    assert!((f_fast.outputs[1] - 0.14).abs() < 1e-12);
    assert!(f_fast.dissipation_rate.expect("fric diss") > 0.0);
    check_consistent_tangent("pad_friction", fric.as_ref(), &[], &[2.0e4, 0.04], 1e-2)
        .expect("stribeck tangent");
    assert!(fric.evaluate(&[], &[0.0, 6.0]).is_err());
    assert!(fric.evaluate(&[], &[-2.0e5, 0.1]).is_err());

    // Pressure-dependent thermal contact conductance
    let tcc_card = model_card(
        "thermal-contact-conductance",
        &[
            ("h_ref", 4500.0, W_PER_M2_K),
            ("p_ref", 1.0e6, PA),
            ("pressure_exponent", 0.85, ONE),
        ],
        &[("normal_pressure", 1.0e5, 8.0e6)],
    );
    let tcc = registry
        .instantiate("al_joint", &tcc_card)
        .expect("contact conductance admitted");
    let tcc_2x = tcc.evaluate(&[], &[1.0e6, 12.0]).expect("2 MPa");
    let expected_h = 4500.0 * 2.0_f64.powf(0.85);
    assert!((tcc_2x.outputs[1] - expected_h).abs() < 1e-9);
    assert!((tcc_2x.outputs[0] - expected_h * 12.0).abs() < 1e-8);
    check_consistent_tangent("al_joint", tcc.as_ref(), &[], &[1.0e6, 12.0], 1e-3)
        .expect("contact conductance tangent");
    assert!(tcc.evaluate(&[], &[-9.5e5, 5.0]).is_err());
}

#[test]
fn ohmic_langevin_ideal_gas_and_phase_change_verify_tangents_and_bounds() {
    let registry = standard_law_registry();

    // Linear-TCR Ohmic resistivity (copper: rho_ref = 1.68e-8 Ohm*m, alpha = 3.9e-3 / K)
    let ohm_card = model_card(
        "linear-ohmic-resistivity",
        &[
            ("rho_ref", 1.68e-8, OHM_M),
            ("alpha_tcr", 3.9e-3, INV_KELVIN),
            ("T_ref", 293.15, KELVIN),
        ],
        &[("T", 200.0, 500.0)],
    );
    let ohm = registry
        .instantiate("cu_ohm", &ohm_card)
        .expect("ohm admitted");
    let o_out = ohm
        .evaluate(&[], &[50.0, 1e-3, 0.0, 0.0])
        .expect("T=343.15 K");
    let expected_rho = 1.68e-8 * (1.0 + 3.9e-3 * 50.0);
    assert!((o_out.outputs[3] - expected_rho).abs() < 1e-18);
    assert!(o_out.dissipation_rate.expect("joule") > 0.0);
    check_consistent_tangent(
        "cu_ohm",
        ohm.as_ref(),
        &[],
        &[50.0, 1e-3, -5e-4, 2e-4],
        1e-1,
    )
    .expect("ohm tangent");
    assert!(ohm.evaluate(&[], &[250.0, 1e-3, 0.0, 0.0]).is_err());

    // Anhysteretic Langevin magnetisation
    let mag_card = model_card(
        "langevin-magnetization",
        &[("m_sat", 1.6e6, A_PER_M), ("a_scale", 1000.0, A_PER_M)],
        &[("H", -1.0e5, 1.0e5)],
    );
    let mag = registry
        .instantiate("fe_mag", &mag_card)
        .expect("mag admitted");
    assert!(mag.evaluate(&[], &[0.0]).expect("H=0").outputs[0].abs() < 1e-15);
    let h_probe = [1500.0];
    check_consistent_tangent("fe_mag", mag.as_ref(), &[], &h_probe, 1e-7)
        .expect("langevin tangent");
    // At H=1500 A/m, psi* ~ 1100 J/m^3 so 1 ulp / (2e-6) ~ 1.1e-7 T; verify 1e-6 T at H=1500
    // and 1e-10 T in the removable-singularity small-argument regime H=0.05 A/m.
    check_free_energy_consistency("fe_mag", mag.as_ref(), &[], &h_probe, 1e-6)
        .expect("langevin coenergy consistency");
    check_free_energy_consistency("fe_mag", mag.as_ref(), &[], &[0.05], 1e-10)
        .expect("langevin small-H coenergy consistency");
    check_psd_symmetric_part("fe_mag", mag.as_ref(), &[], &h_probe, 1e-12)
        .expect("langevin convexity");
    assert!(mag.evaluate(&[], &[2.0e5]).is_err());

    // Calorically perfect ideal gas EOS (dry air)
    let gas_card = model_card(
        "ideal-gas-eos",
        &[
            ("r_specific", 287.05, J_PER_KG_K),
            ("c_v", 717.5, J_PER_KG_K),
            ("rho_ref", 1.2, KG_PER_M3),
            ("T_ref", 300.0, KELVIN),
        ],
        &[("density", 0.05, 50.0), ("T", 150.0, 1500.0)],
    );
    let gas = registry
        .instantiate("air_eos", &gas_card)
        .expect("gas admitted");
    let g_out = gas.evaluate(&[], &[0.3, 50.0]).expect("air state");
    assert!((g_out.outputs[0] - 1.5 * 287.05 * 350.0).abs() < 1e-8);
    assert!((g_out.outputs[1] - 717.5 * 50.0).abs() < 1e-8);
    check_consistent_tangent("air_eos", gas.as_ref(), &[], &[0.3, 50.0], 1e-4)
        .expect("ideal gas tangent");
    assert!(gas.evaluate(&[], &[-1.18, 0.0]).is_err());

    // Piecewise enthalpy phase change (aluminum-like melting plateau)
    let pcm_card = model_card(
        "enthalpy-phase-change",
        &[
            ("T_melt", 933.47, KELVIN),
            ("L_fusion", 3.97e5, J_PER_KG),
            ("cp_solid", 900.0, J_PER_KG_K),
            ("cp_liquid", 1177.0, J_PER_KG_K),
            ("h_solidus", 0.0, J_PER_KG),
            ("h_ref", 2.0e5, J_PER_KG),
        ],
        &[("specific_enthalpy", -3.0e5, 8.0e5)],
    );
    let pcm = registry
        .instantiate("al_pcm", &pcm_card)
        .expect("pcm admitted");
    // Mid-plateau: T = T_melt, phi = 2e5 / 3.97e5, dT/dh = 0.
    let mid = pcm.evaluate(&[], &[0.0]).expect("mushy");
    assert!((mid.outputs[0] - 933.47).abs() < 1e-12);
    assert!((mid.outputs[1] - 2.0e5 / 3.97e5).abs() < 1e-12);
    // Solid, latent plateau, and liquid branches: exact analytic slopes and FD check
    // (at T ~ 822 K, ulp(T)/(2e-6) ~ 5.7e-8 K/(J/kg), so atol = 1e-6 checks <0.1% of dT/dh).
    for (dh, exp_dt_dh, exp_dphi_dh) in [
        (-3.0e5_f64, 1.0_f64 / 900.0, 0.0_f64),
        (0.0, 0.0, 1.0 / 3.97e5),
        (3.5e5, 1.0 / 1177.0, 0.0),
    ] {
        let tan = pcm.tangent(&[], &[dh]).expect("phase tangent");
        assert_eq!(tan[0].to_bits(), exp_dt_dh.to_bits());
        assert_eq!(tan[1].to_bits(), exp_dphi_dh.to_bits());
        check_consistent_tangent("al_pcm", pcm.as_ref(), &[], &[dh], 1e-6)
            .expect("phase change regime tangent");
    }
    assert!(pcm.evaluate(&[], &[7.0e5]).is_err());
}

#[test]
fn registered_laws_compose_in_constitutive_graph_with_exact_adjoint_transpose() {
    let registry = standard_law_registry();
    let vft = registry
        .instantiate(
            "vft",
            &model_card(
                "vft-viscosity",
                &[
                    ("mu_0", 1.2e-4, PA_S),
                    ("B", 850.0, KELVIN),
                    ("T_0", 160.0, KELVIN),
                    ("T_ref", 313.15, KELVIN),
                ],
                &[("T", 273.15, 393.15)],
            ),
        )
        .expect("vft");
    let fourier = registry
        .instantiate(
            "fourier",
            &model_card(
                "fourier-thermal-conduction",
                &[
                    ("k_ref", 0.14, W_PER_M_K),
                    ("dk_dT", -1.2e-4, W_PER_M_K2),
                    ("T_ref", 313.15, KELVIN),
                ],
                &[("T", 273.15, 393.15)],
            ),
        )
        .expect("fourier");

    let mut graph = ConstitutiveGraph::new();
    graph.add_node("vft", vft).expect("add vft");
    graph.add_node("fourier", fourier).expect("add fourier");
    let schema = graph.state_schema();

    let mut external = BTreeMap::new();
    external.insert(("vft".into(), "delta_T".into()), 15.0);
    external.insert(("vft".into(), "shear_rate".into()), 120.0);
    external.insert(("fourier".into(), "delta_T".into()), 15.0);
    external.insert(("fourier".into(), "grad_T_x".into()), 500.0);
    external.insert(("fourier".into(), "grad_T_y".into()), -100.0);
    external.insert(("fourier".into(), "grad_T_z".into()), 0.0);

    let mut dir = BTreeMap::new();
    dir.insert(("vft".into(), "delta_T".into()), 0.7);
    dir.insert(("vft".into(), "shear_rate".into()), -1.3);
    dir.insert(("fourier".into(), "delta_T".into()), 0.7);
    dir.insert(("fourier".into(), "grad_T_x".into()), 2.5);

    let mut cot = BTreeMap::new();
    cot.insert(("vft".into(), "shear_stress".into()), 1.1);
    cot.insert(("vft".into(), "viscosity".into()), 3.4);
    cot.insert(("fourier".into(), "q_x".into()), -0.8);

    let lin = graph
        .linearize(schema.version(), &[], &external, &dir, || false)
        .expect("linearize");
    let adj = graph
        .adjoint(schema.version(), &[], &external, &cot, || false)
        .expect("adjoint");
    assert_eq!(lin.value, adj.value);

    let lhs: f64 = cot.iter().map(|(k, &w)| w * lin.output_direction[k]).sum();
    let rhs: f64 = dir.iter().map(|(k, &d)| d * adj.input_cotangent[k]).sum();
    assert!((lhs - rhs).abs() <= 1e-12 * lhs.abs().max(1.0));
}

fn build_al6061_card() -> (MaterialCard, fs_matdb::ClaimId, fs_matdb::ClaimId) {
    let k_val = ValidityDomain::unconstrained().with("T", 280.0, 400.0);
    let rho_val = ValidityDomain::unconstrained().with("T", 250.0, 450.0);
    let mut claims = ClaimSet::new();
    let k_id = claims
        .insert_claim(PropertyClaim {
            key: PropertyKey::new("thermal_conductivity", W_PER_M_K),
            value: PropertyValue::Curve {
                abscissa: "T".into(),
                abscissa_dims: KELVIN,
                knots: vec![(280.0, 165.0), (400.0, 177.0)],
                dims: W_PER_M_K,
            },
            interpolation: InterpolationPolicy::LinearInside,
            uncertainty: UncertaintyModel::RelativeHalfWidth {
                fraction: 0.03,
                confidence: 0.95,
            },
            validity: k_val,
            observations: vec![],
            provenance: test_provenance(),
        })
        .expect("k claim");
    let rho_id = claims
        .insert_claim(PropertyClaim {
            key: PropertyKey::new("density", KG_PER_M3),
            value: PropertyValue::Scalar {
                value: 2700.0,
                dims: KG_PER_M3,
            },
            interpolation: InterpolationPolicy::ConstantWithinValidity,
            uncertainty: UncertaintyModel::Unstated,
            validity: rho_val,
            observations: vec![],
            provenance: test_provenance(),
        })
        .expect("rho claim");
    let mat_card = MaterialCard::assemble(
        MaterialStateId {
            chemistry: "Al6061-T6".into(),
            phase: "solid".into(),
            process: "wrought".into(),
            revision: 0,
        },
        claims,
        Vec::new(),
    )
    .expect("material card");
    (mat_card, k_id, rho_id)
}

#[test]
fn material_parameter_block_tracks_receipts_unstated_uncertainty_and_model_bridge() {
    let (mat_card, k_id, rho_id) = build_al6061_card();
    let reqs = [
        ScalarPropertyRequirement::try_new(
            "thermal_conductivity",
            W_PER_M_K,
            ScalarAdmissibility::StrictlyPositive,
        )
        .expect("k req"),
        ScalarPropertyRequirement::try_new(
            "density",
            KG_PER_M3,
            ScalarAdmissibility::StrictlyPositive,
        )
        .expect("rho req"),
    ];
    let pt300 = QueryPoint::new().with("T", 300.0).expect("T=300");
    let block = ComponentParameterBlock::from_material_card(
        "slab-0",
        &mat_card,
        &pt300,
        &reqs,
        MaterialPropertySelection::SingleClaimOnly,
    )
    .expect("material parameter block");

    assert_eq!(block.source_card_hash, mat_card.content_hash());
    assert!(block.has_unstated_uncertainty);
    assert_eq!(block.unstated_properties, vec!["density".to_string()]);
    assert_eq!(block.common_validity.bound("T"), Some((280.0, 400.0)));

    let k_param = block.parameter("thermal_conductivity").expect("k param");
    assert_eq!(k_param.claim_id, k_id);
    assert!(!k_param.uncertainty_unstated);
    assert!((k_param.value_si - 167.0).abs() < 1e-12);
    assert!((k_param.axis_sensitivity["T"] - 0.1).abs() < 1e-12);
    assert!(k_param.curve_knots.is_some());

    let rho_param = block.parameter("density").expect("rho param");
    assert_eq!(rho_param.claim_id, rho_id);
    assert!(rho_param.uncertainty_unstated);
    assert_eq!(rho_param.uncertainty, UncertaintyModel::Unstated);
    assert_eq!(rho_param.axis_sensitivity["T"].to_bits(), 0.0_f64.to_bits());

    let pt380 = QueryPoint::new().with("T", 380.0).expect("T=380");
    let refreshed = block
        .refresh_material(
            &mat_card,
            &pt380,
            MaterialPropertySelection::SingleClaimOnly,
        )
        .expect("refresh at 380 K");
    let k380 = refreshed
        .parameter("thermal_conductivity")
        .expect("k380")
        .value_si;
    assert!((k380 - 175.0).abs() < 1e-12);
    let pt_ood = QueryPoint::new().with("T", 420.0).expect("T=420");
    assert!(
        block
            .refresh_material(
                &mat_card,
                &pt_ood,
                MaterialPropertySelection::SingleClaimOnly
            )
            .is_err()
    );

    let mut extra = BTreeMap::new();
    extra.insert(
        "dk_dT".to_string(),
        LawParameter {
            value: k_param.axis_sensitivity["T"],
            dims: W_PER_M_K2,
        },
    );
    extra.insert(
        "T_ref".to_string(),
        LawParameter {
            value: 300.0,
            dims: KELVIN,
        },
    );
    let mcard = block
        .build_model_card(
            LawId("fourier-thermal-conduction".into()),
            1,
            &[("thermal_conductivity", "k_ref")],
            extra,
            test_provenance(),
        )
        .expect("model card from parameter block");
    assert!(mcard.sources.contains(&mat_card.content_hash()));
    let node = standard_law_registry()
        .instantiate("slab-fourier", &mcard)
        .expect("instantiate lowered Fourier node");
    let q_out = node
        .evaluate(&[], &[80.0, 10.0, 0.0, 0.0])
        .expect("eval 380 K");
    assert!((q_out.outputs[3] - 175.0).abs() < 1e-12);
    assert!(node.evaluate(&[], &[120.0, 10.0, 0.0, 0.0]).is_err());
}

#[test]
fn interface_parameter_block_tracks_curve_slope_unstated_uncertainty_and_ood() {
    let r_val = ValidityDomain::unconstrained().with("normal_pressure", 1.0e5, 5.0e5);
    let mut iface_claims = ClaimSet::new();
    iface_claims
        .insert_claim(PropertyClaim {
            key: PropertyKey::new("area-specific-thermal-contact-resistance", R_THERMAL),
            value: PropertyValue::Curve {
                abscissa: "normal_pressure".into(),
                abscissa_dims: PA,
                knots: vec![(1.0e5, 5.0e-4), (5.0e5, 1.0e-4)],
                dims: R_THERMAL,
            },
            interpolation: InterpolationPolicy::LinearInside,
            uncertainty: UncertaintyModel::Unstated,
            validity: r_val,
            observations: vec![],
            provenance: test_provenance(),
        })
        .expect("interface claim");
    let al_state = MaterialStateId {
        chemistry: "Al2024".into(),
        phase: "solid".into(),
        process: "lapped".into(),
        revision: 0,
    };
    let iface = InterfaceSystemCard::assemble(
        SurfaceSpec {
            material: al_state.clone(),
            texture_frame: "face-a".into(),
        },
        SurfaceSpec {
            material: al_state,
            texture_frame: "face-b".into(),
        },
        SystemContext {
            medium: "dry-contact".into(),
            third_body: None,
            environment: "vacuum".into(),
            history: "loading".into(),
        },
        iface_claims,
        Vec::new(),
    )
    .expect("interface card");
    let ireq = [ScalarPropertyRequirement::try_new(
        "area-specific-thermal-contact-resistance",
        R_THERMAL,
        ScalarAdmissibility::StrictlyPositive,
    )
    .expect("r req")];
    let p_in = QueryPoint::new()
        .with("normal_pressure", 3.0e5)
        .expect("300 kPa");
    let iblock = ComponentParameterBlock::from_interface_card(
        "joint-0",
        &iface,
        &p_in,
        &ireq,
        MaterialPropertySelection::SingleClaimOnly,
    )
    .expect("interface parameter block");
    assert!(iblock.has_unstated_uncertainty);
    let rp = iblock
        .parameter("area-specific-thermal-contact-resistance")
        .expect("r param");
    assert!((rp.value_si - 3.0e-4).abs() < 1e-15);
    assert!((rp.axis_sensitivity["normal_pressure"] + 1.0e-9).abs() < 1e-18);
    let p_out = QueryPoint::new()
        .with("normal_pressure", 6.0e5)
        .expect("600 kPa");
    assert!(
        iblock
            .refresh_interface(&iface, &p_out, MaterialPropertySelection::SingleClaimOnly)
            .is_err()
    );
}
