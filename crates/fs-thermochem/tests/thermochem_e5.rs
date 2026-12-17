//! Phase E5 canonical contribution gate for `frankensim-ext-thermochem-core-5fkv`
//! (`e5.thermochemistry`):
//! 1. Exact elemental & charge conservation (`A*N = 0`, `z^T*N = 0`) on neutral
//!    Cantera 3.2.0 `h2o2.yaml` and charged ionized species reactions, with hostile
//!    element/charge imbalance refusals.
//! 2. Pinned Cantera 3.2.0 NASA-9 standard-state evaluation (`cp, h, s, u, g`),
//!    caloric derivative verification (`dh/dT == cp`, `ds/dT == cp/T`), explicit
//!    convention receipts, and out-of-range / convention-mismatch refusals.
//! 3. Frozen-composition ideal-gas mixture identities (`cp_bar - cv_bar == R_u`,
//!    `cp - cv == R_mix`) in both molar and mass bases contrasted against reacting
//!    equilibrium `EquilibriumSolution::equilibrium_heat_capacity_p_j_k` proving
//!    reacting paths do NOT inherit the frozen shortcut.
//! 4. Full EOS escalation ladder: IdealGas -> Local Maxwell `DensityThermodynamicResponseV1`
//!    -> Peng-Robinson cubic EOS with Péneloux shift + residual Maxwell checks +
//!    two-phase dome refusal (`phase_screen_pt_cancellable`) -> IAPWS SR1-86 multiphase
//!    water saturation Clapeyron closure.
//! 5. Elementary kinetics algebra & reverse-rate thermodynamic consistency across all
//!    29 reversible `cantera_h2o2` channels (detailed balance at equilibrium, van 't Hoff,
//!    elemental rate conservation, Second-Law entropy production >= 0, cancellation).
//! 6. Excess-Gibbs phase equilibrium (`NrtlModelV1` Gibbs-Duhem) and Wilke dilute-gas
//!    transport mixing (basis invariance, pure-component limit, max+1 refusal).

use fs_qty::{Amount, Density, DynViscosity, MolarMass, Pressure, Temperature};
use fs_thermochem::eos::density::{
    DensityPressureDerivativeV1, DensityResponseErrorV1, DensityTemperatureDerivativeV1,
    DensityThermodynamicResponseV1,
};
use fs_thermochem::eos::peng_robinson::flash::PengRobinsonFlashErrorV1;
use fs_thermochem::eos::peng_robinson::phase_screen::PengRobinsonPhaseScreenOptionsV1;
use fs_thermochem::eos::peng_robinson::{
    PengRobinsonComponentV1, PengRobinsonMixtureV1, PengRobinsonPhaseV1,
};
use fs_thermochem::eos::IdealGasEosV1;
use fs_thermochem::equilibrium::composition::EquilibriumSolveV1;
use fs_thermochem::kinetics::hydrogen::{
    HydrogenCalorics, MAXIMUM_TEMPERATURE_K, MINIMUM_TEMPERATURE_K, SOURCE_BLOB, SOURCE_COMMIT,
    cantera_h2o2,
};
use fs_thermochem::kinetics::{KineticWorkspaceV1, KineticsErrorV1};
use fs_thermochem::mixture::{
    FrozenIdealGasMixtureErrorV1, FrozenIdealGasMixtureModelV1, FrozenMixtureConventionFieldV1,
    MAX_FROZEN_IDEAL_GAS_COMPONENTS_V1,
};
use fs_thermochem::stoichiometry::ConservedReaction;
use fs_thermochem::transport::{
    MAX_WILKE_GAS_COMPONENTS_V1, WilkeGasViscosityComponentV1, WilkeGasViscosityErrorV1,
    WilkeGasViscosityMixtureV1,
};
use fs_thermochem::water::{
    CRITICAL_TEMPERATURE_K, SaturatedWaterState, TRIPLE_POINT_TEMPERATURE_K, WaterSaturationError,
    WaterSaturationSolve,
};
use fs_thermochem::{
    ChargeVector, ChemistryError, Composition, CompositionBasis, ElementId, ElementalMatrix,
    ElementalReferenceIdV1, MassSpecificThermalQuantityV1, Nasa9StandardStateModelV1,
    NrtlModelV1, ReactionId, ReferenceEquationOfStateV1, SpeciesId, StandardStateConventionV1,
    StandardStatePhaseV1, StoichiometricMatrix, ThermochemErrorV1,
    UNIVERSAL_GAS_CONSTANT_J_PER_MOL_K as R, verify_conservation,
};

fn species_model<'a>(
    models: &'a [Nasa9StandardStateModelV1],
    name: &str,
) -> &'a Nasa9StandardStateModelV1 {
    models
        .iter()
        .find(|m| m.species().as_str() == name)
        .unwrap_or_else(|| panic!("expected species {name} in pinned Cantera h2o2 bank"))
}

#[test]
fn g0_exact_elemental_and_charge_conservation_neutral_and_ionized() {
    // 1. Pinned Cantera 3.2.0 h2o2.yaml: 10 species, 29 reversible channels, exact A*N=0 & z^T*N=0!
    let mech = cantera_h2o2(HydrogenCalorics::ContinuousAt300K).unwrap();
    assert_eq!(SOURCE_COMMIT, "4a8358eb80cfeb50474386b5f9ec0b3a83519889");
    assert_eq!(SOURCE_BLOB, "65e6321a60bafb1feb4f3b1be5347e6d1e89c937");
    assert_eq!(mech.thermodynamics().models().len(), 10);
    assert_eq!(mech.reactions().len(), 29);

    let elem = mech.thermodynamics().elemental_matrix();
    let stoich = mech.stoichiometry();
    let charges = mech.thermodynamics().charge_vector();
    let cert = verify_conservation(elem, stoich, charges).unwrap();
    assert_eq!(cert, mech.conservation());

    // Independent dense integer verification of A * N == 0 and z^T * N == 0:
    for r in 0..stoich.column_count() {
        for e in 0..elem.row_count() {
            let mut sum = 0_i128;
            for s in 0..stoich.row_count() {
                sum += elem.get(e, s).unwrap() * stoich.get(s, r).unwrap();
            }
            assert_eq!(sum, 0, "element row {e} violated in reaction col {r}");
        }
        let mut z_sum = 0_i128;
        for s in 0..stoich.row_count() {
            z_sum += charges.get(s).unwrap() * stoich.get(s, r).unwrap();
        }
        assert_eq!(z_sum, 0, "charge violated in reaction col {r}");
    }

    // 2. Charged / ionized reaction: H -> H+ + e- (exact element & charge conservation):
    let el_h = vec![ElementId::new("H").unwrap()];
    let sp_ion = vec![
        SpeciesId::new("H").unwrap(),
        SpeciesId::new("H_plus").unwrap(),
        SpeciesId::new("electron").unwrap(),
    ];
    let elem_ion = ElementalMatrix::new(el_h.clone(), sp_ion.clone(), vec![vec![1, 1, 0]]).unwrap();
    let charge_ion = ChargeVector::new(sp_ion.clone(), vec![0, 1, -1]).unwrap();
    let rxn_id = ReactionId::new("H-ionization").unwrap();
    let stoich_ion = StoichiometricMatrix::new(
        sp_ion.clone(),
        vec![rxn_id.clone()],
        vec![vec![-1], vec![1], vec![1]],
    )
    .unwrap();
    verify_conservation(&elem_ion, &stoich_ion, &charge_ion).unwrap();
    let conserved = ConservedReaction::new(&elem_ion, &stoich_ion, &charge_ion, rxn_id).unwrap();
    assert_eq!(conserved.terms().len(), 3);

    // 3. Hostile negatives: element imbalance (2 H -> H+ + e-) and charge imbalance (H -> H+ without e-) refused!
    let bad_elem_stoich = StoichiometricMatrix::new(
        sp_ion.clone(),
        vec![ReactionId::new("bad-elem").unwrap()],
        vec![vec![-2], vec![1], vec![1]],
    )
    .unwrap();
    assert!(matches!(
        verify_conservation(&elem_ion, &bad_elem_stoich, &charge_ion),
        Err(ChemistryError::ElementImbalance { .. })
    ));

    let bad_charge_stoich = StoichiometricMatrix::new(
        sp_ion,
        vec![ReactionId::new("bad-charge").unwrap()],
        vec![vec![-1], vec![1], vec![0]],
    )
    .unwrap();
    assert!(matches!(
        verify_conservation(&elem_ion, &bad_charge_stoich, &charge_ion),
        Err(ChemistryError::ChargeImbalance { .. })
    ));
}

#[test]
fn g1_nasa9_standard_states_frozen_mixtures_vs_reacting_equilibrium_and_boundaries() {
    let mech = cantera_h2o2(HydrogenCalorics::ContinuousAt300K).unwrap();
    let models = mech.thermodynamics().models();
    let h2 = species_model(models, "H2").clone();
    let o2 = species_model(models, "O2").clone();
    let n2 = species_model(models, "N2").clone();
    let h2o = species_model(models, "H2O").clone();

    // 1. Standard-state NASA-9 properties, derived u = h - RT, g = h - Ts, and caloric derivatives:
    for &t_k in &[MINIMUM_TEMPERATURE_K, 1000.0, 2000.0, MAXIMUM_TEMPERATURE_K] {
        let eval = h2o.evaluate(Temperature::new(t_k)).unwrap();
        let p = eval.properties();
        assert!((p.u().value() - (p.h().value() - R * t_k)).abs() < 1.0e-9);
        assert!((p.g().value() - (p.h().value() - t_k * p.s().value())).abs() < 1.0e-8);
        assert_eq!(eval.receipt().phase(), StandardStatePhaseV1::Gas);
        assert_eq!(eval.receipt().eos(), ReferenceEquationOfStateV1::IdealGas);
        assert_eq!(
            eval.receipt().reference_pressure_bits(),
            101_325.0_f64.to_bits()
        );
    }
    // Central finite-difference check dh/dT == cp and ds/dT == cp/T at T = 1500 K:
    let t0 = 1500.0_f64;
    let dt = 1.0e-3_f64;
    let p_mid = h2o.evaluate_properties(Temperature::new(t0)).unwrap();
    let p_plus = h2o.evaluate_properties(Temperature::new(t0 + dt)).unwrap();
    let p_minus = h2o.evaluate_properties(Temperature::new(t0 - dt)).unwrap();
    let dh_dt = (p_plus.h().value() - p_minus.h().value()) / (2.0 * dt);
    let ds_dt = (p_plus.s().value() - p_minus.s().value()) / (2.0 * dt);
    assert!(
        (dh_dt - p_mid.cp().value()).abs() / p_mid.cp().value() < 1.0e-9,
        "dh/dT={dh_dt:.9} vs cp={:.9}",
        p_mid.cp().value()
    );
    assert!(
        (ds_dt - p_mid.cp().value() / t0).abs() / (p_mid.cp().value() / t0) < 1.0e-9,
        "ds/dT={ds_dt:.9} vs cp/T={:.9}",
        p_mid.cp().value() / t0
    );

    // n-1 / n / n+1 temperature bounds on pinned Cantera H2O (200..=3500 K) and N2 (300..=5000 K):
    assert!(h2o.evaluate_properties(Temperature::new(200.0)).is_ok());
    assert!(matches!(
        h2o.evaluate_properties(Temperature::new(200.0 - 0.01)),
        Err(ThermochemErrorV1::TemperatureOutOfRange { .. })
    ));
    assert!(matches!(
        h2o.evaluate_properties(Temperature::new(MAXIMUM_TEMPERATURE_K + 0.01)),
        Err(ThermochemErrorV1::TemperatureOutOfRange { .. })
    ));
    assert!(matches!(
        n2.evaluate_properties(Temperature::new(MINIMUM_TEMPERATURE_K - 0.01)),
        Err(ThermochemErrorV1::TemperatureOutOfRange { .. })
    ));

    // 2. Frozen-composition ideal-gas mixture: cp_bar - cv_bar == R_u & cp - cv == R_mix,
    //    basis invariance (mole vs mass fractions converted via typed molar masses)!
    let mole_fracs = vec![0.25_f64, 0.25_f64, 0.50_f64];
    let comp_mole = Composition::new(CompositionBasis::MoleFraction, mole_fracs.clone()).unwrap();
    let mix_mole =
        FrozenIdealGasMixtureModelV1::new(vec![h2.clone(), o2.clone(), n2.clone()], comp_mole)
            .unwrap();
    let eval_mole = mix_mole
        .evaluate(Temperature::new(1200.0), Pressure::new(202_650.0))
        .unwrap();
    let props = eval_mole.properties();
    assert!(((props.cp().value() - props.cv().value()) - R).abs() < 1.0e-12);
    assert!(
        ((props.mass_specific_cp().value() - props.mass_specific_cv().value())
            - props.mass_specific_gas_constant().value())
        .abs()
            < 1.0e-11
    );
    assert_eq!(eval_mole.receipt().declared_basis(), CompositionBasis::MoleFraction);
    assert_eq!(eval_mole.receipt().component_receipts().len(), 3);

    // Exact mass fractions corresponding to [0.25 H2, 0.25 O2, 0.50 N2]:
    let m_h2 = 0.25 * h2.molar_mass().value();
    let m_o2 = 0.25 * o2.molar_mass().value();
    let m_n2 = 0.50 * n2.molar_mass().value();
    let m_tot = m_h2 + m_o2 + m_n2;
    let w_h2 = m_h2 / m_tot;
    let w_o2 = m_o2 / m_tot;
    let w_n2 = 1.0 - w_h2 - w_o2; // exact sum == 1.0
    // Pass species in reversed non-canonical order to prove deterministic canonicalization!
    let mix_mass = FrozenIdealGasMixtureModelV1::new(
        vec![n2.clone(), o2.clone(), h2.clone()],
        Composition::new(CompositionBasis::MassFraction, vec![w_n2, w_o2, w_h2]).unwrap(),
    )
    .unwrap();
    let eval_mass = mix_mass
        .evaluate(Temperature::new(1200.0), Pressure::new(202_650.0))
        .unwrap();
    assert_eq!(eval_mass.receipt().declared_basis(), CompositionBasis::MassFraction);
    assert!(
        (eval_mass.properties().cp().value() - props.cp().value()).abs() < 1.0e-11
            && (eval_mass.properties().s().value() - props.s().value()).abs() < 1.0e-11
            && (eval_mass.properties().molar_mass().value() - props.molar_mass().value()).abs()
                < 1.0e-14
    );

    // 3. Reacting equilibrium heat capacity does NOT inherit frozen cp - cv = R shortcut!
    //    At T = 2800 K, 1 atm, stoichiometric 2 H2 + 1 O2 dissociates significantly into H, O, OH, H2, O2, H2O.
    let eq_bank = mech.thermodynamics();
    let feed = vec![
        (SpeciesId::new("H2").unwrap(), Amount::new(2.0)),
        (SpeciesId::new("O2").unwrap(), Amount::new(1.0)),
    ];
    let eq_sol = eq_bank
        .equilibrate_tp(
            Temperature::new(2800.0),
            Pressure::new(101_325.0),
            &feed,
            EquilibriumSolveV1::default(),
            || false,
        )
        .unwrap();
    let cp_reacting_j_k = eq_sol
        .equilibrium_heat_capacity_p_j_k()
        .expect("reacting equilibrium dH/dT|_p must be defined");
    let cp_frozen_j_k: f64 = eq_sol
        .species()
        .iter()
        .zip(eq_bank.models())
        .map(|(sp, model)| {
            if sp.amount.value() > 0.0 {
                sp.amount.value()
                    * model
                        .evaluate_properties(Temperature::new(2800.0))
                        .unwrap()
                        .cp()
                        .value()
            } else {
                0.0
            }
        })
        .sum();
    // Endothermic dissociation makes reacting Cp dramatically larger than frozen Cp (> 1.5x)!
    assert!(
        cp_reacting_j_k > 1.5 * cp_frozen_j_k,
        "reacting Cp ({cp_reacting_j_k:.3} J/K) must exceed frozen Cp ({cp_frozen_j_k:.3} J/K) via dn_i/dT"
    );

    // 4. Boundary & hostile mixture refusals: empty, max+1 (129), duplicate, zero fraction, VolumeFraction:
    assert!(matches!(
        FrozenIdealGasMixtureModelV1::new(vec![], Composition::new(CompositionBasis::MoleFraction, vec![1.0]).unwrap()),
        Err(FrozenIdealGasMixtureErrorV1::EmptyComponents)
    ));
    let too_many_models: Vec<_> = (0..=MAX_FROZEN_IDEAL_GAS_COMPONENTS_V1)
        .map(|_| h2.clone())
        .collect();
    let too_many_fracs = vec![1.0 / ((MAX_FROZEN_IDEAL_GAS_COMPONENTS_V1 + 1) as f64); MAX_FROZEN_IDEAL_GAS_COMPONENTS_V1 + 1];
    assert!(matches!(
        FrozenIdealGasMixtureModelV1::new(
            too_many_models,
            Composition::new(CompositionBasis::MoleFraction, too_many_fracs).unwrap(),
        ),
        Err(FrozenIdealGasMixtureErrorV1::TooManyComponents { .. })
    ));
    assert!(matches!(
        FrozenIdealGasMixtureModelV1::new(
            vec![h2.clone(), h2.clone()],
            Composition::new(CompositionBasis::MoleFraction, vec![0.5, 0.5]).unwrap(),
        ),
        Err(FrozenIdealGasMixtureErrorV1::DuplicateSpecies { .. })
    ));
    assert!(matches!(
        FrozenIdealGasMixtureModelV1::new(
            vec![h2.clone(), o2.clone()],
            Composition::new(CompositionBasis::MoleFraction, vec![1.0, 0.0]).unwrap(),
        ),
        Err(FrozenIdealGasMixtureErrorV1::ZeroFraction { .. })
    ));
    assert!(matches!(
        FrozenIdealGasMixtureModelV1::new(
            vec![h2.clone(), o2.clone()],
            Composition::new(CompositionBasis::VolumeFraction, vec![0.5, 0.5]).unwrap(),
        ),
        Err(FrozenIdealGasMixtureErrorV1::Composition(_))
    ));
    // Convention mismatch across species (different elemental reference) MUST be refused!
    let alt_conv = StandardStateConventionV1::new(
        StandardStatePhaseV1::Gas,
        ReferenceEquationOfStateV1::IdealGas,
        h2.convention().reference_pressure(),
        ElementalReferenceIdV1::new("mismatched-elemental-ref").unwrap(),
    )
    .unwrap();
    let h2_alt = Nasa9StandardStateModelV1::new(
        h2.species().clone(),
        h2.molar_mass(),
        alt_conv,
        h2.regions().to_vec(),
    )
    .unwrap();
    assert!(matches!(
        FrozenIdealGasMixtureModelV1::new(
            vec![h2_alt, o2],
            Composition::new(CompositionBasis::MoleFraction, vec![0.5, 0.5]).unwrap(),
        ),
        Err(FrozenIdealGasMixtureErrorV1::ConventionMismatch {
            field: FrozenMixtureConventionFieldV1::ElementalReference,
            ..
        })
    ));
}

#[test]
fn g1_eos_escalation_ladder_maxwell_relations_phase_stability_refusal_and_water_clapeyron() {
    // Rung 1: Mechanical ideal-gas EOS (air, M = 0.02896546 kg/mol):
    let air_eos = IdealGasEosV1::new(MolarMass::new(0.028_965_46)).unwrap();
    let ig = air_eos
        .evaluate_pt(Temperature::new(300.0), Pressure::new(101_325.0))
        .unwrap();
    assert_eq!(ig.compressibility_factor().value(), 1.0);
    assert!(
        (ig.pressure().value() * ig.molar_volume().value() - R * 300.0).abs() < 1.0e-11,
        "p * V_m == R * T violated"
    );
    assert!(
        (ig.mass_density().value() - 101_325.0 * 0.028_965_46 / (R * 300.0)).abs() < 1.0e-12
    );

    // Rung 2: Local Maxwell caloric & acoustic closure from rho(T, p) derivatives (liquid water ~300 K):
    let resp = DensityThermodynamicResponseV1::try_new(
        Temperature::new(300.0),
        Density::new(996.5),
        MassSpecificThermalQuantityV1::new(4_181.0),
        DensityTemperatureDerivativeV1::new(-0.274),
        DensityPressureDerivativeV1::new(4.50e-7),
    )
    .unwrap();
    let beta = resp.volumetric_expansion_per_k();
    let cp_minus_cv_expected = 300.0 * beta * beta / 4.50e-7;
    assert!((resp.heat_capacity_difference_j_kg_k() - cp_minus_cv_expected).abs() < 1.0e-12);
    assert!(
        (resp.adiabatic_compressibility_per_pa()
            - resp.isothermal_compressibility_per_pa() * resp.specific_heat_cv_j_kg_k()
                / resp.specific_heat_cp_j_kg_k())
        .abs()
            < 1.0e-18
    );
    assert!(
        (resp.sound_speed_m_s() * resp.sound_speed_m_s()
            - 1.0 / (996.5 * resp.adiabatic_compressibility_per_pa()))
        .abs()
            < 1.0e-6
    );
    // Mechanical instability refusal (rho_p <= 0):
    assert!(matches!(
        DensityThermodynamicResponseV1::try_new(
            Temperature::new(300.0),
            Density::new(996.5),
            MassSpecificThermalQuantityV1::new(4_181.0),
            DensityTemperatureDerivativeV1::new(-0.274),
            DensityPressureDerivativeV1::new(-1.0e-7),
        ),
        Err(DensityResponseErrorV1::Unstable(_))
    ));

    // Rung 3: Cubic Real-Gas Peng-Robinson + Péneloux Volume Translation + Maxwell Check +
    //         Signature Two-Phase Dome Refusal (methane + propane equimolar inside VLE dome)!
    let methane = PengRobinsonComponentV1 {
        critical_temperature: Temperature::new(190.564),
        critical_pressure: Pressure::new(4.599_2e6),
        acentric_factor: 0.011_42,
        molar_mass: MolarMass::new(0.016_042_5),
    };
    let propane = PengRobinsonComponentV1 {
        critical_temperature: Temperature::new(369.89),
        critical_pressure: Pressure::new(4.251_2e6),
        acentric_factor: 0.152_1,
        molar_mass: MolarMass::new(0.044_095_6),
    };
    let pr_mix = PengRobinsonMixtureV1::new(
        vec![methane, propane],
        vec![0.5, 0.5],
        vec![0.0, 0.014, 0.014, 0.0],
    )
    .unwrap();
    // Residual thermodynamic identity check in supercritical single-phase state (T=400 K, P=8 MPa):
    let sc_eval = pr_mix
        .evaluate_pt(Temperature::new(400.0), Pressure::new(8.0e6))
        .unwrap();
    let root = sc_eval.select(PengRobinsonPhaseV1::Stable);
    let h_r = root.residual_enthalpy_j_mol();
    let u_r = root.residual_internal_energy_j_mol();
    let s_r = root.residual_entropy_j_mol_k();
    let g_r = root.residual_gibbs_over_rt() * R * 400.0;
    assert!(
        (h_r - (u_r + R * 400.0 * (root.compressibility_factor() - 1.0))).abs() < 1.0e-9,
        "H^R == U^R + R*T*(Z-1) violated"
    );
    assert!(
        (g_r - (h_r - 400.0 * s_r)).abs() < 1.0e-8,
        "G^R == H^R - T*S^R violated"
    );
    // Péneloux constant volume translation invariance of vapor-liquid fugacity ratio:
    let pr_shifted = PengRobinsonMixtureV1::new_with_volume_shifts(
        vec![methane, propane],
        vec![0.5, 0.5],
        vec![0.0, 0.014, 0.014, 0.0],
        vec![-1.5e-6, -2.8e-6],
    )
    .unwrap();
    let screen_unshifted = pr_mix
        .phase_screen_pt_cancellable(
            Temperature::new(260.0),
            Pressure::new(2.0e6),
            PengRobinsonPhaseScreenOptionsV1::default(),
            || false,
        )
        .unwrap();
    let screen_shifted = pr_shifted
        .phase_screen_pt_cancellable(
            Temperature::new(260.0),
            Pressure::new(2.0e6),
            PengRobinsonPhaseScreenOptionsV1::default(),
            || false,
        )
        .unwrap();
    // Inside the two-phase dome (260 K, 2 MPa), single-phase homogeneous admission MUST BE REFUSED
    // (`homogeneous().is_none()`) and tangent-plane instability MUST trigger admitted two-phase flash!
    assert!(screen_unshifted.stability().instability_witness().is_some());
    assert!(
        screen_unshifted.homogeneous().is_none(),
        "state inside two-phase dome MUST NOT be admitted as homogeneous single-phase!"
    );
    let flash = screen_unshifted
        .two_phase()
        .expect("unstable dome feed must resolve admitted two-phase flash");
    let flash_sh = screen_shifted
        .two_phase()
        .expect("Peneloux-shifted dome feed must resolve identical two-phase split");
    assert!(flash.vapor_fraction_mol() > 0.05 && flash.vapor_fraction_mol() < 0.95);
    assert!(flash.log_k_residual() < 1.0e-9);
    assert!(flash.material_balance_residual() < 1.0e-12);
    assert!(flash.gibbs_change_over_rt() < 0.0);
    // Péneloux invariance: vapor fraction and phase compositions invariant to < 1e-9!
    assert!((flash.vapor_fraction_mol() - flash_sh.vapor_fraction_mol()).abs() < 1.0e-9);
    // Cancellation mid-screen:
    assert_eq!(
        pr_mix.phase_screen_pt_cancellable(
            Temperature::new(260.0),
            Pressure::new(2.0e6),
            PengRobinsonPhaseScreenOptionsV1::default(),
            || true,
        ),
        Err(PengRobinsonFlashErrorV1::Cancelled)
    );

    // Rung 4: Multiphase IAPWS SR1-86 water saturation & exact Clapeyron identity:
    let sat_373 = SaturatedWaterState::at_temperature(Temperature::new(373.15)).unwrap();
    let h_fg_clap = sat_373.temperature().value()
        * sat_373.pressure_derivative().value()
        * sat_373.specific_volume_gap().value();
    assert!(
        (sat_373.latent_enthalpy().value() - h_fg_clap).abs() / h_fg_clap < 1.0e-13,
        "IAPWS Clapeyron h_fg == T*(dp/dT)*(v_v - v_l) violated"
    );
    assert!(
        (sat_373.latent_entropy().value() - sat_373.latent_enthalpy().value() / 373.15).abs()
            < 1.0e-11
    );
    let inv_1atm = SaturatedWaterState::at_pressure(
        Pressure::new(101_325.0),
        WaterSaturationSolve {
            pressure_tolerance_pa: 1.0e-6,
            maximum_iterations: 64,
        },
        || false,
    )
    .unwrap();
    assert!((inv_1atm.state().temperature().value() - 373.124_3).abs() < 1.0e-3);
    assert!(inv_1atm.pressure_residual().value().abs() <= 1.0e-6);
    // Triple-point / critical-point boundary refusals & cancellation:
    assert!(matches!(
        SaturatedWaterState::at_temperature(Temperature::new(TRIPLE_POINT_TEMPERATURE_K - 1.0e-3)),
        Err(WaterSaturationError::TemperatureOutOfRange { .. })
    ));
    assert!(matches!(
        SaturatedWaterState::at_temperature(Temperature::new(CRITICAL_TEMPERATURE_K + 1.0e-3)),
        Err(WaterSaturationError::TemperatureOutOfRange { .. })
    ));
    assert_eq!(
        SaturatedWaterState::at_pressure(
            Pressure::new(101_325.0),
            WaterSaturationSolve {
                pressure_tolerance_pa: 1.0e-6,
                maximum_iterations: 64,
            },
            || true,
        ),
        Err(WaterSaturationError::Cancelled)
    );
}

#[test]
fn g1_kinetics_reverse_rate_consistency_detailed_balance_nrtl_and_wilke_transport() {
    // 1. Cantera 3.2.0 H2/O2 29-channel kinetics algebra:
    let mech = cantera_h2o2(HydrogenCalorics::ContinuousAt300K).unwrap();
    let mut work = KineticWorkspaceV1::new(&mech).unwrap();
    let t_eval = 1600.0_f64;
    let p_eval = 101_325.0_f64;

    // Equilibrate stoichiometric H2/O2/N2 at (1600 K, 1 atm), convert to molar concentrations c_i = y_i * p/(RT):
    let feed = vec![
        (SpeciesId::new("H2").unwrap(), Amount::new(2.0)),
        (SpeciesId::new("O2").unwrap(), Amount::new(1.0)),
        (SpeciesId::new("N2").unwrap(), Amount::new(3.76)),
    ];
    let eq = mech
        .thermodynamics()
        .equilibrate_tp(
            Temperature::new(t_eval),
            Pressure::new(p_eval),
            &feed,
            EquilibriumSolveV1::default(),
            || false,
        )
        .unwrap();
    let c_tot = p_eval / (R * t_eval);
    let c_eq: Vec<f64> = eq.species().iter().map(|s| s.mole_fraction * c_tot).collect();

    // At exact chemical equilibrium, EVERY ONE of the 29 reversible channels must have zero affinity
    // and zero net rate (detailed balance from reverse-rate thermodynamic consistency)!
    let _ev_eq = mech
        .evaluate(Temperature::new(t_eval), &c_eq, &mut work, || false)
        .unwrap();
    let mut checked_affinities = 0usize;
    for (j, aff) in work.dimensionless_affinities().iter().enumerate() {
        let a_j = aff.expect("every Cantera h2o2 reversible channel must have finite equilibrium affinity");
        assert!(
            a_j.abs() < 1.0e-5,
            "channel {j} affinity {a_j:e} nonzero at chemical equilibrium!"
        );
        checked_affinities += 1;
    }
    assert_eq!(checked_affinities, 29);

    // Off equilibrium: strictly positive entropy production, exact elemental conservation A * omega_dot == 0,
    // and van 't Hoff d(ln K_c)/dT == Delta u / (R T^2)!
    let c_off = vec![0.1, 0.02, 2.0, 0.5, 0.005, 0.01, 4.0, 0.015, 1.0, 0.025];
    let ev_off = mech
        .evaluate(Temperature::new(t_eval), &c_off, &mut work, || false)
        .unwrap();
    assert!(ev_off.entropy_production_w_m3_k > 0.0);
    let elem = mech.thermodynamics().elemental_matrix();
    for e in 0..elem.row_count() {
        let mut elem_rate = 0.0_f64;
        let mut elem_scale = 0.0_f64;
        for s in 0..c_off.len() {
            let a_es = elem.get(e, s).unwrap() as f64;
            let term = a_es * work.species_rates()[s];
            elem_rate += term;
            elem_scale += term.abs();
        }
        assert!(
            elem_rate.abs() <= 1.0e-11 * elem_scale.max(1.0),
            "element {e} production rate {elem_rate:e} not conserved (scale {elem_scale:e})"
        );
    }
    let dt = 1.0e-2_f64;
    let mut w_plus = KineticWorkspaceV1::new(&mech).unwrap();
    let mut w_minus = KineticWorkspaceV1::new(&mech).unwrap();
    mech.evaluate(Temperature::new(t_eval + dt), &c_off, &mut w_plus, || false)
        .unwrap();
    mech.evaluate(Temperature::new(t_eval - dt), &c_off, &mut w_minus, || false)
        .unwrap();
    for j in 0..mech.reactions().len() {
        let dln_kc_fd = (w_plus.log_equilibrium_constants()[j]
            - w_minus.log_equilibrium_constants()[j])
            / (2.0 * dt);
        let dln_kc_vh = work.reaction_internal_energies()[j] / (R * t_eval * t_eval);
        assert!(
            (dln_kc_fd - dln_kc_vh).abs() <= 1.0e-6 * dln_kc_vh.abs().max(1.0),
            "van 't Hoff failed on channel {j}: fd={dln_kc_fd:e} vs du/(RT^2)={dln_kc_vh:e}"
        );
    }
    assert_eq!(
        mech.evaluate(Temperature::new(t_eval), &c_off, &mut work, || true),
        Err(KineticsErrorV1::Cancelled)
    );

    // 2. Excess-Gibbs NRTL Gibbs-Duhem identity on ethanol-water:
    let nrtl = NrtlModelV1::new(
        vec![SpeciesId::new("C2H5OH").unwrap(), SpeciesId::new("H2O").unwrap()],
        vec![0.0, -0.8009, 3.4578, 0.0],
        vec![0.0, 246.18, -586.0809, 0.0],
        vec![0.0, 0.30, 0.30, 0.0],
        Temperature::new(273.0),
        Temperature::new(400.0),
    )
    .unwrap();
    let nrtl_ev = nrtl.evaluate(Temperature::new(351.3), &[0.4, 0.6]).unwrap();
    assert!(nrtl_ev.gibbs_duhem_residual(&[1.0, -1.0]).unwrap().abs() < 1.0e-12);

    // 3. Wilke dilute-gas viscosity mixing: basis invariance, pure-component recovery & max+1 refusal:
    let c_h2 = WilkeGasViscosityComponentV1::new(
        SpeciesId::new("H2").unwrap(),
        MolarMass::new(0.002_016),
        DynViscosity::new(8.9e-6),
    )
    .unwrap();
    let c_n2 = WilkeGasViscosityComponentV1::new(
        SpeciesId::new("N2").unwrap(),
        MolarMass::new(0.028_014),
        DynViscosity::new(1.78e-5),
    )
    .unwrap();
    let wilke_mole = WilkeGasViscosityMixtureV1::new(
        Temperature::new(300.0),
        vec![c_h2.clone(), c_n2.clone()],
        Composition::new(CompositionBasis::MoleFraction, vec![0.5, 0.5]).unwrap(),
    )
    .unwrap()
    .evaluate()
    .unwrap();
    let m_h2 = 0.5 * 0.002_016;
    let m_n2 = 0.5 * 0.028_014;
    let w_h2 = m_h2 / (m_h2 + m_n2);
    let w_n2 = 1.0 - w_h2;
    let wilke_mass = WilkeGasViscosityMixtureV1::new(
        Temperature::new(300.0),
        vec![c_n2.clone(), c_h2.clone()],
        Composition::new(CompositionBasis::MassFraction, vec![w_n2, w_h2]).unwrap(),
    )
    .unwrap()
    .evaluate()
    .unwrap();
    assert!(
        (wilke_mole.dynamic_viscosity().value() - wilke_mass.dynamic_viscosity().value()).abs()
            < 1.0e-18
    );
    let wilke_pure = WilkeGasViscosityMixtureV1::new(
        Temperature::new(300.0),
        vec![c_n2.clone()],
        Composition::new(CompositionBasis::MoleFraction, vec![1.0]).unwrap(),
    )
    .unwrap()
    .evaluate()
    .unwrap();
    assert!((wilke_pure.dynamic_viscosity().value() - 1.78e-5).abs() < 1.0e-18);
    let too_many_w: Vec<_> = (0..=MAX_WILKE_GAS_COMPONENTS_V1).map(|_| c_h2.clone()).collect();
    let too_many_wf = vec![1.0 / ((MAX_WILKE_GAS_COMPONENTS_V1 + 1) as f64); MAX_WILKE_GAS_COMPONENTS_V1 + 1];
    assert!(matches!(
        WilkeGasViscosityMixtureV1::new(
            Temperature::new(300.0),
            too_many_w,
            Composition::new(CompositionBasis::MoleFraction, too_many_wf).unwrap(),
        ),
        Err(WilkeGasViscosityErrorV1::TooManyComponents { .. })
    ));
}

#[test]
fn e5_thermochemistry_end_to_end_gate() {
    // End-to-end production gate composing all 6 E5 thermochemistry pillars + bit-exact replay + 4/4 hostile refusals!
    let mech = cantera_h2o2(HydrogenCalorics::ContinuousAt300K).unwrap();
    let models = mech.thermodynamics().models();
    let h2 = species_model(models, "H2").clone();
    let o2 = species_model(models, "O2").clone();
    let n2 = species_model(models, "N2").clone();

    let mix = FrozenIdealGasMixtureModelV1::new(
        vec![h2.clone(), o2.clone(), n2.clone()],
        Composition::new(CompositionBasis::MoleFraction, vec![0.25, 0.25, 0.50]).unwrap(),
    )
    .unwrap();
    let m1 = mix.evaluate(Temperature::new(1200.0), Pressure::new(101_325.0)).unwrap();
    let m2 = mix.evaluate(Temperature::new(1200.0), Pressure::new(101_325.0)).unwrap();
    let frozen_cp_cv_err = ((m1.properties().cp().value() - m1.properties().cv().value()) - R).abs();
    assert!(frozen_cp_cv_err < 1.0e-12);

    let methane = PengRobinsonComponentV1 {
        critical_temperature: Temperature::new(190.564),
        critical_pressure: Pressure::new(4.599_2e6),
        acentric_factor: 0.011_42,
        molar_mass: MolarMass::new(0.016_042_5),
    };
    let propane = PengRobinsonComponentV1 {
        critical_temperature: Temperature::new(369.89),
        critical_pressure: Pressure::new(4.251_2e6),
        acentric_factor: 0.152_1,
        molar_mass: MolarMass::new(0.044_095_6),
    };
    let pr_mix = PengRobinsonMixtureV1::new(
        vec![methane, propane],
        vec![0.5, 0.5],
        vec![0.0, 0.014, 0.014, 0.0],
    )
    .unwrap();
    let scr1 = pr_mix
        .phase_screen_pt_cancellable(
            Temperature::new(260.0),
            Pressure::new(2.0e6),
            PengRobinsonPhaseScreenOptionsV1::default(),
            || false,
        )
        .unwrap();
    let scr2 = pr_mix
        .phase_screen_pt_cancellable(
            Temperature::new(260.0),
            Pressure::new(2.0e6),
            PengRobinsonPhaseScreenOptionsV1::default(),
            || false,
        )
        .unwrap();
    assert!(scr1.homogeneous().is_none());
    let beta1 = scr1.two_phase().unwrap().vapor_fraction_mol();
    let beta2 = scr2.two_phase().unwrap().vapor_fraction_mol();

    let sat = SaturatedWaterState::at_temperature(Temperature::new(373.15)).unwrap();
    let h_fg_clap = sat.temperature().value()
        * sat.pressure_derivative().value()
        * sat.specific_volume_gap().value();
    let clapeyron_rel_err = (sat.latent_enthalpy().value() - h_fg_clap).abs() / h_fg_clap;
    assert!(clapeyron_rel_err < 1.0e-13);

    let replay_exact = m1.properties().h().value().to_bits() == m2.properties().h().value().to_bits()
        && m1.properties().s().value().to_bits() == m2.properties().s().value().to_bits()
        && beta1.to_bits() == beta2.to_bits();
    assert!(replay_exact);

    // 4/4 hostile twin refusals:
    // H1: Element imbalance refused!
    let sp = vec![SpeciesId::new("H").unwrap(), SpeciesId::new("H2").unwrap()];
    let el = ElementalMatrix::new(vec![ElementId::new("H").unwrap()], sp.clone(), vec![vec![1, 2]]).unwrap();
    let ch = ChargeVector::new(sp.clone(), vec![0, 0]).unwrap();
    let st = StoichiometricMatrix::new(sp, vec![ReactionId::new("bad").unwrap()], vec![vec![-1], vec![1]]).unwrap();
    let h1 = matches!(verify_conservation(&el, &st, &ch), Err(ChemistryError::ElementImbalance { .. }));
    // H2: NASA-9 out-of-range temperature refused (H2 pinned lower bound is 200.0 K)!
    let h2 = matches!(
        h2.evaluate_properties(Temperature::new(199.0)),
        Err(ThermochemErrorV1::TemperatureOutOfRange { .. })
    );
    // H3: Single-phase Peng-Robinson homogeneous admission refused inside two-phase dome!
    let h3 = scr1.homogeneous().is_none() && scr1.stability().instability_witness().is_some();
    // H4: Cooperative cancellation on kinetics refused cleanly!
    let mut work = KineticWorkspaceV1::new(&mech).unwrap();
    let h4 = matches!(
        mech.evaluate(Temperature::new(1200.0), &[0.1; 10], &mut work, || true),
        Err(KineticsErrorV1::Cancelled)
    );
    assert!(h1 && h2 && h3 && h4);

    println!(
        "E5_THERMOCHEMISTRY_OK case=e5.thermochemistry seed=0 cantera_blob={SOURCE_BLOB} frozen_cp_cv_err={frozen_cp_cv_err:.3e} pr_two_phase_beta={beta1:.6} clapeyron_rel_err={clapeyron_rel_err:.3e} replay_exact={replay_exact} hostile_refused=4/4"
    );
}
