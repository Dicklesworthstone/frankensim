//! Integration, conservation, physical oracle, and GRI-Mech 3.0 `[F]` audit
//! tests for [`fs_gas::burner::CombustionBurnerComponent`] (KM4.3).
#![cfg(feature = "component")]

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_gas::burner::{
    BURNER_AUTHORITY_TAG, BurnerConfig, BurnerError, BurnerFuel, BurnerThermochemBank,
    CombustionBurnerComponent, CombustionBurnerState, DENVER_PRESSURE_PA,
    KITCHEN_GAS_SPECIES_COUNT, PORT_AIR_STREAM, PORT_DIAGNOSTICS, PORT_EXHAUST_STREAM,
    PORT_FUEL_STREAM, PORT_PAN_HEAT, SEA_LEVEL_PRESSURE_PA, SLOT_CH4, SLOT_CO, SLOT_CO2, SLOT_H2O,
    SLOT_N2, SLOT_O2, dry_air_mass_fractions, run_gri30_kinetics_audit,
};
use fs_ports::component::conformance::{Case, Observed, check_component};
use fs_ports::component::{
    Component, ContractViolation, ENTHALPY_REF_JANAF_298K_FORMATION, Proposal, STREAM_CARRIED,
    STREAM_ENTHALPY_RATE, STREAM_MASS_RATE, audit_carried_reactions,
    audit_carried_step_with_production, audit_mass_step, audit_step, kitchen_gas_v1,
};

const INCH_M: f64 = 0.0254;
const T_AMB_K: f64 = 300.0;
const T_BOIL_PAN_K: f64 = 373.15;

fn with_cx<T>(gate: &CancelGate, f: impl FnOnce(&Cx<'_>) -> T) -> T {
    let pool = ArenaPool::new(ArenaConfig::default());
    pool.scope(|arena| {
        let key = StreamKey {
            seed: 4301,
            kernel_id: 43,
            tile: 0,
            iteration: 0,
        };
        f(&Cx::new(
            gate,
            arena,
            key,
            Budget::INFINITE,
            ExecMode::Deterministic,
        ))
    })
}

fn build_burner_inputs(
    burner: &CombustionBurnerComponent,
    fuel: BurnerFuel,
    pan_temp_k: f64,
    turndown_u: f64,
    ambient_p_pa: f64,
) -> Vec<f64> {
    let fuel_y = fuel.mass_fractions();
    let air_y = dry_air_mass_fractions();
    let bank = burner.thermochem_bank();
    let fuel_h = bank
        .specific_enthalpy_janaf_j_kg(T_AMB_K, &fuel_y)
        .expect("fuel enthalpy");
    let air_h = bank
        .specific_enthalpy_janaf_j_kg(T_AMB_K, &air_y)
        .expect("air enthalpy");
    let fuel_p = ambient_p_pa + burner.config().regulator_gauge_pressure_pa;
    burner.pack_inputs(
        fuel_p,
        fuel_h,
        &fuel_y,
        ambient_p_pa,
        air_h,
        &air_y,
        ambient_p_pa,
        pan_temp_k,
        turndown_u,
        ambient_p_pa,
    )
}

#[test]
#[allow(clippy::too_many_lines)]
fn g0_elemental_mass_and_formation_enthalpy_conservation_and_component_conformance() {
    let expected_basis = kitchen_gas_v1().expect("kitchen_gas_v1 basis");
    assert_eq!(
        expected_basis.enthalpy_reference().as_str(),
        ENTHALPY_REF_JANAF_298K_FORMATION
    );

    let cases = [
        (
            "ch4-open-top-14in",
            BurnerConfig::commercial_open_top(14.0 * INCH_M),
            BurnerFuel::Methane,
            1.0,
        ),
        (
            "c3h8-open-top-14in",
            BurnerConfig::commercial_open_top(14.0 * INCH_M).with_fuel(BurnerFuel::Propane),
            BurnerFuel::Propane,
            1.0,
        ),
        (
            "ch4-burner-off",
            BurnerConfig::commercial_open_top(14.0 * INCH_M),
            BurnerFuel::Methane,
            0.0,
        ),
    ];

    let gate = CancelGate::new_clock_free();
    with_cx(&gate, |cx| {
        for (label, cfg, fuel, turndown_u) in cases {
            let burner = CombustionBurnerComponent::new(cfg).expect("burner init");
            for port_idx in [PORT_FUEL_STREAM, PORT_AIR_STREAM, PORT_EXHAUST_STREAM] {
                assert_eq!(
                    burner.ports()[port_idx].stream_basis(),
                    Some(&expected_basis),
                    "{label}: stream port {port_idx} must use kitchen_gas_v1 on janaf-298.15K-formation"
                );
            }

            let inputs = build_burner_inputs(
                &burner,
                fuel,
                T_BOIL_PAN_K,
                turndown_u,
                SEA_LEVEL_PRESSURE_PA,
            );
            let start = CombustionBurnerState::off();
            let stale = CombustionBurnerState {
                flame_lit: true,
                adiabatic_flame_temp_k: 1_999.0,
                exhaust_temp_k: 1_111.0,
                equivalence_ratio: 0.91,
                pan_heat_w: 3_333.0,
                pan_efficiency: 0.37,
                species_production_kg_s: [0.001; KITCHEN_GAS_SPECIES_COUNT],
            };
            let dt_s = 0.25;

            // 1. Mandatory fs-ports Component conformance (layout, cancellation,
            //    purity, stale-slot independence, First Law, total mass, admit).
            let observed = check_component(
                &burner,
                &Case {
                    state: &start,
                    stale: &stale,
                    dt_s,
                    inputs: &inputs,
                },
                cx,
            )
            .unwrap_or_else(|e| panic!("{label}: check_component failed: {e}"));
            let Observed::Stepped {
                receipt,
                audit,
                outputs,
            } = observed
            else {
                panic!("{label}: expected Stepped observation");
            };

            // 2. Direct reactive step & elemental closure audit via KM6.1a APIs.
            let mut new_state = stale.clone();
            let mut out_check = vec![f64::NAN; burner.layout().output_len()];
            let prop = burner
                .propose(&start, dt_s, &inputs, &mut new_state, &mut out_check, cx)
                .expect("propose");
            assert_eq!(prop, Proposal::Step(receipt));
            assert_eq!(out_check, outputs);

            let e_old = burner.stored_energy_j(&start).expect("old energy");
            let e_new = burner.stored_energy_j(&new_state).expect("new energy");
            let step_audit = audit_step(
                burner.ports(),
                burner.layout(),
                dt_s,
                &inputs,
                &outputs,
                &receipt,
                e_old,
                e_new,
            )
            .expect("audit_step");
            let m_old = burner.stored_mass_kg(&start).expect("old mass");
            let m_new = burner.stored_mass_kg(&new_state).expect("new mass");
            audit_mass_step(
                burner.ports(),
                burner.layout(),
                dt_s,
                &inputs,
                &outputs,
                m_old,
                m_new,
            )
            .expect("audit_mass_step");

            let mut productions = Vec::with_capacity(KITCHEN_GAS_SPECIES_COUNT);
            for slot in 0..KITCHEN_GAS_SPECIES_COUNT {
                let prod = burner
                    .carried_production(&start, &new_state, dt_s, slot)
                    .expect("carried_production");
                productions.push(prod);
                audit_carried_step_with_production(
                    burner.ports(),
                    burner.layout(),
                    dt_s,
                    &inputs,
                    &outputs,
                    slot,
                    Some(0.0),
                    Some(0.0),
                    prod,
                )
                .unwrap_or_else(|e| panic!("{label}: carried slot {slot} balance failed: {e}"));
            }
            audit_carried_reactions(burner.layout(), &productions, burner.reaction_basis())
                .unwrap_or_else(|e| panic!("{label}: audit_carried_reactions failed: {e}"));

            // 3. Explicit G0 formation-enthalpy & mass-flow wire closure < 1e-11.
            let f_out = &outputs[burner.layout().output_range(PORT_FUEL_STREAM)];
            let a_out = &outputs[burner.layout().output_range(PORT_AIR_STREAM)];
            let e_out = &outputs[burner.layout().output_range(PORT_EXHAUST_STREAM)];
            let q_pan_in = outputs[burner.layout().output_range(PORT_PAN_HEAT)][0];
            let h_scale = (dt_s
                * (f_out[STREAM_ENTHALPY_RATE].abs()
                    + a_out[STREAM_ENTHALPY_RATE].abs()
                    + e_out[STREAM_ENTHALPY_RATE].abs()
                    + q_pan_in.abs()))
            .max(1.0);
            assert!(
                step_audit.balance_defect_j.abs() / h_scale < 1.0e-11,
                "{label}: G0 enthalpy defect {:.3e} J (rel {:.3e})",
                step_audit.balance_defect_j,
                step_audit.balance_defect_j.abs() / h_scale
            );
            assert!(
                audit.balance_defect_j.abs() / h_scale < 1.0e-11,
                "{label}: conformance enthalpy defect {:.3e} J",
                audit.balance_defect_j
            );

            let mass_net =
                f_out[STREAM_MASS_RATE] + a_out[STREAM_MASS_RATE] + e_out[STREAM_MASS_RATE];
            let mass_scale = (f_out[STREAM_MASS_RATE].abs()
                + a_out[STREAM_MASS_RATE].abs()
                + e_out[STREAM_MASS_RATE].abs())
            .max(1.0);
            assert!(
                mass_net.abs() / mass_scale < 1.0e-13,
                "{label}: mass imbalance {:.3e}",
                mass_net
            );

            if turndown_u > 0.0 {
                assert!(new_state.flame_lit);
                assert!(q_pan_in < 0.0, "{label}: pan_heat must flow out of burner");
                assert!(e_out[STREAM_MASS_RATE] < 0.0, "{label}: exhaust must exit");
                assert!(
                    e_out[STREAM_CARRIED + SLOT_CO2] < 0.0
                        && e_out[STREAM_CARRIED + SLOT_H2O] < 0.0,
                    "{label}: CO2 and H2O must leave in exhaust stream"
                );
            } else {
                assert!(!new_state.flame_lit);
                assert!(q_pan_in.abs() <= 1.0e-15);
                assert!(e_out[STREAM_MASS_RATE].abs() <= 1.0e-15);
            }
        }
    });
}

#[test]
fn g1_stoichiometric_methane_and_propane_adiabatic_flame_temperatures() {
    let bank = BurnerThermochemBank::new().expect("thermochem bank");

    // NIST / Turns (An Introduction to Combustion, Table 2.2) stoichiometric
    // adiabatic flame temperatures in dry air at 298.15 K, 1 atm:
    //   CH4:  2226 K
    //   C3H8: 2267 K
    let ch4_298 = bank
        .adiabatic_flame_equilibrium(
            BurnerFuel::Methane,
            1.0,
            298.15,
            SEA_LEVEL_PRESSURE_PA,
            || false,
        )
        .expect("CH4 stoich 298.15 K");
    let c3h8_298 = bank
        .adiabatic_flame_equilibrium(
            BurnerFuel::Propane,
            1.0,
            298.15,
            SEA_LEVEL_PRESSURE_PA,
            || false,
        )
        .expect("C3H8 stoich 298.15 K");

    assert_eq!(ch4_298.authority, BURNER_AUTHORITY_TAG);
    assert_eq!(c3h8_298.authority, BURNER_AUTHORITY_TAG);
    assert!(
        (ch4_298.temperature_k - 2_226.0).abs() < 15.0,
        "CH4 T_ad = {:.2} K (expected 2226 +/- 15 K)",
        ch4_298.temperature_k
    );
    assert!(
        (c3h8_298.temperature_k - 2_267.0).abs() < 15.0,
        "C3H8 T_ad = {:.2} K (expected 2267 +/- 15 K)",
        c3h8_298.temperature_k
    );
    assert!(
        c3h8_298.temperature_k > ch4_298.temperature_k,
        "propane stoichiometric flame must exceed methane"
    );
    assert!(ch4_298.max_relative_elemental_residual < 1.0e-11);
    assert!(c3h8_298.max_relative_elemental_residual < 1.0e-11);

    // Lean vs stoichiometric vs rich CO surge on methane equilibrium.
    let lean = bank
        .adiabatic_flame_equilibrium(
            BurnerFuel::Methane,
            0.72,
            T_AMB_K,
            SEA_LEVEL_PRESSURE_PA,
            || false,
        )
        .expect("lean CH4");
    let rich = bank
        .adiabatic_flame_equilibrium(
            BurnerFuel::Methane,
            1.25,
            T_AMB_K,
            SEA_LEVEL_PRESSURE_PA,
            || false,
        )
        .expect("rich CH4");
    assert!(ch4_298.temperature_k > lean.temperature_k + 250.0);
    assert!(ch4_298.temperature_k > rich.temperature_k + 80.0);
    assert!(
        rich.y_co > 0.04 && rich.y_co > 4.0 * ch4_298.y_co && rich.y_co > 100.0 * lean.y_co,
        "rich equilibrium CO ({:.5}) must surge over stoich ({:.5}) and lean ({:.5})",
        rich.y_co,
        ch4_298.y_co,
        lean.y_co
    );
    assert!(lean.y_o2 > 0.04 && rich.y_o2 < 1.0e-4);
}

#[test]
#[allow(clippy::too_many_lines)]
fn emergent_open_top_sealed_ir_efficiencies_pan_diameter_and_denver_altitude() {
    let bank = BurnerThermochemBank::new().expect("bank");
    let fuel_y = BurnerFuel::Methane.mass_fractions();
    let air_y = dry_air_mass_fractions();
    let fuel_h = bank
        .specific_enthalpy_janaf_j_kg(T_AMB_K, &fuel_y)
        .expect("fuel h");
    let air_h = bank
        .specific_enthalpy_janaf_j_kg(T_AMB_K, &air_y)
        .expect("air h");

    // 1. Commercial Open-Top ASTM F1521 efficiency band (35-45%) & firing sweep.
    let op_12in_10kw = bank
        .evaluate_operating_point(
            &BurnerConfig::commercial_open_top(12.0 * INCH_M),
            fuel_h,
            &fuel_y,
            air_h,
            &air_y,
            T_BOIL_PAN_K,
            1.0,
            SEA_LEVEL_PRESSURE_PA,
            || false,
        )
        .expect("open-top 12in 10kW");
    let op_14in_10kw = bank
        .evaluate_operating_point(
            &BurnerConfig::commercial_open_top(14.0 * INCH_M),
            fuel_h,
            &fuel_y,
            air_h,
            &air_y,
            T_BOIL_PAN_K,
            1.0,
            SEA_LEVEL_PRESSURE_PA,
            || false,
        )
        .expect("open-top 14in 10kW");
    let op_12in_7kw = bank
        .evaluate_operating_point(
            &BurnerConfig::commercial_open_top(12.0 * INCH_M),
            fuel_h,
            &fuel_y,
            air_h,
            &air_y,
            T_BOIL_PAN_K,
            0.7,
            SEA_LEVEL_PRESSURE_PA,
            || false,
        )
        .expect("open-top 12in 7kW");

    for (name, op) in [
        ("open-top 12in 10kW", &op_12in_10kw),
        ("open-top 14in 10kW", &op_14in_10kw),
        ("open-top 12in 7kW", &op_12in_7kw),
    ] {
        assert_eq!(op.authority, BURNER_AUTHORITY_TAG);
        assert!(
            (0.35..=0.45).contains(&op.emergent_pan_efficiency),
            "{name}: emergent open-top efficiency {:.3} outside ASTM F1521 35-45% band",
            op.emergent_pan_efficiency
        );
        assert!(op.pan_convection_w > 0.0 && op.pan_gas_radiation_w > 0.0);
        assert!(op.exhaust_temp_k > T_BOIL_PAN_K && op.exhaust_temp_k < op.adiabatic_flame_temp_k);
        assert!(op.max_relative_elemental_residual < 1.0e-12);
        assert!(op.relative_enthalpy_residual < 1.0e-11);
    }

    // 2. Monotonic pan-diameter sweep: 8" < 10" < 12" < 14".
    let mut prev_eta = 0.0;
    let mut prev_q = 0.0;
    let mut eta_8 = 0.0;
    let mut eta_14 = 0.0;
    for d_in in [8.0, 10.0, 12.0, 14.0] {
        let op = bank
            .evaluate_operating_point(
                &BurnerConfig::commercial_open_top(d_in * INCH_M),
                fuel_h,
                &fuel_y,
                air_h,
                &air_y,
                T_BOIL_PAN_K,
                1.0,
                SEA_LEVEL_PRESSURE_PA,
                || false,
            )
            .expect("diameter sweep");
        assert!(
            op.emergent_pan_efficiency > prev_eta,
            "efficiency must increase monotonically with pan diameter at {d_in} in"
        );
        assert!(op.pan_total_heat_w > prev_q);
        if (d_in - 8.0).abs() < 1.0e-9 {
            eta_8 = op.emergent_pan_efficiency;
        }
        if (d_in - 14.0).abs() < 1.0e-9 {
            eta_14 = op.emergent_pan_efficiency;
        }
        prev_eta = op.emergent_pan_efficiency;
        prev_q = op.pan_total_heat_w;
    }
    assert!(
        eta_14 - eta_8 > 0.10,
        "14in pot ({eta_14:.3}) must exceed 8in pan ({eta_8:.3}) by >10 percentage points"
    );

    // 3. Sealed & Infrared burner architectures emerge at higher efficiency than open-top.
    let sealed_14 = bank
        .evaluate_operating_point(
            &BurnerConfig::commercial_sealed(14.0 * INCH_M),
            fuel_h,
            &fuel_y,
            air_h,
            &air_y,
            T_BOIL_PAN_K,
            1.0,
            SEA_LEVEL_PRESSURE_PA,
            || false,
        )
        .expect("sealed 14in");
    let ir_14 = bank
        .evaluate_operating_point(
            &BurnerConfig::commercial_infrared(14.0 * INCH_M),
            fuel_h,
            &fuel_y,
            air_h,
            &air_y,
            T_BOIL_PAN_K,
            1.0,
            SEA_LEVEL_PRESSURE_PA,
            || false,
        )
        .expect("infrared 14in");
    assert!(
        sealed_14.emergent_pan_efficiency > op_14in_10kw.emergent_pan_efficiency + 0.05,
        "sealed ({:.3}) must outperform open-top ({:.3})",
        sealed_14.emergent_pan_efficiency,
        op_14in_10kw.emergent_pan_efficiency
    );
    assert!(
        (0.48..=0.58).contains(&ir_14.emergent_pan_efficiency),
        "infrared emergent efficiency {:.3} outside 48-58% band",
        ir_14.emergent_pan_efficiency
    );
    assert!(
        ir_14.pan_plaque_radiation_w > 1_000.0,
        "infrared ceramic plaque must contribute >1 kW radiative transfer (got {:.1} W)",
        ir_14.pan_plaque_radiation_w
    );

    // 4. Standoff-gap sensitivity: wider gap reduces pan heat transfer.
    let op_tight_gap = bank
        .evaluate_operating_point(
            &BurnerConfig::commercial_open_top(12.0 * INCH_M).with_standoff_gap_m(0.025),
            fuel_h,
            &fuel_y,
            air_h,
            &air_y,
            T_BOIL_PAN_K,
            1.0,
            SEA_LEVEL_PRESSURE_PA,
            || false,
        )
        .expect("tight gap");
    let op_wide_gap = bank
        .evaluate_operating_point(
            &BurnerConfig::commercial_open_top(12.0 * INCH_M).with_standoff_gap_m(0.055),
            fuel_h,
            &fuel_y,
            air_h,
            &air_y,
            T_BOIL_PAN_K,
            1.0,
            SEA_LEVEL_PRESSURE_PA,
            || false,
        )
        .expect("wide gap");
    assert!(op_tight_gap.emergent_pan_efficiency > op_wide_gap.emergent_pan_efficiency);

    // 5. Denver 5,280 ft (83.4 kPa) altitude firing-rate & radiation shift.
    let denver = bank
        .evaluate_operating_point(
            &BurnerConfig::commercial_open_top(12.0 * INCH_M),
            fuel_h,
            &fuel_y,
            air_h,
            &air_y,
            T_BOIL_PAN_K,
            1.0,
            DENVER_PRESSURE_PA,
            || false,
        )
        .expect("Denver altitude");
    let firing_ratio = denver.firing_rate_lhv_w / op_12in_10kw.firing_rate_lhv_w;
    assert!(
        (0.89..=0.92).contains(&firing_ratio),
        "Denver 83.4 kPa orifice firing ratio {firing_ratio:.4} expected ~0.908"
    );
    assert!(denver.pan_total_heat_w < op_12in_10kw.pan_total_heat_w);
    assert!(denver.gas_emissivity_wsggm < op_12in_10kw.gas_emissivity_wsggm);
    assert!(
        denver.equivalence_ratio > op_12in_10kw.equivalence_ratio,
        "reduced secondary-air density at Denver must richen equivalence ratio"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn planted_negative_flame_out_refusals_and_stoichiometry_corruption_audit() {
    let bank = BurnerThermochemBank::new().expect("bank");

    // 1. Out-of-flammability equivalence ratios -> typed FlameOut refusal (zero NaN/panic).
    assert!(matches!(
        bank.adiabatic_flame_equilibrium(
            BurnerFuel::Methane,
            0.30,
            T_AMB_K,
            SEA_LEVEL_PRESSURE_PA,
            || false,
        ),
        Err(BurnerError::FlameOut { .. })
    ));
    assert!(matches!(
        bank.adiabatic_flame_equilibrium(
            BurnerFuel::Methane,
            2.10,
            T_AMB_K,
            SEA_LEVEL_PRESSURE_PA,
            || false,
        ),
        Err(BurnerError::FlameOut { .. })
    ));

    let gate = CancelGate::new_clock_free();
    with_cx(&gate, |cx| {
        // Ultra-lean burner component step -> FlameOut.
        let lean_burner = CombustionBurnerComponent::new(
            BurnerConfig::commercial_open_top(12.0 * INCH_M).with_equivalence_ratio(0.32),
        )
        .expect("lean burner");
        let lean_inputs = build_burner_inputs(
            &lean_burner,
            BurnerFuel::Methane,
            T_BOIL_PAN_K,
            1.0,
            SEA_LEVEL_PRESSURE_PA,
        );
        let start = CombustionBurnerState::off();
        let mut next = CombustionBurnerState::off();
        let mut out = vec![0.0; lean_burner.layout().output_len()];
        assert!(matches!(
            lean_burner.propose(&start, 0.1, &lean_inputs, &mut next, &mut out, cx),
            Err(BurnerError::FlameOut { .. })
        ));

        // Ultra-rich burner component step -> FlameOut.
        let rich_burner = CombustionBurnerComponent::new(
            BurnerConfig::commercial_open_top(12.0 * INCH_M).with_equivalence_ratio(2.05),
        )
        .expect("rich burner");
        let rich_inputs = build_burner_inputs(
            &rich_burner,
            BurnerFuel::Methane,
            T_BOIL_PAN_K,
            1.0,
            SEA_LEVEL_PRESSURE_PA,
        );
        assert!(matches!(
            rich_burner.propose(&start, 0.1, &rich_inputs, &mut next, &mut out, cx),
            Err(BurnerError::FlameOut { .. })
        ));

        // Invalid turndown (> 1.0), pure-N2 fuel (NoCombustibleFuel), pure-N2 air (InsufficientOxidizer).
        let nominal =
            CombustionBurnerComponent::new(BurnerConfig::commercial_open_top(12.0 * INCH_M))
                .expect("nominal burner");
        let bad_u_inputs = build_burner_inputs(
            &nominal,
            BurnerFuel::Methane,
            T_BOIL_PAN_K,
            1.25,
            SEA_LEVEL_PRESSURE_PA,
        );
        assert!(matches!(
            nominal.propose(&start, 0.1, &bad_u_inputs, &mut next, &mut out, cx),
            Err(BurnerError::InvalidInput(_))
        ));

        let mut n2_only = [0.0; KITCHEN_GAS_SPECIES_COUNT];
        n2_only[SLOT_N2] = 1.0;
        let n2_h = nominal
            .thermochem_bank()
            .specific_enthalpy_janaf_j_kg(T_AMB_K, &n2_only)
            .expect("N2 enthalpy");
        let air_y = dry_air_mass_fractions();
        let air_h = nominal
            .thermochem_bank()
            .specific_enthalpy_janaf_j_kg(T_AMB_K, &air_y)
            .expect("air h");
        let fuel_y = BurnerFuel::Methane.mass_fractions();
        let fuel_h = nominal
            .thermochem_bank()
            .specific_enthalpy_janaf_j_kg(T_AMB_K, &fuel_y)
            .expect("fuel h");

        let no_fuel_in = nominal.pack_inputs(
            SEA_LEVEL_PRESSURE_PA + 871.8,
            n2_h,
            &n2_only,
            SEA_LEVEL_PRESSURE_PA,
            air_h,
            &air_y,
            SEA_LEVEL_PRESSURE_PA,
            T_BOIL_PAN_K,
            1.0,
            SEA_LEVEL_PRESSURE_PA,
        );
        assert!(matches!(
            nominal.propose(&start, 0.1, &no_fuel_in, &mut next, &mut out, cx),
            Err(BurnerError::NoCombustibleFuel)
        ));

        let no_o2_in = nominal.pack_inputs(
            SEA_LEVEL_PRESSURE_PA + 871.8,
            fuel_h,
            &fuel_y,
            SEA_LEVEL_PRESSURE_PA,
            n2_h,
            &n2_only,
            SEA_LEVEL_PRESSURE_PA,
            T_BOIL_PAN_K,
            1.0,
            SEA_LEVEL_PRESSURE_PA,
        );
        assert!(matches!(
            nominal.propose(&start, 0.1, &no_o2_in, &mut next, &mut out, cx),
            Err(BurnerError::InsufficientOxidizer)
        ));

        // 2. Planted stoichiometry corruption refused by KM6.1a audit_carried_reactions.
        let valid_inputs = build_burner_inputs(
            &nominal,
            BurnerFuel::Methane,
            T_BOIL_PAN_K,
            1.0,
            SEA_LEVEL_PRESSURE_PA,
        );
        let prop = nominal
            .propose(&start, 0.1, &valid_inputs, &mut next, &mut out, cx)
            .expect("valid step");
        assert!(matches!(prop, Proposal::Step(_)));

        let mut productions: Vec<Option<f64>> = (0..KITCHEN_GAS_SPECIES_COUNT)
            .map(|slot| {
                nominal
                    .carried_production(&start, &next, 0.1, slot)
                    .expect("prod")
            })
            .collect();
        audit_carried_reactions(nominal.layout(), &productions, nominal.reaction_basis())
            .expect("clean production must pass");

        // Mass-preserving carbon/hydrogen corruption (+CO2, -H2O by equal mass).
        let mut mass_preserving_corrupt = productions.clone();
        mass_preserving_corrupt[SLOT_CO2] =
            Some(mass_preserving_corrupt[SLOT_CO2].unwrap_or(0.0) + 1.0e-5);
        mass_preserving_corrupt[SLOT_H2O] =
            Some(mass_preserving_corrupt[SLOT_H2O].unwrap_or(0.0) - 1.0e-5);
        let err = audit_carried_reactions(
            nominal.layout(),
            &mass_preserving_corrupt,
            nominal.reaction_basis(),
        )
        .expect_err("corrupted stoichiometry must be rejected");
        assert!(
            matches!(err, ContractViolation::ElementalImbalance { ref element, .. } if element == "C"),
            "expected ElementalImbalance on C, got {err}"
        );

        // Single-species CH4/CO fault -> rejected.
        productions[SLOT_CO] = Some(productions[SLOT_CO].unwrap_or(0.0) + 1.0e-5);
        assert!(
            audit_carried_reactions(nominal.layout(), &productions, nominal.reaction_basis())
                .is_err()
        );
        // Verify diagnostics port recorded live telemetry.
        let diag = &out[nominal.layout().output_range(PORT_DIAGNOSTICS)];
        assert!(diag[0] > 1_700.0 && diag[1] > T_BOIL_PAN_K && (diag[5] - 1.0).abs() <= 1.0e-12);
    });
}

#[test]
#[allow(clippy::too_many_lines)]
fn state_charter_codec_roundtrip_and_identity_words() {
    let charter = CombustionBurnerComponent::STATE_CHARTER.expect("STATE_CHARTER declared");
    assert_eq!(charter.owner, "fs-gas::CombustionBurner");
    assert_eq!(charter.state_family, "combustion-burner-v1");
    assert_eq!(charter.codec_version, 1);

    let burner_a = CombustionBurnerComponent::new(BurnerConfig::commercial_open_top(12.0 * INCH_M))
        .expect("burner A");
    let burner_a2 =
        CombustionBurnerComponent::new(BurnerConfig::commercial_open_top(12.0 * INCH_M))
            .expect("burner A2");
    let burner_b = CombustionBurnerComponent::new(BurnerConfig::commercial_open_top(14.0 * INCH_M))
        .expect("burner B");
    let burner_ir =
        CombustionBurnerComponent::new(BurnerConfig::commercial_infrared(12.0 * INCH_M))
            .expect("burner IR");

    let (mut id_a, mut id_a2, mut id_b, mut id_ir) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    burner_a.identity_words(&mut id_a);
    burner_a2.identity_words(&mut id_a2);
    burner_b.identity_words(&mut id_b);
    burner_ir.identity_words(&mut id_ir);
    assert_eq!(id_a, id_a2);
    assert_ne!(id_a, id_b);
    assert_ne!(id_a, id_ir);

    // Roundtrip both off and lit states to the bit.
    let gate = CancelGate::new_clock_free();
    let lit_state = with_cx(&gate, |cx| {
        let inputs = build_burner_inputs(
            &burner_a,
            BurnerFuel::Methane,
            T_BOIL_PAN_K,
            1.0,
            SEA_LEVEL_PRESSURE_PA,
        );
        let mut next = CombustionBurnerState::off();
        let mut out = vec![0.0; burner_a.layout().output_len()];
        burner_a
            .propose(
                &CombustionBurnerState::off(),
                0.1,
                &inputs,
                &mut next,
                &mut out,
                cx,
            )
            .expect("lit propose");
        next
    });

    for state in [CombustionBurnerState::off(), lit_state] {
        let mut words = Vec::new();
        assert!(burner_a.encode_state(&state, &mut words));
        assert_eq!(words.len(), 15);
        let decoded = burner_a.decode_state(&words).expect("decode valid state");
        assert_eq!(decoded, state);
    }

    // Planted-negative malformed words refused cleanly.
    assert!(burner_a.decode_state(&[0; 14]).is_none());
    assert!(burner_a.decode_state(&[0; 16]).is_none());
    let mut bad_flag = [0u64; 15];
    bad_flag[0] = 2;
    assert!(burner_a.decode_state(&bad_flag).is_none());
    let mut bad_off_heat = [0u64; 15];
    bad_off_heat[4] = 100.0_f64.to_bits();
    assert!(burner_a.decode_state(&bad_off_heat).is_none());
    let mut bad_nan = [0u64; 15];
    bad_nan[0] = 1;
    bad_nan[1] = f64::NAN.to_bits();
    assert!(burner_a.decode_state(&bad_nan).is_none());

    // Ensure CH4 and O2 consumption signs are negative on lit state.
    let mut words = Vec::new();
    let lit_check = with_cx(&gate, |cx| {
        let inputs = build_burner_inputs(
            &burner_a,
            BurnerFuel::Methane,
            T_BOIL_PAN_K,
            1.0,
            SEA_LEVEL_PRESSURE_PA,
        );
        let mut next = CombustionBurnerState::off();
        let mut out = vec![0.0; burner_a.layout().output_len()];
        burner_a
            .propose(
                &CombustionBurnerState::off(),
                0.1,
                &inputs,
                &mut next,
                &mut out,
                cx,
            )
            .expect("lit propose 2");
        next
    });
    assert!(lit_check.species_production_kg_s[SLOT_CH4] < 0.0);
    assert!(lit_check.species_production_kg_s[SLOT_O2] < 0.0);
    assert!(lit_check.species_production_kg_s[SLOT_CO2] > 0.0);
    assert!(lit_check.species_production_kg_s[SLOT_H2O] > 0.0);
    assert!(burner_a.encode_state(&lit_check, &mut words));
}

#[test]
fn f_mode_gri30_rich_combustion_co_surge_and_cold_non_ignition() {
    // Full 53-species / 325-reaction GRI-Mech 3.0 stiff constant-pressure kinetics.
    // Lean (phi = 0.70) vs Rich (phi = 1.25 > 1.15) at 1550 K pre-ignition kernel.
    let lean = run_gri30_kinetics_audit(
        BurnerFuel::Methane,
        0.70,
        SEA_LEVEL_PRESSURE_PA,
        1_550.0,
        0.006,
        || false,
    )
    .expect("GRI-30 lean ignition audit");

    let rich = run_gri30_kinetics_audit(
        BurnerFuel::Methane,
        1.25,
        SEA_LEVEL_PRESSURE_PA,
        1_550.0,
        0.006,
        || false,
    )
    .expect("GRI-30 rich ignition audit");

    let cold = run_gri30_kinetics_audit(
        BurnerFuel::Methane,
        1.0,
        SEA_LEVEL_PRESSURE_PA,
        600.0,
        0.002,
        || false,
    )
    .expect("GRI-30 cold non-ignition audit");

    assert_eq!(lean.authority, BURNER_AUTHORITY_TAG);
    assert_eq!(rich.authority, BURNER_AUTHORITY_TAG);
    assert_eq!(cold.authority, BURNER_AUTHORITY_TAG);

    assert!(
        lean.ignited && lean.final_temp_k > 2_200.0,
        "lean GRI-30 kernel must ignite: T_final={:.1} K",
        lean.final_temp_k
    );
    assert!(
        rich.ignited && rich.final_temp_k > 2_200.0,
        "rich GRI-30 kernel must ignite: T_final={:.1} K",
        rich.final_temp_k
    );
    assert!(
        !cold.ignited && (cold.final_temp_k - 600.0).abs() < 5.0,
        "600 K cold mixture must not autoignite: T_final={:.2} K",
        cold.final_temp_k
    );

    // Rich-mixture CO surge (phi = 1.25 > 1.15): >30,000 ppm CO and >2.5x lean CO.
    assert!(
        rich.co_mole_fraction > 0.03
            && rich.co_mole_fraction > 2.5 * lean.co_mole_fraction
            && rich.co_to_co2_ratio > 2.5 * lean.co_to_co2_ratio,
        "GRI-30 rich CO surge failed: rich y_CO={:.5} (CO/CO2={:.3}) vs lean y_CO={:.5} (CO/CO2={:.3})",
        rich.co_mole_fraction,
        rich.co_to_co2_ratio,
        lean.co_mole_fraction,
        lean.co_to_co2_ratio
    );
    assert!(lean.max_relative_element_residual < 1.0e-8);
    assert!(rich.max_relative_element_residual < 1.0e-8);
    assert!(lean.accepted_steps > 0 && rich.accepted_steps > 0);
}
