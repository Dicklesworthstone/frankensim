//! Conformance tests for dissolved-gas solubility of air components (`N2`, `O2`,
//! `Ar`, `CO2`) in pure liquid water built on `IdealGasLiquidPartition`.
//!
//! Primary numerical oracles:
//! - IAPWS Guideline G7-04 (Kyoto, September 2004; Fernández-Prini, Alvarez &
//!   Harvey, *J. Phys. Chem. Ref. Data* 32, 903–916, 2003), Eq. (3), Table 2
//!   (validity intervals), Table 5 (RMS deviations), and Table 6 (4-decimal
//!   check values of `ln(k_H / 1 GPa)` at 300, 400, 500, 600 K).
//! - Rolf Sander (2023), *Compilation of Henry's law constants (version 5.0.0)
//!   for water as solvent*, *Atmos. Chem. Phys.* 23, 10901–12440,
//!   `doi:10.5194/acp-23-10901-2023` (`HscpSI.f90`):
//!   - **Same-source consistency check** of `H^{cp}(T)` [mol m^-3 Pa^-1] unit
//!     conversion and ambient van 't Hoff slope against Sander ref 2105
//!     (Fernández-Prini, Alvarez & Harvey, 2003 — the same primary evaluation as
//!     IAPWS G7-04, so it checks transcription/unit consistency rather than
//!     experimental independence).
//!   - **Independent ambient cross-checks** (`283.15–313.15 K`) against
//!     JPL-19 (Sander ref 3500, for `N2`, `O2`, `CO2`) and Wilhelm et al.
//!     (1977, Sander ref 190, for `Ar`).

use fs_math::det;
use fs_qty::{
    Amount, AmountConcentration, Density, Dimensionless, Dims, Mass, Pressure, Temperature, Volume,
};
use fs_thermochem::stoichiometry::thermodynamics::gas_liquid::{
    DissolvedGasSpecies, GasComponentFraction, GasHeadspaceBasis, GasLiquidError,
    HenrySolubilityConcentration, HenrySolubilityMolality, HenrySolubilityPoint,
    HenryVolatilityConstant, IAPWS_G7_04_CITATION, Molality, OUTSIDE_VALIDITY_CODE,
    WATER_MOLAR_MASS_IAPWS95, dissolved_gas_mixture_at_total_pressure,
    dissolved_gas_mixture_release_on_pressure_drop,
};

const IAPWS_SOURCE_LOC: &str = "IAPWS G7-04 (2004) Eq.(3), Table 2 & Table 6 (pp. 2-3, 8)";
const SANDER_SOURCE_LOC: &str =
    "Sander (2023) Atmos. Chem. Phys. 23, 10901-12440 v5.0.0 HscpSI.f90";

fn dry_air_fixture() -> [GasComponentFraction; 4] {
    [
        GasComponentFraction {
            species: DissolvedGasSpecies::Nitrogen,
            mole_fraction: Dimensionless::new(0.780_84),
        },
        GasComponentFraction {
            species: DissolvedGasSpecies::Oxygen,
            mole_fraction: Dimensionless::new(0.209_46),
        },
        GasComponentFraction {
            species: DissolvedGasSpecies::Argon,
            mole_fraction: Dimensionless::new(0.009_34),
        },
        GasComponentFraction {
            species: DissolvedGasSpecies::CarbonDioxide,
            mole_fraction: Dimensionless::new(0.000_36),
        },
    ]
}

fn close_rel(actual: f64, expected: f64, rel_tol: f64, label: &str) {
    let scale = expected.abs().max(1e-30);
    let err = (actual - expected).abs();
    assert!(
        err <= rel_tol * scale,
        "{label}: actual={actual:.12e} expected={expected:.12e} rel_err={:.3e} > {rel_tol:.3e}",
        err / scale
    );
}

#[test]
fn iapws_g7_04_table6_check_values_match_all_air_components_within_precision() {
    // Table 6 (p. 8) of IAPWS G7-04 reports ln(k_H / 1 GPa) to 4 decimal
    // places (rounding half-ULP = 5e-5). We require <= 6e-5 to allow the 3-ULP
    // deterministic math budget while rejecting any coefficient error.
    let table6_in_range: &[(DissolvedGasSpecies, f64, f64)] = &[
        (DissolvedGasSpecies::Nitrogen, 300.0, 2.1716),
        (DissolvedGasSpecies::Nitrogen, 400.0, 2.3509),
        (DissolvedGasSpecies::Nitrogen, 500.0, 1.4842),
        (DissolvedGasSpecies::Nitrogen, 600.0, 0.1647),
        (DissolvedGasSpecies::Oxygen, 300.0, 1.5024),
        (DissolvedGasSpecies::Oxygen, 400.0, 1.8832),
        (DissolvedGasSpecies::Oxygen, 500.0, 1.1630),
        (DissolvedGasSpecies::Oxygen, 600.0, -0.0276),
        (DissolvedGasSpecies::Argon, 300.0, 1.4061),
        (DissolvedGasSpecies::Argon, 400.0, 1.8079),
        (DissolvedGasSpecies::Argon, 500.0, 1.1536),
        (DissolvedGasSpecies::CarbonDioxide, 300.0, -1.7508),
        (DissolvedGasSpecies::CarbonDioxide, 400.0, -0.5450),
        (DissolvedGasSpecies::CarbonDioxide, 500.0, -0.6524),
        (DissolvedGasSpecies::CarbonDioxide, 600.0, -1.3489),
    ];

    for &(species, temp_k, expected_ln_kh_1gpa) in table6_in_range {
        let point = HenrySolubilityPoint::at_temperature(species, Temperature::new(temp_k))
            .unwrap_or_else(|e| {
                panic!("in-range Table 6 point {species} at {temp_k} K failed: {e}")
            });
        let computed = point.ln_kh_over_1gpa().value();
        let diff = (computed - expected_ln_kh_1gpa).abs();
        let comp = species.formula();
        let h_cp = point.henry_solubility_concentration().value();
        println!(
            "{{\"case\":\"iapws_table6\",\"component\":\"{comp}\",\"temperature_k\":{temp_k:.2},\"computed_ln_kh_1gpa\":{computed:.6},\"textbook_ln_kh_1gpa\":{expected_ln_kh_1gpa:.4},\"abs_diff\":{diff:.2e},\"computed_h_cp_mol_m3_pa\":{h_cp:.6e},\"source_location\":\"{IAPWS_SOURCE_LOC}\"}}"
        );
        assert!(
            diff <= 6.0e-5,
            "{comp} at {temp_k} K: computed ln(k_H/1GPa)={computed:.6}, Table 6={expected_ln_kh_1gpa:.4}, diff={diff:.2e}"
        );
        assert_eq!(point.source_citation(), IAPWS_G7_04_CITATION);
    }

    // Table 6 prints Ar at 600 K in italics to denote extrapolation past
    // Table 2's T_max = 568.36 K; it MUST be refused as `outside_validity`.
    let ar_600 =
        HenrySolubilityPoint::at_temperature(DissolvedGasSpecies::Argon, Temperature::new(600.0));
    match ar_600 {
        Err(GasLiquidError::OutsideValidity {
            code,
            axis,
            value,
            min,
            max,
        }) => {
            assert_eq!(code, OUTSIDE_VALIDITY_CODE);
            assert_eq!(axis, "temperature");
            assert!((value - 600.0).abs() < 1e-12);
            assert!((min - 273.19).abs() < 1e-12);
            assert!((max - 568.36).abs() < 1e-12);
        }
        other => panic!("expected outside_validity for Ar at 600 K, got {other:?}"),
    }

    // Physical sanity: over liquid ambient-to-warm water (288.15 K -> 333.15 K),
    // solubility H^{cp} decreases with warming for all four air components.
    for species in DissolvedGasSpecies::ALL {
        let cold = HenrySolubilityPoint::at_temperature(species, Temperature::new(288.15)).unwrap();
        let warm = HenrySolubilityPoint::at_temperature(species, Temperature::new(333.15)).unwrap();
        assert!(
            cold.henry_solubility_concentration().value()
                > warm.henry_solubility_concentration().value(),
            "{species}: expected higher solubility in cold water than warm water"
        );
    }
}

#[test]
fn sander_2023_ambient_henry_constants_agree_within_stated_precision() {
    // Sander (2023) v5.0.0 HscpSI.f90 entries (2 significant digits for H_0 at
    // 298.15 K [mol m^-3 Pa^-1] and constant van't Hoff slope -d(ln H)/d(1/T) [K]):
    // - `ref_2105_*`: Sander ref 2105 IS Fernández-Prini, Alvarez & Harvey (2003),
    //   the same primary evaluation as IAPWS G7-04, so it is a same-source
    //   consistency check of our `H^{cp}` conversion and ambient slope.
    // - `indep_*`: independent literature cross-checks from Sander (2023):
    //   JPL-19 (ref 3500) for N2, O2, CO2 and Wilhelm et al. (1977, ref 190) for Ar.
    // (species, ref_2105_h0, ref_2105_dln, indep_ref_label, indep_h0, indep_dln)
    let sander_entries: &[(DissolvedGasSpecies, f64, f64, &str, f64, f64)] = &[
        (
            DissolvedGasSpecies::Nitrogen,
            6.5e-6,
            1200.0,
            "JPL-19 ref 3500",
            6.4e-6,
            1300.0,
        ),
        (
            DissolvedGasSpecies::Oxygen,
            1.3e-5,
            1400.0,
            "JPL-19 ref 3500",
            1.3e-5,
            1500.0,
        ),
        (
            DissolvedGasSpecies::Argon,
            1.4e-5,
            1400.0,
            "Wilhelm 1977 ref 190",
            1.4e-5,
            1500.0,
        ),
        (
            DissolvedGasSpecies::CarbonDioxide,
            3.3e-4,
            2300.0,
            "JPL-19 ref 3500",
            3.4e-4,
            2300.0,
        ),
    ];

    for &(species, h0_2105, dln_2105, indep_label, h0_indep, dln_indep) in sander_entries {
        let comp = species.formula();
        for temp_k in [283.15_f64, 293.15, 298.15, 313.15] {
            let point =
                HenrySolubilityPoint::at_temperature(species, Temperature::new(temp_k)).unwrap();
            let computed = point.henry_solubility_concentration().value();
            let inv_delta = (1.0 / temp_k) - (1.0 / 298.15);
            let consistency_2105 = h0_2105 * det::exp(dln_2105 * inv_delta);
            let independent_ref = h0_indep * det::exp(dln_indep * inv_delta);
            let tol = if (temp_k - 298.15).abs() < 1e-9 {
                0.030
            } else {
                0.050
            };
            println!(
                "{{\"case\":\"sander_2023\",\"component\":\"{comp}\",\"temperature_k\":{temp_k:.2},\"computed_h_cp_mol_m3_pa\":{computed:.6e},\"consistency_ref_2105_h_cp_mol_m3_pa\":{consistency_2105:.6e},\"independent_ref\":\"{indep_label}\",\"textbook_h_cp_mol_m3_pa\":{independent_ref:.6e},\"source_location\":\"{SANDER_SOURCE_LOC}\"}}"
            );
            close_rel(
                computed,
                consistency_2105,
                tol,
                &format!(
                    "{comp}@{temp_k}K consistency check vs Sander ref 2105 (Fernandez-Prini 2003)"
                ),
            );
            close_rel(
                computed,
                independent_ref,
                tol,
                &format!("{comp}@{temp_k}K independent cross-check vs Sander {indep_label}"),
            );
        }
    }
}

#[test]
fn dissolved_content_from_partial_pressure_at_absolute_total_pressure() {
    let air_dry = dry_air_fixture();
    let volume = Volume::new(1.5);

    for temp_k in [288.15_f64, 333.15] {
        for p_abs_pa in [101_325.0_f64, 400_000.0] {
            for basis in [
                GasHeadspaceBasis::TotalGasMoleFraction,
                GasHeadspaceBasis::WaterSaturatedDryGasMoleFraction,
            ] {
                let mix = dissolved_gas_mixture_at_total_pressure(
                    Temperature::new(temp_k),
                    Pressure::new(p_abs_pa),
                    &air_dry,
                    basis,
                    volume,
                )
                .unwrap();

                let mut sum_mol = 0.0;
                for (comp_spec, state) in air_dry.iter().zip(&mix.components) {
                    let point = HenrySolubilityPoint::at_temperature(
                        comp_spec.species,
                        Temperature::new(temp_k),
                    )
                    .unwrap();
                    let expected_partial = match basis {
                        GasHeadspaceBasis::TotalGasMoleFraction => {
                            comp_spec.mole_fraction.value() * p_abs_pa
                        }
                        GasHeadspaceBasis::WaterSaturatedDryGasMoleFraction => {
                            comp_spec.mole_fraction.value()
                                * (p_abs_pa - point.water_vapor_pressure().value())
                        }
                    };
                    let comp = comp_spec.species.formula();
                    let expected_c =
                        point.henry_solubility_concentration().value() * expected_partial;
                    let expected_n = expected_c * volume.value();
                    let expected_b = point.henry_solubility_molality().value() * expected_partial;
                    let actual_p = state.partial_pressure.value();
                    let actual_n = state.amount.value();
                    println!(
                        "{{\"case\":\"dissolved_content\",\"component\":\"{comp}\",\"temperature_k\":{temp_k:.2},\"absolute_pressure_pa\":{p_abs_pa:.2},\"partial_pressure_pa\":{actual_p:.4},\"dissolved_amount_mol\":{actual_n:.8e},\"source_location\":\"{IAPWS_SOURCE_LOC}\"}}"
                    );
                    close_rel(actual_p, expected_partial, 1e-12, "partial pressure");
                    close_rel(
                        state.concentration.value(),
                        expected_c,
                        1e-12,
                        "concentration",
                    );
                    close_rel(actual_n, expected_n, 1e-12, "dissolved amount");
                    close_rel(state.molality.value(), expected_b, 1e-12, "molality");
                    sum_mol += actual_n;
                }
                close_rel(
                    mix.total_amount.value(),
                    sum_mol,
                    1e-12,
                    "mixture total amount",
                );
                close_rel(
                    mix.total_concentration.value(),
                    sum_mol / volume.value(),
                    1e-12,
                    "mixture total concentration",
                );
            }
        }
    }

    // At exact saturation vapor pressure, water-saturated dry-gas partial
    // pressure and dissolved content vanish cleanly.
    let o2 =
        HenrySolubilityPoint::at_temperature(DissolvedGasSpecies::Oxygen, Temperature::new(333.15))
            .unwrap();
    let at_vapor = o2
        .equilibrium_dissolved_at_total_pressure(
            o2.water_vapor_pressure(),
            Dimensionless::new(0.209_46),
            GasHeadspaceBasis::WaterSaturatedDryGasMoleFraction,
            volume,
        )
        .unwrap();
    // Bit-exact +0.0 claims: P_abs == p1*(T) yields exact +0.0 dry partial
    // pressure (p1* - p1* = +0.0, y_i * +0.0 = +0.0), and the zero-pressure
    // branch in equilibrium_aqueous_amount_from_log_k returns literal 0.0.
    assert_eq!(
        at_vapor.partial_pressure.value().to_bits(),
        0.0_f64.to_bits()
    );
    assert_eq!(at_vapor.amount.value().to_bits(), 0.0_f64.to_bits());

    // Closed finite-headspace partition obeys exact component balance and
    // log-equilibrium identity on the shared partition law.
    let finite = o2
        .finite_headspace_equilibrium(Amount::new(0.05), Volume::new(1.0), Volume::new(0.5))
        .unwrap();
    assert!(finite.component_balance_residual.value().abs() <= 1e-14);
    assert!(finite.log_equilibrium_residual.unwrap().value().abs() <= 1e-12);
}

fn assert_pressure_drop_scenario(
    air_dry: &[GasComponentFraction],
    temp_k: f64,
    p_init: f64,
    p_final: f64,
    basis: GasHeadspaceBasis,
    volume: Volume,
) {
    let mix_release = dissolved_gas_mixture_release_on_pressure_drop(
        Temperature::new(temp_k),
        Pressure::new(p_init),
        Pressure::new(p_final),
        air_dry,
        basis,
        volume,
    )
    .unwrap();

    let mut expected_total_release = 0.0;
    for (spec, comp_rel) in air_dry.iter().zip(&mix_release.components) {
        let point =
            HenrySolubilityPoint::at_temperature(spec.species, Temperature::new(temp_k)).unwrap();
        let state_init = point
            .equilibrium_dissolved_at_total_pressure(
                Pressure::new(p_init),
                spec.mole_fraction,
                basis,
                volume,
            )
            .unwrap();
        let state_final = point
            .equilibrium_dissolved_at_total_pressure(
                Pressure::new(p_final),
                spec.mole_fraction,
                basis,
                volume,
            )
            .unwrap();
        let diff_amount = state_init.amount - state_final.amount;
        let diff_conc = state_init.concentration - state_final.concentration;
        let diff_molality = state_init.molality - state_final.molality;
        let comp = spec.species.formula();
        let p_part_init = state_init.partial_pressure.value();
        let p_part_final = state_final.partial_pressure.value();
        let released = comp_rel.released_amount.value();
        let expected_rel = diff_amount.value();
        println!(
            "{{\"case\":\"pressure_drop_release\",\"component\":\"{comp}\",\"temperature_k\":{temp_k:.2},\"initial_absolute_pressure_pa\":{p_init:.2},\"final_absolute_pressure_pa\":{p_final:.2},\"initial_partial_pressure_pa\":{p_part_init:.4},\"final_partial_pressure_pa\":{p_part_final:.4},\"released_amount_mol\":{released:.8e},\"expected_diff_mol\":{expected_rel:.8e},\"source_location\":\"{IAPWS_SOURCE_LOC}\"}}"
        );
        assert!(released > 0.0);
        close_rel(released, expected_rel, 1e-12, "released amount == diff");
        close_rel(
            comp_rel.released_concentration.value(),
            diff_conc.value(),
            1e-12,
            "released concentration == diff",
        );
        close_rel(
            comp_rel.released_molality.value(),
            diff_molality.value(),
            1e-12,
            "released molality == diff",
        );
        expected_total_release += expected_rel;
    }
    close_rel(
        mix_release.total_released_amount.value(),
        expected_total_release,
        1e-12,
        "mixture total released amount",
    );

    let zero_drop = dissolved_gas_mixture_release_on_pressure_drop(
        Temperature::new(temp_k),
        Pressure::new(p_final),
        Pressure::new(p_final),
        air_dry,
        basis,
        volume,
    )
    .unwrap();
    // Bit-exact +0.0 claim: identical initial/final pressures evaluate identical
    // component amounts so each (n - n) = +0.0 and their deterministic sum is +0.0.
    assert_eq!(
        zero_drop.total_released_amount.value().to_bits(),
        0.0_f64.to_bits()
    );
}

#[test]
fn pressure_drop_release_equals_equilibrium_solubility_difference() {
    let air_dry = dry_air_fixture();
    let volume = Volume::new(1.0);
    let scenarios = [
        (
            288.15_f64,
            400_000.0_f64,
            120_000.0_f64,
            GasHeadspaceBasis::WaterSaturatedDryGasMoleFraction,
        ),
        (
            333.15_f64,
            350_000.0_f64,
            101_325.0_f64,
            GasHeadspaceBasis::WaterSaturatedDryGasMoleFraction,
        ),
        (
            298.15_f64,
            500_000.0_f64,
            150_000.0_f64,
            GasHeadspaceBasis::TotalGasMoleFraction,
        ),
    ];
    for (temp_k, p_init, p_final, basis) in scenarios {
        assert_pressure_drop_scenario(&air_dry, temp_k, p_init, p_final, basis, volume);
    }
}

#[test]
fn temperature_outside_tabulated_range_refused_as_outside_validity() {
    for species in DissolvedGasSpecies::ALL {
        let (t_min, t_max) = species.temperature_bounds();
        // Inclusive endpoints must be admitted.
        assert!(HenrySolubilityPoint::at_temperature(species, t_min).is_ok());
        assert!(HenrySolubilityPoint::at_temperature(species, t_max).is_ok());

        // Outside low/high bounds and non-finite queries must refuse with `outside_validity`.
        let out_of_range = [
            t_min.value() - 0.01,
            t_max.value() + 0.01,
            273.15,
            647.096,
            0.0,
            -10.0,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ];
        for bad_t in out_of_range {
            let err = HenrySolubilityPoint::at_temperature(species, Temperature::new(bad_t))
                .expect_err("out-of-range temperature must be refused");
            assert_eq!(err.code(), OUTSIDE_VALIDITY_CODE);
            assert!(
                err.to_string().contains(OUTSIDE_VALIDITY_CODE),
                "display must surface outside_validity: {err}"
            );
            match err {
                GasLiquidError::OutsideValidity {
                    code,
                    axis,
                    min,
                    max,
                    ..
                } => {
                    assert_eq!(code, OUTSIDE_VALIDITY_CODE);
                    assert_eq!(axis, "temperature");
                    assert!((min - t_min.value()).abs() < 1e-12);
                    assert!((max - t_max.value()).abs() < 1e-12);
                }
                other => panic!("expected OutsideValidity, got {other:?}"),
            }
        }
        let comp = species.formula();
        let lo = t_min.value();
        let hi = t_max.value();
        println!(
            "{{\"case\":\"outside_validity\",\"component\":\"{comp}\",\"valid_min_k\":{lo:.2},\"valid_max_k\":{hi:.2},\"refusal_code\":\"{OUTSIDE_VALIDITY_CODE}\",\"source_location\":\"{IAPWS_SOURCE_LOC}\"}}"
        );
    }

    // Mixture queries refuse with `outside_validity` if ANY component is outside
    // its Table 2 temperature bounds (e.g., N2 below 278.12 K at 276 K, or Ar
    // above 568.36 K at 580 K).
    let air = [
        GasComponentFraction {
            species: DissolvedGasSpecies::Nitrogen,
            mole_fraction: Dimensionless::new(0.78),
        },
        GasComponentFraction {
            species: DissolvedGasSpecies::Argon,
            mole_fraction: Dimensionless::new(0.01),
        },
    ];
    for bad_mix_t in [276.0_f64, 580.0] {
        let err_state = dissolved_gas_mixture_at_total_pressure(
            Temperature::new(bad_mix_t),
            Pressure::new(200_000.0),
            &air,
            GasHeadspaceBasis::TotalGasMoleFraction,
            Volume::new(1.0),
        )
        .expect_err("mixture out-of-range component must refuse");
        assert_eq!(err_state.code(), OUTSIDE_VALIDITY_CODE);

        let err_rel = dissolved_gas_mixture_release_on_pressure_drop(
            Temperature::new(bad_mix_t),
            Pressure::new(300_000.0),
            Pressure::new(150_000.0),
            &air,
            GasHeadspaceBasis::TotalGasMoleFraction,
            Volume::new(1.0),
        )
        .expect_err("mixture release out-of-range component must refuse");
        assert_eq!(err_rel.code(), OUTSIDE_VALIDITY_CODE);
    }
}

#[test]
fn fs_qty_dimensional_consistency_for_henry_partial_pressure_and_dissolved_amount() {
    // Verify SI dimension vectors [M, KG, S, K, A, MOL] at both compile time
    // and runtime.
    assert_eq!(HenryVolatilityConstant::DIMS, Dims([-1, 1, -2, 0, 0, 0]));
    assert_eq!(
        HenrySolubilityConcentration::DIMS,
        Dims([-2, -1, 2, 0, 0, 1])
    );
    assert_eq!(Molality::DIMS, Dims([0, -1, 0, 0, 0, 1]));
    assert_eq!(HenrySolubilityMolality::DIMS, Dims([1, -2, 2, 0, 0, 1]));

    let point =
        HenrySolubilityPoint::at_temperature(DissolvedGasSpecies::Oxygen, Temperature::new(298.15))
            .unwrap();
    let rho_l: Density = point.water_liquid_density();
    let k_h: HenryVolatilityConstant = point.henry_volatility();
    let h_cp: HenrySolubilityConcentration = point.henry_solubility_concentration();
    let h_bp: HenrySolubilityMolality = point.henry_solubility_molality();

    let c_solvent: AmountConcentration = rho_l / WATER_MOLAR_MASS_IAPWS95;
    let h_cp_from_kh: HenrySolubilityConcentration = c_solvent / k_h;
    let h_bp_from_kh: HenrySolubilityMolality =
        Dimensionless::new(1.0) / (WATER_MOLAR_MASS_IAPWS95 * k_h);
    let h_cp_from_bp: HenrySolubilityConcentration = h_bp_from_kh * rho_l;

    close_rel(
        h_cp.value(),
        h_cp_from_kh.value(),
        1e-12,
        "Hcp = (rho/M)/kH",
    );
    close_rel(h_bp.value(), h_bp_from_kh.value(), 1e-12, "Hbp = 1/(M*kH)");
    close_rel(h_cp.value(), h_cp_from_bp.value(), 1e-12, "Hcp = Hbp*rho");

    let p_abs = Pressure::new(250_000.0);
    let y = Dimensionless::new(0.209_46);
    let vol = Volume::new(0.4);
    let p_partial: Pressure = y * p_abs;
    let c_aq: AmountConcentration = h_cp * p_partial;
    let n_from_vol: Amount = c_aq * vol;
    let b_aq: Molality = h_bp * p_partial;
    let m_solvent: Mass = rho_l * vol;
    let n_from_mass: Amount = b_aq * m_solvent;

    let state = point
        .equilibrium_dissolved_at_total_pressure(
            p_abs,
            y,
            GasHeadspaceBasis::TotalGasMoleFraction,
            vol,
        )
        .unwrap();
    close_rel(
        state.partial_pressure.value(),
        p_partial.value(),
        1e-12,
        "typed p_partial",
    );
    close_rel(
        state.concentration.value(),
        c_aq.value(),
        1e-12,
        "typed c_aq",
    );
    close_rel(state.molality.value(), b_aq.value(), 1e-12, "typed b_aq");
    close_rel(
        state.amount.value(),
        n_from_vol.value(),
        1e-12,
        "typed n from volume",
    );
    close_rel(
        state.amount.value(),
        n_from_mass.value(),
        1e-12,
        "typed n from mass",
    );
}

fn assert_invalid_inputs_refuse(o2_298: &HenrySolubilityPoint) {
    for bad_y in [-0.01, 1.01, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            o2_298.partial_pressure(
                Pressure::new(101_325.0),
                Dimensionless::new(bad_y),
                GasHeadspaceBasis::TotalGasMoleFraction,
            ),
            Err(GasLiquidError::Invalid(_))
        ));
    }
    for bad_v in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            o2_298.equilibrium_dissolved(Pressure::new(20_000.0), Volume::new(bad_v)),
            Err(GasLiquidError::Invalid(_))
        ));
    }
    for bad_p in [-1.0, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            o2_298.partial_pressure(
                Pressure::new(bad_p),
                Dimensionless::new(0.21),
                GasHeadspaceBasis::TotalGasMoleFraction,
            ),
            Err(GasLiquidError::Invalid(_))
        ));
    }
    let bad_mixtures: &[&[GasComponentFraction]] = &[
        &[],
        &[
            GasComponentFraction {
                species: DissolvedGasSpecies::Nitrogen,
                mole_fraction: Dimensionless::new(0.4),
            },
            GasComponentFraction {
                species: DissolvedGasSpecies::Nitrogen,
                mole_fraction: Dimensionless::new(0.4),
            },
        ],
        &[
            GasComponentFraction {
                species: DissolvedGasSpecies::Nitrogen,
                mole_fraction: Dimensionless::new(0.8),
            },
            GasComponentFraction {
                species: DissolvedGasSpecies::Oxygen,
                mole_fraction: Dimensionless::new(0.3),
            },
        ],
    ];
    for mixture in bad_mixtures {
        assert!(matches!(
            dissolved_gas_mixture_at_total_pressure(
                Temperature::new(298.15),
                Pressure::new(101_325.0),
                mixture,
                GasHeadspaceBasis::TotalGasMoleFraction,
                Volume::new(1.0),
            ),
            Err(GasLiquidError::Invalid(_))
        ));
    }
}

#[test]
fn planted_negative_controls_fail_on_wrong_species_wrong_temp_or_bad_pressure() {
    // Negative control 1: substituting N2 against O2's Table 6 check value at
    // 300 K fails the 6e-5 precision gate by > 10,000x.
    let n2_300 = HenrySolubilityPoint::at_temperature(
        DissolvedGasSpecies::Nitrogen,
        Temperature::new(300.0),
    )
    .unwrap();
    let o2_table6_300 = 1.5024_f64;
    assert!(
        (n2_300.ln_kh_over_1gpa().value() - o2_table6_300).abs() > 0.6,
        "planted wrong-species oracle must fail cleanly"
    );

    // Negative control 2: substituting CO2 at 400 K against its 300 K oracle
    // fails the 6e-5 precision gate by > 20,000x.
    let co2_400 = HenrySolubilityPoint::at_temperature(
        DissolvedGasSpecies::CarbonDioxide,
        Temperature::new(400.0),
    )
    .unwrap();
    let co2_table6_300 = -1.7508_f64;
    assert!(
        (co2_400.ln_kh_over_1gpa().value() - co2_table6_300).abs() > 1.0,
        "planted wrong-temperature oracle must fail cleanly"
    );

    // Negative control 3: pressure rise (final > initial) refuses as Invalid.
    let o2_298 =
        HenrySolubilityPoint::at_temperature(DissolvedGasSpecies::Oxygen, Temperature::new(298.15))
            .unwrap();
    assert!(matches!(
        o2_298.equilibrium_release_on_pressure_drop(
            Pressure::new(120_000.0),
            Pressure::new(400_000.0),
            Dimensionless::new(0.21),
            GasHeadspaceBasis::TotalGasMoleFraction,
            Volume::new(1.0),
        ),
        Err(GasLiquidError::Invalid(_))
    ));

    // Negative control 4: absolute total pressure below water vapor pressure
    // refuses in WaterSaturatedDryGasMoleFraction mode.
    let below_vapor = Pressure::new(0.5 * o2_298.water_vapor_pressure().value());
    assert!(matches!(
        o2_298.equilibrium_dissolved_at_total_pressure(
            below_vapor,
            Dimensionless::new(0.21),
            GasHeadspaceBasis::WaterSaturatedDryGasMoleFraction,
            Volume::new(1.0),
        ),
        Err(GasLiquidError::Invalid(_))
    ));

    // Negative control 5: invalid mole fractions, non-positive solvent volumes,
    // negative/non-finite pressures, empty/duplicate/over-unity mixtures refuse.
    assert_invalid_inputs_refuse(&o2_298);
}
