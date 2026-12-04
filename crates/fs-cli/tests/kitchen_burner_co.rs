//! Rich-flame carbon monoxide of each gas hob burner (bead `frankensim-jm0o9.2.11`).
//!
//! A range burner premixes only part of its air (the primary air) and finishes burning on air the
//! flame draws in around it. The day model's exhaust comes from the equilibrium flame at the
//! burner's overall equivalence ratio, which is lean. This test runs `fs-gas`'s finite-rate
//! GRI-Mech 3.0 audit (53 species, 325 reactions, constant pressure) once per burner head and fuel
//! at the inner cone's ratio, the overall ratio over the primary-air fraction, from a 1550 K
//! kernel for 6 ms, as `fs-gas`'s own audit tests do. It prints the inner cone's CO beside the
//! exhaust's, for a later hood or room carbon monoxide model. The audit is too heavy for the
//! browser build, so it lives here, outside the files the browser module includes.
//!
//! What it holds: each audit conserves the elements and ignites, and an inner cone richer than
//! stoichiometric makes more CO per CO2 than the burner's lean exhaust.

use std::time::Instant;

use fs_cli::kitchen_appliance::{
    BTU_J, BurnerFuel, BurnerStyle, GasHob, HobBurner, INCH_M, f_to_k,
};
use fs_gas::burner::{SEA_LEVEL_PRESSURE_PA, SLOT_CO, SLOT_CO2, run_gri30_kinetics_audit};

#[test]
fn rich_inner_cones_make_more_co_than_the_lean_exhaust() {
    let input_hhv_w = 28_000.0 * BTU_J / 3_600.0;
    let p = SEA_LEVEL_PRESSURE_PA;
    for style in [
        BurnerStyle::OpenTop,
        BurnerStyle::Sealed,
        BurnerStyle::Infrared,
    ] {
        for fuel in [BurnerFuel::Methane, BurnerFuel::Propane] {
            let burner = HobBurner { style, fuel };
            let hob =
                GasHob::new(burner, 13.0 * INCH_M, input_hhv_w, f_to_k(70.0), p).expect("burner");
            let op = hob
                .operating_point(f_to_k(70.0), 1.0, p)
                .expect("operating point");
            let y = op.exhaust_mass_fractions;
            let exhaust_co_per_co2 = (y[SLOT_CO] / 28.010) / (y[SLOT_CO2] / 44.009);
            let phi_cone = hob.cfg.design_equivalence_ratio / hob.cfg.primary_air_fraction;
            let started = Instant::now();
            let audit = run_gri30_kinetics_audit(fuel, phi_cone, p, 1_550.0, 0.006, || false)
                .unwrap_or_else(|e| panic!("{}: GRI-Mech 3.0 audit: {e:?}", burner.describe()));
            println!(
                "case=burner-inner-cone burner={:?} phi_overall={:.3} primary_air={:.2} \
                 phi_cone={phi_cone:.3} cone_co_ppm={:.0} cone_co_per_co2={:.4} \
                 exhaust_co_ppm={:.1} exhaust_co_per_co2={exhaust_co_per_co2:.6} \
                 cone_final_k={:.0} ignited={} element_residual={:.2e} steps={} wall_ms={}",
                burner.describe(),
                hob.cfg.design_equivalence_ratio,
                hob.cfg.primary_air_fraction,
                audit.co_mole_fraction * 1.0e6,
                audit.co_to_co2_ratio,
                op.y_co_exhaust * 1.0e6,
                audit.final_temp_k,
                audit.ignited,
                audit.max_relative_element_residual,
                audit.accepted_steps,
                started.elapsed().as_millis()
            );
            assert!(
                audit.ignited,
                "{}: the cone did not ignite",
                burner.describe()
            );
            assert!(
                audit.max_relative_element_residual < 1.0e-8,
                "{}: elements {:.2e}",
                burner.describe(),
                audit.max_relative_element_residual
            );
            if phi_cone > 1.0 {
                assert!(
                    audit.co_to_co2_ratio > exhaust_co_per_co2,
                    "{}: a rich cone (phi {phi_cone:.2}) at CO/CO2 {} under the lean exhaust's {}",
                    burner.describe(),
                    audit.co_to_co2_ratio,
                    exhaust_co_per_co2
                );
            }
        }
    }
}
