//! Phase E5 canonical contribution gate for `frankensim-ext-gas-entropy-lane-60np`
//! (`e5.entropy_invariant_domain`):
//! 1. Source-derived variable-caloric NASA-9 entropy-conservative flux
//!    (`MixtureGas::entropy_conservative_flux`), entropy-stable dissipative flux
//!    (`MixtureGas::entropy_stable_flux`), and area-varying quasi-1-D entropy-conservative
//!    flux pair (`MixtureGas::quasi_1d_entropy_conservative_flux`) verified on pinned
//!    Cantera 3.2.0 `h2o2.yaml` mixtures.
//! 2. Fully discrete per-step entropy ledger (`MixtureEuler1d::step_entropy_consistent`
//!    and `step_entropy_consistent_with_exterior_states`) across shock tubes with
//!    nonnegative entropy generation, exact species continuity, and comparison against
//!    the baseline HLLC engineering lane (`Reconstruction::Muscl`).
//! 3. Reacting entropy-audited transport (`ReactingEuler1d::step_entropy_consistent`)
//!    coupling Cantera `cantera_h2o2` finite-rate kinetics with source-conjugate advection.
//! 4. Invariant-domain, MUSCL-forbid, one-sided-zero-species, and cancellation hostile refusals
//!    (conditional discrete stability honesty — never claiming EOS/combustion validation).

use fs_gas::chemistry::{IsochoricKineticsMethod, IsochoricKineticsSolve};
use fs_gas::multicomponent::reactive::{ReactingEuler1d, ReactiveStepControl};
use fs_gas::multicomponent::{
    Boundaries, Boundary, CaloricDomain, Error as FlowError, MixtureEntropyControl, MixtureEuler1d,
    MixtureGas, Reconstruction, StepControl,
};
use fs_qty::{Length, Temperature, Time};
use fs_thermochem::kinetics::hydrogen::{HydrogenCalorics, cantera_h2o2};

fn cantera_mixture_gas() -> (fs_thermochem::kinetics::IdealGasKineticsV1, MixtureGas) {
    let mech = cantera_h2o2(HydrogenCalorics::ContinuousAt300K).unwrap();
    let gas = MixtureGas::new(
        mech.thermodynamics().clone(),
        CaloricDomain::new(Temperature::new(300.0), Temperature::new(3_500.0)),
        || false,
    )
    .unwrap();
    (mech, gas)
}

fn positive_h2o2_densities(
    mech: &fs_thermochem::kinetics::IdealGasKineticsV1,
    scale: f64,
    h2_frac: f64,
) -> Vec<f64> {
    mech.thermodynamics()
        .models()
        .iter()
        .map(|m| match m.species().as_str() {
            "H2" => scale * h2_frac,
            "O2" => scale * 0.25,
            "H2O" => scale * 0.15,
            "N2" => scale * (0.60 - h2_frac).max(0.10),
            _ => scale * 1.0e-5, // strictly positive common support across every face (no one-sided zeros)
        })
        .collect()
}

#[test]
fn g0_source_derived_nasa9_entropy_conservative_stable_and_quasi1d_flux_identities() {
    let (mech, gas) = cantera_mixture_gas();
    let m = gas.species_count() + 2;

    // Strong jump in BOTH temperature (~1250 K vs ~745 K) AND composition across variable-Cp NASA-9 gas:
    let rho_l = positive_h2o2_densities(&mech, 0.45, 0.04);
    let rho_r = positive_h2o2_densities(&mech, 0.25, 0.02);
    let q_l = gas.conserved(&rho_l, 45.0, 260_000.0).unwrap();
    let q_r = gas.conserved(&rho_r, -25.0, 75_000.0).unwrap();

    // 1. Source-derived entropy-conservative flux satisfies exact Tadmor/Gouasmi identity
    //    Delta(psi) - Delta(v) . F_ec == 0 to floating-point roundoff on variable Cp(T)!
    let mut f_ec = vec![0.0_f64; m];
    let ec_rep = gas
        .entropy_conservative_flux(q_l.as_cell(), q_r.as_cell(), &mut f_ec, || false)
        .unwrap();
    assert_eq!(ec_rep.dissipation_entropy_w_m2_k, 0.0);
    assert!(
        ec_rep.entropy_conservative_residual_w_m2_k.abs() < 1.0e-9,
        "NASA-9 EC flux residual too large: {:e}",
        ec_rep.entropy_conservative_residual_w_m2_k
    );
    assert!(ec_rep.signal_speed > 300.0);

    // 2. Entropy-stable flux adds nonnegative acoustic dissipation alpha * Delta(v).Delta(q) / 2 > 0!
    let mut f_es = vec![0.0_f64; m];
    let es_rep = gas
        .entropy_stable_flux(q_l.as_cell(), q_r.as_cell(), &mut f_es, || false)
        .unwrap();
    assert!(
        es_rep.dissipation_entropy_w_m2_k > 0.0 && es_rep.entropy_production_w_m2_k > 0.0,
        "entropy-stable flux across jump must have positive dissipation: diss={:e}, prod={:e}",
        es_rep.dissipation_entropy_w_m2_k,
        es_rep.entropy_production_w_m2_k
    );
    // Consistency on identical left == right state: zero dissipation and zero residual!
    let mut f_same = vec![0.0_f64; m];
    let same_rep = gas
        .entropy_stable_flux(q_l.as_cell(), q_l.as_cell(), &mut f_same, || false)
        .unwrap();
    assert!(same_rep.dissipation_entropy_w_m2_k.abs() < 1.0e-14);
    assert!(same_rep.entropy_conservative_residual_w_m2_k.abs() < 1.0e-12);

    // 3. Quasi-1-D variable-area entropy-conservative volume pair across 2:1 area jump:
    let mut f_left = vec![0.0_f64; m];
    let mut f_right = vec![0.0_f64; m];
    let q1d = gas
        .quasi_1d_entropy_conservative_flux(
            q_l.as_cell(),
            q_r.as_cell(),
            [0.02, 0.01],
            &mut f_left,
            &mut f_right,
            || false,
        )
        .unwrap();
    assert!(
        q1d.entropy_conservative_residual_w_k.abs() < 1.0e-10,
        "quasi-1D EC flux residual too large: {:e}",
        q1d.entropy_conservative_residual_w_k
    );

    // 4. Hostile refusal: one-sided zero species MUST refuse without trace seeding!
    let mut rho_zero_side = rho_r.clone();
    rho_zero_side[0] = 0.0; // AR present on left, zero on right!
    let q_zero = gas.conserved(&rho_zero_side, 0.0, 100_000.0).unwrap();
    assert!(matches!(
        gas.entropy_conservative_flux(q_l.as_cell(), q_zero.as_cell(), &mut f_ec, || false),
        Err(FlowError::Invalid(_))
    ));
}

#[test]
fn g1_fully_discrete_shock_battery_exterior_supply_and_reacting_entropy_ledger() {
    let (mech, gas) = cantera_mixture_gas();
    let rho_l = positive_h2o2_densities(&mech, 0.45, 0.04);
    let rho_r = positive_h2o2_densities(&mech, 0.20, 0.02);

    // 1. Closed reflecting shock tube under step_entropy_consistent:
    //    Per-step entropy change MUST be nonnegative on every accepted step, with exact species balance!
    let n = 32usize;
    let states: Vec<_> = (0..n)
        .map(|i| {
            if i < n / 2 {
                gas.conserved(&rho_l, 0.0, 280_000.0).unwrap()
            } else {
                gas.conserved(&rho_r, 0.0, 75_000.0).unwrap()
            }
        })
        .collect();
    let mut es_flow = MixtureEuler1d::new(
        gas.clone(),
        Length::new(1.0 / (n as f64)),
        0.01,
        states.clone(),
        Boundaries::Ends {
            left: Boundary::Reflecting,
            right: Boundary::Reflecting,
        },
        || false,
    )
    .unwrap();
    let mut hllc_flow = MixtureEuler1d::new(
        gas.clone(),
        Length::new(1.0 / (n as f64)),
        0.01,
        states,
        Boundaries::Ends {
            left: Boundary::Reflecting,
            right: Boundary::Reflecting,
        },
        || false,
    )
    .unwrap();

    let ctrl_es = StepControl {
        cfl: 0.35,
        reconstruction: Reconstruction::FirstOrder,
        maximum_halvings: 16,
    };
    let ent_ctrl = MixtureEntropyControl::default();
    let mut total_ds = 0.0_f64;
    let mut min_step_ds = f64::INFINITY;
    let mut max_sp_res = 0.0_f64;
    for _ in 0..15 {
        let (rep, ent) = es_flow
            .step_entropy_consistent(Time::new(1.0e-4), ctrl_es, ent_ctrl, || false)
            .unwrap();
        assert!(rep.conservation_residual.mass().abs() < 1.0e-13);
        assert!(rep.conservation_residual.energy.abs() < 1.0e-8);
        assert!(ent.entropy_change_j_k >= -ent_ctrl.absolute_tolerance_j_k);
        total_ds += ent.entropy_change_j_k;
        min_step_ds = min_step_ds.min(ent.minimum_step_entropy_change_j_k);
        max_sp_res = max_sp_res.max(ent.maximum_relative_species_residual);
    }
    assert!(total_ds > 0.0, "shock propagation must strictly generate entropy, got {total_ds:e}");
    assert!(min_step_ds >= -ent_ctrl.absolute_tolerance_j_k);
    assert!(max_sp_res < 1.0e-11);

    // Baseline HLLC comparison over the exact same physical elapsed time:
    let t_target = es_flow.time().value();
    while hllc_flow.time().value() < t_target - 1.0e-15 {
        hllc_flow
            .step(
                Time::new(t_target - hllc_flow.time().value()),
                StepControl::default(),
                || false,
            )
            .unwrap();
    }
    assert!((es_flow.totals().mass() - hllc_flow.totals().mass()).abs() < 1.0e-13);
    let e_es = es_flow.totals().absolute_energy(&gas).unwrap();
    let e_hllc = hllc_flow.totals().absolute_energy(&gas).unwrap();
    assert!((e_es - e_hllc).abs() / e_es.abs().max(1.0) < 1.0e-12);

    // 2. Open boundary entropy ledger with prescribed exterior state:
    let q_ext = gas.conserved(&rho_r, 0.0, 80_000.0).unwrap();
    let mut open_flow = MixtureEuler1d::new(
        gas.clone(),
        Length::new(0.05),
        0.01,
        vec![gas.conserved(&rho_l, 0.0, 160_000.0).unwrap(); 10],
        Boundaries::Ends {
            left: Boundary::Reflecting,
            right: Boundary::Transmissive,
        },
        || false,
    )
    .unwrap();
    let (_, ext_ent) = open_flow
        .step_entropy_consistent_with_exterior_states(
            Time::new(5.0e-5),
            ctrl_es,
            ent_ctrl,
            [None, Some(q_ext.as_cell())],
            || false,
        )
        .unwrap();
    assert!(ext_ent.entropy_generation_j_k >= -ent_ctrl.absolute_tolerance_j_k);
    assert!(ext_ent.boundary_entropy_input_j_k[1].is_finite());

    // 3. Reacting entropy-audited flow (Cantera h2o2 finite-rate kinetics + source-conjugate advection):
    let rho_hot_l = positive_h2o2_densities(&mech, 0.30, 0.05);
    let rho_hot_r = positive_h2o2_densities(&mech, 0.22, 0.03);
    let r_states: Vec<_> = (0..8)
        .map(|i| {
            if i < 4 {
                gas.conserved(&rho_hot_l, 0.0, 140_000.0).unwrap()
            } else {
                gas.conserved(&rho_hot_r, 0.0, 100_000.0).unwrap()
            }
        })
        .collect();
    let r_flow = MixtureEuler1d::new(
        gas,
        Length::new(0.025),
        0.01,
        r_states,
        Boundaries::Ends {
            left: Boundary::Reflecting,
            right: Boundary::Reflecting,
        },
        || false,
    )
    .unwrap();
    let chem_ctrl = IsochoricKineticsSolve {
        method: IsochoricKineticsMethod::Sdirk2,
        minimum_temperature_k: 300.0,
        maximum_temperature_k: 3_500.0,
        energy_tolerance_j: 1.0e-7,
        relative_tolerance: 1.0e-4,
        absolute_amount_tolerance_mol: 1.0e-14,
        initial_step_s: 1.0e-7,
        maximum_step_s: 1.0e-5,
        maximum_steps: 20_000,
        ..IsochoricKineticsSolve::default()
    };
    let mut reacting = ReactingEuler1d::new(r_flow, mech, chem_ctrl, || false).unwrap();
    let r_ctrl = ReactiveStepControl {
        transport: ctrl_es,
        maximum_coupling_retries: 8,
    };
    let r_step = reacting
        .step_entropy_consistent(Time::new(1.0e-5), r_ctrl, ent_ctrl, || false)
        .unwrap();
    assert!(r_step.coupled.mass_residual_kg.abs() < 1.0e-13);
    assert!(r_step.coupled.absolute_energy_residual_j.abs() < 1.0e-6);
    assert!(r_step.entropy.entropy_change_j_k > 0.0);
    assert!(r_step.transport_entropy.entropy_change_j_k >= -ent_ctrl.absolute_tolerance_j_k);
}

#[test]
fn e5_entropy_invariant_domain_end_to_end_gate() {
    let (mech, gas) = cantera_mixture_gas();
    let rho_l = positive_h2o2_densities(&mech, 0.45, 0.04);
    let rho_r = positive_h2o2_densities(&mech, 0.20, 0.02);

    let mut f_ec = vec![0.0_f64; gas.species_count() + 2];
    let q_l = gas.conserved(&rho_l, 20.0, 260_000.0).unwrap();
    let q_r = gas.conserved(&rho_r, -10.0, 80_000.0).unwrap();
    let ec_rep = gas
        .entropy_conservative_flux(q_l.as_cell(), q_r.as_cell(), &mut f_ec, || false)
        .unwrap();

    let run_shock = || {
        let states: Vec<_> = (0..24)
            .map(|i| {
                if i < 12 {
                    gas.conserved(&rho_l, 0.0, 260_000.0).unwrap()
                } else {
                    gas.conserved(&rho_r, 0.0, 80_000.0).unwrap()
                }
            })
            .collect();
        let mut flow = MixtureEuler1d::new(
            gas.clone(),
            Length::new(1.0 / 24.0),
            0.01,
            states,
            Boundaries::Ends {
                left: Boundary::Reflecting,
                right: Boundary::Reflecting,
            },
            || false,
        )
        .unwrap();
        let ctrl = StepControl {
            cfl: 0.35,
            reconstruction: Reconstruction::FirstOrder,
            maximum_halvings: 16,
        };
        let mut ds_tot = 0.0_f64;
        for _ in 0..8 {
            let (_, ent) = flow
                .step_entropy_consistent(
                    Time::new(1.0e-4),
                    ctrl,
                    MixtureEntropyControl::default(),
                    || false,
                )
                .unwrap();
            ds_tot += ent.entropy_change_j_k;
        }
        (ds_tot, flow.totals().energy)
    };
    let (ds1, e1) = run_shock();
    let (ds2, e2) = run_shock();
    let replay_exact = ds1.to_bits() == ds2.to_bits() && e1.to_bits() == e2.to_bits();
    assert!(replay_exact && ds1 > 0.0 && ec_rep.entropy_conservative_residual_w_m2_k.abs() < 1.0e-9);

    // 4/4 hostile twin refusals:
    // H1: MUSCL reconstruction refused on entropy-consistent lane!
    let mut host_flow = MixtureEuler1d::new(
        gas.clone(),
        Length::new(0.05),
        0.01,
        vec![q_l.clone(); 8],
        Boundaries::Periodic,
        || false,
    )
    .unwrap();
    let h1 = matches!(
        host_flow.step_entropy_consistent(
            Time::new(1.0e-5),
            StepControl { reconstruction: Reconstruction::Muscl, ..StepControl::default() },
            MixtureEntropyControl::default(),
            || false,
        ),
        Err(FlowError::EntropyDomain(_))
    );
    // H2: One-sided zero species refused on entropy-conservative flux without trace seeding!
    let mut rho_zero = rho_r.clone();
    rho_zero[0] = 0.0;
    let q_zero = gas.conserved(&rho_zero, 0.0, 90_000.0).unwrap();
    let h2 = matches!(
        gas.entropy_conservative_flux(q_l.as_cell(), q_zero.as_cell(), &mut f_ec, || false),
        Err(FlowError::Invalid(_))
    );
    // H3: Adversarial near-vacuum / out-of-domain state refused without silent clipping!
    let h3 = matches!(
        gas.conserved(&rho_l, 0.0, 1.0e-6),
        Err(FlowError::EnergyDomain | FlowError::Invalid(_))
    );
    // H4: Cooperative cancellation refused cleanly!
    let h4 = matches!(
        host_flow.step_entropy_consistent(
            Time::new(1.0e-5),
            StepControl { reconstruction: Reconstruction::FirstOrder, ..StepControl::default() },
            MixtureEntropyControl::default(),
            || true,
        ),
        Err(FlowError::Cancelled)
    );
    assert!(h1 && h2 && h3 && h4);

    println!(
        "E5_ENTROPY_DOMAIN_OK case=e5.entropy_invariant_domain seed=0 ec_res={:.3e} shock_ds_j_k={ds1:.5e} replay_exact={replay_exact} hostile_refused=4/4",
        ec_rep.entropy_conservative_residual_w_m2_k.abs()
    );
}
