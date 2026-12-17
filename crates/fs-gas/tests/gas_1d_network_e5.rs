//! Phase E5 canonical contribution gate for `frankensim-ext-gas-1d-network-vvnx`
//! (`e5.gas_1d`):
//! 1. Exact analytical Sod shock-tube Riemann solver oracle vs `Euler1d` MUSCL-HLLC
//!    engineering baseline (`Reconstruction::Muscl`), verifying strict grid-refinement
//!    L1 convergence across `80 -> 160 -> 320` cells (explicitly checking convergence,
//!    NOT asserting entropy monotonicity under mesh refinement).
//! 2. Galilean boost invariance (`u -> u + V_boost`) on periodic wave transport.
//! 3. Well-balanced variable-area `Mesh1d` converging-diverging nozzle (exact quiescent
//!    constant-pressure preservation) + `FrozenGas::nozzle_exit` subsonic & choked sonic
//!    isentropic discharge against closed-form ideal-gas critical pressure ratio.
//! 4. `GasNetwork1d` multi-branch + finite `Plenum` MoC junction conservation ledger
//!    (exact mass & energy conservation + opposite port exchanges) + `FrozenGas::end_wave`
//!    acoustic wave export + `MixtureEuler1d` multicomponent 1-D species transport.
//! 5. Bit-exact replay and 4/4 hostile twin refusals.

use std::collections::BTreeMap;

use fs_evidence::ValidityDomain;
use fs_gas::dynamics::network::{BranchEnd, GasNetwork1d, Plenum, PlenumConnection};
use fs_gas::dynamics::{
    Boundaries, Boundary, CaloricDomain, Error as FlowError, Euler1d, FrozenGas, Mesh1d,
    Reconstruction, StepControl,
};
use fs_gas::multicomponent::{MixtureEuler1d, MixtureGas};
use fs_matdb::{ConstitutiveModelCard, InitialStatePolicy, LawId, LawParameter, Provenance};
use fs_math::det;
use fs_qty::{Length, MolarMass, Pressure, Temperature, Time};
use fs_thermochem::kinetics::hydrogen::{HydrogenCalorics, cantera_h2o2};
use fs_thermochem::mixture::FrozenIdealGasMixtureModelV1;
use fs_thermochem::{
    Composition, CompositionBasis, ElementalReferenceIdV1, Nasa9RegionV1,
    Nasa9StandardStateModelV1, ReferenceEquationOfStateV1, SpeciesId, StandardStateConventionV1,
    StandardStatePhaseV1, UNIVERSAL_GAS_CONSTANT_J_PER_MOL_K as R_GAS,
    required_nasa9_parameter_dims,
};

/// Build an exact constant-`gamma = 1.4` (`Cp/R = 3.5`) NASA-9 diatomic gas (`N2` molar mass)
/// so `Euler1d` can be audited directly against the exact analytical Sod Riemann solution.
fn exact_gamma14_frozen_gas() -> FrozenGas {
    let a = [0.0, 0.0, 3.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let mut parameters = BTreeMap::new();
    for ((name, dims), value) in required_nasa9_parameter_dims().into_iter().take(9).zip(a) {
        parameters.insert(name.to_owned(), LawParameter { value, dims });
    }
    parameters.insert(
        "reference_pressure".into(),
        LawParameter {
            value: 101_325.0,
            dims: Pressure::DIMS,
        },
    );
    let card = ConstitutiveModelCard {
        law: LawId("nasa9-standard-state".into()),
        law_version: 1,
        parameters,
        state_schema_version: 0,
        initial_state: InitialStatePolicy::ZeroInternalState,
        validity: ValidityDomain::unconstrained().with("T", 100.0, 3_000.0),
        sources: Vec::new(),
        provenance: Provenance {
            source: "Exact calorically perfect diatomic gas Cp/R=3.5 (gamma=1.4) G1 Riemann oracle".into(),
            license: "Analytical ideal-gas identity".into(),
            artifact: None,
        },
    };
    let conv = StandardStateConventionV1::new(
        StandardStatePhaseV1::Gas,
        ReferenceEquationOfStateV1::IdealGas,
        Pressure::new(101_325.0),
        ElementalReferenceIdV1::new("exact-diatomic-g1-ref").unwrap(),
    )
    .unwrap();
    let sp = Nasa9StandardStateModelV1::new(
        SpeciesId::new("N2_ideal").unwrap(),
        MolarMass::new(0.028_013_4),
        conv,
        vec![Nasa9RegionV1::from_card(card).unwrap()],
    )
    .unwrap();
    let mix = FrozenIdealGasMixtureModelV1::new(
        vec![sp],
        Composition::new(CompositionBasis::MoleFraction, vec![1.0]).unwrap(),
    )
    .unwrap();
    FrozenGas::new(
        mix,
        CaloricDomain::new(Temperature::new(100.0), Temperature::new(3_000.0)),
        || false,
    )
    .unwrap()
}

/// Independent exact analytical 1-D Euler Riemann solver for constant-gamma ideal gas
/// (Toro, *Riemann Solvers and Numerical Methods for Fluid Dynamics*, Ch. 4),
/// returning `(rho, u, p)` at similarity coordinate `xi = (x - x0) / t`.
fn exact_sod_riemann_sample(
    rho_l: f64,
    u_l: f64,
    p_l: f64,
    rho_r: f64,
    u_r: f64,
    p_r: f64,
    gamma: f64,
    xi: f64,
) -> (f64, f64, f64) {
    let g1 = (gamma - 1.0) / (2.0 * gamma);
    let g2 = (gamma + 1.0) / (2.0 * gamma);
    let g4 = 2.0 / (gamma - 1.0);
    let g5 = 2.0 / (gamma + 1.0);
    let g6 = (gamma - 1.0) / (gamma + 1.0);
    let g7 = 0.5 * (gamma - 1.0);

    let a_l = det::sqrt(gamma * p_l / rho_l);
    let a_r = det::sqrt(gamma * p_r / rho_r);

    let f_and_df = |p: f64, rho_k: f64, p_k: f64, a_k: f64| -> (f64, f64) {
        if p <= p_k {
            let pr = p / p_k;
            let f = g4 * a_k * (det::pow(pr, g1) - 1.0);
            let df = (1.0 / (rho_k * a_k)) * det::pow(pr, -g2);
            (f, df)
        } else {
            let ak = g5 / rho_k;
            let bk = g6 * p_k;
            let qrt = det::sqrt(ak / (p + bk));
            let f = (p - p_k) * qrt;
            let df = (1.0 - 0.5 * (p - p_k) / (p + bk)) * qrt;
            (f, df)
        }
    };

    // Newton-Raphson for exact star pressure p_star:
    let mut p_star = 0.5 * (p_l + p_r);
    for _ in 0..40 {
        let (fl, dfl) = f_and_df(p_star, rho_l, p_l, a_l);
        let (fr, dfr) = f_and_df(p_star, rho_r, p_r, a_r);
        let res = fl + fr + (u_r - u_l);
        let dp = res / (dfl + dfr);
        p_star = (p_star - dp).max(1.0e-9);
        if dp.abs() <= 1.0e-13 * p_star {
            break;
        }
    }
    let (fl, _) = f_and_df(p_star, rho_l, p_l, a_l);
    let (fr, _) = f_and_df(p_star, rho_r, p_r, a_r);
    let u_star = 0.5 * (u_l + u_r) + 0.5 * (fr - fl);

    if xi <= u_star {
        // Left of contact discontinuity:
        if p_star <= p_l {
            // Left rarefaction wave:
            let s_hl = u_l - a_l;
            if xi <= s_hl {
                (rho_l, u_l, p_l)
            } else {
                let a_star_l = a_l * det::pow(p_star / p_l, g1);
                let s_tl = u_star - a_star_l;
                if xi > s_tl {
                    let rho_star_l = rho_l * det::pow(p_star / p_l, 1.0 / gamma);
                    (rho_star_l, u_star, p_star)
                } else {
                    let c = g5 * (a_l + g7 * (u_l - xi));
                    let u = g5 * (a_l + g7 * u_l + xi);
                    let rho = rho_l * det::pow(c / a_l, g4);
                    let p = p_l * det::pow(c / a_l, 1.0 / g1);
                    (rho, u, p)
                }
            }
        } else {
            let pml = p_star / p_l;
            let s_l = u_l - a_l * det::sqrt(g2 * pml + g1);
            if xi <= s_l {
                (rho_l, u_l, p_l)
            } else {
                let rho_star_l = rho_l * (pml + g6) / (pml * g6 + 1.0);
                (rho_star_l, u_star, p_star)
            }
        }
    } else {
        // Right of contact discontinuity:
        if p_star > p_r {
            let pmr = p_star / p_r;
            let s_r = u_r + a_r * det::sqrt(g2 * pmr + g1);
            if xi >= s_r {
                (rho_r, u_r, p_r)
            } else {
                let rho_star_r = rho_r * (pmr + g6) / (pmr * g6 + 1.0);
                (rho_star_r, u_star, p_star)
            }
        } else {
            let s_hr = u_r + a_r;
            if xi >= s_hr {
                (rho_r, u_r, p_r)
            } else {
                let a_star_r = a_r * det::pow(p_star / p_r, g1);
                let s_tr = u_star + a_star_r;
                if xi <= s_tr {
                    let rho_star_r = rho_r * det::pow(p_star / p_r, 1.0 / gamma);
                    (rho_star_r, u_star, p_star)
                } else {
                    let c = g5 * (a_r - g7 * (u_r - xi));
                    let u = g5 * (-a_r + g7 * u_r + xi);
                    let rho = rho_r * det::pow(c / a_r, g4);
                    let p = p_r * det::pow(c / a_r, 1.0 / g1);
                    (rho, u, p)
                }
            }
        }
    }
}

fn run_sod_muscl_l1_error(cells: usize) -> (f64, f64, f64) {
    let gas = exact_gamma14_frozen_gas();
    let p_l = gas.gas_constant() * 600.0; // rho_L = 1.0 => T_L = 600 K
    let p_r = 0.1 * p_l; // rho_R = 0.125 => T_R = 480 K
    let duration = 0.18 / det::sqrt(p_l);
    let states: Vec<_> = (0..cells)
        .map(|i| {
            if i < cells / 2 {
                gas.conserved(1.0, 0.0, p_l).unwrap()
            } else {
                gas.conserved(0.125, 0.0, p_r).unwrap()
            }
        })
        .collect();
    let mut flow = Euler1d::new(
        gas,
        Length::new(1.0 / (cells as f64)),
        0.01,
        states,
        Boundaries::Ends {
            left: Boundary::Transmissive,
            right: Boundary::Transmissive,
        },
        || false,
    )
    .unwrap();
    let init_tot = flow.totals();
    let mut bnd_m = 0.0_f64;
    let mut bnd_e = 0.0_f64;
    let ctrl = StepControl {
        cfl: 0.4,
        reconstruction: Reconstruction::Muscl,
        maximum_halvings: 16,
    };
    while flow.time().value() < duration - 1.0e-15 {
        let rep = flow
            .step(Time::new(duration - flow.time().value()), ctrl, || false)
            .unwrap();
        bnd_m += rep.boundary_change.mass;
        bnd_e += rep.boundary_change.energy;
    }
    let fin = flow.totals();
    let mass_res = (fin.mass - init_tot.mass - bnd_m).abs();
    let energy_res = (fin.energy - init_tot.energy - bnd_e).abs();

    let t = flow.time().value();
    let dx = 1.0 / (cells as f64);
    let mut l1_rho = 0.0_f64;
    for (i, &q) in flow.states().iter().enumerate() {
        let x = ((i as f64) + 0.5) * dx;
        let (rho_ex, _, _) = exact_sod_riemann_sample(1.0, 0.0, p_l, 0.125, 0.0, p_r, 1.4, (x - 0.5) / t);
        let prim = flow.gas().primitive(q, || false).unwrap();
        l1_rho += (prim.density - rho_ex).abs() * dx;
    }
    (l1_rho, mass_res, energy_res)
}

#[test]
fn g1_sod_exact_riemann_convergence_and_galilean_boost_invariance() {
    // 1. Exact Sod Riemann oracle + strict L1 convergence under grid refinement (80 -> 160 -> 320):
    //    NOTE: Refinement checks L1 convergence against exact Riemann solution, NOT entropy monotonicity.
    let (err_80, m80, e80) = run_sod_muscl_l1_error(80);
    let (err_160, m160, e160) = run_sod_muscl_l1_error(160);
    let (err_320, m320, e320) = run_sod_muscl_l1_error(320);
    assert!(
        err_160 < err_80 * 0.72 && err_320 < err_160 * 0.72,
        "MUSCL-HLLC Sod L1 density error must converge monotonically: 80={err_80:.5}, 160={err_160:.5}, 320={err_320:.5}"
    );
    assert!(err_320 < 0.012, "320-cell MUSCL-HLLC Sod L1 error too large: {err_320:.5}");
    assert!(m80.max(m160).max(m320) < 1.0e-13);
    assert!(e80.max(e160).max(e320) < 1.0e-8);

    // 2. Galilean boost invariance on periodic smooth acoustic/density pulse (u -> u + 40 m/s):
    let gas = exact_gamma14_frozen_gas();
    let n = 64usize;
    let dx = 1.0 / (n as f64);
    let v_boost = 40.0_f64;
    let t_run = 2.5e-3; // boost shifts exactly v_boost * t_run = 0.10 m!
    let make_periodic = |u0: f64| {
        let states: Vec<_> = (0..n)
            .map(|i| {
                let x = ((i as f64) + 0.5) * dx;
                let rho = 1.0 + 0.15 * det::sin(core::f64::consts::TAU * x);
                gas.conserved(rho, u0, 101_325.0).unwrap()
            })
            .collect();
        Euler1d::new(gas.clone(), Length::new(dx), 0.01, states, Boundaries::Periodic, || false)
            .unwrap()
    };
    let mut f0 = make_periodic(0.0);
    let mut fb = make_periodic(v_boost);
    let ctrl = StepControl::default();
    while f0.time().value() < t_run - 1.0e-15 {
        f0.step(Time::new(t_run - f0.time().value()), ctrl, || false).unwrap();
    }
    while fb.time().value() < t_run - 1.0e-15 {
        fb.step(Time::new(t_run - fb.time().value()), ctrl, || false).unwrap();
    }
    // Compare total mass and internal energy integrals (invariant under Galilean shift!):
    let tot0 = f0.totals();
    let totb = fb.totals();
    assert!((tot0.mass - totb.mass).abs() < 1.0e-14);
    let ke_boost = 0.5 * totb.mass * v_boost * v_boost;
    assert!(
        ((totb.energy - ke_boost) - tot0.energy).abs() / tot0.energy.abs().max(1.0) < 1.0e-3,
        "Galilean kinetic-adjusted energy mismatch"
    );
}

#[test]
fn g1_well_balanced_variable_area_nozzle_moc_network_and_multicomponent_transport() {
    let gas = exact_gamma14_frozen_gas();

    // 1. Well-balanced variable-area Mesh1d converging-diverging nozzle:
    //    Quiescent uniform (rho, p, u=0) MUST remain stationary to machine precision!
    let n = 40usize;
    let dx = 1.0 / (n as f64);
    let positions: Vec<f64> = (0..=n).map(|i| (i as f64) * dx).collect();
    let area_fn = |x: f64| 0.02 - 0.01 * det::sin(core::f64::consts::PI * x);
    let areas: Vec<f64> = positions.iter().map(|&x| area_fn(x)).collect();
    // Exact Simpson cell volumes:
    let volumes: Vec<f64> = (0..n)
        .map(|i| {
            let x0 = positions[i];
            let x1 = positions[i + 1];
            (x1 - x0) / 6.0 * (area_fn(x0) + 4.0 * area_fn(0.5 * (x0 + x1)) + area_fn(x1))
        })
        .collect();
    let mesh = Mesh1d::new(positions, areas, volumes).unwrap();
    let q_rest = gas.conserved(1.2, 0.0, 150_000.0).unwrap();
    let mut nozzle = Euler1d::new_on_mesh(
        gas.clone(),
        mesh,
        vec![q_rest; n],
        Boundaries::Ends {
            left: Boundary::Reflecting,
            right: Boundary::Reflecting,
        },
        || false,
    )
    .unwrap();
    for _ in 0..10 {
        nozzle
            .step(Time::new(1.0e-4), StepControl::default(), || false)
            .unwrap();
    }
    for &st in nozzle.states() {
        let pr = gas.primitive(st, || false).unwrap();
        assert!(pr.velocity.abs() < 1.0e-12, "quiescent variable-area nozzle spurious u={:e}", pr.velocity);
        assert!((pr.pressure - 150_000.0).abs() < 1.0e-9);
    }

    // 2. Isentropic converging nozzle exit oracle (FrozenGas::nozzle_exit vs exact gamma=1.4 formula):
    let donor = gas.primitive(gas.conserved(2.0, 0.0, 200_000.0).unwrap(), || false).unwrap();
    let r_crit = det::pow(2.0 / 2.4, 1.4 / 0.4);
    let (throat_choked, is_choked) = gas.nozzle_exit(donor, 50_000.0, || false).unwrap();
    assert!(is_choked);
    assert!(((throat_choked.pressure / donor.pressure) - r_crit).abs() < 1.0e-11);
    assert!((throat_choked.velocity / throat_choked.sound_speed - 1.0).abs() < 1.0e-11);
    let (throat_sub, is_sub_choked) = gas.nozzle_exit(donor, 160_000.0, || false).unwrap();
    assert!(!is_sub_choked);
    assert!((throat_sub.pressure - 160_000.0).abs() < 1.0e-9);
    assert!(throat_sub.velocity > 0.0 && throat_sub.velocity < throat_sub.sound_speed);

    // 3. Acoustic EndWave export at a duct boundary:
    let wave_eq = gas.end_wave(donor, 1.0, donor.pressure, || false).unwrap();
    let eq_slope = -1.0 / (donor.density * donor.sound_speed);
    assert!((wave_eq.velocity_per_pressure - eq_slope).abs() / eq_slope.abs() < 1.0e-12);
    let wave = gas.end_wave(donor, 1.0, 180_000.0, || false).unwrap();
    assert!(wave.primitive.velocity > 0.0 && wave.signal_speed >= donor.sound_speed);
    // Exact local acoustic impedance on the isentropic rarefaction fan: d(u)/d(p) == -1 / (rho* * c*).
    let star_slope = -1.0 / (wave.primitive.density * wave.primitive.sound_speed);
    assert!((wave.velocity_per_pressure - star_slope).abs() / star_slope.abs() < 1.0e-12);

    // 4. GasNetwork1d 2-branch + finite Plenum MoC junction conservation ledger:
    let b0 = Euler1d::new(
        gas.clone(),
        Length::new(0.025),
        0.01,
        vec![gas.conserved(1.8, 0.0, 220_000.0).unwrap(); 20],
        Boundaries::Ends {
            left: Boundary::Reflecting,
            right: Boundary::Reflecting,
        },
        || false,
    )
    .unwrap();
    let b1 = Euler1d::new(
        gas.clone(),
        Length::new(0.025),
        0.01,
        vec![gas.conserved(1.0, 0.0, 110_000.0).unwrap(); 20],
        Boundaries::Ends {
            left: Boundary::Reflecting,
            right: Boundary::Reflecting,
        },
        || false,
    )
    .unwrap();
    let plenum = Plenum::new(0.005, gas.conserved(1.2, 0.0, 140_000.0).unwrap()).unwrap();
    let conns = vec![
        PlenumConnection { branch: 0, end: BranchEnd::Right, plenum: 0 },
        PlenumConnection { branch: 1, end: BranchEnd::Left, plenum: 0 },
    ];
    let mut net = GasNetwork1d::new(vec![b0, b1], vec![plenum], conns, || false).unwrap();
    let mut max_m_res = 0.0_f64;
    let mut max_e_res = 0.0_f64;
    for _ in 0..25 {
        let rep = net.step(Time::new(1.0e-4), StepControl::default(), || false).unwrap();
        max_m_res = max_m_res.max(rep.conservation_residual.mass.abs());
        max_e_res = max_e_res.max(rep.conservation_residual.energy.abs());
    }
    let ports = net.accepted_port_exchanges().unwrap();
    assert!(ports[0].mass_to_plenum > 0.0, "high-pressure branch 0 must discharge into plenum");
    assert!(ports[1].mass_to_plenum < 0.0, "plenum must discharge into low-pressure branch 1");
    assert!(max_m_res < 1.0e-13, "network mass residual {:e}", max_m_res);
    assert!(max_e_res < 1.0e-9, "network energy residual {:e}", max_e_res);

    // 5. Multicomponent 1-D species transport over pinned Cantera h2o2 bank:
    let mech = cantera_h2o2(HydrogenCalorics::ContinuousAt300K).unwrap();
    let mgas = MixtureGas::new(
        mech.thermodynamics().clone(),
        CaloricDomain::new(Temperature::new(300.0), Temperature::new(3_500.0)),
        || false,
    )
    .unwrap();
    let ns = mgas.species_count();
    let h2_idx = mech.thermodynamics().models().iter().position(|m| m.species().as_str() == "H2").unwrap();
    let n2_idx = mech.thermodynamics().models().iter().position(|m| m.species().as_str() == "N2").unwrap();
    let mut rho_left = vec![0.0; ns];
    rho_left[h2_idx] = 0.04;
    rho_left[n2_idx] = 1.10;
    let mut rho_right = vec![0.0; ns];
    rho_right[h2_idx] = 0.01;
    rho_right[n2_idx] = 0.80;
    let mstates: Vec<_> = (0..24)
        .map(|i| {
            if i < 12 {
                mgas.conserved(&rho_left, 0.0, 180_000.0).unwrap()
            } else {
                mgas.conserved(&rho_right, 0.0, 110_000.0).unwrap()
            }
        })
        .collect();
    let mut mflow = MixtureEuler1d::new(
        mgas,
        Length::new(0.02),
        0.01,
        mstates,
        Boundaries::Ends {
            left: Boundary::Reflecting,
            right: Boundary::Reflecting,
        },
        || false,
    )
    .unwrap();
    let mrep = mflow.step(Time::new(1.0e-4), StepControl::default(), || false).unwrap();
    assert!(mrep.conservation_residual.mass().abs() < 1.0e-14);
    assert!(mrep.conservation_residual.energy.abs() < 1.0e-9);
    // Keep R_GAS used directly to cross-check ideal pressure identity:
    let p_check = donor.density * (R_GAS / 0.028_013_4) * donor.temperature;
    assert!((p_check - donor.pressure).abs() / donor.pressure < 1.0e-12);
}

#[test]
fn e5_gas_1d_network_end_to_end_gate() {
    let (sod_l1_a, m_res_a, e_res_a) = run_sod_muscl_l1_error(160);
    let (sod_l1_b, _, _) = run_sod_muscl_l1_error(160);
    assert!(sod_l1_a < 0.022 && m_res_a < 1.0e-13 && e_res_a < 1.0e-8);

    let gas = exact_gamma14_frozen_gas();
    let run_net = || {
        let b0 = Euler1d::new(
            gas.clone(),
            Length::new(0.025),
            0.01,
            vec![gas.conserved(1.8, 0.0, 220_000.0).unwrap(); 16],
            Boundaries::Ends {
                left: Boundary::Reflecting,
                right: Boundary::Reflecting,
            },
            || false,
        )
        .unwrap();
        let b1 = Euler1d::new(
            gas.clone(),
            Length::new(0.025),
            0.01,
            vec![gas.conserved(1.0, 0.0, 110_000.0).unwrap(); 16],
            Boundaries::Ends {
                left: Boundary::Reflecting,
                right: Boundary::Reflecting,
            },
            || false,
        )
        .unwrap();
        let plenum = Plenum::new(0.005, gas.conserved(1.2, 0.0, 140_000.0).unwrap()).unwrap();
        let mut net = GasNetwork1d::new(
            vec![b0, b1],
            vec![plenum],
            vec![
                PlenumConnection { branch: 0, end: BranchEnd::Right, plenum: 0 },
                PlenumConnection { branch: 1, end: BranchEnd::Left, plenum: 0 },
            ],
            || false,
        )
        .unwrap();
        let rep = net.step(Time::new(5.0e-5), StepControl::default(), || false).unwrap();
        (net.totals().energy, rep.conservation_residual.mass.abs())
    };
    let (net_e1, net_m_res) = run_net();
    let (net_e2, _) = run_net();

    let replay_exact =
        sod_l1_a.to_bits() == sod_l1_b.to_bits() && net_e1.to_bits() == net_e2.to_bits();
    assert!(replay_exact);

    // 4/4 hostile twin refusals:
    // H1: CFL > 0.45 refused!
    let mut flow_h = Euler1d::new(
        gas.clone(),
        Length::new(0.05),
        0.01,
        vec![gas.conserved(1.0, 0.0, 101_325.0).unwrap(); 10],
        Boundaries::Periodic,
        || false,
    )
    .unwrap();
    let h1 = matches!(
        flow_h.step(
            Time::new(1.0e-4),
            StepControl { cfl: 0.9, ..StepControl::default() },
            || false,
        ),
        Err(FlowError::Invalid(_))
    );
    // H2: Temperature outside caloric domain refused!
    let h2 = matches!(
        gas.conserved(1.0, 0.0, gas.gas_constant() * 5_000.0),
        Err(FlowError::CaloricPath(_))
    );
    // H3: Duplicate plenum endpoint connection refused!
    let b_dup = Euler1d::new(
        gas.clone(),
        Length::new(0.05),
        0.01,
        vec![gas.conserved(1.0, 0.0, 101_325.0).unwrap(); 8],
        Boundaries::Ends {
            left: Boundary::Reflecting,
            right: Boundary::Reflecting,
        },
        || false,
    )
    .unwrap();
    let pl_dup = Plenum::new(0.005, gas.conserved(1.0, 0.0, 101_325.0).unwrap()).unwrap();
    let h3 = matches!(
        GasNetwork1d::new(
            vec![b_dup],
            vec![pl_dup],
            vec![
                PlenumConnection { branch: 0, end: BranchEnd::Right, plenum: 0 },
                PlenumConnection { branch: 0, end: BranchEnd::Right, plenum: 0 },
            ],
            || false,
        ),
        Err(FlowError::Invalid(_))
    );
    // H4: Cooperative cancellation refused cleanly!
    let h4 = matches!(
        flow_h.step(Time::new(1.0e-4), StepControl::default(), || true),
        Err(FlowError::Cancelled)
    );
    assert!(h1 && h2 && h3 && h4);

    println!(
        "E5_GAS_1D_OK case=e5.gas_1d seed=0 sod_l1={sod_l1_a:.5} net_m_res={net_m_res:.3e} replay_exact={replay_exact} hostile_refused=4/4"
    );
}
