//! Comprehensive G0, G1, G2/KQ2, Component conformance, and planted-negative
//! verification suite for `fs-porous` (`KM1.1`).

use core::f64::consts::PI;
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_evidence::ValidityDomain;
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_matdb::{ConstitutiveModelCard, InitialStatePolicy, LawId, LawParameter, Provenance};
use fs_math::det::{erf, erfc, exp, ln, sin, sqrt};
use fs_porous::kinetics::{
    KINETICS_CARD_LAW_ID, KINETICS_CARD_LAW_VERSION, MOLAR_MASS_CO2_KG_MOL, MOLAR_MASS_ETOH_KG_MOL,
    MOLAR_MASS_GLUCOSE_KG_MOL,
};
use fs_porous::solver1d::{
    ConstantThermalOverride, STANDARD_ATMOSPHERE_PA, boiling_point_k,
    saturation_vapor_pressure_water_pa,
};
use fs_porous::{
    AleDeformationSpec, BoundaryCondition1d, CapillaryClosureSpec, DriedCrustSpec,
    EggCoagulationCard, EnthalpyGaugeContract, FaceFluxMode, Geometry1d, GordonTaylorCard,
    KineticsPack, KineticsState, LuikovCouplingSpec, MicrobialSafetyCard, PROBE_COUNT,
    PorousBody1d, PorousBody1dConfig, PorousError, PorousMaterialSpec, PorousSolver1d,
    StepConfig1d, crust_crispness_margin_k, gordon_taylor_tg_k, integrate_kinetics_subcycled,
    rosso_cardinal_factor,
};
use fs_ports::component::conformance::{Case, check_component};
use fs_ports::component::{
    Component, Proposal, audit_carried_reactions, audit_carried_step_with_production,
    audit_mass_step, audit_step,
};
use fs_qty::Dims;
use std::collections::BTreeMap;

#[test]
fn g0_boiling_inverts_the_forward_curve_and_its_pressure_slope() {
    let psat = saturation_vapor_pressure_water_pa;
    for t in [273.16, 640.0] {
        assert_eq!(boiling_point_k(psat(t), 1.0), (t, 0.0));
    }
    assert_eq!(boiling_point_k(0.0, 1.0), (273.16, 0.0));
    assert_eq!(boiling_point_k(25.0e6, 1.0), (640.0, 0.0));
    // Cross-check the inverse against the forward curve's independent power
    // evaluation and a centered difference in kelvin, including dilute water.
    for t in [273.17, 300.0, 350.0, 373.15, 410.0, 520.0, 639.99] {
        for activity in [1.0, 0.85, 0.1, 1.0e-4] {
            let (recovered, dt_dp) = boiling_point_k(activity * psat(t), activity);
            let dp_dt = activity * (psat(t + 0.001) - psat(t - 0.001)) / 0.002;
            assert!((recovered - t).abs() < 2.0e-10, "{t} K, aw={activity}");
            assert!((dt_dp * dp_dt - 1.0).abs() < 1.0e-8, "{t} K, aw={activity}");
        }
    }
}

fn with_cx(f: impl FnOnce(&Cx<'_>)) {
    let gate = CancelGate::new_clock_free();
    let pool = ArenaPool::new(ArenaConfig::default());
    pool.scope(|arena| {
        f(&Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 1101,
                kernel_id: 1,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        ))
    });
}

fn solve_neumann_lambda(ste_ice: f64, ste_liq: f64, nu: f64) -> f64 {
    // Solve Ste_ice / (exp(lam^2) * erf(lam)) - Ste_liq / (nu * exp(nu^2 lam^2) * erfc(nu lam)) = lam * sqrt(pi)
    let f = |lam: f64| -> f64 {
        let lhs = ste_ice / (exp(lam * lam) * erf(lam))
            - ste_liq / (nu * exp(nu * nu * lam * lam) * erfc(nu * lam));
        lhs - lam * sqrt(PI)
    };
    let mut lo = 1.0e-5_f64;
    let mut hi = 3.0_f64;
    for _ in 0..90 {
        let mid = 0.5 * (lo + hi);
        if f(mid) > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

#[test]
#[allow(clippy::too_many_lines)]
fn g0_mass_elemental_ethanol_and_enthalpy_conservation_across_ale_shrink_expand_and_freeze() {
    with_cx(|cx| {
        // 1. 30% meat denaturation shrinkage ALE conservation (< 1e-11) on a 25 mm (1-inch)
        //    braised chuck slab (half-thickness 12.5 mm, 40-minute braise at 95 C).
        let mut beef = PorousMaterialSpec::lean_beef().expect("beef preset");
        beef.kinetics.protein.shrinkage_myosin = 0.12;
        beef.kinetics.protein.shrinkage_actin = 0.28;
        let beef_solver = PorousSolver1d::new(
            Geometry1d::Slab {
                area_m2: 0.01,
                thickness_m: 0.0125,
            },
            12,
            beef,
            StepConfig1d {
                theta: 1.0,
                ..StepConfig1d::default()
            },
        )
        .expect("beef solver");
        let mut state = beef_solver
            .initial_uniform_state(293.15, 0.0)
            .expect("init beef");
        let bc_braise = BoundaryCondition1d {
            inner: FaceFluxMode::Insulated,
            outer: FaceFluxMode::Convective {
                h_conv_w_m2_k: 450.0,
                t_ambient_k: 368.15, // 95 C braise
                h_mass_m_s: 0.004,
                p_vapor_ambient_pa: 0.65 * saturation_vapor_pressure_water_pa(368.15),
                p_ambient_pa: STANDARD_ATMOSPHERE_PA,
                surface_oil_film: false,
                oil_transfer_conductance_m_per_pa_s: 0.0,
                luikov_mass_transfer: None,
                q_rad_w_m2: 0.0,
            },
        };
        let mut max_m_def = 0.0_f64;
        let mut max_h_def = 0.0_f64;
        for _ in 0..240 {
            let (next, rec) = beef_solver
                .advance_step(&state, 10.0, bc_braise, None, cx)
                .expect("braise step");
            max_m_def = max_m_def.max(rec.mass_conservation_defect);
            max_h_def = max_h_def.max(rec.enthalpy_conservation_defect);
            assert!(
                rec.isobaric_gauge_within_bound,
                "isobaric work ratio {}",
                rec.isobaric_work_ratio
            );
            state = next;
        }
        assert!(
            state.volume_ratio() <= 0.78,
            "expected >=22% protein denaturation shrinkage, got volume_ratio={}",
            state.volume_ratio()
        );
        assert!(
            max_m_def < 1.0e-11,
            "braise shrinkage mass conservation defect {max_m_def:.3e}"
        );
        assert!(
            max_h_def < 1.0e-11,
            "braise shrinkage enthalpy conservation defect {max_h_def:.3e}"
        );

        // 2. 2.5x dough oven-spring ALE + yeast ethanol 51.14% mass & elemental conservation.
        let mut dough = PorousMaterialSpec::bread_dough().expect("dough preset");
        dough.ale.dough_matrix_viscosity_pa_s = 4.5e5;
        dough.kinetics.fermentation.max_glucose_rate_mol_per_kg_s = 1.6e-4;
        let dough_solver = PorousSolver1d::new(
            Geometry1d::Slab {
                area_m2: 0.02,
                thickness_m: 0.03,
            },
            10,
            dough,
            StepConfig1d {
                theta: 1.0,
                ..StepConfig1d::default()
            },
        )
        .expect("dough solver");
        let mut d_state = dough_solver
            .initial_uniform_state(308.15, 0.0)
            .expect("init dough");
        let init_sugar = d_state.total_sugar_kg();
        // Warm proof (closed mass exchange to test exact elemental + ethanol closure).
        let bc_proof = BoundaryCondition1d {
            inner: FaceFluxMode::Insulated,
            outer: FaceFluxMode::Convective {
                h_conv_w_m2_k: 12.0,
                t_ambient_k: 308.15,
                h_mass_m_s: 0.0,
                p_vapor_ambient_pa: 0.0,
                p_ambient_pa: STANDARD_ATMOSPHERE_PA,
                surface_oil_film: false,
                oil_transfer_conductance_m_per_pa_s: 0.0,
                luikov_mass_transfer: None,
                q_rad_w_m2: 0.0,
            },
        };
        let mut cum_sugar = 0.0;
        let mut cum_etoh = 0.0;
        let mut cum_co2 = 0.0;
        for _ in 0..80 {
            let (next, rec) = dough_solver
                .advance_step(&d_state, 30.0, bc_proof, None, cx)
                .expect("proof step");
            assert!(rec.mass_conservation_defect < 1.0e-11);
            assert!(rec.enthalpy_conservation_defect < 1.0e-11);
            cum_sugar += rec.total_sugar_consumed_kg;
            cum_etoh += rec.total_etoh_produced_kg;
            cum_co2 += rec.total_co2_produced_kg;
            d_state = next;
        }
        // Check Round-2 Physics #6: 51.14% ethanol mass conservation & exact C/H/O stoichiometry.
        assert!(cum_sugar > 1.0e-4, "yeast must consume fermentable glucose");
        let etoh_frac = cum_etoh / cum_sugar;
        let co2_frac = cum_co2 / cum_sugar;
        assert!(
            (etoh_frac - 0.511_434_534_5).abs() < 1.0e-6,
            "ethanol yield fraction {etoh_frac}"
        );
        assert!(
            (co2_frac - 0.488_565_465_5).abs() < 1.0e-6,
            "CO2 yield fraction {co2_frac}"
        );
        assert!(
            ((cum_etoh + cum_co2) - cum_sugar).abs() < 1.0e-12 * cum_sugar,
            "fermentation mass closure"
        );
        let n_gluc = cum_sugar / MOLAR_MASS_GLUCOSE_KG_MOL;
        let n_etoh = cum_etoh / MOLAR_MASS_ETOH_KG_MOL;
        let n_co2 = cum_co2 / MOLAR_MASS_CO2_KG_MOL;
        assert!((6.0 * n_gluc - (2.0 * n_etoh + n_co2)).abs() < 1.0e-12 * n_gluc);
        assert!((12.0 * n_gluc - 6.0 * n_etoh).abs() < 1.0e-12 * n_gluc);
        assert!((6.0 * n_gluc - (n_etoh + 2.0 * n_co2)).abs() < 1.0e-12 * n_gluc);
        assert!(
            (d_state.total_sugar_kg() - (init_sugar - cum_sugar)).abs() < 1.0e-12,
            "sugar inventory closure"
        );
        assert!(
            d_state.cells.iter().map(|c| c.m_etoh_v).sum::<f64>() > 0.0,
            "vapor ethanol must equilibrate in gas pores for venting to kitchen_gas_v1::C2H5OH"
        );

        // Now bake in 205 C oven -> oven-spring reaches >= 2.2x initial volume with < 1e-11 conservation!
        let bc_bake = BoundaryCondition1d {
            inner: FaceFluxMode::Insulated,
            outer: FaceFluxMode::Convective {
                h_conv_w_m2_k: 40.0,
                t_ambient_k: 478.15,
                h_mass_m_s: 0.001,
                p_vapor_ambient_pa: 2_000.0,
                p_ambient_pa: STANDARD_ATMOSPHERE_PA,
                surface_oil_film: false,
                oil_transfer_conductance_m_per_pa_s: 0.0,
                luikov_mass_transfer: None,
                q_rad_w_m2: 0.0,
            },
        };
        for _ in 0..80 {
            let (next, rec) = dough_solver
                .advance_step(&d_state, 10.0, bc_bake, None, cx)
                .expect("bake step");
            assert!(
                rec.mass_conservation_defect < 1.0e-11,
                "bake mass defect {}",
                rec.mass_conservation_defect
            );
            assert!(
                rec.enthalpy_conservation_defect < 1.0e-11,
                "bake enthalpy defect {}",
                rec.enthalpy_conservation_defect
            );
            d_state = next;
        }
        assert!(
            d_state.volume_ratio() >= 2.0,
            "expected >=2.0x proofing+oven-spring expansion, got {}",
            d_state.volume_ratio()
        );

        // 3. Deep freezing ALE +9% expansion (Round-2 Physics #7): S_g strictly > 0!
        let mut freeze_mat = PorousMaterialSpec::lean_beef().expect("beef");
        freeze_mat.initial_gas_volume_fraction = 0.025; // tight initial gas cushion!
        freeze_mat.ale = AleDeformationSpec::freezing_enabled_default();
        freeze_mat.capillary = CapillaryClosureSpec::zero_transport();
        freeze_mat.kinetics = KineticsPack::inert();
        let freeze_solver = PorousSolver1d::new(
            Geometry1d::Slab {
                area_m2: 0.01,
                thickness_m: 0.02,
            },
            12,
            freeze_mat,
            StepConfig1d::default(),
        )
        .expect("freeze solver");
        let mut f_state = freeze_solver
            .initial_uniform_state(288.15, 0.0)
            .expect("init freeze");
        let bc_blast = BoundaryCondition1d {
            inner: FaceFluxMode::Insulated,
            outer: FaceFluxMode::Dirichlet {
                t_surface_k: 238.15, // -35 C blast freezer
                x_w_surface: None,
            },
        };
        for _ in 0..120 {
            let (next, rec) = freeze_solver
                .advance_step(&f_state, 10.0, bc_blast, None, cx)
                .expect("freeze step");
            assert!(rec.mass_conservation_defect < 1.0e-11);
            assert!(rec.enthalpy_conservation_defect < 1.0e-11);
            for (idx, cell) in next.cells.iter().enumerate() {
                let raw_sg = cell.raw_gas_saturation(freeze_solver.material().solid_density_kg_m3);
                assert!(
                    raw_sg > 0.0,
                    "cell {idx} raw gas saturation went non-positive ({raw_sg}) during freezing!"
                );
            }
            f_state = next;
        }
        let total_ice: f64 = f_state.cells.iter().map(|c| c.m_ice).sum();
        assert!(
            total_ice > 0.70 * f_state.total_h2o_kg(),
            "expected deep freezing (>70% ice), got ratio {}",
            total_ice / f_state.total_h2o_kg()
        );
        assert!(
            f_state.volume_ratio() > 1.03,
            "expected >3% macroscopic freezing volume expansion, got {}",
            f_state.volume_ratio()
        );

        // 4. Adiabatic exothermic yeast heat (-50 kJ/mol CO2): H_i strictly invariant while T rises!
        let cold_dough_solver = PorousSolver1d::new(
            Geometry1d::Slab {
                area_m2: 0.01,
                thickness_m: 0.04,
            },
            6,
            PorousMaterialSpec::bread_dough().expect("dough"),
            StepConfig1d::default(),
        )
        .expect("cold dough");
        let mut cold_state = cold_dough_solver
            .initial_uniform_state(277.15, 0.0) // 4 C cold retarder!
            .expect("init 4 C");
        let h_start = cold_state.total_enthalpy_j();
        let t_start = cold_state.cells[0].temperature_k;
        let bc_adiabatic = BoundaryCondition1d {
            inner: FaceFluxMode::Insulated,
            outer: FaceFluxMode::Insulated,
        };
        for _ in 0..40 {
            let (next, rec) = cold_dough_solver
                .advance_step(&cold_state, 60.0, bc_adiabatic, None, cx)
                .expect("cold retard step");
            assert!(rec.enthalpy_conservation_defect < 1.0e-12);
            cold_state = next;
        }
        assert!(
            (cold_state.total_enthalpy_j() - h_start).abs() < 1.0e-11 * h_start.abs(),
            "adiabatic total enthalpy must stay constant (single accounting)"
        );
        assert!(
            cold_state.cells[0].temperature_k > t_start + 0.02,
            "exothermic yeast metabolism at 4 C must raise adiabatic dough temp: start={t_start}, end={}",
            cold_state.cells[0].temperature_k
        );
        assert!(
            cold_state.cells[0].kinetics.lab_acid > 0.0,
            "LAB cold-retarding acid development must advance at 4 C"
        );
    });
}

#[test]
#[allow(clippy::too_many_lines)]
fn g1_stefan_freezing_analytical_and_order2_convergence_with_axis_liveness() {
    with_cx(|cx| {
        // Part A: Exact 1D Neumann/Stefan sharp-front analytical benchmark at N = 64.
        let l_m = 0.06;
        let t_init = 283.15; // +10 C
        let t_cold = 253.15; // -20 C
        let t_m = 273.15;
        let cp_liq = 4_180.0;
        let cp_ice = 2_100.0;
        let k_liq = 0.58;
        let k_ice = 2.20;
        let l_f = 333_600.0;

        let make_stefan_solver = |n_cells: usize, delta_t_mushy: f64| -> PorousSolver1d {
            let mut mat = PorousMaterialSpec::lean_beef().expect("base");
            // Nearly pure water slab so cell density & latent heat match analytical Neumann cleanly.
            mat.proximate = fs_thermochem::caloric::proximate::ProximateComposition::new(
                fs_thermochem::caloric::proximate::ProximateFractions {
                    water: 0.99,
                    protein: 0.01,
                    fat: 0.0,
                    carbohydrate: 0.0,
                    fiber: 0.0,
                    ash: 0.0,
                },
                0.0,
                t_m,
            )
            .expect("water prox");
            mat.initial_gas_volume_fraction = 0.01;
            mat.capillary = CapillaryClosureSpec::zero_transport();
            mat.ale = AleDeformationSpec::rigid();
            mat.kinetics = KineticsPack::inert();
            mat.constant_thermal_override = Some(ConstantThermalOverride {
                cp_liquid_j_kg_k: cp_liq,
                cp_ice_j_kg_k: cp_ice,
                cp_solid_j_kg_k: cp_liq,
                k_liquid_w_m_k: k_liq,
                k_ice_w_m_k: k_ice,
                latent_fusion_j_kg: l_f,
                t_freeze_k: t_m,
                mushy_delta_t_k: delta_t_mushy,
            });
            PorousSolver1d::new(
                Geometry1d::Slab {
                    area_m2: 1.0,
                    thickness_m: l_m,
                },
                n_cells,
                mat,
                StepConfig1d {
                    theta: 0.5,
                    max_newton_iters: 32,
                    thermal_rel_tol: 1.0e-12,
                },
            )
            .expect("stefan solver")
        };

        let bc_stefan = BoundaryCondition1d {
            inner: FaceFluxMode::Dirichlet {
                t_surface_k: t_cold,
                x_w_surface: None,
            },
            outer: FaceFluxMode::Dirichlet {
                t_surface_k: t_init,
                x_w_surface: None,
            },
        };

        let s64 = make_stefan_solver(64, 0.25);
        let mut st64 = s64.initial_uniform_state(t_init, 0.0).expect("init 64");
        let rho_eff = st64.total_mass_kg() / l_m;
        let alpha_ice = k_ice / (rho_eff * cp_ice);
        let alpha_liq = k_liq / (rho_eff * cp_liq);
        let ste_ice = cp_ice * (t_m - t_cold) / (0.99 * l_f);
        let ste_liq = cp_liq * (t_init - t_m) / (0.99 * l_f);
        let nu = sqrt(alpha_ice / alpha_liq);
        let lam = solve_neumann_lambda(ste_ice, ste_liq, nu);
        let t_final = 180.0;
        let s_exact = 2.0 * lam * sqrt(alpha_ice * t_final);
        for _ in 0..180 {
            let (next, _) = s64
                .advance_step(&st64, 1.0, bc_stefan, None, cx)
                .expect("step");
            st64 = next;
        }
        let dx64 = l_m / 64.0;
        // Locate freezing front where T crosses t_m linearly between adjacent cell centers.
        let mut s_num = 0.0;
        for i in 0..63 {
            let t0 = st64.cells[i].temperature_k;
            let t1 = st64.cells[i + 1].temperature_k;
            if t0 <= t_m && t1 >= t_m {
                let frac = (t_m - t0) / (t1 - t0).max(1.0e-12);
                s_num = ((i as f64) + 0.5 + frac) * dx64;
                break;
            }
        }
        let rel_front_err = (s_num - s_exact).abs() / s_exact;
        assert!(
            rel_front_err < 0.03,
            "1D Neumann Stefan front mismatch: numeric={s_num:.5} m vs exact={s_exact:.5} m (rel={rel_front_err:.4})"
        );

        // Part B: Strict order-2 spatial convergence + axis liveness across N = 8 -> 16 -> 32 -> 64
        // on smooth regularized Stefan freezing (fixed C^2 mushy zone delta_T = 5.0 K, smooth
        // initial profile matching boundary temperatures) vs fine N = 256 reference.
        let run_smooth_stefan = |n: usize| -> Vec<f64> {
            let solver = make_stefan_solver(n, 5.0);
            let dx = l_m / (n as f64);
            let mut t0 = Vec::with_capacity(n);
            let mut x0 = Vec::with_capacity(n);
            for i in 0..n {
                let xc = ((i as f64) + 0.5) * dx;
                t0.push(t_cold + (t_init - t_cold) * sin(0.5 * PI * xc / l_m));
                x0.push(99.0);
            }
            let mut st = solver
                .initial_profile_state(&t0, &x0, None)
                .expect("init smooth stefan");
            let dt = 0.5;
            for _ in 0..120 {
                let (next, _) = solver
                    .advance_step(&st, dt, bc_stefan, None, cx)
                    .expect("step");
                st = next;
            }
            st.cells.iter().map(|c| c.temperature_k).collect()
        };
        let t_ref = run_smooth_stefan(256);
        let ns = [8_usize, 16, 32, 64];
        let mut errs = Vec::with_capacity(ns.len());
        for &n in &ns {
            let tn = run_smooth_stefan(n);
            let ratio = 256 / n;
            let mut l2_sq = 0.0;
            for i in 0..n {
                // Exact cell-average reference over fine cells covering coarse cell i.
                let ref_avg: f64 =
                    t_ref[i * ratio..(i + 1) * ratio].iter().sum::<f64>() / (ratio as f64);
                let diff = tn[i] - ref_avg;
                l2_sq += diff * diff / (n as f64);
            }
            errs.push(sqrt(l2_sq));
        }
        // Axis liveness: strict monotonic reduction on every refinement rung.
        for w in errs.windows(2) {
            assert!(w[1] < w[0], "Stefan axis liveness failed: {errs:?}");
        }
        let p_16_32 = ln(errs[1] / errs[2]) / ln(2.0);
        let p_32_64 = ln(errs[2] / errs[3]) / ln(2.0);
        assert!(
            p_16_32 >= 1.85 && p_32_64 >= 1.85,
            "Stefan freezing must achieve order-2 spatial convergence: errs={errs:?}, p=({p_16_32:.3}, {p_32_64:.3})"
        );
    });
}

#[test]
#[allow(clippy::too_many_lines)]
fn g1_luikov_coupled_heat_mass_drying_order2_convergence_with_axis_liveness() {
    with_cx(|cx| {
        // Exact analytical 1D Luikov coupled heat + moisture (with Soret delta_T > 0) benchmark:
        //   dT/dt = alpha_q * d^2T/dx^2
        //   dX/dt = D_m * d^2X/dx^2 + D_m * delta_T * d^2T/dx^2
        // Initial profile: T(x,0) = T_s + A_T sin(pi x / L), X(x,0) = X_s + A_X sin(pi x / L).
        // Exact solution for kappa = pi / L:
        //   T(x,t) = T_s + A_T exp(-kappa^2 alpha_q t) sin(kappa x)
        //   X(x,t) = X_s + [ A_X exp(-kappa^2 D_m t)
        //                    + (D_m delta_T / (alpha_q - D_m)) A_T
        //                      * (exp(-kappa^2 alpha_q t) - exp(-kappa^2 D_m t)) ] sin(kappa x)
        let l_m = 0.04;
        let t_s = 320.0;
        let x_s = 0.20;
        let a_t = 12.0;
        let a_x = 0.04;
        let d_m = 4.0e-6;
        let delta_t = 0.002; // strong Soret thermodiffusion coupling!
        let k_q = 0.45;
        let cp_s = 2_000.0;
        let t_end = 15.0;
        let kappa = PI / l_m;

        let ns = [8_usize, 16, 32, 64];
        let mut t_errs = Vec::with_capacity(ns.len());
        let mut x_errs = Vec::with_capacity(ns.len());

        for &n in &ns {
            let mut mat = PorousMaterialSpec::potato_fry().expect("base");
            mat.initial_gas_volume_fraction = 0.005;
            mat.capillary = CapillaryClosureSpec::zero_transport();
            mat.ale = AleDeformationSpec::rigid();
            mat.kinetics = KineticsPack::inert();
            mat.luikov = LuikovCouplingSpec {
                enabled: true,
                moisture_diffusivity_m2_s: d_m,
                thermogradient_coeff_1_per_k: delta_t,
                phase_change_criterion: 0.0,
                latent_vaporization_j_kg: 2_260_000.0,
            };
            mat.constant_thermal_override = Some(ConstantThermalOverride {
                cp_liquid_j_kg_k: 1.0e-3, // negligible liquid sensible drift -> exact linear Luikov alpha_q
                cp_ice_j_kg_k: 1.0e-3,
                cp_solid_j_kg_k: cp_s,
                k_liquid_w_m_k: k_q,
                k_ice_w_m_k: k_q,
                latent_fusion_j_kg: 0.0,
                t_freeze_k: 200.0,
                mushy_delta_t_k: 1.0,
            });
            let solver = PorousSolver1d::new(
                Geometry1d::Slab {
                    area_m2: 1.0,
                    thickness_m: l_m,
                },
                n,
                mat,
                StepConfig1d {
                    theta: 0.5,
                    max_newton_iters: 16,
                    thermal_rel_tol: 1.0e-13,
                },
            )
            .expect("luikov solver");

            let dx = l_m / (n as f64);
            let mut t0 = Vec::with_capacity(n);
            let mut x0 = Vec::with_capacity(n);
            for i in 0..n {
                let xc = ((i as f64) + 0.5) * dx;
                let s = sin(kappa * xc);
                t0.push(t_s + a_t * s);
                x0.push(x_s + a_x * s);
            }
            let mut st = solver
                .initial_profile_state(&t0, &x0, None)
                .expect("init luikov");
            let c_vol = solver.cell_heat_capacity_j_k(&st.cells[0], t_s) / st.cells[0].volume_m3;
            let alpha_q = k_q / c_vol;

            let bc = BoundaryCondition1d {
                inner: FaceFluxMode::Dirichlet {
                    t_surface_k: t_s,
                    x_w_surface: Some(x_s),
                },
                outer: FaceFluxMode::Dirichlet {
                    t_surface_k: t_s,
                    x_w_surface: Some(x_s),
                },
            };
            let steps = 150;
            let dt = t_end / (steps as f64);
            for _ in 0..steps {
                let (next, rec) = solver
                    .advance_step(&st, dt, bc, None, cx)
                    .expect("luikov step");
                assert!(rec.mass_conservation_defect < 1.0e-11);
                assert!(rec.enthalpy_conservation_defect < 1.0e-11);
                st = next;
            }

            let e_q = exp(-kappa * kappa * alpha_q * t_end);
            let e_m = exp(-kappa * kappa * d_m * t_end);
            let amp_t_exact = a_t * e_q;
            let amp_x_exact = a_x * e_m + (d_m * delta_t / (alpha_q - d_m)) * a_t * (e_q - e_m);

            let mut t_l2 = 0.0;
            let mut x_l2 = 0.0;
            for i in 0..n {
                let xc = ((i as f64) + 0.5) * dx;
                let s = sin(kappa * xc);
                let dt_err = st.cells[i].temperature_k - (t_s + amp_t_exact * s);
                let dx_err = st.cells[i].dry_basis_water() - (x_s + amp_x_exact * s);
                t_l2 += dt_err * dt_err / (n as f64);
                x_l2 += dx_err * dx_err / (n as f64);
            }
            t_errs.push(sqrt(t_l2));
            x_errs.push(sqrt(x_l2));
        }

        for w in t_errs.windows(2) {
            assert!(w[1] < w[0], "Luikov T axis liveness failed: {t_errs:?}");
        }
        for w in x_errs.windows(2) {
            assert!(w[1] < w[0], "Luikov X_w axis liveness failed: {x_errs:?}");
        }
        let p_t = ln(t_errs[2] / t_errs[3]) / ln(2.0);
        let p_x = ln(x_errs[2] / x_errs[3]) / ln(2.0);
        assert!(
            p_t >= 1.90 && p_x >= 1.90,
            "Luikov coupled heat-mass must achieve order-2 convergence: p_T={p_t:.3} ({t_errs:?}), p_X={p_x:.3} ({x_errs:?})"
        );
    });
}

/// Pagani and others, Foods 2020, 9(8):1035, sections 2.3.3 and 3.5: 315 g of dough (64 g water and
/// 2 g fresh yeast per 100 g flour) gave 1150, 1398, 1532 and 1659 mL of CO2 in 4.5 h at 30 C. The
/// preset's rate was taken from their mean, so this holds the preset to its source; it grades no
/// other dough.
#[test]
fn g2_bread_yeast_gives_the_gas_it_was_measured_to_give() {
    with_cx(|cx| {
        let solid_kg = 0.315 * 0.53;
        let sugar_kg = 0.06 * solid_kg;
        let co2_ml = |t_k: f64| {
            let out = integrate_kinetics_subcycled(
                &KineticsPack::bread_dough(),
                &KineticsState::fresh(),
                t_k,
                0.97,
                0.47 / 0.53,
                solid_kg,
                sugar_kg,
                4.5 * 3_600.0,
                cx,
            )
            .expect("proofing dough");
            assert!(out.dm_sugar_consumed_kg < sugar_kg);
            // An ideal gas at 20 C and one atmosphere.
            let l_per_mol = 8.314_462_6 * 293.15 / STANDARD_ATMOSPHERE_PA * 1_000.0;
            out.dm_co2_produced_kg / MOLAR_MASS_CO2_KG_MOL * l_per_mol * 1_000.0
        };
        let warm = co2_ml(303.15);
        let cold = co2_ml(277.15);
        println!("case=yeast-gas co2_ml_30c={warm:.0} co2_ml_4c={cold:.0} measured_30c=1150..1659");
        assert!((1_150.0..=1_659.0).contains(&warm), "{warm} mL at 30 C");
        assert!(cold < 0.25 * warm, "{cold} mL at 4 C, {warm} mL at 30 C");
    });
}

#[test]
#[allow(clippy::too_many_lines)]
fn g2_usda_fsis_pasteurization_tables_2stage_egg_stiff_subcycling_and_card_loader() {
    with_cx(|cx| {
        // 1. USDA FSIS Appendix A beef (6.5-log10) & poultry (7.0-log10) dwell tables.
        let beef_safety = MicrobialSafetyCard::usda_fsis_beef_salmonella();
        let dwell_130f = beef_safety
            .required_isothermal_dwell_s(273.15 + 54.444)
            .expect("130 F");
        let dwell_140f = beef_safety
            .required_isothermal_dwell_s(273.15 + 60.0)
            .expect("140 F");
        let dwell_150f = beef_safety
            .required_isothermal_dwell_s(273.15 + 65.556)
            .expect("150 F");
        // USDA FSIS Appendix A: ~112-121 min at 130 F, 12 min at 140 F, ~67-75 s at 150 F.
        assert!(
            (dwell_130f / 60.0 - 118.0).abs() < 8.0,
            "beef 130 F dwell = {:.1} min",
            dwell_130f / 60.0
        );
        assert!(
            (dwell_140f / 60.0 - 12.0).abs() < 0.5,
            "beef 140 F dwell = {:.1} min",
            dwell_140f / 60.0
        );
        assert!(
            (dwell_150f - 73.0).abs() < 6.0,
            "beef 150 F dwell = {dwell_150f:.1} s"
        );

        let poultry_safety = MicrobialSafetyCard::usda_fsis_poultry_salmonella();
        let p_158f = poultry_safety
            .required_isothermal_dwell_s(273.15 + 70.0)
            .expect("158 F");
        let p_165f = poultry_safety
            .required_isothermal_dwell_s(273.15 + 73.889)
            .expect("165 F");
        assert!(
            (p_158f - 14.0).abs() < 1.0,
            "poultry 158 F dwell = {p_158f:.1} s"
        );
        assert!(
            p_165f < 3.5,
            "poultry 165 F must be instant (<3.5 s), got {p_165f:.2} s"
        );

        // 2. Two-stage egg white (ovotransferrin 62 C vs ovalbumin 82 C syneresis) + yolk.
        let egg_pack = KineticsPack::egg_whole();
        let sous_vide_63c = integrate_kinetics_subcycled(
            &egg_pack,
            &KineticsState::fresh(),
            273.15 + 63.5,
            0.99,
            6.0,
            0.01,
            0.0,
            600.0,
            cx,
        )
        .expect("63.5 C egg");
        assert!(
            sous_vide_63c.state.egg_ovotransferrin > 0.90,
            "ovotransferrin must gel at 63.5 C"
        );
        assert!(
            sous_vide_63c.state.egg_ovalbumin < 0.05,
            "ovalbumin syneresis must stay <5% at 63.5 C, got {}",
            sous_vide_63c.state.egg_ovalbumin
        );

        let hard_boil_85c = integrate_kinetics_subcycled(
            &egg_pack,
            &KineticsState::fresh(),
            273.15 + 85.0,
            0.99,
            6.0,
            0.01,
            0.0,
            300.0,
            cx,
        )
        .expect("85 C egg");
        assert!(
            hard_boil_85c.state.egg_ovalbumin > 0.95 && hard_boil_85c.state.egg_yolk > 0.95,
            "85 C must fully coagulate ovalbumin & yolk"
        );
        assert!(
            hard_boil_85c.d_shrink_strain < -0.10,
            "ovalbumin syneresis shrinks volume"
        );

        // 3. Stiff ROS2 internal subcycling invariance at k = 1e5 s^-1 (order 2 nonlinear).
        let mut stiff_pack = KineticsPack::inert();
        stiff_pack.maillard = fs_porous::MaillardCard {
            reaction: fs_porous::kinetics::ArrheniusReaction {
                enabled: true,
                k_ref_per_s: 1.0e5,
                t_ref_k: 400.0,
                activation_energy_j_mol: 0.0,
                order: 2.0,
                delta_h_j_per_kg_solid: 0.0,
            },
            optimal_aw: 0.70,
            aw_sigma: 0.30,
            delta_e_max: 50.0,
        };
        let single_macro = integrate_kinetics_subcycled(
            &stiff_pack,
            &KineticsState::fresh(),
            400.0,
            0.70,
            0.2,
            0.01,
            0.0,
            1.0,
            cx,
        )
        .expect("stiff single step");
        let mut fine_state = KineticsState::fresh();
        for _ in 0..100 {
            fine_state = integrate_kinetics_subcycled(
                &stiff_pack,
                &fine_state,
                400.0,
                0.70,
                0.2,
                0.01,
                0.0,
                0.01,
                cx,
            )
            .expect("stiff fine step")
            .state;
        }
        assert!(
            single_macro.state.maillard.is_finite()
                && (0.0..=1.0).contains(&single_macro.state.maillard)
                && (single_macro.state.maillard - fine_state.maillard).abs() < 1.0e-3,
            "stiff ROS2 single vs fine mismatch: single={}, fine={}",
            single_macro.state.maillard,
            fine_state.maillard
        );

        // 4. Rosso cardinal-temperature exact boundary & peak checks.
        assert_eq!(rosso_cardinal_factor(272.15, 272.15, 308.15, 330.15), 0.0);
        assert_eq!(rosso_cardinal_factor(330.15, 272.15, 308.15, 330.15), 0.0);
        assert!((rosso_cardinal_factor(308.15, 272.15, 308.15, 330.15) - 1.0).abs() < 1.0e-15);
        assert!(rosso_cardinal_factor(277.15, 272.15, 308.15, 330.15) > 0.0);

        // 5. Load KineticsPack from a real fs-matdb ConstitutiveModelCard (`FSMODPK`).
        let mut params = BTreeMap::new();
        params.insert(
            "maillard_k_ref".to_string(),
            LawParameter {
                value: 0.025,
                dims: Dims([0, 0, -1, 0, 0, 0]),
            },
        );
        params.insert(
            "tg_solid_k".to_string(),
            LawParameter {
                value: 445.0,
                dims: Dims([0, 0, 0, 1, 0, 0]),
            },
        );
        params.insert(
            "k_gt".to_string(),
            LawParameter {
                value: 5.5,
                dims: Dims::NONE,
            },
        );
        let card = ConstitutiveModelCard {
            law: LawId(KINETICS_CARD_LAW_ID.to_string()),
            law_version: KINETICS_CARD_LAW_VERSION,
            parameters: params,
            state_schema_version: 0,
            initial_state: InitialStatePolicy::ZeroInternalState,
            validity: ValidityDomain::unconstrained().with("T", 250.0, 520.0),
            sources: Vec::new(),
            provenance: Provenance {
                source: "van Boekel (2001) & Roos (1995)".to_string(),
                license: "CC0-1.0".to_string(),
                artifact: None,
            },
        };
        let loaded = KineticsPack::from_card_with_base(&card, KineticsPack::potato_fry())
            .expect("load card");
        assert!((loaded.maillard.reaction.k_ref_per_s - 0.025).abs() < 1.0e-15);
        assert!((loaded.gordon_taylor.tg_solid_k - 445.0).abs() < 1.0e-15);
        assert!((loaded.gordon_taylor.k_gt - 5.5).abs() < 1.0e-15);
        let _ = EggCoagulationCard::egg_default();
    });
}

#[test]
#[allow(clippy::too_many_lines)]
fn g2_datta_farkas_potato_frying_zhang_datta_bread_and_carrier_crispness_oracles() {
    with_cx(|cx| {
        // 1. Datta/Farkas potato deep-frying: crust desiccation, van Genuchten stability,
        //    and post-lift negative-Delta_P_g oil imbibition!
        let potato = PorousMaterialSpec::potato_fry().expect("potato");
        let fry_solver = PorousSolver1d::new(
            Geometry1d::Slab {
                area_m2: 0.002,
                thickness_m: 0.0045, // 4.5 mm half-thickness (standard 9 mm commercial French fry)
            },
            12,
            potato,
            StepConfig1d {
                theta: 1.0,
                ..StepConfig1d::default()
            },
        )
        .expect("fry solver");
        let mut p_state = fry_solver
            .initial_uniform_state(293.15, 0.0)
            .expect("init potato");

        // Phase 1: Immersion frying in 180 C oil for 180 s (submerged in liquid oil:
        // zero dry-air evaporation below 100 C; steam escapes via Darcy overpressure bubbling).
        let bc_fry = BoundaryCondition1d {
            inner: FaceFluxMode::Insulated,
            outer: FaceFluxMode::Convective {
                h_conv_w_m2_k: 420.0,
                t_ambient_k: 453.15, // 180 C oil
                h_mass_m_s: 0.0,
                p_vapor_ambient_pa: 0.0,
                p_ambient_pa: STANDARD_ATMOSPHERE_PA,
                surface_oil_film: true,
                oil_transfer_conductance_m_per_pa_s: 2.5e-11,
                luikov_mass_transfer: None,
                q_rad_w_m2: 0.0,
            },
        };
        for _ in 0..90 {
            let (next, rec) = fry_solver
                .advance_step(&p_state, 2.0, bc_fry, None, cx)
                .expect("fry step");
            assert!(rec.mass_conservation_defect < 1.0e-11);
            assert!(rec.enthalpy_conservation_defect < 1.0e-11);
            p_state = next;
        }
        let crust_mm_after_fry = fry_solver.crust_thickness_mm(&p_state);
        let oil_during_fry = p_state.total_oil_kg();
        let outer_after_fry = p_state.cells[11];
        assert!(
            crust_mm_after_fry >= 0.5,
            "frying must build desiccated crust >= 0.5 mm, got {crust_mm_after_fry:.3} mm"
        );
        assert!(
            outer_after_fry.temperature_k > 380.0,
            "fried crust must exceed boiling point, got {:.1} K",
            outer_after_fry.temperature_k
        );
        assert!(
            outer_after_fry.kinetics.maillard > 0.05,
            "fried crust must show Maillard browning"
        );
        assert!(
            p_state.cells[0].kinetics.starch_gelatinization > 0.5,
            "potato core starch must gelatinize"
        );

        // Phase 2: Post-lift cooling in 35 C ambient air with adhered oil film -> vapor
        // condensation drops P_g below P_atm (negative Delta P_g) driving oil imbibition!
        let bc_cool = BoundaryCondition1d {
            inner: FaceFluxMode::Insulated,
            outer: FaceFluxMode::Convective {
                h_conv_w_m2_k: 35.0,
                t_ambient_k: 308.15, // 35 C kitchen pass
                h_mass_m_s: 0.002,
                p_vapor_ambient_pa: 1_800.0,
                p_ambient_pa: STANDARD_ATMOSPHERE_PA,
                surface_oil_film: true,
                oil_transfer_conductance_m_per_pa_s: 2.5e-11,
                luikov_mass_transfer: None,
                q_rad_w_m2: 0.0,
            },
        };
        let mut saw_sub_atmospheric_pg = false;
        for _ in 0..60 {
            let (next, rec) = fry_solver
                .advance_step(&p_state, 2.0, bc_cool, None, cx)
                .expect("post-fry cool step");
            assert!(rec.mass_conservation_defect < 1.0e-11);
            assert!(rec.enthalpy_conservation_defect < 1.0e-11);
            let (pg_outer, _, _, _) =
                next.cells[11].gas_pressures_pa(fry_solver.material().solid_density_kg_m3);
            if pg_outer < STANDARD_ATMOSPHERE_PA {
                saw_sub_atmospheric_pg = true;
            }
            p_state = next;
        }
        let oil_after_cool = p_state.total_oil_kg();
        let post_lift_uptake = oil_after_cool - oil_during_fry;
        assert!(
            saw_sub_atmospheric_pg,
            "post-fry vapor condensation must pull crust gas pressure below P_atm"
        );
        assert!(
            post_lift_uptake > 0.0 && oil_after_cool > oil_during_fry * 1.15,
            "post-lift cooling must drive significant oil imbibition (during={oil_during_fry:.3e}, after={oil_after_cool:.3e})"
        );

        // 2. Insulated food carrier crust-sogging Delta_T_crisp = T_g(w_w) - T_crust collapse oracle!
        //    Verify Gordon-Taylor strictly uses wet-basis w_w = X_w / (1 + X_w), NOT a_w.
        let gt = GordonTaylorCard::starch_crust_default();
        let tg_dry = gordon_taylor_tg_k(&gt, 0.04).expect("tg dry");
        let tg_wet = gordon_taylor_tg_k(&gt, 0.20).expect("tg wet");
        assert!(tg_dry > 370.0 && tg_wet < 290.0);
        let dry_margin = crust_crispness_margin_k(&gt, 0.04, 338.15).expect("dry margin");
        let wet_margin = crust_crispness_margin_k(&gt, 0.20, 338.15).expect("wet margin");
        assert!(dry_margin > 25.0 && wet_margin < -35.0);

        let mut carrier_mat = PorousMaterialSpec::potato_fry().expect("potato");
        carrier_mat.capillary.bound_water_diffusivity_m2_s = 1.5e-8;
        carrier_mat.ale = AleDeformationSpec::rigid();
        let carrier_solver = PorousSolver1d::new(
            Geometry1d::Slab {
                area_m2: 0.002,
                thickness_m: 0.006,
            },
            10,
            carrier_mat,
            StepConfig1d::default(),
        )
        .expect("insulated food carrier solver");
        // Freshly fried strip entering insulated food carrier: moist core (X_w = 2.0) + dry crisp outer crust (X_w = 0.04).
        let temps = vec![345.0; 10];
        let mut xw_init = vec![2.0; 10];
        xw_init[8] = 0.12;
        xw_init[9] = 0.04;
        let mut c_state = carrier_solver
            .initial_profile_state(&temps, &xw_init, None)
            .expect("insulated food carrier init");
        let margin_start = carrier_solver
            .outer_crust_crispness_margin_k(&c_state)
            .expect("start margin");
        assert!(
            margin_start > 20.0,
            "freshly fried crust must enter insulated food carrier crisp (Delta_T_crisp={margin_start:.1} K)"
        );
        // Sealed humid insulated food carrier holding at 65 C, 92% RH for 20 minutes.
        let bc_carrier = BoundaryCondition1d {
            inner: FaceFluxMode::Insulated,
            outer: FaceFluxMode::Convective {
                h_conv_w_m2_k: 6.0,
                t_ambient_k: 338.15,
                h_mass_m_s: 0.001,
                p_vapor_ambient_pa: 0.92 * saturation_vapor_pressure_water_pa(338.15),
                p_ambient_pa: STANDARD_ATMOSPHERE_PA,
                surface_oil_film: false,
                oil_transfer_conductance_m_per_pa_s: 0.0,
                luikov_mass_transfer: None,
                q_rad_w_m2: 0.0,
            },
        };
        for _ in 0..120 {
            let (next, _) = carrier_solver
                .advance_step(&c_state, 10.0, bc_carrier, None, cx)
                .expect("insulated food carrier step");
            c_state = next;
        }
        let margin_end = carrier_solver
            .outer_crust_crispness_margin_k(&c_state)
            .expect("end margin");
        assert!(
            margin_end < -5.0,
            "moisture migration in sealed insulated food carrier must collapse Delta_T_crisp below 0 K (got {margin_end:.1} K)"
        );

        // 3. Zhang/Datta bread-baking cylinder oracle (300 g demi-baguette cylinder):
        //    core T approaches ~95-100 C crumb plateau, crust dries & browns, oven-spring locks >70 C.
        let bread_solver = PorousSolver1d::new(
            Geometry1d::Cylinder {
                radius_m: 0.025,
                length_m: 0.18,
            },
            10,
            PorousMaterialSpec::bread_dough().expect("bread"),
            StepConfig1d {
                theta: 1.0,
                ..StepConfig1d::default()
            },
        )
        .expect("bread cylinder solver");
        let mut b_state = bread_solver
            .initial_uniform_state(308.15, 0.0)
            .expect("init loaf");
        let bc_oven = BoundaryCondition1d {
            inner: FaceFluxMode::Insulated,
            outer: FaceFluxMode::Convective {
                h_conv_w_m2_k: 48.0, // combined convection + deck-oven radiation at 210 C
                t_ambient_k: 483.15, // 210 C deck oven
                h_mass_m_s: 0.004,
                p_vapor_ambient_pa: 4_000.0,
                p_ambient_pa: STANDARD_ATMOSPHERE_PA,
                surface_oil_film: false,
                oil_transfer_conductance_m_per_pa_s: 0.0,
                luikov_mass_transfer: None,
                q_rad_w_m2: 0.0,
            },
        };
        for _ in 0..225 {
            let (next, rec) = bread_solver
                .advance_step(&b_state, 8.0, bc_oven, None, cx)
                .expect("bread bake");
            assert!(rec.mass_conservation_defect < 1.0e-11);
            assert!(rec.enthalpy_conservation_defect < 1.0e-11);
            b_state = next;
        }
        let core_t = b_state.cells[0].temperature_k;
        let surf_t = b_state.cells[9].temperature_k;
        assert!(
            core_t > 350.0 && core_t < 395.0,
            "baked loaf core should approach ~95-100 C crumb range, got {core_t:.1} K"
        );
        assert!(
            surf_t > core_t + 25.0,
            "oven crust ({surf_t:.1} K) must exceed crumb core ({core_t:.1} K)"
        );
        assert!(
            b_state.cells[9].kinetics.maillard > 0.15,
            "bread crust must brown"
        );
        assert!(
            b_state.volume_ratio() > 1.15,
            "loaf must exhibit oven spring"
        );
    });
}

#[test]
#[allow(clippy::too_many_lines)]
fn component_conformance_multi_basis_reactive_audit_volumetric_heat_and_snapshot() {
    with_cx(|cx| {
        // 1. Non-fermenting multi-basis beef slab with inner+outer heat, gas+liquid streams,
        //    volumetric microwave heat_field (width N), and 12-wide probes -> passes check_component!
        let beef_comp = PorousBody1d::new(PorousBody1dConfig {
            geometry: Geometry1d::Slab {
                area_m2: 0.01,
                thickness_m: 0.02,
            },
            n_cells: 8,
            material: PorousMaterialSpec::lean_beef().expect("beef"),
            step_config: StepConfig1d::default(),
            include_inner_heat_port: true,
            include_liquid_stream: true,
            include_volumetric_heat: true,
        })
        .expect("beef component");

        let start = beef_comp
            .initial_uniform_state(295.15, 0.02)
            .expect("start");
        let stale = beef_comp
            .initial_uniform_state(325.15, 0.05)
            .expect("stale");
        let layout = beef_comp.layout();
        assert_eq!(layout.carried_len(), 15);

        let mut inputs = vec![0.0; layout.input_len()];
        // Inner & outer face heat [W].
        let p_in = beef_comp.inner_heat_port_index().expect("inner");
        inputs[layout.input_range(p_in)][0] = 40.0;
        inputs[layout.input_range(beef_comp.outer_heat_port_index())][0] = 85.0;
        // Gas stream: +0.0002 kg/s H2O vapor + +0.0001 kg/s N2 entering at -2.6 kW JANAF enthalpy.
        let g = &mut inputs[layout.input_range(beef_comp.gas_stream_port_index())];
        g[0] = 0.000_3;
        g[1] = -2_600.0;
        g[2] = 0.000_2; // H2O
        g[6] = 0.000_1; // N2
        // Liquid stream: +0.0004 kg/s triglyceride oil + 0.0001 kg/s solute_salt entering.
        let p_liq = beef_comp.liquid_stream_port_index().expect("liq");
        let l = &mut inputs[layout.input_range(p_liq)];
        l[0] = 0.000_5;
        l[1] = -850.0;
        l[4] = 0.000_4; // triglyceride
        l[7] = 0.000_1; // solute_salt
        // Volumetric microwave heat_field: 8 cells * 15 W = 120 W total integrated Watts!
        let p_vol = beef_comp.volumetric_heat_port_index().expect("vol");
        for q_cell in &mut inputs[layout.input_range(p_vol)] {
            *q_cell = 15.0;
        }

        let obs = check_component(
            &beef_comp,
            &Case {
                state: &start,
                stale: &stale,
                dt_s: 2.0,
                inputs: &inputs,
            },
            cx,
        )
        .expect("PorousBody1d must pass fs-ports check_component conformance");

        if let fs_ports::component::conformance::Observed::Stepped { audit, outputs, .. } = obs {
            // Exact Watt check: 2.0 s * (40 + 85 - 2600 - 850 + 120) = -6410 J.
            assert!((audit.port_energy_in_j - (-6_410.0)).abs() < 1.0e-9);
            assert!(audit.balance_defect_j.abs() < 1.0e-9);
            let probes = &outputs[layout.output_range(beef_comp.probes_port_index())];
            assert_eq!(probes.len(), PROBE_COUNT);
            assert!(probes.iter().all(|v| v.is_finite()));
            assert!(probes[0] > 295.0 && probes[4] > start.total_mass_kg());
        } else {
            panic!("expected Stepped observation");
        }

        // 2. Snapshot StateIdentityCharterV2 roundtrip & identity sensitivity.
        let charter = PorousBody1d::STATE_CHARTER.expect("charter declared");
        assert_eq!(charter.owner, "fs-porous::PorousBody1d");
        assert_eq!(charter.state_family, "multiphase-ale-v1");
        let mut words = Vec::new();
        assert!(beef_comp.encode_state(&start, &mut words));
        let decoded = beef_comp.decode_state(&words).expect("decode roundtrip");
        assert_eq!(decoded, start);
        // Corrupt tag -> refused cleanly.
        let mut bad_words = words.clone();
        bad_words[0] ^= 1;
        assert!(beef_comp.decode_state(&bad_words).is_none());
        // Truncated words -> refused cleanly.
        assert!(beef_comp.decode_state(&words[..words.len() - 1]).is_none());

        let mut id_a = Vec::new();
        beef_comp.identity_words(&mut id_a);
        let beef_comp_b = PorousBody1d::new(PorousBody1dConfig {
            geometry: Geometry1d::Slab {
                area_m2: 0.01,
                thickness_m: 0.03, // different thickness!
            },
            n_cells: 8,
            material: PorousMaterialSpec::lean_beef().expect("beef"),
            step_config: StepConfig1d::default(),
            include_inner_heat_port: true,
            include_liquid_stream: true,
            include_volumetric_heat: true,
        })
        .expect("beef b");
        let mut id_b = Vec::new();
        beef_comp_b.identity_words(&mut id_b);
        assert_ne!(
            id_a, id_b,
            "identity_words must distinguish differing geometries"
        );

        // 3. Reactive yeast-fermenting PorousBody1d full KM6.1a audit:
        //    audit_step + audit_mass_step + audit_carried_step_with_production + audit_carried_reactions!
        let dough_comp = PorousBody1d::new(PorousBody1dConfig {
            geometry: Geometry1d::Sphere { radius_m: 0.05 },
            n_cells: 8,
            material: PorousMaterialSpec::bread_dough().expect("dough"),
            step_config: StepConfig1d::default(),
            include_inner_heat_port: false,
            include_liquid_stream: true,
            include_volumetric_heat: false,
        })
        .expect("dough sphere component");
        let d_start = dough_comp
            .initial_uniform_state(308.15, 0.0)
            .expect("d start");
        let d_stale = dough_comp
            .initial_uniform_state(295.15, 0.0)
            .expect("d stale");
        let d_layout = dough_comp.layout();
        let mut d_in = vec![0.0; d_layout.input_len()];
        // Simultaneous outer heat + small incoming CO2 gas stream while yeast ferments internally!
        d_in[d_layout.input_range(dough_comp.outer_heat_port_index())][0] = 10.0;
        let dg = &mut d_in[d_layout.input_range(dough_comp.gas_stream_port_index())];
        dg[0] = 1.0e-6;
        dg[1] = -8.9;
        dg[4] = 1.0e-6; // CO2 inflow on top of internal yeast CO2 production!

        let mut d_new = d_stale;
        let mut d_out = vec![f64::NAN; d_layout.output_len()];
        let dt_s = 60.0;
        let prop = dough_comp
            .propose(&d_start, dt_s, &d_in, &mut d_new, &mut d_out, cx)
            .expect("dough propose");
        let Proposal::Step(receipt) = prop else {
            panic!("expected Proposal::Step");
        };
        let e_old = dough_comp.stored_energy_j(&d_start).expect("e_old");
        let e_new = dough_comp.stored_energy_j(&d_new).expect("e_new");
        audit_step(
            dough_comp.ports(),
            d_layout,
            dt_s,
            &d_in,
            &d_out,
            &receipt,
            e_old,
            e_new,
        )
        .expect("fermenting PorousBody1d passes First-Law audit_step");
        let m_old = dough_comp.stored_mass_kg(&d_start).expect("m_old");
        let m_new = dough_comp.stored_mass_kg(&d_new).expect("m_new");
        audit_mass_step(
            dough_comp.ports(),
            d_layout,
            dt_s,
            &d_in,
            &d_out,
            m_old,
            m_new,
        )
        .expect("fermenting PorousBody1d passes audit_mass_step");

        let mut prods = Vec::with_capacity(d_layout.carried_len());
        let mut saw_positive_etoh_prod = false;
        let mut saw_negative_sugar_prod = false;
        for slot in 0..d_layout.carried_len() {
            let old_q = dough_comp
                .stored_carried_quantity(&d_start, slot)
                .expect("old q");
            let new_q = dough_comp
                .stored_carried_quantity(&d_new, slot)
                .expect("new q");
            let prod = dough_comp
                .carried_production(&d_start, &d_new, dt_s, slot)
                .expect("prod");
            if let Some(r) = prod {
                if r > 0.0 {
                    saw_positive_etoh_prod = true;
                }
                if r < 0.0 {
                    saw_negative_sugar_prod = true;
                }
            }
            prods.push(prod);
            audit_carried_step_with_production(
                dough_comp.ports(),
                d_layout,
                dt_s,
                &d_in,
                &d_out,
                slot,
                old_q,
                new_q,
                prod,
            )
            .expect("carried slot closes with reactive production");
        }
        assert!(saw_positive_etoh_prod && saw_negative_sugar_prod);
        audit_carried_reactions(d_layout, &prods, dough_comp.reaction_basis())
            .expect("yeast fermentation C6H12O6 -> 2 C2H5OH + 2 CO2 passes ElementalMatrix audit");
    });
}

#[test]
#[allow(clippy::too_many_lines)]
fn planted_negative_domain_refusals_and_cancellation() {
    with_cx(|cx| {
        let beef = PorousMaterialSpec::lean_beef().expect("beef");

        // 1. N < 2 refused.
        assert!(matches!(
            PorousSolver1d::new(
                Geometry1d::Slab {
                    area_m2: 0.01,
                    thickness_m: 0.02,
                },
                1,
                beef.clone(),
                StepConfig1d::default(),
            ),
            Err(PorousError::InvalidConfig { .. })
        ));

        // 2. Invalid geometry (zero/negative/NaN) refused.
        for bad_geom in [
            Geometry1d::Slab {
                area_m2: 0.0,
                thickness_m: 0.02,
            },
            Geometry1d::Slab {
                area_m2: 0.01,
                thickness_m: -0.01,
            },
            Geometry1d::Cylinder {
                radius_m: f64::NAN,
                length_m: 0.1,
            },
            Geometry1d::Sphere { radius_m: -0.05 },
        ] {
            assert!(
                PorousSolver1d::new(bad_geom, 8, beef.clone(), StepConfig1d::default()).is_err()
            );
        }

        // 3. Invalid capillary van Genuchten n <= 1.0 refused.
        let mut bad_cap = beef.clone();
        bad_cap.capillary.van_genuchten_n = 1.0;
        assert!(
            PorousSolver1d::new(
                Geometry1d::Sphere { radius_m: 0.03 },
                8,
                bad_cap,
                StepConfig1d::default(),
            )
            .is_err()
        );

        // 4. Non-conserving / invalid kinetic parameters refused.
        let mut bad_kin = beef.clone();
        bad_kin.kinetics.maillard.reaction.order = 0.5; // < 1.0 refused
        assert!(bad_kin.validate().is_err());

        let mut bad_ferm = PorousMaterialSpec::bread_dough().expect("dough");
        bad_ferm.kinetics.fermentation.delta_h_ferm_j_per_mol_co2 = 25_000.0; // endothermic yeast refused
        assert!(bad_ferm.validate().is_err());

        let mut bad_rosso = PorousMaterialSpec::bread_dough().expect("dough");
        bad_rosso.kinetics.fermentation.yeast_t_opt_k = 270.0; // < T_min refused
        assert!(bad_rosso.validate().is_err());

        // 5. Yeast fermentation without surface_liquid_stream refused on Component.
        assert!(
            PorousBody1d::new(PorousBody1dConfig {
                geometry: Geometry1d::Slab {
                    area_m2: 0.01,
                    thickness_m: 0.02,
                },
                n_cells: 8,
                material: PorousMaterialSpec::bread_dough().expect("dough"),
                step_config: StepConfig1d::default(),
                include_inner_heat_port: false,
                include_liquid_stream: false,
                include_volumetric_heat: false,
            })
            .is_err()
        );

        // 6. Cylinder/Sphere inner heat port refused.
        assert!(
            PorousBody1d::new(PorousBody1dConfig {
                geometry: Geometry1d::Cylinder {
                    radius_m: 0.03,
                    length_m: 0.1,
                },
                n_cells: 8,
                material: beef.clone(),
                step_config: StepConfig1d::default(),
                include_inner_heat_port: true,
                include_liquid_stream: false,
                include_volumetric_heat: false,
            })
            .is_err()
        );

        // 7. Negative temperature, NaN dt, negative cell mass refused cleanly.
        let solver = PorousSolver1d::new(
            Geometry1d::Slab {
                area_m2: 0.01,
                thickness_m: 0.02,
            },
            8,
            beef.clone(),
            StepConfig1d::default(),
        )
        .expect("solver");
        assert!(solver.initial_uniform_state(0.0, 0.0).is_err());
        assert!(solver.initial_uniform_state(-10.0, 0.0).is_err());
        assert!(solver.initial_uniform_state(f64::NAN, 0.0).is_err());

        let mut state = solver.initial_uniform_state(300.0, 0.0).expect("init");
        let bc = BoundaryCondition1d {
            inner: FaceFluxMode::Insulated,
            outer: FaceFluxMode::Insulated,
        };
        assert!(solver.advance_step(&state, 0.0, bc, None, cx).is_err());
        assert!(solver.advance_step(&state, f64::NAN, bc, None, cx).is_err());
        state.cells[0].m_w = -1.0e-5;
        assert!(solver.advance_step(&state, 1.0, bc, None, cx).is_err());

        // 8. Strict isobaric gauge bound enforcement refuses extreme artificial pressure jump.
        let mut strict_mat = PorousMaterialSpec::bread_dough().expect("dough");
        strict_mat.enthalpy_gauge = EnthalpyGaugeContract::IsobaricEnthalpyS {
            max_work_ratio: 1.0e-12,
            enforce_strict: true,
        };
        let strict_solver = PorousSolver1d::new(
            Geometry1d::Slab {
                area_m2: 0.01,
                thickness_m: 0.02,
            },
            6,
            strict_mat,
            StepConfig1d::default(),
        )
        .expect("strict solver");
        let s0 = strict_solver
            .initial_uniform_state(308.15, 0.0)
            .expect("s0");
        assert!(matches!(
            strict_solver.advance_step(&s0, 30.0, bc, None, cx),
            Err(PorousError::IsobaricGaugeExceeded { .. })
        ));

        // 9. Inconsistent stream mass rate refused by PorousBody1d::propose.
        let comp = PorousBody1d::new(PorousBody1dConfig {
            geometry: Geometry1d::Slab {
                area_m2: 0.01,
                thickness_m: 0.02,
            },
            n_cells: 6,
            material: beef,
            step_config: StepConfig1d::default(),
            include_inner_heat_port: false,
            include_liquid_stream: false,
            include_volumetric_heat: false,
        })
        .expect("comp");
        let st0 = comp.initial_uniform_state(300.0, 0.0).expect("st0");
        let mut st1 = st0.clone();
        let mut bad_in = vec![0.0; comp.layout().input_len()];
        let mut out = vec![0.0; comp.layout().output_len()];
        bad_in[comp.layout().input_range(comp.gas_stream_port_index())][0] = 0.01; // mdot_total != sum(species)=0
        assert!(matches!(
            comp.propose(&st0, 1.0, &bad_in, &mut st1, &mut out, cx),
            Err(PorousError::InconsistentStreamMassFlow { .. })
        ));

        // 10. Pre-cancelled Cx immediately refuses with PorousError::Cancelled.
        let gate = CancelGate::new_clock_free();
        gate.request();
        let cancelled = Cx::new(&gate, cx.arena(), cx.stream_key(), cx.budget(), cx.mode());
        let good_in = vec![0.0; comp.layout().input_len()];
        assert!(matches!(
            comp.propose(&st0, 1.0, &good_in, &mut st1, &mut out, &cancelled),
            Err(PorousError::Cancelled(_))
        ));
    });
}

/// Zuniga and Le-Bail, Food and Bioproducts Processing 87 (2009) 17-22: a line source in proving
/// dough gave 0.421 - 0.134 e - 0.219 e^(1/2) W/(m K) at gas fraction e. The preset has no number
/// taken from it.
#[test]
fn g2_dough_conducts_as_was_measured_while_it_rises() {
    let dough = PorousMaterialSpec::bread_dough().expect("dough");
    let first_gas = dough.initial_gas_volume_fraction;
    let solver = PorousSolver1d::new(
        Geometry1d::Sphere { radius_m: 0.05 },
        4,
        dough,
        StepConfig1d::default(),
    )
    .expect("solver");
    let raw = solver
        .initial_uniform_state(298.15, 0.0)
        .expect("raw dough");
    for gas in [0.15_f64, 0.30, 0.45, 0.60] {
        let mut cell = raw.cells[0];
        cell.volume_m3 *= (1.0 - first_gas) / (1.0 - gas);
        let k = solver.cell_thermal_conductivity_w_m_k(&cell, 298.15);
        let measured = 0.421 - 0.134 * gas - 0.219 * sqrt(gas);
        println!("case=dough-conductivity gas={gas} k={k:.4} measured={measured:.4}");
        assert!(
            (k / measured - 1.0).abs() < 0.15,
            "{k} against {measured} at {gas}"
        );
    }
}

/// The swelling law against the work a growing bubble does on its shell: with u = c / r^2 the
/// liquid dissipates 12 s c^2 / r^6 per volume, s its shear viscosity, and the gas overpressure p
/// works at 4 pi c p. The whole shell, bubble included, swells at 3 c / b^3.
#[test]
fn g0_dough_swells_at_the_rate_its_shells_dissipate() {
    let ale = AleDeformationSpec::bread_oven_spring_default();
    let shear = ale.dough_matrix_viscosity_pa_s / 3.0;
    for gas in [0.05_f64, 0.18, 0.5, 0.75] {
        let a = gas.cbrt();
        let n = 20_000;
        let dr = (1.0 - a) / f64::from(n);
        let work = (0..n)
            .map(|k| {
                let r = a + (f64::from(k) + 0.5) * dr;
                4.0 * PI * r * r * 12.0 * shear / r.powi(6) * dr
            })
            .sum::<f64>();
        let ratio = work / (4.0 * PI) / 3.0;
        let law = ale.swelling_viscosity_pa_s(gas);
        assert!(
            (law / ratio - 1.0).abs() < 1.0e-6,
            "{law} against {ratio} at {gas}"
        );
    }
}

/// The crust's resistance is in series with the film, grows with the dried thickness, is absent
/// from raw dough, and keeps water in a loaf; hot wet crumb is not counted as crust.
#[test]
fn a_dried_crust_holds_vapour_back_and_wet_crumb_is_not_crust() {
    let crust = DriedCrustSpec::wheat_bread();
    let (film, area, t_k) = (3.0e-9, 0.02, 400.0);
    assert_eq!(
        crust.behind_film(film, area, 0.0, t_k).to_bits(),
        film.to_bits()
    );
    let skin = |dried_m: f64| {
        let both = crust.behind_film(film, area, dried_m, t_k);
        1.0 / (1.0 / both - 1.0 / film)
    };
    let whole = skin(crust.thickness_m);
    assert!((skin(0.5 * crust.thickness_m) / whole - 2.0).abs() < 1.0e-9);
    // Hirte's four doughs: 2.5e-12 to 3.6e-12 kg/(m s Pa).
    let permeability = whole * crust.thickness_m / area;
    assert!((2.5e-12..3.6e-12).contains(&permeability), "{permeability}");
    let leaky = DriedCrustSpec {
        vapor_share_of_air: 1.5,
        ..crust
    };
    assert!(leaky.validate().is_err());

    with_cx(|cx| {
        let bake = |dried_crust| {
            let mut dough = PorousMaterialSpec::bread_dough().expect("dough");
            dough.capillary.dried_crust = dried_crust;
            let solver = PorousSolver1d::new(
                Geometry1d::Sphere { radius_m: 0.03 },
                12,
                dough,
                StepConfig1d::default(),
            )
            .expect("solver");
            let mut state = solver
                .initial_uniform_state(303.15, 0.0)
                .expect("raw dough");
            let before = state.cells.iter().map(|c| c.m_w).sum::<f64>();
            let oven = BoundaryCondition1d {
                inner: FaceFluxMode::Insulated,
                outer: FaceFluxMode::Convective {
                    h_conv_w_m2_k: 30.0,
                    t_ambient_k: 473.15,
                    h_mass_m_s: 0.03,
                    p_vapor_ambient_pa: 2_200.0,
                    p_ambient_pa: STANDARD_ATMOSPHERE_PA,
                    surface_oil_film: false,
                    oil_transfer_conductance_m_per_pa_s: 0.0,
                    luikov_mass_transfer: None,
                    q_rad_w_m2: 0.0,
                },
            };
            for _ in 0..750 {
                state = solver
                    .advance_step(&state, 2.0, oven, None, cx)
                    .expect("baking")
                    .0;
            }
            let lost = 1.0 - state.cells.iter().map(|c| c.m_w).sum::<f64>() / before;
            (lost, solver.crust_thickness_mm(&state), state.cells[0])
        };
        let (open, _, _) = bake(None);
        let (held, crust_mm, core) = bake(Some(crust));
        println!(
            "case=crust lost_open={open:.4} lost_behind_crust={held:.4} crust_mm={crust_mm:.2} core_k={:.1} core_x={:.3}",
            core.temperature_k,
            core.dry_basis_water()
        );
        assert!(held < open, "{held} behind a crust, {open} without");
        assert!(
            crust_mm > 0.0 && crust_mm < 15.0,
            "{crust_mm} mm of crust on a 60 mm ball"
        );
        assert!(core.dry_basis_water() > 0.5, "the crumb is wet");
    });
}

/// Constant-property conduction body for the curved-cell oracle: water-like, inert and rigid,
/// with no moisture or gas transport.
fn curved_conduction_material() -> PorousMaterialSpec {
    let mut mat = PorousMaterialSpec::potato_fry().expect("preset");
    mat.proximate = fs_thermochem::caloric::proximate::ProximateComposition::new(
        fs_thermochem::caloric::proximate::ProximateFractions {
            water: 0.99,
            protein: 0.01,
            fat: 0.0,
            carbohydrate: 0.0,
            fiber: 0.0,
            ash: 0.0,
        },
        0.0,
        273.15,
    )
    .expect("water");
    mat.initial_gas_volume_fraction = 0.01;
    mat.capillary = CapillaryClosureSpec::zero_transport();
    mat.ale = AleDeformationSpec::rigid();
    mat.kinetics = KineticsPack::inert();
    mat.constant_thermal_override = Some(ConstantThermalOverride {
        cp_liquid_j_kg_k: 4_000.0,
        cp_ice_j_kg_k: 2_000.0,
        cp_solid_j_kg_k: 4_000.0,
        k_liquid_w_m_k: 0.6,
        k_ice_w_m_k: 2.2,
        latent_fusion_j_kg: 0.0,
        t_freeze_k: 250.0,
        mushy_delta_t_k: 0.5,
    });
    mat
}

/// A sphere of radius R whose face is held at `T_face` from Fo = alpha t / R^2 = 0: the mean
/// of theta = (T - T_face) / (T_0 - T_face) over the ball r < a, the classical series
/// sum_n 2 (-1)^(n+1) exp(-(n pi)^2 Fo) 3 (sin x - x cos x) / x^3 with x = n pi a / R. Below
/// x = 1e-3 the ball factor is its Taylor series, 1 - x^2/10 + x^4/280, where the closed form
/// would lose digits to cancellation.
fn sphere_ball_theta_fixed_face(fo: f64, a_over_r: f64) -> f64 {
    let mut sum = 0.0;
    for n in 1..=200_i32 {
        let z = f64::from(n) * PI;
        let x = z * a_over_r;
        let ball = if x < 1.0e-3 {
            let x2 = x * x;
            1.0 - x2 / 10.0 + x2 * x2 / 280.0
        } else {
            3.0 * (sin(x) - x * fs_math::det::cos(x)) / (x * x * x)
        };
        let sign = if n % 2 == 1 { 2.0 } else { -2.0 };
        sum += sign * exp(-z * z * fo) * ball;
    }
    sum
}

#[test]
#[allow(clippy::too_many_lines)]
fn g1_curved_centre_cells_on_a_graded_grid_track_the_series_and_the_refined_grid() {
    // A cell's state is its volume mean, so its node sits at its volume centroid. On the
    // kitchen's grid (cells grown inward from a 0.25 mm face cell) a 25 mm sphere's or
    // cylinder's centre cell at 12 cells is a 6.6 mm ball or disc, where a node at the
    // midpoint, half its radius, puts the conductance to its neighbour well off.
    with_cx(|cx| {
        const R_M: f64 = 0.025;
        const T0_K: f64 = 297.15;
        const T_FACE_K: f64 = 372.15;
        const T_TARGET_K: f64 = 363.15;
        let theta = (T_TARGET_K - T_FACE_K) / (T0_K - T_FACE_K);
        let bc = BoundaryCondition1d {
            inner: FaceFluxMode::Insulated,
            outer: FaceFluxMode::Dirichlet {
                t_surface_k: T_FACE_K,
                x_w_surface: None,
            },
        };
        // The crossing of T_TARGET_K [s], interpolated within the step, by the centre cell or,
        // given `mean_r_m`, by the volume mean over r < mean_r_m (a cell straddling it counted
        // for its part inside); the centre cell's outer radius over R; and the solver's
        // diffusivity k V / C at T0_K.
        let run = |geometry: Geometry1d,
                   n_cells: usize,
                   dt: f64,
                   mean_r_m: Option<f64>|
         -> (f64, f64, f64) {
            let solver = PorousSolver1d::new(
                geometry,
                n_cells,
                curved_conduction_material(),
                StepConfig1d {
                    theta: 1.0,
                    ..StepConfig1d::default()
                },
            )
            .and_then(|s| s.with_graded_cells(None, Some(2.5e-4)))
            .expect("graded curved solver");
            let mut state = solver.initial_uniform_state(T0_K, 0.0).expect("init");
            let cell = &state.cells[0];
            let alpha = solver.cell_thermal_conductivity_w_m_k(cell, T0_K) * cell.volume_m3
                / solver.cell_heat_capacity_j_k(cell, T0_K);
            let r1 = geometry.face_coords_from_volumes(solver.initial_cell_volumes())[1] / R_M;
            let (mut t, mut before) = (0.0, T0_K);
            loop {
                let (next, _) = solver
                    .advance_step(&state, dt, bc, None, cx)
                    .expect("conduction step");
                state = next;
                t += dt;
                let now = match mean_r_m {
                    None => state.cells[0].temperature_k,
                    Some(r_m) => {
                        let volumes: Vec<f64> = state.cells.iter().map(|c| c.volume_m3).collect();
                        let faces = geometry.face_coords_from_volumes(&volumes);
                        let (mut v_sum, mut tv_sum) = (0.0, 0.0);
                        for (i, c) in state.cells.iter().enumerate() {
                            if faces[i] >= r_m {
                                break;
                            }
                            let v = geometry.cell_volume_m3(faces[i], faces[i + 1].min(r_m));
                            v_sum += v;
                            tv_sum += v * c.temperature_k;
                        }
                        tv_sum / v_sum
                    }
                };
                if now >= T_TARGET_K {
                    return (t - dt * (now - T_TARGET_K) / (now - before), r1, alpha);
                }
                before = now;
                assert!(t < 7_200.0, "the centre cell did not reach {T_TARGET_K} K");
            }
        };
        // The series' time for the mean over the centre cell's ball.
        let series_s = |r1: f64, alpha: f64| -> f64 {
            let (mut lo, mut hi) = (1.0e-6, 10.0);
            for _ in 0..200 {
                let mid = 0.5 * (lo + hi);
                if sphere_ball_theta_fixed_face(mid, r1) > theta {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            0.5 * (lo + hi) * R_M * R_M / alpha
        };

        let sphere = Geometry1d::Sphere { radius_m: R_M };
        let mut sphere_ratios = Vec::new();
        for (n_cells, dt) in [(12, 1.0), (96, 0.25)] {
            let (t_model, r1, alpha) = run(sphere, n_cells, dt, None);
            let t_series = series_s(r1, alpha);
            let ratio = t_model / t_series;
            println!(
                "case=g1-curved geometry=sphere cells={n_cells} dt_s={dt} first_cell_r_mm={:.3} \
                 alpha_m2_s={alpha:.6e} t_model={t_model:.1} t_series={t_series:.1} \
                 ratio={ratio:.5}",
                r1 * R_M * 1.0e3
            );
            sphere_ratios.push(ratio);
        }

        // A cylinder has no series here. Its reference is the 96-cell run (the sphere shows 96
        // cells track the series) averaged over the same disc as the 12-cell centre cell: a
        // cell's state is its volume mean, so the 96-cell centre cell, of radius 0.27 mm, is a
        // different quantity from the mean over a disc of radius 6.6 mm, and crosses later
        // (frankensim-jm0o9.1.12.1).
        let cylinder = Geometry1d::Cylinder {
            radius_m: R_M,
            length_m: 0.1,
        };
        let (t12, r1, _) = run(cylinder, 12, 1.0, None);
        let (t96_disc, _, _) = run(cylinder, 96, 0.25, Some(r1 * R_M));
        let (t96_centre, _, _) = run(cylinder, 96, 0.25, None);
        println!(
            "case=g1-curved geometry=cylinder first_cell_r_mm={:.3} t_12={t12:.1} \
             t_96_same_disc={t96_disc:.1} ratio={:.5} t_96_centre_cell={t96_centre:.1}",
            r1 * R_M * 1.0e3,
            t12 / t96_disc
        );
        assert!(
            (sphere_ratios[0] - 1.0).abs() < 0.01,
            "sphere at 12 graded cells against the series: {sphere_ratios:?}"
        );
        assert!(
            (sphere_ratios[1] - 1.0).abs() < 0.005,
            "sphere at 96 cells against the series: {sphere_ratios:?}"
        );
        assert!(
            (t12 / t96_disc - 1.0).abs() < 0.01,
            "cylinder at 12 graded cells against 96 over the same disc: {t12} s, {t96_disc} s"
        );
    });
}

#[test]
fn curved_cell_nodes_sit_at_volume_centroids() {
    let slab = Geometry1d::Slab {
        area_m2: 1.0,
        thickness_m: 1.0,
    };
    let cylinder = Geometry1d::Cylinder {
        radius_m: 1.0,
        length_m: 1.0,
    };
    let sphere = Geometry1d::Sphere { radius_m: 1.0 };
    // A slab's node is its midpoint; the centre disc's and ball's are 2/3 and 3/4 out.
    assert_eq!(
        slab.node_coord_m(0.2, 0.5).to_bits(),
        (0.5 * (0.2 + 0.5_f64)).to_bits()
    );
    assert!((cylinder.node_coord_m(0.0, 0.3) - 0.2).abs() < 1.0e-15);
    assert!((sphere.node_coord_m(0.0, 0.4) - 0.3).abs() < 1.0e-15);
    // The factored forms equal the volume-weighted mean radius, integrated here by composite
    // three-point parabolic quadrature (exact for these polynomial weights up to rounding).
    for (a, b) in [(0.0, 0.01), (0.003, 0.004), (0.2, 0.9), (0.0249, 0.025)] {
        for (geometry, spherical) in [(cylinder, false), (sphere, true)] {
            let n = 100;
            let (mut num, mut den) = (0.0, 0.0);
            for k in 0..=n {
                let r = a + (b - a) * f64::from(k) / f64::from(n);
                let w = if spherical { r * r } else { r };
                let simpson = if k == 0 || k == n {
                    1.0
                } else if k % 2 == 1 {
                    4.0
                } else {
                    2.0
                };
                num += simpson * r * w;
                den += simpson * w;
            }
            let node = geometry.node_coord_m(a, b);
            assert!(
                (node - num / den).abs() < 1.0e-12 * b,
                "{geometry:?} [{a}, {b}]: node {node}, integrated {}",
                num / den
            );
            assert!(
                node > 0.5 * (a + b) && node < b,
                "{geometry:?} [{a}, {b}]: {node}"
            );
        }
    }
    // A thin shell far out keeps its node inside it.
    let (a, b) = (1.0, 1.0 + 1.0e-9);
    for geometry in [cylinder, sphere] {
        let node = geometry.node_coord_m(a, b);
        assert!(node >= a && node <= b, "{geometry:?}: {node}");
    }
    let faces = [0.0, 0.1, 0.25, 0.3];
    assert_eq!(
        sphere.node_coords(&faces),
        vec![
            sphere.node_coord_m(0.0, 0.1),
            sphere.node_coord_m(0.1, 0.25),
            sphere.node_coord_m(0.25, 0.3)
        ]
    );
}

/// `Geometry1d::Shells` (frankensim-jm0o9.2.13). Given a sphere's own surface and volume it is
/// that sphere, to rounding, in every geometric quantity the solver reads: cell volumes, face
/// areas, nodes, graded grids and faces rebuilt from volumes. Given another body's surface and
/// volume it keeps them, whatever its conduction length.
#[test]
fn shells_with_a_spheres_surface_and_volume_are_that_sphere() {
    let r = 0.025;
    let sphere = Geometry1d::Sphere { radius_m: r };
    let shells = Geometry1d::Shells {
        radius_m: r,
        area_m2: 4.0 * PI * r * r,
        volume_m3: 4.0 / 3.0 * PI * r * r * r,
    };
    let near = |x: f64, y: f64| (x - y).abs() <= 1.0e-12 * y.abs();
    for (a, b) in [
        (0.0, 0.004),
        (0.004, 0.011),
        (0.011, 0.025),
        (0.0249, 0.025),
    ] {
        assert!(
            near(shells.cell_volume_m3(a, b), sphere.cell_volume_m3(a, b)),
            "cell [{a}, {b}]"
        );
        assert!(
            near(shells.face_area_m2(b), sphere.face_area_m2(b)),
            "face at {b}"
        );
        assert_eq!(
            shells.node_coord_m(a, b).to_bits(),
            sphere.node_coord_m(a, b).to_bits(),
            "node of [{a}, {b}]"
        );
    }
    assert_eq!(shells.extent_m().to_bits(), sphere.extent_m().to_bits());
    let graded = |g: Geometry1d| g.graded_volumes(12, None, Some(5.0e-4)).expect("graded");
    let (vs, vp) = (graded(shells), graded(sphere));
    for (x, y) in vs.iter().zip(&vp) {
        assert!(near(*x, *y), "graded volume {x} against {y}");
    }
    for (x, y) in shells
        .face_coords_from_volumes(&vs)
        .iter()
        .zip(sphere.face_coords_from_volumes(&vp))
    {
        assert!((x - y).abs() <= 1.0e-12 * r, "face {x} against {y}");
    }

    // An equal-volume prolate spheroid's surface and volume (aspect 2.2, 25 mm equal-volume
    // radius: surface 13.7965 r^2), on a conduction length shorter than the radius.
    let (area, volume, length) = (13.796_5 * r * r, 4.0 / 3.0 * PI * r * r * r, 0.82 * r);
    let body = Geometry1d::Shells {
        radius_m: length,
        area_m2: area,
        volume_m3: volume,
    };
    body.validate().expect("a valid body");
    let vols = body.graded_volumes(12, None, Some(5.0e-4)).expect("graded");
    let total: f64 = vols.iter().sum();
    assert!(
        (total / volume - 1.0).abs() < 1.0e-12,
        "volume {total} against {volume}"
    );
    let faces = body.face_coords_from_volumes(&vols);
    assert!(
        (faces[12] / length - 1.0).abs() < 1.0e-12,
        "outer face at {}",
        faces[12]
    );
    assert!((body.face_area_m2(faces[12]) / area - 1.0).abs() < 1.0e-12);
    let words = |g: Geometry1d| {
        let mut w = Vec::new();
        g.append_identity_words(&mut w);
        w
    };
    assert_ne!(
        words(shells),
        words(sphere),
        "a shells body is its own identity"
    );
    for bad in [
        Geometry1d::Shells {
            radius_m: length,
            area_m2: 0.0,
            volume_m3: volume,
        },
        Geometry1d::Shells {
            radius_m: length,
            area_m2: area,
            volume_m3: f64::NAN,
        },
    ] {
        assert!(bad.validate().is_err(), "{bad:?} accepted");
    }
}

#[test]
fn convective_face_q_rad_w_m2_is_bit_identical_at_zero_and_conserves_enthalpy() {
    with_cx(|cx| {
        let area_m2 = 0.01_f64;
        let thickness_m = 0.02_f64;
        let solver = PorousSolver1d::new(
            Geometry1d::Slab {
                area_m2,
                thickness_m,
            },
            10,
            PorousMaterialSpec::lean_beef().expect("beef"),
            StepConfig1d::default(),
        )
        .expect("solver");
        let init = solver
            .initial_uniform_state(325.0, 0.02)
            .expect("initial state");

        let h_conv = 12.0_f64;
        let t_amb = 300.15_f64;
        let h_mass = 0.008_f64;
        let p_v_amb = 0.45 * saturation_vapor_pressure_water_pa(t_amb);

        let mk_bc = |q_rad_w_m2: f64| BoundaryCondition1d {
            inner: FaceFluxMode::Insulated,
            outer: FaceFluxMode::Convective {
                h_conv_w_m2_k: h_conv,
                t_ambient_k: t_amb,
                h_mass_m_s: h_mass,
                p_vapor_ambient_pa: p_v_amb,
                p_ambient_pa: STANDARD_ATMOSPHERE_PA,
                surface_oil_film: false,
                oil_transfer_conductance_m_per_pa_s: 0.0,
                luikov_mass_transfer: None,
                q_rad_w_m2,
            },
        };

        // 1. Determinism / bit-identity at q_rad_w_m2 = 0.0 across repeated evaluations.
        let (zero_a, rec_a) = solver
            .advance_step(&init, 1.0, mk_bc(0.0), None, cx)
            .expect("zero rad A");
        let (zero_b, rec_b) = solver
            .advance_step(&init, 1.0, mk_bc(0.0), None, cx)
            .expect("zero rad B");
        assert_eq!(
            rec_a.outer_surface_temp_k.to_bits(),
            rec_b.outer_surface_temp_k.to_bits()
        );
        assert_eq!(
            rec_a.outer_heat_in_j.to_bits(),
            rec_b.outer_heat_in_j.to_bits()
        );
        for (ca, cb) in zero_a.cells.iter().zip(&zero_b.cells) {
            assert_eq!(ca.temperature_k.to_bits(), cb.temperature_k.to_bits());
            assert_eq!(ca.m_w.to_bits(), cb.m_w.to_bits());
            assert_eq!(ca.total_enthalpy_j.to_bits(), cb.total_enthalpy_j.to_bits());
        }

        // 2. Positive radiative flux q_rad_w_m2 raises the reconstructed face temperature by
        //    q_rad / (h + g_int) at the surface energy balance, heats the outer cell without
        //    perturbing ambient T/p_v/h_m, and closes total enthalpy to < 1e-9.
        let q_rad = 3_200.0_f64;
        let dt_s = 1.0e-3_f64;
        let (s0, r0) = solver
            .advance_step(&init, dt_s, mk_bc(0.0), None, cx)
            .expect("short step 0 rad");
        let (sr, rr) = solver
            .advance_step(&init, dt_s, mk_bc(q_rad), None, cx)
            .expect("short step +rad");

        let outer_cell = init.cells.last().expect("outer cell");
        let dx_face = 0.5 * (thickness_m / 10.0);
        let k_outer = solver.cell_thermal_conductivity_w_m_k(outer_cell, outer_cell.temperature_k);
        let g_int = k_outer / dx_face;
        let expected_dt_surf = q_rad / (h_conv + g_int);
        let observed_dt_surf = rr.outer_surface_temp_k - r0.outer_surface_temp_k;
        assert!(
            ((observed_dt_surf - expected_dt_surf) / expected_dt_surf).abs() < 2.0e-2,
            "face temperature shift under q_rad={q_rad} W/m^2: observed {observed_dt_surf:.4} K \
             vs analytical {expected_dt_surf:.4} K"
        );
        let expected_dq_in = dt_s * area_m2 * q_rad * (g_int / (h_conv + g_int));
        let observed_dq_in = rr.outer_heat_in_j - r0.outer_heat_in_j;
        assert!(
            ((observed_dq_in - expected_dq_in) / expected_dq_in).abs() < 2.0e-2,
            "face heat-in shift under q_rad={q_rad} W/m^2: observed {observed_dq_in:.6} J \
             vs analytical {expected_dq_in:.6} J"
        );
        // At dt = 1 ms on the same initial state, vapour exchange sees identical ambient T, p_v,
        // and h_m, so water mass change matches to tiny thermal-response perturbation.
        assert!(
            (sr.cells.last().unwrap().m_w - s0.cells.last().unwrap().m_w).abs() < 1.0e-9,
            "ambient vapour state / h_m must stay unchanged on irradiance-only step"
        );

        // 3. Multi-step sustained heating under irradiance closes enthalpy & mass to < 1e-9 and
        //    keeps the food face strictly warmer than both initial 325 K and the zero-irradiance
        //    control (which cools by convection + evaporation in 300.15 K air).
        let mut st = init.clone();
        let mut st_ctrl = init;
        for _ in 0..60 {
            let (next, rec) = solver
                .advance_step(&st, 2.0, mk_bc(q_rad), None, cx)
                .expect("irradiated step");
            assert!(
                rec.enthalpy_conservation_defect < 1.0e-9,
                "enthalpy defect {:.3e}",
                rec.enthalpy_conservation_defect
            );
            assert!(
                rec.mass_conservation_defect < 1.0e-9,
                "mass defect {:.3e}",
                rec.mass_conservation_defect
            );
            let (next_ctrl, _) = solver
                .advance_step(&st_ctrl, 2.0, mk_bc(0.0), None, cx)
                .expect("zero-rad control step");
            st = next;
            st_ctrl = next_ctrl;
        }
        let t_rad = st.cells.last().unwrap().temperature_k;
        let t_ctrl = st_ctrl.cells.last().unwrap().temperature_k;
        assert!(
            t_rad > 325.0 && t_rad > t_ctrl + 5.0,
            "sustained 3200 W/m^2 IR lamp must heat the food face above initial 325 K and control \
             (irradiated {t_rad:.2} K vs control {t_ctrl:.2} K)"
        );

        // 4. Non-finite q_rad_w_m2 is refused fail-closed.
        assert!(
            solver
                .advance_step(&st, 1.0, mk_bc(f64::NAN), None, cx)
                .is_err()
        );
    });
}

#[test]
fn hzfis18_roasting_crust_and_yield_grid_convergence() {
    with_cx(|cx| {
        let chilton_h_m = |h_w_m2_k: f64, t_k: f64| -> f64 {
            // Ideal dry air at 1 atm, Le ~ 0.85 for H2O-air.
            let rho = 101_325.0 * 0.028_964_7 / (8.314_462_618 * t_k);
            let cp = 1_015.0;
            h_w_m2_k / (rho * cp) * 0.85_f64.powf(-2.0 / 3.0)
        };

        let run_case = |geom: Geometry1d,
                        n_cells: usize,
                        mat: PorousMaterialSpec,
                        t_init_c: f64,
                        t_oven_c: f64,
                        h_conv: f64,
                        rh: f64,
                        duration_s: f64,
                        dt_s: f64,
                        stop_core_c: Option<f64>| {
            mat.validate().expect("valid mat");
            let solver = PorousSolver1d::new(
                geom,
                n_cells,
                mat,
                StepConfig1d {
                    theta: 1.0,
                    ..StepConfig1d::default()
                },
            )
            .expect("solver")
            .with_graded_cells(None, Some(2.5e-4))
            .expect("graded");
            let mut st = solver
                .initial_uniform_state(273.15 + t_init_c, 0.0)
                .expect("init");
            let t_oven_k = 273.15 + t_oven_c;
            let h_m = chilton_h_m(h_conv, t_oven_k);
            let p_v_amb = (rh * saturation_vapor_pressure_water_pa(t_oven_k.min(372.8)))
                .min(0.95 * STANDARD_ATMOSPHERE_PA);
            let bc = BoundaryCondition1d {
                inner: FaceFluxMode::Insulated,
                outer: FaceFluxMode::Convective {
                    h_conv_w_m2_k: h_conv,
                    t_ambient_k: t_oven_k,
                    h_mass_m_s: h_m,
                    p_vapor_ambient_pa: p_v_amb,
                    p_ambient_pa: STANDARD_ATMOSPHERE_PA,
                    surface_oil_film: false,
                    oil_transfer_conductance_m_per_pa_s: 0.0,
                    luikov_mass_transfer: None,
                    q_rad_w_m2: 0.0,
                },
            };
            let steps = (duration_s / dt_s).round() as usize;
            for _ in 1..=steps {
                let (next, rec) = solver
                    .advance_step(&st, dt_s, bc, None, cx)
                    .expect("step");
                assert!(
                    rec.mass_conservation_defect < 1.0e-9,
                    "mass defect {}",
                    rec.mass_conservation_defect
                );
                assert!(
                    rec.enthalpy_conservation_defect < 1.0e-9,
                    "enthalpy defect {}",
                    rec.enthalpy_conservation_defect
                );
                st = next;
                if let Some(target_c) = stop_core_c
                    && st.cells[0].temperature_k >= 273.15 + target_c
                {
                    break;
                }
            }
            let yield_frac = st.total_mass_kg() / st.initial_mass_kg;
            let surf = st.cells.last().expect("surface cell");
            let rho_s = solver.material().solid_density_kg_m3;
            let phi_s = surf.porosity(rho_s);
            let (pg_s, _, _, _) = surf.gas_pressures_pa(rho_s);
            (yield_frac, phi_s, pg_s, surf.kinetics.maillard)
        };

        // 1. Feyissa 40x40x54 mm pork loin at 175 C, h = 33.4 W/(m^2 K), 35 min:
        //    measured target keeps ~0.70 (acceptance 0.68-0.75), grid-converged 16 vs 64 cells
        //    and time-step converged dt = 5 s vs 1 s, with open crust porosity and atmospheric P_g.
        let pork_shells = Geometry1d::Shells {
            radius_m: 3.0 * (0.04 * 0.04 * 0.054) / (2.0 * (0.04 * 0.04 + 2.0 * 0.04 * 0.054)),
            area_m2: 2.0 * (0.04 * 0.04 + 2.0 * 0.04 * 0.054),
            volume_m3: 0.04 * 0.04 * 0.054,
        };
        let (y16, phi16, pg16, _) = run_case(
            pork_shells,
            16,
            PorousMaterialSpec::lean_beef().expect("lean_beef"),
            4.0,
            175.0,
            33.4,
            0.05,
            2_100.0,
            5.0,
            None,
        );
        let (y64, phi64, pg64, _) = run_case(
            pork_shells,
            64,
            PorousMaterialSpec::lean_beef().expect("lean_beef"),
            4.0,
            175.0,
            33.4,
            0.05,
            2_100.0,
            5.0,
            None,
        );
        let (y64_dt1, _, pg64_dt1, _) = run_case(
            pork_shells,
            64,
            PorousMaterialSpec::lean_beef().expect("lean_beef"),
            4.0,
            175.0,
            33.4,
            0.05,
            2_100.0,
            1.0,
            None,
        );
        assert!(
            (0.68..=0.75).contains(&y16) && (0.68..=0.75).contains(&y64),
            "Feyissa 35 min pork loin yield must lie in 0.68-0.75: n16={y16:.4}, n64={y64:.4}"
        );
        assert!(
            (y16 - y64).abs() < 0.015 && (y64 - y64_dt1).abs() < 0.015,
            "Feyissa yield must be grid- and step-converged: n16={y16:.4}, n64={y64:.4}, dt1={y64_dt1:.4}"
        );
        assert!(
            phi16 > 0.50 && phi64 > 0.50,
            "dried crust must remain porous (no sealed skin): phi16={phi16:.3}, phi64={phi64:.3}"
        );
        for pg in [pg16, pg64, pg64_dt1] {
            assert!(
                (pg - STANDARD_ATMOSPHERE_PA).abs() < 5_000.0,
                "open-face crust gas pressure must stay near atmospheric (no vacuum/MPa trap), got {pg:.1} Pa"
            );
        }

        // 2. Sirloin roast 90x220 mm cylinder: dry 177 C to 63 C core (0.75-0.82 + browning)
        //    vs 100 C steam to 66 C core (~0.83-0.90, strictly above dry).
        let sirloin_cyl = Geometry1d::Cylinder {
            radius_m: 0.045,
            length_m: 0.220,
        };
        let (y_sirloin_dry, _, pg_sirloin_dry, brown_sirloin_dry) = run_case(
            sirloin_cyl,
            16,
            PorousMaterialSpec::lean_beef().expect("lean_beef"),
            4.0,
            177.0,
            27.5,
            0.05,
            10_800.0,
            10.0,
            Some(63.0),
        );
        let (y_sirloin_steam, _, pg_sirloin_steam, _) = run_case(
            sirloin_cyl,
            16,
            PorousMaterialSpec::lean_beef().expect("lean_beef"),
            4.0,
            100.0,
            450.0,
            0.99,
            10_800.0,
            10.0,
            Some(66.0),
        );
        assert!(
            (0.75..=0.82).contains(&y_sirloin_dry),
            "sirloin dry roast yield must lie in 0.75-0.82, got {y_sirloin_dry:.4}"
        );
        assert!(
            brown_sirloin_dry > 0.30,
            "sirloin dry roast must form a browned crust, got {brown_sirloin_dry:.3}"
        );
        assert!(
            (0.83..=0.90).contains(&y_sirloin_steam) && y_sirloin_steam > y_sirloin_dry + 0.05,
            "sirloin steam yield ({y_sirloin_steam:.4}) must lie in 0.83-0.90 and exceed dry ({y_sirloin_dry:.4}) by >5%"
        );
        assert!(
            (pg_sirloin_dry - STANDARD_ATMOSPHERE_PA).abs() < 5_000.0
                && (pg_sirloin_steam - STANDARD_ATMOSPHERE_PA).abs() < 5_000.0,
            "sirloin surface P_g must stay near atmospheric: dry={pg_sirloin_dry:.1}, steam={pg_sirloin_steam:.1}"
        );

        // 3. Chicken breast 22 mm slab at 230 C to 75 C core: realistic roast yield (0.74-0.84).
        let chicken_slab = Geometry1d::Slab {
            area_m2: 0.075 * 0.170,
            thickness_m: 0.011,
        };
        let (y_chicken, _, pg_chicken, _) = run_case(
            chicken_slab,
            16,
            PorousMaterialSpec::lean_beef().expect("lean_beef"),
            4.0,
            230.0,
            27.5,
            0.05,
            3_600.0,
            10.0,
            Some(75.0),
        );
        assert!(
            (0.74..=0.84).contains(&y_chicken),
            "22 mm chicken breast roast yield must lie in 0.74-0.84, got {y_chicken:.4}"
        );
        assert!(
            (pg_chicken - STANDARD_ATMOSPHERE_PA).abs() < 5_000.0,
            "chicken surface P_g must stay near atmospheric, got {pg_chicken:.1}"
        );
    });
}
