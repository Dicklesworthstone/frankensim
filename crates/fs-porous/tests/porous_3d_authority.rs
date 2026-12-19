//! Feature-gated `[F]` 2D/3D authority verification suite for `fs-porous`
//! (`KM1.2`, `required-features = ["porous-3d"]`).
//!
//! All meshes stay strictly `<= 8x8x8` (`<= 512` cells) for fast execution
//! (`< 5 s` on central RCH, honoring RULE 1.1).

use core::f64::consts::PI;
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_math::det::{exp, ln, sin, sqrt};
use fs_porous::solver1d::{
    ConstantThermalOverride, STANDARD_ATMOSPHERE_PA, saturation_vapor_pressure_water_pa,
};
use fs_porous::{
    AleDeformationSpec, AnisotropicDeformationSpec, AspectRatioBandConfig, BoundaryCondition1d,
    BoundaryCondition3d, CapillaryClosureSpec, CoupledPanPorous3dDriver, FaceFluxMode, Geometry1d,
    Geometry3d, KineticsPack, LuikovCouplingSpec, ModelFormRefusalThresholds, PROBE_COUNT_3D,
    PanSubstrate3dConfig, PorousBody3d, PorousBody3dConfig, PorousError, PorousMaterialSpec,
    PorousSolver1d, PorousSolver3d, StepConfig1d, StepConfig3d, extract_aspect_ratio_refusal_bands,
};
use fs_ports::component::conformance::{Case, check_component, check_stage_residual};
use fs_ports::component::{Component, StageResidual};
use std::time::Instant;

fn with_cx(f: impl FnOnce(&Cx<'_>)) {
    let gate = CancelGate::new_clock_free();
    let pool = ArenaPool::new(ArenaConfig::default());
    pool.scope(|arena| {
        f(&Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 1202,
                kernel_id: 3,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        ))
    });
}

#[test]
#[allow(clippy::too_many_lines)]
fn g0_3d_mass_and_formation_enthalpy_conservation_rigid_and_deforming() {
    with_cx(|cx| {
        // 1. Rigid 3D potato roasting/drying (4x4x4 = 64 cells) -> mass & enthalpy < 1e-10.
        let mut rigid_mat = PorousMaterialSpec::potato_fry().expect("potato");
        rigid_mat.ale = AleDeformationSpec::rigid();
        let rigid_solver = PorousSolver3d::new(
            Geometry3d::HexBox3d {
                lx_m: 0.04,
                ly_m: 0.04,
                lz_m: 0.02,
                nx: 4,
                ny: 4,
                nz: 4,
            },
            rigid_mat,
            AnisotropicDeformationSpec::uniaxial_1d_collapse(),
            StepConfig3d {
                theta: 1.0,
                ..StepConfig3d::default()
            },
        )
        .expect("rigid 3d solver");
        let mut r_state = rigid_solver
            .initial_uniform_state(295.15, 0.0)
            .expect("init rigid 3d");
        let bc_roast = BoundaryCondition3d::uniform_all_faces(FaceFluxMode::Convective {
            h_conv_w_m2_k: 45.0,
            t_ambient_k: 463.15,
            h_mass_m_s: 0.005,
            p_vapor_ambient_pa: 2_000.0,
            p_ambient_pa: STANDARD_ATMOSPHERE_PA,
            surface_oil_film: false,
            oil_transfer_conductance_m_per_pa_s: 0.0,
            luikov_mass_transfer: None,
            q_rad_w_m2: 0.0,
        });
        for _ in 0..25 {
            let (next, rec) = rigid_solver
                .advance_step(&r_state, 6.0, bc_roast, None, cx)
                .expect("rigid 3d step");
            assert!(
                rec.mass_conservation_defect < 1.0e-10,
                "rigid 3D mass defect {}",
                rec.mass_conservation_defect
            );
            assert!(
                rec.enthalpy_conservation_defect < 1.0e-10,
                "rigid 3D enthalpy defect {}",
                rec.enthalpy_conservation_defect
            );
            r_state = next;
        }
        // Corner must heat strictly hotter than core in 3D immersion roasting.
        let t_core = r_state.cells[rigid_solver.geometry().core_index()].temperature_k;
        let t_corner = r_state.cells[rigid_solver.geometry().corner_index()].temperature_k;
        assert!(
            t_corner > t_core + 10.0,
            "3D corner ({t_corner:.1} K) must exceed core ({t_core:.1} K)"
        );

        // 2. Anisotropically deforming 3D steak searing (4x4x5 = 80 cells):
        //    shrinkage + fiber curling + < 1e-10 conservation.
        let steak_mat = PorousMaterialSpec::lean_beef().expect("beef");
        let steak_solver = PorousSolver3d::new(
            Geometry3d::HexBox3d {
                lx_m: 0.12,
                ly_m: 0.08,
                lz_m: 0.025,
                nx: 4,
                ny: 4,
                nz: 5,
            },
            steak_mat,
            AnisotropicDeformationSpec::steak_fiber_default(),
            StepConfig3d {
                theta: 1.0,
                ..StepConfig3d::default()
            },
        )
        .expect("steak 3d solver");
        let mut s_state = steak_solver
            .initial_uniform_state(291.15, 0.0)
            .expect("init steak");
        let bc_sear = BoundaryCondition3d::pan_sear(
            FaceFluxMode::Convective {
                h_conv_w_m2_k: 900.0,
                t_ambient_k: 493.15, // 220 C hot skillet
                h_mass_m_s: 0.002,
                p_vapor_ambient_pa: 3_000.0,
                p_ambient_pa: STANDARD_ATMOSPHERE_PA,
                surface_oil_film: false,
                oil_transfer_conductance_m_per_pa_s: 0.0,
                luikov_mass_transfer: None,
                q_rad_w_m2: 0.0,
            },
            FaceFluxMode::Convective {
                h_conv_w_m2_k: 18.0,
                t_ambient_k: 310.15,
                h_mass_m_s: 0.002,
                p_vapor_ambient_pa: 1_500.0,
                p_ambient_pa: STANDARD_ATMOSPHERE_PA,
                surface_oil_film: false,
                oil_transfer_conductance_m_per_pa_s: 0.0,
                luikov_mass_transfer: None,
                q_rad_w_m2: 0.0,
            },
        );
        let mut last_curl = 0.0_f64;
        for _ in 0..30 {
            let (next, rec) = steak_solver
                .advance_step(&s_state, 5.0, bc_sear, None, cx)
                .expect("steak 3d step");
            assert!(
                rec.mass_conservation_defect < 1.0e-10,
                "deforming 3D mass defect {}",
                rec.mass_conservation_defect
            );
            assert!(
                rec.enthalpy_conservation_defect < 1.0e-10,
                "deforming 3D enthalpy defect {}",
                rec.enthalpy_conservation_defect
            );
            last_curl = rec.curling.curvature_1_per_m;
            s_state = next;
        }
        assert!(
            s_state.volume_ratio() < 0.99,
            "seared steak must shrink, got V/V0={}",
            s_state.volume_ratio()
        );
        assert!(
            last_curl > 0.0,
            "bottom-seared anisotropic steak must curl upward (kappa > 0), got {last_curl}"
        );

        // 3. 3D deep freezing with +9% Ice Ih expansion: S_g strictly > 0 and < 1e-10 conservation.
        let mut freeze_mat = PorousMaterialSpec::lean_beef().expect("beef");
        freeze_mat.initial_gas_volume_fraction = 0.025;
        freeze_mat.ale = AleDeformationSpec::freezing_enabled_default();
        freeze_mat.capillary = CapillaryClosureSpec::zero_transport();
        freeze_mat.kinetics = KineticsPack::inert();
        let freeze_solver = PorousSolver3d::new(
            Geometry3d::HexBox3d {
                lx_m: 0.03,
                ly_m: 0.03,
                lz_m: 0.02,
                nx: 3,
                ny: 3,
                nz: 4,
            },
            freeze_mat,
            AnisotropicDeformationSpec::isotropic_3d(),
            StepConfig3d::default(),
        )
        .expect("freeze 3d");
        let mut f_state = freeze_solver
            .initial_uniform_state(283.15, 0.0)
            .expect("init freeze 3d");
        let bc_blast = BoundaryCondition3d::uniform_all_faces(FaceFluxMode::Dirichlet {
            t_surface_k: 238.15,
            x_w_surface: None,
        });
        for _ in 0..30 {
            let (next, rec) = freeze_solver
                .advance_step(&f_state, 10.0, bc_blast, None, cx)
                .expect("freeze 3d step");
            assert!(rec.mass_conservation_defect < 1.0e-10);
            assert!(rec.enthalpy_conservation_defect < 1.0e-10);
            assert!(
                next.min_gas_saturation(freeze_solver.material().solid_density_kg_m3) > 0.0,
                "3D freezing must preserve S_g > 0"
            );
            f_state = next;
        }
        assert!(
            f_state.volume_ratio() > 1.02,
            "3D freezing must expand via Ice Ih (+9%), got V/V0={}",
            f_state.volume_ratio()
        );
    });
}

#[test]
#[allow(clippy::too_many_lines)]
fn g1_3d_collapses_to_1d_km1_1_and_2d_3d_order2_mesh_convergence() {
    with_cx(|cx| {
        // Part A: Exact 1D-collapse equivalence (< 1e-6) against KM1.1 PorousSolver1d
        // on a 3D slab (3x3x8) with adiabatic side walls and active top/bottom convection.
        let mat = PorousMaterialSpec::lean_beef().expect("beef");
        let solver_1d = PorousSolver1d::new(
            Geometry1d::Slab {
                area_m2: 0.06 * 0.06,
                thickness_m: 0.024,
            },
            8,
            mat.clone(),
            StepConfig1d {
                theta: 1.0,
                ..StepConfig1d::default()
            },
        )
        .expect("1d ref");
        let solver_3d = PorousSolver3d::new(
            Geometry3d::HexBox3d {
                lx_m: 0.06,
                ly_m: 0.06,
                lz_m: 0.024,
                nx: 3,
                ny: 3,
                nz: 8,
            },
            mat,
            AnisotropicDeformationSpec::uniaxial_1d_collapse(),
            StepConfig3d {
                theta: 1.0,
                ..StepConfig3d::default()
            },
        )
        .expect("3d collapse");

        let mut st_1d = solver_1d
            .initial_uniform_state(293.15, 0.0)
            .expect("init 1d");
        let mut st_3d = solver_3d
            .initial_uniform_state(293.15, 0.0)
            .expect("init 3d");
        let z_neg = FaceFluxMode::Convective {
            h_conv_w_m2_k: 450.0,
            t_ambient_k: 368.15,
            h_mass_m_s: 0.003,
            p_vapor_ambient_pa: 0.55 * saturation_vapor_pressure_water_pa(368.15),
            p_ambient_pa: STANDARD_ATMOSPHERE_PA,
            surface_oil_film: false,
            oil_transfer_conductance_m_per_pa_s: 0.0,
            luikov_mass_transfer: None,
            q_rad_w_m2: 0.0,
        };
        let z_pos = FaceFluxMode::Insulated;
        let bc_1d = BoundaryCondition1d {
            inner: z_neg,
            outer: z_pos,
        };
        let bc_3d = BoundaryCondition3d::adiabatic_sides(z_neg, z_pos);

        for _ in 0..20 {
            let (next_1d, _rec_1d) = solver_1d
                .advance_step(&st_1d, 6.0, bc_1d, None, cx)
                .expect("1d step");
            let (next_3d, rec_3d) = solver_3d
                .advance_step(&st_3d, 6.0, bc_3d, None, cx)
                .expect("3d step");
            assert!(rec_3d.mass_conservation_defect < 1.0e-10);
            assert!(rec_3d.enthalpy_conservation_defect < 1.0e-10);
            st_1d = next_1d;
            st_3d = next_3d;
        }
        let mut max_rel_t = 0.0_f64;
        let mut max_rel_xw = 0.0_f64;
        for k in 0..8 {
            let t1 = st_1d.cells[k].temperature_k;
            let x1 = st_1d.cells[k].dry_basis_water();
            for j in 0..3 {
                for i in 0..3 {
                    let c3 = &st_3d.cells[solver_3d.geometry().idx(i, j, k)];
                    max_rel_t = max_rel_t.max((c3.temperature_k - t1).abs() / t1);
                    max_rel_xw = max_rel_xw.max((c3.dry_basis_water() - x1).abs() / x1.max(1.0));
                }
            }
        }
        assert!(
            max_rel_t < 1.0e-6 && max_rel_xw < 1.0e-6,
            "3D adiabatic-side slab must collapse to KM1.1 1D < 1e-6: rel_T={max_rel_t:.3e}, rel_Xw={max_rel_xw:.3e}"
        );

        // Part B: 3D analytical separable Luikov coupled heat+moisture benchmark on [0, L]^3
        // proving strict order-2 spatial convergence + axis liveness across 2^3 -> 4^3 -> 8^3!
        let l_m = 0.06;
        let t_s = 320.0;
        let x_s = 0.20;
        let a_t = 12.0;
        let a_x = 0.04;
        let d_m = 4.0e-6;
        let delta_t = 0.002;
        let k_q = 0.45;
        let cp_s = 2_000.0;
        let t_end = 10.0;
        let kappa_1 = PI / l_m;
        let kappa_sq = 3.0 * kappa_1 * kappa_1;

        let ns = [2_usize, 4, 8];
        let mut t_errs = Vec::with_capacity(ns.len());
        let mut x_errs = Vec::with_capacity(ns.len());
        for &n in &ns {
            let mut lmat = PorousMaterialSpec::potato_fry().expect("base");
            lmat.initial_gas_volume_fraction = 0.005;
            lmat.capillary = CapillaryClosureSpec::zero_transport();
            lmat.ale = AleDeformationSpec::rigid();
            lmat.kinetics = KineticsPack::inert();
            lmat.luikov = LuikovCouplingSpec {
                enabled: true,
                moisture_diffusivity_m2_s: d_m,
                thermogradient_coeff_1_per_k: delta_t,
                phase_change_criterion: 0.0,
                latent_vaporization_j_kg: 2_260_000.0,
            };
            lmat.constant_thermal_override = Some(ConstantThermalOverride {
                cp_liquid_j_kg_k: 1.0e-3,
                cp_ice_j_kg_k: 1.0e-3,
                cp_solid_j_kg_k: cp_s,
                k_liquid_w_m_k: k_q,
                k_ice_w_m_k: k_q,
                latent_fusion_j_kg: 0.0,
                t_freeze_k: 200.0,
                mushy_delta_t_k: 1.0,
            });
            let geom = Geometry3d::HexBox3d {
                lx_m: l_m,
                ly_m: l_m,
                lz_m: l_m,
                nx: n,
                ny: n,
                nz: n,
            };
            let s3 = PorousSolver3d::new(
                geom,
                lmat,
                AnisotropicDeformationSpec::uniaxial_1d_collapse(),
                StepConfig3d {
                    theta: 0.5,
                    max_newton_iters: 12,
                    thermal_rel_tol: 1.0e-13,
                    krylov_restart: 24,
                    krylov_max_cycles: 16,
                    krylov_tol: 1.0e-13,
                },
            )
            .expect("luikov 3d");

            let n_tot = n * n * n;
            let mut t0 = vec![0.0; n_tot];
            let mut x0 = vec![0.0; n_tot];
            for k in 0..n {
                for j in 0..n {
                    for i in 0..n {
                        let c = geom.initial_cell_center(i, j, k);
                        let mode = sin(kappa_1 * c[0]) * sin(kappa_1 * c[1]) * sin(kappa_1 * c[2]);
                        let idx = geom.idx(i, j, k);
                        t0[idx] = t_s + a_t * mode;
                        x0[idx] = x_s + a_x * mode;
                    }
                }
            }
            let mut st = s3.initial_profile_state(&t0, &x0).expect("init 3d luikov");
            let c_vol =
                s3.thermo().cell_heat_capacity_j_k(&st.cells[0], t_s) / st.cells[0].volume_m3;
            let alpha_q = k_q / c_vol;
            let bc = BoundaryCondition3d::uniform_all_faces(FaceFluxMode::Dirichlet {
                t_surface_k: t_s,
                x_w_surface: Some(x_s),
            });
            let steps = 40;
            let dt = t_end / (steps as f64);
            for _ in 0..steps {
                let (next, rec) = s3.advance_step(&st, dt, bc, None, cx).expect("3d luikov");
                assert!(rec.mass_conservation_defect < 1.0e-10);
                assert!(rec.enthalpy_conservation_defect < 1.0e-10);
                st = next;
            }
            let e_q = exp(-kappa_sq * alpha_q * t_end);
            let e_m = exp(-kappa_sq * d_m * t_end);
            let amp_t = a_t * e_q;
            let amp_x = a_x * e_m + (d_m * delta_t / (alpha_q - d_m)) * a_t * (e_q - e_m);
            let mut t_l2 = 0.0;
            let mut x_l2 = 0.0;
            for k in 0..n {
                for j in 0..n {
                    for i in 0..n {
                        let c = geom.initial_cell_center(i, j, k);
                        let mode = sin(kappa_1 * c[0]) * sin(kappa_1 * c[1]) * sin(kappa_1 * c[2]);
                        let idx = geom.idx(i, j, k);
                        let dt_err = st.cells[idx].temperature_k - (t_s + amp_t * mode);
                        let dx_err = st.cells[idx].dry_basis_water() - (x_s + amp_x * mode);
                        t_l2 += dt_err * dt_err / (n_tot as f64);
                        x_l2 += dx_err * dx_err / (n_tot as f64);
                    }
                }
            }
            t_errs.push(sqrt(t_l2));
            x_errs.push(sqrt(x_l2));
        }
        for w in t_errs.windows(2) {
            assert!(w[1] < w[0], "3D T axis liveness failed: {t_errs:?}");
        }
        for w in x_errs.windows(2) {
            assert!(w[1] < w[0], "3D X_w axis liveness failed: {x_errs:?}");
        }
        let p_t = ln(t_errs[1] / t_errs[2]) / ln(2.0);
        let p_x = ln(x_errs[1] / x_errs[2]) / ln(2.0);
        assert!(
            p_t >= 1.85 && p_x >= 1.85,
            "3D coupled Luikov must achieve order-2 spatial convergence: p_T={p_t:.3} ({t_errs:?}), p_X={p_x:.3} ({x_errs:?})"
        );
    });
}

#[test]
#[allow(clippy::too_many_lines)]
fn component_and_stage_residual_conformance_with_krylov_pan_coupling() {
    with_cx(|cx| {
        // 1. PorousBody3d full fs-ports Component + StageResidual conformance + snapshot roundtrip.
        let body = PorousBody3d::new(PorousBody3dConfig {
            geometry: Geometry3d::HexBox3d {
                lx_m: 0.08,
                ly_m: 0.06,
                lz_m: 0.02,
                nx: 3,
                ny: 2,
                nz: 3,
            },
            material: PorousMaterialSpec::lean_beef().expect("beef"),
            anisotropic: AnisotropicDeformationSpec::steak_fiber_default(),
            step_config: StepConfig3d {
                theta: 0.5,
                ..StepConfig3d::default()
            },
            include_volumetric_heat: true,
        })
        .expect("porous body 3d");

        let start = body
            .initial_uniform_state(296.15, 0.0)
            .expect("init body 3d");
        let stale = body
            .initial_uniform_state(325.15, 0.0)
            .expect("stale body 3d");
        let mut inputs = vec![0.0; body.layout().input_len()];
        // Bottom pan flux + gentle top warming + volumetric heat.
        for slot in &mut inputs[body.layout().input_range(body.bottom_heat_port_index())] {
            *slot = 18.0;
        }
        for slot in &mut inputs[body.layout().input_range(body.top_heat_port_index())] {
            *slot = 2.0;
        }
        if let Some(p_vol) = body.volumetric_heat_port_index() {
            for slot in &mut inputs[body.layout().input_range(p_vol)] {
                *slot = 0.5;
            }
        }
        let case = Case {
            state: &start,
            stale: &stale,
            dt_s: 2.0,
            inputs: &inputs,
        };
        check_component(&body, &case, cx).expect("PorousBody3d passes check_component");

        // Solve stage unknowns and verify full StageResidual conformance (residual=0, jvp_z FD,
        // exact vjp_z transpose <bar_r, dr> + <bar_out, d_out> == <bar_z, dz>, accept == propose).
        let z_sol = body
            .solve_stage_unknowns(&start, case.dt_s, &inputs, cx)
            .expect("solve stage unknowns");
        check_stage_residual(&body, &case, &z_sol, 1.0e-5, 1.0e-5, cx)
            .expect("PorousBody3d passes check_stage_residual");

        // Durable snapshot charter & codec roundtrip + identity word sensitivity.
        let charter = PorousBody3d::STATE_CHARTER.expect("charter declared");
        assert_eq!(charter.owner, "fs-porous::PorousBody3d");
        assert_eq!(charter.state_family, "multiphase-ale-3d-v1");
        let mut words = Vec::new();
        assert!(body.encode_state(&start, &mut words));
        let decoded = body.decode_state(&words).expect("decode roundtrip");
        assert_eq!(decoded, start);
        assert!(body.decode_state(&words[..words.len() - 1]).is_none());

        let mut id_a = Vec::new();
        body.identity_words(&mut id_a);
        let body_alt = PorousBody3d::new(PorousBody3dConfig {
            geometry: Geometry3d::HexBox3d {
                lx_m: 0.08,
                ly_m: 0.06,
                lz_m: 0.02,
                nx: 3,
                ny: 2,
                nz: 3,
            },
            material: PorousMaterialSpec::lean_beef().expect("beef"),
            anisotropic: AnisotropicDeformationSpec::isotropic_3d(),
            step_config: StepConfig3d::default(),
            include_volumetric_heat: true,
        })
        .expect("alt body");
        let mut id_b = Vec::new();
        body_alt.identity_words(&mut id_b);
        assert_ne!(
            id_a, id_b,
            "identity_words must distinguish anisotropic spec"
        );

        // 2. Monolithic matrix-free Krylov coupling to a 3D heated cast-iron skillet (4x4 = 16
        //    interface DOFs, 64 food + 32 pan = 96 total unknowns, zero dense O(k^3) tearing).
        let steak_body = PorousBody3d::new(PorousBody3dConfig {
            geometry: Geometry3d::HexBox3d {
                lx_m: 0.12,
                ly_m: 0.08,
                lz_m: 0.025,
                nx: 4,
                ny: 4,
                nz: 4,
            },
            material: PorousMaterialSpec::lean_beef().expect("beef"),
            anisotropic: AnisotropicDeformationSpec::steak_fiber_default(),
            step_config: StepConfig3d {
                theta: 1.0,
                ..StepConfig3d::default()
            },
            include_volumetric_heat: false,
        })
        .expect("steak body");
        let driver =
            CoupledPanPorous3dDriver::new(steak_body, PanSubstrate3dConfig::cast_iron_skillet())
                .expect("coupled pan driver");
        let mut food_st = driver
            .body()
            .initial_uniform_state(290.15, 0.0)
            .expect("init steak");
        let mut pan_st = driver
            .initial_pan_state(473.15) // preheated 200 C cast-iron skillet
            .expect("init pan");
        let burner_flux = vec![15_000.0; 16]; // 15 kW/m^2 induction/gas burner flux
        let top_heat = vec![0.0; 16];
        let mut total_krylov = 0_usize;
        for _ in 0..15 {
            let (next_f, next_p, rec) = driver
                .advance_coupled_step(&food_st, &pan_st, 4.0, &burner_flux, &top_heat, cx)
                .expect("coupled pan step");
            assert_eq!(rec.interface_dofs, 16);
            assert_eq!(rec.total_unknowns, 96);
            assert!(
                rec.joint_energy_defect < 1.0e-10,
                "joint pan+food energy defect {}",
                rec.joint_energy_defect
            );
            assert!(rec.interface_heat_to_food_j > 0.0);
            total_krylov += rec.krylov_iters;
            food_st = next_f;
            pan_st = next_p;
        }
        assert!(total_krylov > 0, "Krylov FGMRES iterations must be nonzero");
        let t_bot = food_st.inner.cells[0].temperature_k;
        let t_top = food_st.inner.cells[food_st.inner.cells.len() - 1].temperature_k;
        assert!(
            t_bot > t_top + 25.0,
            "pan-seared bottom ({t_bot:.1} K) must strongly lead top ({t_top:.1} K)"
        );
        assert_eq!(driver.body().probes_port_index(), 3);
        let _ = PROBE_COUNT_3D;
    });
}

#[test]
fn aspect_ratio_1d_vs_3d_model_form_refusal_band_extraction() {
    with_cx(|cx| {
        let t0 = Instant::now();
        let mut mat = PorousMaterialSpec::potato_fry().expect("potato");
        mat.ale = AleDeformationSpec::rigid();
        let air_oven = FaceFluxMode::Convective {
            h_conv_w_m2_k: 42.0,
            t_ambient_k: 478.15, // 205 C convection oven
            h_mass_m_s: 0.006,
            p_vapor_ambient_pa: 2_000.0,
            p_ambient_pa: STANDARD_ATMOSPHERE_PA,
            surface_oil_film: false,
            oil_transfer_conductance_m_per_pa_s: 0.0,
            luikov_mass_transfer: None,
            q_rad_w_m2: 0.0,
        };
        let cfg = AspectRatioBandConfig {
            material: mat,
            anisotropic: AnisotropicDeformationSpec::isotropic_3d(),
            height_m: 0.024,
            aspect_ratios: vec![1.0, 2.0, 3.0, 5.0, 8.0, 10.0],
            nx: 5,
            ny: 5,
            nz: 5,
            duration_s: 240.0,
            dt_s: 12.0,
            initial_temp_k: 293.15,
            z_neg_bc: air_oven,
            z_pos_bc: air_oven,
            side_bc: air_oven,
            thresholds: ModelFormRefusalThresholds {
                max_abs_delta_t_core_k: 6.0,
                max_abs_delta_t_corner_k: 12.0,
                max_abs_delta_e_browning: 4.0,
                max_abs_delta_yield_ppm: 60_000.0,
            },
        };
        let report = extract_aspect_ratio_refusal_bands(&cfg, cx).expect("refusal band sweep");
        let elapsed_ms = t0.elapsed().as_millis();
        assert_eq!(report.samples.len(), 6);
        assert!(
            report.max_conservation_defect < 1.0e-10,
            "refusal-band sweep conservation defect {}",
            report.max_conservation_defect
        );

        let cube = report.samples[0]; // L/H = 1.0
        let slab = report.samples[5]; // L/H = 10.0
        eprintln!(
            "[KM1.2 refusal-band] elapsed_ms={elapsed_ms} cells={} max_defect={:.2e} critical_L_over_H={:?}",
            report.cells_per_3d_run,
            report.max_conservation_defect,
            report.critical_aspect_ratio_l_over_h
        );
        for s in &report.samples {
            eprintln!(
                "  L/H={:.1}: dT_core={:+.2} K dT_corner={:+.2} K dE={:+.2} dYield={:+.0} ppm escalate={}",
                s.aspect_ratio_l_over_h,
                s.delta_t_core_k,
                s.delta_t_corner_k,
                s.delta_e_browning,
                s.delta_yield_ppm,
                s.escalate_to_3d
            );
        }

        // Cube (L/H = 1) must have strictly stronger 3D core & corner over-heating and browning
        // than thin slab (L/H = 10), triggering 1D refusal/escalation!
        assert!(
            cube.delta_t_core_k > slab.delta_t_core_k + 5.0,
            "cube dT_core ({:.2} K) must exceed thin slab ({:.2} K)",
            cube.delta_t_core_k,
            slab.delta_t_core_k
        );
        assert!(
            cube.delta_t_corner_k > slab.delta_t_corner_k + 3.0,
            "cube dT_corner ({:.2} K) must exceed thin slab ({:.2} K)",
            cube.delta_t_corner_k,
            slab.delta_t_corner_k
        );
        assert!(
            cube.escalate_to_3d,
            "cube (L/H = 1) must trigger 3D escalation"
        );
        assert!(
            cube.delta_e_browning >= slab.delta_e_browning,
            "cube corner browning excess ({:.2}) must be >= thin slab ({:.2})",
            cube.delta_e_browning,
            slab.delta_e_browning
        );
        // Core delta must decay monotonically as aspect ratio widens toward 1D slab limit!
        assert!(
            slab.delta_t_core_k.abs() < cube.delta_t_core_k.abs() * 0.25,
            "thin slab core delta ({:.2} K) must collapse toward 1D vs cube ({:.2} K)",
            slab.delta_t_core_k,
            cube.delta_t_core_k
        );
    });
}

#[test]
fn axisymmetric_2d_cylinder_and_anisotropic_steak_curling_oracle() {
    with_cx(|cx| {
        // 2D axisymmetric cylinder (r, z): 5x6 = 30 rings heated on outer radial wall & bottom.
        let mat = PorousMaterialSpec::lean_beef().expect("beef");
        let geom = Geometry3d::Axisymmetric2d {
            radius_m: 0.035,
            height_m: 0.025,
            nr: 5,
            nz: 6,
        };
        let solver = PorousSolver3d::new(
            geom,
            mat,
            AnisotropicDeformationSpec::steak_fiber_default(),
            StepConfig3d {
                theta: 1.0,
                ..StepConfig3d::default()
            },
        )
        .expect("axisymmetric solver");
        let mut st = solver.initial_uniform_state(293.15, 0.0).expect("init axi");
        let bc = BoundaryCondition3d::axisymmetric(
            FaceFluxMode::Convective {
                h_conv_w_m2_k: 45.0,
                t_ambient_k: 443.15,
                h_mass_m_s: 0.004,
                p_vapor_ambient_pa: 2_000.0,
                p_ambient_pa: STANDARD_ATMOSPHERE_PA,
                surface_oil_film: false,
                oil_transfer_conductance_m_per_pa_s: 0.0,
                luikov_mass_transfer: None,
                q_rad_w_m2: 0.0,
            },
            FaceFluxMode::Convective {
                h_conv_w_m2_k: 650.0,
                t_ambient_k: 473.15,
                h_mass_m_s: 0.002,
                p_vapor_ambient_pa: 2_000.0,
                p_ambient_pa: STANDARD_ATMOSPHERE_PA,
                surface_oil_film: false,
                oil_transfer_conductance_m_per_pa_s: 0.0,
                luikov_mass_transfer: None,
                q_rad_w_m2: 0.0,
            },
            FaceFluxMode::Convective {
                h_conv_w_m2_k: 25.0,
                t_ambient_k: 340.15,
                h_mass_m_s: 0.003,
                p_vapor_ambient_pa: 2_000.0,
                p_ambient_pa: STANDARD_ATMOSPHERE_PA,
                surface_oil_film: false,
                oil_transfer_conductance_m_per_pa_s: 0.0,
                luikov_mass_transfer: None,
                q_rad_w_m2: 0.0,
            },
        );
        for _ in 0..25 {
            let (next, rec) = solver
                .advance_step(&st, 6.0, bc, None, cx)
                .expect("axi step");
            assert!(rec.mass_conservation_defect < 1.0e-10);
            assert!(rec.enthalpy_conservation_defect < 1.0e-10);
            st = next;
        }
        let t_center = st.cells[geom.idx(0, 0, 3)].temperature_k;
        let t_rim_bot = st.cells[geom.idx(4, 0, 0)].temperature_k;
        assert!(
            t_rim_bot > t_center + 20.0,
            "axisymmetric heated rim-bottom ({t_rim_bot:.1} K) must lead core ({t_center:.1} K)"
        );
        let curl = solver.curling_metrics(&st);
        assert!(
            curl.curvature_1_per_m > 0.0 && curl.tip_lift_mm > 0.0,
            "bottom-seared axisymmetric patty must exhibit upward curling (kappa={}, lift={} mm)",
            curl.curvature_1_per_m,
            curl.tip_lift_mm
        );
    });
}

#[test]
#[allow(clippy::too_many_lines)]
fn planted_negative_3d_grid_domain_and_cancellation_refusals() {
    with_cx(|cx| {
        let mat = PorousMaterialSpec::lean_beef().expect("beef");
        let aniso = AnisotropicDeformationSpec::steak_fiber_default();
        let cfg = StepConfig3d::default();

        // 1. Zero-dimension and RULE 1.1 oversized (> 4096 cells) grids refused.
        assert!(matches!(
            PorousSolver3d::new(
                Geometry3d::HexBox3d {
                    lx_m: 0.05,
                    ly_m: 0.05,
                    lz_m: 0.02,
                    nx: 0,
                    ny: 2,
                    nz: 2,
                },
                mat.clone(),
                aniso,
                cfg,
            ),
            Err(PorousError::InvalidConfig { .. })
        ));
        assert!(matches!(
            PorousSolver3d::new(
                Geometry3d::HexBox3d {
                    lx_m: 0.1,
                    ly_m: 0.1,
                    lz_m: 0.1,
                    nx: 20,
                    ny: 20,
                    nz: 20, // 8000 > MAX_CELLS_3D (4096)
                },
                mat.clone(),
                aniso,
                cfg,
            ),
            Err(PorousError::InvalidConfig { .. })
        ));
        assert!(matches!(
            PorousSolver3d::new(
                Geometry3d::HexBox3d {
                    lx_m: -0.05,
                    ly_m: 0.05,
                    lz_m: 0.02,
                    nx: 2,
                    ny: 2,
                    nz: 2,
                },
                mat.clone(),
                aniso,
                cfg,
            ),
            Err(PorousError::InvalidScalar { .. })
        ));

        // 2. Non-unit fiber axis and invalid weight sum refused.
        let mut bad_aniso = aniso;
        bad_aniso.fiber_axis = [2.0, 0.0, 0.0];
        assert!(matches!(
            PorousSolver3d::new(
                Geometry3d::HexBox3d {
                    lx_m: 0.05,
                    ly_m: 0.05,
                    lz_m: 0.02,
                    nx: 2,
                    ny: 2,
                    nz: 2,
                },
                mat.clone(),
                bad_aniso,
                cfg,
            ),
            Err(PorousError::InvalidConfig { .. })
        ));
        let mut bad_weights = aniso;
        bad_weights.parallel_shrink_weight = 0.8;
        assert!(matches!(
            PorousSolver3d::new(
                Geometry3d::HexBox3d {
                    lx_m: 0.05,
                    ly_m: 0.05,
                    lz_m: 0.02,
                    nx: 2,
                    ny: 2,
                    nz: 2,
                },
                mat.clone(),
                bad_weights,
                cfg,
            ),
            Err(PorousError::InvalidConfig { .. })
        ));

        // 3. Axisymmetric non-insulated centerline (x_neg) refused.
        let axi_solver = PorousSolver3d::new(
            Geometry3d::Axisymmetric2d {
                radius_m: 0.03,
                height_m: 0.02,
                nr: 3,
                nz: 3,
            },
            mat.clone(),
            aniso,
            cfg,
        )
        .expect("axi");
        let axi_st = axi_solver.initial_uniform_state(295.15, 0.0).expect("init");
        let bad_axi_bc = BoundaryCondition3d::uniform_all_faces(FaceFluxMode::Dirichlet {
            t_surface_k: 350.0,
            x_w_surface: None,
        });
        assert!(matches!(
            axi_solver.advance_step(&axi_st, 1.0, bad_axi_bc, None, cx),
            Err(PorousError::InvalidConfig { .. })
        ));

        // 4. Cancelled Cx refused on solver3d, PorousBody3d::residual, and CoupledPanPorous3dDriver.
        let gate = CancelGate::new_clock_free();
        gate.request();
        let cancelled_cx = Cx::new(&gate, cx.arena(), cx.stream_key(), cx.budget(), cx.mode());
        let ok_bc = BoundaryCondition3d::axisymmetric(
            FaceFluxMode::Insulated,
            FaceFluxMode::Insulated,
            FaceFluxMode::Insulated,
        );
        assert!(matches!(
            axi_solver.advance_step(&axi_st, 1.0, ok_bc, None, &cancelled_cx),
            Err(PorousError::Cancelled(_))
        ));

        let body = PorousBody3d::new(PorousBody3dConfig {
            geometry: Geometry3d::HexBox3d {
                lx_m: 0.04,
                ly_m: 0.04,
                lz_m: 0.02,
                nx: 2,
                ny: 2,
                nz: 2,
            },
            material: mat,
            anisotropic: aniso,
            step_config: cfg,
            include_volumetric_heat: false,
        })
        .expect("body");
        let st_b = body.initial_uniform_state(295.15, 0.0).expect("init b");
        let inputs = vec![0.0; body.layout().input_len()];
        let z = vec![295.15; body.unknowns()];
        let mut r = vec![0.0; body.unknowns()];
        let mut out = vec![0.0; body.layout().output_len()];
        assert!(matches!(
            body.residual(&st_b, 1.0, &inputs, &z, &mut r, &mut out, &cancelled_cx),
            Err(PorousError::Cancelled(_))
        ));

        let driver = CoupledPanPorous3dDriver::new(body, PanSubstrate3dConfig::cast_iron_skillet())
            .expect("driver");
        let pan_st = driver.initial_pan_state(450.0).expect("pan");
        assert!(matches!(
            driver.advance_coupled_step(
                &st_b,
                &pan_st,
                1.0,
                &[1_000.0; 4],
                &[0.0; 4],
                &cancelled_cx,
            ),
            Err(PorousError::Cancelled(_))
        ));
    });
}
