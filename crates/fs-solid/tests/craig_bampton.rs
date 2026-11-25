//! Craig--Bampton component-mode synthesis, Rubin residual-flexibility
//! augmentation, three-rung solid fidelity policy (`Rigid`, `Reduced`, `FullFe`),
//! energy-conserving rung handover, and `fs-ladder::FidelityGraph` integration
//! tests on a cantilever beam and a thin triangular shell plate (bead `.11.5`).

use core::f64::consts::TAU;

use fs_solid::craig_bampton::{
    CraigBamptonError, FidelityBudget, FidelityVerdict, ProbeBand, SolidFidelityLadder,
    SolidPartModel, SolidRung, SolidThermalDilation, handover_state, measure_rung_discrepancy,
};
use fs_solid::shell::{
    AssemblyBudget, DampingModel, ShellIdentity, ShellMaterial, ShellNode, ShellPlate, ShellSupport,
};

fn steel_cantilever(n_elements: usize) -> (SolidPartModel, f64, f64) {
    let length_m: f64 = 0.50;
    let width_m: f64 = 0.020;
    let thickness_m: f64 = 0.005;
    let youngs_pa = 200.0e9;
    let density_kg_m3 = 7_850.0;
    let inertia_m4 = width_m * thickness_m.powi(3) / 12.0;
    let ei = youngs_pa * inertia_m4;
    let rho_a = density_kg_m3 * width_m * thickness_m;
    let n = 2 * n_elements;

    // Uniform thermal bending gradient applies tip bending moment M_th/dT = 1e-3 N*m/K.
    let m_th_per_k = 1.0e-3;
    let mut thermal_load = vec![0.0; n];
    thermal_load[n - 1] = m_th_per_k;

    let thermal = SolidThermalDilation {
        alpha_per_k: 12.0e-6,
        reference_temperature_k: 293.15,
        characteristic_length_m: length_m,
        modulus_temp_coeff_per_k: -2.5e-4,
        thermal_load_per_k: Some(thermal_load),
    };

    let model = SolidPartModel::from_euler_bernoulli_beam(
        "steel-cantilever",
        n_elements,
        length_m,
        ei,
        rho_a,
        0.5,
        2.0e-5,
        vec![n - 2, n - 1], // [w_tip, theta_tip]
        Some(thermal),
    )
    .expect("valid cantilever beam");

    let beta1 = 1.875_104_068_711_961;
    let analytic_f1_hz = (beta1 * beta1 / (TAU * length_m * length_m)) * (ei / rho_a).sqrt();
    (model, analytic_f1_hz, ei)
}

fn rectangular_shell_plate(
    nx: usize,
    ny: usize,
    lx: f64,
    ly: f64,
    thickness_m: f64,
    material: ShellMaterial,
    damping: DampingModel,
) -> (SolidPartModel, usize) {
    let mut nodes = Vec::with_capacity(nx * ny);
    for iy in 0..ny {
        let y = ly * (iy as f64) / ((ny - 1) as f64);
        for ix in 0..nx {
            let x = lx * (ix as f64) / ((nx - 1) as f64);
            nodes.push(ShellNode {
                position_m: [x, y, 0.0],
            });
        }
    }
    let mut triangles = Vec::with_capacity(2 * (nx - 1) * (ny - 1));
    for iy in 0..(ny - 1) {
        for ix in 0..(nx - 1) {
            let n00 = iy * nx + ix;
            let n10 = n00 + 1;
            let n01 = (iy + 1) * nx + ix;
            let n11 = n01 + 1;
            triangles.push([n00, n10, n11]);
            triangles.push([n00, n11, n01]);
        }
    }
    // Pin three non-collinear perimeter corners: (0,0), (nx-1,0), (0,ny-1).
    let support = ShellSupport {
        node_indices: [0, nx - 1, (ny - 1) * nx],
        normal: [0.0, 0.0, 1.0],
    };
    let plate = ShellPlate {
        nodes,
        triangles,
        thickness_m,
        material,
        identity: ShellIdentity {
            model_id: "thin-plate-cb".into(),
            source_id: "synthetic-grid".into(),
            state_id: "reference".into(),
        },
        support: Some(support),
        damping,
        budget: AssemblyBudget {
            max_nodes: 64,
            max_triangles: 128,
            max_matrix_entries: 64 * 6 * 64 * 6,
            max_work_units: 65_536,
            max_conditioning_dofs: 16,
        },
    };
    let assembly = plate.assemble().expect("shell plate assembly");

    // Pick center node out-of-plane z DOF (index = 6 * center_node + 2).
    let center_node = (ny / 2) * nx + (nx / 2);
    let center_z_full_dof = 6 * center_node + 2;
    let port_free_idx = assembly
        .free_dofs
        .iter()
        .position(|&d| d == center_z_full_dof)
        .expect("center node z DOF must be free");

    let model = SolidPartModel::from_shell_assembly(
        "thin-plate",
        &assembly,
        vec![port_free_idx],
        None,
    )
    .expect("valid shell solid part");
    (model, port_free_idx)
}

#[test]
fn cantilever_craig_bampton_convergence_rubin_residual_and_thermal_dilation() {
    let (model, analytic_f1_hz, ei) = steel_cantilever(10);
    let length_m: f64 = 0.50;
    let full = model.build_rung(SolidRung::FullFe).unwrap();

    // 1. Analytic Euler--Bernoulli frequency and static compliance verification.
    let fe_f1_hz = full.fundamental_frequency_hz().unwrap();
    assert!(
        (fe_f1_hz - analytic_f1_hz).abs() / analytic_f1_hz < 1.0e-3,
        "FE f1={fe_f1_hz} Hz vs analytic={analytic_f1_hz} Hz"
    );
    let comp_full = full.static_port_compliance().unwrap();
    let expected_w_f = length_m.powi(3) / (3.0 * ei);
    let expected_w_m = length_m.powi(2) / (2.0 * ei);
    let expected_t_m = length_m / ei;
    assert!((comp_full[0] - expected_w_f).abs() / expected_w_f < 1.0e-11);
    assert!((comp_full[1] - expected_w_m).abs() / expected_w_m < 1.0e-11);
    assert!((comp_full[2] - expected_w_m).abs() / expected_w_m < 1.0e-11);
    assert!((comp_full[3] - expected_t_m).abs() / expected_t_m < 1.0e-11);

    // 2. Port mobility over a band covering modes 1 and 2 drops monotonically with k.
    let band = ProbeBand {
        f_min_hz: 0.2 * fe_f1_hz,
        f_max_hz: 8.0 * fe_f1_hz,
        samples: 45,
    };
    let rigid = model.build_rung(SolidRung::Rigid).unwrap();
    let cb1 = model
        .build_rung(SolidRung::Reduced {
            fixed_modes: 1,
            residual_flexibility: false,
        })
        .unwrap();
    let cb1_rubin = model
        .build_rung(SolidRung::Reduced {
            fixed_modes: 1,
            residual_flexibility: true,
        })
        .unwrap();
    let cb2 = model
        .build_rung(SolidRung::Reduced {
            fixed_modes: 2,
            residual_flexibility: false,
        })
        .unwrap();
    let cb4 = model
        .build_rung(SolidRung::Reduced {
            fixed_modes: 4,
            residual_flexibility: false,
        })
        .unwrap();
    let cb6 = model
        .build_rung(SolidRung::Reduced {
            fixed_modes: 6,
            residual_flexibility: false,
        })
        .unwrap();

    let d_rigid = measure_rung_discrepancy(&rigid, &full, band).unwrap();
    let d_cb1 = measure_rung_discrepancy(&cb1, &full, band).unwrap();
    let d_cb1_rubin = measure_rung_discrepancy(&cb1_rubin, &full, band).unwrap();
    let d_cb2 = measure_rung_discrepancy(&cb2, &full, band).unwrap();
    let d_cb4 = measure_rung_discrepancy(&cb4, &full, band).unwrap();
    let d_cb6 = measure_rung_discrepancy(&cb6, &full, band).unwrap();

    // Static compliance is exact on EVERY rung (constraint modes span static response).
    for disc in [&d_rigid, &d_cb1, &d_cb1_rubin, &d_cb2, &d_cb4, &d_cb6] {
        assert!(
            disc.static_compliance_rel_error < 1.0e-11,
            "static compliance error {} on {:?}",
            disc.static_compliance_rel_error,
            disc.coarse_rung
        );
    }

    // Monotonic mobility error drop with retained fixed-interface modes.
    assert!(
        d_rigid.max_relative_mobility_error > d_cb1.max_relative_mobility_error,
        "rigid={} vs cb1={}",
        d_rigid.max_relative_mobility_error,
        d_cb1.max_relative_mobility_error
    );
    assert!(
        d_cb1.max_relative_mobility_error > d_cb2.max_relative_mobility_error,
        "cb1={} vs cb2={}",
        d_cb1.max_relative_mobility_error,
        d_cb2.max_relative_mobility_error
    );
    assert!(
        d_cb2.max_relative_mobility_error > d_cb4.max_relative_mobility_error,
        "cb2={} vs cb4={}",
        d_cb2.max_relative_mobility_error,
        d_cb4.max_relative_mobility_error
    );
    assert!(
        d_cb4.max_relative_mobility_error > d_cb6.max_relative_mobility_error,
        "cb4={} vs cb6={}",
        d_cb4.max_relative_mobility_error,
        d_cb6.max_relative_mobility_error
    );
    let cb6_rubin = model
        .build_rung(SolidRung::Reduced {
            fixed_modes: 6,
            residual_flexibility: true,
        })
        .unwrap();
    let d_cb6_rubin = measure_rung_discrepancy(&cb6_rubin, &full, band).unwrap();
    assert!(
        d_cb6.max_relative_mobility_error < 5.0e-3,
        "expected tight accuracy at k=6 across 2nd resonance peak, got {}",
        d_cb6.max_relative_mobility_error
    );
    assert!(
        d_cb6_rubin.max_relative_mobility_error < d_cb6.max_relative_mobility_error
            && d_cb6_rubin.max_relative_mobility_error < 1.0e-3,
        "Rubin at k=6 should beat plain k=6: with={} vs without={}",
        d_cb6_rubin.max_relative_mobility_error,
        d_cb6.max_relative_mobility_error
    );

    // 3. Rubin residual-flexibility augmentation strictly improves k=1 mobility accuracy
    //    and residual_flexibility_ratio decays monotonically with mode count.
    assert!(cb1_rubin.rubin_modes_added() > 0);
    assert!(
        d_cb1_rubin.max_relative_mobility_error < d_cb1.max_relative_mobility_error,
        "Rubin should reduce mobility error: with={} vs without={}",
        d_cb1_rubin.max_relative_mobility_error,
        d_cb1.max_relative_mobility_error
    );
    assert!(rigid.residual_flexibility_ratio() > cb1.residual_flexibility_ratio());
    assert!(cb1.residual_flexibility_ratio() > cb2.residual_flexibility_ratio());
    assert!(cb2.residual_flexibility_ratio() > cb4.residual_flexibility_ratio());
    assert_eq!(full.residual_flexibility_ratio(), 0.0);

    // 4. Thermal dilation at Rigid rung matches exact full-FE static thermal port displacement.
    let temp_k = 313.15; // +20 K
    let u_th_rigid = rigid.port_thermal_displacement(temp_k);
    let u_th_full = full.port_thermal_displacement(temp_k);
    let dt_k = 20.0;
    let expected_w_th = 1.0e-3 * dt_k * length_m * length_m / (2.0 * ei);
    let expected_t_th = 1.0e-3 * dt_k * length_m / ei;
    assert!((u_th_rigid[0] - u_th_full[0]).abs() < 1.0e-15);
    assert!((u_th_rigid[1] - u_th_full[1]).abs() < 1.0e-15);
    assert!((u_th_rigid[0] - expected_w_th).abs() / expected_w_th < 1.0e-11);
    assert!((u_th_rigid[1] - expected_t_th).abs() / expected_t_th < 1.0e-11);
    let expected_linear_m = 12.0e-6 * dt_k * length_m;
    assert!((rigid.linear_thermal_dilation_m(temp_k) - expected_linear_m).abs() < 1.0e-15);

    // 5. Every rung lowers passively to SparsePortHamiltonian with exact energy parity.
    for block in [&rigid, &cb1, &cb1_rubin, &cb4, &full] {
        let phs = block.to_sparse_phs().expect("passive PHS admission");
        let r = block.reduced_dim();
        let q: Vec<f64> = (0..r).map(|i| 1.0e-4 * ((i + 1) as f64).sin()).collect();
        let v: Vec<f64> = (0..r).map(|i| 1.0e-2 * ((i + 1) as f64).cos()).collect();
        let x_hat = block.encode_phs_state(&q, &v).unwrap();
        let (e_pot, e_kin) = block.mechanical_energy_j(&x_hat).unwrap();
        let h = phs.hamiltonian(&x_hat).unwrap();
        assert!(
            (h - (e_pot + e_kin)).abs() < 1.0e-11 * h.abs().max(1.0),
            "PHS energy mismatch on {:?}: h={h} vs E={}",
            block.rung(),
            e_pot + e_kin
        );
    }
}

#[test]
fn cantilever_handover_conserves_energy_across_prolongation_and_restriction() {
    let (model, _, _) = steel_cantilever(8);
    let rigid = model.build_rung(SolidRung::Rigid).unwrap();
    let cb2 = model
        .build_rung(SolidRung::Reduced {
            fixed_modes: 2,
            residual_flexibility: false,
        })
        .unwrap();
    let cb4 = model
        .build_rung(SolidRung::Reduced {
            fixed_modes: 4,
            residual_flexibility: true,
        })
        .unwrap();
    let full = model.build_rung(SolidRung::FullFe).unwrap();

    // Prolongation chain: Rigid -> CB(2) -> CB(4)+Rubin -> FullFe (nested subspaces!).
    let x_rigid = rigid
        .encode_phs_state(&[2.0e-3, 5.0e-3], &[0.12, -0.25])
        .unwrap();
    let (x_cb2, rec_r_to_2) = handover_state(&model, &rigid, &cb2, &x_rigid).unwrap();
    assert!(rec_r_to_2.energy_before_j() > 0.0);
    assert!(
        rec_r_to_2.omitted_energy_j() < 1.0e-13 * rec_r_to_2.energy_before_j(),
        "nested prolongation must omit zero energy, got {:?}",
        rec_r_to_2
    );
    assert!(
        (rec_r_to_2.energy_after_j() - rec_r_to_2.energy_before_j()).abs()
            < 1.0e-12 * rec_r_to_2.energy_before_j()
    );

    let (x_cb4, rec_2_to_4) = handover_state(&model, &cb2, &cb4, &x_cb2).unwrap();
    assert!(rec_2_to_4.omitted_energy_j() < 1.0e-13 * rec_2_to_4.energy_before_j());
    assert!(
        (rec_2_to_4.energy_after_j() - rec_2_to_4.energy_before_j()).abs()
            < 1.0e-12 * rec_2_to_4.energy_before_j()
    );

    let (x_full_nested, rec_4_to_f) = handover_state(&model, &cb4, &full, &x_cb4).unwrap();
    assert!(rec_4_to_f.omitted_energy_j() < 1.0e-13 * rec_4_to_f.energy_before_j());
    assert!(
        (rec_4_to_f.energy_after_j() - rec_r_to_2.energy_before_j()).abs()
            < 1.0e-11 * rec_r_to_2.energy_before_j()
    );

    // Round-trip back from FullFe to CB(2) recovers exact state & energy!
    let (x_cb2_back, rec_back) = handover_state(&model, &full, &cb2, &x_full_nested).unwrap();
    assert!(rec_back.omitted_energy_j() < 1.0e-13 * rec_back.energy_before_j());
    for (a, b) in x_cb2.iter().zip(&x_cb2_back) {
        assert!((a - b).abs() < 1.0e-11 * b.abs().max(1.0));
    }

    // Restriction from a general full-FE state containing high-frequency interior energy:
    // exact Pythagorean energy split `E_after + E_omitted == E_before` with `E_omitted > 0`.
    let n = full.reduced_dim();
    let q_full: Vec<f64> = (0..n).map(|i| 1.0e-4 * ((i as f64) * 1.7 + 0.3).sin()).collect();
    let v_full: Vec<f64> = (0..n).map(|i| 2.0e-2 * ((i as f64) * 2.3 + 0.5).cos()).collect();
    let x_full_gen = full.encode_phs_state(&q_full, &v_full).unwrap();
    let (_x_coarse, rec_restrict) = handover_state(&model, &full, &cb2, &x_full_gen).unwrap();
    assert!(rec_restrict.omitted_potential_j > 0.0);
    assert!(rec_restrict.omitted_kinetic_j > 0.0);
    assert!(rec_restrict.energy_after_j() < rec_restrict.energy_before_j());
    assert!(
        rec_restrict.energy_defect_j.abs() < 1.0e-12 * rec_restrict.energy_before_j(),
        "First-law handover closure violated: {:?}",
        rec_restrict
    );
}

#[test]
fn cantilever_fidelity_ladder_certifies_escalates_and_respects_live_cap() {
    let (model, analytic_f1_hz, _) = steel_cantilever(10);
    let band = ProbeBand {
        f_min_hz: 0.2 * analytic_f1_hz,
        f_max_hz: 8.0 * analytic_f1_hz,
        samples: 45,
    };
    let rungs = [
        SolidRung::Rigid,
        SolidRung::Reduced {
            fixed_modes: 1,
            residual_flexibility: false,
        },
        SolidRung::Reduced {
            fixed_modes: 2,
            residual_flexibility: true,
        },
        SolidRung::Reduced {
            fixed_modes: 5,
            residual_flexibility: false,
        },
        SolidRung::FullFe,
    ];
    let ladder = SolidFidelityLadder::build(&model, &rungs, band).unwrap();

    // Populated fs-ladder FidelityGraph carries all 5 nodes and adjacent + reference edges.
    assert_eq!(ladder.fidelity_graph().nodes().len(), 5);
    assert_eq!(ladder.fidelity_graph().edges().len(), 7);

    // 1. Certify-or-escalate under 1% mobility error budget: escalates past Rigid and CB-k1.
    let verdict = ladder
        .select_rung(FidelityBudget {
            max_relative_mobility_error: 0.01,
            max_cost_dofs: None,
        })
        .unwrap();
    let FidelityVerdict::Certified {
        selected,
        discrepancy,
        escalated_from,
    } = verdict
    else {
        panic!("expected Certified verdict without live DOF cap");
    };
    assert!(!escalated_from.is_empty(), "should escalate past Rigid");
    assert!(discrepancy.max_relative_mobility_error <= 0.01);
    assert_ne!(selected, SolidRung::Rigid);

    // 2. fs-ladder query_cheapest_adequate returns an adequate coarse rung inside the band
    //    and refuses out-of-band frequencies.
    let (graph_rung, rec) = ladder
        .query_cheapest_adequate(2.0 * analytic_f1_hz, 1.0, 0.01)
        .unwrap();
    assert_eq!(graph_rung, selected);
    assert!(!rec.explanation.considered.is_empty());
    assert!(
        ladder
            .query_cheapest_adequate(100.0 * analytic_f1_hz, 1.0, 0.01)
            .is_err(),
        "out-of-band frequency must have no valid evidence edges"
    );

    // 3. Live build with a tight DOF cap (<= 3 DOFs) stays on the same component
    //    and discloses the exact measured discrepancy against the finest rung.
    let capped = ladder
        .select_rung(FidelityBudget {
            max_relative_mobility_error: 1.0e-4,
            max_cost_dofs: Some(3),
        })
        .unwrap();
    let FidelityVerdict::LiveBudgetCapped {
        selected: live_rung,
        disclosed_discrepancy,
        requested_tolerance,
    } = capped
    else {
        panic!("expected LiveBudgetCapped under strict 3-DOF live cap");
    };
    assert!(ladder.block(live_rung).unwrap().reduced_dim() <= 3);
    assert_eq!(requested_tolerance, 1.0e-4);
    assert!(disclosed_discrepancy.max_relative_mobility_error > requested_tolerance);
}

#[test]
fn thin_plate_shell_assembly_craig_bampton_convergence_passivity_and_handover() {
    let (model, _) = rectangular_shell_plate(
        3,
        3,
        0.30,
        0.24,
        0.0025,
        ShellMaterial {
            youngs_modulus_pa: 70.0e9,
            poisson_ratio: 0.33,
            density_kg_m3: 2_700.0,
        },
        DampingModel::Rayleigh {
            mass_proportional_per_s: 1.0,
            stiffness_proportional_s: 1.0e-5,
        },
    );
    let full = model.build_rung(SolidRung::FullFe).unwrap();
    let f1 = full.fundamental_frequency_hz().unwrap();
    assert!(f1.is_finite() && f1 > 0.0);

    let band = ProbeBand {
        f_min_hz: 0.25 * f1,
        f_max_hz: 3.5 * f1,
        samples: 35,
    };
    let rigid = model.build_rung(SolidRung::Rigid).unwrap();
    let cb2 = model
        .build_rung(SolidRung::Reduced {
            fixed_modes: 2,
            residual_flexibility: false,
        })
        .unwrap();
    let cb2_rubin = model
        .build_rung(SolidRung::Reduced {
            fixed_modes: 2,
            residual_flexibility: true,
        })
        .unwrap();
    let cb6 = model
        .build_rung(SolidRung::Reduced {
            fixed_modes: 6,
            residual_flexibility: false,
        })
        .unwrap();
    let cb12 = model
        .build_rung(SolidRung::Reduced {
            fixed_modes: 12,
            residual_flexibility: false,
        })
        .unwrap();

    let d_rigid = measure_rung_discrepancy(&rigid, &full, band).unwrap();
    let d_cb2 = measure_rung_discrepancy(&cb2, &full, band).unwrap();
    let d_cb2_rubin = measure_rung_discrepancy(&cb2_rubin, &full, band).unwrap();
    let d_cb6 = measure_rung_discrepancy(&cb6, &full, band).unwrap();
    let d_cb12 = measure_rung_discrepancy(&cb12, &full, band).unwrap();

    assert!(
        d_rigid.max_relative_mobility_error > d_cb2.max_relative_mobility_error,
        "plate rigid={} vs cb2={}",
        d_rigid.max_relative_mobility_error,
        d_cb2.max_relative_mobility_error
    );
    assert!(
        d_cb2.max_relative_mobility_error >= d_cb6.max_relative_mobility_error,
        "plate cb2={} vs cb6={}",
        d_cb2.max_relative_mobility_error,
        d_cb6.max_relative_mobility_error
    );
    assert!(
        d_cb6.max_relative_mobility_error >= d_cb12.max_relative_mobility_error,
        "plate cb6={} vs cb12={}",
        d_cb6.max_relative_mobility_error,
        d_cb12.max_relative_mobility_error
    );
    assert!(
        d_cb12.max_relative_mobility_error < 0.05,
        "plate cb12 error too high: {}",
        d_cb12.max_relative_mobility_error
    );
    assert!(
        d_cb2_rubin.max_relative_mobility_error <= d_cb2.max_relative_mobility_error,
        "plate Rubin should not worsen mobility error: with={} vs without={}",
        d_cb2_rubin.max_relative_mobility_error,
        d_cb2.max_relative_mobility_error
    );

    // Every rung lowers to a structurally passive PHS operator.
    for block in [&rigid, &cb2, &cb2_rubin, &cb6, &cb12, &full] {
        let phs = block.to_sparse_phs().expect("passive plate PHS");
        assert_eq!(phs.port_dim(), 1);
        assert_eq!(phs.state_dim(), 2 * block.reduced_dim());
    }

    // Energy-conserving prolongation Rigid -> CB(6) -> FullFe and Pythagorean restriction back.
    let x_rigid = rigid.encode_phs_state(&[1.0e-4], &[0.05]).unwrap();
    let (x_cb6, r1) = handover_state(&model, &rigid, &cb6, &x_rigid).unwrap();
    assert!(r1.omitted_energy_j() < 1.0e-12 * r1.energy_before_j());
    let (x_full, r2) = handover_state(&model, &cb6, &full, &x_cb6).unwrap();
    assert!(r2.omitted_energy_j() < 1.0e-12 * r2.energy_before_j());
    let (_x_cb2, r3) = handover_state(&model, &full, &cb2, &x_full).unwrap();
    assert!(r3.energy_defect_j.abs() < 1.0e-12 * r3.energy_before_j());
}

#[test]
fn craig_bampton_refuses_invalid_inputs_cleanly() {
    // Duplicate port DOFs refused.
    assert!(matches!(
        SolidPartModel::from_euler_bernoulli_beam(
            "bad-ports",
            3,
            1.0,
            100.0,
            1.0,
            0.0,
            0.0,
            vec![4, 4],
            None,
        ),
        Err(CraigBamptonError::Invalid { .. })
    ));

    // Asymmetric stiffness refused.
    assert!(matches!(
        SolidPartModel::new(
            "asym",
            2,
            vec![10.0, 1.0, 0.0, 10.0],
            vec![1.0, 0.0, 0.0, 1.0],
            vec![0.0; 4],
            vec![0],
            None,
        ),
        Err(CraigBamptonError::Asymmetric { what: "K" })
    ));

    // Non-SPD mass refused.
    assert!(matches!(
        SolidPartModel::new(
            "bad-mass",
            2,
            vec![10.0, 0.0, 0.0, 10.0],
            vec![1.0, 0.0, 0.0, -1.0],
            vec![0.0; 4],
            vec![0],
            None,
        ),
        Err(CraigBamptonError::Factor { .. })
    ));

    // Requesting more fixed modes than interior DOFs refused.
    let (model, f1, _) = steel_cantilever(4);
    assert!(matches!(
        model.build_rung(SolidRung::Reduced {
            fixed_modes: model.interior_dim() + 1,
            residual_flexibility: false,
        }),
        Err(CraigBamptonError::Invalid { .. })
    ));

    // Duplicate rung in fidelity ladder refused.
    let band = ProbeBand {
        f_min_hz: 0.5 * f1,
        f_max_hz: 2.0 * f1,
        samples: 5,
    };
    assert!(matches!(
        SolidFidelityLadder::build(&model, &[SolidRung::Rigid, SolidRung::Rigid], band),
        Err(CraigBamptonError::Invalid { .. })
    ));

    // Fresh-eyes hardening:
    // 1. Part names containing spaces sanitize cleanly for fs-ladder::FidelityGraph.
    // 2. Tiny ULP asymmetry (< 1e-10) is accepted and bitwise symmetrized on admission.
    // 3. Handover refuses mismatched part identity even when full_dim and port_dofs match.
    let k_ulp = vec![
        20.0,
        -10.0 + 1.0e-13,
        -10.0,
        20.0,
    ];
    let m_ulp = vec![1.0, 0.0, 0.0, 1.0];
    let c_ulp = vec![0.1, 0.0, 0.0, 0.1];
    let spaced = SolidPartModel::new(
        "watch hairspring 28800 vph",
        2,
        k_ulp,
        m_ulp,
        c_ulp,
        vec![0],
        None,
    )
    .expect("part with spaces and ULP asymmetry should admit");
    assert_eq!(spaced.stiffness()[1], spaced.stiffness()[2]);
    let rigid_sp = spaced.build_rung(SolidRung::Rigid).unwrap();
    let full_sp = spaced.build_rung(SolidRung::FullFe).unwrap();
    let ladder_sp = SolidFidelityLadder::build(
        &spaced,
        &[SolidRung::Rigid, SolidRung::FullFe],
        ProbeBand {
            f_min_hz: 0.2,
            f_max_hz: 2.0,
            samples: 5,
        },
    )
    .expect("ladder should sanitize part name with spaces for FidelityGraph");
    assert_eq!(ladder_sp.fidelity_graph().nodes().len(), 2);

    // Cross-part handover must be refused even with identical dimension and port_dofs.
    let other = SolidPartModel::new(
        "different-part",
        2,
        spaced.stiffness().to_vec(),
        spaced.mass().to_vec(),
        spaced.damping().to_vec(),
        vec![0],
        None,
    )
    .unwrap();
    let x_sp = rigid_sp.encode_phs_state(&[1.0e-3], &[0.0]).unwrap();
    assert!(matches!(
        handover_state(&other, &rigid_sp, &full_sp, &x_sp),
        Err(CraigBamptonError::Dimension { .. })
    ));

    // Non-finite inputs to expand_to_full must be refused.
    assert!(matches!(
        rigid_sp.expand_to_full(&[f64::NAN], &[0.0]),
        Err(CraigBamptonError::NonFinite { .. })
    ));
}
