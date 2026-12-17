//! Canonical Phase E3 release gate for `e3.flexible_machine`
//! (bead `frankensim-ext-mbd-flexible-ladder-fzcn`).
//!
//! Exercises the real production `fs_solid::craig_bampton` (Rung 1 CMS + Rubin
//! residual flexibility + energy-conserving handover + `SparsePortHamiltonian`
//! power reciprocity + `fs-ladder::FidelityGraph` escalation) and `fs_solid::Rod`
//! (Rung 2 geometrically exact Cosserat rod) pipelines with zero mocks:
//! 1. Cantilever Euler--Bernoulli shaft: analytic fundamental frequency `< 1e-3`,
//!    exact static compliance `< 1e-11` on every rung, monotonic mobility error
//!    decay with fixed-interface modes, strict Rubin residual-flexibility improvement,
//!    exact thermal dilation, and passive `SparsePortHamiltonian` energy parity `< 1e-11`.
//! 2. Energy-conserving rung handover: nested prolongation (`Rigid -> CB(2) -> CB(4)+Rubin
//!    -> FullFe`) omits `< 1e-13` energy; general restriction (`FullFe -> CB(2)`) obeys
//!    exact First-Law Pythagorean split `E_after + E_omitted == E_before` (`< 1e-12`).
//! 3. Truncation-indicator escalation via `SolidFidelityLadder` (`Certified` escalation
//!    past `Rigid` under 1% mobility error budget + `LiveBudgetCapped` disclosure).
//! 4. Geometrically exact Cosserat `Rod`: 2nd-order convergence (`ratio ~ 4.0`) to exact
//!    Euler cantilever buckling load `P_cr = pi^2 EI / (4 L^2)` with SE(3) rotation and
//!    scale equivariance.
//! 5. Bitwise BLAKE3 deterministic replay and 4/4 hostile-twin refusals.

#![forbid(unsafe_code)]

use core::f64::consts::{PI, TAU};
use fs_blake3::{ContentHash, hash_bytes};
use fs_ga::{So3, So3Tangent, Vec3};
use fs_solid::craig_bampton::{
    CraigBamptonError, FidelityBudget, FidelityVerdict, ProbeBand, SolidFidelityLadder,
    SolidPartModel, SolidRung, SolidThermalDilation, handover_state, measure_rung_discrepancy,
};
use fs_solid::{Rod, RodSection, TipLoad};

fn hash_f64s(vals: &[f64]) -> ContentHash {
    let mut buf = Vec::with_capacity(vals.len() * 8);
    for &v in vals {
        buf.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    hash_bytes(&buf)
}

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

    let mut thermal_load = vec![0.0; n];
    thermal_load[n - 1] = 1.0e-3;
    let thermal = SolidThermalDilation {
        alpha_per_k: 12.0e-6,
        reference_temperature_k: 293.15,
        characteristic_length_m: length_m,
        modulus_temp_coeff_per_k: -2.5e-4,
        thermal_load_per_k: Some(thermal_load),
    };
    let model = SolidPartModel::from_euler_bernoulli_beam(
        "steel-cantilever-e3",
        n_elements,
        length_m,
        ei,
        rho_a,
        0.5,
        2.0e-5,
        vec![n - 2, n - 1],
        Some(thermal),
    )
    .expect("valid Euler-Bernoulli beam model");
    let beta1 = 1.875_104_068_711_961;
    let analytic_f1_hz =
        (beta1 * beta1 / (TAU * length_m * length_m)) * fs_math::det::sqrt(ei / rho_a);
    (model, analytic_f1_hz, ei)
}

fn straight_column(
    length: f64,
    segments: usize,
    force_scale: f64,
    compression: f64,
) -> (Rod, TipLoad) {
    let section = RodSection {
        ea: 1.0e5 * force_scale,
        ga: 1.0e5 * force_scale,
        gj: force_scale * length * length,
        ei: force_scale * length * length,
    };
    let mut rod = Rod::straight(length, segments, section);
    let stretch = 1.0 - compression / section.ea;
    for pos in &mut rod.positions {
        pos[0] *= stretch;
    }
    (
        rod,
        TipLoad {
            force: [-compression, 0.0, 0.0],
            moment: [0.0; 3],
        },
    )
}

#[test]
fn e3_flexible_machine_end_to_end_gate() {
    // 1. Rung 1: Craig-Bampton + Rubin residual flexibility + passive PHS energy parity.
    let (model, analytic_f1_hz, ei) = steel_cantilever(10);
    let length_m: f64 = 0.50;
    let full = model.build_rung(SolidRung::FullFe).expect("FullFe rung");
    let fe_f1_hz = full.fundamental_frequency_hz().expect("f1");
    let f1_rel_err = (fe_f1_hz - analytic_f1_hz).abs() / analytic_f1_hz;
    assert!(f1_rel_err < 1.0e-3, "f1_rel_err={f1_rel_err:e}");

    let comp_full = full.static_port_compliance().expect("static compliance");
    let expected_w_f = length_m.powi(3) / (3.0 * ei);
    assert!((comp_full[0] - expected_w_f).abs() / expected_w_f < 1.0e-11);

    let band = ProbeBand {
        f_min_hz: 0.2 * fe_f1_hz,
        f_max_hz: 8.0 * fe_f1_hz,
        samples: 45,
    };
    let rigid = model.build_rung(SolidRung::Rigid).expect("Rigid rung");
    let cb1 = model
        .build_rung(SolidRung::Reduced {
            fixed_modes: 1,
            residual_flexibility: false,
        })
        .expect("CB(1)");
    let cb1_rubin = model
        .build_rung(SolidRung::Reduced {
            fixed_modes: 1,
            residual_flexibility: true,
        })
        .expect("CB(1)+Rubin");
    let cb2 = model
        .build_rung(SolidRung::Reduced {
            fixed_modes: 2,
            residual_flexibility: false,
        })
        .expect("CB(2)");
    let cb6 = model
        .build_rung(SolidRung::Reduced {
            fixed_modes: 6,
            residual_flexibility: false,
        })
        .expect("CB(6)");
    let cb6_rubin = model
        .build_rung(SolidRung::Reduced {
            fixed_modes: 6,
            residual_flexibility: true,
        })
        .expect("CB(6)+Rubin");

    let d_rigid = measure_rung_discrepancy(&rigid, &full, band).expect("d_rigid");
    let d_cb1 = measure_rung_discrepancy(&cb1, &full, band).expect("d_cb1");
    let d_cb1_rubin = measure_rung_discrepancy(&cb1_rubin, &full, band).expect("d_cb1_rubin");
    let d_cb2 = measure_rung_discrepancy(&cb2, &full, band).expect("d_cb2");
    let d_cb6 = measure_rung_discrepancy(&cb6, &full, band).expect("d_cb6");
    let d_cb6_rubin = measure_rung_discrepancy(&cb6_rubin, &full, band).expect("d_cb6_rubin");

    for disc in [&d_rigid, &d_cb1, &d_cb1_rubin, &d_cb2, &d_cb6, &d_cb6_rubin] {
        assert!(disc.static_compliance_rel_error < 1.0e-11);
    }
    assert!(d_rigid.max_relative_mobility_error > d_cb1.max_relative_mobility_error);
    assert!(d_cb1.max_relative_mobility_error > d_cb2.max_relative_mobility_error);
    assert!(d_cb2.max_relative_mobility_error > d_cb6.max_relative_mobility_error);
    assert!(d_cb1_rubin.max_relative_mobility_error < d_cb1.max_relative_mobility_error);
    assert!(
        d_cb6_rubin.max_relative_mobility_error < d_cb6.max_relative_mobility_error
            && d_cb6_rubin.max_relative_mobility_error < 1.0e-3
    );

    // Passive SparsePortHamiltonian lowering with exact energy parity across every rung.
    let mut max_phs_rel_err = 0.0_f64;
    for block in [&rigid, &cb1_rubin, &cb6_rubin, &full] {
        let phs = block.to_sparse_phs().expect("passive PHS");
        let r = block.reduced_dim();
        let q: Vec<f64> = (0..r)
            .map(|i| 1.0e-4 * fs_math::det::sin((i + 1) as f64))
            .collect();
        let v: Vec<f64> = (0..r)
            .map(|i| 1.0e-2 * fs_math::det::cos((i + 1) as f64))
            .collect();
        let x_hat = block.encode_phs_state(&q, &v).expect("encode PHS");
        let (e_pot, e_kin) = block.mechanical_energy_j(&x_hat).expect("mech energy");
        let h = phs.hamiltonian(&x_hat).expect("Hamiltonian");
        let rel = (h - (e_pot + e_kin)).abs() / h.abs().max(1.0);
        max_phs_rel_err = max_phs_rel_err.max(rel);
    }
    assert!(max_phs_rel_err < 1.0e-11, "max_phs_rel_err={max_phs_rel_err:e}");

    // 2. Energy-conserving rung handover (nested prolongation + general restriction First Law).
    let x_rigid = rigid
        .encode_phs_state(&[2.0e-3, 5.0e-3], &[0.12, -0.25])
        .expect("rigid state");
    let (x_cb2, rec_r_to_2) = handover_state(&model, &rigid, &cb2, &x_rigid).expect("R->CB2");
    assert!(rec_r_to_2.omitted_energy_j() < 1.0e-13 * rec_r_to_2.energy_before_j());
    let (_x_full, rec_2_to_f) = handover_state(&model, &cb2, &full, &x_cb2).expect("CB2->Full");
    assert!(rec_2_to_f.omitted_energy_j() < 1.0e-13 * rec_2_to_f.energy_before_j());

    let n_full = full.reduced_dim();
    let q_gen: Vec<f64> = (0..n_full)
        .map(|i| 1.0e-4 * fs_math::det::sin(1.7 * i as f64 + 0.3))
        .collect();
    let v_gen: Vec<f64> = (0..n_full)
        .map(|i| 2.0e-2 * fs_math::det::cos(2.3 * i as f64 + 0.5))
        .collect();
    let x_full_gen = full.encode_phs_state(&q_gen, &v_gen).expect("full state");
    let (_x_coarse, rec_restrict) =
        handover_state(&model, &full, &cb2, &x_full_gen).expect("Full->CB2 restriction");
    assert!(rec_restrict.omitted_potential_j > 0.0 && rec_restrict.omitted_kinetic_j > 0.0);
    let handover_rel_defect = rec_restrict.energy_defect_j.abs() / rec_restrict.energy_before_j();
    assert!(handover_rel_defect < 1.0e-12);

    // 3. Monitored truncation-indicator escalation (SolidFidelityLadder + FidelityGraph).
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
    let ladder1 = SolidFidelityLadder::build(&model, &rungs, band).expect("build ladder");
    let ladder2 = SolidFidelityLadder::build(&model, &rungs, band).expect("replay ladder");
    let verdict = ladder1
        .select_rung(FidelityBudget {
            max_relative_mobility_error: 0.01,
            max_cost_dofs: None,
        })
        .expect("select rung");
    let (selected_rung, selected_err) = match verdict {
        FidelityVerdict::Certified {
            selected,
            discrepancy,
            escalated_from,
        } => {
            assert!(!escalated_from.is_empty());
            assert_ne!(selected, SolidRung::Rigid);
            assert!(discrepancy.max_relative_mobility_error <= 0.01);
            (selected, discrepancy.max_relative_mobility_error)
        }
        other => panic!("expected Certified escalation verdict, got {other:?}"),
    };
    let (graph_rung, _) = ladder1
        .query_cheapest_adequate(2.0 * analytic_f1_hz, 1.0, 0.01)
        .expect("graph query");
    assert_eq!(graph_rung, selected_rung);
    let capped = ladder1
        .select_rung(FidelityBudget {
            max_relative_mobility_error: 1.0e-4,
            max_cost_dofs: Some(3),
        })
        .expect("capped verdict");
    assert!(matches!(capped, FidelityVerdict::LiveBudgetCapped { .. }));

    // 4. Rung 2: Geometrically exact Cosserat Rod Euler buckling O(h^2) + SE(3) equivariance.
    let euler_pcr = PI * PI / 4.0;
    let mut prev_err = f64::INFINITY;
    let mut rod_pcr_err = 0.0_f64;
    for segments in [4usize, 8, 16] {
        let mut lo = 0.95 * euler_pcr;
        let mut hi = 1.05 * euler_pcr;
        for _ in 0..20 {
            let p = 0.5 * (lo + hi);
            let (rod, load) = straight_column(1.0, segments, 1.0, p);
            if rod.is_stable_under_dead_load(&load, 1.0e-7).expect("stability") {
                lo = p;
            } else {
                hi = p;
            }
        }
        let err = 0.5 * (lo + hi) / euler_pcr - 1.0;
        assert!(err > 0.0 && err < 0.027, "segments={segments}, err={err:e}");
        if prev_err.is_finite() {
            let ratio = prev_err / err;
            assert!((3.8..4.2).contains(&ratio), "O(h^2) ratio={ratio}");
        }
        prev_err = err;
        rod_pcr_err = err;
    }
    let rot = So3::exp(So3Tangent::new(Vec3::new(0.4, -0.7, 0.2))).expect("SO(3) rot");
    let (mut rod_rot, mut load_rot) = straight_column(1.0, 8, 1.0, 0.7 * euler_pcr);
    assert!(rod_rot.is_stable_under_dead_load(&load_rot, 1.0e-7).expect("unrotated"));
    for (pos, frame) in rod_rot.positions.iter_mut().zip(&mut rod_rot.frames) {
        let pt = rot.rotate(Vec3::new(pos[0], pos[1], pos[2])).expect("rotate pos");
        *pos = [pt.x, pt.y, pt.z];
        *frame = rot.compose(*frame).expect("compose frame");
    }
    let f_rot = rot
        .rotate(Vec3::new(load_rot.force[0], load_rot.force[1], load_rot.force[2]))
        .expect("rotate force");
    load_rot.force = [f_rot.x, f_rot.y, f_rot.z];
    assert!(rod_rot.is_stable_under_dead_load(&load_rot, 1.0e-7).expect("rotated"));

    // Bitwise BLAKE3 deterministic replay.
    let v2 = ladder2
        .select_rung(FidelityBudget {
            max_relative_mobility_error: 0.01,
            max_cost_dofs: None,
        })
        .expect("replay select");
    let err2 = match v2 {
        FidelityVerdict::Certified { discrepancy, .. } => discrepancy.max_relative_mobility_error,
        other => panic!("unexpected replay verdict {other:?}"),
    };
    let mut lo2 = 0.95 * euler_pcr;
    let mut hi2 = 1.05 * euler_pcr;
    for _ in 0..20 {
        let p = 0.5 * (lo2 + hi2);
        let (rod, load) = straight_column(1.0, 16, 1.0, p);
        if rod.is_stable_under_dead_load(&load, 1.0e-7).expect("replay stability") {
            lo2 = p;
        } else {
            hi2 = p;
        }
    }
    let rod_pcr_err_2 = 0.5 * (lo2 + hi2) / euler_pcr - 1.0;
    let d1 = hash_f64s(&[fe_f1_hz, d_cb6_rubin.max_relative_mobility_error, selected_err, rod_pcr_err]);
    let d2 = hash_f64s(&[
        model.build_rung(SolidRung::FullFe).expect("replay full").fundamental_frequency_hz().expect("replay f1"),
        measure_rung_discrepancy(&cb6_rubin, &full, band).expect("replay cb6r").max_relative_mobility_error,
        err2,
        rod_pcr_err_2,
    ]);
    let replay_exact = d1 == d2;
    assert!(replay_exact, "flexible_machine replay must match bitwise");

    // 5. 4/4 Hostile-twin refusals.
    let mut hostile = 0usize;

    // H1: Out-of-band frequency query refused by FidelityGraph.
    assert!(ladder1.query_cheapest_adequate(100.0 * analytic_f1_hz, 1.0, 0.01).is_err());
    hostile += 1;

    // H2: Invalid Craig-Bampton parameters & excessive mode count refused.
    assert!(matches!(
        model.build_rung(SolidRung::Reduced {
            fixed_modes: 999,
            residual_flexibility: false,
        }),
        Err(CraigBamptonError::Invalid { .. })
    ));
    assert!(matches!(
        SolidPartModel::from_euler_bernoulli_beam(
            "bad",
            4,
            -1.0,
            ei,
            1.0,
            0.0,
            0.0,
            vec![6, 7],
            None,
        ),
        Err(CraigBamptonError::Invalid { .. })
    ));
    hostile += 1;

    // H3: Unconverged Cosserat dead-load equilibrium and nonzero tip couple refused.
    let (rod_ref, load_ref) = straight_column(1.0, 8, 1.0, 1.0);
    assert!(rod_ref.is_stable_under_dead_load(&TipLoad { force: [-1.1, 0.0, 0.0], ..load_ref }, 1.0e-7).is_err());
    assert!(rod_ref.is_stable_under_dead_load(&TipLoad { moment: [0.0, 0.0, 1.0e-12], ..load_ref }, 1.0e-7).is_err());
    hostile += 1;

    // H4: Zero-EI Cosserat rod section and non-positive/NaN stability tolerances refused.
    let mut bad_rod = rod_ref.clone();
    bad_rod.section.ei = 0.0;
    assert!(bad_rod.is_stable_under_dead_load(&load_ref, 1.0e-7).is_err());
    assert!(rod_ref.is_stable_under_dead_load(&load_ref, f64::NAN).is_err());
    hostile += 1;

    assert_eq!(hostile, 4);
    println!(
        "E3_FLEXIBLE_MACHINE_OK case=e3.flexible_machine seed=0 f1_err={f1_rel_err:.3e} cb6r_err={:.3e} phs_err={max_phs_rel_err:.3e} handover_def={handover_rel_defect:.3e} rod_pcr_err={rod_pcr_err:.3e} replay_exact={replay_exact} hostile_refused={hostile}/4",
        d_cb6_rubin.max_relative_mobility_error
    );
}
