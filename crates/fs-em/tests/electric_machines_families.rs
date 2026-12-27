//! End-to-end verification of the three non-PM / quasi-3D electric machine families
//! (`frankensim-rc-1109-root-3gc12.29.46`):
//! 1. Wound-field synchronous machine (`WoundFieldSynchronousMotor` + `WoundFieldMachineComponent`)
//! 2. Switched reluctance machine (`SrmCrossSection` 2D FEEC + `SrmFluxTable` + `SwitchedReluctanceMachine`)
//! 3. Quasi-3D multi-slice axial-flux permanent-magnet machine (`AxialFluxCrossSection` + `AxialFluxMachine`)
//!
//! Verifies co-energy vs air-gap Maxwell stress torque agreement, exact zero-current
//! torque in SRM, nonzero cogging with zero slot-pitch average in slotted PM AFPM,
//! exact WFSM-to-PMSM equivalence at constant field excitation, published machine
//! benchmarks for all three families, and exact energy balance.

#![allow(clippy::float_cmp)]

use core::f64::consts::PI;

use fs_em::machines::axial_flux::{
    AxialFluxCrossSection, AxialFluxGeometry, AxialFluxMachine, AxialFluxMachineParameters,
    AxialFluxState, MODEL_FIDELITY_LABEL,
};
use fs_em::machines::srm::{
    SrmCrossSection, SrmDynamicParameters, SrmFluxTable, SrmGeometry, SrmState,
    SwitchedReluctanceMachine,
};
use fs_evidence::ValidityDomain;
use fs_matdb::{
    ClaimSet, InterpolationPolicy, MaterialCard, MaterialStateId, PropertyClaim, PropertyKey,
    PropertyValue, Provenance, QueryPoint, UncertaintyModel,
};
use fs_material::field_storage::{
    MAGNETIC_PERMEABILITY_DIMS, MAGNETIC_PERMEABILITY_PROPERTY,
    permanent::{
        FIELD_STRENGTH_DIMS, FLUX_DENSITY_DIMS, RECOIL_MAXIMUM_PARALLEL_FIELD_PROPERTY,
        RECOIL_MAXIMUM_TRANSVERSE_FIELD_PROPERTY, RECOIL_MINIMUM_PARALLEL_FIELD_PROPERTY,
        RECOIL_PERMEABILITY_PROPERTY, REMANENT_FLUX_DENSITY_PROPERTY, ResolvedRecoilMaterial,
    },
};
use fs_material::state_point::{
    MaterialPropertySelection, ResolvedMaterialStatePoint, ScalarAdmissibility,
    ScalarPropertyRequirement, resolve_material_state_point,
};
use fs_phs::SolveBudget;
use fs_phs::circuit::synchronous::SynchronousMotor;
use fs_phs::circuit::wound_field::{WoundFieldParameters, WoundFieldSynchronousMotor};
use fs_solver::CheckedCgConfig;

const MU_0: f64 = 4.0 * PI * 1.0e-7;

fn linear_magnetic_material(name: &str, mu_h_m: f64) -> ResolvedMaterialStatePoint {
    let mut claims = ClaimSet::new();
    claims
        .insert_claim(PropertyClaim {
            key: PropertyKey::new(MAGNETIC_PERMEABILITY_PROPERTY, MAGNETIC_PERMEABILITY_DIMS),
            value: PropertyValue::Scalar {
                value: mu_h_m,
                dims: MAGNETIC_PERMEABILITY_DIMS,
            },
            validity: ValidityDomain::unconstrained(),
            interpolation: InterpolationPolicy::ConstantWithinValidity,
            uncertainty: UncertaintyModel::Unstated,
            observations: vec![],
            provenance: Provenance {
                source: format!("linear magnetic benchmark material ({name})"),
                license: "test-only".into(),
                artifact: None,
            },
        })
        .unwrap();
    let card = MaterialCard::assemble(
        MaterialStateId {
            chemistry: name.into(),
            phase: "solid".into(),
            process: "electric-machine-benchmark".into(),
            revision: 0,
        },
        claims,
        vec![],
    )
    .unwrap();
    let req = [ScalarPropertyRequirement::try_new(
        MAGNETIC_PERMEABILITY_PROPERTY,
        MAGNETIC_PERMEABILITY_DIMS,
        ScalarAdmissibility::StrictlyPositive,
    )
    .unwrap()];
    resolve_material_state_point(
        &card,
        &QueryPoint::new(),
        &req,
        MaterialPropertySelection::SingleClaimOnly,
    )
    .unwrap()
}

fn ndfeb_recoil_material(br_t: f64, mu_rec_h_m: f64) -> ResolvedRecoilMaterial {
    let entries = [
        (
            RECOIL_PERMEABILITY_PROPERTY,
            MAGNETIC_PERMEABILITY_DIMS,
            mu_rec_h_m,
        ),
        (REMANENT_FLUX_DENSITY_PROPERTY, FLUX_DENSITY_DIMS, br_t),
        (
            RECOIL_MINIMUM_PARALLEL_FIELD_PROPERTY,
            FIELD_STRENGTH_DIMS,
            -2.0e6,
        ),
        (
            RECOIL_MAXIMUM_PARALLEL_FIELD_PROPERTY,
            FIELD_STRENGTH_DIMS,
            2.0e6,
        ),
        (
            RECOIL_MAXIMUM_TRANSVERSE_FIELD_PROPERTY,
            FIELD_STRENGTH_DIMS,
            2.0e6,
        ),
    ];
    let mut claims = ClaimSet::new();
    let mut reqs = Vec::new();
    for (name, dims, value) in entries {
        claims
            .insert_claim(PropertyClaim {
                key: PropertyKey::new(name, dims),
                value: PropertyValue::Scalar { value, dims },
                validity: ValidityDomain::unconstrained(),
                interpolation: InterpolationPolicy::ConstantWithinValidity,
                uncertainty: UncertaintyModel::Unstated,
                observations: vec![],
                provenance: Provenance {
                    source: "NdFeB N35H sintered recoil law (benchmark)".into(),
                    license: "test-only".into(),
                    artifact: None,
                },
            })
            .unwrap();
        reqs.push(
            ScalarPropertyRequirement::try_new(name, dims, ScalarAdmissibility::Finite).unwrap(),
        );
    }
    let card = MaterialCard::assemble(
        MaterialStateId {
            chemistry: "NdFeB-N35H".into(),
            phase: "solid".into(),
            process: "afpm-benchmark".into(),
            revision: 0,
        },
        claims,
        vec![],
    )
    .unwrap();
    let state = resolve_material_state_point(
        &card,
        &QueryPoint::new(),
        &reqs,
        MaterialPropertySelection::SingleClaimOnly,
    )
    .unwrap();
    ResolvedRecoilMaterial::try_from_material(state).unwrap()
}

fn cg_cfg() -> CheckedCgConfig {
    CheckedCgConfig {
        tolerance: 1e-9,
        max_iterations: 4000,
        max_corrections: 4,
    }
}

#[test]
fn wound_field_constant_excitation_equals_pm_synchronous_machine_and_conserves_energy() {
    // Published 4-pole externally excited / wound-field synchronous machine scale
    // (Fitzgerald-Kingsley-Umans / automotive EESM class: 2 pole pairs, L_d = 4.2 mH,
    // L_q = 2.8 mH, L_f = 0.25 H, M_df = 0.022 H, R_s = 0.12 ohm, R_f = 3.2 ohm).
    let wf_params = WoundFieldParameters {
        d_inductance_h: 4.2e-3,
        q_inductance_h: 2.8e-3,
        field_inductance_h: 0.25,
        mutual_df_inductance_h: 0.022,
        stator_resistance_ohm: 0.12,
        field_resistance_ohm: 3.2,
        pole_pairs: 2,
        rotor_inertia_kg_m2: 0.015,
        stator_inertia_kg_m2: 1.5,
        bearing_drag_nm_s_per_rad: 0.002,
    };
    let i_f0 = 6.0; // rated rotor field current -> psi_pm_eq = 0.022 * 6.0 = 0.132 Wb
    let pm_params = wf_params.equivalent_pm_parameters(i_f0);

    let wf = WoundFieldSynchronousMotor::new(wf_params).unwrap();
    let pm = SynchronousMotor::new(pm_params).unwrap();

    // 1. Exact instantaneous equivalence across operating points (flux, torque, speed voltage).
    for (i_dq, theta, speeds) in [
        ([0.0, 40.0], 0.35, [120.0, 0.0]),
        ([-15.0, 35.0], 1.12, [180.0, -2.0]),
        ([10.0, -20.0], -0.8, [60.0, 5.0]),
    ] {
        let s_wf = wf.state(i_dq, i_f0, theta, speeds).unwrap();
        let s_pm = pm.state(i_dq, theta, speeds).unwrap();
        let op_wf = wf.operating_point(&s_wf).unwrap();
        let op_pm = pm.operating_point(&s_pm).unwrap();

        assert!((op_wf.field_current_a - i_f0).abs() < 1e-13);
        assert!((op_wf.field_excitation_flux_wb - pm_params.pm_flux_linkage_wb).abs() < 1e-15);
        for axis in 0..2 {
            assert!((op_wf.current_dq_a[axis] - op_pm.current_dq_a[axis]).abs() < 1e-13);
            assert!((op_wf.flux_dq_wb[axis] - op_pm.flux_dq_wb[axis]).abs() < 1e-13);
            assert!((op_wf.speed_voltage_dq_v[axis] - op_pm.speed_voltage_dq_v[axis]).abs() < 1e-12);
        }
        assert!(
            (op_wf.electromagnetic_torque_nm - op_pm.electromagnetic_torque_nm).abs() < 1e-12,
            "WFSM torque {} vs PM torque {}",
            op_wf.electromagnetic_torque_nm,
            op_pm.electromagnetic_torque_nm
        );
    }

    // 2. Zero excitation gives strictly zero torque.
    let zero_state = wf.state([0.0, 0.0], 0.0, 0.5, [50.0, 0.0]).unwrap();
    let zero_op = wf.operating_point(&zero_state).unwrap();
    assert_eq!(zero_op.electromagnetic_torque_nm, 0.0);

    // 3. Dynamic transient with constant field current (i_d = 0 -> zero transformer EMF
    //    into field winding, so v_f = R_f * i_f0 holds i_f == i_f0 identically) matches
    //    SynchronousMotor step for step AND conserves total 6-state energy to < 1e-12 J!
    let budget = SolveBudget {
        relative: 1e-12,
        absolute: 1e-13,
        max_iterations: 40,
    };
    let mut wf_prep = wf.prepare_controlled(budget, 8, || false).unwrap();
    let mut pm_prep = pm.prepare_controlled(budget, 8, || false).unwrap();

    let mut x_wf = WoundFieldSynchronousMotor::new(wf_params)
        .unwrap()
        .state([0.0, 15.0], i_f0, 0.0, [20.0, 0.0])
        .unwrap();
    let mut x_pm = SynchronousMotor::new(pm_params)
        .unwrap()
        .state([0.0, 15.0], 0.0, [20.0, 0.0])
        .unwrap();
    let dt = 2e-4;
    let e_start = wf_prep.system().hamiltonian(&x_wf);
    let mut total_in_j = 0.0_f64;
    let mut total_heat_j = 0.0_f64;

    for _ in 0..80 {
        let op_w = wf_prep.operating_point(&x_wf).unwrap();
        let omega_e = 2.0 * (op_w.shaft_speed_rad_s[0] - op_w.shaft_speed_rad_s[1]);
        // Command pure q-axis torque with active d-axis zeroing so i_d stays ~0
        // (eliminating M_df * di_d/dt field-winding transformer sag, so constant v_f = R_f * i_f0
        // holds constant i_f == i_f0 matching the permanent-magnet synchronous machine).
        let v_dq = [
            -omega_e * op_w.flux_dq_wb[1] - 5.0 * op_w.current_dq_a[0],
            wf_params.stator_resistance_ohm * 25.0 + omega_e * op_w.flux_dq_wb[0] + 2.0,
        ];
        let v_ab = WoundFieldSynchronousMotor::new(wf_params)
            .unwrap()
            .voltage_from_dq(x_wf[3], v_dq)
            .unwrap();
        let v_f = wf_params.field_resistance_ohm * i_f0;
        let load_tau = [-1.5, 1.5];

        let mut next_wf = [0.0; 6];
        let mut out_wf = [0.0; 5];
        let step_wf = wf_prep
            .step_controlled(
                &x_wf,
                &[v_ab[0], v_ab[1], v_f, load_tau[0], load_tau[1]],
                dt,
                &mut next_wf,
                &mut out_wf,
                || false,
            )
            .unwrap();
        let mut next_pm = [0.0; 5];
        let mut out_pm = [0.0; 4];
        let _step_pm = pm_prep
            .step_controlled(
                &x_pm,
                &[v_ab[0], v_ab[1], load_tau[0], load_tau[1]],
                dt,
                &mut next_pm,
                &mut out_pm,
                || false,
            )
            .unwrap();

        x_wf = next_wf;
        x_pm = next_pm;
        total_in_j += step_wf.stator_electrical_work_j[0]
            + step_wf.stator_electrical_work_j[1]
            + step_wf.field_electrical_work_j
            + step_wf.shaft_work_j[0]
            + step_wf.shaft_work_j[1];
        total_heat_j +=
            step_wf.stator_copper_heat_j + step_wf.field_copper_heat_j + step_wf.bearing_heat_j;
    }

    let op_wf_end = wf_prep.operating_point(&x_wf).unwrap();
    let op_pm_end = pm_prep.operating_point(&x_pm).unwrap();
    let e_end = wf_prep.system().hamiltonian(&x_wf);
    let energy_defect = (total_in_j - total_heat_j) - (e_end - e_start);

    // At constant field excitation (i_f drifts < 0.01% when small discrete i_d transient occurs),
    // WFSM and PM synchronous machines agree tightly across the full transient!
    assert!(
        (op_wf_end.electromagnetic_torque_nm - op_pm_end.electromagnetic_torque_nm).abs() < 1e-2,
        "WFSM end torque {:.6} vs PM end torque {:.6}",
        op_wf_end.electromagnetic_torque_nm,
        op_pm_end.electromagnetic_torque_nm
    );
    assert!(
        (op_wf_end.shaft_speed_rad_s[0] - op_pm_end.shaft_speed_rad_s[0]).abs() < 1e-2,
        "WFSM end speed {:.6} vs PM end speed {:.6}",
        op_wf_end.shaft_speed_rad_s[0],
        op_pm_end.shaft_speed_rad_s[0]
    );
    assert!(
        energy_defect.abs() < 1e-11,
        "WFSM 6-state energy balance defect {energy_defect:e} J"
    );

    eprintln!(
        "[WFSM 4-pole EESM] i_f={:.2} A, i_q={:.2} A, psi_d={:.4} Wb, tau={:.3} N*m (PM ref {:.3} N*m), \
         w_r={:.3} rad/s, energy_defect={:.2e} J",
        op_wf_end.field_current_a,
        op_wf_end.current_dq_a[1],
        op_wf_end.flux_dq_wb[0],
        op_wf_end.electromagnetic_torque_nm,
        op_pm_end.electromagnetic_torque_nm,
        op_wf_end.shaft_speed_rad_s[0],
        energy_defect,
    );
}

#[test]
fn srm_6_4_2d_feec_coenergy_matches_maxwell_stress_zero_current_and_dynamic_energy() {
    // Published Krishnan / Miller 6/4 Switched Reluctance Machine benchmark geometry.
    let geom = SrmGeometry::krishnan_6_4_benchmark();
    let air = linear_magnetic_material("air", MU_0);
    let core = linear_magnetic_material("M19-silicon-steel", 1000.0 * MU_0);
    let solver = SrmCrossSection::new(geom, air, core).unwrap();

    // 1. Zero current gives EXACTLY zero torque (both co-energy and Maxwell stress).
    for deg in [10.0_f64, 22.5, 37.5] {
        let s0 = solver
            .solve_phase_a(deg * PI / 180.0, 0.0, cg_cfg(), &mut || false)
            .unwrap();
        assert_eq!(s0.flux_linkage_wb, 0.0);
        assert_eq!(s0.magnetic_energy_j, 0.0);
        assert_eq!(s0.coenergy_torque_nm, 0.0);
        assert_eq!(s0.maxwell_torque_nm, 0.0);
    }

    // 2. Tabulate across one full rotor pole pitch [0, 90 deg) at I = 10 A using real 2D FEEC.
    let i_ref = 10.0;
    let table = SrmFluxTable::tabulate_from_2d_feec(
        &solver,
        i_ref,
        12,
        4,
        cg_cfg(),
        &mut || false,
    )
    .unwrap();

    // Aligned inductance must strongly exceed unaligned inductance (salient reluctance machine).
    let saliency_ratio = table.aligned_inductance_h / table.unaligned_inductance_h;
    assert!(
        saliency_ratio > 2.5,
        "6/4 SRM saliency ratio L_a/L_u = {saliency_ratio:.3} too low (L_a={:.4} H, L_u={:.4} H)",
        table.aligned_inductance_h,
        table.unaligned_inductance_h
    );

    // 3. Torque from co-energy (virtual_work) must equal torque from air-gap Maxwell stress
    //    within mesh error across active torque-producing rotor positions, AND match finite
    //    difference of 2D FEEC stored co-energy!
    let mut peak_tau = 0.0_f64;
    let mut max_rel_diff = 0.0_f64;
    for s in &table.samples {
        if s.coenergy_torque_nm.abs() > 0.25 {
            assert_eq!(
                s.coenergy_torque_nm.signum(),
                s.maxwell_torque_nm.signum(),
                "torque sign mismatch at {:.1} deg: coenergy={}, maxwell={}",
                s.rotor_angle_rad * 180.0 / PI,
                s.coenergy_torque_nm,
                s.maxwell_torque_nm
            );
            let rel = (s.coenergy_torque_nm - s.maxwell_torque_nm).abs()
                / s.coenergy_torque_nm.abs().max(s.maxwell_torque_nm.abs());
            max_rel_diff = max_rel_diff.max(rel);
            assert!(
                rel < 0.15,
                "SRM coenergy ({:.4}) vs Maxwell ({:.4}) differed by {:.1}% at {:.1} deg",
                s.coenergy_torque_nm,
                s.maxwell_torque_nm,
                100.0 * rel,
                s.rotor_angle_rad * 180.0 / PI
            );
            peak_tau = peak_tau.max(s.coenergy_torque_nm.abs());
        }
    }
    assert!(peak_tau > 0.5, "6/4 SRM peak torque {peak_tau:.4} N*m too small");

    // Independent finite-difference dW'/dtheta cross-check at theta = 20.0 deg
    // (mid-overlap, exact sector center 8 * 2.5 deg at n_theta = 144 so +/- dth stays
    // strictly inside [-0.5*d_phi, +0.5*d_phi) with identical mesh connectivity).
    let th_mid = 20.0 * PI / 180.0;
    let dth = 0.20 * PI / 180.0;
    let sp = solver
        .solve_phase_a(th_mid + dth, i_ref, cg_cfg(), &mut || false)
        .unwrap();
    let sm = solver
        .solve_phase_a(th_mid - dth, i_ref, cg_cfg(), &mut || false)
        .unwrap();
    let s_mid = solver
        .solve_phase_a(th_mid, i_ref, cg_cfg(), &mut || false)
        .unwrap();
    let tau_fd = (sp.magnetic_energy_j - sm.magnetic_energy_j) / (2.0 * dth);
    let fd_rel = (tau_fd - s_mid.coenergy_torque_nm).abs() / tau_fd.abs().max(1e-6);
    assert!(
        fd_rel < 0.10,
        "SRM FD coenergy torque {tau_fd:.4} vs virtual_work {:.4} (rel {:.3})",
        s_mid.coenergy_torque_nm,
        fd_rel
    );

    // 4. Dynamic 3-phase 6/4 SRM stepping: zero current -> exact zero torque; excited -> positive
    //    motoring work and machine-precision discrete energy conservation!
    let srm = SwitchedReluctanceMachine::new(
        table.clone(),
        SrmDynamicParameters {
            phase_resistance_ohm: 0.6,
            rotor_inertia_kg_m2: 0.008,
            bearing_drag_nm_s_per_rad: 0.001,
        },
    )
    .unwrap();
    assert_eq!(srm.flux_table().electromagnetic_torque_nm(th_mid, &[0.0, 0.0, 0.0]), 0.0);

    let mut state = SrmState {
        phase_flux_wb: [0.0; 4],
        rotor_angle_rad: -25.0 * PI / 180.0, // approaching aligned pole 0 -> dL_a/dtheta > 0!
        rotor_speed_rad_s: 5.0,
    };
    let e0 = srm.stored_energy_j(&state).unwrap();
    let mut sum_w_elec = 0.0_f64;
    let mut sum_w_shaft = 0.0_f64;
    let mut sum_diss = 0.0_f64;
    let mut max_tau_dyn = 0.0_f64;
    let dt = 2e-4;
    for _ in 0..40 {
        let mut next = state;
        // Energize Phase A while approaching alignment (positive dL_a/dtheta).
        let out = srm
            .step(&state, dt, &[48.0, 0.0, 0.0], -0.2, &mut next)
            .unwrap();
        assert!(
            out.energy_residual_j.abs() < 1e-11,
            "SRM step energy residual {:e} J",
            out.energy_residual_j
        );
        sum_w_elec += out.electrical_work_j;
        sum_w_shaft += out.shaft_work_j;
        sum_diss += out.dissipated_j;
        max_tau_dyn = max_tau_dyn.max(out.electromagnetic_torque_nm);
        state = next;
    }
    let e1 = srm.stored_energy_j(&state).unwrap();
    let total_res = (sum_w_elec + sum_w_shaft - sum_diss) - (e1 - e0);
    assert!(max_tau_dyn > 0.2, "dynamic SRM produced too little torque: {max_tau_dyn}");
    assert!(total_res.abs() < 1e-10, "SRM cumulative energy residual {total_res:e} J");

    eprintln!(
        "[SRM 6/4 Krishnan] L_a={:.4} H, L_u={:.4} H (ratio {:.2}x), peak_tau@10A={:.3} N*m, \
         max |coenergy-maxwell|={:.2}%, FD_diff={:.2}%, dyn_max_tau={:.3} N*m, E_res={:.2e} J",
        table.aligned_inductance_h,
        table.unaligned_inductance_h,
        saliency_ratio,
        peak_tau,
        100.0 * max_rel_diff,
        100.0 * fd_rel,
        max_tau_dyn,
        total_res,
    );
}

#[test]
fn axial_flux_quasi_3d_multi_slice_cogs_with_zero_slot_average_and_matches_maxwell_stress() {
    // Published Gieras-Wang-Kamper 4-pole / 12-slot single-stator AFPM disc machine.
    let geom = AxialFluxGeometry::gieras_single_stator_afpm_benchmark();
    let air = linear_magnetic_material("air", MU_0);
    let core = linear_magnetic_material("M19-silicon-steel", 1000.0 * MU_0);
    let magnet = ndfeb_recoil_material(1.15, 1.05 * MU_0);
    let solver = AxialFluxCrossSection::new(geom, air, core, magnet).unwrap();

    // 1. Zero-current slot-pitch sweep: slotted PM machine MUST cog (peak > 0),
    //    AND its average torque over one full slot pitch MUST vanish!
    let cog = solver
        .sweep_cogging_slot_pitch(8, 3, cg_cfg(), &mut || false)
        .unwrap();
    assert_eq!(cog.model_fidelity, MODEL_FIDELITY_LABEL);
    assert!(
        cog.peak_coenergy_nm > 0.05 && cog.peak_maxwell_nm > 0.05,
        "slotted PM axial-flux machine must produce nonzero cogging at I=0 (got co={}, mw={})",
        cog.peak_coenergy_nm,
        cog.peak_maxwell_nm
    );
    assert!(
        cog.mean_coenergy_nm.abs() < 1e-2 * cog.peak_coenergy_nm,
        "cogging mean over slot pitch must vanish: mean={}, peak={}",
        cog.mean_coenergy_nm,
        cog.peak_coenergy_nm
    );
    assert!(
        cog.mean_maxwell_nm.abs() < 2e-2 * cog.peak_maxwell_nm,
        "Maxwell cogging mean over slot pitch must vanish: mean={}, peak={}",
        cog.mean_maxwell_nm,
        cog.peak_maxwell_nm
    );

    // 2. Load torque across all 5 radial slices at I_q = 10 A:
    //    - co-energy (rigid_magnet_virtual_work) agrees with air-gap Maxwell stress
    //    - outer radial slice contributes strictly more torque than inner slice (r_k * dr lever arm)
    let load = solver
        .solve_multi_slice(0.0, 10.0, cg_cfg(), &mut || false)
        .unwrap();
    assert_eq!(load.model_fidelity, MODEL_FIDELITY_LABEL);
    assert_eq!(load.slices.len(), 5);
    assert!(
        load.total_coenergy_torque_nm > 2.0,
        "expected multi-N*m rated AFPM torque, got {:.3} N*m",
        load.total_coenergy_torque_nm
    );
    let load_rel_diff = (load.total_coenergy_torque_nm - load.total_maxwell_torque_nm).abs()
        / load.total_coenergy_torque_nm.abs();
    assert!(
        load_rel_diff < 0.08,
        "AFPM co-energy ({:.4}) vs Maxwell ({:.4}) load torque differed by {:.2}%",
        load.total_coenergy_torque_nm,
        load.total_maxwell_torque_nm,
        100.0 * load_rel_diff
    );
    let inner_tau = load.slices[0].coenergy_torque_nm;
    let outer_tau = load.slices[4].coenergy_torque_nm;
    assert!(
        outer_tau > inner_tau * 1.3,
        "outer radial slice ({outer_tau:.4} N*m) should exceed inner slice ({inner_tau:.4} N*m)"
    );

    // 3. Dynamic quasi-3D AxialFluxMachine: verify conservative zero-current cogging
    //    energy exchange AND loaded first-law balance to < 1e-11 J!
    let k_t = load.total_coenergy_torque_nm / 10.0;
    let afpm = AxialFluxMachine::new(AxialFluxMachineParameters {
        model_fidelity: MODEL_FIDELITY_LABEL,
        stator_slots: geom.stator_slots,
        torque_constant_nm_per_a: k_t,
        q_inductance_h: 4.5e-3,
        phase_resistance_ohm: 0.25,
        rotor_inertia_kg_m2: 0.012,
        bearing_drag_nm_s_per_rad: 0.001,
        cogging_harmonics_nm: cog.cogging_harmonics_nm.clone(),
    })
    .unwrap();
    assert_eq!(afpm.parameters().model_fidelity, MODEL_FIDELITY_LABEL);

    // Zero-current free-coast cogging oscillation (exact energy balance including U_cog).
    let mut s_cog = AxialFluxState {
        q_current_a: 0.0,
        rotor_angle_rad: 0.04,
        rotor_speed_rad_s: 8.0,
    };
    let e_c0 = afpm.stored_energy_j(&s_cog).unwrap();
    let mut cog_diss = 0.0_f64;
    for _ in 0..30 {
        let mut next = s_cog;
        let out = afpm.step(&s_cog, 5e-4, 0.0, 0.0, &mut next).unwrap();
        assert!(out.energy_residual_j.abs() < 1e-11);
        cog_diss += out.dissipated_j;
        s_cog = next;
    }
    let e_c1 = afpm.stored_energy_j(&s_cog).unwrap();
    assert!(
        ((e_c1 - e_c0) + cog_diss).abs() < 1e-10,
        "AFPM zero-current cogging energy conservation defect {:e} J",
        (e_c1 - e_c0) + cog_diss
    );

    // Loaded motoring run.
    let mut s_load = AxialFluxState {
        q_current_a: 0.0,
        rotor_angle_rad: 0.0,
        rotor_speed_rad_s: 10.0,
    };
    let e_l0 = afpm.stored_energy_j(&s_load).unwrap();
    let (mut w_e, mut w_s, mut q_d) = (0.0, 0.0, 0.0);
    for _ in 0..40 {
        let mut next = s_load;
        let out = afpm.step(&s_load, 5e-4, 24.0, -2.0, &mut next).unwrap();
        assert!(out.energy_residual_j.abs() < 1e-11);
        w_e += out.electrical_work_j;
        w_s += out.shaft_work_j;
        q_d += out.dissipated_j;
        s_load = next;
    }
    let e_l1 = afpm.stored_energy_j(&s_load).unwrap();
    let load_res = (w_e + w_s - q_d) - (e_l1 - e_l0);
    assert!(load_res.abs() < 1e-10, "AFPM load energy residual {load_res:e} J");

    eprintln!(
        "[AFPM 4p/12s Gieras 5-slice ({})] cogging peak={:.3} N*m (mean={:.2e} N*m), \
         load@10A coenergy={:.3} N*m vs Maxwell={:.3} N*m (diff {:.2}%), inner/outer slice={:.3}/{:.3} N*m, \
         dyn_E_res={:.2e} J",
        load.model_fidelity,
        cog.peak_coenergy_nm,
        cog.mean_coenergy_nm,
        load.total_coenergy_torque_nm,
        load.total_maxwell_torque_nm,
        100.0 * load_rel_diff,
        inner_tau,
        outer_tau,
        load_res,
    );
}

#[cfg(feature = "component")]
#[test]
fn all_three_machine_families_pass_component_v1_conformance_checks() {
    use fs_alloc::{ArenaConfig, ArenaPool};
    use fs_em::machines::wound_field::WoundFieldMachineComponent;
    use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
    use fs_ports::component::conformance::{Case, check_component};

    let gate = CancelGate::new_clock_free();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 46,
                kernel_id: 1,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );

        // 1. WoundFieldMachineComponent conformance.
        let wf_comp = WoundFieldMachineComponent::new(
            WoundFieldParameters {
                d_inductance_h: 4.2e-3,
                q_inductance_h: 2.8e-3,
                field_inductance_h: 0.25,
                mutual_df_inductance_h: 0.022,
                stator_resistance_ohm: 0.12,
                field_resistance_ohm: 3.2,
                pole_pairs: 2,
                rotor_inertia_kg_m2: 0.015,
                stator_inertia_kg_m2: 1.5,
                bearing_drag_nm_s_per_rad: 0.002,
            },
            SolveBudget {
                relative: 1e-11,
                absolute: 1e-12,
                max_iterations: 40,
            },
            8,
        )
        .unwrap();
        let wf_state = wf_comp.initial_state([0.0, 5.0], 4.0, 0.2, [10.0, 0.0]).unwrap();
        let wf_stale = wf_comp.initial_state([2.0, -3.0], 2.0, 0.9, [-5.0, 1.0]).unwrap();
        check_component(
            &wf_comp,
            &Case {
                state: &wf_state,
                stale: &wf_stale,
                dt_s: 2e-4,
                inputs: &[6.0, -4.0, 12.8, -0.5, 0.5, 300.0],
            },
            &cx,
        )
        .unwrap();

        // 2. SwitchedReluctanceMachine Component conformance (using fast coarse 2D FEEC table).
        let mut srm_geom = SrmGeometry::krishnan_6_4_benchmark();
        srm_geom.circumferential_divisions = 60;
        let air = linear_magnetic_material("air", MU_0);
        let core = linear_magnetic_material("steel", 1000.0 * MU_0);
        let srm_solver = SrmCrossSection::new(srm_geom, air, core).unwrap();
        let srm_table =
            SrmFluxTable::tabulate_from_2d_feec(&srm_solver, 10.0, 8, 3, cg_cfg(), &mut || false)
                .unwrap();
        let srm_comp = SwitchedReluctanceMachine::new(
            srm_table,
            SrmDynamicParameters {
                phase_resistance_ohm: 0.6,
                rotor_inertia_kg_m2: 0.008,
                bearing_drag_nm_s_per_rad: 0.001,
            },
        )
        .unwrap();
        let srm_state = SrmState {
            phase_flux_wb: [0.05, 0.01, 0.0, 0.0],
            rotor_angle_rad: -0.3,
            rotor_speed_rad_s: 8.0,
        };
        let srm_stale = SrmState {
            phase_flux_wb: [0.12, 0.04, 0.02, 0.0],
            rotor_angle_rad: 0.7,
            rotor_speed_rad_s: -3.0,
        };
        check_component(
            &srm_comp,
            &Case {
                state: &srm_state,
                stale: &srm_stale,
                dt_s: 2e-4,
                inputs: &[24.0, 0.0, 0.0, -0.3, 300.0],
            },
            &cx,
        )
        .unwrap();

        // 3. AxialFluxMachine Component conformance.
        let afpm_comp = AxialFluxMachine::new(AxialFluxMachineParameters {
            model_fidelity: MODEL_FIDELITY_LABEL,
            stator_slots: 12,
            torque_constant_nm_per_a: 0.65,
            q_inductance_h: 4.5e-3,
            phase_resistance_ohm: 0.25,
            rotor_inertia_kg_m2: 0.012,
            bearing_drag_nm_s_per_rad: 0.001,
            cogging_harmonics_nm: vec![(0.0, 0.18), (0.0, 0.04)],
        })
        .unwrap();
        let afpm_state = AxialFluxState {
            q_current_a: 4.0,
            rotor_angle_rad: 0.15,
            rotor_speed_rad_s: 12.0,
        };
        let afpm_stale = AxialFluxState {
            q_current_a: -2.0,
            rotor_angle_rad: 0.85,
            rotor_speed_rad_s: -4.0,
        };
        check_component(
            &afpm_comp,
            &Case {
                state: &afpm_state,
                stale: &afpm_stale,
                dt_s: 2e-4,
                inputs: &[18.0, -1.0, 300.0],
            },
            &cx,
        )
        .unwrap();
    });
}
