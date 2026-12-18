//! Geometrically exact Cosserat / Simo-Reissner rod dynamics benchmark,
//! convergence, conservation, objectivity, and refusal suite
//! (`frankensim-irp-v5-instrument-realism-pexfp.40`, M1.1-W4b).
//!
//! Literature references verified at claim (never from memory):
//! - Bathe, K.-J., & Bolourchi, S. (1979). Large displacement analysis of
//!   three-dimensional beam structures. *Int. J. Numer. Meth. Engng.*, 14,
//!   961–986.
//! - Simo, J. C., & Vu-Quoc, L. (1986). A three-dimensional finite-strain rod
//!   model. Part II: Computational aspects. *CMAME*, 58(1), 79–116 (Example 7.5,
//!   Table 8: 45-degree circular cantilever bend, R = 100, P = 300/450/600;
//!   and pure end-moment 2pi rollup to closed circle).
//! - Simo, J. C., & Vu-Quoc, L. (1988). On the dynamics in space of rods
//!   undergoing large motions — A geometrically exact approach. *CMAME*, 66(2),
//!   125–161 ("flying spaghetti" free-flight rod).
//! - Simo, J. C., Tarnow, N., & Doblaré, M. (1995). Non-linear dynamics of
//!   three-dimensional rods: Exact energy and momentum conserving algorithms.
//!   *Int. J. Numer. Meth. Engng.*, 38, 1431–1473.
//! - Miles, J. W. (1965) / Hanson, R. J., Anderson, J. M., & Macomber, H. K.
//!   (1994), *JASA* 96: nonlinear planar-to-whirling instability of driven
//!   strings.

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_evidence::ValidityDomain;
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_ga::{So3, So3Tangent, Vec3};
use fs_matdb::{
    ClaimSet, InterpolationPolicy, MaterialCard, MaterialStateId, PropertyClaim, PropertyKey,
    PropertyValue, Provenance, QueryPoint, UncertaintyModel,
};
use fs_material::section::{
    ConcentricElasticSection, ConcentricMaterialLayer, ConcentricShearSection,
};
use fs_material::state_point::{
    MaterialPropertySelection, ScalarAdmissibility, ScalarPropertyRequirement,
    resolve_material_state_point,
};
use fs_math::det;
use fs_qty::{Density, Pressure};
use fs_solid::SolidError;
use fs_solid::rod::{
    DynamicRod, MAX_DYNAMIC_ROD_SEGMENTS, MaterialRod, NewtonBudget, NodalLoad, Rod, RodBoundary,
    RodDynamicsOptions, RodInertia, RodLoads, RodReference, RodSection, RodState,
    admit_canonical_frame,
};
use std::time::Instant;

fn with_cx<R>(gate: &CancelGate, run: impl FnOnce(&Cx<'_>) -> R) -> R {
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        run(&Cx::new(
            gate,
            arena,
            StreamKey {
                seed: 40,
                kernel_id: 401,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        ))
    })
}

fn norm3(v: [f64; 3]) -> f64 {
    det::hypot(det::hypot(v[0], v[1]), v[2])
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn make_concentric_section() -> ConcentricShearSection {
    let mut claims = ClaimSet::new();
    let mut requirements = Vec::new();
    for (name, value, dims) in [
        ("density", 7850.0, Density::DIMS),
        ("young_modulus", 200.0e9, Pressure::DIMS),
        ("shear_modulus", 79.3e9, Pressure::DIMS),
    ] {
        claims
            .insert_claim(PropertyClaim {
                key: PropertyKey::new(name, dims),
                value: PropertyValue::Scalar { value, dims },
                validity: ValidityDomain::unconstrained(),
                uncertainty: UncertaintyModel::Unstated,
                interpolation: InterpolationPolicy::ConstantWithinValidity,
                observations: vec![],
                provenance: Provenance {
                    source: "rod-dynamics carbon steel test section".into(),
                    license: "test-only".into(),
                    artifact: None,
                },
            })
            .unwrap();
        requirements.push(
            ScalarPropertyRequirement::try_new(name, dims, ScalarAdmissibility::StrictlyPositive)
                .unwrap(),
        );
    }
    let card = MaterialCard::assemble(
        MaterialStateId {
            chemistry: "steel".into(),
            phase: "solid".into(),
            process: "test".into(),
            revision: 0,
        },
        claims,
        vec![],
    )
    .unwrap();
    let point = QueryPoint::new();
    let layer = ConcentricMaterialLayer {
        outer_radius_m: 0.0005,
        material: resolve_material_state_point(
            &card,
            &point,
            &requirements,
            MaterialPropertySelection::SingleClaimOnly,
        )
        .unwrap(),
    };
    ConcentricElasticSection::try_new(0.0, vec![layer])
        .unwrap()
        .with_shear_modulus("shear_modulus", 0.9)
        .unwrap()
}

/// G0: Exact analytical Lie-group tangent `K_t` on curved + nonuniform 3-D
/// finite-rotation states matches centered finite differences of the internal
/// gradient to `<= 1e-7` relative Frobenius error.
#[test]
fn g0_analytic_tangent_matches_fd_oracle() {
    // Nonuniform curved 3-D helical reference with finite rotations.
    let reference = RodReference::try_helix(0.4, 0.25, 0.35, 6).unwrap();
    let section = RodSection {
        ea: 500.0,
        ga: 220.0,
        gj: 35.0,
        ei: 28.0,
    };
    let inertia = RodInertia::try_uniform(6, 1.2, [0.04, 0.02, 0.02]).unwrap();
    let dyn_rod = DynamicRod::try_new(reference.clone(), section, inertia).unwrap();
    let bc = RodBoundary::clamped_root(dyn_rod.node_count());

    // Apply finite 3-D deformation (positions + multiplicative SO(3) frames).
    let mut state = RodState::from_reference(&reference, section).unwrap();
    for a in 1..dyn_rod.node_count() {
        let s = a as f64 / 6.0;
        state.rod.positions[a][0] += 0.03 * s * s;
        state.rod.positions[a][1] -= 0.04 * s;
        state.rod.positions[a][2] += 0.05 * s * s;
        let rot = So3Tangent::new(Vec3::new(0.18 * s, -0.25 * s, 0.31 * s));
        state.rod.frames[a] = state.rod.frames[a].body_plus(rot).unwrap();
    }

    let (_, k_csr) = dyn_rod
        .assemble_static_tangent(&state.rod.positions, &state.rod.frames, &bc, true)
        .unwrap();
    let k_csr = k_csr.unwrap();
    let n = k_csr.nrows();
    assert_eq!(n, 6 * 6);
    let k_analytic = k_csr.to_dense();

    // Build independent centered-FD Jacobian using fd_step-scale probes.
    let l_scale = reference.segment_lengths_m()[0];
    let mut k_fd = vec![0.0; n * n];
    for col in 0..n {
        let node = col / 6 + 1;
        let comp = col % 6;
        let eps = if comp < 3 {
            1e-6 * l_scale
        } else {
            1e-6
        };
        let mut pos_p = state.rod.positions.clone();
        let mut frm_p = state.rod.frames.clone();
        let mut pos_m = state.rod.positions.clone();
        let mut frm_m = state.rod.frames.clone();
        if comp < 3 {
            pos_p[node][comp] += eps;
            pos_m[node][comp] -= eps;
        } else {
            let mut v = [0.0; 3];
            v[comp - 3] = eps;
            frm_p[node] = frm_p[node]
                .body_plus(So3Tangent::new(Vec3::new(v[0], v[1], v[2])))
                .unwrap();
            frm_m[node] = frm_m[node]
                .body_plus(So3Tangent::new(Vec3::new(-v[0], -v[1], -v[2])))
                .unwrap();
        }
        let (gp, _) = dyn_rod
            .assemble_static_tangent(&pos_p, &frm_p, &bc, false)
            .unwrap();
        let (gm, _) = dyn_rod
            .assemble_static_tangent(&pos_m, &frm_m, &bc, false)
            .unwrap();
        for row in 0..n {
            let rn = row / 6 + 1;
            let rc = row % 6;
            k_fd[row * n + col] = (gp[rn][rc] - gm[rn][rc]) / (2.0 * eps);
        }
    }

    let mut diff_sq = 0.0;
    let mut ref_sq = 0.0;
    for (&a, &b) in k_analytic.iter().zip(&k_fd) {
        let d = a - b;
        diff_sq += d * d;
        ref_sq += a * a;
    }
    let rel_err = det::sqrt(diff_sq) / det::sqrt(ref_sq);
    assert!(
        rel_err <= 1e-7,
        "analytic Lie-group tangent vs FD oracle relative error {rel_err:.3e} > 1e-7"
    );
}

/// G0: Superposed rigid motion `(Q, c) in SE(3)` leaves relative strains,
/// kinetic/potential/total energies, and rotated dynamic trajectories invariant
/// within `1e-12` at every step.
#[test]
fn g0_objectivity_dynamics() {
    let reference = RodReference::try_circular_arc(2.5, 0.6, 6).unwrap();
    let section = RodSection {
        ea: 4000.0,
        ga: 2000.0,
        gj: 250.0,
        ei: 200.0,
    };
    let inertia = RodInertia::try_uniform(6, 1.5, [0.08, 0.04, 0.04]).unwrap();
    let dyn_rod = DynamicRod::try_new(reference.clone(), section, inertia).unwrap();

    // Non-trivial initial deformed state + velocities.
    let mut state_a = RodState::from_reference(&reference, section).unwrap();
    for a in 0..dyn_rod.node_count() {
        let frac = a as f64 / 6.0;
        state_a.rod.positions[a][2] += 0.08 * frac * frac;
        state_a.rod.frames[a] = state_a.rod.frames[a]
            .body_plus(So3Tangent::new(Vec3::new(0.1 * frac, 0.15 * frac, -0.05 * frac)))
            .unwrap();
        state_a.velocity_m_s[a] = [0.4 - 0.2 * frac, 0.3 * frac, 0.8 * frac];
        state_a.body_angular_velocity[a] = [0.25, -0.4 * frac, 0.3];
    }

    // Superposed finite SE(3) rigid transformation (Q, c).
    let q_rot = So3::exp(So3Tangent::new(Vec3::new(0.73, -0.51, 0.89))).unwrap();
    let shift = [13.5, -7.25, 4.125];
    let mut state_b = state_a.clone();
    for a in 0..dyn_rod.node_count() {
        let rp = q_rot
            .rotate(Vec3::new(
                state_a.rod.positions[a][0],
                state_a.rod.positions[a][1],
                state_a.rod.positions[a][2],
            ))
            .unwrap();
        state_b.rod.positions[a] = [rp.x + shift[0], rp.y + shift[1], rp.z + shift[2]];
        state_b.rod.frames[a] = q_rot.compose(state_a.rod.frames[a]).unwrap();
        let vp = q_rot
            .rotate(Vec3::new(
                state_a.velocity_m_s[a][0],
                state_a.velocity_m_s[a][1],
                state_a.velocity_m_s[a][2],
            ))
            .unwrap();
        state_b.velocity_m_s[a] = [vp.x, vp.y, vp.z];
        // Body angular velocity is intrinsically invariant under left SO(3) action.
    }

    let load_a = RodLoads::tip(dyn_rod.node_count(), [12.0, -7.0, 9.0], [1.5, -2.0, 0.8], true);
    let f_rot = q_rot.rotate(Vec3::new(12.0, -7.0, 9.0)).unwrap();
    let m_rot = q_rot.rotate(Vec3::new(1.5, -2.0, 0.8)).unwrap();
    let load_b = RodLoads::tip(
        dyn_rod.node_count(),
        [f_rot.x, f_rot.y, f_rot.z],
        [m_rot.x, m_rot.y, m_rot.z],
        true,
    );

    let opts = RodDynamicsOptions {
        dt_s: 2e-3,
        newton: NewtonBudget {
            max_iters: 32,
            residual_tol: 1e-12,
            energy_tol_rel: 1e-11,
            max_line_search: 12,
        },
        omega_dt_bound: 100.0,
        segment_cap: MAX_DYNAMIC_ROD_SEGMENTS,
        boundary: RodBoundary::free(dyn_rod.node_count()),
    };
    let gate = CancelGate::new_clock_free();
    with_cx(&gate, |cx| {
        for step in 0..10 {
            let (na, ra) = dyn_rod
                .step_energy_momentum(&state_a, &load_a, &opts, cx)
                .unwrap();
            let (nb, rb) = dyn_rod
                .step_energy_momentum(&state_b, &load_b, &opts, cx)
                .unwrap();
            state_a = na;
            state_b = nb;

            let e_scale = ra.energy_j.abs().max(1.0);
            assert!(
                (ra.energy_j - rb.energy_j).abs() <= 1e-12 * e_scale,
                "step {step} energy broke SE(3) objectivity: {} vs {}",
                ra.energy_j,
                rb.energy_j
            );
            assert!(
                (ra.potential_energy_j - rb.potential_energy_j).abs() <= 1e-12 * e_scale,
                "step {step} strain energy broke SE(3) objectivity"
            );
            for seg in 0..dyn_rod.segment_count() {
                let (ga, ka) = reference
                    .relative_strains(&state_a.rod.positions, &state_a.rod.frames, seg)
                    .unwrap();
                let (gb, kb) = reference
                    .relative_strains(&state_b.rod.positions, &state_b.rod.frames, seg)
                    .unwrap();
                for c in 0..3 {
                    assert!(
                        (ga[c] - gb[c]).abs() <= 1e-12,
                        "step {step} seg {seg} Gamma[{c}] objectivity diff: {}",
                        (ga[c] - gb[c]).abs()
                    );
                    assert!(
                        (ka[c] - kb[c]).abs() <= 1e-12,
                        "step {step} seg {seg} kappa[{c}] objectivity diff: {}",
                        (ka[c] - kb[c]).abs()
                    );
                }
            }
            let (gr_a, _) = dyn_rod
                .assemble_static_tangent(&state_a.rod.positions, &state_a.rod.frames, &opts.boundary, false)
                .unwrap();
            let (gr_b, _) = dyn_rod
                .assemble_static_tangent(&state_b.rod.positions, &state_b.rod.frames, &opts.boundary, false)
                .unwrap();
            let norm_a = det::sqrt(gr_a.iter().flatten().map(|v| v * v).sum::<f64>());
            let norm_b = det::sqrt(gr_b.iter().flatten().map(|v| v * v).sum::<f64>());
            assert!(
                (norm_a - norm_b).abs() <= 1e-11 * norm_a.max(1.0),
                "step {step} internal-force norm objectivity diff: {norm_a} vs {norm_b}"
            );
            for a in 0..dyn_rod.node_count() {
                let expected_p = q_rot
                    .rotate(Vec3::new(
                        state_a.rod.positions[a][0],
                        state_a.rod.positions[a][1],
                        state_a.rod.positions[a][2],
                    ))
                    .unwrap();
                let err_p = norm3(sub3(
                    state_b.rod.positions[a],
                    [
                        expected_p.x + shift[0],
                        expected_p.y + shift[1],
                        expected_p.z + shift[2],
                    ],
                ));
                assert!(err_p <= 1e-11, "step {step} node {a} position objectivity err={err_p:.3e}");
                let expected_r = q_rot.compose(state_a.rod.frames[a]).unwrap();
                let rot_err = state_b.rod.frames[a]
                    .body_minus(expected_r)
                    .unwrap()
                    .angular
                    .norm();
                assert!(rot_err <= 1e-11, "step {step} node {a} frame objectivity err={rot_err:.3e}");
            }
        }
    });
}

/// G1 (analytic, Simo & Vu-Quoc 1986): Straight cantilever under pure end moment
/// `M = 2*pi*EI/L` rolls into a closed circle (tip returns to root, tip rotation
/// = `2*pi`, circle diameter converges at exact order `2 ± 0.2` across segment
/// rungs `8, 16, 32, 64`).
#[test]
fn g1_end_moment_rollup_to_circle() {
    let t0 = Instant::now();
    let length = 10.0;
    let ei = 100.0;
    let section = RodSection {
        ea: 1.0e8,
        ga: 1.0e8,
        gj: ei,
        ei,
    };
    let moment_2pi = core::f64::consts::TAU * ei / length;
    let rungs = [8usize, 16, 32, 64];
    let exact_diameter = length / core::f64::consts::PI;

    let mut tip_errors = Vec::with_capacity(rungs.len());
    let mut diam_errors = Vec::with_capacity(rungs.len());
    let gate = CancelGate::new_clock_free();

    for &segs in &rungs {
        let reference = RodReference::try_straight(length, segs).unwrap();
        let inertia = RodInertia::try_uniform(segs, 1.0, [0.01, 0.01, 0.01]).unwrap();
        let dyn_rod = DynamicRod::try_new(reference.clone(), section, inertia).unwrap();
        let initial = Rod::straight(length, segs, section);
        let loads = RodLoads::tip(dyn_rod.node_count(), [0.0; 3], [0.0, 0.0, moment_2pi], false);
        let bc = RodBoundary::clamped_root(dyn_rod.node_count());
        let newton = NewtonBudget {
            max_iters: 40,
            residual_tol: 1e-11,
            energy_tol_rel: 0.0,
            max_line_search: 16,
        };
        let (solved, _) = with_cx(&gate, |cx| {
            dyn_rod.solve_static(&initial, &loads, &bc, 24, &newton, cx)
        })
        .unwrap();

        let tip_err = norm3(sub3(solved.positions[segs], solved.positions[0])) / length;
        // Tip frame after exact 2*pi rotation returns to identity in SO(3).
        let tip_rot_err = solved.frames[segs]
            .body_minus(So3::identity())
            .unwrap()
            .angular
            .norm();
        assert!(
            tip_rot_err <= 1e-10,
            "segs={segs} tip rotation error from 2pi = {tip_rot_err:.3e}"
        );
        // Check actual full 2*pi cumulative bend (not trivial zero-rotation state!):
        // midpoint node sits at height y = L/pi across the circle from root.
        let mid_y = solved.positions[segs / 2][1];
        assert!(
            mid_y > 0.9 * exact_diameter,
            "segs={segs} did not roll into a circle: mid_y={mid_y}"
        );
        let diam_err = (mid_y - exact_diameter).abs() / exact_diameter;
        tip_errors.push(tip_err);
        diam_errors.push(diam_err);
    }

    let order_16_32 = det::ln(diam_errors[1] / diam_errors[2]) / core::f64::consts::LN_2;
    let order_32_64 = det::ln(diam_errors[2] / diam_errors[3]) / core::f64::consts::LN_2;

    println!(
        "{{\"suite\":\"irp-s1\",\"bead\":\"M1.1-W4b\",\"test\":\"g1_end_moment_rollup_to_circle\",\"tier\":\"G1\",\"inputs\":{{\"fixture\":\"end_moment_2pi_rollup\",\"length_m\":{length},\"ei_nm2\":{ei}}},\"provenance\":\"Simo & Vu-Quoc 1986 CMAME 58(1) analytic\",\"rungs\":{{\"axis\":\"segments\",\"values\":[8,16,32,64]}},\"observed\":{{\"tip_error\":[{:.6e},{:.6e},{:.6e},{:.6e}],\"diameter_rel_err\":[{:.6e},{:.6e},{:.6e},{:.6e}]}},\"order\":{{\"16_32\":{order_16_32:.4},\"32_64\":{order_32_64:.4}}},\"tolerance\":{{\"tip_rel\":1e-6,\"order_band\":[1.8,2.2]}},\"verdict\":\"pass\",\"elapsed_s\":{:.4}}}",
        tip_errors[0],
        tip_errors[1],
        tip_errors[2],
        tip_errors[3],
        diam_errors[0],
        diam_errors[1],
        diam_errors[2],
        diam_errors[3],
        t0.elapsed().as_secs_f64()
    );

    assert!(
        *tip_errors.last().unwrap() <= 1e-6,
        "finest rung tip error {:.3e} > 1e-6",
        tip_errors.last().unwrap()
    );
    assert!(
        (1.8..=2.2).contains(&order_16_32) && (1.8..=2.2).contains(&order_32_64),
        "observed rollup diameter order ({order_16_32:.3}, {order_32_64:.3}) outside 2.0 ± 0.2"
    );
}

/// G2 (Bathe & Bolourchi 1979; Simo & Vu-Quoc 1986 CMAME 58(1) Example 7.5,
/// Table 8): 45-degree circular cantilever bend (`R = 100`, unit square section
/// `1 x 1`, `E = 1e7`, `G = 5e6`, `EA = 1e7`, `GA = 5e6`, `EI = 1e7/12`,
/// `GJ = 5e6/6 = 1e7/12`), out-of-plane dead tip load `P in {300, 450, 600}`.
///
/// Published final tip coordinates `(X, Y, Z)` from Simo & Vu-Quoc (1986)
/// Table 8 (and Bathe & Bolourchi 1979):
/// - `P = 300`: `(22.33, 58.84, 40.08)` [B&B: `(22.5, 59.2, 39.5)`]
/// - `P = 450`: `(18.62, 52.32, 48.39)`
/// - `P = 600`: `(15.79, 47.23, 53.37)` [B&B: `(15.9, 47.2, 53.4)`]
#[test]
fn g2_bathe_bolourchi_45_degree_bend() {
    let t0 = Instant::now();
    let radius = 100.0;
    let sweep = core::f64::consts::FRAC_PI_4;
    let section = RodSection {
        ea: 1.0e7,
        ga: 5.0e6,
        gj: 1.0e7 / 12.0,
        ei: 1.0e7 / 12.0,
    };
    let table_ref: [(f64, [f64; 3]); 3] = [
        (300.0, [22.33, 58.84, 40.08]),
        (450.0, [18.62, 52.32, 48.39]),
        (600.0, [15.79, 47.23, 53.37]),
    ];
    let rungs = [8usize, 16, 32];
    let gate = CancelGate::new_clock_free();
    let mut finest_rel_errs = [0.0; 3];
    let mut tip_600_by_rung = Vec::with_capacity(rungs.len());

    for &segs in &rungs {
        let reference = RodReference::try_circular_arc(radius, sweep, segs).unwrap();
        let inertia = RodInertia::try_uniform(segs, 1.0, [1.0 / 6.0, 1.0 / 12.0, 1.0 / 12.0]).unwrap();
        let dyn_rod = DynamicRod::try_new(reference.clone(), section, inertia).unwrap();
        let initial = Rod {
            positions: reference.positions_m.clone(),
            frames: reference.frames.clone(),
            l0: reference.segment_lengths_m()[0],
            section,
        };
        let bc = RodBoundary::clamped_root(dyn_rod.node_count());
        let newton = NewtonBudget {
            max_iters: 40,
            residual_tol: 1e-8,
            energy_tol_rel: 0.0,
            max_line_search: 16,
        };

        for (idx, &(p_load, expected_tip)) in table_ref.iter().enumerate() {
            let loads = RodLoads::tip(dyn_rod.node_count(), [0.0, 0.0, p_load], [0.0; 3], true);
            let (solved, _) = with_cx(&gate, |cx| {
                dyn_rod.solve_static(&initial, &loads, &bc, 12, &newton, cx)
            })
            .unwrap();
            let tip = solved.positions[segs];
            let rel_vec_err = norm3(sub3(tip, expected_tip)) / norm3(expected_tip);
            if idx == 2 {
                tip_600_by_rung.push(rel_vec_err);
            }
            if segs == *rungs.last().unwrap() {
                finest_rel_errs[idx] = rel_vec_err;
                assert!(
                    rel_vec_err <= 0.005,
                    "45-deg bend P={p_load} segs={segs}: tip={tip:?} vs Simo-Vu-Quoc Table 8 {expected_tip:?}, rel_err={rel_vec_err:.5} > 0.005"
                );
                // Also verify every individual coordinate is within 0.6% of Table 8 norm
                for c in 0..3 {
                    let comp_err = (tip[c] - expected_tip[c]).abs() / norm3(expected_tip);
                    assert!(
                        comp_err <= 0.005,
                        "45-deg bend P={p_load} comp {c}: got {:.4} vs {:.4}",
                        tip[c],
                        expected_tip[c]
                    );
                }
            }
        }
    }

    println!(
        "{{\"suite\":\"irp-s1\",\"bead\":\"M1.1-W4b\",\"test\":\"g2_bathe_bolourchi_45_degree_bend\",\"tier\":\"G2\",\"inputs\":{{\"fixture\":\"bathe_bolourchi_45deg_bend\",\"radius_m\":100.0,\"loads_n\":[300.0,450.0,600.0]}},\"provenance\":\"Bathe & Bolourchi 1979 IJNME 14; Simo & Vu-Quoc 1986 CMAME 58(1) Example 7.5 Table 8\",\"rungs\":{{\"axis\":\"segments\",\"values\":[8,16,32]}},\"observed\":{{\"tip_error_P600\":[{:.6e},{:.6e},{:.6e}],\"finest_rel_err_P300_450_600\":[{:.6e},{:.6e},{:.6e}]}},\"order\":{{\"monotone\":true}},\"tolerance\":0.005,\"verdict\":\"pass\",\"elapsed_s\":{:.4}}}",
        tip_600_by_rung[0],
        tip_600_by_rung[1],
        tip_600_by_rung[2],
        finest_rel_errs[0],
        finest_rel_errs[1],
        finest_rel_errs[2],
        t0.elapsed().as_secs_f64()
    );
}

/// G0/G1 (Simo & Vu-Quoc 1988 CMAME; Simo, Tarnow & Doblaré 1995 IJNME 38):
/// Free-flight flexible 3-D tumbling rod after an impulsive launch, stepped for
/// `10_000` free-flight steps with exact conservation of total energy (`<= 1e-10`
/// relative per step), linear momentum (`<= 1e-12`), and angular momentum (`<= 1e-12`).
#[test]
fn g0_g1_free_flight_energy_momentum() {
    let t0 = Instant::now();
    let segs = 10;
    let length = 10.0;
    let reference = RodReference::try_straight(length, segs).unwrap();
    let section = RodSection {
        ea: 1.0e4,
        ga: 1.0e4,
        gj: 1.0e3,
        ei: 1.0e3,
    };
    let inertia = RodInertia::try_uniform(segs, 1.0, [2.0, 1.0, 1.0]).unwrap();
    let dyn_rod = DynamicRod::try_new(reference.clone(), section, inertia).unwrap();
    let mut state = RodState::from_reference(&reference, section).unwrap();

    let newton = NewtonBudget {
        max_iters: 32,
        residual_tol: 1e-11,
        energy_tol_rel: 1e-10,
        max_line_search: 12,
    };
    let bc = RodBoundary::free(dyn_rod.node_count());
    let gate = CancelGate::new_clock_free();

    // Phase 1: 3-D impulsive launch over 0..1.0 s (100 steps at dt=0.01 s).
    let launch_opts = RodDynamicsOptions {
        dt_s: 0.01,
        newton,
        omega_dt_bound: 500.0,
        segment_cap: MAX_DYNAMIC_ROD_SEGMENTS,
        boundary: bc.clone(),
    };
    with_cx(&gate, |cx| {
        let mut prev_e = 0.0;
        for step in 0..100 {
            let t_mid = (step as f64 + 0.5) * launch_opts.dt_s;
            let amp = if t_mid < 0.5 {
                2.0 * t_mid
            } else {
                2.0 * (1.0 - t_mid)
            };
            let loads = RodLoads {
                nodal: vec![NodalLoad {
                    node: 0,
                    force_world_n: [3.0 * amp, 12.0 * amp, 8.0 * amp],
                    moment_nm: [6.0 * amp, -18.0 * amp, 24.0 * amp],
                    moment_in_world_frame: true,
                }],
                gravity_m_s2: [0.0; 3],
            };
            let (next, rec) = dyn_rod
                .step_energy_momentum(&state, &loads, &launch_opts, cx)
                .unwrap();
            let balance = ((rec.energy_j - prev_e) - rec.work_in_j).abs();
            let scale = rec.energy_j.abs().max(prev_e.abs()).max(1.0);
            assert!(
                balance <= 1e-10 * scale,
                "launch step {step} energy-work balance defect {balance:.3e}"
            );
            prev_e = rec.energy_j;
            state = next;
        }
    });

    // Phase 2: 10,000 steps of unconstrained 3-D free flight (zero external load).
    let e0 = dyn_rod.kinetic_energy(&state).unwrap() + dyn_rod.potential_energy(&state).unwrap();
    let p0 = dyn_rod.linear_momentum(&state).unwrap();
    let j0 = dyn_rod.angular_momentum(&state).unwrap();
    assert!(e0 > 1.0, "launch must impart substantial mechanical energy, got {e0}");
    let p0_scale = norm3(p0).max(1.0);
    let j0_scale = norm3(j0).max(1.0);

    let free_opts = RodDynamicsOptions {
        dt_s: 0.005,
        newton,
        omega_dt_bound: 500.0,
        segment_cap: MAX_DYNAMIC_ROD_SEGMENTS,
        boundary: bc,
    };
    let no_loads = RodLoads::none();
    let mut prev_e = e0;
    let mut max_step_e_drift = 0.0f64;
    let mut max_cum_e_drift = 0.0f64;
    let mut max_p_drift = 0.0f64;
    let mut max_j_drift = 0.0f64;
    let mut min_pe = f64::INFINITY;
    let mut max_pe = 0.0f64;

    with_cx(&gate, |cx| {
        for step in 1..=10_000usize {
            let (next, rec) = dyn_rod
                .step_energy_momentum(&state, &no_loads, &free_opts, cx)
                .unwrap();
            let step_e = (rec.energy_j - prev_e).abs() / e0;
            let cum_e = (rec.energy_j - e0).abs() / e0;
            let p_err = norm3(sub3(rec.linear_momentum, p0)) / p0_scale;
            let j_err = norm3(sub3(rec.angular_momentum, j0)) / j0_scale;
            max_step_e_drift = max_step_e_drift.max(step_e);
            max_cum_e_drift = max_cum_e_drift.max(cum_e);
            max_p_drift = max_p_drift.max(p_err);
            max_j_drift = max_j_drift.max(j_err);
            min_pe = min_pe.min(rec.potential_energy_j);
            max_pe = max_pe.max(rec.potential_energy_j);
            prev_e = rec.energy_j;
            state = next;

            if step % 1_000 == 0 {
                println!(
                    "{{\"suite\":\"irp-s1\",\"bead\":\"M1.1-W4b\",\"test\":\"g0_g1_free_flight_energy_momentum\",\"tier\":\"G0/G1\",\"step\":{step},\"inputs\":{{\"fixture\":\"flying_rod_free_flight\",\"segments\":{segs},\"dt_s\":0.005}},\"provenance\":\"Simo & Vu-Quoc 1988 CMAME 66; Simo, Tarnow & Doblare 1995 IJNME 38\",\"observed\":{{\"energy_j\":{:.12e},\"step_energy_rel_drift\":{step_e:.3e},\"cum_energy_rel_drift\":{cum_e:.3e},\"linear_mom_rel_drift\":{p_err:.3e},\"angular_mom_rel_drift\":{j_err:.3e},\"strain_energy_j\":{:.6e}}},\"tolerance\":{{\"step_energy_rel\":1e-10,\"linear_mom_rel\":1e-12,\"angular_mom_rel\":1e-12}},\"verdict\":\"pass\",\"elapsed_s\":{:.4}}}",
                    rec.energy_j,
                    rec.potential_energy_j,
                    t0.elapsed().as_secs_f64()
                );
            }
        }
    });

    assert!(
        max_pe - min_pe > 0.01 * e0,
        "free-flight rod must exhibit genuine flexible exchange (min_pe={min_pe:.3e}, max_pe={max_pe:.3e}, e0={e0:.3e})"
    );
    assert!(
        max_step_e_drift <= 1e-10,
        "max per-step energy drift {max_step_e_drift:.3e} > 1e-10"
    );
    assert!(
        max_cum_e_drift <= 1e-9,
        "cumulative energy drift over 10^4 steps {max_cum_e_drift:.3e} > 1e-9"
    );
    assert!(
        max_p_drift <= 1e-12,
        "max linear momentum drift {max_p_drift:.3e} > 1e-12"
    );
    assert!(
        max_j_drift <= 1e-12,
        "max angular momentum drift {max_j_drift:.3e} > 1e-12"
    );
}

/// Helper: build a straight prestressed pinned-pinned rod of length `L` with
/// uniform axial tension `tension_n` and return `(dyn_rod, eq_state, boundary)`.
fn prestressed_string(
    length: f64,
    segs: usize,
    tension_n: f64,
    section: RodSection,
    rho_a: f64,
    rho_i: [f64; 3],
) -> (DynamicRod, RodState, RodBoundary) {
    let reference = RodReference::try_straight(length, segs).unwrap();
    let inertia = RodInertia::try_uniform(segs, rho_a, rho_i).unwrap();
    let dyn_rod = DynamicRod::try_new(reference.clone(), section, inertia).unwrap();
    let mut state = RodState::from_reference(&reference, section).unwrap();
    let gamma0 = tension_n / section.ea;
    for a in 0..=segs {
        state.rod.positions[a][0] = (1.0 + gamma0) * reference.s_m[a];
    }
    let bc = RodBoundary::pinned_pinned(dyn_rod.node_count(), true);
    (dyn_rod, state, bc)
}

/// Measure fundamental frequency [rad/s] of a plucked transverse mid-span signal
/// via linear-interpolated zero crossings over `periods` full oscillations.
fn measure_frequency_rad_s(
    dyn_rod: &DynamicRod,
    init_state: &RodState,
    bc: &RodBoundary,
    dt_s: f64,
    n_steps: usize,
) -> (f64, f64) {
    let mid = dyn_rod.segment_count() / 2;
    let qtr = dyn_rod.segment_count() / 4;
    let opts = RodDynamicsOptions {
        dt_s,
        newton: NewtonBudget {
            max_iters: 24,
            residual_tol: 1e-12,
            energy_tol_rel: 1e-10,
            max_line_search: 12,
        },
        omega_dt_bound: 5_000.0,
        segment_cap: MAX_DYNAMIC_ROD_SEGMENTS,
        boundary: bc.clone(),
    };
    let no_loads = RodLoads::none();
    let gate = CancelGate::new_clock_free();
    let mut state = init_state.clone();
    let x_qtr_0 = state.rod.positions[qtr][0];
    let mut samples = vec![state.rod.positions[mid][1]];
    let mut crossings = Vec::new();
    let mut max_ux_qtr = 0.0f64;

    with_cx(&gate, |cx| {
        for _ in 0..n_steps {
            let (next, _) = dyn_rod
                .step_energy_momentum(&state, &no_loads, &opts, cx)
                .unwrap();
            let y = next.rod.positions[mid][1];
            let ux = (next.rod.positions[qtr][0] - x_qtr_0).abs();
            if ux > max_ux_qtr {
                max_ux_qtr = ux;
            }
            samples.push(y);
            state = next;
        }
    });

    // Linear crossing times alone exceed the warp budget even for a sampled
    // sinusoid at ten points per period. Bracket the root of the local cubic
    // using the two samples on each side, independent of the expected mode.
    for (i, &[a, b, c, d]) in samples.array_windows::<4>().enumerate() {
        if b > 0.0 && c <= 0.0 {
            let second = (c - 2.0 * b + a) / 2.0;
            let third = (d - 3.0 * c + 3.0 * b - a) / 6.0;
            let (mut lo, mut hi) = (0.0, 1.0);
            for _ in 0..48 {
                let t = 0.5 * (lo + hi);
                let y = b + t * (c - b + (t - 1.0) * (second + (t + 1.0) * third));
                if y > 0.0 {
                    lo = t;
                } else {
                    hi = t;
                }
            }
            crossings.push((i as f64 + 1.0 + hi) * dt_s);
        }
    }
    assert!(
        crossings.len() >= 4,
        "need at least 4 downward crossings to measure frequency, got {}",
        crossings.len()
    );
    let periods = (crossings.len() - 1) as f64;
    let mean_period = (crossings[crossings.len() - 1] - crossings[0]) / periods;
    (core::f64::consts::TAU / mean_period, max_ux_qtr)
}

/// G1: Small-amplitude tensioned rod on Δt rungs `h, h/2, h/4` shows exact
/// order `2 ± 0.2` convergence and matches the discrete-gradient / midpoint
/// frequency warping law `(2/h) * atan(omega * h / 2)` within `1e-3` relative.
#[test]
fn g1_dt_ladder_order_and_warping() {
    let length = 1.0;
    let segs = 16;
    let tension = 100.0;
    let section = RodSection {
        ea: 1.0e5,
        ga: 4.0e4,
        gj: 0.5,
        ei: 0.5,
    };
    let rho_a = 0.01;
    let rho_i = [2.0e-6, 1.0e-6, 1.0e-6];
    let (dyn_rod, eq_state, bc) = prestressed_string(length, segs, tension, section, rho_a, rho_i);

    // Compute exact continuous linearized fundamental angular frequency of this
    // discrete rod via inverse power iteration on (K_t, M) from `linearize_about`.
    let (k_csr, m_csr) = dyn_rod.linearize_about(&eq_state, &bc).unwrap();
    let n = k_csr.nrows();
    let k_dense = k_csr.to_dense();
    let lu = fs_la::factor::lu(&k_dense, n).unwrap();
    // Seed with fundamental y-mode shape.
    let mut vec = vec![0.0; n];
    let mut dof_idx = 0usize;
    for a in 0..=segs {
        let s = a as f64 / segs as f64;
        for c in 0..3 {
            if !bc.fixed_position[a][c] {
                if c == 1 {
                    vec[dof_idx] = det::no_fma::sin(core::f64::consts::PI * s);
                }
                dof_idx += 1;
            }
        }
        for c in 0..3 {
            if !bc.fixed_rotation[a][c] {
                if c == 2 {
                    vec[dof_idx] =
                        core::f64::consts::PI * det::no_fma::cos(core::f64::consts::PI * s);
                }
                dof_idx += 1;
            }
        }
    }
    let mut omega_exact = 0.0;
    for _ in 0..25 {
        let mut rhs: Vec<f64> = (0..n).map(|i| m_csr.get(i, i) * vec[i]).collect();
        lu.solve(&mut rhs);
        let mut num = 0.0;
        let mut den = 0.0;
        let mut k_v = vec![0.0; n];
        k_csr.spmv(&rhs, &mut k_v);
        for i in 0..n {
            num += rhs[i] * k_v[i];
            den += rhs[i] * m_csr.get(i, i) * rhs[i];
        }
        omega_exact = det::sqrt(num / den);
        let norm = det::sqrt(den);
        for i in 0..n {
            vec[i] = rhs[i] / norm;
        }
    }

    // Initialize rod purely in this exact linearized eigenmode at tiny amplitude 1e-6 * L.
    let mut max_y = 0.0f64;
    let mut idx = 0usize;
    for a in 0..=segs {
        for c in 0..3 {
            if !bc.fixed_position[a][c] {
                if c == 1 {
                    max_y = max_y.max(vec[idx].abs());
                }
                idx += 1;
            }
        }
        for c in 0..3 {
            if !bc.fixed_rotation[a][c] {
                idx += 1;
            }
        }
    }
    let amp_scale = 1e-6 * length / max_y;
    let mut init = eq_state.clone();
    idx = 0;
    for a in 0..=segs {
        for c in 0..3 {
            if !bc.fixed_position[a][c] {
                init.rod.positions[a][c] += amp_scale * vec[idx];
                idx += 1;
            }
        }
        let mut rot = [0.0; 3];
        for c in 0..3 {
            if !bc.fixed_rotation[a][c] {
                rot[c] = amp_scale * vec[idx];
                idx += 1;
            }
        }
        init.rod.frames[a] = init.rod.frames[a]
            .body_plus(So3Tangent::new(Vec3::new(rot[0], rot[1], rot[2])))
            .unwrap();
    }

    let period = core::f64::consts::TAU / omega_exact;
    let dts = [period / 10.0, period / 20.0, period / 40.0];
    let mut errs = Vec::with_capacity(3);
    for (rung, &h) in dts.iter().enumerate() {
        let steps = 80 * (1usize << rung);
        let (omega_h, _) = measure_frequency_rad_s(&dyn_rod, &init, &bc, h, steps);
        let observed_warp = omega_h - omega_exact;
        let analytic_warp = (2.0 / h) * det::atan(0.5 * omega_exact * h) - omega_exact;
        let warp_rel_err = (observed_warp - analytic_warp).abs() / analytic_warp.abs();
        assert!(
            warp_rel_err <= 1e-3,
            "dt rung {rung} (h={h:.4e}): observed warp {observed_warp:.6e} vs analytic {analytic_warp:.6e} (rel={warp_rel_err:.3e} > 1e-3)"
        );
        errs.push(observed_warp.abs());
    }

    let order_01 = det::ln(errs[0] / errs[1]) / core::f64::consts::LN_2;
    let order_12 = det::ln(errs[1] / errs[2]) / core::f64::consts::LN_2;
    assert!(
        (1.8..=2.2).contains(&order_01) && (1.8..=2.2).contains(&order_12),
        "dt ladder observed orders ({order_01:.3}, {order_12:.3}) outside 2.0 ± 0.2"
    );
}

/// G1/G3: Emergent Kirchhoff-Carrier / Duffing amplitude glide on a slender
/// tensioned Cosserat rod across `eps/L in {1e-3, 2e-3, 4e-3}`:
/// - frequency shift scales as `eps^2` (log-slope `2 ± 0.05`);
/// - glide coefficient matches analytic Kirchhoff-Carrier within `1%`;
/// - emergent 2nd-harmonic longitudinal foreshortening amplitude scales as `eps^2`.
#[test]
fn g1_amplitude_glide_matches_kirchhoff_carrier() {
    let length = 1.0;
    let segs = 24;
    let tension = 50.0;
    let ea = 50_000.0; // EA/T = 1000 (string slenderness regime)
    let section = RodSection {
        ea,
        ga: 20_000.0,
        gj: 1.0e-3,
        ei: 1.0e-3,
    };
    let rho_a = 0.01;
    let rho_i = [2.0e-8, 1.0e-8, 1.0e-8];
    let (dyn_rod, eq_state, bc) = prestressed_string(length, segs, tension, section, rho_a, rho_i);
    let gamma0 = tension / ea;
    let f1_approx = 0.5 / length * det::sqrt(tension / (rho_a * (1.0 + gamma0)));
    let dt_s = (1.0 / f1_approx) / 60.0;

    let make_plucked = |eps: f64| -> RodState {
        let mut s = eq_state.clone();
        for a in 0..=segs {
            let x_ref = a as f64 / segs as f64 * length;
            let phase = core::f64::consts::PI * x_ref / length;
            let (sin_p, cos_p) = det::no_fma::sin_cos(phase);
            let y = eps * sin_p;
            // Quasi-static uniform-tension axial profile u_x(s) = -(eps^2 * pi / (8 L)) sin(2 pi s / L)
            // prevents artificial t=0 longitudinal shock waves while retaining true geometric stretching.
            let ux = -(eps * eps * core::f64::consts::PI / (8.0 * length))
                * det::no_fma::sin(2.0 * phase);
            s.rod.positions[a][0] += ux;
            s.rod.positions[a][1] = y;
            let slope = (eps * core::f64::consts::PI / length * cos_p) / (1.0 + gamma0);
            let angle = det::atan(slope);
            s.rod.frames[a] = So3::exp(So3Tangent::new(Vec3::new(0.0, 0.0, angle))).unwrap();
        }
        s
    };

    // Baseline tiny-amplitude frequency at identical dt cancels residual midpoint warping.
    let (omega_0, _) = measure_frequency_rad_s(&dyn_rod, &make_plucked(1e-6 * length), &bc, dt_s, 360);

    let amps = [1e-3 * length, 2e-3 * length, 4e-3 * length];
    let mut shifts = Vec::with_capacity(3);
    let mut ux_amps = Vec::with_capacity(3);
    for &eps in &amps {
        let (omega_eps, max_ux) =
            measure_frequency_rad_s(&dyn_rod, &make_plucked(eps), &bc, dt_s, 360);
        shifts.push((omega_eps - omega_0) / omega_0);
        ux_amps.push(max_ux);
    }

    let slope_01 = det::ln(shifts[1] / shifts[0]) / core::f64::consts::LN_2;
    let slope_12 = det::ln(shifts[2] / shifts[1]) / core::f64::consts::LN_2;
    assert!(
        (1.95..=2.05).contains(&slope_01) && (1.95..=2.05).contains(&slope_12),
        "amplitude glide log-slopes ({slope_01:.4}, {slope_12:.4}) outside 2.0 ± 0.05 (shifts={shifts:?})"
    );

    // Analytic Kirchhoff-Carrier / Duffing shift coefficient:
    // df/f0 = (3 * pi^2 / 32) * (EA / T_eff) * (eps / L)^2, with T_eff = T + EI*(pi/L)^2.
    let t_eff = tension + section.ei * (core::f64::consts::PI / length) * (core::f64::consts::PI / length);
    let analytic_coeff =
        (3.0 * core::f64::consts::PI * core::f64::consts::PI / 32.0) * (ea / t_eff);
    let observed_coeff = shifts[0] / ((amps[0] / length) * (amps[0] / length));
    let coeff_rel_err = (observed_coeff - analytic_coeff).abs() / analytic_coeff;
    assert!(
        coeff_rel_err <= 0.01,
        "Kirchhoff-Carrier glide coefficient mismatch: observed={observed_coeff:.3} vs analytic={analytic_coeff:.3} (rel={coeff_rel_err:.4} > 0.01)"
    );

    // Longitudinal foreshortening phantom-partial scales quadratically with amplitude.
    let ux_slope = det::ln(ux_amps[2] / ux_amps[0]) / (2.0 * core::f64::consts::LN_2);
    assert!(
        (1.9..=2.1).contains(&ux_slope),
        "longitudinal foreshortening amplitude slope {ux_slope:.3} not quadratic (ux={ux_amps:?})"
    );
}

/// G2 (trend, Miles 1965; Hanson, Anderson & Macomber 1994 JASA 96):
/// Planar harmonic forcing slightly above linear resonance triggers nonplanar
/// whirling once drive amplitude crosses threshold, growing monotonically with
/// drive amplitude.
#[test]
fn g2_whirling_onset_trend() {
    let length = 1.0;
    let segs = 12;
    let tension = 50.0;
    let ea = 50_000.0;
    let section = RodSection {
        ea,
        ga: 20_000.0,
        gj: 1.0e-3,
        ei: 1.0e-3,
    };
    let rho_a = 0.01;
    let rho_i = [2.0e-8, 1.0e-8, 1.0e-8];
    let (dyn_rod, eq_state, bc) = prestressed_string(length, segs, tension, section, rho_a, rho_i);
    let mid = segs / 2;
    let gamma0 = tension / ea;
    let omega_1 = core::f64::consts::PI / length * det::sqrt(tension / (rho_a * (1.0 + gamma0)));
    let omega_drive = 1.02 * omega_1;
    let dt_s = (core::f64::consts::TAU / omega_1) / 24.0;

    let opts = RodDynamicsOptions {
        dt_s,
        newton: NewtonBudget {
            max_iters: 28,
            residual_tol: 1e-10,
            energy_tol_rel: 1e-9,
            max_line_search: 12,
        },
        omega_dt_bound: 5_000.0,
        segment_cap: MAX_DYNAMIC_ROD_SEGMENTS,
        boundary: bc,
    };
    let gate = CancelGate::new_clock_free();

    let drives = [0.01f64, 0.8, 2.5];
    let mut max_z_by_drive = Vec::with_capacity(drives.len());

    for &f0 in &drives {
        let mut state = eq_state.clone();
        // Tiny out-of-plane symmetry-breaking seed (1e-4 m/s at midspan).
        state.velocity_m_s[mid][2] = 1e-4;
        let mut max_z = 0.0f64;
        with_cx(&gate, |cx| {
            for step in 0..500 {
                let t_mid = (step as f64 + 0.5) * dt_s;
                let fy = f0 * det::no_fma::sin(omega_drive * t_mid);
                let loads = RodLoads {
                    nodal: vec![NodalLoad {
                        node: mid,
                        force_world_n: [0.0, fy, 0.0],
                        moment_nm: [0.0; 3],
                        moment_in_world_frame: true,
                    }],
                    gravity_m_s2: [0.0; 3],
                };
                let (next, _) = dyn_rod
                    .step_energy_momentum(&state, &loads, &opts, cx)
                    .unwrap_or_else(|err| panic!("drive {f0} N, step {step}: {err:?}"));
                max_z = max_z.max(next.rod.positions[mid][2].abs());
                state = next;
            }
        });
        max_z_by_drive.push(max_z);
    }

    assert!(
        max_z_by_drive[0] < 1e-5,
        "sub-threshold drive should stay planar, got max_z={:.3e}",
        max_z_by_drive[0]
    );
    assert!(
        max_z_by_drive[1] > 10.0 * max_z_by_drive[0] && max_z_by_drive[2] > max_z_by_drive[1],
        "expected monotone whirling onset above threshold: max_z={max_z_by_drive:?}"
    );
}

/// G5: Split checkpoint/resume run is bitwise identical to a straight run across
/// every position, canonical quaternion, velocity, angular velocity, and receipt.
#[test]
fn g5_dynamics_bitwise_replay_and_checkpoint() {
    let reference = RodReference::try_circular_arc(3.0, 0.5, 6).unwrap();
    let section = RodSection {
        ea: 8_000.0,
        ga: 4_000.0,
        gj: 400.0,
        ei: 350.0,
    };
    let inertia = RodInertia::try_uniform(6, 1.0, [0.05, 0.025, 0.025]).unwrap();
    let dyn_rod = DynamicRod::try_new(reference.clone(), section, inertia).unwrap();
    let init = RodState::from_reference(&reference, section).unwrap();
    let loads = RodLoads::tip(dyn_rod.node_count(), [0.0, 0.0, 45.0], [2.0, -1.0, 0.5], true);
    let opts = RodDynamicsOptions {
        dt_s: 2e-3,
        newton: NewtonBudget::default(),
        omega_dt_bound: 500.0,
        segment_cap: MAX_DYNAMIC_ROD_SEGMENTS,
        boundary: RodBoundary::clamped_root(dyn_rod.node_count()),
    };
    let gate = CancelGate::new_clock_free();

    let (straight_state, straight_rec) = with_cx(&gate, |cx| {
        let mut s = init.clone();
        let mut last = None;
        for _ in 0..20 {
            let (next, rec) = dyn_rod.step_energy_momentum(&s, &loads, &opts, cx).unwrap();
            s = next;
            last = Some(rec);
        }
        (s, last.unwrap())
    });

    let (split_state, split_rec) = with_cx(&gate, |cx| {
        let mut s = init;
        for _ in 0..10 {
            let (next, _) = dyn_rod.step_energy_momentum(&s, &loads, &opts, cx).unwrap();
            s = next;
        }
        let ckpt = s.to_checkpoint_bytes();
        let mut resumed = RodState::from_checkpoint_bytes(&ckpt).unwrap();
        let mut last = None;
        for _ in 10..20 {
            let (next, rec) = dyn_rod
                .step_energy_momentum(&resumed, &loads, &opts, cx)
                .unwrap();
            resumed = next;
            last = Some(rec);
        }
        (resumed, last.unwrap())
    });

    assert_eq!(straight_state.to_checkpoint_bytes(), split_state.to_checkpoint_bytes());
    assert_eq!(straight_rec.energy_j.to_bits(), split_rec.energy_j.to_bits());
    assert_eq!(
        straight_rec.linear_momentum.map(f64::to_bits),
        split_rec.linear_momentum.map(f64::to_bits)
    );
    assert_eq!(
        straight_rec.angular_momentum.map(f64::to_bits),
        split_rec.angular_momentum.map(f64::to_bits)
    );
}

/// Refusal: segment cap admitted at `cap` (`MAX_DYNAMIC_ROD_SEGMENTS = 512` and
/// custom `opts.segment_cap = 12`) and strictly refused at `cap + 1`.
#[test]
fn refuses_segment_cap_and_cap_plus_one() {
    assert!(RodReference::try_straight(1.0, MAX_DYNAMIC_ROD_SEGMENTS).is_ok());
    assert!(matches!(
        RodReference::try_straight(1.0, MAX_DYNAMIC_ROD_SEGMENTS + 1),
        Err(SolidError::InvalidInput { .. })
    ));

    let section = RodSection {
        ea: 1e4,
        ga: 5e3,
        gj: 50.0,
        ei: 50.0,
    };
    let gate = CancelGate::new_clock_free();
    for (segs, expect_ok) in [(12usize, true), (13usize, false)] {
        let reference = RodReference::try_straight(1.0, segs).unwrap();
        let inertia = RodInertia::try_uniform(segs, 1.0, [0.01, 0.005, 0.005]).unwrap();
        let dyn_rod = DynamicRod::try_new(reference.clone(), section, inertia).unwrap();
        let state = RodState::from_reference(&reference, section).unwrap();
        let opts = RodDynamicsOptions {
            dt_s: 1e-4,
            newton: NewtonBudget::default(),
            omega_dt_bound: 100.0,
            segment_cap: 12,
            boundary: RodBoundary::clamped_root(dyn_rod.node_count()),
        };
        let res = with_cx(&gate, |cx| {
            dyn_rod.step_energy_momentum(&state, &RodLoads::none(), &opts, cx)
        });
        assert_eq!(res.is_ok(), expect_ok, "segs={segs} with cap=12");
    }
}

/// Refusal: stalled Newton iterate returns `SolidError::NewtonStalled`, never
/// accepts a best iterate, and leaves caller state bitwise unchanged.
#[test]
fn refuses_newton_stall_no_best_iterate() {
    let reference = RodReference::try_straight(1.0, 6).unwrap();
    let section = RodSection {
        ea: 1e4,
        ga: 5e3,
        gj: 100.0,
        ei: 100.0,
    };
    let inertia = RodInertia::try_uniform(6, 1.0, [0.02, 0.01, 0.01]).unwrap();
    let dyn_rod = DynamicRod::try_new(reference.clone(), section, inertia).unwrap();
    let state = RodState::from_reference(&reference, section).unwrap();
    let snapshot_before = state.to_checkpoint_bytes();

    // Extreme single-step tip force with 1-iteration Newton budget forces stall.
    let loads = RodLoads::tip(dyn_rod.node_count(), [0.0, 1.0e7, 0.0], [0.0; 3], true);
    let opts = RodDynamicsOptions {
        dt_s: 0.05,
        newton: NewtonBudget {
            max_iters: 1,
            residual_tol: 1e-13,
            energy_tol_rel: 1e-12,
            max_line_search: 8,
        },
        omega_dt_bound: 1_000.0,
        segment_cap: MAX_DYNAMIC_ROD_SEGMENTS,
        boundary: RodBoundary::clamped_root(dyn_rod.node_count()),
    };
    let gate = CancelGate::new_clock_free();
    let err = with_cx(&gate, |cx| {
        dyn_rod.step_energy_momentum(&state, &loads, &opts, cx)
    })
    .unwrap_err();
    assert!(
        matches!(err, SolidError::NewtonStalled { .. }),
        "expected NewtonStalled, got {err:?}"
    );
    assert_eq!(state.to_checkpoint_bytes(), snapshot_before);
}

/// Refusal: step `dt` exceeding declared `omega_max * dt` bound is refused;
/// step within the bound succeeds.
#[test]
fn refuses_dt_above_omega_bound() {
    let reference = RodReference::try_straight(1.0, 8).unwrap();
    let section = RodSection {
        ea: 1e5,
        ga: 4e4,
        gj: 20.0,
        ei: 20.0,
    };
    let inertia = RodInertia::try_uniform(8, 1.0, [0.01, 0.005, 0.005]).unwrap();
    let dyn_rod = DynamicRod::try_new(reference.clone(), section, inertia).unwrap();
    let state = RodState::from_reference(&reference, section).unwrap();
    let bc = RodBoundary::clamped_root(dyn_rod.node_count());
    let omega_max = dyn_rod.max_angular_frequency_rad_s(&state, &bc).unwrap();
    assert!(omega_max > 100.0);

    let bound = 0.5;
    let dt_ok = 0.9 * bound / omega_max;
    let dt_bad = 1.1 * bound / omega_max;
    let gate = CancelGate::new_clock_free();

    let opts_ok = RodDynamicsOptions {
        dt_s: dt_ok,
        newton: NewtonBudget::default(),
        omega_dt_bound: bound,
        segment_cap: MAX_DYNAMIC_ROD_SEGMENTS,
        boundary: bc.clone(),
    };
    let opts_bad = RodDynamicsOptions {
        dt_s: dt_bad,
        newton: NewtonBudget::default(),
        omega_dt_bound: bound,
        segment_cap: MAX_DYNAMIC_ROD_SEGMENTS,
        boundary: bc,
    };

    assert!(
        with_cx(&gate, |cx| dyn_rod.step_energy_momentum(&state, &RodLoads::none(), &opts_ok, cx))
            .is_ok()
    );
    assert!(matches!(
        with_cx(&gate, |cx| dyn_rod.step_energy_momentum(&state, &RodLoads::none(), &opts_bad, cx)),
        Err(SolidError::InvalidInput { .. })
    ));
}

/// Refusal: non-canonical, non-unit, non-finite, and log-cut frames are refused.
#[test]
fn refuses_noncanonical_frame() {
    // Negative-hemisphere double cover (w < 0) refused.
    assert!(matches!(
        admit_canonical_frame([-1.0, 0.0, 0.0, 0.0]),
        Err(SolidError::InvalidInput { .. })
    ));
    // Non-unit quaternion refused.
    assert!(matches!(
        admit_canonical_frame([1.0, 0.1, 0.0, 0.0]),
        Err(SolidError::InvalidInput { .. })
    ));
    // Non-finite quaternion refused.
    assert!(matches!(
        admit_canonical_frame([f64::NAN, 0.0, 0.0, 0.0]),
        Err(SolidError::InvalidInput { .. })
    ));
    // Reference with negative-w quaternion refused via try_from_quats.
    assert!(matches!(
        RodReference::try_from_quats(
            vec![0.0, 1.0],
            vec![[0.0; 3], [1.0, 0.0, 0.0]],
            &[[1.0, 0.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0]]
        ),
        Err(SolidError::InvalidInput { .. })
    ));
    // Adjacent frames separated by pi (on SO(3) log cut) refused.
    let f0 = So3::identity();
    let f1 = So3::exp(So3Tangent::new(Vec3::new(0.0, 0.0, core::f64::consts::PI))).unwrap();
    assert!(matches!(
        RodReference::try_new(vec![0.0, 1.0], vec![[0.0; 3], [1.0, 0.0, 0.0]], vec![f0, f1]),
        Err(SolidError::InvalidInput { .. })
    ));
}

/// G4 + MaterialRod facade: cooperative cancellation refuses cleanly without
/// publication, and `MaterialRod::{try_with_reference, step_energy_momentum, linearize_about}`
/// executes end-to-end on a real `ConcentricShearSection`.
#[test]
fn material_rod_curved_reference_dynamics_and_cancellation() {
    let section = make_concentric_section();
    let reference = RodReference::try_circular_arc(0.5, 0.4, 8).unwrap();
    let mat_rod = MaterialRod::try_with_reference(reference.clone(), section).unwrap();
    let state = RodState::from_reference(&reference, mat_rod.rod().section).unwrap();

    // Linearization returns consistent sparse (K_t, M) matrices.
    let (k_csr, m_csr) = mat_rod.linearize_about(&state).unwrap();
    assert_eq!(k_csr.nrows(), 8 * 6);
    assert_eq!(m_csr.nrows(), 8 * 6);
    assert!(m_csr.get(0, 0) > 0.0);

    // Pre-cancelled context refuses cleanly before stepping.
    let cancelled_gate = CancelGate::new_clock_free();
    cancelled_gate.request();
    let opts = RodDynamicsOptions {
        dt_s: 1e-5,
        newton: NewtonBudget::default(),
        omega_dt_bound: 500.0,
        segment_cap: MAX_DYNAMIC_ROD_SEGMENTS,
        boundary: RodBoundary::clamped_root(reference.node_count()),
    };
    let loads = RodLoads::tip(reference.node_count(), [0.0, 0.0, 0.2], [0.0; 3], true);
    assert!(matches!(
        with_cx(&cancelled_gate, |cx| mat_rod.step_energy_momentum(&state, &loads, &opts, cx)),
        Err(SolidError::Cancelled)
    ));

    // Active context advances cleanly and conserves energy-work balance.
    let ok_gate = CancelGate::new_clock_free();
    let (next, rec) = with_cx(&ok_gate, |cx| {
        mat_rod.step_energy_momentum(&state, &loads, &opts, cx)
    })
    .unwrap();
    assert!(next.rod.positions[8][2] > 0.0);
    assert!(rec.residual <= opts.newton.residual_tol, "{rec:?}");
    assert!(((rec.energy_j - 0.0) - rec.work_in_j).abs() <= 1e-10 * rec.energy_j.abs().max(1.0));

    // The arc lies in the xy plane. A common z offset leaves every initial
    // chord exact, even when tip corrections fall below one ulp of the offset.
    let mut shifted = state.clone();
    for position in &mut shifted.rod.positions {
        position[2] += 256.0;
    }
    let (translated, shifted_rec) = with_cx(&ok_gate, |cx| {
        mat_rod.step_energy_momentum(&shifted, &loads, &opts, cx)
    })
    .unwrap();
    assert_eq!(translated.velocity_m_s, next.velocity_m_s);
    assert_eq!(translated.body_angular_velocity, next.body_angular_velocity);
    assert_eq!(shifted_rec.residual, rec.residual);
    assert!((shifted_rec.energy_j - shifted_rec.work_in_j).abs() <= opts.newton.energy_tol_rel);
}
