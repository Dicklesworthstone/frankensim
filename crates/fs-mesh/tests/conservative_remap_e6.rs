//! Canonical Phase E6 release gate (`e6.conservative_remap`) for bead
//! `frankensim-ext-adaptivity-remap-u7ay`:
//!
//! 1. **Conforming Local Tet Refinement + Exact P1 Prolongation (`MarkedTetRefinement`):**
//!    - 6-tetrahedron Kuhn decomposition of `[0, 1]^3`, locally refined via
//!      edge-star bisection (`MarkedTetRefinement::build`) with exact
//!      `parent_elements` lineage, zero hanging midpoints, exact P1 affine
//!      prolongation (`< 1e-14`), and mark-order invariance.
//! 2. **Geometric Tet-to-Cartesian Overlap & Affine Moment Conservation (`overlap`):**
//!    - Actual convex clipping of all 12 refined child tetrahedra against a
//!      2x2x2 Cartesian target grid via `tetrahedron_box_moments` and
//!      `tetrahedron_box_density_moments` for affine density
//!      `rho(x,y,z) = 1.0 + 0.6*x + 0.4*y + 0.2*z`, verifying exact total
//!      volume (`1.0`), exact total mass (`1.6`), and exact first moment
//!      (`0.85` along x) to `< 1e-12`.
//! 3. **Conservative Extensive Cell Remap (`conservative_cell_remap`):**
//!    - Feeds the genuine geometric overlap fractions into
//!      `conservative_cell_remap`, proving unity partition coverage
//!      (`< 1e-12`), global conservation (`|balance_defect| <= 1e-12`),
//!      non-negativity preservation, and exact reproduction of uniform-density
//!      target cell inventories (`rho0 * 0.125`).
//! 4. **Adaptivity Receipts, Lineage & Visible QoI Regression (`AdaptivityReceipt`):**
//!    - Positive QoI-improvement receipt (`QoiBoundTrend::Decreased`,
//!      `BalanceStatus::WithinDeclaredTolerance`) derived directly from
//!      `ConservativeRemapReport::accounting`.
//!    - Mandatory QoI-regression fixture (`QoiBoundTrend::Increased`,
//!      `qoi_bound_decreased() == false`,
//!      `BalanceStatus::ExceededDeclaredTolerance`) proving non-improving
//!      adaptivity steps are surfaced transparently, never masked.
//! 5. **Determinism, Cancellation & 6/6 Hostile Typed Refusals:**
//!    - Exact byte-for-byte replay equality over all numerical values and
//!      canonical JSON receipts, plus 6/6 typed refusals (`Cancelled`,
//!      `TooMany`, `SourceCoverageExceeded`, `NonFiniteSourceValue`,
//!      `PhysicalTopologyWithoutConnectivity`, `GradientContinuityUnproven`).

use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_mesh::overlap::{tetrahedron_box_density_moments, tetrahedron_box_moments};
use fs_mesh::{
    AdaptivityAction, AdaptivityEffects, AdaptivityError, AdaptivityReceipt,
    AdaptivityReceiptAuthority, AdaptivityTrigger, BalanceStatus, ConservativeRemapError,
    LineageRecordId, MAX_REMAP_TARGET_CELLS, MarkedTetRefinement, MeshStateId, QoiBoundSnapshot,
    QoiBoundTrend, QoiEvidenceId, QoiId, RemapAccounting, RemapContribution, RemapEvidenceId,
    RemapInvariantId, TetRefinementLimits, TopologyLineage, conservative_cell_remap,
};

fn with_cx<R>(gate: &CancelGate, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let pool = fs_alloc::ArenaPool::new(fs_alloc::ArenaConfig::default());
    pool.scope(|arena| {
        let cx = Cx::new(
            gate,
            arena,
            StreamKey {
                seed: 0x0e6_u64,
                kernel_id: 6,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        f(&cx)
    })
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

fn unit_cube_kuhn_mesh() -> (Vec<[f64; 3]>, Vec<[u32; 4]>) {
    let positions = vec![
        [0.0, 0.0, 0.0], // 0
        [1.0, 0.0, 0.0], // 1
        [0.0, 1.0, 0.0], // 2
        [1.0, 1.0, 0.0], // 3
        [0.0, 0.0, 1.0], // 4
        [1.0, 0.0, 1.0], // 5
        [0.0, 1.0, 1.0], // 6
        [1.0, 1.0, 1.0], // 7
    ];
    // 6 positively oriented face-conforming Kuhn tetrahedra sharing diagonal (0, 7).
    let tetrahedra = vec![
        [0, 1, 3, 7],
        [0, 1, 7, 5],
        [0, 2, 7, 3],
        [0, 2, 6, 7],
        [0, 4, 5, 7],
        [0, 4, 7, 6],
    ];
    (positions, tetrahedra)
}

fn tet_vertices(positions: &[[f64; 3]], tet: [u32; 4]) -> [[f64; 3]; 4] {
    [
        positions[tet[0] as usize],
        positions[tet[1] as usize],
        positions[tet[2] as usize],
        positions[tet[3] as usize],
    ]
}

fn cartesian_2x2x2_boxes() -> Vec<([f64; 3], [f64; 3])> {
    let mut boxes = Vec::with_capacity(8);
    for ix in 0..2 {
        for iy in 0..2 {
            for iz in 0..2 {
                let lo = [0.5 * f64::from(ix), 0.5 * f64::from(iy), 0.5 * f64::from(iz)];
                let hi = [lo[0] + 0.5, lo[1] + 0.5, lo[2] + 0.5];
                boxes.push((lo, hi));
            }
        }
    }
    boxes
}

#[derive(Debug)]
struct RemapGateMetrics {
    child_tets: usize,
    contributions: usize,
    prolong_err: f64,
    vol_err: f64,
    mass_err: f64,
    first_moment_x_err: f64,
    max_cov_defect: f64,
    remap_balance_defect: f64,
    uniform_target_err: f64,
    payload: Vec<u8>,
}

fn run_conservative_remap_pipeline() -> RemapGateMetrics {
    let gate = CancelGate::new_clock_free();
    with_cx(&gate, |cx| {
        let mut payload = Vec::<u8>::with_capacity(4096);
        let mut push_f64 = |v: f64| {
            assert!(v.is_finite(), "non-finite remap metric: {v}");
            payload.extend_from_slice(&v.to_le_bytes());
        };

        // =====================================================================
        // 1. Conforming Edge-Star Local Tet Refinement + Exact P1 Prolongation
        // =====================================================================
        let (positions, tetrahedra) = unit_cube_kuhn_mesh();
        let limits = TetRefinementLimits {
            max_vertices: 128,
            max_tetrahedra: 128,
        };
        let refined = MarkedTetRefinement::build(cx, &positions, &tetrahedra, &[0], &[], limits)
            .expect("Kuhn mesh edge-star refinement must succeed");
        let refined_alt_order =
            MarkedTetRefinement::build(cx, &positions, &tetrahedra, &[5, 2, 0, 5], &[], limits)
                .expect("duplicate/reordered marks must refine identically");
        assert_eq!(
            refined.tetrahedra(),
            refined_alt_order.tetrahedra(),
            "mark ordering and duplicates must not alter refined mesh"
        );
        assert_eq!(
            refined.tetrahedra().len(),
            12,
            "bisecting shared diagonal (0,7) of 6 Kuhn tets must yield 12 conforming children"
        );
        assert_eq!(refined.parent_elements().len(), 12);

        // Exact P1 affine field prolongation check: f(x,y,z) = 2.0 + 3.0*x - 1.5*y + 4.0*z
        let affine = |p: [f64; 3]| 2.0 + 3.0 * p[0] - 1.5 * p[1] + 4.0 * p[2];
        let coarse_vals: Vec<f64> = positions.iter().copied().map(affine).collect();
        let fine_vals = refined
            .prolongate(cx, &coarse_vals)
            .expect("P1 prolongation must succeed");
        let prolong_err = refined
            .positions()
            .iter()
            .zip(&fine_vals)
            .map(|(&p, &v)| (v - affine(p)).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            prolong_err < 1e-14,
            "P1 prolongation must reproduce affine fields exactly, got {prolong_err:.3e}"
        );
        push_f64(prolong_err);

        // =====================================================================
        // 2. Genuine Geometric Tet-to-Box Overlap + Affine Density Moments
        // =====================================================================
        let boxes = cartesian_2x2x2_boxes();
        let density_fn = |p: [f64; 3]| 1.0 + 0.6 * p[0] + 0.4 * p[1] + 0.2 * p[2];
        let mut total_vol = 0.0_f64;
        let mut total_mass = 0.0_f64;
        let mut total_mx = 0.0_f64;

        let mut source_volumes = Vec::with_capacity(refined.tetrahedra().len());
        let mut contributions = Vec::<RemapContribution>::new();

        for (src_idx, &tet) in refined.tetrahedra().iter().enumerate() {
            let verts = tet_vertices(refined.positions(), tet);
            let full_box = tetrahedron_box_moments(verts, [0.0; 3], [1.0; 3], [0.0; 3], cx)
                .expect("whole-cube tet volume must compute");
            assert!(
                full_box.volume > 0.0,
                "refined child tet {src_idx} must have strictly positive volume"
            );
            source_volumes.push(full_box.volume);

            let v_densities = verts.map(density_fn);
            for (tgt_idx, &(lo, hi)) in boxes.iter().enumerate() {
                let ov = tetrahedron_box_moments(verts, lo, hi, [0.0; 3], cx)
                    .expect("tet/subbox overlap must succeed");
                if ov.volume > 0.0 {
                    total_vol += ov.volume;
                    let frac = ov.volume / full_box.volume;
                    contributions.push(RemapContribution::new(src_idx, tgt_idx, frac));
                    let dm =
                        tetrahedron_box_density_moments(verts, v_densities, lo, hi, [0.0; 3], cx)
                            .expect("tet/subbox density moments must succeed");
                    total_mass += dm.mass;
                    total_mx += dm.first[0];
                }
            }
        }
        let vol_err = (total_vol - 1.0).abs();
        let mass_err = (total_mass - 1.6).abs();
        let first_moment_x_err = (total_mx - 0.85).abs();
        assert!(
            vol_err < 1e-12 && mass_err < 1e-12 && first_moment_x_err < 1e-12,
            "geometric tet/box moments failed: vol_err={vol_err:.3e}, mass_err={mass_err:.3e}, mx_err={first_moment_x_err:.3e}"
        );
        push_f64(total_vol);
        push_f64(total_mass);
        push_f64(total_mx);

        // =====================================================================
        // 3. Conservative Extensive Cell Remap (Uniform-Density Reproduction)
        // =====================================================================
        let rho0 = 2.75;
        let source_mass: Vec<f64> = source_volumes.iter().map(|&v| rho0 * v).collect();
        let remap_outcome = conservative_cell_remap(
            &source_mass,
            boxes.len(),
            &contributions,
            1e-12,
            1e-12,
            cx,
        )
        .expect("geometric overlap conservative remap must succeed");
        let report = remap_outcome.report();
        assert!(report.preserves_nonnegative_inputs());
        assert!(
            report.maximum_source_coverage_defect() < 1e-12
                && report.balance_defect().abs() < 1e-12,
            "conservative remap defects exceeded 1e-12: cov={:.3e}, bal={:.3e}",
            report.maximum_source_coverage_defect(),
            report.balance_defect()
        );
        let expected_box_mass = rho0 * 0.125;
        let uniform_target_err = remap_outcome
            .target_values()
            .iter()
            .map(|&v| (v - expected_box_mass).abs() / expected_box_mass)
            .fold(0.0_f64, f64::max);
        assert!(
            uniform_target_err < 1e-12,
            "conservative remap must reproduce uniform density on every Cartesian box to <1e-12, got {uniform_target_err:.3e}"
        );
        for &v in remap_outcome.target_values() {
            push_f64(v);
        }
        payload.extend_from_slice(report.to_json().as_bytes());

        // =====================================================================
        // 4. Adaptivity Receipts: Positive Improvement + Visible QoI Regression
        // =====================================================================
        let qoi_id = QoiId::from_bytes([0x10; 32]);
        let m0 = MeshStateId::from_bytes([0x20; 32]);
        let m1 = MeshStateId::from_bytes([0x21; 32]);
        let m2 = MeshStateId::from_bytes([0x22; 32]);
        let lin_imp = LineageRecordId::from_bytes([0x31; 32]);
        let lin_reg = LineageRecordId::from_bytes([0x32; 32]);
        let eff_refine = AdaptivityEffects::new(true, false, true).expect("valid refine effects");

        // 4a. QoI-improving refinement bound directly to measured remap report
        let remap_acc_ok = report
            .accounting(
                RemapInvariantId::from_bytes([0x41; 32]),
                RemapEvidenceId::from_bytes([0x51; 32]),
                uniform_target_err,
            )
            .expect("measured remap report must build accounting");
        let receipt_improved = AdaptivityReceipt::admit(
            AdaptivityTrigger::GoalOriented,
            TopologyLineage::new(AdaptivityAction::HRefine, eff_refine, m0, m1, lin_imp)
                .expect("valid lineage"),
            QoiBoundSnapshot::new(m0, qoi_id, QoiEvidenceId::from_bytes([0x61; 32]), 0.12, 0.03)
                .expect("before snapshot"),
            QoiBoundSnapshot::new(m1, qoi_id, QoiEvidenceId::from_bytes([0x62; 32]), 0.04, 0.02)
                .expect("after snapshot"),
            remap_acc_ok,
        )
        .expect("improving adaptivity receipt must admit");
        assert_eq!(receipt_improved.qoi_trend(), QoiBoundTrend::Decreased);
        assert!(receipt_improved.qoi_bound_decreased());
        assert_eq!(
            receipt_improved.remap().balance_status(),
            BalanceStatus::WithinDeclaredTolerance
        );
        assert_eq!(
            receipt_improved.authority(),
            AdaptivityReceiptAuthority::DeclarationOnly
        );
        let imp_json = receipt_improved.to_json();
        assert!(imp_json.contains("\"qoi_bound_decreased\":true"));
        payload.extend_from_slice(imp_json.as_bytes());

        // 4b. Visible QoI-regression + exceeded-balance fixture (mandatory u7ay check)
        let remap_acc_bad = RemapAccounting::new(
            RemapInvariantId::from_bytes([0x42; 32]),
            RemapEvidenceId::from_bytes([0x52; 32]),
            -2.5e-5,
            1.0e-6,
            4.0e-4,
        )
        .expect("exceeded-tolerance accounting is admissible so regression stays visible");
        let receipt_regressed = AdaptivityReceipt::admit(
            AdaptivityTrigger::MovingMesh,
            TopologyLineage::new(
                AdaptivityAction::AnisotropicRemesh,
                eff_refine,
                m1,
                m2,
                lin_reg,
            )
            .expect("valid regression lineage"),
            QoiBoundSnapshot::new(m1, qoi_id, QoiEvidenceId::from_bytes([0x63; 32]), 0.04, 0.02)
                .expect("before snapshot"),
            QoiBoundSnapshot::new(m2, qoi_id, QoiEvidenceId::from_bytes([0x64; 32]), 0.09, 0.03)
                .expect("after snapshot"),
            remap_acc_bad,
        )
        .expect("regressing adaptivity receipt must be recorded transparently");
        assert_eq!(receipt_regressed.qoi_trend(), QoiBoundTrend::Increased);
        assert!(!receipt_regressed.qoi_bound_decreased());
        assert_eq!(
            receipt_regressed.remap().balance_status(),
            BalanceStatus::ExceededDeclaredTolerance
        );
        let reg_json = receipt_regressed.to_json();
        assert!(reg_json.contains("\"qoi_bound_decreased\":false"));
        assert!(reg_json.contains("\"balance_status\":\"exceeded-declared-tolerance\""));
        payload.extend_from_slice(reg_json.as_bytes());

        RemapGateMetrics {
            child_tets: refined.tetrahedra().len(),
            contributions: contributions.len(),
            prolong_err,
            vol_err,
            mass_err,
            first_moment_x_err,
            max_cov_defect: report.maximum_source_coverage_defect(),
            remap_balance_defect: report.balance_defect().abs(),
            uniform_target_err,
            payload,
        }
    })
}

#[test]
fn e6_conservative_remap_end_to_end_gate() {
    let run1 = run_conservative_remap_pipeline();
    let run2 = run_conservative_remap_pipeline();
    assert_eq!(
        run1.payload, run2.payload,
        "independent conservative-remap replay must be byte-for-byte identical"
    );
    let digest = fnv1a_64(&run1.payload);

    // =========================================================================
    // Hostile Negative Twin: 6/6 Stable Typed Refusals
    // =========================================================================
    // 1. Pre-cancelled context refuses without partial publication
    let cancelled = CancelGate::new_clock_free();
    cancelled.request();
    with_cx(&cancelled, |cx| {
        let err = conservative_cell_remap(
            &[1.0],
            1,
            &[RemapContribution::new(0, 0, 1.0)],
            0.0,
            0.0,
            cx,
        )
        .expect_err("cancelled remap must refuse");
        assert_eq!(err, ConservativeRemapError::Cancelled);
    });

    let gate = CancelGate::new_clock_free();
    with_cx(&gate, |cx| {
        // 2. Exceeding static target cap (MAX_REMAP_TARGET_CELLS + 1) refuses
        let err_cap = conservative_cell_remap(
            &[1.0],
            MAX_REMAP_TARGET_CELLS + 1,
            &[RemapContribution::new(0, 0, 1.0)],
            0.0,
            0.0,
            cx,
        )
        .expect_err("target_cells > cap must refuse");
        assert!(matches!(
            err_cap,
            ConservativeRemapError::TooMany {
                field: "target_cells",
                ..
            }
        ));

        // 3. Non-unity source coverage partition refuses
        let err_cov = conservative_cell_remap(
            &[5.0],
            1,
            &[RemapContribution::new(0, 0, 0.85)],
            1e-9,
            1e-9,
            cx,
        )
        .expect_err("non-unity overlap partition must refuse");
        assert!(matches!(
            err_cov,
            ConservativeRemapError::SourceCoverageExceeded { .. }
        ));

        // 4. Non-finite source inventory refuses
        let err_nan = conservative_cell_remap(
            &[f64::NAN],
            1,
            &[RemapContribution::new(0, 0, 1.0)],
            1e-9,
            1e-9,
            cx,
        )
        .expect_err("NaN source value must refuse");
        assert!(matches!(
            err_nan,
            ConservativeRemapError::NonFiniteSourceValue { .. }
        ));
    });

    // 5. Physical-topology change without connectivity change refuses
    let err_topo = AdaptivityEffects::new(false, true, true)
        .expect_err("physical topology change without connectivity change must refuse");
    assert_eq!(err_topo, AdaptivityError::PhysicalTopologyWithoutConnectivity);

    // 6. Suppressing gradient discontinuity without continuity proof refuses
    let err_grad = AdaptivityEffects::new(true, false, false)
        .expect_err("unproven gradient continuity suppression must refuse");
    assert_eq!(err_grad, AdaptivityError::GradientContinuityUnproven);

    println!(
        "E6_CONSERVATIVE_REMAP_OK child_tets={} contributions={} prolong_err={:.3e} vol_err={:.3e} mass_err={:.3e} mx_err={:.3e} max_cov_defect={:.3e} remap_bal={:.3e} uniform_err={:.3e} hostile_refusals=6/6 digest={digest:016x}",
        run1.child_tets,
        run1.contributions,
        run1.prolong_err,
        run1.vol_err,
        run1.mass_err,
        run1.first_moment_x_err,
        run1.max_cov_defect,
        run1.remap_balance_defect,
        run1.uniform_target_err,
    );
}
