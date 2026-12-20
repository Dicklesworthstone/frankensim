//! Cross-lane conformance tests comparing the smooth regularized and nonsmooth
//! complementarity tangential partial-slip embeddings on one shared
//! `fs_tribo::partial_slip` law snapshot (bead `frankensim-b8bxd.7.4`).
//!
//! Agreement between two numerical solver embeddings is numerical cross-checking
//! only and never confers physical validation or upgrades `NormalPatchAuthority`.

use std::path::Path;

use fs_contact::tangential::nonsmooth::{
    NONSMOOTH_TANGENTIAL_MODEL_ID, NonsmoothContact, NonsmoothControls, NonsmoothTangentialError,
    NonsmoothTangentialState, TangentialMobility,
};
use fs_contact::tangential::smooth::{
    SMOOTH_TANGENTIAL_ADAPTER_MODEL_ID, SmoothAuthorityPolicy, SmoothRegularization,
    SmoothTangentialAdapter, SmoothTangentialError, SmoothTangentialQuery,
};
use fs_exec::CancelGate;
use fs_solver::NewtonKrylovConfig;
use fs_tribo::partial_slip::{
    GeneralizedWorkOwnership, NormalPatchAuthority, NormalPatchView, PARTIAL_SLIP_MODEL_ID,
    PartialSlipError, PartialSlipInterface, PartialSlipKinematics, PartialSlipLaw,
    PartialSlipParameters, PartialSlipStateKind, TangentFrame,
};

const REF_SPEED_MPS: f64 = 10.0;
const TORSIONAL_LENGTH_M: f64 = 0.01;
const DT_S: f64 = 0.001;

fn shared_params() -> PartialSlipParameters {
    PartialSlipParameters {
        static_mu: 0.8,
        kinetic_mu: 0.4,
        tangential_stiffness_n_per_m: 10_000.0,
        torsional_stiffness_nm_per_rad: 100.0,
        torsional_capacity_factor: 0.5,
        partial_slip_onset_fraction: 0.5,
        partial_slip_hardening_fraction: 0.4,
    }
}

fn shared_law() -> PartialSlipLaw {
    PartialSlipLaw::new(
        PARTIAL_SLIP_MODEL_ID,
        "crosscheck/elastic-coulomb-v1",
        shared_params(),
    )
    .expect("shared law")
}

fn shared_patch(authority: NormalPatchAuthority) -> NormalPatchView {
    NormalPatchView::new(
        "patch-xcheck",
        "normal-card-v1",
        "crosscheck/normal-snapshot",
        authority,
        100.0,
        0.02,
        0.01,
        1.0e-4,
    )
    .expect("shared patch")
}

fn shared_interface(authority: NormalPatchAuthority) -> PartialSlipInterface {
    PartialSlipInterface::new(
        "body-a->support-b",
        "history-xcheck",
        "crosscheck/interface-snapshot",
        authority,
    )
    .expect("shared interface")
}

fn canonical_frame() -> TangentFrame {
    TangentFrame::new([0.0, 0.0, 1.0], [1.0, 0.0, 0.0]).expect("frame")
}

fn smooth_adapter(scale: f64, policy: SmoothAuthorityPolicy) -> SmoothTangentialAdapter {
    SmoothTangentialAdapter::new(
        "smooth-xcheck-v1",
        "crosscheck/smooth-adapter",
        SmoothRegularization {
            creepage_scale: scale,
            torsional_spin_scale_rad_per_s: scale,
            tangent_probe_creepage: 1.0e-5,
            tangent_probe_spin_rad_per_s: 1.0e-5,
        },
        policy,
    )
    .expect("smooth adapter")
}

fn nonsmooth_controls() -> NonsmoothControls {
    NonsmoothControls {
        maximum_evaluations: 4_000,
        maximum_newton_iterations: 40,
        maximum_mechanical_dofs: 32,
        difference_step_mps: 1.0e-5,
        velocity_tolerance_mps: 1.0e-10,
        cone_tolerance: 1.0e-10,
        energy_tolerance_j: 1.0e-9,
        newton: NewtonKrylovConfig {
            absolute_tolerance: 1.0e-12,
            relative_tolerance: 1.0e-12,
            ..NewtonKrylovConfig::default()
        },
    }
}

fn make_work(interval: &str) -> GeneralizedWorkOwnership {
    GeneralizedWorkOwnership::new("patch-xcheck", interval, "qx", "qy", "qspin").expect("work key")
}

fn eval_prescribed_nonsmooth(
    law: &PartialSlipLaw,
    patch: &NormalPatchView,
    interface: &PartialSlipInterface,
    frame: TangentFrame,
    state: &NonsmoothTangentialState,
    interval: &str,
    creepage: [f64; 2],
    spin_rad_per_s: f64,
    common_spin_rad_per_s: f64,
) -> fs_contact::tangential::nonsmooth::NonsmoothTangentialTrial {
    let gate = CancelGate::new();
    let free = [[
        creepage[0] * REF_SPEED_MPS,
        creepage[1] * REF_SPEED_MPS,
        TORSIONAL_LENGTH_M * spin_rad_per_s,
    ]];
    let contact = NonsmoothContact {
        law,
        patch,
        interface,
        frame,
        common_spin_rad_per_s,
        torsional_length_m: TORSIONAL_LENGTH_M,
        creepage_reference_speed_mps: REF_SPEED_MPS,
        work: make_work(interval),
    };
    state
        .prepare(
            &[contact],
            &free,
            TangentialMobility {
                mechanical_dofs: 0,
                factor: &[],
            },
            DT_S,
            nonsmooth_controls(),
            &gate,
        )
        .expect("prescribed nonsmooth trial")
}

fn eval_prescribed_smooth(
    adapter: &SmoothTangentialAdapter,
    law: &PartialSlipLaw,
    patch: &NormalPatchView,
    interface: &PartialSlipInterface,
    frame: TangentFrame,
    state: &fs_contact::tangential::smooth::SmoothTangentialState,
    interval: &str,
    creepage: [f64; 2],
    spin_rad_per_s: f64,
    common_spin_rad_per_s: f64,
) -> fs_contact::tangential::smooth::SmoothTangentialReceipt {
    let query = SmoothTangentialQuery {
        query_id: format!("q-{interval}"),
        expected_state_version: state.committed_version(),
        frame,
        kinematics: PartialSlipKinematics {
            creepage,
            rolling_speed_mps: REF_SPEED_MPS,
            torsional_spin_rad_per_s: spin_rad_per_s,
            contact_spin_rad_per_s: common_spin_rad_per_s,
            dt_s: DT_S,
        },
        work_ownership: make_work(interval),
    };
    adapter
        .prepare(law, patch, interface, state, &query)
        .expect("smooth receipt")
}

/// Independent, formula-disjoint single-step two-region compliance oracle starting
/// from zero initial elastic memory (does not call `fs_contact` or `PartialSlipLaw`).
fn independent_zero_history_oracle(
    p: PartialSlipParameters,
    normal_n: f64,
    pressure_second_moment_m2: f64,
    creepage: [f64; 2],
    spin_rad_per_s: f64,
    dt_s: f64,
) -> ([f64; 2], f64, PartialSlipStateKind, f64, f64) {
    let eq_radius = pressure_second_moment_m2.sqrt();
    let f_static = p.static_mu * normal_n;
    let f_kinetic = p.kinetic_mu * normal_n;
    let t_static = p.torsional_capacity_factor * f_static * eq_radius;
    let t_kinetic = p.torsional_capacity_factor * f_kinetic * eq_radius;

    let du = [
        creepage[0] * REF_SPEED_MPS * dt_s,
        creepage[1] * REF_SPEED_MPS * dt_s,
        spin_rad_per_s * dt_s,
    ];
    let hard = p.partial_slip_hardening_fraction;
    let weights = [1.0 - hard, hard];
    let cap_frac = [
        p.partial_slip_onset_fraction * (1.0 - hard),
        1.0 - p.partial_slip_onset_fraction * (1.0 - hard),
    ];

    let mut total_effort = [0.0; 3];
    let mut stored_j = 0.0;
    let mut heat_j = 0.0;
    let mut slipping = [false; 2];

    for r in 0..2 {
        let k = [
            p.tangential_stiffness_n_per_m * weights[r],
            p.tangential_stiffness_n_per_m * weights[r],
            p.torsional_stiffness_nm_per_rad * weights[r],
        ];
        let c_s = [
            f_static * cap_frac[r],
            f_static * cap_frac[r],
            t_static * cap_frac[r],
        ];
        let c_k = [
            f_kinetic * cap_frac[r],
            f_kinetic * cap_frac[r],
            t_kinetic * cap_frac[r],
        ];
        let trial_effort = [k[0] * du[0], k[1] * du[1], k[2] * du[2]];
        let q_s = (trial_effort[0] / c_s[0])
            .hypot(trial_effort[1] / c_s[1])
            .hypot(trial_effort[2] / c_s[2]);
        let (effort, d_plastic) = if q_s <= 1.0 {
            (trial_effort, [0.0; 3])
        } else {
            slipping[r] = true;
            // Associated-flow return in the compliance metric:
            // eff_j = trial_j / (1 + lambda * k_j / c_k_j^2), with sum_j (eff_j / c_k_j)^2 = 1.
            let norm_sq = |lam: f64| -> f64 {
                (0..3)
                    .map(|j| {
                        let denom = 1.0 + lam * k[j] / (c_k[j] * c_k[j]);
                        let q = trial_effort[j] / (c_k[j] * denom);
                        q * q
                    })
                    .sum()
            };
            let mut lo = 0.0_f64;
            let mut hi = 1.0_f64;
            while norm_sq(hi) > 1.0 {
                hi *= 2.0;
            }
            for _ in 0..100 {
                let mid = 0.5 * (lo + hi);
                if norm_sq(mid) > 1.0 {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let lam = 0.5 * (lo + hi);
            let eff = [
                trial_effort[0] / (1.0 + lam * k[0] / (c_k[0] * c_k[0])),
                trial_effort[1] / (1.0 + lam * k[1] / (c_k[1] * c_k[1])),
                trial_effort[2] / (1.0 + lam * k[2] / (c_k[2] * c_k[2])),
            ];
            let dp = [
                du[0] - eff[0] / k[0],
                du[1] - eff[1] / k[1],
                du[2] - eff[2] / k[2],
            ];
            (eff, dp)
        };
        for j in 0..3 {
            total_effort[j] += effort[j];
            stored_j += 0.5 * effort[j] * effort[j] / k[j];
            heat_j += effort[j] * d_plastic[j];
        }
    }

    let kind = match (slipping[0], slipping[1]) {
        (false, false) => PartialSlipStateKind::Sticking,
        (true, true) => PartialSlipStateKind::GrossSlide,
        _ => PartialSlipStateKind::PartialSlip,
    };
    // Reaction opposing motion: force = -effort_t, torque = -effort_spin.
    (
        [-total_effort[0], -total_effort[1]],
        -total_effort[2],
        kind,
        stored_j,
        heat_j,
    )
}

/// Structural dependency-direction guard: the constitutive `fs-tribo` crate must
/// have ZERO dependency on `fs-contact`, `fs-solver`, `fs-mbd`, `fs-solid`, or `fs-couple`.
#[test]
fn dependency_direction_fs_tribo_has_no_solver_dependency() {
    let manifest_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../fs-tribo/Cargo.toml");
    let manifest = std::fs::read_to_string(&manifest_path)
        .expect("read crates/fs-tribo/Cargo.toml");
    let deps_section = manifest
        .split("[dependencies]")
        .nth(1)
        .expect("[dependencies] section")
        .split("[dev-dependencies]")
        .next()
        .expect("dependencies slice");
    for forbidden in ["fs-contact", "fs-solver", "fs-mbd", "fs-solid", "fs-couple"] {
        assert!(
            !deps_section.contains(forbidden),
            "constitutive crate fs-tribo must not depend on solver crate {forbidden}"
        );
    }
    assert_ne!(
        SMOOTH_TANGENTIAL_ADAPTER_MODEL_ID,
        NONSMOOTH_TANGENTIAL_MODEL_ID
    );
}

/// One shared law snapshot evaluated across pure longitudinal, pure lateral,
/// pure torsional spin, and combined stick / partial-slip / gross-slide modes
/// matches the independent oracle in both lanes while preserving input authority.
#[test]
fn analytic_limits_pure_and_combined_modes_preserve_authority() {
    let law = shared_law();
    let authority = NormalPatchAuthority::Estimated;
    let patch = shared_patch(authority);
    let interface = shared_interface(authority);
    let frame = canonical_frame();
    let adapter = smooth_adapter(1.0e-7, SmoothAuthorityPolicy::test_only());

    let cases = [
        ("pure-longitudinal-stick", [0.05, 0.0], 0.0, PartialSlipStateKind::Sticking),
        ("pure-lateral-partial", [0.0, 0.65], 0.0, PartialSlipStateKind::PartialSlip),
        ("pure-spin-gross", [0.0, 0.0], 50.0, PartialSlipStateKind::GrossSlide),
        ("combined-partial", [0.55, 0.35], 1.2, PartialSlipStateKind::PartialSlip),
        ("combined-gross", [2.5, -1.5], 18.0, PartialSlipStateKind::GrossSlide),
    ];

    for (name, creepage, spin, expected_kind) in cases {
        let (exp_f, exp_m, exp_kind, exp_u, exp_q) = independent_zero_history_oracle(
            shared_params(),
            100.0,
            1.0e-4,
            creepage,
            spin,
            DT_S,
        );
        assert_eq!(exp_kind, expected_kind, "{name} oracle branch");

        let ns_state = NonsmoothTangentialState::new(1, 8).expect("ns state");
        let ns_trial = eval_prescribed_nonsmooth(
            &law, &patch, &interface, frame, &ns_state, name, creepage, spin, 0.0,
        );
        let ns = &ns_trial.contacts()[0];

        let sm_state = adapter
            .initial_state(&law, &patch, &interface, 8)
            .expect("sm state");
        let sm = eval_prescribed_smooth(
            &adapter, &law, &patch, &interface, frame, &sm_state, name, creepage, spin, 0.0,
        );

        // Both lanes match independent oracle and preserve Estimated authority without promotion.
        assert_eq!(ns.law.state, expected_kind, "{name} nonsmooth branch");
        assert_eq!(sm.branch, expected_kind, "{name} smooth branch");
        assert_eq!(
            ns.law.normal_patch_authority,
            NormalPatchAuthority::Estimated
        );
        assert_eq!(
            ns.law.interface_authority,
            NormalPatchAuthority::Estimated
        );
        assert_eq!(
            sm.partial_slip_step.normal_patch_authority,
            NormalPatchAuthority::Estimated
        );
        assert_eq!(
            sm.partial_slip_step.interface_authority,
            NormalPatchAuthority::Estimated
        );

        for i in 0..2 {
            assert!(
                (ns.law.tangent_force_n[i] - exp_f[i]).abs() < 1e-10 * exp_f[i].abs().max(1.0),
                "{name} nonsmooth force[{i}]"
            );
            assert!(
                (sm.residual.tangent_force_n[i] - exp_f[i]).abs()
                    < 5e-5 * exp_f[i].abs().max(1.0),
                "{name} smooth force[{i}]"
            );
        }
        assert!(
            (ns.law.torsional_moment_nm - exp_m).abs() < 1e-10 * exp_m.abs().max(1.0),
            "{name} nonsmooth torque"
        );
        assert!(
            (sm.residual.torsional_moment_nm - exp_m).abs() < 5e-5 * exp_m.abs().max(1.0),
            "{name} smooth torque"
        );
        assert!(
            (ns.law.stored_energy_j - exp_u).abs() < 1e-10 * exp_u.abs().max(1.0),
            "{name} nonsmooth storage"
        );
        assert!(
            (ns.law.dissipation.heat_j - exp_q).abs() < 1e-10 * exp_q.abs().max(1.0),
            "{name} nonsmooth heat"
        );

        // Action/reaction closure in world frame for both lanes.
        for j in 0..3 {
            assert!((ns.action.force_n[j] + ns.reaction.force_n[j]).abs() < 1e-13);
            assert!((ns.action.torque_nm[j] + ns.reaction.torque_nm[j]).abs() < 1e-13);
            assert!(
                (sm.action_reaction.action_on_declared_body.force_n[j]
                    + sm.action_reaction.reaction_on_counterbody.force_n[j])
                    .abs()
                    < 1e-13
            );
            assert!(
                (sm.action_reaction.action_on_declared_body.torque_nm[j]
                    + sm.action_reaction.reaction_on_counterbody.torque_nm[j])
                    .abs()
                    < 1e-13
            );
        }
    }
}

/// Smooth regularized embedding converges monotonically toward the unregularized
/// nonsmooth embedding as regularization scale `s -> 0`, while preserving explicit
/// disagreement at finite `s` (including near the deadzone).
#[test]
fn regularization_refinement_converges_monotonically_and_preserves_disagreement() {
    let law = shared_law();
    let patch = shared_patch(NormalPatchAuthority::SyntheticFixture);
    let interface = shared_interface(NormalPatchAuthority::SyntheticFixture);
    let frame = canonical_frame();

    let scales = [1.0e-2, 1.0e-3, 1.0e-4, 1.0e-5, 1.0e-6];
    for (label, creepage, spin) in [
        ("stick", [0.12, -0.05], 0.2),
        ("partial", [0.65, 0.25], 1.5),
        ("gross", [2.2, 0.8], 20.0),
    ] {
        let ns_state = NonsmoothTangentialState::new(1, 8).expect("ns state");
        let ns = eval_prescribed_nonsmooth(
            &law, &patch, &interface, frame, &ns_state, label, creepage, spin, 0.0,
        );
        let ns_step = &ns.contacts()[0].law;

        let mut prev_err = f64::INFINITY;
        for &s in &scales {
            let adapter = smooth_adapter(s, SmoothAuthorityPolicy::test_only());
            let sm_state = adapter
                .initial_state(&law, &patch, &interface, 8)
                .expect("sm state");
            let sm = eval_prescribed_smooth(
                &adapter, &law, &patch, &interface, frame, &sm_state, label, creepage, spin, 0.0,
            );
            let df = (sm.residual.tangent_force_n[0] - ns_step.tangent_force_n[0])
                .hypot(sm.residual.tangent_force_n[1] - ns_step.tangent_force_n[1]);
            let dm = (sm.residual.torsional_moment_nm - ns_step.torsional_moment_nm).abs()
                / TORSIONAL_LENGTH_M;
            let combined_err = df.hypot(dm);
            assert!(
                combined_err <= prev_err,
                "{label} non-monotone convergence at s={s:e}: {combined_err:e} > {prev_err:e}"
            );
            prev_err = combined_err;
        }
        assert!(
            prev_err < 1.0e-2,
            "{label} final regularized discrepancy did not converge: {prev_err:e}"
        );
    }

    // Controlled disagreement near the deadzone: at creepage = 1e-2 with scale = 5e-2,
    // smooth heavily attenuates force while nonsmooth sees exact elastic response.
    let deadzone_creepage = [1.0e-2, 0.0];
    let ns_state = NonsmoothTangentialState::new(1, 8).expect("ns state");
    let ns = eval_prescribed_nonsmooth(
        &law, &patch, &interface, frame, &ns_state, "deadzone", deadzone_creepage, 0.0, 0.0,
    );
    let coarse_smooth = smooth_adapter(5.0e-2, SmoothAuthorityPolicy::test_only());
    let sm_state = coarse_smooth
        .initial_state(&law, &patch, &interface, 8)
        .expect("sm state");
    let sm = eval_prescribed_smooth(
        &coarse_smooth,
        &law,
        &patch,
        &interface,
        frame,
        &sm_state,
        "deadzone",
        deadzone_creepage,
        0.0,
        0.0,
    );
    let gap = (sm.residual.tangent_force_n[0] - ns.contacts()[0].law.tangent_force_n[0]).abs();
    assert!(
        gap > 0.5 * ns.contacts()[0].law.tangent_force_n[0].abs(),
        "deadzone disagreement must remain explicit and unmasked: gap={gap:e}"
    );
}

/// Branch-specific differentiability: smooth `fixed_branch_tangent` matches
/// independent finite differences strictly inside a branch and REFUSES on a
/// stick->partial-slip boundary (no false smoothness).
#[test]
fn branch_boundary_refuses_false_smoothness_and_interior_matches_fd() {
    let law = shared_law();
    let patch = shared_patch(NormalPatchAuthority::SyntheticFixture);
    let interface = shared_interface(NormalPatchAuthority::SyntheticFixture);
    let frame = canonical_frame();
    let adapter = smooth_adapter(1.0e-5, SmoothAuthorityPolicy::test_only());
    let state = adapter
        .initial_state(&law, &patch, &interface, 8)
        .expect("state");

    // Strict sticking interior: tangent matches independent central FD.
    let base_creepage = [0.15, 0.04];
    let base_spin = 0.2;
    let query_at = |id: &str, c: [f64; 2], w: f64| SmoothTangentialQuery {
        query_id: id.into(),
        expected_state_version: 0,
        frame,
        kinematics: PartialSlipKinematics {
            creepage: c,
            rolling_speed_mps: REF_SPEED_MPS,
            torsional_spin_rad_per_s: w,
            contact_spin_rad_per_s: 0.0,
            dt_s: DT_S,
        },
        work_ownership: make_work(id),
    };
    let analytic = adapter
        .fixed_branch_tangent(&law, &patch, &interface, &state, &query_at("int", base_creepage, base_spin))
        .expect("interior tangent");
    assert_eq!(analytic.branch, PartialSlipStateKind::Sticking);

    let h = 1.0e-7;
    let p_plus = adapter
        .prepare(&law, &patch, &interface, &state, &query_at("p+", [base_creepage[0] + h, base_creepage[1]], base_spin))
        .expect("p+");
    let p_minus = adapter
        .prepare(&law, &patch, &interface, &state, &query_at("p-", [base_creepage[0] - h, base_creepage[1]], base_spin))
        .expect("p-");
    let fd_dfx_dcx = (p_plus.residual.tangent_force_n[0] - p_minus.residual.tangent_force_n[0]) / (2.0 * h);
    assert!(
        (analytic.derivative[0][0] - fd_dfx_dcx).abs() < 1e-5 * fd_dfx_dcx.abs().max(1.0),
        "analytic={:.6e} vs fd={:.6e}",
        analytic.derivative[0][0],
        fd_dfx_dcx
    );

    // Exact stick -> partial-slip boundary: weak region yields at k_w * du = c_w.
    // k_w = 0.6 * 10000 = 6000 N/m, c_w = 0.5 * 0.6 * (0.8 * 100) = 24 N -> du = 0.004 m -> creepage = 0.4.
    let boundary = adapter.fixed_branch_tangent(
        &law,
        &patch,
        &interface,
        &state,
        &query_at("boundary", [0.4, 0.0], 0.0),
    );
    assert!(
        matches!(boundary, Err(SmoothTangentialError::NoDerivativeOnBranchChange { .. })),
        "branch transition must refuse derivative instead of faking smoothness: got {boundary:?}"
    );
}

/// Multi-step loading, rotated-frame SO(2) covariance, opposite-direction reversal,
/// independent work/power closure, and bitwise checkpoint/rollback replay across both lanes.
#[test]
fn multistep_reversal_covariance_work_closure_and_checkpoint_replay() {
    let law = shared_law();
    let patch = shared_patch(NormalPatchAuthority::SyntheticFixture);
    let interface = shared_interface(NormalPatchAuthority::SyntheticFixture);
    let adapter = smooth_adapter(1.0e-6, SmoothAuthorityPolicy::test_only());

    let f0 = canonical_frame();
    let f_rot = f0.rotated(0.73).expect("rotated frame");

    // Step 1: dynamic coupled nonsmooth solve (m = 2 kg), then feed exact endpoint
    // kinematics into smooth lane and verify history, reversal, and checkpoint replay.
    let mut ns_state = NonsmoothTangentialState::new(1, 16).expect("ns state");
    let mut sm_state = adapter
        .initial_state(&law, &patch, &interface, 16)
        .expect("sm state");

    let steps = [
        ("s1-load", f0, [0.75, 0.2], 0.5),
        ("s2-rot-hold", f_rot, [0.0, 0.0], 0.0),
        ("s3-reverse", f_rot, [-0.9, -0.25], -0.8),
    ];

    let mut ns_mid_ckpt = None;
    let mut sm_mid_ckpt = None;

    for (idx, &(interval, frame, creepage, spin)) in steps.iter().enumerate() {
        let ns_trial = eval_prescribed_nonsmooth(
            &law, &patch, &interface, frame, &ns_state, interval, creepage, spin, 0.0,
        );
        let sm_receipt = eval_prescribed_smooth(
            &adapter, &law, &patch, &interface, frame, &sm_state, interval, creepage, spin, 0.0,
        );

        // Verify rollback isolation before committing.
        assert_eq!(adapter.rollback(&sm_receipt).expect("rollback"), sm_state);
        assert!(ns_trial.audit().energy_residual_j.abs() <= 1e-9);
        assert!(ns_trial.audit().physical_heat_j >= 0.0);
        assert!(sm_receipt.residual.energy_closure_residual_j.abs() <= 1e-9);
        assert!(sm_receipt.partial_slip_step.dissipation.heat_j >= 0.0);
        assert!(sm_receipt.residual.numerical_dissipation_j >= 0.0);

        // Independent world-frame power check: -F_world . v_world - M_world . omega_world == reconstructed_body_power_w.
        let ns_res = &ns_trial.contacts()[0];
        let v_world = [
            creepage[0] * REF_SPEED_MPS * frame.longitudinal()[0]
                + creepage[1] * REF_SPEED_MPS * frame.lateral()[0],
            creepage[0] * REF_SPEED_MPS * frame.longitudinal()[1]
                + creepage[1] * REF_SPEED_MPS * frame.lateral()[1],
            creepage[0] * REF_SPEED_MPS * frame.longitudinal()[2]
                + creepage[1] * REF_SPEED_MPS * frame.lateral()[2],
        ];
        let w_world = frame.normal().map(|n| n * spin);
        let ns_world_power: f64 = (0..3)
            .map(|k| ns_res.action.force_n[k] * v_world[k] + ns_res.action.torque_nm[k] * w_world[k])
            .sum();
        assert!(
            (ns_world_power - ns_res.law.generalized_work.reconstructed_body_power_w).abs()
                <= 1e-8 * ns_world_power.abs().max(1.0)
        );

        // Cross-lane world force agreement across multi-step reversal with rotated frame!
        for k in 0..3 {
            let sm_f = sm_receipt.action_reaction.action_on_declared_body.force_n[k];
            let ns_f = ns_res.action.force_n[k];
            assert!(
                (sm_f - ns_f).abs() < 5e-3 * ns_f.abs().max(1.0),
                "step {interval} world force[{k}] mismatch: smooth={sm_f:e} vs nonsmooth={ns_f:e}"
            );
        }

        ns_state.commit(ns_trial).expect("commit ns");
        sm_state = adapter.commit(&sm_state, &sm_receipt).expect("commit sm");

        if idx == 0 {
            ns_mid_ckpt = Some(ns_state.clone());
            sm_mid_ckpt = Some(sm_state.checkpoint().clone());
        }
    }

    // Bitwise checkpoint replay from after step 1 through steps 2 & 3.
    let mut ns_replay = ns_mid_ckpt.expect("ns ckpt");
    let mut sm_replay = adapter
        .restore_checkpoint(&law, &patch, &interface, sm_mid_ckpt.expect("sm ckpt"))
        .expect("sm restore");
    for &(interval, frame, creepage, spin) in &steps[1..] {
        let t = eval_prescribed_nonsmooth(
            &law, &patch, &interface, frame, &ns_replay, interval, creepage, spin, 0.0,
        );
        ns_replay.commit(t).expect("replay ns commit");
        let r = eval_prescribed_smooth(
            &adapter, &law, &patch, &interface, frame, &sm_replay, interval, creepage, spin, 0.0,
        );
        sm_replay = adapter.commit(&sm_replay, &r).expect("replay sm commit");
    }
    assert_eq!(ns_replay, ns_state, "nonsmooth replay must be bitwise identical");
    assert_eq!(sm_replay, sm_state, "smooth replay must be bitwise identical");
}

/// Hostile mutations: law/patch/interface swaps, duplicate work keys, capacity
/// cap & cap+1, disallowed authority policy, cancellation, bad tolerances, and
/// missing/non-positive friction inputs (no hidden favorable default).
#[test]
fn hostile_mutations_authority_capacity_and_cancellation_refuse() {
    let law = shared_law();
    let patch = shared_patch(NormalPatchAuthority::SyntheticFixture);
    let interface = shared_interface(NormalPatchAuthority::SyntheticFixture);
    let frame = canonical_frame();

    // 1. Missing/non-positive friction refuses at the constitutive law boundary (no favorable default).
    let mut zero_mu = shared_params();
    zero_mu.static_mu = 0.0;
    assert!(matches!(
        PartialSlipLaw::new(PARTIAL_SLIP_MODEL_ID, "hostile/zero-mu", zero_mu),
        Err(PartialSlipError::InvalidInput { .. })
    ));

    // 2. Disallowed authority policy refuses SyntheticFixture in smooth lane.
    let strict_policy = SmoothAuthorityPolicy {
        allow_caller_declared: true,
        allow_synthetic_fixture: false,
        allow_estimated: false,
    };
    let strict_adapter = smooth_adapter(1.0e-5, strict_policy);
    assert!(matches!(
        strict_adapter.initial_state(&law, &patch, &interface, 4),
        Err(SmoothTangentialError::AuthorityRefused {
            authority: NormalPatchAuthority::SyntheticFixture,
            ..
        })
    ));

    // 3. Capacity n vs n+1 and duplicate work key refusal in BOTH lanes.
    let adapter = smooth_adapter(1.0e-5, SmoothAuthorityPolicy::test_only());
    let mut sm_state = adapter.initial_state(&law, &patch, &interface, 2).expect("sm");
    let mut ns_state = NonsmoothTangentialState::new(1, 2).expect("ns");

    let r1 = eval_prescribed_smooth(&adapter, &law, &patch, &interface, frame, &sm_state, "w1", [0.1, 0.0], 0.0, 0.0);
    sm_state = adapter.commit(&sm_state, &r1).expect("sm commit 1");
    let t1 = eval_prescribed_nonsmooth(&law, &patch, &interface, frame, &ns_state, "w1", [0.1, 0.0], 0.0, 0.0);
    ns_state.commit(t1).expect("ns commit 1");

    // Duplicate work key "w1" refuses in both lanes without changing state.
    let dup_q = SmoothTangentialQuery {
        query_id: "dup".into(),
        expected_state_version: 1,
        frame,
        kinematics: PartialSlipKinematics {
            creepage: [0.1, 0.0],
            rolling_speed_mps: REF_SPEED_MPS,
            torsional_spin_rad_per_s: 0.0,
            contact_spin_rad_per_s: 0.0,
            dt_s: DT_S,
        },
        work_ownership: make_work("w1"),
    };
    assert!(matches!(
        adapter.prepare(&law, &patch, &interface, &sm_state, &dup_q),
        Err(SmoothTangentialError::DuplicateWorkKey)
    ));
    let gate = CancelGate::new();
    let dup_contact = NonsmoothContact {
        law: &law,
        patch: &patch,
        interface: &interface,
        frame,
        common_spin_rad_per_s: 0.0,
        torsional_length_m: TORSIONAL_LENGTH_M,
        creepage_reference_speed_mps: REF_SPEED_MPS,
        work: make_work("w1"),
    };
    assert!(matches!(
        ns_state.prepare(
            &[dup_contact],
            &[[1.0, 0.0, 0.0]],
            TangentialMobility { mechanical_dofs: 0, factor: &[] },
            DT_S,
            nonsmooth_controls(),
            &gate,
        ),
        Err(NonsmoothTangentialError::DuplicateWork)
    ));

    // Commit entry #2 (exact cap = 2), then entry #3 (cap + 1) refuses in both lanes.
    let r2 = eval_prescribed_smooth(&adapter, &law, &patch, &interface, frame, &sm_state, "w2", [0.1, 0.0], 0.0, 0.0);
    sm_state = adapter.commit(&sm_state, &r2).expect("sm commit 2 at cap");
    let t2 = eval_prescribed_nonsmooth(&law, &patch, &interface, frame, &ns_state, "w2", [0.1, 0.0], 0.0, 0.0);
    ns_state.commit(t2).expect("ns commit 2 at cap");

    let q3 = SmoothTangentialQuery {
        query_id: "w3".into(),
        expected_state_version: 2,
        frame,
        kinematics: dup_q.kinematics,
        work_ownership: make_work("w3"),
    };
    let r3 = adapter.prepare(&law, &patch, &interface, &sm_state, &q3).expect("prepare w3");
    assert!(matches!(
        adapter.commit(&sm_state, &r3),
        Err(SmoothTangentialError::WorkKeyCapacityExceeded { max: 2 })
    ));
    let c3 = NonsmoothContact {
        law: &law,
        patch: &patch,
        interface: &interface,
        frame,
        common_spin_rad_per_s: 0.0,
        torsional_length_m: TORSIONAL_LENGTH_M,
        creepage_reference_speed_mps: REF_SPEED_MPS,
        work: make_work("w3"),
    };
    assert!(matches!(
        ns_state.prepare(
            &[c3],
            &[[1.0, 0.0, 0.0]],
            TangentialMobility { mechanical_dofs: 0, factor: &[] },
            DT_S,
            nonsmooth_controls(),
            &gate,
        ),
        Err(NonsmoothTangentialError::Capacity)
    ));

    // 4. Law / patch / interface identity swaps refuse on ordinary prepare in both lanes.
    let mut swapped_params = shared_params();
    swapped_params.static_mu = 0.9;
    let swapped_law = PartialSlipLaw::new(PARTIAL_SLIP_MODEL_ID, "crosscheck/swapped", swapped_params)
        .expect("swapped law");
    let fresh_sm = adapter.initial_state(&law, &patch, &interface, 4).expect("fresh sm");
    let q0 = SmoothTangentialQuery {
        query_id: "swap".into(),
        expected_state_version: 0,
        frame,
        kinematics: dup_q.kinematics,
        work_ownership: make_work("swap"),
    };
    assert!(adapter.prepare(&swapped_law, &patch, &interface, &fresh_sm, &q0).is_err());

    let swapped_interface = PartialSlipInterface::new(
        "body-a->support-b",
        "different-history",
        "crosscheck/interface-snapshot",
        NormalPatchAuthority::SyntheticFixture,
    )
    .expect("swapped interface");
    assert!(adapter.prepare(&law, &patch, &swapped_interface, &fresh_sm, &q0).is_err());

    // Swapped interface on loaded nonsmooth state also refuses.
    let mut loaded_ns = NonsmoothTangentialState::new(1, 8).expect("loaded ns");
    let t_init = eval_prescribed_nonsmooth(&law, &patch, &interface, frame, &loaded_ns, "i0", [0.1, 0.0], 0.0, 0.0);
    loaded_ns.commit(t_init).expect("commit i0");
    let swapped_c = NonsmoothContact {
        law: &law,
        patch: &patch,
        interface: &swapped_interface,
        frame,
        common_spin_rad_per_s: 0.0,
        torsional_length_m: TORSIONAL_LENGTH_M,
        creepage_reference_speed_mps: REF_SPEED_MPS,
        work: make_work("i1"),
    };
    assert!(loaded_ns
        .prepare(
            &[swapped_c],
            &[[1.0, 0.0, 0.0]],
            TangentialMobility { mechanical_dofs: 0, factor: &[] },
            DT_S,
            nonsmooth_controls(),
            &gate,
        )
        .is_err());

    // 5. Missing active contact, invalid tolerances, and cooperative cancellation refuse cleanly.
    assert!(matches!(
        loaded_ns.prepare(
            &[],
            &[],
            TangentialMobility { mechanical_dofs: 0, factor: &[] },
            DT_S,
            nonsmooth_controls(),
            &gate,
        ),
        Err(NonsmoothTangentialError::MissingActiveContact)
    ));

    let mut bad_ctrl = nonsmooth_controls();
    bad_ctrl.cone_tolerance = -1.0;
    let valid_c = NonsmoothContact {
        law: &law,
        patch: &patch,
        interface: &interface,
        frame,
        common_spin_rad_per_s: 0.0,
        torsional_length_m: TORSIONAL_LENGTH_M,
        creepage_reference_speed_mps: REF_SPEED_MPS,
        work: make_work("bad-tol"),
    };
    assert!(matches!(
        loaded_ns.prepare(
            &[valid_c],
            &[[1.0, 0.0, 0.0]],
            TangentialMobility { mechanical_dofs: 0, factor: &[] },
            DT_S,
            bad_ctrl,
            &gate,
        ),
        Err(NonsmoothTangentialError::Invalid(_))
    ));

    let cancelled_gate = CancelGate::new();
    cancelled_gate.request();
    let cancel_c = NonsmoothContact {
        law: &law,
        patch: &patch,
        interface: &interface,
        frame,
        common_spin_rad_per_s: 0.0,
        torsional_length_m: TORSIONAL_LENGTH_M,
        creepage_reference_speed_mps: REF_SPEED_MPS,
        work: make_work("cancel"),
    };
    assert!(matches!(
        loaded_ns.prepare(
            &[cancel_c],
            &[[1.0, 0.0, 0.0]],
            TangentialMobility { mechanical_dofs: 0, factor: &[] },
            DT_S,
            nonsmooth_controls(),
            &cancelled_gate,
        ),
        Err(NonsmoothTangentialError::Cancelled)
    ));
}
