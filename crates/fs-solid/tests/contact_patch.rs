//! Resolved local solid-contact escalation, refinement, overlap discrepancy,
//! and anti-double-indentation ownership tests (bead `frankensim-b8bxd.5.3`).

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_contact::normal_patch::{
    ApplicabilityInput, ApplicabilityLimits, InputUncertainty, IntegrationLane,
    NormalPatchEmbedIdentity, NormalPatchEmbedRequest, NormalPatchEmbedState, NormalPatchGeometry,
    NormalPatchIdentity, NormalPatchKinematics, NormalPatchLaw, NormalPatchReceipt,
    NormalPatchRequest,
};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_solid::Formulation;
use fs_solid::contact_patch::{
    CONTACT_PATCH_LINE_UNITS, CONTACT_PATCH_SCHEMA_ID, ContactPatchError, EscalationDecision,
    EscalationTrigger, IndentationOwner, IndentationOwnershipLedger, OverlapDiscrepancy,
    PatchLoadProfile, ResolvedConstitutiveRung, ResolvedContactPatchRequest, ResolvedDomain,
    ResolvedPatchAuthority, ResolvedPatchBudget, ResolvedPatchIdentity, SubstrateSupport,
    evaluate_escalation, resolve_contact_patch, resolve_contact_patch_refined,
};
use fs_tribo::{InputAuthority, InterfaceMedium, InterfaceSystemRef};

fn with_cx<R>(cancelled: bool, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new();
    if cancelled {
        gate.request();
    }
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 19,
                kernel_id: 53,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        f(&cx)
    })
}

fn identity(region: &str, interval: &str) -> ResolvedPatchIdentity {
    ResolvedPatchIdentity {
        model_id: "fs-solid/contact-patch-v1".into(),
        source_id: "fixture/solid-patch-card-v1".into(),
        interface_system_id: "test/cylinder->substrate".into(),
        history_id: "test/run-history-01".into(),
        material_region_id: region.into(),
        interval_id: interval.into(),
    }
}

fn cylinder_law_request(
    effective_radius_m: f64,
    reduced_modulus_pa: f64,
    indentation_m: f64,
    layer_thickness_m: f64,
    yield_strength_pa: f64,
) -> NormalPatchRequest {
    NormalPatchRequest {
        identity: NormalPatchIdentity {
            model_id: "test/hertz-cylinder-v1".into(),
            source_id: "fixture/solid-patch-card-v1".into(),
            state_id: "state-01".into(),
        },
        interface: InterfaceSystemRef::new(
            "test/cylinder->substrate",
            "test/run-history-01",
            "fixture/interface-card",
            InputAuthority::SyntheticFixture,
            InterfaceMedium::Dry,
        )
        .expect("interface"),
        law: NormalPatchLaw::HertzCylinderPlane {
            effective_radius_m,
            reduced_modulus_pa,
        },
        geometry: NormalPatchGeometry::CylinderPlane,
        indentation_m,
        indentation_rate_m_per_s: 0.0,
        step_s: 1.0e-3,
        line_load_n_per_m: 100.0,
        applicability: ApplicabilityInput {
            half_space_depth_m: 0.25,
            layer_thickness_m,
            yield_strength_pa,
            characteristic_rate_m_per_s: 1.0,
            temperature_k: 293.15,
            adhesion_energy_j_per_m2: 0.0,
        },
        limits: ApplicabilityLimits {
            max_patch_to_radius: 0.2,
            max_strain: 0.05,
            max_patch_to_depth: 0.1,
            max_patch_to_layer: 0.1,
            max_pressure_to_yield: 0.5,
            max_rate_ratio: 0.1,
            min_temperature_k: 250.0,
            max_temperature_k: 350.0,
        },
        uncertainty: InputUncertainty {
            radius_relative: 0.01,
            modulus_relative: 0.02,
            load_relative: 0.01,
        },
    }
}

/// Exact closed-form 1-D confined plane-strain patch benchmark:
/// sigma_yy = -p, sigma_xx = sigma_zz = -nu/(1-nu) p,
/// delta = p H / M_c, R = 2 W p, U = W H p^2 / M_c,
/// sigma_vm = p (1 - 2 nu) / (1 - nu).
#[test]
fn manufactured_uniform_plane_strain_patch_matches_closed_form() {
    let youngs_pa = 200.0e9;
    let poisson = 0.3;
    let yield_strength_pa = 400.0e6;
    let pressure_pa = 100.0e6;
    let half_width_m = 0.01;
    let depth_m = 0.02;

    let constrained_modulus =
        youngs_pa * (1.0 - poisson) / ((1.0 + poisson) * (1.0 - 2.0 * poisson));
    let expected_indent = pressure_pa * depth_m / constrained_modulus;
    let expected_load = 2.0 * half_width_m * pressure_pa;
    let expected_energy = half_width_m * depth_m * pressure_pa * pressure_pa / constrained_modulus;
    let expected_vm = pressure_pa * (1.0 - 2.0 * poisson) / (1.0 - poisson);

    let req = ResolvedContactPatchRequest {
        identity: identity("region-strip", "step-1"),
        load: PatchLoadProfile::UniformPressure {
            pressure_pa,
            patch_half_width_m: half_width_m,
        },
        domain: ResolvedDomain {
            half_width_m,
            depth_m,
            nx_patch: 4,
            nx_far: 0,
            ny: 4,
            min_width_to_patch: 1.0,
            min_depth_to_patch: 1.0,
            support: SubstrateSupport::ConfinedRoller,
        },
        constitutive: ResolvedConstitutiveRung::LinearElastic {
            youngs_pa,
            poisson,
            yield_strength_pa,
            formulation: Formulation::BBar,
            refuse_unmodeled_yield: true,
        },
        budget: ResolvedPatchBudget::default(),
    };

    let receipt = with_cx(false, |cx| resolve_contact_patch(&req, cx)).expect("manufactured solve");
    assert_eq!(receipt.schema_id, CONTACT_PATCH_SCHEMA_ID);
    assert_eq!(receipt.units, CONTACT_PATCH_LINE_UNITS);
    assert_eq!(receipt.authority, ResolvedPatchAuthority::NumericalOnly);
    assert!(!receipt.no_claims.is_empty());

    assert!((receipt.applied_line_load_n_per_m - expected_load).abs() < 1e-10 * expected_load);
    assert!((receipt.support_reaction_n_per_m - expected_load).abs() < 1e-10 * expected_load);
    assert!(receipt.reaction_balance_error_n_per_m < 1e-10 * expected_load);
    assert!((receipt.peak_indentation_m - expected_indent).abs() < 1e-11 * expected_indent);
    assert!(
        (receipt.work_equivalent_indentation_m - expected_indent).abs() < 1e-11 * expected_indent
    );
    assert!((receipt.reversible_storage_j_per_m - expected_energy).abs() < 1e-11 * expected_energy);
    assert!(
        (0.5 * receipt.external_work_j_per_m - expected_energy).abs() < 1e-11 * expected_energy
    );
    assert!(receipt.energy_balance_residual_j_per_m < 1e-11 * expected_energy);
    assert_eq!(receipt.irreversible_work_j_per_m, 0.0);
    assert!((receipt.peak_von_mises_pa - expected_vm).abs() < 1e-10 * expected_vm);
    assert!(!receipt.yield_onset_detected);

    // Determinism check: identical inputs produce bitwise identical request & receipt hashes.
    let replay = with_cx(false, |cx| resolve_contact_patch(&req, cx)).expect("replay");
    assert_eq!(receipt, replay);
}

/// Reduced Hertz cylinder-plane receipt binds into resolved continuum FEM,
/// converges under 2x spatial refinement with closed reaction & energy balance,
/// and emits a typed overlap discrepancy (rejecting mismatched schemas).
#[test]
fn hertz_patch_refinement_equilibrium_energy_and_reduced_overlap() {
    let youngs_pa = 200.0e9;
    let poisson = 0.3;
    // Plane-strain elastic half-space effective modulus E* = E / (1 - nu^2) for a rigid cylinder.
    let e_star = youngs_pa / (1.0 - poisson * poisson);
    let law_req = cylinder_law_request(0.05, e_star, 5.0e-6, 0.25, 2.0e9);

    let EscalationDecision::ReducedAdmitted {
        receipt: NormalPatchReceipt::Line(reduced_line),
    } = evaluate_escalation(&law_req)
    else {
        panic!("expected admitted reduced line receipt in overlap regime");
    };

    let load = PatchLoadProfile::from_line_receipt(&reduced_line).expect("profile from line");
    let a = load.patch_half_width_m();
    let req = ResolvedContactPatchRequest {
        identity: identity("region-hertz", "step-overlap"),
        load,
        domain: ResolvedDomain {
            half_width_m: 12.0 * a,
            depth_m: 12.0 * a,
            nx_patch: 6,
            nx_far: 8,
            ny: 10,
            min_width_to_patch: 8.0,
            min_depth_to_patch: 8.0,
            support: SubstrateSupport::BondedRigid,
        },
        constitutive: ResolvedConstitutiveRung::LinearElastic {
            youngs_pa,
            poisson,
            yield_strength_pa: 2.0e9,
            formulation: Formulation::BBar,
            refuse_unmodeled_yield: true,
        },
        budget: ResolvedPatchBudget::default(),
    };

    let refined =
        with_cx(false, |cx| resolve_contact_patch_refined(&req, cx)).expect("refined solve");
    assert_eq!(refined.fine.mesh_stats.elements, 4 * refined.coarse.mesh_stats.elements);

    // Exact equilibrium & Clapeyron energy closure on both coarse and fine meshes.
    for r in [&refined.coarse, &refined.fine] {
        assert!(r.reaction_balance_error_n_per_m <= 1e-8 * r.discrete_applied_load_n_per_m);
        assert!(r.energy_balance_residual_j_per_m <= 1e-8 * r.reversible_storage_j_per_m);
        assert!(r.peak_indentation_m > 0.0);
        // 2-D plane-strain displacement decays logarithmically (Flamant); far edge stays bounded.
        assert!(
            r.truncation.far_edge_displacement_ratio < 0.35,
            "far-edge displacement ratio too large: {:.4}",
            r.truncation.far_edge_displacement_ratio
        );
    }

    // Widening the domain strictly reduces far-edge displacement leakage.
    let mut wider_req = req.clone();
    wider_req.domain.half_width_m = 24.0 * a;
    let wider = with_cx(false, |cx| resolve_contact_patch(&wider_req, cx)).expect("wider solve");
    assert!(
        wider.truncation.far_edge_displacement_ratio
            < refined.coarse.truncation.far_edge_displacement_ratio,
        "widening domain must reduce far-edge ratio: wider={:.4} vs narrow={:.4}",
        wider.truncation.far_edge_displacement_ratio,
        refined.coarse.truncation.far_edge_displacement_ratio
    );

    // Discrete semi-elliptic load integral improves toward analytic (pi/2) p_0 a on the fine mesh.
    let coarse_load_err = (refined.coarse.discrete_applied_load_n_per_m
        - refined.coarse.applied_line_load_n_per_m)
        .abs();
    let fine_load_err = (refined.fine.discrete_applied_load_n_per_m
        - refined.fine.applied_line_load_n_per_m)
        .abs();
    assert!(
        fine_load_err < coarse_load_err,
        "2x refinement should tighten semi-elliptic load quadrature: coarse={coarse_load_err:.3e}, fine={fine_load_err:.3e}"
    );

    // Overlap discrepancy closes cleanly and refuses mismatched lineages.
    let overlap = OverlapDiscrepancy::compare(&reduced_line, &refined.fine).expect("overlap");
    assert_eq!(overlap.authority, ResolvedPatchAuthority::NumericalOnly);
    assert!(overlap.load_relative_discrepancy < 0.01);
    assert!(overlap.peak_indentation_relative_discrepancy.is_finite());
    assert!(overlap.reversible_storage_relative_discrepancy.is_finite());

    // Hostile schema mismatch: altered interface_system_id or point receipt must refuse.
    let mut bad_resolved = refined.fine.clone();
    bad_resolved.identity.interface_system_id = "other/interface".into();
    assert!(matches!(
        OverlapDiscrepancy::compare(&reduced_line, &bad_resolved),
        Err(ContactPatchError::SchemaIncompatible { .. })
    ));

    let mut point_req = law_req.clone();
    point_req.indentation_m = 1.0e-6;
    point_req.law = NormalPatchLaw::HertzSpherePlane {
        effective_radius_m: 0.05,
        reduced_modulus_pa: e_star,
    };
    point_req.geometry = NormalPatchGeometry::SpherePlane;
    let point_receipt = point_req.evaluate_displacement_controlled().expect("point");
    assert!(matches!(
        PatchLoadProfile::from_normal_patch_receipt(&point_receipt),
        Err(ContactPatchError::SchemaIncompatible { .. })
    ));
}

/// Thin bonded layer violates reduced half-space applicability (`ThinLayer` trigger);
/// resolved continuum FEM captures the physical stiffening compared to a deep substrate.
#[test]
fn thin_layer_triggers_escalation_and_resolved_solid_captures_stiffening() {
    let youngs_pa = 50.0e9;
    let poisson = 0.3;
    let e_star = youngs_pa / (1.0 - poisson * poisson);
    // Thin coating (layer_thickness_m = 5e-4 m) invalidates half-space Hertz law.
    let thin_law_req = cylinder_law_request(0.05, e_star, 5.0e-6, 5.0e-4, 2.0e9);
    let decision = evaluate_escalation(&thin_law_req);
    assert!(
        matches!(
            decision,
            EscalationDecision::EscalateToResolvedSolid {
                trigger: EscalationTrigger::ThinLayer { .. }
            }
        ),
        "expected ThinLayer escalation trigger, got {decision:?}"
    );

    let a = 5.0e-4;
    let profile = PatchLoadProfile::HertzEllipticPressure {
        peak_pressure_pa: 20.0e6,
        patch_half_width_m: a,
    };
    let make_req = |depth_m: f64, region: &str| ResolvedContactPatchRequest {
        identity: identity(region, "step-layer"),
        load: profile,
        domain: ResolvedDomain {
            half_width_m: 8.0 * a,
            depth_m,
            nx_patch: 8,
            nx_far: 8,
            ny: 8,
            min_width_to_patch: 4.0,
            min_depth_to_patch: 0.5,
            support: SubstrateSupport::BondedRigid,
        },
        constitutive: ResolvedConstitutiveRung::LinearElastic {
            youngs_pa,
            poisson,
            yield_strength_pa: 2.0e9,
            formulation: Formulation::BBar,
            refuse_unmodeled_yield: true,
        },
        budget: ResolvedPatchBudget::default(),
    };

    let thin = with_cx(false, |cx| resolve_contact_patch(&make_req(1.0 * a, "thin-layer"), cx))
        .expect("thin layer solve");
    let thick = with_cx(false, |cx| resolve_contact_patch(&make_req(10.0 * a, "thick-base"), cx))
        .expect("thick substrate solve");

    // Rigidly bonded thin layer is physically stiffer: strictly smaller peak indentation & storage.
    assert!(
        thin.peak_indentation_m < 0.75 * thick.peak_indentation_m,
        "thin bonded layer should be stiffer: thin={:.3e} vs thick={:.3e}",
        thin.peak_indentation_m,
        thick.peak_indentation_m
    );
    assert!(thin.reversible_storage_j_per_m < thick.reversible_storage_j_per_m);
}

/// Yield onset triggers escalation from reduced law, refuses unmodeled elastic publication
/// when requested, and solves with real J2 plane-strain plasticity preserving force & work balance.
#[test]
fn yield_onset_refusal_and_j2_elastoplastic_escalation() {
    let youngs_pa = 200.0e9;
    let poisson = 0.3;
    let e_star = youngs_pa / (1.0 - poisson * poisson);
    let yield_strength_pa = 100.0e6;

    // 1. Reduced Hertz request exceeding max_pressure_to_yield routes to YieldOnset escalation.
    let high_pressure_req = cylinder_law_request(0.05, e_star, 5.0e-5, 0.5, yield_strength_pa);
    assert!(matches!(
        evaluate_escalation(&high_pressure_req),
        EscalationDecision::EscalateToResolvedSolid {
            trigger: EscalationTrigger::YieldOnset { .. }
        }
    ));

    // 2. Confined plane-strain strip loaded past exact yield onset p_yield = sigma_y (1-nu)/(1-2nu).
    // With nu = 0.3 and sigma_y = 100 MPa, p_yield = 175 MPa. Load to p = 240 MPa.
    let pressure_pa = 240.0e6;
    let domain = ResolvedDomain {
        half_width_m: 0.01,
        depth_m: 0.02,
        nx_patch: 2,
        nx_far: 0,
        ny: 2,
        min_width_to_patch: 1.0,
        min_depth_to_patch: 1.0,
        support: SubstrateSupport::ConfinedRoller,
    };
    let load = PatchLoadProfile::UniformPressure {
        pressure_pa,
        patch_half_width_m: 0.01,
    };

    let elastic_refuse_req = ResolvedContactPatchRequest {
        identity: identity("region-yield", "step-1"),
        load,
        domain,
        constitutive: ResolvedConstitutiveRung::LinearElastic {
            youngs_pa,
            poisson,
            yield_strength_pa,
            formulation: Formulation::BBar,
            refuse_unmodeled_yield: true,
        },
        budget: ResolvedPatchBudget::default(),
    };
    let elastic_err = with_cx(false, |cx| resolve_contact_patch(&elastic_refuse_req, cx))
        .expect_err("elastic rung must refuse when von Mises exceeds yield");
    assert!(matches!(
        elastic_err,
        ContactPatchError::YieldRequiresPlasticRung { .. }
    ));

    // Also compute elastic baseline (monitoring only) to prove plastic softening increases indentation.
    let mut elastic_monitor_req = elastic_refuse_req.clone();
    elastic_monitor_req.constitutive = ResolvedConstitutiveRung::LinearElastic {
        youngs_pa,
        poisson,
        yield_strength_pa,
        formulation: Formulation::BBar,
        refuse_unmodeled_yield: false,
    };
    let elastic_baseline =
        with_cx(false, |cx| resolve_contact_patch(&elastic_monitor_req, cx)).expect("elastic");
    assert!(elastic_baseline.yield_onset_detected);
    assert!(elastic_baseline.yield_ratio > 1.3);

    // 3. Escalate to J2 elastoplastic continuum rung.
    let plastic_req = ResolvedContactPatchRequest {
        identity: identity("region-yield", "step-1"),
        load,
        domain,
        constitutive: ResolvedConstitutiveRung::J2Elastoplastic {
            youngs_pa,
            poisson,
            yield_strength_pa,
            isotropic_hardening_pa: 20.0e9,
            kinematic_hardening_pa: 0.0,
            formulation: Formulation::BBar,
            load_steps: 8,
            strain_limit: 0.05,
            rotation_limit_rad: 0.02,
        },
        budget: ResolvedPatchBudget::default(),
    };
    let plastic = with_cx(false, |cx| resolve_contact_patch(&plastic_req, cx))
        .expect("J2 elastoplastic escalation");

    assert!(plastic.yield_onset_detected);
    assert!(plastic.yielding_quadrature_points > 0);
    assert!(plastic.max_equivalent_plastic_strain > 0.0);
    assert!(
        plastic.peak_indentation_m > elastic_baseline.peak_indentation_m,
        "plasticity must soften compliance: plastic={:.4e} vs elastic={:.4e}",
        plastic.peak_indentation_m,
        elastic_baseline.peak_indentation_m
    );
    assert!(plastic.irreversible_work_j_per_m > 0.0);
    assert!(plastic.numerical_dissipation_j_per_m >= 0.0);
    assert!(plastic.reaction_balance_error_n_per_m <= 1e-7 * plastic.discrete_applied_load_n_per_m);
    assert!(
        plastic.energy_balance_residual_j_per_m <= 1e-7 * plastic.external_work_j_per_m,
        "plastic work ledger must close: residual={:.3e}, work={:.3e}",
        plastic.energy_balance_residual_j_per_m,
        plastic.external_work_j_per_m
    );
}

/// Hostile analytic-plus-resolved double indentation is refused by
/// `IndentationOwnershipLedger`; valid de-embedding closes against the resolved
/// total without double counting, and checkpoints replay bitwise identically.
#[test]
fn hostile_double_indentation_de_embedding_and_ledger_checkpoint() {
    let youngs_pa = 200.0e9;
    let poisson = 0.3;
    let e_star = youngs_pa / (1.0 - poisson * poisson);
    let law_req = cylinder_law_request(0.05, e_star, 5.0e-6, 0.25, 2.0e9);

    let embed_state = NormalPatchEmbedState::new(0.0, 0.01).expect("embed state");
    let embed_req = NormalPatchEmbedRequest {
        identity: NormalPatchEmbedIdentity {
            solver_id: "test/solver-v1".into(),
            contact_id: "test/contact-line-1".into(),
            feature_id: "test/cyl-patch".into(),
            sample_id: "sample-1".into(),
        },
        lane: IntegrationLane::SmoothFixed,
        converged: true,
        kinematics: NormalPatchKinematics {
            declared_gap_m: -5.0e-6,
            approach_m: 5.0e-6,
            approach_rate_m_per_s: 0.0,
            time_s: 1.0e-3,
            step_s: 1.0e-3,
            iteration: 1,
            normal: [0.0, 0.0, 1.0],
            moment_arm_m: [0.0, 0.0, 0.0],
        },
        law_request: law_req,
    };
    let transition = embed_req.evaluate(&embed_state).expect("embed transition");
    let NormalPatchReceipt::Line(ref line_receipt) = transition.receipt else {
        panic!("expected line receipt");
    };

    let load = PatchLoadProfile::from_line_receipt(line_receipt).expect("load");
    let a = load.patch_half_width_m();
    let solid_req = ResolvedContactPatchRequest {
        identity: identity("region-A", "interval-1"),
        load,
        domain: ResolvedDomain {
            half_width_m: 10.0 * a,
            depth_m: 10.0 * a,
            nx_patch: 4,
            nx_far: 6,
            ny: 6,
            min_width_to_patch: 6.0,
            min_depth_to_patch: 6.0,
            support: SubstrateSupport::BondedRigid,
        },
        constitutive: ResolvedConstitutiveRung::LinearElastic {
            youngs_pa,
            poisson,
            yield_strength_pa: 2.0e9,
            formulation: Formulation::BBar,
            refuse_unmodeled_yield: true,
        },
        budget: ResolvedPatchBudget::default(),
    };
    let resolved = with_cx(false, |cx| resolve_contact_patch(&solid_req, cx)).expect("resolved");

    // 1. Reduced-first then resolved on the same (region, interval) -> refused atomically!
    let mut ledger = IndentationOwnershipLedger::new(2).expect("ledger");
    ledger
        .admit_reduced("region-A", "interval-1", &transition)
        .expect("admit reduced");
    let snapshot_before = ledger.clone();
    let dup = ledger.admit_resolved(&resolved);
    assert!(matches!(
        dup,
        Err(ContactPatchError::DuplicateIndentationOwnership {
            existing_owner: IndentationOwner::ReducedAnalytic,
            attempted_owner: IndentationOwner::ResolvedLocalSolid,
            ..
        })
    ));
    assert_eq!(ledger, snapshot_before, "refusal must not mutate ledger");

    // 2. Hostile double-counting de-embedding: passing `resolved` as the correction
    // would sum `reduced + resolved` (double indentation!) and MUST refuse.
    let mut deembed_ledger = IndentationOwnershipLedger::new(2).expect("deembed ledger");
    let hostile = deembed_ledger.admit_de_embedded(
        &transition,
        &resolved,
        resolved.work_equivalent_indentation_m,
        resolved.reversible_storage_j_per_m,
        1.0e-12,
    );
    assert!(matches!(
        hostile,
        Err(ContactPatchError::DoubleIndentationViolation { .. })
    ));
    assert!(deembed_ledger.is_empty());

    // 3. Valid de-embedding: correction = resolved - reduced closes once with zero double counting.
    let corr_indent = resolved.work_equivalent_indentation_m - line_receipt.approach_m;
    let corr_storage = resolved.reversible_storage_j_per_m - line_receipt.reversible_energy_j_per_m;
    let rec = deembed_ledger
        .admit_de_embedded(&transition, &resolved, corr_indent, corr_storage, 1.0e-12)
        .expect("valid de-embedding");
    assert_eq!(rec.owner, IndentationOwner::DeEmbeddedReducedPlusCorrection);
    assert!((rec.indentation_m - resolved.work_equivalent_indentation_m).abs() < 1e-15);
    assert!((rec.reversible_storage_j_per_m - resolved.reversible_storage_j_per_m).abs() < 1e-15);

    // 4. Checkpoint / restore round-trip and capacity boundary n vs n+1.
    let ckpt = deembed_ledger.checkpoint();
    let mut restored = IndentationOwnershipLedger::restore(&ckpt).expect("restore");
    assert_eq!(restored, deembed_ledger);
    assert_eq!(restored.checkpoint().checkpoint_id, ckpt.checkpoint_id);

    // Admit entry #2 (exact cap = 2), then entry #3 (cap + 1) must refuse cleanly.
    restored
        .admit_reduced("region-B", "interval-1", &transition)
        .expect("entry 2 at cap");
    assert_eq!(restored.len(), 2);
    let over_cap = restored.admit_reduced("region-C", "interval-1", &transition);
    assert!(matches!(
        over_cap,
        Err(ContactPatchError::BudgetExceeded {
            quantity: "ownership_records",
            required: 3,
            maximum: 2
        })
    ));
    assert_eq!(restored.len(), 2);
}

/// Truncated domains, unavailable capabilities, budget boundaries, blank identities,
/// and cooperative cancellation all refuse cleanly without partial authority.
#[test]
fn truncation_unavailable_capability_budget_and_cancellation_refuse() {
    // 1. Reduced-law refusals for adhesion, rate, and toroidal geometry map to UnavailableCapability.
    let mut adhesive_req = cylinder_law_request(0.05, 200.0e9, 5.0e-6, 0.25, 2.0e9);
    adhesive_req.applicability.adhesion_energy_j_per_m2 = 0.5;
    assert!(matches!(
        evaluate_escalation(&adhesive_req),
        EscalationDecision::UnavailableCapability { .. }
    ));

    let mut fast_rate_req = cylinder_law_request(0.05, 200.0e9, 5.0e-6, 0.25, 2.0e9);
    fast_rate_req.indentation_rate_m_per_s = 0.5;
    assert!(matches!(
        evaluate_escalation(&fast_rate_req),
        EscalationDecision::UnavailableCapability { .. }
    ));

    let base_req = ResolvedContactPatchRequest {
        identity: identity("region-err", "step-1"),
        load: PatchLoadProfile::UniformPressure {
            pressure_pa: 10.0e6,
            patch_half_width_m: 0.01,
        },
        domain: ResolvedDomain {
            half_width_m: 0.01,
            depth_m: 0.02,
            nx_patch: 2,
            nx_far: 0,
            ny: 2,
            min_width_to_patch: 1.0,
            min_depth_to_patch: 1.0,
            support: SubstrateSupport::ConfinedRoller,
        },
        constitutive: ResolvedConstitutiveRung::LinearElastic {
            youngs_pa: 200.0e9,
            poisson: 0.3,
            yield_strength_pa: 400.0e6,
            formulation: Formulation::BBar,
            refuse_unmodeled_yield: true,
        },
        budget: ResolvedPatchBudget {
            max_nodes: 9,
            max_elements: 4,
            max_dofs: 18,
            max_load_steps: 4,
        },
    };

    // Exact budget boundary: 2x2 quads -> 9 nodes, 4 elements, 18 dofs -> ADMITTED.
    with_cx(false, |cx| resolve_contact_patch(&base_req, cx)).expect("exact cap admitted");

    // Cap + 1: 3x2 quads -> 12 nodes, 6 elements -> BudgetExceeded before allocation.
    let mut over_budget = base_req.clone();
    over_budget.domain.nx_patch = 3;
    assert!(matches!(
        with_cx(false, |cx| resolve_contact_patch(&over_budget, cx)),
        Err(ContactPatchError::BudgetExceeded { .. })
    ));

    // Domain truncation: half_width < min_width_to_patch * a -> DomainTruncated.
    let mut truncated = base_req.clone();
    truncated.domain.min_width_to_patch = 4.0;
    assert!(matches!(
        with_cx(false, |cx| resolve_contact_patch(&truncated, cx)),
        Err(ContactPatchError::DomainTruncated {
            dimension: "half_width_m",
            ..
        })
    ));

    // Explicit unavailable constitutive capability refuses without fallback.
    let mut unavail = base_req.clone();
    unavail.constitutive = ResolvedConstitutiveRung::UnavailableCapability {
        capability: "rate-dependent-thermoviscoplastic-adhesion".into(),
    };
    assert!(matches!(
        with_cx(false, |cx| resolve_contact_patch(&unavail, cx)),
        Err(ContactPatchError::UnavailableCapability { .. })
    ));

    // Blank identity field refuses cleanly.
    let mut blank_id = base_req.clone();
    blank_id.identity.material_region_id = "   ".into();
    assert!(matches!(
        with_cx(false, |cx| resolve_contact_patch(&blank_id, cx)),
        Err(ContactPatchError::InvalidIdentity {
            field: "material_region_id"
        })
    ));

    // Pre-cancelled context refuses immediately with ContactPatchError::Cancelled.
    assert!(matches!(
        with_cx(true, |cx| resolve_contact_patch(&base_req, cx)),
        Err(ContactPatchError::Cancelled)
    ));
}
