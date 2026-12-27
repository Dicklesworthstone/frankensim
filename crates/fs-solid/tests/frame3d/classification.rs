//! What a singular, soft or indefinite stiffness is said to mean.

use super::*;
use fs_solid::frame3d::{
    ConstraintDefectKind, DofRef, LagrangeConstraints, LinearClassification, LinearOperator,
    MechanismKind, classify_linear,
};
use fs_sparse::{Coo, Csr};

fn matrix(n: usize, m: usize, entries: &[(usize, usize, f64)]) -> Csr {
    let mut coo = Coo::new(n, m);
    for &(i, j, v) in entries {
        coo.push(i, j, v);
    }
    coo.assemble()
}

fn classify(
    k: &Csr,
    constraints: Option<(&Csr, &[f64])>,
    policy: &ClassificationPolicy,
) -> LinearClassification {
    let rotational = vec![false; k.nrows()];
    classify_linear(
        &LinearOperator {
            stiffness: k,
            constraints: constraints.map(|(rows, rhs)| LagrangeConstraints { rows, rhs }),
            rotational: &rotational,
            candidates: &[],
        },
        &DeclaredScales {
            length_m: 1.0,
            force_n: 1.0e-3,
            rotation_rad: 1.0,
        },
        policy,
    )
    .expect("a well-formed operator is classified")
}

/// Planar rectangular frame in the x-z plane whose members are pinned at both
/// ends, with an optional diagonal of relative axial stiffness `brace`.
fn pinned_rectangle(brace: Option<f64>) -> Frame3dModel {
    let in_plane = |i, j| {
        let mut m = Member {
            section_z: [0.0, 1.0, 0.0],
            ..member(i, j)
        };
        m.ends = [FREE_ROTATIONS; 2];
        m
    };
    let mut members = vec![in_plane(0, 1), in_plane(1, 2), in_plane(3, 2)];
    if let Some(ratio) = brace {
        let mut diagonal = in_plane(0, 2);
        // Scale the whole section so that the brace stays a legitimate member.
        for v in [
            &mut diagonal.section.area_m2,
            &mut diagonal.section.iy_m4,
            &mut diagonal.section.iz_m4,
            &mut diagonal.section.torsion_m4,
        ] {
            *v *= ratio;
        }
        members.push(diagonal);
    }
    // Out-of-plane motion and all node rotations are held: only sway is at issue.
    let held = |node: usize, base: bool| Support {
        node,
        fixed: [base, true, base, true, true, true],
    };
    Frame3dModel {
        nodes_m: vec![[0.0; 3], [0.0, 0.0, 3.0], [4.0, 0.0, 3.0], [4.0, 0.0, 0.0]],
        members,
        supports: vec![held(0, true), held(1, false), held(2, false), held(3, true)],
        springs: vec![],
    }
}

fn push() -> LoadCase {
    LoadCase {
        nodal: vec![nodal(1, [1.0e3, 0.0, 0.0])],
        ..LoadCase::default()
    }
}

/// Name the moved DOFs of the only mode of a mechanism.
fn only_mode(model: Frame3dModel, case: &LoadCase) -> (MechanismKind, Vec<DofRef>, f64) {
    let frame = Frame3d::new(model).unwrap();
    let analysis = frame.analyze(&SCALES, &POLICY).unwrap();
    let outcome = analysis.solve(case).unwrap();
    assert!(outcome.solution.is_none(), "a mechanism has no response");
    let TerminationClass::Mechanism { modes } = outcome.class else {
        panic!("expected a mechanism, got {:?}", outcome.class);
    };
    assert_eq!(modes.len(), 1, "{modes:?}");
    let dofs = modes[0].dofs.iter().map(|&i| frame.unknowns()[i]).collect();
    (modes[0].kind, dofs, modes[0].residual)
}

#[test]
fn an_unbraced_pinned_frame_is_a_deformation_mechanism_with_its_sway_dofs() {
    let (kind, dofs, residual) = only_mode(pinned_rectangle(None), &push());
    assert_eq!(kind, MechanismKind::DeformationMechanism);
    assert_eq!(
        dofs,
        vec![
            DofRef::Node { node: 1, dof: 0 },
            DofRef::Node { node: 2, dof: 0 }
        ]
    );
    assert!(residual <= POLICY.null_residual_tol);
    // It is a mechanism of the structure, whether or not this load pushes it.
    let quiet = only_mode(pinned_rectangle(None), &LoadCase::default());
    assert_eq!(quiet.0, MechanismKind::DeformationMechanism);
}

#[test]
fn a_brace_makes_the_same_frame_converge_and_a_weak_one_is_named_soft() {
    let policy = ClassificationPolicy {
        soft_stiffness: 10.0,
        ..POLICY
    };
    let braced = solve_with(pinned_rectangle(Some(1.0)), &push(), &policy);
    assert_eq!(braced.class, TerminationClass::Converged);

    let weak = solve_with(pinned_rectangle(Some(1.0e-4)), &push(), &policy);
    let TerminationClass::NearMechanism {
        mode,
        dofs,
        stiffness,
    } = &weak.class
    else {
        panic!("expected a near mechanism, got {:?}", weak.class);
    };
    // Both upper nodes sway. The brace also pulls on the column under node 2, by
    // (E A_b / 5) 0.8 0.6 of the sway against that column's E A / 3.
    let frame = Frame3d::new(pinned_rectangle(Some(1.0e-4))).unwrap();
    // The largest part of a mode is one declared length.
    let moved: Vec<_> = dofs
        .iter()
        .map(|&i| (frame.unknowns()[i], mode[i].abs() / SCALES.length_m))
        .collect();
    let expected = [
        (DofRef::Node { node: 1, dof: 0 }, 1.0),
        (DofRef::Node { node: 2, dof: 0 }, 1.0),
        (
            DofRef::Node { node: 2, dof: 2 },
            1.0e-4 * 0.8 * 0.6 / 5.0 * 3.0,
        ),
    ];
    assert_eq!(moved.len(), expected.len(), "{moved:?}");
    for ((dof, amplitude), (expected_dof, expected_amplitude)) in moved.iter().zip(expected) {
        assert_eq!(*dof, expected_dof);
        close(*amplitude, expected_amplitude, 1e-3);
    }
    assert!(*stiffness > 0.0 && *stiffness < 10.0);
    // Its results are usable: sway = P / (E A_b cos^2 / L_b), plus stiff-member terms.
    let sway = weak.solution.unwrap().displacements[2][0];
    let expected = 1.0e3 * 5.0 / (E * A * 1.0e-4 * 0.8 * 0.8);
    close(sway, expected, 1e-3);
}

#[test]
fn a_roundoff_brace_is_neither_converged_nor_a_mechanism() {
    for ratio in [1.0e-12, 3.0e-12] {
        let outcome = solve_with(pinned_rectangle(Some(ratio)), &push(), &POLICY);
        assert!(
            matches!(
                outcome.class,
                TerminationClass::IllConditioned { .. } | TerminationClass::NearMechanism { .. }
            ),
            "{:?}",
            outcome.class
        );
        if matches!(outcome.class, TerminationClass::IllConditioned { .. }) {
            assert!(outcome.solution.is_none());
        }
    }
}

#[test]
fn the_class_survives_other_units_and_rotation_scales() {
    // Rescale the assembled operator: the class may not notice.
    for (brace, policy) in [
        (None, POLICY),
        (Some(1.0e-4), POLICY),
        (Some(1.0e-12), POLICY),
    ] {
        let mut model = pinned_rectangle(brace);
        // Give the frame rotational unknowns: one rigid joint at node 1.
        model.members[0].ends[1] = RIGID_END;
        model.supports[1].fixed = [false, true, false, true, false, true];
        let frame = Frame3d::new(model).unwrap();
        let k = frame.stiffness();
        let rotational: Vec<bool> = frame
            .unknowns()
            .iter()
            .take(k.nrows())
            .map(|d| matches!(d, DofRef::Node { dof, .. } if *dof >= 3))
            .collect();
        assert!(rotational.contains(&true));
        let policy = ClassificationPolicy {
            soft_stiffness: 10.0,
            ..policy
        };
        let mut classes = Vec::new();
        for (length, force, turn) in [
            (1.0, 1.0, 1.0),
            (1.0 / 0.3048, 1.0 / 4.448_221_615_260_5, 1.0),
            (1.0, 1.0, 1.0e3),
            (1.0e3, 1.0e-3, 1.0e-3),
        ] {
            let unit = |i: usize| if rotational[i] { turn } else { length };
            let mut coo = Coo::new(k.nrows(), k.ncols());
            for i in 0..k.nrows() {
                let (cols, values) = k.row(i);
                for (&j, v) in cols.iter().zip(values) {
                    coo.push(i, j, v * force * length / (unit(i) * unit(j)));
                }
            }
            let result = classify_linear(
                &LinearOperator {
                    stiffness: &coo.assemble(),
                    constraints: None,
                    rotational: &rotational,
                    candidates: &[],
                },
                &DeclaredScales {
                    length_m: SCALES.length_m * length,
                    force_n: SCALES.force_n * force,
                    rotation_rad: SCALES.rotation_rad * turn,
                },
                &policy,
            )
            .unwrap();
            classes.push(std::mem::discriminant(&result.class));
        }
        assert!(classes.windows(2).all(|w| w[0] == w[1]), "brace {brace:?}");
    }
}

#[test]
fn an_unsupported_frame_is_a_rigid_body() {
    let mut model = beam(4.0, member(0, 1), vec![]);
    let frame = Frame3d::new(model.clone()).unwrap();
    let analysis = frame.analyze(&SCALES, &POLICY).unwrap();
    let TerminationClass::Mechanism { modes } = &analysis.classification.class else {
        panic!("{:?}", analysis.classification.class);
    };
    assert_eq!(modes.len(), 6);
    assert!(modes.iter().all(|m| m.kind == MechanismKind::RigidBody));

    // Free to spin about its own axis only.
    model.supports = vec![
        Support {
            node: 0,
            fixed: [true, true, true, false, false, false],
        },
        Support {
            node: 1,
            fixed: [false, true, true, false, false, false],
        },
    ];
    let (kind, dofs, _) = only_mode(model, &LoadCase::default());
    assert_eq!(kind, MechanismKind::RigidBody);
    assert_eq!(
        dofs,
        vec![
            DofRef::Node { node: 0, dof: 3 },
            DofRef::Node { node: 1, dof: 3 }
        ]
    );
}

#[test]
fn a_node_joined_only_by_pinned_ends_is_an_orphan_coordinate() {
    // Two collinear-free members meet at node 1 with their bending ends released;
    // each still holds torsion, so only the spin about their common normal is loose.
    let mut model = Frame3dModel {
        nodes_m: vec![[0.0; 3], [3.0, 0.0, 0.0], [3.0, 3.0, 0.0]],
        members: vec![member(0, 1), member(1, 2)],
        supports: vec![fixed(0), fixed(2)],
        springs: vec![],
    };
    model.members[0].ends[1] = FREE_ROTATIONS;
    model.members[1].ends[0] = FREE_ROTATIONS;
    let (kind, dofs, _) = only_mode(model.clone(), &LoadCase::default());
    assert_eq!(kind, MechanismKind::OrphanCoordinate);
    assert_eq!(dofs, vec![DofRef::Node { node: 1, dof: 5 }]);

    // In a skew position the loose axis is no global axis, and the kind is the same.
    model.nodes_m[2] = [4.0, 2.0, 1.5];
    let (kind, dofs, _) = only_mode(model, &LoadCase::default());
    assert_eq!(kind, MechanismKind::OrphanCoordinate);
    assert!(
        dofs.iter()
            .all(|d| matches!(d, DofRef::Node { node: 1, dof } if *dof >= 3))
    );
}

#[test]
fn an_unloaded_released_twist_is_eliminated_and_a_torque_on_it_is_a_mechanism() {
    let mut m = member(0, 1);
    m.ends[0][3] = EndDof::Released;
    m.ends[1][3] = EndDof::Released;
    let model = beam(4.0, m, vec![fixed(0), fixed(1)]);
    let transverse = members(vec![uniform(0, [0.0, -2.0e3, 500.0])]);
    let outcome = solve_with(model.clone(), &transverse, &POLICY);
    let released = outcome.solution.expect("bending does not care about twist");
    let receipt = &outcome.condensation[0];
    assert_eq!(receipt.null_directions.len(), 1);
    let twist = &receipt.null_directions[0];
    assert_eq!(twist.motion.len(), 2);
    small(twist.load_work, twist.load_scale, 1e-12);

    // No stiffness was added: the bending response equals the unreleased beam.
    let whole = solve(
        beam(4.0, member(0, 1), vec![fixed(0), fixed(1)]),
        &transverse,
    );
    for (a, b) in released.members[0]
        .end_forces
        .iter()
        .flatten()
        .zip(whole.members[0].end_forces.iter().flatten())
    {
        small(a - b, 8.0e3, 1e-12);
    }

    let torque = members(vec![MemberLoad::Point {
        member: 0,
        axes: LoadAxes::Member,
        at_m: 1.0,
        force_n: [0.0; 3],
        moment_nm: [25.0, 0.0, 0.0],
    }]);
    let frame = Frame3d::new(model).unwrap();
    let outcome = frame
        .analyze(&SCALES, &POLICY)
        .unwrap()
        .solve(&torque)
        .unwrap();
    assert!(outcome.solution.is_none());
    // The shared transformation does not depend on the load.
    assert_eq!(
        outcome.condensation[0].transformation,
        receipt.transformation
    );
    let TerminationClass::Mechanism { modes } = outcome.class else {
        panic!("{:?}", outcome.class);
    };
    let named: Vec<DofRef> = modes[0].dofs.iter().map(|&i| frame.unknowns()[i]).collect();
    assert_eq!(
        named,
        [0, 1].map(|end| DofRef::MemberEnd {
            member: 0,
            end,
            dof: 3
        })
    );
}

#[test]
fn a_member_that_can_swing_carries_its_own_loads_only_where_it_is_held() {
    // Transverse end j released with both rotations: a free lever about end i.
    let mut m = member(0, 1);
    m.ends[0] = FREE_ROTATIONS;
    m.ends[1] = [
        EndDof::Rigid,
        EndDof::Released,
        EndDof::Rigid,
        EndDof::Rigid,
        EndDof::Released,
        EndDof::Released,
    ];
    let model = beam(4.0, m, vec![fixed(0), fixed(1)]);
    let along = members(vec![point(0, 1.0, [700.0, 0.0, -900.0])]);
    assert!(
        solve_with(model.clone(), &along, &POLICY)
            .solution
            .is_some()
    );
    let across = members(vec![point(0, 1.0, [0.0, 700.0, 0.0])]);
    let outcome = solve_with(model.clone(), &across, &POLICY);
    assert!(matches!(outcome.class, TerminationClass::Mechanism { .. }));
    // At the held end the same force does no work on the swing.
    let at_pivot = members(vec![point(0, 0.0, [0.0, 700.0, 0.0])]);
    assert!(solve_with(model, &at_pivot, &POLICY).solution.is_some());
}

#[test]
fn constraint_inertia_is_not_instability() {
    // A positive spring with u = 0: [[1, 1], [1, 0]] has one negative eigenvalue.
    let spring = matrix(1, 1, &[(0, 0, 1.0)]);
    let row = matrix(1, 1, &[(0, 0, 1.0)]);
    let result = classify(&spring, Some((&row, &[0.0])), &POLICY);
    assert_eq!(result.class, TerminationClass::Converged);
    assert_eq!(result.receipt.raw_inertia, Some([1, 1]));
    assert_eq!(result.receipt.expected_constraint_inertia, [1, 1]);
    assert_eq!(result.receipt.formulation, "lagrange_multipliers");

    // A stable chain of springs with two constraints has two negative pivots.
    let chain = matrix(
        3,
        3,
        &[
            (0, 0, 2.0),
            (0, 1, -1.0),
            (1, 0, -1.0),
            (1, 1, 2.0),
            (1, 2, -1.0),
            (2, 1, -1.0),
            (2, 2, 2.0),
        ],
    );
    let two = matrix(2, 3, &[(0, 0, 1.0), (0, 1, -1.0), (1, 2, 1.0)]);
    let result = classify(&chain, Some((&two, &[0.0, 0.1])), &POLICY);
    assert_eq!(result.class, TerminationClass::Converged);
    assert_eq!(result.receipt.raw_inertia, Some([3, 2]));
}

#[test]
fn constraints_can_stabilize_a_mechanism_or_leave_it() {
    // Two unconnected springs' worth of freedom: u0 is held, u1 is loose.
    let k = matrix(2, 2, &[(0, 0, 5.0), (0, 1, 0.0), (1, 0, 0.0), (1, 1, 0.0)]);
    let loose = classify(&k, None, &POLICY);
    let TerminationClass::Mechanism { modes } = &loose.class else {
        panic!("{:?}", loose.class);
    };
    assert_eq!(modes[0].dofs, vec![1]);
    let tie = matrix(1, 2, &[(0, 0, 1.0), (0, 1, -1.0)]);
    let tied = classify(&k, Some((&tie, &[0.0])), &POLICY);
    assert_eq!(tied.class, TerminationClass::Converged);
}

#[test]
fn a_pivoting_limitation_is_not_a_mechanism() {
    let swap = matrix(2, 2, &[(0, 0, 0.0), (0, 1, 1.0), (1, 0, 1.0), (1, 1, 0.0)]);
    let policy = ClassificationPolicy {
        allow_2x2: false,
        ..POLICY
    };
    let result = classify(&swap, None, &policy);
    assert!(
        matches!(
            result.class,
            TerminationClass::FactorizationLimitation {
                strategy: "1x1",
                ..
            }
        ),
        "{:?}",
        result.class
    );
    // With 2x2 pivots it factors, and its negative direction is reported as such.
    let result = classify(&swap, None, &POLICY);
    assert!(matches!(
        result.class,
        TerminationClass::UnclassifiedLinearFailure { .. }
    ));
}

#[test]
fn redundant_and_contradictory_constraints_are_told_apart() {
    let k = matrix(2, 2, &[(0, 0, 3.0), (1, 1, 4.0)]);
    let twice = matrix(2, 2, &[(0, 0, 1.0), (0, 1, 1.0), (1, 0, 2.0), (1, 1, 2.0)]);
    let result = classify(&k, Some((&twice, &[0.5, 1.0])), &POLICY);
    assert_eq!(
        result.class,
        TerminationClass::ConstraintDefect {
            kind: ConstraintDefectKind::Redundant,
            constraints: vec![1],
        }
    );
    // The rest of the problem is still classified.
    assert_eq!(result.without_redundant, Some(TerminationClass::Converged));
    assert_eq!(result.receipt.constraint_rank, 1);

    let result = classify(&k, Some((&twice, &[0.5, 0.9])), &POLICY);
    assert_eq!(
        result.class,
        TerminationClass::ConstraintDefect {
            kind: ConstraintDefectKind::Inconsistent,
            constraints: vec![1],
        }
    );
}

#[test]
fn a_small_positive_stiffness_reports_its_conditioning() {
    let e = 1.0e-7;
    let k = matrix(
        2,
        2,
        &[(0, 0, 1.0 + e), (0, 1, -1.0), (1, 0, -1.0), (1, 1, 1.0 + e)],
    );
    let result = classify(&k, None, &POLICY);
    // Eigenvalues of the unit-diagonal operator are e / (1 + e) and about 2.
    close(
        result.receipt.smallest_eigenvalue.unwrap(),
        e / (1.0 + e),
        1e-6,
    );
    let error = result.receipt.response_error.unwrap();
    assert!(error > 1e-9 && error < 1e-8, "{error:e}");
    assert!(!matches!(result.class, TerminationClass::Mechanism { .. }));
}

#[test]
fn a_rank_that_flips_inside_the_band_is_reported_as_uncertain() {
    let e = 1.0e-9;
    let k = matrix(
        2,
        2,
        &[(0, 0, 1.0 + e), (0, 1, -1.0), (1, 0, -1.0), (1, 1, 1.0 + e)],
    );
    let policy = ClassificationPolicy {
        rank_band: [1.0e-10, 1.0e-8],
        ..POLICY
    };
    let result = classify(&k, None, &policy);
    let uncertainty = result
        .uncertainty
        .expect("the rank depends on the threshold");
    assert_eq!(uncertainty.rank_interval, [1, 2]);
    assert!(!matches!(result.class, TerminationClass::Mechanism { .. }));
    assert!(classify(&k, None, &POLICY).uncertainty.is_none());
}

#[test]
fn a_nonsymmetric_tangent_is_not_certified() {
    let k = matrix(2, 2, &[(0, 0, 2.0), (0, 1, 0.5), (1, 0, -0.5), (1, 1, 2.0)]);
    let result = classify(&k, None, &POLICY);
    assert_eq!(
        result.class,
        TerminationClass::ConvergedStabilityUncertified {
            reason: "nonsymmetric"
        }
    );
}

#[test]
fn every_small_symmetric_matrix_gets_exactly_one_class() {
    // A fixed linear congruential sequence; entries repeat small integers on
    // purpose, so that singular and indefinite cases are common.
    let mut state = 12_345_u64;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 33) % 5) as f64 - 2.0
    };
    let mut seen = std::collections::BTreeSet::new();
    for case in 0..400 {
        let n = 1 + case % 5;
        let mut entries = Vec::new();
        for i in 0..n {
            entries.push((i, i, next().abs() * 2.0));
            for j in 0..i {
                let v = next();
                entries.extend([(i, j, v), (j, i, v)]);
            }
        }
        let result = classify(&matrix(n, n, &entries), None, &POLICY);
        seen.insert(match result.class {
            TerminationClass::Converged => "converged",
            TerminationClass::Mechanism { modes } => {
                assert!(modes.iter().all(|m| m.residual <= POLICY.null_residual_tol));
                "mechanism"
            }
            TerminationClass::UnclassifiedLinearFailure { .. } => "unclassified",
            TerminationClass::NearMechanism { .. } => "near",
            TerminationClass::IllConditioned { .. } => "ill",
            other => panic!("unexpected class {other:?}"),
        });
    }
    assert!(
        seen.contains("converged") && seen.contains("mechanism"),
        "{seen:?}"
    );
}

#[test]
fn thresholds_and_scales_must_be_stated() {
    let frame = Frame3d::new(pinned_rectangle(Some(1.0))).unwrap();
    for policy in [
        ClassificationPolicy {
            rank_band: [1e-10, 1e-12],
            ..POLICY
        },
        ClassificationPolicy {
            null_residual_tol: 0.0,
            ..POLICY
        },
        ClassificationPolicy {
            response_tol: f64::NAN,
            ..POLICY
        },
    ] {
        assert!(frame.analyze(&SCALES, &policy).is_err());
    }
    let scales = DeclaredScales {
        force_n: 0.0,
        ..SCALES
    };
    assert!(frame.analyze(&scales, &POLICY).is_err());
}
