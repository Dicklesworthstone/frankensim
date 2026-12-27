//! Displacements, reactions, section forces, energy and buckling.

use super::*;
use fs_math::det::powi;
use fs_solid::frame3d::{
    BUCKLING_MODES_EXCLUDED, GroundSpring, MemberEigenstrain, PencilReduction,
    PrescribedDisplacement, SectionQuantity as Q,
};

const L: f64 = 4.0;
const W: f64 = -5.0e3;

#[test]
fn cantilever_tip_load_bends_twists_stretches_and_shears() {
    let (p, t, n) = (1.2e3, 340.0, 9.0e3);
    let mut m = member(0, 1);
    m.kind = shear_flexible();
    let case = LoadCase {
        nodal: vec![NodalLoad {
            node: 1,
            force_n: [n, p, -p],
            moment_nm: [t, 0.0, 0.0],
        }],
        ..LoadCase::default()
    };
    let s = solve(beam(L, m, vec![fixed(0)]), &case);
    let u = s.displacements[1];
    close(u[0], n * L / (E * A), 1e-12);
    close(
        u[1],
        p * L.powi(3) / (3.0 * E * IZ) + p * L / (G * AS[0]),
        1e-11,
    );
    close(
        u[2],
        -(p * L.powi(3) / (3.0 * E * IY) + p * L / (G * AS[1])),
        1e-11,
    );
    close(u[3], t * L / (G * J), 1e-12);
    // Slope of w is -theta_y; slope of v is +theta_z.
    close(u[4], p * L * L / (2.0 * E * IY), 1e-11);
    close(u[5], p * L * L / (2.0 * E * IZ), 1e-11);
    let r = s.reactions[0].force;
    for (got, want) in r.iter().zip([-n, -p, p, -t, -p * L, -p * L]) {
        close(*got, want, 1e-11);
    }
    let root = &s.members[0].stations(2)[0].forces;
    close(root[0], n, 1e-12);
    close(root[1], p, 1e-12);
    close(root[5], p * L, 1e-11);
}

#[test]
fn uniform_load_midspan_moment_ratio_pinned_to_fixed_is_three() {
    let load = members(vec![uniform(0, [0.0, W, 0.0])]);
    let pinned_beam = solve(
        beam(L, member(0, 1), vec![pinned(0, true), pinned(1, false)]),
        &load,
    );
    let fixed_beam = solve(beam(L, member(0, 1), vec![fixed(0), fixed(1)]), &load);
    // With dMz/dx = -Vy, a downward load gives a positive midspan Mz here.
    let middle = |s: &fs_solid::frame3d::FrameSolution| s.members[0].limits(Q::MomentZ, L / 2.0)[0];
    close(middle(&pinned_beam).abs(), W.abs() * L * L / 8.0, 1e-12);
    close(middle(&fixed_beam).abs(), W.abs() * L * L / 24.0, 1e-12);
    close(middle(&pinned_beam) / middle(&fixed_beam), 3.0, 1e-12);

    let sag = pinned_beam.members[0].extrema(Q::DisplacementY).absolute();
    close(sag.value, 5.0 * W * powi(L, 4) / (384.0 * E * IZ), 1e-11);
    close(sag.x_m, L / 2.0, 1e-7);
    let sag = fixed_beam.members[0].extrema(Q::DisplacementY).absolute();
    close(sag.value, W * powi(L, 4) / (384.0 * E * IZ), 1e-11);
    let ends = fixed_beam.members[0].end_forces;
    close(ends[0][5], -W * L * L / 12.0, 1e-12);
    close(ends[1][5], W * L * L / 12.0, 1e-12);
}

#[test]
fn shear_flexible_beam_adds_the_shear_deflection() {
    let mut m = member(0, 1);
    m.kind = shear_flexible();
    let s = solve(
        beam(L, m, vec![pinned(0, true), pinned(1, false)]),
        &members(vec![uniform(0, [0.0, 0.0, W])]),
    );
    let sag = s.members[0].extrema(Q::DisplacementZ).absolute();
    let expected = 5.0 * W * powi(L, 4) / (384.0 * E * IY) + W * L * L / (8.0 * G * AS[1]);
    close(sag.value, expected, 1e-11);
}

#[test]
fn point_load_on_a_fixed_beam_matches_the_hand_end_moments() {
    let (p, a) = (-8.0e3, 1.3);
    let b = L - a;
    let s = solve(
        beam(L, member(0, 1), vec![fixed(0), fixed(1)]),
        &members(vec![point(0, a, [0.0, p, 0.0])]),
    );
    let ends = s.members[0].end_forces;
    close(ends[0][5], -p * a * b * b / (L * L), 1e-12);
    close(ends[1][5], p * a * a * b / (L * L), 1e-12);
    close(ends[0][1], -p * b * b * (3.0 * a + b) / L.powi(3), 1e-12);
}

#[test]
fn partial_uniform_load_equals_its_statics() {
    let (from, to, w) = (0.7, 2.9, -3.0e3);
    let s = solve(
        beam(L, member(0, 1), vec![pinned(0, true), pinned(1, false)]),
        &members(vec![MemberLoad::Uniform {
            member: 0,
            axes: LoadAxes::Member,
            from_m: from,
            to_m: Some(to),
            force_n_per_m: [0.0, w, 0.0],
        }]),
    );
    let total = w * (to - from);
    let centre = 0.5 * (from + to);
    let left = -total * (L - centre) / L;
    close(s.reactions[0].force[1], left, 1e-12);
    // The moment peaks where the shear vanishes, inside the loaded length.
    let x = from - left / w;
    let peak = s.members[0].extrema(Q::MomentZ).absolute();
    close(peak.x_m, x, 1e-12);
    close(
        peak.value.abs(),
        left * x + 0.5 * w * (x - from).powi(2),
        1e-12,
    );
}

#[test]
fn portal_frame_matches_the_slope_deflection_solution() {
    // Fixed-base portal under a sway load H at the beam level. The hand solution
    // ignores axial strain, so the area makes I / (A L^2) about 3e-6. A larger
    // area would trade that model error for roundoff.
    let (h, b, load) = (3.5, 6.0, 2.0e4);
    let mut stiff = section();
    stiff.area_m2 = 1.0;
    let part = |i, j| Member {
        section: stiff,
        section_z: [0.0, 1.0, 0.0],
        ..member(i, j)
    };
    let model = Frame3dModel {
        nodes_m: vec![[0.0; 3], [0.0, 0.0, h], [b, 0.0, h], [b, 0.0, 0.0]],
        members: vec![part(0, 1), part(1, 2), part(3, 2)],
        supports: vec![fixed(0), fixed(3)],
        springs: vec![],
    };
    let s = solve(
        model,
        &LoadCase {
            nodal: vec![nodal(1, [load, 0.0, 0.0])],
            ..LoadCase::default()
        },
    );
    // Slope deflection with k = (I/b)/(I/h):
    // sway = H h^3 (2 + 3k) / (12 E I (1 + 6k)), top moment = 3 k H h / (2 (1 + 6k)).
    let k = h / b;
    let sway = load * h.powi(3) * (2.0 + 3.0 * k) / (12.0 * E * IZ * (1.0 + 6.0 * k));
    close(s.displacements[1][0], sway, 1e-4);
    let top = 3.0 * k * load * h / (2.0 * (1.0 + 6.0 * k));
    close(s.members[0].end_forces[1][5].abs(), top, 1e-4);
    let base = load * h / 2.0 - top;
    close(s.members[0].end_forces[0][5].abs(), base, 1e-4);
}

/// A skew space frame with every feature switched on.
fn space_frame() -> (Frame3dModel, LoadCase) {
    let mut members_ = vec![member(0, 1), member(1, 2), member(2, 3), member(1, 4)];
    members_[0].section_z = [0.3, 1.0, 0.1];
    members_[1].kind = shear_flexible();
    members_[1].offsets_m = [[0.1, 0.05, -0.2], [-0.15, 0.0, -0.2]];
    members_[2].section_z = [1.0, 0.2, 0.0];
    members_[2].ends[0] = FREE_ROTATIONS;
    members_[3].ends[1][5] = EndDof::Spring(2.0e6);
    members_[3].kind = shear_flexible();
    let model = Frame3dModel {
        nodes_m: vec![
            [0.0; 3],
            [0.2, 0.1, 3.0],
            [4.0, 0.4, 3.3],
            [4.2, 0.0, 0.0],
            [0.5, 3.7, 2.8],
        ],
        members: members_,
        supports: vec![
            fixed(0),
            fixed(3),
            Support {
                node: 4,
                fixed: [false, true, true, true, false, true],
            },
        ],
        springs: vec![GroundSpring {
            node: 2,
            stiffness: [3.0e5, 0.0, 1.0e5, 0.0, 4.0e4, 0.0],
        }],
    };
    let case = LoadCase {
        nodal: vec![NodalLoad {
            node: 1,
            force_n: [1.0e3, -2.0e3, -7.0e3],
            moment_nm: [300.0, -150.0, 80.0],
        }],
        member: vec![
            MemberLoad::Uniform {
                member: 1,
                axes: LoadAxes::Global,
                from_m: 0.4,
                to_m: Some(2.2),
                force_n_per_m: [100.0, 50.0, -4.0e3],
            },
            MemberLoad::Point {
                member: 3,
                axes: LoadAxes::Global,
                at_m: 1.1,
                force_n: [0.0, 500.0, -2.5e3],
                moment_nm: [40.0, 60.0, -30.0],
            },
            uniform(2, [20.0, -300.0, 150.0]),
        ],
        prescribed: vec![PrescribedDisplacement {
            node: 3,
            dof: 2,
            value: -0.004,
        }],
        eigenstrain: vec![MemberEigenstrain {
            member: 0,
            axial: 1.5e-4,
            gradient_y: 4.0e-4,
            gradient_z: -2.0e-4,
        }],
    };
    (model, case)
}

#[test]
fn space_frame_balances_and_conserves_energy_with_every_feature_on() {
    // `solve` asserts force, moment and energy balance and end-j closure.
    let (model, case) = space_frame();
    let s = solve(model, &case);
    assert!(s.residual < 1e-12, "residual {}", s.residual);
    // Moving the reporting point changes moments by r x F and nothing else.
    let there = s.balance.about([10.0, -3.0, 7.0]);
    assert_eq!(there.force_error.to_bits(), s.balance.force_error.to_bits());
    for i in 0..6 {
        small(there.applied[i] + there.reactions[i], 1.0e4 * 12.0, 1e-12);
    }
    assert!((there.applied[3] - s.balance.applied[3]).abs() > 1.0e3);
}

#[test]
fn reciprocal_loads_exchange_displacements() {
    let (model, _) = space_frame();
    let unit = |node: usize, dof: usize| {
        let mut f = [0.0; 6];
        f[dof] = 1.0e3;
        LoadCase {
            nodal: vec![NodalLoad {
                node,
                force_n: [f[0], f[1], f[2]],
                moment_nm: [f[3], f[4], f[5]],
            }],
            ..LoadCase::default()
        }
    };
    for (a, b) in [((1, 0), (2, 2)), ((1, 4), (2, 1)), ((4, 0), (1, 5))] {
        let ab = solve(model.clone(), &unit(a.0, a.1)).displacements[b.0][b.1];
        let ba = solve(model.clone(), &unit(b.0, b.1)).displacements[a.0][a.1];
        close(ab, ba, 1e-9);
    }
}

#[test]
fn a_combined_case_is_the_factored_sum_of_its_parts() {
    let (model, case) = space_frame();
    let other = LoadCase {
        nodal: vec![nodal(2, [4.0e3, 0.0, 1.0e3])],
        prescribed: vec![PrescribedDisplacement {
            node: 3,
            dof: 2,
            value: 0.001,
        }],
        eigenstrain: vec![MemberEigenstrain {
            member: 0,
            axial: -5.0e-5,
            gradient_y: 0.0,
            gradient_z: 1.0e-4,
        }],
        ..LoadCase::default()
    };
    let both = LoadCase::combination([(1.2, &case), (-0.7, &other)]);
    assert_eq!((both.prescribed.len(), both.eigenstrain.len()), (1, 1));
    let (a, b) = (solve(model.clone(), &case), solve(model.clone(), &other));
    let sum = solve(model, &both);
    for node in 0..sum.displacements.len() {
        for i in 0..6 {
            let expected = 1.2 * a.displacements[node][i] - 0.7 * b.displacements[node][i];
            small(sum.displacements[node][i] - expected, 0.02, 1e-11);
        }
    }
}

#[test]
fn rigid_motion_of_the_supports_strains_nothing() {
    let (mut model, _) = space_frame();
    model.springs.clear();
    model.supports = vec![fixed(0), fixed(3), fixed(4)];
    let (shift, turn) = ([0.01, -0.02, 0.005], [1.0e-3, 2.0e-3, -1.5e-3]);
    let motion = |x: [f64; 3]| {
        [
            shift[0] + turn[1] * x[2] - turn[2] * x[1],
            shift[1] + turn[2] * x[0] - turn[0] * x[2],
            shift[2] + turn[0] * x[1] - turn[1] * x[0],
            turn[0],
            turn[1],
            turn[2],
        ]
    };
    let mut prescribed = Vec::new();
    for node in [0, 3, 4] {
        for (dof, value) in motion(model.nodes_m[node]).into_iter().enumerate() {
            prescribed.push(PrescribedDisplacement { node, dof, value });
        }
    }
    let nodes = model.nodes_m.clone();
    let frame = Frame3d::new(model).unwrap();
    let outcome = frame
        .analyze(&SCALES, &POLICY)
        .unwrap()
        .solve(&LoadCase {
            prescribed,
            ..LoadCase::default()
        })
        .unwrap();
    let s = outcome.solution.unwrap();
    for (node, x) in nodes.iter().enumerate() {
        for (got, want) in s.displacements[node].iter().zip(motion(*x)) {
            small(got - want, 0.02, 1e-10);
        }
    }
    for response in &s.members {
        for value in response.end_forces.iter().flatten() {
            small(*value, E * A * 0.02, 1e-12);
        }
    }
}

#[test]
fn turning_the_whole_model_turns_the_answer() {
    let (model, case) = space_frame();
    // A rotation by the unit quaternion (0.5, 0.5, 0.5, 0.5): x -> y -> z -> x.
    let turn = |v: [f64; 3]| [v[2], v[0], v[1]];
    let turn6 = |v: [f64; 6]| {
        let (a, b) = (turn([v[0], v[1], v[2]]), turn([v[3], v[4], v[5]]));
        [a[0], a[1], a[2], b[0], b[1], b[2]]
    };
    let mut turned = model.clone();
    turned.nodes_m.iter_mut().for_each(|x| *x = turn(*x));
    for m in &mut turned.members {
        m.section_z = turn(m.section_z);
        m.offsets_m = m.offsets_m.map(turn);
    }
    for s in &mut turned.supports {
        let f = s.fixed;
        s.fixed = [f[2], f[0], f[1], f[5], f[3], f[4]];
    }
    turned
        .springs
        .iter_mut()
        .for_each(|s| s.stiffness = turn6(s.stiffness));
    let mut loads = case.clone();
    for n in &mut loads.nodal {
        n.force_n = turn(n.force_n);
        n.moment_nm = turn(n.moment_nm);
    }
    for load in &mut loads.member {
        match load {
            MemberLoad::Uniform {
                axes: LoadAxes::Global,
                force_n_per_m,
                ..
            } => *force_n_per_m = turn(*force_n_per_m),
            MemberLoad::Point {
                axes: LoadAxes::Global,
                force_n,
                moment_nm,
                ..
            } => {
                *force_n = turn(*force_n);
                *moment_nm = turn(*moment_nm);
            }
            _ => {}
        }
    }
    loads.prescribed[0].dof = 0;
    let (a, b) = (solve(model, &case), solve(turned, &loads));
    for (x, y) in a.displacements.iter().zip(&b.displacements) {
        for (p, q) in turn6(*x).iter().zip(y) {
            small(p - q, 0.02, 1e-10);
        }
    }
    for (x, y) in a.members.iter().zip(&b.members) {
        for (p, q) in x
            .end_forces
            .iter()
            .flatten()
            .zip(y.end_forces.iter().flatten())
        {
            small(p - q, 1.0e4, 1e-8);
        }
    }
}

#[test]
fn a_doubly_symmetric_section_does_not_feel_its_roll_angle() {
    let mut round = section();
    round.iz_m4 = round.iy_m4;
    let deflection = |angle: f64| {
        let m = Member {
            section: round,
            section_z: [0.4, angle.sin(), angle.cos()],
            ..member(0, 1)
        };
        solve(
            beam(L, m, vec![fixed(0)]),
            &LoadCase {
                nodal: vec![nodal(1, [0.0, 700.0, -900.0])],
                ..LoadCase::default()
            },
        )
        .displacements[1]
    };
    let base = deflection(0.0);
    for angle in [0.3, 1.1, 2.7, 4.0] {
        let turned = deflection(angle);
        for i in [1, 2, 4, 5] {
            close(turned[i], base[i], 1e-11);
        }
    }
}

#[test]
fn releases_equal_hinged_node_models_and_hand_fixed_end_forces() {
    // Propped cantilever by release, in both planes: M_fixed = w L^2 / 8.
    let mut m = member(0, 1);
    m.ends[1] = FREE_ROTATIONS;
    let s = solve(
        beam(L, m, vec![fixed(0), fixed(1)]),
        &members(vec![uniform(0, [0.0, W, 2.0 * W])]),
    );
    let ends = s.members[0].end_forces;
    close(ends[0][5], -W * L * L / 8.0, 1e-12);
    close(ends[0][4], 2.0 * W * L * L / 8.0, 1e-12);
    close(ends[0][1], -5.0 * W * L / 8.0, 1e-12);
    close(ends[1][2], -2.0 * 3.0 * W * L / 8.0, 1e-12);
    for i in [4, 5] {
        small(ends[1][i], W.abs() * L * L, 1e-14);
    }
    // The same hinge made by leaving the support free to rotate.
    let free_support = Support {
        node: 1,
        fixed: [true, true, true, true, false, false],
    };
    let hinged = solve(
        beam(L, member(0, 1), vec![fixed(0), free_support]),
        &members(vec![uniform(0, [0.0, W, 2.0 * W])]),
    );
    for (a, b) in ends
        .iter()
        .flatten()
        .zip(hinged.members[0].end_forces.iter().flatten())
    {
        small(a - b, W.abs() * L * L, 1e-12);
    }
}

#[test]
fn an_end_spring_interpolates_between_pinned_and_fixed() {
    // Equal rotational springs k at both ends: M_end = (w L^2 / 12) / (1 + 2 E I / (k L)).
    let k = 3.0e6;
    let mut m = member(0, 1);
    m.ends[0][5] = EndDof::Spring(k);
    m.ends[1][5] = EndDof::Spring(k);
    let s = solve(
        beam(L, m, vec![fixed(0), fixed(1)]),
        &members(vec![uniform(0, [0.0, W, 0.0])]),
    );
    let expected = -W * L * L / 12.0 / (1.0 + 2.0 * E * IZ / (k * L));
    close(s.members[0].end_forces[0][5], expected, 1e-11);
}

#[test]
fn a_rigid_offset_is_the_limit_of_a_stiff_arm() {
    let arm = [0.0, 0.0, -0.4];
    let load = LoadCase {
        nodal: vec![nodal(1, [2.0e3, 1.0e3, -5.0e3])],
        ..LoadCase::default()
    };
    let mut m = member(0, 1);
    m.offsets_m = [[0.0; 3], arm];
    let offset = solve(beam(L, m, vec![fixed(0)]), &load);
    // The offset inclines the member, so the explicit model must join the same points.
    let with_arm = |stiffer: f64| {
        let mut stiff = section();
        for value in [
            &mut stiff.area_m2,
            &mut stiff.iy_m4,
            &mut stiff.iz_m4,
            &mut stiff.torsion_m4,
        ] {
            *value *= stiffer;
        }
        let explicit = Frame3dModel {
            nodes_m: vec![[0.0; 3], [L, 0.0, 0.0], [L, 0.0, -0.4]],
            members: vec![
                member(0, 2),
                Member {
                    section: stiff,
                    section_z: [1.0, 0.0, 0.0],
                    ..member(2, 1)
                },
            ],
            supports: vec![fixed(0)],
            springs: vec![],
        };
        // Along its axis a short arm is stiffer again, by the ratio of the lengths.
        solve_stiff(explicit, &load, stiffer * L / 0.4)
    };
    // The flexibilities of a determinate frame add up, so what the arm contributes
    // is exactly inverse to its stiffness: x(k) = x_rigid + c / k. An arm stiff
    // enough to be rigid by itself would leave the frame ill-conditioned.
    let (soft, stiff) = (with_arm(1.0e2), with_arm(1.0e3));
    let mut contribution = 0.0_f64;
    for i in 0..6 {
        let (a, b) = (soft.displacements[1][i], stiff.displacements[1][i]);
        contribution = contribution.max((a - b).abs());
        small(
            offset.displacements[1][i] - (10.0 * b - a) / 9.0,
            0.05,
            1e-7,
        );
    }
    assert!(contribution > 1e-8, "the arm bends: {contribution:e}");
    for (a, b) in offset.members[0]
        .end_forces
        .iter()
        .flatten()
        .zip(stiff.members[0].end_forces.iter().flatten())
    {
        small(a - b, 2.0e4, 1e-7);
    }
}

#[test]
fn settlement_of_a_propped_beam_obeys_clapeyron() {
    // Two spans, middle support settles by d: R_mid from settlement = 48 E I d / (2L)^3,
    // plus 5/4 w L (both spans loaded).
    let d = -0.003;
    let model = Frame3dModel {
        nodes_m: vec![[0.0; 3], [L, 0.0, 0.0], [2.0 * L, 0.0, 0.0]],
        members: vec![member(0, 1), member(1, 2)],
        supports: vec![pinned(0, true), pinned(1, false), pinned(2, false)],
        springs: vec![],
    };
    let settle = vec![PrescribedDisplacement {
        node: 1,
        dof: 1,
        value: d,
    }];
    let both = LoadCase {
        member: vec![uniform(0, [0.0, W, 0.0]), uniform(1, [0.0, W, 0.0])],
        prescribed: settle.clone(),
        ..LoadCase::default()
    };
    let s = solve(model.clone(), &both);
    let from_settlement = 48.0 * E * IZ * d / (2.0 * L).powi(3);
    close(
        s.reactions[1].force[1],
        -1.25 * W * L + from_settlement,
        1e-10,
    );

    let only = solve(
        model,
        &LoadCase {
            prescribed: settle,
            ..LoadCase::default()
        },
    );
    close(only.energy.support_work, 0.5 * from_settlement * d, 1e-10);
    close(only.energy.strain_energy, 0.5 * from_settlement * d, 1e-10);
    // Leaving out the support work would lose all of the energy.
    small(only.energy.applied_work, only.energy.strain_energy, 1e-12);
}

#[test]
fn free_strain_moves_a_free_member_and_loads_a_held_one() {
    let (alpha_dt, gradient) = (1.2e-5 * 40.0, 3.0e-4);
    let case = LoadCase {
        eigenstrain: vec![MemberEigenstrain {
            member: 0,
            axial: alpha_dt,
            gradient_y: gradient,
            gradient_z: 0.0,
        }],
        ..LoadCase::default()
    };
    let free = solve(beam(L, member(0, 1), vec![fixed(0)]), &case);
    for value in free.members[0].end_forces.iter().flatten() {
        small(*value, E * A * alpha_dt, 1e-12);
    }
    for value in free.reactions[0].force {
        small(value, E * A * alpha_dt, 1e-12);
    }
    close(free.displacements[1][0], alpha_dt * L, 1e-12);
    // A strain gradient g along y curves the member by -g.
    close(free.displacements[1][1], -gradient * L * L / 2.0, 1e-11);

    let held = solve(beam(L, member(0, 1), vec![fixed(0), fixed(1)]), &case);
    let forces = held.members[0].stations(3)[1].forces;
    close(forces[0], -E * A * alpha_dt, 1e-12);
    close(forces[5], E * IZ * gradient, 1e-12);
}

#[test]
fn extrema_find_an_off_station_load_and_ignore_the_station_count() {
    let (p, at) = (-6.0e3, 0.137 * L);
    let s = solve(
        beam(L, member(0, 1), vec![pinned(0, true), pinned(1, false)]),
        &members(vec![point(0, at, [0.0, p, 0.0])]),
    );
    let m = &s.members[0];
    let peak = m.extrema(Q::MomentZ).absolute();
    close(peak.value.abs(), p.abs() * L * 0.137 * 0.863, 1e-12);
    close(peak.x_m, at, 1e-15);
    let [left, right] = m.limits(Q::ShearY, at);
    close(right - left, -p, 1e-12);
    close(left.abs(), p.abs() * 0.863, 1e-12);
    close(right.abs(), p.abs() * 0.137, 1e-12);

    let before: Vec<_> = [Q::MomentZ, Q::ShearY, Q::DisplacementY]
        .map(|q| m.extrema(q))
        .into();
    let coarse = m.stations(11);
    let fine = m.stations(51);
    assert_eq!((coarse.len(), fine.len()), (11, 51));
    let sampled = coarse.iter().map(|s| s.forces[5].abs()).fold(0.0, f64::max);
    assert!(
        sampled < 0.99 * peak.value.abs(),
        "eleven stations should miss the peak"
    );
    let after: Vec<_> = [Q::MomentZ, Q::ShearY, Q::DisplacementY]
        .map(|q| m.extrema(q))
        .into();
    for (a, b) in before.iter().zip(&after) {
        for (x, y) in [(a.maximum, b.maximum), (a.minimum, b.minimum)] {
            assert_eq!(x.x_m.to_bits(), y.x_m.to_bits());
            assert_eq!(x.value.to_bits(), y.value.to_bits());
        }
    }
}

#[test]
fn a_load_a_rounding_past_the_end_is_at_the_end_and_an_overshoot_is_refused() {
    let past = L * (1.0 + 4.0 * f64::EPSILON);
    assert!(past > L);
    let model = || beam(L, member(0, 1), vec![fixed(0)]);
    let tip = |at| solve(model(), &members(vec![point(0, at, [0.0, W, 0.0])]));
    assert_eq!(tip(past).displacements, tip(L).displacements);

    let frame = Frame3d::new(model()).unwrap();
    let analysis = frame.analyze(&SCALES, &POLICY).unwrap();
    for at in [L * (1.0 + 1.0e-12), -1.0e-15] {
        let case = members(vec![point(0, at, [0.0, W, 0.0])]);
        assert!(analysis.solve(&case).is_err(), "{at} is off the member");
    }
}

#[test]
fn chord_deflection_removes_the_movement_of_the_ends() {
    let settle = [0, 1].map(|node| PrescribedDisplacement {
        node,
        dof: 1,
        value: -0.01 * (node as f64 + 1.0),
    });
    let mut case = members(vec![uniform(0, [0.0, W, 0.0])]);
    case.prescribed = settle.to_vec();
    let s = solve(
        beam(L, member(0, 1), vec![pinned(0, true), pinned(1, false)]),
        &case,
    );
    let sag = s.members[0].extrema(Q::ChordDeflectionY).absolute();
    close(sag.value, 5.0 * W * powi(L, 4) / (384.0 * E * IZ), 1e-9);
}

/// Pin-ended column on the z axis, hinged by member releases at its ends.
fn column(elements: usize, length: f64) -> Frame3dModel {
    let mut parts: Vec<Member> = (0..elements)
        .map(|i| Member {
            section_z: [1.0, 0.0, 0.0],
            ..member(i, i + 1)
        })
        .collect();
    parts[0].ends[0] = FREE_ROTATIONS;
    parts[elements - 1].ends[1] = FREE_ROTATIONS;
    Frame3dModel {
        nodes_m: (0..=elements)
            .map(|i| [0.0, 0.0, length * i as f64 / elements as f64])
            .collect(),
        members: parts,
        supports: vec![
            fixed(0),
            Support {
                node: elements,
                fixed: [true, true, false, true, true, true],
            },
        ],
        springs: vec![],
    }
}

fn buckle(elements: usize, reduction: PencilReduction) -> fs_solid::frame3d::FrameBuckling {
    let frame = Frame3d::new(column(elements, L)).unwrap();
    let analysis = frame.analyze(&SCALES, &POLICY).unwrap();
    let base = analysis
        .solve(&LoadCase {
            nodal: vec![nodal(elements, [0.0, 0.0, -1.0e3])],
            ..LoadCase::default()
        })
        .unwrap()
        .solution
        .unwrap();
    analysis.buckling(&base, 1, 400, reduction).unwrap()
}

#[test]
fn a_released_column_buckles_at_the_euler_load() {
    let euler = std::f64::consts::PI.powi(2) * E * IY / (L * L);
    let result = buckle(4, PencilReduction::KeepReleasedDofs);
    close(result.load_factors[0] * 1.0e3, euler, 5e-3);
    assert!(result.under_resolved_member_buckling.is_empty());
    assert_eq!(result.modes_excluded, BUCKLING_MODES_EXCLUDED);
    assert_eq!(result.spectrum_completeness, "not_certified");
    // Cubic elements overestimate, and refinement converges from above.
    let fine = buckle(8, PencilReduction::KeepReleasedDofs).load_factors[0] * 1.0e3;
    let coarse = result.load_factors[0] * 1.0e3;
    assert!(euler < fine && fine < coarse, "{euler} {fine} {coarse}");
    // Guyan condensation can only raise the estimate.
    let condensed = buckle(4, PencilReduction::GuyanCondensation).load_factors[0] * 1.0e3;
    assert!(condensed >= coarse * (1.0 - 1e-9), "{condensed} {coarse}");
}

#[test]
fn one_element_cannot_resolve_its_own_buckling_and_says_so() {
    let result = buckle(1, PencilReduction::KeepReleasedDofs);
    assert_eq!(result.under_resolved_member_buckling, vec![0]);
    // The single cubic gives 12 E I / L^2 instead of pi^2 E I / L^2.
    close(
        result.load_factors[0] * 1.0e3,
        12.0 * E * IY / (L * L),
        1e-6,
    );
}

#[test]
fn units_change_the_numbers_but_not_the_response() {
    // The same frame in feet and pounds-force: lengths / 0.3048, forces / 4.4482216152605.
    let (foot, pound) = (0.3048, 4.448_221_615_260_5);
    let (model, case) = space_frame();
    let mut other = model.clone();
    other.nodes_m.iter_mut().flatten().for_each(|x| *x /= foot);
    for m in &mut other.members {
        m.offsets_m.iter_mut().flatten().for_each(|x| *x /= foot);
        let s = &mut m.section;
        s.young_pa *= foot * foot / pound;
        s.shear_pa *= foot * foot / pound;
        s.area_m2 /= foot * foot;
        for i in [&mut s.iy_m4, &mut s.iz_m4, &mut s.torsion_m4] {
            *i /= powi(foot, 4);
        }
        if let BeamKind::Timoshenko(a) = &mut m.kind {
            a.y_m2 /= foot * foot;
            a.z_m2 /= foot * foot;
        }
        for end in m.ends.iter_mut().flatten() {
            if let EndDof::Spring(k) = end {
                *k /= pound * foot;
            }
        }
    }
    for s in &mut other.springs {
        for (i, k) in s.stiffness.iter_mut().enumerate() {
            *k *= if i < 3 {
                foot / pound
            } else {
                1.0 / (pound * foot)
            };
        }
    }
    let mut loads = case.clone();
    for n in &mut loads.nodal {
        n.force_n.iter_mut().for_each(|f| *f /= pound);
        n.moment_nm.iter_mut().for_each(|f| *f /= pound * foot);
    }
    for load in &mut loads.member {
        match load {
            MemberLoad::Uniform {
                from_m,
                to_m,
                force_n_per_m,
                ..
            } => {
                *from_m /= foot;
                *to_m = to_m.map(|x| x / foot);
                force_n_per_m.iter_mut().for_each(|f| *f *= foot / pound);
            }
            MemberLoad::Point {
                at_m,
                force_n,
                moment_nm,
                ..
            } => {
                *at_m /= foot;
                force_n.iter_mut().for_each(|f| *f /= pound);
                moment_nm.iter_mut().for_each(|f| *f /= pound * foot);
            }
        }
    }
    loads.prescribed[0].value /= foot;
    loads.eigenstrain[0].gradient_y *= foot;
    loads.eigenstrain[0].gradient_z *= foot;
    let scales = DeclaredScales {
        length_m: SCALES.length_m / foot,
        force_n: SCALES.force_n / pound,
        rotation_rad: SCALES.rotation_rad,
    };
    let frame = Frame3d::new(other).unwrap();
    let analysis = frame.analyze(&scales, &POLICY).unwrap();
    let b = analysis.solve(&loads).unwrap().solution.unwrap();
    let a = solve(model, &case);
    for (x, y) in a.displacements.iter().zip(&b.displacements) {
        for i in 0..6 {
            let back = if i < 3 { y[i] * foot } else { y[i] };
            small(x[i] - back, 0.02, 1e-10);
        }
    }
}

#[test]
fn invalid_models_and_loads_are_refused() {
    let good = || beam(L, member(0, 1), vec![fixed(0)]);
    let refuse = |model: Frame3dModel| assert!(Frame3d::new(model).is_err());
    refuse(Frame3dModel::default());
    refuse(Frame3dModel {
        nodes_m: vec![[0.0; 3], [0.0; 3]],
        ..good()
    });
    refuse(Frame3dModel {
        nodes_m: vec![[0.0; 3], [f64::NAN, 0.0, 0.0]],
        ..good()
    });
    refuse(Frame3dModel {
        members: vec![member(0, 2)],
        ..good()
    });
    refuse(Frame3dModel {
        supports: vec![fixed(0), fixed(0)],
        ..good()
    });
    refuse(Frame3dModel {
        members: vec![Member {
            section_z: [2.0, 0.0, 0.0],
            ..member(0, 1)
        }],
        ..good()
    });
    let mut soft = member(0, 1);
    soft.ends[0][4] = EndDof::Spring(0.0);
    refuse(beam(L, soft, vec![fixed(0)]));
    refuse(Frame3dModel {
        springs: vec![GroundSpring {
            node: 0,
            stiffness: [1.0; 6],
        }],
        ..good()
    });

    let frame = Frame3d::new(good()).unwrap();
    let analysis = frame.analyze(&SCALES, &POLICY).unwrap();
    assert!(
        analysis
            .solve(&members(vec![uniform(1, [0.0, 1.0, 0.0])]))
            .is_err()
    );
    assert!(
        analysis
            .solve(&members(vec![point(0, L * 1.001, [0.0, 1.0, 0.0])]))
            .is_err()
    );
    assert!(
        analysis
            .solve(&members(vec![point(0, 1.0, [0.0, f64::INFINITY, 0.0])]))
            .is_err()
    );
    let unsupported = PrescribedDisplacement {
        node: 1,
        dof: 0,
        value: 0.1,
    };
    let case = LoadCase {
        prescribed: vec![unsupported],
        ..LoadCase::default()
    };
    assert!(analysis.solve(&case).is_err());
}
