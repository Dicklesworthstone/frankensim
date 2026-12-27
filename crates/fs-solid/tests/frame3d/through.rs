//! Members that run through nodes between their ends.

use super::*;
use fs_solid::frame3d::{
    FrameSolution, MemberEigenstrain, MemberResponse, SectionQuantity as Q, ThroughMembers,
};

const L: f64 = 4.0;
const QUANTITIES: [Q; 10] = [
    Q::Axial,
    Q::ShearY,
    Q::ShearZ,
    Q::Torsion,
    Q::MomentY,
    Q::MomentZ,
    Q::DisplacementY,
    Q::DisplacementZ,
    Q::ChordDeflectionY,
    Q::ChordDeflectionZ,
];

/// Split, solve and join. Loads and responses are those of whole members.
fn run(
    model: &Frame3dModel,
    through: &[Vec<usize>],
    case: &LoadCase,
) -> (FrameSolution, Vec<MemberResponse>) {
    let (pieces, names) = ThroughMembers::split(model, through).expect("the split is valid");
    let solution = solve(pieces, &names.case(case).expect("the loads are valid"));
    let responses = names.responses(&solution);
    (solution, responses)
}

#[test]
fn a_load_at_a_through_node_gives_the_hand_moment_shear_and_sag_of_the_whole_beam() {
    let (a, b) = (1.3, L - 1.3);
    let mut model = beam(L, member(0, 1), vec![pinned(0, true), pinned(1, false)]);
    model.nodes_m.push([a, 0.0, 0.0]);
    let p = -6.0e3;
    let case = LoadCase {
        nodal: vec![nodal(2, [0.0, p, 0.0])],
        ..LoadCase::default()
    };
    let (_, whole) = run(&model, &[vec![2]], &case);
    let m = &whole[0];
    assert_eq!((whole.len(), m.member), (1, 0));
    close(m.length_m, L, 1e-15);
    let peak = m.extrema(Q::MomentZ).absolute();
    close(peak.x_m, a, 1e-14);
    close(peak.value, -p * b * a / L, 1e-11);
    let [left, right] = m.limits(Q::ShearY, peak.x_m);
    close(right - left, -p, 1e-11);
    // The chord joins the ends of the whole beam, not those of its pieces.
    let [sag, _] = m.limits(Q::ChordDeflectionY, peak.x_m);
    close(sag, p * a * a * b * b / (3.0 * E * IZ * L), 1e-10);
    close(m.end_forces[0][1], -p * b / L, 1e-11);
    close(m.end_forces[1][1], -p * a / L, 1e-11);
}

#[test]
fn cutting_a_member_changes_no_section_response() {
    let mut one = member(0, 1);
    one.kind = shear_flexible();
    one.section_z = [0.0, 0.3, 1.0];
    one.offsets_m = [[0.1, 0.0, 0.05], [-0.2, 0.0, 0.1]];
    one.ends[0][5] = EndDof::Released;
    one.ends[1][4] = EndDof::Spring(2.0e6);
    let model = beam(L, one, vec![fixed(0), fixed(1)]);
    let load = |axes, from_m, to_m, force_n_per_m| MemberLoad::Uniform {
        member: 0,
        axes,
        from_m,
        to_m,
        force_n_per_m,
    };
    let twist = |at_m| MemberLoad::Point {
        member: 0,
        axes: LoadAxes::Global,
        at_m,
        force_n: [2.0e3, -3.0e3, 1.0e3],
        moment_nm: [700.0, 300.0, -400.0],
    };
    let mut cut = model.clone();
    // The axis rises from 0.05 to 0.1 m, so these nodes have arms to it.
    cut.nodes_m
        .extend([[2.6, 0.1, 0.0], [1.0, 0.0, 0.3], [3.1, -0.2, 0.1]]);
    let through = vec![vec![2, 3, 4]];
    let (_, names) = ThroughMembers::split(&cut, &through).unwrap();
    // A load exactly at the first cut, found from an unloaded solution.
    let probe = run(&cut, &through, &members(vec![twist(0.2)])).0;
    let first_cut = probe.members[0].length_m;
    assert_eq!((names.whole(0), names.whole(3)), (0, 0));

    let mut case = members(vec![
        load(LoadAxes::Global, 0.4, Some(3.3), [900.0, -1.5e3, -2.0e3]),
        load(LoadAxes::Member, first_cut, None, [0.0, 800.0, 0.0]),
        load(LoadAxes::Member, 0.0, Some(0.3), [0.0, 0.0, -500.0]),
        twist(first_cut),
        twist(1.9),
    ]);
    case.eigenstrain = vec![MemberEigenstrain {
        member: 0,
        axial: 1.0e-4,
        gradient_y: 2.0e-4,
        gradient_z: -1.0e-4,
    }];
    let uncut = solve(model, &case);
    let (_, joined) = run(&cut, &through, &case);
    let (a, b) = (&uncut.members[0], &joined[0]);
    close(b.length_m, a.length_m, 1e-15);
    for q in QUANTITIES {
        let scale = a.extrema(q).absolute().value.abs();
        assert!(scale > 0.0, "{q:?} must take part in this test");
        small(
            a.extrema(q).maximum.value - b.extrema(q).maximum.value,
            scale,
            1e-9,
        );
        small(
            a.extrema(q).minimum.value - b.extrema(q).minimum.value,
            scale,
            1e-9,
        );
        for fraction in [0.0, 0.11, 0.37, 0.62, 0.93, 1.0] {
            let x = fraction * a.length_m;
            for side in 0..2 {
                small(a.limits(q, x)[side] - b.limits(q, x)[side], scale, 1e-9);
            }
        }
    }
    for end in 0..2 {
        for dof in 0..6 {
            let scale = if dof < 3 { 1.0e4 } else { 1.0e4 * L };
            small(a.end_forces[end][dof] - b.end_forces[end][dof], scale, 1e-9);
        }
    }
}

/// Two 3 m joists hang from a beam at 1.2 m and 2.4 m with hinged ends.
#[test]
fn joists_load_the_beam_they_frame_into_with_half_their_load_each() {
    let (w, span) = (-2.0e3, 3.0);
    let far = |node| Support {
        node,
        fixed: [true, true, true, false, false, true],
    };
    let mut joist = [member(2, 4), member(3, 5)];
    for one in &mut joist {
        one.ends[0] = FREE_ROTATIONS;
    }
    let model = Frame3dModel {
        nodes_m: vec![
            [0.0; 3],
            [L, 0.0, 0.0],
            [1.2, 0.0, 0.0],
            [2.4, 0.0, 0.0],
            [1.2, span, 0.0],
            [2.4, span, 0.0],
        ],
        members: vec![member(0, 1), joist[0], joist[1]],
        supports: vec![pinned(0, true), pinned(1, false), far(4), far(5)],
        springs: vec![],
    };
    let case = members(vec![uniform(1, [0.0, 0.0, w]), uniform(2, [0.0, 0.0, w])]);
    let (solution, whole) = run(&model, &[vec![2, 3], vec![], vec![]], &case);
    let p = w * span / 2.0;
    let left = -p * (2.8 + 1.6) / L;
    close(solution.reactions[0].force[2], left, 1e-10);
    close(solution.reactions[1].force[2], -2.0 * p - left, 1e-10);
    close(solution.reactions[2].force[2], -p, 1e-10);
    // The beam moment peaks under the second joist.
    let peak = whole[0].extrema(Q::MomentY).absolute();
    close(peak.x_m, 2.4, 1e-14);
    close(peak.value.abs(), (left * 2.4 + p * 1.2).abs(), 1e-10);
    assert_eq!(
        whole.iter().map(|m| m.member).collect::<Vec<_>>(),
        [0, 1, 2]
    );
    close(
        whole[1].extrema(Q::MomentY).absolute().value.abs(),
        (w * span * span / 8.0).abs(),
        1e-10,
    );
}

/// A push along the beam at a node 0.2 m under its axis is a moment on it.
#[test]
fn a_node_off_the_axis_acts_through_its_arm() {
    let (at, h, depth) = (1.5, 5.0e3, 0.2);
    let mut model = beam(L, member(0, 1), vec![pinned(0, true), pinned(1, false)]);
    model.nodes_m.push([at, 0.0, -depth]);
    let case = LoadCase {
        nodal: vec![nodal(2, [h, 0.0, 0.0])],
        ..LoadCase::default()
    };
    let (solution, whole) = run(&model, &[vec![2]], &case);
    // The moment is (0, 0, -depth) x (h, 0, 0) = (0, -depth h, 0).
    let [before, after] = whole[0].limits(Q::MomentY, at);
    close(after - before, depth * h, 1e-10);
    // Vertical reactions form the opposite couple: L e_x x R e_z = -L R e_y.
    close(solution.reactions[1].force[2], -depth * h / L, 1e-10);
    let [before, after] = whole[0].limits(Q::Axial, at);
    close(before, h, 1e-10);
    small(after, h, 1e-10);
}

#[test]
fn a_jump_reports_both_sides_wherever_the_load_stands() {
    // The first load only adds a cut, so that segment starts are not all zero.
    let moment = 8.0e3;
    for i in 1..200 {
        let at = 0.3 + (L - 0.3) * f64::from(i) / 200.0;
        let s = solve(
            beam(L, member(0, 1), vec![pinned(0, true), pinned(1, false)]),
            &members(vec![
                point(0, 0.3, [0.0; 3]),
                MemberLoad::Point {
                    member: 0,
                    axes: LoadAxes::Member,
                    at_m: at,
                    force_n: [0.0; 3],
                    moment_nm: [0.0, 0.0, moment],
                },
            ]),
        );
        let peak = s.members[0].extrema(Q::MomentZ).maximum;
        assert_eq!(peak.x_m.to_bits(), at.to_bits());
        close(peak.left, moment * at / L, 1e-10);
        close(peak.right, moment * at / L - moment, 1e-10);
    }
}

#[test]
fn a_through_node_must_be_a_separate_node_inside_the_member() {
    let split = |nodes: &[[f64; 3]], through: Vec<Vec<usize>>| {
        let mut model = beam(L, member(0, 1), vec![fixed(0)]);
        model.nodes_m.extend(nodes);
        ThroughMembers::split(&model, &through).map(|(pieces, _)| pieces.members.len())
    };
    let middle = [2.0, 0.0, 0.0];
    assert_eq!(split(&[middle], vec![vec![2]]).unwrap(), 2);
    assert_eq!(split(&[], vec![vec![]]).unwrap(), 1);
    for (nodes, through) in [
        (vec![], vec![]),
        (vec![], vec![vec![7]]),
        (vec![], vec![vec![1]]),
        (vec![[f64::NAN, 0.0, 0.0]], vec![vec![2]]),
        (vec![[0.0, 0.0, 1.0]], vec![vec![2]]),
        (vec![[-0.5, 0.0, 0.0]], vec![vec![2]]),
        (vec![[L, 0.2, 0.0]], vec![vec![2]]),
        (vec![middle], vec![vec![2, 2]]),
        (vec![middle, [2.0, 0.0, 0.4]], vec![vec![2, 3]]),
    ] {
        assert!(
            split(&nodes, through.clone()).is_err(),
            "{nodes:?} {through:?}"
        );
    }

    let mut model = beam(L, member(0, 1), vec![fixed(0)]);
    model.nodes_m.push(middle);
    let (_, names) = ThroughMembers::split(&model, &[vec![2]]).unwrap();
    for load in [
        point(0, L * (1.0 + 1.0e-12), [0.0, 1.0, 0.0]),
        point(0, -1.0e-3, [0.0, 1.0, 0.0]),
        point(1, 1.0, [0.0, 1.0, 0.0]),
        uniform(0, [f64::NAN, 0.0, 0.0]),
    ] {
        assert!(names.case(&members(vec![load])).is_err(), "{load:?}");
    }
}
