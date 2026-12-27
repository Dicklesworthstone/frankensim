//! Closed-form, metamorphic and refusal tests of the linear 3-D frame.
//!
//! Every expected number is a hand formula written out in the test. None of
//! them was read back from the solver.

mod classification;
mod statics;
mod through;

use fs_solid::frame3d::{
    BeamKind, BeamSection, ClassificationPolicy, DeclaredScales, EndDof, Frame3d, Frame3dModel,
    LoadAxes, LoadCase, Member, MemberLoad, NodalLoad, RIGID_END, ShearAreas, StaticOutcome,
    Support, TerminationClass,
};

pub const E: f64 = 200.0e9;
pub const G: f64 = 77.0e9;
pub const A: f64 = 6.0e-3;
pub const IY: f64 = 1.5e-5;
pub const IZ: f64 = 4.0e-5;
pub const J: f64 = 3.0e-7;
/// Shear areas along y and z.
pub const AS: [f64; 2] = [2.5e-3, 4.0e-3];

pub const FREE_ROTATIONS: [EndDof; 6] = [
    EndDof::Rigid,
    EndDof::Rigid,
    EndDof::Rigid,
    EndDof::Rigid,
    EndDof::Released,
    EndDof::Released,
];

pub const SCALES: DeclaredScales = DeclaredScales {
    length_m: 3.0,
    force_n: 1.0e4,
    rotation_rad: 1.0,
};

pub const POLICY: ClassificationPolicy = ClassificationPolicy {
    rank_band: [1e-14, 1e-13],
    null_residual_tol: 5e-15,
    response_tol: 1e-6,
    soft_stiffness: 1e-3,
    symmetry_tol: 1e-10,
    allow_2x2: true,
};

pub fn section() -> BeamSection {
    BeamSection {
        young_pa: E,
        shear_pa: G,
        density_kg_m3: 7850.0,
        area_m2: A,
        iy_m4: IY,
        iz_m4: IZ,
        torsion_m4: J,
    }
}

pub fn member(i: usize, j: usize) -> Member {
    Member {
        nodes: [i, j],
        offsets_m: [[0.0; 3]; 2],
        section: section(),
        kind: BeamKind::EulerBernoulli,
        section_z: [0.0, 0.0, 1.0],
        ends: [RIGID_END; 2],
    }
}

pub fn shear_flexible() -> BeamKind {
    BeamKind::Timoshenko(ShearAreas {
        y_m2: AS[0],
        z_m2: AS[1],
    })
}

pub fn fixed(node: usize) -> Support {
    Support {
        node,
        fixed: [true; 6],
    }
}

/// Transverse supports only about the bending axis: a simple support that also
/// holds torsion, so that a single beam stands on its own.
pub fn pinned(node: usize, axial: bool) -> Support {
    Support {
        node,
        fixed: [axial, true, true, true, false, false],
    }
}

/// One member on the x axis from 0 to `length`.
pub fn beam(length: f64, member: Member, supports: Vec<Support>) -> Frame3dModel {
    Frame3dModel {
        nodes_m: vec![[0.0; 3], [length, 0.0, 0.0]],
        members: vec![member],
        supports,
        springs: vec![],
    }
}

pub fn uniform(member: usize, force_n_per_m: [f64; 3]) -> MemberLoad {
    MemberLoad::Uniform {
        member,
        axes: LoadAxes::Member,
        from_m: 0.0,
        to_m: None,
        force_n_per_m,
    }
}

pub fn point(member: usize, at_m: f64, force_n: [f64; 3]) -> MemberLoad {
    MemberLoad::Point {
        member,
        axes: LoadAxes::Member,
        at_m,
        force_n,
        moment_nm: [0.0; 3],
    }
}

pub fn nodal(node: usize, force_n: [f64; 3]) -> NodalLoad {
    NodalLoad {
        node,
        force_n,
        moment_nm: [0.0; 3],
    }
}

pub fn members(loads: Vec<MemberLoad>) -> LoadCase {
    LoadCase {
        member: loads,
        ..LoadCase::default()
    }
}

pub fn solve_with(
    model: Frame3dModel,
    case: &LoadCase,
    policy: &ClassificationPolicy,
) -> StaticOutcome {
    let frame = Frame3d::new(model).expect("the test model is valid");
    let analysis = frame
        .analyze(&SCALES, policy)
        .expect("the test model is analyzed");
    analysis.solve(case).expect("the test case is valid")
}

pub fn solve(model: Frame3dModel, case: &LoadCase) -> fs_solid::frame3d::FrameSolution {
    solve_stiff(model, case, 1.0)
}

/// Solve a frame that has a member `stiffer` times as stiff as the others. A force is a stiffness
/// times a difference of displacements, so rounding leaves that much more of it unbalanced.
pub fn solve_stiff(
    model: Frame3dModel,
    case: &LoadCase,
    stiffer: f64,
) -> fs_solid::frame3d::FrameSolution {
    let outcome = solve_with(model, case, &POLICY);
    assert!(
        matches!(outcome.class, TerminationClass::Converged),
        "expected a converged frame, got {:?}",
        outcome.class
    );
    let solution = outcome.solution.expect("a converged frame has a response");
    // These hold for every solved case in this file, whatever it tests.
    assert!(
        solution.balance.force_error < 1e-12 * stiffer,
        "{:?}",
        solution.balance
    );
    assert!(
        solution.balance.moment_error < 1e-12 * stiffer,
        "{:?}",
        solution.balance
    );
    assert!(
        solution.energy.error < 1e-10 * stiffer,
        "{:?}",
        solution.energy
    );
    for response in &solution.members {
        assert!(
            response.closure[0] < 1e-10 * stiffer,
            "forces do not close: {response:?}"
        );
        assert!(
            response.closure[1] < 1e-9,
            "displacements do not close: {response:?}"
        );
    }
    solution
}

#[track_caller]
pub fn close(actual: f64, expected: f64, tolerance: f64) {
    let error = (actual - expected).abs() / expected.abs().max(f64::MIN_POSITIVE);
    assert!(
        error <= tolerance,
        "{actual:.16e} is not {expected:.16e} within {tolerance:e} (relative error {error:e})"
    );
}

#[track_caller]
pub fn small(actual: f64, scale: f64, tolerance: f64) {
    assert!(
        actual.abs() <= tolerance * scale,
        "{actual:e} is not negligible against {scale:e}"
    );
}
