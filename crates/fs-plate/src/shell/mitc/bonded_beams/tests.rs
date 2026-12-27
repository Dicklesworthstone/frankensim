//! Oracle: a two-layer glued strip (a light deck board with a metal flat bar under it), whose stretching,
//! bending and shear stiffness follow in closed form from plane sections shared by both layers.
use super::*;
use crate::shell::ShellMesh;
use crate::shell::mitc::{
    ConstraintFrame, MitcBudget, NodalDirectors, ShearShellSection, ShellConstraint, ShellMass, assemble_mitc3p,
    solve_static,
};
use crate::shell::stiffened::BeamSection;
use crate::shell::stiffened::timoshenko::ShearAreas;

const LENGTH: f64 = 0.8;
const WIDTH: f64 = 0.05;
const DECK: (f64, f64, f64, f64) = (0.012, 10e9, 0.6e9, 450.0); // thickness, E along the strip, G through it, density
const BAR: (f64, f64, f64, f64) = (0.006, 70e9, 26e9, 2700.0);
const ARM: f64 = 0.5 * (DECK.0 + BAR.0);
const K: f64 = 5.0 / 6.0;

/// Closed-form stiffnesses of the strip: stretch, bending about its own neutral surface, shear, and the
/// distance of that surface below the deck's mid-surface.
fn theory() -> (f64, f64, f64, f64) {
    let (deck, bar) = (DECK.1 * WIDTH * DECK.0, BAR.1 * WIDTH * BAR.0);
    let bending = (deck * DECK.0 * DECK.0 + bar * BAR.0 * BAR.0) / 12.0 + deck * bar / (deck + bar) * ARM * ARM;
    let shear = K * WIDTH * (DECK.2 * DECK.0 + BAR.2 * BAR.0);
    (deck + bar, bending, shear, bar * ARM / (deck + bar))
}
fn deck(n: usize, clamped: bool, end_frame: ConstraintFrame) -> MitcShellModel {
    let nodes: Vec<[f64; 3]> =
        (0..=n).flat_map(|i| [0.0, WIDTH].map(|y| [LENGTH * i as f64 / n as f64, y, 0.0])).collect();
    let tris = (0..n).flat_map(|i| [[2 * i, 2 * i + 2, 2 * i + 3], [2 * i, 2 * i + 3, 2 * i + 1]]).collect();
    let mesh = ShellMesh::new(nodes, tris).unwrap();
    let directors = NodalDirectors::new(&mesh, vec![[0.0, 0.0, 1.0]; 2 * n + 2], 0.99).unwrap();
    let (h, e, g, rho) = DECK;
    let section = ShearShellSection::from_orthotropic_solid(e, e, 0.0, 0.5 * e, g, g, h, rho, 0.0, K).unwrap();
    let mut supports: Vec<_> = [2 * n, 2 * n + 1]
        .map(|node| ShellConstraint { node, mask: [false; 6], frame: end_frame })
        .into();
    if clamped {
        supports.extend([0, 1].map(|node| ShellConstraint { node, mask: [true; 6], frame: ConstraintFrame::Global }));
    }
    let budget = MitcBudget { max_nodes: mesh.nodes.len(), max_triangles: mesh.tris.len() };
    assemble_mitc3p(&mesh, &directors, &vec![section; 2 * n], &supports, ShellMass::Consistent, budget, 1e-3, || false)
        .unwrap()
}
/// The bar as two half-width members under the strip's edges, so that every cross-section stays level.
fn bar(n: usize) -> Vec<BondedBeam> {
    let (t, e, g, rho) = BAR;
    let (w, area) = (0.5 * WIDTH, 0.5 * WIDTH * t);
    let section = BeamSection { young_pa: e, shear_pa: g, density_kg_m3: rho, area_m2: area,
        iy_m4: area * t * t / 12.0, iz_m4: area * w * w / 12.0, torsion_m4: w * t * t * t / 3.0 };
    let kind = BeamKind::Timoshenko(ShearAreas { y_m2: K * area, z_m2: K * area });
    (0..2 * n)
        .map(|i| BondedBeam {
            beam: ShellBeam { nodes: [i, i + 2], offsets_m: [[0.0, 0.0, -ARM]; 2], section_z: [0.0, 0.0, 1.0], section },
            kind,
        })
        .collect()
}
fn strip(n: usize, clamped: bool) -> MitcShellModel {
    deck(n, clamped, ConstraintFrame::Global).bond_beams(&bar(n), BeamMass::Consistent, || false).unwrap()
}
/// Mean end displacement [x, z] under a unit force shared by the two end nodes along `axis`.
fn end_motion(model: &MitcShellModel, n: usize, axis: usize) -> [f64; 2] {
    let mut force = vec![0.0; 12 * (n + 1)];
    for node in [2 * n, 2 * n + 1] {
        force[6 * node + axis] = 0.5;
    }
    let u = solve_static(model, &force).unwrap();
    [0, 2].map(|c| 0.5 * (u[12 * n + c] + u[12 * n + 6 + c]))
}
fn near(actual: f64, expected: f64, tolerance: f64) {
    assert!((actual / expected - 1.0).abs() < tolerance, "{actual:e} against {expected:e}");
}

#[test]
fn glued_strip_bends_about_its_own_neutral_surface() {
    let (_, bending, shear, _) = theory();
    let expected = LENGTH.powi(3) / (3.0 * bending) + LENGTH / shear;
    let error = |n| (end_motion(&strip(n, true), n, 2)[1] / expected - 1.0).abs();
    let (coarse, fine) = (error(10), error(20));
    assert!(fine < 1e-3 && coarse / fine > 3.5, "second order towards theory: {coarse:e}, {fine:e}");
    // Stiffening the deck about its own mid-surface (EI + E A e^2) is the wrong answer this must reject.
    let (deck, bar) = (DECK.1 * WIDTH * DECK.0, BAR.1 * WIDTH * BAR.0);
    let midplane = (deck * DECK.0 * DECK.0 + bar * BAR.0 * BAR.0) / 12.0 + bar * ARM * ARM;
    assert!(LENGTH.powi(3) / (3.0 * midplane) < 0.5 * end_motion(&strip(20, true), 20, 2)[1]);
}

#[test]
fn shear_flexibility_of_both_layers_carries_the_transverse_force() {
    // Shear-rigid members leave the deck alone to give, so the strip loses part of its shear compliance.
    let n = 20;
    let rigid: Vec<_> = bar(n).into_iter().map(|b| BondedBeam { kind: BeamKind::EulerBernoulli, ..b }).collect();
    let rigid = deck(n, true, ConstraintFrame::Global).bond_beams(&rigid, BeamMass::Consistent, || false).unwrap();
    let gain = end_motion(&strip(n, true), n, 2)[1] - end_motion(&rigid, n, 2)[1];
    assert!(gain > 0.0 && gain < LENGTH / (K * WIDTH * BAR.2 * BAR.0), "{gain:e}");
}

#[test]
fn pulling_the_deck_bends_the_strip_towards_the_bar() {
    let (stretch, bending, _, below) = theory();
    let [along, up] = end_motion(&strip(12, true), 12, 0);
    near(up, -below * LENGTH * LENGTH / (2.0 * bending), 1e-6);
    near(along, LENGTH / stretch + below * below * LENGTH / bending, 1e-6);
    // The sign of the offset matters: the same bar on top bends the strip the other way.
    let above: Vec<_> = bar(12).into_iter()
        .map(|b| BondedBeam { beam: ShellBeam { offsets_m: [[0.0, 0.0, ARM]; 2], ..b.beam }, ..b })
        .collect();
    let above = deck(12, true, ConstraintFrame::Global).bond_beams(&above, BeamMass::Consistent, || false).unwrap();
    near(end_motion(&above, 12, 0)[1], -up, 1e-9);
}

#[test]
fn rigid_motion_costs_no_strain_and_carries_the_whole_mass() {
    let n = 6;
    let model = strip(n, false);
    let quadratic = |a: &fs_sparse::Csr, u: &[f64]| {
        let mut au = vec![0.0; u.len()];
        a.spmv(u, &mut au);
        u.iter().zip(au).map(|(x, y)| x * y).sum::<f64>()
    };
    let (deck, bar) = (DECK.3 * WIDTH * DECK.0 * LENGTH, BAR.3 * WIDTH * BAR.0 * LENGTH);
    let motion = |spin: f64, shift: [f64; 3]| -> Vec<f64> {
        model.mesh.nodes.iter()
            .flat_map(|p| [shift[0] + spin * p[2], shift[1], shift[2] - spin * p[0], 0.0, spin, 0.0])
            .collect()
    };
    let pitch = deck * (LENGTH * LENGTH / 3.0 + DECK.0 * DECK.0 / 12.0)
        + bar * (LENGTH * LENGTH / 3.0 + ARM * ARM + BAR.0 * BAR.0 / 12.0);
    let scale = (0..model.pencil.free).map(|i| model.pencil.k.row(i).1.iter().map(|x| x.abs()).sum::<f64>()).fold(0.0, f64::max);
    for (u, inertia) in [(motion(0.0, [1.0, 0.0, 0.0]), deck + bar), (motion(0.0, [0.0, 0.0, 1.0]), deck + bar), (motion(1.0, [0.0; 3]), pitch)] {
        near(quadratic(&model.pencil.m, &u), inertia, 1e-10);
        assert!(quadratic(&model.pencil.k, &u).abs() < 1e-12 * scale);
    }
    // A push along the strip acts below the deck, by the bar's share of the weight times its arm.
    let load = model.body_acceleration.full_load([2.0, 0.0, 0.0]).unwrap();
    near(load.iter().step_by(6).sum(), 2.0 * (deck + bar), 1e-10);
    near(load.iter().skip(4).step_by(6).sum(), -2.0 * bar * ARM, 1e-10);
}

#[test]
fn slender_strip_rings_at_the_composite_beam_frequency() {
    let n = 24;
    let model = strip(n, true);
    let modes = fs_modal::eigh_gen_dense(&model.pencil.k.to_dense(), &model.pencil.m.to_dense(), model.pencil.free).unwrap();
    let (_, bending, _, _) = theory();
    let line_mass = WIDTH * (DECK.3 * DECK.0 + BAR.3 * BAR.0);
    let omega = 1.875_104_068_711_961_f64.powi(2) / (LENGTH * LENGTH) * (bending / line_mass).sqrt();
    near(modes[0].lambda.sqrt(), omega, 5e-3);
}

#[test]
fn oblique_support_axes_do_not_change_the_answer_and_bad_beams_are_refused() {
    let (s, c) = (0.6, 0.8);
    let turned = ConstraintFrame::Local([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]);
    let n = 8;
    let model = deck(n, true, turned).bond_beams(&bar(n), BeamMass::Consistent, || false).unwrap();
    for axis in [0, 2] {
        let (a, b) = (end_motion(&model, n, axis), end_motion(&strip(n, true), n, axis));
        a.iter().zip(b).for_each(|(a, b)| near(*a, b, 1e-9));
    }
    let bond = |change: fn(&mut ShellBeam)| {
        let mut beams = bar(n);
        change(&mut beams[3].beam);
        deck(n, true, ConstraintFrame::Global).bond_beams(&beams, BeamMass::Consistent, || false)
    };
    assert!(bond(|_| ()).is_ok());
    for change in [(|b| b.nodes = [4, 4]) as fn(&mut ShellBeam), |b| b.nodes[1] = 999, |b| b.offsets_m[0][2] = f64::NAN,
        |b| b.section.area_m2 = 0.0, |b| b.section_z = [1.0, 0.0, 0.0]] {
        assert!(bond(change).is_err());
    }
    assert!(matches!(deck(n, true, turned).bond_beams(&bar(n), BeamMass::Consistent, || true), Err(PlateError::Cancelled)));
}
