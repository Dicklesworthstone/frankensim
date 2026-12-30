//! How far a held part bends under a load, and how large the stress in it gets.
//!
//! One linear solve on each of the two meshes. The strain of a ten-node tetrahedron with straight edges is linear, so its
//! values at the corners are exact for the element, and each corner takes the mean of the elements around it. Where a face is
//! held, and at a sharp inner edge, the stress of an ideal elastic solid has no upper limit, and a finer mesh only finds more
//! of it. So the stress near the held faces is told apart from the rest, and a stress that keeps growing is not settled.

use fs_solid::linear3::tet10::tet10_point;
use fs_sparse::LdltOptions;

use super::solid::{Material, Meshes, Model, Side, Why, why};
use super::vibration::farthest;

/// Standard gravity [m/s^2].
pub(super) const GRAVITY: f64 = 9.806_65;
/// A stress that the finer mesh changes by more than this share is not settled.
const SETTLED: f64 = 0.1;

#[derive(Debug, Clone, Copy)]
pub(super) struct Push {
    /// A force [N] spread evenly over the flat faces in a plane. None: the weight of the part.
    pub(super) force: Option<(f64, Side)>,
    /// A unit vector.
    pub(super) way: [f64; 3],
}

/// A von Mises stress [Pa].
#[derive(Debug, Clone, Copy)]
pub(super) struct Peak {
    pub(super) pascal: f64,
    pub(super) at: [f64; 3],
    /// The largest one of the coarser mesh.
    pub(super) coarser: f64,
}

impl Peak {
    /// By what share the finer mesh changed it.
    pub(super) fn change(&self) -> f64 {
        self.pascal / self.coarser - 1.0
    }

    pub(super) fn settled(&self) -> bool {
        self.change().abs() <= SETTLED
    }
}

#[derive(Debug, Clone)]
pub(super) struct Bends {
    /// Where it moves farthest [m], and how [m].
    pub(super) at: [f64; 3],
    pub(super) moves: [f64; 3],
    pub(super) far: f64,
    /// The farthest movement on the coarser mesh.
    pub(super) coarser: f64,
    /// The largest stress farther than `clear` from the held faces, and nearer to them.
    pub(super) away: Option<Peak>,
    pub(super) near: Option<Peak>,
    /// [m]
    pub(super) clear: f64,
}

/// The displacement of every node [m].
fn moves(model: &Model, pushes: &[Push]) -> Result<Vec<[f64; 3]>, Why> {
    const EXPORT: &str = "export the part with a coarser or finer tolerance";
    let mut force = vec![[0.0; 3]; model.nodes.len()];
    let mut add = |node: usize, newtons: f64, way: [f64; 3]| {
        for axis in 0..3 {
            force[node][axis] += newtons * way[axis];
        }
    };
    for push in pushes {
        match push.force {
            None => {
                for (node, mass) in model.carries.iter().enumerate() {
                    add(node, GRAVITY * mass, push.way);
                }
            }
            // An even pressure on a quadratic triangle acts on the middles of its edges alone, a third on each.
            Some((newtons, side)) => {
                let whole: f64 = model.facets_on(side).map(|facet| model.area(facet)).sum();
                for facet in model.facets_on(side) {
                    let part = newtons * model.area(facet) / (3.0 * whole);
                    for middle in &facet[3..] {
                        add(*middle, part, push.way);
                    }
                }
            }
        }
    }
    let k = &model.assembly.stiffness;
    let free = &model.assembly.free_dofs;
    let force: Vec<f64> = free.iter().map(|dof| force[dof / 3][dof % 3]).collect();
    let factor = model
        .plan
        .factor(k, &LdltOptions::default())
        .map_err(|error| why(format!("its stiffness cannot be solved: {error}"), EXPORT))?;
    let found = factor.solve(&force);
    let (mut left, mut whole) = (0.0_f64, 0.0_f64);
    for (row, asked) in force.iter().enumerate() {
        let (columns, values) = k.row(row);
        let held: f64 = columns.iter().zip(values).map(|(c, v)| v * found[*c]).sum();
        let scale: f64 = columns
            .iter()
            .zip(values)
            .map(|(c, v)| (v * found[*c]).abs())
            .sum();
        left = left.max((held - asked).abs());
        whole = whole.max(scale);
    }
    if !(left <= 1e-9 * whole) {
        return Err(why("its stiffness was not solved closely enough", EXPORT));
    }
    let mut moves = vec![[0.0; 3]; model.nodes.len()];
    for (value, dof) in found.iter().zip(free) {
        moves[dof / 3][dof % 3] = *value;
    }
    Ok(moves)
}

/// The von Mises stress [Pa] at every corner of a tetrahedron, zero at the other nodes.
fn stresses(model: &Model, material: &Material, moves: &[[f64; 3]]) -> Result<Vec<f64>, Why> {
    let nu = material.poisson;
    let shear = material.modulus / (2.0 * (1.0 + nu));
    let bulk = 2.0 * shear * nu / (1.0 - 2.0 * nu);
    let mut sums = vec![([[0.0; 3]; 3], 0.0); model.nodes.len()];
    let volumes = &model.assembly.element_volumes_m3;
    for (element, (tet, volume)) in model.tets.iter().zip(volumes).enumerate() {
        let at = tet.map(|node| model.nodes[node]);
        for corner in 0..4 {
            let mut here = [0.0; 4];
            here[corner] = 1.0;
            let point = tet10_point(at, here, f64::MIN_POSITIVE, element, corner);
            let point = point.map_err(|error| why(error, "export the part again"))?;
            let mut slope = [[0.0; 3]; 3];
            for (node, gradient) in tet.iter().zip(&point.gradients) {
                for (row, moved) in slope.iter_mut().zip(moves[*node]) {
                    for (cell, along) in row.iter_mut().zip(gradient) {
                        *cell += moved * along;
                    }
                }
            }
            let swelling = slope[0][0] + slope[1][1] + slope[2][2];
            let (sum, weight) = &mut sums[tet[corner]];
            for i in 0..3 {
                for j in 0..3 {
                    let even = if i == j { bulk * swelling } else { 0.0 };
                    sum[i][j] += volume * (even + shear * (slope[i][j] + slope[j][i]));
                }
            }
            *weight += volume;
        }
    }
    let mises = |(sum, weight): ([[f64; 3]; 3], f64)| {
        if weight == 0.0 {
            return 0.0;
        }
        let s = sum.map(|row| row.map(|x| x / weight));
        let apart =
            (s[0][0] - s[1][1]).powi(2) + (s[1][1] - s[2][2]).powi(2) + (s[2][2] - s[0][0]).powi(2);
        let across = s[0][1].powi(2) + s[1][2].powi(2) + s[2][0].powi(2);
        (0.5 * apart + 3.0 * across).sqrt()
    };
    Ok(sums.into_iter().map(mises).collect())
}

/// The node with the largest stress farther than `clear` from every node that is held, and the one nearer to them.
fn peaks(model: &Model, stress: &[f64], clear: f64) -> [Option<usize>; 2] {
    let near = |node: usize| {
        let p = model.nodes[node];
        model.still.iter().any(|held| {
            let q = model.nodes[*held];
            (0..3).map(|k| (p[k] - q[k]).powi(2)).sum::<f64>() <= clear * clear
        })
    };
    let mut found: [Option<usize>; 2] = [None; 2];
    for (node, value) in stress.iter().enumerate() {
        let above =
            |most: Option<usize>| *value > most.map_or(0.0, |most| stress[most]) * (1.0 + 1e-6);
        if above(found[0]) || above(found[1]) {
            let place = usize::from(near(node));
            if above(found[place]) {
                found[place] = Some(node);
            }
        }
    }
    found
}

/// What the part does under all pushes together.
pub(super) fn bends(meshes: &Meshes, material: &Material, pushes: &[Push]) -> Result<Bends, Why> {
    let clear = meshes.apart[0];
    let ask = |model: &Model| -> Result<_, Why> {
        let moves = moves(model, pushes)?;
        let stress = stresses(model, material, &moves)?;
        let peaks = peaks(model, &stress, clear).map(|node| node.map(|node| (node, stress[node])));
        Ok((moves, peaks))
    };
    let (slack, coarser) = ask(&meshes.coarse)?;
    let (moves, finer) = ask(&meshes.fine)?;
    let peak = |place: usize| {
        let ((node, pascal), (_, coarser)) = finer[place].zip(coarser[place])?;
        Some(Peak {
            pascal,
            at: meshes.fine.nodes[node],
            coarser,
        })
    };
    let (most, far) = farthest(&moves);
    Ok(Bends {
        at: meshes.fine.nodes[most],
        moves: moves[most],
        far,
        coarser: farthest(&slack).1,
        away: peak(0),
        near: peak(1),
        clear,
    })
}

#[cfg(test)]
mod tests {
    use super::super::solid::tests::{STEEL, bar, meshes};
    use super::*;

    const DOWN: [f64; 3] = [0.0, 0.0, -1.0];

    /// Without sideways strain the pull is the same everywhere, F / A, and the free end moves by F L / E A. A straight
    /// movement lies in every mesh, so both give it to rounding.
    #[test]
    fn a_pulled_bar_stretches_evenly() {
        let end = Side { axis: 0, at: 0.03 };
        let meshes = meshes(
            &bar([0.03, 0.01, 0.01]),
            &STEEL,
            &[Side { axis: 0, at: 0.0 }],
        );
        let pull = Push {
            force: Some((1000.0, end)),
            way: [1.0, 0.0, 0.0],
        };
        let found = bends(&meshes, &STEEL, &[pull]).unwrap_or_else(|why| panic!("{}", why.what));
        let exact = 1000.0 * 0.03 / (200e9 * 1e-4);
        assert!((found.far / exact - 1.0).abs() < 1e-8, "{found:?}");
        assert!((found.coarser / exact - 1.0).abs() < 1e-8 && found.at[0] == 0.03);
        assert!((found.moves[0] / exact - 1.0).abs() < 1e-8);
        for peak in [found.away.unwrap(), found.near.unwrap()] {
            assert!((peak.pascal / 1e7 - 1.0).abs() < 1e-6, "{peak:?}");
            assert!(peak.settled());
        }
        // Two pushes add up.
        let twice =
            bends(&meshes, &STEEL, &[pull, pull]).unwrap_or_else(|why| panic!("{}", why.what));
        assert!((twice.far / exact - 2.0).abs() < 1e-8, "{twice:?}");
    }

    /// Hung by its upper face it stretches by rho g L^2 / 2 E, and rho g L pulls at the top.
    #[test]
    fn a_hanging_bar_carries_its_own_weight() {
        let body = bar([0.01, 0.01, 0.03]);
        let meshes = meshes(&body, &STEEL, &[Side { axis: 2, at: 0.03 }]);
        let weight = Push {
            force: None,
            way: DOWN,
        };
        let found = bends(&meshes, &STEEL, &[weight]).unwrap_or_else(|why| panic!("{}", why.what));
        let pull = 7800.0 * GRAVITY * 0.03;
        assert!(
            (found.far / (pull * 0.03 / (2.0 * 200e9)) - 1.0).abs() < 1e-7,
            "{found:?}"
        );
        let near = found.near.unwrap();
        assert!(
            (near.pascal / pull - 1.0).abs() < 1e-6 && near.at[2] == 0.03,
            "{near:?}"
        );
        // Farther down it carries only what hangs below.
        let away = found.away.unwrap();
        assert!(
            (away.pascal / (pull * away.at[2] / 0.03) - 1.0).abs() < 1e-6,
            "{away:?}"
        );
        assert!(0.03 - away.at[2] > found.clear, "{away:?}");
    }

    /// 100 N across the end of a bar of 100 x 10 x 10 mm: F L^3 / 3 E I by thin-beam theory is 0.2 mm. By polynomials up
    /// to the fourteenth degree the farthest corner moves by 0.2007 mm. Away from the held end the stress is F x / W with
    /// x the distance from the load.
    #[test]
    fn a_bar_bends_as_beam_theory_says() {
        let steel = Material {
            poisson: 0.29,
            ..STEEL
        };
        let meshes = meshes(
            &bar([0.1, 0.01, 0.01]),
            &steel,
            &[Side { axis: 0, at: 0.0 }],
        );
        let end = Side { axis: 0, at: 0.1 };
        let push = Push {
            force: Some((100.0, end)),
            way: DOWN,
        };
        let found = bends(&meshes, &steel, &[push]).unwrap_or_else(|why| panic!("{}", why.what));
        let off = found.far / 2.007e-4 - 1.0;
        assert!((-0.02..1e-3).contains(&off), "{off}: {found:?}");
        assert!(
            found.coarser < found.far && found.moves[2] < 0.0,
            "{found:?}"
        );
        let away = found.away.unwrap();
        let beam = 100.0 * (0.1 - away.at[0]) / (0.01_f64.powi(3) / 6.0);
        assert!((away.pascal / beam - 1.0).abs() < 0.08, "{beam}: {away:?}");
        assert!(away.at[0] > found.clear && away.at[0] < 0.03, "{away:?}");
        assert!(found.near.unwrap().pascal > away.pascal, "{found:?}");
    }
}
