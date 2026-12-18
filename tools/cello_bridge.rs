---
[package]
edition = "2024"
---
#![forbid(unsafe_code)]
//! Static diagnostic for the studio cutaway. Solve the planar bridge
//! for both in-plane unit loads at each projected notch, with tied feet held fixed.
//! This does not feed back into the shell or string solver.
use std::{
    env,
    fs::File,
    io::{self, Write},
};

const SHELL: &str = include_str!(
    "../data/instruments/geometry/cello-castelbarco-1697-shell/shell-assembly-h12.5-outline-r24-bem.tsv"
);
const ASSEMBLY: &str = include_str!(
    "../data/instruments/geometry/cello-castelbarco-1697-shell/cello-quartet.assembly"
);
const MAPLE: &str = include_str!(
    "../data/matdb/seed-v1/violin-maple-sycamore-sonderegger2013-shell/properties.tsv"
);
const GOLD: &str = include_str!("../data/matdb/seed-v1/gold-14k-px0314/properties.tsv");
type Point = [f64; 2];

fn scalar(card: &str, key: &str) -> f64 {
    let mut rows = card.lines().map(|s| s.split('\t').collect::<Vec<_>>());
    rows.find(|r| r[0] == "scalar" && r[3] == key).unwrap()[4]
        .parse()
        .unwrap()
}

// The shell's first material axis is +Y (along the bridge), second
// across the grain. Engineering shear, plane stress, SI units.
fn modulus(gold: bool) -> [[f64; 3]; 3] {
    let (ey, ex, nu, shear) = if gold {
        let e = scalar(GOLD, "young_modulus");
        let nu = scalar(GOLD, "poisson_ratio");
        (e, e, nu, e / (2. * (1. + nu)))
    } else {
        (
            scalar(MAPLE, "young_modulus_1"),
            scalar(MAPLE, "young_modulus_2"),
            scalar(MAPLE, "poisson_ratio_12"),
            scalar(MAPLE, "shear_modulus_12"),
        )
    };
    let d = 1. - nu * nu * ex / ey;
    [
        [ex / d, nu * ex / d, 0.],
        [nu * ex / d, ey / d, 0.],
        [0., 0., shear],
    ]
}

fn triangle([[x, y], [u, v], [s, t]]: [Point; 3]) -> (f64, [[f64; 6]; 3]) {
    let det = (u - x) * (t - y) - (v - y) * (s - x);
    assert!(det.abs() > 1e-14);
    let mut b = [[0.; 6]; 3];
    for (i, (dx, dy)) in [(v - t, s - u), (t - y, x - s), (y - v, u - x)]
        .into_iter()
        .enumerate()
    {
        b[0][2 * i] = dx / det;
        b[1][2 * i + 1] = dy / det;
        b[2][2 * i] = dy / det;
        b[2][2 * i + 1] = dx / det;
    }
    (det.abs() / 2., b)
}

struct Solution {
    stress: Vec<[f32; 8]>,
    displacement: Vec<[f32; 8]>,
}

fn solve(gold: bool) -> Solution {
    let mut rows = SHELL
        .lines()
        .skip_while(|s| !s.starts_with("component\tbridge\t"));
    let head = rows.next().unwrap().split_whitespace().collect::<Vec<_>>();
    assert_eq!(head[2], "maple");
    let thickness: f64 = head[3].parse().unwrap();
    let mut nodes = Vec::<Point>::new();
    let mut faces = Vec::<[usize; 3]>::new();
    let mut fixed = vec![];
    while let Some(line) = rows.next() {
        let r = line.split_whitespace().collect::<Vec<_>>();
        match r[0] {
            "region" => {
                assert!(r[1].parse::<f64>().unwrap() == 0. && r[2].parse::<f64>().unwrap() == 1.)
            }
            "node" => nodes.push([r[1].parse().unwrap(), r[2].parse().unwrap()]),
            "tri" => faces.push(std::array::from_fn(|i| r[i + 1].parse().unwrap())),
            "tie" if r[2] == "bridge" => {
                let row = rows.nth(1).unwrap();
                fixed.extend(
                    row.split_whitespace()
                        .skip(1)
                        .map(|s| s.parse::<usize>().unwrap()),
                );
            }
            _ => (),
        }
    }
    assert_eq!((nodes.len(), faces.len(), fixed.len()), (463, 723, 8));
    let loads: Vec<_> = ASSEMBLY
        .lines()
        .filter(|s| s.starts_with("bridge "))
        .map(|s| {
            let mut xy = s
                .split_whitespace()
                .skip(1)
                .map(|x| x.parse::<f64>().unwrap());
            let (x, y) = (xy.next().unwrap(), xy.next().unwrap());
            let distance = |p: Point| (p[0] - x).powi(2) + (p[1] - y).powi(2);
            let (i, p) = nodes
                .iter()
                .enumerate()
                .min_by(|a, b| distance(*a.1).total_cmp(&distance(*b.1)))
                .unwrap();
            assert!(distance(*p) < 0.003_f64.powi(2));
            i
        })
        .collect();
    assert_eq!(loads.len(), 4);
    let n = nodes.len() * 2;
    let mut k = vec![vec![0.; n]; n];
    let d = modulus(gold);
    let mut stresses = vec![];
    for &face in &faces {
        let (area, b) = triangle(face.map(|i| nodes[i]));
        let dof: [usize; 6] = std::array::from_fn(|i| 2 * face[i / 2] + i % 2);
        let db: [[f64; 6]; 3] =
            d.map(|row| std::array::from_fn(|j| (0..3).map(|i| row[i] * b[i][j]).sum()));
        for (i, &a) in dof.iter().enumerate() {
            for (j, &c) in dof.iter().enumerate() {
                k[a][c] += area * thickness * (0..3).map(|q| b[q][i] * db[q][j]).sum::<f64>();
            }
        }
        stresses.push((dof, db[1]));
    }
    let mut l = k.clone();
    for node in &fixed {
        for j in [2 * node, 2 * node + 1] {
            for row in &mut l {
                row[j] = 0.;
            }
            l[j].fill(0.);
            l[j][j] = 1.;
        }
    }
    // One 926-DOF Cholesky factorization for all eight right-hand sides.
    for i in 0..n {
        for j in 0..=i {
            let v = l[i][j] - dot(&l[i][..j], &l[j][..j]);
            l[i][j] = if i == j {
                assert!(v > 0.);
                v.sqrt()
            } else {
                v / l[j][j]
            };
        }
    }
    let mut basis = vec![[0.; 8]; faces.len()];
    let mut displacement = vec![[0.; 8]; n];
    for col in 0..8 {
        let node = loads[col / 2];
        let axis = col % 2;
        let dof_index = 2 * node + axis;
        let mut u = vec![0.; n];
        u[dof_index] = 1.;
        for i in 0..n {
            u[i] = (u[i] - dot(&l[i][..i], &u[..i])) / l[i][i];
        }
        for i in (0..n).rev() {
            u[i] = (u[i] - ((i + 1)..n).map(|j| l[j][i] * u[j]).sum::<f64>()) / l[i][i];
        }
        // G0. Reactions plus applied load must balance in force and moment.
        let (mut fx, mut fy, mut moment) = if axis == 0 {
            (1., 0., -nodes[node][1])
        } else {
            (0., 1., nodes[node][0])
        };
        for (i, row) in k.iter().enumerate() {
            let f = dot(row, &u);
            if !fixed.contains(&(i / 2)) {
                assert!((f - if i == dof_index { 1. } else { 0. }).abs() < 1e-8);
            } else if i % 2 == 0 {
                fx += f;
                moment -= nodes[i / 2][1] * f;
            } else {
                fy += f;
                moment += nodes[i / 2][0] * f;
            }
        }
        assert!(fx.abs() + fy.abs() + moment.abs() < 1e-8);
        assert!(u[dof_index] > 0.);
        for (i, value) in u.iter().enumerate() {
            displacement[i][col] = *value as f32;
        }
        for (i, (dof, row)) in stresses.iter().enumerate() {
            basis[i][col] = dot(row, &dof.map(|j| u[j])) as f32;
        }
    }
    Solution {
        stress: basis,
        displacement,
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn main() -> io::Result<()> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let (path, gold) = match args.as_slice() {
        [path] if path != "--gold" => (path, false),
        [path, flag] if path != "--gold" && flag == "--gold" => (path, true),
        _ => return Err(io::Error::other("usage: cello_bridge OUTPUT [--gold]")),
    };
    let basis = solve(gold);
    let mut out = File::create_new(path)?;
    // Identical meshes, different constitutive laws and stress bases.
    out.write_all(if gold { b"BRGA" } else { b"BRG2" })?;
    for (tag, rows) in [
        (b"".as_slice(), basis.stress),
        (b"DSP1", basis.displacement),
    ] {
        // Append X,Y compliances (metres per newton) in solver node order.
        // Keep the original stress block byte-identical.
        out.write_all(tag)?;
        for row in rows {
            for x in row {
                out.write_all(&x.to_le_bytes())?;
            }
        }
    }
    Ok(())
}

#[test]
fn g1_affine_strain_and_rigid_rotation() {
    let pts = [[0.01, 0.04], [0.06, 0.07], [0.02, 0.09]];
    let (_, b) = triangle(pts);
    let u = pts
        .map(|[x, y]| [0.3 * x - 2. * y, 2. * x - 0.1 * y])
        .concat();
    for (row, want) in b.iter().zip([0.3, -0.1, 0.]) {
        assert!((dot(row, &u) - want).abs() < 1e-12);
    }
}

#[test]
fn g0_balanced_bridge() {
    let basis = solve(false);
    let gold = solve(true);
    assert_ne!(basis.stress, gold.stress);
    assert_ne!(basis.displacement, gold.displacement);
    for solution in [&basis, &gold] {
        assert_eq!(solution.displacement.len(), 2 * 463);
        assert_eq!(
            solution
                .displacement
                .chunks_exact(2)
                .filter(|node| node.iter().flatten().all(|x| *x == 0.))
                .count(),
            8
        );
    }
    assert_eq!(modulus(true)[0][0], modulus(true)[1][1]);
    for i in 0..8 {
        assert!(gold.stress.iter().any(|row| row[i] > 0.));
        assert!(gold.stress.iter().any(|row| row[i] < 0.));
        assert!(basis.stress.iter().any(|row| row[i] > 0.));
        assert!(basis.stress.iter().any(|row| row[i] < 0.));
    }
}
