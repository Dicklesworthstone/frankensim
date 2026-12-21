---
[package]
edition = "2024"

[dependencies]
fs-plate = { path = "../crates/fs-plate" }
fs-material = { path = "../crates/fs-material" }
---
#![forbid(unsafe_code)]
//! Static diagnostic for the studio cutaway. Solve the planar bridge
//! for both in-plane unit loads at each projected notch, with tied feet held fixed.
//! This does not feed back into the shell or string solver.
use fs_material::sheet::{QuadraticMembrane, SheetMatrix};
use fs_plate::{PlateMesh, shell::plane::PreparedMembrane};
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
fn membrane(gold: bool, thickness: f64) -> SheetMatrix {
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
    let sheet = QuadraticMembrane::new(ey * thickness, ex * thickness, nu, shear * thickness)
        .unwrap();
    // The grain is exactly parallel to y. Permute the two normal axes.
    let &[yy, xy, _, _, xx, _, _, _, g] = sheet.matrix().coefficients();
    SheetMatrix::orthotropic(xx, yy, xy, g).unwrap()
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
    let mesh = PlateMesh::from_unstructured(nodes.iter().map(|p| (p[0], p[1])).collect(), faces)
        .unwrap();
    let mut fixed_axes = vec![[false; 2]; nodes.len()];
    for &i in &fixed {
        fixed_axes[i] = [true; 2];
    }
    let sections = vec![membrane(gold, thickness); mesh.tris.len()];
    let plate = PreparedMembrane::prepare(&mesh, &sections, &fixed_axes, || false).unwrap();
    let mut basis = vec![[0.; 8]; mesh.tris.len()];
    let mut displacement = vec![[0.; 8]; nodes.len() * 2];
    for col in 0..8 {
        let node = loads[col / 2];
        let axis = col % 2;
        let mut forces = vec![[0.; 2]; nodes.len()];
        forces[node][axis] = 1.;
        let field = plate.solve(&forces, || false).unwrap();
        assert!(field.displacement_m[node][axis] > 0.);
        // G0. The applied load and the reactions at both feet must balance.
        let [mut fx, mut fy] = forces[node];
        let mut moment = nodes[node][0] * fy - nodes[node][1] * fx;
        for (i, &[rx, ry]) in field.balance_n.iter().enumerate() {
            if fixed_axes[i][0] {
                fx += rx;
                fy += ry;
                moment += nodes[i][0] * ry - nodes[i][1] * rx;
            } else {
                assert!(rx.abs().max(ry.abs()) < 1e-8);
            }
            for j in 0..2 {
                displacement[2 * i + j][col] = field.displacement_m[i][j] as f32;
            }
        }
        assert!(fx.abs() + fy.abs() + moment.abs() < 1e-8);
        for (row, n) in basis.iter_mut().zip(&field.resultant_n_m) {
            row[col] = (n[1] / thickness) as f32;
        }
    }
    Solution {
        stress: basis,
        displacement,
    }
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
        // The first block holds the original yy stress format in pascals.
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
    let gold_sheet = membrane(true, 1.);
    assert_eq!(gold_sheet.coefficients()[0], gold_sheet.coefficients()[4]);
    for i in 0..8 {
        assert!(gold.stress.iter().any(|row| row[i] > 0.));
        assert!(gold.stress.iter().any(|row| row[i] < 0.));
        assert!(basis.stress.iter().any(|row| row[i] > 0.));
        assert!(basis.stress.iter().any(|row| row[i] < 0.));
    }
}
