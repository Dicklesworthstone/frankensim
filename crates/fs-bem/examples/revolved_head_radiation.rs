//! Bake `crates/fs-vkplate/data/head-radiation-closed-cylinder-<depth>.tsv`:
//! the dimensionless exterior loading `zhat_rs(ka) = Z_rs / (rho c a^2)` of
//! clamped-membrane shapes `J_m(j_mn r) cos(m theta)` on a unit disk that
//! closes one end of a rigid cylinder standing free in the gas: a drum, a
//! diaphragm on its can, a hatch on a tank. In
//! `membrane_head_radiation.rs`, which has the same format, an infinite wall
//! surrounds the disk; here sound passes round the rim.
//!
//! `fs_bem::revolved_radiation` solves every angular order on the cylinder's
//! outline. The resistance is the far sound's, which has no rounding floor at
//! small ka. Written into the table: diagonal samples at every geometric
//! midpoint of the ka grid, from which fs-vkplate measures its interpolation
//! error, and the largest change of a diagonal between two outlines, the finer
//! cut twice as fine.
//!
//! Run: `cargo run --release -p fs-bem --example revolved_head_radiation -- OUT.tsv DEPTH_IN_RADII`

use fs_bem::revolved_radiation::{Motion, RevolvedBody};
use std::f64::consts::PI;
use std::fmt::Write as _;

const TABLE_FORMAT: &str = "frankensim.vkplate-head-radiation.v1";
const ROUTE: &str = "closed-body-of-revolution";
const GEOMETRY: &str = "unit-disk-closing-rigid-cylinder";
const MODE_SET: &str = "clamped-membrane-bessel";
// The mode set and the ka grid of the planar table.
const ZERO_LIMIT: f64 = 20.0;
const KA_MIN: f64 = 0.02;
const PER_DECADE: usize = 20;
const KA_STEP: f64 = 0.2;
const KA_MAX: f64 = 12.0;
/// Largest relative change of a resistance between the two outlines for it to
/// count as resolved.
const RESOLVED_CHANGE: f64 = 0.05;

#[path = "../../fs-math/src/special/disk_modes.rs"]
mod disk_modes;
use disk_modes::ModeShape as Shape;

/// `[frequency][mode r][mode s]`, `(Re Z, Im Z)`, zero across families.
type Loads = Vec<Vec<Vec<(f64, f64)>>>;

fn solve(modes: &[Shape], depth: f64, ka: &[f64], refinement: usize) -> (Loads, String) {
    let outline = [(0.0, -depth), (1.0, -depth), (1.0, 0.0), (0.0, 0.0)];
    let body = RevolvedBody::new(&outline, KA_MAX, refinement).unwrap_or_else(|e| panic!("{e}"));
    let top = modes.iter().map(|s| s.m).max().unwrap_or(0);
    let members: Vec<Vec<usize>> =
        (0..=top).map(|m| (0..modes.len()).filter(|&i| modes[i].m == m).collect()).collect();
    let motions: Vec<Motion> = members
        .iter()
        .enumerate()
        .map(|(order, members)| Motion {
            order,
            shapes: members
                .iter()
                .map(|&i| {
                    body.nodes()
                        .iter()
                        .map(|p| if p.normal[1] == 1.0 { modes[i].value(p.radius, 0.0, false) } else { 0.0 })
                        .collect()
                })
                .collect(),
        })
        .collect();
    // The nodes' own area of the disk: an outline whose cap were missed would show here.
    let cap: f64 = body.nodes().iter().filter(|p| p.normal[1] == 1.0).map(|p| p.area).sum();
    assert!((cap / PI - 1.0).abs() < 1e-12, "the disk's area is {cap}");
    let started = std::time::Instant::now();
    let (mut asymmetry, mut defect) = (0.0f64, 0.0f64);
    let mut out = vec![];
    for (i, &k) in ka.iter().enumerate() {
        let loads = body.loads(k, &motions).unwrap_or_else(|e| panic!("{e}"));
        let mut z = vec![vec![(0.0, 0.0); modes.len()]; modes.len()];
        for (load, members) in loads.iter().zip(&members) {
            let n = members.len();
            let largest = load.impedance.iter().fold(0.0f64, |a, z| a.max(z.abs()));
            defect = defect.max(load.power_defect);
            for (a, &r) in members.iter().enumerate() {
                for (b, &s) in members.iter().enumerate() {
                    let (x, y) = (load.impedance[a * n + b], load.impedance[b * n + a]);
                    asymmetry = asymmetry.max((x - y).abs() / largest);
                    let (low, high) = (a.min(b), a.max(b));
                    z[r][s] = (load.resistance[low * n + high], 0.5 * (x.im + y.im));
                }
            }
        }
        out.push(z);
        if i % 20 == 0 {
            eprintln!("  refinement {refinement}: ka {k:.3}, {:.1} s", started.elapsed().as_secs_f64());
        }
    }
    let line = format!(
        "refinement {refinement}: {} nodes on the outline, reciprocity within {asymmetry:.1e} of a family's largest load, power at the surface and far away within {defect:.1e}",
        body.nodes().len()
    );
    eprintln!("{line}, {:.1} s", started.elapsed().as_secs_f64());
    (out, line)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [out, depth] = &args[..] else {
        panic!("usage: revolved_head_radiation OUT.tsv DEPTH_IN_RADII");
    };
    let depth: f64 = depth.parse().expect("the depth is a number of radii");
    let mut modes = Vec::new();
    for m in 0.. {
        if Shape::new(m, 1).zero > ZERO_LIMIT {
            break;
        }
        modes.extend((1..).map(|n| Shape::new(m, n)).take_while(|s| s.zero <= ZERO_LIMIT));
    }
    let step = 10f64.powf(1.0 / PER_DECADE as f64);
    let mut ka: Vec<f64> = (0..).map(|i| KA_MIN * step.powi(i)).take_while(|&k| k < 1.0).collect();
    let uniform = ((KA_MAX - 1.0) / KA_STEP).round() as usize;
    ka.extend((0..=uniform).map(|i| (1.0 + i as f64 * KA_STEP).min(KA_MAX)));
    let mids: Vec<f64> = ka.windows(2).map(|w| (w[0] * w[1]).sqrt()).collect();

    // The cheap outline first: a refusal there costs seconds.
    let (coarse, first) = solve(&modes, depth, &ka, 1);
    let (fine, second) = solve(&modes, depth, &ka, 2);
    let (between, _) = solve(&modes, depth, &mids, 2);

    let mut families: Vec<(usize, Vec<usize>)> = Vec::new();
    for (i, s) in modes.iter().enumerate() {
        match families.iter_mut().find(|(m, _)| *m == s.m) {
            Some((_, f)) => f.push(i),
            None => families.push((s.m, vec![i])),
        }
    }
    let resolved = |i: usize, r: usize| {
        let (a, b) = (coarse[i][r][r].0, fine[i][r][r].0);
        b > 0.0 && (a - b).abs() <= RESOLVED_CHANGE * b
    };
    let resolved_from: Vec<usize> = families
        .iter()
        .map(|(_, members)| {
            (0..ka.len())
                .find(|&first| (first..ka.len()).all(|i| members.iter().all(|&r| resolved(i, r))))
                .expect("a family's resistance is resolved nowhere")
        })
        .collect();
    // Reactance relative to the load magnitude |Z| (it crosses zero where a
    // shape turns supersonic); resolved resistance relative to itself.
    let mut worst = [(0.0_f64, String::new()), (0.0_f64, String::new())];
    for (i, k) in ka.iter().enumerate() {
        for ((_, members), &from) in families.iter().zip(&resolved_from) {
            for &r in members {
                let (a, b) = (coarse[i][r][r], fine[i][r][r]);
                let place = || format!("({},{}) at ka {k:.4}", modes[r].m, modes[r].n);
                let reactance = (a.1 - b.1).abs() / b.0.hypot(b.1);
                if reactance > worst[1].0 {
                    worst[1] = (reactance, place());
                }
                let resistance = (a.0 - b.0).abs() / b.0;
                if i >= from && resistance > worst[0].0 {
                    worst[0] = (resistance, place());
                }
            }
        }
    }
    let bound = worst[0].0.max(worst[1].0);

    let mut t = String::new();
    let _ = writeln!(t, "{TABLE_FORMAT}");
    let _ = writeln!(t, "route\t{ROUTE}");
    let _ = writeln!(t, "geometry\t{GEOMETRY}\tdepth {depth:?}");
    let _ = writeln!(
        t,
        "mode-set\t{MODE_SET}\tj_mn <= {ZERO_LIMIT}, m >= 0 (m = 0 is a diagnostic family), cos parity tabulated (sin identical by rotation), shapes normalized to unit mean square"
    );
    let _ = writeln!(
        t,
        "declaration\tfs_bem::revolved_radiation (crates/fs-bem/examples/revolved_head_radiation.rs), rho = c = a = 1 so omega = ka; zhat = Z / (rho c a^2); exp(-i omega t): mass-like loads have negative imaginary part"
    );
    let notes = [
        format!("{first}; {second}"),
        format!(
            "largest change of a diagonal between the two: reactance (relative to |Z|) {:.3e} for {}, resolved resistance {:.3e} for {}; the bound is the larger",
            worst[1].0, worst[1].1, worst[0].0, worst[0].1
        ),
        "the resistance is the power that arrives far away".to_string(),
    ];
    for note in &notes {
        let _ = writeln!(t, "note\t{note}");
        eprintln!("{note}");
    }
    let _ = writeln!(t, "discretization-bound\t{bound:e}");
    for s in &modes {
        let _ = writeln!(t, "mode\t{}\t{}\t{:?}", s.m, s.n, s.zero);
    }
    for (i, s) in modes.iter().enumerate() {
        for (x, y) in [(0.31, 0.12), (-0.55, 0.47), (0.08, -0.83)] {
            let _ = writeln!(t, "probe\t{i}\t{x:?}\t{y:?}\t{:?}", s.value(x, y, false));
        }
    }
    for k in &ka {
        let _ = writeln!(t, "ka\t{k:?}");
    }
    for ((m, _), first) in families.iter().zip(&resolved_from) {
        let _ = writeln!(t, "resistance-resolved-from\t{m}\t{first}");
    }
    for (i, z) in fine.iter().enumerate() {
        for (_, members) in &families {
            for (a, &r) in members.iter().enumerate() {
                for &s in &members[a..] {
                    let (re, im) = z[r][s];
                    let _ = writeln!(t, "z\t{i}\t{r}\t{s}\t{re:e}\t{im:e}");
                }
            }
        }
    }
    for (z, k) in between.iter().zip(&mids) {
        for (r, row) in z.iter().enumerate() {
            let (re, im) = row[r];
            let _ = writeln!(t, "zmid\t{k:?}\t{r}\t{re:e}\t{im:e}");
        }
    }
    std::fs::write(out, &t).expect("write the table");
    eprintln!("{} modes, {} ka samples, {} midpoints written to {out}", modes.len(), ka.len(), mids.len());
}
