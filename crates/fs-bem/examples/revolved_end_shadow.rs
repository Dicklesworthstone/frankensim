//! Bake `crates/fs-vkplate/data/end-shadow-closed-cylinders.tsv`: how the flat
//! end of a rigid closed cylinder that stands free is heard far away, over what
//! the same end would send out from an infinite rigid wall. A loudspeaker in the
//! end of its can, a motor's end cover, a hatch on a tank and a film stretched
//! over a tube are such ends.
//!
//! `fs_bem::revolved_radiation::RevolvedBody::end_against_wall` solves it for
//! every depth, wavenumber and direction. Written into the table besides: the
//! largest change of a value between two outlines, the finer cut twice as fine,
//! and the largest error of a value halfway between the table's own in each of
//! its three variables.
//!
//! Run, one depth at a time and then all together:
//! `revolved_end_shadow DEPTH_IN_RADII PART.tsv` and
//! `revolved_end_shadow OUT.tsv PART.tsv...`

use fs_bem::revolved_radiation::RevolvedBody;
use fs_math::c64::C64;
use std::fmt::Write as _;

const TABLE_FORMAT: &str = "frankensim.vkplate-end-shadow.v1";
/// Depths apart by this many radii.
const DEPTH_STEP: f64 = 0.3;
const KA_MAX: f64 = 30.0;
/// Elevations above the end's plane [degrees].
const ELEVATIONS: [f64; 29] = [
    -90.0, -75.0, -60.0, -45.0, -35.0, -27.5, -20.0, -15.0, -10.0, -5.0, 0.0, 3.0, 6.0, 9.0, 12.0, 15.0, 18.0, 21.0,
    24.0, 27.0, 30.0, 35.0, 40.0, 45.0, 50.0, 60.0, 70.0, 80.0, 90.0,
];

fn wavenumbers() -> Vec<f64> {
    let steps = |from: f64, to: f64, step: f64| {
        (0..=((to - from) / step).round() as usize).map(move |i| from + i as f64 * step)
    };
    std::iter::once(0.05).chain(steps(0.25, 6.0, 0.25)).chain(steps(6.5, KA_MAX, 0.5)).collect()
}

/// `[wavenumber][direction]`, time factor exp(-i w t).
fn solve(depth: f64, ka: &[f64], elevations: &[f64], refinement: usize) -> Vec<Vec<C64>> {
    let cosines: Vec<f64> = elevations.iter().map(|e| e.to_radians().sin().clamp(-1.0, 1.0)).collect();
    let outline = [(0.0, -depth), (1.0, -depth), (1.0, 0.0), (0.0, 0.0)];
    let fail = |e: String| -> ! { panic!("{e}") };
    // Low wavenumbers need far fewer unknowns than the highest.
    let bodies: Vec<(f64, RevolvedBody)> = [6.0, 14.0, KA_MAX]
        .into_iter()
        .map(|k| (k, RevolvedBody::new(&outline, k, refinement).unwrap_or_else(|e| fail(e))))
        .collect();
    ka.iter()
        .map(|&k| {
            let (_, body) = bodies.iter().find(|b| k <= b.0).unwrap_or_else(|| fail(format!("k {k}")));
            body.end_against_wall(k, &cosines).unwrap_or_else(|e| fail(e))
        })
        .collect()
}

fn apart(a: C64, b: C64) -> f64 {
    (a - b).abs()
}

fn half(a: C64, b: C64) -> C64 {
    (a + b).scale(0.5)
}

fn middles(at: &[f64]) -> Vec<f64> {
    at.windows(2).map(|w| 0.5 * (w[0] + w[1])).collect()
}

fn bake(depth: f64, out: &str) {
    let ka = wavenumbers();
    let started = std::time::Instant::now();
    let table = solve(depth, &ka, &ELEVATIONS, 1);
    eprintln!("depth {depth}: {} wavenumbers, {:.0} s", ka.len(), started.elapsed().as_secs_f64());
    // Every seventh wavenumber on the finer outline.
    let some: Vec<usize> = (0..ka.len()).step_by(7).collect();
    let fine = solve(depth, &some.iter().map(|&i| ka[i]).collect::<Vec<_>>(), &ELEVATIONS, 2);
    let resolved = some.iter().zip(&fine).flat_map(|(&i, row)| row.iter().zip(&table[i]).map(|(a, b)| apart(*a, *b))).fold(0.0, f64::max);
    // Halfway between directions at the same wavenumbers, and halfway between wavenumbers.
    let between = solve(depth, &some.iter().map(|&i| ka[i]).collect::<Vec<_>>(), &middles(&ELEVATIONS), 1);
    let direction = some
        .iter()
        .zip(&between)
        .flat_map(|(&i, row)| row.iter().zip(table[i].windows(2)).map(|(v, w)| apart(*v, half(w[0], w[1]))))
        .fold(0.0, f64::max);
    let halfway: Vec<usize> = (0..ka.len() - 1).step_by(5).collect();
    let mids = middles(&ka);
    let between = solve(depth, &halfway.iter().map(|&i| mids[i]).collect::<Vec<_>>(), &ELEVATIONS, 1);
    let wavenumber = halfway
        .iter()
        .zip(&between)
        .flat_map(|(&i, row)| (0..row.len()).map(move |j| (i, j, row[j])))
        .map(|(i, j, v)| apart(v, half(table[i][j], table[i + 1][j])))
        .fold(0.0, f64::max);
    let mut t = String::new();
    let _ = writeln!(t, "depth\t{depth:?}\tfiner outline {resolved:.1e}\tbetween directions {direction:.1e}\tbetween wavenumbers {wavenumber:.1e}");
    for row in &table {
        let values: Vec<String> = row.iter().map(|v| format!("{:.0} {:.0}", 1e4 * v.re, 1e4 * v.im)).collect();
        let _ = writeln!(t, "v\t{}", values.join("\t"));
    }
    std::fs::write(out, &t).expect("write the part");
    eprintln!("{}; {:.0} s in all", t.lines().next().unwrap_or(""), started.elapsed().as_secs_f64());
}

fn join(out: &str, parts: &[String]) {
    let mut bodies: Vec<(f64, String)> = parts
        .iter()
        .map(|p| {
            let text = std::fs::read_to_string(p).unwrap_or_else(|e| panic!("{p}: {e}"));
            let depth = text.split('\t').nth(1).and_then(|d| d.parse().ok()).unwrap_or_else(|| panic!("{p}: no depth"));
            (depth, text)
        })
        .collect();
    bodies.sort_by(|a, b| a.0.total_cmp(&b.0));
    assert!(bodies.windows(2).all(|w| (w[1].0 - w[0].0 - DEPTH_STEP).abs() < 1e-9), "depths {DEPTH_STEP} radii apart");
    let list = |v: &[f64]| v.iter().map(|x| format!("{x:?}")).collect::<Vec<_>>().join("\t");
    let mut t = String::new();
    let _ = writeln!(t, "{TABLE_FORMAT}");
    let _ = writeln!(
        t,
        "declaration\tfs_bem::revolved_radiation (crates/fs-bem/examples/revolved_end_shadow.rs), rho = c = a = 1 so omega = ka, time factor exp(-i omega t): mean over a rigid closed cylinder's flat end of a small source's far pressure over the same source's in an infinite wall, both referred to the source; behind the end's plane the wall's is that of the direction's mirror image; values in 1e-4"
    );
    let _ = writeln!(t, "ka\t{}", list(&wavenumbers()));
    let _ = writeln!(t, "elevation\t{}", list(&ELEVATIONS));
    for (_, body) in &bodies {
        t.push_str(body);
    }
    std::fs::write(out, &t).expect("write the table");
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.split_first() {
        Some((first, rest)) if !rest.is_empty() => match first.parse::<f64>() {
            Ok(depth) => bake(depth, &rest[0]),
            Err(_) => join(first, rest),
        },
        _ => panic!("usage: revolved_end_shadow DEPTH_IN_RADII PART.tsv | revolved_end_shadow OUT.tsv PART.tsv..."),
    }
}
