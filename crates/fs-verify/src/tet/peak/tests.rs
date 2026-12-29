use super::*;
use std::convert::Infallible;

/// Structured tetrahedra on a grid of boxes, with a plain P1 solver. Nothing in
/// it is trusted: the limit must hold for whatever field it returns.
struct Body {
    vertices: Vec<[f64; 3]>,
    tets: Vec<[usize; 4]>,
    k: Vec<ConductivityTensor>,
    source: Vec<[f64; 4]>,
    boundary: Vec<BoundaryFace>,
}
fn isotropic(k: f64) -> ConductivityTensor {
    [[k, 0.0, 0.0], [0.0, k, 0.0], [0.0, 0.0, k]]
}
/// Lines through the marks, each interval in `n` parts, in millimeters.
fn lines(marks: &[f64], n: usize) -> Vec<f64> {
    let mut all = vec![marks[0] * 1e-3];
    for w in marks.windows(2) {
        for i in 1..=n {
            all.push((w[0] + (w[1] - w[0]) * i as f64 / n as f64) * 1e-3);
        }
    }
    all
}
/// `inside` gets a box's center, `condition` a face's center and outward axis.
fn body(
    x: &[f64],
    y: &[f64],
    z: &[f64],
    k: f64,
    inside: impl Fn([f64; 3]) -> bool,
    condition: impl Fn([f64; 3], [f64; 3]) -> BoundaryCondition,
) -> Body {
    let mut index = BTreeMap::new();
    let mut vertices = Vec::new();
    let mut tets = Vec::new();
    for c in 0..z.len() - 1 {
        for b in 0..y.len() - 1 {
            for a in 0..x.len() - 1 {
                if !inside([
                    0.5 * (x[a] + x[a + 1]),
                    0.5 * (y[b] + y[b + 1]),
                    0.5 * (z[c] + z[c + 1]),
                ]) {
                    continue;
                }
                for path in [
                    [0, 1, 2],
                    [0, 2, 1],
                    [1, 0, 2],
                    [1, 2, 0],
                    [2, 0, 1],
                    [2, 1, 0],
                ] {
                    let mut p = [a, b, c];
                    let tet: [usize; 4] = std::array::from_fn(|i| {
                        if i > 0 {
                            p[path[i - 1]] += 1;
                        }
                        *index.entry(p).or_insert_with(|| {
                            vertices.push([x[p[0]], y[p[1]], z[p[2]]]);
                            vertices.len() - 1
                        })
                    });
                    tets.push(tet);
                }
            }
        }
    }
    let mut open = BTreeMap::<[usize; 3], usize>::new();
    for t in &tets {
        for o in 0..4 {
            let mut f: [usize; 3] = std::array::from_fn(|i| t[i + usize::from(i >= o)]);
            f.sort_unstable();
            if open.remove(&f).is_none() {
                open.insert(f, t[o]);
            }
        }
    }
    let boundary = open
        .into_iter()
        .map(|(f, o)| {
            let p: [[f64; 3]; 3] = f.map(|i| vertices[i]);
            let center: [f64; 3] = std::array::from_fn(|d| (p[0][d] + p[1][d] + p[2][d]) / 3.0);
            let mut out = [0.0; 3];
            if let Some(d) = (0..3).find(|&d| p[0][d] == p[1][d] && p[0][d] == p[2][d]) {
                out[d] = if vertices[o][d] < p[0][d] { 1.0 } else { -1.0 };
            }
            BoundaryFace {
                vertices: f,
                condition: condition(center, out),
            }
        })
        .collect();
    let n = tets.len();
    Body {
        vertices,
        tets,
        k: vec![isotropic(k); n],
        source: vec![[0.0; 4]; n],
        boundary,
    }
}
impl Body {
    fn problem(&self) -> AffineSourceTetProblem<'_> {
        AffineSourceTetProblem {
            vertices: &self.vertices,
            tets: &self.tets,
            conductivity: &self.k,
            source: &self.source,
            boundary: &self.boundary,
        }
    }
    fn local(&self, e: usize) -> (f64, [[f64; 3]; 4]) {
        let p = self.tets[e].map(|i| self.vertices[i]);
        let d: [[f64; 3]; 3] =
            std::array::from_fn(|i| std::array::from_fn(|j| p[i + 1][j] - p[0][j]));
        let cross = |a: [f64; 3], b: [f64; 3]| {
            [
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            ]
        };
        let c = [cross(d[1], d[2]), cross(d[2], d[0]), cross(d[0], d[1])];
        let det: f64 = (0..3).map(|j| d[0][j] * c[0][j]).sum();
        let mut g = [[0.0; 3]; 4];
        for i in 0..3 {
            for j in 0..3 {
                g[i + 1][j] = c[i][j] / det;
                g[0][j] -= c[i][j] / det;
            }
        }
        (det.abs() / 6.0, g)
    }
    fn area(&self, f: [usize; 3]) -> f64 {
        let p = f.map(|i| self.vertices[i]);
        let (u, v): ([f64; 3], [f64; 3]) = (
            std::array::from_fn(|d| p[1][d] - p[0][d]),
            std::array::from_fn(|d| p[2][d] - p[0][d]),
        );
        0.5 * ((u[1] * v[2] - u[2] * v[1]).powi(2)
            + (u[2] * v[0] - u[0] * v[2]).powi(2)
            + (u[0] * v[1] - u[1] * v[0]).powi(2))
        .sqrt()
    }
    /// Conjugate gradients for the physical problem, or for a cellwise constant
    /// source with homogeneous conditions.
    fn solve(&self, weights: Option<&[f64]>) -> Vec<f64> {
        let n = self.vertices.len();
        let physical = weights.is_none();
        let mut rows = vec![BTreeMap::<usize, f64>::new(); n];
        let (mut b, mut x, mut fixed) = (vec![0.0; n], vec![0.0; n], vec![false; n]);
        for (e, t) in self.tets.iter().enumerate() {
            let (v, g) = self.local(e);
            for i in 0..4 {
                for j in 0..4 {
                    *rows[t[i]].entry(t[j]).or_default() +=
                        self.k[e][0][0] * v * (0..3).map(|d| g[i][d] * g[j][d]).sum::<f64>();
                }
                b[t[i]] += v * weights.map_or(
                    (self.source[e].iter().sum::<f64>() + self.source[e][i]) / 20.0,
                    |w| w[e] / 4.0,
                );
            }
        }
        for f in &self.boundary {
            let a = self.area(f.vertices);
            match f.condition {
                BoundaryCondition::Robin { h, reference } => {
                    for (i, &p) in f.vertices.iter().enumerate() {
                        for (j, &q) in f.vertices.iter().enumerate() {
                            let m = h * a / 12.0 * if i == j { 2.0 } else { 1.0 };
                            *rows[p].entry(q).or_default() += m;
                            if physical {
                                b[p] += m * reference[j];
                            }
                        }
                    }
                }
                BoundaryCondition::Neumann(q) if physical => {
                    for p in f.vertices {
                        b[p] -= q * a / 3.0;
                    }
                }
                BoundaryCondition::Dirichlet(v) => {
                    for (i, &p) in f.vertices.iter().enumerate() {
                        fixed[p] = true;
                        if physical {
                            x[p] = v[i];
                        }
                    }
                }
                _ => {}
            }
        }
        let apply = |x: &[f64]| -> Vec<f64> {
            rows.iter()
                .zip(&fixed)
                .map(|(r, &f)| {
                    if f {
                        0.0
                    } else {
                        r.iter().map(|(&j, v)| v * x[j]).sum()
                    }
                })
                .collect()
        };
        let diagonal: Vec<f64> = (0..n).map(|i| rows[i][&i]).collect();
        let ax = apply(&x);
        let mut r: Vec<f64> = (0..n)
            .map(|i| if fixed[i] { 0.0 } else { b[i] - ax[i] })
            .collect();
        let mut p: Vec<f64> = (0..n).map(|i| r[i] / diagonal[i]).collect();
        let mut rz: f64 = r.iter().zip(&p).map(|(a, b)| a * b).sum();
        let start = rz;
        for _ in 0..4 * n {
            if rz <= start * 1e-24 || rz == 0.0 {
                break;
            }
            let q = apply(&p);
            let step = rz / p.iter().zip(&q).map(|(a, b)| a * b).sum::<f64>();
            for i in 0..n {
                x[i] += step * p[i];
                r[i] -= step * q[i];
            }
            let next: f64 = (0..n).map(|i| r[i] * r[i] / diagonal[i]).sum();
            for i in 0..n {
                p[i] = r[i] / diagonal[i] + next / rz * p[i];
            }
            rz = next;
        }
        x
    }
    fn limit(&self, field: &[f64], budget: PeakBudget) -> Result<PeakLimit, PeakError<Infallible>> {
        self.problem()
            .peak_limit(field, budget, |w| Ok(self.solve(Some(w))), || true)
    }
    fn refusal(&self) -> PeakError<Infallible> {
        self.limit(&self.solve(None), work(1)).unwrap_err()
    }
}
fn work(max_duals: usize) -> PeakBudget {
    PeakBudget {
        flux: FluxBudget::default(),
        max_duals,
        max_patches: 120,
        tolerance: 1e-2,
        min_radius: 1e-4,
    }
}
fn highest(u: &[f64]) -> f64 {
    u.iter().copied().fold(f64::NEG_INFINITY, f64::max)
}
const AIR: f64 = 300.0;
fn film(h: f64) -> BoundaryCondition {
    BoundaryCondition::Robin {
        h,
        reference: [AIR; 3],
    }
}

/// A step (an L in the x-z plane) heated on an 8 mm square of its underside.
/// The heat meets an inside corner on its way out, where the field is singular.
fn step(n: usize, k: f64) -> Body {
    let x = lines(&[0.0, 6.0, 14.0, 20.0], n);
    let y = lines(&[0.0, 4.0, 12.0, 16.0], n);
    let z = lines(&[0.0, 5.0, 10.0, 15.0], n);
    body(
        &x,
        &y,
        &z,
        k,
        |c| c[2] < 0.010 || c[0] < 0.006,
        |c, out| {
            if out[2] < 0.0 && c[0] > 0.006 && c[0] < 0.014 && c[1] > 0.004 && c[1] < 0.012 {
                BoundaryCondition::Neumann(-5e4)
            } else {
                film(200.0)
            }
        },
    )
}

#[test]
fn the_weight_its_potential_and_its_overlap_are_the_same_function() {
    // int Phi lap f = int w f - f(0) for f = r^2, r^4 and the constants
    // int w = 1, int_0^1 s Phi = 35/128, by midpoints.
    let n = 20_000;
    let mut sums = [0.0f64; 6];
    for i in 0..n {
        let t = (i as f64 + 0.5) / n as f64;
        let w = 105.0 / 32.0 * 4.0 * t * t * (1.0 - t * t).powi(2);
        let phi = potential(Iv::point(t)).hi * t * t;
        for (sum, v) in sums.iter_mut().zip([
            w,
            w * t * t,
            w * t.powi(4),
            6.0 * phi,
            20.0 * t * t * phi,
            phi / t,
        ]) {
            *sum += v / n as f64;
        }
    }
    assert!(
        (sums[0] - 1.0).abs() < 1e-7
            && (sums[1] - sums[3]).abs() < 1e-7
            && (sums[2] - sums[4]).abs() < 1e-7,
        "{sums:?}"
    );
    for t in [0.0, 0.3, 1.0] {
        let f = plane_factor(Iv::point(t));
        assert!(f.lo <= f.hi && f.hi - f.lo < 1e-13);
    }
    assert!((plane_factor(Iv::zero()).hi - sums[5]).abs() < 1e-7);
    // The overlap of two balls by quadrature in cylinder coordinates.
    let weight = |s: f64| if s < 1.0 { (1.0 - s).powi(2) } else { 0.0 };
    let folded = |d: f64| {
        (0..200)
            .flat_map(|i| (0..200).map(move |j| (i, j)))
            .map(|(i, j)| {
                let (z, p) = (-1.0 + (i as f64 + 0.5) / 100.0, (j as f64 + 0.5) / 200.0);
                p * weight(p * p + z * z) * weight(p * p + (z - d).powi(2))
            })
            .sum::<f64>()
    };
    for d in [0.4, 1.0, 1.5] {
        let v = overlap(Iv::point(0.5 * d));
        assert!(
            v.hi - v.lo < 1e-13 && (v.hi - folded(d) / folded(0.0)).abs() < 1e-5,
            "{d}: {v:?}"
        );
    }
    // The enclosure of the mean overlap along two ways contains a fine sum.
    let fine = |a: [f64; 3], b: [f64; 3]| {
        let m = 100;
        (0..m * m)
            .map(|i| {
                let (s, t) = (
                    ((i / m) as f64 + 0.5) / m as f64,
                    ((i % m) as f64 + 0.5) / m as f64,
                );
                let gap: f64 = (0..3)
                    .map(|d| (s * a[d] - t * b[d]).powi(2))
                    .sum::<f64>()
                    .sqrt();
                overlap(Iv::point(0.5 * gap)).hi
            })
            .sum::<f64>()
            / (m * m) as f64
    };
    let one = Iv::point(1.0);
    let (a, b) = ([1.3, 0.4, 0.0], [-0.2, 0.9, 0.3]);
    let (sum, mean) = (fine(a, b), shared_way(point(a), point(b), one));
    assert!(
        mean.lo < sum - 1e-4 && sum + 1e-4 < mean.hi && mean.hi - mean.lo < 0.05,
        "{sum} {mean:?}"
    );
    // Long ways have exact values, where the midpoints' allowance says nothing.
    let (a, b) = ([13.0, 2.0, 0.0], [9.0, -7.0, 0.0]);
    assert_eq!(shared_way(point(a), point(a), one).hi, 1.0);
    for way in [a, b, [1.6, 1.3, 0.0]] {
        for (exact, sum) in own_way(point(way), one)
            .into_iter()
            .zip([fine(way, way), fine(way, [0.0; 3])])
        {
            assert!(
                exact.hi - exact.lo < 1e-13 && (exact.hi - sum).abs() < 5e-5,
                "{way:?}: {sum} {exact:?}"
            );
        }
    }
    // What two ways share is at most the root of the product of their own.
    let most = own_way(point(a), one)[0].mul(own_way(point(b), one)[0]);
    assert!(fine(a, b) < most.lo.sqrt());
}

/// A wide thin plate heated all over, one half of its back cooled better than the
/// other. The hottest point is 19 K above the air, and from the averaging points to
/// the farthest patch it is many radii.
#[test]
fn the_limit_reaches_every_part_of_a_wide_heated_plate() {
    let plate = |n: usize| {
        body(
            &lines(&[0.0, 60.0], 6 * n),
            &lines(&[0.0, 60.0], 6 * n),
            &lines(&[0.0, 5.0], n),
            160.0,
            |_| true,
            |c, out| {
                if out[2] < 0.0 {
                    BoundaryCondition::Neumann(-1e4)
                } else {
                    film(if c[0] < 0.030 { 800.0 } else { 200.0 })
                }
            },
        )
    };
    let truth = highest(&plate(2).solve(None));
    let part = plate(1);
    let field = part.solve(None);
    let limit = part.limit(&field, work(4)).unwrap();
    assert!(
        limit.upper > truth && limit.lower < truth,
        "{truth}: {limit:?}"
    );
    assert!(
        limit.upper - truth < 0.6 * (truth - AIR),
        "{} over a rise of {}",
        limit.upper - truth,
        truth - AIR
    );
    let budget = PeakBudget {
        max_patches: 400,
        ..work(0)
    };
    let again = part
        .problem()
        .check_peak_limit(&field, &limit.certificate, budget, || true)
        .unwrap();
    assert!(again.upper <= limit.certificate.upper);
}

/// Exact field: linear through the thickness. It is in the trial space, so all
/// that is left is the ball's known term and the cover.
#[test]
fn a_heated_slab_is_limited_by_its_exact_surface_temperature() {
    let (flux, k, h) = (2e4, 4.0, 500.0);
    let marks = lines(&[0.0, 12.0], 3);
    let slab = body(
        &marks,
        &marks,
        &lines(&[0.0, 6.0], 2),
        k,
        |_| true,
        |_, out| {
            if out[2] < 0.0 {
                BoundaryCondition::Neumann(-flux)
            } else if out[2] > 0.0 {
                film(h)
            } else {
                BoundaryCondition::Neumann(0.0)
            }
        },
    );
    let top = AIR + flux / h;
    let exact = top + flux * 0.006 / k;
    let field: Vec<f64> = slab
        .vertices
        .iter()
        .map(|p| top + flux * (0.006 - p[2]) / k)
        .collect();
    let limit = slab
        .limit(
            &field,
            PeakBudget {
                max_patches: 400,
                ..work(4)
            },
        )
        .unwrap();
    assert!(limit.upper >= exact, "{limit:?}");
    assert!(
        limit.upper - exact < 0.03 * (exact - top),
        "{} above {exact}",
        limit.upper - exact
    );
    assert!(
        limit.lower <= exact && exact - limit.lower < 0.1 * (exact - top),
        "{} below {exact}",
        exact - limit.lower
    );
    // Without the known term the same number would lie below the truth.
    assert!(
        limit.known > 0.2 * (exact - top) && limit.upper - limit.known < exact,
        "{limit:?}"
    );
}

#[test]
fn the_limit_covers_a_partly_heated_step_tightens_and_can_be_checked_again() {
    let part = step(1, 15.0);
    let (coarse, fine) = (part.solve(None), step(4, 15.0).solve(None));
    let truth = highest(&fine);
    let wide = part.limit(&coarse, work(4)).unwrap();
    let better = step(2, 15.0);
    let field = better.solve(None);
    let narrow = better.limit(&field, work(4)).unwrap();
    assert!(
        narrow.upper > truth && wide.upper > truth,
        "{truth}: {} {}",
        narrow.upper,
        wide.upper
    );
    assert!(
        narrow.lower < truth && truth - narrow.lower < 0.5 * (truth - AIR),
        "{truth}: {}",
        narrow.lower
    );
    assert!(
        narrow.upper - truth < 0.7 * (wide.upper - truth),
        "{} {}",
        narrow.upper - truth,
        wide.upper - truth
    );
    assert!(
        narrow.upper - truth < 0.8 * (truth - AIR),
        "{} over a rise of {}",
        narrow.upper - truth,
        truth - AIR
    );
    // The certificate stands on its own, for this problem and no hotter one.
    let budget = PeakBudget {
        max_patches: 400,
        ..work(0)
    };
    let short = PeakBudget {
        max_patches: 20,
        ..budget
    };
    let again = better
        .problem()
        .check_peak_limit(&field, &narrow.certificate, budget, || true)
        .unwrap();
    assert!(again.upper <= narrow.certificate.upper);
    let mut lower = narrow.certificate.clone();
    lower.upper = truth;
    let mut spoiled = narrow.certificate.clone();
    for hub in &mut spoiled.hubs {
        hub.dual[7] += 40.0 * highest(&hub.dual);
    }
    for certificate in [&lower, &spoiled] {
        assert!(
            better
                .problem()
                .check_peak_limit(&field, certificate, short, || true)
                .is_err()
        );
    }
    let hotter = Body {
        k: vec![isotropic(10.0); better.tets.len()],
        ..step(2, 15.0)
    };
    assert!(
        hotter
            .problem()
            .check_peak_limit(&field, &narrow.certificate, short, || true)
            .is_err()
    );
}

/// Two legs on a plate, a 1 mm slot between them. Heat enters the first leg's top
/// right beside the slot; the second leg stays at the temperature of the air. Seen in
/// the slot's wall, the ball around a point there reaches into the second leg, which
/// has no say in the temperature here.
#[test]
fn a_cold_neighbour_across_a_slot_does_not_pull_the_limit_down() {
    // Finite volumes, 2, 4 and 8 cells a millimeter: 31.655, 31.554 and 31.535 K.
    let rise = 31.53;
    let part = body(
        &lines(&[0.0, 3.0, 8.0, 9.0, 17.0], 2),
        &lines(&[0.0, 2.0, 8.0, 10.0], 2),
        &lines(&[0.0, 4.0, 12.0], 2),
        5.0,
        |c| c[2] < 0.004 || c[0] < 0.008 || c[0] > 0.009,
        |c, out| {
            let beside = c[0] > 0.003 && c[0] < 0.008 && c[1] > 0.002 && c[1] < 0.008;
            if out[2] > 0.0 && c[2] > 0.0119 && beside {
                BoundaryCondition::Neumann(-1.5 / 3e-5)
            } else {
                film(500.0)
            }
        },
    );
    let field = part.solve(None);
    // 2 mm from the slot, most of the image ball lies in the second leg. Counted
    // there, the weights would add up to 1.9, and more than one is refused.
    let by_hand = PeakCertificate {
        upper: 1e9,
        hubs: vec![PeakHub {
            center: [0.006, 0.005, 0.012],
            radius: 2.2e-3,
            dual: vec![0.0; field.len()],
        }],
    };
    let checked = part
        .problem()
        .check_peak_limit(&field, &by_hand, work(0), || true);
    assert!(!matches!(
        checked,
        Err(PeakError::Verification(TetError::Invalid(_)))
    ));
    let limit = part.limit(&field, work(4)).unwrap();
    assert!(
        limit.lower < AIR + rise && limit.upper > AIR + rise,
        "{} to {}, true {}",
        limit.lower,
        limit.upper,
        AIR + rise
    );
}

/// A cell that reaches across a mirror plane counts with its part on the body's side.
#[test]
fn a_cell_across_a_plane_counts_on_the_body_side_only() {
    let rule = Quadratic::new();
    // Symmetric about x = 0, deep inside the ball.
    let corners: [[f64; 3]; 4] = [
        [-0.2, 0.0, 0.0],
        [0.2, 0.0, 0.0],
        [0.0, 0.3, 0.0],
        [0.0, 0.0, 0.3],
    ];
    let mass = |planes: &[(usize, bool, Iv)]| {
        let mut share = Share::zero();
        let unit = |i: usize| std::array::from_fn::<f64, 4, _>(|j| f64::from(u8::from(i == j)));
        Resolver {
            rule: &rule,
            corners: corners.map(point),
            approx: corners,
            values: [Iv::point(1.0); 4],
            planes,
            resolution: 0.004,
            square: false,
        }
        .add([unit(0), unit(1), unit(2), unit(3)], 1.0, &mut share);
        share.mass
    };
    let whole = mass(&[]);
    for above in [true, false] {
        let half = mass(&[(0, above, Iv::point(0.0))]);
        assert!(
            half.hi <= 0.5 * whole.hi * (1.0 + 1e-9) && half.lo > 0.45 * whole.lo,
            "{half:?} of {whole:?}"
        );
        let place = if above { 0.2 } else { -0.2 };
        assert_eq!(mass(&[(0, above, Iv::point(place))]).hi, 0.0);
    }
}

/// The two distances of a wall hold the true one between them.
#[test]
fn a_wall_enters_a_ball_only_when_it_surely_does() {
    let wall = |vertices| Wall {
        vertices,
        area: Iv::point(1.0),
        mirror: Err(PeakBlocker::Edge),
        heating: 0.0,
        film: None,
    };
    let corner = [[0.0, 0.0, 3.0], [1.0, 0.0, 3.0], [0.0, 1.0, 3.0]];
    for (vertices, center, distance) in [
        // Above the face, beside an edge, beyond a corner.
        (corner, [0.25, 0.25, 0.0], 3.0),
        (corner, [0.5, -4.0, 3.0], 4.0),
        (corner, [-2.0, -6.0, 0.0], 7.0),
    ] {
        let wall = wall(vertices);
        assert!(wall.distance(&center) <= distance);
        assert!(!wall.enters(&center, distance));
        assert!(wall.enters(&center, distance * (1.0 + 1e-12)));
    }
}

#[test]
fn heated_points_without_a_plain_corner_around_them_are_refused_by_name() {
    let (x, z) = (lines(&[0.0, 6.0, 12.0], 1), lines(&[0.0, 6.0], 1));
    let block = |heated: fn([f64; 3], [f64; 3]) -> bool| {
        body(
            &x,
            &x,
            &lines(&[0.0, 6.0, 12.0], 1),
            15.0,
            |c| c[2] < 0.006 || c[0] < 0.006,
            move |c, out| {
                if heated(c, out) {
                    BoundaryCondition::Neumann(-1e4)
                } else {
                    film(200.0)
                }
            },
        )
    };
    let blocker = |body: &Body| match body.refusal() {
        PeakError::Blocked { blocker, .. } => blocker,
        other => panic!("{other}"),
    };
    // The tread of the step runs into the riser.
    assert_eq!(
        blocker(&block(|c, out| out[2] > 0.0 && c[2] < 0.007)),
        PeakBlocker::Edge
    );
    let mut flat = body(
        &x,
        &x,
        &z,
        15.0,
        |_| true,
        |_, out| {
            if out[2] < 0.0 {
                BoundaryCondition::Neumann(-1e4)
            } else {
                film(200.0)
            }
        },
    );
    // A change of material under the heated face.
    for (e, t) in flat.tets.iter().enumerate() {
        if t.iter().any(|&v| flat.vertices[v][0] > 0.006) {
            flat.k[e] = isotropic(30.0);
        }
    }
    assert!(matches!(
        flat.refusal(),
        PeakError::Verification(TetError::Unsupported(_))
            | PeakError::Blocked {
                blocker: PeakBlocker::MaterialChange,
                ..
            }
    ));
    for (e, k) in flat.k.iter_mut().enumerate() {
        *k = isotropic(15.0);
        if e == 0 {
            k[2][2] = 16.0;
        }
    }
    assert_eq!(blocker(&flat), PeakBlocker::TensorConductivity);
    flat.k.fill(isotropic(15.0));
    // A side face leaning outward, and one held at a temperature.
    let mut leaning = body(
        &x,
        &x,
        &z,
        15.0,
        |_| true,
        |_, out| {
            if out[2] < 0.0 {
                BoundaryCondition::Neumann(-1e4)
            } else {
                film(200.0)
            }
        },
    );
    for p in &mut leaning.vertices {
        if p[2] > 0.0 {
            p[0] += 0.001 * p[0] / 0.012;
        }
    }
    assert_eq!(blocker(&leaning), PeakBlocker::SlantedFace);
    for f in &mut flat.boundary {
        if f.vertices.iter().all(|&v| flat.vertices[v][0] == 0.0) {
            f.condition = BoundaryCondition::Dirichlet([AIR; 3]);
        }
    }
    assert_eq!(blocker(&flat), PeakBlocker::PrescribedTemperature);
}

#[test]
fn what_the_derivation_does_not_cover_gets_no_limit() {
    let (x, z) = (lines(&[0.0, 12.0], 2), lines(&[0.0, 6.0], 1));
    let make = |bottom: f64| {
        body(
            &x,
            &x,
            &z,
            15.0,
            |_| true,
            |_, out| {
                if out[2] < 0.0 {
                    BoundaryCondition::Neumann(bottom)
                } else {
                    film(200.0)
                }
            },
        )
    };
    let mut inside = make(-1e4);
    inside.source[3] = [1e5; 4];
    assert!(matches!(
        inside.refusal(),
        PeakError::Verification(TetError::Unsupported(_))
    ));
    assert!(matches!(
        make(1e4).refusal(),
        PeakError::Verification(TetError::Unsupported(_))
    ));
    let heated = make(-1e4);
    let field = heated.solve(None);
    assert_eq!(
        heated.limit(&field, work(0)).unwrap_err(),
        PeakError::Verification(TetError::Budget)
    );
    let mut polls = 0;
    let stopped = heated.problem().peak_limit(
        &field,
        work(4),
        |w| Ok::<_, Infallible>(heated.solve(Some(w))),
        || {
            polls += 1;
            polls < 200
        },
    );
    assert_eq!(
        stopped.unwrap_err(),
        PeakError::Verification(TetError::Cancelled)
    );
    let refused = heated
        .problem()
        .peak_limit(&field, work(4), |_| Err("no solver"), || true);
    assert_eq!(refused.unwrap_err(), PeakError::Dual("no solver"));
    // With no heat entering, nothing is hotter than the surroundings.
    let idle = make(0.0);
    assert_eq!(idle.limit(&idle.solve(None), work(0)).unwrap().upper, AIR);
}

/// Aluminium in still air: the metal is nearly isothermal and the heat leaves
/// through a weak film. The flux proposal must follow the film there; taken
/// from the metal's own slope it made this bound a thousand times wider.
#[test]
fn a_weakly_cooled_metal_part_keeps_a_narrow_mean_bound() {
    let part = step(2, 167.0);
    let weak = Body {
        boundary: part
            .boundary
            .iter()
            .map(|f| BoundaryFace {
                vertices: f.vertices,
                condition: match f.condition {
                    BoundaryCondition::Robin { .. } => film(18.0),
                    other => other,
                },
            })
            .collect(),
        ..part
    };
    let field = weak.solve(None);
    let volumes: Vec<f64> = (0..weak.tets.len()).map(|e| weak.local(e).0).collect();
    let volume: f64 = volumes.iter().sum();
    let dual = weak.solve(Some(&vec![1.0; volumes.len()]));
    let bound = affine_source_mean_bound(
        &weak.problem(),
        &field,
        &dual,
        FluxBudget::default(),
        || true,
    )
    .unwrap()
    .enclosure;
    let spread = highest(&field) - field.iter().copied().fold(f64::INFINITY, f64::min);
    let mean: f64 = volumes
        .iter()
        .zip(&weak.tets)
        .map(|(v, t)| v * t.iter().map(|&i| field[i]).sum::<f64>() / 4.0)
        .sum::<f64>()
        / volume;
    assert!(
        bound.lo <= mean && mean <= bound.hi && bound.hi - bound.lo < 0.2 * spread,
        "{bound:?} {spread}"
    );
}
