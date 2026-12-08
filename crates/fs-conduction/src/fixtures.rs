//! Deterministic mesh fixtures for the conduction batteries.
//!
//! Everything here is built from ONE primitive: a structured `nx × ny ×
//! nz` index grid, each cell split into the 6 Kuhn/Freudenthal
//! tetrahedra, with vertex POSITIONS supplied by a caller mapping from
//! the index grid. Because the diagonals are chosen by index order (not
//! geometry), the subdivision stays conforming under any injective,
//! orientation-preserving mapping — which is how the same routine
//! produces the unit cube, a rectangular fin, a curved annular sector,
//! and a pole-free spherical-shell patch.
//!
//! Generation is pure combinatorics plus the caller's mapping: no RNG,
//! no floating-point branching, identical across runs. Trigonometry in
//! [`annulus_sector`] routes through `fs_math::det`, so even the curved
//! fixture is bit-identical across ISAs.

use fs_rep_mesh::TetComplex;

/// The 6 axis orderings; each gives one Kuhn tet
/// `0 → e_{p0} → e_{p0}+e_{p1} → 1`.
const PERMS: [[usize; 3]; 6] = [
    [0, 1, 2],
    [0, 2, 1],
    [1, 0, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
];

/// Kuhn-subdivide an `nx × ny × nz` index grid, positioning vertex
/// `(i, j, k)` at `place(i, j, k)`.
///
/// Vertex `(i, j, k)` gets index `i·(ny+1)(nz+1) + j·(nz+1) + k`.
///
/// # Panics
/// If any count is zero.
#[must_use]
pub fn structured_tets(
    counts: [usize; 3],
    place: &dyn Fn(usize, usize, usize) -> [f64; 3],
) -> (TetComplex, Vec<[f64; 3]>) {
    let [nx, ny, nz] = counts;
    assert!(
        nx > 0 && ny > 0 && nz > 0,
        "structured_tets needs at least one cell per axis"
    );
    let (px, py, pz) = (nx + 1, ny + 1, nz + 1);
    let idx = |i: usize, j: usize, k: usize| -> u32 {
        u32::try_from(i * py * pz + j * pz + k).expect("grid fits u32")
    };
    let mut positions = Vec::with_capacity(px * py * pz);
    for i in 0..px {
        for j in 0..py {
            for k in 0..pz {
                positions.push(place(i, j, k));
            }
        }
    }
    let mut tets = Vec::with_capacity(6 * nx * ny * nz);
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                for perm in &PERMS {
                    let mut corners = [[0usize; 3]; 4];
                    corners[0] = [i, j, k];
                    for (step, &axis) in perm.iter().enumerate() {
                        corners[step + 1] = corners[step];
                        corners[step + 1][axis] += 1;
                    }
                    let v: Vec<u32> = corners.iter().map(|c| idx(c[0], c[1], c[2])).collect();
                    let odd = matches!(perm, [0, 2, 1] | [1, 0, 2] | [2, 1, 0]);
                    tets.push(if odd {
                        [v[0], v[2], v[1], v[3]]
                    } else {
                        [v[0], v[1], v[2], v[3]]
                    });
                }
            }
        }
    }
    (TetComplex::from_tets(positions.len(), tets), positions)
}

/// An axis-aligned box `[0, ex] × [0, ey] × [0, ez]` on an `nx × ny × nz`
/// Kuhn grid.
///
/// # Panics
/// If any count is zero.
#[must_use]
pub fn box_grid(counts: [usize; 3], extent: [f64; 3]) -> (TetComplex, Vec<[f64; 3]>) {
    let [nx, ny, nz] = counts;
    let hx = extent[0] / nx as f64;
    let hy = extent[1] / ny as f64;
    let hz = extent[2] / nz as f64;
    structured_tets(counts, &|i, j, k| {
        [i as f64 * hx, j as f64 * hy, k as f64 * hz]
    })
}

/// The unit cube on an `n × n × n` Kuhn grid — the G1 ladder's base
/// fixture. Positions are reproduced as `i/n` so a face coordinate is
/// exactly `0.0` or (for most `n`) within one ULP of `1.0`; see
/// [`on_box_face`] for the classification band this requires.
///
/// # Panics
/// If `n` is zero.
#[must_use]
pub fn unit_cube(n: usize) -> (TetComplex, Vec<[f64; 3]>) {
    box_grid([n, n, n], [1.0, 1.0, 1.0])
}

/// Face classification for box fixtures. A face coordinate reconstructed
/// as `n · (extent/n)` can sit one ULP off `extent`, so an exact compare
/// misclassifies boundary vertices as interior; interior nodes are at
/// least one cell away, so an absolute band of `1e-9` is unambiguous.
#[must_use]
pub fn on_box_face(coordinate: f64, target: f64) -> bool {
    (coordinate - target).abs() < 1e-9
}

/// An annular sector: `r ∈ [r_inner, r_outer]`, `θ ∈ [0, sweep]`,
/// `z ∈ [0, height]`, on an `nr × ntheta × nz` Kuhn grid.
///
/// This is the curved-geometry fixture for the analytic cylindrical
/// case. The radial faces (`r = r_inner`, `r = r_outer`) carry the
/// Dirichlet data; the `θ` and `z` end faces are adiabatic, which is
/// EXACT for a radially symmetric solution because `∇T · n = 0` there.
///
/// # Panics
/// If any count is zero, or the radii/sweep are not positive and
/// ordered.
#[must_use]
pub fn annulus_sector(
    counts: [usize; 3],
    r_inner: f64,
    r_outer: f64,
    sweep: f64,
    height: f64,
) -> (TetComplex, Vec<[f64; 3]>) {
    assert!(
        r_inner > 0.0 && r_outer > r_inner && sweep > 0.0 && height > 0.0,
        "annulus_sector needs 0 < r_inner < r_outer and positive sweep/height"
    );
    let [nr, nt, nz] = counts;
    let dr = (r_outer - r_inner) / nr as f64;
    let dt = sweep / nt as f64;
    let dz = height / nz as f64;
    structured_tets(counts, &|i, j, k| {
        let r = r_inner + i as f64 * dr;
        let theta = j as f64 * dt;
        [
            r * fs_math::det::cos(theta),
            r * fs_math::det::sin(theta),
            k as f64 * dz,
        ]
    })
}

/// Radius of a point in the `xy` plane — the classifier the annular
/// fixture's boundary tagging uses.
#[must_use]
pub fn cylindrical_radius(p: [f64; 3]) -> f64 {
    fs_math::det::sqrt(p[0].mul_add(p[0], p[1] * p[1]))
}

/// Split one counter-clockwise triangular prism `(a, b, c) -> (a_top, b_top, c_top)`
/// into 3 positively-oriented conforming tetrahedra using global 2-D base-vertex
/// indices (`base(v) = v % stride`) so every shared vertical quad face uses the
/// unique diagonal `min(u, v)_bottom -> max(u, v)_top`.
fn push_prism_tets(
    tets: &mut Vec<[u32; 4]>,
    bot: [usize; 3],
    top: [usize; 3],
    stride: usize,
) {
    let b0 = bot[0] % stride;
    let b1 = bot[1] % stride;
    let b2 = bot[2] % stride;
    let rot = if b0 <= b1 && b0 <= b2 {
        0
    } else if b1 <= b0 && b1 <= b2 {
        1
    } else {
        2
    };
    let (a, b, c) = (bot[rot], bot[(rot + 1) % 3], bot[(rot + 2) % 3]);
    let (at, bt, ct) = (top[rot], top[(rot + 1) % 3], top[(rot + 2) % 3]);
    #[allow(clippy::cast_possible_truncation)]
    let quad = |i: usize, j: usize, k: usize, l: usize| [i as u32, j as u32, k as u32, l as u32];
    if (b % stride) < (c % stride) {
        tets.push(quad(a, b, c, ct));
        tets.push(quad(a, b, ct, bt));
        tets.push(quad(a, bt, ct, at));
    } else {
        tets.push(quad(a, b, c, bt));
        tets.push(quad(a, bt, c, ct));
        tets.push(quad(a, bt, ct, at));
    }
}

/// A solid circular cylinder of radius `radius` (`r ∈ [0, radius]`) and height
/// `height` (`z ∈ [0, height]`) centred on the `z`-axis, meshed with a pole-free
/// 5-block O-grid (`m = counts[0]` subdivisions per collar/half-square,
/// `nz = counts[1]` axial layers) extruded with conforming global-index prism
/// subdivision.
///
/// The central square `[-a R, a R]^2` (`a = 0.45`, `2m × 2m` quads) is bordered
/// by 4 smooth radial collars (`2m × m` quads each) terminating on `8m` equal
/// chords around `r = radius`. Vertex `iz * stride` (`stride = 12 m^2 + 4 m + 1`)
/// lies at exact `(0, 0, z_iz)` with bounded valence (eliminating polar
/// `O(h^2 log(1/h))` pointwise pole errors so P1 centreline convergence is clean
/// `O(h^2)`). Trigonometry routes through `fs_math::det` for cross-ISA bit
/// determinism.
///
/// # Panics
/// If `m == 0`, `nz == 0`, `!(radius > 0.0)`, or `!(height > 0.0)`.
#[must_use]
pub fn cylinder_grid(
    counts: [usize; 2],
    radius: f64,
    height: f64,
) -> (TetComplex, Vec<[f64; 3]>) {
    let [m, nz] = counts;
    assert!(m >= 1 && nz >= 1, "cylinder_grid needs m >= 1 and nz >= 1");
    assert!(
        radius.is_finite() && radius > 0.0 && height.is_finite() && height > 0.0,
        "cylinder_grid needs finite positive radius and height"
    );
    const A: f64 = 0.45;
    let m_i = isize::try_from(m).expect("m fits in isize");
    let m_f = m as f64;
    let stride = 12 * m * m + 4 * m + 1;
    let mut xy: Vec<[f64; 2]> = Vec::with_capacity(stride);

    // Reserve base index 0 for the exact centreline point (0, 0).
    xy.push([0.0, 0.0]);
    let side_len = 2 * m + 1;
    let mut center_idx = vec![0usize; side_len * side_len];
    let c_slot = |i: isize, j: isize| ((i + m_i) as usize) * side_len + ((j + m_i) as usize);
    for i in -m_i..=m_i {
        for j in -m_i..=m_i {
            if i == 0 && j == 0 {
                center_idx[c_slot(0, 0)] = 0;
            } else {
                let id = xy.len();
                xy.push([radius * A * (i as f64) / m_f, radius * A * (j as f64) / m_f]);
                center_idx[c_slot(i, j)] = id;
            }
        }
    }

    // 4 collar blocks: side in 0..4, t in -m..m (t == m wraps to (side+1)%4, t = -m), s in 1..=m.
    let mut collar_idx = vec![0usize; 4 * (2 * m) * m];
    let r_slot = |side: usize, t: isize, s: usize| {
        ((side * (2 * m)) + ((t + m_i) as usize)) * m + (s - 1)
    };
    for side in 0..4 {
        for t in -m_i..m_i {
            let u = (t as f64) / m_f;
            let (ix, iy) = match side {
                0 => (A, A * u),
                1 => (-A * u, A),
                2 => (-A, -A * u),
                _ => (A * u, -A),
            };
            let theta = ((side as f64) * 0.5 + 0.25 * u) * core::f64::consts::PI;
            let (ox, oy) = (fs_math::det::cos(theta), fs_math::det::sin(theta));
            for s in 1..=m {
                let w = (s as f64) / m_f;
                let id = xy.len();
                xy.push([
                    radius * ((1.0 - w) * ix + w * ox),
                    radius * ((1.0 - w) * iy + w * oy),
                ]);
                collar_idx[r_slot(side, t, s)] = id;
            }
        }
    }
    debug_assert_eq!(xy.len(), stride);

    let collar_pt = |side: usize, t: isize, s: usize| -> usize {
        if s == 0 {
            match side {
                0 => center_idx[c_slot(m_i, t)],
                1 => center_idx[c_slot(-t, m_i)],
                2 => center_idx[c_slot(-m_i, -t)],
                _ => center_idx[c_slot(t, -m_i)],
            }
        } else if t == m_i {
            collar_idx[r_slot((side + 1) % 4, -m_i, s)]
        } else {
            collar_idx[r_slot(side, t, s)]
        }
    };

    let tris_per_layer = 24 * m * m;
    let mut tris: Vec<[usize; 3]> = Vec::with_capacity(tris_per_layer);
    let mut push_quad = |p00: usize, p10: usize, p11: usize, p01: usize, flip: bool| {
        if !flip {
            tris.push([p00, p10, p11]);
            tris.push([p00, p11, p01]);
        } else {
            tris.push([p00, p10, p01]);
            tris.push([p10, p11, p01]);
        }
    };
    for i in -m_i..m_i {
        for j in -m_i..m_i {
            push_quad(
                center_idx[c_slot(i, j)],
                center_idx[c_slot(i + 1, j)],
                center_idx[c_slot(i + 1, j + 1)],
                center_idx[c_slot(i, j + 1)],
                (i + j).rem_euclid(2) != 0,
            );
        }
    }
    for side in 0..4 {
        for t in -m_i..m_i {
            for s in 0..m {
                push_quad(
                    collar_pt(side, t, s),
                    collar_pt(side, t, s + 1),
                    collar_pt(side, t + 1, s + 1),
                    collar_pt(side, t + 1, s),
                    (t + isize::try_from(s).unwrap()).rem_euclid(2) != 0,
                );
            }
        }
    }
    debug_assert_eq!(tris.len(), tris_per_layer);

    let mut positions = Vec::with_capacity((nz + 1) * stride);
    let dz = height / nz as f64;
    for iz in 0..=nz {
        let z = iz as f64 * dz;
        for &[x, y] in &xy {
            positions.push([x, y, z]);
        }
    }
    let mut tets = Vec::with_capacity(nz * tris_per_layer * 3);
    for iz in 0..nz {
        let off_b = iz * stride;
        let off_t = (iz + 1) * stride;
        for &[a, b, c] in &tris {
            push_prism_tets(
                &mut tets,
                [off_b + a, off_b + b, off_b + c],
                [off_t + a, off_t + b, off_t + c],
                stride,
            );
        }
    }
    (TetComplex::from_tets(positions.len(), tets), positions)
}

/// A pole-free spherical-shell patch with radius `r`, polar angle `phi`,
/// and azimuth `theta` on an `nr × nphi × ntheta` Kuhn grid.
///
/// The radial faces carry the spherical-shell Dirichlet data. Constant-polar
/// faces are conical and constant-azimuth faces are planar; both are exactly
/// adiabatic for a radial solution. Excluding the poles keeps the coordinate
/// map injective and every boundary face non-degenerate.
///
/// # Panics
/// If any count is zero, the radii are not positive and ordered, the polar
/// interval touches a pole or is not ordered, or the azimuth sweep is not in
/// `(0, 2*pi)`.
#[must_use]
pub fn spherical_shell_patch(
    counts: [usize; 3],
    r_inner: f64,
    r_outer: f64,
    polar_min: f64,
    polar_max: f64,
    azimuth_sweep: f64,
) -> (TetComplex, Vec<[f64; 3]>) {
    assert!(
        r_inner > 0.0
            && r_outer > r_inner
            && polar_min > 0.0
            && polar_max > polar_min
            && polar_max < core::f64::consts::PI
            && azimuth_sweep > 0.0
            && azimuth_sweep < core::f64::consts::TAU,
        "spherical_shell_patch needs ordered radii, a pole-free polar interval, and a sweep strictly between 0 and 2*pi"
    );
    let [nr, nphi, ntheta] = counts;
    let dr = (r_outer - r_inner) / nr as f64;
    let dphi = (polar_max - polar_min) / nphi as f64;
    let dtheta = azimuth_sweep / ntheta as f64;
    structured_tets(counts, &|i, j, k| {
        let r = r_inner + i as f64 * dr;
        let phi = polar_min + j as f64 * dphi;
        let theta = k as f64 * dtheta;
        let sin_phi = fs_math::det::sin(phi);
        [
            r * sin_phi * fs_math::det::cos(theta),
            r * sin_phi * fs_math::det::sin(theta),
            r * fs_math::det::cos(phi),
        ]
    })
}

/// Euclidean radius — the classifier used by spherical-shell fixtures.
#[must_use]
pub fn spherical_radius(p: [f64; 3]) -> f64 {
    fs_math::det::sqrt(p[0].mul_add(p[0], p[1].mul_add(p[1], p[2] * p[2])))
}
