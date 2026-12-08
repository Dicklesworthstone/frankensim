//! Gauntlet G0/G1 tests for exact closed-mesh (`C = 20`), thin-shell (`C = 12`),
//! and convex-hull (`C = 20`) inertia integration in `fs-mbd-material`.

use fs_ga::Mat3;
use fs_geom::Point3;
use fs_math::det;
use fs_mbd_material::mesh_inertia::{
    DEFAULT_TRIANGLE_RTOL, MeshInertiaError, MeshInertiaMode, balance_inertia_to_mean,
    check_inertia_triangle_inequality, compute_mesh_inertia, compute_soup_inertia,
    jacobi_symmetric_3x3,
};
use fs_rep_mesh::Soup;
use std::collections::BTreeMap;

fn assert_rel_close(actual: f64, expected: f64, tol: f64, label: &str) {
    let scale = expected.abs().max(1.0);
    assert!(
        (actual - expected).abs() <= tol * scale,
        "{label}: expected {expected:.16e}, got {actual:.16e} (diff {:.3e})",
        (actual - expected).abs()
    );
}

fn box_mesh(a: f64, b: f64, c: f64, offset: [f64; 3]) -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
    let (hx, hy, hz) = (0.5 * a, 0.5 * b, 0.5 * c);
    let [ox, oy, oz] = offset;
    let verts = vec![
        [ox - hx, oy - hy, oz - hz], // 0
        [ox + hx, oy - hy, oz - hz], // 1
        [ox + hx, oy + hy, oz - hz], // 2
        [ox - hx, oy + hy, oz - hz], // 3
        [ox - hx, oy - hy, oz + hz], // 4
        [ox + hx, oy - hy, oz + hz], // 5
        [ox + hx, oy + hy, oz + hz], // 6
        [ox - hx, oy + hy, oz + hz], // 7
    ];
    // Outward counter-clockwise faces.
    let tris = vec![
        [0, 2, 1],
        [0, 3, 2], // -z
        [4, 5, 6],
        [4, 6, 7], // +z
        [0, 1, 5],
        [0, 5, 4], // -y
        [2, 3, 7],
        [2, 7, 6], // +y
        [0, 4, 7],
        [0, 7, 3], // -x
        [1, 2, 6],
        [1, 6, 5], // +x
    ];
    (verts, tris)
}

fn regular_prism_mesh(sides: usize, radius: f64, height: f64) -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
    let hz = 0.5 * height;
    let mut verts = Vec::with_capacity(2 * sides + 2);
    verts.push([0.0, 0.0, -hz]); // 0: bottom center
    verts.push([0.0, 0.0, hz]); // 1: top center
    for i in 0..sides {
        let theta = 2.0 * core::f64::consts::PI * (i as f64) / (sides as f64);
        let x = radius * det::cos(theta);
        let y = radius * det::sin(theta);
        verts.push([x, y, -hz]);
        verts.push([x, y, hz]);
    }
    let mut tris = Vec::with_capacity(4 * sides);
    for i in 0..sides {
        let next = (i + 1) % sides;
        let b0 = (2 + 2 * i) as u32;
        let t0 = (2 + 2 * i + 1) as u32;
        let b1 = (2 + 2 * next) as u32;
        let t1 = (2 + 2 * next + 1) as u32;
        tris.push([0, b1, b0]); // bottom (-z outward)
        tris.push([1, t0, t1]); // top (+z outward)
        tris.push([b0, b1, t1]); // side 1
        tris.push([b0, t1, t0]); // side 2
    }
    (verts, tris)
}

fn octahedron_mesh(radius: f64) -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
    let verts = vec![
        [radius, 0.0, 0.0],  // 0: +x
        [-radius, 0.0, 0.0], // 1: -x
        [0.0, radius, 0.0],  // 2: +y
        [0.0, -radius, 0.0], // 3: -y
        [0.0, 0.0, radius],  // 4: +z
        [0.0, 0.0, -radius], // 5: -z
    ];
    let tris = vec![
        [0, 2, 4],
        [2, 1, 4],
        [1, 3, 4],
        [3, 0, 4],
        [2, 0, 5],
        [1, 2, 5],
        [3, 1, 5],
        [0, 3, 5],
    ];
    (verts, tris)
}

fn icosphere_mesh(radius: f64, subdivisions: usize) -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
    let phi = 0.5 * (1.0 + det::sqrt(5.0));
    let raw = [
        [-1.0, phi, 0.0],
        [1.0, phi, 0.0],
        [-1.0, -phi, 0.0],
        [1.0, -phi, 0.0],
        [0.0, -1.0, phi],
        [0.0, 1.0, phi],
        [0.0, -1.0, -phi],
        [0.0, 1.0, -phi],
        [phi, 0.0, -1.0],
        [phi, 0.0, 1.0],
        [-phi, 0.0, -1.0],
        [-phi, 0.0, 1.0],
    ];
    let normalize = |v: [f64; 3]| -> [f64; 3] {
        let inv = radius / det::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        [v[0] * inv, v[1] * inv, v[2] * inv]
    };
    let mut verts: Vec<[f64; 3]> = raw.into_iter().map(normalize).collect();
    let mut tris: Vec<[u32; 3]> = vec![
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];
    for _ in 0..subdivisions {
        let mut cache: BTreeMap<(u32, u32), u32> = BTreeMap::new();
        let mut next = Vec::with_capacity(tris.len() * 4);
        let mut midpoint = |a: u32, b: u32, vs: &mut Vec<[f64; 3]>| -> u32 {
            let key = if a < b { (a, b) } else { (b, a) };
            if let Some(&idx) = cache.get(&key) {
                return idx;
            }
            let va = vs[a as usize];
            let vb = vs[b as usize];
            let m = normalize([
                0.5 * (va[0] + vb[0]),
                0.5 * (va[1] + vb[1]),
                0.5 * (va[2] + vb[2]),
            ]);
            let idx = vs.len() as u32;
            vs.push(m);
            cache.insert(key, idx);
            idx
        };
        for [a, b, c] in tris {
            let ab = midpoint(a, b, &mut verts);
            let bc = midpoint(b, c, &mut verts);
            let ca = midpoint(c, a, &mut verts);
            next.push([a, ab, ca]);
            next.push([b, bc, ab]);
            next.push([c, ca, bc]);
            next.push([ab, bc, ca]);
        }
        tris = next;
    }
    (verts, tris)
}

#[test]
fn exact_c20_cube_prism_octahedron_icosphere_and_negative_scale() {
    // 1. Shifted anisotropic rectangular box (tests zero orbital cancellation far from origin!).
    let (a, b, c) = (2.0, 3.0, 5.0);
    let rho = 1250.0;
    let offset = [100.0, -50.0, 25.0];
    let (verts, tris) = box_mesh(a, b, c, offset);
    let res = compute_mesh_inertia(&verts, &tris, [1.0, 1.0, 1.0], rho, MeshInertiaMode::Exact)
        .expect("exact box");
    let vol = a * b * c;
    let mass = rho * vol;
    assert_eq!(res.denominator_c, 20);
    assert!(!res.winding_flipped);
    assert_rel_close(res.measure, vol, 1.0e-13, "box vol");
    assert_rel_close(res.mass_kg, mass, 1.0e-13, "box mass");
    assert_rel_close(res.center_of_mass_m.x, offset[0], 1.0e-12, "box com.x");
    assert_rel_close(res.center_of_mass_m.y, offset[1], 1.0e-12, "box com.y");
    assert_rel_close(res.center_of_mass_m.z, offset[2], 1.0e-12, "box com.z");
    let ix = mass * (b * b + c * c) / 12.0;
    let iy = mass * (a * a + c * c) / 12.0;
    let iz = mass * (a * a + b * b) / 12.0;
    assert_rel_close(res.inertia_com.m[0], ix, 1.0e-12, "box Ixx");
    assert_rel_close(res.inertia_com.m[4], iy, 1.0e-12, "box Iyy");
    assert_rel_close(res.inertia_com.m[8], iz, 1.0e-12, "box Izz");
    assert!(res.inertia_com.m[1].abs() < 1.0e-9);
    // Ascending principal order: iz <= iy <= ix.
    assert_rel_close(res.principal.moments[0], iz, 1.0e-12, "box I0");
    assert_rel_close(res.principal.moments[1], iy, 1.0e-12, "box I1");
    assert_rel_close(res.principal.moments[2], ix, 1.0e-12, "box I2");

    // 2. Negative-scale reflection flips winding and matches exact scaled box.
    let scale = [-2.0, 1.5, 0.5];
    let (uverts, utris) = box_mesh(1.0, 1.0, 1.0, [0.0, 0.0, 0.0]);
    let sres = compute_mesh_inertia(&uverts, &utris, scale, 800.0, MeshInertiaMode::Exact)
        .expect("neg-scale box");
    assert!(sres.winding_flipped);
    let sm = 800.0 * 2.0 * 1.5 * 0.5;
    assert_rel_close(sres.mass_kg, sm, 1.0e-13, "neg-scale mass");
    assert_rel_close(
        sres.inertia_com.m[0],
        sm * (1.5 * 1.5 + 0.5 * 0.5) / 12.0,
        1.0e-13,
        "neg-scale Ixx",
    );

    // 3. Regular N-gonal prism: exact polyhedral formula to <= 1e-12 AND smooth cylinder convergence.
    let n = 64usize;
    let r = 0.4;
    let h = 1.2;
    let alpha = 2.0 * core::f64::consts::PI / (n as f64);
    let (pverts, ptris) = regular_prism_mesh(n, r, h);
    let pres = compute_mesh_inertia(&pverts, &ptris, [1.0, 1.0, 1.0], 1000.0, MeshInertiaMode::Exact)
        .expect("exact prism");
    let pvol = 0.5 * (n as f64) * r * r * det::sin(alpha) * h;
    let pmass = 1000.0 * pvol;
    let r2_mean = r * r * (2.0 + det::cos(alpha)) / 6.0;
    let pizz = pmass * r2_mean;
    let pitr = pmass * (0.5 * r2_mean + h * h / 12.0);
    assert_rel_close(pres.measure, pvol, 1.0e-13, "prism vol");
    assert_rel_close(pres.inertia_com.m[8], pizz, 1.0e-12, "prism Izz");
    assert_rel_close(pres.inertia_com.m[0], pitr, 1.0e-12, "prism Ixx");
    assert_rel_close(pres.inertia_com.m[4], pitr, 1.0e-12, "prism Iyy");
    // Smooth cylinder approximation within ~0.2% at N=64.
    let cyl_vol = core::f64::consts::PI * r * r * h;
    assert!((pres.measure - cyl_vol).abs() / cyl_vol < 2.0e-3);

    // 4. Regular octahedron: exact V = 4/3 R^3, I = m R^2 / 5.
    let or = 0.75;
    let (overts, otris) = octahedron_mesh(or);
    let ores = compute_mesh_inertia(&overts, &otris, [1.0, 1.0, 1.0], 500.0, MeshInertiaMode::Exact)
        .expect("exact octahedron");
    let ovol = (4.0 / 3.0) * or * or * or;
    let omass = 500.0 * ovol;
    let oi = omass * or * or / 5.0;
    assert_rel_close(ores.measure, ovol, 1.0e-13, "oct vol");
    assert_rel_close(ores.inertia_com.m[0], oi, 1.0e-13, "oct Ixx");
    assert_rel_close(ores.inertia_com.m[4], oi, 1.0e-13, "oct Iyy");
    assert_rel_close(ores.inertia_com.m[8], oi, 1.0e-13, "oct Izz");

    // 5. Subdivided icosphere (C=20): isotropic tensor, converging to 4/3 pi R^3 and 2/5 m R^2.
    let sr = 0.5;
    let (iverts, itris) = icosphere_mesh(sr, 3);
    let ires = compute_mesh_inertia(&iverts, &itris, [1.0, 1.0, 1.0], 1000.0, MeshInertiaMode::Exact)
        .expect("icosphere");
    // Exact isotropy across all 3 axes for regular subdivided icosahedron.
    assert_rel_close(ires.inertia_com.m[0], ires.inertia_com.m[4], 1.0e-13, "ico iso xy");
    assert_rel_close(ires.inertia_com.m[0], ires.inertia_com.m[8], 1.0e-13, "ico iso xz");
    let sph_v = (4.0 * core::f64::consts::PI / 3.0) * sr * sr * sr;
    assert!((ires.measure - sph_v).abs() / sph_v < 0.02);
    assert!(ires.inertia_com.m[0] < 0.4 * ires.mass_kg * sr * sr);
    assert!((ires.inertia_com.m[0] - 0.4 * ires.mass_kg * sr * sr).abs() / ires.inertia_com.m[0] < 0.02);

    // 6. Soup adapter check.
    let soup = Soup {
        positions: overts.iter().map(|&[x, y, z]| Point3::new(x, y, z)).collect(),
        triangles: otris,
    };
    let soup_res = compute_soup_inertia(&soup, [1.0, 1.0, 1.0], 500.0, MeshInertiaMode::Exact)
        .expect("soup octahedron");
    assert_rel_close(soup_res.mass_kg, ores.mass_kg, 1.0e-15, "soup mass parity");
}

#[test]
fn thin_shell_c12_and_convex_hull_c20() {
    // 1. Thin closed box shell [a, b, c] with thickness t: exact 6-plate formula.
    let (a, b, c) = (1.2, 0.8, 0.6);
    let rho = 2700.0;
    let t = 0.002;
    let sigma = rho * t;
    let (verts, tris) = box_mesh(a, b, c, [1.0, -2.0, 3.0]);
    let res = compute_mesh_inertia(
        &verts,
        &tris,
        [1.0, 1.0, 1.0],
        rho,
        MeshInertiaMode::Shell { thickness_m: t },
    )
    .expect("box shell");
    assert_eq!(res.denominator_c, 12);
    let area = 2.0 * (a * b + b * c + c * a);
    let mass = sigma * area;
    // Exact I_xx of 6 rectangular faces with areal density sigma:
    //   2 faces perp x (area b*c, dist a/2): 2 * sigma * b*c * (b^2 + c^2) / 12
    //   2 faces perp y (area a*c, dist b/2): 2 * sigma * a*c * (c^2/12 + b^2/4)
    //   2 faces perp z (area a*b, dist c/2): 2 * sigma * a*b * (b^2/12 + c^2/4)
    let ix_exact = 2.0
        * sigma
        * (b * c * (b * b + c * c) / 12.0
            + a * c * (c * c / 12.0 + b * b / 4.0)
            + a * b * (b * b / 12.0 + c * c / 4.0));
    let iy_exact = 2.0
        * sigma
        * (a * c * (a * a + c * c) / 12.0
            + b * c * (c * c / 12.0 + a * a / 4.0)
            + a * b * (a * a / 12.0 + c * c / 4.0));
    let iz_exact = 2.0
        * sigma
        * (a * b * (a * a + b * b) / 12.0
            + b * c * (b * b / 12.0 + a * a / 4.0)
            + a * c * (a * a / 12.0 + b * b / 4.0));
    assert_rel_close(res.measure, area, 1.0e-13, "shell area");
    assert_rel_close(res.mass_kg, mass, 1.0e-13, "shell mass");
    assert_rel_close(res.inertia_com.m[0], ix_exact, 1.0e-12, "shell Ixx");
    assert_rel_close(res.inertia_com.m[4], iy_exact, 1.0e-12, "shell Iyy");
    assert_rel_close(res.inertia_com.m[8], iz_exact, 1.0e-12, "shell Izz");

    // 2. Thin octahedron shell: 8 equilateral triangles of radius R -> exact A = 4*sqrt(3)*R^2, I = m*R^2/3.
    let r = 0.6;
    let (overts, otris) = octahedron_mesh(r);
    let osh = compute_mesh_inertia(
        &overts,
        &otris,
        [1.0, 1.0, 1.0],
        1000.0,
        MeshInertiaMode::Shell { thickness_m: 0.005 },
    )
    .expect("octahedron shell");
    let oa = 4.0 * det::sqrt(3.0) * r * r;
    let om = 1000.0 * 0.005 * oa;
    let oi = om * r * r / 3.0;
    assert_rel_close(osh.measure, oa, 1.0e-13, "oct shell area");
    assert_rel_close(osh.inertia_com.m[0], oi, 1.0e-13, "oct shell Ixx");
    assert_rel_close(osh.inertia_com.m[4], oi, 1.0e-13, "oct shell Iyy");
    assert_rel_close(osh.inertia_com.m[8], oi, 1.0e-13, "oct shell Izz");

    // 3. Spherical shell icosphere converges to A = 4 pi R^2 and I = 2/3 m R^2.
    let (iverts, itris) = icosphere_mesh(1.0, 3);
    let ish = compute_mesh_inertia(
        &iverts,
        &itris,
        [1.0, 1.0, 1.0],
        100.0,
        MeshInertiaMode::Shell { thickness_m: 0.01 },
    )
    .expect("ico shell");
    assert_rel_close(ish.inertia_com.m[0], ish.inertia_com.m[4], 1.0e-13, "ish iso");
    let i_sphere_shell = (2.0 / 3.0) * ish.mass_kg;
    assert!((ish.inertia_com.m[0] - i_sphere_shell).abs() / i_sphere_shell < 0.015);

    // 4. Open single plate succeeds under Shell mode (flat lamina I_zz = I_xx + I_yy).
    let plate_v = vec![
        [-0.5, -0.25, 0.0],
        [0.5, -0.25, 0.0],
        [0.5, 0.25, 0.0],
        [-0.5, 0.25, 0.0],
    ];
    let plate_t = vec![[0, 1, 2], [0, 2, 3]];
    let plate = compute_mesh_inertia(
        &plate_v,
        &plate_t,
        [1.0, 1.0, 1.0],
        1000.0,
        MeshInertiaMode::Shell { thickness_m: 0.01 },
    )
    .expect("open plate shell");
    let pm = 1000.0 * 0.01 * 1.0 * 0.5;
    assert_rel_close(plate.inertia_com.m[0], pm * 0.25 / 12.0, 1.0e-13, "plate Ixx");
    assert_rel_close(plate.inertia_com.m[4], pm * 1.0 / 12.0, 1.0e-13, "plate Iyy");
    assert_rel_close(plate.inertia_com.m[8], pm * 1.25 / 12.0, 1.0e-13, "plate Izz");

    // 5. Convex mode wraps interior concave vertices back to exact outer box!
    let (mut cverts, _) = box_mesh(2.0, 4.0, 6.0, [0.0, 0.0, 0.0]);
    cverts.push([0.1, -0.2, 0.3]);
    cverts.push([-0.5, 0.5, -1.0]);
    let cres = compute_mesh_inertia(&cverts, &[], [1.0, 1.0, 1.0], 500.0, MeshInertiaMode::Convex)
        .expect("convex hull box");
    let cm = 500.0 * 48.0;
    assert_eq!(cres.denominator_c, 20);
    assert_rel_close(cres.mass_kg, cm, 1.0e-12, "convex mass");
    assert_rel_close(cres.inertia_com.m[0], cm * (16.0 + 36.0) / 12.0, 1.0e-12, "convex Ixx");
    assert_rel_close(cres.inertia_com.m[4], cm * (4.0 + 36.0) / 12.0, 1.0e-12, "convex Iyy");
    assert_rel_close(cres.inertia_com.m[8], cm * (4.0 + 16.0) / 12.0, 1.0e-12, "convex Izz");
}

#[test]
fn exact_mesh_refuses_open_flipped_inverted_and_bad_tensors() {
    let (verts, tris) = box_mesh(1.0, 1.0, 1.0, [0.0, 0.0, 0.0]);

    // 1. Open boundary hole (remove one triangle).
    let open = &tris[..tris.len() - 1];
    assert!(matches!(
        compute_mesh_inertia(&verts, open, [1.0, 1.0, 1.0], 1.0, MeshInertiaMode::Exact),
        Err(MeshInertiaError::OpenBoundaryEdge { .. })
    ));

    // 2. One flipped triangle -> duplicate directed half-edge.
    let mut flipped_one = tris.clone();
    flipped_one[0].swap(1, 2);
    assert!(matches!(
        compute_mesh_inertia(
            &verts,
            &flipped_one,
            [1.0, 1.0, 1.0],
            1.0,
            MeshInertiaMode::Exact
        ),
        Err(MeshInertiaError::DuplicateDirectedHalfEdge { .. })
    ));

    // 3. All triangles inverted -> negative enclosed volume.
    let inverted: Vec<[u32; 3]> = tris.iter().map(|&[a, b, c]| [a, c, b]).collect();
    assert!(matches!(
        compute_mesh_inertia(
            &verts,
            &inverted,
            [1.0, 1.0, 1.0],
            1.0,
            MeshInertiaMode::Exact
        ),
        Err(MeshInertiaError::NegativeVolume { .. })
    ));

    // 4. Invalid scale / density / thickness.
    assert!(matches!(
        compute_mesh_inertia(&verts, &tris, [1.0, 0.0, 1.0], 1.0, MeshInertiaMode::Exact),
        Err(MeshInertiaError::InvalidScale(_))
    ));
    assert!(matches!(
        compute_mesh_inertia(&verts, &tris, [1.0, 1.0, 1.0], 0.0, MeshInertiaMode::Exact),
        Err(MeshInertiaError::InvalidDensity(_))
    ));
    assert!(matches!(
        compute_mesh_inertia(
            &verts,
            &tris,
            [1.0, 1.0, 1.0],
            1.0,
            MeshInertiaMode::Shell { thickness_m: -0.01 }
        ),
        Err(MeshInertiaError::InvalidThickness(_))
    ));

    // 5. Jacobi eigensolver + triangle inequality + BalanceToMean helper.
    let bad = Mat3 {
        m: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 5.0],
    };
    let eig = jacobi_symmetric_3x3(bad).expect("eig");
    assert_eq!(eig.moments, [1.0, 1.0, 5.0]);
    assert!(matches!(
        check_inertia_triangle_inequality(eig.moments, DEFAULT_TRIANGLE_RTOL),
        Err(MeshInertiaError::TriangleInequalityViolation { deficit, .. })
            if (deficit - 3.0).abs() < 1.0e-14
    ));
    let (repaired, orig, rep) = balance_inertia_to_mean(bad).expect("balance");
    assert_eq!(orig, [1.0, 1.0, 5.0]);
    let mean = 7.0 / 3.0;
    assert_rel_close(rep[0], mean, 1.0e-15, "mean");
    assert_rel_close(repaired.m[0], mean, 1.0e-15, "repaired diag");
}
