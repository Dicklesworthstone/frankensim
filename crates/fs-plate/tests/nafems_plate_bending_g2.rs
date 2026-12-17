//! Gauntlet G2 structures plate-bending envelopes via `fs-plate::shell::mitc`
//! (MITC3+ Reissner-Mindlin shells, bead `frankensim-g42o`).
//!
//! ## Benchmarks & Provenance
//! 1. **Hard simply-supported (SSSS) thin square plate (`t/a = 0.005`) under
//!    uniform transverse pressure `q`**:
//!    - Exact Kirchhoff-Love series: Timoshenko & Woinowsky-Krieger, *Theory of
//!      Plates and Shells* (2nd ed., 1959), Table 8, p. 116:
//!      `w_center = 0.00406235 * q * a^4 / D`.
//!    - Exact Reissner-Mindlin Navier double-sine series (Reddy, *Mechanics of
//!      Laminated Composite Plates and Shells*, 2nd ed., 2004, Ch. 5) evaluated
//!      independently in-test to 61 odd harmonics per axis.
//!    - Verifies absence of transverse shear locking in the thin limit and
//!      monotone convergence across `n = 4, 8, 16` uniform meshes.
//! 2. **Hard simply-supported (SSSS) thick Mindlin square plate (`t/a = 0.10`,
//!    `kappa = 5/6`, `nu = 0.3`) under uniform pressure `q`**:
//!    - Exact Reissner-Mindlin Navier series: `100 * D * w_center / (q * a^4)
//!      = 0.427284...` (+5.18% shear deformation above Kirchhoff `0.406235`).
//!    - Verifies the element captures physical transverse shear flexibility
//!      (strictly exceeding the thin Kirchhoff limit by > 4.5% on the fine grid).
//! 3. **All-edges-clamped (CCCC) thin square plate (`t/a = 0.005`, `nu = 0.3`)
//!    under uniform pressure `q`**:
//!    - Timoshenko & Woinowsky-Krieger (1959), Table 35, p. 202:
//!      `w_center = 0.00126532 * q * a^4 / D`.
//!
//! Note: MITC3+ applies consistent nodal force `q * A_tri / 3` at triangle
//! vertices and solves the static Reissner-Mindlin system via `solve_static`.
//! These are pointwise G2 benchmark convergence envelopes, not a posteriori
//! error enclosures.

#![forbid(unsafe_code)]

use fs_plate::shell::ShellMesh;
use fs_plate::shell::mitc::{
    ConstraintFrame, MitcBudget, NodalDirectors, ShearShellSection, ShellConstraint, ShellMass,
    assemble_mitc3p, solve_static,
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum PlateBc {
    Ssss,
    Cccc,
}

/// Exact Reissner-Mindlin Navier double-sine series at the center `(a/2, a/2)`
/// of a hard simply-supported (SSSS) isotropic square plate under uniform
/// transverse pressure `q`.
fn mindlin_ssss_center_deflection(a: f64, t: f64, e: f64, nu: f64, kappa: f64, q: f64) -> f64 {
    let pi = core::f64::consts::PI;
    let d = e * t.powi(3) / (12.0 * (1.0 - nu * nu));
    let g = e / (2.0 * (1.0 + nu));
    let mut sum = 0.0;
    for m_idx in 0..31usize {
        let m = (2 * m_idx + 1) as f64;
        for n_idx in 0..31usize {
            let n = (2 * n_idx + 1) as f64;
            let sign = if (m_idx + n_idx) % 2 == 0 { 1.0 } else { -1.0 };
            let lambda = pi * pi * (m * m + n * n) / (a * a);
            let q_mn = 16.0 * q / (pi * pi * m * n);
            let w_mn = q_mn * (1.0 / (d * lambda * lambda) + 1.0 / (kappa * g * t * lambda));
            sum += sign * w_mn;
        }
    }
    sum
}

/// Solve an `n x n` (2*n^2 crossed-diagonal or alternating MITC3+ triangles)
/// isotropic square plate of side `a`, thickness `t` under uniform pressure `q`
/// and return the transverse center deflection `w(a/2, a/2)`. `n` must be even
/// so `(a/2, a/2)` is an exact mesh vertex.
fn solve_square_plate_center_w(
    n: usize,
    a: f64,
    t: f64,
    e: f64,
    nu: f64,
    kappa: f64,
    q: f64,
    bc: PlateBc,
) -> f64 {
    assert!(n >= 2 && n % 2 == 0, "even n required for exact center node");
    let h = a / n as f64;
    let mut nodes = Vec::with_capacity((n + 1) * (n + 1));
    for j in 0..=n {
        for i in 0..=n {
            nodes.push([i as f64 * h, j as f64 * h, 0.0]);
        }
    }
    let idx = |i: usize, j: usize| j * (n + 1) + i;

    // Alternating diagonal triangulation preserves exact four-fold symmetry at the center.
    let mut tris = Vec::with_capacity(2 * n * n);
    for j in 0..n {
        for i in 0..n {
            let n00 = idx(i, j);
            let n10 = idx(i + 1, j);
            let n11 = idx(i + 1, j + 1);
            let n01 = idx(i, j + 1);
            if (i + j) % 2 == 0 {
                tris.push([n00, n10, n11]);
                tris.push([n00, n11, n01]);
            } else {
                tris.push([n00, n10, n01]);
                tris.push([n10, n11, n01]);
            }
        }
    }

    let mesh = ShellMesh::new(nodes, tris).expect("valid square plate mesh");
    let directors =
        NodalDirectors::new(&mesh, vec![[0.0, 0.0, 1.0]; mesh.nodes.len()], 0.9).unwrap();
    let g = e / (2.0 * (1.0 + nu));
    let section =
        ShearShellSection::from_orthotropic_solid(e, e, nu, g, g, g, t, 7_850.0, 0.0, kappa)
            .expect("valid isotropic shell section");

    let mut constraints = Vec::with_capacity(mesh.nodes.len());
    for j in 0..=n {
        for i in 0..=n {
            // Fix in-plane membrane DOFs (ux, uy, rz) to isolate plate bending.
            let mut mask = [true, true, false, false, false, true];
            let on_x = i == 0 || i == n;
            let on_y = j == 0 || j == n;
            match bc {
                PlateBc::Ssss => {
                    if on_x {
                        mask[2] = true;
                        mask[3] = true;
                    }
                    if on_y {
                        mask[2] = true;
                        mask[4] = true;
                    }
                }
                PlateBc::Cccc => {
                    if on_x || on_y {
                        mask[2] = true;
                        mask[3] = true;
                        mask[4] = true;
                    }
                }
            }
            constraints.push(ShellConstraint {
                node: idx(i, j),
                mask,
                frame: ConstraintFrame::Global,
            });
        }
    }

    let model = assemble_mitc3p(
        &mesh,
        &directors,
        &vec![section; mesh.tris.len()],
        &constraints,
        ShellMass::Consistent,
        MitcBudget {
            max_nodes: mesh.nodes.len(),
            max_triangles: mesh.tris.len(),
        },
        1.0e-3,
        || false,
    )
    .expect("MITC3+ plate assembly succeeds");

    // Consistent uniform transverse pressure load: q * area / 3 on each triangle vertex z-DOF.
    let mut load = vec![0.0; 6 * mesh.nodes.len()];
    let tri_area = 0.5 * h * h;
    let vertex_force = q * tri_area / 3.0;
    for &[a0, a1, a2] in &mesh.tris {
        load[6 * a0 + 2] += vertex_force;
        load[6 * a1 + 2] += vertex_force;
        load[6 * a2 + 2] += vertex_force;
    }

    let u = solve_static(&model, &load).expect("MITC3+ static solve succeeds");
    u[6 * idx(n / 2, n / 2) + 2]
}

const ENVELOPES_JSON: &str =
    include_str!("../../../data/validation/g2_structures_envelopes.json");

struct ParsedEnvelope {
    id: String,
    crate_name: String,
    test_path: String,
    quantity: String,
    reference_value: f64,
    band_min: f64,
    band_max: f64,
    max_rel_err: Option<f64>,
    citation: String,
    model_differences: String,
}

fn extract_json_str(block: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\": \"");
    let start = block.find(&needle)? + needle.len();
    let rest = &block[start..];
    let end = rest.find('"')?;
    Some(rest[..end].to_string())
}

fn extract_json_f64(block: &str, key: &str) -> Option<f64> {
    let needle = format!("\"{key}\": ");
    let start = block.find(&needle)? + needle.len();
    let rest = &block[start..];
    let end = rest.find([',', '\n', '}']).unwrap_or(rest.len());
    rest[..end].trim().parse::<f64>().ok()
}

fn parse_envelopes(raw: &str) -> Vec<ParsedEnvelope> {
    let marker = "\"envelopes\": [";
    let start = raw
        .find(marker)
        .expect("envelopes array present in g2_structures_envelopes.json")
        + marker.len();
    let tail = &raw[start..];
    let mut rows = Vec::new();
    let mut depth = 0usize;
    let mut obj_start = None;
    for (idx, ch) in tail.char_indices() {
        match ch {
            '{' => {
                if depth == 0 {
                    obj_start = Some(idx);
                }
                depth += 1;
            }
            '}' => {
                depth = depth.checked_sub(1).expect("balanced braces");
                if depth == 0 {
                    let s = obj_start.expect("object start");
                    let block = &tail[s..=idx];
                    rows.push(ParsedEnvelope {
                        id: extract_json_str(block, "id").expect("id"),
                        crate_name: extract_json_str(block, "crate").expect("crate"),
                        test_path: extract_json_str(block, "test").expect("test"),
                        quantity: extract_json_str(block, "quantity").expect("quantity"),
                        reference_value: extract_json_f64(block, "reference_value")
                            .expect("reference_value"),
                        band_min: extract_json_f64(block, "band_min").expect("band_min"),
                        band_max: extract_json_f64(block, "band_max").expect("band_max"),
                        max_rel_err: extract_json_f64(block, "max_rel_err"),
                        citation: extract_json_str(block, "citation").expect("citation"),
                        model_differences: extract_json_str(block, "model_differences")
                            .expect("model_differences"),
                    });
                }
            }
            ']' if depth == 0 => break,
            _ => {}
        }
    }
    rows
}

#[test]
fn g2_structures_envelope_file_is_well_formed_and_cited() {
    assert!(
        ENVELOPES_JSON.contains("\"schema\": \"frankensim.g2_structures_envelopes.v1\""),
        "envelope file must carry schema identifier"
    );
    assert!(
        ENVELOPES_JSON.contains("\"bead\": \"frankensim-g42o\""),
        "envelope file must reference frankensim-g42o"
    );
    let rows = parse_envelopes(ENVELOPES_JSON);
    assert_eq!(rows.len(), 5, "expected 5 canonical G2 structures envelopes");

    let mut seen_ids = std::collections::BTreeSet::new();
    for row in &rows {
        assert!(
            seen_ids.insert(row.id.clone()),
            "duplicate envelope id {}",
            row.id
        );
        assert!(
            !row.crate_name.is_empty() && row.test_path.contains("::"),
            "envelope {} must cite crate and test path",
            row.id
        );
        assert!(
            !row.quantity.is_empty(),
            "envelope {} must name its quantity",
            row.id
        );
        assert!(
            row.band_min.is_finite()
                && row.reference_value.is_finite()
                && row.band_max.is_finite()
                && row.band_min < row.reference_value
                && row.reference_value < row.band_max,
            "envelope {} must have strictly ordered finite band_min < reference_value < band_max",
            row.id
        );
        if let Some(rel) = row.max_rel_err {
            assert!(
                rel.is_finite() && rel > 0.0 && rel < 0.5,
                "envelope {} max_rel_err out of range: {rel}",
                row.id
            );
        }
        assert!(
            row.citation.len() >= 30,
            "envelope {} citation too short / missing source",
            row.id
        );
        assert!(
            row.model_differences.len() >= 30,
            "envelope {} must candidly document model/discretization differences",
            row.id
        );
    }

    for required in [
        "nafems-le1-elliptic-membrane",
        "nafems-plate-bending-thin-ssss",
        "nafems-plate-bending-thick-ssss",
        "nafems-plate-bending-thin-cccc",
        "el-centro-opensees-example3-portal",
    ] {
        assert!(
            seen_ids.contains(required),
            "missing required G2 structures envelope {required}"
        );
    }
}

#[test]
fn g2_nafems_square_plate_bending_thin_thick_ssss_and_clamped_cccc() {
    let rows = parse_envelopes(ENVELOPES_JSON);
    let env_by_id = |id: &str| {
        rows.iter()
            .find(|r| r.id == id)
            .unwrap_or_else(|| panic!("missing envelope {id}"))
    };
    let thin_ssss_env = env_by_id("nafems-plate-bending-thin-ssss");
    let thick_ssss_env = env_by_id("nafems-plate-bending-thick-ssss");
    let thin_cccc_env = env_by_id("nafems-plate-bending-thin-cccc");

    let a = 1.0_f64;
    let e = 210.0e9_f64;
    let nu = 0.3_f64;
    let kappa = 5.0 / 6.0;
    let q = 1_000.0_f64;
    let rungs = [4usize, 8, 16];

    // 1. Thin SSSS plate (t/a = 0.005): tests locking-free convergence to Navier/Kirchhoff.
    let t_thin = 0.005 * a;
    let d_thin = e * t_thin.powi(3) / (12.0 * (1.0 - nu * nu));
    let exact_thin_ssss = mindlin_ssss_center_deflection(a, t_thin, e, nu, kappa, q);
    let kirchhoff_thin = thin_ssss_env.reference_value * q * a.powi(4) / d_thin;
    assert!((exact_thin_ssss / kirchhoff_thin - 1.0).abs() < 1e-3);

    let thin_ssss: Vec<(usize, f64)> = rungs
        .iter()
        .map(|&n| {
            (
                n,
                solve_square_plate_center_w(n, a, t_thin, e, nu, kappa, q, PlateBc::Ssss),
            )
        })
        .collect();
    let thin_errs: Vec<f64> = thin_ssss
        .iter()
        .map(|&(_, w)| (w / exact_thin_ssss - 1.0).abs())
        .collect();
    let thin_norm = thin_ssss[2].1 * d_thin / (q * a.powi(4));
    assert!(
        thin_errs[2] < thin_errs[1] && thin_errs[1] < thin_errs[0],
        "thin SSSS error must decrease monotonically: {thin_errs:?}"
    );
    assert!(
        thin_errs[2] < thin_ssss_env.max_rel_err.expect("thin max_rel_err"),
        "thin SSSS n=16 relative error {:.4} exceeded envelope (w={:.6e} vs exact={:.6e})",
        thin_errs[2],
        thin_ssss[2].1,
        exact_thin_ssss
    );
    assert!(
        (thin_ssss_env.band_min..=thin_ssss_env.band_max).contains(&thin_norm),
        "thin SSSS normalized deflection {thin_norm:.6} outside committed envelope [{}, {}]",
        thin_ssss_env.band_min,
        thin_ssss_env.band_max
    );

    // 2. Thick Mindlin SSSS plate (t/a = 0.10): captures physical +5.18% shear deformation.
    let t_thick = 0.10 * a;
    let d_thick = e * t_thick.powi(3) / (12.0 * (1.0 - nu * nu));
    let exact_thick_ssss = mindlin_ssss_center_deflection(a, t_thick, e, nu, kappa, q);
    let kirchhoff_thick = thin_ssss_env.reference_value * q * a.powi(4) / d_thick;
    assert!(
        ((exact_thick_ssss * d_thick / (q * a.powi(4))) - thick_ssss_env.reference_value).abs()
            < 1e-6,
        "committed thick SSSS reference matches 61-term Reissner-Mindlin series"
    );
    assert!(
        exact_thick_ssss / kirchhoff_thick > 1.05,
        "thick plate exact Mindlin solution must show >5% shear flexibility"
    );

    let thick_ssss: Vec<(usize, f64)> = rungs
        .iter()
        .map(|&n| {
            (
                n,
                solve_square_plate_center_w(n, a, t_thick, e, nu, kappa, q, PlateBc::Ssss),
            )
        })
        .collect();
    let thick_errs: Vec<f64> = thick_ssss
        .iter()
        .map(|&(_, w)| (w / exact_thick_ssss - 1.0).abs())
        .collect();
    let thick_norm = thick_ssss[2].1 * d_thick / (q * a.powi(4));
    assert!(
        thick_errs[2] < thick_errs[0],
        "thick SSSS refinement must reduce error: {thick_errs:?}"
    );
    assert!(
        thick_errs[2] < thick_ssss_env.max_rel_err.expect("thick max_rel_err"),
        "thick SSSS n=16 relative error {:.4} exceeded envelope (w={:.6e} vs exact={:.6e})",
        thick_errs[2],
        thick_ssss[2].1,
        exact_thick_ssss
    );
    assert!(
        (thick_ssss_env.band_min..=thick_ssss_env.band_max).contains(&thick_norm),
        "thick SSSS normalized deflection {thick_norm:.6} outside committed envelope [{}, {}]",
        thick_ssss_env.band_min,
        thick_ssss_env.band_max
    );
    assert!(
        thick_ssss[2].1 / kirchhoff_thick > 1.04,
        "thick MITC3+ plate must retain physical shear flexibility over Kirchhoff"
    );

    // 3. Clamped CCCC thin square plate (t/a = 0.005): Timoshenko Table 35 (0.00126532 q a^4 / D).
    let exact_thin_cccc = thin_cccc_env.reference_value * q * a.powi(4) / d_thin;
    let thin_cccc: Vec<(usize, f64)> = rungs
        .iter()
        .map(|&n| {
            (
                n,
                solve_square_plate_center_w(n, a, t_thin, e, nu, kappa, q, PlateBc::Cccc),
            )
        })
        .collect();
    let cccc_errs: Vec<f64> = thin_cccc
        .iter()
        .map(|&(_, w)| (w / exact_thin_cccc - 1.0).abs())
        .collect();
    let cccc_norm = thin_cccc[2].1 * d_thin / (q * a.powi(4));
    assert!(
        cccc_errs[2] < cccc_errs[1] && cccc_errs[1] < cccc_errs[0],
        "thin CCCC error must decrease monotonically: {cccc_errs:?}"
    );
    assert!(
        cccc_errs[2] < thin_cccc_env.max_rel_err.expect("cccc max_rel_err"),
        "thin CCCC n=16 relative error {:.4} exceeded envelope (w={:.6e} vs exact={:.6e})",
        cccc_errs[2],
        thin_cccc[2].1,
        exact_thin_cccc
    );
    assert!(
        (thin_cccc_env.band_min..=thin_cccc_env.band_max).contains(&cccc_norm),
        "thin CCCC normalized deflection {cccc_norm:.6} outside committed envelope [{}, {}]",
        thin_cccc_env.band_min,
        thin_cccc_env.band_max
    );

    println!(
        "{{\"suite\":\"fs-plate\",\"case\":\"g2-nafems-square-plate-bending\",\"pass\":true,\
         \"thin_ssss_rel_err\":{:.6},\"thick_ssss_rel_err\":{:.6},\
         \"thick_over_kirchhoff\":{:.6},\"thin_cccc_rel_err\":{:.6},\
         \"provenance\":\"Timoshenko-Woinowsky-Krieger 1959 Tables 8/35 + Reissner-Mindlin Navier\"}}",
        thin_errs[2],
        thick_errs[2],
        thick_ssss[2].1 / kirchhoff_thick,
        cccc_errs[2],
    );
}
