//! E4 Hiptmair–Xu / AMS auxiliary-space preconditioner verification, robustness
//! sweeps (mesh refinement + coefficient contrast), multiply-connected torus
//! cohomology necessity proof, mutation/refusal battery, and release no-mock
//! gate for `frankensim-ext-solver-hx-preconditioner-12l2`.


use fs_feec::{
    ElementGeometry, betti_numbers, circulation, element_geometry, galerkin_star, harmonic_basis,
    incidence_to_csr, kuhn_cube, masked_cube_grid, on_unit_cube_boundary, stiffness,
};
use fs_solver::{
    CheckedCgConfig, CsrOp, FgmresState, HiptmairXuPreconditioner, HxBoundaryClass, HxBudgets,
    HxConfig, HxCycle, HxError, HxSmootherKind, HxTopologyClass, SolverRunProgress, checked_cg,
    dot, norm2, solve_hx_spd,
};
use fs_sparse::ops::symmetrize;
use fs_sparse::precond::{IdentityPrecond, Precond};
use fs_sparse::{Coo, Csr};

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Cellwise-weighted Whitney degree-1 mass matrix `M_1(beta)` (cross-checked against `galerkin_star`).
fn weighted_whitney_m1(
    edges: &[[u32; 2]],
    tets: &[[u32; 4]],
    geo: &ElementGeometry,
    weights: &[f64],
) -> Csr {
    let mut coo = Coo::with_capacity(edges.len(), edges.len(), tets.len() * 36);
    for (m, (&tet, &w)) in tets.iter().zip(weights).enumerate() {
        let vol = geo.vol_signed[m].abs();
        let s = |p: usize, q: usize| if p == q { vol / 10.0 } else { vol / 20.0 };
        let gr = &geo.gram[m];
        let mut locals = [(0usize, 0usize, 0usize); 6];
        let mut idx = 0usize;
        for p in 0..4 {
            for q in (p + 1)..4 {
                let (gu, gv) = if tet[p] < tet[q] { (p, q) } else { (q, p) };
                let key = [tet[gu], tet[gv]];
                let e = edges.binary_search(&key).expect("edge lookup");
                locals[idx] = (e, gu, gv);
                idx += 1;
            }
        }
        for &(e, a, b) in &locals {
            for &(f, cc, d) in &locals {
                let val = w
                    * (s(a, cc) * gr[b][d] + s(b, d) * gr[a][cc]
                        - s(a, d) * gr[b][cc]
                        - s(b, cc) * gr[a][d]);
                coo.push(e, f, val);
            }
        }
    }
    symmetrize(&coo.assemble())
}

/// Cellwise-weighted Whitney degree-2 mass matrix `M_2(nu)` (cross-checked against `galerkin_star`).
fn weighted_whitney_m2(
    faces: &[[u32; 3]],
    tets: &[[u32; 4]],
    geo: &ElementGeometry,
    weights: &[f64],
) -> Csr {
    let mut coo = Coo::with_capacity(faces.len(), faces.len(), tets.len() * 16);
    for (m, (&tet, &w)) in tets.iter().zip(weights).enumerate() {
        let vol = geo.vol_signed[m].abs();
        let s = |p: usize, q: usize| if p == q { vol / 10.0 } else { vol / 20.0 };
        let g = &geo.grads[m];
        let mut local_faces = [(0usize, [0usize; 3], [[0.0; 3]; 3]); 4];
        for omit in 0..4 {
            let mut tri = [0u32; 3];
            let mut c = 0usize;
            for (i, &v) in tet.iter().enumerate() {
                if i != omit {
                    tri[c] = v;
                    c += 1;
                }
            }
            tri.sort_unstable();
            let loc = |v: u32| tet.iter().position(|&t| t == v).expect("tet vertex");
            let (la, lb, lc) = (loc(tri[0]), loc(tri[1]), loc(tri[2]));
            let u = [
                cross3(g[lb], g[lc]),
                cross3(g[lc], g[la]),
                cross3(g[la], g[lb]),
            ];
            let f = faces.binary_search(&tri).expect("face lookup");
            local_faces[omit] = (f, [la, lb, lc], u);
        }
        for (fi, li, ui) in &local_faces {
            for (fj, lj, uj) in &local_faces {
                let mut val = 0.0_f64;
                for p in 0..3 {
                    for q in 0..3 {
                        val += 4.0 * s(li[p], lj[q]) * dot3(ui[p], uj[q]);
                    }
                }
                coo.push(*fi, *fj, w * val);
            }
        }
    }
    symmetrize(&coo.assemble())
}

fn add_csr(a: &Csr, b: &Csr) -> Csr {
    assert_eq!(a.nrows(), b.nrows());
    assert_eq!(a.ncols(), b.ncols());
    let mut coo = Coo::with_capacity(a.nrows(), a.ncols(), a.nnz() + b.nnz());
    for r in 0..a.nrows() {
        let (ca, va) = a.row(r);
        for (&c, &v) in ca.iter().zip(va) {
            coo.push(r, c, v);
        }
        let (cb, vb) = b.row(r);
        for (&c, &v) in cb.iter().zip(vb) {
            coo.push(r, c, v);
        }
    }
    symmetrize(&coo.assemble())
}

fn restrict_csr(full: &Csr, free: &[usize]) -> Csr {
    let n = full.nrows();
    let mut map = vec![usize::MAX; n];
    for (i, &idx) in free.iter().enumerate() {
        map[idx] = i;
    }
    let mut row_ptr = Vec::with_capacity(free.len() + 1);
    row_ptr.push(0);
    let mut cols = Vec::new();
    let mut vals = Vec::new();
    for &r in free {
        let (c_slice, v_slice) = full.row(r);
        for (&c, &v) in c_slice.iter().zip(v_slice) {
            let j = map[c];
            if j != usize::MAX {
                cols.push(j);
                vals.push(v);
            }
        }
        row_ptr.push(cols.len());
    }
    Csr::from_parts(free.len(), free.len(), row_ptr, cols, vals)
}

struct DiagJacobi {
    inv_diag: Vec<f64>,
}

impl DiagJacobi {
    fn from_csr(a: &Csr) -> Self {
        Self {
            inv_diag: (0..a.nrows()).map(|r| 1.0 / a.get(r, r)).collect(),
        }
    }
}

impl Precond for DiagJacobi {
    fn apply(&self, r: &[f64], z: &mut [f64]) {
        for ((zi, &ri), &inv) in z.iter_mut().zip(r).zip(&self.inv_diag) {
            *zi = ri * inv;
        }
    }
}

fn default_budgets() -> HxBudgets {
    HxBudgets {
        max_edges: 50_000,
        max_vertices: 20_000,
        max_harmonics: 16,
        max_nnz: 5_000_000,
    }
}

fn build_cube_curl_curl(
    n: usize,
    dirichlet: bool,
    nu_fn: impl Fn([f64; 3]) -> f64,
    beta_fn: impl Fn([f64; 3]) -> f64,
) -> (
    Csr,
    Vec<[u32; 2]>,
    Vec<[f64; 3]>,
    Vec<usize>,
    Vec<bool>,
) {
    let (complex, positions) = kuhn_cube(n);
    let geo = element_geometry(&complex, &positions);
    let mut nu = Vec::with_capacity(complex.tets.len());
    let mut beta = Vec::with_capacity(complex.tets.len());
    for tet in &complex.tets {
        let mut c = [0.0_f64; 3];
        for &v in tet {
            for axis in 0..3 {
                c[axis] += 0.25 * positions[v as usize][axis];
            }
        }
        nu.push(nu_fn(c));
        beta.push(beta_fn(c));
    }
    let m2 = weighted_whitney_m2(&complex.faces, &complex.tets, &geo, &nu);
    let m1 = weighted_whitney_m1(&complex.edges, &complex.tets, &geo, &beta);
    let d1 = incidence_to_csr(&complex.d1());
    let curl_curl = stiffness(&d1, &m2);
    let full = add_csr(&curl_curl, &m1);

    let fixed_vertices: Vec<bool> = positions
        .iter()
        .map(|&p| dirichlet && on_unit_cube_boundary(p))
        .collect();
    let free_edges: Vec<usize> = complex
        .edges
        .iter()
        .enumerate()
        .filter(|&(_, &[a, b])| !(fixed_vertices[a as usize] && fixed_vertices[b as usize]))
        .map(|(e, _)| e)
        .collect();
    let a_free = restrict_csr(&full, &free_edges);
    (a_free, complex.edges, positions, free_edges, fixed_vertices)
}

#[test]
fn g0_hx_symmetry_positivity_determinism_and_refusals() {
    // 0. Cross-check our weighted Whitney helpers against fs_feec::galerkin_star at unit weight.
    let (complex, positions) = kuhn_cube(2);
    let geo = element_geometry(&complex, &positions);
    let ones = vec![1.0_f64; complex.tets.len()];
    let m1_w = weighted_whitney_m1(&complex.edges, &complex.tets, &geo, &ones);
    let m1_ref = galerkin_star(&complex, &geo, 1);
    let m2_w = weighted_whitney_m2(&complex.faces, &complex.tets, &geo, &ones);
    let m2_ref = galerkin_star(&complex, &geo, 2);
    for (label, got, expected) in [("M1", &m1_w, &m1_ref), ("M2", &m2_w, &m2_ref)] {
        for r in 0..expected.nrows() {
            let (cols, vals) = expected.row(r);
            for (&c, &v) in cols.iter().zip(vals) {
                assert!(
                    (got.get(r, c) - v).abs() <= 1.0e-13 * v.abs().max(1.0),
                    "{label}[{r},{c}] mismatch"
                );
            }
        }
    }

    // 1. Verify exact symmetry (|x^T B y - y^T B x| <= 1e-12), strict positivity (x^T B x > 0),
    //    and bitwise determinism for BOTH Additive and SymmetricMultiplicative cycles and BOTH smoothers.
    let (a, edges, pos, free, fixed) = build_cube_curl_curl(2, true, |_| 1.0, |_| 1.0e-2);
    let n = a.nrows();
    let x: Vec<f64> = (0..n).map(|i| ((i * 19 % 37) as f64 - 18.0) / 11.0).collect();
    let y: Vec<f64> = (0..n).map(|i| ((i * 29 % 41) as f64 - 20.0) / 13.0).collect();

    for cycle in [HxCycle::Additive, HxCycle::SymmetricMultiplicative] {
        for smoother in [
            HxSmootherKind::SymmetricGaussSeidel { omega: 1.0 },
            HxSmootherKind::SymmetricGaussSeidel { omega: 1.25 },
            HxSmootherKind::Chebyshev { degree: 2 },
        ] {
            let cfg = HxConfig {
                cycle,
                smoother,
                ..HxConfig::default()
            };
            let hx = HiptmairXuPreconditioner::from_lowest_order_mesh(
                &a,
                &edges,
                &pos,
                &free,
                &fixed,
                &[],
                Some(0),
                cfg,
                default_budgets(),
                &mut || false,
            )
            .expect("valid HX setup");

            let mut bx = vec![0.0; n];
            let mut by = vec![0.0; n];
            let mut bx_replay = vec![0.0; n];
            hx.apply(&x, &mut bx);
            hx.apply(&y, &mut by);
            hx.apply(&x, &mut bx_replay);

            // Bitwise identical replay on repeated apply.
            assert_eq!(
                bx.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                bx_replay.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "HX apply must be bitwise deterministic for {cycle:?}/{smoother:?}"
            );

            // Strict positivity x^T B x > 0 and y^T B y > 0.
            let xbx = dot(&x, &bx);
            let yby = dot(&y, &by);
            assert!(xbx > 0.0 && yby > 0.0, "HX must be strictly SPD: {xbx:e}, {yby:e}");

            // Exact symmetry x^T B y == y^T B x.
            let xby = dot(&x, &by);
            let ybx = dot(&y, &bx);
            let scale = xby.abs().max(ybx.abs()).max(1.0);
            assert!(
                (xby - ybx).abs() <= 1.0e-11 * scale,
                "HX symmetry violated for {cycle:?}/{smoother:?}: xBy={xby:.15e}, yBx={ybx:.15e}"
            );

            // Deterministic call counters recorded accurately.
            let st = hx.stats();
            assert_eq!(st.applications, 3);
            assert!(st.smoother_calls >= 3);
            assert!(st.gradient_calls >= 3);
            assert!(st.vector_nodal_calls >= 9);
            assert_eq!(st.cohomology_calls, 0);
        }
    }

    // 2. Also verify FlexiblePreconditioner integration via FgmresState::run_controlled.
    let hx_fgmres = HiptmairXuPreconditioner::from_lowest_order_mesh(
        &a,
        &edges,
        &pos,
        &free,
        &fixed,
        &[],
        Some(0),
        HxConfig::default(),
        default_budgets(),
        &mut || false,
    )
    .unwrap();
    let op = CsrOp::symmetric(a.clone());
    let mut fgmres = FgmresState::new(&x, 30);
    let run = fgmres.run_controlled(&op, &hx_fgmres, &x, 1.0e-11, 20, &mut || false);
    assert_eq!(run.progress, SolverRunProgress::Complete);
    assert!(run.report.converged_euclidean());

    // 3. Budget boundaries (exact n passes, n-1 refuses), malformed inputs, and cancellation.
    let exact_budgets = HxBudgets {
        max_edges: free.len(),
        max_vertices: pos.len(),
        max_harmonics: 0,
        max_nnz: 100_000,
    };
    assert!(
        HiptmairXuPreconditioner::from_lowest_order_mesh(
            &a,
            &edges,
            &pos,
            &free,
            &fixed,
            &[],
            Some(0),
            HxConfig::default(),
            exact_budgets,
            &mut || false,
        )
        .is_ok()
    );
    assert!(matches!(
        HiptmairXuPreconditioner::from_lowest_order_mesh(
            &a,
            &edges,
            &pos,
            &free,
            &fixed,
            &[],
            Some(0),
            HxConfig::default(),
            HxBudgets {
                max_edges: free.len() - 1,
                ..exact_budgets
            },
            &mut || false,
        ),
        Err(HxError::BudgetExceeded {
            field: "max_edges",
            ..
        })
    ));
    assert!(matches!(
        HiptmairXuPreconditioner::from_lowest_order_mesh(
            &a,
            &edges,
            &pos,
            &free,
            &fixed,
            &[],
            Some(0),
            HxConfig::default(),
            HxBudgets {
                max_vertices: pos.len() - 1,
                ..exact_budgets
            },
            &mut || false,
        ),
        Err(HxError::BudgetExceeded {
            field: "max_vertices",
            ..
        })
    ));
    assert!(matches!(
        HiptmairXuPreconditioner::from_lowest_order_mesh(
            &a,
            &edges,
            &pos,
            &free,
            &fixed,
            &[],
            Some(0),
            HxConfig::default(),
            HxBudgets {
                max_nnz: a.nnz() - 1,
                ..exact_budgets
            },
            &mut || false,
        ),
        Err(HxError::BudgetExceeded {
            field: "max_nnz",
            ..
        })
    ));

    // Invalid omega, duplicate free_edges, NaN coordinates, asymmetric matrix, linearly dependent harmonics, cancellation.
    assert!(matches!(
        HiptmairXuPreconditioner::from_lowest_order_mesh(
            &a,
            &edges,
            &pos,
            &free,
            &fixed,
            &[],
            Some(0),
            HxConfig {
                smoother: HxSmootherKind::SymmetricGaussSeidel { omega: 2.0 },
                ..HxConfig::default()
            },
            default_budgets(),
            &mut || false,
        ),
        Err(HxError::InvalidConfig(_))
    ));
    let mut dup_free = free.clone();
    dup_free[1] = dup_free[0];
    assert!(matches!(
        HiptmairXuPreconditioner::from_lowest_order_mesh(
            &a,
            &edges,
            &pos,
            &dup_free,
            &fixed,
            &[],
            Some(0),
            HxConfig::default(),
            default_budgets(),
            &mut || false,
        ),
        Err(HxError::InvalidGeometry(_))
    ));
    let mut bad_pos = pos.clone();
    bad_pos[0][0] = f64::NAN;
    assert!(matches!(
        HiptmairXuPreconditioner::from_lowest_order_mesh(
            &a,
            &edges,
            &bad_pos,
            &free,
            &fixed,
            &[],
            Some(0),
            HxConfig::default(),
            default_budgets(),
            &mut || false,
        ),
        Err(HxError::InvalidGeometry(_))
    ));
    // Asymmetric matrix refusal.
    let mut asym_coo = Coo::new(n, n);
    for r in 0..n {
        let (cols, vals) = a.row(r);
        for (&c, &v) in cols.iter().zip(vals) {
            asym_coo.push(r, c, v);
        }
    }
    asym_coo.push(0, 1, 5.0);
    let asym_a = asym_coo.assemble();
    assert!(matches!(
        HiptmairXuPreconditioner::from_lowest_order_mesh(
            &asym_a,
            &edges,
            &pos,
            &free,
            &fixed,
            &[],
            Some(0),
            HxConfig::default(),
            default_budgets(),
            &mut || false,
        ),
        Err(HxError::MalformedMatrix(_))
    ));
    // Linearly dependent harmonic basis refused by exact dense Cholesky; harmonics > betti_1 refused.
    let dep_harmonics = vec![vec![1.0; n], vec![2.0; n]];
    assert!(matches!(
        HiptmairXuPreconditioner::from_lowest_order_mesh(
            &a,
            &edges,
            &pos,
            &free,
            &fixed,
            &dep_harmonics,
            Some(2),
            HxConfig::default(),
            default_budgets(),
            &mut || false,
        ),
        Err(HxError::InvalidHarmonicBasis(_))
    ));
    assert!(matches!(
        HiptmairXuPreconditioner::from_lowest_order_mesh(
            &a,
            &edges,
            &pos,
            &free,
            &fixed,
            &[vec![1.0; n]],
            Some(0),
            HxConfig::default(),
            default_budgets(),
            &mut || false,
        ),
        Err(HxError::InvalidHarmonicBasis(_))
    ));
    // 2x2-indefinite positive-diagonal symmetric matrix must be refused by solver admission.
    let mut indef_coo = Coo::new(4, 4);
    for i in 0..4 {
        indef_coo.push(i, i, 1.0);
    }
    indef_coo.push(0, 3, 2.0);
    indef_coo.push(3, 0, 2.0);
    let indef_a = indef_coo.assemble();
    let indef_hx = HiptmairXuPreconditioner::from_transfers(
        &indef_a,
        None,
        &[],
        &[],
        Some(0),
        HxConfig::default(),
        default_budgets(),
        &mut || false,
    )
    .unwrap();
    assert!(matches!(
        solve_hx_spd(
            &indef_a,
            &indef_hx,
            &[1.0; 4],
            CheckedCgConfig {
                tolerance: 1.0e-10,
                max_iterations: 50,
                max_corrections: 2,
            },
            || false,
        ),
        Err(HxError::AdmissionRefused(_))
    ));
    // Cancellation during setup AND during solve.
    assert!(matches!(
        HiptmairXuPreconditioner::from_lowest_order_mesh(
            &a,
            &edges,
            &pos,
            &free,
            &fixed,
            &[],
            Some(0),
            HxConfig::default(),
            default_budgets(),
            &mut || true,
        ),
        Err(HxError::Cancelled)
    ));
    assert!(matches!(
        solve_hx_spd(
            &a,
            &hx_fgmres,
            &x,
            CheckedCgConfig {
                tolerance: 1.0e-10,
                max_iterations: 200,
                max_corrections: 2,
            },
            || true,
        ),
        Err(HxError::Cancelled)
    ));
}

#[test]
fn g1_hx_refinement_contrast_sweeps_and_high_order_transfer_api() {
    let cg_cfg = CheckedCgConfig {
        tolerance: 1.0e-10,
        max_iterations: 1_500,
        max_corrections: 2,
    };

    // 1. Mesh refinement sweep on unit cube (Dirichlet boundary, beta/nu = 1e-4).
    //    Compare unpreconditioned CG vs Jacobi vs HX SymmetricMultiplicative across n = 2, 3, 4.
    let mut unpre_iters = Vec::new();
    let mut jacobi_iters = Vec::new();
    let mut hx_iters = Vec::new();
    for n_grid in [2usize, 3, 4] {
        let (a, edges, pos, free, fixed) =
            build_cube_curl_curl(n_grid, true, |_| 1.0, |_| 1.0e-4);
        let n = a.nrows();
        let x_true: Vec<f64> = (0..n)
            .map(|i| {
                let [u, v] = edges[free[i]];
                let mx = 0.5 * (pos[u as usize][0] + pos[v as usize][0]);
                let my = 0.5 * (pos[u as usize][1] + pos[v as usize][1]);
                let mz = 0.5 * (pos[u as usize][2] + pos[v as usize][2]);
                (core::f64::consts::PI * mx).sin()
                    + 0.5 * (core::f64::consts::PI * my).cos() * mz
            })
            .collect();
        let mut rhs = vec![0.0; n];
        a.spmv(&x_true, &mut rhs);

        let op = CsrOp::symmetric(a.clone());
        let sol_id = checked_cg(&op, &IdentityPrecond, &rhs, cg_cfg, |_| Ok::<_, ()>(())).unwrap();
        let jac = DiagJacobi::from_csr(&a);
        let sol_jac = checked_cg(&op, &jac, &rhs, cg_cfg, |_| Ok::<_, ()>(())).unwrap();

        let hx = HiptmairXuPreconditioner::from_lowest_order_mesh(
            &a,
            &edges,
            &pos,
            &free,
            &fixed,
            &[],
            Some(0),
            HxConfig::default(),
            default_budgets(),
            &mut || false,
        )
        .unwrap();
        assert!(matches!(
            hx.assumptions().boundary,
            HxBoundaryClass::EssentialDirichlet { .. }
        ));
        let report = solve_hx_spd(&a, &hx, &rhs, cg_cfg, || false).unwrap();
        assert!(report.solution.report.converged_euclidean());
        let err_rel = {
            let diff: Vec<f64> = report
                .solution
                .x
                .iter()
                .zip(&x_true)
                .map(|(a, b)| a - b)
                .collect();
            norm2(&diff) / norm2(&x_true)
        };
        assert!(err_rel < 1.0e-7, "n={n_grid}: solution error {err_rel:e}");

        unpre_iters.push(sol_id.report.iters);
        jacobi_iters.push(sol_jac.report.iters);
        hx_iters.push(report.solution.report.iters);
    }
    println!(
        "HX_REFINEMENT_SWEEP grids=[2,3,4] unpre={unpre_iters:?} jacobi={jacobi_iters:?} hx_sym={hx_iters:?}"
    );
    // HX must stay tightly bounded (<= 25 iters on n=4) and beat Jacobi/unpreconditioned decisively!
    assert!(
        *hx_iters.last().unwrap() <= 25 && *hx_iters.last().unwrap() * 3 < *jacobi_iters.last().unwrap(),
        "HX must stay bounded and vastly outperform Jacobi on n=4: hx={hx_iters:?} vs jac={jacobi_iters:?}"
    );

    // 2. Coefficient contrast sweep (nu jump 1, 1e2, 1e4, 1e6 in interior half-domain) — measured, never assumed.
    let mut contrast_log = Vec::new();
    for jump in [1.0_f64, 1.0e2, 1.0e4, 1.0e6] {
        let (a, edges, pos, free, fixed) = build_cube_curl_curl(
            3,
            true,
            |c| if c[0] > 0.5 { jump } else { 1.0 },
            |c| if c[0] > 0.5 { 1.0e-3 * jump } else { 1.0e-3 },
        );
        let n = a.nrows();
        let rhs: Vec<f64> = (0..n).map(|i| ((i * 13 % 29) as f64 - 14.0) / 10.0).collect();
        let hx = HiptmairXuPreconditioner::from_lowest_order_mesh(
            &a,
            &edges,
            &pos,
            &free,
            &fixed,
            &[],
            Some(0),
            HxConfig {
                declared_curl_contrast: Some(jump),
                declared_mass_contrast: Some(jump),
                ..HxConfig::default()
            },
            default_budgets(),
            &mut || false,
        )
        .unwrap();
        let rep = solve_hx_spd(&a, &hx, &rhs, cg_cfg, || false).unwrap();
        assert!(rep.solution.report.converged_euclidean());
        contrast_log.push((jump, rep.solution.report.iters));
    }
    println!("HX_CONTRAST_SWEEP jumps_and_iters={contrast_log:?}");
    assert!(
        contrast_log.iter().all(|&(_, iters)| iters <= 40),
        "HX contrast sweep up to 1e6 must remain well-conditioned: {contrast_log:?}"
    );

    // 3. High-order / custom transfer constructor (`from_transfers`) parity check on natural boundary
    //    (with bipartite checkerboard gauge vertex 0 dropped on each structured Pi_c component,
    //    matching `from_lowest_order_mesh`'s exact bipartite gauge pinning!).
    let (a_nat, edges_nat, pos_nat, free_nat, fixed_nat) =
        build_cube_curl_curl(2, false, |_| 1.0, |_| 1.0e-3);
    let n_nat = a_nat.nrows();
    // Build explicit G (dropping vertex 0 as gauge) and Pi_x, Pi_y, Pi_z (also dropping vertex 0
    // on the pure-Neumann bipartite structured grid so Pi_c^T A Pi_c is strictly SPD).
    let mut g_coo = Coo::new(n_nat, pos_nat.len() - 1);
    let mut pi_coos = [
        Coo::new(n_nat, pos_nat.len() - 1),
        Coo::new(n_nat, pos_nat.len() - 1),
        Coo::new(n_nat, pos_nat.len() - 1),
    ];
    for (row, &e) in free_nat.iter().enumerate() {
        let [u, v] = edges_nat[e];
        let (uu, vv) = (u as usize, v as usize);
        if uu > 0 {
            g_coo.push(row, uu - 1, -1.0);
        }
        if vv > 0 {
            g_coo.push(row, vv - 1, 1.0);
        }
        for axis in 0..3 {
            let delta = 0.5 * (pos_nat[vv][axis] - pos_nat[uu][axis]);
            if delta != 0.0 {
                if uu > 0 {
                    pi_coos[axis].push(row, uu - 1, delta);
                }
                if vv > 0 {
                    pi_coos[axis].push(row, vv - 1, delta);
                }
            }
        }
    }
    let g_csr = g_coo.assemble();
    let pi_csrs: Vec<Csr> = pi_coos.iter().map(Coo::assemble).collect();
    let pi_refs: Vec<&Csr> = pi_csrs.iter().collect();
    let hx_transfers = HiptmairXuPreconditioner::from_transfers(
        &a_nat,
        Some(&g_csr),
        &pi_refs,
        &[],
        Some(0),
        HxConfig::default(),
        default_budgets(),
        &mut || false,
    )
    .unwrap();
    let hx_mesh = HiptmairXuPreconditioner::from_lowest_order_mesh(
        &a_nat,
        &edges_nat,
        &pos_nat,
        &free_nat,
        &fixed_nat,
        &[],
        Some(0),
        HxConfig::default(),
        default_budgets(),
        &mut || false,
    )
    .unwrap();
    assert!(hx_transfers.assumptions().high_order_transfer);
    assert!(matches!(
        hx_mesh.assumptions().boundary,
        HxBoundaryClass::Natural {
            gauge_vertices_pinned: 1
        }
    ));
    let probe: Vec<f64> = (0..n_nat).map(|i| (i as f64 + 1.0) * 0.1).collect();
    let mut out_t = vec![0.0; n_nat];
    let mut out_m = vec![0.0; n_nat];
    hx_transfers.apply(&probe, &mut out_t);
    hx_mesh.apply(&probe, &mut out_m);
    assert_eq!(
        out_t.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        out_m.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "from_transfers and from_lowest_order_mesh must produce bitwise identical output"
    );
    // Natural-BC solve on n=2 cube also converges rapidly under HX.
    let rep_nat = solve_hx_spd(&a_nat, &hx_mesh, &probe, cg_cfg, || false).unwrap();
    assert!(rep_nat.solution.report.converged_euclidean() && rep_nat.solution.report.iters <= 20);
}

fn build_torus_ring_system(
    beta: f64,
) -> (
    Csr,
    Vec<[u32; 2]>,
    Vec<[f64; 3]>,
    Vec<usize>,
    Vec<bool>,
    Vec<Vec<f64>>,
    Vec<(usize, f64)>,
) {
    // 3x3x1 hollow ring: keep all cells except center (1, 1, 0) -> genuine torus with beta_1 = 1!
    let (complex, positions) = masked_cube_grid(3, 3, 1, &|i, j, _k| !(i == 1 && j == 1));
    let betti = betti_numbers(&complex);
    assert_eq!(
        betti,
        [1, 1, 0, 0],
        "3x3x1 hollow ring must be multiply connected with beta_1 == 1, got {betti:?}"
    );
    let geo = element_geometry(&complex, &positions);
    let m2 = galerkin_star(&complex, &geo, 2);
    let m1_unit = galerkin_star(&complex, &geo, 1);
    let m1_beta = weighted_whitney_m1(
        &complex.edges,
        &complex.tets,
        &geo,
        &vec![beta; complex.tets.len()],
    );
    let d1 = incidence_to_csr(&complex.d1());
    let curl_curl = stiffness(&d1, &m2);
    let a = add_csr(&curl_curl, &m1_beta);

    let harmonics = harmonic_basis(&complex, &positions, &geo, 1, 3);
    assert_eq!(
        harmonics.len(),
        1,
        "harmonic_basis must recover exactly beta_1 == 1 harmonic 1-form"
    );
    // Verify d1 * h ≈ 0 (curl-free harmonic cochain from fs_feec::harmonic_basis).
    let mut dh = vec![0.0; d1.nrows()];
    d1.spmv(&harmonics[0], &mut dh);
    let rel_curl = norm2(&dh) / norm2(&harmonics[0]);
    assert!(
        rel_curl < 1.0e-8,
        "harmonic 1-form must be curl-free: ||d1 h||/||h|| = {rel_curl:e}"
    );
    let _ = m1_unit;

    // Build an explicit closed edge cycle looping around the inner square hole (z = 0):
    // (1,1,0) -> (2,1,0) -> (2,2,0) -> (1,2,0) -> (1,1,0).
    let find_v = |target: [f64; 3]| -> u32 {
        positions
            .iter()
            .position(|&p| {
                (p[0] - target[0]).abs() < 1.0e-9
                    && (p[1] - target[1]).abs() < 1.0e-9
                    && (p[2] - target[2]).abs() < 1.0e-9
            })
            .expect("ring corner vertex") as u32
    };
    let loop_verts = [
        find_v([1.0, 1.0, 0.0]),
        find_v([2.0, 1.0, 0.0]),
        find_v([2.0, 2.0, 0.0]),
        find_v([1.0, 2.0, 0.0]),
    ];
    let mut cycle = Vec::new();
    for k in 0..4 {
        let u = loop_verts[k];
        let v = loop_verts[(k + 1) % 4];
        let (key, sign) = if u < v { ([u, v], 1.0) } else { ([v, u], -1.0) };
        let e = complex.edges.binary_search(&key).expect("cycle edge");
        cycle.push((e, sign));
    }
    assert!(
        circulation(&harmonics[0], &cycle).abs() > 1.0e-3,
        "harmonic basis must carry non-zero circulation around the hole"
    );

    let free_edges: Vec<usize> = (0..complex.edges.len()).collect();
    let fixed_vertices = vec![false; complex.vertex_count];
    (
        a,
        complex.edges,
        positions,
        free_edges,
        fixed_vertices,
        harmonics,
        cycle,
    )
}

#[test]
fn g1_multiply_connected_torus_proves_cohomology_coarse_space_necessity() {
    let beta = 1.0e-8;
    let (a, edges, pos, free, fixed, harmonics, cycle) = build_torus_ring_system(beta);
    let n = a.nrows();

    // Known exact solution mixing curl-active smooth field + large harmonic circulation component.
    let x_true: Vec<f64> = (0..n)
        .map(|i| 0.05 * ((i * 7 % 19) as f64 - 9.0) / 10.0 + 3.0 * harmonics[0][i])
        .collect();
    let expected_circ = circulation(&x_true, &cycle);
    let mut rhs = vec![0.0; n];
    a.spmv(&x_true, &mut rhs);

    let cg_cfg = CheckedCgConfig {
        tolerance: 1.0e-10,
        max_iterations: 400,
        max_corrections: 2,
    };

    // 1. WITHOUT cohomology coarse space: decoupled vector nodal spaces mis-scale the harmonic mode
    //    by 1/nu instead of 1/beta -> dramatic iteration blow-up (and assumptions flag it honestly!).
    let hx_no_coh = HiptmairXuPreconditioner::from_lowest_order_mesh(
        &a,
        &edges,
        &pos,
        &free,
        &fixed,
        &harmonics,
        Some(1),
        HxConfig {
            use_cohomology_coarse: false,
            ..HxConfig::default()
        },
        default_budgets(),
        &mut || false,
    )
    .unwrap();
    assert_eq!(
        hx_no_coh.assumptions().topology,
        HxTopologyClass::MultiplyConnected {
            betti_1: 1,
            cohomology_dim: 0,
            cohomology_incomplete: true,
        }
    );
    let without_coh_iters = match solve_hx_spd(&a, &hx_no_coh, &rhs, cg_cfg, || false) {
        Ok(rep) => rep.solution.report.iters,
        Err(_) => cg_cfg.max_iterations,
    };

    // 2. WITH cohomology coarse space: exact H (H^T A H)^{-1} H^T resolves harmonic mode in 1 step!
    let hx_with_coh = HiptmairXuPreconditioner::from_lowest_order_mesh(
        &a,
        &edges,
        &pos,
        &free,
        &fixed,
        &harmonics,
        Some(1),
        HxConfig::default(),
        default_budgets(),
        &mut || false,
    )
    .unwrap();
    assert_eq!(
        hx_with_coh.assumptions().topology,
        HxTopologyClass::MultiplyConnected {
            betti_1: 1,
            cohomology_dim: 1,
            cohomology_incomplete: false,
        }
    );
    let rep_with_coh = solve_hx_spd(&a, &hx_with_coh, &rhs, cg_cfg, || false)
        .expect("HX with cohomology coarse space must converge rapidly on torus");
    assert!(rep_with_coh.solution.report.converged_euclidean());
    assert!(rep_with_coh.stats.cohomology_calls > 0);
    let solved_circ = circulation(&rep_with_coh.solution.x, &cycle);
    let circ_rel_err = (solved_circ - expected_circ).abs() / expected_circ.abs();
    assert!(
        circ_rel_err < 1.0e-6,
        "circulation around hole must be recovered accurately: got {solved_circ:.12e} vs {expected_circ:.12e} (rel={circ_rel_err:e})"
    );

    println!(
        "HX_TORUS_COHOMOLOGY beta={beta:.1e} without_cohomology_iters={without_coh_iters} with_cohomology_iters={} circ_rel_err={circ_rel_err:.3e}",
        rep_with_coh.solution.report.iters
    );
    assert!(
        rep_with_coh.solution.report.iters <= 30
            && without_coh_iters > rep_with_coh.solution.report.iters,
        "cohomology coarse space must demonstrably beat omitting it on multiply-connected torus: with={} vs without={}",
        rep_with_coh.solution.report.iters,
        without_coh_iters
    );
}

#[test]
fn e4_auxiliary_preconditioner_end_to_end_gate() {
    let cg_cfg = CheckedCgConfig {
        tolerance: 1.0e-10,
        max_iterations: 400,
        max_corrections: 2,
    };

    // 1. Unit-cube refinement + 1e6 contrast positive journey.
    let (a4, edges4, pos4, free4, fixed4) = build_cube_curl_curl(4, true, |_| 1.0, |_| 1.0e-4);
    let rhs4: Vec<f64> = (0..a4.nrows())
        .map(|i| ((i * 17 % 31) as f64 - 15.0) / 10.0)
        .collect();
    let hx4 = HiptmairXuPreconditioner::from_lowest_order_mesh(
        &a4,
        &edges4,
        &pos4,
        &free4,
        &fixed4,
        &[],
        Some(0),
        HxConfig::default(),
        default_budgets(),
        &mut || false,
    )
    .unwrap();
    let rep4 = solve_hx_spd(&a4, &hx4, &rhs4, cg_cfg, || false).unwrap();
    let rep4_replay = solve_hx_spd(&a4, &hx4, &rhs4, cg_cfg, || false).unwrap();
    let replay_exact = rep4
        .solution
        .x
        .iter()
        .zip(&rep4_replay.solution.x)
        .all(|(u, v)| u.to_bits() == v.to_bits());
    assert!(replay_exact);

    // 1e6 contrast solve on n=3 cube.
    let (ac, edgesc, posc, freec, fixedc) = build_cube_curl_curl(
        3,
        true,
        |c| if c[0] > 0.5 { 1.0e6 } else { 1.0 },
        |c| if c[0] > 0.5 { 1.0e3 } else { 1.0e-3 },
    );
    let rhsc: Vec<f64> = (0..ac.nrows())
        .map(|i| ((i * 11 % 23) as f64 - 11.0) / 10.0)
        .collect();
    let hxc = HiptmairXuPreconditioner::from_lowest_order_mesh(
        &ac,
        &edgesc,
        &posc,
        &freec,
        &fixedc,
        &[],
        Some(0),
        HxConfig {
            declared_curl_contrast: Some(1.0e6),
            declared_mass_contrast: Some(1.0e6),
            ..HxConfig::default()
        },
        default_budgets(),
        &mut || false,
    )
    .unwrap();
    let repc = solve_hx_spd(&ac, &hxc, &rhsc, cg_cfg, || false).unwrap();
    assert!(repc.solution.report.converged_euclidean());

    // 2. Multiply-connected torus with cohomology coarse space + independent circulation check.
    let (at, edgest, post, freet, fixedt, harmonics, cycle) = build_torus_ring_system(1.0e-8);
    let x_torus_true: Vec<f64> = (0..at.nrows())
        .map(|i| 0.05 * ((i * 7 % 19) as f64 - 9.0) / 10.0 + 3.0 * harmonics[0][i])
        .collect();
    let mut rhst = vec![0.0; at.nrows()];
    at.spmv(&x_torus_true, &mut rhst);
    let hxt_with = HiptmairXuPreconditioner::from_lowest_order_mesh(
        &at,
        &edgest,
        &post,
        &freet,
        &fixedt,
        &harmonics,
        Some(1),
        HxConfig::default(),
        default_budgets(),
        &mut || false,
    )
    .unwrap();
    let hxt_without = HiptmairXuPreconditioner::from_lowest_order_mesh(
        &at,
        &edgest,
        &post,
        &freet,
        &fixedt,
        &harmonics,
        Some(1),
        HxConfig {
            use_cohomology_coarse: false,
            ..HxConfig::default()
        },
        default_budgets(),
        &mut || false,
    )
    .unwrap();
    let rept_with = solve_hx_spd(&at, &hxt_with, &rhst, cg_cfg, || false).unwrap();
    let iters_without = match solve_hx_spd(&at, &hxt_without, &rhst, cg_cfg, || false) {
        Ok(r) => r.solution.report.iters,
        Err(_) => cg_cfg.max_iterations,
    };
    let circ_err = (circulation(&rept_with.solution.x, &cycle)
        - circulation(&x_torus_true, &cycle))
    .abs()
        / circulation(&x_torus_true, &cycle).abs();
    assert!(circ_err < 1.0e-6);

    // 3. Hostile twins: non-SPD negative diagonal, asymmetric matrix, and linearly dependent cohomology MUST refuse!
    let mut neg_coo = Coo::new(2, 2);
    neg_coo.push(0, 0, -1.0);
    neg_coo.push(1, 1, 1.0);
    let hostile_neg_refused = HiptmairXuPreconditioner::from_transfers(
        &neg_coo.assemble(),
        None,
        &[],
        &[],
        Some(0),
        HxConfig::default(),
        default_budgets(),
        &mut || false,
    )
    .is_err();
    let mut asym_coo = Coo::new(2, 2);
    asym_coo.push(0, 0, 2.0);
    asym_coo.push(1, 1, 2.0);
    asym_coo.push(0, 1, 1.0);
    let hostile_asym_refused = HiptmairXuPreconditioner::from_transfers(
        &asym_coo.assemble(),
        None,
        &[],
        &[],
        Some(0),
        HxConfig::default(),
        default_budgets(),
        &mut || false,
    )
    .is_err();
    let dup_h = vec![harmonics[0].clone(), harmonics[0].clone()];
    let hostile_dep_coh_refused = HiptmairXuPreconditioner::from_lowest_order_mesh(
        &at,
        &edgest,
        &post,
        &freet,
        &fixedt,
        &dup_h,
        Some(2),
        HxConfig::default(),
        default_budgets(),
        &mut || false,
    )
    .is_err();
    assert!(hostile_neg_refused && hostile_asym_refused && hostile_dep_coh_refused);

    println!(
        "E4_AUXILIARY_PRECONDITIONER_OK case=e4.auxiliary_preconditioner seed=0 cube4_iters={} cube4_res={:.3e} contrast1e6_iters={} torus_with_coh_iters={} torus_without_coh_iters={} torus_circ_rel={circ_err:.3e} replay_exact={replay_exact} hostile_refused=3/3",
        rep4.solution.report.iters,
        rep4.solution.report.euclidean_rel_residual().unwrap(),
        repc.solution.report.iters,
        rept_with.solution.report.iters,
        iters_without,
    );
}
