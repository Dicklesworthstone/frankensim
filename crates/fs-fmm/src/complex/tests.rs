use super::*;

fn shifted(x: [f64; 3], n: [f64; 3], h: f64) -> [f64; 3] {
    [x[0] + h * n[0], x[1] + h * n[1], x[2] + h * n[2]]
}

fn close(got: C64, want: C64, tol: f64) {
    assert!(
        (got - want).abs() <= tol * want.abs().max(1.0e-12),
        "{got:?} vs {want:?}"
    );
}

#[test]
fn helmholtz_point_kernels_g1_sign_gradient_and_mixed_derivative() {
    let x = [1.2, -0.4, 0.7];
    let y = [-0.2, 0.5, 0.1];
    let nx = [0.6, 0.0, 0.8];
    let ny = [0.0, 0.8, -0.6];
    for k in [0.0, 0.7, 4.0] {
        let single = HelmholtzSingle { k };
        let double = HelmholtzDouble { k };
        let adjoint = HelmholtzAdjointDouble { k };
        let mixed = HelmholtzHypersingular { k };
        let h = 1.0e-5;
        let fd_y =
            (single.eval(x, shifted(y, ny, h)) - single.eval(x, shifted(y, ny, -h))).scale(0.5 / h);
        let fd_x =
            (single.eval(shifted(x, nx, h), y) - single.eval(shifted(x, nx, -h), y)).scale(0.5 / h);
        close(double.eval_with_normal(x, y, ny), fd_y, 2.0e-8);
        close(adjoint.eval_with_normal(x, y, nx), fd_x, 2.0e-8);
        let fd_xy = (double.eval_with_normal(shifted(x, nx, h), y, ny)
            - double.eval_with_normal(shifted(x, nx, -h), y, ny))
        .scale(0.5 / h);
        close(mixed.eval_with_normals(x, y, nx, ny), fd_xy, 2.0e-8);
        close(
            double.eval_with_normal(x, y, ny),
            adjoint.eval_with_normal(y, x, ny),
            1.0e-14,
        );
        let mut normal_gradient = C64::ZERO;
        for a in 0..3 {
            let mut unit = [0.0; 3];
            unit[a] = 1.0;
            let component = HelmholtzGradient::new(k, a).unwrap().eval(x, y);
            let fd = (single.eval(shifted(x, unit, h), y) - single.eval(shifted(x, unit, -h), y))
                .scale(0.5 / h);
            close(component, fd, 2.0e-8);
            normal_gradient = normal_gradient + component.scale(nx[a]);
        }
        close(normal_gradient, adjoint.eval_with_normal(x, y, nx), 1.0e-14);
        assert_eq!(single.eval(x, x), C64::ZERO);
        assert_eq!(double.eval_with_normal(x, x, ny), C64::ZERO);
        assert_eq!(adjoint.eval_with_normal(x, x, nx), C64::ZERO);
        assert_eq!(mixed.eval_with_normals(x, x, nx, ny), C64::ZERO);
    }
    // Analytic outgoing phase at kr=pi/2, independently of the derivative code.
    let g = HelmholtzSingle {
        k: core::f64::consts::FRAC_PI_2,
    }
    .eval([1.0, 0.0, 0.0], [0.0; 3]);
    close(
        g,
        C64::new(0.0, 1.0 / (4.0 * core::f64::consts::PI)),
        1.0e-14,
    );
    assert!(HelmholtzGradient::new(1.0, 3).is_err());
    assert!(HelmholtzGradient::new(f64::NAN, 0).is_err());
    assert!(HelmholtzGradient::new(-1.0, 0).is_err());
}

#[test]
fn complex_tree_pair_partition_g0_no_missing_or_duplicate_interactions() {
    struct Constant;
    impl ComplexKernel for Constant {
        fn eval(&self, _: [f64; 3], _: [f64; 3]) -> C64 {
            C64::new(2.0, -3.0)
        }
    }
    // Three levels including parent M2L and separated leaves, so both M2M
    // and L2L influence the result (a depth-2 tree would not exercise this).
    let points = (0..72)
        .map(|i| {
            [
                (i % 9) as f64 / 8.0,
                ((i / 9) % 4) as f64 / 4.0,
                (i / 36) as f64 / 2.0,
            ]
        })
        .collect();
    let q: Vec<C64> = (0..72).map(|i| C64::new(i as f64 / 72.0, 0.25)).collect();
    let engine = FmmC64::new(&Constant, points, 3, 1).unwrap();
    assert!(!engine.interactions.is_empty());
    assert!(
        engine
            .interactions
            .iter()
            .any(|(a, _)| a.0 < engine.geometry.max_level)
    );
    assert!(
        engine
            .interactions
            .iter()
            .any(|(a, _)| a.0 == engine.geometry.max_level)
    );
    let got = engine.potentials(&q).unwrap();
    let direct = engine.direct(&q).unwrap();
    for (&g, &d) in got.iter().zip(&direct) {
        close(g, d, 2.0e-14);
    }
    let points = &engine.geometry.points;
    for t in 0..points.len() {
        for s in 0..points.len() {
            let leaf = |index| {
                engine
                    .geometry
                    .cells
                    .iter()
                    .find(|(_, c)| c.leaf && c.points.contains(&index))
                    .map(|(&k, _)| k)
                    .unwrap()
            };
            let (a, b) = (leaf(t), leaf(s));
            let mut count = usize::from(Fmm::adjacent(a, b));
            let ancestor =
                |k: CellKey, lv: u32| (lv, k.1 >> (k.0 - lv), k.2 >> (k.0 - lv), k.3 >> (k.0 - lv));
            for &(ma, mb) in &engine.interactions {
                if ma == ancestor(a, ma.0) && mb == ancestor(b, mb.0) {
                    count += 1;
                }
            }
            assert_eq!(count, 1, "pair ({t},{s}) has {count} owners");
        }
    }
}

#[test]
fn shared_m2l_blocks_match_per_pair_evaluation_g1() {
    // The same Helmholtz kernel without the invariance opt-in evaluates every
    // pair's block from its own grids; sharing may change only rounding.
    struct PerPair(HelmholtzSingle);
    impl ComplexKernel for PerPair {
        fn eval(&self, x: [f64; 3], y: [f64; 3]) -> C64 {
            self.0.eval(x, y)
        }
        fn wavenumber(&self) -> Option<f64> {
            self.0.wavenumber()
        }
    }
    let points: Vec<[f64; 3]> = (0..64)
        .map(|i| {
            let j = 0.1 * det::sin(i as f64);
            [
                (i % 4) as f64 + j,
                ((i / 4) % 4) as f64 - j,
                (i / 16) as f64 + 0.5 * j,
            ]
        })
        .collect();
    let q: Vec<C64> = (0..64)
        .map(|i| C64::new(det::cos(i as f64), 0.3 - i as f64 / 64.0))
        .collect();
    let offset = |(a, b): (CellKey, CellKey)| {
        let d = |i: u32, j: u32| i64::from(j) - i64::from(i);
        (a.0, d(a.1, b.1), d(a.2, b.2), d(a.3, b.3))
    };
    let single = HelmholtzSingle { k: 1.3 };
    let shared = FmmC64::new(&single, points.clone(), 3, 1).unwrap();
    let per_pair_kernel = PerPair(single);
    let opted_out = FmmC64::new(&per_pair_kernel, points.clone(), 3, 1).unwrap();
    assert_eq!(shared.interactions, opted_out.interactions);
    assert_eq!(opted_out.translations.len(), opted_out.interactions.len());
    // 64 occupied level-2 cells: 3096 pairs over at most 316 offsets.
    assert!(shared.translations.len() * 4 < shared.interactions.len());
    let mut owners = vec![0usize; shared.interactions.len()];
    for group in &shared.translations {
        for &index in group {
            assert_eq!(
                offset(shared.interactions[index]),
                offset(shared.interactions[group[0]])
            );
            owners[index] += 1;
        }
    }
    assert!(owners.iter().all(|&n| n == 1));
    // Rounding-level agreement, relative to the largest potential.
    let agree = |got: Vec<C64>, want: Vec<C64>| {
        let scale = want.iter().map(|w| w.abs()).fold(0.0, f64::max);
        for (g, w) in got.into_iter().zip(want) {
            assert!((g - w).abs() <= 1.0e-12 * scale, "{g:?} vs {w:?}");
        }
    };
    agree(
        shared.potentials(&q).unwrap(),
        opted_out.potentials(&q).unwrap(),
    );
    // Multi-channel operators index the shared row by channel; compare each
    // against the same engine forced back to one block per pair.
    let normals: Vec<[f64; 3]> = points
        .iter()
        .map(|p| {
            let v = [p[0] + 1.0, p[1] + 2.0, p[2] + 3.0];
            let n = det::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
            [v[0] / n, v[1] / n, v[2] / n]
        })
        .collect();
    let build = |layer: usize| {
        let (p, n) = (points.clone(), normals.clone());
        match layer {
            0 => FmmC64::new_double(HelmholtzDouble { k: 1.3 }, p, n, 3, 1),
            1 => FmmC64::new_adjoint_double(HelmholtzAdjointDouble { k: 1.3 }, p, n, 3, 1),
            _ => FmmC64::new_hypersingular(HelmholtzHypersingular { k: 1.3 }, p, n, 3, 1),
        }
        .unwrap()
    };
    for layer in 0..3 {
        let shared = build(layer);
        let mut per_pair = build(layer);
        per_pair.translations = (0..per_pair.interactions.len()).map(|i| vec![i]).collect();
        assert!(shared.translations.len() * 4 < shared.interactions.len());
        agree(
            shared.potentials(&q).unwrap(),
            per_pair.potentials(&q).unwrap(),
        );
    }
}

#[test]
fn near_field_cache_is_bitwise_and_budgeted_g0() {
    let points: Vec<[f64; 3]> = (0..96)
        .map(|i| {
            let j = 0.07 * det::cos(i as f64);
            [
                (i % 6) as f64 + j,
                ((i / 6) % 4) as f64 - j,
                (i / 24) as f64,
            ]
        })
        .collect();
    let normals: Vec<[f64; 3]> = points
        .iter()
        .map(|p| {
            let v = [p[0] + 1.0, p[1] + 2.0, p[2] + 3.0];
            let n = det::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
            [v[0] / n, v[1] / n, v[2] / n]
        })
        .collect();
    let q: Vec<C64> = (0..96)
        .map(|i| C64::new(det::sin(i as f64), 0.2 - i as f64 / 96.0))
        .collect();
    let build = || {
        FmmC64::new_hypersingular(
            HelmholtzHypersingular { k: 0.9 },
            points.clone(),
            normals.clone(),
            3,
            2,
        )
        .unwrap()
    };
    let plain = build();
    let mut cached = build();
    let bytes = cached.cache_near_field(usize::MAX).unwrap();
    assert!(bytes > 0 && bytes % core::mem::size_of::<C64>() == 0);
    let bits = |p: Vec<C64>| -> Vec<(u64, u64)> {
        p.iter().map(|z| (z.re.to_bits(), z.im.to_bits())).collect()
    };
    assert_eq!(
        bits(plain.potentials(&q).unwrap()),
        bits(cached.potentials(&q).unwrap())
    );
    // The cap is inclusive; one byte less refuses and leaves the engine uncached.
    assert_eq!(build().cache_near_field(bytes).unwrap(), bytes);
    let mut short = build();
    assert!(matches!(
        short.cache_near_field(bytes - 1),
        Err(FmmError::WorkEnvelopeExceeded { requested, max, .. }) if requested == bytes && max == bytes - 1
    ));
    assert!(short.near.is_none());
    assert_eq!(
        bits(short.potentials(&q).unwrap()),
        bits(plain.potentials(&q).unwrap())
    );
}

#[test]
fn complex_invalid_requests_and_non_finite_kernels_g0() {
    let points = vec![[0.0; 3], [1.0, 0.0, 0.0]];
    let single = HelmholtzSingle { k: 1.0 };
    assert!(FmmC64::new(&single, Vec::new(), 4, 8).is_err());
    assert!(FmmC64::new(&single, vec![[f64::NAN; 3]], 4, 8).is_err());
    assert!(FmmC64::new(&single, points.clone(), 1, 8).is_err());
    assert!(FmmC64::new(&single, points.clone(), 13, 8).is_err());
    assert!(FmmC64::new(&single, points.clone(), 4, 0).is_err());
    for k in [-1.0, f64::INFINITY, f64::NAN] {
        assert!(FmmC64::new(&HelmholtzSingle { k }, points.clone(), 4, 8).is_err());
    }
    for ns in [
        vec![],
        vec![[0.0; 3]; 2],
        vec![[f64::NAN; 3]; 2],
        vec![[2.0, 0.0, 0.0]; 2],
    ] {
        assert!(FmmC64::new_double(HelmholtzDouble { k: 1.0 }, points.clone(), ns, 4, 8).is_err());
    }
    let engine = FmmC64::new(&single, points.clone(), 4, 8).unwrap();
    assert!(engine.potentials(&[C64::ONE]).is_err());
    assert!(engine.direct(&[C64::ONE, C64::new(f64::NAN, 0.0)]).is_err());
    assert!(
        engine
            .potentials(&[C64::ONE, C64::new(0.0, f64::INFINITY)])
            .is_err()
    );
    struct Broken;
    impl ComplexKernel for Broken {
        fn eval(&self, _: [f64; 3], _: [f64; 3]) -> C64 {
            C64::new(f64::NAN, 0.0)
        }
    }
    let broken = FmmC64::new(&Broken, points, 4, 8).unwrap();
    assert!(matches!(
        broken.potentials(&[C64::ONE; 2]),
        Err(FmmError::NonFiniteOutput { .. })
    ));
    assert!(matches!(
        broken.direct(&[C64::ONE; 2]),
        Err(FmmError::NonFiniteOutput { .. })
    ));
    for (kd, tol) in [
        (f64::NAN, 1.0e-6),
        (-1.0, 1.0e-6),
        (1.0, 0.0),
        (1.0, f64::NAN),
        (1.0, 1.0),
    ] {
        assert!(helmholtz_order_for(kd, tol).is_err());
    }
}

#[test]
fn complex_normals_contract_exact_direct_kernel_g1() {
    let x = [0.3, 0.2, -0.1];
    let y = [-0.4, 0.7, 0.9];
    let nx = [0.6, 0.0, 0.8];
    let ny = [0.0, 0.8, -0.6];
    let points = vec![x, y];
    let normals = vec![nx, ny];
    let q = [C64::new(0.2, -0.7), C64::new(-0.4, 0.1)];
    let double = HelmholtzDouble { k: 2.0 };
    let adjoint = HelmholtzAdjointDouble { k: 2.0 };
    let mixed = HelmholtzHypersingular { k: 2.0 };
    let engines = [
        (
            FmmC64::new_double(double, points.clone(), normals.clone(), 4, 8).unwrap(),
            double.eval_with_normal(x, y, ny),
        ),
        (
            FmmC64::new_adjoint_double(adjoint, points.clone(), normals.clone(), 4, 8).unwrap(),
            adjoint.eval_with_normal(x, y, nx),
        ),
        (
            FmmC64::new_hypersingular(mixed, points, normals, 4, 8).unwrap(),
            mixed.eval_with_normals(x, y, nx, ny),
        ),
    ];
    for (engine, kernel) in engines {
        close(engine.direct(&q).unwrap()[0], kernel * q[1], 1.0e-14);
        close(engine.potentials(&q).unwrap()[0], kernel * q[1], 1.0e-14);
    }
}

#[test]
fn complex_storage_and_direct_envelopes_apply_before_pass_allocation_g0() {
    let points = (0..1024)
        .map(|j| {
            [
                (j % 16) as f64 / 16.0,
                ((j / 16) % 8) as f64 / 8.0,
                (j / 128) as f64 / 8.0,
            ]
        })
        .collect();
    let refused = FmmC64::new_hypersingular(
        HelmholtzHypersingular { k: 0.0 },
        points,
        vec![[1.0, 0.0, 0.0]; 1024],
        12,
        1,
    );
    assert!(matches!(
        refused,
        Err(FmmError::WorkEnvelopeExceeded {
            operation: "complex coefficient-slot (two f64 per C64)",
            ..
        })
    ));
    let count = MAX_DIRECT_POINTS + 1;
    let points = (0..count)
        .map(|j| if j % 2 == 0 { [0.0; 3] } else { [1.0; 3] })
        .collect();
    let kernel = HelmholtzSingle { k: 0.0 };
    let fmm = FmmC64::new(&kernel, points, 2, 1000).unwrap();
    assert!(matches!(
        fmm.direct(&vec![C64::ONE; count]),
        Err(FmmError::WorkEnvelopeExceeded {
            operation: "complex direct pair",
            ..
        })
    ));
    assert_eq!(core::mem::size_of::<C64>(), 2 * core::mem::size_of::<f64>());
}

#[test]
fn declared_workers_leave_potentials_bitwise_g0() {
    // Several tree levels (leaf cap 2), all five operator shapes, with and
    // without the near-field cache, against the untouched serial path.
    let points: Vec<[f64; 3]> = (0..240)
        .map(|i| {
            let j = 0.07 * det::cos(i as f64);
            [
                (i % 8) as f64 + j,
                ((i / 8) % 6) as f64 - j,
                (i / 48) as f64 + 0.5 * j,
            ]
        })
        .collect();
    let normals: Vec<[f64; 3]> = points
        .iter()
        .map(|p| {
            let v = [p[0] + 1.0, p[1] + 2.0, p[2] + 3.0];
            let n = det::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
            [v[0] / n, v[1] / n, v[2] / n]
        })
        .collect();
    let q: Vec<C64> = (0..240)
        .map(|i| C64::new(det::sin(i as f64), 0.2 - i as f64 / 240.0))
        .collect();
    let bits = |p: Vec<C64>| -> Vec<(u64, u64)> {
        p.iter().map(|z| (z.re.to_bits(), z.im.to_bits())).collect()
    };
    let single = HelmholtzSingle { k: 0.6 };
    let gradient = HelmholtzGradient::new(0.6, 1).unwrap();
    let build = |shape: usize| {
        let (p, n) = (points.clone(), normals.clone());
        match shape {
            0 => FmmC64::new(&single, p, 3, 2),
            1 => FmmC64::new(&gradient, p, 3, 2),
            2 => FmmC64::new_double(HelmholtzDouble { k: 0.6 }, p, n, 3, 2),
            3 => FmmC64::new_adjoint_double(HelmholtzAdjointDouble { k: 0.6 }, p, n, 3, 2),
            _ => FmmC64::new_hypersingular(HelmholtzHypersingular { k: 0.6 }, p, n, 3, 2),
        }
        .unwrap()
    };
    for shape in 0..5 {
        let serial = bits(build(shape).potentials(&q).unwrap());
        for (near, rows) in [(false, false), (true, false), (false, true), (true, true)] {
            let mut engine = build(shape);
            if near {
                engine.cache_near_field(usize::MAX).unwrap();
            }
            if rows {
                // The rows are filled on the declared workers.
                engine.set_workers(4).unwrap();
                engine.cache_m2l_rows(usize::MAX).unwrap();
                engine.set_workers(1).unwrap();
            }
            assert!(engine.geometry.cells.keys().map(|k| k.0).max() >= Some(3));
            assert_eq!(bits(engine.potentials(&q).unwrap()), serial);
            for workers in [2, 3, 7, 300] {
                engine.set_workers(workers).unwrap();
                assert_eq!(
                    bits(engine.potentials(&q).unwrap()),
                    serial,
                    "shape {shape}, near {near}, rows {rows}, workers {workers}"
                );
            }
        }
    }
    // The row cache's byte cap is inclusive; one byte less refuses.
    let mut cached = build(4);
    let bytes = cached.cache_m2l_rows(usize::MAX).unwrap();
    assert!(
        bytes > 0
            && cached
                .stats()
                .contains(&format!("\"m2l_cache_bytes\":{bytes}"))
    );
    assert_eq!(build(4).cache_m2l_rows(bytes).unwrap(), bytes);
    let mut short = build(4);
    assert!(matches!(
        short.cache_m2l_rows(bytes - 1),
        Err(FmmError::WorkEnvelopeExceeded { requested, max, .. }) if requested == bytes && max == bytes - 1
    ));
    assert!(short.m2l_rows.is_none());
    // Each extra worker's M2L row is charged to the slot envelope.
    let mut engine = build(4);
    let base = engine.coefficient_slots;
    let row = 3usize.pow(3) * 3 * 3;
    engine.set_workers(5).unwrap();
    assert_eq!(engine.coefficient_slots, base + 4 * row);
    engine.set_workers(1).unwrap();
    assert_eq!(engine.coefficient_slots, base);
    assert!(matches!(
        engine.set_workers(usize::MAX / 4),
        Err(FmmError::WorkEnvelopeExceeded { .. })
    ));
    assert_eq!((engine.coefficient_slots, engine.workers), (base, 1));
    // A non-finite M2L block reports the serial path's first error.
    struct Broken;
    impl ComplexKernel for Broken {
        fn eval(&self, _: [f64; 3], _: [f64; 3]) -> C64 {
            C64::new(f64::NAN, 0.0)
        }
    }
    let mut broken = FmmC64::new(&Broken, points.clone(), 3, 2).unwrap();
    let serial = broken.potentials(&q).unwrap_err();
    broken.set_workers(4).unwrap();
    assert_eq!(broken.potentials(&q).unwrap_err(), serial);
    // Its row cache refuses with the same error and stays uncached.
    assert_eq!(broken.cache_m2l_rows(usize::MAX).unwrap_err(), serial);
    assert!(broken.m2l_rows.is_none());
}

#[test]
fn far_field_route_omits_exactly_the_named_near_pairs_g0() {
    // Several levels (leaf cap 2), every far-field shape (borrowed and owned
    // single layer, double and hypersingular), on the untouched serial and
    // worker passes.
    let points: Vec<[f64; 3]> = (0..240)
        .map(|i| {
            let j = 0.07 * det::cos(i as f64);
            [
                (i % 8) as f64 + j,
                ((i / 8) % 6) as f64 - j,
                (i / 48) as f64 + 0.5 * j,
            ]
        })
        .collect();
    let normals: Vec<[f64; 3]> = points
        .iter()
        .map(|p| {
            let v = [p[0] + 1.0, p[1] + 2.0, p[2] + 3.0];
            let n = det::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
            [v[0] / n, v[1] / n, v[2] / n]
        })
        .collect();
    let q: Vec<C64> = (0..240)
        .map(|i| C64::new(det::sin(i as f64), 0.2 - i as f64 / 240.0))
        .collect();
    let bits = |p: Vec<C64>| -> Vec<(u64, u64)> {
        p.iter().map(|z| (z.re.to_bits(), z.im.to_bits())).collect()
    };
    let single = HelmholtzSingle { k: 0.6 };
    let double = HelmholtzDouble { k: 0.6 };
    let mixed = HelmholtzHypersingular { k: 0.6 };
    for shape in 0..4 {
        let (p, n) = (points.clone(), normals.clone());
        let (full, far) = match shape {
            0 => (
                FmmC64::new(&single, p.clone(), 3, 2).unwrap(),
                FmmC64::new_far_field_within(&single, p, 3, 2, ComplexBudget::V1).unwrap(),
            ),
            1 => (
                FmmC64::new_double(double, p.clone(), n.clone(), 3, 2).unwrap(),
                FmmC64::new_double_far_field_within(double, p, n, 3, 2, ComplexBudget::V1).unwrap(),
            ),
            2 => (
                FmmC64::new_hypersingular(mixed, p.clone(), n.clone(), 3, 2).unwrap(),
                FmmC64::new_hypersingular_far_field_within(mixed, p, n, 3, 2, ComplexBudget::V1)
                    .unwrap(),
            ),
            _ => (
                FmmC64::new_single_within(single, p.clone(), 3, 2, ComplexBudget::V1).unwrap(),
                FmmC64::new_single_far_field_within(single, p, 3, 2, ComplexBudget::V1).unwrap(),
            ),
        };
        let depth = far.geometry.cells.keys().map(|k| k.0).max().unwrap();
        assert!(depth >= 3);
        assert_eq!(
            far.leaf_box_size(),
            far.root_box_size() / f64::from(1u32 << depth)
        );
        // The far-field engine runs the full engine's far passes, bit for bit.
        let far_bits = bits(far.far_potentials(&q).unwrap());
        assert_eq!(bits(full.far_potentials(&q).unwrap()), far_bits);
        // The named neighbour leaves hold exactly the omitted pairs.
        let leaves: Vec<&[usize]> = far.near_field_blocks().collect();
        let neighbours = far.near_field_neighbor_leaves();
        assert_eq!(neighbours.len(), leaves.len());
        let mut near = vec![C64::ZERO; q.len()];
        let mut pairs = 0usize;
        for (leaf, around) in leaves.iter().zip(&neighbours) {
            assert!(around.windows(2).all(|w| w[0] < w[1]));
            for &t in *leaf {
                for &l in around {
                    for &s in leaves[l] {
                        if t != s {
                            near[t] = near[t] + far.pair(t, s) * q[s];
                            pairs += 1;
                        }
                    }
                }
            }
        }
        let mut cached = FmmC64::new(&single, points.clone(), 3, 2).unwrap();
        let cache = cached.cache_near_field(usize::MAX).unwrap();
        assert_eq!(pairs * core::mem::size_of::<C64>(), cache);
        let total = full.potentials(&q).unwrap();
        for ((&f, &n), &t) in far
            .far_potentials(&q)
            .unwrap()
            .iter()
            .zip(&near)
            .zip(&total)
        {
            close(f + n, t, 1.0e-13);
        }
        let mut workers = far;
        for count in [2, 5, 300] {
            workers.set_workers(count).unwrap();
            assert_eq!(bits(workers.far_potentials(&q).unwrap()), far_bits);
        }
        // Its near field was never admitted, so it neither evaluates nor caches one.
        assert!(matches!(
            workers.potentials(&q),
            Err(FmmError::ComplexRequest { .. })
        ));
        assert!(matches!(
            workers.cache_near_field(usize::MAX),
            Err(FmmError::ComplexRequest { .. })
        ));
    }
}

#[test]
fn owned_single_layer_is_the_borrowed_kernel_bitwise_g0() {
    // The owned arm evaluates through the same ComplexKernel::eval, so the
    // full, far-field-only and worker passes keep the borrowed engine's bits.
    let points: Vec<[f64; 3]> = (0..400)
        .map(|i| {
            let t = i as f64;
            [
                det::sin(0.9 * t),
                det::cos(1.7 * t),
                det::sin(0.3 * t + 0.4),
            ]
        })
        .collect();
    let q: Vec<C64> = (0..400)
        .map(|i| C64::new(det::cos(i as f64), 0.1 + i as f64 / 400.0))
        .collect();
    let bits = |p: Vec<C64>| -> Vec<(u64, u64)> {
        p.iter().map(|z| (z.re.to_bits(), z.im.to_bits())).collect()
    };
    let kernel = HelmholtzSingle { k: 1.1 };
    let mut borrowed =
        FmmC64::new_within(&kernel, points.clone(), 4, 8, ComplexBudget::V1).unwrap();
    let mut owned =
        FmmC64::new_single_within(kernel, points.clone(), 4, 8, ComplexBudget::V1).unwrap();
    assert_eq!(borrowed.stats(), owned.stats());
    for workers in [1, 3] {
        borrowed.set_workers(workers).unwrap();
        owned.set_workers(workers).unwrap();
        assert_eq!(
            bits(borrowed.potentials(&q).unwrap()),
            bits(owned.potentials(&q).unwrap())
        );
    }
    let borrowed_far =
        FmmC64::new_far_field_within(&kernel, points.clone(), 4, 8, ComplexBudget::V1).unwrap();
    let owned_far =
        FmmC64::new_single_far_field_within(kernel, points, 4, 8, ComplexBudget::V1).unwrap();
    assert_eq!(
        bits(borrowed_far.far_potentials(&q).unwrap()),
        bits(owned_far.far_potentials(&q).unwrap())
    );
}

#[test]
fn far_field_route_is_not_charged_the_direct_sum_it_never_runs_g0() {
    // 20000 points in one level-1 octant group: every leaf is adjacent, so
    // the direct sum would pair 4e8 > MAX_NEAR_FIELD_PAIR_WORK points.
    let points: Vec<[f64; 3]> = (0..20_000)
        .map(|i| {
            let t = i as f64;
            [det::sin(t), det::cos(1.3 * t), det::sin(0.7 * t + 1.0)]
        })
        .collect();
    let single = HelmholtzSingle { k: 0.6 };
    assert!(matches!(
        FmmC64::new_within(&single, points.clone(), 3, 20_000, ComplexBudget::V1),
        Err(FmmError::WorkEnvelopeExceeded {
            operation: "near-field pair",
            ..
        })
    ));
    let far = FmmC64::new_far_field_within(&single, points.clone(), 3, 20_000, ComplexBudget::V1)
        .unwrap();
    // No separated pair exists at level 1, so the far field is exactly zero.
    let q = vec![C64::ONE; points.len()];
    assert!(
        far.far_potentials(&q)
            .unwrap()
            .iter()
            .all(|&z| z == C64::ZERO)
    );
    assert!(matches!(
        far.potentials(&q),
        Err(FmmError::ComplexRequest { .. })
    ));
    // Every other admission is unchanged.
    assert!(matches!(
        FmmC64::new_far_field_within(&single, points, 1, 20_000, ComplexBudget::V1),
        Err(FmmError::InvalidOrder { .. })
    ));
}

#[test]
fn avx2_dot_capsule_is_bitwise_the_portable_body() {
    // On an x86-64 AVX2 host the dispatcher takes the capsule; this compares
    // it with the portable codegen of the same body. Elsewhere it re-checks
    // the portable body against itself.
    #[cfg(target_arch = "x86_64")]
    assert_eq!(
        avx2::accelerated(),
        std::arch::is_x86_feature_detected!("avx2")
    );
    let mut s = 0x9E37_79B9_7F4A_7C15_u64;
    let mut next = || {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (s >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    };
    for len in [0, 1, 2, 3, 4, 5, 6, 7, 8, 31, 375, 1000] {
        let a: Vec<C64> = (0..len)
            .map(|_| C64::new(next(), next() * 1.0e-7))
            .collect();
        let b: Vec<C64> = (0..len).map(|_| C64::new(next() * 1.0e5, next())).collect();
        let (x, y) = (dot(&a, &b), dot_body(&a, &b));
        assert_eq!(
            (x.re.to_bits(), x.im.to_bits()),
            (y.re.to_bits(), y.im.to_bits()),
            "len {len}"
        );
    }
}

#[test]
fn parked_pool_potentials_match_serial_bitwise_across_workers_g0() {
    let points: Vec<[f64; 3]> = (0..200)
        .map(|i| {
            let j = 0.06 * det::sin(i as f64);
            [
                (i % 8) as f64 + j,
                ((i / 8) % 5) as f64 - j,
                (i / 40) as f64 + 0.4 * j,
            ]
        })
        .collect();
    let normals: Vec<[f64; 3]> = points
        .iter()
        .map(|p| {
            let v = [p[0] + 1.1, p[1] + 2.2, p[2] + 3.3];
            let n = det::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
            [v[0] / n, v[1] / n, v[2] / n]
        })
        .collect();
    let q: Vec<C64> = (0..200)
        .map(|i| C64::new(det::cos(0.3 * i as f64), 0.15 - i as f64 / 200.0))
        .collect();
    let bits = |v: Vec<C64>| -> Vec<(u64, u64)> {
        v.into_iter()
            .map(|z| (z.re.to_bits(), z.im.to_bits()))
            .collect()
    };

    // Non-directional double-layer: uncached and cached M2L + near, full and far-only.
    let mut engine =
        FmmC64::new_double(HelmholtzDouble { k: 0.5 }, points.clone(), normals.clone(), 4, 4)
            .unwrap();
    let serial_full = bits(engine.potentials(&q).unwrap());
    let serial_far = bits(engine.far_potentials(&q).unwrap());
    for workers in [1usize, 2, 4, 8] {
        engine.set_workers(workers).unwrap();
        let pool = host_pool(workers);
        pool.with_parked_crew_local(|parked| {
            assert_eq!(
                bits(engine.potentials_pooled(&q, parked).unwrap()),
                serial_full,
                "uncached full workers={workers}"
            );
            assert_eq!(
                bits(engine.far_potentials_pooled(&q, parked).unwrap()),
                serial_far,
                "uncached far workers={workers}"
            );
        });
    }
    engine.set_workers(4).unwrap();
    engine.cache_m2l_rows(usize::MAX).unwrap();
    engine.cache_near_field(usize::MAX).unwrap();
    for workers in [1usize, 2, 4, 8] {
        let pool = host_pool(workers);
        pool.with_parked_crew_local(|parked| {
            assert_eq!(
                bits(engine.potentials_pooled(&q, parked).unwrap()),
                serial_full,
                "cached full workers={workers}"
            );
            assert_eq!(
                bits(engine.far_potentials_pooled(&q, parked).unwrap()),
                serial_far,
                "cached far workers={workers}"
            );
        });
    }

    // Far-field-only refusal holds on potentials_pooled too.
    let far_only = FmmC64::new_double_far_field_within(
        HelmholtzDouble { k: 0.5 },
        points.clone(),
        normals.clone(),
        4,
        4,
        ComplexBudget::V1,
    )
    .unwrap();
    let pool = host_pool(4);
    pool.with_parked_crew_local(|parked| {
        assert!(matches!(
            far_only.potentials_pooled(&q, parked),
            Err(FmmError::ComplexRequest { .. })
        ));
        assert_eq!(
            bits(far_only.far_potentials_pooled(&q, parked).unwrap()),
            serial_far
        );
    });

    // Directional route on caller-owned parked crew.
    let mut dir_opts = directional::DirectionalOptions::for_tolerance(1e-2).unwrap();
    dir_opts.leaf_capacity = 8;
    dir_opts.low_freq_threshold = 4.0;
    let dir =
        FmmC64::new_double_directional(HelmholtzDouble { k: 2.5 }, points, normals, dir_opts)
            .unwrap();
    assert!(dir.directional_stats().is_some());
    let dir_serial = bits(dir.potentials(&q).unwrap());
    let dir_far_serial = bits(dir.far_potentials(&q).unwrap());
    for workers in [1usize, 2, 4, 8] {
        let pool = host_pool(workers);
        pool.with_parked_crew_local(|parked| {
            assert_eq!(
                bits(dir.potentials_pooled(&q, parked).unwrap()),
                dir_serial,
                "directional full workers={workers}"
            );
            assert_eq!(
                bits(dir.far_potentials_pooled(&q, parked).unwrap()),
                dir_far_serial,
                "directional far workers={workers}"
            );
        });
    }
}
