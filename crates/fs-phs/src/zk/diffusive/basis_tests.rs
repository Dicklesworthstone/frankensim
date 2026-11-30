use super::*;

#[test]
fn jacobi_only_admission_accepts_cached_and_direct_spectra_without_the_wide_fit() {
    let narrow = [1.0, 900.0];
    let wide = [1.0, 1e8];
    let gamma = 1.4;
    let prandtl = 0.71;
    let basis = ZkDiffusiveBasis::new(19).unwrap();
    let bind = |poles, band, basis| {
        ZkDiffusive::new_jacobi(1.0, 1.0, 1.0, gamma, prandtl, poles, band, 1e-4, basis)
    };
    let original = basis
        .bind(1.0, 1.0, 1.0, gamma, prandtl, narrow, 1e-4)
        .unwrap();
    assert_eq!(bind(19, narrow, Some(&basis)).unwrap(), original);
    assert_eq!(bind(19, narrow, None).unwrap(), original);
    assert_eq!(
        bind(19, wide, Some(&basis)).unwrap_err(),
        invalid(UNRESOLVED_BAND)
    );
    assert!(
        basis
            .bind(1.0, 1.0, 1.0, gamma, prandtl, wide, 1e-4)
            .is_ok()
    );
    assert!(bind(16, narrow, Some(&basis)).is_err());
    let viscous =
        ZkDiffusive::new_jacobi(1.0, 1.0, 1.0, 1.0, f64::MAX, 19, narrow, 1e-4, None).unwrap();
    assert!(viscous.shunt_terms().is_empty());
}

#[test]
fn reusable_basis_preserves_original_coefficients_and_errors_bitwise() {
    for poles in [2, 8, 16] {
        let basis = ZkDiffusiveBasis::new(poles).unwrap();
        assert_eq!(basis.poles_per_field(), poles);
        for [radius, rho, mu, gamma, pr] in [
            [0.001, 1.2, 1.8e-5, 1.4, 0.71],
            [0.002, 0.8, 2.1e-5, 1.25, 0.93],
            [0.0002, 0.15, 1.9e-5, 5.0 / 3.0, 2.0 / 3.0],
            [0.001, 1.2, 1.8e-5, 1.0, 0.71],
        ] {
            let band = [0.1, 10.0];
            let direct = ZkDiffusive::new(radius, rho, mu, gamma, pr, poles, band, 0.02).unwrap();
            let cached = basis.bind(radius, rho, mu, gamma, pr, band, 0.02).unwrap();
            assert_eq!(cached, direct);
            for omega in [0.1, 1.0, 10.0] {
                assert_eq!(
                    cached.response_at(omega).unwrap(),
                    direct.response_at(omega).unwrap()
                );
            }
        }
    }
}

#[test]
fn each_basis_binding_keeps_its_own_physical_band_admission() {
    let basis = ZkDiffusiveBasis::new(2).unwrap();
    let slow = basis
        .bind(1.0, 1.0, 1.0, 1.4, 0.71, [0.1, 1.0], 1e-4)
        .unwrap();
    // The same positive measure does NOT admit an unresolved wider band.
    assert!(
        basis
            .bind(1.0, 1.0, 1.0, 1.4, 0.71, [1.0, 900.0], 1e-4)
            .is_err()
    );
    // Halving rho halves each diffusion time; at twice the frequency the
    // normalized operators scale by two. No eigenproblem depends on rho.
    let fast = basis
        .bind(1.0, 0.5, 1.0, 1.4, 0.71, [0.2, 2.0], 1e-4)
        .unwrap();
    let (zs, ys) = slow.response_at(0.5).unwrap();
    let (zf, yf) = fast.response_at(1.0).unwrap();
    assert_eq!(zf, zs.scale(2.0));
    assert_eq!(yf, ys.scale(2.0));
    for poles in [0, MAX_ZK_DIFFUSIVE_POLES + 1] {
        assert!(ZkDiffusiveBasis::new(poles).is_err());
    }
    for invalid in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(
            basis
                .bind(invalid, 1.0, 1.0, 1.4, 0.71, [0.1, 1.0], 0.1)
                .is_err()
        );
    }
}

#[test]
fn nineteen_poles_resolve_full_band_complex_wall_and_real_loss() {
    const LIMIT: f64 = 1e-4;
    const POLES: usize = 19;
    const BAND: [f64; 2] = [1.0, 1e8];
    const GAMMA: f64 = 1.4;

    let basis = ZkDiffusiveBasis::new(POLES).unwrap();
    for prandtl in [0.71, 0.708_416_410_255_627_1] {
        let bind = |limit| basis.bind(1.0, 1.0, 1.0, GAMMA, prandtl, BAND, limit);
        let model = bind(LIMIT).unwrap();
        assert_eq!(
            model,
            ZkDiffusive::new(1.0, 1.0, 1.0, GAMMA, prandtl, POLES, BAND, LIMIT).unwrap()
        );
        assert_eq!(model.series_drag_per_s(), 8.0);
        for (terms, exact_storage) in [
            (model.series_terms(), 1.0 / 3.0),
            (model.shunt_terms(), GAMMA - 1.0),
        ] {
            assert_eq!(terms.len(), POLES);
            let storage: f64 = terms
                .iter()
                .map(|t| {
                    assert!(t.gain_per_s > 0.0 && t.rate_per_s > 0.0);
                    t.gain_per_s / t.rate_per_s
                })
                .sum();
            assert!((storage - exact_storage).abs() < 2e-14);
        }

        let mut max_complex = 0.0_f64;
        let mut max_real_loss = 0.0_f64;
        let holdout = (0..4096).map(|i| det::pow(1e8, (f64::from(i) + 0.5) / 4096.0));
        for omega in BAND.into_iter().chain(holdout) {
            let (z, y) = model.response_at(omega).unwrap();
            let s = C64::new(0.0, omega);
            let rv = det::sqrt(omega);
            let exact_z = s / zk_one_minus_f(rv).unwrap() - s;
            let exact_y = s * zwikker_kosten_f(rv * det::sqrt(prandtl))
                .unwrap()
                .scale(GAMMA - 1.0);
            for (wall, exact) in [(z - s, exact_z), (y - s, exact_y)] {
                let relative_complex = (wall - exact).abs() / exact.abs();
                let relative_loss = (wall.re - exact.re).abs() / exact.re;
                assert!(wall.re > 0.0 && relative_complex <= LIMIT && relative_loss <= LIMIT);
                max_complex = max_complex.max(relative_complex);
                max_real_loss = max_real_loss.max(relative_loss);
            }
        }
        println!(
            "poles={POLES} Pr={prandtl} samples=4098 complex={max_complex:e} real_loss={max_real_loss:e}"
        );
        assert_eq!(bind(1e-5).unwrap_err(), invalid(UNRESOLVED_BAND));
        assert!(model.response_at(BAND[1] * 1.01).is_err());
    }
    assert_eq!(
        ZkDiffusive::new(1.0, 1.0, 1.0, GAMMA, 0.71, 16, BAND, LIMIT).unwrap_err(),
        invalid(UNRESOLVED_BAND)
    );
}

#[test]
fn nineteen_poles_keep_admitted_jacobi_and_the_zero_thermal_limit() {
    let basis = ZkDiffusiveBasis::new(19).unwrap();
    let band = [1.0, 900.0];
    let original = ZkDiffusive::admit_spectra(
        &basis.series,
        &basis.thermal,
        [1.0, 0.71],
        1.4,
        0.71,
        band,
        1e-4,
    )
    .unwrap();
    assert_eq!(
        basis.bind(1.0, 1.0, 1.0, 1.4, 0.71, band, 1e-4).unwrap(),
        original
    );
    let band = [1.0, 1e8];
    let viscous = basis.bind(1.0, 1.0, 1.0, 1.0, 0.71, band, 1e-4).unwrap();
    assert_eq!(
        ZkDiffusive::new(1.0, 1.0, 1.0, 1.0, f64::MAX, 19, band, 1e-4).unwrap(),
        viscous
    );
    assert!(viscous.shunt_terms().is_empty());
}
