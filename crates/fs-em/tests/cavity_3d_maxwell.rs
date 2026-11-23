//! Frontier `[F]` verification suite for the 3D time-harmonic vector curl-curl
//! Maxwell cavity solver (`KM3.2`, feature `cavity-3d`):
//! - `G1`: Empty rectangular PEC cavity reproduces analytical `TE_101`, `TE_011`,
//!   `TM_110`, `TE_111`, `TM_111`, and `TE_102` resonant frequencies to `< 0.1%`
//!   with exact discrete de Rham annihilation (`||K G phi|| / ||G phi|| < 1e-12`)
//!   and ZERO spurious zero-frequency curl-free modes.
//! - `G0`: Food-loaded 2.45 GHz waveguide-fed cavity conserves Poynting power
//!   (`P_inc - P_ref == sum_e P_e` to `< 1e-6`), obeys passivity (`|S_11|^2 <= 1`),
//!   and resolves stationary standing-wave hot/cold spots (`peak/mean > 2.0x`).
//! - Turntable rotation averaging measurably improves heating uniformity (lower
//!   peak-to-mean ratio and lower CV), and the BLAKE3 field-envelope cache
//!   reuses quantized `eps` buckets and invalidates on bucket shifts.
//! - Quantitative 3D-vs-1D corner-focusing error bands verify the `L_edge / D_p < 4`
//!   intensity spike backing `KM3.1`'s mandatory refusal boundary.
//! - Planted-negative refusals reject cutoff waveguides, non-passive media,
//!   invalid geometry, RULE 1.1 DOF-cap breaches, and cancelled `Cx`.

use core::ops::ControlFlow;
use std::sync::{Arc, Mutex};

use fs_em::cavity::{
    CavityBoxSpec, CavityEigenConfig, CavityError, CavityMesh3d, CavitySolveConfig, CellDielectric,
    CornerFocusingBandConfig, EpsBucketSpec, FieldEnvelopeCache, FoodOccupancyBox,
    MAX_FREE_DOFS_3D, MICROWAVE_2450_MHZ_HZ, MIN_EDGE_TO_PENETRATION_RATIO, TurntableConfig,
    WaveguidePortSpec, WaveguidePortWall, analytical_pec_box_modes, blake3_hash,
    compute_empty_pec_eigenmodes, compute_heating_uniformity,
    extract_corner_focusing_refusal_bands, run_turntable_averaged_heating,
    solve_time_harmonic_cavity,
};
use fs_exec::{CancelGate, Cancelled, Cx, Reduce, TileKernel, TilePlan, TilePool};

struct Slot<T>(Option<T>);

impl<T: Send> Reduce for Slot<T> {
    fn identity() -> Self {
        Self(None)
    }

    fn merge(self, other: Self) -> Self {
        Self(self.0.or(other.0))
    }
}

struct OneShotKernel<F, R> {
    func: Mutex<Option<F>>,
    gate: Option<Arc<CancelGate>>,
    _marker: core::marker::PhantomData<fn() -> R>,
}

impl<F, R> TileKernel for OneShotKernel<F, R>
where
    F: FnOnce(&Cx<'_>) -> R + Send,
    R: Send + 'static,
{
    type Out = Slot<R>;

    fn tiles(&self) -> TilePlan {
        TilePlan::new("km32-cavity-test-cx", 1)
    }

    fn run(&self, _tile: u64, cx: &Cx<'_>) -> ControlFlow<Cancelled, Self::Out> {
        if let Some(gate) = &self.gate {
            gate.request();
        }
        let f = self
            .func
            .lock()
            .expect("single-tile test mutex")
            .take()
            .expect("single tile runs once");
        ControlFlow::Continue(Slot(Some(f(cx))))
    }
}

fn with_cx<R: Send + 'static>(f: impl FnOnce(&Cx<'_>) -> R + Send) -> R {
    let pool = TilePool::for_host(1, 32);
    let kernel = OneShotKernel {
        func: Mutex::new(Some(f)),
        gate: None,
        _marker: core::marker::PhantomData,
    };
    pool.run(&kernel)
        .expect("single-tile test pool succeeds")
        .0
        .expect("single tile produced output")
}

fn with_cancelled_cx<R: Send + 'static>(f: impl FnOnce(&Cx<'_>) -> R + Send) -> R {
    let pool = TilePool::for_host(1, 33);
    let gate = Arc::new(CancelGate::new());
    let kernel = OneShotKernel {
        func: Mutex::new(Some(f)),
        gate: Some(Arc::clone(&gate)),
        _marker: core::marker::PhantomData,
    };
    pool.run_with_gate(&kernel, &gate)
        .0
        .expect("kernel catches solver cancellation as typed CavityError")
        .0
        .expect("single tile produced output")
}

fn standard_side_fed_cavity() -> (CavityBoxSpec, WaveguidePortSpec, Vec<CellDielectric>) {
    let box_spec = CavityBoxSpec {
        lx_m: 0.24,
        ly_m: 0.24,
        lz_m: 0.20,
        nx: 6,
        ny: 6,
        nz: 5,
        order: 1,
    };
    // Broad wall = 4 * 0.04 = 0.16 m (fc = 0.937 GHz << 2.45 GHz), narrow = 0.04 m.
    let port = WaveguidePortSpec {
        wall: WaveguidePortWall::XMin,
        broad_cell_start: 1,
        broad_cell_end: 5,
        narrow_cell_start: 2,
        narrow_cell_end: 3,
        incident_power_w: 1_000.0,
    };
    let tray = FoodOccupancyBox {
        x_min_m: 0.04,
        x_max_m: 0.20,
        y_min_m: 0.04,
        y_max_m: 0.20,
        z_min_m: 0.0,
        z_max_m: 0.08,
    };
    // Hydrated salted food load at 2.45 GHz.
    let food = CellDielectric::new_passive(42.0, 12.0, 0.5);
    let cells = tray.rasterize(&box_spec, food);
    (box_spec, port, cells)
}

#[test]
fn g1_empty_pec_cavity_eigenmodes_and_zero_spurious_modes() {
    let box_spec = CavityBoxSpec {
        lx_m: 0.27,
        ly_m: 0.25,
        lz_m: 0.34,
        nx: 2,
        ny: 2,
        nz: 3,
        order: 3,
    };
    let mesh = CavityMesh3d::new_pec_cavity(box_spec).expect("valid order-3 PEC mesh");
    assert_eq!(mesh.n_free_hcurl(), 705);
    assert_eq!(mesh.n_free_h1(), 200);

    let eig_cfg = CavityEigenConfig::lowest_modes(6);
    let spectrum = with_cx(|cx| compute_empty_pec_eigenmodes(&mesh, &eig_cfg, cx))
        .expect("empty PEC eigenmodes converge");

    // Exact discrete de Rham sequence K_curl * G = 0 and zero spurious modes.
    assert!(
        spectrum.curl_grad_defect < 1e-12,
        "discrete de Rham curl(grad) defect too large: {:.3e}",
        spectrum.curl_grad_defect
    );
    assert_eq!(spectrum.deflated_gradient_dim, 200);
    assert_eq!(
        spectrum.spurious_zero_mode_count, 0,
        "spurious curl-free zero modes must not contaminate physical spectrum"
    );

    // Lowest 6 analytical modes of 0.27 x 0.25 x 0.34 m PEC box include
    // TE_101, TE_011, TM_110, TE_111, TM_111, and TE_102.
    let analytical = analytical_pec_box_modes(box_spec.lx_m, box_spec.ly_m, box_spec.lz_m, 6);
    assert_eq!(analytical.len(), 6);
    assert_eq!(
        (
            analytical[0].polarization,
            analytical[0].m,
            analytical[0].n,
            analytical[0].p
        ),
        ("TE", 1, 0, 1)
    );
    assert_eq!(
        (
            analytical[2].polarization,
            analytical[2].m,
            analytical[2].n,
            analytical[2].p
        ),
        ("TM", 1, 1, 0)
    );
    assert_eq!(
        (
            analytical[4].polarization,
            analytical[4].m,
            analytical[4].n,
            analytical[4].p
        ),
        ("TM", 1, 1, 1)
    );
    assert_eq!(
        (
            analytical[5].polarization,
            analytical[5].m,
            analytical[5].n,
            analytical[5].p
        ),
        ("TE", 1, 0, 2)
    );

    for (idx, (&f_num, mode)) in spectrum.frequencies_hz.iter().zip(&analytical).enumerate() {
        let rel_err = (f_num - mode.frequency_hz).abs() / mode.frequency_hz;
        assert!(
            rel_err < 1e-3,
            "mode {idx} ({}_{}{}{}) relative error {:.4}% exceeded 0.1% (num={f_num:.3e}, exact={:.3e})",
            mode.polarization,
            mode.m,
            mode.n,
            mode.p,
            rel_err * 100.0,
            mode.frequency_hz
        );
        assert!(
            spectrum.mode_residuals[idx] < 1e-7,
            "mode {idx} Ritz residual {:.3e} did not converge",
            spectrum.mode_residuals[idx]
        );
    }
}

#[test]
fn g0_loaded_2450mhz_cavity_poynting_power_balance_and_standing_waves() {
    let (box_spec, port, cells) = standard_side_fed_cavity();
    let mesh =
        CavityMesh3d::new_with_waveguide_port(box_spec, port).expect("valid waveguide cavity mesh");
    let config = CavitySolveConfig::at_frequency(MICROWAVE_2450_MHZ_HZ);

    let sol = with_cx(|cx| solve_time_harmonic_cavity(&mesh, &cells, &config, cx))
        .expect("2.45 GHz loaded cavity solve succeeds");

    // G0 Poynting power balance: P_inc - P_ref == sum_e P_e to < 1e-6.
    assert!(
        (sol.p_inc_w - port.incident_power_w).abs() < 1e-9,
        "incident port power mismatch: got {}, expected {}",
        sol.p_inc_w,
        port.incident_power_w
    );
    assert!(
        sol.poynting_defect < 1e-6,
        "G0 Poynting balance defect {:.3e} exceeded 1e-6 (P_inc={}, P_ref={}, P_abs={})",
        sol.poynting_defect,
        sol.p_inc_w,
        sol.p_ref_w,
        sol.p_abs_w
    );
    assert!(
        sol.p_abs_w > 50.0 && sol.p_abs_w <= sol.p_inc_w + 1e-9,
        "absorbed power out of passive physical range: {}",
        sol.p_abs_w
    );
    assert!(
        (0.0..=sol.p_inc_w + 1e-9).contains(&sol.p_ref_w),
        "reflected power out of passive physical range: {}",
        sol.p_ref_w
    );
    assert!(
        sol.s11.norm_sq() <= 1.0 + 1e-10,
        "fundamental port reflection |S11|^2 = {} violated passivity",
        sol.s11.norm_sq()
    );
    assert!(
        sol.krylov_rel_residual < 1e-10,
        "FGMRES residual {:.3e} exceeded 1e-10",
        sol.krylov_rel_residual
    );

    // Stationary cavity standing-wave hot/cold spot peak-to-mean ratio > 2.0x.
    let uniformity = compute_heating_uniformity(&box_spec, &cells, &sol.cell_power_density_w_m3)
        .expect("uniformity metrics computed");
    assert_eq!(uniformity.food_cell_count, 32);
    assert!(
        uniformity.peak_to_mean > 2.0,
        "expected stationary standing-wave peak/mean > 2.0x, got {:.3}x",
        uniformity.peak_to_mean
    );
    assert!(
        uniformity.min_to_mean < 0.7,
        "expected distinct cold spot min/mean < 0.7, got {:.3}",
        uniformity.min_to_mean
    );
}

#[test]
fn turntable_rotation_improves_heating_uniformity() {
    let (box_spec, port, cells) = standard_side_fed_cavity();
    let mesh =
        CavityMesh3d::new_with_waveguide_port(box_spec, port).expect("valid waveguide cavity mesh");
    let solve_cfg = CavitySolveConfig::at_frequency(MICROWAVE_2450_MHZ_HZ);
    let turntable = TurntableConfig::centered(&box_spec, 4);

    let rot =
        with_cx(|cx| run_turntable_averaged_heating(&mesh, &cells, &turntable, &solve_cfg, cx))
            .expect("4-angle turntable averaging succeeds");

    assert!(
        rot.max_poynting_defect < 1e-6,
        "turntable Poynting defect {:.3e} exceeded 1e-6",
        rot.max_poynting_defect
    );
    assert!(
        rot.stationary_metrics.peak_to_mean > 2.0,
        "stationary peak/mean {:.3}x must exceed 2.0x",
        rot.stationary_metrics.peak_to_mean
    );
    assert!(
        rot.averaged_metrics.peak_to_mean < rot.stationary_metrics.peak_to_mean,
        "turntable rotation must reduce peak/mean: stationary={:.3}x, rotated={:.3}x",
        rot.stationary_metrics.peak_to_mean,
        rot.averaged_metrics.peak_to_mean
    );
    assert!(
        rot.averaged_metrics.coeff_of_variation < rot.stationary_metrics.coeff_of_variation,
        "turntable rotation must reduce spatial CV: stationary={:.3}, rotated={:.3}",
        rot.stationary_metrics.coeff_of_variation,
        rot.averaged_metrics.coeff_of_variation
    );
    assert!(rot.peak_to_mean_reduction_ratio > 1.05);
    assert!(rot.cv_reduction_ratio > 1.05);
}

#[test]
fn blake3_field_envelope_cache_hits_and_bucket_invalidation() {
    // Verify embedded pure-Rust BLAKE3 matches official BLAKE3 spec vectors bit-for-bit.
    assert_eq!(
        blake3_hash(b"").to_hex(),
        "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"
    );
    assert_eq!(
        blake3_hash(b"abc").to_hex(),
        "6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85"
    );

    let (box_spec, port, cells) = standard_side_fed_cavity();
    let mesh =
        CavityMesh3d::new_with_waveguide_port(box_spec, port).expect("valid waveguide cavity mesh");
    let solve_cfg = CavitySolveConfig::at_frequency(MICROWAVE_2450_MHZ_HZ);

    // Content-addressed BLAKE3 field-envelope cache: hit within eps bucket, miss across buckets.
    let buckets = EpsBucketSpec::default();
    let mut cache = FieldEnvelopeCache::new();
    let (digest_1, abs_frac_1, scaled_sum) = with_cx(|cx| {
        let (env1, hit1) = cache
            .get_or_solve(&mesh, &cells, &buckets, &solve_cfg, cx)
            .expect("first solve populates cache");
        assert!(!hit1);
        let d1 = env1.key.digest;
        let abs1 = env1.abs_fraction;
        let scaled = env1.scale_cell_powers_w(500.0);
        let sum_scaled: f64 = scaled.iter().copied().sum();
        (d1, abs1, sum_scaled)
    });
    assert_eq!(cache.misses(), 1);
    assert_eq!(cache.hits(), 0);
    assert!(
        (scaled_sum - 500.0 * abs_frac_1).abs() < 1e-9,
        "envelope power scaling must conserve total absorbed watts"
    );

    // Small temperature drift staying inside the same quantized eps bucket hits the cache.
    let mut same_bucket_cells = cells.clone();
    for cell in &mut same_bucket_cells {
        if cell.is_load() {
            cell.eps_prime = 42.1;
            cell.eps_double_prime_dipolar = 12.05;
        }
    }
    let digest_2 = with_cx(|cx| {
        let (env2, hit2) = cache
            .get_or_solve(&mesh, &same_bucket_cells, &buckets, &solve_cfg, cx)
            .expect("same-bucket query hits cache");
        assert!(
            hit2,
            "same quantized eps bucket must produce a BLAKE3 cache hit"
        );
        env2.key.digest
    });
    assert_eq!(digest_1, digest_2);
    assert_eq!(cache.hits(), 1);
    assert_eq!(cache.misses(), 1);

    // Large dielectric shift (thaw/desiccation) crosses eps bucket -> cache miss + new digest.
    let mut shifted_cells = cells;
    for cell in &mut shifted_cells {
        if cell.is_load() {
            cell.eps_prime = 34.0;
            cell.eps_double_prime_dipolar = 9.0;
        }
    }
    let digest_3 = with_cx(|cx| {
        let (env3, hit3) = cache
            .get_or_solve(&mesh, &shifted_cells, &buckets, &solve_cfg, cx)
            .expect("shifted-bucket query triggers fresh solve");
        assert!(!hit3, "shifted eps bucket must invalidate cache");
        assert!(env3.poynting_defect < 1e-6);
        env3.key.digest
    });
    assert_ne!(digest_1, digest_3);
    assert_eq!(cache.hits(), 1);
    assert_eq!(cache.misses(), 2);
}

#[test]
fn corner_focusing_3d_vs_1d_refusal_bands_confirm_km3_1_boundary() {
    // Top-fed 24 x 24 x 20 cm cavity (4 cm cubic cells) illuminating square trays of
    // 8 cm, 16 cm, and 24 cm edge length spanning L_edge / D_p < 4 and >= 4.
    let box_spec = CavityBoxSpec {
        lx_m: 0.24,
        ly_m: 0.24,
        lz_m: 0.20,
        nx: 6,
        ny: 6,
        nz: 5,
        order: 1,
    };
    let port = WaveguidePortSpec {
        wall: WaveguidePortWall::ZMax,
        broad_cell_start: 1,
        broad_cell_end: 5,
        narrow_cell_start: 1,
        narrow_cell_end: 5,
        incident_power_w: 1_000.0,
    };
    let band_cfg = CornerFocusingBandConfig {
        box_spec,
        port,
        food_material: CellDielectric::new_passive(16.0, 3.0, 0.0),
        food_z_cells: 1,
        lateral_edge_cell_counts: vec![2, 4, 6],
        solve_config: CavitySolveConfig::at_frequency(MICROWAVE_2450_MHZ_HZ),
    };

    let report = with_cx(|cx| extract_corner_focusing_refusal_bands(&band_cfg, cx))
        .expect("3D-vs-1D corner-focusing sweep succeeds");

    assert!((report.refusal_boundary_ratio - MIN_EDGE_TO_PENETRATION_RATIO).abs() < 1e-12);
    assert!(
        report.max_poynting_defect < 1e-6,
        "sweep Poynting defect {:.3e} exceeded 1e-6",
        report.max_poynting_defect
    );
    assert_eq!(report.samples.len(), 3);

    // 8 cm tray has L_edge / D_p ~ 3.07 < 4.0 -> triggers KM3.1 refusal and shows >2x 3D focusing spike.
    let small = &report.samples[0];
    assert!(small.km3_1_escalates_to_3d);
    assert!(small.edge_over_dp < MIN_EDGE_TO_PENETRATION_RATIO);
    assert!(
        small.peak_over_1d_ratio > 2.0,
        "small-tray L/Dp={:.2} must show >2x 3D corner-focusing spike over 1D, got {:.3}x",
        small.edge_over_dp,
        small.peak_over_1d_ratio
    );

    // 16 cm and 24 cm trays lie above L_edge / D_p = 4.0.
    assert!(!report.samples[1].km3_1_escalates_to_3d);
    assert!(!report.samples[2].km3_1_escalates_to_3d);
    assert!(
        report.max_peak_over_1d_below_boundary > report.max_peak_over_1d_at_or_above_boundary * 2.0,
        "3D corner focusing below L/Dp=4 ({:.3}x) must sharply exceed wide-tray band ({:.3}x)",
        report.max_peak_over_1d_below_boundary,
        report.max_peak_over_1d_at_or_above_boundary
    );
}

#[test]
fn planted_negative_cavity_domain_cutoff_passivity_and_cancellation() {
    let (box_spec, port, cells) = standard_side_fed_cavity();
    let solve_cfg = CavitySolveConfig::at_frequency(MICROWAVE_2450_MHZ_HZ);

    // 1. Waveguide port below TE10 cutoff (a_wg = 0.04 m => fc = 3.75 GHz > 2.45 GHz).
    let narrow_box = CavityBoxSpec {
        lx_m: 0.12,
        ly_m: 0.08,
        lz_m: 0.08,
        nx: 3,
        ny: 4,
        nz: 4,
        order: 1,
    };
    let cutoff_port = WaveguidePortSpec {
        wall: WaveguidePortWall::XMin,
        broad_cell_start: 1,
        broad_cell_end: 3,
        narrow_cell_start: 1,
        narrow_cell_end: 3,
        incident_power_w: 500.0,
    };
    let cutoff_mesh =
        CavityMesh3d::new_with_waveguide_port(narrow_box, cutoff_port).expect("geometry valid");
    let cutoff_cells = vec![CellDielectric::air(); narrow_box.cell_count()];
    let err_cutoff =
        with_cx(|cx| solve_time_harmonic_cavity(&cutoff_mesh, &cutoff_cells, &solve_cfg, cx))
            .expect_err("below-cutoff waveguide must be refused");
    assert!(matches!(err_cutoff, CavityError::WaveguideCutoff { .. }));

    // 2. Non-passive dielectric (eps' < 1.0) and active gain (eps'' < 0.0) refused.
    let mesh =
        CavityMesh3d::new_with_waveguide_port(box_spec, port).expect("valid waveguide cavity mesh");
    let mut bad_eps_re = cells.clone();
    bad_eps_re[0].eps_prime = 0.75;
    let err_re = with_cx(|cx| solve_time_harmonic_cavity(&mesh, &bad_eps_re, &solve_cfg, cx))
        .expect_err("eps' < 1.0 must be refused");
    assert!(matches!(
        err_re,
        CavityError::InvalidMaterial { cell: 0, .. }
    ));

    let mut bad_eps_im = cells.clone();
    bad_eps_im[1].eps_double_prime_dipolar = -0.25;
    let err_im = with_cx(|cx| solve_time_harmonic_cavity(&mesh, &bad_eps_im, &solve_cfg, cx))
        .expect_err("negative dielectric loss must be refused");
    assert!(matches!(
        err_im,
        CavityError::InvalidMaterial { cell: 1, .. }
    ));

    // 3. Invalid zero box dimension refused.
    let zero_box = CavityBoxSpec {
        lx_m: 0.0,
        ..box_spec
    };
    assert!(matches!(
        CavityMesh3d::new_pec_cavity(zero_box),
        Err(CavityError::InvalidGeometry(_))
    ));

    // 4. Oversized mesh breaching RULE 1.1 MAX_FREE_DOFS_3D cap refused.
    let huge_box = CavityBoxSpec {
        lx_m: 0.30,
        ly_m: 0.30,
        lz_m: 0.30,
        nx: 12,
        ny: 12,
        nz: 12,
        order: 2,
    };
    let err_cap = CavityMesh3d::new_pec_cavity(huge_box)
        .expect_err("oversized 3D mesh must refuse via DOF cap");
    assert!(matches!(
        err_cap,
        CavityError::DofCapExceeded {
            max_free_dofs: MAX_FREE_DOFS_3D,
            ..
        }
    ));

    // 5. Cooperative cancellation through Cx refused cleanly.
    let err_cancel =
        with_cancelled_cx(|cx| solve_time_harmonic_cavity(&mesh, &cells, &solve_cfg, cx))
            .expect_err("cancelled Cx must abort solve");
    assert_eq!(err_cancel, CavityError::Cancelled);
}
