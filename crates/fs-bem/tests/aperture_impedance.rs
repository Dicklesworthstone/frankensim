//! G1 of M2.5-W3a: an aperture matrix on an unbaffled closed tube body (two
//! wall holes plus the mouth) converges under a conforming panel ladder, and
//! the collocation and Galerkin routes converge together on a partitioned
//! sphere. G1 of M2.5-W3b realizes the same matrix as a delay-extracted,
//! shared-pole rational model. Large: run release, --test-threads=1, on
//! ts1/trj.
use fs_bem::helmholtz::aperture::{
    Aperture, ApertureRefinement, ApertureRoute, aperture_impedance, refine_aperture_supports,
};
use fs_bem::helmholtz::{HelmholtzError, IterativeOptions, Medium};
use fs_bem::panel3d::SpherePanels;
use fs_bem::radiation_bake::lathe_profile;
use fs_bem::reciprocal_radiation::Budget;
use fs_exec::CancelGate;
use fs_math::{c64::C64, det};

/// Two disjoint caps and the rest of a unit sphere.
fn partition(surface: &SpherePanels) -> Vec<Aperture> {
    let cap = |axis: [f64; 3], cos_half_angle: f64| -> Vec<f64> {
        surface
            .centroids()
            .iter()
            .map(|c| {
                let r = det::sqrt(c[0] * c[0] + c[1] * c[1] + c[2] * c[2]);
                let along = (c[0] * axis[0] + c[1] * axis[1] + c[2] * axis[2]) / r;
                f64::from(u8::from(along > cos_half_angle))
            })
            .collect()
    };
    let (a, b) = (cap([0.0, 0.0, 1.0], 0.85), cap([-1.0, 0.0, 0.0], 0.9));
    let rest = a.iter().zip(&b).map(|(x, y)| 1.0 - x - y).collect();
    [
        (a, [0.0, 0.0, 1.0]),
        (b, [-1.0, 0.0, 0.0]),
        (rest, [0.0, 1.0, 0.0]),
    ]
    .into_iter()
    .map(|(shape, axis)| Aperture {
        shape,
        reference_point: axis,
        normal: axis,
    })
    .collect()
}

#[test]
fn multi_aperture_routes_converge_together() {
    // rho = c = 1 on a unit sphere. The sum of every entry is the pulsating
    // sphere (the apertures partition it), exact for the discrete shapes.
    let medium = Medium {
        density: 1.0,
        sound_speed: 1.0,
    };
    let omegas = [0.3, 0.6, 0.9];
    let gate = CancelGate::new_clock_free();
    let budget = Budget {
        maximum_unknowns: 4096,
        maximum_cache_bytes: 1 << 30,
        maximum_work: 200_000_000_000,
        angular_refinement: 0,
    };
    let mut levels = Vec::new();
    for level in [2, 3] {
        let surface = SpherePanels::icosphere(1.0, level).unwrap();
        let apertures = partition(&surface);
        let area: f64 = surface.areas().iter().sum();
        let route = |route: &ApertureRoute| {
            aperture_impedance(&surface, &apertures, &omegas, medium, route, &gate).unwrap()
        };
        let galerkin = route(&ApertureRoute::Galerkin { budget });
        let collocation = route(&ApertureRoute::Collocation { iterative: None });
        let mut rows = Vec::new();
        for (g, c) in galerkin.rows.iter().zip(&collocation.rows) {
            assert!(g.reciprocity_defect <= 1e-12 && g.passivity_margin >= -1e-12);
            let ka = g.omega;
            let oracle = C64::new(ka * ka, -ka).scale(area / (1.0 + ka * ka));
            let total = |z: &[C64]| z.iter().fold(C64::ZERO, |s, &v| s + v);
            let eg = (total(&g.impedance) - oracle).abs() / oracle.abs();
            let ec = (total(&c.impedance) - oracle).abs() / oracle.abs();
            let gap: Vec<C64> = g
                .impedance
                .iter()
                .zip(&c.impedance)
                .map(|(&a, &b)| a - b)
                .collect();
            let gap = frobenius(&gap) / frobenius(&g.impedance);
            println!(
                "{{\"suite\":\"fs-bem-aperture\",\"case\":\"route-convergence\",\"level\":{level},\"panels\":{},\"ka\":{ka},\"galerkin_pulsating_rel\":{eg:.3e},\"collocation_pulsating_rel\":{ec:.3e},\"route_gap\":{gap:.3e},\"collocation_defect\":{:.3e},\"collocation_margin\":{:.3e}}}",
                surface.areas().len(),
                c.reciprocity_defect,
                c.passivity_margin
            );
            rows.push((eg, ec, gap));
        }
        levels.push(rows);
    }
    for (coarse, fine) in levels[0].iter().zip(&levels[1]) {
        assert!(
            fine.0 < coarse.0,
            "galerkin pulsating error must fall: {coarse:?} -> {fine:?}"
        );
        assert!(
            fine.1 < coarse.1,
            "collocation pulsating error must fall: {coarse:?} -> {fine:?}"
        );
        assert!(
            fine.2 < coarse.2,
            "route gap must fall: {coarse:?} -> {fine:?}"
        );
    }
}

const RADIUS: f64 = 0.015;
const LENGTH: f64 = 0.12;
/// Hole extents on the wall grid: axial [x0, x1] and angular [t0, t1] are
/// grid lines of every rung, so each hole is an exact union of panels.
const HOLES: [((f64, f64), (f64, f64)); 2] = [
    ((0.03, 0.04), (0.0, core::f64::consts::TAU / 12.0)),
    (
        (0.07, 0.08),
        (
            core::f64::consts::PI,
            core::f64::consts::PI + core::f64::consts::TAU / 12.0,
        ),
    ),
];

fn tube(rung: usize) -> (SpherePanels, Vec<Aperture>) {
    tube_grid(12 << rung)
}

fn tube_grid(grid: usize) -> (SpherePanels, Vec<Aperture>) {
    let stations = grid;
    let around = grid;
    // Equal-area faceting: each ring polygon encloses pi R^2. Inscribed rings
    // (radius R) were measured first: the mouth area ran 6.75e-4 / 6.99e-4 /
    // 7.05e-4 m^2 against pi R^2 = 7.07e-4 over 12 / 24 / 48 sides, and that
    // O(h^2) area deficit set the 500 Hz ladder steps (5.3e-2, 1.3e-2).
    let angle = core::f64::consts::TAU / around as f64;
    let radius = RADIUS * det::sqrt(angle / det::sin(angle));
    let profile: Vec<(f64, f64)> = (0..=stations)
        .map(|i| (LENGTH * i as f64 / stations as f64, radius))
        .collect();
    let body = lathe_profile(&profile, around).unwrap();
    let mouth: Vec<f64> = body
        .driven_mask()
        .iter()
        .map(|&d| f64::from(u8::from(d)))
        .collect();
    let surface = SpherePanels::from_triangles(body.triangles).unwrap();
    let mut apertures = Vec::new();
    for &((x0, x1), (t0, t1)) in &HOLES {
        let shape = surface
            .centroids()
            .iter()
            .map(|c| {
                let mut angle = det::atan2(c[2], c[1]);
                if angle < 0.0 {
                    angle += core::f64::consts::TAU;
                }
                let wall = (det::hypot(c[1], c[2]) - RADIUS).abs() < 0.05 * RADIUS;
                f64::from(u8::from(
                    wall && c[0] > x0 && c[0] < x1 && angle > t0 && angle < t1,
                ))
            })
            .collect();
        let middle = 0.5 * (t0 + t1);
        let (s, c) = det::sin_cos(middle);
        apertures.push(Aperture {
            shape,
            reference_point: [0.5 * (x0 + x1), RADIUS * c, RADIUS * s],
            normal: [0.0, c, s],
        });
    }
    apertures.push(Aperture {
        shape: mouth,
        reference_point: [LENGTH, 0.0, 0.0],
        normal: [1.0, 0.0, 0.0],
    });
    (surface, apertures)
}

fn frobenius(z: &[C64]) -> f64 {
    det::sqrt(z.iter().map(|v| v.norm_sq()).sum())
}

/// The W3a body ladder: monotone convergence at a consistent observed order,
/// with a Richardson cross-check. This is NOT the bead's 1e-3 G1 gate, which
/// the constant-panel owner does not reach at affordable rungs. trj b187
/// measured successive steps 2.07e-2 / 8.6e-3 / 3.6e-3 at 500 Hz, ratios
/// 2.39 and 2.37, about O(h^1.25): the piston velocity jumps at every
/// aperture edge.
#[test]
fn multi_aperture_body_panel_ladder_converges() {
    let medium = Medium::air();
    let omegas: Vec<f64> = [500.0, 2000.0]
        .iter()
        .map(|f| core::f64::consts::TAU * f)
        .collect();
    let gate = CancelGate::new_clock_free();
    // Workers and the M2L row cache are scheduling budgets only: every dense
    // and iterative solve is bit-identical at any worker count. At most 8
    // workers: the owner's run limit is 8 cores (AGENTS.md RULE 1.1).
    let workers = std::thread::available_parallelism().map_or(1, |n| n.get().min(8));
    // 360 / 1488 / 5856 panels solve dense; the 23232-panel rung is above the
    // dense cap and routes to the FMM/GMRES owner. Its order-5 interpolation
    // error is far below the finest ladder step.
    let route = ApertureRoute::Collocation {
        iterative: Some(IterativeOptions {
            tol: 1e-8,
            fmm_order: 5,
            // The near field dominates this rung's matvecs (b180 profile):
            // cache it once per frequency; values are unchanged.
            near_field_cache_bytes: 8 << 30,
            workers,
            m2l_cache_bytes: 16 << 30,
            ..IterativeOptions::default()
        }),
    };
    let mut ladder = Vec::new();
    for rung in 0..4 {
        let (surface, apertures) = tube(rung);
        // Exact unions of panels; their areas converge with the faceting.
        let areas: Vec<f64> = apertures
            .iter()
            .map(|a| {
                a.shape
                    .iter()
                    .zip(surface.areas())
                    .map(|(s, a)| s * a)
                    .sum()
            })
            .collect();
        let started = std::time::Instant::now();
        let matrix = fs_bem::helmholtz::with_dense_workers(workers, || {
            aperture_impedance(&surface, &apertures, &omegas, medium, &route, &gate)
        })
        .unwrap();
        let expected = if rung < 3 { "dense" } else { "iterative" };
        assert!(matrix.rows.iter().all(|row| row.route == expected));
        for row in &matrix.rows {
            println!(
                "{{\"suite\":\"fs-bem-aperture\",\"case\":\"tube-ladder-row\",\"rung\":{rung},\"panels\":{},\"hz\":{:.1},\"route\":\"{}\",\"reciprocity_defect\":{:.3e},\"passivity_margin\":{:.3e},\"aperture_areas_m2\":{areas:?},\"wall_s\":{:.1}}}",
                surface.areas().len(),
                row.omega / core::f64::consts::TAU,
                row.route,
                row.reciprocity_defect,
                row.passivity_margin,
                started.elapsed().as_secs_f64()
            );
        }
        ladder.push(matrix);
    }
    // All rows are printed before any gate fires.
    let ladders: Vec<(Vec<f64>, Vec<f64>)> = (0..omegas.len())
        .map(|f| {
            let steps: Vec<f64> = ladder
                .windows(2)
                .map(|w| {
                    let (coarse, fine) = (&w[0].rows[f].impedance, &w[1].rows[f].impedance);
                    let gap: Vec<C64> = coarse.iter().zip(fine).map(|(&a, &b)| a - b).collect();
                    frobenius(&gap) / frobenius(fine)
                })
                .collect();
            let ratios: Vec<f64> = steps.windows(2).map(|s| s[0] / s[1]).collect();
            // Richardson with the last observed ratio from rungs (1, 2) and
            // (2, 3). Their disagreement is a model-free check of how far the
            // extrapolation itself can be trusted; nothing gates on it.
            let r = ratios[ratios.len() - 1];
            let extrapolate = |coarse: usize, fine: usize| -> Vec<C64> {
                let (c, x) = (&ladder[coarse].rows[f].impedance, &ladder[fine].rows[f].impedance);
                x.iter()
                    .zip(c)
                    .map(|(&x, &c)| x + (x - c).scale(1.0 / (r - 1.0)))
                    .collect()
            };
            let (r12, r23) = (extrapolate(1, 2), extrapolate(2, 3));
            let gap: Vec<C64> = r23.iter().zip(&r12).map(|(&a, &b)| a - b).collect();
            println!(
                "{{\"suite\":\"fs-bem-aperture\",\"case\":\"tube-ladder\",\"hz\":{:.1},\"successive_frobenius\":{steps:?},\"ratios\":{ratios:?},\"finest_error_estimate\":{:.3e},\"richardson_cross_check\":{:.3e}}}",
                omegas[f] / core::f64::consts::TAU,
                steps[steps.len() - 1] / (r - 1.0),
                frobenius(&gap) / frobenius(&r23)
            );
            (steps, ratios)
        })
        .collect();
    for ((steps, ratios), &omega) in ladders.iter().zip(&omegas) {
        assert!(
            steps.windows(2).all(|s| s[1] < s[0]),
            "ladder must converge at {omega}: {steps:?}"
        );
        // A consistent observed order: successive ratios within 15% and
        // above 2, i.e. better than first order in h.
        assert!(
            ratios.iter().all(|&q| q > 2.0) && (ratios[0] / ratios[1] - 1.0).abs() < 0.15,
            "inconsistent observed order at {omega}: {ratios:?}"
        );
    }
}

#[test]
fn aperture_support_refinement_retains_geometry_and_field_work() {
    let (surface, mut ports) = tube(0);
    for value in &mut ports[0].shape {
        *value *= -0.75;
    }
    let gate = CancelGate::new_clock_free();
    let options = ApertureRefinement {
        levels: 2,
        neighbor_layers: 2,
        maximum_panels: 2048,
    };
    let (refined, fields) =
        refine_aperture_supports(&surface, &ports, &[0, 1], options, &gate).unwrap();
    let panel_count = refined.areas().len();
    assert!(panel_count > surface.areas().len());
    let at_cap = ApertureRefinement {
        maximum_panels: panel_count,
        ..options
    };
    let (repeated, repeat_fields) =
        refine_aperture_supports(&surface, &ports, &[1, 0, 0], at_cap, &gate).unwrap();
    assert_eq!(repeated.triangles(), refined.triangles());
    let integral = |surface: &SpherePanels, field: &Aperture, power: i32| {
        surface
            .areas()
            .iter()
            .zip(&field.shape)
            .map(|(&area, &value)| area * value.powi(power))
            .sum::<f64>()
    };
    for ((original, child), repeated) in ports.iter().zip(&fields).zip(&repeat_fields) {
        assert_eq!(child.reference_point, original.reference_point);
        assert_eq!(child.normal, original.normal);
        assert_eq!(child.shape, repeated.shape);
        for power in [0, 1, 2] {
            let before = integral(&surface, original, power);
            let after = integral(&refined, child, power);
            assert!((after / before - 1.0).abs() <= 1e-13);
        }
    }
    assert!(matches!(
        refine_aperture_supports(
            &surface, &ports, &[0, 1],
            ApertureRefinement { maximum_panels: panel_count - 1, ..options },
            &gate,
        ),
        Err(HelmholtzError::WorkCap { panels }) if panels == panel_count,
    ));
    assert!(refine_aperture_supports(&surface, &ports, &[ports.len()], options, &gate).is_err());
    let triangles = surface.triangles().unwrap();
    let open = SpherePanels::from_triangles(triangles[..triangles.len() - 1].to_vec()).unwrap();
    for port in &mut ports {
        port.shape.pop();
    }
    assert!(matches!(
        refine_aperture_supports(&open, &ports, &[0, 1], options, &gate),
        Err(HelmholtzError::BadParameter {
            what: "aperture refinement requires a closed mesh"
        }),
    ));
    gate.request();
    assert!(matches!(
        refine_aperture_supports(&open, &ports, &[0, 1], options, &gate),
        Err(HelmholtzError::Cancelled),
    ));
}

#[test]
#[ignore = "locally refined aperture ladder to 20,256 panels: release only, 6 + 7 GiB solver caches, up to 8 workers"]
fn locally_refined_aperture_body_panel_ladder() {
    let medium = Medium::air();
    let omegas = [500.0, 2000.0].map(|hz| hz * core::f64::consts::TAU);
    let gate = CancelGate::new_clock_free();
    let workers = std::thread::available_parallelism().map_or(1, |n| n.get().min(8));
    let route = ApertureRoute::Collocation {
        iterative: Some(IterativeOptions {
            tol: 1e-8,
            fmm_order: 5,
            leaf_capacity: 64,
            workers,
            near_field_cache_bytes: 6 << 30,
            m2l_cache_bytes: 7 << 30,
            ..IterativeOptions::default()
        }),
    };
    let (base, ports) = tube_grid(48);
    let solve = |surface: &SpherePanels, ports: &[Aperture], base_grid, levels| {
        let started = std::time::Instant::now();
        let matrix = fs_bem::helmholtz::with_dense_workers(workers, || {
            aperture_impedance(surface, ports, &omegas, medium, &route, &gate)
        })
        .unwrap();
        for row in &matrix.rows {
            println!(
                "{{\"suite\":\"fs-bem-aperture\",\"case\":\"local-tube-row\",\"base_grid\":{base_grid},\"levels\":{levels},\"panels\":{},\"hz\":{},\"passivity_margin\":{:.12e},\"reciprocity_defect\":{:.12e},\"route\":\"{}\",\"elapsed_s\":{:.6}}}",
                surface.areas().len(),
                row.omega / core::f64::consts::TAU,
                row.passivity_margin,
                row.reciprocity_defect,
                row.route,
                started.elapsed().as_secs_f64()
            );
        }
        assert!(
            matrix
                .rows
                .iter()
                .all(|row| row.passivity_margin.is_finite() && row.passivity_margin >= 0.0)
        );
        let route = if surface.areas().len() > fs_bem::helmholtz::MAX_DENSE_PANELS {
            "iterative"
        } else {
            "dense"
        };
        assert!(matrix.rows.iter().all(|row| row.route == route));
        matrix
    };
    let options = |levels| ApertureRefinement {
        levels,
        neighbor_layers: 2,
        maximum_panels: 32768,
    };
    let baseline = solve(&base, &ports, 48, 0);
    let mut ladder = vec![baseline];
    for levels in 1..=4 {
        let (surface, ports) =
            refine_aperture_supports(&base, &ports, &[0, 1], options(levels), &gate).unwrap();
        let result = solve(&surface, &ports, 48, levels);
        assert!(
            result
                .volume_gains
                .iter()
                .zip(&ladder[0].volume_gains)
                .all(|(&refined, &base)| (refined / base - 1.0).abs() < 1e-12)
        );
        ladder.push(result);
    }
    // A separate base grid challenges errors that local refinement cannot
    // remove, including the original faceting and the fixed mouth mesh.
    let (reference_base, reference_ports) = tube_grid(72);
    let (reference_surface, reference_ports) = refine_aperture_supports(
        &reference_base,
        &reference_ports,
        &[0, 1],
        options(3),
        &gate,
    )
    .unwrap();
    let independent = solve(&reference_surface, &reference_ports, 72, 3);
    let relative_gap = |a: &[C64], b: &[C64]| {
        let delta: Vec<_> = a.iter().zip(b).map(|(&a, &b)| a - b).collect();
        frobenius(&delta) / frobenius(b)
    };
    let mut accepted = true;
    for (i, omega) in omegas.into_iter().enumerate() {
        let steps: Vec<_> = ladder
            .windows(2)
            .map(|w| relative_gap(&w[0].rows[i].impedance, &w[1].rows[i].impedance))
            .collect();
        let last = steps[steps.len() - 1];
        let ratio = steps[steps.len() - 2] / last;
        let estimate = last / (ratio - 1.0);
        let holdout = relative_gap(
            &ladder.last().unwrap().rows[i].impedance,
            &independent.rows[i].impedance,
        );
        let pass = steps.windows(2).all(|step| step[0] > step[1])
            && estimate.is_finite()
            && estimate > 0.0
            && estimate <= 1e-3
            && holdout <= 1e-3;
        println!(
            "{{\"suite\":\"fs-bem-aperture\",\"case\":\"local-tube-accuracy\",\"hz\":{},\"steps\":{steps:?},\"finest_error_estimate\":{estimate:.12e},\"independent_mesh_gap\":{holdout:.12e},\"tolerance\":0.001,\"pass\":{pass}}}",
            omega / core::f64::consts::TAU,
        );
        accepted &= pass;
    }
    assert!(
        accepted,
        "tube discretization must meet the 1e-3 Frobenius gate at both frequencies"
    );
}

/// W3b G1: the coarse tube's aperture matrix (200 Hz to 4 kHz) as a
/// delay-extracted, shared-pole rational model. Delays are the reference
/// point distances over c. The order ladder must fall monotonically to the
/// declared 1e-3 matrix-relative operator tolerance; grid passivity of the
/// restored model is reported. A separate uniform-grid causality check on the
/// raw BEM data must pass before fitting.
#[test]
fn mimo_rational_order_ladder() {
    use fs_vfit::FitOptions;
    use fs_vfit::causality::{CausalityError, CausalityOptions, check_mimo_causality};
    use fs_vfit::mimo::{
        MAX_MIMO_REPAIR_ROUNDS, MimoBandVerdict, MimoLimitError, MimoRepairLimits,
        certify_delayed_mimo_band_passivity, check_delayed_mimo_passivity, delayed_mimo_vector_fit,
        fit_delayed_mimo_with_limit, repair_delayed_mimo_with_limits,
    };
    use fs_vfit::passivity::PassivityError;
    let (surface, apertures) = tube(0);
    let medium = Medium::air();
    let omegas: Vec<f64> = (0..120)
        .map(|i| core::f64::consts::TAU * 200.0 * det::exp(det::ln(20.0) * f64::from(i) / 119.0))
        .collect();
    let gate = CancelGate::new_clock_free();
    let sample = |frequencies: &[f64]| -> Vec<Vec<C64>> {
        let matrix = aperture_impedance(
            &surface,
            &apertures,
            frequencies,
            medium,
            &ApertureRoute::Collocation { iterative: None },
            &gate,
        )
        .unwrap();
        // Convert e^{-iwt} BEM data onto fs-vfit's s = i omega axis.
        matrix
            .rows
            .iter()
            .map(|r| r.impedance.iter().map(|z| z.conj()).collect())
            .collect()
    };
    let n = apertures.len();
    let delays: Vec<f64> = (0..n * n)
        .map(|i| {
            let (a, b) = (
                apertures[i / n].reference_point,
                apertures[i % n].reference_point,
            );
            let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
            det::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) / medium.sound_speed
        })
        .collect();

    // The dispersion check requires a uniform half-step grid. Its conclusion
    // is conditional on the stated envelope for the unmeasured high-frequency tail.
    let dispersion_omegas: Vec<_> = (0..96)
        .map(|i| core::f64::consts::TAU * 4_000.0 * (f64::from(i) + 0.5) / 96.0)
        .collect();
    let dispersion_data = sample(&dispersion_omegas);
    let causality_options = CausalityOptions {
        subtractions: 4,
        tail_bound_ratio: 3.0,
        relative_data_tolerance: 1e-3,
    };
    let reports = check_mimo_causality(
        &dispersion_omegas,
        &dispersion_data,
        n,
        &delays,
        &causality_options,
    )
    .unwrap();
    assert_eq!(reports.len(), n * n);
    let worst_ratio = reports
        .iter()
        .map(|r| r.worst_ratio)
        .fold(0.0_f64, f64::max);

    let mut overextracted = delays.clone();
    overextracted[1] += 500e-6;
    let Err(CausalityError::NonCausal {
        entry: 1,
        error,
        bound,
        ..
    }) = check_mimo_causality(
        &dispersion_omegas,
        &dispersion_data,
        n,
        &overextracted,
        &causality_options,
    )
    else {
        panic!("the planted advance must fail at mutual entry 1");
    };
    println!(
        "{{\"suite\":\"fs-bem-aperture\",\"case\":\"mimo-bem-causality\",\"entries\":{},\"samples\":{},\"worst_ratio\":{worst_ratio:.12e},\"planted_advance_us\":500,\"planted_error_ratio\":{:.12e},\"tail_bound_ratio\":{}}}",
        reports.len(),
        dispersion_omegas.len(),
        error / bound,
        causality_options.tail_bound_ratio,
    );

    let data = sample(&omegas);
    let mut errors = Vec::new();
    let mut finest = None;
    for order in [2, 4, 6, 8] {
        let opts = FitOptions {
            fit_d: false,
            ..FitOptions::new(order)
        };
        let (model, report) =
            delayed_mimo_vector_fit(&omegas, &data, n, &delays, &opts, true).unwrap();
        println!(
            "{{\"suite\":\"fs-bem-aperture\",\"case\":\"mimo-order-ladder\",\"order\":{order},\"max_rel\":{:.3e},\"rms_rel\":{:.3e},\"data_reciprocity\":{:.3e},\"stable\":{}}}",
            report.max_relative_error,
            report.rms_relative_error,
            report.data_reciprocity_defect,
            model.model.is_stable()
        );
        errors.push(report.max_relative_error);
        finest = Some(model);
    }
    let model = finest.unwrap();
    let band = (omegas[0], omegas[omegas.len() - 1]);
    let passivity = check_delayed_mimo_passivity(&model, band).unwrap();
    println!(
        "{{\"suite\":\"fs-bem-aperture\",\"case\":\"mimo-passivity\",\"passive\":{},\"worst\":{:.3e},\"worst_rad_s\":{:.1},\"violations\":{}}}",
        passivity.passive,
        passivity.worst.0,
        passivity.worst.1,
        passivity.violation_freqs.len()
    );
    assert!(
        errors.windows(2).all(|e| e[1] < e[0]),
        "order ladder must fall: {errors:?}"
    );
    assert!(errors[errors.len() - 1] <= 1e-3, "finest order: {errors:?}");
    // Repair moves residues only, and must stay within 0.1 x the 1e-3
    // operator tolerance over the band.
    let repair_limits = MimoRepairLimits {
        max_rounds: MAX_MIMO_REPAIR_ROUNDS,
        max_working_bytes: 64 << 20,
        max_relative_change: 1e-4,
    };
    let (repaired, repair) = repair_delayed_mimo_with_limits(&model, band, repair_limits).unwrap();
    println!(
        "{{\"suite\":\"fs-bem-aperture\",\"case\":\"mimo-repair\",\"rounds\":{},\"relative_perturbation\":{:.3e},\"max_relative_change\":{:.3e},\"passive\":{},\"worst\":{:.3e}}}",
        repair.rounds,
        repair.relative_perturbation,
        repair.max_relative_change,
        repair.certificate.passive,
        repair.certificate.worst.0
    );
    assert!(repair.certificate.passive);
    assert_eq!(repaired.model.poles, model.model.poles);
    assert!(
        repair.max_relative_change <= 1e-4,
        "repair perturbation {:.3e} above 0.1 x tol",
        repair.max_relative_change
    );
    let proof = certify_delayed_mimo_band_passivity(&repaired, [band.0, band.1], 65_536).unwrap();
    let passed = proof.verdict == MimoBandVerdict::Certified;
    println!(
        "{{\"suite\":\"fs-bem-aperture\",\"case\":\"mimo-band-passivity\",\"omega_min\":{},\"omega_max\":{},\"checked_intervals\":{},\"pass\":{passed}}}",
        band.0, band.1, proof.checked_intervals
    );
    assert!(passed, "{proof:?}");

    let cap_options = FitOptions {
        fit_d: false,
        ..FitOptions::new(8)
    };
    let (first_accepted, accepted_report) =
        fit_delayed_mimo_with_limit(&omegas, &data, n, &delays, &cap_options, true, 1e-3).unwrap();
    let accepted_order = first_accepted.model.order();
    assert!((2..=cap_options.order).contains(&accepted_order));
    let at_cap = FitOptions {
        order: accepted_order,
        ..cap_options
    };
    let (replay, _) =
        fit_delayed_mimo_with_limit(&omegas, &data, n, &delays, &at_cap, true, 1e-3).unwrap();
    assert_eq!(replay, first_accepted);
    let below_cap = FitOptions {
        order: accepted_order - 1,
        ..cap_options
    };
    let order_refusal =
        fit_delayed_mimo_with_limit(&omegas, &data, n, &delays, &below_cap, true, 1e-3)
            .unwrap_err();
    let MimoLimitError::OrderCap {
        max_order,
        best_relative_error: Some(below_cap_error),
    } = order_refusal
    else {
        panic!("missing order-cap refusal: {order_refusal:?}");
    };
    assert_eq!(max_order, below_cap.order);
    assert!(below_cap_error > 1e-3);

    let change = repair.max_relative_change;
    assert!(repair.rounds > 0 && change > 0.0);
    let exact_limits = MimoRepairLimits {
        max_rounds: repair.rounds,
        max_relative_change: change,
        ..repair_limits
    };
    let (exact, exact_report) =
        repair_delayed_mimo_with_limits(&model, band, exact_limits).unwrap();
    assert_eq!(exact, repaired);
    assert_eq!(exact_report.max_relative_change.to_bits(), change.to_bits());
    let below_change = MimoRepairLimits {
        max_relative_change: change.next_down(),
        ..exact_limits
    };
    assert!(matches!(
        repair_delayed_mimo_with_limits(&model, band, below_change),
        Err(MimoLimitError::RepairPerturbation { maximum, observed })
            if maximum.to_bits() == change.next_down().to_bits()
                && observed.to_bits() == change.to_bits()
    ));
    let below_rounds = MimoRepairLimits {
        max_rounds: repair.rounds - 1,
        ..exact_limits
    };
    assert!(matches!(
        repair_delayed_mimo_with_limits(&model, band, below_rounds),
        Err(MimoLimitError::Repair(PassivityError::RepairFailed { rounds }))
            if rounds == repair.rounds - 1
    ));
    println!(
        "{{\"suite\":\"fs-bem-aperture\",\"case\":\"mimo_fit_caps\",\"order_at_gate\":{accepted_order},\"order_below_gate\":{max_order},\"error_at_gate\":{:.12e},\"error_below_gate\":{below_cap_error:.12e},\"fit_tolerance\":0.001,\"repair_rounds\":{},\"repair_change\":{change:.12e},\"repair_tolerance\":0.0001,\"exact_budgets_pass\":true,\"below_budgets_refused\":true}}",
        accepted_report.max_relative_error, repair.rounds
    );

    // Both identifiers see the same proper subset of physical samples. The
    // vector-fit ladder above keeps its original full-grid acceptance.
    let training: Vec<_> = (0..omegas.len())
        .filter(|&i| i % 4 == 0 || i == omegas.len() - 1)
        .collect();
    let train_omega: Vec<_> = training.iter().map(|&i| omegas[i]).collect();
    let train_data: Vec<_> = training.iter().map(|&i| data[i].clone()).collect();
    let shift = |z: &[C64], omega: f64| -> Vec<C64> {
        z.iter()
            .zip(&delays)
            .map(|(&value, &tau)| {
                let (sine, cosine) = det::sin_cos(omega * tau);
                value * C64::new(cosine, sine)
            })
            .collect()
    };
    let extracted: Vec<_> = train_data
        .iter()
        .zip(&train_omega)
        .map(|(z, &w)| shift(z, w))
        .collect();
    let (loewner, _) = fs_vfit::loewner::mimo::fit(&train_omega, &extracted, n, 24, 1e-10).unwrap();
    let opts = FitOptions {
        fit_d: false,
        ..FitOptions::new(8)
    };
    let (vf, _) =
        delayed_mimo_vector_fit(&train_omega, &train_data, n, &delays, &opts, true).unwrap();
    let relative = |a: &[C64], b: &[C64], scale: f64| {
        let gap: Vec<_> = a.iter().zip(b).map(|(&x, &y)| x - y).collect();
        assert!(scale.is_finite() && scale > 0.0, "invalid reference scale");
        let error = frobenius(&gap) / scale;
        assert!(error.is_finite(), "nonfinite held-out response error");
        error
    };
    let (mut loewner_error, mut vf_error, mut disagreement) = (0.0_f64, 0.0_f64, 0.0_f64);
    let mut withheld = 0;
    for (i, (&w, reference)) in omegas.iter().zip(&data).enumerate() {
        if i % 4 == 0 || i == omegas.len() - 1 {
            continue;
        }
        let a = shift(&loewner.eval_iw(w).unwrap(), -w);
        let b = vf.eval_iw(w);
        let scale = frobenius(reference);
        loewner_error = loewner_error.max(relative(&a, reference, scale));
        vf_error = vf_error.max(relative(&b, reference, scale));
        disagreement = disagreement.max(relative(&a, &b, scale));
        withheld += 1;
    }
    println!(
        "{{\"suite\":\"fs-bem-aperture\",\"case\":\"loewner_vs_vf_cross_check_mimo\",\"training\":{},\"withheld\":{withheld},\"loewner_states\":{},\"loewner_max_rel\":{loewner_error:.12e},\"vf_max_rel\":{vf_error:.12e},\"agreement_max_rel\":{disagreement:.12e},\"tolerance\":0.001}}",
        training.len(),
        loewner.state_count()
    );
    assert!(withheld >= 80, "withheld {withheld}");
    assert!(loewner_error <= 1e-3 && vf_error <= 1e-3 && disagreement <= 1e-3);
}

/// The W3a matrix as a duct-network boundary: the coarse tube's two holes and
/// mouth terminate the plane-wave bore of the same geometry through one coupled
/// load (`fs_duct::network::CoupledTermination`). Peaks of the input impedance
/// with and without the mutual terms show the external interaction is live;
/// the even-mode identity in fs-duct checks the coupled solve itself.
#[test]
fn aperture_matrix_terminates_a_duct_network() {
    use fs_duct::network::{
        CoupledTermination, DuctNetwork, JunctionCorrections, NetworkEdge, NetworkNode,
        NodeBoundary, network_port_impedance,
    };
    use fs_duct::{Duct, LossModel, Segment};
    use fs_material::gas::{GasSpec, GasState};
    let gas = GasState::try_new(&GasSpec::dry_air_ussa1976(), 293.15, 101_325.0).unwrap();
    let medium = Medium::from(&gas);
    let (surface, apertures) = tube(0);
    let gate = CancelGate::new_clock_free();
    let node = |id: &str, port: bool| NetworkNode {
        id: id.into(),
        boundary: if port {
            NodeBoundary::Port { label: id.into() }
        } else {
            NodeBoundary::Junction
        },
    };
    let edge = |id: &str, from: usize, to: usize, radius: f64, length: f64| NetworkEdge {
        id: id.into(),
        from,
        to,
        duct: Duct {
            segments: vec![Segment::Cylinder { radius, length }],
        },
        corrections: JunctionCorrections::Disabled,
    };
    // Hole centres at 35 and 75 mm on a 120 mm bore; 3 mm chimneys of the
    // holes' equal-area radius.
    let hole_radius =
        det::sqrt(0.01 * RADIUS * core::f64::consts::TAU / 12.0 / core::f64::consts::PI);
    let net = DuctNetwork {
        nodes: vec![
            node("in", true),
            node("j1", false),
            node("j2", false),
            node("mouth", true),
            node("h1", true),
            node("h2", true),
        ],
        edges: vec![
            edge("bore0", 0, 1, RADIUS, 0.035),
            edge("bore1", 1, 2, RADIUS, 0.04),
            edge("bore2", 2, 3, RADIUS, 0.045),
            edge("chimney1", 1, 4, hole_radius, 0.003),
            edge("chimney2", 2, 5, hole_radius, 0.003),
        ],
    };
    // Input impedance at frequency f, with the full matrix or its diagonal.
    let z_in = |f: f64, mutual: bool| -> C64 {
        let omega = core::f64::consts::TAU * f;
        let matrix = aperture_impedance(
            &surface,
            &apertures,
            &[omega],
            medium,
            &ApertureRoute::Collocation { iterative: None },
            &gate,
        )
        .unwrap();
        let mut z = matrix.acoustic(0).unwrap();
        if !mutual {
            for (i, v) in z.iter_mut().enumerate() {
                if i / 3 != i % 3 {
                    *v = C64::ZERO;
                }
            }
        }
        let coupled = CoupledTermination {
            omega,
            labels: vec!["h1".into(), "h2".into(), "mouth".into()],
            z,
            source_id: format!("{:016x}", matrix.declaration),
        };
        network_port_impedance(&net, &gas, omega, LossModel::Bessel)
            .unwrap()
            .drive_coupled("in", &[], &coupled, &gas)
            .unwrap()
            .impedance
    };
    // Coarse log scan, then golden-section refinement of each |Z| maximum.
    let scan: Vec<f64> = (0..121)
        .map(|i| 300.0 * det::exp(det::ln(10.0) * f64::from(i) / 120.0))
        .collect();
    let values: Vec<C64> = scan.iter().map(|&f| z_in(f, true)).collect();
    for (&f, z) in scan.iter().zip(&values) {
        assert!(z.re >= 0.0, "input impedance must stay passive at {f} Hz");
    }
    let magnitudes: Vec<f64> = values.iter().map(|z| z.abs()).collect();
    // 28 golden steps shrink a ~40-cent bracket below 1e-4 cent.
    let refine = |lo: f64, hi: f64, mutual: bool| -> f64 {
        let ratio = 0.5 * (det::sqrt(5.0) - 1.0);
        let (mut a, mut b) = (lo, hi);
        let (mut c, mut d) = (b - ratio * (b - a), a + ratio * (b - a));
        let (mut fc, mut fd) = (z_in(c, mutual).abs(), z_in(d, mutual).abs());
        for _ in 0..28 {
            // The surviving interior point stays in the next bracket.
            // Reuse its original impedance solve.
            if fc > fd {
                (b, d, fd) = (d, c, fc);
                c = b - ratio * (b - a);
                fc = z_in(c, mutual).abs();
            } else {
                (a, c, fc) = (c, d, fd);
                d = a + ratio * (b - a);
                fd = z_in(d, mutual).abs();
            }
        }
        0.5 * (a + b)
    };
    let mut shifts = Vec::new();
    for i in 1..scan.len() - 1 {
        if magnitudes[i] > magnitudes[i - 1] && magnitudes[i] > magnitudes[i + 1] {
            let coupled = refine(scan[i - 1], scan[i + 1], true);
            let diagonal = refine(scan[i - 1], scan[i + 1], false);
            let cents = 1200.0 * det::ln(coupled / diagonal) / core::f64::consts::LN_2;
            println!(
                "{{\"suite\":\"fs-bem-aperture\",\"case\":\"duct-network-peak\",\"coupled_hz\":{coupled:.3},\"self_only_hz\":{diagonal:.3},\"mutual_shift_cents\":{cents:.4}}}"
            );
            shifts.push(cents);
        }
    }
    assert!(
        shifts.len() >= 2,
        "input impedance peaks in 300-3000 Hz: {shifts:?}"
    );
    assert!(
        shifts.iter().any(|c| c.abs() > 0.01),
        "mutual radiation terms must move a resonance: {shifts:?}"
    );
}
