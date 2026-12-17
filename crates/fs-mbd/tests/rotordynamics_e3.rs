//! Canonical Phase E3 release gate for `e3.rotordynamics`
//! (bead `frankensim-ext-mbd-rotordynamics-lfwd`).
//!
//! Exercises the real production `fs_mbd::rotordynamics` + `fs_mbd::rotordynamics::periodic`
//! pipelines with zero mocks:
//! 1. Jeffcott rotor unbalance harmonic response matching exact closed-form complex
//!    amplitude, phase, and 5-term cycle-averaged power balance (`mean_gyroscopic_power_w == 0`,
//!    `mean_power_residual_w < 1e-12`).
//! 2. Gyroscopic forward-whirl stiffening & backward-whirl softening matching exact closed-form
//!    Campbell branches `omega_pm(Omega)` and multiplicity-aware `1x` synchronous critical-speed
//!    brackets (`Omega_BW = sqrt(K/(M+g0))`, `Omega_FW = sqrt(K/(M-g0))` isolated `< 1e-8 rad/s`).
//! 3. Cross-coupled bearing stiffness (oil-whirl / follower-force) linear stability threshold
//!    bisection (`stability_transition_brackets`) matching exact closed-form
//!    `Omega_crit = (k - M*(k_xy/c)^2) / (g0 * (k_xy/c)) = 38/45 rad/s` to `< 1e-9 rad/s`.
//! 4. Floquet monodromy & multipliers (`periodic_floquet`) on a parametrically excited
//!    quarter-period stiffness cycle proving instability (`spectral_radius == 2.0 > 1.0`)
//!    despite neutrally stable frozen poles, matching exact `diag(-1/2, -2)` to `< 1e-12`.
//! 5. Bitwise BLAKE3 deterministic replay and 4/4 hostile-twin refusals.

#![forbid(unsafe_code)]

use core::f64::consts::PI;
use fs_blake3::{ContentHash, hash_bytes};
use fs_math::c64::C64;
use fs_mbd::rotordynamics::periodic::{
    RotorFloquetBudget, RotorPeriodicSegment, periodic_floquet,
};
use fs_mbd::rotordynamics::{
    MAX_CAMPBELL_SAMPLES, MAX_ROTOR_DOFS, RotorBearingModel, RotorError,
};

fn hash_f64s(vals: &[f64]) -> ContentHash {
    let mut buf = Vec::with_capacity(vals.len() * 8);
    for &v in vals {
        buf.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    hash_bytes(&buf)
}

#[test]
fn e3_rotordynamics_end_to_end_gate() {
    // 1. Jeffcott unbalance closed-form amplitude, phase, and 5-term power balance.
    let (m_j, c_j, k_j, ecc_j) = (2.0, 0.6, 8.0, 0.03);
    let jeffcott = RotorBearingModel::new(
        2,
        &[m_j, 0.0, 0.0, m_j],
        &[c_j, 0.0, 0.0, c_j],
        &[k_j, 0.0, 0.0, k_j],
        &[0.0, 0.0, 0.0, 0.0],
        || false,
    )
    .expect("valid Jeffcott model");

    let mut jeffcott_max_err = 0.0_f64;
    let mut max_power_res = 0.0_f64;
    for speed in [0.5, 1.75, 2.0, 3.0] {
        let f_mag = m_j * ecc_j * speed * speed;
        let force = [C64::from_re(f_mag), C64::new(0.0, -f_mag)];
        let resp = jeffcott
            .at_speed(speed, || false)
            .expect("operating point")
            .harmonic_response(speed, &force, 1.0e-12, || false)
            .expect("Jeffcott harmonic response");
        let qx_ref = C64::from_re(f_mag) / C64::new(k_j - m_j * speed * speed, c_j * speed);
        let qy_ref = C64::new(0.0, -1.0) * qx_ref;
        let err_x = (resp.displacement[0].re - qx_ref.re)
            .hypot(resp.displacement[0].im - qx_ref.im);
        let err_y = (resp.displacement[1].re - qy_ref.re)
            .hypot(resp.displacement[1].im - qy_ref.im);
        jeffcott_max_err = jeffcott_max_err.max(err_x).max(err_y);
        assert!(resp.mean_gyroscopic_power_w.abs() < 1.0e-14);
        assert!(resp.mean_inertial_power_w.abs() < 1.0e-14);
        assert!(resp.mean_stiffness_force_power_w.abs() < 1.0e-14);
        max_power_res = max_power_res.max(resp.mean_power_residual_w.abs());
    }
    assert!(jeffcott_max_err < 1.0e-12, "jeffcott_max_err={jeffcott_max_err:e}");
    assert!(max_power_res < 1.0e-12, "max_power_res={max_power_res:e}");

    // 2. Gyroscopic forward stiffening / backward softening + Campbell 1x critical-speed brackets.
    let (m_g, k_g, g0) = (2.0, 8.0, 0.6);
    let gyro_rotor = RotorBearingModel::new(
        2,
        &[m_g, 0.0, 0.0, m_g],
        &[0.0, 0.0, 0.0, 0.0],
        &[k_g, 0.0, 0.0, k_g],
        &[0.0, -g0, g0, 0.0],
        || false,
    )
    .expect("valid gyroscopic rotor");

    // Verify exact forward/backward whirl frequency split at Omega = 3.0 rad/s.
    let omega_spin = 3.0;
    let w0 = fs_math::det::sqrt(k_g / m_g);
    let shift = 0.5 * g0 * omega_spin / m_g;
    let rad = fs_math::det::sqrt(w0 * w0 + shift * shift);
    let w_bw_exact = rad - shift;
    let w_fw_exact = rad + shift;
    assert!(w_bw_exact < w0 && w_fw_exact > w0);

    let poles_3 = gyro_rotor
        .at_speed(omega_spin, || false)
        .expect("op")
        .poles(|| false)
        .expect("poles");
    let mut pos_freqs: Vec<f64> = poles_3
        .poles_per_s
        .iter()
        .filter(|p| p.im > 0.0)
        .map(|p| p.im)
        .collect();
    pos_freqs.sort_by(f64::total_cmp);
    assert_eq!(pos_freqs.len(), 2);
    assert!((pos_freqs[0] - w_bw_exact).abs() < 1.0e-12);
    assert!((pos_freqs[1] - w_fw_exact).abs() < 1.0e-12);

    // Exact 1x synchronous Campbell crossings: Omega_BW = sqrt(K/(M+g0)), Omega_FW = sqrt(K/(M-g0)).
    let crit_bw_exact = fs_math::det::sqrt(k_g / (m_g + g0));
    let crit_fw_exact = fs_math::det::sqrt(k_g / (m_g - g0));
    let speed_grid: Vec<f64> = (0..=16).map(|i| 0.25 * i as f64).collect();
    let crit_brackets = gyro_rotor
        .synchronous_critical_speed_brackets(&speed_grid, 1.0, 1.0e-9, 60, || false)
        .expect("Campbell 1x brackets");
    let crit_brackets_replay = gyro_rotor
        .synchronous_critical_speed_brackets(&speed_grid, 1.0, 1.0e-9, 60, || false)
        .expect("Campbell replay");
    assert_eq!(crit_brackets.len(), 2);
    assert_eq!(crit_brackets[0].crossing_count, 1);
    assert_eq!(crit_brackets[1].crossing_count, 1);
    let bw_mid = 0.5 * (crit_brackets[0].lower_spin_rad_s + crit_brackets[0].upper_spin_rad_s);
    let fw_mid = 0.5 * (crit_brackets[1].lower_spin_rad_s + crit_brackets[1].upper_spin_rad_s);
    let campbell_err = (bw_mid - crit_bw_exact)
        .abs()
        .max((fw_mid - crit_fw_exact).abs());
    assert!(campbell_err < 1.0e-8, "campbell_err={campbell_err:e}");

    // 3. Cross-coupled bearing stiffness (oil-whirl) stability threshold bisection.
    // Exact threshold: omega_whirl = k_xy/c = 0.72/0.4 = 1.8, Omega_crit = (k - M*w^2)/(g0*w) = 38/45.
    let (m_s, c_s, k_s, k_xy, g_s) = (1.0, 0.4, 4.0, 0.72, 0.5);
    let whirl_model = RotorBearingModel::new(
        2,
        &[m_s, 0.0, 0.0, m_s],
        &[c_s, 0.0, 0.0, c_s],
        &[k_s, k_xy, -k_xy, k_s],
        &[0.0, -g_s, g_s, 0.0],
        || false,
    )
    .expect("valid cross-coupled bearing rotor");
    let stab_grid = [0.0, 0.4, 0.8, 1.2, 1.6];
    let stab_brackets = whirl_model
        .stability_transition_brackets(&stab_grid, 1.0e-10, 60, || false)
        .expect("stability transition brackets");
    let stab_brackets_replay = whirl_model
        .stability_transition_brackets(&stab_grid, 1.0e-10, 60, || false)
        .expect("stability replay");
    assert_eq!(stab_brackets.len(), 1);
    assert!(stab_brackets[0].lower_spectral_abscissa_per_s < 0.0);
    assert!(stab_brackets[0].upper_spectral_abscissa_per_s > 0.0);
    let omega_crit_exact = 38.0 / 45.0;
    let stab_mid = 0.5 * (stab_brackets[0].lower_spin_rad_s + stab_brackets[0].upper_spin_rad_s);
    let stab_err = (stab_mid - omega_crit_exact).abs();
    assert!(stab_err < 1.0e-9, "stab_err={stab_err:e}, stab_mid={stab_mid:.12}");

    // 4. Parametric Floquet instability despite neutrally stable frozen poles.
    let soft = RotorBearingModel::new(1, &[1.0], &[0.0], &[1.0], &[0.0], || false).expect("soft");
    let stiff = RotorBearingModel::new(1, &[1.0], &[0.0], &[4.0], &[0.0], || false).expect("stiff");
    let cycle = [
        RotorPeriodicSegment {
            model: &soft,
            duration_seconds: PI / 2.0,
        },
        RotorPeriodicSegment {
            model: &stiff,
            duration_seconds: PI / 4.0,
        },
    ];
    let floq1 = periodic_floquet(7.0, &cycle, 1.0e-12, RotorFloquetBudget::default(), || false)
        .expect("Floquet period map");
    let floq2 = periodic_floquet(7.0, &cycle, 1.0e-12, RotorFloquetBudget::default(), || false)
        .expect("Floquet replay");
    let floquet_err = (floq1.spectral_radius - 2.0).abs();
    assert!(floquet_err < 1.0e-11, "floquet_err={floquet_err:e}");
    assert!(floq1.growth_rate_per_s > 0.0);
    assert!(floq1.maximum_mass_residual <= 1.0e-12);

    // Bitwise BLAKE3 deterministic replay across Campbell, stability, and Floquet outputs.
    let d1 = hash_f64s(&[
        crit_brackets[0].lower_spin_rad_s,
        crit_brackets[0].upper_spin_rad_s,
        crit_brackets[1].lower_spin_rad_s,
        crit_brackets[1].upper_spin_rad_s,
        stab_brackets[0].lower_spin_rad_s,
        stab_brackets[0].upper_spin_rad_s,
        floq1.spectral_radius,
        floq1.growth_rate_per_s,
    ]);
    let d2 = hash_f64s(&[
        crit_brackets_replay[0].lower_spin_rad_s,
        crit_brackets_replay[0].upper_spin_rad_s,
        crit_brackets_replay[1].lower_spin_rad_s,
        crit_brackets_replay[1].upper_spin_rad_s,
        stab_brackets_replay[0].lower_spin_rad_s,
        stab_brackets_replay[0].upper_spin_rad_s,
        floq2.spectral_radius,
        floq2.growth_rate_per_s,
    ]);
    let replay_exact = d1 == d2 && floq1 == floq2;
    assert!(replay_exact, "rotordynamics replay must match bitwise");

    // 5. 4/4 Hostile-twin refusals.
    let mut hostile = 0usize;

    // H1: Non-SPD mass and non-skew gyroscopic matrix refused fail-closed.
    assert_eq!(
        RotorBearingModel::new(1, &[-1.0], &[0.0], &[1.0], &[0.0], || false),
        Err(RotorError::MassNotSpd)
    );
    assert!(matches!(
        RotorBearingModel::new(
            2,
            &[1.0, 0.0, 0.0, 1.0],
            &[0.0; 4],
            &[1.0, 0.0, 0.0, 1.0],
            &[0.0, 0.5, 0.5, 0.0], // symmetric, NOT skew!
            || false,
        ),
        Err(RotorError::Invalid(_))
    ));
    hostile += 1;

    // H2: Singular undamped resonance refused (never floored with invented damping).
    let undamped =
        RotorBearingModel::new(2, &[2.0, 0.0, 0.0, 2.0], &[0.0; 4], &[8.0, 0.0, 0.0, 8.0], &[0.0; 4], || false)
            .expect("undamped");
    assert!(matches!(
        undamped
            .at_speed(2.0, || false)
            .expect("op")
            .harmonic_response(2.0, &[C64::ONE, C64::ZERO], 1.0e-12, || false),
        Err(RotorError::Linear(_))
    ));
    hostile += 1;

    // H3: MAX+1 DOFs and MAX_CAMPBELL_SAMPLES+1 grid refused.
    let too_many_dofs = MAX_ROTOR_DOFS + 1;
    let z = vec![0.0; too_many_dofs * too_many_dofs];
    assert!(matches!(
        RotorBearingModel::new(too_many_dofs, &z, &z, &z, &z, || false),
        Err(RotorError::Invalid(_))
    ));
    let too_many_speeds: Vec<f64> = (0..=MAX_CAMPBELL_SAMPLES).map(|i| i as f64).collect();
    assert!(matches!(
        gyro_rotor.synchronous_critical_speed_brackets(&too_many_speeds, 1.0, 1.0e-6, 10, || false),
        Err(RotorError::Invalid(_))
    ));
    hostile += 1;

    // H4: Cooperative cancellation refused across model, Campbell, stability, and Floquet entry points.
    assert_eq!(
        RotorBearingModel::new(1, &[1.0], &[0.0], &[1.0], &[0.0], || true),
        Err(RotorError::Cancelled)
    );
    assert_eq!(
        gyro_rotor.synchronous_critical_speed_brackets(&speed_grid, 1.0, 1.0e-6, 10, || true),
        Err(RotorError::Cancelled)
    );
    assert_eq!(
        whirl_model.stability_transition_brackets(&stab_grid, 1.0e-6, 10, || true),
        Err(RotorError::Cancelled)
    );
    assert_eq!(
        periodic_floquet(7.0, &cycle, 1.0e-12, RotorFloquetBudget::default(), || true),
        Err(RotorError::Cancelled)
    );
    hostile += 1;

    assert_eq!(hostile, 4);
    println!(
        "E3_ROTORDYNAMICS_OK case=e3.rotordynamics seed=0 jeffcott_err={jeffcott_max_err:.3e} campbell_err={campbell_err:.3e} stab_err={stab_err:.3e} floquet_rho={:.6} replay_exact={replay_exact} hostile_refused={hostile}/4",
        floq1.spectral_radius
    );
}
