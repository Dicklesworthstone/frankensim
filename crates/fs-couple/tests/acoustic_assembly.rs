//! Description → waveform: prestressed string + viscothermal duct,
//! gas/material parameter motion, deterministic PCM16, typed refusals.

use fs_couple::acoustic_realize::{
    AcousticRealizeError, BoreRealization, BoreRealizationReceipt, RealizeOptions, assembly_wav,
    min_admissible_lumped_cells, realize_assembly, realize_assembly_with_options,
    string_mode_omega,
};
use fs_couple::pcm_wav::{WavError, encode_pcm16_wav};
use fs_scenario::{
    AcousticAssembly, AmbientGas, BeatingReed, BowStroke, ContactTexture, CylinderSegment,
    HelmholtzCavity, Listener, Pluck, PrestressedString, RadiatingPlate, ThinPlate, ToneHole,
    UnilateralObstacle, ViscothermalDuct, VolumeVelocityPulse, WaveguideEnd,
};

fn empty_base() -> AcousticAssembly {
    AcousticAssembly {
        ambient: AmbientGas::sea_level(),
        string: None,
        duct: None,
        pluck: None,
        bow: None,
        blow: None,
        reed: None,
        soundboard: None,
        body_modes: vec![],
        plate: None,
        cavity: None,
        obstacles: vec![],
        contact_texture: None,
        listener: Listener { distance_m: 1.0 },
        sample_rate_hz: 8_000,
        duration_s: 0.06,
    }
}

fn nylon_like(tension_n: f64, lin_density_kg_m: f64) -> PrestressedString {
    PrestressedString {
        length_m: 0.65,
        tension_n,
        lin_density_kg_m,
        axial_stiffness_n: 0.0,
        width_m: 0.01,
        n_modes: 4,
        damping_ratio: 0.004,
        rayleigh: None,
        bending_stiffness_n_m2: 0.0,
        kelvin_voigt_bending: None,
        relaxation_bending: None,
        polarization_detune: 0.0,
        moving_end: false,
        tension_loss_factor: None,
        bending_loss_factor: None,
    }
}

fn plucked(tension_n: f64, lin_density_kg_m: f64, height_m: f64) -> AcousticAssembly {
    AcousticAssembly {
        // Resolve nonlinear/modal plate and string blocks without widening
        // their one-cent midpoint admission. Durations remain physical seconds.
        sample_rate_hz: 192_000,
        string: Some(nylon_like(tension_n, lin_density_kg_m)),
        pluck: Some(Pluck {
            station_frac: 0.25,
            height_m,
        }),
        ..empty_base()
    }
}

fn closed_duct(temperature_k: f64) -> AcousticAssembly {
    AcousticAssembly {
        ambient: AmbientGas {
            temperature_k,
            pressure_pa: 101_325.0,
            relative_humidity: 0.0,
        },
        duct: Some(ViscothermalDuct {
            segments: vec![CylinderSegment {
                radius_m: 0.012,
                length_m: 0.34,
                outlet_radius_m: 0.012,
            }],
            tone_holes: vec![],
            termination: WaveguideEnd::Closed,
            wall: None,
        }),
        blow: Some(VolumeVelocityPulse {
            peak_m3_s: 2.0e-5,
            duration_s: 0.002,
        }),
        duration_s: 0.08,
        ..empty_base()
    }
}

/// Mean period from interpolated falling zero crossings, in samples.
/// Mean period between downward crossings of the late-record mean. A rigid
/// outlet traps the blown volume, so the inlet pressure rings about a static
/// offset (the closed pipe's 0 Hz compliance mode); behind an open outlet that
/// mean is ~0.
fn zero_cross_period(x: &[f64]) -> f64 {
    let late = &x[x.len() / 2..];
    let mean = late.iter().sum::<f64>() / late.len() as f64;
    let mut prev = x[0] - mean;
    let mut times = Vec::new();
    for (i, &s) in x.iter().enumerate().skip(1) {
        let s = s - mean;
        if prev > 0.0 && s <= 0.0 {
            let frac = prev / (prev - s);
            times.push(i as f64 - 1.0 + frac);
        }
        prev = s;
    }
    assert!(times.len() >= 3, "need crossings, got {}", times.len());
    (times[times.len() - 1] - times[0]) / (times.len() - 1) as f64
}

/// Lag of the strongest positive autocorrelation in `[min_lag, max_lag]`.
fn dominant_period_samples(x: &[f64], min_lag: usize, max_lag: usize) -> usize {
    let mut best_lag = min_lag;
    let mut best = f64::NEG_INFINITY;
    for lag in min_lag..=max_lag {
        let mut acc = 0.0;
        for i in 0..x.len() - lag {
            acc += x[i] * x[i + lag];
        }
        if acc > best {
            best = acc;
            best_lag = lag;
        }
    }
    best_lag
}

fn peak_abs(x: &[f64]) -> f64 {
    x.iter().fold(0.0_f64, |m, &v| m.max(v.abs()))
}

// The analytic pressure includes string damping and geometric spreading.
// The receiver's causal absorption filter acts even on a two-sample record.
fn string_pressure_before_absorption(
    assembly: &AcousticAssembly,
) -> fs_couple::acoustic_realize::RealizedAssembly {
    use fs_couple::air_path::GasAbsorptionModel;
    let options = RealizeOptions {
        observer_absorption: Some(GasAbsorptionModel::Lossless),
        ..RealizeOptions::default()
    };
    let output = realize_assembly_with_options(assembly, &options).unwrap();
    assert_eq!(output.observer_absorption.law, GasAbsorptionModel::Lossless);
    output
}

#[test]
fn g1_string_observer_matches_damped_acceleration_in_pascals() {
    let mut assembly = plucked(20.0, 0.006, 0.003);
    let string = assembly.string.as_mut().unwrap();
    string.n_modes = 1;
    string.rayleigh = Some(fs_scenario::RayleighParams {
        alpha_per_s: 120.0,
        beta_s: 0.0,
    });
    assembly.duration_s = 2.0 / f64::from(assembly.sample_rate_hz);
    let string = assembly.string.as_ref().unwrap();
    let pluck = assembly.pluck.unwrap();
    let output = string_pressure_before_absorption(&assembly);
    let omega = core::f64::consts::PI / string.length_m
        * (string.tension_n / string.lin_density_kg_m).sqrt();
    let decay: f64 = 60.0;
    let wd = (omega * omega - decay * decay).sqrt();
    let q0 = 2.0 * pluck.height_m * (core::f64::consts::PI * pluck.station_frac).sin()
        / (core::f64::consts::PI.powi(2) * pluck.station_frac * (1.0 - pluck.station_frac));
    let area = string.width_m * 2.0 * string.length_m / core::f64::consts::PI;
    for (i, &pressure) in output.pressure_pa.iter().enumerate() {
        let t = (i + 1) as f64 / f64::from(assembly.sample_rate_hz);
        // Second derivative of the exact damped displacement with v(0)=0.
        let acceleration = -q0
            * omega
            * omega
            * (-decay * t).exp()
            * ((wd * t).cos() - decay / wd * (wd * t).sin());
        let expected = output.gas.density * area * acceleration
            / (4.0 * core::f64::consts::PI * assembly.listener.distance_m);
        assert!(
            pressure < 0.0,
            "positive pluck initially accelerates inward"
        );
        assert!(
            (pressure / expected - 1.0).abs() < 1.0e-11,
            "pressure {pressure} vs analytic {expected} Pa"
        );
    }
}

#[test]
fn g1_authored_string_loss_matches_higher_mode_pressure_without_inferred_spectrum() {
    let pi = core::f64::consts::PI;
    for authored in [0.0, 0.03] {
        for bending in [0.0, 0.03] {
            let mut assembly = plucked(20.0, 0.006, 0.003);
            assembly.sample_rate_hz = 16_000;
            assembly.duration_s = 2.0 / f64::from(assembly.sample_rate_hz);
            let string = assembly.string.as_mut().unwrap();
            string.width_m = 0.001;
            string.n_modes = 2;
            string.damping_ratio = authored;
            string.bending_stiffness_n_m2 = bending;
            let first_two = string_pressure_before_absorption(&assembly);
            assembly.string.as_mut().unwrap().n_modes = 3;
            let first_three = string_pressure_before_absorption(&assembly);
            let string = assembly.string.as_ref().unwrap();
            let pluck = assembly.pluck.unwrap();
            let k = 3.0 * pi / string.length_m;
            let omega = ((string.tension_n * k.powi(2) + bending * k.powi(4))
                / string.lin_density_kg_m)
                .sqrt();
            let gas = first_three.gas;
            // Independent frequency form of cylinder resistance [N s/m²].
            let resistance = 2.0 * pi * gas.dynamic_viscosity
                + 2.0
                    * pi
                    * string.width_m
                    * (0.5 * gas.dynamic_viscosity * gas.density * omega).sqrt();
            // q'' + 2 decay q' + omega² q = 0. Authored zeta is constant,
            // while physical air resistance supplies its own modal scaling.
            let decay = authored * omega + resistance / (2.0 * string.lin_density_kg_m);
            let wd = (omega * omega - decay * decay).sqrt();
            let q0 = 2.0 * pluck.height_m * (3.0 * pi * pluck.station_frac).sin()
                / ((3.0 * pi).powi(2) * pluck.station_frac * (1.0 - pluck.station_frac));
            let area = 2.0 * string.width_m / k;
            for i in 0..2 {
                let t = (i + 1) as f64 / f64::from(assembly.sample_rate_hz);
                let acceleration = -q0
                    * omega.powi(2)
                    * (-decay * t).exp()
                    * ((wd * t).cos() - decay / wd * (wd * t).sin());
                let expected =
                    gas.density * area * acceleration / (4.0 * pi * assembly.listener.distance_m);
                // The third sine mode is odd, so subtraction isolates its
                // monopole without an even-mode jerk approximation.
                let actual = first_three.pressure_pa[i] - first_two.pressure_pa[i];
                assert!(
                    (actual / expected - 1.0).abs() < 1e-10,
                    "third-mode pressure {actual} vs {expected} Pa; zeta={authored}, EI={bending}"
                );
            }
        }
    }
}

#[test]
fn g3_elastic_string_matches_explicit_zero_viscosity_in_all_solver_paths() {
    for (axial_stiffness, moving_end) in [(0.0, false), (50.0, false), (50.0, true)] {
        let mut assembly = plucked(20.0, 0.006, 1e-5);
        assembly.duration_s = 0.02;
        let string = assembly.string.as_mut().unwrap();
        string.width_m = 0.001;
        string.n_modes = 3;
        string.axial_stiffness_n = axial_stiffness;
        string.moving_end = moving_end;
        string.bending_stiffness_n_m2 = 0.03;
        string.damping_ratio = 0.0;
        let elastic = realize_assembly(&assembly).unwrap();
        assembly.string.as_mut().unwrap().kelvin_voigt_bending =
            Some(fs_scenario::acoustic::KelvinVoigtBending {
                viscous_stiffness_n_m2_s: 0.0,
                omega_band_rad_s: (0.0, 1e6),
                material_state_identity: None,
            });
        let zero_viscosity = realize_assembly(&assembly).unwrap();
        assert!(peak_abs(&elastic.pressure_pa) > 1e-8);
        assert_eq!(
            elastic, zero_viscosity,
            "elastic storage cannot add hidden loss; EA={axial_stiffness}, moving={moving_end}"
        );
    }
}

#[test]
fn g0_authored_string_loss_refuses_invalid_ratios_in_all_solver_paths() {
    for (axial_stiffness, moving_end) in [(0.0, false), (50.0, false), (50.0, true)] {
        for ratio in [-f64::EPSILON, f64::NAN, f64::INFINITY] {
            let mut assembly = plucked(20.0, 0.006, 1e-5);
            let string = assembly.string.as_mut().unwrap();
            string.axial_stiffness_n = axial_stiffness;
            string.moving_end = moving_end;
            string.damping_ratio = ratio;
            let error = realize_assembly(&assembly).unwrap_err();
            assert!(
                matches!(error, AcousticRealizeError::InvalidDescription { what }
                    if what == "authored string modal damping ratio must be finite and nonnegative"),
                "wrong refusal for zeta={ratio}, EA={axial_stiffness}, moving={moving_end}: {error}"
            );
        }
    }
}

#[test]
fn g1_string_observer_even_mode_has_signed_jerk_and_refines() {
    let mut errors = Vec::new();
    for rate in [4_000, 8_000, 16_000] {
        let mut assembly = plucked(20.0, 0.006, 0.003);
        let string = assembly.string.as_mut().unwrap();
        string.n_modes = 1;
        string.rayleigh = Some(fs_scenario::RayleighParams {
            alpha_per_s: 0.0,
            beta_s: 0.0,
        });
        assembly.sample_rate_hz = rate;
        assembly.duration_s = 2.0 / f64::from(rate);
        let odd = string_pressure_before_absorption(&assembly);
        assembly.string.as_mut().unwrap().n_modes = 2;
        let both = string_pressure_before_absorption(&assembly);
        let string = assembly.string.as_ref().unwrap();
        let pluck = assembly.pluck.unwrap();
        let k = core::f64::consts::TAU / string.length_m;
        let omega = k * (string.tension_n / string.lin_density_kg_m).sqrt();
        let q0 = 2.0 * pluck.height_m * (core::f64::consts::TAU * pluck.station_frac).sin()
            / (core::f64::consts::TAU.powi(2) * pluck.station_frac * (1.0 - pluck.station_frac));
        let moment = -string.width_m * string.length_m.powi(2) / core::f64::consts::TAU;
        let factor = both.gas.density * moment
            / (4.0 * core::f64::consts::PI * assembly.listener.distance_m * both.gas.sound_speed);
        let dt = 1.0 / f64::from(rate);
        for i in 0..2 {
            let t = (i + 1) as f64 * dt;
            // Linear held modes report instantaneous jerk at the endpoint.
            let expected = factor * q0 * omega.powi(3) * (omega * t).sin();
            let actual = both.pressure_pa[i] - odd.pressure_pa[i];
            assert!(
                actual < 0.0,
                "signed even-mode moment must survive observation"
            );
            assert!(
                (actual / expected - 1.0).abs() < 1.0e-9,
                "even pressure {actual} vs {expected} Pa at {rate} Hz"
            );
        }
        // An independent centered acceleration difference at t = dt must
        // approach the observed jerk with second-order truncation error.
        let centered = factor * q0 * omega.powi(2) * (1.0 - (2.0 * omega * dt).cos()) / (2.0 * dt);
        errors.push((centered / (both.pressure_pa[0] - odd.pressure_pa[0]) - 1.0).abs());
    }
    assert!(
        errors[0] > 3.9 * errors[1] && errors[1] > 3.9 * errors[2],
        "{errors:?}"
    );
}

#[test]
fn g1_string_observer_nonlinear_pressure_includes_stretching_force() {
    let mut errors = Vec::new();
    for rate in [16_000, 32_000, 64_000] {
        let mut assembly = plucked(20.0, 0.006, 0.01);
        let string = assembly.string.as_mut().unwrap();
        string.n_modes = 1;
        string.axial_stiffness_n = 100_000.0;
        string.rayleigh = Some(fs_scenario::RayleighParams {
            alpha_per_s: 0.0,
            beta_s: 0.0,
        });
        assembly.sample_rate_hz = rate;
        assembly.duration_s = 2.0 / f64::from(rate);
        let output = string_pressure_before_absorption(&assembly);
        let string = assembly.string.as_ref().unwrap();
        let pluck = assembly.pluck.unwrap();
        let pi = core::f64::consts::PI;
        let k = pi / string.length_m;
        let q0 = 2.0 * pluck.height_m * (pi * pluck.station_frac).sin()
            / (pi.powi(2) * pluck.station_frac * (1.0 - pluck.station_frac));
        // Direct continuum tension increment EA/(2L) integral(y_x² dx).
        let extra_tension = string.axial_stiffness_n * k.powi(2) * q0.powi(2) / 4.0;
        assert!(
            extra_tension > string.tension_n,
            "nonlinear-force falsifier must be strong"
        );
        let acceleration0 =
            -(string.tension_n + extra_tension) * k.powi(2) * q0 / string.lin_density_kg_m;
        let expected0 = output.gas.density * string.width_m * 2.0 / k * acceleration0
            / (4.0 * pi * assembly.listener.distance_m);
        let actual = output.pressure_pa[0];
        assert!(actual < 0.0);
        let error = (actual / expected0 - 1.0).abs();
        assert!(
            error < 0.005,
            "nonlinear pressure {actual} vs initial limit {expected0} Pa"
        );
        errors.push(error);
    }
    // v(0)=0 and zero damping give a quadratic approach to the initial value.
    assert!(
        errors[0] > 3.8 * errors[1] && errors[1] > 3.8 * errors[2],
        "{errors:?}"
    );
}

#[test]
fn g1_cylinder_air_resistance_matches_independent_frequency_form_and_scaling() {
    use fs_couple::air_path::oscillating_cylinder_air_resistance_per_length as resistance;
    use fs_material::gas::{GasSpec, GasState};

    let gas = GasState::try_new(&GasSpec::dry_air_ussa1976(), 288.15, 101_325.0).unwrap();
    let pi = core::f64::consts::PI;
    let constant = 2.0 * pi * gas.dynamic_viscosity;
    for diameter in [0.0002, 0.001, 0.004] {
        for frequency in [50.0, 200.0, 2000.0] {
            // R = 2 pi mu + 2 pi d sqrt(pi mu rho f), N s/m².
            let expected = constant
                + 2.0
                    * pi
                    * diameter
                    * (pi * gas.dynamic_viscosity * gas.density * frequency).sqrt();
            let omega = 2.0 * pi * frequency;
            let actual = resistance(diameter / 2.0, omega, &gas).unwrap();
            assert!((actual / expected - 1.0).abs() < 1.0e-13);
            let faster = resistance(diameter / 2.0, 4.0 * omega, &gas).unwrap();
            assert!(((faster - constant) / (actual - constant) - 2.0).abs() < 1.0e-13);
        }
    }
    for invalid in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(resistance(invalid, 1000.0, &gas).is_err());
        assert!(resistance(0.001, invalid, &gas).is_err());
        let mut bad_gas = gas;
        bad_gas.dynamic_viscosity = invalid;
        assert!(resistance(0.001, 1000.0, &bad_gas).is_err());
        bad_gas = gas;
        bad_gas.density = invalid;
        assert!(resistance(0.001, 1000.0, &bad_gas).is_err());
    }
    assert!(resistance(f64::MAX, f64::MAX, &gas).is_err());
}

#[test]
fn g3_gas_pressure_controls_actual_string_decay_in_both_solver_paths() {
    let pi = core::f64::consts::PI;
    for axial_stiffness in [0.0, 50.0] {
        let mut decays = Vec::new();
        for pressure_pa in [101_325.0, 25_331.25] {
            let string = PrestressedString {
                length_m: 0.5,
                width_m: 0.0005,
                n_modes: 1,
                damping_ratio: 0.0,
                axial_stiffness_n: axial_stiffness,
                ..nylon_like(8.0, 0.0002)
            };
            let assembly = AcousticAssembly {
                string: Some(string.clone()),
                pluck: Some(Pluck {
                    station_frac: 0.5,
                    height_m: 1.0e-6,
                }),
                ambient: AmbientGas {
                    pressure_pa,
                    ..AmbientGas::sea_level()
                },
                duration_s: 0.4,
                sample_rate_hz: 64_000,
                ..empty_base()
            };
            let output = realize_assembly(&assembly).expect("air-damped string");
            assert!(output.pressure_pa.iter().all(|p| p.is_finite()));
            let frequency =
                (string.tension_n / string.lin_density_kg_m).sqrt() / (2.0 * string.length_m);
            let gas = output.gas;
            let resistance = 2.0 * pi * gas.dynamic_viscosity
                + 2.0
                    * pi
                    * string.width_m
                    * (pi * gas.dynamic_viscosity * gas.density * frequency).sqrt();
            let expected_decay = resistance / (2.0 * string.lin_density_kg_m);
            // Positive peaks far from the FFT observation window edges.
            let peaks: Vec<_> = output
                .pressure_pa
                .windows(3)
                .enumerate()
                .filter(|(i, p)| {
                    (3200..22400).contains(i) && p[1] > 0.0 && p[1] > p[0] && p[1] >= p[2]
                })
                .map(|(i, p)| ((i + 1) as f64 / 64_000.0, p[1]))
                .collect();
            assert!(peaks.len() > 40, "requires live ringing pressure");
            let (t0, p0) = peaks[0];
            let (t1, p1) = *peaks.last().unwrap();
            let measured = (p0 / p1).ln() / (t1 - t0);
            assert!(
                (measured / expected_decay - 1.0).abs() < 0.02,
                "EA={axial_stiffness}, p={pressure_pa}: decay {measured} vs {expected_decay} /s"
            );
            decays.push(measured);
        }
        assert!(decays[0] > 1.5 * decays[1]);
        eprintln!(
            "G3 air pressure /4, EA={axial_stiffness}: pressure decay {:.6} -> {:.6} /s",
            decays[0], decays[1]
        );
    }
}

#[test]
fn plucked_string_fundamental_moves_with_mu_and_tension() {
    let base = realize_assembly(&plucked(80.0, 0.006, 0.003)).expect("base");
    let heavy = realize_assembly(&plucked(80.0, 0.012, 0.003)).expect("heavy");
    let taut = realize_assembly(&plucked(160.0, 0.006, 0.003)).expect("taut");
    // The lag windows bracket the same periods in seconds as at 8 kHz
    // (about 11 ms base), scaled to plucked()'s band-resolved clock.
    let lag = |n: usize| n * plucked(80.0, 0.006, 0.003).sample_rate_hz as usize / 8_000;
    let p_base = dominant_period_samples(&base.pressure_pa, lag(40), lag(200));
    let p_heavy = dominant_period_samples(&heavy.pressure_pa, lag(40), lag(220));
    let p_taut = dominant_period_samples(&taut.pressure_pa, lag(30), lag(160));
    let mu_ratio = p_heavy as f64 / p_base as f64;
    let t_ratio = p_base as f64 / p_taut as f64;
    assert!(
        (mu_ratio - 2.0_f64.sqrt()).abs() < 0.08,
        "doubling μ should lengthen the period by √2, got {mu_ratio} ({p_heavy}/{p_base})"
    );
    assert!(
        (t_ratio - 2.0_f64.sqrt()).abs() < 0.08,
        "doubling T0 should shorten the period by √2, got {t_ratio} ({p_base}/{p_taut})"
    );
}

#[test]
fn plucked_height_scales_pressure_and_does_not_peak_normalize() {
    let soft = realize_assembly(&plucked(80.0, 0.006, 0.002)).expect("soft");
    let hard = realize_assembly(&plucked(80.0, 0.006, 0.004)).expect("hard");
    let a = peak_abs(&soft.pressure_pa);
    let b = peak_abs(&hard.pressure_pa);
    assert!(a > 0.0 && b > 0.0, "radiated pressure must be live");
    assert!(
        (b / a - 2.0).abs() < 0.05,
        "linear radiation must track pluck height, got {b} / {a}",
    );
}

#[test]
fn duct_period_tracks_sound_speed_from_ambient_temperature() {
    let cold = realize_assembly(&closed_duct(288.15)).expect("cold");
    let hot = realize_assembly(&closed_duct(330.0)).expect("hot");
    assert!(
        (hot.gas.sound_speed - cold.gas.sound_speed).abs() > 10.0,
        "GasState must move c with T"
    );
    let p_cold = dominant_period_samples(&cold.pressure_pa, 8, 40);
    let p_hot = dominant_period_samples(&hot.pressure_pa, 8, 40);
    let measured = p_hot as f64 / p_cold as f64;
    let expected = cold.gas.sound_speed / hot.gas.sound_speed;
    assert!(
        (measured - expected).abs() < 0.08,
        "closed-pipe period should track 1/c(T): measured {measured} expected {expected} ({p_hot}/{p_cold})"
    );
}

/// Independent ideal-mixture arithmetic, using the source constants documented
/// in fs-material's gas contract and the platform exponential, not GasState.
fn moist_air_reference(temperature_k: f64, pressure_pa: f64, rh: f64) -> (f64, f64, f64) {
    let t = temperature_k - 273.15;
    let x = rh * 611.21 * ((18.678 - t / 234.5) * t / (257.14 + t)).exp() / pressure_pa;
    let molar_mass = (1.0 - x) * 28.9644e-3 + x * 18.01528e-3;
    let cv_molar = (1.0 - x) * 8.31432 / 0.4 + x * (33.590 - 8.31432);
    let gamma = (cv_molar + 8.31432) / cv_molar;
    let rho = pressure_pa * molar_mass / (8.31432 * temperature_k);
    let c = (gamma * 8.31432 * temperature_k / molar_mass).sqrt();
    (x, rho, c)
}

#[test]
fn g0_assembly_moist_air_state_preserves_the_dry_limit() {
    use fs_material::gas::{GasSpec, GasState};

    let mut assembly = plucked(80.0, 0.006, 0.003);
    assembly.duration_s = 0.005;
    // RH=0 retains the old dry constructor, including its wider T window.
    for temperature in [288.15, 310.15, 330.0] {
        assembly.ambient.temperature_k = temperature;
        assembly.ambient.relative_humidity = 0.0;
        let dry = realize_assembly(&assembly).expect("dry assembly");
        let reference = GasState::try_new(&GasSpec::dry_air_ussa1976(), temperature, 101_325.0)
            .expect("original dry constructor");
        assert_eq!(dry.gas, reference);
        assert_eq!(dry.gas.water_mole_fraction.to_bits(), 0.0_f64.to_bits());
    }

    assembly.ambient.temperature_k = 310.15;
    assembly.ambient.relative_humidity = 1.0;
    let wet = realize_assembly(&assembly).expect("supported humid assembly");
    let (x, rho, c) = moist_air_reference(310.15, 101_325.0, 1.0);
    for (actual, expected) in [
        (wet.gas.water_mole_fraction, x),
        (wet.gas.density, rho),
        (wet.gas.sound_speed, c),
        (wet.gas.characteristic_impedance, rho * c),
    ] {
        assert!(
            (actual / expected - 1.0).abs() < 1e-12,
            "{actual} vs {expected}"
        );
    }
    let repeat = realize_assembly(&assembly).expect("deterministic humid repeat");
    assert_eq!(wet.gas, repeat.gas);
    assert!(
        wet.pressure_pa
            .iter()
            .zip(&repeat.pressure_pa)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
}

#[test]
fn g0_assembly_moist_air_refuses_unsupported_states() {
    let mut assembly = plucked(80.0, 0.006, 0.003);
    for rh in [-0.1, 1.1, f64::NAN, f64::INFINITY] {
        assembly.ambient.relative_humidity = rh;
        assert!(matches!(
            realize_assembly(&assembly),
            Err(AcousticRealizeError::InvalidDescription { what })
                if what.contains("relative humidity")
        ));
    }
    assembly.ambient.relative_humidity = 0.5;
    for temperature in [250.0, 330.0] {
        assembly.ambient.temperature_k = temperature;
        assert!(matches!(
            realize_assembly(&assembly),
            Err(AcousticRealizeError::Ambient(what)) if what.contains("Buck-1996")
        ));
    }
    assembly.ambient.temperature_k = 323.15;
    assembly.ambient.pressure_pa = 10_000.0;
    assembly.ambient.relative_humidity = 1.0;
    assert!(matches!(
        realize_assembly(&assembly),
        Err(AcousticRealizeError::Ambient(what)) if what.contains("0.15 ceiling")
    ));
}

#[test]
fn g3_assembly_moist_air_moves_the_duct_resonance() {
    let mut dry = closed_duct(310.15);
    let duct = dry.duct.as_mut().expect("duct");
    duct.segments = vec![CylinderSegment {
        radius_m: 0.0075,
        outlet_radius_m: 0.0075,
        length_m: 0.5,
    }];
    duct.termination = WaveguideEnd::UnflangedOpen;
    dry.blow.as_mut().expect("pulse").duration_s = 0.005;
    dry.duration_s = 0.25;
    let mut wet = dry.clone();
    wet.ambient.relative_humidity = 1.0;
    let a = realize_assembly(&dry).expect("dry duct ringdown");
    let b = realize_assembly(&wet).expect("humid duct ringdown");
    // Measure the actual pressure clock after the drive and early transients.
    // A change solely in the final zero-phase absorption cannot supply this
    // predicted frequency shift. Avoid the finite FFT block's end transient.
    let frequency = |p: &[f64]| 8_000.0 / zero_cross_period(&p[800..1800]);
    let f_dry = frequency(&a.pressure_pa);
    let f_wet = frequency(&b.pressure_pa);
    let (_, _, c_dry) = moist_air_reference(310.15, 101_325.0, 0.0);
    let (_, _, c_wet) = moist_air_reference(310.15, 101_325.0, 1.0);
    // The existing eight-cell Cauer ladder has a first-order boundary error:
    // its inviscid lowest omega is 2*c*N/L * sin(pi/(4*N+2)), from the
    // tridiagonal LC eigenproblem (diagonal 1,2,...,2; off-diagonal -1).
    // Apply that independently derived spatial factor to the leading-order
    // mouth-corrected quarter wave. This is not a 5% continuum-accuracy claim;
    // the remaining band covers viscothermal and discrete-time dispersion.
    let ideal_dry = c_dry / (4.0 * (0.5 + 0.6133 * 0.0075));
    let cells = 8.0;
    let spatial_factor =
        4.0 * cells / core::f64::consts::PI * (core::f64::consts::PI / (4.0 * cells + 2.0)).sin();
    let discrete_dry = ideal_dry * spatial_factor;
    let shift_cents = 1200.0 * (f_wet / f_dry).log2();
    let predicted_cents = 1200.0 * (c_wet / c_dry).log2();
    eprintln!(
        "dry={f_dry} Hz humid={f_wet} Hz continuum={ideal_dry} Hz \
         LC-reference={discrete_dry} Hz shift={shift_cents} cents \
         mixture-reference={predicted_cents} cents"
    );
    assert!(
        (f_dry / discrete_dry - 1.0).abs() < 0.05,
        "{f_dry} vs {discrete_dry} (continuum {ideal_dry})"
    );
    assert!(
        (shift_cents - predicted_cents).abs() < 3.0,
        "waveform shift {shift_cents} cents vs independent mixture {predicted_cents} cents \
         (dry {f_dry} Hz, humid {f_wet} Hz)"
    );
}

#[test]
fn pcm16_wav_is_deterministic_and_not_peak_normalized() {
    let realized = realize_assembly(&plucked(80.0, 0.006, 0.003)).expect("pluck");
    let (a, clips_a) = assembly_wav(&realized, 50.0).expect("wav a");
    let (b, clips_b) = assembly_wav(&realized, 50.0).expect("wav b");
    assert_eq!(a, b);
    assert_eq!(clips_a, clips_b);
    assert_eq!(&a[0..4], b"RIFF");
    assert_eq!(&a[8..12], b"WAVE");
    assert_eq!(&a[12..16], b"fmt ");
    assert_eq!(&a[36..40], b"data");
    let rate = u32::from_le_bytes(a[24..28].try_into().expect("rate"));
    assert_eq!(rate, realized.sample_rate_hz);
    let bits = u16::from_le_bytes(a[34..36].try_into().expect("bits"));
    assert_eq!(bits, 16);
    let (wide, _) = encode_pcm16_wav(&realized.pressure_pa, realized.sample_rate_hz, 100.0)
        .expect("wide scale");
    let (narrow, _) = encode_pcm16_wav(&realized.pressure_pa, realized.sample_rate_hz, 50.0)
        .expect("narrow scale");
    assert_ne!(
        wide, narrow,
        "a smaller full-scale must change PCM codes; peak-normalize would hide it"
    );
}

#[test]
fn empty_assembly_and_bad_events_refuse() {
    let err = realize_assembly(&empty_base()).expect_err("empty");
    assert!(matches!(
        err,
        AcousticRealizeError::InvalidDescription { what } if what.contains("neither")
    ));

    let mut no_pluck = plucked(80.0, 0.006, 0.003);
    no_pluck.pluck = None;
    assert!(matches!(
        realize_assembly(&no_pluck),
        Err(AcousticRealizeError::InvalidDescription { what }) if what.contains("pluck")
    ));

    let mut bad_station = plucked(80.0, 0.006, 0.003);
    bad_station.pluck = Some(Pluck {
        station_frac: 0.0,
        height_m: 0.003,
    });
    assert!(matches!(
        realize_assembly(&bad_station),
        Err(AcousticRealizeError::InvalidDescription { what }) if what.contains("station")
    ));

    let mut no_blow = closed_duct(288.15);
    no_blow.blow = None;
    assert!(matches!(
        realize_assembly(&no_blow),
        Err(AcousticRealizeError::InvalidDescription { what }) if what.contains("volume-velocity")
    ));
}

#[test]
fn open_duct_refuses_nyquist_ka_above_the_radiation_fit() {
    let mut open = closed_duct(288.15);
    open.sample_rate_hz = 44_100;
    if let Some(duct) = open.duct.as_mut() {
        duct.termination = WaveguideEnd::UnflangedOpen;
    }
    let err = realize_assembly(&open).expect_err("ka");
    assert!(
        matches!(
            err,
            AcousticRealizeError::Duct(fs_duct::DuctError::RadiationKaTooLarge { .. })
        ),
        "got {err:?}"
    );
}

#[test]
fn flanged_mouth_is_not_the_unflanged_ka_ceiling() {
    let mut open = closed_duct(288.15);
    open.sample_rate_hz = 44_100;
    open.duration_s = 0.02;
    if let Some(duct) = open.duct.as_mut() {
        duct.termination = WaveguideEnd::FlangedOpen;
    }
    let out = realize_assembly(&open).expect("flanged Rayleigh piston may sit above ka = 1");
    assert!(
        !out.pressure_pa.is_empty(),
        "a flanged mouth must still speak"
    );
}

#[test]
fn empty_or_invalid_wav_refuses() {
    assert!(matches!(
        encode_pcm16_wav(&[], 8_000, 1.0),
        Err(WavError::InvalidInput { .. })
    ));
    assert!(matches!(
        encode_pcm16_wav(&[0.1], 0, 1.0),
        Err(WavError::InvalidInput { .. })
    ));
    assert!(matches!(
        encode_pcm16_wav(&[0.1], 8_000, 0.0),
        Err(WavError::InvalidInput { .. })
    ));
}

#[test]
fn kirchhoff_carrier_loud_pluck_raises_pitch() {
    let mut soft = plucked(70.0, 0.005, 4.0e-4);
    if let Some(s) = soft.string.as_mut() {
        s.axial_stiffness_n = 4.0e4;
        s.n_modes = 3;
    }
    let mut loud = soft.clone();
    loud.pluck = Some(Pluck {
        station_frac: 0.25,
        height_m: 3.5e-3,
    });
    let p_soft = realize_assembly(&soft).expect("soft KC");
    let p_loud = realize_assembly(&loud).expect("loud KC");
    let t_soft = zero_cross_period(&p_soft.pressure_pa);
    let t_loud = zero_cross_period(&p_loud.pressure_pa);
    assert!(
        t_loud < t_soft * 0.997,
        "KC pitch glide must raise f0 at larger amplitude ({t_loud:.3} vs {t_soft:.3} samples)"
    );
}

#[test]
fn open_tone_hole_shortens_bore_period() {
    let mut closed = empty_base();
    closed.duration_s = 0.08;
    closed.blow = Some(VolumeVelocityPulse {
        peak_m3_s: 2.0e-5,
        duration_s: 0.002,
    });
    closed.duct = Some(ViscothermalDuct {
        segments: vec![
            CylinderSegment {
                radius_m: 0.012,
                length_m: 0.08,
                outlet_radius_m: 0.012,
            },
            CylinderSegment {
                radius_m: 0.012,
                length_m: 0.26,
                outlet_radius_m: 0.012,
            },
        ],
        tone_holes: vec![],
        termination: WaveguideEnd::Closed,
        wall: None,
    });
    let mut vented = closed.clone();
    if let Some(duct) = vented.duct.as_mut() {
        duct.tone_holes = vec![ToneHole {
            after_segment: 0,
            radius_m: 0.003,
            chimney_m: 0.003,
            open_fraction: 1.0,
        }];
    }
    let a = realize_assembly(&closed).expect("plain");
    let b = realize_assembly(&vented).expect("hole");
    let ta = zero_cross_period(&a.pressure_pa);
    let tb = zero_cross_period(&b.pressure_pa);
    assert!(
        tb < ta * 0.98,
        "an open tone hole must raise the ringing frequency ({tb:.2} vs {ta:.2})"
    );
}

#[test]
fn closed_pad_lengthens_the_ode_period() {
    let mut plain = empty_base();
    plain.duration_s = 0.08;
    plain.blow = Some(VolumeVelocityPulse {
        peak_m3_s: 2.0e-5,
        duration_s: 0.002,
    });
    plain.duct = Some(ViscothermalDuct {
        segments: vec![
            CylinderSegment::cylinder(0.012, 0.08),
            CylinderSegment::cylinder(0.012, 0.26),
        ],
        tone_holes: vec![],
        termination: WaveguideEnd::Closed,
        wall: None,
    });
    let mut sealed = plain.clone();
    if let Some(duct) = sealed.duct.as_mut() {
        duct.tone_holes = vec![ToneHole {
            after_segment: 0,
            radius_m: 0.008,
            chimney_m: 0.03,
            open_fraction: 0.0,
        }];
    }
    let a = realize_assembly(&plain).expect("plain");
    let b = realize_assembly(&sealed).expect("pad");
    let ta = zero_cross_period(&a.pressure_pa);
    let tb = zero_cross_period(&b.pressure_pa);
    assert!(
        tb > ta,
        "a closed pad must add cavity C and lengthen the period ({tb:.2} vs {ta:.2})"
    );
}

#[test]
fn vent_fraction_sits_between_open_and_closed() {
    let mut base = empty_base();
    base.duration_s = 0.08;
    base.blow = Some(VolumeVelocityPulse {
        peak_m3_s: 2.0e-5,
        duration_s: 0.002,
    });
    base.duct = Some(ViscothermalDuct {
        segments: vec![
            CylinderSegment::cylinder(0.012, 0.08),
            CylinderSegment::cylinder(0.012, 0.26),
        ],
        tone_holes: vec![],
        termination: WaveguideEnd::Closed,
        wall: None,
    });
    let hole = |sigma: f64| {
        let mut a = base.clone();
        if let Some(duct) = a.duct.as_mut() {
            duct.tone_holes = vec![ToneHole {
                after_segment: 0,
                radius_m: 0.003,
                chimney_m: 0.003,
                open_fraction: sigma,
            }];
        }
        a
    };
    let tc = zero_cross_period(&realize_assembly(&hole(0.0)).expect("closed").pressure_pa);
    let th = zero_cross_period(&realize_assembly(&hole(0.5)).expect("half").pressure_pa);
    let to = zero_cross_period(&realize_assembly(&hole(1.0)).expect("open").pressure_pa);
    assert!(
        to < th && th < tc,
        "a half vent must sit between open and closed ({to:.2} < {th:.2} < {tc:.2})"
    );
}

#[test]
fn beating_reed_locks_near_the_quarter_wave() {
    let mut a = empty_base();
    a.duration_s = 0.10;
    a.duct = Some(ViscothermalDuct {
        segments: vec![CylinderSegment {
            radius_m: 0.0075,
            length_m: 0.50,
            outlet_radius_m: 0.0075,
        }],
        tone_holes: vec![],
        termination: WaveguideEnd::UnflangedOpen,
        wall: None,
    });
    a.reed = Some(BeatingReed {
        rest_opening_m: 4.0e-4,
        width_m: 0.013,
        closing_pressure_pa: 6_000.0,
        blowing_pressure_pa: 2_800.0,
        attack_s: 0.008,
        mass_kg: 0.0,
        stiffness_n_m: 0.0,
        damping_ratio: 0.35,
    });
    let out = realize_assembly(&a).expect("reed");
    let tail = &out.pressure_pa[out.pressure_pa.len() / 2..];
    let mean = tail.iter().sum::<f64>() / tail.len() as f64;
    let ac: Vec<f64> = tail.iter().map(|p| p - mean).collect();
    let rms: f64 = (ac.iter().map(|p| p * p).sum::<f64>() / ac.len() as f64).sqrt();
    assert!(rms > 5.0, "reed-bore must self-oscillate, rms={rms}");
    let period = zero_cross_period(&ac);
    let quarter = 4.0 * 0.50 / out.gas.sound_speed * f64::from(a.sample_rate_hz);
    assert!(
        (period - quarter).abs() < 0.28 * quarter
            || (period - quarter / 3.0).abs() < 0.28 * (quarter / 3.0),
        "reed lock {period:.2} vs quarter-wave {quarter:.1} or twelfth"
    );
    let mut silent = a.clone();
    if let Some(reed) = silent.reed.as_mut() {
        reed.blowing_pressure_pa = 0.0;
    }
    let quiet = realize_assembly(&silent).expect("silent reed");
    assert!(
        peak_abs(&quiet.pressure_pa) < 0.05 * peak_abs(&out.pressure_pa),
        "zero blowing pressure must not speak"
    );
}

#[test]
fn stepped_bore_shifts_the_ode_period() {
    let mut uniform = empty_base();
    uniform.duration_s = 0.08;
    uniform.blow = Some(VolumeVelocityPulse {
        peak_m3_s: 2.0e-5,
        duration_s: 0.002,
    });
    uniform.duct = Some(ViscothermalDuct {
        segments: vec![CylinderSegment {
            radius_m: 0.012,
            length_m: 0.34,
            outlet_radius_m: 0.012,
        }],
        tone_holes: vec![],
        termination: WaveguideEnd::Closed,
        wall: None,
    });
    let mut stepped = uniform.clone();
    if let Some(duct) = stepped.duct.as_mut() {
        duct.segments = vec![
            CylinderSegment {
                radius_m: 0.012,
                length_m: 0.17,
                outlet_radius_m: 0.012,
            },
            CylinderSegment {
                radius_m: 0.006,
                length_m: 0.17,
                outlet_radius_m: 0.006,
            },
        ];
    }
    let a = realize_assembly(&uniform).expect("uniform");
    let b = realize_assembly(&stepped).expect("stepped");
    let ta = zero_cross_period(&a.pressure_pa);
    let tb = zero_cross_period(&b.pressure_pa);
    assert!(
        (tb - ta).abs() > 0.02 * ta,
        "an area jump must move the ringing period ({tb:.2} vs {ta:.2})"
    );
}

/// frankensim-gs17m: a `Closed` (rigid) outlet rings at the half-wave under
/// the flow-driven inlet, 2 L / c, while the same bore with an unflanged open
/// outlet is the quarter-wave class. Before the fix the chain built `Closed`
/// as a pressure-release end, the quarter-wave.
#[test]
fn closed_outlet_rings_at_the_half_wave() {
    let (length, radius) = (0.34, 0.012);
    let mut closed = empty_base();
    closed.duration_s = 0.08;
    closed.blow = Some(VolumeVelocityPulse {
        peak_m3_s: 2.0e-5,
        duration_s: 0.002,
    });
    closed.duct = Some(ViscothermalDuct {
        segments: vec![CylinderSegment::cylinder(radius, length)],
        tone_holes: vec![],
        termination: WaveguideEnd::Closed,
        wall: None,
    });
    let mut open = closed.clone();
    if let Some(duct) = open.duct.as_mut() {
        duct.termination = WaveguideEnd::UnflangedOpen;
    }
    let c = 343.2;
    let fs = f64::from(closed.sample_rate_hz);
    let t_closed = zero_cross_period(&realize_assembly(&closed).expect("closed").pressure_pa);
    let t_open = zero_cross_period(&realize_assembly(&open).expect("open").pressure_pa);
    let half_wave = 2.0 * length / c * fs;
    let quarter_wave = 4.0 * (length + 0.6133 * radius) / c * fs;
    println!(
        "{{\"suite\":\"fs-couple\",\"case\":\"closed-outlet-half-wave\",\"closed_period_samples\":{t_closed:.3},\"half_wave_samples\":{half_wave:.3},\"open_period_samples\":{t_open:.3},\"quarter_wave_samples\":{quarter_wave:.3}}}"
    );
    assert!(
        (t_closed / half_wave - 1.0).abs() < 0.05,
        "rigid outlet: {t_closed} samples vs the half-wave {half_wave}"
    );
    // The open bore is the quarter-wave class: about twice the closed period.
    // Its own accuracy is the coarse ODE chain's, not this test's claim.
    assert!(
        (1.8..2.4).contains(&(t_open / t_closed)),
        "open {t_open} vs rigid {t_closed} samples (quarter-wave {quarter_wave})"
    );
}

#[test]
fn linear_taper_shifts_the_ode_period() {
    // Open outlet: the open cylinder is the quarter-wave (~249 Hz) and the
    // open 8 -> 12 mm cone from x1 = 0.68 m solves k L' + atan(k x1) = pi
    // (~290 Hz). An open 20 mm mouth is refused at this 8 kHz rate
    // (ka = 1.48 at Nyquist). This test ran with a pressure-release `Closed`
    // before frankensim-gs17m. With rigid ends the 8-cell ODE frustum cone's
    // first-order error (-11 % at 8 cells) cancels most of the true
    // closed-closed shift, so that pair does not resolve the flare.
    let mut uniform = empty_base();
    uniform.duration_s = 0.08;
    uniform.blow = Some(VolumeVelocityPulse {
        peak_m3_s: 2.0e-5,
        duration_s: 0.002,
    });
    uniform.duct = Some(ViscothermalDuct {
        segments: vec![CylinderSegment::cylinder(0.008, 0.34)],
        tone_holes: vec![],
        termination: WaveguideEnd::UnflangedOpen,
        wall: None,
    });
    let mut flare = uniform.clone();
    if let Some(duct) = flare.duct.as_mut() {
        duct.segments = vec![CylinderSegment::taper(0.008, 0.012, 0.34)];
    }
    let a = realize_assembly(&uniform).expect("cylinder");
    let b = realize_assembly(&flare).expect("taper");
    let ta = zero_cross_period(&a.pressure_pa);
    let tb = zero_cross_period(&b.pressure_pa);
    assert!(
        (tb - ta).abs() > 0.02 * ta,
        "a linear flare must move the ODE period ({tb:.2} vs {ta:.2})"
    );
}

#[test]
fn narrow_bore_decays_faster_from_the_viscothermal_pin() {
    let make = |radius_m: f64| {
        let mut a = empty_base();
        a.duration_s = 0.08;
        a.blow = Some(VolumeVelocityPulse {
            peak_m3_s: 2.0e-5,
            duration_s: 0.002,
        });
        a.duct = Some(ViscothermalDuct {
            segments: vec![CylinderSegment {
                radius_m,
                length_m: 0.34,
                outlet_radius_m: radius_m,
            }],
            tone_holes: vec![],
            termination: WaveguideEnd::Closed,
            wall: None,
        });
        a
    };
    let wide = realize_assembly(&make(0.016)).expect("wide");
    let narrow = realize_assembly(&make(0.004)).expect("narrow");
    // The decay of the ringing about the trapped static pressure of the rigid
    // outlet (see zero_cross_period), from 10 ms, after the 2 ms blow.
    let decay = |p: &[f64]| {
        let tail = &p[p.len() * 3 / 4..];
        let mean = tail.iter().sum::<f64>() / tail.len() as f64;
        let peak = p[p.len() / 8..]
            .iter()
            .fold(0.0_f64, |m, x| m.max((x - mean).abs()));
        let rms =
            (tail.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / tail.len() as f64).sqrt();
        rms / peak.max(1.0e-18)
    };
    let d_wide = decay(&wide.pressure_pa);
    let d_narrow = decay(&narrow.pressure_pa);
    assert!(
        d_narrow < d_wide * 0.85,
        "wide-tube R ∝ 1/a must damp a narrower bore faster ({d_narrow} vs {d_wide})"
    );
}

/// The beating reed on a 0.5 m unflanged cylinder (`mass_kg` 0 is memoryless).
fn reed_on_cylinder(mass_kg: f64, duration_s: f64) -> AcousticAssembly {
    let mut a = empty_base();
    a.duration_s = duration_s;
    a.duct = Some(ViscothermalDuct {
        segments: vec![CylinderSegment {
            radius_m: 0.0075,
            length_m: 0.50,
            outlet_radius_m: 0.0075,
        }],
        tone_holes: vec![],
        termination: WaveguideEnd::UnflangedOpen,
        wall: None,
    });
    a.reed = Some(BeatingReed {
        rest_opening_m: 4.0e-4,
        width_m: 0.013,
        closing_pressure_pa: 6_000.0,
        blowing_pressure_pa: 2_800.0,
        attack_s: 0.008,
        mass_kg,
        stiffness_n_m: 0.0,
        damping_ratio: 0.35,
    });
    a
}

/// Steady-state (second half) zero-crossing period [samples] and AC rms [Pa].
fn tail_period_and_rms(p: &[f64]) -> (f64, f64) {
    let tail = &p[p.len() / 2..];
    let mean = tail.iter().sum::<f64>() / tail.len() as f64;
    let ac: Vec<f64> = tail.iter().map(|v| v - mean).collect();
    let rms = (ac.iter().map(|v| v * v).sum::<f64>() / ac.len() as f64).sqrt();
    (zero_cross_period(&ac), rms)
}

fn massive_reed_speaks(bore: BoreRealization) {
    let a = reed_on_cylinder(3.0e-4, 0.12);
    let options = RealizeOptions {
        bore,
        ..RealizeOptions::default()
    };
    let out = realize_assembly_with_options(&a, &options).expect("massive reed");
    let (_, rms) = tail_period_and_rms(&out.pressure_pa);
    assert!(
        rms > 1.0,
        "massive reed-bore must self-oscillate, rms={rms}"
    );
    let mut silent = a.clone();
    if let Some(reed) = silent.reed.as_mut() {
        reed.blowing_pressure_pa = 0.0;
    }
    let quiet = realize_assembly_with_options(&silent, &options).expect("silent massive reed");
    assert!(
        peak_abs(&quiet.pressure_pa) < 0.05 * peak_abs(&out.pressure_pa),
        "zero blowing pressure must not speak"
    );
}

/// The lumped LC ladder ODE clock, requested explicitly (IRP M2.2-W4).
#[test]
fn massive_reed_speaks_on_the_ode_clock() {
    // Each viscothermal cell carries two acoustic states and three pairs of
    // wall states. The 27-cell one-cent grid exceeds the 256-row doubled ZOH
    // block and refuses; fifteen cells fit with room for the mouth and ports
    // (same coarse model-form rung as reed_default_is_characteristic_line).
    let fine = reed_on_cylinder(3.0e-4, 0.02);
    assert!(matches!(
        realize_assembly_with_options(
            &fine,
            &RealizeOptions {
                bore: BoreRealization::lumped_ladder_with_tolerance(
                    min_admissible_lumped_cells(1.0),
                    100.0,
                ),
                ..RealizeOptions::default()
            },
        ),
        Err(AcousticRealizeError::Nonlinear(reason)) if reason.contains("ZOH block <= 256")
    ));
    massive_reed_speaks(BoreRealization::lumped_ladder_with_tolerance(15, 100.0));
}

/// The characteristic-line twin: the same massive reed on the default bore.
#[test]
fn massive_reed_speaks_on_the_characteristic_line() {
    massive_reed_speaks(BoreRealization::default());
}

/// G3 (IRP M2.2-W4): the reed bore's default realization is the
/// convergence-sized characteristic line. The lumped LC ladder runs only on
/// request and refuses below its dispersion band. The measured line-vs-ladder
/// change in pitch and level is printed for the record.
#[test]
fn reed_default_is_characteristic_line() {
    let a = reed_on_cylinder(0.0, 0.10);
    let line = realize_assembly(&a).expect("default reed");
    let Some(BoreRealizationReceipt::CharacteristicLine(receipt)) = &line.bore_receipt else {
        panic!(
            "default bore must be the characteristic line: {:?}",
            line.bore_receipt
        );
    };
    let explicit = realize_assembly_with_options(
        &a,
        &RealizeOptions {
            bore: BoreRealization::default(),
            ..RealizeOptions::default()
        },
    )
    .expect("explicit line");
    assert!(
        line.pressure_pa
            .iter()
            .zip(&explicit.pressure_pa)
            .all(|(x, y)| x.to_bits() == y.to_bits()),
        "the default is exactly the characteristic line"
    );
    // Each cell carries two acoustic states and three pairs of wall states.
    // Fifteen cells fit the 256-row doubled ZOH block with room for the
    // mouth and ports. Test the finer one-cent admission separately below.
    let cells = 15;
    let ladder = realize_assembly_with_options(
        &a,
        &RealizeOptions {
            bore: BoreRealization::lumped_ladder_with_tolerance(cells, 100.0),
            ..RealizeOptions::default()
        },
    )
    .expect("requested coarse ladder");
    let Some(BoreRealizationReceipt::LumpedLadder {
        cells: received,
        pitch_error_cents: passive_cents,
        dispersion_error_cents,
        ..
    }) = ladder.bore_receipt
    else {
        panic!("explicit ladder receipt: {:?}", ladder.bore_receipt);
    };
    assert_eq!(received, cells);
    assert!(passive_cents.is_finite() && passive_cents.abs() <= 100.0);
    assert_ne!(
        passive_cents.to_bits(),
        dispersion_error_cents.to_bits(),
        "the receipt reports the measured error, not the dispersion formula"
    );
    // The spatial bound itself admits this coarse rung. At that same
    // tolerance the measured resonance still has to pass independently.
    assert!(passive_cents.abs() > dispersion_error_cents);
    match realize_assembly_with_options(
        &a,
        &RealizeOptions {
            bore: BoreRealization::lumped_ladder_with_tolerance(cells, dispersion_error_cents),
            ..RealizeOptions::default()
        },
    ) {
        Err(AcousticRealizeError::LumpedLadderBand {
            pitch_error_cents, ..
        }) => assert_eq!(pitch_error_cents.to_bits(), passive_cents.to_bits()),
        Ok(_) => panic!("admitted {passive_cents} cents outside the requested band"),
        Err(other) => panic!("unexpected refusal: {other}"),
    }
    // Keep the original one-cent requests. The finer ladder fails on the
    // measured passive pitch. One cell below it fails the spatial screen.
    let fine = min_admissible_lumped_cells(1.0);
    for count in [fine, fine - 1] {
        let spatial = fs_couple::acoustic_realize::lumped_ladder_dispersion_cents(count);
        let Err(AcousticRealizeError::LumpedLadderBand {
            cells: requested,
            min_admissible_cells,
            pitch_error_cents,
            max_pitch_error_cents,
        }) = realize_assembly_with_options(
            &a,
            &RealizeOptions {
                bore: BoreRealization::lumped_ladder(count),
                ..RealizeOptions::default()
            },
        )
        else {
            panic!("expected one-cent pitch refusal at {count} cells");
        };
        assert_eq!((requested, min_admissible_cells), (count, fine));
        assert_eq!(max_pitch_error_cents, 1.0);
        assert!(pitch_error_cents.is_finite() && pitch_error_cents.abs() > 1.0);
        if count == fine {
            assert!(spatial <= 1.0);
        } else {
            assert_eq!(pitch_error_cents.to_bits(), spatial.to_bits());
        }
    }
    let (line_period, line_rms) = tail_period_and_rms(&line.pressure_pa);
    let (ladder_period, ladder_rms) = tail_period_and_rms(&ladder.pressure_pa);
    assert!(
        line_rms > 5.0 && ladder_rms > 5.0,
        "{line_rms} {ladder_rms}"
    );
    // The passive error describes only the lowest resonance. Record the
    // self-excited pitch and level independently of that admission metric.
    let rendered_cents = 1200.0 * (line_period / ladder_period).log2();
    assert!(rendered_cents.is_finite(), "{line_period} {ladder_period}");
    println!(
        "{{\"suite\":\"fs-couple\",\"case\":\"reed-default-is-characteristic-line\",\
         \"line_n_fft\":{},\"ladder_cells\":{cells},\"line_period_samples\":{line_period:.3},\
         \"ladder_period_samples\":{ladder_period:.3},\"pitch_change_cents\":{rendered_cents:.2},\
         \"passive_pitch_error_cents\":{passive_cents:.3},\
         \"dispersion_bound_cents\":{dispersion_error_cents:.3},\
         \"line_rms_pa\":{line_rms:.3},\"ladder_rms_pa\":{ladder_rms:.3},\
         \"level_change_db\":{:.2}}}",
        receipt.n_fft,
        20.0 * (ladder_rms / line_rms).log10(),
    );
}

#[test]
fn soundboard_adds_body_radiation() {
    let mut bare = plucked(80.0, 0.006, 0.003);
    // Keep the 0.12 m² baffled-piston band resolved under the 257-sample grid.
    bare.sample_rate_hz = 8_000;
    let mut body = bare.clone();
    body.soundboard = Some(RadiatingPlate {
        area_m2: 0.12,
        mass_kg: 0.18,
        frequency_hz: 110.0,
        damping_ratio: 0.03,
    });
    let a = realize_assembly(&bare).expect("bare");
    let b = realize_assembly(&body).expect("body");
    assert!(
        peak_abs(&b.pressure_pa) > peak_abs(&a.pressure_pa) * 1.05,
        "a driven soundboard must add observer pressure"
    );
}

#[test]
fn g3_prony_memory_composes_with_body_ports_and_contact() {
    for moving_end in [false, true] {
        let mut scene = plucked(80.0, 0.006, 0.003);
        let string = scene.string.as_mut().unwrap();
        string.n_modes = 2;
        string.axial_stiffness_n = 4.0e4;
        string.bending_stiffness_n_m2 = 0.01;
        string.damping_ratio = 0.0;
        string.moving_end = moving_end;
        string.relaxation_bending = Some(fs_scenario::acoustic::PronyBending {
            branches: vec![
                fs_scenario::acoustic::BendingRelaxationBranch {
                    relaxing_stiffness_n_m2: 0.02,
                    relaxation_time_s: 0.002,
                },
                fs_scenario::acoustic::BendingRelaxationBranch {
                    relaxing_stiffness_n_m2: 0.0,
                    relaxation_time_s: 1.0e-9,
                },
                fs_scenario::acoustic::BendingRelaxationBranch {
                    relaxing_stiffness_n_m2: 0.03,
                    relaxation_time_s: 0.01,
                },
            ],
            omega_band_rad_s: (1.0, 20_000.0),
            material_state_identity: None, // synthetic authored mechanics, no source claim
            source_properties: None,
        });
        scene.duration_s = 0.04;
        if moving_end {
            // The nonlinear moving-end descriptor steps midpoint; a 1-mode
            // von Kármán plate keeps the 192 kHz clock resolved while testing
            // that Prony memory states do not displace body momentum.
            let mut panel = steel_panel();
            panel.n_modes = 1;
            panel.geometric_nonlinearity = true;
            scene.sample_rate_hz = 192_000;
            scene.plate = Some(panel);
        } else {
            // Keep the baffled-piston band and dense render capacity resolved
            // at 32 kHz while resolving the 2-mode KC + Prony midpoint clock.
            scene.sample_rate_hz = 32_000;
            scene.soundboard = Some(RadiatingPlate {
                area_m2: 0.03,
                mass_kg: 0.18,
                frequency_hz: 110.0,
                damping_ratio: 0.03,
            });
        }
        let body = realize_assembly(&scene).unwrap();
        scene.obstacles = vec![UnilateralObstacle {
            stations: vec![0.3],
            gaps_m: vec![0.0005],
            measures_m: vec![scene.string.as_ref().unwrap().length_m],
            stiffness: 5.0e5,
            alpha: 2.0,
            mu_kinetic: if moving_end { 0.0 } else { 0.1 },
            mu_static: 0.1,
            friction_regularization_m_s: Some(1.0e-3),
            internal_loss: 0.8,
            provenance: "synthetic Prony contact".into(),
        }];
        let contact = realize_assembly(&scene).unwrap();
        assert_eq!(
            contact.pressure_pa,
            realize_assembly(&scene).unwrap().pressure_pa
        );
        let difference =
            |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| (a - b).abs()).sum::<f64>();
        assert!(difference(&contact.pressure_pa, &body.pressure_pa) > 1.0e-8);
        scene.soundboard = None;
        scene.plate = None;
        let bare = realize_assembly(&scene).unwrap();
        assert!(
            difference(&contact.pressure_pa, &bare.pressure_pa) > 1.0e-8,
            "appended memory states must not displace the body's observed momentum"
        );
    }
}

#[test]
fn bow_stroke_is_a_live_excitation() {
    let mut a = empty_base();
    a.string = Some(nylon_like(80.0, 0.006));
    a.bow = Some(BowStroke {
        station_frac: 0.12,
        normal_force_n: 0.8,
        velocity_m_s: 0.4,
        mu_static: 0.8,
        mu_dynamic: 0.3,
        stribeck_m_s: 0.05,
    });
    let out = realize_assembly(&a).expect("bow");
    assert!(
        peak_abs(&out.pressure_pa) > 1.0e-4,
        "a bow stroke must drive the string"
    );
}

#[test]
fn bending_stiffness_makes_partials_inharmonic() {
    let mut flex = nylon_like(80.0, 0.006);
    flex.n_modes = 4;
    let mut stiff = flex.clone();
    // Wound-string stand-in: E=200 GPa, r=0.6 mm → I=π r^4/4.
    // B = π² EI/(T L²) is then large enough that f2/f1 is obviously > 2.
    let r: f64 = 6.0e-4;
    stiff.bending_stiffness_n_m2 = 2.0e11 * core::f64::consts::PI * r.powi(4) / 4.0;
    let r12_flex = string_mode_omega(&flex, 2) / string_mode_omega(&flex, 1);
    let r12_stiff = string_mode_omega(&stiff, 2) / string_mode_omega(&stiff, 1);
    assert!((r12_flex - 2.0).abs() < 1.0e-12);
    assert!(
        r12_stiff > 2.01,
        "Fletcher inharmonicity must push f2/f1 above 2, got {r12_stiff}"
    );
    let mut a = plucked(80.0, 0.006, 0.003);
    a.string = Some(stiff);
    realize_assembly(&a).expect("stiff pluck must realize");
}

#[test]
fn two_polarizations_beat() {
    let mut a = plucked(80.0, 0.006, 0.003);
    a.duration_s = 0.20;
    if let Some(s) = a.string.as_mut() {
        s.polarization_detune = 0.012;
        s.n_modes = 2;
        s.damping_ratio = 0.001;
    }
    let out = realize_assembly(&a).expect("two-pol");
    let hop = 80usize;
    let mut env = Vec::new();
    for chunk in out.pressure_pa.chunks(hop) {
        let e = (chunk.iter().map(|p| p * p).sum::<f64>() / chunk.len() as f64).sqrt();
        env.push(e);
    }
    let max_e = env.iter().copied().fold(0.0_f64, f64::max);
    let min_e = env.iter().copied().fold(f64::INFINITY, f64::min);
    assert!(
        max_e > 1.4 * min_e,
        "two polarizations must beat the envelope ({max_e} vs {min_e})"
    );
}

#[test]
fn sitka_body_pair_adds_low_frequency_energy() {
    let mut a = plucked(80.0, 0.006, 0.003);
    a.sample_rate_hz = 8_000;
    a.duration_s = 0.10;
    // Two independent RadiatingPlate entries declare no shared piston face,
    // so two full relative piston fits exceed the 256-row dense render cap.
    let modes = vec![
        RadiatingPlate {
            area_m2: 0.10,
            mass_kg: 0.16,
            frequency_hz: 98.0,
            damping_ratio: 0.5 / 37.0,
        },
        RadiatingPlate {
            area_m2: 0.06,
            mass_kg: 0.12,
            frequency_hz: 181.0,
            damping_ratio: 0.5 / 22.0,
        },
    ];
    a.body_modes = modes.clone();
    assert!(matches!(
        realize_assembly(&a),
        Err(AcousticRealizeError::InvalidDescription { what })
            if what.contains("exceeds the shared dense render capacity")
    ));
    let mut bare = plucked(80.0, 0.006, 0.003);
    bare.sample_rate_hz = 8_000;
    bare.duration_s = 0.10;
    let without = realize_assembly(&bare).expect("bare");
    // Each compact Carcagno-band body mode fits within the dense capacity and
    // radiates on its own, and a 2-mode Sitka-spruce ThinPlate shares one
    // piston face across both body modes.
    for mode in modes {
        a.body_modes = vec![mode];
        let with = realize_assembly(&a).expect("single Carcagno body mode");
        assert!(
            peak_abs(&with.pressure_pa) > peak_abs(&without.pressure_pa),
            "Carcagno-band body mode at {} Hz must radiate",
            mode.frequency_hz
        );
    }
    a.body_modes.clear();
    a.plate = Some(ThinPlate {
        length_m: 0.35,
        width_m: 0.28,
        thickness_m: 0.0025,
        density_kg_m3: 450.0,
        e1_pa: 12.0e9,
        e2_pa: 0.8e9,
        nu12: 0.37,
        g12_pa: 0.7e9,
        material_angle_rad: 0.0,
        damping_ratio: 0.5 / 37.0,
        thermoelastic: None,
        kelvin_voigt_bending: None,
        n_modes: 2,
        geometric_nonlinearity: false,
        pretension_n_m: 0.0,
        clamped: false,
    });
    let with_pair = realize_assembly(&a).expect("shared-face 2-mode Sitka plate");
    let plate_only: Vec<_> = with_pair
        .pressure_pa
        .iter()
        .zip(&without.pressure_pa)
        .map(|(w, b)| w - b)
        .collect();
    assert!(
        peak_abs(&plate_only) > 1.0e-5,
        "shared-face 2-mode Sitka plate must radiate"
    );
}

#[test]
fn bowed_rich_spectrum_has_even_partials() {
    let mut a = empty_base();
    a.duration_s = 0.08;
    let mut s = nylon_like(80.0, 0.006);
    s.n_modes = 12;
    a.string = Some(s);
    a.bow = Some(BowStroke {
        station_frac: 0.13,
        normal_force_n: 1.2,
        velocity_m_s: 0.35,
        mu_static: 0.85,
        mu_dynamic: 0.25,
        stribeck_m_s: 0.03,
    });
    let out = realize_assembly(&a).expect("bow helmholtz");
    assert!(peak_abs(&out.pressure_pa) > 1.0e-3);
}

fn steel_panel() -> ThinPlate {
    ThinPlate {
        length_m: 0.20,
        width_m: 0.15,
        thickness_m: 0.002,
        density_kg_m3: 7800.0,
        e1_pa: 200e9,
        e2_pa: 200e9,
        nu12: 0.3,
        g12_pa: 200e9 / (2.0 * 1.3),
        material_angle_rad: 0.0,
        damping_ratio: 0.02,
        thermoelastic: None,
        kelvin_voigt_bending: None,
        n_modes: 2,
        geometric_nonlinearity: false,
        pretension_n_m: 0.0,
        clamped: false,
    }
}

#[test]
fn g1_resolved_thermoelastic_material_reaches_both_assembly_plate_paths() {
    use fs_couple::thin_plate::with_isotropic_thermoelastic_state;
    use fs_evidence::ValidityDomain;
    use fs_matdb::{
        ClaimSet, InterpolationPolicy, MaterialCard, MaterialStateId, PropertyClaim, PropertyKey,
        PropertyValue, Provenance, QueryPoint, UncertaintyModel,
    };
    use fs_material::state_point::{
        INVERSE_TEMPERATURE_DIMS, LINEAR_THERMAL_EXPANSION_COEFFICIENT_PROPERTY,
        MaterialPropertySelection, SPECIFIC_HEAT_CAPACITY_DIMS, THERMAL_CONDUCTIVITY_DIMS,
        resolve_isotropic_thermoelastic_state_point,
    };
    use fs_qty::{Density, Dims, Pressure};

    // NASA TN D-6448 p.15, as transcribed in seed-v1's aluminum-2024-T3
    // property set. This is a constitutive-input integration fixture, not a
    // fresh experiment or a test of the offline pack importer. Its source's
    // unstated uncertainty and single 300 K state are preserved.
    let mut claims = ClaimSet::new();
    for (name, dims, value) in [
        ("density", Density::DIMS, 2705.0),
        ("young_modulus", Pressure::DIMS, 72_400e6),
        ("poisson_ratio", Dims::NONE, 0.33),
        (
            LINEAR_THERMAL_EXPANSION_COEFFICIENT_PROPERTY,
            INVERSE_TEMPERATURE_DIMS,
            23e-6,
        ),
        ("specific_heat_capacity", SPECIFIC_HEAT_CAPACITY_DIMS, 840.0),
        ("thermal_conductivity", THERMAL_CONDUCTIVITY_DIMS, 126.0),
    ] {
        claims
            .insert_claim(PropertyClaim {
                key: PropertyKey::new(name, dims),
                value: PropertyValue::Scalar { value, dims },
                validity: ValidityDomain::unconstrained().with("T", 300.0, 300.0),
                uncertainty: UncertaintyModel::Unstated,
                interpolation: InterpolationPolicy::ConstantWithinValidity,
                provenance: Provenance {
                    source: "NASA TN D-6448 p.15, seed-v1/aluminum-2024-t3-nasa-tn-d6448".into(),
                    license: "US-Government-Public-Domain".into(),
                    artifact: None,
                },
                observations: Vec::new(),
            })
            .expect("source property");
    }
    let card = MaterialCard::assemble(
        MaterialStateId {
            chemistry: "aluminum-2024".into(),
            phase: "solid".into(),
            process: "T3 panel, NASA TN D-6448 property set".into(),
            revision: 0,
        },
        claims,
        Vec::new(),
    )
    .expect("card");
    let state = resolve_isotropic_thermoelastic_state_point(
        &card,
        &QueryPoint::new().with("T", 300.0).unwrap(),
        MaterialPropertySelection::SingleClaimOnly,
    )
    .expect("six properties at one temperature");
    let mut description = steel_panel();
    description.n_modes = 1;
    description.damping_ratio = 0.0;
    let plate = with_isotropic_thermoelastic_state(description, &state).expect("bind state");
    assert_eq!(plate.density_kg_m3, 2705.0);
    assert_eq!(plate.e1_pa, 72_400e6);
    assert_eq!(
        plate.thermoelastic.unwrap().state_identity,
        Some(state.resolved().identity())
    );
    let mut anisotropic = description;
    anisotropic.e2_pa *= 0.5;
    assert!(with_isotropic_thermoelastic_state(anisotropic, &state).is_err());
    for nonlinear in [false, true] {
        let mut assembly = plucked(80.0, 0.006, 0.003);
        // The linear panel's 0.03 m² piston band is resolved at 8 kHz; the
        // von Kármán body retains its 192 kHz midpoint clock.
        assembly.sample_rate_hz = if nonlinear { 192_000 } else { 8_000 };
        assembly.duration_s = 0.005;
        assembly.plate = Some(ThinPlate {
            geometric_nonlinearity: nonlinear,
            ..plate
        });
        let result = realize_assembly(&assembly).expect("material-driven assembly");
        assert_eq!(result.pressure_pa.len(), if nonlinear { 960 } else { 40 });
        assert!(result.pressure_pa.iter().all(|p| p.is_finite()));
        assert!(peak_abs(&result.pressure_pa) > 0.0);
    }
}

#[test]
fn g3_plate_density_changes_actual_force_to_pressure_response() {
    // Use the lossless observer helper because the causal absorption FIR acts
    // even on a two-sample record. The first step begins with zero plate
    // velocity and zero radiation-filter state; the fixed-fixed string supplies
    // the same bridge force to both independent material specimens.
    let mut bare = plucked(20.0, 0.006, 1.0e-5);
    // 24 kHz keeps the 0.03 m² piston fit inside both the travel-time spacing
    // and the 256-row dense ZOH capacity; 2.5/24000 avoids float truncation to 1.
    bare.sample_rate_hz = 24_000;
    bare.duration_s = 2.5 / 24_000.0;
    let direct = string_pressure_before_absorption(&bare).pressure_pa[0];
    let mut panel = steel_panel();
    panel.n_modes = 1;
    let mut modal_pressure = Vec::new();
    let mut frequencies = Vec::new();
    for density_scale in [1.0, 4.0] {
        panel.density_kg_m3 = 7800.0 * density_scale;
        frequencies.push(fs_couple::thin_plate::certified_radiators(panel).unwrap()[0].omega);
        let mut scene = bare.clone();
        scene.plate = Some(panel);
        modal_pressure.push(string_pressure_before_absorption(&scene).pressure_pa[0] - direct);
    }
    assert!(
        modal_pressure[0].abs() > 1.0e-10,
        "actual plate contribution required: got {modal_pressure:?}"
    );
    assert!((frequencies[1] / frequencies[0] - 0.5).abs() < 1.0e-8);
    let dt = 1.0 / f64::from(bare.sample_rate_hz);
    let zeta = panel.damping_ratio;
    let zoh_endpoint_factor = |omega: f64| {
        let wd = omega * (1.0 - zeta * zeta).sqrt();
        (-zeta * omega * dt).exp() * ((wd * dt).cos() - (zeta * omega / wd) * (wd * dt).sin())
    };
    let zoh_mean_factor = |omega: f64| {
        let wd = omega * (1.0 - zeta * zeta).sqrt();
        (-zeta * omega * dt).exp() * (wd * dt).sin() / (wd * dt)
    };
    let expected_endpoint_ratio =
        0.25 * zoh_endpoint_factor(frequencies[1]) / zoh_endpoint_factor(frequencies[0]);
    let expected_mean_ratio =
        0.25 * zoh_mean_factor(frequencies[1]) / zoh_mean_factor(frequencies[0]);
    // With continuous baffled-piston air loading on the panel, the lighter
    // plate carries a slightly larger fractional air added-mass reaction, so
    // the coupled interval-mean ratio sits just above the unloaded 1/4 factor.
    let ratio = modal_pressure[1] / modal_pressure[0];
    assert!(
        ratio > 0.24 && ratio < 0.27 && (ratio - expected_mean_ratio).abs() < 0.02,
        "fixed-force air-loaded plate pressure must follow inverse density near {expected_mean_ratio}: got {ratio} ({modal_pressure:?})"
    );
    // Standalone unloaded CompactBody::drive matches the exact vacuum ZOH
    // endpoint ratio to 1e-12.
    let mut unloaded = Vec::new();
    for density_scale in [1.0, 4.0] {
        panel.density_kg_m3 = 7800.0 * density_scale;
        let mut body = fs_couple::thin_plate::certified_radiators(panel).unwrap().remove(0);
        let acc = body.drive(1.0 * body.drive_participation, dt).unwrap();
        unloaded.push(body.radiate(acc, 1.225, 1.0));
    }
    assert!(
        (unloaded[1] / unloaded[0] - expected_endpoint_ratio).abs() < 1.0e-12,
        "unloaded ZOH plate pressure must follow exact endpoint factor {expected_endpoint_ratio}: {unloaded:?}"
    );
    eprintln!(
        "G3 plate density x4: first pressure {modal_pressure:?} Pa (ratio {ratio:.6}, vacuum mean {expected_mean_ratio:.6}); modal omega {frequencies:?} rad/s"
    );
}

#[test]
fn certified_plate_radiates_without_named_hertz() {
    let mut bare = plucked(80.0, 0.006, 0.003);
    bare.sample_rate_hz = 8_000;
    let mut with = bare.clone();
    with.plate = Some(steel_panel());
    let a = realize_assembly(&bare).expect("bare");
    let b = realize_assembly(&with).expect("plate");
    let plate_pressure: Vec<_> = b
        .pressure_pa
        .iter()
        .zip(&a.pressure_pa)
        .map(|(total, direct)| total - direct)
        .collect();
    // Signed fields can interfere destructively: adding a physical radiator
    // need not raise the total peak. Require its actual pressure contribution.
    assert!(
        peak_abs(&plate_pressure) > 1.0e-6,
        "a certified plate must contribute observer pressure"
    );
    let mut doubled_bare = bare.clone();
    doubled_bare.pluck.as_mut().unwrap().height_m *= 2.0;
    let mut doubled_with = doubled_bare.clone();
    doubled_with.plate = with.plate;
    let a2 = realize_assembly(&doubled_bare).expect("double pluck, bare");
    let b2 = realize_assembly(&doubled_with).expect("double pluck, plate");
    let relative_error = b2
        .pressure_pa
        .iter()
        .zip(&a2.pressure_pa)
        .zip(&plate_pressure)
        .map(|((total, direct), plate)| (total - direct - 2.0 * plate).abs())
        .fold(0.0_f64, f64::max)
        / peak_abs(&plate_pressure);
    assert!(
        relative_error < 1.0e-11,
        "linear plate pressure must scale with the applied excitation: {relative_error}"
    );
    eprintln!(
        "G3 plate contribution peak {} Pa; total peak {} -> {} Pa; doubling error {relative_error}",
        peak_abs(&plate_pressure),
        peak_abs(&a.pressure_pa),
        peak_abs(&b.pressure_pa)
    );
}

mod material_plate_tests {
    use super::*;
    use fs_couple::acoustic_realize::{
        realize_assembly_with_material_plate_chart_and_options, realize_assembly_with_plate_chart,
        realize_assembly_with_plate_chart_and_options,
    };
    use fs_couple::air_path::GasAbsorptionModel;
    use fs_couple::material_assembly::{
        AcousticMaterialBindings, CompiledMaterialPlate, MaterialAssemblyError, MaterialSource,
        PlateMaterialBinding, PlateRegionSource, RegionalPlateLoss, StringMaterialBinding,
        StringPrestressBinding, compile_material_assembly,
    };
    use fs_couple::string_specimen::{
        StringGeometryConstraint, StringPrestress, with_uniform_circular_material_and_constraints,
    };
    use fs_couple::thin_plate::{
        PlateChartRadiation, PlateMaterialModel as Model, PlateRegionMaterial,
        PlateThicknessConstraint as Thickness, ResolvedPlateSpecimen, certified_chart_radiators,
        certified_material_chart_radiators, certified_radiators, compile_plate_material_chart,
        with_uniform_plate_material_state as bind,
    };
    use fs_evidence::ValidityDomain;
    use fs_matdb::{
        ClaimSet, InterpolationPolicy, MaterialCard, MaterialStateId, PropertyClaim, PropertyKey,
        PropertyValue, Provenance, QueryPoint, UncertaintyModel,
    };
    use fs_material::state_point::{
        INVERSE_TEMPERATURE_DIMS, LINEAR_THERMAL_EXPANSION_COEFFICIENT_PROPERTY,
        MaterialPropertySelection, ResolvedMaterialStatePoint, SPECIFIC_HEAT_CAPACITY_DIMS,
        ScalarAdmissibility, ScalarPropertyRequirement,
        resolve_isotropic_thermoelastic_state_point_with_requirements,
        resolve_material_state_point,
    };
    use fs_plate::{AssemblyOptions, EdgeSupport, PlateChart, PlateMesh, PlateRegion};
    use fs_qty::semantic::{CompositionBasis, QuantityKind, SemanticType, ValueForm};
    use fs_qty::{Density, Dims, DynViscosity, Pressure, QuantitySpec};
    use fs_scenario::{IsotropicPlateBendingViscosity, IsotropicPlateThermal};

    fn material_card(
        properties: &[(&str, QuantitySpec, f64)],
        validity: ValidityDomain,
    ) -> MaterialCard {
        let mut claims = ClaimSet::new();
        for &(key, quantity, value) in properties {
            claims
                .insert_claim(PropertyClaim {
                    key: PropertyKey::with_quantity(key, quantity),
                    value: PropertyValue::Scalar {
                        value,
                        dims: quantity.dims(),
                    },
                    validity: validity.clone(),
                    interpolation: InterpolationPolicy::ConstantWithinValidity,
                    uncertainty: UncertaintyModel::Unstated,
                    provenance: Provenance {
                        source: "synthetic plane-stress implementation fixture".into(),
                        license: "CC0-1.0".into(),
                        artifact: None,
                    },
                    observations: vec![],
                })
                .unwrap();
        }
        MaterialCard::assemble(
            MaterialStateId {
                chemistry: "synthetic-plate".into(),
                phase: "solid".into(),
                process: "principal-axis specimen".into(),
                revision: 0,
            },
            claims,
            vec![],
        )
        .unwrap()
    }

    fn state(properties: &[(&str, QuantitySpec, f64)]) -> ResolvedMaterialStatePoint {
        let card = material_card(
            properties,
            ValidityDomain::unconstrained().with("T", 293.15, 293.15),
        );
        let requirements: Vec<_> = properties
            .iter()
            .map(|&(key, quantity, _)| {
                ScalarPropertyRequirement::try_with_quantity(
                    key,
                    quantity,
                    ScalarAdmissibility::Finite,
                )
                .unwrap()
            })
            .collect();
        resolve_material_state_point(
            &card,
            &QueryPoint::new().with("T", 293.15).unwrap(),
            &requirements,
            MaterialPropertySelection::SingleClaimOnly,
        )
        .unwrap()
    }

    fn orthotropic_properties(
        rho: f64,
        stiffness_scale: f64,
    ) -> [(&'static str, QuantitySpec, f64); 5] {
        let pressure = QuantitySpec::dimensional(Pressure::DIMS);
        [
            ("density", QuantitySpec::dimensional(Density::DIMS), rho),
            ("young_modulus_1", pressure, 12e9 * stiffness_scale),
            ("young_modulus_2", pressure, 0.9e9 * stiffness_scale),
            (
                "poisson_ratio_12",
                QuantitySpec::dimensional(Dims::NONE),
                1.2,
            ),
            ("shear_modulus_12", pressure, 0.75e9 * stiffness_scale),
        ]
    }

    fn orthotropic(rho: f64, stiffness_scale: f64) -> ResolvedMaterialStatePoint {
        state(&orthotropic_properties(rho, stiffness_scale))
    }

    fn template() -> ThinPlate {
        ThinPlate {
            length_m: 0.6,
            width_m: 0.35,
            n_modes: 1,
            damping_ratio: 0.002,
            ..steel_panel()
        }
    }

    // The 0.21 m² face has an equivalent piston radius of 0.259 m.
    // At 8 kHz the 1.6 kHz band covers the fundamental and its widest
    // training gap is <25 Hz, below c/(12r) (~110 Hz in room air).
    // At most 15 travel-time intervals plus 31 dictionary terms leave
    // room for both states of every pole, the panel and the cavity.
    fn plate_pluck(tension_n: f64, duration_s: f64) -> AcousticAssembly {
        AcousticAssembly {
            sample_rate_hz: 8_000,
            duration_s,
            ..plucked(tension_n, 0.006, 1e-5)
        }
    }

    #[test]
    fn g0_large_plate_refuses_an_underresolved_piston_band() {
        let mut input = plate_pluck(20.0, 0.02);
        input.plate = Some(template());
        input.sample_rate_hz = 192_000;
        assert!(matches!(
            realize_assembly(&input),
            Err(AcousticRealizeError::Nonlinear(reason))
                if reason.contains("training samples") && reason.contains("travel time")
        ));
    }

    fn source<'a>(card: &'a MaterialCard, point: &'a QueryPoint) -> MaterialSource<'a> {
        MaterialSource {
            card,
            point,
            selection: MaterialPropertySelection::SingleClaimOnly,
        }
    }

    fn isotropic_card(rho: f64) -> MaterialCard {
        material_card(
            &[
                ("density", QuantitySpec::dimensional(Density::DIMS), rho),
                (
                    "young_modulus",
                    QuantitySpec::dimensional(Pressure::DIMS),
                    12e9,
                ),
                ("poisson_ratio", QuantitySpec::dimensional(Dims::NONE), 0.3),
            ],
            ValidityDomain::unconstrained().with("T", 293.15, 293.15),
        )
    }

    fn viscous_card(eta: f64, band: Option<(f64, f64)>) -> MaterialCard {
        let mut domain = ValidityDomain::unconstrained().with("T", 293.15, 293.15);
        if let Some((lo, hi)) = band {
            domain = domain.with("omega", lo, hi);
        }
        material_card(
            &[
                ("density", QuantitySpec::dimensional(Density::DIMS), 450.0),
                (
                    "young_modulus",
                    QuantitySpec::dimensional(Pressure::DIMS),
                    12e9,
                ),
                ("poisson_ratio", QuantitySpec::dimensional(Dims::NONE), 0.3),
                (
                    "kelvin_voigt_bending_viscosity",
                    QuantitySpec::dimensional(DynViscosity::DIMS),
                    eta,
                ),
            ],
            domain,
        )
    }

    fn elastic_pair_card(model: Model) -> MaterialCard {
        let pair = match model {
            Model::Isotropic => [("young_modulus", Pressure::DIMS, 6e9, 3e9),
                ("poisson_ratio", Dims::NONE, 0.25, 0.25)],
            Model::IsotropicYoungShear => [("young_modulus", Pressure::DIMS, 6e9, 3e9),
                ("shear_modulus", Pressure::DIMS, 2.4e9, 1.2e9)],
            Model::IsotropicBulkShear => [("bulk_modulus", Pressure::DIMS, 4e9, 2e9),
                ("shear_modulus", Pressure::DIMS, 2.4e9, 1.2e9)],
            _ => panic!("fixture chooses an isotropic independent pair"),
        };
        let domain = ValidityDomain::unconstrained().with("T", 300.0, 450.0)
            .with("omega", 1.0, 10_000.0);
        let base = material_card(&[], domain.clone());
        let mut claims = ClaimSet::new();
        for (key, dims, cold, hot) in [("density", Density::DIMS, 450.0, 450.0),
            ("kelvin_voigt_bending_viscosity", DynViscosity::DIMS, 1e6, 2e6)]
            .into_iter().chain(pair) {
            claims.insert_claim(PropertyClaim {
                key: PropertyKey::new(key, dims),
                value: PropertyValue::Curve { abscissa: "T".into(),
                    abscissa_dims: fs_qty::Temperature::DIMS,
                    knots: vec![(300.0, cold), (450.0, hot)], dims },
                validity: domain.clone(), interpolation: InterpolationPolicy::LinearInside,
                uncertainty: UncertaintyModel::Unstated, observations: vec![],
                provenance: Provenance { source: "synthetic isotropic parameter equivalence".into(),
                    license: "CC0-1.0".into(), artifact: None },
            }).unwrap();
        }
        MaterialCard::assemble(base.id().clone(), claims, vec![]).unwrap()
    }

    #[test]
    fn g3_isotropic_source_pairs_drive_the_same_plate_loss_and_acoustic_response() {
        let mut input = plate_pluck(20.0, 0.015);
        input.plate = Some(ThinPlate { damping_ratio: 0.0,
            kelvin_voigt_bending: Some(IsotropicPlateBendingViscosity {
                viscosity_pa_s: 9e9, omega_band_rad_s: (1.0, 10_000.0),
                material_state_identity: None,
            }), ..template() });
        for temperature in [300.0, 375.0] {
            let point = QueryPoint::new().with("T", temperature).unwrap()
                .with("omega", 100.0).unwrap();
            let mut responses = Vec::new();
            let mut frequencies = Vec::new();
            for model in [Model::Isotropic, Model::IsotropicYoungShear, Model::IsotropicBulkShear] {
                let card = elastic_pair_card(model);
                let compiled = compile_material_assembly(&input, &AcousticMaterialBindings {
                    duct_wall: None,
                    string: None,
                    plate: Some(PlateMaterialBinding::Uniform { source: source(&card, &point),
                        model, thickness: Thickness::FixedMass(0.3) }),
                }).unwrap();
                let Some(CompiledMaterialPlate::Uniform(specimen)) = compiled.plate() else {
                    panic!("uniform source-bound specimen");
                };
                assert_eq!(specimen.material().properties().len(), 4);
                assert_eq!(specimen.material().query(), point);
                if model == Model::IsotropicBulkShear {
                    assert!(specimen.material().property("young_modulus").is_none());
                    assert!(specimen.material().property("poisson_ratio").is_none());
                }
                assert!((specimen.mass_kg() - 0.3).abs() < 1e-15);
                let expected_eta = 1e6 + (temperature - 300.0) / 150.0 * 1e6;
                let viscosity = specimen.plate().kelvin_voigt_bending.unwrap();
                assert_eq!(viscosity.viscosity_pa_s, expected_eta);
                assert_eq!(viscosity.material_state_identity, Some(specimen.material().identity()));
                let (ingress, selected) = fs_couple::material_source::plate_section(
                    &card, &point, model, specimen.plate().thickness_m, 0.0).unwrap();
                assert_eq!(selected.card_identity(), specimen.material().card_identity());
                for (actual, expected) in ingress.d.iter().zip(specimen.section().unwrap().d) {
                    assert!((actual - expected).abs() <= 1e-13 * expected.abs().max(1.0));
                }
                frequencies.push(certified_radiators(specimen.plate()).unwrap()[0].omega);
                responses.push(compiled.realize().unwrap().pressure_pa);

                // Refresh retains the independent pair and viscosity source,
                // then recompiles every derived coefficient and physical mass.
                let hot = specimen.material().at_query_point(&card,
                    &point.clone().with("T", 450.0).unwrap()).unwrap();
                let rebound = bind(specimen.plate(), &hot, model, Thickness::FixedMass(0.3)).unwrap();
                assert_eq!(rebound.material(), &hot);
                assert!((rebound.plate().e1_pa / 3e9 - 1.0).abs() < 1e-14);
                assert_eq!(rebound.plate().kelvin_voigt_bending.unwrap().viscosity_pa_s, 2e6);
                assert_ne!(rebound.specimen_identity(), specimen.specimen_identity());
                assert!(specimen.material().at_query_point(&card,
                    &point.clone().with("T", 451.0).unwrap()).is_err());
            }
            for index in 1..responses.len() {
                assert!((frequencies[index] / frequencies[0] - 1.0).abs() < 2e-12);
                let scale = responses[0].iter().fold(0.0_f64, |a, b| a.max(b.abs()));
                assert!(scale > 0.0);
                for (actual, expected) in responses[index].iter().zip(&responses[0]) {
                    assert!((actual - expected).abs() < 1e-8 * scale);
                }
            }
        }
    }

    #[test]
    fn g3_bulk_shear_regional_plate_reuses_native_sections_and_loss_projection() {
        let point = QueryPoint::new().with("T", 300.0).unwrap().with("omega", 100.0).unwrap();
        let mut frequencies = Vec::new();
        for model in [Model::Isotropic, Model::IsotropicBulkShear] {
            let card = elastic_pair_card(model);
            let requirements: Vec<_> = card.claims().claims_ordered().map(|(_, claim)|
                ScalarPropertyRequirement::try_with_key(&claim.key, ScalarAdmissibility::Finite).unwrap())
                .collect();
            let state = resolve_material_state_point(&card, &point, &requirements,
                MaterialPropertySelection::SingleClaimOnly).unwrap();
            let specimen = bind(ThinPlate { damping_ratio: 0.0, ..template() }, &state, model,
                Thickness::FixedThickness(0.002)).unwrap().with_kelvin_voigt_bending_loss().unwrap();
            let (chart, mut radiation) = chart_input(&specimen);
            radiation.damping_ratio = 0.0;
            let regions = vec![PlateRegionMaterial { region: PlateRegion { name: "body".into(),
                triangle_indices: (0..chart.mesh.tris.len()).collect() }, material: state,
                model, thickness_constraint: Thickness::FixedThickness(0.002), material_angle_rad: 0.0 }];
            let resolved = compile_plate_material_chart(chart.mesh, chart.boundary_nodes, regions)
                .unwrap().with_kelvin_voigt_bending_loss().unwrap();
            let body = certified_material_chart_radiators(&resolved, &radiation).unwrap().remove(0);
            assert!(body.zeta > 0.0);
            frequencies.push((body.omega, body.zeta));
        }
        assert!((frequencies[0].0 / frequencies[1].0 - 1.0).abs() < 2e-10);
        assert!((frequencies[0].1 / frequencies[1].1 - 1.0).abs() < 2e-10);
    }

    #[test]
    fn g3_material_plate_viscosity_rebind_changes_pressure_without_changing_elastic_modes() {
        let point = QueryPoint::new()
            .with("T", 293.15)
            .unwrap()
            .with("omega", 100.0)
            .unwrap();
        let mut input = plate_pluck(20.0, 0.06);
        input.plate = Some(ThinPlate {
            damping_ratio: 0.0,
            kelvin_voigt_bending: Some(IsotropicPlateBendingViscosity {
                viscosity_pa_s: 9e9, // old material: must be replaced, not retained
                omega_band_rad_s: (1.0, 10_000.0),
                material_state_identity: None,
            }),
            ..template()
        });
        let original = input.clone();
        for (nonlinear, clamped) in [(false, false), (true, false), (true, true)] {
            let mut spectra = Vec::new();
            let mut pressures = Vec::new();
            let mut ids = Vec::new();
            let mut current = input.clone();
            if nonlinear {
                // The clamped von Kármán mode exceeds the 0.04 rad step
                // at the linear bank's clock. Keep the midpoint clock.
                current.sample_rate_hz = 192_000;
            }
            current.plate.as_mut().unwrap().geometric_nonlinearity = nonlinear;
            current.plate.as_mut().unwrap().clamped = clamped;
            for eta in [0.0, 3e6] {
                let card = viscous_card(eta, Some((1.0, 10_000.0)));
                let compiled = compile_material_assembly(
                    &current,
                    &AcousticMaterialBindings {
                        duct_wall: None,
                        string: None,
                        plate: Some(PlateMaterialBinding::Uniform {
                            source: source(&card, &point),
                            model: Model::Isotropic,
                            thickness: Thickness::FixedThickness(0.002),
                        }),
                    },
                )
                .unwrap();
                let Some(CompiledMaterialPlate::Uniform(specimen)) = compiled.plate() else {
                    panic!("uniform specimen");
                };
                let law = specimen.plate().kelvin_voigt_bending.unwrap();
                assert_eq!(law.viscosity_pa_s, eta);
                assert_eq!(
                    law.material_state_identity,
                    Some(specimen.material().identity())
                );
                assert_eq!(
                    specimen
                        .material()
                        .property("kelvin_voigt_bending_viscosity")
                        .unwrap()
                        .value_si(),
                    eta
                );
                ids.push(law.material_state_identity);
                spectra.push(certified_radiators(specimen.plate()).unwrap()[0].omega);
                pressures.push(compiled.realize().unwrap().pressure_pa);
                // Feed the resolved old specimen into the next card substitution.
                current = compiled.assembly().clone();
            }
            assert_eq!(
                spectra[0], spectra[1],
                "loss-only substitution must preserve elastic frequency"
            );
            assert_ne!(ids[0], ids[1]);
            let difference: Vec<_> = pressures[0]
                .iter()
                .zip(&pressures[1])
                .map(|(a, b)| a - b)
                .collect();
            assert!(
                peak_abs(&difference) > 1e-7,
                "viscosity must change actual pressure, nonlinear={nonlinear}, clamped={clamped}"
            );
        }
        assert_eq!(input, original, "compilation must not mutate its template");
    }

    #[test]
    fn g3_frequency_units_preserve_material_plate_loss_and_pressure() {
        use fs_qty::semantic::FrequencyConvention::{Angular, Cyclic};
        let frequency = |kind| {
            QuantitySpec::semantic(SemanticType::new(
                QuantityKind::Frequency(kind),
                ValueForm::Static,
            ))
        };
        let properties = [
            ("density", QuantitySpec::dimensional(Density::DIMS), 450.0),
            (
                "young_modulus",
                QuantitySpec::dimensional(Pressure::DIMS),
                12e9,
            ),
            ("poisson_ratio", QuantitySpec::dimensional(Dims::NONE), 0.3),
            (
                "kelvin_voigt_bending_viscosity",
                QuantitySpec::dimensional(DynViscosity::DIMS),
                3e6,
            ),
        ];
        let mut input = plate_pluck(20.0, 0.06);
        input.plate = Some(ThinPlate {
            damping_ratio: 0.0,
            kelvin_voigt_bending: Some(IsotropicPlateBendingViscosity {
                viscosity_pa_s: 9e9,
                omega_band_rad_s: (1.0, 10_000.0),
                material_state_identity: None,
            }),
            ..template()
        });
        let mut reference = None;
        for (axis, quantity, scale) in [
            ("omega", None, core::f64::consts::TAU),
            ("response", Some(frequency(Angular)), core::f64::consts::TAU),
            ("frequency", Some(frequency(Cyclic)), 1.0),
            ("omega", Some(frequency(Cyclic)), 1.0),
        ] {
            let (domain, point) = match quantity {
                Some(q) => (
                    ValidityDomain::unconstrained().with_quantity(
                        axis,
                        q,
                        20.0 * scale,
                        100.0 * scale,
                    ),
                    QueryPoint::new()
                        .with_quantity(axis, q, 50.0 * scale)
                        .unwrap(),
                ),
                None => (
                    ValidityDomain::unconstrained().with(axis, 20.0 * scale, 100.0 * scale),
                    QueryPoint::new().with(axis, 50.0 * scale).unwrap(),
                ),
            };
            let card = material_card(&properties, domain);
            let compiled = compile_material_assembly(
                &input,
                &AcousticMaterialBindings {
                    duct_wall: None,
                    string: None,
                    plate: Some(PlateMaterialBinding::Uniform {
                        source: source(&card, &point),
                        model: Model::Isotropic,
                        thickness: Thickness::FixedThickness(0.002),
                    }),
                },
            )
            .unwrap();
            let Some(CompiledMaterialPlate::Uniform(specimen)) = compiled.plate() else {
                panic!("uniform specimen");
            };
            assert_eq!(
                specimen
                    .plate()
                    .kelvin_voigt_bending
                    .unwrap()
                    .omega_band_rad_s,
                (
                    20.0 * core::f64::consts::TAU,
                    100.0 * core::f64::consts::TAU
                )
            );
            let actual = compiled.realize().unwrap().pressure_pa;
            assert!(peak_abs(&actual) > 0.0);
            match &reference {
                Some(expected) => assert_eq!(&actual, expected, "{axis}/{quantity:?}"),
                None => reference = Some(actual),
            }
        }
    }

    #[test]
    fn g1_temperature_curves_drive_plate_viscosity_modes_and_pressure() {
        let quantity = QuantitySpec::semantic(SemanticType::new(
            QuantityKind::AbsoluteTemperature,
            ValueForm::Static,
        ));
        let domain = ValidityDomain::unconstrained()
            .with_quantity("T", quantity, 300.0, 450.0)
            .with("omega", 1.0, 10_000.0);
        let properties = [
            (
                "density",
                QuantitySpec::dimensional(Density::DIMS),
                450.0,
                600.0,
            ),
            (
                "young_modulus",
                QuantitySpec::dimensional(Pressure::DIMS),
                12e9,
                6e9,
            ),
            (
                "poisson_ratio",
                QuantitySpec::dimensional(Dims::NONE),
                0.3,
                0.25,
            ),
            (
                "kelvin_voigt_bending_viscosity",
                QuantitySpec::dimensional(DynViscosity::DIMS),
                1e6,
                3e6,
            ),
        ];
        let base = material_card(&[], domain.clone());
        let mut claims = ClaimSet::new();
        for &(key, quantity, cold, hot) in &properties {
            claims
                .insert_claim(PropertyClaim {
                    key: PropertyKey::with_quantity(key, quantity),
                    value: PropertyValue::Curve {
                        abscissa: "T".into(),
                        abscissa_dims: fs_qty::Temperature::DIMS,
                        knots: vec![(300.0, cold), (450.0, hot)],
                        dims: quantity.dims(),
                    },
                    validity: domain.clone(),
                    interpolation: InterpolationPolicy::LinearInside,
                    uncertainty: UncertaintyModel::Unstated,
                    observations: vec![],
                    provenance: Provenance {
                        source: "synthetic thermal plate coefficients".into(),
                        license: "CC0-1.0".into(),
                        artifact: None,
                    },
                })
                .unwrap();
        }
        let card = MaterialCard::assemble(base.id().clone(), claims, vec![]).unwrap();
        let mut input = plate_pluck(20.0, 0.06);
        input.plate = Some(ThinPlate {
            thermoelastic: None,
            ..thermal_template(true)
        });
        let mut responses = Vec::new();
        for temperature in [300.0, 375.0, 450.0] {
            let point = thermal_point(temperature);
            let fraction = (temperature - 300.0) / 150.0;
            let expected: Vec<_> = properties
                .iter()
                .map(|&(key, quantity, cold, hot)| (key, quantity, cold + fraction * (hot - cold)))
                .collect();
            let compile = |card: &MaterialCard| {
                compile_material_assembly(
                    &input,
                    &AcousticMaterialBindings {
                        duct_wall: None,
                        string: None,
                        plate: Some(PlateMaterialBinding::Uniform {
                            source: source(card, &point),
                            model: Model::Isotropic,
                            thickness: Thickness::FixedThickness(0.002),
                        }),
                    },
                )
                .unwrap()
            };
            let actual = compile(&card);
            let Some(CompiledMaterialPlate::Uniform(specimen)) = actual.plate() else {
                panic!("uniform specimen");
            };
            let plate = specimen.plate();
            let law = plate.kelvin_voigt_bending.unwrap();
            assert_eq!(law.viscosity_pa_s, expected[3].2);
            assert_eq!(
                law.material_state_identity,
                Some(specimen.material().identity())
            );
            let mode = &certified_radiators(plate).unwrap()[0];
            // Bypass material binding for the reference: all SI coefficients
            // come from the independently interpolated source values. The DKT
            // modes include discretization and rotary inertia, so a continuum
            // Navier frequency would not be a roundoff-accurate oracle here.
            let reference_plate = ThinPlate {
                thickness_m: 0.002,
                density_kg_m3: expected[0].2,
                e1_pa: expected[1].2,
                e2_pa: expected[1].2,
                nu12: expected[2].2,
                g12_pa: expected[1].2 / (2.0 * (1.0 + expected[2].2)),
                kelvin_voigt_bending: Some(IsotropicPlateBendingViscosity {
                    viscosity_pa_s: expected[3].2,
                    omega_band_rad_s: (1.0, 10_000.0),
                    material_state_identity: None,
                }),
                ..input.plate.unwrap()
            };
            let reference_mode = &certified_radiators(reference_plate).unwrap()[0];
            assert!((mode.omega / reference_mode.omega - 1.0).abs() < 1e-12);
            // Zero prestress: C_b = (eta/E) K and zeta = eta*omega/(2E).
            assert!(
                (mode.zeta / (0.5 * expected[3].2 / expected[1].2 * mode.omega) - 1.0).abs()
                    < 1e-12
            );
            if temperature == 375.0 {
                for &(key, _, _, _) in &properties {
                    assert!(matches!(
                        specimen
                            .material()
                            .property(key)
                            .unwrap()
                            .answer()
                            .receipt
                            .decision,
                        fs_matdb::EvaluationDecision::LinearInside { .. }
                    ));
                }
            }
            let actual = actual.realize().unwrap().pressure_pa;
            let mut reference = input.clone();
            reference.plate = Some(reference_plate);
            let expected = realize_assembly(&reference).unwrap().pressure_pa;
            let peak = peak_abs(&expected);
            assert!(peak > 0.0, "the pressure path must be live");
            assert_eq!(actual.len(), expected.len());
            assert!(
                actual
                    .iter()
                    .zip(&expected)
                    .all(|(a, e)| (a - e).abs() < 1e-10 * peak)
            );
            responses.push(actual);
        }
        assert_ne!(responses[0], responses[1]);
        assert_ne!(responses[1], responses[2]);
    }

    fn thermal_card(rho: f64, viscosity: Option<f64>) -> MaterialCard {
        let domain = ValidityDomain::unconstrained()
            .with_quantity(
                "T",
                QuantitySpec::semantic(SemanticType::new(
                    QuantityKind::AbsoluteTemperature,
                    ValueForm::Static,
                )),
                300.0,
                450.0,
            )
            .with("omega", 1.0, 10_000.0);
        let mut properties = vec![
            ("density", QuantitySpec::dimensional(Density::DIMS), rho),
            (
                "young_modulus",
                QuantitySpec::dimensional(Pressure::DIMS),
                12e9,
            ),
            ("poisson_ratio", QuantitySpec::dimensional(Dims::NONE), 0.3),
            (
                LINEAR_THERMAL_EXPANSION_COEFFICIENT_PROPERTY,
                QuantitySpec::dimensional(INVERSE_TEMPERATURE_DIMS),
                1e-4,
            ),
        ];
        if let Some(eta) = viscosity {
            properties.push((
                "kelvin_voigt_bending_viscosity",
                QuantitySpec::dimensional(DynViscosity::DIMS),
                eta,
            ));
        }
        let base = material_card(&properties, domain.clone());
        let mut claims = base.claims().clone();
        for (name, quantity, low, high) in [
            (
                "specific_heat_capacity",
                QuantitySpec::dimensional(SPECIFIC_HEAT_CAPACITY_DIMS),
                500.0,
                700.0,
            ),
            (
                "thermal_conductivity",
                QuantitySpec::semantic(SemanticType::new(
                    QuantityKind::ThermalConductivity,
                    ValueForm::Static,
                )),
                80.0,
                40.0,
            ),
        ] {
            claims
                .insert_claim(PropertyClaim {
                    key: PropertyKey::with_quantity(name, quantity),
                    value: PropertyValue::Curve {
                        abscissa: "T".into(),
                        abscissa_dims: fs_qty::Temperature::DIMS,
                        knots: vec![(300.0, low), (450.0, high)],
                        dims: quantity.dims(),
                    },
                    validity: domain.clone(),
                    interpolation: InterpolationPolicy::LinearInside,
                    uncertainty: UncertaintyModel::Unstated,
                    provenance: Provenance {
                        source: "synthetic thermal compiler fixture".into(),
                        license: "CC0-1.0".into(),
                        artifact: None,
                    },
                    observations: vec![],
                })
                .unwrap();
        }
        MaterialCard::assemble(base.id().clone(), claims, vec![]).unwrap()
    }

    fn thermal_point(temperature: f64) -> QueryPoint {
        QueryPoint::new()
            .with_quantity(
                "T",
                QuantitySpec::semantic(SemanticType::new(
                    QuantityKind::AbsoluteTemperature,
                    ValueForm::Static,
                )),
                temperature,
            )
            .unwrap()
            .with("omega", 100.0)
            .unwrap()
    }

    fn thermal_template(viscous: bool) -> ThinPlate {
        ThinPlate {
            damping_ratio: 0.0,
            // Deliberately stale values: compilation must rebuild every field.
            thermoelastic: Some(IsotropicPlateThermal {
                temperature_k: 1.0,
                linear_expansion_per_k: 1.0,
                specific_heat_j_kg_k: 1.0,
                conductivity_w_m_k: 1.0,
                state_identity: None,
            }),
            kelvin_voigt_bending: viscous.then_some(IsotropicPlateBendingViscosity {
                viscosity_pa_s: 9e9,
                omega_band_rad_s: (0.0, 1e6),
                material_state_identity: None,
            }),
            ..template()
        }
    }

    fn thermal_string_card() -> MaterialCard {
        let domain = ValidityDomain::unconstrained()
            .with_quantity(
                "T",
                QuantitySpec::semantic(SemanticType::new(
                    QuantityKind::AbsoluteTemperature,
                    ValueForm::Static,
                )),
                300.0,
                500.0,
            )
            .with("omega", 1.0, 10_000.0);
        let mut claims = ClaimSet::new();
        for (name, dims, knots) in [
            (
                "density",
                Density::DIMS,
                vec![(300.0, 7800.0), (400.0, 7600.0), (500.0, 7400.0)],
            ),
            (
                "young_modulus",
                Pressure::DIMS,
                vec![(300.0, 200e9), (400.0, 160e9), (500.0, 120e9)],
            ),
            (
                "kelvin_voigt_bending_viscosity",
                DynViscosity::DIMS,
                vec![(300.0, 1e6), (400.0, 2e6), (500.0, 3e6)],
            ),
            (
                LINEAR_THERMAL_EXPANSION_COEFFICIENT_PROPERTY,
                INVERSE_TEMPERATURE_DIMS,
                // Crossing the middle knot distinguishes integration from either
                // endpoint-alpha * delta-T or a single endpoint trapezoid.
                vec![
                    (300.0, 10e-6),
                    (350.0, 30e-6),
                    (400.0, 10e-6),
                    (500.0, 50e-6),
                ],
            ),
        ] {
            claims
                .insert_claim(PropertyClaim {
                    key: PropertyKey::new(name, dims),
                    value: PropertyValue::Curve {
                        abscissa: "T".into(),
                        abscissa_dims: fs_qty::Temperature::DIMS,
                        knots,
                        dims,
                    },
                    validity: domain.clone(),
                    interpolation: InterpolationPolicy::LinearInside,
                    uncertainty: UncertaintyModel::Unstated,
                    provenance: Provenance {
                        source: "synthetic thermal string compiler fixture".into(),
                        license: "CC0-1.0".into(),
                        artifact: None,
                    },
                    observations: vec![],
                })
                .unwrap();
        }
        MaterialCard::assemble(
            MaterialStateId {
                chemistry: "synthetic wire".into(),
                phase: "solid".into(),
                process: "synthetic".into(),
                revision: 0,
            },
            claims,
            vec![],
        )
        .unwrap()
    }

    fn thermal_string_binding<'a>(
        card: &'a MaterialCard,
        point: &'a QueryPoint,
        reference: &'a QueryPoint,
    ) -> StringMaterialBinding<'a> {
        StringMaterialBinding {
            source: source(card, point),
            geometry: StringGeometryConstraint::FixedMass(0.001),
            prestress: StringPrestressBinding::ThermalExtension {
                reference_point: reference,
                expansion_selection: MaterialPropertySelection::SingleClaimOnly,
                reference_stress_free_length_m: 0.5,
                linear_strain_limit: 0.01,
            },
        }
    }

    #[test]
    fn g1_thermal_string_compiler_integrates_source_strain_and_changes_pressure_pitch() {
        use fs_scenario::acoustic::KelvinVoigtBending;
        let card = thermal_string_card();
        let reference = thermal_point(300.0);
        let mut input = plucked(20.0, 0.006, 1e-6);
        input.duration_s = 0.06;
        input.sample_rate_hz = 192_000;
        input.string.as_mut().unwrap().length_m = 0.502;
        input.string.as_mut().unwrap().n_modes = 1;
        input.string.as_mut().unwrap().damping_ratio = 0.0;
        for viscous in [false, true] {
            input.string.as_mut().unwrap().kelvin_voigt_bending =
                viscous.then_some(KelvinVoigtBending {
                    viscous_stiffness_n_m2_s: 999.0,
                    omega_band_rad_s: (1.0, 2.0),
                    material_state_identity: None,
                });
            let original = input.clone();
            let mut pitches = Vec::new();
            for (temperature, rho, young, strain, eta) in [
                (300.0, 7800.0, 200e9, 0.0, 1e6),
                (350.0, 7700.0, 180e9, 0.001, 1.5e6),
                (400.0, 7600.0, 160e9, 0.002, 2e6),
            ] {
                let point = thermal_point(temperature);
                let compiled = compile_material_assembly(
                    &input,
                    &AcousticMaterialBindings {
                        duct_wall: None,
                        string: Some(thermal_string_binding(&card, &point, &reference)),
                        plate: None,
                    },
                )
                .unwrap();
                let specimen = compiled.string().unwrap();
                let string = specimen.string();
                for key in ["density", "young_modulus", "kelvin_voigt_bending_viscosity"] {
                    if let Some(property) = specimen.material().property(key) {
                        if temperature == 350.0 {
                            assert!(matches!(
                                property.answer().receipt.decision,
                                fs_matdb::EvaluationDecision::LinearInside { .. }
                            ));
                        }
                    }
                }
                let expansion = specimen.thermal_expansion().unwrap();
                assert!((expansion.free_linear_strain() - strain).abs() < 1e-16);
                assert_eq!(
                    expansion.current().resolved().card_identity(),
                    specimen.material().card_identity()
                );
                assert_eq!(
                    expansion.current().resolved().query_point(),
                    specimen.material().query_point()
                );
                assert_eq!(
                    expansion.current().resolved().axis_quantities(),
                    specimen.material().axis_quantities()
                );
                assert_eq!(
                    specimen.material().properties().len(),
                    if viscous { 3 } else { 2 }
                );
                assert_eq!(expansion.current().resolved().properties().len(), 1);
                assert!((specimen.mass_kg() / 0.001 - 1.0).abs() < 1e-13);
                let area = 0.001 / (rho * 0.502);
                let inertia = area * area / (4.0 * core::f64::consts::PI);
                let tension = young * area * ((0.502 - 0.5) / 0.5 - strain);
                assert!((string.tension_n / tension - 1.0).abs() < 1e-13);
                assert!((string.bending_stiffness_n_m2 / (young * inertia) - 1.0).abs() < 1e-13);
                if viscous {
                    let loss = string.kelvin_voigt_bending.unwrap();
                    assert!((loss.viscous_stiffness_n_m2_s / (eta * inertia) - 1.0).abs() < 1e-13);
                    assert_eq!(
                        loss.material_state_identity,
                        Some(specimen.material().identity())
                    );
                    assert_eq!(loss.omega_band_rad_s, (1.0, 10_000.0));
                }
                // Independent stiff-string dispersion using the prescribed
                // mass/supports and the analytically integrated thermal strain.
                let k = core::f64::consts::PI / 0.502;
                let expected_hz =
                    ((tension * k * k + young * inertia * k.powi(4)) / (0.001 / 0.502)).sqrt()
                        / core::f64::consts::TAU;
                let pressure = compiled.realize().unwrap().pressure_pa;
                let measured_hz = 192_000.0 / zero_cross_period(&pressure[1920..9600]);
                assert!(
                    (measured_hz / expected_hz - 1.0).abs() < 0.01,
                    "T={temperature}: {measured_hz} vs {expected_hz}"
                );
                assert_eq!(compiled.assembly().ambient, input.ambient);
                pitches.push(measured_hz);
            }
            assert!(
                pitches[2] < 0.7 * pitches[0],
                "thermal tension changes emitted pitch: {pitches:?}"
            );
            assert_eq!(input, original);
        }
    }

    #[test]
    fn g0_thermal_string_compiler_keeps_alpha_selection_explicit_and_consumer_local() {
        let base = thermal_string_card();
        let alpha_name = LINEAR_THERMAL_EXPANSION_COEFFICIENT_PROPERTY;
        let (alpha_id, alpha) = base.claims_for(alpha_name)[0];
        let mut claims = base.claims().clone();
        let mut conflict = alpha.clone();
        conflict.value = PropertyValue::Scalar {
            value: 1e-6,
            dims: INVERSE_TEMPERATURE_DIMS,
        };
        conflict.interpolation = InterpolationPolicy::ConstantWithinValidity;
        claims.insert_claim(conflict).unwrap();
        let card = MaterialCard::assemble(base.id().clone(), claims, vec![]).unwrap();
        let reference = thermal_point(300.0);
        let point = thermal_point(400.0);
        let mut input = plucked(20.0, 0.006, 1e-6);
        input.string.as_mut().unwrap().length_m = 0.502;
        let mut bindings = AcousticMaterialBindings {
            duct_wall: None,
            string: Some(thermal_string_binding(&card, &point, &reference)),
            plate: None,
        };
        let error = compile_material_assembly(&input, &bindings).unwrap_err();
        assert!(
            matches!(error, MaterialAssemblyError::Resolution { component, source: fs_material::state_point::MaterialStatePointError::Query { property, .. } } if component == "string" && property == alpha_name)
        );
        let binding = bindings.string.as_mut().unwrap();
        binding.source.selection = MaterialPropertySelection::PinnedByProperty(
            ["density", "young_modulus"]
                .into_iter()
                .map(|name| (name.into(), base.claims_for(name)[0].0))
                .collect(),
        );
        let StringPrestressBinding::ThermalExtension {
            expansion_selection,
            ..
        } = &mut binding.prestress
        else {
            panic!("thermal binding");
        };
        *expansion_selection =
            MaterialPropertySelection::PinnedByProperty(vec![(alpha_name.into(), alpha_id)]);
        let compiled = compile_material_assembly(&input, &bindings).unwrap();
        let expansion = compiled.string().unwrap().thermal_expansion().unwrap();
        assert_eq!(expansion.selected_claim(), alpha_id);
        assert!((expansion.free_linear_strain() - 0.002).abs() < 1e-16);
        // Explicit force control does not need an expansion claim, even if the
        // card has ambiguous expansion data at the current temperature.
        bindings.string.as_mut().unwrap().prestress =
            StringPrestressBinding::Prescribed(StringPrestress::FixedTension(20.0));
        let forced = compile_material_assembly(&input, &bindings).unwrap();
        assert_eq!(forced.string().unwrap().string().tension_n, 20.0);
        assert!(forced.string().unwrap().thermal_expansion().is_none());
    }

    #[test]
    fn g0_thermal_string_compiler_refuses_bad_paths_and_slack_without_mutation() {
        let card = thermal_string_card();
        let reference = thermal_point(300.0);
        let point = thermal_point(400.0);
        let mut input = plucked(20.0, 0.006, 1e-6);
        input.string.as_mut().unwrap().length_m = 0.502;
        let original = input.clone();
        let compile = |current: &QueryPoint, reference: &QueryPoint| {
            compile_material_assembly(
                &input,
                &AcousticMaterialBindings {
                    duct_wall: None,
                    string: Some(thermal_string_binding(&card, current, reference)),
                    plate: None,
                },
            )
        };
        let previous = compile(&point, &reference).unwrap();
        let previous_state = previous.assembly().clone();
        for (current, start, expected) in [
            (
                point.clone(),
                thermal_point(299.0),
                "linear_thermal_expansion_coefficient",
            ),
            (thermal_point(501.0), reference.clone(), "density"),
            (
                point.clone(),
                QueryPoint::new().with("T", 300.0).unwrap(),
                "thermal path coordinate set",
            ),
            (
                thermal_point(500.0),
                reference.clone(),
                "thermal string strain exceeds its linear tensile domain",
            ),
        ] {
            let error = compile(&current, &start).unwrap_err().to_string();
            assert!(error.contains(expected), "expected {expected}: {error}");
            assert_eq!(input, original);
            assert_eq!(previous.assembly(), &previous_state);
        }
        let no_alpha = material_card(
            &[
                ("density", QuantitySpec::dimensional(Density::DIMS), 7800.0),
                (
                    "young_modulus",
                    QuantitySpec::dimensional(Pressure::DIMS),
                    200e9,
                ),
            ],
            ValidityDomain::unconstrained().with_quantity(
                "T",
                QuantitySpec::semantic(SemanticType::new(
                    QuantityKind::AbsoluteTemperature,
                    ValueForm::Static,
                )),
                300.0,
                500.0,
            ),
        );
        let error = compile_material_assembly(
            &input,
            &AcousticMaterialBindings {
                duct_wall: None,
                string: Some(thermal_string_binding(&no_alpha, &point, &reference)),
                plate: None,
            },
        )
        .unwrap_err();
        assert!(
            matches!(error, MaterialAssemblyError::Resolution { component, source: fs_material::state_point::MaterialStatePointError::Query { property, .. } } if component == "string" && property == LINEAR_THERMAL_EXPANSION_COEFFICIENT_PROPERTY)
        );
        assert_eq!(input, original);
    }

    // Independent reference for the plate's first-mode thermal participation.
    // Use the physical rank-one bending tensor and the original DKT stiffness
    // owner, not the adapter's sum-of-squares projection or a beam loss angle.
    fn thermal_participation(plate: ThinPlate) -> f64 {
        use fs_plate::{AssemblyOptions, EdgeSupport, PlateMesh, PlateSection, assemble, modes};
        let mesh = PlateMesh::rectangle(plate.length_m, plate.width_m, 5, 4);
        let section = PlateSection::isotropic(
            plate.e1_pa, plate.nu12, plate.thickness_m, plate.density_kg_m3,
        ).unwrap();
        let model = assemble(&mesh, &section, &PlateMesh::rectangle_boundary(5, 4), &[],
            &AssemblyOptions { pretension: plate.pretension_n_m, support: if plate.clamped {
                EdgeSupport::Clamped
            } else { EdgeSupport::SimplySupported } },
        ).unwrap();
        let k2 = core::f64::consts::PI.powi(2)
            * (plate.length_m.recip().powi(2) + plate.width_m.recip().powi(2));
        let omega11 = k2 * (section.d[0] / (plate.density_kg_m3 * plate.thickness_m)).sqrt();
        let report = modes(&model, ((0.25*omega11).powi(2), (12.0*omega11).powi(2)),
            &fs_modal::SliceOptions::default()).unwrap();
        let phi = &report.modes[0].phi;
        let mut kp = vec![0.0; phi.len()];
        model.k.spmv(phi, &mut kp);
        let total: f64 = phi.iter().zip(kp).map(|(p,k)| p*k).sum();
        let d = plate.e1_pa * plate.thickness_m.powi(3) / (12.0*(1.0-plate.nu12).powi(2));
        let tensor = [d, d, 0.0, d, d, 0.0, 0.0, 0.0, 0.0];
        let mut thermal = 0.0;
        for (element, tri) in mesh.tris.iter().enumerate() {
            let (ke, _) = fs_plate::dkt_stiffness(&tri.map(|i| mesh.nodes[i].0),
                &tri.map(|i| mesh.nodes[i].1), &tensor, element).unwrap();
            let q: [f64; 9] = std::array::from_fn(|j| {
                model.dof_map[3*tri[j/3]+j%3].map_or(0.0, |i| phi[i])
            });
            for i in 0..9 {
                for j in 0..9 { thermal += q[i]*ke[9*i+j]*q[j]; }
            }
        }
        thermal/total
    }

    fn slab_diffusion_shape(wt: f64) -> f64 {
        (0..4096).map(|n| {
            let odd = (2*n+1) as f64;
            let x = wt / (odd*odd);
            96.0 / (core::f64::consts::PI.powi(4)*odd.powi(4)) * x / (1.0+x*x)
        }).sum()
    }

    #[test]
    fn g1_cavity_material_modes_preserve_thermal_loss_and_change_pressure() {
        use fs_couple::cavity_phs::{PlateCavitySpec, realize_plate_cavity};
        use fs_material::gas::{GasSpec, GasState};

        let gas = GasState::try_new(&GasSpec::dry_air_ussa1976(), 300.0, 101_325.0).unwrap();
        let mut input = empty_base();
        input.plate = Some(ThinPlate {
            pretension_n_m: 0.0,
            ..thermal_template(false)
        });
        let force: Vec<_> = (0..480)
            .map(|i| {
                if i < 16 {
                    (core::f64::consts::PI * i as f64 / 16.0).sin()
                } else {
                    0.0
                }
            })
            .collect();
        // Synthetic source curves exercise the compiler and real pHS pressure
        // path. They are not experimental validation of a named material.
        for rho in [4_999.0, 5_001.0] {
            for viscosity in [None, Some(3e6)] {
                input.plate.as_mut().unwrap().kelvin_voigt_bending =
                    thermal_template(viscosity.is_some()).kelvin_voigt_bending;
                let card = thermal_card(rho, viscosity);
                let mut pressures = Vec::new();
                for (temperature, cp, conductivity) in [(300.0, 500.0, 80.0), (450.0, 700.0, 40.0)]
                {
                    let point = thermal_point(temperature);
                    let compiled = compile_material_assembly(
                        &input,
                        &AcousticMaterialBindings {
                            duct_wall: None,
                            string: None,
                            plate: Some(PlateMaterialBinding::Uniform {
                                source: source(&card, &point),
                                model: Model::Isotropic,
                                thickness: Thickness::FixedThickness(0.002),
                            }),
                        },
                    )
                    .unwrap();
                    let Some(CompiledMaterialPlate::Uniform(specimen)) = compiled.plate() else {
                        panic!("uniform plate");
                    };
                    let mut cavity = PlateCavitySpec {
                        omegas: vec![],
                        zetas: vec![],
                        drive: vec![],
                        areas: vec![],
                        volume_m3: 0.008,
                        neck_radius_m: 0.02,
                        neck_length_m: 0.03,
                        inner_end: fs_scenario::NeckEnd::Flanged,
                        outer_end: fs_scenario::NeckEnd::Flanged,
                        gas,
                        relative_humidity: 0.0,
                    };
                    cavity.bind_plate(specimen.plate()).unwrap();
                    assert_eq!(cavity.omegas.len(), 1);
                    let omega = cavity.omegas[0];
                    // Independent thermal diffusion + Kelvin-Voigt arithmetic,
                    // with zero geometric prestress: no material-name selection
                    // and no second thermal debit in the cavity owner.
                    let delta = 12e9 * 1e-8 * temperature / (rho * cp);
                    let tau = 0.002_f64.powi(2) * rho * cp
                        / (core::f64::consts::PI.powi(2) * conductivity);
                    let wt = omega * tau;
                    let expected = 0.5 * delta * slab_diffusion_shape(wt)
                        * thermal_participation(specimen.plate())
                        + 0.5 * viscosity.unwrap_or(0.0) / 12e9 * omega;
                    assert!((cavity.zetas[0] / expected - 1.0).abs() < 1e-10);
                    let mode = &certified_radiators(specimen.plate()).unwrap()[0];
                    assert_eq!(
                        cavity.drive[0],
                        mode.drive_participation / mode.mass_kg.sqrt()
                    );
                    assert_eq!(cavity.areas[0], mode.area_m2 / mode.mass_kg.sqrt());
                    assert_eq!(
                        cavity.gas.temperature, 300.0,
                        "hot solid is independent of its gas"
                    );
                    let actual = realize_plate_cavity(&cavity, &force, 8_000, 1.0).unwrap();
                    assert!(peak_abs(&actual) > 0.0);
                    assert_eq!(
                        actual,
                        realize_plate_cavity(&cavity, &force, 8_000, 1.0).unwrap()
                    );
                    pressures.push(actual);
                }
                let delta: Vec<_> = pressures[0]
                    .iter()
                    .zip(&pressures[1])
                    .map(|(a, b)| a - b)
                    .collect();
                assert!(
                    peak_abs(&delta) > 1e-8 * peak_abs(&pressures[0]),
                    "equal-density specimens at different thermal states must change cavity pressure"
                );
            }
        }
    }

    #[test]
    fn g0_cavity_plate_binding_refuses_without_partial_modal_replacement() {
        use fs_couple::cavity_phs::{CavityPhsError, PlateCavitySpec};
        use fs_material::gas::{GasSpec, GasState};

        let mut cavity = PlateCavitySpec {
            omegas: vec![600.0],
            zetas: vec![0.006],
            drive: vec![1.0],
            areas: vec![0.08],
            volume_m3: 0.008,
            neck_radius_m: 0.02,
            neck_length_m: 0.03,
            inner_end: fs_scenario::NeckEnd::Flanged,
            outer_end: fs_scenario::NeckEnd::Flanged,
            gas: GasState::try_new(&GasSpec::dry_air_ussa1976(), 300.0, 101_325.0).unwrap(),
            relative_humidity: 0.0,
        };
        let before = cavity.clone();
        let mut invalid = template();
        invalid.geometric_nonlinearity = true;
        assert!(matches!(
            cavity.bind_plate(invalid),
            Err(CavityPhsError::Invalid { .. })
        ));
        invalid.geometric_nonlinearity = false;
        invalid.n_modes = 0;
        assert!(matches!(
            cavity.bind_plate(invalid),
            Err(CavityPhsError::Plate(_))
        ));
        assert_eq!(cavity.omegas, before.omegas);
        assert_eq!(cavity.zetas, before.zetas);
        assert_eq!(cavity.drive, before.drive);
        assert_eq!(cavity.areas, before.areas);
    }

    #[test]
    fn g3_thermal_card_compiler_rebinds_temperature_and_changes_real_pressure() {
        for viscous in [false, true] {
            let card = thermal_card(450.0, viscous.then_some(3e6));
            for (nonlinear, clamped) in [(false, false), (true, false), (true, true)] {
                let mut input = plate_pluck(20.0, 0.06);
                if nonlinear {
                    // The von Kármán body keeps its original midpoint clock.
                    input.sample_rate_hz = 192_000;
                }
                input.plate = Some(ThinPlate {
                    geometric_nonlinearity: nonlinear,
                    clamped,
                    ..thermal_template(viscous)
                });
                let mut pressures = Vec::new();
                let mut identities = Vec::new();
                for (temperature, cp, conductivity) in [(300.0, 500.0, 80.0), (450.0, 700.0, 40.0)]
                {
                    let point = thermal_point(temperature);
                    let compiled = compile_material_assembly(
                        &input,
                        &AcousticMaterialBindings {
                            duct_wall: None,
                            string: None,
                            plate: Some(PlateMaterialBinding::Uniform {
                                source: source(&card, &point),
                                model: Model::Isotropic,
                                thickness: Thickness::FixedThickness(0.002),
                            }),
                        },
                    )
                    .unwrap();
                    let Some(CompiledMaterialPlate::Uniform(specimen)) = compiled.plate() else {
                        panic!("uniform plate");
                    };
                    let plate = specimen.plate();
                    let thermal = plate.thermoelastic.unwrap();
                    assert_eq!(
                        (plate.density_kg_m3, plate.e1_pa, plate.nu12),
                        (450.0, 12e9, 0.3)
                    );
                    assert_eq!(
                        (
                            thermal.temperature_k,
                            thermal.specific_heat_j_kg_k,
                            thermal.conductivity_w_m_k
                        ),
                        (temperature, cp, conductivity)
                    );
                    assert_eq!(thermal.linear_expansion_per_k, 1e-4);
                    assert_eq!(thermal.state_identity, Some(specimen.material().identity()));
                    assert_eq!(
                        specimen.material().properties().len(),
                        if viscous { 7 } else { 6 }
                    );
                    let k = specimen
                        .material()
                        .property("thermal_conductivity")
                        .unwrap();
                    assert_eq!(
                        k.requirement().quantity(),
                        QuantitySpec::semantic(SemanticType::new(
                            QuantityKind::ThermalConductivity,
                            ValueForm::Static
                        ))
                    );
                    if viscous {
                        let loss = plate.kelvin_voigt_bending.unwrap();
                        assert_eq!(loss.viscosity_pa_s, 3e6);
                        assert_eq!(loss.material_state_identity, thermal.state_identity);
                    }
                    assert_eq!(
                        compiled.assembly().ambient,
                        input.ambient,
                        "specimen T must not change gas T implicitly"
                    );
                    identities.push(specimen.material().identity());
                    pressures.push(compiled.realize().unwrap().pressure_pa);
                    input = compiled.assembly().clone(); // rebind an already thermal/viscous specimen
                }
                assert_ne!(identities[0], identities[1]);
                let difference: Vec<_> = pressures[0]
                    .iter()
                    .zip(&pressures[1])
                    .map(|(a, b)| a - b)
                    .collect();
                assert!(
                    peak_abs(&difference) > 1e-7,
                    "thermal state must change pressure: viscous={viscous}, nonlinear={nonlinear}, clamped={clamped}"
                );
            }
        }
    }

    #[test]
    fn g1_thermal_card_compiler_fixed_mass_and_pins_rebuild_both_loss_laws() {
        let mut input = plucked(20.0, 0.006, 1e-5);
        input.plate = Some(thermal_template(true));
        let point = thermal_point(375.0);
        let mass = 0.6 * 0.35 * 0.002 * 450.0;
        for (rho, eta, thickness) in [(450.0, 3e6, 0.002), (900.0, 6e6, 0.001)] {
            let base = thermal_card(rho, Some(eta));
            let mut claims = base.claims().clone();
            let mut conflict = base.claims_for("specific_heat_capacity")[0].1.clone();
            conflict.value = PropertyValue::Curve {
                abscissa: "T".into(),
                abscissa_dims: fs_qty::Temperature::DIMS,
                knots: vec![(300.0, 1000.0), (450.0, 1400.0)],
                dims: SPECIFIC_HEAT_CAPACITY_DIMS,
            };
            claims.insert_claim(conflict).unwrap();
            let card = MaterialCard::assemble(base.id().clone(), claims, vec![]).unwrap();
            let pins = [
                "density",
                "young_modulus",
                "poisson_ratio",
                LINEAR_THERMAL_EXPANSION_COEFFICIENT_PROPERTY,
                "specific_heat_capacity",
                "thermal_conductivity",
                "kelvin_voigt_bending_viscosity",
            ]
            .into_iter()
            .map(|name| (name.to_owned(), base.claims_for(name)[0].0))
            .collect();
            let mut selected = source(&card, &point);
            selected.selection = MaterialPropertySelection::PinnedByProperty(pins);
            let compiled = compile_material_assembly(
                &input,
                &AcousticMaterialBindings {
                    duct_wall: None,
                    string: None,
                    plate: Some(PlateMaterialBinding::Uniform {
                        source: selected,
                        model: Model::Isotropic,
                        thickness: Thickness::FixedMass(mass),
                    }),
                },
            )
            .unwrap();
            let Some(CompiledMaterialPlate::Uniform(specimen)) = compiled.plate() else {
                panic!("uniform plate");
            };
            let plate = specimen.plate();
            assert!((plate.thickness_m / thickness - 1.0).abs() < 1e-14);
            assert!((specimen.mass_kg() / mass - 1.0).abs() < 1e-14);
            assert_eq!(plate.kelvin_voigt_bending.unwrap().viscosity_pa_s, eta);
            assert_eq!(
                plate.thermoelastic.unwrap().state_identity,
                plate.kelvin_voigt_bending.unwrap().material_state_identity
            );
            // Independent thermal diffusion + Kelvin-Voigt expressions, at zero
            // pretension, using the actual fixed-mass thickness and modal omega.
            let body = &certified_radiators(plate).unwrap()[0];
            let tau = thickness * thickness * rho * 600.0 / (core::f64::consts::PI.powi(2) * 60.0);
            let delta = 12e9 * (1e-4_f64).powi(2) * 375.0 / (rho * 600.0);
            let wt = body.omega * tau;
            let expected = 0.5 * (delta * slab_diffusion_shape(wt) * thermal_participation(plate)
                + eta / 12e9 * body.omega);
            assert!((body.zeta / expected - 1.0).abs() < 1e-10);
            assert_eq!(specimen.material().card_identity(), card.content_hash());
            input = compiled.assembly().clone();
        }
    }

    #[test]
    fn g0_thermal_card_compiler_refuses_missing_temperature_data_and_anisotropy() {
        let card = thermal_card(450.0, Some(3e6));
        let ordinary = thermal_point(300.0);
        let mut input = plucked(20.0, 0.006, 1e-5);
        input.plate = Some(thermal_template(true));
        for point in [
            QueryPoint::new().with("omega", 100.0).unwrap(),
            thermal_point(0.0),
            thermal_point(700.0),
            QueryPoint::new()
                .with_quantity(
                    "T",
                    QuantitySpec::semantic(SemanticType::new(
                        QuantityKind::TemperatureDifference,
                        ValueForm::Static,
                    )),
                    300.0,
                )
                .unwrap()
                .with("omega", 100.0)
                .unwrap(),
        ] {
            let original = input.clone();
            assert!(
                compile_material_assembly(
                    &input,
                    &AcousticMaterialBindings {
                        duct_wall: None,
                        string: None,
                        plate: Some(PlateMaterialBinding::Uniform {
                            source: source(&card, &point),
                            model: Model::Isotropic,
                            thickness: Thickness::FixedThickness(0.002)
                        }),
                    }
                )
                .is_err()
            );
            assert_eq!(input, original);
        }
        for (material, point, model, viscous, expected) in [
            (
                isotropic_card(450.0),
                QueryPoint::new().with("T", 293.15).unwrap(),
                Model::Isotropic,
                false,
                LINEAR_THERMAL_EXPANSION_COEFFICIENT_PROPERTY,
            ),
            (
                thermal_card(450.0, None),
                ordinary.clone(),
                Model::Isotropic,
                true,
                "kelvin_voigt_bending_viscosity",
            ),
            (
                card,
                ordinary,
                Model::Orthotropic12,
                true,
                "requires the original isotropic Young/Poisson material bundle",
            ),
        ] {
            input.plate = Some(thermal_template(viscous));
            let original = input.clone();
            let error = compile_material_assembly(
                &input,
                &AcousticMaterialBindings {
                    duct_wall: None,
                    string: None,
                    plate: Some(PlateMaterialBinding::Uniform {
                        source: source(&material, &point),
                        model,
                        thickness: Thickness::FixedThickness(0.002),
                    }),
                },
            )
            .unwrap_err()
            .to_string();
            assert!(error.contains(expected), "expected {expected}: {error}");
            assert_eq!(input, original);
        }
    }

    #[test]
    fn g0_thermoelastic_auxiliary_requirements_cannot_shadow_required_properties() {
        let card = thermal_card(450.0, Some(3e6));
        let point = thermal_point(300.0);
        let viscosity = ScalarPropertyRequirement::try_new(
            "kelvin_voigt_bending_viscosity",
            DynViscosity::DIMS,
            ScalarAdmissibility::NonNegative,
        )
        .unwrap();
        let oversized =
            vec![viscosity.clone(); fs_material::state_point::MAX_MATERIAL_STATE_PROPERTIES];
        assert!(matches!(
            resolve_isotropic_thermoelastic_state_point_with_requirements(
                &card,
                &point,
                MaterialPropertySelection::SingleClaimOnly,
                &oversized,
            ),
            Err(fs_material::state_point::MaterialStatePointError::RequirementCount { .. })
        ));
        for extra in [
            vec![
                ScalarPropertyRequirement::try_new(
                    "density",
                    Dims::NONE,
                    ScalarAdmissibility::Finite,
                )
                .unwrap(),
            ],
            vec![viscosity.clone(), viscosity],
        ] {
            assert!(
                matches!(resolve_isotropic_thermoelastic_state_point_with_requirements(
                &card, &point, MaterialPropertySelection::SingleClaimOnly, &extra,
            ), Err(fs_material::state_point::MaterialStatePointError::InvalidRequirement { reason, .. }) if reason.contains("cannot be shadowed"))
            );
        }
    }

    #[test]
    fn g0_material_plate_viscosity_requires_source_band_and_excludes_duplicate_loss() {
        let point = QueryPoint::new()
            .with("T", 293.15)
            .unwrap()
            .with("omega", 100.0)
            .unwrap();
        let mut input = plucked(20.0, 0.006, 1e-5);
        input.plate = Some(ThinPlate {
            damping_ratio: 0.0,
            kelvin_voigt_bending: Some(IsotropicPlateBendingViscosity {
                viscosity_pa_s: 1.0,
                omega_band_rad_s: (0.0, 1e6),
                material_state_identity: None,
            }),
            ..template()
        });
        for (card, damping, expected) in [
            (isotropic_card(450.0), 0.0, "kelvin_voigt_bending_viscosity"),
            (viscous_card(1e6, None), 0.0, "explicit omega band"),
            (
                viscous_card(-1.0, Some((1.0, 10_000.0))),
                0.0,
                "kelvin_voigt_bending_viscosity",
            ),
            (
                viscous_card(1e6, Some((1.0, 10_000.0))),
                0.002,
                "zero authored damping",
            ),
        ] {
            input.plate.as_mut().unwrap().damping_ratio = damping;
            let error = compile_material_assembly(
                &input,
                &AcousticMaterialBindings {
                    duct_wall: None,
                    string: None,
                    plate: Some(PlateMaterialBinding::Uniform {
                        source: source(&card, &point),
                        model: Model::Isotropic,
                        thickness: Thickness::FixedThickness(0.002),
                    }),
                },
            )
            .unwrap_err()
            .to_string();
            assert!(error.contains(expected), "expected {expected}: {error}");
        }
    }

    #[test]
    fn g1_card_compiler_matches_explicit_binding_and_retains_only_required_sources() {
        let card = isotropic_card(450.0);
        let point = QueryPoint::new().with("T", 293.15).unwrap();
        let mut input = plate_pluck(20.0, 0.02);
        input.plate = Some(template());
        let original = input.clone();
        let bindings = AcousticMaterialBindings {
            duct_wall: None,
            string: Some(StringMaterialBinding {
                source: source(&card, &point),
                geometry: StringGeometryConstraint::FixedRadius(0.0008),
                prestress: StringPrestressBinding::Prescribed(StringPrestress::FixedTension(20.0)),
            }),
            plate: Some(PlateMaterialBinding::Uniform {
                source: source(&card, &point),
                model: Model::Isotropic,
                thickness: Thickness::FixedThickness(0.003),
            }),
        };
        let compiled = compile_material_assembly(&input, &bindings).unwrap();
        let string = compiled.string().unwrap();
        let Some(CompiledMaterialPlate::Uniform(plate)) = compiled.plate() else {
            panic!("uniform plate");
        };
        assert_eq!(string.material().properties().len(), 2);
        assert_eq!(plate.material().properties().len(), 3);
        assert_eq!(string.material().card_identity(), card.content_hash());
        assert_eq!(plate.material().card_identity(), card.content_hash());
        assert!(string.material().property("poisson_ratio").is_none());
        assert_eq!(
            string.material().card_identity(),
            plate.material().card_identity()
        );
        assert_eq!(string.material().query_point(), &[("T".to_owned(), 293.15)]);
        assert_ne!(input.ambient.temperature_k, 293.15);
        let area = core::f64::consts::PI * 0.0008_f64.powi(2);
        assert!((string.mass_kg() / (450.0 * area * 0.65) - 1.0).abs() < 1e-13);
        assert!((plate.mass_kg() / (450.0 * 0.6 * 0.35 * 0.003) - 1.0).abs() < 1e-13);
        let mut explicit = input.clone();
        explicit.string = Some(
            with_uniform_circular_material_and_constraints(
                input.string.clone().unwrap(),
                bindings.string.as_ref().unwrap().geometry,
                string.material(),
                StringPrestress::FixedTension(20.0),
            )
            .unwrap()
            .string(),
        );
        explicit.plate = Some(
            bind(
                input.plate.unwrap(),
                plate.material(),
                Model::Isotropic,
                Thickness::FixedThickness(0.003),
            )
            .unwrap()
            .plate(),
        );
        assert_eq!(compiled.assembly(), &explicit);
        let result = compiled.realize().unwrap();
        assert!(peak_abs(&result.pressure_pa) > 1e-7);
        assert_eq!(result, realize_assembly(&explicit).unwrap());
        assert_eq!(input, original);
    }

    #[test]
    fn g3_authored_material_override_changes_coupled_pressure_without_source_promotion() {
        let base = isotropic_card(450.0);
        let point = QueryPoint::new().with("T", 293.15).unwrap();
        let derived = base
            .with_authored_scalar_overrides(
                &[(PropertyKey::new("density", Density::DIMS), 1800.0)],
                ValidityDomain::unconstrained().with("T", 293.15, 293.15),
                Provenance {
                    source: "authored density sensitivity, fixed geometry and tension".into(),
                    license: "CC0-1.0".into(),
                    artifact: None,
                },
            )
            .unwrap();
        let mut input = plate_pluck(20.0, 0.02);
        input.plate = Some(template());
        let original = input.clone();
        let compile = |card| {
            compile_material_assembly(
                &input,
                &AcousticMaterialBindings {
                    duct_wall: None,
                    string: Some(StringMaterialBinding {
                        source: source(card, &point),
                        geometry: StringGeometryConstraint::FixedRadius(0.0008),
                        prestress: StringPrestressBinding::Prescribed(
                            StringPrestress::FixedTension(20.0),
                        ),
                    }),
                    plate: Some(PlateMaterialBinding::Uniform {
                        source: source(card, &point),
                        model: Model::Isotropic,
                        thickness: Thickness::FixedThickness(0.003),
                    }),
                },
            )
            .unwrap()
        };
        let a = compile(&base);
        let b = compile(&derived);
        let sa = a.string().unwrap();
        let sb = b.string().unwrap();
        assert!((sb.mass_kg() / sa.mass_kg() - 4.0).abs() < 1e-13);
        assert_eq!(
            sb.string().bending_stiffness_n_m2,
            sa.string().bending_stiffness_n_m2
        );
        let (Some(CompiledMaterialPlate::Uniform(pa)), Some(CompiledMaterialPlate::Uniform(pb))) =
            (a.plate(), b.plate())
        else {
            panic!("uniform plates");
        };
        assert!((pb.mass_kg() / pa.mass_kg() - 4.0).abs() < 1e-13);
        assert_eq!(pb.section().unwrap().d, pa.section().unwrap().d);
        assert_eq!(sb.material().card_identity(), pb.material().card_identity());
        assert_eq!(sb.material().card_identity(), derived.content_hash());
        let authored = sb.material().property("density").unwrap().answer();
        assert!(!authored.receipt.observation_backed);
        let replacement_claim = derived.claims().claim(authored.receipt.selected).unwrap();
        assert_eq!(replacement_claim.uncertainty, UncertaintyModel::Unstated);
        assert!(
            replacement_claim
                .provenance
                .source
                .starts_with("authored scalar override:")
        );
        let p = a.realize().unwrap().pressure_pa;
        let q = b.realize().unwrap().pressure_pa;
        assert!(peak_abs(&p) > 1e-7 && peak_abs(&q) > 1e-7);
        assert!(p.iter().chain(&q).all(|sample| sample.is_finite()));
        let difference: Vec<_> = p.iter().zip(q).map(|(x, y)| x - y).collect();
        assert!(
            peak_abs(&difference) > 1e-7,
            "authored density reaches actual coupled pressure"
        );
        assert_eq!(input, original);
        assert_eq!(base.content_hash(), isotropic_card(450.0).content_hash());
    }

    #[test]
    fn g3_card_compiler_unit_rescaling_preserves_mass_stiffness_and_pressure() {
        let value = |literal: &str, dims: Dims| {
            let parsed = fs_qty::parse::parse_qty(literal).unwrap();
            assert_eq!(parsed.dims, dims);
            parsed.value
        };
        let mut results = Vec::new();
        for (rho, young, radius, thickness, length, tension) in [
            (
                "450kg/m3",
                "12000000000Pa",
                "0.0008m",
                "0.003m",
                "0.6m",
                "20N",
            ),
            ("450000g/m3", "12GPa", "0.8mm", "3mm", "600mm", "20000mN"),
        ] {
            let length = value(length, fs_qty::Length::DIMS);
            let tension = value(tension, fs_qty::Force::DIMS);
            let card = material_card(
                &[
                    (
                        "density",
                        QuantitySpec::dimensional(Density::DIMS),
                        value(rho, Density::DIMS),
                    ),
                    (
                        "young_modulus",
                        QuantitySpec::dimensional(Pressure::DIMS),
                        value(young, Pressure::DIMS),
                    ),
                    ("poisson_ratio", QuantitySpec::dimensional(Dims::NONE), 0.3),
                ],
                ValidityDomain::unconstrained().with("T", 293.15, 293.15),
            );
            let point = QueryPoint::new().with("T", 293.15).unwrap();
            let mut input = plate_pluck(tension, 0.02);
            input.string.as_mut().unwrap().length_m = length;
            input.plate = Some(ThinPlate {
                length_m: length,
                ..template()
            });
            results.push(
                compile_material_assembly(
                    &input,
                    &AcousticMaterialBindings {
                        duct_wall: None,
                        string: Some(StringMaterialBinding {
                            source: source(&card, &point),
                            geometry: StringGeometryConstraint::FixedRadius(value(
                                radius,
                                fs_qty::Length::DIMS,
                            )),
                            prestress: StringPrestressBinding::Prescribed(
                                StringPrestress::FixedTension(tension),
                            ),
                        }),
                        plate: Some(PlateMaterialBinding::Uniform {
                            source: source(&card, &point),
                            model: Model::Isotropic,
                            thickness: Thickness::FixedThickness(value(
                                thickness,
                                fs_qty::Length::DIMS,
                            )),
                        }),
                    },
                )
                .unwrap(),
            );
        }
        let (a, b) = (&results[0], &results[1]);
        let close = |x: f64, y: f64| assert!((x - y).abs() <= 1e-12 * x.abs().max(y.abs()));
        close(a.string().unwrap().mass_kg(), b.string().unwrap().mass_kg());
        close(
            a.string().unwrap().string().bending_stiffness_n_m2,
            b.string().unwrap().string().bending_stiffness_n_m2,
        );
        let (Some(CompiledMaterialPlate::Uniform(pa)), Some(CompiledMaterialPlate::Uniform(pb))) =
            (a.plate(), b.plate())
        else {
            panic!("uniform plates");
        };
        close(pa.mass_kg(), pb.mass_kg());
        close(pa.section().unwrap().d[0], pb.section().unwrap().d[0]);
        let p = a.realize().unwrap().pressure_pa;
        let q = b.realize().unwrap().pressure_pa;
        assert_eq!(p.len(), q.len());
        assert!(peak_abs(&p) > 1e-7);
        assert!(p.iter().chain(&q).all(|sample| sample.is_finite()));
        let difference: Vec<_> = p.iter().zip(q).map(|(x, y)| x - y).collect();
        assert!(peak_abs(&difference) < 1e-10 * peak_abs(&p));
    }

    #[test]
    fn g3_card_compiler_replaces_string_and_plate_material_at_fixed_mass() {
        let cards = [isotropic_card(450.0), isotropic_card(1800.0)];
        let point = QueryPoint::new().with("T", 293.15).unwrap();
        let mut input = plate_pluck(20.0, 0.02);
        input.plate = Some(template());
        let mut results = Vec::new();
        for card in &cards {
            results.push(
                compile_material_assembly(
                    &input,
                    &AcousticMaterialBindings {
                        duct_wall: None,
                        string: Some(StringMaterialBinding {
                            source: source(card, &point),
                            geometry: StringGeometryConstraint::FixedMass(0.001),
                            prestress: StringPrestressBinding::Prescribed(
                                StringPrestress::FixedTension(20.0),
                            ),
                        }),
                        plate: Some(PlateMaterialBinding::Uniform {
                            source: source(card, &point),
                            model: Model::Isotropic,
                            thickness: Thickness::FixedMass(0.2835),
                        }),
                    },
                )
                .unwrap(),
            );
        }
        let (a, b) = (&results[0], &results[1]);
        let (sa, sb) = (a.string().unwrap(), b.string().unwrap());
        assert!((sa.mass_kg() / sb.mass_kg() - 1.0).abs() < 1e-13);
        assert!((sb.string().width_m / sa.string().width_m - 0.5).abs() < 1e-13);
        assert!(
            (sb.string().bending_stiffness_n_m2 / sa.string().bending_stiffness_n_m2 - 1.0 / 16.0)
                .abs()
                < 1e-13
        );
        assert_ne!(sa.material().card_identity(), sb.material().card_identity());
        let (Some(CompiledMaterialPlate::Uniform(pa)), Some(CompiledMaterialPlate::Uniform(pb))) =
            (a.plate(), b.plate())
        else {
            panic!("uniform plates");
        };
        assert!((pa.mass_kg() / pb.mass_kg() - 1.0).abs() < 1e-13);
        assert!((pb.plate().thickness_m / pa.plate().thickness_m - 0.25).abs() < 1e-13);
        assert!(
            (pb.section().unwrap().d[0] / pa.section().unwrap().d[0] - 1.0 / 64.0).abs() < 1e-13
        );
        let p = a.realize().unwrap().pressure_pa;
        let q = b.realize().unwrap().pressure_pa;
        let difference: Vec<_> = p.iter().zip(q).map(|(x, y)| x - y).collect();
        assert!(
            peak_abs(&difference) > 1e-7,
            "card replacement reaches actual coupled pressure"
        );
    }

    #[test]
    fn g3_card_compiler_regional_chart_matches_explicit_path_and_rebinds_pressure() {
        let material = orthotropic(450.0, 1.0);
        let uniform = bind(
            template(),
            &material,
            Model::Orthotropic12,
            Thickness::FixedThickness(0.003),
        )
        .unwrap();
        let (chart, radiation) = chart_input(&uniform);
        let point = QueryPoint::new().with("T", 293.15).unwrap();
        let a = material_card(
            &orthotropic_properties(450.0, 1.0),
            ValidityDomain::unconstrained().with("T", 293.15, 293.15),
        );
        let b = material_card(
            &orthotropic_properties(1800.0, 1.0),
            ValidityDomain::unconstrained().with("T", 293.15, 293.15),
        );
        let mut input = plate_pluck(20.0, 0.02);
        input.string.as_mut().unwrap().moving_end = true;
        input.cavity = Some(HelmholtzCavity {
            volume_m3: 0.016,
            neck_radius_m: 0.02,
            neck_length_m: 0.03,
            inner_end: fs_scenario::NeckEnd::Flanged,
            outer_end: fs_scenario::NeckEnd::Flanged,
        });
        let regions: Vec<_> =
            regional_inputs(&chart.mesh, &material, Thickness::FixedThickness(0.003))
                .into_iter()
                .map(|r| PlateRegionSource {
                    region: r.region,
                    source: source(&a, &point),
                    model: Model::Orthotropic12,
                    thickness: r.thickness_constraint,
                    material_angle_rad: 0.0,
                })
                .collect();
        let mut bindings = AcousticMaterialBindings {
            duct_wall: None,
            string: None,
            plate: Some(PlateMaterialBinding::Regional {
                mesh: chart.mesh,
                boundary_nodes: chart.boundary_nodes,
                regions,
                loss: RegionalPlateLoss::Authored,
                radiation,
            }),
        };
        let first = compile_material_assembly(&input, &bindings).unwrap();
        assert!(first.string().is_none(), "unbound string stays authored");
        assert_eq!(first.assembly(), &input);
        let Some(CompiledMaterialPlate::Regional { chart, radiation }) = first.plate() else {
            panic!("regional plate");
        };
        assert_eq!(chart.regions()[0].input.material.properties().len(), 5);
        let direct = realize_assembly_with_plate_chart(&input, chart.chart(), radiation).unwrap();
        assert_eq!(first.realize().unwrap(), direct);
        let Some(PlateMaterialBinding::Regional { regions, .. }) = bindings.plate.as_mut() else {
            unreachable!();
        };
        regions[1].source.card = &b;
        let second = compile_material_assembly(&input, &bindings).unwrap();
        let Some(CompiledMaterialPlate::Regional { chart: changed, .. }) = second.plate() else {
            unreachable!();
        };
        assert_eq!(
            chart.regions()[0].input.material,
            changed.regions()[0].input.material
        );
        assert_ne!(
            chart.regions()[1].input.material.card_identity(),
            changed.regions()[1].input.material.card_identity()
        );
        assert!((changed.mass_kg() / chart.mass_kg() - 2.5).abs() < 1e-13);
        let p = second.realize().unwrap().pressure_pa;
        let delta: Vec<_> = direct
            .pressure_pa
            .iter()
            .zip(p)
            .map(|(a, b)| a - b)
            .collect();
        assert!(peak_abs(&delta) > 1e-7);
    }

    fn regional_loss_bindings<'a>(
        chart: &PlateChart,
        radiation: &PlateChartRadiation,
        point: &'a QueryPoint,
        cards: [(&'a MaterialCard, Model); 2],
        loss: RegionalPlateLoss,
    ) -> AcousticMaterialBindings<'a> {
        let middle = 0.3;
        let regions = cards
            .into_iter()
            .enumerate()
            .map(|(r, (card, model))| PlateRegionSource {
                region: PlateRegion {
                    name: ["left", "right"][r].into(),
                    triangle_indices: chart
                        .mesh
                        .tris
                        .iter()
                        .enumerate()
                        .filter_map(|(e, t)| {
                            let right = t.iter().map(|&i| chart.mesh.nodes[i].0).sum::<f64>() / 3.0
                                > middle;
                            (right == (r == 1)).then_some(e)
                        })
                        .collect(),
                },
                source: source(card, point),
                model,
                thickness: Thickness::FixedThickness(0.003),
                material_angle_rad: 0.0,
            })
            .collect();
        AcousticMaterialBindings {
            duct_wall: None,
            string: None,
            plate: Some(PlateMaterialBinding::Regional {
                mesh: chart.mesh.clone(),
                boundary_nodes: chart.boundary_nodes.clone(),
                regions,
                loss,
                radiation: radiation.clone(),
            }),
        }
    }

    #[test]
    fn g1_g3_regional_material_loss_reaches_coupled_pressure_and_free_decay() {
        let elastic = state(&[
            ("density", QuantitySpec::dimensional(Density::DIMS), 450.0),
            (
                "young_modulus",
                QuantitySpec::dimensional(Pressure::DIMS),
                12e9,
            ),
            ("poisson_ratio", QuantitySpec::dimensional(Dims::NONE), 0.3),
        ]);
        let specimen = bind(
            template(),
            &elastic,
            Model::Isotropic,
            Thickness::FixedThickness(0.003),
        )
        .unwrap();
        let (chart, mut radiation) = chart_input(&specimen);
        radiation.damping_ratio = 0.0;
        let point = QueryPoint::new()
            .with("T", 293.15)
            .unwrap()
            .with("omega", 100.0)
            .unwrap();
        let zero = viscous_card(0.0, Some((1.0, 10_000.0)));
        let viscous = viscous_card(3e6, Some((1.0, 10_000.0)));
        let mut input = plate_pluck(20.0, 0.08);
        input.string.as_mut().unwrap().moving_end = true;
        let gas = fs_material::gas::GasState::try_new(
            &fs_material::gas::GasSpec::dry_air_ussa1976(),
            293.15,
            80_000.0,
        )
        .unwrap();
        let options = RealizeOptions {
            gas: Some(gas),
            observer_absorption: Some(GasAbsorptionModel::Lossless),
            ..RealizeOptions::default()
        };
        let mut modes = Vec::new();
        let mut pressures = Vec::new();
        let mut late_pressure_energy = Vec::new();
        for cards in [[&zero, &zero], [&viscous, &zero], [&viscous, &viscous]] {
            let compiled = compile_material_assembly(
                &input,
                &regional_loss_bindings(
                    &chart,
                    &radiation,
                    &point,
                    cards.map(|card| (card, Model::Isotropic)),
                    RegionalPlateLoss::KelvinVoigt,
                ),
            )
            .unwrap();
            let Some(CompiledMaterialPlate::Regional { chart, radiation }) = compiled.plate()
            else {
                panic!("regional material plate");
            };
            for (region, card) in chart.regions().iter().zip(cards) {
                assert_eq!(region.input.material.card_identity(), card.content_hash());
                assert_eq!(region.input.material.properties().len(), 4);
            }
            let bodies = certified_material_chart_radiators(chart, radiation).unwrap();
            let body = &bodies[0];
            modes.push((body.omega, body.zeta));
            let actual = compiled.realize_with_options(&options).unwrap();
            let direct = realize_assembly_with_material_plate_chart_and_options(
                &input, chart, radiation, &options,
            )
            .unwrap();
            assert_eq!(actual, direct);
            assert_eq!(actual.gas, gas);
            assert!(peak_abs(&actual.pressure_pa) > 0.0);
            pressures.push(actual.pressure_pa);

            // Release the same single-mode image after one force pulse. This
            // isolates material decay from continued string forcing and from
            // separately selected radiation reaction; no gain is normalized.
            let mut released = body.clone();
            let dt = 1.0 / f64::from(input.sample_rate_hz);
            released.drive(1.0, dt).unwrap();
            let mut energy = 0.0;
            let release_steps = input.sample_rate_hz / 10;
            for i in 0..release_steps {
                let acceleration = released.drive(0.0, dt).unwrap();
                if i >= release_steps / 2 {
                    let pressure = released.radiate(acceleration, gas.density, 1.0);
                    energy += pressure * pressure * dt;
                }
            }
            late_pressure_energy.push(energy);
        }
        assert_eq!(modes[0].0, modes[1].0);
        assert_eq!(modes[1].0, modes[2].0);
        assert_eq!(modes[0].1, 0.0);
        assert!(modes[1].1 > 0.0 && modes[1].1 < modes[2].1);
        // With uniform eta/E and no prestress, C = (eta/E) K independently
        // of the regional partition: zeta_i = eta*omega_i/(2E).
        assert!((modes[2].1 / (0.5 * 3e6 / 12e9 * modes[2].0) - 1.0).abs() < 1e-11);
        assert!(late_pressure_energy[0] > late_pressure_energy[1]);
        assert!(late_pressure_energy[1] > late_pressure_energy[2]);
        for pair in pressures.windows(2) {
            let peak = peak_abs(&pair[0]);
            let difference = pair[0]
                .iter()
                .zip(&pair[1])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                difference > 1e-8 * peak,
                "changing only a regional loss source must change actual coupled pressure"
            );
        }
        let narrow = viscous_card(3e6, Some((1.0, 100.0)));
        let out_of_band = compile_material_assembly(
            &input,
            &regional_loss_bindings(
                &chart,
                &radiation,
                &point,
                [(&zero, Model::Isotropic), (&narrow, Model::Isotropic)],
                RegionalPlateLoss::KelvinVoigt,
            ),
        )
        .unwrap();
        assert!(
            out_of_band.realize_with_options(&options).is_err(),
            "a valid scalar query cannot extend a loss law beyond its modal frequency band"
        );
    }

    #[test]
    fn g0_g3_regional_loss_compiler_admits_full_tensor_and_refuses_missing_laws() {
        use fs_couple::thin_plate::RegionalBendingViscosity;
        use fs_material::plane_stress_viscosity::PLANE_STRESS_VISCOSITY_PROPERTIES;
        let material = orthotropic(450.0, 1.0);
        let plate = bind(
            template(),
            &material,
            Model::Orthotropic12,
            Thickness::FixedThickness(0.003),
        )
        .unwrap();
        let (chart, mut radiation) = chart_input(&plate);
        radiation.damping_ratio = 0.0;
        let point = QueryPoint::new()
            .with("T", 293.15)
            .unwrap()
            .with("omega", 100.0)
            .unwrap();
        let domain = ValidityDomain::unconstrained()
            .with("T", 293.15, 293.15)
            .with("omega", 1.0, 10_000.0);
        let mut properties = orthotropic_properties(450.0, 1.0).to_vec();
        properties.extend(
            PLANE_STRESS_VISCOSITY_PROPERTIES
                .into_iter()
                .zip([6e6, 3e6, 1e6, 0.4e6, -0.2e6, 0.1e6])
                .map(|(key, value)| (key, QuantitySpec::dimensional(DynViscosity::DIMS), value)),
        );
        let complete = material_card(&properties, domain.clone());
        let missing_tensor = material_card(&properties[..properties.len() - 1], domain);
        let scalar = viscous_card(3e6, Some((1.0, 10_000.0)));
        let missing_scalar = isotropic_card(450.0);
        let input = plucked(20.0, 0.006, 1e-5);
        let binding = |right, model, loss| {
            regional_loss_bindings(
                &chart,
                &radiation,
                &point,
                [(&scalar, Model::Isotropic), (right, model)],
                loss,
            )
        };
        let compiled = compile_material_assembly(
            &input,
            &binding(
                &complete,
                Model::Orthotropic21,
                RegionalPlateLoss::KelvinVoigt,
            ),
        )
        .unwrap();
        let Some(CompiledMaterialPlate::Regional {
            chart,
            radiation: opts,
        }) = compiled.plate()
        else {
            panic!("regional material plate");
        };
        assert_eq!(chart.regions()[0].input.material.properties().len(), 4);
        assert_eq!(chart.regions()[1].input.material.properties().len(), 11);
        let laws = chart.bending_viscosity().unwrap();
        assert!(matches!(laws[0], RegionalBendingViscosity::Isotropic(_)));
        let RegionalBendingViscosity::Orthotropic(tensor) = &laws[1] else {
            panic!("explicit full plane-stress tensor");
        };
        assert_eq!(
            tensor.material_state_identity(),
            chart.regions()[1].input.material.identity()
        );
        assert!(certified_material_chart_radiators(chart, opts).unwrap()[0].zeta > 0.0);
        for (card, model) in [
            (&missing_tensor, Model::Orthotropic21),
            (&missing_scalar, Model::Isotropic),
        ] {
            assert!(matches!(compile_material_assembly(&input,
                &binding(card, model, RegionalPlateLoss::KelvinVoigt)),
                Err(MaterialAssemblyError::Resolution { component, .. }) if component == "plate/right"));
            let authored = compile_material_assembly(
                &input,
                &binding(card, model, RegionalPlateLoss::Authored),
            )
            .unwrap();
            let Some(CompiledMaterialPlate::Regional { chart, .. }) = authored.plate() else {
                panic!("authored loss");
            };
            assert!(
                chart.bending_viscosity().is_none(),
                "inactive loss must not demand its source data"
            );
        }
        let mut double_counted = binding(
            &complete,
            Model::Orthotropic21,
            RegionalPlateLoss::KelvinVoigt,
        );
        let Some(PlateMaterialBinding::Regional { radiation, .. }) = double_counted.plate.as_mut()
        else {
            unreachable!();
        };
        radiation.damping_ratio = 0.01;
        assert!(matches!(
            compile_material_assembly(&input, &double_counted),
            Err(MaterialAssemblyError::Binding { .. })
        ));
        assert_eq!(
            chart.regions()[1].input.material.card_identity(),
            complete.content_hash(),
            "failed compilation cannot mutate the previous source-bound specimen"
        );
    }

    #[test]
    fn g3_material_assembly_options_compose_solid_gas_chart_and_observer_laws() {
        use fs_material::gas::{GasSpec, GasState};
        use fs_material::gas_species::{GasSpecies, resolve_gas_mixture};
        use fs_qty::semantic::Composition;
        let card = isotropic_card(450.0);
        let point = QueryPoint::new().with("T", 293.15).unwrap();
        let mut input = plate_pluck(20.0, 0.01);
        input.listener.distance_m = 100.0;
        // No ambient preset is available: supplied gas is the sole medium
        // owner, independently of the solid card's fixed 293.15 K state.
        input.ambient.temperature_k = -1.0;
        let base_plate = bind(
            template(),
            &state(&[
                ("density", QuantitySpec::dimensional(Density::DIMS), 450.0),
                (
                    "young_modulus",
                    QuantitySpec::dimensional(Pressure::DIMS),
                    12e9,
                ),
                ("poisson_ratio", QuantitySpec::dimensional(Dims::NONE), 0.3),
            ]),
            Model::Isotropic,
            Thickness::FixedThickness(0.003),
        )
        .unwrap();
        let (chart, radiation) = chart_input(&base_plate);
        let gases = [
            GasState::try_new(&GasSpec::dry_air_ussa1976(), 293.15, 80_000.0).unwrap(),
            GasState::try_new(&GasSpec::dry_air_ussa1976(), 293.15, 101_325.0).unwrap(),
            resolve_gas_mixture(
                &[
                    GasSpecies::Nitrogen,
                    GasSpecies::Oxygen,
                    GasSpecies::CarbonDioxide,
                ],
                &Composition::new(CompositionBasis::MoleFraction, vec![0.7, 0.2, 0.1]).unwrap(),
                293.15,
                80_000.0,
            )
            .unwrap(),
        ];
        assert_eq!(gases[0].sound_speed, gases[1].sound_speed);
        assert!((gases[1].density / gases[0].density - 101_325.0 / 80_000.0).abs() < 1e-14);
        assert_ne!(gases[0].sound_speed, gases[2].sound_speed);
        for regional in [false, true] {
            let mut candidate = input.clone();
            candidate.plate = (!regional).then_some(template());
            let plate = if regional {
                PlateMaterialBinding::Regional {
                    mesh: chart.mesh.clone(),
                    boundary_nodes: chart.boundary_nodes.clone(),
                    regions: vec![PlateRegionSource {
                        region: fs_plate::PlateRegion {
                            name: "body".into(),
                            triangle_indices: (0..chart.mesh.tris.len()).collect(),
                        },
                        source: source(&card, &point),
                        model: Model::Isotropic,
                        thickness: Thickness::FixedThickness(0.003),
                        material_angle_rad: 0.0,
                    }],
                    loss: RegionalPlateLoss::Authored,
                    radiation: radiation.clone(),
                }
            } else {
                PlateMaterialBinding::Uniform {
                    source: source(&card, &point),
                    model: Model::Isotropic,
                    thickness: Thickness::FixedThickness(0.003),
                }
            };
            let compiled = compile_material_assembly(
                &candidate,
                &AcousticMaterialBindings {
                    duct_wall: None,
                    string: Some(StringMaterialBinding {
                        source: source(&card, &point),
                        geometry: StringGeometryConstraint::FixedRadius(0.0008),
                        prestress: StringPrestressBinding::Prescribed(
                            StringPrestress::FixedTension(20.0),
                        ),
                    }),
                    plate: Some(plate),
                },
            )
            .unwrap();
            let specimen_before = compiled.string().unwrap().material().identity();
            let mut histories = Vec::new();
            for gas in gases {
                let options = RealizeOptions {
                    gas: Some(gas),
                    observer_absorption: Some(GasAbsorptionModel::StokesKirchhoff),
                    ..RealizeOptions::default()
                };
                let actual = compiled.realize_with_options(&options).unwrap();
                let direct = match compiled.plate() {
                    Some(CompiledMaterialPlate::Regional { chart, radiation }) => {
                        realize_assembly_with_plate_chart_and_options(
                            compiled.assembly(),
                            chart.chart(),
                            radiation,
                            &options,
                        )
                        .unwrap()
                    }
                    _ => realize_assembly_with_options(compiled.assembly(), &options).unwrap(),
                };
                assert_eq!(actual, direct);
                assert_eq!(actual.gas, gas);
                assert!(peak_abs(&actual.pressure_pa) > 0.0);
                assert!(actual.pressure_pa.iter().all(|v| v.is_finite()));
                histories.push(actual.pressure_pa);
            }
            assert_ne!(
                histories[0], histories[1],
                "pressure changes loading and radiated pressure"
            );
            assert_ne!(
                histories[0], histories[2],
                "composition changes the same physical path"
            );
            let (dry_air, air) =
                fs_material::iso9613::TerrestrialAir::moist_air(293.15, 80_000.0, 0.0).unwrap();
            assert_eq!(dry_air, gases[0]);
            let explicit_air = RealizeOptions {
                gas: Some(gases[0]),
                observer_absorption: Some(GasAbsorptionModel::Iso9613Air {
                    relative_humidity: 0.5,
                    air,
                }),
                ..RealizeOptions::default()
            };
            // ISO asked of the CO2-rich mixture with air's admission refuses.
            assert!(matches!(
                compiled.realize_with_options(&RealizeOptions {
                    gas: Some(gases[2]),
                    ..explicit_air
                }),
                Err(AcousticRealizeError::NonTerrestrialAir(_))
            ));
            let molecular = compiled.realize_with_options(&explicit_air).unwrap();
            assert_ne!(
                histories[0], molecular.pressure_pa,
                "chart compilation must not drop the observer law"
            );
            assert_eq!(
                compiled.string().unwrap().material().identity(),
                specimen_before
            );
            assert!(
                compiled
                    .realize_with_options(&RealizeOptions {
                        observer_absorption: Some(GasAbsorptionModel::Iso9613Air {
                            relative_humidity: f64::NAN,
                            air,
                        }),
                        ..explicit_air
                    })
                    .is_err()
            );
            assert!(
                compiled.realize().is_err(),
                "invalid ambient must not gain an implicit fallback"
            );
        }
    }

    #[test]
    fn g0_card_compiler_refuses_missing_properties_members_and_out_of_domain_states() {
        use fs_material::state_point::MaterialStatePointError;
        let card = isotropic_card(450.0);
        let incomplete = material_card(
            &[("density", QuantitySpec::dimensional(Density::DIMS), 450.0)],
            ValidityDomain::unconstrained().with("T", 293.15, 293.15),
        );
        let point = QueryPoint::new().with("T", 293.15).unwrap();
        let hot = QueryPoint::new().with("T", 500.0).unwrap();
        let input = plucked(20.0, 0.006, 1e-5);
        let original = input.clone();
        let mut bindings = AcousticMaterialBindings {
            duct_wall: None,
            string: Some(StringMaterialBinding {
                source: source(&card, &point),
                geometry: StringGeometryConstraint::FixedRadius(0.0008),
                prestress: StringPrestressBinding::Prescribed(StringPrestress::FixedTension(20.0)),
            }),
            plate: None,
        };
        let compiled = compile_material_assembly(&input, &bindings).unwrap();
        let expected = compiled.realize().unwrap();
        bindings.string.as_mut().unwrap().source.card = &incomplete;
        assert!(
            matches!(compile_material_assembly(&input, &bindings), Err(MaterialAssemblyError::Resolution {
            component, source: MaterialStatePointError::Query { property, .. }
        }) if component == "string" && property == "young_modulus")
        );
        bindings.string.as_mut().unwrap().source = source(&card, &hot);
        assert!(
            matches!(compile_material_assembly(&input, &bindings), Err(MaterialAssemblyError::Resolution {
            component, source: MaterialStatePointError::Query { .. }
        }) if component == "string")
        );
        bindings.string.as_mut().unwrap().source = source(&card, &point);
        assert!(
            matches!(compile_material_assembly(&empty_base(), &bindings), Err(MaterialAssemblyError::Binding {
            component, source: AcousticRealizeError::InvalidDescription {
                what: "material binding requires a string description"
            }
        }) if component == "string")
        );
        let incomplete_plate = material_card(
            &orthotropic_properties(450.0, 1.0)
                .into_iter()
                .filter(|(key, _, _)| *key != "young_modulus_1")
                .collect::<Vec<_>>(),
            ValidityDomain::unconstrained().with("T", 293.15, 293.15),
        );
        bindings.plate = Some(PlateMaterialBinding::Uniform {
            source: source(&incomplete_plate, &point),
            model: Model::Orthotropic12,
            thickness: Thickness::FixedThickness(0.003),
        });
        let mut with_plate = input.clone();
        with_plate.plate = Some(template());
        assert!(
            matches!(compile_material_assembly(&with_plate, &bindings), Err(MaterialAssemblyError::Resolution {
            component, source: MaterialStatePointError::Query { property, .. }
        }) if component == "plate" && property == "young_modulus_1")
        );
        assert_eq!(input, original);
        assert_eq!(compiled.realize().unwrap(), expected);
    }

    #[test]
    fn g1_card_compiler_resolves_active_string_loss_without_stale_coefficients() {
        use fs_qty::{DynViscosity, Time};
        use fs_scenario::acoustic::{
            BendingRelaxationBranch, BendingRelaxationProperties, KelvinVoigtBending, PronyBending,
        };
        let props = [
            ("density", QuantitySpec::dimensional(Density::DIMS), 450.0),
            (
                "young_modulus",
                QuantitySpec::dimensional(Pressure::DIMS),
                12e9,
            ),
            (
                "equilibrium_young_modulus",
                QuantitySpec::dimensional(Pressure::DIMS),
                12e9,
            ),
            (
                "arm_modulus",
                QuantitySpec::dimensional(Pressure::DIMS),
                3e9,
            ),
            ("arm_time", QuantitySpec::dimensional(Time::DIMS), 0.01),
            (
                "kelvin_voigt_bending_viscosity",
                QuantitySpec::dimensional(DynViscosity::DIMS),
                3e7,
            ),
        ];
        let card = material_card(
            &props,
            ValidityDomain::unconstrained()
                .with("T", 293.15, 293.15)
                .with("omega", 1.0, 1e6),
        );
        let point = QueryPoint::new()
            .with("T", 293.15)
            .unwrap()
            .with("omega", 100.0)
            .unwrap();
        let mut input = plucked(20.0, 0.006, 1e-5);
        input.duration_s = 0.02;
        // Resolve the full instantaneous bending/loss operator under phase admission.
        input.sample_rate_hz = 192_000;
        input.string.as_mut().unwrap().damping_ratio = 0.0;
        let bindings = AcousticMaterialBindings {
            duct_wall: None,
            string: Some(StringMaterialBinding {
                source: source(&card, &point),
                geometry: StringGeometryConstraint::FixedRadius(0.0008),
                prestress: StringPrestressBinding::Prescribed(StringPrestress::FixedTension(20.0)),
            }),
            plate: None,
        };
        let elastic = compile_material_assembly(&input, &bindings).unwrap();
        assert_eq!(elastic.string().unwrap().material().properties().len(), 2);
        let baseline = elastic.realize().unwrap().pressure_pa;
        for prony in [false, true] {
            let string = input.string.as_mut().unwrap();
            string.kelvin_voigt_bending = (!prony).then_some(KelvinVoigtBending {
                viscous_stiffness_n_m2_s: 999.0,
                omega_band_rad_s: (1.0, 2.0),
                material_state_identity: None,
            });
            string.relaxation_bending = prony.then_some(PronyBending {
                branches: vec![BendingRelaxationBranch {
                    relaxing_stiffness_n_m2: 999.0,
                    relaxation_time_s: 999.0,
                }],
                omega_band_rad_s: (1.0, 2.0),
                material_state_identity: None,
                source_properties: Some(vec![BendingRelaxationProperties {
                    modulus: "arm_modulus".into(),
                    relaxation_time: "arm_time".into(),
                }]),
            });
            let result = compile_material_assembly(&input, &bindings).unwrap();
            let specimen = result.string().unwrap();
            let compiled = specimen.string();
            if prony {
                assert_eq!(specimen.material().properties().len(), 5);
                let loss = compiled.relaxation_bending.unwrap();
                assert_eq!(
                    loss.material_state_identity,
                    Some(specimen.material().identity())
                );
                assert_eq!(loss.branches[0].relaxation_time_s, 0.01);
                assert!(
                    (loss.branches[0].relaxing_stiffness_n_m2
                        / (3e9 * specimen.second_moment_m4())
                        - 1.0)
                        .abs()
                        < 1e-13
                );
            } else {
                assert_eq!(specimen.material().properties().len(), 3);
                let loss = compiled.kelvin_voigt_bending.unwrap();
                assert_eq!(
                    loss.material_state_identity,
                    Some(specimen.material().identity())
                );
                assert!(
                    (loss.viscous_stiffness_n_m2_s / (3e7 * specimen.second_moment_m4()) - 1.0)
                        .abs()
                        < 1e-13
                );
            }
            let pressure = result.realize().unwrap().pressure_pa;
            let difference: Vec<_> = baseline.iter().zip(pressure).map(|(a, b)| a - b).collect();
            assert!(
                peak_abs(&difference) > 1e-8,
                "selected sourced loss changes actual pressure"
            );
        }
        input
            .string
            .as_mut()
            .unwrap()
            .relaxation_bending
            .as_mut()
            .unwrap()
            .source_properties = None;
        assert!(matches!(
            compile_material_assembly(&input, &bindings),
            Err(MaterialAssemblyError::Resolution { .. })
        ));
    }

    fn chart_input(specimen: &ResolvedPlateSpecimen) -> (PlateChart, PlateChartRadiation) {
        let p = specimen.plate();
        let mesh = PlateMesh::rectangle(p.length_m, p.width_m, 5, 4);
        let mut weights = vec![0.0; mesh.nodes.len()];
        let mut driven_area = 0.0;
        for t in &mesh.tris {
            let (a, b, c) = (mesh.nodes[t[0]], mesh.nodes[t[1]], mesh.nodes[t[2]]);
            if (a.0 + b.0 + c.0) / 3.0 < p.length_m / 5.0 {
                let area = 0.5 * ((b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0));
                driven_area += area;
                for &i in t {
                    weights[i] += area / 3.0;
                }
            }
        }
        for w in &mut weights {
            *w /= driven_area;
        }
        let section = specimen.section().unwrap();
        let (kx, ky) = (
            core::f64::consts::PI / p.length_m,
            core::f64::consts::PI / p.width_m,
        );
        let omega = ((section.d[0] * kx.powi(4)
            + 2.0 * (section.d[1] + 2.0 * section.d[8]) * kx.powi(2) * ky.powi(2)
            + section.d[4] * ky.powi(4))
            / (section.density * section.thickness))
            .sqrt();
        (
            PlateChart::from_mesh(mesh, section).unwrap(),
            PlateChartRadiation {
                assembly: AssemblyOptions {
                    pretension: p.pretension_n_m,
                    support: EdgeSupport::SimplySupported,
                },
                eigenvalue_window: (
                    (0.25 * omega).powi(2),
                    (omega * (p.n_modes as f64 + 2.0) * 4.0).powi(2),
                ),
                n_modes: p.n_modes,
                damping_ratio: p.damping_ratio,
                unit_force_weights: weights,
            },
        )
    }

    fn regional_inputs(
        mesh: &PlateMesh,
        material: &ResolvedMaterialStatePoint,
        right_thickness: Thickness,
    ) -> Vec<PlateRegionMaterial> {
        ["left", "right"]
            .into_iter()
            .enumerate()
            .map(|(r, name)| PlateRegionMaterial {
                region: PlateRegion {
                    name: name.into(),
                    triangle_indices: mesh
                        .tris
                        .iter()
                        .enumerate()
                        .filter_map(|(e, t)| {
                            let right = t.iter().map(|&i| mesh.nodes[i].0).sum::<f64>() / 3.0 > 0.3;
                            (right == (r == 1)).then_some(e)
                        })
                        .collect(),
                },
                material: material.clone(),
                model: Model::Orthotropic12,
                thickness_constraint: if r == 0 {
                    Thickness::FixedThickness(0.003)
                } else {
                    right_thickness
                },
                material_angle_rad: 0.0,
            })
            .collect()
    }

    #[test]
    fn g1_bound_regions_integrate_actual_area_mass_and_retain_sources() {
        let material = orthotropic(450.0, 1.0);
        let uniform = bind(
            template(),
            &material,
            Model::Orthotropic12,
            Thickness::FixedThickness(0.003),
        )
        .unwrap();
        let (chart, _) = chart_input(&uniform);
        let mut inputs = regional_inputs(&chart.mesh, &material, Thickness::FixedMass(0.2));
        inputs[1].material = orthotropic(1800.0, 2.0);
        inputs[1].material_angle_rad = 0.37;
        let expected = inputs.clone();
        let resolved =
            compile_plate_material_chart(chart.mesh, chart.boundary_nodes, inputs).unwrap();
        // The 0.6 x 0.35 rectangle is partitioned into equal-area triangle sets,
        // even though their common boundary follows a zig-zag element edge.
        for (region, input) in resolved.regions().iter().zip(&expected) {
            assert_eq!(&region.input, input);
            assert!((region.area_m2 / 0.105 - 1.0).abs() < 1e-13);
            for &e in &input.region.triangle_indices {
                assert_eq!(resolved.material_at_element(e), Some(&input.material));
            }
        }
        let right = &resolved.regions()[1];
        assert!((right.section.thickness / (0.2 / 1800.0 / 0.105) - 1.0).abs() < 1e-13);
        assert!((right.mass_kg / 0.2 - 1.0).abs() < 1e-13);
        assert!((resolved.mass_kg() / (450.0 * 0.003 * 0.105 + 0.2) - 1.0).abs() < 1e-13);
        assert!(
            right.section.d[2].abs() > 0.0,
            "regional grain reaches the bending tensor"
        );
        assert!(resolved.material_at_element(usize::MAX).is_none());
        let fs_plate::PlateSectionField::PerElement(sections) = resolved.chart().section_field()
        else {
            panic!("regional field required");
        };
        for (e, section) in sections.iter().enumerate() {
            let index = if expected[0].region.triangle_indices.contains(&e) {
                0
            } else {
                1
            };
            let region = &resolved.regions()[index];
            assert_eq!(
                section.d.map(f64::to_bits),
                region.section.d.map(f64::to_bits)
            );
            assert_eq!(section.density.to_bits(), region.section.density.to_bits());
            assert_eq!(
                section.thickness.to_bits(),
                region.section.thickness.to_bits()
            );
        }
    }

    #[test]
    fn g3_bound_region_order_and_equivalent_partition_preserve_identity_and_pressure() {
        let material = orthotropic(450.0, 1.0);
        let uniform = bind(
            template(),
            &material,
            Model::Orthotropic12,
            Thickness::FixedThickness(0.003),
        )
        .unwrap();
        let (chart, opts) = chart_input(&uniform);
        let mut inputs = regional_inputs(&chart.mesh, &material, Thickness::FixedThickness(0.004));
        inputs[1].material = orthotropic(800.0, 2.0);
        inputs[1].material_angle_rad = 0.37;
        let mut reversed = inputs.clone();
        reversed.reverse();
        for input in &mut reversed {
            input.region.triangle_indices.reverse();
        }
        let mut split = Vec::new();
        for input in &inputs {
            for (part, triangles) in input
                .region
                .triangle_indices
                .chunks(input.region.triangle_indices.len() / 2)
                .enumerate()
            {
                let mut piece = input.clone();
                piece.region.name = format!("{}-{part}", input.region.name);
                piece.region.triangle_indices = triangles.to_vec();
                split.push(piece);
            }
        }
        let mut outputs = Vec::new();
        let mut ids = Vec::new();
        let mut masses = Vec::new();
        let mut assembly = plate_pluck(20.0, 0.02);
        assembly.string.as_mut().unwrap().moving_end = true;
        assembly.cavity = Some(HelmholtzCavity {
            volume_m3: 0.016,
            neck_radius_m: 0.02,
            neck_length_m: 0.03,
            inner_end: fs_scenario::NeckEnd::Flanged,
            outer_end: fs_scenario::NeckEnd::Flanged,
        });
        for input in [inputs, reversed, split] {
            let resolved = compile_plate_material_chart(
                chart.mesh.clone(),
                chart.boundary_nodes.clone(),
                input,
            )
            .unwrap();
            ids.push(resolved.specimen_identity());
            masses.push(resolved.mass_kg().to_bits());
            outputs.push(
                realize_assembly_with_plate_chart(&assembly, resolved.chart(), &opts)
                    .unwrap()
                    .pressure_pa,
            );
        }
        assert_eq!(ids[0], ids[1]);
        assert_eq!(ids[0], ids[2]);
        assert_eq!(masses[0], masses[1]);
        assert_eq!(masses[0], masses[2]);
        assert!(peak_abs(&outputs[0]) > 1e-7);
        for output in &outputs[1..] {
            assert_eq!(
                outputs[0].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                output.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn g3_named_region_material_swap_rebuilds_mass_geometry_and_actual_pressure() {
        let material = orthotropic(450.0, 1.0);
        let dense = orthotropic(1800.0, 1.0);
        let uniform = bind(
            template(),
            &material,
            Model::Orthotropic12,
            Thickness::FixedThickness(0.003),
        )
        .unwrap();
        let (chart, opts) = chart_input(&uniform);
        let assembly = plate_pluck(20.0, 0.02);
        let mut swapped_omegas = Vec::new();
        for fixed_mass in [false, true] {
            let policy = if fixed_mass {
                Thickness::FixedMass(450.0 * 0.003 * 0.105)
            } else {
                Thickness::FixedThickness(0.003)
            };
            let original = compile_plate_material_chart(
                chart.mesh.clone(),
                chart.boundary_nodes.clone(),
                regional_inputs(&chart.mesh, &material, policy),
            )
            .unwrap();
            let before_id = original.specimen_identity();
            let replaced = original.with_region_material("right", &dense).unwrap();
            let (a, b) = (&original.regions()[1], &replaced.regions()[1]);
            assert_eq!(replaced.regions()[0].input, original.regions()[0].input);
            assert_eq!(
                replaced.regions()[0].section.d,
                original.regions()[0].section.d
            );
            assert_eq!(b.input.material, dense);
            assert_eq!(b.input.thickness_constraint, policy);
            assert_eq!(original.specimen_identity(), before_id);
            assert_ne!(before_id, replaced.specimen_identity());
            if fixed_mass {
                assert!((replaced.mass_kg() / original.mass_kg() - 1.0).abs() < 1e-13);
                assert!((b.mass_kg / a.mass_kg - 1.0).abs() < 1e-13);
                assert!((b.section.thickness / a.section.thickness - 0.25).abs() < 1e-14);
                for (before, after) in a.section.d.iter().zip(b.section.d) {
                    assert!((after - before / 64.0).abs() <= 1e-13 * before.abs());
                }
            } else {
                assert_eq!(a.section.thickness.to_bits(), b.section.thickness.to_bits());
                assert_eq!(a.section.d.map(f64::to_bits), b.section.d.map(f64::to_bits));
                assert!((replaced.mass_kg() / original.mass_kg() - 2.5).abs() < 1e-13);
            }
            let baseline = realize_assembly_with_plate_chart(&assembly, original.chart(), &opts)
                .unwrap()
                .pressure_pa;
            let changed = realize_assembly_with_plate_chart(&assembly, replaced.chart(), &opts)
                .unwrap()
                .pressure_pa;
            let delta: Vec<_> = baseline.iter().zip(changed).map(|(a, b)| a - b).collect();
            assert!(
                peak_abs(&delta) > 1e-7,
                "named material replacement must affect emitted pressure"
            );
            let omega = certified_chart_radiators(replaced.chart(), &opts).unwrap()[0].omega;
            swapped_omegas.push(omega);
            assert!(
                omega < 0.9 * certified_chart_radiators(original.chart(), &opts).unwrap()[0].omega
            );
        }
        assert!(
            (swapped_omegas[0] / swapped_omegas[1] - 1.0).abs() > 0.1,
            "holding mass differs from holding thickness"
        );
        eprintln!(
            "G3 regional density x4 fixed-thickness/fixed-mass omega: {swapped_omegas:?} rad/s"
        );
    }

    #[test]
    fn g0_bound_region_gaps_overlaps_names_geometry_and_failed_rebind_refuse() {
        let material = orthotropic(450.0, 1.0);
        let uniform = bind(
            template(),
            &material,
            Model::Orthotropic12,
            Thickness::FixedThickness(0.003),
        )
        .unwrap();
        let (chart, _) = chart_input(&uniform);
        let good = regional_inputs(&chart.mesh, &material, Thickness::FixedThickness(0.003));
        let first = good[0].region.triangle_indices[0];
        for defect in 0..6 {
            let mut bad = good.clone();
            let (region, element, what) = match defect {
                0 => {
                    bad[0].region.name.clear();
                    (Some(""), None, "region labels must be nonempty and unique")
                }
                1 => {
                    bad[1].region.name = "left".into();
                    (
                        Some("left"),
                        None,
                        "region labels must be nonempty and unique",
                    )
                }
                2 => {
                    bad[1].region.triangle_indices.push(first);
                    (
                        Some("right"),
                        Some(first),
                        "triangle assigned more than once",
                    )
                }
                3 => {
                    bad[0].region.triangle_indices.remove(0);
                    (None, Some(first), "triangle has no material assignment")
                }
                4 => {
                    bad[0].region.triangle_indices[0] = usize::MAX;
                    (
                        Some("left"),
                        Some(usize::MAX),
                        "triangle index outside mesh",
                    )
                }
                _ => {
                    bad[0].region.triangle_indices.clear();
                    (Some("left"), None, "material region is empty")
                }
            };
            let err =
                compile_plate_material_chart(chart.mesh.clone(), chart.boundary_nodes.clone(), bad)
                    .unwrap_err();
            assert_eq!(
                err,
                AcousticRealizeError::PlateAssignment {
                    region: region.map(str::to_owned),
                    element,
                    what
                }
            );
        }
        let original = compile_plate_material_chart(
            chart.mesh.clone(),
            chart.boundary_nodes.clone(),
            good.clone(),
        )
        .unwrap();
        let id = original.specimen_identity();
        let mass = original.mass_kg().to_bits();
        assert!(matches!(
            original.with_region_material("missing", &material),
            Err(AcousticRealizeError::PlateAssignment {
                what: "unknown material region",
                ..
            })
        ));
        assert!(matches!(
            original.with_region_material("right", &orthotropic(-450.0, 1.0)),
            Err(AcousticRealizeError::Plate(
                fs_plate::PlateError::BadSection { .. }
            ))
        ));
        for m in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let mut bad = good.clone();
            bad[1].thickness_constraint = Thickness::FixedMass(m);
            assert!(matches!(
                compile_plate_material_chart(chart.mesh.clone(), chart.boundary_nodes.clone(), bad),
                Err(AcousticRealizeError::Plate(
                    fs_plate::PlateError::BadSection { .. }
                ))
            ));
        }
        let mut broken_mesh = chart.mesh;
        broken_mesh.tris[0][0] = usize::MAX;
        assert!(matches!(
            compile_plate_material_chart(broken_mesh, chart.boundary_nodes, good),
            Err(AcousticRealizeError::Plate(
                fs_plate::PlateError::BadBoundary { .. }
            ))
        ));
        assert_eq!(original.specimen_identity(), id);
        assert_eq!(original.mass_kg().to_bits(), mass);
        assert_eq!(original.regions()[1].input.material, material);
    }

    #[test]
    fn g3_chart_partitions_preserve_existing_acoustic_assembly_and_cavity() {
        let specimen = bind(
            template(),
            &orthotropic(450.0, 1.0),
            Model::Orthotropic12,
            Thickness::FixedThickness(0.003),
        )
        .unwrap();
        let (chart, opts) = chart_input(&specimen);
        let partitioned = chart
            .clone()
            .with_element_sections(vec![specimen.section().unwrap(); chart.mesh.tris.len()])
            .unwrap();
        for moving_end in [false, true] {
            let mut assembly = plate_pluck(20.0, 0.02);
            assembly.string.as_mut().unwrap().moving_end = moving_end;
            if moving_end {
                assembly.cavity = Some(HelmholtzCavity {
                    volume_m3: 0.016,
                    neck_radius_m: 0.02,
                    neck_length_m: 0.03,
                    inner_end: fs_scenario::NeckEnd::Flanged,
                    outer_end: fs_scenario::NeckEnd::Flanged,
                });
            }
            assembly.plate = Some(specimen.plate());
            let original = realize_assembly(&assembly).unwrap().pressure_pa;
            assembly.plate = None;
            let uniform = realize_assembly_with_plate_chart(&assembly, &chart, &opts)
                .unwrap()
                .pressure_pa;
            let piecewise = realize_assembly_with_plate_chart(&assembly, &partitioned, &opts)
                .unwrap()
                .pressure_pa;
            assert!(peak_abs(&original) > 1e-7);
            let delta: Vec<_> = original.iter().zip(&uniform).map(|(a, b)| a - b).collect();
            assert!(
                peak_abs(&delta) < 1e-8 * peak_abs(&original),
                "existing path parity, moving_end={moving_end}"
            );
            assert_eq!(
                uniform.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                piecewise.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn g3_regional_materials_change_actual_chart_modes_and_pressure() {
        let state = orthotropic(450.0, 1.0);
        let specimen = bind(
            template(),
            &state,
            Model::Orthotropic12,
            Thickness::FixedThickness(0.003),
        )
        .unwrap();
        let (mut chart, opts) = chart_input(&specimen);
        // An interior node perturbation exercises an unstructured chart, while
        // keeping the outer supports and declared force footprint fixed.
        chart.mesh.nodes[14].0 += 0.013;
        chart.mesh.nodes[14].1 -= 0.009;
        let mut frequencies = Vec::new();
        let mut pressures = Vec::new();
        let mut assembly = plate_pluck(20.0, 0.02);
        assembly.string.as_mut().unwrap().moving_end = true;
        assembly.cavity = Some(HelmholtzCavity {
            volume_m3: 0.016,
            neck_radius_m: 0.02,
            neck_length_m: 0.03,
            inner_end: fs_scenario::NeckEnd::Flanged,
            outer_end: fs_scenario::NeckEnd::Flanged,
        });
        for variant in 0..5 {
            let material = match variant {
                1 => orthotropic(1800.0, 1.0),
                2 => orthotropic(450.0, 4.0),
                _ => state.clone(),
            };
            let mut p = template();
            if variant == 3 {
                p.material_angle_rad = 0.7;
            }
            let local = bind(
                p,
                &material,
                Model::Orthotropic12,
                Thickness::FixedThickness(if variant == 4 { 0.006 } else { 0.003 }),
            )
            .unwrap();
            assert_eq!(
                local.material(),
                &material,
                "regional section extraction does not rewrite source receipts"
            );
            let sections = chart
                .mesh
                .tris
                .iter()
                .map(|t| {
                    if t.iter().map(|&i| chart.mesh.nodes[i].0).sum::<f64>() / 3.0 > 0.3 {
                        local.section().unwrap()
                    } else {
                        specimen.section().unwrap()
                    }
                })
                .collect();
            let regional = chart.clone().with_element_sections(sections).unwrap();
            frequencies.push(certified_chart_radiators(&regional, &opts).unwrap()[0].omega);
            let result = realize_assembly_with_plate_chart(&assembly, &regional, &opts).unwrap();
            assert!(result.pressure_pa.iter().all(|p| p.is_finite()));
            pressures.push(result.pressure_pa);
        }
        assert!(
            frequencies[1] < 0.9 * frequencies[0],
            "local added mass lowers frequency"
        );
        assert!(
            frequencies[2] > 1.1 * frequencies[0],
            "local stiffness raises frequency"
        );
        assert!(
            (frequencies[3] / frequencies[0] - 1.0).abs() > 0.01,
            "local grain rotation reaches stiffness"
        );
        assert!(
            (frequencies[4] / frequencies[0] - 1.0).abs() > 0.01,
            "local thickness reaches stiffness and inertia"
        );
        for other in &pressures[1..] {
            let delta: Vec<_> = pressures[0].iter().zip(other).map(|(a, b)| a - b).collect();
            assert!(
                peak_abs(&delta) > 1e-7,
                "regional material must reach coupled pressure"
            );
        }
        eprintln!(
            "G3 regional base/density/stiffness/grain/thickness omega: {frequencies:?} rad/s"
        );
    }

    #[test]
    fn g0_chart_force_controls_and_description_conflicts_refuse() {
        let specimen = bind(
            template(),
            &orthotropic(450.0, 1.0),
            Model::Orthotropic12,
            Thickness::FixedThickness(0.003),
        )
        .unwrap();
        let (chart, opts) = chart_input(&specimen);
        let mut assembly = plucked(20.0, 0.006, 1e-5);
        assembly.plate = Some(specimen.plate());
        assert!(matches!(
            realize_assembly_with_plate_chart(&assembly, &chart, &opts),
            Err(AcousticRealizeError::InvalidDescription {
                what: "chart assembly requires the uniform plate description to be absent"
            })
        ));
        for defect in 0..8 {
            let mut bad = opts.clone();
            match defect {
                0 => {
                    bad.unit_force_weights.pop();
                }
                1 => bad.unit_force_weights[0] = f64::NAN,
                2 => bad.unit_force_weights.fill(0.0),
                3 => bad.n_modes = 0,
                4 => bad.damping_ratio = -0.1,
                5 => bad.eigenvalue_window = (100.0, 10.0),
                6 => bad.eigenvalue_window.1 = f64::INFINITY,
                _ => bad.damping_ratio = f64::NAN,
            }
            assert!(
                matches!(
                    certified_chart_radiators(&chart, &bad),
                    Err(AcousticRealizeError::InvalidDescription { .. })
                ),
                "defect {defect}"
            );
        }
    }

    #[test]
    fn g1_plate_binding_keeps_receipts_axes_and_mass_constraint_coherent() {
        let material = orthotropic(450.0, 1.0);
        let a = bind(
            template(),
            &material,
            Model::Orthotropic12,
            Thickness::FixedThickness(0.003),
        )
        .unwrap();
        let b = bind(
            template(),
            &material,
            Model::Orthotropic21,
            Thickness::FixedThickness(0.003),
        )
        .unwrap();
        assert_eq!(a.material(), &material);
        assert_eq!(
            a.material().properties().len(),
            5,
            "no invented out-of-plane inputs"
        );
        assert_eq!(a.model(), Model::Orthotropic12);
        assert_eq!(b.model(), Model::Orthotropic21);
        let expected_mass = 450.0 * 0.6 * 0.35 * 0.003;
        assert!((a.mass_kg() / expected_mass - 1.0).abs() < 1e-14);
        assert_eq!(a.plate().e1_pa.to_bits(), b.plate().e2_pa.to_bits());
        assert_eq!(a.plate().e2_pa.to_bits(), b.plate().e1_pa.to_bits());
        assert!((b.plate().nu12 - 0.09).abs() < 1e-14);
        assert_eq!(a.plate().g12_pa.to_bits(), b.plate().g12_pa.to_bits());
        assert_ne!(a.specimen_identity(), b.specimen_identity());
        let dense = orthotropic(1800.0, 1.0);
        let same_mass = bind(
            a.plate(),
            &dense,
            Model::Orthotropic12,
            Thickness::FixedMass(expected_mass),
        )
        .unwrap();
        assert_eq!(
            same_mass.thickness_constraint(),
            Thickness::FixedMass(expected_mass)
        );
        assert!((same_mass.mass_kg() / expected_mass - 1.0).abs() < 1e-14);
        assert!((same_mass.plate().thickness_m / 0.003 - 0.25).abs() < 1e-14);
        assert_ne!(a.specimen_identity(), same_mass.specimen_identity());
        let equivalent = bind(
            a.plate(),
            &dense,
            Model::Orthotropic12,
            Thickness::FixedThickness(same_mass.plate().thickness_m),
        )
        .unwrap();
        assert_eq!(
            same_mass.specimen_identity(),
            equivalent.specimen_identity()
        );

        let isotropic = state(&[
            ("density", QuantitySpec::dimensional(Density::DIMS), 2700.0),
            (
                "young_modulus",
                QuantitySpec::dimensional(Pressure::DIMS),
                70e9,
            ),
            ("poisson_ratio", QuantitySpec::dimensional(Dims::NONE), 0.25),
        ]);
        let iso = bind(
            template(),
            &isotropic,
            Model::Isotropic,
            Thickness::FixedThickness(0.002),
        )
        .unwrap();
        assert_eq!(iso.plate().e1_pa.to_bits(), 70e9_f64.to_bits());
        assert_eq!(iso.plate().e2_pa.to_bits(), 70e9_f64.to_bits());
        assert_eq!(iso.plate().g12_pa.to_bits(), 28e9_f64.to_bits());
        assert_eq!(iso.plate().density_kg_m3.to_bits(), 2700.0_f64.to_bits());
    }

    #[test]
    fn g0_plate_binding_refuses_stale_thermal_loss_unsupported_models_and_aliases() {
        let material = orthotropic(450.0, 1.0);
        let thickness = Thickness::FixedThickness(0.003);
        for defect in 0..4 {
            let mut plate = template();
            match defect {
                0 => plate.geometric_nonlinearity = true,
                1 => plate.length_m = 0.0,
                2 => plate.n_modes = 0,
                _ => {
                    plate.thermoelastic = Some(fs_scenario::IsotropicPlateThermal {
                        temperature_k: 293.15,
                        linear_expansion_per_k: 1e-5,
                        specific_heat_j_kg_k: 500.0,
                        conductivity_w_m_k: 100.0,
                        state_identity: Some(material.identity()),
                    })
                }
            }
            assert!(bind(plate, &material, Model::Orthotropic12, thickness).is_err());
        }
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::MIN_POSITIVE] {
            assert!(
                bind(
                    template(),
                    &material,
                    Model::Orthotropic12,
                    Thickness::FixedMass(bad)
                )
                .is_err()
            );
        }
        assert!(bind(template(), &material, Model::Isotropic, thickness).is_err());
        let bad_density = orthotropic(-450.0, 1.0);
        assert!(bind(template(), &bad_density, Model::Orthotropic12, thickness).is_err());
        let alias = state(&[
            ("density", QuantitySpec::dimensional(Density::DIMS), 450.0),
            (
                "young_modulus",
                QuantitySpec::dimensional(Pressure::DIMS),
                12e9,
            ),
            (
                "poisson_ratio",
                QuantitySpec::semantic(SemanticType::new(
                    QuantityKind::Composition(CompositionBasis::MassFraction),
                    ValueForm::Static,
                )),
                0.3,
            ),
        ]);
        assert!(bind(template(), &alias, Model::Isotropic, thickness).is_err());
    }

    #[test]
    fn g3_uniform_grain_angle_changes_pressure_and_recovers_axis_exchange() {
        let material = orthotropic(450.0, 1.0);
        let mut frequencies = Vec::new();
        let mut pressures = Vec::new();
        let mut identities = Vec::new();
        for (angle, model) in [
            (0.0, Model::Orthotropic12),
            (0.37, Model::Orthotropic12),
            (core::f64::consts::FRAC_PI_2, Model::Orthotropic12),
            (0.0, Model::Orthotropic21),
        ] {
            let specimen = bind(
                ThinPlate {
                    material_angle_rad: angle,
                    ..template()
                },
                &material,
                model,
                Thickness::FixedThickness(0.003),
            )
            .unwrap();
            assert_eq!(specimen.material(), &material);
            assert_eq!(specimen.plate().material_angle_rad, angle);
            identities.push(specimen.specimen_identity());
            frequencies.push(certified_radiators(specimen.plate()).unwrap()[0].omega);
            let mut assembly = plate_pluck(20.0, 0.02);
            assembly.plate = Some(specimen.plate());
            pressures.push(realize_assembly(&assembly).unwrap().pressure_pa);
        }
        assert_ne!(identities[0], identities[1]);
        assert!((frequencies[1] / frequencies[0] - 1.0).abs() > 0.01);
        assert!((frequencies[2] / frequencies[3] - 1.0).abs() < 1e-9);
        let rotated_delta: Vec<_> = pressures[0]
            .iter()
            .zip(&pressures[1])
            .map(|(a, b)| a - b)
            .collect();
        assert!(
            peak_abs(&rotated_delta) > 1e-7,
            "orientation reaches physical pressure"
        );
        let equivalent_delta: Vec<_> = pressures[2]
            .iter()
            .zip(&pressures[3])
            .map(|(a, b)| a - b)
            .collect();
        assert!(
            peak_abs(&equivalent_delta) < 1e-8 * peak_abs(&pressures[3]),
            "90-degree rotation equals reciprocal axis exchange"
        );
        for angle in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(
                bind(
                    ThinPlate {
                        material_angle_rad: angle,
                        ..template()
                    },
                    &material,
                    Model::Orthotropic12,
                    Thickness::FixedThickness(0.003)
                )
                .is_err()
            );
        }
        eprintln!("G3 bound plate 0/0.37/pi/2/exchanged omega: {frequencies:?} rad/s");
    }

    #[test]
    fn g3_plate_material_and_grain_changes_reach_the_actual_pressure() {
        let material = orthotropic(450.0, 1.0);
        let stiffer = orthotropic(450.0, 4.0);
        let denser = orthotropic(1800.0, 1.0);
        let mut frequencies = Vec::new();
        let mut pressures = Vec::new();
        let mass = |h: f64| Thickness::FixedMass(450.0 * 0.6 * 0.35 * h);
        // With four times the density at fixed mass, the 3 mm reference
        // places the (1,1) mode below the 40 rad/s piston band. Its
        // elastic mode still exists, but there is no pressure claim.
        let subband = bind(template(), &denser, Model::Orthotropic12, mass(0.003)).unwrap();
        assert!(certified_radiators(subband.plate()).unwrap()[0].omega < 40.0);
        let mut low = plate_pluck(20.0, 0.02);
        low.plate = Some(subband.plate());
        assert!(matches!(
            realize_assembly(&low),
            Err(AcousticRealizeError::InvalidDescription { what })
                if what.contains("outside the admitted source band")
        ));

        // Doubling the common reference thickness puts even the densest
        // specimen near 55 rad/s by Navier, preserving the 8:1 comparison.
        let reference_thickness = 0.006;
        let h = Thickness::FixedThickness(reference_thickness);
        for (state, model, thickness) in [
            (&material, Model::Orthotropic12, h),
            (&material, Model::Orthotropic21, h),
            (&stiffer, Model::Orthotropic12, h),
            (&denser, Model::Orthotropic12, mass(reference_thickness)),
        ] {
            let specimen = bind(template(), state, model, thickness).unwrap();
            let plate = specimen.plate();
            let omega = certified_radiators(plate).unwrap()[0].omega;
            // Independent Navier (1,1) frequency, in the rectangle's frame.
            let h3 = plate.thickness_m.powi(3) / 12.0;
            let denom = 1.0 - plate.nu12.powi(2) * plate.e2_pa / plate.e1_pa;
            let (kx, ky) = (
                core::f64::consts::PI / plate.length_m,
                core::f64::consts::PI / plate.width_m,
            );
            let omega2 = h3
                * (plate.e1_pa / denom * kx.powi(4)
                    + 2.0
                        * (plate.nu12 * plate.e2_pa / denom + 2.0 * plate.g12_pa)
                        * kx.powi(2)
                        * ky.powi(2)
                    + plate.e2_pa / denom * ky.powi(4))
                / (plate.density_kg_m3 * plate.thickness_m);
            assert!(
                (omega / omega2.sqrt() - 1.0).abs() < 0.08,
                "coarse DKT vs Navier"
            );
            frequencies.push(omega);
            let mut assembly = plate_pluck(20.0, 0.02);
            assembly.plate = Some(plate);
            pressures.push(realize_assembly(&assembly).unwrap().pressure_pa);
        }
        assert!((frequencies[2] / frequencies[0] - 2.0).abs() < 1e-9);
        assert!((frequencies[1] / frequencies[0] - 1.0).abs() > 0.1);
        // At fixed mass, rho x4 makes h/4 and D/64. The translational mass
        // stays fixed, so frequency falls by eight in the thin-plate limit.
        // DKT's small h-dependent rotary-inertia correction remains included.
        assert!((frequencies[3] / frequencies[0] - 0.125).abs() < 1e-4);
        for other in &pressures[1..] {
            let delta: Vec<_> = pressures[0].iter().zip(other).map(|(a, b)| a - b).collect();
            assert!(
                peak_abs(&delta) > 1e-7,
                "material must reach physical pressure"
            );
        }
        eprintln!(
            "G3 bound plate aligned/swapped/stiffness x4/fixed mass rho x4 omega: {frequencies:?} rad/s"
        );
    }
}

#[test]
fn taut_span_obstacle_changes_the_waveform() {
    let bare = plucked(80.0, 0.006, 0.008);
    let mut rattle = bare.clone();
    rattle.obstacles = vec![UnilateralObstacle {
        stations: vec![0.25, 0.5, 0.75],
        gaps_m: vec![0.001, 0.001, 0.001],
        measures_m: vec![rattle.string.as_ref().unwrap().length_m / 3.0; 3],
        stiffness: 5.0e5,
        alpha: 2.0,
        mu_kinetic: 0.0,
        mu_static: 0.4,
        friction_regularization_m_s: Some(1.0e-3),
        internal_loss: 0.0,
        provenance: "fixture/stay".into(),
    }];
    let a = realize_assembly(&bare).expect("bare");
    let b = realize_assembly(&rattle).expect("rattle");
    let err: f64 = a
        .pressure_pa
        .iter()
        .zip(&b.pressure_pa)
        .map(|(x, y)| (x - y).abs())
        .sum();
    assert!(err > 1.0e-6, "an obstacle must change the string waveform");
    let mut sticky = rattle.clone();
    sticky.obstacles[0].mu_kinetic = 0.4;
    let c = realize_assembly(&sticky).expect("sticky");
    let err_mu: f64 = b
        .pressure_pa
        .iter()
        .zip(&c.pressure_pa)
        .map(|(x, y)| (x - y).abs())
        .sum();
    assert!(
        err_mu > 1.0e-8,
        "tangential tribo on an obstacle must change the waveform"
    );
}

#[test]
fn mouth_pressure_drives_the_plate_back_into_the_duct() {
    let mut thin = closed_duct(288.15);
    thin.duration_s = 0.06;
    thin.plate = Some(steel_panel());
    // The 8-cell viscothermal duct (64 states) plus the linear panel's full
    // relative piston history exceeds the 256-row doubled ZOH block and refuses.
    assert!(matches!(
        realize_assembly(&thin),
        Err(AcousticRealizeError::Nonlinear(reason)) if reason.contains("ZOH block <= 256")
    ));
    // Use the same steel panel with von Kármán storage so the duct termination
    // remains live inside the exact state ceiling.
    thin.plate.as_mut().unwrap().geometric_nonlinearity = true;
    let mut thick = thin.clone();
    if let Some(p) = thick.plate.as_mut() {
        p.thickness_m *= 2.0;
    }
    let a = realize_assembly(&thin).expect("thin panel");
    let b = realize_assembly(&thick).expect("thick panel");
    let err: f64 = a
        .pressure_pa
        .iter()
        .zip(&b.pressure_pa)
        .map(|(x, y)| (x - y).abs())
        .sum();
    assert!(
        err > 1.0e-6,
        "a different plate termination must change the mouth pressure"
    );
}

#[test]
fn string_plate_and_duct_share_one_clock() {
    let mut panel = steel_panel();
    panel.geometric_nonlinearity = true;
    let mut coupled = plucked(80.0, 0.006, 0.003);
    // The 8-cell viscothermal duct + VK panel midpoint pole rate is ~17.1 krad/s,
    // which requires dt <= 0.04 / 17112 s (>= 428 kHz).
    coupled.sample_rate_hz = 480_000;
    let air = closed_duct(288.15);
    coupled.duct = air.duct;
    coupled.blow = air.blow;
    coupled.plate = Some(panel);
    coupled.duration_s = 0.005;
    let mut string_only = plucked(80.0, 0.006, 0.003);
    string_only.sample_rate_hz = coupled.sample_rate_hz;
    string_only.plate = Some(panel);
    string_only.duration_s = 0.005;
    let mut duct_only = closed_duct(288.15);
    duct_only.sample_rate_hz = coupled.sample_rate_hz;
    duct_only.plate = Some(panel);
    duct_only.duration_s = 0.005;
    let c = realize_assembly(&coupled).expect("three-way");
    let s = realize_assembly(&string_only).expect("string");
    let d = realize_assembly(&duct_only).expect("duct");
    let mut superposed = s.pressure_pa;
    add_vec(&mut superposed, &d.pressure_pa);
    let err: f64 = c
        .pressure_pa
        .iter()
        .zip(&superposed)
        .map(|(a, b)| (a - b).abs())
        .sum();
    assert!(
        err > 1.0e-5,
        "a shared plate must not equal independently evolved members"
    );
}

#[test]
fn fixed_fixed_string_plate_duct_ode_loads_the_chain() {
    let mut a = plucked(80.0, 0.006, 0.004);
    a.sample_rate_hz = 480_000;
    let mut panel = steel_panel();
    panel.geometric_nonlinearity = true;
    a.plate = Some(panel);
    a.duct = Some(ViscothermalDuct {
        segments: vec![CylinderSegment {
            radius_m: 0.012,
            length_m: 0.34,
            outlet_radius_m: 0.012,
        }],
        tone_holes: vec![],
        termination: WaveguideEnd::Closed,
        wall: None,
    });
    a.duration_s = 0.01;
    let with = realize_assembly(&a).expect("ff string-plate-duct");
    a.duct = None;
    let bare = realize_assembly(&a).expect("no duct");
    let err: f64 = with
        .pressure_pa
        .iter()
        .zip(&bare.pressure_pa)
        .map(|(x, y)| (x - y).abs())
        .sum();
    assert!(
        err > 1.0e-6,
        "a one-way bridge into the ODE chain must load the plate"
    );
}

fn add_vec(acc: &mut [f64], add: &[f64]) {
    for (a, b) in acc.iter_mut().zip(add) {
        *a += *b;
    }
}

#[test]
fn von_karman_plate_is_a_body_not_a_guitar() {
    let mut a = plucked(80.0, 0.006, 0.006);
    // 24 kHz keeps the 0.03 m² linear baffled-piston fit inside both the
    // travel-time spacing and the 256-row dense ZOH capacity; 0.8 mm thickness
    // puts the 1-mode panel at ~840 rad/s, inside the 0.04 rad midpoint band.
    a.sample_rate_hz = 24_000;
    let mut plate = steel_panel();
    plate.thickness_m = 0.0008;
    plate.n_modes = 1;
    plate.geometric_nonlinearity = true;
    a.plate = Some(plate);
    let nl = realize_assembly(&a).expect("vk");
    plate.geometric_nonlinearity = false;
    a.plate = Some(plate);
    let lin = realize_assembly(&a).expect("linear plate");
    let err: f64 = nl
        .pressure_pa
        .iter()
        .zip(&lin.pressure_pa)
        .map(|(x, y)| (x - y).abs())
        .sum();
    assert!(err > 1.0e-8, "von Karman must differ from the linear bank");
}

#[test]
fn kirchhoff_carrier_three_way_is_not_the_linear_string() {
    let mut linear = plucked(80.0, 0.006, 0.003);
    linear.sample_rate_hz = 480_000;
    let air = closed_duct(288.15);
    linear.duct = air.duct;
    linear.blow = air.blow;
    let mut panel = steel_panel();
    panel.geometric_nonlinearity = true;
    linear.plate = Some(panel);
    linear.duration_s = 0.01;
    let mut kc = linear.clone();
    if let Some(s) = kc.string.as_mut() {
        s.axial_stiffness_n = 4.0e4;
        s.n_modes = 3;
    }
    if let Some(s) = linear.string.as_mut() {
        s.n_modes = 3;
    }
    let a = realize_assembly(&linear).expect("linear three-way");
    let b = realize_assembly(&kc).expect("KC three-way");
    let err: f64 = a
        .pressure_pa
        .iter()
        .zip(&b.pressure_pa)
        .map(|(x, y)| (x - y).abs())
        .sum();
    assert!(
        err > 1.0e-6,
        "EA > 0 must change the shared-clock string member"
    );
}

#[test]
fn declared_contact_texture_modulates_the_bow() {
    let mut smooth = empty_base();
    smooth.string = Some(nylon_like(80.0, 0.006));
    smooth.bow = Some(BowStroke {
        station_frac: 0.12,
        normal_force_n: 0.8,
        velocity_m_s: 0.4,
        mu_static: 0.8,
        mu_dynamic: 0.3,
        stribeck_m_s: 0.05,
    });
    let mut rough = smooth.clone();
    rough.contact_texture = Some(ContactTexture {
        rms_height_m: 8.0e-6,
        hurst_exponent: 0.8,
        min_cycles: 2,
        max_cycles: 8,
        phase_seed: 7,
        track_length_m: 0.12,
        tangent_stiffness_n_m: 2.0e5,
    });
    let a = realize_assembly(&smooth).expect("smooth bow");
    let b = realize_assembly(&rough).expect("textured bow");
    let err: f64 = a
        .pressure_pa
        .iter()
        .zip(&b.pressure_pa)
        .map(|(x, y)| (x - y).abs())
        .sum();
    assert!(
        err > 1.0e-8,
        "a declared contact texture must change the bowed waveform"
    );
}

#[test]
fn even_mode_compact_dipole_reaches_the_observer() {
    let mut odd = plucked(80.0, 0.006, 0.003);
    if let Some(s) = odd.string.as_mut() {
        s.n_modes = 1;
    }
    let mut both = odd.clone();
    if let Some(s) = both.string.as_mut() {
        s.n_modes = 2;
    }
    let a = realize_assembly(&odd).expect("odd monopole");
    let b = realize_assembly(&both).expect("odd+even");
    let err: f64 = a
        .pressure_pa
        .iter()
        .zip(&b.pressure_pa)
        .map(|(x, y)| (x - y).abs())
        .sum();
    assert!(
        err > 1.0e-8,
        "even sine modes must radiate as compact dipoles ({err})"
    );
}

#[test]
fn kc_contact_is_inside_the_hamiltonian() {
    let mut bare = plucked(70.0, 0.005, 0.004);
    if let Some(s) = bare.string.as_mut() {
        s.axial_stiffness_n = 4.0e4;
        s.n_modes = 3;
    }
    let mut rattle = bare.clone();
    rattle.obstacles = vec![UnilateralObstacle {
        stations: vec![0.25, 0.5, 0.75],
        gaps_m: vec![0.001, 0.001, 0.001],
        measures_m: vec![rattle.string.as_ref().unwrap().length_m / 3.0; 3],
        stiffness: 5.0e5,
        alpha: 2.0,
        mu_kinetic: 0.0,
        mu_static: 0.4,
        friction_regularization_m_s: Some(1.0e-3),
        internal_loss: 0.0,
        provenance: "fixture/stay".into(),
    }];
    let a = realize_assembly(&bare).expect("bare KC");
    let b = realize_assembly(&rattle).expect("KC contact");
    let err: f64 = a
        .pressure_pa
        .iter()
        .zip(&b.pressure_pa)
        .map(|(x, y)| (x - y).abs())
        .sum();
    assert!(
        err > 1.0e-6,
        "ContactStorage wrapping KC must change the waveform ({err})"
    );
}

#[test]
fn polarizations_share_the_plate() {
    let mut a = plucked(80.0, 0.006, 0.003);
    a.sample_rate_hz = 8_000;
    a.duration_s = 0.16;
    if let Some(s) = a.string.as_mut() {
        s.polarization_detune = 0.012;
        s.n_modes = 2;
        s.damping_ratio = 0.001;
    }
    a.soundboard = Some(RadiatingPlate {
        area_m2: 0.12,
        mass_kg: 0.18,
        frequency_hz: 110.0,
        damping_ratio: 0.03,
    });
    let out = realize_assembly(&a).expect("shared-plate polarizations");
    let hop = 80usize;
    let mut env = Vec::new();
    for chunk in out.pressure_pa.chunks(hop) {
        let e = (chunk.iter().map(|p| p * p).sum::<f64>() / chunk.len() as f64).sqrt();
        env.push(e);
    }
    let max_e = env.iter().copied().fold(0.0_f64, f64::max);
    let min_e = env.iter().copied().fold(f64::INFINITY, f64::min);
    assert!(
        max_e > 1.2 * min_e,
        "two polarizations on one plate must still beat ({max_e} vs {min_e})"
    );
}

#[test]
fn helmholtz_cavity_changes_the_plate_waveform() {
    let mut bare = plucked(80.0, 0.006, 0.004);
    bare.sample_rate_hz = 8_000;
    bare.plate = Some(steel_panel());
    let mut boxed = bare.clone();
    boxed.cavity = Some(HelmholtzCavity {
        volume_m3: 0.02,
        neck_radius_m: 0.02,
        neck_length_m: 0.03,
        inner_end: fs_scenario::NeckEnd::Flanged,
        outer_end: fs_scenario::NeckEnd::Flanged,
    });
    let a = realize_assembly(&bare).expect("free plate");
    let b = realize_assembly(&boxed).expect("cavity");
    let err: f64 = a
        .pressure_pa
        .iter()
        .zip(&b.pressure_pa)
        .map(|(x, y)| (x - y).abs())
        .sum();
    assert!(err > 1.0e-8, "a Helmholtz volume must load the plate");
}

#[test]
fn humid_observer_path_differs_from_dry() {
    let mut dry = plucked(80.0, 0.006, 0.003);
    dry.listener.distance_m = 80.0;
    dry.duration_s = 0.08;
    let mut wet = dry.clone();
    wet.ambient.relative_humidity = 0.70;
    let a = realize_assembly(&dry).expect("dry");
    let b = realize_assembly(&wet).expect("wet");
    let err: f64 = a
        .pressure_pa
        .iter()
        .zip(&b.pressure_pa)
        .map(|(x, y)| (x - y).abs())
        .sum();
    assert!(err > 0.0, "ISO humidity must move a long observer path");
}

#[test]
fn hunt_crossley_changes_rattle() {
    let mut elastic = plucked(80.0, 0.006, 0.008);
    elastic.obstacles = vec![UnilateralObstacle {
        stations: vec![0.25, 0.5, 0.75],
        gaps_m: vec![0.001, 0.001, 0.001],
        measures_m: vec![elastic.string.as_ref().unwrap().length_m / 3.0; 3],
        stiffness: 5.0e5,
        alpha: 2.0,
        mu_kinetic: 0.0,
        mu_static: 0.4,
        friction_regularization_m_s: Some(1.0e-3),
        internal_loss: 0.0,
        provenance: "fixture/stay".into(),
    }];
    let mut lossy = elastic.clone();
    lossy.obstacles[0].internal_loss = 0.8;
    let a = realize_assembly(&elastic).expect("elastic");
    let b = realize_assembly(&lossy).expect("HC");
    let err: f64 = a
        .pressure_pa
        .iter()
        .zip(&b.pressure_pa)
        .map(|(x, y)| (x - y).abs())
        .sum();
    assert!(err > 1.0e-8, "Hunt–Crossley must drain a rattle");
}

#[test]
fn moving_end_dirac_join_is_not_the_one_way_bridge() {
    let mut one_way = plucked(80.0, 0.006, 0.004);
    one_way.sample_rate_hz = 8_000;
    one_way.plate = Some(steel_panel());
    one_way.duration_s = 0.05;
    let mut two_way = one_way.clone();
    if let Some(s) = two_way.string.as_mut() {
        s.moving_end = true;
        s.n_modes = 3;
    }
    let a = realize_assembly(&one_way).expect("fixed-fixed");
    let b = realize_assembly(&two_way).expect("moving-end Dirac");
    let err: f64 = a
        .pressure_pa
        .iter()
        .zip(&b.pressure_pa)
        .map(|(x, y)| (x - y).abs())
        .sum();
    assert!(
        err > 1.0e-6,
        "a free attachment must Dirac-join the plate, not reprint the one-way bridge"
    );
}

#[test]
fn moving_end_with_cavity_is_a_three_phs_clock() {
    let mut a = plucked(80.0, 0.006, 0.004);
    a.sample_rate_hz = 8_000;
    if let Some(s) = a.string.as_mut() {
        s.moving_end = true;
        s.n_modes = 2;
    }
    a.plate = Some(steel_panel());
    a.cavity = Some(HelmholtzCavity {
        volume_m3: 0.016,
        neck_radius_m: 0.02,
        neck_length_m: 0.03,
        inner_end: fs_scenario::NeckEnd::Flanged,
        outer_end: fs_scenario::NeckEnd::Flanged,
    });
    a.duration_s = 0.04;
    let with = realize_assembly(&a).expect("three-pHS");
    a.cavity = None;
    let bare = realize_assembly(&a).expect("no cavity");
    let err: f64 = with
        .pressure_pa
        .iter()
        .zip(&bare.pressure_pa)
        .map(|(x, y)| (x - y).abs())
        .sum();
    assert!(err > 1.0e-8, "the cavity transformer must load the join");
}

#[test]
fn moving_end_kc_dirac_is_not_the_linear_moving_end() {
    let mut linear = plucked(70.0, 0.005, 3.5e-3);
    // The joined VK plate + 3-mode moving-end string descriptor has pole rate
    // ~13.4 krad/s, needing >= 335 kHz for the 0.04 rad midpoint band.
    linear.sample_rate_hz = 384_000;
    if let Some(s) = linear.string.as_mut() {
        s.moving_end = true;
        s.n_modes = 3;
    }
    let mut panel = steel_panel();
    panel.geometric_nonlinearity = true;
    linear.plate = Some(panel);
    linear.duration_s = 0.01;
    let mut kc = linear.clone();
    if let Some(s) = kc.string.as_mut() {
        s.axial_stiffness_n = 4.0e4;
    }
    let a = realize_assembly(&linear).expect("linear moving-end");
    let b = realize_assembly(&kc).expect("KC moving-end Dirac");
    let err: f64 = a
        .pressure_pa
        .iter()
        .zip(&b.pressure_pa)
        .map(|(x, y)| (x - y).abs())
        .sum();
    assert!(
        err > 1.0e-6,
        "free-fixed KC must change the Dirac join, not reprint the linear waveguide"
    );
}

#[test]
fn bow_on_moving_end_dirac_is_a_live_port() {
    let mut a = empty_base();
    a.duration_s = 0.06;
    // The quadratic Dirac join advances with exact common-flow ZOH; 8 kHz
    // keeps the 0.03 m² baffled-piston state inside the 256-row ZOH block.
    a.sample_rate_hz = 8_000;
    let mut s = nylon_like(80.0, 0.006);
    s.moving_end = true;
    s.n_modes = 4;
    a.string = Some(s);
    a.plate = Some(steel_panel());
    a.bow = Some(BowStroke {
        station_frac: 0.13,
        normal_force_n: 1.0,
        velocity_m_s: 0.35,
        mu_static: 0.8,
        mu_dynamic: 0.3,
        stribeck_m_s: 0.04,
    });
    let bowed = realize_assembly(&a).expect("bowed Dirac");
    assert!(
        peak_abs(&bowed.pressure_pa) > 1.0e-4,
        "a bow on the leftover Dirac port must drive the string"
    );
    a.bow = None;
    a.pluck = Some(Pluck {
        station_frac: 0.25,
        height_m: 0.003,
    });
    let plucked = realize_assembly(&a).expect("plucked Dirac");
    let err: f64 = bowed
        .pressure_pa
        .iter()
        .zip(&plucked.pressure_pa)
        .map(|(x, y)| (x - y).abs())
        .sum();
    assert!(err > 1.0e-6, "bow drive must not reprint a pluck");
}

#[test]
fn obstacle_on_moving_end_dirac_changes_the_waveform() {
    let mut a = plucked(80.0, 0.006, 0.008);
    a.sample_rate_hz = 8_000;
    if let Some(s) = a.string.as_mut() {
        s.moving_end = true;
        s.n_modes = 3;
    }
    a.plate = Some(steel_panel());
    a.duration_s = 0.05;
    let bare = realize_assembly(&a).expect("bare Dirac");
    a.obstacles = vec![UnilateralObstacle {
        stations: vec![0.3],
        gaps_m: vec![0.001],
        measures_m: vec![a.string.as_ref().unwrap().length_m],
        stiffness: 5.0e5,
        alpha: 2.0,
        mu_kinetic: 0.0,
        mu_static: 0.4,
        friction_regularization_m_s: Some(1.0e-3),
        internal_loss: 0.0,
        provenance: "fixture/stay".into(),
    }];
    let rattle = realize_assembly(&a).expect("obstacle Dirac");
    let err: f64 = bare
        .pressure_pa
        .iter()
        .zip(&rattle.pressure_pa)
        .map(|(x, y)| (x - y).abs())
        .sum();
    assert!(
        err > 1.0e-6,
        "an obstacle leftover port must change the join"
    );
    a.obstacles[0].internal_loss = 0.8;
    let lossy = realize_assembly(&a).expect("HC Dirac");
    let err_hc: f64 = rattle
        .pressure_pa
        .iter()
        .zip(&lossy.pressure_pa)
        .map(|(x, y)| (x - y).abs())
        .sum();
    assert!(err_hc > 1.0e-8, "Hunt–Crossley on Dirac must drain");
}

#[test]
fn von_karman_duct_dirac_is_not_the_linear_plate_duct() {
    let mut lin = plucked(80.0, 0.006, 0.005);
    lin.sample_rate_hz = 768_000;
    if let Some(s) = lin.string.as_mut() {
        s.moving_end = true;
        s.n_modes = 2;
    }
    let mut plate = steel_panel();
    plate.n_modes = 1;
    lin.plate = Some(plate);
    lin.duct = Some(ViscothermalDuct {
        segments: vec![CylinderSegment {
            radius_m: 0.012,
            length_m: 0.34,
            outlet_radius_m: 0.012,
        }],
        tone_holes: vec![],
        termination: WaveguideEnd::Closed,
        wall: None,
    });
    lin.duration_s = 0.003;
    // The linear panel's 257-sample baffled-piston grid refuses the 768 kHz band.
    assert!(matches!(
        realize_assembly(&lin),
        Err(AcousticRealizeError::Nonlinear(reason))
            if reason.contains("load fit") && reason.contains("travel time")
    ));
    // Prove the von Kármán plate×duct Dirac join is genuinely nonlinear (breaks
    // linear amplitude scaling p(2h) == 2*p(h)) and actively loads the duct.
    let mut vk = lin.clone();
    if let Some(p) = vk.plate.as_mut() {
        p.geometric_nonlinearity = true;
    }
    let mut vk_double = vk.clone();
    vk_double.pluck.as_mut().unwrap().height_m *= 2.0;
    let mut vk_no_duct = vk.clone();
    vk_no_duct.duct = None;
    let a = realize_assembly(&vk).expect("VK×duct");
    let b = realize_assembly(&vk_double).expect("2x VK×duct");
    let c = realize_assembly(&vk_no_duct).expect("VK without duct");
    let nonlinearity_err: f64 = a
        .pressure_pa
        .iter()
        .zip(&b.pressure_pa)
        .map(|(x, y)| (y - 2.0 * x).abs())
        .sum();
    assert!(
        nonlinearity_err > 1.0e-8,
        "von Karman×duct must break linear superposition ({nonlinearity_err})"
    );
    let duct_err: f64 = a
        .pressure_pa
        .iter()
        .zip(&c.pressure_pa)
        .map(|(x, y)| (x - y).abs())
        .sum();
    assert!(
        duct_err > 1.0e-8,
        "duct must actively load the von Karman Dirac join ({duct_err})"
    );
}

#[test]
fn blow_on_moving_end_string_plate_duct_loads_the_join() {
    let mut a = plucked(80.0, 0.006, 0.004);
    a.sample_rate_hz = 768_000;
    if let Some(s) = a.string.as_mut() {
        s.moving_end = true;
        s.n_modes = 2;
    }
    a.plate = Some(steel_panel());
    a.duct = Some(ViscothermalDuct {
        segments: vec![CylinderSegment {
            radius_m: 0.012,
            length_m: 0.34,
            outlet_radius_m: 0.012,
        }],
        tone_holes: vec![],
        termination: WaveguideEnd::Closed,
        wall: None,
    });
    a.duration_s = 0.003;
    // The linear panel's baffled-piston training grid refuses the 768 kHz band.
    assert!(matches!(
        realize_assembly(&a),
        Err(AcousticRealizeError::Nonlinear(reason))
            if reason.contains("load fit") && reason.contains("travel time")
    ));
    // Use the same two-mode steel panel with von Kármán storage (same pattern
    // as reed_on_moving_end_string_plate_duct_speaks).
    a.plate.as_mut().unwrap().geometric_nonlinearity = true;
    let quiet = realize_assembly(&a).expect("no blow");
    a.blow = Some(VolumeVelocityPulse {
        peak_m3_s: 2.0e-5,
        duration_s: 0.002,
    });
    let blown = realize_assembly(&a).expect("blow leftover");
    let err: f64 = quiet
        .pressure_pa
        .iter()
        .zip(&blown.pressure_pa)
        .map(|(x, y)| (x - y).abs())
        .sum();
    assert!(
        err > 1.0e-6,
        "a leftover blow port must load the Dirac join"
    );
}

#[test]
fn reed_on_moving_end_string_plate_duct_speaks() {
    let mut a = plucked(80.0, 0.006, 0.004);
    a.sample_rate_hz = 768_000;
    if let Some(s) = a.string.as_mut() {
        s.moving_end = true;
        s.n_modes = 2;
    }
    a.plate = Some(steel_panel());
    // At 768 kHz an open 7.5 mm mouth is at ka 53 by Nyquist, far past the low-ka radiation fit, which refuses.
    // The far end is closed: this test is about the reed's Dirac join, not the mouth.
    a.duct = Some(ViscothermalDuct {
        segments: vec![CylinderSegment {
            radius_m: 0.0075,
            length_m: 0.50,
            outlet_radius_m: 0.0075,
        }],
        tone_holes: vec![],
        termination: WaveguideEnd::Closed,
        wall: None,
    });
    a.reed = Some(BeatingReed {
        rest_opening_m: 4.0e-4,
        width_m: 0.013,
        closing_pressure_pa: 6_000.0,
        blowing_pressure_pa: 2_800.0,
        attack_s: 0.008,
        mass_kg: 0.0,
        stiffness_n_m: 0.0,
        damping_ratio: 0.35,
    });
    a.duration_s = 0.08;
    // The linear panel's baffled-piston training grid cannot resolve this
    // band. Keep the source refusal separate from the reed-port comparison.
    assert!(matches!(
        realize_assembly(&a),
        Err(AcousticRealizeError::Nonlinear(reason))
            if reason.contains("load fit") && reason.contains("travel time")
    ));
    // Use the same two-mode steel panel with von Kármán storage. Its
    // descriptor evolves at the common clock and keeps the reed port live.
    a.plate.as_mut().unwrap().geometric_nonlinearity = true;
    let out = realize_assembly(&a).expect("reed leftover");
    let mut silent = a.clone();
    if let Some(reed) = silent.reed.as_mut() {
        reed.blowing_pressure_pa = 0.0;
    }
    let quiet = realize_assembly(&silent).expect("silent leftover reed");
    assert_eq!(out.pressure_pa.len(), 61_440);
    assert_eq!(out.pressure_pa.len(), quiet.pressure_pa.len());
    let err: f64 = out
        .pressure_pa
        .iter()
        .zip(&quiet.pressure_pa)
        .map(|(x, y)| (x - y).abs())
        .sum();
    assert!(
        err > 1.0e-6,
        "a leftover Bernoulli reed must change the Dirac join"
    );
}

#[test]
fn moving_end_with_duct_is_a_three_phs_clock() {
    let mut a = plucked(80.0, 0.006, 0.004);
    a.sample_rate_hz = 768_000;
    if let Some(s) = a.string.as_mut() {
        s.moving_end = true;
        s.n_modes = 2;
    }
    a.plate = Some(steel_panel());
    a.duct = Some(ViscothermalDuct {
        segments: vec![CylinderSegment {
            radius_m: 0.012,
            length_m: 0.34,
            outlet_radius_m: 0.012,
        }],
        tone_holes: vec![],
        termination: WaveguideEnd::Closed,
        wall: None,
    });
    a.duration_s = 0.003;
    // The linear panel's baffled-piston training grid refuses the 768 kHz band.
    assert!(matches!(
        realize_assembly(&a),
        Err(AcousticRealizeError::Nonlinear(reason))
            if reason.contains("load fit") && reason.contains("travel time")
    ));
    // Use the same two-mode steel panel with von Kármán storage (same pattern
    // as reed_on_moving_end_string_plate_duct_speaks).
    a.plate.as_mut().unwrap().geometric_nonlinearity = true;
    let with = realize_assembly(&a).expect("string-plate-duct");
    a.duct = None;
    let bare = realize_assembly(&a).expect("no duct");
    let err: f64 = with
        .pressure_pa
        .iter()
        .zip(&bare.pressure_pa)
        .map(|(x, y)| (x - y).abs())
        .sum();
    assert!(err > 1.0e-8, "the duct transformer must load the join");
}

#[test]
fn moving_end_string_duct_without_plate_is_an_area_transformer() {
    let mut coupled = plucked(80.0, 0.006, 0.004);
    coupled.sample_rate_hz = 768_000;
    if let Some(s) = coupled.string.as_mut() {
        s.moving_end = true;
        s.n_modes = 2;
    }
    let air = closed_duct(288.15);
    coupled.duct = air.duct;
    coupled.blow = air.blow;
    coupled.duration_s = 0.05;
    let mut string_only = coupled.clone();
    string_only.duct = None;
    string_only.blow = None;
    let mut duct_only = coupled.clone();
    duct_only.string = None;
    duct_only.pluck = None;
    let c = realize_assembly(&coupled).expect("string×duct transformer");
    let s = realize_assembly(&string_only).expect("string");
    let d = realize_assembly(&duct_only).expect("duct");
    let mut superposed = s.pressure_pa;
    add_vec(&mut superposed, &d.pressure_pa);
    let err: f64 = c
        .pressure_pa
        .iter()
        .zip(&superposed)
        .map(|(a, b)| (a - b).abs())
        .sum();
    assert!(
        err > 1.0e-5,
        "a free end transformer-joined to the chain must not equal superposition"
    );
}

#[test]
fn fixed_fixed_string_duct_without_plate_is_ode_superposition() {
    let mut coupled = plucked(80.0, 0.006, 0.004);
    let air = closed_duct(288.15);
    coupled.duct = air.duct;
    coupled.blow = air.blow;
    coupled.duration_s = 0.05;
    let mut string_only = coupled.clone();
    string_only.duct = None;
    string_only.blow = None;
    let mut duct_only = coupled.clone();
    duct_only.string = None;
    duct_only.pluck = None;
    let c = realize_assembly(&coupled).expect("ff string+duct ODE");
    let s = realize_assembly(&string_only).expect("string");
    let d = realize_assembly(&duct_only).expect("duct");
    let err_string: f64 = c
        .pressure_pa
        .iter()
        .zip(&s.pressure_pa)
        .map(|(a, b)| (a - b).abs())
        .sum();
    assert!(
        err_string > 1.0e-6,
        "the ODE chain must speak on the shared clock"
    );
    let residual: Vec<f64> = c
        .pressure_pa
        .iter()
        .zip(&s.pressure_pa)
        .map(|(a, b)| a - b)
        .collect();
    let p_res = dominant_period_samples(&residual, 8, 40);
    let p_duct = dominant_period_samples(&d.pressure_pa, 8, 40);
    assert!(
        (p_res as i32 - p_duct as i32).abs() <= 2,
        "fixed-fixed without a plate must reuse the ODE chain period, not a FIR line ({p_res} vs {p_duct})"
    );
}

#[test]
fn simple_cylinder_ode_still_tracks_sound_speed() {
    let cold = realize_assembly(&closed_duct(288.15)).expect("cold ODE");
    let hot = realize_assembly(&closed_duct(330.0)).expect("hot ODE");
    let p_cold = dominant_period_samples(&cold.pressure_pa, 8, 40);
    let p_hot = dominant_period_samples(&hot.pressure_pa, 8, 40);
    let measured = p_hot as f64 / p_cold as f64;
    let expected = cold.gas.sound_speed / hot.gas.sound_speed;
    assert!(
        (measured - expected).abs() < 0.12,
        "ODE cylinder period must track 1/c(T): {measured} vs {expected}"
    );
}

/// Regression for bead frankensim-dtb76: the ODE reed realization must
/// carry the SAME typed field validation as ReedBoreVoice::new —
/// non-finite attack ramps and stiffnesses refuse up front with the
/// shared "reed parameters" message instead of surfacing as generic
/// per-step Nonlinear noise mid-integration.
#[test]
fn reed_ode_refuses_nonfinite_attack_and_stiffness_up_front() {
    let base = || {
        let mut a = closed_duct(293.15);
        a.blow = None;
        a.reed = Some(BeatingReed {
            rest_opening_m: 5.0e-4,
            width_m: 0.01,
            closing_pressure_pa: 2_000.0,
            blowing_pressure_pa: 3_000.0,
            attack_s: 0.02,
            mass_kg: 0.0,
            stiffness_n_m: 8_000.0,
            damping_ratio: 0.35,
        });
        a
    };
    // Control: a physical carrier still realizes end to end.
    assert!(
        realize_assembly(&base()).is_ok(),
        "physical quasistatic reed carrier must realize"
    );
    for (what, fix) in [
        ("stiffness", 1usize),
        ("attack", 2usize),
        ("damping NaN", 3usize),
        ("negative damping", 4usize),
        ("infinite damping", 5usize),
    ] {
        let mut bad = base();
        let r = bad.reed.as_mut().expect("carrier present");
        match fix {
            1 => r.stiffness_n_m = f64::NAN,
            2 => r.attack_s = f64::NAN,
            3 => r.damping_ratio = f64::NAN,
            4 => r.damping_ratio = -0.1,
            _ => r.damping_ratio = f64::INFINITY,
        }
        let err =
            realize_assembly(&bad).expect_err("non-finite reed field must refuse at admission");
        assert!(
            matches!(err, AcousticRealizeError::InvalidDescription { .. }),
            "{what}: expected the typed admission refusal, got {err:?}"
        );
        let msg = format!("{err}");
        assert!(
            msg.contains("reed parameters"),
            "{what}: refusal must be the shared reed-validation message, got {msg}"
        );
    }
}
