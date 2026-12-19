//! Generic molecular-relaxation law (IRP M0.1-W2, bead pexfp.18): G0 algebra,
//! causality and passivity, refusals, and the ISO 9613-1 rate variant.
//!
//! Mathematical fixtures use synthetic species ids (`A`..`D`) and declared
//! times: they test the law, not gas data. The ISO comparison uses the
//! standard's own characteristic temperatures 2239.1 K and 3352 K (Bass et al.
//! 1995, JASA 97:680, Eq. 3; a U.S. Government work) and ISO's dry-air O2/N2
//! fractions 0.209/0.781.

use fs_material::MaterialError;
use fs_material::gas::{ConductivityModel, GasSpec, GasState};
use fs_material::iso9613::{iso9613_absorption_db_per_km, iso9613_relaxation_frequencies_hz};
use fs_material::relaxation::{
    InternalReservoir, IsoRelaxingSpecies, MAX_RELAXATION_PROCESSES, PartnerRate,
    RelaxationAbsorption, RelaxationProcess, RelaxationRateLaw, RelaxingMedium, SpeciesRelaxation,
    VibrationalMode, known_species_vibrational_modes, rate_free_reservoir_bound,
    rate_free_vibrational_bound, vibrational_heat_capacity_j_kg_k,
};
use fs_thermochem::SpeciesId;

const TAU: f64 = core::f64::consts::TAU;

fn id(name: &str) -> SpeciesId {
    SpeciesId::new(name).expect("species id")
}

/// A calorically perfect test gas whose c_v = R_s / (gamma - 1) has room for
/// the declared reservoirs.
fn test_gas(gamma: f64, temperature: f64, pressure: f64) -> GasState {
    let spec = GasSpec {
        molar_mass: 28.9644e-3,
        gamma,
        sutherland_beta: 1.458e-6,
        sutherland_s: 110.4,
        conductivity: ConductivityModel::Eucken,
    };
    GasState::try_new(&spec, temperature, pressure).expect("test gas")
}

fn timed(tau_s: f64, pressure: f64) -> RelaxationRateLaw {
    RelaxationRateLaw::PartnerIndependent {
        p_tau_ref_pa_s: tau_s * pressure,
        t_ref_k: 293.15,
        exponent: 0.0,
        t_min_k: 100.0,
        t_max_k: 2000.0,
    }
}

fn vib(theta_k: f64, degeneracy: u8, rate: RelaxationRateLaw) -> RelaxationProcess {
    RelaxationProcess {
        reservoir: InternalReservoir::Vibrational(vec![VibrationalMode {
            theta_k,
            degeneracy,
        }]),
        rate,
    }
}

fn rot(degrees_of_freedom: u8, rate: RelaxationRateLaw) -> RelaxationProcess {
    RelaxationProcess {
        reservoir: InternalReservoir::Rotational { degrees_of_freedom },
        rate,
    }
}

fn species(name: &str, processes: Vec<RelaxationProcess>) -> SpeciesRelaxation {
    SpeciesRelaxation {
        species: id(name),
        processes,
    }
}

fn medium(gas: GasState, parts: &[(&str, f64)]) -> RelaxingMedium {
    RelaxingMedium::new(gas, parts.iter().map(|(name, x)| (id(name), *x)).collect())
        .expect("medium")
}

fn refusal_text(error: &MaterialError) -> String {
    error.to_string()
}

#[test]
fn g0_classical_limit_is_stokes_kirchhoff_bitwise() {
    let gas = test_gas(1.4, 293.15, 101_325.0);
    let law = RelaxationAbsorption::new(vec![species("A", vec![])]).expect("law");
    let state = law.evaluate(&medium(gas, &[("A", 1.0)])).expect("state");
    assert!(state.processes().is_empty());
    for f in [20.0, 440.0, 1_000.0, 8_000.0, 20_000.0, 1.0e6] {
        let omega = TAU * f;
        let alpha = state.absorption_np_per_m(omega).expect("alpha");
        let stokes = gas.stokes_kirchhoff_absorption(omega);
        assert_eq!(
            alpha.to_bits(),
            stokes.to_bits(),
            "f={f}: {alpha} vs {stokes}"
        );
    }
    println!(
        "{{\"bead\":\"M0.1-W2\",\"test\":\"g0_classical_limit\",\"verdict\":\"pass\",\"points\":6}}"
    );
}

#[test]
fn propagated_nonrelaxing_gas_uses_full_original_thermoviscous_branch() {
    use fs_material::fluid_acoustics::thermoviscous::absorption::ClassicalBulkAbsorption;
    let gas = test_gas(1.4, 293.15, 101_325.0);
    let molecular = RelaxationAbsorption::new(vec![species("A", vec![])])
        .unwrap()
        .evaluate(&medium(gas, &[("A", 1.0)]))
        .unwrap();
    let classical = ClassicalBulkAbsorption::from_material(&gas, 0.0).unwrap();
    for scaled_frequency in [1e-8, 1e-4, 0.01, 0.2, 1.0, 10.0] {
        let omega = scaled_frequency / classical.relaxation_time_s();
        let a = molecular.causal_wavenumber(omega).unwrap();
        let b = classical.thermoviscous_wavenumber(omega).unwrap();
        assert!((a - b).abs() / b.abs() < 3e-14);
        assert!((a.im / b.im - 1.0).abs() < 3e-14);
    }
}

#[test]
fn propagated_relaxing_gas_closes_its_original_energy_and_momentum() {
    use fs_math::c64::C64;
    let gas = test_gas(1.2, 293.15, 101_325.0);
    let law =
        RelaxationAbsorption::new(vec![species("A", vec![rot(2, timed(2e-8, gas.pressure))])])
            .unwrap();
    let state = law.evaluate(&medium(gas, &[("A", 1.0)])).unwrap();
    for omega in [10.0, 1e5, 1e7, 1e9] {
        let k = state.causal_wavenumber(omega).unwrap();
        let cv = state.caloric_response(omega).unwrap().cv_j_kg_k;
        // Peak velocity is one m/s; reconstruct the original perturbations.
        let density = k.scale(gas.density / omega);
        let temperature = k.scale(gas.pressure)
            / (cv.scale(omega * gas.density) + C64::new(0.0, gas.thermal_conductivity) * k * k);
        let pressure = density.scale(gas.specific_gas_constant * gas.temperature)
            + temperature.scale(gas.density * gas.specific_gas_constant);
        let momentum_pressure = k.recip().scale(omega * gas.density)
            + C64::new(0.0, 4.0 * gas.dynamic_viscosity / 3.0) * k;
        assert!((pressure - momentum_pressure).abs() / pressure.abs() < 3e-13);
    }
    for omega in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(state.causal_wavenumber(omega).is_err());
    }
}

#[test]
fn caloric_response_matches_independent_single_reservoir_bulk_modulus() {
    let gas = test_gas(1.25, 293.15, 101_325.0);
    let tau = 0.002;
    let law = RelaxationAbsorption::new(vec![species("A", vec![rot(2, timed(tau, gas.pressure))])])
        .unwrap();
    let state = law.evaluate(&medium(gas, &[("A", 1.0)])).unwrap();
    let cv0 = gas.specific_heat_cp - gas.specific_gas_constant;
    let cvi = cv0 - gas.specific_gas_constant;
    let cp0 = gas.specific_heat_cp;
    let cpi = cvi + gas.specific_gas_constant;
    for omega in [0.0, 1e-7, 10.0, 500.0, 3000.0, 1e8] {
        let response = state.caloric_response(omega).unwrap();
        // Independently eliminate the one reservoir's temperature from
        // (1 - i w tau) cv(w) = cv0 - i w tau cvi, using real arithmetic.
        let y = omega * tau;
        let denominator = cv0 * cv0 + y * y * cvi * cvi;
        let re = gas.pressure * (cp0 * cv0 + y * y * cpi * cvi) / denominator;
        let im = gas.pressure * y * (cp0 * cvi - cpi * cv0) / denominator;
        assert!((response.bulk_modulus_pa.re - re).abs() <= 3e-15 * re);
        assert!((response.bulk_modulus_pa.im - im).abs() <= 3e-14 * im.abs());
        assert_eq!(response.cp_j_kg_k.im, response.cv_j_kg_k.im);
        assert!(
            (response.cp_j_kg_k.re - response.cv_j_kg_k.re - gas.specific_gas_constant).abs()
                < 2e-13
        );
        assert!(response.bulk_modulus_pa.im <= 0.0);
        if omega > 0.0 {
            let k = state.relaxing_wavenumber(omega).unwrap();
            let identity =
                (k * k * response.bulk_modulus_pa).scale(1.0 / (gas.density * omega * omega));
            assert!((identity.re - 1.0).abs() < 2e-15 && identity.im.abs() < 2e-15);
        }
    }
    let dc = state.caloric_response(0.0).unwrap();
    assert!((dc.bulk_modulus_pa.re / gas.pressure - gas.gamma).abs() < 5e-16);
    assert_eq!(dc.bulk_modulus_pa.im, 0.0);
    let frozen = state.caloric_response(f64::MAX).unwrap();
    assert!((frozen.bulk_modulus_pa.re / gas.pressure - cpi / cvi).abs() < 5e-16);
    assert!(frozen.bulk_modulus_pa.im <= 0.0);
}

#[test]
fn caloric_response_does_not_invent_viscous_bulk_loss_or_accept_bad_frequency() {
    let gas = test_gas(1.4, 293.15, 101_325.0);
    let state = RelaxationAbsorption::new(vec![species("A", vec![])])
        .unwrap()
        .evaluate(&medium(gas, &[("A", 1.0)]))
        .unwrap();
    for omega in [0.0, 20.0, 1e5, f64::MAX] {
        let response = state.caloric_response(omega).unwrap();
        assert_eq!(response.bulk_modulus_pa.im, 0.0);
        assert!((response.bulk_modulus_pa.re / gas.pressure - gas.gamma).abs() < 5e-16);
    }
    assert!(gas.stokes_kirchhoff_absorption(1e5) > 0.0);
    for omega in [-1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(state.caloric_response(omega).is_err());
    }
}

/// Exact single relaxation in an otherwise frozen gas. With `e^{-iwt}`,
/// `c_v(w) = (c_v0 - i w tau c_vinf)/(1 - i w tau)` and likewise for `c_p`, so
/// `k^2 = (w/c0)^2 (1 - i w tau_v)/(1 - i w tau_p)` with
/// `tau_v = tau c_vinf/c_v0` and `tau_p = tau c_pinf/c_p0`. The phase of `k^2`,
/// `phi = atan(w tau_p) - atan(w tau_v)`, peaks at `w* = 1/sqrt(tau_v tau_p)`,
/// where `tan(phi*) = (r - 1/r)/2`, `r = sqrt(tau_p/tau_v)`. Since
/// `alpha lambda = 2 pi tan(phi/2)`, the peak absorption per wavelength is
/// `2 pi tan(phi*/2)`. Small-strength check (Pierce, Acoustics, Sec. 10-7):
/// `(alpha lambda)_max -> (pi/2) R_s C / (c_v c_p)`.
#[test]
fn g0_single_process_closed_form() {
    let p = 101_325.0;
    let t = 293.15;
    let gas = test_gas(1.4, t, p);
    let tau = 1.0e-5;
    let law = RelaxationAbsorption::new(vec![species("A", vec![vib(960.0, 2, timed(tau, p))])])
        .expect("law");
    let state = law.evaluate(&medium(gas, &[("A", 1.0)])).expect("state");
    let r_s = gas.specific_gas_constant;
    let cv0 = gas.specific_heat_cp - r_s;
    let c = state.processes()[0].heat_capacity_j_kg_k;
    let cvi = state.frozen_cv_j_kg_k();
    assert!(
        ((cv0 - cvi) - c).abs() <= 1e-12 * cv0,
        "frozen c_v bookkeeping"
    );
    let (cp0, cpi) = (cv0 + r_s, cvi + r_s);
    let tau_v = tau * cvi / cv0;
    let tau_p = tau * cpi / cp0;
    let omega_peak = 1.0 / (tau_v * tau_p).sqrt();
    let r = (tau_p / tau_v).sqrt();
    let phi = ((r - 1.0 / r) / 2.0).atan();
    let closed = TAU * (phi / 2.0).tan();
    let alpha_lambda = |omega: f64| {
        let k = state.relaxing_wavenumber(omega).expect("k");
        TAU * k.im / k.re
    };
    let at_peak = alpha_lambda(omega_peak);
    let rel = (at_peak - closed).abs() / closed;
    assert!(
        rel <= 1e-12,
        "peak alpha*lambda {at_peak} vs closed form {closed} (rel {rel:e})"
    );
    for side in [1.0 - 1e-3, 1.0 + 1e-3] {
        assert!(
            alpha_lambda(omega_peak * side) < at_peak,
            "peak is not a maximum at side {side}"
        );
    }
    let small_strength = core::f64::consts::FRAC_PI_2 * r_s * c / (cv0 * cp0);
    println!(
        "{{\"bead\":\"M0.1-W2\",\"test\":\"g0_single_process_closed_form\",\"inputs\":{{\"theta_K\":960,\"g\":2,\"tau_s\":{tau},\"T_K\":{t}}},\"observed\":{{\"alpha_lambda_max\":{at_peak:e},\"closed_form\":{closed:e},\"small_strength_pierce\":{small_strength:e},\"f_peak_Hz\":{}}},\"relative_error\":{rel:e},\"tolerance\":1e-12,\"verdict\":\"pass\"}}",
        omega_peak / TAU
    );
    // Equilibrium and frozen limits of the phase speed. The dispersion departs
    // from either limit as (w tau)^2 or (w tau)^-2 times (c_inf - c0)/c0 (about
    // 0.06 here), so the probes sit six and seven decades from the relaxation.
    let c0 = (r_s * t * cp0 / cv0).sqrt();
    let low = state.phase_speed_m_s(1e-6 / tau).expect("low");
    let high = state.phase_speed_m_s(1e7 / tau).expect("high");
    assert!(
        (low - c0).abs() / c0 < 1e-9,
        "low-frequency speed {low} vs equilibrium {c0}"
    );
    let ci = state.frozen_sound_speed_m_s();
    assert!(
        (high - ci).abs() / ci < 1e-9,
        "high-frequency speed {high} vs frozen {ci}"
    );
    // Sign: decay grows with path length (Im k > 0 under e^{i(kx - wt)}).
    let k = state.complex_wavenumber(omega_peak).expect("k");
    assert!(k.im > 0.0 && (-k.im * 2.0).exp() < (-k.im * 1.0).exp());
}

#[test]
fn g0_passive_over_random_admitted_states() {
    let mut rng = fs_rand::StreamKey {
        seed: 0x0018_5eed,
        kernel: 18,
        tile: 0,
    }
    .stream();
    let names = ["A", "B", "C", "D"];
    let mut checked = 0_u64;
    for _ in 0..10_000 {
        let t = 200.0 + 200.0 * rng.next_f64();
        let p = 1.0e3 * (200.0_f64).powf(rng.next_f64());
        let gas = test_gas(1.2, t, p);
        let n = 1 + rng.next_below(4) as usize;
        let mut data = Vec::new();
        let mut weights = Vec::new();
        for name in &names[..n] {
            let mut processes = Vec::new();
            if rng.next_below(2) == 1 {
                let dof = 2 + rng.next_below(2) as u8;
                let p_tau = 10.0_f64.powf(-8.0 + 10.0 * rng.next_f64());
                processes.push(rot(
                    dof,
                    RelaxationRateLaw::PartnerIndependent {
                        p_tau_ref_pa_s: p_tau,
                        t_ref_k: 300.0,
                        exponent: -2.0 + 4.0 * rng.next_f64(),
                        t_min_k: 100.0,
                        t_max_k: 500.0,
                    },
                ));
            }
            if rng.next_below(2) == 1 {
                let modes = (0..1 + rng.next_below(2))
                    .map(|_| VibrationalMode {
                        theta_k: 200.0 + 5_800.0 * rng.next_f64(),
                        degeneracy: 1,
                    })
                    .collect();
                let p_tau = 10.0_f64.powf(-8.0 + 10.0 * rng.next_f64());
                processes.push(RelaxationProcess {
                    reservoir: InternalReservoir::Vibrational(modes),
                    rate: RelaxationRateLaw::PartnerIndependent {
                        p_tau_ref_pa_s: p_tau,
                        t_ref_k: 300.0,
                        exponent: -2.0 + 4.0 * rng.next_f64(),
                        t_min_k: 100.0,
                        t_max_k: 500.0,
                    },
                });
            }
            data.push(species(name, processes));
            weights.push(0.05 + rng.next_f64());
        }
        let total: f64 = weights.iter().sum();
        let parts: Vec<(SpeciesId, f64)> = names[..n]
            .iter()
            .zip(&weights)
            .map(|(name, w)| (id(name), w / total))
            .collect();
        let law = RelaxationAbsorption::new(data).expect("law");
        let state = law
            .evaluate(&RelaxingMedium::new(gas, parts).expect("medium"))
            .expect("state");
        let r_s = gas.specific_gas_constant;
        let cv0 = gas.specific_heat_cp - r_s;
        let c0 = (r_s * t * (cv0 + r_s) / cv0).sqrt();
        let ci = state.frozen_sound_speed_m_s();
        for f in [10.0, 1.0e3, 1.0e5, 1.0e7] {
            let omega = TAU * f;
            let k = state.relaxing_wavenumber(omega).expect("k");
            let alpha = state.absorption_np_per_m(omega).expect("alpha");
            let speed = omega / k.re;
            assert!(
                k.im >= 0.0 && alpha >= 0.0,
                "active medium: Im k {} alpha {alpha}",
                k.im
            );
            assert!(
                speed >= c0 * (1.0 - 1e-12) && speed <= ci * (1.0 + 1e-12),
                "phase speed {speed} outside [{c0}, {ci}]"
            );
            checked += 1;
        }
    }
    println!(
        "{{\"bead\":\"M0.1-W2\",\"test\":\"g0_passive_over_random_admitted_states\",\"states\":10000,\"points\":{checked},\"verdict\":\"pass\"}}"
    );
}

// Eight-point Gauss-Legendre nodes and weights on [-1, 1].
const GL_X: [f64; 4] = [
    0.183_434_642_495_649_8,
    0.525_532_409_916_329,
    0.796_666_477_413_626_7,
    0.960_289_856_497_536_3,
];
const GL_W: [f64; 4] = [
    0.362_683_783_378_362,
    0.313_706_645_877_887_3,
    0.222_381_034_453_374_5,
    0.101_228_536_290_376_3,
];

fn gauss_legendre(a: f64, b: f64, panels: usize, f: &mut impl FnMut(f64) -> f64) -> f64 {
    let h = (b - a) / panels as f64;
    let mut sum = 0.0;
    for i in 0..panels {
        let mid = a + (i as f64 + 0.5) * h;
        for (x, w) in GL_X.iter().zip(GL_W) {
            sum += w * (f(mid - 0.5 * h * x) + f(mid + 0.5 * h * x));
        }
    }
    0.5 * h * sum
}

/// `1/c(w) - 1/c_inf = (2/pi) P int_0^inf alpha(w')/(w'^2 - w^2) dw'` for the
/// relaxing reservoirs (the Stokes-Kirchhoff term is a first-order attenuation
/// whose dispersion partner is outside this model and is excluded). The
/// singular part is subtracted (`P int_0^inf dw'/(w'^2 - w^2) = 0`) and the
/// regular integrand is integrated in `ln w'` with Gauss-Legendre panels on
/// [w_min, w_max], split at `w`. The tails are added analytically for the
/// `alpha(w)` part; the residual tail terms are bounded and reported.
#[test]
fn g0_kramers_kronig_consistency() {
    let p = 101_325.0;
    let gas = test_gas(1.25, 293.15, p);
    let law = RelaxationAbsorption::new(vec![
        species(
            "A",
            vec![rot(2, timed(2.0e-10, p)), vib(3352.0, 1, timed(5.0e-4, p))],
        ),
        species(
            "B",
            vec![
                vib(2239.1, 1, timed(5.0e-6, p)),
                vib(960.0, 2, timed(2.0e-7, p)),
            ],
        ),
    ])
    .expect("law");
    let state = law
        .evaluate(&medium(gas, &[("A", 0.7), ("B", 0.3)]))
        .expect("state");
    let alpha = |omega: f64| state.relaxing_wavenumber(omega).expect("k").im;
    let (w_min, w_max): (f64, f64) = (1.0e-4 / 5.0e-4, 1.0e6 / 2.0e-10);
    let inv_ci = 1.0 / state.frozen_sound_speed_m_s();
    let mut worst = 0.0_f64;
    for i in 0..13 {
        let f = 20.0 * 1000.0_f64.powf(i as f64 / 12.0);
        let w = TAU * f;
        let a_w = alpha(w);
        let mut integrand = |u: f64| {
            let wp = u.exp();
            wp * (alpha(wp) - a_w) / (wp * wp - w * w)
        };
        let (u_min, u0, u_max) = (w_min.ln(), w.ln(), w_max.ln());
        let lower = gauss_legendre(
            u_min,
            u0,
            ((u0 - u_min) / 0.05).ceil() as usize,
            &mut integrand,
        );
        let upper = gauss_legendre(
            u0,
            u_max,
            ((u_max - u0) / 0.05).ceil() as usize,
            &mut integrand,
        );
        let log_ratio = |big: f64| ((big + w) / (big - w)).ln() / (2.0 * w);
        // Analytic -alpha(w) parts of both tails, plus the alpha(w_max) plateau estimate above.
        let tail_low = a_w * ((w + w_min) / (w - w_min)).ln() / (2.0 * w);
        let tail_high = (alpha(w_max) - a_w) * log_ratio(w_max);
        let bound_low = alpha(w_min) * w_min / (w * w - w_min * w_min);
        let bound_high = (alpha(w_max) - alpha(w_max / 10.0)).abs() * log_ratio(w_max);
        let rhs = 2.0 / core::f64::consts::PI * (lower + upper + tail_low + tail_high);
        let lhs = state.relaxing_wavenumber(w).expect("k").re / w - inv_ci;
        let rel = (rhs - lhs).abs() / lhs.abs();
        let bound_rel = 2.0 / core::f64::consts::PI * (bound_low + bound_high) / lhs.abs();
        worst = worst.max(rel);
        println!(
            "{{\"bead\":\"M0.1-W2\",\"test\":\"g0_kramers_kronig_consistency\",\"f_Hz\":{f:.3},\"lhs\":{lhs:e},\"rhs\":{rhs:e},\"relative_error\":{rel:e},\"tail_bound_rel\":{bound_rel:e},\"tolerance\":1e-6}}"
        );
        assert!(bound_rel < 1e-8, "tail bound {bound_rel:e} at {f} Hz");
        assert!(
            rel <= 1e-6,
            "KK mismatch {rel:e} at {f} Hz: lhs {lhs:e} rhs {rhs:e}"
        );
    }
    println!(
        "{{\"bead\":\"M0.1-W2\",\"test\":\"g0_kramers_kronig_consistency\",\"worst\":{worst:e},\"verdict\":\"pass\"}}"
    );
}

fn iso_air_law() -> RelaxationAbsorption {
    RelaxationAbsorption::new(vec![
        species(
            "O2",
            vec![vib(
                2239.1,
                1,
                RelaxationRateLaw::Iso9613TerrestrialAir(IsoRelaxingSpecies::Oxygen),
            )],
        ),
        species(
            "N2",
            vec![vib(
                3352.0,
                1,
                RelaxationRateLaw::Iso9613TerrestrialAir(IsoRelaxingSpecies::Nitrogen),
            )],
        ),
        species("Ar", vec![]),
        // Declared non-relaxing for this vibrational comparison only: ISO's
        // formula carries no water or CO2 reservoir of its own.
        species("H2O", vec![]),
        species("CO2", vec![]),
    ])
    .expect("ISO air law")
}

#[test]
fn iso_rate_variant_is_the_standards_relaxation_frequency() {
    let law = iso_air_law();
    for (t, p, x_w) in [
        (293.15, 101_325.0, 0.0),
        (283.15, 90_000.0, 0.008),
        (313.15, 101_325.0, 0.03),
    ] {
        let gas = test_gas(1.4, t, p);
        let dry = 1.0 - x_w;
        let state = law
            .evaluate(&medium(
                gas,
                &[
                    ("N2", 0.781 * dry),
                    ("O2", 0.209 * dry),
                    ("Ar", 0.010 * dry),
                    ("H2O", x_w),
                ],
            ))
            .expect("state");
        let (fr_o, fr_n) = iso9613_relaxation_frequencies_hz(t, p, 100.0 * x_w).expect("iso fr");
        let tau_of = |name: &str| {
            state
                .processes()
                .iter()
                .find(|e| e.species.as_str() == name)
                .expect("process")
                .relaxation_time_s
        };
        assert_eq!(tau_of("O2").to_bits(), (1.0 / (TAU * fr_o)).to_bits());
        assert_eq!(tau_of("N2").to_bits(), (1.0 / (TAU * fr_n)).to_bits());
    }
}

/// G1-ISO (orchestrator ruling of 2026-10-23 on the bead): ISO's own
/// linearized expression with its `f_rO` and `f_rN` reproduces published
/// evaluations of the standard's formula. The ISO 9613-1 tables are paywalled
/// and are UNKNOWN here. The public-domain evaluation is Bass, Sutherland,
/// Zuckerwar, Blackstock and Hester 1995 (JASA 97:680, p. 682; a U.S.
/// Government work): 1000 Hz at 20 C, 10 % RH and 0.5 atm gives 1.078 dB per
/// 100 m. Gate: half the last printed digit plus 1e-3 relative.
#[test]
fn g1_iso_formula_reproduces_the_published_evaluation() {
    let db_km =
        iso9613_absorption_db_per_km(293.15, 0.5 * 101_325.0, 0.10, TAU * 1_000.0).expect("iso");
    let per_100_m = db_km / 10.0;
    let printed = 1.078;
    let band = 0.0005 + 1e-3 * printed;
    println!(
        "{{\"bead\":\"M0.1-W2\",\"test\":\"g1_iso_formula\",\"source\":\"Bass1995 p682\",\"observed_dB_100m\":{per_100_m},\"printed\":{printed},\"band\":{band}}}"
    );
    assert!(
        (per_100_m - printed).abs() <= band,
        "{per_100_m} dB/100 m vs printed {printed}"
    );
}

/// ISO's saturation law, `p_sat/p0 = 10^(-6.8346 (273.16/T)^1.261 + 4.6151)`,
/// turns a relative humidity into the molar water fraction on ISO's own terms.
fn iso_water_fraction(t: f64, p: f64, rh: f64) -> f64 {
    let c = -6.8346 * (273.16 / t).powf(1.261) + 4.6151;
    rh * 10.0_f64.powf(c) * 101_325.0 / p
}

/// G1-exact (orchestrator ruling of 2026-10-23 on the bead): the exact law's
/// vibrational absorption minus ISO 9613-1's equals an analytic strength term
/// plus an analytic dilution term, to within 1e-3 of alpha_ISO. Both terms are
/// computed here independently of the law. The grid is ISO's domain:
/// T -20..+50 C, RH 0.1..1 converted by ISO's saturation law, 1 atm and
/// 50 Hz..10 kHz. The classical term is excluded on both sides: ISO's
/// 1.84e-11 term includes rotation, which needs sourced rotational rates.
///
/// Expansion. Write `u = sum_j C_j D_j / c_vinf` with `D_j = 1/(1 - i w tau_j)`
/// and `a = R_s / c_pinf`. Then `c^2/c_inf^2 = 1 - a u + a u^2 + O(u^3)`, so
/// `k = (w/c_inf) [1 + (a/2) u + (3a^2/8 - a/2) u^2 + O(u^3)]`, where
/// `C_j = x_j R_s E(theta_j/T)` and `c_vinf = c_v - sum C_j`.
/// ISO's term for process j is the first-order piece under ISO's assumptions:
/// strength `(4/35) X_j (theta/T)^2 e^{-theta/T}`, `c = 343.23 (T/T0)^{1/2}`
/// and fixed `X_O2 = 0.209`, `X_N2 = 0.781`.
/// - Dilution term: `sum_j alpha_ISO,j (x_j/X_j - 1)`.
/// - Strength term: the second-order series with the actual state, minus
///   `sum_j alpha_ISO,j x_j/X_j`. It collects the Planck-Einstein factor
///   `(1 - e^{-theta/T})^{-2}`, the frozen heat capacities, `c_inf` against
///   ISO's `c`, and the second-order piece. These are logged separately.
///
/// The raw difference must also stay inside ISO's stated +-10 %, as a sanity
/// bound rather than the gate. It is applied only where the molar water
/// concentration is 0.05..5 %, the water range the bead states for ISO's
/// +-10 % class. ISO's Section 7 text is paywalled and was not read, so that
/// range is UNKNOWN to this test beyond the bead's statement. Saturated 40 C
/// and 50 C air (5.1..12.2 % water) lies above it; its dilution alone is
/// -5..-12 %. The decomposition gate covers every grid point.
#[test]
fn g1_exact_minus_iso_is_strength_plus_dilution() {
    let law = iso_air_law();
    let (p, theta) = (101_325.0, [2239.1, 3352.0]);
    let (iso_x, iso_a) = ([0.209, 0.781], [0.01275, 0.1068]);
    let mut worst_residual = 0.0_f64;
    let mut worst_raw = 0.0_f64;
    for t in [253.15, 273.15, 293.15, 313.15, 323.15] {
        for rh in [0.1, 0.3, 0.5, 0.7, 1.0] {
            let x_w = iso_water_fraction(t, p, rh);
            let dry = 1.0 - x_w;
            let gas = test_gas(1.4, t, p);
            let parts = [
                ("N2", 0.781 * dry),
                ("O2", 0.209 * dry),
                ("Ar", 0.010 * dry),
                ("H2O", x_w),
            ];
            let state = law.evaluate(&medium(gas, &parts)).expect("state");
            let (fr_o, fr_n) = iso9613_relaxation_frequencies_hz(t, p, 100.0 * x_w).expect("fr");
            let fr = [fr_o, fr_n];
            let x = [0.209 * dry, 0.781 * dry];
            // Independent strengths and frozen capacities of the test gas.
            let r_s = gas.specific_gas_constant;
            let cv = r_s / (gas.gamma - 1.0);
            let c_j: Vec<f64> = theta
                .iter()
                .zip(x)
                .map(|(&th, xj)| {
                    let u = th / t;
                    xj * r_s * u * u * u.exp() / (u.exp() - 1.0).powi(2)
                })
                .collect();
            let cvi = cv - c_j.iter().sum::<f64>();
            let cpi = cvi + r_s;
            let c_inf = (r_s * t * cpi / cvi).sqrt();
            let a = r_s / cpi;
            for i in 0..13 {
                let f = 50.0 * 200.0_f64.powf(f64::from(i) / 12.0);
                let (w, f2) = (TAU * f, f * f);
                let iso_j: Vec<f64> = (0..2)
                    .map(|j| {
                        f2 * (t / 293.15).powf(-2.5) * iso_a[j] * (-theta[j] / t).exp()
                            / (fr[j] + f2 / fr[j])
                    })
                    .collect();
                let iso: f64 = iso_j.iter().sum();
                // u = sum_j C_j D_j / c_vinf with D = (1 + i w tau)/(1 + (w tau)^2).
                let (mut u_re, mut u_im) = (0.0, 0.0);
                for j in 0..2 {
                    let wt = f / fr[j];
                    u_re += c_j[j] / cvi / (1.0 + wt * wt);
                    u_im += c_j[j] / cvi * wt / (1.0 + wt * wt);
                }
                let first = w / c_inf * (a / 2.0) * u_im;
                let second = w / c_inf * (3.0 * a * a / 8.0 - a / 2.0) * (2.0 * u_re * u_im);
                let series = first + second;
                let undiluted: f64 = (0..2).map(|j| iso_j[j] * x[j] / iso_x[j]).sum();
                let dilution: f64 = (0..2).map(|j| iso_j[j] * (x[j] / iso_x[j] - 1.0)).sum();
                let strength = series - undiluted;
                let exact = state.relaxing_wavenumber(w).expect("k").im;
                let residual = (exact - (iso + strength + dilution)) / iso;
                let raw = (exact - iso) / iso;
                worst_residual = worst_residual.max(residual.abs());
                if (0.05..=5.0).contains(&(100.0 * x_w)) {
                    worst_raw = worst_raw.max(raw.abs());
                }
                println!(
                    "{{\"bead\":\"M0.1-W2\",\"test\":\"g1_exact_decomposition\",\"T_K\":{t},\"RH\":{rh},\"x_H2O\":{x_w:e},\"f_Hz\":{f:.2},\"alpha_iso\":{iso:e},\"raw\":{raw:e},\"strength_first_order\":{:e},\"strength_second_order\":{:e},\"dilution\":{:e},\"residual\":{residual:e}}}",
                    (first - undiluted) / iso,
                    second / iso,
                    dilution / iso
                );
                assert!(
                    residual.abs() <= 1e-3,
                    "decomposition residual {residual:e} at T={t} RH={rh} f={f}"
                );
                if (0.05..=5.0).contains(&(100.0 * x_w)) {
                    assert!(
                        raw.abs() <= 0.10,
                        "raw difference {raw:e} outside ISO's +-10 % at T={t} RH={rh} f={f}"
                    );
                }
            }
        }
    }
    println!(
        "{{\"bead\":\"M0.1-W2\",\"test\":\"g1_exact_decomposition\",\"worst_residual\":{worst_residual:e},\"worst_raw_in_domain\":{worst_raw:e},\"tolerance\":1e-3,\"sanity_band\":0.10}}"
    );
}

#[test]
fn refuses_species_without_relaxation_data() {
    let gas = test_gas(1.3, 293.15, 101_325.0);
    let law = RelaxationAbsorption::new(vec![species("N2", vec![])]).expect("law");
    let error = law
        .evaluate(&medium(gas, &[("N2", 0.96), ("CO2", 0.04)]))
        .expect_err("CO2 without data");
    assert!(refusal_text(&error).contains("CO2"), "{error}");
    // Zero fraction: absent, so no data is required.
    law.evaluate(&medium(gas, &[("N2", 1.0), ("CO2", 0.0)]))
        .expect("zero fraction is absent");
}

#[test]
fn refuses_collision_partner_without_rate() {
    let p = 101_325.0;
    let gas = test_gas(1.3, 293.15, p);
    let partner = |name: &str| PartnerRate {
        partner: id(name),
        ln_p_tau_pa_s: -4.0,
        landau_teller_slope_k13: 10.0,
        t_min_k: 200.0,
        t_max_k: 300.0,
    };
    let law = RelaxationAbsorption::new(vec![
        species(
            "O2",
            vec![vib(
                2239.1,
                1,
                RelaxationRateLaw::CollisionPartners(vec![partner("O2"), partner("N2")]),
            )],
        ),
        species("N2", vec![]),
        species("He", vec![]),
    ])
    .expect("law");
    let state = law
        .evaluate(&medium(gas, &[("O2", 0.2), ("N2", 0.8)]))
        .expect("all partners rated");
    // Mixture rule: 1/(p tau) = sum x_k/(p tau_k); both partners share one law here.
    let p_tau = (-4.0_f64 + 10.0 * (293.15_f64).powf(-1.0 / 3.0)).exp();
    let expected = p_tau / p;
    let tau = state.processes()[0].relaxation_time_s;
    assert!(
        (tau - expected).abs() <= 1e-12 * expected,
        "{tau} vs {expected}"
    );
    let error = law
        .evaluate(&medium(gas, &[("O2", 0.2), ("He", 0.8)]))
        .expect_err("He partner");
    assert!(refusal_text(&error).contains("He"), "{error}");
}

#[test]
fn refuses_outside_rate_validity() {
    let p = 101_325.0;
    let law = RelaxationAbsorption::new(vec![species(
        "A",
        vec![vib(
            960.0,
            2,
            RelaxationRateLaw::PartnerIndependent {
                p_tau_ref_pa_s: 1.0,
                t_ref_k: 300.0,
                exponent: -1.0,
                t_min_k: 250.0,
                t_max_k: 300.0,
            },
        )],
    )])
    .expect("law");
    law.evaluate(&medium(test_gas(1.3, 300.0, p), &[("A", 1.0)]))
        .expect("bound passes");
    law.evaluate(&medium(test_gas(1.3, 250.0, p), &[("A", 1.0)]))
        .expect("lower bound passes");
    let error = law
        .evaluate(&medium(test_gas(1.3, 300.0 + 1e-9, p), &[("A", 1.0)]))
        .expect_err("bound + 1e-9 refuses");
    assert!(refusal_text(&error).contains("valid for T"), "{error}");
}

#[test]
fn process_cap_and_cap_plus_one() {
    let p = 101_325.0;
    let build = |count: usize| {
        let names = ["A", "B", "C", "D", "E", "F", "G", "H", "I"];
        let data: Vec<SpeciesRelaxation> = (0..count.div_ceil(4))
            .map(|s| {
                let n = (count - 4 * s).min(4);
                species(
                    names[s],
                    (0..n)
                        .map(|j| vib(1000.0 + 100.0 * j as f64, 1, timed(1e-5, p)))
                        .collect(),
                )
            })
            .collect();
        RelaxationAbsorption::new(data)
    };
    let law = build(MAX_RELAXATION_PROCESSES).expect("cap passes");
    let total: usize = law.species().iter().map(|s| s.processes.len()).sum();
    assert_eq!(total, MAX_RELAXATION_PROCESSES);
    let error = build(MAX_RELAXATION_PROCESSES + 1).expect_err("cap + 1 refuses");
    assert!(
        refusal_text(&error).contains("MAX_RELAXATION_PROCESSES"),
        "{error}"
    );
}

#[test]
fn iso_variant_refuses_non_air() {
    let law = RelaxationAbsorption::new(vec![
        species(
            "O2",
            vec![vib(
                2239.1,
                1,
                RelaxationRateLaw::Iso9613TerrestrialAir(IsoRelaxingSpecies::Oxygen),
            )],
        ),
        species(
            "N2",
            vec![vib(
                3352.0,
                1,
                RelaxationRateLaw::Iso9613TerrestrialAir(IsoRelaxingSpecies::Nitrogen),
            )],
        ),
        species("He", vec![]),
        species("Ar", vec![]),
        species("H2O", vec![]),
        species("CO2", vec![]),
    ])
    .expect("law");
    let gas = test_gas(1.4, 293.15, 101_325.0);
    let heliox = law
        .evaluate(&medium(gas, &[("He", 0.8), ("O2", 0.2)]))
        .expect_err("heliox");
    assert!(refusal_text(&heliox).contains("He"), "{heliox}");
    let breath = law
        .evaluate(&medium(
            gas,
            &[
                ("N2", 0.70),
                ("O2", 0.16),
                ("Ar", 0.0083),
                ("CO2", 0.04),
                ("H2O", 0.0917),
            ],
        ))
        .expect_err("breath");
    assert!(
        refusal_text(&breath).contains("terrestrial air"),
        "{breath}"
    );
    let enriched = law
        .evaluate(&medium(gas, &[("N2", 0.75), ("O2", 0.24), ("Ar", 0.01)]))
        .expect_err("O2-enriched air");
    assert!(
        refusal_text(&enriched).contains("terrestrial air"),
        "{enriched}"
    );
    let pure_co2 = medium(gas, &[("CO2", 1.0)]);
    let outside_preset = RelaxationAbsorption::iso9613_terrestrial_air()
        .expect("ISO preset")
        .evaluate(&pure_co2)
        .expect_err("CO2 with no active ISO reservoirs is outside the preset domain");
    assert!(refusal_text(&outside_preset).contains("terrestrial air"), "{outside_preset}");
    let explicit = RelaxationAbsorption::new(vec![species("CO2", vec![])])
        .expect("explicit zero-reservoir law")
        .evaluate(&pure_co2)
        .expect("authored CO2 law admits its own medium");
    assert!(explicit.processes().is_empty());

    // The ISO law belongs to the named species' vibration only.
    let misplaced = RelaxationAbsorption::new(vec![species(
        "N2",
        vec![vib(
            3352.0,
            1,
            RelaxationRateLaw::Iso9613TerrestrialAir(IsoRelaxingSpecies::Oxygen),
        )],
    )])
    .expect_err("ISO O2 law on N2");
    assert!(refusal_text(&misplaced).contains("O2"), "{misplaced}");
}

#[test]
fn refuses_overdeclared_heat_capacity_and_bad_composition() {
    let p = 101_325.0;
    // gamma 1.4: c_v = 2.5 R_s; rotation (1 R_s) plus three fully excited
    // modes cannot fit above translation (1.5 R_s).
    let law = RelaxationAbsorption::new(vec![species(
        "A",
        vec![
            rot(2, timed(1e-9, p)),
            RelaxationProcess {
                reservoir: InternalReservoir::Vibrational(vec![VibrationalMode {
                    theta_k: 10.0,
                    degeneracy: 3,
                }]),
                rate: timed(1e-5, p),
            },
        ],
    )])
    .expect("law");
    let error = law
        .evaluate(&medium(test_gas(1.4, 293.15, p), &[("A", 1.0)]))
        .expect_err("over-declared");
    assert!(refusal_text(&error).contains("translation"), "{error}");
    let gas = test_gas(1.4, 293.15, p);
    assert!(
        RelaxingMedium::new(gas, vec![(id("A"), 0.5), (id("B"), 0.4)]).is_err(),
        "sum 0.9"
    );
    assert!(
        RelaxingMedium::new(gas, vec![(id("A"), 0.5), (id("A"), 0.5)]).is_err(),
        "duplicate"
    );
    assert!(
        RelaxingMedium::new(gas, vec![(id("A"), 1.5), (id("B"), -0.5)]).is_err(),
        "outside [0,1]"
    );
}

/// IRP pexfp.371 Gate G0: the rate-free bound is attained to machine precision
/// by the single-reservoir closed form at its analytical peak `x* = ω τ*`,
/// bounds every relaxation time across decades, and bounds arbitrary
/// multi-reservoir complex-c_v cross terms without exception.
#[test]
fn g0_rate_free_bound_attained_at_peak_and_bounds_multi_reservoir_cross_terms() {
    let p = 101_325.0;
    let t = 293.15;
    let omega = TAU * 8_000.0;

    // Test weak (air-like), moderate (CO2-like), and strong (SF6-like) relaxation.
    let cases = [
        (1.40, 2239.1_f64, 1_u8, 0.21_f64),
        (1.29, 960.0_f64, 2_u8, 0.50_f64),
        (1.10, 500.0_f64, 6_u8, 1.00_f64),
    ];
    for (gamma, theta_k, degeneracy, mole_frac) in cases {
        let gas = test_gas(gamma, t, p);
        let modes = [VibrationalMode { theta_k, degeneracy }];
        let c_rel = vibrational_heat_capacity_j_kg_k(&gas, mole_frac, &modes).unwrap();
        let bound = rate_free_reservoir_bound(&gas, c_rel).unwrap();
        let max_rel = bound.max_relaxing_absorption_np_per_m(&gas, omega).unwrap();
        let max_tot = bound.max_total_absorption_np_per_m(&gas, omega).unwrap();

        // Single-reservoir attainment at exact analytical peak tau* = x* / omega.
        let tau_star = bound.peak_relaxation_omega_tau / omega;
        let single_law = RelaxationAbsorption::new(vec![
            species("A", vec![vib(theta_k, degeneracy, timed(tau_star, p))]),
            species("B", vec![]),
        ])
        .unwrap();
        let m = if (1.0 - mole_frac).abs() > 0.0 {
            medium(gas, &[("A", mole_frac), ("B", 1.0 - mole_frac)])
        } else {
            medium(gas, &[("A", 1.0)])
        };
        let state_star = single_law.evaluate(&m).unwrap();
        let exact_rel = state_star.relaxing_wavenumber(omega).unwrap().im;
        let exact_tot = state_star.complex_wavenumber(omega).unwrap().im;
        assert!(
            (exact_rel - max_rel).abs() <= 1.0e-12 * max_rel,
            "G0 attainment failed for gamma={gamma}: exact={exact_rel:e} bound={max_rel:e}"
        );
        assert!(
            (exact_tot - max_tot).abs() <= 1.0e-12 * max_tot,
            "G0 total attainment failed for gamma={gamma}: exact={exact_tot:e} bound={max_tot:e}"
        );

        // Sweep relaxation times across 8 decades around tau*.
        for step in -40..=40 {
            let tau = tau_star * 10.0_f64.powf(f64::from(step) * 0.1);
            let swept = RelaxationAbsorption::new(vec![
                species("A", vec![vib(theta_k, degeneracy, timed(tau, p))]),
                species("B", vec![]),
            ])
            .unwrap()
            .evaluate(&m)
            .unwrap();
            let alpha = swept.relaxing_wavenumber(omega).unwrap().im;
            assert!(
                alpha <= max_rel * (1.0 + 1.0e-13),
                "single-reservoir sweep exceeded bound at step={step}: {alpha:e} > {max_rel:e}"
            );
        }
    }

    // Multi-reservoir cross-term proof check: split total relaxing heat capacity
    // across 3 reservoirs with distinct relaxation times spanning 6 decades.
    let gas = test_gas(1.25, t, p);
    let r_s = gas.specific_gas_constant;
    let modes_a = [VibrationalMode { theta_k: 600.0, degeneracy: 2 }];
    let modes_b = [VibrationalMode { theta_k: 960.0, degeneracy: 2 }];
    let modes_c = [VibrationalMode { theta_k: 1800.0, degeneracy: 1 }];
    let c_total = vibrational_heat_capacity_j_kg_k(&gas, 0.35, &modes_a).unwrap()
        + vibrational_heat_capacity_j_kg_k(&gas, 0.40, &modes_b).unwrap()
        + vibrational_heat_capacity_j_kg_k(&gas, 0.25, &modes_c).unwrap();
    assert!(c_total > 0.5 * r_s, "strong multi-reservoir test requires large C_rel");
    let bound = rate_free_reservoir_bound(&gas, c_total).unwrap();
    let max_rel = bound.max_relaxing_absorption_np_per_m(&gas, omega).unwrap();
    let m3 = medium(gas, &[("A", 0.35), ("B", 0.40), ("C", 0.25)]);
    let tau_grid = [1.0e-8, 3.0e-7, 5.0e-6, 2.0e-5, 1.0e-4, 2.0e-3];
    for &t1 in &tau_grid {
        for &t2 in &tau_grid {
            for &t3 in &tau_grid {
                let law = RelaxationAbsorption::new(vec![
                    species("A", vec![vib(600.0, 2, timed(t1, p))]),
                    species("B", vec![vib(960.0, 2, timed(t2, p))]),
                    species("C", vec![vib(1800.0, 1, timed(t3, p))]),
                ])
                .unwrap();
                let st = law.evaluate(&m3).unwrap();
                let alpha = st.relaxing_wavenumber(omega).unwrap().im;
                assert!(
                    alpha <= max_rel * (1.0 + 1.0e-13),
                    "multi-reservoir ({t1:e},{t2:e},{t3:e}) exceeded bound: {alpha:e} > {max_rel:e}"
                );
            }
        }
    }

    // Zero-reservoir monatomic gas reduces bitwise to Stokes-Kirchhoff.
    let ar_gas = test_gas(5.0 / 3.0, t, p);
    let ar_med = medium(ar_gas, &[("Ar", 1.0)]);
    let ar_bound = rate_free_vibrational_bound(&ar_med).unwrap().unwrap();
    assert_eq!(ar_bound.peak_dimensionless_im_sqrt, 0.0);
    assert_eq!(
        ar_bound.max_total_absorption_np_per_m(&ar_gas, omega).unwrap().to_bits(),
        ar_gas.stokes_kirchhoff_absorption(omega).to_bits()
    );

    // Unknown species returns Ok(None) rather than guessing zero modes.
    let unknown = medium(gas, &[("N2", 0.9), ("CH4", 0.1)]);
    assert_eq!(rate_free_vibrational_bound(&unknown).unwrap(), None);
    // Refusals on bad inputs.
    assert!(rate_free_reservoir_bound(&gas, -1.0).is_err());
    assert!(rate_free_reservoir_bound(&gas, gas.specific_heat_cp).is_err());
    assert!(bound.max_relaxing_absorption_np_per_m(&gas, 0.0).is_err());
}

/// IRP pexfp.371 Gate G1: the rate-free vibrational + Stokes-Kirchhoff bound
/// is at or above ISO 9613-1 for terrestrial air over ISO's entire table domain
/// (-20..+50 C, 10..100 % RH, 1 atm, 50 Hz..24 kHz).
#[test]
fn g1_rate_free_bound_dominates_iso9613_over_whole_table_domain() {
    use fs_material::iso9613::iso9613_absorption_neper_per_m;
    let p = 101_325.0;
    let mut worst_ratio = 0.0_f64;
    let mut points = 0_usize;
    for t_c in (-20..=50).step_by(5) {
        // From hundredths: 273.15 - 20 rounds just below the law's 253.15 K limit.
        let t_k = f64::from(27_315 + 100 * t_c) / 100.0;
        for rh_pct in (10..=100).step_by(10) {
            let rh = f64::from(rh_pct) / 100.0;
            let gas = GasState::try_new_moist_air(t_k, p, rh).unwrap();
            let x_w = gas.water_mole_fraction;
            let dry = 1.0 - x_w;
            let med = medium(
                gas,
                &[
                    ("N2", 0.780_84 * dry / 0.999_97),
                    ("O2", 0.209_476 * dry / 0.999_97),
                    ("Ar", 0.009_34 * dry / 0.999_97),
                    ("CO2", 0.000_314 * dry / 0.999_97),
                    ("H2O", x_w),
                ],
            );
            let rf = rate_free_vibrational_bound(&med)
                .unwrap()
                .expect("terrestrial air species all have known vibrational modes");
            for f_hz in [50.0, 125.0, 500.0, 1_000.0, 4_000.0, 8_000.0, 10_000.0, 20_000.0, 24_000.0] {
                let omega = TAU * f_hz;
                let iso = iso9613_absorption_neper_per_m(t_k, p, rh, omega).unwrap();
                let bound = rf.max_total_absorption_np_per_m(&gas, omega).unwrap();
                assert!(
                    bound >= iso,
                    "rate-free bound {bound:e} fell below ISO {iso:e} at {t_c} C, RH {rh_pct}%, {f_hz} Hz"
                );
                worst_ratio = worst_ratio.max(iso / bound);
                points += 1;
            }
        }
    }
    assert!(worst_ratio < 1.0 && worst_ratio > 0.5);
    println!(
        "{{\"bead\":\"pexfp.371\",\"test\":\"g1_iso_table_domain\",\"points\":{points},\"max_iso_over_bound\":{worst_ratio:.6}}}"
    );
}

/// IRP pexfp.371 planted negative + SF6 coverage:
/// - Omitting CO2's vibrational modes produces a bound strictly below the exact
///   complex-c_v law for 4 % CO2 (exhaled breath) with a declared CO2 rate;
/// - Including CO2's modes (960 K x2, 1997 K, 3380 K) strictly bounds it;
/// - SF6's 15 vibrational modes (NIST CCCBDB / Shimanouchi) strictly bound
///   declared-rate SF6 absorption and vastly exceed standard air.
#[test]
fn planted_negative_omitting_co2_modes_falls_below_exact_4_percent_co2_and_sf6_covered() {
    let p = 101_325.0;
    let t = 293.15;
    let gas = test_gas(1.385, t, p);
    let breath = medium(
        gas,
        &[("N2", 0.78), ("O2", 0.16), ("CO2", 0.04), ("H2O", 0.02)],
    );
    let full_bound = rate_free_vibrational_bound(&breath).unwrap().unwrap();

    // Planted negative: omit CO2's modes (only O2, N2, H2O vibrational heat capacity).
    let cv_without_co2 = vibrational_heat_capacity_j_kg_k(
        &gas,
        0.16,
        known_species_vibrational_modes("O2").unwrap(),
    )
    .unwrap()
        + vibrational_heat_capacity_j_kg_k(
            &gas,
            0.78,
            known_species_vibrational_modes("N2").unwrap(),
        )
        .unwrap()
        + vibrational_heat_capacity_j_kg_k(
            &gas,
            0.02,
            known_species_vibrational_modes("H2O").unwrap(),
        )
        .unwrap();
    let without_co2_bound = rate_free_reservoir_bound(&gas, cv_without_co2).unwrap();

    // Exact complex-c_v law for 4 % CO2 with a declared relaxation time near 8 kHz.
    let co2_modes = known_species_vibrational_modes("CO2").unwrap().to_vec();
    let declared_tau_co2 = 1.0 / (TAU * 8_000.0);
    let exact_law = RelaxationAbsorption::new(vec![
        species("N2", vec![vib(3352.0, 1, timed(1.0 / (TAU * 300.0), p))]),
        species("O2", vec![vib(2239.1, 1, timed(1.0 / (TAU * 30_000.0), p))]),
        species(
            "CO2",
            vec![RelaxationProcess {
                reservoir: InternalReservoir::Vibrational(co2_modes),
                rate: timed(declared_tau_co2, p),
            }],
        ),
        species("H2O", vec![]),
    ])
    .unwrap();
    let exact_state = exact_law.evaluate(&breath).unwrap();
    let omega = TAU * 8_000.0;
    let exact_alpha = exact_state.complex_wavenumber(omega).unwrap().im;
    let full_alpha = full_bound.max_total_absorption_np_per_m(&gas, omega).unwrap();
    let omitted_alpha = without_co2_bound
        .max_total_absorption_np_per_m(&gas, omega)
        .unwrap();

    assert!(
        full_alpha >= exact_alpha,
        "full rate-free bound {full_alpha:e} must cover exact 4% CO2 {exact_alpha:e}"
    );
    assert!(
        omitted_alpha < exact_alpha,
        "planted negative failed: bound without CO2 ({omitted_alpha:e}) was not below exact 4% CO2 ({exact_alpha:e})"
    );

    // SF6: 6 distinct O_h frequencies totaling 15 vibrational modes.
    let sf6_modes = known_species_vibrational_modes("SF6").unwrap();
    let total_deg: u32 = sf6_modes.iter().map(|m| u32::from(m.degeneracy)).sum();
    assert_eq!(total_deg, 15, "SF6 has 3*7 - 6 = 15 vibrational modes");
    // Pure SF6 at 298.15 K has cp ≈ 97.3 J/(mol K) => gamma ≈ 1.0935, M = 0.146055 kg/mol.
    let sf6_spec = GasSpec {
        molar_mass: 0.146_055,
        gamma: 1.0935,
        sutherland_beta: 1.2e-6,
        sutherland_s: 200.0,
        conductivity: ConductivityModel::Eucken,
    };
    let sf6_gas = GasState::try_new(&sf6_spec, 298.15, p).unwrap();
    let sf6_med = medium(sf6_gas, &[("SF6", 1.0)]);
    let sf6_bound = rate_free_vibrational_bound(&sf6_med).unwrap().unwrap();
    let sf6_tau = sf6_bound.peak_relaxation_omega_tau / omega;
    let sf6_exact = RelaxationAbsorption::new(vec![species(
        "SF6",
        vec![RelaxationProcess {
            reservoir: InternalReservoir::Vibrational(sf6_modes.to_vec()),
            rate: timed(sf6_tau, p),
        }],
    )])
    .unwrap()
    .evaluate(&sf6_med)
    .unwrap()
    .complex_wavenumber(omega)
    .unwrap()
    .im;
    let sf6_max = sf6_bound
        .max_total_absorption_np_per_m(&sf6_gas, omega)
        .unwrap();
    assert!(
        (sf6_exact - sf6_max).abs() <= 1.0e-12 * sf6_max,
        "SF6 bound must be attained at peak: {sf6_exact:e} vs {sf6_max:e}"
    );
    assert!(
        sf6_max > 10.0 * full_alpha,
        "pure SF6 rate-free bound ({sf6_max:e}) must vastly exceed 4% CO2 breath ({full_alpha:e})"
    );
}
