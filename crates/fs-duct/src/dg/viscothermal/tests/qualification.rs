use super::*;
use crate::resonance::{
    ResonanceError, ResonanceOptions, ResponseResonance, refine_response_resonance,
};
use fs_la::eigen_complex::lu_complex;
use std::f64::consts::{LN_2, TAU};

const WALL_BAND_HZ: [f64; 2] = [20.0, 20_000.0];
const WALL_TOLERANCE: f64 = 1e-4;
const PEAK_OPTIONS: ResonanceOptions = ResonanceOptions {
    relative_frequency_tolerance: 1e-8,
    relative_bandwidth_tolerance: 1e-4,
    max_evaluations: 128,
};
const INLET: PortId = PortId(7);

fn peak_fixtures() -> [(&'static str, Duct, [f64; 2]); 3] {
    [
        (
            "regular-cylinder",
            Segment::Cylinder {
                radius: 0.0073,
                length: 0.57,
            },
            [75.0, 225.0],
        ),
        (
            "narrow-cylinder",
            Segment::Cylinder {
                radius: 0.001,
                length: 0.05,
            },
            [500.0, 2800.0],
        ),
        (
            "cone",
            Segment::Cone {
                inlet_radius: 0.004,
                outlet_radius: 0.020,
                length: 0.6,
            },
            [150.0, 280.0],
        ),
    ]
    .map(|(name, segment, range_hz)| {
        (
            name,
            Duct {
                segments: vec![segment],
            },
            range_hz,
        )
    })
}

fn full_band_duct(fixture: &Duct, gas: &GasState, elements: usize, order: usize) -> DgDuct {
    let duct = DgDuct::new(
        fixture,
        gas,
        DgMesh { elements, order },
        DgBoundary::Port(INLET),
        DgBoundary::IdealOpen,
    )
    .unwrap();
    let poles = fs_phs::ZkDiffusiveBasis::FITTED_WIDE_BAND_POLES;
    if matches!(&fixture.segments[0], Segment::Cone { .. }) {
        duct.with_spatial_viscothermal(DgWallResolution {
            poles_per_field: poles,
            quadrature_points: if elements == 1 { 10 } else { 6 },
            band_rad_s: WALL_BAND_HZ.map(|hz| hz * TAU),
            maximum_relative_error: WALL_TOLERANCE,
        })
        .unwrap()
    } else {
        duct.with_viscothermal(poles, WALL_BAND_HZ, WALL_TOLERANCE)
            .unwrap()
    }
}

fn bessel_peak(fixture: &Duct, gas: &GasState, range_hz: [f64; 2]) -> ResponseResonance {
    refine_response_resonance(
        range_hz.map(|hz| hz * TAU),
        PEAK_OPTIONS,
        |omega| {
            input_impedance(
                fixture,
                gas,
                omega,
                LossModel::Bessel,
                Termination::IdealOpen,
            )
            .map(|response| response.impedance)
        },
        || false,
    )
    .unwrap()
}

fn spatial_peak(duct: &DgDuct, range_hz: [f64; 2]) -> Result<ResponseResonance, ResonanceError> {
    refine_response_resonance(
        range_hz.map(|hz| hz * TAU),
        PEAK_OPTIONS,
        |omega| {
            duct.harmonic_response(
                omega,
                &[(INLET, C64::ONE)],
                2_000_000_000,
                1e-10,
                &mut || false,
            )
            .map(|response| response.ports[0].pressure_pa)
        },
        || false,
    )
}

fn peak_errors(omega: f64, response: C64, reference: &ResponseResonance) -> (f64, f64) {
    let cents = 1200.0 * det::ln(omega / reference.angular_frequency_rad_s) / LN_2;
    let magnitude = (response.abs() / reference.response.abs() - 1.0).abs();
    (cents, magnitude)
}

#[test]
fn dg_lossy_impedance_matches_bessel_tmm() {
    let gas = air(101325.0);
    for (name, fixture, range) in peak_fixtures() {
        let oracle = bessel_peak(&fixture, &gas, range);
        for (elements, order) in [(1, 2), (1, 3), (1, 4), (2, 3), (4, 3)] {
            let duct = full_band_duct(&fixture, &gas, elements, order);
            let candidate = match spatial_peak(&duct, range) {
                Ok(candidate) => candidate,
                Err(ResonanceError::PeakNotBracketed)
                    if name == "cone" && (elements, order) == (1, 2) =>
                {
                    println!("fixture={name} elements={elements} order={order} bracket=refused");
                    continue;
                }
                Err(error) => panic!("{name} h={elements} p={order}: {error:?}"),
            };
            let (cents, magnitude) = peak_errors(
                candidate.angular_frequency_rad_s,
                candidate.response,
                &oracle,
            );
            println!(
                "{{\"case\":\"dg-lossy-impedance\",\"fixture\":\"{name}\",\"elements\":{elements},\"order\":{order},\"cents\":{cents:.12e},\"relative_magnitude\":{magnitude:.12e}}}"
            );
            if order == 4 || elements == 4 {
                assert!(cents.abs() <= 1.0 && magnitude <= 0.01);
            }
        }
    }
}

// Solve the discrete periodic fixed point directly using the production
// held-input matrices. This isolates clock error from transient settling.
fn held_response(duct: &DgDuct, step: &DgPropagator, omega: f64, verify_step: bool) -> C64 {
    let PropagatorKernel::DenseSeries {
        phi0,
        dt_phi1,
        port_cols_phi1,
        port_cols_phi2,
        ports,
        ..
    } = &step.kernel
    else {
        panic!("expected the dense held-input propagator");
    };
    assert_eq!(ports.len(), 1);
    let n = step.total_dofs;
    let (sine, cosine) = det::sin_cos(omega * step.dt);
    let z = C64::new(cosine, -sine);
    let mut shifted: Vec<_> = phi0.iter().map(|value| C64::from_re(-value)).collect();
    for index in 0..n {
        let diagonal = index * n + index;
        shifted[diagonal] = shifted[diagonal] + z;
    }
    let mut state: Vec<_> = port_cols_phi1[0]
        .iter()
        .copied()
        .map(C64::from_re)
        .collect();
    lu_complex(&shifted, n).unwrap().solve(&mut state);
    let mut pressure_integral = C64::ZERO;
    for (index, &weight) in ports[0].1.iter().enumerate() {
        let mut integrand = C64::from_re(port_cols_phi2[0][index]);
        for (column, &value) in state.iter().enumerate() {
            integrand = integrand + value.scale(dt_phi1[index * n + column]);
        }
        pressure_integral = pressure_integral + integrand.scale(weight);
    }
    let pressure = pressure_integral.scale(1.0 / step.dt);
    if verify_step {
        let mut actual = C64::ZERO;
        for imaginary in [false, true] {
            let component = |value: C64| if imaginary { value.im } else { value.re };
            let mut initial = duct.zero_state();
            initial.tilde = state.iter().copied().map(component).collect();
            initial.initial_energy_j = initial.stored_energy_j();
            initial.nodal_dirty = true;
            let output = step
                .step(
                    &mut initial,
                    &[PortInput {
                        id: INLET,
                        effort: if imaginary { 0.0 } else { 1.0 },
                    }],
                )
                .unwrap();
            if imaginary {
                actual.im = output.port_outputs[0].conjugate_rate;
            } else {
                actual.re = output.port_outputs[0].conjugate_rate;
            }
            let mut residual = 0.0;
            let mut norm = 0.0;
            for (&actual, &current) in initial.tilde.iter().zip(&state) {
                let expected = component(z * current);
                residual += (actual - expected).powi(2);
                norm += expected.powi(2);
            }
            assert!(det::sqrt(residual / norm) < 1e-10);
        }
        assert!((actual - pressure).abs() / pressure.abs() < 1e-10);
    }
    pressure
}

#[test]
#[ignore = "expensive 19-pole native clock qualification"]
fn dg_lossy_impedance_clock_ladder() {
    let gas = air(101325.0);
    for (name, fixture, range) in peak_fixtures() {
        let oracle = bessel_peak(&fixture, &gas, range);
        let duct = full_band_duct(&fixture, &gas, 1, 4);
        let spatial = spatial_peak(&duct, range).unwrap();
        let reference = oracle.angular_frequency_rad_s;
        let mut previous = f64::INFINITY;
        for samples in [16, 32, 64] {
            let dt = TAU / (reference * f64::from(samples));
            let step = duct.propagator(dt, 1e-12).unwrap();
            // The continuous first-peak survey fixes this local clock search.
            let mut lo = reference * 0.99;
            let mut hi = reference * 1.01;
            let magnitude_at = |omega| held_response(&duct, &step, omega, false).norm_sq();
            let central = magnitude_at(reference);
            assert!(central > magnitude_at(lo) && central > magnitude_at(hi));
            let golden = 0.3819660112501051;
            let mut first = lo + (hi - lo) * golden;
            let mut second = hi - (hi - lo) * golden;
            let mut first_magnitude = magnitude_at(first);
            let mut second_magnitude = magnitude_at(second);
            for _ in 0..38 {
                if first_magnitude >= second_magnitude {
                    hi = second;
                    second = first;
                    second_magnitude = first_magnitude;
                    first = lo + (hi - lo) * golden;
                    first_magnitude = magnitude_at(first);
                } else {
                    lo = first;
                    first = second;
                    first_magnitude = second_magnitude;
                    second = hi - (hi - lo) * golden;
                    second_magnitude = magnitude_at(second);
                }
            }
            let omega = (lo + hi) * 0.5;
            let response = held_response(&duct, &step, omega, true);
            let (cents, magnitude) = peak_errors(omega, response, &oracle);
            let (_, spatial_magnitude) = peak_errors(omega, response, &spatial);
            println!(
                "{{\"case\":\"dg-lossy-impedance-clock\",\"fixture\":\"{name}\",\"steps_per_period\":{samples},\"dt_s\":{dt:.12e},\"cents\":{cents:.12e},\"relative_magnitude\":{magnitude:.12e},\"clock_relative_magnitude\":{spatial_magnitude:.12e}}}"
            );
            assert!(spatial_magnitude < 0.35 * previous);
            previous = spatial_magnitude;
            if samples == 64 {
                assert!(cents.abs() <= 1.0 && magnitude <= 0.01);
            }
        }
    }
}

#[test]
fn webster_lokshin_rung_model_form_error() {
    let gas = air(101325.0);
    let loss = 1.0 + (gas.gamma - 1.0) / det::sqrt(gas.prandtl);
    let pole_model = fs_phs::ZkDiffusive::new(
        1.0,
        1.0,
        1.0,
        gas.gamma,
        gas.prandtl,
        16,
        [1.0, 900.0],
        WALL_TOLERANCE,
    )
    .unwrap();
    for shear in [
        1.0, 1.5, 2.0, 3.0, 5.0, 7.0, 9.0, 10.0, 20.0, 30.0, 100.0, 1000.0, 10000.0,
    ] {
        let s = C64::new(0.0, shear * shear);
        // Hélie, Hézard and Mignot, ICA 2010, eqs. (4) and (7), for a
        // circular cylinder. Divide the propagation coefficient by s/c
        // and nondimensionalize s using the viscous diffusion time.
        let webster = (C64::ONE + C64::from_re(2.0 * loss) / s.sqrt()).sqrt();
        let exact = ((C64::ONE
            + fs_phs::zwikker_kosten_f(shear * det::sqrt(gas.prandtl))
                .unwrap()
                .scale(gas.gamma - 1.0))
            / fs_phs::zk_one_minus_f(shear).unwrap())
        .sqrt();
        let error = (webster - exact).abs() / exact.abs();
        assert!(error.is_finite());
        let pole_error = if shear <= 30.0 {
            let (series, shunt) = pole_model.response_at(s.im).unwrap();
            let propagation = ((series / s) * (shunt / s)).sqrt();
            let pole_error = (propagation - exact).abs() / exact.abs();
            assert!(pole_error < WALL_TOLERANCE);
            if shear < 10.0 {
                assert!(error > pole_error);
            }
            format!("{pole_error:.12e}")
        } else {
            "null".to_owned()
        };
        println!(
            "{{\"case\":\"webster-lokshin-model-form\",\"shear\":{shear},\"relative_wavenumber_error\":{error:.12e},\"pole16_relative_wavenumber_error\":{pole_error}}}"
        );
    }
}
