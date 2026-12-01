//! G1/G3 empirical weather law checks against the published EnergyPlus equation.
use fs_airflow::leakage::fit_power_law;
use fs_airflow::leakage::weather::*;

fn support() -> WeatherSupport {
    WeatherSupport {
        max_temperature_difference_k: 80.0,
        max_local_wind_m_s: 35.0,
    }
}
fn published_card() -> Aim2Card {
    Aim2Card::residential(
        0.05,
        HouseHeight::Two,
        Foundation::BasementOrSlab,
        true,
        Shelter::Urban,
        support(),
    )
    .unwrap()
}
fn weather(dt: f64, wind: f64, fraction: f64) -> Weather {
    Weather {
        indoor_temperature_k: 293.15,
        outdoor_temperature_k: 293.15 - dt,
        local_wind_m_s: wind,
        schedule_fraction: fraction,
    }
}
fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 2e-12 * expected.abs().max(1e-12),
        "{actual:e} != {expected:e}"
    );
}

#[test]
fn g1_published_residential_example_equation_oracle() {
    let card = published_card();
    assert_eq!(
        card.coefficients(),
        Aim2Coefficients {
            stack: 0.089,
            wind: 0.156,
            shelter: 0.64
        }
    );
    assert_eq!(card.pressure_exponent(), 0.67);
    assert_eq!(card.source(), RESIDENTIAL_SOURCE);
    // Independent ECMAScript Math.pow/Math.hypot evaluation of the documented
    // 26.2 IDF example's equation. These are formula oracles, not measured data
    // and not the output of an EnergyPlus executable.
    for (dt, v, f, q, stack, wind) in [
        (
            10.0,
            3.0,
            1.0,
            0.02797718533899419,
            0.020814213787280322,
            0.018694689189976414,
        ),
        (
            35.0,
            6.0,
            0.5,
            0.03376851242069635,
            0.024091043124144555,
            0.02366292611443756,
        ),
        (0.0, 5.0, 1.0, 0.03706769437970384, 0.0, 0.03706769437970384),
        (
            20.0,
            0.0,
            1.0,
            0.03311693289691227,
            0.03311693289691227,
            0.0,
        ),
        (0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
        (10.0, 3.0, 0.0, 0.0, 0.0, 0.0),
    ] {
        let actual = card.evaluate(weather(dt, v, f)).unwrap();
        close(actual.volume_m3_s, q);
        close(actual.stack_only_m3_s, stack);
        close(actual.wind_only_m3_s, wind);
        assert_eq!(actual, card.evaluate(weather(-dt, v, f)).unwrap());
    }
}

#[test]
fn g1_measured_fit_drives_weather_without_a_second_regression() {
    let points: Vec<_> = [5.0_f64, 10.0, 20.0, 30.0, 40.0, 50.0]
        .into_iter()
        .map(|p| (p, 0.03 * p.powf(0.65)))
        .collect();
    let fit = fit_power_law(&points).unwrap();
    let coefficients = Aim2Coefficients {
        stack: 0.08,
        wind: 0.15,
        shelter: 0.7,
    };
    let card = Aim2Card::from_fit(
        fit.clone(),
        coefficients,
        support(),
        "authored calibration for n=0.65",
    )
    .unwrap();
    assert_eq!(card.measurement_fit(), Some(&fit));
    assert_eq!(card.flow_coefficient(), fit.c);
    assert_eq!(card.pressure_exponent(), fit.n);
    let flow = card.evaluate(weather(16.0, 4.0, 0.8)).unwrap();
    let expected = 0.8
        * 0.03
        * ((0.08 * 16_f64.powf(0.65)).powi(2) + (0.15 * 2.8_f64.powf(1.3)).powi(2)).sqrt();
    close(flow.volume_m3_s, expected);
}

#[test]
fn g1_outdoor_volume_basis_converts_to_equal_mass_and_different_exit_volume() {
    let flow = published_card().evaluate(weather(20.0, 4.0, 1.0)).unwrap();
    let exchange = flow.balanced_exchange(1.25, 1.05).unwrap();
    close(exchange.mass_kg_s, 1.25 * flow.volume_m3_s);
    close(
        exchange.outgoing_volume_m3_s * 1.05,
        exchange.incoming_volume_m3_s * 1.25,
    );
    assert!(exchange.outgoing_volume_m3_s > exchange.incoming_volume_m3_s);
    let zero = published_card().evaluate(weather(0.0, 0.0, 1.0)).unwrap();
    assert_eq!(zero.balanced_exchange(1.25, 1.05).unwrap().mass_kg_s, 0.0);
    assert_eq!(
        flow.balanced_exchange(0.0, 1.05),
        Err(WeatherLeakageError::InvalidInput)
    );
}

#[test]
fn g1_station_to_local_terrain_uses_two_distinct_profiles() {
    close(
        local_wind_speed(6.0, 10.0, Terrain::OpenCountry, 3.5, Terrain::WoodedCountry).unwrap(),
        3.413758290272736,
    );
    assert_eq!(
        local_wind_speed(6.0, 10.0, Terrain::OpenCountry, 10.0, Terrain::OpenCountry).unwrap(),
        6.0
    );
    assert_eq!(
        local_wind_speed(6.0, 10.0, Terrain::OpenCountry, 0.0, Terrain::Ocean).unwrap(),
        0.0
    );
    assert_eq!(
        local_wind_speed(0.0, 10.0, Terrain::OpenCountry, 3.5, Terrain::TownOrCity).unwrap(),
        0.0
    );
    assert_eq!(
        local_wind_speed(6.0, 0.0, Terrain::OpenCountry, 3.5, Terrain::WoodedCountry),
        Err(WeatherLeakageError::InvalidInput)
    );
    assert_eq!(
        local_wind_speed(6.0, 10.0, Terrain::OpenCountry, 211.0, Terrain::Ocean),
        Err(WeatherLeakageError::OutsideWindProfile)
    );
}

#[test]
fn g3_shelter_and_schedule_scale_only_their_declared_terms() {
    let c = Aim2Coefficients {
        stack: 0.089,
        wind: 0.156,
        shelter: 0.64,
    };
    let a = Aim2Card::new(0.05, 0.67, c, support(), "authored comparison").unwrap();
    let b = Aim2Card::new(
        0.05,
        0.67,
        Aim2Coefficients { shelter: 0.32, ..c },
        support(),
        "authored comparison",
    )
    .unwrap();
    let fa = a.evaluate(weather(20.0, 4.0, 1.0)).unwrap();
    let fb = b.evaluate(weather(20.0, 4.0, 1.0)).unwrap();
    assert_eq!(fa.stack_only_m3_s, fb.stack_only_m3_s);
    close(fb.wind_only_m3_s, fa.wind_only_m3_s * 0.5_f64.powf(1.34));
    close(
        a.evaluate(weather(20.0, 4.0, 0.25)).unwrap().volume_m3_s,
        fa.volume_m3_s * 0.25,
    );
    let sealed = Aim2Card::new(0.0, 0.67, c, support(), "declared sealed envelope").unwrap();
    assert_eq!(
        sealed
            .evaluate(weather(20.0, 4.0, 1.0))
            .unwrap()
            .volume_m3_s,
        0.0
    );
}

#[test]
fn g4_invalid_inputs_and_extrapolation_are_refused() {
    let card = published_card();
    assert_eq!(
        card.evaluate(weather(81.0, 1.0, 1.0)),
        Err(WeatherLeakageError::OutsideWeatherSupport)
    );
    assert_eq!(
        card.evaluate(weather(10.0, 36.0, 1.0)),
        Err(WeatherLeakageError::OutsideWeatherSupport)
    );
    for invalid in [
        weather(1.0, -1.0, 1.0),
        weather(1.0, 1.0, -0.1),
        weather(1.0, 1.0, 1.1),
        weather(1.0, f64::NAN, 1.0),
        weather(300.0, 1.0, 1.0),
    ] {
        assert_eq!(
            card.evaluate(invalid),
            Err(WeatherLeakageError::InvalidInput)
        );
    }
    let c = card.coefficients();
    assert!(Aim2Card::new(0.05, 0.49, c, support(), "source").is_err());
    assert!(Aim2Card::new(0.05, 0.67, c, support(), " ").is_err());
    assert!(Aim2Card::new(-0.05, 0.67, c, support(), "source").is_err());
    assert!(
        Aim2Card::new(
            0.05,
            0.67,
            Aim2Coefficients {
                stack: f64::INFINITY,
                ..c
            },
            support(),
            "source"
        )
        .is_err()
    );
}
