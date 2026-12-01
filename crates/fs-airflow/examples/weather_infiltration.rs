//! Run with: cargo run -p fs-airflow --no-default-features --example weather_infiltration
//! This demonstrates authored synthetic measurements, not a calibrated building.
use fs_airflow::leakage::fit_power_law;
use fs_airflow::leakage::weather::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let observations: Vec<_> = [10.0_f64, 20.0, 30.0, 40.0, 50.0]
        .into_iter()
        .map(|p| (p, 0.05 * p.powf(0.67)))
        .collect();
    let fit = fit_power_law(&observations)?;
    let card = Aim2Card::from_fit(
        fit,
        Aim2Coefficients::residential(
            HouseHeight::Two,
            Foundation::BasementOrSlab,
            true,
            Shelter::Urban,
        ),
        WeatherSupport {
            max_temperature_difference_k: 60.0,
            max_local_wind_m_s: 25.0,
        },
        "synthetic demonstration observations; nominal handbook residential coefficients",
    )?;
    let local = local_wind_speed(6.0, 10.0, Terrain::OpenCountry, 3.5, Terrain::WoodedCountry)?;
    let flow = card.evaluate(Weather {
        indoor_temperature_k: 293.15,
        outdoor_temperature_k: 273.15,
        local_wind_m_s: local,
        schedule_fraction: 1.0,
    })?;
    let exchange = flow.balanced_exchange(1.292, 1.204)?;
    println!(
        "model={MODEL_ID} C={:.8} n={:.6}",
        card.flow_coefficient(),
        card.pressure_exponent()
    );
    println!(
        "local_wind={local:.6} m/s infiltration={:.8} m3/s exchange={:.8} kg/s",
        flow.volume_m3_s, exchange.mass_kg_s
    );
    Ok(())
}
