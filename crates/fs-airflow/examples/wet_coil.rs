//! Illustrative operating points, not a manufacturer performance rating.
//! Run: cargo run -p fs-airflow --no-default-features --features wet-coil --example wet_coil

use fs_airflow::wet_coil::{CoilParameters, DryAirMassFlow, LiquidInlet, WetCoil};
use fs_thermochem::psychrometrics::{Mode, Spec, state};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let coil = WetCoil::new(CoilParameters {
        air_side_ua_w_per_k: 2000.0,
        liquid_side_ua_w_per_k: 5000.0,
        fin_efficiency: 1.0,
    });
    // Dry-air flow and liquid Cp are explicit; the latter is a declared
    // constant-Cp approximation for these example operating points.
    let air_flow = DryAirMassFlow::new(1.0)?;
    let liquid = LiquidInlet {
        temperature_k: 280.15,
        specific_heat_capacity_j_per_kg_k: 4186.0,
    };
    println!(
        "RH,regime,air_out_C,water_out_C,heat_to_water_W,condensate_kg_s,wet_fraction,energy_residual_W"
    );
    for relative_humidity in [0.1, 0.3, 0.5] {
        let air = state(
            Mode::IdealGasHw,
            101325.0,
            303.15,
            relative_humidity,
            Spec::TPhi,
        )?;
        let output = coil.step(&air, air_flow, liquid, 1.0)?;
        let transfer = output.transfer;
        println!(
            "{:.2},{:?},{:.6},{:.6},{:.6},{:.9},{:.6},{:.3e}",
            relative_humidity,
            transfer.regime,
            output.air_outlet.temperature_k - 273.15,
            transfer.liquid_outlet_temperature_k - 273.15,
            transfer.liquid_heat_gain_w,
            transfer.condensate_kg_per_s,
            transfer.wet_area_fraction,
            transfer.energy_residual_w
        );
    }
    Ok(())
}
