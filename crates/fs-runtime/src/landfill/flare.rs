//! An enclosed landfill gas flare holding its temperature.
//!
//! `fs_thermochem` burns the gas, methane thinned by carbon dioxide and
//! nitrogen, in the air the dampers let in, and finds the temperature the
//! products settle at. The hot stack draws that air: buoyancy of the column
//! against the loss across the dampers. The burner controller opens the dampers
//! until the stack sits at its set point. Damper opening, excess air, time in
//! the stack and flame height are results. Each state is a steady balance.

use fs_convection::fire::{FireAmbientV1, HeskestadFireV1, SpecificHeatCapacityV1};
use fs_qty::{Acceleration, Amount, Density, Energy, Length, Power, Pressure, Temperature};
use fs_system::landfill::FlareControl;
use fs_thermochem::equilibrium::composition::{
    EquilibriumEnthalpySolveV1, EquilibriumSolveV1, IdealGasEquilibriumV1,
};
use fs_thermochem::kinetics::gri30::{CANONICAL_SPECIES, Gri30Calorics, cantera_gri30};
use fs_thermochem::{ChargeVector, ElementId, ElementalMatrix, SpeciesId};

const PRESSURE: f64 = 101_325.0;
const GAS_CONSTANT: f64 = 8.314_462_618;
const G: f64 = 9.806_65;
/// The gas and air arrive at the lowest temperature the property fits cover.
const INLET_K: f64 = 300.0;
const AIR_KG_MOL: f64 = 0.028_964;
/// Lower heating value of methane [J/mol].
const METHANE_J_MOL: f64 = 802_300.0;
const SPECIES: [&str; 7] = ["CH4", "CO", "CO2", "H2", "H2O", "N2", "O2"];
const ATOMS: [[i128; 7]; 4] = [
    [1, 1, 1, 0, 0, 0, 0], // C
    [4, 0, 0, 2, 2, 0, 0], // H
    [0, 0, 0, 0, 0, 2, 0], // N
    [0, 1, 2, 0, 1, 0, 2], // O
];

/// The stack as drawn. SI units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Stack {
    /// Clear stack diameter [m].
    pub inside_diameter_m: f64,
    /// Burner tips to the top.
    pub height_m: f64,
    /// Clear area of the dampers wide open.
    pub damper_m2: f64,
    /// Number of burners sharing the gas flow.
    pub burners: usize,
    /// Diameter of a single burner [m].
    pub burner_diameter_m: f64,
}

/// One steady state of the flare.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Burning {
    /// Products temperature [K].
    pub kelvin: f64,
    /// Share of the dampers' area that has to be open.
    pub opening: f64,
    /// Air supplied over the air the methane needs.
    pub air_ratio: f64,
    /// Methane heat release [MW].
    pub megawatts: f64,
    /// Mean flame height above a burner [m].
    pub flame_m: f64,
    /// Mean speed of the hot gas in the stack [m/s].
    pub speed_m_s: f64,
    /// Residence time from the burner tips to the exit [s].
    pub seconds: f64,
    /// Oxygen left in the dry stack gas, as a share.
    pub oxygen: f64,
}

/// Gas composition and the temperature it burns at against air supplied.
pub struct Flare {
    stack: Stack,
    methane: f64,
    control: FlareControl,
    #[cfg(test)]
    near_stoichiometric: [f64; 4],
}

fn words(e: impl core::fmt::Display) -> String {
    e.to_string()
}

fn bank() -> Result<IdealGasEquilibriumV1, String> {
    let gri = cantera_gri30(Gri30Calorics::ContinuousAt300K).map_err(words)?;
    let all = gri.thermodynamics().models();
    let mut ids = Vec::new();
    let mut models = Vec::new();
    for name in SPECIES {
        let place = CANONICAL_SPECIES
            .iter()
            .position(|&s| s == name)
            .ok_or_else(|| format!("no {name} in the mechanism"))?;
        ids.push(SpeciesId::new(name).map_err(words)?);
        models.push(all[place].clone());
    }
    let elements = ["C", "H", "N", "O"]
        .into_iter()
        .map(ElementId::new)
        .collect::<Result<Vec<_>, _>>()
        .map_err(words)?;
    let rows = ATOMS.iter().map(|r| r.to_vec()).collect();
    let atoms = ElementalMatrix::new(elements, ids.clone(), rows).map_err(words)?;
    let charges = ChargeVector::new(ids, vec![0; SPECIES.len()]).map_err(words)?;
    IdealGasEquilibriumV1::new(atoms, charges, models).map_err(words)
}

impl Flare {
    /// `methane` and `carbon_dioxide` are mole shares of the gas; the rest is nitrogen.
    ///
    /// # Errors
    /// If the gas does not burn, or FrankenSim refuses it, in words.
    pub fn new(stack: Stack, methane: f64, carbon_dioxide: f64) -> Result<Self, String> {
        let nitrogen = 1.0 - methane - carbon_dioxide;
        if !(0.2..=1.0).contains(&methane) || carbon_dioxide < 0.0 || nitrogen < -1.0e-9 {
            return Err(
                "landfill gas is at least a fifth methane, and its parts add up to one".into(),
            );
        }
        let bank = bank()?;
        let species = |name: &str| SpeciesId::new(name).map_err(words);
        let mut curve = Vec::new();
        for k in 0..22 {
            let air_ratio = 1.05 * 1.085_f64.powi(k);
            let oxygen = 2.0 * methane * air_ratio;
            let mut feed = vec![
                (species("CH4")?, Amount::new(methane)),
                (species("O2")?, Amount::new(oxygen)),
                (
                    species("N2")?,
                    Amount::new(3.76 * oxygen + nitrogen.max(0.0)),
                ),
            ];
            if carbon_dioxide > 0.0 {
                feed.push((species("CO2")?, Amount::new(carbon_dioxide)));
            }
            let heat = bank
                .feed_enthalpy(Temperature::new(INLET_K), &feed, || false)
                .map_err(words)?;
            let scale = heat.value().abs().max(1.0);
            let out = bank
                .equilibrate_hp_enthalpy(
                    Pressure::new(PRESSURE),
                    &feed,
                    Energy::new(heat.value()),
                    EquilibriumEnthalpySolveV1 {
                        equilibrium: EquilibriumSolveV1 {
                            relative_balance_tolerance: 1.0e-12,
                            dimensionless_potential_tolerance: 1.0e-11,
                            maximum_iterations: 512,
                            maximum_backtracks: 48,
                        },
                        minimum_temperature_k: 300.0,
                        maximum_temperature_k: 3_000.0,
                        enthalpy_tolerance_j: (1.0e-12 * scale).max(1.0e-11),
                        maximum_temperature_iterations: 96,
                    },
                    || false,
                )
                .map_err(words)?;
            let share = |name: &str| {
                out.species()
                    .iter()
                    .find(|s| s.species.as_str() == name)
                    .map_or(0.0, |s| s.mole_fraction)
            };
            curve.push([
                air_ratio,
                out.temperature().value(),
                out.total_amount().value(),
                share("O2") / (1.0 - share("H2O")).max(1.0e-9),
            ]);
        }
        Ok(Self {
            stack,
            methane,
            control: FlareControl::lower(&curve)?,
            #[cfg(test)]
            near_stoichiometric: curve[0],
        })
    }

    /// The state that holds the stack at `set_k` while it burns `gas_m3_s` of
    /// gas, measured at 15 C and one atmosphere.
    ///
    /// # Errors
    /// If no opening of the dampers can hold that temperature.
    pub fn hold(&self, gas_m3_s: f64, set_k: f64) -> Result<Burning, String> {
        if !(gas_m3_s > 0.0) {
            return Ok(Burning {
                kelvin: INLET_K,
                ..Burning::default()
            });
        }
        let [air_ratio, kelvin, moles, oxygen] = self.control.hold(set_k)?;
        let gas_mol_s = gas_m3_s * PRESSURE / (GAS_CONSTANT * 288.15);
        let air_kg_s = gas_mol_s * 2.0 * self.methane * 4.76 * air_ratio * AIR_KG_MOL;
        let cold = PRESSURE * AIR_KG_MOL / (GAS_CONSTANT * INLET_K);
        // Burnt gas weighs within 2% of air mole for mole, so its density goes as temperature alone.
        let hot = cold * INLET_K / kelvin;
        let area = 0.25 * core::f64::consts::PI * self.stack.inside_diameter_m.powi(2);
        let hot_m3_s = gas_mol_s * moles * GAS_CONSTANT * kelvin / PRESSURE;
        let speed_m_s = hot_m3_s / area;
        // Draft of the hot column, less the speed it leaves with, drives air through the dampers.
        let draft = G * self.stack.height_m * (cold - hot) - 0.5 * hot * speed_m_s * speed_m_s;
        if draft <= 0.0 {
            return Err("the stack does not draw at this flow".into());
        }
        let open_m2 = air_kg_s / (0.62 * (2.0 * cold * draft).sqrt());
        let watts = gas_mol_s * self.methane * METHANE_J_MOL;
        Ok(Burning {
            kelvin,
            opening: open_m2 / self.stack.damper_m2,
            air_ratio,
            megawatts: watts / 1.0e6,
            flame_m: self.flame_m(watts, cold)?,
            speed_m_s,
            seconds: self.stack.height_m / speed_m_s,
            oxygen,
        })
    }

    /// Mean height of the flame on one burner, each taken as a fire of its own.
    fn flame_m(&self, watts: f64, density: f64) -> Result<f64, String> {
        let each = watts / self.stack.burners.max(1) as f64;
        let air = FireAmbientV1::new(
            Temperature::new(INLET_K),
            Density::new(density),
            SpecificHeatCapacityV1::new(1_006.0),
            Acceleration::new(G),
        )
        .map_err(words)?;
        // Methane flames radiate about a fifth of their heat.
        let fire = HeskestadFireV1::new(
            Power::new(each),
            Power::new(0.8 * each),
            Length::new(self.stack.burner_diameter_m),
            air,
        )
        .map_err(words)?;
        Ok(fire.mean_flame_height().value())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stack() -> Stack {
        Stack {
            inside_diameter_m: 2.63,
            height_m: 10.33,
            damper_m2: 3.2,
            burners: 10,
            burner_diameter_m: 0.25,
        }
    }

    /// At 1,600 F an enclosed flare is built to keep the gas at least 0.6 s and
    /// runs with a great deal of spare air. Neither is given to the model.
    #[test]
    fn it_holds_sixteen_hundred_fahrenheit_with_plenty_of_spare_air() {
        let flare = Flare::new(stack(), 0.5, 0.4).unwrap();
        for gas in [0.15, 0.3, 0.45] {
            let b = flare.hold(gas, 1_144.0).unwrap();
            println!("{gas} m3/s: {b:?}");
            assert!((b.kelvin - 1_144.0).abs() < 1.0);
            assert!((1.8..3.6).contains(&b.air_ratio));
            assert!((0.05..0.16).contains(&b.oxygen));
            assert!(b.seconds > 0.6 && b.opening > 0.0 && b.opening < 1.0);
        }
    }

    /// Leaner gas needs less air to sit at the same temperature, and pure
    /// methane in just enough air reaches the textbook 2,225 K.
    #[test]
    fn thinner_gas_takes_less_air_and_methane_burns_at_its_known_heat() {
        let rich = Flare::new(stack(), 0.55, 0.42)
            .unwrap()
            .hold(0.3, 1_144.0)
            .unwrap();
        let lean = Flare::new(stack(), 0.35, 0.35)
            .unwrap()
            .hold(0.3, 1_144.0)
            .unwrap();
        assert!(lean.air_ratio < rich.air_ratio && lean.opening < rich.opening);
        let methane = Flare::new(stack(), 1.0, 0.0).unwrap();
        let near = methane.near_stoichiometric;
        println!("methane at {:.2} times its air: {:.0} K", near[0], near[1]);
        assert!((2_120.0..2_230.0).contains(&near[1]));
    }
}
