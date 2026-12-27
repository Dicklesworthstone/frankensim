//! `engine_cylinder`: one cylinder of a four-stroke engine, fs-system's
//! [`GasCylinderComponent`], whose crank port joins a scene's own flywheel,
//! bearings and load. Several cylinders on one shaft start at angles apart.
//!
//! With `closed_cycle` the report adds a second model of the same cylinder:
//! fs-gas's closed cycle with Woschni's wall heat, leakage past the rings and
//! gas in the crevices, run once at the mean speed of the last whole cycle.
//! With `closed_cycle.emissions` it adds a third: fs-gas's finite-rate NO and
//! NO2 in methane or natural gas. Use a declared mixture or find the lean
//! mixture whose burn releases the fuel heat, with one zone and several.
//! Nothing here integrates anything.

use std::f64::consts::{PI, TAU};
use std::fmt::Write as _;

use fs_gas::control_volume::{
    ClosedCycleSimReceipt, ClosedCycleSimSpec, ClosureAuthority, EnergyAccountingConvention,
    VolumeTrajectoryInput, WallHeatCard, WiebeCombustionCard, simulate_closed_cylinder_cycle,
};
use fs_gas::engine_nox::{
    CatalystConversion, EngineNoxError, EngineNoxFuel, EngineNoxSpec, MAX_BURNED_ZONES,
    SingleVsMultiZoneNoxReport, ThreeWayCatalyst, ThreeWayCatalystCard,
    simulate_engine_nox_single_vs_multi,
};
use fs_ports::component::PortSpec;
use fs_system::mechanisms::four_stroke::{
    AIR_GAS_CONSTANT_J_KG_K, AMBIENT_PRESSURE_PA, AMBIENT_TEMP_K, BurnCurve,
    COMBUSTION_FLAME_TEMP_K, CycleTotals, FOUR_STROKE_RAD, GasCylinderComponent, GasCylinderState,
    GasExchange, OttoEngineCard,
};
use fs_system::{NodeId, System, SystemBuilder};

use super::{Cx, J, Refusal, add as add_element, fields, num, number, number_or, positive, quote};

const FIELDS: [&str; 19] = [
    "kind",
    "bore_m",
    "stroke_m",
    "connecting_rod_m",
    "compression_ratio",
    "gamma",
    "fuel_energy_per_cycle_j",
    "burn",
    "burn_start_rad",
    "burn_duration_rad",
    "burn_completeness",
    "burn_shape",
    "intake_pressure_pa",
    "intake_temperature_k",
    "wall_conductance_w_k",
    "residual_fraction",
    "exhaust_conductance_w_k",
    "start_crank_angle_rad",
    "closed_cycle",
];

/// Woschni's correlation with the constants Heywood gives for the closed
/// part of the cycle (pressure in kPa), without its combustion velocity.
const WOSCHNI_SCALE: f64 = 3.26;
const WOSCHNI_GAS_SPEED: f64 = 2.28;

/// Crank steps of the second model over the closed half of a cycle.
const CLOSED_CYCLE_STEPS: usize = 1440;

/// Crank steps of the emission model over the closed half of a cycle: two
/// degrees each, the resolution of fs-gas's own CFR methane benchmark.
const EMISSION_STEPS: usize = 180;

/// The scene has no valve timing, so NO is read where an exhaust valve
/// commonly opens: 140 degrees after the top dead centre of the burn.
const EXHAUST_OPENS_DEG: f64 = 140.0;

/// Burned zones of the emission model when the scene names none.
const EMISSION_ZONES: usize = 4;

/// What the scene declared for one cylinder.
pub(super) struct Declared {
    card: OttoEngineCard,
    second: Option<Second>,
}

impl Declared {
    /// Whether the cylinder's closed cycle declares emissions.
    pub(super) fn emits(&self) -> bool {
        self.second
            .as_ref()
            .is_some_and(|second| second.emissions.is_some())
    }

    fn emissions(&self) -> Option<&Emissions> {
        self.second.as_ref()?.emissions.as_ref()
    }

    pub(super) fn clear(&mut self) {
        if let Some(emissions) = self.second.as_mut().and_then(|s| s.emissions.as_mut()) {
            emissions.last = None;
        }
    }

    /// Run the kinetics once, after the final shaft step. Reading individual
    /// probes and writing the ledger must never start an uncancellable solve.
    pub(super) fn finish(
        &mut self,
        system: &System,
        node: NodeId,
        cx: &Cx<'_>,
    ) -> Result<(), EngineNoxError> {
        let Some(second) = &mut self.second else {
            return Ok(());
        };
        let Some(emissions) = second.emissions.as_ref() else {
            return Ok(());
        };
        if emissions.last.is_some() {
            return Ok(());
        }
        let state = system.state::<GasCylinderState>(node)
            // Starting at intake BDC, the first wrap can be only 3π.
            .filter(|s| s.completed_cycles > 0 && s.last_cycle.heat_in_j > 0.0
                && s.last_cycle.angle_rad + s.largest_step_rad >= FOUR_STROKE_RAD)
            .ok_or(EngineNoxError::Invalid("NOx needs a complete fuelled cycle"))?;
        let speed = mean_speed(&state.last_cycle).ok_or(EngineNoxError::Invalid(
            "NOx needs positive mean shaft speed",
        ))?;
        cx.checkpoint().map_err(|_| EngineNoxError::Cancelled)?;
        let result = match second.emission_spec(
            &self.card,
            emissions,
            speed,
            state.charge_temp_k,
            state.last_cycle.heat_in_j,
        ) {
            Err(reason) => Err(reason),
            Ok(spec) => {
                match simulate_engine_nox_single_vs_multi(&spec, spec.num_burned_zones, || {
                    cx.checkpoint().is_err()
                }) {
                    Err(EngineNoxError::Cancelled) => return Err(EngineNoxError::Cancelled),
                    Err(error) => Err(error.to_string()),
                    Ok(report) => Ok(Box::new(Emitted {
                        equivalence_ratio: spec.equivalence_ratio,
                        egr_mass_fraction: spec.egr_mass_fraction,
                        charge_temperature_k: spec.t_bdc_k,
                        // A fixed monolith temperature, not the exhaust gas temperature.
                        // The card's NOx branch is independent of inlet CO. There is no
                        // CO measurement here, so neither CO field is exposed.
                        catalyst: second
                            .pt_rh_temperature_k
                            .map(|t| {
                                ThreeWayCatalyst::new(
                                    ThreeWayCatalystCard::heck_farrauto_pt_rh_twc(),
                                )?
                                .evaluate_conversion(
                                    t,
                                    spec.equivalence_ratio,
                                    report.multi_zone.evo_nox_ppm,
                                    0.0,
                                )
                            })
                            .transpose()?,
                        report,
                    })),
                }
            }
        };
        if let Some(emissions) = &mut second.emissions {
            emissions.last = Some(result);
        }
        Ok(())
    }

    pub(super) fn write_emissions(&self, out: &mut String) {
        let Some(emissions) = self.emissions() else {
            return;
        };
        let Some(result) = &emissions.last else {
            return;
        };
        let emitted = match result {
            Ok(value) => value,
            Err(reason) => {
                let _ = write!(out, r#","emissions":{{"unavailable":{}}}"#, quote(reason));
                return;
            }
        };
        let cycle = &emitted.report.multi_zone;
        let source = if emissions.phi.is_some() {
            "declared"
        } else {
            "fuel_heat"
        };
        let _ = write!(
            out,
            r#","emissions":{{"fuel":{},"mixture_source":"{source}","mechanism":{},"burn_law":{},"grade":{},"soot":{},"evo_deg":{EXHAUST_OPENS_DEG},"crank_steps":{EMISSION_STEPS},"zones":{},"trace":["#,
            quote(&cycle.fuel),
            quote(cycle.mechanism),
            quote(cycle.burn_law),
            quote(cycle.grade),
            quote(cycle.soot),
            cycle.num_burned_zones,
        );
        for (i, sample) in cycle.trace.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let temperatures = sample
                .zone_temps_k
                .iter()
                .copied()
                .map(num)
                .collect::<Vec<_>>();
            let _ = write!(
                out,
                r#"{{"angle_deg":{},"pressure_pa":{},"burned_fraction":{},"zone_temps_k":[{}],"no_ppm_wet":{},"no2_ppm_wet":{},"equilibrium_no_ppm_wet":{}}}"#,
                num(sample.crank_angle_deg),
                num(sample.pressure_pa),
                num(sample.burn_fraction),
                temperatures.join(","),
                num(sample.avg_no_ppm),
                num(sample.avg_no2_ppm),
                num(sample.avg_equilibrium_no_ppm),
            );
        }
        out.push(']');
        if let Some(conversion) = &emitted.catalyst {
            let _ = write!(
                out,
                r#","fixed_pt_rh_source":{}"#,
                quote(&conversion.source_citation)
            );
        }
        out.push('}');
    }
}

/// The losses the second model adds.
struct Second {
    wall_temperature_k: f64,
    woschni_scale: f64,
    leak_area_m2: f64,
    crevice_ratio: f64,
    friction_pressure_pa: f64,
    pt_rh_temperature_k: Option<f64>,
    emissions: Option<Emissions>,
}

/// Input to the gas model and its terminal result, invalidated on resume.
struct Emissions {
    fuel: EngineNoxFuel,
    zones: usize,
    phi: Option<f64>,
    egr: f64,
    last: Option<Result<Box<Emitted>, String>>,
}

struct Emitted {
    equivalence_ratio: f64,
    egr_mass_fraction: f64,
    charge_temperature_k: f64,
    report: SingleVsMultiZoneNoxReport,
    catalyst: Option<CatalystConversion>,
}

/// An `engine_cylinder` added to `builder` as `name` with an unburnt charge
/// at its start angle, its ports, and what its report reads.
pub(super) fn add(
    builder: &mut SystemBuilder,
    name: &str,
    definition: &J,
    what: &str,
) -> Result<(NodeId, Vec<PortSpec>, Declared), Refusal> {
    fields(definition, &FIELDS, what)?;
    let card = card(definition, what)?;
    let start_rad = number_or(definition, "start_crank_angle_rad", PI, what)?;
    if !(0.0..FOUR_STROKE_RAD).contains(&start_rad) {
        return Err(format!(
            "{what}: start_crank_angle_rad is from 0 (the piston at the top, about to draw \
             in air) to below 4 pi, one cycle"
        )
        .into());
    }
    let second = definition
        .get("closed_cycle")
        .map(|value| second(value, &card, &format!("{what}.closed_cycle")))
        .transpose()?;
    let state = if definition.get("start_crank_angle_rad").is_none() {
        GasCylinderState::fresh_charge_at_bdc(&card)
    } else {
        GasCylinderState::unburnt_at(&card, start_rad)
    };
    let (node, ports) = add_element(builder, name, GasCylinderComponent::new(card), state)?;
    Ok((node, ports, Declared { card, second }))
}

/// The cylinder of the card. The scene's own elements carry the shaft, so
/// the card's flywheel, bearing and brake keep values nothing here reads.
fn card(definition: &J, what: &str) -> Result<OttoEngineCard, String> {
    let fuel_j = number(definition, "fuel_energy_per_cycle_j", what)?;
    if !(fuel_j.is_finite() && fuel_j >= 0.0) {
        return Err(format!(
            "{what}: fuel_energy_per_cycle_j is zero or positive"
        ));
    }
    let compression_ratio = positive(definition, "compression_ratio", what)?;
    let mut card = OttoEngineCard {
        bore_m: positive(definition, "bore_m", what)?,
        crank_radius_m: 0.5 * positive(definition, "stroke_m", what)?,
        connecting_rod_m: positive(definition, "connecting_rod_m", what)?,
        compression_ratio,
        gamma: positive(definition, "gamma", what)?,
        ambient_pressure_pa: number_or(
            definition,
            "intake_pressure_pa",
            AMBIENT_PRESSURE_PA,
            what,
        )?,
        ambient_temp_k: number_or(definition, "intake_temperature_k", AMBIENT_TEMP_K, what)?,
        wall_conductance_w_per_k: number_or(definition, "wall_conductance_w_k", 0.0, what)?,
        gas_exchange: gas_exchange(definition, compression_ratio, what)?,
        fuel_energy_per_cycle_j: fuel_j,
        ..OttoEngineCard::nominal_1877_four_stroke()
    };
    burn(&mut card, definition, what)?;
    let rise_k = fuel_j / (card.trapped_mass_kg() * card.cv_j_kg_k());
    let compressed_k = card.ambient_temp_k * compression_ratio.powf(card.gamma - 1.0);
    let room_k = COMBUSTION_FLAME_TEMP_K - compressed_k;
    if compression_ratio > 1.0 && rise_k >= room_k {
        let most_j = (fuel_j * room_k / rise_k).max(0.0).floor();
        return Err(format!(
            "{what}: this fuel would heat the charge to {:.0} K if nothing were lost, and the \
             cylinder's gas ends at {COMBUSTION_FLAME_TEMP_K} K. Its heat capacity is constant, \
             where a real gas takes up more heat as it warms: use a gamma nearer 1.3, or at most \
             {most_j} J a cycle at this gamma",
            compressed_k + rise_k
        ));
    }
    card.validate()
        .map_err(|error| format!("{what}: {error}"))?;
    Ok(card)
}

fn gas_exchange(definition: &J, compression_ratio: f64, what: &str) -> Result<GasExchange, String> {
    let conductance = definition.get("exhaust_conductance_w_k").is_some();
    if conductance && definition.get("residual_fraction").is_some() {
        return Err(format!(
            "{what}: give residual_fraction or exhaust_conductance_w_k, not both"
        ));
    }
    if conductance {
        return Ok(GasExchange::Conductance {
            w_per_k: number(definition, "exhaust_conductance_w_k", what)?,
        });
    }
    // Without the scene's own figure: what fills the space above the piston
    // at the top of its stroke stays.
    Ok(GasExchange::Residual {
        fraction: number_or(
            definition,
            "residual_fraction",
            1.0 / compression_ratio,
            what,
        )?,
    })
}

/// The burn curve. Its angles are measured from the top dead centre at which
/// the charge burns, negative before it.
fn burn(card: &mut OttoEngineCard, definition: &J, what: &str) -> Result<(), String> {
    const WIEBE: [&str; 4] = [
        "burn_start_rad",
        "burn_duration_rad",
        "burn_completeness",
        "burn_shape",
    ];
    let kind = match definition.get("burn") {
        None => "wiebe",
        Some(_) => definition.str_field("burn").unwrap_or(""),
    };
    match kind {
        "constant_pressure" => {
            if let Some(key) = WIEBE.iter().find(|key| definition.get(key).is_some()) {
                return Err(format!(
                    "{what}: {key} belongs to a wiebe burn; the heat of a constant_pressure burn \
                     sets its own length"
                ));
            }
            card.burn = BurnCurve::ConstantPressure;
        }
        "wiebe" => {
            // An engine turned without fuel needs no burn.
            if card.fuel_energy_per_cycle_j == 0.0
                && WIEBE.iter().all(|key| definition.get(key).is_none())
            {
                return Ok(());
            }
            card.combustion_start_rad = TAU + number(definition, "burn_start_rad", what)?;
            card.combustion_duration_rad = positive(definition, "burn_duration_rad", what)?;
            card.burn = BurnCurve::Wiebe {
                a: number_or(definition, "burn_completeness", 5.0, what)?,
                m: number_or(definition, "burn_shape", 2.0, what)?,
            };
        }
        _ => {
            return Err(format!(
                "{what}: burn is \"wiebe\" or \"constant_pressure\""
            ));
        }
    }
    Ok(())
}

fn second(value: &J, card: &OttoEngineCard, what: &str) -> Result<Second, String> {
    fields(
        value,
        &[
            "wall_temperature_k",
            "woschni_scale",
            "leak_area_m2",
            "crevice_ratio",
            "friction_pressure_pa",
            "pt_rh_temperature_k",
            "emissions",
        ],
        what,
    )?;
    if card.burn == BurnCurve::ConstantPressure {
        return Err(format!("{what}: this model burns along a wiebe curve only"));
    }
    let emissions = value
        .get("emissions")
        .map(|value| emissions(value, card, &format!("{what}.emissions")))
        .transpose()?;
    let pt_rh_temperature_k = value
        .get("pt_rh_temperature_k")
        .map(|_| positive(value, "pt_rh_temperature_k", what))
        .transpose()?;
    if pt_rh_temperature_k.is_some() && emissions.is_none() {
        return Err(format!(
            "{what}: the Pt-Rh catalyst needs inlet NOx from emissions"
        ));
    }
    let second = Second {
        pt_rh_temperature_k,
        wall_temperature_k: positive(value, "wall_temperature_k", what)?,
        woschni_scale: number_or(value, "woschni_scale", WOSCHNI_SCALE, what)?,
        leak_area_m2: number_or(value, "leak_area_m2", 0.0, what)?,
        crevice_ratio: number_or(value, "crevice_ratio", 0.0, what)?,
        friction_pressure_pa: number_or(value, "friction_pressure_pa", 0.0, what)?,
        emissions,
    };
    // Refused here rather than as empty numbers in the report: 1000 rpm and
    // the intake temperature are inside every range the model admits.
    let (trial_rad_s, intake_k) = (1_000.0 * TAU / 60.0, card.ambient_temp_k);
    second
        .run(card, trial_rad_s, intake_k)
        .map_err(|error| format!("{what}: {error}"))?;
    if let Some(emissions) = &second.emissions {
        // Admit the nominal point here. The last completed cycle supplies
        // the actual speed, charge temperature and scaled heat input.
        second
            .emission_spec(
                card,
                emissions,
                trial_rad_s,
                intake_k,
                card.fuel_energy_per_cycle_j,
            )
            .map_err(|error| format!("{what}.emissions: {error}"))?;
    }
    Ok(second)
}

/// `closed_cycle.emissions`: the fuel and the number of burned zones.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
fn emissions(value: &J, card: &OttoEngineCard, what: &str) -> Result<Emissions, String> {
    const GAS: [&str; 5] = ["methane", "ethane", "propane", "nitrogen", "carbon_dioxide"];
    fields(
        value,
        &[
            "fuel",
            "composition",
            "zones",
            "equivalence_ratio",
            "egr_mass_fraction",
        ],
        what,
    )?;
    if card.fuel_energy_per_cycle_j <= 0.0 {
        return Err(format!(
            "{what}: an engine turned without fuel makes no emissions; give \
             fuel_energy_per_cycle_j above zero"
        ));
    }
    let composition = value.get("composition");
    let fuel = match value.str_field("fuel") {
        Some("methane") if composition.is_some() => {
            return Err(format!(
                "{what}: composition belongs to \"natural_gas\"; methane is pure"
            ));
        }
        Some("methane") => EngineNoxFuel::Methane,
        Some("natural_gas") => {
            let Some(gas) = composition else {
                return Err(format!(
                    "{what}: natural_gas needs its composition, mole fractions of {GAS:?} that \
                     add up to 1"
                ));
            };
            let at = format!("{what}.composition");
            fields(gas, &GAS, &at)?;
            EngineNoxFuel::NaturalGas {
                ch4_mole_fraction: number(gas, "methane", &at)?,
                c2h6_mole_fraction: number_or(gas, "ethane", 0.0, &at)?,
                c3h8_mole_fraction: number_or(gas, "propane", 0.0, &at)?,
                n2_mole_fraction: number_or(gas, "nitrogen", 0.0, &at)?,
                co2_mole_fraction: number_or(gas, "carbon_dioxide", 0.0, &at)?,
            }
        }
        // Refused with the reactions' own reason when the spec is checked.
        Some(other) => EngineNoxFuel::Other(other.to_owned()),
        None => {
            return Err(format!("{what}: fuel is \"methane\" or \"natural_gas\""));
        }
    };
    let most = MAX_BURNED_ZONES as f64;
    let zones = match value.get("zones") {
        None => EMISSION_ZONES,
        Some(given) => match given.as_f64() {
            // A whole number from 2 to 12, so the cast is exact.
            Some(count) if count.fract() == 0.0 && (2.0..=most).contains(&count) => count as usize,
            _ => {
                return Err(format!(
                    "{what}: zones is a whole number from 2 to {MAX_BURNED_ZONES}: the report \
                     sets one burned zone beside that many"
                ));
            }
        },
    };
    Ok(Emissions {
        fuel,
        zones,
        phi: value
            .get("equivalence_ratio")
            .map(|_| number(value, "equivalence_ratio", what))
            .transpose()?,
        egr: number_or(value, "egr_mass_fraction", 0.0, what)?,
        last: None,
    })
}

impl Second {
    fn run(
        &self,
        card: &OttoEngineCard,
        shaft_rad_s: f64,
        charge_temp_k: f64,
    ) -> Result<ClosedCycleSimReceipt, fs_gas::control_volume::ControlVolumeError> {
        let combustion = match card.burn {
            BurnCurve::Wiebe { a, m } if card.fuel_energy_per_cycle_j > 0.0 => {
                Some(WiebeCombustionCard {
                    start_angle_rad: card.combustion_start_rad - TAU,
                    duration_rad: card.combustion_duration_rad,
                    wiebe_a: a,
                    wiebe_m: m,
                    total_heat_release_j: card.fuel_energy_per_cycle_j,
                    evaporation_cooling_j: 0.0,
                    authority: ClosureAuthority::Estimated,
                })
            }
            _ => None,
        };
        let spec = ClosedCycleSimSpec {
            geometry: geometry(card),
            engine_rpm: shaft_rad_s * 60.0 / TAU,
            t_bdc_k: charge_temp_k,
            p_bdc_pa: card.ambient_pressure_pa,
            r_specific_j_kg_k: AIR_GAS_CONSTANT_J_KG_K,
            gamma: card.gamma,
            egr_mass_fraction: 0.0,
            egr_gamma: None,
            crevice_volume_ratio: self.crevice_ratio,
            blowby_effective_area_m2: self.leak_area_m2,
            crankcase_pressure_pa: AMBIENT_PRESSURE_PA,
            fmep_pa: self.friction_pressure_pa,
            wall_heat: WallHeatCard::Woschni {
                c_scale: self.woschni_scale,
                c1_gas_vel: WOSCHNI_GAS_SPEED,
                wall_temp_k: self.wall_temperature_k,
                authority: ClosureAuthority::Estimated,
            },
            combustion,
            accounting: EnergyAccountingConvention::SensiblePlusReactionSource,
            n_steps: CLOSED_CYCLE_STEPS,
        };
        simulate_closed_cylinder_cycle(&spec, &mut || false)
    }

    /// The emission model's cylinder at `shaft_rad_s` with a charge at
    /// `charge_temp_k`: the second model's geometry, wall and burn, the
    /// declared fuel at the lean mixture whose burn releases the declared fuel
    /// heat, and no leak, crevices or residual gas.
    fn emission_spec(
        &self,
        card: &OttoEngineCard,
        emissions: &Emissions,
        shaft_rad_s: f64,
        charge_temp_k: f64,
        heat_j: f64,
    ) -> Result<EngineNoxSpec, String> {
        let BurnCurve::Wiebe { a, m } = card.burn else {
            return Err("this model burns along a wiebe curve only".to_owned());
        };
        let mut spec = EngineNoxSpec {
            fuel: emissions.fuel.clone(),
            equivalence_ratio: 1.0,
            geometry: geometry(card),
            engine_rpm: shaft_rad_s * 60.0 / TAU,
            p_bdc_pa: card.ambient_pressure_pa,
            t_bdc_k: charge_temp_k,
            egr_mass_fraction: emissions.egr,
            spark_angle_rad: card.combustion_start_rad - TAU,
            burn_duration_rad: card.combustion_duration_rad,
            wiebe_a: a,
            wiebe_m: m,
            wall_heat: WallHeatCard::Woschni {
                c_scale: self.woschni_scale,
                c1_gas_vel: WOSCHNI_GAS_SPEED,
                wall_temp_k: self.wall_temperature_k,
                authority: ClosureAuthority::Estimated,
            },
            num_burned_zones: emissions.zones,
            n_crank_steps: EMISSION_STEPS,
            evo_angle_rad: EXHAUST_OPENS_DEG.to_radians(),
        };
        spec.equivalence_ratio = match emissions.phi {
            Some(phi) => phi,
            None => spec
                .lean_equivalence_ratio_for_heat(heat_j)
                .map_err(|error| error.to_string())?,
        };
        spec.validate().map_err(|error| error.to_string())?;
        Ok(spec)
    }
}

/// The cylinder's slider crank, for the second and the emission model.
fn geometry(card: &OttoEngineCard) -> VolumeTrajectoryInput {
    VolumeTrajectoryInput::SliderCrank {
        bore_m: card.bore_m,
        stroke_m: 2.0 * card.crank_radius_m,
        conrod_length_m: card.connecting_rod_m,
        compression_ratio: card.compression_ratio,
    }
}

/// The mean speed of a finished cycle [rad/s], or none before the first.
fn mean_speed(cycle: &CycleTotals) -> Option<f64> {
    (cycle.time_s > 0.0 && cycle.angle_rad > 0.0).then(|| cycle.angle_rad / cycle.time_s)
}

/// The charge now, and what the last whole cycle did (null before the first).
pub(super) fn values(system: &System, node: NodeId, declared: &Declared) -> Vec<(String, f64)> {
    let card = &declared.card;
    let Some(state) = system.state::<GasCylinderState>(node) else {
        return Vec::new();
    };
    let angle_rad = state.theta_rad.rem_euclid(FOUR_STROKE_RAD);
    let torque_n_m = match system.port(node, "crank") {
        Some(port) if system.steps() > 0 => system.last_output(port)[0],
        _ => f64::NAN,
    };
    let last = &state.last_cycle;
    let whole = |value: f64| {
        if state.completed_cycles > 0 {
            value
        } else {
            f64::NAN
        }
    };
    // Exact below 2^53 cycles.
    #[allow(clippy::cast_precision_loss)]
    let cycles = state.completed_cycles as f64;
    [
        ("crank_angle_rad", state.theta_rad),
        ("cycle_angle_rad", angle_rad),
        ("volume_m3", card.effective_volume_m3(angle_rad)),
        ("pressure_pa", state.pressure_pa),
        ("temperature_k", state.temp_k),
        ("burned_fraction", card.burn_fraction(angle_rad)),
        ("torque_n_m", torque_n_m),
        ("gas_mass_kg", card.trapped_mass_kg()),
        ("charge_temperature_k", state.charge_temp_k),
        ("largest_step_rad", state.largest_step_rad),
        ("cycles", cycles),
        (
            "last_cycle_speed_rad_s",
            whole(mean_speed(last).unwrap_or(f64::NAN)),
        ),
        ("last_cycle_work_j", whole(last.work_j)),
        ("last_cycle_fuel_heat_j", whole(last.heat_in_j)),
        ("last_cycle_wall_heat_j", whole(last.wall_j)),
        ("last_cycle_exhaust_heat_j", whole(last.exhaust_j)),
        ("last_cycle_peak_pressure_pa", whole(last.peak_pressure_pa)),
        ("last_cycle_efficiency", efficiency(last)),
        ("ideal_efficiency", card.ideal_efficiency()),
    ]
    .into_iter()
    .map(|(key, value)| (key.to_owned(), value))
    .collect()
}

/// Work over fuel heat of a cycle that burnt fuel.
fn efficiency(cycle: &CycleTotals) -> f64 {
    if cycle.heat_in_j > 0.0 {
        cycle.work_j / cycle.heat_in_j
    } else {
        f64::NAN
    }
}

/// The second model at the speed and charge temperature the run ended with;
/// for the final report only, since it integrates a whole cycle.
pub(super) fn closed_cycle_values(
    system: &System,
    node: NodeId,
    declared: &Declared,
) -> Vec<(String, f64)> {
    let Some(second) = &declared.second else {
        return Vec::new();
    };
    let at_end = system
        .state::<GasCylinderState>(node)
        .and_then(|state| Some((mean_speed(&state.last_cycle)?, state.charge_temp_k)));
    let result = at_end
        .and_then(|(speed, charge_temp_k)| second.run(&declared.card, speed, charge_temp_k).ok());
    let read = |pick: fn(&ClosedCycleSimReceipt) -> f64| result.as_ref().map_or(f64::NAN, pick);
    let fuelled = declared.card.fuel_energy_per_cycle_j > 0.0;
    let mut values = [
        ("work_j", read(|r| r.ledger.indicated_work_j)),
        ("fuel_heat_j", read(|r| r.ledger.combustion_heat_in_j)),
        ("wall_heat_j", read(|r| r.ledger.wall_heat_loss_j)),
        ("leak_heat_j", read(|r| r.ledger.blowby_enthalpy_out_j)),
        ("leak_mass_kg", read(|r| r.ledger.blowby_mass_kg)),
        (
            "crevice_heat_j",
            read(|r| r.ledger.crevice_net_enthalpy_out_j),
        ),
        ("friction_work_j", read(|r| r.ledger.friction_work_j)),
        ("shaft_work_j", read(|r| r.ledger.brake_work_j)),
        ("peak_pressure_pa", read(|r| r.peak_pressure_pa)),
        ("peak_temperature_k", read(|r| r.peak_temperature_k)),
        ("gas_mass_kg", read(|r| r.initial_mass_kg)),
        (
            "efficiency",
            if fuelled {
                read(|r| r.indicated_thermal_efficiency)
            } else {
                f64::NAN
            },
        ),
        (
            "energy_residual_j",
            read(|r| r.ledger.energy_balance_residual_j),
        ),
        ("mass_residual_kg", read(|r| r.mass_balance_residual_kg)),
    ]
    .into_iter()
    .map(|(key, value)| (format!("closed_cycle.{key}"), value))
    .collect::<Vec<_>>();
    if let Some(emissions) = &second.emissions {
        let emitted = emissions.last.as_ref().and_then(|r| r.as_deref().ok());
        values.extend(emission_values(emitted));
        if let Some(kelvin) = second.pt_rh_temperature_k {
            let catalyst = emitted.and_then(|e| e.catalyst.as_ref());
            values.extend([
                ("emissions.pt_rh_temperature_k".into(), kelvin),
                (
                    "emissions.nox_conversion".into(),
                    catalyst.map_or(f64::NAN, |c| c.nox_efficiency),
                ),
                (
                    "emissions.outlet_nox_ppm".into(),
                    catalyst.map_or(f64::NAN, |c| c.nox_out_ppm),
                ),
            ]);
        }
    }
    values
}

/// The emission model's numbers, all null when it was not computed.
fn emission_values(emitted: Option<&Emitted>) -> Vec<(String, f64)> {
    let read = |pick: fn(&Emitted) -> f64| emitted.map_or(f64::NAN, pick);
    let worst = |emitted: &Emitted| {
        let report = &emitted.report;
        report
            .single_zone
            .max_nitrogen_atom_relative_residual
            .max(report.multi_zone.max_nitrogen_atom_relative_residual)
    };
    #[allow(clippy::cast_precision_loss)]
    let zones = |emitted: &Emitted| emitted.report.multi_zone.num_burned_zones as f64;
    [
        ("equivalence_ratio", read(|e| e.equivalence_ratio)),
        ("egr_mass_fraction", read(|e| e.egr_mass_fraction)),
        ("spark_deg", read(|e| e.report.multi_zone.spark_angle_deg)),
        ("charge_temperature_k", read(|e| e.charge_temperature_k)),
        (
            "indicated_efficiency",
            read(|e| e.report.multi_zone.indicated_thermal_efficiency),
        ),
        ("fuel_heat_j", read(|e| e.report.multi_zone.heat_released_j)),
        ("work_j", read(|e| e.report.multi_zone.indicated_work_j)),
        (
            "peak_pressure_pa",
            read(|e| e.report.multi_zone.peak_pressure_pa),
        ),
        ("zones", read(zones)),
        ("no_ppm", read(|e| e.report.multi_zone.evo_no_ppm)),
        ("no2_ppm", read(|e| e.report.multi_zone.evo_no2_ppm)),
        ("nox_ppm", read(|e| e.report.multi_zone.evo_nox_ppm)),
        (
            "equilibrium_no_ppm",
            read(|e| e.report.multi_zone.evo_equilibrium_no_ppm),
        ),
        (
            "nox_g_per_kwh",
            read(|e| {
                if e.report.multi_zone.indicated_work_j > 0.0 {
                    e.report.multi_zone.indicated_specific_nox_g_per_kwh
                } else {
                    f64::NAN
                }
            }),
        ),
        (
            "first_zone_peak_temperature_k",
            read(|e| e.report.first_zone_peak_temp_k),
        ),
        (
            "last_zone_peak_temperature_k",
            read(|e| e.report.last_zone_peak_temp_k),
        ),
        ("one_zone_no_ppm", read(|e| e.report.single_zone.evo_no_ppm)),
        (
            "one_zone_no2_ppm",
            read(|e| e.report.single_zone.evo_no2_ppm),
        ),
        (
            "one_zone_nox_ppm",
            read(|e| e.report.single_zone.evo_nox_ppm),
        ),
        (
            "one_zone_peak_temperature_k",
            read(|e| e.report.single_zone_peak_temp_k),
        ),
        ("nitrogen_residual", read(worst)),
    ]
    .into_iter()
    .map(|(key, value)| (format!("emissions.{key}"), value))
    .collect()
}

/// A few sentences per cylinder, in the units an engine is usually given in.
pub(super) fn text_report(values: &[(&str, Vec<(String, f64)>, Option<&Declared>)]) -> String {
    let mut out = String::new();
    for (name, values, declared) in values {
        let at = |key: &str| {
            values
                .iter()
                .find(|(known, _)| known == key)
                .map_or(f64::NAN, |(_, value)| *value)
        };
        let _ = writeln!(out, "\nEngine cylinder {name}:");
        if at("cycles") < 1.0 {
            let _ = writeln!(out, "  no whole cycle yet: run for longer");
            continue;
        }
        let rpm = at("last_cycle_speed_rad_s") * 60.0 / TAU;
        let _ = writeln!(
            out,
            "  last cycle at {rpm:.0} rpm: {:.1} J of work, highest pressure {:.1} bar",
            at("last_cycle_work_j"),
            at("last_cycle_peak_pressure_pa") * 1.0e-5
        );
        if at("last_cycle_fuel_heat_j") > 0.0 {
            let _ = writeln!(
                out,
                "  of {:.1} J of fuel heat {:.1} % became work, {:.1} % went to the walls and \
                 {:.1} % left with the exhaust; without losses the ideal cycle gives {:.1} %",
                at("last_cycle_fuel_heat_j"),
                100.0 * at("last_cycle_efficiency"),
                100.0 * at("last_cycle_wall_heat_j") / at("last_cycle_fuel_heat_j"),
                100.0 * at("last_cycle_exhaust_heat_j") / at("last_cycle_fuel_heat_j"),
                100.0 * at("ideal_efficiency")
            );
        }
        if at("closed_cycle.work_j").is_finite() {
            let _ = writeln!(
                out,
                "  closed cycle with Woschni's wall heat at that speed: {:.1} % became work \
                 ({:.1} J, {:.1} J after friction), {:.1} J to the walls, {:.1} J leaked, highest \
                 pressure {:.1} bar",
                100.0 * at("closed_cycle.efficiency"),
                at("closed_cycle.work_j"),
                at("closed_cycle.shaft_work_j"),
                at("closed_cycle.wall_heat_j"),
                at("closed_cycle.leak_heat_j"),
                at("closed_cycle.peak_pressure_pa") * 1.0e-5
            );
        }
        let emits = declared.is_some_and(Declared::emits);
        if emits {
            emission_text(&mut out, &at, *declared);
        }
        let _ = writeln!(
            out,
            "  the crank turned at most {:.2} degrees in a step; {}",
            at("largest_step_rad").to_degrees(),
            if emits {
                "species of this cylinder: not modelled"
            } else {
                "species and emissions: not modelled"
            }
        );
    }
    out
}

/// The emission model's paragraph, or why it has none.
fn emission_text(out: &mut String, at: &dyn Fn(&str) -> f64, declared: Option<&Declared>) {
    let Some(second) = declared.and_then(|declared| declared.second.as_ref()) else {
        return;
    };
    let Some(emissions) = &second.emissions else {
        return;
    };
    if !at("emissions.no_ppm").is_finite() {
        let why = emissions
            .last
            .as_ref()
            .and_then(|r| r.as_ref().err())
            .map_or("no completed run", String::as_str);
        let _ = writeln!(out, "  emissions: not computed ({why})");
        return;
    }
    let fuel = match &emissions.fuel {
        EngineNoxFuel::Methane => "methane",
        EngineNoxFuel::NaturalGas { .. } => "natural gas",
        EngineNoxFuel::Other(name) => name.as_str(),
    };
    let losses = if second.leak_area_m2 > 0.0 || second.crevice_ratio > 0.0 {
        ", and without the closed cycle's leak and crevices"
    } else {
        ""
    };
    let mixture = if emissions.phi.is_some() {
        format!(
            "the declared mixture releases {:.1} J independently of the shaft's fuel heat",
            at("emissions.fuel_heat_j")
        )
    } else {
        format!(
            "the lean mixture whose burn releases the last cycle’s {:.1} J in this charge",
            at("emissions.fuel_heat_j")
        )
    };
    let _ = writeln!(
        out,
        "  emissions, from a third model at that speed: fs-gas's GRI-Mech 3.0 reactions in {fuel} \
         at an equivalence ratio of {:.3}, {mixture}, with {:.1}% EGR{losses}:",
        at("emissions.equivalence_ratio"),
        100.0 * emissions.egr
    );
    let _ = writeln!(
        out,
        "    NO {:.0} ppm with {:.0} burned zones (the first to burn peaks at {:.0} K, the last at \
         {:.0} K) and {:.0} ppm with one ({:.0} K); NO2 {:.1} ppm; {:.2} g of NOx (as NO2) per \
         kWh of its work",
        at("emissions.no_ppm"),
        at("emissions.zones"),
        at("emissions.first_zone_peak_temperature_k"),
        at("emissions.last_zone_peak_temperature_k"),
        at("emissions.one_zone_no_ppm"),
        at("emissions.one_zone_peak_temperature_k"),
        at("emissions.no2_ppm"),
        at("emissions.nox_g_per_kwh")
    );
    let _ = writeln!(
        out,
        "    read where the exhaust opens, {EXHAUST_OPENS_DEG:.0} degrees after top dead centre, \
         where equilibrium would hold {:.1} ppm of NO; nitrogen atoms balance to {:.1e}",
        at("emissions.equilibrium_no_ppm"),
        at("emissions.nitrogen_residual")
    );
    let _ = writeln!(
        out,
        "    its own cycle, with the mixture's heat capacities: {:.1} J of work, highest \
         pressure {:.1} bar; soot: not computed",
        at("emissions.work_j"),
        at("emissions.peak_pressure_pa") * 1.0e-5
    );
    if let Some(kelvin) = second.pt_rh_temperature_k {
        let _ = writeln!(
            out,
            "    Pt-Rh at fixed {kelvin:.1} K (fitted, no warm-up). NOx {:.2} to {:.2} ppm wet, {:.2}% converted.",
            at("emissions.nox_ppm"),
            at("emissions.outlet_nox_ppm"),
            100.0 * at("emissions.nox_conversion")
        );
    }
}

/// What the report must not be read as saying, with or without the emission
/// model.
pub(super) fn no_claim(emissions: bool) -> String {
    let emitted = if emissions {
        format!(
            "emissions: NO and NO2 only, from a third model of the cylinder, fs-gas's GRI-Mech \
             3.0 reactions in methane or natural gas at the declared mixture or the lean \
             mixture derived from fuel heat, in equal-mass burned zones without leak or \
             crevices, read {EXHAUST_OPENS_DEG:.0} degrees after top dead centre, where the scene has \
             no exhaust valve, and not checked against a measured engine; soot: not computed"
        )
    } else {
        "emissions: not computed".to_owned()
    };
    format!("{NO_CLAIM_HEAD}; {emitted}; {NO_CLAIM_TAIL}")
}

const NO_CLAIM_HEAD: &str = "an engine_cylinder holds one mass of a perfect gas with \
     constant heat capacities; its burn curve is a fit or an ideal the scene supplies, not a \
     computed flame; heat reaches its walls through one constant conductance; while the valves \
     are open it gives up heat and keeps its gas, so there is no pumping work, valve timing, \
     charge that varies with speed or wave in a pipe; species: not modelled";

const NO_CLAIM_TAIL: &str = "the closed_cycle values are a second model with Woschni's \
     correlation at one constant speed, not a check against a measured engine";
