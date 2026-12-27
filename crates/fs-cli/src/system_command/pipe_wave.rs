//! Unified 1-D pipe pressure-wave scene runner (`frankensim system <pipe_scene.json>`)
//! covering both liquid water hammer (`fs-flux::hydraulics::simulate_water_hammer_pipe_moc`)
//! and 1-D compressible gas dynamics (`fs-gas::dynamics::Euler1d`) from one shared
//! scene description (`frankensim-rc-1109-root-3gc12.29.77`).
//!
//! The fluid card selects the physical solver automatically:
//! - Liquid cards (`phase = "liquid"` or `deaerated-water-20c` / `water-20c` /
//!   `iso-vg46-mineral-oil-40c`) route to `fs-flux::hydraulics` Courant-1 Method of
//!   Characteristics with Korteweg-Moens compliant-pipe wave speed.
//! - Gas cards (`phase = "gas"` or `air` / `nitrogen` / `methane` / `exhaust-gas`)
//!   route to `fs-gas::dynamics::Euler1d` conservative HLLC/MUSCL SSP-RK2 finite
//!   volumes over an explicit NASA-9 ideal-gas caloric model.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::fmt::Write as _;

use fs_evidence::ValidityDomain;
use fs_flux::hydraulics::{
    CavitationPolicy, CompliantPipeSpec, FluidCardAuthority, HydraulicFluidCard,
    PipeEndBoundary, PipeInitialProfile, simulate_water_hammer_pipe_moc,
};
use fs_gas::dynamics::{
    Boundaries, Boundary, CaloricDomain, Conserved, Euler1d, FaceFlux, FrozenGas, Mesh1d,
    Reconstruction, StepControl,
};
use fs_matdb::{ConstitutiveModelCard, InitialStatePolicy, LawId, LawParameter, Provenance};
use fs_qty::{Length, MolarMass, Pressure, Temperature, Time};
use fs_thermochem::mixture::FrozenIdealGasMixtureModelV1;
use fs_thermochem::{
    Composition, CompositionBasis, ElementalReferenceIdV1, Nasa9RegionV1,
    Nasa9StandardStateModelV1, ReferenceEquationOfStateV1, SpeciesId, StandardStateConventionV1,
    StandardStatePhaseV1, UNIVERSAL_GAS_CONSTANT_J_PER_MOL_K, required_nasa9_parameter_dims,
};

use crate::json_read::JsonValue as J;
use crate::{CommandOutput, exit, push_json_string};

/// Scene schema identifier for unified gas & liquid pipe pressure-wave runs.
pub(crate) const PIPE_WAVE_SCHEMA: &str = "frankensim.pipe-wave.v1";

const SOLVER_LIQUID_MOC: &str = "fs-flux::hydraulics::moc-water-hammer";
const SOLVER_GAS_EULER: &str = "fs-gas::dynamics::euler1d-hllc-muscl";

/// Fast sniff check used by `system_command::run` before falling through to the
/// general element-graph parser.
#[must_use]
pub(crate) fn looks_like_pipe_wave_scene(text: &str) -> bool {
    let Ok(val) = J::parse(text) else {
        return false;
    };
    val.str_field("schema") == Some(PIPE_WAVE_SCHEMA)
        || val.str_field("scene") == Some("pipe-wave")
}

fn fail(code: &'static str, message: impl Into<String>, json: bool) -> CommandOutput {
    let msg = message.into();
    let stdout = if json {
        let mut s = String::from("{\"command\":\"system\",\"status\":\"refused\",\"code\":");
        push_json_string(&mut s, code);
        s.push_str(",\"message\":");
        push_json_string(&mut s, &msg);
        s.push_str("}\n");
        s
    } else {
        format!("status=refused\ncode={code}\nmessage={msg}\n")
    };
    CommandOutput {
        exit_code: exit::REFUSED,
        stdout,
        stderr: format!("error[{code}]: {msg}\n"),
    }
}

fn quoted(s: &str) -> String {
    let mut out = String::new();
    push_json_string(&mut out, s);
    out
}

fn req_obj<'a>(root: &'a J, key: &str) -> Result<&'a J, String> {
    let v = root
        .get(key)
        .ok_or_else(|| format!("missing required object `{key}`"))?;
    if !matches!(v, J::Object(_)) {
        return Err(format!("`{key}` must be a JSON object"));
    }
    Ok(v)
}

fn req_pos(obj: &J, key: &str, scope: &str) -> Result<f64, String> {
    let v = obj
        .f64_field(key)
        .ok_or_else(|| format!("{scope}: missing finite numeric `{key}`"))?;
    if !v.is_finite() || v <= 0.0 {
        return Err(format!("{scope}.{key} must be strictly positive, got {v}"));
    }
    Ok(v)
}

fn opt_num(obj: &J, key: &str, default: f64, scope: &str) -> Result<f64, String> {
    match obj.get(key) {
        None | Some(J::Null) => Ok(default),
        Some(v) => v
            .as_f64()
            .filter(|x| x.is_finite())
            .ok_or_else(|| format!("{scope}.{key} must be a finite number")),
    }
}

#[derive(Debug, Clone)]
enum FluidSelection {
    Liquid {
        card: HydraulicFluidCard,
        temperature_k: f64,
    },
    Gas {
        card_id: String,
        gamma: f64,
        molar_mass_kg_mol: f64,
        default_temp_k: f64,
    },
}

#[derive(Debug, Clone, Copy)]
enum EndSpec {
    Open {
        pressure_pa: f64,
        temperature_k: f64,
    },
    Closed,
    Tank {
        pressure_pa: f64,
        temperature_k: f64,
    },
    Valve {
        closing_time_s: f64,
        initial_velocity_m_s: f64,
        downstream_pressure_pa: f64,
        downstream_temperature_k: f64,
    },
    EngineRunner {
        is_exhaust: bool,
        rpm: f64,
        bore_m: f64,
        stroke_m: f64,
        connecting_rod_m: f64,
        compression_ratio: f64,
        cylinder_base_pressure_pa: f64,
        cylinder_temp_k: f64,
    },
}

#[derive(Debug, Clone, Copy)]
enum InitialSpec {
    Uniform {
        pressure_pa: f64,
        temperature_k: f64,
        velocity_m_s: f64,
    },
    Diaphragm {
        diaphragm_x_m: f64,
        left_p: f64,
        left_t: f64,
        left_u: f64,
        right_p: f64,
        right_t: f64,
        right_u: f64,
    },
}

fn parse_fluid(fluid: &J) -> Result<FluidSelection, String> {
    let card_name = fluid.str_field("card").unwrap_or("custom");
    let explicit_phase = fluid.str_field("phase");
    let inferred_phase = match explicit_phase {
        Some("liquid") => "liquid",
        Some("gas") => "gas",
        Some(other) => {
            return Err(format!(
                "fluid.phase `{other}` unsupported; use `liquid` or `gas`"
            ));
        }
        None => match card_name.to_ascii_lowercase().as_str() {
            "water" | "water-20c" | "deaerated-water-20c" | "oil" | "iso-vg46-mineral-oil-40c" => {
                "liquid"
            }
            "air" | "nitrogen" | "n2" | "methane" | "ch4" | "exhaust-gas" => "gas",
            other => {
                if fluid.get("bulk_modulus_pa").is_some() {
                    "liquid"
                } else if fluid.get("gamma").is_some() {
                    "gas"
                } else {
                    return Err(format!(
                        "fluid.card `{other}` unrecognized; declare fluid.phase (`liquid` or `gas`) or choose a known card"
                    ));
                }
            }
        },
    };

    if inferred_phase == "liquid" {
        let mut card = match card_name.to_ascii_lowercase().as_str() {
            "iso-vg46-mineral-oil-40c" | "oil" => HydraulicFluidCard::iso_vg46_mineral_oil_estimate(),
            _ => HydraulicFluidCard::deaerated_water_20c_estimate(),
        };
        if card_name != "custom" {
            card.fluid_id = card_name.to_owned();
        }
        if let Some(rho) = fluid.f64_field("density_kg_m3") {
            card.density_kg_m3 = rho;
        }
        if let Some(k) = fluid.f64_field("bulk_modulus_pa") {
            card.bulk_modulus_pa = k;
        }
        if let Some(pv) = fluid.f64_field("vapor_pressure_pa") {
            card.vapor_pressure_pa = pv;
        }
        if let Some(mu) = fluid.f64_field("dynamic_viscosity_pa_s") {
            card.dynamic_viscosity_pa_s = mu;
        }
        if let Some(ag) = fluid.f64_field("entrained_gas_fraction_ref") {
            card.entrained_gas_fraction_ref = ag;
        }
        card.authority = FluidCardAuthority::Estimated;
        card.validate().map_err(|e| e.to_string())?;
        let temperature_k = opt_num(fluid, "temperature_k", 293.15, "fluid")?;
        Ok(FluidSelection::Liquid {
            card,
            temperature_k,
        })
    } else {
        let (def_gamma, def_molar_mass) = match card_name.to_ascii_lowercase().as_str() {
            "nitrogen" | "n2" => (1.40, 0.028_013_4),
            "methane" | "ch4" => (1.305, 0.016_042_5),
            "exhaust-gas" => (1.33, 0.028_8),
            _ => (1.40, 0.028_965_2), // dry air
        };
        let gamma = opt_num(fluid, "gamma", def_gamma, "fluid")?;
        let molar_mass_kg_mol = opt_num(fluid, "molar_mass_kg_mol", def_molar_mass, "fluid")?;
        let default_temp_k = opt_num(fluid, "temperature_k", 300.0, "fluid")?;
        if !(1.05..=2.0).contains(&gamma) {
            return Err(format!("fluid.gamma must lie in [1.05, 2.0], got {gamma}"));
        }
        if molar_mass_kg_mol <= 0.0 {
            return Err("fluid.molar_mass_kg_mol must be strictly positive".to_owned());
        }
        Ok(FluidSelection::Gas {
            card_id: card_name.to_owned(),
            gamma,
            molar_mass_kg_mol,
            default_temp_k,
        })
    }
}

fn parse_end(obj: &J, scope: &str, default_p: f64, default_t: f64, default_u: f64) -> Result<EndSpec, String> {
    let kind = obj
        .str_field("kind")
        .ok_or_else(|| format!("{scope}: missing string `kind`"))?;
    match kind {
        "open" => Ok(EndSpec::Open {
            pressure_pa: opt_num(obj, "pressure_pa", default_p, scope)?,
            temperature_k: opt_num(obj, "temperature_k", default_t, scope)?,
        }),
        "closed" => Ok(EndSpec::Closed),
        "tank" | "reservoir" => Ok(EndSpec::Tank {
            pressure_pa: opt_num(obj, "pressure_pa", default_p, scope)?,
            temperature_k: opt_num(obj, "temperature_k", default_t, scope)?,
        }),
        "valve" => {
            let closing_time_s = opt_num(obj, "closing_time_s", 0.0, scope)?;
            if closing_time_s < 0.0 {
                return Err(format!("{scope}.closing_time_s must be >= 0"));
            }
            let initial_velocity_m_s = opt_num(obj, "initial_velocity_m_s", default_u, scope)?;
            let downstream_pressure_pa = opt_num(obj, "downstream_pressure_pa", default_p, scope)?;
            let downstream_temperature_k =
                opt_num(obj, "downstream_temperature_k", default_t, scope)?;
            Ok(EndSpec::Valve {
                closing_time_s,
                initial_velocity_m_s,
                downstream_pressure_pa,
                downstream_temperature_k,
            })
        }
        "engine_runner" => {
            let role = obj.str_field("role").unwrap_or("intake");
            let is_exhaust = match role {
                "intake" => false,
                "exhaust" => true,
                other => {
                    return Err(format!(
                        "{scope}.role `{other}` must be `intake` or `exhaust`"
                    ));
                }
            };
            let rpm = opt_num(obj, "rpm", 3000.0, scope)?;
            if rpm <= 0.0 {
                return Err(format!("{scope}.rpm must be positive"));
            }
            Ok(EndSpec::EngineRunner {
                is_exhaust,
                rpm,
                bore_m: opt_num(obj, "bore_m", 0.086, scope)?,
                stroke_m: opt_num(obj, "stroke_m", 0.086, scope)?,
                connecting_rod_m: opt_num(obj, "connecting_rod_m", 0.145, scope)?,
                compression_ratio: opt_num(obj, "compression_ratio", 10.0, scope)?,
                cylinder_base_pressure_pa: opt_num(
                    obj,
                    "cylinder_pressure_pa",
                    if is_exhaust { 350_000.0 } else { 75_000.0 },
                    scope,
                )?,
                cylinder_temp_k: opt_num(
                    obj,
                    "cylinder_temperature_k",
                    if is_exhaust { 900.0 } else { 320.0 },
                    scope,
                )?,
            })
        }
        other => Err(format!(
            "{scope}.kind `{other}` unsupported; use open, closed, tank, valve, or engine_runner"
        )),
    }
}

fn parse_initial(obj: &J, default_t: f64) -> Result<InitialSpec, String> {
    if let Some(x_d) = obj.f64_field("diaphragm_x_m") {
        let left = req_obj(obj, "left")?;
        let right = req_obj(obj, "right")?;
        Ok(InitialSpec::Diaphragm {
            diaphragm_x_m: x_d,
            left_p: req_pos(left, "pressure_pa", "initial.left")?,
            left_t: opt_num(left, "temperature_k", default_t, "initial.left")?,
            left_u: opt_num(left, "velocity_m_s", 0.0, "initial.left")?,
            right_p: req_pos(right, "pressure_pa", "initial.right")?,
            right_t: opt_num(right, "temperature_k", default_t, "initial.right")?,
            right_u: opt_num(right, "velocity_m_s", 0.0, "initial.right")?,
        })
    } else {
        Ok(InitialSpec::Uniform {
            pressure_pa: req_pos(obj, "pressure_pa", "initial")?,
            temperature_k: opt_num(obj, "temperature_k", default_t, "initial")?,
            velocity_m_s: opt_num(obj, "velocity_m_s", 0.0, "initial")?,
        })
    }
}

fn build_ideal_frozen_gas(
    card_id: &str,
    gamma: f64,
    molar_mass_kg_mol: f64,
) -> Result<FrozenGas, String> {
    let cp_over_r = gamma / (gamma - 1.0);
    let mut a = [0.0; 9];
    a[2] = cp_over_r;
    let mut parameters = BTreeMap::new();
    for ((name, dims), value) in required_nasa9_parameter_dims().into_iter().take(9).zip(a) {
        parameters.insert(name.to_owned(), LawParameter { value, dims });
    }
    parameters.insert(
        "reference_pressure".into(),
        LawParameter {
            value: 101_325.0,
            dims: Pressure::DIMS,
        },
    );
    let t_min = 20.0;
    let t_max = 6_000.0;
    let card = ConstitutiveModelCard {
        law: LawId("nasa9-standard-state".into()),
        law_version: 1,
        parameters,
        state_schema_version: 0,
        initial_state: InitialStatePolicy::ZeroInternalState,
        validity: ValidityDomain::unconstrained().with("T", t_min, t_max),
        sources: Vec::new(),
        provenance: Provenance {
            source: format!("Ideal gas card `{card_id}` (gamma={gamma}, M={molar_mass_kg_mol})"),
            license: "FrankenSim built-in ideal-gas card".into(),
            artifact: None,
        },
    };
    let convention = StandardStateConventionV1::new(
        StandardStatePhaseV1::Gas,
        ReferenceEquationOfStateV1::IdealGas,
        Pressure::new(101_325.0),
        ElementalReferenceIdV1::new("pipe-wave-ideal-gas").map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    let species = Nasa9StandardStateModelV1::new(
        SpeciesId::new(card_id).unwrap_or_else(|_| SpeciesId::new("ideal-gas").expect("valid id")),
        MolarMass::new(molar_mass_kg_mol),
        convention,
        vec![Nasa9RegionV1::from_card(card).map_err(|e| e.to_string())?],
    )
    .map_err(|e| e.to_string())?;
    let mix = FrozenIdealGasMixtureModelV1::new(
        vec![species],
        Composition::new(CompositionBasis::MoleFraction, vec![1.0]).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    FrozenGas::new(
        mix,
        CaloricDomain::new(Temperature::new(t_min), Temperature::new(t_max)),
        || false,
    )
    .map_err(|e| e.to_string())
}

fn gas_conserved_from_pt_u(
    gas: &FrozenGas,
    molar_mass_kg_mol: f64,
    pressure_pa: f64,
    temperature_k: f64,
    velocity_m_s: f64,
) -> Result<Conserved, String> {
    let r_spec = UNIVERSAL_GAS_CONSTANT_J_PER_MOL_K / molar_mass_kg_mol;
    let rho = pressure_pa / (r_spec * temperature_k);
    if !rho.is_finite() || rho <= 0.0 {
        return Err(format!(
            "invalid gas state p={pressure_pa} Pa, T={temperature_k} K -> rho={rho}"
        ));
    }
    gas.conserved(rho, velocity_m_s, pressure_pa)
        .map_err(|e| e.to_string())
}

fn gas_boundary_for_static(
    end: EndSpec,
    gas: &FrozenGas,
    molar_mass_kg_mol: f64,
) -> Result<Boundary, String> {
    match end {
        EndSpec::Open {
            pressure_pa,
            temperature_k,
        }
        | EndSpec::Tank {
            pressure_pa,
            temperature_k,
        } => {
            let res = gas_conserved_from_pt_u(gas, molar_mass_kg_mol, pressure_pa, temperature_k, 0.0)?;
            Ok(Boundary::Reservoir(res))
        }
        EndSpec::Closed => Ok(Boundary::Reflecting),
        EndSpec::Valve {
            downstream_pressure_pa,
            downstream_temperature_k,
            ..
        } => {
            let res = gas_conserved_from_pt_u(
                gas,
                molar_mass_kg_mol,
                downstream_pressure_pa,
                downstream_temperature_k,
                0.0,
            )?;
            Ok(Boundary::Reservoir(res))
        }
        EndSpec::EngineRunner {
            cylinder_base_pressure_pa,
            cylinder_temp_k,
            ..
        } => {
            let res = gas_conserved_from_pt_u(
                gas,
                molar_mass_kg_mol,
                cylinder_base_pressure_pa,
                cylinder_temp_k,
                0.0,
            )?;
            Ok(Boundary::Reservoir(res))
        }
    }
}

fn blend_flux(alpha_open: f64, open: FaceFlux, wall: FaceFlux) -> FaceFlux {
    let a = alpha_open.clamp(0.0, 1.0);
    let w = 1.0 - a;
    FaceFlux {
        mass: a * open.mass + w * wall.mass,
        momentum: a * open.momentum + w * wall.momentum,
        energy: a * open.energy + w * wall.energy,
        signal_speed: open.signal_speed.max(wall.signal_speed),
        used_hll_fallback: open.used_hll_fallback || wall.used_hll_fallback,
    }
}

fn wall_reflecting_flux(
    gas: &FrozenGas,
    interior: Conserved,
    outward_normal: f64,
) -> Result<FaceFlux, fs_gas::dynamics::Error> {
    let ghost = Conserved {
        density: interior.density,
        momentum: -interior.momentum,
        energy: interior.energy,
    };
    if outward_normal < 0.0 {
        gas.hllc_flux(ghost, interior, || false)
    } else {
        gas.hllc_flux(interior, ghost, || false)
    }
}

/// Evaluate the time-dependent engine-runner cylinder reservoir state and valve
/// open fraction from four-stroke slider-crank kinematics (`OttoEngineCard` geometry).
fn engine_runner_port_state(
    end: EndSpec,
    t_s: f64,
) -> (f64, f64, f64) {
    let EndSpec::EngineRunner {
        is_exhaust,
        rpm,
        bore_m,
        stroke_m,
        connecting_rod_m,
        compression_ratio,
        cylinder_base_pressure_pa,
        cylinder_temp_k,
    } = end
    else {
        return (0.0, 101_325.0, 300.0);
    };
    let omega = rpm * 2.0 * PI / 60.0;
    let theta = (omega * t_s).rem_euclid(4.0 * PI);
    let r = 0.5 * stroke_m;
    let lambda = (r / connecting_rod_m).clamp(0.0, 0.9);
    // Exact slider-crank piston displacement fraction from TDC (0..=1).
    let sin_t = theta.sin();
    let cos_t = theta.cos();
    let s_norm = 0.5 * (1.0 - cos_t + (1.0 - (1.0 - lambda * lambda * sin_t * sin_t).sqrt()) / lambda.max(1e-9));
    let cyl_area = 0.25 * PI * bore_m * bore_m;
    let v_disp = cyl_area * stroke_m;
    let v_clear = v_disp / (compression_ratio - 1.0).max(1.0);
    let _v_inst = v_clear + s_norm * v_disp;

    if !is_exhaust {
        // Intake stroke: theta in [0, pi], smooth half-sine valve lift & suction depression.
        if (0.0..=PI).contains(&theta) {
            let lift = theta.sin().max(0.0);
            let p_cyl = cylinder_base_pressure_pa * (1.0 - 0.18 * lift);
            (lift, p_cyl.max(15_000.0), cylinder_temp_k)
        } else {
            (0.0, cylinder_base_pressure_pa, cylinder_temp_k)
        }
    } else {
        // Exhaust stroke: theta in [3*pi, 4*pi], blowdown pulse decaying into scavenging.
        if (3.0 * PI..=4.0 * PI).contains(&theta) {
            let phase = theta - 3.0 * PI;
            let lift = phase.sin().max(0.0);
            let blowdown = (-3.0 * phase / PI).exp();
            let p_cyl = 101_325.0 + (cylinder_base_pressure_pa - 101_325.0).max(0.0) * blowdown;
            (lift, p_cyl.max(101_325.0), cylinder_temp_k)
        } else {
            (0.0, cylinder_base_pressure_pa, cylinder_temp_k)
        }
    }
}

/// Execute a unified `frankensim.pipe-wave.v1` scene and emit JSON or text output.
#[allow(clippy::too_many_lines)]
pub(crate) fn run_scene(text: &str, json: bool) -> CommandOutput {
    let root = match J::parse(text) {
        Ok(v) => v,
        Err(e) => return fail("pipe-wave-json", format!("invalid JSON: {e}"), json),
    };
    let name = root.str_field("name").unwrap_or("pipe-wave").to_owned();
    let pipe_obj = match req_obj(&root, "pipe") {
        Ok(v) => v,
        Err(e) => return fail("pipe-wave-input", e, json),
    };
    let fluid_obj = match req_obj(&root, "fluid") {
        Ok(v) => v,
        Err(e) => return fail("pipe-wave-input", e, json),
    };
    let left_obj = match req_obj(&root, "left") {
        Ok(v) => v,
        Err(e) => return fail("pipe-wave-input", e, json),
    };
    let right_obj = match req_obj(&root, "right") {
        Ok(v) => v,
        Err(e) => return fail("pipe-wave-input", e, json),
    };
    let init_obj = match req_obj(&root, "initial") {
        Ok(v) => v,
        Err(e) => return fail("pipe-wave-input", e, json),
    };

    let length_m = match req_pos(pipe_obj, "length_m", "pipe") {
        Ok(v) => v,
        Err(e) => return fail("pipe-wave-input", e, json),
    };
    let bore_m = match req_pos(pipe_obj, "bore_m", "pipe") {
        Ok(v) => v,
        Err(e) => return fail("pipe-wave-input", e, json),
    };
    let wall_thickness_m = match opt_num(pipe_obj, "wall_thickness_m", 0.01, "pipe") {
        Ok(v) if v > 0.0 => v,
        Ok(v) => return fail("pipe-wave-input", format!("pipe.wall_thickness_m={v} must be > 0"), json),
        Err(e) => return fail("pipe-wave-input", e, json),
    };
    let wall_youngs_modulus_pa = match opt_num(pipe_obj, "wall_youngs_modulus_pa", 2.0e11, "pipe") {
        Ok(v) if v > 0.0 => v,
        Ok(v) => return fail("pipe-wave-input", format!("pipe.wall_youngs_modulus_pa={v} must be > 0"), json),
        Err(e) => return fail("pipe-wave-input", e, json),
    };
    let darcy_friction_factor = match opt_num(pipe_obj, "darcy_friction_factor", 0.0, "pipe") {
        Ok(v) if v >= 0.0 => v,
        Ok(v) => return fail("pipe-wave-input", format!("pipe.darcy_friction_factor={v} must be >= 0"), json),
        Err(e) => return fail("pipe-wave-input", e, json),
    };
    let cells = match opt_num(pipe_obj, "cells", 100.0, "pipe") {
        Ok(v) if (4.0..=4096.0).contains(&v) => v.round() as usize,
        Ok(v) => return fail("pipe-wave-input", format!("pipe.cells={v} must lie in 4..=4096"), json),
        Err(e) => return fail("pipe-wave-input", e, json),
    };
    let pressure_limit_pa = pipe_obj.f64_field("pressure_limit_pa").filter(|v| v.is_finite() && *v > 0.0);
    let duration_s = match req_pos(&root, "duration_s", "scene") {
        Ok(v) => v,
        Err(e) => return fail("pipe-wave-input", e, json),
    };
    let probes_m: Vec<f64> = match root.get("probes_m") {
        None | Some(J::Null) => vec![0.0, 0.5 * length_m, length_m],
        Some(v) => match v.as_array() {
            Some(arr) => {
                let mut out = Vec::with_capacity(arr.len());
                for (idx, item) in arr.iter().enumerate() {
                    let Some(x) = item.as_f64().filter(|x| x.is_finite() && *x >= 0.0 && *x <= length_m * (1.0 + 1e-12)) else {
                        return fail("pipe-wave-input", format!("probes_m[{idx}] must lie in [0, {length_m}]"), json);
                    };
                    out.push(x);
                }
                out
            }
            None => return fail("pipe-wave-input", "probes_m must be an array of positions [m]", json),
        },
    };

    let fluid = match parse_fluid(fluid_obj) {
        Ok(f) => f,
        Err(e) => return fail("pipe-wave-fluid", e, json),
    };
    let default_t = match &fluid {
        FluidSelection::Liquid { temperature_k, .. } => *temperature_k,
        FluidSelection::Gas { default_temp_k, .. } => *default_temp_k,
    };
    let initial = match parse_initial(init_obj, default_t) {
        Ok(i) => i,
        Err(e) => return fail("pipe-wave-initial", e, json),
    };
    let (def_p_left, def_t_left, def_u_left, def_p_right, def_t_right, def_u_right) = match initial {
        InitialSpec::Uniform {
            pressure_pa,
            temperature_k,
            velocity_m_s,
        } => (
            pressure_pa,
            temperature_k,
            velocity_m_s,
            pressure_pa,
            temperature_k,
            velocity_m_s,
        ),
        InitialSpec::Diaphragm {
            left_p,
            left_t,
            left_u,
            right_p,
            right_t,
            right_u,
            ..
        } => (left_p, left_t, left_u, right_p, right_t, right_u),
    };
    let left_end = match parse_end(left_obj, "left", def_p_left, def_t_left, def_u_left) {
        Ok(e) => e,
        Err(e) => return fail("pipe-wave-boundary", e, json),
    };
    let right_end = match parse_end(right_obj, "right", def_p_right, def_t_right, def_u_right) {
        Ok(e) => e,
        Err(e) => return fail("pipe-wave-boundary", e, json),
    };

    match fluid {
        FluidSelection::Liquid {
            card,
            temperature_k,
        } => run_liquid_moc(
            &name,
            &card,
            temperature_k,
            CompliantPipeSpec {
                length_m,
                diameter_m: bore_m,
                wall_thickness_m,
                wall_youngs_modulus_pa,
                darcy_friction_factor,
            },
            left_end,
            right_end,
            initial,
            cells,
            duration_s,
            &probes_m,
            pressure_limit_pa,
            json,
        ),
        FluidSelection::Gas {
            card_id,
            gamma,
            molar_mass_kg_mol,
            ..
        } => {
            let cfl = match opt_num(&root, "cfl", 0.4, "scene") {
                Ok(v) if (0.05..=0.45).contains(&v) => v,
                Ok(v) => return fail("pipe-wave-input", format!("cfl={v} must lie in [0.05, 0.45]"), json),
                Err(e) => return fail("pipe-wave-input", e, json),
            };
            let recon = match root.str_field("reconstruction").unwrap_or("muscl") {
                "muscl" => Reconstruction::Muscl,
                "first-order" => Reconstruction::FirstOrder,
                other => {
                    return fail(
                        "pipe-wave-input",
                        format!("reconstruction `{other}` must be `muscl` or `first-order`"),
                        json,
                    );
                }
            };
            run_gas_euler(
                &name,
                &card_id,
                gamma,
                molar_mass_kg_mol,
                length_m,
                bore_m,
                left_end,
                right_end,
                initial,
                cells,
                duration_s,
                &probes_m,
                pressure_limit_pa,
                StepControl {
                    cfl,
                    reconstruction: recon,
                    maximum_halvings: 16,
                },
                json,
            )
        }
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn run_liquid_moc(
    name: &str,
    card: &HydraulicFluidCard,
    temperature_k: f64,
    pipe: CompliantPipeSpec,
    left_end: EndSpec,
    right_end: EndSpec,
    initial: InitialSpec,
    reaches: usize,
    duration_s: f64,
    probes_m: &[f64],
    pressure_limit_pa: Option<f64>,
    json: bool,
) -> CommandOutput {
    let map_end = |e: EndSpec, side: &str| -> Result<PipeEndBoundary, String> {
        match e {
            EndSpec::Open { pressure_pa, .. } => Ok(PipeEndBoundary::Open { pressure_pa }),
            EndSpec::Closed => Ok(PipeEndBoundary::Closed),
            EndSpec::Tank { pressure_pa, .. } => Ok(PipeEndBoundary::Tank { pressure_pa }),
            EndSpec::Valve {
                closing_time_s,
                initial_velocity_m_s,
                ..
            } => Ok(PipeEndBoundary::Valve {
                closing_time_s,
                initial_velocity_m_s,
            }),
            EndSpec::EngineRunner { .. } => Err(format!(
                "{side}: engine_runner end requires a compressible gas fluid card"
            )),
        }
    };
    let left = match map_end(left_end, "left") {
        Ok(b) => b,
        Err(e) => return fail("pipe-wave-boundary", e, json),
    };
    let right = match map_end(right_end, "right") {
        Ok(b) => b,
        Err(e) => return fail("pipe-wave-boundary", e, json),
    };
    let init_profile = match initial {
        InitialSpec::Uniform {
            pressure_pa,
            velocity_m_s,
            ..
        } => PipeInitialProfile::Steady {
            left_pressure_pa: pressure_pa,
            velocity_m_s,
        },
        InitialSpec::Diaphragm {
            diaphragm_x_m,
            left_p,
            left_u,
            right_p,
            right_u,
            ..
        } => PipeInitialProfile::Step {
            diaphragm_x_m,
            left_pressure_pa: left_p,
            left_velocity_m_s: left_u,
            right_pressure_pa: right_p,
            right_velocity_m_s: right_u,
        },
    };

    let rep = match simulate_water_hammer_pipe_moc(
        card,
        &pipe,
        temperature_k,
        left,
        right,
        init_profile,
        reaches,
        duration_s,
        probes_m,
        CavitationPolicy::AuditWithReceipt,
        &mut || false,
    ) {
        Ok(r) => r,
        Err(e) => return fail("pipe-wave-solve", e.to_string(), json),
    };

    let within_limit = pressure_limit_pa.map(|lim| rep.peak_pressure_pa <= lim);
    let mass_rel_err = rep.mass_balance_residual_kg.abs() / rep.initial_mass_kg.max(1e-12);
    let energy_scale = rep
        .initial_energy_j
        .abs()
        .max(rep.final_energy_j.abs())
        .max(rep.boundary_work_in_j.abs())
        .max(1.0);
    let energy_rel_err = rep.energy_balance_residual_j.abs() / energy_scale;

    let mut probes_json = String::from("[");
    let mut stderr = String::new();
    for (idx, pr) in rep.probes.iter().enumerate() {
        if idx > 0 {
            probes_json.push(',');
        }
        let p_peak = pr
            .samples
            .iter()
            .map(|&(_, p)| p)
            .fold(f64::NEG_INFINITY, f64::max);
        let p_min = pr
            .samples
            .iter()
            .map(|&(_, p)| p)
            .fold(f64::INFINITY, f64::min);
        let p_final = pr.samples.last().map_or(0.0, |&(_, p)| p);
        let _ = writeln!(
            stderr,
            "solver={SOLVER_LIQUID_MOC} t_end_s={:.6} x_m={:.4} p_peak_pa={:.2} p_min_pa={:.2} p_final_pa={:.2} wave_speed_m_s={:.2} mass_res_kg={:.3e} energy_res_j={:.3e}",
            rep.steps_executed as f64 * rep.dt_s,
            pr.actual_position_m,
            p_peak,
            p_min,
            p_final,
            rep.wave_speed_m_s,
            rep.mass_balance_residual_kg,
            rep.energy_balance_residual_j,
        );
        // Downsample very long trace arrays only in JSON output if > 600 points, preserving peak & endpoints.
        let stride = (pr.samples.len() / 512).max(1);
        let mut pts = String::from("[");
        let mut first = true;
        for (si, &(t, p)) in pr.samples.iter().enumerate() {
            if si % stride == 0 || si + 1 == pr.samples.len() {
                if !first {
                    pts.push(',');
                }
                first = false;
                let _ = write!(pts, "[{t:.8e},{p:.12e}]");
            }
        }
        pts.push(']');
        let _ = write!(
            probes_json,
            "{{\"requested_x_m\":{:.8e},\"actual_x_m\":{:.8e},\"peak_pressure_pa\":{p_peak:.12e},\"min_pressure_pa\":{p_min:.12e},\"final_pressure_pa\":{p_final:.12e},\"samples\":{pts}}}",
            pr.requested_position_m, pr.actual_position_m
        );
    }
    probes_json.push(']');

    let limit_json = pressure_limit_pa.map_or("null".to_owned(), |v| format!("{v:.12e}"));
    let within_json = within_limit.map_or("null".to_owned(), |b| b.to_string());

    let stdout = if json {
        format!(
            "{{\"command\":\"system\",\"schema\":{PIPE_WAVE_SCHEMA:?},\"status\":\"ok\",\"name\":{},\"phase\":\"liquid\",\"fluid_card\":{},\"solver\":{SOLVER_LIQUID_MOC:?},\"wave_speed_m_s\":{:.12e},\"dt_s\":{:.12e},\"steps\":{},\"peak_pressure_pa\":{:.12e},\"peak_pressure_position_m\":{:.12e},\"peak_pressure_time_s\":{:.12e},\"min_pressure_pa\":{:.12e},\"joukowsky_reference_pa\":{:.12e},\"pressure_limit_pa\":{limit_json},\"within_pressure_limit\":{within_json},\"cavitation_detected\":{},\"mass_balance\":{{\"initial_kg\":{:.12e},\"final_kg\":{:.12e},\"net_boundary_in_kg\":{:.12e},\"residual_kg\":{:.12e},\"relative_error\":{mass_rel_err:.12e}}},\"energy_balance\":{{\"initial_j\":{:.12e},\"final_j\":{:.12e},\"boundary_work_in_j\":{:.12e},\"friction_dissipation_j\":{:.12e},\"residual_j\":{:.12e},\"relative_error\":{energy_rel_err:.12e}}},\"probes\":{probes_json}}}\n",
            quoted(name),
            quoted(&card.fluid_id),
            rep.wave_speed_m_s,
            rep.dt_s,
            rep.steps_executed,
            rep.peak_pressure_pa,
            rep.peak_pressure_position_m,
            rep.peak_pressure_time_s,
            rep.min_pressure_pa,
            rep.joukowsky_reference_pa,
            rep.cavitation_detected,
            rep.initial_mass_kg,
            rep.final_mass_kg,
            rep.net_boundary_mass_in_kg,
            rep.mass_balance_residual_kg,
            rep.initial_energy_j,
            rep.final_energy_j,
            rep.boundary_work_in_j,
            rep.friction_dissipation_j,
            rep.energy_balance_residual_j,
        )
    } else {
        format!(
            "status=ok\ncommand=system\nschema={PIPE_WAVE_SCHEMA}\nname={name}\nphase=liquid\nfluid_card={}\nsolver={SOLVER_LIQUID_MOC}\nwave_speed_m_s={:.3}\npeak_pressure_pa={:.2}\npeak_pressure_position_m={:.3}\npeak_pressure_time_s={:.5}\nmin_pressure_pa={:.2}\njoukowsky_reference_pa={:.2}\nmass_balance_rel_err={mass_rel_err:.3e}\nenergy_balance_rel_err={energy_rel_err:.3e}\n",
            card.fluid_id,
            rep.wave_speed_m_s,
            rep.peak_pressure_pa,
            rep.peak_pressure_position_m,
            rep.peak_pressure_time_s,
            rep.min_pressure_pa,
            rep.joukowsky_reference_pa,
        )
    };
    CommandOutput {
        exit_code: exit::SUCCESS,
        stdout,
        stderr,
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn run_gas_euler(
    name: &str,
    card_id: &str,
    gamma: f64,
    molar_mass_kg_mol: f64,
    length_m: f64,
    bore_m: f64,
    left_end: EndSpec,
    right_end: EndSpec,
    initial: InitialSpec,
    cells: usize,
    duration_s: f64,
    probes_m: &[f64],
    pressure_limit_pa: Option<f64>,
    controls: StepControl,
    json: bool,
) -> CommandOutput {
    let gas = match build_ideal_frozen_gas(card_id, gamma, molar_mass_kg_mol) {
        Ok(g) => g,
        Err(e) => return fail("pipe-wave-gas-eos", e, json),
    };
    let area = 0.25 * PI * bore_m * bore_m;
    let dx = length_m / (cells as f64);
    let mesh = match Mesh1d::uniform(cells, Length::new(dx), area) {
        Ok(m) => m,
        Err(e) => return fail("pipe-wave-mesh", e.to_string(), json),
    };

    let mut q_init = Vec::with_capacity(cells);
    for i in 0..cells {
        let x = (i as f64 + 0.5) * dx;
        let (p, t, u) = match initial {
            InitialSpec::Uniform {
                pressure_pa,
                temperature_k,
                velocity_m_s,
            } => (pressure_pa, temperature_k, velocity_m_s),
            InitialSpec::Diaphragm {
                diaphragm_x_m,
                left_p,
                left_t,
                left_u,
                right_p,
                right_t,
                right_u,
            } => {
                if x <= diaphragm_x_m {
                    (left_p, left_t, left_u)
                } else {
                    (right_p, right_t, right_u)
                }
            }
        };
        match gas_conserved_from_pt_u(&gas, molar_mass_kg_mol, p, t, u) {
            Ok(q) => q_init.push(q),
            Err(e) => return fail("pipe-wave-initial", e, json),
        }
    }

    let left_bc = match gas_boundary_for_static(left_end, &gas, molar_mass_kg_mol) {
        Ok(b) => b,
        Err(e) => return fail("pipe-wave-boundary", e, json),
    };
    let right_bc = match gas_boundary_for_static(right_end, &gas, molar_mass_kg_mol) {
        Ok(b) => b,
        Err(e) => return fail("pipe-wave-boundary", e, json),
    };

    let gas_port_clone = match build_ideal_frozen_gas(card_id, gamma, molar_mass_kg_mol) {
        Ok(g) => g,
        Err(e) => return fail("pipe-wave-gas-eos", e, json),
    };
    let gas_decode = match build_ideal_frozen_gas(card_id, gamma, molar_mass_kg_mol) {
        Ok(g) => g,
        Err(e) => return fail("pipe-wave-gas-eos", e, json),
    };

    let ref_prim = match gas_decode.primitive(q_init[0], || false) {
        Ok(p) => p,
        Err(e) => return fail("pipe-wave-decode", e.to_string(), json),
    };
    let wave_speed_m_s = ref_prim.sound_speed;

    let mut flow = match Euler1d::new_on_mesh(
        gas,
        mesh,
        q_init,
        Boundaries::Ends {
            left: left_bc,
            right: right_bc,
        },
        || false,
    ) {
        Ok(f) => f,
        Err(e) => return fail("pipe-wave-euler-init", e.to_string(), json),
    };

    let probe_cells: Vec<(f64, f64, usize)> = probes_m
        .iter()
        .map(|&x| {
            let ci = ((x / dx).floor() as usize).min(cells - 1);
            (x, (ci as f64 + 0.5) * dx, ci)
        })
        .collect();
    let mut probe_traces: Vec<Vec<(f64, f64)>> = vec![Vec::new(); probe_cells.len()];

    let initial_totals = flow.totals();
    let mut net_boundary_mass = 0.0_f64;
    let mut net_boundary_energy = 0.0_f64;
    let mut max_mass_step_res = 0.0_f64;
    let mut max_energy_step_res = 0.0_f64;

    let mut peak_p = f64::NEG_INFINITY;
    let mut peak_pos = 0.0_f64;
    let mut peak_t = 0.0_f64;
    let mut min_p = f64::INFINITY;

    let mut sample_field = |flow: &Euler1d,
                            t_s: f64,
                            peak_p: &mut f64,
                            peak_pos: &mut f64,
                            peak_t: &mut f64,
                            min_p: &mut f64,
                            probe_traces: &mut [Vec<(f64, f64)>]|
     -> Result<(), String> {
        let states = flow.states();
        for (idx, &(_, _, ci)) in probe_cells.iter().enumerate() {
            let p = gas_decode
                .primitive(states[ci], || false)
                .map_err(|e| e.to_string())?
                .pressure;
            probe_traces[idx].push((t_s, p));
        }
        for (i, &q) in states.iter().enumerate() {
            let p = gas_decode
                .primitive(q, || false)
                .map_err(|e| e.to_string())?
                .pressure;
            if p > *peak_p {
                *peak_p = p;
                *peak_pos = (i as f64 + 0.5) * dx;
                *peak_t = t_s;
            }
            if p < *min_p {
                *min_p = p;
            }
        }
        Ok(())
    };

    if let Err(e) = sample_field(
        &flow,
        0.0,
        &mut peak_p,
        &mut peak_pos,
        &mut peak_t,
        &mut min_p,
        &mut probe_traces,
    ) {
        return fail("pipe-wave-decode", e, json);
    }

    let uses_dynamic_ports = matches!(
        left_end,
        EndSpec::Valve { .. } | EndSpec::EngineRunner { .. }
    ) || matches!(
        right_end,
        EndSpec::Valve { .. } | EndSpec::EngineRunner { .. }
    );

    let max_steps = 50_000usize;
    let mut steps = 0usize;
    while flow.time().value() + 1e-15 < duration_s {
        if steps >= max_steps {
            return fail(
                "pipe-wave-step-limit",
                format!("gas Euler1d exceeded {max_steps} steps before reaching t={duration_s} s"),
                json,
            );
        }
        let rem = (duration_s - flow.time().value()).max(1e-15);
        let rep = if uses_dynamic_ports {
            flow.step_with_ports(
                Time::new(rem),
                controls,
                |stage| {
                    let eval_end = |end: EndSpec,
                                    interior: Conserved,
                                    outward_normal: f64|
                     -> Result<Option<FaceFlux>, fs_gas::dynamics::Error> {
                        match end {
                            EndSpec::Valve {
                                closing_time_s,
                                downstream_pressure_pa,
                                downstream_temperature_k,
                                ..
                            } => {
                                let alpha = if closing_time_s <= 0.0 || stage.time >= closing_time_s {
                                    0.0
                                } else {
                                    (1.0 - stage.time / closing_time_s).clamp(0.0, 1.0)
                                };
                                let wall = wall_reflecting_flux(
                                    &gas_port_clone,
                                    interior,
                                    outward_normal,
                                )?;
                                if alpha <= 1e-12 {
                                    return Ok(Some(wall));
                                }
                                let res = gas_conserved_from_pt_u(
                                    &gas_port_clone,
                                    molar_mass_kg_mol,
                                    downstream_pressure_pa,
                                    downstream_temperature_k,
                                    0.0,
                                )
                                .map_err(|_| fs_gas::dynamics::Error::Invalid("valve reservoir state"))?;
                                let open = gas_port_clone.reservoir_flux(
                                    interior,
                                    res,
                                    outward_normal,
                                    || false,
                                )?;
                                Ok(Some(blend_flux(alpha, open, wall)))
                            }
                            EndSpec::EngineRunner { .. } => {
                                let (lift, p_cyl, t_cyl) = engine_runner_port_state(end, stage.time);
                                let wall = wall_reflecting_flux(
                                    &gas_port_clone,
                                    interior,
                                    outward_normal,
                                )?;
                                if lift <= 1e-12 {
                                    return Ok(Some(wall));
                                }
                                let res = gas_conserved_from_pt_u(
                                    &gas_port_clone,
                                    molar_mass_kg_mol,
                                    p_cyl,
                                    t_cyl,
                                    0.0,
                                )
                                .map_err(|_| fs_gas::dynamics::Error::Invalid("engine runner state"))?;
                                let open = gas_port_clone.reservoir_flux(
                                    interior,
                                    res,
                                    outward_normal,
                                    || false,
                                )?;
                                Ok(Some(blend_flux(lift, open, wall)))
                            }
                            _ => Ok(None),
                        }
                    };
                    let l_flux = eval_end(left_end, stage.left.0, -1.0)?;
                    let r_flux = eval_end(right_end, stage.right.0, 1.0)?;
                    Ok([l_flux, r_flux])
                },
                || false,
            )
        } else {
            flow.step(Time::new(rem), controls, || false)
        };
        let rep = match rep {
            Ok(r) => r,
            Err(e) => return fail("pipe-wave-euler-step", e.to_string(), json),
        };
        net_boundary_mass += rep.boundary_change.mass;
        net_boundary_energy += rep.boundary_change.energy;
        max_mass_step_res = max_mass_step_res.max(rep.conservation_residual.mass.abs());
        max_energy_step_res = max_energy_step_res.max(rep.conservation_residual.energy.abs());
        steps += 1;

        if let Err(e) = sample_field(
            &flow,
            flow.time().value(),
            &mut peak_p,
            &mut peak_pos,
            &mut peak_t,
            &mut min_p,
            &mut probe_traces,
        ) {
            return fail("pipe-wave-decode", e, json);
        }
    }

    let final_totals = flow.totals();
    let mass_residual = final_totals.mass - initial_totals.mass - net_boundary_mass;
    let energy_residual = final_totals.energy - initial_totals.energy - net_boundary_energy;
    let mass_rel_err = mass_residual.abs() / initial_totals.mass.abs().max(1e-12);
    let energy_rel_err = energy_residual.abs()
        / initial_totals
            .energy
            .abs()
            .max(final_totals.energy.abs())
            .max(1.0);

    // Final spatial profile (for exact Riemann / shock-tube comparisons).
    let mut profile_json = String::from("[");
    for (i, &q) in flow.states().iter().enumerate() {
        if i > 0 {
            profile_json.push(',');
        }
        let prim = match gas_decode.primitive(q, || false) {
            Ok(p) => p,
            Err(e) => return fail("pipe-wave-decode", e.to_string(), json),
        };
        let x = (i as f64 + 0.5) * dx;
        let _ = write!(
            profile_json,
            "{{\"x_m\":{x:.8e},\"density_kg_m3\":{:.12e},\"velocity_m_s\":{:.12e},\"pressure_pa\":{:.12e},\"temperature_k\":{:.12e}}}",
            prim.density, prim.velocity, prim.pressure, prim.temperature
        );
    }
    profile_json.push(']');

    let mut probes_json = String::from("[");
    let mut stderr = String::new();
    for (idx, (&(req_x, act_x, _), trace)) in probe_cells.iter().zip(&probe_traces).enumerate() {
        if idx > 0 {
            probes_json.push(',');
        }
        let p_peak = trace.iter().map(|&(_, p)| p).fold(f64::NEG_INFINITY, f64::max);
        let p_min = trace.iter().map(|&(_, p)| p).fold(f64::INFINITY, f64::min);
        let p_final = trace.last().map_or(0.0, |&(_, p)| p);
        let _ = writeln!(
            stderr,
            "solver={SOLVER_GAS_EULER} t_end_s={:.6} x_m={act_x:.4} p_peak_pa={p_peak:.2} p_min_pa={p_min:.2} p_final_pa={p_final:.2} wave_speed_m_s={wave_speed_m_s:.2} mass_res_kg={mass_residual:.3e} energy_res_j={energy_residual:.3e}",
            flow.time().value(),
        );
        let stride = (trace.len() / 512).max(1);
        let mut pts = String::from("[");
        let mut first = true;
        for (si, &(t, p)) in trace.iter().enumerate() {
            if si % stride == 0 || si + 1 == trace.len() {
                if !first {
                    pts.push(',');
                }
                first = false;
                let _ = write!(pts, "[{t:.8e},{p:.12e}]");
            }
        }
        pts.push(']');
        let _ = write!(
            probes_json,
            "{{\"requested_x_m\":{req_x:.8e},\"actual_x_m\":{act_x:.8e},\"peak_pressure_pa\":{p_peak:.12e},\"min_pressure_pa\":{p_min:.12e},\"final_pressure_pa\":{p_final:.12e},\"samples\":{pts}}}"
        );
    }
    probes_json.push(']');

    let limit_json = pressure_limit_pa.map_or("null".to_owned(), |v| format!("{v:.12e}"));
    let within_json = pressure_limit_pa.map_or("null".to_owned(), |lim| (peak_p <= lim).to_string());

    let stdout = if json {
        format!(
            "{{\"command\":\"system\",\"schema\":{PIPE_WAVE_SCHEMA:?},\"status\":\"ok\",\"name\":{},\"phase\":\"gas\",\"fluid_card\":{},\"solver\":{SOLVER_GAS_EULER:?},\"wave_speed_m_s\":{wave_speed_m_s:.12e},\"final_time_s\":{:.12e},\"steps\":{steps},\"peak_pressure_pa\":{peak_p:.12e},\"peak_pressure_position_m\":{peak_pos:.12e},\"peak_pressure_time_s\":{peak_t:.12e},\"min_pressure_pa\":{min_p:.12e},\"pressure_limit_pa\":{limit_json},\"within_pressure_limit\":{within_json},\"mass_balance\":{{\"initial_kg\":{:.12e},\"final_kg\":{:.12e},\"net_boundary_in_kg\":{net_boundary_mass:.12e},\"residual_kg\":{mass_residual:.12e},\"relative_error\":{mass_rel_err:.12e},\"max_step_residual_kg\":{max_mass_step_res:.12e}}},\"energy_balance\":{{\"initial_j\":{:.12e},\"final_j\":{:.12e},\"net_boundary_in_j\":{net_boundary_energy:.12e},\"residual_j\":{energy_residual:.12e},\"relative_error\":{energy_rel_err:.12e},\"max_step_residual_j\":{max_energy_step_res:.12e}}},\"probes\":{probes_json},\"final_profile\":{profile_json}}}\n",
            quoted(name),
            quoted(card_id),
            flow.time().value(),
            initial_totals.mass,
            final_totals.mass,
            initial_totals.energy,
            final_totals.energy,
        )
    } else {
        format!(
            "status=ok\ncommand=system\nschema={PIPE_WAVE_SCHEMA}\nname={name}\nphase=gas\nfluid_card={card_id}\nsolver={SOLVER_GAS_EULER}\nwave_speed_m_s={wave_speed_m_s:.3}\nfinal_time_s={:.6}\nsteps={steps}\npeak_pressure_pa={peak_p:.2}\npeak_pressure_position_m={peak_pos:.4}\npeak_pressure_time_s={peak_t:.6}\nmin_pressure_pa={min_p:.2}\nmass_balance_rel_err={mass_rel_err:.3e}\nenergy_balance_rel_err={energy_rel_err:.3e}\n",
            flow.time().value(),
        )
    };
    CommandOutput {
        exit_code: exit::SUCCESS,
        stdout,
        stderr,
    }
}
