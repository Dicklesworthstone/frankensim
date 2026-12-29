//! `frankensim [--json] kitchen-wave4 <refusal-bands|portability|chef-band|prior-transfer|pilot-t1|pilot-t2> ...` (`KM9.3`).
//!
//! Multi-site portability, robust recipe synthesis, redacted cross-site priors, and
//! quarantined bounded tail hypothesis pilots. Everything here is a model estimate; no
//! kitchen was measured for it:
//! 1. **`[F]` Refusal bands** (`build_frontier_refusal_archive`):
//!    Runs the 3-D-minus-1-D porous slab sweep of `KM1.2`
//!    (`fs_porous::extract_aspect_ratio_refusal_bands`) and reads the edge of the 1-D
//!    model from its output. The microwave-cavity edge of `KM3.2` is not calibrated.
//! 2. **Multi-Site Elevation & Climate Portability Engine**
//!    (`evaluate_site_portability`, `run_portability_sweep`):
//!    100% emergent from [`KitchenAssembly::ambient`] (`P_atm`, `T_amb`, `RH`)
//!    with zero hardcoded city lookups: water boiling point via exact Buck
//!    saturation inversion, Arrhenius braise-time shift, oven-spring expansion,
//!    Heskestad hood plume & convective HTC air-density scaling, walk-in
//!    Gosney-Olama infiltration & COP collapse, R-744 transcritical gas-cooler
//!    transition (`> 30.98 C`), air-cooled ice-machine harvest derating, and
//!    indoor kitchen WBGT via [`fs_airflow::wbgt::solve_indoor_wbgt`].
//! 3. **Chef Tolerance Band Synthesizer** (`synthesize_chef_tolerance_band`):
//!    Finds the widest `[T_set_min, T_set_max] x [t_pull_min, t_pull_max]` window in
//!    which a lumped cooking model meets the USDA `P_{T_ref}^z`, Maillard `Delta E` and
//!    cook-yield limits in at least 95 % of perturbed cooks (`+-15 F` droop, `+-2 min`
//!    pull jitter, `+-10%` batch mass), and the lowest 95%-CVaR setting inside it
//!    ([`fs_robust`]). A model estimate, not a food-safety guarantee.
//! 4. **Cross-Site Redacted Prior** (`evaluate_cross_site_prior_transfer`):
//!    Exports Law V-L2/V-L14/V-L16 clean archetype parameter priors
//!    (`^(NSF|ARCH)-[A-Z0-9-]+$`, zero PII, zero OEM brand strings) with
//!    variance inflation, and compares a second site's learning with and without
//!    them on batches the caller supplies. No two real sites exist yet, so the
//!    command refuses.
//! 5. **Quarantined Bounded Tail Hypothesis Pilots (`HYPOTHESIS`, zero P0 impact):**
//!    - **`T1`** (`score_used_equipment_arbitrage_batch`): 20-unit secondary-market
//!      used-equipment batch scorer with UQ aging derating, hood/NEC/gas fit,
//!      and 95%-CVaR payback inside a frozen `.fsim` twin.
//!    - **`T2`** (`evaluate_pre_robot_task_envelope`): 7-DOF articulated
//!      manipulator task envelope harness built directly on
//!      [`fs_mbd::robot_models::kuka_lbr_iiwa7_r800`] +
//!      [`fs_mbd::articulated::forward_kinematics`] +
//!      [`fs_mbd::articulated::inverse_dynamics`].

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use core::f64::consts::PI;
use std::collections::BTreeMap;
use std::ffi::OsString;
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::Read as _;
use std::path::Path;

use fs_airflow::hood_plume::{
    HeskestadPlumeInputs, HoodGeometry, HoodOperatingPoint, evaluate_hood_capture,
};
use fs_airflow::opening::{DoorwaySpec, MoistAirState, solve_gosney_olama_infiltration};
use fs_airflow::wbgt::{WbgtInputs, saturation_vapor_pressure_water_pa, solve_indoor_wbgt};
use fs_blake3::hash_bytes;
use fs_evidence::{Color, validate_color_payload};
use fs_ga::{Se3, So3, Vec3, Wrench};
use fs_math::det;
use fs_mbd::articulated::{BaseState, forward_kinematics, inverse_dynamics};
use fs_mbd::robot_models::kuka_lbr_iiwa7_r800;
use fs_porous::solver1d::STANDARD_ATMOSPHERE_PA;
use fs_porous::{
    AleDeformationSpec, AnisotropicDeformationSpec, AspectRatioBandConfig, AspectRatioDeltaSample,
    FaceFluxMode, ModelFormRefusalThresholds, PorousMaterialSpec, RefusalBandReport,
    extract_aspect_ratio_refusal_bands,
};
use fs_robust::{ColoredObjective, empirical_cvar, robust_optimum};
use fs_scenario::kitchen::{KitchenAssembly, assert_wire_oem_clean, is_valid_generic_archetype_id};

use crate::kitchen_capex_demand::BUILT_IN_NUMBERS;
use crate::{
    CommandOutput, Diagnostic, MAX_PROJECT_BYTES, OutputMode, RESULT_SCHEMA, escape_text, exit,
    push_json_string, refusal,
};

/// Non-waivable foodservice screen disclaimer carried by every KM9.3 output.
pub const DESIGN_SCREEN_DISCLAIMER: &str = "PreOperationalDesignScreen/NoRegulatoryCertification";
/// Explicit quarantine status tag for bounded tail pilots `T1` and `T2`.
pub const HYPOTHESIS_STATUS_TAG: &str = "HYPOTHESIS";
/// Schema identifier for KM9.3 Wave-4 JSON reports.
pub const KM9_3_SCHEMA_ID: &str = "fs.kitchen.wave4_portability.v1";

const R_AIR_J_KG_K: f64 = 287.058;
const R_GAS_J_MOL_K: f64 = 8.314_462_618_153_24;
const G_STD_M_S2: f64 = 9.806_65;
const SEA_LEVEL_PA: f64 = 101_325.0;
const CO2_CRITICAL_TEMP_K: f64 = 304.13;
const CFM_TO_M3_S: f64 = 0.000_471_947_443_2;
const WAVE4_USAGE: &str = "frankensim [--json] kitchen-wave4 <refusal-bands|portability|chef-band|prior-transfer> <input_or_dir> <results folder>";

// ===========================================================================
// 1. [F] Frontier 3D refusal bands (KM1.2 porous slab; KM3.2 cavity not calibrated)
// ===========================================================================

/// Why the microwave-cavity edge carries no number.
pub const CAVITY_NOT_CALIBRATED: &str = "not calibrated: the 3-D cavity sweep in fs-em sorts its trays by an assumed L_edge/D_p of 4.0 instead of finding the edge, and this command does not run it";

/// Edge of the 1-D porous cooking model, read from the 3-D-minus-1-D sweep of this run.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PorousEdge {
    /// Every tested `L / H` from `first_inside` upward stays within the thresholds.
    Bracketed {
        /// Widest tested ratio that exceeds a threshold (`None` if no tested ratio does).
        last_outside: Option<f64>,
        /// Smallest tested ratio from which all wider ones stay inside.
        first_inside: f64,
    },
    /// The widest tested slab still exceeds a threshold, so the sweep holds no edge.
    NotCalibrated,
}

/// Read the edge from a sweep: the smallest tested ratio from which every wider
/// tested ratio stays inside. One narrow ratio that happens to pass is not an edge.
#[must_use]
pub fn porous_edge(samples: &[AspectRatioDeltaSample]) -> PorousEdge {
    let mut sorted: Vec<&AspectRatioDeltaSample> = samples.iter().collect();
    sorted.sort_by(|a, b| a.aspect_ratio_l_over_h.total_cmp(&b.aspect_ratio_l_over_h));
    let last_outside = sorted.iter().rposition(|s| s.escalate_to_3d);
    let first_inside = last_outside.map_or(0, |k| k + 1);
    match sorted.get(first_inside) {
        Some(inside) => PorousEdge::Bracketed {
            last_outside: last_outside.map(|k| sorted[k].aspect_ratio_l_over_h),
            first_inside: inside.aspect_ratio_l_over_h,
        },
        None => PorousEdge::NotCalibrated,
    }
}

/// Where the 1-D porous cooking model stops agreeing with the 3-D one, computed by
/// this run. The microwave-cavity edge is not calibrated ([`CAVITY_NOT_CALIBRATED`]).
#[derive(Debug, Clone, PartialEq)]
pub struct FrontierRefusalArchive {
    /// The 3-D-minus-1-D sweep over slab aspect ratios.
    pub porous_sweep: RefusalBandReport,
    /// Differences above which the 1-D model is refused.
    pub porous_thresholds: ModelFormRefusalThresholds,
    /// Edge read from `porous_sweep`.
    pub porous_edge: PorousEdge,
    /// Canonical JSON representation.
    pub canonical_json: String,
    /// One JSON line per edge.
    pub receipts_jsonl: String,
    /// BLAKE3 hex digest over `canonical_json`.
    pub blake3_hex: String,
}

/// The potato slab of the fs-porous sweep test: rigid, 24 mm thick, all faces in a
/// 205 C convection oven for 240 s.
fn porous_sweep_config() -> Result<AspectRatioBandConfig, String> {
    let mut material =
        PorousMaterialSpec::potato_fry().map_err(|e| format!("potato slab material: {e}"))?;
    material.ale = AleDeformationSpec::rigid();
    let air_oven = FaceFluxMode::Convective {
        h_conv_w_m2_k: 42.0,
        t_ambient_k: 478.15,
        h_mass_m_s: 0.006,
        p_vapor_ambient_pa: 2_000.0,
        p_ambient_pa: STANDARD_ATMOSPHERE_PA,
        surface_oil_film: false,
        oil_transfer_conductance_m_per_pa_s: 0.0,
        luikov_mass_transfer: None,
        q_rad_w_m2: 0.0,
    };
    Ok(AspectRatioBandConfig {
        material,
        anisotropic: AnisotropicDeformationSpec::isotropic_3d(),
        height_m: 0.024,
        aspect_ratios: vec![1.0, 2.0, 3.0, 5.0, 8.0, 10.0],
        nx: 5,
        ny: 5,
        nz: 5,
        duration_s: 240.0,
        dt_s: 12.0,
        initial_temp_k: 293.15,
        z_neg_bc: air_oven,
        z_pos_bc: air_oven,
        side_bc: air_oven,
        thresholds: ModelFormRefusalThresholds::default(),
    })
}

/// Run the 3-D-minus-1-D porous sweep and read the edge from its output.
///
/// # Errors
/// Returns the solver's refusal; no table stands in for a sweep that did not run.
pub fn build_frontier_refusal_archive() -> Result<FrontierRefusalArchive, String> {
    let config = porous_sweep_config()?;
    let sweep = crate::kitchen_appliance::with_cx(9_301, |cx| {
        extract_aspect_ratio_refusal_bands(&config, cx)
    })
    .map_err(|e| format!("3-D porous sweep failed: {e}"))?;
    let edge = porous_edge(&sweep.samples);

    let canonical_json = render_refusal_archive_json(&config, &sweep, edge);
    assert_wire_oem_clean(&canonical_json).map_err(|e| format!("Law V-L16 refusal: {e}"))?;
    let blake3_hex = hash_bytes(canonical_json.as_bytes()).to_hex();
    let receipts_jsonl = render_refusal_receipts_jsonl(edge, &blake3_hex);
    for line in receipts_jsonl.lines() {
        assert_wire_oem_clean(line).map_err(|e| format!("Law V-L16 refusal: {e}"))?;
    }

    Ok(FrontierRefusalArchive {
        porous_sweep: sweep,
        porous_thresholds: config.thresholds,
        porous_edge: edge,
        canonical_json,
        receipts_jsonl,
        blake3_hex,
    })
}

impl PorousEdge {
    /// The edge in words.
    #[must_use]
    pub fn describe(self) -> String {
        match self {
            Self::Bracketed {
                last_outside: Some(outside),
                first_inside,
            } => format!(
                "1-D model within thresholds from L/H {first_inside:.1} up; exceeded at L/H {outside:.1}"
            ),
            Self::Bracketed {
                last_outside: None,
                first_inside,
            } => format!(
                "1-D model within thresholds at every tested ratio; the edge lies below L/H {first_inside:.1}"
            ),
            Self::NotCalibrated => {
                "not calibrated: the widest tested slab still exceeds a threshold".to_string()
            }
        }
    }

    fn json(self) -> String {
        let number = |v: Option<f64>| v.map_or_else(|| "null".to_string(), |x| format!("{x:.3}"));
        let (outside, inside) = match self {
            Self::Bracketed {
                last_outside,
                first_inside,
            } => (last_outside, Some(first_inside)),
            Self::NotCalibrated => (None, None),
        };
        let mut out = String::from("{\"description\":");
        push_json_string(&mut out, &self.describe());
        let _ = write!(
            out,
            ",\"exceeded_at_l_over_h\":{},\"within_from_l_over_h\":{}}}",
            number(outside),
            number(inside)
        );
        out
    }
}

fn render_refusal_archive_json(
    config: &AspectRatioBandConfig,
    sweep: &RefusalBandReport,
    edge: PorousEdge,
) -> String {
    let mut out = format!(
        "{{\"authority\":\"{DESIGN_SCREEN_DISCLAIMER}\",\"cavity_edge\":\"{CAVITY_NOT_CALIBRATED}\",\"color\":\"Estimated\",\"porous_edge\":{},\"porous_samples\":[",
        edge.json()
    );
    for (idx, s) in sweep.samples.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"aspect_ratio_l_over_h\":{:.3},\"delta_e_browning\":{:.3},\"delta_t_core_k\":{:.3},\"delta_t_corner_k\":{:.3},\"delta_yield_ppm\":{:.1},\"escalate_to_3d\":{}}}",
            s.aspect_ratio_l_over_h,
            s.delta_e_browning,
            s.delta_t_core_k,
            s.delta_t_corner_k,
            s.delta_yield_ppm,
            s.escalate_to_3d
        );
    }
    let t = config.thresholds;
    let _ = write!(
        out,
        "],\"porous_sweep\":{{\"cells_per_3d_run\":{},\"computed_by\":\"fs_porous::extract_aspect_ratio_refusal_bands in this run\",\"duration_s\":{:.1},\"max_conservation_defect\":{:.3e},\"mesh_convergence\":\"not checked\",\"slab\":\"24 mm rigid potato, all faces in a 205 C convection oven\",\"steps_per_case\":{}}},\"porous_thresholds\":{{\"max_abs_delta_e_browning\":{:.3},\"max_abs_delta_t_core_k\":{:.3},\"max_abs_delta_t_corner_k\":{:.3},\"max_abs_delta_yield_ppm\":{:.1}}},\"schema\":\"frankensim-frontier-3d-refusal-sweep-v1\"}}",
        sweep.cells_per_3d_run,
        config.duration_s,
        sweep.max_conservation_defect,
        sweep.steps_per_case,
        t.max_abs_delta_e_browning,
        t.max_abs_delta_t_core_k,
        t.max_abs_delta_t_corner_k,
        t.max_abs_delta_yield_ppm
    );
    out
}

fn render_refusal_receipts_jsonl(edge: PorousEdge, archive_blake3: &str) -> String {
    format!(
        "{{\"archive_blake3\":\"{archive_blake3}\",\"authority\":\"{DESIGN_SCREEN_DISCLAIMER}\",\"color\":\"Estimated\",\"edge\":{},\"family\":\"frontier-3d-refusal-km1-2-porous\",\"schema\":\"frankensim-frontier-3d-refusal-sweep-v1\"}}\n{{\"archive_blake3\":\"{archive_blake3}\",\"authority\":\"{DESIGN_SCREEN_DISCLAIMER}\",\"color\":\"Estimated\",\"edge\":\"{CAVITY_NOT_CALIBRATED}\",\"family\":\"frontier-3d-refusal-km3-2-cavity-maxwell\",\"schema\":\"frankensim-frontier-3d-refusal-sweep-v1\"}}\n",
        edge.json()
    )
}

// ===========================================================================
// 2. Multi-Site Elevation & Climate Portability (Zero Hardcoded Cities)
// ===========================================================================

/// Emergent site-portability physics observables computed strictly from one
/// [`KitchenAssembly`]'s ambient pressure, temperature, humidity, and equipment.
#[derive(Debug, Clone, PartialEq)]
pub struct SitePortabilityReport {
    /// Originating assembly identifier.
    pub assembly_id: String,
    /// Site elevation above sea level [m].
    pub elevation_m: f64,
    /// Site barometric pressure [Pa].
    pub barometric_pressure_pa: f64,
    /// Ambient outdoor dry-bulb temperature [K].
    pub t_amb_k: f64,
    /// Ambient outdoor relative humidity fraction.
    pub rh_amb: f64,
    /// Water normal boiling temperature at local `P_atm` [C].
    pub boiling_point_c: f64,
    /// Ambient dry-air density `P_atm / (R_air * T_amb)` [kg/m^3].
    pub air_density_kg_m3: f64,
    /// Relative turbulent convective oven HTC factor `(rho / rho_sl)^0.8`.
    pub convective_htc_ratio: f64,
    /// Emergent Arrhenius simmering/braising dwell multiplier relative to sea level.
    pub braise_time_multiplier: f64,
    /// Emergent dough oven-spring volume expansion multiplier relative to sea level.
    pub oven_spring_expansion_ratio: f64,
    /// Type I exhaust hood capture efficiency evaluated via `fs-airflow::hood_plume`.
    pub hood_capture_efficiency: f64,
    /// Walk-in cooler doorway infiltration load [W] via `fs-airflow::opening`.
    pub walkin_door_infiltration_w: f64,
    /// HFC walk-in refrigeration cycle COP at site ambient condensing temperature.
    pub walkin_cop_hfc: f64,
    /// R-744 (CO2) refrigeration cycle COP (with supercritical penalty `> 30.98 C`).
    pub walkin_cop_r744: f64,
    /// True when ambient exceeds CO2 critical temperature (`304.13 K = 30.98 C`).
    pub r744_supercritical_gas_cooler: bool,
    /// R-744 optimal high-side gas-cooler pressure [bar].
    pub r744_gas_cooler_pressure_bar: f64,
    /// Air-cooled ice-machine harvest loss percentage relative to AHRI 810 rating [%].
    pub ice_machine_harvest_loss_pct: f64,
    /// Realized air-cooled ice harvest rate [kg/day].
    pub ice_machine_harvest_kg_day: f64,
    /// Indoor kitchen Wet-Bulb Globe Temperature [C] via `fs-airflow::wbgt`.
    pub kitchen_wbgt_c: f64,
}

/// Invert Buck saturation vapor pressure via safeguarded bisection to obtain
/// exact local water boiling temperature `T_boil(P_atm)` [K].
pub fn water_boiling_point_k(barometric_pressure_pa: f64) -> Result<f64, String> {
    if !(barometric_pressure_pa.is_finite()
        && (30_000.0..=115_000.0).contains(&barometric_pressure_pa))
    {
        return Err(format!(
            "barometric pressure {barometric_pressure_pa} Pa outside valid [30k, 115k] Pa range"
        ));
    }
    let mut lo = 330.0_f64;
    let mut hi = 390.0_f64;
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        let psat = saturation_vapor_pressure_water_pa(mid)
            .map_err(|e| format!("saturation vapor pressure failed: {e}"))?;
        if psat < barometric_pressure_pa {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok(0.5 * (lo + hi))
}

/// Evaluate emergent multi-site portability physics strictly from `assembly`'s
/// ambient parameters and installed equipment cards (zero hardcoded site names).
pub fn evaluate_site_portability(
    assembly: &KitchenAssembly,
) -> Result<SitePortabilityReport, String> {
    assembly
        .validate()
        .map_err(|diags| format!("invalid KitchenAssembly: {} diagnostics", diags.len()))?;
    let amb = &assembly.ambient;
    let p_atm = amb.barometric_pressure_pa;
    let t_amb = amb.t_amb_k;
    let rh_amb = amb.rh_amb;

    let t_boil_k = water_boiling_point_k(p_atm)?;
    let t_boil_sl_k = water_boiling_point_k(SEA_LEVEL_PA)?;
    let rho_air = p_atm / (R_AIR_J_KG_K * t_amb);
    let rho_sl = SEA_LEVEL_PA / (R_AIR_J_KG_K * 295.372);
    let conv_htc_ratio = det::exp(0.8 * det::ln(rho_air / rho_sl));

    // Arrhenius collagen hydrolysis dwell multiplier (Ea = 120 kJ/mol) at simmering T.
    let t_simmer = t_boil_k - 1.5;
    let t_simmer_sl = t_boil_sl_k - 1.5;
    let braise_mult = det::exp((120_000.0 / R_GAS_J_MOL_K) * (1.0 / t_simmer - 1.0 / t_simmer_sl));
    let oven_spring_ratio = (SEA_LEVEL_PA / p_atm) * det::exp(0.015 * (t_boil_sl_k - t_boil_k));

    let hood_capture = evaluate_assembly_hood(assembly, t_amb, p_atm)?;
    let walkin_infil_w = evaluate_assembly_walkin_infiltration(assembly, t_amb, rh_amb, p_atm)?;
    let (cop_hfc, cop_r744, r744_tc, p_gc_bar) = evaluate_refrigeration_cops(t_amb);
    let (ice_loss_pct, ice_harvest_kg_day) = evaluate_ice_machine_derating(assembly, t_amb);
    let kitchen_wbgt_c = evaluate_kitchen_wbgt_c(t_amb, rh_amb, p_atm, rho_air)?;

    Ok(SitePortabilityReport {
        assembly_id: assembly.assembly_id.clone(),
        elevation_m: amb.elevation_m,
        barometric_pressure_pa: p_atm,
        t_amb_k: t_amb,
        rh_amb,
        boiling_point_c: t_boil_k - 273.15,
        air_density_kg_m3: rho_air,
        convective_htc_ratio: conv_htc_ratio,
        braise_time_multiplier: braise_mult,
        oven_spring_expansion_ratio: oven_spring_ratio,
        hood_capture_efficiency: hood_capture,
        walkin_door_infiltration_w: walkin_infil_w,
        walkin_cop_hfc: cop_hfc,
        walkin_cop_r744: cop_r744,
        r744_supercritical_gas_cooler: r744_tc,
        r744_gas_cooler_pressure_bar: p_gc_bar,
        ice_machine_harvest_loss_pct: ice_loss_pct,
        ice_machine_harvest_kg_day: ice_harvest_kg_day,
        kitchen_wbgt_c,
    })
}

fn evaluate_assembly_hood(
    assembly: &KitchenAssembly,
    t_amb_k: f64,
    p_atm_pa: f64,
) -> Result<f64, String> {
    let Some(hood) = assembly.hoods.first() else {
        return Ok(1.0);
    };
    let exhaust_m3_s = hood.exhaust_cfm * CFM_TO_M3_S;
    let mua_m3_s = exhaust_m3_s * hood.makeup_air_fraction;
    let plume = HeskestadPlumeInputs::cooking_surface(4_200.0, 1_800.0, 0.75, 1.2, t_amb_k)
        .with_barometric_pressure_pa(p_atm_pa);
    let geom = HoodGeometry::standard_type_i(
        (hood.canopy_height_mm / 1000.0 - 0.90).max(0.8),
        ((hood.x_max_mm - hood.x_min_mm) / 1000.0).max(0.9),
        ((hood.y_max_mm - hood.y_min_mm) / 1000.0).max(0.9),
        0.15,
        0.5,
    );
    let op = HoodOperatingPoint {
        exhaust_volume_flow_m3_s: exhaust_m3_s,
        mua_volume_flow_m3_s: mua_m3_s,
        crossdraft_velocity_m_s: 0.15,
        envelope_leakage_area_m2: Some(0.18),
    };
    let sol = evaluate_hood_capture(plume, geom, op)
        .map_err(|e| format!("hood plume evaluation failed: {e}"))?;
    Ok(sol.capture_efficiency)
}

fn evaluate_assembly_walkin_infiltration(
    assembly: &KitchenAssembly,
    t_amb_k: f64,
    rh_amb: f64,
    p_atm_pa: f64,
) -> Result<f64, String> {
    let Some(wi) = assembly.walk_ins.first() else {
        return Ok(0.0);
    };
    let door_h = 1.981;
    let door_w = (wi.door_area_m2 / door_h).max(0.6);
    let doorway = DoorwaySpec::gosney_olama(door_w, door_h).with_barometric_pressure_pa(p_atm_pa);
    let ambient = MoistAirState::new(t_amb_k, rh_amb);
    let enclosure = MoistAirState::new(wi.setpoint_k, 0.85);
    let sol = solve_gosney_olama_infiltration(doorway, ambient, enclosure)
        .map_err(|e| format!("walk-in infiltration failed: {e}"))?;
    Ok(sol.total_infiltration_power_w)
}

fn evaluate_refrigeration_cops(t_amb_k: f64) -> (f64, f64, bool, f64) {
    let t_evap_k = 266.15;
    let t_cond_k = t_amb_k + 10.0;
    let cop_hfc = 0.42 * t_evap_k / (t_cond_k - t_evap_k).max(5.0);
    let transcritical = t_amb_k > CO2_CRITICAL_TEMP_K;
    if transcritical {
        let t_gc_out_c = (t_amb_k - 273.15) + 3.0;
        let p_gc_bar = 2.7 * t_gc_out_c - 6.1;
        let cop_r744 = cop_hfc * (0.68 / (1.0 + 0.018 * (t_amb_k - CO2_CRITICAL_TEMP_K)));
        (cop_hfc, cop_r744, true, p_gc_bar)
    } else {
        (cop_hfc, cop_hfc * 0.94, false, 72.0)
    }
}

fn evaluate_ice_machine_derating(assembly: &KitchenAssembly, t_amb_k: f64) -> (f64, f64) {
    let rated_kg_day = assembly
        .fixtures
        .iter()
        .find_map(|f| f.si_parameters.get("rated_harvest_kg_day").copied())
        .unwrap_or(226.8);
    let t_evap_ice = 258.15;
    let cop_rated = 0.42 * t_evap_ice / ((294.26 + 10.0) - t_evap_ice);
    let h_rated = 4_184.0 * (283.15 - 273.15) + 333_500.0 + 2_100.0 * 5.0;
    let t_water_k = (283.15 + 0.55 * (t_amb_k - 294.26)).clamp(280.15, 308.15);
    let cop_site = 0.42 * t_evap_ice / ((t_amb_k + 10.0) - t_evap_ice).max(5.0);
    let h_site = 4_184.0 * (t_water_k - 273.15) + 333_500.0 + 2_100.0 * 5.0;
    let ratio = ((cop_site / cop_rated) * (h_rated / h_site)).clamp(0.10, 1.25);
    let loss_pct = (1.0 - ratio) * 100.0;
    (loss_pct, rated_kg_day * ratio)
}

fn evaluate_kitchen_wbgt_c(
    t_amb_k: f64,
    rh_amb: f64,
    p_atm_pa: f64,
    rho_air: f64,
) -> Result<f64, String> {
    let t_kit_k = 297.15 + 0.55 * (t_amb_k - 295.372).max(0.0);
    // Station MRT solved via fs-conduction's 3-surface EnclosureRadiosityComponent::gray using
    // the cookline's 1.8 kW radiant heat load over the 0.75 m x 1.2 m cooking surface declared in
    // `evaluate_assembly_hood`.
    let t_mrt_k = crate::kitchen_appliance::with_cx(514, |cx| {
        crate::kitchen_appliance::station_mrt_from_radiosity_k(
            t_kit_k,
            1_800.0,
            0.75 * 1.2,
            0.04,
            0.85,
            50.0,
            0.90,
            cx,
        )
    })?;
    let e_out = rh_amb
        * saturation_vapor_pressure_water_pa(t_amb_k)
            .map_err(|e| format!("outdoor psat failed: {e}"))?;
    let w_out = 0.621_98 * e_out / (p_atm_pa - e_out).max(1_000.0);
    let m_dot_vent = (rho_air * 0.75).max(0.2);
    let w_kit = w_out + 0.0045 / m_dot_vent;
    let e_kit = w_kit * p_atm_pa / (0.621_98 + w_kit);
    let psat_kit = saturation_vapor_pressure_water_pa(t_kit_k)
        .map_err(|e| format!("indoor psat failed: {e}"))?;
    let rh_kit = (e_kit / psat_kit).clamp(0.10, 0.85);
    let inputs =
        WbgtInputs::new(t_kit_k, rh_kit, t_mrt_k, 0.35).with_barometric_pressure_pa(p_atm_pa);
    let sol = solve_indoor_wbgt(inputs).map_err(|e| format!("indoor WBGT failed: {e}"))?;
    Ok(sol.wbgt_indoor_k - 273.15)
}

/// Evaluate a slice of canonical `.fsim.json` site assemblies through the same
/// portability engine and emit OEM-clean canonical JSON.
pub fn run_portability_sweep(
    assemblies: &[KitchenAssembly],
) -> Result<(Vec<SitePortabilityReport>, String), String> {
    if assemblies.is_empty() {
        return Err("portability sweep requires at least one KitchenAssembly".to_string());
    }
    let mut reports = Vec::with_capacity(assemblies.len());
    for asm in assemblies {
        reports.push(evaluate_site_portability(asm)?);
    }
    let json = render_portability_sweep_json(&reports);
    assert_wire_oem_clean(&json).map_err(|e| format!("Law V-L16 refusal: {e}"))?;
    Ok((reports, json))
}

fn render_portability_sweep_json(reports: &[SitePortabilityReport]) -> String {
    let mut out = String::from("{\"authority\":\"");
    out.push_str(DESIGN_SCREEN_DISCLAIMER);
    out.push_str("\",\"schema\":\"");
    out.push_str(KM9_3_SCHEMA_ID);
    out.push_str("\",\"sites\":[");
    for (idx, r) in reports.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str("{\"air_density_kg_m3\":");
        let _ = write!(out, "{:.4},\"assembly_id\":", r.air_density_kg_m3);
        push_json_string(&mut out, &r.assembly_id);
        let _ = write!(
            out,
            ",\"barometric_pressure_pa\":{:.2},\"boiling_point_c\":{:.3},\"braise_time_multiplier\":{:.4},\"convective_htc_ratio\":{:.4},\"elevation_m\":{:.3},\"hood_capture_efficiency\":{:.4},\"ice_machine_harvest_kg_day\":{:.2},\"ice_machine_harvest_loss_pct\":{:.2},\"kitchen_wbgt_c\":{:.2},\"oven_spring_expansion_ratio\":{:.4},\"r744_gas_cooler_pressure_bar\":{:.2},\"r744_supercritical_gas_cooler\":{},\"walkin_cop_hfc\":{:.3},\"walkin_cop_r744\":{:.3},\"walkin_door_infiltration_w\":{:.2}}}",
            r.barometric_pressure_pa,
            r.boiling_point_c,
            r.braise_time_multiplier,
            r.convective_htc_ratio,
            r.elevation_m,
            r.hood_capture_efficiency,
            r.ice_machine_harvest_kg_day,
            r.ice_machine_harvest_loss_pct,
            r.kitchen_wbgt_c,
            r.oven_spring_expansion_ratio,
            r.r744_gas_cooler_pressure_bar,
            r.r744_supercritical_gas_cooler,
            r.walkin_cop_hfc,
            r.walkin_cop_r744,
            r.walkin_door_infiltration_w
        );
    }
    out.push_str("]}");
    out
}

// ===========================================================================
// 3. Chef Tolerance Band Synthesizer (fs-robust Colored CVaR)
// ===========================================================================

/// Line-execution perturbation envelope and food-safety/quality specification
/// for synthesizing a CVaR-robust chef recipe window.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChefToleranceSpec {
    /// Symmetric oven temperature droop amplitude [F] (default `15.0 F`).
    pub oven_droop_f: f64,
    /// Symmetric pull-time execution jitter [min] (default `2.0 min`).
    pub pull_jitter_min: f64,
    /// Symmetric batch weight/size variance fraction (default `0.10` = `+-10%`).
    pub batch_weight_variance_frac: f64,
    /// Required minimum USDA lethality `P_{70 C}^{6.5 C}` [s] (default `14.0 s`, 7-log poultry).
    pub min_usda_lethality_s: f64,
    /// Minimum acceptable surface Maillard browning `Delta E` (default `16.0`).
    pub min_maillard_delta_e: f64,
    /// Maximum acceptable surface Maillard browning `Delta E` before scorching (default `44.0`).
    pub max_maillard_delta_e: f64,
    /// Minimum acceptable cook yield fraction (default `0.78`).
    pub min_cook_yield: f64,
    /// Required minimum robust compliance fraction (default `0.95`).
    pub required_compliance: f64,
    /// CVaR confidence level `alpha` in `(0, 1)` (default `0.95`).
    pub cvar_alpha: f64,
}

impl Default for ChefToleranceSpec {
    fn default() -> Self {
        Self {
            oven_droop_f: 15.0,
            pull_jitter_min: 2.0,
            batch_weight_variance_frac: 0.10,
            min_usda_lethality_s: 14.0,
            min_maillard_delta_e: 16.0,
            max_maillard_delta_e: 44.0,
            min_cook_yield: 0.78,
            required_compliance: 0.95,
            cvar_alpha: 0.95,
        }
    }
}

/// Widest operating rectangle `[T_set_min, T_set_max] x [t_pull_min, t_pull_max]` the lumped
/// cooking model accepts, and the best setting inside it.
#[derive(Debug, Clone, PartialEq)]
pub struct ChefToleranceBandReport {
    /// Oven setpoint of the lowest-CVaR setting inside the band [C].
    pub optimal_t_set_c: f64,
    /// Pull time of the lowest-CVaR setting inside the band [min].
    pub optimal_t_pull_min: f64,
    /// Oven setpoint of the lowest-CVaR setting on the whole grid, in the band or not [C].
    pub grid_optimal_t_set_c: f64,
    /// Pull time of the lowest-CVaR setting on the whole grid, in the band or not [min].
    pub grid_optimal_t_pull_min: f64,
    /// Perturbed cooks at that setting that meet every limit, of the cooks modelled there.
    pub grid_optimal_cooks_ok: [usize; 2],
    /// Optimal 95%-CVaR compliance-deficit loss from `fs_robust::robust_optimum`.
    pub optimal_cvar_loss: f64,
    /// Nominal mean loss of the best setting inside the band.
    pub optimal_nominal_loss: f64,
    /// Lowest setpoint of the band, `T_set_min` [C].
    pub t_set_min_c: f64,
    /// Highest setpoint of the band, `T_set_max` [C].
    pub t_set_max_c: f64,
    /// Shortest pull time of the band, `t_pull_min` [min].
    pub t_pull_min_min: f64,
    /// Longest pull time of the band, `t_pull_max` [min].
    pub t_pull_max_min: f64,
    /// Number of grid points inside the band; all of them meet the required compliance.
    pub feasible_cell_count: usize,
    /// Share of 200 further perturbation draws the model accepts at the best setting.
    pub fresh_draw_compliance_at_optimum: f64,
    /// Lowest such share across the four corners of the rectangle.
    pub fresh_draw_min_corner_compliance: f64,
    /// Validated epistemic headline color from `fs_robust`.
    pub headline_color: Color,
}

#[derive(Debug, Clone, Copy)]
struct PerturbationDraw {
    delta_t_c: f64,
    delta_t_min: f64,
    delta_mass_rel: f64,
}

fn halton_value(mut index: usize, base: usize) -> f64 {
    let mut f = 1.0_f64;
    let mut r = 0.0_f64;
    let bf = base as f64;
    while index > 0 {
        f /= bf;
        r += f * ((index % base) as f64);
        index /= base;
    }
    r
}

fn draw_line_perturbation(index: usize, spec: &ChefToleranceSpec) -> PerturbationDraw {
    let dt_c_amp = spec.oven_droop_f * 5.0 / 9.0;
    let u1 = 2.0 * halton_value(index + 1, 2) - 1.0;
    let u2 = 2.0 * halton_value(index + 1, 3) - 1.0;
    let u3 = 2.0 * halton_value(index + 1, 5) - 1.0;
    PerturbationDraw {
        delta_t_c: u1 * dt_c_amp,
        delta_t_min: u2 * spec.pull_jitter_min,
        delta_mass_rel: u3 * spec.batch_weight_variance_frac,
    }
}

fn evaluate_perturbed_cook_trial(
    t_set_c: f64,
    t_pull_min: f64,
    pert: PerturbationDraw,
    spec: &ChefToleranceSpec,
) -> (bool, f64) {
    let t_oven = t_set_c + pert.delta_t_c;
    let t_pull_s = ((t_pull_min + pert.delta_t_min) * 60.0).max(60.0);
    let l_eff = 0.010 * det::exp((1.0 / 3.0) * det::ln((1.0 + pert.delta_mass_rel).max(0.2)));
    let rho_cp = 1_060.0 * 3_550.0;
    let k_meat = 0.52;
    let h_conv = 68.0;
    let bi = h_conv * l_eff / k_meat;
    let lam1_sq = bi / (1.0 + bi / (PI * PI / 4.0));
    let tau_core = (rho_cp * l_eff * l_eff) / (k_meat * lam1_sq);
    let tau_surf = 0.22 * tau_core;

    let mut t_core = 6.0_f64;
    let mut t_surf = 6.0_f64;
    let mut p_lethality = 0.0_f64;
    let mut maillard_de = 0.0_f64;
    let mut moisture_loss = 0.0_f64;
    let dt = t_pull_s / 60.0;
    let ln10 = det::ln(10.0);

    for _ in 0..60 {
        let t_surf_eq = t_oven - 0.16 * (t_oven - 100.0).max(0.0);
        t_surf += (t_surf_eq - t_surf) * (1.0 - det::exp(-dt / tau_surf));
        t_core += (t_surf.min(115.0) - t_core) * (1.0 - det::exp(-dt / tau_core));
        if t_core > 54.0 {
            p_lethality += dt * det::exp(ln10 * (t_core - 70.0) / 6.5);
        }
        if t_surf > 108.0 {
            let rate = 0.030 * det::exp(-4_200.0 * (1.0 / (t_surf + 273.15) - 1.0 / 433.15));
            maillard_de += rate * dt;
        }
        if t_core > 56.0 {
            moisture_loss += 3.2e-4 * (t_core - 56.0) * dt / 60.0;
        }
        moisture_loss += 6.5e-5 * (t_surf - 80.0).max(0.0) * dt / 60.0;
    }

    // 3-minute carryover rest on staging rack.
    let dt_rest = 18.0;
    for _ in 0..10 {
        t_surf += (24.0 - t_surf) * (1.0 - det::exp(-dt_rest / 140.0));
        t_core += (t_surf - t_core) * (1.0 - det::exp(-dt_rest / (1.8 * tau_core)));
        if t_core > 54.0 {
            p_lethality += dt_rest * det::exp(ln10 * (t_core - 70.0) / 6.5);
        }
    }

    let cook_yield = (1.0 - moisture_loss).max(0.4);
    let ok_usda = p_lethality >= spec.min_usda_lethality_s;
    let ok_maillard =
        (spec.min_maillard_delta_e..=spec.max_maillard_delta_e).contains(&maillard_de);
    let ok_yield = cook_yield >= spec.min_cook_yield;

    let mut loss = 0.0_f64;
    if !ok_usda {
        loss += 25.0 * (spec.min_usda_lethality_s - p_lethality) / spec.min_usda_lethality_s + 5.0;
    }
    if maillard_de < spec.min_maillard_delta_e {
        loss += 8.0 * (spec.min_maillard_delta_e - maillard_de) / spec.min_maillard_delta_e + 2.0;
    } else if maillard_de > spec.max_maillard_delta_e {
        loss += 8.0 * (maillard_de - spec.max_maillard_delta_e) / spec.max_maillard_delta_e + 2.0;
    }
    if !ok_yield {
        loss += 20.0 * (spec.min_cook_yield - cook_yield) / (1.0 - spec.min_cook_yield) + 3.0;
    }
    let mid_de = 0.5 * (spec.min_maillard_delta_e + spec.max_maillard_delta_e);
    loss += 0.15 * (maillard_de - mid_de).abs() / mid_de + 0.5 * (0.88 - cook_yield).max(0.0);
    (ok_usda && ok_maillard && ok_yield, loss)
}

/// Find the widest band of oven setpoint and pull time that tolerates the line
/// perturbations of `spec`, and the lowest-CVaR setting inside it, using [`fs_robust`]
/// colored objectives over common-random-numbers draws.
///
/// # Errors
/// Refuses an invalid `cvar_alpha`, and says so when no setting tolerates the
/// perturbations.
pub fn synthesize_chef_tolerance_band(
    spec: &ChefToleranceSpec,
) -> Result<ChefToleranceBandReport, String> {
    if !(spec.cvar_alpha > 0.0 && spec.cvar_alpha < 1.0) {
        return Err("cvar_alpha must lie strictly in (0, 1)".to_string());
    }
    let color = Color::Estimated {
        estimator: "km9.3-cvar-chef-tolerance-qmc-v1".to_string(),
        dispersion: 0.05,
    };
    validate_color_payload(&color).map_err(|e| format!("invalid color payload: {e:?}"))?;

    let temps: [f64; 9] = [
        180.0, 185.0, 190.0, 195.0, 200.0, 205.0, 210.0, 215.0, 220.0,
    ];
    let times: [f64; 11] = [
        11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0, 21.0,
    ];
    let train_draws: Vec<PerturbationDraw> =
        (0..64).map(|i| draw_line_perturbation(i, spec)).collect();

    let mut grid_ok = [[false; 11]; 9];
    let mut objectives = Vec::with_capacity(temps.len() * times.len());
    let mut coords = Vec::with_capacity(temps.len() * times.len());
    let mut cooks_ok = Vec::with_capacity(temps.len() * times.len());

    for (i, &tc) in temps.iter().enumerate() {
        for (j, &tm) in times.iter().enumerate() {
            let mut losses = Vec::with_capacity(train_draws.len());
            let mut passes = 0usize;
            for &draw in &train_draws {
                let (ok, loss) = evaluate_perturbed_cook_trial(tc, tm, draw, spec);
                losses.push(loss);
                if ok {
                    passes += 1;
                }
            }
            let rate = (passes as f64) / (train_draws.len() as f64);
            grid_ok[i][j] = rate >= spec.required_compliance;
            objectives.push(ColoredObjective::new(
                format!("T{tc:.0}C_t{tm:.0}m"),
                losses,
                vec![color.clone()],
            ));
            coords.push((tc, tm));
            cooks_ok.push(passes);
        }
    }

    let (area, i0, i1, j0, j1) = largest_feasible_rectangle(&grid_ok);
    if area == 0 {
        return Err(format!(
            "no tolerance band: at none of the {} settings from {:.0} to {:.0} C and {:.0} to {:.0} min do at least {:.0} % of the perturbed cooks meet every limit",
            coords.len(),
            temps[0],
            temps[temps.len() - 1],
            times[0],
            times[times.len() - 1],
            100.0 * spec.required_compliance
        ));
    }

    // The recommended setting is the lowest-CVaR setting inside the band. The lowest-CVaR
    // setting of the whole grid can lie outside it, so that one is reported separately.
    let in_band: Vec<ColoredObjective> = objectives
        .iter()
        .enumerate()
        .filter(|(k, _)| {
            (i0..=i1).contains(&(k / times.len())) && (j0..=j1).contains(&(k % times.len()))
        })
        .map(|(_, objective)| objective.clone())
        .collect();
    let setting_of = |design: &str| {
        objectives
            .iter()
            .position(|o| o.design == design)
            .ok_or_else(|| "CVaR winner design lookup failed".to_string())
    };
    let report = robust_optimum(&in_band, spec.cvar_alpha)
        .map_err(|e| format!("fs_robust::robust_optimum failed: {e:?}"))?;
    let (opt_t, opt_time) = coords[setting_of(&report.design)?];
    let grid_report = robust_optimum(&objectives, spec.cvar_alpha)
        .map_err(|e| format!("fs_robust::robust_optimum failed: {e:?}"))?;
    let grid_best = setting_of(&grid_report.design)?;
    let (grid_opt_t, grid_opt_time) = coords[grid_best];

    let fresh_draws: Vec<PerturbationDraw> = (0..200)
        .map(|k| draw_line_perturbation(1_000 + k, spec))
        .collect();
    let fresh_at_optimum = measure_compliance_rate(opt_t, opt_time, &fresh_draws, spec);
    let mut min_corner = 1.0_f64;
    for &ci in &[i0, i1] {
        for &cj in &[j0, j1] {
            let rate = measure_compliance_rate(temps[ci], times[cj], &fresh_draws, spec);
            min_corner = min_corner.min(rate);
        }
    }

    Ok(ChefToleranceBandReport {
        optimal_t_set_c: opt_t,
        optimal_t_pull_min: opt_time,
        grid_optimal_t_set_c: grid_opt_t,
        grid_optimal_t_pull_min: grid_opt_time,
        grid_optimal_cooks_ok: [cooks_ok[grid_best], train_draws.len()],
        optimal_cvar_loss: report.robust_value,
        optimal_nominal_loss: report.nominal_value,
        t_set_min_c: temps[i0],
        t_set_max_c: temps[i1],
        t_pull_min_min: times[j0],
        t_pull_max_min: times[j1],
        feasible_cell_count: area,
        fresh_draw_compliance_at_optimum: fresh_at_optimum,
        fresh_draw_min_corner_compliance: min_corner,
        headline_color: report.headline_color,
    })
}

fn measure_compliance_rate(
    t_set_c: f64,
    t_pull_min: f64,
    draws: &[PerturbationDraw],
    spec: &ChefToleranceSpec,
) -> f64 {
    let passes = draws
        .iter()
        .filter(|&&d| evaluate_perturbed_cook_trial(t_set_c, t_pull_min, d, spec).0)
        .count();
    (passes as f64) / (draws.len() as f64)
}

fn largest_feasible_rectangle(grid: &[[bool; 11]; 9]) -> (usize, usize, usize, usize, usize) {
    let mut best = (0usize, 0usize, 0usize, 0usize, 0usize);
    for i0 in 0..9 {
        for i1 in i0..9 {
            for j0 in 0..11 {
                for j1 in j0..11 {
                    let all_ok = (i0..=i1).all(|r| (j0..=j1).all(|c| grid[r][c]));
                    if all_ok {
                        let area = (i1 - i0 + 1) * (j1 - j0 + 1);
                        if area > best.0 {
                            best = (area, i0, i1, j0, j1);
                        }
                    }
                }
            }
        }
    }
    best
}

// ===========================================================================
// 4. Cross-Site Redacted Prior Transfer (Law V-L2 / V-L14 / V-L16 Clean)
// ===========================================================================

/// Number of latent dimensionless physical calibration parameters per archetype
/// (`[h_conv_scale, burner_eff_scale, standby_ua_scale, thermal_mass_scale]`).
pub const PRIOR_PARAM_DIM: usize = 4;

/// Vendor-neutral, PII-free archetype parameter prior exported from Store #1.
#[derive(Debug, Clone, PartialEq)]
pub struct ArchetypePriorRecord {
    /// Generic vendor-neutral equipment archetype (`^(NSF|ARCH)-[A-Z0-9-]+$`).
    pub archetype_id: String,
    /// Redacted parameter mean vector.
    pub mean: [f64; PRIOR_PARAM_DIM],
    /// Inflated symmetric transfer covariance matrix (row-major `4x4`).
    pub covariance: [f64; PRIOR_PARAM_DIM * PRIOR_PARAM_DIM],
    /// Variance inflation multiplier applied before cross-site export (`>= 1.5`).
    pub inflation_kappa: f64,
    /// Number of anonymized source-site calibration days summarized.
    pub source_days_count: usize,
}

/// Redacted cross-site prior pack with BLAKE3 integrity digest and Law V-L16 gate.
#[derive(Debug, Clone, PartialEq)]
pub struct CrossSitePriorPack {
    /// Schema tag.
    pub schema: String,
    /// Redacted per-archetype physical priors.
    pub priors: Vec<ArchetypePriorRecord>,
    /// Canonical OEM-clean, PII-free JSON payload.
    pub canonical_json: String,
    /// BLAKE3 digest of `canonical_json`.
    pub blake3_hex: String,
}

/// How fast a second site learns with and without the first site's prior.
#[derive(Debug, Clone, PartialEq)]
pub struct CrossSiteTransferReport {
    /// Exported redacted prior pack from site A.
    pub prior_pack: CrossSitePriorPack,
    /// MAE on site B's later batches after each day, starting without a prior.
    pub cold_start_daily_mae: Vec<f64>,
    /// MAE on site B's later batches after each day, starting from `prior_pack`.
    pub warm_start_daily_mae: Vec<f64>,
    /// Mean of `cold_start_daily_mae`.
    pub cold_start_mean_mae: f64,
    /// Mean of `warm_start_daily_mae`.
    pub warm_start_mean_mae: f64,
    /// Percentage reduction `(cold - warm) / cold * 100`; negative if the prior hurts.
    pub mae_reduction_pct: f64,
}

/// Validate and serialize an anonymized cross-site prior pack, refusing any
/// non-generic archetype ID, OEM brand string, or PII-like marker.
pub fn build_redacted_prior_pack(
    priors: Vec<ArchetypePriorRecord>,
) -> Result<CrossSitePriorPack, String> {
    if priors.is_empty() {
        return Err("CrossSitePriorPack requires at least one archetype prior".to_string());
    }
    for rec in &priors {
        if !is_valid_generic_archetype_id(&rec.archetype_id) {
            return Err(format!(
                "Law V-L16 refusal: archetype_id {:?} does not match ^(NSF|ARCH)-[A-Z0-9-]+$",
                rec.archetype_id
            ));
        }
        if !(rec.inflation_kappa.is_finite() && rec.inflation_kappa >= 1.25) {
            return Err("cross-site prior inflation_kappa must be finite and >= 1.25".to_string());
        }
        if rec.mean.iter().any(|v| !v.is_finite()) || rec.covariance.iter().any(|v| !v.is_finite())
        {
            return Err("prior parameters must be finite".to_string());
        }
    }
    let json = render_prior_pack_json(&priors);
    assert_wire_oem_clean(&json).map_err(|e| format!("Law V-L16 refusal: {e}"))?;
    let lower = json.to_ascii_lowercase();
    for pii_marker in [
        "@",
        "street",
        "phone",
        "store_name",
        "customer_id",
        "serial",
    ] {
        if lower.contains(pii_marker) {
            return Err(format!(
                "Law V-L14 PII refusal: marker {pii_marker:?} detected in redacted prior pack"
            ));
        }
    }
    let blake3_hex = hash_bytes(json.as_bytes()).to_hex();
    Ok(CrossSitePriorPack {
        schema: "fs.kitchen.redacted_prior_pack.v1".to_string(),
        priors,
        canonical_json: json,
        blake3_hex,
    })
}

fn render_prior_pack_json(priors: &[ArchetypePriorRecord]) -> String {
    let mut out = String::from("{\"authority\":\"");
    out.push_str(DESIGN_SCREEN_DISCLAIMER);
    out.push_str("\",\"pii_redacted\":true,\"priors\":[");
    for (idx, p) in priors.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str("{\"archetype_id\":");
        push_json_string(&mut out, &p.archetype_id);
        let _ = write!(
            out,
            ",\"inflation_kappa\":{:.3},\"mean\":[{:.6},{:.6},{:.6},{:.6}],\"source_days_count\":{}}}",
            p.inflation_kappa, p.mean[0], p.mean[1], p.mean[2], p.mean[3], p.source_days_count
        );
    }
    out.push_str("],\"schema\":\"fs.kitchen.redacted_prior_pack.v1\"}");
    out
}

/// One measured batch at a site: its four load factors and the observed response.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TransferBatch {
    /// Load factors, in the order of the [`PRIOR_PARAM_DIM`] calibration parameters.
    pub factors: [f64; PRIOR_PARAM_DIM],
    /// Observed response.
    pub observed: f64,
}

/// Calibrate at site A, export its redacted variance-inflated prior, and compare how fast
/// site B learns with and without it. `site_b_days` holds one batch per day in order, and
/// `site_b_later` the later batches both starts are scored on. The caller supplies every
/// batch; a gain is only as real as those.
///
/// # Errors
/// Refuses an invalid archetype, an empty batch list, non-finite batches and a
/// non-positive `sigma_obs`.
pub fn evaluate_cross_site_prior_transfer(
    archetype_id: &str,
    sigma_obs: f64,
    source_days_count: usize,
    site_a: &[TransferBatch],
    site_b_days: &[TransferBatch],
    site_b_later: &[TransferBatch],
) -> Result<CrossSiteTransferReport, String> {
    if !is_valid_generic_archetype_id(archetype_id) {
        return Err(format!("invalid generic archetype_id {archetype_id:?}"));
    }
    if !(sigma_obs.is_finite() && sigma_obs > 0.0) {
        return Err("sigma_obs must be finite and positive".to_string());
    }
    for (name, batches) in [
        ("site A calibration", site_a),
        ("site B daily", site_b_days),
        ("site B later", site_b_later),
    ] {
        if batches.is_empty() {
            return Err(format!("{name} batches are missing"));
        }
        if batches
            .iter()
            .any(|b| !b.observed.is_finite() || b.factors.iter().any(|v| !v.is_finite()))
        {
            return Err(format!("{name} batches must be finite"));
        }
    }
    let theta_nameplate = [1.0, 1.0, 1.0, 1.0];
    let cov_broad = diag4([0.25 * 0.25, 0.25 * 0.25, 0.35 * 0.35, 0.25 * 0.25]);

    let (x1, y1): (Vec<[f64; 4]>, Vec<f64>) =
        site_a.iter().map(|b| (b.factors, b.observed)).unzip();
    let (mu1, cov1) = bayesian_linear_fit(&theta_nameplate, &cov_broad, &x1, &y1, sigma_obs)?;

    let kappa = 1.6_f64;
    let mut cov_transfer = [0.0_f64; 16];
    for r in 0..4 {
        for c in 0..4 {
            let site_floor = if r == c { 0.06 * 0.06 } else { 0.0 };
            cov_transfer[r * 4 + c] = kappa * kappa * cov1[r * 4 + c] + site_floor;
        }
    }
    let prior_pack = build_redacted_prior_pack(vec![ArchetypePriorRecord {
        archetype_id: archetype_id.to_string(),
        mean: mu1,
        covariance: cov_transfer,
        inflation_kappa: kappa,
        source_days_count,
    }])?;

    let mut x2 = Vec::with_capacity(site_b_days.len());
    let mut y2 = Vec::with_capacity(site_b_days.len());
    let mut cold_daily = Vec::with_capacity(site_b_days.len());
    let mut warm_daily = Vec::with_capacity(site_b_days.len());
    for batch in site_b_days {
        x2.push(batch.factors);
        y2.push(batch.observed);
        let (mu_cold, _) = bayesian_linear_fit(&theta_nameplate, &cov_broad, &x2, &y2, sigma_obs)?;
        let (mu_warm, _) = bayesian_linear_fit(&mu1, &cov_transfer, &x2, &y2, sigma_obs)?;
        cold_daily.push(mean_abs_error(site_b_later, &mu_cold));
        warm_daily.push(mean_abs_error(site_b_later, &mu_warm));
    }

    let cold_mean = cold_daily.iter().copied().sum::<f64>() / (cold_daily.len() as f64);
    let warm_mean = warm_daily.iter().copied().sum::<f64>() / (warm_daily.len() as f64);
    let reduction_pct = (cold_mean - warm_mean) / cold_mean.max(1e-12) * 100.0;

    Ok(CrossSiteTransferReport {
        prior_pack,
        cold_start_daily_mae: cold_daily,
        warm_start_daily_mae: warm_daily,
        cold_start_mean_mae: cold_mean,
        warm_start_mean_mae: warm_mean,
        mae_reduction_pct: reduction_pct,
    })
}

fn dot4(a: &[f64; 4], b: &[f64; 4]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
}

fn diag4(d: [f64; 4]) -> [f64; 16] {
    let mut m = [0.0_f64; 16];
    for i in 0..4 {
        m[i * 4 + i] = d[i];
    }
    m
}

fn mean_abs_error(batches: &[TransferBatch], theta: &[f64; 4]) -> f64 {
    let sum: f64 = batches
        .iter()
        .map(|b| (dot4(&b.factors, theta) - b.observed).abs())
        .sum();
    sum / (batches.len() as f64)
}

fn bayesian_linear_fit(
    mu0: &[f64; 4],
    cov0: &[f64; 16],
    x_rows: &[[f64; 4]],
    y_vals: &[f64],
    sigma_obs: f64,
) -> Result<([f64; 4], [f64; 16]), String> {
    let p0 = invert_4x4_spd(cov0)?;
    let inv_var = 1.0 / (sigma_obs * sigma_obs);
    let mut prec = p0;
    let mut rhs = [0.0_f64; 4];
    for r in 0..4 {
        for c in 0..4 {
            rhs[r] += p0[r * 4 + c] * mu0[c];
        }
    }
    for (row, &y) in x_rows.iter().zip(y_vals) {
        for r in 0..4 {
            rhs[r] += inv_var * row[r] * y;
            for c in 0..4 {
                prec[r * 4 + c] += inv_var * row[r] * row[c];
            }
        }
    }
    let cov = invert_4x4_spd(&prec)?;
    let mut mu = [0.0_f64; 4];
    for r in 0..4 {
        for c in 0..4 {
            mu[r] += cov[r * 4 + c] * rhs[c];
        }
    }
    Ok((mu, cov))
}

fn invert_4x4_spd(a: &[f64; 16]) -> Result<[f64; 16], String> {
    let mut l = [0.0_f64; 16];
    for i in 0..4 {
        for j in 0..=i {
            let mut sum = a[i * 4 + j];
            for k in 0..j {
                sum -= l[i * 4 + k] * l[j * 4 + k];
            }
            if i == j {
                if !(sum.is_finite() && sum > 1e-18) {
                    return Err("4x4 precision matrix is not positive definite".to_string());
                }
                l[i * 4 + j] = det::sqrt(sum);
            } else {
                l[i * 4 + j] = sum / l[j * 4 + j];
            }
        }
    }
    let mut inv = [0.0_f64; 16];
    for col in 0..4 {
        let mut y = [0.0_f64; 4];
        for i in 0..4 {
            let mut sum = if i == col { 1.0 } else { 0.0 };
            for k in 0..i {
                sum -= l[i * 4 + k] * y[k];
            }
            y[i] = sum / l[i * 4 + i];
        }
        let mut x = [0.0_f64; 4];
        for i in (0..4).rev() {
            let mut sum = y[i];
            for k in (i + 1)..4 {
                sum -= l[k * 4 + i] * x[k];
            }
            x[i] = sum / l[i * 4 + i];
        }
        for row in 0..4 {
            inv[row * 4 + col] = x[row];
        }
    }
    Ok(inv)
}

// ===========================================================================
// 5A. Quarantined Pilot T1: Used-Equipment Arbitrage Batch Scorer (HYPOTHESIS)
// ===========================================================================

/// Explicit promotion and retirement gates governing quarantined `HYPOTHESIS` pilots.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HypothesisPromotionGates {
    /// Required operator decision/action rate (`>= 2/3`).
    pub min_operator_action_rate: f64,
    /// Required independent field-technician agreement (`>= 0.70`).
    pub min_field_tech_agreement: f64,
    /// Maximum allowed MAE against a measured, unseen kitchen (`<= 0.10`); none exists yet.
    pub max_kq3_mae: f64,
}

impl Default for HypothesisPromotionGates {
    fn default() -> Self {
        Self {
            min_operator_action_rate: 2.0 / 3.0,
            min_field_tech_agreement: 0.70,
            max_kq3_mae: 0.10,
        }
    }
}

/// Secondary-market used commercial kitchen equipment candidate (`T1`).
#[derive(Debug, Clone, PartialEq)]
pub struct UsedEquipmentListing {
    /// Unique listing identifier.
    pub listing_id: String,
    /// Vendor-neutral archetype (`^(NSF|ARCH)-[A-Z0-9-]+$`).
    pub archetype_id: String,
    /// Equipment age [years].
    pub age_years: f64,
    /// Service-condition wear index in `[0.0, 1.0]` (`0` = lightly used, `1` = heavily worn).
    pub wear_index: f64,
    /// Asking purchase price [USD].
    pub ask_price_usd: f64,
    /// New replacement benchmark price [USD].
    pub new_price_usd: f64,
    /// Exterior width [mm].
    pub width_mm: f64,
    /// Exterior depth [mm].
    pub depth_mm: f64,
    /// Electrical continuous demand [W] (`0` for pure gas).
    pub electrical_watts: f64,
    /// Required electrical phase count (`1` or `3`).
    pub electrical_phases: u8,
    /// Convective heat release entering exhaust hood [W].
    pub convective_heat_w: f64,
    /// Baseline monthly labor + yield margin contribution [USD/month].
    pub nominal_monthly_benefit_usd: f64,
}

/// Feasibility verdict for one used-equipment arbitrage candidate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArbitrageVerdict {
    /// Fits existing hood & utility circuit with attractive CVaR payback.
    RecommendedBuy,
    /// Physically viable under hood once an explicit utility upgrade cost is funded.
    ConditionalUtilityUpgrade,
    /// Refused due to hood overhang/capture failure or unacceptable CVaR payback.
    RejectInfeasible,
}

/// Scored result for one secondary-market listing.
#[derive(Debug, Clone, PartialEq)]
pub struct UsedEquipmentScore {
    /// Listing identifier.
    pub listing_id: String,
    /// Archetype identifier.
    pub archetype_id: String,
    /// Hood footprint & ASHRAE 154 capture feasibility.
    pub hood_feasible: bool,
    /// Hood capture efficiency at site ambient.
    pub hood_capture_efficiency: f64,
    /// True if an existing circuit in the twin satisfies NEC 210.20 without rewiring.
    pub existing_circuit_fits: bool,
    /// Estimated utility/installation upgrade cost [USD].
    pub utility_upgrade_usd: f64,
    /// Mean UQ aging efficiency retention fraction in `(0, 1]`.
    pub mean_aging_retention: f64,
    /// 95%-CVaR worst-case payback horizon [months] via `fs_robust::empirical_cvar`.
    pub cvar95_payback_months: f64,
    /// Expected nominal payback horizon [months].
    pub nominal_payback_months: f64,
    /// Deterministic feasibility verdict.
    pub verdict: ArbitrageVerdict,
}

/// Quarantined `T1` batch-scoring report over 20 secondary-market listings.
#[derive(Debug, Clone, PartialEq)]
pub struct UsedEquipmentArbitrageReport {
    /// Always `"HYPOTHESIS"` (zero P0 impact).
    pub status: String,
    /// Always `true`.
    pub quarantined: bool,
    /// Always `false` (strictly isolated from P0 claim gates).
    pub p0_impact: bool,
    /// Explicit promotion/retirement gates.
    pub promotion_gates: HypothesisPromotionGates,
    /// Ranked per-listing scores (best CVaR payback first).
    pub scores: Vec<UsedEquipmentScore>,
    /// Canonical OEM-clean JSON payload.
    pub canonical_json: String,
    /// BLAKE3 hex digest.
    pub blake3_hex: String,
}

/// Generate a deterministic 20-listing secondary-market benchmark batch
/// covering varied ages, wear indices, footprints, and electrical loads.
#[must_use]
pub fn default_used_equipment_batch_20() -> Vec<UsedEquipmentListing> {
    let mut out = Vec::with_capacity(20);
    for i in 0usize..20 {
        let fi = i as f64;
        let is_wide = i == 17 || i == 18;
        let is_high_power = (12..=16).contains(&i);
        let age_years = 1.5 + 0.55 * fi;
        let wear_index = (0.12 + 0.042 * fi).min(0.95);
        let ask_price_usd =
            7_500.0 + 950.0 * (fi % 7.0) + if is_high_power { 4_000.0 } else { 0.0 };
        let electrical_watts = if is_high_power {
            18_500.0
        } else {
            11_500.0 + 400.0 * (fi % 5.0)
        };
        out.push(UsedEquipmentListing {
            listing_id: format!("USED-LOT-{:02}", i + 1),
            archetype_id: if i.is_multiple_of(2) {
                "ARCH-COMBI-10PAN-ELEC".to_string()
            } else {
                "ARCH-CONVECTION-DOUBLE-ELEC".to_string()
            },
            age_years,
            wear_index,
            ask_price_usd,
            new_price_usd: 29_500.0,
            width_mm: if is_wide {
                3_100.0
            } else {
                860.0 + 30.0 * (fi % 4.0)
            },
            depth_mm: 780.0,
            electrical_watts,
            electrical_phases: 3,
            convective_heat_w: if is_wide {
                18_000.0
            } else {
                3_600.0 + 250.0 * (fi % 5.0)
            },
            nominal_monthly_benefit_usd: 1_550.0 - 35.0 * (fi % 6.0),
        });
    }
    out
}

/// Score a batch of secondary-market used-equipment candidates inside a frozen
/// `KitchenAssembly` twin with UQ aging derating and 95%-CVaR payback.
pub fn score_used_equipment_arbitrage_batch(
    twin: &KitchenAssembly,
    listings: &[UsedEquipmentListing],
) -> Result<UsedEquipmentArbitrageReport, String> {
    twin.validate()
        .map_err(|d| format!("frozen twin invalid: {} diagnostics", d.len()))?;
    if listings.is_empty() {
        return Err("T1 batch scorer requires at least one listing".to_string());
    }
    let mut scores = Vec::with_capacity(listings.len());
    for item in listings {
        if !is_valid_generic_archetype_id(&item.archetype_id) {
            return Err(format!(
                "Law V-L16 refusal: invalid archetype_id {:?}",
                item.archetype_id
            ));
        }
        scores.push(score_single_used_listing(twin, item)?);
    }
    scores.sort_by(|a, b| {
        a.cvar95_payback_months
            .total_cmp(&b.cvar95_payback_months)
            .then(a.listing_id.cmp(&b.listing_id))
    });
    let gates = HypothesisPromotionGates::default();
    let canonical_json = render_t1_json(&scores, &gates);
    assert_wire_oem_clean(&canonical_json).map_err(|e| format!("Law V-L16 refusal: {e}"))?;
    let blake3_hex = hash_bytes(canonical_json.as_bytes()).to_hex();

    Ok(UsedEquipmentArbitrageReport {
        status: HYPOTHESIS_STATUS_TAG.to_string(),
        quarantined: true,
        p0_impact: false,
        promotion_gates: gates,
        scores,
        canonical_json,
        blake3_hex,
    })
}

fn score_single_used_listing(
    twin: &KitchenAssembly,
    item: &UsedEquipmentListing,
) -> Result<UsedEquipmentScore, String> {
    let (hood_fit_geom, hood_eff) = check_listing_hood_fit(twin, item)?;
    let hood_feasible = hood_fit_geom && hood_eff >= 0.85;

    let max_circuit_w = twin
        .circuits
        .iter()
        .filter(|c| c.phases.count() == item.electrical_phases)
        .map(fs_scenario::kitchen::ElectricalCircuitSpec::max_continuous_watts)
        .fold(0.0_f64, f64::max);
    let existing_circuit_fits = item.electrical_watts <= max_circuit_w;
    let utility_upgrade_usd = if existing_circuit_fits { 0.0 } else { 4_800.0 };

    // 32 deterministic UQ aging + repair-shock draws.
    let mut paybacks = Vec::with_capacity(32);
    let mut ret_sum = 0.0_f64;
    for k in 0..32 {
        let u_age = halton_value(k + 1, 2);
        let u_rep = halton_value(k + 1, 3);
        let decay = (0.028 * item.age_years + 0.14 * item.wear_index) * (0.75 + 0.50 * u_age);
        let retention = (1.0 - decay).clamp(0.50, 0.99);
        ret_sum += retention;
        let repair_reserve_usd =
            (1_200.0 + 3_400.0 * item.wear_index) * (0.5 + 1.4 * u_rep) * (item.age_years / 5.0);
        let total_capex = item.ask_price_usd + utility_upgrade_usd + repair_reserve_usd;
        let net_monthly =
            (item.nominal_monthly_benefit_usd * retention - 180.0 * item.wear_index).max(120.0);
        paybacks.push(total_capex / net_monthly);
    }
    let cvar_rep =
        empirical_cvar(&paybacks, 0.95).map_err(|e| format!("T1 empirical_cvar failed: {e:?}"))?;
    let nominal = paybacks.iter().copied().sum::<f64>() / (paybacks.len() as f64);
    let verdict = if !hood_feasible || cvar_rep.cvar() > 36.0 {
        ArbitrageVerdict::RejectInfeasible
    } else if existing_circuit_fits {
        ArbitrageVerdict::RecommendedBuy
    } else {
        ArbitrageVerdict::ConditionalUtilityUpgrade
    };

    Ok(UsedEquipmentScore {
        listing_id: item.listing_id.clone(),
        archetype_id: item.archetype_id.clone(),
        hood_feasible,
        hood_capture_efficiency: hood_eff,
        existing_circuit_fits,
        utility_upgrade_usd,
        mean_aging_retention: ret_sum / 32.0,
        cvar95_payback_months: cvar_rep.cvar(),
        nominal_payback_months: nominal,
        verdict,
    })
}

fn check_listing_hood_fit(
    twin: &KitchenAssembly,
    item: &UsedEquipmentListing,
) -> Result<(bool, f64), String> {
    let Some(hood) = twin.hoods.first() else {
        return Ok((false, 0.0));
    };
    let hood_w_mm = hood.x_max_mm - hood.x_min_mm;
    let hood_d_mm = hood.y_max_mm - hood.y_min_mm;
    // ASHRAE 154 150 mm overhang margin on width and front edge.
    let geom_ok = item.width_mm + 300.0 <= hood_w_mm && item.depth_mm + 150.0 <= hood_d_mm;
    let plume = HeskestadPlumeInputs::cooking_surface(
        item.convective_heat_w,
        0.35 * item.convective_heat_w,
        (item.width_mm / 1000.0).clamp(0.4, 1.5),
        1.2,
        twin.ambient.t_amb_k,
    )
    .with_barometric_pressure_pa(twin.ambient.barometric_pressure_pa);
    let geom = HoodGeometry::standard_type_i(
        (hood.canopy_height_mm / 1000.0 - 0.90).max(0.8),
        (hood_w_mm / 1000.0).max(0.9),
        (hood_d_mm / 1000.0).max(0.9),
        0.15,
        0.5,
    );
    let exhaust = hood.exhaust_cfm * CFM_TO_M3_S;
    let op = HoodOperatingPoint {
        exhaust_volume_flow_m3_s: exhaust,
        mua_volume_flow_m3_s: exhaust * hood.makeup_air_fraction,
        crossdraft_velocity_m_s: 0.15,
        envelope_leakage_area_m2: Some(0.18),
    };
    let sol = evaluate_hood_capture(plume, geom, op)
        .map_err(|e| format!("T1 hood capture failed: {e}"))?;
    Ok((geom_ok, sol.capture_efficiency))
}

fn render_t1_json(scores: &[UsedEquipmentScore], gates: &HypothesisPromotionGates) -> String {
    let mut out = String::from("{\"authority\":\"");
    out.push_str(DESIGN_SCREEN_DISCLAIMER);
    out.push_str("\",\"demonstration\":");
    push_json_string(&mut out, BUILT_IN_NUMBERS);
    out.push_str(
        ",\"p0_impact\":false,\"pilot\":\"T1-used-equipment-arbitrage\",\"promotion_gates\":{",
    );
    let _ = write!(
        out,
        "\"max_kq3_mae\":{:.3},\"min_field_tech_agreement\":{:.3},\"min_operator_action_rate\":{:.4}}},\"quarantined\":true,\"scores\":[",
        gates.max_kq3_mae, gates.min_field_tech_agreement, gates.min_operator_action_rate
    );
    for (idx, s) in scores.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let v_str = match s.verdict {
            ArbitrageVerdict::RecommendedBuy => "RecommendedBuy",
            ArbitrageVerdict::ConditionalUtilityUpgrade => "ConditionalUtilityUpgrade",
            ArbitrageVerdict::RejectInfeasible => "RejectInfeasible",
        };
        out.push_str("{\"archetype_id\":");
        push_json_string(&mut out, &s.archetype_id);
        let _ = write!(
            out,
            ",\"cvar95_payback_months\":{:.2},\"existing_circuit_fits\":{},\"hood_capture_efficiency\":{:.4},\"hood_feasible\":{},\"listing_id\":",
            s.cvar95_payback_months,
            s.existing_circuit_fits,
            s.hood_capture_efficiency,
            s.hood_feasible
        );
        push_json_string(&mut out, &s.listing_id);
        let _ = write!(
            out,
            ",\"nominal_payback_months\":{:.2},\"utility_upgrade_usd\":{:.0},\"verdict\":\"{v_str}\"}}",
            s.nominal_payback_months, s.utility_upgrade_usd
        );
    }
    out.push_str("],\"status\":\"");
    out.push_str(HYPOTHESIS_STATUS_TAG);
    out.push_str("\"}");
    out
}

// ===========================================================================
// 5B. Quarantined Pilot T2: Pre-Robot Task Envelope Harness (HYPOTHESIS)
// ===========================================================================

/// Three-tier pre-robot feasibility classification for a KDS culinary task stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RobotStageClassification {
    /// Reachable, torque-safe, thermal-clear, and collision-free on current layout.
    KinematicsFeasibleNow,
    /// Reachable and torque-safe once a minor fixture/door-hinge/shield tweak is made.
    MinorFixtureRedesign,
    /// Beyond articulated reach, exceeds joint effort limits, or blocked by hard hazard.
    PhysicallyBlocked,
}

/// Spherical hot-surface thermal keep-out volume around an open oven cavity/door.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThermalKeepOutSphere {
    /// Center coordinate in world kitchen frame [m].
    pub center_m: [f64; 3],
    /// Minimum safe clearance radius for robotic wrist electronics [m].
    pub radius_m: f64,
}

/// Vertical cylindrical door-swing exclusion corridor in the horizontal XY plane.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DoorSwingZone {
    /// Door hinge anchor `[x, y]` [m].
    pub hinge_xy_m: [f64; 2],
    /// Swept door leaf radius [m].
    pub swing_radius_m: f64,
    /// Vertical span `[z_min, z_max]` [m].
    pub z_range_m: [f64; 2],
}

/// One KDS kitchen manipulation stage evaluated for pre-robot feasibility.
#[derive(Debug, Clone, PartialEq)]
pub struct RobotTaskStageSpec {
    /// KDS stage identifier.
    pub stage_id: String,
    /// Target end-effector grasp/load point `[x, y, z]` [m] in kitchen frame.
    pub target_world_m: [f64; 3],
    /// Total carried hotel-pan + food payload mass [kg].
    pub payload_mass_kg: f64,
    /// Payload center-of-mass lever offset in end-effector frame [m].
    pub payload_lever_m: f64,
}

/// Evaluated kinematic, torque, thermal, and collision envelope for one stage.
#[derive(Debug, Clone, PartialEq)]
pub struct RobotStageEvaluation {
    /// KDS stage identifier.
    pub stage_id: String,
    /// End-effector position error after numerical IK [m].
    pub ik_position_error_m: f64,
    /// True if IK reached target within `25 mm`.
    pub reachable: bool,
    /// Peak normalized joint effort `max_j |tau_j| / tau_max_j` via `inverse_dynamics`.
    pub max_joint_torque_utilization: f64,
    /// Minimum clearance from any articulated link origin to thermal keep-out zones [m].
    pub min_thermal_clearance_m: f64,
    /// True if any link intersects an active oven door-swing corridor.
    pub door_swing_collision: bool,
    /// Final three-tier classification.
    pub classification: RobotStageClassification,
}

/// Quarantined `T2` pre-robot task envelope report using `fs-mbd::robot_models`.
#[derive(Debug, Clone, PartialEq)]
pub struct PreRobotEnvelopeReport {
    /// Always `"HYPOTHESIS"` (zero P0 impact).
    pub status: String,
    /// Always `true`.
    pub quarantined: bool,
    /// Always `false`.
    pub p0_impact: bool,
    /// Vendor-neutral manipulator archetype label.
    pub manipulator_archetype_id: String,
    /// Articulated DOF count reported by `fs-mbd::robot_models`.
    pub articulated_dof_count: usize,
    /// Explicit promotion/retirement gates.
    pub promotion_gates: HypothesisPromotionGates,
    /// Per-stage evaluations.
    pub stages: Vec<RobotStageEvaluation>,
    /// Canonical OEM-clean JSON payload.
    pub canonical_json: String,
    /// BLAKE3 hex digest.
    pub blake3_hex: String,
}

/// Default calibrated combi-to-staging-corridor KDS task suite exercising all
/// three `T2` feasibility tiers.
#[must_use]
pub fn default_combi_staging_robot_tasks() -> (
    [f64; 3],
    Vec<ThermalKeepOutSphere>,
    Vec<DoorSwingZone>,
    Vec<RobotTaskStageSpec>,
) {
    let pedestal_base = [1.20, 1.00, 0.80];
    let thermal_zones = vec![ThermalKeepOutSphere {
        center_m: [2.20, 1.10, 1.45],
        radius_m: 0.30,
    }];
    let door_zones = vec![DoorSwingZone {
        hinge_xy_m: [1.98, 0.86],
        swing_radius_m: 0.22,
        z_range_m: [0.95, 1.65],
    }];
    let stages = vec![
        RobotTaskStageSpec {
            stage_id: "kds-stage-1-insulated-carrier-rack-pick".to_string(),
            target_world_m: [1.62, 1.28, 1.22],
            payload_mass_kg: 4.5,
            payload_lever_m: 0.14,
        },
        RobotTaskStageSpec {
            stage_id: "kds-stage-2-combi-mid-rack-door-swing".to_string(),
            target_world_m: [1.82, 0.95, 1.24],
            payload_mass_kg: 5.2,
            payload_lever_m: 0.16,
        },
        RobotTaskStageSpec {
            stage_id: "kds-stage-3-deep-cavity-heavy-roast-pan".to_string(),
            target_world_m: [2.35, 1.10, 1.45],
            payload_mass_kg: 11.5,
            payload_lever_m: 0.24,
        },
    ];
    (pedestal_base, thermal_zones, door_zones, stages)
}

/// Evaluate pre-robot KDS task feasibility directly on the 7-DOF articulated
/// model from `fs_mbd::robot_models::kuka_lbr_iiwa7_r800`.
pub fn evaluate_pre_robot_task_envelope(
    base_world_m: [f64; 3],
    thermal_zones: &[ThermalKeepOutSphere],
    door_zones: &[DoorSwingZone],
    stages: &[RobotTaskStageSpec],
) -> Result<PreRobotEnvelopeReport, String> {
    if stages.is_empty() {
        return Err("T2 pre-robot harness requires at least one task stage".to_string());
    }
    let catalog =
        kuka_lbr_iiwa7_r800().map_err(|e| format!("failed to build 7-DOF robot model: {e}"))?;
    let model = catalog.model();
    let joints = catalog.joints();
    let base_pose = Se3::from_parts(
        So3::identity(),
        Vec3::new(base_world_m[0], base_world_m[1], base_world_m[2]),
    )
    .map_err(|e| format!("invalid robot base pose: {e:?}"))?;
    let base = BaseState::stationary(base_pose);

    let mut evaluated = Vec::with_capacity(stages.len());
    for stage in stages {
        evaluated.push(evaluate_single_robot_stage(
            model,
            joints,
            base,
            thermal_zones,
            door_zones,
            stage,
        )?);
    }

    let gates = HypothesisPromotionGates::default();
    let archetype = "ARCH-COBOT-7DOF-R800";
    let canonical_json = render_t2_json(archetype, model.dof_count(), &evaluated, &gates);
    assert_wire_oem_clean(&canonical_json).map_err(|e| format!("Law V-L16 refusal: {e}"))?;
    let blake3_hex = hash_bytes(canonical_json.as_bytes()).to_hex();

    Ok(PreRobotEnvelopeReport {
        status: HYPOTHESIS_STATUS_TAG.to_string(),
        quarantined: true,
        p0_impact: false,
        manipulator_archetype_id: archetype.to_string(),
        articulated_dof_count: model.dof_count(),
        promotion_gates: gates,
        stages: evaluated,
        canonical_json,
        blake3_hex,
    })
}

fn evaluate_single_robot_stage(
    model: &fs_mbd::articulated::ArticulatedModel,
    joints: &[fs_mbd::robot_models::RobotJointMetadata],
    base: BaseState,
    thermal_zones: &[ThermalKeepOutSphere],
    door_zones: &[DoorSwingZone],
    stage: &RobotTaskStageSpec,
) -> Result<RobotStageEvaluation, String> {
    let dof = model.dof_count();
    let zeros = vec![0.0_f64; dof];
    let target = Vec3::new(
        stage.target_world_m[0],
        stage.target_world_m[1],
        stage.target_world_m[2],
    );
    let (q_sol, ik_err) = solve_7dof_position_ik(model, joints, base, target)?;
    let fk = forward_kinematics(model, base, &q_sol, &zeros)
        .map_err(|e| format!("FK evaluation failed: {e}"))?;

    // Compute exact inverse dynamics gravity + hotel-pan payload joint torques.
    let ee_idx = model.link_count() - 1;
    let ee_pose = fk.world_from_link[ee_idx];
    let f_world = Vec3::new(0.0, 0.0, -stage.payload_mass_kg * G_STD_M_S2);
    let f_body = ee_pose
        .rotation()
        .inverse()
        .rotate(f_world)
        .map_err(|e| format!("payload rotation failed: {e:?}"))?;
    let r_com = Vec3::new(stage.payload_lever_m, 0.0, 0.08);
    let tau_body = r_com.cross(f_body);
    let mut ext =
        vec![Wrench::new(Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 0.0)); model.link_count()];
    ext[ee_idx] = Wrench::new(tau_body, f_body);

    let id = inverse_dynamics(
        model,
        base,
        &q_sol,
        &zeros,
        &zeros,
        Vec3::new(0.0, 0.0, -G_STD_M_S2),
        &ext,
    )
    .map_err(|e| format!("inverse_dynamics failed: {e}"))?;

    let mut max_util = 0.0_f64;
    for (tau, meta) in id.generalized_force.iter().zip(joints) {
        max_util = max_util.max(tau.abs() / meta.effort_newton_metres.max(1e-6));
    }

    let (min_thermal_clearance, door_hit) =
        check_link_hazards(&fk.world_from_link, thermal_zones, door_zones);
    let reachable = ik_err <= 0.025;
    let payload_over_rated = stage.payload_mass_kg > 7.0;

    let classification =
        if !reachable || max_util > 1.0 || payload_over_rated || min_thermal_clearance < -0.05 {
            RobotStageClassification::PhysicallyBlocked
        } else if door_hit || min_thermal_clearance < 0.0 || max_util > 0.80 {
            RobotStageClassification::MinorFixtureRedesign
        } else {
            RobotStageClassification::KinematicsFeasibleNow
        };

    Ok(RobotStageEvaluation {
        stage_id: stage.stage_id.clone(),
        ik_position_error_m: ik_err,
        reachable,
        max_joint_torque_utilization: max_util,
        min_thermal_clearance_m: min_thermal_clearance,
        door_swing_collision: door_hit,
        classification,
    })
}

fn solve_7dof_position_ik(
    model: &fs_mbd::articulated::ArticulatedModel,
    joints: &[fs_mbd::robot_models::RobotJointMetadata],
    base: BaseState,
    target: Vec3,
) -> Result<(Vec<f64>, f64), String> {
    let dof = model.dof_count();
    let zeros = vec![0.0_f64; dof];
    let ee_idx = model.link_count() - 1;
    // Non-singular bent-elbow seed inside joint limits.
    let mut q = vec![0.0_f64; dof];
    let seed = [0.0, 0.35, 0.0, -1.10, 0.0, 0.75, 0.0];
    for (dst, &s) in q.iter_mut().zip(&seed) {
        *dst = s;
    }

    let eps = 1e-4;
    let damping = 0.03;
    let mut err_norm = f64::INFINITY;

    for _ in 0..30 {
        let fk = forward_kinematics(model, base, &q, &zeros)
            .map_err(|e| format!("IK FK failed: {e}"))?;
        let p = fk.world_from_link[ee_idx].translation();
        let ex = target.x - p.x;
        let ey = target.y - p.y;
        let ez = target.z - p.z;
        err_norm = det::sqrt(ex * ex + ey * ey + ez * ez);
        if err_norm <= 0.004 {
            break;
        }
        let mut jac = [[0.0_f64; 7]; 3];
        for j in 0..dof.min(7) {
            let mut q_p = q.clone();
            q_p[j] =
                (q_p[j] + eps).clamp(joints[j].lower_position_rad, joints[j].upper_position_rad);
            let h = q_p[j] - q[j];
            if h.abs() < 1e-9 {
                continue;
            }
            let fk_p = forward_kinematics(model, base, &q_p, &zeros)
                .map_err(|e| format!("IK Jacobian FK failed: {e}"))?;
            let pp = fk_p.world_from_link[ee_idx].translation();
            jac[0][j] = (pp.x - p.x) / h;
            jac[1][j] = (pp.y - p.y) / h;
            jac[2][j] = (pp.z - p.z) / h;
        }
        let y = solve_damped_3x3(&jac, [ex, ey, ez], damping);
        for j in 0..dof.min(7) {
            let dq = (jac[0][j] * y[0] + jac[1][j] * y[1] + jac[2][j] * y[2]).clamp(-0.30, 0.30);
            q[j] = (q[j] + dq).clamp(joints[j].lower_position_rad, joints[j].upper_position_rad);
        }
    }
    let fk_final = forward_kinematics(model, base, &q, &zeros)
        .map_err(|e| format!("IK final FK failed: {e}"))?;
    let pf = fk_final.world_from_link[ee_idx].translation();
    err_norm = det::sqrt(
        (target.x - pf.x) * (target.x - pf.x)
            + (target.y - pf.y) * (target.y - pf.y)
            + (target.z - pf.z) * (target.z - pf.z),
    );
    Ok((q, err_norm))
}

fn solve_damped_3x3(jac: &[[f64; 7]; 3], rhs: [f64; 3], damping: f64) -> [f64; 3] {
    let mut a = [[0.0_f64; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            let mut s = if r == c { damping * damping } else { 0.0 };
            for j in 0..7 {
                s += jac[r][j] * jac[c][j];
            }
            a[r][c] = s;
        }
    }
    let det_a = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
    if det_a.abs() < 1e-18 {
        return [0.0; 3];
    }
    let inv_det = 1.0 / det_a;
    let c00 = (a[1][1] * a[2][2] - a[1][2] * a[2][1]) * inv_det;
    let c01 = (a[0][2] * a[2][1] - a[0][1] * a[2][2]) * inv_det;
    let c02 = (a[0][1] * a[1][2] - a[0][2] * a[1][1]) * inv_det;
    let c10 = (a[1][2] * a[2][0] - a[1][0] * a[2][2]) * inv_det;
    let c11 = (a[0][0] * a[2][2] - a[0][2] * a[2][0]) * inv_det;
    let c12 = (a[0][2] * a[1][0] - a[0][0] * a[1][2]) * inv_det;
    let c20 = (a[1][0] * a[2][1] - a[1][1] * a[2][0]) * inv_det;
    let c21 = (a[0][1] * a[2][0] - a[0][0] * a[2][1]) * inv_det;
    let c22 = (a[0][0] * a[1][1] - a[0][1] * a[1][0]) * inv_det;
    [
        c00 * rhs[0] + c01 * rhs[1] + c02 * rhs[2],
        c10 * rhs[0] + c11 * rhs[1] + c12 * rhs[2],
        c20 * rhs[0] + c21 * rhs[1] + c22 * rhs[2],
    ]
}

fn check_link_hazards(
    poses: &[Se3],
    thermal_zones: &[ThermalKeepOutSphere],
    door_zones: &[DoorSwingZone],
) -> (f64, bool) {
    let mut min_thermal = f64::INFINITY;
    let mut door_hit = false;
    for pose in poses.iter().skip(1) {
        let p = pose.translation();
        for tz in thermal_zones {
            let d = det::sqrt(
                (p.x - tz.center_m[0]) * (p.x - tz.center_m[0])
                    + (p.y - tz.center_m[1]) * (p.y - tz.center_m[1])
                    + (p.z - tz.center_m[2]) * (p.z - tz.center_m[2]),
            );
            min_thermal = min_thermal.min(d - tz.radius_m);
        }
        for dz in door_zones {
            let r_xy = det::hypot(p.x - dz.hinge_xy_m[0], p.y - dz.hinge_xy_m[1]);
            if r_xy <= dz.swing_radius_m && (dz.z_range_m[0]..=dz.z_range_m[1]).contains(&p.z) {
                door_hit = true;
            }
        }
    }
    if !min_thermal.is_finite() {
        min_thermal = 1.0;
    }
    (min_thermal, door_hit)
}

fn render_t2_json(
    archetype_id: &str,
    dof_count: usize,
    stages: &[RobotStageEvaluation],
    gates: &HypothesisPromotionGates,
) -> String {
    let mut out = String::from("{\"articulated_dof_count\":");
    let _ = write!(
        out,
        "{dof_count},\"authority\":\"{DESIGN_SCREEN_DISCLAIMER}\",\"demonstration\":\"{BUILT_IN_NUMBERS}\",\"manipulator_archetype_id\":"
    );
    push_json_string(&mut out, archetype_id);
    let _ = write!(
        out,
        ",\"p0_impact\":false,\"pilot\":\"T2-pre-robot-task-envelope\",\"promotion_gates\":{{\"max_kq3_mae\":{:.3},\"min_field_tech_agreement\":{:.3},\"min_operator_action_rate\":{:.4}}},\"quarantined\":true,\"stages\":[",
        gates.max_kq3_mae, gates.min_field_tech_agreement, gates.min_operator_action_rate
    );
    for (idx, s) in stages.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let cls = match s.classification {
            RobotStageClassification::KinematicsFeasibleNow => "Kinematics-Feasible-Now",
            RobotStageClassification::MinorFixtureRedesign => "Minor-Fixture-Redesign",
            RobotStageClassification::PhysicallyBlocked => "Physically-Blocked",
        };
        let _ = write!(
            out,
            "{{\"classification\":\"{cls}\",\"door_swing_collision\":{},\"ik_position_error_m\":{:.5},\"max_joint_torque_utilization\":{:.4},\"min_thermal_clearance_m\":{:.4},\"reachable\":{},\"stage_id\":",
            s.door_swing_collision,
            s.ik_position_error_m,
            s.max_joint_torque_utilization,
            s.min_thermal_clearance_m,
            s.reachable
        );
        push_json_string(&mut out, &s.stage_id);
        out.push('}');
    }
    out.push_str("],\"status\":\"");
    out.push_str(HYPOTHESIS_STATUS_TAG);
    out.push_str("\"}");
    out
}

// ===========================================================================
// CLI Entry Point (`frankensim kitchen-wave4 ...`)
// ===========================================================================

/// Dispatch `frankensim [--json] kitchen-wave4 ...` subcommands.
#[must_use]
pub fn run(args: &[OsString], json: bool) -> CommandOutput {
    let mode = if json {
        OutputMode::Json
    } else {
        OutputMode::Text
    };
    let utf8: Result<Vec<String>, _> = args.iter().map(|a| a.clone().into_string()).collect();
    let Ok(argv) = utf8 else {
        let diag = Diagnostic::new(
            "kitchen-wave4",
            "cli-argument-encoding",
            "kitchen-wave4 arguments must be valid UTF-8",
            WAVE4_USAGE,
        );
        return refusal(mode, exit::USAGE, &diag, None);
    };
    if argv.is_empty()
        || argv
            .iter()
            .any(|a| a == "--help" || a == "-h" || a == "help")
    {
        return CommandOutput {
            exit_code: if argv.is_empty() {
                exit::USAGE
            } else {
                exit::SUCCESS
            },
            stdout: format!(
                "Usage:\n  {WAVE4_USAGE}\n\nAll results are model estimates; no kitchen was measured.\n  refusal-bands   runs a 3-D against 1-D porous slab sweep; the microwave-cavity edge is not calibrated\n  prior-transfer  refuses until calibration batches from two real sites exist\n\n{BUILT_IN_NUMBERS}\n  pilot-t1 <kitchen.fsim.json> <results folder>  scores 20 made-up listings of used equipment; for a real one use `kitchen-capex capex-audit`\n  pilot-t2 <results folder>  a robot arm in a made-up kitchen\n"
            ),
            stderr: String::new(),
        };
    }
    match argv.as_slice() {
        [sub, out_dir] if sub == "refusal-bands" => {
            exec_refusal_bands_cli(Path::new(out_dir), mode)
        }
        [sub, scen_dir, out_dir] if sub == "portability" => {
            exec_portability_cli(Path::new(scen_dir), Path::new(out_dir), mode)
        }
        [sub, out_dir] if sub == "chef-band" => exec_chef_band_cli(Path::new(out_dir), mode),
        [sub, _out_dir] if sub == "prior-transfer" => refuse_prior_transfer_cli(mode),
        [sub, twin_path, out_dir] if sub == "pilot-t1" => {
            exec_pilot_t1_cli(Path::new(twin_path), Path::new(out_dir), mode)
        }
        [sub, out_dir] if sub == "pilot-t2" => exec_pilot_t2_cli(Path::new(out_dir), mode),
        _ => {
            let diag = Diagnostic::new(
                "kitchen-wave4",
                "cli-kitchen-wave4-usage",
                "unrecognized kitchen-wave4 subcommand or operand count",
                WAVE4_USAGE,
            );
            refusal(mode, exit::USAGE, &diag, None)
        }
    }
}

fn read_bounded_utf8(path: &Path) -> Result<String, String> {
    let file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut buf = Vec::new();
    file.take(MAX_PROJECT_BYTES + 1)
        .read_to_end(&mut buf)
        .map_err(|e| format!("read {}: {e}", path.display()))?;
    if (buf.len() as u64) > MAX_PROJECT_BYTES {
        return Err(format!("file {} exceeds MAX_PROJECT_BYTES", path.display()));
    }
    String::from_utf8(buf).map_err(|e| format!("UTF-8 decode {}: {e}", path.display()))
}

fn emit_cli_result(
    mode: OutputMode,
    subcommand: &str,
    artifact_path: &Path,
    digest: &str,
    summary: &str,
) -> CommandOutput {
    if mode == OutputMode::Json {
        let mut out = String::from("{\"authority\":\"");
        out.push_str(DESIGN_SCREEN_DISCLAIMER);
        out.push_str("\",\"blake3\":");
        push_json_string(&mut out, digest);
        out.push_str(",\"output\":");
        push_json_string(&mut out, &artifact_path.display().to_string());
        out.push_str(",\"schema\":\"");
        out.push_str(RESULT_SCHEMA);
        out.push_str("\",\"subcommand\":");
        push_json_string(&mut out, subcommand);
        if !summary.is_empty() {
            out.push_str(",\"summary\":");
            push_json_string(&mut out, summary);
        }
        out.push_str("}\n");
        CommandOutput {
            exit_code: exit::SUCCESS,
            stdout: out,
            stderr: String::new(),
        }
    } else {
        let mut stdout = format!(
            "kitchen-wave4 {subcommand}: wrote {} (blake3={})\n",
            escape_text(&artifact_path.display().to_string()),
            digest
        );
        if !summary.is_empty() {
            let _ = writeln!(stdout, "{summary}");
        }
        CommandOutput {
            exit_code: exit::SUCCESS,
            stdout,
            stderr: String::new(),
        }
    }
}

fn cli_err(mode: OutputMode, sub: &str, msg: &str) -> CommandOutput {
    let diag = Diagnostic::new("kitchen-wave4", sub, msg, WAVE4_USAGE);
    refusal(mode, exit::REFUSED, &diag, None)
}

fn exec_refusal_bands_cli(out_dir: &Path, mode: OutputMode) -> CommandOutput {
    let archive = match build_frontier_refusal_archive() {
        Ok(a) => a,
        Err(e) => return cli_err(mode, "refusal-bands", &e),
    };
    if let Err(e) = fs::create_dir_all(out_dir) {
        return cli_err(mode, "refusal-bands", &format!("create_dir_all: {e}"));
    }
    let json_path = out_dir.join("frontier_3d_refusal_bands.json");
    let jsonl_path = out_dir.join("frontier_3d_refusal_bands.jsonl");
    if let Err(e) = fs::write(&json_path, &archive.canonical_json)
        .and_then(|()| fs::write(&jsonl_path, &archive.receipts_jsonl))
    {
        return cli_err(mode, "refusal-bands", &format!("write: {e}"));
    }
    let summary = format!(
        "porous slab: {}; microwave cavity: {CAVITY_NOT_CALIBRATED}",
        archive.porous_edge.describe()
    );
    emit_cli_result(
        mode,
        "refusal-bands",
        &json_path,
        &archive.blake3_hex,
        &summary,
    )
}

fn exec_portability_cli(scen_dir: &Path, out_dir: &Path, mode: OutputMode) -> CommandOutput {
    let entries = match fs::read_dir(scen_dir) {
        Ok(e) => e,
        Err(err) => return cli_err(mode, "portability", &format!("read_dir: {err}")),
    };
    let mut paths = BTreeMap::new();
    for entry in entries.flatten() {
        let p = entry.path();
        if p.extension().and_then(|s| s.to_str()) == Some("json") {
            paths.insert(p.file_name().unwrap_or_default().to_os_string(), p);
        }
    }
    let mut assemblies = Vec::new();
    for path in paths.values() {
        let raw = match read_bounded_utf8(path) {
            Ok(s) => s,
            Err(e) => return cli_err(mode, "portability", &e),
        };
        let asm = match KitchenAssembly::from_canonical_json(&raw) {
            Ok(a) => a,
            Err(e) => return cli_err(mode, "portability", &format!("{e}")),
        };
        assemblies.push(asm);
    }
    let (_, json_str) = match run_portability_sweep(&assemblies) {
        Ok(res) => res,
        Err(e) => return cli_err(mode, "portability", &e),
    };
    if let Err(e) = fs::create_dir_all(out_dir) {
        return cli_err(mode, "portability", &format!("create_dir_all: {e}"));
    }
    let out_path = out_dir.join("portability_report.json");
    if let Err(e) = fs::write(&out_path, &json_str) {
        return cli_err(mode, "portability", &format!("write: {e}"));
    }
    let digest = hash_bytes(json_str.as_bytes()).to_hex();
    emit_cli_result(mode, "portability", &out_path, &digest, "")
}

fn exec_chef_band_cli(out_dir: &Path, mode: OutputMode) -> CommandOutput {
    let rep = match synthesize_chef_tolerance_band(&ChefToleranceSpec::default()) {
        Ok(r) => r,
        Err(e) => return cli_err(mode, "chef-band", &e),
    };
    if let Err(e) = fs::create_dir_all(out_dir) {
        return cli_err(mode, "chef-band", &format!("create_dir_all: {e}"));
    }
    let grid_optimum_in_band = (rep.t_set_min_c..=rep.t_set_max_c)
        .contains(&rep.grid_optimal_t_set_c)
        && (rep.t_pull_min_min..=rep.t_pull_max_min).contains(&rep.grid_optimal_t_pull_min);
    let mut summary = format!(
        "band {:.0}-{:.0} C, {:.0}-{:.0} min; best setting inside it {:.0} C, {:.0} min",
        rep.t_set_min_c,
        rep.t_set_max_c,
        rep.t_pull_min_min,
        rep.t_pull_max_min,
        rep.optimal_t_set_c,
        rep.optimal_t_pull_min
    );
    if !grid_optimum_in_band {
        let _ = write!(
            summary,
            "; {:.0} C, {:.0} min has a lower loss and met every limit in {} of {} modelled cooks, but the widest band does not contain it",
            rep.grid_optimal_t_set_c,
            rep.grid_optimal_t_pull_min,
            rep.grid_optimal_cooks_ok[0],
            rep.grid_optimal_cooks_ok[1]
        );
    }
    let payload = format!(
        "{{\"authority\":\"{DESIGN_SCREEN_DISCLAIMER}\",\"basis\":\"lumped cooking model in this program; no cook was measured\",\"fresh_draw_compliance_at_optimum\":{:.4},\"fresh_draw_min_corner_compliance\":{:.4},\"grid_optimal_t_pull_min\":{:.1},\"grid_optimal_t_set_c\":{:.1},\"grid_optimum_in_band\":{grid_optimum_in_band},\"optimal_cvar_loss\":{:.4},\"optimal_t_pull_min\":{:.1},\"optimal_t_set_c\":{:.1},\"t_pull_max_min\":{:.1},\"t_pull_min_min\":{:.1},\"t_set_max_c\":{:.1},\"t_set_min_c\":{:.1}}}",
        rep.fresh_draw_compliance_at_optimum,
        rep.fresh_draw_min_corner_compliance,
        rep.grid_optimal_t_pull_min,
        rep.grid_optimal_t_set_c,
        rep.optimal_cvar_loss,
        rep.optimal_t_pull_min,
        rep.optimal_t_set_c,
        rep.t_pull_max_min,
        rep.t_pull_min_min,
        rep.t_set_max_c,
        rep.t_set_min_c
    );
    let out_path = out_dir.join("chef_tolerance_band.json");
    if let Err(e) = fs::write(&out_path, &payload) {
        return cli_err(mode, "chef-band", &format!("write: {e}"));
    }
    let digest = hash_bytes(payload.as_bytes()).to_hex();
    emit_cli_result(mode, "chef-band", &out_path, &digest, &summary)
}

fn refuse_prior_transfer_cli(mode: OutputMode) -> CommandOutput {
    cli_err(
        mode,
        "prior-transfer",
        "withdrawn: no prior transfer has been measured. The former gain compared two sites whose parameters were typed into this program. It needs calibration batches from two real sites",
    )
}

fn exec_pilot_t1_cli(twin_path: &Path, out_dir: &Path, mode: OutputMode) -> CommandOutput {
    let raw = match read_bounded_utf8(twin_path) {
        Ok(s) => s,
        Err(e) => return cli_err(mode, "pilot-t1", &e),
    };
    let twin = match KitchenAssembly::from_canonical_json(&raw) {
        Ok(a) => a,
        Err(e) => return cli_err(mode, "pilot-t1", &format!("{e}")),
    };
    let rep = match score_used_equipment_arbitrage_batch(&twin, &default_used_equipment_batch_20())
    {
        Ok(r) => r,
        Err(e) => return cli_err(mode, "pilot-t1", &e),
    };
    if let Err(e) = fs::create_dir_all(out_dir) {
        return cli_err(mode, "pilot-t1", &format!("create_dir_all: {e}"));
    }
    let out_path = out_dir.join("pilot_t1_used_equipment.json");
    if let Err(e) = fs::write(&out_path, &rep.canonical_json) {
        return cli_err(mode, "pilot-t1", &format!("write: {e}"));
    }
    let summary = format!(
        "{BUILT_IN_NUMBERS} The 20 listings are made up; to judge a real one, use `kitchen-capex capex-audit`"
    );
    emit_cli_result(mode, "pilot-t1", &out_path, &rep.blake3_hex, &summary)
}

fn exec_pilot_t2_cli(out_dir: &Path, mode: OutputMode) -> CommandOutput {
    let (base, thermal, doors, stages) = default_combi_staging_robot_tasks();
    let rep = match evaluate_pre_robot_task_envelope(base, &thermal, &doors, &stages) {
        Ok(r) => r,
        Err(e) => return cli_err(mode, "pilot-t2", &e),
    };
    if let Err(e) = fs::create_dir_all(out_dir) {
        return cli_err(mode, "pilot-t2", &format!("create_dir_all: {e}"));
    }
    let out_path = out_dir.join("pilot_t2_robot_envelope.json");
    if let Err(e) = fs::write(&out_path, &rep.canonical_json) {
        return cli_err(mode, "pilot-t2", &format!("write: {e}"));
    }
    emit_cli_result(
        mode,
        "pilot-t2",
        &out_path,
        &rep.blake3_hex,
        BUILT_IN_NUMBERS,
    )
}
