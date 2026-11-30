//! E5.1 engine surface (bead wf-root-guzez.6.2): the REAL fs-flyer
//! lifecycle engine behind a scalar-argument, JSON-envelope API — the
//! shape the wasm exports wrap 1:1. No JSON parsing at the boundary
//! (scalars in, envelopes out), no serde, no mocks: `EngineSlot` holds
//! an actual `fs_flyer::simloop::SimLoop`.
//!
//! Envelope contract (frozen v1):
//!   success  -> {"ok":{...}}
//!   refusal  -> {"refusal":{"code","message","ranked_repairs"}}
//!
//! Documented refusal codes at this surface:
//!   engine-not-initialized  step/state/digest before a successful init
//!   mode-invalid            mode word outside {0,1,2}
//!   scenario-invalid        scenario caps (from the native engine)
//!   control-input-missing   Human mode without (or with non-finite) input
//!   run-ended               stepping past the terminal event
//!   + native physics refusals pass through verbatim (equilibration/trim
//!     at init; the engine converts mid-flight aero refusals into the
//!     EnvelopeExceeded terminal instead of erroring, by design).

use crate::{Refusal, json_escape, refusal_envelope};
use fs_flyer::assist::ASSIST_V1;
use fs_flyer::simloop::CATAPULT_1904_V1;
use fs_flyer::simloop::{
    ControlInput, Phase, PilotMode, ScenarioSpec, SimLoop, SimStateOut, SpatialWindSpec,
    SpatialWindSpectrum, TerminalEvent,
};
use fs_material::gas::GasState;

/// Pilot-mode words at the ABI (frozen v1).
pub const MODE_FIXED: u32 = 0;
/// Historical pilot (member selects the registered family member).
pub const MODE_HISTORICAL: u32 = 1;
/// Human control (input required every tick).
pub const MODE_HUMAN: u32 = 2;

/// One engine slot (a worker owns exactly one lifecycle at a time; a
/// new init replaces the old run — the E5.0 ring's epoch bump is the
/// consumer-side guard).
#[derive(Default)]
pub struct EngineSlot {
    sim: Option<SimLoop>,
}

fn map_refusal(e: fs_flyer::Refusal) -> Refusal {
    Refusal {
        code: e.code,
        message: e.message,
        ranked_repairs: e.ranked_repairs,
    }
}

#[allow(clippy::too_many_arguments)]
fn spatial_wind(
    headwind_mps: f64,
    z0_m: f64,
    displacement_m: f64,
    reference_height_m: f64,
    sigma_mps: f64,
    length_m: f64,
    advection_mps: f64,
    correlation_times_s: &[f64],
) -> Result<SpatialWindSpec, Refusal> {
    if !(1..=fs_atmo::MAX_MODES).contains(&correlation_times_s.len()) {
        return Err(Refusal {
            code: "mode-count-invalid",
            message: format!(
                "{} modes outside [1, {}]",
                correlation_times_s.len(),
                fs_atmo::MAX_MODES
            ),
            ranked_repairs: vec![
                "supply one correlation time per mode within the admitted mode cap".into(),
            ],
        });
    }
    Ok(SpatialWindSpec {
        mean: fs_atmo::FlatSiteLogLaw {
            scenario_effective_z0_m: z0_m,
            displacement_height_m: displacement_m,
            reference_height_m,
            reference_speed_mps: headwind_mps,
        },
        spectrum: SpatialWindSpectrum::Analytic {
            sigma_mps,
            length_m,
        },
        advection_mps,
        correlation_times_s: correlation_times_s.to_vec(),
    })
}

fn not_initialized() -> String {
    refusal_envelope(&Refusal {
        code: "engine-not-initialized",
        message: "call init before step/state/digest".into(),
        ranked_repairs: vec!["engine_init(...) first".into()],
    })
}

fn checkpoint_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut encoded = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        encoded.push(HEX[(byte >> 4) as usize] as char);
        encoded.push(HEX[(byte & 0x0f) as usize] as char);
    }
    encoded
}

fn phase_word(phase: Phase) -> &'static str {
    match phase {
        Phase::OnRail => "on-rail",
        Phase::Airborne => "airborne",
        Phase::Ended(TerminalEvent::GroundContact) => "ended:ground-contact",
        Phase::Ended(TerminalEvent::RailEndWithoutLift) => "ended:rail-end-without-lift",
        Phase::Ended(TerminalEvent::MaxTicks) => "ended:max-ticks",
        Phase::Ended(TerminalEvent::EnvelopeExceeded) => "ended:envelope-exceeded",
        Phase::Ended(TerminalEvent::DamageModelUnavailable) => "ended:damage-model-unavailable",
    }
}

fn state_envelope(s: &SimStateOut, envelope_code: Option<&str>) -> String {
    let envelope_field = envelope_code.map_or(String::new(), |c| {
        format!(",\"envelope_refusal_code\":\"{}\"", json_escape(c))
    });
    format!(
        "{{\"ok\":{{\"tick\":{},\"phase\":\"{}\",\"x_m\":{},\"h_m\":{},\"u_mps\":{},\"w_mps\":{},\"q_rad_s\":{},\"theta_rad\":{},\"p_rad_s\":{},\"phi_rad\":{},\"r_rad_s\":{},\"psi_rad\":{},\"dc_rad\":{},\"warp_rad\":{},\"omega_prop_rad_s\":{},\"gust_w_mps\":{},\"assist_active\":{},\"assist_dc_rad\":{}{}}}}}",
        s.tick,
        phase_word(s.phase),
        s.x_m,
        s.h_m,
        s.u_mps,
        s.w_mps,
        s.q_rad_s,
        s.theta_rad,
        s.p_rad_s,
        s.phi_rad,
        s.r_rad_s,
        s.psi_rad,
        s.dc_rad,
        s.warp_rad,
        s.omega_prop_rad_s,
        s.gust_w_mps,
        s.assist_active,
        s.assist_dc_rad,
        envelope_field,
    )
}

/// The 1-second canonical self-test scenario golden — ONE value for
/// EVERY lane (bead guzez.7.2.1, closed 2026-08-21). The old per-lane
/// split was never FP contraction: the true cause was platform libm
/// reaching the tick path through `f64::acos` in the fs-airscrew
/// Prandtl tip/root factors and `f64::tanh` in fs-flyer ground-contact
/// friction; both are det::-routed now. Native (aarch64 debug +
/// release) and wasm (node debug + release) were verified bit-for-bit
/// at lane unification. Cross-lane identity remains REQUIRED.
/// Golden bump 2026-08-24 (bead frankensim-4pa2k): snapshot v2
/// appends simulated roll and heading to the chained payload.
/// Golden bump 2026-11-03: accepted local flow and transverse circulatory
/// lift change the equilibrated initial state. Measured with the native
/// canonical 120-tick scenario; the same golden remains required on wasm.
/// Golden bump 2026-11-29 (frankensim-zjdcm): reconciles post-Nov-3 fs-flyer
/// physics updates (3804f92c1e parasite-drag load point, routed through
/// det::hypot for cross-ISA/wasm identity; 9e376ece4e separated lift pressure
/// moments; a5bac2bf32 per-plane induced drag; 53e582cc45 shaft drivetrain;
/// e4f83eb61b live heave acceleration). Verified bit-identical across native
/// aarch64 debug/release and wasm32-in-node.
pub const SELFTEST_GOLDEN: &str =
    "a2a55cd6758167659dd68dae2e08bb3a7286951e08b8d6d0a8d0f8c66489e9d2";

/// Run the canonical 1-second scenario and compare against a golden
/// (the startup self-test core; the shipped entry uses
/// [`SELFTEST_GOLDEN`], the battery's falsifier passes a wrong one).
#[must_use]
pub fn selftest_against(golden: &str) -> String {
    let mut slot = EngineSlot::default();
    let init = slot.init(1903, 1.294, 11.0, MODE_FIXED, 0, 18.3, 120, false, false);
    if !init.starts_with("{\"ok\"") {
        return refusal_envelope(&Refusal {
            code: "determinism-selftest-failed",
            message: format!("canonical init refused: {init}"),
            ranked_repairs: vec!["the build is broken; do not trust results".into()],
        });
    }
    for _ in 0..120 {
        let s = slot.step(false, 0.0, 0.0);
        if !s.starts_with("{\"ok\"") {
            return refusal_envelope(&Refusal {
                code: "determinism-selftest-failed",
                message: format!("canonical step refused: {s}"),
                ranked_repairs: vec!["the build is broken; do not trust results".into()],
            });
        }
    }
    let d = slot.digest();
    let key = "\"digest\":\"";
    let digest = d
        .find(key)
        .map(|i| &d[i + key.len()..i + key.len() + 64])
        .unwrap_or("");
    if digest == golden {
        format!("{{\"ok\":{{\"digest\":\"{digest}\",\"matched\":true}}}}")
    } else {
        refusal_envelope(&Refusal {
            code: "determinism-selftest-failed",
            message: format!("canonical digest {digest} != golden {golden}"),
            ranked_repairs: vec![
                "show the determinism-failure badge; results are untrusted".into(),
                "a perturbed build or platform drift moved the physics".into(),
            ],
        })
    }
}

/// The shipped startup self-test (shared canonical golden).
#[must_use]
pub fn selftest() -> String {
    selftest_against(SELFTEST_GOLDEN)
}

impl EngineSlot {
    /// Initialize a lifecycle (replaces any prior run in this slot).
    /// Returns the init envelope: run intent id, tick-0 digest, trim.
    #[allow(clippy::too_many_arguments, clippy::fn_params_excessive_bools)]
    pub fn init(
        &mut self,
        seed: u64,
        rho_kg_m3: f64,
        headwind_mps: f64,
        mode: u32,
        member: u32,
        rail_length_m: f64,
        max_ticks: u64,
        assist: bool,
        catapult: bool,
    ) -> String {
        self.init_configured(
            seed,
            rho_kg_m3,
            headwind_mps,
            mode,
            member,
            rail_length_m,
            max_ticks,
            assist,
            catapult,
            None,
        )
    }

    /// Initialize explicit evolving spatial wind. `distributed` selects
    /// local wing/canard-strip and separate disk-center sampling; false
    /// selects CG sampling. The log-law reference speed is `headwind_mps`.
    /// Every spectral/mean/time parameter is supplied by the caller; the
    /// correlation-time count sets the number of modes. Native admissions
    /// and checkpoint versions pass through without a legacy-wind fallback.
    #[allow(clippy::too_many_arguments, clippy::fn_params_excessive_bools)]
    pub fn init_with_spatial_wind(
        &mut self,
        seed: u64,
        rho_kg_m3: f64,
        headwind_mps: f64,
        mode: u32,
        member: u32,
        rail_length_m: f64,
        max_ticks: u64,
        assist: bool,
        catapult: bool,
        distributed: bool,
        z0_m: f64,
        displacement_m: f64,
        reference_height_m: f64,
        sigma_mps: f64,
        length_m: f64,
        advection_mps: f64,
        correlation_times_s: &[f64],
    ) -> String {
        self.sim = None;
        let wind = match spatial_wind(
            headwind_mps,
            z0_m,
            displacement_m,
            reference_height_m,
            sigma_mps,
            length_m,
            advection_mps,
            correlation_times_s,
        ) {
            Ok(wind) => wind,
            Err(error) => return refusal_envelope(&error),
        };
        self.init_configured(
            seed,
            rho_kg_m3,
            headwind_mps,
            mode,
            member,
            rail_length_m,
            max_ticks,
            assist,
            catapult,
            Some((wind, distributed, None)),
        )
    }

    /// Initialize prescribed moist air through the shared material owner.
    /// Temperature [K], pressure [Pa] and liquid-relative humidity [0, 1]
    /// determine density before trim; no independent density is accepted.
    /// The complete gas is retained in the native V5 checkpoint. Existing
    /// incompressible, Reynolds-independent force laws remain unchanged.
    #[allow(clippy::too_many_arguments, clippy::fn_params_excessive_bools)]
    pub fn init_with_material_air(
        &mut self,
        seed: u64,
        temperature_k: f64,
        pressure_pa: f64,
        relative_humidity: f64,
        headwind_mps: f64,
        mode: u32,
        member: u32,
        rail_length_m: f64,
        max_ticks: u64,
        assist: bool,
        catapult: bool,
        distributed: bool,
        z0_m: f64,
        displacement_m: f64,
        reference_height_m: f64,
        sigma_mps: f64,
        length_m: f64,
        advection_mps: f64,
        correlation_times_s: &[f64],
    ) -> String {
        self.sim = None;
        let gas = match GasState::try_new_moist_air(temperature_k, pressure_pa, relative_humidity) {
            Ok(gas) => gas,
            Err(error) => return refusal_envelope(&Refusal {
                code: "material-atmosphere-invalid",
                message: error.to_string(),
                ranked_repairs: vec!["supply temperature, pressure and humidity inside the shared moist-air model's domain".into()],
            }),
        };
        let wind = match spatial_wind(
            headwind_mps,
            z0_m,
            displacement_m,
            reference_height_m,
            sigma_mps,
            length_m,
            advection_mps,
            correlation_times_s,
        ) {
            Ok(wind) => wind,
            Err(error) => return refusal_envelope(&error),
        };
        self.init_configured(
            seed,
            gas.density,
            headwind_mps,
            mode,
            member,
            rail_length_m,
            max_ticks,
            assist,
            catapult,
            Some((wind, distributed, Some(gas))),
        )
    }

    #[allow(clippy::too_many_arguments, clippy::fn_params_excessive_bools)]
    fn init_configured(
        &mut self,
        seed: u64,
        rho_kg_m3: f64,
        headwind_mps: f64,
        mode: u32,
        member: u32,
        rail_length_m: f64,
        max_ticks: u64,
        assist: bool,
        catapult: bool,
        wind: Option<(SpatialWindSpec, bool, Option<GasState>)>,
    ) -> String {
        // A failed replacement must never leave the previous lifecycle
        // checkpointable. Clear before validating the new request so every
        // init attempt is a hard generation boundary, not only successful
        // ones.
        self.sim = None;
        let pilot_mode = match mode {
            MODE_FIXED => PilotMode::FixedControls,
            MODE_HISTORICAL => PilotMode::Historical(member),
            MODE_HUMAN => PilotMode::Human,
            other => {
                return refusal_envelope(&Refusal {
                    code: "mode-invalid",
                    message: format!("mode word {other} not in {{0,1,2}}"),
                    ranked_repairs: vec!["0=fixed, 1=historical(member), 2=human".into()],
                });
            }
        };
        let spec = ScenarioSpec {
            seed,
            rho_kg_m3,
            headwind_mps,
            pilot_mode,
            // E5.3c: the ratified bounded assist (authority 0.3 of the
            // canard stop, HUD-flagged; historical parameter identity
            // is untouched — assist is scenario intent, not model).
            assist: assist.then_some(ASSIST_V1),
            // E5.4: the registered 1904 catapult tow (rail assist;
            // near-calm Huffman remains outside the coupled core's
            // admitted envelope — the run ends with a receipted
            // envelope exit, tracked at guzez.5.7.1).
            catapult: catapult.then_some(CATAPULT_1904_V1),
            rail_length_m,
            max_ticks,
        };
        let initialized = match wind {
            None => SimLoop::init(spec),
            Some((wind, false, None)) => SimLoop::init_with_spatial_wind(spec, wind),
            Some((wind, true, None)) => SimLoop::init_with_distributed_spatial_wind(spec, wind),
            Some((wind, false, Some(gas))) => {
                SimLoop::init_with_material_spatial_wind(spec, wind, gas)
            }
            Some((wind, true, Some(gas))) => {
                SimLoop::init_with_material_distributed_spatial_wind(spec, wind, gas)
            }
        };
        match initialized {
            Ok(sim) => {
                let out = format!(
                    "{{\"ok\":{{\"run_intent_id\":\"{}\",\"tick0_digest\":\"{}\",\"trim_v_mps\":{},\"trim_alpha_rad\":{},\"trim_dc_rad\":{},\"trim_omega_rad_s\":{}}}}}",
                    json_escape(&sim.run_intent_id),
                    json_escape(&sim.tick0().digest),
                    sim.tick0().trim.v_mps,
                    sim.tick0().trim.alpha_rad,
                    sim.tick0().trim.delta_canard_rad,
                    sim.tick0().trim.omega_prop_rad_s,
                );
                self.sim = Some(sim);
                out
            }
            Err(e) => refusal_envelope(&map_refusal(e)),
        }
    }

    /// One 120 Hz step. `has_input` gates whether (lever, warp) is a
    /// `ControlInput` (Human mode requires it every tick).
    pub fn step(&mut self, has_input: bool, lever_force_n: f64, warp_cmd_rad: f64) -> String {
        let Some(sim) = self.sim.as_mut() else {
            return not_initialized();
        };
        let input = has_input.then_some(ControlInput {
            lever_force_n,
            warp_cmd_rad,
        });
        match sim.step(input) {
            Ok(out) => {
                let code = matches!(out.phase, Phase::Ended(TerminalEvent::EnvelopeExceeded))
                    .then(|| sim.envelope_refusal().map_or("unknown", |r| r.code));
                state_envelope(&out, code)
            }
            Err(e) => refusal_envelope(&map_refusal(e)),
        }
    }

    /// The chained lifecycle digest (hex).
    pub fn digest(&self) -> String {
        self.sim.as_ref().map_or_else(not_initialized, |sim| {
            format!("{{\"ok\":{{\"digest\":\"{}\"}}}}", sim.digest_hex())
        })
    }

    /// Capture the exact live [`SimLoop`] state for browser transport.
    /// The caller owns persistence; this boundary only carries the
    /// self-authenticating checkpoint bytes bound to the active run intent.
    pub fn checkpoint(&self) -> String {
        let Some(sim) = self.sim.as_ref() else {
            return not_initialized();
        };
        match sim.save_checkpoint() {
            Ok(bytes) => format!(
                "{{\"ok\":{{\"run_intent_id\":\"{}\",\"checkpoint_hex\":\"{}\"}}}}",
                json_escape(&sim.run_intent_id),
                checkpoint_hex(&bytes)
            ),
            Err(e) => refusal_envelope(&map_refusal(e)),
        }
    }
}
