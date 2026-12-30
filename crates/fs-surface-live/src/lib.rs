//! Bindings for impact and nodal actuation of plate and membrane structures.
//! Native callers can bind an arbitrary [Instrument] via [Live::from_assembly].
//! The browser retains its `KitPiece` ABI and declarative presets, using the
//! same solver, contact law and pressure receiver.

pub use fs_vkplate::live::{ImpactInterface, Live, PIECES, SurfaceImpact};
pub use fs_vkplate::{Body, Instrument, Law, Mic, PlateSpec};
pub use fs_vkplate::materials::KitMaterials;

/// Preset drum heads keep their recording-fitted loss in the live kit until a
/// sourced film or edge loss exists, and say so (ruling 6533).
pub const FITTED_HEAD_LOSS_RECEIPT: &str = "head loss: FITTED (declared estimate; film and edge loss not yet sourced)";

/// The head-loss receipt of one live piece, for drums only (cymbal and hi-hat
/// loss is pexfp.372): FITTED on the preset heads, the stated-unknown receipt
/// on a card route that declared it, the remaining edge-loss receipt for a film
/// curve, and none for a sourced bending-viscosity law.
pub fn head_loss_receipt(piece: &str, materials: Option<&KitMaterials>) -> Option<&'static str> {
    if !matches!(piece, "kick" | "snare" | "snare-off" | "tom-12" | "tom-14") {
        return None;
    }
    match materials {
        None => Some(FITTED_HEAD_LOSS_RECEIPT),
        Some(m) if m.film_loss_is_stated_unknown() => Some(fs_vkplate::materials::FILM_LOSS_STATED_UNKNOWN_RECEIPT),
        Some(m) if m.has_film_loss_curve() => Some(fs_vkplate::materials::EDGE_LOSS_STATED_UNKNOWN_RECEIPT),
        Some(_) => None,
    }
}

/// Resolve the original packs once, then select the native head-film curve owner.
#[cfg(any(target_arch = "wasm32", test))]
fn film_loss_materials(surface_pack: &[u8], secondary_pack: &[u8], striker_pack: &[u8],
    temperature_axis: &str, temperature_k: f64, striker_volume_m3: f64,
    striker_tip_radius_m: f64, impact_loss_s_m: f64, frequency_axis: &str) -> Result<KitMaterials, String> {
    KitMaterials::from_packs_at_temperature(surface_pack, secondary_pack, striker_pack,
        temperature_axis, temperature_k, striker_volume_m3, striker_tip_radius_m, impact_loss_s_m)
        .and_then(|materials| materials.with_film_loss_curve(temperature_axis, frequency_axis, temperature_k))
}

/// Bounded ingress grammar only. The original card and shared material owner
/// admit coordinate meanings, duplicates, value domains and source coverage.
#[cfg(any(target_arch = "wasm32", test))]
fn held_coordinates(record: &str, role: &str) -> Result<Vec<(String, f64)>, String> {
    if record.len() > 4096 {
        return Err(format!("{role} material environment must fit within 4096 bytes"));
    }
    record.split_whitespace().map(|field| {
        let (axis, value) = field.split_once('=').ok_or_else(||
            format!("{role} material environment: expected AXIS=VALUE, got {field:?}"))?;
        let value = value.parse::<f64>().ok().filter(|value| value.is_finite()).ok_or_else(||
            format!("{role} material environment: {axis:?} needs a finite numeric value"))?;
        Ok((axis.into(), value))
    }).collect()
}

/// All browser material routes share the native source/environment owner.
/// Conditions belong to each solid card; they are independent of the gas record.
#[cfg(any(target_arch = "wasm32", test))]
fn environment_materials(surface_pack: &[u8], secondary_pack: &[u8], striker_pack: &[u8],
    temperature_axis: &str, temperature_k: f64, striker_volume_m3: f64,
    striker_tip_radius_m: f64, impact_loss_s_m: f64, environments: [&str; 3],
    loss_model: &str, frequency_axis: &str, frequency_hz: f64, angles_rad: [f64; 2]) -> Result<KitMaterials, String> {
    use fs_vkplate::materials::{temperature_frequency_point, temperature_point};
    let point = match loss_model {
        "kelvin-voigt-plane-stress" => temperature_frequency_point(
            temperature_axis, temperature_k, frequency_axis, frequency_hz)?,
        "preset" | "stated-unknown" | "generalized-maxwell" => temperature_point(temperature_axis, temperature_k)?,
        _ => return Err(format!("unknown material loss selection {loss_model:?}")),
    };
    let primary = held_coordinates(environments[0], "primary")?;
    let secondary = held_coordinates(environments[1], "secondary")?;
    let striker = held_coordinates(environments[2], "striker")?;
    let materials = KitMaterials::from_card_packs_with_held_environment(
        surface_pack, secondary_pack, striker_pack, &point, [&primary, &secondary, &striker],
        striker_volume_m3, striker_tip_radius_m, impact_loss_s_m)?;
    match loss_model {
        "kelvin-voigt-plane-stress" => materials.with_card_bending_viscosity(angles_rad),
        "generalized-maxwell" => materials.with_film_loss_curve(temperature_axis, frequency_axis, temperature_k),
        "stated-unknown" => materials.with_stated_unknown_film_loss(),
        _ => Ok(materials),
    }
}

/// A struck vessel from its own description ([fs_vkplate::vessel::Rig]), on the
/// described grid coarsened by `grid_scale`. The gas record says what fills and
/// surrounds it; without one that is the standard atmosphere. `slowest_clock_hz`
/// and `cavity_cutoff_hz` let a coarse grid step more slowly and follow fewer of
/// the standing waves inside; without them both are the description's.
#[cfg(any(target_arch = "wasm32", test))]
fn described_vessel(description: &str, grid_scale: f64, gas: Option<&str>, slowest_clock_hz: Option<f64>,
    cavity_cutoff_hz: Option<f64>) -> Result<Live, String> {
    if !grid_scale.is_finite() || grid_scale < 1.0 {
        return Err("the grid scale must be a number of at least 1".into());
    }
    let mut rig = fs_vkplate::vessel::Rig::parse(description)?;
    rig.vessel.grid *= grid_scale;
    if let Some(hz) = slowest_clock_hz { rig.slowest_clock_hz = hz; }
    if let (Some(own), Some(hz)) = (rig.vessel.cavity_cutoff_hz, cavity_cutoff_hz) { rig.vessel.cavity_cutoff_hz = Some(own.min(hz)); }
    let gas = match gas {
        Some(record) => fs_vkplate::live::gas_record(record)?,
        None => fs_vkplate::standard_gas(),
    };
    // Nobody behind this engine turns what a wall would send out into what a vessel that stands free does.
    let outside = rig.vessel.free_standing.then(|| rig.vessel.outside());
    let live = rig.live(gas)?;
    let live = match outside { Some(body) => live.heard_round(body)?, None => live };
    Ok(live.sleeping_when_quiet().folding_mirrors())
}

/// How closely the hi-hat's rims are solved while someone plays. On a closed-hat stroke this keeps every octave's
/// level within the scatter of the joint solve's own rim chatter, at a tenth of its time.
#[cfg(any(target_arch = "wasm32", test))]
const RIM_SWEEPS: fs_vkplate::ContactSweeps = fs_vkplate::ContactSweeps { most: 6, tolerance: 1e-3 };

/// A piece of the kit from the same assembly ([fs_vkplate::kit_cards]) an offline performance is solved on.
#[cfg(any(target_arch = "wasm32", test))]
fn carded_piece(name: &str, grid_scale: f64, strand_load_per_m: Option<f64>, striker: Option<Vec<f64>>, slowest_clock_hz: Option<f64>,
    air_modes_across: Option<f64>, head_tensions: Option<Vec<f64>>, solid: Option<Vec<f64>>, short_waves: Option<Vec<f64>>) -> Result<Live, String> {
    let striker = striker.map(|s| s.try_into().map_err(|_| "a striker is five numbers".to_string())).transpose()?;
    let head_tensions = head_tensions.map(|t| t.try_into().map_err(|_| "a drum's heads have two tensions".to_string())).transpose()?;
    let solid = solid.map(|s| fs_vkplate::materials::ThinSolid::from_numbers(&s)).transpose()?;
    let short_waves = short_waves.map(|w| match w[..] {
        [scale, hz] => Ok((scale, hz)),
        _ => Err("short waves are two numbers: the scale of the grid they come from and the highest frequency".to_string()),
    }).transpose()?;
    // Two rims pressed together have dozens of small contacts rubbing at once; swept, they keep up with the music.
    let sweeps = (name == "hihat").then_some(RIM_SWEEPS);
    let setup = fs_vkplate::kit_cards::Setup { strand_load_per_m, striker, slowest_clock_hz, air_modes_across, sweeps, head_tensions, solid, short_waves, ..Default::default() };
    fs_vkplate::kit_cards::playable(name, grid_scale, &setup)
}

/// The same with everything the player has set on it in the words of a performance's score: a line each, the setting's
/// name, a tab, its value ([fs_vkplate::kit_cards::Setup::read]). A row it does not know is refused, never passed over.
#[cfg(any(target_arch = "wasm32", test))]
fn piece_as_set(name: &str, grid_scale: f64, rows: &str) -> Result<Live, String> {
    let mut setup = fs_vkplate::kit_cards::Setup { sweeps: (name == "hihat").then_some(RIM_SWEEPS), ..Default::default() };
    for row in rows.lines().filter(|row| !row.trim().is_empty()) {
        let (setting, value) = row.split_once('\t').ok_or_else(|| format!("{row:?} is not a setting and its value"))?;
        if !setup.read(setting.trim(), value.trim())? { return Err(format!("no such setting: {row:?}")); }
    }
    fs_vkplate::kit_cards::playable(name, grid_scale, &setup)
}

/// Heat in the sheets themselves and in what holds their edges: bending (at most one of curvature viscosity and a
/// Maxwell film a body) and the share of a film's pull that a yielding edge keeps. Exclude support, contact and air losses.
#[cfg(any(target_arch = "wasm32", test))]
fn material_bending_loss_j(live: &Live) -> f64 {
    live.ins
        .bodies
        .iter()
        .map(|body| body.bending_loss_dissipated_j() + body.film_heat_j() + body.edge_heat_j())
        .sum()
}

#[cfg(target_arch = "wasm32")]
mod wasm {
    use super::*;
    use wasm_bindgen::prelude::*;

    #[wasm_bindgen]
    pub struct KitPiece {
        live: Live,
        scale: f64,
    }

    #[wasm_bindgen]
    impl KitPiece {
        /// `piece` is one of `pieces()`. `grid_scale` coarsens the offline grid.
        #[wasm_bindgen(constructor)]
        pub fn new(piece: &str, grid_scale: f64) -> Result<KitPiece, JsError> {
            Live::new(piece, grid_scale).map(|live| KitPiece { live, scale: grid_scale }).map_err(|e| JsError::new(&e))
        }
        /// A struck vessel from the text of its description file. `setPedalForce`
        /// presses its pad onto the film, if the description has one. The gas
        /// record (`T_K P_Pa RH`) is optional: the standard atmosphere. A coarse
        /// grid may step at 12, 16 or 24 kHz (`slowest_clock_hz`) and follow the
        /// standing waves inside only up to `cavity_cutoff_hz`.
        #[wasm_bindgen(js_name = fromDescription)]
        pub fn from_description(description: &str, grid_scale: f64, gas_record: Option<String>, slowest_clock_hz: Option<f64>,
            cavity_cutoff_hz: Option<f64>) -> Result<KitPiece, JsError> {
            described_vessel(description, grid_scale, gas_record.as_deref(), slowest_clock_hz, cavity_cutoff_hz)
                .map(|live| KitPiece { live, scale: grid_scale })
                .map_err(|e| JsError::new(&e))
        }
        /// A piece of the kit on its sourced cards, as a rendered performance has it. `strand_load_per_m`
        /// is how hard the strainer presses each strand [N/m]; `striker` is the other end of the stick or
        /// beater: mass [kg], `K`, `alpha`, `mu` of its contact law and the radius of its patch [m]. A coarse
        /// grid may step at 12, 16 or 24 kHz (`slowest_clock_hz`) and follow a drum's standing air waves only
        /// up to `air_modes_across` (`fs_vkplate::kit_cards::AIR_MODES_ACROSS` in a performance).
        /// `head_tensions` are what a drum's struck head and its other head are tuned to [N/m]. `solid` draws
        /// its heads and wires, or a cymbal, from another solid at the same thickness: Young's modulus [Pa],
        /// Poisson's ratio, density [kg/m^3] and loss tangent (`fs_vkplate::materials::ThinSolid`).
        /// `short_waves` keeps a single cymbal's waves that its grid cannot carry: the scale of the finer
        /// grid whose modes they are and the highest frequency [Hz] (`fs_vkplate::short_waves`).
        #[wasm_bindgen(js_name = fromCards)]
        pub fn from_cards(piece: &str, grid_scale: f64, strand_load_per_m: Option<f64>, striker: Option<Vec<f64>>,
            slowest_clock_hz: Option<f64>, air_modes_across: Option<f64>, head_tensions: Option<Vec<f64>>,
            solid: Option<Vec<f64>>, short_waves: Option<Vec<f64>>) -> Result<KitPiece, JsError> {
            carded_piece(piece, grid_scale, strand_load_per_m, striker, slowest_clock_hz, air_modes_across, head_tensions, solid, short_waves)
                .map(|live| KitPiece { live, scale: grid_scale })
                .map_err(|e| JsError::new(&e))
        }
        /// The same piece with everything the player has set on it, in the rows of a performance's score: a line each,
        /// the setting's name, a tab, its value (`heads`, `lugs`, `stretch`, `frame`, `pillow`, `strand-load`, `clock` and
        /// the rest of `fs_vkplate::kit_cards::Setup::read`).
        #[wasm_bindgen(js_name = fromSettings)]
        pub fn from_settings(piece: &str, grid_scale: f64, rows: &str) -> Result<KitPiece, JsError> {
            piece_as_set(piece, grid_scale, rows).map(|live| KitPiece { live, scale: grid_scale }).map_err(|e| JsError::new(&e))
        }
        /// One shared pair of hi-hat cymbals, settled under the declared downward
        /// initial pedal force [N]. Open, closed and foot events can share its motion.
        #[wasm_bindgen(js_name = withHiHatPedal)]
        pub fn with_hihat_pedal(grid_scale: f64, initial_pedal_n: f64) -> Result<KitPiece, JsError> {
            Live::with_hihat_pedal(grid_scale, initial_pedal_n)
                .map(|live| KitPiece { live, scale: grid_scale })
                .map_err(|e| JsError::new(&e))
        }
        /// Use the shared material gas grammar: `T P RH`, or
        /// `mixture T P mole|mass COUNT SPECIES FRACTION ...` (SI units).
        #[wasm_bindgen(js_name = withGas)]
        pub fn with_gas(piece: &str, grid_scale: f64, gas_record: &str) -> Result<KitPiece, JsError> {
            Live::with_gas_record(piece, grid_scale, gas_record)
                .map(|live| KitPiece { live, scale: grid_scale })
                .map_err(|e| JsError::new(&e))
        }
        /// Canonical species, NASA-9 and transport material packs. The packet
        /// is shared by all native physics consumers; no browser gas law.
        #[wasm_bindgen(js_name = withGasSources)]
        pub fn with_gas_sources(piece: &str, grid_scale: f64, gas_record: &str,
            bytes: &[u8], lengths: &[u32], water_species: &str, phase: &str) -> Result<KitPiece, JsError> {
            Live::with_gas_source_packet(piece, grid_scale, gas_record, bytes, lengths,
                water_species, phase, None)
                .map(|live| KitPiece { live, scale: grid_scale })
                .map_err(|e| JsError::new(&e))
        }
        /// Canonical material-card packs for both surfaces and a spherical
        /// impactor. Mass, elasticity and Hertz stiffness follow the resolved
        /// data; preset support/rim/wire laws remain independent estimates, and
        /// cymbals keep their preset T60. Drum heads refuse here: their film
        /// loss needs a sourced or stated-unknown route below.
        #[wasm_bindgen(js_name = withMaterials)]
        pub fn with_materials(piece: &str, grid_scale: f64, gas_record: &str,
            surface_pack: &[u8], secondary_pack: &[u8], striker_pack: &[u8],
            temperature_axis: &str, temperature_k: f64, striker_volume_m3: f64,
            striker_tip_radius_m: f64, impact_loss_s_m: f64) -> Result<KitPiece, JsError> {
            let materials = KitMaterials::from_packs_at_temperature(surface_pack, secondary_pack, striker_pack,
                temperature_axis, temperature_k, striker_volume_m3, striker_tip_radius_m, impact_loss_s_m)
                .map_err(|e| JsError::new(&e))?;
            Live::with_materials_record(piece, grid_scale, gas_record, materials)
                .map(|live| KitPiece { live, scale: grid_scale })
                .map_err(|e| JsError::new(&e))
        }
        /// Explicit source-curvature-loss route. Its distinct export prevents
        /// an older WASM binary from silently ignoring the loss selection.
        #[wasm_bindgen(js_name = withMaterialBendingLoss)]
        pub fn with_material_bending_loss(piece: &str, grid_scale: f64, gas_record: &str,
            surface_pack: &[u8], secondary_pack: &[u8], striker_pack: &[u8],
            temperature_axis: &str, temperature_k: f64, striker_volume_m3: f64,
            striker_tip_radius_m: f64, impact_loss_s_m: f64, frequency_axis: &str,
            frequency_hz: f64, primary_angle_rad: f64, secondary_angle_rad: f64) -> Result<KitPiece, JsError> {
            let materials = KitMaterials::from_packs_with_bending_loss(surface_pack, secondary_pack, striker_pack,
                temperature_axis, temperature_k, striker_volume_m3, striker_tip_radius_m, impact_loss_s_m,
                frequency_axis, frequency_hz, [primary_angle_rad, secondary_angle_rad])
                .map_err(|e| JsError::new(&e))?;
            Live::with_materials_record(piece, grid_scale, gas_record, materials)
                .map(|live| KitPiece { live, scale: grid_scale })
                .map_err(|e| JsError::new(&e))
        }
        /// Head-film loss from each original card's loss_tangent_tensile curve.
        /// The native owner admits the source band and temperature, fits its
        /// generalized-Maxwell law and retains the remaining edge-loss unknown.
        #[wasm_bindgen(js_name = withMaterialFilmLossCurve)]
        pub fn with_material_film_loss_curve(piece: &str, grid_scale: f64, gas_record: &str,
            surface_pack: &[u8], secondary_pack: &[u8], striker_pack: &[u8],
            temperature_axis: &str, temperature_k: f64, striker_volume_m3: f64,
            striker_tip_radius_m: f64, impact_loss_s_m: f64, frequency_axis: &str) -> Result<KitPiece, JsError> {
            let materials = film_loss_materials(surface_pack, secondary_pack, striker_pack,
                temperature_axis, temperature_k, striker_volume_m3, striker_tip_radius_m, impact_loss_s_m,
                frequency_axis).map_err(|e| JsError::new(&e))?;
            Live::with_materials_record(piece, grid_scale, gas_record, materials)
                .map(|live| KitPiece { live, scale: grid_scale })
                .map_err(|e| JsError::new(&e))
        }
        /// The same source-bound film loss with an independently sourced gas.
        #[wasm_bindgen(js_name = withMaterialFilmLossCurveAndGasSources)]
        pub fn with_material_film_loss_curve_and_gas_sources(piece: &str, grid_scale: f64, gas_record: &str,
            surface_pack: &[u8], secondary_pack: &[u8], striker_pack: &[u8],
            temperature_axis: &str, temperature_k: f64, striker_volume_m3: f64,
            striker_tip_radius_m: f64, impact_loss_s_m: f64, frequency_axis: &str,
            gas_bytes: &[u8], gas_lengths: &[u32], water_species: &str, phase: &str) -> Result<KitPiece, JsError> {
            let materials = film_loss_materials(surface_pack, secondary_pack, striker_pack,
                temperature_axis, temperature_k, striker_volume_m3, striker_tip_radius_m, impact_loss_s_m,
                frequency_axis).map_err(|e| JsError::new(&e))?;
            Live::with_gas_source_packet(piece, grid_scale, gas_record, gas_bytes, gas_lengths,
                water_species, phase, Some(materials))
                .map(|live| KitPiece { live, scale: grid_scale })
                .map_err(|e| JsError::new(&e))
        }
        /// Material cards whose head films make no loss claim, with that loss
        /// declared a stated unknown entered as 0 (`materials::FILM_LOSS_STATED_UNKNOWN_RECEIPT`
        /// rides in `info`). Without this or a sourced bending loss, drums refuse.
        #[wasm_bindgen(js_name = withMaterialsStatedUnknownFilmLoss)]
        pub fn with_materials_stated_unknown_film_loss(piece: &str, grid_scale: f64, gas_record: &str,
            surface_pack: &[u8], secondary_pack: &[u8], striker_pack: &[u8],
            temperature_axis: &str, temperature_k: f64, striker_volume_m3: f64,
            striker_tip_radius_m: f64, impact_loss_s_m: f64) -> Result<KitPiece, JsError> {
            let materials = KitMaterials::from_packs_at_temperature(surface_pack, secondary_pack, striker_pack,
                temperature_axis, temperature_k, striker_volume_m3, striker_tip_radius_m, impact_loss_s_m)
                .and_then(KitMaterials::with_stated_unknown_film_loss)
                .map_err(|e| JsError::new(&e))?;
            Live::with_materials_record(piece, grid_scale, gas_record, materials)
                .map(|live| KitPiece { live, scale: grid_scale })
                .map_err(|e| JsError::new(&e))
        }
        /// The same declaration with an independently sourced atmosphere.
        #[wasm_bindgen(js_name = withMaterialsStatedUnknownFilmLossAndGasSources)]
        pub fn with_materials_stated_unknown_film_loss_and_gas_sources(piece: &str, grid_scale: f64, gas_record: &str,
            surface_pack: &[u8], secondary_pack: &[u8], striker_pack: &[u8],
            temperature_axis: &str, temperature_k: f64, striker_volume_m3: f64,
            striker_tip_radius_m: f64, impact_loss_s_m: f64,
            gas_bytes: &[u8], gas_lengths: &[u32], water_species: &str, phase: &str) -> Result<KitPiece, JsError> {
            let materials = KitMaterials::from_packs_at_temperature(surface_pack, secondary_pack, striker_pack,
                temperature_axis, temperature_k, striker_volume_m3, striker_tip_radius_m, impact_loss_s_m)
                .and_then(KitMaterials::with_stated_unknown_film_loss)
                .map_err(|e| JsError::new(&e))?;
            Live::with_gas_source_packet(piece, grid_scale, gas_record, gas_bytes, gas_lengths,
                water_species, phase, Some(materials))
                .map(|live| KitPiece { live, scale: grid_scale })
                .map_err(|e| JsError::new(&e))
        }
        /// Independently sourced solids and atmosphere in the same trajectory.
        #[wasm_bindgen(js_name = withMaterialsAndGasSources)]
        pub fn with_materials_and_gas_sources(piece: &str, grid_scale: f64, gas_record: &str,
            surface_pack: &[u8], secondary_pack: &[u8], striker_pack: &[u8],
            temperature_axis: &str, temperature_k: f64, striker_volume_m3: f64,
            striker_tip_radius_m: f64, impact_loss_s_m: f64,
            gas_bytes: &[u8], gas_lengths: &[u32], water_species: &str, phase: &str) -> Result<KitPiece, JsError> {
            let materials = KitMaterials::from_packs_at_temperature(surface_pack, secondary_pack, striker_pack,
                temperature_axis, temperature_k, striker_volume_m3, striker_tip_radius_m, impact_loss_s_m)
                .map_err(|e| JsError::new(&e))?;
            Live::with_gas_source_packet(piece, grid_scale, gas_record, gas_bytes, gas_lengths,
                water_species, phase, Some(materials))
                .map(|live| KitPiece { live, scale: grid_scale })
                .map_err(|e| JsError::new(&e))
        }
        /// Source viscosity and source atmosphere compose without restoring
        /// preset structural damping or replacing either material selection.
        #[wasm_bindgen(js_name = withMaterialBendingLossAndGasSources)]
        pub fn with_material_bending_loss_and_gas_sources(piece: &str, grid_scale: f64, gas_record: &str,
            surface_pack: &[u8], secondary_pack: &[u8], striker_pack: &[u8],
            temperature_axis: &str, temperature_k: f64, striker_volume_m3: f64,
            striker_tip_radius_m: f64, impact_loss_s_m: f64, frequency_axis: &str,
            frequency_hz: f64, primary_angle_rad: f64, secondary_angle_rad: f64,
            gas_bytes: &[u8], gas_lengths: &[u32], water_species: &str, phase: &str) -> Result<KitPiece, JsError> {
            let materials = KitMaterials::from_packs_with_bending_loss(surface_pack, secondary_pack, striker_pack,
                temperature_axis, temperature_k, striker_volume_m3, striker_tip_radius_m, impact_loss_s_m,
                frequency_axis, frequency_hz, [primary_angle_rad, secondary_angle_rad])
                .map_err(|e| JsError::new(&e))?;
            Live::with_gas_source_packet(piece, grid_scale, gas_record, gas_bytes, gas_lengths,
                water_species, phase, Some(materials))
                .map(|live| KitPiece { live, scale: grid_scale })
                .map_err(|e| JsError::new(&e))
        }
        /// Complete per-solid held environments, with any explicit native loss
        /// selection. A distinct export makes an older binary refuse new inputs.
        #[wasm_bindgen(js_name = withMaterialEnvironment)]
        pub fn with_material_environment(piece: &str, grid_scale: f64, gas_record: &str,
            surface_pack: &[u8], secondary_pack: &[u8], striker_pack: &[u8],
            temperature_axis: &str, temperature_k: f64, striker_volume_m3: f64,
            striker_tip_radius_m: f64, impact_loss_s_m: f64,
            primary_environment: &str, secondary_environment: &str, striker_environment: &str,
            loss_model: &str, frequency_axis: &str, frequency_hz: f64,
            primary_angle_rad: f64, secondary_angle_rad: f64) -> Result<KitPiece, JsError> {
            let materials = environment_materials(surface_pack, secondary_pack, striker_pack,
                temperature_axis, temperature_k, striker_volume_m3, striker_tip_radius_m, impact_loss_s_m,
                [primary_environment, secondary_environment, striker_environment], loss_model,
                frequency_axis, frequency_hz, [primary_angle_rad, secondary_angle_rad])
                .map_err(|e| JsError::new(&e))?;
            Live::with_materials_record(piece, grid_scale, gas_record, materials)
                .map(|live| KitPiece { live, scale: grid_scale })
                .map_err(|e| JsError::new(&e))
        }
        /// The same solid source conditions with independently sourced gas cards.
        #[wasm_bindgen(js_name = withMaterialEnvironmentAndGasSources)]
        pub fn with_material_environment_and_gas_sources(piece: &str, grid_scale: f64, gas_record: &str,
            surface_pack: &[u8], secondary_pack: &[u8], striker_pack: &[u8],
            temperature_axis: &str, temperature_k: f64, striker_volume_m3: f64,
            striker_tip_radius_m: f64, impact_loss_s_m: f64,
            primary_environment: &str, secondary_environment: &str, striker_environment: &str,
            loss_model: &str, frequency_axis: &str, frequency_hz: f64,
            primary_angle_rad: f64, secondary_angle_rad: f64,
            gas_bytes: &[u8], gas_lengths: &[u32], water_species: &str, phase: &str) -> Result<KitPiece, JsError> {
            let materials = environment_materials(surface_pack, secondary_pack, striker_pack,
                temperature_axis, temperature_k, striker_volume_m3, striker_tip_radius_m, impact_loss_s_m,
                [primary_environment, secondary_environment, striker_environment], loss_model,
                frequency_axis, frequency_hz, [primary_angle_rad, secondary_angle_rad])
                .map_err(|e| JsError::new(&e))?;
            Live::with_gas_source_packet(piece, grid_scale, gas_record, gas_bytes, gas_lengths,
                water_species, phase, Some(materials))
                .map(|live| KitPiece { live, scale: grid_scale })
                .map_err(|e| JsError::new(&e))
        }
        /// A second piece in exactly this one's state: it renders the same samples as this one would.
        /// Building a snare or a hi-hat is almost all its settle, so a copy is far cheaper than `new`.
        pub fn copy(&self) -> KitPiece {
            KitPiece { live: self.live.clone(), scale: self.scale }
        }
        /// Settle the initial pedal load on a source-resolved shared hi-hat.
        /// Only valid before its first strike; refusal preserves the original state.
        #[wasm_bindgen(js_name = prepareHiHatPedal)]
        pub fn prepare_hihat_pedal(&mut self, initial_pedal_n: f64) -> Result<(), JsError> {
            self.live.prepare_hihat_pedal(initial_pedal_n).map_err(|e| JsError::new(&e))
        }
        /// Strike at (x, y) metres from the centre of the playing surface at `speed` m/s.
        pub fn strike(&mut self, x: f64, y: f64, speed: f64) {
            self.live.strike(x, y, speed);
        }
        /// Another thing that can land on this piece, beside the one it was described with: mass [kg], k, alpha and mu of
        /// F = k d^alpha (1 + mu d') in SI units, the radius of its face [m] and, for soft matter that lands side on, its
        /// density [kg/m^3], radius and length [m]. Returns the number by which `strikeBy` knows it.
        #[wasm_bindgen(js_name = addStriker)]
        pub fn add_striker(&mut self, values: Vec<f64>) -> Result<usize, JsError> {
            fs_vkplate::live::Striker::from_numbers(&values).and_then(|s| self.live.add_striker(s)).map_err(|e| JsError::new(&e))
        }
        /// `strike` with what `addStriker` numbered.
        #[wasm_bindgen(js_name = strikeBy)]
        pub fn strike_by(&mut self, kind: usize, x: f64, y: f64, speed: f64) -> Result<(), JsError> {
            self.live.strike_by(kind, x, y, speed).map_err(|e| JsError::new(&e))
        }
        /// Downward pedal force [N], with an explicit transition duration [s].
        /// This moves the shared hi-hat rod; it does not truncate emitted audio.
        #[wasm_bindgen(js_name = setPedalForce)]
        pub fn set_pedal_force(&mut self, force_n: f64, transition_seconds: f64) -> Result<(), JsError> {
            self.live.set_hihat_pedal(force_n, transition_seconds).map_err(|e| JsError::new(&e))
        }
        /// The next `frames` samples at 48 kHz: microphone pressure [Pa] times `gain`.
        pub fn render(&mut self, frames: usize, gain: f64) -> Result<Vec<f32>, JsError> {
            let mut v = vec![0.0f32; frames];
            self.live.try_render(&mut v, gain)
                .map_err(|e| JsError::new(&format!("surface step refused: {e}")))?;
            Ok(v)
        }
        pub fn asleep(&self) -> bool {
            self.live.asleep()
        }
        /// Cumulative material bending heat [J] from viscosity or a Maxwell film.
        /// Contact, support and gas losses are separate.
        #[wasm_bindgen(js_name = bendingLossJ)]
        pub fn bending_loss_j(&self) -> f64 {
            material_bending_loss_j(&self.live)
        }
        pub fn radius(&self) -> f64 {
            self.live.radius
        }
        #[wasm_bindgen(js_name = surfaceXY)]
        pub fn surface_xy(&self) -> Vec<f32> {
            self.live.surface_xy()
        }
        #[wasm_bindgen(js_name = surfaceH)]
        pub fn surface_h(&self) -> f64 {
            self.live.surface_h()
        }
        /// Transverse velocity of each surface node [m/s] (same order as `surfaceXY`).
        pub fn velocity(&self) -> Vec<f32> {
            self.live.surface_velocity()
        }
        pub fn displacement(&self) -> Vec<f32> {
            self.live.surface_displacement()
        }
        fn body(&self, index: usize) -> Result<usize, JsError> {
            if index < self.live.ins.bodies.len() { Ok(index) } else { Err(JsError::new(&format!("no body {index}; see info()"))) }
        }
        /// Node positions of body `index` in the order of `info().bodies` (x, y pairs [m] from its centre):
        /// the lower of two plates, a second film, whatever else moves beside the struck surface.
        #[wasm_bindgen(js_name = bodyXY)]
        pub fn body_xy(&self, index: usize) -> Result<Vec<f32>, JsError> {
            Ok(self.live.body_xy(self.body(index)?))
        }
        /// Transverse displacement of each node of body `index` [m], in the order of `bodyXY`.
        #[wasm_bindgen(js_name = bodyDisplacement)]
        pub fn body_displacement(&self, index: usize) -> Result<Vec<f32>, JsError> {
            Ok(self.live.body_displacement(self.body(index)?))
        }
        /// Transverse velocity of each node of body `index` [m/s], in the order of `bodyXY`.
        #[wasm_bindgen(js_name = bodyVelocity)]
        pub fn body_velocity(&self, index: usize) -> Result<Vec<f32>, JsError> {
            Ok(self.live.body_velocity(self.body(index)?))
        }
        /// Kinetic energy of the piece after the last block [J].
        pub fn kinetic(&self) -> f64 {
            self.live.kinetic
        }
        /// Largest stick (or beater) force during the last block [N].
        pub fn force(&self) -> f64 {
            self.live.force
        }
        /// JSON: name, grid scale, surface radius and node count, every body's name, nodes, grid spacing `h` [m] and
        /// `facing` (the side its displacement counts towards, along the piece's axis),
        /// and a drum's head-loss receipt (`headLoss`, including unknown edge loss with a film curve).
        pub fn info(&self) -> String {
            let b: Vec<String> = self.live.ins.bodies.iter()
                .map(|b| format!("{{\"name\":\"{}\",\"nodes\":{},\"h\":{},\"facing\":{}}}", b.name, b.n, b.h, b.facing)).collect();
            format!(
                "{{\"piece\":\"{}\",\"gridScale\":{},\"radius\":{},\"surfaceNodes\":{},\"h\":{},\"rate\":{},\"gas\":{{\"temperatureK\":{},\"pressurePa\":{},\"densityKgM3\":{},\"soundSpeedMps\":{},\"sourceSpecies\":{}}},\"materials\":{},\"headLoss\":{},\"bodies\":[{}]}}",
                self.live.name, self.scale, self.live.radius, self.live.surface_xy().len() / 2, self.live.surface_h(), self.live.ins.rate,
                self.live.ins.gas().temperature, self.live.ins.gas().pressure,
                self.live.ins.gas().density, self.live.ins.gas().sound_speed,
                self.live.gas_source_species(),
                self.live.ins.materials().map_or_else(|| "null".into(), KitMaterials::info_json),
                // The receipts are fixed ASCII constants without quotes or backslashes.
                head_loss_receipt(&self.live.name, self.live.ins.materials()).map_or_else(|| "null".into(), |r| format!("\"{r}\"")),
                b.join(",")
            )
        }
    }

    /// The kit's piece names, JSON array.
    #[wasm_bindgen]
    pub fn pieces() -> String {
        format!("[{}]", PIECES.iter().map(|p| format!("\"{p}\"")).collect::<Vec<_>>().join(","))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HEAD_FILM: &[u8] =
        include_bytes!("../../fs-vkplate/packs/head-film-pet-mylar-dupont-matsuzawa1959.fsmatpk");
    const HICKORY: &[u8] = include_bytes!("../../fs-vkplate/packs/stick-hickory-shagbark-fpl-gtr282.fsmatpk");
    /// The hickory card gives the wood's density at 12 % moisture and at no other.
    const DRY_STICK: [&str; 3] = ["", "", "moisture_content=0.12"];

    #[test]
    fn preset_drums_label_their_fitted_head_loss_and_a_card_route_states_its_own() {
        for piece in PIECES {
            let drum = !matches!(piece, "hihat" | "hihat-closed" | "hihat-open" | "crash" | "ride");
            assert_eq!(head_loss_receipt(piece, None), drum.then_some(FITTED_HEAD_LOSS_RECEIPT), "{piece}");
        }
        let cards = environment_materials(HEAD_FILM, &[], HICKORY, "T", 293.15, 9e-6, 0.005, 0.05,
            DRY_STICK, "preset", "frequency", 1000.0, [0.0; 2]).unwrap();
        assert_eq!(head_loss_receipt("tom-12", Some(&cards)), None);
        let declared = cards.with_stated_unknown_film_loss().unwrap();
        assert_eq!(
            head_loss_receipt("tom-12", Some(&declared)),
            Some(fs_vkplate::materials::FILM_LOSS_STATED_UNKNOWN_RECEIPT)
        );
        assert_eq!(head_loss_receipt("crash", Some(&declared)), None);
    }

    #[test]
    fn a_described_vessel_sounds_and_its_pad_shortens_the_ring() {
        let text = include_str!("../../../data/instruments/descriptions/drums/bongo-hembra.tsv");
        // Pressure energy between 100 and 200 ms after one stroke.
        let late = |pad_n: f64| {
            let mut live = described_vessel(text, 2.0, None, None, None).unwrap();
            live.set_hihat_pedal(pad_n, 0.004).unwrap();
            live.render(&mut [0.0; 2400], 1.0);
            live.strike(0.8 * live.radius, 0.0, 3.0);
            let mut out = [0.0f32; 9600];
            live.render(&mut out, 1.0);
            assert!(out.iter().all(|p| p.is_finite()) && out.iter().any(|p| p.abs() > 0.01));
            out[4800..].iter().map(|p| f64::from(p * p)).sum::<f64>()
        };
        let (free, held) = (late(0.0), late(5.0));
        assert!(held < 0.25 * free, "free {free:e}, held {held:e}");
        for scale in [0.5, 0.0, f64::NAN] {
            assert!(described_vessel(text, scale, None, None, None).is_err());
        }
        assert!(described_vessel("", 2.0, None, None, None).is_err());
    }

    #[test]
    fn settings_in_words_give_the_same_solve_as_settings_in_numbers() {
        let mut spoken = piece_as_set("tom-12", 4.0, "clock\t12000\nair-reach\t5\nheads\t1886, 1848\n\nstriker\t0.04,1.35e10,2.5,0.3,0.004").unwrap();
        let mut given = carded_piece("tom-12", 4.0, None, Some(vec![0.04, 1.35e10, 2.5, 0.3, 0.004]), Some(12_000.0), Some(5.0), Some(vec![1886.0, 1848.0]), None, None).unwrap();
        let (mut a, mut b) = (vec![0.0_f32; 2_048], vec![0.0_f32; 2_048]);
        for (live, block) in [(&mut spoken, &mut a), (&mut given, &mut b)] {
            live.strike(0.2 * live.radius, 0.0, 3.0);
            live.render(block, 1.0);
        }
        assert!(a.iter().any(|v| v.abs() > 1e-3));
        assert_eq!(a, b);
        // What moves the drum's rims and holds its pillow has to reach the solve: a frame changes the sound.
        let mut framed = piece_as_set("tom-12", 4.0, "clock\t12000\nair-reach\t5\nheads\t1886,1848\nstriker\t0.04,1.35e10,2.5,0.3,0.004\nframe\t3.4,0.129,12,0.1").unwrap();
        framed.strike(0.2 * framed.radius, 0.0, 3.0);
        framed.render(&mut b, 1.0);
        assert_ne!(a, b);
        for wrong in ["tightness\t3", "clock 12000", "heads\t1886", "pillow\t0.05", "frame\t1,2,3", "stretch\tsome", "striker\t0.04,-1,2.5,0.3,0.004"] {
            assert!(piece_as_set("tom-12", 4.0, wrong).is_err(), "{wrong:?}");
        }
    }

    #[test]
    fn a_plate_on_a_coarse_grid_answers_a_blow_with_its_short_waves_too() {
        // Pressure energy in the first 50 ms: whole, and by second differences, which weigh what lies high.
        let sent = |scale: f64, short_waves: Option<Vec<f64>>| {
            let mut live = carded_piece("ride", scale, None, None, Some(48_000.0), None, None, None, short_waves).unwrap();
            live.strike(0.6 * live.radius, 0.0, 1.0);
            let mut out = [0.0f32; 2400];
            live.render(&mut out, 1.0);
            assert!(out.iter().all(|p| p.is_finite()) && out.iter().any(|p| p.abs() > 0.01));
            [
                out.iter().map(|p| f64::from(*p).powi(2)).sum::<f64>(),
                out.windows(3).map(|p| f64::from(p[0] - 2.0 * p[1] + p[2]).powi(2)).sum::<f64>(),
            ]
        };
        // What a grid more than twice as fine sends, the coarse one misses by much alone and by little with its short waves.
        let (fine, grid, both) = (sent(2.0, None), sent(4.5, None), sent(4.5, Some(vec![2.0, 9_000.0])));
        let off = |x: [f64; 2]| [0, 1].map(|k| 10.0 * (x[k] / fine[k]).log10());
        let (alone, with) = (off(grid), off(both));
        assert!(alone[0] < -4.0 && with[0].abs() < 1.5, "whole: the grid alone {alone:?} dB, with its short waves {with:?} dB");
        assert!(alone[1] < -9.0 && with[1].abs() < 0.5 * alone[1].abs(), "high: the grid alone {alone:?} dB, with its short waves {with:?} dB");
        for wrong in [vec![], vec![2.5], vec![6.0, 14_000.0], vec![2.5, 40_000.0]] {
            assert!(carded_piece("splash", 5.0, None, None, None, None, None, None, Some(wrong)).is_err());
        }
        // Two films with gas between them are not a single plate.
        assert!(carded_piece("tom-12", 3.0, None, None, None, None, None, None, Some(vec![2.0, 9_000.0])).is_err());
    }

    #[test]
    fn a_described_vessel_sounds_in_the_gas_it_is_given() {
        let text = include_str!("../../../data/instruments/descriptions/drums/bongo-hembra.tsv");
        let sound = |gas: Option<&str>| {
            let mut live = described_vessel(text, 2.0, gas, None, None).unwrap();
            live.strike(0.3 * live.radius, 0.0, 3.0);
            let mut out = [0.0f32; 2400];
            live.render(&mut out, 1.0);
            out
        };
        // The standard atmosphere by its numbers is the same trajectory.
        let air = sound(None);
        assert_eq!(air.map(f32::to_bits), sound(Some("293.15 101325 0")).map(f32::to_bits));
        let thin = sound(Some("293.15 10132.5 0"));
        // While the hand moves the head, alike in both, a tenth of the gas carries about a tenth of the sound. Then the
        // head that gives less of its motion to the gas rings on longer.
        let largest = |out: &[f32], from: usize, to: usize| out[from..to].iter().fold(0.0f32, |m, p| m.max(p.abs()));
        let [struck, ringing] = [(0, 240), (960, 2400)].map(|(from, to)| largest(&thin, from, to) / largest(&air, from, to));
        assert!((0.07..0.2).contains(&struck), "of the air's sound the thin gas carries {struck} under the hand");
        assert!(ringing > 1.5 * struck, "of the air's sound the thin gas carries {struck} under the hand and {ringing} afterwards");
        for record in ["293.15 -1 0", "293.15 101325", "293.15 101325 0 0"] {
            assert!(described_vessel(text, 2.0, Some(record), None, None).is_err());
        }
    }

    #[test]
    fn film_curve_binding_retains_source_band_and_reports_the_remaining_edge_loss() {
        // Film as the striker is a binding control, not a hickory-stick claim.
        let bind = |temperature, axis| film_loss_materials(HEAD_FILM, &[], HEAD_FILM,
            "T", temperature, 9e-6, 0.005, 0.05, axis);
        let film = bind(293.15, "frequency").unwrap();
        assert!(film.has_film_loss_curve());
        assert!(!film.film_loss_is_stated_unknown());
        assert_eq!(film.film_band_hz(0), Ok((20.0, 20000.0)));
        assert_eq!(film.film_band_hz(1), Ok((20.0, 20000.0)));
        assert!(film.info_json().contains("\"filmLossCurve\":{\"property\":\"loss_tangent_tensile\""));
        for name in ["kick", "snare", "snare-off", "tom-12", "tom-14"] {
            assert_eq!(head_loss_receipt(name, Some(&film)),
                Some(fs_vkplate::materials::EDGE_LOSS_STATED_UNKNOWN_RECEIPT));
        }
        assert_eq!(head_loss_receipt("crash", Some(&film)), None);
        assert!(bind(296.15, "frequency").is_err(), "the source curve is valid only at its declared temperature");
        assert!(bind(293.15, "missing-axis").is_err());
    }

    #[test]
    fn material_heat_counts_both_film_heads_once_and_survives_copy() {
        let film = environment_materials(HEAD_FILM, &[], HICKORY, "T", 293.15, 9e-6, 0.005, 0.05,
            DRY_STICK, "generalized-maxwell", "frequency", 1000.0, [0.0; 2]).unwrap();
        let mut live = Live::with_materials_record("tom-12", 5.0, "293.15 101325 0", film).unwrap();
        assert_eq!(material_bending_loss_j(&live), 0.0);
        live.strike(0.35 * live.radius, 0.0, 3.5);
        let mut block = [0.0; 128];
        live.render(&mut block, 1.0);
        let mut copy = live.clone();
        let mut previous = material_bending_loss_j(&live);
        for _ in 0..8 {
            let mut duplicate = [0.0; 128];
            live.render(&mut block, 1.0);
            copy.render(&mut duplicate, 1.0);
            assert_eq!(block, duplicate);
            let heat = material_bending_loss_j(&live);
            assert!(heat.is_finite() && heat >= previous);
            assert_eq!(heat, material_bending_loss_j(&copy));
            previous = heat;
        }
        let batter = live.ins.bodies[0].film_heat_j();
        let resonant = live.ins.bodies[1].film_heat_j();
        assert!(batter > 0.0 && resonant > 0.0);
        assert_eq!(previous, batter + resonant);

        let mut preset = Live::new("tom-12", 5.0).unwrap();
        preset.strike(0.35 * preset.radius, 0.0, 3.5);
        preset.render(&mut block, 1.0);
        assert_eq!(material_bending_loss_j(&preset), 0.0);
    }

    #[test]
    fn environment_ingress_retains_existing_loss_routes_and_refuses_unbound_conditions() {
        let bind = |records, model, axis| environment_materials(
            HEAD_FILM, &[], HEAD_FILM, "T", 293.15, 9e-6, 0.005, 0.05,
            records, model, axis, 1000.0, [0.0; 2]);
        let legacy = film_loss_materials(HEAD_FILM, &[], HEAD_FILM,
            "T", 293.15, 9e-6, 0.005, 0.05, "frequency").unwrap();
        assert_eq!(bind([""; 3], "generalized-maxwell", "frequency").unwrap(), legacy);
        assert!(bind([""; 3], "stated-unknown", "").unwrap().film_loss_is_stated_unknown());
        assert!(!bind([""; 3], "preset", "").unwrap().has_film_loss_curve());
        assert!(bind([""; 3], "invented-model", "").unwrap_err().contains("unknown material loss"));
        for (records, role) in [(["pressure=101325", "", ""], "primary"),
            (["", "water=0.12", ""], "secondary"), (["", "", "alloy=0.25"], "striker")] {
            let error = bind(records, "stated-unknown", "").unwrap_err();
            assert!(error.contains(role) && error.contains("absent from the original source"), "{error}");
        }
        for record in ["pressure", "pressure=NaN", "pressure=inf", "pressure=", "pressure=1=2"] {
            assert!(held_coordinates(record, "secondary").unwrap_err().contains("secondary material environment"));
        }
        assert!(held_coordinates(&"p".repeat(4097), "primary").is_err());
        assert_eq!(held_coordinates(" pressure=1e5\nwater=0.12 ", "primary").unwrap(),
            vec![("pressure".into(), 100_000.0), ("water".into(), 0.12)]);
    }
}
