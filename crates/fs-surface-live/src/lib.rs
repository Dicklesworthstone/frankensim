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

/// Each body admits at most one of curvature viscosity and a Maxwell film.
/// Both are material bending heat. Exclude support, contact and air losses.
#[cfg(any(target_arch = "wasm32", test))]
fn material_bending_loss_j(live: &Live) -> f64 {
    live.ins
        .bodies
        .iter()
        .map(|body| body.bending_loss_dissipated_j() + body.film_heat_j())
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
        /// Kinetic energy of the piece after the last block [J].
        pub fn kinetic(&self) -> f64 {
            self.live.kinetic
        }
        /// Largest stick (or beater) force during the last block [N].
        pub fn force(&self) -> f64 {
            self.live.force
        }
        /// JSON: name, grid scale, surface radius and node count, every body's name and nodes,
        /// and a drum's head-loss receipt (`headLoss`, including unknown edge loss with a film curve).
        pub fn info(&self) -> String {
            let b: Vec<String> = self.live.ins.bodies.iter().map(|b| format!("{{\"name\":\"{}\",\"nodes\":{}}}", b.name, b.n)).collect();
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

    #[test]
    fn preset_drums_label_their_fitted_head_loss_and_a_card_route_states_its_own() {
        for piece in PIECES {
            let drum = !matches!(piece, "hihat" | "hihat-closed" | "hihat-open" | "crash" | "ride");
            assert_eq!(head_loss_receipt(piece, None), drum.then_some(FITTED_HEAD_LOSS_RECEIPT), "{piece}");
        }
        let cards = KitMaterials::from_packs_at_temperature(HEAD_FILM, &[], HICKORY, "T", 293.15, 9e-6, 0.005, 0.05).unwrap();
        assert_eq!(head_loss_receipt("tom-12", Some(&cards)), None);
        let declared = cards.with_stated_unknown_film_loss().unwrap();
        assert_eq!(
            head_loss_receipt("tom-12", Some(&declared)),
            Some(fs_vkplate::materials::FILM_LOSS_STATED_UNKNOWN_RECEIPT)
        );
        assert_eq!(head_loss_receipt("crash", Some(&declared)), None);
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
        let film = film_loss_materials(
            HEAD_FILM, &[], HICKORY, "T", 293.15, 9e-6, 0.005, 0.05, "frequency",
        )
        .unwrap();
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
