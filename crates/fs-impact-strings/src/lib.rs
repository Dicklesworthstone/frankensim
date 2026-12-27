//! Reduced real-time impact, tensioned spans and moving modal supports.
//!
//! The live and offline paths prepare geometry, material and modal operators
//! in `crates/fs-couple/blocks/impact_strings` (see [`refmods`]). The live
//! reduction keeps a dynamic subset of these coordinates (see [`kernel`]).
//!
//! Inputs are SI: strikes are post-escapement hammer velocities in m/s, the
//! output is pressure in Pa at a Rayleigh receiver (free or enclosed),
//! mapped to float with a fixed declared full scale. There is no recorded
//! note, assigned pitch, normalization, AGC or equalizer in the audio path.
pub mod audio;
pub mod compression;
pub mod field;
pub mod guided_stop;
#[cfg(not(target_arch = "wasm32"))]
pub mod impact_basis;
pub use fs_modal::small_dense as dense;
pub use fs_couple::fiber_pad::prepared as fastfelt;
pub mod kernel;
pub mod preparation;
pub mod refmods;
pub mod stretch;
pub mod touch;
// The reference engine's radiation module names the bank as `crate::linear`.
#[cfg(not(target_arch = "wasm32"))]
#[allow(unused_imports)]
use refmods::linear;

pub use audio::PressureStream;
pub use kernel::{Config, Counters, Description, ImpactAssembly, Ledger};
// Names used by existing performance scripts and the browser binding.
pub use {ImpactAssembly as LivePiano, PressureStream as PianoAudio};

#[cfg(target_arch = "wasm32")]
mod wasm;

/// MIDI velocity 127 maps to this POST-ESCAPEMENT hammer speed [m/s]; the map
/// is linear and explicitly UNCALIBRATED, exactly as `blocks/impact_strings/midi.rs`.
pub const MIDI_MAXIMUM_VELOCITY_M_S: f64 = 4.5;

/// Fitted from independent force-transducer measurements on voiced
/// concert hammers. The card records the estimated unload law and fit.
pub fn voiced_felt() -> compression::CompressionSeries {
    compression::CompressionSeries {
        samples: include!("../../../data/instruments/descriptions/piano/voiced-felt.rs"),
        indentation_m: 0.001,
        crush_fraction: 0.25,
        unload_excess: 0.7,
        densification_strain: 0.8,
    }
}

/// Estimated concert-action description in SI. The Schimmel regulation
/// range quoted by the Piano Technicians Guild is 3.5–4 mm. Use 4 mm of
/// travel here. The pedal has 1/6 free play and first separation at 1/3
/// (Spirio contact point), hence 1/5 of active travel under compression.
/// See data/instruments/descriptions/piano/damper-return.md.
pub fn concert_guide() -> guided_stop::Guide {
    guided_stop::Guide::new(0.004, 0.004 / 5.0, 9.80665).expect("fixed SI description")
}

/// Uncalibrated linear MIDI-velocity -> hammer-speed map of the reference.
pub fn midi_velocity_to_m_s(velocity: u8) -> f64 {
    MIDI_MAXIMUM_VELOCITY_M_S * (f64::from(velocity.min(127)) / 127.0)
}

/// Machine-readable statement of what the live model is (for the site).
pub fn describe(piano: &LivePiano) -> String {
    let (travel, filter) = piano.microphone_delay_samples();
    describe_clock(piano, piano.config().sample_rate, 1,
        (travel as f64, filter), piano.microphone_multiplies())
}

/// Host-clock description of the same physical engine, including observation
/// latency and microphone work per emitted frame, not per mechanical substep.
pub fn describe_audio(audio: &PianoAudio) -> String {
    describe_clock(audio.piano(), audio.output_rate(), audio.substeps(),
        audio.microphone_delay_frames(), audio.multiplies_per_output_frame())
}

fn describe_clock(piano: &LivePiano, output_rate: u32, substeps: usize,
    (travel, filter): (f64, f64), microphone_work: usize) -> String {
    let c = piano.config();
    let gas = piano.acoustic_gas();
    let rate = f64::from(output_rate);
    let freqs = piano.board_frequencies_hz();
    let mut seats = String::new();
    for (key, gaps) in piano.contact_seating() {
        if !seats.is_empty() { seats.push(','); }
        seats.push_str(&format!("\"{key}\":{gaps:?}"));
    }
    if !seats.is_empty() {
        seats = format!("\"siteRecessionsM\":{{{seats}}},");
    }
    let guide = c.damper_guide.map_or_else(|| "null".to_owned(), |g| {
        format!("{{\"strokeM\":{},\"compressionM\":{},\"accelerationMS2\":{}}}",
            g.stroke_m(), g.compression_m(), g.acceleration_m_s2())
    });
    let provenance: String = piano.board_provenance().chars()
        .map(|ch| if ch == '"' || ch == '\\' { '\'' } else if ch.is_control() { ' ' } else { ch }).collect();
    let propagation = piano.atmospheric_propagation().map_or_else(|| "null".into(), |report| {
        use fs_couple::air_path::GasAbsorptionModel;
        let law = match report.law {
            GasAbsorptionModel::StokesKirchhoff => "stokes-kirchhoff-classical-only",
            GasAbsorptionModel::Iso9613Air { .. } => "iso9613-terrestrial-air",
            GasAbsorptionModel::MolecularRelaxation => "source-molecular-relaxation",
            GasAbsorptionModel::Lossless => "declared-lossless",
        };
        let range = report.filters.iter().fold([f64::INFINITY, 0.0_f64], |[lo, hi], filter|
            [lo.min(filter.range_m), hi.max(filter.range_m)]);
        format!(concat!("{{\"law\":\"{}\",\"surfacePaths\":{},\"distinctPaths\":{},",
            "\"rangeM\":[{},{}],\"additionalLatencySamples\":{},\"kernelTerms\":{}}}"),
            law, report.surface_filter_indices.len(), report.filters.len(), range[0], range[1],
            report.additional_latency_samples, report.kernel_terms)
    });
    format!(
        concat!(
            "{{\"model\":\"reduced real-time piano (not the offline reference)\",",
            "\"sampleRate\":{},\"mechanicalRateHz\":{},\"substeps\":{},",
            "\"keys\":{},\"speakingStrings\":{},\"tablePartials\":{},",
            "\"boardCoordinates\":{},\"boardExactLowModes\":{},\"boardCoordinateHz\":[{:.3},{:.3}],",
            "\"boardProvenance\":\"{}\",",
            "\"acousticGas\":{{\"temperatureK\":{},\"pressurePa\":{},\"densityKgM3\":{},\"soundSpeedMS\":{},\"gamma\":{}}},",
            "\"partialBandHz\":{},\"maxPartialsPerString\":{},\"courseModeBudget\":{},",
            "\"maxSoundingKeys\":{},\"maxDynamicModes\":{},\"damperPoints\":{},\"duplex\":{},\"staticAttachment\":{},",
            "\"microphoneM\":[{},{},{}],\"microphoneTravelSamples\":{},\"microphoneFilterDelaySamples\":{},",
            "\"microphoneLatencyMs\":{:.3},\"microphoneMultipliesPerSample\":{},\"fieldFrames\":{},",
            "\"fullScalePa\":{},\"midiMaxVelocityMS\":{},\"stations\":{},",
            "\"lateralBankHz\":{},\"lateralDragRatio\":{},",
            "\"silentBankHz\":{},\"silentBankModes\":{},\"stringStretchingSelected\":{},\"stretchDormancyRatio\":{:e},\"stretchWavesKeys\":{},\"stretchLinearKeys\":{},\"damperSpecificationSelected\":{},",
            "{}\"damperGuide\":{},\"retireRingingJ\":{:e},\"retireDampedJ\":{:e},\"stringLossFactor\":{:e},\"stringDamping\":\"{}\",\"hammerLaw\":\"{}\",",
            "\"stringGasLoading\":\"{}\",\"stringMaterials\":{},\"atmosphericPropagation\":{}}}"
        ),
        output_rate, c.sample_rate, substeps, piano.courses().len(), piano.total_strings(), piano.table_modes(),
        piano.board_modes(), piano.board_exact_low_modes(), freqs.first().copied().unwrap_or(0.0), freqs.last().copied().unwrap_or(0.0),
        provenance,
        gas.temperature, gas.pressure, gas.density, gas.sound_speed, gas.gamma,
        c.partial_band_hz, c.max_partials, c.course_mode_budget,
        c.max_courses, c.max_dynamic_modes, c.damper_points, c.duplex, c.static_attachment,
        c.microphone_m[0], c.microphone_m[1], c.microphone_m[2], travel, filter,
        (travel + filter) / rate * 1000.0, microphone_work, piano.field_support(),
        c.full_scale_pa, MIDI_MAXIMUM_VELOCITY_M_S, LivePiano::stations(),
        c.lateral_bank_hz, c.lateral_drag_ratio,
        c.silent_bank_hz, piano.bank_modes(), c.string_stretching.is_some(), c.stretch_dormancy_ratio,
        piano.stretch_waves_keys(), piano.courses().len().saturating_sub(piano.stretch_waves_keys()),
        c.damper_specification.is_some(),
        seats, guide, c.retire_ringing_j, c.retire_damped_j, c.string_loss_factor,
        if let Some(materials) = piano.string_materials() {
            match materials.bending_loss_law() {
                crate::preparation::materials::BendingLossLaw::KelvinVoigt => "source-kelvin-voigt",
                crate::preparation::materials::BendingLossLaw::LossAngle => "source-loss-angle",
                crate::preparation::materials::BendingLossLaw::Thermoelastic => "source-thermoelastic",
            }
        }
            else if c.rt0425_string_damping { "rt0425" } else { "authored" },
        if c.compression_series.is_some() { "whole-face compression series" }
            else if c.felt_pack_hammers { "Stulov Abel felt pack" }
            else if c.rt0425_hammer_dissipation { "rt0425 K_H and R_H" }
            else if c.rt0425_hammer_stiffness { "rt0425 K_H, estimated Prony" } else { "legacy" },
        if piano.string_materials().is_some() { "sampled-cylinder-retained-modes" }
            else { "unresolved-effective-scale" },
        piano.string_materials().map_or_else(|| "null".into(), |materials| materials.json()),
        propagation,
    )
}

/// Compile-time cryptographic build attestation for browser/Node schema and
/// freshness verification (`frankensim.wasm-build-attestation.v1`, Artifact M6).
#[must_use]
pub fn build_attestation() -> String {
    format!(
        "{{\"schema\":\"frankensim.wasm-build-attestation.v1\",\"crate_name\":\"{}\",\"feature_set\":\"{}\",\"git_head\":\"{}\",\"cargo_lock_blake3\":\"{}\",\"matdb_pack_schema_version\":1,\"built_at_utc\":\"{}\"}}",
        env!("CARGO_PKG_NAME"),
        env!("FRANKENSIM_BUILD_FEATURE_SET"),
        env!("FRANKENSIM_BUILD_GIT_HEAD"),
        env!("FRANKENSIM_BUILD_LOCK_BLAKE3"),
        env!("FRANKENSIM_BUILD_AT_UTC"),
    )
}
