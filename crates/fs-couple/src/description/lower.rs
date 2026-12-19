//! Generic lowering from an admitted [`AssemblyDescription`] into the
//! `frankensim-reed-performance-v1` text grammar consumed by
//! [`crate::render::schedule::reed::ReedPerformance::from_bytes`] and
//! `music_render wind`.
//!
//! Domain validation via [`crate::description::validate`] always executes
//! before lowering begins (no bypass flag). Every unrepresentable detail in
//! the description (such as undercuts, pad geometry, key mechanics,
//! non-axisymmetric chamber parameters, reed vamp profiles, material cards,
//! and reconstruction uncertainties) is retained explicitly in
//! [`LoweringReceipt::lowering_limitations`] and never dropped silently.
//! Bore segments are never decimated to fit a segment ceiling.

use std::collections::BTreeSet;
use std::fmt::Write as _;

use fs_blake3::{ContentHash, hash_bytes};
use fs_qty::Dims;
use fs_scenario::EntityId;
use fs_scenario::assembly::{
    AssemblyDescription, DEFAULT_ASSEMBLY_BUDGET, GeometrySource, ObserverDecl, PartDecl,
    PartKind, UnknownProperty,
};
use fs_scenario::gesture::GestureSchedule;

use crate::description::{Admission, ClaimDomain, ModelFormLimitation, ValidityError, validate};
use crate::render::schedule::reed::REED_PERFORMANCE_SCHEMA;

pub use fs_scenario::assembly::LoweringError;

/// Production segment ceiling of `frankensim-reed-performance-v1` (admits a
/// complete measured bore and tone-hole lattice without decimation).
pub const REED_PERFORMANCE_MAX_SEGMENTS: usize = 256;
/// Pre-54c22966a segment ceiling retained for explicit cap/cap+1 boundary checks.
pub const REED_PERFORMANCE_LEGACY_MAX_SEGMENTS: usize = 64;

const LENGTH: Dims = Dims([1, 0, 0, 0, 0, 0]);
const MASS: Dims = Dims([0, 1, 0, 0, 0, 0]);
const PRESSURE: Dims = Dims([-1, 1, -2, 0, 0, 0]);
const STIFFNESS: Dims = Dims([0, 1, -2, 0, 0, 0]);

/// Explicit gas declaration for the `ambient` or `exterior` record.
#[derive(Clone, Debug, PartialEq)]
pub enum WindAmbientSpec {
    /// Homogeneous `(temperature_k, pressure_pa, relative_humidity)` air state.
    MoistAir {
        temperature_k: f64,
        pressure_pa: f64,
        relative_humidity: f64,
    },
    /// Named `fs-matdb` gas pack identifier (e.g. exhaled woodwind breath).
    GasPack(String),
}

/// Physical Rayleigh baffled-outlet receiver quadrature and frequency band.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WindBaffledOutletSpec {
    pub rings: usize,
    pub angles: usize,
    pub max_frequency_hz: f64,
}

/// Explicit observer air-absorption law emitted on `observer_law`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WindObserverLaw {
    Lossless,
    Iso9613,
    StokesKirchhoff,
}

impl WindObserverLaw {
    const fn token(self) -> &'static str {
        match self {
            Self::Lossless => "none",
            Self::Iso9613 => "iso9613",
            Self::StokesKirchhoff => "stokes-kirchhoff",
        }
    }
}

/// Terminal radiation boundary record emitted on `termination`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WindTermination {
    Flanged,
    Unflanged,
    IdealOpen,
    Closed,
}

impl WindTermination {
    const fn token(self) -> &'static str {
        match self {
            Self::Flanged => "flanged",
            Self::Unflanged => "unflanged",
            Self::IdealOpen => "ideal-open",
            Self::Closed => "closed",
        }
    }
}

/// Explicit lowering-time limitation for a physical detail present in the
/// [`AssemblyDescription`] or implicit in the target CLI grammar that
/// `frankensim-reed-performance-v1` cannot represent faithfully.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoweringLimitation {
    pub part: Option<EntityId>,
    pub category: &'static str,
    pub detail: String,
}

/// Explicit, non-defaulted performance and solver controls paired with an
/// [`AssemblyDescription`] during lowering.
#[derive(Clone, Debug, PartialEq)]
pub struct PerformanceRef {
    pub sample_rate_hz: u32,
    pub samples: u64,
    pub full_scale_pa: f64,
    pub ambient: WindAmbientSpec,
    pub exterior: Option<WindAmbientSpec>,
    pub observer_law: Option<WindObserverLaw>,
    pub termination: WindTermination,
    pub baffled_outlet: WindBaffledOutletSpec,
    pub compile_max_visits: u64,
    pub compile_max_controls: usize,
    pub schedule: GestureSchedule,
    /// Hard segment ceiling enforced before emission (defaults to
    /// [`REED_PERFORMANCE_MAX_SEGMENTS`] = 256; bore stations are never
    /// decimated to fit).
    pub segment_cap: usize,
    /// Optional explicit caller-declared specimen/closure notes preserved into
    /// the receipt (never suppresses automatic parameter/material limitations).
    pub declared_limitations: Vec<LoweringLimitation>,
}

/// Content-addressed receipt emitted by [`to_reed_performance`].
///
/// Holds the live [`Admission`] token returned by [`validate`], guaranteeing
/// at the type level that domain admission ran prior to lowering.
#[derive(Debug)]
pub struct LoweringReceipt<'a> {
    pub description: ContentHash,
    pub configuration: String,
    pub target_schema: &'static str,
    pub output: ContentHash,
    pub segment_count: usize,
    pub segment_cap: usize,
    pub admitted_band_hz: (f64, f64),
    pub validator_limitations: Vec<ModelFormLimitation>,
    pub lowering_limitations: Vec<LoweringLimitation>,
    pub admitted: Admission<'a>,
}

/// Lower an [`AssemblyDescription`] at a named [`fs_scenario::assembly::ConfigurationState`]
/// into canonical `frankensim-reed-performance-v1` bytes and a
/// [`LoweringReceipt`].
///
/// Always calls [`validate`] first with no bypass flag. Every bore segment and
/// tone hole is emitted in declaration order using exact IEEE-754 shortest
/// round-trip decimals (Ryū) so parsing through
/// [`crate::render::schedule::reed::ReedPerformance::from_bytes`] recovers
/// every dimension bit-for-bit. Any parameter, material card, uncertainty
/// bound, or explicit unknown that the target CLI grammar cannot represent is
/// recorded in [`LoweringReceipt::lowering_limitations`].
///
/// # Errors
/// Returns [`LoweringError::Validity`] when [`validate`] refuses the
/// description or claim band, [`LoweringError::MissingConfiguration`] when
/// `configuration` is absent, [`LoweringError::SegmentCap`] when the axial and
/// tone-hole record count exceeds `performance.segment_cap`,
/// [`LoweringError::UnrepresentablePart`] when a part kind or geometry source
/// cannot lower to `frankensim-reed-performance-v1`, or
/// [`LoweringError::InvalidInput`] for invalid performance or observer fields.
pub fn to_reed_performance<'a>(
    desc: &'a AssemblyDescription,
    claim: &'a ClaimDomain<'a>,
    configuration: &str,
    performance: &PerformanceRef,
    observer: &ObserverDecl,
) -> Result<(Vec<u8>, LoweringReceipt<'a>), LoweringError<ValidityError>> {
    // 1. Pre-lowering domain admission (mandatory, no bypass flag).
    let admitted = validate(desc, claim).map_err(LoweringError::Validity)?;
    let input = desc.input();

    // 2. Validate explicit performance controls and observer declaration.
    validate_performance(performance)?;
    let obs_pos = resolve_observer_position(input.observers.as_slice(), observer)?;

    // 3. Resolve requested configuration state and apply its parameter assignments.
    let config = input
        .configurations
        .iter()
        .find(|c| c.name == configuration)
        .ok_or_else(|| LoweringError::MissingConfiguration(configuration.to_owned()))?;
    let configured_parts = apply_configuration(&input.parts, config)?;

    // 4. Lower every part in canonical order, recording every unlowered detail.
    let mut segment_lines: Vec<String> = Vec::new();
    let mut reed_line: Option<String> = None;
    let mut slit_length_line: Option<String> = None;
    let mut reed_uses_legacy_face = false;
    let mut limitations = performance.declared_limitations.clone();

    for part in &configured_parts {
        let GeometrySource::Parametric { generator, params } = &part.geometry else {
            return Err(LoweringError::UnrepresentablePart {
                part: part.entity,
                why: "reed-performance-v1 requires parametric geometry; imported meshes cannot lower directly",
            });
        };
        let gen_name = generator.strip_prefix("test-fixture:").unwrap_or(generator);
        let mut consumed: BTreeSet<&str> = BTreeSet::new();

        match (part.kind, gen_name) {
            (PartKind::Duct, "cylinder.v1") => {
                let radius = req_param(part, "radius", LENGTH)?;
                let length = req_param(part, "length", LENGTH)?;
                consumed.extend(["radius", "length", "evanescent_relative_error"]);
                segment_lines.push(format!("cylinder {radius} {length}"));
            }
            (PartKind::Duct, "cone.v1") => {
                let r_in = req_param(part, "inlet_radius", LENGTH)?;
                let r_out = req_param(part, "outlet_radius", LENGTH)?;
                let length = req_param(part, "length", LENGTH)?;
                consumed.extend([
                    "inlet_radius",
                    "outlet_radius",
                    "length",
                    "evanescent_relative_error",
                ]);
                segment_lines.push(format!("cone {r_in} {r_out} {length}"));
            }
            (PartKind::Duct, "tone-hole.v1") => {
                let hole_r = req_param(part, "hole_radius", LENGTH)?;
                let chimney = req_param(part, "chimney_height", LENGTH)?;
                let bore_r = req_param(part, "bore_radius", LENGTH)?;
                let open_frac = req_param(part, "open_fraction", Dims::NONE)?;
                if !open_frac.is_finite() || !(0.0..=1.0).contains(&open_frac) {
                    return Err(LoweringError::InvalidInput(
                        "tone-hole open_fraction must lie in [0, 1]",
                    ));
                }
                consumed.extend([
                    "hole_radius",
                    "chimney_height",
                    "bore_radius",
                    "open_fraction",
                ]);
                // edge_radius is consumed by the validator's edge-linearity
                // envelope but not carried into reed-performance-v1's compact
                // T-junction grammar, so keep it visible as an unlowered detail.
                segment_lines.push(format!("hole {hole_r} {chimney} {bore_r} {open_frac}"));
            }
            (PartKind::Duct, "circular-opening.v1") => {
                let radius = req_param(part, "radius", LENGTH)?;
                consumed.insert("radius");
                limitations.push(LoweringLimitation {
                    part: Some(part.entity),
                    category: "terminal-opening-reduction",
                    detail: format!(
                        "terminal opening radius={radius} m lowered to `{}` pipe termination without bell-rim 3-D directivity",
                        performance.termination.token()
                    ),
                });
            }
            (PartKind::ValvePattern, "lumped-reed.v1") => {
                if reed_line.is_some() {
                    return Err(LoweringError::UnrepresentablePart {
                        part: part.entity,
                        why: "reed-performance-v1 admits exactly one lumped-reed valve part",
                    });
                }
                let rest = req_param(part, "rest_opening", LENGTH)?;
                let width = req_param(part, "width", LENGTH)?;
                let closing = req_param(part, "closing_pressure", PRESSURE)?;
                let mass = req_param(part, "mass", MASS)?;
                let stiffness = req_param(part, "stiffness", STIFFNESS)?;
                let damping = req_param(part, "damping_ratio", Dims::NONE)?;
                // `attack` is required by validate.rs but the GestureSchedule
                // owns the pressure ramp in reed-performance-v1.
                consumed.extend([
                    "rest_opening",
                    "width",
                    "closing_pressure",
                    "mass",
                    "stiffness",
                    "damping_ratio",
                    "attack",
                ]);
                if stiffness == 0.0 {
                    reed_uses_legacy_face = true;
                }
                let lay_stiff = opt_param(part, "lay_stiffness");
                let lay_exp = opt_param(part, "lay_exponent");
                let lay_onset = opt_param(part, "lay_onset");
                let lay_loss = opt_param(part, "lay_loss");
                let line = if let (Some(ks), Some(alpha), Some(onset), Some(loss)) =
                    (lay_stiff, lay_exp, lay_onset, lay_loss)
                {
                    consumed.extend(["lay_stiffness", "lay_exponent", "lay_onset", "lay_loss"]);
                    format!("reed {rest} {width} {closing} {mass} {stiffness} {damping} {ks} {alpha} {onset} {loss}")
                } else {
                    format!("reed {rest} {width} {closing} {mass} {stiffness} {damping}")
                };
                reed_line = Some(line);
                if let Some(ch_len) = opt_param_dims(part, "channel_length", LENGTH)? {
                    consumed.insert("channel_length");
                    slit_length_line = Some(format!("slit_length {ch_len}"));
                }
            }
            _ => {
                return Err(LoweringError::UnrepresentablePart {
                    part: part.entity,
                    why: "part kind/generator cannot be lowered to frankensim-reed-performance-v1",
                });
            }
        }

        // Record every declared parameter not carried by reed-performance-v1.
        for (key, qty) in params {
            if !consumed.contains(key.name.as_str()) {
                limitations.push(LoweringLimitation {
                    part: Some(part.entity),
                    category: "unlowered-parameter",
                    detail: format!("{}={} (dims={:?})", key.name, qty.value, key.dims.0),
                });
            }
        }
        // Record every material card and every explicit unknown property.
        for mat in &part.materials {
            limitations.push(LoweringLimitation {
                part: Some(part.entity),
                category: "material-card",
                detail: format!(
                    "material card {} is validated against module domains but not lowered into reed-performance-v1",
                    mat.card.to_hex()
                ),
            });
            for unk in &mat.unknown {
                let UnknownProperty::Unknown { property, bound } = unk;
                let bound_text = match bound {
                    Some(b) => format!(" bound=[{}, {}]", b.lower.value, b.upper.value),
                    None => String::new(),
                };
                limitations.push(LoweringLimitation {
                    part: Some(part.entity),
                    category: "unknown-material-property",
                    detail: format!("{}{}", property.name, bound_text),
                });
            }
        }
        // Record every reconstruction / geometry uncertainty bound.
        for bound in &part.uncertainty {
            limitations.push(LoweringLimitation {
                part: Some(part.entity),
                category: "geometry-uncertainty",
                detail: format!(
                    "{} in [{}, {}]",
                    bound.property.name, bound.lower.value, bound.upper.value
                ),
            });
        }
    }

    let reed_line = reed_line.ok_or(LoweringError::InvalidInput(
        "assembly description must include one lumped-reed.v1 ValvePattern part",
    ))?;
    if segment_lines.is_empty() {
        return Err(LoweringError::InvalidInput(
            "assembly description must include at least one duct segment",
        ));
    }

    // 5. Enforce segment cap strictly without ever decimating bore geometry.
    if segment_lines.len() > performance.segment_cap {
        return Err(LoweringError::SegmentCap {
            needed: segment_lines.len(),
            cap: performance.segment_cap,
        });
    }

    // 6. Record authored CLI-path limitations (BR-04).
    limitations.push(LoweringLimitation {
        part: None,
        category: "cli-path-br04",
        detail: "ReedBoreVoice initializes sample -1 with an authored 5 Pa prime".into(),
    });
    if reed_uses_legacy_face {
        limitations.push(LoweringLimitation {
            part: None,
            category: "cli-path-br04",
            detail: "zero reed stiffness falls back to the authored 25 mm legacy pressure face".into(),
        });
    }

    // 7. Emit canonical `frankensim-reed-performance-v1` text bytes.
    let mut out = String::with_capacity(4096);
    writeln!(out, "{REED_PERFORMANCE_SCHEMA}").unwrap();
    writeln!(
        out,
        "audio {} {} {}",
        performance.sample_rate_hz, performance.samples, performance.full_scale_pa
    )
    .unwrap();
    write_gas_line(&mut out, "ambient", &performance.ambient);
    writeln!(out, "{reed_line}").unwrap();
    if let Some(slit) = slit_length_line {
        writeln!(out, "{slit}").unwrap();
    }
    writeln!(
        out,
        "baffled_outlet {} {} {} {} {} {}",
        obs_pos[0],
        obs_pos[1],
        obs_pos[2],
        performance.baffled_outlet.rings,
        performance.baffled_outlet.angles,
        performance.baffled_outlet.max_frequency_hz
    )
    .unwrap();
    if let Some(exterior) = &performance.exterior {
        write_gas_line(&mut out, "exterior", exterior);
    }
    if let Some(law) = performance.observer_law {
        writeln!(out, "observer_law {}", law.token()).unwrap();
    }
    writeln!(out, "termination {}", performance.termination.token()).unwrap();
    writeln!(out, "segments {}", segment_lines.len()).unwrap();
    for line in &segment_lines {
        writeln!(out, "{line}").unwrap();
    }
    writeln!(
        out,
        "compile_limits {} {}",
        performance.compile_max_visits, performance.compile_max_controls
    )
    .unwrap();
    writeln!(out, "schedule").unwrap();
    let mut bytes = out.into_bytes();
    bytes.extend_from_slice(&performance.schedule.to_canonical_bytes());

    let description = desc
        .content_hash(DEFAULT_ASSEMBLY_BUDGET)
        .map_err(|_| LoweringError::InvalidInput("assembly description content hash failed"))?;
    let output = hash_bytes(&bytes);
    let admitted_band_hz = admitted.claim_band_hz();
    let validator_limitations = admitted.limitations().to_vec();
    let receipt = LoweringReceipt {
        description,
        configuration: configuration.to_owned(),
        target_schema: REED_PERFORMANCE_SCHEMA,
        output,
        segment_count: segment_lines.len(),
        segment_cap: performance.segment_cap,
        admitted_band_hz,
        validator_limitations,
        lowering_limitations: limitations,
        admitted,
    };
    Ok((bytes, receipt))
}

fn write_gas_line(out: &mut String, keyword: &str, spec: &WindAmbientSpec) {
    match spec {
        WindAmbientSpec::MoistAir {
            temperature_k,
            pressure_pa,
            relative_humidity,
        } => {
            writeln!(out, "{keyword} {temperature_k} {pressure_pa} {relative_humidity}").unwrap();
        }
        WindAmbientSpec::GasPack(pack) => {
            writeln!(out, "{keyword} pack {pack}").unwrap();
        }
    }
}

fn validate_gas_spec(spec: &WindAmbientSpec) -> Result<(), LoweringError<ValidityError>> {
    match spec {
        WindAmbientSpec::MoistAir {
            temperature_k,
            pressure_pa,
            relative_humidity,
        } => {
            if !temperature_k.is_finite()
                || *temperature_k <= 0.0
                || !pressure_pa.is_finite()
                || *pressure_pa <= 0.0
                || !relative_humidity.is_finite()
                || !(0.0..=1.0).contains(relative_humidity)
            {
                return Err(LoweringError::InvalidInput(
                    "moist-air gas spec requires finite positive T, P and RH in [0, 1]",
                ));
            }
        }
        WindAmbientSpec::GasPack(name) => {
            if name.trim().is_empty() || name.chars().any(char::is_whitespace) {
                return Err(LoweringError::InvalidInput(
                    "gas pack identifier must be non-empty and whitespace-free",
                ));
            }
        }
    }
    Ok(())
}

fn validate_performance(p: &PerformanceRef) -> Result<(), LoweringError<ValidityError>> {
    if p.sample_rate_hz == 0 || p.samples == 0 || !p.full_scale_pa.is_finite() || p.full_scale_pa <= 0.0 {
        return Err(LoweringError::InvalidInput(
            "audio header requires positive sample_rate_hz, samples, and finite full_scale_pa",
        ));
    }
    validate_gas_spec(&p.ambient)?;
    if let Some(ext) = &p.exterior {
        validate_gas_spec(ext)?;
    }
    if p.baffled_outlet.rings == 0
        || p.baffled_outlet.angles == 0
        || !p.baffled_outlet.max_frequency_hz.is_finite()
        || p.baffled_outlet.max_frequency_hz <= 0.0
    {
        return Err(LoweringError::InvalidInput(
            "baffled_outlet requires positive rings, angles, and finite max_frequency_hz",
        ));
    }
    if p.termination != WindTermination::Flanged {
        return Err(LoweringError::InvalidInput(
            "baffled_outlet requires flanged termination in frankensim-reed-performance-v1",
        ));
    }
    if p.compile_max_visits == 0 || p.compile_max_controls == 0 {
        return Err(LoweringError::InvalidInput(
            "compile_limits must be positive",
        ));
    }
    if p.segment_cap == 0 || p.segment_cap > REED_PERFORMANCE_MAX_SEGMENTS {
        return Err(LoweringError::InvalidInput(
            "segment_cap must lie in 1..=256",
        ));
    }
    Ok(())
}

fn resolve_observer_position(
    observers: &[ObserverDecl],
    observer: &ObserverDecl,
) -> Result<[f64; 3], LoweringError<ValidityError>> {
    if !observers.iter().any(|o| o == observer) {
        return Err(LoweringError::InvalidInput(
            "observer declaration is not registered in the assembly description",
        ));
    }
    let mut pos = [0.0_f64; 3];
    for (slot, qty) in pos.iter_mut().zip(&observer.position) {
        if qty.dims != LENGTH || !qty.value.is_finite() {
            return Err(LoweringError::InvalidInput(
                "observer position coordinates must be finite SI metres",
            ));
        }
        *slot = qty.value;
    }
    if pos[0].hypot(pos[1]).hypot(pos[2]) <= 0.0 {
        return Err(LoweringError::InvalidInput(
            "observer must sit at positive distance from the outlet",
        ));
    }
    Ok(pos)
}

fn apply_configuration(
    parts: &[PartDecl],
    config: &fs_scenario::assembly::ConfigurationState,
) -> Result<Vec<PartDecl>, LoweringError<ValidityError>> {
    let mut configured = parts.to_vec();
    for (path, value) in &config.assignments {
        let part = configured
            .iter_mut()
            .find(|p| p.entity == path.entity)
            .ok_or(LoweringError::InvalidInput(
                "configuration references an unknown part entity",
            ))?;
        let GeometrySource::Parametric { params, .. } = &mut part.geometry else {
            return Err(LoweringError::UnrepresentablePart {
                part: part.entity,
                why: "configuration assignment targets non-parametric part",
            });
        };
        let (_, slot) = params
            .iter_mut()
            .find(|(k, _)| *k == path.parameter)
            .ok_or(LoweringError::InvalidInput(
                "configuration references an unknown parameter on part",
            ))?;
        *slot = *value;
    }
    Ok(configured)
}

fn req_param(part: &PartDecl, name: &str, dims: Dims) -> Result<f64, LoweringError<ValidityError>> {
    let GeometrySource::Parametric { params, .. } = &part.geometry else {
        return Err(LoweringError::UnrepresentablePart {
            part: part.entity,
            why: "parametric geometry required",
        });
    };
    let (key, value) = params
        .iter()
        .find(|(k, _)| k.name == name)
        .ok_or(LoweringError::InvalidInput(
            "required part parameter missing during lowering",
        ))?;
    if key.dims != dims || value.dims != dims || !value.value.is_finite() {
        return Err(LoweringError::InvalidInput(
            "part parameter dimension mismatch or non-finite value during lowering",
        ));
    }
    Ok(value.value)
}

fn opt_param(part: &PartDecl, name: &str) -> Option<f64> {
    let GeometrySource::Parametric { params, .. } = &part.geometry else {
        return None;
    };
    params
        .iter()
        .find(|(k, _)| k.name == name)
        .filter(|(_, v)| v.value.is_finite())
        .map(|(_, v)| v.value)
}

fn opt_param_dims(
    part: &PartDecl,
    name: &str,
    dims: Dims,
) -> Result<Option<f64>, LoweringError<ValidityError>> {
    let GeometrySource::Parametric { params, .. } = &part.geometry else {
        return Ok(None);
    };
    match params.iter().find(|(k, _)| k.name == name) {
        None => Ok(None),
        Some((key, val)) => {
            if key.dims != dims || val.dims != dims || !val.value.is_finite() {
                return Err(LoweringError::InvalidInput(
                    "optional part parameter dimension mismatch or non-finite value",
                ));
            }
            Ok(Some(val.value))
        }
    }
}
