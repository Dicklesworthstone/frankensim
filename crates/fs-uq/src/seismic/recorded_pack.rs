//! Admitted recorded earthquake ground-motion data packs with explicit
//! provenance, licence, station, units, scaling, checksum verification,
//! piecewise-linear timestep subdivision, and honest sequential exceedance
//! accounting (`frankensim-rc-1109-root-3gc12.29.14`).
//!
//! Every pack must declare non-empty `source` and `license` fields. A pack
//! missing a licence is refused fail-closed before any acceleration file is
//! read. Scaling is applied deterministically without detrending, filtering,
//! or modifying the underlying recorded waveform.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use fs_blake3::hash_bytes;
use fs_eproc::GaussianMixtureCs;

use super::recorded::{
    AccelerationUnit, GroundMotionRecord, GroundMotionRecordError, LinearResponseSpectrum,
};
use super::{LinearSdofControls, LinearSdofError};

/// Schema identifier for recorded ground-motion pack manifests.
pub const RECORDED_MOTION_PACK_SCHEMA: &str = "frankensim.seismic.ground-motion-pack.v1";

/// Standard gravity used for `g` and `pga_g` / `psa_g` scaling [m/s^2].
pub const STANDARD_GRAVITY_M_S2: f64 = 9.806_65;

/// Default hard cap on samples per recorded motion file.
pub const DEFAULT_MAX_SAMPLES_PER_MOTION: usize = 200_000;

/// Maximum manifest size admitted from disk (2 MiB).
const MAX_MANIFEST_BYTES: usize = 2 * 1024 * 1024;
/// Maximum raw motion file size admitted from disk (16 MiB).
const MAX_MOTION_FILE_BYTES: usize = 16 * 1024 * 1024;
/// Maximum JSON nesting depth for manifest parsing.
const MAX_JSON_DEPTH: usize = 32;

/// Typed refusal returned when admitting or scaling a recorded motion pack.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RecordedPackError {
    /// Manifest JSON syntax or size/depth limit error.
    JsonSyntax(String),
    /// Manifest schema version does not match [`RECORDED_MOTION_PACK_SCHEMA`].
    UnsupportedSchema(String),
    /// Required `license` field is absent or blank (fail-closed refusal).
    MissingLicense,
    /// Required `source` field is absent or blank.
    MissingSource,
    /// Required field is missing, empty, or wrong type.
    InvalidField {
        /// Dotted field path.
        field: String,
        /// Reason for refusal.
        reason: String,
    },
    /// Duplicate motion identifier inside a single pack.
    DuplicateMotionId(String),
    /// Filesystem I/O refusal while reading a manifest or record file.
    Io {
        /// Target path.
        path: String,
        /// Operating-system error text.
        detail: String,
    },
    /// Declared BLAKE3 checksum did not match the read file bytes.
    ChecksumMismatch {
        /// Motion identifier.
        motion_id: String,
        /// Expected 64-hex BLAKE3 digest.
        expected_blake3: String,
        /// Actual 64-hex BLAKE3 digest.
        actual_blake3: String,
    },
    /// Underlying [`GroundMotionRecord`] parser or physics check refused the record.
    Record {
        /// Motion identifier.
        motion_id: String,
        /// Underlying record error.
        source: GroundMotionRecordError,
    },
    /// Linear response spectrum computation refused during PSA scaling.
    Spectrum {
        /// Motion identifier.
        motion_id: String,
        /// Underlying linear SDOF error.
        detail: String,
    },
}

impl core::fmt::Display for RecordedPackError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::JsonSyntax(msg) => write!(f, "recorded motion pack JSON error: {msg}"),
            Self::UnsupportedSchema(s) => write!(
                f,
                "unsupported recorded motion pack schema `{s}`; expected `{RECORDED_MOTION_PACK_SCHEMA}`"
            ),
            Self::MissingLicense => write!(
                f,
                "recorded motion pack refused: missing non-empty `license` field"
            ),
            Self::MissingSource => write!(
                f,
                "recorded motion pack refused: missing non-empty `source` field"
            ),
            Self::InvalidField { field, reason } => {
                write!(f, "recorded motion pack invalid `{field}`: {reason}")
            }
            Self::DuplicateMotionId(id) => {
                write!(f, "recorded motion pack contains duplicate motion id `{id}`")
            }
            Self::Io { path, detail } => {
                write!(f, "recorded motion pack I/O error on `{path}`: {detail}")
            }
            Self::ChecksumMismatch {
                motion_id,
                expected_blake3,
                actual_blake3,
            } => write!(
                f,
                "recorded motion `{motion_id}` BLAKE3 mismatch: expected {expected_blake3}, got {actual_blake3}"
            ),
            Self::Record { motion_id, source } => {
                write!(f, "recorded motion `{motion_id}` refused: {source}")
            }
            Self::Spectrum { motion_id, detail } => {
                write!(f, "recorded motion `{motion_id}` PSA scaling failed: {detail}")
            }
        }
    }
}

impl std::error::Error for RecordedPackError {}

/// Declared scaling rule for one recorded ground-motion entry.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MotionScaling {
    /// Multiply the recorded acceleration directly by `factor` (dimensionless).
    Factor(f64),
    /// Scale the record so its peak ground acceleration equals `target_pga_g * g`.
    TargetPgaG(f64),
    /// Scale the record so its exact linear pseudo-spectral acceleration at
    /// `(period_s, damping_ratio)` equals `target_psa_g * g`.
    TargetPsaG {
        /// Target pseudo-spectral acceleration in units of `g`.
        target_psa_g: f64,
        /// Conditioning natural period [s].
        period_s: f64,
        /// Conditioning viscous damping ratio.
        damping_ratio: f64,
    },
}

/// Supported source payload formats inside a recorded ground-motion pack.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MotionFileFormat {
    /// Strict PEER NGA / Pacific Engineering 4-line `.at2` header (in `g`).
    PeerAt2,
    /// OpenSees Gallery / Peknold 4-line `.at2` header (`NPTS=..., DT=... SEC`, units in `(g)`).
    OpenSeesAt2,
    /// Inline JSON sample array with explicit `dt_s` and `units`.
    Inline,
}

/// One admitted ground motion with full provenance, checksum, and deterministic scaling.
#[derive(Debug, Clone, PartialEq)]
pub struct AdmittedGroundMotion {
    /// Unique identifier within the pack.
    pub id: String,
    /// Recording station name or code.
    pub station: String,
    /// Earthquake event name / date.
    pub event: String,
    /// Horizontal component orientation (e.g. `NS`, `EW`, `H1`).
    pub component: String,
    /// Declared physical units of the raw payload before SI conversion.
    pub raw_units: AccelerationUnit,
    /// Source file format.
    pub format: MotionFileFormat,
    /// Relative path (when loaded from disk).
    pub source_path: Option<String>,
    /// BLAKE3 hex digest of the raw payload bytes (or canonical inline payload).
    pub content_blake3: String,
    /// Optional upstream SHA-256 hex string declared in provenance metadata.
    pub declared_sha256: Option<String>,
    /// Declared scaling policy.
    pub scaling: MotionScaling,
    /// Resolved dimensionless amplitude multiplier applied to the raw SI record.
    pub resolved_scale_factor: f64,
    /// Unscaled SI ground-motion record retained verbatim.
    pub raw_record: GroundMotionRecord,
}

impl AdmittedGroundMotion {
    /// Peak ground acceleration after applying `resolved_scale_factor` [m/s^2].
    #[must_use]
    pub fn scaled_pga_m_s2(&self) -> f64 {
        self.raw_record.peak_ground_acceleration() * self.resolved_scale_factor.abs()
    }

    /// Scaled acceleration trace in m/s^2 with optional exact piecewise-linear
    /// timestep subdivision (`dt_eff = dt_raw / dt_substeps`).
    ///
    /// For `dt_substeps == 1`, returns `(raw * scale, dt_raw)` without adding
    /// samples. For `dt_substeps >= 2`, inserts `dt_substeps - 1` linearly
    /// interpolated points inside each raw interval so halving `dt` integrates
    /// the exact same continuous piecewise-linear ground acceleration trace.
    ///
    /// # Errors
    /// Refuses `dt_substeps == 0` or `dt_substeps > 16`, or any non-finite scaled sample.
    #[allow(clippy::cast_precision_loss)]
    pub fn scaled_acceleration_m_s2(
        &self,
        dt_substeps: usize,
    ) -> Result<(Vec<f64>, f64), RecordedPackError> {
        if dt_substeps == 0 || dt_substeps > 16 {
            return Err(RecordedPackError::InvalidField {
                field: "dt_substeps".to_owned(),
                reason: format!("dt_substeps must lie in 1..=16, got {dt_substeps}"),
            });
        }
        let raw = self.raw_record.acceleration_m_s2();
        let scale = self.resolved_scale_factor;
        let dt_eff = self.raw_record.dt_s() / dt_substeps as f64;
        if !dt_eff.is_finite() || dt_eff <= 0.0 {
            return Err(RecordedPackError::InvalidField {
                field: "dt_substeps".to_owned(),
                reason: "subdivided dt must be positive and finite".to_owned(),
            });
        }
        if dt_substeps == 1 {
            let mut out = Vec::with_capacity(raw.len());
            for &a in raw {
                let s = a * scale;
                if !s.is_finite() {
                    return Err(RecordedPackError::InvalidField {
                        field: format!("motions.{}.scaling", self.id),
                        reason: "scaled acceleration sample is not finite".to_owned(),
                    });
                }
                out.push(s);
            }
            return Ok((out, dt_eff));
        }

        let n_out = (raw.len() - 1) * dt_substeps + 1;
        let mut out = Vec::with_capacity(n_out);
        for pair in raw.windows(2) {
            let a0 = pair[0] * scale;
            let a1 = pair[1] * scale;
            if !a0.is_finite() || !a1.is_finite() {
                return Err(RecordedPackError::InvalidField {
                    field: format!("motions.{}.scaling", self.id),
                    reason: "scaled acceleration sample is not finite".to_owned(),
                });
            }
            for k in 0..dt_substeps {
                let frac = k as f64 / dt_substeps as f64;
                out.push(a0 + frac * (a1 - a0));
            }
        }
        if let Some(&last) = raw.last() {
            let s = last * scale;
            if !s.is_finite() {
                return Err(RecordedPackError::InvalidField {
                    field: format!("motions.{}.scaling", self.id),
                    reason: "scaled acceleration sample is not finite".to_owned(),
                });
            }
            out.push(s);
        }
        Ok((out, dt_eff))
    }

    /// Compute the exact continuous-peak linear response spectrum of this
    /// scaled ground motion at `periods_s` and `damping_ratio`.
    ///
    /// # Errors
    /// Propagates invalid period/damping/controls or scaling failures.
    pub fn scaled_linear_response_spectrum(
        &self,
        periods_s: &[f64],
        damping_ratio: f64,
        controls: LinearSdofControls,
    ) -> Result<LinearResponseSpectrum, LinearSdofError> {
        let scaled: Vec<f64> = self
            .raw_record
            .acceleration_m_s2()
            .iter()
            .map(|&a| a * self.resolved_scale_factor)
            .collect();
        let rec = GroundMotionRecord::try_new(
            self.raw_record.dt_s(),
            scaled,
            AccelerationUnit::MetresPerSecondSquared,
        )
        .map_err(|_| LinearSdofError::Invalid("scaled ground motion record is invalid"))?;
        rec.linear_response_spectrum(periods_s, damping_ratio, periods_s.len(), controls, || false)
    }
}

/// Complete, checksum-verified, licence-admitted recorded ground-motion pack.
#[derive(Debug, Clone, PartialEq)]
pub struct AdmittedMotionPack {
    /// Pack identifier.
    pub pack_id: String,
    /// Upstream data source / archive citation.
    pub source: String,
    /// Explicit redistribution/usage licence identifier (guaranteed non-empty).
    pub license: String,
    /// Optional attribution / copyright notice.
    pub attribution: Option<String>,
    /// BLAKE3 digest of the raw manifest bytes.
    pub manifest_blake3: String,
    /// Admitted motions in declared manifest order.
    pub motions: Vec<AdmittedGroundMotion>,
}

impl AdmittedMotionPack {
    /// Admit a recorded ground-motion pack from a JSON manifest file on disk.
    ///
    /// Relative motion paths are resolved against the manifest's parent directory.
    ///
    /// # Errors
    /// Refuses missing/empty `license` or `source`, malformed JSON, invalid
    /// units/scaling, checksum mismatch, or unreadable/malformed motion files.
    pub fn load_from_file(
        manifest_path: &Path,
        max_samples_per_motion: usize,
    ) -> Result<Self, RecordedPackError> {
        let bytes = fs::read(manifest_path).map_err(|e| RecordedPackError::Io {
            path: manifest_path.display().to_string(),
            detail: e.to_string(),
        })?;
        if bytes.len() > MAX_MANIFEST_BYTES {
            return Err(RecordedPackError::JsonSyntax(format!(
                "manifest exceeds {MAX_MANIFEST_BYTES} bytes"
            )));
        }
        let text = std::str::from_utf8(&bytes).map_err(|e| {
            RecordedPackError::JsonSyntax(format!("manifest is not valid UTF-8: {e}"))
        })?;
        let base_dir = manifest_path.parent().unwrap_or_else(|| Path::new("."));
        Self::parse_and_admit(text, Some(base_dir), max_samples_per_motion)
    }

    /// Parse and admit a pack manifest from JSON text. When `base_dir` is `Some`,
    /// file-backed motions resolve relative to `base_dir`.
    ///
    /// # Errors
    /// Same fail-closed validation contract as [`Self::load_from_file`].
    #[allow(clippy::too_many_lines)]
    pub fn parse_and_admit(
        manifest_json: &str,
        base_dir: Option<&Path>,
        max_samples_per_motion: usize,
    ) -> Result<Self, RecordedPackError> {
        if manifest_json.len() > MAX_MANIFEST_BYTES {
            return Err(RecordedPackError::JsonSyntax(format!(
                "manifest exceeds {MAX_MANIFEST_BYTES} bytes"
            )));
        }
        let manifest_blake3 = hash_bytes(manifest_json.as_bytes()).to_hex();
        let root = parse_json(manifest_json)?;
        let obj = as_obj(&root, "root")?;

        let schema = req_nonempty_str(obj, "schema", "schema")?;
        if schema != RECORDED_MOTION_PACK_SCHEMA {
            return Err(RecordedPackError::UnsupportedSchema(schema.to_owned()));
        }

        // Licence check is mandatory and fail-closed before reading any record.
        let license = match obj.get("license").or_else(|| obj.get("licence")) {
            Some(JVal::Str(s)) if !s.trim().is_empty() => s.trim().to_owned(),
            _ => return Err(RecordedPackError::MissingLicense),
        };
        let source = match obj.get("source") {
            Some(JVal::Str(s)) if !s.trim().is_empty() => s.trim().to_owned(),
            _ => return Err(RecordedPackError::MissingSource),
        };
        let pack_id = req_nonempty_str(obj, "pack_id", "pack_id")?.to_owned();
        let attribution = match obj.get("attribution") {
            None | Some(JVal::Null) => None,
            Some(JVal::Str(s)) if !s.trim().is_empty() => Some(s.trim().to_owned()),
            Some(JVal::Str(_)) => None,
            _ => {
                return Err(RecordedPackError::InvalidField {
                    field: "attribution".to_owned(),
                    reason: "must be a string or null".to_owned(),
                });
            }
        };

        let motions_arr = match obj.get("motions") {
            Some(JVal::Arr(arr)) if !arr.is_empty() => arr,
            _ => {
                return Err(RecordedPackError::InvalidField {
                    field: "motions".to_owned(),
                    reason: "must be a non-empty array".to_owned(),
                });
            }
        };

        let mut seen_ids = BTreeSet::new();
        let mut motions = Vec::with_capacity(motions_arr.len());
        for (idx, item) in motions_arr.iter().enumerate() {
            let scope = format!("motions[{idx}]");
            let mobj = as_obj(item, &scope)?;
            let id = req_nonempty_str(mobj, "id", &format!("{scope}.id"))?.to_owned();
            if !seen_ids.insert(id.clone()) {
                return Err(RecordedPackError::DuplicateMotionId(id));
            }
            let station =
                req_nonempty_str(mobj, "station", &format!("{scope}.station"))?.to_owned();
            let event = req_nonempty_str(mobj, "event", &format!("{scope}.event"))?.to_owned();
            let component =
                req_nonempty_str(mobj, "component", &format!("{scope}.component"))?.to_owned();
            let units_str = req_nonempty_str(mobj, "units", &format!("{scope}.units"))?;
            let raw_units = parse_units(units_str, &format!("{scope}.units"))?;
            let format_str = req_nonempty_str(mobj, "format", &format!("{scope}.format"))?;
            let format = parse_format(format_str, &format!("{scope}.format"))?;
            let scaling = parse_scaling(
                mobj.get("scaling").ok_or_else(|| RecordedPackError::InvalidField {
                    field: format!("{scope}.scaling"),
                    reason: "missing required scaling object".to_owned(),
                })?,
                &format!("{scope}.scaling"),
            )?;
            let expected_blake3 = opt_nonempty_str(mobj, "blake3", &format!("{scope}.blake3"))?;
            let declared_sha256 = opt_nonempty_str(mobj, "sha256", &format!("{scope}.sha256"))?;

            let (raw_record, content_blake3, source_path) = match format {
                MotionFileFormat::Inline => {
                    let dt_s = req_pos_f64(mobj, "dt_s", &format!("{scope}.dt_s"))?;
                    let samples_arr = match mobj.get("samples") {
                        Some(JVal::Arr(a)) if a.len() >= 2 => a,
                        _ => {
                            return Err(RecordedPackError::InvalidField {
                                field: format!("{scope}.samples"),
                                reason: "inline motion requires at least 2 numeric samples"
                                    .to_owned(),
                            });
                        }
                    };
                    if samples_arr.len() > max_samples_per_motion {
                        return Err(RecordedPackError::Record {
                            motion_id: id,
                            source: GroundMotionRecordError::SampleLimit {
                                requested: samples_arr.len(),
                                maximum: max_samples_per_motion,
                            },
                        });
                    }
                    let mut samples = Vec::with_capacity(samples_arr.len());
                    let mut hash_buf = Vec::with_capacity(samples_arr.len() * 8 + 8);
                    hash_buf.extend_from_slice(&dt_s.to_le_bytes());
                    for (si, sv) in samples_arr.iter().enumerate() {
                        let v = as_f64(sv, &format!("{scope}.samples[{si}]"))?;
                        samples.push(v);
                        hash_buf.extend_from_slice(&v.to_le_bytes());
                    }
                    let digest = hash_bytes(&hash_buf).to_hex();
                    if let Some(exp) = &expected_blake3
                        && !exp.eq_ignore_ascii_case(&digest)
                    {
                        return Err(RecordedPackError::ChecksumMismatch {
                            motion_id: id,
                            expected_blake3: exp.clone(),
                            actual_blake3: digest,
                        });
                    }
                    let rec = GroundMotionRecord::try_new(dt_s, samples, raw_units).map_err(
                        |source| RecordedPackError::Record {
                            motion_id: id.clone(),
                            source,
                        },
                    )?;
                    (rec, digest, None)
                }
                MotionFileFormat::PeerAt2 | MotionFileFormat::OpenSeesAt2 => {
                    let rel_path =
                        req_nonempty_str(mobj, "path", &format!("{scope}.path"))?.to_owned();
                    let full_path = match base_dir {
                        Some(dir) => dir.join(&rel_path),
                        None => Path::new(&rel_path).to_path_buf(),
                    };
                    let raw_bytes = fs::read(&full_path).map_err(|e| RecordedPackError::Io {
                        path: full_path.display().to_string(),
                        detail: e.to_string(),
                    })?;
                    if raw_bytes.len() > MAX_MOTION_FILE_BYTES {
                        return Err(RecordedPackError::InvalidField {
                            field: format!("{scope}.path"),
                            reason: format!(
                                "motion file exceeds {MAX_MOTION_FILE_BYTES} bytes"
                            ),
                        });
                    }
                    let digest = hash_bytes(&raw_bytes).to_hex();
                    if let Some(exp) = &expected_blake3
                        && !exp.eq_ignore_ascii_case(&digest)
                    {
                        return Err(RecordedPackError::ChecksumMismatch {
                            motion_id: id,
                            expected_blake3: exp.clone(),
                            actual_blake3: digest,
                        });
                    }
                    let raw_text = std::str::from_utf8(&raw_bytes).map_err(|e| {
                        RecordedPackError::InvalidField {
                            field: format!("{scope}.path"),
                            reason: format!("motion file is not valid UTF-8: {e}"),
                        }
                    })?;
                    let rec = match format {
                        MotionFileFormat::PeerAt2 => {
                            if raw_units != AccelerationUnit::StandardGravity {
                                return Err(RecordedPackError::InvalidField {
                                    field: format!("{scope}.units"),
                                    reason: "peer-at2 format requires units `g`".to_owned(),
                                });
                            }
                            GroundMotionRecord::from_peer_at2(raw_text, max_samples_per_motion)
                        }
                        MotionFileFormat::OpenSeesAt2 => {
                            parse_opensees_at2(raw_text, raw_units, max_samples_per_motion)
                        }
                        MotionFileFormat::Inline => unreachable!(),
                    }
                    .map_err(|source| RecordedPackError::Record {
                        motion_id: id.clone(),
                        source,
                    })?;
                    (rec, digest, Some(rel_path))
                }
            };

            let resolved_scale_factor = resolve_scale_factor(&id, &raw_record, scaling)?;
            motions.push(AdmittedGroundMotion {
                id,
                station,
                event,
                component,
                raw_units,
                format,
                source_path,
                content_blake3,
                declared_sha256,
                scaling,
                resolved_scale_factor,
                raw_record,
            });
        }

        Ok(Self {
            pack_id,
            source,
            license,
            attribution,
            manifest_blake3,
            motions,
        })
    }
}

/// Parse a 4-line OpenSees Gallery / Peknold `.at2` acceleration history.
///
/// Requires explicit `NPTS=<N>` and `DT=<dt> SEC` metadata on line 4 and exact
/// sample count agreement with `NPTS`.
pub fn parse_opensees_at2(
    text: &str,
    units: AccelerationUnit,
    maximum_samples: usize,
) -> Result<GroundMotionRecord, GroundMotionRecordError> {
    use GroundMotionRecordError as Error;
    let mut lines = text.lines().filter(|line| !line.trim().is_empty());
    let _title = lines.next().ok_or(Error::Invalid("missing AT2 title"))?;
    let _desc = lines
        .next()
        .ok_or(Error::Invalid("missing AT2 description"))?;
    let units_line = lines
        .next()
        .ok_or(Error::Invalid("missing AT2 units line"))?;
    let units_lower = units_line.to_ascii_lowercase();
    let unit_ok = match units {
        AccelerationUnit::StandardGravity => {
            units_lower.contains("(g)") || units_lower.contains("units of g")
        }
        AccelerationUnit::MetresPerSecondSquared => {
            units_lower.contains("m/s^2") || units_lower.contains("m/s2")
        }
        AccelerationUnit::CentimetresPerSecondSquared => {
            units_lower.contains("cm/s^2")
                || units_lower.contains("cm/s2")
                || units_lower.contains("gal")
        }
    };
    if !unit_ok {
        return Err(Error::Invalid(
            "AT2 units header disagrees with declared manifest units",
        ));
    }
    let metadata = lines
        .next()
        .ok_or(Error::Invalid("missing NPTS/DT metadata"))?;
    let fields: Vec<_> = metadata
        .split(|c: char| c.is_ascii_whitespace() || c == ',' || c == '=')
        .filter(|field| !field.is_empty())
        .collect();
    let find_field = |key: &str| -> Result<(usize, &str), Error> {
        let mut matches = fields
            .iter()
            .enumerate()
            .filter(|(_, value)| value.eq_ignore_ascii_case(key));
        let (index, _) = matches.next().ok_or(Error::Invalid("missing NPTS or DT"))?;
        if matches.next().is_some() {
            return Err(Error::Invalid("duplicate NPTS or DT"));
        }
        let value = fields
            .get(index + 1)
            .copied()
            .ok_or(Error::Invalid("missing NPTS/DT value"))?;
        Ok((index, value))
    };
    let count = find_field("NPTS")?
        .1
        .parse::<usize>()
        .map_err(|_| Error::Invalid("invalid NPTS"))?;
    if count < 2 {
        return Err(Error::Invalid("NPTS must be at least two"));
    }
    if count > maximum_samples {
        return Err(Error::SampleLimit {
            requested: count,
            maximum: maximum_samples,
        });
    }
    let (dt_index, dt_value) = find_field("DT")?;
    if fields
        .get(dt_index + 2)
        .is_none_or(|u| !u.eq_ignore_ascii_case("SEC"))
    {
        return Err(Error::Invalid("DT must explicitly use SEC"));
    }
    let dt_s = dt_value
        .replace(['D', 'd'], "E")
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite() && *v > 0.0)
        .ok_or(Error::Invalid("invalid DT"))?;

    let mut samples = Vec::with_capacity(count);
    for tok in lines.flat_map(str::split_whitespace) {
        if samples.len() == count {
            return Err(Error::SampleCount {
                expected: count,
                actual: count + 1,
            });
        }
        let value = tok
            .replace(['D', 'd'], "E")
            .parse::<f64>()
            .map_err(|_| Error::Sample {
                index: samples.len(),
            })?;
        samples.push(value);
    }
    if samples.len() != count {
        return Err(Error::SampleCount {
            expected: count,
            actual: samples.len(),
        });
    }
    GroundMotionRecord::try_new(dt_s, samples, units)
}

fn resolve_scale_factor(
    motion_id: &str,
    record: &GroundMotionRecord,
    scaling: MotionScaling,
) -> Result<f64, RecordedPackError> {
    match scaling {
        MotionScaling::Factor(f) => {
            if !f.is_finite() || f <= 0.0 {
                return Err(RecordedPackError::InvalidField {
                    field: format!("motions.{motion_id}.scaling.value"),
                    reason: "scale factor must be finite and positive".to_owned(),
                });
            }
            Ok(f)
        }
        MotionScaling::TargetPgaG(target_g) => {
            let pga = record.peak_ground_acceleration();
            if !target_g.is_finite() || target_g <= 0.0 || !pga.is_finite() || pga <= 0.0 {
                return Err(RecordedPackError::InvalidField {
                    field: format!("motions.{motion_id}.scaling"),
                    reason: "PGA scaling requires positive target_pga_g and nonzero record PGA"
                        .to_owned(),
                });
            }
            Ok((target_g * STANDARD_GRAVITY_M_S2) / pga)
        }
        MotionScaling::TargetPsaG {
            target_psa_g,
            period_s,
            damping_ratio,
        } => {
            if !target_psa_g.is_finite() || target_psa_g <= 0.0 {
                return Err(RecordedPackError::InvalidField {
                    field: format!("motions.{motion_id}.scaling.value"),
                    reason: "PSA scaling requires positive target_psa_g".to_owned(),
                });
            }
            let spec = record
                .linear_response_spectrum(
                    &[period_s],
                    damping_ratio,
                    1,
                    LinearSdofControls {
                        maximum_samples: record.acceleration_m_s2().len().max(10_000),
                        maximum_acceleration_zeros_per_interval: 256,
                        maximum_transition_evaluations: 1_000_000,
                        maximum_bisections_per_extremum: 128,
                        extremum_time_tolerance_s: 1.0e-11,
                    },
                    || false,
                )
                .map_err(|e| RecordedPackError::Spectrum {
                    motion_id: motion_id.to_owned(),
                    detail: format!("{e:?}"),
                })?;
            let psa = spec.points[0].pseudo_spectral_acceleration_m_s2;
            if !psa.is_finite() || psa <= 0.0 {
                return Err(RecordedPackError::InvalidField {
                    field: format!("motions.{motion_id}.scaling"),
                    reason: "record PSA at conditioning period must be positive".to_owned(),
                });
            }
            Ok((target_psa_g * STANDARD_GRAVITY_M_S2) / psa)
        }
    }
}

/// Summary of an anytime-valid sequential exceedance probability estimate with
/// explicit accounting of refused ground motions (e.g., `frankensim-dzl4c`
/// concrete compression domain refusals at large drift).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SequentialExceedanceSummary {
    /// Total motions attempted (converged + refused).
    pub attempted: u32,
    /// Motions whose nonlinear time history converged.
    pub converged: u32,
    /// Motions whose nonlinear time history exceeded the drift limit.
    pub exceedances: u32,
    /// Motions refused by the structural solver (counted openly, never dropped).
    pub refused: u32,
    /// Empirical exceedance rate among converged motions (`exceedances / converged`),
    /// or `NaN` when `converged == 0`.
    pub empirical_p_converged: f64,
    /// Conservative exceedance rate counting every refused motion as an exceedance
    /// (`(exceedances + refused) / attempted`).
    pub empirical_p_conservative: f64,
    /// Anytime-valid confidence-sequence lower bound on conservative exceedance probability.
    pub cs_lower: f64,
    /// Anytime-valid confidence-sequence center on conservative exceedance probability.
    pub cs_center: f64,
    /// Anytime-valid confidence-sequence upper bound on conservative exceedance probability.
    pub cs_upper: f64,
    /// Anytime-valid confidence-sequence half-width (radius).
    pub cs_radius: f64,
}

/// Anytime-valid sequential tracker for drift exceedance over recorded motions,
/// keeping solver refusals visible and counting them conservatively in the
/// safety upper bound rather than silently dropping them.
#[derive(Debug, Clone)]
pub struct SequentialExceedanceTracker {
    cs: GaussianMixtureCs,
    converged: u32,
    exceedances: u32,
    refused: u32,
}

impl SequentialExceedanceTracker {
    /// Create a new tracker with significance level `alpha` in `(0, 1)`.
    #[must_use]
    pub fn new(alpha: f64) -> Self {
        Self {
            cs: GaussianMixtureCs::new(0.5, 8.0, alpha),
            converged: 0,
            exceedances: 0,
            refused: 0,
        }
    }

    /// Record a converged motion outcome (`exceeded = peak_drift > drift_limit`).
    pub fn observe_converged(&mut self, exceeded: bool) {
        self.converged += 1;
        if exceeded {
            self.exceedances += 1;
        }
        self.cs.observe(if exceeded { 1.0 } else { 0.0 });
    }

    /// Record a refused motion openly (never dropped; conservatively treated as
    /// exceeding the safety criterion in the sequential confidence sequence).
    pub fn observe_refused(&mut self) {
        self.refused += 1;
        self.cs.observe(1.0);
    }

    /// Current anytime-valid summary, or `None` before any motion is observed.
    #[must_use]
    pub fn summary(&self) -> Option<SequentialExceedanceSummary> {
        let attempted = self.converged + self.refused;
        if attempted == 0 {
            return None;
        }
        let (center, radius) = self.cs.interval()?;
        let cs_lower = (center - radius).clamp(0.0, 1.0);
        let cs_upper = (center + radius).clamp(0.0, 1.0);
        let empirical_p_converged = if self.converged > 0 {
            f64::from(self.exceedances) / f64::from(self.converged)
        } else {
            f64::NAN
        };
        let empirical_p_conservative =
            f64::from(self.exceedances + self.refused) / f64::from(attempted);
        Some(SequentialExceedanceSummary {
            attempted,
            converged: self.converged,
            exceedances: self.exceedances,
            refused: self.refused,
            empirical_p_converged,
            empirical_p_conservative,
            cs_lower,
            cs_center: center.clamp(0.0, 1.0),
            cs_upper,
            cs_radius: radius,
        })
    }
}

// -----------------------------------------------------------------------------
// Minimal strict RFC-8259 JSON parser (pure Rust, zero external crates).
// -----------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum JVal {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<JVal>),
    Obj(BTreeMap<String, JVal>),
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
    depth: usize,
}

fn parse_json(text: &str) -> Result<JVal, RecordedPackError> {
    let mut p = JsonParser {
        bytes: text.as_bytes(),
        pos: 0,
        depth: 0,
    };
    let val = p.parse_value()?;
    p.skip_ws();
    if p.pos != p.bytes.len() {
        return Err(RecordedPackError::JsonSyntax(format!(
            "trailing characters at byte {}",
            p.pos
        )));
    }
    Ok(val)
}

impl<'a> JsonParser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b' ' | b'\t' | b'\r' | b'\n')
        {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self) -> Result<JVal, RecordedPackError> {
        self.skip_ws();
        let b = self.peek().ok_or_else(|| {
            RecordedPackError::JsonSyntax("unexpected end of JSON input".to_owned())
        })?;
        match b {
            b'{' => self.parse_object(),
            b'[' => self.parse_array(),
            b'"' => self.parse_string().map(JVal::Str),
            b't' => self.parse_literal(b"true", JVal::Bool(true)),
            b'f' => self.parse_literal(b"false", JVal::Bool(false)),
            b'n' => self.parse_literal(b"null", JVal::Null),
            b'-' | b'0'..=b'9' => self.parse_number().map(JVal::Num),
            other => Err(RecordedPackError::JsonSyntax(format!(
                "unexpected byte 0x{other:02x} at offset {}",
                self.pos
            ))),
        }
    }

    fn parse_literal(&mut self, lit: &[u8], val: JVal) -> Result<JVal, RecordedPackError> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(RecordedPackError::JsonSyntax(format!(
                "invalid literal at byte {}",
                self.pos
            )))
        }
    }

    fn parse_object(&mut self) -> Result<JVal, RecordedPackError> {
        self.depth += 1;
        if self.depth > MAX_JSON_DEPTH {
            return Err(RecordedPackError::JsonSyntax(
                "JSON nesting depth limit exceeded".to_owned(),
            ));
        }
        self.pos += 1; // '{'
        self.skip_ws();
        let mut map = BTreeMap::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(JVal::Obj(map));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(RecordedPackError::JsonSyntax(format!(
                    "expected string key at byte {}",
                    self.pos
                )));
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(RecordedPackError::JsonSyntax(format!(
                    "expected `:` after key `{key}` at byte {}",
                    self.pos
                )));
            }
            self.pos += 1;
            let val = self.parse_value()?;
            if map.insert(key.clone(), val).is_some() {
                return Err(RecordedPackError::JsonSyntax(format!(
                    "duplicate JSON key `{key}`"
                )));
            }
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(JVal::Obj(map));
                }
                _ => {
                    return Err(RecordedPackError::JsonSyntax(format!(
                        "expected `,` or `}}` at byte {}",
                        self.pos
                    )));
                }
            }
        }
    }

    fn parse_array(&mut self) -> Result<JVal, RecordedPackError> {
        self.depth += 1;
        if self.depth > MAX_JSON_DEPTH {
            return Err(RecordedPackError::JsonSyntax(
                "JSON nesting depth limit exceeded".to_owned(),
            ));
        }
        self.pos += 1; // '['
        self.skip_ws();
        let mut arr = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(JVal::Arr(arr));
        }
        loop {
            let val = self.parse_value()?;
            arr.push(val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(JVal::Arr(arr));
                }
                _ => {
                    return Err(RecordedPackError::JsonSyntax(format!(
                        "expected `,` or `]` at byte {}",
                        self.pos
                    )));
                }
            }
        }
    }

    fn parse_string(&mut self) -> Result<String, RecordedPackError> {
        self.pos += 1; // '"'
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let esc = *self.bytes.get(self.pos).ok_or_else(|| {
                        RecordedPackError::JsonSyntax("unterminated escape sequence".to_owned())
                    })?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let hex_bytes = self
                                .bytes
                                .get(self.pos..self.pos + 4)
                                .ok_or_else(|| {
                                    RecordedPackError::JsonSyntax(
                                        "truncated \\uXXXX escape".to_owned(),
                                    )
                                })?;
                            self.pos += 4;
                            let hex = std::str::from_utf8(hex_bytes).map_err(|_| {
                                RecordedPackError::JsonSyntax("invalid \\uXXXX escape".to_owned())
                            })?;
                            let code = u32::from_str_radix(hex, 16).map_err(|_| {
                                RecordedPackError::JsonSyntax("invalid \\uXXXX hex".to_owned())
                            })?;
                            let ch = char::from_u32(code).ok_or_else(|| {
                                RecordedPackError::JsonSyntax(
                                    "unsupported unicode scalar in \\uXXXX".to_owned(),
                                )
                            })?;
                            out.push(ch);
                        }
                        _ => {
                            return Err(RecordedPackError::JsonSyntax(format!(
                                "invalid escape at byte {}",
                                self.pos - 1
                            )));
                        }
                    }
                }
                c if c < 0x20 => {
                    return Err(RecordedPackError::JsonSyntax(format!(
                        "unescaped control byte 0x{c:02x} in string"
                    )));
                }
                c if c < 0x80 => out.push(c as char),
                _ => {
                    let start = self.pos - 1;
                    let rest = std::str::from_utf8(&self.bytes[start..]).map_err(|_| {
                        RecordedPackError::JsonSyntax("invalid UTF-8 in string".to_owned())
                    })?;
                    let ch = rest.chars().next().ok_or_else(|| {
                        RecordedPackError::JsonSyntax("invalid UTF-8 char".to_owned())
                    })?;
                    out.push(ch);
                    self.pos = start + ch.len_utf8();
                }
            }
        }
        Err(RecordedPackError::JsonSyntax(
            "unterminated JSON string".to_owned(),
        ))
    }

    fn parse_number(&mut self) -> Result<f64, RecordedPackError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        let mut digits = 0usize;
        while self.peek().is_some_and(|b| b.is_ascii_digit()) {
            self.pos += 1;
            digits += 1;
        }
        if digits == 0 {
            return Err(RecordedPackError::JsonSyntax(format!(
                "malformed number at byte {start}"
            )));
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            let mut frac = 0usize;
            while self.peek().is_some_and(|b| b.is_ascii_digit()) {
                self.pos += 1;
                frac += 1;
            }
            if frac == 0 {
                return Err(RecordedPackError::JsonSyntax(format!(
                    "malformed fractional number at byte {start}"
                )));
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            let mut exp = 0usize;
            while self.peek().is_some_and(|b| b.is_ascii_digit()) {
                self.pos += 1;
                exp += 1;
            }
            if exp == 0 {
                return Err(RecordedPackError::JsonSyntax(format!(
                    "malformed exponent at byte {start}"
                )));
            }
        }
        let slice = std::str::from_utf8(&self.bytes[start..self.pos]).map_err(|_| {
            RecordedPackError::JsonSyntax(format!("invalid UTF-8 number at byte {start}"))
        })?;
        let val = slice.parse::<f64>().map_err(|_| {
            RecordedPackError::JsonSyntax(format!("unparseable number `{slice}` at byte {start}"))
        })?;
        if !val.is_finite() {
            return Err(RecordedPackError::JsonSyntax(format!(
                "non-finite number `{slice}` at byte {start}"
            )));
        }
        Ok(val)
    }
}

fn as_obj<'a>(v: &'a JVal, field: &str) -> Result<&'a BTreeMap<String, JVal>, RecordedPackError> {
    match v {
        JVal::Obj(m) => Ok(m),
        _ => Err(RecordedPackError::InvalidField {
            field: field.to_owned(),
            reason: "must be a JSON object".to_owned(),
        }),
    }
}

fn as_f64(v: &JVal, field: &str) -> Result<f64, RecordedPackError> {
    match v {
        JVal::Num(n) if n.is_finite() => Ok(*n),
        _ => Err(RecordedPackError::InvalidField {
            field: field.to_owned(),
            reason: "must be a finite number".to_owned(),
        }),
    }
}

fn req_nonempty_str<'a>(
    obj: &'a BTreeMap<String, JVal>,
    key: &str,
    field: &str,
) -> Result<&'a str, RecordedPackError> {
    match obj.get(key) {
        Some(JVal::Str(s)) if !s.trim().is_empty() => Ok(s.trim()),
        _ => Err(RecordedPackError::InvalidField {
            field: field.to_owned(),
            reason: "must be a non-empty string".to_owned(),
        }),
    }
}

fn opt_nonempty_str(
    obj: &BTreeMap<String, JVal>,
    key: &str,
    field: &str,
) -> Result<Option<String>, RecordedPackError> {
    match obj.get(key) {
        None | Some(JVal::Null) => Ok(None),
        Some(JVal::Str(s)) if !s.trim().is_empty() => Ok(Some(s.trim().to_owned())),
        _ => Err(RecordedPackError::InvalidField {
            field: field.to_owned(),
            reason: "must be a non-empty string or null".to_owned(),
        }),
    }
}

fn req_pos_f64(
    obj: &BTreeMap<String, JVal>,
    key: &str,
    field: &str,
) -> Result<f64, RecordedPackError> {
    let v = obj
        .get(key)
        .ok_or_else(|| RecordedPackError::InvalidField {
            field: field.to_owned(),
            reason: "missing required numeric field".to_owned(),
        })
        .and_then(|n| as_f64(n, field))?;
    if v <= 0.0 {
        return Err(RecordedPackError::InvalidField {
            field: field.to_owned(),
            reason: format!("must be strictly positive, got {v}"),
        });
    }
    Ok(v)
}

fn parse_units(s: &str, field: &str) -> Result<AccelerationUnit, RecordedPackError> {
    match s.to_ascii_lowercase().as_str() {
        "g" => Ok(AccelerationUnit::StandardGravity),
        "m/s^2" | "m/s2" => Ok(AccelerationUnit::MetresPerSecondSquared),
        "cm/s^2" | "cm/s2" | "gal" => Ok(AccelerationUnit::CentimetresPerSecondSquared),
        other => Err(RecordedPackError::InvalidField {
            field: field.to_owned(),
            reason: format!("unsupported acceleration units `{other}`; use g, m/s^2, or cm/s^2"),
        }),
    }
}

fn parse_format(s: &str, field: &str) -> Result<MotionFileFormat, RecordedPackError> {
    match s.to_ascii_lowercase().as_str() {
        "peer-at2" => Ok(MotionFileFormat::PeerAt2),
        "opensees-at2" => Ok(MotionFileFormat::OpenSeesAt2),
        "inline" => Ok(MotionFileFormat::Inline),
        other => Err(RecordedPackError::InvalidField {
            field: field.to_owned(),
            reason: format!(
                "unsupported motion format `{other}`; use peer-at2, opensees-at2, or inline"
            ),
        }),
    }
}

fn parse_scaling(v: &JVal, field: &str) -> Result<MotionScaling, RecordedPackError> {
    let obj = as_obj(v, field)?;
    let mode = req_nonempty_str(obj, "mode", &format!("{field}.mode"))?;
    let val = req_pos_f64(obj, "value", &format!("{field}.value"))?;
    match mode {
        "factor" => Ok(MotionScaling::Factor(val)),
        "pga_g" => Ok(MotionScaling::TargetPgaG(val)),
        "psa_g" => {
            let period_s = req_pos_f64(obj, "period_s", &format!("{field}.period_s"))?;
            let damping_ratio = obj
                .get("damping_ratio")
                .map(|n| as_f64(n, &format!("{field}.damping_ratio")))
                .transpose()?
                .unwrap_or(0.05);
            if !(0.0..1.0).contains(&damping_ratio) {
                return Err(RecordedPackError::InvalidField {
                    field: format!("{field}.damping_ratio"),
                    reason: format!("damping_ratio must lie in [0, 1), got {damping_ratio}"),
                });
            }
            Ok(MotionScaling::TargetPsaG {
                target_psa_g: val,
                period_s,
                damping_ratio,
            })
        }
        other => Err(RecordedPackError::InvalidField {
            field: format!("{field}.mode"),
            reason: format!("unsupported scaling mode `{other}`; use factor, pga_g, or psa_g"),
        }),
    }
}
