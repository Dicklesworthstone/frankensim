//! Coupled-workload roofline receipts and regression-band evaluation
//! (bead `frankensim-rc-1109-root-3gc12.15.4`).
//!
//! Parses and validates committed coupled-workload benchmark receipts
//! (`frankensim.coupled-bench-receipt.v1`) and per-workload regression bands
//! (`frankensim.coupled-bench-bands.v1`), and adjudicates candidate runs and
//! same-machine repeatability checks fail-closed.

#![deny(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

/// Schema identifier for coupled-workload roofline receipts.
pub const COUPLED_BENCH_RECEIPT_SCHEMA: &str = "frankensim.coupled-bench-receipt.v1";

/// Schema identifier for coupled-workload regression-band manifests.
pub const COUPLED_BENCH_BANDS_SCHEMA: &str = "frankensim.coupled-bench-bands.v1";

/// The five fixed coupled workloads required on record by bead `.15.4`.
pub const REQUIRED_WORKLOADS: [&str; 5] = [
    "gas_piston_lumped",
    "fe_thermal_contact_field",
    "drum_strike_audio",
    "instrument_note_reed",
    "cooling_cht_voxel",
];

/// Per-block wall-time attribution inside a coupled benchmark run.
#[derive(Debug, Clone, PartialEq)]
pub struct BlockFractionReceipt {
    /// Topological block index.
    pub block: usize,
    /// Block solver mode label.
    pub mode: String,
    /// Accumulated wall nanoseconds in this block.
    pub wall_ns: u64,
    /// Fraction of summed block wall time in `[0.0, 1.0]`.
    pub fraction: f64,
}

/// Retained coupled-workload benchmark receipt bound to a machine fingerprint
/// and content-addressed execution/input hash.
#[derive(Debug, Clone, PartialEq)]
pub struct CoupledBenchReceipt {
    /// Workload identifier.
    pub workload: String,
    /// Workload family (`lumped-coupled`, `field-coupled-fe`, etc.).
    pub category: String,
    /// Repository-relative input file or runner path.
    pub source_file: String,
    /// Build profile (`release` or `debug`).
    pub build_profile: String,
    /// Step, audio-sample, or cell count denominator.
    pub steps: u64,
    /// Denominator unit label (`step`, `audio_sample`, `voxel_cell`).
    pub step_unit: String,
    /// Simulated audio duration in seconds (for audio-rate workloads).
    pub audio_s: Option<f64>,
    /// Median wall-clock time across repetitions [s].
    pub wall_s: f64,
    /// Relative interquartile dispersion across repetitions.
    pub wall_iqr_ratio: f64,
    /// Median microseconds per denominator unit.
    pub us_per_step: f64,
    /// Wall seconds per audio second (for audio-rate workloads).
    pub wall_s_per_audio_s: Option<f64>,
    /// Measured heap allocations per step (`None` when crossing subprocess boundary).
    pub allocs_per_step: Option<f64>,
    /// Measured heap bytes allocated per step (`None` across subprocess boundary).
    pub bytes_alloc_per_step: Option<f64>,
    /// Peak live heap bytes observed during the timed window.
    pub peak_live_bytes: Option<u64>,
    /// Peak resident set size in bytes.
    pub peak_rss_bytes: u64,
    /// Worker thread count.
    pub threads: u32,
    /// 64-hex content-addressed plan, audio, or scene hash.
    pub plan_hash: String,
    /// 16-hex `fs-substrate` machine topology fingerprint.
    pub machine_fingerprint: String,
    /// Host CPU brand string.
    pub cpu_brand: String,
    /// Host logical CPU count.
    pub logical_cpus: u32,
    /// Host operating system.
    pub os: String,
    /// Host CPU architecture.
    pub arch: String,
    /// Per-block wall-time attribution entries.
    pub block_fractions: Vec<BlockFractionReceipt>,
}

/// Regression-band policy for one fixed coupled workload.
#[derive(Debug, Clone, PartialEq)]
pub struct WorkloadRegressionBand {
    /// Workload identifier.
    pub workload: String,
    /// Reference baseline wall time on the recorded host [s].
    pub baseline_wall_s: f64,
    /// Maximum allowed slowdown ratio (`candidate.wall_s / baseline_wall_s`).
    pub max_slowdown_ratio: f64,
    /// Maximum allowed relative spread between two back-to-back runs on the same host.
    pub noise_band_ratio: f64,
    /// Reference baseline peak RSS [bytes].
    pub baseline_peak_rss_bytes: u64,
    /// Maximum allowed peak RSS ratio (`candidate.peak_rss_bytes / baseline_peak_rss_bytes`).
    pub max_rss_ratio: f64,
    /// Reference baseline allocations per step (if in-process).
    pub baseline_allocs_per_step: Option<f64>,
    /// Maximum allowed additive allocation increase per step.
    pub max_alloc_increase_per_step: Option<f64>,
    /// 16-hex machine fingerprint of the bands' `reference_host`.
    pub machine_fingerprint: String,
    /// Build profile of the bands' `reference_host` (`release` or `debug`).
    pub build_profile: String,
}

/// Outcome of adjudicating one coupled workload against its regression band.
#[derive(Debug, Clone, PartialEq)]
pub enum CoupledBenchVerdict {
    /// Candidate is within every wall-time, memory, and allocation band.
    Pass {
        /// Workload identifier.
        workload: String,
        /// `candidate.wall_s / baseline_wall_s`.
        wall_ratio: f64,
        /// `candidate.peak_rss_bytes / baseline_peak_rss_bytes`.
        rss_ratio: f64,
        /// `candidate.allocs_per_step - baseline_allocs_per_step`, if tracked.
        alloc_delta: Option<f64>,
    },
    /// Candidate exceeded one or more regression bands.
    Regressed {
        /// Workload identifier.
        workload: String,
        /// Human-readable list of exceeded bands.
        reasons: Vec<String>,
    },
    /// Receipt or band input was missing or malformed.
    Invalid {
        /// Workload identifier.
        workload: String,
        /// Structural defect reason.
        reason: String,
    },
}

impl CoupledBenchVerdict {
    /// Whether this verdict passed cleanly.
    #[must_use]
    pub const fn is_pass(&self) -> bool {
        matches!(self, Self::Pass { .. })
    }

    /// Render this verdict as a single-line JSON object.
    #[must_use]
    pub fn to_json(&self) -> String {
        match self {
            Self::Pass {
                workload,
                wall_ratio,
                rss_ratio,
                alloc_delta,
            } => {
                let delta = alloc_delta.map_or_else(|| "null".to_string(), |d| format!("{d:.6}"));
                format!(
                    "{{\"workload\":\"{}\",\"verdict\":\"pass\",\"wall_ratio\":{wall_ratio:.6},\"rss_ratio\":{rss_ratio:.6},\"alloc_delta\":{delta}}}",
                    escape_json(workload)
                )
            }
            Self::Regressed { workload, reasons } => {
                let items: Vec<String> = reasons
                    .iter()
                    .map(|r| format!("\"{}\"", escape_json(r)))
                    .collect();
                format!(
                    "{{\"workload\":\"{}\",\"verdict\":\"regressed\",\"reasons\":[{}]}}",
                    escape_json(workload),
                    items.join(",")
                )
            }
            Self::Invalid { workload, reason } => format!(
                "{{\"workload\":\"{}\",\"verdict\":\"invalid\",\"reason\":\"{}\"}}",
                escape_json(workload),
                escape_json(reason)
            ),
        }
    }
}

#[derive(Debug, Clone)]
enum JVal {
    Null,
    Bool,
    Num(f64),
    Str(String),
    Arr(Vec<JVal>),
    Obj(BTreeMap<String, JVal>),
}

struct MiniJson<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> MiniJson<'a> {
    const fn new(src: &'a str) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn parse_root(mut self) -> Result<JVal, String> {
        let val = self.parse_val(0)?;
        self.skip_ws();
        if self.pos != self.bytes.len() {
            return Err(format!("trailing bytes at offset {}", self.pos));
        }
        Ok(val)
    }

    fn parse_val(&mut self, depth: usize) -> Result<JVal, String> {
        if depth > 32 {
            return Err("JSON nesting depth exceeded".to_string());
        }
        self.skip_ws();
        let Some(&ch) = self.bytes.get(self.pos) else {
            return Err("unexpected end of JSON".to_string());
        };
        match ch {
            b'{' => self.parse_obj(depth + 1),
            b'[' => self.parse_arr(depth + 1),
            b'"' => self.parse_str().map(JVal::Str),
            b't' => self.expect_lit(b"true").map(|()| JVal::Bool),
            b'f' => self.expect_lit(b"false").map(|()| JVal::Bool),
            b'n' => self.expect_lit(b"null").map(|()| JVal::Null),
            b'-' | b'0'..=b'9' => self.parse_num().map(JVal::Num),
            _ => Err(format!("unexpected byte 0x{ch:02x} at offset {}", self.pos)),
        }
    }

    fn expect_lit(&mut self, lit: &[u8]) -> Result<(), String> {
        if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(format!("invalid literal at offset {}", self.pos))
        }
    }

    fn parse_str(&mut self) -> Result<String, String> {
        if self.bytes.get(self.pos) != Some(&b'"') {
            return Err(format!("expected '\"' at offset {}", self.pos));
        }
        self.pos += 1;
        let start = self.pos;
        while let Some(&b) = self.bytes.get(self.pos) {
            if b == b'"' {
                let out = self.src[start..self.pos].to_owned();
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                break;
            }
            self.pos += 1;
        }
        let mut out = String::from(&self.src[start..self.pos]);
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            if b == b'"' {
                return Ok(out);
            }
            if b == b'\\' {
                let esc = *self
                    .bytes
                    .get(self.pos)
                    .ok_or_else(|| "unterminated escape".to_string())?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    _ => return Err(format!("unsupported escape at offset {}", self.pos)),
                }
            } else {
                let chunk_start = self.pos - 1;
                while let Some(&next) = self.bytes.get(self.pos) {
                    if next == b'"' || next == b'\\' {
                        break;
                    }
                    self.pos += 1;
                }
                out.push_str(&self.src[chunk_start..self.pos]);
            }
        }
        Err("unterminated JSON string".to_string())
    }

    fn parse_num(&mut self) -> Result<f64, String> {
        let start = self.pos;
        while self.pos < self.bytes.len()
            && matches!(
                self.bytes[self.pos],
                b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9'
            )
        {
            self.pos += 1;
        }
        let s = &self.src[start..self.pos];
        let v = s
            .parse::<f64>()
            .map_err(|_| format!("invalid number {s:?}"))?;
        if !v.is_finite() {
            return Err(format!("non-finite number {s:?}"));
        }
        Ok(v)
    }

    fn parse_arr(&mut self, depth: usize) -> Result<JVal, String> {
        self.pos += 1;
        let mut items = Vec::new();
        self.skip_ws();
        if self.bytes.get(self.pos) == Some(&b']') {
            self.pos += 1;
            return Ok(JVal::Arr(items));
        }
        loop {
            items.push(self.parse_val(depth)?);
            self.skip_ws();
            match self.bytes.get(self.pos) {
                Some(&b',') => self.pos += 1,
                Some(&b']') => {
                    self.pos += 1;
                    return Ok(JVal::Arr(items));
                }
                _ => return Err(format!("expected ',' or ']' at offset {}", self.pos)),
            }
        }
    }

    fn parse_obj(&mut self, depth: usize) -> Result<JVal, String> {
        self.pos += 1;
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.bytes.get(self.pos) == Some(&b'}') {
            self.pos += 1;
            return Ok(JVal::Obj(map));
        }
        loop {
            self.skip_ws();
            let key = self.parse_str()?;
            self.skip_ws();
            if self.bytes.get(self.pos) != Some(&b':') {
                return Err(format!("expected ':' at offset {}", self.pos));
            }
            self.pos += 1;
            let val = self.parse_val(depth)?;
            if map.insert(key.clone(), val).is_some() {
                return Err(format!("duplicate JSON key {key:?}"));
            }
            self.skip_ws();
            match self.bytes.get(self.pos) {
                Some(&b',') => self.pos += 1,
                Some(&b'}') => {
                    self.pos += 1;
                    return Ok(JVal::Obj(map));
                }
                _ => return Err(format!("expected ',' or '}}' at offset {}", self.pos)),
            }
        }
    }
}

fn escape_json(s: &str) -> String {
    use core::fmt::Write as _;
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => {
                let _ = write!(out, "\\u{:04x}", u32::from(c));
            }
            c => out.push(c),
        }
    }
    out
}

fn is_lower_hex(s: &str, len: usize) -> bool {
    s.len() == len && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn req_str<'a>(map: &'a BTreeMap<String, JVal>, key: &str) -> Result<&'a str, String> {
    match map.get(key) {
        Some(JVal::Str(s)) if !s.is_empty() => Ok(s.as_str()),
        _ => Err(format!("missing non-empty string field {key:?}")),
    }
}

fn req_f64(map: &BTreeMap<String, JVal>, key: &str) -> Result<f64, String> {
    match map.get(key) {
        Some(JVal::Num(v)) if v.is_finite() => Ok(*v),
        _ => Err(format!("missing finite number field {key:?}")),
    }
}

fn opt_f64(map: &BTreeMap<String, JVal>, key: &str) -> Result<Option<f64>, String> {
    match map.get(key) {
        None | Some(JVal::Null) => Ok(None),
        Some(JVal::Num(v)) if v.is_finite() => Ok(Some(*v)),
        _ => Err(format!("invalid optional number field {key:?}")),
    }
}

fn req_u64(map: &BTreeMap<String, JVal>, key: &str) -> Result<u64, String> {
    let v = req_f64(map, key)?;
    if v < 0.0 || v.fract() != 0.0 {
        return Err(format!("field {key:?} must be a non-negative integer"));
    }
    Ok(v as u64)
}

fn opt_u64(map: &BTreeMap<String, JVal>, key: &str) -> Result<Option<u64>, String> {
    match opt_f64(map, key)? {
        None => Ok(None),
        Some(v) if v >= 0.0 && v.fract() == 0.0 => Ok(Some(v as u64)),
        Some(_) => Err(format!("field {key:?} must be a non-negative integer")),
    }
}

fn parse_block_fractions(
    map: &BTreeMap<String, JVal>,
) -> Result<Vec<BlockFractionReceipt>, String> {
    let Some(JVal::Arr(items)) = map.get("block_fractions") else {
        return Err("missing array field \"block_fractions\"".to_string());
    };
    let mut blocks = Vec::with_capacity(items.len());
    let mut sum_frac = 0.0_f64;
    for item in items {
        let JVal::Obj(bm) = item else {
            return Err("block_fractions element must be a JSON object".to_string());
        };
        let block = req_u64(bm, "block")? as usize;
        let mode = req_str(bm, "mode")?.to_string();
        let wall_ns = req_u64(bm, "wall_ns")?;
        let fraction = req_f64(bm, "fraction")?;
        if !(0.0..=1.001).contains(&fraction) {
            return Err(format!("block {block} fraction {fraction} out of [0, 1]"));
        }
        sum_frac += fraction;
        blocks.push(BlockFractionReceipt {
            block,
            mode,
            wall_ns,
            fraction,
        });
    }
    if !blocks.is_empty() && (sum_frac - 1.0).abs() > 1.0e-2 {
        return Err(format!(
            "block_fractions sum {sum_frac:.6} does not equal 1.0 within 0.01"
        ));
    }
    Ok(blocks)
}

fn parse_one_receipt(line: &str) -> Result<CoupledBenchReceipt, String> {
    let JVal::Obj(map) = MiniJson::new(line).parse_root()? else {
        return Err("receipt line must be a JSON object".to_string());
    };
    let schema = req_str(&map, "schema")?;
    if schema != COUPLED_BENCH_RECEIPT_SCHEMA {
        return Err(format!(
            "receipt schema {schema:?} != {COUPLED_BENCH_RECEIPT_SCHEMA:?}"
        ));
    }
    let build_profile = req_str(&map, "build_profile")?.to_string();
    if build_profile != "release" && build_profile != "debug" {
        return Err(format!("invalid build_profile {build_profile:?}"));
    }
    let steps = req_u64(&map, "steps")?;
    if steps == 0 {
        return Err("steps must be > 0".to_string());
    }
    let wall_s = req_f64(&map, "wall_s")?;
    if wall_s <= 0.0 {
        return Err("wall_s must be > 0".to_string());
    }
    let us_per_step = req_f64(&map, "us_per_step")?;
    if us_per_step <= 0.0 {
        return Err("us_per_step must be > 0".to_string());
    }
    let peak_rss_bytes = req_u64(&map, "peak_rss_bytes")?;
    if peak_rss_bytes == 0 {
        return Err("peak_rss_bytes must be > 0".to_string());
    }
    let threads = req_u64(&map, "threads")? as u32;
    if threads == 0 {
        return Err("threads must be >= 1".to_string());
    }
    let plan_hash = req_str(&map, "plan_hash")?.to_string();
    if !is_lower_hex(&plan_hash, 64) {
        return Err(format!("plan_hash {plan_hash:?} must be 64 lowercase hex"));
    }
    let machine_fingerprint = req_str(&map, "machine_fingerprint")?.to_string();
    if !is_lower_hex(&machine_fingerprint, 16) {
        return Err(format!(
            "machine_fingerprint {machine_fingerprint:?} must be 16 lowercase hex"
        ));
    }
    let logical_cpus = req_u64(&map, "logical_cpus")? as u32;
    if logical_cpus == 0 {
        return Err("logical_cpus must be >= 1".to_string());
    }
    let block_fractions = parse_block_fractions(&map)?;
    Ok(CoupledBenchReceipt {
        workload: req_str(&map, "workload")?.to_string(),
        category: req_str(&map, "category")?.to_string(),
        source_file: req_str(&map, "source_file")?.to_string(),
        build_profile,
        steps,
        step_unit: req_str(&map, "step_unit")?.to_string(),
        audio_s: opt_f64(&map, "audio_s")?,
        wall_s,
        wall_iqr_ratio: req_f64(&map, "wall_iqr_ratio")?,
        us_per_step,
        wall_s_per_audio_s: opt_f64(&map, "wall_s_per_audio_s")?,
        allocs_per_step: opt_f64(&map, "allocs_per_step")?,
        bytes_alloc_per_step: opt_f64(&map, "bytes_alloc_per_step")?,
        peak_live_bytes: opt_u64(&map, "peak_live_bytes")?,
        peak_rss_bytes,
        threads,
        plan_hash,
        machine_fingerprint,
        cpu_brand: req_str(&map, "cpu_brand")?.to_string(),
        logical_cpus,
        os: req_str(&map, "os")?.to_string(),
        arch: req_str(&map, "arch")?.to_string(),
        block_fractions,
    })
}

/// Parse one or more JSONL coupled-workload receipts fail-closed.
pub fn parse_coupled_receipt_jsonl(src: &str) -> Result<Vec<CoupledBenchReceipt>, String> {
    let mut rows = Vec::new();
    for (idx, line) in src.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let row = parse_one_receipt(trimmed)
            .map_err(|e| format!("coupled receipt line {}: {e}", idx + 1))?;
        rows.push(row);
    }
    if rows.is_empty() {
        return Err("coupled receipt stream contains no rows".to_string());
    }
    Ok(rows)
}

/// Parse a regression-band manifest (`frankensim.coupled-bench-bands.v1`).
pub fn parse_regression_bands(src: &str) -> Result<Vec<WorkloadRegressionBand>, String> {
    let JVal::Obj(root) = MiniJson::new(src).parse_root()? else {
        return Err("regression-bands document must be a JSON object".to_string());
    };
    let schema = req_str(&root, "schema")?;
    if schema != COUPLED_BENCH_BANDS_SCHEMA {
        return Err(format!(
            "bands schema {schema:?} != {COUPLED_BENCH_BANDS_SCHEMA:?}"
        ));
    }
    let Some(JVal::Arr(items)) = root.get("workloads") else {
        return Err("regression-bands document missing array \"workloads\"".to_string());
    };
    // Bands hold for one host and one build profile; `evaluate_against_band` refuses any other.
    let Some(JVal::Obj(host)) = root.get("reference_host") else {
        return Err("regression-bands document missing object \"reference_host\"".to_string());
    };
    let machine_fingerprint = req_str(host, "machine_fingerprint")?.to_string();
    if !is_lower_hex(&machine_fingerprint, 16) {
        let what = "reference_host machine_fingerprint must be 16 lowercase hex";
        return Err(format!("{what}: {machine_fingerprint:?}"));
    }
    let build_profile = req_str(host, "build_profile")?.to_string();
    if build_profile != "release" && build_profile != "debug" {
        let what = "invalid reference_host build_profile";
        return Err(format!("{what} {build_profile:?}"));
    }
    let mut bands = Vec::with_capacity(items.len());
    let mut seen = BTreeSet::new();
    for (idx, item) in items.iter().enumerate() {
        let JVal::Obj(map) = item else {
            return Err(format!("workloads[{idx}] must be a JSON object"));
        };
        let workload = req_str(map, "workload")?.to_string();
        if !seen.insert(workload.clone()) {
            return Err(format!("duplicate workload band {workload:?}"));
        }
        let baseline_wall_s = req_f64(map, "baseline_wall_s")?;
        let max_slowdown_ratio = req_f64(map, "max_slowdown_ratio")?;
        let noise_band_ratio = req_f64(map, "noise_band_ratio")?;
        let baseline_peak_rss_bytes = req_u64(map, "baseline_peak_rss_bytes")?;
        let max_rss_ratio = req_f64(map, "max_rss_ratio")?;
        if baseline_wall_s <= 0.0 || max_slowdown_ratio < 1.0 || noise_band_ratio <= 0.0 {
            return Err(format!("invalid wall/noise band for {workload:?}"));
        }
        if baseline_peak_rss_bytes == 0 || max_rss_ratio < 1.0 {
            return Err(format!("invalid RSS band for {workload:?}"));
        }
        bands.push(WorkloadRegressionBand {
            workload,
            baseline_wall_s,
            max_slowdown_ratio,
            noise_band_ratio,
            baseline_peak_rss_bytes,
            max_rss_ratio,
            baseline_allocs_per_step: opt_f64(map, "baseline_allocs_per_step")?,
            max_alloc_increase_per_step: opt_f64(map, "max_alloc_increase_per_step")?,
            machine_fingerprint: machine_fingerprint.clone(),
            build_profile: build_profile.clone(),
        });
    }
    Ok(bands)
}

/// Evaluate one candidate receipt against its workload's regression band.
#[must_use]
pub fn evaluate_against_band(
    candidate: &CoupledBenchReceipt,
    band: &WorkloadRegressionBand,
) -> CoupledBenchVerdict {
    if candidate.workload != band.workload {
        return CoupledBenchVerdict::Invalid {
            workload: candidate.workload.clone(),
            reason: format!(
                "candidate workload {:?} does not match band {:?}",
                candidate.workload, band.workload
            ),
        };
    }
    if candidate.machine_fingerprint != band.machine_fingerprint
        || candidate.build_profile != band.build_profile
    {
        return CoupledBenchVerdict::Invalid {
            workload: candidate.workload.clone(),
            reason: format!(
                "candidate host {}/{} is not the bands' reference host {}/{}",
                candidate.machine_fingerprint,
                candidate.build_profile,
                band.machine_fingerprint,
                band.build_profile
            ),
        };
    }
    let wall_ratio = candidate.wall_s / band.baseline_wall_s;
    let rss_ratio = candidate.peak_rss_bytes as f64 / band.baseline_peak_rss_bytes as f64;
    let mut reasons = Vec::new();
    if wall_ratio > band.max_slowdown_ratio {
        reasons.push(format!(
            "wall time regressed: {:.4}s vs baseline {:.4}s (ratio {:.3} > limit {:.3})",
            candidate.wall_s, band.baseline_wall_s, wall_ratio, band.max_slowdown_ratio
        ));
    }
    if rss_ratio > band.max_rss_ratio {
        reasons.push(format!(
            "peak RSS regressed: {} B vs baseline {} B (ratio {:.3} > limit {:.3})",
            candidate.peak_rss_bytes, band.baseline_peak_rss_bytes, rss_ratio, band.max_rss_ratio
        ));
    }
    let alloc_delta = match (
        candidate.allocs_per_step,
        band.baseline_allocs_per_step,
        band.max_alloc_increase_per_step,
    ) {
        (Some(got), Some(base), Some(limit)) => {
            let delta = got - base;
            if delta > limit {
                reasons.push(format!(
                    "allocations/step regressed: {got:.2} vs baseline {base:.2} (delta +{delta:.2} > limit +{limit:.2})"
                ));
            }
            Some(delta)
        }
        (None, Some(_), Some(_)) => {
            reasons.push("missing allocs_per_step for in-process tracked workload".to_string());
            None
        }
        _ => None,
    };
    if reasons.is_empty() {
        CoupledBenchVerdict::Pass {
            workload: candidate.workload.clone(),
            wall_ratio,
            rss_ratio,
            alloc_delta,
        }
    } else {
        CoupledBenchVerdict::Regressed {
            workload: candidate.workload.clone(),
            reasons,
        }
    }
}

/// Evaluate same-machine repeatability of two runs against `band.noise_band_ratio`.
#[must_use]
pub fn evaluate_repeatability(
    first: &CoupledBenchReceipt,
    second: &CoupledBenchReceipt,
    band: &WorkloadRegressionBand,
) -> CoupledBenchVerdict {
    if first.workload != second.workload || first.workload != band.workload {
        return CoupledBenchVerdict::Invalid {
            workload: first.workload.clone(),
            reason: "repeatability inputs do not share the same workload id".to_string(),
        };
    }
    if first.plan_hash != second.plan_hash {
        return CoupledBenchVerdict::Regressed {
            workload: first.workload.clone(),
            reasons: vec![format!(
                "plan_hash drifted between repeats: {} vs {}",
                first.plan_hash, second.plan_hash
            )],
        };
    }
    let mean = 0.5 * (first.wall_s + second.wall_s);
    let rel_diff = (first.wall_s - second.wall_s).abs() / mean.max(1.0e-12);
    if rel_diff > band.noise_band_ratio {
        return CoupledBenchVerdict::Regressed {
            workload: first.workload.clone(),
            reasons: vec![format!(
                "repeatability spread {:.3} ({:.4}s vs {:.4}s) exceeds noise band {:.3}",
                rel_diff, first.wall_s, second.wall_s, band.noise_band_ratio
            )],
        };
    }
    CoupledBenchVerdict::Pass {
        workload: first.workload.clone(),
        wall_ratio: second.wall_s / first.wall_s,
        rss_ratio: second.peak_rss_bytes as f64 / first.peak_rss_bytes.max(1) as f64,
        alloc_delta: first
            .allocs_per_step
            .zip(second.allocs_per_step)
            .map(|(a, b)| b - a),
    }
}

/// Evaluate a complete suite of candidate receipts against the regression bands,
/// failing closed if any of the five required workloads is missing or duplicated.
#[must_use]
pub fn evaluate_suite(
    candidates: &[CoupledBenchReceipt],
    bands: &[WorkloadRegressionBand],
) -> Vec<CoupledBenchVerdict> {
    let by_band: BTreeMap<&str, &WorkloadRegressionBand> =
        bands.iter().map(|b| (b.workload.as_str(), b)).collect();
    let mut by_cand: BTreeMap<&str, &CoupledBenchReceipt> = BTreeMap::new();
    let mut dupes: BTreeSet<&str> = BTreeSet::new();
    for cand in candidates {
        if by_cand.insert(cand.workload.as_str(), cand).is_some() {
            dupes.insert(cand.workload.as_str());
        }
    }
    let mut verdicts = Vec::new();
    for req in REQUIRED_WORKLOADS {
        if dupes.contains(req) {
            verdicts.push(CoupledBenchVerdict::Invalid {
                workload: req.to_string(),
                reason: "duplicate workload row in candidate receipts".to_string(),
            });
            continue;
        }
        match (by_cand.get(req), by_band.get(req)) {
            (Some(cand), Some(band)) => verdicts.push(evaluate_against_band(cand, band)),
            (None, _) => verdicts.push(CoupledBenchVerdict::Invalid {
                workload: req.to_string(),
                reason: "required workload missing from candidate receipts".to_string(),
            }),
            (Some(_), None) => verdicts.push(CoupledBenchVerdict::Invalid {
                workload: req.to_string(),
                reason: "required workload missing from regression bands".to_string(),
            }),
        }
    }
    verdicts
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_receipt(workload: &str, wall_s: f64, allocs: Option<f64>) -> CoupledBenchReceipt {
        CoupledBenchReceipt {
            workload: workload.to_string(),
            category: "lumped-coupled".to_string(),
            source_file: "examples/assemblies/gas_piston.fsim".to_string(),
            build_profile: "release".to_string(),
            steps: 200,
            step_unit: "step".to_string(),
            audio_s: None,
            wall_s,
            wall_iqr_ratio: 0.02,
            us_per_step: wall_s * 1.0e6 / 200.0,
            wall_s_per_audio_s: None,
            allocs_per_step: allocs,
            bytes_alloc_per_step: allocs.map(|a| a * 64.0),
            peak_live_bytes: Some(4096),
            peak_rss_bytes: 16 * 1024 * 1024,
            threads: 1,
            plan_hash: "a".repeat(64),
            machine_fingerprint: "0123456789abcdef".to_string(),
            cpu_brand: "Apple M5 Ultra".to_string(),
            logical_cpus: 36,
            os: "macos".to_string(),
            arch: "aarch64".to_string(),
            block_fractions: vec![BlockFractionReceipt {
                block: 0,
                mode: "interface_newton".to_string(),
                wall_ns: 1_000_000,
                fraction: 1.0,
            }],
        }
    }

    fn sample_band(workload: &str) -> WorkloadRegressionBand {
        WorkloadRegressionBand {
            workload: workload.to_string(),
            baseline_wall_s: 0.010,
            max_slowdown_ratio: 1.35,
            noise_band_ratio: 0.25,
            baseline_peak_rss_bytes: 16 * 1024 * 1024,
            max_rss_ratio: 1.50,
            baseline_allocs_per_step: Some(2.0),
            max_alloc_increase_per_step: Some(1.0),
            machine_fingerprint: "0123456789abcdef".to_string(),
            build_profile: "release".to_string(),
        }
    }

    #[test]
    fn regression_band_admits_in_band_and_rejects_slowdown_and_alloc_growth() {
        let band = sample_band("gas_piston_lumped");
        let ok = sample_receipt("gas_piston_lumped", 0.011, Some(2.0));
        assert!(evaluate_against_band(&ok, &band).is_pass());

        let slow = sample_receipt("gas_piston_lumped", 0.020, Some(2.0));
        assert!(matches!(
            evaluate_against_band(&slow, &band),
            CoupledBenchVerdict::Regressed { .. }
        ));

        let alloc_bad = sample_receipt("gas_piston_lumped", 0.010, Some(5.0));
        assert!(matches!(
            evaluate_against_band(&alloc_bad, &band),
            CoupledBenchVerdict::Regressed { .. }
        ));
    }

    #[test]
    fn bands_refuse_a_candidate_from_another_host_or_build_profile() {
        let band = sample_band("gas_piston_lumped");
        let fast = sample_receipt("gas_piston_lumped", 0.005, Some(2.0));
        assert!(evaluate_against_band(&fast, &band).is_pass());
        let mut elsewhere = fast.clone();
        elsewhere.machine_fingerprint = "fedcba9876543210".to_string();
        let mut debug = fast;
        debug.build_profile = "debug".to_string();
        for other in [elsewhere, debug] {
            assert!(matches!(
                evaluate_against_band(&other, &band),
                CoupledBenchVerdict::Invalid { .. }
            ));
        }

        let rows = concat!(
            r#""workloads":[{"workload":"w","baseline_wall_s":1.0,"#,
            r#""max_slowdown_ratio":1.5,"noise_band_ratio":0.3,"#,
            r#""baseline_peak_rss_bytes":1,"max_rss_ratio":1.5}]"#
        );
        let schema = COUPLED_BENCH_BANDS_SCHEMA;
        let doc = |host: &str| format!(r#"{{"schema":"{schema}",{host}{rows}}}"#);
        let host = concat!(
            r#""reference_host":{"machine_fingerprint":"0123456789abcdef","#,
            r#""build_profile":"release"},"#
        );
        let bands = parse_regression_bands(&doc(host)).expect("bands with a reference host");
        assert_eq!(bands[0].machine_fingerprint, "0123456789abcdef");
        assert_eq!(bands[0].build_profile, "release");
        let missing = parse_regression_bands(&doc("")).unwrap_err();
        assert!(missing.contains("reference_host"), "{missing}");
        let short = parse_regression_bands(&doc(&host.replace("0123456789abcdef", "0123")));
        assert!(short.unwrap_err().contains("16 lowercase hex"));
        let profile = parse_regression_bands(&doc(&host.replace("release", "fast")));
        assert!(profile.unwrap_err().contains("build_profile"));
    }

    #[test]
    fn repeatability_detects_plan_hash_drift_and_noise_exceedance() {
        let band = sample_band("gas_piston_lumped");
        let r1 = sample_receipt("gas_piston_lumped", 0.010, Some(2.0));
        let r2 = sample_receipt("gas_piston_lumped", 0.011, Some(2.0));
        assert!(evaluate_repeatability(&r1, &r2, &band).is_pass());

        let noisy = sample_receipt("gas_piston_lumped", 0.020, Some(2.0));
        assert!(matches!(
            evaluate_repeatability(&r1, &noisy, &band),
            CoupledBenchVerdict::Regressed { .. }
        ));

        let mut drifted = r2;
        drifted.plan_hash = "b".repeat(64);
        assert!(matches!(
            evaluate_repeatability(&r1, &drifted, &band),
            CoupledBenchVerdict::Regressed { .. }
        ));
    }

    #[test]
    fn suite_fails_closed_when_any_required_workload_is_missing() {
        let bands: Vec<_> = REQUIRED_WORKLOADS.iter().map(|w| sample_band(w)).collect();
        let partial = vec![sample_receipt("gas_piston_lumped", 0.010, Some(2.0))];
        let verdicts = evaluate_suite(&partial, &bands);
        assert_eq!(verdicts.len(), 5);
        assert!(verdicts[0].is_pass());
        assert!(
            verdicts[1..]
                .iter()
                .all(|v| matches!(v, CoupledBenchVerdict::Invalid { .. }))
        );
    }

    #[test]
    fn committed_coupled_workloads_receipts_and_bands_are_valid_and_pass() {
        let repo_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(std::path::Path::parent)
            .expect("workspace root");
        let dir = repo_root.join("perf-baselines/coupled-workloads");
        let bands_src = std::fs::read_to_string(dir.join("regression-bands.json"))
            .expect("read regression-bands.json");
        let bands = parse_regression_bands(&bands_src).expect("parse regression-bands.json");
        assert_eq!(bands.len(), REQUIRED_WORKLOADS.len());

        let mut receipts = Vec::with_capacity(REQUIRED_WORKLOADS.len());
        for wl in REQUIRED_WORKLOADS {
            let src = std::fs::read_to_string(dir.join(format!("{wl}.jsonl")))
                .unwrap_or_else(|e| panic!("read {wl}.jsonl: {e}"));
            let mut rows = parse_coupled_receipt_jsonl(&src)
                .unwrap_or_else(|e| panic!("parse {wl}.jsonl: {e}"));
            assert_eq!(rows.len(), 1, "{wl}.jsonl must contain exactly one row");
            let row = rows.remove(0);
            assert_eq!(row.workload, wl);
            assert!(!row.block_fractions.is_empty());
            receipts.push(row);
        }

        let verdicts = evaluate_suite(&receipts, &bands);
        assert_eq!(verdicts.len(), 5);
        assert!(
            verdicts.iter().all(CoupledBenchVerdict::is_pass),
            "committed receipts must pass their own bands: {verdicts:?}"
        );

        let mut slowed = receipts.clone();
        slowed[0].wall_s *= 2.0;
        let slow_verdicts = evaluate_suite(&slowed, &bands);
        assert!(matches!(
            slow_verdicts[0],
            CoupledBenchVerdict::Regressed { .. }
        ));

        let mut alloc_regressed = receipts.clone();
        let drum = alloc_regressed
            .iter_mut()
            .find(|r| r.workload == "drum_strike_audio")
            .expect("drum workload");
        drum.allocs_per_step = Some(drum.allocs_per_step.unwrap_or(0.0) + 2000.0);
        let alloc_verdicts = evaluate_suite(&alloc_regressed, &bands);
        assert!(
            alloc_verdicts
                .iter()
                .any(|v| matches!(v, CoupledBenchVerdict::Regressed { .. }))
        );

        let mut duped = receipts;
        duped.push(duped[0].clone());
        let dup_verdicts = evaluate_suite(&duped, &bands);
        assert!(matches!(
            dup_verdicts[0],
            CoupledBenchVerdict::Invalid { .. }
        ));
    }
}
