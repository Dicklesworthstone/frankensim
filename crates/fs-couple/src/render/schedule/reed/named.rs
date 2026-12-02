//! Named, dimensioned `frankensim-reed-performance-v2` header decoder.
//!
//! Every physical quantity carries an explicit parameter name and SI unit
//! (`key=value<unit>`), eliminating positional field ordering while lowering
//! 1-to-1 (preserving source line numbers) into the canonical v1 record layout
//! consumed by [`super::ReedPerformance`]. Canonical SI values pass through
//! without decimal re-rounding so v1 and v2 produce bit-identical solver inputs.

use super::{REED_PERFORMANCE_SCHEMA, REED_PERFORMANCE_SCHEMA_V2, ReedPerformanceError, bad};
use std::collections::BTreeMap;

/// Lower a `frankensim-reed-performance-v2` header (lines before `\nschedule\n`)
/// into the canonical `frankensim-reed-performance-v1` header, preserving exact
/// 1-based line numbers and refusing missing, duplicate, unknown, positional,
/// or mis-dimensioned parameters.
pub(super) fn lower_v2_header(header: &str) -> Result<String, ReedPerformanceError> {
    let mut lines = header.lines().enumerate();
    let Some((_, first)) = lines.next() else {
        return Err(bad(1, "empty reed performance header"));
    };
    if first != REED_PERFORMANCE_SCHEMA_V2 {
        return Err(bad(
            1,
            "expected frankensim-reed-performance-v2 schema header",
        ));
    }

    let mut out = Vec::new();
    out.push(REED_PERFORMANCE_SCHEMA.to_owned());

    let mut remaining_segments: usize = 0;
    let mut gas_field_species: Option<Vec<String>> = None;
    let mut remaining_gas_stations: usize = 0;

    for (idx, raw) in lines {
        let line = idx + 1;
        let mut words = raw.split_ascii_whitespace();
        let Some(tag) = words.next() else {
            return Err(bad(line, "blank line is not allowed in v2 reed header"));
        };
        let rest: Vec<&str> = words.collect();

        if remaining_segments > 0 {
            out.push(lower_segment(tag, &rest, line)?);
            remaining_segments -= 1;
            continue;
        }
        if remaining_gas_stations > 0 {
            if tag != "gas_station" {
                return Err(bad(
                    line,
                    "v2 gas_field: expected gas_station row for declared station count",
                ));
            }
            let species = gas_field_species.as_deref().unwrap_or(&[]);
            out.push(lower_gas_station(&rest, species, line)?);
            remaining_gas_stations -= 1;
            continue;
        }

        let lowered = match tag {
            "audio" => lower_audio(&rest, line)?,
            "ambient" => lower_gas_row("ambient", &rest, line)?,
            "reed" => lower_reed(&rest, line)?,
            "slit_length" => lower_slit_length(&rest, line)?,
            "staple_recovery" => lower_staple_recovery(&rest, line)?,
            "contraction" => lower_contraction(&rest, line)?,
            "tongue_contact" => lower_tongue_contact(&rest, line)?,
            "listener" | "listener_m" => lower_listener(&rest, line)?,
            "baffled_outlet" => lower_baffled_outlet(&rest, line)?,
            "exterior" => lower_gas_row("exterior", &rest, line)?,
            "observer_law" => lower_observer_law(&rest, line)?,
            "termination" => lower_termination(&rest, line)?,
            "segments" => {
                let (row, count) = lower_segments(&rest, line)?;
                remaining_segments = count;
                row
            }
            "gas_field" => {
                let (row, species, stations) = lower_gas_field(&rest, line)?;
                gas_field_species = Some(species);
                remaining_gas_stations = stations;
                row
            }
            "open_hole_interaction" => lower_open_hole_interaction(&rest, line)?,
            "tonehole_lengths" => lower_tonehole_lengths(&rest, line)?,
            "constriction_noise" => lower_constriction_noise(&rest, line)?,
            "open_hole_orifice" => lower_open_hole_orifice(&rest, line)?,
            "line_ladder" => lower_line_ladder(&rest, line)?,
            "compile_limits" => lower_compile_limits(&rest, line)?,
            _ => {
                return Err(bad(
                    line,
                    "v2 reed header: unsupported or unexpected record tag",
                ));
            }
        };
        out.push(lowered);
    }

    if remaining_segments > 0 {
        return Err(bad(
            out.len(),
            "v2 segments: header ended before all declared segments were read",
        ));
    }
    if remaining_gas_stations > 0 {
        return Err(bad(
            out.len(),
            "v2 gas_field: header ended before all declared gas_station rows were read",
        ));
    }

    Ok(out.join("\n"))
}

fn parse_kv<'a>(
    tokens: &[&'a str],
    line: usize,
) -> Result<BTreeMap<&'a str, &'a str>, ReedPerformanceError> {
    let mut map = BTreeMap::new();
    for &tok in tokens {
        let Some((k, v)) = tok.split_once('=') else {
            return Err(bad(
                line,
                "v2 row requires named key=value parameters (no bare positional tokens)",
            ));
        };
        if k.is_empty() || v.is_empty() {
            return Err(bad(
                line,
                "v2 parameter must have non-empty key and value around '='",
            ));
        }
        if map.insert(k, v).is_some() {
            return Err(bad(line, "v2 row contains duplicate parameter key"));
        }
    }
    Ok(map)
}

fn finish_kv(
    map: &BTreeMap<&str, &str>,
    line: usize,
    unknown_msg: &'static str,
) -> Result<(), ReedPerformanceError> {
    if map.is_empty() {
        Ok(())
    } else {
        Err(bad(line, unknown_msg))
    }
}

fn take_req<'a>(
    map: &mut BTreeMap<&'a str, &'a str>,
    key: &str,
    line: usize,
    missing_msg: &'static str,
) -> Result<&'a str, ReedPerformanceError> {
    map.remove(key).ok_or_else(|| bad(line, missing_msg))
}

fn parse_finite(text: &str, line: usize, msg: &'static str) -> Result<f64, ReedPerformanceError> {
    let v: f64 = text.parse().map_err(|_| bad(line, msg))?;
    if !v.is_finite() {
        return Err(bad(line, msg));
    }
    Ok(v)
}

/// Parse a value with an explicit unit from `units = [(suffix, scale_to_si)]`.
/// Longer suffixes must appear before shorter suffixes when one is a suffix of
/// another (e.g. `"mm"` before `"m"`). When `scale == 1.0`, the validated
/// numeric slice is returned verbatim so IEEE-754 parsing stays bit-identical.
fn parse_dim(
    raw: &str,
    units: &[(&str, f64)],
    line: usize,
    unit_msg: &'static str,
    num_msg: &'static str,
) -> Result<String, ReedPerformanceError> {
    for &(suffix, scale) in units {
        if let Some(num_str) = raw.strip_suffix(suffix) {
            if num_str.is_empty() {
                return Err(bad(line, num_msg));
            }
            let val = parse_finite(num_str, line, num_msg)?;
            if scale == 1.0 {
                return Ok(num_str.to_owned());
            }
            let scaled = val * scale;
            if !scaled.is_finite() {
                return Err(bad(line, num_msg));
            }
            return Ok(scaled.to_string());
        }
    }
    Err(bad(line, unit_msg))
}

fn parse_dimless(
    raw: &str,
    line: usize,
    msg: &'static str,
) -> Result<String, ReedPerformanceError> {
    let trimmed = raw.strip_suffix('-').unwrap_or(raw);
    let _ = parse_finite(trimmed, line, msg)?;
    Ok(trimmed.to_owned())
}

fn parse_u64_field(raw: &str, line: usize, msg: &'static str) -> Result<u64, ReedPerformanceError> {
    raw.parse::<u64>().map_err(|_| bad(line, msg))
}

fn parse_usize_field(
    raw: &str,
    line: usize,
    msg: &'static str,
) -> Result<usize, ReedPerformanceError> {
    raw.parse::<usize>().map_err(|_| bad(line, msg))
}

const LENGTH_UNITS: &[(&str, f64)] = &[("mm", 1e-3), ("cm", 1e-2), ("um", 1e-6), ("m", 1.0)];
const AREA_UNITS: &[(&str, f64)] = &[("mm2", 1e-6), ("cm2", 1e-4), ("m2", 1.0)];
const PRESSURE_UNITS: &[(&str, f64)] =
    &[("cmH2O", 98.0665), ("kPa", 1e3), ("bar", 1e5), ("Pa", 1.0)];
const FREQ_UNITS: &[(&str, f64)] = &[("kHz", 1e3), ("Hz", 1.0)];
const TIME_UNITS: &[(&str, f64)] = &[("ms", 1e-3), ("us", 1e-6), ("s", 1.0)];
const MASS_UNITS: &[(&str, f64)] = &[("mg", 1e-6), ("kg", 1.0), ("g", 1e-3)];
const STIFFNESS_UNITS: &[(&str, f64)] = &[("kN/m", 1e3), ("N/m", 1.0)];
const FORCE_UNITS: &[(&str, f64)] = &[("mN", 1e-3), ("N", 1.0)];
const TEMP_UNITS: &[(&str, f64)] = &[("K", 1.0)];
const LAY_LOSS_UNITS: &[(&str, f64)] = &[("ms/m", 1e-3), ("s/m", 1.0)];

fn parse_lay_stiffness(raw: &str, line: usize) -> Result<String, ReedPerformanceError> {
    let Some((num_str, unit)) = raw.split_once("N/m^") else {
        return Err(bad(
            line,
            "v2 reed: lay_stiffness requires explicit N/m^<alpha> or N/m^a unit",
        ));
    };
    if num_str.is_empty() || unit.is_empty() {
        return Err(bad(line, "v2 reed: invalid lay_stiffness value or unit"));
    }
    if unit != "a"
        && parse_finite(unit, line, "v2 reed: invalid lay_stiffness exponent unit").is_err()
    {
        return Err(bad(line, "v2 reed: invalid lay_stiffness exponent unit"));
    }
    let val = parse_finite(num_str, line, "v2 reed: invalid lay_stiffness number")?;
    if val <= 0.0 {
        return Err(bad(line, "v2 reed: lay_stiffness must be positive"));
    }
    Ok(num_str.to_owned())
}

fn lower_audio(tokens: &[&str], line: usize) -> Result<String, ReedPerformanceError> {
    let mut kv = parse_kv(tokens, line)?;
    let rate_raw = take_req(
        &mut kv,
        "rate",
        line,
        "v2 audio: missing required field rate",
    )?;
    let samples_raw = take_req(
        &mut kv,
        "samples",
        line,
        "v2 audio: missing required field samples",
    )?;
    let scale_raw = take_req(
        &mut kv,
        "full_scale",
        line,
        "v2 audio: missing required field full_scale",
    )?;
    finish_kv(&kv, line, "v2 audio: unknown parameter")?;

    let rate_hz_str = parse_dim(
        rate_raw,
        FREQ_UNITS,
        line,
        "v2 audio: rate requires Hz or kHz unit",
        "v2 audio: invalid rate number",
    )?;
    let rate_f = parse_finite(&rate_hz_str, line, "v2 audio: invalid rate number")?;
    if rate_f <= 0.0 || rate_f.fract() != 0.0 || rate_f > f64::from(u32::MAX) {
        return Err(bad(
            line,
            "v2 audio: rate must resolve to a positive integer Hz",
        ));
    }
    let rate = rate_f as u32;
    let samples = parse_u64_field(samples_raw, line, "v2 audio: invalid samples integer")?;
    let full_scale = parse_dim(
        scale_raw,
        PRESSURE_UNITS,
        line,
        "v2 audio: full_scale requires pressure unit (Pa, kPa, bar, cmH2O)",
        "v2 audio: invalid full_scale number",
    )?;
    Ok(format!("audio {rate} {samples} {full_scale}"))
}

fn lower_gas_fields(tokens: &[&str], line: usize) -> Result<String, ReedPerformanceError> {
    let mut kv = parse_kv(tokens, line)?;
    if let Some(pack) = kv.remove("pack") {
        finish_kv(
            &kv,
            line,
            "v2 gas: pack cannot be combined with other fields",
        )?;
        return Ok(format!("pack {pack}"));
    }
    let t_raw = take_req(
        &mut kv,
        "temperature",
        line,
        "v2 gas: missing required field temperature (or pack)",
    )?;
    let p_raw = take_req(
        &mut kv,
        "pressure",
        line,
        "v2 gas: missing required field pressure",
    )?;
    let temp = parse_dim(
        t_raw,
        TEMP_UNITS,
        line,
        "v2 gas: temperature requires K unit",
        "v2 gas: invalid temperature number",
    )?;
    let press = parse_dim(
        p_raw,
        PRESSURE_UNITS,
        line,
        "v2 gas: pressure requires pressure unit (Pa, kPa, bar, cmH2O)",
        "v2 gas: invalid pressure number",
    )?;
    if let Some(rh_raw) = kv.remove("relative_humidity") {
        finish_kv(&kv, line, "v2 gas: unknown parameter in humid-air record")?;
        let rh = parse_dimless(rh_raw, line, "v2 gas: invalid relative_humidity")?;
        return Ok(format!("{temp} {press} {rh}"));
    }
    if let Some(basis) = kv.remove("basis") {
        if basis != "mole" && basis != "mass" {
            return Err(bad(line, "v2 gas: basis must be mole or mass"));
        }
        let species_raw = take_req(
            &mut kv,
            "species",
            line,
            "v2 gas: mixture requires species=SP1,SP2,... list",
        )?;
        let species: Vec<&str> = species_raw.split(',').filter(|s| !s.is_empty()).collect();
        if species.is_empty() {
            return Err(bad(line, "v2 gas: mixture species list must not be empty"));
        }
        let mut parts = vec![
            "mixture".to_owned(),
            temp,
            press,
            basis.to_owned(),
            species.len().to_string(),
        ];
        for sp in species {
            let frac_raw = take_req(
                &mut kv,
                sp,
                line,
                "v2 gas: mixture missing fraction for declared species",
            )?;
            let frac = parse_dimless(frac_raw, line, "v2 gas: invalid species fraction")?;
            parts.push(sp.to_owned());
            parts.push(frac);
        }
        finish_kv(&kv, line, "v2 gas: unknown parameter in mixture record")?;
        return Ok(parts.join(" "));
    }
    Err(bad(
        line,
        "v2 gas: requires either relative_humidity or basis+species",
    ))
}

fn lower_gas_row(tag: &str, tokens: &[&str], line: usize) -> Result<String, ReedPerformanceError> {
    let body = lower_gas_fields(tokens, line)?;
    Ok(format!("{tag} {body}"))
}

fn lower_reed(tokens: &[&str], line: usize) -> Result<String, ReedPerformanceError> {
    let (source_mode, kv_tokens) = if tokens.first().copied() == Some("source") {
        (true, &tokens[1..])
    } else {
        (false, tokens)
    };
    let mut kv = parse_kv(kv_tokens, line)?;
    let mut out = Vec::new();
    out.push("reed".to_owned());
    if source_mode {
        out.push("source".to_owned());
    } else {
        let h0 = parse_dim(
            take_req(
                &mut kv,
                "rest_opening",
                line,
                "v2 reed: missing rest_opening",
            )?,
            LENGTH_UNITS,
            line,
            "v2 reed: rest_opening requires length unit (m, cm, mm, um)",
            "v2 reed: invalid rest_opening number",
        )?;
        let w = parse_dim(
            take_req(&mut kv, "width", line, "v2 reed: missing width")?,
            LENGTH_UNITS,
            line,
            "v2 reed: width requires length unit (m, cm, mm, um)",
            "v2 reed: invalid width number",
        )?;
        let pm = parse_dim(
            take_req(
                &mut kv,
                "closing_pressure",
                line,
                "v2 reed: missing closing_pressure",
            )?,
            PRESSURE_UNITS,
            line,
            "v2 reed: closing_pressure requires pressure unit (Pa, kPa, bar, cmH2O)",
            "v2 reed: invalid closing_pressure number",
        )?;
        let m = parse_dim(
            take_req(&mut kv, "mass", line, "v2 reed: missing mass")?,
            MASS_UNITS,
            line,
            "v2 reed: mass requires mass unit (kg, g, mg)",
            "v2 reed: invalid mass number",
        )?;
        let k = parse_dim(
            take_req(&mut kv, "stiffness", line, "v2 reed: missing stiffness")?,
            STIFFNESS_UNITS,
            line,
            "v2 reed: stiffness requires N/m or kN/m unit",
            "v2 reed: invalid stiffness number",
        )?;
        let zeta = parse_dimless(
            take_req(
                &mut kv,
                "damping_ratio",
                line,
                "v2 reed: missing damping_ratio",
            )?,
            line,
            "v2 reed: invalid damping_ratio",
        )?;
        out.extend([h0, w, pm, m, k, zeta]);
    }
    let has_any_lay = kv.contains_key("lay_stiffness")
        || kv.contains_key("lay_exponent")
        || kv.contains_key("lay_onset")
        || kv.contains_key("lay_loss");
    if has_any_lay {
        let ls = parse_lay_stiffness(
            take_req(
                &mut kv,
                "lay_stiffness",
                line,
                "v2 reed: partial lay missing lay_stiffness",
            )?,
            line,
        )?;
        let le = parse_dimless(
            take_req(
                &mut kv,
                "lay_exponent",
                line,
                "v2 reed: partial lay missing lay_exponent",
            )?,
            line,
            "v2 reed: invalid lay_exponent",
        )?;
        let lo = parse_dim(
            take_req(
                &mut kv,
                "lay_onset",
                line,
                "v2 reed: partial lay missing lay_onset",
            )?,
            LENGTH_UNITS,
            line,
            "v2 reed: lay_onset requires length unit (m, cm, mm, um)",
            "v2 reed: invalid lay_onset number",
        )?;
        let ll = parse_dim(
            take_req(
                &mut kv,
                "lay_loss",
                line,
                "v2 reed: partial lay missing lay_loss",
            )?,
            LAY_LOSS_UNITS,
            line,
            "v2 reed: lay_loss requires s/m or ms/m unit",
            "v2 reed: invalid lay_loss number",
        )?;
        out.extend([ls, le, lo, ll]);
    }
    finish_kv(&kv, line, "v2 reed: unknown parameter")?;
    Ok(out.join(" "))
}

fn lower_slit_length(tokens: &[&str], line: usize) -> Result<String, ReedPerformanceError> {
    let mut kv = parse_kv(tokens, line)?;
    let len = parse_dim(
        take_req(&mut kv, "length", line, "v2 slit_length: missing length")?,
        LENGTH_UNITS,
        line,
        "v2 slit_length: length requires length unit (m, cm, mm, um)",
        "v2 slit_length: invalid length number",
    )?;
    finish_kv(&kv, line, "v2 slit_length: unknown parameter")?;
    Ok(format!("slit_length {len}"))
}

fn lower_staple_recovery(tokens: &[&str], line: usize) -> Result<String, ReedPerformanceError> {
    let mut kv = parse_kv(tokens, line)?;
    let cp = parse_dimless(
        take_req(&mut kv, "c_p", line, "v2 staple_recovery: missing c_p")?,
        line,
        "v2 staple_recovery: invalid c_p",
    )?;
    let area = parse_dim(
        take_req(
            &mut kv,
            "constriction_area",
            line,
            "v2 staple_recovery: missing constriction_area",
        )?,
        AREA_UNITS,
        line,
        "v2 staple_recovery: constriction_area requires m2, cm2 or mm2 unit",
        "v2 staple_recovery: invalid constriction_area number",
    )?;
    finish_kv(&kv, line, "v2 staple_recovery: unknown parameter")?;
    Ok(format!("staple_recovery {cp} {area}"))
}

fn lower_contraction(tokens: &[&str], line: usize) -> Result<String, ReedPerformanceError> {
    let mut kv = parse_kv(tokens, line)?;
    let cc = parse_dimless(
        take_req(&mut kv, "c_c", line, "v2 contraction: missing c_c")?,
        line,
        "v2 contraction: invalid c_c",
    )?;
    finish_kv(&kv, line, "v2 contraction: unknown parameter")?;
    Ok(format!("contraction {cc}"))
}

fn lower_tongue_contact(tokens: &[&str], line: usize) -> Result<String, ReedPerformanceError> {
    let mut kv = parse_kv(tokens, line)?;
    let ca = parse_dim(
        take_req(
            &mut kv,
            "contact_area",
            line,
            "v2 tongue_contact: missing contact_area",
        )?,
        AREA_UNITS,
        line,
        "v2 tongue_contact: contact_area requires m2, cm2 or mm2 unit",
        "v2 tongue_contact: invalid contact_area number",
    )?;
    let ra = parse_dim(
        take_req(
            &mut kv,
            "reed_area",
            line,
            "v2 tongue_contact: missing reed_area",
        )?,
        AREA_UNITS,
        line,
        "v2 tongue_contact: reed_area requires m2, cm2 or mm2 unit",
        "v2 tongue_contact: invalid reed_area number",
    )?;
    let f = parse_dim(
        take_req(&mut kv, "force", line, "v2 tongue_contact: missing force")?,
        FORCE_UNITS,
        line,
        "v2 tongue_contact: force requires N or mN unit",
        "v2 tongue_contact: invalid force number",
    )?;
    let rs = parse_dim(
        take_req(
            &mut kv,
            "release_start",
            line,
            "v2 tongue_contact: missing release_start",
        )?,
        TIME_UNITS,
        line,
        "v2 tongue_contact: release_start requires s, ms or us unit",
        "v2 tongue_contact: invalid release_start number",
    )?;
    let rd = parse_dim(
        take_req(
            &mut kv,
            "release_duration",
            line,
            "v2 tongue_contact: missing release_duration",
        )?,
        TIME_UNITS,
        line,
        "v2 tongue_contact: release_duration requires s, ms or us unit",
        "v2 tongue_contact: invalid release_duration number",
    )?;
    finish_kv(&kv, line, "v2 tongue_contact: unknown parameter")?;
    Ok(format!("tongue_contact {ca} {ra} {f} {rs} {rd}"))
}

fn lower_listener(tokens: &[&str], line: usize) -> Result<String, ReedPerformanceError> {
    let mut kv = parse_kv(tokens, line)?;
    let dist = parse_dim(
        take_req(&mut kv, "distance", line, "v2 listener: missing distance")?,
        LENGTH_UNITS,
        line,
        "v2 listener: distance requires length unit (m, cm, mm, um)",
        "v2 listener: invalid distance number",
    )?;
    finish_kv(&kv, line, "v2 listener: unknown parameter")?;
    Ok(format!("listener_m {dist}"))
}

fn lower_baffled_outlet(tokens: &[&str], line: usize) -> Result<String, ReedPerformanceError> {
    let mut kv = parse_kv(tokens, line)?;
    let x = parse_dim(
        take_req(&mut kv, "x", line, "v2 baffled_outlet: missing x")?,
        LENGTH_UNITS,
        line,
        "v2 baffled_outlet: x requires length unit (m, cm, mm, um)",
        "v2 baffled_outlet: invalid x number",
    )?;
    let y = parse_dim(
        take_req(&mut kv, "y", line, "v2 baffled_outlet: missing y")?,
        LENGTH_UNITS,
        line,
        "v2 baffled_outlet: y requires length unit (m, cm, mm, um)",
        "v2 baffled_outlet: invalid y number",
    )?;
    let z = parse_dim(
        take_req(&mut kv, "z", line, "v2 baffled_outlet: missing z")?,
        LENGTH_UNITS,
        line,
        "v2 baffled_outlet: z requires length unit (m, cm, mm, um)",
        "v2 baffled_outlet: invalid z number",
    )?;
    let rings = parse_usize_field(
        take_req(
            &mut kv,
            "radial_rings",
            line,
            "v2 baffled_outlet: missing radial_rings",
        )?,
        line,
        "v2 baffled_outlet: invalid radial_rings integer",
    )?;
    let angular = parse_usize_field(
        take_req(
            &mut kv,
            "angular_points",
            line,
            "v2 baffled_outlet: missing angular_points",
        )?,
        line,
        "v2 baffled_outlet: invalid angular_points integer",
    )?;
    let band_top = parse_dim(
        take_req(
            &mut kv,
            "band_top",
            line,
            "v2 baffled_outlet: missing band_top",
        )?,
        FREQ_UNITS,
        line,
        "v2 baffled_outlet: band_top requires Hz or kHz unit",
        "v2 baffled_outlet: invalid band_top number",
    )?;
    finish_kv(&kv, line, "v2 baffled_outlet: unknown parameter")?;
    Ok(format!(
        "baffled_outlet {x} {y} {z} {rings} {angular} {band_top}"
    ))
}

fn lower_observer_law(tokens: &[&str], line: usize) -> Result<String, ReedPerformanceError> {
    let mut kv = parse_kv(tokens, line)?;
    let law = take_req(&mut kv, "law", line, "v2 observer_law: missing law")?;
    finish_kv(&kv, line, "v2 observer_law: unknown parameter")?;
    Ok(format!("observer_law {law}"))
}

fn lower_termination(tokens: &[&str], line: usize) -> Result<String, ReedPerformanceError> {
    let mut kv = parse_kv(tokens, line)?;
    let kind = take_req(&mut kv, "kind", line, "v2 termination: missing kind")?;
    finish_kv(&kv, line, "v2 termination: unknown parameter")?;
    Ok(format!("termination {kind}"))
}

fn lower_segments(tokens: &[&str], line: usize) -> Result<(String, usize), ReedPerformanceError> {
    let mut kv = parse_kv(tokens, line)?;
    let count = parse_usize_field(
        take_req(&mut kv, "count", line, "v2 segments: missing count")?,
        line,
        "v2 segments: invalid count integer",
    )?;
    finish_kv(&kv, line, "v2 segments: unknown parameter")?;
    Ok((format!("segments {count}"), count))
}

fn split_segment_gas<'a, 'b>(tokens: &'b [&'a str]) -> (&'b [&'a str], Option<&'b [&'a str]>) {
    if let Some(pos) = tokens.iter().position(|&t| t == "gas") {
        (&tokens[..pos], Some(&tokens[pos + 1..]))
    } else {
        (tokens, None)
    }
}

fn lower_segment(tag: &str, tokens: &[&str], line: usize) -> Result<String, ReedPerformanceError> {
    let (geom_tokens, gas_tokens) = split_segment_gas(tokens);
    let mut kv = parse_kv(geom_tokens, line)?;
    let base = match tag {
        "cylinder" => {
            let r = parse_dim(
                take_req(&mut kv, "radius", line, "v2 cylinder: missing radius")?,
                LENGTH_UNITS,
                line,
                "v2 cylinder: radius requires length unit (m, cm, mm, um)",
                "v2 cylinder: invalid radius number",
            )?;
            let l = parse_dim(
                take_req(&mut kv, "length", line, "v2 cylinder: missing length")?,
                LENGTH_UNITS,
                line,
                "v2 cylinder: length requires length unit (m, cm, mm, um)",
                "v2 cylinder: invalid length number",
            )?;
            finish_kv(&kv, line, "v2 cylinder: unknown parameter")?;
            format!("cylinder {r} {l}")
        }
        "cone" => {
            let r0 = parse_dim(
                take_req(
                    &mut kv,
                    "inlet_radius",
                    line,
                    "v2 cone: missing inlet_radius",
                )?,
                LENGTH_UNITS,
                line,
                "v2 cone: inlet_radius requires length unit (m, cm, mm, um)",
                "v2 cone: invalid inlet_radius number",
            )?;
            let r1 = parse_dim(
                take_req(
                    &mut kv,
                    "outlet_radius",
                    line,
                    "v2 cone: missing outlet_radius",
                )?,
                LENGTH_UNITS,
                line,
                "v2 cone: outlet_radius requires length unit (m, cm, mm, um)",
                "v2 cone: invalid outlet_radius number",
            )?;
            let l = parse_dim(
                take_req(&mut kv, "length", line, "v2 cone: missing length")?,
                LENGTH_UNITS,
                line,
                "v2 cone: length requires length unit (m, cm, mm, um)",
                "v2 cone: invalid length number",
            )?;
            finish_kv(&kv, line, "v2 cone: unknown parameter")?;
            format!("cone {r0} {r1} {l}")
        }
        "hole" => {
            let hr = parse_dim(
                take_req(&mut kv, "radius", line, "v2 hole: missing radius")?,
                LENGTH_UNITS,
                line,
                "v2 hole: radius requires length unit (m, cm, mm, um)",
                "v2 hole: invalid radius number",
            )?;
            let ch = parse_dim(
                take_req(
                    &mut kv,
                    "chimney_height",
                    line,
                    "v2 hole: missing chimney_height",
                )?,
                LENGTH_UNITS,
                line,
                "v2 hole: chimney_height requires length unit (m, cm, mm, um)",
                "v2 hole: invalid chimney_height number",
            )?;
            let br = parse_dim(
                take_req(&mut kv, "bore_radius", line, "v2 hole: missing bore_radius")?,
                LENGTH_UNITS,
                line,
                "v2 hole: bore_radius requires length unit (m, cm, mm, um)",
                "v2 hole: invalid bore_radius number",
            )?;
            let op = parse_dimless(
                take_req(&mut kv, "opening", line, "v2 hole: missing opening")?,
                line,
                "v2 hole: invalid opening number",
            )?;
            finish_kv(&kv, line, "v2 hole: unknown parameter")?;
            format!("hole {hr} {ch} {br} {op}")
        }
        _ => {
            return Err(bad(
                line,
                "v2 segment: expected cylinder, cone or hole record",
            ));
        }
    };
    if let Some(gt) = gas_tokens {
        let g = lower_gas_fields(gt, line)?;
        Ok(format!("{base} gas {g}"))
    } else {
        Ok(base)
    }
}

fn lower_gas_field(
    tokens: &[&str],
    line: usize,
) -> Result<(String, Vec<String>, usize), ReedPerformanceError> {
    let mut kv = parse_kv(tokens, line)?;
    let mode = take_req(&mut kv, "mode", line, "v2 gas_field: missing mode")?;
    let steps = parse_usize_field(
        take_req(&mut kv, "steps", line, "v2 gas_field: missing steps")?,
        line,
        "v2 gas_field: invalid steps integer",
    )?;
    let stations = parse_usize_field(
        take_req(&mut kv, "stations", line, "v2 gas_field: missing stations")?,
        line,
        "v2 gas_field: invalid stations integer",
    )?;
    let basis = take_req(&mut kv, "basis", line, "v2 gas_field: missing basis")?;
    let species_raw = take_req(&mut kv, "species", line, "v2 gas_field: missing species")?;
    finish_kv(&kv, line, "v2 gas_field: unknown parameter")?;

    let species: Vec<String> = species_raw
        .split(',')
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect();
    if species.is_empty() {
        return Err(bad(line, "v2 gas_field: species list must not be empty"));
    }
    let row = format!(
        "gas_field {mode} {steps} {stations} {basis} {} {}",
        species.len(),
        species.join(" ")
    );
    Ok((row, species, stations))
}

fn lower_gas_station(
    tokens: &[&str],
    species: &[String],
    line: usize,
) -> Result<String, ReedPerformanceError> {
    let mut kv = parse_kv(tokens, line)?;
    let x = parse_dim(
        take_req(&mut kv, "x", line, "v2 gas_station: missing x")?,
        LENGTH_UNITS,
        line,
        "v2 gas_station: x requires length unit (m, cm, mm, um)",
        "v2 gas_station: invalid x number",
    )?;
    let t = parse_dim(
        take_req(
            &mut kv,
            "temperature",
            line,
            "v2 gas_station: missing temperature",
        )?,
        TEMP_UNITS,
        line,
        "v2 gas_station: temperature requires K unit",
        "v2 gas_station: invalid temperature number",
    )?;
    let mut parts = vec!["gas_station".to_owned(), x, t];
    for sp in species {
        let f_raw = take_req(
            &mut kv,
            sp.as_str(),
            line,
            "v2 gas_station: missing fraction for declared gas_field species",
        )?;
        let f = parse_dimless(f_raw, line, "v2 gas_station: invalid species fraction")?;
        parts.push(f);
    }
    finish_kv(&kv, line, "v2 gas_station: unknown parameter")?;
    Ok(parts.join(" "))
}

fn lower_open_hole_interaction(
    tokens: &[&str],
    line: usize,
) -> Result<String, ReedPerformanceError> {
    let mut kv = parse_kv(tokens, line)?;
    let law = take_req(
        &mut kv,
        "law",
        line,
        "v2 open_hole_interaction: missing law",
    )?;
    let eps = parse_dimless(
        take_req(
            &mut kv,
            "epsilon",
            line,
            "v2 open_hole_interaction: missing epsilon",
        )?,
        line,
        "v2 open_hole_interaction: invalid epsilon",
    )?;
    let mutual = kv.remove("mutual");
    finish_kv(&kv, line, "v2 open_hole_interaction: unknown parameter")?;
    match mutual {
        Some(form) => Ok(format!("open_hole_interaction {law} {eps} {form}")),
        None => Ok(format!("open_hole_interaction {law} {eps}")),
    }
}

fn lower_tonehole_lengths(tokens: &[&str], line: usize) -> Result<String, ReedPerformanceError> {
    let mut kv = parse_kv(tokens, line)?;
    let law = take_req(&mut kv, "law", line, "v2 tonehole_lengths: missing law")?;
    finish_kv(&kv, line, "v2 tonehole_lengths: unknown parameter")?;
    Ok(format!("tonehole_lengths {law}"))
}

fn lower_constriction_noise(tokens: &[&str], line: usize) -> Result<String, ReedPerformanceError> {
    let mut kv = parse_kv(tokens, line)?;
    let seed = parse_u64_field(
        take_req(&mut kv, "seed", line, "v2 constriction_noise: missing seed")?,
        line,
        "v2 constriction_noise: invalid seed integer",
    )?;
    let radius = parse_dim(
        take_req(
            &mut kv,
            "duct_radius",
            line,
            "v2 constriction_noise: missing duct_radius",
        )?,
        LENGTH_UNITS,
        line,
        "v2 constriction_noise: duct_radius requires length unit (m, cm, mm, um)",
        "v2 constriction_noise: invalid duct_radius number",
    )?;
    finish_kv(&kv, line, "v2 constriction_noise: unknown parameter")?;
    Ok(format!("constriction_noise {seed} {radius}"))
}

fn lower_open_hole_orifice(tokens: &[&str], line: usize) -> Result<String, ReedPerformanceError> {
    let mut kv = parse_kv(tokens, line)?;
    let holes = parse_usize_field(
        take_req(
            &mut kv,
            "holes",
            line,
            "v2 open_hole_orifice: missing holes",
        )?,
        line,
        "v2 open_hole_orifice: invalid holes integer",
    )?;
    finish_kv(&kv, line, "v2 open_hole_orifice: unknown parameter")?;
    Ok(format!("open_hole_orifice {holes}"))
}

fn lower_line_ladder(tokens: &[&str], line: usize) -> Result<String, ReedPerformanceError> {
    let mut kv = parse_kv(tokens, line)?;
    let tol = parse_dimless(
        take_req(
            &mut kv,
            "tail_tol",
            line,
            "v2 line_ladder: missing tail_tol",
        )?,
        line,
        "v2 line_ladder: invalid tail_tol",
    )?;
    let taps = parse_usize_field(
        take_req(
            &mut kv,
            "max_taps",
            line,
            "v2 line_ladder: missing max_taps",
        )?,
        line,
        "v2 line_ladder: invalid max_taps integer",
    )?;
    finish_kv(&kv, line, "v2 line_ladder: unknown parameter")?;
    Ok(format!("line_ladder {tol} {taps}"))
}

fn lower_compile_limits(tokens: &[&str], line: usize) -> Result<String, ReedPerformanceError> {
    let mut kv = parse_kv(tokens, line)?;
    let max_work = parse_u64_field(
        take_req(
            &mut kv,
            "max_work",
            line,
            "v2 compile_limits: missing max_work",
        )?,
        line,
        "v2 compile_limits: invalid max_work integer",
    )?;
    let max_controls = parse_usize_field(
        take_req(
            &mut kv,
            "max_controls",
            line,
            "v2 compile_limits: missing max_controls",
        )?,
        line,
        "v2 compile_limits: invalid max_controls integer",
    )?;
    finish_kv(&kv, line, "v2 compile_limits: unknown parameter")?;
    Ok(format!("compile_limits {max_work} {max_controls}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pcm_wav::observation::{ObservationPolicy, PressureRenderer};
    use crate::render::schedule::reed::ReedPerformance;

    const SCHEDULE: &str = "\
frankensim-gesture-schedule-v1
control_rate_hz\t48000
tracks\t1
track\tblow\tblowing-pressure
initial\tpressure-pa\t0e0
events\t2
event\t0e0\t2e-3\tpressure-pa\t2.5e3
event\t8e-3\t2e-3\tpressure-pa\t0e0
";

    fn sample_v1() -> String {
        format!(
            "frankensim-reed-performance-v1\n\
             audio 48000 480 20\n\
             ambient 300.15 101325 0.5\n\
             reed 0.0004 0.013 3464 3.805e-6 659.026 0.114 6.263e6 2.0 1.6e-4 0.0\n\
             slit_length 0.0014\n\
             tongue_contact 2.6e-5 7.61e-5 0.2 0.004 0.001\n\
             baffled_outlet 0 0 0.5 16 64 4800\n\
             exterior 293.15 101325 0\n\
             observer_law iso9613\n\
             termination flanged\n\
             segments 3\n\
             cylinder 0.0074 0.25\n\
             hole 0.0025 0.007 0.0074 1\n\
             cone 0.0074 0.015 0.12\n\
             constriction_noise 7 0.0074\n\
             open_hole_orifice 1\n\
             compile_limits 600000 8192\n\
             schedule\n\
             {SCHEDULE}"
        )
    }

    fn sample_v2_si_reordered() -> String {
        format!(
            "frankensim-reed-performance-v2\n\
             audio full_scale=20Pa samples=480 rate=48000Hz\n\
             ambient pressure=101325Pa relative_humidity=0.5 temperature=300.15K\n\
             reed damping_ratio=0.114 stiffness=659.026N/m mass=3.805e-6kg closing_pressure=3464Pa width=0.013m rest_opening=0.0004m lay_loss=0.0s/m lay_onset=1.6e-4m lay_exponent=2.0 lay_stiffness=6.263e6N/m^2\n\
             slit_length length=0.0014m\n\
             tongue_contact release_duration=0.001s release_start=0.004s force=0.2N reed_area=7.61e-5m2 contact_area=2.6e-5m2\n\
             baffled_outlet band_top=4800Hz angular_points=64 radial_rings=16 z=0.5m y=0m x=0m\n\
             exterior relative_humidity=0 pressure=101325Pa temperature=293.15K\n\
             observer_law law=iso9613\n\
             termination kind=flanged\n\
             segments count=3\n\
             cylinder length=0.25m radius=0.0074m\n\
             hole opening=1 bore_radius=0.0074m chimney_height=0.007m radius=0.0025m\n\
             cone length=0.12m outlet_radius=0.015m inlet_radius=0.0074m\n\
             constriction_noise duct_radius=0.0074m seed=7\n\
             open_hole_orifice holes=1\n\
             compile_limits max_controls=8192 max_work=600000\n\
             schedule\n\
             {SCHEDULE}"
        )
    }

    #[test]
    fn v2_named_dimensioned_renders_bit_identical_to_v1() {
        let v1 = sample_v1();
        let v2 = sample_v2_si_reordered();
        let mut p1 = ReedPerformance::from_bytes_with_policy(
            v1.as_bytes(),
            64,
            ObservationPolicy::Acceptance,
        )
        .unwrap();
        let mut p2 = ReedPerformance::from_bytes_with_policy(
            v2.as_bytes(),
            64,
            ObservationPolicy::Acceptance,
        )
        .unwrap();
        assert_ne!(p1.info().input_hash, p2.info().input_hash);
        assert_eq!(p1.info().sample_rate_hz, p2.info().sample_rate_hz);
        assert_eq!(p1.info().samples, p2.info().samples);
        assert_eq!(p1.info().segments, p2.info().segments);
        assert_eq!(p1.info().tone_holes, p2.info().tone_holes);

        let mut b1 = vec![0.0_f64; 64];
        let mut b2 = vec![0.0_f64; 64];
        for _ in 0..4 {
            p1.block(&mut b1).unwrap();
            p2.block(&mut b2).unwrap();
            let bits1: Vec<u64> = b1.iter().map(|x| x.to_bits()).collect();
            let bits2: Vec<u64> = b2.iter().map(|x| x.to_bits()).collect();
            assert_eq!(bits1, bits2);
        }
    }

    #[test]
    fn v2_unit_conversions_scale_to_si_accurately() {
        let header = "\
frankensim-reed-performance-v2
audio rate=48kHz samples=480 full_scale=0.02kPa
ambient temperature=300.15K pressure=101.325kPa relative_humidity=0
reed rest_opening=0.4mm width=13mm closing_pressure=3.464kPa mass=0.003805g stiffness=0.659026kN/m damping_ratio=0.114
slit_length length=1.4mm
tongue_contact contact_area=26mm2 reed_area=0.761cm2 force=200mN release_start=4ms release_duration=1ms
baffled_outlet x=0cm y=0mm z=50cm radial_rings=16 angular_points=64 band_top=4.8kHz
termination kind=flanged
segments count=1
cylinder radius=7.4mm length=25cm
compile_limits max_work=600000 max_controls=8192";
        let lowered = lower_v2_header(header).unwrap();
        assert!(lowered.starts_with("frankensim-reed-performance-v1\n"));
        let full = format!("{lowered}\nschedule\n{SCHEDULE}");
        let perf = ReedPerformance::from_bytes(full.as_bytes(), 64).unwrap();
        assert_eq!(perf.info().sample_rate_hz, 48_000);
        assert!((perf.info().full_scale_pa - 20.0).abs() < 1e-12);
    }

    #[test]
    fn v2_refuses_positional_missing_unknown_duplicate_and_bad_units() {
        let base = sample_v2_si_reordered();
        let header = base.split_once("\nschedule\n").unwrap().0;

        // Positional bare token rejected.
        let pos = header.replace("rate=48000Hz", "48000");
        assert!(lower_v2_header(&pos).is_err());

        // Missing required field rejected and names the field.
        let missing = header.replace(" rest_opening=0.0004m", "");
        let err = lower_v2_header(&missing).unwrap_err().to_string();
        assert!(err.contains("rest_opening"), "{err}");

        // Wrong unit dimension rejected and names the field.
        let bad_unit = header.replace("rest_opening=0.0004m", "rest_opening=0.0004Pa");
        let err = lower_v2_header(&bad_unit).unwrap_err().to_string();
        assert!(err.contains("rest_opening"), "{err}");

        // Missing unit rejected.
        let no_unit = header.replace("length=0.0014m", "length=0.0014");
        let err = lower_v2_header(&no_unit).unwrap_err().to_string();
        assert!(err.contains("slit_length"), "{err}");

        // Duplicate key rejected.
        let dup = header.replace("length=0.0014m", "length=0.0014m length=0.0014m");
        assert!(lower_v2_header(&dup).is_err());

        // Unknown key rejected.
        let extra = header.replace("length=0.0014m", "length=0.0014m bogus=1");
        assert!(lower_v2_header(&extra).is_err());

        // Gas field + open_hole_interaction + tonehole_lengths v2 lowering preserves exact species order.
        let field_header = "\
frankensim-reed-performance-v2
audio rate=48000Hz samples=480 full_scale=20Pa
ambient pack=breath-woodwind-exhaled-coltman1966-nederveen1969
reed rest_opening=0.0004m width=0.013m closing_pressure=3464Pa mass=3.805e-6kg stiffness=659.026N/m damping_ratio=0.114
baffled_outlet x=0m y=0m z=0.5m radial_rings=16 angular_points=64 band_top=4800Hz
termination kind=flanged
segments count=1
cylinder radius=0.0074m length=0.25m
gas_field mode=continuous steps=8 stations=2 basis=mole species=N2,O2
gas_station temperature=304.15K x=0.0m O2=0.21 N2=0.79
gas_station x=0.25m temperature=295.0K N2=0.79 O2=0.21
open_hole_interaction law=tmmi epsilon=2
tonehole_lengths law=lefebvre-scavone-2012
compile_limits max_work=600000 max_controls=8192";
        let lowered = lower_v2_header(field_header).unwrap();
        assert!(lowered.contains("gas_field continuous 8 2 mole 2 N2 O2\n"));
        assert!(lowered.contains("gas_station 0.0 304.15 0.79 0.21\n"));
        assert!(lowered.contains("open_hole_interaction tmmi 2\n"));
        assert!(lowered.contains("tonehole_lengths lefebvre-scavone-2012\n"));
    }
}
