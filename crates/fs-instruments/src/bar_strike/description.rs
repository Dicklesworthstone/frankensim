//! Unified bar-instrument description (`frankensim.bar-instrument-description.v1`) and
//! deterministic lowering into `frankensim.bar-card.v1` (bead 3gc12.12.2).
//!
//! Format: header line `frankensim.bar-instrument-description.v1`, followed by tab-separated
//! rows `key\tvalue...\tunits` (first column is the key, last column is the declared unit or `-`,
//! and all intermediate columns form the value, preserving multi-column card tuples verbatim).
//!
//! Sections:
//! - `instrument.family` — bar instrument family (`marimba`, `vibraphone`, `xylophone`).
//! - `default.<card_key>` — values shared by every configuration unless overridden or omitted.
//! - `preset.<preset>.<card_key>` — named reusable parts (woods, loss models, mallets, observer
//!   settings, per-note bar outlines, resonator tubes).
//! - `config.<cfg>.presets` — comma-separated list of presets applied in order on top of defaults.
//! - `config.<cfg>.omit` — optional comma-separated list of inherited card keys removed for `<cfg>`.
//! - `config.<cfg>.comment` — optional `# ...` header comment(s) emitted after the schema line.
//! - `config.<cfg>.key_order` — optional comma-separated key order for exact legacy byte parity.
//! - `config.<cfg>.filename` — optional lowered filename (defaults to `<cfg>.bar`).
//! - `config.<cfg>.<card_key>` — per-configuration overrides (also supports `mm`/`cm`/`in`, `kHz`,
//!   `ms`, `kPa`, `m^2`, `m^3` with exact conversion to SI; canonical SI strings pass verbatim).

use crate::bar_strike::card::Card;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

pub const DESCRIPTION_HEADER: &str = "frankensim.bar-instrument-description.v1";
const CARD_HEADER: &str = "frankensim.bar-card.v1";

const CANONICAL_CARD_KEYS: &[&str] = &[
    "name",
    "source",
    "note",
    "length_m",
    "width_m",
    "thickness_m",
    "profile",
    "profile_arc",
    "profile_stations_m",
    "through_holes_m",
    "reference_state",
    "wood_density",
    "wood_youngs_longitudinal",
    "wood_ratios",
    "mesh_counts",
    "mesh_rungs",
    "band_hz",
    "windows",
    "window_factor_gib",
    "window_budget_gib",
    "reference_vertical_hz",
    "strike_fraction",
    "receiver_m",
    "bem_stride",
    "gas",
    "loss",
    "mallet_contact_pack",
    "mallet_contact",
    "mallet_properties",
    "mallet_speed_m_s",
    "duration_s",
    "substeps",
    "rate_hz",
    "full_scale_pa",
    "maximum_relative_halfwidth",
    "observer",
    "observer_fit_order",
    "observer_held_out_budget",
    "observer_rigid_rows",
    "bar_self_radiation",
    "resonator",
    "resonator_volume_m3",
    "resonator_opening_area_m2",
    "resonator_neck_length_m",
    "resonator_wet_x_m",
    "resonator_measured_hz",
    "tube",
    "tube_radius_m",
    "tube_air_length_m",
    "tube_gap_m",
    "tube_modes",
    "tube_bore_m",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum UnitKind {
    Length,
    Frequency,
    Time,
    Pressure,
    Velocity,
    Area,
    Volume,
    None,
}

fn unit_kind_for(key: &str) -> UnitKind {
    match key {
        "length_m"
        | "width_m"
        | "thickness_m"
        | "tube_radius_m"
        | "tube_air_length_m"
        | "tube_gap_m"
        | "resonator_neck_length_m" => UnitKind::Length,
        "band_hz" | "rate_hz" | "resonator_measured_hz" => UnitKind::Frequency,
        "duration_s" => UnitKind::Time,
        "full_scale_pa" => UnitKind::Pressure,
        "mallet_speed_m_s" => UnitKind::Velocity,
        "resonator_opening_area_m2" => UnitKind::Area,
        "resonator_volume_m3" => UnitKind::Volume,
        _ => UnitKind::None,
    }
}

fn format_si(value: f64) -> String {
    if value == 0.0 {
        return "0".to_owned();
    }
    let rounded = value.round();
    if (value - rounded).abs() <= 1e-12 * value.abs().max(1.0) && value.abs() < 1e15 {
        format!("{}", rounded as i64)
    } else {
        format!("{value}")
    }
}

fn normalize_unit_value(
    line_no: usize,
    card_key: &str,
    raw_value: &str,
    unit: &str,
) -> Result<String, String> {
    let kind = unit_kind_for(card_key);
    let factor = match (kind, unit) {
        (UnitKind::Length, "m")
        | (UnitKind::Frequency, "Hz")
        | (UnitKind::Time, "s")
        | (UnitKind::Pressure, "Pa")
        | (UnitKind::Velocity, "m/s")
        | (UnitKind::Area, "m2" | "m^2")
        | (UnitKind::Volume, "m3" | "m^3")
        | (UnitKind::None, "-") => return Ok(raw_value.to_owned()),
        (UnitKind::Length, "mm") => 1e-3,
        (UnitKind::Length, "cm") => 1e-2,
        (UnitKind::Length, "in") => 0.0254,
        (UnitKind::Frequency, "kHz") => 1e3,
        (UnitKind::Time, "ms") => 1e-3,
        (UnitKind::Pressure, "kPa") => 1e3,
        (UnitKind::Area, "cm2" | "cm^2") => 1e-4,
        (UnitKind::Area, "mm2" | "mm^2") => 1e-6,
        (UnitKind::Volume, "cm3" | "cm^3" | "mL") => 1e-6,
        (UnitKind::Volume, "L") => 1e-3,
        (UnitKind::None, "m" | "Hz" | "GiB" | "1") => return Ok(raw_value.to_owned()),
        _ => {
            return Err(format!(
                "line {line_no}: key `{card_key}` has incompatible unit `{unit}`"
            ));
        }
    };
    let parsed: f64 = raw_value.parse().map_err(|_| {
        format!("line {line_no}: key `{card_key}` value `{raw_value}` is not a finite number")
    })?;
    if !parsed.is_finite() {
        return Err(format!("line {line_no}: key `{card_key}` must be finite"));
    }
    let si = parsed * factor;
    if card_key == "rate_hz" {
        let rounded = si.round();
        if (si - rounded).abs() > 1e-9 || rounded <= 0.0 {
            return Err(format!(
                "line {line_no}: `rate_hz` must convert to a positive integer Hz"
            ));
        }
        return Ok(format!("{}", rounded as u64));
    }
    Ok(format_si(si))
}

#[derive(Clone, Debug, Default)]
struct ConfigSpec {
    presets: Vec<String>,
    omit: BTreeSet<String>,
    comments: Vec<String>,
    comments_before: BTreeMap<String, Vec<String>>,
    comments_after: Vec<String>,
    key_order: Option<Vec<String>>,
    filename: Option<String>,
    overrides: BTreeMap<String, String>,
}

/// One bar instrument (marimba, vibraphone, xylophone) declared as shared defaults, reusable
/// parts/presets, and named bar configurations.
#[derive(Clone, Debug)]
pub struct BarInstrumentDescription {
    pub family: String,
    defaults: BTreeMap<String, String>,
    presets: BTreeMap<String, BTreeMap<String, String>>,
    configs: BTreeMap<String, ConfigSpec>,
    config_order: Vec<String>,
}

impl BarInstrumentDescription {
    pub fn load(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::parse(&text).map_err(|e| format!("{}: {e}", path.display()))
    }

    pub fn parse(text: &str) -> Result<Self, String> {
        let mut lines = text.lines().enumerate();
        let Some((_, first)) = lines.next() else {
            return Err("empty bar instrument description".to_owned());
        };
        if first.trim() != DESCRIPTION_HEADER {
            return Err(format!(
                "line 1: expected `{DESCRIPTION_HEADER}`, got `{}`",
                first.trim()
            ));
        }

        let mut family: Option<String> = None;
        let mut defaults: BTreeMap<String, String> = BTreeMap::new();
        let mut presets: BTreeMap<String, BTreeMap<String, String>> = BTreeMap::new();
        let mut configs: BTreeMap<String, ConfigSpec> = BTreeMap::new();
        let mut config_order: Vec<String> = Vec::new();
        let mut seen_keys: BTreeSet<String> = BTreeSet::new();

        for (idx, raw_line) in lines {
            let line_no = idx + 1;
            let trimmed = raw_line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let cols: Vec<&str> = raw_line.split('\t').collect();
            if cols.len() < 3 {
                return Err(format!(
                    "line {line_no}: expected at least 3 tab-separated columns (key, value, units)"
                ));
            }
            let key = cols[0].trim();
            let unit = cols[cols.len() - 1].trim();
            let value = cols[1..cols.len() - 1].join("\t");
            if key == "key" && value == "value" && unit == "units" {
                continue;
            }
            let allow_repeat = key.starts_with("config.")
                && (key.ends_with(".comment")
                    || key.ends_with(".comment_after")
                    || key.contains(".comment_before."));
            if !allow_repeat && !seen_keys.insert(key.to_owned()) {
                return Err(format!("line {line_no}: duplicate key `{key}`"));
            }

            if key == "instrument.family" {
                if unit != "-" {
                    return Err(format!(
                        "line {line_no}: `instrument.family` unit must be `-`"
                    ));
                }
                family = Some(value);
                continue;
            }
            if let Some(card_key) = key.strip_prefix("default.") {
                let norm = normalize_unit_value(line_no, card_key, &value, unit)?;
                defaults.insert(card_key.to_owned(), norm);
                continue;
            }
            if let Some(rest) = key.strip_prefix("preset.") {
                let Some((preset_name, card_key)) = rest.split_once('.') else {
                    return Err(format!(
                        "line {line_no}: expected `preset.<name>.<card_key>`, got `{key}`"
                    ));
                };
                if preset_name.is_empty() || card_key.is_empty() {
                    return Err(format!("line {line_no}: malformed preset key `{key}`"));
                }
                let norm = normalize_unit_value(line_no, card_key, &value, unit)?;
                presets
                    .entry(preset_name.to_owned())
                    .or_default()
                    .insert(card_key.to_owned(), norm);
                continue;
            }
            if let Some(rest) = key.strip_prefix("config.") {
                let Some((cfg_name, field)) = rest.split_once('.') else {
                    return Err(format!(
                        "line {line_no}: expected `config.<name>.<field>`, got `{key}`"
                    ));
                };
                if cfg_name.is_empty() || field.is_empty() {
                    return Err(format!("line {line_no}: malformed config key `{key}`"));
                }
                if !configs.contains_key(cfg_name) {
                    config_order.push(cfg_name.to_owned());
                }
                let spec = configs.entry(cfg_name.to_owned()).or_default();
                match field {
                    "presets" => {
                        if !value.is_empty() && value != "-" {
                            spec.presets = value
                                .split(',')
                                .map(str::trim)
                                .filter(|s| !s.is_empty())
                                .map(str::to_owned)
                                .collect();
                        }
                    }
                    "omit" => {
                        if !value.is_empty() && value != "-" {
                            for k in value.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                                spec.omit.insert(k.to_owned());
                            }
                        }
                    }
                    "comment" => {
                        spec.comments.push(value);
                    }
                    "comment_after" => {
                        spec.comments_after.push(value);
                    }
                    _ if field.starts_with("comment_before.") => {
                        let target_key = &field["comment_before.".len()..];
                        if target_key.is_empty() {
                            return Err(format!(
                                "line {line_no}: malformed comment_before key `{key}`"
                            ));
                        }
                        spec.comments_before
                            .entry(target_key.to_owned())
                            .or_default()
                            .push(value);
                    }
                    "key_order" => {
                        spec.key_order = Some(
                            value
                                .split(',')
                                .map(str::trim)
                                .filter(|s| !s.is_empty())
                                .map(str::to_owned)
                                .collect(),
                        );
                    }
                    "filename" => {
                        spec.filename = Some(value);
                    }
                    card_key => {
                        let norm = normalize_unit_value(line_no, card_key, &value, unit)?;
                        spec.overrides.insert(card_key.to_owned(), norm);
                    }
                }
                continue;
            }
            return Err(format!("line {line_no}: unknown description key `{key}`"));
        }

        let family = family.ok_or_else(|| "missing `instrument.family` row".to_owned())?;
        if configs.is_empty() {
            return Err("bar instrument description declares no `config.*` entries".to_owned());
        }
        for (cfg_name, spec) in &configs {
            for preset in &spec.presets {
                if !presets.contains_key(preset) {
                    return Err(format!(
                        "config `{cfg_name}` references unknown preset `{preset}`"
                    ));
                }
            }
        }
        Ok(Self {
            family,
            defaults,
            presets,
            configs,
            config_order,
        })
    }

    pub fn config_names(&self) -> &[String] {
        &self.config_order
    }

    pub fn filename_for(&self, config: &str) -> Result<String, String> {
        let spec = self.configs.get(config).ok_or_else(|| {
            format!(
                "unknown configuration `{config}` in `{}` description (available: {})",
                self.family,
                self.config_order.join(", ")
            )
        })?;
        Ok(spec
            .filename
            .clone()
            .unwrap_or_else(|| format!("{config}.bar")))
    }

    /// Lower one named configuration into canonical `frankensim.bar-card.v1` text.
    pub fn lower_card_text(&self, config: &str) -> Result<String, String> {
        let spec = self.configs.get(config).ok_or_else(|| {
            format!(
                "unknown configuration `{config}` in `{}` description (available: {})",
                self.family,
                self.config_order.join(", ")
            )
        })?;
        let mut rows = self.defaults.clone();
        for preset in &spec.presets {
            if let Some(p_rows) = self.presets.get(preset) {
                for (k, v) in p_rows {
                    rows.insert(k.clone(), v.clone());
                }
            }
        }
        for omitted in &spec.omit {
            rows.remove(omitted);
        }
        for (k, v) in &spec.overrides {
            rows.insert(k.clone(), v.clone());
        }
        rows.entry("name".to_owned())
            .or_insert_with(|| config.to_owned());

        let mut out = String::new();
        out.push_str(CARD_HEADER);
        out.push('\n');
        for comment in &spec.comments {
            out.push_str(comment);
            out.push('\n');
        }

        let emit_row = |out: &mut String, k: &str, v: &str| {
            if let Some(before) = spec.comments_before.get(k) {
                for comment in before {
                    out.push_str(comment);
                    out.push('\n');
                }
            }
            out.push_str(k);
            out.push('\t');
            out.push_str(v);
            out.push('\n');
        };

        let mut emitted: BTreeSet<String> = BTreeSet::new();
        if let Some(order) = &spec.key_order {
            for k in order {
                if let Some(v) = rows.get(k) {
                    emit_row(&mut out, k, v);
                    emitted.insert(k.clone());
                }
            }
        } else {
            for &k in CANONICAL_CARD_KEYS {
                if let Some(v) = rows.get(k) {
                    emit_row(&mut out, k, v);
                    emitted.insert(k.to_owned());
                }
            }
        }
        for (k, v) in &rows {
            if !emitted.contains(k) {
                emit_row(&mut out, k, v);
            }
        }
        for comment in &spec.comments_after {
            out.push_str(comment);
            out.push('\n');
        }
        Ok(out)
    }

    /// Lower and validate one named configuration into an in-memory [`Card`].
    pub fn lower_card(&self, config: &str, root: &Path) -> Result<Card, String> {
        let text = self.lower_card_text(config)?;
        Card::parse(&text, root)
    }

    /// Lower every declared configuration into `<out_dir>/<filename>`.
    pub fn lower_all(&self, out_dir: &Path, root: &Path) -> Result<usize, String> {
        std::fs::create_dir_all(out_dir)
            .map_err(|e| format!("create {}: {e}", out_dir.display()))?;
        let mut count = 0usize;
        for cfg in &self.config_order {
            let text = self.lower_card_text(cfg)?;
            // Validate every lowered card through Card::parse before writing.
            Card::parse(&text, root).map_err(|e| format!("config `{cfg}`: {e}"))?;
            let dst = out_dir.join(self.filename_for(cfg)?);
            std::fs::write(&dst, text.as_bytes())
                .map_err(|e| format!("write {}: {e}", dst.display()))?;
            count += 1;
        }
        Ok(count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn repo_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(Path::parent)
            .expect("workspace root")
            .to_path_buf()
    }

    #[test]
    fn marimba_vibraphone_and_xylophone_descriptions_lower_all_57_cards_byte_for_byte() {
        let root = repo_root();
        let base = root.join("data/instruments/descriptions");
        let mut total = 0usize;
        for (family, expected_count) in [("marimba", 40usize), ("vibraphone", 6), ("xylophone", 11)]
        {
            let dir = base.join(family);
            let desc = BarInstrumentDescription::load(&dir.join("description.tsv"))
                .unwrap_or_else(|e| panic!("load {family}/description.tsv: {e}"));
            assert_eq!(desc.family, family);
            assert_eq!(
                desc.config_names().len(),
                expected_count,
                "{family} config count"
            );
            for cfg in desc.config_names() {
                let lowered = desc
                    .lower_card_text(cfg)
                    .unwrap_or_else(|e| panic!("lower {family}/{cfg}: {e}"));
                let filename = desc.filename_for(cfg).expect("filename");
                let committed = std::fs::read_to_string(dir.join(&filename))
                    .unwrap_or_else(|e| panic!("read committed {family}/{filename}: {e}"));
                assert_eq!(
                    lowered, committed,
                    "{family}/{filename} lowered text diverged from committed card"
                );
                let card = Card::parse(&lowered, &root)
                    .unwrap_or_else(|e| panic!("Card::parse {family}/{cfg}: {e}"));
                let ref_card = Card::load(&dir.join(&filename), &root)
                    .unwrap_or_else(|e| panic!("Card::load {family}/{filename}: {e}"));
                assert_eq!(card.name, ref_card.name);
                assert_eq!(card.length_m.to_bits(), ref_card.length_m.to_bits());
                assert_eq!(card.band_hz.to_bits(), ref_card.band_hz.to_bits());
                assert_eq!(card.tube, ref_card.tube);
                assert_eq!(card.resonator, ref_card.resonator);
                // Admit the actual load data too. Lowering preserves paths
                // verbatim even if a property uses an incompatible unit.
                let mass = std::fs::read_to_string(&card.mallet_properties_path).unwrap();
                crate::bar_strike::render::scalar(&mass, "mallet_equivalent_mass")
                    .unwrap_or_else(|e| panic!("{family}/{cfg}: {e}"));
                if let Some(path) = card.loss_path {
                    crate::bar_strike::render::Loss::read(&std::fs::read_to_string(path).unwrap())
                        .unwrap_or_else(|e| panic!("{family}/{cfg}: {e}"));
                }
                total += 1;
            }
        }
        assert_eq!(total, 57, "all 57 committed .bar cards verified");
    }

    #[test]
    fn non_si_units_convert_cleanly_and_wrong_dimensions_or_unknown_configs_refuse() {
        let root = repo_root();
        let text = "\
frankensim.bar-instrument-description.v1
key\tvalue\tunits
instrument.family\txylophone\t-
default.profile\tuniform\t-
default.wood_density\tdata/matdb/seed-v1/mallet-boxwood-rosewood-bar-doutaut-chaigne-jp4-1994/properties.tsv\t-
default.wood_youngs_longitudinal\tdata/matdb/seed-v1/mallet-boxwood-rosewood-bar-doutaut-chaigne-jp4-1994/properties.tsv\t-
default.wood_ratios\tdata/matdb/seed-v1/mahogany-honduras-fpl-gtr282/properties.tsv\t-
default.mesh_counts\t16\t4\t2\t-
default.mesh_rungs\t1\t-
default.windows\t4\t-
default.strike_fraction\t0.5\t-
default.receiver_m\t0.15\t0.2\t1.0\t-
default.bem_stride\t1\t-
default.gas\tcrates/fs-couple/examples/dry-air-20c.gas\t-
default.loss\tdata/instruments/descriptions/bars/rosewood-loss-fit3-test.tsv\t-
default.mallet_contact_pack\tcontact-rubber-mallet-on-padouk-bar-chaigne-doutaut1997\t-
default.mallet_contact\tdata/matdb/seed-v1/contact-rubber-mallet-on-padouk-bar-chaigne-doutaut1997/contact.tsv\t-
default.mallet_properties\tdata/matdb/seed-v1/mallet-rubber-padouk-bar-chaigne-doutaut1997/properties.tsv\t-
default.mallet_speed_m_s\t1.0\tm/s
default.substeps\t16\t-
default.rate_hz\t48\tkHz
default.full_scale_pa\t0.002\tkPa
config.c5.length_m\t293\tmm
config.c5.width_m\t3.8\tcm
config.c5.thickness_m\t18\tmm
config.c5.band_hz\t4.2\tkHz
config.c5.duration_s\t500\tms
";
        let desc = BarInstrumentDescription::parse(text).expect("valid non-SI description");
        let card = desc.lower_card("c5", &root).expect("lower c5");
        assert!((card.length_m - 0.293).abs() < 1e-12);
        assert!((card.width_m - 0.038).abs() < 1e-12);
        assert!((card.thickness_m - 0.018).abs() < 1e-12);
        assert!((card.band_hz - 4200.0).abs() < 1e-9);
        assert!((card.duration_s - 0.5).abs() < 1e-12);
        assert_eq!(card.rate_hz, 48_000);
        assert!((card.full_scale_pa - 2.0).abs() < 1e-12);

        // Refusal: unknown config
        assert!(desc.lower_card_text("missing-bar").is_err());
        // Refusal: wrong unit dimension (Hz for length_m)
        let bad_unit = text.replace("config.c5.length_m\t293\tmm", "config.c5.length_m\t293\tHz");
        assert!(
            BarInstrumentDescription::parse(&bad_unit)
                .unwrap_err()
                .contains("incompatible unit")
        );
        // Refusal: unknown preset
        let bad_preset = format!("{text}config.c5.presets\tno_such_preset\t-\n");
        assert!(
            BarInstrumentDescription::parse(&bad_preset)
                .unwrap_err()
                .contains("unknown preset")
        );
    }
}
