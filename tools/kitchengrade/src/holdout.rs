//! Holdout-manifest validation and anti-leakage quarantine (`data/kitchens/holdout-manifest.json`).
//!
//! Enforces the >= 25% permanently locked held-out scenario partition and chronological /
//! calibration-ID leakage checks before any `KQ2` or `KQ3` grade may be issued.

use crate::json::{JsonValue, json_string, parse_json};
use crate::sha256::sha256_hex;
use std::collections::{BTreeMap, BTreeSet};

/// Schema identifier for kitchen holdout manifests.
pub const HOLDOUT_MANIFEST_SCHEMA: &str = "frankensim-kitchen-holdout-manifest-v1";

/// Scenario partition in a locked holdout manifest.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScenarioPartition {
    /// Available for field identification inside `[t_cal_start, t_cal_end]`.
    Calibration,
    /// Permanently locked blind evaluation scenario (`>= 25%` of total scenarios).
    Holdout,
}

impl ScenarioPartition {
    /// Stable wire string representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Calibration => "calibration",
            Self::Holdout => "holdout",
        }
    }

    /// Parse wire string representation.
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw {
            "calibration" => Ok(Self::Calibration),
            "holdout" => Ok(Self::Holdout),
            other => Err(format!(
                "invalid scenario partition {other:?}; expected \"calibration\" or \"holdout\""
            )),
        }
    }
}

/// One locked scenario entry in `holdout-manifest.json`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HoldoutScenarioEntry {
    /// Unique scenario identifier.
    pub id: String,
    /// Calibration or permanently locked holdout partition.
    pub partition: ScenarioPartition,
    /// Scenario UTC epoch timestamp in seconds.
    pub timestamp_utc_s: i64,
    /// SHA-256 hex digest of the immutable reference dataset bytes.
    pub dataset_sha256: String,
    /// If true, marks a cross-load/unseen-menu KQ2 holdout not strictly after `calibration_window_end_utc_s`.
    pub unseen_menu: bool,
}

/// Parsed and validated holdout manifest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HoldoutManifest {
    /// Commercial kitchen family slug.
    pub family: String,
    /// Inclusive end of the permitted calibration window `[t_cal_start, t_cal_end]` (UTC seconds).
    pub calibration_window_end_utc_s: i64,
    /// Deterministic ordered scenario map keyed by scenario ID.
    pub scenarios: BTreeMap<String, HoldoutScenarioEntry>,
    /// SHA-256 hex digest of the canonical manifest bytes.
    pub manifest_sha256: String,
}

/// Summary statistics of a validated holdout manifest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HoldoutSummary {
    /// Total registered scenarios.
    pub total: usize,
    /// Calibration-eligible scenarios.
    pub calibration_count: usize,
    /// Permanently locked holdout scenarios.
    pub holdout_count: usize,
    /// Integer percentage floor `(holdout_count * 100) / total`.
    pub holdout_pct_floor: usize,
}

impl HoldoutManifest {
    /// Parse and validate a `holdout-manifest.json` document fail-closed.
    #[allow(clippy::too_many_lines)]
    pub fn parse_and_validate(raw_json: &str) -> Result<Self, String> {
        let root = parse_json(raw_json)?;
        let map = root
            .as_object()
            .ok_or_else(|| "holdout manifest must be a JSON object".to_string())?;
        match map.get("schema").and_then(JsonValue::as_str) {
            Some(HOLDOUT_MANIFEST_SCHEMA) => {}
            Some(other) => {
                return Err(format!(
                    "holdout manifest declares schema {other:?}, expected {HOLDOUT_MANIFEST_SCHEMA:?}"
                ));
            }
            None => return Err("holdout manifest missing string \"schema\"".to_string()),
        }
        let family = map
            .get("family")
            .and_then(JsonValue::as_str)
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| "holdout manifest missing non-empty string \"family\"".to_string())?
            .to_string();
        let calibration_window_end_utc_s = map
            .get("calibration_window_end_utc_s")
            .and_then(JsonValue::as_i64)
            .ok_or_else(|| {
                "holdout manifest missing integer \"calibration_window_end_utc_s\"".to_string()
            })?;
        let items = map
            .get("scenarios")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| "holdout manifest missing \"scenarios\" array".to_string())?;
        if items.is_empty() {
            return Err("holdout manifest \"scenarios\" array must not be empty".to_string());
        }

        let mut scenarios = BTreeMap::new();
        for (idx, item) in items.iter().enumerate() {
            let entry = item
                .as_object()
                .ok_or_else(|| format!("scenarios[{idx}] must be a JSON object"))?;
            let id = entry
                .get("id")
                .and_then(JsonValue::as_str)
                .filter(|s| !s.trim().is_empty())
                .ok_or_else(|| format!("scenarios[{idx}] missing non-empty string \"id\""))?
                .to_string();
            let partition_raw = entry
                .get("partition")
                .and_then(JsonValue::as_str)
                .ok_or_else(|| format!("scenarios[{idx}] ({id}) missing string \"partition\""))?;
            let partition = ScenarioPartition::parse(partition_raw)?;
            let timestamp_utc_s = entry
                .get("timestamp_utc_s")
                .and_then(JsonValue::as_i64)
                .ok_or_else(|| {
                    format!("scenarios[{idx}] ({id}) missing integer \"timestamp_utc_s\"")
                })?;
            let dataset_sha256 = entry
                .get("dataset_sha256")
                .and_then(JsonValue::as_str)
                .filter(|s| is_valid_sha256_hex(s))
                .ok_or_else(|| {
                    format!(
                        "scenarios[{idx}] ({id}) \"dataset_sha256\" must be a 64-char lowercase hex SHA-256"
                    )
                })?
                .to_string();
            let unseen_menu = match entry.get("unseen_menu") {
                None => false,
                Some(JsonValue::Bool(b)) => *b,
                Some(JsonValue::String(s)) if s == "yes" => true,
                Some(JsonValue::String(s)) if s == "no" => false,
                Some(_) => {
                    return Err(format!(
                        "scenarios[{idx}] ({id}) \"unseen_menu\" must be bool or \"yes\"|\"no\""
                    ));
                }
            };

            if partition == ScenarioPartition::Calibration
                && timestamp_utc_s > calibration_window_end_utc_s
            {
                return Err(format!(
                    "calibration scenario {id:?} has timestamp_utc_s={timestamp_utc_s} after \
                     calibration_window_end_utc_s={calibration_window_end_utc_s}"
                ));
            }
            if partition == ScenarioPartition::Holdout
                && !unseen_menu
                && timestamp_utc_s <= calibration_window_end_utc_s
            {
                return Err(format!(
                    "chronological holdout scenario {id:?} has timestamp_utc_s={timestamp_utc_s} \
                     <= calibration_window_end_utc_s={calibration_window_end_utc_s}; holdout \
                     days must lie strictly after the calibration window unless unseen_menu=true"
                ));
            }

            if scenarios
                .insert(
                    id.clone(),
                    HoldoutScenarioEntry {
                        id: id.clone(),
                        partition,
                        timestamp_utc_s,
                        dataset_sha256,
                        unseen_menu,
                    },
                )
                .is_some()
            {
                return Err(format!("duplicate scenario id {id:?} in holdout manifest"));
            }
        }

        let manifest = Self {
            family,
            calibration_window_end_utc_s,
            scenarios,
            manifest_sha256: sha256_hex(raw_json.as_bytes()),
        };
        manifest.validate_holdout_ratio()?;
        Ok(manifest)
    }

    /// Enforce the hard >= 25% holdout partition requirement (`holdout * 4 >= total`).
    pub fn validate_holdout_ratio(&self) -> Result<HoldoutSummary, String> {
        let total = self.scenarios.len();
        if total == 0 {
            return Err("holdout manifest contains zero scenarios".to_string());
        }
        let holdout_count = self
            .scenarios
            .values()
            .filter(|s| s.partition == ScenarioPartition::Holdout)
            .count();
        let calibration_count = total - holdout_count;
        if holdout_count.saturating_mul(4) < total {
            return Err(format!(
                "holdout partition is {holdout_count}/{total} (< 25%); kitchen verification \
                 doctrine requires >= 25% permanently locked held-out scenarios"
            ));
        }
        Ok(HoldoutSummary {
            total,
            calibration_count,
            holdout_count,
            holdout_pct_floor: (holdout_count * 100) / total,
        })
    }

    /// Detect any holdout leakage between `calibration_used_ids` and the locked holdout partition,
    /// as well as chronological or unregistered scenario violations.
    pub fn check_leakage(
        &self,
        calibration_used_ids: &[String],
        graded_scenario_id: &str,
        graded_timestamp_utc_s: i64,
        require_holdout_partition: bool,
    ) -> Result<&HoldoutScenarioEntry, String> {
        let used: BTreeSet<&str> = calibration_used_ids.iter().map(String::as_str).collect();

        // 1. No locked holdout scenario may EVER appear in calibration_used_ids.
        for entry in self.scenarios.values() {
            if entry.partition == ScenarioPartition::Holdout && used.contains(entry.id.as_str()) {
                return Err(format!(
                    "locked holdout scenario {:?} appeared in calibration_used_ids; \
                     holdout leakage invalidates all grades for this model",
                    entry.id
                ));
            }
        }

        // 2. Graded scenario must be registered in the manifest.
        let Some(entry) = self.scenarios.get(graded_scenario_id) else {
            return Err(format!(
                "graded scenario {graded_scenario_id:?} is not registered in holdout manifest for \
                 family {:?}",
                self.family
            ));
        };

        // 3. KQ2/KQ3 grades require a holdout scenario and strict non-overlap.
        if require_holdout_partition && entry.partition != ScenarioPartition::Holdout {
            return Err(format!(
                "scenario {graded_scenario_id:?} is in partition {:?}, not \"holdout\"; \
                 KQ2/KQ3 verification grades must evaluate strictly on locked holdout scenarios",
                entry.partition.as_str()
            ));
        }

        if entry.partition == ScenarioPartition::Holdout {
            if used.contains(graded_scenario_id) {
                return Err(format!(
                    "graded holdout scenario {graded_scenario_id:?} was used during calibration"
                ));
            }
            if !entry.unseen_menu && graded_timestamp_utc_s <= self.calibration_window_end_utc_s {
                return Err(format!(
                    "graded holdout scenario {graded_scenario_id:?} timestamp {graded_timestamp_utc_s} \
                     <= calibration_window_end_utc_s {}",
                    self.calibration_window_end_utc_s
                ));
            }
        }

        Ok(entry)
    }

    /// Render a canonical JSON representation of this holdout manifest.
    #[must_use]
    pub fn to_canonical_json(&self) -> String {
        let mut out = String::new();
        out.push_str("{\"schema\":");
        out.push_str(&json_string(HOLDOUT_MANIFEST_SCHEMA));
        out.push_str(",\"family\":");
        out.push_str(&json_string(&self.family));
        out.push_str(",\"calibration_window_end_utc_s\":");
        out.push_str(&self.calibration_window_end_utc_s.to_string());
        out.push_str(",\"scenarios\":[");
        for (i, entry) in self.scenarios.values().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str("{\"id\":");
            out.push_str(&json_string(&entry.id));
            out.push_str(",\"partition\":");
            out.push_str(&json_string(entry.partition.as_str()));
            out.push_str(",\"timestamp_utc_s\":");
            out.push_str(&entry.timestamp_utc_s.to_string());
            out.push_str(",\"dataset_sha256\":");
            out.push_str(&json_string(&entry.dataset_sha256));
            out.push_str(",\"unseen_menu\":");
            out.push_str(if entry.unseen_menu { "true" } else { "false" });
            out.push('}');
        }
        out.push_str("]}");
        out
    }
}

/// Validate a 64-character lowercase hexadecimal SHA-256 string.
#[must_use]
pub fn is_valid_sha256_hex(raw: &str) -> bool {
    raw.len() == 64
        && raw
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sha(ch: char) -> String {
        std::iter::repeat_n(ch, 64).collect()
    }

    #[test]
    fn holdout_ratio_below_25_percent_is_refused() {
        let json = format!(
            r#"{{"schema":"{HOLDOUT_MANIFEST_SCHEMA}","family":"walkin","calibration_window_end_utc_s":1000,"scenarios":[
                {{"id":"s1","partition":"calibration","timestamp_utc_s":100,"dataset_sha256":"{}"}},
                {{"id":"s2","partition":"calibration","timestamp_utc_s":200,"dataset_sha256":"{}"}},
                {{"id":"s3","partition":"calibration","timestamp_utc_s":300,"dataset_sha256":"{}"}},
                {{"id":"s4","partition":"calibration","timestamp_utc_s":400,"dataset_sha256":"{}"}},
                {{"id":"s5","partition":"holdout","timestamp_utc_s":2000,"dataset_sha256":"{}"}}
            ]}}"#,
            sha('a'),
            sha('b'),
            sha('c'),
            sha('d'),
            sha('e')
        );
        let err = HoldoutManifest::parse_and_validate(&json).unwrap_err();
        assert!(err.contains("1/5 (< 25%)"), "{err}");
    }

    #[test]
    fn exact_25_percent_holdout_passes_and_catches_leakage() {
        let json = format!(
            r#"{{"schema":"{HOLDOUT_MANIFEST_SCHEMA}","family":"walkin","calibration_window_end_utc_s":1000,"scenarios":[
                {{"id":"s1","partition":"calibration","timestamp_utc_s":100,"dataset_sha256":"{}"}},
                {{"id":"s2","partition":"calibration","timestamp_utc_s":200,"dataset_sha256":"{}"}},
                {{"id":"s3","partition":"calibration","timestamp_utc_s":300,"dataset_sha256":"{}"}},
                {{"id":"h1","partition":"holdout","timestamp_utc_s":2000,"dataset_sha256":"{}"}}
            ]}}"#,
            sha('a'),
            sha('b'),
            sha('c'),
            sha('d')
        );
        let manifest = HoldoutManifest::parse_and_validate(&json).expect("valid 25% manifest");
        let summary = manifest.validate_holdout_ratio().expect("ratio ok");
        assert_eq!(summary.holdout_count, 1);
        assert_eq!(summary.total, 4);
        assert_eq!(summary.holdout_pct_floor, 25);

        // Clean holdout check succeeds.
        manifest
            .check_leakage(&["s1".to_string(), "s2".to_string()], "h1", 2000, true)
            .expect("clean holdout");

        // Putting h1 into calibration_used_ids triggers leakage refusal.
        let leak = manifest
            .check_leakage(&["s1".to_string(), "h1".to_string()], "h1", 2000, true)
            .unwrap_err();
        assert!(leak.contains("holdout leakage"), "{leak}");
    }
}
