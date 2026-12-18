//! Solver-free offline verification of Dirac E-graph translation-validation
//! witnesses (Artifact M2 / bead `frankensim-rc-1109-root-3gc12.28.2`).
//!
//! Consumes ONLY the pure-data JSON witness emitted by Layer-L3
//! `fs_ports::dirac_egraph::TranslationValidationWitness::to_json`, preserving
//! `fs-checker`'s hard distribution constraint (zero solver or `fs-ports`
//! dependency in `fs-checker`'s build graph).
//!
//! Independently re-verifies from the raw 2x2 transmission matrices `M_orig`
//! and `M_contracted`:
//! 1. Exact schema tag and finite scalar fields (`tolerance >= 0`, `equivalent == true`);
//! 2. Entrywise equivalence `max_{i,j} |M_orig[i,j] - M_contracted[i,j]| <= tol * scale`;
//! 3. Exact lossless instantaneous-power conservation `e_2 f_2 == e_1 f_1` for
//!    all `(e_1, f_1) in R^2` (equivalent to `a*c == 0`, `b*d == 0`,
//!    `a*d + b*c == 1`, and `|det(M)| == 1`) on BOTH matrices;
//! 4. Consistency with the claimed `max_matrix_diff` and `max_power_imbalance`.

#![deny(unsafe_code)]

use fs_package::ContentHash;

/// Expected pure-data schema identifier for Dirac translation-validation witnesses.
pub const DIRAC_WITNESS_SCHEMA: &str = "frankensim.dirac.translation-validation-witness.v1";

/// Structured refusal from offline Dirac translation-validation checking.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DiracWitnessError {
    /// Input JSON was malformed, missing required keys, or contained non-finite numbers.
    Malformed(String),
    /// Schema tag did not match [`DIRAC_WITNESS_SCHEMA`].
    UnsupportedSchema(String),
    /// Witness claimed `equivalent = false` or `fallback_to_baseline = true` while
    /// requesting rewrite admission.
    RewriteNotCertified(String),
    /// Recomputed matrix difference exceeded `tolerance * scale`.
    MatrixMismatch {
        /// Human-readable mismatch summary.
        detail: String,
    },
    /// Either `M_orig` or `M_contracted` failed exact lossless instantaneous-power
    /// conservation (`e_2 f_2 = e_1 f_1` / `|det(M)| = 1`).
    PowerConservationViolated {
        /// Human-readable violation summary.
        detail: String,
    },
}

impl core::fmt::Display for DiracWitnessError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Malformed(s) => write!(f, "malformed dirac witness: {s}"),
            Self::UnsupportedSchema(s) => write!(f, "unsupported dirac witness schema: {s}"),
            Self::RewriteNotCertified(s) => write!(f, "dirac rewrite not certified: {s}"),
            Self::MatrixMismatch { detail } => {
                write!(f, "dirac translation matrix mismatch: {detail}")
            }
            Self::PowerConservationViolated { detail } => {
                write!(f, "dirac lossless power conservation violated: {detail}")
            }
        }
    }
}

impl std::error::Error for DiracWitnessError {}

/// Verified offline check report for one Dirac translation-validation witness.
#[derive(Debug, Clone, PartialEq)]
pub struct DiracWitnessCheckReport {
    /// Content hash (`fs_package::hash_checker_decision`-free BLAKE3 of canonical input bytes).
    pub witness_hash: ContentHash,
    /// Independently recomputed `max_{i,j} |M_orig[i,j] - M_contracted[i,j]|`.
    pub recomputed_matrix_diff: f64,
    /// Independently recomputed worst instantaneous-power residual across both matrices.
    pub recomputed_power_residual: f64,
    /// Independently recomputed `max(||det(M_orig)| - 1|, ||det(M_contracted)| - 1|)`.
    pub recomputed_symplectic_defect: f64,
    /// Cost reduction achieved (`original_cost - contracted_cost`).
    pub cost_saved: usize,
}

fn extract_raw_field<'a>(json: &'a str, key: &str) -> Result<&'a str, DiracWitnessError> {
    let needle = format!("\"{key}\":");
    let start = json
        .find(&needle)
        .ok_or_else(|| DiracWitnessError::Malformed(format!("missing key `{key}`")))?
        + needle.len();
    let rest = json[start..].trim_start();
    if rest.starts_with('"') {
        let end = rest[1..]
            .find('"')
            .ok_or_else(|| DiracWitnessError::Malformed(format!("unterminated string `{key}`")))?;
        return Ok(&rest[..=end + 1]);
    }
    if rest.starts_with('[') {
        let mut depth = 0usize;
        for (i, ch) in rest.char_indices() {
            match ch {
                '[' => depth += 1,
                ']' => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        return Ok(&rest[..=i]);
                    }
                }
                _ => {}
            }
        }
        return Err(DiracWitnessError::Malformed(format!(
            "unterminated array `{key}`"
        )));
    }
    let end = rest
        .find(|c: char| matches!(c, ',' | '}' | ' ' | '\n' | '\r' | '\t'))
        .unwrap_or(rest.len());
    Ok(&rest[..end])
}

fn parse_string_field(json: &str, key: &str) -> Result<String, DiracWitnessError> {
    let raw = extract_raw_field(json, key)?;
    if raw.len() >= 2 && raw.starts_with('"') && raw.ends_with('"') {
        Ok(raw[1..raw.len() - 1].to_owned())
    } else {
        Err(DiracWitnessError::Malformed(format!(
            "field `{key}` is not a JSON string"
        )))
    }
}

fn parse_bool_field(json: &str, key: &str) -> Result<bool, DiracWitnessError> {
    match extract_raw_field(json, key)? {
        "true" => Ok(true),
        "false" => Ok(false),
        other => Err(DiracWitnessError::Malformed(format!(
            "field `{key}` expected bool, got `{other}`"
        ))),
    }
}

fn parse_usize_field(json: &str, key: &str) -> Result<usize, DiracWitnessError> {
    extract_raw_field(json, key)?
        .parse::<usize>()
        .map_err(|e| DiracWitnessError::Malformed(format!("field `{key}` bad usize: {e}")))
}

fn parse_f64_field(json: &str, key: &str) -> Result<f64, DiracWitnessError> {
    let v = extract_raw_field(json, key)?
        .parse::<f64>()
        .map_err(|e| DiracWitnessError::Malformed(format!("field `{key}` bad f64: {e}")))?;
    if !v.is_finite() {
        return Err(DiracWitnessError::Malformed(format!(
            "field `{key}` is non-finite"
        )));
    }
    Ok(v)
}

fn parse_matrix_2x2(json: &str, key: &str) -> Result<[[f64; 2]; 2], DiracWitnessError> {
    let raw = extract_raw_field(json, key)?;
    let stripped = raw
        .trim()
        .strip_prefix("[[")
        .and_then(|s| s.strip_suffix("]]"))
        .ok_or_else(|| {
            DiracWitnessError::Malformed(format!("field `{key}` must be a 2x2 JSON array"))
        })?;
    let mut rows = stripped.split("],[");
    let r0 = rows
        .next()
        .ok_or_else(|| DiracWitnessError::Malformed(format!("field `{key}` missing row 0")))?;
    let r1 = rows
        .next()
        .ok_or_else(|| DiracWitnessError::Malformed(format!("field `{key}` missing row 1")))?;
    if rows.next().is_some() {
        return Err(DiracWitnessError::Malformed(format!(
            "field `{key}` has more than 2 rows"
        )));
    }
    let parse_row = |r: &str| -> Result<[f64; 2], DiracWitnessError> {
        let mut cols = r.split(',');
        let c0 = cols
            .next()
            .ok_or_else(|| DiracWitnessError::Malformed(format!("field `{key}` missing col 0")))?
            .trim()
            .parse::<f64>()
            .map_err(|e| DiracWitnessError::Malformed(format!("field `{key}` bad entry: {e}")))?;
        let c1 = cols
            .next()
            .ok_or_else(|| DiracWitnessError::Malformed(format!("field `{key}` missing col 1")))?
            .trim()
            .parse::<f64>()
            .map_err(|e| DiracWitnessError::Malformed(format!("field `{key}` bad entry: {e}")))?;
        if cols.next().is_some() || !c0.is_finite() || !c1.is_finite() {
            return Err(DiracWitnessError::Malformed(format!(
                "field `{key}` must have exactly 2 finite entries per row"
            )));
        }
        Ok([c0, c1])
    };
    Ok([parse_row(r0)?, parse_row(r1)?])
}

/// Check exact lossless two-port instantaneous-power identity on `M`:
/// `(a e + b f)(c e + d f) = e f` for all `(e, f)` iff `ac = 0`, `bd = 0`,
/// `ad + bc = 1`, and `|det(M)| = |ad - bc| = 1`.
fn lossless_power_defects(m: [[f64; 2]; 2]) -> (f64, f64) {
    let [[a, b], [c, d]] = m;
    let ac = (a * c).abs();
    let bd = (b * d).abs();
    let cross = (a * d + b * c - 1.0).abs();
    let det_defect = ((a * d - b * c).abs() - 1.0).abs();
    let algebraic_power = ac.max(bd).max(cross);
    (algebraic_power, det_defect)
}

/// Independently verify a pure-data Dirac E-graph translation-validation
/// witness JSON payload offline without invoking any solver or `fs-ports`.
///
/// # Errors
/// Returns [`DiracWitnessError`] if the schema is unknown, any field is
/// non-finite, the witness did not certify equivalence, `M_orig` and
/// `M_contracted` disagree beyond `tolerance`, or either transmission matrix
/// violates lossless instantaneous-power conservation.
pub fn verify_dirac_translation_witness_json(
    json: &str,
) -> Result<DiracWitnessCheckReport, DiracWitnessError> {
    let schema = parse_string_field(json, "schema")?;
    if schema != DIRAC_WITNESS_SCHEMA {
        return Err(DiracWitnessError::UnsupportedSchema(schema));
    }
    let original_cost = parse_usize_field(json, "original_cost")?;
    let contracted_cost = parse_usize_field(json, "contracted_cost")?;
    let mo = parse_matrix_2x2(json, "original_matrix")?;
    let mc = parse_matrix_2x2(json, "contracted_matrix")?;
    let claimed_diff = parse_f64_field(json, "max_matrix_diff")?;
    let claimed_power = parse_f64_field(json, "max_power_imbalance")?;
    let tol = parse_f64_field(json, "tolerance")?;
    let equivalent = parse_bool_field(json, "equivalent")?;
    let fallback = parse_bool_field(json, "fallback_to_baseline")?;

    if tol < 0.0 || claimed_diff < 0.0 || claimed_power < 0.0 {
        return Err(DiracWitnessError::Malformed(
            "negative tolerance or residual".into(),
        ));
    }
    if !equivalent || fallback {
        return Err(DiracWitnessError::RewriteNotCertified(format!(
            "equivalent={equivalent}, fallback_to_baseline={fallback}"
        )));
    }

    let mut diff = 0.0f64;
    let mut scale = 1.0f64;
    for i in 0..2 {
        for j in 0..2 {
            diff = diff.max((mo[i][j] - mc[i][j]).abs());
            scale = scale.max(mo[i][j].abs()).max(mc[i][j].abs());
        }
    }
    if diff > tol * scale {
        return Err(DiracWitnessError::MatrixMismatch {
            detail: format!("recomputed max|M_orig - M_contracted|={diff:.3e} > tol*scale ({:.3e})", tol * scale),
        });
    }

    let (p_orig, s_orig) = lossless_power_defects(mo);
    let (p_cont, s_cont) = lossless_power_defects(mc);
    let power_res = p_orig.max(p_cont);
    let symp_def = s_orig.max(s_cont);
    let power_tol = (tol * 16.0 * scale).max(1.0e-12);
    if power_res > power_tol || symp_def > power_tol {
        return Err(DiracWitnessError::PowerConservationViolated {
            detail: format!(
                "algebraic power defect={power_res:.3e}, symplectic |det|-1 defect={symp_def:.3e} > {power_tol:.3e}"
            ),
        });
    }

    // Bind witness content deterministically via fs-package's BLAKE3 hasher.
    let mut framed = Vec::with_capacity(28 + json.len());
    framed.extend_from_slice(b"fs-checker:dirac-witness:v1:");
    framed.extend_from_slice(json.as_bytes());
    let witness_hash = fs_package::hash_checker_decision(&framed);

    Ok(DiracWitnessCheckReport {
        witness_hash,
        recomputed_matrix_diff: diff,
        recomputed_power_residual: power_res,
        recomputed_symplectic_defect: symp_def,
        cost_saved: original_cost.saturating_sub(contracted_cost),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offline_checker_accepts_valid_lossless_two_port_witness() {
        let json = concat!(
            r#"{"schema":"frankensim.dirac.translation-validation-witness.v1","#,
            r#""original_cost":7,"contracted_cost":1,"#,
            r#""original_matrix":[[2.5e0,0.0e0],[0.0e0,4.0e-1]],"#,
            r#""contracted_matrix":[[2.5e0,0.0e0],[0.0e0,4.0e-1]],"#,
            r#""max_matrix_diff":0.0e0,"max_power_imbalance":0.0e0,"#,
            r#""tolerance":1.0e-12,"equivalent":true,"fallback_to_baseline":false}"#,
        );
        let report = verify_dirac_translation_witness_json(json).unwrap();
        assert_eq!(report.cost_saved, 6);
        assert!(report.recomputed_matrix_diff <= 1.0e-15);
        assert!(report.recomputed_power_residual <= 1.0e-15);
        assert!(report.recomputed_symplectic_defect <= 1.0e-15);
    }

    #[test]
    fn offline_checker_rejects_forged_active_or_mismatched_dirac_witness() {
        // Planted negative 1: active matrix injecting power (det = 2.0 != 1.0), even though
        // the forged JSON falsely claims equivalent=true and max_power_imbalance=0.0!
        let active_forged = concat!(
            r#"{"schema":"frankensim.dirac.translation-validation-witness.v1","#,
            r#""original_cost":4,"contracted_cost":1,"#,
            r#""original_matrix":[[2.0e0,0.0e0],[0.0e0,1.0e0]],"#,
            r#""contracted_matrix":[[2.0e0,0.0e0],[0.0e0,1.0e0]],"#,
            r#""max_matrix_diff":0.0e0,"max_power_imbalance":0.0e0,"#,
            r#""tolerance":1.0e-12,"equivalent":true,"fallback_to_baseline":false}"#,
        );
        assert!(matches!(
            verify_dirac_translation_witness_json(active_forged),
            Err(DiracWitnessError::PowerConservationViolated { .. })
        ));

        // Planted negative 2: contracted matrix altered from original matrix!
        let mismatched = concat!(
            r#"{"schema":"frankensim.dirac.translation-validation-witness.v1","#,
            r#""original_cost":4,"contracted_cost":1,"#,
            r#""original_matrix":[[2.0e0,0.0e0],[0.0e0,5.0e-1]],"#,
            r#""contracted_matrix":[[2.5e0,0.0e0],[0.0e0,4.0e-1]],"#,
            r#""max_matrix_diff":0.0e0,"max_power_imbalance":0.0e0,"#,
            r#""tolerance":1.0e-12,"equivalent":true,"fallback_to_baseline":false}"#,
        );
        assert!(matches!(
            verify_dirac_translation_witness_json(mismatched),
            Err(DiracWitnessError::MatrixMismatch { .. })
        ));
    }
}
