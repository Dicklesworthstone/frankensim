//! Level-B cross-code convection references (bead `frankensim-rc-root-q61wp.34`).
//!
//! Each case compares a Nusselt correlation card in `fs-convection` against an
//! independent in-repo 3-D D3Q19 LBM flow + finite-volume energy refinement
//! ladder (`fs-lbm::conjugate`). Agreement is cross-code parity (Level B),
//! capped at `Estimated` physical authority — never L4 experimental validation.
//! The retained TSV manifest is parsed fail-closed so the measured discrepancy
//! band cannot drift silently from the executed refinement ladder.

use std::fmt;

/// Retained tab-separated manifest backing the Level-B convection cross-code ladder.
pub(crate) const CONVECTION_LEVEL_B_MANIFEST: &[u8] =
    include_bytes!("../../../data/vv-corpus/convection-level-b/shah-london-lbm-fv-ladder-v1.tsv");

/// Repository-relative locator of the retained Level-B convection manifest.
pub const CONVECTION_LEVEL_B_MANIFEST_LOCATOR: &str =
    "data/vv-corpus/convection-level-b/shah-london-lbm-fv-ladder-v1.tsv";

/// One registered Level-B convection cross-code case definition.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConvectionLevelBCase {
    /// Stable corpus dataset id.
    pub id: &'static str,
    /// Human-readable title.
    pub title: &'static str,
    /// Stable `fs-convection` correlation card name compared by this ladder.
    pub card_name: &'static str,
    /// Reproducible source test in `fs-lbm`.
    pub source_test: &'static str,
    /// Prandtl number of the comparison slice.
    pub prandtl: f64,
    /// Duct minor/major aspect ratio.
    pub aspect_ratio: f64,
    /// Inclusive lower Graetz number exercised on the ladder.
    pub gz_lo: f64,
    /// Inclusive upper Graetz number exercised on the ladder.
    pub gz_hi: f64,
    /// Finest-rung LBM+FV channel-average Nusselt number.
    pub finest_nu_lbm_fv: f64,
    /// Finest-rung `fs-convection` card Nusselt number.
    pub finest_nu_card: f64,
    /// Signed relative discrepancy `(nu_lbm_fv - nu_card) / nu_card` on the finest rung.
    pub finest_discrepancy_rel: f64,
    /// Conservative measured relative discrepancy band covering all 3 rungs and
    /// grid-extrapolated finite-Pe residual; consumed by `fs-convection` and
    /// Journey A's model-form QoI budget.
    pub measured_discrepancy_band_rel: f64,
    /// Informational grid-convergence order indicator across the 3-rung ladder.
    pub observed_order: f64,
    /// Explicit no-claim boundary.
    pub no_claim_reason: &'static str,
}

static CONVECTION_LEVEL_B_CASES: [ConvectionLevelBCase; 1] = [ConvectionLevelBCase {
    id: "convection-b-shah-london-lbm-fv-v1",
    title: "Developing rectangular duct (a=0.5, Pr=0.72): 3-rung D3Q19 LBM+FV ladder vs Shah-London Table 52 card",
    card_name: "convection.rectangular-duct-laminar-cwt-developing-pr072",
    source_test: "crates/fs-lbm/tests/conjugate.rs::g2_developing_duct_three_rung_ladder_vs_shah_london",
    prandtl: 0.72,
    aspect_ratio: 0.5,
    gz_lo: 13.8472,
    gz_hi: 14.1816,
    finest_nu_lbm_fv: 4.589_940,
    finest_nu_card: 4.446_716,
    finest_discrepancy_rel: 0.032_209,
    measured_discrepancy_band_rel: 0.05,
    observed_order: 3.113,
    no_claim_reason: "in-repo Level-B cross-code parity between D3Q19 LBM+FV and the Shah-London Table 52 card at Gz~14; not L4 experimental validation and does not validate the lower-Gz bridge (Gz<10) or turbulent/fin-array effects",
}];

/// Complete, stable Level-B convection cross-code case catalog.
#[must_use]
pub fn convection_level_b_cases() -> &'static [ConvectionLevelBCase] {
    &CONVECTION_LEVEL_B_CASES
}

/// Look up a Level-B convection cross-code case by dataset id.
#[must_use]
pub fn convection_level_b_case(id: &str) -> Option<&'static ConvectionLevelBCase> {
    CONVECTION_LEVEL_B_CASES.iter().find(|case| case.id == id)
}

/// One executed refinement rung from the retained Level-B convection manifest.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConvectionLevelBRung {
    /// 1-based rung index.
    pub rung: usize,
    /// Minor-axis lattice resolution `b` (`ny = b`, `nz = 2*b`).
    pub b: usize,
    /// Streamwise lattice cell count.
    pub nx: usize,
    /// Minor cross-section lattice cell count.
    pub ny: usize,
    /// Major cross-section lattice cell count.
    pub nz: usize,
    /// LBM steady-state time steps executed.
    pub steps: usize,
    /// BGK relaxation time `tau`.
    pub tau: f64,
    /// Realized hydraulic-diameter Reynolds number.
    pub re: f64,
    /// Realized Graetz number `Re * Pr * D_h / L`.
    pub gz: f64,
    /// Channel-average Nusselt number from D3Q19 LBM flow + FV energy solve.
    pub nu_lbm_fv: f64,
    /// Channel-average Nusselt number from `fs-convection` Table 52 card.
    pub nu_card: f64,
    /// Recorded signed relative discrepancy `(nu_lbm_fv - nu_card) / nu_card`.
    pub discrepancy_rel: f64,
}

/// Fail-closed manifest verification errors for Level-B convection references.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConvectionLevelBError {
    /// Manifest bytes were not valid UTF-8.
    InvalidUtf8,
    /// Expected TSV header was missing or altered.
    MissingHeader,
    /// One manifest row had the wrong column count or unparseable value.
    MalformedRow {
        /// 1-based line number in the manifest.
        line: usize,
        /// Human-readable parse failure detail.
        detail: String,
    },
    /// The ladder violated refinement-rung ordering, consistency, or band invariants.
    InvariantViolation {
        /// Human-readable invariant failure detail.
        detail: String,
    },
}

impl fmt::Display for ConvectionLevelBError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidUtf8 => write!(f, "convection Level-B manifest is not valid UTF-8"),
            Self::MissingHeader => write!(f, "convection Level-B manifest header is missing"),
            Self::MalformedRow { line, detail } => {
                write!(f, "convection Level-B manifest line {line}: {detail}")
            }
            Self::InvariantViolation { detail } => {
                write!(f, "convection Level-B manifest invariant failed: {detail}")
            }
        }
    }
}

impl std::error::Error for ConvectionLevelBError {}

fn parse_usize(field: &str, name: &str, line: usize) -> Result<usize, ConvectionLevelBError> {
    field
        .parse::<usize>()
        .map_err(|_| ConvectionLevelBError::MalformedRow {
            line,
            detail: format!("invalid usize `{name}`: {field:?}"),
        })
}

fn parse_f64(field: &str, name: &str, line: usize) -> Result<f64, ConvectionLevelBError> {
    let value = field
        .parse::<f64>()
        .map_err(|_| ConvectionLevelBError::MalformedRow {
            line,
            detail: format!("invalid f64 `{name}`: {field:?}"),
        })?;
    if !value.is_finite() {
        return Err(ConvectionLevelBError::MalformedRow {
            line,
            detail: format!("non-finite `{name}`: {field:?}"),
        });
    }
    Ok(value)
}

/// Parse and verify a Level-B convection refinement-ladder TSV manifest.
pub fn parse_convection_level_b_manifest(
    bytes: &[u8],
) -> Result<Vec<ConvectionLevelBRung>, ConvectionLevelBError> {
    let text = std::str::from_utf8(bytes).map_err(|_| ConvectionLevelBError::InvalidUtf8)?;
    let mut header_seen = false;
    let mut rungs = Vec::new();
    for (idx, raw) in text.lines().enumerate() {
        let line_no = idx + 1;
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if !header_seen {
            if line != "rung\tb\tnx\tny\tnz\tsteps\ttau\tre\tgz\tnu_lbm_fv\tnu_card\tdiscrepancy_rel"
            {
                return Err(ConvectionLevelBError::MissingHeader);
            }
            header_seen = true;
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() != 12 {
            return Err(ConvectionLevelBError::MalformedRow {
                line: line_no,
                detail: format!("expected 12 tab-separated columns, found {}", cols.len()),
            });
        }
        let rung = ConvectionLevelBRung {
            rung: parse_usize(cols[0], "rung", line_no)?,
            b: parse_usize(cols[1], "b", line_no)?,
            nx: parse_usize(cols[2], "nx", line_no)?,
            ny: parse_usize(cols[3], "ny", line_no)?,
            nz: parse_usize(cols[4], "nz", line_no)?,
            steps: parse_usize(cols[5], "steps", line_no)?,
            tau: parse_f64(cols[6], "tau", line_no)?,
            re: parse_f64(cols[7], "re", line_no)?,
            gz: parse_f64(cols[8], "gz", line_no)?,
            nu_lbm_fv: parse_f64(cols[9], "nu_lbm_fv", line_no)?,
            nu_card: parse_f64(cols[10], "nu_card", line_no)?,
            discrepancy_rel: parse_f64(cols[11], "discrepancy_rel", line_no)?,
        };
        if rung.b == 0 || rung.ny != rung.b || rung.nz != 2 * rung.b || rung.nx != 2 * rung.b {
            return Err(ConvectionLevelBError::InvariantViolation {
                detail: format!(
                    "rung {} lattice [{}x{}x{}] violates aspect-0.5 L/Dh=1.5 geometry for b={}",
                    rung.rung, rung.nx, rung.ny, rung.nz, rung.b
                ),
            });
        }
        if rung.re <= 0.0 || rung.gz < 10.0 || rung.nu_lbm_fv <= 0.0 || rung.nu_card <= 0.0 {
            return Err(ConvectionLevelBError::InvariantViolation {
                detail: format!(
                    "rung {} physics values must be positive and inside Table 52 (Gz >= 10)",
                    rung.rung
                ),
            });
        }
        let recomputed = (rung.nu_lbm_fv - rung.nu_card) / rung.nu_card;
        if (recomputed - rung.discrepancy_rel).abs() > 2.0e-6 {
            return Err(ConvectionLevelBError::InvariantViolation {
                detail: format!(
                    "rung {} discrepancy_rel {:+.6} disagrees with recomputed {:+.6}",
                    rung.rung, rung.discrepancy_rel, recomputed
                ),
            });
        }
        rungs.push(rung);
    }
    if !header_seen {
        return Err(ConvectionLevelBError::MissingHeader);
    }
    if rungs.len() < 3 {
        return Err(ConvectionLevelBError::InvariantViolation {
            detail: format!("expected >= 3 refinement rungs, found {}", rungs.len()),
        });
    }
    for pair in rungs.windows(2) {
        if pair[1].b <= pair[0].b || pair[1].rung != pair[0].rung + 1 {
            return Err(ConvectionLevelBError::InvariantViolation {
                detail: format!(
                    "rungs must strictly refine in order: b={} then b={}",
                    pair[0].b, pair[1].b
                ),
            });
        }
    }
    Ok(rungs)
}

/// Parse and verify the committed Level-B convection manifest against the typed catalog.
pub fn verified_convection_level_b_rungs() -> Result<Vec<ConvectionLevelBRung>, ConvectionLevelBError>
{
    let rungs = parse_convection_level_b_manifest(CONVECTION_LEVEL_B_MANIFEST)?;
    let case = &CONVECTION_LEVEL_B_CASES[0];
    let finest = rungs.last().expect("at least 3 rungs verified");
    if (finest.nu_lbm_fv - case.finest_nu_lbm_fv).abs() > 1e-12
        || (finest.nu_card - case.finest_nu_card).abs() > 1e-12
        || (finest.discrepancy_rel - case.finest_discrepancy_rel).abs() > 1e-12
    {
        return Err(ConvectionLevelBError::InvariantViolation {
            detail: "committed manifest finest rung does not match typed catalog constants".into(),
        });
    }
    for rung in &rungs {
        if rung.discrepancy_rel.abs() > case.measured_discrepancy_band_rel {
            return Err(ConvectionLevelBError::InvariantViolation {
                detail: format!(
                    "rung {} discrepancy {:+.6} exceeds declared measured band {:.6}",
                    rung.rung, rung.discrepancy_rel, case.measured_discrepancy_band_rel
                ),
            });
        }
    }
    Ok(rungs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn committed_convection_level_b_manifest_verifies_fail_closed() {
        let rungs = verified_convection_level_b_rungs().expect("committed manifest verifies");
        assert_eq!(rungs.len(), 3);
        let case = convection_level_b_case("convection-b-shah-london-lbm-fv-v1").unwrap();
        assert_eq!(rungs[0].b, 8);
        assert_eq!(rungs[1].b, 12);
        assert_eq!(rungs[2].b, 16);
        let delta01 = (rungs[1].nu_lbm_fv - rungs[0].nu_lbm_fv).abs();
        let delta12 = (rungs[2].nu_lbm_fv - rungs[1].nu_lbm_fv).abs();
        assert!(delta12 < delta01, "ladder differences must shrink under refinement");
        assert!(case.finest_discrepancy_rel.abs() < case.measured_discrepancy_band_rel);
    }

    #[test]
    fn tampered_discrepancy_row_is_refused() {
        let raw = std::str::from_utf8(CONVECTION_LEVEL_B_MANIFEST).unwrap();
        let tampered = raw.replace("+0.032209", "+0.000100");
        assert!(matches!(
            parse_convection_level_b_manifest(tampered.as_bytes()),
            Err(ConvectionLevelBError::InvariantViolation { .. })
        ));
    }
}
