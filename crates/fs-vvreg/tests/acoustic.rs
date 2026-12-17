//! Conformance battery for the acoustic corpus catalog (music bead
//! `frankensim-music-v8-root-3ez8g.1.1`): structural invariants, licensing
//! completeness, and manifest coherence — the tracked TSV is a projection
//! of the code catalog and must byte-equal its rendering, so neither can
//! drift from the other.

use fs_qty::Dims;
use fs_vvreg::acoustic::{
    ACOUSTIC_MANIFEST_LOCATOR, AcousticAcceptance, AcousticFamily, AcousticLevel, LENGTH_DIMS,
    acoustic_absences, acoustic_cases, render_acoustic_manifest,
};
use fs_vvreg::instrument_data::{
    ArtifactRef, INSTRUMENT_DATA_LEDGER_LOCATOR, parse_instrument_data_ledger,
};
use std::collections::BTreeSet;

fn repo_root() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(std::path::Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

#[test]
fn catalog_ids_are_unique_and_prefixed() {
    let mut seen = BTreeSet::new();
    for case in acoustic_cases() {
        assert!(
            case.id.starts_with("acoustic-"),
            "case id {} must carry the acoustic- prefix",
            case.id
        );
        assert!(seen.insert(case.id), "duplicate case id {}", case.id);
    }
    for absence in acoustic_absences() {
        assert!(
            absence.id.starts_with("acoustic-"),
            "absence id {} must carry the acoustic- prefix",
            absence.id
        );
        assert!(seen.insert(absence.id), "duplicate id {}", absence.id);
    }
    assert_eq!(
        seen.len(),
        acoustic_cases().len() + acoustic_absences().len()
    );
}

#[test]
fn every_case_is_structurally_complete() {
    for case in acoustic_cases() {
        assert!(
            case.reference_value_si.is_finite() && case.reference_value_si > 0.0,
            "{}: reference must be finite and positive",
            case.id
        );
        for field in [
            case.title,
            case.metric,
            case.formula,
            case.source,
            case.license,
            case.retention,
            case.no_claim_reason,
        ] {
            assert!(!field.trim().is_empty(), "{}: empty field", case.id);
            assert!(
                !field.contains('\t') && !field.contains('\n'),
                "{}: manifest fields must be single-line, tab-free",
                case.id
            );
        }
        match case.acceptance {
            AcousticAcceptance::CentsEnvelope { outer, inner } => {
                assert!(
                    outer > inner && inner > 0.0,
                    "{}: cents envelope must nest (outer > inner > 0)",
                    case.id
                );
            }
            AcousticAcceptance::Relative { rtol } => {
                assert!(
                    rtol > 0.0 && rtol < 1.0,
                    "{}: rtol must be in (0, 1)",
                    case.id
                );
            }
            AcousticAcceptance::AbsoluteTolerance { atol } => {
                assert!(
                    atol.is_finite() && atol > 0.0,
                    "{}: atol must be finite and positive",
                    case.id
                );
            }
            AcousticAcceptance::ClassBand { lo_hz, hi_hz } => {
                assert!(
                    lo_hz.is_finite() && hi_hz.is_finite() && hi_hz > lo_hz,
                    "{}: class band must be finite and ordered (lo < hi)",
                    case.id
                );
                assert!(
                    case.reference_value_si >= lo_hz && case.reference_value_si <= hi_hz,
                    "{}: reference value must land inside its own class band",
                    case.id
                );
            }
        }
        for context in case.context {
            assert!(
                context.lo.is_finite() && context.hi >= context.lo,
                "{}: context {} must be a finite ordered range",
                case.id,
                context.name
            );
        }
        // Licensing law: published-experiment rows must state their license
        // decision and retention explicitly; analytic rows must say why no
        // transcription trust is needed.
        match case.level {
            AcousticLevel::PublishedExperiment | AcousticLevel::PublishedModelData => {
                assert!(
                    case.license.contains("CC-BY")
                        || case.license.contains("two-source")
                        || case.license.contains("government"),
                    "{}: published-experiment rows need a named license basis",
                    case.id
                );
            }
            AcousticLevel::AnalyticDefinition => {
                assert!(
                    case.license.contains("analytic")
                        || case.license.contains("factual")
                        || case.license.contains("government"),
                    "{}: analytic rows state why transcription trust is not needed",
                    case.id
                );
            }
        }
    }
}

#[test]
fn absences_carry_their_hunt_rationale() {
    for absence in acoustic_absences() {
        for field in [absence.title, absence.what, absence.why, absence.unblocks] {
            assert!(!field.trim().is_empty(), "{}: empty field", absence.id);
            assert!(
                !field.contains('\t') && !field.contains('\n'),
                "{}: fields must be single-line, tab-free",
                absence.id
            );
        }
    }
    // The openwind refusal is a deliberate decision, not a gap; it must
    // exist and say so (the licensing DONE-WHEN of bead 3ez8g.1.1).
    let refusal = acoustic_absences()
        .iter()
        .find(|absence| absence.id == "acoustic-refused-openwind-curves")
        .expect("the openwind retention refusal must stay recorded");
    assert!(refusal.why.contains("GPLv3"));
}

const TL5_SOURCE: &str = "gazengel-2025-tenor-sax-quasistatic-lip-surface";

fn machine_event(test: &str, start: std::time::Instant, sources: &[&str], rows: usize, error: f64) {
    let manifest = std::fs::read(repo_root().join(ACOUSTIC_MANIFEST_LOCATOR)).unwrap();
    println!(
        r#"IRPDATA {{"bead":"frankensim-irp-v5-instrument-realism-pexfp.216","test":"{test}","source_ids":{sources:?},"artifacts":[{{"path":"{ACOUSTIC_MANIFEST_LOCATOR}","blake3":"{}"}}],"rows_checked":{rows},"refusals_exercised":0,"ladder":[],"tolerance":{},"observed":{error},"verdict":"pass","elapsed_ms":{}}}"#,
        fs_blake3::hash_bytes(&manifest).to_hex(),
        f64::EPSILON,
        start.elapsed().as_millis()
    );
}

#[test]
fn machine_player_rows_name_apparatus_and_specimen() {
    let start = std::time::Instant::now();
    let mut count = 0;
    for case in acoustic_cases() {
        if case.family != AcousticFamily::MachinePlayer {
            continue;
        }
        assert_eq!(case.level, AcousticLevel::PublishedExperiment);
        assert!(!case.context.is_empty());
        let Some(cut) = case.id.strip_prefix("acoustic-tl5-") else {
            panic!("add specimen checks for {}", case.id);
        };
        assert!(case.title.contains("Tenor saxophone Vandoren TL5"));
        let reed = cut.replace('-', " ");
        assert!(case.title.to_lowercase().contains(&reed));
        assert_eq!(case.metric, "equivalent-reed-area");
        assert_eq!(case.metric_dims, Dims([2, 0, 0, 0, 0, 0]));
        let x = case
            .context
            .iter()
            .find(|c| c.name == "lip-position-x")
            .unwrap();
        assert_eq!(x.dims, LENGTH_DIMS);
        assert!((x.lo - 0.0035).abs() < f64::EPSILON && (x.hi - 0.0035).abs() < f64::EPSILON);
        assert_eq!(case.status, "reference-only");
        count += 1;
    }
    assert_eq!(count, 4);
    machine_event(
        "machine_player_rows_name_apparatus_and_specimen",
        start,
        &[TL5_SOURCE],
        count,
        0.0,
    );
}

#[test]
fn machine_player_rows_or_absences_cover_every_q1_family() {
    let start = std::time::Instant::now();
    let raw = std::fs::read_to_string(repo_root().join(INSTRUMENT_DATA_LEDGER_LOCATOR)).unwrap();
    let ledger = parse_instrument_data_ledger(&raw).unwrap();
    let mut sources = Vec::new();
    // The TL5 area rows do not give a register threshold. Every current
    // gate still needs a spread for its own observable and apparatus.
    for gate in [
        "M-CL-QP1", "M-SX-QP1", "M-DR-QP1", "M-BR-QP1", "M-HN-QP1", "M-TU-QP1", "X-Bw0",
        "M-VN-QP1", "X-Rc1", "M-FL-QP1", "M-VO-QP1", "M-DK-QP1", "M-TW-QP1", "M-PP-QP1",
    ] {
        let gap = acoustic_absences()
            .iter()
            .find(|a| a.unblocks == gate)
            .unwrap_or_else(|| panic!("missing measurement or gap for {gate}"));
        let refs = ledger.for_artifact(&ArtifactRef::VvregAbsence(gap.id.to_owned()));
        assert!(!refs.is_empty(), "{} has no source", gap.id);
        sources.extend(refs.iter().map(|r| r.source_id.as_str()));
    }
    machine_event(
        "machine_player_rows_or_absences_cover_every_q1_family",
        start,
        &sources,
        14,
        0.0,
    );
}

#[test]
fn machine_player_acceptance_is_the_measurement_spread() {
    let start = std::time::Instant::now();
    let mut error = 0.0_f64;
    // G0: the paper reports cm² and percent, the registry stores m² and fractions.
    for (reed, area_cm2, percent) in [
        ("classic-cane", 3.37, 1.5),
        ("jazz-cane", 3.08, 1.0),
        ("classic-synthetic", 2.90, 3.0),
        ("american-synthetic", 2.94, 1.4),
    ] {
        let id = format!("acoustic-tl5-{reed}");
        let row = acoustic_cases().iter().find(|c| c.id == id).unwrap();
        let AcousticAcceptance::Relative { rtol } = row.acceptance else {
            panic!("{id} requires a relative spread");
        };
        error = error.max((row.reference_value_si - area_cm2 / 10_000.0).abs());
        error = error.max((rtol - percent / 100.0).abs());
        assert!(error < f64::EPSILON, "{id}");
    }
    machine_event(
        "machine_player_acceptance_is_the_measurement_spread",
        start,
        &[TL5_SOURCE],
        4,
        error,
    );
}

#[test]
fn free_free_bar_ratios_are_rederivable() {
    // Self-verified pin: recompute the cosh*cos = 1 roots by bisection and
    // confirm the catalog ratios — the analytic rows never rest on
    // transcription trust (music-plan doctrine: boundary conditions do not
    // travel with function names, so the characteristic equation itself is
    // the authority).
    fn root(lo: f64, hi: f64) -> f64 {
        let f = |x: f64| x.cosh() * x.cos() - 1.0;
        let (mut lo, mut hi) = (lo, hi);
        assert!(f(lo) * f(hi) < 0.0, "root must be bracketed");
        for _ in 0..200 {
            let mid = 0.5 * (lo + hi);
            if f(lo) * f(mid) <= 0.0 {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        0.5 * (lo + hi)
    }
    let beta1 = root(4.6, 4.8);
    let beta2 = root(7.8, 7.9);
    let beta3 = root(10.9, 11.1);
    let f2f1 = (beta2 / beta1).powi(2);
    let f3f1 = (beta3 / beta1).powi(2);
    let cases = acoustic_cases();
    let cat_f2f1 = cases
        .iter()
        .find(|case| case.id == "acoustic-bar-free-free-f2f1")
        .expect("f2f1 row");
    let cat_f3f1 = cases
        .iter()
        .find(|case| case.id == "acoustic-bar-free-free-f3f1")
        .expect("f3f1 row");
    assert!(
        (f2f1 - cat_f2f1.reference_value_si).abs() < 1.0e-9,
        "f2/f1 rederived {f2f1} vs catalog {}",
        cat_f2f1.reference_value_si
    );
    assert!(
        (f3f1 - cat_f3f1.reference_value_si).abs() < 1.0e-9,
        "f3/f1 rederived {f3f1} vs catalog {}",
        cat_f3f1.reference_value_si
    );
    // Falsifier direction: the PINNED tensioned-string family would give
    // f2/f1 = 4 exactly; the free-free ratio must be far from it, so the
    // gate provably discriminates boundary conditions.
    assert!((cat_f2f1.reference_value_si - 4.0).abs() > 1.0);
}

#[test]
fn tracked_manifest_matches_the_catalog_rendering() {
    let rendered = render_acoustic_manifest();
    let path = repo_root().join(ACOUSTIC_MANIFEST_LOCATOR);
    let tracked = std::fs::read_to_string(&path).unwrap_or_else(|error| {
        panic!(
            "{ACOUSTIC_MANIFEST_LOCATOR} unreadable ({error}); if this is the first run, \
             write the rendering below to that path:\n{rendered}"
        )
    });
    assert_eq!(
        tracked, rendered,
        "tracked acoustic manifest differs from the catalog rendering; regenerate the TSV \
         from render_acoustic_manifest() in the same commit as the catalog change"
    );
    // Sanity on the projection itself: every id appears exactly once.
    for case in acoustic_cases() {
        assert_eq!(
            tracked.matches(case.id).count(),
            1,
            "{} must appear exactly once in the manifest",
            case.id
        );
    }
}
