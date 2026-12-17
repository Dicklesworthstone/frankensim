//! Acoustic/music validation-corpus rows (music bead
//! `frankensim-music-v8-root-3ez8g.1.1`, program root
//! `frankensim-music-v8-root-3ez8g`).
//!
//! The music program's claims registry (`instrument-claims.json`) may cite
//! corpora only through rows registered HERE, under the same discipline as
//! the thermal Level-A/B/C catalogs: licensing resolved BEFORE ingestion,
//! two-source verification for transcribed values, provenance named per row,
//! and absence recorded as a named hunt rather than silence. Every
//! value-bearing row stays reference-only until a consuming kernel binds it
//! in a test — registration is not validation, and no corpus query
//! manufactures a physical claim.
//!
//! Licensing decisions recorded here (the bead's fourth DONE-WHEN):
//!
//! - **Ernoult et al. 2021** (Acta Acustica 5:47): the paper is CC-BY-4.0
//!   and its Table 1 geometry is retained verbatim. The measured impedance
//!   CURVES are published through openwind under GPLv3 and are NOT retained
//!   in this MIT+rider repository (see [`acoustic_absences`] row
//!   `acoustic-refused-openwind-curves`). The five scalar first-peak
//!   frequencies are retained as facts with dual citation; the three
//!   measurement sessions agree within ~3 Hz, and the paper states ±2-cent
//!   peak accuracy.
//! - **Olson & Hazell 1977** values are transcribed from TWO independent
//!   secondary sources (Srivastava/Datta/Sheikh 2004 Table 4;
//!   Thinh/Binh/Tu 2013 Table 1) per the two-source transcription law; the
//!   committed `fs-plate` literature test is the retained transcription.
//! - **Carcagno et al. 2018** (JASA 144(6):3533) is CC-BY; the tabulated
//!   BR-rosewood F/Q values were pdftotext-verified in-session and the
//!   committed `fs-modalid` benchmark test is the retained transcription.
//!   Mobility MAGNITUDES are figures-only across the CC-BY literature and
//!   are refused (never digitized from figures).
//! - **Analytic rows** (free-free bar ratios, Leissa's clamped-square
//!   eigenvalue) are formula-documented definitions; the bar ratios are
//!   re-derivable in-fixture from the cosh·cos = 1 characteristic equation
//!   and need no transcription trust at all.

use fs_qty::Dims;

/// Tracked tab-separated manifest backing every acoustic corpus row. The
/// conformance test renders the expected bytes FROM [`acoustic_cases`] and
/// [`acoustic_absences`] and byte-compares, so the tracked file cannot
/// drift from the code catalog.
pub const ACOUSTIC_MANIFEST_LOCATOR: &str = "data/vv-corpus/acoustic/acoustic-v1.tsv";

/// Coherent-SI dimensions of frequency (s^-1).
pub const FREQUENCY_DIMS: Dims = Dims([0, 0, -1, 0, 0, 0]);
/// Coherent-SI dimensions of length.
pub const LENGTH_DIMS: Dims = Dims([1, 0, 0, 0, 0, 0]);

/// Coverage family for acoustic rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum AcousticFamily {
    /// Wind-instrument fingering ladder (measured first impedance peaks).
    FingeringLadder,
    /// Plate/panel modal references (analytic and literature).
    PlateReference,
    /// Coupled guitar-body modal parameters.
    GuitarBody,
    /// Analytic bar/beam definitions.
    BarAnalytic,
    /// Vocal-tract transfer-function references (published tube-chart models).
    VowelTract,
    /// Porous-absorber normal-incidence absorption references.
    PorousAbsorber,
    /// Measurements on an instrument or exciter driven by a controlled apparatus.
    MachinePlayer,
}

impl AcousticFamily {
    /// Stable manifest spelling.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::FingeringLadder => "fingering-ladder",
            Self::PlateReference => "plate-reference",
            Self::GuitarBody => "guitar-body",
            Self::BarAnalytic => "bar-analytic",
            Self::VowelTract => "vowel-tract",
            Self::PorousAbsorber => "porous-absorber",
            Self::MachinePlayer => "machine-player",
        }
    }
}

/// Evidence level of the row's reference value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum AcousticLevel {
    /// Analytic/textbook definition (Level-A analog): re-derivable, no
    /// transcription trust required beyond the cited formula.
    AnalyticDefinition,
    /// Published-experiment record (Level-C analog): derived/tabulated
    /// values with named licensing and retention decisions.
    PublishedExperiment,
    /// Published model-derived data (tabulated from a cited computational
    /// chart in the source, not a direct physical acquisition).
    PublishedModelData,
}

impl AcousticLevel {
    /// Stable manifest spelling.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::AnalyticDefinition => "analytic-definition",
            Self::PublishedExperiment => "published-experiment",
            Self::PublishedModelData => "published-model-data",
        }
    }
}

/// Acceptance envelope a consuming binding must satisfy.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AcousticAcceptance {
    /// Pitch-class envelope in cents: `outer` is the hard gate, `inner`
    /// the post-refinement band a modern model is expected to hold.
    CentsEnvelope {
        /// Hard gate, cents.
        outer: f64,
        /// Expected refined band, cents.
        inner: f64,
    },
    /// Plain relative tolerance on the metric.
    Relative {
        /// `|model - reference| / |reference|` ceiling.
        rtol: f64,
    },
    /// Absolute tolerance on the metric's coherent-SI value.
    AbsoluteTolerance {
        /// `|model - reference|` ceiling.
        atol: f64,
    },
    /// Pitch-class band check: the reference must land inside a named
    /// class range (a CLASS check, never a per-subject match claim).
    ClassBand {
        /// Inclusive lower edge, Hz.
        lo_hz: f64,
        /// Inclusive upper edge, Hz.
        hi_hz: f64,
    },
}

impl AcousticAcceptance {
    /// Stable manifest spelling.
    #[must_use]
    pub fn render(self) -> String {
        match self {
            Self::CentsEnvelope { outer, inner } => {
                format!("cents-outer={outer},cents-inner={inner}")
            }
            Self::Relative { rtol } => format!("rtol={rtol}"),
            Self::AbsoluteTolerance { atol } => format!("atol={atol}"),
            Self::ClassBand { lo_hz, hi_hz } => format!("class-band={lo_hz}-{hi_hz}Hz"),
        }
    }
}

/// One inclusive query-context range (point ranges pin exact geometry).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AcousticContext {
    /// Stable axis name.
    pub name: &'static str,
    /// Coherent-SI dimensions.
    pub dims: Dims,
    /// Inclusive lower bound.
    pub lo: f64,
    /// Inclusive upper bound.
    pub hi: f64,
}

/// One value-bearing acoustic corpus row.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AcousticCase {
    /// Stable corpus row id (`vvreg:` prefix in registry refs).
    pub id: &'static str,
    /// Human-readable title.
    pub title: &'static str,
    /// Coverage family.
    pub family: AcousticFamily,
    /// Evidence level.
    pub level: AcousticLevel,
    /// Stable scalar metric name.
    pub metric: &'static str,
    /// Metric dimensions.
    pub metric_dims: Dims,
    /// Frozen reference value in coherent SI.
    pub reference_value_si: f64,
    /// Exact formula/measurement semantics.
    pub formula: &'static str,
    /// Acceptance envelope for consuming bindings.
    pub acceptance: AcousticAcceptance,
    /// Complete query context (geometry as point ranges where exact).
    pub context: &'static [AcousticContext],
    /// Citation of the source of the value.
    pub source: &'static str,
    /// License of the source and of what is retained.
    pub license: &'static str,
    /// Exactly what bytes/values this repository retains.
    pub retention: &'static str,
    /// Why this row carries no solver evidence by itself.
    pub no_claim_reason: &'static str,
    /// Manifest status column spelling (projection of registration state).
    pub status: &'static str,
}

/// One recorded absence or refusal — the population signal, named.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AcousticAbsence {
    /// Stable row id.
    pub id: &'static str,
    /// Human-readable title.
    pub title: &'static str,
    /// What is missing or refused.
    pub what: &'static str,
    /// Why (license refusal, no compatible source found, not yet hunted).
    pub why: &'static str,
    /// Which work the row unblocks when filled.
    pub unblocks: &'static str,
}

const REFERENCE_ONLY: &str =
    "reference row only; a consuming kernel test must bind it before any gate cites it";

const fn ctx(name: &'static str, dims: Dims, value: f64) -> AcousticContext {
    AcousticContext {
        name,
        dims,
        lo: value,
        hi: value,
    }
}

/// Ernoult 2021 Table 1 caliper-measured four-hole cylinder geometry
/// (CC-BY-4.0). Hole positions are distances from the input plane; the
/// bore continues 47.5 mm past the last hole to L = 287.5 mm.
pub const ERNOULT_GEOMETRY: &[AcousticContext] = &[
    ctx("bore-radius-m", LENGTH_DIMS, 2.0e-3),
    ctx("bore-length-m", LENGTH_DIMS, 0.2875),
    ctx("hole-1-position-m", LENGTH_DIMS, 0.100),
    ctx("hole-1-radius-m", LENGTH_DIMS, 1.5e-3),
    ctx("hole-1-chimney-m", LENGTH_DIMS, 1.7e-3),
    ctx("hole-2-position-m", LENGTH_DIMS, 0.130),
    ctx("hole-2-radius-m", LENGTH_DIMS, 1.75e-3),
    ctx("hole-2-chimney-m", LENGTH_DIMS, 1.3e-3),
    ctx("hole-3-position-m", LENGTH_DIMS, 0.180),
    ctx("hole-3-radius-m", LENGTH_DIMS, 1.75e-3),
    ctx("hole-3-chimney-m", LENGTH_DIMS, 1.5e-3),
    ctx("hole-4-position-m", LENGTH_DIMS, 0.240),
    ctx("hole-4-radius-m", LENGTH_DIMS, 1.25e-3),
    ctx("hole-4-chimney-m", LENGTH_DIMS, 1.4e-3),
];

const ERNOULT_SOURCE: &str = "Ernoult, Chabassier, Rodriguez, Humeau, Acta Acustica 5:47 (2021), \
     Table 1 geometry; measured first-peak values from the paper's two-microphone method \
     (sessions Measure1-3 agree within ~3 Hz; stated peak accuracy +-2 cents)";
const ERNOULT_LICENSE: &str = "paper CC-BY-4.0; measured curves openwind GPLv3 (curves NOT \
     retained - see acoustic-refused-openwind-curves); scalar peak values retained as facts \
     with dual citation";
const ERNOULT_RETENTION: &str =
    "Table 1 geometry + five scalar first-peak frequencies; no curve bytes";
const ERNOULT_ACCEPT: AcousticAcceptance = AcousticAcceptance::CentsEnvelope {
    outer: 30.0,
    inner: 10.0,
};

const fn ernoult(
    id: &'static str,
    title: &'static str,
    measured_hz: f64,
    formula: &'static str,
) -> AcousticCase {
    AcousticCase {
        id,
        title,
        family: AcousticFamily::FingeringLadder,
        level: AcousticLevel::PublishedExperiment,
        metric: "first-impedance-peak-frequency",
        metric_dims: FREQUENCY_DIMS,
        reference_value_si: measured_hz,
        formula,
        acceptance: ERNOULT_ACCEPT,
        context: ERNOULT_GEOMETRY,
        source: ERNOULT_SOURCE,
        license: ERNOULT_LICENSE,
        retention: ERNOULT_RETENTION,
        no_claim_reason: REFERENCE_ONLY,
        status: "reference-only",
    }
}

const OH_SOURCE: &str = "Olson & Hazell (1977) clamped stiffened panel; values reproduced in \
     Srivastava, Datta & Sheikh, Shock and Vibration 11 (2004) 9-19, Table 4 AND Thinh, Binh \
     & Tu (2013), Table 1 (two independent secondary sources)";
const OH_LICENSE: &str = "factual frequency values transcribed under the two-source law; the \
     committed fs-plate literature test is the retained transcription";
const OH_RETENTION: &str = "five theory frequencies (Hz); experiment column noted in formulas";

const fn olson_hazell(
    id: &'static str,
    title: &'static str,
    theory_hz: f64,
    formula: &'static str,
) -> AcousticCase {
    AcousticCase {
        id,
        title,
        family: AcousticFamily::PlateReference,
        level: AcousticLevel::PublishedExperiment,
        metric: "panel-mode-frequency",
        metric_dims: FREQUENCY_DIMS,
        reference_value_si: theory_hz,
        formula,
        acceptance: AcousticAcceptance::Relative { rtol: 0.08 },
        context: &[],
        source: OH_SOURCE,
        license: OH_LICENSE,
        retention: OH_RETENTION,
        no_claim_reason: REFERENCE_ONLY,
        status: "reference-only",
    }
}

const CARCAGNO_SOURCE: &str = "Carcagno, Bucknall, Woodhouse, Fritz, Plack, JASA 144(6):3533 \
     (2018), tabulated modal parameters of the BR-rosewood guitar";
const CARCAGNO_LICENSE: &str = "CC-BY; F/Q values pdftotext-verified in-session; the committed \
     fs-modalid published-parameter benchmark is the retained transcription; mobility \
     MAGNITUDES are figures-only across the CC-BY literature and are refused";
const CARCAGNO_RETENTION: &str = "three (F, Q) scalar pairs; no figure digitization";

const fn carcagno(
    id: &'static str,
    title: &'static str,
    frequency_hz: f64,
    q_context: &'static [AcousticContext],
    formula: &'static str,
) -> AcousticCase {
    AcousticCase {
        id,
        title,
        family: AcousticFamily::GuitarBody,
        level: AcousticLevel::PublishedExperiment,
        metric: "body-mode-frequency",
        metric_dims: FREQUENCY_DIMS,
        reference_value_si: frequency_hz,
        formula,
        acceptance: AcousticAcceptance::Relative { rtol: 0.10 },
        context: q_context,
        source: CARCAGNO_SOURCE,
        license: CARCAGNO_LICENSE,
        retention: CARCAGNO_RETENTION,
        no_claim_reason: REFERENCE_ONLY,
        status: "reference-only",
    }
}

const CARCAGNO_Q1: &[AcousticContext] = &[ctx("quality-factor", Dims::NONE, 34.0)];
const CARCAGNO_Q2: &[AcousticContext] = &[ctx("quality-factor", Dims::NONE, 18.0)];
const CARCAGNO_Q3: &[AcousticContext] = &[ctx("quality-factor", Dims::NONE, 36.0)];

/// Free-free Euler-Bernoulli bar frequency ratios from the cosh·cos = 1
/// characteristic roots (betaL = 4.730040745..., 7.853204624...,
/// 10.995607838...). Ratios are (beta_n/beta_1)^2; consumers re-derive the
/// roots in-fixture by deterministic Newton (self-verified — the analytic
/// row exists so the registry can NAME the definition, not to be trusted
/// blindly).
const BAR_SOURCE: &str = "free-free Euler-Bernoulli characteristic equation cosh(bL)cos(bL)=1; \
     roots re-derivable in-fixture (self-verified pin technique)";
const BAR_LICENSE: &str = "analytic; no transcription trust required";
const BAR_RETENTION: &str = "ratio values documented; consumers recompute roots";

const fn bar_ratio(
    id: &'static str,
    title: &'static str,
    ratio: f64,
    formula: &'static str,
) -> AcousticCase {
    AcousticCase {
        id,
        title,
        family: AcousticFamily::BarAnalytic,
        level: AcousticLevel::AnalyticDefinition,
        metric: "partial-frequency-ratio",
        metric_dims: Dims::NONE,
        reference_value_si: ratio,
        formula,
        acceptance: AcousticAcceptance::Relative { rtol: 1.0e-3 },
        context: &[],
        source: BAR_SOURCE,
        license: BAR_LICENSE,
        retention: BAR_RETENTION,
        no_claim_reason: REFERENCE_ONLY,
        status: "reference-only",
    }
}

const ASSANEO_LICENSE: &str = "CC-BY (article license verbatim in the saved PDF)";
const ASSANEO_RETENTION: &str = "full Table 2 transcribed in crates/fs-couple/src/tract.rs + \
     PDF saved to session scratchpad; acoustically-inverted (not MRI) shapes, formant-valid \
     register";
const FOAM02_SOURCE: &str = "Caiazzo et al., FOAM 02 dataset, Zenodo record 18242697 + \
     Acta Acustica 9 (50) 2025, doi:10.1051/aacus/2025033";
const FOAM02_LICENSE: &str = "CC-BY-4.0; machine-readable alphas.csv (mean over 36 \
     measurements: 4 angles x 3 specimens x 3 reps); no figure digitization";
const FOAM02_RETENTION: &str = "mean spectrum retained at data/vv-corpus/acoustic/foam02-*-alpha.tsv; scalar \
     checkpoints here";

const fn assaneo(
    id: &'static str,
    title: &'static str,
    peak_hz: f64,
    lo_hz: f64,
    hi_hz: f64,
    formula: &'static str,
    source_row: &'static str,
) -> AcousticCase {
    AcousticCase {
        id,
        title,
        family: AcousticFamily::VowelTract,
        level: AcousticLevel::PublishedModelData,
        metric: "tmm-first-formant-class",
        metric_dims: FREQUENCY_DIMS,
        reference_value_si: peak_hz,
        formula,
        acceptance: AcousticAcceptance::ClassBand { lo_hz, hi_hz },
        context: &[],
        source: source_row,
        license: ASSANEO_LICENSE,
        retention: ASSANEO_RETENTION,
        no_claim_reason: REFERENCE_ONLY,
        status: "active",
    }
}

const fn foam02(
    id: &'static str,
    title: &'static str,
    mean_alpha: f64,
    formula: &'static str,
) -> AcousticCase {
    AcousticCase {
        id,
        title,
        family: AcousticFamily::PorousAbsorber,
        level: AcousticLevel::PublishedExperiment,
        metric: "normal-incidence-absorption",
        metric_dims: Dims::NONE,
        reference_value_si: mean_alpha,
        formula,
        acceptance: AcousticAcceptance::AbsoluteTolerance { atol: 0.05 },
        context: &[],
        source: FOAM02_SOURCE,
        license: FOAM02_LICENSE,
        retention: FOAM02_RETENTION,
        no_claim_reason: REFERENCE_ONLY,
        status: "reference-only",
    }
}

// Gazengel et al., §§3.1, 4.3 and 5.2. Ar converts lip force to a pressure
// contribution. It is neither the geometric contact area nor the jet section.
const TL5_RIG: &[AcousticContext] = &[
    ctx("tip-opening", LENGTH_DIMS, 0.002_05),
    ctx("table-length", LENGTH_DIMS, 0.023),
    ctx("lip-position-x", LENGTH_DIMS, 0.003_5),
    ctx("lip-length", LENGTH_DIMS, 0.030),
    ctx("lip-width", LENGTH_DIMS, 0.010),
    ctx("lip-height", LENGTH_DIMS, 0.010),
    AcousticContext {
        name: "relative-humidity",
        dims: Dims::NONE,
        lo: 0.45,
        hi: 0.55,
    },
];

const fn tl5_area(
    id: &'static str,
    title: &'static str,
    area_m2: f64,
    spread: f64,
) -> AcousticCase {
    AcousticCase {
        id,
        title,
        family: AcousticFamily::MachinePlayer,
        level: AcousticLevel::PublishedExperiment,
        metric: "equivalent-reed-area",
        metric_dims: Dims([2, 0, 0, 0, 0, 0]),
        reference_value_si: area_m2,
        formula: "Ar in generalized pressure drop = pressure drop + F/Ar, opening phase",
        acceptance: AcousticAcceptance::Relative { rtol: spread },
        context: TL5_RIG,
        source: "Gazengel et al., Acta Acustica 9:5 (2025), section 5.2, doi:10.1051/aacus/2024082",
        license: "CC-BY-4.0",
        retention: "TL5 reed type means and reported spreads converted to SI and fractions",
        no_claim_reason: "Tenor TL5 population evidence only. No individual reed, alto saxophone, clarinet or oscillation threshold claim.",
        status: "reference-only",
    }
}

const CASES: &[AcousticCase] = &[
    ernoult(
        "acoustic-ernoult-2021-xxxx",
        "Ernoult 2021 fingering xxxx (all holes closed)",
        283.0,
        "measured first impedance peak, all four holes closed",
    ),
    ernoult(
        "acoustic-ernoult-2021-xxxo",
        "Ernoult 2021 fingering xxxo (hole 4 open)",
        332.0,
        "measured first impedance peak, hole 4 open",
    ),
    ernoult(
        "acoustic-ernoult-2021-xxox",
        "Ernoult 2021 fingering xxox (hole 3 open)",
        449.0,
        "measured first impedance peak, hole 3 open",
    ),
    ernoult(
        "acoustic-ernoult-2021-xoxx",
        "Ernoult 2021 fingering xoxx (hole 2 open)",
        619.0,
        "measured first impedance peak, hole 2 open",
    ),
    ernoult(
        "acoustic-ernoult-2021-oxxx",
        "Ernoult 2021 fingering oxxx (hole 1 open)",
        770.0,
        "measured first impedance peak, hole 1 open",
    ),
    AcousticCase {
        id: "acoustic-leissa-clamped-square-lambda1",
        title: "Leissa clamped-square fundamental eigenvalue",
        family: AcousticFamily::PlateReference,
        level: AcousticLevel::AnalyticDefinition,
        metric: "clamped-square-lambda1",
        metric_dims: Dims::NONE,
        reference_value_si: 35.992,
        formula: "lambda = omega a^2 sqrt(rho h / D) = 35.992 (Leissa, NASA SP-160); next \
                  clamped mode at 73.41/35.99 ~ 2.04x in omega",
        acceptance: AcousticAcceptance::Relative { rtol: 0.02 },
        context: &[],
        source: "Leissa, Vibration of Plates, NASA SP-160 (1969), clamped-square table",
        license: "US government publication; tabulated eigenvalue is a factual constant",
        retention: "one dimensionless eigenvalue",
        no_claim_reason: REFERENCE_ONLY,
        status: "reference-only",
    },
    olson_hazell(
        "acoustic-olson-hazell-1977-mode1",
        "Olson-Hazell stiffened panel mode 1",
        718.1,
        "theory 718.1 Hz; experiment 689 Hz",
    ),
    olson_hazell(
        "acoustic-olson-hazell-1977-mode2",
        "Olson-Hazell stiffened panel mode 2",
        751.4,
        "theory 751.4 Hz; experiment 725 Hz",
    ),
    olson_hazell(
        "acoustic-olson-hazell-1977-mode3",
        "Olson-Hazell stiffened panel mode 3",
        997.4,
        "theory 997.4 Hz; experiment 961 Hz",
    ),
    olson_hazell(
        "acoustic-olson-hazell-1977-mode4",
        "Olson-Hazell stiffened panel mode 4",
        1007.1,
        "theory 1007.1 Hz; experiment 986 Hz",
    ),
    olson_hazell(
        "acoustic-olson-hazell-1977-mode5",
        "Olson-Hazell stiffened panel mode 5",
        1419.8,
        "theory 1419.8 Hz; experiment 1376 Hz",
    ),
    carcagno(
        "acoustic-carcagno-2018-mode1",
        "Carcagno 2018 BR-rosewood guitar body mode 1",
        97.0,
        CARCAGNO_Q1,
        "F1 = 97 Hz, Q1 = 34 (tabulated)",
    ),
    carcagno(
        "acoustic-carcagno-2018-mode2",
        "Carcagno 2018 BR-rosewood guitar body mode 2",
        177.0,
        CARCAGNO_Q2,
        "F2 = 177 Hz, Q2 = 18 (tabulated)",
    ),
    carcagno(
        "acoustic-carcagno-2018-mode3",
        "Carcagno 2018 BR-rosewood guitar body mode 3",
        336.0,
        CARCAGNO_Q3,
        "F3 = 336 Hz, Q3 = 36 (tabulated)",
    ),
    bar_ratio(
        "acoustic-bar-free-free-f2f1",
        "Free-free bar partial ratio f2/f1",
        2.756_538_507_099_962,
        "(7.853204624095838/4.730040744862704)^2",
    ),
    bar_ratio(
        "acoustic-bar-free-free-f3f1",
        "Free-free bar partial ratio f3/f1",
        5.403_917_632_383_322_5,
        "(10.995607838001671/4.730040744862704)^2",
    ),
    // Assaneo 2011 vowel-tract rows: registered by the vowel-gates bead
    // (3ez8g.8.3); the TSV golden carried them before the catalog did, and
    // bead frankensim-4pghb restored the projection invariant by registering
    // them here.
    assaneo(
        "acoustic-assaneo-2011-tract-a",
        "Assaneo 2011 ten-tube vocal tract, Spanish open-vowel /a/ chart",
        827.0,
        650.0,
        900.0,
        "TMM |Z_in| first peak of the published 10-tube /a/ chart; the class band is \
         the Spanish open-vowel F1 range (Bradlow 1995-class values), a CLASS check not \
         a per-subject match",
        "Assaneo, Nichols, Trevisan, PLoS ONE 6(12):e28317 (2011), Table 2 row [a]",
    ),
    assaneo(
        "acoustic-assaneo-2011-tract-u",
        "Assaneo 2011 ten-tube vocal tract, Spanish close-back-vowel /u/ chart",
        340.0,
        250.0,
        420.0,
        "TMM |Z_in| first peak of the published 10-tube /u/ chart; the class band is \
         the Spanish close-back-vowel F1 range, a CLASS check not a per-subject match",
        "Assaneo, Nichols, Trevisan, PLoS ONE 6(12):e28317 (2011), Table 2 row [u]",
    ),
    foam02(
        "acoustic-foam02-basotect-alpha500",
        "FOAM 02 Basotect (melamine) 60 mm mean absorption at 500 Hz",
        0.651_0,
        "measured mean absorption at 500 Hz, Basotect (melamine) 60 mm, rigid backing, \
         98 mm sample",
    ),
    foam02(
        "acoustic-foam02-basotect-alpha1150",
        "FOAM 02 Basotect (melamine) 60 mm mean absorption at 1150 Hz",
        0.984_8,
        "measured mean absorption at 1150 Hz, Basotect (melamine) 60 mm, rigid backing, \
         98 mm sample",
    ),
    foam02(
        "acoustic-foam02-pinta-alpha750",
        "FOAM 02 Pinta Plano Polar (polyester fleece) 50 mm mean absorption at 750 Hz",
        0.695_3,
        "measured mean absorption at 750 Hz, Pinta Plano Polar (polyester fleece) 50 mm, \
         rigid backing, 98 mm sample",
    ),
    tl5_area(
        "acoustic-tl5-classic-cane",
        "Tenor saxophone Vandoren TL5, classic cane reeds",
        3.37e-4,
        0.015,
    ),
    tl5_area(
        "acoustic-tl5-jazz-cane",
        "Tenor saxophone Vandoren TL5, jazz cane reeds",
        3.08e-4,
        0.01,
    ),
    tl5_area(
        "acoustic-tl5-classic-synthetic",
        "Tenor saxophone Vandoren TL5, classic synthetic reeds",
        2.9e-4,
        0.03,
    ),
    tl5_area(
        "acoustic-tl5-american-synthetic",
        "Tenor saxophone Vandoren TL5, American synthetic reeds",
        2.94e-4,
        0.014,
    ),
];

// The gate code in unblocks also keys the corresponding Qualification row in
// Instrument Explorer. Identify the actual missing observable, not a default band.
const fn machine_gap(
    id: &'static str,
    unblocks: &'static str,
    what: &'static str,
    why: &'static str,
) -> AcousticAbsence {
    AcousticAbsence {
        id,
        title: what,
        what,
        why,
        unblocks,
    }
}

const ABSENCES: &[AcousticAbsence] = &[
    AcousticAbsence {
        id: "acoustic-absent-m30-threshold-spread",
        title: "Clarinet M30 artificial-mouth oscillation threshold",
        what: "measured onset pressure and spread for a named M30 reed and lip setting",
        why: "Taillard 2018 Fig. 4.12 reports static flow. Plot reading errors cannot bound onset variability.",
        unblocks: "M-CL-QP1",
    },
    machine_gap(
        "acoustic-absent-alto-onset",
        "M-SX-QP1",
        "onset pressure and spread for the alto mouthpiece and reed",
        "Gazengel et al. measured quasi-static opening on a tenor TL5. Its equivalent area cannot establish an alto onset.",
    ),
    machine_gap(
        "acoustic-absent-double-reed-onset",
        "M-DR-QP1",
        "onset pressure and spread for each oboe and bassoon reed",
        "Grothe reports mechanical parameters for a synthetic bassoon reed. Closing pressure alone cannot predict the attack.",
    ),
    machine_gap(
        "acoustic-absent-brass-onset",
        "M-BR-QP1",
        "onset pressure and spread for the mounted lips and brass bore",
        "Bromage measures how lip area varies with height. Video resolution gives no onset pressure uncertainty.",
    ),
    machine_gap(
        "acoustic-absent-horn-onset",
        "M-HN-QP1",
        "onset pressure and spread for the horn at each lip setting",
        "The Schmid horn study supplies the bore profile. It provides no paired artificial-lip thresholds in this collection.",
    ),
    machine_gap(
        "acoustic-absent-tuba-onset",
        "M-TU-QP1",
        "onset pressure and spread for a tuba and its lip fixture",
        "The shared brass recipe uses a trombone mouthpiece. No matching tuba experiment is in the ledger.",
    ),
    machine_gap(
        "acoustic-absent-monochord-spread",
        "X-Bw0",
        "repeat measurements of both bow force limits at fixed speed and position",
        "Schoonderwaldt et al. report standard errors of fitted coefficients. These do not give trial spread at each bow position.",
    ),
    machine_gap(
        "acoustic-absent-violin-attack",
        "M-VN-QP1",
        "bowing-machine attack and slip ranges on the assembled violin",
        "Demoucron records player gestures. The force traces alone cannot bound the time until regular string motion begins.",
    ),
    machine_gap(
        "acoustic-absent-recorder-scatter",
        "X-Rc1",
        "register transition spread for each fingering and ramp direction",
        "The 5 Pa allowance on Terrien Fig. 10 describes reading the plot. The experiment used a different Zen-On recorder.",
    ),
    machine_gap(
        "acoustic-absent-flute-onset",
        "M-FL-QP1",
        "flute onset pressure and spread at controlled jet geometry",
        "Fletcher reports pressure during playing by four flutists. Their variation does not measure the threshold of a fixed jet.",
    ),
    machine_gap(
        "acoustic-absent-phonation-spread",
        "M-VO-QP1",
        "phonation threshold spread for a named fold and tract setup",
        "Fant and Kruckenberg describe speech onset in one reader. Fold configuration and repeatability on a rig are missing.",
    ),
    machine_gap(
        "acoustic-absent-duduk-onset",
        "M-DK-QP1",
        "onset pressure spread at fixed reed humidity and regulator position",
        "Maugeais and Dalmont observed about 30% closing pressure drift over 50 seconds. The 30% uncertainties in Table 2 apply to reed opening and stiffness.",
    ),
    machine_gap(
        "acoustic-absent-whistle-spread",
        "M-TW-QP1",
        "transition flow spread for a Clare D whistle at each fingering",
        "Davies et al. report flows for pitches in tune. The two D5 values in Table 1 and Fig. 2 do not define a repeatability band.",
    ),
    machine_gap(
        "acoustic-absent-panpipe-onset",
        "M-PP-QP1",
        "onset pressure and spread for the pipe rim and jet offset",
        "Fletcher gives jet speed ranges and geometry for Eastern European panpipes. The Andean setup needs its own thresholds.",
    ),
    AcousticAbsence {
        id: "acoustic-refused-openwind-curves",
        title: "openwind measured impedance curves",
        what: "full measured input-impedance curves for the Ernoult 2021 fingerings",
        why: "GPLv3; retention refused in this MIT+rider repository - scalar peak facts \
              retained instead (see the acoustic-ernoult-2021-* rows)",
        unblocks: "nothing (deliberate refusal, not a gap); curve-level comparisons would \
                   need an independently licensed measurement",
    },
    AcousticAbsence {
        id: "acoustic-absent-felt-coupon",
        title: "wool-felt force-compression coupon",
        what: "cited felt loading/unloading force-compression data with measurement protocol",
        why: "hunted 2026-08-15: sources IDENTIFIED (Stulov JASA 97(4):2577 1995 hysteretic \
              hammer model; Chabassier/Chaigne/Joly INRIA RR-8181 hal-00768234 parameter \
              tables; ISMA 2014 paper quoting F0/p/eps/tau values; published p ranges \
              1.5-2.8 new / 2.5-3.9 used hammers) but PDF RETENTION BLOCKED by HAL/IoC \
              anti-bot on every route tried - no pack row can be minted under the \
              saved-PDF + verbatim-quote transcription law; retry vein: browser-assisted \
              download or HAL API token",
        unblocks: "frankensim-music-t-piano-felt-87zbd (the Uniaxial fit) and the piano \
                   tilt-vs-velocity gate (3ez8g.5.3)",
    },
    AcousticAbsence {
        id: "acoustic-absent-trumpet-impedance",
        title: "measured trumpet input-impedance curves",
        what: "licensed measured Z_in(f) for a named trumpet (open + valve combinations) \
               with measurement chain",
        why: "not yet hunted as of 2026-08-16; candidate veins: university impedance-rig \
              datasets (BIAS-class), CC-BY acta acustica supplements; the brass claim \
              gates (3ez8g.4.4) recorded machinery evidence and the bake-off receipt but \
              the trumpet-claim row stays UNGATED until this corpus registers and the \
              cents gate runs against it",
        unblocks: "the trumpet claim's corpus gate (3ez8g.4.4 promotion) and MM staircase \
                   density calibration against a real bell",
    },
    AcousticAbsence {
        id: "acoustic-absent-glottal-lf",
        title: "published glottal-flow waveform parameters",
        what: "LF-model-class glottal flow parameter sets with license",
        why: "not yet hunted; parameters must register as model-card rows, distinct from \
              constitutive tissue data",
        unblocks: "vowel gates (3ez8g.8.3) source-shape QoIs",
    },
    AcousticAbsence {
        id: "acoustic-absent-measured-frf-trace",
        title: "license-compatible measured FRF trace",
        what: "a published, license-compatible instrument FRF TRACE (not just parameters)",
        why: "fs-modalid's recorded no-claim: figures-only across the CC-BY literature; the \
              published-parameter round-trip remains the honest benchmark",
        unblocks: "fs-modalid trace-level benchmarks and simulate-vs-measure board gates \
                   (3ez8g.5.3, 3ez8g.7.4)",
    },
];

/// Complete, stable value-bearing acoustic catalog.
#[must_use]
pub fn acoustic_cases() -> &'static [AcousticCase] {
    CASES
}

/// Recorded absences and refusals (the population signal).
#[must_use]
pub fn acoustic_absences() -> &'static [AcousticAbsence] {
    ABSENCES
}

/// Render the canonical manifest bytes from the catalog. The tracked TSV at
/// [`ACOUSTIC_MANIFEST_LOCATOR`] must byte-equal this rendering (enforced by
/// the conformance test), so the file is a projection that cannot drift.
#[must_use]
pub fn render_acoustic_manifest() -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    out.push_str(
        "schema_version\tcase_id\tfamily\tlevel\tmetric\treference_value_si\tacceptance\t\
         formula\tsource\tlicense\tretention\tstatus\n",
    );
    for case in CASES {
        let _ = writeln!(
            out,
            "1\t{}\t{}\t{}\t{}\t{:e}\t{}\t{}\t{}\t{}\t{}\t{}",
            case.id,
            case.family.name(),
            case.level.name(),
            case.metric,
            case.reference_value_si,
            case.acceptance.render(),
            case.formula,
            case.source,
            case.license,
            case.retention,
            case.status,
        );
    }
    for absence in ABSENCES {
        let _ = writeln!(
            out,
            "1\t{}\tabsence\tabsence\tnone\t\t\t{}\t{}\t{}\t\t{}",
            absence.id,
            absence.what,
            absence.why,
            absence.unblocks,
            if absence.id.contains("refused") {
                "refused-retention"
            } else {
                "absent-hunt"
            },
        );
    }
    out
}
