//! Piano string strength packs through the real offline compiler and the typed evaluator (bead
//! `frankensim-irp-v5-instrument-realism-pexfp.369`, U2 follow-up): the music-wire minimum tensile
//! strength of QQ-W-470B Table II is answered per wire diameter exactly as declared: a tabulated row
//! exactly, a diameter between rows by the declared linear rule, and a diameter outside the transcribed
//! rows not at all. This establishes source transport, not experimental validation.
//!
//! The impact assembly tests load compiled packs committed under
//! `crates/fs-impact-strings/tests/fixtures/packs` (that crate has its own workspace and cannot
//! run this compiler). Each fixture must be byte-for-byte this compiler's output for its committed seed,
//! so a seed edit without a refreshed fixture fails here. The grand piano board's loss packs
//! (`crates/fs-couple/examples/grand_piano/packs`, pexfp.373) are guarded the same way; they are plain
//! claim packs, compiled without a material state, as the board source loads them. So are the plain
//! packs the fs-couple literature tests resolve their materials from
//! (`crates/fs-couple/tests/fixtures/matdb`, pexfp.32): seeds, and labelled authored fixtures whose
//! sources live beside them.

#![deny(unsafe_code)]

use std::path::{Path, PathBuf};
use std::process::Command;

use fs_matdb::{
    EvaluationDecision, MatDbError, NormalizedMaterialCardPack, QueryPoint, SelectionPolicy,
};
use fs_qty::{
    Length, QuantitySpec,
    semantic::{QuantityKind, SemanticType, ValueForm},
};

const QQ_W_470B: &str = "data/matdb/seed-v1/steel-music-wire-min-strength-qq-w-470b/manifest.tsv";
const MPA_PER_KSI: f64 = 6.894757293168;
const MM_PER_IN: f64 = 25.4;

fn workspace() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("xtask has a workspace parent")
        .to_path_buf()
}

/// Compiled packs the impact assembly tests load, by seed directory and material state.
const PIANO_FIXTURES: [(&str, [&str; 4]); 6] = [
    ("gold-pure-nbs-c447", ["gold", "solid", "nbs-c447", "0"]),
    (
        "steel-music-wire-string-heptonstall-ligo-p1400229",
        ["steel", "solid", "music-wire-untreated", "0"],
    ),
    (
        "steel-music-wire-min-strength-qq-w-470b",
        ["steel", "solid", "qq-w-470b-minimum", "0"],
    ),
    (
        "copper-pure-nbs-c447-string-wrap",
        ["copper", "solid", "nbs-c447", "0"],
    ),
    ("silver-pure-nbs-c447", ["silver", "solid", "nbs-c447", "0"]),
    (
        "silver-drawn-hard-uts-nbs-c101",
        ["silver", "solid", "drawn-hard-nbs-c101", "0"],
    ),
];

/// Loss packs the grand piano's material-damping board loads (plain claim packs).
const BOARD_LOSS_FIXTURES: [&str; 6] = [
    "spruce-sitka-loss-moisture-qiu2026",
    "spruce-sitka-loss-ono1996",
    "maple-sugar-loss-ono1996",
    "spruce-norway-loss-frequency-spycher2008",
    "spruce-norway-loss-frequency-moisture-merhar2025",
    "pine-loss-longitudinal-bremaud2012",
];

/// Plain packs the fs-couple literature tests load, by source manifest (pexfp.32): seed packs, then
/// the authored test fixtures that carry values no source pack does.
const COUPLE_TEST_FIXTURES: [&str; 15] = [
    "data/matdb/seed-v1/spruce-sitka-fpl-gtr282/manifest.tsv",
    "data/matdb/seed-v1/spruce-sitka-loss-qiu2026/manifest.tsv",
    "data/matdb/seed-v1/rosewood-brazilian-fpl-gtr282/manifest.tsv",
    "data/matdb/seed-v1/rosewood-indian-fpl-gtr282/manifest.tsv",
    "data/matdb/seed-v1/aluminum-2024-t3-nasa-tn-d6448/manifest.tsv",
    "data/matdb/seed-v1/music-wire-nbs-c447/manifest.tsv",
    "data/matdb/seed-v1/music-wire-spring-moduli-fuchs-1968/manifest.tsv",
    "data/matdb/seed-v1/cane-arundo-reedheel-mdpi-ma13204566/manifest.tsv",
    "data/matdb/seed-v1/cane-arundo-reedblank-mdpi-ma18122759/manifest.tsv",
    "data/matdb/seed-v1/cane-arundo-damping-scielo-mr20170795/manifest.tsv",
    "data/matdb/seed-v1/cane-arundo-wetdry-obataya-jws1999/manifest.tsv",
    "data/matdb/seed-v1/cane-arundo-culm-tension-coppolino-unibo2020/manifest.tsv",
    "crates/fs-couple/tests/fixtures/matdb/rosewood-brazilian-back-authored-fixture/manifest.tsv",
    "crates/fs-couple/tests/fixtures/matdb/rosewood-indian-bar-authored-fixture/manifest.tsv",
    "crates/fs-couple/tests/fixtures/matdb/cane-reed-authored-fixture/manifest.tsv",
];

/// Compile one committed seed manifest as a material-state pack, exactly as the piano tools do.
fn compile(manifest: &str, state: [&str; 4]) -> NormalizedMaterialCardPack {
    let (_, bytes) = compile_bytes(manifest, Some(state), &state.join("-"));
    NormalizedMaterialCardPack::from_bytes(&bytes).expect("decode compiled pack")
}

/// The compiler's bytes for one seed (a material-state pack when `state` is
/// given, else a plain claim pack), and the unused path chosen for this call.
fn compile_bytes(manifest: &str, state: Option<[&str; 4]>, name: &str) -> (PathBuf, Vec<u8>) {
    let dir = std::env::temp_dir().join(format!(
        "frankensim-piano-string-packs-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).expect("fixture directory");
    // A previous run may have used this process ID. Keep its outputs intact.
    let out = (0_u32..)
        .map(|i| dir.join(format!("{name}-{i}.fsmatpk")))
        .find(|path| !path.exists())
        .expect("unused pack path");
    let mut command = Command::new(env!("CARGO_BIN_EXE_xtask"));
    command
        .arg("matdb-pack")
        .arg("--manifest")
        .arg(workspace().join(manifest))
        .arg("--out")
        .arg(&out);
    if let Some(state) = state {
        command.arg("--material-state").args(state);
    }
    let run = command
        .env("CARGO_WORKSPACE_DIR", workspace())
        .output()
        .expect("run xtask matdb-pack");
    assert!(
        run.status.success(),
        "{manifest}: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    let bytes = std::fs::read(&out).expect("compiled pack");
    (out, bytes)
}

#[test]
fn engine_piano_pack_fixtures_are_the_compiled_committed_seeds() {
    let fixtures = workspace().join("crates/fs-impact-strings/tests/fixtures/packs");
    let mut stale = Vec::new();
    for (seed, state) in PIANO_FIXTURES {
        let manifest = format!("data/matdb/seed-v1/{seed}/manifest.tsv");
        let (fresh, bytes) = compile_bytes(&manifest, Some(state), seed);
        let committed = fixtures.join(format!("{seed}.fsmatpk"));
        if std::fs::read(&committed).ok().as_deref() != Some(bytes.as_slice()) {
            stale.push(format!(
                "{} (fresh: {})",
                committed.display(),
                fresh.display()
            ));
        }
    }
    assert!(
        stale.is_empty(),
        "stale or missing fs-impact-strings pack fixtures; commit the fresh compiler output:\n{}",
        stale.join("\n")
    );
}

#[test]
fn grand_piano_loss_pack_fixtures_are_the_compiled_committed_seeds() {
    let fixtures = workspace().join("crates/fs-couple/examples/grand_piano/packs");
    let mut stale = Vec::new();
    for seed in BOARD_LOSS_FIXTURES {
        let manifest = format!("data/matdb/seed-v1/{seed}/manifest.tsv");
        let (fresh, bytes) = compile_bytes(&manifest, None, &format!("board-{seed}"));
        let committed = fixtures.join(format!("{seed}.fsmatpk"));
        if std::fs::read(&committed).ok().as_deref() != Some(bytes.as_slice()) {
            stale.push(format!(
                "{} (fresh: {})",
                committed.display(),
                fresh.display()
            ));
        }
    }
    assert!(
        stale.is_empty(),
        "stale or missing grand piano loss pack fixtures; commit the fresh compiler output:\n{}",
        stale.join("\n")
    );
}

#[test]
fn couple_test_pack_fixtures_are_the_compiled_committed_sources() {
    let fixtures = workspace().join("crates/fs-couple/tests/fixtures/matdb");
    let mut stale = Vec::new();
    for manifest in COUPLE_TEST_FIXTURES {
        let id = Path::new(manifest)
            .parent()
            .and_then(Path::file_name)
            .and_then(|name| name.to_str())
            .expect("a pack directory");
        let (fresh, bytes) = compile_bytes(manifest, None, &format!("couple-{id}"));
        let committed = fixtures.join(format!("{id}.fsmatpk"));
        if std::fs::read(&committed).ok().as_deref() != Some(bytes.as_slice()) {
            stale.push(format!(
                "{} (fresh: {})",
                committed.display(),
                fresh.display()
            ));
        }
    }
    assert!(
        stale.is_empty(),
        "stale or missing fs-couple test pack fixtures; commit the fresh compiler output:\n{}",
        stale.join("\n")
    );
}

/// For untreated spruce the two studies share conditioning points and vibration planes.
#[test]
fn g2_merhar_spruce_pairs_plane_stiffness_and_damping_only_at_measured_states() {
    use fs_material::state_point::{
        MaterialPropertySelection, ScalarAdmissibility, ScalarPropertyRequirement,
        resolve_material_state_point,
    };
    use fs_qty::{Density, Dimensionless, Pressure, semantic::FrequencyConvention};

    let material = |id: &str| {
        compile(
            &format!("data/matdb/seed-v1/{id}/manifest.tsv"),
            ["spruce-norway", "solid", id, "0"],
        )
    };
    let stiffness = material("spruce-norway-stiffness-moisture-merhar2025");
    let loss = material("spruce-norway-loss-frequency-moisture-merhar2025");
    let keys = [
        "dynamic_young_modulus_longitudinal_lr_plane",
        "dynamic_young_modulus_longitudinal_lt_plane",
        "shear_modulus_lr",
        "shear_modulus_lt",
        "density",
    ];
    let requirements = keys.map(|name| {
        let dims = if name == "density" {
            Density::DIMS
        } else {
            Pressure::DIMS
        };
        ScalarPropertyRequirement::try_new(name, dims, ScalarAdmissibility::StrictlyPositive)
            .unwrap()
    });
    let typed = |kind| QuantitySpec::semantic(SemanticType::new(kind, ValueForm::Static));
    let ratio = QuantitySpec::dimensional(Dimensionless::DIMS);
    let at_mc = |percent| {
        QueryPoint::new()
            .with_quantity("moisture_content", ratio, percent * 0.01)
            .unwrap()
    };
    let resolve = |percent, kelvin| {
        let point = at_mc(percent)
            .with_quantity("T", typed(QuantityKind::AbsoluteTemperature), kelvin)
            .unwrap();
        resolve_material_state_point(
            stiffness.card(),
            &point,
            &requirements,
            MaterialPropertySelection::SingleClaimOnly,
        )
    };

    // Group A in BioResources Tables 1–3 and Forests Table 2 (mode 1).
    // Allow half a printed unit (1 MPa, 1 kg/m³ or 0.0001 damping ratio).
    let mc = [7.2, 9.9, 13.3, 19.1];
    let hz = typed(QuantityKind::Frequency(FrequencyConvention::Cyclic));
    for (i, values) in [
        [18532, 18069, 736, 798, 479],
        [17003, 17419, 760, 750, 475],
        [17583, 17478, 786, 648, 478],
        [18737, 16286, 634, 629, 493],
    ]
    .into_iter()
    .enumerate()
    {
        let state = resolve(mc[i], 295.15).unwrap();
        for (key, value) in keys.into_iter().zip(values) {
            let scale = if key == "density" { 1.0 } else { 1e6 };
            let measured = state.property(key).unwrap().value_si();
            let delta = measured / scale - f64::from(value);
            assert!(delta.abs() < 0.5, "{key} at {}%, delta {delta}", mc[i]);
        }
        for (plane, frequency, zeta) in [
            (
                "lr",
                [2746, 2673, 2686, 2678],
                [0.0057, 0.0050, 0.0063, 0.0065],
            ),
            (
                "lt",
                [2746, 2698, 2658, 2530],
                [0.0048, 0.0050, 0.0056, 0.0060],
            ),
        ] {
            let point = at_mc(mc[i])
                .with_quantity("frequency", hz, f64::from(frequency[i]))
                .unwrap();
            let property = format!("flexural_damping_ratio_{plane}_plane");
            let answer = loss
                .card()
                .claims()
                .query(&property, &point, SelectionPolicy::SingleClaimOnly)
                .unwrap();
            assert!((answer.evidence.value.value - zeta[i]).abs() < 0.00005);
        }
    }
    assert!(resolve(8.0, 295.15).is_err());
    assert!(resolve(9.9, 296.15).is_err());
}

#[test]
fn g2_ebony_first_mode_pairs_loss_and_dynamic_moduli_at_one_moisture() {
    use fs_qty::Dimensionless;
    let id = "ebony-african-sprossmann2017";
    let pack = compile(
        &format!("data/matdb/seed-v1/{id}/manifest.tsv"),
        ["ebony-african", "solid", id, "0"],
    );
    let ratio = QuantitySpec::dimensional(Dimensionless::DIMS);
    let temp = QuantitySpec::semantic(SemanticType::new(
        QuantityKind::AbsoluteTemperature,
        ValueForm::Static,
    ));
    let read = |name: &str, t, mc, mode| {
        let point = QueryPoint::new()
            .with_quantity("T", temp, t)
            .unwrap()
            .with_quantity("moisture_content", ratio, mc)
            .unwrap()
            .with_quantity("mode_number", ratio, mode)
            .unwrap();
        pack.card()
            .claims()
            .query(name, &point, SelectionPolicy::SingleClaimOnly)
            .map(|v| v.evidence.value.value)
    };
    // Sproßmann et al. Table 2. The static bending value is different.
    for (name, si) in [
        ("dynamic_young_modulus_longitudinal", 20.8e9),
        ("dynamic_shear_modulus_lr", 1.65e9),
        ("loss_factor_longitudinal", 0.0098),
    ] {
        assert!((read(name, 293.15, 0.105, 1.0).unwrap() / si - 1.0).abs() < 1e-12);
        assert!(read(name, 293.15, 0.12, 1.0).is_err());
        assert!(read(name, 293.15, 0.105, 2.0).is_err());
    }
    assert!(read("loss_factor_radial", 293.15, 0.105, 1.0).is_err());
    assert!(read("loss_factor_longitudinal", 298.15, 0.105, 1.0).is_err());
}

#[test]
fn g2_honduran_rosewood_keeps_stock_means_paired() {
    use fs_matdb::PropertyKey;
    use fs_matdb_store::{
        CatalogPack, DiscoveryDomain, DiscoveryRequest, DiscoveryStatus, DiscoveryTarget,
        MaterialStore,
    };
    use fs_material::graph::LawRegistry;
    use fs_material::state_point::{
        MaterialPropertySelection, ScalarAdmissibility, ScalarPropertyRequirement,
        resolve_material_state_point,
    };
    use fs_qty::{Dimensionless, Pressure, semantic::FrequencyConvention};
    let id = "rosewood-honduran-stocks-bremaud2010";
    let pack = compile(
        &format!("data/matdb/seed-v1/{id}/manifest.tsv"),
        ["rosewood-honduran", "solid", id, "0"],
    );
    let modulus = "specific_storage_modulus_along_fibre_per_specific_gravity_apparent";
    let tangent = "loss_factor_longitudinal";
    let required =
        [(modulus, Pressure::DIMS), (tangent, Dimensionless::DIMS)].map(|(key, dims)| {
            ScalarPropertyRequirement::try_new(key, dims, ScalarAdmissibility::StrictlyPositive)
                .unwrap()
        });
    let marker = |i| {
        QueryPoint::new()
            .with_quantity(
                "stock_marker",
                QuantitySpec::dimensional(Dimensionless::DIMS),
                i,
            )
            .unwrap()
    };
    let read = |p: &QueryPoint| {
        resolve_material_state_point(
            pack.card(),
            p,
            &required,
            MaterialPropertySelection::SingleClaimOnly,
        )
    };
    // Brémaud Fig. 3(b), original panel pixels, with three pixels of
    // reading error. Markers 1 and 2 have similar stiffness but distinct loss.
    for (i, x, y) in [
        (1.0, 327.0, 354.0),
        (2.0, 330.0, 394.0),
        (3.0, 522.0, 460.0),
    ] {
        let state = read(&marker(i)).unwrap();
        let gpa = state.property(modulus).unwrap().value_si() * 1e-9;
        let eta = state.property(tangent).unwrap().value_si();
        assert!((108.0 + (gpa - 10.0) * 29.0 - x).abs() < 3.0);
        assert!((9.0 + (0.010 - eta) * 525.0 / 0.008 - y).abs() < 3.0);
        assert!(read(&marker(i.next_up())).is_err());
    }
    assert!(read(&QueryPoint::new()).is_err());
    let hz = QuantityKind::Frequency(FrequencyConvention::Cyclic);
    let at = marker(1.0)
        .with_quantity(
            "frequency",
            QuantitySpec::semantic(SemanticType::new(hz, ValueForm::Static)),
            440.0,
        )
        .unwrap();
    // The state resolver carries extra coordinates through to the receipt.
    // Only discovery decides whether each source substantiates all of them.
    let store = MaterialStore::open(":memory:").unwrap();
    store
        .ingest_bundle(&[CatalogPack::MaterialCard(pack)])
        .unwrap();
    store.seal_corpus().unwrap();
    let discover = |point| {
        let request = DiscoveryRequest {
            target: DiscoveryTarget::Materials,
            properties: required
                .iter()
                .map(|r| PropertyKey::with_quantity(r.name(), r.quantity()))
                .collect(),
            models: Vec::new(),
            domain: DiscoveryDomain::LocalState(point),
            selection: SelectionPolicy::SingleClaimOnly,
        };
        store.discover(&request, &LawRegistry::new()).unwrap()
    };
    assert_eq!(
        discover(marker(1.)).candidates[0].status,
        DiscoveryStatus::Complete
    );
    let report = discover(at);
    let candidate = &report.candidates[0];
    assert_eq!(candidate.status, DiscoveryStatus::UnprovenConditions);
    for p in &candidate.properties {
        assert_eq!(p.support.as_ref().unwrap().undeclared_axes, ["frequency"]);
    }
}

#[test]
fn g2_mahogany_loss_keeps_species_and_steam_treatment_separate() {
    use fs_qty::{Dimensionless, semantic::FrequencyConvention};
    let ratio = QuantitySpec::dimensional(Dimensionless::DIMS);
    let typed = |kind| QuantitySpec::semantic(SemanticType::new(kind, ValueForm::Static));
    let base = || {
        QueryPoint::new()
            .with_quantity("T", typed(QuantityKind::AbsoluteTemperature), 293.15)
            .unwrap()
    };
    let hz = typed(QuantityKind::Frequency(FrequencyConvention::Cyclic));
    let read = |pack: &NormalizedMaterialCardPack, point: &QueryPoint, name: &str| {
        pack.card()
            .claims()
            .query(name, point, SelectionPolicy::SingleClaimOnly)
            .map(|q| q.evidence.value.value)
    };
    let loss = "loss_factor_longitudinal";
    let decay = "logarithmic_decrement_longitudinal";
    // Laudares, Tables 3–6. Each treatment has one frequency point.
    for (treatment, mc, freq, decrement) in [
        ("untreated", 11.0, 426.7, 0.0312),
        ("steam123", 10.3, 457.8, 0.0275),
    ] {
        let name = format!("mahogany-african-{treatment}-laudares2023");
        let id = name.as_str();
        let pack = compile(
            &format!("data/matdb/seed-v1/{id}/manifest.tsv"),
            ["mahogany-african", "solid", id, "0"],
        );
        let point = |pct, f| {
            base()
                .with_quantity("moisture_content", ratio, pct * 0.01)
                .unwrap()
                .with_quantity("frequency", hz, f)
                .unwrap()
        };
        let p = point(mc, freq);
        let delta = read(&pack, &p, decay).unwrap();
        assert!((delta - decrement).abs() < 1e-12);
        // Only the consumer makes the weak-damping approximation η ≈ δ/π.
        // Amplitude then decays at δf per second in the measured first mode.
        let eta = delta / std::f64::consts::PI;
        let mode = fs_material::visco::ModalLossFactor::from_energy_share(eta, 1.0).unwrap();
        let rate = 0.5 * mode.damping_per_s(std::f64::consts::TAU * freq);
        assert!((rate - decrement * freq).abs() < 1e-10);
        assert!(read(&pack, &p, loss).is_err());
        assert!(read(&pack, &p, "dynamic_young_modulus_longitudinal").is_err());
        assert!(read(&pack, &point(mc, 440.0), decay).is_err());
        assert!(read(&pack, &point(12.0, freq), decay).is_err());
    }
    // Brancheriau, Table 1 specimen 14440. Bandwidth and time decay have different definitions.
    let id = "mahogany-honduras-brancheriau2010";
    let pack = compile(
        &format!("data/matdb/seed-v1/{id}/manifest.tsv"),
        ["mahogany-honduras", "solid", id, "0"],
    );
    let at = |mode| {
        base()
            .with_quantity("relative_humidity", ratio, 0.65)
            .unwrap()
            .with_quantity("mode_number", ratio, mode)
            .unwrap()
    };
    for (key, value) in [
        (loss, 0.0064),
        ("decay_rate_over_frequency_flexure", 0.021),
        ("decay_rate_over_frequency_compression", 0.019),
    ] {
        assert!((read(&pack, &at(1.0), key).unwrap() - value).abs() < 1e-12);
        assert!(read(&pack, &at(2.0), key).is_err());
    }
}

#[test]
fn g2_vybris_torsion_and_bending_keep_separate_resonances() {
    use fs_material::{
        state_point::{
            MaterialPropertySelection::SingleClaimOnly, ScalarAdmissibility,
            ScalarPropertyRequirement, resolve_material_state_point,
        },
        visco::ModalLossFactor,
    };
    use fs_qty::{Dimensionless, Pressure, semantic::FrequencyConvention};
    let typed = |kind| QuantitySpec::semantic(SemanticType::new(kind, ValueForm::Static));
    let point = |hz| {
        QueryPoint::new()
            .with_quantity("T", typed(QuantityKind::AbsoluteTemperature), 293.15)
            .unwrap()
            .with_quantity(
                "relative_humidity",
                QuantitySpec::dimensional(Dimensionless::DIMS),
                0.65,
            )
            .unwrap()
            .with_quantity(
                "frequency",
                typed(QuantityKind::Frequency(FrequencyConvention::Cyclic)),
                hz,
            )
            .unwrap()
    };
    let bending = [
        "dynamic_young_modulus_longitudinal",
        "loss_factor_longitudinal",
    ];
    let shear = ["shear_modulus_lt", "loss_factor_shear_lt"];
    // Table 1, mean frequency (Hz), storage (GPa), equivalent velocity
    // coefficient = 2 pi f times the reported loss divided by 100.
    for (species, id, [l, lt]) in [
        (
            "maple-sycamore-wavy",
            "maple-sycamore-wavy-vybris-hu2020",
            [(293.48, 7.56, 20.09948), (58.17, 1.37, 5.59204)],
        ),
        (
            "spruce-norway",
            "spruce-norway-vybris-hu2020",
            [(352.09, 9.17, 18.80410), (51.54, 1.12, 4.50131)],
        ),
    ] {
        let pack = compile(
            &format!("data/matdb/seed-v1/{id}/manifest.tsv"),
            [species, "solid", id, "0"],
        );
        for (keys, (hz, gpa, c), other) in [(bending, l, lt.0), (shear, lt, l.0)] {
            let req = [(keys[0], Pressure::DIMS), (keys[1], Dimensionless::DIMS)].map(|(k, d)| {
                ScalarPropertyRequirement::try_new(k, d, ScalarAdmissibility::StrictlyPositive)
                    .unwrap()
            });
            let read =
                |f| resolve_material_state_point(pack.card(), &point(f), &req, SingleClaimOnly);
            let pair = read(hz).unwrap();
            let storage = pair.property(keys[0]).unwrap().value_si();
            let loss = pair.property(keys[1]).unwrap().value_si();
            assert!((storage * 1e-9 - gpa).abs() < 1e-9);
            let mode = ModalLossFactor::from_energy_share(loss, 1.).unwrap();
            assert!((mode.damping_per_s(core::f64::consts::TAU * hz) - c).abs() < 1e-5);
            for off in [other, hz.next_up(), 0.5 * (hz + other)] {
                assert!(read(off).is_err(), "{id} {keys:?} at {off} Hz");
            }
        }
    }
}

/// Spycher (2007), Eq. 8. Recover each 3 dB width from the plotted delta.
/// These are separate bending resonances, not matched-frequency tensor entries.
#[test]
fn g2_spycher_bandwidth_keeps_the_three_resonances_in_each_direction() {
    use fs_material::visco::ModalLossFactor;
    use fs_qty::{Dimensionless, semantic::FrequencyConvention};
    let typed = |kind| QuantitySpec::semantic(SemanticType::new(kind, ValueForm::Static));
    let scalar = QuantitySpec::dimensional(Dimensionless::DIMS);
    let base = QueryPoint::new()
        .with_quantity("T", typed(QuantityKind::AbsoluteTemperature), 295.15)
        .unwrap()
        .with_quantity("relative_humidity", scalar, 0.5)
        .unwrap();
    let load = |species: &str, id: &str| {
        compile(
            &format!("data/matdb/seed-v1/{id}/manifest.tsv"),
            [species, "solid", id, "0"],
        )
    };
    let maple = load("maple-sycamore", "maple-sycamore-bandwidth-spycher2007");
    let spruce = load("spruce-norway", "spruce-norway-bandwidth-spycher2007");
    for (pack, series, axial, radial) in [
        (
            &maple,
            None,
            [(473, 5.452), (1310, 17.413), (2555, 35.727)],
            [(402, 9.506), (1113, 28.243), (2171, 59.493)],
        ),
        (
            &spruce,
            Some(1.),
            [(736, 5.435), (2016, 19.733), (3874, 47.994)],
            [(256, 6.552), (706, 19.434), (1368, 37.248)],
        ),
        (
            &spruce,
            Some(2.),
            [(955, 6.767), (2608, 22.306), (4979, 70.479)],
            [(595, 11.063), (1533, 31.259), (2780, 58.173)],
        ),
    ] {
        let read = |name: &str, hz, group: Option<f64>| {
            let mut at = base
                .clone()
                .with_quantity(
                    "frequency",
                    typed(QuantityKind::Frequency(FrequencyConvention::Cyclic)),
                    hz,
                )
                .unwrap();
            if let Some(n) = group {
                at = at.with_quantity("chart_series", scalar, n).unwrap();
            }
            pack.card()
                .claims()
                .query(name, &at, SelectionPolicy::SingleClaimOnly)
                .map(|a| a.evidence.value.value)
        };
        let l = "logarithmic_decrement_longitudinal";
        let r = "logarithmic_decrement_radial";
        for (key, other, peaks) in [(l, r, axial), (r, l, radial)] {
            for (f, width) in peaks {
                let hz = f64::from(f);
                let delta = read(key, hz, series).unwrap();
                let mode =
                    ModalLossFactor::from_energy_share(delta / core::f64::consts::PI, 1.).unwrap();
                let tau = core::f64::consts::TAU;
                assert!((mode.damping_per_s(tau * hz) / tau - width).abs() < 0.00051);
                assert!(read(other, hz, series).is_err());
                assert!(read(key, hz.next_up(), series).is_err());
                if let Some(n) = series {
                    assert!(read(key, hz, Some(3. - n)).is_err());
                }
            }
        }
    }
}

/// Beuthe et al., Tables 6/8 and supplement Tables 1/2/5/6, before aging.
#[test]
fn g2_white_spruce_flexure_keeps_each_temperature_and_sample_group_together() {
    use fs_material::state_point::{
        MaterialPropertySelection, ScalarAdmissibility, ScalarPropertyRequirement,
        resolve_material_state_point,
    };
    use fs_qty::{Dimensionless, Pressure, semantic::FrequencyConvention};
    let keys = [
        "flexural_storage_modulus",
        "flexural_loss_modulus",
        "flexural_loss_tangent",
    ];
    let requirements = keys.map(|name| {
        let dims = if name == "flexural_loss_tangent" {
            Dimensionless::DIMS
        } else {
            Pressure::DIMS
        };
        ScalarPropertyRequirement::try_new(name, dims, ScalarAdmissibility::StrictlyPositive)
            .unwrap()
    });
    let typed = |kind| QuantitySpec::semantic(SemanticType::new(kind, ValueForm::Static));
    for (id, means) in [
        (
            "spruce-white-dma-hydro-baseline-beuthe2025",
            [
                [4762.70, 205.25, 0.043],
                [4591.20, 208.35, 0.045],
                [4468.00, 209.99, 0.047],
            ],
        ),
        (
            "spruce-white-dma-freeze-baseline-beuthe2025",
            [
                [5309.80, 262.94, 0.049],
                [5173.60, 266.41, 0.051],
                [5104.40, 267.05, 0.052],
            ],
        ),
    ] {
        let pack = compile(
            &format!("data/matdb/seed-v1/{id}/manifest.tsv"),
            ["spruce-white", "solid", id, "0"],
        );
        let resolve = |t, f| {
            let point = QueryPoint::new()
                .with_quantity("T", typed(QuantityKind::AbsoluteTemperature), t)
                .unwrap()
                .with_quantity(
                    "frequency",
                    typed(QuantityKind::Frequency(FrequencyConvention::Cyclic)),
                    f,
                )
                .unwrap();
            resolve_material_state_point(
                pack.card(),
                &point,
                &requirements,
                MaterialPropertySelection::SingleClaimOnly,
            )
        };
        for (kelvin, expected) in [283.15, 298.15, 308.15].into_iter().zip(means) {
            let state = resolve(kelvin, 1.0).unwrap();
            for (name, value) in keys.into_iter().zip(expected) {
                let (scale, tolerance) = if name == "flexural_loss_tangent" {
                    (1.0, 0.0005)
                } else {
                    (1e6, 0.005)
                };
                let measured = state.property(name).unwrap().value_si() / scale;
                assert!(
                    (measured - value).abs() < tolerance,
                    "{id} {kelvin} K {name}: {measured}"
                );
            }
        }
        assert!(resolve(293.15, 1.0).is_err());
        assert!(resolve(308.15_f64.next_up(), 1.0).is_err());
        assert!(resolve(298.15, 440.0).is_err());
    }
}

/// Fig. 4 is an apparatus test. It gives separate branches and no interpolation law.
#[test]
fn g2_renner_14_resolves_measured_loading_and_unloading_only() {
    use fs_matdb::PropertyValue;
    use fs_qty::{Force, Velocity};

    let pack = compile(
        "data/matdb/seed-v1/hammer-renner-14-felt-loops-stulov2005/manifest.tsv",
        ["felt", "solid", "renner-hammer-14", "0"],
    );
    let claims = pack.card().claims();
    let query = |name: &str, speed, u| {
        let point = QueryPoint::new()
            .with_quantity("compression", QuantitySpec::dimensional(Length::DIMS), u)
            .unwrap()
            .with_quantity(
                "strike_speed",
                QuantitySpec::dimensional(Velocity::DIMS),
                speed,
            )
            .unwrap();
        claims.query(name, &point, SelectionPolicy::SingleClaimOnly)
    };
    // Reading radii in digitization.tsv, in metres and newtons.
    let (du, df) = (13e-6, 0.85);
    for (speed, counts) in [(0.74, [8, 5]), (1.0, [7, 5]), (1.31, [7, 7])] {
        let [load, unload] = ["loading", "unloading"].map(|branch| {
            let name = format!("hammer_{branch}_force_apparatus_effective");
            let (_, claim) = claims
                .claims_for(&name)
                .into_iter()
                .find(|(_, c)| {
                    let (low, high) = c.validity.bounds()["strike_speed"];
                    (low..=high).contains(&speed)
                })
                .unwrap();
            let PropertyValue::Curve { knots, dims, .. } = &claim.value else {
                panic!("{name}")
            };
            assert_eq!(*dims, Force::DIMS);
            for &(u, f) in knots {
                let measured = query(&name, speed, u).unwrap().evidence.value.value;
                assert!(f > df && (measured - f).abs() < 0.00005);
            }
            for pair in knots.windows(2) {
                assert!(pair[1].0 - pair[0].0 > 2.0 * du);
                assert!(pair[1].1 - pair[0].1 > 2.0 * df);
            }
            assert!(query(&name, 0.9, knots[0].0).is_err());
            assert!(query(&name, speed, (knots[0].0 + knots[1].0) / 2.0).is_err());
            knots
        });
        assert_eq!([load.len(), unload.len()], counts);
        // Compare only overlapping spans. A loading point to the left
        // must exceed even the upper unloading force on the span.
        for span in unload
            .windows(2)
            .filter(|p| p[0].0 < load.last().unwrap().0)
        {
            let &(_, lower) = load.iter().rfind(|p| p.0 + 2.0 * du < span[0].0).unwrap();
            assert!(lower - span[1].1 > 2.0 * df, "{speed} m/s {span:?}");
        }
    }
}

/// Durur §3.2.2.2. Separate the outer (metal contact) and interior yarns.
/// Only a complete triplet at the same plate force and crossing count is used.
#[test]
fn g2_worsted_stack_recovers_interior_and_outer_thicknesses() {
    use fs_qty::{Dimensionless, Force};

    let id = "yarn-worsted-r42-durur2000";
    let pack = compile(
        &format!("data/matdb/seed-v1/{id}/manifest.tsv"),
        ["yarn-worsted", "solid", id, "0"],
    );
    let scalar = QuantitySpec::dimensional(Dimensionless::DIMS);
    // Table 3.3, inner and outer yarn thickness in hundredths of a mm.
    let mut count = 0;
    for (points, first, checks) in [
        (8., 1, [(1, 14., 15.), (4, 10., 13.), (9, 7., 12.)]),
        (18., 3, [(3, 16., 14.), (8, 12., 12.), (10, 11., 12.)]),
        (32., 3, [(3, 16., 16.), (7, 12., 14.), (10, 10., 13.)]),
    ] {
        let read = |layers, force, known| {
            let at = QueryPoint::new()
                .with_quantity("layer_count", scalar, layers)
                .unwrap()
                .with_quantity("intersection_count", scalar, points)
                .unwrap()
                .with_quantity("compression_rate_known", scalar, known)
                .unwrap()
                .with_quantity("yarn_tension_known", scalar, 0.)
                .unwrap()
                .with_quantity(
                    "normal_force",
                    QuantitySpec::dimensional(Force::DIMS),
                    force,
                )
                .unwrap();
            pack.card()
                .claims()
                .query(
                    "compressed_stack_thickness",
                    &at,
                    SelectionPolicy::SingleClaimOnly,
                )
                .map(|a| a.evidence.value.value * 1e5)
        };
        let mut last = [f64::INFINITY; 3];
        for (i, grams) in [
            1305, 1555, 1805, 2305, 2805, 3305, 3805, 4305, 4805, 5305, 5805,
        ]
        .into_iter()
        .enumerate()
        {
            // Exact table mass in tenths of a gram times conventional g.
            let force = (f64::from(grams) * 980665.) / 1e9;
            for (j, layers) in [2., 3., 6.].into_iter().enumerate() {
                let result = read(layers, force, 0.);
                if layers == 6. && i < first {
                    assert!(result.is_err());
                    continue;
                }
                let t = result.unwrap();
                assert!(t > 0. && t <= last[j]);
                last[j] = t;
                count += 1;
            }
            if let Some(&(_, x, y)) = checks.iter().find(|&&(k, _, _)| k == i) {
                // Least squares t(n) = (n-2)x + 2y for n = 2,3,6. Half
                // a printed unit in each input and in the final rounding.
                let [a, b, c] = last;
                assert!(((7. * c - 2. * b - 5. * a) / 26. - x).abs() <= 0.5 + 7. / 26.);
                assert!(((17. * a + 12. * b - 3. * c) / 52. - y).abs() <= 0.5 + 16. / 52.);
            }
        }
        assert!(read(2., 1.279767825, 1.).is_err());
        assert!(read(2., 1.28, 0.).is_err());
        assert!(read(4., 1.279767825, 0.).is_err());
    }
    assert_eq!(count, 92);
}

/// Masoudi & McPhee, Figs. 6–7. Conditional work per initial volume for
/// fixed area and conserved fiber volume. The rate is unknown on both paths.
#[test]
fn g2_wool_felt_pressure_cycles_bound_work_without_a_speed_or_interpolation_law() {
    use fs_matdb::PropertyValue;
    use fs_qty::{Dimensionless, Pressure};

    let scalar = QuantitySpec::dimensional(Dimensionless::DIMS);
    for (grade, v0, turn, peak, dv, counts, upper) in [
        ("hammer", 0.389, 0.45429, 309700., 0.00003, [53, 27], 5200.),
        ("red", 0.086, 0.10792, 380700., 0.000015, [51, 26], 7400.),
    ] {
        let id = format!("felt-{grade}-masoudi2016");
        let pack = compile(
            &format!("data/matdb/seed-v1/{id}/manifest.tsv"),
            ["felt-wool", "solid", &id, "0"],
        );
        let claims = pack.card().claims();
        let [load, recover] = ["loading", "unloading"].map(|branch| {
            let name = format!("felt_{branch}_pressure");
            let query = |v, known| {
                let at = QueryPoint::new()
                    .with_quantity("fiber_volume_fraction", scalar, v)
                    .unwrap()
                    .with_quantity("compression_rate_known", scalar, known)
                    .unwrap();
                claims.query(&name, &at, SelectionPolicy::SingleClaimOnly)
            };
            let (_, claim) = claims.claims_for(&name).into_iter().next().unwrap();
            let PropertyValue::Curve { knots, dims, .. } = &claim.value else {
                panic!("{name}")
            };
            assert_eq!(*dims, Pressure::DIMS);
            assert_eq!(knots[0], (v0, 0.));
            assert_eq!(knots.last(), Some(&(turn, peak)));
            assert!(query(turn, 1.).is_err());
            for &(v, p) in knots {
                assert_eq!(query(v, 0.).unwrap().evidence.value.value, p);
            }
            // Monotone lower/upper sums in engineering compression 1 − v0/v.
            let (mut low, mut high) = (0., 0.);
            for pair in knots.windows(2) {
                let [(a, p), (b, q)] = [pair[0], pair[1]];
                assert!(a < b && p < q);
                assert!(query((a + b) / 2., 0.).is_err());
                let de = v0 * (1. / a - 1. / b);
                low += de * p;
                high += de * q;
            }
            // At fixed nominal v0, the coefficients of the strain errors
            // telescope to at most twice the peak pressure in absolute sum.
            let margin = 2. * (peak + 250.) * dv / (v0 - dv) + 250. * (1. - v0 / turn);
            (knots.len(), low - margin, high + margin)
        });
        assert_eq!([load.0, recover.0], counts);
        assert!(load.1 - recover.2 > 2300. && load.2 - recover.1 < upper);
    }
}

#[test]
fn g2_chokla_felt_separates_sheet_density_from_the_gauge_cycle() {
    use fs_qty::Time;
    let id = "felt-wool-chokla-shakyawar2007";
    let pack = compile(
        &format!("data/matdb/seed-v1/{id}/manifest.tsv"),
        ["felt-wool-chokla", "solid", id, "0"],
    );
    let claims = pack.card().claims();
    let read = |property: &str, point: &QueryPoint| {
        claims
            .query(property, point, SelectionPolicy::SingleClaimOnly)
            .map(|v| v.evidence.value.value)
    };
    let sheet = QueryPoint::new();
    // Part I Fig. 4 establishes g/m² for the mass in Part II Table 1.
    let areal = read("areal_density", &sheet).unwrap();
    assert!((areal - 0.828).abs() < 1e-12);
    let plotted = read("density", &sheet).unwrap();
    let implied = areal / read("nominal_thickness", &sheet).unwrap();
    assert!((plotted - 186.0).abs() < 3.0);
    assert!((implied - 180.8).abs() < 0.05);
    // These independent readings differ by less than one 0.01 g/cm³ tick.
    assert!((plotted - implied).abs() < 10.0);

    let pressure =
        QuantitySpec::semantic(SemanticType::new(QuantityKind::Pressure, ValueForm::Static));
    let at = |peak, seconds| {
        QueryPoint::new()
            .with_quantity("preload_pressure", pressure, 1_725.970_4)
            .unwrap()
            .with_quantity("peak_pressure", pressure, peak)
            .unwrap()
            .with_quantity("hold_time", QuantitySpec::dimensional(Time::DIMS), seconds)
            .unwrap()
    };
    let peak = 82_768.126_f64;
    for (key, value) in [
        ("compression_fraction_at_peak", 0.201),
        ("compression_recovery_area_ratio", 0.46),
    ] {
        assert!((read(key, &at(peak, 30.)).unwrap() - value).abs() < 1e-12);
        assert!(read(key, &sheet).is_err());
        assert!(read(key, &at(peak.next_up(), 30.)).is_err());
        assert!(read(key, &at(peak, 0.2)).is_err());
    }
    assert!(read("hammer_loading_force_apparatus_effective", &at(peak, 30.0)).is_err());
}

#[test]
fn g2_rubber_coupons_resolve_each_load_path_only_at_its_measured_rate() {
    use fs_qty::{Dimensionless, Frequency, Time};

    // Terminal readings in MPa, high rate first (Figs. 4–7). The article
    // plots positive magnitudes on both sides of the cycle.
    for (compound, radius, terminal, rates) in [
        ("nr50", 0.030, [1.543, 1.579], [-2.23e-6, -2.52e-6]),
        ("nr60", 0.060, [2.900, 2.870], [-5.88e-6, -6.19e-6]),
    ] {
        let id = format!("natural-rubber-{compound}-compression-kayaci2025");
        let pack = compile(
            &format!("data/matdb/seed-v1/{id}/manifest.tsv"),
            ["natural-rubber", "solid", compound, "0"],
        );
        let stress = |branch: &str, rate, strain| {
            let point = QueryPoint::new()
                .with_quantity(
                    "compression_rate",
                    QuantitySpec::dimensional(Frequency::DIMS),
                    rate,
                )
                .unwrap()
                .with_quantity(
                    "true_compression_strain",
                    QuantitySpec::dimensional(Dimensionless::DIMS),
                    strain,
                )
                .unwrap();
            pack.card()
                .claims()
                .query(
                    &format!("{branch}_true_compressive_stress"),
                    &point,
                    SelectionPolicy::SingleClaimOnly,
                )
                .map(|answer| answer.evidence.value.value * 1e-6)
        };
        for (rate, expected) in [0.0553, 0.0221].into_iter().zip(terminal) {
            let mut previous = [0.0; 2];
            for i in 1..=12 {
                let strain = f64::from(i) / 20.0;
                let pair = ["loading", "unloading"].map(|b| stress(b, rate, strain).unwrap());
                assert!(pair[0] > previous[0] && pair[1] > previous[1]);
                assert!(
                    pair[0] - pair[1] > 2.0 * radius,
                    "{id} {rate} {strain} {pair:?}"
                );
                previous = pair;
            }
            assert!((previous[0] - expected).abs() < 1e-10);
            assert!(stress("loading", rate, 0.325).is_err());
        }
        assert!(stress("loading", 0.04, 0.3).is_err());
        assert!(stress("unloading", 0.0553, 0.65).is_err());

        // Same specimens, independent compression holds. Check the strain
        // selection and retained fraction against Eq. 2 and Table 7.
        let held = |strain, seconds| {
            let point = QueryPoint::new()
                .with_quantity(
                    "true_compression_strain",
                    QuantitySpec::dimensional(Dimensionless::DIMS),
                    strain,
                )
                .unwrap()
                .with_quantity("hold_time", QuantitySpec::dimensional(Time::DIMS), seconds)
                .unwrap();
            pack.card()
                .claims()
                .query(
                    "normalized_compressive_load",
                    &point,
                    SelectionPolicy::SingleClaimOnly,
                )
                .map(|answer| answer.evidence.value.value)
        };
        for (strain, rate) in [0.2, 0.3].into_iter().zip(rates) {
            let start = held(strain, 1000.0).unwrap();
            let end = held(strain, 3600.0).unwrap();
            assert!((0.0..1.0).contains(&start) && end < start);
            assert!((end - start - rate * 2600.0).abs() <= 0.00005);
        }
        assert!(held(0.25, 1000.0).is_err());
        assert!(held(0.2, 100.0).is_err());
    }
}

#[test]
fn g2_silicone_strip_pairs_measured_storage_loss_and_damping() {
    use fs_matdb::{ClaimSet, MaterialCard, PropertyValue};
    use fs_material::state_point::{
        MaterialPropertySelection, ScalarAdmissibility, ScalarPropertyRequirement,
        resolve_material_state_point,
    };
    use fs_material::visco::ModalLossFactor;
    use fs_qty::{Dimensionless, Pressure, semantic::FrequencyConvention};
    let id = "silicone-rubber-strip-dma-liu2023";
    let pack = compile(
        &format!("data/matdb/seed-v1/{id}/manifest.tsv"),
        ["silicone-rubber", "solid", id, "0"],
    );
    let card = pack.card();
    let claims = card.claims();
    let names = [
        "dma_storage_modulus",
        "dma_loss_modulus",
        "dma_loss_tangent",
    ];
    let required = names.map(|name| {
        let dims = if name == "dma_loss_tangent" {
            Dimensionless::DIMS
        } else {
            Pressure::DIMS
        };
        ScalarPropertyRequirement::try_new(name, dims, ScalarAdmissibility::StrictlyPositive)
            .unwrap()
    });
    let resolve = |source: &MaterialCard, t, f| {
        let typed = |kind| QuantitySpec::semantic(SemanticType::new(kind, ValueForm::Static));
        let point = QueryPoint::new()
            .with_quantity("T", typed(QuantityKind::AbsoluteTemperature), t)
            .unwrap()
            .with_quantity(
                "frequency",
                typed(QuantityKind::Frequency(FrequencyConvention::Cyclic)),
                f,
            )
            .unwrap();
        resolve_material_state_point(
            source,
            &point,
            &required,
            MaterialPropertySelection::SingleClaimOnly,
        )
        .map(|s| names.map(|key| s.property(key).unwrap().value_si()))
    };
    let storage = claims.claims_for("dma_storage_modulus");
    assert_eq!(storage.len(), 4);
    for (_, claim) in storage {
        let (t, upper) = claim.validity.bounds()["T"];
        assert!((upper - t).abs() < 1e-12);
        let PropertyValue::Curve { knots, .. } = &claim.value else {
            panic!("expected a frequency sweep")
        };
        assert_eq!(knots.len(), 23);
        for &(f, _) in knots {
            let [storage, loss, tangent] = resolve(card, t, f).unwrap();
            // Unit energy share for the strip alone. The independent E''/E'
            // readings in Figs. 5a and 6a check the damping from Fig. 7a.
            let mode = ModalLossFactor::from_energy_share(tangent, 1.0).unwrap();
            let omega = std::f64::consts::TAU * f;
            let damping = mode.damping_per_s(omega);
            assert!(
                (damping - omega * loss / storage).abs() < 0.001 * omega,
                "{t} K, {f} Hz"
            );
        }
        assert!(resolve(card, t, 70.0_f64.next_up()).is_err());
    }
    for (t, mpa) in [
        (283.15, 9.34),
        (293.15, 8.65),
        (298.15, 8.31),
        (308.15, 8.08),
    ] {
        assert!((resolve(card, t, 1.0).unwrap()[0] * 1e-6 - mpa).abs() < 0.005);
    }
    for (t, f) in [(295.15, 1.0), (293.15, 1.1), (293.15, 440.0)] {
        assert!(resolve(card, t, f).is_err());
    }
    // An adjacent temperature cannot supply a missing member of a triple.
    for name in names {
        let (missing, row) = claims.claims_for(name)[0];
        let t = row.validity.bounds()["T"].0;
        let mut partial = ClaimSet::new();
        for id in claims.observation_ids() {
            partial
                .register_observation(claims.observation(id).unwrap().clone())
                .unwrap();
        }
        for (id, claim) in claims.claims_ordered() {
            if id != missing {
                partial.insert_claim(claim.clone()).unwrap();
            }
        }
        let partial = MaterialCard::assemble(card.id().clone(), partial, vec![]).unwrap();
        assert!(resolve(&partial, t, 1.0).is_err(), "{name} at {t} K");
    }
}

/// Room temperature on the typed `T` axis and one wire diameter [m].
fn at(diameter_m: f64) -> QueryPoint {
    let temperature = QuantitySpec::semantic(SemanticType::new(
        QuantityKind::AbsoluteTemperature,
        ValueForm::Static,
    ));
    QueryPoint::new()
        .with_quantity("T", temperature, 293.15)
        .and_then(|point| {
            point.with_quantity(
                "wire_diameter",
                QuantitySpec::dimensional(Length::DIMS),
                diameter_m,
            )
        })
        .expect("query point")
}

/// A printed row in MPa as the pack stores it: to four decimals.
fn stored_mpa(ksi: f64) -> f64 {
    (ksi * MPA_PER_KSI * 1e4).round() / 1e4
}

#[test]
fn qq_w_470b_strength_is_answered_per_diameter_inside_its_rows_only() {
    let pack = compile(QQ_W_470B, ["steel", "solid", "qq-w-470b-minimum", "0"]);
    let claims = pack.card().claims();
    let query = |diameter_mm: f64| {
        claims.query(
            "minimum_tensile_strength",
            &at(diameter_mm * 1e-3),
            SelectionPolicy::SingleClaimOnly,
        )
    };

    // A tabulated row: 0.040 in, 315 thousand p.s.i.
    let row = query(0.040 * MM_PER_IN).expect("tabulated row");
    assert_eq!(row.evidence.value.value, stored_mpa(315.0) * 1e6);
    assert!(
        matches!(
            row.receipt.decision,
            EvaluationDecision::ExactTabulated { .. }
        ),
        "{:?}",
        row.receipt.decision
    );

    // The Model D's thickest plain core (key 41, 1.117 mm) lies between 0.042 in (313) and
    // 0.045 in (309): the declared linear rule, between exactly those two rows.
    let (x0, x1) = (0.042 * MM_PER_IN, 0.045 * MM_PER_IN);
    let (y0, y1) = (stored_mpa(313.0), stored_mpa(309.0));
    let diameter = 1.117;
    let expected = (y0 + (y1 - y0) * (diameter - x0) / (x1 - x0)) * 1e6;
    let inside = query(diameter).expect("between rows");
    assert!(
        (inside.evidence.value.value / expected - 1.0).abs() < 1e-12,
        "{} vs {expected}",
        inside.evidence.value.value
    );
    match inside.receipt.decision {
        EvaluationDecision::LinearInside { x_lo, x_hi } => {
            assert!((x_lo - x0 * 1e-3).abs() < 1e-15 && (x_hi - x1 * 1e-3).abs() < 1e-15);
        }
        other => panic!("expected a linear interpolation, got {other:?}"),
    }

    // Outside the transcribed rows (0.508-2.413 mm) nothing is claimed: refused, never extrapolated.
    for diameter in [0.4, 2.6] {
        let refused = query(diameter).expect_err("outside the transcribed rows");
        assert!(
            matches!(
                refused,
                MatDbError::NoClaimInDomain { .. } | MatDbError::OutsideKnotSpan { .. }
            ),
            "{diameter} mm: {refused:?}"
        );
    }
}
