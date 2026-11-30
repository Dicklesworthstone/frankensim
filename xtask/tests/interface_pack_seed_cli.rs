//! G3 CLI conformance for the committed source-bound interface seed packs.

#![deny(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use fs_matdb::{
    InterpolationPolicy, MatDbError, MaterialAnswer, NormalizedInterfacePack, PropertyValue,
    QueryPoint, SelectionPolicy, UncertaintyModel,
};
use fs_material::electrical_interface::{
    ELECTRICAL_CONTACT_RESISTANCE_DIMS, ELECTRICAL_CONTACT_RESISTANCE_PROPERTY,
    resolve_electrical_interface_state,
};
use fs_material::state_point::{
    MaterialPropertySelection, ScalarAdmissibility, ScalarPropertyRequirement,
    resolve_interface_state_point,
};
use fs_qty::Dims;

const INTERFACE_COMPILER_ID: &str = "frankensim-matdb-interface-pack-compiler-v1";
const DRY_52100_MANIFEST: &str = "data/matdb/seed-v1/nasa-52100-dry-air-interface/manifest.tsv";
const GREASED_52100_MANIFEST: &str =
    "data/matdb/seed-v1/nasa-52100-gxl320a-vacuum-interface/manifest.tsv";
const JOURNAL_4340_BRONZE_MANIFEST: &str =
    "data/matdb/seed-v1/nasa-tn-d-2223-4340-high-lead-bronze-journal/manifest.tsv";
const CARBON_PTFE_CR_ROD_MANIFEST: &str =
    "data/matdb/seed-v1/zhang-2021-carbon-ptfe-cr-piston-rod/manifest.tsv";
const PTFE_CF10_STEEL_BORE_MANIFEST: &str =
    "data/matdb/seed-v1/deaconescu-2020-ptfe-cf10-steel-bore-interface/manifest.tsv";
const MAHLE_PTFE_NICKEL_SIC_COATED_BORE_MANIFEST: &str =
    "data/matdb/seed-v1/mahle-wo2019072721-ptfe-nickel-sic-coated-bore-interface/manifest.tsv";
const A2017_LLC_RA005_MANIFEST: &str =
    "data/matdb/seed-v1/yilmaz-2026-a2017-seiken-llc-ra005-wetting/manifest.tsv";
const A2017_LLC_RA3_MANIFEST: &str =
    "data/matdb/seed-v1/yilmaz-2026-a2017-seiken-llc-ra3-wetting/manifest.tsv";
/// One installed grease joint of Chang and Hernandez (TFAWS 2026, NTRS 20260008001).
struct GreaseJoint {
    pack_id: &'static str,
    grease: &'static str,
    /// Mean joint resistance [m^2 K/W].
    resistance: f64,
    /// Span of the case mean temperatures [K].
    kelvin: (f64, f64),
    /// Applied bondline thickness [m].
    thickness_m: f64,
}
const CHANG_2026_SS304_GREASE_JOINTS: [GreaseJoint; 4] = [
    GreaseJoint {
        pack_id: "chang-2026-ss304-braycote601ef-vacuum-interface",
        grease: "Braycote 601EF",
        resistance: 6.624e-4,
        kelvin: (320.65, 334.45),
        thickness_m: 128e-6,
    },
    GreaseJoint {
        pack_id: "chang-2026-ss304-braycote601ef-ambient-interface",
        grease: "Braycote 601EF",
        resistance: 6.930e-4,
        kelvin: (302.05, 315.65),
        thickness_m: 128e-6,
    },
    GreaseJoint {
        pack_id: "chang-2026-ss304-krytox-lvp-vacuum-interface",
        grease: "Krytox LVP",
        resistance: 4.196e-4,
        kelvin: (319.15, 331.85),
        thickness_m: 50.5e-6,
    },
    GreaseJoint {
        pack_id: "chang-2026-ss304-krytox-lvp-ambient-interface",
        grease: "Krytox LVP",
        resistance: 4.310e-4,
        kelvin: (299.95, 313.15),
        thickness_m: 50.5e-6,
    },
];
/// One rising-load branch of a bare metal joint in vacuum, Atkins (NASA-TM-X-56300, 1964).
struct AtkinsJoint {
    pack_id: &'static str,
    /// The material both faces name.
    chemistry: &'static str,
    texture_frames: (&'static str, &'static str),
    /// Source Table II rows: apparent pressure [kN/m^2] and printed h_c [W/(m^2 C)].
    printed: [(u32, u32); 6],
    /// Span of the interface temperatures T1 and T2 over those rows [K].
    kelvin: (f64, f64),
    /// Resistance at 1 MPa, linear between the two bracketing rows [m^2 K/W].
    at_one_megapascal: f64,
}
const ATKINS_1964_BARE_VACUUM_JOINTS: [AtkinsJoint; 6] = [
    AtkinsJoint {
        pack_id: "atkins-1964-al6061t6-lathe-0p30um-vacuum-interface",
        chemistry: "6061-T6 aluminum alloy",
        texture_frames: ("atkins-1964-sample-13-face", "atkins-1964-sample-14-face"),
        printed: [
            (70, 1556),
            (313, 3164),
            (1123, 4408),
            (2191, 5419),
            (5208, 15773),
            (7696, 32314),
        ],
        kelvin: (289.35, 305.85),
        at_one_megapascal: 2.404_051_851_851_851_8e-4,
    },
    AtkinsJoint {
        pack_id: "atkins-1964-al6061t6-lathe-1p4um-vacuum-interface",
        chemistry: "6061-T6 aluminum alloy",
        texture_frames: ("atkins-1964-sample-15-face", "atkins-1964-sample-16-face"),
        printed: [
            (131, 1999),
            (219, 3431),
            (1095, 5282),
            (2193, 8071),
            (5465, 17244),
            (7873, 28712),
        ],
        kelvin: (305.45, 322.95),
        at_one_megapascal: 2.003_968_264_840_182_5e-4,
    },
    AtkinsJoint {
        pack_id: "atkins-1964-ofhc-copper-lathe-0p20um-vacuum-interface",
        chemistry: "OFHC copper (oxygen-free high-conductivity, electrical grade)",
        texture_frames: ("atkins-1964-sample-25-face", "atkins-1964-sample-26-face"),
        printed: [
            (65, 6708),
            (220, 7448),
            (1095, 9270),
            (2280, 10099),
            (5560, 12507),
            (7696, 14171),
        ],
        kelvin: (317.25, 325.55),
        at_one_megapascal: 1.107_352e-4,
    },
    AtkinsJoint {
        pack_id: "atkins-1964-ss304-ground-1p2um-vacuum-interface",
        chemistry: "Type 304 stainless steel (SS304)",
        texture_frames: ("atkins-1964-sample-3-face", "atkins-1964-sample-4-face"),
        printed: [
            (66, 210),
            (220, 284),
            (1164, 471),
            (2225, 698),
            (5973, 1704),
            (7696, 2118),
        ],
        kelvin: (292.45, 302.45),
        at_one_megapascal: 2.365_972_881_355_932_3e-3,
    },
    AtkinsJoint {
        pack_id: "atkins-1964-az31b-lathe-0p30um-vacuum-interface",
        chemistry: "AZ31B magnesium alloy",
        texture_frames: ("atkins-1964-sample-7-face", "atkins-1964-sample-8-face"),
        printed: [
            (65, 1073),
            (219, 1988),
            (1096, 4066),
            (2116, 7304),
            (5461, 15069),
            (7785, 27451),
        ],
        kelvin: (303.25, 317.45),
        at_one_megapascal: 2.740_810_262_257_696e-4,
    },
    AtkinsJoint {
        pack_id: "atkins-1964-az31b-lathe-1p4um-vacuum-interface",
        chemistry: "AZ31B magnesium alloy",
        texture_frames: ("atkins-1964-sample-9-face", "atkins-1964-sample-10-face"),
        printed: [
            (110, 3868),
            (220, 5061),
            (1195, 10979),
            (2280, 20607),
            (5133, 34171),
            (7696, 38596),
        ],
        kelvin: (301.45, 316.85),
        at_one_megapascal: 1.123_844e-4,
    },
];
/// The resistance property the conduction solve and its `tim` joint binding resolve.
const CONTACT_RESISTANCE_PROPERTY: &str = "area-specific-thermal-contact-resistance";
static NEXT_FIXTURE: AtomicU64 = AtomicU64::new(0);

fn workspace_path(relative: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("xtask has a workspace parent")
        .join(relative)
}

fn fixture_dir() -> PathBuf {
    loop {
        let sequence = NEXT_FIXTURE.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "frankensim-interface-seed-cli-test-{}-{sequence}",
            std::process::id()
        ));
        match fs::create_dir(&path) {
            Ok(()) => return path,
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(error) => panic!("unique fixture directory: {error}"),
        }
    }
}

fn run_compiler(manifest: &Path, output: &Path) -> Output {
    let workspace = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("xtask has a workspace parent");
    Command::new(env!("CARGO_BIN_EXE_xtask"))
        .arg("matdb-pack")
        .arg("--manifest")
        .arg(manifest)
        .arg("--out")
        .arg(output)
        .env("CARGO_WORKSPACE_DIR", workspace)
        .output()
        .expect("run xtask matdb-pack")
}

fn compile_twice(manifest: &str) -> (NormalizedInterfacePack, String) {
    let directory = fixture_dir();
    let first_path = directory.join("first.fsintpk");
    let second_path = directory.join("second.fsintpk");
    let manifest = workspace_path(manifest);

    let first = run_compiler(&manifest, &first_path);
    let second = run_compiler(&manifest, &second_path);
    assert!(
        first.status.success(),
        "first interface-seed compilation failed: {}",
        String::from_utf8_lossy(&first.stderr)
    );
    assert!(
        second.status.success(),
        "second interface-seed compilation failed: {}",
        String::from_utf8_lossy(&second.stderr)
    );
    assert_eq!(first.stdout, second.stdout, "decision stream moved");

    let decisions = String::from_utf8(first.stdout).expect("decision stream is UTF-8");
    let expected_prefix =
        format!("{{\"check\":\"matdb-pack\",\"compiler\":\"{INTERFACE_COMPILER_ID}\",");
    assert!(!decisions.is_empty(), "compiler emitted no decisions");
    assert!(
        decisions
            .lines()
            .all(|row| row.starts_with(&expected_prefix)),
        "decision row used the wrong compiler identity:\n{decisions}"
    );
    assert!(decisions.contains("\"reason_code\":\"runtime_interface_pack_self_verified\""));

    let first_bytes = fs::read(first_path).expect("read first interface seed pack");
    let second_bytes = fs::read(second_path).expect("read second interface seed pack");
    assert_eq!(first_bytes, second_bytes, "published interface bytes moved");
    assert_eq!(&first_bytes[..8], b"FSINTPK\0");

    let decoded = NormalizedInterfacePack::from_bytes(&first_bytes)
        .expect("compiler output re-admits at runtime");
    NormalizedInterfacePack::from_bytes_verified(decoded.content_hash(), &first_bytes)
        .expect("externally pinned interface bytes re-admit");
    assert_eq!(decoded.compiler(), INTERFACE_COMPILER_ID);
    assert!(decoded.card().models().is_empty(), "v1 carries no models");
    (decoded, decisions)
}

fn scalar(pack: &NormalizedInterfacePack, property: &str) -> f64 {
    let claims = pack.card().claims_for(property);
    assert_eq!(claims.len(), 1, "expected one {property} claim");
    let claim = claims[0].1;
    let PropertyValue::Scalar { value, .. } = &claim.value else {
        panic!("{property} was not scalar");
    };
    assert_eq!(claim.uncertainty, UncertaintyModel::Unstated);
    *value
}

#[test]
fn g3_cli_compiles_committed_nasa_52100_dry_air_interface() {
    let (pack, decisions) = compile_twice(DRY_52100_MANIFEST);

    assert_eq!(
        pack.pack_id(),
        "nasa-20150020881-aisi-52100-dry-air-sliding-interface"
    );
    assert_eq!(
        pack.card().surface_a().material.chemistry,
        "SAE 52100 source-Table-1 composition"
    );
    assert_eq!(
        pack.card().surface_b().material.chemistry,
        "SAE 52100 source-Table-1 composition"
    );
    assert_ne!(
        pack.card().surface_a().texture_frame,
        pack.card().surface_b().texture_frame,
        "ordered rider and disk surfaces collapsed"
    );
    assert_eq!(pack.card().medium(), "dry-unlubricated-contact");
    assert_eq!(pack.card().third_body(), None);
    assert_eq!(pack.card().environment(), "air-at-760-mmHg");
    assert_eq!(pack.card().history(), "fresh-specimens-one-hour-run");
    assert_eq!(pack.claims_pack().claims().claim_count(), 1);
    assert_eq!(
        scalar(&pack, "kinetic-friction-coefficient").to_bits(),
        0.45f64.to_bits()
    );

    let claim = pack.card().claims_for("kinetic-friction-coefficient")[0].1;
    for (axis, value) in [
        ("temperature", 297.038_888_888_888_9),
        ("ambient_pressure", 101_325.0),
        ("sliding_speed", 1.981_2),
        ("normal_force", 9.806_65),
        ("test_duration", 3_600.0),
        ("rider_radius", 0.004_762_5),
        ("disk_diameter", 0.050_8),
        ("source_atmosphere_air", 1.0),
    ] {
        assert_eq!(claim.validity.bound(axis), Some((value, value)));
    }
    assert_eq!(claim.validity.bounds().len(), 8);
    for refused_property in [
        "static-friction-coefficient",
        "wear-rate",
        "transferable-friction-law",
    ] {
        assert!(
            pack.card().claims_for(refused_property).is_empty(),
            "dry source crossed the {refused_property} no-claim boundary"
        );
    }
    assert!(decisions.contains("\"reason_code\":\"interface_context_admitted\""));
}

#[test]
fn g3_cli_compiles_committed_nasa_52100_gxl320a_vacuum_interface() {
    let (pack, decisions) = compile_twice(GREASED_52100_MANIFEST);

    assert_eq!(
        pack.pack_id(),
        "nasa-tm-1999-209064-aisi-52100-gxl320a-vacuum-interface"
    );
    assert_eq!(
        pack.card().surface_a().material.chemistry,
        "AISI 52100 chrome bearing steel"
    );
    assert_eq!(
        pack.card().surface_b().material.chemistry,
        "AISI 52100 chrome bearing steel"
    );
    assert_ne!(
        pack.card().surface_a().texture_frame,
        pack.card().surface_b().texture_frame,
        "rotating and stationary ball roles collapsed"
    );
    assert_eq!(pack.card().medium(), "boundary-lubricated-contact");
    assert_eq!(pack.card().third_body(), Some("GXL-320A-base-grease"));
    assert_eq!(pack.card().environment(), "vacuum-below-6.7e-4-Pa");
    assert_eq!(
        pack.card().history(),
        "four-hour-test-with-hourly-wear-measurements"
    );
    assert_eq!(pack.claims_pack().claims().claim_count(), 3);
    assert_eq!(
        scalar(&pack, "kinetic-friction-coefficient").to_bits(),
        0.11f64.to_bits()
    );
    assert_eq!(
        scalar(&pack, "kinetic-friction-coefficient-observed-minimum").to_bits(),
        0.09f64.to_bits()
    );
    assert_eq!(
        scalar(&pack, "kinetic-friction-coefficient-observed-maximum").to_bits(),
        0.23f64.to_bits()
    );

    for property in [
        "kinetic-friction-coefficient",
        "kinetic-friction-coefficient-observed-minimum",
        "kinetic-friction-coefficient-observed-maximum",
    ] {
        let claim = pack.card().claims_for(property)[0].1;
        for (axis, value) in [
            ("normal_force", 200.0),
            ("sliding_speed", 0.028_8),
            ("initial_hertz_mean_stress", 3_500_000_000.0),
            ("test_duration", 14_400.0),
            ("number_of_runs", 4.0),
            ("ball_diameter", 0.009_5),
            ("source_temperature_approximately_23c", 1.0),
            ("source_pressure_less_than_6.7e-4_pa", 1.0),
        ] {
            assert_eq!(claim.validity.bound(axis), Some((value, value)));
        }
        assert_eq!(claim.validity.bounds().len(), 8);
    }
    for refused_property in ["wear-rate", "friction-law", "bearing-life"] {
        assert!(
            pack.card().claims_for(refused_property).is_empty(),
            "greased source crossed the {refused_property} no-claim boundary"
        );
    }
    assert!(decisions.contains("\"reason_code\":\"interface_context_admitted\""));
}

#[test]
fn g3_cli_compiles_committed_nasa_4340_high_lead_bronze_journal_interface() {
    let (pack, decisions) = compile_twice(JOURNAL_4340_BRONZE_MANIFEST);

    assert_eq!(
        pack.pack_id(),
        "nasa-tn-d-2223-sae-4340-high-lead-bronze-hexane-journal-interface"
    );
    assert_eq!(pack.card().surface_a().material.chemistry, "SAE 4340 steel");
    assert_eq!(
        pack.card().surface_b().material.chemistry,
        "high-lead bearing bronze 70wt%Cu-26wt%Pb-4wt%Sn"
    );
    assert_eq!(pack.card().medium(), "hexane");
    assert_eq!(pack.card().third_body(), None);
    assert_eq!(
        pack.card().environment(),
        "source-surrounding-environment-unstated"
    );
    assert_eq!(
        pack.card().history(),
        "table-I-220-psi-screening-run-test-objective-attained"
    );
    assert_eq!(pack.claims_pack().claims().claim_count(), 1);
    assert_eq!(
        scalar(&pack, "maximum-demonstrated-unit-bearing-load").to_bits(),
        1_516_846.604_497_039_5f64.to_bits()
    );

    let claim = pack
        .card()
        .claims_for("maximum-demonstrated-unit-bearing-load")[0]
        .1;
    for (axis, bounds) in [
        ("journal_rotation_frequency", (250.0, 250.0)),
        ("journal_surface_speed", (32.613_6, 32.613_6)),
        ("time_at_maximum_speed_and_load", (1_800.0, 1_800.0)),
        ("total_test_time", (5_400.0, 5_400.0)),
        ("bearing_inside_diameter", (0.038_1, 0.038_1)),
        ("bearing_length", (0.038_1, 0.038_1)),
        (
            "room_temperature_diametral_clearance",
            (0.000_038_1, 0.000_038_1),
        ),
        ("journal_surface_finish_rms", (0.000_000_127, 0.000_000_254)),
        (
            "hexane_inlet_gauge_pressure",
            (68_947.572_931_683_61, 68_947.572_931_683_61),
        ),
        ("hexane_inlet_hole_diameter", (0.003_175, 0.003_175)),
        (
            "hexane_dynamic_viscosity_at_source_reference_temperature",
            (0.000_296_474_563_606_239, 0.000_296_474_563_606_239),
        ),
        (
            "hexane_viscosity_reference_temperature",
            (297.038_888_888_888_9, 297.038_888_888_888_9),
        ),
        ("source_groove_type_figure_2a", (1.0, 1.0)),
    ] {
        assert_eq!(claim.validity.bound(axis), Some(bounds));
    }
    assert_eq!(claim.validity.bounds().len(), 13);
    for refused_property in [
        "kinetic-friction-coefficient",
        "wear-rate",
        "design-allowable-bearing-load",
        "transferable-journal-bearing-law",
    ] {
        assert!(
            pack.card().claims_for(refused_property).is_empty(),
            "journal source crossed the {refused_property} no-claim boundary"
        );
    }
    assert!(decisions.contains("\"reason_code\":\"interface_context_admitted\""));
}

#[test]
fn g3_cli_compiles_committed_carbon_ptfe_chrome_rod_interface() {
    let (pack, decisions) = compile_twice(CARBON_PTFE_CR_ROD_MANIFEST);

    assert_eq!(
        pack.pack_id(),
        "zhang-2021-carbon-fiber-ptfe-cr-piston-rod-kunlun15-interface"
    );
    assert_eq!(
        pack.card().surface_a().material.chemistry,
        "PTFE filled with about 15 percent carbon fiber"
    );
    assert_eq!(
        pack.card().surface_b().material.chemistry,
        "stainless steel with about 50 micrometer electroplated chromium coating"
    );
    assert_ne!(
        pack.card().surface_a().texture_frame,
        pack.card().surface_b().texture_frame,
        "ordered seal and coated-rod roles collapsed"
    );
    assert_eq!(pack.card().medium(), "Kunlun-15-aviation-hydraulic-oil");
    assert_eq!(pack.card().third_body(), None);
    assert_eq!(pack.card().environment(), "laboratory-at-293.15-K");
    assert_eq!(
        pack.card().history(),
        "new-Sterling-seals-300-reciprocations-two-experiment-average"
    );
    assert_eq!(pack.claims_pack().claims().claim_count(), 4);

    for (property, expected_force, pressure, speed) in [
        (
            "single-seal-instroke-friction-force-at-source-observed-minimum",
            97.8955,
            10_000_000.0,
            0.5,
        ),
        (
            "single-seal-outstroke-friction-force-at-source-observed-minimum",
            75.0238,
            10_000_000.0,
            0.5,
        ),
        (
            "single-seal-instroke-friction-force-at-source-observed-maximum",
            516.9906,
            35_000_000.0,
            0.1,
        ),
        (
            "single-seal-outstroke-friction-force-at-source-observed-maximum",
            404.4382,
            35_000_000.0,
            0.1,
        ),
    ] {
        assert_eq!(
            scalar(&pack, property).to_bits(),
            f64::to_bits(expected_force)
        );
        let claim = pack.card().claims_for(property)[0].1;
        for (axis, value) in [
            ("experimental_temperature", 293.15),
            ("hydraulic_oil_pressure", pressure),
            ("reciprocating_speed", speed),
            ("reciprocation_count", 300.0),
            ("sensor_sampling_frequency", 2_400.0),
            ("experiments_averaged", 2.0),
            ("seals_per_experiment", 2.0),
            ("source_fill_fraction_approximately_15_percent", 1.0),
            (
                "source_chromium_thickness_approximately_50_micrometers",
                1.0,
            ),
        ] {
            assert_eq!(claim.validity.bound(axis), Some((value, value)));
        }
        assert_eq!(claim.validity.bounds().len(), 9);
    }

    for refused_property in [
        "coated-bore-friction-force",
        "kinetic-friction-coefficient",
        "wear-rate",
        "seal-life",
        "leakage-rate",
        "transferable-friction-law",
    ] {
        assert!(
            pack.card().claims_for(refused_property).is_empty(),
            "seal source crossed the {refused_property} no-claim boundary"
        );
    }
    assert!(decisions.contains("\"reason_code\":\"interface_context_admitted\""));
}

#[test]
fn g3_cli_compiles_committed_ptfe_cf10_steel_bore_iso_vg32_interface() {
    let (pack, decisions) = compile_twice(PTFE_CF10_STEEL_BORE_MANIFEST);

    assert_eq!(
        pack.pack_id(),
        "deaconescu-2020-ptfe-cf10-steel-bore-iso-vg32-interface"
    );
    assert_eq!(
        pack.card().surface_a().material.chemistry,
        "90 wt% PTFE plus 10 wt% carbon fiber"
    );
    assert_eq!(
        pack.card().surface_b().material.chemistry,
        "hydraulic-cylinder steel inner bore"
    );
    assert_eq!(
        pack.card().surface_b().texture_frame,
        "cylinder-inner-bore-coating-and-finish-unstated"
    );
    assert_ne!(
        pack.card().surface_a().texture_frame,
        pack.card().surface_b().texture_frame,
        "ordered piston-seal and cylinder-bore roles collapsed"
    );
    assert_eq!(
        pack.card().medium(),
        "source-linked-CITGO-Anti-Wear-Hydraulic-Oil-Grade-32-lot-and-formulation-unstated"
    );
    assert_eq!(pack.card().third_body(), None);
    assert_eq!(
        pack.card().environment(),
        "hydraulic-cylinder-opposed-chamber-pressure-and-atmosphere-unstated"
    );
    assert_eq!(
        pack.card().history(),
        "mounted-coaxial-piston-seal-15pct-o-ring-radial-deformation-table-2-resistive-film-measurement"
    );
    assert_eq!(pack.claims_pack().claims().claim_count(), 7);

    let claims = pack.card().claims_for("fluid-film-thickness");
    assert_eq!(claims.len(), 7);
    let mut observed = Vec::new();
    for (_, claim) in claims {
        let PropertyValue::Scalar { value, dims } = &claim.value else {
            panic!("PTFE CF10 fluid-film thickness was not scalar");
        };
        assert_eq!(*dims, Dims([1, 0, 0, 0, 0, 0]));
        assert_eq!(claim.uncertainty, UncertaintyModel::Unstated);
        assert!(
            claim
                .provenance
                .license
                .contains("Creative Commons Attribution 4.0")
        );
        assert!(claim.provenance.source.contains("10.3390/polym12010155"));
        assert!(claim.provenance.source.contains("[source:primary]"));

        let pressure = claim
            .validity
            .bound("working_pressure")
            .expect("pressure remains exact")
            .0;
        let temperature = claim
            .validity
            .bound("oil_temperature")
            .expect("temperature remains exact")
            .0;
        let speed = claim
            .validity
            .bound("piston_speed")
            .expect("speed remains exact")
            .0;
        let voltage = claim
            .validity
            .bound("source_measured_voltage_drop")
            .expect("voltage remains exact")
            .0;
        for (axis, expected) in [
            ("source_o_ring_shore_a_scale_reading", (70.0, 70.0)),
            (
                "source_o_ring_initial_radial_deformation_fraction",
                (0.15, 0.15),
            ),
            (
                "source_film_thickness_derived_by_resistive_method",
                (1.0, 1.0),
            ),
            ("source_series_resistance", (10_000_000.0, 10_000_000.0)),
            ("source_cylinder_material_steel", (1.0, 1.0)),
            ("source_cylinder_bore_grade_known", (0.0, 0.0)),
            ("source_cylinder_bore_coating_state_known", (0.0, 0.0)),
            ("source_cylinder_bore_measured_finish_known", (0.0, 0.0)),
            ("source_ptfe_cf10_supplier_lot_process_known", (0.0, 0.0)),
            ("source_oil_lot_and_formulation_known", (0.0, 0.0)),
            ("source_replicates_dispersion_confidence_known", (0.0, 0.0)),
        ] {
            assert_eq!(claim.validity.bound(axis), Some(expected));
        }
        assert_eq!(claim.validity.bounds().len(), 15);

        let observation = pack
            .claims_pack()
            .claims()
            .observation(claim.observations[0])
            .expect("PTFE CF10 observation remains linked");
        let block = if observation.method.contains("velocity block") {
            "velocity"
        } else if observation.method.contains("pressure block") {
            "pressure"
        } else if observation.method.contains("temperature block") {
            "temperature"
        } else {
            panic!("unrecognized Table 2 block: {}", observation.method);
        };
        assert!(observation.specimen.contains("steel cylinder bore"));
        observed.push((block, pressure, temperature, speed, voltage, *value));
    }

    let expected_rows = [
        ("velocity", 10_000_000.0, 333.0, 0.2, 0.186, 8.3e-6),
        ("velocity", 10_000_000.0, 333.0, 0.5, 0.143, 10.8e-6),
        ("pressure", 5_000_000.0, 333.0, 0.2, 0.173, 8.9e-6),
        ("pressure", 10_000_000.0, 333.0, 0.2, 0.186, 8.3e-6),
        ("pressure", 15_000_000.0, 333.0, 0.2, 0.222, 6.9e-6),
        ("pressure", 20_000_000.0, 333.0, 0.2, 0.591, 2.5e-6),
        ("temperature", 10_000_000.0, 333.0, 0.2, 0.19, 8.1e-6),
    ];
    for expected in expected_rows {
        assert_eq!(
            observed.iter().filter(|row| **row == expected).count(),
            1,
            "missing or duplicate Table 2 row {expected:?}"
        );
    }

    let mut same_condition_values = observed
        .iter()
        .filter_map(|(_, pressure, temperature, speed, _, thickness)| {
            (pressure.to_bits() == 10_000_000.0f64.to_bits()
                && temperature.to_bits() == 333.0f64.to_bits()
                && speed.to_bits() == 0.2f64.to_bits())
            .then_some(*thickness)
        })
        .collect::<Vec<_>>();
    same_condition_values.sort_by(f64::total_cmp);
    assert_eq!(same_condition_values, [8.1e-6, 8.3e-6, 8.3e-6]);

    for refused_property in [
        "coated-bore-fluid-film-thickness",
        "kinetic-friction-coefficient",
        "leakage-rate",
        "wear-rate",
        "seal-life",
        "transferable-lubrication-law",
    ] {
        assert!(
            pack.card().claims_for(refused_property).is_empty(),
            "steel-bore source crossed the {refused_property} no-claim boundary"
        );
    }
    assert!(decisions.contains("\"reason_code\":\"interface_context_admitted\""));
}

#[test]
fn g3_cli_compiles_committed_mahle_ptfe_nickel_sic_coated_bore_patent_interface() {
    let (pack, decisions) = compile_twice(MAHLE_PTFE_NICKEL_SIC_COATED_BORE_MANIFEST);

    assert_eq!(
        pack.pack_id(),
        "mahle-wo2019072721-ptfe-nickel-sic-coated-bore-interface"
    );
    assert_eq!(
        pack.card().surface_a().material.chemistry,
        "polytetrafluoroethylene PTFE piston ring"
    );
    assert_eq!(
        pack.card().surface_b().material.chemistry,
        "cylinder running surface with nickel-main-component liner layer containing silicon carbide"
    );
    assert_eq!(
        pack.card().surface_b().texture_frame,
        "honed-nickel-sic-liner-patent-claimed-ra-approx-0.1um-not-measured"
    );
    assert_eq!(
        pack.card().medium(),
        "oil-free-compressor-working-gas-composition-pressure-humidity-and-temperature-unstated"
    );
    assert_eq!(pack.card().third_body(), None);
    assert_eq!(
        pack.card().history(),
        "patent-disclosed-ptfe-piston-ring-against-nickel-sic-coated-cylinder-running-surface"
    );
    assert_eq!(pack.claims_pack().claims().claim_count(), 11);

    let dimensionless = Dims([0, 0, 0, 0, 0, 0]);
    let length = Dims([1, 0, 0, 0, 0, 0]);
    for (property, expected_value, expected_dims, scope, semantic_axis) in [
        (
            "patent_claim_liner_silicon_carbide_mass_fraction_approximate_lower_bound",
            2.0 * 0.01_f64,
            dimensionless,
            "claims",
            "source_value_is_approximate",
        ),
        (
            "patent_claim_liner_silicon_carbide_mass_fraction_approximate_upper_bound",
            6.0 * 0.01,
            dimensionless,
            "claims",
            "source_value_is_approximate",
        ),
        (
            "patent_claim_silicon_carbide_particle_diameter_lower_exclusive_bound",
            1.0e-6,
            length,
            "claims",
            "source_bound_is_strict_exclusive",
        ),
        (
            "patent_claim_silicon_carbide_particle_diameter_preferred",
            2.5e-6,
            length,
            "claims",
            "source_value_is_preferred",
        ),
        (
            "patent_claim_silicon_carbide_particle_diameter_upper_exclusive_bound",
            4.0e-6,
            length,
            "claims",
            "source_bound_is_strict_exclusive",
        ),
        (
            "patent_claim_liner_layer_thickness_lower_exclusive_bound",
            40.0e-6,
            length,
            "claims",
            "source_bound_is_strict_exclusive",
        ),
        (
            "patent_claim_liner_layer_thickness_preferred",
            50.0e-6,
            length,
            "claims",
            "source_value_is_preferred",
        ),
        (
            "patent_claim_liner_layer_thickness_upper_exclusive_bound",
            100.0e-6,
            length,
            "claims",
            "source_bound_is_strict_exclusive",
        ),
        (
            "patent_claim_honed_liner_arithmetic_mean_roughness_approximate",
            0.1e-6,
            length,
            "claims",
            "source_value_is_approximate",
        ),
        (
            "patent_embodiment_liner_silicon_carbide_mass_fraction_lower_bound",
            2.0 * 0.01,
            dimensionless,
            "embodiment",
            "source_statement_scope_embodiment_description",
        ),
        (
            "patent_embodiment_liner_silicon_carbide_mass_fraction_upper_bound",
            4.0 * 0.01,
            dimensionless,
            "embodiment",
            "source_statement_scope_embodiment_description",
        ),
    ] {
        let claims = pack.card().claims_for(property);
        assert_eq!(
            claims.len(),
            1,
            "missing or duplicate patent claim {property}"
        );
        let (_, claim) = claims[0];
        let PropertyValue::Scalar { value, dims } = &claim.value else {
            panic!("MAHLE patent claim {property} was not scalar");
        };
        assert_eq!((*value).to_bits(), expected_value.to_bits());
        assert_eq!(*dims, expected_dims);
        assert_eq!(claim.uncertainty, UncertaintyModel::Unstated);
        assert!(claim.provenance.source.contains("WO 2019/072721 A1"));
        assert!(claim.provenance.source.contains("[source:primary]"));
        assert!(
            claim.provenance.license.contains(
                "German-UrhG-Section-5-2-Published-Patent-Document-No-Copyright-Protection"
            )
        );

        for (axis, expected) in [
            (
                "source_is_patent_design_statement_not_measured_specimen",
                (1.0, 1.0),
            ),
            ("source_lubricant_present", (0.0, 0.0)),
            (
                "source_ptfe_grade_filler_manufacturing_finish_known",
                (0.0, 0.0),
            ),
            (
                "source_cylinder_substrate_liner_alloy_application_process_known",
                (0.0, 0.0),
            ),
            (
                "source_operating_pressure_speed_temperature_gas_known",
                (0.0, 0.0),
            ),
            (
                "source_quantitative_friction_wear_leakage_lifetime_measured",
                (0.0, 0.0),
            ),
            ("source_patent_practice_license_granted", (0.0, 0.0)),
        ] {
            assert_eq!(claim.validity.bound(axis), Some(expected));
        }
        assert_eq!(claim.validity.bound(semantic_axis), Some((1.0, 1.0)));

        let observation = pack
            .claims_pack()
            .claims()
            .observation(claim.observations[0])
            .expect("MAHLE patent observation remains linked");
        match scope {
            "claims" => {
                assert!(observation.method.contains("claims 1 and 4 through 10"));
                assert_eq!(
                    claim.validity.bound("source_statement_scope_patent_claims"),
                    Some((1.0, 1.0))
                );
                assert_eq!(
                    claim
                        .validity
                        .bound("source_statement_scope_embodiment_description"),
                    Some((0.0, 0.0))
                );
            }
            "embodiment" => {
                assert!(observation.method.contains("disclosed embodiment"));
                assert_eq!(
                    claim.validity.bound("source_statement_scope_patent_claims"),
                    Some((0.0, 0.0))
                );
            }
            _ => panic!("unexpected patent-statement scope {scope}"),
        }
    }

    let roughness = pack
        .card()
        .claims_for("patent_claim_honed_liner_arithmetic_mean_roughness_approximate");
    assert_eq!(
        roughness[0].1.validity.bound("source_surface_is_honed"),
        Some((1.0, 1.0))
    );

    for refused_property in [
        "kinetic-friction-coefficient",
        "wear-rate",
        "leakage-rate",
        "seal-life",
        "lubricated-coated-bore-performance",
        "transferable-friction-or-durability-law",
    ] {
        assert!(
            pack.card().claims_for(refused_property).is_empty(),
            "patent design disclosure crossed the {refused_property} no-claim boundary"
        );
    }
    assert!(decisions.contains("\"reason_code\":\"interface_context_admitted\""));
}

#[test]
fn g3_cli_compiles_committed_a2017_seiken_llc_air_wetting_interfaces() {
    for (manifest, pack_id, texture_frame, roughness, angle) in [
        (
            A2017_LLC_RA005_MANIFEST,
            "yilmaz-2026-a2017-seiken-llc-ra005-air-wetting-interface",
            "pre-boiling-a2017-ra005um",
            0.000_000_05,
            1.094_321_441_000_444_7_f64,
        ),
        (
            A2017_LLC_RA3_MANIFEST,
            "yilmaz-2026-a2017-seiken-llc-ra3-air-wetting-interface",
            "pre-boiling-a2017-ra3um-edm",
            0.000_003,
            1.795_769_267_376_965_6,
        ),
    ] {
        let (pack, decisions) = compile_twice(manifest);

        assert_eq!(pack.pack_id(), pack_id);
        assert_eq!(
            pack.card().surface_a().material.chemistry,
            "A2017 aluminum alloy; source wt% Si 0.2..0.8 Fe max 0.7 Cu 3.5..4.5 Mn 0.4..1.0 Mg max 0.1 Cr max 0.25 Zn max 0.15 Ti max 0.15 others max 0.2"
        );
        assert_eq!(pack.card().surface_a().texture_frame, texture_frame);
        assert_eq!(
            pack.card().surface_b().material.chemistry,
            "Seiken Chemical Industry long-life coolant source sample"
        );
        assert_eq!(
            pack.card().surface_b().texture_frame,
            "approximately-1-microliter-free-surface"
        );
        assert_eq!(
            pack.card().medium(),
            "Seiken-Chemical-Industry-long-life-coolant-source-sample"
        );
        assert_eq!(pack.card().third_body(), None);
        assert_eq!(
            pack.card().environment(),
            "ambient-air-297.65-K-60pct-RH-pressure-and-composition-unstated"
        );
        assert_eq!(
            pack.card().history(),
            "pre-boiling-IPA-cleaned-five-static-angle-measurements"
        );
        assert_eq!(pack.claims_pack().claims().claim_count(), 1);
        assert_eq!(
            scalar(&pack, "static-contact-angle").to_bits(),
            angle.to_bits()
        );

        let claim = pack.card().claims_for("static-contact-angle")[0].1;
        for (axis, value) in [
            ("ambient_temperature", 297.65),
            ("relative_humidity", 0.6),
            ("surface_roughness_ra", roughness),
            ("nominal_droplet_volume", 0.000_000_001),
            ("source_droplet_volume_approximately_1_microliter", 1.0),
            ("measurements_averaged", 5.0),
            ("source_theta_over_2_method", 1.0),
            ("source_measurement_before_boiling", 1.0),
            ("source_surface_cleaned_with_isopropyl_alcohol", 1.0),
            ("source_air_pressure_known", 0.0),
            ("source_air_composition_known", 0.0),
            ("source_llc_product_code_known", 0.0),
            ("source_llc_formulation_known", 0.0),
        ] {
            assert_eq!(claim.validity.bound(axis), Some((value, value)));
        }
        assert_eq!(claim.validity.bounds().len(), 13);

        for refused_property in [
            "advancing-contact-angle",
            "receding-contact-angle",
            "contact-angle-hysteresis",
            "post-boiling-contact-angle",
            "surface-energy",
            "contact-angle-temperature-law",
            "transferable-wetting-law",
        ] {
            assert!(
                pack.card().claims_for(refused_property).is_empty(),
                "wetting source crossed the {refused_property} no-claim boundary"
            );
        }
        assert!(decisions.contains("\"reason_code\":\"interface_context_admitted\""));
    }
}

/// Each joint pack holds one resistance claim with the printed mean, the stated uncertainty and
/// the tested temperatures and bondline, and the query a `tim` joint binding forms (axes `T` and
/// `thickness`, fs-project `interface_state::query_point`) resolves it there and refuses it
/// elsewhere.
#[test]
fn g3_cli_compiles_committed_chang_2026_ss304_grease_joints() {
    for &GreaseJoint {
        pack_id,
        grease,
        resistance,
        kelvin: (low_k, high_k),
        thickness_m,
    } in &CHANG_2026_SS304_GREASE_JOINTS
    {
        let (pack, decisions) =
            compile_twice(&format!("data/matdb/seed-v1/{pack_id}/manifest.tsv"));

        assert_eq!(pack.pack_id(), pack_id);
        for surface in [pack.card().surface_a(), pack.card().surface_b()] {
            assert_eq!(
                surface.material.chemistry,
                "Type 304 stainless steel (SS304)"
            );
        }
        assert_ne!(
            pack.card().surface_a().texture_frame,
            pack.card().surface_b().texture_frame,
            "{pack_id}: the two coupon faces collapsed"
        );
        assert_eq!(pack.card().medium(), "grease-filled-contact");
        assert!(
            pack.card()
                .third_body()
                .is_some_and(|body| body.starts_with(grease)),
            "{pack_id}: third body is not {grease}"
        );
        assert_eq!(pack.claims_pack().claims().claim_count(), 1);

        let claims = pack.card().claims_for(CONTACT_RESISTANCE_PROPERTY);
        assert_eq!(claims.len(), 1, "{pack_id}: one resistance claim");
        let claim = claims[0].1;
        let PropertyValue::Scalar { value, dims } = &claim.value else {
            panic!("{pack_id}: the resistance is not a scalar");
        };
        assert_eq!(value.to_bits(), resistance.to_bits(), "{pack_id}");
        assert_eq!(*dims, Dims([0, -1, 3, 1, 0, 0]), "{pack_id}: m^2 K/W");
        assert_eq!(
            claim.uncertainty,
            UncertaintyModel::RelativeHalfWidth {
                fraction: 0.0675,
                confidence: 0.68
            },
            "{pack_id}"
        );
        assert_eq!(claim.validity.bound("T"), Some((low_k, high_k)));
        assert_eq!(
            claim.validity.bound("thickness"),
            Some((thickness_m, thickness_m))
        );
        assert_eq!(claim.validity.bounds().len(), 2);

        let at = |kelvin: f64, thickness: Option<f64>| {
            let point = QueryPoint::new().with("T", kelvin).expect("finite T");
            let point = match thickness {
                Some(metres) => point.with("thickness", metres).expect("finite thickness"),
                None => point,
            };
            pack.card().claims().query(
                CONTACT_RESISTANCE_PROPERTY,
                &point,
                SelectionPolicy::SingleClaimOnly,
            )
        };
        for kelvin in [low_k, 0.5 * (low_k + high_k), high_k] {
            let answer = at(kelvin, Some(thickness_m))
                .unwrap_or_else(|error| panic!("{pack_id} at {kelvin} K: {error:?}"));
            assert_eq!(answer.evidence.value.value.to_bits(), resistance.to_bits());
        }
        for (kelvin, thickness) in [
            (low_k - 1.0, Some(thickness_m)),
            (high_k + 1.0, Some(thickness_m)),
            (low_k, Some(2.0 * thickness_m)),
            (low_k, None),
        ] {
            assert!(
                at(kelvin, thickness).is_err(),
                "{pack_id}: resolved outside the tested joint at {kelvin} K, {thickness:?} m"
            );
        }
        assert!(decisions.contains("\"reason_code\":\"interface_context_admitted\""));
    }
}

/// The query a `dry-contact` joint binding forms (fs-project `interface_state::query_point`):
/// axis `T` and, when given, `normal_pressure`.
fn dry_contact_resistance(
    pack: &NormalizedInterfacePack,
    kelvin: f64,
    pascal: Option<f64>,
) -> Result<MaterialAnswer, MatDbError> {
    let point = QueryPoint::new().with("T", kelvin).expect("finite T");
    let point = match pascal {
        Some(pascal) => point
            .with("normal_pressure", pascal)
            .expect("finite pressure"),
        None => point,
    };
    pack.card().claims().query(
        CONTACT_RESISTANCE_PROPERTY,
        &point,
        SelectionPolicy::SingleClaimOnly,
    )
}

/// Each bare-joint pack holds one resistance curve over normal pressure whose knots are the
/// source's rising-load rows (1/h_c to the fewest significant figures, five or more, that give
/// back the printed h_c), and the query a dry-contact binding forms (axes `T` and
/// `normal_pressure`, fs-project `interface_state::query_point`) resolves it inside the tested
/// pressures and temperatures and refuses it outside them.
#[test]
fn g3_cli_compiles_committed_atkins_1964_bare_vacuum_joints() {
    for &AtkinsJoint {
        pack_id,
        chemistry,
        texture_frames,
        printed,
        kelvin: (low_k, high_k),
        at_one_megapascal,
    } in &ATKINS_1964_BARE_VACUUM_JOINTS
    {
        let (pack, decisions) =
            compile_twice(&format!("data/matdb/seed-v1/{pack_id}/manifest.tsv"));

        assert_eq!(pack.pack_id(), pack_id);
        for surface in [pack.card().surface_a(), pack.card().surface_b()] {
            assert_eq!(surface.material.chemistry, chemistry);
        }
        assert_eq!(
            (
                pack.card().surface_a().texture_frame.as_str(),
                pack.card().surface_b().texture_frame.as_str()
            ),
            texture_frames
        );
        assert_eq!(pack.card().medium(), "dry-contact");
        assert_eq!(pack.card().third_body(), None);
        assert_eq!(pack.card().environment(), "vacuum-1e-4-mmHg-or-better");
        assert_eq!(
            pack.card().history(),
            "ascending-load-branch-of-one-recorded-load-cycle"
        );
        assert_eq!(pack.claims_pack().claims().claim_count(), 1);

        let claims = pack.card().claims_for(CONTACT_RESISTANCE_PROPERTY);
        assert_eq!(claims.len(), 1, "{pack_id}: one resistance claim");
        let claim = claims[0].1;
        let PropertyValue::Curve {
            abscissa,
            abscissa_dims,
            knots,
            dims,
        } = &claim.value
        else {
            panic!("{pack_id}: the resistance is not a curve");
        };
        assert_eq!(abscissa, "normal_pressure");
        assert_eq!(*abscissa_dims, Dims([-1, 1, -2, 0, 0, 0]), "{pack_id}: Pa");
        assert_eq!(*dims, Dims([0, -1, 3, 1, 0, 0]), "{pack_id}: m^2 K/W");
        assert_eq!(knots.len(), printed.len());
        for (&(pascal, resistance), (kilopascal, conductance)) in knots.iter().zip(printed) {
            assert_eq!(pascal.to_bits(), (f64::from(kilopascal) * 1000.0).to_bits());
            let (conductance, inverse) = (f64::from(conductance), 1.0 / f64::from(conductance));
            let fewest_figures = (4..17)
                .filter_map(|digits| format!("{inverse:.digits$e}").parse::<f64>().ok())
                .find(|value| (1.0 / value).round().to_bits() == conductance.to_bits())
                .expect("some precision gives back the printed h_c");
            assert_eq!(resistance.to_bits(), fewest_figures.to_bits(), "{pack_id}");
        }
        assert_eq!(claim.interpolation, InterpolationPolicy::LinearInside);
        assert_eq!(claim.uncertainty, UncertaintyModel::Unstated);
        let (first_pa, last_pa) = (knots[0].0, knots[knots.len() - 1].0);
        assert_eq!(
            claim.validity.bound("normal_pressure"),
            Some((first_pa, last_pa))
        );
        assert_eq!(claim.validity.bound("T"), Some((low_k, high_k)));
        assert_eq!(claim.validity.bounds().len(), 2);

        let at = |kelvin: f64, pascal: Option<f64>| dry_contact_resistance(&pack, kelvin, pascal);
        let mid_k = 0.5 * (low_k + high_k);
        for &(pascal, resistance) in knots {
            let answer = at(mid_k, Some(pascal))
                .unwrap_or_else(|error| panic!("{pack_id} at {pascal} Pa: {error:?}"));
            assert_eq!(answer.evidence.value.value.to_bits(), resistance.to_bits());
        }
        for kelvin in [low_k, high_k] {
            let answer = at(kelvin, Some(1.0e6))
                .unwrap_or_else(|error| panic!("{pack_id} at 1 MPa, {kelvin} K: {error:?}"));
            let value = answer.evidence.value.value;
            assert!(
                (value - at_one_megapascal).abs() <= 1e-12 * at_one_megapascal,
                "{pack_id}: {value} at 1 MPa"
            );
        }
        for (kelvin, pascal) in [
            (mid_k, Some(first_pa - 1.0)),
            (mid_k, Some(last_pa + 1.0)),
            (low_k - 1.0, Some(1.0e6)),
            (high_k + 1.0, Some(1.0e6)),
            (mid_k, None),
        ] {
            assert!(
                at(kelvin, pascal).is_err(),
                "{pack_id}: resolved outside the tested joint at {kelvin} K, {pascal:?} Pa"
            );
        }
        assert!(decisions.contains("\"reason_code\":\"interface_context_admitted\""));
    }
}

/// One electrical contact resistance pack from Zhong 2024, Mi 2023, or Fredebeul-Beverungen 2024.
struct ElectricalContactPack {
    pack_id: &'static str,
    pressure_pa: f64,
    resistance_ohm_m2: f64,
    uncertainty: UncertaintyModel,
    temp_flag: &'static str,
    contact_area_m2: Option<f64>,
}

const ELECTRICAL_CONTACT_PACKS: [ElectricalContactPack; 5] = [
    ElectricalContactPack {
        pack_id: "zhong-2024-ss304-carbon-paper-electrical-contact-interface",
        pressure_pa: 1_400_000.0,
        resistance_ohm_m2: 1.448e-5,
        uncertainty: UncertaintyModel::HalfWidth {
            half_width: 5.4e-7,
            confidence: 0.68,
        },
        temp_flag: "source_temperature_ambient_unstated",
        contact_area_m2: None,
    },
    ElectricalContactPack {
        pack_id: "zhong-2024-hastelloy-x-carbon-paper-electrical-contact-interface",
        pressure_pa: 1_400_000.0,
        resistance_ohm_m2: 7.4e-7,
        uncertainty: UncertaintyModel::HalfWidth {
            half_width: 3.0e-8,
            confidence: 0.68,
        },
        temp_flag: "source_temperature_ambient_unstated",
        contact_area_m2: None,
    },
    ElectricalContactPack {
        pack_id: "mi-2023-ss316l-toray-tgp-h-060-electrical-contact-interface",
        pressure_pa: 1_400_000.0,
        resistance_ohm_m2: 1.328e-5,
        uncertainty: UncertaintyModel::Unstated,
        temp_flag: "source_temperature_ambient_unstated",
        contact_area_m2: None,
    },
    ElectricalContactPack {
        pack_id: "mi-2023-ss316l-crti-ac-ti2-toray-tgp-h-060-electrical-contact-interface",
        pressure_pa: 1_400_000.0,
        resistance_ohm_m2: 3.1e-7,
        uncertainty: UncertaintyModel::Unstated,
        temp_flag: "source_temperature_ambient_unstated",
        contact_area_m2: None,
    },
    ElectricalContactPack {
        pack_id: "fredebeul-beverungen-2024-ss316l-magcr-freudenberg-h14-electrical-contact-interface",
        pressure_pa: 1_500_000.0,
        resistance_ohm_m2: 1.81e-7,
        uncertainty: UncertaintyModel::Unstated,
        temp_flag: "source_temperature_room_unstated",
        contact_area_m2: Some(0.0004),
    },
];

/// All five committed electrical contact packs compile deterministically, preserve ordered faces
/// and stated uncertainty, and resolve directly through `resolve_electrical_interface_state`
/// at their tested compaction pressure while refusing off-pressure or incomplete queries.
#[test]
fn g3_cli_compiles_committed_electrical_contact_resistance_interfaces() {
    for entry in &ELECTRICAL_CONTACT_PACKS {
        let (pack, decisions) = compile_twice(&format!(
            "data/matdb/seed-v1/{}/manifest.tsv",
            entry.pack_id
        ));

        assert_eq!(pack.pack_id(), entry.pack_id);
        assert_ne!(
            pack.card().surface_a().texture_frame,
            pack.card().surface_b().texture_frame,
            "{}: metallic and GDL faces collapsed",
            entry.pack_id
        );
        assert_eq!(pack.card().medium(), "dry-electrical-contact");
        assert_eq!(pack.card().third_body(), None);
        assert_eq!(pack.claims_pack().claims().claim_count(), 1);

        let claims = pack.card().claims_for(ELECTRICAL_CONTACT_RESISTANCE_PROPERTY);
        assert_eq!(claims.len(), 1, "{}: one electrical resistance claim", entry.pack_id);
        let claim = claims[0].1;
        let PropertyValue::Scalar { value, dims } = &claim.value else {
            panic!("{}: electrical contact resistance is not scalar", entry.pack_id);
        };
        assert_eq!(
            value.to_bits(),
            entry.resistance_ohm_m2.to_bits(),
            "{}: exact Ohm*m^2 value",
            entry.pack_id
        );
        assert_eq!(
            *dims, ELECTRICAL_CONTACT_RESISTANCE_DIMS,
            "{}: Ohm*m^2 dims",
            entry.pack_id
        );
        assert_eq!(claim.uncertainty, entry.uncertainty, "{}", entry.pack_id);

        let mut valid_point = QueryPoint::new()
            .with("normal_pressure", entry.pressure_pa)
            .expect("finite pressure")
            .with(entry.temp_flag, 1.0)
            .expect("finite temp flag");
        if let Some(area) = entry.contact_area_m2 {
            valid_point = valid_point
                .with("contact_area", area)
                .expect("finite contact area");
        }
        let resolved = resolve_electrical_interface_state(
            pack.card(),
            &valid_point,
            MaterialPropertySelection::SingleClaimOnly,
        )
        .unwrap_or_else(|error| panic!("{}: failed to resolve at tested state: {error:?}", entry.pack_id));
        assert_eq!(
            resolved.resistance_ohm_m2().to_bits(),
            entry.resistance_ohm_m2.to_bits(),
            "{}: resolved resistance mismatch",
            entry.pack_id
        );

        let mut off_pressure = QueryPoint::new()
            .with("normal_pressure", entry.pressure_pa + 100_000.0)
            .expect("finite off-pressure")
            .with(entry.temp_flag, 1.0)
            .expect("finite temp flag");
        if let Some(area) = entry.contact_area_m2 {
            off_pressure = off_pressure
                .with("contact_area", area)
                .expect("finite contact area");
        }
        assert!(
            resolve_electrical_interface_state(
                pack.card(),
                &off_pressure,
                MaterialPropertySelection::SingleClaimOnly,
            )
            .is_err(),
            "{}: resolved outside tested compaction pressure",
            entry.pack_id
        );

        let missing_flag = QueryPoint::new()
            .with("normal_pressure", entry.pressure_pa)
            .expect("finite pressure");
        assert!(
            resolve_electrical_interface_state(
                pack.card(),
                &missing_flag,
                MaterialPropertySelection::SingleClaimOnly,
            )
            .is_err(),
            "{}: resolved without declared ambient/room temperature flag",
            entry.pack_id
        );

        assert!(decisions.contains("\"reason_code\":\"interface_context_admitted\""));
    }
}

/// Bougoffa et al. (2024) 100Cr6 bearing steel on CuZn37Pb2 leaded brass: dry load endpoints
/// (25 N, 100 N) and Neutral-100 oil-immersed temperature endpoints (50 C, 200 C) resolve
/// through `resolve_interface_state_point` and refuse unprinted intermediate states.
#[test]
fn g3_cli_compiles_committed_bougoffa_2024_steel_brass_friction_interfaces() {
    let friction_req = ScalarPropertyRequirement::try_new(
        "kinetic-friction-coefficient",
        Dims::NONE,
        ScalarAdmissibility::NonNegative,
    )
    .expect("valid friction requirement");

    let (dry, dry_decisions) = compile_twice(
        "data/matdb/seed-v1/bougoffa-2024-100cr6-cuzn37pb2-dry-air-interface/manifest.tsv",
    );
    assert_eq!(dry.pack_id(), "bougoffa-2024-100cr6-cuzn37pb2-dry-air-interface");
    assert_eq!(dry.card().medium(), "dry-unlubricated-contact");
    assert_eq!(dry.card().third_body(), None);
    assert_eq!(dry.claims_pack().claims().claim_count(), 2);

    for (load_n, expected_cof) in [(25.0, 0.39_f64), (100.0, 0.28_f64)] {
        let point = QueryPoint::new()
            .with("normal_force", load_n)
            .expect("finite load")
            .with("T", 293.15)
            .expect("finite T")
            .with("test_duration", 1800.0)
            .expect("finite duration")
            .with("ball_diameter", 0.006)
            .expect("finite ball dia")
            .with("source_sliding_speed_within_0p30_to_0p50_ms_unstated", 1.0)
            .expect("finite speed flag");
        let resolved = resolve_interface_state_point(
            dry.card(),
            &point,
            std::slice::from_ref(&friction_req),
            MaterialPropertySelection::SingleClaimOnly,
        )
        .unwrap_or_else(|error| panic!("dry brass at {load_n} N failed: {error:?}"));
        let prop = resolved
            .property("kinetic-friction-coefficient")
            .expect("resolved friction");
        assert_eq!(prop.value_si().to_bits(), expected_cof.to_bits());
    }
    let intermediate_load = QueryPoint::new()
        .with("normal_force", 50.0)
        .expect("finite load")
        .with("T", 293.15)
        .expect("finite T")
        .with("test_duration", 1800.0)
        .expect("finite duration")
        .with("ball_diameter", 0.006)
        .expect("finite ball dia")
        .with("source_sliding_speed_within_0p30_to_0p50_ms_unstated", 1.0)
        .expect("finite speed flag");
    assert!(
        resolve_interface_state_point(
            dry.card(),
            &intermediate_load,
            std::slice::from_ref(&friction_req),
            MaterialPropertySelection::SingleClaimOnly,
        )
        .is_err(),
        "dry steel-brass resolved at unprinted 50 N intermediate load"
    );
    assert!(dry_decisions.contains("\"reason_code\":\"interface_context_admitted\""));

    let (oiled, oiled_decisions) = compile_twice(
        "data/matdb/seed-v1/bougoffa-2024-100cr6-cuzn37pb2-neutral100-oil-interface/manifest.tsv",
    );
    assert_eq!(
        oiled.pack_id(),
        "bougoffa-2024-100cr6-cuzn37pb2-neutral100-oil-interface"
    );
    assert_eq!(oiled.card().medium(), "oil-lubricated-sliding-contact");
    assert_eq!(
        oiled.card().third_body(),
        Some("Neutral-100-mineral-oil-bath-dynamic-viscosity-0.034-Pa-s")
    );
    assert_eq!(oiled.claims_pack().claims().claim_count(), 2);

    for (kelvin, expected_cof) in [(323.15, 0.24_f64), (473.15, 0.39_f64)] {
        let point = QueryPoint::new()
            .with("T", kelvin)
            .expect("finite T")
            .with("normal_force", 50.0)
            .expect("finite load")
            .with("sliding_speed", 0.40)
            .expect("finite speed")
            .with("test_duration", 1800.0)
            .expect("finite duration");
        let resolved = resolve_interface_state_point(
            oiled.card(),
            &point,
            std::slice::from_ref(&friction_req),
            MaterialPropertySelection::SingleClaimOnly,
        )
        .unwrap_or_else(|error| panic!("oiled brass at {kelvin} K failed: {error:?}"));
        let prop = resolved
            .property("kinetic-friction-coefficient")
            .expect("resolved friction");
        assert_eq!(prop.value_si().to_bits(), expected_cof.to_bits());
    }
    let intermediate_temp = QueryPoint::new()
        .with("T", 373.15)
        .expect("finite T")
        .with("normal_force", 50.0)
        .expect("finite load")
        .with("sliding_speed", 0.40)
        .expect("finite speed")
        .with("test_duration", 1800.0)
        .expect("finite duration");
    assert!(
        resolve_interface_state_point(
            oiled.card(),
            &intermediate_temp,
            std::slice::from_ref(&friction_req),
            MaterialPropertySelection::SingleClaimOnly,
        )
        .is_err(),
        "oiled steel-brass resolved at unprinted 100 C intermediate temperature"
    );
    assert!(oiled_decisions.contains("\"reason_code\":\"interface_context_admitted\""));
}

/// Lineira del Rio et al. (2025) oil-lubricated 100Cr6 steel ball-on-three-pins packs for the
/// four newly measured REPSOL oils (G-III 3, G-III 4, ATF CVT, ATF DCT) with stated +/- sigma.
#[test]
fn g3_cli_compiles_committed_lineira_del_rio_2025_100cr6_oil_friction_interfaces() {
    let friction_req = ScalarPropertyRequirement::try_new(
        "kinetic-friction-coefficient",
        Dims::NONE,
        ScalarAdmissibility::NonNegative,
    )
    .expect("valid friction requirement");

    for (pack_id, oil_prefix, expected_cof, expected_sigma) in [
        (
            "lineira-del-rio-2025-100cr6-giii3-oil-interface",
            "REPSOL-G-III-3",
            0.152_f64,
            0.004_f64,
        ),
        (
            "lineira-del-rio-2025-100cr6-giii4-oil-interface",
            "REPSOL-G-III-4",
            0.144_f64,
            0.003_f64,
        ),
        (
            "lineira-del-rio-2025-100cr6-atf-cvt-oil-interface",
            "REPSOL-ATF-CVT",
            0.121_f64,
            0.012_f64,
        ),
        (
            "lineira-del-rio-2025-100cr6-atf-dct-oil-interface",
            "REPSOL-ATF-DCT",
            0.123_f64,
            0.003_f64,
        ),
    ] {
        let (pack, decisions) =
            compile_twice(&format!("data/matdb/seed-v1/{pack_id}/manifest.tsv"));
        assert_eq!(pack.pack_id(), pack_id);
        assert_eq!(pack.card().medium(), "oil-lubricated-sliding-contact");
        assert!(
            pack.card()
                .third_body()
                .is_some_and(|body| body.starts_with(oil_prefix)),
            "{pack_id}: unexpected third body {:?}",
            pack.card().third_body()
        );
        assert_eq!(pack.claims_pack().claims().claim_count(), 1);
        let claim = pack.card().claims_for("kinetic-friction-coefficient")[0].1;
        assert_eq!(
            claim.uncertainty,
            UncertaintyModel::HalfWidth {
                half_width: expected_sigma,
                confidence: 0.68,
            },
            "{pack_id}: uncertainty mismatch"
        );

        let point = QueryPoint::new()
            .with("T", 393.15)
            .expect("finite T")
            .with("normal_force", 9.4)
            .expect("finite load")
            .with("max_hertz_pressure", 1.1e9)
            .expect("finite pressure")
            .with("rotation_frequency", 3.55)
            .expect("finite freq")
            .with("sliding_distance", 340.0)
            .expect("finite dist")
            .with("ball_diameter", 0.0127)
            .expect("finite ball dia")
            .with("number_of_runs", 3.0)
            .expect("finite runs");
        let resolved = resolve_interface_state_point(
            pack.card(),
            &point,
            std::slice::from_ref(&friction_req),
            MaterialPropertySelection::SingleClaimOnly,
        )
        .unwrap_or_else(|error| panic!("{pack_id} failed to resolve: {error:?}"));
        let prop = resolved
            .property("kinetic-friction-coefficient")
            .expect("resolved friction");
        assert_eq!(prop.value_si().to_bits(), expected_cof.to_bits());

        let wrong_temp = QueryPoint::new()
            .with("T", 293.15)
            .expect("finite T")
            .with("normal_force", 9.4)
            .expect("finite load")
            .with("max_hertz_pressure", 1.1e9)
            .expect("finite pressure")
            .with("rotation_frequency", 3.55)
            .expect("finite freq")
            .with("sliding_distance", 340.0)
            .expect("finite dist")
            .with("ball_diameter", 0.0127)
            .expect("finite ball dia")
            .with("number_of_runs", 3.0)
            .expect("finite runs");
        assert!(
            resolve_interface_state_point(
                pack.card(),
                &wrong_temp,
                std::slice::from_ref(&friction_req),
                MaterialPropertySelection::SingleClaimOnly,
            )
            .is_err(),
            "{pack_id}: resolved at untested ambient temperature"
        );
        assert!(decisions.contains("\"reason_code\":\"interface_context_admitted\""));
    }
}

/// Normal coefficient-of-restitution curves for steel-on-steel (Chen 2022, TP316H/316H) and
/// smooth glass spheres on Brass N2 (Sandeep 2020, 2/3/4 mm) compile deterministically and
/// resolve through `resolve_interface_state_point`.
#[test]
fn g3_cli_compiles_committed_restitution_impact_interfaces() {
    let cor_req = ScalarPropertyRequirement::try_new(
        "coefficient-of-restitution",
        Dims::NONE,
        ScalarAdmissibility::OpenInterval {
            lower: 0.0,
            upper: 1.0,
        },
    )
    .expect("valid restitution requirement");

    let (steel, steel_decisions) = compile_twice(
        "data/matdb/seed-v1/chen-2022-tp316h-316h-steel-dry-impact-interface/manifest.tsv",
    );
    assert_eq!(
        steel.pack_id(),
        "chen-2022-tp316h-316h-steel-dry-impact-interface"
    );
    assert_eq!(steel.card().medium(), "dry-normal-impact-contact");
    assert_eq!(steel.claims_pack().claims().claim_count(), 1);
    for (vel, mass, expected_cor) in [
        (0.0897_f64, 0.9, 0.78_f64),
        (0.0930_f64, 0.8, 0.75_f64),
        (0.0996_f64, 0.7, 0.73_f64),
        (0.1079_f64, 0.6, 0.68_f64),
        (0.1179_f64, 0.5, 0.65_f64),
    ] {
        let point = QueryPoint::new()
            .with("impact_velocity", vel)
            .expect("finite v")
            .with("impact_energy", 0.0035)
            .expect("finite E")
            .with("impact_mass", mass)
            .expect("finite m")
            .with("source_temperature_room_unstated", 1.0)
            .expect("finite flag");
        let resolved = resolve_interface_state_point(
            steel.card(),
            &point,
            std::slice::from_ref(&cor_req),
            MaterialPropertySelection::SingleClaimOnly,
        )
        .unwrap_or_else(|error| panic!("steel impact at {vel} m/s failed: {error:?}"));
        let prop = resolved
            .property("coefficient-of-restitution")
            .expect("resolved cor");
        assert_eq!(prop.value_si().to_bits(), expected_cor.to_bits());
    }
    let off_energy = QueryPoint::new()
        .with("impact_velocity", 0.10)
        .expect("finite v")
        .with("impact_energy", 0.01)
        .expect("finite E")
        .with("impact_mass", 0.7)
        .expect("finite m")
        .with("source_temperature_room_unstated", 1.0)
        .expect("finite flag");
    assert!(
        resolve_interface_state_point(
            steel.card(),
            &off_energy,
            std::slice::from_ref(&cor_req),
            MaterialPropertySelection::SingleClaimOnly,
        )
        .is_err(),
        "steel impact resolved at untested 10 mJ energy"
    );
    assert!(steel_decisions.contains("\"reason_code\":\"interface_context_admitted\""));

    let (brass, brass_decisions) = compile_twice(
        "data/matdb/seed-v1/sandeep-2020-glass-brass-n2-air-impact-interface/manifest.tsv",
    );
    assert_eq!(
        brass.pack_id(),
        "sandeep-2020-glass-brass-n2-air-impact-interface"
    );
    assert_eq!(brass.claims_pack().claims().claim_count(), 3);
    for (diam_m, knots) in [
        (0.002_f64, [(1.74, 0.80_f64), (2.06, 0.78), (2.43, 0.76)]),
        (0.003_f64, [(1.74, 0.79_f64), (2.06, 0.77), (2.43, 0.76)]),
        (0.004_f64, [(1.74, 0.77_f64), (2.06, 0.76), (2.43, 0.75)]),
    ] {
        for (vel, expected_cor) in knots {
            let point = QueryPoint::new()
                .with("impact_velocity", vel)
                .expect("finite v")
                .with("grain_diameter", diam_m)
                .expect("finite d")
                .with("source_temperature_ambient_unstated", 1.0)
                .expect("finite flag");
            let resolved = resolve_interface_state_point(
                brass.card(),
                &point,
                std::slice::from_ref(&cor_req),
                MaterialPropertySelection::SingleClaimOnly,
            )
            .unwrap_or_else(|error| {
                panic!("glass-brass {diam_m} m at {vel} m/s failed: {error:?}")
            });
            let prop = resolved
                .property("coefficient-of-restitution")
                .expect("resolved cor");
            assert_eq!(prop.value_si().to_bits(), expected_cor.to_bits());
        }
    }
    let midpoint_2mm = QueryPoint::new()
        .with("impact_velocity", 1.90)
        .expect("finite v")
        .with("grain_diameter", 0.002)
        .expect("finite d")
        .with("source_temperature_ambient_unstated", 1.0)
        .expect("finite flag");
    let interp = resolve_interface_state_point(
        brass.card(),
        &midpoint_2mm,
        std::slice::from_ref(&cor_req),
        MaterialPropertySelection::SingleClaimOnly,
    )
    .expect("2mm glass-brass interpolates linearly at 1.90 m/s")
    .property("coefficient-of-restitution")
    .expect("resolved cor")
    .value_si();
    assert!(
        (interp - 0.79).abs() < 1e-12,
        "expected linear midpoint 0.79 at 1.90 m/s, got {interp}"
    );
    let untested_diam = QueryPoint::new()
        .with("impact_velocity", 2.06)
        .expect("finite v")
        .with("grain_diameter", 0.005)
        .expect("finite d")
        .with("source_temperature_ambient_unstated", 1.0)
        .expect("finite flag");
    assert!(
        resolve_interface_state_point(
            brass.card(),
            &untested_diam,
            std::slice::from_ref(&cor_req),
            MaterialPropertySelection::SingleClaimOnly,
        )
        .is_err(),
        "glass-brass resolved at untested 5 mm grain diameter"
    );
    assert!(brass_decisions.contains("\"reason_code\":\"interface_context_admitted\""));
}
