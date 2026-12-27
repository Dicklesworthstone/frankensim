//! Full-stack M12 (`frankensim-7sga6.1.12`) persistent-store E2E verification
//! executed against all 7 committed `data/matdb/seed-v1/` electrical-steel and
//! permanent-magnet decks:
//!   - Electrical steel (M19 — three distinct, non-fused decks):
//!       `nasa-tn-d-8184-m19-material-deck` (`nasa-tn-d-8184-m19-silicon-steel-material-deck`)
//!       `nasa-cr-4538-tempel-24n208-m19` (`nasa-cr-4538-tempel-24n208-annealed-m19-rating`)
//!       `torrent-2018-m19-steinmetz-inputs` (`torrent-2018-m19-steinmetz-inputs`)
//!   - NdFeB N42 sintered permanent magnets (two distinct decks):
//!       `jinshan-n42-pristine-temperature` (`jinshan-n42-pristine-sintered-temperature-endpoints`)
//!       `ngyc-n42-sintered-nickel-coated` (`ngyc-n42-sintered-ndfeb-nickel-coated-cubes`)
//!   - Y30 strontium-ferrite permanent magnets (two distinct decks):
//!       `kim-baek-2026-y30-afcp-demagnetization` (`kim-baek-2026-y30-afcp-application-demagnetization`)
//!       `sjolund-2020-y30-catalog-model-inputs` (`sjolund-2020-y30-catalog-model-inputs`)
//! -> `target/debug/xtask matdb-pack`
//! -> persistent FrankenSQLite `MaterialStore` (ingest -> seal -> close -> reopen -> discover -> load)
//! -> exact units/domain/non-transfer verification:
//!    - NASA-TN-D-8184 tabulated 14-point B(H) curve & 400 Hz / 0.3556 mm loss reference,
//!      Tempel 24N208 60 Hz / 0.635 mm manufacturer rating, Torrent 2018 Cogent M290-50A
//!      0.50 mm sinusoidal Eq. 4 + Eq. 5 loss separation & gauge non-transfer (50 Hz 1.5 T =
//!      2.912 W/kg vs 400 Hz 1.0 T = 50.65 W/kg vs NASA 20.72 W/kg)
//!    - Opposing magnet thermal weakening: Jinshan N42 hot weakening (25 -> 120 degC: Br drops
//!      1.275 -> 1.118 T, Hcj drops 57.2% from 960.5 -> 411.4 kA/m) vs Kim-Baek Y30 cold
//!      weakening (20 -> -40 degC: overload demagnetization rises 13.5x from 1.654% -> 22.396%)
//!    - Explicit source-conflict retention on NGYC N42 (318.3 kJ/m^3 vs 42 MGOe = 334.225 kJ/m^3
//!      raises Ambiguous under SingleClaimOnly; both claims retained!)
//!    - Sjölund 2020 Eq. 2 derived relative permeability identity mu_r = Br^2 / (4 mu_0 BHmax)
//!      checked to < 1e-12 with explicit non-recoil-measurement guard
//!    - Off-knot, out-of-domain, non-sinusoidal, and cross-product refusals + bitwise replay.

#![deny(unsafe_code)]

use std::f64::consts::PI;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use fs_blake3::ContentHash;
use fs_matdb::{
    MatDbError, MaterialStateId, NormalizedMaterialCardPack, NormalizedPack, PropertyKey,
    QueryPoint, SelectionPolicy,
};
use fs_matdb_store::{
    CatalogPack, DiscoveryDomain, DiscoveryRequest, DiscoveryStatus, DiscoveryTarget,
    MaterialStore,
};
use fs_material::graph::LawRegistry;
use fs_qty::{Dims, Pressure};

const NASA_M19_DIR: &str = "nasa-tn-d-8184-m19-material-deck";
const NASA_M19_ID: &str = "nasa-tn-d-8184-m19-silicon-steel-material-deck";
const TEMPEL_M19_DIR: &str = "nasa-cr-4538-tempel-24n208-m19";
const TEMPEL_M19_ID: &str = "nasa-cr-4538-tempel-24n208-annealed-m19-rating";
const TORRENT_M19_DIR: &str = "torrent-2018-m19-steinmetz-inputs";
const TORRENT_M19_ID: &str = "torrent-2018-m19-steinmetz-inputs";
const JINSHAN_N42_DIR: &str = "jinshan-n42-pristine-temperature";
const JINSHAN_N42_ID: &str = "jinshan-n42-pristine-sintered-temperature-endpoints";
const NGYC_N42_DIR: &str = "ngyc-n42-sintered-nickel-coated";
const NGYC_N42_ID: &str = "ngyc-n42-sintered-ndfeb-nickel-coated-cubes";
const KIM_Y30_DIR: &str = "kim-baek-2026-y30-afcp-demagnetization";
const KIM_Y30_ID: &str = "kim-baek-2026-y30-afcp-application-demagnetization";
const SJOLUND_Y30_DIR: &str = "sjolund-2020-y30-catalog-model-inputs";
const SJOLUND_Y30_ID: &str = "sjolund-2020-y30-catalog-model-inputs";

const LENGTH_DIMS: Dims = Dims([1, 0, 0, 0, 0, 0]);
const INV_TEMP_DIMS: Dims = Dims([0, 0, 0, -1, 0, 0]);
const SPECIFIC_POWER_DIMS: Dims = Dims([2, 0, -3, 0, 0, 0]);
const B_FIELD_DIMS: Dims = Dims([0, 1, -2, 0, -1, 0]);
const H_FIELD_DIMS: Dims = Dims([-1, 0, 0, 0, 1, 0]);
const MU0: f64 = 4.0 * PI * 1e-7;

static NEXT_TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

fn xtask_bin() -> PathBuf {
    let bin = workspace_root().join("target/debug/xtask");
    assert!(
        bin.is_file(),
        "expected built xtask binary at {} for matdb-pack compilation",
        bin.display()
    );
    bin
}

fn scratch_dir(tag: &str) -> PathBuf {
    let stamp_ns = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let seq = NEXT_TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "frankensim-m12-magnetic-{tag}-{}-{stamp_ns}-{seq}",
        std::process::id()
    ));
    std::fs::create_dir(&dir).expect("create scratch dir");
    dir
}

fn compile_pack(scratch: &Path, dir_slug: &str, expected_id: &str) -> NormalizedPack {
    let root = workspace_root();
    let out = scratch.join(format!("{dir_slug}.fsmatpk"));
    let run = Command::new(xtask_bin())
        .args(["matdb-pack", "--manifest"])
        .arg(root.join(format!("data/matdb/seed-v1/{dir_slug}/manifest.tsv")))
        .arg("--out")
        .arg(&out)
        .env("CARGO_WORKSPACE_DIR", &root)
        .current_dir(&root)
        .output()
        .expect("run xtask matdb-pack");
    assert!(
        run.status.success(),
        "matdb-pack failed for {dir_slug}: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    let bytes = std::fs::read(&out).expect("read pack");
    let decoded = NormalizedPack::from_bytes(&bytes).expect("decode pack");
    let verified =
        NormalizedPack::from_bytes_verified(decoded.content_hash(), &bytes).expect("verify pack");
    assert_eq!(verified.to_bytes(), bytes);
    assert_eq!(verified.pack_id(), expected_id);
    verified
}

fn build_reopened_m12_store(tag: &str) -> MaterialStore {
    let dir = scratch_dir(tag);
    let db = dir.join("m12-magnetic.db");
    let db_str = db.to_string_lossy().into_owned();
    let specs = [
        (NASA_M19_DIR, NASA_M19_ID),
        (TEMPEL_M19_DIR, TEMPEL_M19_ID),
        (TORRENT_M19_DIR, TORRENT_M19_ID),
        (JINSHAN_N42_DIR, JINSHAN_N42_ID),
        (NGYC_N42_DIR, NGYC_N42_ID),
        (KIM_Y30_DIR, KIM_Y30_ID),
        (SJOLUND_Y30_DIR, SJOLUND_Y30_ID),
    ];
    let expected: Vec<(&str, ContentHash)> = {
        let store = MaterialStore::open(&db_str).expect("open store");
        let mut catalog = Vec::with_capacity(specs.len());
        let mut hashes = Vec::with_capacity(specs.len());
        for (dir_slug, pack_id) in specs {
            let raw = compile_pack(&dir, dir_slug, pack_id);
            let card = NormalizedMaterialCardPack::new(
                MaterialStateId {
                    chemistry: format!("source-pack:{pack_id}"),
                    phase: "solid".into(),
                    process: "m12-magnetic-materials".into(),
                    revision: 0,
                },
                raw,
            )
            .expect("wrap card");
            hashes.push((pack_id, card.content_hash()));
            catalog.push(CatalogPack::MaterialCard(card));
        }
        store.ingest_bundle(&catalog).expect("ingest M12 bundle");
        let _seal = store.seal_corpus().expect("seal corpus");
        hashes
    };

    let reopened = MaterialStore::open(&db_str).expect("reopen store");
    reopened.require_sealed().expect("store sealed");
    for (pack_id, hash) in expected {
        reopened.verify_index(pack_id).expect("verify index");
        let loaded = reopened.load_catalog_pack(pack_id).expect("load pack");
        assert_eq!(loaded.content_hash(), hash);
    }
    reopened
}

fn load_pack(store: &MaterialStore, pack_id: &str) -> NormalizedPack {
    match store.load_catalog_pack(pack_id).expect("load card") {
        CatalogPack::MaterialCard(card) => card.claims_pack().clone(),
        other => panic!("expected MaterialCard for {pack_id}, got {other:?}"),
    }
}

/// Manifest v1 packs store validity axes untyped in normalized SI units.
fn axes(mut q: QueryPoint, pairs: &[(&str, f64)]) -> QueryPoint {
    for &(axis, value) in pairs {
        q = q.with(axis, value).expect("set axis");
    }
    q
}

fn query_value(pack: &NormalizedPack, key: &PropertyKey, q: &QueryPoint) -> f64 {
    let ans = pack
        .claims()
        .query_typed(key, q, SelectionPolicy::SingleClaimOnly)
        .expect("query property");
    pack.claims().verify_receipt(&ans.receipt).unwrap();
    ans.evidence.value.value
}

fn torrent_query(freq_hz: f64, b_t: f64, sinusoidal: f64) -> QueryPoint {
    axes(
        QueryPoint::new(),
        &[
            ("source_fit_frequency", freq_hz),
            ("source_fit_flux_density", b_t),
            ("source_material_nomenclature_is_m19_m290_50a", 1.0),
            ("source_excitation_is_sinusoidal", sinusoidal),
            ("source_manufacturer_cogent_electrical_steel", 1.0),
            ("source_product_process_anneal_coating_lot_known", 0.0),
            ("source_magnetic_loss_test_method_and_temperature_known", 0.0),
            ("source_fit_uncertainty_dispersion_known", 0.0),
            ("source_coefficients_portable_without_source_equations", 0.0),
            ("source_is_reported_fit_not_executable_pack_model", 1.0),
            ("source_bh_curve_reported", 0.0),
        ],
    )
}

#[test]
fn m12_electrical_steel_three_m19_decks_non_fusion_and_steinmetz_loss_separation() {
    let store = build_reopened_m12_store("m19-steels");
    let registry = LawRegistry::new();

    // 1. NASA-TN-D-8184: 14-point tabulated B(H) magnetization curve + 400 Hz / 0.3556 mm loss ref.
    let nasa = load_pack(&store, NASA_M19_ID);
    let bh_key = PropertyKey::new("magnetic_flux_density", B_FIELD_DIMS);
    let nasa_bh_query = |h_a_m: f64| {
        axes(
            QueryPoint::new(),
            &[
                ("magnetic_field_strength", h_a_m),
                ("source_material_grade_m19", 1.0),
                ("source_curve_points_printed_not_digitized", 1.0),
                ("source_manufacturer_known", 0.0),
                ("source_processing_anneal_state_known", 0.0),
                ("source_lamination_thickness_known", 0.0),
                ("source_magnetic_test_method_known", 0.0),
                ("source_test_frequency_known", 0.0),
                ("source_test_temperature_known", 0.0),
                ("source_chemistry_known", 0.0),
                ("source_waveform_known", 0.0),
                ("source_direction_known", 0.0),
            ],
        )
    };
    let b_lo = query_value(&nasa, &bh_key, &nasa_bh_query(51.1811023622047));
    let b_mid = query_value(&nasa, &bh_key, &nasa_bh_query(826.771653543307));
    let b_hi = query_value(&nasa, &bh_key, &nasa_bh_query(7283.46456692913));
    assert!((b_lo - 0.403000806001612).abs() < 1e-12);
    assert!((b_mid - 1.39500279000558).abs() < 1e-12);
    assert!((b_hi - 1.79800359600719).abs() < 1e-12);
    // Curve is strictly tabulated (no unauthored semilog interpolation): off-knot H must refuse.
    assert!(
        nasa.claims()
            .query_typed(&bh_key, &nasa_bh_query(500.0), SelectionPolicy::SingleClaimOnly)
            .is_err()
    );

    let nasa_loss_q = axes(
        QueryPoint::new(),
        &[
            ("frequency", 400.0),
            ("magnetic_flux_density", 0.9997519995039992),
            ("lamination_thickness", 0.0003556),
            ("source_material_grade_m19", 1.0),
            ("source_manufacturer_known", 0.0),
            ("source_chemistry_known", 0.0),
            ("source_processing_anneal_state_known", 0.0),
            ("source_magnetic_test_method_known", 0.0),
            ("source_test_temperature_known", 0.0),
            ("source_waveform_known", 0.0),
            ("source_direction_known", 0.0),
        ],
    );
    let nasa_loss_w_kg = query_value(
        &nasa,
        &PropertyKey::new("specific_core_loss", SPECIFIC_POWER_DIMS),
        &nasa_loss_q,
    );
    // 9.4 W/lb / 0.45359237 kg/lb = 20.7234526 W/kg.
    assert!((nasa_loss_w_kg - 9.4 / 0.45359237).abs() < 1e-9);

    // 2. Tempel 24N208 (NASA-CR-4538): 0.025 in (0.635 mm), 60 Hz, 1.5 T, 2.08 W/lb = 4.5856 W/kg.
    let tempel = load_pack(&store, TEMPEL_M19_ID);
    let tempel_q = axes(
        QueryPoint::new(),
        &[
            ("frequency", 60.0),
            ("magnetic_flux_density", 1.5),
            ("lamination_thickness", 0.000635),
            ("source_with_grain_fraction", 0.50),
            ("source_manufacturer_tempel_steel", 1.0),
            ("source_product_24n208", 1.0),
            ("source_material_grade_m19", 1.0),
            ("source_nonoriented_state", 1.0),
            ("source_annealed_state", 1.0),
            ("source_nominal_silicon_mass_fraction", 0.03),
            ("source_manufacturer_rating", 1.0),
            ("source_report_author_measurement", 0.0),
            ("source_product_lot_known", 0.0),
            ("source_anneal_schedule_known", 0.0),
            ("source_surface_insulation_known", 0.0),
            ("source_magnetic_test_method_known", 0.0),
            ("source_waveform_known", 0.0),
            ("source_test_temperature_known", 0.0),
            ("source_rating_bound_semantics_known", 0.0),
            ("source_loss_includes_eddy_current_known", 0.0),
            ("source_loss_is_hysteresis_only_known", 0.0),
            ("source_repeats_and_dispersion_known", 0.0),
        ],
    );
    let tempel_loss_w_kg = query_value(
        &tempel,
        &PropertyKey::new("specific_hysteresis_loss_rating", SPECIFIC_POWER_DIMS),
        &tempel_q,
    );
    assert!((tempel_loss_w_kg - 2.08 / 0.45359237).abs() < 1e-9);

    // 3. Torrent 2018 Cogent M290-50A (0.50 mm): discover via SQL, read Eq. 4 & Eq. 5
    //    parameters from the reopened pack, verify separated hysteresis + eddy loss and
    //    gauge non-transfer against NASA's thinner 0.3556 mm sheet.
    let q_50_1p5 = torrent_query(50.0, 1.5, 1.0);
    let disc_torrent = store
        .discover(
            &DiscoveryRequest {
                target: DiscoveryTarget::Materials,
                properties: vec![
                    PropertyKey::new("equation_4_reported_k_h_numeric", Dims::NONE),
                    PropertyKey::new("equation_5_reported_k_f_numeric", Dims::NONE),
                    PropertyKey::new("equation_5_sheet_thickness_e", LENGTH_DIMS),
                ],
                models: vec![],
                domain: DiscoveryDomain::LocalState(q_50_1p5.clone()),
                selection: SelectionPolicy::SingleClaimOnly,
            },
            &registry,
        )
        .expect("discover Torrent M19");
    let complete_torrent: Vec<&str> = disc_torrent
        .candidates
        .iter()
        .filter(|c| c.status == DiscoveryStatus::Complete)
        .map(|c| c.pack.pack_id.as_str())
        .collect();
    assert_eq!(complete_torrent, vec![TORRENT_M19_ID]);

    let torrent = load_pack(&store, TORRENT_M19_ID);
    let k_h = query_value(&torrent, &PropertyKey::new("equation_4_reported_k_h_numeric", Dims::NONE), &q_50_1p5);
    let exp_a = query_value(&torrent, &PropertyKey::new("equation_4_frequency_exponent_a", Dims::NONE), &q_50_1p5);
    let exp_n = query_value(&torrent, &PropertyKey::new("equation_4_flux_density_exponent_n", Dims::NONE), &q_50_1p5);
    let s4 = query_value(&torrent, &PropertyKey::new("equation_4_reported_output_scale_numeric", Dims::NONE), &q_50_1p5);
    let k_f = query_value(&torrent, &PropertyKey::new("equation_5_reported_k_f_numeric", Dims::NONE), &q_50_1p5);
    let exp_x = query_value(&torrent, &PropertyKey::new("equation_5_frequency_exponent_x", Dims::NONE), &q_50_1p5);
    let e_m = query_value(&torrent, &PropertyKey::new("equation_5_sheet_thickness_e", LENGTH_DIMS), &q_50_1p5);
    let exp_y = query_value(&torrent, &PropertyKey::new("equation_5_thickness_exponent_y", Dims::NONE), &q_50_1p5);
    let exp_z = query_value(&torrent, &PropertyKey::new("equation_5_flux_density_exponent_z", Dims::NONE), &q_50_1p5);
    let s5 = query_value(&torrent, &PropertyKey::new("equation_5_reported_output_scale_numeric", Dims::NONE), &q_50_1p5);

    // Torrent Eqs. 4 & 5 give W/dm^3; with rho_si_steel = 7650 kg/m^3 -> 1 W/dm^3 = 1000/7650 W/kg.
    // Wait: Torrent's printed Eqs. 4 & 5 (Section 3.2) yield W/kg directly when e is in mm? Check:
    // At 50 Hz, 1.5 T: s4 * k_h * 50^1.2 * 1.5^2 = 0.01 * 4.8 * 109.336 * 2.25 = 11.808 W/dm^3
    // -> 11.808 / 7.65 = 1.5436 W/kg hysteresis;
    // s5 * k_f * 50^2.05 * (0.0005)^2 * 1.5^2.05 = 100 * 60 * 3040.7 * 2.5e-7 * 2.296 = 10.471 W/dm^3
    // -> 10.471 / 7.65 = 1.3688 W/kg eddy; total = 2.912 W/kg (matches EN 10106 M290-50A 2.90 W/kg!).
    let eval_torrent_w_kg = |f_hz: f64, b_t: f64| -> (f64, f64) {
        let p_h = s4 * k_h * f_hz.powf(exp_a) * b_t.powf(exp_n) / 7.65;
        let p_e = s5 * k_f * f_hz.powf(exp_x) * e_m.powf(exp_y) * b_t.powf(exp_z) / 7.65;
        (p_h, p_e)
    };
    let (ph_50, pe_50) = eval_torrent_w_kg(50.0, 1.5);
    assert!((ph_50 + pe_50 - 2.912).abs() < 0.01, "50 Hz 1.5 T total = {}", ph_50 + pe_50);
    // Gauge non-transfer at 400 Hz, 1.0 T: 0.50 mm M290-50A exceeds 0.3556 mm NASA M19 by > 2.4x!
    let (ph_400, pe_400) = eval_torrent_w_kg(400.0, 1.0);
    assert!(ph_400 + pe_400 > 2.4 * nasa_loss_w_kg);

    // Refusals: non-sinusoidal (PWM) excitation, frequency > 1000 Hz, B > 1.5 T, and B-H on Torrent.
    for bad in [
        torrent_query(50.0, 1.5, 0.0),
        torrent_query(1500.0, 1.0, 1.0),
        torrent_query(400.0, 1.8, 1.0),
    ] {
        assert!(
            torrent
                .claims()
                .query_typed(&PropertyKey::new("equation_4_reported_k_h_numeric", Dims::NONE), &bad, SelectionPolicy::SingleClaimOnly)
                .is_err()
        );
    }
    assert!(
        torrent
            .claims()
            .query_typed(&bh_key, &q_50_1p5, SelectionPolicy::SingleClaimOnly)
            .is_err()
    );
}

#[test]
fn m12_permanent_magnets_hot_n42_vs_cold_y30_source_conflict_and_eq2_identity() {
    let store = build_reopened_m12_store("permanent-magnets");

    // 1. Jinshan N42 pristine sintered NdFeB: hot weakening 25 degC (298.15 K) -> 120 degC (393.15 K).
    let jinshan = load_pack(&store, JINSHAN_N42_ID);
    let br_key = PropertyKey::new("remanent_flux_density", B_FIELD_DIMS);
    let hcj_key = PropertyKey::new("intrinsic_coercive_field_strength", H_FIELD_DIMS);
    let bhmax_key = PropertyKey::new("maximum_magnetic_energy_product", Pressure::DIMS);
    let alpha_key = PropertyKey::new("remanence_temperature_coefficient", INV_TEMP_DIMS);
    let beta_key = PropertyKey::new("coercivity_temperature_coefficient", INV_TEMP_DIMS);

    let jinshan_ep_q = |t_k: f64| {
        axes(
            QueryPoint::new(),
            &[
                ("temperature", t_k),
                ("source_instrument_nim_6500c", 1.0),
                ("source_authors_heat_treatment_applied", 0.0),
                ("source_supplier_production_lot_known", 0.0),
                ("source_composition_known", 0.0),
                ("source_temperature_control_method_known", 0.0),
            ],
        )
    };
    let br_25 = query_value(&jinshan, &br_key, &jinshan_ep_q(298.15));
    let br_120 = query_value(&jinshan, &br_key, &jinshan_ep_q(393.15));
    let hcj_25 = query_value(&jinshan, &hcj_key, &jinshan_ep_q(298.15));
    let hcj_120 = query_value(&jinshan, &hcj_key, &jinshan_ep_q(393.15));
    let bh_25 = query_value(&jinshan, &bhmax_key, &jinshan_ep_q(298.15));
    let bh_120 = query_value(&jinshan, &bhmax_key, &jinshan_ep_q(393.15));
    assert!((br_25 - 1.275).abs() < 1e-12 && (br_120 - 1.118).abs() < 1e-12);
    assert!((hcj_25 - 960_500.0815595882).abs() < 1e-3);
    assert!((hcj_120 - 411_415.5278925494).abs() < 1e-3);
    assert!(bh_25 > bh_120 && (hcj_25 - hcj_120) / hcj_25 > 0.57);

    // Table 2 interval-average coefficients are distinct claims on [25, 120] degC; 150 degC refused!
    let jinshan_coeff_q = |t_k: f64| {
        axes(
            QueryPoint::new(),
            &[
                ("temperature", t_k),
                ("source_coefficient_uses_25c_and_120c_endpoints", 1.0),
                ("source_rounded_endpoints_reproduce_printed_coefficient_exactly", 0.0),
                ("source_authors_heat_treatment_applied", 0.0),
                ("source_supplier_production_lot_known", 0.0),
                ("source_composition_known", 0.0),
            ],
        )
    };
    assert!((query_value(&jinshan, &alpha_key, &jinshan_coeff_q(350.0)) + 0.00129).abs() < 1e-12);
    assert!((query_value(&jinshan, &beta_key, &jinshan_coeff_q(350.0)) + 0.00602).abs() < 1e-12);
    assert!(
        jinshan
            .claims()
            .query_typed(&br_key, &jinshan_ep_q(423.15), SelectionPolicy::SingleClaimOnly)
            .is_err()
    );
    assert!(
        jinshan
            .claims()
            .query_typed(&alpha_key, &jinshan_coeff_q(423.15), SelectionPolicy::SingleClaimOnly)
            .is_err()
    );

    // 2. NGYC N42 cubes: preserves conflicting 318.3 kJ/m^3 vs 42 MGOe (334.225 kJ/m^3)
    //    as two distinct claims so SingleClaimOnly refuses with AmbiguousSelection!
    let ngyc = load_pack(&store, NGYC_N42_ID);
    let ngyc_q = axes(
        QueryPoint::new(),
        &[
            ("source_magnetic_test_temperature_known", 0.0),
            ("source_magnetic_test_method_known", 0.0),
        ],
    );
    assert!((query_value(&ngyc, &br_key, &ngyc_q) - 1.350).abs() < 1e-12);
    assert!(
        (query_value(&ngyc, &PropertyKey::new("coercive_field_strength", H_FIELD_DIMS), &ngyc_q)
            - 923_000.0)
            .abs()
            < 1e-6
    );
    assert!(matches!(
        ngyc.claims().query_typed(&bhmax_key, &ngyc_q, SelectionPolicy::SingleClaimOnly),
        Err(MatDbError::AmbiguousSelection { .. })
    ));

    // 3. Kim-Baek 2026 Y30 ferrite AFCP demagnetization: cold weakening (20 -> -40 degC
    //    jumps 13.5x from 1.654% to 22.396%), guarded against laundering into intrinsic limit.
    let kim = load_pack(&store, KIM_Y30_ID);
    let demag_key = PropertyKey::new("application_model_maximum_demagnetization_fraction", Dims::NONE);
    let kim_q = |t_k: f64, intrinsic_flag: f64| {
        axes(
            QueryPoint::new(),
            &[
                ("temperature", t_k),
                ("rotational_frequency", 100.0),
                ("source_motor_output_power", 750.0),
                ("source_optimal_model_magnet_volume", 0.00006016),
                ("source_maximum_stator_magnetic_field_strength", 256_490.0),
                ("source_current_multiplier_relative_to_rated", 5.0),
                ("source_grade_label_y30", 1.0),
                ("source_result_is_3d_fea", 1.0),
                ("source_coefficient_is_spatial_maximum", 1.0),
                ("source_equation_uses_post_field_recoil_flux_density", 1.0),
                ("source_magnet_supplier_process_composition_lot_known", 0.0),
                ("source_fea_software_mesh_convergence_known", 0.0),
                ("source_bh_curve_points_tabulated", 0.0),
                ("source_recoil_relative_permeability_known", 0.0),
                ("source_experimental_prototype_validation_performed", 0.0),
                ("source_intrinsic_material_limit_claimed", intrinsic_flag),
                ("source_uncertainty_dispersion_known", 0.0),
            ],
        )
    };
    let d_20c = query_value(&kim, &demag_key, &kim_q(273.15 + 20.0, 0.0));
    let d_m40c = query_value(&kim, &demag_key, &kim_q(273.15 - 40.0, 0.0));
    assert!((d_20c - 0.01654).abs() < 1e-12 && (d_m40c - 0.22396).abs() < 1e-12);
    assert!(d_m40c / d_20c > 13.5);
    // Refuses claiming intrinsic material limit = 1 or unmeasured temperature (0 degC).
    assert!(
        kim.claims()
            .query_typed(&demag_key, &kim_q(293.15, 1.0), SelectionPolicy::SingleClaimOnly)
            .is_err()
    );
    assert!(
        kim.claims()
            .query_typed(&demag_key, &kim_q(273.15, 0.0), SelectionPolicy::SingleClaimOnly)
            .is_err()
    );

    // 4. Sjölund 2020 Y30 catalog midpoints + exact Eq. 2 derived permeability identity:
    //    mu_r = Br^2 / (4 * mu_0 * BHmax), guarded with source_model_mu_is_measured_recoil_mu=0.
    let sjolund = load_pack(&store, SJOLUND_Y30_ID);
    let sjolund_base = axes(
        QueryPoint::new(),
        &[
            ("source_simulation_temperature", 293.15),
            ("source_catalog_grade_y30", 1.0),
            ("source_catalog_midpoint_used", 1.0),
            ("source_physical_product_identified", 0.0),
            ("source_product_supplier_identified", 0.0),
            ("source_production_lot_known", 0.0),
            ("source_composition_known", 0.0),
            ("source_sinter_process_known", 0.0),
            ("source_magnetic_test_temperature_known", 0.0),
            ("source_magnetic_test_method_known", 0.0),
        ],
    );
    let br_y30 = query_value(&sjolund, &br_key, &sjolund_base);
    let bh_y30 = query_value(&sjolund, &bhmax_key, &sjolund_base);
    assert!((br_y30 - 0.385).abs() < 1e-12 && (bh_y30 - 28_000.0).abs() < 1e-9);
    let mu_q = axes(
        sjolund_base,
        &[
            ("source_model_mu_equation_2_derived", 1.0),
            ("source_model_mu_is_measured_recoil_mu", 0.0),
            ("source_minor_loop_recoil_data_known", 0.0),
        ],
    );
    let mu_r = query_value(&sjolund, &PropertyKey::new("model_relative_permeability", Dims::NONE), &mu_q);
    let mu_r_exact = (br_y30 * br_y30) / (4.0 * MU0 * bh_y30);
    assert!((mu_r - mu_r_exact).abs() < 1e-12, "mu_r={mu_r} vs exact {mu_r_exact}");
    // N42 remanence is > 3.3x Y30 ferrite remanence (NdFeB vs ceramic ferrite flux density gap).
    assert!(br_25 / br_y30 > 3.3);

    // Bitwise replay check across reopened store reads.
    let br_25_replay = query_value(&load_pack(&store, JINSHAN_N42_ID), &br_key, &jinshan_ep_q(298.15));
    assert_eq!(br_25.to_bits(), br_25_replay.to_bits());
}
