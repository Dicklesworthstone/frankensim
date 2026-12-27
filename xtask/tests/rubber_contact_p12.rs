//! Full-stack P12 (`frankensim-7sga6.3.12`) E2E verification:
//! committed `data/matdb/seed-v1/` P09 bulk elastomer compounds (`smooth-sil-950-malatsi2025`,
//! `epdm-keltan2450-buchen2021`) + ordered rubber interface decks
//! (`rouleau-2015-self-adhesive-rubber-shear-interface`,
//!  `sandeep-2020-glass-rubber-air-impact-interface`, plus non-rubber control
//!  `sandeep-2020-glass-granite-air-impact-interface`)
//!   -> `xtask matdb-pack` (deterministic source compiler)
//!   -> persistent FrankenSQLite `fs_matdb_store::MaterialStore` (ingest -> seal -> close -> reopen -> discover -> load)
//!   -> `fs_contact::elastomer_contact::{CompliantElastomerPad, ElastomerContactPadComponent,
//!      OrderedViscoShearInterface, OrderedRestitutionImpactInterface}`.

#![deny(unsafe_code)]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use fs_blake3::ContentHash;
use fs_contact::elastomer_contact::{
    CompliantElastomerPad, ElastomerContactError, ElastomerContactInterfaceBinding,
    OrderedRestitutionImpactInterface, OrderedViscoShearInterface,
};
use fs_matdb::{
    InterfaceSystemCard, MaterialCard, MaterialStateId, NormalizedInterfacePack,
    NormalizedMaterialCardPack, NormalizedPack, PropertyKey, QueryPoint, SelectionPolicy,
};
use fs_matdb_store::{
    CatalogPack, DiscoveryDomain, DiscoveryRequest, DiscoveryStatus, DiscoveryTarget,
    MaterialStore, PackKind,
};
use fs_material::graph::LawRegistry;
use fs_material::state_point::MaterialPropertySelection;
use fs_material::visco::source::{
    PronyReferenceLimits, PronyReferenceRequest, ResolvedPronyReference,
};
use fs_qty::{Dims, Pressure, QuantitySpec, Velocity};

const TIME_DIMS: Dims = Dims([0, 0, 1, 0, 0, 0]);
const STIFFNESS_DIMS: Dims = Dims([0, 1, -2, 0, 0, 0]);

const SMOOTH_SIL_950: &str = "smooth-sil-950-malatsi2025";
const EPDM_KELTAN_2450: &str = "epdm-keltan2450-buchen2021";
const ROULEAU_SHEAR: &str = "rouleau-2015-self-adhesive-rubber-shear-interface";
const SANDEEP_GLASS_RUBBER: &str = "sandeep-2020-glass-rubber-air-impact-interface";
const SANDEEP_GLASS_GRANITE: &str = "sandeep-2020-glass-granite-air-impact-interface";

static NEXT_TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn scratch_dir(tag: &str) -> PathBuf {
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("system clock")
        .as_nanos();
    let seq = NEXT_TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "frankensim-p12-{tag}-{}-{nonce}-{seq}",
        std::process::id()
    ));
    std::fs::create_dir(&dir).expect("create fresh scratch dir");
    dir
}

fn compile_material_pack(scratch: &Path, slug: &str) -> NormalizedPack {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("workspace root");
    let out_path = scratch.join(format!("{slug}.fsmatpk"));
    let output = Command::new(env!("CARGO_BIN_EXE_xtask"))
        .args(["matdb-pack", "--manifest"])
        .arg(root.join(format!("data/matdb/seed-v1/{slug}/manifest.tsv")))
        .arg("--out")
        .arg(&out_path)
        .env("CARGO_WORKSPACE_DIR", root)
        .current_dir(root)
        .output()
        .expect("spawn xtask matdb-pack");
    assert!(
        output.status.success(),
        "xtask matdb-pack failed for {slug}:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let bytes = std::fs::read(&out_path).expect("read compiled material pack bytes");
    let decoded = NormalizedPack::from_bytes(&bytes).expect("decode material pack");
    let pack = NormalizedPack::from_bytes_verified(decoded.content_hash(), &bytes)
        .expect("verify material pack hash");
    assert_eq!(pack.to_bytes(), bytes);
    assert_eq!(pack.pack_id(), slug);
    pack
}

fn compile_interface_pack(scratch: &Path, slug: &str) -> NormalizedInterfacePack {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("workspace root");
    let out_path = scratch.join(format!("{slug}.fsintpk"));
    let output = Command::new(env!("CARGO_BIN_EXE_xtask"))
        .args(["matdb-pack", "--manifest"])
        .arg(root.join(format!("data/matdb/seed-v1/{slug}/manifest.tsv")))
        .arg("--out")
        .arg(&out_path)
        .env("CARGO_WORKSPACE_DIR", root)
        .current_dir(root)
        .output()
        .expect("spawn xtask matdb-pack");
    assert!(
        output.status.success(),
        "xtask matdb-pack failed for {slug}:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let bytes = std::fs::read(&out_path).expect("read compiled interface pack bytes");
    let decoded = NormalizedInterfacePack::from_bytes(&bytes).expect("decode interface pack");
    let pack = NormalizedInterfacePack::from_bytes_verified(decoded.content_hash(), &bytes)
        .expect("verify interface pack hash");
    assert_eq!(pack.to_bytes(), bytes);
    assert_eq!(pack.pack_id(), slug);
    pack
}

fn build_reopened_elastomer_store(tag: &str) -> MaterialStore {
    let dir = scratch_dir(tag);
    let db_path = dir.join("p12-elastomer.db");
    let db_str = db_path.to_string_lossy().into_owned();

    let expected_hashes: Vec<(&str, ContentHash)> = {
        let store = MaterialStore::open(&db_str).expect("open store");
        let sil_pack = compile_material_pack(&dir, SMOOTH_SIL_950);
        let sil_card = NormalizedMaterialCardPack::new(
            MaterialStateId {
                chemistry: format!("source-pack:{SMOOTH_SIL_950}"),
                phase: "cured silicone elastomer".into(),
                process: "Smooth-Sil 950 Shore A 50 room-temp cast".into(),
                revision: 0,
            },
            sil_pack,
        )
        .expect("silicone material card pack");

        let epdm_pack = compile_material_pack(&dir, EPDM_KELTAN_2450);
        let epdm_card = NormalizedMaterialCardPack::new(
            MaterialStateId {
                chemistry: format!("source-pack:{EPDM_KELTAN_2450}"),
                phase: "pore-free filled EPDM elastomer".into(),
                process: "Keltan 2450 + 75 phr Corax N550".into(),
                revision: 0,
            },
            epdm_pack,
        )
        .expect("epdm material card pack");

        let rouleau_iface = compile_interface_pack(&dir, ROULEAU_SHEAR);
        let sandeep_rubber_iface = compile_interface_pack(&dir, SANDEEP_GLASS_RUBBER);
        let sandeep_granite_iface = compile_interface_pack(&dir, SANDEEP_GLASS_GRANITE);

        let hashes = vec![
            (SMOOTH_SIL_950, sil_card.content_hash()),
            (EPDM_KELTAN_2450, epdm_card.content_hash()),
            (ROULEAU_SHEAR, rouleau_iface.content_hash()),
            (SANDEEP_GLASS_RUBBER, sandeep_rubber_iface.content_hash()),
            (SANDEEP_GLASS_GRANITE, sandeep_granite_iface.content_hash()),
        ];

        store
            .ingest_bundle(&[
                CatalogPack::MaterialCard(sil_card),
                CatalogPack::MaterialCard(epdm_card),
                CatalogPack::Interface(rouleau_iface),
                CatalogPack::Interface(sandeep_rubber_iface),
                CatalogPack::Interface(sandeep_granite_iface),
            ])
            .expect("ingest P12 bundle");
        let _seal = store.seal_corpus().expect("seal corpus");
        hashes
    };

    // Reopen fresh from persistent FrankenSQLite database on disk.
    let reopened = MaterialStore::open(&db_str).expect("reopen store");
    reopened.require_sealed().expect("store must remain sealed");
    for (slug, expected) in expected_hashes {
        reopened
            .verify_index(slug)
            .unwrap_or_else(|e| panic!("verify_index({slug}): {e:?}"));
        let loaded = reopened
            .load_catalog_pack(slug)
            .unwrap_or_else(|e| panic!("load_catalog_pack({slug}): {e:?}"));
        assert_eq!(loaded.content_hash(), expected, "hash mismatch for {slug}");
    }
    reopened
}

fn load_material_card(store: &MaterialStore, slug: &str) -> MaterialCard {
    match store
        .load_catalog_pack(slug)
        .unwrap_or_else(|e| panic!("load {slug}: {e:?}"))
    {
        CatalogPack::MaterialCard(pack) => pack.card().clone(),
        other => panic!("expected MaterialCard for {slug}, got {other:?}"),
    }
}

fn load_interface_card(store: &MaterialStore, slug: &str) -> InterfaceSystemCard {
    match store
        .load_catalog_pack(slug)
        .unwrap_or_else(|e| panic!("load {slug}: {e:?}"))
    {
        CatalogPack::Interface(pack) => pack.card().clone(),
        other => panic!("expected Interface for {slug}, got {other:?}"),
    }
}

fn smooth_sil_query() -> QueryPoint {
    QueryPoint::new()
        .with_quantity("temperature-known", QuantitySpec::dimensional(Dims::NONE), 0.0)
        .unwrap()
        .with_quantity("preconditioned", QuantitySpec::dimensional(Dims::NONE), 1.0)
        .unwrap()
        .with_quantity(
            "test-speed",
            QuantitySpec::dimensional(Velocity::DIMS),
            0.000_833_333_333_333_333_4,
        )
        .unwrap()
        .with_quantity(
            "source-tensile-strain",
            QuantitySpec::dimensional(Dims::NONE),
            0.5,
        )
        .unwrap()
        .with_quantity("relaxation-time", QuantitySpec::dimensional(TIME_DIMS), 0.0)
        .unwrap()
}

fn epdm_query() -> QueryPoint {
    QueryPoint::new()
        .with_quantity("temperature-known", QuantitySpec::dimensional(Dims::NONE), 0.0)
        .unwrap()
        .with_quantity("pore-free", QuantitySpec::dimensional(Dims::NONE), 1.0)
        .unwrap()
        .with_quantity("test-speed", QuantitySpec::dimensional(Velocity::DIMS), 0.001)
        .unwrap()
        .with_quantity(
            "source-tensile-strain",
            QuantitySpec::dimensional(Dims::NONE),
            0.1,
        )
        .unwrap()
        .with_quantity("relaxation-time", QuantitySpec::dimensional(TIME_DIMS), 0.0)
        .unwrap()
}

#[test]
fn p12_store_reopen_discovery_and_bulk_elastomer_unilateral_contact_cycle() {
    let store = build_reopened_elastomer_store("bulk-contact");

    // 1. SQL discovery over reopened store locates BOTH bulk Prony compounds and ALL 3 interfaces.
    let mat_rows = store
        .packs(Some(PackKind::MaterialCard))
        .expect("list material cards");
    assert_eq!(mat_rows.len(), 2);
    let iface_rows = store
        .packs(Some(PackKind::Interface))
        .expect("list interfaces");
    assert_eq!(iface_rows.len(), 3);

    let registry = LawRegistry::new();
    let prony_disc = store
        .discover(
            &DiscoveryRequest {
                target: DiscoveryTarget::Materials,
                properties: vec![
                    PropertyKey::new("prony-equilibrium-modulus", Pressure::DIMS),
                    PropertyKey::new("prony-branch-count", Dims::NONE),
                ],
                models: vec![],
                domain: DiscoveryDomain::LocalState(smooth_sil_query()),
                selection: SelectionPolicy::SingleClaimOnly,
            },
            &registry,
        )
        .expect("discover silicone Prony bundle");
    assert!(
        prony_disc
            .candidates
            .iter()
            .any(|c| c.pack.pack_id == SMOOTH_SIL_950 && c.status == DiscoveryStatus::Complete),
        "Smooth-Sil 950 must be discovered as Complete at its declared state"
    );

    let epdm_disc = store
        .discover(
            &DiscoveryRequest {
                target: DiscoveryTarget::Materials,
                properties: vec![
                    PropertyKey::new("prony-equilibrium-modulus", Pressure::DIMS),
                    PropertyKey::new("prony-branch-count", Dims::NONE),
                ],
                models: vec![],
                domain: DiscoveryDomain::LocalState(epdm_query()),
                selection: SelectionPolicy::SingleClaimOnly,
            },
            &registry,
        )
        .expect("discover EPDM Prony bundle");
    assert!(
        epdm_disc
            .candidates
            .iter()
            .any(|c| c.pack.pack_id == EPDM_KELTAN_2450 && c.status == DiscoveryStatus::Complete),
        "Keltan 2450 EPDM must be discovered as Complete at its declared state"
    );

    // 2. Run BOTH sourced compounds through CompliantElastomerPad on identical geometry:
    //    L = 20 mm pad, A = 10 cm^2 (0.001 m^2), 0.1 mm initial clearance -> 0.4 mm compression
    //    (2% incremental strain) -> 400 s constant hold -> 2 s unloading to 0 -> 200 s free recovery.
    let sil_card = load_material_card(&store, SMOOTH_SIL_950);
    let epdm_card = load_material_card(&store, EPDM_KELTAN_2450);

    let req = PronyReferenceRequest {
        limits: PronyReferenceLimits {
            minimum_incremental_strain: -0.001,
            maximum_incremental_strain: 0.03,
            maximum_absolute_strain_rate_s: 0.05,
            maximum_elapsed_s: 1000.0,
        },
        original_length_axis: None,
        original_area_axis: None,
    };
    let sil_ref = ResolvedPronyReference::resolve(
        &sil_card,
        &smooth_sil_query(),
        &req,
        SelectionPolicy::SingleClaimOnly,
    )
    .expect("resolve Smooth-Sil 950");
    let epdm_ref = ResolvedPronyReference::resolve(
        &epdm_card,
        &epdm_query(),
        &req,
        SelectionPolicy::SingleClaimOnly,
    )
    .expect("resolve Keltan 2450 EPDM");

    let run_cycle = |reference: &ResolvedPronyReference, label: &str| {
        let mut pad = CompliantElastomerPad::new(
            reference.clone(),
            0.020,
            0.001,
            -0.0001,
            ElastomerContactInterfaceBinding::FrictionlessNormal,
        )
        .expect("new pad");

        let s_load = pad.advance_platen(0.0004, 2.5, [0.0, 0.0]).expect("load");
        let s_hold = pad.advance_platen(0.0004, 400.0, [0.0, 0.0]).expect("hold");
        let s_unload = pad.advance_platen(0.0, 2.0, [0.0, 0.0]).expect("unload");
        let s_recover = pad.advance_platen(0.0, 200.0, [0.0, 0.0]).expect("recover");

        println!(
            "{label}: F_peak={:.4} N -> F_hold400s={:.4} N (drop={:.2}%) -> liftoff_u={:.6} mm gap_unload={:.6} mm -> u_rec200s={:.6} mm | U_end={:.4e} J D_bulk={:.4e} J E_res={:.3e} J comp_res={:.3e} N",
            s_load.normal_force_n,
            s_hold.normal_force_n,
            100.0 * (1.0 - s_hold.normal_force_n / s_load.normal_force_n),
            s_unload.lift_off_compression_m.unwrap() * 1.0e3,
            s_unload.gap_m * 1.0e3,
            s_recover.pad_compression_m * 1.0e3,
            s_recover.stored_energy_j,
            s_recover.bulk_dissipated_energy_j,
            s_recover.bulk_energy_balance_residual_j,
            s_unload.normal_complementarity_residual_n,
        );

        assert!(s_load.recontact_occurred && s_load.contact_active && s_load.gap_m == 0.0);
        assert!(s_hold.contact_active && s_hold.normal_force_n < s_load.normal_force_n);
        assert!(s_unload.lift_off_occurred && !s_unload.contact_active);
        assert!(s_unload.lift_off_compression_m.unwrap() > 1.0e-5);
        assert_eq!(s_unload.normal_force_n, 0.0);
        assert!(s_unload.gap_m > 0.0);
        assert!(s_recover.pad_compression_m < s_unload.pad_compression_m);
        for step in [&s_load, &s_hold, &s_unload, &s_recover] {
            assert!(step.bulk_energy_balance_residual_j.abs() < 1.0e-12);
            assert!(step.normal_complementarity_residual_n < 1.0e-11);
            assert!(step.incremental_bulk_dissipated_j >= 0.0);
        }
        // Frictionless pad MUST refuse tangential slip rather than invent universal rubber friction.
        assert!(matches!(
            pad.advance_platen(0.0, 1.0, [1.0e-4, 0.0]),
            Err(ElastomerContactError::MissingTangentialInterfaceLaw)
        ));
        (s_load, s_hold, s_unload, s_recover)
    };

    let (sil_load, sil_hold, sil_unload, sil_rec) = run_cycle(&sil_ref, SMOOTH_SIL_950);
    assert!(sil_unload.lift_off_compression_m.unwrap() > 0.0);
    let (epdm_load, epdm_hold, epdm_unload, epdm_rec) = run_cycle(&epdm_ref, EPDM_KELTAN_2450);

    // Deterministic replay check on Smooth-Sil 950.
    let (_, _, _, sil_rec_replay) = run_cycle(&sil_ref, "smooth-sil-replay");
    assert_eq!(sil_rec.step_identity, sil_rec_replay.step_identity);

    // Compound contrast: filled Keltan 2450 EPDM (E_inf = 10 MPa) is ~5.4x stiffer than
    // Smooth-Sil 950 silicone (E_inf = 1.832 MPa), and loses a larger share of stress in 400 s
    // because its Prony relaxation times (2.09..349.87 s) are faster than silicone's (89.3, 1365 s).
    assert!(epdm_load.normal_force_n > 4.5 * sil_load.normal_force_n);
    assert!(epdm_hold.normal_force_n > 5.0 * sil_hold.normal_force_n);
    let sil_rel_drop = 1.0 - sil_hold.normal_force_n / sil_load.normal_force_n;
    let epdm_rel_drop = 1.0 - epdm_hold.normal_force_n / epdm_load.normal_force_n;
    assert!(
        epdm_rel_drop > sil_rel_drop,
        "EPDM 400 s relaxation drop ({epdm_rel_drop:.4}) should exceed silicone ({sil_rel_drop:.4})"
    );
    assert!(epdm_unload.lift_off_compression_m.unwrap() > 0.0);
    assert!(epdm_rec.bulk_dissipated_energy_j > sil_rec.bulk_dissipated_energy_j);
}

#[test]
fn p12_ordered_rouleau_wlf_shear_interface_from_reopened_store() {
    let store = build_reopened_elastomer_store("rouleau-shear");

    // SQL discovery over ordered interfaces finds Rouleau 2015 for shear stiffness at 293.15 K.
    let card = load_interface_card(&store, ROULEAU_SHEAR);
    let registry = LawRegistry::new();
    let disc = store
        .discover(
            &DiscoveryRequest {
                target: DiscoveryTarget::Interfaces {
                    surface_a: card.surface_a().material.clone(),
                    surface_b: card.surface_b().material.clone(),
                },
                properties: vec![
                    PropertyKey::new("stiffness_eq_x", STIFFNESS_DIMS),
                    PropertyKey::new("wlf_c1", Dims::NONE),
                ],
                models: vec![],
                domain: DiscoveryDomain::LocalState(QueryPoint::new().with("T", 293.15).unwrap()),
                selection: SelectionPolicy::SingleClaimOnly,
            },
            &registry,
        )
        .expect("discover Rouleau shear interface");
    assert!(
        disc.candidates
            .iter()
            .any(|c| c.pack.pack_id == ROULEAU_SHEAR && c.status == DiscoveryStatus::Complete),
        "Rouleau 2015 shear interface must be discovered as Complete at 293.15 K"
    );
    let mut cold = OrderedViscoShearInterface::from_card(
        &card,
        "rouleau-2015-sample-fixed-clamp-face",
        "rouleau-2015-sample-moving-clamp-face",
        "relaxation-bushing",
        253.15,
        SelectionPolicy::SingleClaimOnly,
    )
    .expect("Rouleau at 253.15 K (-20 C)");
    let mut ref_20c = OrderedViscoShearInterface::from_card(
        &card,
        "rouleau-2015-sample-fixed-clamp-face",
        "rouleau-2015-sample-moving-clamp-face",
        "relaxation-bushing",
        293.15,
        SelectionPolicy::SingleClaimOnly,
    )
    .expect("Rouleau at 293.15 K (+20 C)");
    let mut warm = OrderedViscoShearInterface::from_card(
        &card,
        "rouleau-2015-sample-fixed-clamp-face",
        "rouleau-2015-sample-moving-clamp-face",
        "relaxation-bushing",
        303.15,
        SelectionPolicy::SingleClaimOnly,
    )
    .expect("Rouleau at 303.15 K (+30 C)");

    // All 12 Prony branches from Rouleau 2015 Table 1 are bound.
    assert_eq!(ref_20c.shifted_branches().len(), 12);
    assert!((ref_20c.equilibrium_stiffness_n_per_m() - 13_636.363_636_363_636).abs() < 1.0e-9);
    assert!((cold.wlf().log10_shift_factor - (9.23 * 40.0 / 101.2)).abs() < 1.0e-12);
    assert!((ref_20c.wlf().shift_factor_a_t - 1.0).abs() < 1.0e-15);
    assert!((warm.wlf().log10_shift_factor - (-9.23 * 10.0 / 151.2)).abs() < 1.0e-12);

    // DMA 10 Hz dynamic stiffness contrast across temperature: cold >> 20 C > 30 C.
    let (kp_cold, kpp_cold) = cold.dynamic_stiffness_n_per_m(10.0).unwrap();
    let (kp_ref, kpp_ref) = ref_20c.dynamic_stiffness_n_per_m(10.0).unwrap();
    let (kp_warm, kpp_warm) = warm.dynamic_stiffness_n_per_m(10.0).unwrap();
    println!(
        "rouleau-2015 10Hz: -20C K'={kp_cold:.1} K''={kpp_cold:.1} | +20C K'={kp_ref:.1} K''={kpp_ref:.1} | +30C K'={kp_warm:.1} K''={kpp_warm:.1} N/m"
    );
    assert!(kp_cold > 10.0 * kp_ref && kp_ref > kp_warm);

    // 10 um shear step + 0.5 s hold + 0 N free recovery across all 3 temperatures.
    let mut results = Vec::new();
    for (label, iface) in [
        ("-20C", &mut cold),
        ("+20C", &mut ref_20c),
        ("+30C", &mut warm),
    ] {
        let r1 = iface.advance_displacement(1.0e-5, 0.01).expect("shear ramp");
        let r2 = iface.advance_displacement(1.0e-5, 0.5).expect("shear hold");
        let r3 = iface.advance_force(0.0, 0.5).expect("shear free recovery");
        println!(
            "rouleau-2015 {label}: F_ramp={:.4} N -> F_hold={:.4} N -> x_rec={:.4} um | E_res={:.3e} J D={:.4e} J",
            r1.force_n,
            r2.force_n,
            r3.displacement_m * 1.0e6,
            r3.energy_balance_residual_j,
            r3.dissipated_energy_j,
        );
        assert!(r2.force_n < r1.force_n);
        assert!(r3.displacement_m < 1.0e-5 && r3.displacement_m >= 0.0);
        for r in [&r1, &r2, &r3] {
            assert!(r.energy_balance_residual_j.abs() < 1.0e-13);
            assert!(r.incremental_dissipated_j >= 0.0);
        }
        results.push((r1.force_n, r2.force_n, r3.displacement_m));
    }
    // Colder rubber is stiffer at peak, retains more stress at 0.5 s hold, and recovers slower!
    assert!(results[0].0 > results[1].0 && results[1].0 > results[2].0);
    assert!(results[0].1 > results[1].1 && results[1].1 > results[2].1);
    assert!(results[0].2 > results[1].2 && results[1].2 > results[2].2);
}

#[test]
fn p12_ordered_sandeep_glass_rubber_impact_from_reopened_store() {
    let store = build_reopened_elastomer_store("sandeep-impact");

    let rubber_card = load_interface_card(&store, SANDEEP_GLASS_RUBBER);
    let granite_card = load_interface_card(&store, SANDEEP_GLASS_GRANITE);

    let rubber_iface = OrderedRestitutionImpactInterface::from_card(
        &rubber_card,
        "sandeep-2020-smooth-glass-sphere-face",
        "sandeep-2020-rubber-block-face",
        "dry-normal-impact-contact",
    )
    .expect("bind glass-on-rubber");
    let granite_iface = OrderedRestitutionImpactInterface::from_card(
        &granite_card,
        "sandeep-2020-smooth-glass-sphere-face",
        "sandeep-2020-granite-block-face",
        "dry-normal-impact-contact",
    )
    .expect("bind glass-on-granite control");

    // 4 mm glass sphere mass: rho = 2600 kg/m^3, V = (4/3)*pi*(0.002)^3.
    let rho_glass = 2600.0;
    let r_4mm = 0.002_f64;
    let mass_4mm = rho_glass * (4.0 / 3.0) * core::f64::consts::PI * r_4mm * r_4mm * r_4mm;
    let r_3mm = 0.0015_f64;
    let mass_3mm = rho_glass * (4.0 / 3.0) * core::f64::consts::PI * r_3mm * r_3mm * r_3mm;

    for (diam_m, mass_kg, speed, expected_e) in [
        (0.003, mass_3mm, 1.74, 0.43),
        (0.003, mass_3mm, 2.43, 0.43),
        (0.004, mass_4mm, 1.74, 0.46),
        (0.004, mass_4mm, 1.90, 0.455),
        (0.004, mass_4mm, 2.43, 0.45),
    ] {
        let q = QueryPoint::new()
            .with("impact_velocity", speed)
            .unwrap()
            .with("grain_diameter", diam_m)
            .unwrap()
            .with("source_temperature_ambient_unstated", 1.0)
            .unwrap();
        let res = rubber_iface
            .solve_impact(
                &q,
                0.0,
                1.0e-6,
                speed,
                1.0 / mass_kg,
                MaterialPropertySelection::SingleClaimOnly,
            )
            .expect("glass-rubber impact");
        let ke_in = 0.5 * mass_kg * speed * speed;
        let frac_lost = res.impact.dissipated_energy / ke_in;
        println!(
            "sandeep-2020 glass-on-rubber d={}mm v={speed:.2}m/s: e={:.3} v_out={:.4}m/s J={:.4e}Ns loss={:.2}% v_res={:.2e}",
            (diam_m * 1000.0).round(),
            res.restitution,
            res.impact.relative_normal_speed_after,
            res.impact.normal_impulse,
            100.0 * frac_lost,
            res.impact.impulse_velocity_residual,
        );
        assert!((res.restitution - expected_e).abs() < 1.0e-12);
        assert!((res.impact.relative_normal_speed_after - expected_e * speed).abs() < 1.0e-14);
        assert!((frac_lost - (1.0 - expected_e * expected_e)).abs() < 1.0e-13);
        assert!(frac_lost > 0.78, "rubber must dissipate >78% of impact KE");
        assert!(res.impact.impulse_velocity_residual.abs() < 1.0e-14);
    }

    // Contrast same 4 mm glass sphere at 2.06 m/s on granite (e = 0.97 -> only 5.91% KE lost).
    let q_206 = QueryPoint::new()
        .with("impact_velocity", 2.06)
        .unwrap()
        .with("grain_diameter", 0.004)
        .unwrap()
        .with("source_temperature_ambient_unstated", 1.0)
        .unwrap();
    let res_r = rubber_iface
        .solve_impact(
            &q_206,
            0.0,
            1.0e-6,
            2.06,
            1.0 / mass_4mm,
            MaterialPropertySelection::SingleClaimOnly,
        )
        .unwrap();
    let res_g = granite_iface
        .solve_impact(
            &q_206,
            0.0,
            1.0e-6,
            2.06,
            1.0 / mass_4mm,
            MaterialPropertySelection::SingleClaimOnly,
        )
        .unwrap();
    assert!(res_r.impact.dissipated_energy > 12.0 * res_g.impact.dissipated_energy);
}

#[test]
fn p12_refusals_swapped_counterface_wrong_compound_and_out_of_domain() {
    let store = build_reopened_elastomer_store("refusals");
    let rouleau_card = load_interface_card(&store, ROULEAU_SHEAR);
    let rubber_card = load_interface_card(&store, SANDEEP_GLASS_RUBBER);
    let granite_card = load_interface_card(&store, SANDEEP_GLASS_GRANITE);
    let epdm_card = load_material_card(&store, EPDM_KELTAN_2450);

    // 1. Reversed surface_a <-> surface_b on Rouleau 2015 MUST refuse.
    assert!(matches!(
        OrderedViscoShearInterface::from_card(
            &rouleau_card,
            "rouleau-2015-sample-moving-clamp-face",
            "rouleau-2015-sample-fixed-clamp-face",
            "relaxation-bushing",
            293.15,
            SelectionPolicy::SingleClaimOnly,
        ),
        Err(ElastomerContactError::CounterfaceMismatch {
            role: "surface_a",
            ..
        })
    ));

    // 2. Reversed glass <-> rubber on Sandeep 2020 MUST refuse.
    assert!(matches!(
        OrderedRestitutionImpactInterface::from_card(
            &rubber_card,
            "sandeep-2020-rubber-block-face",
            "sandeep-2020-smooth-glass-sphere-face",
            "dry-normal-impact-contact",
        ),
        Err(ElastomerContactError::CounterfaceMismatch {
            role: "surface_a",
            ..
        })
    ));

    // 3. Substituting granite counterface card when caller declares rubber counterface MUST refuse.
    assert!(matches!(
        OrderedRestitutionImpactInterface::from_card(
            &granite_card,
            "sandeep-2020-smooth-glass-sphere-face",
            "sandeep-2020-rubber-block-face",
            "dry-normal-impact-contact",
        ),
        Err(ElastomerContactError::CounterfaceMismatch {
            role: "surface_b",
            ..
        })
    ));

    // 4. Wrong medium / environment MUST refuse.
    assert!(matches!(
        OrderedRestitutionImpactInterface::from_card(
            &rubber_card,
            "sandeep-2020-smooth-glass-sphere-face",
            "sandeep-2020-rubber-block-face",
            "water-immersed-impact",
        ),
        Err(ElastomerContactError::MediumMismatch { .. })
    ));

    // 5. Out-of-domain WLF temperature on Rouleau 2015 (-40 C = 233.15 K and +40 C = 313.15 K) MUST refuse.
    for bad_t in [233.15, 313.15] {
        assert!(
            OrderedViscoShearInterface::from_card(
                &rouleau_card,
                "rouleau-2015-sample-fixed-clamp-face",
                "rouleau-2015-sample-moving-clamp-face",
                "relaxation-bushing",
                bad_t,
                SelectionPolicy::SingleClaimOnly,
            )
            .is_err(),
            "Rouleau at {bad_t} K must refuse outside [243.15, 303.15] K"
        );
    }

    // 6. Excluded 2 mm grain and out-of-range impact velocity on Sandeep 2020 MUST refuse.
    let rubber_iface = OrderedRestitutionImpactInterface::from_card(
        &rubber_card,
        "sandeep-2020-smooth-glass-sphere-face",
        "sandeep-2020-rubber-block-face",
        "dry-normal-impact-contact",
    )
    .unwrap();
    for (diam_m, vel) in [(0.002, 2.06), (0.003, 1.50), (0.004, 3.00)] {
        let q = QueryPoint::new()
            .with("impact_velocity", vel)
            .unwrap()
            .with("grain_diameter", diam_m)
            .unwrap()
            .with("source_temperature_ambient_unstated", 1.0)
            .unwrap();
        assert!(
            rubber_iface
                .solve_impact(
                    &q,
                    0.0,
                    1.0e-6,
                    vel,
                    1.0e4,
                    MaterialPropertySelection::SingleClaimOnly,
                )
                .is_err(),
            "d={diam_m} v={vel} must refuse"
        );
    }

    // 7. Unsupported bulk EPDM state (foamed pore-free = 0) and exceeded strain/rate limits MUST refuse.
    let bad_epdm_q = QueryPoint::new()
        .with_quantity("temperature-known", QuantitySpec::dimensional(Dims::NONE), 0.0)
        .unwrap()
        .with_quantity("pore-free", QuantitySpec::dimensional(Dims::NONE), 0.0)
        .unwrap()
        .with_quantity("test-speed", QuantitySpec::dimensional(Velocity::DIMS), 0.001)
        .unwrap()
        .with_quantity(
            "source-tensile-strain",
            QuantitySpec::dimensional(Dims::NONE),
            0.1,
        )
        .unwrap()
        .with_quantity("relaxation-time", QuantitySpec::dimensional(TIME_DIMS), 0.0)
        .unwrap();
    let req = PronyReferenceRequest {
        limits: PronyReferenceLimits {
            minimum_incremental_strain: -0.001,
            maximum_incremental_strain: 0.02,
            maximum_absolute_strain_rate_s: 0.05,
            maximum_elapsed_s: 600.0,
        },
        original_length_axis: None,
        original_area_axis: None,
    };
    assert!(
        ResolvedPronyReference::resolve(
            &epdm_card,
            &bad_epdm_q,
            &req,
            SelectionPolicy::SingleClaimOnly,
        )
        .is_err(),
        "foamed EPDM query (pore-free = 0) must refuse on pore-free EPDM deck"
    );

    let epdm_ref = ResolvedPronyReference::resolve(
        &epdm_card,
        &epdm_query(),
        &req,
        SelectionPolicy::SingleClaimOnly,
    )
    .unwrap();
    let mut pad = CompliantElastomerPad::new(
        epdm_ref,
        0.020,
        0.001,
        0.0,
        ElastomerContactInterfaceBinding::FrictionlessNormal,
    )
    .unwrap();
    // Exceeding authored strain limit (0.02 * 20 mm = 0.4 mm -> try 1.0 mm = 5% strain) MUST refuse!
    assert!(pad.advance_platen(0.001, 5.0, [0.0, 0.0]).is_err());
    // Exceeding authored strain-rate limit (0.05 /s -> try 0.2 mm in 0.05 s = 0.2 /s) MUST refuse!
    assert!(pad.advance_platen(0.0002, 0.05, [0.0, 0.0]).is_err());
    // Exceeding authored elapsed time limit (600 s -> try 700 s) MUST refuse!
    assert!(pad.advance_platen(0.0001, 700.0, [0.0, 0.0]).is_err());
}
