//! Full-stack A03 (`frankensim-7sga6.5.3`) E2E verification executed against 8
//! committed `data/matdb/seed-v1/` cured epoxy adhesive & silicone sealant decks:
//!   - `henkel-loctite-ea9394-cured-2015` (2-part structural epoxy, 100:17, dry/wet G, 2024-T3 PAA lap-shear)
//!   - `huntsman-araldite-2011-cured-reference` (2-part epoxy, separate thermal & flexural cure schedules)
//!   - `henkel-loctite-ea9466-seven-day-film-2025` (7-day cured toughened epoxy film, 2:1, Tg=335.15 K)
//!   - `henkel-loctite-aa326-seven-day-cure-2020` (7-day cured structural acrylic)
//!   - `epoxy-828-unfilled-nist-srd81` (unfilled Epon 828 k(T), 296.89..328.15 K)
//!   - `silicone-rubber-silastic-nist-srd81` (Silastic silicone k(T), 270.86..327.02 K)
//!   - `silicone-rubber-strip-dma-liu2023` (DMA E', E'', tan delta at 10..35 C, 1..70 Hz)
//!   - `rouleau-2015-self-adhesive-rubber-shear-interface` (ordered WLF Prony shear interface)
//! -> `target/debug/xtask matdb-pack`
//! -> persistent FrankenSQLite `MaterialStore` (ingest -> seal -> close -> reopen -> discover -> load)
//! -> `fs_contact::bonded_joint` (Volkersen single-lap shear-lag + DMA harmonic self-heating + bulk-vs-joint refusals)
//! -> `fs_contact::elastomer_contact::OrderedViscoShearInterface` (ordered interface relaxation & reversal refusal)
//! -> `fs_thermal::building_envelope` (nonlinear bondline conduction + missing-Cp transient refusal).

#![deny(unsafe_code)]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_blake3::ContentHash;
use fs_contact::bonded_joint::{
    AdherendStrip, AdhesiveBondline, BondedJointError, DmaHarmonicCycle, LapShearJointLimit,
    MODULUS_DIMS, VolkersenSingleLapJoint,
};
use fs_contact::elastomer_contact::{ElastomerContactError, OrderedViscoShearInterface};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_matdb::{
    InterfaceSystemCard, MaterialStateId, NormalizedInterfacePack, NormalizedMaterialCardPack,
    NormalizedPack, PropertyKey, QueryPoint, SelectionPolicy,
};
use fs_matdb_store::{
    CatalogPack, DiscoveryDomain, DiscoveryRequest, DiscoveryStatus, DiscoveryTarget,
    MaterialStore,
};
use fs_material::graph::LawRegistry;
use fs_qty::{Dims, QuantitySpec};
use fs_thermal::building_envelope::{
    BuildingEnvelopeError, EnvelopeLayerSpec, EnvelopeSolveConfig, LayerHeatCapacitySource,
    WallFaceBoundary, semantic_absolute_temperature_spec as abs_temp_spec,
    semantic_thermal_conductivity_key, solve_steady_layered_wall, solve_transient_layered_wall,
};

const EA9394: &str = "henkel-loctite-ea9394-cured-2015";
const ARALDITE: &str = "huntsman-araldite-2011-cured-reference";
const EA9466: &str = "henkel-loctite-ea9466-seven-day-film-2025";
const AA326: &str = "henkel-loctite-aa326-seven-day-cure-2020";
const EPOXY828: &str = "epoxy-828-unfilled-nist-srd81";
const SILASTIC: &str = "silicone-rubber-silastic-nist-srd81";
const SILICONE_DMA: &str = "silicone-rubber-strip-dma-liu2023";
const ROULEAU_IFACE: &str = "rouleau-2015-self-adhesive-rubber-shear-interface";

const TIME_DIMS: Dims = Dims([0, 0, 1, 0, 0, 0]);
const LENGTH_DIMS: Dims = Dims([1, 0, 0, 0, 0, 0]);
const CTE_DIMS: Dims = Dims([0, 0, 0, -1, 0, 0]);
static NEXT_TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn with_cx<R>(seed: u64, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new_clock_free();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed,
                kernel_id: seed,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        f(&cx)
    })
}

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

fn xtask_bin() -> PathBuf {
    let bin = workspace_root().join("target/debug/xtask");
    assert!(bin.is_file(), "expected xtask binary at {}", bin.display());
    bin
}

fn scratch_dir(tag: &str) -> PathBuf {
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let seq = NEXT_TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "frankensim-a03-adhesives-{tag}-{}-{nonce}-{seq}",
        std::process::id()
    ));
    std::fs::create_dir(&dir).expect("create scratch dir");
    dir
}

fn compile_material_pack(scratch: &Path, slug: &str) -> NormalizedPack {
    let root = workspace_root();
    let out = scratch.join(format!("{slug}.fsmatpk"));
    let run = Command::new(xtask_bin())
        .args(["matdb-pack", "--manifest"])
        .arg(root.join(format!("data/matdb/seed-v1/{slug}/manifest.tsv")))
        .arg("--out")
        .arg(&out)
        .env("CARGO_WORKSPACE_DIR", &root)
        .current_dir(&root)
        .output()
        .expect("run xtask matdb-pack");
    assert!(
        run.status.success(),
        "matdb-pack failed for {slug}: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    let bytes = std::fs::read(&out).expect("read pack");
    let decoded = NormalizedPack::from_bytes(&bytes).expect("decode pack");
    let verified = NormalizedPack::from_bytes_verified(decoded.content_hash(), &bytes)
        .expect("verify pack");
    assert_eq!(verified.to_bytes(), bytes);
    assert_eq!(verified.pack_id(), slug);
    verified
}

fn compile_interface_pack(scratch: &Path, slug: &str) -> NormalizedInterfacePack {
    let root = workspace_root();
    let out = scratch.join(format!("{slug}.fsintpk"));
    let run = Command::new(xtask_bin())
        .args(["matdb-pack", "--manifest"])
        .arg(root.join(format!("data/matdb/seed-v1/{slug}/manifest.tsv")))
        .arg("--out")
        .arg(&out)
        .env("CARGO_WORKSPACE_DIR", &root)
        .current_dir(&root)
        .output()
        .expect("run xtask matdb-pack interface");
    assert!(
        run.status.success(),
        "matdb-pack interface failed for {slug}: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    let bytes = std::fs::read(&out).expect("read interface pack");
    let decoded = NormalizedInterfacePack::from_bytes(&bytes).expect("decode interface pack");
    let verified = NormalizedInterfacePack::from_bytes_verified(decoded.content_hash(), &bytes)
        .expect("verify interface pack");
    assert_eq!(verified.to_bytes(), bytes);
    assert_eq!(verified.pack_id(), slug);
    verified
}

fn build_reopened_a03_store(tag: &str) -> MaterialStore {
    let dir = scratch_dir(tag);
    let db = dir.join("a03-adhesives.db");
    let db_str = db.to_string_lossy().into_owned();
    let mat_slugs = [
        EA9394,
        ARALDITE,
        EA9466,
        AA326,
        EPOXY828,
        SILASTIC,
        SILICONE_DMA,
    ];
    let expected: Vec<(&str, ContentHash)> = {
        let store = MaterialStore::open(&db_str).expect("open store");
        let mut catalog = Vec::with_capacity(mat_slugs.len() + 1);
        let mut hashes = Vec::with_capacity(mat_slugs.len() + 1);
        for slug in mat_slugs {
            let raw = compile_material_pack(&dir, slug);
            let card = NormalizedMaterialCardPack::new(
                MaterialStateId {
                    chemistry: format!("source-pack:{slug}"),
                    phase: "cured-solid".into(),
                    process: "a03-adhesive-sealant".into(),
                    revision: 0,
                },
                raw,
            )
            .expect("wrap card");
            hashes.push((slug, card.content_hash()));
            catalog.push(CatalogPack::MaterialCard(card));
        }
        let rouleau = compile_interface_pack(&dir, ROULEAU_IFACE);
        hashes.push((ROULEAU_IFACE, rouleau.content_hash()));
        catalog.push(CatalogPack::Interface(rouleau));
        store.ingest_bundle(&catalog).expect("ingest A03 bundle");
        store.seal_corpus().expect("seal corpus");
        hashes
    };
    let reopened = MaterialStore::open(&db_str).expect("reopen store");
    reopened.require_sealed().expect("sealed");
    for (slug, hash) in expected {
        reopened.verify_index(slug).expect("verify index");
        let loaded = reopened.load_catalog_pack(slug).expect("load pack");
        assert_eq!(loaded.content_hash(), hash);
    }
    reopened
}

fn load_card(store: &MaterialStore, pack_id: &str) -> NormalizedMaterialCardPack {
    match store.load_catalog_pack(pack_id).expect("load card") {
        CatalogPack::MaterialCard(card) => card,
        other => panic!("expected MaterialCard for {pack_id}, got {other:?}"),
    }
}

fn load_interface(store: &MaterialStore, pack_id: &str) -> InterfaceSystemCard {
    match store.load_catalog_pack(pack_id).expect("load interface") {
        CatalogPack::Interface(ip) => ip.card().clone(),
        other => panic!("expected Interface for {pack_id}, got {other:?}"),
    }
}

fn dimless(mut p: QueryPoint, pairs: &[(&str, f64)]) -> QueryPoint {
    for &(name, val) in pairs {
        p = p
            .with_quantity(name, QuantitySpec::dimensional(Dims::NONE), val)
            .expect("dimless");
    }
    p
}

fn ea9394_base(cure_known: f64) -> QueryPoint {
    dimless(
        QueryPoint::new(),
        &[
            ("source-grade-ea9394", 1.0),
            ("resin-to-hardener-mass-ratio", 100.0 / 17.0),
            ("source-moisture-conditioning-known", 0.0),
            ("source-pressure-known", 0.0),
            ("source-specimens-matched", 0.0),
            ("source-test-direction-known", 0.0),
            ("source-cure-history-known", cure_known),
        ],
    )
}

fn ea9394_shear_query(moisture_label: f64) -> QueryPoint {
    dimless(
        ea9394_base(0.0),
        &[
            ("source-test-temperature-known", 1.0),
            ("source-test-rate-known", 0.0),
            ("source-test-method-known", 0.0),
            ("source-moisture-label", moisture_label),
        ],
    )
    .with_quantity("temperature", abs_temp_spec(), 298.15)
    .unwrap()
}

fn ea9394_lap_joint_query(temp_k: f64, cure_age_s: f64, paa_flag: f64) -> QueryPoint {
    dimless(
        ea9394_base(1.0),
        &[
            ("source-test-temperature-known", 1.0),
            ("source-joint-2024-t3-bare-paa", paa_flag),
            ("source-bondline-thickness-known", 0.0),
            ("source-overlap-dimensions-known", 0.0),
            ("source-test-rate-known", 0.0),
        ],
    )
    .with_quantity("temperature", abs_temp_spec(), temp_k)
    .unwrap()
    .with_quantity("cure-temperature", abs_temp_spec(), 298.15)
    .unwrap()
    .with_quantity("cure-age", QuantitySpec::dimensional(TIME_DIMS), cure_age_s)
    .unwrap()
}

fn ea9394_nominal_k_query() -> QueryPoint {
    dimless(
        ea9394_base(0.0),
        &[
            ("source-test-temperature-known", 0.0),
            ("source-test-method-known", 0.0),
        ],
    )
}

fn araldite_k_query() -> QueryPoint {
    dimless(
        QueryPoint::new(),
        &[
            ("source-grade-araldite-2011", 1.0),
            ("source-mix-ratio-known", 0.0),
            ("source-mix-ratio-unit-consistent", 0.0),
            ("source-moisture-condition-known", 0.0),
            ("source-pressure-known", 0.0),
            ("source-test-direction-known", 0.0),
            ("source-specimens-matched", 0.0),
            ("source-cure-history-known", 1.0),
            ("source-test-temperature-known", 1.0),
        ],
    )
    .with_quantity("temperature", abs_temp_spec(), 296.15)
    .unwrap()
    .with_quantity("cure-temperature", abs_temp_spec(), 373.15)
    .unwrap()
    .with_quantity("cure-age", QuantitySpec::dimensional(TIME_DIMS), 1200.0)
    .unwrap()
}

fn ea9466_film_query() -> QueryPoint {
    dimless(
        QueryPoint::new(),
        &[
            ("source-grade-ea9466", 1.0),
            ("resin-to-hardener-mass-ratio", 2.0),
            ("source-moisture-condition-known", 0.0),
            ("source-test-temperature-known", 0.0),
            ("source-test-rate-known", 0.0),
        ],
    )
    .with_quantity("cure-age", QuantitySpec::dimensional(TIME_DIMS), 604_800.0)
    .unwrap()
    .with_quantity("cure-temperature", abs_temp_spec(), 295.15)
    .unwrap()
    .with_quantity("film-thickness", QuantitySpec::dimensional(LENGTH_DIMS), 0.0012)
    .unwrap()
}

fn aa326_query() -> QueryPoint {
    dimless(
        QueryPoint::new(),
        &[
            ("source-grade-loctite-aa326-2020", 1.0),
            ("cured-material", 1.0),
            ("source-cure-activation-known", 0.0),
            ("source-test-temperature-known", 0.0),
            ("source-moisture-condition-known", 0.0),
            ("source-pressure-known", 0.0),
            ("source-test-rate-known", 0.0),
        ],
    )
    .with_quantity("cure-age", QuantitySpec::dimensional(TIME_DIMS), 604_800.0)
    .unwrap()
    .with_quantity("cure-temperature", abs_temp_spec(), 296.15)
    .unwrap()
}

#[test]
fn a03_store_reopen_cured_epoxy_volkersen_lap_joint_moisture_and_bulk_vs_joint_refusals() {
    let store = build_reopened_a03_store("epoxy-lap");
    let registry = LawRegistry::new();

    // 1. SQL discover() finds EA9394 cured structural epoxy at 25 C dry shear state.
    let q_dry_g = ea9394_shear_query(1.0);
    let q_wet_g = ea9394_shear_query(2.0);
    let g_key = PropertyKey::new("shear-modulus", MODULUS_DIMS);
    let disc = store
        .discover(
            &DiscoveryRequest {
                target: DiscoveryTarget::Materials,
                properties: vec![g_key.clone()],
                models: vec![],
                domain: DiscoveryDomain::LocalState(q_dry_g.clone()),
                selection: SelectionPolicy::SingleClaimOnly,
            },
            &registry,
        )
        .expect("discover EA9394");
    assert!(
        disc.candidates
            .iter()
            .any(|c| c.pack.pack_id == EA9394 && c.status == DiscoveryStatus::Complete)
    );

    let ea9394 = load_card(&store, EA9394).claims_pack().clone();
    let ea9466 = load_card(&store, EA9466).claims_pack().clone();
    let aa326 = load_card(&store, AA326).claims_pack().clone();

    // 2. Build Volkersen 2024-T3 aluminum single-lap joints with dry (G=1.461 GPa) vs
    //    moisture-conditioned wet (G=1.027 GPa) EA9394 adhesive bondlines.
    let bond_dry = AdhesiveBondline::from_pack_shear_modulus(
        "EA9394 dry 25C",
        &ea9394,
        &g_key,
        &q_dry_g,
        SelectionPolicy::SingleClaimOnly,
        0.000_15,
    )
    .expect("resolve dry bondline");
    let bond_wet = AdhesiveBondline::from_pack_shear_modulus(
        "EA9394 wet 25C",
        &ea9394,
        &g_key,
        &q_wet_g,
        SelectionPolicy::SingleClaimOnly,
        0.000_15,
    )
    .expect("resolve wet bondline");
    assert!((bond_dry.shear_modulus_pa - 1.461e9).abs() < 1.0);
    assert!((bond_wet.shear_modulus_pa - 1.027e9).abs() < 1.0);

    let al_2024 = AdherendStrip {
        label: "2024-T3 bare PAA 1.6 mm".into(),
        young_modulus_pa: 73.1e9,
        thickness_m: 0.0016,
    };
    let joint_dry = VolkersenSingleLapJoint::new(
        al_2024.clone(),
        al_2024.clone(),
        bond_dry,
        0.0127,
        0.0254,
        "2024-T3 bare PAA",
        "5d @ 298.15 K",
    )
    .expect("dry joint");
    let joint_wet = VolkersenSingleLapJoint::new(
        al_2024.clone(),
        al_2024,
        bond_wet,
        0.0127,
        0.0254,
        "2024-T3 bare PAA",
        "5d @ 298.15 K",
    )
    .expect("wet joint");

    let sol_dry1 = joint_dry.solve(4_500.0).expect("solve dry");
    let sol_dry2 = joint_dry.solve(4_500.0).expect("replay dry");
    let sol_wet = joint_wet.solve(4_500.0).expect("solve wet");
    assert_eq!(sol_dry1.tau_max_pa.to_bits(), sol_dry2.tau_max_pa.to_bits());
    assert!(sol_dry1.relative_equilibrium_error < 1.0e-13);
    assert!(sol_dry1.relative_energy_error < 1.0e-12);
    assert!(sol_wet.relative_equilibrium_error < 1.0e-13);
    assert!(sol_wet.relative_energy_error < 1.0e-12);
    // Moisture-softened bondline reduces shear-lag concentration K_t while increasing compliance!
    assert!(sol_wet.shear_concentration_factor < sol_dry1.shear_concentration_factor);
    assert!(sol_wet.relative_elongation_m > sol_dry1.relative_elongation_m);

    // 3. Qualified 2024-T3 bare PAA lap-shear limits at 25 C (28.9 MPa) vs 82 C (20.7 MPa) vs 177 C (8.3 MPa):
    let lap_key = PropertyKey::new("lap-shear-strength", MODULUS_DIMS);
    let lim_25c = LapShearJointLimit::from_pack(
        &ea9394,
        &lap_key,
        &ea9394_lap_joint_query(298.15, 432_000.0, 1.0),
        SelectionPolicy::SingleClaimOnly,
        "2024-T3 bare PAA",
        "5d @ 298.15 K",
        298.15,
    )
    .expect("lap-shear 25C");
    let lim_82c = LapShearJointLimit::from_pack(
        &ea9394,
        &lap_key,
        &ea9394_lap_joint_query(355.15, 432_000.0, 1.0),
        SelectionPolicy::SingleClaimOnly,
        "2024-T3 bare PAA",
        "5d @ 298.15 K",
        355.15,
    )
    .expect("lap-shear 82C");
    let lim_177c = LapShearJointLimit::from_pack(
        &ea9394,
        &lap_key,
        &ea9394_lap_joint_query(450.15, 432_000.0, 1.0),
        SelectionPolicy::SingleClaimOnly,
        "2024-T3 bare PAA",
        "5d @ 298.15 K",
        450.15,
    )
    .expect("lap-shear 177C");
    let (u_avg_25, u_pk_25) = joint_dry.check_lap_shear_utilization(&sol_dry1, &lim_25c).unwrap();
    let (u_avg_82, _) = joint_dry.check_lap_shear_utilization(&sol_dry1, &lim_82c).unwrap();
    let (u_avg_177, _) = joint_dry.check_lap_shear_utilization(&sol_dry1, &lim_177c).unwrap();
    assert!(u_avg_25 < 0.55 && u_avg_82 > u_avg_25 && u_avg_177 > 1.5);
    assert!(u_pk_25 > u_avg_25);

    // Also verify EA9394 CTE rises above Tg (40 C -> 100 C: 55.6 -> 80.6 ppm/K):
    let q_cte = |t_k: f64| {
        dimless(
            ea9394_base(0.0),
            &[
                ("source-test-temperature-known", 1.0),
                ("source-coefficient-length-convention-known", 0.0),
                ("source-thermal-scan-conditions-known", 0.0),
            ],
        )
        .with_quantity("temperature", abs_temp_spec(), t_k)
        .unwrap()
    };
    let cte_40 = ea9394
        .claims()
        .query_typed(
            &PropertyKey::new("linear-thermal-expansion-coefficient", CTE_DIMS),
            &q_cte(313.15),
            SelectionPolicy::SingleClaimOnly,
        )
        .unwrap()
        .evidence
        .value
        .value;
    let cte_100 = ea9394
        .claims()
        .query_typed(
            &PropertyKey::new("linear-thermal-expansion-coefficient", CTE_DIMS),
            &q_cte(373.15),
            SelectionPolicy::SingleClaimOnly,
        )
        .unwrap()
        .evidence
        .value
        .value;
    assert!(cte_100 > 1.4 * cte_40);

    // 4. Bulk-vs-joint, cure-schedule, mix-ratio, and missing-Poisson refusals:
    //    EA9466 (7-day cured film) and AA326 (7-day cured acrylic) declare tensile modulus/strength
    //    only, NO Poisson ratio or shear modulus -> MUST refuse shear-lag bondline without nu_a,
    //    and MUST refuse bulk tensile strength as joint lap-shear strength!
    let e_ea9466 = ea9466
        .claims()
        .query_typed(
            &PropertyKey::new("tensile-modulus", MODULUS_DIMS),
            &ea9466_film_query(),
            SelectionPolicy::SingleClaimOnly,
        )
        .expect("EA9466 tensile modulus");
    let e_aa326 = aa326
        .claims()
        .query_typed(
            &PropertyKey::new("tensile-modulus", MODULUS_DIMS),
            &aa326_query(),
            SelectionPolicy::SingleClaimOnly,
        )
        .expect("AA326 tensile modulus");
    assert!(e_ea9466.evidence.value.value > e_aa326.evidence.value.value);
    assert!(matches!(
        AdhesiveBondline::from_isotropic_e_and_nu(
            "EA9466",
            EA9466,
            e_ea9466.evidence.value.value,
            None,
            0.0002,
            vec![e_ea9466.receipt.content_hash()],
        ),
        Err(BondedJointError::MissingShearOrPoissonModulus { .. })
    ));
    assert!(matches!(
        VolkersenSingleLapJoint::refuse_bulk_strength_as_joint_limit(EA9466, "tensile-strength"),
        Err(BondedJointError::BulkPropertyNotJointStrength { .. })
    ));
    // Wrong cure age (24h vs 5d), wrong mix ratio, and wrong substrate flag on EA9394 MUST refuse!
    assert!(
        ea9394
            .claims()
            .query_typed(
                &lap_key,
                &ea9394_lap_joint_query(298.15, 86_400.0, 1.0),
                SelectionPolicy::SingleClaimOnly,
            )
            .is_err()
    );
    assert!(
        ea9394
            .claims()
            .query_typed(
                &lap_key,
                &ea9394_lap_joint_query(298.15, 432_000.0, 0.0),
                SelectionPolicy::SingleClaimOnly,
            )
            .is_err()
    );
    assert!(
        ea9394
            .claims()
            .query_typed(
                &g_key,
                &dimless(q_dry_g, &[("resin-to-hardener-mass-ratio", 2.0)]),
                SelectionPolicy::SingleClaimOnly,
            )
            .is_err()
    );

    println!(
        "a03_epoxy_lap: dry Kt={:.3} (u25={u_avg_25:.2}, u177={u_avg_177:.2}) wet Kt={:.3} CTE 40->100C={:.1}->{:.1}ppm/K",
        sol_dry1.shear_concentration_factor,
        sol_wet.shear_concentration_factor,
        cte_40 * 1e6,
        cte_100 * 1e6
    );
}

#[test]
fn a03_silicone_dma_ordered_shear_interface_and_bondline_thermal_conduction() {
    let store = build_reopened_a03_store("silicone-thermal");
    let dma_card = load_card(&store, SILICONE_DMA);
    let rouleau_card = load_interface(&store, ROULEAU_IFACE);
    let epoxy828 = load_card(&store, EPOXY828).claims_pack().clone();
    let silastic = load_card(&store, SILASTIC).claims_pack().clone();
    let ea9394 = load_card(&store, EA9394).claims_pack().clone();
    let araldite = load_card(&store, ARALDITE).claims_pack().clone();

    // 1. Silicone DMA harmonic dissipation & self-heating across temperature (10 C vs 35 C)
    //    and excitation frequency (1 Hz vs 70 Hz exact knots) + OOD & unknotted-frequency refusals!
    let dma_10c_1hz =
        DmaHarmonicCycle::resolve_and_evaluate(dma_card.card(), SILICONE_DMA, 283.15, 1.0, 0.02)
            .expect("DMA 10C 1Hz");
    let dma_35c_1hz =
        DmaHarmonicCycle::resolve_and_evaluate(dma_card.card(), SILICONE_DMA, 308.15, 1.0, 0.02)
            .expect("DMA 35C 1Hz");
    let dma_20c_70hz =
        DmaHarmonicCycle::resolve_and_evaluate(dma_card.card(), SILICONE_DMA, 293.15, 70.0, 0.02)
            .expect("DMA 20C 70Hz");
    assert!(dma_10c_1hz.storage_modulus_pa > dma_35c_1hz.storage_modulus_pa);
    assert!(dma_20c_70hz.self_heating_power_w_m3 > 60.0 * dma_10c_1hz.self_heating_power_w_m3);
    assert!(
        DmaHarmonicCycle::resolve_and_evaluate(dma_card.card(), SILICONE_DMA, 295.15, 1.0, 0.02)
            .is_err(),
        "unmeasured intermediate temperature 295.15 K must refuse"
    );
    assert!(
        DmaHarmonicCycle::resolve_and_evaluate(dma_card.card(), SILICONE_DMA, 293.15, 50.0, 0.02)
            .is_err(),
        "tabulated-only DMA curve must refuse unknotted frequency 50 Hz"
    );
    assert!(
        DmaHarmonicCycle::resolve_and_evaluate(dma_card.card(), SILICONE_DMA, 293.15, 75.0, 0.02)
            .is_err(),
        "out-of-range frequency 75 Hz must refuse"
    );

    // 2. Ordered viscoelastic self-adhesive rubber shear interface (Rouleau 2015) at -20 C vs +30 C,
    //    verifying stiffening at cold temperature and strict counterface ordering refusal!
    let iface_cold = OrderedViscoShearInterface::from_card(
        &rouleau_card,
        "rouleau-2015-sample-fixed-clamp-face",
        "rouleau-2015-sample-moving-clamp-face",
        "relaxation-bushing",
        253.15,
        SelectionPolicy::SingleClaimOnly,
    )
    .expect("Rouleau -20C");
    let iface_warm = OrderedViscoShearInterface::from_card(
        &rouleau_card,
        "rouleau-2015-sample-fixed-clamp-face",
        "rouleau-2015-sample-moving-clamp-face",
        "relaxation-bushing",
        303.15,
        SelectionPolicy::SingleClaimOnly,
    )
    .expect("Rouleau +30C");
    let (kp_cold, kpp_cold) = iface_cold.dynamic_stiffness_n_per_m(10.0).unwrap();
    let (kp_warm, kpp_warm) = iface_warm.dynamic_stiffness_n_per_m(10.0).unwrap();
    assert!(kp_cold > kp_warm && kpp_cold > 0.0 && kpp_warm > 0.0);
    // Reversed A <-> B counterface MUST refuse CounterfaceMismatch!
    assert!(matches!(
        OrderedViscoShearInterface::from_card(
            &rouleau_card,
            "rouleau-2015-sample-moving-clamp-face",
            "rouleau-2015-sample-fixed-clamp-face",
            "relaxation-bushing",
            293.15,
            SelectionPolicy::SingleClaimOnly,
        ),
        Err(ElastomerContactError::CounterfaceMismatch { .. })
    ));

    // 3. Steady nonlinear bondline thermal conduction comparing unfilled epoxy 828, Silastic
    //    silicone, EA9394 (filled structural epoxy, k=0.331), and Araldite 2011 (k=0.22),
    //    plus missing-Cp transient refusal on SRD 81 silicone & epoxy packs!
    let k_key = semantic_thermal_conductivity_key("thermal-conductivity");
    let nom_k_key = semantic_thermal_conductivity_key("nominal-source-thermal-conductivity");
    let t_axis = Some(("temperature".to_string(), Some(abs_temp_spec())));
    with_cx(0xA03, |cx| {
        let cfg = EnvelopeSolveConfig::default();
        let solve_bondline = |name: &str,
                              pack: NormalizedPack,
                              key: PropertyKey,
                              base_q: QueryPoint,
                              temp_ax: Option<(String, Option<QuantitySpec>)>| {
            let layer = EnvelopeLayerSpec {
                name: name.into(),
                thickness_m: 0.001,
                cells: 6,
                pack,
                conductivity_key: key,
                capacity_source: LayerHeatCapacitySource::SteadyOnly,
                base_query: base_q,
                temperature_axis: temp_ax,
                selection: SelectionPolicy::SingleClaimOnly,
                contact_resistance_after_m2_k_w: 0.0,
            };
            solve_steady_layered_wall(
                &[layer],
                1.0,
                WallFaceBoundary::Dirichlet { temperature_k: 325.0 },
                WallFaceBoundary::Dirichlet { temperature_k: 298.0 },
                &cfg,
                cx,
            )
            .expect("steady bondline")
        };
        let s_e828 = solve_bondline(
            "epoxy-828",
            epoxy828.clone(),
            k_key.clone(),
            QueryPoint::new(),
            t_axis.clone(),
        );
        let s_sil = solve_bondline(
            "silastic",
            silastic.clone(),
            k_key.clone(),
            QueryPoint::new(),
            t_axis.clone(),
        );
        let s_ea = solve_bondline("ea9394", ea9394, nom_k_key, ea9394_nominal_k_query(), None);
        let s_ar = solve_bondline("araldite", araldite, k_key.clone(), araldite_k_query(), None);
        // Filled EA9394 (0.331) conducts > Silastic (~0.239) > Araldite (0.220) > unfilled Epon 828 (~0.217):
        assert!(s_ea.indoor_flux_w_m2 > s_sil.indoor_flux_w_m2);
        assert!(s_sil.indoor_flux_w_m2 > s_ar.indoor_flux_w_m2);
        assert!(s_ar.indoor_flux_w_m2 > s_e828.indoor_flux_w_m2);

        // Missing heat capacity on NIST SRD 81 Silastic silicone MUST refuse transient solve:
        let tr_sil = EnvelopeLayerSpec {
            name: "silastic-tr".into(),
            thickness_m: 0.001,
            cells: 4,
            pack: silastic,
            conductivity_key: k_key,
            capacity_source: LayerHeatCapacitySource::Auto,
            base_query: QueryPoint::new(),
            temperature_axis: t_axis,
            selection: SelectionPolicy::SingleClaimOnly,
            contact_resistance_after_m2_k_w: 0.0,
        };
        assert!(matches!(
            solve_transient_layered_wall(
                &[tr_sil],
                1.0,
                &[300.0; 4],
                1.0,
                2,
                |_t| (
                    WallFaceBoundary::Dirichlet { temperature_k: 320.0 },
                    WallFaceBoundary::Dirichlet { temperature_k: 300.0 },
                ),
                &cfg,
                cx,
            ),
            Err(BuildingEnvelopeError::MissingHeatCapacityForTransient { .. })
        ));

        println!(
            "a03_silicone_thermal: DMA_E'_10C={:.2}MPa -> 35C={:.2}MPa q_70Hz={:.1}kW/m3 Rouleau_K'_10Hz={:.0}->{:.0}N/m q_EA9394={:.0} vs q_Sil={:.0}W/m2",
            dma_10c_1hz.storage_modulus_pa * 1e-6,
            dma_35c_1hz.storage_modulus_pa * 1e-6,
            dma_20c_70hz.self_heating_power_w_m3 * 1e-3,
            kp_cold,
            kp_warm,
            s_ea.indoor_flux_w_m2,
            s_sil.indoor_flux_w_m2
        );
    });
}
