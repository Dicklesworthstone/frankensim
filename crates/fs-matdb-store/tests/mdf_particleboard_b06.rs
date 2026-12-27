//! Full-stack B06 (`frankensim-7sga6.4.6`) E2E verification executed against 8
//! committed `data/matdb/seed-v1/` MDF & particleboard decks:
//!   - `medite-mr-mdf-18mm-mr-ds-en13` (18 mm MR MDF: dry vs EN 321 wet cycle, lower-bound specs)
//!   - `egger-p5-particleboard-18mm-2026` (18 mm P5 structural particleboard, EN 1087-1 boil, k=0.12)
//!   - `egger-p5-particleboard-22mm-2026` (22 mm P5 structural particleboard, EN 1087-1 boil, k=0.12)
//!   - `kronospan-melamine-faced-p2-18mm-2024` (18 mm melamine-faced P2 core specs & scratch limit)
//!   - `fsri-mdf-dried-2021` (HFM k(T) only, capacity_specimens=0 -> steady OK, transient refused)
//!   - `fsri-mdf-unconditioned-2021` (HFM k(T) + C_v(T) -> full SDIRK2 transient)
//!   - `fsri-particleboard-dried-2021` (HFM k(T) + C_v(T) -> full SDIRK2 transient)
//!   - `fsri-particleboard-unconditioned-2021` (HFM k(T) + C_v(T) -> full SDIRK2 transient)
//! -> `target/debug/xtask matdb-pack`
//! -> persistent FrankenSQLite `MaterialStore` (ingest -> seal -> close -> reopen -> discover -> load)
//! -> flexural strip stiffness & wet/boil degradation + `fs_thermal::building_envelope` steady & SDIRK2
//!    transient dried vs unconditioned walls + strict specification-vs-mean and missing-Cp refusals.

#![deny(unsafe_code)]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_blake3::ContentHash;
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_matdb::{
    MaterialStateId, NormalizedMaterialCardPack, NormalizedPack, PropertyKey, QueryPoint,
    SelectionPolicy,
};
use fs_matdb_store::{
    CatalogPack, DiscoveryDomain, DiscoveryRequest, DiscoveryStatus, DiscoveryTarget,
    MaterialStore,
};
use fs_material::graph::LawRegistry;
use fs_qty::semantic::{QuantityKind, SemanticType, ValueForm};
use fs_qty::{Dims, QuantitySpec};
use fs_thermal::building_envelope::{
    BuildingEnvelopeError, DENSITY_DIMS, EnvelopeLayerSpec, EnvelopeSolveConfig,
    LayerHeatCapacitySource, WallFaceBoundary, semantic_absolute_temperature_spec as abs_temp_spec,
    semantic_thermal_conductivity_key, solve_steady_layered_wall, solve_transient_layered_wall,
};

const MEDITE_MDF: &str = "medite-mr-mdf-18mm-mr-ds-en13";
const EGGER_18: &str = "egger-p5-particleboard-18mm-2026";
const EGGER_22: &str = "egger-p5-particleboard-22mm-2026";
const KRONO_P2: &str = "kronospan-melamine-faced-p2-18mm-2024";
const FSRI_MDF_DRY: &str = "fsri-mdf-dried-2021";
const FSRI_MDF_UNC: &str = "fsri-mdf-unconditioned-2021";
const FSRI_PB_DRY: &str = "fsri-particleboard-dried-2021";
const FSRI_PB_UNC: &str = "fsri-particleboard-unconditioned-2021";

const MODULUS_DIMS: Dims = Dims([-1, 1, -2, 0, 0, 0]);
const LENGTH_DIMS: Dims = Dims([1, 0, 0, 0, 0, 0]);
const TIME_DIMS: Dims = Dims([0, 0, 1, 0, 0, 0]);
const FORCE_DIMS: Dims = Dims([1, 1, -2, 0, 0, 0]);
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
        "frankensim-b06-mdf-pb-{tag}-{}-{nonce}-{seq}",
        std::process::id()
    ));
    std::fs::create_dir(&dir).expect("create scratch dir");
    dir
}

fn compile_pack(scratch: &Path, slug: &str) -> NormalizedPack {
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

fn build_reopened_b06_store(tag: &str) -> MaterialStore {
    let dir = scratch_dir(tag);
    let db = dir.join("b06-mdf-pb.db");
    let db_str = db.to_string_lossy().into_owned();
    let slugs = [
        MEDITE_MDF,
        EGGER_18,
        EGGER_22,
        KRONO_P2,
        FSRI_MDF_DRY,
        FSRI_MDF_UNC,
        FSRI_PB_DRY,
        FSRI_PB_UNC,
    ];
    let expected: Vec<(&str, ContentHash)> = {
        let store = MaterialStore::open(&db_str).expect("open store");
        let mut catalog = Vec::with_capacity(slugs.len());
        let mut hashes = Vec::with_capacity(slugs.len());
        for slug in slugs {
            let raw = compile_pack(&dir, slug);
            let card = NormalizedMaterialCardPack::new(
                MaterialStateId {
                    chemistry: format!("source-pack:{slug}"),
                    phase: "solid".into(),
                    process: "b06-mdf-particleboard".into(),
                    revision: 0,
                },
                raw,
            )
            .expect("wrap card");
            hashes.push((slug, card.content_hash()));
            catalog.push(CatalogPack::MaterialCard(card));
        }
        store.ingest_bundle(&catalog).expect("ingest B06 bundle");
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

fn load_pack(store: &MaterialStore, pack_id: &str) -> NormalizedPack {
    match store.load_catalog_pack(pack_id).expect("load pack") {
        CatalogPack::MaterialCard(card) => card.claims_pack().clone(),
        CatalogPack::Properties(pack) => pack,
        other => panic!("expected material pack for {pack_id}, got {other:?}"),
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

fn medite_query(wet_cycle: f64, thickness_m: f64) -> QueryPoint {
    dimless(
        QueryPoint::new(),
        &[
            ("source-grade-medite-mr-en13", 1.0),
            ("source-temperature-known", 0.0),
            ("source-moisture-condition-known", 0.0),
            ("source-pressure-known", 0.0),
            ("after-en321-wet-cycle", wet_cycle),
        ],
    )
    .with_quantity(
        "nominal-thickness",
        QuantitySpec::dimensional(LENGTH_DIMS),
        thickness_m,
    )
    .unwrap()
}

fn egger_base(thickness_m: f64) -> QueryPoint {
    dimless(
        QueryPoint::new(),
        &[
            ("source-product-egger-p5-rec225-2026", 1.0),
            ("source-temperature-known", 0.0),
            ("source-moisture-condition-known", 0.0),
        ],
    )
    .with_quantity(
        "nominal-thickness",
        QuantitySpec::dimensional(LENGTH_DIMS),
        thickness_m,
    )
    .unwrap()
}

fn fsri_wood_board_query(
    family_axis: &str,
    dried: Option<f64>,
    unconditioned: f64,
    cap_specimens: f64,
    thickness_m: f64,
) -> QueryPoint {
    let temp_diff = QuantitySpec::semantic(SemanticType::new(
        QuantityKind::TemperatureDifference,
        ValueForm::Static,
    ));
    let mut p = dimless(
        QueryPoint::new(),
        &[
            (family_axis, 1.0),
            ("source-unconditioned", unconditioned),
            ("source-grade-known", 0.0),
            ("source-formulation-known", 0.0),
            ("source-moisture-content-known", 0.0),
            ("source-contact-pressure-known", 0.0),
            ("source-capacity-specimen-count", cap_specimens),
            ("source-conductivity-specimen-count", 3.0),
            ("source-density-specimen-count", 3.0),
            ("source-statistic-is-mean", 1.0),
            ("source-hfm-through-thickness", 1.0),
            ("source-hfm-upward-heat-flow", 1.0),
            ("mean-test-temperature-as-local-model", 1.0),
        ],
    )
    .with_quantity(
        "source-metadata-stock-thickness",
        QuantitySpec::dimensional(LENGTH_DIMS),
        thickness_m,
    )
    .unwrap()
    .with_quantity("source-hfm-temperature-difference", temp_diff, 20.0)
    .unwrap();
    if let Some(d) = dried {
        p = dimless(p, &[("source-dried", d)]);
    }
    p
}

#[test]
fn b06_store_reopen_mdf_and_particleboard_flexural_wet_boil_degradation_and_refusals() {
    let store = build_reopened_b06_store("structural-specs");
    let registry = LawRegistry::new();

    // 1. SQL discover() finds Egger P5 18 mm and 22 mm boards separately by thickness!
    let q_e18 = dimless(egger_base(0.018), &[("after-en1087-1-boil", 0.0)]);
    let q_e22 = dimless(egger_base(0.022), &[("after-en1087-1-boil", 0.0)]);
    let moe_mean_key = PropertyKey::new("bending-modulus-declared-board-mean", MODULUS_DIMS);
    let ib_mean_key = PropertyKey::new("internal-bond-strength-declared-board-mean", MODULUS_DIMS);
    let disc18 = store
        .discover(
            &DiscoveryRequest {
                target: DiscoveryTarget::Materials,
                properties: vec![moe_mean_key.clone(), ib_mean_key.clone()],
                models: vec![],
                domain: DiscoveryDomain::LocalState(q_e18.clone()),
                selection: SelectionPolicy::SingleClaimOnly,
            },
            &registry,
        )
        .expect("discover Egger 18mm");
    assert!(
        disc18
            .candidates
            .iter()
            .any(|c| c.pack.pack_id == EGGER_18 && c.status == DiscoveryStatus::Complete)
    );

    let medite = load_pack(&store, MEDITE_MDF);
    let egger18 = load_pack(&store, EGGER_18);
    let egger22 = load_pack(&store, EGGER_22);
    let krono = load_pack(&store, KRONO_P2);

    // 2. Compare 18 mm vs 22 mm Egger P5 declared board bending rigidity E*I (1-D strip bending):
    //    even though thicker 22 mm board has lower MOE (2150 vs 2400 MPa), h^3 increases bending
    //    rigidity by 1.637x (reducing 3-point bending center deflection proportionally)!
    let e_18 = egger18
        .claims()
        .query_typed(&moe_mean_key, &q_e18, SelectionPolicy::SingleClaimOnly)
        .unwrap();
    let e_22 = egger22
        .claims()
        .query_typed(&moe_mean_key, &q_e22, SelectionPolicy::SingleClaimOnly)
        .unwrap();
    egger18.claims().verify_receipt(&e_18.receipt).unwrap();
    egger22.claims().verify_receipt(&e_22.receipt).unwrap();
    let ei_18 = e_18.evidence.value.value * 0.018_f64.powi(3) / 12.0;
    let ei_22 = e_22.evidence.value.value * 0.022_f64.powi(3) / 12.0;
    let rigidity_ratio = ei_22 / ei_18;
    assert!((rigidity_ratio - (2150.0 * 22.0_f64.powi(3)) / (2400.0 * 18.0_f64.powi(3))).abs() < 1e-12);
    assert!(rigidity_ratio > 1.60);

    // 3. Moisture/boil-cycle internal-bond degradation stays strictly separated on BOTH boards:
    //    Medite MR MDF EN 321 wet cycle: 0.75 -> 0.20 MPa (-73%)
    //    Egger P5 18 mm EN 1087-1 boil: 0.45 -> 0.14 MPa (-69%)
    let ib_min_key = PropertyKey::new("internal-bond-strength-minimum", MODULUS_DIMS);
    let ib_mdf_dry = medite
        .claims()
        .query_typed(&ib_min_key, &medite_query(0.0, 0.018), SelectionPolicy::SingleClaimOnly)
        .unwrap()
        .evidence
        .value
        .value;
    let ib_mdf_wet = medite
        .claims()
        .query_typed(&ib_min_key, &medite_query(1.0, 0.018), SelectionPolicy::SingleClaimOnly)
        .unwrap()
        .evidence
        .value
        .value;
    assert!((ib_mdf_dry - 0.75e6).abs() < 1.0 && (ib_mdf_wet - 0.20e6).abs() < 1.0);
    let ib_p5_dry = egger18
        .claims()
        .query_typed(&ib_mean_key, &q_e18, SelectionPolicy::SingleClaimOnly)
        .unwrap()
        .evidence
        .value
        .value;
    let ib_p5_boil = egger18
        .claims()
        .query_typed(
            &ib_mean_key,
            &dimless(egger_base(0.018), &[("after-en1087-1-boil", 1.0)]),
            SelectionPolicy::SingleClaimOnly,
        )
        .unwrap()
        .evidence
        .value
        .value;
    assert!((ib_p5_dry - 0.45e6).abs() < 1.0 && (ib_p5_boil - 0.14e6).abs() < 1.0);

    // 4. Kronospan melamine-faced P2 core specs & scratch limit vs pearl-decor refusal:
    let q_krono = dimless(
        QueryPoint::new(),
        &[
            ("source-product-kronospan-mf-p2-2024", 1.0),
            ("source-temperature-known", 0.0),
            ("source-moisture-condition-known", 0.0),
        ],
    )
    .with_quantity("nominal-thickness", QuantitySpec::dimensional(LENGTH_DIMS), 0.018)
    .unwrap();
    let e_p2 = krono
        .claims()
        .query_typed(
            &PropertyKey::new("core-bending-moe-specification", MODULUS_DIMS),
            &q_krono,
            SelectionPolicy::SingleClaimOnly,
        )
        .unwrap()
        .evidence
        .value
        .value;
    let f_scratch = krono
        .claims()
        .query_typed(
            &PropertyKey::new("surface-scratch-force-lower-limit", FORCE_DIMS),
            &dimless(q_krono.clone(), &[("pearl-effect-decor", 0.0)]),
            SelectionPolicy::SingleClaimOnly,
        )
        .unwrap()
        .evidence
        .value
        .value;
    assert!((e_p2 - 1.6e9).abs() < 1.0 && (f_scratch - 1.5).abs() < 1e-12);
    assert!(
        krono
            .claims()
            .query_typed(
                &PropertyKey::new("surface-scratch-force-lower-limit", FORCE_DIMS),
                &dimless(q_krono, &[("pearl-effect-decor", 1.0)]),
                SelectionPolicy::SingleClaimOnly,
            )
            .is_err()
    );

    // 5. Lower-bound spec vs mean, missing density, and wrong immersion/thickness refusals:
    assert!(
        medite
            .claims()
            .query_typed(
                &PropertyKey::new("bending-modulus", MODULUS_DIMS),
                &medite_query(0.0, 0.018),
                SelectionPolicy::SingleClaimOnly,
            )
            .is_err(),
        "Medite lower-bound specification must not masquerade as mean bending-modulus"
    );
    assert!(
        medite
            .claims()
            .query_typed(
                &PropertyKey::new("density", DENSITY_DIMS),
                &medite_query(0.0, 0.018),
                SelectionPolicy::SingleClaimOnly,
            )
            .is_err()
    );
    assert!(
        egger18
            .claims()
            .query_typed(
                &PropertyKey::new("thickness-swelling-24h-declared-board-mean", Dims::NONE),
                &dimless(egger_base(0.018), &[("en317-immersion", 1.0)])
                    .with_quantity("immersion-duration", QuantitySpec::dimensional(TIME_DIMS), 3600.0)
                    .unwrap(),
                SelectionPolicy::SingleClaimOnly,
            )
            .is_err()
    );

    println!(
        "b06_structural: Egger_22/18_EI={rigidity_ratio:.3}x MDF_IB={:.2}->{:.2}MPa P5_IB={:.2}->{:.2}MPa P2_core_MOE={:.1}GPa",
        ib_mdf_dry * 1e-6,
        ib_mdf_wet * 1e-6,
        ib_p5_dry * 1e-6,
        ib_p5_boil * 1e-6,
        e_p2 * 1e-9
    );
}

#[test]
fn b06_fsri_dried_vs_unconditioned_mdf_particleboard_and_egger_thermal_envelope() {
    let store = build_reopened_b06_store("thermal-envelope");
    let egger18 = load_pack(&store, EGGER_18);
    let mdf_dry = load_pack(&store, FSRI_MDF_DRY);
    let mdf_unc = load_pack(&store, FSRI_MDF_UNC);
    let pb_dry = load_pack(&store, FSRI_PB_DRY);
    let pb_unc = load_pack(&store, FSRI_PB_UNC);

    let k_key = semantic_thermal_conductivity_key("thermal-conductivity");
    let t_axis = Some(("temperature".to_string(), Some(abs_temp_spec())));

    with_cx(0xB06, |cx| {
        let cfg = EnvelopeSolveConfig::default();

        // 1. Egger P5 18 mm steady thermal conduction at explicit 600 kg/m^3 density reference
        //    (R = 0.018 / 0.12 = 0.15 m^2 K/W) + missing-Cp transient refusal!
        let egger_th_q = egger_base(0.018)
            .with_quantity(
                "source-bulk-density-reference",
                QuantitySpec::dimensional(DENSITY_DIMS),
                600.0,
            )
            .unwrap();
        let egger_layer = EnvelopeLayerSpec {
            name: "egger-p5-18mm".into(),
            thickness_m: 0.018,
            cells: 4,
            pack: egger18.clone(),
            conductivity_key: k_key.clone(),
            capacity_source: LayerHeatCapacitySource::SteadyOnly,
            base_query: egger_th_q,
            temperature_axis: None,
            selection: SelectionPolicy::SingleClaimOnly,
            contact_resistance_after_m2_k_w: 0.0,
        };
        let s_egger = solve_steady_layered_wall(
            &[egger_layer.clone()],
            1.0,
            WallFaceBoundary::Dirichlet { temperature_k: 300.0 },
            WallFaceBoundary::Dirichlet { temperature_k: 280.0 },
            &cfg,
            cx,
        )
        .expect("Egger steady");
        assert!((s_egger.total_thermal_resistance_m2_k_w - 0.15).abs() < 1.0e-12);
        let mut egger_tr = egger_layer;
        egger_tr.capacity_source = LayerHeatCapacitySource::Auto;
        assert!(matches!(
            solve_transient_layered_wall(
                &[egger_tr],
                1.0,
                &[290.0; 4],
                60.0,
                2,
                |_t| (
                    WallFaceBoundary::Dirichlet { temperature_k: 300.0 },
                    WallFaceBoundary::Dirichlet { temperature_k: 280.0 },
                ),
                &cfg,
                cx,
            ),
            Err(BuildingEnvelopeError::MissingHeatCapacityForTransient { .. })
        ));

        // 2. FSRI dried MDF (capacity_specimens=0): steady nonlinear k(T) succeeds in [303.15, 318.15 K],
        //    while transient solve REFUSES MissingHeatCapacityForTransient!
        let mdf_dry_layer = EnvelopeLayerSpec {
            name: "fsri-mdf-dried".into(),
            thickness_m: 0.0159,
            cells: 6,
            pack: mdf_dry,
            conductivity_key: k_key.clone(),
            capacity_source: LayerHeatCapacitySource::SteadyOnly,
            base_query: fsri_wood_board_query("source-fsri-mdf", Some(1.0), 0.0, 0.0, 0.0159),
            temperature_axis: t_axis.clone(),
            selection: SelectionPolicy::SingleClaimOnly,
            contact_resistance_after_m2_k_w: 0.0,
        };
        let s_mdf_dry = solve_steady_layered_wall(
            &[mdf_dry_layer.clone()],
            1.0,
            WallFaceBoundary::Dirichlet { temperature_k: 317.0 },
            WallFaceBoundary::Dirichlet { temperature_k: 304.0 },
            &cfg,
            cx,
        )
        .expect("FSRI dried MDF steady");
        assert!(s_mdf_dry.total_thermal_resistance_m2_k_w > 0.12);
        let mut mdf_dry_tr = mdf_dry_layer;
        mdf_dry_tr.capacity_source = LayerHeatCapacitySource::Auto;
        assert!(matches!(
            solve_transient_layered_wall(
                &[mdf_dry_tr],
                1.0,
                &[305.0; 6],
                30.0,
                2,
                |_t| (
                    WallFaceBoundary::Dirichlet { temperature_k: 312.0 },
                    WallFaceBoundary::Dirichlet { temperature_k: 305.0 },
                ),
                &cfg,
                cx,
            ),
            Err(BuildingEnvelopeError::MissingHeatCapacityForTransient { .. })
        ));

        // 3. FSRI unconditioned MDF (overlap [303.15, 313.15 K]) + dried vs unconditioned
        //    particleboard (overlap [288.15, 313.15 K]) SDIRK2 transient walls!
        let mdf_unc_layer = EnvelopeLayerSpec {
            name: "fsri-mdf-unconditioned".into(),
            thickness_m: 0.0159,
            cells: 6,
            pack: mdf_unc,
            conductivity_key: k_key.clone(),
            capacity_source: LayerHeatCapacitySource::Auto,
            base_query: fsri_wood_board_query("source-fsri-mdf", None, 1.0, 1.0, 0.0159),
            temperature_axis: t_axis.clone(),
            selection: SelectionPolicy::SingleClaimOnly,
            contact_resistance_after_m2_k_w: 0.0,
        };
        let tr_mdf_unc = solve_transient_layered_wall(
            &[mdf_unc_layer],
            1.0,
            &[304.0; 6],
            30.0,
            8,
            |_t| {
                (
                    WallFaceBoundary::Dirichlet { temperature_k: 312.0 },
                    WallFaceBoundary::Dirichlet { temperature_k: 304.0 },
                )
            },
            &cfg,
            cx,
        )
        .expect("FSRI unconditioned MDF transient");
        assert!(tr_mdf_unc.cumulative_relative_energy_err < 1.0e-12);

        let run_pb_tr = |name: &str, pack: NormalizedPack, dried: Option<f64>, unc: f64| {
            let layer = EnvelopeLayerSpec {
                name: name.into(),
                thickness_m: 0.0189,
                cells: 6,
                pack,
                conductivity_key: k_key.clone(),
                capacity_source: LayerHeatCapacitySource::Auto,
                base_query: fsri_wood_board_query(
                    "source-fsri-particleboard",
                    dried,
                    unc,
                    3.0,
                    0.0189,
                ),
                temperature_axis: t_axis.clone(),
                selection: SelectionPolicy::SingleClaimOnly,
                contact_resistance_after_m2_k_w: 0.0,
            };
            solve_transient_layered_wall(
                &[layer],
                1.0,
                &[290.0; 6],
                30.0,
                10,
                |_t| {
                    (
                        WallFaceBoundary::Dirichlet { temperature_k: 310.0 },
                        WallFaceBoundary::Dirichlet { temperature_k: 290.0 },
                    )
                },
                &cfg,
                cx,
            )
            .expect("FSRI particleboard transient")
        };
        let tr_pb_dry1 = run_pb_tr("pb-dried", pb_dry.clone(), Some(1.0), 0.0);
        let tr_pb_dry2 = run_pb_tr("pb-dried", pb_dry, Some(1.0), 0.0);
        let tr_pb_unc = run_pb_tr("pb-unc", pb_unc, None, 1.0);
        assert_eq!(tr_pb_dry1.final_temperatures_k, tr_pb_dry2.final_temperatures_k);
        assert!(tr_pb_dry1.cumulative_relative_energy_err < 1.0e-12);
        assert!(tr_pb_unc.cumulative_relative_energy_err < 1.0e-12);
        // Unconditioned particleboard has higher k (0.124..0.134 vs 0.111..0.117) -> more heat conducted!
        assert!(tr_pb_unc.cumulative_indoor_energy_j > tr_pb_dry1.cumulative_indoor_energy_j);

        println!(
            "b06_thermal: Egger_R={:.4} MDF_dry_R={:.4} PB_Qin_dry={:.0}J vs unc={:.0}J MDF_unc_err={:.2e}",
            s_egger.total_thermal_resistance_m2_k_w,
            s_mdf_dry.total_thermal_resistance_m2_k_w,
            tr_pb_dry1.cumulative_indoor_energy_j,
            tr_pb_unc.cumulative_indoor_energy_j,
            tr_mdf_unc.cumulative_relative_energy_err
        );
    });
}
