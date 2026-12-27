//! Full-stack B08 (`frankensim-7sga6.4.8`), B09 (`frankensim-7sga6.4.9`), and
//! B10 (`frankensim-7sga6.4.10`) E2E verification executed against 13 committed
//! `data/matdb/seed-v1/` building-material decks:
//!   - B10 Insulation:
//!       `eps-nist-srm1453-2013` (2-D surface k(mean-T, bulk-density)),
//!       `austrotherm-xps-top30-sf-2026` (thickness-stepped XPS),
//!       `rockwool-prorox-sl960-en-2020` (nonlinear high-T k(T) 50..660 C),
//!       `fsri-xps-board-unconditioned-2022` (k(T) + C_v(T)),
//!       `fsri-mineral-wool-unconditioned-2021` (k(T) + C_v(T))
//!   - B09 Mortar, Brick & Gypsum:
//!       `cement-mortar-wc045-moreno2019`,
//!       `brick-common-cfast-sp1041`,
//!       `gypsum-board-5-8-cfast`,
//!       `gypsum-board-type-x-5-8-cfast`,
//!       `fsri-gypsum-wallboard-dried-2021`,
//!       `fsri-gypsum-wallboard-unconditioned-2021`
//!   - B08 Concrete:
//!       `concrete-nac-wc045-moreno2019`,
//!       `concrete-argex-wc045-moreno2019`
//! -> `target/debug/xtask matdb-pack`
//! -> persistent FrankenSQLite `MaterialStore` (ingest -> seal -> close -> reopen -> discover -> load)
//! -> `fs_thermal::building_envelope` steady nonlinear & SDIRK2 transient walls + Kirchhoff checks +
//!    exact First-Law conservation + bit-identical deterministic replay + strict domain/caveat refusals.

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
    LayerHeatCapacitySource, SPECIFIC_HEAT_DIMS, WallFaceBoundary,
    semantic_absolute_temperature_spec as abs_temp_spec, semantic_thermal_conductivity_key,
    solve_steady_layered_wall, solve_transient_layered_wall,
};

const EPS_NIST: &str = "eps-nist-srm1453-2013";
const XPS_AUSTRO: &str = "austrotherm-xps-top30-sf-2026";
const ROCKWOOL: &str = "rockwool-prorox-sl960-en-2020";
const FSRI_XPS: &str = "fsri-xps-board-unconditioned-2022";
const FSRI_MW: &str = "fsri-mineral-wool-unconditioned-2021";
const MORTAR: &str = "cement-mortar-wc045-moreno2019";
const BRICK_CFAST: &str = "brick-common-cfast-sp1041";
const GYP_ORD: &str = "gypsum-board-5-8-cfast";
const GYP_TYPEX: &str = "gypsum-board-type-x-5-8-cfast";
const FSRI_GYP_DRY: &str = "fsri-gypsum-wallboard-dried-2021";
const FSRI_GYP_UNC: &str = "fsri-gypsum-wallboard-unconditioned-2021";
const CONC_NAC: &str = "concrete-nac-wc045-moreno2019";
const CONC_ARGEX: &str = "concrete-argex-wc045-moreno2019";

const LENGTH_DIMS: Dims = Dims([1, 0, 0, 0, 0, 0]);
const TIME_DIMS: Dims = Dims([0, 0, 1, 0, 0, 0]);
const TEMP_DIMS: Dims = Dims([0, 0, 0, 1, 0, 0]);
const STRESS_DIMS: Dims = Dims([-1, 1, -2, 0, 0, 0]);
const SPEED_DIMS: Dims = Dims([1, 0, -1, 0, 0, 0]);

static NEXT_TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn with_cx<R>(seed: u64, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new_clock_free();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let key = StreamKey {
            seed,
            kernel_id: seed,
            tile: 0,
            iteration: 0,
        };
        let cx = Cx::new(&gate, arena, key, Budget::INFINITE, ExecMode::Deterministic);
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
    assert!(
        bin.is_file(),
        "expected built xtask binary at {} for matdb-pack compilation",
        bin.display()
    );
    bin
}

fn scratch_dir(tag: &str) -> PathBuf {
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let seq = NEXT_TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "frankensim-b08-b09-b10-{tag}-{}-{nonce}-{seq}",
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

fn build_reopened_store(tag: &str, slugs: &[&str]) -> MaterialStore {
    let dir = scratch_dir(tag);
    let db = dir.join("building-materials.db");
    let db_str = db.to_string_lossy().into_owned();
    let expected: Vec<(&str, ContentHash)> = {
        let store = MaterialStore::open(&db_str).expect("open store");
        let mut catalog = Vec::with_capacity(slugs.len());
        let mut hashes = Vec::with_capacity(slugs.len());
        for &slug in slugs {
            let raw = compile_pack(&dir, slug);
            let card = NormalizedMaterialCardPack::new(
                MaterialStateId {
                    chemistry: format!("source-pack:{slug}"),
                    phase: "solid".into(),
                    process: "building-envelope".into(),
                    revision: 0,
                },
                raw,
            )
            .expect("wrap card");
            hashes.push((slug, card.content_hash()));
            catalog.push(CatalogPack::MaterialCard(card));
        }
        store.ingest_bundle(&catalog).expect("ingest bundle");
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

fn eps_query(bulk_density_kg_m3: f64, delta_t_k: f64, protocol_ok: f64) -> QueryPoint {
    dimless(
        QueryPoint::new(),
        &[
            ("source-lot-srm1453", 1.0),
            ("source-conditioning-protocol-satisfied", protocol_ok),
            ("unstacked-unsliced-uncontaminated-board", 1.0),
        ],
    )
    .with_quantity(
        "bulk-density",
        QuantitySpec::dimensional(DENSITY_DIMS),
        bulk_density_kg_m3,
    )
    .unwrap()
    .with_quantity(
        "temperature-difference",
        QuantitySpec::dimensional(TEMP_DIMS),
        delta_t_k,
    )
    .unwrap()
}

fn austrotherm_query(thickness_m: f64) -> QueryPoint {
    dimless(
        QueryPoint::new(),
        &[
            ("source-grade-austrotherm-xps-top30-sf-2026", 1.0),
            ("source-temperature-known", 0.0),
            ("source-moisture-condition-known", 0.0),
            ("source-pressure-known", 0.0),
            ("source-is-declared-value", 1.0),
        ],
    )
    .with_quantity(
        "nominal-thickness",
        QuantitySpec::dimensional(LENGTH_DIMS),
        thickness_m,
    )
    .unwrap()
}

fn prorox_k_base() -> QueryPoint {
    dimless(
        QueryPoint::new(),
        &[
            ("source-grade-prorox-sl960-en-2020", 1.0),
            ("source-temperature-known", 1.0),
            ("source-moisture-condition-known", 0.0),
            ("source-pressure-known", 0.0),
        ],
    )
}

fn fsri_unconditioned_query(family_axis: &str, stock_thickness_m: f64) -> QueryPoint {
    let temp_diff = QuantitySpec::semantic(SemanticType::new(
        QuantityKind::TemperatureDifference,
        ValueForm::Static,
    ));
    dimless(
        QueryPoint::new(),
        &[
            (family_axis, 1.0),
            ("source-unconditioned", 1.0),
            ("source-grade-known", 0.0),
            ("source-formulation-known", 0.0),
            ("source-moisture-content-known", 0.0),
            ("source-contact-pressure-known", 0.0),
            ("source-statistic-is-mean", 1.0),
            ("source-specimen-count", 3.0),
            ("source-hfm-through-thickness", 1.0),
            ("source-hfm-upward-heat-flow", 1.0),
            ("mean-test-temperature-as-local-model", 1.0),
        ],
    )
    .with_quantity(
        "source-stock-thickness",
        QuantitySpec::dimensional(LENGTH_DIMS),
        stock_thickness_m,
    )
    .unwrap()
    .with_quantity("source-hfm-temperature-difference", temp_diff, 20.0)
    .unwrap()
}

fn fsri_dried_gypsum_query() -> QueryPoint {
    let temp_diff = QuantitySpec::semantic(SemanticType::new(
        QuantityKind::TemperatureDifference,
        ValueForm::Static,
    ));
    dimless(
        QueryPoint::new(),
        &[
            ("source-fsri-gypsum-wallboard", 1.0),
            ("source-unconditioned", 0.0),
            ("source-dried", 1.0),
            ("source-grade-known", 0.0),
            ("source-formulation-known", 0.0),
            ("source-moisture-content-known", 0.0),
            ("source-contact-pressure-known", 0.0),
            ("source-material-axis-known", 0.0),
            ("source-specimens-matched", 0.0),
            ("source-specimen-count", 3.0),
            ("source-metadata-stock-thickness-known", 1.0),
            ("source-statistic-is-mean", 1.0),
            ("source-hfm-through-thickness", 1.0),
            ("source-hfm-upward-heat-flow", 1.0),
            ("mean-test-temperature-as-local-model", 1.0),
        ],
    )
    .with_quantity(
        "source-metadata-stock-thickness",
        QuantitySpec::dimensional(LENGTH_DIMS),
        0.012800000000000001,
    )
    .unwrap()
    .with_quantity("source-hfm-temperature-difference", temp_diff, 20.0)
    .unwrap()
}

fn cfast_brick_query() -> QueryPoint {
    dimless(
        QueryPoint::new(),
        &[
            ("source-test-temperature-known", 0.0),
            ("source-moisture-condition-known", 0.0),
            ("source-material-processing-known", 0.0),
            ("source-measurement-method-known", 0.0),
        ],
    )
}

fn cfast_gypsum_query() -> QueryPoint {
    dimless(
        QueryPoint::new(),
        &[
            ("source-test-temperature-known", 0.0),
            ("source-moisture-condition-known", 0.0),
            ("source-product-and-formulation-known", 0.0),
            ("source-measurement-method-known", 0.0),
        ],
    )
}

fn moreno_query(
    wc_ratio: f64,
    curing_days: f64,
    moisture_protocol: f64,
    derived_cp: bool,
    ultrasonic_dyn: bool,
) -> QueryPoint {
    let mut p = dimless(
        QueryPoint::new(),
        &[
            ("source-reference-state", 1.0),
            ("source-temperature-known", 0.0),
            ("water-cement-mass-ratio", wc_ratio),
            ("source-moisture-protocol", moisture_protocol),
        ],
    )
    .with_quantity(
        "water-curing-duration",
        QuantitySpec::dimensional(TIME_DIMS),
        curing_days * 86_400.0,
    )
    .unwrap();
    if derived_cp {
        p = dimless(
            p,
            &[
                ("source-derived-heat-capacity", 1.0),
                ("source-thermal-closure-verified", 0.0),
            ],
        );
    }
    if ultrasonic_dyn {
        p = dimless(p, &[("source-ultrasonic-dynamic-modulus", 1.0)]);
    }
    p
}

#[test]
fn b10_insulation_2d_eps_surface_xps_thickness_prorox_nonlinear_and_fsri_transient() {
    let store = build_reopened_store(
        "b10-insulation",
        &[EPS_NIST, XPS_AUSTRO, ROCKWOOL, FSRI_XPS, FSRI_MW],
    );
    let registry = LawRegistry::new();
    let k_key = semantic_thermal_conductivity_key("thermal-conductivity");
    with_cx(0xB10, |cx| {
    let cfg = EnvelopeSolveConfig::default();

    // 1. SQL discover() finds NIST SRM 1453 EPS on its 2-D surface domain.
    let q_eps_297 = eps_query(40.0, 20.0, 1.0)
        .with_quantity("mean-temperature", abs_temp_spec(), 297.0)
        .unwrap();
    let disc = store
        .discover(
            &DiscoveryRequest {
                target: DiscoveryTarget::Materials,
                properties: vec![k_key.clone()],
                models: vec![],
                domain: DiscoveryDomain::LocalState(q_eps_297),
                selection: SelectionPolicy::SingleClaimOnly,
            },
            &registry,
        )
        .expect("discover EPS SRM 1453");
    assert!(
        disc.candidates
            .iter()
            .any(|c| c.pack.pack_id == EPS_NIST && c.status == DiscoveryStatus::Complete)
    );

    // 2. EPS NIST SRM 1453 2-D surface k(mean_temperature, bulk_density):
    //    warmer temperature raises k; higher bulk density (46 vs 37 kg/m^3) slightly lowers k!
    let eps = load_pack(&store, EPS_NIST);
    let eval_eps = |t_k: f64, rho: f64| -> f64 {
        let q = eps_query(rho, 20.0, 1.0)
            .with_quantity("mean-temperature", abs_temp_spec(), t_k)
            .unwrap();
        let a = eps
            .claims()
            .query_typed(&k_key, &q, SelectionPolicy::SingleClaimOnly)
            .expect("query EPS 2D");
        eps.claims().verify_receipt(&a.receipt).unwrap();
        a.evidence.value.value
    };
    let k_cold_lo = eval_eps(281.0, 37.0);
    let k_hot_lo = eval_eps(313.0, 37.0);
    let k_cold_hi = eval_eps(281.0, 46.0);
    assert!(k_hot_lo > k_cold_lo && k_cold_hi < k_cold_lo);

    // Steady conduction across 0.050 m EPS board using `mean-temperature` axis:
    let eps_layer = EnvelopeLayerSpec {
        name: "eps-srm1453".into(),
        thickness_m: 0.050,
        cells: 8,
        pack: eps.clone(),
        conductivity_key: k_key.clone(),
        capacity_source: LayerHeatCapacitySource::SteadyOnly,
        base_query: eps_query(41.5, 20.0, 1.0),
        temperature_axis: Some(("mean-temperature".into(), Some(abs_temp_spec()))),
        selection: SelectionPolicy::SingleClaimOnly,
        contact_resistance_after_m2_k_w: 0.0,
    };
    let eps_steady = solve_steady_layered_wall(
        &[eps_layer.clone()],
        1.0,
        WallFaceBoundary::Dirichlet { temperature_k: 310.0 },
        WallFaceBoundary::Dirichlet { temperature_k: 284.0 },
        &cfg,
        &cx,
    )
    .expect("EPS steady conduction");
    assert!(eps_steady.total_thermal_resistance_m2_k_w > 1.40);
    // Transient MUST refuse because SRM 1453 only provides conductivity, no Cp:
    let mut eps_tr = eps_layer;
    eps_tr.capacity_source = LayerHeatCapacitySource::Auto;
    assert!(matches!(
        solve_transient_layered_wall(
            &[eps_tr],
            1.0,
            &[295.0; 8],
            60.0,
            2,
            |_t| (
                WallFaceBoundary::Dirichlet { temperature_k: 310.0 },
                WallFaceBoundary::Dirichlet { temperature_k: 284.0 },
            ),
            &cfg,
            &cx,
        ),
        Err(BuildingEnvelopeError::MissingHeatCapacityForTransient { .. })
    ));
    // EPS OOD refusals: density out of [37, 46], temp out of [281, 313], delta_T != 20, protocol=0.
    for bad in [
        eps_query(30.0, 20.0, 1.0)
            .with_quantity("mean-temperature", abs_temp_spec(), 297.0)
            .unwrap(),
        eps_query(40.0, 20.0, 1.0)
            .with_quantity("mean-temperature", abs_temp_spec(), 330.0)
            .unwrap(),
        eps_query(40.0, 10.0, 1.0)
            .with_quantity("mean-temperature", abs_temp_spec(), 297.0)
            .unwrap(),
        eps_query(40.0, 20.0, 0.0)
            .with_quantity("mean-temperature", abs_temp_spec(), 297.0)
            .unwrap(),
    ] {
        assert!(
            eps.claims()
                .query_typed(&k_key, &bad, SelectionPolicy::SingleClaimOnly)
                .is_err()
        );
    }

    // 3. Austrotherm XPS TOP 30 SF thickness-stepped k (40 mm vs 100 mm vs 160 mm) + OOD refusal.
    let xps = load_pack(&store, XPS_AUSTRO);
    let k_40 = xps
        .claims()
        .query_typed(&k_key, &austrotherm_query(0.040), SelectionPolicy::SingleClaimOnly)
        .unwrap()
        .evidence
        .value
        .value;
    let k_100 = xps
        .claims()
        .query_typed(&k_key, &austrotherm_query(0.100), SelectionPolicy::SingleClaimOnly)
        .unwrap()
        .evidence
        .value
        .value;
    let k_160 = xps
        .claims()
        .query_typed(&k_key, &austrotherm_query(0.160), SelectionPolicy::SingleClaimOnly)
        .unwrap()
        .evidence
        .value
        .value;
    assert!(k_40 < k_100 && k_100 < k_160);
    assert!(
        xps.claims()
            .query_typed(&k_key, &austrotherm_query(0.015), SelectionPolicy::SingleClaimOnly)
            .is_err()
    );

    // 4. Rockwool ProRox SL 960 high-temperature nonlinear k(T) (50..660 C = 323.15..933.15 K):
    //    exact Kirchhoff integral q * L = int_{T_c}^{T_h} k(T) dT verifies nonlinear steady solve!
    let rw = load_pack(&store, ROCKWOOL);
    let (t_hot, t_cold, l_rw) = (850.0_f64, 350.0_f64, 0.100_f64);
    let rw_layer = EnvelopeLayerSpec {
        name: "prorox-sl960".into(),
        thickness_m: l_rw,
        cells: 40,
        pack: rw.clone(),
        conductivity_key: k_key.clone(),
        capacity_source: LayerHeatCapacitySource::SteadyOnly,
        base_query: prorox_k_base(),
        temperature_axis: Some(("temperature".into(), Some(abs_temp_spec()))),
        selection: SelectionPolicy::SingleClaimOnly,
        contact_resistance_after_m2_k_w: 0.0,
    };
    let rw_steady = solve_steady_layered_wall(
        &[rw_layer.clone()],
        1.0,
        WallFaceBoundary::Dirichlet { temperature_k: t_hot },
        WallFaceBoundary::Dirichlet { temperature_k: t_cold },
        &cfg,
        &cx,
    )
    .expect("ProRox nonlinear steady");
    // Independent Kirchhoff integral on 500 subintervals:
    let mut kirchhoff = 0.0_f64;
    let n_k = 500usize;
    let dtk = (t_hot - t_cold) / (n_k as f64);
    let eval_rw_k = |t_k: f64| -> f64 {
        rw.claims()
            .query_typed(
                &k_key,
                &prorox_k_base()
                    .with_quantity("temperature", abs_temp_spec(), t_k)
                    .unwrap(),
                SelectionPolicy::SingleClaimOnly,
            )
            .unwrap()
            .evidence
            .value
            .value
    };
    for i in 0..n_k {
        let ta = t_cold + (i as f64) * dtk;
        let tb = ta + dtk;
        kirchhoff += 0.5 * (eval_rw_k(ta) + eval_rw_k(tb)) * dtk;
    }
    let q_kirchhoff = kirchhoff / l_rw;
    let rel_kirchhoff = (rw_steady.indoor_flux_w_m2 - q_kirchhoff).abs() / q_kirchhoff;
    assert!(
        rel_kirchhoff < 5.0e-4,
        "ProRox nonlinear steady flux {:.3} drifted from Kirchhoff {:.3} (rel={rel_kirchhoff:.2e})",
        rw_steady.indoor_flux_w_m2,
        q_kirchhoff
    );
    // ProRox declares rho & k(T) but NO Cp -> transient MUST refuse, and T=300 K (< 50 C) MUST refuse!
    let mut rw_tr = rw_layer;
    rw_tr.capacity_source = LayerHeatCapacitySource::Auto;
    assert!(matches!(
        solve_transient_layered_wall(
            &[rw_tr],
            1.0,
            &[400.0; 40],
            60.0,
            2,
            |_t| (
                WallFaceBoundary::Dirichlet { temperature_k: 500.0 },
                WallFaceBoundary::Dirichlet { temperature_k: 400.0 },
            ),
            &cfg,
            &cx,
        ),
        Err(BuildingEnvelopeError::MissingHeatCapacityForTransient { .. })
    ));
    assert!(
        rw.claims()
            .query_typed(
                &k_key,
                &prorox_k_base()
                    .with_quantity("temperature", abs_temp_spec(), 300.0)
                    .unwrap(),
                SelectionPolicy::SingleClaimOnly,
            )
            .is_err()
    );

    // 5. FSRI XPS vs Mineral Wool SDIRK2 transient wall contrast inside shared [290, 310 K] window.
    let fsri_xps = load_pack(&store, FSRI_XPS);
    let fsri_mw = load_pack(&store, FSRI_MW);
    let run_fsri_tr = |name: &str, pack: NormalizedPack, family: &str, stock_t: f64| {
        let layer = EnvelopeLayerSpec {
            name: name.into(),
            thickness_m: 0.050,
            cells: 10,
            pack,
            conductivity_key: k_key.clone(),
            capacity_source: LayerHeatCapacitySource::Auto,
            base_query: fsri_unconditioned_query(family, stock_t),
            temperature_axis: Some(("temperature".into(), Some(abs_temp_spec()))),
            selection: SelectionPolicy::SingleClaimOnly,
            contact_resistance_after_m2_k_w: 0.0,
        };
        solve_transient_layered_wall(
            &[layer],
            1.0,
            &[290.0; 10],
            120.0,
            10,
            |_t| {
                (
                    WallFaceBoundary::Dirichlet { temperature_k: 310.0 },
                    WallFaceBoundary::Dirichlet { temperature_k: 290.0 },
                )
            },
            &cfg,
            &cx,
        )
        .expect("FSRI transient")
    };
    let tr_xps1 = run_fsri_tr("fsri-xps", fsri_xps.clone(), "source-fsri-xps-board", 0.0254);
    let tr_xps2 = run_fsri_tr("fsri-xps", fsri_xps, "source-fsri-xps-board", 0.0254);
    let tr_mw = run_fsri_tr(
        "fsri-mw",
        fsri_mw,
        "source-fsri-mineral-wool",
        0.088999999999999996,
    );
    assert_eq!(tr_xps1.final_temperatures_k, tr_xps2.final_temperatures_k);
    assert!(tr_xps1.cumulative_relative_energy_err < 1.0e-12);
    assert!(tr_mw.cumulative_relative_energy_err < 1.0e-12);
    // XPS has lower thermal conductivity than mineral wool -> lower cumulative heat entering hot face:
    assert!(tr_xps1.cumulative_indoor_energy_j < tr_mw.cumulative_indoor_energy_j);

    println!(
        "b10_insulation: EPS_R={:.3} ProRox_q={:.1}W/m2 (kirchhoff_err={rel_kirchhoff:.2e}) FSRI_Qin_XPS={:.0}J vs MW={:.0}J",
        eps_steady.total_thermal_resistance_m2_k_w,
        rw_steady.indoor_flux_w_m2,
        tr_xps1.cumulative_indoor_energy_j,
        tr_mw.cumulative_indoor_energy_j
    );
    });
}

#[test]
fn b09_mortar_brick_ordinary_vs_type_x_gypsum_steady_transient_and_refusals() {
    let store = build_reopened_store(
        "b09-masonry-gypsum",
        &[
            MORTAR,
            BRICK_CFAST,
            GYP_ORD,
            GYP_TYPEX,
            FSRI_GYP_DRY,
            FSRI_GYP_UNC,
        ],
    );
    let k_key = semantic_thermal_conductivity_key("thermal-conductivity");
    with_cx(0xB09, |cx| {
    let cfg = EnvelopeSolveConfig::default();

    let mortar = load_pack(&store, MORTAR);
    let brick = load_pack(&store, BRICK_CFAST);
    let gyp_ord = load_pack(&store, GYP_ORD);
    let gyp_tx = load_pack(&store, GYP_TYPEX);

    // 1. Multi-layer masonry assembly [Gypsum (16 mm) / Cement Mortar (15 mm) / Common Brick (76 mm)]:
    //    compare ordinary 5/8" gypsum (k=0.16, rho=790) vs Type X 5/8" gypsum (k=0.14, rho=770)!
    let make_wall = |gyp_pack: NormalizedPack, label: &str| {
        vec![
            EnvelopeLayerSpec {
                name: label.into(),
                thickness_m: 0.016,
                cells: 4,
                pack: gyp_pack,
                conductivity_key: k_key.clone(),
                capacity_source: LayerHeatCapacitySource::Auto,
                base_query: cfast_gypsum_query(),
                temperature_axis: None,
                selection: SelectionPolicy::SingleClaimOnly,
                contact_resistance_after_m2_k_w: 0.0,
            },
            EnvelopeLayerSpec {
                name: "cement-mortar".into(),
                thickness_m: 0.015,
                cells: 4,
                pack: mortar.clone(),
                conductivity_key: k_key.clone(),
                capacity_source: LayerHeatCapacitySource::Auto,
                base_query: moreno_query(0.45, 28.0, 0.0, true, false),
                temperature_axis: None,
                selection: SelectionPolicy::SingleClaimOnly,
                contact_resistance_after_m2_k_w: 0.0,
            },
            EnvelopeLayerSpec {
                name: "common-brick".into(),
                thickness_m: 0.076,
                cells: 6,
                pack: brick.clone(),
                conductivity_key: k_key.clone(),
                capacity_source: LayerHeatCapacitySource::Auto,
                base_query: cfast_brick_query(),
                temperature_axis: None,
                selection: SelectionPolicy::SingleClaimOnly,
                contact_resistance_after_m2_k_w: 0.0,
            },
        ]
    };

    let wall_ord = make_wall(gyp_ord.clone(), "gypsum-ordinary-5-8");
    let wall_tx = make_wall(gyp_tx.clone(), "gypsum-type-x-5-8");

    let s_ord = solve_steady_layered_wall(
        &wall_ord,
        1.0,
        WallFaceBoundary::Convective {
            h_w_m2_k: 10.0,
            ambient_temp_k: 333.15,
        },
        WallFaceBoundary::Convective {
            h_w_m2_k: 25.0,
            ambient_temp_k: 293.15,
        },
        &cfg,
        &cx,
    )
    .expect("steady ordinary gypsum masonry");
    let s_tx = solve_steady_layered_wall(
        &wall_tx,
        1.0,
        WallFaceBoundary::Convective {
            h_w_m2_k: 10.0,
            ambient_temp_k: 333.15,
        },
        WallFaceBoundary::Convective {
            h_w_m2_k: 25.0,
            ambient_temp_k: 293.15,
        },
        &cfg,
        &cx,
    )
    .expect("steady Type-X gypsum masonry");
    assert!(s_tx.total_thermal_resistance_m2_k_w > s_ord.total_thermal_resistance_m2_k_w);
    assert!(s_tx.max_interface_flux_defect_w_m2 / s_tx.indoor_flux_w_m2 < 1.0e-11);

    // SDIRK2 transient step heating (30 min = 1800 s):
    let run_tr = |w: &[EnvelopeLayerSpec]| {
        solve_transient_layered_wall(
            w,
            1.0,
            &[293.15; 14],
            120.0,
            15,
            |_t| {
                (
                    WallFaceBoundary::Convective {
                        h_w_m2_k: 10.0,
                        ambient_temp_k: 333.15,
                    },
                    WallFaceBoundary::Convective {
                        h_w_m2_k: 25.0,
                        ambient_temp_k: 293.15,
                    },
                )
            },
            &cfg,
            &cx,
        )
        .expect("transient masonry")
    };
    let tr_ord = run_tr(&wall_ord);
    let tr_tx1 = run_tr(&wall_tx);
    let tr_tx2 = run_tr(&wall_tx);
    assert_eq!(tr_tx1.final_temperatures_k, tr_tx2.final_temperatures_k);
    assert!(tr_ord.cumulative_relative_energy_err < 1.0e-12);
    assert!(tr_tx1.cumulative_relative_energy_err < 1.0e-12);
    // Type X gypsum delays heat breakthrough to brick outer cell:
    assert!(
        tr_tx1.final_temperatures_k.last().unwrap()
            < tr_ord.final_temperatures_k.last().unwrap()
    );

    // 2. FSRI dried vs unconditioned gypsum wallboard moisture-conditioning contrast over [290, 310 K]:
    let fsri_dry = load_pack(&store, FSRI_GYP_DRY);
    let fsri_unc = load_pack(&store, FSRI_GYP_UNC);
    let solve_fsri_gyp = |pack: NormalizedPack, base_q: QueryPoint| {
        let layer = EnvelopeLayerSpec {
            name: "fsri-gyp".into(),
            thickness_m: 0.0128,
            cells: 6,
            pack,
            conductivity_key: k_key.clone(),
            capacity_source: LayerHeatCapacitySource::Auto,
            base_query: base_q,
            temperature_axis: Some(("temperature".into(), Some(abs_temp_spec()))),
            selection: SelectionPolicy::SingleClaimOnly,
            contact_resistance_after_m2_k_w: 0.0,
        };
        solve_transient_layered_wall(
            &[layer],
            1.0,
            &[290.0; 6],
            60.0,
            10,
            |_t| {
                (
                    WallFaceBoundary::Dirichlet { temperature_k: 310.0 },
                    WallFaceBoundary::Dirichlet { temperature_k: 290.0 },
                )
            },
            &cfg,
            &cx,
        )
        .expect("FSRI gypsum transient")
    };
    let tr_dry = solve_fsri_gyp(fsri_dry, fsri_dried_gypsum_query());
    let tr_unc = solve_fsri_gyp(
        fsri_unc,
        fsri_unconditioned_query("source-fsri-gypsum-wallboard", 0.012800000000000001),
    );
    assert!(tr_dry.cumulative_relative_energy_err < 1.0e-12);
    assert!(tr_unc.cumulative_relative_energy_err < 1.0e-12);
    assert!(
        (tr_dry.cumulative_stored_change_j - tr_unc.cumulative_stored_change_j).abs() > 100.0,
        "dried vs unconditioned gypsum must remain distinct"
    );

    // 3. CFAST caveat & Moreno mortar protocol refusals:
    assert!(
        gyp_tx
            .claims()
            .query_typed(
                &k_key,
                &dimless(cfast_gypsum_query(), &[("source-test-temperature-known", 1.0)]),
                SelectionPolicy::SingleClaimOnly,
            )
            .is_err()
    );
    assert!(
        brick
            .claims()
            .query_typed(
                &k_key,
                &dimless(cfast_brick_query(), &[("source-moisture-condition-known", 1.0)]),
                SelectionPolicy::SingleClaimOnly,
            )
            .is_err()
    );
    assert!(
        mortar
            .claims()
            .query_typed(
                &k_key,
                &moreno_query(0.55, 28.0, 0.0, false, false),
                SelectionPolicy::SingleClaimOnly,
            )
            .is_err(),
        "mortar must refuse wrong w/c ratio"
    );
    assert!(
        mortar
            .claims()
            .query_typed(
                &PropertyKey::new("specific-heat-capacity", SPECIFIC_HEAT_DIMS),
                &moreno_query(0.45, 28.0, 0.0, false, false),
                SelectionPolicy::SingleClaimOnly,
            )
            .is_err(),
        "mortar derived Cp must refuse missing source-derived-heat-capacity=1 opt-in"
    );

    println!(
        "b09_masonry_gypsum: R_ord={:.4} vs R_typeX={:.4} T_back_ord={:.2}K vs typeX={:.2}K FSRI_dU_dry={:.0}J vs unc={:.0}J",
        s_ord.total_thermal_resistance_m2_k_w,
        s_tx.total_thermal_resistance_m2_k_w,
        tr_ord.final_temperatures_k.last().unwrap(),
        tr_tx1.final_temperatures_k.last().unwrap(),
        tr_dry.cumulative_stored_change_j,
        tr_unc.cumulative_stored_change_j
    );
    });
}

#[test]
fn b08_concrete_nac_vs_lightweight_argex_thermal_lag_dynamic_modulus_and_refusals() {
    let store = build_reopened_store("b08-concrete", &[CONC_NAC, CONC_ARGEX]);
    let registry = LawRegistry::new();
    let k_key = semantic_thermal_conductivity_key("thermal-conductivity");
    with_cx(0xB08, |cx| {
    let cfg = EnvelopeSolveConfig::default();

    // 1. SQL discover() finds both concrete grades cleanly:
    //    - 5-axis dry state resolves (thermal-conductivity, density) as Complete;
    //    - 7-axis derived-Cp state resolves specific-heat-capacity as Complete!
    let q_dry_base = moreno_query(0.45, 28.0, 0.0, false, false);
    let q_dry = moreno_query(0.45, 28.0, 0.0, true, false);
    let disc_k_rho = store
        .discover(
            &DiscoveryRequest {
                target: DiscoveryTarget::Materials,
                properties: vec![k_key.clone(), PropertyKey::new("density", DENSITY_DIMS)],
                models: vec![],
                domain: DiscoveryDomain::LocalState(q_dry_base),
                selection: SelectionPolicy::SingleClaimOnly,
            },
            &registry,
        )
        .expect("discover concrete k & rho");
    assert_eq!(
        disc_k_rho
            .candidates
            .iter()
            .filter(|c| c.status == DiscoveryStatus::Complete)
            .count(),
        2
    );
    let disc_cp = store
        .discover(
            &DiscoveryRequest {
                target: DiscoveryTarget::Materials,
                properties: vec![PropertyKey::new("specific-heat-capacity", SPECIFIC_HEAT_DIMS)],
                models: vec![],
                domain: DiscoveryDomain::LocalState(q_dry.clone()),
                selection: SelectionPolicy::SingleClaimOnly,
            },
            &registry,
        )
        .expect("discover concrete derived Cp");
    assert_eq!(
        disc_cp
            .candidates
            .iter()
            .filter(|c| c.status == DiscoveryStatus::Complete)
            .count(),
        2
    );

    let nac = load_pack(&store, CONC_NAC);
    let argex = load_pack(&store, CONC_ARGEX);

    // 2. Steady & SDIRK2 transient comparison on identical 0.20 m structural concrete walls:
    //    normal-weight NAC (k=1.88, rho=2240, cp=816.4) vs lightweight Argex (k=1.02, rho=1660, cp=922.1).
    let make_wall = |name: &str, pack: NormalizedPack| {
        vec![EnvelopeLayerSpec {
            name: name.into(),
            thickness_m: 0.20,
            cells: 16,
            pack,
            conductivity_key: k_key.clone(),
            capacity_source: LayerHeatCapacitySource::Auto,
            base_query: q_dry.clone(),
            temperature_axis: None,
            selection: SelectionPolicy::SingleClaimOnly,
            contact_resistance_after_m2_k_w: 0.0,
        }]
    };
    let w_nac = make_wall("nac-200mm", nac.clone());
    let w_arg = make_wall("argex-200mm", argex.clone());

    let s_nac = solve_steady_layered_wall(
        &w_nac,
        1.0,
        WallFaceBoundary::Dirichlet { temperature_k: 313.15 },
        WallFaceBoundary::Dirichlet { temperature_k: 293.15 },
        &cfg,
        &cx,
    )
    .expect("NAC steady");
    let s_arg = solve_steady_layered_wall(
        &w_arg,
        1.0,
        WallFaceBoundary::Dirichlet { temperature_k: 313.15 },
        WallFaceBoundary::Dirichlet { temperature_k: 293.15 },
        &cfg,
        &cx,
    )
    .expect("Argex steady");
    let r_ratio = s_arg.total_thermal_resistance_m2_k_w / s_nac.total_thermal_resistance_m2_k_w;
    assert!((r_ratio - 1.88 / 1.02).abs() < 1.0e-12);

    // 2-hour transient step heating (24 x 300 s):
    let run_tr = |w: &[EnvelopeLayerSpec]| {
        solve_transient_layered_wall(
            w,
            1.0,
            &[293.15; 16],
            300.0,
            24,
            |_t| {
                (
                    WallFaceBoundary::Dirichlet { temperature_k: 313.15 },
                    WallFaceBoundary::Convective {
                        h_w_m2_k: 8.0,
                        ambient_temp_k: 293.15,
                    },
                )
            },
            &cfg,
            &cx,
        )
        .expect("concrete transient")
    };
    let tr_nac = run_tr(&w_nac);
    let tr_arg1 = run_tr(&w_arg);
    let tr_arg2 = run_tr(&w_arg);
    assert_eq!(tr_arg1.final_temperatures_k, tr_arg2.final_temperatures_k);
    assert!(tr_nac.cumulative_relative_energy_err < 1.0e-12);
    assert!(tr_arg1.cumulative_relative_energy_err < 1.0e-12);
    // Lower diffusivity in lightweight Argex yields slower thermal breakthrough to outdoor face:
    let t_out_nac = *tr_nac.final_temperatures_k.last().unwrap();
    let t_out_arg = *tr_arg1.final_temperatures_k.last().unwrap();
    assert!(
        t_out_arg < t_out_nac - 1.0,
        "lightweight Argex (T_out={t_out_arg:.2}K) must lag NAC (T_out={t_out_nac:.2}K)"
    );

    // 3. Wet mechanical/ultrasonic properties & vacuum porosity with verified receipts:
    let q_wet_dyn = moreno_query(0.45, 28.0, 1.0, false, true);
    let q_vac = moreno_query(0.45, 28.0, 2.0, false, false);
    let dyn_key = PropertyKey::new("dynamic-youngs-modulus", STRESS_DIMS);
    let fc_key = PropertyKey::new("compressive-strength", STRESS_DIMS);
    let vp_key = PropertyKey::new("mean-p-wave-speed", SPEED_DIMS);
    let por_key = PropertyKey::new("connected-porosity", Dims::NONE);

    let e_nac = nac
        .claims()
        .query_typed(&dyn_key, &q_wet_dyn, SelectionPolicy::SingleClaimOnly)
        .unwrap();
    let e_arg = argex
        .claims()
        .query_typed(&dyn_key, &q_wet_dyn, SelectionPolicy::SingleClaimOnly)
        .unwrap();
    let fc_nac = nac
        .claims()
        .query_typed(&fc_key, &q_wet_dyn, SelectionPolicy::SingleClaimOnly)
        .unwrap();
    let fc_arg = argex
        .claims()
        .query_typed(&fc_key, &q_wet_dyn, SelectionPolicy::SingleClaimOnly)
        .unwrap();
    let vp_nac = nac
        .claims()
        .query_typed(&vp_key, &q_wet_dyn, SelectionPolicy::SingleClaimOnly)
        .unwrap();
    let por_nac = nac
        .claims()
        .query_typed(&por_key, &q_vac, SelectionPolicy::SingleClaimOnly)
        .unwrap();
    for (p, a) in [
        (&nac, &e_nac),
        (&argex, &e_arg),
        (&nac, &fc_nac),
        (&argex, &fc_arg),
        (&nac, &vp_nac),
        (&nac, &por_nac),
    ] {
        p.claims().verify_receipt(&a.receipt).unwrap();
    }
    assert!((e_nac.evidence.value.value - 37.9e9).abs() < 1.0e6);
    assert!((e_arg.evidence.value.value - 28.7e9).abs() < 1.0e6);
    assert!(fc_nac.evidence.value.value > 3.0 * fc_arg.evidence.value.value);
    assert!((vp_nac.evidence.value.value - 4290.0).abs() < 1.0);
    assert!((por_nac.evidence.value.value - 0.146).abs() < 1.0e-6);

    // 4. Strict mix, curing, moisture-protocol, and dynamic-vs-static refusals:
    assert!(
        nac.claims()
            .query_typed(
                &k_key,
                &moreno_query(0.50, 28.0, 0.0, false, false),
                SelectionPolicy::SingleClaimOnly,
            )
            .is_err(),
        "wrong w/c ratio must refuse"
    );
    assert!(
        nac.claims()
            .query_typed(
                &k_key,
                &moreno_query(0.45, 7.0, 0.0, false, false),
                SelectionPolicy::SingleClaimOnly,
            )
            .is_err(),
        "wrong 7-day curing duration must refuse 28-day claims"
    );
    assert!(
        nac.claims()
            .query_typed(
                &k_key,
                &moreno_query(0.45, 28.0, 1.0, false, false),
                SelectionPolicy::SingleClaimOnly,
            )
            .is_err(),
        "dry thermal conductivity must refuse wet moisture protocol=1"
    );
    assert!(
        nac.claims()
            .query_typed(
                &dyn_key,
                &moreno_query(0.45, 28.0, 1.0, false, false),
                SelectionPolicy::SingleClaimOnly,
            )
            .is_err(),
        "dynamic Young's modulus must refuse missing ultrasonic opt-in"
    );
    assert!(
        nac.claims()
            .query_typed(
                &dyn_key,
                &moreno_query(0.45, 28.0, 0.0, false, true),
                SelectionPolicy::SingleClaimOnly,
            )
            .is_err(),
        "wet dynamic Young's modulus must refuse dry moisture protocol=0"
    );
    assert!(
        nac.claims()
            .query_typed(
                &PropertyKey::new("specific-heat-capacity", SPECIFIC_HEAT_DIMS),
                &dimless(q_dry, &[("source-thermal-closure-verified", 1.0)]),
                SelectionPolicy::SingleClaimOnly,
            )
            .is_err(),
        "derived Cp must refuse source-thermal-closure-verified=1"
    );

    println!(
        "b08_concrete: R_argex/R_nac={r_ratio:.3}x T_out_NAC={t_out_nac:.2}K vs Argex={t_out_arg:.2}K E_dyn_NAC={:.1}GPa vs Argex={:.1}GPa",
        e_nac.evidence.value.value * 1e-9,
        e_arg.evidence.value.value * 1e-9
    );
    });
}
