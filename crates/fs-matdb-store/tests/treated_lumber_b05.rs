//! Full-stack B05 (`frankensim-7sga6.4.5`) E2E verification executed against
//! committed `data/matdb/seed-v1/` treated & modified lumber decks plus untreated references:
//!   - `accoya-radiata-pine-datasheet-2025` (Accoya acetylated radiata pine: density, EMC 3..5%,
//!     ultra-low radial/tangential shrinkage, bending MOE 8.8 GPa, Janka side/end hardness, k = 0.12 W/mK)
//!   - `waterborne-preservative-treated-lumber-fpl-gtr282` (FPL GTR-282 retention & redrying temperature thresholds)
//!   - `douglas-fir-coast-fpl-gtr282` (untreated 12% MC Coast Douglas-fir reference)
//!   - `pine-loblolly-fpl-gtr282` (untreated 12% MC Loblolly Southern Pine reference)
//! -> `target/debug/xtask matdb-pack`
//! -> persistent FrankenSQLite `MaterialStore` (ingest -> seal -> close -> reopen -> discover -> load)
//! -> `fs_thermal::building_envelope` (steady thermal wall insulation comparison: acetylated Accoya
//!    vs untreated 12% MC lumber + missing-Cp transient refusal)
//! -> bounded 1-D Euler-Bernoulli structural beam deflection & modal frequency comparison +
//!    wet-to-oven-dry dimensional-stability shrinkage comparison (5x-7x reduction in Accoya)
//! -> strict B05 anti-fabrication guardrails: `waterborne-preservative-treated-lumber-fpl-gtr282`
//!    MUST refuse bulk stiffness/density/conductivity queries (process thresholds never synthesize
//!    a constitutive law or generic preservative knockdown factor!).

#![deny(unsafe_code)]

use std::f64::consts::PI;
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
use fs_qty::{Dims, Pressure, QuantitySpec};
use fs_thermal::building_envelope::{
    BuildingEnvelopeError, DENSITY_DIMS, EnvelopeLayerSpec, EnvelopeSolveConfig,
    LayerHeatCapacitySource, THERMAL_CONDUCTIVITY_DIMS, WallFaceBoundary,
    semantic_absolute_temperature_spec as abs_temp_spec, semantic_thermal_conductivity_key,
    solve_steady_layered_wall, solve_transient_layered_wall,
};

const ACCOYA: &str = "accoya-radiata-pine-datasheet-2025";
const WATERBORNE_THRESH: &str = "waterborne-preservative-treated-lumber-fpl-gtr282";
const DF_UNTREATED: &str = "douglas-fir-coast-fpl-gtr282";
const PINE_UNTREATED: &str = "pine-loblolly-fpl-gtr282";

const FORCE_DIMS: Dims = Dims([1, 1, -2, 0, 0, 0]);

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
        "frankensim-b05-treated-lumber-{tag}-{}-{stamp_ns}-{seq}",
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
    let verified =
        NormalizedPack::from_bytes_verified(decoded.content_hash(), &bytes).expect("verify pack");
    assert_eq!(verified.to_bytes(), bytes);
    assert_eq!(verified.pack_id(), slug);
    verified
}

fn build_reopened_b05_store(tag: &str) -> MaterialStore {
    let dir = scratch_dir(tag);
    let db = dir.join("b05-treated-lumber.db");
    let db_str = db.to_string_lossy().into_owned();
    let slugs = [ACCOYA, WATERBORNE_THRESH, DF_UNTREATED, PINE_UNTREATED];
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
                    process: "b05-treated-lumber".into(),
                    revision: 0,
                },
                raw,
            )
            .expect("wrap card");
            hashes.push((slug, card.content_hash()));
            catalog.push(CatalogPack::MaterialCard(card));
        }
        store.ingest_bundle(&catalog).expect("ingest B05 bundle");
        let _seal = store.seal_corpus().expect("seal corpus");
        hashes
    };

    let reopened = MaterialStore::open(&db_str).expect("reopen store");
    reopened.require_sealed().expect("store sealed");
    for (slug, hash) in expected {
        reopened.verify_index(slug).expect("verify index");
        let loaded = reopened.load_catalog_pack(slug).expect("load pack");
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

fn dimless(mut p: QueryPoint, pairs: &[(&str, f64)]) -> QueryPoint {
    for &(name, val) in pairs {
        p = p
            .with_quantity(name, QuantitySpec::dimensional(Dims::NONE), val)
            .expect("dimless");
    }
    p
}

fn query_verified(pack: &NormalizedPack, key: &PropertyKey, point: &QueryPoint) -> f64 {
    let ans = pack
        .claims()
        .query_typed(key, point, SelectionPolicy::SingleClaimOnly)
        .unwrap_or_else(|e| panic!("query {:?} on {} failed: {e}", key, pack.pack_id()));
    pack.claims()
        .verify_receipt(&ans.receipt)
        .expect("verify receipt");
    ans.evidence.value.value
}

fn accoya_common(strength_known: f64) -> QueryPoint {
    dimless(
        QueryPoint::new(),
        &[
            ("source-grade-accoya-radiata-pine-datasheet-2025", 1.0),
            ("source-strength-grade-known", strength_known),
            ("source-gas-pressure-known", 0.0),
            ("source-specimens-matched", 0.0),
        ],
    )
}

fn accoya_conditioned(temp_k: f64, rh: f64) -> QueryPoint {
    dimless(accoya_common(0.0), &[("conditioning-relative-humidity", rh)])
        .with_quantity("temperature", abs_temp_spec(), temp_k)
        .unwrap()
}

fn waterborne_query() -> QueryPoint {
    dimless(
        QueryPoint::new(),
        &[
            ("source-species-known", 0.0),
            ("preservative-chemical-known", 0.0),
            ("source-grade-known", 0.0),
            ("source-moisture-condition-known", 0.0),
            ("source-treatment-schedule-known", 0.0),
        ],
    )
}

#[test]
fn b05_store_reopen_accoya_treated_vs_untreated_dimensional_stability_bending_and_thermal() {
    let store = build_reopened_b05_store("accoya-vs-untreated");
    let registry = LawRegistry::new();

    // 1. SQL discover() uniquely resolves Accoya conditioned density/EMC and strictly excludes
    //    waterborne threshold metadata from structural/thermal discovery!
    let disc_accoya = store
        .discover(
            &DiscoveryRequest {
                target: DiscoveryTarget::Materials,
                properties: vec![
                    PropertyKey::new("density", DENSITY_DIMS),
                    PropertyKey::new("equilibrium-moisture-content-low", Dims::NONE),
                    PropertyKey::new("equilibrium-moisture-content-high", Dims::NONE),
                ],
                models: vec![],
                domain: DiscoveryDomain::LocalState(accoya_conditioned(293.15, 0.65)),
                selection: SelectionPolicy::SingleClaimOnly,
            },
            &registry,
        )
        .expect("discover Accoya");
    let complete_acc: Vec<&str> = disc_accoya
        .candidates
        .iter()
        .filter(|c| c.status == DiscoveryStatus::Complete)
        .map(|c| c.pack.pack_id.as_str())
        .collect();
    assert_eq!(complete_acc, vec![ACCOYA]);

    let p_acc = load_pack(&store, ACCOYA);
    let p_wb = load_pack(&store, WATERBORNE_THRESH);
    let p_df = load_pack(&store, DF_UNTREATED);
    let p_pine = load_pack(&store, PINE_UNTREATED);

    // 2. Dimensional stability & moisture contrast: Accoya (acetylated) vs untreated DF & Pine!
    let q_acc_cond = accoya_conditioned(293.15, 0.65);
    let rho_acc = query_verified(&p_acc, &PropertyKey::new("density", DENSITY_DIMS), &q_acc_cond);
    let emc_lo = query_verified(&p_acc, &PropertyKey::new("equilibrium-moisture-content-low", Dims::NONE), &q_acc_cond);
    let emc_hi = query_verified(&p_acc, &PropertyKey::new("equilibrium-moisture-content-high", Dims::NONE), &q_acc_cond);
    assert!((rho_acc - 515.0).abs() < 1e-9);
    assert!((emc_lo - 0.03).abs() < 1e-9 && (emc_hi - 0.05).abs() < 1e-9);

    let shr_key = PropertyKey::new("linear-shrinkage", Dims::NONE);
    let acc_rad_od = query_verified(
        &p_acc,
        &shr_key,
        &dimless(
            accoya_common(0.0),
            &[
                ("source-temperature-known", 0.0),
                ("radial-direction", 1.0),
                ("initial-state-wet", 1.0),
                ("final-state-oven-dry", 1.0),
            ],
        ),
    );
    let acc_tan_od = query_verified(
        &p_acc,
        &shr_key,
        &dimless(
            accoya_common(0.0),
            &[
                ("source-temperature-known", 0.0),
                ("radial-direction", 0.0),
                ("initial-state-wet", 1.0),
                ("final-state-oven-dry", 1.0),
            ],
        ),
    );
    let df_rad_od = query_verified(
        &p_df,
        &PropertyKey::new("radial_shrinkage_green_to_ovendry", Dims::NONE),
        &dimless(
            QueryPoint::new(),
            &[
                ("moisture_content", 0.12),
                ("clear_specimen", 1.0),
                ("engineering_reference_model", 1.0),
                ("source_test_temperature_known", 0.0),
            ],
        ),
    );
    let df_tan_od = query_verified(
        &p_df,
        &PropertyKey::new("tangential_shrinkage_green_to_ovendry", Dims::NONE),
        &dimless(
            QueryPoint::new(),
            &[
                ("moisture_content", 0.12),
                ("clear_specimen", 1.0),
                ("engineering_reference_model", 1.0),
                ("source_test_temperature_known", 0.0),
            ],
        ),
    );
    // Acetylation slashes wet-to-ovendry shrinkage by > 6.8x radially and > 5.0x tangentially!
    assert!(df_rad_od / acc_rad_od > 6.8);
    assert!(df_tan_od / acc_tan_od > 5.0);

    // 3. Bounded 1-D Euler-Bernoulli joist bending (L = 2.4 m, 38 mm x 140 mm, P = 1500 N):
    let q_acc_moe = dimless(
        accoya_common(0.0),
        &[
            ("source-temperature-known", 0.0),
            ("source-moisture-condition-known", 0.0),
            ("source-measurement-direction-known", 0.0),
            ("source-test-rate-known", 0.0),
        ],
    );
    let e_acc = query_verified(&p_acc, &PropertyKey::new("bending-moe", Pressure::DIMS), &q_acc_moe);
    let e_df = query_verified(
        &p_df,
        &PropertyKey::new("modulus_of_elasticity_bending", Pressure::DIMS),
        &dimless(QueryPoint::new(), &[("moisture_content", 0.12)]),
    );
    let rho_df = query_verified(
        &p_df,
        &PropertyKey::new("density", DENSITY_DIMS),
        &dimless(QueryPoint::new(), &[("moisture_content", 0.12)]),
    );
    let q_pine_12 = dimless(
        QueryPoint::new(),
        &[
            ("moisture-content", 0.12),
            ("clear-specimen", 1.0),
            ("source-test-temperature-known", 0.0),
        ],
    );
    let e_pine = query_verified(&p_pine, &PropertyKey::new("modulus_of_elasticity_bending", Pressure::DIMS), &q_pine_12);
    let rho_pine = query_verified(&p_pine, &PropertyKey::new("density", DENSITY_DIMS), &q_pine_12);

    let (span_m, b_m, h_m, load_n) = (2.4, 0.038, 0.140, 1500.0);
    let i_m4 = b_m * h_m * h_m * h_m / 12.0;
    let a_m2 = b_m * h_m;
    let beam_metrics = |e_pa: f64, rho: f64| {
        let delta = load_n * span_m * span_m * span_m / (48.0 * e_pa * i_m4);
        let f1 = (PI / (2.0 * span_m * span_m)) * (e_pa * i_m4 / (rho * a_m2)).sqrt();
        // Exact Clapeyron strain-energy balance: U = 0.5 * P * delta
        let u_int = 0.5 * (48.0 * e_pa * i_m4 / (span_m * span_m * span_m)) * delta * delta;
        assert!((u_int - 0.5 * load_n * delta).abs() / u_int < 1e-14);
        (delta, f1)
    };
    let (w_acc, f_acc) = beam_metrics(e_acc, rho_acc);
    let (w_df, f_df) = beam_metrics(e_df, rho_df);
    let (w_pine, f_pine) = beam_metrics(e_pine, rho_pine);
    assert!(w_acc > 1.5 * w_df && w_acc > 1.35 * w_pine);
    assert!(f_df > f_pine && f_pine > f_acc);

    // Janka hardness directionality on Accoya (end-grain 6600 N > side-grain 4100 N):
    let q_janka_base = dimless(
        accoya_common(0.0),
        &[
            ("source-temperature-known", 0.0),
            ("source-moisture-condition-known", 0.0),
            ("source-test-rate-known", 0.0),
        ],
    );
    let j_side = query_verified(
        &p_acc,
        &PropertyKey::new("janka-hardness-force", FORCE_DIMS),
        &dimless(q_janka_base.clone(), &[("load-on-end-grain", 0.0)]),
    );
    let j_end = query_verified(
        &p_acc,
        &PropertyKey::new("janka-hardness-force", FORCE_DIMS),
        &dimless(q_janka_base, &[("load-on-end-grain", 1.0)]),
    );
    assert!((j_side - 4100.0).abs() < 1e-9 && (j_end - 6600.0).abs() < 1e-9);

    // 4. Steady thermal insulation comparison via `fs_thermal::building_envelope`:
    //    Accoya (k=0.12) insulates better than 12% MC untreated Douglas-fir (0.135) & Pine (0.143)!
    let gate = CancelGate::new_clock_free();
    let pool = ArenaPool::new(ArenaConfig::default());
    let (r_acc, r_df, r_pine) = pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 0xB05,
                kernel_id: 0xB05,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        let cfg = EnvelopeSolveConfig::default();
        let q_acc_k = dimless(
            accoya_common(0.0),
            &[
                ("source-temperature-known", 0.0),
                ("source-moisture-condition-known", 0.0),
                ("source-measurement-direction-known", 0.0),
            ],
        );
        let acc_layers = vec![EnvelopeLayerSpec {
            name: "accoya-siding".into(),
            thickness_m: 0.038,
            cells: 6,
            pack: p_acc.clone(),
            conductivity_key: semantic_thermal_conductivity_key("apparent-thermal-conductivity"),
            capacity_source: LayerHeatCapacitySource::Auto,
            base_query: q_acc_k,
            temperature_axis: None,
            selection: SelectionPolicy::SingleClaimOnly,
            contact_resistance_after_m2_k_w: 0.0,
        }];
        let s_acc = solve_steady_layered_wall(
            &acc_layers,
            1.0,
            WallFaceBoundary::Dirichlet { temperature_k: 300.0 },
            WallFaceBoundary::Dirichlet { temperature_k: 280.0 },
            &cfg,
            &cx,
        )
        .expect("steady Accoya wall");
        // Missing Cp on Accoya MUST refuse transient solve:
        let err_tr = solve_transient_layered_wall(
            &acc_layers,
            1.0,
            &[290.0; 6],
            10.0,
            4,
            |_t| {
                (
                    WallFaceBoundary::Dirichlet { temperature_k: 300.0 },
                    WallFaceBoundary::Dirichlet { temperature_k: 280.0 },
                )
            },
            &cfg,
            &cx,
        )
        .expect_err("Accoya lacks Cp -> must refuse transient");
        assert!(matches!(err_tr, BuildingEnvelopeError::MissingHeatCapacityForTransient { .. }));

        let s_df = solve_steady_layered_wall(
            &[EnvelopeLayerSpec {
                name: "df-12pct".into(),
                thickness_m: 0.038,
                cells: 6,
                pack: p_df.clone(),
                conductivity_key: PropertyKey::new("thermal_conductivity_transverse", THERMAL_CONDUCTIVITY_DIMS),
                capacity_source: LayerHeatCapacitySource::SteadyOnly,
                base_query: dimless(
                    QueryPoint::new(),
                    &[
                        ("moisture_content", 0.12),
                        ("engineering_reference_model", 1.0),
                    ],
                )
                .with("source_pressure_known", 0.0)
                .unwrap()
                .with_quantity("temperature", abs_temp_spec(), 297.15)
                .unwrap(),
                temperature_axis: None,
                selection: SelectionPolicy::SingleClaimOnly,
                contact_resistance_after_m2_k_w: 0.0,
            }],
            1.0,
            WallFaceBoundary::Dirichlet { temperature_k: 300.0 },
            WallFaceBoundary::Dirichlet { temperature_k: 280.0 },
            &cfg,
            &cx,
        )
        .expect("steady DF wall");
        let s_pine = solve_steady_layered_wall(
            &[EnvelopeLayerSpec {
                name: "pine-12pct".into(),
                thickness_m: 0.038,
                cells: 6,
                pack: p_pine.clone(),
                conductivity_key: semantic_thermal_conductivity_key("thermal-conductivity-transverse"),
                capacity_source: LayerHeatCapacitySource::SteadyOnly,
                base_query: dimless(
                    QueryPoint::new(),
                    &[
                        ("moisture-content", 0.12),
                        ("clear-specimen", 1.0),
                        ("engineering-reference-model", 1.0),
                        ("source-pressure-known", 0.0),
                    ],
                )
                .with_quantity("temperature", abs_temp_spec(), 297.15)
                .unwrap(),
                temperature_axis: None,
                selection: SelectionPolicy::SingleClaimOnly,
                contact_resistance_after_m2_k_w: 0.0,
            }],
            1.0,
            WallFaceBoundary::Dirichlet { temperature_k: 300.0 },
            WallFaceBoundary::Dirichlet { temperature_k: 280.0 },
            &cfg,
            &cx,
        )
        .expect("steady Pine wall");
        assert!(s_acc.total_thermal_resistance_m2_k_w > s_df.total_thermal_resistance_m2_k_w);
        assert!(s_df.total_thermal_resistance_m2_k_w > s_pine.total_thermal_resistance_m2_k_w);
        (
            s_acc.total_thermal_resistance_m2_k_w,
            s_df.total_thermal_resistance_m2_k_w,
            s_pine.total_thermal_resistance_m2_k_w,
        )
    });

    // 5. Waterborne preservative-treated lumber threshold pack:
    //    Verify retention & redrying limits (74 C / 75 C) AND prove it NEVER fabricates bulk
    //    stiffness, density, or conductivity!
    let q_wb = waterborne_query();
    let ret_lo = query_verified(&p_wb, &PropertyKey::new("waterborne-retention-low-threshold", DENSITY_DIMS), &q_wb);
    let ret_hi = query_verified(&p_wb, &PropertyKey::new("waterborne-retention-high-reference", DENSITY_DIMS), &q_wb);
    let t_std = query_verified(
        &p_wb,
        &PropertyKey::with_quantity("post-treatment-redrying-standard-temperature-limit", abs_temp_spec()),
        &q_wb,
    );
    let t_thr = query_verified(
        &p_wb,
        &PropertyKey::with_quantity("post-treatment-redrying-temperature-threshold", abs_temp_spec()),
        &q_wb,
    );
    assert!((ret_lo - 16.0).abs() < 1e-9 && (ret_hi - 40.0).abs() < 1e-9);
    assert!((t_std - 347.15).abs() < 1e-9 && (t_thr - 348.15).abs() < 1e-9);

    for missing_key in [
        PropertyKey::new("bending-moe", Pressure::DIMS),
        PropertyKey::new("young-modulus", Pressure::DIMS),
        PropertyKey::new("density", DENSITY_DIMS),
        semantic_thermal_conductivity_key("thermal-conductivity"),
    ] {
        assert!(
            p_wb.claims()
                .query_typed(&missing_key, &q_wb, SelectionPolicy::SingleClaimOnly)
                .is_err(),
            "waterborne process-threshold pack must refuse bulk property {missing_key:?}"
        );
    }
    // Condition mismatch refusals on Accoya (wrong RH=0.50, or claiming strength-grade known):
    assert!(
        p_acc
            .claims()
            .query_typed(
                &PropertyKey::new("density", DENSITY_DIMS),
                &accoya_conditioned(293.15, 0.50),
                SelectionPolicy::SingleClaimOnly,
            )
            .is_err()
    );
    assert!(
        p_acc
            .claims()
            .query_typed(
                &PropertyKey::new("density", DENSITY_DIMS),
                &dimless(accoya_common(1.0), &[("conditioning-relative-humidity", 0.65)])
                    .with_quantity("temperature", abs_temp_spec(), 293.15)
                    .unwrap(),
                SelectionPolicy::SingleClaimOnly,
            )
            .is_err()
    );

    println!(
        "b05_treated: shrink_red(R/T)={:.1}x/{:.1}x joist_w(Acc/DF/Pine)={:.2}/{:.2}/{:.2}mm R_wall={r_acc:.4}/{r_df:.4}/{r_pine:.4} wb_redry={t_std:.2}/{t_thr:.2}K",
        df_rad_od / acc_rad_od,
        df_tan_od / acc_tan_od,
        w_acc * 1e3,
        w_df * 1e3,
        w_pine * 1e3
    );
}
