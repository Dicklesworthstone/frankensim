//! Full-stack B03 (`frankensim-7sga6.4.3`) E2E verification executed against
//! committed `data/matdb/seed-v1/` Douglas-fir & Southern Pine lumber decks:
//!   - `douglas-fir-coast-fpl-gtr282` (FPL GTR-282 Coast Douglas-fir 12% MC 9-constant elasticity, shrinkage, Cp, k_T)
//!   - `douglas-fir-12-percent-water-fpl-gtr282` (FPL GTR-282 eq. 4-17 transverse k(T), 0..50 C at 12% MC)
//!   - `pine-loblolly-fpl-gtr282` (FPL GTR-282 Loblolly Southern Pine 12% MC 9-constant elasticity, strengths, shrinkage, Cp, k_T)
//!   - `pine-loblolly-southern-12-percent-water-fpl-gtr282` (FPL GTR-282 eq. 4-17 transverse k(T), 0..50 C at 12% MC)
//! -> `target/debug/xtask matdb-pack`
//! -> persistent FrankenSQLite `MaterialStore` (ingest -> seal -> close -> reopen -> discover -> load)
//! -> `fs_material::state_point::resolve_orthotropic_elastic_state_point_from_reference_ratios`
//! -> `fs_plate::directional_panel::lumber_plate_section_from_resolved_state` + `fs_plate` DKT FEM
//!    (quarter-sawn LR vs flat-sawn LT, square 90-deg symmetry, rectangular 0 vs 90 deg grain-rotation
//!    stiffening verified against Navier analytical oracle)
//! -> `fs_thermal::building_envelope` (Kirchhoff nonlinear steady conduction 0..50 C, missing-Cp
//!    transient refusal on conductivity-only cards, moisture/temperature/clear-vs-graded refusals).

#![deny(unsafe_code)]

use std::f64::consts::{FRAC_PI_2, PI};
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
use fs_material::state_point::{
    MaterialPropertySelection, OrthotropicRequirementSet, PoissonReciprocityRule,
    ReferenceRatioOrthotropicStatePoint,
    resolve_orthotropic_elastic_state_point_from_reference_ratios,
};
use fs_plate::directional_panel::{
    LumberPlatePlane, lumber_plate_section_from_resolved_state, navier_ss_orthotropic_mode_hz,
    navier_ss_orthotropic_sinusoidal_deflection_m,
};
use fs_plate::{AssemblyOptions, EdgeSupport, PlateMesh, PlateSection, SliceOptions, assemble, modes};
use fs_qty::{Dims, Pressure, QuantitySpec};
use fs_thermal::building_envelope::{
    BuildingEnvelopeError, DENSITY_DIMS, EnvelopeLayerSpec, EnvelopeSolveConfig,
    LayerHeatCapacitySource, SPECIFIC_HEAT_DIMS, THERMAL_CONDUCTIVITY_DIMS, WallFaceBoundary,
    semantic_absolute_temperature_spec as abs_temp_spec, semantic_thermal_conductivity_key,
    solve_steady_layered_wall, solve_transient_layered_wall,
};

const DF_COAST: &str = "douglas-fir-coast-fpl-gtr282";
const DF_12PCT_K: &str = "douglas-fir-12-percent-water-fpl-gtr282";
const PINE_LOB: &str = "pine-loblolly-fpl-gtr282";
const PINE_12PCT_K: &str = "pine-loblolly-southern-12-percent-water-fpl-gtr282";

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
        "frankensim-b03-lumber-{tag}-{}-{stamp_ns}-{seq}",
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

fn build_reopened_b03_store(tag: &str) -> MaterialStore {
    let dir = scratch_dir(tag);
    let db = dir.join("b03-lumber.db");
    let db_str = db.to_string_lossy().into_owned();
    let slugs = [DF_COAST, DF_12PCT_K, PINE_LOB, PINE_12PCT_K];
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
                    process: "b03-lumber".into(),
                    revision: 0,
                },
                raw,
            )
            .expect("wrap card");
            hashes.push((slug, card.content_hash()));
            catalog.push(CatalogPack::MaterialCard(card));
        }
        store.ingest_bundle(&catalog).expect("ingest B03 bundle");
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

fn load_card(store: &MaterialStore, pack_id: &str) -> NormalizedMaterialCardPack {
    match store.load_catalog_pack(pack_id).expect("load card") {
        CatalogPack::MaterialCard(card) => card,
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

fn solve_dkt_f11(sec: &PlateSection, a_m: f64, b_m: f64, nx: usize, ny: usize) -> (f64, f64) {
    let nav = navier_ss_orthotropic_mode_hz(sec, a_m, b_m, 1, 1).expect("navier f11");
    let mesh = PlateMesh::rectangle(a_m, b_m, nx, ny);
    let boundary = PlateMesh::rectangle_boundary(nx, ny);
    let opts = AssemblyOptions {
        pretension: 0.0,
        support: EdgeSupport::SimplySupported,
    };
    let sys = assemble(&mesh, sec, &boundary, &[], &opts).expect("assemble plate");
    let w = 2.0 * PI * nav;
    let fem = modes(&sys, (0.5 * w * w, 1.5 * w * w), &SliceOptions::default())
        .expect("plate modes")
        .modes[0]
        .lambda
        .sqrt()
        / (2.0 * PI);
    (fem, nav)
}

#[test]
fn b03_store_reopen_douglas_fir_and_loblolly_pine_orthotropic_dkt_fem_and_shrinkage() {
    let store = build_reopened_b03_store("orthotropic-dkt");
    let registry = LawRegistry::new();

    // 1. SQL discover() finds both 12% MC thermal-conductivity decks at 298.15 K.
    let disc_k = store
        .discover(
            &DiscoveryRequest {
                target: DiscoveryTarget::Materials,
                properties: vec![semantic_thermal_conductivity_key("thermal-conductivity")],
                models: vec![],
                domain: DiscoveryDomain::LocalState(
                    QueryPoint::new()
                        .with_quantity("temperature", abs_temp_spec(), 298.15)
                        .unwrap(),
                ),
                selection: SelectionPolicy::SingleClaimOnly,
            },
            &registry,
        )
        .expect("discover B03 12% MC wood conductivity");
    let mut k_ids: Vec<&str> = disc_k
        .candidates
        .iter()
        .filter(|c| c.status == DiscoveryStatus::Complete)
        .map(|c| c.pack.pack_id.as_str())
        .collect();
    k_ids.sort_unstable();
    assert_eq!(k_ids, vec![DF_12PCT_K, PINE_12PCT_K]);

    // 2. Resolve full 3-D orthotropic clear-wood elasticity for Coast Douglas-fir and Loblolly
    //    Southern Pine at 12% MC -> bind into 2-D PlateSection on LR & LT planes -> DKT FEM!
    let df_card = load_card(&store, DF_COAST);
    let pine_card = load_card(&store, PINE_LOB);

    let q_df_el = dimless(QueryPoint::new(), &[("moisture_content", 0.12)]);
    let q_pine_el = dimless(
        QueryPoint::new(),
        &[
            ("moisture-content", 0.12),
            ("clear-specimen", 1.0),
            ("source-test-temperature-known", 0.0),
        ],
    );

    let ReferenceRatioOrthotropicStatePoint::Full3d(df_state) =
        resolve_orthotropic_elastic_state_point_from_reference_ratios(
            df_card.card(),
            &q_df_el,
            MaterialPropertySelection::SingleClaimOnly,
            0.01,
            OrthotropicRequirementSet::Full3d,
            PoissonReciprocityRule::MajorRatios,
        )
        .expect("resolve Douglas-fir Full3d orthotropic state")
    else {
        panic!("expected Full3d for Douglas-fir");
    };
    let ReferenceRatioOrthotropicStatePoint::Full3d(pine_state) =
        resolve_orthotropic_elastic_state_point_from_reference_ratios(
            pine_card.card(),
            &q_pine_el,
            MaterialPropertySelection::SingleClaimOnly,
            0.01,
            OrthotropicRequirementSet::Full3d,
            PoissonReciprocityRule::MajorRatios,
        )
        .expect("resolve Loblolly Pine Full3d orthotropic state")
    else {
        panic!("expected Full3d for Loblolly Pine");
    };

    // Exact 90-degree square invariance + rectangular 0-deg vs 90-deg DKT FEM grain rotation
    // across flat-sawn (LT) and quarter-sawn (LR) planes:
    let (a, b, h) = (0.60, 0.30, 0.018);
    let df_lt_0 = lumber_plate_section_from_resolved_state(
        &df_state,
        LumberPlatePlane::LongitudinalTangential,
        h,
        0.0,
    )
    .unwrap();
    let df_lt_90 = lumber_plate_section_from_resolved_state(
        &df_state,
        LumberPlatePlane::LongitudinalTangential,
        h,
        FRAC_PI_2,
    )
    .unwrap();
    let df_lr_0 = lumber_plate_section_from_resolved_state(
        &df_state,
        LumberPlatePlane::LongitudinalRadial,
        h,
        0.0,
    )
    .unwrap();

    let pine_lt_0 = lumber_plate_section_from_resolved_state(
        &pine_state,
        LumberPlatePlane::LongitudinalTangential,
        h,
        0.0,
    )
    .unwrap();
    let pine_lt_90 = lumber_plate_section_from_resolved_state(
        &pine_state,
        LumberPlatePlane::LongitudinalTangential,
        h,
        FRAC_PI_2,
    )
    .unwrap();

    // Square invariance:
    let df_sq_0 = navier_ss_orthotropic_mode_hz(&df_lt_0, 0.40, 0.40, 1, 1).unwrap();
    let df_sq_90 = navier_ss_orthotropic_mode_hz(&df_lt_90, 0.40, 0.40, 1, 1).unwrap();
    assert!((df_sq_0 - df_sq_90).abs() / df_sq_0 < 1e-13);

    // Rectangular 0.60 m x 0.30 m DKT FEM modal & deflection verification:
    let (f_df_0, nav_df_0) = solve_dkt_f11(&df_lt_0, a, b, 12, 8);
    let (f_df_90, nav_df_90) = solve_dkt_f11(&df_lt_90, a, b, 12, 8);
    let (f_df_lr0, nav_df_lr0) = solve_dkt_f11(&df_lr_0, a, b, 12, 8);
    let (f_pi_0, nav_pi_0) = solve_dkt_f11(&pine_lt_0, a, b, 12, 8);
    let (f_pi_90, nav_pi_90) = solve_dkt_f11(&pine_lt_90, a, b, 12, 8);
    for (fem, nav) in [
        (f_df_0, nav_df_0),
        (f_df_90, nav_df_90),
        (f_df_lr0, nav_df_lr0),
        (f_pi_0, nav_pi_0),
        (f_pi_90, nav_pi_90),
    ] {
        assert!((fem - nav).abs() / nav < 0.03, "DKT {fem:.2} vs Navier {nav:.2}");
    }
    // Rotating grain from long span (0 deg) to short span (90 deg) strongly stiffens both species,
    // and Douglas-fir has higher anisotropy ratio (E_T/E_L = 0.050 vs Loblolly 0.078):
    assert!(f_df_90 / f_df_0 > 2.20);
    assert!(f_pi_90 / f_pi_0 > 1.85);
    assert!(f_df_90 / f_df_0 > f_pi_90 / f_pi_0);
    // Quarter-sawn LR plane (E_R/E_L = 0.068) is stiffer across short span than flat-sawn LT (0.050):
    assert!(f_df_lr0 > f_df_0);
    let w_df_0 = navier_ss_orthotropic_sinusoidal_deflection_m(&df_lt_0, a, b, 1000.0).unwrap();
    let w_df_90 = navier_ss_orthotropic_sinusoidal_deflection_m(&df_lt_90, a, b, 1000.0).unwrap();
    assert!(w_df_0 > 4.5 * w_df_90);

    // 3. Green-to-ovendry shrinkage anisotropy (tangential > radial) & Loblolly clear-wood strengths:
    let q_df_shr = dimless(
        QueryPoint::new(),
        &[
            ("moisture_content", 0.12),
            ("clear_specimen", 1.0),
            ("engineering_reference_model", 1.0),
            ("source_test_temperature_known", 0.0),
        ],
    );
    let df_sr = query_verified(df_card.claims_pack(), &PropertyKey::new("radial_shrinkage_green_to_ovendry", Dims::NONE), &q_df_shr);
    let df_st = query_verified(df_card.claims_pack(), &PropertyKey::new("tangential_shrinkage_green_to_ovendry", Dims::NONE), &q_df_shr);
    let df_fsp = query_verified(df_card.claims_pack(), &PropertyKey::new("fiber_saturation_moisture_content", Dims::NONE), &q_df_shr);
    assert!((df_sr - 0.048).abs() < 1e-9 && (df_st - 0.076).abs() < 1e-9 && (df_fsp - 0.30).abs() < 1e-9);
    assert!(df_st > 1.5 * df_sr);

    let q_pine_shr = dimless(
        q_pine_el.clone(),
        &[("engineering-reference-model", 1.0)],
    );
    let pi_sr = query_verified(pine_card.claims_pack(), &PropertyKey::new("radial_shrinkage_green_to_ovendry", Dims::NONE), &q_pine_shr);
    let pi_st = query_verified(pine_card.claims_pack(), &PropertyKey::new("tangential_shrinkage_green_to_ovendry", Dims::NONE), &q_pine_shr);
    assert!((pi_sr - 0.048).abs() < 1e-9 && (pi_st - 0.074).abs() < 1e-9);
    let mor_pine = query_verified(pine_card.claims_pack(), &PropertyKey::new("bending_mor", Pressure::DIMS), &q_pine_el);
    let comp_par = query_verified(pine_card.claims_pack(), &PropertyKey::new("compression_parallel_maximum", Pressure::DIMS), &q_pine_el);
    let shear_par = query_verified(pine_card.claims_pack(), &PropertyKey::new("shear_parallel_maximum", Pressure::DIMS), &q_pine_el);
    assert!((mor_pine * 1e-6 - 88.0).abs() < 1e-6 && comp_par > 5.0 * shear_par);

    println!(
        "b03_lumber_dkt: DF_f11(LT0/LR0/LT90)={f_df_0:.1}/{f_df_lr0:.1}/{f_df_90:.1}Hz ({:.2}x) Pine_f11(LT0/LT90)={f_pi_0:.1}/{f_pi_90:.1}Hz ({:.2}x)",
        f_df_90 / f_df_0,
        f_pi_90 / f_pi_0
    );
}

#[test]
fn b03_lumber_thermal_kirchhoff_conduction_and_moisture_grade_refusals() {
    let store = build_reopened_b03_store("thermal-refusals");
    let df_card = load_card(&store, DF_COAST);
    let pine_card = load_card(&store, PINE_LOB);
    let df_k_pack = load_card(&store, DF_12PCT_K).claims_pack().clone();
    let pine_k_pack = load_card(&store, PINE_12PCT_K).claims_pack().clone();

    let k_sem = semantic_thermal_conductivity_key("thermal-conductivity");
    let gate = CancelGate::new_clock_free();
    let pool = ArenaPool::new(ArenaConfig::default());

    pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 0xB03,
                kernel_id: 0xB03,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        let cfg = EnvelopeSolveConfig::default();

        // 1. Nonlinear steady conduction across 275 K -> 320 K (38 mm nominal 2x lumber thickness)
        //    on both 12% MC Douglas-fir and Loblolly Southern Pine cards:
        let solve_lumber = |pack: &NormalizedPack| {
            let layers = vec![EnvelopeLayerSpec {
                name: pack.pack_id().into(),
                thickness_m: 0.038,
                cells: 16,
                pack: pack.clone(),
                conductivity_key: k_sem.clone(),
                capacity_source: LayerHeatCapacitySource::Auto,
                base_query: QueryPoint::new(),
                temperature_axis: Some(("temperature".into(), Some(abs_temp_spec()))),
                selection: SelectionPolicy::SingleClaimOnly,
                contact_resistance_after_m2_k_w: 0.0,
            }];
            let s1 = solve_steady_layered_wall(
                &layers,
                1.0,
                WallFaceBoundary::Dirichlet { temperature_k: 320.0 },
                WallFaceBoundary::Dirichlet { temperature_k: 275.0 },
                &cfg,
                &cx,
            )
            .expect("steady 12% MC lumber slab");
            let s2 = solve_steady_layered_wall(
                &layers,
                1.0,
                WallFaceBoundary::Dirichlet { temperature_k: 320.0 },
                WallFaceBoundary::Dirichlet { temperature_k: 275.0 },
                &cfg,
                &cx,
            )
            .expect("replay steady lumber slab");
            assert_eq!(s1.cell_temperatures_k, s2.cell_temperatures_k);
            // Linear k(T) -> exact Kirchhoff flux = k(T_mid) * dT / L:
            let k_mid = query_verified(
                pack,
                &k_sem,
                &QueryPoint::new()
                    .with_quantity("temperature", abs_temp_spec(), 297.5)
                    .unwrap(),
            );
            let q_exact = k_mid * 45.0 / 0.038;
            let err = (s1.indoor_flux_w_m2 - q_exact).abs() / q_exact;
            assert!(err < 1e-4, "{} Kirchhoff err {err:.3e}", pack.pack_id());

            // Conductivity-only card MUST refuse transient solve with MissingHeatCapacityForTransient:
            let tr_err = solve_transient_layered_wall(
                &layers,
                1.0,
                &[295.0; 16],
                10.0,
                4,
                |_t| {
                    (
                        WallFaceBoundary::Dirichlet { temperature_k: 315.0 },
                        WallFaceBoundary::Dirichlet { temperature_k: 295.0 },
                    )
                },
                &cfg,
                &cx,
            )
            .expect_err("conductivity-only 12% MC card must refuse transient solve");
            assert!(matches!(
                tr_err,
                BuildingEnvelopeError::MissingHeatCapacityForTransient { .. }
            ));

            // Out-of-domain temperature (> 50 C = 323.15 K) must refuse:
            assert!(solve_steady_layered_wall(
                &layers,
                1.0,
                WallFaceBoundary::Dirichlet { temperature_k: 335.0 },
                WallFaceBoundary::Dirichlet { temperature_k: 295.0 },
                &cfg,
                &cx,
            )
            .is_err());

            (s1.indoor_flux_w_m2, s1.total_thermal_resistance_m2_k_w, err)
        };

        let (q_df, r_df, err_df) = solve_lumber(&df_k_pack);
        let (q_pine, r_pine, err_pine) = solve_lumber(&pine_k_pack);
        assert!(q_pine > 1.04 * q_df && r_df > r_pine);

        // 2. Verify complete 12% MC thermal triple (k_T, Cp, rho) on `pine-loblolly-fpl-gtr282`
        //    at 297.15 K (and same on Douglas-fir coast) + strict moisture & clear-vs-graded refusals!
        let q_pine_th = dimless(
            QueryPoint::new(),
            &[
                ("moisture-content", 0.12),
                ("clear-specimen", 1.0),
                ("engineering-reference-model", 1.0),
                ("source-pressure-known", 0.0),
            ],
        )
        .with_quantity("temperature", abs_temp_spec(), 297.15)
        .unwrap();
        let k_pine_24c = query_verified(
            pine_card.claims_pack(),
            &semantic_thermal_conductivity_key("thermal-conductivity-transverse"),
            &q_pine_th,
        );
        let cp_pine_24c = query_verified(
            pine_card.claims_pack(),
            &PropertyKey::new("specific-heat-capacity", SPECIFIC_HEAT_DIMS),
            &q_pine_th,
        );
        let rho_pine = query_verified(
            pine_card.claims_pack(),
            &PropertyKey::new("density", DENSITY_DIMS),
            &dimless(
                QueryPoint::new(),
                &[
                    ("moisture-content", 0.12),
                    ("clear-specimen", 1.0),
                    ("source-test-temperature-known", 0.0),
                ],
            ),
        );
        let alpha_pine = k_pine_24c / (rho_pine * cp_pine_24c);
        assert!(alpha_pine > 1.3e-7 && alpha_pine < 1.7e-7);

        // Refusal 1: Non-12% moisture content (e.g. 8% kiln-dried or 20% green-adjacent) refuses!
        assert!(
            resolve_orthotropic_elastic_state_point_from_reference_ratios(
                df_card.card(),
                &dimless(QueryPoint::new(), &[("moisture_content", 0.08)]),
                MaterialPropertySelection::SingleClaimOnly,
                0.01,
                OrthotropicRequirementSet::Full3d,
                PoissonReciprocityRule::MajorRatios,
            )
            .is_err(),
            "12% MC Douglas-fir elastic ratios must refuse 8% MC query"
        );
        // Refusal 2: Graded structural lumber (`clear-specimen=0`) cannot silently substitute clear wood!
        assert!(
            pine_card
                .claims_pack()
                .claims()
                .query_typed(
                    &PropertyKey::new("bending_mor", Pressure::DIMS),
                    &dimless(
                        QueryPoint::new(),
                        &[
                            ("moisture-content", 0.12),
                            ("clear-specimen", 0.0),
                            ("source-test-temperature-known", 0.0),
                        ],
                    ),
                    SelectionPolicy::SingleClaimOnly,
                )
                .is_err(),
            "clear-wood Loblolly Pine must refuse graded-lumber (clear-specimen=0) query"
        );
        // Refusal 3: Out-of-domain fiber-saturation moisture (> 30% MC) refuses shrinkage query:
        assert!(
            df_card
                .claims_pack()
                .claims()
                .query_typed(
                    &PropertyKey::new("tangential_shrinkage_green_to_ovendry", Dims::NONE),
                    &dimless(
                        QueryPoint::new(),
                        &[
                            ("moisture_content", 0.40),
                            ("clear_specimen", 1.0),
                            ("engineering_reference_model", 1.0),
                            ("source_test_temperature_known", 0.0),
                        ],
                    ),
                    SelectionPolicy::SingleClaimOnly,
                )
                .is_err()
        );
        // Also check Douglas-fir dimensional k_T at 297.15 K matches ~0.135 W/mK:
        let k_df_24c = query_verified(
            df_card.claims_pack(),
            &PropertyKey::new("thermal_conductivity_transverse", THERMAL_CONDUCTIVITY_DIMS),
            &dimless(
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
        );
        assert!((k_df_24c - 0.135_216_64).abs() < 1e-8);

        println!(
            "b03_lumber_thermal: q_DF={q_df:.2} q_Pine={q_pine:.2}W/m2 (errs={err_df:.2e}/{err_pine:.2e}) R_DF={r_df:.4} alpha_Pine={alpha_pine:.3e}m2/s"
        );
    });
}
