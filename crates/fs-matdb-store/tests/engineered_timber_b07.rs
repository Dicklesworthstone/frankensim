//! Full-stack B07 (`frankensim-7sga6.4.7`) E2E verification executed against
//! committed `data/matdb/seed-v1/` engineered timber decks (LVL, glulam, and CLT):
//!   - `metsa-kerto-s-lvl-2023` (all-parallel LVL)
//!   - `metsa-kerto-qp-39mm-2023` (11 longitudinal + 2 cross veneers, 39 mm)
//!   - `metsa-kerto-qp-75mm-2023` (23 longitudinal + 2 cross veneers, 75 mm)
//!   - `steico-lvl-r-39mm-design-guide-2026` (13-ply parallel LVL-R)
//!   - `steico-lvl-x-39mm-design-guide-2026` (13-ply cross-bonded LVL-X, 3 cross veneers)
//!   - `mm-hbe-gl24h-100mm-2024` (MUF-bonded 100 mm GL24h glulam thermal & moisture movement)
//!   - `douglas-fir-coast-fpl-gtr282` (FPL GTR-282 full 3-D orthotropic clear wood, 12% MC)
//!   - `pine-loblolly-fpl-gtr282` (FPL GTR-282 full 3-D orthotropic clear wood, 12% MC)
//! -> `target/debug/xtask matdb-pack`
//! -> persistent FrankenSQLite `MaterialStore` (ingest -> seal -> close -> reopen -> discover -> load)
//! -> `fs_plate::directional_panel` (LVL strip mean vs 5th-percentile & rolling-shear contrast +
//!    2-D continuum refusal)
//! -> `fs_thermal::building_envelope` (GL24h steady thermal conduction + transient refusal)
//! -> `fs_plate::laminate` (sourced 5-ply `[0/90/0/90/0]` CLT vs 5-lamination `[0]_5` glulam with
//!    true rolling shear `G_RT`, FSDT short-span shear fraction, and native DKT FEM modal solve).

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
    MaterialPropertySelection, OrthotropicElasticStatePoint, OrthotropicRequirementSet,
    PoissonReciprocityRule, ReferenceRatioOrthotropicStatePoint,
    resolve_orthotropic_elastic_state_point_from_reference_ratios,
};
use fs_plate::directional_panel::{
    DirectionalPanelBinding, DirectionalPanelError, DirectionalPanelStrip, LumberPlatePlane,
    PanelSizingPolicy, navier_ss_orthotropic_mode_hz,
};
use fs_plate::laminate::{
    DENSITY_DIMS, LaminateError, LaminateLayup, MODULUS_DIMS, OrthotropicPlySpec,
};
use fs_plate::{AssemblyOptions, EdgeSupport, PlateMesh, SliceOptions, assemble, modes};
use fs_qty::{Dims, QuantitySpec};
use fs_thermal::building_envelope::{
    BuildingEnvelopeError, EnvelopeLayerSpec, EnvelopeSolveConfig, LayerHeatCapacitySource,
    WallFaceBoundary, semantic_thermal_conductivity_key, solve_steady_layered_wall,
    solve_transient_layered_wall,
};

const KERTO_S: &str = "metsa-kerto-s-lvl-2023";
const KERTO_QP_39: &str = "metsa-kerto-qp-39mm-2023";
const KERTO_QP_75: &str = "metsa-kerto-qp-75mm-2023";
const STEICO_R: &str = "steico-lvl-r-39mm-design-guide-2026";
const STEICO_X: &str = "steico-lvl-x-39mm-design-guide-2026";
const GL24H: &str = "mm-hbe-gl24h-100mm-2024";
const DOUGLAS_FIR: &str = "douglas-fir-coast-fpl-gtr282";
const SOUTHERN_PINE: &str = "pine-loblolly-fpl-gtr282";

const LENGTH_DIMS: Dims = Dims([1, 0, 0, 0, 0, 0]);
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
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let seq = NEXT_TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "frankensim-b07-timber-{tag}-{}-{nonce}-{seq}",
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

fn build_reopened_b07_store(tag: &str) -> MaterialStore {
    let dir = scratch_dir(tag);
    let db = dir.join("b07-timber.db");
    let db_str = db.to_string_lossy().into_owned();
    let slugs = [
        KERTO_S,
        KERTO_QP_39,
        KERTO_QP_75,
        STEICO_R,
        STEICO_X,
        GL24H,
        DOUGLAS_FIR,
        SOUTHERN_PINE,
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
                    process: "b07-engineered-timber".into(),
                    revision: 0,
                },
                raw,
            )
            .expect("wrap card");
            hashes.push((slug, card.content_hash()));
            catalog.push(CatalogPack::MaterialCard(card));
        }
        store.ingest_bundle(&catalog).expect("ingest B07 bundle");
        let _seal = store.seal_corpus().expect("seal corpus");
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

fn dimless(mut p: QueryPoint, pairs: &[(&str, f64)]) -> QueryPoint {
    for &(name, val) in pairs {
        p = p
            .with_quantity(name, QuantitySpec::dimensional(Dims::NONE), val)
            .expect("dimless");
    }
    p
}

fn steico_base(slug: &str, cross_plies: f64) -> QueryPoint {
    dimless(
        QueryPoint::new(),
        &[
            (&format!("source-grade-{slug}"), 1.0),
            ("ply-count", 13.0),
            ("cross-ply-count", cross_plies),
            ("source-temperature-known", 0.0),
            ("source-moisture-condition-known", 0.0),
            ("source-pressure-known", 0.0),
            ("source-is-declared-value", 1.0),
            ("source-specimens-matched", 0.0),
        ],
    )
    .with_quantity(
        "nominal-thickness",
        QuantitySpec::dimensional(LENGTH_DIMS),
        0.039,
    )
    .unwrap()
}

fn kerto_s_query(thickness_m: f64) -> QueryPoint {
    dimless(
        QueryPoint::new(),
        &[
            ("source-product-kerto-s-2023", 1.0),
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

fn kerto_qp_query(thickness_m: f64, long_veneers: f64, cross_veneers: f64) -> QueryPoint {
    dimless(
        QueryPoint::new(),
        &[
            ("source-product-kerto-qp-2023", 1.0),
            ("source-longitudinal-veneers", long_veneers),
            ("source-cross-veneers", cross_veneers),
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

fn gl24h_query(thickness_m: f64, muf: f64, parallel_joint: Option<f64>) -> QueryPoint {
    let mut p = dimless(
        QueryPoint::new(),
        &[
            ("source-product-mm-hbe-gl24h-2024", 1.0),
            ("source-adhesive-muf", muf),
            ("source-temperature-known", 0.0),
            ("source-moisture-test-condition-known", 0.0),
        ],
    )
    .with_quantity(
        "nominal-thickness",
        QuantitySpec::dimensional(LENGTH_DIMS),
        thickness_m,
    )
    .unwrap();
    if let Some(flag) = parallel_joint {
        p = dimless(p, &[("heat-flow-parallel-to-bonded-joints", flag)]);
    }
    p
}

fn resolve_clear_wood(
    store: &MaterialStore,
    slug: &str,
    mc: f64,
) -> Result<(OrthotropicElasticStatePoint, Vec<ContentHash>), String> {
    let card = load_card(store, slug);
    let at = if slug == DOUGLAS_FIR {
        dimless(QueryPoint::new(), &[("moisture_content", mc)])
    } else {
        dimless(
            QueryPoint::new(),
            &[
                ("moisture-content", mc),
                ("clear-specimen", 1.0),
                ("source-test-temperature-known", 0.0),
            ],
        )
    };
    let res = resolve_orthotropic_elastic_state_point_from_reference_ratios(
        card.card(),
        &at,
        MaterialPropertySelection::SingleClaimOnly,
        0.01,
        OrthotropicRequirementSet::Full3d,
        PoissonReciprocityRule::MajorRatios,
    )
    .map_err(|e| format!("{e:?}"))?;
    let mut hashes = Vec::new();
    for prop in res.resolved().properties() {
        card.card()
            .claims()
            .verify_receipt(&prop.answer().receipt)
            .map_err(|e| format!("{e:?}"))?;
        hashes.push(prop.answer().receipt.content_hash());
    }
    match res {
        ReferenceRatioOrthotropicStatePoint::Full3d(state) => Ok((state, hashes)),
        _ => Err("expected Full3d state".into()),
    }
}

#[test]
fn b07_store_reopen_lvl_parallel_vs_cross_bonded_strip_glulam_thermal_and_refusals() {
    let store = build_reopened_b07_store("lvl-glulam");
    let registry = LawRegistry::new();

    // 1. SQL discover() finds Kerto S & GL24h cleanly after store reopen.
    let disc_ks = store
        .discover(
            &DiscoveryRequest {
                target: DiscoveryTarget::Materials,
                properties: vec![
                    PropertyKey::new("density", DENSITY_DIMS),
                    PropertyKey::new("longitudinal-modulus-mean", MODULUS_DIMS),
                    PropertyKey::new("shear-modulus-flatwise-parallel-mean", MODULUS_DIMS),
                ],
                models: vec![],
                domain: DiscoveryDomain::LocalState(kerto_s_query(0.039)),
                selection: SelectionPolicy::SingleClaimOnly,
            },
            &registry,
        )
        .expect("discover Kerto S");
    assert!(
        disc_ks
            .candidates
            .iter()
            .any(|c| c.pack.pack_id == KERTO_S && c.status == DiscoveryStatus::Complete)
    );

    // 2. Compare parallel vs cross-bonded LVL flatwise rolling-shear drop across BOTH producers:
    //    Kerto S (0 cross veneers, G_flat = 380 MPa) vs Kerto Q-panel 39 mm & 75 mm (G_flat = 120 MPa);
    //    STEICO LVL-R (0 cross, G_flat = 560 MPa) vs STEICO LVL-X (3 cross, G_flat = 150 MPa).
    let kerto_s = load_card(&store, KERTO_S).claims_pack().clone();
    let kerto_qp39 = load_card(&store, KERTO_QP_39).claims_pack().clone();
    let kerto_qp75 = load_card(&store, KERTO_QP_75).claims_pack().clone();
    let steico_r = load_card(&store, STEICO_R).claims_pack().clone();
    let steico_x = load_card(&store, STEICO_X).claims_pack().clone();

    let g_flat_key = PropertyKey::new("shear-modulus-flatwise-parallel-mean", MODULUS_DIMS);
    let g_ks = kerto_s
        .claims()
        .query_typed(&g_flat_key, &kerto_s_query(0.039), SelectionPolicy::SingleClaimOnly)
        .unwrap();
    let g_qp39 = kerto_qp39
        .claims()
        .query_typed(
            &g_flat_key,
            &kerto_qp_query(0.039, 11.0, 2.0),
            SelectionPolicy::SingleClaimOnly,
        )
        .unwrap();
    let g_qp75 = kerto_qp75
        .claims()
        .query_typed(
            &g_flat_key,
            &kerto_qp_query(0.075, 23.0, 2.0),
            SelectionPolicy::SingleClaimOnly,
        )
        .unwrap();
    for (p, a) in [(&kerto_s, &g_ks), (&kerto_qp39, &g_qp39), (&kerto_qp75, &g_qp75)] {
        p.claims().verify_receipt(&a.receipt).unwrap();
    }
    assert!((g_ks.evidence.value.value - 380.0e6).abs() < 1.0);
    assert!((g_qp39.evidence.value.value - 120.0e6).abs() < 1.0);
    assert!((g_qp75.evidence.value.value - 120.0e6).abs() < 1.0);

    // Build STEICO LVL-X mean AND 5th-percentile characteristic DirectionalPanelStrips!
    let base_x = steico_base(STEICO_X, 3.0);
    let q_x_par_flat = dimless(
        base_x.clone(),
        &[("load-parallel-to-face-grain", 1.0), ("load-edgewise", 0.0)],
    );
    let q_x_perp_flat = dimless(
        base_x.clone(),
        &[("load-parallel-to-face-grain", 0.0), ("load-edgewise", 0.0)],
    );
    let strip_x_mean = DirectionalPanelStrip::resolve(&DirectionalPanelBinding {
        label: "STEICO LVL-X 39mm mean".into(),
        pack: steico_x.clone(),
        nominal_thickness_m: 0.039,
        major_modulus_key: PropertyKey::new("bending-modulus", MODULUS_DIMS),
        major_modulus_query: q_x_par_flat.clone(),
        minor_modulus_key: PropertyKey::new("bending-modulus", MODULUS_DIMS),
        minor_modulus_query: q_x_perp_flat.clone(),
        density_key: PropertyKey::new("density", DENSITY_DIMS),
        density_query: base_x.clone(),
        planar_shear_modulus: Some((
            PropertyKey::new("shear-modulus", MODULUS_DIMS),
            q_x_par_flat.clone(),
        )),
        in_plane_shear_modulus: None,
        in_plane_poisson_ratio: None,
        selection: SelectionPolicy::SingleClaimOnly,
    })
    .expect("resolve STEICO LVL-X mean strip");

    let strip_x_char = DirectionalPanelStrip::resolve(&DirectionalPanelBinding {
        label: "STEICO LVL-X 39mm 5th-pct".into(),
        pack: steico_x.clone(),
        nominal_thickness_m: 0.039,
        major_modulus_key: PropertyKey::new("characteristic-bending-modulus", MODULUS_DIMS),
        major_modulus_query: q_x_par_flat.clone(),
        minor_modulus_key: PropertyKey::new("characteristic-bending-modulus", MODULUS_DIMS),
        minor_modulus_query: q_x_perp_flat.clone(),
        density_key: PropertyKey::new("characteristic-density-fifth-percentile", DENSITY_DIMS),
        density_query: base_x.clone(),
        planar_shear_modulus: Some((
            PropertyKey::new("characteristic-shear-modulus", MODULUS_DIMS),
            q_x_par_flat.clone(),
        )),
        in_plane_shear_modulus: None,
        in_plane_poisson_ratio: None,
        selection: SelectionPolicy::SingleClaimOnly,
    })
    .expect("resolve STEICO LVL-X characteristic strip");

    // 3-point strip bending on short 0.80 m span: rolling shear contributes measurably!
    let rep_mean = strip_x_mean
        .evaluate_strip_bending(0.80, 0.30, 5_000.0, PanelSizingPolicy::FixedGeometry)
        .expect("eval LVL-X mean");
    let rep_char = strip_x_char
        .evaluate_strip_bending(0.80, 0.30, 5_000.0, PanelSizingPolicy::FixedGeometry)
        .expect("eval LVL-X char");
    assert!(rep_mean.major.relative_energy_defect < 1.0e-13);
    assert!(rep_char.major.relative_energy_defect < 1.0e-13);
    let shear_frac_mean =
        rep_mean.major.shear_deflection_m.unwrap() / rep_mean.major.total_deflection_m;
    assert!(
        shear_frac_mean > 0.10,
        "cross-bonded LVL-X rolling shear (150 MPa) must exceed 10% of 0.80 m strip deflection, got {shear_frac_mean:.4}"
    );
    // 5th-percentile design strip deflects more than mean strip (lower E & G):
    assert!(rep_char.major.total_deflection_m > 1.15 * rep_mean.major.total_deflection_m);
    assert!(rep_char.minor.total_deflection_m > 1.30 * rep_mean.minor.total_deflection_m);
    // 2-D continuum promotion MUST refuse (no G_12 or nu_12 measured on LVL datasheet):
    assert!(matches!(
        strip_x_mean.try_into_2d_plate_section(0.0),
        Err(DirectionalPanelError::InsufficientConstantsFor2DPlate { .. })
    ));

    // All-parallel STEICO LVL-R has NO perpendicular flatwise bending modulus -> MUST refuse!
    let base_r = steico_base(STEICO_R, 0.0);
    let q_r_perp_flat = dimless(
        base_r.clone(),
        &[("load-parallel-to-face-grain", 0.0), ("load-edgewise", 0.0)],
    );
    assert!(
        steico_r
            .claims()
            .query_typed(
                &PropertyKey::new("bending-modulus", MODULUS_DIMS),
                &q_r_perp_flat,
                SelectionPolicy::SingleClaimOnly,
            )
            .is_err(),
        "all-parallel STEICO LVL-R must refuse unmeasured perpendicular bending modulus"
    );

    // 3. GL24h glulam thermal steady conduction (100 mm, k=0.13 W/m/K) + transient & caveat refusals.
    let gl24h = load_card(&store, GL24H).claims_pack().clone();
    let gate = CancelGate::new_clock_free();
    let pool = ArenaPool::new(ArenaConfig::default());
    let cfg = EnvelopeSolveConfig::default();
    let gl_layer = EnvelopeLayerSpec {
        name: "gl24h-100mm-wall".into(),
        thickness_m: 0.100,
        cells: 5,
        pack: gl24h.clone(),
        conductivity_key: semantic_thermal_conductivity_key("thermal-conductivity"),
        capacity_source: LayerHeatCapacitySource::SteadyOnly,
        base_query: gl24h_query(0.10, 1.0, Some(1.0)),
        temperature_axis: None,
        selection: SelectionPolicy::SingleClaimOnly,
        contact_resistance_after_m2_k_w: 0.0,
    };
    let steady = pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 0xB07,
                kernel_id: 0xB07,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        let steady = solve_steady_layered_wall(
            &[gl_layer.clone()],
            1.0,
            WallFaceBoundary::Dirichlet {
                temperature_k: 295.0,
            },
            WallFaceBoundary::Dirichlet {
                temperature_k: 275.0,
            },
            &cfg,
            &cx,
        )
        .expect("GL24h steady conduction");
        let r_expected = 0.10 / 0.13;
        assert!((steady.total_thermal_resistance_m2_k_w - r_expected).abs() < 1.0e-12);
        assert!((steady.indoor_flux_w_m2 - 20.0 / r_expected).abs() < 1.0e-11);
        // Transient solve MUST refuse because MM HBE GL24h has no specific heat capacity:
        let mut tr_layer = gl_layer.clone();
        tr_layer.capacity_source = LayerHeatCapacitySource::Auto;
        assert!(matches!(
            solve_transient_layered_wall(
                &[tr_layer],
                1.0,
                &[290.0; 5],
                60.0,
                2,
                |_t| (
                    WallFaceBoundary::Dirichlet { temperature_k: 295.0 },
                    WallFaceBoundary::Dirichlet { temperature_k: 275.0 },
                ),
                &cfg,
                &cx,
            ),
            Err(BuildingEnvelopeError::MissingHeatCapacityForTransient { .. })
        ));
        steady
    });

    // Caveat & layup-identity refusals across Kerto, STEICO, and GL24h:
    assert!(
        gl24h
            .claims()
            .query_typed(
                &semantic_thermal_conductivity_key("thermal-conductivity"),
                &gl24h_query(0.10, 0.0, Some(1.0)),
                SelectionPolicy::SingleClaimOnly,
            )
            .is_err(),
        "GL24h must refuse non-MUF adhesive"
    );
    assert!(
        gl24h
            .claims()
            .query_typed(
                &semantic_thermal_conductivity_key("thermal-conductivity"),
                &gl24h_query(0.10, 1.0, Some(0.0)),
                SelectionPolicy::SingleClaimOnly,
            )
            .is_err(),
        "GL24h must refuse perpendicular-to-bonded-joint heat flow"
    );
    assert!(
        kerto_qp39
            .claims()
            .query_typed(
                &g_flat_key,
                &kerto_qp_query(0.039, 13.0, 0.0),
                SelectionPolicy::SingleClaimOnly,
            )
            .is_err(),
        "Kerto Q-panel 39mm must refuse mismatched veneer count"
    );
    assert!(
        kerto_s
            .claims()
            .query_typed(&g_flat_key, &kerto_s_query(0.120), SelectionPolicy::SingleClaimOnly)
            .is_err(),
        "Kerto S must refuse thickness > 90 mm"
    );

    println!(
        "b07_lvl_glulam: LVL-X_mean_def={:.3}mm (shear_frac={:.1}%) LVL-X_char_def={:.3}mm GL24h_R={:.4}m2K/W",
        rep_mean.major.total_deflection_m * 1e3,
        shear_frac_mean * 100.0,
        rep_char.major.total_deflection_m * 1e3,
        steady.total_thermal_resistance_m2_k_w
    );
}

#[test]
fn b07_sourced_fpl_clt_5ply_vs_glulam_5lam_rolling_shear_and_dkt_fem_modes() {
    let store = build_reopened_b07_store("clt-glulam-fem");
    let (df_state, df_hashes) = resolve_clear_wood(&store, DOUGLAS_FIR, 0.12).expect("Douglas fir");
    let (sp_state, sp_hashes) = resolve_clear_wood(&store, SOUTHERN_PINE, 0.12).expect("Pine");

    // Construct true 3-D orthotropic laminations preserving rolling shear G_RT = G_23!
    let df_lam = OrthotropicPlySpec::from_resolved_orthotropic_state(
        "Douglas-fir Coast 12% MC (FPL GTR-282)".into(),
        DOUGLAS_FIR.into(),
        &df_state,
        LumberPlatePlane::LongitudinalTangential,
        None,
        df_hashes,
    )
    .expect("Douglas-fir lamination");
    let sp_lam = OrthotropicPlySpec::from_resolved_orthotropic_state(
        "Loblolly Pine 12% MC (FPL GTR-282)".into(),
        SOUTHERN_PINE.into(),
        &sp_state,
        LumberPlatePlane::LongitudinalTangential,
        None,
        sp_hashes,
    )
    .expect("Southern pine lamination");

    // Verify true rolling shear G_RT << longitudinal shear G_LR (~10x smaller in softwoods!):
    let (df_g_lr, df_g_rt) = df_lam.transverse_shear_pa.expect("transverse shear");
    assert!(
        df_g_rt < 0.15 * df_g_lr,
        "rolling shear G_RT ({df_g_rt:.2e}) must be << G_LR ({df_g_lr:.2e})"
    );

    // 1. Compare 5-ply 175 mm (5 x 35 mm) CLT [0/90/0/90/0] vs 5-lamination glulam [0]_5
    //    at IDENTICAL geometry (175 mm) and IDENTICAL areal mass!
    let t_lam = 0.035;
    let df_clt =
        LaminateLayup::uniform_material_from_degrees(&df_lam, t_lam, &[0.0, 90.0, 0.0, 90.0, 0.0])
            .expect("Douglas-fir 5-ply CLT");
    let df_glulam = LaminateLayup::uniform_material_from_degrees(&df_lam, t_lam, &[0.0; 5])
        .expect("Douglas-fir 5-lam glulam");
    let sp_clt =
        LaminateLayup::uniform_material_from_degrees(&sp_lam, t_lam, &[0.0, 90.0, 0.0, 90.0, 0.0])
            .expect("Pine 5-ply CLT");
    assert!(df_clt.is_symmetric() && df_glulam.is_symmetric() && sp_clt.is_symmetric());
    assert!((df_clt.areal_mass_kg_m2 - df_glulam.areal_mass_kg_m2).abs() < 1.0e-12);

    // Cross-lamination boosts minor-axis bending stiffness D_22 by > 4x vs all-parallel glulam!
    assert!(df_clt.d_n_m[4] > 4.0 * df_glulam.d_n_m[4]);
    // Exact rotational invariant: D_11 + D_22 is identical for [0/90/0/90/0] and [0]_5!
    let sum_clt = df_clt.d_n_m[0] + df_clt.d_n_m[4];
    let sum_glu = df_glulam.d_n_m[0] + df_glulam.d_n_m[4];
    assert!((sum_clt - sum_glu).abs() / sum_glu < 1.0e-13);

    // 2. FSDT short-span (2.0 m) deflection: cross-layers bring rolling shear G_RT directly into
    //    the longitudinal transverse-shear compliance, elevating shear deflection by the exact
    //    5-ply FSDT rolling-shear factor 5*G_LR / (3*G_LR + 2*G_RT) ~= 1.553x!
    let (w_clt, wb_clt, ws_clt) = df_clt.fsdt_strip_center_deflection_m(2.0, 10_000.0).unwrap();
    let (w_glu, wb_glu, ws_glu) = df_glulam.fsdt_strip_center_deflection_m(2.0, 10_000.0).unwrap();
    let frac_clt = ws_clt / w_clt;
    let frac_glu = ws_glu / w_glu;
    let expected_shear_ratio = (5.0 * df_g_lr) / (3.0 * df_g_lr + 2.0 * df_g_rt);
    assert!(
        ((ws_clt / ws_glu) - expected_shear_ratio).abs() < 1.0e-12,
        "CLT/glulam FSDT shear ratio {:.6} drifted from exact 5*G_LR/(3*G_LR+2*G_RT) = {:.6}",
        ws_clt / ws_glu,
        expected_shear_ratio
    );
    assert!(
        frac_clt > 1.20 * frac_glu && ws_clt > 1.50 * ws_glu,
        "rolling shear in cross-layers must elevate CLT shear deflection vs glulam: clt={frac_clt:.4} ({ws_clt:.3e}) vs glu={frac_glu:.4} ({ws_glu:.3e})"
    );
    assert!(wb_clt > wb_glu);

    // 3. Native fs-plate DKT FEM modal comparison on rectangular 4.0 m x 2.0 m floor slab
    //    (where short-span D_22 dominates!): 5-ply CLT beats same-mass glulam [0]_5 dramatically,
    //    and rotating CLT by 90 deg shifts f11 cleanly.
    let (a, b) = (4.0, 2.0);
    let sec_clt = df_clt.to_plate_section().expect("CLT PlateSection");
    let sec_glu = df_glulam.to_plate_section().expect("Glulam PlateSection");
    let sec_clt_90 = df_clt.rotated(FRAC_PI_2).unwrap().to_plate_section().unwrap();
    let sec_sp_clt = sp_clt.to_plate_section().expect("Pine CLT PlateSection");

    let nav_clt = navier_ss_orthotropic_mode_hz(&sec_clt, a, b, 1, 1).unwrap();
    let nav_glu = navier_ss_orthotropic_mode_hz(&sec_glu, a, b, 1, 1).unwrap();
    let nav_clt_90 = navier_ss_orthotropic_mode_hz(&sec_clt_90, a, b, 1, 1).unwrap();
    let nav_sp = navier_ss_orthotropic_mode_hz(&sec_sp_clt, a, b, 1, 1).unwrap();

    let mesh = PlateMesh::rectangle(a, b, 14, 10);
    let boundary = PlateMesh::rectangle_boundary(14, 10);
    let opts = AssemblyOptions {
        pretension: 0.0,
        support: EdgeSupport::SimplySupported,
    };
    let solve_f11 = |sec: &fs_plate::PlateSection, f_nav: f64| -> f64 {
        let m = assemble(&mesh, sec, &boundary, &[], &opts).expect("assemble");
        let w = 2.0 * PI * f_nav;
        let r = modes(&m, (0.5 * w * w, 1.5 * w * w), &SliceOptions::default()).expect("modes");
        r.modes[0].lambda.sqrt() / (2.0 * PI)
    };
    let f_clt = solve_f11(&sec_clt, nav_clt);
    let f_clt_replay = solve_f11(&sec_clt, nav_clt);
    let f_glu = solve_f11(&sec_glu, nav_glu);
    let f_clt_90 = solve_f11(&sec_clt_90, nav_clt_90);
    let f_sp = solve_f11(&sec_sp_clt, nav_sp);
    assert_eq!(f_clt.to_bits(), f_clt_replay.to_bits());
    for (fem, nav) in [
        (f_clt, nav_clt),
        (f_glu, nav_glu),
        (f_clt_90, nav_clt_90),
        (f_sp, nav_sp),
    ] {
        assert!((fem - nav).abs() / nav < 0.03, "DKT={fem:.2} vs Navier={nav:.2}");
    }
    // Cross-lamination raises short-span rectangular slab f11 by ~1.40x over same-mass [0]_5
    // glulam (exact Navier ratio accounting for shared 2*(D12+2*D33) torsional term), and
    // rotating the strong 0-deg face plies across the short 2.0 m span raises f11 by ~1.54x!
    assert!(
        f_clt > 1.35 * f_glu,
        "expected CLT/glulam f11 ratio > 1.35, got {:.4} (f_clt={f_clt:.2}Hz, f_glu={f_glu:.2}Hz)",
        f_clt / f_glu
    );
    assert!(
        ((f_clt / f_glu) - (nav_clt / nav_glu)).abs() < 0.04,
        "DKT CLT/glulam ratio {:.4} drifted from Navier {:.4}",
        f_clt / f_glu,
        nav_clt / nav_glu
    );
    assert!(
        f_clt_90 > 1.45 * f_clt,
        "expected CLT90/CLT f11 ratio > 1.45, got {:.4}",
        f_clt_90 / f_clt
    );
    assert!(
        ((f_clt_90 / f_clt) - (nav_clt_90 / nav_clt)).abs() < 0.04,
        "DKT CLT90/CLT ratio {:.4} drifted from Navier {:.4}",
        f_clt_90 / f_clt,
        nav_clt_90 / nav_clt
    );
    assert!((f_sp - f_clt).abs() > 0.5, "species swap DF vs Loblolly Pine shifts f11");

    // 4. Refusals: unsymmetric 2-ply [0/90] refuses pure-bending PlateSection; unsupported 25% MC refuses.
    let unsym_clt =
        LaminateLayup::uniform_material_from_degrees(&df_lam, t_lam, &[0.0, 90.0]).unwrap();
    assert!(matches!(
        unsym_clt.to_plate_section(),
        Err(LaminateError::UnsymmetricLaminateForPlateSection { .. })
    ));
    assert!(resolve_clear_wood(&store, DOUGLAS_FIR, 0.25).is_err());
    assert!(resolve_clear_wood(&store, SOUTHERN_PINE, 0.25).is_err());

    println!(
        "b07_clt_fem: DF_glulam={f_glu:.2}Hz DF_CLT={f_clt:.2}Hz DF_CLT90={f_clt_90:.2}Hz Pine_CLT={f_sp:.2}Hz shear_frac_CLT={:.1}% vs glu={:.1}%",
        frac_clt * 100.0,
        frac_glu * 100.0
    );
}
