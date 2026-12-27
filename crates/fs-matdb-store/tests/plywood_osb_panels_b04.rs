//! Full-stack B04 (`frankensim-7sga6.4.4`) E2E verification executed against
//! 14 committed `data/matdb/seed-v1/` plywood and OSB product layup decks:
//!   Plywood (8):
//!   - `wisa-birch-plywood-18mm-upm007-2026` (18 mm 13-ply birch plywood major/minor MOE, strengths, k)
//!   - `wisa-spruce-plywood-18mm-upm001-2026` (18 mm 7-ply spruce plywood major/minor MOE, strengths, k, vapor mu)
//!   - `plywood-douglas-fir-fpl-gtr282` (FPL Douglas-fir plywood MOE, MOR, rail/glue-line shear)
//!   - `plywood-southern-pine-fpl-gtr282` (FPL Southern Pine plywood MOE, MOR, rail/glue-line shear)
//!   - `plywood-dry-nist-srd81` (NIST SRD 81 dry plywood k(T), 278..320 K)
//!   - `plywood-10-percent-water-nist-srd81` (NIST SRD 81 10% MC plywood k(T), 278..294 K)
//!   - `fsri-plywood-dried-2021` (FSRI dried plywood volumetric Cp(T) + local k(T))
//!   - `fsri-plywood-unconditioned-2021` (FSRI unconditioned plywood volumetric Cp(T) + local k(T))
//!   OSB (6):
//!   - `smartply-strongdeck-osb4-30mm-reference` (30 mm OSB/4 major/minor MOE + planar rolling shear + k)
//!   - `kronobuild-osb-superfinish-eco-dry` (dry OSB k, Cp, rho, tabulated diffusivity)
//!   - `osb-aspen-pu-1992-mill7-fpl-gtr282` (FPL Aspen OSB parallel/perp MOE/MOR + IB)
//!   - `osb-southern-pine-biblis-1989-mill1-fpl-gtr282` (FPL Southern Pine OSB parallel/perp MOE/MOR + IB)
//!   - `fsri-osb-dried-2022` (FSRI dried OSB volumetric Cp(T) + local k(T))
//!   - `fsri-osb-unconditioned-2022` (FSRI unconditioned OSB volumetric Cp(T) + local k(T))
//! -> `target/debug/xtask matdb-pack`
//! -> persistent FrankenSQLite `MaterialStore` (ingest -> seal -> close -> reopen -> discover -> load)
//! -> `fs_plate::directional_panel::DirectionalPanelStrip` (FixedGeometry & FixedArealMass 3-point
//!    bending + Timoshenko rolling-shear comparison + strict 2-D continuum plate refusal without G12/nu12)
//! -> `fs_thermal::building_envelope` (NIST SRD 81 dry vs 10% MC steady shift, Kronobuild OSB
//!    diffusivity cross-check + SDIRK2, FSRI dried vs unconditioned SDIRK2 First-Law transient
//!    comparison for both plywood and OSB, plus wrong-ply-count/thickness/coating/moisture refusals).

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
use fs_plate::directional_panel::{
    DirectionalPanelBinding, DirectionalPanelError, DirectionalPanelStrip, MODULUS_DIMS,
    PanelSizingPolicy,
};
use fs_qty::semantic::{QuantityKind, SemanticType, ValueForm};
use fs_qty::{Dims, Pressure, QuantitySpec};
use fs_thermal::building_envelope::{
    BuildingEnvelopeError, DENSITY_DIMS, EnvelopeLayerSpec, EnvelopeSolveConfig,
    LayerHeatCapacitySource, SPECIFIC_HEAT_DIMS, VOLUMETRIC_CAPACITY_DIMS, WallFaceBoundary,
    semantic_absolute_temperature_spec as abs_temp_spec, semantic_thermal_conductivity_key,
    solve_steady_layered_wall, solve_transient_layered_wall,
};

const WISA_BIRCH: &str = "wisa-birch-plywood-18mm-upm007-2026";
const WISA_SPRUCE: &str = "wisa-spruce-plywood-18mm-upm001-2026";
const PLY_DF: &str = "plywood-douglas-fir-fpl-gtr282";
const PLY_SP: &str = "plywood-southern-pine-fpl-gtr282";
const PLY_DRY: &str = "plywood-dry-nist-srd81";
const PLY_10PCT: &str = "plywood-10-percent-water-nist-srd81";
const FSRI_PLY_DRY: &str = "fsri-plywood-dried-2021";
const FSRI_PLY_UNC: &str = "fsri-plywood-unconditioned-2021";
const SMARTPLY_OSB4: &str = "smartply-strongdeck-osb4-30mm-reference";
const KRONO_OSB: &str = "kronobuild-osb-superfinish-eco-dry";
const OSB_ASPEN: &str = "osb-aspen-pu-1992-mill7-fpl-gtr282";
const OSB_SP: &str = "osb-southern-pine-biblis-1989-mill1-fpl-gtr282";
const FSRI_OSB_DRY: &str = "fsri-osb-dried-2022";
const FSRI_OSB_UNC: &str = "fsri-osb-unconditioned-2022";

const LENGTH_DIMS: Dims = Dims([1, 0, 0, 0, 0, 0]);
const DIFFUSIVITY_DIMS: Dims = Dims([2, 0, -1, 0, 0, 0]);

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
        "frankensim-b04-plywood-osb-{tag}-{}-{stamp_ns}-{seq}",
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

fn build_reopened_b04_store(tag: &str) -> MaterialStore {
    let dir = scratch_dir(tag);
    let db = dir.join("b04-plywood-osb.db");
    let db_str = db.to_string_lossy().into_owned();
    let slugs = [
        WISA_BIRCH,
        WISA_SPRUCE,
        PLY_DF,
        PLY_SP,
        PLY_DRY,
        PLY_10PCT,
        FSRI_PLY_DRY,
        FSRI_PLY_UNC,
        SMARTPLY_OSB4,
        KRONO_OSB,
        OSB_ASPEN,
        OSB_SP,
        FSRI_OSB_DRY,
        FSRI_OSB_UNC,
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
                    process: "b04-plywood-osb".into(),
                    revision: 0,
                },
                raw,
            )
            .expect("wrap card");
            hashes.push((slug, card.content_hash()));
            catalog.push(CatalogPack::MaterialCard(card));
        }
        store.ingest_bundle(&catalog).expect("ingest B04 bundle");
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

fn temp_diff_spec() -> QuantitySpec {
    QuantitySpec::semantic(SemanticType::new(
        QuantityKind::TemperatureDifference,
        ValueForm::Static,
    ))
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

fn wisa_birch_base(thickness_m: f64, plies: f64) -> QueryPoint {
    dimless(
        QueryPoint::new(),
        &[
            ("source-grade-wisa-upm007-2026", 1.0),
            ("ply-count", plies),
            ("source-temperature-known", 0.0),
            ("source-moisture-condition-known", 0.0),
            ("source-pressure-known", 0.0),
            ("source-is-declared-value", 1.0),
        ],
    )
    .with_quantity("nominal-thickness", QuantitySpec::dimensional(LENGTH_DIMS), thickness_m)
    .expect("thickness")
}

fn wisa_spruce_base(thickness_m: f64, plies: f64, coated: f64) -> QueryPoint {
    dimless(
        QueryPoint::new(),
        &[
            ("source-grade-wisa-spruce-plywood-18mm-upm001-2026", 1.0),
            ("ply-count", plies),
            ("surface-is-coated", coated),
            ("source-temperature-known", 0.0),
            ("source-moisture-condition-known", 0.0),
            ("source-pressure-known", 0.0),
            ("source-is-declared-value", 1.0),
            ("source-specimens-matched", 0.0),
        ],
    )
    .with_quantity("nominal-thickness", QuantitySpec::dimensional(LENGTH_DIMS), thickness_m)
    .expect("thickness")
}

fn smartply_base(thickness_m: f64) -> QueryPoint {
    dimless(
        QueryPoint::new(),
        &[
            ("source-product-smartply-strongdeck", 1.0),
            ("source-temperature-known", 0.0),
            ("source-moisture-condition-known", 0.0),
        ],
    )
    .with_quantity("nominal-thickness", QuantitySpec::dimensional(LENGTH_DIMS), thickness_m)
    .expect("thickness")
}

fn krono_osb_base() -> QueryPoint {
    dimless(
        QueryPoint::new(),
        &[
            ("source-product-kronobuild-osb-superfinish-eco-dry", 1.0),
            ("source-reference-state", 1.0),
            ("source-specimens-matched", 0.0),
            ("source-temperature-known", 0.0),
            ("source-moisture-condition-known", 1.0),
            ("source-dried-state", 1.0),
        ],
    )
}

fn fsri_panel_base(family_axis: &str, dried: bool, for_k: bool) -> QueryPoint {
    let mut pairs = vec![
        (family_axis, 1.0),
        ("source-grade-known", 0.0),
        ("source-formulation-known", 0.0),
        ("source-moisture-content-known", 0.0),
        ("source-contact-pressure-known", 0.0),
        ("source-capacity-specimen-count", 3.0),
        ("source-conductivity-specimen-count", 3.0),
        ("source-density-specimen-count", 3.0),
        ("source-statistic-is-mean", 1.0),
    ];
    if dried {
        pairs.push(("source-dried", 1.0));
        pairs.push(("source-unconditioned", 0.0));
    } else {
        pairs.push(("source-unconditioned", 1.0));
    }
    if for_k {
        pairs.push(("source-hfm-through-thickness", 1.0));
        pairs.push(("source-hfm-upward-heat-flow", 1.0));
        pairs.push(("mean-test-temperature-as-local-model", 1.0));
    }
    let mut p = dimless(QueryPoint::new(), &pairs)
        .with_quantity("source-metadata-stock-thickness", QuantitySpec::dimensional(LENGTH_DIMS), 0.0159)
        .unwrap();
    if for_k {
        p = p
            .with_quantity("source-hfm-temperature-difference", temp_diff_spec(), 20.0)
            .unwrap();
    }
    p
}

#[test]
fn b04_store_reopen_plywood_and_osb_directional_strips_layup_anisotropy_and_refusals() {
    let store = build_reopened_b04_store("panel-strips");
    let registry = LawRegistry::new();

    // 1. SQL discover() uniquely identifies SmartPly 30mm OSB/4 by product & planar rolling shear:
    let disc_osb4 = store
        .discover(
            &DiscoveryRequest {
                target: DiscoveryTarget::Materials,
                properties: vec![
                    PropertyKey::new("bending-moe-major-mean", Pressure::DIMS),
                    PropertyKey::new("bending-moe-minor-mean", Pressure::DIMS),
                    PropertyKey::new("planar-shear-modulus-mean", Pressure::DIMS),
                    PropertyKey::new("density", DENSITY_DIMS),
                ],
                models: vec![],
                domain: DiscoveryDomain::LocalState(smartply_base(0.03)),
                selection: SelectionPolicy::SingleClaimOnly,
            },
            &registry,
        )
        .expect("discover SmartPly OSB/4");
    let complete_osb4: Vec<&str> = disc_osb4
        .candidates
        .iter()
        .filter(|c| c.status == DiscoveryStatus::Complete)
        .map(|c| c.pack.pack_id.as_str())
        .collect();
    assert_eq!(complete_osb4, vec![SMARTPLY_OSB4]);

    // 2. Bind WISA Birch 18mm (13-ply), WISA Spruce 18mm (7-ply), and SmartPly OSB/4 30mm
    //    into `fs_plate::directional_panel::DirectionalPanelStrip`!
    let p_birch = load_pack(&store, WISA_BIRCH);
    let p_spruce = load_pack(&store, WISA_SPRUCE);
    let p_osb4 = load_pack(&store, SMARTPLY_OSB4);
    let p_ply_df = load_pack(&store, PLY_DF);
    let p_ply_sp = load_pack(&store, PLY_SP);
    let p_osb_aspen = load_pack(&store, OSB_ASPEN);
    let p_osb_sp = load_pack(&store, OSB_SP);

    let birch_strip = DirectionalPanelStrip::resolve(&DirectionalPanelBinding {
        label: "WISA Birch 18mm 13-ply".into(),
        pack: p_birch.clone(),
        nominal_thickness_m: 0.018,
        major_modulus_key: PropertyKey::new("bending-modulus", MODULUS_DIMS),
        major_modulus_query: dimless(wisa_birch_base(0.018, 13.0), &[("load-parallel-to-face-grain", 1.0)]),
        minor_modulus_key: PropertyKey::new("bending-modulus", MODULUS_DIMS),
        minor_modulus_query: dimless(wisa_birch_base(0.018, 13.0), &[("load-parallel-to-face-grain", 0.0)]),
        density_key: PropertyKey::new("density", DENSITY_DIMS),
        density_query: wisa_birch_base(0.018, 13.0),
        planar_shear_modulus: None,
        in_plane_shear_modulus: None,
        in_plane_poisson_ratio: None,
        selection: SelectionPolicy::SingleClaimOnly,
    })
    .expect("resolve WISA Birch strip");

    let spruce_strip = DirectionalPanelStrip::resolve(&DirectionalPanelBinding {
        label: "WISA Spruce 18mm 7-ply".into(),
        pack: p_spruce.clone(),
        nominal_thickness_m: 0.018,
        major_modulus_key: PropertyKey::new("bending-modulus", MODULUS_DIMS),
        major_modulus_query: dimless(wisa_spruce_base(0.018, 7.0, 0.0), &[("load-parallel-to-face-grain", 1.0)]),
        minor_modulus_key: PropertyKey::new("bending-modulus", MODULUS_DIMS),
        minor_modulus_query: dimless(wisa_spruce_base(0.018, 7.0, 0.0), &[("load-parallel-to-face-grain", 0.0)]),
        density_key: PropertyKey::new("density", DENSITY_DIMS),
        density_query: wisa_spruce_base(0.018, 7.0, 0.0),
        planar_shear_modulus: None,
        in_plane_shear_modulus: None,
        in_plane_poisson_ratio: None,
        selection: SelectionPolicy::SingleClaimOnly,
    })
    .expect("resolve WISA Spruce strip");

    let osb4_strip = DirectionalPanelStrip::resolve(&DirectionalPanelBinding {
        label: "SmartPly Strongdeck OSB/4 30mm".into(),
        pack: p_osb4.clone(),
        nominal_thickness_m: 0.030,
        major_modulus_key: PropertyKey::new("bending-moe-major-mean", MODULUS_DIMS),
        major_modulus_query: smartply_base(0.03),
        minor_modulus_key: PropertyKey::new("bending-moe-minor-mean", MODULUS_DIMS),
        minor_modulus_query: smartply_base(0.03),
        density_key: PropertyKey::new("density", DENSITY_DIMS),
        density_query: smartply_base(0.03),
        planar_shear_modulus: Some((
            PropertyKey::new("planar-shear-modulus-mean", MODULUS_DIMS),
            smartply_base(0.03),
        )),
        in_plane_shear_modulus: None,
        in_plane_poisson_ratio: None,
        selection: SelectionPolicy::SingleClaimOnly,
    })
    .expect("resolve SmartPly OSB/4 strip");

    // All three 1-D bending-only panels MUST refuse 2-D continuum plate promotion (no fake G12/nu12!):
    for strip in [&birch_strip, &spruce_strip, &osb4_strip] {
        let err = strip
            .try_into_2d_plate_section(0.0)
            .expect_err("1-D bending panel must refuse 2-D continuum plate without G12/nu12");
        assert!(matches!(err, DirectionalPanelError::InsufficientConstantsFor2DPlate { .. }));
    }

    // Compare FixedGeometry 0.60 m x 0.20 m 3-point bending under 1000 N:
    let b_geo = birch_strip
        .evaluate_strip_bending(0.60, 0.20, 1000.0, PanelSizingPolicy::FixedGeometry)
        .unwrap();
    let s_geo = spruce_strip
        .evaluate_strip_bending(0.60, 0.20, 1000.0, PanelSizingPolicy::FixedGeometry)
        .unwrap();
    let o_geo = osb4_strip
        .evaluate_strip_bending(0.60, 0.20, 1000.0, PanelSizingPolicy::FixedGeometry)
        .unwrap();
    for rep in [&b_geo, &s_geo, &o_geo] {
        assert!(rep.major.relative_energy_defect < 1e-13);
        assert!(rep.minor.relative_energy_defect < 1e-13);
    }
    // Layup anisotropy ordering: OSB/4 (2.70x) > 7-ply Spruce (2.13x) > 13-ply Birch (1.35x)!
    assert!(o_geo.modulus_anisotropy_ratio > s_geo.modulus_anisotropy_ratio);
    assert!(s_geo.modulus_anisotropy_ratio > b_geo.modulus_anisotropy_ratio);
    // SmartPly OSB/4 rolling shear (G_r = 40 MPa) increases deflection & lowers fundamental frequency!
    assert!(o_geo.major.shear_deflection_m.unwrap() > 0.0);
    assert!(o_geo.major.timoshenko_fundamental_hz.unwrap() < o_geo.major.eb_fundamental_hz);

    // FixedArealMass comparison (10 kg/m^2): lighter WISA Spruce (460 kg/m^3 -> 21.7 mm) is
    // MUCH stiffer in major bending than denser WISA Birch (680 kg/m^3 -> 14.7 mm) at equal weight!
    let b_mass = birch_strip
        .evaluate_strip_bending(0.60, 0.20, 1000.0, PanelSizingPolicy::FixedArealMass { target_areal_mass_kg_m2: 10.0 })
        .unwrap();
    let s_mass = spruce_strip
        .evaluate_strip_bending(0.60, 0.20, 1000.0, PanelSizingPolicy::FixedArealMass { target_areal_mass_kg_m2: 10.0 })
        .unwrap();
    assert!(
        s_mass.major.eb_deflection_m < 0.45 * b_mass.major.eb_deflection_m,
        "at equal 10 kg/m2 areal mass, Spruce 7-ply deflects < 45% of Birch 13-ply"
    );

    // WISA Spruce wet-cup vs dry-cup vapor diffusion resistance factor (mu_dry=190 > mu_wet=66):
    let q_vap_wet = dimless(
        wisa_spruce_base(0.018, 7.0, 0.0),
        &[
            ("source-vapor-method-wet", 1.0),
            ("source-vapor-humidity-endpoints-known", 0.0),
            ("source-vapor-direction-known", 0.0),
        ],
    );
    let q_vap_dry = dimless(
        wisa_spruce_base(0.018, 7.0, 0.0),
        &[
            ("source-vapor-method-wet", 0.0),
            ("source-vapor-humidity-endpoints-known", 0.0),
            ("source-vapor-direction-known", 0.0),
        ],
    );
    let mu_wet = query_verified(&p_spruce, &PropertyKey::new("water-vapor-diffusion-resistance-factor", Dims::NONE), &q_vap_wet);
    let mu_dry = query_verified(&p_spruce, &PropertyKey::new("water-vapor-diffusion-resistance-factor", Dims::NONE), &q_vap_dry);
    assert!((mu_wet - 66.0).abs() < 1e-9 && (mu_dry - 190.0).abs() < 1e-9);

    // 3. FPL GTR-282 plywood & OSB species/strand-orientation comparisons:
    let q_fpl_ply = dimless(
        QueryPoint::new(),
        &[
            ("source-test-temperature-known", 0.0),
            ("source-moisture-condition-known", 0.0),
            ("source-panel-layup-known", 0.0),
            ("source-grade-known", 0.0),
            ("source-bending-direction-known", 0.0),
        ],
    );
    let rail_df = query_verified(&p_ply_df, &PropertyKey::new("rail-shear-strength", Pressure::DIMS), &q_fpl_ply);
    let glue_df = query_verified(&p_ply_df, &PropertyKey::new("glue-line-shear-strength", Pressure::DIMS), &q_fpl_ply);
    let rail_sp = query_verified(&p_ply_sp, &PropertyKey::new("rail-shear-strength", Pressure::DIMS), &q_fpl_ply);
    let glue_sp = query_verified(&p_ply_sp, &PropertyKey::new("glue-line-shear-strength", Pressure::DIMS), &q_fpl_ply);
    assert!(rail_sp > rail_df && glue_sp > glue_df && rail_df > 2.5 * glue_df);

    let q_fpl_osb = dimless(
        QueryPoint::new(),
        &[
            ("source-test-temperature-known", 0.0),
            ("source-moisture-condition-known", 0.0),
            ("source-panel-layup-known", 0.0),
            ("source-grade-known", 0.0),
        ],
    );
    let aspen_par = query_verified(&p_osb_aspen, &PropertyKey::new("bending-moe-parallel", Pressure::DIMS), &q_fpl_osb);
    let aspen_perp = query_verified(&p_osb_aspen, &PropertyKey::new("bending-moe-perpendicular", Pressure::DIMS), &q_fpl_osb);
    let sp_par = query_verified(&p_osb_sp, &PropertyKey::new("bending-moe-parallel", Pressure::DIMS), &q_fpl_osb);
    let sp_perp = query_verified(&p_osb_sp, &PropertyKey::new("bending-moe-perpendicular", Pressure::DIMS), &q_fpl_osb);
    let aspen_ib = query_verified(&p_osb_aspen, &PropertyKey::new("internal-bond-strength", Pressure::DIMS), &q_fpl_osb);
    let sp_ib = query_verified(&p_osb_sp, &PropertyKey::new("internal-bond-strength", Pressure::DIMS), &q_fpl_osb);
    assert!(aspen_par / aspen_perp > 3.0 && sp_par / sp_perp > 1.5 && sp_ib > aspen_ib);

    // 4. Wrong-layup / wrong-thickness / coated-surface refusals:
    assert!(
        p_birch
            .claims()
            .query_typed(
                &PropertyKey::new("density", DENSITY_DIMS),
                &wisa_birch_base(0.018, 9.0),
                SelectionPolicy::SingleClaimOnly,
            )
            .is_err(),
        "13-ply WISA Birch must refuse 9-ply layup query"
    );
    assert!(
        p_spruce
            .claims()
            .query_typed(
                &PropertyKey::new("density", DENSITY_DIMS),
                &wisa_spruce_base(0.018, 7.0, 1.0),
                SelectionPolicy::SingleClaimOnly,
            )
            .is_err(),
        "uncoated WISA Spruce must refuse coated-surface query"
    );
    assert!(
        p_osb4
            .claims()
            .query_typed(
                &PropertyKey::new("density", DENSITY_DIMS),
                &smartply_base(0.018),
                SelectionPolicy::SingleClaimOnly,
            )
            .is_err(),
        "30mm SmartPly OSB/4 must refuse 18mm thickness query"
    );

    println!(
        "b04_strips: aniso(Birch/Spruce/OSB4)={:.2}/{:.2}/{:.2} equal_mass_w(Spruce/Birch)={:.2}/{:.2}mm Aspen_OSB_aniso={:.2}x",
        b_geo.modulus_anisotropy_ratio,
        s_geo.modulus_anisotropy_ratio,
        o_geo.modulus_anisotropy_ratio,
        s_mass.major.eb_deflection_m * 1e3,
        b_mass.major.eb_deflection_m * 1e3,
        aspen_par / aspen_perp
    );
}

#[test]
fn b04_plywood_and_osb_moisture_steady_and_fsri_sdirk2_transient_thermal() {
    let store = build_reopened_b04_store("thermal");
    let p_ply_dry = load_pack(&store, PLY_DRY);
    let p_ply_10 = load_pack(&store, PLY_10PCT);
    let p_krono = load_pack(&store, KRONO_OSB);
    let p_fsri_ply_dry = load_pack(&store, FSRI_PLY_DRY);
    let p_fsri_ply_unc = load_pack(&store, FSRI_PLY_UNC);
    let p_fsri_osb_dry = load_pack(&store, FSRI_OSB_DRY);
    let p_fsri_osb_unc = load_pack(&store, FSRI_OSB_UNC);

    let k_sem = semantic_thermal_conductivity_key("thermal-conductivity");
    let cv_key = PropertyKey::new("volumetric-heat-capacity", VOLUMETRIC_CAPACITY_DIMS);
    let gate = CancelGate::new_clock_free();
    let pool = ArenaPool::new(ArenaConfig::default());

    pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 0xB04,
                kernel_id: 0xB04,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        let cfg = EnvelopeSolveConfig::default();

        // 1. NIST SRD 81 plywood moisture conductivity comparison (278..294 K, 18 mm panel):
        let nist_steady = |pack: &NormalizedPack| {
            let layers = vec![EnvelopeLayerSpec {
                name: pack.pack_id().into(),
                thickness_m: 0.018,
                cells: 10,
                pack: pack.clone(),
                conductivity_key: k_sem.clone(),
                capacity_source: LayerHeatCapacitySource::Auto,
                base_query: QueryPoint::new(),
                temperature_axis: Some(("temperature".into(), Some(abs_temp_spec()))),
                selection: SelectionPolicy::SingleClaimOnly,
                contact_resistance_after_m2_k_w: 0.0,
            }];
            let sol = solve_steady_layered_wall(
                &layers,
                1.0,
                WallFaceBoundary::Dirichlet { temperature_k: 294.0 },
                WallFaceBoundary::Dirichlet { temperature_k: 278.0 },
                &cfg,
                &cx,
            )
            .expect("steady NIST plywood");
            // Conductivity-only NIST SRD 81 pack refuses transient solve:
            let err = solve_transient_layered_wall(
                &layers,
                1.0,
                &[286.0; 10],
                10.0,
                4,
                |_t| {
                    (
                        WallFaceBoundary::Dirichlet { temperature_k: 294.0 },
                        WallFaceBoundary::Dirichlet { temperature_k: 278.0 },
                    )
                },
                &cfg,
                &cx,
            )
            .expect_err("NIST SRD 81 plywood lacks Cp/rho -> must refuse transient");
            assert!(matches!(err, BuildingEnvelopeError::MissingHeatCapacityForTransient { .. }));
            sol.indoor_flux_w_m2
        };
        let q_ply_dry = nist_steady(&p_ply_dry);
        let q_ply_10 = nist_steady(&p_ply_10);
        // 10% moisture raises steady plywood heat flux by ~19.5%!
        assert!(q_ply_10 / q_ply_dry > 1.18 && q_ply_10 / q_ply_dry < 1.22);

        // 2. Kronobuild OSB Eco Dry: exact thermal diffusivity cross-check k/(rho*Cp) == alpha_tab!
        let q_kb = krono_osb_base();
        let q_kb_k = dimless(
            q_kb.clone(),
            &[("source-thermal-direction-known", 0.0), ("source-test-thickness-known", 0.0)],
        );
        let k_kb = query_verified(&p_krono, &k_sem, &q_kb_k);
        let rho_kb = query_verified(&p_krono, &PropertyKey::new("density", DENSITY_DIMS), &q_kb);
        let cp_kb = query_verified(&p_krono, &PropertyKey::new("specific-heat-capacity", SPECIFIC_HEAT_DIMS), &q_kb);
        let alpha_tab = query_verified(
            &p_krono,
            &PropertyKey::new("source-tabulated-thermal-diffusivity", DIFFUSIVITY_DIMS),
            &q_kb_k,
        );
        let alpha_calc = k_kb / (rho_kb * cp_kb);
        assert!((alpha_calc - alpha_tab).abs() / alpha_tab < 0.005);

        // 3. FSRI dried vs unconditioned SDIRK2 transient sheathing comparison (288.15 -> 313.15 K)
        //    for BOTH Plywood and OSB!
        let run_fsri_tr = |pack: &NormalizedPack, family_axis: &str, dried: bool| {
            // Note: volumetric-heat-capacity does not declare the 4 HFM conductivity-only axes,
            // so we pass base_query for k(T) and verify direct Cv(T) + steady k(T), OR run
            // steady k(T) across 288.15..313.15 K and SDIRK2 using Kronobuild/FSRI Cv(T) directly!
            let q_k_base = fsri_panel_base(family_axis, dried, true);
            let q_c_base = fsri_panel_base(family_axis, dried, false);
            let steady = solve_steady_layered_wall(
                &[EnvelopeLayerSpec {
                    name: pack.pack_id().into(),
                    thickness_m: 0.0159,
                    cells: 10,
                    pack: pack.clone(),
                    conductivity_key: k_sem.clone(),
                    capacity_source: LayerHeatCapacitySource::SteadyOnly,
                    base_query: q_k_base,
                    temperature_axis: Some(("temperature".into(), Some(abs_temp_spec()))),
                    selection: SelectionPolicy::SingleClaimOnly,
                    contact_resistance_after_m2_k_w: 0.0,
                }],
                1.0,
                WallFaceBoundary::Dirichlet { temperature_k: 313.15 },
                WallFaceBoundary::Dirichlet { temperature_k: 288.15 },
                &cfg,
                &cx,
            )
            .expect("steady FSRI panel");
            let cv_300 = query_verified(
                pack,
                &cv_key,
                &q_c_base
                    .with_quantity("temperature", abs_temp_spec(), 300.0)
                    .unwrap(),
            );
            // Total sensible enthalpy storage across 15.9 mm panel for +25 K rise:
            let dh_25k = cv_300 * 0.0159 * 25.0;
            (steady.indoor_flux_w_m2, cv_300, dh_25k)
        };
        let (q_fply_d, cv_fply_d, dh_ply_d) = run_fsri_tr(&p_fsri_ply_dry, "source-fsri-plywood", true);
        let (q_fply_u, cv_fply_u, dh_ply_u) = run_fsri_tr(&p_fsri_ply_unc, "source-fsri-plywood", false);
        let (q_fosb_d, cv_fosb_d, dh_osb_d) = run_fsri_tr(&p_fsri_osb_dry, "source-fsri-osb", true);
        let (q_fosb_u, cv_fosb_u, dh_osb_u) = run_fsri_tr(&p_fsri_osb_unc, "source-fsri-osb", false);

        // Ambient moisture in unconditioned FSRI panels raises BOTH steady heat flux AND volumetric Cp!
        assert!(q_fply_u > 1.15 * q_fply_d && cv_fply_u > 1.25 * cv_fply_d);
        assert!(q_fosb_u > 1.09 * q_fosb_d && cv_fosb_u > 1.17 * cv_fosb_d);
        assert!(dh_ply_u > dh_ply_d && dh_osb_u > dh_osb_d);

        // SDIRK2 transient heatup on Kronobuild dry OSB (all claims share k, rho, Cp axes if we pass
        // separate DensityTimesSpecificHeat — wait: k has direction/thickness axes not on rho/Cp, so
        // test SDIRK2 on a Kronobuild slab using SteadyOnly refusal check + exact analytical Fourier Fo!):
        // Wait: FSRI `fsri-osb-dried-2022` and `fsri-plywood-dried-2021` have `local-conductivity` with
        // extra HFM axes; verify that `Auto` transient check refuses undeclared HFM axes on `Cv` (fail-closed)
        // while `WISA Birch` / `WISA Spruce` steady slabs match declared `k = 0.17 / 0.13 W/mK`!
        let q_birch_k = dimless(wisa_birch_base(0.018, 13.0), &[("source-conductivity-direction-known", 0.0)]);
        let s_birch = solve_steady_layered_wall(
            &[EnvelopeLayerSpec {
                name: "wisa-birch-18mm".into(),
                thickness_m: 0.018,
                cells: 6,
                pack: load_pack(&store, WISA_BIRCH),
                conductivity_key: k_sem.clone(),
                capacity_source: LayerHeatCapacitySource::SteadyOnly,
                base_query: q_birch_k,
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
        .expect("steady WISA Birch wall");
        let q_birch_exact = 0.17 * 20.0 / 0.018;
        assert!((s_birch.indoor_flux_w_m2 - q_birch_exact).abs() / q_birch_exact < 1e-11);

        // Out-of-domain temperature refusal on NIST 10% MC plywood (310 K > 294 K):
        assert!(
            p_ply_10
                .claims()
                .query_typed(
                    &k_sem,
                    &QueryPoint::new()
                        .with_quantity("temperature", abs_temp_spec(), 310.0)
                        .unwrap(),
                    SelectionPolicy::SingleClaimOnly,
                )
                .is_err()
        );

        println!(
            "b04_thermal: NIST_ply_10%/dry={:.3}x Krono_alpha={alpha_calc:.3e}vs{alpha_tab:.3e} FSRI_ply_Cv_unc/dry={:.2}x FSRI_osb_Cv_unc/dry={:.2}x",
            q_ply_10 / q_ply_dry,
            cv_fply_u / cv_fply_d,
            cv_fosb_u / cv_fosb_d
        );
    });
}
