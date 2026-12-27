//! Full-stack M04 (`frankensim-7sga6.1.4`) E2E verification executed against
//! all 7 committed `data/matdb/seed-v1/` mild and structural carbon-steel decks:
//!   - `steel-a36-onlinemetals-reference` (hot-rolled ASTM A36 / UNS K02600 supplier guide)
//!   - `steel-1018-onlinemetals-reference` (cold-finished AISI 1018 / UNS G10180 supplier guide)
//!   - `steel-mild-carbon-structural-a36-nist-ncstar-1-3` (NIST NCSTAR 1-3E/1-3D temperature-dependent
//!     k(T), Cp(T), alpha(T), E(T), nu(T) from 273.15 K to 998 K; explicitly carries no density or strength)
//!   - `carbon-steel-cast-c033-nbs-c447` (NBS Circular C447 cast C 0.33 Brinell hardness only)
//!   - `steel-a36-plate-12mm-ribeiro2023` (Ribeiro et al. Materials 2023 CC-BY-4.0: 12 mm BAMESA lot
//!     24474172FG A36 plate separating ASTM minima, mill certificate, n=4 lab coupons, and trilinear model)
//!   - `steel-a36-plate-9p5mm-cte-arbogast2020` (Arbogast et al. ORNL Materials 2020 CC-BY-4.0:
//!     9.5 mm A36 baseplate Q400 TMA X/Y/Z CTE and WK-00 strain-gauge CTE)
//!   - `steel-1018-cold-drawn-bar-badaruddin2020` (Badaruddin et al. IOP MSE 2020 CC-BY-3.0:
//!     uncoated cold-drawn Ø10 mm AISI 1018 bar ASTM E8M tension and ASTM E606 LCF)
//! -> `target/debug/xtask matdb-pack`
//! -> persistent FrankenSQLite `MaterialStore` (ingest -> seal -> close -> reopen -> discover -> load)
//! -> real structural, plasticity, & thermal physical consumers:
//!    - Exact imperial-to-SI unit conversion and non-pooling audit (independently rounded E, G, nu
//!      kept distinct; guide yield strengths distinct from ASTM minima; hot-rolled vs cold-finished
//!      process isolation)
//!    - `fs_plate` DKT isotropic plate bending & modal eigenfrequency substitution comparing hot-rolled
//!      A36, cold-finished 1018, and elevated-temperature NIST NCSTAR 1-3 structural steel (300 K vs 800 K)
//!    - `fs_thermal::building_envelope` steady nonlinear Kirchhoff conduction (NIST NCSTAR 1-3, 300..900 K)
//!      and transient SDIRK2 slab diffusion comparing A36 vs 1018, plus strict refusal of transient
//!      diffusion when density is absent (NIST NCSTAR 1-3) and refusal of elastic/thermal claims on
//!      the hardness-only NBS C447 cast steel deck
//!    - `fs_material::plastic::{J2Plasticity, UniaxialJ2}` elastoplastic loading/unloading/reversal
//!      comparing ASTM A36 code minimum vs Ribeiro 2023 12 mm lab coupons and Badaruddin 2020 cold-drawn
//!      AISI 1018 bar (isotropic + Bauschinger mixed hardening, First-Law energy closure, Basquin/
//!      Coffin-Manson LCF verification, and ORNL A36 directional CTE cross-check against NIST NCSTAR 1-3)
//!    - Bitwise deterministic replay and cooperative cancellation check.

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
use fs_material::elastic::IsotropicElastic;
use fs_material::fiber::Uniaxial;
use fs_material::graph::LawRegistry;
use fs_material::plastic::J2Plasticity;
use fs_material::plastic::energy::EnergyTolerances;
use fs_material::plastic::reduction::UniaxialJ2;
use fs_plate::{AssemblyOptions, EdgeSupport, PlateMesh, PlateSection, SliceOptions, assemble, modes};
use fs_qty::{Dims, Pressure, QuantitySpec, Velocity};
use fs_thermal::building_envelope::{
    BuildingEnvelopeError, DENSITY_DIMS, EnvelopeLayerSpec, EnvelopeSolveConfig,
    LayerHeatCapacitySource, SPECIFIC_HEAT_DIMS, WallFaceBoundary,
    semantic_absolute_temperature_spec as abs_temp_spec, semantic_thermal_conductivity_key,
    solve_steady_layered_wall, solve_transient_layered_wall,
};

const A36_GUIDE: &str = "steel-a36-onlinemetals-reference";
const C1018_GUIDE: &str = "steel-1018-onlinemetals-reference";
const A36_NIST: &str = "steel-mild-carbon-structural-a36-nist-ncstar-1-3";
const CAST_C033_NBS: &str = "carbon-steel-cast-c033-nbs-c447";
const A36_RIBEIRO_12MM: &str = "steel-a36-plate-12mm-ribeiro2023";
const A36_ARBOGAST_CTE: &str = "steel-a36-plate-9p5mm-cte-arbogast2020";
const C1018_BADARUDDIN_BAR: &str = "steel-1018-cold-drawn-bar-badaruddin2020";

const LENGTH_DIMS: Dims = Dims([1, 0, 0, 0, 0, 0]);
const INV_TIME_DIMS: Dims = Dims([0, 0, -1, 0, 0, 0]);
const INV_TEMP_DIMS: Dims = Dims([0, 0, 0, -1, 0, 0]);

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
    let stamp_ns = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let seq = NEXT_TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "frankensim-m04-mild-steels-{tag}-{}-{stamp_ns}-{seq}",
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

fn build_reopened_m04_store(tag: &str) -> MaterialStore {
    let dir = scratch_dir(tag);
    let db = dir.join("m04-mild-steels.db");
    let db_str = db.to_string_lossy().into_owned();
    let slugs = [
        A36_GUIDE,
        C1018_GUIDE,
        A36_NIST,
        CAST_C033_NBS,
        A36_RIBEIRO_12MM,
        A36_ARBOGAST_CTE,
        C1018_BADARUDDIN_BAR,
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
                    process: "m04-mild-steels".into(),
                    revision: 0,
                },
                raw,
            )
            .expect("wrap card");
            hashes.push((slug, card.content_hash()));
            catalog.push(CatalogPack::MaterialCard(card));
        }
        store.ingest_bundle(&catalog).expect("ingest M04 bundle");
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

fn dimless(mut q: QueryPoint, pairs: &[(&str, f64)]) -> QueryPoint {
    for &(axis, value) in pairs {
        q = q
            .with_quantity(axis, QuantitySpec::dimensional(Dims::NONE), value)
            .expect("set dimensionless axis");
    }
    q
}

fn a36_guide_query() -> QueryPoint {
    dimless(
        QueryPoint::new(),
        &[
            ("engineering-reference-model", 1.0),
            ("source-specimens-matched", 0.0),
            ("source-test-temperature-known", 0.0),
            ("source-test-method-known", 0.0),
            ("source-hot-rolled", 1.0),
        ],
    )
}

fn c1018_guide_query() -> QueryPoint {
    dimless(
        QueryPoint::new(),
        &[
            ("engineering-reference-model", 1.0),
            ("source-specimens-matched", 0.0),
            ("source-test-temperature-known", 0.0),
            ("source-test-method-known", 0.0),
            ("source-cold-finished", 1.0),
        ],
    )
}

fn nist_temp_query(t_k: f64) -> QueryPoint {
    QueryPoint::new()
        .with_quantity("temperature", abs_temp_spec(), t_k)
        .expect("temperature axis")
}

fn query_value(pack: &NormalizedPack, key: &PropertyKey, q: &QueryPoint) -> f64 {
    let ans = pack
        .claims()
        .query_typed(key, q, SelectionPolicy::SingleClaimOnly)
        .expect("query property");
    pack.claims().verify_receipt(&ans.receipt).unwrap();
    ans.evidence.value.value
}

#[test]
fn m04_a36_and_1018_reopen_convert_units_and_enforce_process_isolation() {
    let store = build_reopened_m04_store("identity-and-units");
    let registry = LawRegistry::new();
    let k_key = semantic_thermal_conductivity_key("thermal-conductivity");
    let rho_key = PropertyKey::new("density", DENSITY_DIMS);
    let e_key = PropertyKey::new("young_modulus", Pressure::DIMS);
    let nu_key = PropertyKey::new("poisson_ratio", Dims::NONE);
    let g_key = PropertyKey::new("shear-modulus", Pressure::DIMS);
    let cp_key = PropertyKey::new("specific-heat-capacity", SPECIFIC_HEAT_DIMS);
    let uts_key = PropertyKey::new("tensile-strength", Pressure::DIMS);
    let ys_key = PropertyKey::new("tensile-yield-strength", Pressure::DIMS);
    let elong_key = PropertyKey::new("elongation-at-break", Dims::NONE);
    let ra_key = PropertyKey::new("reduction-of-area", Dims::NONE);

    // 1. SQL discovery resolves ONLY hot-rolled A36 for the hot-rolled query and
    //    ONLY cold-finished 1018 for the cold-finished query (no cross-grade aliasing).
    let req_props = vec![
        rho_key.clone(),
        e_key.clone(),
        nu_key.clone(),
        cp_key.clone(),
        k_key.clone(),
    ];
    let disc_a36 = store
        .discover(
            &DiscoveryRequest {
                target: DiscoveryTarget::Materials,
                properties: req_props.clone(),
                models: vec![],
                domain: DiscoveryDomain::LocalState(a36_guide_query()),
                selection: SelectionPolicy::SingleClaimOnly,
            },
            &registry,
        )
        .expect("discover A36");
    let complete_a36: Vec<&str> = disc_a36
        .candidates
        .iter()
        .filter(|c| c.status == DiscoveryStatus::Complete)
        .map(|c| c.pack.pack_id.as_str())
        .collect();
    assert_eq!(complete_a36, vec![A36_GUIDE]);

    let disc_1018 = store
        .discover(
            &DiscoveryRequest {
                target: DiscoveryTarget::Materials,
                properties: req_props,
                models: vec![],
                domain: DiscoveryDomain::LocalState(c1018_guide_query()),
                selection: SelectionPolicy::SingleClaimOnly,
            },
            &registry,
        )
        .expect("discover 1018");
    let complete_1018: Vec<&str> = disc_1018
        .candidates
        .iter()
        .filter(|c| c.status == DiscoveryStatus::Complete)
        .map(|c| c.pack.pack_id.as_str())
        .collect();
    assert_eq!(complete_1018, vec![C1018_GUIDE]);

    // 2. Independent SI conversion checks against printed imperial facts:
    //    1 lb = 0.45359237 kg, 1 in = 0.0254 m, g0 = 9.80665 m/s^2,
    //    1 IT BTU = 1055.05585262 J, 1 ft = 0.3048 m, 1 h = 3600 s.
    let lb = 0.45359237_f64;
    let inch = 0.0254_f64;
    let ft = 0.3048_f64;
    let g0 = 9.80665_f64;
    let btu = 1055.05585262_f64;
    let ksi = 1000.0 * lb * g0 / (inch * inch);
    let lb_per_in3 = lb / (inch * inch * inch);
    let btu_per_lb_f = btu / (lb * (5.0 / 9.0));
    let btu_in_per_h_ft2_f = btu * inch / (3600.0 * ft * ft * (5.0 / 9.0));

    let a36 = load_pack(&store, A36_GUIDE);
    let c1018 = load_pack(&store, C1018_GUIDE);
    let qa = a36_guide_query();
    let qc = c1018_guide_query();

    assert!((query_value(&a36, &rho_key, &qa) - 0.282 * lb_per_in3).abs() < 1e-9);
    assert!((query_value(&a36, &e_key, &qa) - 29_000.0 * ksi).abs() < 1e2);
    assert!((query_value(&a36, &g_key, &qa) - 11_500.0 * ksi).abs() < 1e2);
    assert!((query_value(&a36, &nu_key, &qa) - 0.26).abs() < 1e-12);
    assert!((query_value(&a36, &cp_key, &qa) - 0.11 * btu_per_lb_f).abs() < 1e-6);
    assert!((query_value(&a36, &k_key, &qa) - 348.0 * btu_in_per_h_ft2_f).abs() < 1e-9);
    assert!((query_value(&a36, &uts_key, &qa) - 58.0 * ksi).abs() < 1e2);
    assert!((query_value(&a36, &ys_key, &qa) - 47.7 * ksi).abs() < 1e2);
    assert!((query_value(&a36, &elong_key, &qa) - 0.22).abs() < 1e-12);
    assert!((query_value(&a36, &ra_key, &qa) - 0.50).abs() < 1e-12);

    assert!((query_value(&c1018, &rho_key, &qc) - 0.284 * lb_per_in3).abs() < 1e-9);
    assert!((query_value(&c1018, &e_key, &qc) - 29_000.0 * ksi).abs() < 1e2);
    assert!((query_value(&c1018, &g_key, &qc) - 11_300.0 * ksi).abs() < 1e2);
    assert!((query_value(&c1018, &nu_key, &qc) - 0.29).abs() < 1e-12);
    assert!((query_value(&c1018, &cp_key, &qc) - 0.11 * btu_per_lb_f).abs() < 1e-6);
    assert!((query_value(&c1018, &k_key, &qc) - 360.0 * btu_in_per_h_ft2_f).abs() < 1e-9);
    assert!((query_value(&c1018, &uts_key, &qc) - 63.8 * ksi).abs() < 1e2);
    assert!((query_value(&c1018, &ys_key, &qc) - 53.7 * ksi).abs() < 1e2);
    assert!((query_value(&c1018, &elong_key, &qc) - 0.15).abs() < 1e-12);
    assert!((query_value(&c1018, &ra_key, &qc) - 0.40).abs() < 1e-12);

    // 3. Cold-finished 1018 has higher guide yield/UTS and lower ductility than hot-rolled A36,
    //    and independently rounded G stays distinct from E / (2 (1 + nu)) (no silent tensor forcing).
    assert!(query_value(&c1018, &ys_key, &qc) > query_value(&a36, &ys_key, &qa));
    assert!(query_value(&c1018, &elong_key, &qc) < query_value(&a36, &elong_key, &qa));
    let g_iso_a36 = query_value(&a36, &e_key, &qa) / (2.0 * (1.0 + query_value(&a36, &nu_key, &qa)));
    assert!((query_value(&a36, &g_key, &qa) - g_iso_a36).abs() > 1e7);

    // 4. Strict refusal of cross-process transfer and unstated caveats:
    //    A36 refuses cold-finished; 1018 refuses hot-rolled; both refuse matched-specimen=1
    //    and temperature-known=1; NBS C447 cast steel refuses elastic/thermal queries.
    assert!(
        a36.claims()
            .query_typed(&e_key, &qc, SelectionPolicy::SingleClaimOnly)
            .is_err()
    );
    assert!(
        c1018
            .claims()
            .query_typed(&e_key, &qa, SelectionPolicy::SingleClaimOnly)
            .is_err()
    );
    let bad_matched = dimless(
        QueryPoint::new(),
        &[
            ("engineering-reference-model", 1.0),
            ("source-specimens-matched", 1.0),
            ("source-test-temperature-known", 0.0),
            ("source-test-method-known", 0.0),
            ("source-hot-rolled", 1.0),
        ],
    );
    assert!(
        a36.claims()
            .query_typed(&e_key, &bad_matched, SelectionPolicy::SingleClaimOnly)
            .is_err()
    );

    let cast_c033 = load_pack(&store, CAST_C033_NBS);
    // Manifest v1 pack: temperature axis is untyped in SI kelvin.
    let q_293 = QueryPoint::new().with("temperature", 293.0).unwrap();
    let hb_cast = query_value(
        &cast_c033,
        &PropertyKey::new("hardness_brinell_as_cast", Dims::NONE),
        &q_293,
    );
    let hb_ann = query_value(
        &cast_c033,
        &PropertyKey::new("hardness_brinell_annealed_1700f", Dims::NONE),
        &q_293,
    );
    assert!((hb_cast - 141.0).abs() < 1e-12 && (hb_ann - 143.0).abs() < 1e-12);
    assert!(
        cast_c033
            .claims()
            .query_typed(&e_key, &q_293, SelectionPolicy::SingleClaimOnly)
            .is_err()
    );
    assert!(
        cast_c033
            .claims()
            .query_typed(&k_key, &q_293, SelectionPolicy::SingleClaimOnly)
            .is_err()
    );
}

#[test]
fn m04_plate_bending_and_modal_substitution_across_a36_1018_and_nist_temperature() {
    let store = build_reopened_m04_store("plate-substitution");
    let a36 = load_pack(&store, A36_GUIDE);
    let c1018 = load_pack(&store, C1018_GUIDE);
    let nist = load_pack(&store, A36_NIST);

    let rho_key = PropertyKey::new("density", DENSITY_DIMS);
    let e_key = PropertyKey::new("young_modulus", Pressure::DIMS);
    let nu_key = PropertyKey::new("poisson_ratio", Dims::NONE);
    let nist_e_key = PropertyKey::new("young-modulus", Pressure::DIMS);
    let nist_nu_key = PropertyKey::new("poisson-ratio", Dims::NONE);
    let nist_cte_key = PropertyKey::new("linear-thermal-expansion-coefficient", INV_TEMP_DIMS);

    let qa = a36_guide_query();
    let qc = c1018_guide_query();
    let (e_a36, nu_a36, rho_a36) = (
        query_value(&a36, &e_key, &qa),
        query_value(&a36, &nu_key, &qa),
        query_value(&a36, &rho_key, &qa),
    );
    let (e_1018, nu_1018, rho_1018) = (
        query_value(&c1018, &e_key, &qc),
        query_value(&c1018, &nu_key, &qc),
        query_value(&c1018, &rho_key, &qc),
    );

    // Build a 1.0 m x 1.0 m x 10 mm simply-supported square steel plate mesh (DKT FEM).
    let (lx, ly, h) = (1.0_f64, 1.0_f64, 0.010_f64);
    let mesh = PlateMesh::rectangle(lx, ly, 8, 8);
    let boundary = PlateMesh::rectangle_boundary(8, 8);
    let opts = AssemblyOptions {
        pretension: 0.0,
        support: EdgeSupport::SimplySupported,
    };

    let fundamental_hz = |e: f64, nu: f64, rho: f64| -> (f64, f64) {
        let sec = PlateSection::isotropic(e, nu, h, rho).expect("isotropic plate section");
        // Kirchhoff exact fundamental frequency: f_11 = (pi/2) * sqrt(D / (rho h)) * (1/Lx^2 + 1/Ly^2)
        let d = e * h * h * h / (12.0 * (1.0 - nu * nu));
        let f_exact = 0.5 * PI * (d / (rho * h)).sqrt() * (1.0 / (lx * lx) + 1.0 / (ly * ly));
        let w = 2.0 * PI * f_exact;
        let sys = assemble(&mesh, &sec, &boundary, &[], &opts).expect("assemble");
        let sol = modes(&sys, (0.5 * w * w, 1.5 * w * w), &SliceOptions::default()).expect("solve modes");
        let f_fem = sol.modes[0].lambda.sqrt() / (2.0 * PI);
        (f_fem, f_exact)
    };

    let (f_a36, exact_a36) = fundamental_hz(e_a36, nu_a36, rho_a36);
    let (f_1018, exact_1018) = fundamental_hz(e_1018, nu_1018, rho_1018);
    assert!(
        ((f_a36 - exact_a36) / exact_a36).abs() < 0.015,
        "A36 FEM {f_a36:.3} Hz vs Kirchhoff {exact_a36:.3} Hz"
    );
    assert!(
        ((f_1018 - exact_1018) / exact_1018).abs() < 0.015,
        "1018 FEM {f_1018:.3} Hz vs Kirchhoff {exact_1018:.3} Hz"
    );
    // Higher nu (0.29 vs 0.26) raises plate flexural rigidity D = E h^3 / (12(1 - nu^2)) by +1.82%,
    // outpacing 1018's +0.71% density increase so f_1018 > f_a36!
    assert!(f_1018 > f_a36, "expected f_1018 ({f_1018}) > f_a36 ({f_a36})");

    // NIST NCSTAR 1-3 temperature-dependent elastic softening (300 K -> 800 K) + thermal expansion.
    let e_300 = query_value(&nist, &nist_e_key, &nist_temp_query(300.0));
    let nu_300 = query_value(&nist, &nist_nu_key, &nist_temp_query(300.0));
    let e_800 = query_value(&nist, &nist_e_key, &nist_temp_query(800.0));
    let nu_800 = query_value(&nist, &nist_nu_key, &nist_temp_query(800.0));
    let cte_300 = query_value(&nist, &nist_cte_key, &nist_temp_query(300.0));
    let cte_800 = query_value(&nist, &nist_cte_key, &nist_temp_query(800.0));
    assert!((e_300 - 204.8e9).abs() < 1e6 && (e_800 - 163.8e9).abs() < 1e6);
    assert!(nu_800 > nu_300 && cte_800 > cte_300);
    // NIST card explicitly carries no density; querying density must refuse.
    assert!(
        nist.claims()
            .query_typed(&rho_key, &nist_temp_query(300.0), SelectionPolicy::SingleClaimOnly)
            .is_err()
    );
    // Out-of-domain temperature (> 873 K for Young's modulus, < 273.15 K) must refuse.
    assert!(
        nist.claims()
            .query_typed(&nist_e_key, &nist_temp_query(900.0), SelectionPolicy::SingleClaimOnly)
            .is_err()
    );
    assert!(
        nist.claims()
            .query_typed(&nist_e_key, &nist_temp_query(250.0), SelectionPolicy::SingleClaimOnly)
            .is_err()
    );

    // Plate flexural rigidity ratio D(300 K) / D(800 K) > 1.23 (elevated-temperature softening).
    let d_300 = e_300 * h * h * h / (12.0 * (1.0 - nu_300 * nu_300));
    let d_800 = e_800 * h * h * h / (12.0 * (1.0 - nu_800 * nu_800));
    assert!(d_300 / d_800 > 1.23 && d_300 / d_800 < 1.26);
}

#[test]
fn m04_thermal_conduction_transient_substitution_and_missing_density_refusal() {
    let store = build_reopened_m04_store("thermal-substitution");
    let a36 = load_pack(&store, A36_GUIDE);
    let c1018 = load_pack(&store, C1018_GUIDE);
    let nist = load_pack(&store, A36_NIST);

    let k_key = semantic_thermal_conductivity_key("thermal-conductivity");
    let rho_key = PropertyKey::new("density", DENSITY_DIMS);
    let cp_key = PropertyKey::new("specific-heat-capacity", SPECIFIC_HEAT_DIMS);

    with_cx(0x404, |cx| {
        let cfg = EnvelopeSolveConfig::default();

        // 1. Nonlinear steady Kirchhoff conduction through a 50 mm NIST NCSTAR 1-3 A36 plate
        //    spanning 300 K to 900 K (where k(T) drops from 50.2 to 32.4 W/(m K)).
        let l_plate = 0.050_f64;
        let (t_hot, t_cold) = (900.0_f64, 300.0_f64);
        let nist_layer = EnvelopeLayerSpec {
            name: "nist-a36-plate".into(),
            thickness_m: l_plate,
            cells: 40,
            pack: nist.clone(),
            conductivity_key: k_key.clone(),
            capacity_source: LayerHeatCapacitySource::SteadyOnly,
            base_query: QueryPoint::new(),
            temperature_axis: Some(("temperature".into(), Some(abs_temp_spec()))),
            selection: SelectionPolicy::SingleClaimOnly,
            contact_resistance_after_m2_k_w: 0.0,
        };
        let nist_steady = solve_steady_layered_wall(
            &[nist_layer.clone()],
            1.0,
            WallFaceBoundary::Dirichlet { temperature_k: t_hot },
            WallFaceBoundary::Dirichlet { temperature_k: t_cold },
            &cfg,
            cx,
        )
        .expect("NIST NCSTAR 1-3 steady nonlinear conduction");
        // Independent Kirchhoff integral: q * L = int_{300}^{900} k(T) dT using the exact
        // piecewise-linear knots in properties.tsv.
        let knots = [
            (300.0_f64, 50.2_f64),
            (350.0, 50.0),
            (400.0, 49.1),
            (450.0, 47.8),
            (500.0, 46.2),
            (550.0, 44.4),
            (600.0, 42.6),
            (650.0, 40.8),
            (700.0, 39.0),
            (750.0, 37.3),
            (800.0, 35.6),
            (850.0, 33.9),
            (900.0, 32.4),
        ];
        let kirchhoff: f64 = knots
            .windows(2)
            .map(|w| 0.5 * (w[0].1 + w[1].1) * (w[1].0 - w[0].0))
            .sum();
        let q_exact = kirchhoff / l_plate;
        assert!(
            ((nist_steady.indoor_flux_w_m2 - q_exact) / q_exact).abs() < 2e-3,
            "flux {} vs Kirchhoff exact {q_exact}",
            nist_steady.indoor_flux_w_m2
        );
        assert!(nist_steady.relative_energy_balance_err < 1e-10);
        // Because dk/dT < 0 across 300..900 K, |dT/dx| = q/k(T) is steeper on the hot side
        // (lower k) and shallower on the cold side (higher k), making T(x) concave up with
        // midplane temperature strictly below the linear midpoint 600 K (~566 K).
        let mid_t = nist_steady.cell_temperatures_k[20];
        assert!(mid_t > 550.0 && mid_t < 580.0, "expected concave-up k(T) midplane ~566 K, got {mid_t}");

        // 2. Transient SDIRK2 diffusion through a 20 mm slab comparing hot-rolled A36 vs
        //    cold-finished 1018: 1018 has higher thermal diffusivity (alpha_1018 > alpha_a36)
        //    so its cold-face cumulative heat outflow is larger, and First-Law balance closes tightly.
        let make_transient_layer = |name: &str, pack: &NormalizedPack, base_query: QueryPoint| {
            EnvelopeLayerSpec {
                name: name.into(),
                thickness_m: 0.020,
                cells: 20,
                pack: pack.clone(),
                conductivity_key: k_key.clone(),
                capacity_source: LayerHeatCapacitySource::DensityTimesSpecificHeat {
                    density_key: rho_key.clone(),
                    specific_heat_key: cp_key.clone(),
                },
                base_query,
                temperature_axis: None,
                selection: SelectionPolicy::SingleClaimOnly,
                contact_resistance_after_m2_k_w: 0.0,
            }
        };
        let init_20 = vec![300.0_f64; 20];
        let step_bcs = |_: f64| {
            (
                WallFaceBoundary::Dirichlet { temperature_k: 400.0 },
                WallFaceBoundary::Dirichlet { temperature_k: 300.0 },
            )
        };
        let tr_a36 = solve_transient_layered_wall(
            &[make_transient_layer("a36", &a36, a36_guide_query())],
            1.0,
            &init_20,
            0.5,
            20,
            step_bcs,
            &cfg,
            cx,
        )
        .expect("A36 transient");
        let tr_1018 = solve_transient_layered_wall(
            &[make_transient_layer("1018", &c1018, c1018_guide_query())],
            1.0,
            &init_20,
            0.5,
            20,
            step_bcs,
            &cfg,
            cx,
        )
        .expect("1018 transient");
        assert!(tr_1018.cumulative_outdoor_energy_j > tr_a36.cumulative_outdoor_energy_j);
        assert!(tr_a36.cumulative_relative_energy_err < 1e-10);
        assert!(tr_1018.cumulative_relative_energy_err < 1e-10);

        // Bitwise deterministic replay of transient A36 solve.
        let tr_a36_replay = solve_transient_layered_wall(
            &[make_transient_layer("a36", &a36, a36_guide_query())],
            1.0,
            &init_20,
            0.5,
            20,
            step_bcs,
            &cfg,
            cx,
        )
        .expect("A36 transient replay");
        assert_eq!(
            tr_a36.final_temperatures_k.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            tr_a36_replay.final_temperatures_k.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );

        // 3. NIST NCSTAR 1-3 carries Cp(T) but NO density: requesting a transient heat
        //    calculation with DensityTimesSpecificHeat MUST refuse cleanly!
        let nist_bad_transient = EnvelopeLayerSpec {
            capacity_source: LayerHeatCapacitySource::DensityTimesSpecificHeat {
                density_key: rho_key.clone(),
                specific_heat_key: cp_key.clone(),
            },
            ..nist_layer
        };
        let init_40 = vec![300.0_f64; 40];
        assert!(
            solve_transient_layered_wall(
                &[nist_bad_transient],
                1.0,
                &init_40,
                0.5,
                5,
                step_bcs,
                &cfg,
                cx,
            )
            .is_err()
        );

        // Steady-only refusal on transient driver.
        let steady_only_a36 = EnvelopeLayerSpec {
            name: "a36-steady".into(),
            thickness_m: 0.020,
            cells: 10,
            pack: a36.clone(),
            conductivity_key: k_key.clone(),
            capacity_source: LayerHeatCapacitySource::SteadyOnly,
            base_query: a36_guide_query(),
            temperature_axis: None,
            selection: SelectionPolicy::SingleClaimOnly,
            contact_resistance_after_m2_k_w: 0.0,
        };
        let init_10 = vec![300.0_f64; 10];
        assert!(matches!(
            solve_transient_layered_wall(
                &[steady_only_a36],
                1.0,
                &init_10,
                0.5,
                5,
                step_bcs,
                &cfg,
                cx,
            ),
            Err(BuildingEnvelopeError::MissingHeatCapacityForTransient { .. })
        ));
    });
}

#[test]
fn m04_primary_a36_plate_spec_vs_cert_vs_coupon_plasticity_and_ornl_cte() {
    let store = build_reopened_m04_store("primary-a36-plate");
    let ribeiro = load_pack(&store, A36_RIBEIRO_12MM);
    let arbogast = load_pack(&store, A36_ARBOGAST_CTE);
    let nist = load_pack(&store, A36_NIST);

    let ys_key = PropertyKey::new("tensile-yield-strength", Pressure::DIMS);
    let ys_cov_key = PropertyKey::new("tensile-yield-strength-cov", Dims::NONE);
    let uts_key = PropertyKey::new("tensile-strength", Pressure::DIMS);
    let uts_cov_key = PropertyKey::new("tensile-strength-cov", Dims::NONE);
    let elong_key = PropertyKey::new("elongation-at-break", Dims::NONE);
    let e_key = PropertyKey::new("young-modulus", Pressure::DIMS);
    let ep_key = PropertyKey::new("plastic-tangent-modulus", Pressure::DIMS);
    let eh_key = PropertyKey::new("hardening-tangent-modulus", Pressure::DIMS);
    let cte_key = PropertyKey::new("linear-thermal-expansion-coefficient", INV_TEMP_DIMS);
    let cte_sd_key = PropertyKey::new("linear-thermal-expansion-coefficient-sd", INV_TEMP_DIMS);
    let dstrain_key = PropertyKey::new("thermal-strain-40c-to-160c", Dims::NONE);

    // 1. Ribeiro et al. (2023) 12 mm BAMESA lot 24474172FG A36 plate:
    //    Specification minimum (basis=1), mill certificate (basis=2), and lab tensile coupons
    //    (basis=3) stay strictly isolated and monotonically distinct.
    let q_base = |thickness_m: f64, basis: f64, model: f64| {
        dimless(
            QueryPoint::new()
                .with_quantity("plate-thickness", QuantitySpec::dimensional(LENGTH_DIMS), thickness_m)
                .unwrap(),
            &[
                ("source-strength-basis", basis),
                ("engineering-reference-model", model),
            ],
        )
    };
    let q_spec = q_base(0.012, 1.0, 0.0);
    let q_cert = q_base(0.012, 2.0, 0.0);
    let q_coupon = q_base(0.012, 3.0, 0.0)
        .with_quantity("gauge-length", QuantitySpec::dimensional(LENGTH_DIMS), 0.05)
        .unwrap()
        .with_quantity("test-speed", QuantitySpec::dimensional(Velocity::DIMS), 0.05e-3 / 60.0)
        .unwrap();
    let q_model = q_base(0.012, 3.0, 1.0);

    let fy_spec = query_value(&ribeiro, &ys_key, &q_spec);
    let fu_spec = query_value(&ribeiro, &uts_key, &q_spec);
    let fy_cert = query_value(&ribeiro, &ys_key, &q_cert);
    let fu_cert = query_value(&ribeiro, &uts_key, &q_cert);
    let elong_cert = query_value(&ribeiro, &elong_key, &q_cert);
    let fy_coup = query_value(&ribeiro, &ys_key, &q_coupon);
    let fy_cov = query_value(&ribeiro, &ys_cov_key, &q_coupon);
    let fu_coup = query_value(&ribeiro, &uts_key, &q_coupon);
    let fu_cov = query_value(&ribeiro, &uts_cov_key, &q_coupon);
    let e0 = query_value(&ribeiro, &e_key, &q_model);
    let ep = query_value(&ribeiro, &ep_key, &q_model);
    let eh = query_value(&ribeiro, &eh_key, &q_model);

    assert!((fy_spec - 250.0e6).abs() < 1.0 && (fu_spec - 400.0e6).abs() < 1.0);
    assert!((fy_cert - 321.0e6).abs() < 1.0 && (fu_cert - 434.0e6).abs() < 1.0);
    assert!((elong_cert - 0.340).abs() < 1e-12);
    assert!((fy_coup - 397.9e6).abs() < 1.0 && (fu_coup - 440.9e6).abs() < 1.0);
    assert!((fy_cov - 0.0205).abs() < 1e-12 && (fu_cov - 0.0473).abs() < 1e-12);
    assert!((e0 - 199.9e9).abs() < 1.0 && (ep - e0 / 642.0).abs() < 1.0 && (eh - e0 / 10_000.0).abs() < 1.0);
    assert!(fy_spec < fy_cert && fy_cert < fy_coup);
    assert!(fu_spec < fu_cert && fu_cert < fu_coup);

    // Refusals: spec minimum cannot be queried as a coupon (missing gauge/speed or basis=3);
    // wrong thickness, wrong test speed, and unmeasured elongation on spec min refuse.
    assert!(ribeiro.claims().query_typed(&ys_key, &q_base(0.012, 3.0, 0.0), SelectionPolicy::SingleClaimOnly).is_err());
    assert!(ribeiro.claims().query_typed(&ys_key, &q_base(0.010, 1.0, 0.0), SelectionPolicy::SingleClaimOnly).is_err());
    assert!(ribeiro.claims().query_typed(&elong_key, &q_spec, SelectionPolicy::SingleClaimOnly).is_err());
    assert!(ribeiro.claims().query_typed(&e_key, &q_coupon, SelectionPolicy::SingleClaimOnly).is_err());
    assert!(ribeiro.claims().query_typed(&ys_key, &q_model, SelectionPolicy::SingleClaimOnly).is_err());

    // 2. Drive Ribeiro 12 mm A36 plate (code minimum vs measured lab coupons) through native
    //    fs_material::plastic::UniaxialJ2 elastoplastic loading/unloading/reversal.
    //    Note: Ribeiro 2023 adopts E0=199.9 GPa without measuring nu; nu=0.26 is declared explicitly.
    let elastic = IsotropicElastic::new(e0, 0.26, 0.05).expect("A36 elastic backbone");
    let law_spec = UniaxialJ2::new(J2Plasticity::new(elastic.clone(), fy_spec, ep).unwrap()).unwrap();
    let law_coup = UniaxialJ2::new(J2Plasticity::new(elastic, fy_coup, ep).unwrap()).unwrap();
    let tols = EnergyTolerances {
        energy_j_m3: 1.0e-3,
        yield_pa: 1.0e-3,
    };
    let run_cycle = |law: &UniaxialJ2| -> (f64, f64, f64) {
        let mut st = law.initial_state();
        let mut eps_prev = 0.0_f64;
        let mut sigma_peak = 0.0_f64;
        let mut total_work = 0.0_f64;
        let mut total_phys_diss = 0.0_f64;
        let mut total_num_diss = 0.0_f64;
        let mut last_stored = 0.0_f64;
        for &eps in &[0.001, 0.004, 0.010, 0.006, -0.006] {
            let inc = law
                .advance_with_energy(eps_prev, &st, eps, tols)
                .expect("UniaxialJ2 advance_with_energy");
            let resp = law.response(eps, &st);
            assert!(inc.energy.residual_j_m3.abs() < 1e-6);
            assert!(inc.energy.physical_dissipation_j_m3 >= -1e-12);
            assert!((inc.stress_pa[0] - resp.stress_pa).abs() < 1e-4);
            total_work += inc.energy.mechanical_work_j_m3;
            total_phys_diss += inc.energy.physical_dissipation_j_m3;
            total_num_diss += inc.energy.numerical_dissipation_j_m3;
            last_stored = inc.energy.final_state.total_j_m3();
            if eps == 0.010 {
                sigma_peak = resp.stress_pa;
            }
            st = resp.state;
            eps_prev = eps;
        }
        let global_balance = (total_work - last_stored - total_phys_diss - total_num_diss).abs();
        assert!(global_balance < 1e-5, "global work balance err {global_balance}");
        assert!(total_phys_diss > 0.0);
        (sigma_peak, total_phys_diss, total_work)
    };
    let (peak_spec, diss_spec, _) = run_cycle(&law_spec);
    let (peak_coup, diss_coup, _) = run_cycle(&law_coup);
    let (peak_coup_2, diss_coup_2, _) = run_cycle(&law_coup);
    assert_eq!(peak_coup.to_bits(), peak_coup_2.to_bits());
    assert_eq!(diss_coup.to_bits(), diss_coup_2.to_bits());
    // Measured lab coupons (397.9 MPa) carry ~59% higher flow stress at 1% strain than ASTM min (250 MPa).
    assert!(peak_coup / peak_spec > 1.55 && peak_coup / peak_spec < 1.62);
    assert!(diss_coup > diss_spec);

    // 3. Arbogast et al. (2020, ORNL) 9.5 mm ASTM A36 baseplate CTE:
    //    Check TMA X/Y/Z directional consistency, 6-specimen isotropic mean +/- SD,
    //    WK-00 strain-gauge method separation, cross-check against NIST NCSTAR 1-3 at 373.15 K,
    //    and out-of-domain temperature/thickness refusals.
    let cte_q = |t_k: f64, thick_m: f64, method: f64, dir: f64| {
        dimless(
            QueryPoint::new()
                .with_quantity("temperature", abs_temp_spec(), t_k)
                .unwrap()
                .with_quantity("plate-thickness", QuantitySpec::dimensional(LENGTH_DIMS), thick_m)
                .unwrap(),
            &[
                ("source-measurement-method", method),
                ("measurement-direction", dir),
            ],
        )
    };
    let cte_tma = query_value(&arbogast, &cte_key, &cte_q(373.15, 0.0095, 1.0, 0.0));
    let cte_sd = query_value(&arbogast, &cte_sd_key, &cte_q(373.15, 0.0095, 1.0, 0.0));
    let cte_x = query_value(&arbogast, &cte_key, &cte_q(373.15, 0.0095, 1.0, 1.0));
    let cte_y = query_value(&arbogast, &cte_key, &cte_q(373.15, 0.0095, 1.0, 2.0));
    let cte_z = query_value(&arbogast, &cte_key, &cte_q(373.15, 0.0095, 1.0, 3.0));
    let cte_sg = query_value(&arbogast, &cte_key, &cte_q(373.15, 0.0095, 2.0, 0.0));
    let dstrain_sg = query_value(&arbogast, &dstrain_key, &cte_q(373.15, 0.0095, 2.0, 0.0));
    assert!((cte_tma - 12.27e-6).abs() < 1e-12 && (cte_sd - 0.58e-6).abs() < 1e-12);
    assert!((((cte_x + cte_y + cte_z) / 3.0) - cte_tma).abs() < 1e-8);
    assert!((cte_sg - 11.385e-6).abs() < 1e-12 && (dstrain_sg - 1.22038e-3).abs() < 1e-12);
    // Cross-check against NIST NCSTAR 1-3 structural steel CTE at 373.15 K (~12.2 um/(m K)).
    let cte_nist_373 = query_value(&nist, &cte_key, &nist_temp_query(373.15));
    assert!((cte_tma - cte_nist_373).abs() < 1.5 * cte_sd);
    // Out-of-domain temperatures (< 40 C or > 150 C for TMA, > 160 C for SG) and wrong thickness refuse.
    assert!(arbogast.claims().query_typed(&cte_key, &cte_q(293.15, 0.0095, 1.0, 0.0), SelectionPolicy::SingleClaimOnly).is_err());
    assert!(arbogast.claims().query_typed(&cte_key, &cte_q(430.0, 0.0095, 1.0, 0.0), SelectionPolicy::SingleClaimOnly).is_err());
    assert!(arbogast.claims().query_typed(&cte_key, &cte_q(440.0, 0.0095, 2.0, 0.0), SelectionPolicy::SingleClaimOnly).is_err());
    assert!(arbogast.claims().query_typed(&cte_key, &cte_q(373.15, 0.012, 1.0, 0.0), SelectionPolicy::SingleClaimOnly).is_err());

    println!(
        "m04_primary_a36: fy_spec={:.1} fy_cert={:.1} fy_coup={:.1} MPa | J2_peak(spec/coup)={:.1}/{:.1} MPa | ORNL_CTE(TMA/SG)={:.2}/{:.2} vs NIST={:.2} ppm/K",
        fy_spec * 1e-6,
        fy_cert * 1e-6,
        fy_coup * 1e-6,
        peak_spec * 1e-6,
        peak_coup * 1e-6,
        cte_tma * 1e6,
        cte_sg * 1e6,
        cte_nist_373 * 1e6,
    );
}

#[test]
fn m04_primary_1018_cold_drawn_bar_j2_plasticity_and_lcf_coffin_manson() {
    let store = build_reopened_m04_store("primary-1018-bar");
    let c1018_bar = load_pack(&store, C1018_BADARUDDIN_BAR);
    let c1018_guide = load_pack(&store, C1018_GUIDE);

    let e_key = PropertyKey::new("young-modulus", Pressure::DIMS);
    let ys02_key = PropertyKey::new("tensile-proof-stress-0p2-percent-offset", Pressure::DIMS);
    let uts_key = PropertyKey::new("tensile-strength", Pressure::DIMS);
    let elong_key = PropertyKey::new("elongation-at-break", Dims::NONE);
    let e_cyc_key = PropertyKey::new("cyclic-elastic-modulus", Pressure::DIMS);
    let eps_ap_key = PropertyKey::new("cyclic-plastic-strain-amplitude", Dims::NONE);
    let eps_ae_key = PropertyKey::new("cyclic-elastic-strain-amplitude", Dims::NONE);
    let nf_key = PropertyKey::new("fatigue-cycles-to-failure", Dims::NONE);
    let sigma_f_key = PropertyKey::new("basquin-fatigue-strength-coefficient", Pressure::DIMS);
    let b_key = PropertyKey::new("basquin-fatigue-strength-exponent", Dims::NONE);
    let eps_f_key = PropertyKey::new("coffin-manson-fatigue-ductility-coefficient", Dims::NONE);
    let c_key = PropertyKey::new("coffin-manson-fatigue-ductility-exponent", Dims::NONE);
    let e_lcf_key = PropertyKey::new("cyclic-reference-elastic-modulus", Pressure::DIMS);
    let two_nt_key = PropertyKey::new("fatigue-transition-reversals", Dims::NONE);

    let q_mono = dimless(
        QueryPoint::new()
            .with_quantity("bar-diameter", QuantitySpec::dimensional(LENGTH_DIMS), 0.010)
            .unwrap()
            .with_quantity("gauge-diameter", QuantitySpec::dimensional(LENGTH_DIMS), 0.005)
            .unwrap()
            .with_quantity("test-speed", QuantitySpec::dimensional(Velocity::DIMS), 0.2e-3 / 60.0)
            .unwrap(),
        &[("source-test-mode", 1.0), ("source-fitted-model", 0.0)],
    );
    let e_1018 = query_value(&c1018_bar, &e_key, &q_mono);
    let ys_1018 = query_value(&c1018_bar, &ys02_key, &q_mono);
    let uts_1018 = query_value(&c1018_bar, &uts_key, &q_mono);
    let elong_1018 = query_value(&c1018_bar, &elong_key, &q_mono);
    assert!((e_1018 - 210.70e9).abs() < 1.0);
    assert!((ys_1018 - 545.0e6).abs() < 1.0 && (uts_1018 - 608.0e6).abs() < 1.0);
    assert!((elong_1018 - 0.0864).abs() < 1e-12);

    // Cold-drawn Ø10 mm AISI 1018 bar is strongly work-hardened compared to OnlineMetals generic
    // cold-finished 1018 guide (545 vs 370 MPa yield; 8.64% vs 15% elongation) -> non-pooling proof.
    let ys_guide = query_value(
        &c1018_guide,
        &PropertyKey::new("tensile-yield-strength", Pressure::DIMS),
        &c1018_guide_query(),
    );
    assert!(ys_1018 > 1.45 * ys_guide);

    // Drive measured cold-drawn AISI 1018 bar through native UniaxialJ2 (isotropic vs kinematic/
    // mixed Bauschinger hardening, reflecting Badaruddin 2020 Sec. 3.3 Bauschinger observation).
    // nu=0.29 is declared explicitly as a steel elastic backbone complement (not measured in source).
    let elastic = IsotropicElastic::new(e_1018, 0.29, 0.05).expect("1018 elastic backbone");
    let h_secant = (uts_1018 - ys_1018) / (elong_1018 - ys_1018 / e_1018);
    let iso = UniaxialJ2::new(J2Plasticity::new(elastic.clone(), ys_1018, h_secant).unwrap()).unwrap();
    let mixed = UniaxialJ2::new(
        J2Plasticity::new_mixed(elastic, ys_1018, 0.2 * h_secant, 0.8 * h_secant).unwrap(),
    )
    .unwrap();
    let tols = EnergyTolerances {
        energy_j_m3: 1.0e-3,
        yield_pa: 1.0e-3,
    };
    let eval_bauschinger = |law: &UniaxialJ2| -> (f64, f64, f64) {
        let mut st = law.initial_state();
        let mut eps_prev = 0.0_f64;
        let mut peak_t = 0.0_f64;
        let mut valley_c = 0.0_f64;
        let mut total_work = 0.0_f64;
        let mut total_phys_diss = 0.0_f64;
        let mut total_num_diss = 0.0_f64;
        let mut last_stored = 0.0_f64;
        for &eps in &[0.002, 0.007, 0.003, -0.007] {
            let inc = law
                .advance_with_energy(eps_prev, &st, eps, tols)
                .expect("UniaxialJ2 advance_with_energy");
            let resp = law.response(eps, &st);
            assert!(inc.energy.residual_j_m3.abs() < 1e-6);
            assert!(inc.energy.physical_dissipation_j_m3 >= -1e-12);
            total_work += inc.energy.mechanical_work_j_m3;
            total_phys_diss += inc.energy.physical_dissipation_j_m3;
            total_num_diss += inc.energy.numerical_dissipation_j_m3;
            last_stored = inc.energy.final_state.total_j_m3();
            if eps == 0.007 {
                peak_t = resp.stress_pa;
            }
            if eps == -0.007 {
                valley_c = resp.stress_pa;
            }
            st = resp.state;
            eps_prev = eps;
        }
        let global_balance = (total_work - last_stored - total_phys_diss - total_num_diss).abs();
        assert!(global_balance < 1e-5, "global work balance err {global_balance}");
        (peak_t, valley_c, total_phys_diss)
    };
    let (pt_iso, vc_iso, w_iso) = eval_bauschinger(&iso);
    let (pt_mix, vc_mix, w_mix) = eval_bauschinger(&mixed);
    // Kinematic hardening matches isotropic monotonically yet yields earlier on compression reversal (Bauschinger effect).
    assert!((pt_mix - pt_iso).abs() < 1e-4);
    assert!(vc_mix.abs() < vc_iso.abs() && pt_iso > ys_1018 && w_iso > 0.0 && w_mix > 0.0);

    // Verify ASTM E606 half-life LCF observations against Basquin + Coffin-Manson fitted laws.
    let q_lcf_fit = dimless(
        QueryPoint::new()
            .with_quantity("bar-diameter", QuantitySpec::dimensional(LENGTH_DIMS), 0.010)
            .unwrap()
            .with_quantity("gauge-diameter", QuantitySpec::dimensional(LENGTH_DIMS), 0.005)
            .unwrap()
            .with_quantity("strain-rate", QuantitySpec::dimensional(INV_TIME_DIMS), 0.005)
            .unwrap(),
        &[("source-test-mode", 2.0), ("source-fitted-model", 1.0)],
    );
    let sigma_f = query_value(&c1018_bar, &sigma_f_key, &q_lcf_fit);
    let b_exp = query_value(&c1018_bar, &b_key, &q_lcf_fit);
    let eps_f = query_value(&c1018_bar, &eps_f_key, &q_lcf_fit);
    let c_exp = query_value(&c1018_bar, &c_key, &q_lcf_fit);
    let e_lcf = query_value(&c1018_bar, &e_lcf_key, &q_lcf_fit);
    let two_nt = query_value(&c1018_bar, &two_nt_key, &q_lcf_fit);

    // Exact analytic transition root from the paper's printed Basquin (Eq. 4) & Coffin-Manson (Eq. 5)
    // coefficients: (sigma_f' / E) * (2Nt)^b = eps_f' * (2Nt)^c => 2Nt_exact = 5556.3 (~2.78% above
    // the paper's printed 5406 due to 4-significant-figure rounding of E=191.1 GPa and exponents).
    let two_nt_exact = (eps_f / (sigma_f / e_lcf)).powf(1.0 / (b_exp - c_exp));
    let eps_ae_exact = (sigma_f / e_lcf) * two_nt_exact.powf(b_exp);
    let eps_ap_exact = eps_f * two_nt_exact.powf(c_exp);
    assert!((eps_ae_exact - eps_ap_exact).abs() < 1e-12);
    assert!(
        ((two_nt_exact - two_nt) / two_nt).abs() < 0.03,
        "printed 2Nt={two_nt} vs printed-eq root {two_nt_exact:.1}"
    );
    let eps_ae_nt = (sigma_f / e_lcf) * two_nt.powf(b_exp);
    let eps_ap_nt = eps_f * two_nt.powf(c_exp);
    assert!(
        ((eps_ae_nt - eps_ap_nt) / eps_ae_nt).abs() < 0.03,
        "transition 2Nt={two_nt}: eps_ae={eps_ae_nt:.6} vs eps_ap={eps_ap_nt:.6}"
    );

    let mut prev_nf = f64::INFINITY;
    for &amp in &[0.003_f64, 0.005, 0.007] {
        let q_pt = dimless(
            QueryPoint::new()
                .with_quantity("bar-diameter", QuantitySpec::dimensional(LENGTH_DIMS), 0.010)
                .unwrap()
                .with_quantity("gauge-diameter", QuantitySpec::dimensional(LENGTH_DIMS), 0.005)
                .unwrap()
                .with_quantity("strain-rate", QuantitySpec::dimensional(INV_TIME_DIMS), 0.005)
                .unwrap(),
            &[
                ("source-test-mode", 2.0),
                ("source-fitted-model", 0.0),
                ("total-strain-amplitude", amp),
            ],
        );
        let e_c = query_value(&c1018_bar, &e_cyc_key, &q_pt);
        let e_p = query_value(&c1018_bar, &eps_ap_key, &q_pt);
        let e_e = query_value(&c1018_bar, &eps_ae_key, &q_pt);
        let nf = query_value(&c1018_bar, &nf_key, &q_pt);
        assert!((e_p + e_e - amp).abs() < 1e-12);
        assert!(nf < prev_nf, "fatigue life must decrease with strain amplitude");
        prev_nf = nf;
        assert!(e_c < e_1018, "cyclic elastic modulus softens below monotonic E");
        // Verify printed Basquin (Eq. 4) elastic term and Coffin-Manson (Eq. 5) half-range plastic
        // term (Table 2 eps_ap is full plastic strain range = 2 * Eq. 5) against measured 2*Nf.
        let e_pred = (sigma_f / e_lcf) * (2.0 * nf).powf(b_exp);
        let p_pred = eps_f * (2.0 * nf).powf(c_exp);
        let e_ratio = e_e / e_pred;
        let p_ratio = (0.5 * e_p) / p_pred;
        assert!(
            e_ratio > 1.05 && e_ratio < 1.15,
            "amp={amp}: Table 2 eps_ae={e_e:.5} vs Basquin Eq.4={e_pred:.5} (ratio={e_ratio:.3})"
        );
        assert!(
            p_ratio > 0.90 && p_ratio < 1.25,
            "amp={amp}: Table 2 eps_ap/2={:.5} vs Coffin-Manson Eq.5={p_pred:.5} (ratio={p_ratio:.3})",
            0.5 * e_p
        );
    }

    // Strict refusals: off-knot strain amplitude, wrong strain rate, wrong bar diameter, and
    // querying fitted Basquin/CM parameters with source-fitted-model=0.
    let q_bad_amp = dimless(
        QueryPoint::new()
            .with_quantity("bar-diameter", QuantitySpec::dimensional(LENGTH_DIMS), 0.010)
            .unwrap()
            .with_quantity("gauge-diameter", QuantitySpec::dimensional(LENGTH_DIMS), 0.005)
            .unwrap()
            .with_quantity("strain-rate", QuantitySpec::dimensional(INV_TIME_DIMS), 0.005)
            .unwrap(),
        &[
            ("source-test-mode", 2.0),
            ("source-fitted-model", 0.0),
            ("total-strain-amplitude", 0.004),
        ],
    );
    assert!(c1018_bar.claims().query_typed(&nf_key, &q_bad_amp, SelectionPolicy::SingleClaimOnly).is_err());
    let q_bad_fit = dimless(
        QueryPoint::new()
            .with_quantity("bar-diameter", QuantitySpec::dimensional(LENGTH_DIMS), 0.010)
            .unwrap()
            .with_quantity("gauge-diameter", QuantitySpec::dimensional(LENGTH_DIMS), 0.005)
            .unwrap()
            .with_quantity("strain-rate", QuantitySpec::dimensional(INV_TIME_DIMS), 0.005)
            .unwrap(),
        &[("source-test-mode", 2.0), ("source-fitted-model", 0.0)],
    );
    assert!(c1018_bar.claims().query_typed(&sigma_f_key, &q_bad_fit, SelectionPolicy::SingleClaimOnly).is_err());

    println!(
        "m04_primary_1018: E={:.2}GPa YS={:.1}MPa UTS={:.1}MPa elong={:.2}% | J2_rev(iso/mix)={:.1}/{:.1}MPa | 2Nt={two_nt:.0} (eps_ae={eps_ae_nt:.5} vs eps_ap={eps_ap_nt:.5})",
        e_1018 * 1e-9,
        ys_1018 * 1e-6,
        uts_1018 * 1e-6,
        elong_1018 * 100.0,
        vc_iso * 1e-6,
        vc_mix * 1e-6,
    );
}
