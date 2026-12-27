//! Full-stack B12 (`frankensim-7sga6.4.12`) E2E verification executed against
//! committed `data/matdb/seed-v1/` asphalt binder and pavement-mixture decks:
//!   - `asphalt-binder-pg58s28-orozco2025` (unmodified PG 58S-28 binder: unaged, RTFO+20 h PAV,
//!     RTFO+40 h PAV; ASTM D70 density; WLF + 2S2P1D; bounded 12-branch Prony lowerings with
//!     explicit fit vs held-out splits; independent AASHTO T 315 DSR, T 313 BBR, T 316 BRV)
//!   - `asphalt-binder-petroleum-nbs-mp97-thermal` (U.S. Bureau of Standards MP 97, Cragoe 1929:
//!     pure petroleum asphalt Cp(T) 0..300 F, Table 18 enthalpy, Table 1 thermal expansion, and
//!     Table 10 Jacob pure bitumen k(T) 20..80 C kept strictly distinct by specimen)
//!   - `asphalt-mixture-ac16-base-zhang2025` (AC-16 neat base asphalt mixture BM: 16 mm NMAS,
//!     OAC 4.91%, Va 4.10%, bulk/max density, WLF, GSM, 15-branch Prony relaxation spectrum)
//!   - `asphalt-mixture-ac16-sbs-zhang2025` (AC-16 SBS-modified mixture SMM: 4% SBS, OAC 5.30%,
//!     Va 4.10%, distinct WLF and 15-branch Prony spectrum for wrong-mixture refusal & contrast)
//!   - `asphalt-mixture-acb16-limestone-gorszczyk2026` (AC_B 16 mm limestone binding course:
//!     50/70 bitumen 4.81%, Marshall 2x50, VV 4.0%, moisture 1.4%, simultaneous MTPS k, cv, cp, a
//!     with central bulk zone vs 17%-biased corner edge zone kept explicitly distinct)
//!   - `asphalt-mixture-hma-neat-doruk2026` (neat dense-graded HMA: Va 4.44%, k(T) 20..40 C
//!     without heat capacity -> steady succeeds, transient refuses)
//!   - `asphalt-mixture-wma12p5-moisture-ohm2026` (12.5 mm dense control mixture: gyratory Va 7.0%
//!     dry vs AASHTO T 283 wet moisture-conditioned ITS & TSR under standard vs poor aggregate
//!     gradation, plus field-core 4.2% vs 7.1% compaction density/air-void states)
//! -> `target/debug/xtask matdb-pack`
//! -> persistent FrankenSQLite `MaterialStore` (ingest -> seal -> close -> reopen -> discover -> load)
//! -> real viscoelastic consumers (`fs_material::visco::source::ResolvedPronyReference`,
//!    `GeneralizedMaxwell`, `TemperatureShift::WilliamsLandelFerry`, `TensorProny`,
//!    `TensorPronyHistory::advance_temperature_ramp` with energy closure, determinism, cancellation)
//! -> real thermal consumer (`fs_thermal::building_envelope` steady layered wall across 12x
//!    binder/mixture conductivity jump + SDIRK2 transient slab with energy closure, determinism,
//!    cancellation, and missing-heat-capacity transient refusals).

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
use fs_material::Tangent6;
use fs_material::graph::LawRegistry;
use fs_material::visco::GeneralizedMaxwell;
use fs_material::visco::source::{
    PronyReferenceLimits, PronyReferenceRequest, ResolvedPronyReference,
};
use fs_material::visco::temperature::{TemperatureShift, TemperatureShiftModel};
use fs_material::visco_tensor::{
    TemperatureRamp, TemperatureRampControls, TensorProny, TensorPronyBranch, TensorPronyError,
};
use fs_qty::semantic::{FrequencyConvention, MoistureBasis, QuantityKind, SemanticType, ValueForm};
use fs_qty::{Dims, Pressure, QuantitySpec};
use fs_thermal::building_envelope::{
    BuildingEnvelopeError, DENSITY_DIMS, EnvelopeLayerSpec, EnvelopeSolveConfig,
    LayerHeatCapacitySource, SPECIFIC_HEAT_DIMS, VOLUMETRIC_CAPACITY_DIMS, WallFaceBoundary,
    semantic_absolute_temperature_spec as abs_temp_spec, semantic_thermal_conductivity_key,
    solve_steady_layered_wall, solve_transient_layered_wall,
};

const BINDER_PG58S28: &str = "asphalt-binder-pg58s28-orozco2025";
const BINDER_NBS_THERMAL: &str = "asphalt-binder-petroleum-nbs-mp97-thermal";
const MIX_AC16_BASE: &str = "asphalt-mixture-ac16-base-zhang2025";
const MIX_AC16_SBS: &str = "asphalt-mixture-ac16-sbs-zhang2025";
const MIX_ACB16_THERMAL: &str = "asphalt-mixture-acb16-limestone-gorszczyk2026";
const MIX_HMA_DORUK_K: &str = "asphalt-mixture-hma-neat-doruk2026";
const MIX_WMA12P5_MOISTURE: &str = "asphalt-mixture-wma12p5-moisture-ohm2026";

const LENGTH_DIMS: Dims = Dims([1, 0, 0, 0, 0, 0]);
const VISC_DIMS: Dims = Dims([-1, 1, -1, 0, 0, 0]);
const DIFFUSIVITY_DIMS: Dims = Dims([2, 0, -1, 0, 0, 0]);
const ENTHALPY_DIMS: Dims = Dims([2, 0, -2, 0, 0, 0]);
const COMPLIANCE_DIMS: Dims = Dims([1, -1, 2, 0, 0, 0]);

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
        "frankensim-b12-asphalt-{tag}-{}-{stamp_ns}-{seq}",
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

fn build_reopened_b12_store(tag: &str) -> MaterialStore {
    let dir = scratch_dir(tag);
    let db = dir.join("b12-asphalt.db");
    let db_str = db.to_string_lossy().into_owned();
    let slugs = [
        BINDER_PG58S28,
        BINDER_NBS_THERMAL,
        MIX_AC16_BASE,
        MIX_AC16_SBS,
        MIX_ACB16_THERMAL,
        MIX_HMA_DORUK_K,
        MIX_WMA12P5_MOISTURE,
    ];
    let expected: Vec<(&str, ContentHash)> = {
        let store = MaterialStore::open(&db_str).expect("open store");
        let mut catalog = Vec::with_capacity(slugs.len());
        let mut hashes = Vec::with_capacity(slugs.len());
        for slug in slugs {
            let raw = compile_pack(&dir, slug);
            let phase = if slug.starts_with("asphalt-binder-") {
                "binder-viscoelastic-liquid"
            } else {
                "pavement-mixture-composite"
            };
            let card = NormalizedMaterialCardPack::new(
                MaterialStateId {
                    chemistry: format!("source-pack:{slug}"),
                    phase: phase.into(),
                    process: "b12-asphalt-pavement".into(),
                    revision: 0,
                },
                raw,
            )
            .expect("wrap card");
            hashes.push((slug, card.content_hash()));
            catalog.push(CatalogPack::MaterialCard(card));
        }
        store.ingest_bundle(&catalog).expect("ingest B12 bundle");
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

fn cyclic_freq_spec() -> QuantitySpec {
    QuantitySpec::semantic(SemanticType::new(
        QuantityKind::Frequency(FrequencyConvention::Cyclic),
        ValueForm::Static,
    ))
}

fn angular_freq_spec() -> QuantitySpec {
    QuantitySpec::semantic(SemanticType::new(
        QuantityKind::Frequency(FrequencyConvention::Angular),
        ValueForm::Static,
    ))
}

fn temp_diff_spec() -> QuantitySpec {
    QuantitySpec::semantic(SemanticType::new(
        QuantityKind::TemperatureDifference,
        ValueForm::Static,
    ))
}

fn moisture_wet_spec() -> QuantitySpec {
    QuantitySpec::semantic(SemanticType::new(
        QuantityKind::Moisture(MoistureBasis::WetMass),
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

fn pg58s28_base(rtfo: f64, pav_h: f64) -> QueryPoint {
    dimless(
        QueryPoint::new(),
        &[
            ("binder-grade-pg58s28", 1.0),
            ("pure-binder-no-aggregate", 1.0),
            ("rtfo-aged", rtfo),
            ("pav-aging-hours", pav_h),
            ("moisture-conditioned", 0.0),
        ],
    )
}

fn pg58s28_wlf_query(rtfo: f64, pav_h: f64, temp_k: f64, freq_hz: f64) -> QueryPoint {
    dimless(
        pg58s28_base(rtfo, pav_h),
        &[("source-fitted-spectrum-reference", 1.0)],
    )
    .with_quantity("temperature", abs_temp_spec(), temp_k)
    .expect("T")
    .with_quantity("cyclic-frequency", cyclic_freq_spec(), freq_hz)
    .expect("f")
}

fn pg58s28_prony_query(rtfo: f64, pav_h: f64, omega_rad_s: f64) -> QueryPoint {
    dimless(
        pg58s28_base(rtfo, pav_h),
        &[("source-fitted-spectrum-reference", 1.0)],
    )
    .with_quantity("temperature", abs_temp_spec(), 295.15)
    .expect("T_ref")
    .with_quantity("angular-frequency", angular_freq_spec(), omega_rad_s)
    .expect("omega")
}

fn ac16_query(
    mix_axis: &str,
    oac: f64,
    vma: f64,
    vfa: f64,
    temp_k: f64,
    freq_hz: f64,
) -> QueryPoint {
    dimless(
        QueryPoint::new(),
        &[
            (mix_axis, 1.0),
            ("pavement-mixture-with-aggregate", 1.0),
            ("optimum-asphalt-content", oac),
            ("air-void-fraction", 0.0410),
            ("vma-fraction", vma),
            ("vfa-fraction", vfa),
            ("compaction-marshall-design", 1.0),
            ("moisture-conditioned", 0.0),
            ("source-fitted-spectrum-reference", 1.0),
        ],
    )
    .with_quantity("nmas", QuantitySpec::dimensional(LENGTH_DIMS), 0.016)
    .expect("nmas")
    .with_quantity("temperature", abs_temp_spec(), temp_k)
    .expect("T")
    .with_quantity("cyclic-frequency", cyclic_freq_spec(), freq_hz)
    .expect("f")
}

fn acb16_base_query(central: f64) -> QueryPoint {
    dimless(
        QueryPoint::new(),
        &[
            ("mixture-acb16-limestone", 1.0),
            ("pavement-mixture-with-aggregate", 1.0),
            ("binder-content-mass-fraction", 0.0481),
            ("air-void-fraction", 0.040),
            ("vma-fraction", 0.155),
            ("vfb-fraction", 0.739),
            ("compaction-marshall-2x50", 1.0),
            ("slab-zone-central", central),
        ],
    )
    .with_quantity("nmas", QuantitySpec::dimensional(LENGTH_DIMS), 0.016)
    .expect("nmas")
    .with_quantity("moisture-content", moisture_wet_spec(), 0.014)
    .expect("moisture")
}

fn isotropic_mandel_stiffness(e_pa: f64, nu: f64) -> Tangent6 {
    let lam = e_pa * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
    let two_mu = e_pa / (1.0 + nu);
    let diag_n = lam + two_mu;
    [
        [diag_n, lam, lam, 0.0, 0.0, 0.0],
        [lam, diag_n, lam, 0.0, 0.0, 0.0],
        [lam, lam, diag_n, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, two_mu, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, two_mu, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, two_mu],
    ]
}

#[test]
fn b12_store_reopen_discover_separates_binder_and_pavement_mixture_states() {
    let store = build_reopened_b12_store("discover");
    let registry = LawRegistry::new();

    // 1. Binder Prony+WLF discovery selects ONLY PG 58S-28 binder (never any pavement mixture).
    let q_binder = pg58s28_wlf_query(0.0, 0.0, 295.15, 1.0);
    let disc_binder = store
        .discover(
            &DiscoveryRequest {
                target: DiscoveryTarget::Materials,
                properties: vec![
                    PropertyKey::new("wlf-c1", Dims::NONE),
                    PropertyKey::with_quantity("wlf-c2", temp_diff_spec()),
                    PropertyKey::with_quantity("wlf-reference-temperature", abs_temp_spec()),
                ],
                models: vec![],
                domain: DiscoveryDomain::LocalState(q_binder),
                selection: SelectionPolicy::SingleClaimOnly,
            },
            &registry,
        )
        .expect("discover binder WLF");
    let complete_binder: Vec<&str> = disc_binder
        .candidates
        .iter()
        .filter(|c| c.status == DiscoveryStatus::Complete)
        .map(|c| c.pack.pack_id.as_str())
        .collect();
    assert_eq!(complete_binder, vec![BINDER_PG58S28]);

    // 2. Pavement-mixture AC-16 Base discovery selects ONLY AC-16 BM (never binder, never SBS SMM).
    //    Viscoelastic Prony+WLF claims carry frequency/fitted-spectrum axes, while Marshall bulk
    //    density carries volumetric state axes without frequency; keeping them distinct prevents
    //    silent axis borrowing.
    let q_bm = ac16_query("mixture-ac16-base-bm", 0.0491, 0.1372, 0.701, 298.15, 1.0);
    let disc_bm = store
        .discover(
            &DiscoveryRequest {
                target: DiscoveryTarget::Materials,
                properties: vec![
                    PropertyKey::new("prony-branch-count", Dims::NONE),
                    PropertyKey::new("prony-equilibrium-modulus", Pressure::DIMS),
                    PropertyKey::new("wlf-c1", Dims::NONE),
                ],
                models: vec![],
                domain: DiscoveryDomain::LocalState(q_bm.clone()),
                selection: SelectionPolicy::SingleClaimOnly,
            },
            &registry,
        )
        .expect("discover AC-16 BM viscoelastic");
    let complete_bm: Vec<&str> = disc_bm
        .candidates
        .iter()
        .filter(|c| c.status == DiscoveryStatus::Complete)
        .map(|c| c.pack.pack_id.as_str())
        .collect();
    assert_eq!(complete_bm, vec![MIX_AC16_BASE]);

    let q_bm_vol = dimless(
        QueryPoint::new(),
        &[
            ("mixture-ac16-base-bm", 1.0),
            ("pavement-mixture-with-aggregate", 1.0),
            ("optimum-asphalt-content", 0.0491),
            ("air-void-fraction", 0.0410),
            ("vma-fraction", 0.1372),
            ("vfa-fraction", 0.701),
            ("compaction-marshall-design", 1.0),
            ("moisture-conditioned", 0.0),
        ],
    )
    .with_quantity("nmas", QuantitySpec::dimensional(LENGTH_DIMS), 0.016)
    .expect("nmas")
    .with_quantity("temperature", abs_temp_spec(), 298.15)
    .expect("T");
    let disc_bm_vol = store
        .discover(
            &DiscoveryRequest {
                target: DiscoveryTarget::Materials,
                properties: vec![
                    PropertyKey::new("density", DENSITY_DIMS),
                    PropertyKey::new("theoretical-maximum-density", DENSITY_DIMS),
                ],
                models: vec![],
                domain: DiscoveryDomain::LocalState(q_bm_vol),
                selection: SelectionPolicy::SingleClaimOnly,
            },
            &registry,
        )
        .expect("discover AC-16 BM volumetrics");
    let complete_bm_vol: Vec<&str> = disc_bm_vol
        .candidates
        .iter()
        .filter(|c| c.status == DiscoveryStatus::Complete)
        .map(|c| c.pack.pack_id.as_str())
        .collect();
    assert_eq!(complete_bm_vol, vec![MIX_AC16_BASE]);

    // Asking for density alongside frequency/fitted-spectrum axes marks AC-16 BM as
    // UnprovenConditions rather than silently ignoring undeclared axes on bulk density.
    let disc_bm_mixed = store
        .discover(
            &DiscoveryRequest {
                target: DiscoveryTarget::Materials,
                properties: vec![
                    PropertyKey::new("prony-equilibrium-modulus", Pressure::DIMS),
                    PropertyKey::new("density", DENSITY_DIMS),
                ],
                models: vec![],
                domain: DiscoveryDomain::LocalState(q_bm.clone()),
                selection: SelectionPolicy::SingleClaimOnly,
            },
            &registry,
        )
        .expect("discover mixed axes");
    assert!(
        disc_bm_mixed
            .candidates
            .iter()
            .any(|c| c.pack.pack_id == MIX_AC16_BASE
                && c.status == DiscoveryStatus::UnprovenConditions)
    );

    // 3. Complete transient thermal pavement discovery selects ONLY AC_B 16 mm (never Doruk HMA
    //    which lacks heat capacity, and never binder packs).
    let q_acb16 = acb16_base_query(1.0)
        .with_quantity("temperature", abs_temp_spec(), 300.55)
        .expect("T");
    let disc_thermal = store
        .discover(
            &DiscoveryRequest {
                target: DiscoveryTarget::Materials,
                properties: vec![
                    semantic_thermal_conductivity_key("thermal-conductivity"),
                    PropertyKey::new("volumetric-capacity", VOLUMETRIC_CAPACITY_DIMS),
                    PropertyKey::new("density", DENSITY_DIMS),
                ],
                models: vec![],
                domain: DiscoveryDomain::LocalState(q_acb16),
                selection: SelectionPolicy::SingleClaimOnly,
            },
            &registry,
        )
        .expect("discover transient thermal pavement");
    let complete_thermal: Vec<&str> = disc_thermal
        .candidates
        .iter()
        .filter(|c| c.status == DiscoveryStatus::Complete)
        .map(|c| c.pack.pack_id.as_str())
        .collect();
    assert_eq!(complete_thermal, vec![MIX_ACB16_THERMAL]);

    // 4. Wrong-mixture and binder-for-mixture refusals at direct pack query boundary.
    let bm_pack = load_card(&store, MIX_AC16_BASE).claims_pack().clone();
    let smm_pack = load_card(&store, MIX_AC16_SBS).claims_pack().clone();
    let binder_pack = load_card(&store, BINDER_PG58S28).claims_pack().clone();

    let q_smm = ac16_query("mixture-ac16-sbs-smm", 0.0530, 0.1400, 0.707, 298.15, 1.0);
    assert!(
        bm_pack
            .claims()
            .query_typed(
                &PropertyKey::new("prony-equilibrium-modulus", Pressure::DIMS),
                &q_smm,
                SelectionPolicy::SingleClaimOnly,
            )
            .is_err(),
        "SBS-modified mixture query must refuse against neat AC-16 BM pack"
    );
    assert!(
        smm_pack
            .claims()
            .query_typed(
                &PropertyKey::new("prony-equilibrium-modulus", Pressure::DIMS),
                &q_bm,
                SelectionPolicy::SingleClaimOnly,
            )
            .is_err(),
        "neat AC-16 BM query must refuse against SBS-modified AC-16 SMM pack"
    );
    assert!(
        binder_pack
            .claims()
            .query_typed(
                &PropertyKey::new("prony-equilibrium-modulus", Pressure::DIMS),
                &q_bm,
                SelectionPolicy::SingleClaimOnly,
            )
            .is_err(),
        "aggregate pavement-mixture query must refuse against pure binder pack"
    );
    let q_wrong_voids = dimless(
        QueryPoint::new(),
        &[
            ("mixture-ac16-base-bm", 1.0),
            ("pavement-mixture-with-aggregate", 1.0),
            ("optimum-asphalt-content", 0.0491),
            ("air-void-fraction", 0.070), // wrong air voids (pack is 4.10%)
            ("vma-fraction", 0.1372),
            ("vfa-fraction", 0.701),
            ("compaction-marshall-design", 1.0),
            ("moisture-conditioned", 0.0),
            ("source-fitted-spectrum-reference", 1.0),
        ],
    )
    .with_quantity("nmas", QuantitySpec::dimensional(LENGTH_DIMS), 0.016)
    .expect("nmas")
    .with_quantity("temperature", abs_temp_spec(), 298.15)
    .expect("T")
    .with_quantity("cyclic-frequency", cyclic_freq_spec(), 1.0)
    .expect("f");
    assert!(
        bm_pack
            .claims()
            .query_typed(
                &PropertyKey::new("prony-equilibrium-modulus", Pressure::DIMS),
                &q_wrong_voids,
                SelectionPolicy::SingleClaimOnly,
            )
            .is_err(),
        "7.0% air-void query must refuse against 4.10% air-void AC-16 BM pack"
    );
}

#[test]
fn b12_pg58s28_binder_aging_wlf_prony_fit_vs_heldout_and_extrapolation_refusal() {
    let store = build_reopened_b12_store("pg58s28-binder");
    let card = load_card(&store, BINDER_PG58S28);
    let pack = card.claims_pack();

    // Unaged density (ASTM D70 at 25 C).
    let q_rho = pg58s28_base(0.0, 0.0)
        .with_quantity("temperature", abs_temp_spec(), 298.15)
        .expect("T");
    let rho = query_verified(pack, &PropertyKey::new("density", DENSITY_DIMS), &q_rho);
    assert!((rho - 1026.3).abs() < 1e-9);

    // Inspect and validate all three thermo-oxidative aging states separately.
    struct AgingSpec {
        rtfo: f64,
        pav_h: f64,
        expected_c1: f64,
        expected_c2: f64,
        fit_omegas: &'static [f64],
        heldout_omegas: &'static [f64],
        dsr_temps_k: &'static [f64],
        max_dsr_rel_err: f64,
    }
    let specs = [
        AgingSpec {
            rtfo: 0.0,
            pav_h: 0.0,
            expected_c1: 13.44,
            expected_c2: 134.30,
            fit_omegas: &[
                4.445256e-05, 2.397909e-04, 1.293506e-03, 6.977574e-03, 3.763919e-02,
                2.030375e-01, 1.095247e+00, 5.908101e+00, 3.187013e+01, 1.719173e+02,
                9.273754e+02, 5.002550e+03, 2.698530e+04,
            ],
            heldout_omegas: &[
                1.032440e-04, 5.569300e-04, 3.004253e-03, 1.620587e-02, 8.741949e-02,
                4.715678e-01, 2.543783e+00, 1.372195e+01, 7.402046e+01, 3.992893e+02,
                2.153890e+03, 1.161875e+04,
            ],
            dsr_temps_k: &[331.15, 337.15],
            max_dsr_rel_err: 0.25,
        },
        AgingSpec {
            rtfo: 1.0,
            pav_h: 20.0,
            expected_c1: 15.94,
            expected_c2: 143.27,
            fit_omegas: &[
                1.239104e-05, 7.813421e-05, 4.926911e-04, 3.106763e-03, 1.959032e-02,
                1.235307e-01, 7.789479e-01, 4.911814e+00, 3.097243e+01, 1.953029e+02,
                1.231522e+03, 7.765611e+03, 4.896763e+04,
            ],
            heldout_omegas: &[
                3.111534e-05, 1.962040e-04, 1.237204e-03, 7.801441e-03, 4.919356e-02,
                3.101999e-01, 1.956028e+00, 1.233413e+01, 7.777536e+01, 4.904282e+02,
                3.092494e+03, 1.950035e+04,
            ],
            dsr_temps_k: &[331.15, 337.15, 343.15, 349.15, 355.15],
            max_dsr_rel_err: 0.15,
        },
        AgingSpec {
            rtfo: 1.0,
            pav_h: 40.0,
            expected_c1: 20.49,
            expected_c2: 172.68,
            fit_omegas: &[
                3.269855e-06, 2.348565e-05, 1.686851e-04, 1.211576e-03, 8.702117e-03,
                6.250274e-02, 4.489243e-01, 3.224388e+00, 2.315908e+01, 1.663395e+02,
                1.194729e+03, 8.581114e+03, 6.163363e+04,
            ],
            heldout_omegas: &[
                8.763257e-06, 6.294187e-05, 4.520784e-04, 3.247042e-03, 2.332180e-02,
                1.675082e-01, 1.203123e+00, 8.641404e+00, 6.206666e+01, 4.457922e+02,
                3.201892e+03, 2.299751e+04,
            ],
            dsr_temps_k: &[331.15, 337.15, 343.15, 349.15, 355.15],
            max_dsr_rel_err: 0.22,
        },
    ];

    let mut dsr_58c_by_aging = Vec::new();
    let mut brv_135c_by_aging = Vec::new();
    let mut bbr_m18c_by_aging = Vec::new();

    for spec in &specs {
        let q_wlf = pg58s28_wlf_query(spec.rtfo, spec.pav_h, 295.15, 1.0);
        let c1 = query_verified(pack, &PropertyKey::new("wlf-c1", Dims::NONE), &q_wlf);
        let c2 = query_verified(pack, &PropertyKey::with_quantity("wlf-c2", temp_diff_spec()), &q_wlf);
        let t_ref = query_verified(
            pack,
            &PropertyKey::with_quantity("wlf-reference-temperature", abs_temp_spec()),
            &q_wlf,
        );
        assert!((c1 - spec.expected_c1).abs() < 1e-9);
        assert!((c2 - spec.expected_c2).abs() < 1e-9);
        assert!((t_ref - 295.15).abs() < 1e-9);

        // Bind bounded WLF calibration strictly on published valid window [248.15, 355.15] K.
        let shift = TemperatureShift::new(
            TemperatureShiftModel::WilliamsLandelFerry { c1, c2_k: c2 },
            t_ref,
            [248.15, 355.15],
        )
        .expect("admit WLF calibration");
        assert_eq!(shift.evaluate(t_ref).expect("at T_ref").factor(), 1.0);

        // Bind 12-branch Prony spectrum via existing ResolvedPronyReference owner.
        let q_prony = pg58s28_prony_query(spec.rtfo, spec.pav_h, 1.0);
        let prony_ref = ResolvedPronyReference::resolve(
            card.card(),
            &q_prony,
            &PronyReferenceRequest {
                limits: PronyReferenceLimits {
                    minimum_incremental_strain: -5.0e-4,
                    maximum_incremental_strain: 5.0e-4,
                    maximum_absolute_strain_rate_s: 1.0,
                    maximum_elapsed_s: 1_000.0,
                },
                original_length_axis: None,
                original_area_axis: None,
            },
            SelectionPolicy::SingleClaimOnly,
        )
        .expect("resolve PG 58S-28 Prony spectrum");
        assert_eq!(prony_ref.branches().len(), 12);
        // ASTM D70 density is only measured at 25 C unaged; resolving Prony at T_ref=22 C
        // (or PAV-aged states) must leave density absent (None) instead of borrowing across states.
        assert!(prony_ref.properties().iter().all(|(k, _)| k != "density"));
        assert_eq!(prony_ref.coupon(0.01, 1.0e-4).expect("coupon").mass_kg(), None);
        let gm = GeneralizedMaxwell::new(
            prony_ref.equilibrium_modulus_pa(),
            prony_ref.branches().to_vec(),
        )
        .expect("construct GeneralizedMaxwell");

        // Verify FIT (validation-split-held-out=0) and HELD-OUT (validation-split-held-out=1)
        // reference spectra stored in the compiled pack, AND confirm cross-split query refuses!
        let mut max_fit_err = 0.0_f64;
        let mut max_val_err = 0.0_f64;
        let mut max_val_phi_err = 0.0_f64;
        for &(split, omegas) in &[(0.0_f64, spec.fit_omegas), (1.0_f64, spec.heldout_omegas)] {
            for &w_coord in omegas {
                let q_ref = dimless(
                    pg58s28_base(spec.rtfo, spec.pav_h),
                    &[
                        ("source-fitted-spectrum-reference", 1.0),
                        ("validation-split-held-out", split),
                    ],
                )
                .with_quantity("temperature", abs_temp_spec(), 295.15)
                .expect("T_ref")
                .with_quantity("angular-frequency", angular_freq_spec(), w_coord)
                .expect("omega");
                let g_ref_pa = query_verified(
                    pack,
                    &PropertyKey::new("complex-shear-modulus-reference", Pressure::DIMS),
                    &q_ref,
                );
                let phi_ref_deg = query_verified(
                    pack,
                    &PropertyKey::new("phase-angle-reference", Dims::NONE),
                    &q_ref,
                );
                let (gp, gpp) = gm.modulus(w_coord);
                let g_prony_pa = gp.hypot(gpp);
                let phi_prony_deg = gpp.atan2(gp).to_degrees();
                let rel_err = (g_prony_pa - g_ref_pa).abs() / g_ref_pa;
                let phi_err = (phi_prony_deg - phi_ref_deg).abs();
                if split == 0.0 {
                    max_fit_err = max_fit_err.max(rel_err);
                } else {
                    max_val_err = max_val_err.max(rel_err);
                    max_val_phi_err = max_val_phi_err.max(phi_err);
                }
            }
        }
        // Asking for a held-out omega inside the fit split must refuse (tabulated split separation).
        let q_wrong_split = dimless(
            pg58s28_base(spec.rtfo, spec.pav_h),
            &[
                ("source-fitted-spectrum-reference", 1.0),
                ("validation-split-held-out", 0.0),
            ],
        )
        .with_quantity("temperature", abs_temp_spec(), 295.15)
        .expect("T_ref")
        .with_quantity("angular-frequency", angular_freq_spec(), spec.heldout_omegas[0])
        .expect("omega");
        assert!(
            pack.claims()
                .query_typed(
                    &PropertyKey::new("complex-shear-modulus-reference", Pressure::DIMS),
                    &q_wrong_split,
                    SelectionPolicy::SingleClaimOnly,
                )
                .is_err(),
            "held-out omega must not silently interpolate inside the fit split"
        );
        assert!(
            max_fit_err < 0.03,
            "PG58S-28 pav={}h fit max |G*| error {max_fit_err:.4} >= 3%",
            spec.pav_h
        );
        assert!(
            max_val_err < 0.04 && max_val_phi_err < 2.0,
            "PG58S-28 pav={}h held-out error ({max_val_err:.4}, {max_val_phi_err:.2} deg) exceeded gate",
            spec.pav_h
        );

        // Verify independent held-out Table 3 AASHTO T 315 DSR |G*|/sin(phi) at 1.59 Hz via WLF!
        let omega_dsr = 2.0 * PI * 1.59;
        for &t_k in spec.dsr_temps_k {
            let shifted = shift.shift_maxwell(&gm, t_k).expect("WLF shift in band");
            let (gp, gpp) = shifted.law().modulus(omega_dsr);
            let mag_pa = gp.hypot(gpp);
            let sin_phi = gpp / mag_pa;
            let pred_rutting_pa = mag_pa / sin_phi;

            let q_dsr = pg58s28_base(spec.rtfo, spec.pav_h)
                .with_quantity("temperature", abs_temp_spec(), t_k)
                .expect("T")
                .with_quantity("cyclic-frequency", cyclic_freq_spec(), 1.59)
                .expect("1.59 Hz");
            let meas_rutting_pa = query_verified(
                pack,
                &PropertyKey::new("dsr-rutting-stiffness", Pressure::DIMS),
                &q_dsr,
            );
            let rel = (pred_rutting_pa - meas_rutting_pa).abs() / meas_rutting_pa;
            assert!(
                rel < spec.max_dsr_rel_err,
                "PG58S-28 pav={}h T={t_k}K: WLF-Prony {pred_rutting_pa:.1} Pa vs Table 3 DSR {meas_rutting_pa:.1} Pa (rel={rel:.3})",
                spec.pav_h
            );
            if (t_k - 331.15).abs() < 1e-6 {
                dsr_58c_by_aging.push(meas_rutting_pa);
            }
        }

        // Verify independent Table 3 BRV (135 C) and BBR (-18 C) monotonic aging hardening.
        let brv = query_verified(
            pack,
            &PropertyKey::new("dynamic-viscosity", VISC_DIMS),
            &pg58s28_base(spec.rtfo, spec.pav_h)
                .with_quantity("temperature", abs_temp_spec(), 408.15)
                .expect("135 C"),
        );
        let bbr_s = query_verified(
            pack,
            &PropertyKey::new("bbr-creep-stiffness-60s", Pressure::DIMS),
            &pg58s28_base(spec.rtfo, spec.pav_h)
                .with_quantity("temperature", abs_temp_spec(), 255.15)
                .expect("-18 C"),
        );
        brv_135c_by_aging.push(brv);
        bbr_m18c_by_aging.push(bbr_s);

        // REFUSAL 1: Unqualified WLF shift-factor extrapolation outside [-25, 82] C must refuse!
        assert!(
            shift.evaluate(361.15).is_err(),
            "88 C (> 82 C) WLF extrapolation must refuse"
        );
        assert!(
            shift.evaluate(243.15).is_err(),
            "-30 C (< -25 C cooling-probe departure) WLF extrapolation must refuse"
        );
        assert!(
            shift.shift_maxwell(&gm, 361.15).is_err(),
            "shift_maxwell at 88 C must refuse"
        );
    }

    // Confirm >20x oxidative aging stiffening at 58 C DSR, >4x at 135 C BRV, >2x at -18 C BBR!
    assert!(dsr_58c_by_aging[0] < dsr_58c_by_aging[1] && dsr_58c_by_aging[1] < dsr_58c_by_aging[2]);
    assert!(dsr_58c_by_aging[2] / dsr_58c_by_aging[0] > 20.0);
    assert!(brv_135c_by_aging[0] < brv_135c_by_aging[1] && brv_135c_by_aging[1] < brv_135c_by_aging[2]);
    assert!(bbr_m18c_by_aging[0] < bbr_m18c_by_aging[1] && bbr_m18c_by_aging[1] < bbr_m18c_by_aging[2]);

    // REFUSAL 2: Compiled pack refuses WLF query at 88 C (361.15 K) even though RTFO+40h has a
    // raw Table 3 DSR measurement at 88 C (0.70 kPa)!
    let q_88c_dsr = pg58s28_base(1.0, 40.0)
        .with_quantity("temperature", abs_temp_spec(), 361.15)
        .expect("88 C")
        .with_quantity("cyclic-frequency", cyclic_freq_spec(), 1.59)
        .expect("1.59 Hz");
    let dsr_88c = query_verified(
        pack,
        &PropertyKey::new("dsr-rutting-stiffness", Pressure::DIMS),
        &q_88c_dsr,
    );
    assert!((dsr_88c - 700.0).abs() < 1e-6);
    assert!(
        pack.claims()
            .query_typed(
                &PropertyKey::new("wlf-c1", Dims::NONE),
                &pg58s28_wlf_query(1.0, 40.0, 361.15, 1.59),
                SelectionPolicy::SingleClaimOnly,
            )
            .is_err(),
        "WLF query at 88 C must refuse outside calibrated [248.15, 355.15] K validity"
    );

    // REFUSAL 3: Out-of-domain frequency, wrong aging combination, and missing thermal k/Cp refuse.
    assert!(
        pack.claims()
            .query_typed(
                &PropertyKey::new("wlf-c1", Dims::NONE),
                &pg58s28_wlf_query(0.0, 0.0, 295.15, 25.0),
                SelectionPolicy::SingleClaimOnly,
            )
            .is_err(),
        "25 Hz (> 10 Hz binder DSR sweep limit) must refuse"
    );
    assert!(
        pack.claims()
            .query_typed(
                &PropertyKey::new("wlf-c1", Dims::NONE),
                &pg58s28_wlf_query(0.0, 20.0, 295.15, 1.0),
                SelectionPolicy::SingleClaimOnly,
            )
            .is_err(),
        "inconsistent aging state (rtfo=0, pav=20h) must refuse"
    );
    assert!(
        pack.claims()
            .query_typed(
                &semantic_thermal_conductivity_key("thermal-conductivity"),
                &q_rho,
                SelectionPolicy::SingleClaimOnly,
            )
            .is_err(),
        "unmeasured thermal conductivity must refuse on PG 58S-28 binder pack"
    );
}

#[test]
fn b12_ac16_pavement_mixture_prony_wlf_frequency_convention_and_thermal_ramp() {
    let store = build_reopened_b12_store("ac16-mix-visco");
    let bm_card = load_card(&store, MIX_AC16_BASE);
    let smm_card = load_card(&store, MIX_AC16_SBS);
    let binder_card = load_card(&store, BINDER_PG58S28);

    let q_bm = ac16_query("mixture-ac16-base-bm", 0.0491, 0.1372, 0.701, 298.15, 1.0);
    let q_smm = ac16_query("mixture-ac16-sbs-smm", 0.0530, 0.1400, 0.707, 298.15, 1.0);

    let req = PronyReferenceRequest {
        limits: PronyReferenceLimits {
            minimum_incremental_strain: -5.0e-4,
            maximum_incremental_strain: 5.0e-4,
            maximum_absolute_strain_rate_s: 1.0,
            maximum_elapsed_s: 10_000.0,
        },
        original_length_axis: None,
        original_area_axis: None,
    };
    let bm_ref = ResolvedPronyReference::resolve(
        bm_card.card(),
        &q_bm,
        &req,
        SelectionPolicy::SingleClaimOnly,
    )
    .expect("resolve AC-16 BM 15-branch Prony");
    let smm_ref = ResolvedPronyReference::resolve(
        smm_card.card(),
        &q_smm,
        &req,
        SelectionPolicy::SingleClaimOnly,
    )
    .expect("resolve AC-16 SMM 15-branch Prony");
    assert_eq!(bm_ref.branches().len(), 15);
    assert_eq!(smm_ref.branches().len(), 15);
    let bm_rho_bound = bm_ref
        .properties()
        .iter()
        .find(|(k, _)| k == "density")
        .expect("AC-16 BM density bound at 25 C")
        .1
        .evidence
        .value
        .value;
    let smm_rho_bound = smm_ref
        .properties()
        .iter()
        .find(|(k, _)| k == "density")
        .expect("AC-16 SMM density bound at 25 C")
        .1
        .evidence
        .value
        .value;
    assert!((bm_rho_bound - 2430.0).abs() < 1e-9);
    assert!((smm_rho_bound - 2432.0).abs() < 1e-9);
    assert!((bm_ref.equilibrium_modulus_pa() * 1e-6 - 34.1).abs() < 1e-9);
    assert!((smm_ref.equilibrium_modulus_pa() * 1e-6 - 98.4).abs() < 1e-9);
    assert!(
        smm_ref.equilibrium_modulus_pa() > 2.5 * bm_ref.equilibrium_modulus_pa(),
        "4% SBS polymer network elevates AC-16 equilibrium modulus (98.4 vs 34.1 MPa)"
    );

    let bm_gm = GeneralizedMaxwell::new(bm_ref.equilibrium_modulus_pa(), bm_ref.branches().to_vec())
        .expect("BM GeneralizedMaxwell");
    let smm_gm = GeneralizedMaxwell::new(smm_ref.equilibrium_modulus_pa(), smm_ref.branches().to_vec())
        .expect("SMM GeneralizedMaxwell");

    // 1. Check time-temperature/frequency convention: verify Table 3 Prony uses angular frequency
    //    w = 2*pi*f_r against Table 2 Generalized Sigmoidal E'(f_r), while mistaken cyclic f_r
    //    produces >50% error!
    let bm_pack = bm_card.claims_pack();
    let delta = query_verified(bm_pack, &PropertyKey::new("gsm-delta", Dims::NONE), &q_bm);
    let alpha = query_verified(bm_pack, &PropertyKey::new("gsm-alpha", Dims::NONE), &q_bm);
    let beta = query_verified(bm_pack, &PropertyKey::new("gsm-beta", Dims::NONE), &q_bm);
    let gamma = query_verified(bm_pack, &PropertyKey::new("gsm-gamma", Dims::NONE), &q_bm);
    let lambda = query_verified(bm_pack, &PropertyKey::new("gsm-lambda", Dims::NONE), &q_bm);
    let dg_bm = query_verified(
        bm_pack,
        &PropertyKey::new("glassy-creep-compliance", COMPLIANCE_DIMS),
        &q_bm,
    );

    let gsm_ep_pa = |fr_hz: f64| -> f64 {
        let ex = (beta + gamma * fr_hz.log10()).exp();
        let log10_ep_mpa = delta + alpha / (1.0 + lambda * ex).powf(1.0 / lambda);
        10.0_f64.powf(log10_ep_mpa) * 1.0e6
    };

    for &fr_hz in &[0.1_f64, 1.0, 10.0, 1_000.0, 100_000.0] {
        let ep_gsm = gsm_ep_pa(fr_hz);
        let (ep_angular, _) = bm_gm.modulus(2.0 * PI * fr_hz);
        let (ep_wrong_cyclic, _) = bm_gm.modulus(fr_hz);
        let err_angular = (ep_angular - ep_gsm).abs() / ep_gsm;
        let err_wrong_cyclic = (ep_wrong_cyclic - ep_gsm).abs() / ep_gsm;
        assert!(
            err_angular < 0.02,
            "AC-16 BM angular convention at {fr_hz} Hz: Prony {ep_angular:.3e} vs GSM {ep_gsm:.3e} (err={err_angular:.4})"
        );
        if fr_hz <= 10.0 {
            assert!(
                err_wrong_cyclic > 0.50,
                "mistaken cyclic convention at {fr_hz} Hz must diverge strongly (got {err_wrong_cyclic:.3})"
            );
        }
    }

    // Instantaneous Prony modulus E_0 = E_e + sum(E_i) aligns with Table 6 inverse glassy compliance 1/D_g.
    let e0_bm = bm_ref.equilibrium_modulus_pa()
        + bm_ref.branches().iter().map(|(e, _)| *e).sum::<f64>();
    let inv_dg_bm = 1.0 / dg_bm;
    assert!(((e0_bm - inv_dg_bm) / inv_dg_bm).abs() < 0.12);

    // 2. Contrast aggregate pavement mixture stiffness vs pure asphalt binder at 25 C (298.15 K), 1 Hz.
    let binder_pack = binder_card.claims_pack();
    let q_b_wlf = pg58s28_wlf_query(0.0, 0.0, 298.15, 1.0);
    let b_shift = TemperatureShift::new(
        TemperatureShiftModel::WilliamsLandelFerry {
            c1: query_verified(binder_pack, &PropertyKey::new("wlf-c1", Dims::NONE), &q_b_wlf),
            c2_k: query_verified(binder_pack, &PropertyKey::with_quantity("wlf-c2", temp_diff_spec()), &q_b_wlf),
        },
        query_verified(
            binder_pack,
            &PropertyKey::with_quantity("wlf-reference-temperature", abs_temp_spec()),
            &q_b_wlf,
        ),
        [248.15, 355.15],
    )
    .expect("binder WLF");
    let b_ref = ResolvedPronyReference::resolve(
        binder_card.card(),
        &pg58s28_prony_query(0.0, 0.0, 1.0),
        &req,
        SelectionPolicy::SingleClaimOnly,
    )
    .expect("binder Prony");
    let b_gm = GeneralizedMaxwell::new(b_ref.equilibrium_modulus_pa(), b_ref.branches().to_vec())
        .expect("binder GM");
    let (gp_b, gpp_b) = b_shift
        .shift_maxwell(&b_gm, 298.15)
        .expect("shift binder to 25 C")
        .law()
        .modulus(2.0 * PI * 1.0);
    let e_equiv_binder = 3.0 * gp_b.hypot(gpp_b); // incompressible 3|G*|
    let (ep_m, epp_m) = bm_gm.modulus(2.0 * PI * 1.0);
    let e_star_mix = ep_m.hypot(epp_m);
    assert!(
        e_star_mix > 1_000.0 * e_equiv_binder,
        "aggregate pavement mixture |E*|={e_star_mix:.3e} Pa must exceed pure binder 3|G*|={e_equiv_binder:.3e} Pa by >1000x at 25 C, 1 Hz"
    );

    // 3. Real 3-D TensorProny + non-isothermal WLF TemperatureRamp consumer on AC-16 BM!
    let c1_bm = query_verified(bm_pack, &PropertyKey::new("wlf-c1", Dims::NONE), &q_bm);
    let c2_bm = query_verified(bm_pack, &PropertyKey::with_quantity("wlf-c2", temp_diff_spec()), &q_bm);
    let tref_bm = query_verified(
        bm_pack,
        &PropertyKey::with_quantity("wlf-reference-temperature", abs_temp_spec()),
        &q_bm,
    );
    let bm_wlf = TemperatureShift::new(
        TemperatureShiftModel::WilliamsLandelFerry {
            c1: c1_bm,
            c2_k: c2_bm,
        },
        tref_bm,
        [253.15, 333.15],
    )
    .expect("AC-16 BM WLF");

    // Verify SMM has its own distinct WLF calibration and softer/stiffer thermal contrast.
    let smm_pack = smm_card.claims_pack();
    let smm_wlf = TemperatureShift::new(
        TemperatureShiftModel::WilliamsLandelFerry {
            c1: query_verified(smm_pack, &PropertyKey::new("wlf-c1", Dims::NONE), &q_smm),
            c2_k: query_verified(smm_pack, &PropertyKey::with_quantity("wlf-c2", temp_diff_spec()), &q_smm),
        },
        query_verified(
            smm_pack,
            &PropertyKey::with_quantity("wlf-reference-temperature", abs_temp_spec()),
            &q_smm,
        ),
        [253.15, 333.15],
    )
    .expect("AC-16 SMM WLF");
    let (ep_bm_50, _) = bm_wlf.shift_maxwell(&bm_gm, 323.15).expect("BM 50 C").law().modulus(2.0 * PI * 1.0);
    let (ep_smm_50, _) = smm_wlf.shift_maxwell(&smm_gm, 323.15).expect("SMM 50 C").law().modulus(2.0 * PI * 1.0);
    assert!(
        ep_smm_50 > ep_bm_50,
        "SBS-modified AC-16 retains higher storage modulus at 50 C, 1 Hz ({ep_smm_50:.3e} vs {ep_bm_50:.3e} Pa)"
    );

    let nu = 0.35;
    let eq_mandel = isotropic_mandel_stiffness(bm_ref.equilibrium_modulus_pa(), nu);
    let tensor_branches: Vec<TensorPronyBranch> = bm_ref
        .branches()
        .iter()
        .map(|&(e_pa, tau_s)| {
            TensorPronyBranch::from_stiffness_mandel(isotropic_mandel_stiffness(e_pa, nu), tau_s)
                .expect("admit isotropic Prony branch")
        })
        .collect();
    let tensor_law = TensorProny::new_mandel(eq_mandel, tensor_branches, 5.0e-4)
        .expect("construct AC-16 BM 3-D TensorProny");

    let controls = TemperatureRampControls {
        maximum_log_shift_change: 0.25,
        maximum_substeps: 256,
    };
    let target_strain = [2.0e-4, -7.0e-5, -7.0e-5, 0.0, 0.0, 0.0];

    let run_thermal_ramp = |start_k: f64, end_k: f64| {
        let mut hist = tensor_law.history();
        let load = hist
            .advance_temperature_ramp(
                target_strain,
                TemperatureRamp {
                    start_k,
                    end_k,
                    duration_s: 100.0,
                },
                &bm_wlf,
                controls,
                || false,
            )
            .expect("temperature-ramped loading");
        let hold = hist
            .advance_temperature_ramp(
                target_strain,
                TemperatureRamp {
                    start_k: end_k,
                    end_k,
                    duration_s: 200.0,
                },
                &bm_wlf,
                controls,
                || false,
            )
            .expect("isothermal relaxation hold");
        (load, hold, hist)
    };

    let (warm_load, warm_hold, warm_hist) = run_thermal_ramp(288.15, 318.15);
    let (warm_load2, warm_hold2, _) = run_thermal_ramp(288.15, 318.15);
    let (cold_load, _, _) = run_thermal_ramp(273.15, 288.15);

    // Exact bitwise deterministic replay!
    assert_eq!(warm_load.substeps, warm_load2.substeps);
    assert_eq!(warm_load.response.work.to_bits(), warm_load2.response.work.to_bits());
    assert_eq!(
        warm_load.response.dissipated.to_bits(),
        warm_load2.response.dissipated.to_bits()
    );
    for i in 0..6 {
        assert_eq!(
            warm_load.response.stress[i].to_bits(),
            warm_load2.response.stress[i].to_bits()
        );
        assert_eq!(
            warm_hold.response.stress[i].to_bits(),
            warm_hold2.response.stress[i].to_bits()
        );
    }

    // Physical checks: warmer pavement (15->45 C) develops much lower axial stress than colder (0->15 C),
    // relaxes further during hold, dissipates strictly positive viscous heat, and closes First Law!
    assert!(warm_load.substeps > 1);
    assert!(warm_load.response.stress[0] > 0.0);
    assert!(
        cold_load.response.stress[0] > 3.0 * warm_load.response.stress[0],
        "cold pavement ramp (0->15 C) stress {:.3e} must exceed warm ramp (15->45 C) {:.3e} by >3x",
        cold_load.response.stress[0],
        warm_load.response.stress[0]
    );
    assert!(warm_hold.response.stress[0] < warm_load.response.stress[0]);
    assert!(warm_load.response.dissipated > 0.0 && warm_hold.response.dissipated > 0.0);
    let total_work = warm_load.response.work + warm_hold.response.work;
    let total_heat = warm_load.response.dissipated + warm_hold.response.dissipated;
    let stored = warm_hold.response.stored_energy;
    let energy_residual = (total_work - stored - total_heat).abs();
    assert!(
        energy_residual < 1.0e-10 * total_work.max(1.0),
        "First-Law residual {energy_residual:.3e} exceeded 1e-10 * work ({total_work:.3e})"
    );

    // REFUSAL: Unqualified WLF extrapolation (>60 C or <-20 C), strain-limit exceedance, and cancellation!
    let mut probe = warm_hist.clone();
    let err_hot = probe
        .advance_temperature_ramp(
            target_strain,
            TemperatureRamp {
                start_k: 318.15,
                end_k: 343.15, // 70 C > 60 C calibrated ceiling
                duration_s: 50.0,
            },
            &bm_wlf,
            controls,
            || false,
        )
        .expect_err("70 C ramp outside AC-16 WLF band must refuse");
    assert!(matches!(err_hot, TensorPronyError::Invalid(_)));
    assert_eq!(probe, warm_hist, "refusal must leave TensorPronyHistory unchanged");

    let err_strain = probe
        .advance_temperature_ramp(
            [1.0e-3, 0.0, 0.0, 0.0, 0.0, 0.0], // exceeds 5e-4 small-strain limit
            TemperatureRamp {
                start_k: 298.15,
                end_k: 298.15,
                duration_s: 10.0,
            },
            &bm_wlf,
            controls,
            || false,
        )
        .expect_err("strain above 5e-4 LVE limit must refuse");
    assert!(matches!(err_strain, TensorPronyError::Invalid(_)));

    let err_cancel = probe
        .advance_temperature_ramp(
            [1.0e-4, 0.0, 0.0, 0.0, 0.0, 0.0],
            TemperatureRamp {
                start_k: 298.15,
                end_k: 308.15,
                duration_s: 10.0,
            },
            &bm_wlf,
            controls,
            || true,
        )
        .expect_err("cancelled ramp must return Cancelled");
    assert_eq!(err_cancel, TensorPronyError::Cancelled);
    assert_eq!(probe, warm_hist, "cancellation must leave TensorPronyHistory bit-identical");
}

#[test]
fn b12_thermal_envelope_pavement_steady_transient_and_missing_cp_refusals() {
    let store = build_reopened_b12_store("thermal-envelope");
    let nbs_pack = load_card(&store, BINDER_NBS_THERMAL).claims_pack().clone();
    let acb16_pack = load_card(&store, MIX_ACB16_THERMAL).claims_pack().clone();
    let doruk_pack = load_card(&store, MIX_HMA_DORUK_K).claims_pack().clone();

    // 1. NBS MP 97 pure petroleum asphalt caloric closure: integrate Table 12 cp(T) from 273.15 K
    //    to 422.039 K (32..300 F) and verify against Table 18 enthalpy H_a(300 F).
    let q_nbs_specimen = dimless(
        QueryPoint::new(),
        &[
            ("pure-binder-no-aggregate", 1.0),
            ("mineral-matter-mass-fraction", 0.0),
            ("moisture-conditioned", 0.0),
            ("source-nbs-mp97-specimen", 1.0),
        ],
    );
    let cp_key = PropertyKey::new("specific-heat-capacity", SPECIFIC_HEAT_DIMS);
    let cp_32f = query_verified(
        &nbs_pack,
        &cp_key,
        &q_nbs_specimen
            .clone()
            .with_quantity("temperature", abs_temp_spec(), 273.15)
            .expect("32 F"),
    );
    let cp_300f = query_verified(
        &nbs_pack,
        &cp_key,
        &q_nbs_specimen
            .clone()
            .with_quantity("temperature", abs_temp_spec(), 422.039)
            .expect("300 F"),
    );
    // Linear cp(T) => exact trapezoidal integral equals midpoint * delta_T.
    let integrated_dh = 0.5 * (cp_32f + cp_300f) * (422.039 - 273.15);
    let table18_h = query_verified(
        &nbs_pack,
        &PropertyKey::new("specific-enthalpy", ENTHALPY_DIMS),
        &q_nbs_specimen
            .clone()
            .with_quantity("temperature", abs_temp_spec(), 422.039)
            .expect("300 F"),
    );
    assert!(
        ((integrated_dh - table18_h) / table18_h).abs() < 2.0e-3,
        "NBS MP 97 integral cp dT ({integrated_dh:.1} J/kg) must match Table 18 enthalpy ({table18_h:.1} J/kg)"
    );

    // 2. Verify AC_B 16 mm central-bulk vs corner edge-zone thermal bias (17%) & diffusivity closure.
    let q_central = acb16_base_query(1.0)
        .with_quantity("temperature", abs_temp_spec(), 300.55)
        .expect("T");
    let q_edge = acb16_base_query(0.0)
        .with_quantity("temperature", abs_temp_spec(), 300.35)
        .expect("T");
    let k_central = query_verified(
        &acb16_pack,
        &semantic_thermal_conductivity_key("thermal-conductivity"),
        &q_central,
    );
    let cv_central = query_verified(
        &acb16_pack,
        &PropertyKey::new("volumetric-capacity", VOLUMETRIC_CAPACITY_DIMS),
        &q_central,
    );
    let a_central = query_verified(
        &acb16_pack,
        &PropertyKey::new("thermal-diffusivity", DIFFUSIVITY_DIMS),
        &q_central,
    );
    let k_edge = query_verified(
        &acb16_pack,
        &semantic_thermal_conductivity_key("thermal-conductivity"),
        &q_edge,
    );
    assert!(((k_central / cv_central - a_central) / a_central).abs() < 2.0e-3);
    assert!(
        (k_central - k_edge) / k_central > 0.16,
        "corner edge zone (1.661 W/mK) must remain separated from central bulk (2.001 W/mK)"
    );

    // 3. Steady-state 3-layer composite pavement solve across a 12x conductivity jump:
    //    50 mm AC_B 16 mm limestone (k=2.001) + 4 mm pure bitumen tack membrane (Jacob, k~0.168)
    //    + 80 mm neat HMA (Doruk 2026, k~1.782).
    let q_jacob = dimless(
        QueryPoint::new(),
        &[
            ("pure-binder-no-aggregate", 1.0),
            ("mineral-matter-mass-fraction", 0.0),
            ("moisture-conditioned", 0.0),
            ("source-jacob1926-bitumen", 1.0),
        ],
    );
    let q_doruk = dimless(
        QueryPoint::new(),
        &[
            ("mixture-hma-neat-doruk2026", 1.0),
            ("pavement-mixture-with-aggregate", 1.0),
            ("binder-content-mass-fraction", 0.060),
            ("air-void-fraction", 0.0444),
            ("vma-fraction", 0.1540),
            ("vfa-fraction", 0.7120),
            ("compaction-marshall-design", 1.0),
            ("moisture-conditioned", 0.0),
        ],
    );
    let steady_layers = vec![
        EnvelopeLayerSpec {
            name: "acb16-limestone-wearing".into(),
            thickness_m: 0.050,
            cells: 10,
            pack: acb16_pack.clone(),
            conductivity_key: semantic_thermal_conductivity_key("thermal-conductivity"),
            capacity_source: LayerHeatCapacitySource::SteadyOnly,
            base_query: acb16_base_query(1.0),
            temperature_axis: Some(("temperature".into(), Some(abs_temp_spec()))),
            selection: SelectionPolicy::SingleClaimOnly,
            contact_resistance_after_m2_k_w: 0.0,
        },
        EnvelopeLayerSpec {
            name: "pure-bitumen-tack-membrane".into(),
            thickness_m: 0.004,
            cells: 4,
            pack: nbs_pack.clone(),
            conductivity_key: semantic_thermal_conductivity_key("thermal-conductivity"),
            capacity_source: LayerHeatCapacitySource::SteadyOnly,
            base_query: q_jacob.clone(),
            temperature_axis: Some(("temperature".into(), Some(abs_temp_spec()))),
            selection: SelectionPolicy::SingleClaimOnly,
            contact_resistance_after_m2_k_w: 0.0,
        },
        EnvelopeLayerSpec {
            name: "neat-hma-base-doruk".into(),
            thickness_m: 0.080,
            cells: 10,
            pack: doruk_pack.clone(),
            conductivity_key: semantic_thermal_conductivity_key("thermal-conductivity"),
            capacity_source: LayerHeatCapacitySource::SteadyOnly,
            base_query: q_doruk.clone(),
            temperature_axis: Some(("temperature".into(), Some(abs_temp_spec()))),
            selection: SelectionPolicy::SingleClaimOnly,
            contact_resistance_after_m2_k_w: 0.0,
        },
    ];
    let cfg = EnvelopeSolveConfig::default();
    let gate = CancelGate::new_clock_free();
    let pool = ArenaPool::new(ArenaConfig::default());
    pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 0xB12_0001,
                kernel_id: 0xB12,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        let steady = solve_steady_layered_wall(
            &steady_layers,
            1.0,
            WallFaceBoundary::Dirichlet { temperature_k: 300.65 },
            WallFaceBoundary::Dirichlet { temperature_k: 299.55 },
            &cfg,
            &cx,
        )
        .expect("steady 3-layer asphalt pavement solve");
        let steady_replay = solve_steady_layered_wall(
            &steady_layers,
            1.0,
            WallFaceBoundary::Dirichlet { temperature_k: 300.65 },
            WallFaceBoundary::Dirichlet { temperature_k: 299.55 },
            &cfg,
            &cx,
        )
        .expect("steady replay");
        assert_eq!(steady, steady_replay);
        for (&ta, &tb) in steady
            .cell_temperatures_k
            .iter()
            .zip(&steady_replay.cell_temperatures_k)
        {
            assert_eq!(ta.to_bits(), tb.to_bits());
        }
        assert!(
            steady.energy_balance_residual_w_m2.abs() < 1.0e-10,
            "steady flux balance residual {} too large",
            steady.energy_balance_residual_w_m2
        );
        // Analytical 3-layer series thermal resistance check: even though bitumen tack is only 4 mm
        // (3% of thickness), its 12x lower conductivity accounts for ~25% of total thermal resistance!
        let k_bit_300 = query_verified(
            &nbs_pack,
            &semantic_thermal_conductivity_key("thermal-conductivity"),
            &q_jacob
                .clone()
                .with_quantity("temperature", abs_temp_spec(), 300.10)
                .expect("T"),
        );
        let k_dor_300 = query_verified(
            &doruk_pack,
            &semantic_thermal_conductivity_key("thermal-conductivity"),
            &q_doruk
                .clone()
                .with_quantity("temperature", abs_temp_spec(), 299.80)
                .expect("T"),
        );
        let r_expected = 0.050 / k_central + 0.004 / k_bit_300 + 0.080 / k_dor_300;
        let q_expected = (300.65 - 299.55) / r_expected;
        assert!(
            ((steady.indoor_flux_w_m2 - q_expected) / q_expected).abs() < 5.0e-3,
            "steady flux {:.4} vs analytic series {:.4} W/m^2",
            steady.indoor_flux_w_m2,
            q_expected
        );
        assert!((0.004 / k_bit_300) / r_expected > 0.22);

        // 4. Out-of-domain temperature refusal on steady solve (Doruk HMA valid only to 313.15 K).
        let err_oor = solve_steady_layered_wall(
            &steady_layers,
            1.0,
            WallFaceBoundary::Dirichlet { temperature_k: 325.0 },
            WallFaceBoundary::Dirichlet { temperature_k: 300.0 },
            &cfg,
            &cx,
        )
        .expect_err("temperature above declared pack validity must refuse");
        assert!(matches!(err_oor, BuildingEnvelopeError::MatDbRefused { .. }));

        // 5. Transient SDIRK2 solve on AC_B 16 mm limestone pavement slab (both VolumetricCapacity and
        //    DensityTimesSpecificHeat paths!), verifying energy closure, replay, and cancellation.
        let make_transient_layer = |cap: LayerHeatCapacitySource| {
            vec![EnvelopeLayerSpec {
                name: "acb16-limestone-slab".into(),
                thickness_m: 0.100,
                cells: 16,
                pack: acb16_pack.clone(),
                conductivity_key: semantic_thermal_conductivity_key("thermal-conductivity"),
                capacity_source: cap,
                base_query: acb16_base_query(1.0),
                temperature_axis: Some(("temperature".into(), Some(abs_temp_spec()))),
                selection: SelectionPolicy::SingleClaimOnly,
                contact_resistance_after_m2_k_w: 0.0,
            }]
        };
        let layers_cv = make_transient_layer(LayerHeatCapacitySource::VolumetricCapacity {
            key: PropertyKey::new("volumetric-capacity", VOLUMETRIC_CAPACITY_DIMS),
        });
        let layers_rho_cp = make_transient_layer(LayerHeatCapacitySource::DensityTimesSpecificHeat {
            density_key: PropertyKey::new("density", DENSITY_DIMS),
            specific_heat_key: cp_key.clone(),
        });

        let init_t = vec![299.65; 16];
        let tr_bcs = |_t: f64| {
            (
                WallFaceBoundary::Dirichlet { temperature_k: 300.65 },
                WallFaceBoundary::Convective {
                    h_w_m2_k: 8.0,
                    ambient_temp_k: 299.65,
                },
            )
        };
        let tr_cv = solve_transient_layered_wall(
            &layers_cv,
            1.0,
            &init_t,
            100.0,
            18,
            tr_bcs,
            &cfg,
            &cx,
        )
        .expect("transient AC_B 16 mm solve via volumetric capacity");
        let tr_cv_replay = solve_transient_layered_wall(
            &layers_cv,
            1.0,
            &init_t,
            100.0,
            18,
            tr_bcs,
            &cfg,
            &cx,
        )
        .expect("transient replay");
        let tr_rho_cp = solve_transient_layered_wall(
            &layers_rho_cp,
            1.0,
            &init_t,
            100.0,
            18,
            tr_bcs,
            &cfg,
            &cx,
        )
        .expect("transient AC_B 16 mm solve via density*cp");

        assert_eq!(tr_cv, tr_cv_replay);
        for (&ta, &tb) in tr_cv
            .final_temperatures_k
            .iter()
            .zip(&tr_cv_replay.final_temperatures_k)
        {
            assert_eq!(ta.to_bits(), tb.to_bits());
        }
        assert!(
            tr_cv.cumulative_energy_residual_j.abs()
                < 1.0e-6 * tr_cv.cumulative_stored_change_j.abs().max(1.0),
            "SDIRK2 energy closure error {:.3e} J",
            tr_cv.cumulative_energy_residual_j
        );
        assert!(
            tr_cv.cumulative_stored_change_j > 50_000.0,
            "expected >50 kJ stored in 100 mm slab over 1800 s, got {:.1} J",
            tr_cv.cumulative_stored_change_j
        );
        for (&ta, &tb) in tr_cv
            .final_temperatures_k
            .iter()
            .zip(&tr_rho_cp.final_temperatures_k)
        {
            assert!(
                (ta - tb).abs() < 1.0e-5,
                "cv vs rho*cp transient temperature mismatch: {ta} vs {tb}"
            );
        }

        // Cooperative cancellation check on transient thermal solve.
        let cancel_gate = CancelGate::new_clock_free();
        cancel_gate.request();
        let cx_cancelled = Cx::new(
            &cancel_gate,
            arena,
            StreamKey {
                seed: 0xB12_0002,
                kernel_id: 0xB12,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        let err_cancel = solve_transient_layered_wall(
            &layers_cv,
            1.0,
            &init_t,
            100.0,
            18,
            |_t| {
                (
                    WallFaceBoundary::Dirichlet { temperature_k: 300.65 },
                    WallFaceBoundary::Dirichlet { temperature_k: 299.65 },
                )
            },
            &cfg,
            &cx_cancelled,
        )
        .expect_err("pre-cancelled transient solve must refuse");
        assert!(matches!(err_cancel, BuildingEnvelopeError::Cancelled));

        // 6. Missing heat capacity MUST block transient solves while steady succeeds!
        let doruk_auto = vec![EnvelopeLayerSpec {
            name: "doruk-hma-no-cp".into(),
            thickness_m: 0.080,
            cells: 8,
            pack: doruk_pack,
            conductivity_key: semantic_thermal_conductivity_key("thermal-conductivity"),
            capacity_source: LayerHeatCapacitySource::Auto,
            base_query: q_doruk,
            temperature_axis: Some(("temperature".into(), Some(abs_temp_spec()))),
            selection: SelectionPolicy::SingleClaimOnly,
            contact_resistance_after_m2_k_w: 0.0,
        }];
        let doruk_steady = solve_steady_layered_wall(
            &doruk_auto,
            1.0,
            WallFaceBoundary::Dirichlet { temperature_k: 310.15 },
            WallFaceBoundary::Dirichlet { temperature_k: 295.15 },
            &cfg,
            &cx,
        )
        .expect("Doruk neat HMA steady solve must succeed without Cp");
        assert!(doruk_steady.indoor_flux_w_m2 > 300.0);
        let doruk_transient_err = solve_transient_layered_wall(
            &doruk_auto,
            1.0,
            &vec![298.15; 8],
            100.0,
            6,
            |_t| {
                (
                    WallFaceBoundary::Dirichlet { temperature_k: 308.15 },
                    WallFaceBoundary::Dirichlet { temperature_k: 298.15 },
                )
            },
            &cfg,
            &cx,
        )
        .expect_err("Doruk neat HMA transient solve must refuse due to missing heat capacity");
        assert!(matches!(
            doruk_transient_err,
            BuildingEnvelopeError::MissingHeatCapacityForTransient { .. }
        ));

        // Jacob 1926 pure bitumen specimen (has k and rho, lacks Cp on that specimen) must ALSO refuse
        // transient heat without silently borrowing NBS calorimetry Cp!
        let jacob_auto = vec![EnvelopeLayerSpec {
            name: "jacob-bitumen-no-cp".into(),
            thickness_m: 0.010,
            cells: 4,
            pack: nbs_pack,
            conductivity_key: semantic_thermal_conductivity_key("thermal-conductivity"),
            capacity_source: LayerHeatCapacitySource::Auto,
            base_query: q_jacob,
            temperature_axis: Some(("temperature".into(), Some(abs_temp_spec()))),
            selection: SelectionPolicy::SingleClaimOnly,
            contact_resistance_after_m2_k_w: 0.0,
        }];
        let jacob_steady = solve_steady_layered_wall(
            &jacob_auto,
            1.0,
            WallFaceBoundary::Dirichlet { temperature_k: 333.15 },
            WallFaceBoundary::Dirichlet { temperature_k: 298.15 },
            &cfg,
            &cx,
        )
        .expect("Jacob pure bitumen steady solve succeeds over [293.15, 353.15] K");
        assert!(jacob_steady.indoor_flux_w_m2 > 500.0);
        let jacob_transient_err = solve_transient_layered_wall(
            &jacob_auto,
            1.0,
            &vec![298.15; 4],
            50.0,
            6,
            |_t| {
                (
                    WallFaceBoundary::Dirichlet { temperature_k: 323.15 },
                    WallFaceBoundary::Dirichlet { temperature_k: 298.15 },
                )
            },
            &cfg,
            &cx,
        )
        .expect_err("Jacob pure bitumen transient solve must refuse without specimen-matched Cp");
        assert!(
            matches!(
                &jacob_transient_err,
                BuildingEnvelopeError::MatDbRefused { property, .. }
                    if property == "specific-heat-capacity"
            ),
            "expected specimen-mismatch MatDbRefused on specific-heat-capacity, got {jacob_transient_err:?}"
        );
    });
}

#[test]
fn b12_moisture_air_voids_gradation_and_compaction_state_discipline() {
    let store = build_reopened_b12_store("moisture-compaction");
    let pack = load_card(&store, MIX_WMA12P5_MOISTURE).claims_pack().clone();

    let its_query = |std_grad: f64, moisture_cond: f64, air_voids: f64| {
        dimless(
            QueryPoint::new(),
            &[
                ("mixture-wma12p5-control", 1.0),
                ("pavement-mixture-with-aggregate", 1.0),
                ("aggregate-gradation-standard", std_grad),
                ("binder-content-mass-fraction", 0.054),
                ("air-void-fraction", air_voids),
                ("compaction-gyratory-600kpa", 1.0),
                ("short-term-aged-135c-2h", 1.0),
                ("moisture-conditioned", moisture_cond),
            ],
        )
        .with_quantity("nmas", QuantitySpec::dimensional(LENGTH_DIMS), 0.0125)
        .expect("nmas")
        .with_quantity("temperature", abs_temp_spec(), 298.15)
        .expect("25 C")
    };

    let its_key = PropertyKey::new("indirect-tensile-strength", Pressure::DIMS);
    let tsr_key = PropertyKey::new("tensile-strength-ratio", Dims::NONE);

    // 1. Standard vs poor aggregate gradation under dry vs AASHTO T 283 moisture conditioning.
    let dry_std = query_verified(&pack, &its_key, &its_query(1.0, 0.0, 0.070));
    let wet_std = query_verified(&pack, &its_key, &its_query(1.0, 1.0, 0.070));
    let tsr_std = query_verified(&pack, &tsr_key, &its_query(1.0, 1.0, 0.070));

    let dry_poor = query_verified(&pack, &its_key, &its_query(0.0, 0.0, 0.070));
    let wet_poor = query_verified(&pack, &its_key, &its_query(0.0, 1.0, 0.070));
    let tsr_poor = query_verified(&pack, &tsr_key, &its_query(0.0, 1.0, 0.070));

    assert!((dry_std * 1e-6 - 0.76).abs() < 1e-9);
    assert!((wet_std * 1e-6 - 0.61).abs() < 1e-9);
    assert!((wet_std / dry_std - tsr_std).abs() < 5.0e-4);

    assert!((dry_poor * 1e-6 - 0.68).abs() < 1e-9);
    assert!((wet_poor * 1e-6 - 0.47).abs() < 1e-9);
    assert!((wet_poor / dry_poor - tsr_poor).abs() < 5.0e-4);

    assert!(wet_std < dry_std && wet_poor < dry_poor);
    assert!(
        tsr_poor < tsr_std,
        "poor aggregate gradation amplifies moisture stripping loss (TSR {tsr_poor:.3} < {tsr_std:.3})"
    );

    // 2. Field-core compaction air-void consistency: Va == 1 - Gmb / Gmm for both 4.2% and 7.1% cores.
    for &(std_grad, oac, va, expected_gmb) in &[(1.0, 0.0532, 0.042, 2421.0), (0.0, 0.0538, 0.071, 2356.0)] {
        let q_core = dimless(
            QueryPoint::new(),
            &[
                ("mixture-wma12p5-control", 1.0),
                ("pavement-mixture-with-aggregate", 1.0),
                ("aggregate-gradation-standard", std_grad),
                ("binder-content-mass-fraction", oac),
                ("air-void-fraction", va),
                ("compaction-gyratory-600kpa", 0.0),
                ("short-term-aged-135c-2h", 0.0),
                ("moisture-conditioned", 0.0),
            ],
        )
        .with_quantity("nmas", QuantitySpec::dimensional(LENGTH_DIMS), 0.0125)
        .expect("nmas")
        .with_quantity("temperature", abs_temp_spec(), 298.15)
        .expect("T");
        let gmb = query_verified(&pack, &PropertyKey::new("density", DENSITY_DIMS), &q_core);
        let gmm = query_verified(
            &pack,
            &PropertyKey::new("theoretical-maximum-density", DENSITY_DIMS),
            &q_core,
        );
        assert!((gmb - expected_gmb).abs() < 1e-9);
        let derived_va = 1.0 - gmb / gmm;
        assert!(
            (derived_va - va).abs() < 5.0e-4,
            "field core Va={va} must match 1 - Gmb/Gmm = {derived_va:.4}"
        );
    }

    // 3. Explicit refusals: wrong air voids (4.0% on 7.0% gyratory ITS) and omitted moisture axis!
    assert!(
        pack.claims()
            .query_typed(&its_key, &its_query(1.0, 0.0, 0.040), SelectionPolicy::SingleClaimOnly)
            .is_err(),
        "4.0% air-void query must refuse against 7.0% air-void gyratory ITS specimen"
    );
    let q_missing_moisture = dimless(
        QueryPoint::new(),
        &[
            ("mixture-wma12p5-control", 1.0),
            ("pavement-mixture-with-aggregate", 1.0),
            ("aggregate-gradation-standard", 1.0),
            ("binder-content-mass-fraction", 0.054),
            ("air-void-fraction", 0.070),
            ("compaction-gyratory-600kpa", 1.0),
            ("short-term-aged-135c-2h", 1.0),
        ],
    )
    .with_quantity("nmas", QuantitySpec::dimensional(LENGTH_DIMS), 0.0125)
    .expect("nmas")
    .with_quantity("temperature", abs_temp_spec(), 298.15)
    .expect("T");
    assert!(
        pack.claims()
            .query_typed(&its_key, &q_missing_moisture, SelectionPolicy::SingleClaimOnly)
            .is_err(),
        "omitting moisture-conditioned axis must refuse (dry and wet ITS are distinct states)"
    );
}
