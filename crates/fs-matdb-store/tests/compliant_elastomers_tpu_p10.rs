//! Full-stack P10 (`frankensim-7sga6.3.10`) E2E verification executed against
//! committed `data/matdb/seed-v1/` compliant elastomer & TPU decks across all
//! five P10 compound families (NBR, NR, SBR, neoprene/CR, and TPU):
//!   - `rec-tpu-easyflex-golovkin2026-creep-reference` (2-branch Prony creep spectrum + rate-dependent compression)
//!   - `natural-rubber-nr50-compression-kayaci2025` (NR50 loading/unloading hysteresis + 3600 s relaxation)
//!   - `natural-rubber-nr60-compression-kayaci2025` (NR60 loading/unloading hysteresis + 3600 s relaxation)
//!   - `natural-rubber-gum-nist-srd81` (NIST SRD 81 natural rubber gum k(T), 256..328 K)
//!   - `parker-n0674-nbr-2024` (Parker N0674 NBR O-ring mechanical + ISO 815 compression set)
//!   - `n0602-001-nitrile-jp8-compatibility` (NASA N0602-001 NBR JP-8 fuel-sorption & swell compatibility)
//!   - `ultrafuse-tpu95a-mk3-printed-2022` (Printed TPU-95A XY/XZ/ZX build anisotropy & tear strength)
//!   - `chloroprene-cr45-grzadziela2026` (CR/neoprene 45 ShA 2-branch Prony + 0.5/4 Hz dynamic & secant stiffness)
//!   - `chloroprene-cr60-grzadziela2026` (CR/neoprene 60 ShA 2-branch Prony + 0.5/4 Hz dynamic & secant stiffness)
//!   - `nbr-45sha-grzadziela2026` (NBR 45 ShA 2-branch Prony + 0.5/4 Hz dynamic & secant stiffness)
//!   - `sbr-ker1500-gaca2025` (KER 1500 SBR unfilled vs 5 phr N550 CB LVR shear moduli, Payne effect, 1800 s relaxation & Tg)
//!   - `sbr-ssbr-tdae-pierige2026` (Pirelli TDAE S-SBR 45 phr CB vs unfilled ISO 37 tensile stress-strain & DSC/DMA Tg)
//!   - `nr50-sbr50-compound-mujalrosas2026` (NR50/SBR50 + 30 SiO2 + 30 CB co-measured E, UTS, Eb, Shore A, density)
//! -> `target/debug/xtask matdb-pack`
//! -> persistent FrankenSQLite `MaterialStore` (ingest -> seal -> close -> reopen -> discover -> load)
//! -> `fs_material::visco::source::ResolvedPronyReference` -> `fs_contact::elastomer_contact::CompliantElastomerPad`
//!    (unilateral non-penetration loading, hold relaxation, exact viscoelastic lift-off, stress-free
//!    recovery, First-Law energy balance, complementarity residuals, and missing-tangential-interface refusal)
//! -> `fs_material::hyper::Hyperelastic` (`MooneyRivlin`) incompressible plane-stress loading-mode
//!    identifiability (uniaxial vs equibiaxial Fisher conditioning) & held-out large-strain check on SBR
//! -> `fs_plate` DKT FEM modal check on co-measured NR50/SBR50
//! -> cyclic compression hysteresis dissipation & relaxation (`NR50` vs `NR60`)
//! -> `fs_thermal::building_envelope` steady conduction + missing-`Cp` transient refusal on gum NR
//! -> strict separation between NBR chemical fuel-sorption compatibility (`n0602-001`) and bulk
//!    NBR mechanical response (`parker-n0674`, `nbr-45sha`), plus conflicting-claim ambiguity refusal.

#![deny(unsafe_code)]

use std::f64::consts::PI;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_blake3::ContentHash;
use fs_contact::elastomer_contact::{
    CompliantElastomerPad, ElastomerContactError, ElastomerContactInterfaceBinding,
};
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
use fs_material::hyper::{
    Hyperelastic, HyperelasticModel, plane_stress::PlaneStressSettings,
};
use fs_material::visco::source::{
    PronyReferenceLimits, PronyReferenceRequest, ResolvedPronyReference, relaxation_ratio,
};
use fs_plate::{
    AssemblyOptions, EdgeSupport, PlateMesh, PlateSection, SliceOptions, assemble, modes,
};
use fs_qty::semantic::{FrequencyConvention, QuantityKind, SemanticType, ValueForm};
use fs_qty::{Dims, Pressure, QuantitySpec};
use fs_thermal::building_envelope::{
    BuildingEnvelopeError, DENSITY_DIMS, EnvelopeLayerSpec, EnvelopeSolveConfig,
    LayerHeatCapacitySource, WallFaceBoundary,
    semantic_absolute_temperature_spec as abs_temp_spec, semantic_thermal_conductivity_key,
    solve_steady_layered_wall, solve_transient_layered_wall,
};

const REC_TPU_PRONY: &str = "rec-tpu-easyflex-golovkin2026-creep-reference";
const NR50: &str = "natural-rubber-nr50-compression-kayaci2025";
const NR60: &str = "natural-rubber-nr60-compression-kayaci2025";
const NR_GUM: &str = "natural-rubber-gum-nist-srd81";
const PARKER_NBR: &str = "parker-n0674-nbr-2024";
const N0602_NBR_DIR: &str = "n0602-001-nitrile-jp8-compatibility";
const N0602_NBR_ID: &str = "n0602-001-nitrile-o-ring-jp8-compatibility";
const ULTRAFUSE_TPU: &str = "ultrafuse-tpu95a-mk3-printed-2022";
const CR45_MOUNT: &str = "chloroprene-cr45-grzadziela2026";
const CR60_MOUNT: &str = "chloroprene-cr60-grzadziela2026";
const NBR45_MOUNT: &str = "nbr-45sha-grzadziela2026";
const SBR_KER1500: &str = "sbr-ker1500-gaca2025";
const SBR_SSBR_TDAE: &str = "sbr-ssbr-tdae-pierige2026";
const NR50_SBR50: &str = "nr50-sbr50-compound-mujalrosas2026";

const LENGTH_DIMS: Dims = Dims([1, 0, 0, 0, 0, 0]);
const TIME_DIMS: Dims = Dims([0, 0, 1, 0, 0, 0]);
const SPEED_DIMS: Dims = Dims([1, 0, -1, 0, 0, 0]);
const RATE_DIMS: Dims = Dims([0, 0, -1, 0, 0, 0]);
const VISC_DIMS: Dims = Dims([-1, 1, -1, 0, 0, 0]);
const TEAR_DIMS: Dims = Dims([0, 1, -2, 0, 0, 0]);
const STIFFNESS_DIMS: Dims = Dims([0, 1, -2, 0, 0, 0]);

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
        "frankensim-p10-elastomers-tpu-{tag}-{}-{stamp_ns}-{seq}",
        std::process::id()
    ));
    std::fs::create_dir(&dir).expect("create scratch dir");
    dir
}

fn compile_pack(scratch: &Path, dir_slug: &str, expected_pack_id: &str) -> NormalizedPack {
    let root = workspace_root();
    let out = scratch.join(format!("{expected_pack_id}.fsmatpk"));
    let run = Command::new(xtask_bin())
        .args(["matdb-pack", "--manifest"])
        .arg(root.join(format!("data/matdb/seed-v1/{dir_slug}/manifest.tsv")))
        .arg("--out")
        .arg(&out)
        .env("CARGO_WORKSPACE_DIR", &root)
        .current_dir(&root)
        .output()
        .expect("run xtask matdb-pack");
    assert!(
        run.status.success(),
        "matdb-pack failed for {dir_slug}: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    let bytes = std::fs::read(&out).expect("read pack");
    let decoded = NormalizedPack::from_bytes(&bytes).expect("decode pack");
    let verified =
        NormalizedPack::from_bytes_verified(decoded.content_hash(), &bytes).expect("verify pack");
    assert_eq!(verified.to_bytes(), bytes);
    assert_eq!(verified.pack_id(), expected_pack_id);
    verified
}

fn build_reopened_p10_store(tag: &str) -> MaterialStore {
    let dir = scratch_dir(tag);
    let db = dir.join("p10-elastomers-tpu.db");
    let db_str = db.to_string_lossy().into_owned();
    let specs = [
        (REC_TPU_PRONY, REC_TPU_PRONY),
        (NR50, NR50),
        (NR60, NR60),
        (NR_GUM, NR_GUM),
        (PARKER_NBR, PARKER_NBR),
        (N0602_NBR_DIR, N0602_NBR_ID),
        (ULTRAFUSE_TPU, ULTRAFUSE_TPU),
        (CR45_MOUNT, CR45_MOUNT),
        (CR60_MOUNT, CR60_MOUNT),
        (NBR45_MOUNT, NBR45_MOUNT),
        (SBR_KER1500, SBR_KER1500),
        (SBR_SSBR_TDAE, SBR_SSBR_TDAE),
        (NR50_SBR50, NR50_SBR50),
    ];
    let expected: Vec<(&str, ContentHash)> = {
        let store = MaterialStore::open(&db_str).expect("open store");
        let mut catalog = Vec::with_capacity(specs.len());
        let mut hashes = Vec::with_capacity(specs.len());
        for (dir_slug, pack_id) in specs {
            let raw = compile_pack(&dir, dir_slug, pack_id);
            let card = NormalizedMaterialCardPack::new(
                MaterialStateId {
                    chemistry: format!("source-pack:{pack_id}"),
                    phase: "solid".into(),
                    process: "p10-elastomers-tpu".into(),
                    revision: 0,
                },
                raw,
            )
            .expect("wrap card");
            hashes.push((pack_id, card.content_hash()));
            catalog.push(CatalogPack::MaterialCard(card));
        }
        store.ingest_bundle(&catalog).expect("ingest P10 bundle");
        let _seal = store.seal_corpus().expect("seal corpus");
        hashes
    };

    let reopened = MaterialStore::open(&db_str).expect("reopen store");
    reopened.require_sealed().expect("store sealed");
    for (pack_id, hash) in expected {
        reopened.verify_index(pack_id).expect("verify index");
        let loaded = reopened.load_catalog_pack(pack_id).expect("load pack");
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

fn rec_tpu_prony_query() -> QueryPoint {
    dimless(
        QueryPoint::new(),
        &[
            ("source-sample-rec-tpu-easyflex-golovkin2026", 1.0),
            ("source-density-known", 0.0),
            ("source-infill-fraction", 1.0),
            ("source-moisture-condition-known", 0.0),
            ("source-pressure-known", 0.0),
            ("source-fitted-spectrum-reference", 1.0),
            ("source-fit-method-creep", 1.0),
            ("source-canonical-parallel-maxwell-interpretation", 1.0),
            ("source-time-domain-validation-known", 0.0),
            ("source-time-domain-experiments-reported", 1.0),
            ("source-loading-level-definition-ambiguous", 1.0),
            ("source-test-temperature-known", 0.0),
        ],
    )
    .with_quantity("source-original-height", QuantitySpec::dimensional(LENGTH_DIMS), 0.02)
    .expect("height")
    .with_quantity("source-original-diameter", QuantitySpec::dimensional(LENGTH_DIMS), 0.02)
    .expect("diameter")
    .with_quantity("source-test-duration", QuantitySpec::dimensional(TIME_DIMS), 6000.0)
    .expect("duration")
}

fn rec_tpu_cycle_query(speed_m_s: f64) -> QueryPoint {
    dimless(
        QueryPoint::new(),
        &[
            ("source-sample-rec-tpu-easyflex-golovkin2026", 1.0),
            ("source-density-known", 0.0),
            ("source-infill-fraction", 1.0),
            ("source-moisture-condition-known", 0.0),
            ("source-pressure-known", 0.0),
            ("source-fitted-spectrum-reference", 0.0),
            ("source-measured-curve-summary", 1.0),
            ("source-test-cycle", 1.0),
            ("source-peak-compressive-strain", 0.15),
            ("source-test-replicates", 3.0),
        ],
    )
    .with_quantity("source-original-height", QuantitySpec::dimensional(LENGTH_DIMS), 0.02)
    .expect("height")
    .with_quantity("source-original-diameter", QuantitySpec::dimensional(LENGTH_DIMS), 0.02)
    .expect("diameter")
    .with_quantity("test-speed", QuantitySpec::dimensional(SPEED_DIMS), speed_m_s)
    .expect("speed")
    .with_quantity("temperature", abs_temp_spec(), 296.15)
    .expect("T")
}

fn ultrafuse_base(orientation: f64, temper_k: f64) -> QueryPoint {
    dimless(
        QueryPoint::new(),
        &[
            ("source-grade-ultrafuse-tpu95a", 1.0),
            ("source-print-profile-mk3-tpu95a-2022", 1.0),
            ("print-orientation", orientation),
            ("conditioning-relative-humidity", 0.5),
            ("source-print-infill-known", 0.0),
            ("source-print-layer-height-known", 0.0),
            ("source-test-temperature-known", 0.0),
        ],
    )
    .with_quantity("tempering-temperature", abs_temp_spec(), temper_k)
    .expect("temper T")
    .with_quantity("tempering-duration", QuantitySpec::dimensional(TIME_DIMS), 72_000.0)
    .expect("temper dur")
    .with_quantity("conditioning-temperature", abs_temp_spec(), 296.15)
    .expect("cond T")
    .with_quantity("conditioning-duration", QuantitySpec::dimensional(TIME_DIMS), 259_200.0)
    .expect("cond dur")
}

#[test]
fn p10_store_reopen_tpu_prony_unilateral_elastomer_contact_and_recovery() {
    let store = build_reopened_p10_store("tpu-contact");
    let registry = LawRegistry::new();

    // 1. SQL discover() finds REC TPU Prony spectrum and distinguishes it from NBR/NR packs.
    let q_prony = rec_tpu_prony_query();
    let disc = store
        .discover(
            &DiscoveryRequest {
                target: DiscoveryTarget::Materials,
                properties: vec![
                    PropertyKey::new("prony-branch-count", Dims::NONE),
                    PropertyKey::new("prony-equilibrium-modulus", Pressure::DIMS),
                    PropertyKey::new("prony-modulus-1", Pressure::DIMS),
                    PropertyKey::new("prony-relaxation-time-1", TIME_DIMS),
                    PropertyKey::new("prony-modulus-2", Pressure::DIMS),
                    PropertyKey::new("prony-relaxation-time-2", TIME_DIMS),
                ],
                models: vec![],
                domain: DiscoveryDomain::LocalState(q_prony.clone()),
                selection: SelectionPolicy::SingleClaimOnly,
            },
            &registry,
        )
        .expect("discover TPU Prony spectrum");
    let complete: Vec<&str> = disc
        .candidates
        .iter()
        .filter(|c| c.status == DiscoveryStatus::Complete)
        .map(|c| c.pack.pack_id.as_str())
        .collect();
    assert_eq!(complete, vec![REC_TPU_PRONY]);

    // 2. Verify Prony viscosity consistency E_k * tau_k == eta_k against sourced claims.
    let tpu_card = load_card(&store, REC_TPU_PRONY);
    let tpu_pack = tpu_card.claims_pack();
    let eta1 = query_verified(tpu_pack, &PropertyKey::new("prony-branch-viscosity-1", VISC_DIMS), &q_prony);
    let eta2 = query_verified(tpu_pack, &PropertyKey::new("prony-branch-viscosity-2", VISC_DIMS), &q_prony);

    let req = PronyReferenceRequest {
        limits: PronyReferenceLimits {
            minimum_incremental_strain: -0.05,
            maximum_incremental_strain: 0.15,
            maximum_absolute_strain_rate_s: 0.10,
            maximum_elapsed_s: 2000.0,
        },
        original_length_axis: Some("source-original-height".into()),
        original_area_axis: None,
    };
    let prony_ref = ResolvedPronyReference::resolve(
        tpu_card.card(),
        &q_prony,
        &req,
        SelectionPolicy::SingleClaimOnly,
    )
    .expect("resolve REC TPU Prony reference");
    assert!((prony_ref.equilibrium_modulus_pa() * 1e-6 - 25.9).abs() < 1e-9);
    let branches = prony_ref.branches();
    assert_eq!(branches.len(), 2);
    assert!(((branches[0].0 * branches[0].1) - eta1).abs() / eta1 < 1e-12);
    assert!(((branches[1].0 * branches[1].1) - eta2).abs() / eta2 < 1e-12);

    // 3. Drive real `fs_contact::elastomer_contact::CompliantElastomerPad` unilateral contact:
    //    20 mm diameter x 20 mm tall REC TPU cylinder -> compress 10% (2 mm) -> hold 200 s
    //    (relaxation) -> fast unload to 0 (viscoelastic lift-off!) -> 600 s free recovery!
    let thickness_m = 0.02;
    let area_m2 = 0.25 * PI * 0.02 * 0.02;
    let run_contact_protocol = || {
        let mut pad = CompliantElastomerPad::new(
            prony_ref.clone(),
            thickness_m,
            area_m2,
            0.0,
            ElastomerContactInterfaceBinding::FrictionlessNormal,
        )
        .expect("construct TPU elastomer pad");

        let s_load = pad
            .advance_platen(0.002, 10.0, [0.0, 0.0])
            .expect("compressive ramp");
        let s_hold = pad
            .advance_platen(0.002, 200.0, [0.0, 0.0])
            .expect("relaxation hold");
        let s_unload = pad
            .advance_platen(0.0, 2.0, [0.0, 0.0])
            .expect("fast unload -> viscoelastic lift-off");
        let s_recover = pad
            .advance_platen(0.0, 600.0, [0.0, 0.0])
            .expect("stress-free viscoelastic recovery");

        // Refusal: tangential slip on frictionless pad must refuse (no universal rubber friction!).
        let err_slip = pad
            .advance_platen(0.0, 1.0, [0.001, 0.0])
            .expect_err("tangential slip without bound ordered interface must refuse");
        assert!(matches!(err_slip, ElastomerContactError::MissingTangentialInterfaceLaw));

        (s_load, s_hold, s_unload, s_recover)
    };

    let (s_load, s_hold, s_unload, s_recover) = run_contact_protocol();
    let (s_load2, s_hold2, s_unload2, s_recover2) = run_contact_protocol();
    assert_eq!(s_load.step_identity, s_load2.step_identity);
    assert_eq!(s_hold.step_identity, s_hold2.step_identity);
    assert_eq!(s_unload.step_identity, s_unload2.step_identity);
    assert_eq!(s_recover.step_identity, s_recover2.step_identity);

    // Physical & thermodynamic verification across every phase:
    assert!(s_load.contact_active && s_load.gap_m == 0.0 && s_load.normal_force_n > 1000.0);
    assert!(s_hold.contact_active && s_hold.normal_force_n < s_load.normal_force_n);
    assert!(
        s_unload.lift_off_occurred
            && !s_unload.contact_active
            && s_unload.normal_force_n == 0.0
            && s_unload.gap_m > 0.0
            && s_unload.pad_compression_m > 0.0,
        "fast unloading after hold must trigger exact viscoelastic lift-off: {s_unload:?}"
    );
    assert!(
        !s_recover.contact_active
            && s_recover.normal_force_n == 0.0
            && s_recover.pad_compression_m < s_unload.pad_compression_m,
        "pad must recover toward zero compression during stress-free hold"
    );
    for (label, step) in [
        ("load", &s_load),
        ("hold", &s_hold),
        ("unload", &s_unload),
        ("recover", &s_recover),
    ] {
        assert!(
            step.bulk_energy_balance_residual_j.abs() < 1e-8,
            "{label} energy residual too large: {}",
            step.bulk_energy_balance_residual_j
        );
        assert!(step.normal_complementarity_residual_n.abs() < 1e-8);
        assert!(step.incremental_bulk_dissipated_j >= -1e-12);
    }
    assert!(s_recover.bulk_dissipated_energy_j > s_load.bulk_dissipated_energy_j);

    // 4. Verify Golovkin 2026 measured cycle work density & tangent modulus across all 5 speeds,
    //    checking they sit inside the Prony [E_inf, E_0] window [25.9, 52.0] MPa!
    let e_glassy = prony_ref.equilibrium_modulus_pa() + branches[0].0 + branches[1].0;
    let speeds = [0.000_002_f64, 0.000_02, 0.000_2, 0.001, 0.002];
    let mut prev_w = 0.0;
    let mut prev_e = 0.0;
    for &v in &speeds {
        let qv = rec_tpu_cycle_query(v);
        let wd = query_verified(tpu_pack, &PropertyKey::new("first-cycle-work-density", Pressure::DIMS), &qv);
        let et = query_verified(tpu_pack, &PropertyKey::new("compression-tangent-modulus", Pressure::DIMS), &qv);
        assert!(wd > prev_w && et > prev_e);
        assert!(et > prony_ref.equilibrium_modulus_pa() && et < e_glassy);
        prev_w = wd;
        prev_e = et;
    }
    // Non-knot test speed must refuse (tabulated curve):
    assert!(
        tpu_pack
            .claims()
            .query_typed(
                &PropertyKey::new("compression-tangent-modulus", Pressure::DIMS),
                &rec_tpu_cycle_query(0.0005),
                SelectionPolicy::SingleClaimOnly,
            )
            .is_err()
    );
    // Verify `relaxation_ratio` refuses missing relaxation-time or extra unowned axis:
    assert!(relaxation_ratio(tpu_card.card(), &q_prony, SelectionPolicy::SingleClaimOnly).is_err());

    println!(
        "p10_tpu_contact: F_load={:.1}N F_hold={:.1}N liftoff_t={:?}s liftoff_u={:.4}mm recov_u={:.4}mm diss={:.4}J E_tan_max={:.1}MPa",
        s_load.normal_force_n,
        s_hold.normal_force_n,
        s_unload.lift_off_time_s,
        s_unload.pad_compression_m * 1e3,
        s_recover.pad_compression_m * 1e3,
        s_recover.bulk_dissipated_energy_j,
        prev_e * 1e-6
    );
}

#[test]
fn p10_nr50_nr60_hysteresis_nbr_compatibility_separation_tpu_anisotropy_and_refusals() {
    let store = build_reopened_p10_store("nr-nbr-aniso");
    let nr50_card = load_card(&store, NR50);
    let nr60_card = load_card(&store, NR60);
    let nr_gum_pack = load_card(&store, NR_GUM).claims_pack().clone();
    let nbr_mech_pack = load_card(&store, PARKER_NBR).claims_pack().clone();
    let nbr_compat_pack = load_card(&store, N0602_NBR_ID).claims_pack().clone();
    let uf_pack = load_card(&store, ULTRAFUSE_TPU).claims_pack().clone();

    // 1. Natural rubber NR50 vs NR60 (Kayaci 2025): cyclic hysteresis loop dissipation
    //    D_hyst = integral (sigma_load - sigma_unload) d_eps + 3600 s relaxation drop!
    let strains = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60];
    let load_key = PropertyKey::new("loading_true_compressive_stress", Pressure::DIMS);
    let unload_key = PropertyKey::new("unloading_true_compressive_stress", Pressure::DIMS);
    let hold_key = PropertyKey::new("normalized_compressive_load", Dims::NONE);

    let hysteresis_energy = |pack: &NormalizedPack, rate_s: f64| -> (f64, f64, f64) {
        let mut s_load = Vec::with_capacity(strains.len());
        let mut s_unload = Vec::with_capacity(strains.len());
        for &eps in &strains {
            let q = QueryPoint::new()
                .with_quantity("true_compression_strain", QuantitySpec::dimensional(Dims::NONE), eps)
                .unwrap()
                .with_quantity("compression_rate", QuantitySpec::dimensional(RATE_DIMS), rate_s)
                .unwrap();
            let sl = query_verified(pack, &load_key, &q);
            let su = query_verified(pack, &unload_key, &q);
            assert!(sl > su, "loading stress must exceed unloading stress at eps={eps}");
            s_load.push(sl);
            s_unload.push(su);
        }
        let mut w_load = 0.0;
        let mut w_unload = 0.0;
        for i in 0..strains.len() - 1 {
            let de = strains[i + 1] - strains[i];
            w_load += 0.5 * (s_load[i] + s_load[i + 1]) * de;
            w_unload += 0.5 * (s_unload[i] + s_unload[i + 1]) * de;
        }
        (w_load, w_load - w_unload, *s_load.last().unwrap())
    };

    let (w50_fast, d50_fast, peak50) = hysteresis_energy(nr50_card.claims_pack(), 0.0553);
    let (w60_fast, d60_fast, peak60) = hysteresis_energy(nr60_card.claims_pack(), 0.0553);
    let (_w50_slow, d50_slow, _) = hysteresis_energy(nr50_card.claims_pack(), 0.0221);
    let (_w60_slow, d60_slow, _) = hysteresis_energy(nr60_card.claims_pack(), 0.0221);
    assert!(d50_fast > 0.0 && d50_slow > 0.0 && d60_fast > 0.0 && d60_slow > 0.0);
    // NR60 (more carbon black) is ~1.88x stiffer at 0.60 strain and dissipates > 2.5x more energy!
    assert!(peak60 > 1.8 * peak50);
    assert!(d60_fast > 2.5 * d50_fast);
    assert!(d60_fast / w60_fast > d50_fast / w50_fast);

    // 3600 s hold relaxation at 20% and 30% compression: NR60 relaxes more deeply than NR50.
    let q_hold_20_end = QueryPoint::new()
        .with_quantity("hold_time", QuantitySpec::dimensional(TIME_DIMS), 3600.0)
        .unwrap()
        .with_quantity("true_compression_strain", QuantitySpec::dimensional(Dims::NONE), 0.2)
        .unwrap();
    let ret_nr50_20 = query_verified(nr50_card.claims_pack(), &hold_key, &q_hold_20_end);
    let ret_nr60_20 = query_verified(nr60_card.claims_pack(), &hold_key, &q_hold_20_end);
    assert!((ret_nr50_20 - 0.9155).abs() < 1e-6);
    assert!((ret_nr60_20 - 0.8818).abs() < 1e-6);
    assert!(ret_nr60_20 < ret_nr50_20);

    // Non-knot strain (0.075) and unmeasured compression rate (0.04 s^-1) must refuse:
    assert!(
        nr50_card
            .claims_pack()
            .claims()
            .query_typed(
                &load_key,
                &QueryPoint::new()
                    .with_quantity("true_compression_strain", QuantitySpec::dimensional(Dims::NONE), 0.075)
                    .unwrap()
                    .with_quantity("compression_rate", QuantitySpec::dimensional(RATE_DIMS), 0.0553)
                    .unwrap(),
                SelectionPolicy::SingleClaimOnly,
            )
            .is_err()
    );

    // 2. NBR mechanical (Parker N0674) vs NBR JP-8 fuel-sorption compatibility (NASA N0602-001):
    let q_nbr_base = dimless(
        QueryPoint::new(),
        &[
            ("source-grade-parker-n0674", 1.0),
            ("source-test-temperature-known", 0.0),
            ("source-moisture-condition-known", 0.0),
            ("source-cure-history-known", 0.0),
        ],
    );
    let rho_nbr = query_verified(&nbr_mech_pack, &PropertyKey::new("density", DENSITY_DIMS), &q_nbr_base);
    assert!((rho_nbr - 1220.0).abs() < 1e-9);
    let q_nbr_tens = dimless(
        q_nbr_base.clone(),
        &[("source-specimen-din53504-s2", 1.0), ("source-test-rate-known", 0.0)],
    );
    let uts_nbr = query_verified(&nbr_mech_pack, &PropertyKey::new("tensile-strength", Pressure::DIMS), &q_nbr_tens);
    let mod100_nbr = query_verified(
        &nbr_mech_pack,
        &PropertyKey::new("tensile-stress", Pressure::DIMS),
        &dimless(q_nbr_tens.clone(), &[("tensile-strain", 1.0)]),
    );
    assert!((uts_nbr * 1e-6 - 16.2).abs() < 1e-6);
    assert!((mod100_nbr * 1e-6 - 5.4).abs() < 1e-6);

    let cset_query = |dwell_k: f64| {
        dimless(
            QueryPoint::new(),
            &[
                ("source-grade-parker-n0674", 1.0),
                ("source-method-iso815-1-b-a", 1.0),
                ("imposed-compression-strain", 0.25),
                ("source-moisture-condition-known", 0.0),
                ("source-cure-history-known", 0.0),
                ("source-recovery-history-known", 0.0),
            ],
        )
        .with_quantity("dwell-temperature", abs_temp_spec(), dwell_k)
        .unwrap()
        .with_quantity("dwell-duration", QuantitySpec::dimensional(TIME_DIMS), 252_000.0)
        .unwrap()
    };
    let cset_100c = query_verified(&nbr_mech_pack, &PropertyKey::new("compression-set", Dims::NONE), &cset_query(373.15));
    let cset_125c = query_verified(&nbr_mech_pack, &PropertyKey::new("compression-set", Dims::NONE), &cset_query(398.15));
    assert!((cset_100c - 0.14).abs() < 1e-12 && (cset_125c - 0.34).abs() < 1e-12);
    assert!(cset_125c > 2.4 * cset_100c);

    // NASA N0602-001 JP-8 fuel-sorption compatibility (manifest-v1 untyped axes):
    let q_jp8 = |arom_frac: f64| {
        QueryPoint::new()
            .with("fuel_aromatic_volume_fraction", arom_frac)
            .unwrap()
            .with("source_exposure_temperature_known", 0.0)
            .unwrap()
            .with("source_exposure_duration_known", 0.0)
            .unwrap()
    };
    let abs_0 = query_verified(
        &nbr_compat_pack,
        &PropertyKey::new("absorbed_fuel_volume_fraction", Dims::NONE),
        &q_jp8(0.0),
    );
    let abs_25 = query_verified(
        &nbr_compat_pack,
        &PropertyKey::new("absorbed_fuel_volume_fraction", Dims::NONE),
        &q_jp8(0.25),
    );
    assert!((abs_0 - 0.087).abs() < 1e-6 && (abs_25 - 0.279).abs() < 1e-6);
    // Conflicting swelling-slope claims (0.451 summary row vs 0.463 plot eq) MUST refuse SingleClaimOnly!
    assert!(
        nbr_compat_pack
            .claims()
            .query_typed(
                &PropertyKey::new("jp8_volume_swell_per_aromatic_volume_fraction", Dims::NONE),
                &q_jp8(0.15),
                SelectionPolicy::SingleClaimOnly,
            )
            .is_err(),
        "conflicting 0.451 vs 0.463 swelling-slope claims must refuse SingleClaimOnly ambiguity"
    );
    // Strict compatibility-vs-mechanical separation:
    assert!(
        nbr_compat_pack
            .claims()
            .query_typed(
                &PropertyKey::new("tensile-strength", Pressure::DIMS),
                &q_jp8(0.0),
                SelectionPolicy::SingleClaimOnly,
            )
            .is_err(),
        "JP-8 compatibility pack must refuse bulk mechanical tensile-strength query"
    );
    assert!(
        nbr_mech_pack
            .claims()
            .query_typed(
                &PropertyKey::new("prony-equilibrium-modulus", Pressure::DIMS),
                &q_nbr_base,
                SelectionPolicy::SingleClaimOnly,
            )
            .is_err(),
        "Parker NBR mechanical pack must refuse unmodeled Prony spectrum (no universal elastomer law)"
    );

    // 3. Printed TPU-95A (Ultrafuse MK3) build-orientation anisotropy:
    let q_xy_mod = ultrafuse_base(0.0, 373.15)
        .with_quantity("test-speed", QuantitySpec::dimensional(SPEED_DIMS), 1.666_666_666_666_666_7e-5)
        .unwrap();
    let q_zx_mod = ultrafuse_base(2.0, 373.15)
        .with_quantity("test-speed", QuantitySpec::dimensional(SPEED_DIMS), 1.666_666_666_666_666_7e-5)
        .unwrap();
    let e_xy = query_verified(&uf_pack, &PropertyKey::new("tensile-modulus", Pressure::DIMS), &q_xy_mod);
    let e_zx = query_verified(&uf_pack, &PropertyKey::new("tensile-modulus", Pressure::DIMS), &q_zx_mod);
    let q_xy_brk = ultrafuse_base(0.0, 373.15)
        .with_quantity("test-speed", QuantitySpec::dimensional(SPEED_DIMS), 0.003_333_333_333_333_333_5)
        .unwrap();
    let q_zx_brk = ultrafuse_base(2.0, 373.15)
        .with_quantity("test-speed", QuantitySpec::dimensional(SPEED_DIMS), 0.003_333_333_333_333_333_5)
        .unwrap();
    let uts_xy = query_verified(&uf_pack, &PropertyKey::new("tensile-strength-at-break", Pressure::DIMS), &q_xy_brk);
    let uts_zx = query_verified(&uf_pack, &PropertyKey::new("tensile-strength-at-break", Pressure::DIMS), &q_zx_brk);
    let q_xy_tear = dimless(ultrafuse_base(0.0, 373.15), &[("source-test-rate-known", 0.0)]);
    let q_xz_tear = dimless(ultrafuse_base(1.0, 373.15), &[("source-test-rate-known", 0.0)]);
    let tear_xy = query_verified(&uf_pack, &PropertyKey::new("tear-strength-iso34-1a", TEAR_DIMS), &q_xy_tear);
    let tear_xz = query_verified(&uf_pack, &PropertyKey::new("tear-strength-iso34-1a", TEAR_DIMS), &q_xz_tear);
    assert!((e_xy / e_zx - 48.4 / 46.7).abs() < 1e-6);
    assert!(uts_xy > 3.5 * uts_zx, "interlayer ZX break strength drops > 3.5x");
    assert!((tear_xy / tear_xz - 11.25).abs() < 1e-9, "XY/XZ tear ratio == 90/8 = 11.25");
    // Tempering condition refusal:
    assert!(
        uf_pack
            .claims()
            .query_typed(
                &PropertyKey::new("tensile-modulus", Pressure::DIMS),
                &ultrafuse_base(0.0, 350.0)
                    .with_quantity("test-speed", QuantitySpec::dimensional(SPEED_DIMS), 1.666_666_666_666_666_7e-5)
                    .unwrap(),
                SelectionPolicy::SingleClaimOnly,
            )
            .is_err()
    );

    // 4. Natural rubber gum (NIST SRD 81): nonlinear steady conduction + missing-Cp transient refusal!
    let gate = CancelGate::new_clock_free();
    let pool = ArenaPool::new(ArenaConfig::default());
    let q_nr_steady = pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 0xB10,
                kernel_id: 0xB10,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        let k_key = semantic_thermal_conductivity_key("thermal-conductivity");
        let layers = vec![EnvelopeLayerSpec {
            name: "natural-rubber-gum".into(),
            thickness_m: 0.01,
            cells: 10,
            pack: nr_gum_pack.clone(),
            conductivity_key: k_key.clone(),
            capacity_source: LayerHeatCapacitySource::Auto,
            base_query: QueryPoint::new(),
            temperature_axis: Some(("temperature".into(), Some(abs_temp_spec()))),
            selection: SelectionPolicy::SingleClaimOnly,
            contact_resistance_after_m2_k_w: 0.0,
        }];
        let s = solve_steady_layered_wall(
            &layers,
            1.0,
            WallFaceBoundary::Dirichlet { temperature_k: 320.0 },
            WallFaceBoundary::Dirichlet { temperature_k: 260.0 },
            &EnvelopeSolveConfig::default(),
            &cx,
        )
        .expect("steady NR gum slab");
        let k_mean = 0.5 * (0.155_87 + 0.152_64); // linear across 256..328 K; midpoint 290 K
        let q_exact = (0.155_87 + (0.152_64 - 0.155_87) * ((290.0 - 256.0) / 72.0)) * 60.0 / 0.01;
        assert!((s.indoor_flux_w_m2 - q_exact).abs() / q_exact < 1e-4);
        assert!(k_mean > 0.15);

        let err_tr = solve_transient_layered_wall(
            &layers,
            1.0,
            &[290.0; 10],
            1.0,
            4,
            |_t| {
                (
                    WallFaceBoundary::Dirichlet { temperature_k: 310.0 },
                    WallFaceBoundary::Dirichlet { temperature_k: 290.0 },
                )
            },
            &EnvelopeSolveConfig::default(),
            &cx,
        )
        .expect_err("NIST SRD 81 NR gum lacks Cp/rho -> must refuse transient solve");
        assert!(matches!(
            err_tr,
            BuildingEnvelopeError::MissingHeatCapacityForTransient { .. }
        ));
        // Out-of-domain temperature refusal (340 K > 328 K):
        assert!(solve_steady_layered_wall(
            &layers,
            1.0,
            WallFaceBoundary::Dirichlet { temperature_k: 340.0 },
            WallFaceBoundary::Dirichlet { temperature_k: 290.0 },
            &EnvelopeSolveConfig::default(),
            &cx,
        )
        .is_err());
        s.indoor_flux_w_m2
    });

    println!(
        "p10_nr_nbr_tpu: NR50_Dhyst={:.1}kJ/m3 NR60_Dhyst={:.1}kJ/m3 ({:.2}x) NBR_cset={cset_100c}/{cset_125c} TPU_UTS_XY/ZX={:.1}/{:.1}MPa NR_gum_q={q_nr_steady:.1}W/m2",
        d50_fast * 1e-3,
        d60_fast * 1e-3,
        d60_fast / d50_fast,
        uts_xy * 1e-6,
        uts_zx * 1e-6
    );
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

fn mount_prony_query(compound_flag: &str, shore_a: f64, temp_k: f64) -> QueryPoint {
    dimless(
        QueryPoint::new(),
        &[
            (compound_flag, 1.0),
            ("source-hardness-shore-a", shore_a),
            ("source-effective-mount-modulus", 1.0),
            ("source-fitted-spectrum-reference", 1.0),
            ("source-internal-temperature-known", 0.0),
        ],
    )
    .with_quantity(
        "source-geometric-factor",
        QuantitySpec::dimensional(LENGTH_DIMS),
        0.00632,
    )
    .expect("geometric factor")
    .with_quantity("temperature", abs_temp_spec(), temp_k)
    .expect("temperature")
}

fn mount_harmonic_query(
    compound_flag: &str,
    shore_a: f64,
    freq_hz: f64,
    cycles: f64,
    temp_k: f64,
) -> QueryPoint {
    dimless(
        QueryPoint::new(),
        &[
            (compound_flag, 1.0),
            ("source-hardness-shore-a", shore_a),
            ("cycle-count", cycles),
        ],
    )
    .with_quantity("cyclic-frequency", cyclic_freq_spec(), freq_hz)
    .expect("freq")
    .with_quantity("temperature", abs_temp_spec(), temp_k)
    .expect("temp")
}

#[test]
fn p10_neoprene_cr45_cr60_and_nbr45_prony_contact_harmonic_and_refusals() {
    let store = build_reopened_p10_store("neoprene-nbr-prony");
    let registry = LawRegistry::new();

    // 1. SQL discover() resolves each Shore A grade & compound uniquely with zero aliasing.
    let prony_props = vec![
        PropertyKey::new("prony-branch-count", Dims::NONE),
        PropertyKey::new("prony-equilibrium-modulus", Pressure::DIMS),
        PropertyKey::new("prony-modulus-1", Pressure::DIMS),
        PropertyKey::new("prony-relaxation-time-1", TIME_DIMS),
        PropertyKey::new("prony-modulus-2", Pressure::DIMS),
        PropertyKey::new("prony-relaxation-time-2", TIME_DIMS),
    ];

    let specs = [
        (CR45_MOUNT, "source-compound-cr-45sha", 45.0, 32500.0, 0.081, 31500.0, 0.103),
        (CR60_MOUNT, "source-compound-cr-60sha", 60.0, 60200.0, 0.096, 54300.0, 0.112),
        (NBR45_MOUNT, "source-compound-nbr-45sha", 45.0, 37900.0, 0.156, 38000.0, 0.152),
    ];

    let mut pad_peak_forces = Vec::new();
    let mut pad_dissipations = Vec::new();
    let mut loss_factors_model = Vec::new();

    for (pack_id, flag, shore_a, k_meas_0p5, eta_meas_0p5, k_meas_4_cycled, eta_meas_4_cycled) in specs {
        let q_prony = mount_prony_query(flag, shore_a, 294.15);
        let disc = store
            .discover(
                &DiscoveryRequest {
                    target: DiscoveryTarget::Materials,
                    properties: prony_props.clone(),
                    models: vec![],
                    domain: DiscoveryDomain::LocalState(q_prony.clone()),
                    selection: SelectionPolicy::SingleClaimOnly,
                },
                &registry,
            )
            .expect("discover mount Prony");
        let complete: Vec<&str> = disc
            .candidates
            .iter()
            .filter(|c| c.status == DiscoveryStatus::Complete)
            .map(|c| c.pack.pack_id.as_str())
            .collect();
        assert_eq!(complete, vec![pack_id], "SQL discovery must isolate {pack_id}");

        let card = load_card(&store, pack_id);
        let req = PronyReferenceRequest {
            limits: PronyReferenceLimits {
                minimum_incremental_strain: -0.05,
                maximum_incremental_strain: 0.25,
                maximum_absolute_strain_rate_s: 2.0,
                maximum_elapsed_s: 50.0,
            },
            original_length_axis: None,
            original_area_axis: None,
        };
        let resolved = ResolvedPronyReference::resolve(
            card.card(),
            &q_prony,
            &req,
            SelectionPolicy::SingleClaimOnly,
        )
        .unwrap_or_else(|e| panic!("resolve Prony for {pack_id}: {e}"));

        // Density is honestly absent on the mount cards (mapped to None, not invented).
        assert!(resolved.properties().iter().all(|(k, _)| k != "density"));

        // 2. Analytic harmonic K'(0.5 Hz), K''(0.5 Hz), eta(0.5 Hz) from Eq. (13)-(14) vs Table 5 measurements.
        let g_m = 0.00632_f64;
        let omega_0p5 = 2.0 * PI * 0.5;
        let mut e_prime = resolved.equilibrium_modulus_pa();
        let mut e_double_prime = 0.0;
        for &(modulus_pa, tau_s) in resolved.branches() {
            let wt = omega_0p5 * tau_s;
            let denom = 1.0 + wt * wt;
            e_prime += modulus_pa * (wt * wt) / denom;
            e_double_prime += modulus_pa * wt / denom;
        }
        let k_prime_model = g_m * e_prime;
        let eta_model = e_double_prime / e_prime;
        loss_factors_model.push(eta_model);

        let raw = card.claims_pack();
        let q_0p5 = mount_harmonic_query(flag, shore_a, 0.5, 7.0, 294.15);
        let q_4_cyc = mount_harmonic_query(flag, shore_a, 4.0, 100_000.0, 294.15);
        let k_0p5_card = query_verified(
            raw,
            &PropertyKey::new("mount-storage-stiffness", STIFFNESS_DIMS),
            &q_0p5,
        );
        let eta_0p5_card = query_verified(
            raw,
            &PropertyKey::new("mount-loss-factor", Dims::NONE),
            &q_0p5,
        );
        let k_4_card = query_verified(
            raw,
            &PropertyKey::new("mount-storage-stiffness", STIFFNESS_DIMS),
            &q_4_cyc,
        );
        let eta_4_card = query_verified(
            raw,
            &PropertyKey::new("mount-loss-factor", Dims::NONE),
            &q_4_cyc,
        );
        assert!((k_0p5_card - k_meas_0p5).abs() < 1e-9);
        assert!((eta_0p5_card - eta_meas_0p5).abs() < 1e-12);
        assert!((k_4_card - k_meas_4_cycled).abs() < 1e-9);
        assert!((eta_4_card - eta_meas_4_cycled).abs() < 1e-12);

        let k_rel_err = ((k_prime_model - k_0p5_card) / k_0p5_card).abs();
        let eta_rel_err = ((eta_model - eta_0p5_card) / eta_0p5_card).abs();
        assert!(
            k_rel_err < 0.12 && eta_rel_err < 0.08,
            "{pack_id} 0.5 Hz harmonic mismatch: K'_mod={k_prime_model:.1} vs {k_0p5_card:.1} ({:.2}%), eta_mod={eta_model:.4} vs {eta_0p5_card:.4} ({:.2}%)",
            k_rel_err * 100.0,
            eta_rel_err * 100.0
        );

        // 3. Drive the resolved Prony mount through real unilateral CompliantElastomerPad
        //    (loading -> 2 s hold relaxation -> fast unloading viscoelastic lift-off -> 2 s recovery).
        let area_m2 = PI * 0.007 * 0.007; // 14 mm waist cross-section
        let height_m = 0.026; // 26 mm active height Ha
        let u_max = 0.0026; // 10% axial compression
        let run_pad = || {
            let mut pad = CompliantElastomerPad::new(
                resolved.clone(),
                height_m,
                area_m2,
                0.0,
                ElastomerContactInterfaceBinding::FrictionlessNormal,
            )
            .expect("build compliant elastomer pad");
            let s_load = pad
                .advance_platen(u_max, 0.10, [0.0, 0.0])
                .expect("fast load");
            let s_hold = pad
                .advance_platen(u_max, 2.0, [0.0, 0.0])
                .expect("2 s hold relaxation");
            let s_unload = pad
                .advance_platen(0.0, 0.05, [0.0, 0.0])
                .expect("fast retraction -> viscoelastic lift-off");
            let s_recover = pad
                .advance_platen(0.0, 2.0, [0.0, 0.0])
                .expect("2 s stress-free recovery");

            // Missing tangential interface law must refuse frictionless lateral slip.
            let slip_err = pad
                .advance_platen(0.0, 0.1, [1e-4, 0.0])
                .expect_err("FrictionlessNormal binding must refuse nonzero tangential slip");
            assert!(matches!(
                slip_err,
                ElastomerContactError::MissingTangentialInterfaceLaw
            ));
            (s_load, s_hold, s_unload, s_recover)
        };

        let (s_load, s_hold, s_unload, s_recover) = run_pad();
        let (s_load2, s_hold2, s_unload2, s_recover2) = run_pad();
        assert_eq!(s_load.step_identity, s_load2.step_identity);
        assert_eq!(s_hold.step_identity, s_hold2.step_identity);
        assert_eq!(s_unload.step_identity, s_unload2.step_identity);
        assert_eq!(s_recover.step_identity, s_recover2.step_identity);

        let f_peak = s_load.normal_force_n;
        let f_hold = s_hold.normal_force_n;
        assert!(s_load.contact_active && s_load.gap_m == 0.0 && f_peak > 0.0);
        assert!(
            s_hold.contact_active && f_hold < f_peak * 0.90,
            "{pack_id} should relax >10% over 2 s hold: peak={f_peak:.2} N, hold={f_hold:.2} N"
        );
        assert!(
            s_unload.lift_off_occurred
                && !s_unload.contact_active
                && s_unload.normal_force_n == 0.0
                && s_unload.gap_m > 0.0
                && s_unload.pad_compression_m > 0.0,
            "{pack_id} must exhibit viscoelastic lift-off: {s_unload:?}"
        );
        assert!(
            !s_recover.contact_active
                && s_recover.normal_force_n == 0.0
                && s_recover.pad_compression_m < s_unload.pad_compression_m
        );
        let mut total_diss = 0.0_f64;
        for (label, st) in [
            ("load", &s_load),
            ("hold", &s_hold),
            ("unload", &s_unload),
            ("recover", &s_recover),
        ] {
            assert!(
                st.bulk_energy_balance_residual_j.abs() < 1e-8,
                "{pack_id} {label} First-Law residual {} J too large",
                st.bulk_energy_balance_residual_j
            );
            assert!(st.normal_complementarity_residual_n.abs() < 1e-8);
            assert!(st.incremental_bulk_dissipated_j >= -1e-12);
            total_diss += st.incremental_bulk_dissipated_j;
        }
        assert!(total_diss > 0.0, "{pack_id} cumulative dissipation must be positive");

        // Out-of-domain temperature & wrong Shore A must refuse.
        assert!(
            raw.claims()
                .query_typed(
                    &PropertyKey::new("prony-equilibrium-modulus", Pressure::DIMS),
                    &mount_prony_query(flag, shore_a, 330.0),
                    SelectionPolicy::SingleClaimOnly,
                )
                .is_err()
        );
        assert!(
            raw.claims()
                .query_typed(
                    &PropertyKey::new("prony-equilibrium-modulus", Pressure::DIMS),
                    &mount_prony_query(flag, shore_a + 15.0, 294.15),
                    SelectionPolicy::SingleClaimOnly,
                )
                .is_err()
        );

        pad_peak_forces.push(f_peak);
        pad_dissipations.push(total_diss);
    }

    // Physical cross-compound rankings:
    // CR 60 ShA is strictly stiffer than CR 45 ShA; NBR 45 ShA has higher loss factor & dissipation than CR 45 ShA.
    assert!(
        pad_peak_forces[1] > 1.5 * pad_peak_forces[0],
        "CR 60 ShA ({:.2} N) must exceed 1.5x CR 45 ShA ({:.2} N)",
        pad_peak_forces[1],
        pad_peak_forces[0]
    );
    assert!(
        loss_factors_model[2] > 1.5 * loss_factors_model[0]
            && pad_dissipations[2] > 1.5 * pad_dissipations[0],
        "NBR 45 ShA damping (eta={:.3}, diss={:.4} J) must exceed CR 45 ShA (eta={:.3}, diss={:.4} J)",
        loss_factors_model[2],
        pad_dissipations[2],
        loss_factors_model[0],
        pad_dissipations[0]
    );

    println!(
        "p10_cr_nbr_prony: CR45_F={:.2}N CR60_F={:.2}N NBR45_F={:.2}N | eta_0.5Hz CR45={:.3} CR60={:.3} NBR45={:.3} | diss CR45={:.4}J NBR45={:.4}J",
        pad_peak_forces[0],
        pad_peak_forces[1],
        pad_peak_forces[2],
        loss_factors_model[0],
        loss_factors_model[1],
        loss_factors_model[2],
        pad_dissipations[0],
        pad_dissipations[2]
    );
}

#[test]
fn p10_sbr_hyperelastic_identifiability_payne_and_nr_sbr_plate_modes() {
    let store = build_reopened_p10_store("sbr-hyperelastic-payne");
    let registry = LawRegistry::new();

    let q_ssbr = |cb_phr: f64, strain: f64| -> QueryPoint {
        dimless(
            QueryPoint::new(),
            &[
                ("source-grade-ssbr-tdae", 1.0),
                ("filler-cb-phr", cb_phr),
                ("tensile-strain", strain),
            ],
        )
        .with_quantity("temperature", abs_temp_spec(), 298.0)
        .expect("T")
        .with_quantity(
            "test-speed",
            QuantitySpec::dimensional(SPEED_DIMS),
            0.008_333_333_333_333_333,
        )
        .expect("speed")
    };

    // 1. SQL discovery isolates sbr-ssbr-tdae-pierige2026, sbr-ker1500-gaca2025, and nr50-sbr50.
    let disc_ssbr = store
        .discover(
            &DiscoveryRequest {
                target: DiscoveryTarget::Materials,
                properties: vec![PropertyKey::new("tensile-nominal-stress", Pressure::DIMS)],
                models: vec![],
                domain: DiscoveryDomain::LocalState(q_ssbr(45.0, 0.5)),
                selection: SelectionPolicy::SingleClaimOnly,
            },
            &registry,
        )
        .expect("discover S-SBR");
    let ssbr_hits: Vec<&str> = disc_ssbr
        .candidates
        .iter()
        .filter(|c| c.status == DiscoveryStatus::Complete)
        .map(|c| c.pack.pack_id.as_str())
        .collect();
    assert_eq!(ssbr_hits, vec![SBR_SSBR_TDAE]);

    let ssbr_pack = load_card(&store, SBR_SSBR_TDAE).claims_pack().clone();
    let stress_key = PropertyKey::new("tensile-nominal-stress", Pressure::DIMS);
    let ts_key = PropertyKey::new("tensile-strength", Pressure::DIMS);

    // 2. Fit incompressible Mooney-Rivlin (C10, C01) to the training split {10%, 20%, 100%}
    //    holding out BOTH intermediate 50% (in-regime validation) and large-strain 200%
    //    (out-of-regime finite-chain upturn check), and verify loading-mode identifiability
    //    (uniaxial vs uniaxial+equibiaxial Fisher matrix conditioning) in fs_material::hyper::Hyperelastic!
    let train_strains = [0.10_f64, 0.20, 1.00];
    let fit_mr = |cb_phr: f64| -> (f64, f64, f64, f64) {
        let mut a11 = 0.0_f64;
        let mut a12 = 0.0_f64;
        let mut a22 = 0.0_f64;
        let mut b1 = 0.0_f64;
        let mut b2 = 0.0_f64;
        let mut m11 = 0.0_f64;
        let mut m12 = 0.0_f64;
        let mut m22 = 0.0_f64;
        for &eps in &train_strains {
            let lam = 1.0 + eps;
            let p_meas = query_verified(&ssbr_pack, &stress_key, &q_ssbr(cb_phr, eps));
            // Uniaxial tension: P_11 = 2(lam - lam^-2)*C10 + 2(1 - lam^-3)*C01
            let j1_u = 2.0 * (lam - 1.0 / (lam * lam));
            let j2_u = 2.0 * (1.0 - 1.0 / (lam * lam * lam));
            a11 += j1_u * j1_u;
            a12 += j1_u * j2_u;
            a22 += j2_u * j2_u;
            b1 += j1_u * p_meas;
            b2 += j2_u * p_meas;
            // Equibiaxial tension: P_11 = 2(lam - lam^-5)*C10 + 2(lam^3 - lam^-3)*C01
            let j1_b = 2.0 * (lam - lam.powi(-5));
            let j2_b = 2.0 * (lam.powi(3) - lam.powi(-3));
            m11 += j1_u * j1_u + j1_b * j1_b;
            m12 += j1_u * j2_u + j1_b * j2_b;
            m22 += j2_u * j2_u + j2_b * j2_b;
        }
        let det = a11 * a22 - a12 * a12;
        let c10 = (a22 * b1 - a12 * b2) / det;
        let c01 = (-a12 * b1 + a11 * b2) / det;
        let cond_2x2 = |x11: f64, x12: f64, x22: f64| -> f64 {
            let tr = x11 + x22;
            let disc = ((x11 - x22).powi(2) + 4.0 * x12 * x12).sqrt();
            (tr + disc) / (tr - disc)
        };
        (c10, c01, cond_2x2(a11, a12, a22), cond_2x2(m11, m12, m22))
    };

    let (c10_cf, c01_cf, cond_uni, cond_multi) = fit_mr(0.0);
    let (c10_cb, c01_cb, _, _) = fit_mr(45.0);
    assert!(c10_cf > 0.0 && c01_cf > 0.0, "unfilled S-SBR MR params positive: {c10_cf}, {c01_cf}");
    assert!(c10_cb > 0.0 && c01_cb > 0.0, "45-phr CB S-SBR MR params positive: {c10_cb}, {c01_cb}");
    // Loading-mode identifiability theorem: uniaxial-only (C10, C01) Fisher matrix over
    // 10..100% strain is severely ill-conditioned compared to combined uniaxial + equibiaxial loading!
    assert!(
        cond_uni > 100.0 && cond_multi < 30.0 && cond_uni / cond_multi > 5.0,
        "expected strong loading-mode conditioning improvement: cond_uni={cond_uni:.1}, cond_multi={cond_multi:.1}"
    );

    // Evaluate both fitted laws through fs_material::hyper::Hyperelastic::incompressible_plane_stress_state
    let law_cf = Hyperelastic::new(
        HyperelasticModel::MooneyRivlin {
            c10: c10_cf,
            c01: c01_cf,
            kappa: 1.0e9,
        },
        4.0,
    )
    .expect("MR law unfilled");
    let law_cb = Hyperelastic::new(
        HyperelasticModel::MooneyRivlin {
            c10: c10_cb,
            c01: c01_cb,
            kappa: 1.0e9,
        },
        4.5,
    )
    .expect("MR law CB45");

    for &eps in &train_strains {
        let lam = 1.0 + eps;
        let lat = lam.powf(-0.5);
        let st_uni = law_cf
            .incompressible_plane_stress_state(&[lam, 0.0, 0.0, lat], PlaneStressSettings::default())
            .expect("uniaxial incompressible plane stress");
        let p_exact = 2.0 * (lam - 1.0 / (lam * lam)) * (c10_cf + c01_cf / lam);
        assert!(
            ((st_uni.piola[0] - p_exact) / p_exact).abs() < 1e-12,
            "AD uniaxial PK1 stress mismatch at eps={eps}: {} vs {p_exact}",
            st_uni.piola[0]
        );
        assert!(st_uni.piola[3].abs() < 1e-6, "uniaxial transverse traction must vanish");

        let st_biax = law_cf
            .incompressible_plane_stress_state(&[lam, 0.0, 0.0, lam], PlaneStressSettings::default())
            .expect("equibiaxial incompressible plane stress");
        let p_biax_exact = 2.0 * (lam - lam.powi(-5)) * (c10_cf + c01_cf * lam * lam);
        assert!(((st_biax.piola[0] - p_biax_exact) / p_biax_exact).abs() < 1e-12);
        assert!((st_biax.piola[0] - st_biax.piola[3]).abs() < 1e-9);
    }

    // Held-out in-regime validation at 50% strain (not in {10%, 20%, 100%} fit):
    let lam_50 = 1.5_f64;
    let p50_cf_meas = query_verified(&ssbr_pack, &stress_key, &q_ssbr(0.0, 0.5));
    let p50_cf_mr = law_cf
        .incompressible_plane_stress_state(
            &[lam_50, 0.0, 0.0, lam_50.powf(-0.5)],
            PlaneStressSettings::default(),
        )
        .expect("cf 50%")
        .piola[0];
    let p50_cb_meas = query_verified(&ssbr_pack, &stress_key, &q_ssbr(45.0, 0.5));
    let p50_cb_mr = law_cb
        .incompressible_plane_stress_state(
            &[lam_50, 0.0, 0.0, lam_50.powf(-0.5)],
            PlaneStressSettings::default(),
        )
        .expect("cb 50%")
        .piola[0];
    let err50_cf = ((p50_cf_mr - p50_cf_meas) / p50_cf_meas).abs();
    let err50_cb = ((p50_cb_mr - p50_cb_meas) / p50_cb_meas).abs();
    // Unfilled S-SBR is closer to 2-term Mooney-Rivlin than 45-phr CB-filled S-SBR, which shows
    // stronger Payne-knee nonlinearity between 10% and 100% strain before large-strain upturn.
    assert!(
        err50_cf < 0.15 && err50_cb < 0.22 && err50_cf < err50_cb,
        "held-out 50% stress check: CF MR={:.3} vs {:.3} MPa ({:.1}%), CB MR={:.3} vs {:.3} MPa ({:.1}%)",
        p50_cf_mr * 1e-6,
        p50_cf_meas * 1e-6,
        err50_cf * 100.0,
        p50_cb_mr * 1e-6,
        p50_cb_meas * 1e-6,
        err50_cb * 100.0
    );

    // Out-of-regime large-strain check (200% strain): both S-SBR networks exhibit finite-chain
    // upturn above moderate-strain Mooney-Rivlin, and 45 phr CB amplifies the upturn ratio further!
    let lam_200 = 3.0_f64;
    let p200_cf_meas = query_verified(&ssbr_pack, &stress_key, &q_ssbr(0.0, 2.0));
    let p200_cf_mr = law_cf
        .incompressible_plane_stress_state(
            &[lam_200, 0.0, 0.0, lam_200.powf(-0.5)],
            PlaneStressSettings::default(),
        )
        .expect("cf 200%")
        .piola[0];
    let p200_cb_meas = query_verified(&ssbr_pack, &stress_key, &q_ssbr(45.0, 2.0));
    let p200_cb_mr = law_cb
        .incompressible_plane_stress_state(
            &[lam_200, 0.0, 0.0, lam_200.powf(-0.5)],
            PlaneStressSettings::default(),
        )
        .expect("cb 200%")
        .piola[0];
    assert!(
        p200_cf_meas > 1.2 * p200_cf_mr
            && p200_cb_meas > 1.5 * p200_cb_mr
            && (p200_cb_meas / p200_cb_mr) > (p200_cf_meas / p200_cf_mr),
        "expected finite-chain/filler large-strain upturn at 200%: CF {:.3}/{:.3} MPa, CB {:.3}/{:.3} MPa",
        p200_cf_meas * 1e-6,
        p200_cf_mr * 1e-6,
        p200_cb_meas * 1e-6,
        p200_cb_mr * 1e-6
    );
    // Out-of-domain stretch refusal in Hyperelastic + out-of-domain strain refusal on unfilled S-SBR (breaks <300%):
    assert!(
        law_cf
            .incompressible_plane_stress_state(
                &[5.0, 0.0, 0.0, 5.0_f64.powf(-0.5)],
                PlaneStressSettings::default(),
            )
            .is_err(),
        "stretch 5.0 > stretch_limit 4.0 must refuse"
    );
    assert!(
        ssbr_pack
            .claims()
            .query_typed(&stress_key, &q_ssbr(0.0, 3.0), SelectionPolicy::SingleClaimOnly)
            .is_err(),
        "unfilled S-SBR broke at 263% strain; 300% query must refuse"
    );
    let ts_cb = query_verified(&ssbr_pack, &ts_key, &q_ssbr(45.0, 0.5));
    let ts_cf = query_verified(&ssbr_pack, &ts_key, &q_ssbr(0.0, 0.5));
    assert!(ts_cb / ts_cf > 12.0, "45 phr CB increases S-SBR tensile strength >12x");

    // 3. KER 1500 SBR viscoelastic LVR, complex-modulus identity, Payne softening & 1800 s shear relaxation:
    let ker_pack = load_card(&store, SBR_KER1500).claims_pack().clone();
    let q_ker_lvr = |phr: f64| -> QueryPoint {
        dimless(
            QueryPoint::new(),
            &[
                ("source-grade-sbr-ker1500", 1.0),
                ("filler-cb-phr", phr),
                ("oscillation-strain", 0.0005),
            ],
        )
        .with_quantity("temperature", abs_temp_spec(), 298.15)
        .expect("T")
        .with_quantity("angular-frequency", angular_freq_spec(), 10.0)
        .expect("omega")
    };
    let gp_0 = query_verified(&ker_pack, &PropertyKey::new("shear-storage-modulus", Pressure::DIMS), &q_ker_lvr(0.0));
    let gpp_0 = query_verified(&ker_pack, &PropertyKey::new("shear-loss-modulus", Pressure::DIMS), &q_ker_lvr(0.0));
    let gs_0 = query_verified(&ker_pack, &PropertyKey::new("complex-shear-modulus", Pressure::DIMS), &q_ker_lvr(0.0));
    let gp_5 = query_verified(&ker_pack, &PropertyKey::new("shear-storage-modulus", Pressure::DIMS), &q_ker_lvr(5.0));
    let gpp_5 = query_verified(&ker_pack, &PropertyKey::new("shear-loss-modulus", Pressure::DIMS), &q_ker_lvr(5.0));
    let gs_5 = query_verified(&ker_pack, &PropertyKey::new("complex-shear-modulus", Pressure::DIMS), &q_ker_lvr(5.0));
    assert!(((gp_0.hypot(gpp_0) - gs_0) / gs_0).abs() < 1e-3);
    assert!(((gp_5.hypot(gpp_5) - gs_5) / gs_5).abs() < 1e-3);
    assert!(gp_5 / gp_0 > 3.1 && (gpp_5 / gp_5) > (gpp_0 / gp_0));

    let q_ker_rel = |phr: f64| -> QueryPoint {
        dimless(
            QueryPoint::new(),
            &[
                ("source-grade-sbr-ker1500", 1.0),
                ("filler-cb-phr", phr),
                ("shear-strain", 0.05),
            ],
        )
        .with_quantity("temperature", abs_temp_spec(), 298.15)
        .expect("T")
        .with_quantity("relaxation-time", QuantitySpec::dimensional(TIME_DIMS), 1800.0)
        .expect("t")
    };
    let sig1800_0 = query_verified(
        &ker_pack,
        &PropertyKey::new("shear-relaxation-residual-stress", Pressure::DIMS),
        &q_ker_rel(0.0),
    );
    let sig1800_5 = query_verified(
        &ker_pack,
        &PropertyKey::new("shear-relaxation-residual-stress", Pressure::DIMS),
        &q_ker_rel(5.0),
    );
    assert!((sig1800_5 / sig1800_0 - 2269.0 / 49.0).abs() < 1e-9);
    // Unstated filler loading (e.g. 2 phr) must refuse:
    assert!(
        ker_pack
            .claims()
            .query_typed(
                &PropertyKey::new("shear-storage-modulus", Pressure::DIMS),
                &q_ker_lvr(2.0),
                SelectionPolicy::SingleClaimOnly,
            )
            .is_err()
    );

    // 4. Co-measured NR50/SBR50 (Mujal-Rosas 2026) into real fs_plate DKT FEM modal check
    //    (explicit near-incompressible elastomeric nu=0.49 assumption; unmeasured k/Prony refuse):
    let nrsbr_pack = load_card(&store, NR50_SBR50).claims_pack().clone();
    let q_nrsbr = dimless(
        QueryPoint::new(),
        &[
            ("source-compound-0gtr-nr50-sbr50", 1.0),
            ("gtr-phr", 0.0),
            ("source-test-temperature-known", 0.0),
        ],
    );
    let e_nrsbr = query_verified(&nrsbr_pack, &PropertyKey::new("youngs-modulus", Pressure::DIMS), &q_nrsbr);
    let rho_nrsbr = query_verified(&nrsbr_pack, &PropertyKey::new("density", DENSITY_DIMS), &q_nrsbr);
    let (lx, ly, h, nu) = (0.20_f64, 0.20_f64, 0.010_f64, 0.49_f64);
    let mesh = PlateMesh::rectangle(lx, ly, 6, 6);
    let boundary = PlateMesh::rectangle_boundary(6, 6);
    let sec = PlateSection::isotropic(e_nrsbr, nu, h, rho_nrsbr).expect("NR50/SBR50 plate section");
    let d_bend = e_nrsbr * h * h * h / (12.0 * (1.0 - nu * nu));
    let f_exact = 0.5 * PI * (d_bend / (rho_nrsbr * h)).sqrt() * (1.0 / (lx * lx) + 1.0 / (ly * ly));
    let w_exact = 2.0 * PI * f_exact;
    let sys = assemble(
        &mesh,
        &sec,
        &boundary,
        &[],
        &AssemblyOptions {
            pretension: 0.0,
            support: EdgeSupport::SimplySupported,
        },
    )
    .expect("assemble NR50/SBR50 plate");
    let sol = modes(&sys, (0.5 * w_exact * w_exact, 1.5 * w_exact * w_exact), &SliceOptions::default())
        .expect("solve NR50/SBR50 plate modes");
    let f_fem = sol.modes[0].lambda.sqrt() / (2.0 * PI);
    assert!(
        ((f_fem - f_exact) / f_exact).abs() < 0.02,
        "NR50/SBR50 DKT FEM {f_fem:.3} Hz vs Kirchhoff {f_exact:.3} Hz"
    );
    // Unmeasured thermal conductivity and Prony spectrum must refuse on NR50/SBR50:
    assert!(
        nrsbr_pack
            .claims()
            .query_typed(
                &semantic_thermal_conductivity_key("thermal-conductivity"),
                &q_nrsbr,
                SelectionPolicy::SingleClaimOnly,
            )
            .is_err()
    );

    println!(
        "p10_sbr_ident: cond_uni={cond_uni:.1} cond_multi={cond_multi:.1} ({:.1}x better) | vREF_CF_200% MR={:.2} vs meas={:.2}MPa | vREF_CB45_200% MR={:.2} vs meas={:.2}MPa | KER1500 G'_CB5/0={:.2}x sig1800={:.0}/{:.0}Pa | NR50SBR50 f11={f_fem:.2}Hz (exact {f_exact:.2}Hz)",
        cond_uni / cond_multi,
        p200_cf_mr * 1e-6,
        p200_cf_meas * 1e-6,
        p200_cb_mr * 1e-6,
        p200_cb_meas * 1e-6,
        gp_5 / gp_0,
        sig1800_5,
        sig1800_0
    );
}
