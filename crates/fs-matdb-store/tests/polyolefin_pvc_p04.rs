//! Full-stack P04 (`frankensim-7sga6.3.4`) E2E verification executed against 11
//! committed `data/matdb/seed-v1/` LDPE, LLDPE, HDPE, rigid PVC-U, and plasticized PVC decks:
//!   - `ldpe-2420e02-abbasgholi2022`, `lldpe-22b02-abbasgholi2022`, `hdpe-dr720-abbasgholi2022`
//!   - `sabic-ldpe-2102tx00` (LDPE elastic reference + DSC melting/crystallization/heat of fusion)
//!   - `fsri-ldpe-unconditioned-2021` (HFM k(T) + C_v(T))
//!   - `iplex-pvc-u-pipe-engineering-reference` (rigid PVC-U elastic & thermal)
//!   - `pvc-cable-insulation-nist-sp1013-1` (plasticized PVC cable nonlinear k(T) 296.15..423.15 K)
//!   - `pvc-cryogenic-nist` (air-fill vs CO2-blown cellular PVC foam at 300 K)
//!   - `fsri-pvc-unconditioned-2021`, `fsri-vinyl-plank-dried-2022`, `fsri-vinyl-plank-unconditioned-2022`
//! -> `target/debug/xtask matdb-pack`
//! -> persistent FrankenSQLite `MaterialStore` (ingest -> seal -> close -> reopen -> discover -> load)
//! -> `fs_plate` DKT FEM & `fs_plate::laminate` Poisson sensitivity bracket (rigid PVC-U vs LDPE)
//! -> `fs_thermal::building_envelope` (Kirchhoff nonlinear PVC cable, SDIRK2 transient LDPE vs PVC
//!    and dried vs unconditioned vinyl plank, plus strict formulation & tabulated-density refusals).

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
use fs_plate::directional_panel::navier_ss_orthotropic_mode_hz;
use fs_plate::laminate::{
    LaminateError, LaminateLayup, MODULUS_DIMS, OrthotropicPlySpec, PlyModeLimits,
    PoissonProvenance,
};
use fs_plate::{
    AssemblyOptions, EdgeSupport, PlateMesh, PlateSection, SliceOptions, assemble, modes,
};
use fs_qty::semantic::{QuantityKind, SemanticType, ValueForm};
use fs_qty::{Dims, QuantitySpec};
use fs_thermal::building_envelope::{
    DENSITY_DIMS, EnvelopeLayerSpec, EnvelopeSolveConfig, LayerHeatCapacitySource,
    SPECIFIC_HEAT_DIMS, WallFaceBoundary, semantic_absolute_temperature_spec as abs_temp_spec,
    semantic_thermal_conductivity_key, solve_steady_layered_wall, solve_transient_layered_wall,
};

const LDPE_ABB: &str = "ldpe-2420e02-abbasgholi2022";
const LLDPE_ABB: &str = "lldpe-22b02-abbasgholi2022";
const HDPE_ABB: &str = "hdpe-dr720-abbasgholi2022";
const SABIC_LDPE: &str = "sabic-ldpe-2102tx00";
const FSRI_LDPE: &str = "fsri-ldpe-unconditioned-2021";
const IPLEX_PVCU: &str = "iplex-pvc-u-pipe-engineering-reference";
const PVC_CABLE: &str = "pvc-cable-insulation-nist-sp1013-1";
const PVC_CRYO: &str = "pvc-cryogenic-nist";
const FSRI_PVC: &str = "fsri-pvc-unconditioned-2021";
const FSRI_VINYL_DRY: &str = "fsri-vinyl-plank-dried-2022";
const FSRI_VINYL_UNC: &str = "fsri-vinyl-plank-unconditioned-2022";

const LENGTH_DIMS: Dims = Dims([1, 0, 0, 0, 0, 0]);
const TIME_DIMS: Dims = Dims([0, 0, 1, 0, 0, 0]);
const PRESSURE_DIMS: Dims = Dims([-1, 1, -2, 0, 0, 0]);
const DIFFUSIVITY_DIMS: Dims = Dims([2, 0, -1, 0, 0, 0]);
const HEAT_FUSION_DIMS: Dims = Dims([2, 0, -2, 0, 0, 0]);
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
        "frankensim-p04-polyolefin-pvc-{tag}-{}-{nonce}-{seq}",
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

fn build_reopened_p04_store(tag: &str) -> MaterialStore {
    let dir = scratch_dir(tag);
    let db = dir.join("p04-polymers.db");
    let db_str = db.to_string_lossy().into_owned();
    let slugs = [
        LDPE_ABB,
        LLDPE_ABB,
        HDPE_ABB,
        SABIC_LDPE,
        FSRI_LDPE,
        IPLEX_PVCU,
        PVC_CABLE,
        PVC_CRYO,
        FSRI_PVC,
        FSRI_VINYL_DRY,
        FSRI_VINYL_UNC,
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
                    process: "p04-polyolefin-pvc".into(),
                    revision: 0,
                },
                raw,
            )
            .expect("wrap card");
            hashes.push((slug, card.content_hash()));
            catalog.push(CatalogPack::MaterialCard(card));
        }
        store.ingest_bundle(&catalog).expect("ingest P04 bundle");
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

fn iplex_query(temp_k: f64) -> QueryPoint {
    dimless(
        QueryPoint::new(),
        &[
            ("engineering-reference-model", 1.0),
            ("source-temperatures-matched", 0.0),
            ("reference-iplex-rigid-pvc-u-pipe", 1.0),
        ],
    )
    .with_quantity("temperature", abs_temp_spec(), temp_k)
    .unwrap()
}

fn sabic_base() -> QueryPoint {
    dimless(
        QueryPoint::new(),
        &[
            ("source-grade-ldpe-2102tx00", 1.0),
            ("unfoamed-resin", 1.0),
            ("source-moisture-condition-known", 0.0),
        ],
    )
}

fn pvc_cable_base() -> QueryPoint {
    dimless(
        QueryPoint::new(),
        &[
            ("source-identity-nist-sp1013-1-pvc-cable", 1.0),
            ("source-cable-layer-identified", 0.0),
            ("source-moisture-condition-known", 0.0),
            ("source-pressure-known", 0.0),
            ("source-specimens-matched", 0.0),
            ("source-conductivity-independently-measured", 0.0),
        ],
    )
}

fn fsri_polymer_query(family: &str, thickness_axis: &str, stock_t: f64) -> QueryPoint {
    let temp_diff = QuantitySpec::semantic(SemanticType::new(
        QuantityKind::TemperatureDifference,
        ValueForm::Static,
    ));
    dimless(
        QueryPoint::new(),
        &[
            (family, 1.0),
            ("source-unconditioned", 1.0),
            ("source-grade-known", 0.0),
            ("source-formulation-known", 0.0),
            ("source-moisture-content-known", 0.0),
            ("source-contact-pressure-known", 0.0),
            ("source-specimen-count", 3.0),
            ("source-statistic-is-mean", 1.0),
            ("source-hfm-through-thickness", 1.0),
            ("source-hfm-upward-heat-flow", 1.0),
            ("mean-test-temperature-as-local-model", 1.0),
        ],
    )
    .with_quantity(
        thickness_axis,
        QuantitySpec::dimensional(LENGTH_DIMS),
        stock_t,
    )
    .unwrap()
    .with_quantity("source-hfm-temperature-difference", temp_diff, 20.0)
    .unwrap()
}

fn fsri_vinyl_query(dried: bool) -> QueryPoint {
    let temp_diff = QuantitySpec::semantic(SemanticType::new(
        QuantityKind::TemperatureDifference,
        ValueForm::Static,
    ));
    dimless(
        QueryPoint::new(),
        &[
            ("source-fsri-vinyl-plank", 1.0),
            ("source-unconditioned", if dried { 0.0 } else { 1.0 }),
            ("source-dried", if dried { 1.0 } else { 0.0 }),
            ("source-grade-known", 0.0),
            ("source-formulation-known", 0.0),
            ("source-moisture-content-known", 0.0),
            ("source-contact-pressure-known", 0.0),
            ("source-material-axis-known", 0.0),
            ("source-filler-fraction-known", 0.0),
            ("source-layer-construction-known", 0.0),
            ("source-specimens-matched", 0.0),
            ("source-specimen-count", 3.0),
            ("source-statistic-is-mean", 1.0),
            ("source-hfm-through-thickness", 1.0),
            ("source-hfm-upward-heat-flow", 1.0),
            ("mean-test-temperature-as-local-model", 1.0),
        ],
    )
    .with_quantity("source-hfm-temperature-difference", temp_diff, 20.0)
    .unwrap()
}

fn abbasgholi_film_query(slug: &str, hotpress_k: f64) -> QueryPoint {
    dimless(
        QueryPoint::new(),
        &[
            (&format!("source-grade-{slug}"), 1.0),
            ("source-test-temperature-known", 0.0),
            ("source-moisture-condition-known", 0.0),
            ("source-pressure-known", 0.0),
            ("source-specimens-matched", 0.0),
            ("source-properties-share-temperature", 0.0),
            ("source-is-hotpressed-film", 1.0),
        ],
    )
    .with_quantity("source-film-hotpress-temperature", abs_temp_spec(), hotpress_k)
    .unwrap()
    .with_quantity(
        "source-film-hotpress-pressure",
        QuantitySpec::dimensional(PRESSURE_DIMS),
        1.0e7,
    )
    .unwrap()
    .with_quantity(
        "source-film-hotpress-duration",
        QuantitySpec::dimensional(TIME_DIMS),
        180.0,
    )
    .unwrap()
}

#[test]
fn p04_store_reopen_rigid_pvcu_vs_ldpe_plate_modes_dsc_and_cellular_pvc_separation() {
    let store = build_reopened_p04_store("mechanics-dsc");
    let registry = LawRegistry::new();

    // 1. SQL discover() finds rigid PVC-U pipe reference at 298.5 K.
    let q_pvcu = iplex_query(298.5);
    let disc = store
        .discover(
            &DiscoveryRequest {
                target: DiscoveryTarget::Materials,
                properties: vec![
                    PropertyKey::new("tensile-modulus", MODULUS_DIMS),
                    PropertyKey::new("poisson-ratio", Dims::NONE),
                    PropertyKey::new("density", DENSITY_DIMS),
                ],
                models: vec![],
                domain: DiscoveryDomain::LocalState(q_pvcu.clone()),
                selection: SelectionPolicy::SingleClaimOnly,
            },
            &registry,
        )
        .expect("discover rigid PVC-U");
    assert!(
        disc.candidates
            .iter()
            .any(|c| c.pack.pack_id == IPLEX_PVCU && c.status == DiscoveryStatus::Complete)
    );

    let pvcu = load_pack(&store, IPLEX_PVCU);
    let sabic = load_pack(&store, SABIC_LDPE);
    let pvc_cryo = load_pack(&store, PVC_CRYO);

    // 2. Native fs-plate DKT FEM modal comparison: rigid PVC-U (E=3.2 GPa, nu=0.38, rho=1470)
    //    vs SABIC LDPE (E=250 MPa, rho=921, explicit Poisson sensitivity bracket [0.40, 0.46])!
    let e_pvcu = pvcu
        .claims()
        .query_typed(
            &PropertyKey::new("tensile-modulus", MODULUS_DIMS),
            &q_pvcu,
            SelectionPolicy::SingleClaimOnly,
        )
        .unwrap();
    let nu_pvcu = pvcu
        .claims()
        .query_typed(
            &PropertyKey::new("poisson-ratio", Dims::NONE),
            &q_pvcu,
            SelectionPolicy::SingleClaimOnly,
        )
        .unwrap();
    let rho_pvcu = pvcu
        .claims()
        .query_typed(
            &PropertyKey::new("density", DENSITY_DIMS),
            &q_pvcu,
            SelectionPolicy::SingleClaimOnly,
        )
        .unwrap();
    for a in [&e_pvcu, &nu_pvcu, &rho_pvcu] {
        pvcu.claims().verify_receipt(&a.receipt).unwrap();
    }

    let q_sabic_e = dimless(
        sabic_base(),
        &[("source-temperature-known", 0.0), ("source-test-rate-known", 0.0)],
    );
    let q_sabic_rho = dimless(sabic_base(), &[("source-temperature-known", 0.0)]);
    let e_ldpe = sabic
        .claims()
        .query_typed(
            &PropertyKey::new("elastic-modulus-reference", MODULUS_DIMS),
            &q_sabic_e,
            SelectionPolicy::SingleClaimOnly,
        )
        .unwrap();
    let rho_ldpe = sabic
        .claims()
        .query_typed(
            &PropertyKey::new("density", DENSITY_DIMS),
            &q_sabic_rho,
            SelectionPolicy::SingleClaimOnly,
        )
        .unwrap();
    // SABIC LDPE omits Poisson ratio -> explicit refusal when querying poisson-ratio:
    assert!(
        sabic
            .claims()
            .query_typed(
                &PropertyKey::new("poisson-ratio", Dims::NONE),
                &q_sabic_e,
                SelectionPolicy::SingleClaimOnly,
            )
            .is_err()
    );

    let t = 0.005;
    let (a, b) = (0.25, 0.25);
    let sec_pvcu = PlateSection::isotropic(
        e_pvcu.evidence.value.value,
        nu_pvcu.evidence.value.value,
        t,
        rho_pvcu.evidence.value.value,
    )
    .unwrap();
    let make_ldpe_sec = |nu: f64| -> PlateSection {
        let e = e_ldpe.evidence.value.value;
        let g = e / (2.0 * (1.0 + nu));
        let ply = OrthotropicPlySpec {
            label: format!("SABIC LDPE nu={nu:.2}"),
            source_pack_id: SABIC_LDPE.into(),
            e1_pa: e,
            e2_pa: e,
            nu12: nu,
            poisson_provenance: PoissonProvenance::ExplicitSensitivityEndpoint {
                nu12_min: 0.40,
                nu12_max: 0.46,
            },
            g12_pa: g,
            density_kg_m3: rho_ldpe.evidence.value.value,
            transverse_shear_pa: Some((g, g)),
            thermal_expansion_per_k: None,
            mode_limits: PlyModeLimits::default(),
            receipt_hashes: vec![e_ldpe.receipt.content_hash(), rho_ldpe.receipt.content_hash()],
        };
        LaminateLayup::uniform_material_from_degrees(&ply, t, &[0.0])
            .unwrap()
            .to_plate_section()
            .unwrap()
    };
    let sec_ldpe_lo = make_ldpe_sec(0.40);
    let sec_ldpe_hi = make_ldpe_sec(0.46);
    assert!(matches!(
        LaminateLayup::uniform_material_from_degrees(
            &OrthotropicPlySpec {
                label: "bad".into(),
                source_pack_id: SABIC_LDPE.into(),
                e1_pa: 250e6,
                e2_pa: 250e6,
                nu12: 1.05,
                poisson_provenance: PoissonProvenance::ExplicitSensitivityEndpoint {
                    nu12_min: 0.4,
                    nu12_max: 1.05,
                },
                g12_pa: 80e6,
                density_kg_m3: 921.0,
                transverse_shear_pa: None,
                thermal_expansion_per_k: None,
                mode_limits: PlyModeLimits::default(),
                receipt_hashes: vec![],
            },
            t,
            &[0.0],
        ),
        Err(LaminateError::IndefiniteReducedStiffness { .. })
    ));

    let mesh = PlateMesh::rectangle(a, b, 10, 10);
    let boundary = PlateMesh::rectangle_boundary(10, 10);
    let opts = AssemblyOptions {
        pretension: 0.0,
        support: EdgeSupport::SimplySupported,
    };
    let solve_f11 = |sec: &PlateSection| -> f64 {
        let nav = navier_ss_orthotropic_mode_hz(sec, a, b, 1, 1).unwrap();
        let m = assemble(&mesh, sec, &boundary, &[], &opts).unwrap();
        let w = 2.0 * PI * nav;
        let fem = modes(&m, (0.5 * w * w, 1.5 * w * w), &SliceOptions::default())
            .unwrap()
            .modes[0]
            .lambda
            .sqrt()
            / (2.0 * PI);
        assert!((fem - nav).abs() / nav < 0.03);
        fem
    };
    let f_pvcu = solve_f11(&sec_pvcu);
    let f_ldpe_lo = solve_f11(&sec_ldpe_lo);
    let f_ldpe_hi = solve_f11(&sec_ldpe_hi);
    // Rigid PVC-U is ~12.8x stiffer than LDPE -> > 2.6x higher plate fundamental frequency!
    assert!(f_pvcu > 2.6 * f_ldpe_hi && f_ldpe_hi > f_ldpe_lo);

    // 3. SABIC LDPE DSC melting/crystallization/heat-of-fusion receipts + rate refusal:
    let q_dsc = dimless(sabic_base(), &[("source-dsc-rate-known", 0.0)]);
    let tm = sabic
        .claims()
        .query_typed(
            &PropertyKey::with_quantity("dsc-melting-temperature", abs_temp_spec()),
            &q_dsc,
            SelectionPolicy::SingleClaimOnly,
        )
        .unwrap()
        .evidence
        .value
        .value;
    let tc = sabic
        .claims()
        .query_typed(
            &PropertyKey::with_quantity("dsc-crystallization-temperature", abs_temp_spec()),
            &q_dsc,
            SelectionPolicy::SingleClaimOnly,
        )
        .unwrap()
        .evidence
        .value
        .value;
    let hf = sabic
        .claims()
        .query_typed(
            &PropertyKey::new("dsc-heat-of-fusion", HEAT_FUSION_DIMS),
            &q_dsc,
            SelectionPolicy::SingleClaimOnly,
        )
        .unwrap()
        .evidence
        .value
        .value;
    assert!((tm - 381.15).abs() < 1e-6 && (tc - 370.15).abs() < 1e-6 && (hf - 110_000.0).abs() < 1.0);
    assert!(
        sabic
            .claims()
            .query_typed(
                &PropertyKey::new("dsc-heat-of-fusion", HEAT_FUSION_DIMS),
                &dimless(sabic_base(), &[("source-dsc-rate-known", 1.0)]),
                SelectionPolicy::SingleClaimOnly,
            )
            .is_err()
    );

    // 4. Cellular PVC foam (air-fill vs CO2-blown at 300 K) stays strictly distinct from rigid PVC-U:
    let k_key = semantic_thermal_conductivity_key("thermal-conductivity");
    let cryo_q = |rho: f64, gas_code: f64| {
        dimless(
            QueryPoint::new(),
            &[
                ("source-measurement-method-known", 0.0),
                ("source-material-form-known", 1.0),
                ("source-fill-gas-code", gas_code),
            ],
        )
        .with_quantity("temperature", abs_temp_spec(), 300.0)
        .unwrap()
        .with_quantity("source-density", QuantitySpec::dimensional(DENSITY_DIMS), rho)
        .unwrap()
    };
    let k_air_foam = pvc_cryo
        .claims()
        .query_typed(&k_key, &cryo_q(20.02, 1.0), SelectionPolicy::SingleClaimOnly)
        .unwrap()
        .evidence
        .value
        .value;
    let k_co2_foam = pvc_cryo
        .claims()
        .query_typed(&k_key, &cryo_q(56.06, 2.0), SelectionPolicy::SingleClaimOnly)
        .unwrap()
        .evidence
        .value
        .value;
    let k_pvcu = pvcu
        .claims()
        .query_typed(&k_key, &q_pvcu, SelectionPolicy::SingleClaimOnly)
        .unwrap()
        .evidence
        .value
        .value;
    assert!(k_air_foam < k_co2_foam && k_co2_foam < 0.5 * k_pvcu);

    println!(
        "p04_mechanics: f11_PVCU={f_pvcu:.1}Hz vs LDPE=[{f_ldpe_lo:.1}, {f_ldpe_hi:.1}]Hz Tm={tm:.2}K k_foam_air={k_air_foam:.4} vs PVCU={k_pvcu:.3}"
    );
}

#[test]
fn p04_pvc_cable_nonlinear_kirchhoff_fsri_ldpe_pvc_vinyl_transient_and_abbasgholi_polyolefins() {
    let store = build_reopened_p04_store("thermal-transport");
    let cable = load_pack(&store, PVC_CABLE);
    let fsri_ldpe = load_pack(&store, FSRI_LDPE);
    let fsri_pvc = load_pack(&store, FSRI_PVC);
    let vinyl_dry = load_pack(&store, FSRI_VINYL_DRY);
    let vinyl_unc = load_pack(&store, FSRI_VINYL_UNC);
    let ldpe_abb = load_pack(&store, LDPE_ABB);
    let lldpe_abb = load_pack(&store, LLDPE_ABB);
    let hdpe_abb = load_pack(&store, HDPE_ABB);

    let k_key = semantic_thermal_conductivity_key("thermal-conductivity");
    let t_axis = Some(("temperature".to_string(), Some(abs_temp_spec())));

    with_cx(0x504, |cx| {
        let cfg = EnvelopeSolveConfig::default();

        // 1. Plasticized PVC cable insulation nonlinear k(T) (296.15..423.15 K) Kirchhoff check:
        //    k drops from 0.192 W/m/K at 23 C to 0.134 W/m/K at 150 C!
        let (t_cold, t_hot, l_cable) = (300.0, 415.0, 0.004);
        let cable_layer = EnvelopeLayerSpec {
            name: "pvc-cable".into(),
            thickness_m: l_cable,
            cells: 24,
            pack: cable.clone(),
            conductivity_key: k_key.clone(),
            capacity_source: LayerHeatCapacitySource::SteadyOnly,
            base_query: pvc_cable_base(),
            temperature_axis: t_axis.clone(),
            selection: SelectionPolicy::SingleClaimOnly,
            contact_resistance_after_m2_k_w: 0.0,
        };
        let s_cable = solve_steady_layered_wall(
            &[cable_layer],
            1.0,
            WallFaceBoundary::Dirichlet { temperature_k: t_hot },
            WallFaceBoundary::Dirichlet { temperature_k: t_cold },
            &cfg,
            cx,
        )
        .expect("PVC cable steady");
        let n = 400usize;
        let dt = (t_hot - t_cold) / (n as f64);
        let mut kirchhoff = 0.0;
        let eval_ck = |t: f64| {
            cable
                .claims()
                .query_typed(
                    &k_key,
                    &pvc_cable_base()
                        .with_quantity("temperature", abs_temp_spec(), t)
                        .unwrap(),
                    SelectionPolicy::SingleClaimOnly,
                )
                .unwrap()
                .evidence
                .value
                .value
        };
        for i in 0..n {
            let ta = t_cold + (i as f64) * dt;
            kirchhoff += 0.5 * (eval_ck(ta) + eval_ck(ta + dt)) * dt;
        }
        let q_exact = kirchhoff / l_cable;
        let rel_err = (s_cable.indoor_flux_w_m2 - q_exact).abs() / q_exact;
        assert!(rel_err < 5.0e-4, "PVC cable Kirchhoff err={rel_err:.2e}");
        // Tabulated density-reduced claim accepts exact knot (323.15 K) and refuses unknotted 335 K:
        let q_dens_ok = dimless(pvc_cable_base(), &[("density-reduced-from-k-alpha-cp", 1.0)])
            .with_quantity("temperature", abs_temp_spec(), 323.15)
            .unwrap();
        let q_dens_mid = dimless(pvc_cable_base(), &[("density-reduced-from-k-alpha-cp", 1.0)])
            .with_quantity("temperature", abs_temp_spec(), 335.0)
            .unwrap();
        assert!(
            cable
                .claims()
                .query_typed(
                    &PropertyKey::new("density", DENSITY_DIMS),
                    &q_dens_ok,
                    SelectionPolicy::SingleClaimOnly,
                )
                .is_ok()
        );
        assert!(
            cable
                .claims()
                .query_typed(
                    &PropertyKey::new("density", DENSITY_DIMS),
                    &q_dens_mid,
                    SelectionPolicy::SingleClaimOnly,
                )
                .is_err(),
            "tabulated reduced density must refuse unverified interpolation between knots"
        );

        // 2. SDIRK2 transient wall comparison: FSRI LDPE vs FSRI PVC & dried vs unconditioned vinyl plank!
        let run_tr = |name: &str, pack: NormalizedPack, base_q: QueryPoint| {
            let layer = EnvelopeLayerSpec {
                name: name.into(),
                thickness_m: 0.005,
                cells: 8,
                pack,
                conductivity_key: k_key.clone(),
                capacity_source: LayerHeatCapacitySource::Auto,
                base_query: base_q,
                temperature_axis: t_axis.clone(),
                selection: SelectionPolicy::SingleClaimOnly,
                contact_resistance_after_m2_k_w: 0.0,
            };
            solve_transient_layered_wall(
                &[layer],
                1.0,
                &[290.0; 8],
                15.0,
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
            .expect("FSRI polymer transient")
        };
        let tr_ldpe = run_tr(
            "fsri-ldpe",
            fsri_ldpe,
            fsri_polymer_query("source-fsri-ldpe", "source-metadata-stock-thickness", 0.0033),
        );
        let tr_pvc = run_tr(
            "fsri-pvc",
            fsri_pvc,
            fsri_polymer_query("source-fsri-pvc", "source-stock-thickness", 0.0033),
        );
        let tr_vdry1 = run_tr("vinyl-dry", vinyl_dry.clone(), fsri_vinyl_query(true));
        let tr_vdry2 = run_tr("vinyl-dry", vinyl_dry, fsri_vinyl_query(true));
        let tr_vunc = run_tr("vinyl-unc", vinyl_unc, fsri_vinyl_query(false));
        assert_eq!(tr_vdry1.final_temperatures_k, tr_vdry2.final_temperatures_k);
        for tr in [&tr_ldpe, &tr_pvc, &tr_vdry1, &tr_vunc] {
            assert!(tr.cumulative_relative_energy_err < 1.0e-12);
        }
        // LDPE conducts faster than PVC (~0.20 vs 0.13 W/m/K) -> larger cumulative heat throughput!
        assert!(tr_ldpe.cumulative_indoor_energy_j > 1.3 * tr_pvc.cumulative_indoor_energy_j);
        assert!(
            (tr_vdry1.cumulative_stored_change_j - tr_vunc.cumulative_stored_change_j).abs() > 10.0
        );

        // 3. Abbasgholi 2022 polyolefin ordering (HDPE > LLDPE > LDPE diffusivity & derived k)
        //    plus explicit opt-in refusal on derived conductivity vs independent conductivity!
        let diff_key = PropertyKey::new("thermal-diffusivity", DIFFUSIVITY_DIMS);
        let d_ldpe = ldpe_abb
            .claims()
            .query_typed(
                &diff_key,
                &abbasgholi_film_query(LDPE_ABB, 453.15),
                SelectionPolicy::SingleClaimOnly,
            )
            .unwrap()
            .evidence
            .value
            .value;
        let d_lldpe = lldpe_abb
            .claims()
            .query_typed(
                &diff_key,
                &abbasgholi_film_query(LLDPE_ABB, 453.15),
                SelectionPolicy::SingleClaimOnly,
            )
            .unwrap()
            .evidence
            .value
            .value;
        let d_hdpe = hdpe_abb
            .claims()
            .query_typed(
                &diff_key,
                &abbasgholi_film_query(HDPE_ABB, 453.15),
                SelectionPolicy::SingleClaimOnly,
            )
            .unwrap()
            .evidence
            .value
            .value;
        assert!(d_hdpe > d_lldpe && d_lldpe > d_ldpe);
        // Independent `thermal-conductivity` MUST refuse on Abbasgholi hot-pressed film packs!
        assert!(
            ldpe_abb
                .claims()
                .query_typed(
                    &k_key,
                    &abbasgholi_film_query(LDPE_ABB, 453.15),
                    SelectionPolicy::SingleClaimOnly,
                )
                .is_err()
        );
        // Explicit `source-derived-thermal-conductivity` succeeds with reference temperatures declared:
        let q_derived = dimless(
            abbasgholi_film_query(LDPE_ABB, 453.15),
            &[
                ("engineering-reference-model", 1.0),
                ("source-conductivity-independently-measured", 0.0),
            ],
        )
        .with_quantity("density-reference-temperature", abs_temp_spec(), 296.15)
        .unwrap()
        .with_quantity("specific-heat-reference-temperature", abs_temp_spec(), 298.15)
        .unwrap();
        let k_ldpe_der = ldpe_abb
            .claims()
            .query_typed(
                &semantic_thermal_conductivity_key("source-derived-thermal-conductivity"),
                &q_derived,
                SelectionPolicy::SingleClaimOnly,
            )
            .unwrap()
            .evidence
            .value
            .value;
        assert!((k_ldpe_der - 0.37).abs() < 1e-12);
        // Verify specific-heat-capacity key import is exercised cleanly on PVC cable at 296.15 K:
        let cp_cable_23c = cable
            .claims()
            .query_typed(
                &PropertyKey::new("specific-heat-capacity", SPECIFIC_HEAT_DIMS),
                &pvc_cable_base()
                    .with_quantity("temperature", abs_temp_spec(), 296.15)
                    .unwrap(),
                SelectionPolicy::SingleClaimOnly,
            )
            .unwrap()
            .evidence
            .value
            .value;
        assert!((cp_cable_23c - 1289.0).abs() < 1e-6);

        println!(
            "p04_thermal: PVC_cable_q={:.0}W/m2 (kirchhoff_err={rel_err:.2e}) FSRI_LDPE={:.0}J vs PVC={:.0}J alpha_HDPE/LLDPE/LDPE={:.2e}/{:.2e}/{:.2e}",
            s_cable.indoor_flux_w_m2,
            tr_ldpe.cumulative_indoor_energy_j,
            tr_pvc.cumulative_indoor_energy_j,
            d_hdpe,
            d_lldpe,
            d_ldpe
        );
    });
}
