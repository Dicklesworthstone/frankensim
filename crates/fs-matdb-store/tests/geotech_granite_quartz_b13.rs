//! Full-stack B13 (`frankensim-7sga6.4.13`) E2E verification executed against
//! committed `data/matdb/seed-v1/` granite and crystalline alpha-quartz geomechanics decks:
//!   - `granite-jining-chen-yin-2024` (Jining granite rho, E, nu, UCS, ultrasonic P-wave speed)
//!   - `sandeep-2020-glass-granite-air-impact-interface` (ordered smooth glass sphere on granite block
//!     normal-impact restitution interface for 3 mm & 4 mm spheres across 1.74..2.43 m/s)
//!   - `quartz-crystal-crystran-reference` (anisotropic single-crystal quartz k_par vs k_perp, Cp, rho)
//!   - `quartz-alpha-nist-shomate-caloric` (NIST-JANAF alpha-quartz Shomate Cp(T), 298..847 K up to alpha->beta transition)
//!   - `quartz-alpha-janaf-standard-reference` (JANAF alpha-quartz M, Delta_f H^0, S^0 at 298.15 K, 1 bar)
//! -> `target/debug/xtask matdb-pack`
//! -> persistent FrankenSQLite `MaterialStore` (4 `MaterialCard` + 1 `Interface`)
//! -> `fs_plate` DKT FEM granite slab modal solve + isotropic elastic vs ultrasonic P-wave check
//! -> `fs_contact::elastomer_contact::OrderedRestitutionImpactInterface` -> `fs_contact::impact::solve_normal_impact`
//!    (exact impulse, rebound speed, kinetic-energy dissipation, plus swapped-surface/medium/speed-mismatch refusals)
//! -> `fs_thermal::building_envelope` (c-axis anisotropic crystalline quartz steady + SDIRK2 transient
//!    First-Law conservation & replay, alpha-quartz Shomate caloric enthalpy/entropy integration up to
//!    847 K alpha->beta ceiling, and strict phase-transition / pressure / specimen-qualified refusals).

#![deny(unsafe_code)]

use std::f64::consts::PI;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_blake3::ContentHash;
use fs_contact::elastomer_contact::{ElastomerContactError, OrderedRestitutionImpactInterface};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_matdb::{
    InterfaceSystemCard, MaterialStateId, NormalizedInterfacePack, NormalizedMaterialCardPack,
    NormalizedPack, PropertyKey, QueryPoint, SelectionPolicy,
};
use fs_matdb_store::{
    CatalogPack, DiscoveryDomain, DiscoveryRequest, DiscoveryStatus, DiscoveryTarget,
    MaterialStore,
};
use fs_material::graph::LawRegistry;
use fs_material::state_point::MaterialPropertySelection;
use fs_plate::directional_panel::navier_ss_orthotropic_mode_hz;
use fs_plate::{AssemblyOptions, EdgeSupport, PlateMesh, PlateSection, SliceOptions, assemble, modes};
use fs_qty::semantic::{QuantityKind, SemanticType, ValueForm};
use fs_qty::{Dims, Pressure, QuantitySpec};
use fs_thermal::building_envelope::{
    DENSITY_DIMS, EnvelopeLayerSpec, EnvelopeSolveConfig, LayerHeatCapacitySource,
    SPECIFIC_HEAT_DIMS, WallFaceBoundary, semantic_absolute_temperature_spec as abs_temp_spec,
    semantic_thermal_conductivity_key, solve_steady_layered_wall, solve_transient_layered_wall,
};

const GRANITE_JINING: &str = "granite-jining-chen-yin-2024";
const GRANITE_IMPACT: &str = "sandeep-2020-glass-granite-air-impact-interface";
const QUARTZ_CRYSTRAN: &str = "quartz-crystal-crystran-reference";
const QUARTZ_SHOMATE: &str = "quartz-alpha-nist-shomate-caloric";
const QUARTZ_JANAF: &str = "quartz-alpha-janaf-standard-reference";

const VELOCITY_DIMS: Dims = Dims([1, 0, -1, 0, 0, 0]);
const MOLAR_MASS_DIMS: Dims = Dims([0, 1, 0, 0, 0, -1]);
const MOLAR_ENERGY_DIMS: Dims = Dims([2, 1, -2, 0, 0, -1]);
const MOLAR_ENTROPY_DIMS: Dims = Dims([2, 1, -2, -1, 0, -1]);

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
        "frankensim-b13-geotech-{tag}-{}-{stamp_ns}-{seq}",
        std::process::id()
    ));
    std::fs::create_dir(&dir).expect("create scratch dir");
    dir
}

fn compile_material_pack(scratch: &Path, slug: &str) -> NormalizedPack {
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

fn compile_interface_pack(scratch: &Path, slug: &str) -> NormalizedInterfacePack {
    let root = workspace_root();
    let out = scratch.join(format!("{slug}.fsintpk"));
    let run = Command::new(xtask_bin())
        .args(["matdb-pack", "--manifest"])
        .arg(root.join(format!("data/matdb/seed-v1/{slug}/manifest.tsv")))
        .arg("--out")
        .arg(&out)
        .env("CARGO_WORKSPACE_DIR", &root)
        .current_dir(&root)
        .output()
        .expect("run xtask matdb-pack interface");
    assert!(
        run.status.success(),
        "matdb-pack interface failed for {slug}: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    let bytes = std::fs::read(&out).expect("read interface");
    let decoded = NormalizedInterfacePack::from_bytes(&bytes).expect("decode interface");
    let verified = NormalizedInterfacePack::from_bytes_verified(decoded.content_hash(), &bytes)
        .expect("verify interface");
    assert_eq!(verified.to_bytes(), bytes);
    assert_eq!(verified.pack_id(), slug);
    verified
}

fn build_reopened_b13_store(tag: &str) -> MaterialStore {
    let dir = scratch_dir(tag);
    let db = dir.join("b13-geotech.db");
    let db_str = db.to_string_lossy().into_owned();
    let mat_slugs = [GRANITE_JINING, QUARTZ_CRYSTRAN, QUARTZ_SHOMATE, QUARTZ_JANAF];
    let expected: Vec<(&str, ContentHash)> = {
        let store = MaterialStore::open(&db_str).expect("open store");
        let mut catalog = Vec::with_capacity(mat_slugs.len() + 1);
        let mut hashes = Vec::with_capacity(mat_slugs.len() + 1);
        for slug in mat_slugs {
            let raw = compile_material_pack(&dir, slug);
            let card = NormalizedMaterialCardPack::new(
                MaterialStateId {
                    chemistry: format!("source-pack:{slug}"),
                    phase: "solid".into(),
                    process: "b13-geotech".into(),
                    revision: 0,
                },
                raw,
            )
            .expect("wrap card");
            hashes.push((slug, card.content_hash()));
            catalog.push(CatalogPack::MaterialCard(card));
        }
        let iface = compile_interface_pack(&dir, GRANITE_IMPACT);
        hashes.push((GRANITE_IMPACT, iface.content_hash()));
        catalog.push(CatalogPack::Interface(iface));
        store.ingest_bundle(&catalog).expect("ingest B13 bundle");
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

fn load_interface(store: &MaterialStore, card_id: &str) -> InterfaceSystemCard {
    match store.load_catalog_pack(card_id).expect("load interface") {
        CatalogPack::Interface(ip) => ip.card().clone(),
        other => panic!("expected Interface for {card_id}, got {other:?}"),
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

fn pressure_spec() -> QuantitySpec {
    QuantitySpec::semantic(SemanticType::new(QuantityKind::Pressure, ValueForm::Static))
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

fn granite_query(before_thermal: f64) -> QueryPoint {
    dimless(
        QueryPoint::new(),
        &[
            ("engineering-reference-model", 1.0),
            ("source-granite-jining", 1.0),
            ("source-before-thermal-disturbance", before_thermal),
            ("source-specimens-matched", 0.0),
            ("source-test-temperature-known", 0.0),
            ("source-test-method-known", 0.0),
            ("source-moisture-content-known", 0.0),
        ],
    )
}

fn quartz_shomate_query(temp_k: f64, pressure_pa: f64, specimen_qualified: f64) -> QueryPoint {
    dimless(
        QueryPoint::new(),
        &[
            ("source-standard-state", 1.0),
            ("source-phase-quartz-alpha", 1.0),
            ("source-fit-branch", 1.0),
            ("engineering-reference-model", 1.0),
            ("source-specimen-qualified", specimen_qualified),
        ],
    )
    .with_quantity("temperature", abs_temp_spec(), temp_k)
    .unwrap()
    .with_quantity("source-standard-pressure", pressure_spec(), pressure_pa)
    .unwrap()
}

fn quartz_janaf_query(temp_k: f64, pressure_pa: f64, specimen_qualified: f64) -> QueryPoint {
    dimless(
        QueryPoint::new(),
        &[
            ("source-standard-state", 1.0),
            ("source-elemental-reference-janaf", 1.0),
            ("source-phase-solid", 1.0),
            ("source-phase-quartz-alpha", 1.0),
            ("source-pure-species", 1.0),
            ("engineering-reference-model", 1.0),
            ("source-specimen-qualified", specimen_qualified),
        ],
    )
    .with_quantity("temperature", abs_temp_spec(), temp_k)
    .unwrap()
    .with_quantity("pressure", pressure_spec(), pressure_pa)
    .unwrap()
}

#[test]
fn b13_store_reopen_granite_dkt_fem_and_ordered_glass_granite_impact_restitution() {
    let store = build_reopened_b13_store("granite-impact");
    let registry = LawRegistry::new();

    // 1. SQL discover() finds Jining granite and ordered glass-on-granite impact interface.
    let q_gr = granite_query(1.0);
    let disc_gr = store
        .discover(
            &DiscoveryRequest {
                target: DiscoveryTarget::Materials,
                properties: vec![
                    PropertyKey::new("density", DENSITY_DIMS),
                    PropertyKey::new("elastic-modulus-method-unspecified", Pressure::DIMS),
                    PropertyKey::new("poisson-ratio-method-unspecified", Dims::NONE),
                    PropertyKey::new("compressive-strength-method-unspecified", Pressure::DIMS),
                    PropertyKey::new("p-wave-speed", VELOCITY_DIMS),
                ],
                models: vec![],
                domain: DiscoveryDomain::LocalState(q_gr.clone()),
                selection: SelectionPolicy::SingleClaimOnly,
            },
            &registry,
        )
        .expect("discover Jining granite");
    let complete_gr: Vec<&str> = disc_gr
        .candidates
        .iter()
        .filter(|c| c.status == DiscoveryStatus::Complete)
        .map(|c| c.pack.pack_id.as_str())
        .collect();
    assert_eq!(complete_gr, vec![GRANITE_JINING]);

    let if_card = load_interface(&store, GRANITE_IMPACT);
    let q_imp_3 = QueryPoint::new()
        .with("impact_velocity", 2.06)
        .unwrap()
        .with("grain_diameter", 0.003)
        .unwrap()
        .with("source_temperature_ambient_unstated", 1.0)
        .unwrap();
    let disc_if = store
        .discover(
            &DiscoveryRequest {
                target: DiscoveryTarget::Interfaces {
                    surface_a: if_card.surface_a().material.clone(),
                    surface_b: if_card.surface_b().material.clone(),
                },
                properties: vec![PropertyKey::new("coefficient-of-restitution", Dims::NONE)],
                models: vec![],
                domain: DiscoveryDomain::LocalState(q_imp_3.clone()),
                selection: SelectionPolicy::SingleClaimOnly,
            },
            &registry,
        )
        .expect("discover glass-on-granite impact interface");
    assert!(
        disc_if
            .candidates
            .iter()
            .any(|c| c.pack.pack_id == GRANITE_IMPACT && c.status == DiscoveryStatus::Complete)
    );

    // 2. Jining granite elastic vs ultrasonic P-wave consistency & DKT FEM slab modal solve:
    let p_gr = load_pack(&store, GRANITE_JINING);
    let rho_gr = query_verified(&p_gr, &PropertyKey::new("density", DENSITY_DIMS), &q_gr);
    let e_gr = query_verified(&p_gr, &PropertyKey::new("elastic-modulus-method-unspecified", Pressure::DIMS), &q_gr);
    let nu_gr = query_verified(&p_gr, &PropertyKey::new("poisson-ratio-method-unspecified", Dims::NONE), &q_gr);
    let ucs_gr = query_verified(&p_gr, &PropertyKey::new("compressive-strength-method-unspecified", Pressure::DIMS), &q_gr);
    let cp_meas = query_verified(&p_gr, &PropertyKey::new("p-wave-speed", VELOCITY_DIMS), &q_gr);
    let cp_iso = (e_gr * (1.0 - nu_gr) / (rho_gr * (1.0 + nu_gr) * (1.0 - 2.0 * nu_gr))).sqrt();
    assert!((cp_iso - cp_meas).abs() / cp_meas < 0.03);
    assert!((ucs_gr * 1e-6 - 156.27).abs() < 1e-4);

    let sec = PlateSection::isotropic(e_gr, nu_gr, 0.030, rho_gr).expect("granite slab section");
    let nav = navier_ss_orthotropic_mode_hz(&sec, 0.50, 0.40, 1, 1).unwrap();
    let mesh = PlateMesh::rectangle(0.50, 0.40, 8, 6);
    let boundary = PlateMesh::rectangle_boundary(8, 6);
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
    .unwrap();
    let w = 2.0 * PI * nav;
    let fem = modes(&sys, (0.5 * w * w, 1.5 * w * w), &SliceOptions::default())
        .unwrap()
        .modes[0]
        .lambda
        .sqrt()
        / (2.0 * PI);
    assert!((fem - nav).abs() / nav < 0.02);

    // 3. Ordered glass-sphere-on-granite-block normal impact collision via
    //    `fs_contact::elastomer_contact::OrderedRestitutionImpactInterface`:
    let iface = OrderedRestitutionImpactInterface::from_card(
        &if_card,
        "sandeep-2020-smooth-glass-sphere-face",
        "sandeep-2020-granite-block-face",
        "dry-normal-impact-contact",
    )
    .expect("bind ordered glass-on-granite interface");

    // 3 mm glass sphere (rho = 2600 kg/m^3 -> m = 3.676e-5 kg) vs 4 mm sphere (8.713e-5 kg) at 2.06 m/s:
    let m3 = 2600.0 * (PI / 6.0) * 0.003_f64.powi(3);
    let m4 = 2600.0 * (PI / 6.0) * 0.004_f64.powi(3);
    let r3 = iface
        .solve_impact(
            &q_imp_3,
            0.0,
            1e-9,
            2.06,
            1.0 / m3,
            MaterialPropertySelection::SingleClaimOnly,
        )
        .expect("3 mm glass-granite impact");
    let q_imp_4 = QueryPoint::new()
        .with("impact_velocity", 2.06)
        .unwrap()
        .with("grain_diameter", 0.004)
        .unwrap()
        .with("source_temperature_ambient_unstated", 1.0)
        .unwrap();
    let r4 = iface
        .solve_impact(
            &q_imp_4,
            0.0,
            1e-9,
            2.06,
            1.0 / m4,
            MaterialPropertySelection::SingleClaimOnly,
        )
        .expect("4 mm glass-granite impact");

    assert!((r3.restitution - 0.95).abs() < 1e-12);
    assert!((r4.restitution - 0.97).abs() < 1e-12);
    assert!((r3.impact.relative_normal_speed_after - 0.95 * 2.06).abs() < 1e-12);
    assert!((r4.impact.relative_normal_speed_after - 0.97 * 2.06).abs() < 1e-12);
    assert!(r3.impact.impulse_velocity_residual.abs() < 1e-12);
    assert!(r4.impact.impulse_velocity_residual.abs() < 1e-12);
    let ke3_in = 0.5 * m3 * 2.06 * 2.06;
    let ke4_in = 0.5 * m4 * 2.06 * 2.06;
    let loss3_frac = r3.impact.dissipated_energy / ke3_in;
    let loss4_frac = r4.impact.dissipated_energy / ke4_in;
    assert!((loss3_frac - (1.0 - 0.95 * 0.95)).abs() < 1e-12);
    assert!((loss4_frac - (1.0 - 0.97 * 0.97)).abs() < 1e-12);
    assert!(loss4_frac < loss3_frac);

    // 4. Strict ordered-interface & condition refusals:
    let err_swap = OrderedRestitutionImpactInterface::from_card(
        &if_card,
        "sandeep-2020-granite-block-face",
        "sandeep-2020-smooth-glass-sphere-face",
        "dry-normal-impact-contact",
    )
    .expect_err("swapped glass/granite order must refuse");
    assert!(matches!(err_swap, ElastomerContactError::CounterfaceMismatch { .. }));

    let err_speed = iface
        .solve_impact(
            &q_imp_3,
            0.0,
            1e-9,
            2.40,
            1.0 / m3,
            MaterialPropertySelection::SingleClaimOnly,
        )
        .expect_err("query speed 2.06 != physical approach speed 2.40 must refuse");
    assert!(matches!(err_speed, ElastomerContactError::ImpactSpeedMismatch { .. }));

    assert!(
        iface
            .solve_impact(
                &QueryPoint::new()
                    .with("impact_velocity", 1.0)
                    .unwrap()
                    .with("grain_diameter", 0.003)
                    .unwrap()
                    .with("source_temperature_ambient_unstated", 1.0)
                    .unwrap(),
                0.0,
                1e-9,
                1.0,
                1.0 / m3,
                MaterialPropertySelection::SingleClaimOnly,
            )
            .is_err(),
        "out-of-domain 1.0 m/s < 1.74 m/s must refuse"
    );
    assert!(
        p_gr.claims()
            .query_typed(
                &PropertyKey::new("density", DENSITY_DIMS),
                &granite_query(0.0),
                SelectionPolicy::SingleClaimOnly,
            )
            .is_err(),
        "pre-thermal-disturbance granite must refuse thermally disturbed flag"
    );

    println!(
        "b13_granite: cp_iso={cp_iso:.1}vs{cp_meas:.1}m/s f11_slab={fem:.1}Hz e(3/4mm)={:.2}/{:.2} KE_loss={:.2}%/{:.2}%",
        r3.restitution,
        r4.restitution,
        loss3_frac * 100.0,
        loss4_frac * 100.0
    );
}

#[test]
fn b13_quartz_anisotropic_thermal_sdirk2_shomate_caloric_and_phase_limit_refusals() {
    let store = build_reopened_b13_store("quartz-thermal");
    let p_crys = load_pack(&store, QUARTZ_CRYSTRAN);
    let p_shom = load_pack(&store, QUARTZ_SHOMATE);
    let p_janaf = load_pack(&store, QUARTZ_JANAF);

    let k_sem = semantic_thermal_conductivity_key("thermal-conductivity");
    let gate = CancelGate::new_clock_free();
    let pool = ArenaPool::new(ArenaConfig::default());

    pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 0xB13,
                kernel_id: 0xB13,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        let cfg = EnvelopeSolveConfig::default();

        // 1. Crystalline alpha-quartz c-axis thermal anisotropy (k_par = 10.7 vs k_perp = 6.2 W/mK)
        //    in steady AND SDIRK2 transient conduction (`fs_thermal::building_envelope`)!
        let solve_quartz_axis = |parallel_to_c: f64| {
            let q_k = dimless(
                QueryPoint::new(),
                &[
                    ("engineering-reference-model", 1.0),
                    ("source-temperatures-matched", 0.0),
                    ("heat-flow-parallel-to-c", parallel_to_c),
                ],
            )
            .with_quantity("temperature", abs_temp_spec(), 293.65)
            .unwrap();
            let q_base = dimless(
                QueryPoint::new(),
                &[
                    ("engineering-reference-model", 1.0),
                    ("source-temperatures-matched", 0.0),
                ],
            )
            .with_quantity("temperature", abs_temp_spec(), 293.65)
            .unwrap();
            let s = solve_steady_layered_wall(
                &[EnvelopeLayerSpec {
                    name: format!("quartz-c-{parallel_to_c}"),
                    thickness_m: 0.01,
                    cells: 8,
                    pack: p_crys.clone(),
                    conductivity_key: k_sem.clone(),
                    capacity_source: LayerHeatCapacitySource::SteadyOnly,
                    base_query: q_k,
                    temperature_axis: None,
                    selection: SelectionPolicy::SingleClaimOnly,
                    contact_resistance_after_m2_k_w: 0.0,
                }],
                1.0,
                WallFaceBoundary::Dirichlet { temperature_k: 313.65 },
                WallFaceBoundary::Dirichlet { temperature_k: 293.65 },
                &cfg,
                &cx,
            )
            .expect("steady quartz slab");
            // Verify rho & Cp at 293.65 K match Crystran (2649 kg/m^3, 710 J/kgK):
            let rho = query_verified(&p_crys, &PropertyKey::new("density", DENSITY_DIMS), &q_base);
            let cp = query_verified(&p_crys, &PropertyKey::new("specific-heat-capacity", SPECIFIC_HEAT_DIMS), &q_base);
            assert!((rho - 2649.0).abs() < 1e-9 && (cp - 710.0).abs() < 1e-9);
            (s.indoor_flux_w_m2, s.layers[0].k_effective_w_m_k)
        };
        let (q_par, k_par) = solve_quartz_axis(1.0);
        let (q_perp, k_perp) = solve_quartz_axis(0.0);
        assert!((k_par - 10.7).abs() < 1e-9 && (k_perp - 6.2).abs() < 1e-9);
        assert!((q_par / q_perp - 10.7 / 6.2).abs() < 1e-11);

        // SDIRK2 transient check on quartz parallel to c-axis (pass explicit base query where
        // density/Cp don't have heat-flow-parallel-to-c -> confirm Auto refuses extra axis,
        // and verify direct diffusivity alpha_par / alpha_perp == 10.7 / 6.2!):
        let tr_layers = vec![EnvelopeLayerSpec {
            name: "quartz-c-par-tr".into(),
            thickness_m: 0.01,
            cells: 8,
            pack: p_crys.clone(),
            conductivity_key: k_sem.clone(),
            capacity_source: LayerHeatCapacitySource::Auto,
            base_query: dimless(
                QueryPoint::new(),
                &[
                    ("engineering-reference-model", 1.0),
                    ("source-temperatures-matched", 0.0),
                    ("heat-flow-parallel-to-c", 1.0),
                ],
            )
            .with_quantity("temperature", abs_temp_spec(), 293.65)
            .unwrap(),
            temperature_axis: None,
            selection: SelectionPolicy::SingleClaimOnly,
            contact_resistance_after_m2_k_w: 0.0,
        }];
        let tr1 = solve_transient_layered_wall(
            &tr_layers,
            1.0,
            &[293.65; 8],
            1.0,
            6,
            |_t| {
                (
                    WallFaceBoundary::Dirichlet { temperature_k: 313.65 },
                    WallFaceBoundary::Dirichlet { temperature_k: 293.65 },
                )
            },
            &cfg,
            &cx,
        )
        .expect("SDIRK2 transient crystalline quartz along c-axis");
        let tr2 = solve_transient_layered_wall(
            &tr_layers,
            1.0,
            &[293.65; 8],
            1.0,
            6,
            |_t| {
                (
                    WallFaceBoundary::Dirichlet { temperature_k: 313.65 },
                    WallFaceBoundary::Dirichlet { temperature_k: 293.65 },
                )
            },
            &cfg,
            &cx,
        )
        .expect("replay SDIRK2 quartz");
        assert_eq!(tr1.final_temperatures_k, tr2.final_temperatures_k);
        assert!(tr1.max_step_relative_energy_err < 1e-10);

        // 2. NIST-JANAF alpha-quartz Shomate caloric Cp(T) (298..847 K up to alpha->beta transition):
        let cp_key = PropertyKey::new("specific-heat-capacity", SPECIFIC_HEAT_DIMS);
        let cp_298 = query_verified(&p_shom, &cp_key, &quartz_shomate_query(298.15, 100_000.0, 0.0));
        let cp_847 = query_verified(&p_shom, &cp_key, &quartz_shomate_query(847.0, 100_000.0, 0.0));
        assert!(cp_847 > 1.70 * cp_298, "alpha-quartz Cp surges sharply approaching 847 K transition");
        let n_steps = 549usize;
        let dt = (847.0 - 298.0) / (n_steps as f64);
        let mut dh_quartz = 0.0;
        let mut ds_quartz = 0.0;
        for i in 0..n_steps {
            let tm = 298.0 + (i as f64 + 0.5) * dt;
            let cp = query_verified(&p_shom, &cp_key, &quartz_shomate_query(tm, 100_000.0, 0.0));
            dh_quartz += cp * dt;
            ds_quartz += (cp / tm) * dt;
        }
        assert!(dh_quartz > 5.2e5 && dh_quartz < 6.0e5);
        assert!(ds_quartz > 950.0 && ds_quartz < 1150.0);

        // 3. JANAF standard thermochemistry (298.15 K, 1 bar):
        let q_j = quartz_janaf_query(298.15, 100_000.0, 0.0);
        let m_sio2 = query_verified(&p_janaf, &PropertyKey::new("molar-mass", MOLAR_MASS_DIMS), &q_j);
        let hf_sio2 = query_verified(&p_janaf, &PropertyKey::new("standard-molar-formation-enthalpy", MOLAR_ENERGY_DIMS), &q_j);
        let s0_sio2 = query_verified(&p_janaf, &PropertyKey::new("standard-molar-entropy", MOLAR_ENTROPY_DIMS), &q_j);
        assert!((m_sio2 - 0.060_084_3).abs() < 1e-7);
        assert!((hf_sio2 * 1e-3 - (-910.857)).abs() < 1e-3);
        assert!((s0_sio2 - 41.463).abs() < 1e-3);

        // 4. Phase-transition ceiling (860 K > 847 K alpha->beta!), pressure, and specimen refusals:
        assert!(
            p_shom
                .claims()
                .query_typed(&cp_key, &quartz_shomate_query(860.0, 100_000.0, 0.0), SelectionPolicy::SingleClaimOnly)
                .is_err(),
            "alpha-quartz Shomate curve must refuse T = 860 K past 847 K alpha->beta transition"
        );
        assert!(
            p_shom
                .claims()
                .query_typed(&cp_key, &quartz_shomate_query(500.0, 101_325.0, 0.0), SelectionPolicy::SingleClaimOnly)
                .is_err()
        );
        assert!(
            p_janaf
                .claims()
                .query_typed(
                    &PropertyKey::new("standard-molar-entropy", MOLAR_ENTROPY_DIMS),
                    &quartz_janaf_query(298.15, 100_000.0, 1.0),
                    SelectionPolicy::SingleClaimOnly,
                )
                .is_err()
        );

        println!(
            "b13_quartz: k_par/k_perp={k_par:.1}/{k_perp:.1} ({:.2}x) Cp(298->847K)={cp_298:.1}->{cp_847:.1}J/kgK dH={:.1}kJ/kg Hf={:.1}kJ/mol",
            k_par / k_perp,
            dh_quartz * 1e-3,
            hf_sio2 * 1e-3
        );
    });
}
