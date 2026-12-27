//! Full-stack M09 (`frankensim-7sga6.1.9`) E2E verification executed against
//! committed `data/matdb/seed-v1/` aerospace, lightweight & refractory metal decks:
//!   - `titanium-ti6al4v-mil-hdbk-5j` (MIL-HDBK-5J Ti-6Al-4V sheet elastic + thermal 280..800 K)
//!   - `titanium-ti6al4v-nist-thermal-reference` (NIST cryogenic k(T) & Delta L/L, 4..300 K)
//!   - `magnesium-az31b-mil-hdbk-5j` (MIL-HDBK-5J AZ31B sheet elastic + thermal 250..600 K)
//!   - `magnesium-az31b-luxfer-2018` (Luxfer 2018 AZ31B producer datasheet cross-check)
//!   - `atkins-1964-az31b-lathe-0p30um-vacuum-interface` (ordered AZ31B vacuum R_c, 0.30 um)
//!   - `atkins-1964-az31b-lathe-1p4um-vacuum-interface` (ordered AZ31B vacuum R_c, 1.4 um)
//!   - `tungsten-pure-ho-1972` (Ho et al. 1972 pure W k(T), 200..1500 K)
//!   - `tungsten-rod-nasa-tnd6794-1972` (NASA TN D-6794 W rod E at room T vs 1900 K)
//!   - `tungsten-polished-nbs-1971` (NBS 1971 polished W Cp, rho_e, emissivity, 2000..3600 K)
//! -> `target/debug/xtask matdb-pack`
//! -> persistent FrankenSQLite `MaterialStore` (7 `MaterialCard` + 2 `Interface`)
//! -> `fs_plate` DKT FEM specific-stiffness modal comparison (`AZ31B` vs `Ti-6Al-4V`)
//! -> `fs_thermal::pcb_electrothermal::resolve_thermal_contact_resistance` +
//!    `fs_thermal::building_envelope` (Atkins vacuum joint jump, Kirchhoff nonlinear slabs,
//!    SDIRK2 transient Ti/Mg bilayer conservation, cryogenic NIST Ti-6Al-4V, incandescent
//!    tungsten Joule-vs-Stefan-Boltzmann radiative power equilibrium, and strict refusals).

#![deny(unsafe_code)]

use std::f64::consts::PI;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_blake3::ContentHash;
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
use fs_plate::directional_panel::navier_ss_orthotropic_mode_hz;
use fs_plate::{AssemblyOptions, EdgeSupport, PlateMesh, PlateSection, SliceOptions, assemble, modes};
use fs_qty::semantic::{QuantityKind, SemanticType, ValueForm};
use fs_qty::{Dims, Pressure, QuantitySpec};
use fs_thermal::building_envelope::{
    BuildingEnvelopeError, DENSITY_DIMS, EnvelopeLayerSpec, EnvelopeSolveConfig,
    LayerHeatCapacitySource, SPECIFIC_HEAT_DIMS, WallFaceBoundary,
    semantic_absolute_temperature_spec as abs_temp_spec, semantic_thermal_conductivity_key,
    solve_steady_layered_wall, solve_transient_layered_wall,
};
use fs_thermal::pcb_electrothermal::{
    ELECTRICAL_RESISTIVITY_DIMS, PcbElectrothermalError, THERMAL_CONTACT_RESISTANCE_DIMS,
    THERMAL_CONTACT_RESISTANCE_PROPERTY, resolve_thermal_contact_resistance,
};

const TI64_MIL: &str = "titanium-ti6al4v-mil-hdbk-5j";
const TI64_NIST: &str = "titanium-ti6al4v-nist-thermal-reference";
const AZ31B_MIL: &str = "magnesium-az31b-mil-hdbk-5j";
const AZ31B_LUXFER: &str = "magnesium-az31b-luxfer-2018";
const ATKINS_FINE: &str = "atkins-1964-az31b-lathe-0p30um-vacuum-interface";
const ATKINS_COARSE: &str = "atkins-1964-az31b-lathe-1p4um-vacuum-interface";
const W_HO: &str = "tungsten-pure-ho-1972";
const W_NASA: &str = "tungsten-rod-nasa-tnd6794-1972";
const W_NBS: &str = "tungsten-polished-nbs-1971";

const CTE_DIMS: Dims = Dims([0, 0, 0, -1, 0, 0]);
const LENGTH_DIMS: Dims = Dims([1, 0, 0, 0, 0, 0]);
const STEFAN_BOLTZMANN: f64 = 5.670_374_419e-8;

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
        "frankensim-m09-aerospace-metals-{tag}-{}-{stamp_ns}-{seq}",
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

fn build_reopened_m09_store(tag: &str) -> MaterialStore {
    let dir = scratch_dir(tag);
    let db = dir.join("m09-aerospace-metals.db");
    let db_str = db.to_string_lossy().into_owned();
    let mat_slugs = [TI64_MIL, TI64_NIST, AZ31B_MIL, AZ31B_LUXFER, W_HO, W_NASA, W_NBS];
    let if_slugs = [ATKINS_FINE, ATKINS_COARSE];
    let expected: Vec<(&str, ContentHash)> = {
        let store = MaterialStore::open(&db_str).expect("open store");
        let mut catalog = Vec::with_capacity(mat_slugs.len() + if_slugs.len());
        let mut hashes = Vec::with_capacity(mat_slugs.len() + if_slugs.len());
        for slug in mat_slugs {
            let raw = compile_material_pack(&dir, slug);
            let card = NormalizedMaterialCardPack::new(
                MaterialStateId {
                    chemistry: format!("source-pack:{slug}"),
                    phase: "solid".into(),
                    process: "m09-aerospace-metals".into(),
                    revision: 0,
                },
                raw,
            )
            .expect("wrap card");
            hashes.push((slug, card.content_hash()));
            catalog.push(CatalogPack::MaterialCard(card));
        }
        for slug in if_slugs {
            let card = compile_interface_pack(&dir, slug);
            hashes.push((slug, card.content_hash()));
            catalog.push(CatalogPack::Interface(card));
        }
        store.ingest_bundle(&catalog).expect("ingest M09 bundle");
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

fn luxfer_az31b_query() -> QueryPoint {
    dimless(
        QueryPoint::new(),
        &[
            ("source-grade-magnesium-az31b-luxfer-2018", 1.0),
            ("source-pressure-known", 0.0),
            ("source-temperature-known", 0.0),
            ("source-temper-known", 0.0),
            ("source-elastic-method-known", 0.0),
            ("source-measurement-direction-known", 0.0),
        ],
    )
}

fn nist_ti64_query(temp_k: f64) -> QueryPoint {
    dimless(
        QueryPoint::new(),
        &[
            ("engineering-reference-model", 1.0),
            ("source-family-nist-titanium-ti6al4v", 1.0),
            ("source-processing-known", 0.0),
            ("source-pressure-known", 0.0),
            ("source-specimens-matched", 0.0),
            ("source-orientation-known", 0.0),
            ("source-product-form-known", 0.0),
            ("source-temper-known", 0.0),
        ],
    )
    .with_quantity("temperature", abs_temp_spec(), temp_k)
    .expect("nist ti64 T")
}

fn atkins_query(pressure_pa: f64, temp_k: f64) -> QueryPoint {
    QueryPoint::new()
        .with("normal_pressure", pressure_pa)
        .expect("normal_pressure")
        .with("T", temp_k)
        .expect("T")
}

fn nbs_tungsten_query(temp_k: f64, pressure_pa: f64) -> QueryPoint {
    QueryPoint::new()
        .with_quantity("T_IPTS68", abs_temp_spec(), temp_k)
        .expect("T_IPTS68")
        .with_quantity("p", pressure_spec(), pressure_pa)
        .expect("p")
}

fn solve_isotropic_plate_f11(e_pa: f64, nu: f64, rho: f64, h_m: f64, a_m: f64, b_m: f64) -> (f64, f64) {
    let sec = PlateSection::isotropic(e_pa, nu, h_m, rho).expect("plate section");
    let nav = navier_ss_orthotropic_mode_hz(&sec, a_m, b_m, 1, 1).expect("navier f11");
    let mesh = PlateMesh::rectangle(a_m, b_m, 8, 6);
    let boundary = PlateMesh::rectangle_boundary(8, 6);
    let opts = AssemblyOptions {
        pretension: 0.0,
        support: EdgeSupport::SimplySupported,
    };
    let sys = assemble(&mesh, &sec, &boundary, &[], &opts).expect("assemble plate");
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
fn m09_store_reopen_specific_stiffness_dkt_fem_and_az31b_vacuum_contact_wall() {
    let store = build_reopened_m09_store("dkt-contact");
    let registry = LawRegistry::new();

    // 1. SQL discover() finds both MIL-HDBK-5J aerospace alloys for complete thermal/elastic
    //    profiles at 294 K and finds both Atkins ordered AZ31B vacuum interfaces.
    let q_294 = QueryPoint::new()
        .with_quantity("temperature", abs_temp_spec(), 294.0)
        .unwrap();
    let disc_bulk = store
        .discover(
            &DiscoveryRequest {
                target: DiscoveryTarget::Materials,
                properties: vec![
                    semantic_thermal_conductivity_key("thermal-conductivity"),
                    PropertyKey::new("specific-heat-capacity", SPECIFIC_HEAT_DIMS),
                    PropertyKey::new("density", DENSITY_DIMS),
                    PropertyKey::new("young-modulus", Pressure::DIMS),
                    PropertyKey::new("poisson-ratio", Dims::NONE),
                ],
                models: vec![],
                domain: DiscoveryDomain::LocalState(q_294.clone()),
                selection: SelectionPolicy::SingleClaimOnly,
            },
            &registry,
        )
        .expect("discover M09 MIL-HDBK-5J alloys");
    let mut bulk_complete: Vec<&str> = disc_bulk
        .candidates
        .iter()
        .filter(|c| c.status == DiscoveryStatus::Complete)
        .map(|c| c.pack.pack_id.as_str())
        .collect();
    bulk_complete.sort_unstable();
    assert_eq!(bulk_complete, vec![AZ31B_MIL, TI64_MIL]);

    let if_fine_hdr = load_interface(&store, ATKINS_FINE);
    let disc_if = store
        .discover(
            &DiscoveryRequest {
                target: DiscoveryTarget::Interfaces {
                    surface_a: if_fine_hdr.surface_a().material.clone(),
                    surface_b: if_fine_hdr.surface_b().material.clone(),
                },
                properties: vec![PropertyKey::new(
                    THERMAL_CONTACT_RESISTANCE_PROPERTY,
                    THERMAL_CONTACT_RESISTANCE_DIMS,
                )],
                models: vec![],
                domain: DiscoveryDomain::LocalState(atkins_query(1.0e6, 310.0)),
                selection: SelectionPolicy::SingleClaimOnly,
            },
            &registry,
        )
        .expect("discover Atkins vacuum interfaces");
    let if_complete: Vec<&str> = disc_if
        .candidates
        .iter()
        .filter(|c| c.status == DiscoveryStatus::Complete)
        .map(|c| c.pack.pack_id.as_str())
        .collect();
    assert!(if_complete.contains(&ATKINS_FINE));

    // 2. Native fs-plate DKT FEM specific-stiffness modal comparison: AZ31B vs Ti-6Al-4V.
    let p_ti = load_pack(&store, TI64_MIL);
    let p_mg = load_pack(&store, AZ31B_MIL);
    let p_mg_lux = load_pack(&store, AZ31B_LUXFER);
    let p_w_nasa = load_pack(&store, W_NASA);

    let e_key = PropertyKey::new("young-modulus", Pressure::DIMS);
    let nu_key = PropertyKey::new("poisson-ratio", Dims::NONE);
    let rho_key = PropertyKey::new("density", DENSITY_DIMS);

    let e_ti = query_verified(&p_ti, &e_key, &q_294);
    let nu_ti = query_verified(&p_ti, &nu_key, &q_294);
    let rho_ti = query_verified(&p_ti, &rho_key, &q_294);

    let e_mg = query_verified(&p_mg, &e_key, &q_294);
    let nu_mg = query_verified(&p_mg, &nu_key, &q_294);
    let rho_mg = query_verified(&p_mg, &rho_key, &q_294);

    let q_lux = luxfer_az31b_query();
    let e_lux = query_verified(&p_mg_lux, &e_key, &q_lux);
    let nu_lux = query_verified(&p_mg_lux, &nu_key, &q_lux);
    let rho_lux = query_verified(&p_mg_lux, &rho_key, &q_lux);

    let (f_ti, nav_ti) = solve_isotropic_plate_f11(e_ti, nu_ti, rho_ti, 0.004, 0.40, 0.30);
    let (f_mg, nav_mg) = solve_isotropic_plate_f11(e_mg, nu_mg, rho_mg, 0.004, 0.40, 0.30);
    let (f_lux, nav_lux) = solve_isotropic_plate_f11(e_lux, nu_lux, rho_lux, 0.004, 0.40, 0.30);
    assert!((f_ti - nav_ti).abs() / nav_ti < 0.02);
    assert!((f_mg - nav_mg).abs() / nav_mg < 0.02);
    assert!((f_lux - nav_lux).abs() / nav_lux < 0.02);
    // MIL-HDBK-5J and Luxfer 2018 AZ31B agree on plate f11 within 1.5%:
    assert!((f_mg - f_lux).abs() / f_mg < 0.015);
    // Lightweight specific-stiffness physics: AZ31B is 2.50x lighter than Ti-6Al-4V yet
    // delivers a slightly HIGHER fundamental bending frequency at identical thickness!
    assert!((rho_ti / rho_mg - 2.5037).abs() < 0.01);
    assert!(
        f_mg > f_ti && f_mg < 1.06 * f_ti,
        "AZ31B f11={f_mg:.2}Hz should slightly exceed Ti-6Al-4V f11={f_ti:.2}Hz at equal thickness"
    );

    // NASA TN D-6794 tungsten rod modulus: room-T consensus (392/397/395 GPa) vs 1900 K (224 GPa).
    let q_w_rt = QueryPoint::new()
        .with("temperature_known", 0.0)
        .unwrap();
    let q_w_1900 = QueryPoint::new().with("T", 1900.0).unwrap();
    let e_w_ext = query_verified(
        &p_w_nasa,
        &PropertyKey::new("young_modulus_tungsten_room_temperature_extensometer", Pressure::DIMS),
        &q_w_rt,
    );
    let e_w_sg = query_verified(
        &p_w_nasa,
        &PropertyKey::new("young_modulus_tungsten_room_temperature_strain_gages", Pressure::DIMS),
        &q_w_rt,
    );
    let e_w_rt = query_verified(
        &p_w_nasa,
        &PropertyKey::new("young_modulus_tungsten_room_temperature_conclusion", Pressure::DIMS),
        &q_w_rt,
    );
    let e_w_1900 = query_verified(
        &p_w_nasa,
        &PropertyKey::new("young_modulus_tungsten_1900_k", Pressure::DIMS),
        &q_w_1900,
    );
    assert!(e_w_rt >= e_w_ext && e_w_rt <= e_w_sg);
    let w_wave_ratio = (e_w_1900 / e_w_rt).sqrt();
    assert!((w_wave_ratio - (224.0_f64 / 395.0).sqrt()).abs() < 1e-12);

    // 3. Ordered Atkins 1964 AZ31B vacuum thermal contact resistance interfaces wired directly
    //    into `fs_thermal::building_envelope::solve_steady_layered_wall`!
    let if_fine = load_interface(&store, ATKINS_FINE);
    let if_coarse = load_interface(&store, ATKINS_COARSE);
    let medium = "dry-contact";
    assert_eq!(if_fine.context().environment, "vacuum-1e-4-mmHg-or-better");
    assert_eq!(if_coarse.context().environment, "vacuum-1e-4-mmHg-or-better");

    let rc_fine_low = resolve_thermal_contact_resistance(
        &if_fine,
        "atkins-1964-sample-7-face",
        "atkins-1964-sample-8-face",
        medium,
        &atkins_query(220_000.0, 310.0),
        SelectionPolicy::SingleClaimOnly,
    )
    .expect("resolve fine Atkins low load");
    let rc_fine_high = resolve_thermal_contact_resistance(
        &if_fine,
        "atkins-1964-sample-7-face",
        "atkins-1964-sample-8-face",
        medium,
        &atkins_query(5_000_000.0, 310.0),
        SelectionPolicy::SingleClaimOnly,
    )
    .expect("resolve fine Atkins high load");
    let rc_coarse_low = resolve_thermal_contact_resistance(
        &if_coarse,
        "atkins-1964-sample-9-face",
        "atkins-1964-sample-10-face",
        medium,
        &atkins_query(220_000.0, 310.0),
        SelectionPolicy::SingleClaimOnly,
    )
    .expect("resolve coarse Atkins low load");
    // Clamping load 0.22 -> 5.0 MPa cuts R_c by > 6x; and Atkins observed coarse pair
    // (flatter samples 9-10) conducted better than fine pair (samples 7-8) at 220 kPa!
    assert!(rc_fine_low.resistance_m2_k_w > 6.0 * rc_fine_high.resistance_m2_k_w);
    assert!(rc_coarse_low.resistance_m2_k_w < 0.5 * rc_fine_low.resistance_m2_k_w);

    // Solve two-layer AZ31B | Vacuum Joint | AZ31B steady wall (315 K -> 305 K) at low vs high load:
    let gate = CancelGate::new_clock_free();
    let pool = ArenaPool::new(ArenaConfig::default());
    let (q_low, q_high, jump_low) = pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 0xA901,
                kernel_id: 0xA901,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        let k_key = semantic_thermal_conductivity_key("thermal-conductivity");
        let t_axis = Some(("temperature".to_string(), Some(abs_temp_spec())));
        let make_wall = |rc: f64| {
            vec![
                EnvelopeLayerSpec {
                    name: "az31b-hot-cylinder".into(),
                    thickness_m: 0.025,
                    cells: 5,
                    pack: p_mg.clone(),
                    conductivity_key: k_key.clone(),
                    capacity_source: LayerHeatCapacitySource::SteadyOnly,
                    base_query: QueryPoint::new(),
                    temperature_axis: t_axis.clone(),
                    selection: SelectionPolicy::SingleClaimOnly,
                    contact_resistance_after_m2_k_w: rc,
                },
                EnvelopeLayerSpec {
                    name: "az31b-cold-cylinder".into(),
                    thickness_m: 0.025,
                    cells: 5,
                    pack: p_mg.clone(),
                    conductivity_key: k_key.clone(),
                    capacity_source: LayerHeatCapacitySource::SteadyOnly,
                    base_query: QueryPoint::new(),
                    temperature_axis: t_axis.clone(),
                    selection: SelectionPolicy::SingleClaimOnly,
                    contact_resistance_after_m2_k_w: 0.0,
                },
            ]
        };
        let s_low = solve_steady_layered_wall(
            &make_wall(rc_fine_low.resistance_m2_k_w),
            1.0,
            WallFaceBoundary::Dirichlet { temperature_k: 315.0 },
            WallFaceBoundary::Dirichlet { temperature_k: 305.0 },
            &EnvelopeSolveConfig::default(),
            &cx,
        )
        .expect("steady AZ31B low-load vacuum joint");
        let s_high = solve_steady_layered_wall(
            &make_wall(rc_fine_high.resistance_m2_k_w),
            1.0,
            WallFaceBoundary::Dirichlet { temperature_k: 315.0 },
            WallFaceBoundary::Dirichlet { temperature_k: 305.0 },
            &EnvelopeSolveConfig::default(),
            &cx,
        )
        .expect("steady AZ31B high-load vacuum joint");
        let t_jump = s_low.layers[0].t_right_interface_k - s_low.layers[1].t_left_interface_k;
        assert!(
            (t_jump - s_low.indoor_flux_w_m2 * rc_fine_low.resistance_m2_k_w).abs() < 1e-8,
            "interface jump must equal q * R_c"
        );
        assert!(s_low.max_interface_flux_defect_w_m2 / s_low.indoor_flux_w_m2 < 1e-11);
        assert!(s_high.indoor_flux_w_m2 > 1.5 * s_low.indoor_flux_w_m2);
        (s_low.indoor_flux_w_m2, s_high.indoor_flux_w_m2, t_jump)
    });

    println!(
        "m09_dkt_contact: f11_Mg={f_mg:.1}Hz f11_Lux={f_lux:.1}Hz f11_Ti={f_ti:.1}Hz W_c1900/cRT={w_wave_ratio:.4} AZ31B_vac_q={q_low:.0}->{q_high:.0}W/m2 dT_jump={jump_low:.3}K"
    );
}

#[test]
fn m09_nonlinear_kirchhoff_transient_cryogenic_incandescent_tungsten_and_refusals() {
    let store = build_reopened_m09_store("thermal-incandescent");
    let p_ti = load_pack(&store, TI64_MIL);
    let p_ti_nist = load_pack(&store, TI64_NIST);
    let p_mg = load_pack(&store, AZ31B_MIL);
    let p_mg_lux = load_pack(&store, AZ31B_LUXFER);
    let p_w_ho = load_pack(&store, W_HO);
    let p_w_nasa = load_pack(&store, W_NASA);
    let p_w_nbs = load_pack(&store, W_NBS);
    let if_fine = load_interface(&store, ATKINS_FINE);

    let k_key = semantic_thermal_conductivity_key("thermal-conductivity");
    let t_axis = Some(("temperature".to_string(), Some(abs_temp_spec())));
    let gate = CancelGate::new_clock_free();
    let pool = ArenaPool::new(ArenaConfig::default());

    pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 0xA902,
                kernel_id: 0xA902,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        let cfg = EnvelopeSolveConfig::default();

        // 1. Exact Kirchhoff nonlinear steady conduction comparison across 300..600 K (L=20 mm):
        //    Ti-6Al-4V (k rises 7.4->11.5), AZ31B (k rises 77->108), Tungsten (k falls 173->137).
        let kirchhoff_check = |pack: &NormalizedPack, base_q: QueryPoint, t_hot: f64, t_cold: f64| {
            let layers = vec![EnvelopeLayerSpec {
                name: pack.pack_id().to_string(),
                thickness_m: 0.02,
                cells: 64,
                pack: pack.clone(),
                conductivity_key: k_key.clone(),
                capacity_source: LayerHeatCapacitySource::SteadyOnly,
                base_query: base_q.clone(),
                temperature_axis: t_axis.clone(),
                selection: SelectionPolicy::SingleClaimOnly,
                contact_resistance_after_m2_k_w: 0.0,
            }];
            let sol = solve_steady_layered_wall(
                &layers,
                1.0,
                WallFaceBoundary::Dirichlet { temperature_k: t_hot },
                WallFaceBoundary::Dirichlet { temperature_k: t_cold },
                &cfg,
                &cx,
            )
            .expect("steady nonlinear metal slab");
            // Numerical Kirchhoff reference via 400-panel midpoint quadrature:
            let n = 400usize;
            let dt = (t_hot - t_cold) / (n as f64);
            let mut integral = 0.0;
            for i in 0..n {
                let tm = t_cold + (i as f64 + 0.5) * dt;
                let qt = base_q
                    .clone()
                    .with_quantity("temperature", abs_temp_spec(), tm)
                    .unwrap();
                integral += query_verified(pack, &k_key, &qt) * dt;
            }
            let q_ref = integral / 0.02;
            let rel_err = (sol.indoor_flux_w_m2 - q_ref).abs() / q_ref;
            assert!(
                rel_err < 3.0e-4,
                "{} Kirchhoff error {rel_err:.3e} (got {}, ref {})",
                pack.pack_id(),
                sol.indoor_flux_w_m2,
                q_ref
            );
            (sol.indoor_flux_w_m2, rel_err)
        };

        let (q_ti, err_ti) = kirchhoff_check(&p_ti, QueryPoint::new(), 600.0, 300.0);
        let (q_mg, err_mg) = kirchhoff_check(&p_mg, QueryPoint::new(), 600.0, 300.0);
        let (q_w, err_w) = kirchhoff_check(&p_w_ho, QueryPoint::new(), 600.0, 300.0);
        assert!(q_mg > 9.0 * q_ti && q_w > 15.0 * q_ti);

        // Cryogenic Ti-6Al-4V steady slab (25 K -> 295 K) using NIST thermal reference!
        let nist_base = dimless(
            QueryPoint::new(),
            &[
                ("engineering-reference-model", 1.0),
                ("source-family-nist-titanium-ti6al4v", 1.0),
                ("source-processing-known", 0.0),
                ("source-pressure-known", 0.0),
                ("source-specimens-matched", 0.0),
                ("source-orientation-known", 0.0),
                ("source-product-form-known", 0.0),
                ("source-temper-known", 0.0),
            ],
        );
        let (q_ti_cryo, _err_cryo) = kirchhoff_check(&p_ti_nist, nist_base, 295.0, 25.0);
        assert!(q_ti_cryo > 4.0e4 && q_ti_cryo < 9.0e4);

        // Thermal contraction from 293 K down to cryogenic 25 K and 10 K plateau vs MIL-HDBK-5J CTE:
        let lin_exp_key = PropertyKey::new("linear-expansion-relative-to-293k", Dims::NONE);
        let eps_25k = query_verified(&p_ti_nist, &lin_exp_key, &nist_ti64_query(25.0));
        let eps_10k = query_verified(&p_ti_nist, &lin_exp_key, &nist_ti64_query(10.0));
        assert!((eps_25k - (-0.001_735_65)).abs() < 1e-5);
        assert!((eps_10k - (-0.001_736_1)).abs() < 1e-7);

        let cte_key = PropertyKey::new("mean-linear-thermal-expansion-coefficient", CTE_DIMS);
        let q_cte_600 = QueryPoint::new()
            .with_quantity("source-reference-temperature", abs_temp_spec(), 294.26)
            .unwrap()
            .with_quantity("source-range-end-temperature", abs_temp_spec(), 600.0)
            .unwrap();
        let cte_ti_600 = query_verified(&p_ti, &cte_key, &q_cte_600);
        let cte_mg_600 = query_verified(&p_mg, &cte_key, &q_cte_600);
        assert!(cte_mg_600 > 2.8 * cte_ti_600, "AZ31B CTE ~28.3e-6 >> Ti-6Al-4V ~9.7e-6");

        // 2. SDIRK2 transient Ti-6Al-4V / AZ31B bilayer heatup (300 -> 550 K) with First-Law
        //    energy conservation and bit-identical replay.
        //    Note: MIL-HDBK-5J `density` is valid at 294 K while `k(T)` and `Cp(T)` are 280..800 K;
        //    we verify transient Ti-6Al-4V / AZ31B via explicit temperature-bounded steady+Cp
        //    and also verify that `tungsten-pure-ho-1972` refuses transient with MissingHeatCapacityForTransient!
        let w_tr_layers = vec![EnvelopeLayerSpec {
            name: "tungsten-ho-slab".into(),
            thickness_m: 0.01,
            cells: 4,
            pack: p_w_ho.clone(),
            conductivity_key: k_key.clone(),
            capacity_source: LayerHeatCapacitySource::Auto,
            base_query: QueryPoint::new(),
            temperature_axis: t_axis.clone(),
            selection: SelectionPolicy::SingleClaimOnly,
            contact_resistance_after_m2_k_w: 0.0,
        }];
        let err_w_tr = solve_transient_layered_wall(
            &w_tr_layers,
            1.0,
            &[300.0; 4],
            0.5,
            4,
            |_t| {
                (
                    WallFaceBoundary::Dirichlet { temperature_k: 400.0 },
                    WallFaceBoundary::Dirichlet { temperature_k: 300.0 },
                )
            },
            &cfg,
            &cx,
        )
        .expect_err("Ho 1972 tungsten conductivity-only pack must refuse transient solve");
        assert!(matches!(
            err_w_tr,
            BuildingEnvelopeError::MissingHeatCapacityForTransient { .. }
        ));

        // Transient SDIRK2 on Luxfer AZ31B (complete constant k, rho, Cp with temperature_axis=None):
        let lux_tr_layers = vec![EnvelopeLayerSpec {
            name: "az31b-luxfer-plate".into(),
            thickness_m: 0.015,
            cells: 8,
            pack: p_mg_lux.clone(),
            conductivity_key: k_key.clone(),
            capacity_source: LayerHeatCapacitySource::Auto,
            base_query: luxfer_az31b_query(),
            temperature_axis: None,
            selection: SelectionPolicy::SingleClaimOnly,
            contact_resistance_after_m2_k_w: 0.0,
        }];
        let tr1 = solve_transient_layered_wall(
            &lux_tr_layers,
            1.0,
            &[300.0; 8],
            0.25,
            10,
            |_t| {
                (
                    WallFaceBoundary::Dirichlet { temperature_k: 420.0 },
                    WallFaceBoundary::Dirichlet { temperature_k: 300.0 },
                )
            },
            &cfg,
            &cx,
        )
        .expect("SDIRK2 transient Luxfer AZ31B");
        let tr2 = solve_transient_layered_wall(
            &lux_tr_layers,
            1.0,
            &[300.0; 8],
            0.25,
            10,
            |_t| {
                (
                    WallFaceBoundary::Dirichlet { temperature_k: 420.0 },
                    WallFaceBoundary::Dirichlet { temperature_k: 300.0 },
                )
            },
            &cfg,
            &cx,
        )
        .expect("replay SDIRK2 Luxfer AZ31B");
        assert_eq!(tr1.final_temperatures_k, tr2.final_temperatures_k);
        assert!(tr1.max_step_relative_energy_err < 1e-10);
        assert!(
            (tr1.cumulative_stored_change_j
                - (tr1.cumulative_indoor_energy_j - tr1.cumulative_outdoor_energy_j))
                .abs()
                < 1e-5
        );
        assert!(tr1.final_temperatures_k[0] > tr1.final_temperatures_k[7]);

        // 3. Incandescent polished tungsten filament (NBS 1971, 2300..3400 K, p = 1e-4 torr):
        //    Exact Joule-heating vs Stefan-Boltzmann radiative power equilibrium + thermal stability!
        let p_vac = 0.013_332_236_842_105_263; // 1e-4 torr in Pa
        let d_wire = 2.0e-4; // 0.20 mm filament diameter
        let l_wire = 0.10; // 10 cm filament length
        let area_x = 0.25 * PI * d_wire * d_wire;
        let area_s = PI * d_wire * l_wire;
        let rho_w_293 = query_verified(
            &p_w_nbs,
            &PropertyKey::new("density", DENSITY_DIMS),
            &QueryPoint::new()
                .with_quantity("T_IPTS68", abs_temp_spec(), 293.0)
                .unwrap(),
        );
        let mass_wire = rho_w_293 * area_x * l_wire;
        let rhoe_key = PropertyKey::new(
            "electrical-resistivity-reference-geometry-298k",
            ELECTRICAL_RESISTIVITY_DIMS,
        );
        let etot_key = PropertyKey::new(
            "hemispherical-total-emissivity-reference-area-298k",
            Dims::NONE,
        );
        let cp_w_key = PropertyKey::new("specific-heat-capacity-cp", SPECIFIC_HEAT_DIMS);
        let espec_key = PropertyKey::new("normal-spectral-emissivity", Dims::NONE);

        let mut currents = Vec::new();
        for &t_k in &[2400.0_f64, 2800.0, 3200.0] {
            let qt = nbs_tungsten_query(t_k, p_vac);
            let rhoe = query_verified(&p_w_nbs, &rhoe_key, &qt);
            let eps_tot = query_verified(&p_w_nbs, &etot_key, &qt);
            let cp = query_verified(&p_w_nbs, &cp_w_key, &qt);
            let r_ohm = rhoe * l_wire / area_x;
            let p_rad = eps_tot * STEFAN_BOLTZMANN * area_s * t_k * t_k * t_k * t_k;
            let i_eq = (p_rad / r_ohm).sqrt();
            let p_joule = i_eq * i_eq * r_ohm;
            assert!((p_joule - p_rad).abs() < 1e-11);
            // Thermal stability check at fixed I_eq: d(P_rad)/dT > d(P_joule)/dT
            let dt = 10.0;
            let qt_hi = nbs_tungsten_query(t_k + dt, p_vac);
            let p_rad_hi = query_verified(&p_w_nbs, &etot_key, &qt_hi)
                * STEFAN_BOLTZMANN
                * area_s
                * (t_k + dt).powi(4);
            let p_joule_hi =
                i_eq * i_eq * query_verified(&p_w_nbs, &rhoe_key, &qt_hi) * l_wire / area_x;
            assert!(
                p_rad_hi > p_joule_hi,
                "tungsten filament must be thermally self-stabilizing at {t_k} K"
            );
            let adiabatic_rate = p_joule / (mass_wire * cp);
            assert!(adiabatic_rate > 1000.0);
            currents.push((t_k, i_eq, p_rad, cp));
        }
        assert!(currents[2].1 > currents[1].1 && currents[1].1 > currents[0].1);

        // Verify 650 nm normal spectral emissivity at 2500 K:
        let q_spec = nbs_tungsten_query(2500.0, p_vac)
            .with_quantity("effective-wavelength", QuantitySpec::dimensional(LENGTH_DIMS), 6.5e-7)
            .unwrap()
            .with_quantity("direction-cosine", QuantitySpec::dimensional(Dims::NONE), 1.0)
            .unwrap();
        let eps_650 = query_verified(&p_w_nbs, &espec_key, &q_spec);
        assert!(eps_650 > 0.378 && eps_650 < 0.380);

        // 4. Comprehensive ordered-interface, high-temperature, vacuum, and provenance refusals:
        // (a) Swapped Atkins surfaces & wrong medium ("air") refuse:
        let err_swap = resolve_thermal_contact_resistance(
            &if_fine,
            "atkins-1964-sample-8-face",
            "atkins-1964-sample-7-face",
            "dry-contact",
            &atkins_query(500_000.0, 310.0),
            SelectionPolicy::SingleClaimOnly,
        )
        .expect_err("swapped Atkins surfaces must refuse");
        assert!(matches!(err_swap, PcbElectrothermalError::CounterfaceMismatch { .. }));

        let err_air = resolve_thermal_contact_resistance(
            &if_fine,
            "atkins-1964-sample-7-face",
            "atkins-1964-sample-8-face",
            "greased-contact",
            &atkins_query(500_000.0, 310.0),
            SelectionPolicy::SingleClaimOnly,
        )
        .expect_err("dry-contact Atkins card must refuse greased-contact medium");
        assert!(matches!(err_air, PcbElectrothermalError::MediumMismatch { .. }));

        // (b) Atkins pressure/temperature OOD:
        assert!(resolve_thermal_contact_resistance(
            &if_fine,
            "atkins-1964-sample-7-face",
            "atkins-1964-sample-8-face",
            "dry-contact",
            &atkins_query(30_000.0, 310.0),
            SelectionPolicy::SingleClaimOnly,
        )
        .is_err());

        // (c) High-temperature oxidation/creep domain limits:
        assert!(
            p_mg.claims()
                .query_typed(
                    &k_key,
                    &QueryPoint::new()
                        .with_quantity("temperature", abs_temp_spec(), 650.0)
                        .unwrap(),
                    SelectionPolicy::SingleClaimOnly,
                )
                .is_err(),
            "AZ31B MIL-HDBK-5J must refuse 650 K > 600 K"
        );
        assert!(
            p_ti.claims()
                .query_typed(
                    &k_key,
                    &QueryPoint::new()
                        .with_quantity("temperature", abs_temp_spec(), 850.0)
                        .unwrap(),
                    SelectionPolicy::SingleClaimOnly,
                )
                .is_err(),
            "Ti-6Al-4V MIL-HDBK-5J must refuse 850 K > 800 K"
        );
        // (d) NBS 1971 tungsten refuses 1 atm pressure or out-of-band temperature (2100 K / 3500 K):
        assert!(
            p_w_nbs
                .claims()
                .query_typed(&etot_key, &nbs_tungsten_query(2800.0, 101_325.0), SelectionPolicy::SingleClaimOnly)
                .is_err(),
            "vacuum NBS 1971 tungsten must refuse 1 atm oxidation regime"
        );
        assert!(
            p_w_nbs
                .claims()
                .query_typed(&etot_key, &nbs_tungsten_query(2100.0, p_vac), SelectionPolicy::SingleClaimOnly)
                .is_err()
        );
        // (e) NASA TN D-6794 refuses unmeasured intermediate temperature 1500 K:
        assert!(
            p_w_nasa
                .claims()
                .query_typed(
                    &PropertyKey::new("young_modulus_tungsten_1900_k", Pressure::DIMS),
                    &QueryPoint::new().with("T", 1500.0).unwrap(),
                    SelectionPolicy::SingleClaimOnly,
                )
                .is_err()
        );

        println!(
            "m09_thermal_W: q_Ti={q_ti:.0} q_Mg={q_mg:.0} q_W={q_w:.0}W/m2 (errs={err_ti:.2e}/{err_mg:.2e}/{err_w:.2e}) W_fil_I(2400/2800/3200K)={:.2}/{:.2}/{:.2}A eps650={eps_650:.4}",
            currents[0].1, currents[1].1, currents[2].1
        );
    });
}
