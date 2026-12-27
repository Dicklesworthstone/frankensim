//! Full-stack A08 (`frankensim-7sga6.5.8`) E2E verification:
//! committed `data/matdb/seed-v1/` electronics decks:
//!   - `copper-annealed-iacs-conductor-hb100-tp3287` (NBS HB100 temperature-dependent copper rho_e(T))
//!   - `ofhc-copper-rrr100` (`ofhc-copper-cryogenic`, NIST RRR=100 copper k(T))
//!   - `solder-sac305-indium-2024` (Indalloy 256 SAC305 k, rho_e, solidus/liquidus)
//!   - `prima-solder-eg8020-thermtest-23c` (silver-filled cured epoxy TIM, k=1.905 W/(m K))
//!   - `loctite-aa-h4500-thermtest-23c` (cured acrylic adhesive, k=0.200 W/(m K))
//!   - `epoxy-828-unfilled-nist-srd81` (Shell 828 cured epoxy k(T), 296.89..328.15 K)
//!   - `g10cr-nist-cryogenic` (NIST G-10CR glass-epoxy directional k(T) & directional finite expansion)
//!   - `atkins-1964-ofhc-copper-lathe-0p20um-vacuum-interface` (ordered copper-copper thermal contact resistance)
//! -> `xtask matdb-pack` -> persistent FrankenSQLite `MaterialStore` (ingest -> seal -> close -> reopen -> discover -> load)
//! -> `fs_thermal::pcb_electrothermal` + `fs_matdb::pcb::PcbStackup::homogenize`.

#![deny(unsafe_code)]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_blake3::ContentHash;
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_matdb::{
    CopperCoverage, InterfaceSystemCard, MaterialCard, MaterialStateId, NormalizedInterfacePack,
    NormalizedMaterialCardPack, NormalizedPack, PcbConductivityDatum, PcbLayer, PcbPrincipalFrame,
    PcbScaleSeparation, PcbStackup, PropertyKey, Provenance, QueryPoint, SelectionPolicy,
};
use fs_matdb_store::{
    CatalogPack, DiscoveryDomain, DiscoveryRequest, DiscoveryStatus, DiscoveryTarget,
    MaterialStore,
};
use fs_material::graph::LawRegistry;
use fs_qty::{Dims, QuantitySpec};
use fs_thermal::building_envelope::{
    EnvelopeLayerSpec, LayerHeatCapacitySource, WallFaceBoundary,
    semantic_absolute_temperature_spec as abs_temp_spec, semantic_thermal_conductivity_key,
};

fn thermal_k_key() -> PropertyKey {
    semantic_thermal_conductivity_key("thermal-conductivity")
}

fn solidus_key() -> PropertyKey {
    PropertyKey::with_quantity("solidus-temperature", abs_temp_spec())
}
use fs_thermal::pcb_electrothermal::{
    ConductorSegmentSpec, ELECTRICAL_RESISTIVITY_DIMS, ElectrothermalSolveConfig,
    PcbElectrothermalError, evaluate_rebased_directional_expansion,
    resolve_thermal_contact_resistance, solve_pcb_electrothermal_assembly,
};

const CU_IACS: &str = "copper-annealed-iacs-conductor-hb100-tp3287";
const OFHC_CU_DIR: &str = "ofhc-copper-rrr100";
const OFHC_CU_ID: &str = "ofhc-copper-cryogenic";
const SAC305: &str = "solder-sac305-indium-2024";
const PRIMA_EG8020: &str = "prima-solder-eg8020-thermtest-23c";
const LOCTITE_H4500: &str = "loctite-aa-h4500-thermtest-23c";
const EPOXY_828: &str = "epoxy-828-unfilled-nist-srd81";
const G10CR: &str = "g10cr-nist-cryogenic";
const ATKINS_CU_IFACE: &str = "atkins-1964-ofhc-copper-lathe-0p20um-vacuum-interface";

const TIME_DIMS: Dims = Dims([0, 0, 1, 0, 0, 0]);
const LENGTH_DIMS: Dims = Dims([1, 0, 0, 0, 0, 0]);
const POWER_DIMS: Dims = Dims([2, 1, -3, 0, 0, 0]);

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
        f(&Cx::new(
            &gate,
            arena,
            key,
            Budget::INFINITE,
            ExecMode::Deterministic,
        ))
    })
}

fn scratch_dir(tag: &str) -> PathBuf {
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("system clock")
        .as_nanos();
    let seq = NEXT_TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "frankensim-a08-{tag}-{}-{nonce}-{seq}",
        std::process::id()
    ));
    std::fs::create_dir(&dir).expect("create fresh scratch dir");
    dir
}

fn compile_material_pack(scratch: &Path, dir_slug: &str, expected_pack_id: &str) -> NormalizedPack {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("workspace root");
    let out_path = scratch.join(format!("{expected_pack_id}.fsmatpk"));
    let output = Command::new(env!("CARGO_BIN_EXE_xtask"))
        .args(["matdb-pack", "--manifest"])
        .arg(root.join(format!("data/matdb/seed-v1/{dir_slug}/manifest.tsv")))
        .arg("--out")
        .arg(&out_path)
        .env("CARGO_WORKSPACE_DIR", root)
        .current_dir(root)
        .output()
        .expect("spawn xtask matdb-pack");
    assert!(
        output.status.success(),
        "xtask matdb-pack failed for {dir_slug}:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let bytes = std::fs::read(&out_path).expect("read compiled material pack");
    let decoded = NormalizedPack::from_bytes(&bytes).expect("decode pack");
    let pack = NormalizedPack::from_bytes_verified(decoded.content_hash(), &bytes)
        .expect("verify pack hash");
    assert_eq!(pack.to_bytes(), bytes);
    assert_eq!(pack.pack_id(), expected_pack_id);
    pack
}

fn compile_interface_pack(scratch: &Path, slug: &str) -> NormalizedInterfacePack {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("workspace root");
    let out_path = scratch.join(format!("{slug}.fsintpk"));
    let output = Command::new(env!("CARGO_BIN_EXE_xtask"))
        .args(["matdb-pack", "--manifest"])
        .arg(root.join(format!("data/matdb/seed-v1/{slug}/manifest.tsv")))
        .arg("--out")
        .arg(&out_path)
        .env("CARGO_WORKSPACE_DIR", root)
        .current_dir(root)
        .output()
        .expect("spawn xtask matdb-pack");
    assert!(
        output.status.success(),
        "xtask matdb-pack failed for {slug}:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let bytes = std::fs::read(&out_path).expect("read interface pack");
    let decoded = NormalizedInterfacePack::from_bytes(&bytes).expect("decode interface pack");
    let pack = NormalizedInterfacePack::from_bytes_verified(decoded.content_hash(), &bytes)
        .expect("verify interface pack hash");
    assert_eq!(pack.to_bytes(), bytes);
    assert_eq!(pack.pack_id(), slug);
    pack
}

fn build_reopened_a08_store(tag: &str) -> MaterialStore {
    let dir = scratch_dir(tag);
    let db_path = dir.join("a08-pcb.db");
    let db_str = db_path.to_string_lossy().into_owned();

    let expected: Vec<(&str, ContentHash)> = {
        let store = MaterialStore::open(&db_str).expect("open store");
        let mat_specs = [
            (CU_IACS, CU_IACS, "annealed-iacs-copper"),
            (OFHC_CU_DIR, OFHC_CU_ID, "ofhc-copper-rrr100"),
            (SAC305, SAC305, "sac305-preform"),
            (PRIMA_EG8020, PRIMA_EG8020, "cured-silver-epoxy"),
            (LOCTITE_H4500, LOCTITE_H4500, "cured-acrylic-adhesive"),
            (EPOXY_828, EPOXY_828, "shell-828-unfilled-epoxy"),
            (G10CR, G10CR, "g10cr-glass-epoxy-laminate"),
        ];
        let mut catalog = Vec::with_capacity(mat_specs.len() + 1);
        let mut hashes = Vec::with_capacity(mat_specs.len() + 1);

        for (dir_slug, pack_id, process) in mat_specs {
            let raw = compile_material_pack(&dir, dir_slug, pack_id);
            let card_pack = NormalizedMaterialCardPack::new(
                MaterialStateId {
                    chemistry: format!("source-pack:{pack_id}"),
                    phase: "solid".into(),
                    process: process.into(),
                    revision: 0,
                },
                raw,
            )
            .expect("wrap material card pack");
            hashes.push((pack_id, card_pack.content_hash()));
            catalog.push(CatalogPack::MaterialCard(card_pack));
        }

        let atkins = compile_interface_pack(&dir, ATKINS_CU_IFACE);
        hashes.push((ATKINS_CU_IFACE, atkins.content_hash()));
        catalog.push(CatalogPack::Interface(atkins));

        store.ingest_bundle(&catalog).expect("ingest A08 bundle");
        let _seal = store.seal_corpus().expect("seal corpus");
        hashes
    };

    let reopened = MaterialStore::open(&db_str).expect("reopen store");
    reopened.require_sealed().expect("store must remain sealed");
    for (pack_id, expected_hash) in expected {
        reopened
            .verify_index(pack_id)
            .unwrap_or_else(|e| panic!("verify_index({pack_id}): {e:?}"));
        let loaded = reopened
            .load_catalog_pack(pack_id)
            .unwrap_or_else(|e| panic!("load_catalog_pack({pack_id}): {e:?}"));
        assert_eq!(
            loaded.content_hash(),
            expected_hash,
            "hash mismatch on reopen for {pack_id}"
        );
    }
    reopened
}

fn load_pack(store: &MaterialStore, pack_id: &str) -> NormalizedPack {
    match store
        .load_catalog_pack(pack_id)
        .unwrap_or_else(|e| panic!("load {pack_id}: {e:?}"))
    {
        CatalogPack::MaterialCard(cp) => cp.claims_pack().clone(),
        CatalogPack::Properties(p) => p,
        other => panic!("expected material pack for {pack_id}, got {other:?}"),
    }
}

fn load_card(store: &MaterialStore, pack_id: &str) -> MaterialCard {
    match store
        .load_catalog_pack(pack_id)
        .unwrap_or_else(|e| panic!("load {pack_id}: {e:?}"))
    {
        CatalogPack::MaterialCard(cp) => cp.card().clone(),
        other => panic!("expected MaterialCard for {pack_id}, got {other:?}"),
    }
}

fn load_iface(store: &MaterialStore, pack_id: &str) -> InterfaceSystemCard {
    match store
        .load_catalog_pack(pack_id)
        .unwrap_or_else(|e| panic!("load {pack_id}: {e:?}"))
    {
        CatalogPack::Interface(ip) => ip.card().clone(),
        other => panic!("expected Interface for {pack_id}, got {other:?}"),
    }
}

fn with_dimless(mut p: QueryPoint, pairs: &[(&str, f64)]) -> QueryPoint {
    for &(name, value) in pairs {
        p = p
            .with_quantity(name, QuantitySpec::dimensional(Dims::NONE), value)
            .expect("dimless axis");
    }
    p
}

fn sac305_query() -> QueryPoint {
    with_dimless(
        QueryPoint::new(),
        &[
            ("engineering-reference-model", 1.0),
            ("source-specimens-matched", 0.0),
            ("source-test-temperature-known", 0.0),
            ("source-test-method-known", 0.0),
            ("source-alloy-sac305", 1.0),
        ],
    )
}

fn prima_eg8020_query() -> QueryPoint {
    with_dimless(
        QueryPoint::new(),
        &[
            ("source-grade-prima-solder-eg8020", 1.0),
            ("source-cured-material", 1.0),
            ("source-room-temperature-cure", 1.0),
            ("source-cure-temperature-known", 0.0),
            ("source-mix-ratio-known", 0.0),
            ("source-moisture-condition-known", 0.0),
            ("source-pressure-known", 0.0),
            ("source-tps-isotropic-reduction", 1.0),
            ("source-independent-thermal-measurements-known", 0.0),
            ("source-repeat-count", 5.0),
            ("source-test-duration-known", 0.0),
        ],
    )
    .with_quantity("cure-time", QuantitySpec::dimensional(TIME_DIMS), 86_400.0)
    .unwrap()
    .with_quantity("temperature", abs_temp_spec(), 296.15)
    .unwrap()
    .with_quantity(
        "source-sensor-radius",
        QuantitySpec::dimensional(LENGTH_DIMS),
        0.0032,
    )
    .unwrap()
    .with_quantity(
        "source-test-power",
        QuantitySpec::dimensional(POWER_DIMS),
        0.2,
    )
    .unwrap()
}

fn loctite_h4500_query() -> QueryPoint {
    with_dimless(
        QueryPoint::new(),
        &[
            ("source-grade-loctite-aa-h4500", 1.0),
            ("source-cured-material", 1.0),
            ("source-room-temperature-cure", 1.0),
            ("source-cure-temperature-known", 0.0),
            ("source-mix-ratio-known", 0.0),
            ("source-moisture-condition-known", 0.0),
            ("source-pressure-known", 0.0),
            ("source-tps-isotropic-reduction", 1.0),
            ("source-independent-thermal-measurements-known", 0.0),
            ("source-repeat-count", 5.0),
            ("source-test-duration-known", 1.0),
        ],
    )
    .with_quantity("cure-time", QuantitySpec::dimensional(TIME_DIMS), 86_400.0)
    .unwrap()
    .with_quantity("temperature", abs_temp_spec(), 296.15)
    .unwrap()
    .with_quantity(
        "source-sensor-radius",
        QuantitySpec::dimensional(LENGTH_DIMS),
        0.0032,
    )
    .unwrap()
    .with_quantity(
        "source-test-power",
        QuantitySpec::dimensional(POWER_DIMS),
        0.1,
    )
    .unwrap()
    .with_quantity(
        "source-test-duration",
        QuantitySpec::dimensional(TIME_DIMS),
        5.0,
    )
    .unwrap()
}

fn g10cr_k_query(direction: f64) -> QueryPoint {
    with_dimless(
        QueryPoint::new(),
        &[
            ("conductivity-direction", direction),
            ("source-pressure-known", 0.0),
        ],
    )
}

fn g10cr_expansion_query() -> QueryPoint {
    with_dimless(
        QueryPoint::new(),
        &[
            ("engineering-reference-model", 1.0),
            ("source-pressure-known", 0.0),
            ("source-specimens-matched", 0.0),
            ("source-cure-known", 0.0),
            ("source-fiber-volume-fraction-known", 0.0),
            ("source-resin-formulation-known", 0.0),
        ],
    )
}

#[test]
fn a08_store_reopen_coupled_pcb_conductor_solder_adhesive_contrast_and_expansion() {
    let store = build_reopened_a08_store("coupled-pcb");
    let registry = LawRegistry::new();

    // 1. SQL discovery on reopened store finds copper conductor & SAC305 solder.
    let cu_disc = store
        .discover(
            &DiscoveryRequest {
                target: DiscoveryTarget::Materials,
                properties: vec![PropertyKey::new(
                    "electrical_resistivity",
                    ELECTRICAL_RESISTIVITY_DIMS,
                )],
                models: vec![],
                domain: DiscoveryDomain::LocalState(
                    with_dimless(QueryPoint::new(), &[("source-pressure-known", 0.0)])
                        .with_quantity("temperature", abs_temp_spec(), 293.15)
                        .unwrap(),
                ),
                selection: SelectionPolicy::SingleClaimOnly,
            },
            &registry,
        )
        .expect("discover copper conductor");
    assert!(
        cu_disc
            .candidates
            .iter()
            .any(|c| c.pack.pack_id == CU_IACS && c.status == DiscoveryStatus::Complete)
    );

    let cu_pack = load_pack(&store, CU_IACS);
    let sac305_pack = load_pack(&store, SAC305);
    let eg8020_pack = load_pack(&store, PRIMA_EG8020);
    let h4500_pack = load_pack(&store, LOCTITE_H4500);
    let g10cr_pack = load_pack(&store, G10CR);

    // 2. Declared assembly:
    //    Series electrical path:
    //      - Copper trace: L = 120 mm, 1 oz (35 um) x 1.0 mm cross-section (A = 3.5e-8 m^2)
    //      - SAC305 solder joint: L = 3.0 mm, A = 1.0 mm^2 (1.0e-6 m^2), solidus ceiling 490.15 K
    //    Through-thickness thermal stackup (footprint A_th = 4.0 cm^2 = 4.0e-4 m^2, sink T = 288.0 K):
    //      - Layer 0: SAC305 solder pad (0.15 mm, k = 61 W/(m K))
    //      - Layer 1: Cured adhesive bondline (0.25 mm):
    //                 Case A: PRIMA-SOLDER EG8020 silver-filled epoxy (k = 1.905 W/(m K))
    //                 Case B: LOCTITE AA H4500 acrylic adhesive (k = 0.200 W/(m K), 9.5x lower k!)
    //      - Layer 2: G-10CR glass-epoxy board (1.60 mm):
    //                 Normal direction (k_normal(T) ~ 0.596 W/(m K)) vs Warp direction (k_warp(T) ~ 0.851 W/(m K))
    let segments = vec![
        ConductorSegmentSpec {
            name: "copper-trace-1oz".into(),
            length_m: 0.120,
            cross_section_area_m2: 3.5e-8,
            pack: cu_pack,
            resistivity_key: PropertyKey::new(
                "electrical_resistivity",
                ELECTRICAL_RESISTIVITY_DIMS,
            ),
            solidus_key: None,
            base_query: with_dimless(QueryPoint::new(), &[("source-pressure-known", 0.0)]),
            temperature_axis: Some((
                "temperature".into(),
                Some(abs_temp_spec()),
            )),
            selection: SelectionPolicy::SingleClaimOnly,
        },
        ConductorSegmentSpec {
            name: "sac305-solder-joint".into(),
            length_m: 0.003,
            cross_section_area_m2: 1.0e-6,
            pack: sac305_pack.clone(),
            resistivity_key: PropertyKey::new(
                "electrical-resistivity",
                ELECTRICAL_RESISTIVITY_DIMS,
            ),
            solidus_key: Some(solidus_key()),
            base_query: sac305_query(),
            temperature_axis: None,
            selection: SelectionPolicy::SingleClaimOnly,
        },
    ];

    let build_stackup = |adh_name: &str, adh_pack: NormalizedPack, adh_q: QueryPoint, g10_dir: f64| {
        vec![
            EnvelopeLayerSpec {
                name: "sac305-pad".into(),
                thickness_m: 1.5e-4,
                cells: 2,
                pack: sac305_pack.clone(),
                conductivity_key: thermal_k_key(),
                capacity_source: LayerHeatCapacitySource::Auto,
                base_query: sac305_query(),
                temperature_axis: None,
                selection: SelectionPolicy::SingleClaimOnly,
                contact_resistance_after_m2_k_w: 0.0,
            },
            EnvelopeLayerSpec {
                name: adh_name.into(),
                thickness_m: 2.5e-4,
                cells: 4,
                pack: adh_pack,
                conductivity_key: thermal_k_key(),
                capacity_source: LayerHeatCapacitySource::Auto,
                base_query: adh_q,
                temperature_axis: None,
                selection: SelectionPolicy::SingleClaimOnly,
                contact_resistance_after_m2_k_w: 0.0,
            },
            EnvelopeLayerSpec {
                name: "g10cr-laminate".into(),
                thickness_m: 1.6e-3,
                cells: 8,
                pack: g10cr_pack.clone(),
                conductivity_key: thermal_k_key(),
                capacity_source: LayerHeatCapacitySource::Auto,
                base_query: g10cr_k_query(g10_dir),
                temperature_axis: Some(("temperature".into(), Some(abs_temp_spec()))),
                selection: SelectionPolicy::SingleClaimOnly,
                contact_resistance_after_m2_k_w: 0.0,
            },
        ]
    };

    let current_a = 3.5;
    let a_th = 4.0e-4;
    let cold_bc = WallFaceBoundary::Convective {
        h_w_m2_k: 1200.0,
        ambient_temp_k: 288.0,
    };

    let sol_eg8020_normal = with_cx(801, |cx| {
        solve_pcb_electrothermal_assembly(
            &segments,
            current_a,
            &build_stackup("eg8020-tim", eg8020_pack.clone(), prima_eg8020_query(), 1.0),
            a_th,
            cold_bc,
            290.0,
            ElectrothermalSolveConfig::default(),
            cx,
        )
        .expect("EG8020 + G10CR normal")
    });
    let sol_eg8020_normal_replay = with_cx(801, |cx| {
        solve_pcb_electrothermal_assembly(
            &segments,
            current_a,
            &build_stackup("eg8020-tim", eg8020_pack.clone(), prima_eg8020_query(), 1.0),
            a_th,
            cold_bc,
            290.0,
            ElectrothermalSolveConfig::default(),
            cx,
        )
        .expect("EG8020 replay")
    });
    assert_eq!(
        sol_eg8020_normal.solution_identity,
        sol_eg8020_normal_replay.solution_identity
    );

    let sol_h4500_normal = with_cx(802, |cx| {
        solve_pcb_electrothermal_assembly(
            &segments,
            current_a,
            &build_stackup("h4500-adh", h4500_pack, loctite_h4500_query(), 1.0),
            a_th,
            cold_bc,
            290.0,
            ElectrothermalSolveConfig::default(),
            cx,
        )
        .expect("H4500 + G10CR normal")
    });

    let sol_eg8020_warp = with_cx(803, |cx| {
        solve_pcb_electrothermal_assembly(
            &segments,
            current_a,
            &build_stackup("eg8020-tim", eg8020_pack, prima_eg8020_query(), 2.0),
            a_th,
            cold_bc,
            290.0,
            ElectrothermalSolveConfig::default(),
            cx,
        )
        .expect("EG8020 + G10CR warp")
    });

    for (label, sol) in [
        ("EG8020+G10CR(normal)", &sol_eg8020_normal),
        ("H4500+G10CR(normal) ", &sol_h4500_normal),
        ("EG8020+G10CR(warp)  ", &sol_eg8020_warp),
    ] {
        println!(
            "{label}: T_trace={:.4} K (dT_stack={:.4} K) R_tot={:.6} Ohm P_J={:.5} W Q_sink={:.5} W bal_err={:.2e} iters={} solder_margin={:.2} K",
            sol.trace_temperature_k,
            sol.stackup_delta_t_k,
            sol.total_electrical_resistance_ohm,
            sol.total_joule_power_w,
            sol.sink_heat_rejection_w,
            sol.relative_electrothermal_balance_err,
            sol.coupled_iterations,
            sol.segments[1].solidus_margin_k.unwrap().1,
        );
        assert!(sol.relative_electrothermal_balance_err < 1.0e-12);
        let q_ref = sol.thermal.indoor_flux_w_m2.abs().max(1.0);
        assert!(sol.thermal.max_interface_flux_defect_w_m2 / q_ref < 1.0e-11);
        assert!(sol.trace_temperature_k > 288.0 && sol.trace_temperature_k < 300.0);
    }

    // Physical contrasts:
    // (a) Replacing silver-filled EG8020 (1.905 W/mK) with acrylic H4500 (0.200 W/mK) raises
    //     both T_trace and copper resistance R(T) -> higher coupled Joule power!
    assert!(sol_h4500_normal.trace_temperature_k > sol_eg8020_normal.trace_temperature_k + 1.5);
    assert!(
        sol_h4500_normal.total_electrical_resistance_ohm
            > sol_eg8020_normal.total_electrical_resistance_ohm
    );
    assert!(sol_h4500_normal.total_joule_power_w > sol_eg8020_normal.total_joule_power_w);
    // (b) Directional G-10CR contrast: warp conductivity (0.851 W/mK) runs cooler than normal (0.596 W/mK)!
    assert!(sol_eg8020_warp.trace_temperature_k < sol_eg8020_normal.trace_temperature_k - 1.0);

    // 3. Directional finite thermal expansion at solved H4500 board temperature vs 288 K sink:
    let t_hot = sol_h4500_normal.trace_temperature_k;
    let exp_normal = evaluate_rebased_directional_expansion(
        &g10cr_pack,
        "linear-expansion-normal-relative-to-293k",
        &g10cr_expansion_query(),
        ("temperature", Some(abs_temp_spec())),
        288.0,
        t_hot,
        SelectionPolicy::SingleClaimOnly,
    )
    .expect("G10CR normal expansion");
    let exp_warp = evaluate_rebased_directional_expansion(
        &g10cr_pack,
        "linear-expansion-warp-relative-to-293k",
        &g10cr_expansion_query(),
        ("temperature", Some(abs_temp_spec())),
        288.0,
        t_hot,
        SelectionPolicy::SingleClaimOnly,
    )
    .expect("G10CR warp expansion");
    println!(
        "G10CR expansion 288.0 -> {t_hot:.3} K: normal={:.3e} (CTE={:.2} ppm/K) vs warp={:.3e} (CTE={:.2} ppm/K), ratio={:.2}x",
        exp_normal.rebased_strain,
        exp_normal.secant_cte_per_k * 1.0e6,
        exp_warp.rebased_strain,
        exp_warp.secant_cte_per_k * 1.0e6,
        exp_normal.rebased_strain / exp_warp.rebased_strain,
    );
    assert!(
        exp_normal.rebased_strain > 3.0 * exp_warp.rebased_strain,
        "through-thickness normal expansion must exceed fiber-restrained warp expansion by >3x"
    );
}

#[test]
fn a08_ordered_copper_contact_interface_epoxy828_and_pcb_stackup_homogenization() {
    let store = build_reopened_a08_store("iface-and-homog");

    // 1. Ordered Atkins 1964 OFHC copper thermal contact resistance at 320 K (100 kPa vs 5 MPa)
    //    coupled into Copper IACS + SAC305 + Shell 828 unfilled epoxy (valid 296.89..328.15 K)!
    let atkins_card = load_iface(&store, ATKINS_CU_IFACE);
    let rc_low_p = resolve_thermal_contact_resistance(
        &atkins_card,
        "atkins-1964-sample-25-face",
        "atkins-1964-sample-26-face",
        "dry-contact",
        &QueryPoint::new()
            .with("normal_pressure", 1.0e5)
            .unwrap()
            .with("T", 320.0)
            .unwrap(),
        SelectionPolicy::SingleClaimOnly,
    )
    .expect("Atkins at 100 kPa");
    let rc_high_p = resolve_thermal_contact_resistance(
        &atkins_card,
        "atkins-1964-sample-25-face",
        "atkins-1964-sample-26-face",
        "dry-contact",
        &QueryPoint::new()
            .with("normal_pressure", 5.0e6)
            .unwrap()
            .with("T", 320.0)
            .unwrap(),
        SelectionPolicy::SingleClaimOnly,
    )
    .expect("Atkins at 5 MPa");
    assert!(
        rc_low_p.resistance_m2_k_w > 1.7 * rc_high_p.resistance_m2_k_w,
        "higher clamping pressure must reduce contact resistance significantly"
    );

    let cu_pack = load_pack(&store, CU_IACS);
    let sac305_pack = load_pack(&store, SAC305);
    let epoxy_pack = load_pack(&store, EPOXY_828);
    let segs = vec![ConductorSegmentSpec {
        name: "cu-busbar".into(),
        length_m: 0.08,
        cross_section_area_m2: 3.5e-8,
        pack: cu_pack,
        resistivity_key: PropertyKey::new("electrical_resistivity", ELECTRICAL_RESISTIVITY_DIMS),
        solidus_key: None,
        base_query: with_dimless(QueryPoint::new(), &[("source-pressure-known", 0.0)]),
        temperature_axis: Some(("temperature".into(), Some(abs_temp_spec()))),
        selection: SelectionPolicy::SingleClaimOnly,
    }];
    let solve_with_rc = |r_c: f64| {
        let layers = vec![
            EnvelopeLayerSpec {
                name: "sac305-pad".into(),
                thickness_m: 2.0e-4,
                cells: 2,
                pack: sac305_pack.clone(),
                conductivity_key: thermal_k_key(),
                capacity_source: LayerHeatCapacitySource::Auto,
                base_query: sac305_query(),
                temperature_axis: None,
                selection: SelectionPolicy::SingleClaimOnly,
                contact_resistance_after_m2_k_w: r_c,
            },
            EnvelopeLayerSpec {
                name: "epoxy-828-dielectric".into(),
                thickness_m: 5.0e-4,
                cells: 6,
                pack: epoxy_pack.clone(),
                conductivity_key: thermal_k_key(),
                capacity_source: LayerHeatCapacitySource::Auto,
                base_query: QueryPoint::new(),
                temperature_axis: Some(("temperature".into(), Some(abs_temp_spec()))),
                selection: SelectionPolicy::SingleClaimOnly,
                contact_resistance_after_m2_k_w: 0.0,
            },
        ];
        with_cx(804, |cx| {
            solve_pcb_electrothermal_assembly(
                &segs,
                2.5,
                &layers,
                2.0e-4,
                WallFaceBoundary::Dirichlet { temperature_k: 318.0 },
                320.0,
                ElectrothermalSolveConfig::default(),
                cx,
            )
            .expect("epoxy828 + atkins solve")
        })
    };
    let sol_low_p = solve_with_rc(rc_low_p.resistance_m2_k_w);
    let sol_high_p = solve_with_rc(rc_high_p.resistance_m2_k_w);
    println!(
        "Atkins+Epoxy828 @318K sink: 100kPa (Rc={:.3e}) T_trace={:.4} K vs 5MPa (Rc={:.3e}) T_trace={:.4} K",
        rc_low_p.resistance_m2_k_w,
        sol_low_p.trace_temperature_k,
        rc_high_p.resistance_m2_k_w,
        sol_high_p.trace_temperature_k,
    );
    assert!(sol_low_p.trace_temperature_k > sol_high_p.trace_temperature_k);
    assert!(sol_low_p.relative_electrothermal_balance_err < 1.0e-12);
    assert!(sol_high_p.relative_electrothermal_balance_err < 1.0e-12);

    // 2. Sourced 4-layer PCB laminate homogenization via fs_matdb::pcb::PcbStackup
    //    using reopened `ofhc-copper-cryogenic` (k=396.91 W/mK) + `g10cr-nist-cryogenic`
    //    (k_normal=0.5958 W/mK) at 293.0 K!
    let ofhc_card = load_card(&store, OFHC_CU_ID);
    let g10_card = load_card(&store, G10CR);
    let q_cu_293 = with_dimless(QueryPoint::new(), &[("source-pressure-known", 0.0)])
        .with_quantity("temperature", abs_temp_spec(), 293.0)
        .unwrap();
    let q_g10_293 = g10cr_k_query(1.0)
        .with_quantity("temperature", abs_temp_spec(), 293.0)
        .unwrap();
    let cu_datum = PcbConductivityDatum::from_card_typed(
        &ofhc_card,
        &thermal_k_key(),
        &q_cu_293,
        SelectionPolicy::SingleClaimOnly,
    )
    .expect("OFHC copper datum");
    let g10_datum = PcbConductivityDatum::from_card_typed(
        &g10_card,
        &thermal_k_key(),
        &q_g10_293,
        SelectionPolicy::SingleClaimOnly,
    )
    .expect("G10CR normal datum");
    let cov_prov = Provenance {
        source: "A08 4-layer test board Gerber copper coverage".into(),
        license: "CC0-1.0".into(),
        artifact: None,
    };
    let cov = |id: &str, nom: f64, lo: f64, hi: f64| {
        CopperCoverage::new(id, nom, lo, hi, cov_prov.clone()).unwrap()
    };
    let stackup = PcbStackup::new(
        "a08-4layer-ofhc-g10cr-293k",
        vec![
            PcbLayer::new("top-cu-1oz", 3.5e-5, cu_datum.clone(), g10_datum.clone(), cov("top-cu-cov", 0.35, 0.30, 0.40)).unwrap(),
            PcbLayer::new("prepreg-1", 2.0e-4, cu_datum.clone(), g10_datum.clone(), cov("prepreg-1-cov", 0.0, 0.0, 0.0)).unwrap(),
            PcbLayer::new("gnd-plane-half-oz", 1.75e-5, cu_datum.clone(), g10_datum.clone(), cov("gnd-plane-cov", 0.85, 0.80, 0.90)).unwrap(),
            PcbLayer::new("core", 1.0e-3, cu_datum.clone(), g10_datum.clone(), cov("core-cov", 0.0, 0.0, 0.0)).unwrap(),
            PcbLayer::new("pwr-plane-half-oz", 1.75e-5, cu_datum.clone(), g10_datum.clone(), cov("pwr-plane-cov", 0.85, 0.80, 0.90)).unwrap(),
            PcbLayer::new("prepreg-2", 2.0e-4, cu_datum.clone(), g10_datum.clone(), cov("prepreg-2-cov", 0.0, 0.0, 0.0)).unwrap(),
            PcbLayer::new("bot-cu-1oz", 3.5e-5, cu_datum, g10_datum, cov("bot-cu-cov", 0.35, 0.30, 0.40)).unwrap(),
        ],
        PcbPrincipalFrame::new([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]).unwrap(),
        PcbScaleSeparation::new(0.0005, 1.0).unwrap(),
    )
    .expect("build PcbStackup");
    let homog = stackup.homogenize().expect("homogenize 4-layer PCB");
    let k_cons = homog.conservative_tensor_w_mk();
    let k_up = homog.upper_tensor_w_mk();
    println!(
        "4-layer OFHC/G10CR PCB @293K: k_in_plane=[{:.2}, {:.2}] W/(m K) vs k_through=[{:.4}, {:.4}] W/(m K)",
        k_cons[0][0], k_up[0][0], k_cons[2][2], k_up[2][2]
    );
    assert!(k_cons[0][0] > 10.0 * k_up[2][2]);
    assert!(k_cons[2][2] > 0.55 && k_up[2][2] < 0.70);
}

#[test]
fn a08_refusals_overheating_ood_swapped_interface_and_incompatible_construction() {
    let store = build_reopened_a08_store("refusals");
    let cu_pack = load_pack(&store, CU_IACS);
    let sac305_pack = load_pack(&store, SAC305);
    let eg8020_pack = load_pack(&store, PRIMA_EG8020);
    let g10cr_pack = load_pack(&store, G10CR);
    let atkins_card = load_iface(&store, ATKINS_CU_IFACE);

    // 1. Over-current pushing G-10CR past its 300 K validity upper bound MUST refuse cleanly.
    let segs = vec![ConductorSegmentSpec {
        name: "cu-overdriven".into(),
        length_m: 0.120,
        cross_section_area_m2: 3.5e-8,
        pack: cu_pack,
        resistivity_key: PropertyKey::new("electrical_resistivity", ELECTRICAL_RESISTIVITY_DIMS),
        solidus_key: None,
        base_query: with_dimless(QueryPoint::new(), &[("source-pressure-known", 0.0)]),
        temperature_axis: Some(("temperature".into(), Some(abs_temp_spec()))),
        selection: SelectionPolicy::SingleClaimOnly,
    }];
    let layers = vec![EnvelopeLayerSpec {
        name: "g10cr-normal".into(),
        thickness_m: 1.6e-3,
        cells: 6,
        pack: g10cr_pack.clone(),
        conductivity_key: thermal_k_key(),
        capacity_source: LayerHeatCapacitySource::Auto,
        base_query: g10cr_k_query(1.0),
        temperature_axis: Some(("temperature".into(), Some(abs_temp_spec()))),
        selection: SelectionPolicy::SingleClaimOnly,
        contact_resistance_after_m2_k_w: 0.0,
    }];
    let overdriven = with_cx(805, |cx| {
        solve_pcb_electrothermal_assembly(
            &segs,
            8.0, // drives trace well past 300 K upper domain of G-10CR!
            &layers,
            4.0e-4,
            WallFaceBoundary::Dirichlet { temperature_k: 295.0 },
            295.0,
            ElectrothermalSolveConfig::default(),
            cx,
        )
    });
    assert!(
        matches!(overdriven, Err(PcbElectrothermalError::Thermal(_))),
        "exceeding G-10CR 300 K domain must refuse, got {overdriven:?}"
    );

    // 2. Swapped surface_a <-> surface_b on Atkins copper interface MUST refuse.
    assert!(matches!(
        resolve_thermal_contact_resistance(
            &atkins_card,
            "atkins-1964-sample-26-face",
            "atkins-1964-sample-25-face",
            "dry-contact",
            &QueryPoint::new()
                .with("normal_pressure", 5.0e5)
                .unwrap()
                .with("T", 320.0)
                .unwrap(),
            SelectionPolicy::SingleClaimOnly,
        ),
        Err(PcbElectrothermalError::CounterfaceMismatch {
            role: "surface_a",
            ..
        })
    ));

    // 3. Out-of-domain pressure (10 kPa < 65 kPa) and out-of-domain temperature (293 K < 317.25 K) on Atkins MUST refuse.
    assert!(resolve_thermal_contact_resistance(
        &atkins_card,
        "atkins-1964-sample-25-face",
        "atkins-1964-sample-26-face",
        "dry-contact",
        &QueryPoint::new()
            .with("normal_pressure", 1.0e4)
            .unwrap()
            .with("T", 320.0)
            .unwrap(),
        SelectionPolicy::SingleClaimOnly,
    )
    .is_err());
    assert!(resolve_thermal_contact_resistance(
        &atkins_card,
        "atkins-1964-sample-25-face",
        "atkins-1964-sample-26-face",
        "dry-contact",
        &QueryPoint::new()
            .with("normal_pressure", 5.0e5)
            .unwrap()
            .with("T", 293.0)
            .unwrap(),
        SelectionPolicy::SingleClaimOnly,
    )
    .is_err());

    // 4. Unsupported G-10CR direction (fill / direction = 3), wrong SAC305 alloy flag, and wrong adhesive temperature (320 K vs 296.15 K) MUST refuse.
    let bad_dir_layers = vec![EnvelopeLayerSpec {
        name: "g10cr-fill-unsupported".into(),
        thickness_m: 1.6e-3,
        cells: 4,
        pack: g10cr_pack,
        conductivity_key: thermal_k_key(),
        capacity_source: LayerHeatCapacitySource::Auto,
        base_query: g10cr_k_query(3.0),
        temperature_axis: Some(("temperature".into(), Some(abs_temp_spec()))),
        selection: SelectionPolicy::SingleClaimOnly,
        contact_resistance_after_m2_k_w: 0.0,
    }];
    assert!(with_cx(806, |cx| {
        solve_pcb_electrothermal_assembly(
            &segs,
            1.0,
            &bad_dir_layers,
            4.0e-4,
            WallFaceBoundary::Dirichlet { temperature_k: 290.0 },
            290.0,
            ElectrothermalSolveConfig::default(),
            cx,
        )
    })
    .is_err());

    let bad_solder_seg = vec![ConductorSegmentSpec {
        name: "wrong-alloy".into(),
        length_m: 0.003,
        cross_section_area_m2: 1.0e-6,
        pack: sac305_pack,
        resistivity_key: PropertyKey::new("electrical-resistivity", ELECTRICAL_RESISTIVITY_DIMS),
        solidus_key: Some(solidus_key()),
        base_query: with_dimless(
            QueryPoint::new(),
            &[
                ("engineering-reference-model", 1.0),
                ("source-specimens-matched", 0.0),
                ("source-test-temperature-known", 0.0),
                ("source-test-method-known", 0.0),
                ("source-alloy-sac305", 0.0), // wrong alloy!
            ],
        ),
        temperature_axis: None,
        selection: SelectionPolicy::SingleClaimOnly,
    }];
    assert!(with_cx(807, |cx| {
        solve_pcb_electrothermal_assembly(
            &bad_solder_seg,
            1.0,
            &layers,
            4.0e-4,
            WallFaceBoundary::Dirichlet { temperature_k: 290.0 },
            290.0,
            ElectrothermalSolveConfig::default(),
            cx,
        )
    })
    .is_err());

    // Adhesive at wrong temperature (320 K instead of 296.15 K) MUST refuse.
    let bad_adh_q = prima_eg8020_query()
        .with_quantity("temperature", abs_temp_spec(), 320.0)
        .unwrap();
    let bad_adh_layers = vec![EnvelopeLayerSpec {
        name: "eg8020-wrong-temp".into(),
        thickness_m: 2.5e-4,
        cells: 4,
        pack: eg8020_pack,
        conductivity_key: thermal_k_key(),
        capacity_source: LayerHeatCapacitySource::Auto,
        base_query: bad_adh_q,
        temperature_axis: None,
        selection: SelectionPolicy::SingleClaimOnly,
        contact_resistance_after_m2_k_w: 0.0,
    }];
    assert!(with_cx(808, |cx| {
        solve_pcb_electrothermal_assembly(
            &segs,
            1.0,
            &bad_adh_layers,
            4.0e-4,
            WallFaceBoundary::Dirichlet { temperature_k: 290.0 },
            290.0,
            ElectrothermalSolveConfig::default(),
            cx,
        )
    })
    .is_err());
}
