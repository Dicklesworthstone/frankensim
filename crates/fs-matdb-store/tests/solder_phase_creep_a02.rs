//! Full-stack A02 (`frankensim-7sga6.5.2`) E2E verification executed against
//! committed `data/matdb/seed-v1/` SAC305 & Sn63Pb37 solder decks:
//!   - `solder-sac305-indium-2024`
//!   - `solder-sac305-kester-2023`
//!   - `solder-sac305-fros-dsc-2022`
//!   - `solder-sac305-shear-creep-hsu2013`
//!   - `solder-sac305-tensile-creep-hsu2013`
//!   - `solder-sn63pb37-indium-ribbon-reference`
//!   - `solder-sn63pb37-coining-bulk`
//!   - `solder-sn63pb37-array-2023`
//!   - `solder-sn63pb37-fros-dsc-2022`
//!   - `solder-sn63pb37-shear-creep-mei1996`
//!   - `copper-annealed-iacs-conductor-hb100-tp3287` (pure-element mixing refusal control)
//! -> `target/debug/xtask matdb-pack`
//! -> persistent FrankenSQLite `MaterialStore` (ingest -> seal -> close -> reopen -> discover -> load)
//! -> `fs_thermal::solder_phase_creep` + `fs_thermal::enthalpy::DepositionSimulation`.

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
use fs_qty::{Dims, QuantitySpec};
use fs_thermal::building_envelope::semantic_absolute_temperature_spec as abs_temp_spec;
use fs_thermal::enthalpy::{
    Boundary, CellGeometry, CellId, DepositedCell, DepositionBudget, DepositionSimulation, Event,
    MaterialId, StepConfig, TimedEvent,
};
use fs_thermal::solder_phase_creep::{
    CaloricCapacityProvenance, CaloricReferenceSpec, DscPhasePath, FORCE_DIMS, MASS_DIMS,
    SPECIFIC_ENERGY_DIMS, STRAIN_RATE_DIMS, STRESS_DIMS, SolderCreepMode, SolderCreepStageSpec,
    SolderPhaseCreepError, SolderPhaseThermalLaw, SourcedSolderPhaseBinding, TEMP_RATE_DIMS,
    fit_norton_arrhenius_diagnostic, integrate_measured_solder_creep_history,
    refuse_pure_element_solder_mixing,
};

const SAC305_INDIUM: &str = "solder-sac305-indium-2024";
const SAC305_KESTER: &str = "solder-sac305-kester-2023";
const SAC305_FROS: &str = "solder-sac305-fros-dsc-2022";
const SAC305_SHEAR: &str = "solder-sac305-shear-creep-hsu2013";
const SAC305_TENSILE: &str = "solder-sac305-tensile-creep-hsu2013";
const SN63_INDIUM: &str = "solder-sn63pb37-indium-ribbon-reference";
const SN63_FROS: &str = "solder-sn63pb37-fros-dsc-2022";
const SN63_ARRAY: &str = "solder-sn63pb37-array-2023";
const SN63_COINING: &str = "solder-sn63pb37-coining-bulk";
const SN63_SHEAR: &str = "solder-sn63pb37-shear-creep-mei1996";
const CU_PURE_CONTROL: &str = "copper-annealed-iacs-conductor-hb100-tp3287";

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
        .expect("clock")
        .as_nanos();
    let seq = NEXT_TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "frankensim-a02-solder-{tag}-{}-{nonce}-{seq}",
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

fn build_reopened_a02_store(tag: &str) -> MaterialStore {
    let dir = scratch_dir(tag);
    let db = dir.join("a02-solder.db");
    let db_str = db.to_string_lossy().into_owned();
    let slugs = [
        SAC305_INDIUM,
        SAC305_KESTER,
        SAC305_FROS,
        SAC305_SHEAR,
        SAC305_TENSILE,
        SN63_INDIUM,
        SN63_FROS,
        SN63_ARRAY,
        SN63_COINING,
        SN63_SHEAR,
        CU_PURE_CONTROL,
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
                    process: "a02-solder-source".into(),
                    revision: 0,
                },
                raw,
            )
            .expect("wrap card");
            hashes.push((slug, card.content_hash()));
            catalog.push(CatalogPack::MaterialCard(card));
        }
        store.ingest_bundle(&catalog).expect("ingest A02 bundle");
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
    match store.load_catalog_pack(pack_id).expect("load pack") {
        CatalogPack::MaterialCard(cp) => cp.claims_pack().clone(),
        CatalogPack::Properties(p) => p,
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

fn ref_query(alloy_flag: &str) -> QueryPoint {
    dimless(
        QueryPoint::new(),
        &[
            ("engineering-reference-model", 1.0),
            ("source-specimens-matched", 0.0),
            ("source-test-temperature-known", 0.0),
            ("source-test-method-known", 0.0),
            (alloy_flag, 1.0),
        ],
    )
}

fn dsc_query(alloy_flag: &str, mass_kg: f64, ramp_k_s: f64) -> QueryPoint {
    dimless(
        QueryPoint::new(),
        &[
            ("source-dsc-131", 1.0),
            ("source-nitrogen-atmosphere", 1.0),
            (alloy_flag, 1.0),
            ("source-aging-history-known", 0.0),
            ("source-pressure-known", 0.0),
        ],
    )
    .with_quantity("source-maximum-program-temperature", abs_temp_spec(), 523.15)
    .unwrap()
    .with_quantity(
        "source-specimen-mass",
        QuantitySpec::dimensional(MASS_DIMS),
        mass_kg,
    )
    .unwrap()
    .with_quantity(
        "temperature-ramp-rate",
        QuantitySpec::dimensional(TEMP_RATE_DIMS),
        ramp_k_s,
    )
    .unwrap()
}

fn hsu_creep_query(
    mode: SolderCreepMode,
    specimen: usize,
    temp_k: f64,
    stress_mpa: f64,
    load_n: f64,
) -> QueryPoint {
    dimless(
        QueryPoint::new(),
        &[
            (mode.hsu2013_cohort_flag(), 1.0),
            ("source-specimen-number", specimen as f64),
            ("secondary-creep-stage", 1.0),
            ("source-table-coordinates", 1.0),
            ("source-aging-history-known", 0.0),
            ("source-cooling-history-known", 0.0),
            ("source-pressure-known", 0.0),
        ],
    )
    .with_quantity("temperature", abs_temp_spec(), temp_k)
    .unwrap()
    .with_quantity(
        mode.stress_axis_name(),
        QuantitySpec::dimensional(STRESS_DIMS),
        stress_mpa * 1.0e6,
    )
    .unwrap()
    .with_quantity("applied-load", QuantitySpec::dimensional(FORCE_DIMS), load_n)
    .unwrap()
}

#[test]
fn a02_store_reopen_sac305_and_sn63pb37_phase_transitions_and_heating_vs_cooling_hysteresis() {
    let store = build_reopened_a02_store("phase-transitions");
    let registry = LawRegistry::new();

    // 1. Discover SAC305 heating latent heat directly through FrankenSQLite SQL store!
    let sac_disc = store
        .discover(
            &DiscoveryRequest {
                target: DiscoveryTarget::Materials,
                properties: vec![PropertyKey::new("latent-heat-fusion", SPECIFIC_ENERGY_DIMS)],
                models: vec![],
                domain: DiscoveryDomain::LocalState(dsc_query("source-alloy-sac305", 14.0e-6, 0.05)),
                selection: SelectionPolicy::SingleClaimOnly,
            },
            &registry,
        )
        .expect("discover SAC305 DSC latent heat");
    assert!(
        sac_disc
            .candidates
            .iter()
            .any(|c| c.pack.pack_id == SAC305_FROS && c.status == DiscoveryStatus::Complete)
    );

    let sac_indium = load_pack(&store, SAC305_INDIUM);
    let sac_kester = load_pack(&store, SAC305_KESTER);
    let sac_fros = load_pack(&store, SAC305_FROS);
    let sn63_indium = load_pack(&store, SN63_INDIUM);
    let sn63_fros = load_pack(&store, SN63_FROS);

    // Endpoint strain only. The two suppliers give different intervals.
    let cte = PropertyKey::new(
        "mean-linear-thermal-expansion-coefficient",
        Dims([0, 0, 0, -1, 0, 0]),
    );
    for (id, flag, start, end, strain) in [
        (
            SAC305_KESTER,
            "source-alloy-sac305",
            293.15,
            373.15,
            0.001752,
        ),
        (
            SN63_ARRAY,
            "source-alloy-sn63pb37",
            298.15,
            423.15,
            0.0029375,
        ),
    ] {
        let pack = load_pack(&store, id);
        let point = |last| {
            dimless(
                QueryPoint::new(),
                &[
                    ("engineering-reference-model", 1.0),
                    ("source-specimens-matched", 0.0),
                    ("source-test-method-known", 0.0),
                    (flag, 1.0),
                ],
            )
            .with_quantity("source-reference-temperature", abs_temp_spec(), start)
            .unwrap()
            .with_quantity("source-range-end-temperature", abs_temp_spec(), last)
            .unwrap()
        };
        let read = |last| {
            pack.claims()
                .query_typed(&cte, &point(last), SelectionPolicy::SingleClaimOnly)
        };
        let answer = read(end).expect("mean CTE");
        pack.claims().verify_receipt(&answer.receipt).unwrap();
        assert!((answer.evidence.value.value * (end - start) - strain).abs() < 1e-15);
        assert!(read(end - 1.0).is_err());
    }

    // 2. Build heating AND cooling SolderPhaseThermalLaws for SAC305 (mushy 490.15..493.15 K)
    // and Sn63Pb37 (sharp eutectic 456.15 K) at the 14 mg Fros DSC knot.
    let sac_heat = SolderPhaseThermalLaw::from_sourced_packs(&SourcedSolderPhaseBinding {
        alloy_label: "sac305".into(),
        phase_reference_pack: sac_indium.clone(),
        phase_reference_query: ref_query("source-alloy-sac305"),
        dsc_latent_pack: sac_fros.clone(),
        dsc_latent_query: dsc_query("source-alloy-sac305", 14.0e-6, 0.05),
        dsc_path: DscPhasePath::Heating,
        solid_cp_pack: Some((sac_kester.clone(), ref_query("source-alloy-sac305"))),
        caloric_reference: CaloricReferenceSpec {
            t_ref_k: 293.15,
            h_ref_j_kg: 0.0,
            cp_solid_j_kg_k: 232.0,
            cp_liquid_j_kg_k: 260.0,
            t_min_k: 250.0,
            t_max_k: 560.0,
            provenance: CaloricCapacityProvenance::ExplicitCallerReference {
                basis_label: "liquid Cp 260 J/(kg K) explicit engineering reference; solid Cp sourced from Kester 2023".into(),
            },
        },
        selection: SelectionPolicy::SingleClaimOnly,
    })
    .expect("SAC305 heating law");

    let sac_cool = SolderPhaseThermalLaw::from_sourced_packs(&SourcedSolderPhaseBinding {
        alloy_label: "sac305".into(),
        phase_reference_pack: sac_indium,
        phase_reference_query: ref_query("source-alloy-sac305"),
        dsc_latent_pack: sac_fros,
        dsc_latent_query: dsc_query("source-alloy-sac305", 14.0e-6, -0.05),
        dsc_path: DscPhasePath::Cooling,
        solid_cp_pack: Some((sac_kester, ref_query("source-alloy-sac305"))),
        caloric_reference: CaloricReferenceSpec {
            t_ref_k: 293.15,
            h_ref_j_kg: 0.0,
            cp_solid_j_kg_k: 232.0,
            cp_liquid_j_kg_k: 260.0,
            t_min_k: 250.0,
            t_max_k: 560.0,
            provenance: CaloricCapacityProvenance::ExplicitCallerReference {
                basis_label: "liquid Cp 260 J/(kg K) explicit reference; cooling DSC path".into(),
            },
        },
        selection: SelectionPolicy::SingleClaimOnly,
    })
    .expect("SAC305 cooling law");

    let mut sn63_binding = SourcedSolderPhaseBinding {
        alloy_label: "sn63pb37".into(),
        phase_reference_pack: sn63_indium.clone(),
        phase_reference_query: ref_query("source-alloy-sn63pb37"),
        dsc_latent_pack: sn63_fros.clone(),
        dsc_latent_query: dsc_query("source-alloy-sn63pb37", 14.0e-6, 0.05),
        dsc_path: DscPhasePath::Heating,
        solid_cp_pack: None,
        caloric_reference: CaloricReferenceSpec {
            t_ref_k: 293.15,
            h_ref_j_kg: 0.0,
            cp_solid_j_kg_k: 176.0,
            cp_liquid_j_kg_k: 200.0,
            t_min_k: 250.0,
            t_max_k: 560.0,
            provenance: CaloricCapacityProvenance::ExplicitCallerReference {
                basis_label: "Sn63Pb37 explicit caloric baseline (not claimed from Indium ribbon or Fros DSC)".into(),
            },
        },
        selection: SelectionPolicy::SingleClaimOnly,
    };
    let sn63_heat =
        SolderPhaseThermalLaw::from_sourced_packs(&sn63_binding).expect("Sn63Pb37 heating law");

    // The bulk reference gives both phase endpoints and a nominal Cp.
    // Retain the independent DSC heat and the original liquid assumption.
    let coining = load_pack(&store, SN63_COINING);
    sn63_binding.phase_reference_pack = coining.clone();
    sn63_binding.solid_cp_pack = Some((coining, sn63_binding.phase_reference_query.clone()));
    sn63_binding.caloric_reference.provenance =
        CaloricCapacityProvenance::ExplicitCallerReference {
            basis_label: "Assume liquid Cp of 200 J/kg/K and apply bulk Cp to solid only".into(),
        };
    let bulk = SolderPhaseThermalLaw::from_sourced_packs(&sn63_binding).expect("bulk Sn63Pb37");
    assert!(matches!(
        &bulk.caloric_reference.provenance,
        CaloricCapacityProvenance::SourcedSolidReference { pack_id, .. } if pack_id == SN63_COINING
    ));
    assert_eq!(bulk.density_kg_m3, 8400.0);
    assert!(bulk.is_eutectic());
    assert_eq!(bulk.solidus_k, sn63_heat.solidus_k);
    assert_eq!(bulk.latent_heat_j_kg, sn63_heat.latent_heat_j_kg);
    assert_ne!(bulk.identity_hash, sn63_heat.identity_hash);
    for (temp, liquid, enthalpy) in [
        (250.0, 0.0, -6472.5),
        (440.0, 0.0, 22027.5),
        (456.15, 0.0, 24450.0),
        (456.15, 1.0, 67050.0),
        (560.0, 1.0, 87820.0),
    ] {
        let h = bulk.specific_enthalpy_j_kg(temp, liquid).unwrap();
        assert!((h - enthalpy).abs() < 1e-8);
    }

    let sn63_cool = SolderPhaseThermalLaw::from_sourced_packs(&SourcedSolderPhaseBinding {
        alloy_label: "sn63pb37".into(),
        phase_reference_pack: sn63_indium,
        phase_reference_query: ref_query("source-alloy-sn63pb37"),
        dsc_latent_pack: sn63_fros,
        dsc_latent_query: dsc_query("source-alloy-sn63pb37", 14.0e-6, -0.05),
        dsc_path: DscPhasePath::Cooling,
        solid_cp_pack: None,
        caloric_reference: CaloricReferenceSpec {
            t_ref_k: 293.15,
            h_ref_j_kg: 0.0,
            cp_solid_j_kg_k: 176.0,
            cp_liquid_j_kg_k: 200.0,
            t_min_k: 250.0,
            t_max_k: 560.0,
            provenance: CaloricCapacityProvenance::ExplicitCallerReference {
                basis_label: "Sn63Pb37 explicit caloric baseline (cooling path)".into(),
            },
        },
        selection: SelectionPolicy::SingleClaimOnly,
    })
    .expect("Sn63Pb37 cooling law");

    // Verify exact sourced DSC hysteresis (heating > cooling for BOTH alloys, distinct identities!)
    assert!(!sac_heat.is_eutectic());
    assert!(sn63_heat.is_eutectic());
    assert!((sac_heat.latent_heat_j_kg - 65_100.0).abs() < 1.0e-9);
    assert!((sac_cool.latent_heat_j_kg - 62_600.0).abs() < 1.0e-9);
    assert!((sn63_heat.latent_heat_j_kg - 42_600.0).abs() < 1.0e-9);
    assert!((sn63_cool.latent_heat_j_kg - 37_900.0).abs() < 1.0e-9);
    assert!(sac_heat.latent_heat_j_kg > sac_cool.latent_heat_j_kg);
    assert!(sn63_heat.latent_heat_j_kg > sn63_cool.latent_heat_j_kg);
    assert_ne!(sac_heat.identity_hash, sac_cool.identity_hash);
    assert_ne!(sn63_heat.identity_hash, sn63_cool.identity_hash);
    assert!(matches!(
        sac_heat.caloric_reference.provenance,
        CaloricCapacityProvenance::SourcedSolidReference { ref pack_id, .. } if pack_id == SAC305_KESTER
    ));

    // The three molten samples in examples/system/solder_solidification.json
    // start on the cooling charts. Never reuse a heating datum for a melt.
    sn63_binding.dsc_path = DscPhasePath::Cooling;
    sn63_binding.dsc_latent_query = dsc_query("source-alloy-sn63pb37", 14.0e-6, -0.05);
    let bulk_cool = SolderPhaseThermalLaw::from_sourced_packs(&sn63_binding).unwrap();
    for (law, start, liquid, solid) in [
        (&sac_cool, 110823.0, 109042.0, 45704.0),
        (&sn63_cool, 75358.0, 66588.0, 28688.0),
        (&bulk_cool, 71120.0, 62350.0, 24450.0),
    ] {
        assert!((law.specific_enthalpy_j_kg(500.0, 1.0).unwrap() - start).abs() < 1e-8);
        assert!((law.h_solidus_j_kg - solid).abs() < 1e-8);
        assert!((law.h_liquidus_j_kg - liquid).abs() < 1e-8);
        let mid = (solid + liquid) / 2.0;
        let mean = (law.liquidus_k + law.solidus_k) / 2.0;
        assert!((law.temperature_from_enthalpy_k(mid).unwrap() - mean).abs() < 1e-9);
        assert!((law.liquid_fraction(mid).unwrap() - 0.5).abs() < 1e-12);
    }

    // 3. Run real fs_thermal::enthalpy::DepositionSimulation melting BOTH 14 mg joints
    // from 440 K under P = 0.25 W and verify exact First-Law energy balance, eutectic
    // plateau vs mushy-zone temperature, and deterministic replay!
    let run_reflow = |t_end: f64| {
        let m = 14.0e-6;
        let bc = Boundary {
            ambient_k: 440.0,
            htc_w_m2_k: 0.0,
            reservoir: None,
            source_w: 0.25,
        };
        let schedule = vec![
            TimedEvent {
                time_s: 0.0,
                event: Event::Birth(DepositedCell {
                    id: CellId(1),
                    segment_id: 1,
                    body_id: 1,
                    material_id: MaterialId(1),
                    mass_kg: m,
                    specific_h_j_kg: sac_heat.specific_enthalpy_j_kg(440.0, 0.0).unwrap(),
                    geometry: CellGeometry {
                        start_m: [0.0, 0.0, 0.0],
                        end_m: [0.001, 0.0, 0.0],
                        volume_m3: m / sac_heat.density_kg_m3,
                        surface_area_m2: 6.0e-6,
                    },
                    boundary: bc,
                }),
            },
            TimedEvent {
                time_s: 0.0,
                event: Event::Birth(DepositedCell {
                    id: CellId(2),
                    segment_id: 2,
                    body_id: 2,
                    material_id: MaterialId(2),
                    mass_kg: m,
                    specific_h_j_kg: sn63_heat.specific_enthalpy_j_kg(440.0, 0.0).unwrap(),
                    geometry: CellGeometry {
                        start_m: [0.002, 0.0, 0.0],
                        end_m: [0.003, 0.0, 0.0],
                        volume_m3: m / sn63_heat.density_kg_m3,
                        surface_area_m2: 6.0e-6,
                    },
                    boundary: bc,
                }),
            },
        ];
        let sim = DepositionSimulation::new(
            schedule,
            &[(MaterialId(1), &sac_heat), (MaterialId(2), &sn63_heat)],
            DepositionBudget {
                max_cells: 4,
                max_links: 4,
                max_events: 8,
                max_substeps: 10_000,
            },
        )
        .expect("init sim");
        sim.advance_to(
            t_end,
            StepConfig {
                max_dt_s: 0.05,
                energy_tolerance_j: 1.0e-11,
            },
            || Ok(()),
        )
        .expect("advance sim")
    };

    let (mid_sim, mid_audit) = run_reflow(2.0);
    let (mid_sim_replay, _) = run_reflow(2.0);
    assert!(mid_audit.residual_j.abs() < 1.0e-12);
    let t_sac_mid = mid_sim.temperature_k(CellId(1)).unwrap();
    let t_sn63_mid = mid_sim.temperature_k(CellId(2)).unwrap();
    let fl_sac_mid = sac_heat
        .liquid_fraction(mid_sim.cells()[&CellId(1)].specific_h_j_kg)
        .unwrap();
    let fl_sn63_mid = sn63_heat
        .liquid_fraction(mid_sim.cells()[&CellId(2)].specific_h_j_kg)
        .unwrap();
    // Bit-identical replay:
    assert_eq!(
        mid_sim.cells()[&CellId(1)].specific_h_j_kg.to_bits(),
        mid_sim_replay.cells()[&CellId(1)].specific_h_j_kg.to_bits()
    );
    assert_eq!(
        mid_sim.cells()[&CellId(2)].specific_h_j_kg.to_bits(),
        mid_sim_replay.cells()[&CellId(2)].specific_h_j_kg.to_bits()
    );
    // At t = 2.0s (dh = 35.714 kJ/kg): Sn63Pb37 is at 456.15 K eutectic plateau (~77% melted),
    // SAC305 is inside its 490.15..493.15 K mushy zone (~37% melted)!
    assert!((t_sn63_mid - 456.15).abs() < 1.0e-11);
    assert!(fl_sn63_mid > 0.70 && fl_sn63_mid < 0.85);
    assert!(t_sac_mid > 490.15 && t_sac_mid < 493.15);
    assert!(fl_sac_mid > 0.30 && fl_sac_mid < 0.45);
    println!(
        "A02 reflow @2.0s (14mg, 0.25W): SAC305 T={t_sac_mid:.3}K f_L={fl_sac_mid:.4} (L_heat=65.1/L_cool=62.6 kJ/kg) | Sn63Pb37 T={t_sn63_mid:.3}K f_L={fl_sn63_mid:.4} (L_heat=42.6/L_cool=37.9 kJ/kg) | E_res={:.3e}J",
        mid_audit.residual_j
    );
}

#[test]
fn a02_sn63pb37_mei_shear_holds_keep_the_measured_stress_and_temperature_together() {
    let store = build_reopened_a02_store("sn63-shear");
    let pack = load_pack(&store, SN63_SHEAR);
    let mode = SolderCreepMode::Shear;
    // Use an illustrative 0.2 mm gap and 1 mm² area. The text and Fig. 4
    // disagree on the experimental gap, so it cannot supply this geometry.
    let hold = |source: &NormalizedPack, temperature_k, stress_pa| {
        let query = dimless(
            QueryPoint::new(),
            &[
                ("source-cohort-sn63pb37-mei1996-shear", 1.0),
                ("secondary-creep-stage", 1.0),
                ("source-plot-coordinates", 1.0),
                ("source-aging-history-known", 0.0),
                ("source-cooling-history-known", 0.0),
                ("source-joint-height-known", 0.0),
            ],
        )
        .with_quantity("temperature", abs_temp_spec(), temperature_k)
        .unwrap()
        .with_quantity(
            mode.stress_axis_name(),
            QuantitySpec::dimensional(STRESS_DIMS),
            stress_pa,
        )
        .unwrap();
        let stage = SolderCreepStageSpec {
            stage_name: "mei-fig-6a".into(),
            mode,
            query,
            temperature_k,
            stress_pa,
            duration_s: 100.0,
        };
        with_cx(204, |cx| {
            integrate_measured_solder_creep_history(
                source,
                0.2e-3,
                1.0e-6,
                &[stage],
                SelectionPolicy::SingleClaimOnly,
                cx,
            )
        })
    };
    for (temp, stress, rate) in [(338.15, 5.39e6, 1.0e-5), (363.15, 1.71e6, 1.1e-6)] {
        let report = hold(&pack, temp, stress).unwrap();
        assert_eq!(report, hold(&pack, temp, stress).unwrap());
        let slip = rate * 100.0 * 0.2e-3;
        let work = stress * 1.0e-6 * slip;
        assert!((report.total_creep_displacement_m - slip).abs() < slip * 1e-12);
        assert!((report.total_dissipation_j - work).abs() < work * 1e-12);
        println!("{SN63_SHEAR} {temp} K {stress} Pa 100 s, slip={slip} m work={work} J");
    }
    let sac = load_pack(&store, SAC305_SHEAR);
    for (source, temp) in [(&pack, 363.15), (&sac, 338.15)] {
        assert!(matches!(
            hold(source, temp, 5.39e6),
            Err(SolderPhaseCreepError::MatDbRefused { .. })
        ));
    }
}

#[test]
fn a02_hsu2013_sac305_shear_and_tensile_creep_history_diagnostic_fit_and_refusals() {
    let store = build_reopened_a02_store("creep-and-refusals");
    let registry = LawRegistry::new();

    // 1. Discover Hsu 2013 SAC305 shear creep through FrankenSQLite SQL store!
    let q_s5 = hsu_creep_query(SolderCreepMode::Shear, 5, 393.0, 7.424, 29.4);
    let creep_disc = store
        .discover(
            &DiscoveryRequest {
                target: DiscoveryTarget::Materials,
                properties: vec![PropertyKey::new(
                    "secondary-shear-creep-strain-rate",
                    STRAIN_RATE_DIMS,
                )],
                models: vec![],
                domain: DiscoveryDomain::LocalState(q_s5.clone()),
                selection: SelectionPolicy::SingleClaimOnly,
            },
            &registry,
        )
        .expect("discover SAC305 shear creep");
    assert!(
        creep_disc
            .candidates
            .iter()
            .any(|c| c.pack.pack_id == SAC305_SHEAR && c.status == DiscoveryStatus::Complete)
    );

    let shear_pack = load_pack(&store, SAC305_SHEAR);
    let tensile_pack = load_pack(&store, SAC305_TENSILE);
    let sac_indium = load_pack(&store, SAC305_INDIUM);
    let sac_fros = load_pack(&store, SAC305_FROS);
    let sn63_fros = load_pack(&store, SN63_FROS);
    let cu_pure = load_pack(&store, CU_PURE_CONTROL);

    // 2. Multi-stage SAC305 shear creep hold history on a 3.5 mm tall, 5 mm dia copper-bar
    // solder joint (matching Hsu et al. 2013 specimen geometry) across specimens 1 -> 5 -> 8!
    let joint_height_m = 3.5e-3;
    let joint_area_m2 = core::f64::consts::FRAC_PI_4 * 0.005 * 0.005;
    let stages = vec![
        SolderCreepStageSpec {
            stage_name: "hsu2013-shear-sp1-393K-0.977MPa".into(),
            mode: SolderCreepMode::Shear,
            query: hsu_creep_query(SolderCreepMode::Shear, 1, 393.0, 0.977, 7.35),
            temperature_k: 393.0,
            stress_pa: 0.977e6,
            duration_s: 3_600.0,
        },
        SolderCreepStageSpec {
            stage_name: "hsu2013-shear-sp5-393K-7.424MPa".into(),
            mode: SolderCreepMode::Shear,
            query: q_s5,
            temperature_k: 393.0,
            stress_pa: 7.424e6,
            duration_s: 3_600.0,
        },
        SolderCreepStageSpec {
            stage_name: "hsu2013-shear-sp8-438K-5.833MPa".into(),
            mode: SolderCreepMode::Shear,
            query: hsu_creep_query(SolderCreepMode::Shear, 8, 438.0, 5.833, 29.4),
            temperature_k: 438.0,
            stress_pa: 5.833e6,
            duration_s: 3_600.0,
        },
    ];
    let rep = with_cx(201, |cx| {
        integrate_measured_solder_creep_history(
            &shear_pack,
            joint_height_m,
            joint_area_m2,
            &stages,
            SelectionPolicy::SingleClaimOnly,
            cx,
        )
        .expect("integrate SAC305 shear creep history")
    });
    let rep_replay = with_cx(201, |cx| {
        integrate_measured_solder_creep_history(
            &shear_pack,
            joint_height_m,
            joint_area_m2,
            &stages,
            SelectionPolicy::SingleClaimOnly,
            cx,
        )
        .expect("replay SAC305 shear creep")
    });
    assert_eq!(rep.history_identity, rep_replay.history_identity);
    // A real measured state does not establish a rate under extra conditions.
    let mut unmeasured = stages[0].clone();
    unmeasured.query = dimless(unmeasured.query, &[("source-alloy-sn63pb37", 1.0)]);
    let result = with_cx(201, |cx| {
        integrate_measured_solder_creep_history(
            &shear_pack,
            joint_height_m,
            joint_area_m2,
            &[unmeasured],
            SelectionPolicy::SingleClaimOnly,
            cx,
        )
    });
    assert!(matches!(
        result,
        Err(SolderPhaseCreepError::MatDbRefused { .. })
    ));
    assert_eq!(rep.stages.len(), 3);
    // Exact analytical check: (5.50e-8 + 3.52e-7 + 1.43e-6) * 3600 = 0.0066132 shear strain!
    let expected_strain = (5.50e-8 + 3.52e-7 + 1.43e-6) * 3_600.0;
    assert!((rep.total_creep_strain - expected_strain).abs() < 1.0e-12);
    assert!(rep.total_dissipation_j > 0.0);
    // Raising T from 393 K (sp5) to 438 K (sp8) at lower stress still accelerates creep >4x:
    assert!(rep.stages[2].creep_rate_1_s > 4.0 * rep.stages[1].creep_rate_1_s);

    // 3. Also evaluate all 8 Hsu 2013 tensile specimens and compute transparent diagnostic
    // Norton-Arrhenius regression (explicitly NOT a qualified constitutive law!).
    let tensile_knots = [
        (1, 393.0, 0.669, 7.35),
        (2, 405.0, 1.145, 7.35),
        (3, 423.0, 1.076, 7.35),
        (4, 438.0, 1.266, 7.35),
        (5, 393.0, 3.657, 29.4),
        (6, 405.0, 3.057, 29.4),
        (7, 423.0, 2.890, 29.4),
        (8, 438.0, 3.057, 29.4),
    ];
    let tensile_stages: Vec<SolderCreepStageSpec> = tensile_knots
        .iter()
        .map(|&(sp, t, s, ld)| SolderCreepStageSpec {
            stage_name: format!("hsu2013-tensile-sp{sp}"),
            mode: SolderCreepMode::Tensile,
            query: hsu_creep_query(SolderCreepMode::Tensile, sp, t, s, ld),
            temperature_k: t,
            stress_pa: s * 1.0e6,
            duration_s: 600.0,
        })
        .collect();
    let rep_t = with_cx(202, |cx| {
        integrate_measured_solder_creep_history(
            &tensile_pack,
            joint_height_m,
            joint_area_m2,
            &tensile_stages,
            SelectionPolicy::SingleClaimOnly,
            cx,
        )
        .expect("integrate SAC305 tensile creep")
    });
    let reg_samples: Vec<(f64, f64, f64)> = rep_t
        .stages
        .iter()
        .map(|s| (s.temperature_k, s.stress_pa, s.creep_rate_1_s))
        .collect();
    let diag_fit = fit_norton_arrhenius_diagnostic(&reg_samples, 1.0e6).expect("diagnostic fit");
    assert!(!diag_fit.is_qualified_constitutive_law);
    assert!(diag_fit.stress_exponent_n > 1.0 && diag_fit.stress_exponent_n < 3.0);
    assert!(diag_fit.activation_energy_j_mol > 35_000.0 && diag_fit.activation_energy_j_mol < 80_000.0);
    println!(
        "A02 Hsu2013 SAC305: shear_3stage_strain={:.6} disp={:.3}um W_diss={:.4e}J | tensile_diag_fit: n={:.3} Qa={:.1}kJ/mol max_log_res={:.3} (qualified={})",
        rep.total_creep_strain,
        rep.total_creep_displacement_m * 1e6,
        rep.total_dissipation_j,
        diag_fit.stress_exponent_n,
        diag_fit.activation_energy_j_mol * 1e-3,
        diag_fit.max_abs_log_residual,
        diag_fit.is_qualified_constitutive_law
    );

    // 4. Exhaustive negative/refusal proofs:
    // (a) Pure-element mixing refusal:
    assert!(matches!(
        refuse_pure_element_solder_mixing(&["tin-pure", "lead-pure"]),
        Err(SolderPhaseCreepError::PureElementMixingRefused { .. })
    ));
    assert!(matches!(
        SolderPhaseThermalLaw::from_sourced_packs(&SourcedSolderPhaseBinding {
            alloy_label: "sac305".into(),
            phase_reference_pack: cu_pure,
            phase_reference_query: QueryPoint::new(),
            dsc_latent_pack: sac_fros.clone(),
            dsc_latent_query: dsc_query("source-alloy-sac305", 14.0e-6, 0.05),
            dsc_path: DscPhasePath::Heating,
            solid_cp_pack: None,
            caloric_reference: CaloricReferenceSpec {
                t_ref_k: 293.15,
                h_ref_j_kg: 0.0,
                cp_solid_j_kg_k: 232.0,
                cp_liquid_j_kg_k: 260.0,
                t_min_k: 250.0,
                t_max_k: 560.0,
                provenance: CaloricCapacityProvenance::ExplicitCallerReference {
                    basis_label: "test".into(),
                },
            },
            selection: SelectionPolicy::SingleClaimOnly,
        }),
        Err(SolderPhaseCreepError::PureElementMixingRefused { .. })
    ));
    // (b) Cross-alloy mismatch (SAC305 phase endpoints + Sn63Pb37 DSC latent heat):
    let mut crossed = SourcedSolderPhaseBinding {
        alloy_label: "sac305".into(),
        phase_reference_pack: sac_indium.clone(),
        phase_reference_query: ref_query("source-alloy-sac305"),
        dsc_latent_pack: sn63_fros,
        dsc_latent_query: dsc_query("source-alloy-sn63pb37", 14.0e-6, 0.05),
        dsc_path: DscPhasePath::Heating,
        solid_cp_pack: None,
        caloric_reference: CaloricReferenceSpec {
            t_ref_k: 293.15,
            h_ref_j_kg: 0.0,
            cp_solid_j_kg_k: 232.0,
            cp_liquid_j_kg_k: 260.0,
            t_min_k: 250.0,
            t_max_k: 560.0,
            provenance: CaloricCapacityProvenance::ExplicitCallerReference {
                basis_label: "test".into(),
            },
        },
        selection: SelectionPolicy::SingleClaimOnly,
    };
    for label in ["sac305", "solder"] {
        crossed.alloy_label = label.into();
        assert!(matches!(
            SolderPhaseThermalLaw::from_sourced_packs(&crossed),
            Err(SolderPhaseCreepError::AlloyMismatch { .. })
        ));
    }
    // (c) Wrong DSC ramp sign (asking Heating fusion at cooling ramp -0.05 K/s):
    assert!(matches!(
        SolderPhaseThermalLaw::from_sourced_packs(&SourcedSolderPhaseBinding {
            alloy_label: "sac305".into(),
            phase_reference_pack: sac_indium.clone(),
            phase_reference_query: ref_query("source-alloy-sac305"),
            dsc_latent_pack: sac_fros.clone(),
            dsc_latent_query: dsc_query("source-alloy-sac305", 14.0e-6, -0.05),
            dsc_path: DscPhasePath::Heating,
            solid_cp_pack: None,
            caloric_reference: CaloricReferenceSpec {
                t_ref_k: 293.15,
                h_ref_j_kg: 0.0,
                cp_solid_j_kg_k: 232.0,
                cp_liquid_j_kg_k: 260.0,
                t_min_k: 250.0,
                t_max_k: 560.0,
                provenance: CaloricCapacityProvenance::ExplicitCallerReference {
                    basis_label: "test".into(),
                },
            },
            selection: SelectionPolicy::SingleClaimOnly,
        }),
        Err(SolderPhaseCreepError::MatDbRefused { .. })
    ));
    // (d) Unmeasured DSC mass knot (10 mg between 7 and 14 mg) refused (TabulatedOnly):
    assert!(matches!(
        SolderPhaseThermalLaw::from_sourced_packs(&SourcedSolderPhaseBinding {
            alloy_label: "sac305".into(),
            phase_reference_pack: sac_indium,
            phase_reference_query: ref_query("source-alloy-sac305"),
            dsc_latent_pack: sac_fros,
            dsc_latent_query: dsc_query("source-alloy-sac305", 10.0e-6, 0.05),
            dsc_path: DscPhasePath::Heating,
            solid_cp_pack: None,
            caloric_reference: CaloricReferenceSpec {
                t_ref_k: 293.15,
                h_ref_j_kg: 0.0,
                cp_solid_j_kg_k: 232.0,
                cp_liquid_j_kg_k: 260.0,
                t_min_k: 250.0,
                t_max_k: 560.0,
                provenance: CaloricCapacityProvenance::ExplicitCallerReference {
                    basis_label: "test".into(),
                },
            },
            selection: SelectionPolicy::SingleClaimOnly,
        }),
        Err(SolderPhaseCreepError::MatDbRefused { .. })
    ));
    // (e) Creep refusals: prose-discrepancy 408 K (table says 405 K), wrong load 7.53 N,
    // and cross-mode tensile query against shear pack!
    for bad_stage in [
        SolderCreepStageSpec {
            stage_name: "bad-408K".into(),
            mode: SolderCreepMode::Shear,
            query: hsu_creep_query(SolderCreepMode::Shear, 2, 408.0, 0.711, 7.35),
            temperature_k: 408.0,
            stress_pa: 0.711e6,
            duration_s: 60.0,
        },
        SolderCreepStageSpec {
            stage_name: "bad-7.53N".into(),
            mode: SolderCreepMode::Shear,
            query: hsu_creep_query(SolderCreepMode::Shear, 1, 393.0, 0.977, 7.53),
            temperature_k: 393.0,
            stress_pa: 0.977e6,
            duration_s: 60.0,
        },
        SolderCreepStageSpec {
            stage_name: "cross-mode-tensile-on-shear-pack".into(),
            mode: SolderCreepMode::Tensile,
            query: hsu_creep_query(SolderCreepMode::Tensile, 1, 393.0, 0.669, 7.35),
            temperature_k: 393.0,
            stress_pa: 0.669e6,
            duration_s: 60.0,
        },
    ] {
        let err = with_cx(203, |cx| {
            integrate_measured_solder_creep_history(
                &shear_pack,
                joint_height_m,
                joint_area_m2,
                &[bad_stage],
                SelectionPolicy::SingleClaimOnly,
                cx,
            )
        });
        assert!(matches!(err, Err(SolderPhaseCreepError::MatDbRefused { .. })));
    }
}
