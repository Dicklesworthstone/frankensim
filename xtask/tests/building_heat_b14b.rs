//! Full-stack B14b (`frankensim-7sga6.4.14.2`) E2E verification:
//! real `data/matdb/seed-v1/` B08/B09/B10 building-material decks
//!   -> `xtask matdb-pack` (double-pass deterministic compiler)
//!   -> persistent FrankenSQLite `fs_matdb_store::MaterialStore` (ingest -> seal -> close -> reopen -> discover -> load)
//!   -> `fs_thermal::building_envelope` (1-D multilayer steady & SDIRK2 transient conduction + refusals).

#![deny(unsafe_code)]

use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_matdb::{NormalizedPack, PropertyKey, QueryPoint, SelectionPolicy};
use fs_matdb_store::{
    DiscoveryDomain, DiscoveryRequest, DiscoveryStatus, DiscoveryTarget, MaterialStore,
};
use fs_material::graph::LawRegistry;
use fs_qty::semantic::{QuantityKind, SemanticType, ValueForm};
use fs_qty::{Dims, QuantitySpec};
use fs_thermal::building_envelope::{
    BuildingEnvelopeError, EnvelopeLayerSpec, EnvelopeSolveConfig, LayerHeatCapacitySource,
    SPECIFIC_HEAT_DIMS, WallFaceBoundary, analytical_series_resistance,
    semantic_absolute_temperature_spec, semantic_thermal_conductivity_key,
    solve_steady_layered_wall, solve_transient_layered_wall,
};

const LENGTH_DIMS: Dims = Dims([1, 0, 0, 0, 0, 0]);
const TIME_DIMS: Dims = Dims([0, 0, 1, 0, 0, 0]);

static NEXT_TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn scratch_dir(tag: &str) -> std::path::PathBuf {
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("system clock")
        .as_nanos();
    let seq = NEXT_TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "frankensim-b14b-{tag}-{}-{nonce}-{seq}",
        std::process::id()
    ));
    std::fs::create_dir(&dir).expect("create fresh scratch directory");
    dir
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

fn compile_seed_pack(scratch: &Path, slug: &str) -> NormalizedPack {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("workspace root");
    let out_path = scratch.join(format!("{slug}.fsmatpk"));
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
    let bytes = std::fs::read(&out_path).expect("read compiled pack bytes");
    let decoded = NormalizedPack::from_bytes(&bytes).expect("decode compiled pack");
    let pack = NormalizedPack::from_bytes_verified(decoded.content_hash(), &bytes)
        .expect("verify compiled pack hash");
    assert_eq!(pack.to_bytes(), bytes, "pack serialization roundtrip mismatch");
    assert_eq!(pack.pack_id(), slug);
    pack
}

fn with_dimless_flags(mut p: QueryPoint, pairs: &[(&str, f64)]) -> QueryPoint {
    for &(name, value) in pairs {
        p = p
            .with_quantity(name, QuantitySpec::dimensional(Dims::NONE), value)
            .expect("dimless axis");
    }
    p
}

fn moreno_dry_query(moisture_protocol: f64, include_derived_cp_opt_in: bool) -> QueryPoint {
    let mut p = with_dimless_flags(
        QueryPoint::new(),
        &[
            ("source-reference-state", 1.0),
            ("source-temperature-known", 0.0),
            ("water-cement-mass-ratio", 0.45),
            ("source-moisture-protocol", moisture_protocol),
        ],
    )
    .with_quantity(
        "water-curing-duration",
        QuantitySpec::dimensional(TIME_DIMS),
        28.0 * 86_400.0,
    )
    .expect("curing duration");
    if include_derived_cp_opt_in {
        p = with_dimless_flags(
            p,
            &[
                ("source-derived-heat-capacity", 1.0),
                ("source-thermal-closure-verified", 0.0),
            ],
        );
    }
    p
}

fn fsri_unconditioned_query(family_axis: &str, stock_thickness_m: f64) -> QueryPoint {
    let temp_diff = QuantitySpec::semantic(SemanticType::new(
        QuantityKind::TemperatureDifference,
        ValueForm::Static,
    ));
    with_dimless_flags(
        QueryPoint::new(),
        &[
            (family_axis, 1.0),
            ("source-unconditioned", 1.0),
            ("source-grade-known", 0.0),
            ("source-formulation-known", 0.0),
            ("source-moisture-content-known", 0.0),
            ("source-contact-pressure-known", 0.0),
            ("source-statistic-is-mean", 1.0),
            ("source-specimen-count", 3.0),
            ("source-hfm-through-thickness", 1.0),
            ("source-hfm-upward-heat-flow", 1.0),
            ("mean-test-temperature-as-local-model", 1.0),
        ],
    )
    .with_quantity(
        "source-stock-thickness",
        QuantitySpec::dimensional(LENGTH_DIMS),
        stock_thickness_m,
    )
    .expect("stock thickness")
    .with_quantity("source-hfm-temperature-difference", temp_diff, 20.0)
    .expect("plate delta")
}

fn fsri_dried_gypsum_query() -> QueryPoint {
    let temp_diff = QuantitySpec::semantic(SemanticType::new(
        QuantityKind::TemperatureDifference,
        ValueForm::Static,
    ));
    with_dimless_flags(
        QueryPoint::new(),
        &[
            ("source-fsri-gypsum-wallboard", 1.0),
            ("source-unconditioned", 0.0),
            ("source-dried", 1.0),
            ("source-grade-known", 0.0),
            ("source-formulation-known", 0.0),
            ("source-moisture-content-known", 0.0),
            ("source-contact-pressure-known", 0.0),
            ("source-material-axis-known", 0.0),
            ("source-specimens-matched", 0.0),
            ("source-specimen-count", 3.0),
            ("source-metadata-stock-thickness-known", 1.0),
            ("source-statistic-is-mean", 1.0),
            ("source-hfm-through-thickness", 1.0),
            ("source-hfm-upward-heat-flow", 1.0),
            ("mean-test-temperature-as-local-model", 1.0),
        ],
    )
    .with_quantity(
        "source-metadata-stock-thickness",
        QuantitySpec::dimensional(LENGTH_DIMS),
        0.012800000000000001,
    )
    .expect("metadata stock thickness")
    .with_quantity("source-hfm-temperature-difference", temp_diff, 20.0)
    .expect("plate delta")
}

fn austrotherm_xps_query(thickness_m: f64) -> QueryPoint {
    with_dimless_flags(
        QueryPoint::new(),
        &[
            ("source-grade-austrotherm-xps-top30-sf-2026", 1.0),
            ("source-temperature-known", 0.0),
            ("source-moisture-condition-known", 0.0),
            ("source-pressure-known", 0.0),
            ("source-is-declared-value", 1.0),
        ],
    )
    .with_quantity(
        "nominal-thickness",
        QuantitySpec::dimensional(LENGTH_DIMS),
        thickness_m,
    )
    .expect("nominal thickness")
}

const B14B_SLUGS: &[&str] = &[
    "concrete-nac-wc045-moreno2019",
    "concrete-argex-wc045-moreno2019",
    "cement-mortar-wc045-moreno2019",
    "fsri-gypsum-wallboard-dried-2021",
    "fsri-gypsum-wallboard-unconditioned-2021",
    "fsri-mineral-wool-unconditioned-2021",
    "austrotherm-xps-top30-sf-2026",
];

fn build_reopened_building_store(tag: &str) -> MaterialStore {
    let dir = scratch_dir(tag);
    let db_path = dir.join("b14b-materials.db");
    let db_str = db_path.to_string_lossy().into_owned();

    let expected_hashes: Vec<(&str, fs_blake3::ContentHash)> = {
        let store = MaterialStore::open(&db_str).expect("open fresh store");
        let mut hashes = Vec::with_capacity(B14B_SLUGS.len());
        for &slug in B14B_SLUGS {
            let pack = compile_seed_pack(&dir, slug);
            hashes.push((slug, pack.content_hash()));
            store.ingest_pack(&pack).expect("ingest compiled pack");
        }
        store.seal_corpus().expect("seal corpus");
        hashes
    };

    // Reopen from disk and verify every pack's SQL index and content hash.
    let reopened = MaterialStore::open(&db_str).expect("reopen persisted store");
    reopened.require_sealed().expect("store remains sealed");
    for (slug, hash) in expected_hashes {
        reopened.verify_index(slug).expect("verify store index");
        let loaded = reopened.load_pack(slug).expect("reload pack from store");
        assert_eq!(loaded.content_hash(), hash);
    }
    reopened
}

fn four_layer_specs(store: &MaterialStore, dried_gypsum: bool) -> Vec<EnvelopeLayerSpec> {
    let k_key = semantic_thermal_conductivity_key("thermal-conductivity");
    let t_axis = Some((
        "temperature".to_string(),
        Some(semantic_absolute_temperature_spec()),
    ));

    let gypsum_layer = if dried_gypsum {
        EnvelopeLayerSpec {
            name: "interior-gypsum-dried".to_string(),
            thickness_m: 0.0128,
            cells: 4,
            pack: store
                .load_pack("fsri-gypsum-wallboard-dried-2021")
                .expect("load dried gypsum"),
            conductivity_key: k_key.clone(),
            capacity_source: LayerHeatCapacitySource::Auto,
            base_query: fsri_dried_gypsum_query(),
            temperature_axis: t_axis.clone(),
            selection: SelectionPolicy::SingleClaimOnly,
            contact_resistance_after_m2_k_w: 0.0,
        }
    } else {
        EnvelopeLayerSpec {
            name: "interior-gypsum-unconditioned".to_string(),
            thickness_m: 0.0128,
            cells: 4,
            pack: store
                .load_pack("fsri-gypsum-wallboard-unconditioned-2021")
                .expect("load unconditioned gypsum"),
            conductivity_key: k_key.clone(),
            capacity_source: LayerHeatCapacitySource::Auto,
            base_query: fsri_unconditioned_query(
                "source-fsri-gypsum-wallboard",
                0.012800000000000001,
            ),
            temperature_axis: t_axis.clone(),
            selection: SelectionPolicy::SingleClaimOnly,
            contact_resistance_after_m2_k_w: 0.0,
        }
    };

    vec![
        gypsum_layer,
        EnvelopeLayerSpec {
            name: "cavity-mineral-wool".to_string(),
            thickness_m: 0.089,
            cells: 8,
            pack: store
                .load_pack("fsri-mineral-wool-unconditioned-2021")
                .expect("load mineral wool"),
            conductivity_key: k_key.clone(),
            capacity_source: LayerHeatCapacitySource::Auto,
            base_query: fsri_unconditioned_query(
                "source-fsri-mineral-wool",
                0.088999999999999996,
            ),
            temperature_axis: t_axis,
            selection: SelectionPolicy::SingleClaimOnly,
            contact_resistance_after_m2_k_w: 0.0,
        },
        EnvelopeLayerSpec {
            name: "structural-nac-concrete".to_string(),
            thickness_m: 0.150,
            cells: 6,
            pack: store
                .load_pack("concrete-nac-wc045-moreno2019")
                .expect("load NAC concrete"),
            conductivity_key: k_key.clone(),
            capacity_source: LayerHeatCapacitySource::Auto,
            base_query: moreno_dry_query(0.0, true),
            temperature_axis: None,
            selection: SelectionPolicy::SingleClaimOnly,
            contact_resistance_after_m2_k_w: 0.010,
        },
        EnvelopeLayerSpec {
            name: "exterior-cement-mortar".to_string(),
            thickness_m: 0.020,
            cells: 4,
            pack: store
                .load_pack("cement-mortar-wc045-moreno2019")
                .expect("load cement mortar"),
            conductivity_key: k_key,
            capacity_source: LayerHeatCapacitySource::Auto,
            base_query: moreno_dry_query(0.0, true),
            temperature_axis: None,
            selection: SelectionPolicy::SingleClaimOnly,
            contact_resistance_after_m2_k_w: 0.0,
        },
    ]
}

#[test]
fn b14b_store_reopen_discovery_and_four_layer_steady_building_wall() {
    with_cx(2026_1402_11, |cx| {
        let store = build_reopened_building_store("steady-4layer");
        let registry = LawRegistry::new();

        // SQL discovery on reopened store: Austrotherm XPS 30 mm supports steady k,
        // NOT transient (k + cp).
        let k_key = semantic_thermal_conductivity_key("thermal-conductivity");
        let cp_key = PropertyKey::new("specific-heat-capacity", SPECIFIC_HEAT_DIMS);

        let steady_req = DiscoveryRequest {
            target: DiscoveryTarget::Properties,
            properties: vec![k_key.clone()],
            models: Vec::new(),
            domain: DiscoveryDomain::LocalState(austrotherm_xps_query(0.030)),
            selection: SelectionPolicy::SingleClaimOnly,
        };
        let steady_report = store
            .discover(&steady_req, &registry)
            .expect("steady discovery");
        let xps_steady = steady_report
            .candidates
            .iter()
            .find(|c| c.pack.pack_id == "austrotherm-xps-top30-sf-2026")
            .expect("austrotherm candidate in steady report");
        assert_eq!(xps_steady.status, DiscoveryStatus::Complete);

        let transient_req = DiscoveryRequest {
            target: DiscoveryTarget::Properties,
            properties: vec![k_key, cp_key],
            models: Vec::new(),
            domain: DiscoveryDomain::LocalState(austrotherm_xps_query(0.030)),
            selection: SelectionPolicy::SingleClaimOnly,
        };
        let transient_report = store
            .discover(&transient_req, &registry)
            .expect("transient discovery");
        let xps_transient = transient_report
            .candidates
            .iter()
            .find(|c| c.pack.pack_id == "austrotherm-xps-top30-sf-2026")
            .expect("austrotherm candidate in transient report");
        assert_eq!(
            xps_transient.status,
            DiscoveryStatus::Partial,
            "k-only XPS must be Partial (missing cp), not Complete"
        );

        // Solve 4-layer sourced wall with indoor 308.15 K (35 C) and outdoor 290.15 K (17 C)
        // so every cell sits strictly inside FSRI's [288.15, 313.15] K validity span.
        let layers = four_layer_specs(&store, false);
        let indoor = WallFaceBoundary::Convective {
            h_w_m2_k: 8.0,
            ambient_temp_k: 308.15,
        };
        let outdoor = WallFaceBoundary::Convective {
            h_w_m2_k: 25.0,
            ambient_temp_k: 290.15,
        };
        let sol = solve_steady_layered_wall(
            &layers,
            10.0,
            indoor,
            outdoor,
            &EnvelopeSolveConfig::default(),
            cx,
        )
        .expect("4-layer steady wall solve");

        let exact_layers: Vec<(f64, f64, f64)> = sol
            .layers
            .iter()
            .map(|r| (r.thickness_m, r.k_effective_w_m_k, r.contact_resistance_after_m2_k_w))
            .collect();
        let exact = analytical_series_resistance(&exact_layers, indoor, outdoor)
            .expect("analytical series ref");

        println!(
            "b14b_steady_4layer: U={:.4} W/(m2*K) R_tot={:.4} m2*K/W q={:.4} W/m2 Q={:.2} W iters={} lin_res={:.3e} iface_err={:.3e} bal_err={:.3e}",
            sol.overall_u_value_w_m2_k,
            sol.total_thermal_resistance_m2_k_w,
            sol.indoor_flux_w_m2,
            sol.total_heat_rate_w,
            sol.nonlinear_iterations,
            sol.linear_relative_residual,
            sol.max_interface_flux_defect_w_m2,
            sol.relative_energy_balance_err
        );
        for rep in &sol.layers {
            println!(
                "  layer[{}] name={} pack={} hash={} L={:.4}m k_eff={:.4} W/(m*K) R={:.4} m2*K/W T=[{:.2},{:.2}]K q_in={:.4} q_out={:.4} W/m2",
                rep.layer_index,
                rep.name,
                rep.pack_id,
                rep.pack_hash,
                rep.thickness_m,
                rep.k_effective_w_m_k,
                rep.thermal_resistance_m2_k_w,
                rep.t_left_interface_k,
                rep.t_right_interface_k,
                rep.flux_in_w_m2,
                rep.flux_out_w_m2
            );
        }

        assert!((sol.indoor_flux_w_m2 - exact.heat_flux_w_m2).abs() < 1.0e-11);
        assert!(
            (sol.total_thermal_resistance_m2_k_w - exact.total_resistance_m2_k_w).abs() < 1.0e-12
        );
        assert!(sol.max_interface_flux_defect_w_m2 < 1.0e-12);
        assert!(sol.relative_energy_balance_err < 1.0e-13);
        assert!(sol.linear_relative_residual < 1.0e-12);
        // Mineral wool (~2.5 m^2 K/W) dominates total resistance (~2.8 m^2 K/W -> U ~ 0.35 W/(m^2 K)).
        assert!(sol.overall_u_value_w_m2_k > 0.30 && sol.overall_u_value_w_m2_k < 0.42);
    });
}

#[test]
fn b14b_material_and_thickness_substitution_plus_k_only_steady_vs_transient_refusal() {
    with_cx(2026_1402_12, |cx| {
        let store = build_reopened_building_store("substitution");
        let k_key = semantic_thermal_conductivity_key("thermal-conductivity");
        let indoor = WallFaceBoundary::Convective {
            h_w_m2_k: 8.0,
            ambient_temp_k: 295.15,
        };
        let outdoor = WallFaceBoundary::Convective {
            h_w_m2_k: 25.0,
            ambient_temp_k: 273.15,
        };

        let make_concrete_wall = |concrete_slug: &str| {
            vec![
                EnvelopeLayerSpec {
                    name: format!("core-{concrete_slug}"),
                    thickness_m: 0.150,
                    cells: 6,
                    pack: store.load_pack(concrete_slug).expect("load concrete"),
                    conductivity_key: k_key.clone(),
                    capacity_source: LayerHeatCapacitySource::Auto,
                    base_query: moreno_dry_query(0.0, true),
                    temperature_axis: None,
                    selection: SelectionPolicy::SingleClaimOnly,
                    contact_resistance_after_m2_k_w: 0.0,
                },
                EnvelopeLayerSpec {
                    name: "exterior-mortar".to_string(),
                    thickness_m: 0.020,
                    cells: 4,
                    pack: store
                        .load_pack("cement-mortar-wc045-moreno2019")
                        .expect("load mortar"),
                    conductivity_key: k_key.clone(),
                    capacity_source: LayerHeatCapacitySource::Auto,
                    base_query: moreno_dry_query(0.0, true),
                    temperature_axis: None,
                    selection: SelectionPolicy::SingleClaimOnly,
                    contact_resistance_after_m2_k_w: 0.0,
                },
            ]
        };

        let nac_wall = make_concrete_wall("concrete-nac-wc045-moreno2019");
        let argex_wall = make_concrete_wall("concrete-argex-wc045-moreno2019");

        let sol_nac = solve_steady_layered_wall(
            &nac_wall,
            1.0,
            indoor,
            outdoor,
            &EnvelopeSolveConfig::default(),
            cx,
        )
        .expect("NAC steady solve");
        let sol_argex = solve_steady_layered_wall(
            &argex_wall,
            1.0,
            indoor,
            outdoor,
            &EnvelopeSolveConfig::default(),
            cx,
        )
        .expect("Argex steady solve");

        // Add Austrotherm XPS TOP 30 SF (k-only: 30 mm -> k=0.033; 100 mm -> k=0.035).
        let xps_pack = store
            .load_pack("austrotherm-xps-top30-sf-2026")
            .expect("load austrotherm XPS");
        let make_insulated_nac = |xps_thickness_m: f64| {
            let mut layers = make_concrete_wall("concrete-nac-wc045-moreno2019");
            layers.insert(
                0,
                EnvelopeLayerSpec {
                    name: format!("austrotherm-xps-{:.0}mm", xps_thickness_m * 1000.0),
                    thickness_m: xps_thickness_m,
                    cells: 6,
                    pack: xps_pack.clone(),
                    conductivity_key: k_key.clone(),
                    capacity_source: LayerHeatCapacitySource::Auto,
                    base_query: austrotherm_xps_query(xps_thickness_m),
                    temperature_axis: None,
                    selection: SelectionPolicy::SingleClaimOnly,
                    contact_resistance_after_m2_k_w: 0.0,
                },
            );
            layers
        };

        let nac_xps_30 = make_insulated_nac(0.030);
        let nac_xps_100 = make_insulated_nac(0.100);
        let sol_xps_30 = solve_steady_layered_wall(
            &nac_xps_30,
            1.0,
            indoor,
            outdoor,
            &EnvelopeSolveConfig::default(),
            cx,
        )
        .expect("NAC + 30mm XPS steady solve");
        let sol_xps_100 = solve_steady_layered_wall(
            &nac_xps_100,
            1.0,
            indoor,
            outdoor,
            &EnvelopeSolveConfig::default(),
            cx,
        )
        .expect("NAC + 100mm XPS steady solve");

        println!(
            "b14b_substitution: q_NAC={:.3} W/m2 q_Argex={:.3} W/m2 q_NAC+30mmXPS={:.3} W/m2 (k={:.3}) q_NAC+100mmXPS={:.3} W/m2 (k={:.3})",
            sol_nac.indoor_flux_w_m2,
            sol_argex.indoor_flux_w_m2,
            sol_xps_30.indoor_flux_w_m2,
            sol_xps_30.layers[0].k_effective_w_m_k,
            sol_xps_100.indoor_flux_w_m2,
            sol_xps_100.layers[0].k_effective_w_m_k
        );

        // Argex lightweight concrete (k=1.02) cuts flux substantially below NAC (k=1.88).
        assert!(sol_argex.indoor_flux_w_m2 < 0.82 * sol_nac.indoor_flux_w_m2);
        // Thickness-specific declared k values from Austrotherm TOP 30 SF pack.
        assert!((sol_xps_30.layers[0].k_effective_w_m_k - 0.033).abs() < 1.0e-12);
        assert!((sol_xps_100.layers[0].k_effective_w_m_k - 0.035).abs() < 1.0e-12);
        // 30 mm XPS cuts flux > 4x; 100 mm XPS cuts flux > 10x.
        assert!(sol_xps_30.indoor_flux_w_m2 < 0.25 * sol_nac.indoor_flux_w_m2);
        assert!(sol_xps_100.indoor_flux_w_m2 < 0.10 * sol_nac.indoor_flux_w_m2);

        // Transient MUST REFUSE the Austrotherm XPS wall because Austrotherm declares no cp/Cv.
        let transient_err = solve_transient_layered_wall(
            &nac_xps_30,
            1.0,
            &[290.0; 16],
            60.0,
            10,
            |_| (indoor, outdoor),
            &EnvelopeSolveConfig::default(),
            cx,
        )
        .expect_err("k-only Austrotherm XPS must refuse transient simulation");
        assert!(
            matches!(
                transient_err,
                BuildingEnvelopeError::MissingHeatCapacityForTransient {
                    layer_index: 0,
                    ..
                }
            ),
            "expected MissingHeatCapacityForTransient on layer 0, got {transient_err:?}"
        );
    });
}

#[test]
fn b14b_transient_four_layer_sdirk2_and_dried_vs_unconditioned_gypsum_contrast() {
    with_cx(2026_1402_13, |cx| {
        let store = build_reopened_building_store("transient-contrast");
        let uncond_layers = four_layer_specs(&store, false);
        let dried_layers = four_layer_specs(&store, true);

        let indoor_step = WallFaceBoundary::Convective {
            h_w_m2_k: 8.0,
            ambient_temp_k: 310.15,
        };
        let outdoor_hold = WallFaceBoundary::Convective {
            h_w_m2_k: 25.0,
            ambient_temp_k: 290.15,
        };

        // Total cells: 4 + 8 + 6 + 4 = 22 cells. 120 steps * 60 s = 2 hours.
        let init_t = vec![290.15; 22];
        let sol_uncond = solve_transient_layered_wall(
            &uncond_layers,
            10.0,
            &init_t,
            60.0,
            120,
            |_| (indoor_step, outdoor_hold),
            &EnvelopeSolveConfig::default(),
            cx,
        )
        .expect("unconditioned 4-layer transient solve");

        let sol_dried = solve_transient_layered_wall(
            &dried_layers,
            10.0,
            &init_t,
            60.0,
            120,
            |_| (indoor_step, outdoor_hold),
            &EnvelopeSolveConfig::default(),
            cx,
        )
        .expect("dried 4-layer transient solve");

        let t_in_uncond_10m = sol_uncond.steps[9].indoor_surface_temp_k;
        let t_in_dried_10m = sol_dried.steps[9].indoor_surface_temp_k;

        println!(
            "b14b_transient_contrast: uncond_Q_in={:.1} J uncond_dU={:.1} J uncond_Tsurf10m={:.2} K (err={:.2e}) | dried_Q_in={:.1} J dried_dU={:.1} J dried_Tsurf10m={:.2} K (err={:.2e})",
            sol_uncond.cumulative_indoor_energy_j,
            sol_uncond.cumulative_stored_change_j,
            t_in_uncond_10m,
            sol_uncond.cumulative_relative_energy_err,
            sol_dried.cumulative_indoor_energy_j,
            sol_dried.cumulative_stored_change_j,
            t_in_dried_10m,
            sol_dried.cumulative_relative_energy_err
        );

        assert!(sol_uncond.max_step_relative_energy_err < 1.0e-12);
        assert!(sol_uncond.cumulative_relative_energy_err < 1.0e-12);
        assert!(sol_dried.max_step_relative_energy_err < 1.0e-12);
        assert!(sol_dried.cumulative_relative_energy_err < 1.0e-12);

        // Unconditioned gypsum has +55% higher volumetric heat capacity AND +75% higher k
        // than dried gypsum: it absorbs significantly more thermal energy while its surface
        // warms more slowly over the first 10 minutes.
        assert!(
            sol_uncond.cumulative_stored_change_j > 1.25 * sol_dried.cumulative_stored_change_j,
            "unconditioned gypsum must store >25% more heat than dried gypsum"
        );
        assert!(
            t_in_dried_10m > t_in_uncond_10m + 0.5,
            "lower-capacity, lower-k dried gypsum surface must warm faster than unconditioned gypsum"
        );
    });
}

#[test]
fn b14b_unsupported_moisture_temperature_and_thickness_refusals() {
    with_cx(2026_1402_14, |cx| {
        let store = build_reopened_building_store("refusals");
        let k_key = semantic_thermal_conductivity_key("thermal-conductivity");
        let cfg = EnvelopeSolveConfig::default();

        // 1. Unsupported moisture protocol: Moreno wet concrete (protocol=1) has no wet k.
        let wet_concrete = vec![EnvelopeLayerSpec {
            name: "wet-nac-concrete".to_string(),
            thickness_m: 0.15,
            cells: 4,
            pack: store
                .load_pack("concrete-nac-wc045-moreno2019")
                .expect("load NAC"),
            conductivity_key: k_key.clone(),
            capacity_source: LayerHeatCapacitySource::Auto,
            base_query: moreno_dry_query(1.0, true),
            temperature_axis: None,
            selection: SelectionPolicy::SingleClaimOnly,
            contact_resistance_after_m2_k_w: 0.0,
        }];
        let err_wet = solve_steady_layered_wall(
            &wet_concrete,
            1.0,
            WallFaceBoundary::Dirichlet {
                temperature_k: 300.0,
            },
            WallFaceBoundary::Dirichlet {
                temperature_k: 290.0,
            },
            &cfg,
            cx,
        )
        .expect_err("wet concrete must refuse because only dry thermal conductivity is measured");
        assert!(matches!(err_wet, BuildingEnvelopeError::MatDbRefused { .. }));

        // 2. Unsupported conditioning state: requesting dried gypsum query on unconditioned pack.
        let wrong_gypsum = vec![EnvelopeLayerSpec {
            name: "mismatched-gypsum".to_string(),
            thickness_m: 0.0128,
            cells: 4,
            pack: store
                .load_pack("fsri-gypsum-wallboard-unconditioned-2021")
                .expect("load unconditioned gypsum"),
            conductivity_key: k_key.clone(),
            capacity_source: LayerHeatCapacitySource::Auto,
            base_query: fsri_dried_gypsum_query(),
            temperature_axis: Some((
                "temperature".to_string(),
                Some(semantic_absolute_temperature_spec()),
            )),
            selection: SelectionPolicy::SingleClaimOnly,
            contact_resistance_after_m2_k_w: 0.0,
        }];
        let err_cond = solve_steady_layered_wall(
            &wrong_gypsum,
            1.0,
            WallFaceBoundary::Dirichlet {
                temperature_k: 305.0,
            },
            WallFaceBoundary::Dirichlet {
                temperature_k: 295.0,
            },
            &cfg,
            cx,
        )
        .expect_err("dried query on unconditioned gypsum pack must refuse");
        assert!(matches!(err_cond, BuildingEnvelopeError::MatDbRefused { .. }));

        // 3. Unsupported temperature: 340 K exceeds FSRI [288.15, 318.15] K validity.
        let hot_layers = four_layer_specs(&store, false);
        let err_hot = solve_steady_layered_wall(
            &hot_layers,
            1.0,
            WallFaceBoundary::Dirichlet {
                temperature_k: 340.0,
            },
            WallFaceBoundary::Dirichlet {
                temperature_k: 295.0,
            },
            &cfg,
            cx,
        )
        .expect_err("340 K above FSRI validity span must refuse");
        assert!(matches!(err_hot, BuildingEnvelopeError::MatDbRefused { .. }));

        // 4. Unsupported thickness: 250 mm exceeds Austrotherm XPS declared thickness table.
        let thick_xps = vec![EnvelopeLayerSpec {
            name: "oversized-xps".to_string(),
            thickness_m: 0.250,
            cells: 4,
            pack: store
                .load_pack("austrotherm-xps-top30-sf-2026")
                .expect("load austrotherm XPS"),
            conductivity_key: k_key,
            capacity_source: LayerHeatCapacitySource::SteadyOnly,
            base_query: austrotherm_xps_query(0.250),
            temperature_axis: None,
            selection: SelectionPolicy::SingleClaimOnly,
            contact_resistance_after_m2_k_w: 0.0,
        }];
        let err_thick = solve_steady_layered_wall(
            &thick_xps,
            1.0,
            WallFaceBoundary::Dirichlet {
                temperature_k: 300.0,
            },
            WallFaceBoundary::Dirichlet {
                temperature_k: 280.0,
            },
            &cfg,
            cx,
        )
        .expect_err("250 mm outside Austrotherm XPS declared thickness brackets must refuse");
        assert!(matches!(err_thick, BuildingEnvelopeError::MatDbRefused { .. }));
    });
}
