//! Source-backed polymer properties, heat transport and printed coupon bending.
//! Bounds, conversion assumptions and authored local-conductivity models stay explicit.
#![deny(unsafe_code)]

use fs_matdb::{NormalizedPack, PropertyKey, QueryPoint, SelectionPolicy, UncertaintyModel};
use fs_qty::{
    Dims, QuantitySpec,
    semantic::{QuantityKind, SemanticType, ValueForm},
};
use std::{path::Path, process::Command};

const PA: Dims = Dims([-1, 1, -2, 0, 0, 0]);
const RHO: Dims = Dims([-3, 1, 0, 0, 0, 0]);
const CP: Dims = Dims([2, 0, -2, -1, 0, 0]);
const K: Dims = Dims([1, 1, -3, -1, 0, 0]);
const HZ: Dims = Dims([0, 0, -1, 0, 0, 0]);
const SECOND: Dims = Dims([0, 0, 1, 0, 0, 0]);
const METRE: Dims = Dims([1, 0, 0, 0, 0, 0]);
const OHM_M: Dims = Dims([3, 1, -3, 0, -2, 0]);
const V_M: Dims = Dims([1, 1, -3, 0, -1, 0]);

fn compile(slug: &str, count: usize) -> NormalizedPack {
    compiled_fixture(slug, count).0
}

fn compiled_fixture(slug: &str, count: usize) -> (NormalizedPack, std::path::PathBuf) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let nonce = format!("{nonce}-{}", next_temp_seq());
    let dir = std::env::temp_dir().join(format!(
        "frankensim-polymer-followthrough-{}-{nonce}-{slug}",
        std::process::id()
    ));
    std::fs::create_dir(&dir).unwrap();
    let output = dir.join("material.fsmatpk");
    let run = Command::new(env!("CARGO_BIN_EXE_xtask"))
        .args(["matdb-pack", "--manifest"])
        .arg(root.join(format!("data/matdb/seed-v1/{slug}/manifest.tsv")))
        .arg("--out")
        .arg(&output)
        .env("CARGO_WORKSPACE_DIR", root)
        .current_dir(root)
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "{slug}: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    let bytes = std::fs::read(output).unwrap();
    let pack = NormalizedPack::from_bytes(&bytes).unwrap();
    let pack = NormalizedPack::from_bytes_verified(pack.content_hash(), &bytes).unwrap();
    assert_eq!(pack.to_bytes(), bytes);
    assert_eq!(pack.pack_id(), slug);
    assert_eq!(pack.claims().claims_ordered().count(), count, "{slug}");
    (pack, dir)
}

fn reopened(slug: &str, count: usize) -> NormalizedPack {
    use fs_matdb_store::{CatalogPack, MaterialStore};
    let (pack, dir) = compiled_fixture(slug, count);
    let path = dir.join("material.db");
    let path = path.to_str().unwrap();
    let bytes = pack.to_bytes();
    {
        let store = MaterialStore::open(path).unwrap();
        store
            .ingest_bundle(&[CatalogPack::Properties(pack)])
            .unwrap();
        store.seal_corpus().unwrap();
    }
    let store = MaterialStore::open(path).unwrap();
    let CatalogPack::Properties(loaded) = store.load_catalog_pack(slug).unwrap() else {
        panic!("unexpected pack family for {slug}");
    };
    assert_eq!(loaded.to_bytes(), bytes);
    eprintln!("source={slug} store={path} claims={count}");
    loaded
}
fn axis(p: QueryPoint, name: &str, dims: Dims, value: f64) -> QueryPoint {
    p.with_quantity(name, QuantitySpec::dimensional(dims), value)
        .unwrap()
}
fn flags(values: &[(&str, f64)]) -> QueryPoint {
    values.iter().fold(QueryPoint::new(), |p, (name, value)| {
        axis(p, name, Dims::NONE, *value)
    })
}
fn temp(p: QueryPoint, axis: &str, value: f64) -> QueryPoint {
    p.with_quantity(
        axis,
        QuantitySpec::semantic(SemanticType::new(
            QuantityKind::AbsoluteTemperature,
            ValueForm::Static,
        )),
        value,
    )
    .unwrap()
}
fn key(name: &str, dims: Dims) -> PropertyKey {
    let spec = if name.contains("thermal-conductivity") {
        assert_eq!(dims, K);
        QuantitySpec::semantic(SemanticType::new(
            QuantityKind::ThermalConductivity,
            ValueForm::Static,
        ))
    } else {
        QuantitySpec::dimensional(dims)
    };
    PropertyKey::with_quantity(name, spec)
}
fn sample(pack: &NormalizedPack, name: &str, dims: Dims, point: &QueryPoint, expected: f64) -> f64 {
    let answer = pack
        .claims()
        .query_typed(&key(name, dims), point, SelectionPolicy::SingleClaimOnly)
        .unwrap_or_else(|e| panic!("{} {name}: {e:?}", pack.pack_id()));
    assert!((answer.evidence.value.value - expected).abs() <= 1e-11 * expected.abs().max(1e-6));
    assert_eq!(answer.evidence.value.dims, dims);
    assert_eq!(
        answer.evidence.value.uncertainty,
        UncertaintyModel::Unstated
    );
    assert!(answer.receipt.observation_backed);
    assert!(!answer.receipt.source_hashes.is_empty());
    pack.claims().verify_receipt(&answer.receipt).unwrap();
    answer.evidence.value.value
}
fn refuses(pack: &NormalizedPack, name: &str, dims: Dims, point: &QueryPoint) {
    assert!(
        pack.claims()
            .query_typed(&key(name, dims), point, SelectionPolicy::SingleClaimOnly)
            .is_err(),
        "{} must refuse {name}",
        pack.pack_id()
    );
}
fn silicone(grade: &str) -> QueryPoint {
    let p = flags(&[
        (&format!("source-grade-momentive-rtv{grade}"), 1.0),
        ("mix-resin-to-hardener-mass-ratio", 10.0),
        ("matched-kit-components", 1.0),
        ("source-test-temperature-known", 0.0),
        ("source-moisture-condition-known", 0.0),
        ("source-test-rate-known", 0.0),
        ("source-optical-wavelength-known", 0.0),
        ("thermochemical-calorie-conversion", 1.0),
    ]);
    temp(
        axis(p, "cure-time", SECOND, 3600.0),
        "cure-temperature",
        373.15,
    )
}

#[test]
fn g0_g3_cured_silicone_thermal_and_dielectric_data_keep_their_actual_cure() {
    for (grade, shore, index, epsilon, loss, resistivity) in [
        ("615", 44.0, 1.406, 2.7, 0.0006, 1.8e13),
        ("655", 45.0, 1.430, 2.69, 0.0004, 1.2e13),
    ] {
        let pack = compile(&format!("momentive-rtv{grade}-100c-cure-2021"), 11);
        let p = silicone(grade);
        sample(&pack, "tensile-strength", PA, &p, 65.0 * 9.80665 / 1e-4);
        sample(&pack, "tensile-elongation", Dims::NONE, &p, 1.2);
        sample(&pack, "hardness-shore-a", Dims::NONE, &p, shore);
        sample(&pack, "reported-cure-shrinkage", Dims::NONE, &p, 0.002);
        sample(&pack, "refractive-index", Dims::NONE, &p, index);
        sample(&pack, "thermal-conductivity", K, &p, 0.00045 * 4.184 / 0.01);
        sample(&pack, "specific-heat-capacity", CP, &p, 0.3 * 4.184 / 0.001);
        sample(&pack, "electrical-resistivity", OHM_M, &p, resistivity);
        let electrical = axis(
            axis(p.clone(), "frequency", HZ, 1000.0),
            "test-thickness",
            METRE,
            0.0019,
        );
        sample(
            &pack,
            "relative-permittivity",
            Dims::NONE,
            &electrical,
            epsilon,
        );
        sample(
            &pack,
            "dielectric-loss-tangent",
            Dims::NONE,
            &electrical,
            loss,
        );
        sample(&pack, "dielectric-strength", V_M, &electrical, 19.7e6);
        refuses(
            &pack,
            "relative-permittivity",
            Dims::NONE,
            &axis(electrical.clone(), "frequency", HZ, 100.0),
        );
        refuses(
            &pack,
            "dielectric-strength",
            V_M,
            &axis(electrical, "test-thickness", METRE, 0.001),
        );
        refuses(
            &pack,
            "thermal-conductivity",
            K,
            &axis(
                p.clone(),
                "thermochemical-calorie-conversion",
                Dims::NONE,
                0.0,
            ),
        );
        refuses(
            &pack,
            "specific-heat-capacity",
            CP,
            &temp(p.clone(), "cure-temperature", 298.15),
        );
        refuses(
            &pack,
            "tensile-strength",
            PA,
            &axis(p.clone(), "cure-time", SECOND, 7.0 * 86400.0),
        );
        refuses(
            &pack,
            "tensile-strength",
            PA,
            &axis(
                p.clone(),
                "mix-resin-to-hardener-mass-ratio",
                Dims::NONE,
                1.0,
            ),
        );
        refuses(
            &pack,
            "specific-heat-capacity",
            CP,
            &axis(p.clone(), "source-test-temperature-known", Dims::NONE, 1.0),
        );
        // Component-A specific gravity cannot silently provide cured density.
        refuses(&pack, "density", RHO, &p);
        refuses(&pack, "youngs-modulus", PA, &p);
        refuses(
            &pack,
            "thermal-conductivity",
            K,
            &silicone(if grade == "615" { "655" } else { "615" }),
        );
    }
}

#[test]
fn g0_g3_polypropylene_heat_capacity_does_not_promote_guideline_bounds_to_measurements() {
    let pack = compile("roechling-polystone-p-h-grey-extruded-2025", 9);
    let p = flags(&[
        ("source-grade-polystone-p-h-grey-extruded-2025", 1.0),
        ("source-extruded-product", 1.0),
        ("source-test-temperature-known", 0.0),
        ("source-moisture-condition-known", 0.0),
        ("source-test-rate-known", 0.0),
    ]);
    sample(&pack, "specific-heat-capacity", CP, &p, 1700.0);
    sample(&pack, "thermal-conductivity", K, &p, 0.20);
    sample(
        &pack,
        "density-strict-lower-guideline-bound",
        RHO,
        &p,
        900.0,
    );
    sample(
        &pack,
        "tensile-modulus-strict-lower-guideline-bound",
        PA,
        &p,
        1.5e9,
    );
    sample(
        &pack,
        "tensile-yield-strength-strict-lower-guideline-bound",
        PA,
        &p,
        30e6,
    );
    sample(
        &pack,
        "tensile-elongation-strict-lower-guideline-bound",
        Dims::NONE,
        &p,
        0.5,
    );
    sample(
        &pack,
        "notched-charpy-impact-strict-lower-guideline-bound",
        Dims([0, 1, -2, 0, 0, 0]),
        &p,
        6000.0,
    );
    sample(
        &pack,
        "water-absorption-strict-upper-guideline-bound",
        Dims::NONE,
        &p,
        0.001,
    );
    sample(
        &pack,
        "dielectric-loss-tangent",
        Dims::NONE,
        &axis(p.clone(), "frequency", HZ, 1e6),
        0.00019,
    );
    refuses(
        &pack,
        "dielectric-loss-tangent",
        Dims::NONE,
        &axis(p.clone(), "frequency", HZ, 1000.0),
    );
    refuses(
        &pack,
        "specific-heat-capacity",
        CP,
        &axis(p.clone(), "source-extruded-product", Dims::NONE, 0.0),
    );
    refuses(
        &pack,
        "thermal-conductivity",
        K,
        &axis(p.clone(), "source-test-temperature-known", Dims::NONE, 1.0),
    );
    for (name, dims) in [
        ("density", RHO),
        ("tensile-modulus", PA),
        ("tensile-yield-strength", PA),
    ] {
        refuses(&pack, name, dims, &p);
    }
}

#[test]
fn g0_g3_epdm_foam_forms_keep_declarations_separate_from_local_transport_references() {
    for (form, offset, limit, mu) in [
        ("tube", 0.0, 0.042, 4000.0),
        ("sheet", 0.003, 0.045, 3000.0),
    ] {
        let pack = compile(&format!("armacell-ht-armaflex-{form}-reference-2026"), 3);
        let p = flags(&[
            (&format!("source-grade-ht-armaflex-{form}"), 1.0),
            ("source-moisture-condition-known", 0.0),
            ("source-gas-pressure-known", 0.0),
            ("source-test-temperature-difference-known", 0.0),
            ("source-test-temperature-known", 0.0),
        ]);
        sample(
            &pack,
            "declared-thermal-conductivity-upper-limit",
            K,
            &temp(p.clone(), "mean-test-temperature", 313.15),
            limit,
        );
        sample(
            &pack,
            "vapour-diffusion-resistance-factor-lower-limit",
            Dims::NONE,
            &p,
            mu,
        );
        let reference = axis(
            axis(p.clone(), "engineering-reference-model", Dims::NONE, 1.0),
            "declared-conductivity-limit-as-local-model",
            Dims::NONE,
            1.0,
        );
        for celsius in [0.0, 20.0, 40.0, 60.0, 80.0, 100.0] {
            let polynomial =
                (36.92 + 0.125 * celsius + 0.0008 * (celsius - 30.0_f64).powi(2)) / 1000.0;
            sample(
                &pack,
                "thermal-conductivity",
                K,
                &temp(reference.clone(), "temperature", celsius + 273.15),
                polynomial + offset,
            );
        }
        // The stored local law is piecewise-linear, not the producer quadratic.
        sample(
            &pack,
            "thermal-conductivity",
            K,
            &temp(reference.clone(), "temperature", 303.15),
            (0.03950 + 0.04200) / 2.0 + offset,
        );
        refuses(
            &pack,
            "thermal-conductivity",
            K,
            &temp(p.clone(), "temperature", 313.15),
        );
        refuses(
            &pack,
            "thermal-conductivity",
            K,
            &temp(reference.clone(), "temperature", 373.16),
        );
        refuses(
            &pack,
            "thermal-conductivity",
            K,
            &temp(reference, "temperature", 273.14),
        );
        refuses(
            &pack,
            "declared-thermal-conductivity-upper-limit",
            K,
            &temp(p.clone(), "mean-test-temperature", 303.15),
        );
        refuses(&pack, "density", RHO, &p);
        refuses(&pack, "specific-heat-capacity", CP, &p);
    }
}

#[test]
fn reopened_slab_cards_keep_mechanical_and_thermal_moisture_states_separate() {
    use fs_conduction::interface::{ResistanceUncertainty, ThermalResistanceTerm};

    // Same 5 mm thickness, 100 cm² area and 1 K drop as the two assemblies.
    let heat = |pack: &NormalizedPack, p: &QueryPoint, k: f64, watts: f64| {
        let conductivity = sample(pack, "thermal-conductivity", K, p, k);
        let slab = ThermalResistanceTerm::slab(
            pack.pack_id(),
            0.005,
            conductivity,
            0.01,
            ResistanceUncertainty::Unstated,
            "Constant conductivity at the selected source state",
        )
        .unwrap();
        let actual = 1.0 / slab.value_k_per_w();
        eprintln!(
            "{} expected_W={watts} actual_W={actual} tol_W=1e-12",
            pack.pack_id()
        );
        assert!((actual - watts).abs() < 1e-12);
    };
    for (slug, grade, count, k, watts, modulus) in [
        (
            "ensinger-tecapet-white",
            "source-grade-tecapet-white",
            10,
            0.31,
            0.62,
            3.1e9,
        ),
        (
            "ensinger-tecaform-ah-natural",
            "source-grade-tecaform-ah-natural",
            10,
            0.39,
            0.78,
            2.8e9,
        ),
        (
            "plexiglas-gs-clear-reference",
            "source-grade-plexiglas-gs-0f00-233",
            8,
            0.19,
            0.38,
            3.3e9,
        ),
    ] {
        let pack = reopened(slug, count);
        let p = flags(&[(grade, 1.0), ("source-pressure-known", 0.0)]);
        let p = if slug == "plexiglas-gs-clear-reference" {
            temp(
                axis(p, "relative-humidity", Dims::NONE, 0.5),
                "temperature",
                296.15,
            )
        } else {
            let p = axis(p, "source-temperature-known", Dims::NONE, 0.0);
            axis(p, "source-moisture-condition-known", Dims::NONE, 0.0)
        };
        heat(&pack, &p, k, watts);
        let speed = |v| axis(p.clone(), "test-speed", Dims([1, 0, -1, 0, 0, 0]), v);
        sample(&pack, "tensile-modulus", PA, &speed(0.001 / 60.0), modulus);
        refuses(&pack, "tensile-modulus", PA, &speed(0.002 / 60.0));
    }
    for (grade, dry, conditioned, creep) in
        [("b3s", 3.5e9, 1.2e9, 1.1e9), ("a3k", 3.0e9, 1.1e9, 0.7e9)]
    {
        let pack = reopened(&format!("basf-ultramid-{grade}"), 5);
        let at = |code, kelvin| {
            temp(
                flags(&[
                    (&format!("source-grade-ultramid-{grade}"), 1.0),
                    ("source-pressure-known", 0.0),
                    ("source-moisture-condition", code),
                ]),
                "temperature",
                kelvin,
            )
        };
        let state = |code| at(code, 296.15);
        heat(&pack, &state(0.0), 0.33, 0.66);
        sample(&pack, "tensile-modulus", PA, &state(1.0), dry);
        sample(&pack, "tensile-modulus", PA, &state(2.0), conditioned);
        refuses(&pack, "tensile-modulus", PA, &at(2.0, 297.15));
        refuses(&pack, "tensile-modulus", PA, &state(1.5));
        refuses(&pack, "thermal-conductivity", K, &state(2.0));
        let hold = |code, t| {
            let p = axis(state(code), "source-strain-cap", Dims::NONE, 0.005);
            axis(p, "source-test-duration", SECOND, t)
        };
        sample(&pack, "tensile-creep-modulus", PA, &hold(2.0, 3.6e6), creep);
        refuses(&pack, "tensile-creep-modulus", PA, &hold(1.0, 3.6e6));
        refuses(&pack, "tensile-creep-modulus", PA, &hold(2.0, 3600.0));
    }
}

#[test]
fn reopened_printed_coupons_drive_three_point_bending() {
    use fs_alloc::{ArenaConfig, ArenaPool};
    use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
    use fs_solid::{Frame2d, Geometry, SectionModel, SolidError};

    // Static pin/roller beam. The tensile and flexural moduli enter separately.
    // No mass, shear correction or through-layer elastic law is inferred.
    let (span, width, h) = (0.064_f64, 0.010, 0.004_f64);
    for (resin, nozzle, bed, moduli) in [
        ("pla", 488.15, 333.15, [(2.3e9, 3.1e9), (2.4e9, 3.2e9)]),
        ("petg", 523.15, 353.15, [(1.5e9, 1.7e9), (1.6e9, 1.6e9)]),
    ] {
        let pack = reopened(&format!("prusament-{resin}-mk3-printed-2022"), 10);
        for (i, (axial, flexural)) in moduli.into_iter().enumerate() {
            let p = flags(&[
                (&format!("source-grade-prusament-{resin}"), 1.0),
                ("source-print-profile-mk3-slic3r140", 1.0),
                ("infill-fraction", 1.0),
                ("source-test-temperature-known", 0.0),
                ("source-moisture-condition-known", 0.0),
                ("source-test-rate-known", 0.0),
                ("source-postprocessing-known", 0.0),
            ]);
            let p = axis(p, "layer-height", METRE, 0.0002);
            let p = axis(p, "infill-print-speed", Dims([1, 0, -1, 0, 0, 0]), 0.2);
            let p = temp(
                temp(p, "bed-temperature", bed),
                "nozzle-temperature",
                nozzle,
            );
            let orientation = |v| axis(p.clone(), "print-orientation", Dims::NONE, v);
            refuses(&pack, "flexural-modulus", PA, &orientation(0.5));
            let p = orientation(i as f64);
            let et = sample(&pack, "tensile-modulus", PA, &p, axial);
            let ef = sample(&pack, "flexural-modulus", PA, &p, flexural);
            let mut frame = Frame2d::new(Geometry::Linear);
            let [a, mid, b] = [0.0, span / 2.0, span].map(|x| frame.add_node(x, 0.0));
            frame.fix(a, [true, true, false]);
            frame.fix(b, [false, true, false]);
            let section = || SectionModel::Elastic {
                ea: et * width * h,
                ei: ef * width * h.powi(3) / 12.0,
            };
            frame.add_element(a, mid, 3, 0.0, &section).unwrap();
            frame.add_element(mid, b, 3, 0.0, &section).unwrap();
            let mut load = vec![0.0; frame.ndof()];
            load[3 * mid + 1] = -1.0;
            let gate = CancelGate::new_clock_free();
            ArenaPool::new(ArenaConfig::default()).scope(|arena| {
                let key = StreamKey {
                    seed: 708,
                    kernel_id: 1,
                    tile: 0,
                    iteration: 0,
                };
                let cx = Cx::new(&gate, arena, key, Budget::INFINITE, ExecMode::Deterministic);
                frame.static_load_with_cx(&load, 1, &cx).unwrap();
                let actual = -frame.displacements()[3 * mid + 1];
                let expected = span.powi(3) / (4.0 * flexural * width * h.powi(3));
                eprintln!("{resin} orientation={i} P=1N expected_m={expected} actual_m={actual} tol_m=1e-12");
                assert!((actual - expected).abs() < 1e-12);
                assert!((frame.element_forces(0)[2].abs() - span / 4.0).abs() < 1e-12);
                let accepted = frame.displacements().to_vec();
                gate.request();
                assert!(matches!(
                    frame.static_load_with_cx(&load, 1, &cx),
                    Err(SolidError::Cancelled)
                ));
                assert_eq!(frame.displacements(), accepted);
            });
        }
    }
}

#[test]
fn reopened_printed_plates_reproduce_the_guarded_hot_plate_intervals() {
    // Baraboi et al., Table 4. The effective coefficient covers the tested
    // thickness and drop, including the interfaces between printed layers.
    let property = "effective-thermal-conductivity";
    for (slug, grade, nozzle, bed, flow, h, dt, rho, k, half_width, flux) in [
        (
            "bambu-pla-basic-a1-plate",
            "bambu-pla-basic",
            493.15,
            338.15,
            0.98,
            0.01019,
            10.21,
            1240.0,
            0.267,
            0.011,
            260.4,
        ),
        (
            "formfutura-petg-a1-plate",
            "formfutura-petg-refill",
            523.15,
            343.15,
            0.95,
            0.01014,
            9.77,
            1270.0,
            0.290,
            0.012,
            279.8,
        ),
    ] {
        let pack = reopened(slug, 2);
        let p = flags(&[
            (&format!("source-grade-{grade}"), 1.0),
            ("source-print-profile-a1-xy-cross-ply", 1.0),
            ("infill-fraction", 1.0),
            ("flow-ratio", flow),
            ("source-void-fraction-known", 0.0),
            ("source-test-temperature-known", 0.0),
            ("source-moisture-condition-known", 0.0),
            ("source-pressure-known", 0.0),
        ]);
        let p = axis(
            axis(p, "layer-height", METRE, 0.00012),
            "plate-thickness",
            METRE,
            h,
        );
        let p = temp(
            temp(p, "bed-temperature", bed),
            "nozzle-temperature",
            nozzle,
        );
        sample(&pack, "density", RHO, &p, rho);
        let p = p
            .with_quantity(
                "source-ghp-temperature-difference",
                QuantitySpec::semantic(SemanticType::new(
                    QuantityKind::TemperatureDifference,
                    ValueForm::Static,
                )),
                dt,
            )
            .unwrap();
        let direction = |v| axis(p.clone(), "source-ghp-through-thickness", Dims::NONE, v);
        refuses(&pack, property, K, &direction(0.0));
        refuses(&pack, "thermal-conductivity", K, &direction(1.0));
        let answer = pack
            .claims()
            .query_typed(
                &key(property, K),
                &direction(1.0),
                SelectionPolicy::SingleClaimOnly,
            )
            .unwrap();
        pack.claims().verify_receipt(&answer.receipt).unwrap();
        let measured = answer.evidence.value;
        assert_eq!(measured.value, k);
        assert_eq!(
            measured.uncertainty,
            UncertaintyModel::HalfWidth {
                half_width,
                confidence: 0.95
            }
        );
        let implied = flux * h / dt;
        eprintln!(
            "{slug} q_W_m2={flux} drop_K={dt} thickness_m={h} implied_k={implied} k={k} U={half_width}"
        );
        assert!((measured.value - implied).abs() <= half_width);
    }
}

/// A per-process sequence number for temporary names. `SystemTime` has only
/// microsecond resolution on macOS, so two tests that compiled the same input
/// in the same microsecond built the same path and one of them failed.
fn next_temp_seq() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}
