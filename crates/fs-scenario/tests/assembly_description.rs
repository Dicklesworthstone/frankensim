//! IRP M6.1-W1a: G0 schema/refusals, G3 rename, G5 unchanged IR pins.
//! All comparisons use exact bytes/identities or zero structural violations.
use fs_blake3::{ContentHash, hash_bytes};
use fs_qty::{Dims, QtyAny};
use fs_scenario::assembly::*;
use fs_scenario::{
    DatumFeature, EntityCatalog, EntityDeclaration, Environment, FrameId, GeometryFingerprint,
    InterfacePair, PlacementBasis, Scenario, Tolerance, ToleranceKind, ToleranceSource,
};

const B: AssemblyBudget = DEFAULT_ASSEMBLY_BUDGET;
const LENGTH: Dims = Dims([1, 0, 0, 0, 0, 0]);
const PRESSURE: Dims = Dims([-1, 1, -2, 0, 0, 0]);
const LEGACY: &str = concat!(
    "(scenario \"legacy-v1\" 7 (environment ",
    "(qty 0 1 0 -2 0 0) (qty 0 1 0 -2 0 0) (qty -9.80665 1 0 -2 0 0) ",
    "(qty 293.15 0 0 0 1 0) (qty 101325 -1 1 -2 0 0)) ",
    "(frames) (bcs) (cases) (combos) (ensembles) (contacts))"
);
fn hash(s: &str) -> ContentHash {
    hash_bytes(s.as_bytes())
}
fn measured() -> ToleranceSource {
    ToleranceSource::Measured {
        ledger_row: "test-fixture:measurement".into(),
        method: "test-fixture:calipers".into(),
    }
}
fn reconstructed() -> ToleranceSource {
    ToleranceSource::Reconstructed {
        ledger_row: "test-fixture:scan".into(),
        route: "test-fixture:calibrated-reconstruction".into(),
    }
}
fn bound() -> DimensionBound {
    DimensionBound {
        property: ParameterKey::new("coordinate", LENGTH),
        lower: QtyAny::new(-1e-4, LENGTH),
        upper: QtyAny::new(1e-4, LENGTH),
        source: reconstructed(),
    }
}
fn fixture() -> (Scenario, AssemblyInput) {
    let scenario = Scenario::new("test-fixture:all-kinds", 7, Environment::earth_lab());
    let mut catalog = EntityCatalog::new();
    let root = catalog
        .declare(EntityDeclaration::assembly("test-fixture:root"))
        .unwrap();
    let mut parts = Vec::new();
    let mut sides = Vec::new();
    for (index, kind) in [
        PartKind::String,
        PartKind::Shell,
        PartKind::Solid,
        PartKind::Duct,
        PartKind::Cavity,
        PartKind::ValvePattern,
        PartKind::DrivenBody,
    ]
    .into_iter()
    .enumerate()
    {
        let fingerprint =
            GeometryFingerprint::of_bytes(format!("test-fixture:geometry-{index}").as_bytes());
        let entity = catalog
            .declare(
                EntityDeclaration::part(root, &format!("test-fixture:part-{index}"))
                    .with_fingerprint(fingerprint),
            )
            .unwrap();
        sides.push(
            catalog
                .declare(EntityDeclaration::surface(entity, "test-fixture:surface"))
                .unwrap(),
        );
        catalog
            .declare_placement(
                entity,
                FrameId(0),
                if index == 0 {
                    PlacementBasis::AsBuilt {
                        registration_ref: hash("test-fixture:registration"),
                    }
                } else {
                    PlacementBasis::Nominal
                },
            )
            .unwrap();
        let geometry = if index % 2 == 0 {
            GeometrySource::Imported {
                fingerprint,
                representation: match index {
                    0 => Representation::Mesh,
                    2 => Representation::Nurbs,
                    4 => Representation::Sdf,
                    _ => Representation::Voxel,
                },
                ledger_row: "test-fixture:source".into(),
            }
        } else {
            GeometrySource::Parametric {
                generator: "test-fixture:generator".into(),
                params: vec![(
                    ParameterKey::new("length", LENGTH),
                    QtyAny::new(0.5, LENGTH),
                )],
            }
        };
        parts.push(PartDecl {
            entity,
            kind,
            geometry,
            materials: vec![MaterialRef {
                card: hash("test-fixture:material"),
                query_point: vec![(
                    ParameterKey::new("temperature", Dims([0, 0, 0, 1, 0, 0])),
                    QtyAny::new(293.15, Dims([0, 0, 0, 1, 0, 0])),
                )],
                frame: FrameId(0),
                layer: Some(0),
                unknown: vec![
                    UnknownProperty::Unknown {
                        property: ParameterKey::new("loss_factor", Dims::NONE),
                        bound: None,
                    },
                    UnknownProperty::Unknown {
                        property: ParameterKey::new("coordinate", LENGTH),
                        bound: Some(bound()),
                    },
                ],
            }],
            uncertainty: vec![bound()],
        });
    }
    let datum = catalog
        .declare_datum(
            parts[0].entity,
            "test-fixture:datum",
            DatumFeature::Plane,
            &[],
        )
        .unwrap();
    let secondary = catalog
        .declare_datum(
            parts[0].entity,
            "test-fixture:secondary",
            DatumFeature::Axis,
            &[datum],
        )
        .unwrap();
    catalog
        .declare_tolerance(Tolerance::new(
            parts[0].entity,
            ToleranceKind::Position,
            QtyAny::new(1e-4, LENGTH),
            vec![datum, secondary],
            measured(),
        ))
        .unwrap();
    catalog
        .declare_tolerance(Tolerance::new(
            parts[1].entity,
            ToleranceKind::Flatness,
            QtyAny::new(2e-4, LENGTH),
            vec![],
            reconstructed(),
        ))
        .unwrap();
    let mut interfaces = Vec::new();
    for (index, kind) in [
        InterfaceKind::PowerPort {
            schema: hash("test-fixture:port"),
        },
        InterfaceKind::Contact {
            law: hash("test-fixture:contact"),
        },
        InterfaceKind::Glue {
            law: hash("test-fixture:glue"),
        },
    ]
    .into_iter()
    .enumerate()
    {
        let pair = if index == 0 {
            InterfacePair::ordered(sides[index], sides[index + 1])
        } else {
            InterfacePair::unordered(sides[index], sides[index + 1])
        };
        let entity = catalog
            .declare(EntityDeclaration::interface(
                root,
                &format!("test-fixture:interface-{index}"),
                pair,
            ))
            .unwrap();
        interfaces.push(InterfaceDecl { entity, kind });
    }
    let path = ParameterPath {
        entity: parts[5].entity,
        parameter: ParameterKey::new("ToneHole.open_fraction", Dims::NONE),
    };
    let configurations = vec![
        ConfigurationState {
            name: "test-fixture:declared".into(),
            assignments: vec![(path.clone(), QtyAny::new(0.25, Dims::NONE))],
            provenance: StateProvenance::Declared {
                rationale: "synthetic schema fixture, not a specimen".into(),
            },
        },
        ConfigurationState {
            name: "test-fixture:measured".into(),
            assignments: vec![(path.clone(), QtyAny::new(0.5, Dims::NONE))],
            provenance: StateProvenance::PlayingMeasured {
                ledger_row: "test-fixture:player".into(),
            },
        },
        ConfigurationState {
            name: "test-fixture:speech".into(),
            assignments: vec![(path, QtyAny::new(1.0, Dims::NONE))],
            provenance: StateProvenance::SpeechImaging {
                ledger_row: "test-fixture:speech".into(),
                subject: "test-fixture:subject".into(),
                token: "test-fixture:vowel".into(),
                playing_envelope: None,
            },
        },
    ];
    let observers = vec![ObserverDecl {
        entity: root,
        frame: FrameId(0),
        quantity: ParameterKey::new("pressure", PRESSURE),
        position: [
            QtyAny::new(0.0, LENGTH),
            QtyAny::new(1.0, LENGTH),
            QtyAny::new(0.0, LENGTH),
        ],
    }];
    (
        scenario,
        AssemblyInput {
            root,
            catalog,
            parts,
            interfaces,
            configurations,
            observers,
            reference_state: Some(ReferenceState::Assembled),
        },
    )
}
fn event(test: &str) {
    println!(
        "{{\"bead\":\"frankensim-irp-v5-instrument-realism-pexfp.176\",\"test\":\"{test}\",\"tolerance\":0,\"violations\":0,\"verdict\":\"pass\"}}"
    );
}

#[test]
fn ad_001_round_trip_byte_stable() {
    let (s, input) = fixture();
    for state in [
        ReferenceState::Unloaded,
        ReferenceState::Strung,
        ReferenceState::Assembled,
        ReferenceState::Played,
    ] {
        let mut input = input.clone();
        input.reference_state = Some(state);
        let description = AssemblyDescription::new(&s, input, B).unwrap();
        let bytes = description.to_bytes(B).unwrap();
        let decoded = AssemblyDescription::from_bytes(&bytes, &s, B).unwrap();
        assert_eq!(description, decoded);
        assert_eq!(bytes, decoded.to_bytes(B).unwrap());
        assert_eq!(description.content_hash(B).unwrap(), hash_bytes(&bytes));
        assert_eq!(
            decoded.content_hash(B).unwrap(),
            description.content_hash(B).unwrap()
        );
        assert_eq!(decoded.input().parts.len(), 7);
        assert_eq!(decoded.input().interfaces.len(), 3);
        assert_eq!(decoded.input().catalog.tolerances().len(), 2);
    }
    event("ad_001_round_trip_byte_stable");
}
#[test]
fn ad_002_scenario_ir_pins_unmoved() {
    let old = fs_scenario::ir::parse_ir(LEGACY).unwrap();
    let before = fs_scenario::ir::write_ir(old.scenario());
    let expected =
        ContentHash::from_hex("f74494d0152c0587c611cdab5dcc2f96baca05bfe50fa13a18f4a64ada15bffc")
            .unwrap();
    assert_eq!(hash_bytes(before.as_bytes()), expected);
    let (_, input) = fixture();
    let (description, receipt) = AssemblyDescription::attach_to_ir(LEGACY, input, B).unwrap();
    assert_eq!(fs_scenario::ir::SCENARIO_IR_VERSION, 2);
    assert_eq!(description.scenario_ir_hash(), expected);
    assert_eq!(fs_scenario::ir::write_ir(old.scenario()), before);
    assert!(receipt.verifies(
        LEGACY.as_bytes(),
        before.as_bytes(),
        &description.to_bytes(B).unwrap()
    ));
    assert!(
        receipt
            .rules()
            .contains(&AssemblyAttachmentRule::AppendMoleZero)
    );
    let (_, input) = fixture();
    let (attached, current) = AssemblyDescription::attach_to_ir(&before, input, B).unwrap();
    assert_eq!(
        current.rules(),
        [
            AssemblyAttachmentRule::PreserveScenarioV2,
            AssemblyAttachmentRule::AttachAssemblyV2
        ]
    );
    assert!(current.verifies(
        before.as_bytes(),
        before.as_bytes(),
        &attached.to_bytes(B).unwrap()
    ));
    event("ad_002_scenario_ir_pins_unmoved");
}
#[test]
fn ad_003_binds_scenario_hash_and_refuses_mismatch() {
    let (s, input) = fixture();
    let a = AssemblyDescription::new(&s, input, B).unwrap();
    a.verify_scenario(&s).unwrap();
    let mut changed = s.clone();
    changed.seed += 1;
    assert!(matches!(
        a.verify_scenario(&changed),
        Err(AssemblyError::ScenarioHashMismatch { .. })
    ));
    assert!(matches!(
        AssemblyDescription::from_bytes(&a.to_bytes(B).unwrap(), &changed, B),
        Err(AssemblyError::ScenarioHashMismatch { .. })
    ));
    event("ad_003_binds_scenario_hash_and_refuses_mismatch");
}
#[test]
fn ad_004_unknown_material_property_is_explicit() {
    let (s, mut input) = fixture();
    let m = &input.parts[0].materials[0];
    assert!(matches!(
        m.unknown[0],
        UnknownProperty::Unknown { bound: None, .. }
    ));
    assert_eq!(
        m.require_known("loss_factor"),
        Err(AssemblyError::UnknownPropertyDefaulted {
            property: "loss_factor".into()
        })
    );
    // The refusal names the unknown as declared, whichever spelling asks.
    assert_eq!(
        m.require_known("loss-factor"),
        m.require_known("loss_factor")
    );
    m.require_known("density").unwrap();
    input.parts[0].materials[0].query_point.push((
        ParameterKey::new("loss_factor", Dims::NONE),
        QtyAny::new(0.01, Dims::NONE),
    ));
    assert_eq!(
        AssemblyDescription::new(&s, input, B).unwrap_err(),
        AssemblyError::UnknownPropertyDefaulted {
            property: "loss_factor".into()
        }
    );
    event("ad_004_unknown_material_property_is_explicit");
}
#[test]
fn ad_005_reference_state_required() {
    let (s, mut input) = fixture();
    input.reference_state = None;
    assert_eq!(
        AssemblyDescription::new(&s, input, B).unwrap_err(),
        AssemblyError::MissingReferenceState
    );
    event("ad_005_reference_state_required");
}
#[test]
fn ad_006_configuration_assignment_dims_checked() {
    let (s, mut input) = fixture();
    input.configurations[0].assignments[0].1 = QtyAny::new(1000.0, PRESSURE);
    assert_eq!(
        AssemblyDescription::new(&s, input, B).unwrap_err(),
        AssemblyError::DimensionMismatch {
            parameter: "ToneHole.open_fraction".into(),
            expected: Dims::NONE,
            found: PRESSURE
        }
    );
    event("ad_006_configuration_assignment_dims_checked");
}
#[test]
fn ad_007_budget_cap_and_cap_plus_one() {
    let (s, input) = fixture();
    let a = AssemblyDescription::new(&s, input.clone(), B).unwrap();
    let bytes = a.to_bytes(B).unwrap();
    let profiles = [
        (
            "parts",
            AssemblyBudget {
                max_parts: input.parts.len(),
                ..B
            },
        ),
        (
            "interfaces",
            AssemblyBudget {
                max_interfaces: input.interfaces.len(),
                ..B
            },
        ),
        (
            "configurations",
            AssemblyBudget {
                max_configurations: input.configurations.len(),
                ..B
            },
        ),
        (
            "assignments per state",
            AssemblyBudget {
                max_assignments_per_state: 1,
                ..B
            },
        ),
        (
            "wire bytes",
            AssemblyBudget {
                max_wire_bytes: bytes.len(),
                ..B
            },
        ),
    ];
    for (resource, at_cap) in profiles {
        let accepted = AssemblyDescription::new(&s, input.clone(), at_cap).unwrap();
        assert_eq!(accepted.to_bytes(at_cap).unwrap(), bytes);
        assert!(AssemblyDescription::from_bytes(&bytes, &s, at_cap).is_ok());
        let mut over = at_cap;
        match resource {
            "parts" => over.max_parts -= 1,
            "interfaces" => over.max_interfaces -= 1,
            "configurations" => over.max_configurations -= 1,
            "assignments per state" => over.max_assignments_per_state -= 1,
            _ => over.max_wire_bytes -= 1,
        }
        let cap = match resource {
            "parts" => over.max_parts,
            "interfaces" => over.max_interfaces,
            "configurations" => over.max_configurations,
            "assignments per state" => over.max_assignments_per_state,
            _ => over.max_wire_bytes,
        };
        assert_eq!(
            AssemblyDescription::new(&s, input.clone(), over).unwrap_err(),
            AssemblyError::BudgetExceeded { resource, cap }
        );
        assert_eq!(
            AssemblyDescription::from_bytes(&bytes, &s, over).unwrap_err(),
            AssemblyError::BudgetExceeded { resource, cap }
        );
    }
    event("ad_007_budget_cap_and_cap_plus_one");
}
#[test]
fn ad_008_rename_is_receipt_not_orphan() {
    let (s, mut input) = fixture();
    let path = input.configurations[0].assignments[0].0.clone();
    let before = input.catalog.receipt_root();
    input
        .catalog
        .rename(path.entity, "test-fixture:display-renamed")
        .unwrap();
    assert_ne!(before, input.catalog.receipt_root());
    assert!(input.catalog.verify_receipts());
    assert_eq!(path, input.configurations[0].assignments[0].0);
    assert_eq!(input.catalog.get(path.entity).unwrap().id(), path.entity);
    let a = AssemblyDescription::new(&s, input, B).unwrap();
    let back = AssemblyDescription::from_bytes(&a.to_bytes(B).unwrap(), &s, B).unwrap();
    assert_eq!(back.input().catalog, a.input().catalog);
    assert_eq!(back.input().configurations[0].assignments[0].0, path);
    event("ad_008_rename_is_receipt_not_orphan");
}
#[test]
fn ad_009_decode_refuses_trailing_and_unknown_version() {
    let (s, input) = fixture();
    let a = AssemblyDescription::new(&s, input, B).unwrap();
    let bytes = a.to_bytes(B).unwrap();
    let mut trailing = bytes.clone();
    trailing.push(0);
    assert_eq!(
        AssemblyDescription::from_bytes(&trailing, &s, B).unwrap_err(),
        AssemblyError::TrailingBytes
    );
    let mut wrong = bytes.clone();
    wrong[8..12].copy_from_slice(&99_u32.to_le_bytes());
    assert_eq!(
        AssemblyDescription::from_bytes(&wrong, &s, B).unwrap_err(),
        AssemblyError::UnknownVersion { found: 99 }
    );
    for end in [0, 7, 11, bytes.len() - 1] {
        assert!(matches!(
            AssemblyDescription::from_bytes(&bytes[..end], &s, B),
            Err(AssemblyError::Wire { .. })
        ));
    }
    event("ad_009_decode_refuses_trailing_and_unknown_version");
}
#[test]
fn ad_010_tolerance_authority_and_metadata_refusals() {
    for source in [
        ToleranceSource::Measured {
            ledger_row: String::new(),
            method: "calipers".into(),
        },
        ToleranceSource::Measured {
            ledger_row: "test-fixture:source".into(),
            method: String::new(),
        },
        ToleranceSource::Reconstructed {
            ledger_row: String::new(),
            route: "scan".into(),
        },
        ToleranceSource::Reconstructed {
            ledger_row: "test-fixture:source".into(),
            route: String::new(),
        },
    ] {
        let (s, mut input) = fixture();
        input.parts[0].uncertainty[0].source = source;
        assert!(matches!(
            AssemblyDescription::new(&s, input, B),
            Err(AssemblyError::Invalid { .. })
        ));
    }
    let (s, mut input) = fixture();
    input.parts[0].materials[0].frame = FrameId(99);
    assert!(matches!(
        AssemblyDescription::new(&s, input, B),
        Err(AssemblyError::Invalid { field: "frame", .. })
    ));
    let (s, mut input) = fixture();
    if let GeometrySource::Imported { fingerprint, .. } = &mut input.parts[0].geometry {
        *fingerprint = GeometryFingerprint::of_bytes(b"test-fixture:unrelated-chart");
    } else {
        panic!("fixture part must cite an imported chart");
    }
    assert!(matches!(
        AssemblyDescription::new(&s, input, B),
        Err(AssemblyError::Invalid {
            field: "geometry fingerprint",
            ..
        })
    ));
    let (s, mut input) = fixture();
    input.parts[0].uncertainty[0].upper.value = f64::NAN;
    assert!(matches!(
        AssemblyDescription::new(&s, input, B),
        Err(AssemblyError::Invalid {
            field: "quantity",
            ..
        })
    ));
    let (s, mut input) = fixture();
    let repeated = input.configurations[0].assignments[0].clone();
    input.configurations[0].assignments.push(repeated);
    assert!(matches!(
        AssemblyDescription::new(&s, input, B),
        Err(AssemblyError::Invalid {
            field: "assignment",
            ..
        })
    ));
    event("ad_010_tolerance_authority_and_metadata_refusals");
}

#[test]
fn ad_011_import_and_retirement_receipts_survive_round_trip() {
    use fs_scenario::entity::{
        Correspondence, ImportRevision, ImportScope, ImportedEntity, MatchBasis, RebindEvent,
    };
    let (s, mut input) = fixture();
    let f = GeometryFingerprint::of_bytes(b"test-fixture:import");
    let old = input
        .catalog
        .declare(EntityDeclaration::part(input.root, "test-fixture:import-old").with_fingerprint(f))
        .unwrap();
    let declaration =
        EntityDeclaration::part(input.root, "test-fixture:import-new").with_fingerprint(f);
    let new = declaration.identity();
    let revision = ImportRevision {
        label: "test-fixture:matching-fingerprint-import".into(),
        event: RebindEvent::Import,
        scope: ImportScope::Partial,
        entities: vec![ImportedEntity {
            declaration: declaration.clone(),
            correspondence: Correspondence::Auto,
        }],
    };
    input.catalog.apply_import(&revision).unwrap();
    assert!(!input.catalog.is_active(old));
    input.catalog.apply_import(&revision).unwrap();
    let changed = EntityDeclaration::part(input.root, "test-fixture:import-new")
        .with_fingerprint(GeometryFingerprint::of_bytes(b"test-fixture:changed"));
    input
        .catalog
        .apply_import(&ImportRevision {
            label: "test-fixture:changed-fingerprint-remesh".into(),
            event: RebindEvent::Remesh,
            scope: ImportScope::Partial,
            entities: vec![ImportedEntity {
                declaration: changed.clone(),
                correspondence: Correspondence::Auto,
            }],
        })
        .unwrap();
    let asserted = EntityDeclaration::part(input.root, "test-fixture:asserted");
    let last = asserted.identity();
    input
        .catalog
        .apply_import(&ImportRevision {
            label: "test-fixture:asserted-correspondence-migration".into(),
            event: RebindEvent::RevisionMigration,
            scope: ImportScope::Partial,
            entities: vec![ImportedEntity {
                declaration: asserted,
                correspondence: Correspondence::Asserted(changed.identity()),
            }],
        })
        .unwrap();
    input.catalog.retire_entity(last).unwrap();
    assert!(!input.catalog.is_active(new));
    for basis in [
        MatchBasis::GeometryFingerprint,
        MatchBasis::DeclaredPath,
        MatchBasis::Asserted,
        MatchBasis::Absent,
        MatchBasis::Unchanged,
    ] {
        assert!(input.catalog.receipts().iter().any(|r| r.basis() == basis));
    }
    let a = AssemblyDescription::new(&s, input, B).unwrap();
    let bytes = a.to_bytes(B).unwrap();
    let back = AssemblyDescription::from_bytes(&bytes, &s, B).unwrap();
    assert_eq!(back.input().catalog, a.input().catalog);
    assert_eq!(back.to_bytes(B).unwrap(), bytes);
    event("ad_011_import_and_retirement_receipts_survive_round_trip");
}

#[test]
fn ad_012_v1_migrates_to_v2_with_receipt_and_rebinds_performance_and_gestures() {
    use fs_scenario::assembly::{
        ASSEMBLY_DESCRIPTION_SCHEMA_VERSION, AssemblyMigrationRule,
        LEGACY_ASSEMBLY_DESCRIPTION_SCHEMA_VERSION,
    };
    use fs_scenario::gesture::{
        GestureEvent, GestureSchedule, GestureTarget, GestureTrack, GestureValue,
        rebind_migrated_aliases,
    };
    use fs_scenario::performance::{
        CommandBinding, ControlChoice, DynamicControl, DynamicsRow, DynamicsTable, ImportPolicy,
        NoteChart, NoteChartEntry, Performance, SmfLimits, VelocityBin, VelocityBins, import_smf,
    };

    assert_eq!(LEGACY_ASSEMBLY_DESCRIPTION_SCHEMA_VERSION, 1);
    assert_eq!(ASSEMBLY_DESCRIPTION_SCHEMA_VERSION, 2);

    let (s, input) = fixture();
    let v2 = AssemblyDescription::new(&s, input, B).unwrap();
    let v1_bytes = v2.to_legacy_v1_bytes(B).unwrap();
    let v2_bytes = v2.to_bytes(B).unwrap();
    assert_ne!(v1_bytes, v2_bytes);

    // Direct v2 decoder refuses predecessor v1 bytes with UnknownVersion { found: 1 }.
    assert_eq!(
        AssemblyDescription::from_bytes(&v1_bytes, &s, B).unwrap_err(),
        AssemblyError::UnknownVersion { found: 1 }
    );

    // Explicit v1 -> v2 migration succeeds with an immutable receipt and canonical v2 bytes.
    let migrated = AssemblyDescription::migrate_v1(&v1_bytes, &s, B).unwrap();
    assert_eq!(migrated.description, v2);
    assert_eq!(migrated.description.to_bytes(B).unwrap(), v2_bytes);
    assert_eq!(migrated.receipt.source_version(), 1);
    assert_eq!(migrated.receipt.target_version(), 2);
    assert_eq!(
        migrated.receipt.rule(),
        AssemblyMigrationRule::PromoteV1ToV2WithExtensionChannel
    );
    assert!(migrated.receipt.verifies(&v1_bytes, &v2_bytes));
    assert!(!migrated.receipt.verifies(&v2_bytes, &v2_bytes));

    // Re-binding a v1-bound Performance onto the migrated v2 description records old & new hashes.
    let param_path = v2.input().configurations[0].assignments[0].0.clone();
    let pa = Dims([-1, 1, -2, 0, 0, 0]);
    let cmd_path = ParameterPath {
        entity: v2.input().root,
        parameter: ParameterKey::new("player_pressure", pa),
    };
    let source = hash_bytes(b"test-fixture:chart-v1");
    // Minimal valid SMF format-0 with tempo + 1 note on/off on ch 0 note 60 vel 80.
    let smf: Vec<u8> = vec![
        b'M', b'T', b'h', b'd', 0, 0, 0, 6, 0, 0, 0, 1, 0, 96, // header: 96 tpq
        b'M', b'T', b'r', b'k', 0, 0, 0, 19, // track length 19
        0x00, 0xFF, 0x51, 0x03, 0x07, 0xA1, 0x20, // 500_000 us/quarter
        0x00, 0x90, 60, 80, // note on ch0 note 60 vel 80
        0x60, 0x80, 60, 0, // note off after 96 ticks
        0x00, 0xFF, 0x2F, 0x00, // end of track
    ];
    let policy = ImportPolicy {
        chart: NoteChart {
            source,
            entries: vec![NoteChartEntry {
                channel: 0,
                note: 60,
                configuration: v2.input().configurations[0].name.clone(),
            }],
        },
        velocities: VelocityBins {
            source,
            bins: vec![VelocityBin {
                first: 1,
                last: 127,
                marking: "mf".into(),
            }],
        },
        bindings: vec![CommandBinding {
            path: cmd_path.clone(),
            track_id: "blow".into(),
            target: GestureTarget::BlowingPressure,
            initial: GestureValue::PressurePa(0.0),
        }],
        controllers: vec![],
        control_rate_hz: 100,
        initial_tempo_us: None,
        observation_prior: hash_bytes(b"test-fixture:prior"),
    };
    let table = DynamicsTable {
        source,
        rows: vec![DynamicsRow {
            marking: "mf".into(),
            controls: vec![DynamicControl {
                target: cmd_path,
                domain: (QtyAny::new(1000.0, pa), QtyAny::new(3000.0, pa)),
                choice: ControlChoice::Fixed {
                    value: QtyAny::new(2000.0, pa),
                    source,
                },
            }],
        }],
    };
    let limits = SmfLimits {
        max_input_bytes: 4096,
        max_tracks: 4,
        max_events: 32,
        max_control_ticks: 100_000,
    };
    let v2_perf = import_smf(&smf, &migrated.description, &policy, &table, limits).unwrap();
    // Simulate a committed performance whose description slot held the v1 hash:
    let mut v1_perf_bytes = v2_perf.to_bytes();
    v1_perf_bytes[11..43].copy_from_slice(migrated.receipt.old_hash().as_bytes());
    // Decoding directly against v2 refuses description hash mismatch:
    assert!(
        Performance::from_bytes(&v1_perf_bytes, &migrated.description, &policy, &table, limits)
            .is_err()
    );
    // Re-binding through the migration receipt succeeds and binds old & new hashes:
    let (rebound, perf_rcpt) = Performance::from_v1_bytes_and_rebind(
        &v1_perf_bytes,
        &migrated.receipt,
        &migrated.description,
        &policy,
        &table,
        limits,
    )
    .unwrap();
    assert!(perf_rcpt.verifies(&v1_perf_bytes, &rebound.to_bytes(), &migrated.receipt));
    assert_eq!(rebound.description_hash(), migrated.receipt.new_hash());
    assert_eq!(rebound.to_bytes(), v2_perf.to_bytes());

    // Re-binding a GestureSchedule against the migrated v2 description records both hashes.
    let sched = GestureSchedule::try_new_v2(
        100,
        vec![GestureTrack {
            id: "control".into(),
            target: GestureTarget::Parameter(param_path.clone()),
            initial: GestureValue::Fraction(0.5),
            events: vec![GestureEvent {
                time_s: 0.1,
                value: GestureValue::Fraction(1.0),
                transition_s: 0.0,
            }],
        }],
    )
    .unwrap();
    let (resolved, sched_rcpt) =
        rebind_migrated_aliases(&sched, &migrated.receipt, &migrated.description).unwrap();
    assert_eq!(sched_rcpt.old_description_hash, migrated.receipt.old_hash());
    assert_eq!(sched_rcpt.new_description_hash, migrated.receipt.new_hash());
    assert_eq!(resolved.description_hash(), migrated.receipt.new_hash());
    event("ad_012_v1_migrates_to_v2_with_receipt_and_rebinds_performance_and_gestures");
}

#[test]
fn ad_013_v2_draft_promotion_round_trips_and_refuses_unknown_sections() {
    use fs_scenario::assembly::draft::{
        DraftAssemblyInput, DraftEnvironment, DraftGeometrySource, DraftPartDecl, DraftPartKind,
        FidelityErrorBudget, FidelityPolicy, FidelityRung, PhysicsDomain, PrimitiveShape,
        StepPolicy, TimePlan, TimeScheme,
    };
    use std::collections::BTreeSet;

    let (s, base_input) = fixture();
    let mut catalog = EntityCatalog::new();
    let root = catalog
        .declare(EntityDeclaration::assembly("test-fixture:v2-promoted"))
        .unwrap();
    let part = catalog
        .declare(EntityDeclaration::part(root, "test-fixture:block"))
        .unwrap();
    let draft_input = DraftAssemblyInput {
        name: "promoted-block".into(),
        root,
        catalog,
        reference_state: Some(ReferenceState::Assembled),
        environment: DraftEnvironment::earth_lab_air(),
        time_plan: TimePlan {
            horizon: QtyAny::new(1.0, Dims([0, 0, 1, 0, 0, 0])),
            step_policy: StepPolicy::Fixed {
                dt: QtyAny::new(1.0e-3, Dims([0, 0, 1, 0, 0, 0])),
            },
            default_sample_rate: QtyAny::new(1_000.0, Dims([0, 0, -1, 0, 0, 0])),
            scheme: TimeScheme::Explicit,
        },
        parts: vec![DraftPartDecl {
            name: "block".into(),
            entity: part,
            kind: DraftPartKind::RigidBody,
            geometry: DraftGeometrySource::Primitive(PrimitiveShape::Box {
                lx: QtyAny::new(0.1, Dims([1, 0, 0, 0, 0, 0])),
                ly: QtyAny::new(0.1, Dims([1, 0, 0, 0, 0, 0])),
                lz: QtyAny::new(0.1, Dims([1, 0, 0, 0, 0, 0])),
            }),
            materials: vec![],
            physics: BTreeSet::from([PhysicsDomain::Mechanics]),
            fidelity: FidelityPolicy {
                rungs: vec![FidelityRung::Lumped],
                error_budget: FidelityErrorBudget {
                    relative_tol: 1.0e-4,
                    absolute_tol: QtyAny::new(1.0e-6, Dims([1, 0, 0, 0, 0, 0])),
                    max_work_units: Some(10_000),
                },
            },
            uncertainty: vec![],
            initial: None,
            nuclear_data: None,
            gravcomp: None,
        }],
        joints: vec![],
        gear_meshes: vec![],
        interfaces: vec![],
        sources: vec![],
        controllers: vec![],
        probes: vec![],
    };

    let promoted = AssemblyDescription::from_draft(&s, draft_input.clone(), B).unwrap();
    assert_eq!(promoted.draft(), Some(&draft_input));
    // Cannot downgrade a draft-bearing v2 artifact into legacy v1 bytes:
    assert!(promoted.to_legacy_v1_bytes(B).is_err());

    // Canonical v2 wire round-trip is byte-stable.
    let bytes = promoted.to_bytes(B).unwrap();
    let decoded = AssemblyDescription::from_bytes(&bytes, &s, B).unwrap();
    assert_eq!(decoded, promoted);
    assert_eq!(decoded.to_bytes(B).unwrap(), bytes);

    // Unknown named extension section is explicitly refused by name.
    let base = AssemblyDescription::new(&s, base_input, B).unwrap();
    let mut with_unknown = base.to_bytes(B).unwrap();
    // Base ends with section_count = 0u64 (8 zero bytes). Replace with section_count = 1
    // and append a framed unknown section named "future-quantum-field".
    let n = with_unknown.len();
    assert_eq!(&with_unknown[n - 8..], &0u64.to_le_bytes());
    with_unknown[n - 8..].copy_from_slice(&1u64.to_le_bytes());
    let sec_name = b"future-quantum-field";
    with_unknown.extend_from_slice(&(sec_name.len() as u64).to_le_bytes());
    with_unknown.extend_from_slice(sec_name);
    with_unknown.extend_from_slice(&4u64.to_le_bytes());
    with_unknown.extend_from_slice(&[1, 2, 3, 4]);
    assert_eq!(
        AssemblyDescription::from_bytes(&with_unknown, &s, B).unwrap_err(),
        AssemblyError::UnknownSection {
            name: "future-quantum-field".into()
        }
    );
    event("ad_013_v2_draft_promotion_round_trips_and_refuses_unknown_sections");
}

#[test]
fn ad_014_v2_draft_nuclear_extension_round_trip_and_refusals() {
    use fs_scenario::SECTION_DRAFT_NUCLEAR;
    use fs_scenario::assembly::draft::{
        DraftAssembly, DraftAssemblyInput, DraftEnvironment, DraftGeometrySource,
        DraftInitialState, DraftPartDecl, DraftPartKind, FidelityErrorBudget, FidelityPolicy,
        FidelityRung, PhysicsDomain, PrimitiveShape, StepPolicy, TimePlan, TimeScheme,
    };
    use std::collections::BTreeSet;

    let (s, base_input) = fixture();
    let card_hash = base_input.parts[0].materials[0].card;
    let mut catalog = EntityCatalog::new();
    let root = catalog
        .declare(EntityDeclaration::assembly("test-fixture:v2-nuclear"))
        .unwrap();
    let fuel = catalog
        .declare(EntityDeclaration::part(root, "test-fixture:fuel"))
        .unwrap();
    let len = Dims([1, 0, 0, 0, 0, 0]);
    let vel = Dims([1, 0, -1, 0, 0, 0]);
    let freq = Dims([0, 0, -1, 0, 0, 0]);
    let temp = Dims([0, 0, 0, 1, 0, 0]);
    let power = Dims([2, 1, -3, 0, 0, 0]);

    let make_input = |physics: BTreeSet<PhysicsDomain>,
                      nuclear_data: Option<MaterialRef>,
                      fission_power: Option<QtyAny>| DraftAssemblyInput {
        name: "fuel-pin".into(),
        root,
        catalog: catalog.clone(),
        reference_state: Some(ReferenceState::Unloaded),
        environment: DraftEnvironment::earth_lab_air(),
        time_plan: TimePlan {
            horizon: QtyAny::new(1.0, Dims([0, 0, 1, 0, 0, 0])),
            step_policy: StepPolicy::Fixed {
                dt: QtyAny::new(1.0e-2, Dims([0, 0, 1, 0, 0, 0])),
            },
            default_sample_rate: QtyAny::new(100.0, freq),
            scheme: TimeScheme::Explicit,
        },
        parts: vec![DraftPartDecl {
            name: "fuel".into(),
            entity: fuel,
            kind: DraftPartKind::Solid,
            geometry: DraftGeometrySource::Primitive(PrimitiveShape::Cylinder {
                radius: QtyAny::new(0.004, len),
                height: QtyAny::new(1.0, len),
            }),
            materials: vec![],
            physics,
            fidelity: FidelityPolicy {
                rungs: vec![FidelityRung::Lumped],
                error_budget: FidelityErrorBudget {
                    relative_tol: 1.0e-5,
                    absolute_tol: QtyAny::dimensionless(1.0e-12),
                    max_work_units: Some(100_000),
                },
            },
            uncertainty: vec![],
            initial: Some(DraftInitialState {
                position: [QtyAny::new(0.0, len); 3],
                orientation: [1.0, 0.0, 0.0, 0.0],
                linear_velocity: [QtyAny::new(0.0, vel); 3],
                angular_velocity: [QtyAny::new(0.0, freq); 3],
                temperature: Some(QtyAny::new(900.0, temp)),
                fission_power,
            }),
            nuclear_data,
            gravcomp: None,
        }],
        joints: vec![],
        gear_meshes: vec![],
        interfaces: vec![],
        sources: vec![],
        controllers: vec![],
        probes: vec![],
    };

    let nd_ref = MaterialRef {
        card: card_hash,
        query_point: vec![],
        frame: FrameId(0),
        layer: None,
        unknown: vec![],
    };

    // Valid nuclear draft round-trips via canonical v2 `draft-nuclear` extension section.
    let nuclear_input = make_input(
        BTreeSet::from([PhysicsDomain::Thermal, PhysicsDomain::Nuclear]),
        Some(nd_ref.clone()),
        Some(QtyAny::new(50_000.0, power)),
    );
    let promoted = AssemblyDescription::from_draft(&s, nuclear_input.clone(), B).unwrap();
    let bytes = promoted.to_bytes(B).unwrap();
    assert!(bytes.windows(SECTION_DRAFT_NUCLEAR.len()).any(|w| w == SECTION_DRAFT_NUCLEAR.as_bytes()));
    let decoded = AssemblyDescription::from_bytes(&bytes, &s, B).unwrap();
    assert_eq!(decoded, promoted);
    assert_eq!(decoded.draft(), Some(&nuclear_input));

    // Non-nuclear draft omits `draft-nuclear` and omits `None` fields from `Debug`.
    let plain_input = make_input(BTreeSet::from([PhysicsDomain::Thermal]), None, None);
    let plain_dbg = format!("{:?}", plain_input.parts[0]);
    assert!(!plain_dbg.contains("nuclear_data") && !plain_dbg.contains("fission_power"));
    let plain_bytes = AssemblyDescription::from_draft(&s, plain_input, B)
        .unwrap()
        .to_bytes(B)
        .unwrap();
    assert!(!plain_bytes.windows(SECTION_DRAFT_NUCLEAR.len()).any(|w| w == SECTION_DRAFT_NUCLEAR.as_bytes()));

    // Refusals: nuclear without card, card without nuclear, wrong dims / negative fission_power.
    let err_missing = DraftAssembly::admit(
        make_input(BTreeSet::from([PhysicsDomain::Thermal, PhysicsDomain::Nuclear]), None, None),
        &s,
    )
    .unwrap_err();
    assert!(err_missing.to_string().contains("nuclear-data"), "{err_missing}");

    let err_extra = DraftAssembly::admit(
        make_input(BTreeSet::from([PhysicsDomain::Thermal]), Some(nd_ref.clone()), None),
        &s,
    )
    .unwrap_err();
    assert!(err_extra.to_string().contains("nuclear-data"), "{err_extra}");

    let err_dims = DraftAssembly::admit(
        make_input(
            BTreeSet::from([PhysicsDomain::Thermal, PhysicsDomain::Nuclear]),
            Some(nd_ref.clone()),
            Some(QtyAny::new(50_000.0, Dims([2, 1, -2, 0, 0, 0]))),
        ),
        &s,
    )
    .unwrap_err();
    assert!(err_dims.to_string().contains("fission_power"), "{err_dims}");

    let err_neg = DraftAssembly::admit(
        make_input(
            BTreeSet::from([PhysicsDomain::Thermal, PhysicsDomain::Nuclear]),
            Some(nd_ref),
            Some(QtyAny::new(-1.0, power)),
        ),
        &s,
    )
    .unwrap_err();
    assert!(err_neg.to_string().contains("fission_power"), "{err_neg}");

    // Orphaned `draft-nuclear` without `draft-assembly` is refused.
    let base = AssemblyDescription::new(&s, base_input, B).unwrap();
    let mut orphan = base.to_bytes(B).unwrap();
    let n = orphan.len();
    orphan[n - 8..].copy_from_slice(&1u64.to_le_bytes());
    let sec = SECTION_DRAFT_NUCLEAR.as_bytes();
    orphan.extend_from_slice(&(sec.len() as u64).to_le_bytes());
    orphan.extend_from_slice(sec);
    orphan.extend_from_slice(&8u64.to_le_bytes());
    orphan.extend_from_slice(&0u64.to_le_bytes());
    assert!(AssemblyDescription::from_bytes(&orphan, &s, B).is_err());

    event("ad_014_v2_draft_nuclear_extension_round_trip_and_refusals");
}

#[test]
fn ad_015_v2_draft_aero_extension_round_trip_and_refusals() {
    use fs_scenario::{SECTION_DRAFT_AERO, SECTION_DRAFT_ASSEMBLY, SECTION_DRAFT_NUCLEAR};
    use fs_scenario::assembly::draft::{
        DraftAssembly, DraftAssemblyInput, DraftEnvironment, DraftGeometrySource, DraftPartDecl,
        DraftPartKind, FidelityErrorBudget, FidelityPolicy, FidelityRung, PhysicsDomain,
        PrimitiveShape, StepPolicy, TimePlan, TimeScheme,
    };
    use std::collections::BTreeSet;

    let (s, base_input) = fixture();
    let card_hash = base_input.parts[0].materials[0].card;
    let mut catalog = EntityCatalog::new();
    let root = catalog
        .declare(EntityDeclaration::assembly("test-fixture:v2-aero"))
        .unwrap();
    let wing = catalog
        .declare(EntityDeclaration::part(root, "test-fixture:wing"))
        .unwrap();
    let prop = catalog
        .declare(EntityDeclaration::part(root, "test-fixture:prop"))
        .unwrap();
    let len = Dims([1, 0, 0, 0, 0, 0]);
    let vel = Dims([1, 0, -1, 0, 0, 0]);
    let freq = Dims([0, 0, -1, 0, 0, 0]);
    let sec_ref = MaterialRef {
        card: card_hash,
        query_point: vec![],
        frame: FrameId(0),
        layer: None,
        unknown: vec![],
    };

    let planform_shape = PrimitiveShape::Planform {
        span: QtyAny::new(2.0, len),
        root_chord: QtyAny::new(0.25, len),
        tip_chord: QtyAny::new(0.15, len),
        sweep: QtyAny::new(0.1, Dims::NONE),
        dihedral: QtyAny::new(0.05, Dims::NONE),
        twist: QtyAny::new(-0.03, Dims::NONE),
        camber: QtyAny::dimensionless(0.02),
        section: sec_ref.clone(),
    };
    let rotor_shape = PrimitiveShape::Rotor {
        radius: QtyAny::new(0.5, len),
        hub_radius: QtyAny::new(0.1, len),
        blades: 2,
        chord: vec![
            (QtyAny::dimensionless(0.2), QtyAny::new(0.06, len)),
            (QtyAny::dimensionless(0.6), QtyAny::new(0.08, len)),
            (QtyAny::dimensionless(1.0), QtyAny::new(0.04, len)),
        ],
        twist: vec![
            (QtyAny::dimensionless(0.2), QtyAny::dimensionless(0.6)),
            (QtyAny::dimensionless(1.0), QtyAny::dimensionless(0.2)),
        ],
        section: sec_ref.clone(),
    };

    // Generator naming and exact derived geometry formulas.
    assert!(matches!(
        planform_shape.to_geometry_source(),
        GeometrySource::Parametric { ref generator, .. } if generator == "Primitive.Planform.draft.v1"
    ));
    assert!(matches!(
        rotor_shape.to_geometry_source(),
        GeometrySource::Parametric { ref generator, .. } if generator == "Primitive.Rotor.draft.v1"
    ));
    assert!((planform_shape.planform_area_m2().unwrap() - 0.4).abs() < 1e-14);
    assert!((planform_shape.planform_aspect_ratio().unwrap() - 10.0).abs() < 1e-14);
    let mac_expected = (2.0 / 3.0) * (0.25_f64 * 0.25 + 0.25 * 0.15 + 0.15 * 0.15) / 0.40;
    assert!((planform_shape.planform_mean_aerodynamic_chord_m().unwrap() - mac_expected).abs() < 1e-14);

    // Untapered unswept rectangular planform matches exact solid box mass and inertia.
    let rect_wing = PrimitiveShape::Planform {
        span: QtyAny::new(2.0, len),
        root_chord: QtyAny::new(0.2, len),
        tip_chord: QtyAny::new(0.2, len),
        sweep: QtyAny::dimensionless(0.0),
        dihedral: QtyAny::dimensionless(0.0),
        twist: QtyAny::dimensionless(0.0),
        camber: QtyAny::dimensionless(0.0),
        section: sec_ref.clone(),
    };
    let (m_box, com_box, i_box) = rect_wing.planform_mass_and_inertia_kg(160.0, 0.12, 1.0).unwrap();
    let t_box = 0.12 * 0.2;
    let m_ref = 160.0 * 2.0 * 0.2 * t_box;
    assert!((m_box - m_ref).abs() <= 1e-14 * m_ref);
    assert!((com_box[0] + 0.05).abs() <= 1e-15 && com_box[1] == 0.0 && com_box[2] == 0.0);
    assert!((i_box[0] - m_ref * (4.0 + t_box * t_box) / 12.0).abs() <= 1e-13);
    assert!((i_box[1] - m_ref * (0.04 + t_box * t_box) / 12.0).abs() <= 1e-13);
    assert!((i_box[2] - m_ref * (4.0 + 0.04) / 12.0).abs() <= 1e-13);

    // Constant-chord 2-blade rotor matches exact bar-plus-chord inertia about hub.
    let const_rotor = PrimitiveShape::Rotor {
        radius: QtyAny::new(0.5, len),
        hub_radius: QtyAny::new(0.0, len),
        blades: 2,
        chord: vec![(QtyAny::dimensionless(0.5), QtyAny::new(0.05, len))],
        twist: vec![(QtyAny::dimensionless(0.5), QtyAny::dimensionless(0.3))],
        section: sec_ref.clone(),
    };
    assert!((const_rotor.rotor_disk_area_m2().unwrap() - core::f64::consts::PI * 0.25).abs() < 1e-14);
    assert!((const_rotor.rotor_blade_area_m2().unwrap() - 0.05).abs() < 1e-14);
    let (mr, ir) = const_rotor.rotor_mass_and_inertia_kg(500.0, 0.12, 1.0).unwrap();
    let tr = 0.12 * 0.05;
    let mr_ref = 2.0 * 500.0 * 0.5 * 0.05 * tr;
    assert!((mr - mr_ref).abs() <= 1e-14 * mr_ref);
    assert!((ir[2] - mr_ref * (0.25 / 3.0 + 0.0025 / 12.0)).abs() <= 1e-13);

    let make_env = |wind: Option<[QtyAny; 3]>| {
        let mut e = DraftEnvironment::earth_lab_air();
        e.wind = wind;
        e
    };
    let aero_input = DraftAssemblyInput {
        name: "glider-and-prop".into(),
        root,
        catalog: catalog.clone(),
        reference_state: Some(ReferenceState::Unloaded),
        environment: make_env(Some([
            QtyAny::new(12.0, vel),
            QtyAny::new(-1.5, vel),
            QtyAny::new(0.25, vel),
        ])),
        time_plan: TimePlan {
            horizon: QtyAny::new(1.0, Dims([0, 0, 1, 0, 0, 0])),
            step_policy: StepPolicy::Fixed {
                dt: QtyAny::new(1.0e-2, Dims([0, 0, 1, 0, 0, 0])),
            },
            default_sample_rate: QtyAny::new(100.0, freq),
            scheme: TimeScheme::Explicit,
        },
        parts: vec![
            DraftPartDecl {
                name: "wing".into(),
                entity: wing,
                kind: DraftPartKind::Shell,
                geometry: DraftGeometrySource::Primitive(planform_shape.clone()),
                materials: vec![],
                physics: BTreeSet::from([PhysicsDomain::Mechanics, PhysicsDomain::Aerodynamics]),
                fidelity: FidelityPolicy {
                    rungs: vec![FidelityRung::BoundaryElement { panels: 12 }],
                    error_budget: FidelityErrorBudget {
                        relative_tol: 1.0e-5,
                        absolute_tol: QtyAny::dimensionless(1.0e-12),
                        max_work_units: Some(100_000),
                    },
                },
                uncertainty: vec![],
                initial: None,
                nuclear_data: None,
                gravcomp: None,
            },
            DraftPartDecl {
                name: "prop".into(),
                entity: prop,
                kind: DraftPartKind::RigidBody,
                geometry: DraftGeometrySource::Primitive(rotor_shape.clone()),
                materials: vec![],
                physics: BTreeSet::from([PhysicsDomain::Mechanics, PhysicsDomain::Aerodynamics]),
                fidelity: FidelityPolicy {
                    rungs: vec![FidelityRung::OneDField { cells: 8 }],
                    error_budget: FidelityErrorBudget {
                        relative_tol: 1.0e-5,
                        absolute_tol: QtyAny::dimensionless(1.0e-12),
                        max_work_units: Some(100_000),
                    },
                },
                uncertainty: vec![],
                initial: None,
                nuclear_data: None,
                gravcomp: None,
            },
        ],
        joints: vec![],
        gear_meshes: vec![],
        interfaces: vec![],
        sources: vec![],
        controllers: vec![],
        probes: vec![],
    };

    // Valid aero draft round-trips with sorted `draft-aero` before `draft-assembly`.
    let promoted = AssemblyDescription::from_draft(&s, aero_input.clone(), B).unwrap();
    let bytes = promoted.to_bytes(B).unwrap();
    let pos_aero = bytes
        .windows(SECTION_DRAFT_AERO.len())
        .position(|w| w == SECTION_DRAFT_AERO.as_bytes())
        .expect("draft-aero section present");
    let pos_asm = bytes
        .windows(SECTION_DRAFT_ASSEMBLY.len())
        .position(|w| w == SECTION_DRAFT_ASSEMBLY.as_bytes())
        .expect("draft-assembly section present");
    assert!(pos_aero < pos_asm, "draft-aero must sort before draft-assembly");
    let decoded = AssemblyDescription::from_bytes(&bytes, &s, B).unwrap();
    assert_eq!(decoded, promoted);
    assert_eq!(decoded.draft(), Some(&aero_input));

    // Combined aero + nuclear draft emits all three sorted sections and round-trips.
    let mut both = aero_input.clone();
    both.parts[0].physics.insert(PhysicsDomain::Nuclear);
    both.parts[0].nuclear_data = Some(sec_ref.clone());
    let both_desc = AssemblyDescription::from_draft(&s, both.clone(), B).unwrap();
    let both_bytes = both_desc.to_bytes(B).unwrap();
    let p_a = both_bytes.windows(SECTION_DRAFT_AERO.len()).position(|w| w == SECTION_DRAFT_AERO.as_bytes()).unwrap();
    let p_d = both_bytes.windows(SECTION_DRAFT_ASSEMBLY.len()).position(|w| w == SECTION_DRAFT_ASSEMBLY.as_bytes()).unwrap();
    let p_n = both_bytes.windows(SECTION_DRAFT_NUCLEAR.len()).position(|w| w == SECTION_DRAFT_NUCLEAR.as_bytes()).unwrap();
    assert!(p_a < p_d && p_d < p_n);
    assert_eq!(AssemblyDescription::from_bytes(&both_bytes, &s, B).unwrap().draft(), Some(&both));

    // Omitting `wind` omits `draft-aero` and omits `wind` from `DraftEnvironment`'s `Debug`.
    let mut no_wind = aero_input.clone();
    no_wind.environment.wind = None;
    assert!(!format!("{:?}", no_wind.environment).contains("wind"));
    let no_wind_bytes = AssemblyDescription::from_draft(&s, no_wind, B)
        .unwrap()
        .to_bytes(B)
        .unwrap();
    assert!(!no_wind_bytes
        .windows(SECTION_DRAFT_AERO.len())
        .any(|w| w == SECTION_DRAFT_AERO.as_bytes()));

    // Refusals: non-positive span, hub_radius >= radius, unsorted rotor stations, wrong wind dims.
    let mut bad_span = aero_input.clone();
    if let DraftGeometrySource::Primitive(PrimitiveShape::Planform { ref mut span, .. }) = bad_span.parts[0].geometry {
        *span = QtyAny::new(0.0, len);
    }
    let e_span = DraftAssembly::admit(bad_span, &s).unwrap_err();
    assert!(e_span.to_string().contains("planform.span"), "{e_span}");

    let mut bad_hub = aero_input.clone();
    if let DraftGeometrySource::Primitive(PrimitiveShape::Rotor { ref mut hub_radius, .. }) = bad_hub.parts[1].geometry {
        *hub_radius = QtyAny::new(0.5, len);
    }
    let e_hub = DraftAssembly::admit(bad_hub, &s).unwrap_err();
    assert!(e_hub.to_string().contains("rotor.hub_radius"), "{e_hub}");

    let mut bad_order = aero_input.clone();
    if let DraftGeometrySource::Primitive(PrimitiveShape::Rotor { ref mut chord, .. }) = bad_order.parts[1].geometry {
        chord.swap(0, 1);
    }
    let e_order = DraftAssembly::admit(bad_order, &s).unwrap_err();
    assert!(e_order.to_string().contains("rotor.chord"), "{e_order}");

    let mut bad_wind = aero_input;
    bad_wind.environment.wind = Some([QtyAny::new(5.0, len), QtyAny::new(0.0, vel), QtyAny::new(0.0, vel)]);
    let e_wind = DraftAssembly::admit(bad_wind, &s).unwrap_err();
    assert!(e_wind.to_string().contains("environment.wind[0]"), "{e_wind}");

    // Orphaned `draft-aero` without `draft-assembly` is refused.
    let base = AssemblyDescription::new(&s, base_input, B).unwrap();
    let mut orphan = base.to_bytes(B).unwrap();
    let n = orphan.len();
    orphan[n - 8..].copy_from_slice(&1u64.to_le_bytes());
    let sec = SECTION_DRAFT_AERO.as_bytes();
    orphan.extend_from_slice(&(sec.len() as u64).to_le_bytes());
    orphan.extend_from_slice(sec);
    orphan.extend_from_slice(&1u64.to_le_bytes());
    orphan.push(0);
    assert!(AssemblyDescription::from_bytes(&orphan, &s, B).is_err());

    // Orphaned `draft-mechanics` without `draft-assembly` is refused.
    let mut orphan_mech = base.to_bytes(B).unwrap();
    let nm = orphan_mech.len();
    orphan_mech[nm - 8..].copy_from_slice(&1u64.to_le_bytes());
    let msec = fs_scenario::SECTION_DRAFT_MECHANICS.as_bytes();
    orphan_mech.extend_from_slice(&(msec.len() as u64).to_le_bytes());
    orphan_mech.extend_from_slice(msec);
    orphan_mech.extend_from_slice(&16u64.to_le_bytes());
    orphan_mech.extend_from_slice(&[0u8; 16]);
    assert!(AssemblyDescription::from_bytes(&orphan_mech, &s, B).is_err());

    event("ad_015_v2_draft_aero_extension_round_trip_and_refusals");
}
