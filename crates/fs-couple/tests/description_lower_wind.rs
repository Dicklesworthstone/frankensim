//! G0/G5 tests for lowering a measured woodwind AssemblyDescription into
//! `frankensim-reed-performance-v1` (IRP M6.1-W1c, bead pexfp.178).
//!
//! Consumes the committed Taillard & Sanchez (2016) Buffet Prestige bore and
//! tone-hole tables, Moers & Kergomard (2011) normal fingering chart, Greenham
//! (2003) / BC1131 R13 undercut and pad tables, and Chatziioannou & van
//! Walstijn (2009) reed parameters — zero hardcoded bore stations.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use fs_blake3::hash_bytes;
use fs_couple::description::lower::{
    LoweringError, LoweringLimitation, PerformanceRef, REED_PERFORMANCE_LEGACY_MAX_SEGMENTS,
    REED_PERFORMANCE_MAX_SEGMENTS, WindAmbientSpec, WindBaffledOutletSpec, WindObserverLaw,
    WindTermination, to_reed_performance,
};
use fs_couple::description::{
    ClaimDomain, DescriptionModel, DynamicsEnvelope, ModuleDomain, RegistryClaim, ValidityError,
};
use fs_couple::material_assembly::MaterialSource;
use fs_couple::pcm_wav::observation::PressureRenderer;
use fs_couple::render::schedule::reed::ReedPerformance;
use fs_couple::selector::RegistrySnapshot;
use fs_duct::LossModel;
use fs_evidence::ValidityDomain;
use fs_matdb::{
    ClaimSet, InterpolationPolicy, MaterialCard, MaterialStateId, PropertyClaim, PropertyKey,
    PropertyValue, Provenance, QueryPoint, UncertaintyModel,
};
use fs_material::gas::{GasSpec, GasState};
use fs_material::state_point::MaterialPropertySelection;
use fs_qty::{Dims, QtyAny};
use fs_scenario::assembly::{
    AssemblyDescription, AssemblyInput, ConfigurationState, DEFAULT_ASSEMBLY_BUDGET,
    DimensionBound, GeometrySource, MaterialRef, ObserverDecl, ParameterKey, ParameterPath,
    PartDecl, PartKind, ReferenceState, StateProvenance, UnknownProperty,
};
use fs_scenario::entity::ToleranceSource;
use fs_scenario::gesture::{GestureEvent, GestureSchedule, GestureTarget, GestureTrack, GestureValue};
use fs_scenario::{EntityCatalog, EntityDeclaration, EntityId, Environment, Scenario, WORLD};

const M: Dims = Dims([1, 0, 0, 0, 0, 0]);
const KG: Dims = Dims([0, 1, 0, 0, 0, 0]);
const S: Dims = Dims([0, 0, 1, 0, 0, 0]);
const PA: Dims = Dims([-1, 1, -2, 0, 0, 0]);
const N_M: Dims = Dims([0, 1, -2, 0, 0, 0]);
const DENSITY: Dims = Dims([-3, 1, 0, 0, 0, 0]);

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn q(name: &str, value: f64, dims: Dims) -> (ParameterKey, QtyAny) {
    (ParameterKey::new(name, dims), QtyAny::new(value, dims))
}

fn breath_gas() -> GasState {
    // 27 C, 101325 Pa, saturated air approximating the exhaled-breath bore state.
    GasState::try_new(&GasSpec::dry_air_ussa1976(), 300.15, 101_325.0).unwrap()
}

fn cane_material_card() -> MaterialCard {
    let mut claims = ClaimSet::new();
    for (name, dims, value) in [
        ("young_modulus", PA, 10.0e9),
        ("density", DENSITY, 550.0),
    ] {
        claims
            .insert_claim(PropertyClaim {
                key: PropertyKey::new(name, dims),
                value: PropertyValue::Scalar { value, dims },
                validity: ValidityDomain::unconstrained(),
                uncertainty: UncertaintyModel::Unstated,
                interpolation: InterpolationPolicy::ConstantWithinValidity,
                observations: vec![],
                provenance: Provenance {
                    source: "test-fixture:arundo-donax-dry-nominal".into(),
                    license: "CC0-1.0".into(),
                    artifact: None,
                },
            })
            .unwrap();
    }
    MaterialCard::assemble(
        MaterialStateId {
            chemistry: "arundo-donax:cane".into(),
            phase: "solid".into(),
            process: "seasoned-reed".into(),
            revision: 0,
        },
        claims,
        vec![],
    )
    .unwrap()
}

#[derive(Clone, Debug)]
enum ExpectedSegment {
    Cylinder { r: f64, len: f64 },
    Cone { r_in: f64, r_out: f64, len: f64 },
    Hole {
        hole_num: usize,
        hole_r: f64,
        chimney: f64,
        bore_r: f64,
    },
}

#[derive(Clone, Debug)]
struct ChartFingering {
    name: String,
    open_holes: BTreeSet<usize>,
}

struct ClarinetFixture {
    description: AssemblyDescription,
    observer: ObserverDecl,
    registry: RegistrySnapshot,
    card: MaterialCard,
    point: QueryPoint,
    expected_segments: Vec<ExpectedSegment>,
    fingerings: Vec<ChartFingering>,
    bell_entity: Option<EntityId>,
}

fn parse_tsv(path: &std::path::Path, expected_schema: &str) -> Vec<BTreeMap<String, String>> {
    let text = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
    let mut lines = text.lines().filter(|l| !l.trim().is_empty() && !l.starts_with('#'));
    if !expected_schema.is_empty() {
        let first = lines.next().expect("schema line");
        assert_eq!(first.trim(), expected_schema, "schema mismatch in {}", path.display());
    }
    let header: Vec<&str> = lines.next().expect("header line").split('\t').collect();
    let mut rows = Vec::new();
    for line in lines {
        let cols: Vec<&str> = line.split('\t').collect();
        let mut map = BTreeMap::new();
        for (h, c) in header.iter().zip(cols.iter()) {
            map.insert((*h).to_owned(), (*c).to_owned());
        }
        rows.push(map);
    }
    rows
}

fn interpolate_radius(knots: &[(f64, f64)], x: f64) -> f64 {
    for w in knots.windows(2) {
        let (xa, ra) = w[0];
        let (xb, rb) = w[1];
        if xa <= x && x <= xb {
            return ra + (rb - ra) * (x - xa) / (xb - xa);
        }
    }
    panic!("position {x} m outside bore stations");
}

fn build_clarinet_fixture(include_bell_radiation: bool) -> ClarinetFixture {
    let root_dir = repo_root();
    let geom_dir = root_dir.join("data/instruments/geometry/clarinet-buffet-prestige-1981-taillard2016");
    let desc_dir = root_dir.join("data/instruments/descriptions/clarinet");

    let dim_rows = parse_tsv(&geom_dir.join("dimensions.tsv"), "frankensim.specimen-dimensions.v1");
    let fingering_rows = parse_tsv(&geom_dir.join("fingerings.tsv"), "frankensim.specimen-fingerings.v1");
    let r13_hole_rows = parse_tsv(&desc_dir.join("r13-tone-holes.tsv"), "");
    let desc_rows = parse_tsv(&desc_dir.join("description.tsv"), "frankensim.wind-description.v1");

    let desc_kv: BTreeMap<String, String> = desc_rows
        .into_iter()
        .map(|r| (r["key"].clone(), r["value"].clone()))
        .collect();

    // Parse R13 undercut and pad diameters by hole index (Greenham 2003 / BC1131).
    let mut r13_pad: BTreeMap<usize, f64> = BTreeMap::new();
    let mut r13_undercut: BTreeMap<usize, f64> = BTreeMap::new();
    for row in r13_hole_rows {
        let h: usize = row["hole"].parse().unwrap();
        let pad: f64 = row["pad_diameter_m"].parse().unwrap();
        r13_pad.insert(h, pad);
        let code = row["clt051"].as_str();
        let frac = match code {
            "4/5" => 0.375,
            "5" | "5*" => 0.5,
            "4" => 0.25,
            "3" => 0.15,
            "2" => 0.10,
            _ => 0.0,
        };
        r13_undercut.insert(h, frac);
    }

    // Group dimensions by (part, feature) -> quantity -> value_si.
    let mut dims_map: BTreeMap<(String, String), BTreeMap<String, f64>> = BTreeMap::new();
    for row in dim_rows {
        if let Ok(val) = row["value_si"].parse::<f64>() {
            dims_map
                .entry((row["part"].clone(), row["feature"].clone()))
                .or_default()
                .insert(row["quantity"].clone(), val);
        }
    }

    // Mouthpiece Vandoren M30 exit cone + equivalent-volume cylinder + barrel pull.
    let mp_near = &dims_map[&("mouthpiece".into(), "exit-station-45mm".into())];
    let mp_exit = &dims_map[&("mouthpiece".into(), "exit-station-0mm".into())];
    let mp_vol = &dims_map[&("mouthpiece".into(), "vandoren-m30".into())];
    let cone_len = mp_exit["axial-position"] - mp_near["axial-position"];
    let r_in = mp_near["diameter"] / 2.0;
    let r_out = mp_exit["diameter"] / 2.0;
    let cone_vol = std::f64::consts::PI / 3.0 * cone_len * (r_in * r_in + r_in * r_out + r_out * r_out);
    let interior_vol = mp_vol["internal-volume"] - cone_vol;
    let l_eq = interior_vol / (std::f64::consts::PI * r_in * r_in);
    let barrel_pull: f64 = desc_kv["mouthpiece.barrel_pull_m"].parse().unwrap();

    // Bore stations (64 stations from Taillard & Sanchez 2016 Tableau 3).
    let mut knots: Vec<(f64, f64)> = dims_map
        .iter()
        .filter(|((part, feat), _)| part == "bore" && feat.starts_with("station-"))
        .map(|(_, qmap)| (qmap["axial-position"], qmap["diameter"] / 2.0))
        .collect();
    knots.sort_by(|a, b| a.0.total_cmp(&b.0));
    assert_eq!(knots.len(), 64, "expected 64 published Buffet Prestige bore stations");

    // 24 tone holes from Tableau 2.
    let mut holes: BTreeMap<usize, (f64, f64, f64)> = BTreeMap::new();
    for ((part, feat), qmap) in &dims_map {
        if part == "tone-holes" && feat.starts_with("hole-") {
            let idx: usize = feat.strip_prefix("hole-").unwrap().parse().unwrap();
            holes.insert(
                idx,
                (
                    qmap["axial-position"],
                    qmap["chimney-height"],
                    qmap["min-diameter"] / 2.0,
                ),
            );
        }
    }
    assert_eq!(holes.len(), 24, "expected 24 published Buffet Prestige tone holes");

    // Split bore stations at every tone-hole axial position without decimation.
    let mut points: Vec<(f64, f64, Vec<(usize, f64, f64)>)> = knots
        .iter()
        .map(|&(x, r)| (x, r, Vec::new()))
        .collect();
    for (&num, &(x, height, radius)) in &holes {
        if let Some(existing) = points.iter_mut().find(|(px, _, _)| (*px - x).abs() < 1.0e-9) {
            existing.2.push((num, height, radius));
        } else {
            let br = interpolate_radius(&knots, x);
            points.push((x, br, vec![(num, height, radius)]));
        }
    }
    points.sort_by(|a, b| a.0.total_cmp(&b.0));

    // Build expected segment list and corresponding AssemblyDescription parts.
    let mut expected_segments = Vec::new();
    expected_segments.push(ExpectedSegment::Cylinder { r: r_in, len: l_eq });
    expected_segments.push(ExpectedSegment::Cone {
        r_in,
        r_out,
        len: cone_len,
    });
    expected_segments.push(ExpectedSegment::Cylinder {
        r: r_out,
        len: barrel_pull,
    });

    for idx in 0..points.len() {
        let (x, bore_r, ref here) = points[idx];
        for &(num, height, radius) in here {
            expected_segments.push(ExpectedSegment::Hole {
                hole_num: num,
                hole_r: radius,
                chimney: height,
                bore_r,
            });
        }
        if idx + 1 < points.len() {
            let (nx, nr, _) = points[idx + 1];
            let len = nx - x;
            if (bore_r - nr).abs() <= 1.0e-12 {
                expected_segments.push(ExpectedSegment::Cylinder { r: bore_r, len });
            } else {
                expected_segments.push(ExpectedSegment::Cone {
                    r_in: bore_r,
                    r_out: nr,
                    len,
                });
            }
        }
    }
    assert_eq!(
        expected_segments.len(),
        113,
        "expected 113 un-decimated clarinet bore + tone-hole records"
    );

    let scenario = Scenario::new(
        "clarinet-buffet-prestige-taillard2016-r13",
        178,
        Environment::earth_lab(),
    );
    let mut catalog = EntityCatalog::new();
    let root = catalog
        .declare(EntityDeclaration::assembly("woodwind-reed-assembly"))
        .unwrap();

    let card = cane_material_card();
    let mut parts: Vec<PartDecl> = Vec::new();
    let mut hole_entities: BTreeMap<usize, EntityId> = BTreeMap::new();

    for (seg_idx, seg) in expected_segments.iter().enumerate() {
        let entity = catalog
            .declare(EntityDeclaration::part(root, &format!("duct-seg-{seg_idx:03}")))
            .unwrap();
        let (generator, mut params, uncertainty) = match *seg {
            ExpectedSegment::Cylinder { r, len } => {
                let mut p = vec![
                    q("radius", r, M),
                    q("length", len, M),
                    q("evanescent_relative_error", 1.0e-3, Dims::NONE),
                ];
                // Attach non-axisymmetric mouthpiece chamber detail on the first
                // equivalent-volume cylinder so lowering records it as a limitation.
                let unc = if seg_idx == 0 {
                    p.push(q("baffle_depth", 0.0042, M));
                    vec![DimensionBound {
                        property: ParameterKey::new("length", M),
                        lower: QtyAny::new(len - 0.0005, M),
                        upper: QtyAny::new(len + 0.0005, M),
                        source: ToleranceSource::Assumed {
                            rationale: "Vandoren M30 chamber volume 11.2 +- 0.2 cm^3 (Taillard 2016)".into(),
                        },
                    }]
                } else {
                    vec![]
                };
                ("cylinder.v1", p, unc)
            }
            ExpectedSegment::Cone { r_in, r_out, len } => (
                "cone.v1",
                vec![
                    q("inlet_radius", r_in, M),
                    q("outlet_radius", r_out, M),
                    q("length", len, M),
                    q("evanescent_relative_error", 1.0e-3, Dims::NONE),
                ],
                vec![],
            ),
            ExpectedSegment::Hole {
                hole_num,
                hole_r,
                chimney,
                bore_r,
            } => {
                hole_entities.insert(hole_num, entity);
                let mut p = vec![
                    q("hole_radius", hole_r, M),
                    q("bore_radius", bore_r, M),
                    q("chimney_height", chimney, M),
                    q("edge_radius", 0.0005, M),
                    q("open_fraction", 0.0, Dims::NONE),
                ];
                if let Some(&uf) = r13_undercut.get(&hole_num)
                    && uf > 0.0
                {
                    p.push(q("undercut_fraction", uf, Dims::NONE));
                }
                if let Some(&pad) = r13_pad.get(&hole_num)
                    && pad > 0.0
                {
                    p.push(q("pad_diameter", pad, M));
                    p.push(q("key_mass", 0.0045, KG));
                }
                ("tone-hole.v1", p, vec![])
            }
        };
        parts.push(PartDecl {
            entity,
            kind: PartKind::Duct,
            geometry: GeometrySource::Parametric {
                generator: generator.into(),
                params,
            },
            materials: vec![],
            uncertainty,
        });
    }

    // Optional bell circular opening (radius = 0.028 m from Tableau 3 bell rim).
    let bell_entity = if include_bell_radiation {
        let bell_r = knots.last().unwrap().1;
        let bell_ent = catalog
            .declare(EntityDeclaration::part(root, "bell-rim-opening"))
            .unwrap();
        parts.push(PartDecl {
            entity: bell_ent,
            kind: PartKind::Duct,
            geometry: GeometrySource::Parametric {
                generator: "circular-opening.v1".into(),
                params: vec![q("radius", bell_r, M)],
            },
            materials: vec![],
            uncertainty: vec![],
        });
        Some(bell_ent)
    } else {
        None
    };

    // Lumped reed part from Chatziioannou & van Walstijn (2009) Table 1 as committed in description.tsv.
    let rest_opening: f64 = desc_kv["reed.rest_opening_m"].parse().unwrap();
    let reed_width: f64 = desc_kv["reed.width_m"].parse().unwrap();
    let ka: f64 = desc_kv["reed.stiffness_per_area_pa_m"].parse().unwrap();
    let sr: f64 = desc_kv["reed.effective_area_m2"].parse().unwrap();
    let ma: f64 = desc_kv["reed.mass_per_area_kg_m2"].parse().unwrap();
    let g: f64 = desc_kv["reed.damping_rate_1_s"].parse().unwrap();
    let closing_pa = ka * rest_opening;
    let reed_k = ka * sr;
    let reed_m = ma * sr;
    let omega_r = (reed_k / reed_m).sqrt();
    let reed_zeta = g / (2.0 * omega_r);

    let reed_ent = catalog
        .declare(EntityDeclaration::part(root, "single-reed-valve"))
        .unwrap();
    parts.push(PartDecl {
        entity: reed_ent,
        kind: PartKind::ValvePattern,
        geometry: GeometrySource::Parametric {
            generator: "lumped-reed.v1".into(),
            params: vec![
                q("rest_opening", rest_opening, M),
                q("width", reed_width, M),
                q("closing_pressure", closing_pa, PA),
                q("attack", 0.02, S),
                q("mass", reed_m, KG),
                q("stiffness", reed_k, N_M),
                q("damping_ratio", reed_zeta, Dims::NONE),
                // Unlowered reed vamp map thickness parameter (must appear in receipt limitations).
                q("vamp_thickness_tip", 0.00011, M),
            ],
        },
        materials: vec![MaterialRef {
            card: card.content_hash(),
            query_point: vec![],
            frame: WORLD,
            layer: None,
            unknown: vec![UnknownProperty::Unknown {
                property: ParameterKey::new("wet_cane_loss_factor", Dims::NONE),
                bound: Some(DimensionBound {
                    property: ParameterKey::new("wet_cane_loss_factor", Dims::NONE),
                    lower: QtyAny::new(0.02, Dims::NONE),
                    upper: QtyAny::new(0.08, Dims::NONE),
                    source: ToleranceSource::Assumed {
                        rationale: "wet Arundo donax loss not measured on specimen (M8-W2a)".into(),
                    },
                }),
            }],
        }],
        uncertainty: vec![],
    });

    // Build all 21 ConfigurationStates from fingerings.tsv.
    let mut configurations = Vec::new();
    let mut fingerings = Vec::new();
    for row in fingering_rows {
        let name = row["fingering"].clone();
        let open_str = row["open_holes"].trim();
        let open_holes: BTreeSet<usize> = if open_str == "-" || open_str.is_empty() {
            BTreeSet::new()
        } else {
            open_str
                .split(',')
                .map(|tok| tok.trim().parse::<usize>().unwrap())
                .collect()
        };
        let assignments: Vec<(ParameterPath, QtyAny)> = hole_entities
            .iter()
            .map(|(&hnum, &ent)| {
                let frac = if open_holes.contains(&hnum) { 1.0 } else { 0.0 };
                (
                    ParameterPath {
                        entity: ent,
                        parameter: ParameterKey::new("open_fraction", Dims::NONE),
                    },
                    QtyAny::new(frac, Dims::NONE),
                )
            })
            .collect();
        configurations.push(ConfigurationState {
            name: name.clone(),
            assignments,
            provenance: StateProvenance::PlayingMeasured {
                ledger_row: "moers-kergomard-2011-normal-fingerings".into(),
            },
        });
        fingerings.push(ChartFingering { name, open_holes });
    }
    assert_eq!(fingerings.len(), 21, "expected 21 chart fingerings in fingerings.tsv");

    // Observer at (0, 0, 0.5) m (X-Obs1 baffled receiver placement).
    let observer = ObserverDecl {
        entity: root,
        frame: WORLD,
        quantity: ParameterKey::new("acoustic_pressure", PA),
        position: [
            QtyAny::new(0.0, M),
            QtyAny::new(0.0, M),
            QtyAny::new(0.5, M),
        ],
    };

    let input = AssemblyInput {
        root,
        catalog,
        parts,
        interfaces: vec![],
        configurations,
        observers: vec![observer.clone()],
        reference_state: Some(ReferenceState::Assembled),
    };
    let description =
        AssemblyDescription::new(&scenario, input, DEFAULT_ASSEMBLY_BUDGET).expect("valid assembly");
    let registry =
        RegistrySnapshot::parse(include_str!("../../../instrument-claims.json")).unwrap();

    ClarinetFixture {
        description,
        observer,
        registry,
        card,
        point: QueryPoint::new(),
        expected_segments,
        fingerings,
        bell_entity,
    }
}

impl ClarinetFixture {
    fn claim(&self, band_hz: (f64, f64)) -> ClaimDomain<'_> {
        let modules = self
            .description
            .input()
            .parts
            .iter()
            .map(|p| {
                let GeometrySource::Parametric { generator, .. } = &p.geometry else {
                    panic!("parametric");
                };
                let (model, image, qoi, domain) = match generator.as_str() {
                    "cylinder.v1" => (
                        DescriptionModel::CylindricalDuct {
                            loss: LossModel::Bessel,
                        },
                        "tmm",
                        "fingering-peak-cents",
                        ValidityDomain::unconstrained()
                            .with("frequency_hz", 0.0, 50_000.0)
                            .with("evanescent_relative_error", 0.0, 0.01)
                            .with("length_over_shock_distance", 0.0, 0.5),
                    ),
                    "cone.v1" => (
                        DescriptionModel::ConicalDuct {
                            loss: LossModel::Bessel,
                        },
                        "tmm",
                        "fingering-peak-cents",
                        ValidityDomain::unconstrained()
                            .with("frequency_hz", 0.0, 50_000.0)
                            .with("evanescent_relative_error", 0.0, 0.01)
                            .with("length_over_shock_distance", 0.0, 0.5),
                    ),
                    "tone-hole.v1" => (
                        DescriptionModel::CompactToneHole,
                        "tmm",
                        "fingering-peak-cents",
                        ValidityDomain::unconstrained()
                            .with("frequency_hz", 0.0, 50_000.0)
                            .with("edge_displacement_ratio", 0.0, 20.0),
                    ),
                    "circular-opening.v1" => (
                        DescriptionModel::CompactRadiation {
                            flange: fs_phs::MouthFlange::Flanged,
                        },
                        "phs-chain",
                        "td-oracle-agreement",
                        ValidityDomain::unconstrained()
                            .with("frequency_hz", 0.0, 50_000.0)
                            .with("ka", 0.0, 1.0),
                    ),
                    "lumped-reed.v1" => (
                        DescriptionModel::LumpedReed,
                        "char-line",
                        "quarter-wave-lock",
                        ValidityDomain::unconstrained()
                            .with("frequency_hz", 0.0, 50_000.0)
                            .with("mouth_pressure_pa", 0.0, 6000.0),
                    ),
                    other => panic!("unexpected generator {other}"),
                };
                ModuleDomain {
                    part: p.entity,
                    model,
                    claim: RegistryClaim {
                        filling: "wind-reed".into(),
                        image: image.into(),
                        qoi: qoi.into(),
                    },
                    domain,
                    materials: p
                        .materials
                        .iter()
                        .map(|_| MaterialSource {
                            card: &self.card,
                            point: &self.point,
                            selection: MaterialPropertySelection::SingleClaimOnly,
                        })
                        .collect(),
                }
            })
            .collect();

        ClaimDomain {
            band_hz,
            dynamics: DynamicsEnvelope {
                max_mouth_pressure_pa: 1800.0,
                max_bow_force_n: 0.0,
                max_pluck_force_n: 0.0,
                lowest_excitation_hz: 147.0,
                max_string_displacement_m: 0.0,
            },
            gas: breath_gas(),
            registry: &self.registry,
            modules,
        }
    }
}

fn default_performance(samples: u64, segment_cap: usize) -> PerformanceRef {
    let schedule = GestureSchedule::try_new(
        1000,
        vec![GestureTrack {
            id: "blow".into(),
            target: GestureTarget::BlowingPressure,
            initial: GestureValue::PressurePa(0.0),
            events: vec![GestureEvent {
                time_s: 0.01,
                transition_s: 0.02,
                value: GestureValue::PressurePa(1800.0),
            }],
        }],
    )
    .unwrap();
    PerformanceRef {
        sample_rate_hz: 48_000,
        samples,
        full_scale_pa: 20.0,
        ambient: WindAmbientSpec::GasPack(
            "breath-woodwind-exhaled-coltman1966-nederveen1969".into(),
        ),
        exterior: Some(WindAmbientSpec::MoistAir {
            temperature_k: 293.15,
            pressure_pa: 101_325.0,
            relative_humidity: 0.0,
        }),
        observer_law: Some(WindObserverLaw::Iso9613),
        termination: WindTermination::Flanged,
        baffled_outlet: WindBaffledOutletSpec {
            rings: 32,
            angles: 128,
            max_frequency_hz: 4800.0,
        },
        compile_max_visits: 600_000,
        compile_max_controls: 8192,
        schedule,
        segment_cap,
        declared_limitations: vec![LoweringLimitation {
            part: None,
            category: "specimen-closure",
            detail: "Taillard 2016 Buffet Prestige bore + Vandoren M30 equivalent-volume cylinder (u-mouthpiece-interior)".into(),
        }],
    }
}

#[derive(Debug, PartialEq)]
enum ParsedSeg {
    Cylinder(f64, f64),
    Cone(f64, f64, f64),
    Hole(f64, f64, f64, f64),
}

fn parse_lowered_segments(bytes: &[u8]) -> Vec<ParsedSeg> {
    let text = std::str::from_utf8(bytes).expect("utf-8");
    let mut lines = text.lines();
    let mut out = Vec::new();
    while let Some(line) = lines.next() {
        if let Some(rest) = line.strip_prefix("segments ") {
            let count: usize = rest.trim().parse().unwrap();
            for _ in 0..count {
                let seg_line = lines.next().expect("segment line");
                let toks: Vec<&str> = seg_line.split_ascii_whitespace().collect();
                match toks[0] {
                    "cylinder" => out.push(ParsedSeg::Cylinder(
                        toks[1].parse().unwrap(),
                        toks[2].parse().unwrap(),
                    )),
                    "cone" => out.push(ParsedSeg::Cone(
                        toks[1].parse().unwrap(),
                        toks[2].parse().unwrap(),
                        toks[3].parse().unwrap(),
                    )),
                    "hole" => out.push(ParsedSeg::Hole(
                        toks[1].parse().unwrap(),
                        toks[2].parse().unwrap(),
                        toks[3].parse().unwrap(),
                        toks[4].parse().unwrap(),
                    )),
                    other => panic!("unexpected segment record {other}"),
                }
            }
            break;
        }
    }
    out
}

fn build_synthetic_n_segment_fixture(n_segments: usize) -> (
    AssemblyDescription,
    ObserverDecl,
    RegistrySnapshot,
    MaterialCard,
    QueryPoint,
) {
    let scenario = Scenario::new("synthetic-segment-cap", 178, Environment::earth_lab());
    let mut catalog = EntityCatalog::new();
    let root = catalog
        .declare(EntityDeclaration::assembly("synthetic-duct-assembly"))
        .unwrap();
    let seg_len = 0.50 / (n_segments as f64);
    let mut parts = Vec::with_capacity(n_segments + 1);
    for i in 0..n_segments {
        let ent = catalog
            .declare(EntityDeclaration::part(root, &format!("cyl-{i:03}")))
            .unwrap();
        parts.push(PartDecl {
            entity: ent,
            kind: PartKind::Duct,
            geometry: GeometrySource::Parametric {
                generator: "cylinder.v1".into(),
                params: vec![
                    q("radius", 0.0074, M),
                    q("length", seg_len, M),
                    q("evanescent_relative_error", 1.0e-3, Dims::NONE),
                ],
            },
            materials: vec![],
            uncertainty: vec![],
        });
    }
    let card = cane_material_card();
    let reed_ent = catalog
        .declare(EntityDeclaration::part(root, "reed"))
        .unwrap();
    parts.push(PartDecl {
        entity: reed_ent,
        kind: PartKind::ValvePattern,
        geometry: GeometrySource::Parametric {
            generator: "lumped-reed.v1".into(),
            params: vec![
                q("rest_opening", 0.0004, M),
                q("width", 0.013, M),
                q("closing_pressure", 3464.0, PA),
                q("attack", 0.02, S),
                q("mass", 3.805e-6, KG),
                q("stiffness", 659.026, N_M),
                q("damping_ratio", 0.114, Dims::NONE),
            ],
        },
        materials: vec![MaterialRef {
            card: card.content_hash(),
            query_point: vec![],
            frame: WORLD,
            layer: None,
            unknown: vec![],
        }],
        uncertainty: vec![],
    });
    let observer = ObserverDecl {
        entity: root,
        frame: WORLD,
        quantity: ParameterKey::new("acoustic_pressure", PA),
        position: [QtyAny::new(0.0, M), QtyAny::new(0.0, M), QtyAny::new(0.5, M)],
    };
    let input = AssemblyInput {
        root,
        catalog,
        parts,
        interfaces: vec![],
        configurations: vec![ConfigurationState {
            name: "default".into(),
            assignments: vec![],
            provenance: StateProvenance::Declared {
                rationale: "synthetic cap test".into(),
            },
        }],
        observers: vec![observer.clone()],
        reference_state: Some(ReferenceState::Assembled),
    };
    let desc = AssemblyDescription::new(&scenario, input, DEFAULT_ASSEMBLY_BUDGET).unwrap();
    let registry =
        RegistrySnapshot::parse(include_str!("../../../instrument-claims.json")).unwrap();
    (desc, observer, registry, card, QueryPoint::new())
}

fn claim_for_synthetic<'a>(
    desc: &'a AssemblyDescription,
    registry: &'a RegistrySnapshot,
    card: &'a MaterialCard,
    point: &'a QueryPoint,
) -> ClaimDomain<'a> {
    let modules = desc
        .input()
        .parts
        .iter()
        .map(|p| {
            let (model, image, qoi, domain) = if p.kind == PartKind::ValvePattern {
                (
                    DescriptionModel::LumpedReed,
                    "char-line",
                    "quarter-wave-lock",
                    ValidityDomain::unconstrained()
                        .with("frequency_hz", 0.0, 50_000.0)
                        .with("mouth_pressure_pa", 0.0, 6000.0),
                )
            } else {
                (
                    DescriptionModel::CylindricalDuct {
                        loss: LossModel::Bessel,
                    },
                    "tmm",
                    "fingering-peak-cents",
                    ValidityDomain::unconstrained()
                        .with("frequency_hz", 0.0, 50_000.0)
                        .with("evanescent_relative_error", 0.0, 0.01)
                        .with("length_over_shock_distance", 0.0, 0.5),
                )
            };
            ModuleDomain {
                part: p.entity,
                model,
                claim: RegistryClaim {
                    filling: "wind-reed".into(),
                    image: image.into(),
                    qoi: qoi.into(),
                },
                domain,
                materials: p
                    .materials
                    .iter()
                    .map(|_| MaterialSource {
                        card,
                        point,
                        selection: MaterialPropertySelection::SingleClaimOnly,
                    })
                    .collect(),
            }
        })
        .collect();
    ClaimDomain {
        band_hz: (100.0, 1900.0),
        dynamics: DynamicsEnvelope {
            max_mouth_pressure_pa: 1800.0,
            max_bow_force_n: 0.0,
            max_pluck_force_n: 0.0,
            lowest_excitation_hz: 147.0,
            max_string_displacement_m: 0.0,
        },
        gas: breath_gas(),
        registry,
        modules,
    }
}

#[test]
fn dl_001_r13_lowers_to_reed_performance_v1() {
    let fx = build_clarinet_fixture(true);
    let claim = fx.claim((100.0, 1900.0));
    let perf = default_performance(4800, REED_PERFORMANCE_MAX_SEGMENTS);

    let (bytes, receipt) =
        to_reed_performance(&fx.description, &claim, "b4", &perf, &fx.observer)
            .expect("R13/Buffet Prestige description must lower cleanly");

    assert_eq!(
        receipt.description,
        fx.description.content_hash(DEFAULT_ASSEMBLY_BUDGET).unwrap()
    );
    assert_eq!(receipt.configuration, "b4");
    assert_eq!(receipt.target_schema, "frankensim-reed-performance-v1");
    assert_eq!(receipt.output, hash_bytes(&bytes));
    assert_eq!(receipt.segment_count, 113);
    assert_eq!(receipt.admitted.claim_band_hz(), (100.0, 1900.0));

    // Bit-exact round-trip of every bore segment and tone hole.
    let parsed = parse_lowered_segments(&bytes);
    assert_eq!(parsed.len(), fx.expected_segments.len());
    let b4_open = &fx.fingerings.iter().find(|f| f.name == "b4").unwrap().open_holes;
    for (idx, (exp, got)) in fx.expected_segments.iter().zip(&parsed).enumerate() {
        match (exp, got) {
            (ExpectedSegment::Cylinder { r, len }, ParsedSeg::Cylinder(gr, glen)) => {
                assert_eq!(r.to_bits(), gr.to_bits(), "cylinder {idx} radius bits");
                assert_eq!(len.to_bits(), glen.to_bits(), "cylinder {idx} length bits");
            }
            (
                ExpectedSegment::Cone { r_in, r_out, len },
                ParsedSeg::Cone(gin, gout, glen),
            ) => {
                assert_eq!(r_in.to_bits(), gin.to_bits(), "cone {idx} r_in bits");
                assert_eq!(r_out.to_bits(), gout.to_bits(), "cone {idx} r_out bits");
                assert_eq!(len.to_bits(), glen.to_bits(), "cone {idx} length bits");
            }
            (
                ExpectedSegment::Hole {
                    hole_num,
                    hole_r,
                    chimney,
                    bore_r,
                },
                ParsedSeg::Hole(ghr, gch, gbr, gopen),
            ) => {
                let expected_open: f64 = if b4_open.contains(hole_num) { 1.0 } else { 0.0 };
                assert_eq!(hole_r.to_bits(), ghr.to_bits(), "hole {hole_num} radius bits");
                assert_eq!(chimney.to_bits(), gch.to_bits(), "hole {hole_num} chimney bits");
                assert_eq!(bore_r.to_bits(), gbr.to_bits(), "hole {hole_num} bore_r bits");
                assert_eq!(
                    expected_open.to_bits(),
                    gopen.to_bits(),
                    "hole {hole_num} open fraction bits"
                );
            }
            other => panic!("segment {idx} kind mismatch: {other:?}"),
        }
    }

    // Parse through the real ReedPerformance engine and step audio samples!
    let mut engine = ReedPerformance::from_bytes(&bytes, 256)
        .expect("lowered R13/Buffet Prestige bytes must parse cleanly through ReedPerformance::from_bytes");
    assert_eq!(engine.info().segments, 113);
    assert_eq!(engine.info().tone_holes, 24);
    assert!(engine.info().massive_reed);
    assert_eq!(engine.info().sample_rate_hz, 48_000);
    let mut block = vec![0.0_f64; 256];
    engine.block(&mut block).expect("first audio block renders cleanly");
    assert!(block.iter().all(|v| v.is_finite()));
}

#[test]
fn dl_002_segment_cap_64_and_65() {
    // Legacy 64/65 cap boundary (never decimates).
    let (desc64, obs64, reg64, card64, pt64) = build_synthetic_n_segment_fixture(64);
    let claim64 = claim_for_synthetic(&desc64, &reg64, &card64, &pt64);
    let perf64 = default_performance(2400, REED_PERFORMANCE_LEGACY_MAX_SEGMENTS);
    let (_, rec64) = to_reed_performance(&desc64, &claim64, "default", &perf64, &obs64)
        .expect("64 segments must admit under cap=64");
    assert_eq!(rec64.segment_count, 64);

    let (desc65, obs65, reg65, card65, pt65) = build_synthetic_n_segment_fixture(65);
    let claim65 = claim_for_synthetic(&desc65, &reg65, &card65, &pt65);
    let err65 = to_reed_performance(&desc65, &claim65, "default", &perf64, &obs65)
        .expect_err("65 segments must refuse under cap=64");
    assert_eq!(err65, LoweringError::SegmentCap { needed: 65, cap: 64 });

    // Production 256/257 cap boundary (54c22966a; never decimates).
    let (desc256, obs256, reg256, card256, pt256) = build_synthetic_n_segment_fixture(256);
    let claim256 = claim_for_synthetic(&desc256, &reg256, &card256, &pt256);
    let perf256 = default_performance(2400, REED_PERFORMANCE_MAX_SEGMENTS);
    let (_, rec256) = to_reed_performance(&desc256, &claim256, "default", &perf256, &obs256)
        .expect("256 segments must admit under cap=256");
    assert_eq!(rec256.segment_count, 256);

    let (desc257, obs257, reg257, card257, pt257) = build_synthetic_n_segment_fixture(257);
    let claim257 = claim_for_synthetic(&desc257, &reg257, &card257, &pt257);
    let err257 = to_reed_performance(&desc257, &claim257, "default", &perf256, &obs257)
        .expect_err("257 segments must refuse under cap=256");
    assert_eq!(err257, LoweringError::SegmentCap { needed: 257, cap: 256 });
}

#[test]
fn dl_003_every_chart_fingering_lowers_exactly() {
    let fx = build_clarinet_fixture(true);
    let claim = fx.claim((100.0, 1900.0));
    let perf = default_performance(2400, REED_PERFORMANCE_MAX_SEGMENTS);

    for fingering in &fx.fingerings {
        let (bytes, receipt) =
            to_reed_performance(&fx.description, &claim, &fingering.name, &perf, &fx.observer)
                .unwrap_or_else(|e| panic!("fingering {} refused: {e}", fingering.name));
        assert_eq!(receipt.configuration, fingering.name);
        let parsed = parse_lowered_segments(&bytes);
        let mut hole_count = 0usize;
        for (exp, got) in fx.expected_segments.iter().zip(&parsed) {
            if let (
                ExpectedSegment::Hole { hole_num, .. },
                ParsedSeg::Hole(_, _, _, gopen),
            ) = (exp, got)
            {
                hole_count += 1;
                let want = if fingering.open_holes.contains(hole_num) {
                    1.0_f64
                } else {
                    0.0_f64
                };
                assert_eq!(
                    want.to_bits(),
                    gopen.to_bits(),
                    "fingering {} hole {} opening mismatch",
                    fingering.name,
                    hole_num
                );
            }
        }
        assert_eq!(hole_count, 24);
    }

    let missing = to_reed_performance(&fx.description, &claim, "nonexistent-note", &perf, &fx.observer)
        .expect_err("unknown configuration must refuse");
    assert_eq!(
        missing,
        LoweringError::MissingConfiguration("nonexistent-note".into())
    );
}

#[test]
fn dl_004_unrepresentable_detail_listed_never_dropped() {
    let fx = build_clarinet_fixture(true);
    let claim = fx.claim((100.0, 1900.0));
    let perf = default_performance(2400, REED_PERFORMANCE_MAX_SEGMENTS);

    let (_, receipt) =
        to_reed_performance(&fx.description, &claim, "b4", &perf, &fx.observer).unwrap();

    let has = |category: &str, needle: &str| {
        receipt
            .lowering_limitations
            .iter()
            .any(|l| l.category == category && l.detail.contains(needle))
    };
    assert!(has("unlowered-parameter", "undercut_fraction"), "undercuts must be listed");
    assert!(has("unlowered-parameter", "pad_diameter"), "pad geometry must be listed");
    assert!(has("unlowered-parameter", "key_mass"), "key mechanics must be listed");
    assert!(has("unlowered-parameter", "baffle_depth"), "mouthpiece baffle must be listed");
    assert!(has("unlowered-parameter", "vamp_thickness_tip"), "reed vamp map must be listed");
    assert!(has("unlowered-parameter", "edge_radius"), "tone-hole edge radius must be listed");
    assert!(has("material-card", "material card"), "material cards must be listed");
    assert!(has("unknown-material-property", "wet_cane_loss_factor"), "unknowns must be listed");
    assert!(has("geometry-uncertainty", "length in"), "geometry uncertainties must be listed");
    assert!(has("cli-path-br04", "5 Pa prime"), "BR-04 5 Pa prime must be listed");
    assert!(has("terminal-opening-reduction", "flanged"), "flanged bell reduction must be listed");
    assert!(!receipt.validator_limitations.is_empty());
}

#[test]
fn dl_005_validator_refusal_propagates() {
    // A: Compact radiation ka > 1 refuses above ~1963 Hz for the 28 mm bell.
    let fx_bell = build_clarinet_fixture(true);
    let claim_over_ka = fx_bell.claim((100.0, 2200.0));
    let perf = default_performance(2400, REED_PERFORMANCE_MAX_SEGMENTS);
    let err_ka = to_reed_performance(&fx_bell.description, &claim_over_ka, "b4", &perf, &fx_bell.observer)
        .expect_err("band exceeding bell ka <= 1 must refuse before lowering");
    assert!(
        matches!(
            &err_ka,
            LoweringError::Validity(ValidityError::OutOfDomain { part, axis })
                if Some(*part) == fx_bell.bell_entity && axis.axis == "ka"
        ),
        "expected OutOfDomain on bell ka, got {err_ka:?}"
    );

    // B: Without compact radiation, the 28 mm flared bell cone still enforces
    // the ~3.6 kHz first asymmetric transverse cutoff (3400 Hz admits, 4000 Hz refuses).
    let fx_duct = build_clarinet_fixture(false);
    let claim_ok = fx_duct.claim((100.0, 3400.0));
    let (_, rec_ok) =
        to_reed_performance(&fx_duct.description, &claim_ok, "b4", &perf, &fx_duct.observer)
            .expect("3400 Hz sits below the 28 mm bell transverse cutoff (~3614 Hz)");
    assert_eq!(rec_ok.admitted_band_hz, (100.0, 3400.0));

    let claim_over_cutoff = fx_duct.claim((100.0, 4000.0));
    let err_cutoff = to_reed_performance(
        &fx_duct.description,
        &claim_over_cutoff,
        "b4",
        &perf,
        &fx_duct.observer,
    )
    .expect_err("4000 Hz exceeds the 28 mm bell transverse cutoff (~3614 Hz)");
    assert!(
        matches!(
            &err_cutoff,
            LoweringError::Validity(ValidityError::OutOfDomain { axis, .. })
                if axis.axis == "first_asymmetric_cutoff_hz"
        ),
        "expected OutOfDomain on first_asymmetric_cutoff_hz, got {err_cutoff:?}"
    );
}

#[test]
fn dl_006_lowering_is_deterministic() {
    let fx = build_clarinet_fixture(true);
    let claim = fx.claim((100.0, 1900.0));
    let perf = default_performance(2400, REED_PERFORMANCE_MAX_SEGMENTS);

    let (bytes_a, rec_a) =
        to_reed_performance(&fx.description, &claim, "e3", &perf, &fx.observer).unwrap();
    let (bytes_b, rec_b) =
        to_reed_performance(&fx.description, &claim, "e3", &perf, &fx.observer).unwrap();

    assert_eq!(bytes_a, bytes_b, "lowered performance bytes must be bit-identical");
    assert_eq!(rec_a.output, rec_b.output, "output hashes must match");
    assert_eq!(rec_a.description, rec_b.description, "description hashes must match");
    assert_eq!(rec_a.lowering_limitations, rec_b.lowering_limitations);
    assert_eq!(rec_a.validator_limitations, rec_b.validator_limitations);
}
