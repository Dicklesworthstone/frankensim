//! Wire spellings for the `.fsim` project: one semantic model, two concrete
//! syntaxes (canonical s-expression and isomorphic JSON), both over `fs-ir`'s
//! typed AST, exactly as precedented there. Canonical bytes — the input to
//! [`canonical_hash`] — are the checked s-expression render of the envelope;
//! the JSON spelling parses to the same AST and therefore the same canonical
//! bytes, so the hash is stable across spellings by construction.
//!
//! The strict parsers refuse noncanonical input with a first-difference span.
//! The lenient s-expression parser admits two documented relaxations — an
//! omitted power `:duty` (defaulted to `1.0`) and noncanonical whitespace or
//! clause spelling — and reports both loudly: every applied default becomes a
//! [`DefaultReceipt`] and any byte difference becomes a
//! [`CanonicalizationReceipt`] carrying both hashes. No silent defaults, no
//! silent re-emission.

use std::fmt::Write as _;

use fs_blake3::{ContentHash, hash_domain};
use fs_convection::tube_bank::{TubeBankGeometry, TubeBankLayout};
use fs_io::{HalfSpaceSide, MeshSelector};
use fs_ir::{Node, NodeKind};
use fs_qty::{Length, QtyAny};
use fs_scenario::Violation;

use crate::FSIM_VERSION;

#[path = "wire/enclosure.rs"]
mod enclosure;
#[path = "wire/scenario_assembly.rs"]
mod scenario_assembly;
use crate::spec::{
    AirflowCorrelation, AirflowLeakage, Budgets, CoefficientError, ConductionRadiation,
    ConductionRegion, ConductionSetup, ConductionTransient, ConsequenceClass, Cooling,
    DecisionGate, DefaultReceipt, EntityDecl, Envelope, Fan, FanCurveDecl, FanCurvePoint,
    FanEfficiency, FanEfficiencyBasis, FanToleranceBasis, GeometryArtifact, GeometryAssignment,
    InterfaceCardBinding, InterfaceState, MaterialBinding, MaterialTolerance, Metadata,
    OutputRequest, PerfectContactBinding, PowerDissipation, ProjectSpec, RadiatingSurface,
    RadiationEmissivityResponse, RadiationSpatialModel, RequirementDirection, RequirementSeverity,
    RequirementSource, RequirementSourceKind, SafetyFactorPolicy, Seeds, SolverSettings,
    SurfaceOffset, ThermalBoundary, ThermalBoundaryCondition, ThermalLimit,
    TransientBoundarySchedule, TransientBoundaryStep, TransientBoundaryTarget, TransientEnthalpy,
    TransientEnthalpyKnot, TransientInitialTemperature, TransientPhaseConductivity,
    TransientPowerStep, TransientRegionCapacity, TransientRegionEnthalpy, TransientRegionPower,
    TransientSurfaceCapacity, UnitsDoctrine, Vent, Versions,
};

/// Domain for canonical `.fsim` byte hashing.
pub const FSIM_CANONICAL_DOMAIN: &str = "org.frankensim.fs-project.canonical.v1";

/// Hash canonical `.fsim` bytes under the schema's domain.
#[must_use]
pub fn canonical_hash(bytes: &[u8]) -> ContentHash {
    hash_domain(FSIM_CANONICAL_DOMAIN, bytes)
}

const fn decision_gate_tag(value: DecisionGate) -> &'static str {
    match value {
        DecisionGate::ScopingEstimate => "scoping-estimate",
        DecisionGate::DesignSelection => "design-selection",
        DecisionGate::ComplianceSignoff => "compliance-signoff",
    }
}

const fn consequence_tag(value: ConsequenceClass) -> &'static str {
    match value {
        ConsequenceClass::Advisory => "advisory",
        ConsequenceClass::Reliability => "reliability",
        ConsequenceClass::SafetyCritical => "safety-critical",
    }
}

const fn requirement_direction_tag(value: RequirementDirection) -> &'static str {
    match value {
        RequirementDirection::AtMost => "at-most",
        RequirementDirection::AtLeast => "at-least",
    }
}

const fn requirement_source_kind_tag(value: RequirementSourceKind) -> &'static str {
    match value {
        RequirementSourceKind::Standard => "standard",
        RequirementSourceKind::Datasheet => "datasheet",
        RequirementSourceKind::InternalPolicy => "internal-policy",
        RequirementSourceKind::UserDeclaration => "user-declaration",
    }
}

const fn requirement_severity_tag(value: RequirementSeverity) -> &'static str {
    match value {
        RequirementSeverity::ReliabilityDerating => "reliability-derating",
        RequirementSeverity::DamageLimit => "damage-limit",
        RequirementSeverity::SafetyCritical => "safety-critical",
    }
}

/// Typed refusal from the wire layer (syntax, envelope, canonicality).
/// Validation findings are [`Violation`]s, not errors: recognition is
/// deliberately lenient so every omission can be named at once.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProjectError {
    /// Stable machine-readable code.
    pub code: &'static str,
    /// What went wrong, with context.
    pub detail: String,
    /// How to fix it.
    pub hint: String,
}

impl ProjectError {
    fn syntax(error: &fs_ir::IrError) -> Self {
        ProjectError {
            code: "fsim-syntax",
            detail: error.to_string(),
            hint: "fix the underlying syntax error; the .fsim wire grammar is fs-ir's".to_string(),
        }
    }
}

impl core::fmt::Display for ProjectError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}: {} ({})", self.code, self.detail, self.hint)
    }
}

/// Receipt issued when accepted input bytes were not the canonical spelling
/// and the reader re-emitted them canonically. Mirrors fs-scenario's
/// `SourceCanonicalizationReceipt`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CanonicalizationReceipt {
    /// Hash of the exact accepted source bytes.
    pub source_hash: ContentHash,
    /// Hash of the canonical re-emission.
    pub canonical_hash: ContentHash,
}

impl CanonicalizationReceipt {
    /// Re-verify this receipt against the exact byte strings it binds.
    #[must_use]
    pub fn verifies(&self, source: &[u8], canonical: &[u8]) -> bool {
        canonical_hash(source) == self.source_hash
            && canonical_hash(canonical) == self.canonical_hash
    }
}

/// A decoded project: the spec, the canonical bytes it hashes to, and every
/// receipt the decode path owed.
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedProject {
    /// The recognized project.
    pub spec: ProjectSpec,
    /// Recognition-level findings (unknown fields, malformed clauses).
    pub recognition: Vec<Violation>,
    /// Receipted defaults the lenient path applied.
    pub defaults: Vec<DefaultReceipt>,
    /// Present exactly when the accepted bytes were not canonical.
    pub canonicalization: Option<CanonicalizationReceipt>,
    /// The canonical s-expression bytes of the decoded project.
    pub canonical: String,
}

impl DecodedProject {
    /// Hash of the canonical bytes.
    #[must_use]
    pub fn hash(&self) -> ContentHash {
        canonical_hash(self.canonical.as_bytes())
    }

    /// All findings: recognition-level plus semantic validation.
    #[must_use]
    pub fn findings(&self) -> Vec<Violation> {
        let mut out = self.recognition.clone();
        out.extend(self.spec.validate());
        out
    }
}

fn sym(name: &str) -> Node {
    Node::synthetic(NodeKind::Symbol(name.to_string()))
}

fn kw(name: &str) -> Node {
    Node::synthetic(NodeKind::Keyword(name.to_string()))
}

fn text(value: &str) -> Node {
    Node::synthetic(NodeKind::Str(value.to_string()))
}

fn int(value: i64) -> Node {
    Node::synthetic(NodeKind::Int(value))
}

fn float(value: f64) -> Node {
    Node::synthetic(NodeKind::Float(value))
}

fn seed(value: u64) -> Node {
    Node::synthetic(NodeKind::Seed(value))
}

fn boolean(value: bool) -> Node {
    sym(if value { "true" } else { "false" })
}

fn list(items: Vec<Node>) -> Node {
    Node::synthetic(NodeKind::List(items))
}

fn qty(value: QtyAny) -> Result<Node, ProjectError> {
    Node::quantity(value.value, value.dims).map_err(|error| ProjectError {
        code: "fsim-quantity",
        detail: error.to_string(),
        hint: "quantities must be finite and canonically spellable".to_string(),
    })
}

/// The value of one card condition: a plain number when it has no dimension.
pub(crate) fn condition_node(value: QtyAny) -> Result<Node, ProjectError> {
    if value.dims == fs_qty::Dims::NONE {
        Ok(float(value.value))
    } else {
        qty(value)
    }
}

fn qty_vec3(value: [QtyAny; 3]) -> Result<Node, ProjectError> {
    Ok(list(vec![
        sym("vec3"),
        qty(value[0])?,
        qty(value[1])?,
        qty(value[2])?,
    ]))
}

/// Lower a project to the envelope AST. Absent sections are simply not
/// emitted; lowering is total over whatever is present so a draft can be
/// rendered for inspection.
pub fn lower(spec: &ProjectSpec) -> Result<Node, ProjectError> {
    let mut sections: Vec<Node> = vec![
        sym("fsim-project"),
        kw("version"),
        int(i64::from(FSIM_VERSION)),
    ];
    lower_pillars(spec, &mut sections)?;
    lower_structure(spec, &mut sections)?;
    lower_operations(spec, &mut sections)?;
    Ok(list(sections))
}

fn lower_pillars(spec: &ProjectSpec, sections: &mut Vec<Node>) -> Result<(), ProjectError> {
    if let Some(m) = &spec.metadata {
        sections.push(list(vec![
            sym("metadata"),
            kw("name"),
            text(&m.name),
            kw("created"),
            text(&m.created),
            kw("context-of-use"),
            text(&m.context_of_use),
            kw("intended-decision"),
            text(&m.intended_decision),
            kw("decision-gate"),
            text(decision_gate_tag(m.decision_gate)),
            kw("consequence"),
            text(consequence_tag(m.consequence)),
        ]));
    }
    if let Some(v) = &spec.versions {
        sections.push(list(vec![
            sym("versions"),
            kw("schema"),
            int(i64::from(v.schema)),
            kw("constellation"),
            text(&v.constellation),
            kw("workspace"),
            text(&v.workspace),
        ]));
    }
    if let Some(s) = &spec.seeds {
        sections.push(list(vec![sym("seeds"), kw("root"), seed(s.root)]));
    }
    if let Some(b) = &spec.budgets {
        let memory = i64::try_from(b.memory_bytes).map_err(|_| ProjectError {
            code: "fsim-budget-overflow",
            detail: format!(
                "memory budget {} exceeds the wire integer range",
                b.memory_bytes
            ),
            hint: "state the memory budget in bytes below 2^63".to_string(),
        })?;
        sections.push(list(vec![
            sym("budgets"),
            kw("solve-time"),
            qty(b.solve_time)?,
            kw("memory-bytes"),
            int(memory),
            kw("accuracy-rel"),
            float(b.accuracy_rel),
        ]));
    }
    if let Some(caps) = &spec.capabilities {
        let mut items = vec![sym("capabilities")];
        items.extend(caps.iter().map(|c| text(c)));
        sections.push(list(items));
    }
    if let Some(u) = &spec.units {
        sections.push(list(vec![
            sym("units"),
            kw("storage"),
            text(&u.storage),
            kw("display"),
            text(&u.display),
        ]));
    }
    Ok(())
}

fn lower_structure(spec: &ProjectSpec, sections: &mut Vec<Node>) -> Result<(), ProjectError> {
    if let Some(geometry) = &spec.geometry {
        let mut items = vec![sym("geometry")];
        for artifact in geometry {
            let mut row = vec![
                sym("artifact"),
                kw("role"),
                text(&artifact.role),
                kw("format"),
                text(&artifact.format),
                kw("source-hash"),
                text(&format!("{:016x}", artifact.source_hash)),
                kw("parser"),
                text(&artifact.parser_version),
            ];
            if let Some(offset) = &artifact.surface_offset {
                row.extend([
                    kw("surface-offset-m"),
                    float(offset.offset_m),
                    kw("offset-basis"),
                    text(&offset.basis),
                    kw("offset-source"),
                    text(&offset.source),
                ]);
            }
            items.push(list(row));
        }
        sections.push(list(items));
    }
    if let Some(assignments) = &spec.assignments {
        let mut items = vec![sym("assignments")];
        for assignment in assignments {
            items.push(list(vec![
                sym("assign"),
                kw("artifact"),
                text(&assignment.artifact),
                kw("target"),
                text(&assignment.target),
                kw("length-unit"),
                text(&assignment.length_unit),
                kw("selector"),
                lower_selector(&assignment.selector),
                kw("allow-overlap"),
                boolean(assignment.allow_overlap),
            ]));
        }
        sections.push(list(items));
    }
    if let Some(assembly) = &spec.assembly {
        let mut items = vec![sym("assembly")];
        for decl in assembly {
            items.push(lower_entity(decl));
        }
        sections.push(list(items));
    }
    if let Some(materials) = &spec.materials {
        let mut items = vec![sym("materials")];
        for binding in materials {
            let mut row = vec![
                sym("binding"),
                kw("region"),
                text(&binding.region),
                kw("card"),
                text(&binding.card),
            ];
            if let Some(claim) = &binding.claim {
                row.push(kw("claim"));
                row.push(text(claim));
            }
            row.extend([
                kw("state"),
                text(&binding.state),
                kw("temp-lo"),
                qty(binding.temp_lo)?,
                kw("temp-hi"),
                qty(binding.temp_hi)?,
                kw("source"),
                text(&binding.source),
            ]);
            if let Some(tolerance) = &binding.conductivity_tolerance {
                row.extend([
                    kw("conductivity-tolerance-rel"),
                    float(tolerance.rel),
                    kw("tolerance-basis"),
                    text(&tolerance.basis),
                    kw("tolerance-source"),
                    text(&tolerance.source),
                ]);
            }
            if !binding.query_at.is_empty() {
                let mut conditions = Vec::with_capacity(2 * binding.query_at.len());
                for (axis, value) in &binding.query_at {
                    conditions.push(sym(axis));
                    conditions.push(condition_node(*value)?);
                }
                row.push(kw("query-at"));
                row.push(list(conditions));
            }
            items.push(list(row));
        }
        sections.push(list(items));
    }
    if let Some(interface_cards) = &spec.interface_cards {
        let mut items = vec![sym("interface-cards")];
        for binding in interface_cards {
            let mut row = vec![
                sym("card"),
                kw("interface"),
                text(&binding.interface),
                kw("card"),
                text(&binding.card),
            ];
            if let Some(claim) = &binding.claim {
                row.push(kw("claim"));
                row.push(text(claim));
            }
            row.extend([
                kw("source"),
                text(&binding.source),
                kw("class"),
                text(binding.state.class_name()),
            ]);
            match &binding.state {
                InterfaceState::BoltedWithPattern {
                    bolt_count,
                    torque,
                    torque_half_width,
                    pattern,
                } => row.extend([
                    kw("bolt-count"),
                    int(i64::from(*bolt_count)),
                    kw("torque"),
                    qty(*torque)?,
                    kw("torque-half-width"),
                    qty(*torque_half_width)?,
                    kw("pattern"),
                    text(pattern),
                ]),
                InterfaceState::Adhesive {
                    thickness,
                    thickness_half_width,
                }
                | InterfaceState::Tim {
                    thickness,
                    thickness_half_width,
                } => row.extend([
                    kw("thickness"),
                    qty(*thickness)?,
                    kw("thickness-half-width"),
                    qty(*thickness_half_width)?,
                ]),
                InterfaceState::DryContact {
                    pressure,
                    pressure_half_width,
                    finish,
                } => row.extend([
                    kw("pressure"),
                    qty(*pressure)?,
                    kw("pressure-half-width"),
                    qty(*pressure_half_width)?,
                    kw("finish"),
                    text(finish),
                ]),
                InterfaceState::GapWithFluid {
                    gap,
                    gap_half_width,
                    fluid,
                } => row.extend([
                    kw("gap"),
                    qty(*gap)?,
                    kw("gap-half-width"),
                    qty(*gap_half_width)?,
                    kw("fluid"),
                    text(fluid),
                ]),
            }
            items.push(list(row));
        }
        sections.push(list(items));
    }
    if let Some(perfect_contacts) = &spec.perfect_contacts {
        let mut items = vec![sym("perfect-contacts")];
        for binding in perfect_contacts {
            items.push(list(vec![
                sym("contact"),
                kw("interface"),
                text(&binding.interface),
                kw("authority"),
                text(&binding.authority),
                kw("rationale"),
                text(&binding.rationale),
            ]));
        }
        sections.push(list(items));
    }
    if let Some(power) = &spec.power {
        let mut items = vec![sym("power")];
        for row in power {
            items.push(list(vec![
                sym("dissipation"),
                kw("region"),
                text(&row.region),
                kw("watts"),
                qty(row.watts)?,
                kw("duty"),
                float(row.duty),
            ]));
        }
        sections.push(list(items));
    }
    if let Some(section) = &spec.scenario_assembly {
        sections.push(scenario_assembly::lower(section)?);
    }
    Ok(())
}

fn tolerance_basis_str(basis: FanToleranceBasis) -> &'static str {
    match basis {
        FanToleranceBasis::Manufacturer => "manufacturer",
        FanToleranceBasis::Engineering => "engineering",
        FanToleranceBasis::Analytic => "analytic",
    }
}

fn lower_fan_curve(curve: &FanCurveDecl) -> Result<Node, ProjectError> {
    let mut points = vec![sym("points")];
    for point in &curve.points {
        points.push(list(vec![
            sym("point"),
            kw("flow"),
            qty(point.flow)?,
            kw("static-pressure"),
            qty(point.static_pressure)?,
        ]));
    }
    Ok(list(vec![
        sym("curve"),
        kw("pressure-tolerance-rel"),
        float(curve.pressure_tolerance_rel),
        kw("tolerance-basis"),
        text(tolerance_basis_str(curve.tolerance_basis)),
        kw("source"),
        text(&curve.source),
        kw("source-id"),
        text(&curve.source_id),
        kw("min-flow"),
        qty(curve.min_flow)?,
        kw("points"),
        list(points),
    ]))
}

fn lower_fan_system_decl(decl: &crate::fansystem::FanSystemDecl) -> Result<Node, ProjectError> {
    use crate::fansystem::{FanSystemTopology, RatedPointAdmission};
    let mut banks = vec![sym("banks")];
    for bank in &decl.banks {
        let mut row = vec![
            sym("bank"),
            kw("id"),
            text(&bank.bank_id),
            kw("count"),
            int(bank.count as i64),
            kw("arrangement"),
            text(match bank.arrangement {
                fs_airflow::FanArrangement::Series => "series",
                fs_airflow::FanArrangement::Parallel => "parallel",
            }),
            kw("speed-ratio"),
            float(bank.speed_ratio),
            kw("speed-domain-lo"),
            float(bank.speed_ratio_domain.0),
            kw("speed-domain-hi"),
            float(bank.speed_ratio_domain.1),
            kw("curve"),
            lower_fan_curve(&bank.curve)?,
        ];
        if let Some(rated) = &bank.rated_point {
            row.push(kw("rated-point"));
            row.push(list(vec![
                sym("rated-point"),
                kw("flow"),
                qty(rated.flow)?,
                kw("static-pressure"),
                qty(rated.static_pressure)?,
                kw("admission"),
                text(match rated.admission {
                    RatedPointAdmission::CheckedWithinDeclaredTolerance => "checked",
                    RatedPointAdmission::CorrelationOnly => "correlation-only",
                }),
            ]));
        }
        banks.push(list(row));
    }
    let topology = match &decl.topology {
        FanSystemTopology::Single => list(vec![sym("topology"), sym("single")]),
        FanSystemTopology::Series(members) => {
            let mut row = vec![sym("topology"), sym("series")];
            for member in members {
                row.push(sym(member));
            }
            list(row)
        }
        FanSystemTopology::Parallel(members) => {
            let mut row = vec![sym("topology"), sym("parallel")];
            for member in members {
                row.push(sym(member));
            }
            list(row)
        }
    };
    Ok(list(vec![
        sym("fan-system"),
        kw("banks"),
        list(banks),
        kw("topology"),
        topology,
    ]))
}

fn lower_conduction(setup: &ConductionSetup) -> Result<Node, ProjectError> {
    let mut regions = vec![sym("regions")];
    for region in &setup.regions {
        regions.push(list(vec![
            sym("region"),
            kw("name"),
            text(&region.region),
            kw("seed"),
            qty_vec3(region.seed)?,
        ]));
    }

    let mut boundaries = vec![sym("boundaries")];
    for boundary in &setup.boundaries {
        let row = match &boundary.condition {
            ThermalBoundaryCondition::FixedTemperature { temperature } => list(vec![
                sym("fixed-temperature"),
                kw("target"),
                text(&boundary.target),
                kw("temperature"),
                qty(*temperature)?,
            ]),
            ThermalBoundaryCondition::HeatFlux { outward_flux } => list(vec![
                sym("heat-flux"),
                kw("target"),
                text(&boundary.target),
                kw("outward-flux"),
                qty(*outward_flux)?,
            ]),
            ThermalBoundaryCondition::Convection {
                coefficient,
                reference_temperature,
            } => {
                let mut row = vec![
                    sym("convection"),
                    kw("target"),
                    text(&boundary.target),
                    kw("coefficient"),
                    qty(*coefficient)?,
                    kw("reference-temperature"),
                    qty(*reference_temperature)?,
                ];
                if let Some(relative) = setup.coefficient_error(&boundary.target) {
                    row.extend([kw("coefficient-error"), float(relative)]);
                }
                list(row)
            }
            ThermalBoundaryCondition::NaturalConvection {
                characteristic_length,
                ambient_temperature,
                correlation,
            } => list(vec![
                sym("natural-convection"),
                kw("target"),
                text(&boundary.target),
                kw("characteristic-length"),
                qty(*characteristic_length)?,
                kw("ambient-temperature"),
                qty(*ambient_temperature)?,
                kw("correlation"),
                text(correlation),
            ]),
            ThermalBoundaryCondition::AirflowConvection {
                branch,
                order,
                inlet_temperature,
                hydraulic_diameter,
                flow_area,
                channel_length,
                correlation,
            } => list(vec![
                sym("airflow-convection"),
                kw("target"),
                text(&boundary.target),
                kw("branch"),
                text(branch),
                kw("order"),
                int(i64::from(*order)),
                kw("inlet-temperature"),
                qty(*inlet_temperature)?,
                kw("hydraulic-diameter"),
                qty(*hydraulic_diameter)?,
                kw("flow-area"),
                qty(*flow_area)?,
                kw("channel-length"),
                qty(*channel_length)?,
                kw("correlation"),
                match correlation {
                    AirflowCorrelation::Catalog(name) => text(name),
                    AirflowCorrelation::RectangularChannel { card, aspect_ratio } => list(vec![
                        sym("rectangular-channel"),
                        kw("card"),
                        text(card),
                        kw("aspect-ratio"),
                        float(*aspect_ratio),
                    ]),
                    AirflowCorrelation::TubeBank(bank) => list(vec![
                        sym("tube-bank"),
                        kw("layout"),
                        text(match bank.layout() {
                            TubeBankLayout::Inline => "inline",
                            TubeBankLayout::Staggered => "staggered",
                        }),
                        kw("rows"),
                        int(i64::from(bank.rows())),
                        kw("diameter"),
                        qty(bank.diameter().erase())?,
                        kw("transverse-pitch"),
                        qty(bank.transverse_pitch().erase())?,
                        kw("longitudinal-pitch"),
                        qty(bank.longitudinal_pitch().erase())?,
                    ]),
                },
            ]),
        };
        boundaries.push(row);
    }

    let mut declaration = vec![
        sym("conduction"),
        kw("adiabatic-remainder"),
        boolean(setup.adiabatic_remainder),
        kw("regions"),
        list(regions),
        kw("boundaries"),
        list(boundaries),
    ];
    if let Some(radiation) = &setup.radiation {
        declaration.push(kw("radiation"));
        declaration.push(lower_radiation(radiation)?);
    }
    if let Some(radiation) = &setup.enclosure_radiation {
        declaration.push(kw("enclosure-radiation"));
        declaration.push(enclosure::lower(radiation)?);
    }
    if let Some(transient) = &setup.transient {
        let mut capacities = vec![sym("capacities")];
        for row in &transient.capacities {
            capacities.push(list(vec![
                sym("capacity"),
                kw("region"),
                text(&row.region),
                kw("volumetric-heat-capacity"),
                qty(row.volumetric_heat_capacity)?,
                kw("source"),
                text(&row.source),
            ]));
        }
        declaration.push(kw("transient"));
        let initial_temperature = match transient.initial_temperature {
            TransientInitialTemperature::Uniform(temperature) => qty(temperature)?,
            TransientInitialTemperature::FromRegionalEnthalpy => sym("from-regional-enthalpy"),
        };
        let mut time = vec![
            sym("transient"),
            kw("initial-temperature"),
            initial_temperature,
            kw("horizon"),
            qty(transient.horizon)?,
            kw("max-step"),
            qty(transient.max_step)?,
            kw("max-steps"),
            int(i64::from(transient.max_steps)),
            kw("energy-tolerance"),
            qty(transient.energy_tolerance)?,
            kw("capacities"),
            list(capacities),
        ];
        if !transient.surface_capacities.is_empty() {
            let mut surfaces = vec![sym("surface-capacities")];
            for row in &transient.surface_capacities {
                surfaces.push(list(vec![
                    sym("surface-capacity"),
                    kw("target"),
                    text(&row.target),
                    kw("areal-heat-capacity"),
                    qty(row.areal_heat_capacity)?,
                    kw("source"),
                    text(&row.source),
                ]));
            }
            time.extend([kw("surface-capacities"), list(surfaces)]);
        }
        if let Some(enthalpy) = &transient.enthalpy {
            time.extend([kw("enthalpy"), lower_enthalpy(enthalpy)?]);
        }
        if !transient.power_schedules.is_empty() {
            let mut schedules = vec![sym("power-schedules")];
            for schedule in &transient.power_schedules {
                let mut steps = vec![sym("steps")];
                for step in &schedule.steps {
                    steps.push(list(vec![
                        sym("step"),
                        kw("until"),
                        qty(step.until)?,
                        kw("watts"),
                        qty(step.watts)?,
                    ]));
                }
                schedules.push(list(vec![
                    sym("schedule"),
                    kw("region"),
                    text(&schedule.region),
                    kw("source"),
                    text(&schedule.source),
                    kw("steps"),
                    list(steps),
                ]));
            }
            time.extend([kw("power-schedules"), list(schedules)]);
        }
        if !transient.boundary_schedules.is_empty() {
            let mut schedules = vec![sym("boundary-schedules")];
            for schedule in &transient.boundary_schedules {
                let mut steps = vec![sym("steps")];
                for step in &schedule.steps {
                    steps.push(list(vec![
                        sym("step"),
                        kw("until"),
                        qty(step.until)?,
                        kw("value"),
                        qty(step.value)?,
                    ]));
                }
                schedules.push(list(vec![
                    sym("schedule"),
                    kw("target"),
                    text(&schedule.target),
                    kw("kind"),
                    sym(schedule.kind.name()),
                    kw("source"),
                    text(&schedule.source),
                    kw("steps"),
                    list(steps),
                ]));
            }
            time.extend([kw("boundary-schedules"), list(schedules)]);
        }
        declaration.push(list(time));
    }
    Ok(list(declaration))
}

fn lower_enthalpy(enthalpy: &TransientEnthalpy) -> Result<Node, ProjectError> {
    let mut materials = vec![sym("materials")];
    for row in &enthalpy.materials {
        let mut knots = vec![sym("knots")];
        for knot in &row.knots {
            knots.push(list(vec![
                sym("knot"),
                kw("specific-enthalpy"),
                qty(knot.specific_enthalpy)?,
                kw("temperature"),
                qty(knot.temperature)?,
                kw("liquid-mass-fraction"),
                float(knot.liquid_mass_fraction),
            ]));
        }
        let mut material = vec![
            sym("material"),
            kw("region"),
            text(&row.region),
            kw("material-card-identity"),
            text(&row.material_card_identity.to_hex()),
            kw("source"),
            text(&row.source),
            kw("reference-density"),
            qty(row.reference_density)?,
            kw("initial-specific-enthalpy"),
            qty(row.initial_specific_enthalpy)?,
            kw("knots"),
            list(knots),
        ];
        if let Some(law) = &row.phase_conductivity {
            material.extend([
                kw("phase-conductivity"),
                list(vec![
                    sym("phase-conductivity"),
                    kw("law"),
                    text("linear-liquid-mass-fraction"),
                    kw("solid-multiplier"),
                    float(law.solid_multiplier),
                    kw("liquid-multiplier"),
                    float(law.liquid_multiplier),
                    kw("source"),
                    text(&law.source),
                ]),
            ]);
        }
        materials.push(list(material));
    }
    Ok(list(vec![
        sym("enthalpy"),
        kw("max-newton-iterations"),
        int(i64::from(enthalpy.max_newton_iterations)),
        kw("max-backtracks"),
        int(i64::from(enthalpy.max_backtracks)),
        kw("materials"),
        list(materials),
    ]))
}

fn lower_radiation(radiation: &ConductionRadiation) -> Result<Node, ProjectError> {
    let mut surfaces = vec![sym("surfaces")];
    for surface in &radiation.surfaces {
        let mut row = vec![
            sym("surface"),
            kw("name"),
            text(&surface.name),
            kw("target"),
            text(&surface.target),
            kw("card"),
            text(&surface.card),
        ];
        if let Some(claim) = &surface.claim {
            row.push(kw("claim"));
            row.push(text(claim));
        }
        row.extend([
            kw("query-temperature"),
            qty(surface.query_temperature)?,
            kw("reservoir-temperature"),
            qty(surface.reservoir_temperature)?,
        ]);
        surfaces.push(list(row));
    }
    let mut declaration = vec![
        sym("radiation"),
        kw("surfaces"),
        list(surfaces),
        kw("max-iterations"),
        int(i64::from(radiation.max_iterations)),
        kw("temperature-tolerance"),
        qty(radiation.temperature_tolerance)?,
        kw("heat-tolerance"),
        qty(radiation.heat_tolerance)?,
        kw("relaxation"),
        float(radiation.relaxation),
    ];
    if let Some(model) = radiation.spatial_model {
        declaration.extend([kw("spatial-model"), sym(model.slug())]);
    }
    if let Some(response) = radiation.emissivity_response {
        declaration.extend([kw("emissivity-response"), sym(response.slug())]);
    }
    Ok(list(declaration))
}

fn lower_cooling(cooling: &Cooling, sections: &mut Vec<Node>) -> Result<(), ProjectError> {
    let mut fans = vec![sym("fans")];
    for fan in &cooling.fans {
        let mut row = vec![
            sym("fan"),
            kw("name"),
            text(&fan.name),
            kw("flow"),
            qty(fan.flow)?,
            kw("static-pressure"),
            qty(fan.static_pressure)?,
        ];
        if let Some(curve) = &fan.curve {
            row.push(kw("curve"));
            row.push(lower_fan_curve(curve)?);
        }
        fans.push(list(row));
    }
    let mut vents = vec![sym("vents")];
    for vent in &cooling.vents {
        vents.push(list(vec![
            sym("vent"),
            kw("region"),
            text(&vent.region),
            kw("area"),
            qty(vent.area)?,
        ]));
    }
    let mut cooling_sections = vec![
        sym("cooling"),
        list(fans),
        list(vents),
        list(vec![sym("leakage"), kw("watts"), qty(cooling.leakage)?]),
    ];
    if let Some(airflow_leakage) = &cooling.airflow_leakage {
        cooling_sections.push(list(vec![
            sym("airflow-leakage"),
            kw("area"),
            qty(airflow_leakage.area)?,
        ]));
    }
    if let Some(fan_system) = &cooling.fan_system {
        cooling_sections.push(lower_fan_system_decl(fan_system)?);
    }
    if let Some(conduction) = &cooling.conduction {
        cooling_sections.push(lower_conduction(conduction)?);
    }
    if let Some(efficiency) = &cooling.fan_efficiency {
        let mut declaration = vec![
            sym("fan-efficiency"),
            kw(match efficiency.basis {
                FanEfficiencyBasis::Static => "static",
                FanEfficiencyBasis::Total => "total",
            }),
            float(efficiency.nominal),
            kw("half-width"),
            float(efficiency.half_width),
        ];
        if let Some(area) = efficiency.outlet_area_per_fan {
            declaration.extend([kw("outlet-area-per-fan"), qty(area)?]);
        }
        declaration.extend([
            kw("source"),
            text(&efficiency.source),
            kw("source-id"),
            text(&efficiency.source_id),
        ]);
        cooling_sections.push(list(declaration));
    }
    sections.push(list(cooling_sections));
    Ok(())
}

fn lower_operations(spec: &ProjectSpec, sections: &mut Vec<Node>) -> Result<(), ProjectError> {
    if let Some(cooling) = &spec.cooling {
        lower_cooling(cooling, sections)?;
    }
    if let Some(envelope) = &spec.envelope {
        sections.push(list(vec![
            sym("envelope"),
            kw("ambient-lo"),
            qty(envelope.ambient_lo)?,
            kw("ambient-hi"),
            qty(envelope.ambient_hi)?,
            kw("pressure"),
            qty(envelope.pressure)?,
        ]));
    }
    if let Some(requirements) = &spec.requirements {
        let mut items = vec![sym("requirements")];
        for limit in requirements {
            items.push(list(vec![
                sym("t-limit"),
                kw("qoi"),
                text(&limit.qoi),
                kw("class"),
                text(&limit.class),
                kw("region"),
                text(&limit.region),
                kw("direction"),
                text(requirement_direction_tag(limit.direction)),
                kw("limit"),
                qty(limit.limit)?,
                kw("margin"),
                qty(limit.margin)?,
                kw("source-kind"),
                text(requirement_source_kind_tag(limit.source.kind)),
                kw("source-document"),
                text(&limit.source.document),
                kw("source-version"),
                text(&limit.source.version),
                kw("source-locator"),
                text(&limit.source.locator),
                kw("safety-factor"),
                float(limit.safety_factor.factor),
                kw("safety-source-kind"),
                text(requirement_source_kind_tag(limit.safety_factor.source.kind)),
                kw("safety-source-document"),
                text(&limit.safety_factor.source.document),
                kw("safety-source-version"),
                text(&limit.safety_factor.source.version),
                kw("safety-source-locator"),
                text(&limit.safety_factor.source.locator),
                kw("severity"),
                text(requirement_severity_tag(limit.severity)),
            ]));
        }
        sections.push(list(items));
    }
    if let Some(solver) = &spec.solver {
        sections.push(list(vec![
            sym("solver"),
            kw("fidelity"),
            text(&solver.fidelity),
            kw("tolerance-rel"),
            float(solver.tolerance_rel),
        ]));
    }
    if let Some(outputs) = &spec.outputs {
        let mut items = vec![sym("outputs")];
        for output in outputs {
            let mut row = vec![
                sym("qoi"),
                kw("name"),
                text(&output.name),
                kw("kind"),
                text(&output.kind),
            ];
            if let Some(region) = &output.region {
                row.push(kw("region"));
                row.push(text(region));
            }
            items.push(list(row));
        }
        sections.push(list(items));
    }
    if let Some(section) = &spec.scenario_assembly {
        sections.push(scenario_assembly::lower(section)?);
    }
    Ok(())
}

fn lower_entity(decl: &EntityDecl) -> Node {
    let mut items = match decl {
        EntityDecl::Assembly { name, display, .. } => vec![
            sym("assembly-decl"),
            kw("name"),
            text(name),
            kw("display"),
            text(display),
        ],
        EntityDecl::Part {
            parent,
            name,
            display,
            ..
        } => vec![
            sym("part"),
            kw("parent"),
            text(parent),
            kw("name"),
            text(name),
            kw("display"),
            text(display),
        ],
        EntityDecl::Region {
            parent,
            name,
            display,
            ..
        } => vec![
            sym("region"),
            kw("parent"),
            text(parent),
            kw("name"),
            text(name),
            kw("display"),
            text(display),
        ],
        EntityDecl::Surface {
            parent,
            name,
            display,
            ..
        } => vec![
            sym("surface"),
            kw("parent"),
            text(parent),
            kw("name"),
            text(name),
            kw("display"),
            text(display),
        ],
        EntityDecl::Interface {
            parent,
            name,
            display,
            from,
            to,
            ..
        } => vec![
            sym("interface"),
            kw("parent"),
            text(parent),
            kw("name"),
            text(name),
            kw("display"),
            text(display),
            kw("from"),
            text(from),
            kw("to"),
            text(to),
        ],
    };
    let expect = match decl {
        EntityDecl::Assembly { expect_id, .. }
        | EntityDecl::Part { expect_id, .. }
        | EntityDecl::Region { expect_id, .. }
        | EntityDecl::Surface { expect_id, .. }
        | EntityDecl::Interface { expect_id, .. } => expect_id,
    };
    if let Some(expected) = expect {
        items.push(kw("id"));
        items.push(text(expected));
    }
    list(items)
}

fn vec3(value: [f64; 3]) -> Node {
    list(vec![
        sym("vec3"),
        float(value[0]),
        float(value[1]),
        float(value[2]),
    ])
}

fn lower_selector(selector: &MeshSelector) -> Node {
    match selector {
        MeshSelector::NamedGroup { name } => list(vec![sym("named-group"), kw("name"), text(name)]),
        MeshSelector::HalfSpace {
            normal,
            offset,
            side,
            tolerance,
        } => list(vec![
            sym("half-space"),
            kw("normal"),
            vec3(*normal),
            kw("offset"),
            float(*offset),
            kw("side"),
            sym(match side {
                HalfSpaceSide::AtMost => "at-most",
                HalfSpaceSide::AtLeast => "at-least",
            }),
            kw("tolerance"),
            float(*tolerance),
        ]),
        MeshSelector::Box {
            min,
            max,
            tolerance,
        } => list(vec![
            sym("box"),
            kw("min"),
            vec3(*min),
            kw("max"),
            vec3(*max),
            kw("tolerance"),
            float(*tolerance),
        ]),
        MeshSelector::Cylinder {
            origin,
            axis,
            radius,
            axial_min,
            axial_max,
            tolerance,
        } => list(vec![
            sym("cylinder"),
            kw("origin"),
            vec3(*origin),
            kw("axis"),
            vec3(*axis),
            kw("radius"),
            float(*radius),
            kw("axial-min"),
            float(*axial_min),
            kw("axial-max"),
            float(*axial_max),
            kw("tolerance"),
            float(*tolerance),
        ]),
        MeshSelector::NearestDatum {
            point,
            max_distance,
            tolerance,
        } => list(vec![
            sym("nearest-datum"),
            kw("point"),
            vec3(*point),
            kw("max-distance"),
            float(*max_distance),
            kw("tolerance"),
            float(*tolerance),
        ]),
        MeshSelector::ExplicitFaceSet {
            faces,
            fragility_acknowledged,
        } => {
            let mut face_items = vec![sym("faces")];
            face_items.extend(faces.iter().map(|face| int(i64::from(*face))));
            list(vec![
                sym("explicit-face-set"),
                kw("faces"),
                list(face_items),
                kw("fragility-acknowledged"),
                boolean(*fragility_acknowledged),
            ])
        }
    }
}

/// Render the canonical s-expression bytes for a project.
pub fn print_sexpr(spec: &ProjectSpec) -> Result<String, ProjectError> {
    let node = lower(spec)?;
    fs_ir::sexpr::print_checked(&node).map_err(|e| ProjectError::syntax(&e))
}

/// Render the isomorphic JSON spelling.
pub fn print_json(spec: &ProjectSpec) -> Result<String, ProjectError> {
    let node = lower(spec)?;
    fs_ir::json::print_checked(&node).map_err(|e| ProjectError::syntax(&e))
}

/// Strictly parse canonical s-expression bytes: any byte difference from the
/// canonical re-render refuses with the first difference position.
pub fn parse_sexpr(src: &str) -> Result<DecodedProject, ProjectError> {
    let decoded = parse_sexpr_lenient(src)?;
    require_canonical(src, &decoded)?;
    Ok(decoded)
}

/// Strictly parse the JSON spelling: the input must be the checked JSON
/// render of the decoded project's AST.
pub fn parse_json(src: &str) -> Result<DecodedProject, ProjectError> {
    let node = fs_ir::json::parse(src).map_err(|e| ProjectError::syntax(&e))?;
    let decoded = recognize(&node)?;
    let canonical_json = print_json(&decoded.spec)?;
    if src != canonical_json {
        return Err(non_canonical(
            src,
            &canonical_json,
            "json",
            decoded.recognition.first(),
        ));
    }
    require_no_relaxations(&decoded)?;
    Ok(decoded)
}

/// Leniently parse s-expression bytes: noncanonical spellings are accepted
/// with a [`CanonicalizationReceipt`], and the documented power-duty default
/// is applied with a [`DefaultReceipt`]. Nothing is applied silently.
pub fn parse_sexpr_lenient(src: &str) -> Result<DecodedProject, ProjectError> {
    let node = fs_ir::sexpr::parse(src).map_err(|e| ProjectError::syntax(&e))?;
    let mut decoded = recognize(&node)?;
    if src != decoded.canonical {
        decoded.canonicalization = Some(CanonicalizationReceipt {
            source_hash: canonical_hash(src.as_bytes()),
            canonical_hash: canonical_hash(decoded.canonical.as_bytes()),
        });
    }
    Ok(decoded)
}

/// Read a project file as a person keeps it. Line breaks, spaces, comments and the units a quantity is written in are free, as they are in a
/// study; names, values and their order are not, so nothing is dropped or filled in. Unknown names are recognition findings of the
/// result. The canonical text, which a run hashes and keeps, is in `canonical`, and a receipt says when the file differs from it.
/// All of this holds for a file of an older version too, whose canonical text is of the current one.
///
/// # Errors
/// Those of the strict readers. `fsim-non-canonical` then names the first place where the file says something else than its canonical
/// text.
pub fn parse_file(src: &str, json: bool) -> Result<DecodedProject, ProjectError> {
    let strict = if json {
        parse_json(src)
    } else {
        crate::migration::parse_sexpr_migrating(src).map(|read| read.decoded)
    };
    match strict {
        // The migration of an older version knows its canonical text only.
        Err(error) if matches!(error.code, "fsim-non-canonical" | "fsim-migration-shape") => {}
        other => return other,
    }
    let syntax = |e: fs_ir::IrError| ProjectError::syntax(&e);
    let (node, older) = if json {
        (fs_ir::json::parse(src).map_err(syntax)?, None)
    } else {
        let mut node = fs_ir::sexpr::parse(src).map_err(syntax)?;
        let older = crate::migration::raise_version(&mut node)?;
        (node, older)
    };
    let mut decoded = recognize(&node)?;
    if let Some(version) = older {
        crate::migration::refuse_later_payload(version, &decoded)?;
    }
    if decoded.recognition.is_empty() {
        let canonical = fs_ir::sexpr::parse(&decoded.canonical).map_err(syntax)?;
        if let Some(detail) = first_difference((src, &node), (&decoded.canonical, &canonical)) {
            return Err(ProjectError {
                code: "fsim-non-canonical",
                detail,
                hint: "write there what the project format has; line breaks, spaces, comments and units are free".to_string(),
            });
        }
        require_no_relaxations(&decoded)?;
    }
    decoded.canonicalization = Some(CanonicalizationReceipt {
        source_hash: canonical_hash(src.as_bytes()),
        canonical_hash: canonical_hash(decoded.canonical.as_bytes()),
    });
    Ok(decoded)
}

/// Where a file first says something else than its canonical text, each given with its tree.
fn first_difference(file: (&str, &Node), canonical: (&str, &Node)) -> Option<String> {
    let ((src, read), (text, wanted)) = (file, canonical);
    if read.same_shape(wanted) {
        return None;
    }
    let shown = |src: &str, node: &Node| {
        let words = src.get(node.span.start..node.span.end).unwrap_or_default();
        let line = words.lines().next().unwrap_or_default();
        let short: String = line.chars().take(40).collect();
        let more = if short.len() < words.len() {
            " ..."
        } else {
            ""
        };
        format!("`{short}{more}`")
    };
    let place = |node: &Node| {
        let before = src.get(..node.span.start).unwrap_or_default();
        let line = before.matches('\n').count() + 1;
        let column = before.chars().rev().take_while(|c| *c != '\n').count() + 1;
        format!("line {line}, column {column}")
    };
    if let (NodeKind::List(items), NodeKind::List(others)) = (&read.kind, &wanted.kind) {
        let mut inside = items.iter().zip(others);
        let found = inside.find_map(|(item, other)| first_difference((src, item), (text, other)));
        if found.is_some() {
            return found;
        }
        if let Some(extra) = items.get(others.len()) {
            return Some(format!(
                "{}: {} is more than the project format has there",
                place(extra),
                shown(src, extra)
            ));
        }
        if let Some(missing) = others.get(items.len()) {
            return Some(format!(
                "{}: {} ends without {}",
                place(read),
                shown(src, read),
                shown(text, missing)
            ));
        }
    }
    Some(format!(
        "{}: {} stands where the project format has {}",
        place(read),
        shown(src, read),
        shown(text, wanted)
    ))
}

fn require_canonical(src: &str, decoded: &DecodedProject) -> Result<(), ProjectError> {
    if src != decoded.canonical {
        return Err(non_canonical(
            src,
            &decoded.canonical,
            "s-expression",
            decoded.recognition.first(),
        ));
    }
    require_no_relaxations(decoded)
}

fn require_no_relaxations(decoded: &DecodedProject) -> Result<(), ProjectError> {
    if decoded.defaults.is_empty() {
        Ok(())
    } else {
        Err(ProjectError {
            code: "fsim-default-in-strict-mode",
            detail: format!(
                "the strict parser refuses applied defaults; {} field(s) were omitted",
                decoded.defaults.len()
            ),
            hint: "spell every field explicitly, or use the lenient parser and retain its receipts"
                .to_string(),
        })
    }
}

fn non_canonical(
    src: &str,
    canonical: &str,
    syntax: &str,
    finding: Option<&Violation>,
) -> ProjectError {
    let position = src
        .bytes()
        .zip(canonical.bytes())
        .position(|(a, b)| a != b)
        .unwrap_or_else(|| src.len().min(canonical.len()));
    let detail = format!("{syntax} input differs from the canonical spelling at byte {position}");
    // Re-rendering an unrecognized clause can drop it entirely. Report
    // the cause before suggesting any rewrite of the user's project.
    let (detail, hint) = if let Some(finding) = finding {
        (
            format!("{detail} ({}: {})", finding.code, finding.what),
            finding.fix.clone(),
        )
    } else {
        (
            detail,
            "persist the canonical bytes; use the lenient parser to canonicalize with a receipt"
                .into(),
        )
    };
    ProjectError {
        code: "fsim-non-canonical",
        detail,
        hint,
    }
}

struct Reader<'a> {
    items: &'a [Node],
    at: usize,
}

impl<'a> Reader<'a> {
    fn keyword(&mut self) -> Option<&'a str> {
        if let Some(Node {
            kind: NodeKind::Keyword(k),
            ..
        }) = self.items.get(self.at)
        {
            self.at += 1;
            Some(k)
        } else {
            None
        }
    }

    fn next(&mut self) -> Option<&'a Node> {
        let node = self.items.get(self.at);
        self.at += 1;
        node
    }
}

fn unknown_field(recognition: &mut Vec<Violation>, context: &str, field: &str) {
    recognition.push(Violation {
        code: "project-unknown-field",
        what: format!("`{context}` carries unknown field `{field}`"),
        fix: format!(
            "remove `{field}`; unknown fields are refused so typos cannot silently drop intent"
        ),
    });
}

fn expect_str(node: Option<&Node>, context: &str, out: &mut Vec<Violation>) -> String {
    if let Some(Node {
        kind: NodeKind::Str(s),
        ..
    }) = node
    {
        s.clone()
    } else {
        out.push(Violation {
            code: "project-malformed-clause",
            what: format!("`{context}` expected a string value"),
            fix: format!("spell `{context}` as a double-quoted string"),
        });
        String::new()
    }
}

fn expect_qty(node: Option<&Node>, context: &str, out: &mut Vec<Violation>) -> QtyAny {
    if let Some(Node {
        kind: NodeKind::Qty { value, dims, .. },
        ..
    }) = node
    {
        QtyAny::new(*value, *dims)
    } else {
        out.push(Violation {
            code: "project-malformed-clause",
            what: format!("`{context}` expected a quantity literal"),
            fix: format!("spell `{context}` as a dimensioned quantity (SI base units)"),
        });
        QtyAny::dimensionless(f64::NAN)
    }
}

fn expect_float(node: Option<&Node>, context: &str, out: &mut Vec<Violation>) -> f64 {
    match node {
        Some(Node {
            kind: NodeKind::Float(v),
            ..
        }) => *v,
        Some(Node {
            kind: NodeKind::Int(v),
            ..
        }) => {
            out.push(Violation {
                code: "project-malformed-clause",
                what: format!("`{context}` expected a float literal, got integer {v}"),
                fix: format!("spell `{context}` with a decimal point"),
            });
            #[allow(clippy::cast_precision_loss)]
            {
                *v as f64
            }
        }
        _ => {
            out.push(Violation {
                code: "project-malformed-clause",
                what: format!("`{context}` expected a float literal"),
                fix: format!("spell `{context}` as a decimal number"),
            });
            f64::NAN
        }
    }
}

fn expect_boolean(node: Option<&Node>, context: &str, out: &mut Vec<Violation>) -> bool {
    match node {
        Some(Node {
            kind: NodeKind::Symbol(value),
            ..
        }) if value == "true" => true,
        Some(Node {
            kind: NodeKind::Symbol(value),
            ..
        }) if value == "false" => false,
        _ => {
            out.push(Violation {
                code: "project-malformed-clause",
                what: format!("`{context}` expected symbol `true` or `false`"),
                fix: format!("spell `{context}` as exactly `true` or `false`"),
            });
            false
        }
    }
}

fn expect_vec3(node: Option<&Node>, context: &str, out: &mut Vec<Violation>) -> [f64; 3] {
    let Some(Node {
        kind: NodeKind::List(items),
        ..
    }) = node
    else {
        out.push(Violation {
            code: "project-malformed-clause",
            what: format!("`{context}` expected `(vec3 <x> <y> <z>)`"),
            fix: format!("spell `{context}` as three explicit decimal coordinates"),
        });
        return [f64::NAN; 3];
    };
    if !matches!(
        items.first(),
        Some(Node {
            kind: NodeKind::Symbol(head),
            ..
        }) if head == "vec3"
    ) || items.len() != 4
    {
        out.push(Violation {
            code: "project-malformed-clause",
            what: format!("`{context}` expected exactly `(vec3 <x> <y> <z>)`"),
            fix: format!("spell `{context}` as three explicit decimal coordinates"),
        });
        return [f64::NAN; 3];
    }
    [
        expect_float(items.get(1), &format!("{context}[0]"), out),
        expect_float(items.get(2), &format!("{context}[1]"), out),
        expect_float(items.get(3), &format!("{context}[2]"), out),
    ]
}

fn expect_qty_vec3(node: Option<&Node>, context: &str, out: &mut Vec<Violation>) -> [QtyAny; 3] {
    let Some(Node {
        kind: NodeKind::List(items),
        ..
    }) = node
    else {
        out.push(Violation {
            code: "project-malformed-clause",
            what: format!("`{context}` expected `(vec3 <x-qty> <y-qty> <z-qty>)`"),
            fix: format!("spell `{context}` as three explicit length quantities"),
        });
        return [QtyAny::dimensionless(f64::NAN); 3];
    };
    if !matches!(
        items.first(),
        Some(Node {
            kind: NodeKind::Symbol(head),
            ..
        }) if head == "vec3"
    ) || items.len() != 4
    {
        out.push(Violation {
            code: "project-malformed-clause",
            what: format!("`{context}` expected exactly `(vec3 <x-qty> <y-qty> <z-qty>)`"),
            fix: format!("spell `{context}` as three explicit length quantities"),
        });
        return [QtyAny::dimensionless(f64::NAN); 3];
    }
    [
        expect_qty(items.get(1), &format!("{context}[0]"), out),
        expect_qty(items.get(2), &format!("{context}[1]"), out),
        expect_qty(items.get(3), &format!("{context}[2]"), out),
    ]
}

fn section_name(node: &Node) -> Option<(&str, &[Node])> {
    if let NodeKind::List(items) = &node.kind
        && let Some(Node {
            kind: NodeKind::Symbol(s),
            ..
        }) = items.first()
    {
        return Some((s.as_str(), &items[1..]));
    }
    None
}

/// A malformed number decodes to a NaN placeholder beside its recognition
/// finding, and the canonical printer refuses NaN. The printer's typed code
/// still propagates; the detail and hint lead with that finding, not with
/// "not finite" about a value the document never held.
fn unprintable(error: ProjectError, recognition: &[Violation]) -> ProjectError {
    let Some(first) = recognition.first() else {
        return error;
    };
    ProjectError {
        code: error.code,
        detail: format!(
            "{} ({} recognition finding(s); the document has no canonical form until they are fixed; the printer reported: {})",
            first.what,
            recognition.len(),
            error.detail
        ),
        hint: first.fix.clone(),
    }
}

/// Recognize the envelope AST into a project, collecting recognition-level
/// violations rather than refusing at the first problem.
pub fn recognize(node: &Node) -> Result<DecodedProject, ProjectError> {
    let NodeKind::List(items) = &node.kind else {
        return Err(not_a_project("the document root is not a list"));
    };
    match items.first() {
        Some(Node {
            kind: NodeKind::Symbol(s),
            ..
        }) if s == "fsim-project" => {}
        _ => {
            return Err(not_a_project(
                "the document does not open with `fsim-project`",
            ));
        }
    }
    match (items.get(1), items.get(2)) {
        (
            Some(Node {
                kind: NodeKind::Keyword(k),
                ..
            }),
            Some(Node {
                kind: NodeKind::Int(v),
                ..
            }),
        ) if k == "version" => {
            if u32::try_from(*v) != Ok(FSIM_VERSION) {
                return Err(ProjectError {
                    code: "fsim-unsupported-version",
                    detail: format!("envelope declares version {v}; this reader admits only {FSIM_VERSION}"),
                    hint: "use the explicit, receipted migration path; version semantics are never rewritten implicitly".to_string(),
                });
            }
        }
        _ => {
            return Err(not_a_project(
                "the envelope lacks `:version <int>` in position",
            ));
        }
    }

    let mut spec = ProjectSpec::default();
    let mut recognition = Vec::new();
    let mut defaults = Vec::new();
    for section in &items[3..] {
        let Some((name, body)) = section_name(section) else {
            recognition.push(Violation {
                code: "project-malformed-clause",
                what: "a top-level section is not a `(name ...)` list".to_string(),
                fix: "every section is a list opening with its section symbol".to_string(),
            });
            continue;
        };
        match name {
            "metadata" => spec.metadata = Some(read_metadata(body, &mut recognition)),
            "versions" => spec.versions = Some(read_versions(body, &mut recognition)),
            "seeds" => spec.seeds = read_seeds(body, &mut recognition),
            "budgets" => spec.budgets = Some(read_budgets(body, &mut recognition)),
            "capabilities" => spec.capabilities = Some(read_capabilities(body, &mut recognition)),
            "units" => spec.units = Some(read_units(body, &mut recognition)),
            "geometry" => spec.geometry = Some(read_geometry(body, &mut recognition)),
            "assignments" => {
                spec.assignments = Some(read_assignments(body, &mut recognition));
            }
            "assembly" => spec.assembly = Some(read_assembly(body, &mut recognition)),
            "materials" => spec.materials = Some(read_materials(body, &mut recognition)),
            "interface-cards" => {
                spec.interface_cards = Some(read_interface_cards(body, &mut recognition));
            }
            "perfect-contacts" => {
                spec.perfect_contacts = Some(read_perfect_contacts(body, &mut recognition));
            }
            "power" => spec.power = Some(read_power(body, &mut recognition, &mut defaults)),
            "cooling" => spec.cooling = read_cooling(body, &mut recognition, &mut defaults),
            "envelope" => spec.envelope = Some(read_envelope(body, &mut recognition)),
            "requirements" => spec.requirements = Some(read_requirements(body, &mut recognition)),
            "solver" => spec.solver = Some(read_solver(body, &mut recognition)),
            "outputs" => spec.outputs = Some(read_outputs(body, &mut recognition)),
            "scenario-assembly" => {
                spec.scenario_assembly = Some(scenario_assembly::read(body, &mut recognition));
            }
            other => unknown_field(&mut recognition, "fsim-project", other),
        }
    }

    let canonical = print_sexpr(&spec).map_err(|error| unprintable(error, &recognition))?;
    Ok(DecodedProject {
        spec,
        recognition,
        defaults,
        canonicalization: None,
        canonical,
    })
}

fn not_a_project(detail: &str) -> ProjectError {
    ProjectError {
        code: "fsim-not-a-project",
        detail: detail.to_string(),
        hint: "a .fsim document is `(fsim-project :version N <sections>...)`".to_string(),
    }
}

fn read_pairs<'a>(
    body: &'a [Node],
    context: &str,
    known: &[&str],
    recognition: &mut Vec<Violation>,
) -> Vec<(&'a str, &'a Node)> {
    let mut reader = Reader { items: body, at: 0 };
    let mut pairs = Vec::new();
    while reader.at < body.len() {
        let Some(key) = reader.keyword() else {
            recognition.push(Violation {
                code: "project-malformed-clause",
                what: format!("`{context}` expected a `:keyword value` pair"),
                fix: format!("`{context}` fields are keyword/value pairs in canonical order"),
            });
            break;
        };
        let Some(value) = reader.next() else {
            recognition.push(Violation {
                code: "project-malformed-clause",
                what: format!("`{context}` field `:{key}` has no value"),
                fix: "every keyword takes exactly one value".to_string(),
            });
            break;
        };
        if !known.contains(&key) {
            unknown_field(recognition, context, key);
            if let Some(finding) = recognition.last_mut() {
                let _ = write!(finding.fix, "; `{context}` takes :{}", known.join(", :"));
            }
        } else if pairs.iter().any(|(seen, _)| *seen == key) {
            // `field` reads the first occurrence; a second one must not be
            // dropped without a finding (the lenient path would otherwise
            // canonicalize `:k a :k b` to `:k a` silently).
            recognition.push(Violation {
                code: "project-malformed-clause",
                what: format!("`{context}` declares `:{key}` more than once"),
                fix: format!("declare `:{key}` once; no occurrence is chosen over another"),
            });
        } else {
            pairs.push((key, value));
        }
    }
    pairs
}

fn field<'a>(pairs: &[(&'a str, &'a Node)], key: &str) -> Option<&'a Node> {
    pairs.iter().find(|(k, _)| *k == key).map(|(_, v)| *v)
}

fn invalid_enum(out: &mut Vec<Violation>, field: &'static str, value: &str, allowed: &str) {
    if value.is_empty() {
        return;
    }
    out.push(Violation {
        code: "project-field-enum",
        what: format!("`{field}` has unknown value {value:?}"),
        fix: format!("use one of {allowed}"),
    });
}

fn parse_decision_gate(value: String, out: &mut Vec<Violation>) -> DecisionGate {
    match value.as_str() {
        "scoping-estimate" => DecisionGate::ScopingEstimate,
        "design-selection" => DecisionGate::DesignSelection,
        "compliance-signoff" => DecisionGate::ComplianceSignoff,
        _ => {
            invalid_enum(
                out,
                "metadata.decision-gate",
                &value,
                "`scoping-estimate`, `design-selection`, `compliance-signoff`",
            );
            DecisionGate::ComplianceSignoff
        }
    }
}

fn parse_consequence(value: String, out: &mut Vec<Violation>) -> ConsequenceClass {
    match value.as_str() {
        "advisory" => ConsequenceClass::Advisory,
        "reliability" => ConsequenceClass::Reliability,
        "safety-critical" => ConsequenceClass::SafetyCritical,
        _ => {
            invalid_enum(
                out,
                "metadata.consequence",
                &value,
                "`advisory`, `reliability`, `safety-critical`",
            );
            ConsequenceClass::SafetyCritical
        }
    }
}

fn parse_requirement_direction(value: String, out: &mut Vec<Violation>) -> RequirementDirection {
    match value.as_str() {
        "at-most" => RequirementDirection::AtMost,
        "at-least" => RequirementDirection::AtLeast,
        _ => {
            invalid_enum(out, "t-limit.direction", &value, "`at-most`, `at-least`");
            RequirementDirection::AtMost
        }
    }
}

fn parse_requirement_source_kind(
    value: String,
    field: &'static str,
    out: &mut Vec<Violation>,
) -> RequirementSourceKind {
    match value.as_str() {
        "standard" => RequirementSourceKind::Standard,
        "datasheet" => RequirementSourceKind::Datasheet,
        "internal-policy" => RequirementSourceKind::InternalPolicy,
        "user-declaration" => RequirementSourceKind::UserDeclaration,
        _ => {
            invalid_enum(
                out,
                field,
                &value,
                "`standard`, `datasheet`, `internal-policy`, `user-declaration`",
            );
            RequirementSourceKind::UserDeclaration
        }
    }
}

fn parse_requirement_severity(value: String, out: &mut Vec<Violation>) -> RequirementSeverity {
    match value.as_str() {
        "reliability-derating" => RequirementSeverity::ReliabilityDerating,
        "damage-limit" => RequirementSeverity::DamageLimit,
        "safety-critical" => RequirementSeverity::SafetyCritical,
        _ => {
            invalid_enum(
                out,
                "t-limit.severity",
                &value,
                "`reliability-derating`, `damage-limit`, `safety-critical`",
            );
            RequirementSeverity::SafetyCritical
        }
    }
}

fn read_metadata(body: &[Node], out: &mut Vec<Violation>) -> Metadata {
    let pairs = read_pairs(
        body,
        "metadata",
        &[
            "name",
            "created",
            "context-of-use",
            "intended-decision",
            "decision-gate",
            "consequence",
        ],
        out,
    );
    Metadata {
        name: expect_str(field(&pairs, "name"), "metadata.name", out),
        created: expect_str(field(&pairs, "created"), "metadata.created", out),
        context_of_use: expect_str(
            field(&pairs, "context-of-use"),
            "metadata.context-of-use",
            out,
        ),
        intended_decision: expect_str(
            field(&pairs, "intended-decision"),
            "metadata.intended-decision",
            out,
        ),
        decision_gate: parse_decision_gate(
            expect_str(
                field(&pairs, "decision-gate"),
                "metadata.decision-gate",
                out,
            ),
            out,
        ),
        consequence: parse_consequence(
            expect_str(field(&pairs, "consequence"), "metadata.consequence", out),
            out,
        ),
    }
}

fn read_versions(body: &[Node], out: &mut Vec<Violation>) -> Versions {
    let pairs = read_pairs(
        body,
        "versions",
        &["schema", "constellation", "workspace"],
        out,
    );
    let schema = if let Some(Node {
        kind: NodeKind::Int(v),
        ..
    }) = field(&pairs, "schema")
    {
        u32::try_from(*v).unwrap_or(0)
    } else {
        out.push(Violation {
            code: "project-malformed-clause",
            what: "`versions.schema` expected an integer".to_string(),
            fix: "spell `versions.schema` as the integer schema version".to_string(),
        });
        0
    };
    Versions {
        schema,
        constellation: expect_str(
            field(&pairs, "constellation"),
            "versions.constellation",
            out,
        ),
        workspace: expect_str(field(&pairs, "workspace"), "versions.workspace", out),
    }
}

fn read_seeds(body: &[Node], out: &mut Vec<Violation>) -> Option<Seeds> {
    let pairs = read_pairs(body, "seeds", &["root"], out);
    if let Some(Node {
        kind: NodeKind::Seed(v),
        ..
    }) = field(&pairs, "root")
    {
        Some(Seeds { root: *v })
    } else {
        out.push(Violation {
            code: "project-malformed-clause",
            what: "`seeds.root` expected a 0x-prefixed seed literal".to_string(),
            fix: "spell the root seed as `0x...` hex fitting u64".to_string(),
        });
        None
    }
}

fn read_budgets(body: &[Node], out: &mut Vec<Violation>) -> Budgets {
    let pairs = read_pairs(
        body,
        "budgets",
        &["solve-time", "memory-bytes", "accuracy-rel"],
        out,
    );
    let memory_bytes = match field(&pairs, "memory-bytes") {
        Some(Node {
            kind: NodeKind::Int(v),
            ..
        }) if *v >= 0 => u64::try_from(*v).unwrap_or(0),
        _ => {
            out.push(Violation {
                code: "project-malformed-clause",
                what: "`budgets.memory-bytes` expected a non-negative integer".to_string(),
                fix: "state the memory budget in bytes".to_string(),
            });
            0
        }
    };
    Budgets {
        solve_time: expect_qty(field(&pairs, "solve-time"), "budgets.solve-time", out),
        memory_bytes,
        accuracy_rel: expect_float(field(&pairs, "accuracy-rel"), "budgets.accuracy-rel", out),
    }
}

fn read_capabilities(body: &[Node], out: &mut Vec<Violation>) -> Vec<String> {
    let mut capabilities = Vec::new();
    for node in body {
        match &node.kind {
            NodeKind::Str(s) => capabilities.push(s.clone()),
            _ => out.push(Violation {
                code: "project-malformed-clause",
                what: "`capabilities` entries must be strings".to_string(),
                fix: "list required capability ids as strings".to_string(),
            }),
        }
    }
    capabilities
}

fn read_units(body: &[Node], out: &mut Vec<Violation>) -> UnitsDoctrine {
    let pairs = read_pairs(body, "units", &["storage", "display"], out);
    UnitsDoctrine {
        storage: expect_str(field(&pairs, "storage"), "units.storage", out),
        display: expect_str(field(&pairs, "display"), "units.display", out),
    }
}

fn read_geometry(body: &[Node], out: &mut Vec<Violation>) -> Vec<GeometryArtifact> {
    let mut artifacts = Vec::new();
    for node in body {
        let Some(("artifact", inner)) = section_name(node) else {
            out.push(Violation {
                code: "project-malformed-clause",
                what: "`geometry` rows must be `(artifact ...)`".to_string(),
                fix: "reference imported artifacts through their quarantine receipts".to_string(),
            });
            continue;
        };
        let pairs = read_pairs(
            inner,
            "artifact",
            &[
                "role",
                "format",
                "source-hash",
                "parser",
                "surface-offset-m",
                "offset-basis",
                "offset-source",
            ],
            out,
        );
        let surface_offset = match [
            field(&pairs, "surface-offset-m"),
            field(&pairs, "offset-basis"),
            field(&pairs, "offset-source"),
        ] {
            [None, None, None] => None,
            [Some(offset), Some(basis), Some(source)] => Some(SurfaceOffset {
                offset_m: expect_float(Some(offset), "artifact.surface-offset-m", out),
                basis: expect_str(Some(basis), "artifact.offset-basis", out),
                source: expect_str(Some(source), "artifact.offset-source", out),
            }),
            _ => {
                out.push(Violation {
                    code: "project-malformed-clause",
                    what: "a surface offset needs `:surface-offset-m`, `:offset-basis` and `:offset-source` together".to_string(),
                    fix: "declare all three keys, or none".to_string(),
                });
                None
            }
        };
        let source_hash = {
            let raw = expect_str(field(&pairs, "source-hash"), "artifact.source-hash", out);
            match u64::from_str_radix(&raw, 16) {
                Ok(v) if raw.len() == 16 => v,
                _ => {
                    out.push(Violation {
                        code: "project-malformed-clause",
                        what: format!("artifact source-hash `{raw}` is not 16 hex digits"),
                        fix: "copy the import receipt's source hash as 16 lowercase hex digits"
                            .to_string(),
                    });
                    0
                }
            }
        };
        artifacts.push(GeometryArtifact {
            role: expect_str(field(&pairs, "role"), "artifact.role", out),
            format: expect_str(field(&pairs, "format"), "artifact.format", out),
            source_hash,
            parser_version: expect_str(field(&pairs, "parser"), "artifact.parser", out),
            surface_offset,
        });
    }
    artifacts
}

fn read_assignments(body: &[Node], out: &mut Vec<Violation>) -> Vec<GeometryAssignment> {
    let mut assignments = Vec::new();
    for node in body {
        let Some(("assign", inner)) = section_name(node) else {
            out.push(Violation {
                code: "project-malformed-clause",
                what: "`assignments` rows must be `(assign ...)`".to_string(),
                fix: "declare one artifact, target, length unit, selector, and overlap policy per row"
                    .to_string(),
            });
            continue;
        };
        let pairs = read_pairs(
            inner,
            "assign",
            &[
                "artifact",
                "target",
                "length-unit",
                "selector",
                "allow-overlap",
            ],
            out,
        );
        assignments.push(GeometryAssignment {
            artifact: expect_str(field(&pairs, "artifact"), "assign.artifact", out),
            target: expect_str(field(&pairs, "target"), "assign.target", out),
            length_unit: expect_str(field(&pairs, "length-unit"), "assign.length-unit", out),
            selector: read_selector(field(&pairs, "selector"), out),
            allow_overlap: expect_boolean(
                field(&pairs, "allow-overlap"),
                "assign.allow-overlap",
                out,
            ),
        });
    }
    assignments
}

fn read_selector(node: Option<&Node>, out: &mut Vec<Violation>) -> MeshSelector {
    let Some(node) = node else {
        out.push(Violation {
            code: "project-malformed-clause",
            what: "`assign.selector` is missing".to_string(),
            fix: "declare one named, geometric, datum, or acknowledged explicit-face selector"
                .to_string(),
        });
        return MeshSelector::NamedGroup {
            name: String::new(),
        };
    };
    let Some((kind, body)) = section_name(node) else {
        out.push(Violation {
            code: "project-malformed-clause",
            what: "`assign.selector` must be a selector list".to_string(),
            fix: "use `(named-group ...)`, `(half-space ...)`, `(box ...)`, `(cylinder ...)`, `(nearest-datum ...)`, or `(explicit-face-set ...)`".to_string(),
        });
        return MeshSelector::NamedGroup {
            name: String::new(),
        };
    };
    match kind {
        "named-group" => {
            let pairs = read_pairs(body, kind, &["name"], out);
            MeshSelector::NamedGroup {
                name: expect_str(field(&pairs, "name"), "named-group.name", out),
            }
        }
        "half-space" => {
            let pairs = read_pairs(body, kind, &["normal", "offset", "side", "tolerance"], out);
            let side = match field(&pairs, "side") {
                Some(Node {
                    kind: NodeKind::Symbol(side),
                    ..
                }) if side == "at-most" => HalfSpaceSide::AtMost,
                Some(Node {
                    kind: NodeKind::Symbol(side),
                    ..
                }) if side == "at-least" => HalfSpaceSide::AtLeast,
                _ => {
                    out.push(Violation {
                        code: "project-malformed-clause",
                        what: "`half-space.side` must be `at-most` or `at-least`".to_string(),
                        fix: "state which closed half-space the selector admits".to_string(),
                    });
                    HalfSpaceSide::AtMost
                }
            };
            MeshSelector::HalfSpace {
                normal: expect_vec3(field(&pairs, "normal"), "half-space.normal", out),
                offset: expect_float(field(&pairs, "offset"), "half-space.offset", out),
                side,
                tolerance: expect_float(field(&pairs, "tolerance"), "half-space.tolerance", out),
            }
        }
        "box" => {
            let pairs = read_pairs(body, kind, &["min", "max", "tolerance"], out);
            MeshSelector::Box {
                min: expect_vec3(field(&pairs, "min"), "box.min", out),
                max: expect_vec3(field(&pairs, "max"), "box.max", out),
                tolerance: expect_float(field(&pairs, "tolerance"), "box.tolerance", out),
            }
        }
        "cylinder" => {
            let pairs = read_pairs(
                body,
                kind,
                &[
                    "origin",
                    "axis",
                    "radius",
                    "axial-min",
                    "axial-max",
                    "tolerance",
                ],
                out,
            );
            MeshSelector::Cylinder {
                origin: expect_vec3(field(&pairs, "origin"), "cylinder.origin", out),
                axis: expect_vec3(field(&pairs, "axis"), "cylinder.axis", out),
                radius: expect_float(field(&pairs, "radius"), "cylinder.radius", out),
                axial_min: expect_float(field(&pairs, "axial-min"), "cylinder.axial-min", out),
                axial_max: expect_float(field(&pairs, "axial-max"), "cylinder.axial-max", out),
                tolerance: expect_float(field(&pairs, "tolerance"), "cylinder.tolerance", out),
            }
        }
        "nearest-datum" => {
            let pairs = read_pairs(body, kind, &["point", "max-distance", "tolerance"], out);
            MeshSelector::NearestDatum {
                point: expect_vec3(field(&pairs, "point"), "nearest-datum.point", out),
                max_distance: expect_float(
                    field(&pairs, "max-distance"),
                    "nearest-datum.max-distance",
                    out,
                ),
                tolerance: expect_float(field(&pairs, "tolerance"), "nearest-datum.tolerance", out),
            }
        }
        "explicit-face-set" => {
            let pairs = read_pairs(body, kind, &["faces", "fragility-acknowledged"], out);
            MeshSelector::ExplicitFaceSet {
                faces: read_faces(field(&pairs, "faces"), out),
                fragility_acknowledged: expect_boolean(
                    field(&pairs, "fragility-acknowledged"),
                    "explicit-face-set.fragility-acknowledged",
                    out,
                ),
            }
        }
        other => {
            unknown_field(out, "assign.selector", other);
            MeshSelector::NamedGroup {
                name: String::new(),
            }
        }
    }
}

fn read_faces(node: Option<&Node>, out: &mut Vec<Violation>) -> Vec<u32> {
    let Some(Node {
        kind: NodeKind::List(items),
        ..
    }) = node
    else {
        out.push(Violation {
            code: "project-malformed-clause",
            what: "`explicit-face-set.faces` expected `(faces <ordinal>...)`".to_string(),
            fix: "list non-negative u32 face ordinals and acknowledge their remeshing fragility"
                .to_string(),
        });
        return Vec::new();
    };
    if !matches!(
        items.first(),
        Some(Node {
            kind: NodeKind::Symbol(head),
            ..
        }) if head == "faces"
    ) {
        out.push(Violation {
            code: "project-malformed-clause",
            what: "`explicit-face-set.faces` list must open with `faces`".to_string(),
            fix: "spell the value as `(faces <ordinal>...)`".to_string(),
        });
        return Vec::new();
    }
    let mut faces = Vec::new();
    for item in &items[1..] {
        let Node {
            kind: NodeKind::Int(value),
            ..
        } = item
        else {
            out.push(Violation {
                code: "project-malformed-clause",
                what: "`explicit-face-set.faces` contains a non-u32 ordinal".to_string(),
                fix: "list only non-negative face ordinals that fit u32".to_string(),
            });
            continue;
        };
        match u32::try_from(*value) {
            Ok(face) => faces.push(face),
            Err(_) => out.push(Violation {
                code: "project-malformed-clause",
                what: "`explicit-face-set.faces` contains a non-u32 ordinal".to_string(),
                fix: "list only non-negative face ordinals that fit u32".to_string(),
            }),
        }
    }
    faces
}

fn read_assembly(body: &[Node], out: &mut Vec<Violation>) -> Vec<EntityDecl> {
    let mut declarations = Vec::new();
    for node in body {
        let Some((kind, inner)) = section_name(node) else {
            out.push(Violation {
                code: "project-malformed-clause",
                what: "`assembly` rows must be entity declaration lists".to_string(),
                fix: "declare `(assembly-decl ...)`, `(part ...)`, `(region ...)`, `(surface ...)`, or `(interface ...)`".to_string(),
            });
            continue;
        };
        let known: &[&str] = match kind {
            "assembly-decl" => &["name", "display", "id"],
            "part" | "region" | "surface" => &["parent", "name", "display", "id"],
            "interface" => &["parent", "name", "display", "from", "to", "id"],
            other => {
                unknown_field(out, "assembly", other);
                continue;
            }
        };
        let pairs = read_pairs(inner, kind, known, out);
        let name = expect_str(field(&pairs, "name"), &format!("{kind}.name"), out);
        let display = expect_str(field(&pairs, "display"), &format!("{kind}.display"), out);
        let expect_id = field(&pairs, "id").map(|node| expect_str(Some(node), "id", out));
        let declaration = match kind {
            "assembly-decl" => EntityDecl::Assembly {
                name,
                display,
                expect_id,
            },
            "part" => EntityDecl::Part {
                parent: expect_str(field(&pairs, "parent"), "part.parent", out),
                name,
                display,
                expect_id,
            },
            "region" => EntityDecl::Region {
                parent: expect_str(field(&pairs, "parent"), "region.parent", out),
                name,
                display,
                expect_id,
            },
            "surface" => EntityDecl::Surface {
                parent: expect_str(field(&pairs, "parent"), "surface.parent", out),
                name,
                display,
                expect_id,
            },
            "interface" => EntityDecl::Interface {
                parent: expect_str(field(&pairs, "parent"), "interface.parent", out),
                name,
                display,
                from: expect_str(field(&pairs, "from"), "interface.from", out),
                to: expect_str(field(&pairs, "to"), "interface.to", out),
                expect_id,
            },
            _ => unreachable!("kind was matched above"),
        };
        declarations.push(declaration);
    }
    declarations
}

fn read_materials(body: &[Node], out: &mut Vec<Violation>) -> Vec<MaterialBinding> {
    let mut bindings = Vec::new();
    for node in body {
        let Some(("binding", inner)) = section_name(node) else {
            out.push(Violation {
                code: "project-malformed-clause",
                what: "`materials` rows must be `(binding ...)`".to_string(),
                fix: "bind matdb cards with `(binding :region ... :card ... :state ... :temp-lo ... :temp-hi ... :source ...)`".to_string(),
            });
            continue;
        };
        let pairs = read_pairs(
            inner,
            "binding",
            &[
                "region",
                "card",
                "claim",
                "state",
                "temp-lo",
                "temp-hi",
                "source",
                "conductivity-tolerance-rel",
                "tolerance-basis",
                "tolerance-source",
                "query-at",
            ],
            out,
        );
        let tolerance_fields = [
            field(&pairs, "conductivity-tolerance-rel"),
            field(&pairs, "tolerance-basis"),
            field(&pairs, "tolerance-source"),
        ];
        let conductivity_tolerance = match tolerance_fields {
            [None, None, None] => None,
            [Some(rel), Some(basis), Some(source)] => Some(MaterialTolerance {
                rel: expect_float(Some(rel), "binding.conductivity-tolerance-rel", out),
                basis: expect_str(Some(basis), "binding.tolerance-basis", out),
                source: expect_str(Some(source), "binding.tolerance-source", out),
            }),
            _ => {
                out.push(Violation {
                    code: "project-malformed-clause",
                    what: "a conductivity tolerance needs `:conductivity-tolerance-rel`, `:tolerance-basis` and `:tolerance-source` together".to_string(),
                    fix: "declare all three keys, or none".to_string(),
                });
                None
            }
        };
        bindings.push(MaterialBinding {
            region: expect_str(field(&pairs, "region"), "binding.region", out),
            card: expect_str(field(&pairs, "card"), "binding.card", out),
            claim: field(&pairs, "claim").map(|node| expect_str(Some(node), "binding.claim", out)),
            state: expect_str(field(&pairs, "state"), "binding.state", out),
            temp_lo: expect_qty(field(&pairs, "temp-lo"), "binding.temp-lo", out),
            temp_hi: expect_qty(field(&pairs, "temp-hi"), "binding.temp-hi", out),
            source: expect_str(field(&pairs, "source"), "binding.source", out),
            conductivity_tolerance,
            query_at: read_conditions(field(&pairs, "query-at"), out),
        });
    }
    bindings
}

/// `:query-at (axis value axis value ...)`, spelled as in an assembly file.
fn read_conditions(node: Option<&Node>, out: &mut Vec<Violation>) -> Vec<(String, QtyAny)> {
    let Some(node) = node else {
        return Vec::new();
    };
    let rows = if let NodeKind::List(items) = &node.kind {
        let (pairs, rest) = items.as_chunks::<2>();
        let read = pairs
            .iter()
            .map(|[axis, value]| match (&axis.kind, &value.kind) {
                (NodeKind::Symbol(axis), NodeKind::Float(value)) => {
                    Some((axis.clone(), QtyAny::dimensionless(*value)))
                }
                (NodeKind::Symbol(axis), NodeKind::Qty { value, dims, .. }) => {
                    Some((axis.clone(), QtyAny::new(*value, *dims)))
                }
                _ => None,
            });
        read.collect::<Option<Vec<_>>>()
            .filter(|rows| rest.is_empty() && !rows.is_empty())
    } else {
        None
    };
    rows.unwrap_or_else(|| {
        out.push(Violation {
            code: "project-malformed-clause",
            what: "`binding.query-at` expected pairs of a condition and its value".to_string(),
            fix: "write `:query-at (source-phase-liquid 0.0 bulk-density 41.0kg·m^-3)`: the card's own names, a decimal point in plain numbers, units on the others".to_string(),
        });
        Vec::new()
    })
}

fn read_interface_cards(body: &[Node], out: &mut Vec<Violation>) -> Vec<InterfaceCardBinding> {
    let mut bindings = Vec::new();
    for node in body {
        let Some(("card", inner)) = section_name(node) else {
            out.push(Violation {
                code: "project-malformed-clause",
                what: "`interface-cards` rows must be `(card ...)`".to_string(),
                fix: "bind TIM/contact cards with `(card :interface ... :card ... :source ...)`"
                    .to_string(),
            });
            continue;
        };
        let pairs = read_pairs(
            inner,
            "card",
            &[
                "interface",
                "card",
                "claim",
                "source",
                "class",
                "bolt-count",
                "torque",
                "torque-half-width",
                "pattern",
                "thickness",
                "thickness-half-width",
                "pressure",
                "pressure-half-width",
                "finish",
                "gap",
                "gap-half-width",
                "fluid",
            ],
            out,
        );
        let class = expect_str(field(&pairs, "class"), "card.class", out);
        let state = match class.as_str() {
            "bolted-with-pattern" => {
                let bolt_count = match field(&pairs, "bolt-count") {
                    Some(Node {
                        kind: NodeKind::Int(value),
                        ..
                    }) => u32::try_from(*value).unwrap_or_else(|_| {
                        out.push(Violation {
                            code: "project-malformed-clause",
                            what: "`card.bolt-count` must fit a nonnegative u32".to_string(),
                            fix: "state the exact positive fastener count".to_string(),
                        });
                        0
                    }),
                    _ => {
                        out.push(Violation {
                            code: "project-malformed-clause",
                            what: "`card.bolt-count` expected an integer".to_string(),
                            fix: "state the exact positive fastener count".to_string(),
                        });
                        0
                    }
                };
                InterfaceState::BoltedWithPattern {
                    bolt_count,
                    torque: expect_qty(field(&pairs, "torque"), "card.torque", out),
                    torque_half_width: expect_qty(
                        field(&pairs, "torque-half-width"),
                        "card.torque-half-width",
                        out,
                    ),
                    pattern: expect_str(field(&pairs, "pattern"), "card.pattern", out),
                }
            }
            "adhesive" | "tim" => {
                let thickness = expect_qty(field(&pairs, "thickness"), "card.thickness", out);
                let thickness_half_width = expect_qty(
                    field(&pairs, "thickness-half-width"),
                    "card.thickness-half-width",
                    out,
                );
                if class == "adhesive" {
                    InterfaceState::Adhesive {
                        thickness,
                        thickness_half_width,
                    }
                } else {
                    InterfaceState::Tim {
                        thickness,
                        thickness_half_width,
                    }
                }
            }
            "dry-contact" => InterfaceState::DryContact {
                pressure: expect_qty(field(&pairs, "pressure"), "card.pressure", out),
                pressure_half_width: expect_qty(
                    field(&pairs, "pressure-half-width"),
                    "card.pressure-half-width",
                    out,
                ),
                finish: expect_str(field(&pairs, "finish"), "card.finish", out),
            },
            "gap-with-fluid" => InterfaceState::GapWithFluid {
                gap: expect_qty(field(&pairs, "gap"), "card.gap", out),
                gap_half_width: expect_qty(
                    field(&pairs, "gap-half-width"),
                    "card.gap-half-width",
                    out,
                ),
                fluid: expect_str(field(&pairs, "fluid"), "card.fluid", out),
            },
            _ => {
                out.push(Violation {
                    code: "project-interface-class",
                    what: format!("interface card declares unknown class `{class}`"),
                    fix: "use bolted-with-pattern, adhesive, tim, dry-contact, or gap-with-fluid"
                        .to_string(),
                });
                InterfaceState::Tim {
                    thickness: expect_qty(field(&pairs, "thickness"), "card.thickness", out),
                    thickness_half_width: expect_qty(
                        field(&pairs, "thickness-half-width"),
                        "card.thickness-half-width",
                        out,
                    ),
                }
            }
        };
        let class_fields: &[&str] = match class.as_str() {
            "bolted-with-pattern" => &["bolt-count", "torque", "torque-half-width", "pattern"],
            "adhesive" | "tim" => &["thickness", "thickness-half-width"],
            "dry-contact" => &["pressure", "pressure-half-width", "finish"],
            "gap-with-fluid" => &["gap", "gap-half-width", "fluid"],
            _ => &[],
        };
        for (key, _) in &pairs {
            if !matches!(*key, "interface" | "card" | "claim" | "source" | "class")
                && !class_fields.contains(key)
            {
                out.push(Violation {
                    code: "project-interface-state-field",
                    what: format!("interface class `{class}` does not admit state field `:{key}`"),
                    fix: format!(
                        "remove `:{key}` or select the interface class that owns that parameter"
                    ),
                });
            }
        }
        bindings.push(InterfaceCardBinding {
            interface: expect_str(field(&pairs, "interface"), "card.interface", out),
            card: expect_str(field(&pairs, "card"), "card.card", out),
            claim: field(&pairs, "claim").map(|node| expect_str(Some(node), "card.claim", out)),
            source: expect_str(field(&pairs, "source"), "card.source", out),
            state,
        });
    }
    bindings
}

fn read_perfect_contacts(body: &[Node], out: &mut Vec<Violation>) -> Vec<PerfectContactBinding> {
    let mut bindings = Vec::new();
    for node in body {
        let Some(("contact", inner)) = section_name(node) else {
            out.push(Violation {
                code: "project-malformed-clause",
                what: "`perfect-contacts` rows must be `(contact ...)`".to_string(),
                fix: "declare deliberate idealization with `(contact :interface ... :authority ... :rationale ...)`"
                    .to_string(),
            });
            continue;
        };
        let pairs = read_pairs(
            inner,
            "contact",
            &["interface", "authority", "rationale"],
            out,
        );
        bindings.push(PerfectContactBinding {
            interface: expect_str(field(&pairs, "interface"), "contact.interface", out),
            authority: expect_str(field(&pairs, "authority"), "contact.authority", out),
            rationale: expect_str(field(&pairs, "rationale"), "contact.rationale", out),
        });
    }
    bindings
}

fn read_power(
    body: &[Node],
    out: &mut Vec<Violation>,
    defaults: &mut Vec<DefaultReceipt>,
) -> Vec<PowerDissipation> {
    let mut rows = Vec::new();
    for node in body {
        let Some(("dissipation", inner)) = section_name(node) else {
            out.push(Violation {
                code: "project-malformed-clause",
                what: "`power` rows must be `(dissipation ...)`".to_string(),
                fix: "declare `(dissipation :region ... :watts ... :duty ...)`".to_string(),
            });
            continue;
        };
        let pairs = read_pairs(inner, "dissipation", &["region", "watts", "duty"], out);
        let region = expect_str(field(&pairs, "region"), "dissipation.region", out);
        let duty = if let Some(node) = field(&pairs, "duty") {
            expect_float(Some(node), "dissipation.duty", out)
        } else {
            defaults.push(DefaultReceipt {
                field: format!("power.dissipation[{region}].duty"),
                value: "1.0".to_string(),
                rationale: "continuous dissipation is the conservative thermal assumption; \
                            any other duty must be stated",
            });
            1.0
        };
        rows.push(PowerDissipation {
            region,
            watts: expect_qty(field(&pairs, "watts"), "dissipation.watts", out),
            duty,
        });
    }
    rows
}

fn read_cooling(
    body: &[Node],
    out: &mut Vec<Violation>,
    defaults: &mut Vec<DefaultReceipt>,
) -> Option<Cooling> {
    let mut fans = Vec::new();
    let mut vents = Vec::new();
    let mut leakage = None;
    let mut airflow_leakage = None;
    let mut fan_efficiency = None;
    let mut fan_system = None;
    let mut conduction = None;
    for node in body {
        match section_name(node) {
            Some(("fans", inner)) => {
                for fan_node in inner {
                    let Some(("fan", fan_body)) = section_name(fan_node) else {
                        out.push(Violation {
                            code: "project-malformed-clause",
                            what: "`cooling.fans` rows must be `(fan ...)`".to_string(),
                            fix: "declare `(fan :name ... :flow ... :static-pressure ...)`"
                                .to_string(),
                        });
                        continue;
                    };
                    let pairs = read_pairs(
                        fan_body,
                        "fan",
                        &["name", "flow", "static-pressure", "curve"],
                        out,
                    );
                    let name = expect_str(field(&pairs, "name"), "fan.name", out);
                    let curve = field(&pairs, "curve")
                        .and_then(|node| read_fan_curve(node, &name, out, defaults));
                    fans.push(Fan {
                        name,
                        flow: expect_qty(field(&pairs, "flow"), "fan.flow", out),
                        static_pressure: expect_qty(
                            field(&pairs, "static-pressure"),
                            "fan.static-pressure",
                            out,
                        ),
                        curve,
                    });
                }
            }
            Some(("vents", inner)) => {
                for vent_node in inner {
                    let Some(("vent", vent_body)) = section_name(vent_node) else {
                        out.push(Violation {
                            code: "project-malformed-clause",
                            what: "`cooling.vents` rows must be `(vent ...)`".to_string(),
                            fix: "declare `(vent :region ... :area ...)`".to_string(),
                        });
                        continue;
                    };
                    let pairs = read_pairs(vent_body, "vent", &["region", "area"], out);
                    vents.push(Vent {
                        region: expect_str(field(&pairs, "region"), "vent.region", out),
                        area: expect_qty(field(&pairs, "area"), "vent.area", out),
                    });
                }
            }
            Some(("leakage", inner)) => {
                let pairs = read_pairs(inner, "leakage", &["watts"], out);
                leakage = Some(expect_qty(field(&pairs, "watts"), "leakage.watts", out));
            }
            Some(("airflow-leakage", inner)) => {
                let pairs = read_pairs(inner, "airflow-leakage", &["area"], out);
                airflow_leakage = Some(AirflowLeakage {
                    area: expect_qty(field(&pairs, "area"), "airflow-leakage.area", out),
                });
            }
            Some(("fan-system", inner)) => {
                fan_system = read_fan_system(inner, out, defaults);
            }
            Some(("conduction", inner)) => {
                conduction = read_conduction(inner, out);
            }
            Some(("fan-efficiency", inner)) => {
                let pairs = read_pairs(
                    inner,
                    "fan-efficiency",
                    &[
                        "static",
                        "total",
                        "half-width",
                        "outlet-area-per-fan",
                        "source",
                        "source-id",
                    ],
                    out,
                );
                let (basis, nominal) = match (field(&pairs, "static"), field(&pairs, "total")) {
                    (Some(value), None) => (
                        FanEfficiencyBasis::Static,
                        expect_float(Some(value), "fan-efficiency.static", out),
                    ),
                    (None, Some(value)) => (
                        FanEfficiencyBasis::Total,
                        expect_float(Some(value), "fan-efficiency.total", out),
                    ),
                    _ => {
                        out.push(Violation {
                            code: "project-fan-efficiency-basis",
                            what: "fan efficiency must declare exactly one pressure basis"
                                .to_string(),
                            fix:
                                "use :static or :total; total power also needs :outlet-area-per-fan"
                                    .to_string(),
                        });
                        (FanEfficiencyBasis::Static, 0.0)
                    }
                };
                fan_efficiency = Some(FanEfficiency {
                    nominal,
                    basis,
                    half_width: expect_float(
                        field(&pairs, "half-width"),
                        "fan-efficiency.half-width",
                        out,
                    ),
                    outlet_area_per_fan: field(&pairs, "outlet-area-per-fan").map(|node| {
                        expect_qty(Some(node), "fan-efficiency.outlet-area-per-fan", out)
                    }),
                    source: expect_str(field(&pairs, "source"), "fan-efficiency.source", out),
                    source_id: expect_str(
                        field(&pairs, "source-id"),
                        "fan-efficiency.source-id",
                        out,
                    ),
                });
            }
            _ => {
                out.push(Violation {
                    code: "project-unknown-field",
                    what: "`cooling` carries an unknown subsection".to_string(),
                    fix: "cooling contains exactly `(fans ...)`, `(vents ...)`, \
                          `(leakage ...)`, `(airflow-leakage ...)`, `(fan-system ...)`, \
                          and optionally `(conduction ...)` and `(fan-efficiency ...)`"
                        .to_string(),
                });
            }
        }
    }
    let Some(leakage) = leakage else {
        out.push(Violation {
            code: "project-malformed-clause",
            what: "`cooling` lacks its `(leakage :watts ...)` declaration".to_string(),
            fix: "state leakage explicitly, even `0 W`; absence of leakage is a claim".to_string(),
        });
        return None;
    };
    Some(Cooling {
        fans,
        vents,
        leakage,
        airflow_leakage,
        fan_system,
        conduction,
        fan_efficiency,
    })
}

fn read_airflow_correlation(
    node: Option<&Node>,
    out: &mut Vec<Violation>,
) -> Option<AirflowCorrelation> {
    if let Some(("rectangular-channel", body)) = node.and_then(section_name) {
        let pairs = read_pairs(body, "rectangular-channel", &["card", "aspect-ratio"], out);
        return Some(AirflowCorrelation::RectangularChannel {
            card: expect_str(field(&pairs, "card"), "rectangular-channel.card", out),
            aspect_ratio: expect_float(
                field(&pairs, "aspect-ratio"),
                "rectangular-channel.aspect-ratio",
                out,
            ),
        });
    }
    let Some(("tube-bank", body)) = node.and_then(section_name) else {
        return Some(expect_str(node, "conduction.boundary.correlation", out).into());
    };
    let pairs = read_pairs(
        body,
        "tube-bank",
        &[
            "layout",
            "rows",
            "diameter",
            "transverse-pitch",
            "longitudinal-pitch",
        ],
        out,
    );
    let layout = match expect_str(field(&pairs, "layout"), "tube-bank.layout", out).as_str() {
        "inline" => TubeBankLayout::Inline,
        "staggered" => TubeBankLayout::Staggered,
        other => {
            out.push(Violation {
                code: "project-conduction-tube-bank-layout",
                what: format!("unknown tube-bank layout {other:?}"),
                fix: "choose `inline` or `staggered` explicitly".into(),
            });
            return None;
        }
    };
    let rows = field(&pairs, "rows").and_then(|node| match node.kind {
        NodeKind::Int(n) => u32::try_from(n).ok(),
        _ => None,
    });
    let Some(rows) = rows else {
        out.push(Violation {
            code: "project-conduction-tube-bank-rows",
            what: "the tube bank needs an integer streamwise row count".into(),
            fix: "use a positive integer row count within the card domain".into(),
        });
        return None;
    };
    let mut length = |key: &str| -> Option<Length> {
        let quantity = expect_qty(field(&pairs, key), &format!("tube-bank.{key}"), out);
        quantity
            .to_typed()
            .map_err(|_| {
                out.push(Violation {
                    code: "project-conduction-tube-bank-length",
                    what: format!("tube-bank {key} must be a length"),
                    fix: "supply a dimensioned length in metres".into(),
                });
            })
            .ok()
    };
    let bank = TubeBankGeometry::try_new(
        layout,
        rows,
        length("diameter")?,
        length("transverse-pitch")?,
        length("longitudinal-pitch")?,
    );
    match bank {
        Ok(bank) => Some(AirflowCorrelation::TubeBank(bank)),
        Err(error) => {
            out.push(Violation {
                code: "project-conduction-tube-bank-geometry",
                what: error.to_string(),
                fix: "check row count, tube clearance and pitch ratios against the selected bank card".into(),
            });
            None
        }
    }
}

fn read_conduction(body: &[Node], out: &mut Vec<Violation>) -> Option<ConductionSetup> {
    let pairs = read_pairs(
        body,
        "conduction",
        &[
            "adiabatic-remainder",
            "regions",
            "boundaries",
            "radiation",
            "enclosure-radiation",
            "transient",
        ],
        out,
    );
    let adiabatic_remainder = expect_boolean(
        field(&pairs, "adiabatic-remainder"),
        "conduction.adiabatic-remainder",
        out,
    );

    let mut regions = Vec::new();
    match field(&pairs, "regions").and_then(section_name) {
        Some(("regions", rows)) => {
            for region_node in rows {
                let Some(("region", region_body)) = section_name(region_node) else {
                    out.push(Violation {
                        code: "project-malformed-clause",
                        what: "`conduction.regions` rows must be `(region ...)`".to_string(),
                        fix: "declare `(region :name ... :seed (vec3 <x-qty> <y-qty> <z-qty>))`"
                            .to_string(),
                    });
                    continue;
                };
                let region_pairs =
                    read_pairs(region_body, "conduction.region", &["name", "seed"], out);
                let name = expect_str(field(&region_pairs, "name"), "conduction.region.name", out);
                let seed =
                    expect_qty_vec3(field(&region_pairs, "seed"), "conduction.region.seed", out);
                regions.push(ConductionRegion { region: name, seed });
            }
        }
        _ => out.push(Violation {
            code: "project-malformed-clause",
            what: "`conduction.regions` must be a `(regions ...)` list".to_string(),
            fix: "declare one `(region :name ... :seed (vec3 ...))` row per volumetric region"
                .to_string(),
        }),
    }

    let mut boundaries = Vec::new();
    let mut coefficient_errors = Vec::new();
    match field(&pairs, "boundaries").and_then(section_name) {
        Some(("boundaries", rows)) => {
            for boundary_node in rows {
                match section_name(boundary_node) {
                    Some(("fixed-temperature", b_body)) => {
                        let b_pairs = read_pairs(
                            b_body,
                            "fixed-temperature",
                            &["target", "temperature"],
                            out,
                        );
                        let target = expect_str(
                            field(&b_pairs, "target"),
                            "conduction.boundary.target",
                            out,
                        );
                        let temperature = expect_qty(
                            field(&b_pairs, "temperature"),
                            "conduction.boundary.temperature",
                            out,
                        );
                        boundaries.push(ThermalBoundary {
                            target,
                            condition: ThermalBoundaryCondition::FixedTemperature { temperature },
                        });
                    }
                    Some(("heat-flux", b_body)) => {
                        let b_pairs =
                            read_pairs(b_body, "heat-flux", &["target", "outward-flux"], out);
                        let target = expect_str(
                            field(&b_pairs, "target"),
                            "conduction.boundary.target",
                            out,
                        );
                        let outward_flux = expect_qty(
                            field(&b_pairs, "outward-flux"),
                            "conduction.boundary.outward-flux",
                            out,
                        );
                        boundaries.push(ThermalBoundary {
                            target,
                            condition: ThermalBoundaryCondition::HeatFlux { outward_flux },
                        });
                    }
                    Some(("convection", b_body)) => {
                        let b_pairs = read_pairs(
                            b_body,
                            "convection",
                            &[
                                "target",
                                "coefficient",
                                "reference-temperature",
                                "coefficient-error",
                            ],
                            out,
                        );
                        let target = expect_str(
                            field(&b_pairs, "target"),
                            "conduction.boundary.target",
                            out,
                        );
                        let coefficient = expect_qty(
                            field(&b_pairs, "coefficient"),
                            "conduction.boundary.coefficient",
                            out,
                        );
                        let reference_temperature = expect_qty(
                            field(&b_pairs, "reference-temperature"),
                            "conduction.boundary.reference-temperature",
                            out,
                        );
                        if let Some(node) = field(&b_pairs, "coefficient-error") {
                            coefficient_errors.push(CoefficientError {
                                target: target.clone(),
                                relative: expect_float(
                                    Some(node),
                                    "conduction.boundary.coefficient-error",
                                    out,
                                ),
                            });
                        }
                        boundaries.push(ThermalBoundary {
                            target,
                            condition: ThermalBoundaryCondition::Convection {
                                coefficient,
                                reference_temperature,
                            },
                        });
                    }
                    Some(("airflow-convection", b_body)) => {
                        let b_pairs = read_pairs(
                            b_body,
                            "airflow-convection",
                            &[
                                "target",
                                "branch",
                                "order",
                                "inlet-temperature",
                                "hydraulic-diameter",
                                "flow-area",
                                "channel-length",
                                "correlation",
                            ],
                            out,
                        );
                        let target = expect_str(
                            field(&b_pairs, "target"),
                            "conduction.boundary.target",
                            out,
                        );
                        let branch = expect_str(
                            field(&b_pairs, "branch"),
                            "conduction.boundary.branch",
                            out,
                        );
                        let order = match field(&b_pairs, "order") {
                            Some(Node {
                                kind: NodeKind::Int(v),
                                ..
                            }) if u32::try_from(*v).is_ok() => {
                                u32::try_from(*v).unwrap_or_default()
                            }
                            _ => {
                                out.push(Violation {
                                    code: "project-malformed-clause",
                                    what: "`conduction.boundary.order` expected a non-negative integer".to_string(),
                                    fix: "spell the stream-wise order as a small non-negative integer".to_string(),
                                });
                                0
                            }
                        };
                        let inlet_temperature = expect_qty(
                            field(&b_pairs, "inlet-temperature"),
                            "conduction.boundary.inlet-temperature",
                            out,
                        );
                        let hydraulic_diameter = expect_qty(
                            field(&b_pairs, "hydraulic-diameter"),
                            "conduction.boundary.hydraulic-diameter",
                            out,
                        );
                        let flow_area = expect_qty(
                            field(&b_pairs, "flow-area"),
                            "conduction.boundary.flow-area",
                            out,
                        );
                        let channel_length = expect_qty(
                            field(&b_pairs, "channel-length"),
                            "conduction.boundary.channel-length",
                            out,
                        );
                        let Some(correlation) =
                            read_airflow_correlation(field(&b_pairs, "correlation"), out)
                        else {
                            continue;
                        };
                        boundaries.push(ThermalBoundary {
                            target,
                            condition: ThermalBoundaryCondition::AirflowConvection {
                                branch,
                                order,
                                inlet_temperature,
                                hydraulic_diameter,
                                flow_area,
                                channel_length,
                                correlation,
                            },
                        });
                    }
                    Some(("natural-convection", b_body)) => {
                        let b_pairs = read_pairs(
                            b_body,
                            "natural-convection",
                            &[
                                "target",
                                "characteristic-length",
                                "ambient-temperature",
                                "correlation",
                            ],
                            out,
                        );
                        boundaries.push(ThermalBoundary {
                            target: expect_str(
                                field(&b_pairs, "target"),
                                "conduction.boundary.target",
                                out,
                            ),
                            condition: ThermalBoundaryCondition::NaturalConvection {
                                characteristic_length: expect_qty(
                                    field(&b_pairs, "characteristic-length"),
                                    "conduction.boundary.characteristic-length",
                                    out,
                                ),
                                ambient_temperature: expect_qty(
                                    field(&b_pairs, "ambient-temperature"),
                                    "conduction.boundary.ambient-temperature",
                                    out,
                                ),
                                correlation: expect_str(
                                    field(&b_pairs, "correlation"),
                                    "conduction.boundary.correlation",
                                    out,
                                ),
                            },
                        });
                    }
                    _ => {
                        out.push(Violation {
                        code: "project-malformed-clause",
                        what: "`conduction.boundaries` rows must be `(fixed-temperature ...)`, `(heat-flux ...)`, `(convection ...)`, `(airflow-convection ...)`, or `(natural-convection ...)`".to_string(),
                        fix: "declare one of the supported thermal boundary condition types".to_string(),
                    });
                    }
                }
            }
        }
        _ => out.push(Violation {
            code: "project-malformed-clause",
            what: "`conduction.boundaries` must be a `(boundaries ...)` list".to_string(),
            fix: "declare at least one fixed-temperature or convection thermal law".to_string(),
        }),
    }

    Some(ConductionSetup {
        regions,
        boundaries,
        coefficient_errors,
        adiabatic_remainder,
        radiation: field(&pairs, "radiation").and_then(|node| read_radiation(node, out)),
        enclosure_radiation: field(&pairs, "enclosure-radiation")
            .and_then(|node| enclosure::read(node, out)),
        transient: field(&pairs, "transient").and_then(|node| read_transient(node, out)),
    })
}

fn read_transient(node: &Node, out: &mut Vec<Violation>) -> Option<ConductionTransient> {
    let Some(("transient", body)) = section_name(node) else {
        out.push(Violation {
            code: "project-malformed-clause",
            what: "conduction.transient must be a `(transient ...)` declaration".to_string(),
            fix: "declare initial temperature, time/work limits and regional heat capacities"
                .to_string(),
        });
        return None;
    };
    let pairs = read_pairs(
        body,
        "transient",
        &[
            "initial-temperature",
            "horizon",
            "max-step",
            "max-steps",
            "energy-tolerance",
            "capacities",
            "surface-capacities",
            "enthalpy",
            "power-schedules",
            "boundary-schedules",
        ],
        out,
    );
    let max_steps = match field(&pairs, "max-steps") {
        Some(Node {
            kind: NodeKind::Int(value),
            ..
        }) => u32::try_from(*value).unwrap_or_default(),
        _ => 0,
    };
    if max_steps == 0 {
        out.push(Violation {
            code: "project-malformed-clause",
            what: "transient.max-steps must be a positive integer fitting u32".to_string(),
            fix: "declare the total coarse and fine time-step budget".to_string(),
        });
    }
    let mut capacities = Vec::new();
    match field(&pairs, "capacities").and_then(section_name) {
        Some(("capacities", rows)) => {
            for node in rows {
                let Some(("capacity", body)) = section_name(node) else {
                    out.push(Violation {
                        code: "project-malformed-clause",
                        what: "transient.capacities rows must be `(capacity ...)`".to_string(),
                        fix: "declare region, volumetric-heat-capacity and source".to_string(),
                    });
                    continue;
                };
                let fields = read_pairs(
                    body,
                    "transient.capacity",
                    &["region", "volumetric-heat-capacity", "source"],
                    out,
                );
                capacities.push(TransientRegionCapacity {
                    region: expect_str(field(&fields, "region"), "transient.capacity.region", out),
                    volumetric_heat_capacity: expect_qty(
                        field(&fields, "volumetric-heat-capacity"),
                        "transient.capacity.volumetric-heat-capacity",
                        out,
                    ),
                    source: expect_str(field(&fields, "source"), "transient.capacity.source", out),
                });
            }
        }
        _ => out.push(Violation {
            code: "project-malformed-clause",
            what: "transient.capacities must be a `(capacities ...)` list".to_string(),
            fix: "declare one sourced capacity per conduction region".to_string(),
        }),
    }
    Some(ConductionTransient {
        initial_temperature: match field(&pairs, "initial-temperature") {
            Some(Node {
                kind: NodeKind::Symbol(value),
                ..
            }) if value == "from-regional-enthalpy" => {
                TransientInitialTemperature::FromRegionalEnthalpy
            }
            node => TransientInitialTemperature::Uniform(expect_qty(
                node,
                "transient.initial-temperature",
                out,
            )),
        },
        horizon: expect_qty(field(&pairs, "horizon"), "transient.horizon", out),
        max_step: expect_qty(field(&pairs, "max-step"), "transient.max-step", out),
        max_steps,
        energy_tolerance: expect_qty(
            field(&pairs, "energy-tolerance"),
            "transient.energy-tolerance",
            out,
        ),
        capacities,
        surface_capacities: field(&pairs, "surface-capacities")
            .map_or_else(Vec::new, |node| read_surface_capacities(node, out)),
        enthalpy: field(&pairs, "enthalpy").and_then(|node| read_enthalpy(node, out)),
        boundary_schedules: field(&pairs, "boundary-schedules").map_or_else(Vec::new, |node| {
            read_transient_boundary_schedules(node, out)
        }),
        power_schedules: field(&pairs, "power-schedules")
            .map_or_else(Vec::new, |node| read_transient_power_schedules(node, out)),
    })
}

fn read_surface_capacities(node: &Node, out: &mut Vec<Violation>) -> Vec<TransientSurfaceCapacity> {
    let Some(("surface-capacities", rows)) = section_name(node) else {
        out.push(Violation {
            code: "project-malformed-clause",
            what: "transient.surface-capacities must be a `(surface-capacities ...)` list".into(),
            fix: "declare each coating's target, areal-heat-capacity and source".into(),
        });
        return Vec::new();
    };
    let mut surfaces = Vec::new();
    for node in rows {
        let Some(("surface-capacity", body)) = section_name(node) else {
            out.push(Violation {
                code: "project-malformed-clause",
                what: "surface capacity rows must be `(surface-capacity ...)`".into(),
                fix: "declare target, areal-heat-capacity and source".into(),
            });
            continue;
        };
        let fields = read_pairs(
            body,
            "transient.surface-capacity",
            &["target", "areal-heat-capacity", "source"],
            out,
        );
        surfaces.push(TransientSurfaceCapacity {
            target: expect_str(field(&fields, "target"), "surface-capacity.target", out),
            areal_heat_capacity: expect_qty(
                field(&fields, "areal-heat-capacity"),
                "surface-capacity.areal-heat-capacity",
                out,
            ),
            source: expect_str(field(&fields, "source"), "surface-capacity.source", out),
        });
    }
    surfaces
}

fn read_enthalpy(node: &Node, out: &mut Vec<Violation>) -> Option<TransientEnthalpy> {
    let Some(("enthalpy", body)) = section_name(node) else {
        out.push(Violation {
            code: "project-malformed-clause",
            what: "transient.enthalpy must be an `(enthalpy ...)` declaration".to_string(),
            fix: "declare nonlinear work limits and one explicit enthalpy model per region"
                .to_string(),
        });
        return None;
    };
    let pairs = read_pairs(
        body,
        "transient.enthalpy",
        &["max-newton-iterations", "max-backtracks", "materials"],
        out,
    );
    let mut limits = [0_u32; 2];
    for (index, name) in ["max-newton-iterations", "max-backtracks"]
        .iter()
        .enumerate()
    {
        match field(&pairs, name) {
            Some(Node {
                kind: NodeKind::Int(value),
                ..
            }) if u32::try_from(*value).is_ok() => {
                limits[index] = u32::try_from(*value).unwrap_or_default();
            }
            _ => out.push(Violation {
                code: "project-malformed-clause",
                what: format!("transient.enthalpy.{name} must be an explicit integer fitting u32"),
                fix: "declare bounded Newton iterations and line-search halvings".to_string(),
            }),
        }
    }
    let mut materials = Vec::new();
    match field(&pairs, "materials").and_then(section_name) {
        Some(("materials", rows)) => {
            for node in rows {
                let Some(("material", body)) = section_name(node) else {
                    out.push(Violation {
                        code: "project-malformed-clause",
                        what: "enthalpy.materials rows must be `(material ...)` declarations".to_string(),
                        fix: "declare region, material-card-identity, source, reference-density, initial-specific-enthalpy and knots".to_string(),
                    });
                    continue;
                };
                let fields = read_pairs(
                    body,
                    "enthalpy.material",
                    &[
                        "region",
                        "material-card-identity",
                        "source",
                        "reference-density",
                        "initial-specific-enthalpy",
                        "knots",
                        "phase-conductivity",
                    ],
                    out,
                );
                let identity = expect_str(
                    field(&fields, "material-card-identity"),
                    "enthalpy.material.material-card-identity",
                    out,
                );
                let material_card_identity = ContentHash::from_hex(&identity).unwrap_or_else(|| {
                    out.push(Violation {
                        code: "project-conduction-transient-enthalpy-card-identity",
                        what: "enthalpy material-card-identity must be a 64-digit hexadecimal content hash".to_string(),
                        fix: "cite the exact immutable material-card identity; no card is inferred by material name".to_string(),
                    });
                    ContentHash([0; 32])
                });
                let mut knots = Vec::new();
                match field(&fields, "knots").and_then(section_name) {
                    Some(("knots", rows)) => {
                        for node in rows {
                            let Some(("knot", body)) = section_name(node) else {
                                out.push(Violation {
                                    code: "project-malformed-clause",
                                    what: "enthalpy knots must be `(knot ...)` declarations".to_string(),
                                    fix: "declare specific-enthalpy, temperature and liquid-mass-fraction".to_string(),
                                });
                                continue;
                            };
                            let fields = read_pairs(
                                body,
                                "enthalpy.knot",
                                &["specific-enthalpy", "temperature", "liquid-mass-fraction"],
                                out,
                            );
                            knots.push(TransientEnthalpyKnot {
                                specific_enthalpy: expect_qty(
                                    field(&fields, "specific-enthalpy"),
                                    "enthalpy.knot.specific-enthalpy",
                                    out,
                                ),
                                temperature: expect_qty(
                                    field(&fields, "temperature"),
                                    "enthalpy.knot.temperature",
                                    out,
                                ),
                                liquid_mass_fraction: expect_float(
                                    field(&fields, "liquid-mass-fraction"),
                                    "enthalpy.knot.liquid-mass-fraction",
                                    out,
                                ),
                            });
                        }
                    }
                    _ => out.push(Violation {
                        code: "project-malformed-clause",
                        what: "each enthalpy material requires a `(knots ...)` list".to_string(),
                        fix: "declare between 2 and 4096 ordered enthalpy/temperature/phase knots"
                            .to_string(),
                    }),
                }
                materials.push(TransientRegionEnthalpy {
                    region: expect_str(field(&fields, "region"), "enthalpy.material.region", out),
                    material_card_identity,
                    source: expect_str(field(&fields, "source"), "enthalpy.material.source", out),
                    reference_density: expect_qty(
                        field(&fields, "reference-density"),
                        "enthalpy.material.reference-density",
                        out,
                    ),
                    initial_specific_enthalpy: expect_qty(
                        field(&fields, "initial-specific-enthalpy"),
                        "enthalpy.material.initial-specific-enthalpy",
                        out,
                    ),
                    knots,
                    phase_conductivity: field(&fields, "phase-conductivity")
                        .and_then(|node| read_phase_conductivity(node, out)),
                });
            }
        }
        _ => out.push(Violation {
            code: "project-malformed-clause",
            what: "transient.enthalpy requires a `(materials ...)` list".to_string(),
            fix: "declare one enthalpy model per conduction region".to_string(),
        }),
    }
    Some(TransientEnthalpy {
        materials,
        max_newton_iterations: limits[0],
        max_backtracks: limits[1],
    })
}

fn read_phase_conductivity(
    node: &Node,
    out: &mut Vec<Violation>,
) -> Option<TransientPhaseConductivity> {
    let Some(("phase-conductivity", body)) = section_name(node) else {
        out.push(Violation {
            code: "project-malformed-clause",
            what: "enthalpy phase-conductivity must be a `(phase-conductivity ...)` declaration"
                .to_string(),
            fix: "declare the linear-liquid-mass-fraction law, endpoint multipliers and source"
                .to_string(),
        });
        return None;
    };
    let fields = read_pairs(
        body,
        "enthalpy.phase-conductivity",
        &["law", "solid-multiplier", "liquid-multiplier", "source"],
        out,
    );
    let law = expect_str(field(&fields, "law"), "phase-conductivity.law", out);
    if law != "linear-liquid-mass-fraction" {
        out.push(Violation {
            code: "project-conduction-transient-phase-conductivity-law",
            what: format!("unsupported phase-conductivity law `{law}`"),
            fix: "declare linear-liquid-mass-fraction; no volume-fraction mixture is inferred"
                .to_string(),
        });
    }
    Some(TransientPhaseConductivity {
        solid_multiplier: expect_float(
            field(&fields, "solid-multiplier"),
            "phase-conductivity.solid-multiplier",
            out,
        ),
        liquid_multiplier: expect_float(
            field(&fields, "liquid-multiplier"),
            "phase-conductivity.liquid-multiplier",
            out,
        ),
        source: expect_str(field(&fields, "source"), "phase-conductivity.source", out),
    })
}

fn read_transient_power_schedules(
    node: &Node,
    out: &mut Vec<Violation>,
) -> Vec<TransientRegionPower> {
    let Some(("power-schedules", schedules)) = section_name(node) else {
        out.push(Violation {
            code: "project-malformed-clause",
            what: "transient.power-schedules must be a `(power-schedules ...)` list".to_string(),
            fix: "declare sourced regional schedules or omit power-schedules for static power"
                .to_string(),
        });
        return Vec::new();
    };
    let mut result = Vec::new();
    for schedule in schedules {
        let Some(("schedule", body)) = section_name(schedule) else {
            out.push(Violation {
                code: "project-malformed-clause",
                what: "transient.power-schedules rows must be `(schedule ...)` declarations"
                    .to_string(),
                fix: "declare region, source and steps".to_string(),
            });
            continue;
        };
        let fields = read_pairs(
            body,
            "transient.power-schedule",
            &["region", "source", "steps"],
            out,
        );
        let mut steps = Vec::new();
        match field(&fields, "steps").and_then(section_name) {
            Some(("steps", rows)) => {
                for step in rows {
                    let Some(("step", body)) = section_name(step) else {
                        out.push(Violation {
                            code: "project-malformed-clause",
                            what: "power schedule steps must be `(step ...)` declarations"
                                .to_string(),
                            fix: "declare each interval's until time and delivered watts"
                                .to_string(),
                        });
                        continue;
                    };
                    let fields = read_pairs(body, "transient.power-step", &["until", "watts"], out);
                    steps.push(TransientPowerStep {
                        until: expect_qty(
                            field(&fields, "until"),
                            "transient.power-step.until",
                            out,
                        ),
                        watts: expect_qty(
                            field(&fields, "watts"),
                            "transient.power-step.watts",
                            out,
                        ),
                    });
                }
            }
            _ => out.push(Violation {
                code: "project-malformed-clause",
                what: "each power schedule requires a `(steps ...)` list".to_string(),
                fix: "declare positive-duration intervals ending exactly at the horizon"
                    .to_string(),
            }),
        }
        result.push(TransientRegionPower {
            region: expect_str(
                field(&fields, "region"),
                "transient.power-schedule.region",
                out,
            ),
            source: expect_str(
                field(&fields, "source"),
                "transient.power-schedule.source",
                out,
            ),
            steps,
        });
    }
    result
}

fn read_radiation_spatial_model(
    node: Option<&Node>,
    context: &'static str,
    out: &mut Vec<Violation>,
) -> Option<RadiationSpatialModel> {
    let node = node?;
    let NodeKind::Symbol(value) = &node.kind else {
        out.push(Violation {
            code: "project-malformed-clause",
            what: format!("`{context}` expected a radiation model symbol"),
            fix: "use symbol `patch-mean` or `pointwise`".to_string(),
        });
        return None;
    };
    match value.as_str() {
        "patch-mean" => Some(RadiationSpatialModel::PatchMean),
        "pointwise" => Some(RadiationSpatialModel::Pointwise),
        _ => {
            invalid_enum(out, context, value, "`patch-mean`, `pointwise`");
            None
        }
    }
}

fn read_radiation_emissivity_response(
    node: Option<&Node>,
    context: &'static str,
    out: &mut Vec<Violation>,
) -> Option<RadiationEmissivityResponse> {
    let node = node?;
    let NodeKind::Symbol(value) = &node.kind else {
        out.push(Violation {
            code: "project-malformed-clause",
            what: format!("`{context}` expected a source-response symbol"),
            fix: "use symbol `local-temperature` or omit the field for a fixed emissivity sample"
                .to_string(),
        });
        return None;
    };
    match value.as_str() {
        "local-temperature" => Some(RadiationEmissivityResponse::LocalTemperature),
        _ => {
            invalid_enum(out, context, value, "`local-temperature`");
            None
        }
    }
}

fn read_radiation(node: &Node, out: &mut Vec<Violation>) -> Option<ConductionRadiation> {
    let Some(("radiation", body)) = section_name(node) else {
        out.push(Violation {
            code: "project-malformed-clause",
            what: "`conduction.radiation` must be a `(radiation ...)` declaration".to_string(),
            fix: "declare named surfaces and explicit radiation convergence controls".to_string(),
        });
        return None;
    };
    let pairs = read_pairs(
        body,
        "radiation",
        &[
            "spatial-model",
            "emissivity-response",
            "surfaces",
            "max-iterations",
            "temperature-tolerance",
            "heat-tolerance",
            "relaxation",
        ],
        out,
    );
    let mut surfaces = Vec::new();
    match field(&pairs, "surfaces").and_then(section_name) {
        Some(("surfaces", rows)) => {
            for node in rows {
                let Some(("surface", body)) = section_name(node) else {
                    out.push(Violation {
                        code: "project-malformed-clause",
                        what: "`radiation.surfaces` rows must be `(surface ...)`".to_string(),
                        fix: "declare a name, exterior target, emissivity card, query temperature, and reservoir temperature".to_string(),
                    });
                    continue;
                };
                let fields = read_pairs(
                    body,
                    "radiation.surface",
                    &[
                        "name",
                        "target",
                        "card",
                        "claim",
                        "query-temperature",
                        "reservoir-temperature",
                    ],
                    out,
                );
                surfaces.push(RadiatingSurface {
                    name: expect_str(field(&fields, "name"), "radiation.surface.name", out),
                    target: expect_str(field(&fields, "target"), "radiation.surface.target", out),
                    card: expect_str(field(&fields, "card"), "radiation.surface.card", out),
                    claim: field(&fields, "claim")
                        .map(|value| expect_str(Some(value), "radiation.surface.claim", out)),
                    query_temperature: expect_qty(
                        field(&fields, "query-temperature"),
                        "radiation.surface.query-temperature",
                        out,
                    ),
                    reservoir_temperature: expect_qty(
                        field(&fields, "reservoir-temperature"),
                        "radiation.surface.reservoir-temperature",
                        out,
                    ),
                });
            }
        }
        _ => out.push(Violation {
            code: "project-malformed-clause",
            what: "`radiation.surfaces` must be a `(surfaces ...)` list".to_string(),
            fix: "declare at least one named radiating exterior surface".to_string(),
        }),
    }
    let max_iterations = match field(&pairs, "max-iterations") {
        Some(Node {
            kind: NodeKind::Int(value),
            ..
        }) if u32::try_from(*value).is_ok() => u32::try_from(*value).unwrap_or_default(),
        _ => {
            out.push(Violation {
                code: "project-malformed-clause",
                what: "`radiation.max-iterations` expected an integer fitting u32".to_string(),
                fix: "declare an explicit positive outer-iteration budget fitting u32".to_string(),
            });
            0
        }
    };
    Some(ConductionRadiation {
        spatial_model: read_radiation_spatial_model(
            field(&pairs, "spatial-model"),
            "radiation.spatial-model",
            out,
        ),
        emissivity_response: read_radiation_emissivity_response(
            field(&pairs, "emissivity-response"),
            "radiation.emissivity-response",
            out,
        ),
        surfaces,
        max_iterations,
        temperature_tolerance: expect_qty(
            field(&pairs, "temperature-tolerance"),
            "radiation.temperature-tolerance",
            out,
        ),
        heat_tolerance: expect_qty(
            field(&pairs, "heat-tolerance"),
            "radiation.heat-tolerance",
            out,
        ),
        relaxation: expect_float(field(&pairs, "relaxation"), "radiation.relaxation", out),
    })
}

fn parse_tolerance_basis(value: &str, out: &mut Vec<Violation>) -> FanToleranceBasis {
    match value {
        "manufacturer" => FanToleranceBasis::Manufacturer,
        "engineering" => FanToleranceBasis::Engineering,
        "analytic" => FanToleranceBasis::Analytic,
        _ => {
            invalid_enum(
                out,
                "fan.curve.tolerance-basis",
                value,
                "`manufacturer`, `engineering`, `analytic`",
            );
            FanToleranceBasis::Engineering
        }
    }
}

fn read_fan_system(
    body: &[Node],
    out: &mut Vec<Violation>,
    defaults: &mut Vec<DefaultReceipt>,
) -> Option<crate::fansystem::FanSystemDecl> {
    use crate::fansystem::{
        FAN_SYSTEM_DECL_VERSION, FanBankDecl, FanSystemTopology, RatedPointAdmission,
        RatedPointDecl,
    };
    let pairs = read_pairs(body, "fan-system", &["banks", "topology"], out);
    let mut banks: Vec<FanBankDecl> = Vec::new();
    match field(&pairs, "banks").and_then(section_name) {
        Some(("banks", rows)) => {
            for row in rows {
                let Some(("bank", bank_body)) = section_name(row) else {
                    out.push(Violation {
                        code: "project-malformed-clause",
                        what: "fan-system banks must be `(bank ...)` rows".to_string(),
                        fix: "declare `(bank :id ... :count ... :arrangement ... :speed-ratio ... :speed-domain-lo ... :speed-domain-hi ... (curve ...) [(rated-point ...)])`"
                            .to_string(),
                    });
                    continue;
                };
                let bank_pairs = read_pairs(
                    bank_body,
                    "fan-system.bank",
                    &[
                        "id",
                        "count",
                        "arrangement",
                        "speed-ratio",
                        "speed-domain-lo",
                        "speed-domain-hi",
                        "curve",
                        "rated-point",
                    ],
                    out,
                );
                let bank_id = expect_str(field(&bank_pairs, "id"), "bank.id", out);
                let count_node = field(&bank_pairs, "count");
                let count = match count_node {
                    Some(Node {
                        kind: NodeKind::Int(value),
                        ..
                    }) if *value >= 0 => *value as usize,
                    _ => {
                        out.push(Violation {
                            code: "project-malformed-clause",
                            what: format!(
                                "bank `{bank_id}` :count expected a non-negative integer"
                            ),
                            fix: "declare the fan count explicitly as an integer".to_string(),
                        });
                        0
                    }
                };
                let arrangement =
                    match expect_str(field(&bank_pairs, "arrangement"), "bank.arrangement", out)
                        .as_str()
                    {
                        "series" => fs_airflow::FanArrangement::Series,
                        "parallel" => fs_airflow::FanArrangement::Parallel,
                        other => {
                            out.push(Violation {
                                code: "project-malformed-clause",
                                what: format!(
                                    "bank `{bank_id}` arrangement {other:?} is not series|parallel"
                                ),
                                fix: "declare `:arrangement series` or `:arrangement parallel`"
                                    .to_string(),
                            });
                            fs_airflow::FanArrangement::Series
                        }
                    };
                let speed_ratio =
                    expect_float(field(&bank_pairs, "speed-ratio"), "bank.speed-ratio", out);
                let speed_lo = expect_float(
                    field(&bank_pairs, "speed-domain-lo"),
                    "bank.speed-domain-lo",
                    out,
                );
                let speed_hi = expect_float(
                    field(&bank_pairs, "speed-domain-hi"),
                    "bank.speed-domain-hi",
                    out,
                );
                let Some(curve) = field(&bank_pairs, "curve")
                    .and_then(|node| read_fan_curve(node, &bank_id, out, defaults))
                else {
                    out.push(Violation {
                        code: "project-malformed-clause",
                        what: format!("bank `{bank_id}` lacks its `(curve ...)` section"),
                        fix: "every bank declares its full curve; nothing is inferred".to_string(),
                    });
                    continue;
                };
                let rated_point = field(&bank_pairs, "rated-point").and_then(|node| {
                    let Some(("rated-point", rated_body)) = section_name(node) else {
                        out.push(Violation {
                            code: "project-malformed-clause",
                            what: format!("bank `{bank_id}` :rated-point must be a `(rated-point ...)` section"),
                            fix: "declare `(rated-point :flow ... :static-pressure ... :admission checked|correlation-only)`".to_string(),
                        });
                        return None;
                    };
                    let rated_pairs = read_pairs(
                        rated_body,
                        "fan-system.rated-point",
                        &["flow", "static-pressure", "admission"],
                        out,
                    );
                    let admission = match expect_str(
                        field(&rated_pairs, "admission"),
                        "rated-point.admission",
                        out,
                    )
                    .as_str()
                    {
                        "checked" => RatedPointAdmission::CheckedWithinDeclaredTolerance,
                        "correlation-only" => RatedPointAdmission::CorrelationOnly,
                        other => {
                            out.push(Violation {
                                code: "project-malformed-clause",
                                what: format!("rated-point admission {other:?} is not checked|correlation-only"),
                                fix: "declare `:admission checked` or `:admission correlation-only`".to_string(),
                            });
                            RatedPointAdmission::CorrelationOnly
                        }
                    };
                    Some(RatedPointDecl {
                        flow: expect_qty(field(&rated_pairs, "flow"), "rated-point.flow", out),
                        static_pressure: expect_qty(
                            field(&rated_pairs, "static-pressure"),
                            "rated-point.static-pressure",
                            out,
                        ),
                        admission,
                    })
                });
                banks.push(FanBankDecl {
                    bank_id,
                    count,
                    arrangement,
                    speed_ratio,
                    speed_ratio_domain: (speed_lo, speed_hi),
                    curve,
                    rated_point,
                });
            }
        }
        _ => {
            out.push(Violation {
                code: "project-malformed-clause",
                what: "fan-system lacks its `(banks ...)` list".to_string(),
                fix: "declare `(banks (bank ...) ...)`".to_string(),
            });
        }
    }
    let topology = match field(&pairs, "topology").and_then(section_name) {
        Some(("topology", members)) => {
            let mut members_iter = members.iter();
            let kind = members_iter
                .next()
                .and_then(|node| match &node.kind {
                    NodeKind::Symbol(name) => Some(name.as_str()),
                    _ => None,
                })
                .unwrap_or("");
            let member_ids: Vec<String> = members_iter
                .filter_map(|node| match &node.kind {
                    NodeKind::Symbol(name) => Some(name.clone()),
                    NodeKind::Str(name) => Some(name.clone()),
                    _ => {
                        out.push(Violation {
                            code: "project-malformed-clause",
                            what: "topology members must be bank identity tokens".to_string(),
                            fix:
                                "list bank identities as symbols: `(topology series bank-a bank-b)`"
                                    .to_string(),
                        });
                        None
                    }
                })
                .collect();
            match kind {
                "single" => FanSystemTopology::Single,
                "series" => FanSystemTopology::Series(member_ids),
                "parallel" => FanSystemTopology::Parallel(member_ids),
                other => {
                    out.push(Violation {
                        code: "project-malformed-clause",
                        what: format!("fan-system topology kind {other:?} is unknown"),
                        fix: "declare `(topology single)` or `(topology series|parallel <bank-ids...>)`".to_string(),
                    });
                    FanSystemTopology::Single
                }
            }
        }
        _ => {
            out.push(Violation {
                code: "project-malformed-clause",
                what: "fan-system lacks its `(topology ...)` declaration".to_string(),
                fix: "declare the system topology explicitly".to_string(),
            });
            return None;
        }
    };
    let decl = crate::fansystem::FanSystemDecl {
        version: FAN_SYSTEM_DECL_VERSION,
        banks,
        topology,
    };
    if let Err(error) = decl.validate() {
        out.push(Violation {
            code: "project-malformed-clause",
            what: format!("fan-system declaration refused: {}", error.detail),
            fix: error.hint,
        });
        return None;
    }
    Some(decl)
}

fn read_fan_curve(
    node: &Node,
    fan: &str,
    out: &mut Vec<Violation>,
    defaults: &mut Vec<DefaultReceipt>,
) -> Option<FanCurveDecl> {
    let Some(("curve", inner)) = section_name(node) else {
        out.push(Violation {
            code: "project-malformed-clause",
            what: format!("fan `{fan}` `:curve` value must be a `(curve ...)` section"),
            fix: "declare `(curve :pressure-tolerance-rel ... :tolerance-basis ... \
                  :source ... :source-id ... :min-flow ... :points (points (point ...) ...))`"
                .to_string(),
        });
        return None;
    };
    let pairs = read_pairs(
        inner,
        "fan.curve",
        &[
            "pressure-tolerance-rel",
            "tolerance-basis",
            "source",
            "source-id",
            "min-flow",
            "points",
        ],
        out,
    );
    let mut points = Vec::new();
    match field(&pairs, "points").and_then(section_name) {
        Some(("points", rows)) => {
            for row in rows {
                let Some(("point", point_body)) = section_name(row) else {
                    out.push(Violation {
                        code: "project-malformed-clause",
                        what: format!("fan `{fan}` curve points must be `(point ...)` rows"),
                        fix: "declare `(point :flow ... :static-pressure ...)`".to_string(),
                    });
                    continue;
                };
                let point_pairs = read_pairs(
                    point_body,
                    "fan.curve.point",
                    &["flow", "static-pressure"],
                    out,
                );
                points.push(FanCurvePoint {
                    flow: expect_qty(field(&point_pairs, "flow"), "fan.curve.point.flow", out),
                    static_pressure: expect_qty(
                        field(&point_pairs, "static-pressure"),
                        "fan.curve.point.static-pressure",
                        out,
                    ),
                });
            }
        }
        _ => {
            out.push(Violation {
                code: "project-malformed-clause",
                what: format!("fan `{fan}` curve lacks its `(points ...)` list"),
                fix: "declare `:points (points (point :flow ... :static-pressure ...) ...)`"
                    .to_string(),
            });
        }
    }
    let min_flow = if let Some(node) = field(&pairs, "min-flow") {
        expect_qty(Some(node), "fan.curve.min-flow", out)
    } else if let Some(first) = points.first() {
        defaults.push(DefaultReceipt {
            field: format!("cooling.fans[{fan}].curve.min-flow"),
            value: format!("{} m^3/s", first.flow.value),
            rationale: "an undeclared stall boundary defaults to the curve's first point: \
                        no stall margin is claimed beyond the declared data",
        });
        first.flow
    } else {
        expect_qty(None, "fan.curve.min-flow", out)
    };
    Some(FanCurveDecl {
        points,
        pressure_tolerance_rel: expect_float(
            field(&pairs, "pressure-tolerance-rel"),
            "fan.curve.pressure-tolerance-rel",
            out,
        ),
        tolerance_basis: parse_tolerance_basis(
            &expect_str(
                field(&pairs, "tolerance-basis"),
                "fan.curve.tolerance-basis",
                out,
            ),
            out,
        ),
        source: expect_str(field(&pairs, "source"), "fan.curve.source", out),
        source_id: expect_str(field(&pairs, "source-id"), "fan.curve.source-id", out),
        min_flow,
    })
}

fn read_envelope(body: &[Node], out: &mut Vec<Violation>) -> Envelope {
    let pairs = read_pairs(
        body,
        "envelope",
        &["ambient-lo", "ambient-hi", "pressure"],
        out,
    );
    Envelope {
        ambient_lo: expect_qty(field(&pairs, "ambient-lo"), "envelope.ambient-lo", out),
        ambient_hi: expect_qty(field(&pairs, "ambient-hi"), "envelope.ambient-hi", out),
        pressure: expect_qty(field(&pairs, "pressure"), "envelope.pressure", out),
    }
}

fn read_requirements(body: &[Node], out: &mut Vec<Violation>) -> Vec<ThermalLimit> {
    let mut limits = Vec::new();
    for node in body {
        let Some(("t-limit", inner)) = section_name(node) else {
            out.push(Violation {
                code: "project-malformed-clause",
                what: "`requirements` rows must be `(t-limit ...)`".to_string(),
                fix: "declare a fully sourced `(t-limit :qoi ... :class ... :region ... \
                      :direction ... :limit ... :margin ... :source-* ... :safety-* ... \
                      :severity ...)`"
                    .to_string(),
            });
            continue;
        };
        let pairs = read_pairs(
            inner,
            "t-limit",
            &[
                "qoi",
                "class",
                "region",
                "direction",
                "limit",
                "margin",
                "source-kind",
                "source-document",
                "source-version",
                "source-locator",
                "safety-factor",
                "safety-source-kind",
                "safety-source-document",
                "safety-source-version",
                "safety-source-locator",
                "severity",
            ],
            out,
        );
        limits.push(ThermalLimit {
            qoi: expect_str(field(&pairs, "qoi"), "t-limit.qoi", out),
            class: expect_str(field(&pairs, "class"), "t-limit.class", out),
            region: expect_str(field(&pairs, "region"), "t-limit.region", out),
            direction: parse_requirement_direction(
                expect_str(field(&pairs, "direction"), "t-limit.direction", out),
                out,
            ),
            limit: expect_qty(field(&pairs, "limit"), "t-limit.limit", out),
            margin: expect_qty(field(&pairs, "margin"), "t-limit.margin", out),
            source: RequirementSource {
                kind: parse_requirement_source_kind(
                    expect_str(field(&pairs, "source-kind"), "t-limit.source-kind", out),
                    "t-limit.source-kind",
                    out,
                ),
                document: expect_str(
                    field(&pairs, "source-document"),
                    "t-limit.source-document",
                    out,
                ),
                version: expect_str(
                    field(&pairs, "source-version"),
                    "t-limit.source-version",
                    out,
                ),
                locator: expect_str(
                    field(&pairs, "source-locator"),
                    "t-limit.source-locator",
                    out,
                ),
            },
            safety_factor: SafetyFactorPolicy {
                factor: expect_float(field(&pairs, "safety-factor"), "t-limit.safety-factor", out),
                source: RequirementSource {
                    kind: parse_requirement_source_kind(
                        expect_str(
                            field(&pairs, "safety-source-kind"),
                            "t-limit.safety-source-kind",
                            out,
                        ),
                        "t-limit.safety-source-kind",
                        out,
                    ),
                    document: expect_str(
                        field(&pairs, "safety-source-document"),
                        "t-limit.safety-source-document",
                        out,
                    ),
                    version: expect_str(
                        field(&pairs, "safety-source-version"),
                        "t-limit.safety-source-version",
                        out,
                    ),
                    locator: expect_str(
                        field(&pairs, "safety-source-locator"),
                        "t-limit.safety-source-locator",
                        out,
                    ),
                },
            },
            severity: parse_requirement_severity(
                expect_str(field(&pairs, "severity"), "t-limit.severity", out),
                out,
            ),
        });
    }
    limits
}

fn read_solver(body: &[Node], out: &mut Vec<Violation>) -> SolverSettings {
    let pairs = read_pairs(body, "solver", &["fidelity", "tolerance-rel"], out);
    SolverSettings {
        fidelity: expect_str(field(&pairs, "fidelity"), "solver.fidelity", out),
        tolerance_rel: expect_float(field(&pairs, "tolerance-rel"), "solver.tolerance-rel", out),
    }
}

fn read_outputs(body: &[Node], out: &mut Vec<Violation>) -> Vec<OutputRequest> {
    let mut outputs = Vec::new();
    for node in body {
        let Some(("qoi", inner)) = section_name(node) else {
            out.push(Violation {
                code: "project-malformed-clause",
                what: "`outputs` rows must be `(qoi ...)`".to_string(),
                fix: "declare `(qoi :name ... :kind scalar|field|report)`".to_string(),
            });
            continue;
        };
        let pairs = read_pairs(inner, "qoi", &["name", "kind", "region"], out);
        outputs.push(OutputRequest {
            name: expect_str(field(&pairs, "name"), "qoi.name", out),
            kind: expect_str(field(&pairs, "kind"), "qoi.kind", out),
            region: field(&pairs, "region").map(|node| expect_str(Some(node), "qoi.region", out)),
        });
    }
    outputs
}

fn read_transient_boundary_schedules(
    node: &Node,
    out: &mut Vec<Violation>,
) -> Vec<TransientBoundarySchedule> {
    let malformed = |out: &mut Vec<Violation>, what: &str| {
        out.push(Violation {
            code: "project-malformed-clause",
            what: what.to_string(),
            fix: "declare boundary schedules with target, kind, source and held steps".to_string(),
        })
    };
    let Some(("boundary-schedules", schedules)) = section_name(node) else {
        malformed(
            out,
            "transient.boundary-schedules must be a (boundary-schedules ...) list",
        );
        return Vec::new();
    };
    let mut result = Vec::new();
    for schedule in schedules {
        let Some(("schedule", body)) = section_name(schedule) else {
            malformed(
                out,
                "boundary history rows must be (schedule ...) declarations",
            );
            continue;
        };
        let fields = read_pairs(
            body,
            "transient.boundary-schedule",
            &["target", "kind", "source", "steps"],
            out,
        );
        let kind = match field(&fields, "kind").map(|node| &node.kind) {
            Some(NodeKind::Symbol(name)) if name == "fixed-temperature" => {
                TransientBoundaryTarget::FixedTemperature
            }
            Some(NodeKind::Symbol(name)) if name == "heat-flux" => {
                TransientBoundaryTarget::HeatFlux
            }
            Some(NodeKind::Symbol(name)) if name == "convection-temperature" => {
                TransientBoundaryTarget::ConvectionTemperature
            }
            _ => {
                malformed(out, "unsupported prescribed boundary history kind");
                continue;
            }
        };
        let mut steps = Vec::new();
        match field(&fields, "steps").and_then(section_name) {
            Some(("steps", rows)) => {
                for row in rows {
                    let Some(("step", body)) = section_name(row) else {
                        malformed(
                            out,
                            "boundary history intervals must be (step ...) declarations",
                        );
                        continue;
                    };
                    let fields =
                        read_pairs(body, "transient.boundary-step", &["until", "value"], out);
                    steps.push(TransientBoundaryStep {
                        until: expect_qty(
                            field(&fields, "until"),
                            "transient.boundary-step.until",
                            out,
                        ),
                        value: expect_qty(
                            field(&fields, "value"),
                            "transient.boundary-step.value",
                            out,
                        ),
                    });
                }
            }
            _ => malformed(out, "boundary history requires a (steps ...) list"),
        }
        result.push(TransientBoundarySchedule {
            target: expect_str(
                field(&fields, "target"),
                "transient.boundary-schedule.target",
                out,
            ),
            kind,
            source: expect_str(
                field(&fields, "source"),
                "transient.boundary-schedule.source",
                out,
            ),
            steps,
        });
    }
    result
}
