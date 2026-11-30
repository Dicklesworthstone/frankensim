//! Declared reciprocal surface irradiation, with an optional black environment.

use super::{
    BTreeSet, ConductionSetup, QtyAny, RadiationEmissivityResponse, RadiationSpatialModel,
    ThermalBoundaryCondition, Violation, check_dims, dims, is_canonical_binding_text,
    is_hex_digest, violation,
};

/// One material-backed patch in an explicitly ordered closed enclosure.
#[derive(Debug, Clone, PartialEq)]
pub struct EnclosureRadiatingSurface {
    /// Unique result identity. Matrix rows and columns follow surface order.
    pub name: String,
    /// Existing complete uniform convective or prescribed-flux boundary target.
    pub target: String,
    /// Immutable surface-finish material-card content hash.
    /// Local-temperature response requires the original storage-material card.
    pub card: String,
    /// Exact emissivity claim pin, when selection would otherwise be ambiguous.
    pub claim: Option<String>,
    /// Explicit temperature for the immutable emissivity query, K.
    /// With local-temperature response this selects the retained source; its
    /// emissivity is then re-queried at every original enthalpy node's state.
    pub query_temperature: QtyAny,
}

/// Declared origin of supplied factors, not proof of the imported geometry.
#[derive(Debug, Clone, PartialEq)]
pub enum EnclosureViewFactorEvidence {
    /// Named analytic geometry or formula revision supplied by the author.
    Analytic {
        /// Geometry or closed-form formula identifier and revision.
        geometry: String,
    },
    /// External randomized generation with explicit reproducibility coordinates.
    ExternalQmc {
        /// Generator seed, never inferred from the project's physics seed.
        seed: u64,
        /// Positive sample count representable as an exact wire integer.
        samples: u64,
        /// Generator and version identifier.
        generator: String,
    },
}

/// Gray-diffuse surface exchange, optionally open to one black environment.
///
/// View factors and source evidence are authored inputs. Execution binds every
/// patch to actual boundary faces and checks area-weighted reciprocity there.
/// Row closure alone cannot validate geometric visibility or occlusion.
#[derive(Debug, Clone, PartialEq)]
pub struct ConductionEnclosure {
    /// Explicit emission discretization. Absence retains patch-mean emission;
    /// irradiation still follows the declared fixed patch view factors.
    pub spatial_model: Option<RadiationSpatialModel>,
    /// Explicit source response. Absence retains the fixed query-temperature
    /// sample and its canonical spelling. Local-temperature requires pointwise
    /// radiation and primary enthalpy; reflection follows the current source.
    pub emissivity_response: Option<RadiationEmissivityResponse>,
    /// Explicit positive black-environment temperature, K. Each physical row's
    /// deficit sees this reservoir; absence requires closed surface exchange.
    pub ambient_temperature: Option<QtyAny>,
    /// Two to 64 patches when closed, or one to 64 when open.
    pub surfaces: Vec<EnclosureRadiatingSurface>,
    /// Physical-surface matrix in declaration order. Open rows sum to at most
    /// one; their deficits are never normalized back onto the solid surfaces.
    pub view_factors: Vec<Vec<f64>>,
    /// Explicit analytic or external-generation origin.
    pub evidence: EnclosureViewFactorEvidence,
    /// Absolute allowed row-sum discrepancy, finite and in [0, 1).
    pub closure_tolerance: f64,
    /// Allowed relative area-weighted reciprocity discrepancy, in [0, 1).
    pub reciprocity_relative_tolerance: f64,
    /// Positive outer-iteration budget.
    pub max_iterations: u32,
    /// Positive surface-temperature convergence tolerance, K.
    pub temperature_tolerance: QtyAny,
    /// Positive patch-heat convergence tolerance, W.
    pub heat_tolerance: QtyAny,
    /// Temperature under-relaxation in (0, 1].
    pub relaxation: f64,
}

pub(super) fn validate(
    setup: &ConductionSetup,
    enclosure: &ConductionEnclosure,
    out: &mut Vec<Violation>,
) {
    if enclosure.emissivity_response.is_some()
        && (enclosure.spatial_model != Some(RadiationSpatialModel::Pointwise)
            || !setup
                .transient
                .as_ref()
                .is_some_and(|time| time.enthalpy.is_some() && time.capacities.is_empty()))
    {
        out.push(violation(
            "project-enclosure-radiation-emissivity-response",
            "local-temperature enclosure emissivity requires pointwise radiation with primary total-enthalpy storage",
            "declare spatial-model pointwise and transient enthalpy, or omit emissivity-response to retain the fixed source sample",
        ));
    }
    if setup.radiation.is_some() {
        out.push(violation(
            "project-enclosure-radiation-overlap",
            "ambient reservoirs and a closed enclosure are both declared",
            "select one radiation model; no reservoir declaration may be silently ignored",
        ));
    }
    let n = enclosure.surfaces.len();
    let minimum = if enclosure.ambient_temperature.is_some() {
        1
    } else {
        2
    };
    if !(minimum..=64).contains(&n) {
        out.push(violation(
            "project-enclosure-radiation-surfaces",
            format!("enclosure has {n} surfaces; this model requires {minimum}..=64"),
            "declare complete boundary patches and an explicit black environment for open exchange",
        ));
        return;
    }
    if let Some(ambient) = enclosure.ambient_temperature {
        check_dims(
            out,
            "project-enclosure-radiation-dims",
            "ambient-temperature",
            ambient,
            dims::TEMPERATURE,
        );
        if !ambient.value.is_finite() || ambient.value <= 0.0 {
            out.push(violation(
                "project-enclosure-radiation-temperature",
                "open enclosure ambient temperature is not finite and positive",
                "declare the black environment's positive absolute temperature in kelvin",
            ));
        }
    }
    if enclosure.max_iterations == 0 {
        out.push(violation(
            "project-enclosure-radiation-iterations",
            "closed-enclosure max-iterations is zero",
            "declare a positive outer-iteration budget",
        ));
    }
    if !(enclosure.relaxation.is_finite()
        && enclosure.relaxation > 0.0
        && enclosure.relaxation <= 1.0)
    {
        out.push(violation(
            "project-enclosure-radiation-relaxation",
            "closed-enclosure relaxation is outside (0, 1]",
            "declare finite under-relaxation in (0, 1]",
        ));
    }
    for (name, value, expected) in [
        (
            "temperature-tolerance",
            enclosure.temperature_tolerance,
            dims::TEMPERATURE,
        ),
        ("heat-tolerance", enclosure.heat_tolerance, dims::POWER),
    ] {
        check_dims(
            out,
            "project-enclosure-radiation-dims",
            name,
            value,
            expected,
        );
        if !(value.value.is_finite() && value.value > 0.0) {
            out.push(violation(
                "project-enclosure-radiation-tolerance",
                format!("closed-enclosure {name} is not finite and positive"),
                "declare a positive convergence tolerance with the named physical unit",
            ));
        }
    }
    for (name, tolerance) in [
        ("closure", enclosure.closure_tolerance),
        ("reciprocity", enclosure.reciprocity_relative_tolerance),
    ] {
        if !tolerance.is_finite() || !(0.0..1.0).contains(&tolerance) {
            out.push(violation(
                "project-enclosure-radiation-factor-tolerance",
                format!("{name} tolerance must be finite and in [0, 1)"),
                "declare explicit bounded tolerances; no normalization or factor repair is implied",
            ));
        }
    }
    match &enclosure.evidence {
        EnclosureViewFactorEvidence::Analytic { geometry }
            if !is_canonical_binding_text(geometry) =>
        {
            out.push(violation(
                "project-enclosure-radiation-evidence",
                "analytic view-factor evidence has no canonical geometry/formula identifier",
                "name the analytic formula and its geometry assumptions",
            ));
        }
        EnclosureViewFactorEvidence::ExternalQmc {
            samples, generator, ..
        } if *samples == 0
            || i64::try_from(*samples).is_err()
            || !is_canonical_binding_text(generator) =>
        {
            out.push(violation(
                "project-enclosure-radiation-evidence",
                "external-QMC evidence needs a generator and positive exact sample count",
                "retain the actual seed, sample count fitting i64, and generator/version identifier",
            ));
        }
        _ => {}
    }
    if enclosure.view_factors.len() != n || enclosure.view_factors.iter().any(|row| row.len() != n)
    {
        out.push(violation(
            "project-enclosure-radiation-matrix",
            "view-factor dimensions differ from the ordered surfaces",
            "supply exactly one row and column per surface",
        ));
    }
    for (i, row) in enclosure.view_factors.iter().enumerate() {
        if row
            .iter()
            .any(|value| !value.is_finite() || !(0.0..=1.0).contains(value))
        {
            out.push(violation(
                "project-enclosure-radiation-factor",
                format!("view-factor row {i} contains a value outside [0, 1]"),
                "supply finite physical factors without clipping or implicit normalization",
            ));
        }
        let sum: f64 = row.iter().sum();
        let invalid_sum = if enclosure.ambient_temperature.is_some() {
            sum > 1.0
        } else {
            (sum - 1.0).abs() > enclosure.closure_tolerance
        };
        if !sum.is_finite() || invalid_sum {
            out.push(violation(
                "project-enclosure-radiation-closure",
                format!("view-factor row {i} does not close within its declared tolerance"),
                "closed rows must sum to one; open rows must not exceed one and their deficits see the explicitly declared black environment",
            ));
        }
    }
    let mut names = BTreeSet::new();
    if enclosure.ambient_temperature.is_some()
        && !enclosure
            .view_factors
            .iter()
            .any(|row| row.iter().sum::<f64>() < 1.0)
    {
        out.push(violation(
            "project-enclosure-radiation-no-escape",
            "an ambient temperature is declared but no physical surface sees the environment",
            "retain actual escape factors or omit the environment for closed exchange",
        ));
    }
    let mut targets = BTreeSet::new();
    for surface in &enclosure.surfaces {
        if !is_canonical_binding_text(&surface.name)
            || !names.insert(&surface.name)
            || !is_canonical_binding_text(&surface.target)
            || !targets.insert(&surface.target)
        {
            out.push(violation(
                "project-enclosure-radiation-identity",
                "enclosure surface names and boundary targets must be unique and canonical",
                "name each complete physical patch once; matrix order follows this declaration",
            ));
        }
        if !setup.boundaries.iter().any(|row| {
            row.target == surface.target
                && matches!(
                    row.condition,
                    ThermalBoundaryCondition::Convection { .. }
                        | ThermalBoundaryCondition::AirflowConvection { .. }
                        | ThermalBoundaryCondition::NaturalConvection { .. }
                        | ThermalBoundaryCondition::HeatFlux { .. }
                )
        }) {
            out.push(violation(
                "project-enclosure-radiation-boundary",
                format!("enclosure surface {} lacks a supported original boundary", surface.name),
                "bind each patch to complete uniform convection or prescribed outward heat flux; zero flux declares vacuum, and fixed-temperature patches remain separate",
            ));
        }
        if !is_hex_digest(&surface.card)
            || surface
                .claim
                .as_ref()
                .is_some_and(|claim| !is_hex_digest(claim))
        {
            out.push(violation(
                "project-enclosure-radiation-card",
                format!(
                    "surface {} has an invalid material or claim identity",
                    surface.name
                ),
                "supply the exact 64-hex immutable emissivity card and any explicit claim pin",
            ));
        }
        check_dims(
            out,
            "project-enclosure-radiation-dims",
            "query-temperature",
            surface.query_temperature,
            dims::TEMPERATURE,
        );
        if !surface.query_temperature.value.is_finite() || surface.query_temperature.value <= 0.0 {
            out.push(violation(
                "project-enclosure-radiation-temperature",
                format!("surface {} has an invalid emissivity query temperature", surface.name),
                "declare a positive absolute temperature; execution separately checks card validity",
            ));
        }
    }
}
