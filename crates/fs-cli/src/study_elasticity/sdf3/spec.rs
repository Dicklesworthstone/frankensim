//! Explicit, bounded 3-D input. The 2-D study schema is deliberately separate.
use super::*;
use fs_ascent::projected_al::ProjectedAlOptions;
use fs_cutfem::elastic3::ElasticityFormulation3;
use fs_ir::ast::{Node, NodeKind};
use fs_topopt::sdf3::design::StressDesignOptions3;
use fs_topopt::sdf3::robust::envelope::affine_load_space::design::AffineLoadSpaceDesignGoal3;
use fs_topopt::sdf3::stress::{StressMeasure3, StressOptions3};

#[path = "spec/csg.rs"]
mod csg;
#[path = "spec/responses.rs"]
pub(super) mod responses;
#[path = "spec/sampled.rs"]
mod sampled;

/// Owned constructive CSG domain selecting either legacy interval enclosure
/// (`constructive-implicit`) or first-order Affine Arithmetic enclosure
/// (`constructive-implicit-affine`, via `fs_cutfem::AffineCsgDomain3`).
#[derive(Clone, Debug)]
pub(super) struct ConstructiveDomain {
    inner: fs_cutfem::csg3::CsgDomain3,
    affine: bool,
}

impl ConstructiveDomain {
    pub(super) fn node_count(&self) -> usize {
        self.inner.node_count()
    }
    #[cfg(test)]
    pub(super) fn is_affine(&self) -> bool {
        self.affine
    }
}

impl CutSdf3 for ConstructiveDomain {
    fn value(&self, p: [f64; 3]) -> f64 {
        self.inner.value(p)
    }
    fn enclose(&self, lo: [f64; 3], hi: [f64; 3]) -> Interval {
        if self.affine {
            self.inner.affine_view().enclose(lo, hi)
        } else {
            self.inner.enclose(lo, hi)
        }
    }
    fn derivative_enclose(&self, lo: [f64; 3], hi: [f64; 3], axis: HeightAxis) -> Interval {
        self.inner.derivative_enclose(lo, hi, axis)
    }
}

#[derive(Clone, Debug)]
pub(super) struct Spec {
    pub canonical: String,
    pub id: ContentHash,
    pub seed: u64,
    pub wall_s: f64,
    pub memory: usize,
    pub linear: usize,
    pub per_solve: usize,
    pub boxes: usize,
    pub points: usize,
    pub constructive: Option<ConstructiveDomain>,
    pub sampled: Option<sampled::SampledInput>,
    pub physical: bool,
    pub bounds: ([f64; 3], [f64; 3]),
    pub fixed: FixedFace,
    pub height: f64,
    pub curvature: f64,
    pub level: u32,
    pub max_level: u32,
    pub leaves: usize,
    pub youngs: f64,
    pub poisson: f64,
    /// Explicit volumetric-strain model; omitted declarations retain Q1 displacement.
    pub formulation: ElasticityFormulation3,
    pub loads: Vec<([f64; 3], f64)>,
    pub surfaces: Vec<Option<loading::SurfaceSpec>>,
    pub material_acceleration: Option<loading::MaterialAcceleration>,
    /// Fixed common reference load, separate from self-weight and uncertain columns.
    pub affine_dead_load: Option<loading::DeadLoad>,
    pub density: f64,
    pub volume: f64,
    pub radius: f64,
    pub updates: usize,
    pub move_limit: f64,
    pub marking: f64,
    pub max_marks: usize,
    pub schedule: Vec<SimpParams>,
    /// Whole initial-grid cells whose physical density cannot be optimized.
    pub regions: Vec<regions::RegionBox>,
    /// Explicit numerical correction policy; absent declarations preserve legacy arithmetic.
    pub solver: solver::Policy,
    /// A fixed-background minimum-volume problem; adaptive controls apply only
    /// to the compliance mode when this is absent.
    pub stress: Option<StressDesignOptions3>,
    /// Explicit functional; included in canonical optimizer type and identity.
    pub stress_measure: StressMeasure3,
    /// Minimum dilated material under a cap on all simultaneous load combinations.
    pub load_space: Option<load_space::Config>,
    /// Native self-weight with a minimum-material or fixed-volume compliance goal.
    pub affine_load_space: Option<affine_load_space::Config>,
    /// Original signed displacement/support bounds over the same affine ball.
    pub affine_responses: Option<responses::Family>,
    /// A separate native enriched-grid check of the selected physical design.
    pub affine_grid_assessment: Option<affine_load_space::grid_assessment::Policy>,
    /// One bounded finer-grid redesign with its own native optimizer allowance.
    pub affine_grid_refinement: Option<affine_load_space::grid_refinement::Policy>,
}

fn invalid(message: impl Into<String>) -> Failure {
    fail("cli-study-sdf3-input", message)
}

fn fields<'a>(node: &'a Node, name: &str, keys: &[&str]) -> Result<Vec<&'a Node>> {
    let items = super::super::list(node, "3-D study section")?;
    if items.len() != 1 + 2 * keys.len()
        || !matches!(&items[0].kind, NodeKind::Symbol(value) if value == name)
    {
        return Err(invalid(format!(
            "{name} requires exactly the declared fields, in order"
        )));
    }
    keys.iter()
        .enumerate()
        .map(|(index, key)| {
            if !matches!(&items[1 + 2 * index].kind, NodeKind::Keyword(value) if value == key) {
                return Err(invalid(format!(
                    "{name} requires :{key} at position {}",
                    index + 1
                )));
            }
            Ok(&items[2 + 2 * index])
        })
        .collect()
}

fn word(node: &Node, expected: &str) -> Result<()> {
    if matches!(&node.kind, NodeKind::Symbol(value) | NodeKind::Str(value) if value == expected) {
        Ok(())
    } else {
        Err(invalid(format!("expected {expected}")))
    }
}
fn scalar(node: &Node) -> Result<f64> {
    super::super::number(node, "3-D scalar")
}
fn count(node: &Node) -> Result<usize> {
    super::super::integer_node(node, "3-D count")
}
fn vector(node: &Node) -> Result<[f64; 3]> {
    let items = super::super::list(node, "3-D vector")?;
    if items.len() != 3 {
        return Err(invalid("expected three vector components"));
    }
    Ok([scalar(&items[0])?, scalar(&items[1])?, scalar(&items[2])?])
}

fn surface(node: &Node) -> Result<Option<loading::SurfaceSpec>> {
    if matches!(&node.kind, NodeKind::Symbol(s) if s == "none") {
        return Ok(None);
    }
    let items = super::super::list(node, "reference surface load")?;
    let (name, pressure) = match items.first().map(|n| &n.kind) {
        Some(NodeKind::Symbol(s)) if s == "pressure" => ("pressure", true),
        Some(NodeKind::Symbol(s)) if s == "traction" => ("traction", false),
        _ => {
            return Err(invalid(
                "surface requires none, (pressure ...) or (traction ...)",
            ));
        }
    };
    let values = fields(node, name, &["pa", "x-fraction"])?;
    let force = if pressure {
        loading::Force::Pressure(scalar(values[0])?)
    } else {
        loading::Force::Traction(vector(values[0])?)
    };
    Ok(Some(loading::SurfaceSpec {
        force,
        x_fraction: super::super::pair(values[1], "surface x-fraction")?,
    }))
}

fn boundary(node: &Node) -> Result<FixedFace> {
    if let NodeKind::Symbol(s) | NodeKind::Str(s) = &node.kind {
        return match s.as_str() {
            "left" => Ok(FixedFace::Left),
            "right" => Ok(FixedFace::Right),
            "front" => Ok(FixedFace::Front),
            "back" => Ok(FixedFace::Back),
            "bottom" => Ok(FixedFace::Bottom),
            _ => Err(invalid(
                "fixed-boundary requires a supported box face or (embedded :axis ... :fraction ... :penalty ...)",
            )),
        };
    }
    let values = fields(node, "embedded", &["axis", "fraction", "penalty"])?;
    let axis = match &values[0].kind {
        NodeKind::Symbol(s) | NodeKind::Str(s) => match s.as_str() {
            "x" => 0,
            "y" => 1,
            "z" => 2,
            _ => return Err(invalid("embedded support axis must be x, y or z")),
        },
        _ => return Err(invalid("embedded support axis must be x, y or z")),
    };
    Ok(FixedFace::Embedded {
        axis,
        fraction: super::super::pair(values[1], "embedded support fraction")?,
        beta: scalar(values[2])?,
    })
}

fn linear_solver(node: &Node) -> Result<solver::Policy> {
    let values = fields(
        node,
        "linear-solver",
        &[
            "type",
            "coarsest-level",
            "max-transfer-terms",
            "max-matrix-entries",
            "max-galerkin-products",
            "max-diagonal-contributions",
        ],
    )?;
    word(values[0], "multilevel")?;
    Ok(solver::Policy::Multilevel {
        coarsest_level: u32::try_from(count(values[1])?)
            .map_err(|_| invalid("coarsest-level overflow"))?,
        transfer_terms: count(values[2])?,
        matrix_entries: count(values[3])?,
        galerkin_products: count(values[4])?,
        diagonal_contributions: count(values[5])?,
    })
}

pub(super) fn parse(source: &str) -> Result<Spec> {
    let root = fs_ir::sexpr::parse(source).map_err(|e| invalid(e.to_string()))?;
    let items = super::super::list(&root, "3-D study")?;
    if !(13..=21).contains(&items.len())
        || !matches!(&items[0].kind, NodeKind::Symbol(s) if s == "fsim-sdf3-study")
        || !matches!(&items[1].kind, NodeKind::Keyword(s) if s == "version")
        || !matches!(items[2].kind, NodeKind::Int(1))
    {
        return Err(invalid(
            "expected the complete fsim-sdf3-study version 1 schema",
        ));
    }
    let meta = fields(
        &items[3],
        "metadata",
        &[
            "name",
            "created",
            "context-of-use",
            "intended-decision",
            "decision-gate",
            "consequence",
        ],
    )?;
    for value in &meta[..4] {
        if !matches!(&value.kind, NodeKind::Str(s) if !s.is_empty() && s.len() <= 4096) {
            return Err(invalid("metadata strings must contain 1..=4096 bytes"));
        }
    }
    word(meta[4], "scoping-estimate")?;
    word(meta[5], "advisory")?;
    let seed = count(fields(&items[4], "seeds", &["root"])?[0])? as u64;
    let budgets = fields(
        &items[5],
        "budgets",
        &[
            "wall-seconds",
            "memory-bytes",
            "linear-iterations",
            "per-solve-iterations",
            "quadrature-boxes",
            "quadrature-points",
        ],
    )?;
    let capabilities = super::super::list(&items[6], "capabilities")?;
    if capabilities.len() != 4 {
        return Err(invalid("three explicit capabilities are required"));
    }
    for (value, expected) in capabilities.iter().zip([
        "capabilities",
        "optimization.marquee-topopt",
        "geometry.sdf",
        "physics.cutfem",
    ]) {
        word(value, expected)?;
    }
    word(fields(&items[7], "units", &["storage"])?[0], "SI")?;
    let domain_items = super::super::list(&items[8], "3-D domain")?;
    let is_constructive_affine = domain_items.get(2).is_some_and(|node| {
        matches!(&node.kind, NodeKind::Symbol(s) | NodeKind::Str(s) if s == "constructive-implicit-affine")
    });
    let is_constructive = is_constructive_affine
        || domain_items.get(2).is_some_and(|node| {
            matches!(&node.kind, NodeKind::Symbol(s) | NodeKind::Str(s) if s == "constructive-implicit")
        });
    let is_sampled = domain_items.get(2).is_some_and(|node| {
        matches!(&node.kind, NodeKind::Symbol(s) | NodeKind::Str(s) if s == "sampled-grid-sdf")
    });
    let domain = fields(
        &items[8],
        "domain",
        if is_constructive {
            &["type", "bounds", "shape"]
        } else if is_sampled {
            &[
                "type",
                "bounds",
                "origin-m",
                "spacing-m",
                "shape",
                "values-m",
            ]
        } else {
            &["type", "bounds", "height-m", "curvature-per-m"]
        },
    )?;
    let constructive = if is_constructive {
        Some(ConstructiveDomain {
            inner: csg::parse(domain[2])?,
            affine: is_constructive_affine,
        })
    } else {
        None
    };
    let physical = is_constructive
        || is_sampled
        || matches!(&domain[0].kind,
        NodeKind::Symbol(s) | NodeKind::Str(s) if s == "physical-curved-height-sdf");
    if !physical {
        word(domain[0], "curved-height-sdf")?;
    }
    let bounds = super::super::list(domain[1], "bounds")?;
    if bounds.len() != 2 {
        return Err(invalid("bounds require lower and upper SI vectors"));
    }
    let bounds = (vector(&bounds[0])?, vector(&bounds[1])?);
    let sampled = if is_sampled {
        Some(sampled::parse(&domain[2..], bounds)?)
    } else {
        None
    };
    let explicit_formulation = super::super::list(&items[9], "3-D physics")?.len() == 15;
    let physics = fields(
        &items[9],
        "physics",
        if explicit_formulation {
            &[
                "type",
                "initial-level",
                "maximum-level",
                "maximum-leaves",
                "youngs-modulus-pa",
                "poissons-ratio",
                "formulation",
            ]
        } else {
            &[
                "type",
                "initial-level",
                "maximum-level",
                "maximum-leaves",
                "youngs-modulus-pa",
                "poissons-ratio",
            ]
        },
    )?;
    word(physics[0], "elasticity-3d")?;
    let formulation = if explicit_formulation {
        match &physics[6].kind {
            NodeKind::Symbol(name) | NodeKind::Str(name) if name == "displacement" => {
                ElasticityFormulation3::Displacement
            }
            NodeKind::Symbol(name) | NodeKind::Str(name) if name == "bbar" => {
                ElasticityFormulation3::BBar
            }
            _ => return Err(invalid("formulation requires displacement or bbar")),
        }
    } else {
        ElasticityFormulation3::Displacement
    };
    let scenario_items = super::super::list(&items[10], "scenario")?;
    let mixed = scenario_items
        .get(3)
        .is_some_and(|node| matches!(&node.kind, NodeKind::Keyword(s) if s == "loads"));
    let scenario = fields(
        &items[10],
        "scenario",
        &["fixed-boundary", if mixed { "loads" } else { "body-loads" }],
    )?;
    let fixed = boundary(scenario[0])?;
    let load_nodes = super::super::list(scenario[1], "reference loads")?;
    if load_nodes.is_empty() || load_nodes.len() > 4 {
        return Err(invalid("declare 1..=4 reference loads"));
    }
    let mut loads = Vec::with_capacity(load_nodes.len());
    let mut surfaces = Vec::with_capacity(load_nodes.len());
    for load in load_nodes {
        if mixed {
            let values = fields(load, "load", &["body-n-m3", "surface", "weight"])?;
            loads.push((vector(values[0])?, scalar(values[2])?));
            surfaces.push(surface(values[1])?);
        } else {
            let values = fields(load, "load", &["density-n-m3", "weight"])?;
            loads.push((vector(values[0])?, scalar(values[1])?));
            surfaces.push(None);
        }
    }
    let objective = fields(&items[11], "objective", &["type", "sense", "unit"])?;
    let stress_mode = matches!(&objective[0].kind,
        NodeKind::Symbol(s) | NodeKind::Str(s) if s == "volume-fraction");
    let load_space_mode = matches!(&objective[0].kind,
        NodeKind::Symbol(s) | NodeKind::Str(s) if s == "dilated-volume-fraction");
    let objective_words = if stress_mode {
        ["volume-fraction", "minimize", "1"]
    } else if load_space_mode {
        ["dilated-volume-fraction", "minimize", "1"]
    } else {
        ["compliance", "minimize", "J"]
    };
    for (value, expected) in objective.iter().zip(objective_words) {
        word(value, expected)?;
    }
    let optimizer_items = super::super::list(&items[12], "3-D optimizer")?;
    let affine_compliance_mode = !stress_mode
        && !load_space_mode
        && optimizer_items.get(2).is_some_and(|node| {
            matches!(&node.kind, NodeKind::Symbol(s) | NodeKind::Str(s)
                if s == "affine-load-space-simp")
        });
    let affine_mode = affine_compliance_mode
        || (load_space_mode
            && optimizer_items.get(2).is_some_and(|node| {
                matches!(&node.kind, NodeKind::Symbol(s) | NodeKind::Str(s)
            if s == "affine-load-space-limited-simp")
            }));
    let mut stress_measure = StressMeasure3::NormalizedAverage;
    let mut load_space = None;
    let mut affine_load_space = None;
    let (density, volume, radius, updates, move_limit, marking, max_marks, schedule, stress) =
        if affine_mode {
            let opt = fields(
                &items[12],
                "optimizer",
                if affine_compliance_mode {
                    &[
                        "type",
                        "initial-density",
                        "filter-radius-m",
                        "max-updates",
                        "density-floor",
                        "volume-fraction",
                        "compliance-reference-j",
                        "threshold-offset",
                        "max-optimizer-evaluations",
                        "max-backtracks",
                        "tolerance",
                        "penal",
                        "beta",
                    ]
                } else {
                    &[
                        "type",
                        "initial-density",
                        "filter-radius-m",
                        "max-updates",
                        "density-floor",
                        "compliance-limit-j",
                        "threshold-offset",
                        "max-optimizer-evaluations",
                        "max-backtracks",
                        "tolerance",
                        "penal",
                        "beta",
                    ]
                },
            )?;
            word(
                opt[0],
                if affine_compliance_mode {
                    "affine-load-space-simp"
                } else {
                    "affine-load-space-limited-simp"
                },
            )?;
            let extra = usize::from(affine_compliance_mode);
            let volume = if affine_compliance_mode {
                scalar(opt[5])?
            } else {
                1.0
            };
            affine_load_space = Some(affine_load_space::Config {
                goal: if affine_compliance_mode {
                    AffineLoadSpaceDesignGoal3::WorstCompliance { volume_limit: volume }
                } else { affine_load_space::GOAL },
                cap_j: scalar(opt[5 + extra])?,
                stress: None,
                response_options: None,
                joint_sharpness: 40.0,
                options: fs_topopt::sdf3::robust::envelope::affine_load_space::design::AffineLoadSpaceDesignOptions3 {
                    robustness: fs_topopt::sdf3::robust::RobustOptions3 { threshold_offset: scalar(opt[6 + extra])? },
                    density_floor: scalar(opt[4])?,
                    optimizer: ProjectedAlOptions {
                        max_dimension: count(physics[3])?, max_evaluations: count(opt[7 + extra])?,
                        max_backtracks: count(opt[8 + extra])?, tolerance: scalar(opt[9 + extra])?,
                        ..Default::default()
                    },
                    ..Default::default()
                },
            });
            let params = SimpParams {
                penal: scalar(opt[10 + extra])?,
                beta: scalar(opt[11 + extra])?,
                ..Default::default()
            };
            (
                scalar(opt[1])?,
                volume,
                scalar(opt[2])?,
                count(opt[3])?,
                0.0,
                0.0,
                0,
                vec![params],
                None,
            )
        } else if load_space_mode {
            let opt = fields(
                &items[12],
                "optimizer",
                &[
                    "type",
                    "initial-density",
                    "filter-radius-m",
                    "max-updates",
                    "density-floor",
                    "compliance-limit-j",
                    "spectral-temperature",
                    "threshold-offset",
                    "max-optimizer-evaluations",
                    "max-backtracks",
                    "tolerance",
                    "penal",
                    "beta",
                ],
            )?;
            word(opt[0], "load-space-limited-simp")?;
            load_space = Some(load_space::Config {
                cap_j: scalar(opt[5])?, temperature: scalar(opt[6])?,
                options: fs_topopt::sdf3::robust::envelope::load_space::design::limits::LoadSpaceLimitedOptions3 {
                    robustness: fs_topopt::sdf3::robust::RobustOptions3 { threshold_offset: scalar(opt[7])? },
                    density_floor: scalar(opt[4])?,
                    optimizer: ProjectedAlOptions {
                        max_dimension: count(physics[3])?, max_evaluations: count(opt[8])?,
                        max_backtracks: count(opt[9])?, tolerance: scalar(opt[10])?,
                        ..Default::default()
                    },
                    ..Default::default()
                },
            });
            let params = SimpParams {
                penal: scalar(opt[11])?,
                beta: scalar(opt[12])?,
                ..Default::default()
            };
            (
                scalar(opt[1])?,
                1.0,
                scalar(opt[2])?,
                count(opt[3])?,
                0.0,
                0.0,
                0,
                vec![params],
                None,
            )
        } else if stress_mode {
            let opt = fields(
                &items[12],
                "optimizer",
                &[
                    "type",
                    "initial-density",
                    "filter-radius-m",
                    "max-updates",
                    "density-floor",
                    "stress-limit-pa",
                    "relaxation-power",
                    "aggregation-power",
                    "max-stress-points",
                    "max-evaluations",
                    "max-backtracks",
                    "tolerance",
                    "penal",
                    "beta",
                ],
            )?;
            stress_measure = match &opt[0].kind {
                NodeKind::Symbol(s) | NodeKind::Str(s) => match s.as_str() {
                    "stress-limited-simp" => StressMeasure3::NormalizedAverage,
                    "sampled-peak-limited-simp" => StressMeasure3::SampledPeakBound,
                    _ => {
                        return Err(invalid(
                            "expected stress-limited-simp or sampled-peak-limited-simp",
                        ));
                    }
                },
                _ => return Err(invalid("stress optimizer type must name its functional")),
            };
            let options = StressDesignOptions3 {
                stress: StressOptions3 {
                    relaxation_power: scalar(opt[6])?,
                    aggregation_power: scalar(opt[7])?,
                    max_cases: loads.len(),
                    max_points: count(opt[8])?,
                },
                stress_limit: scalar(opt[5])?,
                density_floor: scalar(opt[4])?,
                optimizer: ProjectedAlOptions {
                    max_dimension: count(physics[3])?,
                    max_evaluations: count(opt[9])?,
                    max_backtracks: count(opt[10])?,
                    tolerance: scalar(opt[11])?,
                    ..Default::default()
                },
            };
            let params = SimpParams {
                penal: scalar(opt[12])?,
                beta: scalar(opt[13])?,
                ..Default::default()
            };
            // Neutral values are unused by the explicitly separate stress driver.
            (
                scalar(opt[1])?,
                1.0,
                scalar(opt[2])?,
                count(opt[3])?,
                0.0,
                0.0,
                0,
                vec![params],
                Some(options),
            )
        } else {
            let opt = fields(
                &items[12],
                "optimizer",
                &[
                    "type",
                    "initial-density",
                    "volume-fraction",
                    "filter-radius-m",
                    "updates-per-stage",
                    "move-limit",
                    "marking-fraction",
                    "max-marks",
                    "schedule",
                ],
            )?;
            word(opt[0], "adaptive-simp")?;
            let stage_nodes = super::super::list(opt[8], "SIMP schedule")?;
            if stage_nodes.is_empty() || stage_nodes.len() > 4 {
                return Err(invalid("declare 1..=4 SIMP stages"));
            }
            let mut schedule = Vec::with_capacity(stage_nodes.len());
            for stage in stage_nodes {
                let pair = super::super::pair(stage, "(penal beta)")?;
                schedule.push(SimpParams {
                    penal: pair[0],
                    beta: pair[1],
                    ..Default::default()
                });
            }
            (
                scalar(opt[1])?,
                scalar(opt[2])?,
                scalar(opt[3])?,
                count(opt[4])?,
                scalar(opt[5])?,
                scalar(opt[6])?,
                count(opt[7])?,
                schedule,
                None,
            )
        };
    let mut solver = solver::Policy::Legacy;
    let mut region_node = None;
    let mut material_acceleration = None;
    let mut affine_dead_load = None;
    let mut affine_strength = false;
    let mut affine_responses = None;
    let mut affine_grid_assessment = None;
    let mut affine_grid_refinement = None;
    for node in &items[13..] {
        let section = super::super::list(node, "optional 3-D study section")?;
        match section.first().map(|n| &n.kind) {
            Some(NodeKind::Symbol(name))
                if name == "design-regions"
                    && region_node.is_none()
                    && matches!(solver, solver::Policy::Legacy)
                    && material_acceleration.is_none()
                    && affine_dead_load.is_none()
                    && !affine_strength
                    && affine_responses.is_none()
                    && affine_grid_assessment.is_none()
                    && affine_grid_refinement.is_none() =>
            {
                region_node = Some(node);
            }
            Some(NodeKind::Symbol(name))
                if name == "linear-solver"
                    && matches!(solver, solver::Policy::Legacy)
                    && material_acceleration.is_none()
                    && affine_dead_load.is_none()
                    && !affine_strength
                    && affine_responses.is_none()
                    && affine_grid_assessment.is_none()
                    && affine_grid_refinement.is_none() =>
            {
                solver = linear_solver(node)?;
            }
            Some(NodeKind::Symbol(name))
                if name == "material-acceleration"
                    && material_acceleration.is_none()
                    && affine_dead_load.is_none()
                    && !affine_strength
                    && affine_responses.is_none()
                    && affine_grid_assessment.is_none()
                    && affine_grid_refinement.is_none() =>
            {
                let values = fields(
                    node,
                    "material-acceleration",
                    &["density-kg-m3", "acceleration-m-s2", "max-stencil-terms"],
                )?;
                material_acceleration = Some(loading::MaterialAcceleration {
                    density_kg_m3: scalar(values[0])?,
                    acceleration_m_s2: vector(values[1])?,
                    max_terms: count(values[2])?,
                });
            }
            Some(NodeKind::Symbol(name))
                if name == "affine-dead-load"
                    && affine_dead_load.is_none()
                    && material_acceleration.is_some()
                    && affine_load_space.is_some()
                    && !affine_strength
                    && affine_responses.is_none()
                    && affine_grid_assessment.is_none()
                    && affine_grid_refinement.is_none() =>
            {
                let values = fields(node, "affine-dead-load", &["body-n-m3", "surface"])?;
                affine_dead_load = Some(loading::DeadLoad {
                    body_n_m3: vector(values[0])?,
                    surface: surface(values[1])?,
                });
            }
            Some(NodeKind::Symbol(name))
                if name == "affine-strength"
                    && !affine_strength
                    && material_acceleration.is_some()
                    && affine_responses.is_none()
                    && affine_grid_assessment.is_none()
                    && affine_grid_refinement.is_none() =>
            {
                let config = affine_load_space.as_mut().ok_or_else(|| {
                    invalid("affine-strength requires an affine load-space optimizer")
                })?;
                let values = fields(
                    node,
                    "affine-strength",
                    &[
                        "stress-limit-pa",
                        "relaxation-power",
                        "aggregation-power",
                        "max-stress-point-fields",
                        "joint-sharpness",
                    ],
                )?;
                config.stress = Some(fs_topopt::sdf3::robust::envelope::affine_load_space::stress::AffineStressLimit3 {
                    limit: scalar(values[0])?,
                    options: StressOptions3 {
                        relaxation_power: scalar(values[1])?,
                        aggregation_power: scalar(values[2])?,
                        max_cases: loads.len() + 1,
                        max_points: count(values[3])?,
                    },
                });
                config.joint_sharpness = scalar(values[4])?;
                affine_strength = true;
            }
            Some(NodeKind::Symbol(name))
                if name == "affine-responses"
                    && affine_responses.is_none()
                    && material_acceleration.is_some()
                    && affine_grid_assessment.is_none()
                    && affine_grid_refinement.is_none() =>
            {
                let config = affine_load_space.as_mut().ok_or_else(|| {
                    invalid("affine-responses requires an affine load-space optimizer")
                })?;
                let (family, joint_sharpness) = responses::parse(node)?;
                if affine_strength && joint_sharpness != config.joint_sharpness {
                    return Err(invalid(
                        "affine-responses and affine-strength must declare the same joint-sharpness",
                    ));
                }
                config.response_options = Some(family.options);
                config.joint_sharpness = joint_sharpness;
                affine_responses = Some(family);
            }
            Some(NodeKind::Symbol(name))
                if name == "affine-grid-assessment"
                    && affine_grid_assessment.is_none()
                    && material_acceleration.is_some()
                    && affine_load_space.is_some()
                    && affine_grid_refinement.is_none() =>
            {
                let values = fields(
                    node,
                    "affine-grid-assessment",
                    &[
                        "max-transfer-terms",
                        "compliance-change-tolerance",
                        "response-change-tolerance",
                        "stress-change-tolerance",
                        "inventory-change-tolerance",
                    ],
                )?;
                affine_grid_assessment = Some(affine_load_space::grid_assessment::Policy {
                    max_transfer_terms: count(values[0])?,
                    compliance_tolerance: scalar(values[1])?,
                    response_tolerance: scalar(values[2])?,
                    stress_tolerance: scalar(values[3])?,
                    inventory_tolerance: scalar(values[4])?,
                });
            }
            Some(NodeKind::Symbol(name))
                if name == "affine-grid-refinement"
                    && affine_grid_assessment.is_some()
                    && affine_grid_refinement.is_none() =>
            {
                let values = fields(
                    node,
                    "affine-grid-refinement",
                    &["max-updates", "max-optimizer-evaluations"],
                )?;
                affine_grid_refinement = Some(affine_load_space::grid_refinement::Policy {
                    max_updates: count(values[0])?,
                    max_evaluations: count(values[1])?,
                });
            }
            _ => {
                return Err(invalid(
                    "optional sections must be design-regions, linear-solver, material-acceleration, affine-dead-load, affine-strength, affine-responses, affine-grid-assessment, then affine-grid-refinement, without duplicates or unknown fields",
                ));
            }
        }
    }
    let canonical = fs_ir::sexpr::print(&root).map_err(|e| invalid(e.to_string()))?;
    let id = hash_domain(
        "org.frankensim.cli.sdf3-study.v1",
        format!(
            "{}\n{}\n{canonical}",
            if stress_mode {
                STRESS3_DRIVER
            } else if affine_mode {
                AFFINE_LOAD_SPACE3_DRIVER
            } else if load_space_mode {
                LOAD_SPACE3_DRIVER
            } else {
                SDF3_DRIVER
            },
            hash_bytes(include_bytes!("../../../../../constellation.lock")).to_hex(),
        )
        .as_bytes(),
    );
    let mut spec = Spec {
        canonical,
        id,
        seed,
        wall_s: scalar(budgets[0])?,
        memory: count(budgets[1])?,
        linear: count(budgets[2])?,
        per_solve: count(budgets[3])?,
        boxes: count(budgets[4])?,
        points: count(budgets[5])?,
        constructive,
        sampled,
        physical,
        bounds,
        fixed,
        height: if is_constructive || is_sampled {
            0.0
        } else {
            scalar(domain[2])?
        },
        curvature: if is_constructive || is_sampled {
            0.0
        } else {
            scalar(domain[3])?
        },
        level: u32::try_from(count(physics[1])?).map_err(|_| invalid("initial-level overflow"))?,
        max_level: u32::try_from(count(physics[2])?)
            .map_err(|_| invalid("maximum-level overflow"))?,
        leaves: count(physics[3])?,
        youngs: scalar(physics[4])?,
        poisson: scalar(physics[5])?,
        formulation,
        loads,
        surfaces,
        material_acceleration,
        affine_dead_load,
        density,
        volume,
        radius,
        updates,
        move_limit,
        marking,
        max_marks,
        schedule,
        regions: Vec::new(),
        solver,
        stress,
        stress_measure,
        load_space,
        affine_load_space,
        affine_responses,
        affine_grid_assessment,
        affine_grid_refinement,
    };
    // Validate the physical frame and grid envelope before deriving any indices.
    spec.validate()?;
    if let Some(node) = region_node {
        spec.regions = regions::parse(node, &spec)?;
    }
    Ok(spec)
}

impl Spec {
    /// One authored geometry seam for all equilibrium, refinement and replay paths.
    pub(super) fn authored_domain(&self) -> Option<&dyn CutSdf3> {
        if let Some(input) = &self.sampled {
            return Some(&input.field);
        }
        self.constructive
            .as_ref()
            .map(|shape| shape as &dyn CutSdf3)
    }

    fn validate(&self) -> Result<()> {
        if !(0.0 < self.wall_s && self.wall_s <= 86_400.0)
            || !(128 * 1024 * 1024..=8 * 1024 * 1024 * 1024).contains(&self.memory)
            || !(1..=2_000_000).contains(&self.linear)
            || !(1..=100_000).contains(&self.per_solve)
            || !(1..=2_000_000).contains(&self.boxes)
            || !(1..=4_000_000).contains(&self.points)
        {
            return Err(invalid(
                "wall, memory, Krylov or quadrature budget exceeds the admitted envelope",
            ));
        }
        let leaf_limit = if self.affine_grid_refinement.is_some() {
            4096
        } else {
            2048
        };
        if !(1..=2).contains(&self.level)
            || !(self.level..=5).contains(&self.max_level)
            || !(8usize.pow(self.level)..=leaf_limit).contains(&self.leaves)
            || (self.stress.is_none()
                && self.load_space.is_none()
                && self.affine_load_space.is_none()
                && !(1..=8).contains(&self.max_marks))
        {
            return Err(invalid(
                "initial octree level must be 1..=2, maximum 5, at most 2048 leaves (4096 with affine-grid-refinement) and 1..=8 adaptive marks",
            ));
        }
        self.solver.validate(self.level)?;
        if let Some(law) = self.material_acceleration {
            law.validate()?;
            if self.load_space.is_some() {
                return Err(invalid(
                    "load-space-limited-simp models a zero-centered force ellipsoid and cannot include a common material-acceleration offset",
                ));
            }
        }
        if let Some(law) = self.affine_dead_load {
            if self.affine_load_space.is_none() {
                return Err(invalid(
                    "affine-dead-load requires an affine load-space optimizer",
                ));
            }
            law.validate(self.level)?;
        }
        // Admission envelope, not a measured or certified peak-RSS bound.
        let stress_points = self
            .stress
            .map_or(0, |s| s.stress.max_points)
            .saturating_add(
                self.affine_load_space
                    .and_then(|c| c.stress)
                    .map_or(0, |s| s.options.max_points),
            );
        let stress_memory = 1024usize.saturating_mul(stress_points);
        let admitted_memory = (64 * 1024 * 1024 + 256 * self.points + 65_536 * self.leaves)
            .saturating_add(stress_memory)
            .saturating_add(
                if self.load_space.is_some() || self.affine_load_space.is_some() {
                    64 * self.leaves * self.leaves
                } else {
                    0
                },
            )
            .saturating_add(self.sampled.as_ref().map_or(0, |s| s.memory_envelope))
            .saturating_add(
                self.material_acceleration
                    .map_or(0, |law| law.memory_envelope()),
            )
            .saturating_add(
                self.affine_responses
                    .as_ref()
                    .map_or(0, |family| family.memory_envelope()),
            )
            .saturating_add(
                self.affine_grid_assessment
                    .map_or(0, |policy| policy.memory_envelope(self)),
            )
            .saturating_add(
                self.affine_grid_refinement
                    .map_or(0, |policy| policy.memory_envelope(self)),
            )
            .saturating_add(self.solver.memory_envelope(self.level));
        if admitted_memory > self.memory {
            return Err(invalid(
                "declared memory is too small for the requested geometry/field/solver envelope",
            ));
        }
        geometry::validate(self)?;
        if let Some(policy) = self.affine_grid_assessment {
            policy.validate(self)?;
        }
        let max_poisson = match self.formulation {
            ElasticityFormulation3::Displacement => 1.0 / 3.0,
            ElasticityFormulation3::BBar => 0.4999,
        };
        if !(1e-6..=1e15).contains(&self.youngs) || !(0.0..=max_poisson).contains(&self.poisson) {
            return Err(invalid(
                "Young's modulus must be in [1e-6,1e15] Pa; Poisson ratio must be in [0,1/3] for displacement or [0,0.4999] for explicit bbar",
            ));
        }
        if self.surfaces.len() != self.loads.len() {
            return Err(invalid("surface and body load families must align"));
        }
        let peak = self.stress.is_some() && self.stress_measure == StressMeasure3::SampledPeakBound;
        if !self.loads.iter().any(|(_, w)| *w > 0.0) {
            return Err(invalid(
                "at least one positive load-family weight is required",
            ));
        }
        for ((f, w), surface) in self.loads.iter().zip(&self.surfaces) {
            if (self.load_space.is_some() || self.affine_load_space.is_some()) && *w != 1.0 {
                return Err(invalid(
                    "load-space basis weights must be exactly one; author amplitudes and correlations in the force columns, not scenario probabilities",
                ));
            }
            if !(0.0 <= *w && *w <= 1.0)
                || (!peak && *w == 0.0)
                || f.iter().any(|v| !v.is_finite() || v.abs() > 1e12)
                || (f.iter().all(|v| *v == 0.0)
                    && surface.is_none()
                    && self.material_acceleration.is_none())
            {
                return Err(invalid(
                    "each case needs a nonzero reference load and weight in (0,1]; only sampled-peak-limited-simp admits zero weights, and still constrains those cases",
                ));
            }
            if let Some(surface) = surface {
                surface.validate(self.level)?;
            }
        }
        if self
            .schedule
            .iter()
            .any(|s| !(1.0..=5.0).contains(&s.penal) || !(0.0..=16.0).contains(&s.beta))
        {
            return Err(invalid(
                "SIMP penal must be 1..=5 and projection beta 0..=16",
            ));
        }
        if let Some(config) = self.affine_load_space {
            config.validate(self)?;
        } else if let Some(config) = self.load_space {
            config.validate(self)?;
        } else if let Some(stress) = self.stress {
            stress
                .optimizer
                .validate::<fs_topopt::sdf3::stress::StressError3>(self.leaves)
                .map_err(|e| invalid(e.to_string()))?;
            let params = self.schedule[0];
            let q = stress.stress.relaxation_power;
            let floor = fs_topopt::heaviside(stress.density_floor, params.beta, params.eta);
            let turnover = q * params.e_min / ((params.penal - q) * (1.0 - params.e_min));
            if self.max_level != self.level
                || !(1..=1024).contains(&self.updates)
                || !(0.01..=0.9).contains(&stress.density_floor)
                || !(stress.density_floor..=1.0).contains(&self.density)
                || !(1e-12..=1e15).contains(&stress.stress_limit)
                || !q.is_finite()
                || q < 1.0
                || q >= params.penal
                || !(2.0..=64.0).contains(&stress.stress.aggregation_power)
                || !(1..=1_000_000).contains(&stress.stress.max_points)
                || !(1..=10_000).contains(&stress.optimizer.max_evaluations)
                || !(1e-10..=1e-2).contains(&stress.optimizer.tolerance)
                || !floor.is_finite()
                || floor <= 0.0
                || !(fs_math::det::pow(floor, params.penal) > turnover)
            {
                return Err(invalid(
                    "stress-limited-simp requires a fixed initial octree, 1..=1024 updates, finite positive aggregate cap, 1<=q<penal, bounded stress/evaluation work, and a density floor above ersatz stress foldback",
                ));
            }
        } else if !(0.01..=0.99).contains(&self.density)
            || !(0.01..=0.99).contains(&self.volume)
            || !(1..=16).contains(&self.updates)
            || !(0.001..=0.5).contains(&self.move_limit)
            || !(0.0 < self.marking && self.marking <= 1.0)
        {
            return Err(invalid(
                "invalid raw density, volume, filter, update or marking control",
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "spec/grid_assessment_tests.rs"]
mod grid_assessment_tests;
