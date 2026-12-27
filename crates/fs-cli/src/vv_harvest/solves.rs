//! The solver runs behind the V&V scorecard.
//!
//! A scorecard row takes a [`Solved`], and only the constructors here make
//! one. Each of them runs a solver, so a number typed into the program cannot
//! become a row. A `Solved` also keeps the whole case it answered, which is
//! what the ledger stores and what `vv-harvest --row` runs again.

use std::fmt::Write as _;
use std::path::Path;

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_blake3::hash_bytes;
use fs_conduction::bc::{ThermalBc, ThermalBoundaryBuilder};
use fs_conduction::field::ScalarField;
use fs_conduction::fixtures::{box_grid, on_box_face};
use fs_conduction::lumped::{BiotGate, LumpedNetwork, LumpedNode, ValidityVerdict, solve_gated};
use fs_conduction::material::ConductivityModel;
use fs_conduction::mesh::ConductionMesh;
use fs_conduction::solve::{
    ConductionProblem, ConductionSolution, InitialGuess, LinearConfig, Nonlinearity, SolveConfig,
    StopRule, element_heat_flux, solve, solve_with_interfaces,
};
use fs_conduction::{
    AREA_SPECIFIC_THERMAL_RESISTANCE_DIMS, AREA_SPECIFIC_THERMAL_RESISTANCE_PROPERTY,
    InterfaceFacePair, InterfaceResistance, InterfaceSurface, ThermalInterfaces,
};
use fs_evidence::ValidityDomain;
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_lbm::conjugate::{
    RadiationConfig, STEFAN_BOLTZMANN, SolidMaterial, SurfaceExchange, Voxel, VoxelDomain,
};
use fs_matdb::{
    ClaimSet, InterfaceSystemCard, InterpolationPolicy, MaterialStateId, PropertyClaim,
    PropertyKey, PropertyValue, Provenance as MatdbProvenance, QueryPoint, SelectionPolicy,
    SurfaceSpec, SystemContext, UncertaintyModel,
};
use fs_math::det;
use fs_rep_mesh::TetComplex;

use super::quote;
use crate::exit;
use crate::material_state_input::JsonValue as J;

fn text(error: impl std::fmt::Display) -> String {
    error.to_string()
}

/// One number a solver returned, with the case it answers.
#[derive(Debug, Clone)]
pub(super) struct Solved {
    value: f64,
    solver: &'static str,
    input: String,
    output: String,
    warnings: Vec<String>,
}

impl Solved {
    /// The number the solver returned.
    pub(super) const fn value(&self) -> f64 {
        self.value
    }

    /// The solver that returned it.
    pub(super) const fn solver(&self) -> &'static str {
        self.solver
    }

    /// The case, as JSON: everything needed to run it again.
    pub(super) fn input(&self) -> &str {
        &self.input
    }

    /// What the solver returned, as JSON.
    pub(super) fn output(&self) -> &str {
        &self.output
    }

    /// Whether the solver said its own answer leaves out `subject`.
    pub(super) fn warns_about(&self, subject: &str) -> bool {
        self.warnings.iter().any(|warning| warning == subject)
    }

    /// The same answer from a product that says nothing about it.
    #[cfg(test)]
    pub(super) fn without_warnings(&self) -> Self {
        Self {
            warnings: Vec::new(),
            ..self.clone()
        }
    }

    /// Solve a conduction case with finite elements.
    pub(super) fn conduction(case: ConductionCase) -> Result<Self, String> {
        let (value, solution) = case.solve()?;
        let mut field = Vec::with_capacity(solution.temperature.len() * 8);
        for t in &solution.temperature {
            field.extend_from_slice(&t.to_bits().to_le_bytes());
        }
        Ok(Self {
            value,
            solver: "fs-conduction finite elements",
            input: case.to_json(),
            output: format!(
                "{{\"value\":{value:?},\"nodes\":{},\"temperature_blake3\":{}}}",
                solution.temperature.len(),
                quote(&hash_bytes(&field).to_hex())
            ),
            warnings: Vec::new(),
        })
    }

    /// Run a fin channel through `frankensim cooling-cht`; the value is its
    /// average Nusselt number.
    pub(super) fn fin_channel(channel: &FinChannel, ledger: &Path) -> Result<Self, String> {
        cooling_cht(&channel.name(), &channel.scene(), ledger, |result| {
            let heat_w = result.get("energy")?.get("advective_outflow_w")?.as_f64()?;
            Some(channel.nusselt(heat_w))
        })
    }

    /// Run two facing plates through `frankensim cooling-cht`; the value is
    /// the temperature of the heated plate, K.
    pub(super) fn facing_plates(plates: &FacingPlates, ledger: &Path) -> Result<Self, String> {
        cooling_cht("facing-plates", &plates.scene(), ledger, |result| {
            result.get("max_solid_temperature_k")?.as_f64()
        })
    }

    /// The share of its temperature difference that a slab still has, by the
    /// one-temperature model.
    pub(super) fn cooling_slab(slab: CoolingSlab) -> Result<Self, String> {
        match slab.ask(BiotGate::corpus_default())? {
            LumpedAnswer::Excess(value) => Ok(Self::plain(
                value,
                "fs-conduction lumped network",
                slab.to_json(),
            )),
            LumpedAnswer::Refused(words) => Err(words),
        }
    }

    /// The view factor between two black plates.
    pub(super) fn black_plates(plates: BlackPlates) -> Result<Self, String> {
        Ok(Self::plain(
            plates.view_factor()?,
            "fs-lbm surface exchange",
            format!(
                "{{\"case\":\"black-plates\",\"cells\":[4,4,6],\"voxel_m\":0.01,\"hot_k\":400.0,\"cold_k\":300.0,\"sides\":{}}}",
                quote(if plates.endless { "symmetry" } else { "wall" })
            ),
        ))
    }

    /// The hottest temperature of the heatsink project, K.
    pub(super) fn heatsink(project: HeatsinkProject, ledger: &Path) -> Result<Self, String> {
        let text = project.project()?;
        Ok(Self::plain(
            project.solve(ledger)?,
            "frankensim import, solve and report",
            format!(
                "{{\"case\":\"heatsink-fan\",\"project\":{},\"mesh_blake3\":{},\"material_blake3\":{}}}",
                quote(&text),
                quote(&hash_bytes(HeatsinkProject::MESH).to_hex()),
                quote(&hash_bytes(HeatsinkProject::MATERIAL).to_hex())
            ),
        ))
    }

    fn plain(value: f64, solver: &'static str, input: String) -> Self {
        Self {
            value,
            solver,
            input,
            output: format!("{{\"value\":{value:?}}}"),
            warnings: Vec::new(),
        }
    }
}

/// Run `cooling-cht` on `scene` as a user would, keeping the scene file and
/// the sealed run beside `ledger`.
fn cooling_cht(
    name: &str,
    scene: &str,
    ledger: &Path,
    read: impl Fn(&J) -> Option<f64>,
) -> Result<Solved, String> {
    let folder = ledger.with_extension("scenes");
    let path = folder.join(format!("{name}.json"));
    std::fs::create_dir_all(&folder)
        .and_then(|()| std::fs::write(&path, scene))
        .map_err(|e| format!("cannot write {}: {e}", path.display()))?;
    let args = [
        path.clone().into_os_string(),
        "--ledger".into(),
        ledger.as_os_str().to_owned(),
    ];
    let run = crate::cht_command::run(&args, true);
    if run.exit_code != exit::SUCCESS {
        return Err(format!("cooling-cht {}: {}", path.display(), run.stderr));
    }
    let result = J::parse(run.stdout.trim()).map_err(|e| format!("cooling-cht {name}: {e}"))?;
    let field = |key: &str| {
        result
            .str_field(key)
            .ok_or_else(|| format!("cooling-cht {name}: no `{key}` in its result"))
    };
    let value = read(&result).ok_or_else(|| format!("cooling-cht {name}: incomplete result"))?;
    let warnings = match result.get("warnings") {
        Some(J::Array(rows)) => rows
            .iter()
            .filter_map(|row| row.str_field("about").map(str::to_owned))
            .collect(),
        _ => Vec::new(),
    };
    Ok(Solved {
        value,
        solver: "cooling-cht",
        input: scene.to_owned(),
        output: format!(
            "{{\"value\":{value:?},\"run\":{},\"result_artifact\":{}}}",
            quote(field("run")?),
            quote(field("result_artifact")?)
        ),
        warnings,
    })
}

/// Conduction cases with an exact answer, on `cells` elements per direction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum ConductionCase {
    /// A 0.2 m slab between 340 K and 300 K; the value is its heat flux.
    FixedEnds { cells: usize, conductivity: f64 },
    /// A 0.1 m slab held at 395 K on one side and cooled by a 100 W/(m2 K)
    /// film at 295 K on the other; the value is the heat it loses.
    CooledFace { cells: usize, conductivity: f64 },
    /// A 0.1 m slab heated by 100 kW/m3 between walls at 300 K; the value is
    /// the rise at its centre.
    HeatedInside { cells: usize, conductivity: f64 },
    /// A plate whose edges follow `300 + x_slope x + 40 y`; the value is the
    /// temperature at an inside node, (0.5, 0.25, 0.05) m.
    LinearEdges { cells: usize, x_slope: f64 },
    /// Two 1 m cubes in series between 330 K and 300 K; the value is their
    /// resistance. `joint_m2_k_w` is `None` when the joint is left out.
    Stack {
        cells: usize,
        conductivity: f64,
        joint_m2_k_w: Option<f64>,
    },
}

type Region<'a> = (&'a str, &'a dyn Fn([f64; 3]) -> bool, ThermalBc);

impl ConductionCase {
    fn to_json(self) -> String {
        match self {
            Self::FixedEnds {
                cells,
                conductivity,
            } => format!(
                "{{\"case\":\"slab-fixed-ends\",\"cells\":{cells},\"conductivity_w_m_k\":{conductivity:?},\"length_m\":0.2,\"hot_k\":340.0,\"cold_k\":300.0}}"
            ),
            Self::CooledFace {
                cells,
                conductivity,
            } => format!(
                "{{\"case\":\"slab-cooled-face\",\"cells\":{cells},\"conductivity_w_m_k\":{conductivity:?},\"length_m\":0.1,\"hot_k\":395.0,\"film_w_m2_k\":100.0,\"air_k\":295.0}}"
            ),
            Self::HeatedInside {
                cells,
                conductivity,
            } => format!(
                "{{\"case\":\"slab-heated-inside\",\"cells\":{cells},\"conductivity_w_m_k\":{conductivity:?},\"length_m\":0.1,\"source_w_m3\":100000.0,\"walls_k\":300.0}}"
            ),
            Self::LinearEdges { cells, x_slope } => format!(
                "{{\"case\":\"plate-linear-edges\",\"cells\":{cells},\"size_m\":[1.0,0.5,0.1],\"edge_k\":\"300 + {x_slope:?} x + 40 y\",\"probe_m\":[0.5,0.25,0.05]}}"
            ),
            Self::Stack {
                cells,
                conductivity,
                joint_m2_k_w,
            } => format!(
                "{{\"case\":\"two-cube-stack\",\"cells\":{cells},\"conductivity_w_m_k\":{conductivity:?},\"joint_m2_k_w\":{},\"hot_k\":330.0,\"cold_k\":300.0}}",
                joint_m2_k_w.map_or_else(|| "null".to_owned(), |r| format!("{r:?}"))
            ),
        }
    }

    fn solve(self) -> Result<(f64, ConductionSolution), String> {
        match self {
            Self::FixedEnds {
                cells,
                conductivity,
            } => {
                let (mesh, solution) = solve_box(
                    [cells, 2, 2],
                    [0.2, 1.0, 1.0],
                    conductivity,
                    0.0,
                    &[
                        ("hot", &|p| on_box_face(p[0], 0.0), fixed(340.0)?),
                        ("cold", &|p| on_box_face(p[0], 0.2), fixed(300.0)?),
                    ],
                )?;
                let material = ConductivityModel::isotropic_declared(conductivity).map_err(text)?;
                let flux =
                    element_heat_flux(&mesh, &material, &solution.temperature).map_err(text)?;
                let mean = flux.iter().map(|q| q[0]).sum::<f64>() / flux.len() as f64;
                Ok((mean, solution))
            }
            Self::CooledFace {
                cells,
                conductivity,
            } => {
                let film = ThermalBc::robin(100.0, 295.0).map_err(text)?;
                let (_, solution) = solve_box(
                    [cells, 2, 2],
                    [0.1, 1.0, 1.0],
                    conductivity,
                    0.0,
                    &[
                        ("hot", &|p| on_box_face(p[0], 0.0), fixed(395.0)?),
                        ("film", &|p| on_box_face(p[0], 0.1), film),
                    ],
                )?;
                Ok((solution.report.energy.robin_out_w, solution))
            }
            Self::HeatedInside {
                cells,
                conductivity,
            } => {
                let ends = |p: [f64; 3]| on_box_face(p[0], 0.0) || on_box_face(p[0], 0.1);
                let (_, solution) = solve_box(
                    [cells, 2, 2],
                    [0.1, 1.0, 1.0],
                    conductivity,
                    100_000.0,
                    &[("walls", &ends, fixed(300.0)?)],
                )?;
                let peak = solution
                    .temperature
                    .iter()
                    .fold(f64::NEG_INFINITY, |a, &b| a.max(b));
                Ok((peak - 300.0, solution))
            }
            Self::LinearEdges { cells, x_slope } => {
                let counts = [cells, cells, 2];
                let size = [1.0, 0.5, 0.1];
                let edge = |p: [f64; 3]| 300.0 + x_slope * p[0] + 40.0 * p[1];
                let edges = ThermalBc::Dirichlet {
                    temperature: ScalarField::Nodal(
                        box_grid(counts, size).1.into_iter().map(edge).collect(),
                    ),
                };
                let (mesh, solution) =
                    solve_box(counts, size, 10.0, 0.0, &[("edges", &|_| true, edges)])?;
                // An inside node: every node on the surface is prescribed.
                let value = mesh
                    .positions()
                    .iter()
                    .zip(&solution.temperature)
                    .find(|(p, _)| {
                        on_box_face(p[0], 0.5) && on_box_face(p[1], 0.25) && on_box_face(p[2], 0.05)
                    })
                    .map(|(_, &t)| t)
                    .ok_or("the plate has no node at its centre: `cells` must be even")?;
                Ok((value, solution))
            }
            Self::Stack {
                cells,
                conductivity,
                joint_m2_k_w: Some(joint),
            } => stack_with_joint(cells, conductivity, joint),
            Self::Stack {
                cells,
                conductivity,
                joint_m2_k_w: None,
            } => {
                let (mesh, solution) = solve_box(
                    [2 * cells, cells, cells],
                    [2.0, 1.0, 1.0],
                    conductivity,
                    0.0,
                    &[
                        ("hot", &|p| on_box_face(p[0], 0.0), fixed(330.0)?),
                        ("cold", &|p| on_box_face(p[0], 2.0), fixed(300.0)?),
                    ],
                )?;
                let material = ConductivityModel::isotropic_declared(conductivity).map_err(text)?;
                let flux =
                    element_heat_flux(&mesh, &material, &solution.temperature).map_err(text)?;
                let mean = flux.iter().map(|q| q[0]).sum::<f64>() / flux.len() as f64;
                Ok((30.0 / mean, solution))
            }
        }
    }
}

fn fixed(kelvin: f64) -> Result<ThermalBc, String> {
    ThermalBc::dirichlet(kelvin).map_err(text)
}

fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new_clock_free();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let key = StreamKey {
            seed: 2804,
            kernel_id: 2804,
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

fn conduction_config() -> SolveConfig {
    SolveConfig {
        nonlinearity: Nonlinearity::FixedPoint {
            relaxation: 1.0,
            max_backtracks: 8,
        },
        stop: StopRule {
            residual_rtol: 1e-11,
            residual_atol: 1e-24,
            step_atol: 0.0,
            max_iterations: 12,
        },
        linear: LinearConfig {
            tolerance: 1e-13,
            max_iterations: 60_000,
            restart: 60,
        },
        initial: InitialGuess::DirichletMean,
    }
}

/// Solve steady conduction in a box whose unnamed faces are insulated.
fn solve_box(
    counts: [usize; 3],
    size: [f64; 3],
    conductivity: f64,
    source_w_m3: f64,
    regions: &[Region<'_>],
) -> Result<(ConductionMesh, ConductionSolution), String> {
    let (complex, positions) = box_grid(counts, size);
    let mesh = ConductionMesh::new(complex, positions).map_err(text)?;
    let material = ConductivityModel::isotropic_declared(conductivity).map_err(text)?;
    let source = ScalarField::Uniform(source_w_m3);
    let mut builder = ThermalBoundaryBuilder::new(&mesh);
    for (name, inside, condition) in regions {
        builder = builder
            .region(name, |face| inside(face.centroid), condition.clone())
            .map_err(text)?;
    }
    let boundary = builder.adiabatic_remainder().finish().map_err(text)?;
    let solution = with_cx(|cx| {
        solve(
            cx,
            ConductionProblem {
                element_materials: None,
                mesh: &mesh,
                boundary: &boundary,
                material: &material,
                source: &source,
            },
            conduction_config(),
        )
    })
    .map_err(text)?;
    Ok((mesh, solution))
}

/// Two unit cubes meeting at a joint of `joint` m2 K/W between 330 K and 300 K.
#[allow(clippy::too_many_lines)] // one mesh, one interface card, one solve
fn stack_with_joint(
    cells: usize,
    conductivity: f64,
    joint: f64,
) -> Result<(f64, ConductionSolution), String> {
    let mut tets = Vec::new();
    let mut positions = Vec::new();
    for slab in 0..2 {
        let (complex, slab_positions) = box_grid([cells; 3], [1.0, 1.0, 1.0]);
        let offset = u32::try_from(positions.len()).map_err(text)?;
        tets.extend(complex.tets.into_iter().map(|t| t.map(|v| v + offset)));
        positions.extend(
            slab_positions
                .into_iter()
                .map(|[x, y, z]| [x + f64::from(slab), y, z]),
        );
    }
    let mesh = ConductionMesh::new(TetComplex::from_tets(positions.len(), tets), positions)
        .map_err(text)?;
    let boundary = ThermalBoundaryBuilder::new(&mesh)
        .region("hot", |f| on_box_face(f.centroid[0], 0.0), fixed(330.0)?)
        .map_err(text)?
        .region("cold", |f| on_box_face(f.centroid[0], 2.0), fixed(300.0)?)
        .map_err(text)?
        .adiabatic_remainder()
        .finish()
        .map_err(text)?;

    let surface = |material: &str, texture: &str| SurfaceSpec {
        material: MaterialStateId {
            chemistry: material.to_string(),
            phase: "solid".to_string(),
            process: "as-fixtured".to_string(),
            revision: 0,
        },
        texture_frame: texture.to_string(),
    };
    let mut claims = ClaimSet::new();
    claims
        .insert_claim(PropertyClaim {
            key: PropertyKey::new(
                AREA_SPECIFIC_THERMAL_RESISTANCE_PROPERTY,
                AREA_SPECIFIC_THERMAL_RESISTANCE_DIMS,
            ),
            value: PropertyValue::Scalar {
                value: joint,
                dims: AREA_SPECIFIC_THERMAL_RESISTANCE_DIMS,
            },
            validity: ValidityDomain::unconstrained(),
            uncertainty: UncertaintyModel::HalfWidth {
                half_width: 0.01,
                confidence: 0.95,
            },
            interpolation: InterpolationPolicy::ConstantWithinValidity,
            observations: Vec::new(),
            provenance: MatdbProvenance {
                source: "two-cube stack of the V&V scorecard".to_string(),
                license: "internal-test-use".to_string(),
                artifact: None,
            },
        })
        .map_err(|e| format!("{e:?}"))?;
    let card = InterfaceSystemCard::assemble(
        surface("solid-a", "interface-normal-plus-x"),
        surface("solid-b", "interface-normal-minus-x"),
        SystemContext {
            medium: "dry".to_string(),
            third_body: Some("declared-contact-layer".to_string()),
            environment: "vacuum".to_string(),
            history: "unaged".to_string(),
        },
        claims,
        Vec::new(),
    )
    .map_err(|e| format!("{e:?}"))?;
    let resistance = InterfaceResistance::from_card(
        "bondline",
        &card,
        &QueryPoint::new(),
        SelectionPolicy::SingleClaimOnly,
    )
    .map_err(text)?;
    let pairs: Vec<InterfaceFacePair> = ThermalInterfaces::coincident_face_pairs(&mesh)
        .map_err(text)?
        .into_iter()
        .map(|pair| {
            if mesh.boundary()[pair.side_a].outward_normal[0] > 0.0 {
                pair
            } else {
                InterfaceFacePair {
                    side_a: pair.side_b,
                    side_b: pair.side_a,
                }
            }
        })
        .collect();
    let interface = InterfaceSurface::new("bondline", pairs, resistance).map_err(text)?;
    let interfaces = ThermalInterfaces::new(&mesh, &boundary, vec![interface]).map_err(text)?;
    let material = ConductivityModel::isotropic_declared(conductivity).map_err(text)?;
    let source = ScalarField::Uniform(0.0);
    let solution = with_cx(|cx| {
        solve_with_interfaces(
            cx,
            ConductionProblem {
                element_materials: None,
                mesh: &mesh,
                boundary: &boundary,
                material: &material,
                source: &source,
            },
            &interfaces,
            conduction_config(),
        )
    })
    .map_err(text)?;
    let heat_w = solution
        .report
        .interface_fluxes
        .first()
        .ok_or("the stack reports no heat through its joint")?
        .heat_rate_a_to_b_w;
    Ok((30.0 / heat_w, solution))
}

/// How finely a fin channel is cut.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum FinGrid {
    /// Seconds in an unoptimised build; for tests.
    #[cfg(test)]
    Coarse,
    /// The grid of the published rows.
    Fine,
}

/// One repeating channel of the heat sinks that Pires-Fonseca et al. measured
/// (2024): aluminium fins 0.86 mm thick and 11.3 mm tall, 1.86 mm apart on a
/// 90 mm base at 40 C, in air entering at 18 C.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct FinChannel {
    /// Reynolds number on the hydraulic diameter of the channel.
    pub reynolds: f64,
    /// Five strips of 14 mm, 5 mm apart, instead of one 90 mm plate.
    pub strips: bool,
    /// Conductivity of the air, W/(m K).
    pub air_conductivity: f64,
    pub grid: FinGrid,
}

impl FinChannel {
    const LENGTH: f64 = 0.090;
    const HEIGHT: f64 = 0.0113;
    const GAP: f64 = 0.001_86;
    const THICKNESS: f64 = 0.000_86;
    const FIN_CONDUCTIVITY: f64 = 200.0;
    const VISCOSITY: f64 = 1.516e-5;
    const INLET_K: f64 = 291.15;
    const BASE_K: f64 = 313.15;
    pub(super) const AIR_CONDUCTIVITY: f64 = 0.025_14;

    fn name(&self) -> String {
        format!(
            "{}-re{}",
            if self.strips {
                "strip-fins"
            } else {
                "flat-fins"
            },
            self.reynolds
        )
    }

    fn hydraulic_diameter() -> f64 {
        2.0 * Self::GAP * Self::HEIGHT / (Self::GAP + Self::HEIGHT)
    }

    /// Start and end of each fin along the flow, m.
    fn fins(&self) -> Vec<(f64, f64)> {
        if self.strips {
            [0.0, 0.019, 0.038, 0.057, 0.076]
                .map(|start| (start, start + 0.014))
                .to_vec()
        } else {
            vec![(0.0, Self::LENGTH)]
        }
    }

    /// The `cooling-cht` scene: half a gap and half a fin between symmetry
    /// planes, the base at its measured temperature and the tips insulated.
    fn scene(&self) -> String {
        // Cells: flat fin along the flow, a strip and the space behind it
        // along the flow, half gap, half fin, height.
        let (flat, strip, space, half_gap, half_fin, height) = match self.grid {
            #[cfg(test)]
            FinGrid::Coarse => (12, 4, 2, 4, 2, 8),
            FinGrid::Fine if self.strips => (0, 7, 3, 6, 2, 10),
            FinGrid::Fine => (27, 0, 0, 9, 3, 15),
        };
        let segment = |end: f64, length: f64, cells: i32| {
            format!(
                "{{\"to_m\":{end:?},\"voxel_m\":{:?}}}",
                length / f64::from(cells)
            )
        };
        let fins = self.fins();
        let mut along = Vec::new();
        for (index, &(start, end)) in fins.iter().enumerate() {
            if index > 0 {
                along.push(segment(start, start - fins[index - 1].1, space));
            }
            along.push(segment(
                end,
                end - start,
                if self.strips { strip } else { flat },
            ));
        }
        let near = 0.5 * Self::GAP;
        let far = 0.5 * (Self::GAP + Self::THICKNESS);
        let solids: Vec<String> = fins
            .iter()
            .map(|(start, end)| {
                format!(
                    "{{\"material\":\"aluminium\",\"min_m\":[{start:?},{near:?},0.0],\"max_m\":[{end:?},{far:?},{:?}]}}",
                    Self::HEIGHT
                )
            })
            .collect();
        format!(
            "{{\"schema\":\"frankensim.cooling-cht.v1\",\"grid\":{{\"x\":[{}],\"y\":[{},{}],\"z\":[{}]}},\"fluid\":{{\"density_kg_m3\":1.204,\"specific_heat_j_kg_k\":1007.0,\"conductivity_w_m_k\":{:?},\"kinematic_viscosity_m2_s\":{:?}}},\"materials\":[{{\"name\":\"aluminium\",\"conductivity_w_m_k\":{:?}}}],\"solids\":[{}],\"faces\":{{\"x-\":{{\"type\":\"inlet\",\"velocity_m_s\":[{:?},0,0],\"temperature_k\":{:?}}},\"x+\":{{\"type\":\"opening\",\"ambient_k\":{:?}}},\"y-\":{{\"type\":\"symmetry\"}},\"y+\":{{\"type\":\"symmetry\"}},\"z-\":{{\"type\":\"wall\",\"temperature_k\":{:?}}},\"z+\":{{\"type\":\"wall\"}}}},\"solver\":{{\"tolerance\":1e-6,\"energy_convection\":\"exponential\",\"momentum_convection\":\"minmod\"}}}}\n",
            along.join(","),
            segment(near, near, half_gap),
            segment(far, far - near, half_fin),
            segment(Self::HEIGHT, Self::HEIGHT, height),
            self.air_conductivity,
            Self::VISCOSITY,
            Self::FIN_CONDUCTIVITY,
            solids.join(","),
            self.reynolds * Self::VISCOSITY / Self::hydraulic_diameter(),
            Self::INLET_K,
            Self::INLET_K,
            Self::BASE_K,
        )
    }

    /// The paper's average Nusselt number for `heat_w` leaving half a channel:
    /// the film coefficient on the base and on the fin sides at the fins' own
    /// efficiency, over the inlet temperature difference, with the
    /// conductivity of real air.
    fn nusselt(&self, heat_w: f64) -> f64 {
        let fin_length: f64 = self.fins().iter().map(|(start, end)| end - start).sum();
        let base_area =
            Self::LENGTH * 0.5 * (Self::GAP + Self::THICKNESS) - fin_length * 0.5 * Self::THICKNESS;
        let fin_area = fin_length * Self::HEIGHT;
        let conductance = heat_w / (Self::BASE_K - Self::INLET_K);
        let mut film = conductance / (base_area + fin_area);
        for _ in 0..60 {
            let m = det::sqrt(2.0 * film / (Self::FIN_CONDUCTIVITY * Self::THICKNESS));
            let efficiency = det::tanh(m * Self::HEIGHT) / (m * Self::HEIGHT);
            film = conductance / (base_area + efficiency * fin_area);
        }
        film * Self::hydraulic_diameter() / Self::AIR_CONDUCTIVITY
    }
}

/// Two endless plates 20 mm apart in still air: the lower one takes 500 W/m2,
/// the upper one is held at 300 K.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct FacingPlates {
    /// What the scene says about the plates' emissivity; `None` says nothing.
    pub declared_emissivity: Option<f64>,
}

impl FacingPlates {
    const GAP: f64 = 0.02;
    const PLATE: f64 = 0.002;
    const PLATE_CONDUCTIVITY: f64 = 200.0;
    const AIR_CONDUCTIVITY: f64 = 0.025_14;
    const FLUX: f64 = 500.0;
    const COLD_K: f64 = 300.0;

    fn scene(&self) -> String {
        let emissivity = self
            .declared_emissivity
            .map_or_else(String::new, |e| format!(",\"emissivity\":{e:?}"));
        let (near, far) = (Self::PLATE + Self::GAP, 2.0 * Self::PLATE + Self::GAP);
        let mut out = String::from(
            "{\"schema\":\"frankensim.cooling-cht.v1\",\"grid\":{\"x\":[{\"to_m\":0.04,\"voxel_m\":0.01}],\"y\":[{\"to_m\":0.04,\"voxel_m\":0.01}],\"z\":[",
        );
        let _ = write!(
            out,
            "{{\"to_m\":{:?},\"voxel_m\":{:?}}},{{\"to_m\":{near:?},\"voxel_m\":0.005}},{{\"to_m\":{far:?},\"voxel_m\":{:?}}}]}},\"fluid\":{{\"density_kg_m3\":1.204,\"specific_heat_j_kg_k\":1007.0,\"conductivity_w_m_k\":{:?},\"kinematic_viscosity_m2_s\":1.516e-5}},\"materials\":[{{\"name\":\"plate\",\"conductivity_w_m_k\":{:?}{emissivity}}}],\"solids\":[{{\"material\":\"plate\",\"min_m\":[0.0,0.0,0.0],\"max_m\":[0.04,0.04,{:?}]}},{{\"material\":\"plate\",\"min_m\":[0.0,0.0,{near:?}],\"max_m\":[0.04,0.04,{far:?}]}}],\"faces\":{{\"x-\":{{\"type\":\"symmetry\"}},\"x+\":{{\"type\":\"symmetry\"}},\"y-\":{{\"type\":\"symmetry\"}},\"y+\":{{\"type\":\"symmetry\"}},\"z-\":{{\"type\":\"wall\",\"heat_flux_w_m2\":{:?}}},\"z+\":{{\"type\":\"wall\",\"temperature_k\":{:?}}}}}}}\n",
            Self::PLATE,
            Self::PLATE,
            Self::PLATE,
            Self::AIR_CONDUCTIVITY,
            Self::PLATE_CONDUCTIVITY,
            Self::PLATE,
            Self::FLUX,
            Self::COLD_K,
        );
        out
    }

    /// The exact mid-plane temperature of the heated plate when both plates
    /// have `emissivity`: air conduction and grey exchange carry the flux
    /// together. Endless plates see only each other, so the view factor is 1.
    pub(super) fn exact_hot_k(emissivity: f64) -> f64 {
        const SIGMA: f64 = 5.670_374_419e-8;
        let half_plate = Self::FLUX * 0.5 * Self::PLATE / Self::PLATE_CONDUCTIVITY;
        // Heat enters below the heated plate's middle and leaves above the
        // cold plate's.
        let cold = Self::COLD_K + 2.0 * half_plate;
        let carried = |hot: f64| {
            Self::AIR_CONDUCTIVITY * (hot - cold) / Self::GAP
                + SIGMA * (hot.powi(4) - cold.powi(4)) / (2.0 / emissivity - 1.0)
        };
        let (mut low, mut high) = (cold, cold + Self::FLUX * Self::GAP / Self::AIR_CONDUCTIVITY);
        for _ in 0..200 {
            let middle = 0.5 * (low + high);
            if carried(middle) < Self::FLUX {
                low = middle;
            } else {
                high = middle;
            }
        }
        0.5 * (low + high) + half_plate
    }
}

/// A 0.1 m slab of conductivity 1 W/(m K) that starts 100 K above the air and
/// is cooled on both sides.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct CoolingSlab {
    /// Film coefficient on both sides, W/(m2 K).
    pub film: f64,
    pub time_s: f64,
}

/// What the one-temperature model answered for a [`CoolingSlab`].
#[derive(Debug, Clone)]
pub(super) enum LumpedAnswer {
    /// The model refused; the text is its own.
    Refused(String),
    /// Remaining share of the initial temperature difference.
    Excess(f64),
}

impl CoolingSlab {
    const HALF_THICKNESS: f64 = 0.05;
    const CONDUCTIVITY: f64 = 1.0;
    const HEAT_CAPACITY: f64 = 2.0e6;

    /// Biot number 0.05 after one time constant: one temperature describes it.
    pub(super) const SLOW: Self = Self {
        film: 1.0,
        time_s: 100_000.0,
    };
    /// Biot number 5 after one time constant: far from one temperature.
    pub(super) const FAST: Self = Self {
        film: 100.0,
        time_s: 1_000.0,
    };

    /// The case as JSON.
    pub(super) fn to_json(self) -> String {
        format!(
            "{{\"case\":\"slab-as-one-temperature\",\"half_thickness_m\":{:?},\"conductivity_w_m_k\":{:?},\"heat_capacity_j_m3_k\":{:?},\"film_w_m2_k\":{:?},\"time_s\":{:?}}}",
            Self::HALF_THICKNESS,
            Self::CONDUCTIVITY,
            Self::HEAT_CAPACITY,
            self.film,
            self.time_s
        )
    }

    /// Ask the one-temperature model of `fs-conduction`, behind `gate`.
    pub(super) fn ask(self, gate: BiotGate) -> Result<LumpedAnswer, String> {
        let node = LumpedNode::new(
            "slab",
            Self::HEAT_CAPACITY * Self::HALF_THICKNESS,
            self.film,
            Self::HALF_THICKNESS,
            Self::CONDUCTIVITY,
            1.0,
        )
        .map_err(text)?;
        let network = LumpedNetwork::new(vec![node], 300.0).map_err(text)?;
        match solve_gated(&network, gate, &[0.0], &[400.0], self.time_s) {
            Ok(answer) => Ok(LumpedAnswer::Excess(
                (answer.temperature_k[0] - 300.0) / 100.0,
            )),
            Err(error) => match gate.adjudicate(&network) {
                ValidityVerdict::Refused { .. } => Ok(LumpedAnswer::Refused(error.to_string())),
                ValidityVerdict::Admitted { .. } => Err(error.to_string()),
            },
        }
    }

    /// The exact mean excess, from the series for a plane wall:
    /// `zeta tan(zeta) = Bi`.
    pub(super) fn exact_excess(self) -> f64 {
        let biot = self.film * Self::HALF_THICKNESS / Self::CONDUCTIVITY;
        let fourier = Self::CONDUCTIVITY * self.time_s
            / (Self::HEAT_CAPACITY * Self::HALF_THICKNESS * Self::HALF_THICKNESS);
        let mut sum = 0.0;
        for branch in 0..12 {
            let start = f64::from(branch) * std::f64::consts::PI;
            let (mut low, mut high) = (start, start + std::f64::consts::FRAC_PI_2);
            for _ in 0..200 {
                let zeta = 0.5 * (low + high);
                // The root of zeta sin(zeta) - Bi cos(zeta), with the sign the
                // branch gives it.
                let value = (zeta * det::sin(zeta) - biot * det::cos(zeta))
                    * if branch % 2 == 0 { 1.0 } else { -1.0 };
                if value < 0.0 {
                    low = zeta;
                } else {
                    high = zeta;
                }
            }
            let zeta = 0.5 * (low + high);
            let (sin, cos) = det::sin_cos(zeta);
            sum += 2.0 * sin * sin / (zeta * (zeta + sin * cos)) * det::exp(-zeta * zeta * fourier);
        }
        sum
    }
}

/// Two black plates as far apart as they are wide, at 400 K and 300 K.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct BlackPlates {
    /// Symmetry planes on the four open sides, which make the plates endless;
    /// otherwise walls that scatter.
    pub endless: bool,
}

impl BlackPlates {
    /// The view factor from one plate to the other: the heat that the
    /// surface-exchange solver moves over the heat endless black plates would.
    fn view_factor(self) -> Result<f64, String> {
        const CELL: f64 = 0.01;
        let domain = VoxelDomain::from_fn(4, 4, 6, CELL, |p| {
            if p[2] < CELL || p[2] > 5.0 * CELL {
                Voxel::Solid(0)
            } else {
                Voxel::Fluid
            }
        })
        .map_err(text)?;
        let hot = |cell: usize| domain.coords(cell)[2] == 0;
        let temperature: Vec<f64> = (0..domain.cell_count())
            .map(|cell| if hot(cell) { 400.0 } else { 300.0 })
            .collect();
        let mut config = RadiationConfig::new(vec![1.0], [None; 6]);
        let sides = self.endless;
        config.mirrors = [sides, sides, sides, sides, false, false];
        let exchange = SurfaceExchange::build(
            &domain,
            &[SolidMaterial::new("plate", 200.0)],
            &config,
            &CancelGate::new_clock_free(),
        )
        .map_err(text)?;
        let heat_w: f64 = exchange
            .sinks(&temperature, &exchange.irradiation(&temperature))
            .iter()
            .filter(|sink| hot(sink.cell))
            .map(|sink| sink.conductance_w_k * (400.0 - sink.temperature_k))
            .sum();
        let area = 16.0 * CELL * CELL;
        let black = STEFAN_BOLTZMANN * area * (400.0_f64.powi(4) - 300.0_f64.powi(4));
        Ok(heat_w / black)
    }
}

/// The project `examples/heatsink-fan`: a finned heatsink from an STL file, a
/// fan curve and a chip, solved from import to report.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct HeatsinkProject {
    pub power_w: f64,
}

impl HeatsinkProject {
    const PROJECT: &str = include_str!("../../../../examples/heatsink-fan/heatsink-fan.fsim");
    const MESH: &[u8] = include_bytes!("../../../../examples/heatsink-fan/heatsink.stl");
    const MATERIAL: &[u8] = include_bytes!("../../../../examples/packs/aa6061.fsmcdpk");

    /// The shipped project at `power_w`, with time for a slow computer.
    fn project(self) -> Result<String, String> {
        let mut project = Self::PROJECT.to_owned();
        for (old, new) in [
            (":watts 3.0kg", format!(":watts {:?}kg", self.power_w)),
            (":solve-time 60.0s", ":solve-time 1800.0s".to_owned()),
        ] {
            if project.matches(old).count() != 1 {
                return Err(format!("heatsink-fan.fsim no longer says `{old}` once"));
            }
            project = project.replace(old, &new);
        }
        Ok(project)
    }

    /// The hottest temperature of the heatsink, K.
    fn solve(self, ledger: &Path) -> Result<f64, String> {
        let folder = ledger.with_extension("scenes");
        let file = |name: &str| folder.join(name).display().to_string();
        let (project, mesh, pack) = (
            file("heatsink-fan.fsim"),
            file("heatsink.stl"),
            file("aa6061.fsmcdpk"),
        );
        let text = self.project()?;
        std::fs::create_dir_all(&folder)
            .and_then(|()| std::fs::write(&project, text))
            .and_then(|()| std::fs::write(&mesh, Self::MESH))
            .and_then(|()| std::fs::write(&pack, Self::MATERIAL))
            .map_err(|e| format!("cannot write the heatsink project: {e}"))?;
        let ledger = ledger.display().to_string();
        let command = |arguments: &[&str]| {
            let run = crate::run(
                std::iter::once("--json")
                    .chain(arguments.iter().copied())
                    .map(str::to_owned),
            );
            let last = run.stdout.lines().last().unwrap_or_default();
            match J::parse(last) {
                Ok(answer) if run.exit_code == exit::SUCCESS => Ok(answer),
                _ => Err(format!("{}: {last} {}", arguments.join(" "), run.stderr)),
            }
        };
        command(&[
            "import",
            &project,
            &mesh,
            &ledger,
            "--unit",
            "m",
            "--max-hole-edges",
            "0",
        ])?;
        let solved = command(&["solve", &project, &ledger, "--materials", &pack])?;
        let run = solved.str_field("run").ok_or("the solve names no run")?;
        let report = command(&["report", run, &ledger])?;
        let path = report
            .str_field("report_json")
            .ok_or("the report names no file")?;
        let report = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        let Ok(report) = J::parse(&report) else {
            return Err(format!("{path} is not JSON"));
        };
        let Some(J::Array(stages)) = report.get("stages") else {
            return Err(format!("{path} has no stages"));
        };
        stages
            .iter()
            .find_map(|stage| {
                let printed = stage.get("summary")?.str_field("temperature_max")?;
                printed.parse().ok()
            })
            .ok_or_else(|| format!("{path} has no temperature"))
    }
}
