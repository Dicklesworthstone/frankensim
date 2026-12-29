//! A buried round conductor on the cross-section path: `fs_mesh::planar`
//! regions, one extruded layer, and this crate's tetrahedral solver.
//!
//! The exact answer is Kennelly's: a cylinder of radius `r` whose axis is `d`
//! below an isothermal plane has the resistance `arccosh(d/r) / (2 pi k)` per
//! metre. The half-space is cut off on a half circle of radius `R` about the
//! foot point. An adiabatic cut can only raise the resistance and an isothermal
//! one can only lower it, so the two bracket the exact value. For a thin wire the
//! method of images puts them at equal distances from it,
//! `ln((1 + s) / (1 - s)) / (2 pi k)` with `s = (d/R)^2`. Beyond the cut the
//! field is that of a dipole and falls as `1/R`, which is what a Robin condition
//! with `h = k / R` states, so that third cut has almost no error of its own.
mod support;

use fs_conduction::assemble::{assemble_operator, full_residual};
use fs_conduction::material::{ElementMaterials, MaterialId, MaterialTable};
use fs_conduction::power::PowerMap;
use fs_conduction::{
    BoundaryFace, ConductionMesh, ConductionProblem, ConductivityModel, InitialGuess, LinearConfig,
    Nonlinearity, ScalarField, SolveConfig, StopRule, ThermalBc, ThermalBoundaryBuilder, solve,
};
use fs_exec::Cx;
use fs_mesh::planar::{
    CurveSegment, ExtrudedLayer, Interface, LayerFace, Loop, PlanarBudget, PlanarCurve,
    PlanarOptions, PlanarOutline, RegionMesh, RegionOutline, RegionSeed, mesh_regions,
};
use std::collections::{BTreeMap, BTreeSet};
use support::with_cx;

const K: f64 = 0.04;
const RADIUS: f64 = 0.0045;
const DEPTH: f64 = 0.1;
const CUT: f64 = 0.4;
/// The value of the closed form for the numbers above [K m/W].
const KENNELLY: f64 = 15.094_785_326;
const COPPER_K: f64 = 400.0;
const HEAT_W_PER_M: f64 = 1.0;
const CHORDS: usize = 16;
const COPPER: u32 = 1;
const INSULATION: u32 = 2;
const GRID: f64 = 1.0 / 1_099_511_627_776.0; // 2^-40 m
const PLANE_K: f64 = 300.0;
const RISE_K: f64 = 10.0;
const BUDGET: PlanarBudget = PlanarBudget {
    max_vertices: 40_000,
    max_triangles: 80_000,
    max_refinement_steps: 40_000,
};

fn part_of_pi(i: usize, of: usize) -> f64 {
    core::f64::consts::PI * i as f64 / of as f64
}

/// Whether the conductor is a hole held at a temperature or a region of copper.
#[derive(Clone, Copy, PartialEq)]
enum Wire {
    Hole,
    Copper,
}

/// The coarse section. Segments `0..CHORDS` of the outline are the cut and
/// segment `CHORDS` is the plane.
fn section(wire: Wire, cx: &Cx<'_>) -> RegionMesh {
    let circle: Vec<[f64; 2]> = (0..CHORDS)
        .map(|i| {
            let a = 2.0 * part_of_pi(i, CHORDS);
            [
                RADIUS * fs_math::det::cos(a),
                RADIUS * fs_math::det::sin(a) - DEPTH,
            ]
        })
        .collect();
    let mut outer: Vec<[f64; 2]> = (0..=CHORDS)
        .map(|i| {
            let a = part_of_pi(i, CHORDS);
            [CUT * fs_math::det::cos(a), -CUT * fs_math::det::sin(a)]
        })
        .collect();
    outer[0] = [CUT, 0.0];
    outer[CHORDS] = [-CUT, 0.0];
    let chord = 2.0 * RADIUS * fs_math::det::sin(part_of_pi(1, CHORDS));
    let size = |p: [f64; 2]| {
        let height = p[1] + DEPTH;
        let from_wire = fs_math::det::sqrt(p[0] * p[0] + height * height) - RADIUS;
        1.05 * chord + 0.5 * from_wire.max(0.0)
    };
    let ground = RegionSeed {
        label: INSULATION,
        point: [0.0, -0.05],
    };
    let metal = RegionSeed {
        label: COPPER,
        point: [0.0, -DEPTH],
    };
    let (holes, interfaces, seeds) = match wire {
        Wire::Hole => (vec![Loop::Polyline(&circle)], vec![], vec![ground]),
        Wire::Copper => (
            vec![],
            vec![Interface::Closed(Loop::Polyline(&circle))],
            vec![ground, metal],
        ),
    };
    let spec = RegionOutline {
        outline: PlanarOutline {
            outer: Loop::Polyline(&outer),
            holes,
        },
        interfaces,
        seeds,
    };
    let options = PlanarOptions {
        maximum_edge_m: 0.15,
        minimum_angle_deg: 20.0,
        size_field: Some(&size),
        budget: BUDGET,
    };
    mesh_regions(&spec, &options, GRID, cx).expect("the section meshes")
}

/// Halve the mesh and put new vertices of the wire and the cut on their circles.
fn finer(mesh: &RegionMesh, cx: &Cx<'_>) -> RegionMesh {
    let onto = |c: CurveSegment, p: [f64; 2]| {
        let (radius, y) = match c.curve {
            PlanarCurve::Outer if c.segment < CHORDS => (CUT, 0.0),
            PlanarCurve::Outer => return None,
            _ => (RADIUS, -DEPTH),
        };
        let v = [p[0], p[1] - y];
        let scale = radius / fs_math::det::sqrt(v[0] * v[0] + v[1] * v[1]);
        Some([v[0] * scale, v[1] * scale + y])
    };
    mesh.refine(Some(&onto), BUDGET, cx)
        .expect("a finer section")
}

#[derive(Clone, Copy, PartialEq)]
enum Wall {
    Ends,
    Plane,
    Cut,
    Wire,
}

fn wall(layer: &ExtrudedLayer, face: &BoundaryFace) -> Option<Wall> {
    Some(match layer.face(face.vertices)? {
        LayerFace::Start | LayerFace::End => Wall::Ends,
        LayerFace::Side(CurveSegment {
            curve: PlanarCurve::Outer,
            segment,
        }) => {
            if segment < CHORDS {
                Wall::Cut
            } else {
                Wall::Plane
            }
        }
        LayerFace::Side(_) => Wall::Wire,
    })
}

#[derive(Clone, Copy)]
enum Far {
    Adiabatic,
    Isothermal,
    Dipole,
}

fn held_at(kelvin: f64) -> ThermalBc {
    ThermalBc::dirichlet(kelvin).expect("a temperature")
}

impl Far {
    fn condition(self) -> ThermalBc {
        match self {
            Self::Adiabatic => ThermalBc::adiabatic(),
            Self::Isothermal => held_at(PLANE_K),
            Self::Dipole => ThermalBc::robin(K / CUT, PLANE_K).expect("a coefficient"),
        }
    }
}

fn config() -> SolveConfig {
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

fn solid_of(layer: &ExtrudedLayer) -> ConductionMesh {
    ConductionMesh::new(layer.complex.clone(), layer.positions.clone())
        .expect("the layer passes the solver's mesh checks")
}

/// Resistance per metre from an isothermal wire to the plane [K m/W].
fn resistance(mesh: &RegionMesh, far: Far, thickness_m: f64) -> f64 {
    with_cx(|cx| {
        let layer = mesh.extrude(thickness_m, cx).expect("one layer");
        let solid = solid_of(&layer);
        // No remainder is declared, so a face without a tag would refuse here.
        let boundary = ThermalBoundaryBuilder::new(&solid)
            .region(
                "plane",
                |f| wall(&layer, f) == Some(Wall::Plane),
                held_at(PLANE_K),
            )
            .and_then(|b| {
                let hot = held_at(PLANE_K + RISE_K);
                b.region("wire", |f| wall(&layer, f) == Some(Wall::Wire), hot)
            })
            .and_then(|b| {
                b.region(
                    "cut",
                    |f| wall(&layer, f) == Some(Wall::Cut),
                    far.condition(),
                )
            })
            .and_then(|b| {
                b.region(
                    "ends",
                    |f| wall(&layer, f) == Some(Wall::Ends),
                    ThermalBc::adiabatic(),
                )
            })
            .and_then(ThermalBoundaryBuilder::finish)
            .expect("every face has its condition");
        let material = ConductivityModel::isotropic_declared(K).expect("a conductivity");
        let source = ScalarField::Uniform(0.0);
        let problem = ConductionProblem {
            mesh: &solid,
            boundary: &boundary,
            material: &material,
            element_materials: None,
            source: &source,
        };
        let answer = solve(cx, problem, config()).expect("the section solves");
        // The residual of a held vertex is the heat that enters through it.
        let system = assemble_operator(
            cx,
            &solid,
            &boundary,
            &material,
            &source,
            &answer.temperature,
        )
        .expect("the operator");
        let inflow = full_residual(&system, &answer.temperature);
        let held: BTreeSet<usize> = solid
            .boundary()
            .iter()
            .filter(|f| wall(&layer, f) == Some(Wall::Wire))
            .flat_map(|f| f.vertices.map(|v| v as usize))
            .collect();
        let heat_w: f64 = held.into_iter().map(|v| inflow[v]).sum();
        RISE_K * thickness_m / heat_w
    })
}

fn off(value: f64) -> f64 {
    value / KENNELLY - 1.0
}

#[test]
fn a_buried_conductor_has_kennellys_resistance_at_second_order() {
    let two_pi_k = 2.0 * core::f64::consts::PI * K;
    let ratio = DEPTH / RADIUS;
    let closed = fs_math::det::ln(ratio + fs_math::det::sqrt(ratio * ratio - 1.0)) / two_pi_k;
    assert!(off(closed).abs() < 1e-9);

    // Three meshes, each with half the edge length of the one before.
    let rungs = with_cx(|cx| {
        let coarse = section(Wire::Hole, cx);
        let middle = finer(&coarse, cx);
        let fine = finer(&middle, cx);
        [coarse, middle, fine]
    });
    let values = [0, 1, 2].map(|r| resistance(&rungs[r], Far::Dipole, 0.002));
    let shrink = (values[0] - values[1]) / (values[1] - values[2]);
    let order = fs_math::det::ln(shrink) / core::f64::consts::LN_2;
    // The limit of a second-order ladder, from its two finer meshes.
    let limit = values[2] + (values[2] - values[1]) / 3.0;
    for (rung, (mesh, value)) in rungs.iter().zip(values).enumerate() {
        println!(
            "{{\"suite\":\"fs-conduction/cross_section\",\"case\":\"kennelly\",\"rung\":{rung},\
             \"vertices\":{},\"triangles\":{},\"shortest_edge_m\":{},\
             \"resistance_k_m_per_w\":{value},\"relative_error\":{},\
             \"estimated_relative_error\":{}}}",
            mesh.mesh.vertices.len(),
            mesh.mesh.triangles.len(),
            mesh.shortest_edge_m(),
            off(value),
            value / limit - 1.0
        );
    }
    println!(
        "{{\"suite\":\"fs-conduction/cross_section\",\"case\":\"kennelly_limit\",\
         \"order\":{order},\"limit_relative_error\":{}}}",
        off(limit)
    );
    assert!(
        (order - 2.0).abs() < 0.25,
        "observed order {order} from {values:?}"
    );
    for (value, tolerance) in values.into_iter().zip([4e-2, 1e-2, 2.5e-3]) {
        assert!(
            off(value).abs() < tolerance,
            "{value} is off by {}",
            off(value)
        );
    }
    assert!(
        off(limit).abs() < 6e-4,
        "the limit {limit} is off by {}",
        off(limit)
    );

    // The other two cuts bracket the exact value, at the distance images give.
    let adiabatic = resistance(&rungs[2], Far::Adiabatic, 0.002);
    let isothermal = resistance(&rungs[2], Far::Isothermal, 0.002);
    assert!(isothermal < values[2] && values[2] < adiabatic);
    assert!(isothermal < KENNELLY && KENNELLY < adiabatic);
    let s = (DEPTH / CUT) * (DEPTH / CUT);
    let images = fs_math::det::ln((1.0 + s) / (1.0 - s)) / two_pi_k;
    let half_gap = (adiabatic - isothermal) / 2.0;
    assert!(
        (half_gap / images - 1.0).abs() < 0.02,
        "{half_gap} against {images}"
    );
}

#[test]
fn the_thickness_of_the_layer_does_not_matter() {
    let mesh = with_cx(|cx| finer(&section(Wire::Hole, cx), cx));
    let values = [0.0005, 0.001, 0.002, 0.004].map(|t| resistance(&mesh, Far::Dipole, t));
    let spread = values
        .iter()
        .map(|v| (v / values[0] - 1.0).abs())
        .fold(0.0_f64, f64::max);
    println!(
        "{{\"suite\":\"fs-conduction/cross_section\",\"case\":\"thickness\",\
         \"relative_spread\":{spread},\"relative_error\":{}}}",
        off(values[0])
    );
    assert!(spread < 3e-4, "{values:?}");
    assert!(
        spread < 0.1 * off(values[0]).abs(),
        "the layer adds to the mesh error"
    );
}

/// A copper conductor that makes its own heat, with what a solve of it needs.
struct Heated {
    layer: ExtrudedLayer,
    solid: ConductionMesh,
    materials: ElementMaterials,
    source: ScalarField,
}

impl Heated {
    fn new(mesh: &RegionMesh, thickness_m: f64, cx: &Cx<'_>) -> Self {
        let layer = mesh.extrude(thickness_m, cx).expect("one layer");
        let solid = solid_of(&layer);
        let model = |k| ConductivityModel::isotropic_declared(k).expect("a conductivity");
        let table =
            MaterialTable::new([(MaterialId(7), model(COPPER_K)), (MaterialId(9), model(K))])
                .expect("two materials");
        let of_region = BTreeMap::from([(COPPER, MaterialId(7)), (INSULATION, MaterialId(9))]);
        let materials = ElementMaterials::from_region_ids(table, &layer.region_of_tet, &of_region)
            .expect("every label has a material");
        let density = HEAT_W_PER_M / mesh.region_area_m2(COPPER);
        let source = PowerMap::regional_volumetric_source(
            &solid,
            &layer.region_of_tet,
            &BTreeMap::from([(COPPER, density), (INSULATION, 0.0)]),
        )
        .expect("a source in the copper");
        Self {
            layer,
            solid,
            materials,
            source,
        }
    }

    fn with<R>(&self, f: impl FnOnce(ConductionProblem<'_>) -> R) -> R {
        let layer = &self.layer;
        let boundary = ThermalBoundaryBuilder::new(&self.solid)
            .region(
                "plane",
                |f| wall(layer, f) == Some(Wall::Plane),
                held_at(PLANE_K),
            )
            .and_then(|b| {
                let far = Far::Dipole.condition();
                b.region("cut", |f| wall(layer, f) == Some(Wall::Cut), far)
            })
            .and_then(|b| {
                b.region(
                    "ends",
                    |f| wall(layer, f) == Some(Wall::Ends),
                    ThermalBc::adiabatic(),
                )
            })
            .and_then(ThermalBoundaryBuilder::finish)
            .expect("every face has its condition");
        let fallback = ConductivityModel::isotropic_declared(K).expect("a conductivity");
        f(ConductionProblem {
            mesh: &self.solid,
            boundary: &boundary,
            material: &fallback,
            element_materials: Some(&self.materials),
            source: &self.source,
        })
    }

    /// The mean temperature of the copper above the plane, per watt and metre.
    fn resistance(&self, temperature: &[f64]) -> f64 {
        let (mut sum, mut volume) = (0.0, 0.0);
        for e in self.layer.elements(COPPER) {
            let v = self.solid.element_volume(e);
            let corners = self.layer.complex.tets[e].map(|i| temperature[i as usize]);
            sum += v * corners.iter().sum::<f64>() / 4.0;
            volume += v;
        }
        (sum / volume - PLANE_K) / HEAT_W_PER_M
    }
}

#[test]
fn a_heated_copper_region_gives_the_same_resistance() {
    with_cx(|cx| {
        let mesh = finer(&section(Wire::Copper, cx), cx);
        let case = Heated::new(&mesh, 0.002, cx);
        let answer = case
            .with(|p| solve(cx, p, config()))
            .expect("two materials solve");
        let value = case.resistance(&answer.temperature);
        println!(
            "{{\"suite\":\"fs-conduction/cross_section\",\"case\":\"copper_region\",\
             \"tets\":{},\"resistance_k_m_per_w\":{value},\"relative_error\":{}}}",
            case.solid.element_count(),
            off(value)
        );
        assert!(off(value).abs() < 1e-2, "{value} is off by {}", off(value));
        // All the heat is made in the copper, and the copper is nearly isothermal.
        let made = answer.report.energy.source_w;
        assert!(
            (made / (HEAT_W_PER_M * 0.002) - 1.0).abs() < 1e-9,
            "{made} W"
        );
        let copper: Vec<f64> = case
            .layer
            .elements(COPPER)
            .into_iter()
            .flat_map(|e| case.layer.complex.tets[e])
            .map(|v| answer.temperature[v as usize])
            .collect();
        let hottest = copper.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let coldest = copper.iter().copied().fold(f64::INFINITY, f64::min);
        assert!(hottest - coldest < 1e-3 * value, "{coldest} to {hottest} K");
        assert!(answer.temperature.iter().all(|t| *t <= hottest));
    });
}

/// The error of each mesh as an interval, from the crate's own continuum bound.
#[cfg(feature = "thermal-verification")]
mod bound {
    use super::*;
    use fs_conduction::verification::FluxBudget;
    use fs_conduction::verification::region::{
        GoalResidualLimits, RegionMeanConfig, solve_with_region_mean_bound,
    };

    #[test]
    fn every_mesh_reports_an_interval_that_holds_the_limit() {
        with_cx(|cx| {
            // The polygons stay, so all three meshes approach one exact answer.
            let coarse = section(Wire::Copper, cx);
            let middle = coarse.refine(None, BUDGET, cx).expect("a finer mesh");
            let fine = middle.refine(None, BUDGET, cx).expect("a finer mesh");
            let cases = [coarse, middle, fine].map(|m| Heated::new(&m, 0.002, cx));
            let native = [1, 2].map(|r: usize| {
                let answer = cases[r]
                    .with(|p| solve(cx, p, config()))
                    .expect("the solve");
                cases[r].resistance(&answer.temperature)
            });
            let limit = native[1] + (native[1] - native[0]) / 3.0;
            let widths = [0, 1].map(|r: usize| {
                let case = &cases[r];
                let rows = case.solid.vertex_count();
                let settings = RegionMeanConfig {
                    dual: config().linear,
                    residual_limits: GoalResidualLimits {
                        max_rows: rows,
                        max_nonzeros: 64 * rows,
                    },
                    flux: FluxBudget::default(),
                };
                let copper = case.layer.elements(COPPER);
                let result = case
                    .with(|p| solve_with_region_mean_bound(cx, p, &[], &copper, config(), settings))
                    .expect("a bound on the copper's mean temperature");
                let interval = result.region.bound.enclosure;
                let low = (interval.lo - PLANE_K) / HEAT_W_PER_M;
                let high = (interval.hi - PLANE_K) / HEAT_W_PER_M;
                println!(
                    "{{\"suite\":\"fs-conduction/cross_section\",\"case\":\"bound\",\
                     \"rung\":{r},\"tets\":{},\"low\":{low},\"high\":{high},\"limit\":{limit}}}",
                    case.solid.element_count()
                );
                assert!(
                    low <= limit && limit <= high,
                    "[{low}, {high}] misses {limit}"
                );
                high - low
            });
            assert!(
                widths[1] < 0.6 * widths[0],
                "the interval shrinks: {widths:?}"
            );
        });
    }
}
