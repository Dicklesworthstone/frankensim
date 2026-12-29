//! Region labels, curved refinement and the one-layer extrusion of
//! `fs_mesh::planar`. Every geometry is declared here with its exact areas.
use fs_exec::{CancelGate, Cx};
use fs_mesh::planar::*;
use std::collections::{BTreeMap, BTreeSet};

const GRID: f64 = 1.0 / 1_099_511_627_776.0; // 2^-40 m
const COPPER: u32 = 1;
const INSULATION: u32 = 2;
const FILLER: u32 = 3;
const BOARD: u32 = 4;
const SQUARE: [[f64; 2]; 4] = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];
const SLOT: [[f64; 2]; 4] = [[0.6, 0.6], [0.8, 0.6], [0.8, 0.8], [0.6, 0.8]];
const BUDGET: PlanarBudget = PlanarBudget {
    max_vertices: 20_000,
    max_triangles: 40_000,
    max_refinement_steps: 20_000,
};

fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new_clock_free();
    let pool = fs_alloc::ArenaPool::new(fs_alloc::ArenaConfig::default());
    pool.scope(|arena| {
        f(&Cx::new(
            &gate,
            arena,
            fs_exec::StreamKey {
                seed: 55,
                kernel_id: 56,
                tile: 0,
                iteration: 0,
            },
            fs_exec::Budget::INFINITE,
            fs_exec::ExecMode::Deterministic,
        ))
    })
}

fn options(maximum_edge_m: f64) -> PlanarOptions<'static> {
    PlanarOptions {
        maximum_edge_m,
        minimum_angle_deg: 20.0,
        size_field: None,
        budget: BUDGET,
    }
}

fn circle(radius: f64, chords: usize) -> Vec<[f64; 2]> {
    (0..chords)
        .map(|i| {
            let angle = 2.0 * core::f64::consts::PI * i as f64 / chords as f64;
            [
                radius * fs_math::det::cos(angle),
                radius * fs_math::det::sin(angle),
            ]
        })
        .collect()
}

fn shoelace(points: &[[f64; 2]]) -> f64 {
    let n = points.len();
    let twice: f64 = (0..n)
        .map(|i| {
            let (p, q) = (points[i], points[(i + 1) % n]);
            p[0] * q[1] - p[1] * q[0]
        })
        .sum();
    twice.abs() / 2.0
}

fn close(value: f64, expected: f64, relative: f64) {
    assert!(
        (value - expected).abs() <= relative * expected.abs(),
        "{value} is not {expected} within {relative}"
    );
}

/// A bare conductor of radius 0.2 in insulation of radius 0.35, in a square of
/// filler with a square hole.
fn wire(maximum_edge_m: f64, cx: &Cx<'_>) -> RegionMesh {
    let (metal, cover) = (circle(0.2, 16), circle(0.35, 24));
    let spec = RegionOutline {
        outline: PlanarOutline {
            outer: Loop::Polyline(&SQUARE),
            holes: vec![Loop::Polyline(&SLOT)],
        },
        interfaces: vec![
            Interface::Closed(Loop::Polyline(&metal)),
            Interface::Closed(Loop::Polyline(&cover)),
        ],
        seeds: vec![
            RegionSeed {
                label: FILLER,
                point: [-0.9, 0.0],
            },
            RegionSeed {
                label: COPPER,
                point: [0.0, 0.0],
            },
            RegionSeed {
                label: INSULATION,
                point: [0.28, 0.0],
            },
        ],
    };
    mesh_regions(&spec, &options(maximum_edge_m), GRID, cx).expect("three regions mesh")
}

/// The label changes across every interface and nowhere else, and a boundary
/// edge has material on one side only.
fn audit_labels(mesh: &RegionMesh) {
    let mut sides = BTreeMap::<(usize, usize), Vec<u32>>::new();
    for (t, &label) in mesh.mesh.triangles.iter().zip(&mesh.region_of_triangle) {
        for i in 0..3 {
            let (a, b) = (t[i], t[(i + 1) % 3]);
            sides.entry((a.min(b), a.max(b))).or_default().push(label);
        }
    }
    let curves = mesh.curve_edges().expect("the receipt is consistent");
    assert!(
        curves.keys().all(|e| sides.contains_key(e)),
        "a curve edge is in no triangle"
    );
    for (e, labels) in &sides {
        match curves.get(e).map(|c| c.curve) {
            Some(PlanarCurve::Interface(_)) => {
                assert_eq!(labels.len(), 2);
                assert_ne!(labels[0], labels[1], "one material on both sides of {e:?}");
            }
            Some(_) => assert_eq!(labels.len(), 1),
            None => {
                assert_eq!(labels.len(), 2);
                assert_eq!(labels[0], labels[1], "the label changes away from a curve");
            }
        }
    }
}

#[test]
fn nested_curves_give_each_region_its_label_and_area() {
    with_cx(|cx| {
        let mesh = wire(0.3, cx);
        audit_labels(&mesh);
        let (metal, cover) = (shoelace(&circle(0.2, 16)), shoelace(&circle(0.35, 24)));
        close(mesh.region_area_m2(COPPER), metal, 1e-10);
        close(mesh.region_area_m2(INSULATION), cover - metal, 1e-10);
        close(mesh.region_area_m2(FILLER), 4.0 - 0.04 - cover, 1e-10);
        assert!(mesh.region_area_m2(BOARD) <= 0.0);
        assert!(mesh.maximum_rounding_m <= GRID / 2.0);
        assert!(mesh.shortest_edge_m() > 0.0);
        println!(
            "{{\"suite\":\"fs-mesh/planar_regions\",\"case\":\"nested\",\"vertices\":{},\"triangles\":{},\"minimum_angle_deg\":{}}}",
            mesh.mesh.vertices.len(),
            mesh.mesh.triangles.len(),
            mesh.mesh.receipt.minimum_angle_deg
        );
    });
}

#[test]
fn layers_run_from_side_to_side_and_may_end_on_one_another() {
    // Board, filler, board, and a stud that ends on the upper board's face.
    let outer = [
        [0.0, 0.0],
        [4.0, 0.0],
        [4.0, 1.0],
        [4.0, 2.0],
        [4.0, 3.0],
        [2.5, 3.0],
        [2.0, 3.0],
        [0.0, 3.0],
        [0.0, 2.0],
        [0.0, 1.0],
    ];
    let lower = [[0.0, 1.0], [4.0, 1.0]];
    let upper = [[0.0, 2.0], [2.0, 2.0], [2.5, 2.0], [4.0, 2.0]];
    let (left, right) = ([[2.0, 2.0], [2.0, 3.0]], [[2.5, 3.0], [2.5, 2.0]]);
    with_cx(|cx| {
        let spec = RegionOutline {
            outline: PlanarOutline {
                outer: Loop::Polyline(&outer),
                holes: vec![],
            },
            interfaces: [&lower[..], &upper[..], &left[..], &right[..]]
                .map(Interface::Open)
                .into(),
            seeds: vec![
                RegionSeed {
                    label: BOARD,
                    point: [1.0, 0.5],
                },
                RegionSeed {
                    label: FILLER,
                    point: [1.0, 1.5],
                },
                RegionSeed {
                    label: BOARD,
                    point: [1.0, 2.5],
                },
                RegionSeed {
                    label: COPPER,
                    point: [2.25, 2.5],
                },
                RegionSeed {
                    label: INSULATION,
                    point: [3.0, 2.5],
                },
            ],
        };
        let mesh = mesh_regions(&spec, &options(0.7), GRID, cx).expect("layers mesh");
        audit_labels(&mesh);
        for (label, expected) in [
            (BOARD, 6.0),
            (FILLER, 4.0),
            (COPPER, 0.5),
            (INSULATION, 1.5),
        ] {
            close(mesh.region_area_m2(label), expected, 1e-12);
        }
        // The upper board's face keeps its three segments apart.
        let segments: BTreeSet<_> = mesh
            .curve_edges()
            .expect("the receipt is consistent")
            .into_values()
            .filter(|c| c.curve == PlanarCurve::Interface(1))
            .map(|c| c.segment)
            .collect();
        assert_eq!(segments.into_iter().collect::<Vec<_>>(), [0, 1, 2]);
    });
}

#[test]
fn a_domain_of_one_region_is_the_plain_outline_mesh() {
    with_cx(|cx| {
        let outline = || PlanarOutline {
            outer: Loop::Polyline(&SQUARE),
            holes: vec![Loop::Polyline(&[
                [0.0, 0.0],
                [0.5, 0.0],
                [0.5, 0.5],
                [0.0, 0.5],
            ])],
        };
        let spec = RegionOutline {
            outline: outline(),
            interfaces: vec![],
            seeds: vec![RegionSeed {
                label: FILLER,
                point: [-0.5, -0.5],
            }],
        };
        let regions = mesh_regions(&spec, &options(0.3), GRID, cx).expect("one region meshes");
        let plain = mesh_outline(&outline(), &options(0.3), cx).expect("the outline meshes");
        assert_eq!(regions.mesh.vertices, plain.vertices);
        assert_eq!(regions.mesh.triangles, plain.triangles);
        assert!(regions.region_of_triangle.iter().all(|&l| l == FILLER));
    });
}

fn closed(points: &[[f64; 2]]) -> Interface<'_> {
    Interface::Closed(Loop::Polyline(points))
}

fn refusal(interfaces: Vec<Interface<'_>>, points: &[[f64; 2]]) -> PlanarError {
    with_cx(|cx| {
        let spec = RegionOutline {
            outline: PlanarOutline {
                outer: Loop::Polyline(&SQUARE),
                holes: vec![Loop::Polyline(&SLOT)],
            },
            interfaces,
            seeds: points
                .iter()
                .map(|&point| RegionSeed {
                    label: FILLER,
                    point,
                })
                .collect(),
        };
        mesh_regions(&spec, &options(0.5), GRID, cx).expect_err("this geometry is refused")
    })
}

#[test]
fn curves_that_cross_or_end_in_the_open_are_refused() {
    let first = PlanarCurve::Interface(0);
    let second = PlanarCurve::Interface(1);
    let meet = |first, second| PlanarError::CurvesMeet { first, second };
    let inner = [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]];
    let shifted = [[0.0, 0.0], [0.4, 0.0], [0.4, 0.9], [0.0, 0.9]];
    assert_eq!(
        refusal(vec![closed(&inner), closed(&shifted)], &[]),
        meet(first, second)
    );
    // An end in the middle of another curve's segment is not a shared vertex.
    let landing = [[0.0, 0.5], [-1.0, 1.0]];
    assert_eq!(
        refusal(vec![closed(&inner), Interface::Open(&landing)], &[]),
        meet(first, second)
    );
    // The same segment twice, and one lying along the outline.
    assert_eq!(
        refusal(vec![closed(&inner), closed(&inner)], &[]),
        meet(first, second)
    );
    let along = [[-1.0, -1.0], [0.0, -1.0], [0.0, 0.0]];
    assert_eq!(
        refusal(vec![Interface::Open(&along)], &[]),
        meet(PlanarCurve::Outer, first)
    );
    let through = [[0.6, 0.6], [0.0, 0.0], [0.7, 0.7]];
    assert_eq!(
        refusal(vec![Interface::Open(&through)], &[]),
        meet(PlanarCurve::Hole(0), first)
    );
    let loose = [[-1.0, -1.0], [0.0, 0.0]];
    assert_eq!(
        refusal(vec![Interface::Open(&loose)], &[]),
        PlanarError::InvalidInput(
            "an open interface must end on the outline or on another interface"
        )
    );
    let in_hole = [[0.65, 0.65], [0.75, 0.65], [0.7, 0.75]];
    let outside = [[1.2, 0.0], [1.5, 0.0], [1.5, 0.3]];
    for ring in [&in_hole, &outside] {
        assert_eq!(
            refusal(vec![closed(ring)], &[]),
            PlanarError::InterfaceOutside { interface: 0 }
        );
    }
}

#[test]
fn a_label_is_never_guessed() {
    let inner = [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]];
    let refused = |points: &[[f64; 2]]| refusal(vec![closed(&inner)], points);
    let (inside, around) = ([0.0, 0.1], [-0.9, 0.0]);
    assert!(matches!(
        refused(&[inside]),
        PlanarError::RegionWithoutSeed { .. }
    ));
    assert_eq!(
        refused(&[inside, around, [0.2, 0.2]]),
        PlanarError::SeedsShareRegion {
            first: 0,
            second: 2
        }
    );
    assert_eq!(
        refused(&[around, [0.5, 0.1]]),
        PlanarError::SeedOnCurve { seed: 1 }
    );
    assert_eq!(
        refused(&[inside, [0.7, 0.7]]),
        PlanarError::SeedOutside { seed: 1 }
    );
    assert_eq!(
        refused(&[inside, [5.0, 0.0]]),
        PlanarError::SeedOutside { seed: 1 }
    );
    assert!(matches!(
        refused(&[[f64::NAN, 0.0]]),
        PlanarError::InvalidInput(_)
    ));
}

#[test]
fn the_coordinate_grid_is_a_power_of_two_below_the_edge() {
    with_cx(|cx| {
        for grid in [1e-9, 0.0, -0.5, 0.5, 1.0, f64::NAN, f64::INFINITY] {
            let spec = RegionOutline {
                outline: PlanarOutline {
                    outer: Loop::Polyline(&SQUARE),
                    holes: vec![],
                },
                interfaces: vec![],
                seeds: vec![RegionSeed {
                    label: FILLER,
                    point: [0.0, 0.1],
                }],
            };
            assert!(matches!(
                mesh_regions(&spec, &options(0.5), grid, cx),
                Err(PlanarError::InvalidInput(
                    "coordinate grid must be a power of two below the maximum edge"
                ))
            ));
        }
    });
}

/// Move a point of either circle's polygon out to the circle.
fn onto_circle(c: CurveSegment, p: [f64; 2]) -> Option<[f64; 2]> {
    let radius = match c.curve {
        PlanarCurve::Interface(0) => 0.2,
        PlanarCurve::Interface(1) => 0.35,
        _ => return None,
    };
    let scale = radius / fs_math::det::sqrt(p[0] * p[0] + p[1] * p[1]);
    Some([p[0] * scale, p[1] * scale])
}

#[test]
fn refinement_onto_the_curves_reaches_their_areas_at_second_order() {
    let exact = core::f64::consts::PI * 0.04;
    with_cx(|cx| {
        let mut rungs = vec![wire(0.5, cx)];
        for _ in 0..3 {
            let coarse = rungs.last().expect("there is a coarse mesh");
            let fine = coarse
                .refine(Some(&onto_circle), BUDGET, cx)
                .expect("a finer mesh");
            audit_labels(&fine);
            rungs.push(fine);
        }
        let errors: Vec<f64> = rungs
            .iter()
            .map(|m| exact - m.region_area_m2(COPPER))
            .collect();
        for pair in errors.windows(2) {
            let order = fs_math::det::ln(pair[0] / pair[1]) / core::f64::consts::LN_2;
            assert!(
                (order - 2.0).abs() < 0.02,
                "area order {order} from {errors:?}"
            );
        }
        for (rung, (mesh, error)) in rungs.iter().zip(&errors).enumerate() {
            // The whole domain keeps its area: what a circle gains its cover loses.
            let total: f64 = [COPPER, INSULATION, FILLER]
                .iter()
                .map(|&l| mesh.region_area_m2(l))
                .sum();
            close(total, 3.96, 1e-10);
            println!(
                "{{\"suite\":\"fs-mesh/planar_regions\",\"case\":\"curved_ladder\",\"rung\":{rung},\"triangles\":{},\"copper_area_error_m2\":{error}}}",
                mesh.mesh.triangles.len()
            );
        }
        // Without the curves the polygons stay.
        let straight = rungs[0]
            .refine(None, BUDGET, cx)
            .expect("a finer polygon mesh");
        audit_labels(&straight);
        close(
            straight.region_area_m2(COPPER),
            rungs[0].region_area_m2(COPPER),
            1e-10,
        );
        // A curve that is somewhere else turns triangles over.
        let far = |c: CurveSegment, _: [f64; 2]| {
            (c.curve == PlanarCurve::Interface(0)).then_some([-0.9, 0.9])
        };
        assert!(matches!(
            rungs[0].refine(Some(&far), BUDGET, cx),
            Err(PlanarError::Precision(_))
        ));
        let small = PlanarBudget {
            max_triangles: 10,
            ..BUDGET
        };
        assert!(matches!(
            rungs[0].refine(None, small, cx),
            Err(PlanarError::Budget { .. })
        ));
    });
}

#[test]
fn refinement_moves_the_meshers_own_vertices_onto_the_curve() {
    with_cx(|cx| {
        // The farthest vertex of the wire's surface from its circle.
        let off = |mesh: &RegionMesh| {
            let curves = mesh.curve_edges().expect("the receipt is consistent");
            curves
                .iter()
                .filter(|(_, on)| on.curve == PlanarCurve::Interface(0))
                .flat_map(|(&(a, b), _)| [a, b])
                .map(|v| {
                    let [x, y] = mesh.mesh.vertices[v];
                    (fs_math::det::sqrt(x * x + y * y) - 0.2).abs()
                })
                .fold(0.0, f64::max)
        };
        // Shorter edges than the sixteen sides (0.078): the mesher splits them, on
        // the straight side, up to 0.2 (1 - cos(pi / 16)) = 0.0038 off the circle.
        let coarse = wire(0.07, cx);
        assert!(off(&coarse) > 1e-3, "{}", off(&coarse));
        let fine = coarse
            .refine(Some(&onto_circle), BUDGET, cx)
            .expect("a finer mesh");
        audit_labels(&fine);
        assert!(off(&fine) < 1e-12, "{}", off(&fine));
        // Without the curves they stay where the mesher put them.
        let straight = coarse.refine(None, BUDGET, cx).expect("a finer mesh");
        assert!(off(&straight) >= off(&coarse));
        let nowhere = |c: CurveSegment, _: [f64; 2]| {
            (c.curve == PlanarCurve::Interface(0)).then_some([f64::NAN; 2])
        };
        assert!(matches!(
            coarse.refine(Some(&nowhere), BUDGET, cx),
            Err(PlanarError::Precision(_))
        ));
    });
}

fn volume(positions: &[[f64; 3]], t: [u32; 4]) -> f64 {
    let p = t.map(|i| positions[i as usize]);
    let e = [1, 2, 3].map(|k| [0, 1, 2].map(|c| p[k][c] - p[0][c]));
    (e[0][0] * (e[1][1] * e[2][2] - e[1][2] * e[2][1])
        - e[0][1] * (e[1][0] * e[2][2] - e[1][2] * e[2][0])
        + e[0][2] * (e[1][0] * e[2][1] - e[1][1] * e[2][0]))
        / 6.0
}

/// The faces used by one tetrahedron only, or the first face that is used once
/// although it does not lie on the outside of the layer.
fn outside(layer: &ExtrudedLayer, tets: &[[u32; 4]]) -> Result<Vec<[u32; 3]>, [u32; 3]> {
    let mut uses = BTreeMap::<[u32; 3], usize>::new();
    for t in tets {
        for skip in 0..4 {
            let mut face = [t[(skip + 1) % 4], t[(skip + 2) % 4], t[(skip + 3) % 4]];
            face.sort_unstable();
            *uses.entry(face).or_default() += 1;
        }
    }
    let mut out = Vec::new();
    for (face, count) in uses {
        let boundary = match layer.face(face) {
            Some(LayerFace::Start | LayerFace::End) => true,
            Some(LayerFace::Side(c)) => !matches!(c.curve, PlanarCurve::Interface(_)),
            None => false,
        };
        let expected = if boundary { 1 } else { 2 };
        if count != expected {
            return Err(face);
        }
        if boundary {
            out.push(face);
        }
    }
    Ok(out)
}

#[test]
fn one_layer_is_conforming_and_every_outer_face_is_tagged() {
    with_cx(|cx| {
        let mesh = wire(0.3, cx);
        let layer = mesh.extrude(0.05, cx).expect("a layer");
        let (n, triangles) = (mesh.mesh.vertices.len(), mesh.mesh.triangles.len());
        assert_eq!(layer.positions.len(), 2 * n);
        assert_eq!(layer.complex.tets.len(), 3 * triangles);
        assert!(
            layer
                .complex
                .tets
                .iter()
                .all(|&t| volume(&layer.positions, t) > 0.0)
        );
        for label in [COPPER, INSULATION, FILLER] {
            let sum: f64 = layer
                .elements(label)
                .into_iter()
                .map(|e| volume(&layer.positions, layer.complex.tets[e]))
                .sum();
            close(sum, 0.05 * mesh.region_area_m2(label), 1e-10);
        }
        let faces = outside(&layer, &layer.complex.tets).expect("the layer is conforming");
        let walls: usize = mesh.mesh.receipt.boundary_loops.iter().map(Vec::len).sum();
        assert_eq!(faces.len(), 2 * triangles + 2 * walls);
        // Every wall of the square and of the hole is there under its own number.
        let tags: BTreeSet<_> = faces
            .iter()
            .filter_map(|&f| match layer.face(f) {
                Some(LayerFace::Side(c)) => Some((c.curve, c.segment)),
                _ => None,
            })
            .collect();
        let expected: BTreeSet<_> = [PlanarCurve::Outer, PlanarCurve::Hole(0)]
            .into_iter()
            .flat_map(|c| (0..4).map(move |s| (c, s)))
            .collect();
        assert_eq!(tags, expected);
        // Splitting each prism by its own first corner leaves faces that differ.
        let top = u32::try_from(n).expect("a small mesh");
        let careless: Vec<[u32; 4]> = mesh
            .mesh
            .triangles
            .iter()
            .flat_map(|t| {
                let [a, b, c] = t.map(|i| u32::try_from(i).expect("a small mesh"));
                [
                    [a, b, c, c + top],
                    [a, b, c + top, b + top],
                    [a, b + top, c + top, a + top],
                ]
            })
            .collect();
        assert!(
            outside(&layer, &careless).is_err(),
            "the audit sees a face split two ways"
        );
        for thickness in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(matches!(
                mesh.extrude(thickness, cx),
                Err(PlanarError::InvalidInput(_))
            ));
        }
        println!(
            "{{\"suite\":\"fs-mesh/planar_regions\",\"case\":\"layer\",\"tets\":{},\"outer_faces\":{}}}",
            layer.complex.tets.len(),
            faces.len()
        );
    });
}

#[test]
fn cancellation_leaves_no_mesh() {
    let gate = CancelGate::new_clock_free();
    gate.request();
    fs_alloc::ArenaPool::new(fs_alloc::ArenaConfig::default()).scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            fs_exec::StreamKey {
                seed: 55,
                kernel_id: 56,
                tile: 0,
                iteration: 0,
            },
            fs_exec::Budget::INFINITE,
            fs_exec::ExecMode::Deterministic,
        );
        let mesh = with_cx(|free| wire(0.5, free));
        assert!(matches!(
            mesh.extrude(0.1, &cx),
            Err(PlanarError::Cancelled)
        ));
        assert!(matches!(
            mesh.refine(None, BUDGET, &cx),
            Err(PlanarError::Cancelled)
        ));
    });
}
