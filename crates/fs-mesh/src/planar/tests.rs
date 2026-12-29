use super::*;

/// The mesher's former steps, which list every edge again after each change.
mod by_rebuilding {
    use super::super::triangulation::{ccw, contains, edges};
    use super::*;
    use fs_ivl::incircle;

    pub fn insert(
        p: &[[f64; 2]],
        tris: &mut Vec<[usize; 3]>,
        id: usize,
        _protected: &BTreeSet<(usize, usize)>,
        cx: &Cx<'_>,
    ) -> Result<(), PlanarError> {
        checkpoint(cx)?;
        let t = tris
            .iter()
            .position(|&t| contains(p, t, p[id]))
            .ok_or(PlanarError::Precision(
                "refinement point is outside material",
            ))?;
        let original = tris[t];
        let on = (0..3)
            .find(|&i| orient2d(p[original[i]], p[original[(i + 1) % 3]], p[id]) == Sign::Zero);
        if let Some(i) = on {
            let (a, b) = (original[i], original[(i + 1) % 3]);
            let incident = edges(tris)[&edge(a, b)].clone();
            let indices: BTreeSet<_> = incident.iter().map(|&(t, _)| t).collect();
            let mut replacement = Vec::new();
            for (_, c) in incident {
                replacement.push(ccw(p, [a, id, c])?);
                replacement.push(ccw(p, [id, b, c])?);
            }
            *tris = tris
                .iter()
                .enumerate()
                .filter(|(i, _)| !indices.contains(i))
                .map(|(_, t)| *t)
                .collect();
            tris.extend(replacement);
        } else {
            tris[t] = ccw(p, [original[0], original[1], id])?;
            tris.push(ccw(p, [original[1], original[2], id])?);
            tris.push(ccw(p, [original[2], original[0], id])?);
        }
        Ok(())
    }

    pub fn legalize(
        p: &[[f64; 2]],
        tris: &mut [[usize; 3]],
        protected: &BTreeSet<(usize, usize)>,
        cx: &Cx<'_>,
    ) -> Result<(), PlanarError> {
        let limit = tris
            .len()
            .saturating_mul(tris.len())
            .saturating_mul(8)
            .max(1);
        for _ in 0..limit {
            checkpoint(cx)?;
            let mut flipped = false;
            for ((a, b), incident) in edges(tris) {
                if incident.len() != 2 || protected.contains(&edge(a, b)) {
                    continue;
                }
                let (i, c) = incident[0];
                let (j, d) = incident[1];
                if !opposite(orient2d(p[c], p[d], p[a]), orient2d(p[c], p[d], p[b])) {
                    continue;
                }
                let t = ccw(p, [a, b, c])?;
                if incircle(p[t[0]], p[t[1]], p[t[2]], p[d]) == Sign::Positive {
                    tris[i] = ccw(p, [c, d, a])?;
                    tris[j] = ccw(p, [d, c, b])?;
                    flipped = true;
                    break;
                }
            }
            // Exact cocircular Zero is never flipped, preventing tie cycles.
            if !flipped {
                return Ok(());
            }
        }
        Err(PlanarError::Topology(
            "Delaunay legalization exceeded its finite flip bound",
        ))
    }
}

fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = fs_exec::CancelGate::new_clock_free();
    let pool = fs_alloc::ArenaPool::new(fs_alloc::ArenaConfig::default());
    pool.scope(|arena| {
        f(&Cx::new(
            &gate,
            arena,
            fs_exec::StreamKey {
                seed: 55,
                kernel_id: 55,
                tile: 0,
                iteration: 0,
            },
            fs_exec::Budget::INFINITE,
            fs_exec::ExecMode::Deterministic,
        ))
    })
}
fn options() -> PlanarOptions<'static> {
    PlanarOptions {
        maximum_edge_m: 2.0,
        minimum_angle_deg: 20.0,
        size_field: None,
        budget: PlanarBudget {
            max_vertices: 10000,
            max_triangles: 20000,
            max_refinement_steps: 10000,
        },
    }
}
const SQUARE: [[f64; 2]; 4] = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];

#[test]
fn g0_invalid_size_field_refuses_before_global_clamp() {
    with_cx(|cx| {
        let outline = PlanarOutline {
            outer: Loop::Polyline(&SQUARE),
            holes: vec![],
        };
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, -1.0] {
            let field = |_: [f64; 2]| value;
            let opts = PlanarOptions {
                size_field: Some(&field),
                ..options()
            };
            assert!(matches!(
                mesh_outline(&outline, &opts, cx),
                Err(PlanarError::InvalidInput(
                    "size field must be positive finite"
                ))
            ));
        }
        // Finite values above the global ceiling still use that ceiling.
        let field = |_: [f64; 2]| 10.0;
        let opts = PlanarOptions {
            size_field: Some(&field),
            ..options()
        };
        let capped = mesh_outline(&outline, &opts, cx).unwrap();
        let baseline = mesh_outline(&outline, &options(), cx).unwrap();
        assert_eq!(capped.vertices, baseline.vertices);
        assert_eq!(capped.triangles, baseline.triangles);
    });
}

#[test]
fn g4_cancelled_outline_refuses_before_work() {
    let gate = fs_exec::CancelGate::new_clock_free();
    gate.request();
    let pool = fs_alloc::ArenaPool::new(fs_alloc::ArenaConfig::default());
    pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            fs_exec::StreamKey {
                seed: 55,
                kernel_id: 55,
                tile: 0,
                iteration: 0,
            },
            fs_exec::Budget::INFINITE,
            fs_exec::ExecMode::Deterministic,
        );
        assert!(matches!(
            mesh_outline(
                &PlanarOutline {
                    outer: Loop::Polyline(&SQUARE),
                    holes: vec![]
                },
                &options(),
                &cx
            ),
            Err(PlanarError::Cancelled)
        ));
    });
}

#[test]
fn g0_uniform_h_refinement_and_caps() {
    with_cx(|cx| {
        let original = mesh_outline(
            &PlanarOutline {
                outer: Loop::Polyline(&SQUARE),
                holes: vec![],
            },
            &options(),
            cx,
        )
        .unwrap();
        let budget = PlanarBudget {
            max_vertices: 9,
            max_triangles: 8,
            max_refinement_steps: 5,
        };
        let fine = original.refine_uniform(budget, cx).unwrap();
        assert_eq!(fine.vertices.len(), 9);
        assert_eq!(fine.triangles.len(), 8);
        assert_eq!(fine.receipt.boundary_loops[0].len(), 8);
        assert!((fine.receipt.mesh_area_m2 - 1.0).abs() < 1e-14);
        assert!(matches!(
            original.refine_uniform(
                PlanarBudget {
                    max_vertices: 8,
                    ..budget
                },
                cx
            ),
            Err(PlanarError::Budget {
                what: "vertices",
                ..
            })
        ));
        assert!(matches!(
            original.refine_uniform(
                PlanarBudget {
                    max_triangles: 7,
                    ..budget
                },
                cx
            ),
            Err(PlanarError::Budget {
                what: "triangles",
                ..
            })
        ));
        assert!(matches!(
            original.refine_uniform(
                PlanarBudget {
                    max_refinement_steps: 4,
                    ..budget
                },
                cx
            ),
            Err(PlanarError::Budget {
                what: "refinement steps",
                ..
            })
        ));
    });
}

#[test]
fn g0_exact_predicates_on_collinear_and_cocircular_input() {
    with_cx(|cx| {
        for ring in [
            SQUARE.to_vec(),
            vec![[0.0, 0.0], [0.5, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
        ] {
            let outline = PlanarOutline {
                outer: Loop::Polyline(&ring),
                holes: vec![],
            };
            let a = mesh_outline(&outline, &options(), cx).unwrap();
            let b = mesh_outline(&outline, &options(), cx).unwrap();
            assert_eq!(a.vertices, b.vertices);
            assert_eq!(a.triangles, b.triangles);
            assert_eq!(a.vertices.len(), ring.len());
            assert!((a.receipt.mesh_area_m2 - 1.0).abs() < 1e-14);
        }
    });
}
#[test]
fn g0_hole_seed_outside_refuses() {
    with_cx(|cx| {
        let hole = [[2.0, 2.0], [3.0, 2.0], [2.0, 3.0]];
        assert!(matches!(
            mesh_outline(
                &PlanarOutline {
                    outer: Loop::Polyline(&SQUARE),
                    holes: vec![Loop::Polyline(&hole)]
                },
                &options(),
                cx
            ),
            Err(PlanarError::HoleOutside { .. })
        ));
    });
}
#[test]
fn g0_overlapping_holes_refuse() {
    with_cx(|cx| {
        let a = [[0.1, 0.1], [0.6, 0.1], [0.6, 0.6], [0.1, 0.6]];
        let b = [[0.4, 0.4], [0.9, 0.4], [0.9, 0.9], [0.4, 0.9]];
        assert!(matches!(
            mesh_outline(
                &PlanarOutline {
                    outer: Loop::Polyline(&SQUARE),
                    holes: vec![Loop::Polyline(&a), Loop::Polyline(&b)]
                },
                &options(),
                cx
            ),
            Err(PlanarError::OverlappingHoles { .. })
        ));
    });
}
#[test]
fn g0_self_intersecting_outline_refuses() {
    with_cx(|cx| {
        let bow = [[0.0, 0.0], [1.0, 1.0], [1.0, 0.0], [0.0, 1.0]];
        assert!(matches!(
            mesh_outline(
                &PlanarOutline {
                    outer: Loop::Polyline(&bow),
                    holes: vec![]
                },
                &options(),
                cx
            ),
            Err(PlanarError::SelfIntersection { .. })
        ));
        let invalid = [[0.0, 0.0], [1.0, f64::NAN], [0.0, 1.0]];
        assert!(
            mesh_outline(
                &PlanarOutline {
                    outer: Loop::Polyline(&invalid),
                    holes: vec![]
                },
                &options(),
                cx
            )
            .is_err()
        );
    });
}
#[test]
fn g0_budget_cap_and_cap_plus_one() {
    with_cx(|cx| {
        let outline = PlanarOutline {
            outer: Loop::Polyline(&SQUARE),
            holes: vec![],
        };
        let mut opts = options();
        opts.budget = PlanarBudget {
            max_vertices: 4,
            max_triangles: 2,
            max_refinement_steps: 0,
        };
        assert!(mesh_outline(&outline, &opts, cx).is_ok());
        opts.budget.max_vertices = 3;
        assert!(matches!(
            mesh_outline(&outline, &opts, cx),
            Err(PlanarError::Budget { .. })
        ));
        opts.budget.max_vertices = 4;
        opts.budget.max_triangles = 1;
        assert!(matches!(
            mesh_outline(&outline, &opts, cx),
            Err(PlanarError::Budget {
                what: "triangles",
                ..
            })
        ));
        opts = options();
        opts.maximum_edge_m = 0.25;
        opts.budget.max_refinement_steps = 0;
        assert!(matches!(
            mesh_outline(&outline, &opts, cx),
            Err(PlanarError::Budget {
                what: "refinement steps",
                ..
            })
        ));
    });
}
#[test]
fn g3_input_rotation_and_translation_invariance() {
    with_cx(|cx| {
        let transformed: Vec<_> = SQUARE.iter().map(|p| [4.0 - p[1], p[0] - 2.0]).collect();
        let a = mesh_outline(
            &PlanarOutline {
                outer: Loop::Polyline(&SQUARE),
                holes: vec![],
            },
            &options(),
            cx,
        )
        .unwrap();
        let b = mesh_outline(
            &PlanarOutline {
                outer: Loop::Polyline(&transformed),
                holes: vec![],
            },
            &options(),
            cx,
        )
        .unwrap();
        assert_eq!(a.triangles.len(), b.triangles.len());
        assert!((a.receipt.mesh_area_m2 - b.receipt.mesh_area_m2).abs() < 1e-12);
        assert!((a.receipt.minimum_angle_deg - b.receipt.minimum_angle_deg).abs() < 1e-12);
    });
}

#[test]
fn local_updates_give_the_triangles_a_full_rebuild_gives() {
    let outer = [
        [0.0, 0.0],
        [4.0, 0.0],
        [4.0, 1.5],
        [2.0, 2.0],
        [2.0, 4.0],
        [0.0, 4.0],
    ];
    let hole = [[0.5, 0.5], [1.0, 0.5], [1.25, 1.0], [0.5, 1.25]];
    let rings = vec![outer.to_vec(), hole.to_vec()];
    let mut vertices: Vec<[f64; 2]> = rings.concat();
    let mut segments = Vec::new();
    for (loop_id, (first, n)) in [(0, 6), (6, 4)].into_iter().enumerate() {
        for i in 0..n {
            segments.push(Segment {
                a: first + i,
                b: first + (i + 1) % n,
                source: segments.len(),
                loop_id,
            });
        }
    }
    let middle = |a: [f64; 2], b: [f64; 2]| [f64::midpoint(a[0], b[0]), f64::midpoint(a[1], b[1])];
    with_cx(|cx| {
        let mut plain = triangulation::initial(&vertices, &segments, &rings, cx).unwrap();
        let mut local = triangulation::Triangulation::new(plain.clone());
        let mut state = 0x2545_f491_u64;
        let mut next = |below: usize| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) as usize % below
        };
        // Points on a segment, on another edge, and inside a triangle.
        let mut seen = [0_usize; 3];
        while seen.iter().sum::<usize>() < 240 {
            // Midpoints of these coordinates are exact, so edges are truly hit.
            let tri = plain[next(plain.len())].map(|i| vertices[i]);
            let halfway = middle(tri[0], tri[1]);
            let (kind, point) = match next(3) {
                0 => {
                    let s = &segments[next(segments.len())];
                    (0, middle(vertices[s.a], vertices[s.b]))
                }
                1 => (1, halfway),
                _ => (2, middle(halfway, tri[2])),
            };
            let split = segments
                .iter()
                .position(|s| on_segment(vertices[s.a], vertices[s.b], point));
            seen[if split.is_some() { 0 } else { kind }] += 1;

            let id = vertices.len();
            let before = plain.len();
            vertices.push(point);
            let protected = segments.iter().map(|s| edge(s.a, s.b)).collect();
            by_rebuilding::insert(&vertices, &mut plain, id, &protected, cx).unwrap();
            local.insert(&vertices, id, cx).unwrap();
            assert_eq!(local.triangles(), plain, "with vertex {id}");
            assert_eq!(plain.len() - before, if split.is_some() { 1 } else { 2 });

            if let Some(i) = split {
                let s = segments[i].clone();
                segments[i].b = id;
                segments.push(Segment { a: id, ..s });
            }
            let protected = segments.iter().map(|s| edge(s.a, s.b)).collect();
            by_rebuilding::legalize(&vertices, &mut plain, &protected, cx).unwrap();
            local.legalize(&vertices, &protected, cx).unwrap();
            assert_eq!(local.triangles(), plain, "after vertex {id}");
            assert_eq!(*local.edges(), triangulation::edges(&plain));
        }
        assert!(seen.iter().all(|n| *n > 40), "{seen:?}");
    });
}

#[test]
fn an_accepted_triangle_is_asked_again_only_after_a_change() {
    let vertices = [[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0], [0.5, 0.25]];
    with_cx(|cx| {
        let mut mesh = triangulation::Triangulation::new(vec![[0, 1, 2], [0, 2, 3]]);
        let asked = std::cell::RefCell::new(Vec::new());
        let without = |vertex: usize| {
            let asked = &asked;
            move |t: [usize; 3]| {
                asked.borrow_mut().push(t);
                Ok(!t.contains(&vertex))
            }
        };
        assert_eq!(mesh.first_rejected(without(3)).unwrap(), Some(1));
        assert_eq!(mesh.first_rejected(without(9)).unwrap(), None);
        assert_eq!(asked.take(), [[0, 1, 2], [0, 2, 3], [0, 2, 3]]);
        mesh.insert(&vertices, 4, cx).unwrap();
        assert_eq!(mesh.first_rejected(without(9)).unwrap(), None);
        assert_eq!(asked.take(), [[0, 1, 4], [1, 2, 4], [2, 0, 4]]);
    });
}
