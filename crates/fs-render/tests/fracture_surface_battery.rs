//! Gauntlet G0--G5 integration battery for render-only watertight matched-tessellation
//! fracture surface relief and closed-interface transmissive dielectric seam culling
//! (`frankensim-physika-uplift-root-0vyf4.13`).
#![cfg(feature = "tracer")]

use asupersync::types::Budget;
use fs_evidence::NumericalKind;
use fs_exec::{CancelGate, Cx, ExecMode, StreamKey};
use fs_geom::{Point3, Vec3};
use fs_math::det;
use fs_render::charts::TriMesh;
use fs_render::dielectric::{
    BeerLambertAbsorption, CauchyIor, DielectricGlass, DielectricSurface, GlassProvenance,
};
use fs_render::fracture_surface::{
    ClosedInterfaceGate, CutMatchConfig, DEFAULT_CLOSED_INTERFACE_TOL_REL, FractureBondInput,
    FractureReliefConfig, FractureReliefMorphology, FractureShardInput, FractureSurfaceError,
    MAX_FRACTURE_SUBDIV_LEVEL, audit_mating_vertex_gaps, build_matched_shard_instances,
    generate_fracture_relief, match_cut_tessellations, match_voronoi_cut_tessellations,
};
use fs_render::instances::RigidTransform;
use fs_render::spectral::lift_rgb;
use fs_render::tracer::{
    Camera, DirectStrategy, Film, Material, Primitive, RectLight, Sampler, Scene, Settings, Shape,
    render,
};
use fs_rep_mesh::Soup;
use fs_rep_mesh::voronoi_cut::{FracturePattern, VoronoiCutConfig, voronoi_cut};

fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new();
    with_gate(&gate, f)
}

fn with_gate<R>(gate: &CancelGate, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let pool = fs_alloc::ArenaPool::new(fs_alloc::ArenaConfig::default());
    pool.scope(|arena| {
        let cx = Cx::new(
            gate,
            arena,
            StreamKey {
                seed: 0x0000_0000_0413_CAFE,
                kernel_id: 13,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        f(&cx)
    })
}

/// Outward-oriented closed axis-aligned box `[lo, hi]`.
fn box_soup(lo: [f64; 3], hi: [f64; 3]) -> Soup {
    let positions = vec![
        Point3::new(lo[0], lo[1], lo[2]),
        Point3::new(hi[0], lo[1], lo[2]),
        Point3::new(hi[0], hi[1], lo[2]),
        Point3::new(lo[0], hi[1], lo[2]),
        Point3::new(lo[0], lo[1], hi[2]),
        Point3::new(hi[0], lo[1], hi[2]),
        Point3::new(hi[0], hi[1], hi[2]),
        Point3::new(lo[0], hi[1], hi[2]),
    ];
    let triangles = vec![
        [0, 2, 1],
        [0, 3, 2],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [1, 2, 6],
        [1, 6, 5],
        [2, 3, 7],
        [2, 7, 6],
        [3, 0, 4],
        [3, 4, 7],
    ];
    Soup {
        positions,
        triangles,
    }
}

/// Closed thin-walled box (`0.10 m` cube shell with `2 mm` walls along Z — thin slab
/// `0.10 x 0.10 x 0.002 m` so interior cuts span large face area only `<= 1 mm` from the
/// exterior faces, aggressively exercising the `d_skin / (d_skin + ||offset||)` taper!).
fn thin_walled_2mm_plate_soup() -> Soup {
    box_soup([-0.05, -0.05, -0.001], [0.05, 0.05, 0.001])
}

fn glass_material(ior: f64, extinction_per_m: f64) -> Material {
    Material::Dielectric {
        glass: DielectricGlass::new(
            CauchyIor::try_constant(ior).expect("valid glass IOR"),
            BeerLambertAbsorption::try_constant(extinction_per_m).expect("valid extinction"),
            GlassProvenance::Custom,
        ),
        surface: DielectricSurface::SMOOTH,
    }
}

fn emitter_mesh(z: f64, half: f64) -> TriMesh {
    TriMesh::new(
        vec![
            [-half, -half, z],
            [half, -half, z],
            [half, half, z],
            [-half, half, z],
        ],
        vec![[0, 1, 2], [0, 2, 3]],
    )
}

fn axis_angle_transform(axis: [f64; 3], angle_rad: f64, translation: [f64; 3]) -> RigidTransform {
    let norm = det::sqrt(axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]);
    let (s, c) = det::sin_cos(0.5 * angle_rad);
    RigidTransform::try_new(
        [axis[0] * s / norm, axis[1] * s / norm, axis[2] * s / norm, c],
        translation,
    )
    .expect("valid rigid transform")
}

fn vec3_dist(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    det::sqrt(dx * dx + dy * dy + dz * dz)
}

/// Build two cleanly mated half-cubes split at `x = 0.0` (useful for exact unit/adversarial checks).
fn two_half_cubes() -> (Vec<FractureShardInput>, Vec<FractureBondInput>) {
    // Left half: x in [-0.5, 0.0], y in [-0.5, 0.5], z in [-0.5, 0.5]
    let s_left = box_soup([-0.5, -0.5, -0.5], [0.0, 0.5, 0.5]);
    // Right half: x in [0.0, 0.5], y in [-0.5, 0.5], z in [-0.5, 0.5]
    let s_right = box_soup([0.0, -0.5, -0.5], [0.5, 0.5, 0.5]);
    // In `box_soup`, triangles 6..8 are the +X face (`[1, 2, 6], [1, 6, 5]`) and
    // triangles 10..12 are the -X face (`[3, 0, 4], [3, 4, 7]`).
    let mut sf_left: Vec<Option<u32>> = (0..12u32).map(Some).collect();
    sf_left[6] = None;
    sf_left[7] = None;
    let mut sf_right: Vec<Option<u32>> = (0..12u32).map(Some).collect();
    sf_right[10] = None;
    sf_right[11] = None;

    let shards = vec![
        FractureShardInput {
            rest_positions: s_left.positions.iter().map(|p| [p.x, p.y, p.z]).collect(),
            triangles: s_left.triangles,
            source_face: sf_left,
            rest_centroid_m: [-0.25, 0.0, 0.0],
        },
        FractureShardInput {
            rest_positions: s_right.positions.iter().map(|p| [p.x, p.y, p.z]).collect(),
            triangles: s_right.triangles,
            source_face: sf_right,
            rest_centroid_m: [0.25, 0.0, 0.0],
        },
    ];
    let bonds = vec![FractureBondInput {
        piece_a: 0,
        piece_b: 1,
        anchor_m: Some([0.0, 0.0, 0.0]),
        normal_b_to_a: Some([-1.0, 0.0, 0.0]),
    }];
    (shards, bonds)
}

// ---------------------------------------------------------------------------
// G0: 64-Shard Voronoi Cube Matched Tessellation + Fail-Closed T-Junction Refusal
// ---------------------------------------------------------------------------

#[test]
fn g0_64_shard_voronoi_cube_matched_tessellation_and_t_junction_refusal() {
    let cube = box_soup([-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]);
    let cut_cfg = VoronoiCutConfig::new(FracturePattern::Isotropic { site_count: 64 }, 0x64_0413);

    with_cx(|cx| {
        let cut = voronoi_cut(&cube, &cut_cfg, cx).expect("64-shard Voronoi cube");
        assert_eq!(cut.pieces.len(), 64);
        assert!(cut.bonds.len() > 120);

        let matched = match_voronoi_cut_tessellations(&cut, &CutMatchConfig::default(), cx)
            .expect("64-shard cut tessellations must pair cleanly");
        assert_eq!(matched.shards.len(), 64);
        assert_eq!(matched.interfaces.len(), cut.bonds.len());
        assert_eq!(matched.receipt.authority, NumericalKind::Exact);
        assert!(matched.receipt.mirrored_cut_triangles > 0);
        assert!(matched.receipt.exterior_skin_triangles > 0);

        // Verify symmetry of ClosedInterfaceGate on all 64 shards at rest.
        let gate = ClosedInterfaceGate::from_matched(&matched, DEFAULT_CLOSED_INTERFACE_TOL_REL)
            .expect("closed interface gate");
        let rest_poses = matched.rest_poses().expect("rest poses");
        let eval = gate.evaluate(&rest_poses).expect("evaluate rest poses");
        assert_eq!(eval.receipt.closed_interfaces, matched.interfaces.len());
        assert_eq!(eval.receipt.open_interfaces, 0);
        for iface in &matched.interfaces {
            assert!(eval.is_pair_closed(iface.shard_a, iface.shard_b));
            assert_eq!(
                eval.is_pair_closed(iface.shard_a, iface.shard_b),
                eval.is_pair_closed(iface.shard_b, iface.shard_a)
            );
        }

        // Fail-closed T-junction test: inject a midpoint vertex on shard 1's shared cut
        // edge `(3 -> 0)` without splitting shard 0's mating edge `(2 -> 1)`.
        let (mut bad_shards, bonds) = two_half_cubes();
        let mid_idx = bad_shards[1].rest_positions.len() as u32;
        bad_shards[1].rest_positions.push([0.0, 0.0, -0.5]); // midpoint of v3=(0,0.5,-0.5) & v0=(0,-0.5,-0.5)
        // Replace cut triangle 10 `[3, 0, 4]` with two triangles `[3, mid, 4]` and `[mid, 0, 4]` -> T-junction!
        bad_shards[1].triangles[10] = [3, mid_idx, 4];
        bad_shards[1].triangles.push([mid_idx, 0, 4]);
        bad_shards[1].source_face.push(None);

        let err = match_cut_tessellations(&bad_shards, &bonds, &CutMatchConfig::default(), cx)
            .expect_err("T-junction on mating cut boundary must fail closed");
        assert!(
            matches!(
                err,
                FractureSurfaceError::MismatchedCutBoundary {
                    piece_a: 0,
                    piece_b: 1,
                    ..
                }
            ),
            "unexpected error for T-junction: {err:?}"
        );

        // Fail-closed unmatched interior cut face test (omit the bond altogether).
        let (shards_no_bond, _) = two_half_cubes();
        let err_unmatched = match_cut_tessellations(
            &shards_no_bond,
            &[],
            &CutMatchConfig::default(),
            cx,
        )
        .expect_err("unmatched interior cut face must fail closed");
        assert!(matches!(
            err_unmatched,
            FractureSurfaceError::MismatchedCutBoundary {
                piece_b: u32::MAX,
                ..
            }
        ));
    });
}

// ---------------------------------------------------------------------------
// G0b: Zero Poke-Through (`||bounded|| < d_skin`) & `< 1e-13 m` Mating Gap on >10k Vertices
// ---------------------------------------------------------------------------

#[test]
fn g0_thin_walled_2mm_box_zero_poke_through_and_exact_mating_across_10k_vertices() {
    // 2 mm thick plate (`0.10 x 0.10 x 0.002 m`) fractured into 48 shards -> large interior
    // cut walls only <= 1 mm from the exterior faces! Subdiv level 3 yields > 20,000 displaced
    // interior vertices (> 10,000 unique mating vertex pairs across opposite bond sides).
    let plate = thin_walled_2mm_plate_soup();
    let cut_cfg = VoronoiCutConfig::new(FracturePattern::Isotropic { site_count: 48 }, 0x2000_0002);

    with_cx(|cx| {
        let cut = voronoi_cut(&plate, &cut_cfg, cx).expect("32-shard thin-walled box");
        let matched = match_voronoi_cut_tessellations(&cut, &CutMatchConfig::default(), cx)
            .expect("match thin-walled box");

        // Aggressive amplitude (`0.05 * span = 7 mm`, 3.5x the 2 mm wall thickness!) to stress-test
        // the `d_skin / (d_skin + ||offset||)` non-piercing taper at every single interior vertex.
        let relief_cfg = FractureReliefConfig {
            morphology: FractureReliefMorphology::Granular {
                octaves: 4,
                frequency_scale: 6.0,
                relief_depth_ratio: 0.05,
            },
            subdiv_level: 3,
            seed: 0x10_000_0413,
            max_output_triangles: 2_000_000,
            reject_folded_triangles: false,
        };
        let displaced = generate_fracture_relief(&matched, &relief_cfg, cx)
            .expect("thin-walled relief generation");

        assert_eq!(displaced.receipt.authority, NumericalKind::Estimate);
        assert!(
            displaced.receipt.displaced_interior_vertices >= 10_000,
            "expected >= 10,000 displaced interior vertices, got {}",
            displaced.receipt.displaced_interior_vertices
        );
        assert!(
            displaced.receipt.max_displacement_m > 0.0,
            "expected non-zero interior relief displacement"
        );
        assert!(
            displaced.receipt.max_skin_taper_ratio < 1.0,
            "exterior poke-through detected: max_skin_taper_ratio = {}",
            displaced.receipt.max_skin_taper_ratio
        );

        // Exhaustive per-vertex audit:
        // 1. Exterior-pinned vertices have exact 0.0 displacement.
        // 2. Interior vertices with d_skin > 0 strictly satisfy ||bounded|| < d_skin.
        let mut interior_checked = 0usize;
        for shard in &displaced.shards {
            for vi in 0..shard.rest_positions.len() {
                let r = shard.rest_positions[vi];
                let d = shard.displaced_rest_positions[vi];
                if shard.is_exterior_pinned[vi] {
                    assert_eq!(r[0].to_bits(), d[0].to_bits());
                    assert_eq!(r[1].to_bits(), d[1].to_bits());
                    assert_eq!(r[2].to_bits(), d[2].to_bits());
                } else {
                    let off = vec3_dist(r, d);
                    let d_skin = shard.skin_distance_m[vi];
                    if d_skin > 0.0 {
                        assert!(
                            off < d_skin,
                            "poke-through on shard {} vert {}: ||offset||={off} >= d_skin={d_skin}",
                            shard.shard_id,
                            vi
                        );
                    } else {
                        assert_eq!(off, 0.0);
                    }
                    interior_checked += 1;
                }
            }
        }
        assert!(interior_checked >= 10_000);

        // Exhaustive mating-vertex coincidence audit across opposite sides of every intact bond.
        let (mating_checked, max_gap_m) = audit_mating_vertex_gaps(&displaced);
        assert!(
            mating_checked >= 10_000,
            "expected >= 10,000 mating vertex pairs checked, got {mating_checked}"
        );
        assert!(
            max_gap_m < 1.0e-13,
            "mating cut gap exceeded 1e-13 m: {max_gap_m:.3e} m"
        );
    });
}

// ---------------------------------------------------------------------------
// G1: 16-Shard Intact Glass Cube Optical Equivalence Oracle vs Monolithic Glass
// ---------------------------------------------------------------------------

#[test]
fn g1_16_shard_intact_glass_cube_matches_monolithic_radiance_and_1mm_gap_opens_fresnel() {
    let cube = box_soup([-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]);
    // 16-shard Voronoi glass cube (exact same outer cube bounds `[-0.5, 0.5]^3`).
    let cut_cfg = VoronoiCutConfig::new(FracturePattern::Isotropic { site_count: 16 }, 0x16_61A5);
    let glass = glass_material(1.52, 0.05);
    let white = lift_rgb([1.0, 1.0, 1.0]);
    let emission = (white, 4.0);
    let emitter_z = -2.0;
    let emitter_half = 3.0;

    let render_settings = Settings {
        width: 4,
        height: 4,
        spp: 8,
        max_depth: 8,
        sampler: Sampler::OwenSobol,
        strategy: DirectStrategy::Mis,
        seed: 0x0413_61A5_5EED,
    };

    let build_scene = |glass_prims: Vec<Primitive>| -> Scene {
        let mut primitives = glass_prims;
        let light_prim = primitives.len();
        primitives.push(Primitive {
            shape: Shape::Mesh(emitter_mesh(emitter_z, emitter_half)),
            material: Material::Lambertian { reflectance: white },
            emission: Some(emission),
        });
        Scene {
            primitives,
            lights: vec![RectLight {
                corner: Point3::new(-emitter_half, -emitter_half, emitter_z),
                edge_u: Vec3::new(2.0 * emitter_half, 0.0, 0.0),
                edge_v: Vec3::new(0.0, 2.0 * emitter_half, 0.0),
                prim: light_prim,
                emission,
            }],
            environment: None,
            camera: Camera {
                eye: Point3::new(0.0, 0.0, 2.0),
                forward: Vec3::new(0.0, 0.0, -1.0),
                up: Vec3::new(0.0, 1.0, 0.0),
                half_tan: 0.18,
            },
        }
    };

    with_cx(|cx| {
        // 1. Monolithic glass cube reference.
        let mono_mesh = TriMesh::new(
            cube.positions.iter().map(|p| [p.x, p.y, p.z]).collect(),
            cube.triangles.clone(),
        );
        let mono_scene = build_scene(vec![Primitive {
            shape: Shape::Mesh(mono_mesh),
            material: glass,
            emission: None,
        }]);
        let mono_film = render(&mono_scene, cx, &render_settings).expect("monolithic glass render");
        assert!(
            mono_film.xyz.iter().all(|px| px[1] > 0.0),
            "monolithic glass must transmit positive luminance"
        );

        // 2. 16-shard intact fractured glass cube WITH ClosedInterfaceGate active.
        let cut = voronoi_cut(&cube, &cut_cfg, cx).expect("16-shard Voronoi glass cube");
        assert_eq!(cut.pieces.len(), 16);
        let matched = match_voronoi_cut_tessellations(&cut, &CutMatchConfig::default(), cx)
            .expect("match 16-shard glass cube");
        let gate = ClosedInterfaceGate::from_matched(&matched, DEFAULT_CLOSED_INTERFACE_TOL_REL)
            .expect("gate");
        let rest_poses = matched.rest_poses().expect("rest poses");
        let eval_closed = gate.evaluate(&rest_poses).expect("eval closed");
        assert_eq!(eval_closed.receipt.closed_interfaces, matched.interfaces.len());
        assert_eq!(eval_closed.receipt.open_interfaces, 0);

        let closed_instances =
            build_matched_shard_instances(&matched, &rest_poses, &eval_closed, 100)
                .expect("closed shard instances");
        let closed_scene = build_scene(
            closed_instances
                .into_iter()
                .map(|inst| Primitive {
                    shape: Shape::Instance(inst),
                    material: glass,
                    emission: None,
                })
                .collect(),
        );
        let closed_film =
            render(&closed_scene, cx, &render_settings).expect("intact closed-gate glass render");

        let mut max_rad_diff = 0.0_f64;
        for (m_px, c_px) in mono_film.xyz.iter().zip(&closed_film.xyz) {
            for ch in 0..3 {
                let d = (m_px[ch] - c_px[ch]).abs() / f64::from(render_settings.spp);
                if d > max_rad_diff {
                    max_rad_diff = d;
                }
            }
        }
        assert!(
            max_rad_diff < 1.0e-12,
            "16-shard intact glass with ClosedInterfaceGate diverged from monolithic glass by {max_rad_diff:.3e}"
        );

        // 3. Control without seam culling (`close_tol_rel = 0.0`) proves internal seams
        //    actually cause measurable Fresnel reflection/refraction when open. Because the
        //    tracer enforces strict LIFO dielectric nesting (forbidding zero-gap coplanar
        //    touching primitives), apply a tiny `1e-4` uniform radial centroid expansion
        //    (<= 50 um) that strictly separates every convex Voronoi cell pair (`n·(c_j - c_i) > 0`).
        let micro_poses: Vec<RigidTransform> = matched
            .shards
            .iter()
            .map(|shard| {
                let c = shard.rest_centroid_m;
                RigidTransform::try_new([0.0, 0.0, 0.0, 1.0], [1.0e-4 * c[0], 1.0e-4 * c[1], 1.0e-4 * c[2]])
                    .expect("micro radial pose")
            })
            .collect();
        let gate_disabled = ClosedInterfaceGate::from_matched(&matched, 0.0).expect("disabled gate");
        let eval_disabled = gate_disabled.evaluate(&micro_poses).expect("eval disabled");
        assert_eq!(eval_disabled.receipt.closed_interfaces, 0);
        let unculled_instances =
            build_matched_shard_instances(&matched, &micro_poses, &eval_disabled, 200)
                .expect("unculled instances");
        let unculled_scene = build_scene(
            unculled_instances
                .into_iter()
                .map(|inst| Primitive {
                    shape: Shape::Instance(inst),
                    material: glass,
                    emission: None,
                })
                .collect(),
        );
        let unculled_film =
            render(&unculled_scene, cx, &render_settings).expect("unculled glass render");
        let unculled_diff: f64 = mono_film
            .xyz
            .iter()
            .zip(&unculled_film.xyz)
            .map(|(a, b)| (a[1] - b[1]).abs() / f64::from(render_settings.spp))
            .fold(0.0, f64::max);
        assert!(
            unculled_diff > 1.0e-2,
            "expected unculled internal glass seams to produce measurable Fresnel discrepancy, got {unculled_diff:.3e}"
        );

        // 4. Separate one half of the 16 shards by `1 mm` (`0.001 m`) along +X using a
        //    topological DAG cut ordered by the exact Voronoi interface normals `(n_{a->b})_x > 0`
        //    so every cross-cut interface opens strictly positively with zero local overlap!
        let n_shards = matched.shards.len();
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n_shards];
        let mut indeg: Vec<usize> = vec![0; n_shards];
        for bond in &cut.bonds {
            // `bond.normal` points from `piece_b` toward `piece_a` (i.e. along `site_a - site_b`).
            let (u, v) = if bond.normal.x >= 0.0 {
                (bond.piece_b, bond.piece_a) // site_a.x >= site_b.x => b precedes a along +X
            } else {
                (bond.piece_a, bond.piece_b)
            };
            adj[u].push(v);
            indeg[v] += 1;
        }
        let mut topo_order: Vec<usize> = Vec::with_capacity(n_shards);
        let mut ready: Vec<usize> = (0..n_shards).filter(|&i| indeg[i] == 0).collect();
        while let Some(u) = ready.first().copied() {
            ready.remove(0);
            topo_order.push(u);
            for &v in &adj[u] {
                indeg[v] -= 1;
                if indeg[v] == 0 {
                    ready.push(v);
                    ready.sort_unstable();
                }
            }
        }
        assert_eq!(
            topo_order.len(),
            n_shards,
            "Voronoi +X face-normal graph must be a DAG"
        );
        let mut is_right_half = vec![false; n_shards];
        for &si in &topo_order[(n_shards / 2)..] {
            is_right_half[si] = true;
        }
        let mut separated_poses = rest_poses.clone();
        for (si, &right) in is_right_half.iter().enumerate() {
            if right {
                separated_poses[si] =
                    RigidTransform::try_new([0.0, 0.0, 0.0, 1.0], [0.001, 0.0, 0.0])
                        .expect("1 mm shift");
            }
        }
        let eval_open = gate.evaluate(&separated_poses).expect("eval separated");
        assert!(
            eval_open.receipt.open_interfaces > 0,
            "1 mm separation must open cross-cut optical interfaces"
        );
        assert!(
            eval_open.receipt.closed_interfaces > 0,
            "unseparated intra-half bonds must remain closed"
        );
        let open_instances =
            build_matched_shard_instances(&matched, &separated_poses, &eval_open, 300)
                .expect("separated instances");
        let open_scene = build_scene(
            open_instances
                .into_iter()
                .map(|inst| Primitive {
                    shape: Shape::Instance(inst),
                    material: glass,
                    emission: None,
                })
                .collect(),
        );
        let open_film = render(&open_scene, cx, &render_settings).expect("separated glass render");
        let sep_diff: f64 = mono_film
            .xyz
            .iter()
            .zip(&open_film.xyz)
            .map(|(a, b)| (a[1] - b[1]).abs() / f64::from(render_settings.spp))
            .fold(0.0, f64::max);
        assert!(
            sep_diff > 1.0e-2,
            "1 mm fracture gap must activate internal dielectric Fresnel reflection/refraction, got {sep_diff:.3e}"
        );
    });
}

// ---------------------------------------------------------------------------
// G2: Morphologies + Closed-to-Open Translation & Pure-Rotation Transitions
// ---------------------------------------------------------------------------

#[test]
fn g2_morphologies_and_closed_to_open_translation_and_pure_rotation_transition() {
    let (shards, bonds) = two_half_cubes();

    with_cx(|cx| {
        let matched = match_cut_tessellations(
            &shards,
            &bonds,
            &CutMatchConfig {
                center_local_meshes_at_centroid: true,
                ..CutMatchConfig::default()
            },
            cx,
        )
        .expect("match two half cubes");

        // 1. All 4 morphologies: None (exact 0), Granular, FibrousPullout, ConchoidalGlass.
        let none_disp = generate_fracture_relief(
            &matched,
            &FractureReliefConfig {
                morphology: FractureReliefMorphology::None,
                subdiv_level: 2,
                ..FractureReliefConfig::default()
            },
            cx,
        )
        .expect("None morphology");
        assert_eq!(none_disp.receipt.max_displacement_m, 0.0);

        for morph in [
            FractureReliefMorphology::granular_default(),
            FractureReliefMorphology::fibrous_pullout_default([0.0, 1.0, 0.0]),
            FractureReliefMorphology::conchoidal_glass_default([0.0, 0.0, 1.0]),
        ] {
            let disp = generate_fracture_relief(
                &matched,
                &FractureReliefConfig {
                    morphology: morph,
                    subdiv_level: 2,
                    ..FractureReliefConfig::default()
                },
                cx,
            )
            .expect("morphology relief");
            assert!(disp.receipt.max_displacement_m > 0.0);
            assert!(disp.receipt.max_skin_taper_ratio < 1.0);
            let (checked, max_gap) = audit_mating_vertex_gaps(&disp);
            assert!(checked > 0);
            assert!(max_gap < 1.0e-13, "gap {max_gap:.3e} on {morph:?}");
        }

        // 2. Closed-to-open transition under translation AND pure rotation about shared midpoint.
        let gate = ClosedInterfaceGate::from_matched(&matched, 1.0e-4).expect("gate");
        let rest_poses = matched.rest_poses().expect("rest poses");
        assert!(gate.evaluate(&rest_poses).unwrap().is_pair_closed(0, 1));

        // Tiny sub-tolerance translation remains closed; super-tolerance opens.
        let tol_m = gate.close_tol_rel() * gate.span_m();
        let tiny_poses = [
            rest_poses[0],
            RigidTransform::try_new([0.0, 0.0, 0.0, 1.0], [0.25 + 0.25 * tol_m, 0.0, 0.0]).unwrap(),
        ];
        assert!(gate.evaluate(&tiny_poses).unwrap().is_pair_closed(0, 1));

        let open_trans_poses = [
            rest_poses[0],
            RigidTransform::try_new([0.0, 0.0, 0.0, 1.0], [0.25 + 2.0 * tol_m, 0.0, 0.0]).unwrap(),
        ];
        assert!(!gate.evaluate(&open_trans_poses).unwrap().is_pair_closed(0, 1));

        // Pure rotation of shard 1 around the shared bond midpoint `(0, 0, 0)`!
        // Here shard 1's COM moves to `R_rot * (0.25, 0, 0)` so midpoint translation is ZERO,
        // yet `angle(q_rel) * span > tol_m` MUST open the interface immediately!
        let theta = 5.0 * gate.close_tol_rel();
        let (st, ct) = det::sin_cos(theta);
        let pivot_com = [0.25 * ct, 0.25 * st, 0.0];
        let pure_rot_poses = [
            rest_poses[0],
            axis_angle_transform([0.0, 0.0, 1.0], theta, pivot_com),
        ];
        let eval_rot = gate.evaluate(&pure_rot_poses).unwrap();
        assert!(
            !eval_rot.is_pair_closed(0, 1),
            "pure rotation about shared bond midpoint must open closed optical interface"
        );
        let motion_rot = eval_rot.pair_motion_m(0, 1).unwrap();
        assert!(
            (motion_rot - theta * gate.span_m()).abs() < 1.0e-10,
            "pure midpoint rotation motion {motion_rot} should equal theta * span = {}",
            theta * gate.span_m()
        );
    });
}

// ---------------------------------------------------------------------------
// G3: Global SE(3) Rigid-Motion Invariance of ClosedInterfaceGate
// ---------------------------------------------------------------------------

#[test]
fn g3_global_se3_rigid_motion_invariance_of_closed_interface_gate() {
    let cube = box_soup([-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]);
    let cut_cfg = VoronoiCutConfig::new(FracturePattern::Isotropic { site_count: 12 }, 0x63_5E3);

    with_cx(|cx| {
        let cut = voronoi_cut(&cube, &cut_cfg, cx).expect("12-shard cube");
        for center_at_com in [false, true] {
            let matched = match_voronoi_cut_tessellations(
                &cut,
                &CutMatchConfig {
                    center_local_meshes_at_centroid: center_at_com,
                    ..CutMatchConfig::default()
                },
                cx,
            )
            .expect("matched assembly");
            let gate =
                ClosedInterfaceGate::from_matched(&matched, DEFAULT_CLOSED_INTERFACE_TOL_REL)
                    .expect("gate");
            let rest_poses = matched.rest_poses().expect("rest poses");

            let global_xform =
                axis_angle_transform([0.37, -0.81, 0.45], 1.234_567, [12.5, -8.25, 4.75]);
            let moved_poses: Vec<RigidTransform> = rest_poses
                .iter()
                .map(|&p| global_xform.compose(p).expect("compose rigid motion"))
                .collect();

            let eval = gate.evaluate(&moved_poses).expect("evaluate moved poses");
            assert_eq!(
                eval.receipt.closed_interfaces,
                matched.interfaces.len(),
                "global rigid motion must keep 100% of bonded interfaces closed (com_centered={center_at_com})"
            );
            assert_eq!(eval.receipt.open_interfaces, 0);
            assert!(
                eval.receipt.max_closed_motion_m < 1.0e-12,
                "SE(3) rigid motion drift too large: {:.3e}",
                eval.receipt.max_closed_motion_m
            );
        }
    });
}

// ---------------------------------------------------------------------------
// G4: Budget Refusals & Cooperative Cancellation
// ---------------------------------------------------------------------------

#[test]
fn g4_budget_refusals_and_cooperative_cancellation() {
    let (shards, bonds) = two_half_cubes();

    // 1. Pre-cancelled Cx refuses cleanly before doing work.
    let cancelled_gate = CancelGate::new();
    cancelled_gate.request();
    with_gate(&cancelled_gate, |cx| {
        let err = match_cut_tessellations(&shards, &bonds, &CutMatchConfig::default(), cx)
            .expect_err("cancelled match must refuse");
        assert_eq!(err, FractureSurfaceError::Cancelled);
    });

    with_cx(|cx| {
        let matched = match_cut_tessellations(&shards, &bonds, &CutMatchConfig::default(), cx)
            .expect("match two half cubes");

        // 2. Oversized subdiv_level refuses cleanly.
        let err_subdiv = generate_fracture_relief(
            &matched,
            &FractureReliefConfig {
                subdiv_level: MAX_FRACTURE_SUBDIV_LEVEL + 1,
                ..FractureReliefConfig::default()
            },
            cx,
        )
        .expect_err("subdiv_level > 4 must refuse");
        assert!(matches!(
            err_subdiv,
            FractureSurfaceError::BudgetExceeded {
                what: "subdiv_level",
                ..
            }
        ));

        // 3. Tight max_output_triangles refuses preflight before allocation.
        let err_tris = generate_fracture_relief(
            &matched,
            &FractureReliefConfig {
                subdiv_level: 3,
                max_output_triangles: 100,
                ..FractureReliefConfig::default()
            },
            cx,
        )
        .expect_err("tight triangle budget must refuse");
        assert!(matches!(
            err_tris,
            FractureSurfaceError::BudgetExceeded {
                what: "output_triangles",
                ..
            }
        ));

        // 4. Pre-cancelled Cx on generate_fracture_relief.
        with_gate(&cancelled_gate, |ccx| {
            let err_c = generate_fracture_relief(&matched, &FractureReliefConfig::default(), ccx)
                .expect_err("cancelled relief must refuse");
            assert_eq!(err_c, FractureSurfaceError::Cancelled);
        });
    });
}

// ---------------------------------------------------------------------------
// G5: Bitwise Determinism of Displaced Meshes and Path-Traced Spectral Buffers
// ---------------------------------------------------------------------------

#[test]
fn g5_bitwise_determinism_of_meshes_and_path_traced_buffers() {
    let cube = box_soup([-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]);
    let cut_cfg = VoronoiCutConfig::new(FracturePattern::Isotropic { site_count: 8 }, 0x65_DE7);
    let relief_cfg = FractureReliefConfig {
        morphology: FractureReliefMorphology::conchoidal_glass_default([0.0, 0.0, 1.0]),
        subdiv_level: 1,
        seed: 0x05_DE7E_0413,
        max_output_triangles: 100_000,
        reject_folded_triangles: true,
    };
    let glass = glass_material(1.52, 0.02);
    let white = lift_rgb([1.0, 1.0, 1.0]);
    let emission = (white, 3.0);
    let settings = Settings {
        width: 3,
        height: 3,
        spp: 4,
        max_depth: 6,
        sampler: Sampler::OwenSobol,
        strategy: DirectStrategy::Mis,
        seed: 0x65_5EED_CAFE,
    };

    let run_once = || -> (fs_render::fracture_surface::DisplacedFractureAssembly, Film) {
        with_cx(|cx| {
            let cut = voronoi_cut(&cube, &cut_cfg, cx).expect("cut");
            let matched = match_voronoi_cut_tessellations(&cut, &CutMatchConfig::default(), cx)
                .expect("match");
            let displaced = generate_fracture_relief(&matched, &relief_cfg, cx).expect("relief");
            let gate = displaced
                .closed_interface_gate(DEFAULT_CLOSED_INTERFACE_TOL_REL)
                .expect("gate");
            let poses = displaced.rest_poses().expect("poses");
            let eval = gate.evaluate(&poses).expect("eval");
            let instances = fs_render::fracture_surface::build_displaced_shard_instances(
                &displaced, &poses, &eval, 500,
            )
            .expect("instances");

            let mut primitives: Vec<Primitive> = instances
                .into_iter()
                .map(|inst| Primitive {
                    shape: Shape::Instance(inst),
                    material: glass,
                    emission: None,
                })
                .collect();
            let light_prim = primitives.len();
            primitives.push(Primitive {
                shape: Shape::Mesh(emitter_mesh(-2.0, 2.5)),
                material: Material::Lambertian { reflectance: white },
                emission: Some(emission),
            });
            let scene = Scene {
                primitives,
                lights: vec![RectLight {
                    corner: Point3::new(-2.5, -2.5, -2.0),
                    edge_u: Vec3::new(5.0, 0.0, 0.0),
                    edge_v: Vec3::new(0.0, 5.0, 0.0),
                    prim: light_prim,
                    emission,
                }],
                environment: None,
                camera: Camera {
                    eye: Point3::new(0.0, 0.0, 2.0),
                    forward: Vec3::new(0.0, 0.0, -1.0),
                    up: Vec3::new(0.0, 1.0, 0.0),
                    half_tan: 0.2,
                },
            };
            let film = render(&scene, cx, &settings).expect("render");
            (displaced, film)
        })
    };

    let (disp_a, film_a) = run_once();
    let (disp_b, film_b) = run_once();

    assert_eq!(disp_a.receipt, disp_b.receipt);
    assert_eq!(disp_a.shards.len(), disp_b.shards.len());
    for (sa, sb) in disp_a.shards.iter().zip(&disp_b.shards) {
        assert_eq!(sa.triangles, sb.triangles);
        assert_eq!(sa.neighbor_slot, sb.neighbor_slot);
        for (pa, pb) in sa
            .displaced_rest_positions
            .iter()
            .zip(&sb.displaced_rest_positions)
        {
            for k in 0..3 {
                assert_eq!(pa[k].to_bits(), pb[k].to_bits());
            }
        }
    }
    assert_eq!(film_a.xyz.len(), film_b.xyz.len());
    for (pa, pb) in film_a.xyz.iter().zip(&film_b.xyz) {
        for ch in 0..3 {
            assert_eq!(pa[ch].to_bits(), pb[ch].to_bits());
        }
    }
}
