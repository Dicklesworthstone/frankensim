//! Gauntlet G0–G5 verification battery for energy-budgeted on-the-fly dynamic
//! impact fracture (`frankensim-physika-uplift-root-0vyf4.10`).
//!
//! Covers:
//! - G0: 50 randomized impact poses/speeds/solid-vs-hollow targets verifying
//!   volume conservation `< 1e-5`, linear & angular momentum conservation `< 1e-10`,
//!   First-Law energy closure `< 1e-10`, zero undersized slivers (`V_j >= V_floor`),
//!   and open concave remainder crater clearance.
//! - G1: Threshold & energy oracles (stress/energy gates, doubling `G_c`
//!   monotonically reduces crater radius and shard count, `ClampRecoil` vs
//!   `StrictEnergy`, and real `fs-matdb` card density lookup from `seed-v1`
//!   `concrete-normalweight-cfast-sp1041`).
//! - G2: Canonical fixtures: (a) solid concrete block corner strike; (b) hollow
//!   thin-walled cylinder side puncture proving 100% of Voronoi seeds lie on/inside
//!   wall material (0 void seeds) while preserving the opposite wall; (c) secondary
//!   re-impact splitting an already-generated shard with preserved generation-0
//!   `source_face` provenance.
//! - G3: Metamorphic arbitrary `SO(3)` rotation of target + striker yielding
//!   identical fragment counts, volumes, fracture areas, and rotated separation
//!   velocities.
//! - G4: Budget (`max_shards`, `max_bytes`) refusal before spawning & pre-cancelled
//!   `Cx` leaving parent intact.
//! - G5: Bitwise identical shard meshes, poses, velocities, child IDs, and BLAKE3
//!   receipts across repeated runs and 1 vs 4 worker threads.

use core::f64::consts::PI;
use std::collections::BTreeSet;
use std::path::Path;

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_evidence::{Color, NumericalKind, ValidityDomain};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_geom::Point3;
use fs_matdb::{
    ClaimSet, InterpolationPolicy, MaterialCard, MaterialStateId, PropertyClaim, PropertyKey,
    PropertyValue, Provenance, QueryPoint, SelectionPolicy, UncertaintyModel,
};
use fs_material::brittle::BrittleCrackBandParameters;
use fs_math::det::{sin_cos as det_sin_cos, sqrt as det_sqrt};
use fs_qty::Density;
use fs_query::MeshMoments;
use fs_query::convex_decomp::shell_winding_det;
use fs_rand::StreamKey as RandStreamKey;
use fs_rep_mesh::voronoi_cut::TaggedMesh;
use fs_solid::brittle::impact_split::{
    ChildCollider, ChildRole, DeclineReason, EnergyBudgetPolicy, IMPACT_CONSERVATION_REL_TOL,
    IMPACT_VOLUME_REL_TOL, ImpactContactSample, ImpactMaterialCard, ImpactSplitBudget,
    ImpactSplitConfig, ImpactSplitError, ImpactSplitOutcome, ImpactTargetSolid, ParentKinematics,
    split_impacts_batch, split_solid_on_impact,
};

fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new();
    with_gate_cx(&gate, f)
}

fn with_gate_cx<R>(gate: &CancelGate, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let pool = ArenaPool::new(ArenaConfig::default());
    pool.scope(|arena| {
        let cx = Cx::new(
            gate,
            arena,
            StreamKey {
                seed: 0x1010_2026_1218,
                kernel_id: 10,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        f(&cx)
    })
}

/// Outward-oriented closed manifold axis-aligned box `[lo, hi]`.
fn make_box_mesh(lo: [f64; 3], hi: [f64; 3]) -> TaggedMesh {
    let positions = vec![
        Point3::new(lo[0], lo[1], lo[2]), // 0
        Point3::new(hi[0], lo[1], lo[2]), // 1
        Point3::new(hi[0], hi[1], lo[2]), // 2
        Point3::new(lo[0], hi[1], lo[2]), // 3
        Point3::new(lo[0], lo[1], hi[2]), // 4
        Point3::new(hi[0], lo[1], hi[2]), // 5
        Point3::new(hi[0], hi[1], hi[2]), // 6
        Point3::new(lo[0], hi[1], hi[2]), // 7
    ];
    let triangles = vec![
        // -Z (outward -z)
        [0, 3, 2],
        [0, 2, 1],
        // +Z (outward +z)
        [4, 5, 6],
        [4, 6, 7],
        // -Y (outward -y)
        [0, 1, 5],
        [0, 5, 4],
        // +Y (outward +y)
        [3, 7, 6],
        [3, 6, 2],
        // -X (outward -x)
        [0, 4, 7],
        [0, 7, 3],
        // +X (outward +x)
        [1, 2, 6],
        [1, 6, 5],
    ];
    let source_face = (0..triangles.len()).map(|i| Some(i as u32)).collect();
    TaggedMesh {
        positions,
        triangles,
        source_face,
    }
}

/// Watertight genus-1 hollow cylinder centered at the origin along the Z axis.
fn make_hollow_cylinder_mesh(
    r_inner: f64,
    r_outer: f64,
    height: f64,
    segments: usize,
) -> TaggedMesh {
    let half_h = 0.5 * height;
    let mut positions = Vec::with_capacity(segments * 4);
    for i in 0..segments {
        let theta = 2.0 * PI * (i as f64) / (segments as f64);
        let (s, c) = det_sin_cos(theta);
        positions.push(Point3::new(r_outer * c, r_outer * s, -half_h)); // 4*i + 0: bot_out
        positions.push(Point3::new(r_outer * c, r_outer * s, half_h)); // 4*i + 1: top_out
        positions.push(Point3::new(r_inner * c, r_inner * s, -half_h)); // 4*i + 2: bot_in
        positions.push(Point3::new(r_inner * c, r_inner * s, half_h)); // 4*i + 3: top_in
    }
    let mut triangles = Vec::with_capacity(segments * 8);
    for i in 0..segments {
        let j = (i + 1) % segments;
        let bo_i = (4 * i) as u32;
        let to_i = (4 * i + 1) as u32;
        let bi_i = (4 * i + 2) as u32;
        let ti_i = (4 * i + 3) as u32;
        let bo_j = (4 * j) as u32;
        let to_j = (4 * j + 1) as u32;
        let bi_j = (4 * j + 2) as u32;
        let ti_j = (4 * j + 3) as u32;

        // Outer wall (+radial)
        triangles.push([bo_i, bo_j, to_j]);
        triangles.push([bo_i, to_j, to_i]);
        // Inner bore (-radial)
        triangles.push([bi_i, ti_i, ti_j]);
        triangles.push([bi_i, ti_j, bi_j]);
        // Top annulus (+z)
        triangles.push([ti_i, to_i, to_j]);
        triangles.push([ti_i, to_j, ti_j]);
        // Bottom annulus (-z)
        triangles.push([bi_i, bi_j, bo_j]);
        triangles.push([bi_i, bo_j, bo_i]);
    }
    let source_face = (0..triangles.len()).map(|i| Some(i as u32)).collect();
    TaggedMesh {
        positions,
        triangles,
        source_face,
    }
}

fn concrete_card(min_len_m: f64, g_c: f64) -> ImpactMaterialCard {
    // Density from data/matdb/seed-v1/concrete-normalweight-cfast-sp1041 (2200 kg/m^3).
    let brittle = BrittleCrackBandParameters {
        tensile_strength_pa: 3.5e6,
        shear_strength_pa: 5.5e6,
        mode_i_fracture_energy_j_m2: g_c,
        mode_ii_fracture_energy_j_m2: 2.5 * g_c,
        bk_exponent: 2.0,
    };
    ImpactMaterialCard::from_compressive_crush(
        "concrete-normalweight-cfast-sp1041",
        2200.0,
        brittle,
        35.0e6,
        0.003,
        0.15,
        min_len_m,
        0.35,
    )
    .expect("valid concrete card")
}

fn rotate_vec3(r: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        r[0][0] * v[0] + r[0][1] * v[1] + r[0][2] * v[2],
        r[1][0] * v[0] + r[1][1] * v[1] + r[1][2] * v[2],
        r[2][0] * v[0] + r[2][1] * v[1] + r[2][2] * v[2],
    ]
}

fn rotate_mesh(mesh: &TaggedMesh, r: [[f64; 3]; 3]) -> TaggedMesh {
    let positions = mesh
        .positions
        .iter()
        .map(|p| {
            let q = rotate_vec3(r, [p.x, p.y, p.z]);
            Point3::new(q[0], q[1], q[2])
        })
        .collect();
    TaggedMesh {
        positions,
        triangles: mesh.triangles.clone(),
        source_face: mesh.source_face.clone(),
    }
}

/// Construct an exact orthogonal SO(3) rotation matrix from axis + angle.
fn rodrigues_so3(axis: [f64; 3], angle_rad: f64) -> [[f64; 3]; 3] {
    let inv = 1.0 / det_sqrt(axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]);
    let k = [axis[0] * inv, axis[1] * inv, axis[2] * inv];
    let (s, c) = det_sin_cos(angle_rad);
    let t = 1.0 - c;
    [
        [
            c + k[0] * k[0] * t,
            k[0] * k[1] * t - k[2] * s,
            k[0] * k[2] * t + k[1] * s,
        ],
        [
            k[1] * k[0] * t + k[2] * s,
            c + k[1] * k[1] * t,
            k[1] * k[2] * t - k[0] * s,
        ],
        [
            k[2] * k[0] * t - k[1] * s,
            k[2] * k[1] * t + k[0] * s,
            c + k[2] * k[2] * t,
        ],
    ]
}

#[test]
fn g0_conservation_and_topology_50_randomized_impacts() {
    let mut rng = RandStreamKey {
        seed: 0x0600_5050_2026,
        kernel: 100,
        tile: 0,
    }
    .stream();

    let mut splits_verified = 0usize;
    with_cx(|cx| {
        for trial in 0..50usize {
            let is_hollow = trial % 5 == 4;
            let (mesh, hit_pt, inward_n, w_work, impulse, l_min) = if is_hollow {
                let r_in = 0.24;
                let r_out = 0.30;
                let h = 0.80;
                let cyl = make_hollow_cylinder_mesh(r_in, r_out, h, 24);
                let ang = 2.0 * PI * rng.next_f64();
                let (s, c) = det_sin_cos(ang);
                let z = (rng.next_f64() - 0.5) * 0.30;
                (
                    cyl,
                    [r_out * c, r_out * s, z],
                    [-c, -s, 0.0],
                    140.0 + 180.0 * rng.next_f64(),
                    850.0 + 600.0 * rng.next_f64(),
                    0.025,
                )
            } else {
                let lx = 0.45 + 0.35 * rng.next_f64();
                let ly = 0.45 + 0.35 * rng.next_f64();
                let lz = 0.45 + 0.35 * rng.next_f64();
                let blk = make_box_mesh([-0.5 * lx, -0.5 * ly, -0.5 * lz], [0.5 * lx, 0.5 * ly, 0.5 * lz]);
                // Strike near one face or corner with varied inward direction.
                let face = trial % 3;
                let hit = match face {
                    0 => [0.5 * lx, (rng.next_f64() - 0.5) * 0.7 * ly, (rng.next_f64() - 0.5) * 0.7 * lz],
                    1 => [0.5 * lx, 0.5 * ly, (rng.next_f64() - 0.5) * 0.6 * lz],
                    _ => [(rng.next_f64() - 0.5) * 0.6 * lx, 0.5 * ly, 0.5 * lz],
                };
                let n_raw = [-hit[0], -hit[1], -hit[2]];
                (
                    blk,
                    hit,
                    n_raw,
                    450.0 + 2500.0 * rng.next_f64(),
                    1600.0 + 3500.0 * rng.next_f64(),
                    0.035,
                )
            };

            let card = concrete_card(l_min, 120.0);
            let v_floor = card.volume_floor_m3();
            let target = ImpactTargetSolid {
                body_id: 100 + trial as u64,
                generation: 0,
                mesh,
                material: card,
                kinematics: ParentKinematics {
                    linear_velocity_m_s: [
                        (rng.next_f64() - 0.5) * 6.0,
                        (rng.next_f64() - 0.5) * 6.0,
                        (rng.next_f64() - 0.5) * 6.0,
                    ],
                    angular_velocity_rad_s: [
                        (rng.next_f64() - 0.5) * 4.0,
                        (rng.next_f64() - 0.5) * 4.0,
                        (rng.next_f64() - 0.5) * 4.0,
                    ],
                },
            };

            let sample = ImpactContactSample {
                target_body_id: target.body_id,
                striker_body_id: 9000 + trial as u64,
                hit_point_local_m: hit_pt,
                inward_normal_local: inward_n,
                normal_impulse_ns: impulse,
                approach_speed_m_s: 18.0,
                effective_restitution: 0.1,
                striker_width_m: 0.08,
                contact_duration_s: 1.5e-3,
                exact_inelastic_work_j: Some(w_work),
            };

            let cfg = ImpactSplitConfig {
                seed: 0xA000 + trial as u64,
                max_core_fragments: 10,
                energy_policy: EnergyBudgetPolicy::ClampRecoil,
                budget: ImpactSplitBudget::default(),
            };

            let outcome = split_solid_on_impact(&target, &[sample], &cfg, cx)
                .unwrap_or_else(|e| panic!("trial {trial} unexpected error: {e}"));

            if let ImpactSplitOutcome::Split(res) = outcome {
                splits_verified += 1;
                let r = &res.receipt;
                assert!(
                    r.volume_rel_error <= IMPACT_VOLUME_REL_TOL,
                    "trial {trial}: vol err {:.3e}",
                    r.volume_rel_error
                );
                assert!(
                    r.linear_momentum_rel_error <= IMPACT_CONSERVATION_REL_TOL,
                    "trial {trial}: P err {:.3e}",
                    r.linear_momentum_rel_error
                );
                assert!(
                    r.angular_momentum_rel_error <= IMPACT_CONSERVATION_REL_TOL,
                    "trial {trial}: L err {:.3e}",
                    r.angular_momentum_rel_error
                );
                assert!(
                    r.first_law_rel_error <= IMPACT_CONSERVATION_REL_TOL,
                    "trial {trial}: E err {:.3e}",
                    r.first_law_rel_error
                );
                assert_eq!(r.conservation_authority, NumericalKind::Exact);
                assert!(matches!(r.fragmentation_authority, Color::Estimated { .. }));
                assert_eq!(r.seeds_on_material_count, r.retained_seed_count);

                // Every emitted child must satisfy V_j >= V_floor and appropriate collider role.
                for child in &res.children {
                    assert!(
                        child.moments.volume >= v_floor * (1.0 - 1e-9),
                        "trial {trial} child {}: sliver vol {:.3e} < V_floor {:.3e}",
                        child.child_index,
                        child.moments.volume,
                        v_floor
                    );
                    match child.role {
                        ChildRole::ExcavatedShard => {
                            assert!(matches!(child.collider, ChildCollider::Convex(_)));
                        }
                        ChildRole::ConcaveRemainder => {
                            assert!(matches!(child.collider, ChildCollider::Concave(_)));
                        }
                    }
                }

                // Whenever a concave remainder exists, excavated shards must not be
                // trapped inside any convex part of the remainder!
                if let Some(min_clear) = r.min_open_crater_clearance_m {
                    assert!(
                        min_clear > -1.0e-5,
                        "trial {trial}: shard trapped inside concave remainder (clearance={min_clear:.3e})"
                    );
                }
            }
        }
    });

    assert!(
        splits_verified >= 40,
        "expected >= 40/50 randomized impacts to fracture cleanly, got {splits_verified}"
    );
}

#[test]
fn g1_threshold_energy_oracles_and_matdb_card_binding() {
    // 1. Read real density from repository `data/matdb/seed-v1/concrete-normalweight-cfast-sp1041/properties.tsv`
    //    and assemble an `fs-matdb::MaterialCard` queried via `ImpactMaterialCard::from_matdb_card`.
    let tsv_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../data/matdb/seed-v1/concrete-normalweight-cfast-sp1041/properties.tsv");
    let tsv = std::fs::read_to_string(&tsv_path).expect("seed-v1 concrete properties.tsv present");
    let density_from_seed_v1: f64 = tsv
        .lines()
        .find(|line| line.starts_with("scalar\tdensity\t"))
        .expect("density scalar row in seed-v1 concrete pack")
        .split('\t')
        .nth(4)
        .expect("density value column")
        .parse()
        .expect("finite density");
    assert!((density_from_seed_v1 - 2200.0).abs() < 1e-12);

    let mut claims = ClaimSet::new();
    claims
        .insert_claim(PropertyClaim {
            key: PropertyKey::new("density", Density::DIMS),
            value: PropertyValue::Scalar {
                value: density_from_seed_v1,
                dims: Density::DIMS,
            },
            validity: ValidityDomain::unconstrained(),
            uncertainty: UncertaintyModel::Unstated,
            interpolation: InterpolationPolicy::ConstantWithinValidity,
            observations: Vec::new(),
            provenance: Provenance {
                source: "NIST CFAST SP 1041 concrete-normalweight-cfast-sp1041".into(),
                license: "Public-Domain-US-Gov".into(),
                artifact: None,
            },
        })
        .unwrap();
    let matdb_card = MaterialCard::assemble(
        MaterialStateId {
            chemistry: "concrete-normalweight".into(),
            phase: "solid".into(),
            process: "cfast-sp1041".into(),
            revision: 0,
        },
        claims,
        Vec::new(),
    )
    .unwrap();

    let brittle_base = BrittleCrackBandParameters {
        tensile_strength_pa: 3.5e6,
        shear_strength_pa: 5.5e6,
        mode_i_fracture_energy_j_m2: 120.0,
        mode_ii_fracture_energy_j_m2: 300.0,
        bk_exponent: 2.0,
    };
    let card = ImpactMaterialCard::from_matdb_card(
        "concrete-normalweight-cfast-sp1041",
        &matdb_card,
        &QueryPoint::new(),
        SelectionPolicy::SingleClaimOnly,
        brittle_base,
        35.0e6 * 0.003,
        0.10,
        0.04,
        0.4,
    )
    .expect("from_matdb_card succeeds");
    assert!((card.density_kg_m3 - 2200.0).abs() < 1e-12);
    assert!(card.density_receipt.is_some());

    let block = make_box_mesh([-0.3, -0.3, -0.3], [0.3, 0.3, 0.3]);
    let cfg = ImpactSplitConfig {
        seed: 0x6101,
        max_core_fragments: 16,
        energy_policy: EnergyBudgetPolicy::StrictEnergy,
        budget: ImpactSplitBudget::default(),
    };

    with_cx(|cx| {
        let target = ImpactTargetSolid {
            body_id: 1,
            generation: 0,
            mesh: block.clone(),
            material: card.clone(),
            kinematics: ParentKinematics::default(),
        };

        // (a) Stress just below sigma_f = 3.5 MPa -> NoSplit(StressBelowStrength).
        //     L_eff = min(0.10, 0.60) = 0.10 m, dt = 1e-3 s -> threshold J = 3.5e6 * 1e-3 * 0.01 = 35 N s.
        let low_stress = ImpactContactSample {
            target_body_id: 1,
            striker_body_id: 2,
            hit_point_local_m: [0.3, 0.0, 0.0],
            inward_normal_local: [-1.0, 0.0, 0.0],
            normal_impulse_ns: 34.0,
            approach_speed_m_s: 50.0,
            effective_restitution: 0.0,
            striker_width_m: 0.10,
            contact_duration_s: 1.0e-3,
            exact_inelastic_work_j: Some(500.0),
        };
        match split_solid_on_impact(&target, &[low_stress], &cfg, cx).unwrap() {
            ImpactSplitOutcome::NoSplit {
                reason: DeclineReason::StressBelowStrength { .. },
                ..
            } => {}
            other => panic!("expected StressBelowStrength, got {other:?}"),
        }

        // (b) Stress above sigma_f, energy below G_c*L_min^2 + u_crush*V_floor -> NoSplit(EnergyBelowThreshold).
        let threshold_e = 120.0 * (0.04 * 0.04) + (35.0e6 * 0.003) * (0.04 * 0.04 * 0.04);
        let low_energy = ImpactContactSample {
            normal_impulse_ns: 500.0,
            exact_inelastic_work_j: Some(0.95 * threshold_e),
            ..low_stress
        };
        match split_solid_on_impact(&target, &[low_energy], &cfg, cx).unwrap() {
            ImpactSplitOutcome::NoSplit {
                reason: DeclineReason::EnergyBelowThreshold { .. },
                ..
            } => {}
            other => panic!("expected EnergyBelowThreshold, got {other:?}"),
        }

        // (c) Above threshold -> fractures cleanly with G_c * A_new <= W_inelastic!
        let strong = ImpactContactSample {
            normal_impulse_ns: 4000.0,
            exact_inelastic_work_j: Some(1500.0),
            ..low_stress
        };
        let base_split = match split_solid_on_impact(&target, &[strong], &cfg, cx).unwrap() {
            ImpactSplitOutcome::Split(s) => *s,
            other => panic!("expected Split for strong impact, got {other:?}"),
        };
        assert!(base_split.receipt.surface_fracture_work_j <= base_split.receipt.inelastic_work_j);
        assert_eq!(base_split.receipt.energy_deficit_j, 0.0);

        // (d) Doubling G_c (at surface-toughness-governed regime: synthetic low u_crush so r_skin < r_bulk)
        //     strictly reduces applied_crater_radius_m and does not increase excavated shard count!
        let card_1x = ImpactMaterialCard::new(
            "synthetic-surface-governed-oracle",
            2650.0,
            BrittleCrackBandParameters {
                tensile_strength_pa: 8.0e6,
                shear_strength_pa: 14.0e6,
                mode_i_fracture_energy_j_m2: 120.0,
                mode_ii_fracture_energy_j_m2: 240.0,
                bk_exponent: 2.0,
            },
            4.0e3, // synthetic low volumetric crush energy so r_skin < r_bulk governs crater size
            0.05,
            0.035,
            0.3,
        )
        .unwrap();
        let card_2x = ImpactMaterialCard::new(
            "synthetic-surface-governed-oracle",
            2650.0,
            BrittleCrackBandParameters {
                mode_i_fracture_energy_j_m2: 240.0,
                mode_ii_fracture_energy_j_m2: 480.0,
                ..card_1x.brittle
            },
            4.0e3,
            0.05,
            0.035,
            0.3,
        )
        .unwrap();

        let t1 = ImpactTargetSolid {
            material: card_1x,
            ..target.clone()
        };
        let t2 = ImpactTargetSolid {
            material: card_2x,
            ..target.clone()
        };
        let high_hit = ImpactContactSample {
            normal_impulse_ns: 6000.0,
            exact_inelastic_work_j: Some(450.0),
            ..low_stress
        };
        let cfg_clamp = ImpactSplitConfig {
            energy_policy: EnergyBudgetPolicy::ClampRecoil,
            ..cfg
        };
        let r1 = match split_solid_on_impact(&t1, &[high_hit], &cfg_clamp, cx).unwrap() {
            ImpactSplitOutcome::Split(s) => s.receipt,
            other => panic!("expected Split for 1x G_c, got {other:?}"),
        };
        let r2 = match split_solid_on_impact(&t2, &[high_hit], &cfg_clamp, cx).unwrap() {
            ImpactSplitOutcome::Split(s) => s.receipt,
            other => panic!("expected Split for 2x G_c, got {other:?}"),
        };
        assert!(
            r2.applied_crater_radius_m < r1.applied_crater_radius_m,
            "doubling G_c must strictly shrink crater radius: r2={} vs r1={}",
            r2.applied_crater_radius_m,
            r1.applied_crater_radius_m
        );
        assert!(
            r2.excavated_shard_count <= r1.excavated_shard_count,
            "doubling G_c must not increase fragment count: n2={} vs n1={}",
            r2.excavated_shard_count,
            r1.excavated_shard_count
        );
    });
}

#[test]
fn g2_canonical_corner_hollow_cylinder_and_secondary_reimpact() {
    with_cx(|cx| {
        // (a) Solid concrete block corner strike: open concave remainder + convex shards!
        let block = make_box_mesh([-0.4, -0.4, -0.4], [0.4, 0.4, 0.4]);
        let card = concrete_card(0.04, 120.0);
        let corner_target = ImpactTargetSolid {
            body_id: 10,
            generation: 0,
            mesh: block,
            material: card.clone(),
            kinematics: ParentKinematics {
                linear_velocity_m_s: [1.5, -0.5, 0.25],
                angular_velocity_rad_s: [0.2, -0.3, 0.4],
            },
        };
        let corner_hit = ImpactContactSample {
            target_body_id: 10,
            striker_body_id: 20,
            hit_point_local_m: [0.4, 0.4, 0.4],
            inward_normal_local: [-1.0, -1.0, -1.0],
            normal_impulse_ns: 4500.0,
            approach_speed_m_s: 20.0,
            effective_restitution: 0.1,
            striker_width_m: 0.12,
            contact_duration_s: 2.0e-3,
            exact_inelastic_work_j: Some(1800.0),
        };
        let cfg = ImpactSplitConfig {
            seed: 0x620A,
            max_core_fragments: 10,
            energy_policy: EnergyBudgetPolicy::StrictEnergy,
            budget: ImpactSplitBudget::default(),
        };
        let corner_res = match split_solid_on_impact(&corner_target, &[corner_hit], &cfg, cx).unwrap() {
            ImpactSplitOutcome::Split(s) => *s,
            other => panic!("corner strike expected Split, got {other:?}"),
        };
        assert!(corner_res.receipt.concave_remainder_count >= 1);
        assert!(corner_res.receipt.excavated_shard_count >= 2);
        assert!(
            corner_res.receipt.min_open_crater_clearance_m.unwrap() > 0.0,
            "excavated shards must clear open concave crater remainder! got {:?}",
            corner_res.receipt.min_open_crater_clearance_m
        );
        assert!(corner_res.receipt.volume_rel_error < IMPACT_VOLUME_REL_TOL);
        assert!(corner_res.receipt.linear_momentum_rel_error < IMPACT_CONSERVATION_REL_TOL);
        assert!(corner_res.receipt.angular_momentum_rel_error < IMPACT_CONSERVATION_REL_TOL);
        assert!(corner_res.receipt.first_law_rel_error < IMPACT_CONSERVATION_REL_TOL);

        // (b) Hollow thin-walled cylinder side puncture: 100% of Voronoi seeds on/inside wall
        //     material (0 wasted void seeds), local hole leaves opposite wall intact!
        let r_in = 0.25;
        let r_out = 0.30;
        let cyl = make_hollow_cylinder_mesh(r_in, r_out, 0.80, 28);
        let cyl_tris: Vec<[[f64; 3]; 3]> = cyl
            .triangles
            .iter()
            .map(|&[a, b, c]| {
                let pa = cyl.positions[a as usize];
                let pb = cyl.positions[b as usize];
                let pc = cyl.positions[c as usize];
                [[pa.x, pa.y, pa.z], [pb.x, pb.y, pb.z], [pc.x, pc.y, pc.z]]
            })
            .collect();
        let hollow_card = concrete_card(0.02, 80.0);
        let cyl_target = ImpactTargetSolid {
            body_id: 11,
            generation: 0,
            mesh: cyl,
            material: hollow_card,
            kinematics: ParentKinematics::default(),
        };
        let side_hit = ImpactContactSample {
            target_body_id: 11,
            striker_body_id: 21,
            hit_point_local_m: [r_out, 0.0, 0.0],
            inward_normal_local: [-1.0, 0.0, 0.0],
            normal_impulse_ns: 1800.0,
            approach_speed_m_s: 25.0,
            effective_restitution: 0.05,
            striker_width_m: 0.08,
            contact_duration_s: 1.0e-3,
            exact_inelastic_work_j: Some(260.0),
        };
        let hollow_cfg = ImpactSplitConfig {
            seed: 0x620B,
            max_core_fragments: 8,
            energy_policy: EnergyBudgetPolicy::ClampRecoil,
            budget: ImpactSplitBudget::default(),
        };
        let cyl_res = match split_solid_on_impact(&cyl_target, &[side_hit], &hollow_cfg, cx).unwrap() {
            ImpactSplitOutcome::Split(s) => *s,
            other => panic!("hollow cylinder puncture expected Split, got {other:?}"),
        };
        assert_eq!(
            cyl_res.receipt.seeds_on_material_count,
            cyl_res.receipt.retained_seed_count
        );
        assert!(cyl_res.receipt.concave_remainder_count >= 1);
        // Independently verify EVERY retained seed has radius within [r_in - tol, r_out + tol]
        // (zero seeds wasted inside the empty central bore r < r_in!).
        for &s in &cyl_res.retained_seeds_m {
            let rad = det_sqrt(s[0] * s[0] + s[1] * s[1]);
            assert!(
                rad >= r_in - 5.0e-3 && rad <= r_out + 5.0e-3,
                "seed {s:?} has radius {rad:.4} outside hollow cylinder wall [{r_in}, {r_out}]"
            );
        }
        // Verify the opposite wall `(-0.275, 0.0, 0.0)` remains solidly inside the concave remainder!
        let remainder = cyl_res
            .children
            .iter()
            .find(|c| c.role == ChildRole::ConcaveRemainder)
            .expect("hollow cylinder must keep intact opposite-wall concave remainder");
        let rem_tris: Vec<[[f64; 3]; 3]> = remainder
            .mesh
            .triangles
            .iter()
            .map(|&[a, b, c]| {
                let pa = remainder.mesh.positions[a as usize];
                let pb = remainder.mesh.positions[b as usize];
                let pc = remainder.mesh.positions[c as usize];
                [[pa.x, pa.y, pa.z], [pb.x, pb.y, pb.z], [pc.x, pc.y, pc.z]]
            })
            .collect();
        let opp_w = shell_winding_det(&rem_tris, [-0.275, 0.0, 0.0]);
        assert!(
            opp_w > 0.9,
            "opposite wall (-0.275, 0, 0) must stay intact inside remainder (winding={opp_w})"
        );
        // Verify original bore center `(0, 0, 0)` was outside the original shell.
        assert!(shell_winding_det(&cyl_tris, [0.0, 0.0, 0.0]).abs() < 1e-6);

        // (c) Multi-generation secondary re-impact splitting an already-generated child!
        //     Pick the concave remainder (generation 1) and strike its opposite intact corner!
        let gen1_parent = corner_res
            .children
            .iter()
            .find(|c| c.role == ChildRole::ConcaveRemainder)
            .expect("gen-1 concave remainder");
        assert_eq!(gen1_parent.generation, 1);
        let orig_ext_faces_before: BTreeSet<u32> = gen1_parent
            .mesh
            .source_face
            .iter()
            .filter_map(|&f| f)
            .collect();
        assert!(!orig_ext_faces_before.is_empty());

        let gen1_target = ImpactTargetSolid {
            body_id: 101,
            generation: gen1_parent.generation,
            mesh: gen1_parent.mesh.clone(),
            material: card,
            kinematics: ParentKinematics {
                linear_velocity_m_s: gen1_parent.linear_velocity_m_s,
                angular_velocity_rad_s: gen1_parent.angular_velocity_rad_s,
            },
        };
        let second_hit = ImpactContactSample {
            target_body_id: 101,
            striker_body_id: 22,
            hit_point_local_m: [-0.4, -0.4, -0.4],
            inward_normal_local: [1.0, 1.0, 1.0],
            normal_impulse_ns: 4500.0,
            approach_speed_m_s: 20.0,
            effective_restitution: 0.1,
            striker_width_m: 0.12,
            contact_duration_s: 2.0e-3,
            exact_inelastic_work_j: Some(1800.0),
        };
        let gen2_res = match split_solid_on_impact(&gen1_target, &[second_hit], &cfg, cx).unwrap() {
            ImpactSplitOutcome::Split(s) => *s,
            other => panic!("secondary re-impact expected Split, got {other:?}"),
        };
        assert_eq!(gen2_res.receipt.parent_generation, 1);
        assert!(gen2_res.children.iter().all(|c| c.generation == 2));
        assert!(gen2_res.receipt.volume_rel_error < IMPACT_VOLUME_REL_TOL);
        assert!(gen2_res.receipt.linear_momentum_rel_error < IMPACT_CONSERVATION_REL_TOL);
        assert!(gen2_res.receipt.angular_momentum_rel_error < IMPACT_CONSERVATION_REL_TOL);
        assert!(gen2_res.receipt.first_law_rel_error < IMPACT_CONSERVATION_REL_TOL);
        // Verify original generation-0 exterior `source_face` provenance survived into gen-2 children!
        let orig_ext_faces_after: BTreeSet<u32> = gen2_res
            .children
            .iter()
            .flat_map(|c| c.mesh.source_face.iter().filter_map(|&f| f))
            .collect();
        assert_eq!(
            orig_ext_faces_after, orig_ext_faces_before,
            "generation-0 exterior source_face provenance must be preserved across multi-generation splits"
        );
    });
}

#[test]
fn g3_metamorphic_so3_rotation_invariance() {
    let block = make_box_mesh([-0.35, -0.35, -0.35], [0.35, 0.35, 0.35]);
    let card = concrete_card(0.04, 120.0);
    let r = rodrigues_so3([0.37, -0.81, 0.45], 1.137);

    let hit_base = [0.35, 0.18, -0.12];
    let dir_base = [-0.90, -0.35, 0.25];
    let v_base = [2.4, -1.1, 0.7];
    let w_base = [-0.5, 0.8, 0.3];

    let target_a = ImpactTargetSolid {
        body_id: 30,
        generation: 0,
        mesh: block.clone(),
        material: card.clone(),
        kinematics: ParentKinematics {
            linear_velocity_m_s: v_base,
            angular_velocity_rad_s: w_base,
        },
    };
    let target_b = ImpactTargetSolid {
        body_id: 30,
        generation: 0,
        mesh: rotate_mesh(&block, r),
        material: card,
        kinematics: ParentKinematics {
            linear_velocity_m_s: rotate_vec3(r, v_base),
            angular_velocity_rad_s: rotate_vec3(r, w_base),
        },
    };

    let hit_a = ImpactContactSample {
        target_body_id: 30,
        striker_body_id: 31,
        hit_point_local_m: hit_base,
        inward_normal_local: dir_base,
        normal_impulse_ns: 4200.0,
        approach_speed_m_s: 22.0,
        effective_restitution: 0.1,
        striker_width_m: 0.10,
        contact_duration_s: 1.5e-3,
        exact_inelastic_work_j: Some(1400.0),
    };
    let hit_b = ImpactContactSample {
        hit_point_local_m: rotate_vec3(r, hit_base),
        inward_normal_local: rotate_vec3(r, dir_base),
        ..hit_a
    };

    let cfg = ImpactSplitConfig {
        seed: 0x6303,
        max_core_fragments: 8,
        energy_policy: EnergyBudgetPolicy::StrictEnergy,
        budget: ImpactSplitBudget::default(),
    };

    with_cx(|cx| {
        let res_a = match split_solid_on_impact(&target_a, &[hit_a], &cfg, cx).unwrap() {
            ImpactSplitOutcome::Split(s) => *s,
            other => panic!("unrotated expected Split, got {other:?}"),
        };
        let res_b = match split_solid_on_impact(&target_b, &[hit_b], &cfg, cx).unwrap() {
            ImpactSplitOutcome::Split(s) => *s,
            other => panic!("rotated expected Split, got {other:?}"),
        };

        assert_eq!(res_a.children.len(), res_b.children.len());
        assert_eq!(
            res_a.receipt.excavated_shard_count,
            res_b.receipt.excavated_shard_count
        );
        assert_eq!(
            res_a.receipt.concave_remainder_count,
            res_b.receipt.concave_remainder_count
        );
        assert!(
            (res_a.receipt.new_fracture_area_m2 - res_b.receipt.new_fracture_area_m2).abs()
                <= 1.0e-9 * res_a.receipt.new_fracture_area_m2.max(1.0)
        );
        assert!(
            (res_a.receipt.separation_kinetic_energy_j - res_b.receipt.separation_kinetic_energy_j)
                .abs()
                <= 1.0e-9 * res_a.receipt.separation_kinetic_energy_j.max(1.0)
        );

        for (ca, cb) in res_a.children.iter().zip(res_b.children.iter()) {
            assert_eq!(ca.role, cb.role);
            assert!(
                (ca.moments.volume - cb.moments.volume).abs() <= 1.0e-9 * ca.moments.volume,
                "volume mismatch under SO(3): {} vs {}",
                ca.moments.volume,
                cb.moments.volume
            );
            let expected_com = rotate_vec3(r, ca.moments.com);
            let expected_v = rotate_vec3(r, ca.linear_velocity_m_s);
            let expected_dv = rotate_vec3(r, ca.separation_dv_m_s);
            for k in 0..3 {
                assert!(
                    (expected_com[k] - cb.moments.com[k]).abs() <= 1.0e-8,
                    "COM rotation mismatch"
                );
                assert!(
                    (expected_v[k] - cb.linear_velocity_m_s[k]).abs() <= 1.0e-8,
                    "velocity rotation mismatch"
                );
                assert!(
                    (expected_dv[k] - cb.separation_dv_m_s[k]).abs() <= 1.0e-8,
                    "separation dv rotation mismatch"
                );
            }
        }
    });
}

#[test]
fn g4_budget_caps_and_cx_cancellation() {
    let block = make_box_mesh([-0.35, -0.35, -0.35], [0.35, 0.35, 0.35]);
    let target = ImpactTargetSolid {
        body_id: 40,
        generation: 0,
        mesh: block,
        material: concrete_card(0.04, 120.0),
        kinematics: ParentKinematics::default(),
    };
    let hit = ImpactContactSample {
        target_body_id: 40,
        striker_body_id: 41,
        hit_point_local_m: [0.35, 0.35, 0.35],
        inward_normal_local: [-1.0, -1.0, -1.0],
        normal_impulse_ns: 4500.0,
        approach_speed_m_s: 20.0,
        effective_restitution: 0.1,
        striker_width_m: 0.12,
        contact_duration_s: 2.0e-3,
        exact_inelastic_work_j: Some(1800.0),
    };

    with_cx(|cx| {
        // 1. Tight `max_shards = 1` refuses cleanly before spawning.
        let low_shards = ImpactSplitConfig {
            budget: ImpactSplitBudget {
                max_shards: 1,
                ..ImpactSplitBudget::default()
            },
            ..ImpactSplitConfig::default()
        };
        let err = split_solid_on_impact(&target, &[hit], &low_shards, cx).unwrap_err();
        assert!(matches!(
            err,
            ImpactSplitError::BudgetExceeded {
                resource: "max_shards",
                ..
            }
        ));

        // 2. Tight `max_bytes = 64` refuses cleanly before spawning.
        let low_bytes = ImpactSplitConfig {
            budget: ImpactSplitBudget {
                max_bytes: 64,
                ..ImpactSplitBudget::default()
            },
            ..ImpactSplitConfig::default()
        };
        let err = split_solid_on_impact(&target, &[hit], &low_bytes, cx).unwrap_err();
        assert!(matches!(
            err,
            ImpactSplitError::BudgetExceeded {
                resource: "max_bytes",
                ..
            }
        ));
    });

    // 3. Pre-cancelled Cx immediately refuses with `Cancelled`.
    let gate = CancelGate::new();
    gate.request();
    with_gate_cx(&gate, |cx| {
        let err =
            split_solid_on_impact(&target, &[hit], &ImpactSplitConfig::default(), cx).unwrap_err();
        assert_eq!(err, ImpactSplitError::Cancelled);
    });
}

#[test]
fn g5_bitwise_determinism_1_vs_4_threads() {
    let targets: Vec<ImpactTargetSolid> = (0..4u64)
        .map(|i| ImpactTargetSolid {
            body_id: 500 + (3 - i), // deliberately unsorted input order to test canonical sorting!
            generation: 0,
            mesh: make_box_mesh([-0.35, -0.35, -0.35], [0.35, 0.35, 0.35]),
            material: concrete_card(0.04, 120.0),
            kinematics: ParentKinematics {
                linear_velocity_m_s: [0.5 * (i as f64), -0.3, 0.2],
                angular_velocity_rad_s: [0.1, 0.2 * (i as f64), -0.15],
            },
        })
        .collect();

    let contacts: Vec<ImpactContactSample> = targets
        .iter()
        .map(|t| ImpactContactSample {
            target_body_id: t.body_id,
            striker_body_id: 8000 + t.body_id,
            hit_point_local_m: [0.35, 0.35, 0.35],
            inward_normal_local: [-1.0, -1.0, -1.0],
            normal_impulse_ns: 4500.0,
            approach_speed_m_s: 20.0,
            effective_restitution: 0.1,
            striker_width_m: 0.12,
            contact_duration_s: 2.0e-3,
            exact_inelastic_work_j: Some(1800.0),
        })
        .collect();

    let cfg = ImpactSplitConfig {
        seed: 0x6505,
        max_core_fragments: 8,
        energy_policy: EnergyBudgetPolicy::StrictEnergy,
        budget: ImpactSplitBudget::default(),
    };

    with_cx(|cx| {
        let run_1a = split_impacts_batch(&targets, &contacts, &cfg, 10_000, 1, cx).unwrap();
        let run_1b = split_impacts_batch(&targets, &contacts, &cfg, 10_000, 1, cx).unwrap();
        let run_4 = split_impacts_batch(&targets, &contacts, &cfg, 10_000, 4, cx).unwrap();

        assert_eq!(run_1a.len(), 4);
        assert_eq!(run_1a, run_1b);
        assert_eq!(run_1a, run_4);

        // Verify canonical ascending parent_body_id commit order and non-overlapping child IDs.
        for w in run_1a.windows(2) {
            assert!(w[0].parent_body_id < w[1].parent_body_id);
        }
        let mut prev_max_id = 9_999u64;
        for entry in &run_1a {
            let ImpactSplitOutcome::Split(ref split) = entry.outcome else {
                panic!("expected Split for parent {}", entry.parent_body_id);
            };
            assert_eq!(entry.assigned_child_ids.len(), split.children.len());
            for &cid in &entry.assigned_child_ids {
                assert_eq!(cid, prev_max_id + 1);
                prev_max_id = cid;
            }
            // Also verify MeshMoments integrity on every emitted mesh.
            for child in &split.children {
                let pts: Vec<[f64; 3]> = child.mesh.positions.iter().map(|p| [p.x, p.y, p.z]).collect();
                let mm = MeshMoments::from_indexed(&pts, &child.mesh.triangles).unwrap();
                assert_eq!(mm.volume.to_bits(), child.moments.volume.to_bits());
            }
        }
    });
}
