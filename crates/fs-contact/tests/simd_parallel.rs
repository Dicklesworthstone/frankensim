//! Gauntlet G5 bitwise SIMD parity & strict prefix-ordered parallel
//! narrowphase integration tests for `fs-contact`
//! (bead `frankensim-mujoco-robotics-k6d9k.33`).

#![forbid(unsafe_code)]

use std::time::Instant;

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_contact::broad_phase::sap::sap_yz_overlap_mask4_with_ops;
use fs_contact::broad_phase::{
    BodyFilterState, CollisionFilter, SapBodyInput, SapBroadPhase, SapConfig, SapGeomInput,
    SapGeomShape, SapWorkspace,
};
use fs_contact::frictional_multicontact::elliptic::{
    EllipticConeBatchError, EllipticConeBatchResult, EllipticConeDim, EllipticConeZone,
    evaluate_elliptic_cones_batch, evaluate_elliptic_cones_batch_with_ops,
};
use fs_contact::multiccd::{GeneralContactConfig, PosedConvexCollider};
use fs_contact::parallel_narrowphase::{
    MAX_NARROWPHASE_THREADS, PairContact, ParallelNarrowphaseConfig, ParallelNarrowphaseError,
    ParallelNarrowphaseWorkspace, collide_pairs_parallel, dispatch_pairs_prefix_ordered,
};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_query::hull::ConvexHull;
use fs_query::primitives::{ColliderPose, ColliderShape, ContactQuery};
use fs_simd::wide4::{scalar_wide4_ops, wide4_ops};

struct SplitMix64(u64);

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_range(&mut self, lo: f64, hi: f64) -> f64 {
        let u = ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
        lo + u * (hi - lo)
    }
}

fn pose_at(x: f64, y: f64, z: f64) -> ColliderPose {
    ColliderPose {
        position: [x, y, z],
        rotation: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    }
}

fn with_cx<T>(seed: u64, f: impl FnOnce(&Cx<'_>, &CancelGate) -> T) -> T {
    let pool = ArenaPool::new(ArenaConfig::default());
    let gate = CancelGate::new_clock_free();
    let key = StreamKey {
        seed,
        kernel_id: 33,
        tile: 0,
        iteration: 0,
    };
    pool.scope(|arena| {
        let cx = Cx::new(&gate, arena, key, Budget::INFINITE, ExecMode::Deterministic);
        f(&cx, &gate)
    })
}

fn octa_prism_hull(r: f64, h: f64) -> ConvexHull {
    let mut pts = Vec::with_capacity(16);
    for i in 0..8 {
        let a = (i as f64) * std::f64::consts::TAU / 8.0;
        pts.push([r * a.cos(), r * a.sin(), -h]);
        pts.push([r * a.cos(), r * a.sin(), h]);
    }
    ConvexHull::from_points(&pts).expect("octagonal prism hull")
}

#[test]
fn sap_4wide_yz_overlap_and_body_sweep_match_scalar_oracle() {
    let act = wide4_ops();
    let sca = scalar_wide4_ops();
    let mut rng = SplitMix64::new(0x33_5A90_0001);

    for _ in 0..2_000 {
        let mut ymin = [0.0; 4];
        let mut ymax = [0.0; 4];
        let mut zmin = [0.0; 4];
        let mut zmax = [0.0; 4];
        for k in 0..4 {
            let y0 = rng.next_range(-10.0, 10.0);
            let z0 = rng.next_range(-10.0, 10.0);
            ymin[k] = y0;
            ymax[k] = y0 + rng.next_range(0.0, 2.5);
            zmin[k] = z0;
            zmax[k] = z0 + rng.next_range(0.0, 2.5);
        }
        let y2_min = rng.next_range(-10.0, 10.0);
        let y2_max = y2_min + rng.next_range(0.0, 2.5);
        let z2_min = rng.next_range(-10.0, 10.0);
        let z2_max = z2_min + rng.next_range(0.0, 2.5);
        assert_eq!(
            sap_yz_overlap_mask4_with_ops(
                &ymin, &ymax, &zmin, &zmax, y2_min, y2_max, z2_min, z2_max, act
            ),
            sap_yz_overlap_mask4_with_ops(
                &ymin, &ymax, &zmin, &zmax, y2_min, y2_max, z2_min, z2_max, sca
            ),
        );
    }

    // End-to-end 120-body dense cloud SAP vs O(N^2) sphere-AABB exact reference.
    let n = 120usize;
    let mut centers = Vec::with_capacity(n);
    let mut radii = Vec::with_capacity(n);
    for _ in 0..n {
        centers.push([
            rng.next_range(-4.0, 4.0),
            rng.next_range(-2.0, 2.0),
            rng.next_range(-2.0, 2.0),
        ]);
        radii.push(rng.next_range(0.15, 0.45));
    }
    let geoms: Vec<[SapGeomInput; 1]> = (0..n)
        .map(|i| {
            [SapGeomInput {
                geom_id: (i + 1) as u32,
                shape: SapGeomShape::Sphere { radius: radii[i] },
                pose: pose_at(centers[i][0], centers[i][1], centers[i][2]),
                contype: 1,
                conaffinity: 1,
                margin: 0.0,
                gap: 0.0,
            }]
        })
        .collect();
    let bodies: Vec<SapBodyInput<'_>> = (0..n)
        .map(|i| SapBodyInput {
            filter: BodyFilterState::dynamic((i + 1) as u32, 1, 1),
            geoms: &geoms[i],
            always_colliding: false,
        })
        .collect();

    let filter = CollisionFilter::default();
    let cfg = SapConfig::default();
    let mut ws = SapWorkspace::default();
    let mut sap_pairs = Vec::new();
    let report =
        SapBroadPhase::detect_body_pairs_into(&bodies, &filter, cfg, &mut ws, &mut sap_pairs)
            .expect("SAP sweep succeeds");
    assert!(report.used_radix_sort, "n=120 triggers radix sort");

    // Every truly intersecting pair of spheres MUST be present in SAP output.
    for i in 0..n {
        for j in (i + 1)..n {
            let dx = centers[i][0] - centers[j][0];
            let dy = centers[i][1] - centers[j][1];
            let dz = centers[i][2] - centers[j][2];
            let dist = (dx * dx + dy * dy + dz * dz).sqrt();
            if dist <= radii[i] + radii[j] {
                let target =
                    fs_contact::broad_phase::CanonicalPair::new((i + 1) as u32, (j + 1) as u32);
                assert!(
                    sap_pairs.binary_search(&target).is_ok(),
                    "missing overlapping pair ({i}, {j})"
                );
            }
        }
    }
}

#[test]
fn elliptic_cone_batch_dim_3_4_6_bit_exact_and_moreau_orthogonal() {
    let act = wide4_ops();
    let sca = scalar_wide4_ops();
    let mut rng = SplitMix64::new(0x33_C04E_0002);

    for dim in [
        EllipticConeDim::Dim3,
        EllipticConeDim::Dim4,
        EllipticConeDim::Dim6,
    ] {
        let tdim = dim.tangent_count();
        // Odd length 67 exercises 16 full 4-wide chunks + 3-lane scalar tail.
        let n = 67usize;
        let mut forces = Vec::with_capacity(n);
        let mut mu = Vec::with_capacity(n);
        for i in 0..n {
            let fn_i = match i % 5 {
                0 => rng.next_range(2.0, 10.0),   // primal bias
                1 => rng.next_range(-10.0, -2.0), // dual bias
                _ => rng.next_range(-4.0, 4.0),   // mixed quadratic
            };
            let mut f = [0.0; 6];
            f[0] = fn_i;
            let mut m = [0.0; 5];
            for k in 0..tdim {
                f[k + 1] = rng.next_range(-6.0, 6.0);
                // Exercise free-slip axis (`mu_k == 0.0`) on periodic entries.
                m[k] = if i % 11 == 0 && k == 0 {
                    0.0
                } else {
                    rng.next_range(0.05, 1.5)
                };
            }
            forces.push(f);
            mu.push(m);
        }

        let mut res_act = EllipticConeBatchResult::new();
        let mut res_sca = EllipticConeBatchResult::new();
        let mut res_def = EllipticConeBatchResult::new();
        evaluate_elliptic_cones_batch_with_ops(dim, &forces, &mu, act, &mut res_act).unwrap();
        evaluate_elliptic_cones_batch_with_ops(dim, &forces, &mu, sca, &mut res_sca).unwrap();
        evaluate_elliptic_cones_batch(dim, &forces, &mu, &mut res_def).unwrap();

        assert_eq!(res_act.zones, res_sca.zones);
        assert_eq!(res_act.zones, res_def.zones);
        for i in 0..n {
            assert_eq!(
                res_act.scaled_tangent_norm[i].to_bits(),
                res_sca.scaled_tangent_norm[i].to_bits()
            );
            assert_eq!(res_act.excess[i].to_bits(), res_sca.excess[i].to_bits());
            assert_eq!(res_act.cost[i].to_bits(), res_sca.cost[i].to_bits());
            for k in 0..6 {
                assert_eq!(
                    res_act.projected[i][k].to_bits(),
                    res_sca.projected[i][k].to_bits()
                );
            }

            // Moreau orthogonal decomposition check in normalized u-coordinates:
            // u = p + q, p in K, -q in K*, p . q == 0, cost == 0.5 * ||q||^2.
            let mut u = [0.0; 6];
            let mut p = [0.0; 6];
            u[0] = forces[i][0];
            p[0] = res_act.projected[i][0];
            for k in 0..tdim {
                if mu[i][k] > 0.0 {
                    u[k + 1] = forces[i][k + 1] / mu[i][k];
                    p[k + 1] = res_act.projected[i][k + 1] / mu[i][k];
                } else {
                    assert_eq!(res_act.projected[i][k + 1], 0.0);
                }
            }
            assert!(p[0] >= -1.0e-15);
            let pt_norm = (1..=tdim).map(|k| p[k] * p[k]).sum::<f64>().sqrt();
            assert!(pt_norm <= p[0] + 1.0e-12 * p[0].abs().max(1.0));
            let mut dot_pq = 0.0;
            let mut q_norm2 = 0.0;
            for k in 0..=tdim {
                let qk = u[k] - p[k];
                dot_pq += p[k] * qk;
                q_norm2 += qk * qk;
            }
            assert!(
                dot_pq.abs()
                    <= 1.0e-11 * (u[0].abs() + res_act.scaled_tangent_norm[i] + 1.0).powi(2),
                "Moreau orthogonality violated for dim={dim:?} idx={i}: dot={dot_pq}"
            );
            assert!(
                (res_act.cost[i] - 0.5 * q_norm2).abs() <= 1.0e-11 * (q_norm2 + 1.0),
                "cost mismatch for dim={dim:?} idx={i}"
            );
            if res_act.zones[i] == EllipticConeZone::BottomPrimal {
                assert_eq!(res_act.cost[i], 0.0);
                assert_eq!(res_act.excess[i], 0.0);
            }
        }
    }

    // Refusal paths.
    let mut out = EllipticConeBatchResult::new();
    assert!(matches!(
        evaluate_elliptic_cones_batch(EllipticConeDim::Dim3, &[[0.0; 6]], &[], &mut out),
        Err(EllipticConeBatchError::LengthMismatch { forces: 1, mu: 0 })
    ));
    assert!(matches!(
        evaluate_elliptic_cones_batch(
            EllipticConeDim::Dim3,
            &[[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
            &[[-0.1, 0.5, 0.0, 0.0, 0.0]],
            &mut out
        ),
        Err(EllipticConeBatchError::NegativeFriction { index: 0, axis: 0 })
    ));
}

#[test]
fn parallel_narrowphase_200_pairs_blake3_bit_identical_1_2_4_8_threads() {
    let hull_a = octa_prism_hull(0.32, 0.28);
    let hull_b = octa_prism_hull(0.27, 0.25);
    let mut rng = SplitMix64::new(0x33_9A2A_0200);

    let n_pairs = 200usize;
    let mut pairs = Vec::with_capacity(n_pairs);
    for i in 0..n_pairs {
        let base_x = (i as f64) * 2.0;
        let sep = if i % 4 == 0 {
            // Separated pair (0 contacts).
            1.2
        } else {
            // Overlapping pair (1..=4 contacts).
            rng.next_range(0.18, 0.48)
        };
        let dy = rng.next_range(-0.08, 0.08);
        let dz = rng.next_range(-0.08, 0.08);
        let (a, b) = match i % 3 {
            0 => (
                PosedConvexCollider::from_shape(
                    ColliderShape::Sphere { radius: 0.30 },
                    pose_at(base_x, 0.0, 0.0),
                ),
                PosedConvexCollider::from_shape(
                    ColliderShape::Sphere { radius: 0.28 },
                    pose_at(base_x + sep, dy, dz),
                ),
            ),
            1 => (
                PosedConvexCollider::from_hull(&hull_a, pose_at(base_x, 0.0, 0.0)),
                PosedConvexCollider::from_hull(&hull_b, pose_at(base_x + sep, dy, dz)),
            ),
            _ => (
                PosedConvexCollider::from_shape(
                    ColliderShape::Box {
                        half_extents: [0.28, 0.25, 0.22],
                    },
                    pose_at(base_x, 0.0, 0.0),
                ),
                PosedConvexCollider::from_hull(&hull_b, pose_at(base_x + sep, dy, dz)),
            ),
        };
        pairs.push((a, b));
    }

    let query = ContactQuery::EXACT;
    let c_cfg = GeneralContactConfig::default();
    let mut ws = ParallelNarrowphaseWorkspace::new();
    let mut baseline_digest: Option<[u8; 32]> = None;
    let mut baseline_contacts: Vec<PairContact> = Vec::new();
    let mut timings = [std::time::Duration::ZERO; 4];

    for (slot, &threads) in [1usize, 2, 4, 8].iter().enumerate() {
        assert!(threads <= MAX_NARROWPHASE_THREADS);
        let p_cfg = ParallelNarrowphaseConfig::default().with_threads(threads);
        assert_eq!(
            ParallelNarrowphaseConfig::chunk_size(n_pairs, threads),
            (n_pairs / (5 * threads)).max(1)
        );
        let mut out = Vec::new();
        let t0 = Instant::now();
        let report = with_cx(3300 + threads as u64, |cx, _| {
            collide_pairs_parallel(&pairs, &query, &c_cfg, p_cfg, &mut ws, cx, &mut out)
                .expect("parallel narrowphase succeeds")
        });
        timings[slot] = t0.elapsed();
        assert_eq!(report.pair_count, n_pairs);
        assert!(
            report.emitted_contacts > 100,
            "expected >100 contacts across 200 pairs"
        );
        assert!(!report.truncated);

        // Strict non-decreasing pair_index prefix order.
        for w in out.windows(2) {
            assert!(w[0].pair_index <= w[1].pair_index);
        }

        if let Some(ref want) = baseline_digest {
            assert_eq!(
                &report.blake3_digest, want,
                "BLAKE3 digest differed at threads={threads}"
            );
            assert_eq!(out.len(), baseline_contacts.len());
            for (g, b) in out.iter().zip(&baseline_contacts) {
                assert_eq!(g.pair_index, b.pair_index);
                assert_eq!(g.contact.distance.to_bits(), b.contact.distance.to_bits());
                for k in 0..3 {
                    assert_eq!(
                        g.contact.position[k].to_bits(),
                        b.contact.position[k].to_bits()
                    );
                    assert_eq!(g.contact.normal[k].to_bits(), b.contact.normal[k].to_bits());
                }
            }
        } else {
            baseline_digest = Some(report.blake3_digest);
            baseline_contacts = out;
        }
    }
    let _ = timings;

    // Cancellation stops cleanly and returns `Cancelled`.
    let res = with_cx(99, |cx, gate| {
        gate.request();
        let mut out = Vec::new();
        collide_pairs_parallel(
            &pairs,
            &query,
            &c_cfg,
            ParallelNarrowphaseConfig::default().with_threads(4),
            &mut ws,
            cx,
            &mut out,
        )
    });
    assert!(matches!(res, Err(ParallelNarrowphaseError::Cancelled)));

    // Generic prefix-ordered dispatcher reports lowest failing pair_index deterministically.
    let items: Vec<usize> = (0..64).collect();
    for &threads in &[1usize, 4, 8] {
        let err = with_cx(77, |cx, _| {
            let mut out = Vec::new();
            dispatch_pairs_prefix_ordered(
                &items,
                1,
                threads,
                0u64,
                cx,
                || (),
                |idx, &v, _, slot| {
                    if idx == 19 || idx == 47 {
                        return Err(idx);
                    }
                    slot[0] = v as u64;
                    Ok(1)
                },
                &mut out,
            )
        });
        assert_eq!(err, Err(Some((19, 19))));
    }
}
