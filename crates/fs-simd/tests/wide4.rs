//! Gauntlet G5 bitwise backend parity & FMA-off contract tests for
//! `fs_simd::wide4` (`F64x4`, `F32x4`, and batch robotics kernels).

#![forbid(unsafe_code)]

use std::time::Instant;

use fs_simd::wide4::{
    F32x4, F64x4, Wide4Backend, dot4_nofma_f64_with, mul_mat_t_vec_strip_f64_with,
    mul_mat_vec_block_f64_with, row_nonzero_group_mask_f64_with, scalar_wide4_ops,
    sqr_mat_td_tile4_f64_with, wide4_ops,
};

/// Deterministic SplitMix64 PRNG (zero external deps, bit-stable everywhere).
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

    fn next_f64(&mut self) -> f64 {
        let u = (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
        (u - 0.5) * 200.0
    }

    fn next_pos_f64(&mut self) -> f64 {
        self.next_f64().abs() + 1.0e-3
    }

    fn next_f32(&mut self) -> f32 {
        let u = (self.next_u64() >> 40) as f32 * (1.0 / ((1u32 << 24) as f32));
        (u - 0.5) * 200.0
    }

    fn next_pos_f32(&mut self) -> f32 {
        self.next_f32().abs() + 1.0e-3
    }
}

fn bits4_f64(v: [f64; 4]) -> [u64; 4] {
    [
        v[0].to_bits(),
        v[1].to_bits(),
        v[2].to_bits(),
        v[3].to_bits(),
    ]
}

fn bits4_f32(v: [f32; 4]) -> [u32; 4] {
    [
        v[0].to_bits(),
        v[1].to_bits(),
        v[2].to_bits(),
        v[3].to_bits(),
    ]
}

fn assert_eq_f64_or_both_nan(got: [f64; 4], want: [f64; 4], label: &str) {
    for k in 0..4 {
        if got[k].is_nan() && want[k].is_nan() {
            continue;
        }
        assert_eq!(
            got[k].to_bits(),
            want[k].to_bits(),
            "{label} lane {k} mismatch: got={} (0x{:016x}) want={} (0x{:016x})",
            got[k],
            got[k].to_bits(),
            want[k],
            want[k].to_bits()
        );
    }
}

fn assert_eq_f32_or_both_nan(got: [f32; 4], want: [f32; 4], label: &str) {
    for k in 0..4 {
        if got[k].is_nan() && want[k].is_nan() {
            continue;
        }
        assert_eq!(
            got[k].to_bits(),
            want[k].to_bits(),
            "{label} lane {k} mismatch: got={} (0x{:08x}) want={} (0x{:08x})",
            got[k],
            got[k].to_bits(),
            want[k],
            want[k].to_bits()
        );
    }
}

#[test]
fn f64x4_fma_strictly_off_witness() {
    // Classic witness where unfused `(a * b) + c` differs from fused `a.mul_add(b, c)`:
    // a = 1 + 2^-27, b = 1 + 2^-27, c = -(1 + 2^-26).
    // Exact product is 1 + 2^-26 + 2^-54; unfused rounds product to 1 + 2^-26 -> sum = 0.0,
    // whereas fused returns 2^-54 != 0.0.
    let a = 1.0_f64 + f64::from_bits((1023 - 27) << 52);
    let b = a;
    let c = -(1.0_f64 + f64::from_bits((1023 - 26) << 52));
    let got = F64x4::splat(a).mul_add_nofma(F64x4::splat(b), F64x4::splat(c));
    assert_eq!(
        got.to_bits(),
        [0.0_f64.to_bits(); 4],
        "F64x4::mul_add_nofma MUST NOT fuse (expected +0.0, got {:?})",
        got.to_array()
    );

    // f32 twin: a = 1 + 2^-12, b = a, c = -(1 + 2^-11); exact residual 2^-24 dropped unfused.
    let af = 1.0_f32 + f32::from_bits((127 - 12) << 23);
    let cf = -(1.0_f32 + f32::from_bits((127 - 11) << 23));
    let got_f = F32x4::splat(af).mul_add_nofma(F32x4::splat(af), F32x4::splat(cf));
    assert_eq!(
        got_f.to_bits(),
        [0.0_f32.to_bits(); 4],
        "F32x4::mul_add_nofma MUST NOT fuse"
    );
}

#[test]
fn f64x4_fixed_reduction_trees_match_exact_parenthesization() {
    // Non-associative magnitudes where `(v0+v2)+(v1+v3)` differs from `((v0+v1)+v2)+v3`.
    let v = [1.0e16_f64, 1.0, -1.0e16, 2.5];
    let expected_sum4 = (v[0] + v[2]) + (v[1] + v[3]); // 0.0 + 3.5 = 3.5
    let expected_seq = (((0.5_f64 + v[0]) + v[1]) + v[2]) + v[3]; // 2.5
    assert_eq!(F64x4::new(v).sum4().to_bits(), expected_sum4.to_bits());
    assert_eq!(F64x4::new(v).sum4(), 3.5);
    assert_eq!(
        F64x4::new(v).add_seq4(0.5).to_bits(),
        expected_seq.to_bits()
    );
    assert_ne!(expected_sum4, (((v[0] + v[1]) + v[2]) + v[3]));

    let vf = [1.0e8_f32, 1.0, -1.0e8, 2.5];
    let expected_sum4_f = (vf[0] + vf[2]) + (vf[1] + vf[3]);
    assert_eq!(F32x4::new(vf).sum4().to_bits(), expected_sum4_f.to_bits());
    assert_eq!(F32x4::new(vf).sum4(), 3.5_f32);
}

#[test]
fn f64x4_bitwise_parity_active_vs_scalar_random_and_edge_cases() {
    let act = wide4_ops();
    let sca = scalar_wide4_ops();
    let mut rng = SplitMix64::new(0x33_F64_0001);

    for _ in 0..2_000 {
        let a = [
            rng.next_f64(),
            rng.next_f64(),
            rng.next_f64(),
            rng.next_f64(),
        ];
        let b = [
            rng.next_f64(),
            rng.next_f64(),
            rng.next_f64(),
            rng.next_f64(),
        ];
        let c = [
            rng.next_f64(),
            rng.next_f64(),
            rng.next_f64(),
            rng.next_f64(),
        ];
        let bp = [
            rng.next_pos_f64(),
            rng.next_pos_f64(),
            rng.next_pos_f64(),
            rng.next_pos_f64(),
        ];

        assert_eq!(
            bits4_f64((act.add_f64)(a, b)),
            bits4_f64((sca.add_f64)(a, b))
        );
        assert_eq!(
            bits4_f64((act.sub_f64)(a, b)),
            bits4_f64((sca.sub_f64)(a, b))
        );
        assert_eq!(
            bits4_f64((act.mul_f64)(a, b)),
            bits4_f64((sca.mul_f64)(a, b))
        );
        assert_eq!(
            bits4_f64((act.div_f64)(a, bp)),
            bits4_f64((sca.div_f64)(a, bp))
        );
        assert_eq!(bits4_f64((act.sqrt_f64)(bp)), bits4_f64((sca.sqrt_f64)(bp)));
        assert_eq!(bits4_f64((act.abs_f64)(a)), bits4_f64((sca.abs_f64)(a)));
        assert_eq!(bits4_f64((act.neg_f64)(a)), bits4_f64((sca.neg_f64)(a)));
        assert_eq!(
            bits4_f64((act.mul_add_nofma_f64)(a, b, c)),
            bits4_f64((sca.mul_add_nofma_f64)(a, b, c))
        );
        assert_eq!(
            bits4_f64((act.min_f64)(a, b)),
            bits4_f64((sca.min_f64)(a, b))
        );
        assert_eq!(
            bits4_f64((act.max_f64)(a, b)),
            bits4_f64((sca.max_f64)(a, b))
        );
        assert_eq!((act.bitmask_gt_f64)(a, b), (sca.bitmask_gt_f64)(a, b));
        assert_eq!((act.bitmask_lt_f64)(a, b), (sca.bitmask_lt_f64)(a, b));
        assert_eq!((act.bitmask_ge_f64)(a, b), (sca.bitmask_ge_f64)(a, b));
        assert_eq!((act.bitmask_le_f64)(a, b), (sca.bitmask_le_f64)(a, b));
        assert_eq!((act.sum4_f64)(a).to_bits(), (sca.sum4_f64)(a).to_bits());
        assert_eq!(
            bits4_f64((act.dot4_soa3_f64)([c[0], c[1], c[2]], &a, &b, &c)),
            bits4_f64((sca.dot4_soa3_f64)([c[0], c[1], c[2]], &a, &b, &c))
        );
    }

    // Signed zeros, subnormals, infinities, and quiet NaN payloads.
    let qnan1 = f64::from_bits(0x7FF8_0000_0000_0001);
    let qnan2 = f64::from_bits(0xFFF8_0000_0000_002A);
    let specials: [[f64; 4]; 4] = [
        [0.0, -0.0, 1.0, -1.0],
        [
            -0.0,
            0.0,
            f64::MIN_POSITIVE * 0.25,
            -f64::MIN_POSITIVE * 0.5,
        ],
        [f64::INFINITY, f64::NEG_INFINITY, qnan1, qnan2],
        [qnan2, 3.5, -0.0, f64::INFINITY],
    ];
    for &a in &specials {
        for &b in &specials {
            // Exact bit checks on min/max/abs/neg/bitmasks even for -0.0 and NaN payloads!
            assert_eq!(bits4_f64((act.abs_f64)(a)), bits4_f64((sca.abs_f64)(a)));
            assert_eq!(bits4_f64((act.neg_f64)(a)), bits4_f64((sca.neg_f64)(a)));
            assert_eq!(
                bits4_f64((act.min_f64)(a, b)),
                bits4_f64((sca.min_f64)(a, b))
            );
            assert_eq!(
                bits4_f64((act.max_f64)(a, b)),
                bits4_f64((sca.max_f64)(a, b))
            );
            assert_eq!((act.bitmask_gt_f64)(a, b), (sca.bitmask_gt_f64)(a, b));
            assert_eq!((act.bitmask_lt_f64)(a, b), (sca.bitmask_lt_f64)(a, b));
            assert_eq!((act.bitmask_ge_f64)(a, b), (sca.bitmask_ge_f64)(a, b));
            assert_eq!((act.bitmask_le_f64)(a, b), (sca.bitmask_le_f64)(a, b));
            assert_eq_f64_or_both_nan((act.add_f64)(a, b), (sca.add_f64)(a, b), "add");
            assert_eq_f64_or_both_nan((act.sub_f64)(a, b), (sca.sub_f64)(a, b), "sub");
            assert_eq_f64_or_both_nan((act.mul_f64)(a, b), (sca.mul_f64)(a, b), "mul");
            assert_eq_f64_or_both_nan((act.div_f64)(a, b), (sca.div_f64)(a, b), "div");
            assert_eq_f64_or_both_nan((act.sqrt_f64)(a), (sca.sqrt_f64)(a), "sqrt");
        }
    }
    // Check explicit SAP Y/Z overlap mask with NaNs and exact touching bounds.
    let ymin = [0.0, 2.0, qnan1, -1.0];
    let ymax = [1.0, 3.0, 5.0, 0.0];
    let zmin = [0.0, 0.0, 0.0, 1.5];
    let zmax = [1.0, 1.0, 1.0, 2.5];
    assert_eq!(
        (act.sap_yz_overlap_mask4_f64)(&ymin, &ymax, &zmin, &zmax, 1.0, 1.5, 0.5, 1.5),
        (sca.sap_yz_overlap_mask4_f64)(&ymin, &ymax, &zmin, &zmax, 1.0, 1.5, 0.5, 1.5)
    );
}

#[test]
fn f32x4_bitwise_parity_active_vs_scalar_random_and_edge_cases() {
    let act = wide4_ops();
    let sca = scalar_wide4_ops();
    let mut rng = SplitMix64::new(0x33_F32_0002);

    for _ in 0..2_000 {
        let a = [
            rng.next_f32(),
            rng.next_f32(),
            rng.next_f32(),
            rng.next_f32(),
        ];
        let b = [
            rng.next_f32(),
            rng.next_f32(),
            rng.next_f32(),
            rng.next_f32(),
        ];
        let c = [
            rng.next_f32(),
            rng.next_f32(),
            rng.next_f32(),
            rng.next_f32(),
        ];
        let bp = [
            rng.next_pos_f32(),
            rng.next_pos_f32(),
            rng.next_pos_f32(),
            rng.next_pos_f32(),
        ];

        assert_eq!(
            bits4_f32((act.add_f32)(a, b)),
            bits4_f32((sca.add_f32)(a, b))
        );
        assert_eq!(
            bits4_f32((act.sub_f32)(a, b)),
            bits4_f32((sca.sub_f32)(a, b))
        );
        assert_eq!(
            bits4_f32((act.mul_f32)(a, b)),
            bits4_f32((sca.mul_f32)(a, b))
        );
        assert_eq!(
            bits4_f32((act.div_f32)(a, bp)),
            bits4_f32((sca.div_f32)(a, bp))
        );
        assert_eq!(bits4_f32((act.sqrt_f32)(bp)), bits4_f32((sca.sqrt_f32)(bp)));
        assert_eq!(bits4_f32((act.abs_f32)(a)), bits4_f32((sca.abs_f32)(a)));
        assert_eq!(bits4_f32((act.neg_f32)(a)), bits4_f32((sca.neg_f32)(a)));
        assert_eq!(
            bits4_f32((act.mul_add_nofma_f32)(a, b, c)),
            bits4_f32((sca.mul_add_nofma_f32)(a, b, c))
        );
        assert_eq!(
            bits4_f32((act.min_f32)(a, b)),
            bits4_f32((sca.min_f32)(a, b))
        );
        assert_eq!(
            bits4_f32((act.max_f32)(a, b)),
            bits4_f32((sca.max_f32)(a, b))
        );
        assert_eq!((act.bitmask_gt_f32)(a, b), (sca.bitmask_gt_f32)(a, b));
        assert_eq!((act.bitmask_lt_f32)(a, b), (sca.bitmask_lt_f32)(a, b));
        assert_eq!((act.bitmask_ge_f32)(a, b), (sca.bitmask_ge_f32)(a, b));
        assert_eq!((act.bitmask_le_f32)(a, b), (sca.bitmask_le_f32)(a, b));
        assert_eq!((act.sum4_f32)(a).to_bits(), (sca.sum4_f32)(a).to_bits());
        assert_eq!(
            (act.sap_xmax_expired_mask4_f32)(&a, c[0]),
            (sca.sap_xmax_expired_mask4_f32)(&a, c[0])
        );
    }

    let qnan = f32::from_bits(0x7FC0_0007);
    let a = [0.0_f32, -0.0, qnan, f32::NEG_INFINITY];
    let b = [-0.0_f32, 0.0, 1.0, qnan];
    assert_eq!(
        bits4_f32((act.min_f32)(a, b)),
        bits4_f32((sca.min_f32)(a, b))
    );
    assert_eq!(
        bits4_f32((act.max_f32)(a, b)),
        bits4_f32((sca.max_f32)(a, b))
    );
    assert_eq!((act.bitmask_gt_f32)(a, b), (sca.bitmask_gt_f32)(a, b));
    assert_eq_f32_or_both_nan((act.div_f32)(a, b), (sca.div_f32)(a, b), "div_f32");
}

#[test]
fn helpers_3d_transpose_and_slice_kernels_tail_lengths() {
    let act = wide4_ops();
    let sca = scalar_wide4_ops();

    // load3 / store3 zero-pad lane 3
    let v3 = F64x4::load3(&[1.5, -2.5, 3.25]);
    assert_eq!(v3.to_bits()[3], 0.0_f64.to_bits());
    let mut dst3 = [0.0_f64; 3];
    v3.store3(&mut dst3);
    assert_eq!(dst3, [1.5, -2.5, 3.25]);

    let vf3 = F32x4::load3(&[1.5, -2.5, 3.25]);
    assert_eq!(vf3.to_bits()[3], 0.0_f32.to_bits());
    let mut dstf3 = [0.0_f32; 3];
    vf3.store3(&mut dstf3);
    assert_eq!(dstf3, [1.5, -2.5, 3.25]);

    // load4x3_soa (exercises NEON vld3q on aarch64)
    let verts = [
        [1.0_f64, 2.0, 3.0],
        [4.0, 5.0, 6.0],
        [7.0, 8.0, 9.0],
        [10.0, 11.0, 12.0],
    ];
    let (ax, ay, az) = F64x4::load4x3_soa_with(&verts, act);
    let (sx, sy, sz) = F64x4::load4x3_soa_with(&verts, sca);
    assert_eq!(
        (ax.to_bits(), ay.to_bits(), az.to_bits()),
        (sx.to_bits(), sy.to_bits(), sz.to_bits())
    );

    let vertsf = [
        [1.0_f32, 2.0, 3.0],
        [4.0, 5.0, 6.0],
        [7.0, 8.0, 9.0],
        [10.0, 11.0, 12.0],
    ];
    let (afx, afy, afz) = F32x4::load4x3_soa_with(&vertsf, act);
    let (sfx, sfy, sfz) = F32x4::load4x3_soa_with(&vertsf, sca);
    assert_eq!(
        (afx.to_bits(), afy.to_bits(), afz.to_bits()),
        (sfx.to_bits(), sfy.to_bits(), sfz.to_bits())
    );

    // transpose4x4
    let m64 = [
        F64x4::new([0.0, 1.0, 2.0, 3.0]),
        F64x4::new([4.0, 5.0, 6.0, 7.0]),
        F64x4::new([8.0, 9.0, 10.0, 11.0]),
        F64x4::new([12.0, 13.0, 14.0, 15.0]),
    ];
    assert_eq!(
        F64x4::transpose4x4_with(m64, act),
        F64x4::transpose4x4_with(m64, sca)
    );
    let m32 = [
        F32x4::new([0.0, 1.0, 2.0, 3.0]),
        F32x4::new([4.0, 5.0, 6.0, 7.0]),
        F32x4::new([8.0, 9.0, 10.0, 11.0]),
        F32x4::new([12.0, 13.0, 14.0, 15.0]),
    ];
    assert_eq!(
        F32x4::transpose4x4_with(m32, act),
        F32x4::transpose4x4_with(m32, sca)
    );

    // Slice batch kernels across every tail length 0..=19
    let mut rng = SplitMix64::new(0x33_511C_E003);
    for len in 0..=19 {
        let src_a: Vec<f64> = (0..len).map(|_| rng.next_pos_f64()).collect();
        let src_b: Vec<f64> = (0..len).map(|_| rng.next_f64()).collect();
        let base: Vec<f64> = (0..len).map(|_| rng.next_f64()).collect();

        let (mut ta, mut ts) = (base.clone(), base.clone());
        (act.sub_scaled_f64)(&mut ta, &src_a, 1.375_291_8);
        (sca.sub_scaled_f64)(&mut ts, &src_a, 1.375_291_8);
        assert_eq!(
            ta.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            ts.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );

        let (mut pa, mut ps) = (base.clone(), base.clone());
        (act.sub_scaled_pair_f64)(&mut pa, &src_a, 0.712_3, &src_b, -1.918_4);
        (sca.sub_scaled_pair_f64)(&mut ps, &src_a, 0.712_3, &src_b, -1.918_4);
        assert_eq!(
            pa.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            ps.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );

        let (mut ra, mut rs) = (vec![0.0; len], vec![0.0; len]);
        (act.batch_recip_f64)(&src_a, &mut ra);
        (sca.batch_recip_f64)(&src_a, &mut rs);
        assert_eq!(
            ra.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            rs.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );

        let (mut qa, mut qs) = (vec![0.0; len], vec![0.0; len]);
        (act.batch_sqrt_f64)(&src_a, &mut qa);
        (sca.batch_sqrt_f64)(&src_a, &mut qs);
        assert_eq!(
            qa.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            qs.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
    }

    // Concise backend dispatch & roofline timing receipt (< 50 ms even in debug).
    let n = 1024;
    let src: Vec<f64> = (0..n).map(|i| (i as f64) * 0.25 + 1.0).collect();
    let mut dst_act = vec![10.0; n];
    let mut dst_sca = vec![10.0; n];
    let t0 = Instant::now();
    for _ in 0..200 {
        (sca.sub_scaled_f64)(&mut dst_sca, &src, 1.0e-4);
    }
    let dt_sca = t0.elapsed();
    let t1 = Instant::now();
    for _ in 0..200 {
        (act.sub_scaled_f64)(&mut dst_act, &src, 1.0e-4);
    }
    let dt_act = t1.elapsed();
    assert_eq!(
        dst_act.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        dst_sca.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );
    assert!(matches!(
        act.backend,
        Wide4Backend::Scalar
            | Wide4Backend::X86Avx
            | Wide4Backend::Aarch64Neon
            | Wide4Backend::WasmSimd128
    ));
    let _ = (dt_sca, dt_act);
}

#[test]
fn blas_sparsity_bitmask_matvec_mattvec_and_sqrmattd_zero_ulp_parity() {
    let act = wide4_ops();
    let sca = scalar_wide4_ops();
    let mut rng = SplitMix64::new(0x05_B1A5_F640);

    // 1. row_nonzero_group_mask_f64 across all tail/16-group boundaries including -0.0, inf, NaN.
    for nc in [0, 1, 2, 3, 4, 5, 7, 15, 16, 17, 19, 31, 32, 33, 63, 64, 65, 255, 256] {
        let mut row = vec![0.0_f64; nc];
        for (idx, slot) in row.iter_mut().enumerate() {
            let r = rng.next_u64() % 7;
            *slot = match r {
                0 => 0.0,
                1 => -0.0,
                2 => rng.next_f64(),
                _ => {
                    if idx % 17 == 0 {
                        -1.0e-12
                    } else {
                        0.0
                    }
                }
            };
        }
        if nc >= 5 {
            row[nc - 1] = f64::NAN;
            row[0] = -0.0;
        }
        let (gm_act, tm_act) = row_nonzero_group_mask_f64_with(&row, act);
        let (gm_sca, tm_sca) = row_nonzero_group_mask_f64_with(&row, sca);
        assert_eq!((gm_act, tm_act), (gm_sca, tm_sca), "nc={nc}");

        // Verify against brute-force reference definition.
        let mut exp_gm = 0_u64;
        for gb in 0..(nc / 4) {
            if row[(gb * 4)..(gb * 4 + 4)].iter().any(|&x| x != 0.0) {
                exp_gm |= 1_u64 << gb;
            }
        }
        let mut exp_tm = 0_u8;
        let g_end = nc & !3;
        for t in 0..(nc - g_end) {
            if row[g_end + t] != 0.0 {
                exp_tm |= 1_u8 << t;
            }
        }
        assert_eq!((gm_act, tm_act), (exp_gm, exp_tm), "ref mismatch nc={nc}");
    }

    // 2. mul_mat_vec_block_f64 & mul_mat_t_vec_strip_f64: 0-ULP scalar vs active + accuracy vs f64 oracle.
    for &(rows, cols) in &[
        (0, 0),
        (1, 1),
        (3, 2),
        (4, 3),
        (5, 4),
        (8, 7),
        (9, 13),
        (15, 33),
        (17, 35),
        (23, 36),
        (135, 37),
        (140, 68),
    ] {
        let mut mat = vec![0.0_f64; rows * cols];
        for v in &mut mat {
            if rng.next_u64() % 3 == 0 {
                *v = rng.next_f64() * 0.1;
            }
        }
        let vx: Vec<f64> = (0..cols).map(|_| rng.next_f64() * 0.1).collect();
        let vy: Vec<f64> = (0..rows)
            .map(|k| if k % 3 == 0 { 0.0 } else { rng.next_f64() * 0.1 })
            .collect();

        let (mut y_act, mut y_sca) = (vec![0.0; rows], vec![0.0; rows]);
        mul_mat_vec_block_f64_with(&mat, rows, cols, &vx, &mut y_act, act);
        mul_mat_vec_block_f64_with(&mat, rows, cols, &vx, &mut y_sca, sca);
        for r in 0..rows {
            assert_eq!(y_act[r].to_bits(), y_sca[r].to_bits(), "MatVec {rows}x{cols} r={r}");
            let single = dot4_nofma_f64_with(&mat[(r * cols)..((r + 1) * cols)], &vx, act);
            assert_eq!(y_act[r].to_bits(), single.to_bits(), "MatVec vs dot4 r={r}");
            let naive: f64 = mat[(r * cols)..((r + 1) * cols)]
                .iter()
                .zip(vx.iter())
                .map(|(a, b)| a * b)
                .sum();
            assert!((y_act[r] - naive).abs() <= 1.0e-11, "MatVec accuracy r={r}");
        }

        let (mut xt_act, mut xt_sca) = (vec![9.0; cols], vec![9.0; cols]);
        mul_mat_t_vec_strip_f64_with(&mat, rows, cols, &vy, &mut xt_act, act);
        mul_mat_t_vec_strip_f64_with(&mat, rows, cols, &vy, &mut xt_sca, sca);
        for c in 0..cols {
            assert_eq!(xt_act[c].to_bits(), xt_sca[c].to_bits(), "MatTVec {rows}x{cols} c={c}");
            let mut naive = 0.0_f64;
            for r in 0..rows {
                naive += mat[r * cols + c] * vy[r];
            }
            assert!((xt_act[c] - naive).abs() <= 1.0e-11, "MatTVec accuracy c={c}");
        }
    }

    // 3. sqr_mat_td_tile4_f64 across small, unaligned, sparse, 64+ row batches, and >256 fallback.
    for &(rows, cols) in &[
        (0, 4),
        (1, 3),
        (5, 4),
        (12, 7),
        (70, 19),
        (80, 36),
        (24, 65),
        (6, 260),
    ] {
        let mut mat = vec![0.0_f64; rows * cols];
        // Realistic Jacobian sparsity: each row touches 1–3 column blocks.
        for r in 0..rows {
            let b0 = (rng.next_u64() as usize) % cols.max(1);
            let b1 = (rng.next_u64() as usize) % cols.max(1);
            for offset in 0..4 {
                if b0 + offset < cols {
                    mat[r * cols + b0 + offset] = rng.next_f64() * 0.05;
                }
                if b1 + offset < cols {
                    mat[r * cols + b1 + offset] = rng.next_f64() * 0.05;
                }
            }
        }
        let diag: Vec<f64> = (0..rows)
            .map(|r| if r % 4 == 0 { 0.0 } else { (rng.next_f64().abs() + 0.1) * 0.25 })
            .collect();

        for &fill_upper in &[false, true] {
            for &use_diag in &[false, true] {
                let d_opt = use_diag.then_some(diag.as_slice());
                let (mut o_act, mut o_sca) = (vec![1.0; cols * cols], vec![1.0; cols * cols]);
                sqr_mat_td_tile4_f64_with(&mat, d_opt, rows, cols, fill_upper, &mut o_act, act);
                sqr_mat_td_tile4_f64_with(&mat, d_opt, rows, cols, fill_upper, &mut o_sca, sca);
                for idx in 0..(cols * cols) {
                    assert_eq!(
                        o_act[idx].to_bits(),
                        o_sca[idx].to_bits(),
                        "sqrMatTD {rows}x{cols} upper={fill_upper} diag={use_diag} idx={idx}"
                    );
                }
                for r in 0..cols {
                    for c in 0..cols {
                        if !fill_upper && c > r {
                            assert_eq!(o_act[r * cols + c].to_bits(), 0.0_f64.to_bits());
                        } else {
                            let mut ref_v = 0.0_f64;
                            for k in 0..rows {
                                let dk = d_opt.map_or(1.0, |d| d[k]);
                                ref_v += dk * mat[k * cols + r] * mat[k * cols + c];
                            }
                            assert!(
                                (o_act[r * cols + c] - ref_v).abs() <= 1.0e-11,
                                "sqrMatTD ref {rows}x{cols} ({r},{c}): got {}, ref {ref_v}",
                                o_act[r * cols + c]
                            );
                        }
                    }
                }
            }
        }
    }
}
