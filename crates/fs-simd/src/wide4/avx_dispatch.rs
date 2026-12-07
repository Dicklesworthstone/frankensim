//! One-shot x86-64 AVX dispatch capsule for [`super::Wide4Ops`].
//! Registered in `unsafe-capsules.json`; see `SAFETY.md` beside this file.
//!
//! All unchecked thunks stay module-private and are returned only after
//! `is_x86_feature_detected!("avx")` succeeds on the running CPU.
#![allow(unsafe_code)]

use super::{
    Wide4Backend, Wide4Ops, avx_batch, avx_f32, avx_f64, load4x3_soa_f32_scalar,
    load4x3_soa_f64_scalar,
};

/// Return the AVX [`Wide4Ops`] table when the host supports AVX (no AVX2/FMA required).
pub(crate) fn select_avx_ops() -> Option<Wide4Ops> {
    if !avx_f64::has_avx() {
        return None;
    }
    Some(Wide4Ops {
        backend: Wide4Backend::X86Avx,
        add_f64,
        sub_f64,
        mul_f64,
        div_f64,
        sqrt_f64,
        abs_f64,
        neg_f64,
        mul_add_nofma_f64,
        min_f64,
        max_f64,
        bitmask_gt_f64,
        bitmask_lt_f64,
        bitmask_ge_f64,
        bitmask_le_f64,
        sum4_f64,
        load4x3_soa_f64: load4x3_soa_f64_scalar,
        transpose4x4_f64,
        dot4_soa3_f64,
        sap_yz_overlap_mask4_f64,
        sub_scaled_f64,
        sub_scaled_pair_f64,
        batch_recip_f64,
        batch_sqrt_f64,
        add_f32,
        sub_f32,
        mul_f32,
        div_f32,
        sqrt_f32,
        abs_f32,
        neg_f32,
        mul_add_nofma_f32,
        min_f32,
        max_f32,
        bitmask_gt_f32,
        bitmask_lt_f32,
        bitmask_ge_f32,
        bitmask_le_f32,
        sum4_f32,
        load4x3_soa_f32: load4x3_soa_f32_scalar,
        transpose4x4_f32,
        sap_xmax_expired_mask4_f32,
    })
}

fn add_f64(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    unsafe { avx_f64::add(a, b) }
}
fn sub_f64(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    unsafe { avx_f64::sub(a, b) }
}
fn mul_f64(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    unsafe { avx_f64::mul(a, b) }
}
fn div_f64(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    unsafe { avx_f64::div(a, b) }
}
fn sqrt_f64(a: [f64; 4]) -> [f64; 4] {
    unsafe { avx_f64::sqrt(a) }
}
fn abs_f64(a: [f64; 4]) -> [f64; 4] {
    unsafe { avx_f64::abs(a) }
}
fn neg_f64(a: [f64; 4]) -> [f64; 4] {
    unsafe { avx_f64::neg(a) }
}
fn mul_add_nofma_f64(a: [f64; 4], b: [f64; 4], c: [f64; 4]) -> [f64; 4] {
    unsafe { avx_f64::mul_add_nofma(a, b, c) }
}
fn min_f64(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    unsafe { avx_f64::min(a, b) }
}
fn max_f64(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    unsafe { avx_f64::max(a, b) }
}
fn bitmask_gt_f64(a: [f64; 4], b: [f64; 4]) -> u8 {
    unsafe { avx_f64::bitmask_gt(a, b) }
}
fn bitmask_lt_f64(a: [f64; 4], b: [f64; 4]) -> u8 {
    unsafe { avx_f64::bitmask_lt(a, b) }
}
fn bitmask_ge_f64(a: [f64; 4], b: [f64; 4]) -> u8 {
    unsafe { avx_f64::bitmask_ge(a, b) }
}
fn bitmask_le_f64(a: [f64; 4], b: [f64; 4]) -> u8 {
    unsafe { avx_f64::bitmask_le(a, b) }
}
fn sum4_f64(v: [f64; 4]) -> f64 {
    unsafe { avx_f64::sum4(v) }
}
fn transpose4x4_f64(r: [[f64; 4]; 4]) -> [[f64; 4]; 4] {
    unsafe { avx_f64::transpose4x4(r) }
}
fn dot4_soa3_f64(dir: [f64; 3], xs: &[f64; 4], ys: &[f64; 4], zs: &[f64; 4]) -> [f64; 4] {
    unsafe { avx_batch::dot4_soa3(dir, xs, ys, zs) }
}
#[allow(clippy::too_many_arguments)]
fn sap_yz_overlap_mask4_f64(
    ymin: &[f64; 4],
    ymax: &[f64; 4],
    zmin: &[f64; 4],
    zmax: &[f64; 4],
    y2_min: f64,
    y2_max: f64,
    z2_min: f64,
    z2_max: f64,
) -> u8 {
    unsafe {
        avx_batch::sap_yz_overlap_mask4(ymin, ymax, zmin, zmax, y2_min, y2_max, z2_min, z2_max)
    }
}
fn sub_scaled_f64(target: &mut [f64], source: &[f64], scale: f64) {
    assert_eq!(target.len(), source.len(), "sub_scaled_f64 length mismatch");
    unsafe { avx_batch::sub_scaled(target, source, scale) };
}
fn sub_scaled_pair_f64(
    target: &mut [f64],
    src_a: &[f64],
    scale_a: f64,
    src_b: &[f64],
    scale_b: f64,
) {
    assert_eq!(
        target.len(),
        src_a.len(),
        "sub_scaled_pair_f64 src_a length mismatch"
    );
    assert_eq!(
        target.len(),
        src_b.len(),
        "sub_scaled_pair_f64 src_b length mismatch"
    );
    unsafe { avx_batch::sub_scaled_pair(target, src_a, scale_a, src_b, scale_b) };
}
fn batch_recip_f64(src: &[f64], dst: &mut [f64]) {
    assert_eq!(src.len(), dst.len(), "batch_recip_f64 length mismatch");
    unsafe { avx_batch::batch_recip(src, dst) };
}
fn batch_sqrt_f64(src: &[f64], dst: &mut [f64]) {
    assert_eq!(src.len(), dst.len(), "batch_sqrt_f64 length mismatch");
    unsafe { avx_batch::batch_sqrt(src, dst) };
}

fn add_f32(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    unsafe { avx_f32::add(a, b) }
}
fn sub_f32(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    unsafe { avx_f32::sub(a, b) }
}
fn mul_f32(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    unsafe { avx_f32::mul(a, b) }
}
fn div_f32(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    unsafe { avx_f32::div(a, b) }
}
fn sqrt_f32(a: [f32; 4]) -> [f32; 4] {
    unsafe { avx_f32::sqrt(a) }
}
fn abs_f32(a: [f32; 4]) -> [f32; 4] {
    unsafe { avx_f32::abs(a) }
}
fn neg_f32(a: [f32; 4]) -> [f32; 4] {
    unsafe { avx_f32::neg(a) }
}
fn mul_add_nofma_f32(a: [f32; 4], b: [f32; 4], c: [f32; 4]) -> [f32; 4] {
    unsafe { avx_f32::mul_add_nofma(a, b, c) }
}
fn min_f32(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    unsafe { avx_f32::min(a, b) }
}
fn max_f32(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    unsafe { avx_f32::max(a, b) }
}
fn bitmask_gt_f32(a: [f32; 4], b: [f32; 4]) -> u8 {
    unsafe { avx_f32::bitmask_gt(a, b) }
}
fn bitmask_lt_f32(a: [f32; 4], b: [f32; 4]) -> u8 {
    unsafe { avx_f32::bitmask_lt(a, b) }
}
fn bitmask_ge_f32(a: [f32; 4], b: [f32; 4]) -> u8 {
    unsafe { avx_f32::bitmask_ge(a, b) }
}
fn bitmask_le_f32(a: [f32; 4], b: [f32; 4]) -> u8 {
    unsafe { avx_f32::bitmask_le(a, b) }
}
fn sum4_f32(v: [f32; 4]) -> f32 {
    unsafe { avx_f32::sum4(v) }
}
fn transpose4x4_f32(r: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
    unsafe { avx_f32::transpose4x4(r) }
}
fn sap_xmax_expired_mask4_f32(xmax: &[f32; 4], x2_min: f32) -> u8 {
    unsafe { avx_f32::sap_xmax_expired_mask4(xmax, x2_min) }
}
