//! Deterministic FMA-off 4-wide SIMD façades (`F64x4`, `F32x4`) and batch
//! robotics kernels (`TreeSparseFactor`, `HullEdgeBlocks4`, SAP broad phase,
//! and elliptic friction cones).
//!
//! ## Bitwise determinism contract
//! - **FMA is strictly OFF**: `mul_add_nofma(a, b, c)` always evaluates
//!   `(a * b) + c` (two IEEE-754 roundings) on every backend — no hardware
//!   fused multiply-add is ever invoked.
//! - **Fixed reduction tree**: `sum4(v)` always evaluates
//!   `(v[0] + v[2]) + (v[1] + v[3])`; `add_seq4(acc, v)` always evaluates
//!   `(((acc + v[0]) + v[1]) + v[2]) + v[3]`.
//! - **Exact `min`/`max` semantics across `-0.0` and `NaN`**: `min(a, b)` is
//!   `if a < b { a } else { b }` and `max(a, b)` is `if a > b { a } else { b }`
//!   using ordered-quiet comparisons and bitwise select, matching `to_bits()`
//!   across `x86_64` AVX (no AVX2 required), `aarch64` NEON, `wasm32`
//!   `simd128`, and scalar reference.
//! - **One-shot dispatch**: [`wide4_ops`] resolves the host backend exactly
//!   once in a [`OnceLock`]; [`scalar_wide4_ops`] exposes the pure-Rust scalar
//!   reference directly for cross-backend bitwise verification.

use std::sync::OnceLock;

#[cfg(all(target_arch = "x86_64", not(miri)))]
mod avx_batch;
#[cfg(all(target_arch = "x86_64", not(miri)))]
mod avx_dispatch;
#[cfg(all(target_arch = "x86_64", not(miri)))]
mod avx_f32;
#[cfg(all(target_arch = "x86_64", not(miri)))]
mod avx_f64;

#[cfg(all(target_arch = "aarch64", not(miri)))]
mod neon_f32;
#[cfg(all(target_arch = "aarch64", not(miri)))]
mod neon_f64;

#[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
mod wasm_f32;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
mod wasm_f64;

/// Active 4-wide FMA-off SIMD backend label.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Wide4Backend {
    /// Pure-Rust scalar reference (always available, used under Miri).
    Scalar,
    /// `x86_64` AVX (`__m256d` + `__m128`, no AVX2, no FMA).
    X86Avx,
    /// `aarch64` NEON (`2 x float64x2_t` + `float32x4_t`, incl. `vld3q`, no FMA).
    Aarch64Neon,
    /// `wasm32` `simd128` (`2 x f64x2` + `f32x4`, no FMA).
    WasmSimd128,
}

/// Binary 4-lane `f64` operation signature.
pub type BinF64x4 = fn([f64; 4], [f64; 4]) -> [f64; 4];
/// Unary 4-lane `f64` operation signature.
pub type UnF64x4 = fn([f64; 4]) -> [f64; 4];
/// Binary 4-lane `f64` comparison mask (`u8` low 4 bits).
pub type CmpMaskF64x4 = fn([f64; 4], [f64; 4]) -> u8;
/// Binary 4-lane `f32` operation signature.
pub type BinF32x4 = fn([f32; 4], [f32; 4]) -> [f32; 4];
/// Unary 4-lane `f32` operation signature.
pub type UnF32x4 = fn([f32; 4]) -> [f32; 4];
/// Binary 4-lane `f32` comparison mask (`u8` low 4 bits).
pub type CmpMaskF32x4 = fn([f32; 4], [f32; 4]) -> u8;

/// SAP 4-wide Y/Z interval overlap mask function signature.
pub type SapYzOverlapFn = fn(&[f64; 4], &[f64; 4], &[f64; 4], &[f64; 4], f64, f64, f64, f64) -> u8;

/// Process-wide FMA-off 4-wide SIMD dispatch table resolved once via [`OnceLock`].
#[derive(Clone, Copy)]
pub struct Wide4Ops {
    /// Selected ISA backend.
    pub backend: Wide4Backend,
    /// Lane-wise `a + b` (`f64`).
    pub add_f64: BinF64x4,
    /// Lane-wise `a - b` (`f64`).
    pub sub_f64: BinF64x4,
    /// Lane-wise `a * b` (`f64`).
    pub mul_f64: BinF64x4,
    /// Lane-wise `a / b` (`f64`).
    pub div_f64: BinF64x4,
    /// Lane-wise `sqrt(a)` (`f64`).
    pub sqrt_f64: UnF64x4,
    /// Lane-wise `|a|` clearing sign bit (`f64`).
    pub abs_f64: UnF64x4,
    /// Lane-wise `-a` flipping sign bit (`f64`).
    pub neg_f64: UnF64x4,
    /// Lane-wise unfused `(a * b) + c` (`f64`).
    pub mul_add_nofma_f64: fn([f64; 4], [f64; 4], [f64; 4]) -> [f64; 4],
    /// Lane-wise `if a < b { a } else { b }` (`f64`).
    pub min_f64: BinF64x4,
    /// Lane-wise `if a > b { a } else { b }` (`f64`).
    pub max_f64: BinF64x4,
    /// Ordered quiet `a > b` 4-bit mask (`f64`).
    pub bitmask_gt_f64: CmpMaskF64x4,
    /// Ordered quiet `a < b` 4-bit mask (`f64`).
    pub bitmask_lt_f64: CmpMaskF64x4,
    /// Ordered quiet `a >= b` 4-bit mask (`f64`).
    pub bitmask_ge_f64: CmpMaskF64x4,
    /// Ordered quiet `a <= b` 4-bit mask (`f64`).
    pub bitmask_le_f64: CmpMaskF64x4,
    /// Fixed reduction tree `(v[0] + v[2]) + (v[1] + v[3])` (`f64`).
    pub sum4_f64: fn([f64; 4]) -> f64,
    /// 4x3 AoS-to-SoA vertex deinterleave (`f64`).
    pub load4x3_soa_f64: fn(&[[f64; 3]; 4]) -> ([f64; 4], [f64; 4], [f64; 4]),
    /// 4x4 matrix transpose (`f64`).
    pub transpose4x4_f64: fn([[f64; 4]; 4]) -> [[f64; 4]; 4],
    /// 4-wide SoA 3D dot product `((dx*x) + (dy*y)) + (dz*z)` (FMA-off).
    pub dot4_soa3_f64: fn([f64; 3], &[f64; 4], &[f64; 4], &[f64; 4]) -> [f64; 4],
    /// 4-wide SAP Y/Z interval overlap mask (`1` = overlaps, exact on `NaN`).
    pub sap_yz_overlap_mask4_f64: SapYzOverlapFn,
    /// In-place `target[i] -= source[i] * scale` (FMA-off).
    pub sub_scaled_f64: fn(&mut [f64], &[f64], f64),
    /// In-place `target[i] = (target[i] - a[i] * sa) - b[i] * sb` (FMA-off).
    pub sub_scaled_pair_f64: fn(&mut [f64], &[f64], f64, &[f64], f64),
    /// Batch reciprocal `dst[i] = 1.0 / src[i]`.
    pub batch_recip_f64: fn(&[f64], &mut [f64]),
    /// Batch square root `dst[i] = src[i].sqrt()`.
    pub batch_sqrt_f64: fn(&[f64], &mut [f64]),
    /// Lane-wise `a + b` (`f32`).
    pub add_f32: BinF32x4,
    /// Lane-wise `a - b` (`f32`).
    pub sub_f32: BinF32x4,
    /// Lane-wise `a * b` (`f32`).
    pub mul_f32: BinF32x4,
    /// Lane-wise `a / b` (`f32`).
    pub div_f32: BinF32x4,
    /// Lane-wise `sqrt(a)` (`f32`).
    pub sqrt_f32: UnF32x4,
    /// Lane-wise `|a|` clearing sign bit (`f32`).
    pub abs_f32: UnF32x4,
    /// Lane-wise `-a` flipping sign bit (`f32`).
    pub neg_f32: UnF32x4,
    /// Lane-wise unfused `(a * b) + c` (`f32`).
    pub mul_add_nofma_f32: fn([f32; 4], [f32; 4], [f32; 4]) -> [f32; 4],
    /// Lane-wise `if a < b { a } else { b }` (`f32`).
    pub min_f32: BinF32x4,
    /// Lane-wise `if a > b { a } else { b }` (`f32`).
    pub max_f32: BinF32x4,
    /// Ordered quiet `a > b` 4-bit mask (`f32`).
    pub bitmask_gt_f32: CmpMaskF32x4,
    /// Ordered quiet `a < b` 4-bit mask (`f32`).
    pub bitmask_lt_f32: CmpMaskF32x4,
    /// Ordered quiet `a >= b` 4-bit mask (`f32`).
    pub bitmask_ge_f32: CmpMaskF32x4,
    /// Ordered quiet `a <= b` 4-bit mask (`f32`).
    pub bitmask_le_f32: CmpMaskF32x4,
    /// Fixed reduction tree `(v[0] + v[2]) + (v[1] + v[3])` (`f32`).
    pub sum4_f32: fn([f32; 4]) -> f32,
    /// 4x3 AoS-to-SoA vertex deinterleave (`f32`).
    pub load4x3_soa_f32: fn(&[[f32; 3]; 4]) -> ([f32; 4], [f32; 4], [f32; 4]),
    /// 4x4 matrix transpose (`f32`).
    pub transpose4x4_f32: fn([[f32; 4]; 4]) -> [[f32; 4]; 4],
    /// 4-wide SAP sweep-axis expiry mask (`1` iff `xmax[k] < x2_min`).
    pub sap_xmax_expired_mask4_f32: fn(&[f32; 4], f32) -> u8,
}

impl core::fmt::Debug for Wide4Ops {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Wide4Ops")
            .field("backend", &self.backend)
            .finish_non_exhaustive()
    }
}

static WIDE4_OPS: OnceLock<Wide4Ops> = OnceLock::new();

/// Return the process-wide 4-wide FMA-off SIMD dispatch table (resolved once).
#[inline]
#[must_use]
pub fn wide4_ops() -> &'static Wide4Ops {
    WIDE4_OPS.get_or_init(build_wide4_ops)
}

/// Return the pure-Rust scalar reference [`Wide4Ops`] table for bitwise parity checks.
#[inline]
#[must_use]
pub const fn scalar_wide4_ops() -> &'static Wide4Ops {
    &SCALAR_WIDE4_OPS
}

fn build_wide4_ops() -> Wide4Ops {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if let Some(table) = avx_dispatch::select_avx_ops() {
            return table;
        }
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        return Wide4Ops {
            backend: Wide4Backend::Aarch64Neon,
            add_f64: neon_f64::add,
            sub_f64: neon_f64::sub,
            mul_f64: neon_f64::mul,
            div_f64: neon_f64::div,
            sqrt_f64: neon_f64::sqrt,
            abs_f64: neon_f64::abs,
            neg_f64: neon_f64::neg,
            mul_add_nofma_f64: neon_f64::mul_add_nofma,
            min_f64: neon_f64::min,
            max_f64: neon_f64::max,
            bitmask_gt_f64: neon_f64::bitmask_gt,
            bitmask_lt_f64: neon_f64::bitmask_lt,
            bitmask_ge_f64: neon_f64::bitmask_ge,
            bitmask_le_f64: neon_f64::bitmask_le,
            sum4_f64: neon_f64::sum4,
            load4x3_soa_f64: neon_f64::load4x3_soa,
            transpose4x4_f64: neon_f64::transpose4x4,
            dot4_soa3_f64: neon_f64::dot4_soa3,
            sap_yz_overlap_mask4_f64: neon_f64::sap_yz_overlap_mask4,
            sub_scaled_f64: neon_sub_scaled_checked,
            sub_scaled_pair_f64: neon_sub_scaled_pair_checked,
            batch_recip_f64: neon_batch_recip_checked,
            batch_sqrt_f64: neon_batch_sqrt_checked,
            add_f32: neon_f32::add,
            sub_f32: neon_f32::sub,
            mul_f32: neon_f32::mul,
            div_f32: neon_f32::div,
            sqrt_f32: neon_f32::sqrt,
            abs_f32: neon_f32::abs,
            neg_f32: neon_f32::neg,
            mul_add_nofma_f32: neon_f32::mul_add_nofma,
            min_f32: neon_f32::min,
            max_f32: neon_f32::max,
            bitmask_gt_f32: neon_f32::bitmask_gt,
            bitmask_lt_f32: neon_f32::bitmask_lt,
            bitmask_ge_f32: neon_f32::bitmask_ge,
            bitmask_le_f32: neon_f32::bitmask_le,
            sum4_f32: neon_f32::sum4,
            load4x3_soa_f32: neon_f32::load4x3_soa,
            transpose4x4_f32: neon_f32::transpose4x4,
            sap_xmax_expired_mask4_f32: neon_f32::sap_xmax_expired_mask4,
        };
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
    {
        return Wide4Ops {
            backend: Wide4Backend::WasmSimd128,
            add_f64: wasm_f64::add,
            sub_f64: wasm_f64::sub,
            mul_f64: wasm_f64::mul,
            div_f64: wasm_f64::div,
            sqrt_f64: wasm_f64::sqrt,
            abs_f64: wasm_f64::abs,
            neg_f64: wasm_f64::neg,
            mul_add_nofma_f64: wasm_f64::mul_add_nofma,
            min_f64: wasm_f64::min,
            max_f64: wasm_f64::max,
            bitmask_gt_f64: wasm_f64::bitmask_gt,
            bitmask_lt_f64: wasm_f64::bitmask_lt,
            bitmask_ge_f64: wasm_f64::bitmask_ge,
            bitmask_le_f64: wasm_f64::bitmask_le,
            sum4_f64: wasm_f64::sum4,
            load4x3_soa_f64: load4x3_soa_f64_scalar,
            transpose4x4_f64: wasm_f64::transpose4x4,
            dot4_soa3_f64: wasm_f64::dot4_soa3,
            sap_yz_overlap_mask4_f64: wasm_f64::sap_yz_overlap_mask4,
            sub_scaled_f64: wasm_sub_scaled_checked,
            sub_scaled_pair_f64: wasm_sub_scaled_pair_checked,
            batch_recip_f64: wasm_batch_recip_checked,
            batch_sqrt_f64: wasm_batch_sqrt_checked,
            add_f32: wasm_f32::add,
            sub_f32: wasm_f32::sub,
            mul_f32: wasm_f32::mul,
            div_f32: wasm_f32::div,
            sqrt_f32: wasm_f32::sqrt,
            abs_f32: wasm_f32::abs,
            neg_f32: wasm_f32::neg,
            mul_add_nofma_f32: wasm_f32::mul_add_nofma,
            min_f32: wasm_f32::min,
            max_f32: wasm_f32::max,
            bitmask_gt_f32: wasm_f32::bitmask_gt,
            bitmask_lt_f32: wasm_f32::bitmask_lt,
            bitmask_ge_f32: wasm_f32::bitmask_ge,
            bitmask_le_f32: wasm_f32::bitmask_le,
            sum4_f32: wasm_f32::sum4,
            load4x3_soa_f32: load4x3_soa_f32_scalar,
            transpose4x4_f32: wasm_f32::transpose4x4,
            sap_xmax_expired_mask4_f32: wasm_f32::sap_xmax_expired_mask4,
        };
    }
    #[allow(unreachable_code)]
    SCALAR_WIDE4_OPS
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
fn neon_sub_scaled_checked(target: &mut [f64], source: &[f64], scale: f64) {
    assert_eq!(target.len(), source.len(), "sub_scaled_f64 length mismatch");
    neon_f64::sub_scaled(target, source, scale);
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
fn neon_sub_scaled_pair_checked(
    target: &mut [f64],
    src_a: &[f64],
    scale_a: f64,
    src_b: &[f64],
    scale_b: f64,
) {
    assert_eq!(
        target.len(),
        src_a.len(),
        "sub_scaled_pair_f64 src_a mismatch"
    );
    assert_eq!(
        target.len(),
        src_b.len(),
        "sub_scaled_pair_f64 src_b mismatch"
    );
    neon_f64::sub_scaled_pair(target, src_a, scale_a, src_b, scale_b);
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
fn neon_batch_recip_checked(src: &[f64], dst: &mut [f64]) {
    assert_eq!(src.len(), dst.len(), "batch_recip_f64 length mismatch");
    neon_f64::batch_recip(src, dst);
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
fn neon_batch_sqrt_checked(src: &[f64], dst: &mut [f64]) {
    assert_eq!(src.len(), dst.len(), "batch_sqrt_f64 length mismatch");
    neon_f64::batch_sqrt(src, dst);
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
fn wasm_sub_scaled_checked(target: &mut [f64], source: &[f64], scale: f64) {
    assert_eq!(target.len(), source.len(), "sub_scaled_f64 length mismatch");
    wasm_f64::sub_scaled(target, source, scale);
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
fn wasm_sub_scaled_pair_checked(
    target: &mut [f64],
    src_a: &[f64],
    scale_a: f64,
    src_b: &[f64],
    scale_b: f64,
) {
    assert_eq!(
        target.len(),
        src_a.len(),
        "sub_scaled_pair_f64 src_a mismatch"
    );
    assert_eq!(
        target.len(),
        src_b.len(),
        "sub_scaled_pair_f64 src_b mismatch"
    );
    wasm_f64::sub_scaled_pair(target, src_a, scale_a, src_b, scale_b);
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
fn wasm_batch_recip_checked(src: &[f64], dst: &mut [f64]) {
    assert_eq!(src.len(), dst.len(), "batch_recip_f64 length mismatch");
    wasm_f64::batch_recip(src, dst);
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
fn wasm_batch_sqrt_checked(src: &[f64], dst: &mut [f64]) {
    assert_eq!(src.len(), dst.len(), "batch_sqrt_f64 length mismatch");
    wasm_f64::batch_sqrt(src, dst);
}

/// Portable deterministic FMA-off 4-lane `f64` vector façade.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[repr(C, align(32))]
pub struct F64x4(pub [f64; 4]);

impl F64x4 {
    /// All-zeros vector (`[+0.0; 4]`).
    pub const ZERO: Self = Self([0.0; 4]);

    /// Construct from four lanes.
    #[inline]
    #[must_use]
    pub const fn new(lanes: [f64; 4]) -> Self {
        Self(lanes)
    }

    /// Broadcast a single scalar across all 4 lanes.
    #[inline]
    #[must_use]
    pub const fn splat(v: f64) -> Self {
        Self([v, v, v, v])
    }

    /// Load 4 contiguous `f64` lanes.
    #[inline]
    #[must_use]
    pub const fn load(src: &[f64; 4]) -> Self {
        Self(*src)
    }

    /// Store 4 lanes into a contiguous array.
    #[inline]
    pub const fn store(self, dst: &mut [f64; 4]) {
        *dst = self.0;
    }

    /// Load a 3D vector into lanes `0..3` with lane 3 zero-padded (`+0.0`).
    #[inline]
    #[must_use]
    pub const fn load3(src: &[f64; 3]) -> Self {
        Self([src[0], src[1], src[2], 0.0])
    }

    /// Store lanes `0..3` into a 3D array (discarding lane 3).
    #[inline]
    pub const fn store3(self, dst: &mut [f64; 3]) {
        dst[0] = self.0[0];
        dst[1] = self.0[1];
        dst[2] = self.0[2];
    }

    /// Extract underlying `[f64; 4]` lanes.
    #[inline]
    #[must_use]
    pub const fn to_array(self) -> [f64; 4] {
        self.0
    }

    /// Exact IEEE-754 bit patterns of all 4 lanes.
    #[inline]
    #[must_use]
    pub const fn to_bits(self) -> [u64; 4] {
        [
            self.0[0].to_bits(),
            self.0[1].to_bits(),
            self.0[2].to_bits(),
            self.0[3].to_bits(),
        ]
    }

    /// Deinterleave four 3D AoS vertices into `(xs, ys, zs)` SoA vectors.
    #[inline]
    #[must_use]
    pub fn load4x3_soa(verts: &[[f64; 3]; 4]) -> (Self, Self, Self) {
        Self::load4x3_soa_with(verts, wide4_ops())
    }

    /// Deinterleave four 3D AoS vertices using an explicit [`Wide4Ops`] table.
    #[inline]
    #[must_use]
    pub fn load4x3_soa_with(verts: &[[f64; 3]; 4], ops: &Wide4Ops) -> (Self, Self, Self) {
        let (x, y, z) = (ops.load4x3_soa_f64)(verts);
        (Self(x), Self(y), Self(z))
    }

    /// Transpose a 4x4 matrix stored as 4 row vectors.
    #[inline]
    #[must_use]
    pub fn transpose4x4(rows: [Self; 4]) -> [Self; 4] {
        Self::transpose4x4_with(rows, wide4_ops())
    }

    /// Transpose a 4x4 matrix using an explicit [`Wide4Ops`] table.
    #[inline]
    #[must_use]
    pub fn transpose4x4_with(rows: [Self; 4], ops: &Wide4Ops) -> [Self; 4] {
        let t = (ops.transpose4x4_f64)([rows[0].0, rows[1].0, rows[2].0, rows[3].0]);
        [Self(t[0]), Self(t[1]), Self(t[2]), Self(t[3])]
    }

    /// Lane-wise `self + rhs`.
    #[inline]
    #[must_use]
    pub fn add(self, rhs: Self) -> Self {
        Self((wide4_ops().add_f64)(self.0, rhs.0))
    }

    /// Lane-wise `self - rhs`.
    #[inline]
    #[must_use]
    pub fn sub(self, rhs: Self) -> Self {
        Self((wide4_ops().sub_f64)(self.0, rhs.0))
    }

    /// Lane-wise `self * rhs`.
    #[inline]
    #[must_use]
    pub fn mul(self, rhs: Self) -> Self {
        Self((wide4_ops().mul_f64)(self.0, rhs.0))
    }

    /// Lane-wise `self / rhs`.
    #[inline]
    #[must_use]
    pub fn div(self, rhs: Self) -> Self {
        Self((wide4_ops().div_f64)(self.0, rhs.0))
    }

    /// Lane-wise `sqrt(self)`.
    #[inline]
    #[must_use]
    pub fn sqrt(self) -> Self {
        Self((wide4_ops().sqrt_f64)(self.0))
    }

    /// Lane-wise `|self|` (clears sign bit).
    #[inline]
    #[must_use]
    pub fn abs(self) -> Self {
        Self((wide4_ops().abs_f64)(self.0))
    }

    /// Lane-wise `-self` (flips sign bit).
    #[inline]
    #[must_use]
    pub fn neg(self) -> Self {
        Self((wide4_ops().neg_f64)(self.0))
    }

    /// Strictly unfused `(self * b) + c` (FMA OFF).
    #[inline]
    #[must_use]
    pub fn mul_add_nofma(self, b: Self, c: Self) -> Self {
        Self((wide4_ops().mul_add_nofma_f64)(self.0, b.0, c.0))
    }

    /// Strictly unfused `(self * b) + c` using an explicit [`Wide4Ops`] table.
    #[inline]
    #[must_use]
    pub fn mul_add_nofma_with(self, b: Self, c: Self, ops: &Wide4Ops) -> Self {
        Self((ops.mul_add_nofma_f64)(self.0, b.0, c.0))
    }

    /// Lane-wise `if self < rhs { self } else { rhs }` (bit-exact across `-0.0`/`NaN`).
    #[inline]
    #[must_use]
    pub fn min(self, rhs: Self) -> Self {
        Self((wide4_ops().min_f64)(self.0, rhs.0))
    }

    /// Lane-wise `if self > rhs { self } else { rhs }` (bit-exact across `-0.0`/`NaN`).
    #[inline]
    #[must_use]
    pub fn max(self, rhs: Self) -> Self {
        Self((wide4_ops().max_f64)(self.0, rhs.0))
    }

    /// Ordered quiet `self > rhs` lane mask (`u64::MAX` if true, `0` otherwise).
    #[inline]
    #[must_use]
    pub fn cmpgt(self, rhs: Self) -> [u64; 4] {
        mask_to_u64x4(self.bitmask_gt(rhs))
    }

    /// Ordered quiet `self > rhs` 4-bit bitmask (bits `0..4`, for `trailing_zeros`).
    #[inline]
    #[must_use]
    pub fn bitmask_gt(self, rhs: Self) -> u8 {
        (wide4_ops().bitmask_gt_f64)(self.0, rhs.0)
    }

    /// Ordered quiet `self < rhs` 4-bit bitmask.
    #[inline]
    #[must_use]
    pub fn bitmask_lt(self, rhs: Self) -> u8 {
        (wide4_ops().bitmask_lt_f64)(self.0, rhs.0)
    }

    /// Ordered quiet `self >= rhs` 4-bit bitmask.
    #[inline]
    #[must_use]
    pub fn bitmask_ge(self, rhs: Self) -> u8 {
        (wide4_ops().bitmask_ge_f64)(self.0, rhs.0)
    }

    /// Ordered quiet `self <= rhs` 4-bit bitmask.
    #[inline]
    #[must_use]
    pub fn bitmask_le(self, rhs: Self) -> u8 {
        (wide4_ops().bitmask_le_f64)(self.0, rhs.0)
    }

    /// Fixed pairwise reduction tree `(v[0] + v[2]) + (v[1] + v[3])`.
    #[inline]
    #[must_use]
    pub fn sum4(self) -> f64 {
        (wide4_ops().sum4_f64)(self.0)
    }

    /// Fixed left-to-right accumulation `(((acc + v[0]) + v[1]) + v[2]) + v[3]`.
    #[inline]
    #[must_use]
    pub fn add_seq4(self, acc: f64) -> f64 {
        (((acc + self.0[0]) + self.0[1]) + self.0[2]) + self.0[3]
    }
}

/// Portable deterministic FMA-off 4-lane `f32` vector façade.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[repr(C, align(16))]
pub struct F32x4(pub [f32; 4]);

impl F32x4 {
    /// All-zeros vector (`[+0.0; 4]`).
    pub const ZERO: Self = Self([0.0; 4]);

    /// Construct from four lanes.
    #[inline]
    #[must_use]
    pub const fn new(lanes: [f32; 4]) -> Self {
        Self(lanes)
    }

    /// Broadcast a single scalar across all 4 lanes.
    #[inline]
    #[must_use]
    pub const fn splat(v: f32) -> Self {
        Self([v, v, v, v])
    }

    /// Load 4 contiguous `f32` lanes.
    #[inline]
    #[must_use]
    pub const fn load(src: &[f32; 4]) -> Self {
        Self(*src)
    }

    /// Store 4 lanes into a contiguous array.
    #[inline]
    pub const fn store(self, dst: &mut [f32; 4]) {
        *dst = self.0;
    }

    /// Load a 3D `f32` vector into lanes `0..3` with lane 3 zero-padded (`+0.0`).
    #[inline]
    #[must_use]
    pub const fn load3(src: &[f32; 3]) -> Self {
        Self([src[0], src[1], src[2], 0.0])
    }

    /// Store lanes `0..3` into a 3D `f32` array.
    #[inline]
    pub const fn store3(self, dst: &mut [f32; 3]) {
        dst[0] = self.0[0];
        dst[1] = self.0[1];
        dst[2] = self.0[2];
    }

    /// Extract underlying `[f32; 4]` lanes.
    #[inline]
    #[must_use]
    pub const fn to_array(self) -> [f32; 4] {
        self.0
    }

    /// Exact IEEE-754 bit patterns of all 4 lanes.
    #[inline]
    #[must_use]
    pub const fn to_bits(self) -> [u32; 4] {
        [
            self.0[0].to_bits(),
            self.0[1].to_bits(),
            self.0[2].to_bits(),
            self.0[3].to_bits(),
        ]
    }

    /// Deinterleave four 3D `f32` AoS vertices into `(xs, ys, zs)` SoA vectors.
    #[inline]
    #[must_use]
    pub fn load4x3_soa(verts: &[[f32; 3]; 4]) -> (Self, Self, Self) {
        Self::load4x3_soa_with(verts, wide4_ops())
    }

    /// Deinterleave four 3D `f32` AoS vertices using an explicit [`Wide4Ops`] table.
    #[inline]
    #[must_use]
    pub fn load4x3_soa_with(verts: &[[f32; 3]; 4], ops: &Wide4Ops) -> (Self, Self, Self) {
        let (x, y, z) = (ops.load4x3_soa_f32)(verts);
        (Self(x), Self(y), Self(z))
    }

    /// Transpose a 4x4 `f32` matrix stored as 4 row vectors.
    #[inline]
    #[must_use]
    pub fn transpose4x4(rows: [Self; 4]) -> [Self; 4] {
        Self::transpose4x4_with(rows, wide4_ops())
    }

    /// Transpose a 4x4 `f32` matrix using an explicit [`Wide4Ops`] table.
    #[inline]
    #[must_use]
    pub fn transpose4x4_with(rows: [Self; 4], ops: &Wide4Ops) -> [Self; 4] {
        let t = (ops.transpose4x4_f32)([rows[0].0, rows[1].0, rows[2].0, rows[3].0]);
        [Self(t[0]), Self(t[1]), Self(t[2]), Self(t[3])]
    }

    /// Lane-wise `self + rhs`.
    #[inline]
    #[must_use]
    pub fn add(self, rhs: Self) -> Self {
        Self((wide4_ops().add_f32)(self.0, rhs.0))
    }

    /// Lane-wise `self - rhs`.
    #[inline]
    #[must_use]
    pub fn sub(self, rhs: Self) -> Self {
        Self((wide4_ops().sub_f32)(self.0, rhs.0))
    }

    /// Lane-wise `self * rhs`.
    #[inline]
    #[must_use]
    pub fn mul(self, rhs: Self) -> Self {
        Self((wide4_ops().mul_f32)(self.0, rhs.0))
    }

    /// Lane-wise `self / rhs`.
    #[inline]
    #[must_use]
    pub fn div(self, rhs: Self) -> Self {
        Self((wide4_ops().div_f32)(self.0, rhs.0))
    }

    /// Lane-wise `sqrt(self)`.
    #[inline]
    #[must_use]
    pub fn sqrt(self) -> Self {
        Self((wide4_ops().sqrt_f32)(self.0))
    }

    /// Lane-wise `|self|` (clears sign bit).
    #[inline]
    #[must_use]
    pub fn abs(self) -> Self {
        Self((wide4_ops().abs_f32)(self.0))
    }

    /// Lane-wise `-self` (flips sign bit).
    #[inline]
    #[must_use]
    pub fn neg(self) -> Self {
        Self((wide4_ops().neg_f32)(self.0))
    }

    /// Strictly unfused `(self * b) + c` (FMA OFF).
    #[inline]
    #[must_use]
    pub fn mul_add_nofma(self, b: Self, c: Self) -> Self {
        Self((wide4_ops().mul_add_nofma_f32)(self.0, b.0, c.0))
    }

    /// Lane-wise `if self < rhs { self } else { rhs }`.
    #[inline]
    #[must_use]
    pub fn min(self, rhs: Self) -> Self {
        Self((wide4_ops().min_f32)(self.0, rhs.0))
    }

    /// Lane-wise `if self > rhs { self } else { rhs }`.
    #[inline]
    #[must_use]
    pub fn max(self, rhs: Self) -> Self {
        Self((wide4_ops().max_f32)(self.0, rhs.0))
    }

    /// Ordered quiet `self > rhs` lane mask (`u32::MAX` if true, `0` otherwise).
    #[inline]
    #[must_use]
    pub fn cmpgt(self, rhs: Self) -> [u32; 4] {
        mask_to_u32x4(self.bitmask_gt(rhs))
    }

    /// Ordered quiet `self > rhs` 4-bit bitmask.
    #[inline]
    #[must_use]
    pub fn bitmask_gt(self, rhs: Self) -> u8 {
        (wide4_ops().bitmask_gt_f32)(self.0, rhs.0)
    }

    /// Ordered quiet `self < rhs` 4-bit bitmask.
    #[inline]
    #[must_use]
    pub fn bitmask_lt(self, rhs: Self) -> u8 {
        (wide4_ops().bitmask_lt_f32)(self.0, rhs.0)
    }

    /// Ordered quiet `self >= rhs` 4-bit bitmask.
    #[inline]
    #[must_use]
    pub fn bitmask_ge(self, rhs: Self) -> u8 {
        (wide4_ops().bitmask_ge_f32)(self.0, rhs.0)
    }

    /// Ordered quiet `self <= rhs` 4-bit bitmask.
    #[inline]
    #[must_use]
    pub fn bitmask_le(self, rhs: Self) -> u8 {
        (wide4_ops().bitmask_le_f32)(self.0, rhs.0)
    }

    /// Fixed pairwise reduction tree `(v[0] + v[2]) + (v[1] + v[3])`.
    #[inline]
    #[must_use]
    pub fn sum4(self) -> f32 {
        (wide4_ops().sum4_f32)(self.0)
    }

    /// Fixed left-to-right accumulation `(((acc + v[0]) + v[1]) + v[2]) + v[3]`.
    #[inline]
    #[must_use]
    pub fn add_seq4(self, acc: f32) -> f32 {
        (((acc + self.0[0]) + self.0[1]) + self.0[2]) + self.0[3]
    }
}

#[inline]
const fn mask_to_u64x4(mask: u8) -> [u64; 4] {
    [
        if (mask & 1) != 0 { u64::MAX } else { 0 },
        if (mask & 2) != 0 { u64::MAX } else { 0 },
        if (mask & 4) != 0 { u64::MAX } else { 0 },
        if (mask & 8) != 0 { u64::MAX } else { 0 },
    ]
}

#[inline]
const fn mask_to_u32x4(mask: u8) -> [u32; 4] {
    [
        if (mask & 1) != 0 { u32::MAX } else { 0 },
        if (mask & 2) != 0 { u32::MAX } else { 0 },
        if (mask & 4) != 0 { u32::MAX } else { 0 },
        if (mask & 8) != 0 { u32::MAX } else { 0 },
    ]
}

// ============================================================================
// Pure-Rust scalar reference table (always compiled, FMA strictly OFF)
// ============================================================================

const SCALAR_WIDE4_OPS: Wide4Ops = Wide4Ops {
    backend: Wide4Backend::Scalar,
    add_f64: add_f64_scalar,
    sub_f64: sub_f64_scalar,
    mul_f64: mul_f64_scalar,
    div_f64: div_f64_scalar,
    sqrt_f64: sqrt_f64_scalar,
    abs_f64: abs_f64_scalar,
    neg_f64: neg_f64_scalar,
    mul_add_nofma_f64: mul_add_nofma_f64_scalar,
    min_f64: min_f64_scalar,
    max_f64: max_f64_scalar,
    bitmask_gt_f64: bitmask_gt_f64_scalar,
    bitmask_lt_f64: bitmask_lt_f64_scalar,
    bitmask_ge_f64: bitmask_ge_f64_scalar,
    bitmask_le_f64: bitmask_le_f64_scalar,
    sum4_f64: sum4_f64_scalar,
    load4x3_soa_f64: load4x3_soa_f64_scalar,
    transpose4x4_f64: transpose4x4_f64_scalar,
    dot4_soa3_f64: dot4_soa3_f64_scalar,
    sap_yz_overlap_mask4_f64: sap_yz_overlap_mask4_f64_scalar,
    sub_scaled_f64: sub_scaled_f64_scalar,
    sub_scaled_pair_f64: sub_scaled_pair_f64_scalar,
    batch_recip_f64: batch_recip_f64_scalar,
    batch_sqrt_f64: batch_sqrt_f64_scalar,
    add_f32: add_f32_scalar,
    sub_f32: sub_f32_scalar,
    mul_f32: mul_f32_scalar,
    div_f32: div_f32_scalar,
    sqrt_f32: sqrt_f32_scalar,
    abs_f32: abs_f32_scalar,
    neg_f32: neg_f32_scalar,
    mul_add_nofma_f32: mul_add_nofma_f32_scalar,
    min_f32: min_f32_scalar,
    max_f32: max_f32_scalar,
    bitmask_gt_f32: bitmask_gt_f32_scalar,
    bitmask_lt_f32: bitmask_lt_f32_scalar,
    bitmask_ge_f32: bitmask_ge_f32_scalar,
    bitmask_le_f32: bitmask_le_f32_scalar,
    sum4_f32: sum4_f32_scalar,
    load4x3_soa_f32: load4x3_soa_f32_scalar,
    transpose4x4_f32: transpose4x4_f32_scalar,
    sap_xmax_expired_mask4_f32: sap_xmax_expired_mask4_f32_scalar,
};

fn add_f64_scalar(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]]
}
fn sub_f64_scalar(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]]
}
fn mul_f64_scalar(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [a[0] * b[0], a[1] * b[1], a[2] * b[2], a[3] * b[3]]
}
fn div_f64_scalar(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [a[0] / b[0], a[1] / b[1], a[2] / b[2], a[3] / b[3]]
}
fn sqrt_f64_scalar(a: [f64; 4]) -> [f64; 4] {
    [a[0].sqrt(), a[1].sqrt(), a[2].sqrt(), a[3].sqrt()]
}
fn abs_f64_scalar(a: [f64; 4]) -> [f64; 4] {
    [
        f64::from_bits(a[0].to_bits() & !(1u64 << 63)),
        f64::from_bits(a[1].to_bits() & !(1u64 << 63)),
        f64::from_bits(a[2].to_bits() & !(1u64 << 63)),
        f64::from_bits(a[3].to_bits() & !(1u64 << 63)),
    ]
}
fn neg_f64_scalar(a: [f64; 4]) -> [f64; 4] {
    [
        f64::from_bits(a[0].to_bits() ^ (1u64 << 63)),
        f64::from_bits(a[1].to_bits() ^ (1u64 << 63)),
        f64::from_bits(a[2].to_bits() ^ (1u64 << 63)),
        f64::from_bits(a[3].to_bits() ^ (1u64 << 63)),
    ]
}
fn mul_add_nofma_f64_scalar(a: [f64; 4], b: [f64; 4], c: [f64; 4]) -> [f64; 4] {
    [
        (a[0] * b[0]) + c[0],
        (a[1] * b[1]) + c[1],
        (a[2] * b[2]) + c[2],
        (a[3] * b[3]) + c[3],
    ]
}
fn min_f64_scalar(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        if a[0] < b[0] { a[0] } else { b[0] },
        if a[1] < b[1] { a[1] } else { b[1] },
        if a[2] < b[2] { a[2] } else { b[2] },
        if a[3] < b[3] { a[3] } else { b[3] },
    ]
}
fn max_f64_scalar(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        if a[0] > b[0] { a[0] } else { b[0] },
        if a[1] > b[1] { a[1] } else { b[1] },
        if a[2] > b[2] { a[2] } else { b[2] },
        if a[3] > b[3] { a[3] } else { b[3] },
    ]
}
fn bitmask_gt_f64_scalar(a: [f64; 4], b: [f64; 4]) -> u8 {
    u8::from(a[0] > b[0])
        | (u8::from(a[1] > b[1]) << 1)
        | (u8::from(a[2] > b[2]) << 2)
        | (u8::from(a[3] > b[3]) << 3)
}
fn bitmask_lt_f64_scalar(a: [f64; 4], b: [f64; 4]) -> u8 {
    u8::from(a[0] < b[0])
        | (u8::from(a[1] < b[1]) << 1)
        | (u8::from(a[2] < b[2]) << 2)
        | (u8::from(a[3] < b[3]) << 3)
}
fn bitmask_ge_f64_scalar(a: [f64; 4], b: [f64; 4]) -> u8 {
    u8::from(a[0] >= b[0])
        | (u8::from(a[1] >= b[1]) << 1)
        | (u8::from(a[2] >= b[2]) << 2)
        | (u8::from(a[3] >= b[3]) << 3)
}
fn bitmask_le_f64_scalar(a: [f64; 4], b: [f64; 4]) -> u8 {
    u8::from(a[0] <= b[0])
        | (u8::from(a[1] <= b[1]) << 1)
        | (u8::from(a[2] <= b[2]) << 2)
        | (u8::from(a[3] <= b[3]) << 3)
}
fn sum4_f64_scalar(v: [f64; 4]) -> f64 {
    (v[0] + v[2]) + (v[1] + v[3])
}
pub(crate) fn load4x3_soa_f64_scalar(verts: &[[f64; 3]; 4]) -> ([f64; 4], [f64; 4], [f64; 4]) {
    (
        [verts[0][0], verts[1][0], verts[2][0], verts[3][0]],
        [verts[0][1], verts[1][1], verts[2][1], verts[3][1]],
        [verts[0][2], verts[1][2], verts[2][2], verts[3][2]],
    )
}
fn transpose4x4_f64_scalar(r: [[f64; 4]; 4]) -> [[f64; 4]; 4] {
    [
        [r[0][0], r[1][0], r[2][0], r[3][0]],
        [r[0][1], r[1][1], r[2][1], r[3][1]],
        [r[0][2], r[1][2], r[2][2], r[3][2]],
        [r[0][3], r[1][3], r[2][3], r[3][3]],
    ]
}
fn dot4_soa3_f64_scalar(dir: [f64; 3], xs: &[f64; 4], ys: &[f64; 4], zs: &[f64; 4]) -> [f64; 4] {
    [
        (dir[0] * xs[0] + dir[1] * ys[0]) + dir[2] * zs[0],
        (dir[0] * xs[1] + dir[1] * ys[1]) + dir[2] * zs[1],
        (dir[0] * xs[2] + dir[1] * ys[2]) + dir[2] * zs[2],
        (dir[0] * xs[3] + dir[1] * ys[3]) + dir[2] * zs[3],
    ]
}
#[allow(clippy::too_many_arguments)]
fn sap_yz_overlap_mask4_f64_scalar(
    ymin: &[f64; 4],
    ymax: &[f64; 4],
    zmin: &[f64; 4],
    zmax: &[f64; 4],
    y2_min: f64,
    y2_max: f64,
    z2_min: f64,
    z2_max: f64,
) -> u8 {
    let mut mask = 0u8;
    for k in 0..4 {
        let separated =
            ymin[k] > y2_max || y2_min > ymax[k] || zmin[k] > z2_max || z2_min > zmax[k];
        if !separated {
            mask |= 1u8 << k;
        }
    }
    mask
}
fn sub_scaled_f64_scalar(target: &mut [f64], source: &[f64], scale: f64) {
    assert_eq!(target.len(), source.len(), "sub_scaled_f64 length mismatch");
    for (t, &s) in target.iter_mut().zip(source) {
        *t -= s * scale;
    }
}
fn sub_scaled_pair_f64_scalar(
    target: &mut [f64],
    src_a: &[f64],
    scale_a: f64,
    src_b: &[f64],
    scale_b: f64,
) {
    assert_eq!(
        target.len(),
        src_a.len(),
        "sub_scaled_pair_f64 src_a mismatch"
    );
    assert_eq!(
        target.len(),
        src_b.len(),
        "sub_scaled_pair_f64 src_b mismatch"
    );
    for ((t, &a), &b) in target.iter_mut().zip(src_a).zip(src_b) {
        *t = (*t - a * scale_a) - b * scale_b;
    }
}
fn batch_recip_f64_scalar(src: &[f64], dst: &mut [f64]) {
    assert_eq!(src.len(), dst.len(), "batch_recip_f64 length mismatch");
    for (&s, d) in src.iter().zip(dst) {
        *d = 1.0 / s;
    }
}
fn batch_sqrt_f64_scalar(src: &[f64], dst: &mut [f64]) {
    assert_eq!(src.len(), dst.len(), "batch_sqrt_f64 length mismatch");
    for (&s, d) in src.iter().zip(dst) {
        *d = s.sqrt();
    }
}

fn add_f32_scalar(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]]
}
fn sub_f32_scalar(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]]
}
fn mul_f32_scalar(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [a[0] * b[0], a[1] * b[1], a[2] * b[2], a[3] * b[3]]
}
fn div_f32_scalar(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [a[0] / b[0], a[1] / b[1], a[2] / b[2], a[3] / b[3]]
}
fn sqrt_f32_scalar(a: [f32; 4]) -> [f32; 4] {
    [a[0].sqrt(), a[1].sqrt(), a[2].sqrt(), a[3].sqrt()]
}
fn abs_f32_scalar(a: [f32; 4]) -> [f32; 4] {
    [
        f32::from_bits(a[0].to_bits() & !(1u32 << 31)),
        f32::from_bits(a[1].to_bits() & !(1u32 << 31)),
        f32::from_bits(a[2].to_bits() & !(1u32 << 31)),
        f32::from_bits(a[3].to_bits() & !(1u32 << 31)),
    ]
}
fn neg_f32_scalar(a: [f32; 4]) -> [f32; 4] {
    [
        f32::from_bits(a[0].to_bits() ^ (1u32 << 31)),
        f32::from_bits(a[1].to_bits() ^ (1u32 << 31)),
        f32::from_bits(a[2].to_bits() ^ (1u32 << 31)),
        f32::from_bits(a[3].to_bits() ^ (1u32 << 31)),
    ]
}
fn mul_add_nofma_f32_scalar(a: [f32; 4], b: [f32; 4], c: [f32; 4]) -> [f32; 4] {
    [
        (a[0] * b[0]) + c[0],
        (a[1] * b[1]) + c[1],
        (a[2] * b[2]) + c[2],
        (a[3] * b[3]) + c[3],
    ]
}
fn min_f32_scalar(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [
        if a[0] < b[0] { a[0] } else { b[0] },
        if a[1] < b[1] { a[1] } else { b[1] },
        if a[2] < b[2] { a[2] } else { b[2] },
        if a[3] < b[3] { a[3] } else { b[3] },
    ]
}
fn max_f32_scalar(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [
        if a[0] > b[0] { a[0] } else { b[0] },
        if a[1] > b[1] { a[1] } else { b[1] },
        if a[2] > b[2] { a[2] } else { b[2] },
        if a[3] > b[3] { a[3] } else { b[3] },
    ]
}
fn bitmask_gt_f32_scalar(a: [f32; 4], b: [f32; 4]) -> u8 {
    u8::from(a[0] > b[0])
        | (u8::from(a[1] > b[1]) << 1)
        | (u8::from(a[2] > b[2]) << 2)
        | (u8::from(a[3] > b[3]) << 3)
}
fn bitmask_lt_f32_scalar(a: [f32; 4], b: [f32; 4]) -> u8 {
    u8::from(a[0] < b[0])
        | (u8::from(a[1] < b[1]) << 1)
        | (u8::from(a[2] < b[2]) << 2)
        | (u8::from(a[3] < b[3]) << 3)
}
fn bitmask_ge_f32_scalar(a: [f32; 4], b: [f32; 4]) -> u8 {
    u8::from(a[0] >= b[0])
        | (u8::from(a[1] >= b[1]) << 1)
        | (u8::from(a[2] >= b[2]) << 2)
        | (u8::from(a[3] >= b[3]) << 3)
}
fn bitmask_le_f32_scalar(a: [f32; 4], b: [f32; 4]) -> u8 {
    u8::from(a[0] <= b[0])
        | (u8::from(a[1] <= b[1]) << 1)
        | (u8::from(a[2] <= b[2]) << 2)
        | (u8::from(a[3] <= b[3]) << 3)
}
fn sum4_f32_scalar(v: [f32; 4]) -> f32 {
    (v[0] + v[2]) + (v[1] + v[3])
}
pub(crate) fn load4x3_soa_f32_scalar(verts: &[[f32; 3]; 4]) -> ([f32; 4], [f32; 4], [f32; 4]) {
    (
        [verts[0][0], verts[1][0], verts[2][0], verts[3][0]],
        [verts[0][1], verts[1][1], verts[2][1], verts[3][1]],
        [verts[0][2], verts[1][2], verts[2][2], verts[3][2]],
    )
}
fn transpose4x4_f32_scalar(r: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
    [
        [r[0][0], r[1][0], r[2][0], r[3][0]],
        [r[0][1], r[1][1], r[2][1], r[3][1]],
        [r[0][2], r[1][2], r[2][2], r[3][2]],
        [r[0][3], r[1][3], r[2][3], r[3][3]],
    ]
}
fn sap_xmax_expired_mask4_f32_scalar(xmax: &[f32; 4], x2_min: f32) -> u8 {
    u8::from(xmax[0] < x2_min)
        | (u8::from(xmax[1] < x2_min) << 1)
        | (u8::from(xmax[2] < x2_min) << 2)
        | (u8::from(xmax[3] < x2_min) << 3)
}

// ============================================================================
// FMA-off 4-wide sparsity-bitmask BLAS kernels (MuJoCo engine_util_blas.c, O5)
// ============================================================================

#[inline(always)]
fn load4_slice(src: &[f64], offset: usize) -> [f64; 4] {
    [
        src[offset],
        src[offset + 1],
        src[offset + 2],
        src[offset + 3],
    ]
}

#[inline(always)]
fn store4_slice(dst: &mut [f64], offset: usize, val: [f64; 4]) {
    dst[offset] = val[0];
    dst[offset + 1] = val[1];
    dst[offset + 2] = val[2];
    dst[offset + 3] = val[3];
}

/// Compute the 4-column group nonzero bitmask (`gmask`, up to 64 groups for
/// `row.len() <= 256`) and 3-bit trailing column mask (`tmask` for
/// `(row.len() & !3)..row.len()`), using the active process-wide FMA-off
/// [`Wide4Ops`] table.
///
/// Matches MuJoCo `rowNonzeroGroupMask` (`engine_util_blas.c:641-680`): bit `gb`
/// of `gmask` is set iff at least one entry in `row[4*gb..4*gb+4]` is nonzero
/// (including `±inf` and `NaN`, treating both `+0.0` and `-0.0` as zero).
///
/// # Panics
/// Panics if `row.len() > 256`.
#[inline]
#[must_use]
pub fn row_nonzero_group_mask_f64(row: &[f64]) -> (u64, u8) {
    row_nonzero_group_mask_f64_with(row, wide4_ops())
}

/// [`row_nonzero_group_mask_f64`] parameterized by an explicit [`Wide4Ops`] table
/// for cross-backend 0-ULP verification.
///
/// # Panics
/// Panics if `row.len() > 256`.
#[must_use]
pub fn row_nonzero_group_mask_f64_with(row: &[f64], ops: &Wide4Ops) -> (u64, u8) {
    let nc = row.len();
    assert!(
        nc <= 256,
        "row_nonzero_group_mask_f64 supports at most 256 columns, got {nc}"
    );
    let zero = [0.0_f64; 4];
    let mut gmask = 0_u64;
    let mut k = 0_usize;
    let mut gb = 0_usize;

    // Batch 4 groups (16 columns) at once using 4x4 transpose + lane-wise abs sum.
    while k + 16 <= nc {
        let v0 = (ops.abs_f64)(load4_slice(row, k));
        let v1 = (ops.abs_f64)(load4_slice(row, k + 4));
        let v2 = (ops.abs_f64)(load4_slice(row, k + 8));
        let v3 = (ops.abs_f64)(load4_slice(row, k + 12));
        let t = (ops.transpose4x4_f64)([v0, v1, v2, v3]);
        let s01 = (ops.add_f64)(t[0], t[1]);
        let s23 = (ops.add_f64)(t[2], t[3]);
        let s = (ops.add_f64)(s01, s23);
        // Since each t[i] lane is non-negative (or NaN), `!(s <= 0.0)` is true iff
        // any of the 4 entries in that group is nonzero (finite, ±inf, or NaN).
        let b4 = u64::from((!(ops.bitmask_le_f64)(s, zero)) & 0x0F);
        gmask |= b4 << gb;
        k += 16;
        gb += 4;
    }

    while k + 4 <= nc {
        let v = (ops.abs_f64)(load4_slice(row, k));
        let nz = (!(ops.bitmask_le_f64)(v, zero)) & 0x0F;
        if nz != 0 {
            gmask |= 1_u64 << gb;
        }
        k += 4;
        gb += 1;
    }

    let tmask = match nc - k {
        3 => {
            u8::from(row[k] != 0.0)
                | (u8::from(row[k + 1] != 0.0) << 1)
                | (u8::from(row[k + 2] != 0.0) << 2)
        }
        2 => u8::from(row[k] != 0.0) | (u8::from(row[k + 1] != 0.0) << 1),
        1 => u8::from(row[k] != 0.0),
        _ => 0,
    };
    (gmask, tmask)
}

/// Strictly FMA-off 4-wide dot product matching the exact reduction tree of
/// [`mul_mat_vec_block_f64`] (`(s[0]+s[2]) + (s[1]+s[3])` plus left-to-right tail).
///
/// # Panics
/// Panics if `a.len() != b.len()`.
#[inline]
#[must_use]
pub fn dot4_nofma_f64(a: &[f64], b: &[f64]) -> f64 {
    dot4_nofma_f64_with(a, b, wide4_ops())
}

/// [`dot4_nofma_f64`] parameterized by an explicit [`Wide4Ops`] table.
///
/// # Panics
/// Panics if `a.len() != b.len()`.
#[must_use]
pub fn dot4_nofma_f64_with(a: &[f64], b: &[f64], ops: &Wide4Ops) -> f64 {
    assert_eq!(a.len(), b.len(), "dot4_nofma_f64 length mismatch");
    let n = a.len();
    if n < 4 {
        return match n {
            3 => (a[0] * b[0] + a[1] * b[1]) + a[2] * b[2],
            2 => a[0] * b[0] + a[1] * b[1],
            1 => a[0] * b[0],
            _ => 0.0,
        };
    }
    let mut s = (ops.mul_f64)(load4_slice(a, 0), load4_slice(b, 0));
    let mut i = 4_usize;
    while i + 4 <= n {
        s = (ops.mul_add_nofma_f64)(load4_slice(a, i), load4_slice(b, i), s);
        i += 4;
    }
    let mut r = (ops.sum4_f64)(s);
    match n - i {
        3 => r += (a[i] * b[i] + a[i + 1] * b[i + 1]) + a[i + 2] * b[i + 2],
        2 => r += a[i] * b[i] + a[i + 1] * b[i + 1],
        1 => r += a[i] * b[i],
        _ => {}
    }
    r
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn mul_mat_vec_block_const<const NROWS: usize>(
    mat: &[f64],
    row_start: usize,
    cols: usize,
    vec: &[f64],
    rem: usize,
    n4: usize,
    v0: f64,
    v1: f64,
    v2: f64,
    out: &mut [f64],
    ops: &Wide4Ops,
) {
    let mut row_off = [0_usize; NROWS];
    for j in 0..NROWS {
        row_off[j] = (row_start + j) * cols;
    }
    let v = load4_slice(vec, 0);
    let mut acc = [[0.0_f64; 4]; NROWS];
    for j in 0..NROWS {
        acc[j] = (ops.mul_f64)(load4_slice(mat, row_off[j]), v);
    }
    let mut i = 4_usize;
    while i + 4 <= cols {
        let vi = load4_slice(vec, i);
        for j in 0..NROWS {
            acc[j] = (ops.mul_add_nofma_f64)(load4_slice(mat, row_off[j] + i), vi, acc[j]);
        }
        i += 4;
    }
    let mut res = [0.0_f64; NROWS];
    for j in 0..NROWS {
        res[j] = (ops.sum4_f64)(acc[j]);
    }
    match rem {
        3 => {
            for j in 0..NROWS {
                let off = row_off[j] + n4;
                res[j] += (mat[off] * v0 + mat[off + 1] * v1) + mat[off + 2] * v2;
            }
        }
        2 => {
            for j in 0..NROWS {
                let off = row_off[j] + n4;
                res[j] += mat[off] * v0 + mat[off + 1] * v1;
            }
        }
        1 => {
            for j in 0..NROWS {
                res[j] += mat[row_off[j] + n4] * v0;
            }
        }
        _ => {}
    }
    out[row_start..(row_start + NROWS)].copy_from_slice(&res);
}

/// Strictly FMA-off 8-row / 4-row blocked matrix-vector product `out = mat * vec`
/// (`mat` is row-major `rows × cols`), matching MuJoCo `mju_mulMatVec` / `mulMatVecBlock`
/// (`engine_util_blas.c:691-775`).
///
/// Bit-identical to row-wise [`dot4_nofma_f64`] and across `Scalar`/`X86Avx`/`Aarch64Neon`/`WasmSimd128`.
///
/// # Panics
/// Panics if `mat.len() != rows * cols`, `vec.len() != cols`, or `out.len() != rows`.
#[inline]
pub fn mul_mat_vec_block_f64(
    mat: &[f64],
    rows: usize,
    cols: usize,
    vec: &[f64],
    out: &mut [f64],
) {
    mul_mat_vec_block_f64_with(mat, rows, cols, vec, out, wide4_ops());
}

/// [`mul_mat_vec_block_f64`] parameterized by an explicit [`Wide4Ops`] table.
///
/// # Panics
/// Panics if `mat.len() != rows * cols`, `vec.len() != cols`, or `out.len() != rows`.
pub fn mul_mat_vec_block_f64_with(
    mat: &[f64],
    rows: usize,
    cols: usize,
    vec: &[f64],
    out: &mut [f64],
    ops: &Wide4Ops,
) {
    assert_eq!(mat.len(), rows * cols, "mul_mat_vec_block_f64 mat length mismatch");
    assert_eq!(vec.len(), cols, "mul_mat_vec_block_f64 vec length mismatch");
    assert_eq!(out.len(), rows, "mul_mat_vec_block_f64 out length mismatch");

    let mut r = 0_usize;
    if cols >= 4 && rows >= 4 {
        let rem = cols & 3;
        let n4 = cols - rem;
        let v0 = if rem >= 1 { vec[n4] } else { 0.0 };
        let v1 = if rem >= 2 { vec[n4 + 1] } else { 0.0 };
        let v2 = if rem == 3 { vec[n4 + 2] } else { 0.0 };

        while r + 8 <= rows {
            mul_mat_vec_block_const::<8>(mat, r, cols, vec, rem, n4, v0, v1, v2, out, ops);
            r += 8;
        }
        if r + 4 <= rows {
            mul_mat_vec_block_const::<4>(mat, r, cols, vec, rem, n4, v0, v1, v2, out, ops);
            r += 4;
        }
    }
    while r < rows {
        let row = &mat[(r * cols)..((r + 1) * cols)];
        out[r] = dot4_nofma_f64_with(row, vec, ops);
        r += 1;
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn mul_mat_t_vec_strip_const<const NV4: usize>(
    out_strip: &mut [f64],
    mat: &[f64],
    row_offsets: &[usize],
    vals: &[f64],
    col_start: usize,
    last_off: usize,
    first: bool,
    ops: &Wide4Ops,
) {
    let mut acc = [[0.0_f64; 4]; NV4];
    if !first {
        for j in 0..(NV4 - 1) {
            acc[j] = load4_slice(out_strip, 4 * j);
        }
        acc[NV4 - 1] = load4_slice(out_strip, last_off);
    }
    for (&r_off, &val) in row_offsets.iter().zip(vals.iter()) {
        let base = r_off + col_start;
        let s = [val; 4];
        for j in 0..(NV4 - 1) {
            acc[j] = (ops.mul_add_nofma_f64)(load4_slice(mat, base + 4 * j), s, acc[j]);
        }
        acc[NV4 - 1] = (ops.mul_add_nofma_f64)(load4_slice(mat, base + last_off), s, acc[NV4 - 1]);
    }
    for j in 0..(NV4 - 1) {
        store4_slice(out_strip, 4 * j, acc[j]);
    }
    store4_slice(out_strip, last_off, acc[NV4 - 1]);
}

/// Strictly FMA-off 4-column stripped transposed matrix-vector product
/// `out = mat^T * vec` (`mat` is row-major `rows × cols`), skipping zero entries of
/// `vec` and keeping 32-column strips resident in 4-wide registers (MuJoCo
/// `mju_mulMatTVec` / `mulMatTVecStrip`, `engine_util_blas.c:787-907`).
///
/// # Panics
/// Panics if `mat.len() != rows * cols`, `vec.len() != rows`, or `out.len() != cols`.
#[inline]
pub fn mul_mat_t_vec_strip_f64(
    mat: &[f64],
    rows: usize,
    cols: usize,
    vec: &[f64],
    out: &mut [f64],
) {
    mul_mat_t_vec_strip_f64_with(mat, rows, cols, vec, out, wide4_ops());
}

/// [`mul_mat_t_vec_strip_f64`] parameterized by an explicit [`Wide4Ops`] table.
///
/// # Panics
/// Panics if `mat.len() != rows * cols`, `vec.len() != rows`, or `out.len() != cols`.
pub fn mul_mat_t_vec_strip_f64_with(
    mat: &[f64],
    rows: usize,
    cols: usize,
    vec: &[f64],
    out: &mut [f64],
    ops: &Wide4Ops,
) {
    assert_eq!(mat.len(), rows * cols, "mul_mat_t_vec_strip_f64 mat length mismatch");
    assert_eq!(vec.len(), rows, "mul_mat_t_vec_strip_f64 vec length mismatch");
    assert_eq!(out.len(), cols, "mul_mat_t_vec_strip_f64 out length mismatch");

    if cols == 0 {
        return;
    }
    if rows == 0 {
        out.fill(0.0);
        return;
    }

    let mut row_offsets = [0_usize; 128];
    let mut vals = [0.0_f64; 128];
    let mut first = true;
    let mut r0 = 0_usize;

    while r0 < rows {
        let mut nact = 0_usize;
        while r0 < rows && nact < 128 {
            let v = vec[r0];
            if v != 0.0 {
                row_offsets[nact] = r0 * cols;
                vals[nact] = v;
                nact += 1;
            }
            r0 += 1;
        }
        if nact == 0 {
            if first {
                out.fill(0.0);
            }
            break;
        }
        let act_rows = &row_offsets[..nact];
        let act_vals = &vals[..nact];

        if cols >= 4 {
            let mut c = 0_usize;
            while c < cols {
                let rem = cols - c;
                let step = if rem > 32 {
                    if rem >= 36 { 32 } else { 16 }
                } else {
                    rem
                };
                let nv4 = (step + 3) >> 2;
                let off = step - 4;
                let out_strip = &mut out[c..(c + step)];
                match nv4 {
                    8 => mul_mat_t_vec_strip_const::<8>(out_strip, mat, act_rows, act_vals, c, off, first, ops),
                    7 => mul_mat_t_vec_strip_const::<7>(out_strip, mat, act_rows, act_vals, c, off, first, ops),
                    6 => mul_mat_t_vec_strip_const::<6>(out_strip, mat, act_rows, act_vals, c, off, first, ops),
                    5 => mul_mat_t_vec_strip_const::<5>(out_strip, mat, act_rows, act_vals, c, off, first, ops),
                    4 => mul_mat_t_vec_strip_const::<4>(out_strip, mat, act_rows, act_vals, c, off, first, ops),
                    3 => mul_mat_t_vec_strip_const::<3>(out_strip, mat, act_rows, act_vals, c, off, first, ops),
                    2 => mul_mat_t_vec_strip_const::<2>(out_strip, mat, act_rows, act_vals, c, off, first, ops),
                    _ => mul_mat_t_vec_strip_const::<1>(out_strip, mat, act_rows, act_vals, c, 0, first, ops),
                }
                c += step;
            }
        } else if cols == 3 {
            let mut s0 = if first { 0.0 } else { out[0] };
            let mut s1 = if first { 0.0 } else { out[1] };
            let mut s2 = if first { 0.0 } else { out[2] };
            for (&r_off, &v) in act_rows.iter().zip(act_vals.iter()) {
                s0 += mat[r_off] * v;
                s1 += mat[r_off + 1] * v;
                s2 += mat[r_off + 2] * v;
            }
            out[0] = s0;
            out[1] = s1;
            out[2] = s2;
        } else if cols == 2 {
            let mut s0 = if first { 0.0 } else { out[0] };
            let mut s1 = if first { 0.0 } else { out[1] };
            for (&r_off, &v) in act_rows.iter().zip(act_vals.iter()) {
                s0 += mat[r_off] * v;
                s1 += mat[r_off + 1] * v;
            }
            out[0] = s0;
            out[1] = s1;
        } else {
            let mut s0 = if first { 0.0 } else { out[0] };
            for (&r_off, &v) in act_rows.iter().zip(act_vals.iter()) {
                s0 += mat[r_off] * v;
            }
            out[0] = s0;
        }
        first = false;
    }
}

#[allow(clippy::too_many_arguments)]
fn sqr_mat_td_tile4_group(
    out: &mut [f64],
    mat: &[f64],
    cols: usize,
    gb: usize,
    gr: &[usize],
    gs: &[[f64; 4]],
    col_mask: u64,
    fill_upper: bool,
    ops: &Wide4Ops,
) {
    let g = gb << 2;
    let r0 = g * cols;
    let r1 = (g + 1) * cols;
    let r2 = (g + 2) * cols;
    let r3 = (g + 3) * cols;

    let mut cm = col_mask & (!0_u64 >> (63 - gb));
    while cm != 0 {
        let cb = cm.trailing_zeros() as usize;
        let c = cb << 2;
        if ((cm >> cb) & 2) != 0 {
            let mut a00 = load4_slice(out, r0 + c);
            let mut a01 = load4_slice(out, r0 + c + 4);
            let mut a10 = load4_slice(out, r1 + c);
            let mut a11 = load4_slice(out, r1 + c + 4);
            let mut a20 = load4_slice(out, r2 + c);
            let mut a21 = load4_slice(out, r2 + c + 4);
            let mut a30 = load4_slice(out, r3 + c);
            let mut a31 = load4_slice(out, r3 + c + 4);
            for (&row_off, &sv) in gr.iter().zip(gs.iter()) {
                let v0 = load4_slice(mat, row_off + c);
                let v1 = load4_slice(mat, row_off + c + 4);
                let s0 = [sv[0]; 4];
                let s1 = [sv[1]; 4];
                let s2 = [sv[2]; 4];
                let s3 = [sv[3]; 4];
                a00 = (ops.mul_add_nofma_f64)(v0, s0, a00);
                a01 = (ops.mul_add_nofma_f64)(v1, s0, a01);
                a10 = (ops.mul_add_nofma_f64)(v0, s1, a10);
                a11 = (ops.mul_add_nofma_f64)(v1, s1, a11);
                a20 = (ops.mul_add_nofma_f64)(v0, s2, a20);
                a21 = (ops.mul_add_nofma_f64)(v1, s2, a21);
                a30 = (ops.mul_add_nofma_f64)(v0, s3, a30);
                a31 = (ops.mul_add_nofma_f64)(v1, s3, a31);
            }
            store4_slice(out, r0 + c, a00);
            store4_slice(out, r0 + c + 4, a01);
            store4_slice(out, r1 + c, a10);
            store4_slice(out, r1 + c + 4, a11);
            store4_slice(out, r2 + c, a20);
            store4_slice(out, r2 + c + 4, a21);
            store4_slice(out, r3 + c, a30);
            store4_slice(out, r3 + c + 4, a31);
            cm &= !(3_u64 << cb);
        } else {
            let mut a0 = load4_slice(out, r0 + c);
            let mut a1 = load4_slice(out, r1 + c);
            let mut a2 = load4_slice(out, r2 + c);
            let mut a3 = load4_slice(out, r3 + c);
            for (&row_off, &sv) in gr.iter().zip(gs.iter()) {
                let v0 = load4_slice(mat, row_off + c);
                a0 = (ops.mul_add_nofma_f64)(v0, [sv[0]; 4], a0);
                a1 = (ops.mul_add_nofma_f64)(v0, [sv[1]; 4], a1);
                a2 = (ops.mul_add_nofma_f64)(v0, [sv[2]; 4], a2);
                a3 = (ops.mul_add_nofma_f64)(v0, [sv[3]; 4], a3);
            }
            store4_slice(out, r0 + c, a0);
            store4_slice(out, r1 + c, a1);
            store4_slice(out, r2 + c, a2);
            store4_slice(out, r3 + c, a3);
            cm &= cm - 1;
        }
    }

    if !fill_upper {
        out[r0 + g + 1] = 0.0;
        out[r0 + g + 2] = 0.0;
        out[r0 + g + 3] = 0.0;
        out[r1 + g + 2] = 0.0;
        out[r1 + g + 3] = 0.0;
        out[r2 + g + 3] = 0.0;
    }
}

/// Strictly FMA-off sparsity-bitmask-gated `out = mat^T * diag * mat` (or `mat^T * mat`
/// when `diag` is `None`), tiled in `4×8` and `4×4` SIMD register blocks for
/// `0 < cols <= 256` (MuJoCo `mju_sqrMatTD_impl` / `sqrMatTDTile4`,
/// `engine_util_blas.c:1016-1263`).
///
/// When `fill_upper` is `false`, only the lower triangle (`r >= c`) is populated and the
/// strictly-upper entries are guaranteed `0.0`; when `fill_upper` is `true`, the full
/// symmetric `cols × cols` matrix is written.
///
/// # Panics
/// Panics if `mat.len() != rows * cols`, `out.len() != cols * cols`, or
/// `diag.is_some_and(|d| d.len() != rows)`.
#[inline]
pub fn sqr_mat_td_tile4_f64(
    mat: &[f64],
    diag: Option<&[f64]>,
    rows: usize,
    cols: usize,
    fill_upper: bool,
    out: &mut [f64],
) {
    sqr_mat_td_tile4_f64_with(mat, diag, rows, cols, fill_upper, out, wide4_ops());
}

/// [`sqr_mat_td_tile4_f64`] parameterized by an explicit [`Wide4Ops`] table.
///
/// # Panics
/// Panics if `mat.len() != rows * cols`, `out.len() != cols * cols`, or
/// `diag.is_some_and(|d| d.len() != rows)`.
pub fn sqr_mat_td_tile4_f64_with(
    mat: &[f64],
    diag: Option<&[f64]>,
    rows: usize,
    cols: usize,
    fill_upper: bool,
    out: &mut [f64],
    ops: &Wide4Ops,
) {
    assert_eq!(mat.len(), rows * cols, "sqr_mat_td_tile4_f64 mat length mismatch");
    assert_eq!(out.len(), cols * cols, "sqr_mat_td_tile4_f64 out length mismatch");
    if let Some(d) = diag {
        assert_eq!(d.len(), rows, "sqr_mat_td_tile4_f64 diag length mismatch");
    }

    out.fill(0.0);
    if rows == 0 || cols == 0 {
        return;
    }

    if cols <= 256 {
        let mut act_row = [0_usize; 64];
        let mut act_dj = [0.0_f64; 64];
        let mut act_gmask = [0_u64; 64];
        let mut group_rows = [0_u64; 64];
        let g_end = cols & !3;

        let mut j = 0_usize;
        while j < rows {
            let mut nact = 0_usize;
            let mut touched_g = 0_u64;
            let mut touched_t = 0_u8;
            let mut tail_rows = [0_u64; 3];

            while j < rows && nact < 64 {
                let dj = diag.map_or(1.0, |d| d[j]);
                let row_off = j * cols;
                j += 1;
                if dj == 0.0 {
                    continue;
                }
                let (gmask, tmask) = row_nonzero_group_mask_f64_with(&mat[row_off..(row_off + cols)], ops);
                if gmask == 0 && tmask == 0 {
                    continue;
                }
                act_row[nact] = row_off;
                act_dj[nact] = dj;
                act_gmask[nact] = gmask;

                let rbit = 1_u64 << nact;
                let mut nt = gmask & !touched_g;
                while nt != 0 {
                    group_rows[nt.trailing_zeros() as usize] = rbit;
                    nt &= nt - 1;
                }
                let mut ex = gmask & touched_g;
                while ex != 0 {
                    group_rows[ex.trailing_zeros() as usize] |= rbit;
                    ex &= ex - 1;
                }
                touched_g |= gmask;
                touched_t |= tmask;
                if tmask != 0 {
                    if (tmask & 1) != 0 {
                        tail_rows[0] |= rbit;
                    }
                    if (tmask & 2) != 0 {
                        tail_rows[1] |= rbit;
                    }
                    if (tmask & 4) != 0 {
                        tail_rows[2] |= rbit;
                    }
                }
                nact += 1;
            }

            if nact == 0 {
                break;
            }

            let mut gr = [0_usize; 64];
            let mut gs = [[0.0_f64; 4]; 64];
            let mut tg = touched_g;
            while tg != 0 {
                let gb = tg.trailing_zeros() as usize;
                let g = gb << 2;
                let mut ng = 0_usize;
                let mut col_mask = 0_u64;
                let mut rbits = group_rows[gb];
                while rbits != 0 {
                    let a = rbits.trailing_zeros() as usize;
                    let row_off = act_row[a];
                    gr[ng] = row_off;
                    gs[ng] = (ops.mul_f64)(load4_slice(mat, row_off + g), [act_dj[a]; 4]);
                    col_mask |= act_gmask[a];
                    ng += 1;
                    rbits &= rbits - 1;
                }
                sqr_mat_td_tile4_group(
                    out,
                    mat,
                    cols,
                    gb,
                    &gr[..ng],
                    &gs[..ng],
                    col_mask,
                    fill_upper,
                    ops,
                );
                tg &= tg - 1;
            }

            let mut r_i = [0_usize; 64];
            let mut s_i = [0.0_f64; 64];
            for t in 0..(cols - g_end) {
                if (touched_t & (1_u8 << t)) == 0 {
                    continue;
                }
                let i = g_end + t;
                let mut ni = 0_usize;
                let mut col_mask = 0_u64;
                let mut rbits = tail_rows[t];
                while rbits != 0 {
                    let a = rbits.trailing_zeros() as usize;
                    let row_off = act_row[a];
                    r_i[ni] = row_off;
                    s_i[ni] = mat[row_off + i] * act_dj[a];
                    col_mask |= act_gmask[a];
                    ni += 1;
                    rbits &= rbits - 1;
                }
                let res_off = i * cols;

                let mut cm = col_mask;
                while cm != 0 {
                    let cb = cm.trailing_zeros() as usize;
                    let c = cb << 2;
                    if ((cm >> cb) & 2) != 0 {
                        let mut a0 = load4_slice(out, res_off + c);
                        let mut a1 = load4_slice(out, res_off + c + 4);
                        for k in 0..ni {
                            let rk = r_i[k] + c;
                            let sv = [s_i[k]; 4];
                            a0 = (ops.mul_add_nofma_f64)(load4_slice(mat, rk), sv, a0);
                            a1 = (ops.mul_add_nofma_f64)(load4_slice(mat, rk + 4), sv, a1);
                        }
                        store4_slice(out, res_off + c, a0);
                        store4_slice(out, res_off + c + 4, a1);
                        cm &= !(3_u64 << cb);
                    } else {
                        let mut a0 = load4_slice(out, res_off + c);
                        for k in 0..ni {
                            let sv = [s_i[k]; 4];
                            a0 = (ops.mul_add_nofma_f64)(load4_slice(mat, r_i[k] + c), sv, a0);
                        }
                        store4_slice(out, res_off + c, a0);
                        cm &= cm - 1;
                    }
                }

                for c in 0..=t {
                    let mut a0 = out[res_off + g_end + c];
                    for k in 0..ni {
                        a0 += mat[r_i[k] + g_end + c] * s_i[k];
                    }
                    out[res_off + g_end + c] = a0;
                }
            }
        }
    } else {
        for j in 0..rows {
            let dj = diag.map_or(1.0, |d| d[j]);
            if dj == 0.0 {
                continue;
            }
            let row = &mat[(j * cols)..((j + 1) * cols)];
            for i in 0..cols {
                let tmp = row[i];
                if tmp != 0.0 {
                    let s = tmp * dj;
                    let dst_off = i * cols;
                    for c in 0..=i {
                        out[dst_off + c] += row[c] * s;
                    }
                }
            }
        }
    }

    if fill_upper {
        for i in 0..cols {
            for j in (i + 1)..cols {
                out[i * cols + j] = out[j * cols + i];
            }
        }
    }
}
