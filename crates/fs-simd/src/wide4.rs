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
