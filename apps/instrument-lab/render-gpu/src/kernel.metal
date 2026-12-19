// fs-vkplate's time step (crates/fs-vkplate/src/lib.rs, Instrument::step) as ONE persistent Metal kernel.
//
// Compile-time knobs prepended by metal.rs:
//   GB          simulations per pass over a dense Airy inverse (16 for f32, 4 for df)
//   AIRY_F32    1 => Airy inverse stored and applied in FP32; 0 => double-float df
//   STATE_F32   1 => difference-form FP32 bulk (D/Dn in float, stencils on W.hi in float,
//                    W kept as compensated (hi, lo) df pair);
//               0 => difference-form double-float df everywhere (48-bit accuracy)
//   STENCIL_F32 1 => when STATE_F32==1, evaluate lapE/stfE on W.hi in pure FP32;
//               0 => evaluate lapE/stfE with df accumulation on (W.hi, W.lo) (zero cond(L) loss, still 100% FP32 ALU)
//   BENDING_ROOT_ROWS_PER_NODE  matches fs_vkplate::BENDING_ROOT_ROWS_PER_NODE
//   SLOPPY_ADD  optional faster df addition (relative to operands)
//
// All threadgroups stay resident for the whole launch and meet at a two-level atomic grid barrier
// (coherent(device) mutable state buffers, fast-math disabled). If Metal ever leaves a threadgroup
// unscheduled, SPIN_LIMIT sets bar[BAR_ABORT] = 1, every threadgroup exits cleanly, and the host
// replays the launch from its saved state snapshot.

#include <metal_stdlib>
using namespace metal;

#define TPB 256
#define NW 8
#define WIDE 32
#define BAR_ABORT (33 * 64)
#define SPIN_LIMIT (1u << 21)

struct df {
  float hi;
  float lo;
};

static inline df mk(float h, float l) {
  df x;
  x.hi = h;
  x.lo = l;
  return x;
}

static inline df df_from_f(float h) {
  return mk(h, 0.0f);
}

static inline df quick_two_sum(float a, float b) {
  float s = a + b;
  return mk(s, b - (s - a));
}

static inline df two_sum(float a, float b) {
  float s = a + b;
  float v = s - a;
  return mk(s, (a - (s - v)) + (b - v));
}

#ifdef SLOPPY_ADD
static inline df operator+(df a, df b) {
  df s = two_sum(a.hi, b.hi);
  return quick_two_sum(s.hi, s.lo + (a.lo + b.lo));
}
#else
static inline df operator+(df a, df b) {
  df s = two_sum(a.hi, b.hi);
  df t = two_sum(a.lo, b.lo);
  s = quick_two_sum(s.hi, s.lo + t.hi);
  return quick_two_sum(s.hi, s.lo + t.lo);
}
#endif

static inline df operator-(df a) {
  return mk(-a.hi, -a.lo);
}

static inline df operator-(df a, df b) {
  return a + (-b);
}

static inline df operator*(df a, df b) {
  float p = a.hi * b.hi;
  float e = fma(a.hi, b.hi, -p);
  e = fma(a.hi, b.lo, e);
  e = fma(a.lo, b.hi, e);
  return quick_two_sum(p, e);
}

static inline df df_mul_f(df a, float b) {
  float p = a.hi * b;
  float e = fma(a.hi, b, -p);
  e = fma(a.lo, b, e);
  return quick_two_sum(p, e);
}

static inline df df_add_f(df a, float b) {
  df s = two_sum(a.hi, b);
  return quick_two_sum(s.hi, s.lo + a.lo);
}

static inline df df_div(df a, df b) {
  float q1 = a.hi / b.hi;
  df r = a - df_mul_f(b, q1);
  float q2 = r.hi / b.hi;
  r = r - df_mul_f(b, q2);
  float q3 = r.hi / b.hi;
  df s = quick_two_sum(q1, q2);
  return df_add_f(s, q3);
}

static inline df operator/(df a, df b) {
  return df_div(a, b);
}

static inline bool df_lt(df a, df b) {
  return a.hi < b.hi || (a.hi == b.hi && a.lo < b.lo);
}

static inline bool df_le(df a, df b) {
  return a.hi < b.hi || (a.hi == b.hi && a.lo <= b.lo);
}

static inline bool df_gt(df a, df b) {
  return df_lt(b, a);
}

static inline bool df_ge(df a, df b) {
  return df_le(b, a);
}

static inline bool df_is_zero(df a) {
  return a.hi == 0.0f && a.lo == 0.0f;
}

static inline bool df_is_pos(df a) {
  return a.hi > 0.0f || (a.hi == 0.0f && a.lo > 0.0f);
}

static inline bool df_is_le_zero(df a) {
  return a.hi < 0.0f || (a.hi == 0.0f && a.lo <= 0.0f);
}

static inline bool df_isfinite(df a) {
  return isfinite(a.hi) && isfinite(a.lo);
}

static inline bool df_isnan(df a) {
  return isnan(a.hi) || isnan(a.lo);
}

static inline df df_abs(df a) {
  return (a.hi < 0.0f || (a.hi == 0.0f && a.lo < 0.0f)) ? -a : a;
}

static inline df df_max(df a, df b) {
  if (df_isnan(a)) return b;
  if (df_isnan(b)) return a;
  return df_lt(a, b) ? b : a;
}

static inline df df_min(df a, df b) {
  if (df_isnan(a)) return b;
  if (df_isnan(b)) return a;
  return df_lt(b, a) ? b : a;
}

static inline df df_sqrt(df a) {
  if (df_is_le_zero(a)) return mk(0.0f, 0.0f);
  float x = sqrt(a.hi);
  df ax = df_div(a, mk(x, 0.0f));
  return df_mul_f(df_add_f(ax, x), 0.5f);
}

// High-precision exp/log/pow for general Hertz contact exponents (alpha != 1.5).
static inline df df_exp(df x) {
  // ln(2) split into double-float: 0.6931471805599453094172
  const df LN2 = mk(0.6931471824645996f, -1.904654299957768e-09f);
  const df INV6 = mk(0.1666666716337204f, -4.967053731369575e-09f);
  const df INV24 = mk(0.0416666679084301f, -1.2417634328423938e-09f);
  const df INV120 = mk(0.008333333767950535f, -4.346172014889745e-10f);
  const df INV720 = mk(0.0013888889225199819f, -3.363109297278246e-11f);
  if (x.hi > 88.0f) return mk(INFINITY, 0.0f);
  if (x.hi < -88.0f) return mk(0.0f, 0.0f);
  int k = (int)rint(x.hi / 0.6931471824645996f);
  df r = x - df_mul_f(LN2, (float)k);
  // Degree-11 Horner over |r| <= 0.347 => remainder < 1e-14.
  df acc = mk(1.0f / 39916800.0f, 0.0f);
  acc = df_add_f(acc * r, 1.0f / 3628800.0f);
  acc = df_add_f(acc * r, 1.0f / 362880.0f);
  acc = df_add_f(acc * r, 1.0f / 40320.0f);
  acc = df_add_f(acc * r, 1.0f / 5040.0f);
  acc = acc * r + INV720;
  acc = acc * r + INV120;
  acc = acc * r + INV24;
  acc = acc * r + INV6;
  acc = df_add_f(acc * r, 0.5f);
  acc = df_add_f(acc * r, 1.0f);
  acc = df_add_f(acc * r, 1.0f);
  return mk(ldexp(acc.hi, k), ldexp(acc.lo, k));
}

static inline df df_expm1(df x) {
  if (fabs(x.hi) < 1e-3f) {
    const df INV6 = mk(0.1666666716337204f, -4.967053731369575e-09f);
    const df INV24 = mk(0.0416666679084301f, -1.2417634328423938e-09f);
    const df INV120 = mk(0.008333333767950535f, -4.346172014889745e-10f);
    df acc = INV120;
    acc = acc * x + INV24;
    acc = acc * x + INV6;
    acc = df_add_f(acc * x, 0.5f);
    acc = df_add_f(acc * x, 1.0f);
    return acc * x;
  }
  return df_exp(x) - mk(1.0f, 0.0f);
}

static inline df df_log(df a) {
  df y = mk(log(a.hi), 0.0f);
  // One Newton step doubles precision from 24 to ~48 bits.
  return y + (a * df_exp(-y) - mk(1.0f, 0.0f));
}

static inline df df_log1p(df z) {
  if (fabs(z.hi) < 1e-3f) {
    const df INV3 = mk(0.3333333432674408f, -9.93410746273915e-09f);
    const df INV5 = mk(0.20000000298023224f, -2.9802322387695312e-09f);
    const df NEG_INV6 = mk(-0.1666666716337204f, 4.967053731369575e-09f);
    df acc = NEG_INV6;
    acc = acc * z + INV5;
    acc = df_add_f(acc * z, -0.25f);
    acc = acc * z + INV3;
    acc = df_add_f(acc * z, -0.5f);
    acc = df_add_f(acc * z, 1.0f);
    return acc * z;
  }
  return df_log(df_add_f(z, 1.0f));
}

static inline df df_pow(df a, df p) {
  if (df_is_le_zero(a)) return mk(0.0f, 0.0f);
  return df_exp(p * df_log(a));
}

static inline df df_from_i64(long v) {
  // Split exact integer (for step index gstep) into (hi, lo).
  float hi = (float)v;
  long rem = v - (long)hi;
  return mk(hi, (float)rem);
}

// Two-level atomic grid barrier (from render-gpu-piano/src/metal.rs).
static inline bool grid_sync(device atomic_uint* bar, uint nblk, uint tg, int tid, threadgroup int* flag) {
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  if (tid == 0) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    device atomic_uint* gw = &bar[32 * 64];
    const uint gen = atomic_load_explicit(gw, memory_order_relaxed);
    const uint c = tg / 8u, groups = (nblk + 7u) / 8u, members = min(8u, nblk - c * 8u);
    bool released = false;
    int ok = 1;
    if (atomic_fetch_add_explicit(&bar[(1u + c) * 64u], 1u, memory_order_relaxed) % members == members - 1u) {
      if (atomic_fetch_add_explicit(&bar[0], 1u, memory_order_relaxed) % groups == groups - 1u) {
        atomic_fetch_add_explicit(gw, 1u, memory_order_relaxed);
        released = true;
      }
    }
    if (!released) {
      uint spins = 0u;
      while (atomic_load_explicit(gw, memory_order_relaxed) == gen) {
        spins++;
        if ((spins & 1023u) == 0u && atomic_load_explicit(&bar[BAR_ABORT], memory_order_relaxed) != 0u) {
          ok = 0;
          break;
        }
        if (spins > SPIN_LIMIT) {
          atomic_store_explicit(&bar[BAR_ABORT], 1u, memory_order_relaxed);
          ok = 0;
          break;
        }
      }
    }
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    *flag = ok;
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  return *flag != 0;
}

#define GRID_SYNC() do { if (!grid_sync(bar, nblk, blk, tid, &gflag)) return; } while (0)

static inline df bfly(df x) {
  for (ushort m = 16; m >= 1; m >>= 1) {
    x = x + mk(simd_shuffle_xor(x.hi, m), simd_shuffle_xor(x.lo, m));
  }
  return x;
}

static inline df warp_down(df x) {
  for (ushort m = 16; m >= 1; m >>= 1) {
    x = x + mk(simd_shuffle_down(x.hi, m), simd_shuffle_down(x.lo, m));
  }
  return x;
}

static inline void block_sum_n(thread df* v, int nv, threadgroup df (*sh)[NW], int tid) {
  const int lane = tid & 31, warp = tid >> 5;
  for (int k = 0; k < nv; k++) {
    df a = warp_down(v[k]);
    if (lane == 0) sh[k][warp] = a;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (warp == 0) {
    for (int k = 0; k < nv; k++) {
      df a = lane < NW ? sh[k][lane] : mk(0.0f, 0.0f);
      for (ushort off = 4; off >= 1; off >>= 1) {
        a = a + mk(simd_shuffle_down(a.hi, off), simd_shuffle_down(a.lo, off));
      }
      v[k] = a;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Parameter block matching metal.rs::MetalParams (all 32-bit/64-bit aligned).
struct MetalParams {
  int B, NT, NB, NC, NI, NCI, NMD, NM, NCON, NCB;
  int NFR, NFB, NCAV, NRAD, NLINK, NDRV, NVK, RINGTOT;
  int NROWS, NCN, NSEG, KL, KS, KG;
  int steps, n0, gstep0, _pad0;
  df k, rate, gas_density, gas_bulk_modulus;

  // Offsets into const device df* cr
  int o_bias, o_ia, o_cw, o_cwp, o_cself, o_cs1, o_ms0, o_mass, o_z0;
  int o_lapE_val, o_stfE_val, o_visc_val, o_vroot_val;
  int o_bh, o_bih2, o_bs1, o_bten, o_bber, o_bairm, o_barea, o_beh;
  int o_crest, o_q_weight, o_wg_weight;
  int o_cav_vol, o_port_area, o_port_len, o_port_res, o_rad_res;
  int o_lk_k, o_lk_c, o_dv_t, o_dv_v;
  int o_ct_w, o_ct_gap, o_ct_kk, o_ct_alpha, o_ct_mu, o_ct_comp;
  int o_fr_w, o_fr_mu, o_fr_cxx, o_fr_cyy, o_fr_cxy;
  int o_st_time, o_st_speed, o_st_clear;
  int o_md_w, o_pt_lo, o_pt_hi, o_mic_tau;
  int o_airy_df;

  // Offsets into const device float* cf (FP32 mirrors for fast bulk stencils + airy32)
  int of_bias, of_ia, of_cwp, of_cself, of_cs1, of_mass, of_z0;
  int of_lapE_val, of_stfE_val, of_visc_val;
  int of_bh, of_bih2, of_bs1, of_bten, of_beh;
  int of_crest, of_q_weight, of_wg_weight;
  int of_airy32;

  // Offsets into const device int* ci
  int oi_node_body;
  int oi_lapE_col, oi_stfE_col, oi_gtE_core, oi_gtE_slot;
  int oi_visc_ptr, oi_visc_col, oi_vroot_ptr, oi_vroot_col, oi_bviscous, oi_bstiff;
  int oi_bvk, oi_bcoff, oi_bnc, oi_bitem0, oi_bitem1, oi_bcitem0, oi_bcitem1, oi_bcav, oi_brad;
  int oi_cnb, oi_vk_body, oi_bweak, oi_q_ptr, oi_q_a, oi_q_b, oi_wg_ptr, oi_wg_core, oi_wg_other;
  int oi_item_body, oi_item_start, oi_item_len, oi_citem_body, oi_citem_start, oi_citem_len;
  int oi_cav_hptr, oi_cav_head, oi_cav_port, oi_rad_ptr, oi_rad_body;
  int oi_lk_a, oi_lk_b, oi_lnk_ptr, oi_lnk_idx, oi_dv_ptr, oi_drv_ptr, oi_drv_idx;
  int oi_cnode, oi_cn_node, oi_cn_body;
  int oi_ct_a0, oi_ct_b0, oi_ct_end, oi_ct_node, oi_ct_fx, oi_cb_ptr, oi_cb_idx, oi_ct_has_friction, oi_bc_ptr, oi_bc_idx;
  int oi_fr_x0, oi_fr_y0, oi_fr_end, oi_fr_node, oi_fr_contact, oi_fb_ptr, oi_fb_idx;
  int oi_st_ptr, oi_st_body, oi_st_contact;
  int oi_seg_q0, oi_md_seg, oi_md_node, oi_md_mic, oi_md_delay, oi_mic_roff, oi_mic_rmask;
  int oi_pt_ptr, oi_pt_cav, oi_pt_delay;

  // Offsets into coherent(device) device df* sr
  int os_W, os_D0, os_D1, os_LW, os_F, os_G, os_TMP;
  int os_Q, os_CXX, os_CYY, os_CXY, os_AF;
  int os_psiA, os_rprevA, os_budgetA, os_psi1, os_rprev1, os_savf, os_viscous_dissipated;
  int os_p1, os_p3, os_pc3, os_p4, os_p7;
  int os_port_x, os_port_u, os_port_du, os_LF;
  int os_ct_force, os_ct_dnow, os_ct_peak, os_fr_force;
  int os_wmat, os_ct_cg, os_ct_cu;
  int os_seg_part, os_ring, os_mic_hp;

  // Offsets into coherent(device) device float* sf
  int osf_D0, osf_D1, osf_QF, osf_AF;

  // Offsets into coherent(device) device int* si
  int osi_ct_active, osi_st_cursor;
};

static inline void wsums_n(thread df* out, int nk, coherent(device) const device df* part,
                           int stride, int k0, int i0, int i1, int s, int NI, int lane) {
  df a[5];
  for (int k = 0; k < nk; k++) a[k] = mk(0.0f, 0.0f);
  for (int it = i0 + lane; it < i1; it += 32) {
    coherent(device) const device df* r = part + ((long)s * NI + it) * stride + k0;
    for (int k = 0; k < nk; k++) a[k] = a[k] + r[k];
  }
  for (int k = 0; k < nk; k++) out[k] = bfly(a[k]);
}

// Read/write current increment D (step n: D = W_n - W_{n-1}) and next increment Dn (W_{n+1} - W_n).
static inline df load_d(constant MetalParams& p, coherent(device) const device df* sr,
                        coherent(device) const device float* sf, int parity, long idx) {
#if STATE_F32
  int off = (parity == 0) ? p.osf_D0 : p.osf_D1;
  return df_from_f(sf[off + idx]);
#else
  int off = (parity == 0) ? p.os_D0 : p.os_D1;
  return sr[off + idx];
#endif
}

static inline void store_d(constant MetalParams& p, coherent(device) device df* sr,
                           coherent(device) device float* sf, int parity, long idx, df val) {
#if STATE_F32
  int off = (parity == 0) ? p.osf_D0 : p.osf_D1;
  sf[off + idx] = val.hi + val.lo;
#else
  int off = (parity == 0) ? p.os_D0 : p.os_D1;
  sr[off + idx] = val;
#endif
}

// Same variable-mass edge flux as Csr::mass_flux_correction, operating directly on D = W - Wp.
static inline df mass_flux_correction(constant MetalParams& p, const device df* cr,
                                      const device int* ci, coherent(device) const device df* sr,
                                      coherent(device) const device float* sf,
                                      int parity, int i, long o) {
  const df xi = load_d(p, sr, sf, parity, o + i);
  const df mi = cr[p.o_mass + i];
  df correction = mk(0.0f, 0.0f);
  for (int q = 0; q < p.KL; q++) {
    const int j = ci[p.oi_lapE_col + (long)q * p.NT + i];
    const df dj = load_d(p, sr, sf, parity, o + j);
    const df term = df_mul_f(cr[p.o_lapE_val + (long)q * p.NT + i], 0.5f)
                    * (cr[p.o_mass + j] - mi) * (dj - xi);
    correction = correction + term;
  }
  return correction;
}

// One row's share of x' L_M x, x = Wn - Wp = Dn + D.
static inline df mass_flux_quadratic(constant MetalParams& p, const device df* cr,
                                     const device int* ci, coherent(device) const device df* sr,
                                     coherent(device) const device float* sf,
                                     int parity, int i, long o) {
  const df xi = load_d(p, sr, sf, 1 - parity, o + i) + load_d(p, sr, sf, parity, o + i);
  const df mi = cr[p.o_mass + i];
  df boundary = mk(0.0f, 0.0f);
  df value = mk(0.0f, 0.0f);
  for (int q = 0; q < p.KL; q++) {
    const int j = ci[p.oi_lapE_col + (long)q * p.NT + i];
    const df weight = cr[p.o_lapE_val + (long)q * p.NT + i];
    boundary = boundary + weight;
    if (j > i) {
      const df xj = load_d(p, sr, sf, 1 - parity, o + j) + load_d(p, sr, sf, parity, o + j);
      const df diff = xi - xj;
      const df avg_m = df_mul_f(mi + cr[p.o_mass + j], 0.5f);
      value = value - weight * avg_m * (diff * diff);
    }
  }
  return value + boundary * mi * (xi * xi);
}

// Secant of d_+^(alpha+1)/(alpha+1), matching fs-vkplate power_secant in 48-bit df.
static inline void power_secant(df d, df previous, df alpha, thread df& value, thread df& derivative) {
  if (df_is_le_zero(d) && df_is_le_zero(previous)) {
    value = mk(0.0f, 0.0f);
    derivative = mk(0.0f, 0.0f);
    return;
  }
  const bool is_hertz = (alpha.hi == 1.5f && alpha.lo == 0.0f);
  if (df_is_le_zero(previous)) {
    const df den = d - previous;
    if (is_hertz) {
      const df root = df_sqrt(d);
      const df ratio = d / den;
      value = df_mul_f(d * root * ratio, 0.4f);
      derivative = df_mul_f(root * ratio * (df_from_f(2.5f) - ratio), 0.4f);
      return;
    }
    const df ap1 = df_add_f(alpha, 1.0f);
    const df pw = df_pow(d, alpha);
    value = (d * pw) / (ap1 * den);
    derivative = (pw * (alpha * d - ap1 * previous)) / (ap1 * den * den);
    return;
  }
  if (df_is_le_zero(d)) {
    const df den = previous - d;
    if (is_hertz) {
      const df root = df_sqrt(previous);
      const df ratio = previous / den;
      value = df_mul_f(previous * root * ratio, 0.4f);
      derivative = df_mul_f(root * ratio * ratio, 0.4f);
      return;
    }
    const df ap1 = df_add_f(alpha, 1.0f);
    const df pot = df_pow(previous, ap1) / ap1;
    value = pot / den;
    derivative = pot / (den * den);
    return;
  }
  if (is_hertz) {
    df a = df_sqrt(d), b = df_sqrt(previous);
    const df m = df_max(a, b);
    a = a / m;
    b = b / m;
    const df a2 = a * a, b2 = b * b, sum = a + b;
    const df num = a2 * a2 + a2 * a * b + a2 * b2 + a * b2 * b + b2 * b2;
    const df dnum = df_mul_f(a2 * a, 3.0f) + df_mul_f(a2 * b, 6.0f) + df_mul_f(a * b2, 4.0f) + df_mul_f(b2 * b, 2.0f);
    value = df_mul_f(m * m * m * num, 0.4f) / sum;
    derivative = df_mul_f(m * dnum, 0.2f) / (sum * sum);
    return;
  }
  const df z = (d - previous) / previous;
  const df base = df_pow(previous, alpha);
  const float scale_check = fabs(z.hi) * max(fabs(alpha.hi), 1.0f);
  if (scale_check < 1e-3f) {
    const df a2 = alpha * (alpha - df_from_f(1.0f));
    const df a3 = a2 * (alpha - df_from_f(2.0f));
    const df a4 = a3 * (alpha - df_from_f(3.0f));
    const df a5 = a4 * (alpha - df_from_f(4.0f));
    df poly_v = a5 / df_from_f(720.0f);
    poly_v = a4 / df_from_f(120.0f) + z * poly_v;
    poly_v = a3 / df_from_f(24.0f) + z * poly_v;
    poly_v = a2 / df_from_f(6.0f) + z * poly_v;
    poly_v = df_mul_f(alpha, 0.5f) + z * poly_v;
    value = base * df_add_f(z * poly_v, 1.0f);
    df poly_d = a5 / df_from_f(144.0f);
    poly_d = a4 / df_from_f(30.0f) + z * poly_d;
    poly_d = a3 / df_from_f(8.0f) + z * poly_d;
    poly_d = a2 / df_from_f(3.0f) + z * poly_d;
    poly_d = df_mul_f(alpha, 0.5f) + z * poly_d;
    derivative = (base / previous) * poly_d;
  } else {
    const df ap1 = df_add_f(alpha, 1.0f);
    const df delta = df_expm1(ap1 * df_log1p(z));
    value = (base * delta) / (ap1 * z);
    derivative = (base / previous) * (ap1 * z * df_pow(df_add_f(z, 1.0f), alpha) - delta) / (ap1 * z * z);
  }
}

static inline void contact_phi(df d, df previous, df kk, df alpha, df mu, df k,
                               thread df& value, thread df& derivative) {
  df elastic, elastic_derivative;
  power_secant(d, previous, alpha, elastic, elastic_derivative);
  const df damping_rate = mu / df_mul_f(k, 2.0f);
  const df damp = df_add_f(damping_rate * (d - previous), 1.0f);
  value = kk * elastic * damp;
  if (df_is_le_zero(value)) {
    value = mk(0.0f, 0.0f);
    derivative = mk(0.0f, 0.0f);
  } else {
    derivative = kk * (elastic_derivative * damp + elastic * damping_rate);
  }
}

static inline df contact_force(df d_pred, df comp, df force, df previous, df kk, df alpha,
                               df mu, int fixed_exit, df k) {
  if (df_isnan(d_pred) || df_isnan(previous) || (df_is_le_zero(d_pred) && df_is_le_zero(previous))) {
    return mk(0.0f, 0.0f);
  }
  df lo = mk(0.0f, 0.0f), hi, unused;
  contact_phi(d_pred, previous, kk, alpha, mu, k, hi, unused);
  if (df_is_le_zero(hi)) return mk(0.0f, 0.0f);
  df x = (df_is_pos(force) && df_lt(force, hi)) ? force : df_mul_f(hi, 0.5f);
  for (int it = 0; it < 60; it++) {
    df v, dv;
    contact_phi(d_pred - comp * x, previous, kk, alpha, mu, k, v, dv);
    df g = x - v;
    if (df_is_zero(g)) return x;
    if (df_is_pos(g)) hi = x;
    else lo = x;
    df next = x - g / df_add_f(comp * dv, 1.0f);
    bool eq_x = (next.hi == x.hi && next.lo == x.lo);
    if (!((df_gt(next, lo) && df_lt(next, hi)) || (fixed_exit != 0 && eq_x))) {
      next = df_mul_f(lo + hi, 0.5f);
    }
    df tol_n = df_mul_f(df_max(df_abs(next), mk(1e-30f, 0.0f)), 1e-12f);
    df tol_h = df_mul_f(df_max(hi, mk(1e-30f, 0.0f)), 1e-12f);
    bool done = df_le(df_abs(next - x), tol_n) || df_le(hi - lo, tol_h);
    x = next;
    if (done) break;
  }
  return x;
}

static inline df slot_val(int slot, df xx, df yy, df xy) {
  df gx = df_mul_f(xy, -0.5f);
  switch (slot) {
    case 1:
    case 2:
      return yy;
    case 0:
      return df_mul_f(yy + xx, -2.0f);
    case 3:
    case 4:
      return xx;
    case 5:
    case 8:
      return gx;
    default:
      return -gx;
  }
}

static inline df cavity_pressure(constant MetalParams& p, const device df* cr, const device int* ci,
                                 coherent(device) const device df* sr, int c, int s, int par, int lane) {
  df dv = mk(0.0f, 0.0f);
  for (int q = ci[p.oi_cav_hptr + c]; q < ci[p.oi_cav_hptr + c + 1]; q++) {
    const int hb = ci[p.oi_cav_head + q];
    df sw[1];
    wsums_n(sw, 1, sr + p.os_p1, 4, 1, ci[p.oi_bitem0 + hb], ci[p.oi_bitem1 + hb], s, p.NI, lane);
    const df h = cr[p.o_bh + hb];
    dv = dv + sw[0] * (h * h);
  }
  const df xport = ci[p.oi_cav_port + c] ? sr[p.os_port_x + ((long)par * p.B + s) * p.NCAV + c] : mk(0.0f, 0.0f);
  return (-p.gas_bulk_modulus / cr[p.o_cav_vol + c]) * (dv + xport);
}

static inline df rad_value(constant MetalParams& p, const device df* cr, const device int* ci,
                           coherent(device) const device df* sr, int r, int s, int lane) {
  df q = mk(0.0f, 0.0f);
  for (int e = ci[p.oi_rad_ptr + r]; e < ci[p.oi_rad_ptr + r + 1]; e++) {
    const int bi = ci[p.oi_rad_body + e];
    df sd[1];
    wsums_n(sd, 1, sr + p.os_p1, 4, 2, ci[p.oi_bitem0 + bi], ci[p.oi_bitem1 + bi], s, p.NI, lane);
    const df h = cr[p.o_bh + bi];
    q = q + (sd[0] / p.k) * (h * h);
  }
  return (-cr[p.o_rad_res + r]) * q;
}

static inline df drive_at(constant MetalParams& p, const device df* cr, const device int* ci, int d, df t) {
  const int k0 = ci[p.oi_dv_ptr + d], k1 = ci[p.oi_dv_ptr + d + 1];
  if (k1 == k0 || df_le(t, cr[p.o_dv_t + k0])) {
    return k1 > k0 ? cr[p.o_dv_v + k0] : mk(0.0f, 0.0f);
  }
  for (int q = k0; q + 1 < k1; q++) {
    if (df_le(t, cr[p.o_dv_t + q + 1])) {
      const df t0 = cr[p.o_dv_t + q], t1 = cr[p.o_dv_t + q + 1];
      const df v0 = cr[p.o_dv_v + q], v1 = cr[p.o_dv_v + q + 1];
      const df uu = (t - t0) / (t1 - t0);
      return v0 + uu * (v1 - v0);
    }
  }
  return cr[p.o_dv_v + k1 - 1];
}

struct Pred {
  df ir, sc, extra, mu, h2, psi1, rprev1;
  int scale;
};

static inline Pred predict_scalars(constant MetalParams& p, const device df* cr, const device int* ci,
                                   coherent(device) const device df* sr, int s, int b, int lane) {
  Pred r;
  const df k2 = p.k * p.k;
  const df h = cr[p.o_bh + b], h2 = h * h;
  r.h2 = h2;
  const int i0 = ci[p.oi_bitem0 + b], i1 = ci[p.oi_bitem1 + b];
  const bool vk = ci[p.oi_bvk + b] != 0;
  const bool ber = df_is_pos(cr[p.o_bber + b]);
  const bool nl = vk || ber;
  const long ob = (long)s * p.NB + b;
  df psi = sr[p.os_psiA + ob];
  const df rprev = sr[p.os_rprevA + ob];
  const df budget = sr[p.os_budgetA + ob];
  df s1[4], fq[1], gw[1];
  wsums_n(s1, 4, sr + p.os_p1, 4, 0, i0, i1, s, p.NI, lane);
  wsums_n(gw, 1, sr + p.os_p3, 1, 0, i0, i1, s, p.NI, lane);
  wsums_n(fq, 1, sr + p.os_pc3, 1, 0, ci[p.oi_bcitem0 + b], ci[p.oi_bcitem1 + b], s, p.NCI, lane);
  r.scale = 0;
  r.ir = mk(0.0f, 0.0f);
  r.rprev1 = rprev;
  if (nl) {
    df v = mk(0.0f, 0.0f);
    if (ber) v = v + df_mul_f(cr[p.o_bber + b], 0.25f) * (s1[0] * s1[0]);
    if (vk) v = v + (h2 / df_mul_f(cr[p.o_beh + b], 2.0f)) * fq[0];
    v = df_max(v, mk(0.0f, 0.0f));
    df root = df_sqrt(df_mul_f(v, 2.0f));
    if (vk) {
      df target = df_mul_f(root + rprev, 0.5f);
      if (df_gt(psi, target)) {
        psi = target;
      } else {
        psi = df_min(df_sqrt(psi * psi + df_mul_f(budget, 2.0f)), target);
      }
      r.rprev1 = root;
    }
    if (df_is_pos(root)) {
      r.ir = df_from_f(1.0f) / root;
      r.scale = 1;
    }
  }
  r.psi1 = psi;
  df gwp = r.scale ? (gw[0] * r.ir) : mk(0.0f, 0.0f);
  r.sc = psi - df_mul_f(gwp, 0.25f);
  const df airm = cr[p.o_bairm + b];
  const df area = cr[p.o_barea + b];
  r.mu = df_is_pos(airm) ? (airm / (area * area * k2)) : mk(0.0f, 0.0f);
  df vol_prev = df_is_pos(r.mu) ? (s1[3] * h2) : mk(0.0f, 0.0f);
  r.extra = df_is_pos(r.mu) ? (r.mu * h2 * vol_prev) : mk(0.0f, 0.0f);
  return r;
}

static inline void woodbury(constant MetalParams& p, const device df* cr, const device int* ci,
                            coherent(device) const device df* sr, int s, int b, int lane,
                            thread df& cg, thread df& cu,
                            thread df& w11, thread df& w12, thread df& w22) {
  const df k2 = p.k * p.k;
  const bool scale = df_is_pos(sr[p.os_savf + (long)s * p.NB + b]);
  const df airm = cr[p.o_bairm + b];
  const df area = cr[p.o_barea + b];
  const df mu = df_is_pos(airm) ? (airm / (area * area * k2)) : mk(0.0f, 0.0f);
  df a[5];
  wsums_n(a, 5, sr + p.os_p4, 5, 0, ci[p.oi_bitem0 + b], ci[p.oi_bitem1 + b], s, p.NI, lane);
  const df gy = a[0], gzg = a[1], gzu = a[2], uy = a[3], uzu = a[4];
  cg = mk(0.0f, 0.0f);
  cu = mk(0.0f, 0.0f);
  w11 = mk(0.0f, 0.0f);
  w12 = mk(0.0f, 0.0f);
  w22 = mk(0.0f, 0.0f);
  const bool has_mu = df_is_pos(mu);
  if (scale && !has_mu) {
    w11 = df_from_f(1.0f) / df_add_f(gzg, 4.0f);
    cg = gy * w11;
  } else if (!scale && has_mu) {
    w22 = df_from_f(1.0f) / ((df_from_f(1.0f) / mu) + uzu);
    cu = uy * w22;
  } else if (scale && has_mu) {
    const df a11 = df_add_f(gzg, 4.0f);
    const df a12 = gzu;
    const df a22 = (df_from_f(1.0f) / mu) + uzu;
    const df det = a11 * a22 - a12 * a12;
    w11 = a22 / det;
    w12 = (-a12) / det;
    w22 = a11 / det;
    cg = w11 * gy + w12 * uy;
    cu = w12 * gy + w22 * uy;
  }
}

template <int NG>
static inline void airy_rows(constant MetalParams& p, const device df* cr, const device float* cf,
                             const device int* ci, const device long* cl,
                             coherent(device) device df* sr, coherent(device) device float* sf,
                             long gwarp, long nwarps, int lane) {
  const long B = p.B, NC = p.NC;
  for (long r = gwarp; r < p.NROWS; r += nwarps) {
    int v = 0;
    long row = r;
    while (row >= ci[p.oi_bnc + ci[p.oi_vk_body + v]]) {
      row -= ci[p.oi_bnc + ci[p.oi_vk_body + v]];
      v++;
    }
    const int b = ci[p.oi_vk_body + v];
    const long nc = ci[p.oi_bnc + b];
    const long coff = ci[p.oi_bcoff + b];
    for (long s0 = 0; s0 < B; s0 += NG) {
#if AIRY_F32
      const device float* M = cf + p.of_airy32 + cl[v] + row * nc;
      float part[NG];
      for (int g = 0; g < NG; g++) part[g] = 0.0f;
      for (long j = lane; j < nc; j += 32) {
        const float a = M[j];
        for (int g = 0; g < NG; g++) {
          part[g] = fma(a, sf[p.osf_QF + (s0 + g) * NC + coff + j], part[g]);
        }
      }
      for (int g = 0; g < NG; g++) {
        df x = df_from_f(part[g]);
        x = warp_down(x);
        if (lane == 0) {
          sr[p.os_AF + (s0 + g) * NC + coff + row] = x;
        }
      }
#else
      const device df* M = cr + p.o_airy_df + cl[v] + row * nc;
      df acc[NG];
      for (int g = 0; g < NG; g++) acc[g] = mk(0.0f, 0.0f);
      for (long j = lane; j < nc; j += 32) {
        const df a = M[j];
        for (int g = 0; g < NG; g++) {
          acc[g] = acc[g] + a * sr[p.os_Q + (s0 + g) * NC + coff + j];
        }
      }
      for (int g = 0; g < NG; g++) {
        df x = warp_down(acc[g]);
        if (lane == 0) {
          sr[p.os_AF + (s0 + g) * NC + coff + row] = x;
        }
      }
#endif
    }
  }
}

static inline void solve_contact(constant MetalParams& p, const device df* cr, const device int* ci,
                                 coherent(device) device df* sr, coherent(device) device float* sf,
                                 coherent(device) const device int* si, device atomic_int* any_friction,
                                 long s, int j, int parity) {
  const long o = s * p.NT, oj = s * p.NCON + j;
  if (!si[p.osi_ct_active + oj]) return;
  df d_pred = -cr[p.o_ct_gap + j];
  df previous = d_pred;
  int tb[4];
  df gy_b[4];
  df uy_b[4];
  int ntb = 0;
  for (int e = ci[p.oi_ct_a0 + j]; e < ci[p.oi_ct_b0 + j]; e++) {
    const int nd = ci[p.oi_ct_node + e];
    const df w = cr[p.o_ct_w + e];
    const df wcur = sr[p.os_W + o + nd];
    const df dn = load_d(p, sr, sf, 1 - parity, o + nd);
    const df dprev = load_d(p, sr, sf, parity, o + nd);
    d_pred = d_pred + w * (wcur + dn);
    previous = previous + w * (wcur - dprev);
    const int b = ci[p.oi_node_body + nd];
    const long ob = s * p.NB + b;
    const bool sav = df_is_pos(sr[p.os_savf + ob]);
    const bool has_mu = df_is_pos(cr[p.o_bairm + b]);
    if (sav || has_mu) {
      int k = 0;
      while (k < ntb && tb[k] != b) k++;
      if (k == ntb && ntb < 4) {
        tb[ntb] = b;
        gy_b[ntb] = mk(0.0f, 0.0f);
        uy_b[ntb] = mk(0.0f, 0.0f);
        ntb++;
      }
      if (k < ntb) {
        if (sav) gy_b[k] = gy_b[k] + w * sr[p.os_TMP + o + nd];
        if (has_mu) {
          const df h = cr[p.o_bh + b];
          uy_b[k] = uy_b[k] + w * (h * h) * cr[p.o_ia + nd];
        }
      }
    }
  }
  for (int e = ci[p.oi_ct_b0 + j]; e < ci[p.oi_ct_end + j]; e++) {
    const int nd = ci[p.oi_ct_node + e];
    const df w = cr[p.o_ct_w + e];
    const df wcur = sr[p.os_W + o + nd];
    const df dn = load_d(p, sr, sf, 1 - parity, o + nd);
    const df dprev = load_d(p, sr, sf, parity, o + nd);
    d_pred = d_pred - w * (wcur + dn);
    previous = previous - w * (wcur - dprev);
    const int b = ci[p.oi_node_body + nd];
    const long ob = s * p.NB + b;
    const bool sav = df_is_pos(sr[p.os_savf + ob]);
    const bool has_mu = df_is_pos(cr[p.o_bairm + b]);
    if (sav || has_mu) {
      int k = 0;
      while (k < ntb && tb[k] != b) k++;
      if (k == ntb && ntb < 4) {
        tb[ntb] = b;
        gy_b[ntb] = mk(0.0f, 0.0f);
        uy_b[ntb] = mk(0.0f, 0.0f);
        ntb++;
      }
      if (k < ntb) {
        if (sav) gy_b[k] = gy_b[k] - w * sr[p.os_TMP + o + nd];
        if (has_mu) {
          const df h = cr[p.o_bh + b];
          uy_b[k] = uy_b[k] - w * (h * h) * cr[p.o_ia + nd];
        }
      }
    }
  }
  df cg_u[4];
  df cu_u[4];
  df comp_corr = mk(0.0f, 0.0f);
  for (int k = 0; k < ntb; k++) {
    const long wm = (s * p.NB + tb[k]) * 3L;
    const df w11 = sr[p.os_wmat + wm];
    const df w12 = sr[p.os_wmat + wm + 1L];
    const df w22 = sr[p.os_wmat + wm + 2L];
    cg_u[k] = w11 * gy_b[k] + w12 * uy_b[k];
    cu_u[k] = w12 * gy_b[k] + w22 * uy_b[k];
    comp_corr = comp_corr + gy_b[k] * cg_u[k] + uy_b[k] * cu_u[k];
  }
  const df comp = cr[p.o_ct_comp + j] - comp_corr;
  const df f = contact_force(d_pred, comp, sr[p.os_ct_force + oj], previous, cr[p.o_ct_kk + j],
                             cr[p.o_ct_alpha + j], cr[p.o_ct_mu + j], ci[p.oi_ct_fx + j], p.k);
  if (df_is_pos(f)) {
    for (int e = ci[p.oi_ct_a0 + j]; e < ci[p.oi_ct_b0 + j]; e++) {
      const int nd = ci[p.oi_ct_node + e];
      df dn = load_d(p, sr, sf, 1 - parity, o + nd);
      dn = dn - cr[p.o_ct_w + e] * cr[p.o_ia + nd] * f;
      store_d(p, sr, sf, 1 - parity, o + nd, dn);
    }
    for (int e = ci[p.oi_ct_b0 + j]; e < ci[p.oi_ct_end + j]; e++) {
      const int nd = ci[p.oi_ct_node + e];
      df dn = load_d(p, sr, sf, 1 - parity, o + nd);
      dn = dn + cr[p.o_ct_w + e] * cr[p.o_ia + nd] * f;
      store_d(p, sr, sf, 1 - parity, o + nd, dn);
    }
    for (int k = 0; k < ntb; k++) {
      if (!df_is_zero(cg_u[k]) || !df_is_zero(cu_u[k])) {
        const long ob = s * p.NB + tb[k];
        sr[p.os_ct_cg + ob] = sr[p.os_ct_cg + ob] + f * cg_u[k];
        sr[p.os_ct_cu + ob] = sr[p.os_ct_cu + ob] + f * cu_u[k];
        atomic_exchange_explicit(&any_friction[1], 1, memory_order_relaxed);
      }
    }
  }
  sr[p.os_ct_peak + oj] = df_max(sr[p.os_ct_peak + oj], f);
  sr[p.os_ct_force + oj] = f;
  sr[p.os_ct_dnow + oj] = d_pred - comp * f;
  if (df_is_pos(f) && ci[p.oi_ct_has_friction + j] != 0) {
    atomic_exchange_explicit(any_friction, 1, memory_order_relaxed);
  }
}

static inline void solve_friction(constant MetalParams& p, const device df* cr, const device int* ci,
                                  coherent(device) device df* sr, coherent(device) device float* sf,
                                  coherent(device) const device int* si, long s, int r, int parity) {
  const long o = s * p.NT;
  const int c = ci[p.oi_fr_contact + r];
  const df nf = si[p.osi_ct_active + s * p.NCON + c] ? sr[p.os_ct_force + s * p.NCON + c] : mk(0.0f, 0.0f);
  if (!df_is_pos(nf) || df_is_le_zero(cr[p.o_fr_mu + r])) return;
  df dx = mk(0.0f, 0.0f), dy = mk(0.0f, 0.0f);
  for (int e = ci[p.oi_fr_x0 + r]; e < ci[p.oi_fr_y0 + r]; e++) {
    const int nd = ci[p.oi_fr_node + e];
    dx = dx + cr[p.o_fr_w + e] * load_d(p, sr, sf, 1 - parity, o + nd);
  }
  for (int e = ci[p.oi_fr_y0 + r]; e < ci[p.oi_fr_end + r]; e++) {
    const int nd = ci[p.oi_fr_node + e];
    dy = dy + cr[p.o_fr_w + e] * load_d(p, sr, sf, 1 - parity, o + nd);
  }
  const df cxx = cr[p.o_fr_cxx + r], cyy = cr[p.o_fr_cyy + r], cxy = cr[p.o_fr_cxy + r];
  const df det = cxx * cyy - cxy * cxy;
  if (!df_is_pos(det)) return;
  df fx = -(cyy * dx - cxy * dy) / det;
  df fy = -(cxx * dy - cxy * dx) / det;
  const df mag = df_sqrt(fx * fx + fy * fy);
  const df cap = cr[p.o_fr_mu + r] * nf;
  if (df_is_zero(cap)) return;
  if (!df_le(mag, cap)) {
    df lo = mk(0.0f, 0.0f);
    df hi = df_sqrt(dx * dx + dy * dy) / cap;
    df lambda = df_isfinite(mag) ? (hi * ((mag - cap) / mag)) : df_mul_f(hi, 0.5f);
    for (int it = 0; it < 64; it++) {
      const df a = cxx + lambda, b = cyy + lambda;
      const df determinant = a * b - cxy * cxy;
      fx = -(b * dx - cxy * dy) / determinant;
      fy = -(a * dy - cxy * dx) / determinant;
      const df norm = df_sqrt(fx * fx + fy * fy);
      const df residual = norm - cap;
      if (df_le(df_abs(residual), df_mul_f(cap, 1e-12f))) break;
      if (df_is_pos(residual)) lo = lambda;
      else hi = lambda;
      const df derivative = -(b * fx * fx - df_mul_f(cxy * fx * fy, 2.0f) + a * fy * fy) / (determinant * norm);
      const df next = lambda - residual / derivative;
      lambda = (df_gt(next, lo) && df_lt(next, hi)) ? next : df_mul_f(lo + hi, 0.5f);
    }
  }
  for (int e = ci[p.oi_fr_x0 + r]; e < ci[p.oi_fr_y0 + r]; e++) {
    const int nd = ci[p.oi_fr_node + e];
    df dn = load_d(p, sr, sf, 1 - parity, o + nd);
    dn = dn + cr[p.o_ia + nd] * cr[p.o_fr_w + e] * fx;
    store_d(p, sr, sf, 1 - parity, o + nd, dn);
  }
  for (int e = ci[p.oi_fr_y0 + r]; e < ci[p.oi_fr_end + r]; e++) {
    const int nd = ci[p.oi_fr_node + e];
    df dn = load_d(p, sr, sf, 1 - parity, o + nd);
    dn = dn + cr[p.o_ia + nd] * cr[p.o_fr_w + e] * fy;
    store_d(p, sr, sf, 1 - parity, o + nd, dn);
  }
}

kernel void vk_step(
    constant MetalParams& p [[buffer(0)]],
    const device df* cr [[buffer(1)]],
    const device float* cf [[buffer(2)]],
    const device int* ci [[buffer(3)]],
    const device long* cl [[buffer(4)]],
    coherent(device) device df* sr [[buffer(5)]],
    coherent(device) device float* sf [[buffer(6)]],
    coherent(device) device int* si [[buffer(7)]],
    device atomic_int* any_friction [[buffer(8)]],
    device df* out [[buffer(9)]],
    device atomic_uint* bar [[buffer(10)]],
    uint tid_ [[thread_position_in_threadgroup]],
    uint blk_ [[threadgroup_position_in_grid]],
    uint nblk_ [[threadgroups_per_grid]]) {
  threadgroup df sh[5][NW];
  threadgroup df sv[8];
  threadgroup df sbody[3 * 64];
  threadgroup Pred pr;
  threadgroup int gflag;

  const int tid = (int)tid_;
  const uint blk = blk_;
  const uint nblk = nblk_;
  const int lane = tid & 31, warp = tid >> 5;
  const long B = p.B, NT = p.NT, NI = p.NI, NCI = p.NCI, NC = p.NC;
  const df k = p.k;
  const long gwarp = ((long)blk * TPB + tid) >> 5;
  const long nwarps = ((long)nblk * TPB) >> 5;

  for (int it = 0; it < p.steps; it++) {
    const int n = p.n0 + it;
    const long gstep = (long)p.gstep0 + it;
    const int par = n & 1;
    const df t = df_from_i64(gstep) / p.rate;

    // ------------------------------------------------------------------ P1
    if (blk == 0u && tid == 0) {
      atomic_store_explicit(&any_friction[0], 0, memory_order_relaxed);
      atomic_store_explicit(&any_friction[1], 0, memory_order_relaxed);
    }
    for (long wi = (long)blk; wi < B * NI; wi += (long)nblk) {
      const int s = (int)(wi / NI), item = (int)(wi % NI);
      const int b = ci[p.oi_item_body + item];
      const int i = ci[p.oi_item_start + item] + tid;
      df v[4] = {mk(0.0f, 0.0f), mk(0.0f, 0.0f), mk(0.0f, 0.0f), mk(0.0f, 0.0f)};
      if (tid < ci[p.oi_item_len + item]) {
        const long o = (long)s * NT;
        const df w = sr[p.os_W + o + i];
        const df d = load_d(p, sr, sf, par, o + i);

#if STATE_F32 && STENCIL_F32
        float acc_lw = 0.0f;
        for (int q = 0; q < p.KL; q++) {
          const int col = ci[p.oi_lapE_col + (long)q * NT + i];
          acc_lw = fma(cf[p.of_lapE_val + (long)q * NT + i], sr[p.os_W + o + col].hi, acc_lw);
        }
        const df lw = df_from_f(acc_lw);
        sr[p.os_LW + o + i] = lw;
        float f_bulk = cf[p.of_bias + i] - cf[p.of_bten + b] * acc_lw;
        if (ci[p.oi_bstiff + b] != 0) {
          float a2 = 0.0f;
          for (int q = 0; q < p.KS; q++) {
            const int col = ci[p.oi_stfE_col + (long)q * NT + i];
            a2 = fma(cf[p.of_stfE_val + (long)q * NT + i], sr[p.os_W + o + col].hi, a2);
          }
          f_bulk -= a2;
        }
        sr[p.os_F + o + i] = df_from_f(f_bulk);
#else
        df lw = mk(0.0f, 0.0f);
        for (int q = 0; q < p.KL; q++) {
          const int col = ci[p.oi_lapE_col + (long)q * NT + i];
          lw = lw + cr[p.o_lapE_val + (long)q * NT + i] * sr[p.os_W + o + col];
        }
        sr[p.os_LW + o + i] = lw;
        df f = cr[p.o_bias + i] - cr[p.o_bten + b] * lw;
        if (ci[p.oi_bstiff + b] != 0) {
          df a2 = mk(0.0f, 0.0f);
          for (int q = 0; q < p.KS; q++) {
            const int col = ci[p.oi_stfE_col + (long)q * NT + i];
            a2 = a2 + cr[p.o_stfE_val + (long)q * NT + i] * sr[p.os_W + o + col];
          }
          f = f - a2;
        }
        sr[p.os_F + o + i] = f;
#endif
        if (df_is_pos(cr[p.o_bs1 + b])) {
          // L * (W - Wp) == L * D directly without cancellation!
          df ld = mk(0.0f, 0.0f);
          for (int q = 0; q < p.KL; q++) {
            const int col = ci[p.oi_lapE_col + (long)q * NT + i];
            ld = ld + cr[p.o_lapE_val + (long)q * NT + i] * load_d(p, sr, sf, par, o + col);
          }
          const df correction = mass_flux_correction(p, cr, ci, sr, sf, par, i, o);
          sr[p.os_TMP + o + i] = -(ld + correction / cr[p.o_mass + i]) * cr[p.o_bih2 + b];
        }
        v[0] = w * lw;
        v[1] = w;
        v[2] = d;
        v[3] = w + d; // 2*w - wp == w + d
      }
      block_sum_n(v, 4, sh, tid);
      if (tid == 0) {
        for (int kk = 0; kk < 4; kk++) {
          sr[p.os_p1 + ((long)s * NI + item) * 4 + kk] = v[kk];
        }
      }
    }

    for (long wi = (long)blk; wi < B * NCI; wi += (long)nblk) {
      const int s = (int)(wi / NCI), item = (int)(wi % NCI);
      const int c = ci[p.oi_citem_start + item] + tid;
      if (tid < ci[p.oi_citem_len + item]) {
        const int b = ci[p.oi_citem_body + item];
        const long o = (long)s * NT;
        const long oc = (long)s * NC + c;
        if (ci[p.oi_bweak + b] != 0) {
          df sum = mk(0.0f, 0.0f);
          for (int j = ci[p.oi_q_ptr + c]; j < ci[p.oi_q_ptr + c + 1]; j++) {
            const int a = ci[p.oi_q_a + j], dd = ci[p.oi_q_b + j];
            const df wa = sr[p.os_W + o + a], wd = sr[p.os_W + o + dd];
            sum = sum + cr[p.o_q_weight + j] * (wa * wd + cr[p.o_z0 + a] * wd + wa * cr[p.o_z0 + dd]);
          }
          const df qc = cr[p.o_beh + b] * sum;
          sr[p.os_Q + oc] = qc;
          sf[p.osf_QF + oc] = qc.hi + qc.lo;
          sr[p.os_CXX + oc] = mk(0.0f, 0.0f);
          sr[p.os_CYY + oc] = mk(0.0f, 0.0f);
          sr[p.os_CXY + oc] = mk(0.0f, 0.0f);
        } else {
          df u[9];
          for (int j = 0; j < 9; j++) {
            const int nb_idx = ci[p.oi_cnb + 9L * c + j];
            if (nb_idx < 0) {
              u[j] = mk(0.0f, 0.0f);
            } else {
              df tmp = sr[p.os_W + o + nb_idx];
              u[j] = tmp;
            }
          }
          const df ih2 = cr[p.o_bih2 + b];
          const df xx = (u[1] - df_mul_f(u[0], 2.0f) + u[2]) * ih2;
          const df yy = (u[3] - df_mul_f(u[0], 2.0f) + u[4]) * ih2;
          const df xy = (u[5] - u[6] - u[7] + u[8]) * df_mul_f(ih2, 0.25f);
          const df zx = cr[p.o_crest + 3L * c];
          const df zy = cr[p.o_crest + 3L * c + 1L];
          const df zxy = cr[p.o_crest + 3L * c + 2L];
          // Bilinearly expanded compatibility: l(w + z0) - l(z0) = l(w) + 2 l(z0, w).
          const df qc = (-cr[p.o_beh + b]) * (xx * yy - xy * xy + xx * zy + yy * zx - df_mul_f(xy * zxy, 2.0f));
          sr[p.os_Q + oc] = qc;
          sf[p.osf_QF + oc] = qc.hi + qc.lo;
          sr[p.os_CXX + oc] = xx + zx;
          sr[p.os_CYY + oc] = yy + zy;
          sr[p.os_CXY + oc] = xy + zxy;
        }
      }
    }

    for (long e = (long)tid * (long)nblk + (long)blk; e < B * p.NLINK; e += (long)nblk * TPB) {
      const long s = e / p.NLINK, o = s * NT;
      const int l = (int)(e % p.NLINK);
      const int a = ci[p.oi_lk_a + l], bb = ci[p.oi_lk_b + l];
      const df wa = sr[p.os_W + o + a];
      const df va = load_d(p, sr, sf, par, o + a) / k;
      const df wb = bb >= 0 ? sr[p.os_W + o + bb] : mk(0.0f, 0.0f);
      const df vb = bb >= 0 ? (load_d(p, sr, sf, par, o + bb) / k) : mk(0.0f, 0.0f);
      sr[p.os_LF + e] = (-cr[p.o_lk_k + l]) * (wa - wb) - cr[p.o_lk_c + l] * (va - vb);
    }
    GRID_SYNC();

    // ------------------------------------------------------------------ P2
    if (p.NVK > 0) {
      if (B == 1) {
        airy_rows<1>(p, cr, cf, ci, cl, sr, sf, gwarp, nwarps, lane);
      } else {
        airy_rows<GB>(p, cr, cf, ci, cl, sr, sf, gwarp, nwarps, lane);
      }
      GRID_SYNC();
    }

    // ------------------------------------------------------------------ P3
    for (long wi = (long)blk; wi < B * NI; wi += (long)nblk) {
      const int s = (int)(wi / NI), item = (int)(wi % NI);
      const int b = ci[p.oi_item_body + item];
      const int i = ci[p.oi_item_start + item] + tid;
      if (warp == 0) {
        df sq[1] = {mk(0.0f, 0.0f)};
        if (df_is_pos(cr[p.o_bber + b])) {
          wsums_n(sq, 1, sr + p.os_p1, 4, 0, ci[p.oi_bitem0 + b], ci[p.oi_bitem1 + b], s, p.NI, lane);
        }
        const int c = ci[p.oi_bcav + b], r = ci[p.oi_brad + b];
        const df cp = c >= 0 ? cavity_pressure(p, cr, ci, sr, c, s, par, lane) : mk(0.0f, 0.0f);
        const df rv = r >= 0 ? rad_value(p, cr, ci, sr, r, s, lane) : mk(0.0f, 0.0f);
        if (lane == 0) {
          sv[0] = cr[p.o_bber + b] * sq[0];
          sv[1] = cp;
          sv[2] = rv;
          if (c >= 0 && ci[p.oi_cav_port + c] != 0
              && b == ci[p.oi_cav_head + ci[p.oi_cav_hptr + c]]
              && item == ci[p.oi_bitem0 + b]) {
            const long o0 = ((long)par * B + s) * p.NCAV + c;
            const long o1 = ((long)(1 - par) * B + s) * p.NCAV + c;
            const df u0 = sr[p.os_port_u + o0];
            const df du = (k * (cp - cr[p.o_port_res + c] * u0) * cr[p.o_port_area + c])
                          / (p.gas_density * cr[p.o_port_len + c]);
            const df u = u0 + du;
            sr[p.os_port_u + o1] = u;
            sr[p.os_port_du + o1] = du / k;
            sr[p.os_port_x + o1] = sr[p.os_port_x + o0] + k * u;
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      df v[1] = {mk(0.0f, 0.0f)};
      if (tid < ci[p.oi_item_len + item]) {
        const long o = (long)s * NT;
        const df h = cr[p.o_bh + b], h2 = h * h;
        df f = sr[p.os_F + o + i];
        for (int q = ci[p.oi_lnk_ptr + i]; q < ci[p.oi_lnk_ptr + i + 1]; q++) {
          const int l = ci[p.oi_lnk_idx + q];
          const df fl = sr[p.os_LF + (long)s * p.NLINK + l];
          f = (ci[p.oi_lk_a + l] == i) ? (f + fl) : (f - fl);
        }
        if (ci[p.oi_bcav + b] >= 0) f = f + sv[1] * h2;
        if (ci[p.oi_brad + b] >= 0) f = f + sv[2] * h2;
        for (int q = ci[p.oi_drv_ptr + i]; q < ci[p.oi_drv_ptr + i + 1]; q++) {
          f = f + drive_at(p, cr, ci, ci[p.oi_drv_idx + q], t);
        }
        sr[p.os_F + o + i] = f;
        if (df_is_pos(cr[p.o_bber + b]) || ci[p.oi_bvk + b] != 0) {
          df g = mk(0.0f, 0.0f);
          if (df_is_pos(cr[p.o_bber + b])) {
            g = g + sv[0] * sr[p.os_LW + o + i];
          }
          if (ci[p.oi_bvk + b] != 0) {
            if (ci[p.oi_bweak + b] != 0) {
              for (int q = ci[p.oi_wg_ptr + i]; q < ci[p.oi_wg_ptr + i + 1]; q++) {
                const int other = ci[p.oi_wg_other + q];
                const long oc = (long)s * NC + ci[p.oi_wg_core + q];
                g = g + (h2 * sr[p.os_AF + oc] * cr[p.o_wg_weight + q])
                        * (sr[p.os_W + o + other] + cr[p.o_z0 + other]);
              }
            } else {
              for (int q = 0; q < p.KG; q++) {
                const int gc = ci[p.oi_gtE_core + (long)q * NT + i];
                if (gc >= 0) {
                  const long oc = (long)s * NC + gc;
                  g = g - sr[p.os_AF + oc] * slot_val(ci[p.oi_gtE_slot + (long)q * NT + i],
                                                      sr[p.os_CXX + oc], sr[p.os_CYY + oc], sr[p.os_CXY + oc]);
                }
              }
            }
          }
          sr[p.os_G + o + i] = g;
          // wp = W - D
          const df wp = sr[p.os_W + o + i] - load_d(p, sr, sf, par, o + i);
          v[0] = g * wp;
        }
      }
      block_sum_n(v, 1, sh, tid);
      if (tid == 0) sr[p.os_p3 + (long)s * NI + item] = v[0];
    }

    for (long wi = (long)blk; wi < B * NCI; wi += (long)nblk) {
      const int s = (int)(wi / NCI), item = (int)(wi % NCI);
      const int c = ci[p.oi_citem_start + item] + tid;
      df v[1] = {mk(0.0f, 0.0f)};
      if (tid < ci[p.oi_citem_len + item]) {
        const long oc = (long)s * NC + c;
        v[0] = sr[p.os_AF + oc] * sr[p.os_Q + oc];
      }
      block_sum_n(v, 1, sh, tid);
      if (tid == 0) sr[p.os_pc3 + (long)s * NCI + item] = v[0];
    }
    GRID_SYNC();

    // ------------------------------------------------------------------ P4
    for (long wi = (long)blk; wi < B * NI; wi += (long)nblk) {
      const int s = (int)(wi / NI), item = (int)(wi % NI);
      const int b = ci[p.oi_item_body + item];
      const int i = ci[p.oi_item_start + item] + tid;
      if (warp == 0) {
        Pred r = predict_scalars(p, cr, ci, sr, s, b, lane);
        if (lane == 0) {
          pr = r;
          if (item == ci[p.oi_bitem0 + b]) {
            const long ob = (long)s * p.NB + b;
            sr[p.os_psi1 + ob] = r.psi1;
            sr[p.os_rprev1 + ob] = r.rprev1;
            sr[p.os_savf + ob] = r.scale ? mk(1.0f, 0.0f) : mk(0.0f, 0.0f);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      df v[5] = {mk(0.0f, 0.0f), mk(0.0f, 0.0f), mk(0.0f, 0.0f), mk(0.0f, 0.0f), mk(0.0f, 0.0f)};
      if (tid < ci[p.oi_item_len + item]) {
        const long base = (long)s * NT;
        const long o = base + i;
        const bool nl = df_is_pos(cr[p.o_bber + b]) || ci[p.oi_bvk + b] != 0;
        df g = mk(0.0f, 0.0f);
        if (nl) {
          g = pr.scale ? (sr[p.os_G + o] * pr.ir) : mk(0.0f, 0.0f);
          sr[p.os_G + o] = g;
        }
        df force = sr[p.os_F + o];
        if (ci[p.oi_bviscous + b] != 0) {
          df cv = mk(0.0f, 0.0f);
          for (int q = ci[p.oi_visc_ptr + i]; q < ci[p.oi_visc_ptr + i + 1]; q++) {
            const int j = ci[p.oi_visc_col + q];
            cv = cv + cr[p.o_visc_val + q] * load_d(p, sr, sf, par, base + j);
          }
          force = force - cv / k;
          sr[p.os_F + o] = force;
        }
        // Difference-form leapfrog:
        //   dn = ia * (cself * W + cwp * D + force + extra + cs1*TMP - g*sc)
        const df wcur = sr[p.os_W + o];
        const df dcur = load_d(p, sr, sf, par, o);
        df rhs = cr[p.o_cself + i] * wcur + cr[p.o_cwp + i] * dcur + force + pr.extra;
        if (df_is_pos(cr[p.o_bs1 + b])) {
          rhs = rhs + cr[p.o_cs1 + i] * sr[p.os_TMP + o];
        }
        if (pr.scale) {
          rhs = rhs - g * pr.sc;
        }
        const df ia = cr[p.o_ia + i];
        const df dn = rhs * ia;
        store_d(p, sr, sf, 1 - par, o, dn);
        const df x = wcur + dn; // predicted Wn = W + Dn
        if (pr.scale) {
          const df z = g * ia;
          sr[p.os_TMP + o] = z;
          v[0] = g * x;
          v[1] = g * z;
          v[2] = pr.h2 * z;
        }
        if (df_is_pos(pr.mu)) {
          v[3] = pr.h2 * x;
          v[4] = pr.h2 * pr.h2 * ia;
        }
      }
      block_sum_n(v, 5, sh, tid);
      if (tid == 0) {
        for (int kk = 0; kk < 5; kk++) {
          sr[p.os_p4 + ((long)s * NI + item) * 5 + kk] = v[kk];
        }
      }
    }
    GRID_SYNC();

    // ------------------------------------------------------------------ P5
    // (a) Woodbury correction on non-contact nodes
    for (long wi = (long)blk; wi < B * NI; wi += (long)nblk) {
      const int s = (int)(wi / NI), item = (int)(wi % NI);
      const int b = ci[p.oi_item_body + item];
      const int i = ci[p.oi_item_start + item] + tid;
      if (warp == 0) {
        df cg, cu, w11, w12, w22;
        woodbury(p, cr, ci, sr, s, b, lane, cg, cu, w11, w12, w22);
        if (lane == 0) {
          const df h = cr[p.o_bh + b];
          sv[3] = cg;
          sv[4] = cu;
          sv[5] = h * h * cu;
          sv[6] = sr[p.os_savf + (long)s * p.NB + b];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid < ci[p.oi_item_len + item] && ci[p.oi_cnode + i] == 0) {
        const df cg = sv[3], cu = sv[4], hc = sv[5];
        if (!df_is_zero(cg) || !df_is_zero(cu)) {
          const long o = (long)s * NT + i;
          const df zg = df_is_pos(sv[6]) ? sr[p.os_TMP + o] : mk(0.0f, 0.0f);
          df dn = load_d(p, sr, sf, 1 - par, o);
          dn = dn - (zg * cg + hc * cr[p.o_ia + i]);
          store_d(p, sr, sf, 1 - par, o, dn);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // (b) Contact-node Woodbury correction, inverse 2x2 cache, and strike triggers
    for (long s = (long)(nblk - 1u - blk); s < B; s += (long)nblk) {
      const long o = s * NT;
      for (int b = warp; b < p.NB; b += NW) {
        df cg, cu, w11, w12, w22;
        woodbury(p, cr, ci, sr, (int)s, b, lane, cg, cu, w11, w12, w22);
        if (lane == 0) {
          sbody[3 * b] = cg;
          sbody[3 * b + 1] = cu;
          sbody[3 * b + 2] = sr[p.os_savf + s * p.NB + b];
          const long ob = s * p.NB + b;
          sr[p.os_wmat + ob * 3L] = w11;
          sr[p.os_wmat + ob * 3L + 1L] = w12;
          sr[p.os_wmat + ob * 3L + 2L] = w22;
          sr[p.os_ct_cg + ob] = mk(0.0f, 0.0f);
          sr[p.os_ct_cu + ob] = mk(0.0f, 0.0f);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (int q = tid; q < p.NCN; q += TPB) {
        const int i = ci[p.oi_cn_node + q], b = ci[p.oi_cn_body + q];
        const df cg = sbody[3 * b], cu = sbody[3 * b + 1];
        if (!df_is_zero(cg) || !df_is_zero(cu)) {
          const df h = cr[p.o_bh + b];
          const df hc = h * h * cu;
          const df zg = df_is_pos(sbody[3 * b + 2]) ? sr[p.os_TMP + o + i] : mk(0.0f, 0.0f);
          df dn = load_d(p, sr, sf, 1 - par, o + i);
          dn = dn - (zg * cg + hc * cr[p.o_ia + i]);
          store_d(p, sr, sf, 1 - par, o + i, dn);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid == 0) {
        int cur = si[p.osi_st_cursor + s];
        while (cur < ci[p.oi_st_ptr + s + 1] && !df_lt(t, cr[p.o_st_time + cur])) {
          const int sb = ci[p.oi_st_body + cur], j = ci[p.oi_st_contact + cur];
          for (int q = ci[p.oi_bc_ptr + sb]; q < ci[p.oi_bc_ptr + sb + 1]; q++) {
            const int c = ci[p.oi_bc_idx + q];
            if (c != j) si[p.osi_ct_active + s * p.NCON + c] = 0;
          }
          df surf = mk(0.0f, 0.0f);
          for (int e = ci[p.oi_ct_a0 + j]; e < ci[p.oi_ct_b0 + j]; e++) {
            surf = surf + cr[p.o_ct_w + e] * sr[p.os_W + o + ci[p.oi_ct_node + e]];
          }
          const df z0 = surf - cr[p.o_ct_gap + j] + cr[p.o_st_clear + cur];
          const int gs = ci[p.oi_item_start + ci[p.oi_bitem0 + sb]];
          const df neg_vk = -(cr[p.o_st_speed + cur] * k);
          sr[p.os_W + o + gs] = z0;
          store_d(p, sr, sf, par, o + gs, neg_vk);
          store_d(p, sr, sf, 1 - par, o + gs, neg_vk);
          si[p.osi_ct_active + s * p.NCON + j] = 1;
          sr[p.os_ct_dnow + s * p.NCON + j] = surf - z0 - cr[p.o_ct_gap + j];
          cur++;
        }
        si[p.osi_st_cursor + s] = cur;
      }
      threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }

    // Contacts and frictions, group by group.
    {
      bool wide_before = false;
      for (int bt = 0; bt < p.NCB + p.NFB; bt++) {
        if (bt == p.NCB) {
          GRID_SYNC();
          if (atomic_load_explicit(any_friction, memory_order_relaxed) == 0) break;
        }
        const bool fr = bt >= p.NCB;
        const int g = fr ? (bt - p.NCB) : bt;
        const int q0 = fr ? ci[p.oi_fb_ptr + g] : ci[p.oi_cb_ptr + g];
        const int q1 = fr ? ci[p.oi_fb_ptr + g + 1] : ci[p.oi_cb_ptr + g + 1];
        const long size = q1 - q0;
        const bool wide = size * B >= WIDE;
        if (wide || wide_before) GRID_SYNC();
        if (wide) {
          for (long e = (long)tid * (long)nblk + (long)blk; e < B * size; e += (long)nblk * TPB) {
            const long s = e / size;
            const int q = q0 + (int)(e % size);
            if (fr) {
              solve_friction(p, cr, ci, sr, sf, si, s, ci[p.oi_fb_idx + q], par);
            } else {
              solve_contact(p, cr, ci, sr, sf, si, any_friction, s, ci[p.oi_cb_idx + q], par);
            }
          }
        } else {
          for (long s = (long)(nblk - 1u - blk); s < B; s += (long)nblk) {
            for (int q = q0 + tid; q < q1; q += TPB) {
              if (fr) {
                solve_friction(p, cr, ci, sr, sf, si, s, ci[p.oi_fb_idx + q], par);
              } else {
                solve_contact(p, cr, ci, sr, sf, si, any_friction, s, ci[p.oi_cb_idx + q], par);
              }
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        wide_before = wide;
      }
    }
    GRID_SYNC();

    // Nonlocal rank-2 Woodbury contact response (SAV + air_mass) across touched bodies.
    // Skipped completely on the ~99.7% of steps with no active nonlocal contact.
    if (atomic_load_explicit(&any_friction[1], memory_order_relaxed) != 0) {
      for (long wi = (long)blk; wi < B * NI; wi += (long)nblk) {
        const int s = (int)(wi / NI), item = (int)(wi % NI);
        const int b = ci[p.oi_item_body + item];
        const long ob = (long)s * p.NB + b;
        const df ccg = sr[p.os_ct_cg + ob];
        const df ccu = sr[p.os_ct_cu + ob];
        if ((!df_is_zero(ccg) || !df_is_zero(ccu)) && tid < ci[p.oi_item_len + item]) {
          const int i = ci[p.oi_item_start + item] + tid;
          const long o = (long)s * NT + i;
          const df h = cr[p.o_bh + b];
          const df hc = (h * h) * ccu;
          const df zg = df_is_pos(sr[p.os_savf + ob]) ? sr[p.os_TMP + o] : mk(0.0f, 0.0f);
          df dn = load_d(p, sr, sf, 1 - par, o);
          dn = dn + (zg * ccg + hc * cr[p.o_ia + i]);
          store_d(p, sr, sf, 1 - par, o, dn);
        }
      }
      GRID_SYNC();
    }

    // ------------------------------------------------------------------ P6
    // Energy budget + microphone taps (reading ONLY D and Dn, never W) + compensated W += Dn update.
    for (long wi = (long)blk; wi < B * NI; wi += (long)nblk) {
      const int s = (int)(wi / NI), item = (int)(wi % NI);
      const int b = ci[p.oi_item_body + item];
      const int i = ci[p.oi_item_start + item] + tid;
      df v[4] = {mk(0.0f, 0.0f), mk(0.0f, 0.0f), mk(0.0f, 0.0f), mk(0.0f, 0.0f)};
      const bool sav = df_is_pos(sr[p.os_savf + (long)s * p.NB + b]);
      const bool vk = ci[p.oi_bvk + b] != 0;
      const bool viscous = ci[p.oi_bviscous + b] != 0;
      if (tid < ci[p.oi_item_len + item]) {
        const long base = (long)s * NT;
        const long o = base + i;
        const df dcur = load_d(p, sr, sf, par, o);
        const df dn = load_d(p, sr, sf, 1 - par, o);
        // Advance compensated (W_hi, W_lo) += Dn in place (no other P6 work reads W).
        sr[p.os_W + o] = sr[p.os_W + o] + dn;
        if (sav || vk || viscous) {
          const df dv = dn + dcur; // Wn - Wp = Dn + D (zero cancellation!)
          if (vk) {
            v[0] = cr[p.o_ms0 + i] * (dv * dv);
            if (df_is_pos(cr[p.o_bs1 + b])) {
              v[1] = mass_flux_quadratic(p, cr, ci, sr, sf, par, i, base);
            }
          }
          if (sav) v[2] = sr[p.os_G + o] * dv;
          if (viscous) {
            for (int r = BENDING_ROOT_ROWS_PER_NODE * i; r < BENDING_ROOT_ROWS_PER_NODE * (i + 1); r++) {
              df strain = mk(0.0f, 0.0f);
              for (int q = ci[p.oi_vroot_ptr + r]; q < ci[p.oi_vroot_ptr + r + 1]; q++) {
                const int j = ci[p.oi_vroot_col + q];
                const df dvj = load_d(p, sr, sf, 1 - par, base + j) + load_d(p, sr, sf, par, base + j);
                strain = strain + cr[p.o_vroot_val + q] * dvj;
              }
              v[3] = v[3] + strain * strain;
            }
          }
        }
      }
      if (sav || vk || viscous) {
        block_sum_n(v, 4, sh, tid);
        if (tid == 0) {
          for (int kk = 0; kk < 4; kk++) {
            sr[p.os_p7 + ((long)s * NI + item) * 4 + kk] = v[kk];
          }
        }
      }
    }

    // Microphone taps: accel = Wn - 2*W + Wp == Dn - D (zero cancellation!).
    for (long e = gwarp; e < B * p.NSEG; e += nwarps) {
      const int s = (int)(e / p.NSEG), sg = (int)(e % p.NSEG);
      const long o = (long)s * NT;
      df acc = mk(0.0f, 0.0f);
      for (int q = ci[p.oi_seg_q0 + sg] + lane; q < ci[p.oi_seg_q0 + sg + 1]; q += 32) {
        const int nd = ci[p.oi_md_node + q];
        const df accel = load_d(p, sr, sf, 1 - par, o + nd) - load_d(p, sr, sf, par, o + nd);
        acc = acc + cr[p.o_md_w + q] * accel;
      }
      acc = bfly(acc);
      if (lane == 0) sr[p.os_seg_part + (long)s * p.NSEG + sg] = acc;
    }
    GRID_SYNC();

    // ------------------------------------------------------------------ P7
    if (blk == 0u) {
      for (int sb = warp; sb < B * p.NB; sb += NW) {
        const int s = sb / p.NB, b = sb % p.NB;
        const long ob = (long)s * p.NB + b;
        const bool sav = df_is_pos(sr[p.os_savf + ob]);
        const bool vk = ci[p.oi_bvk + b] != 0;
        const bool viscous = ci[p.oi_bviscous + b] != 0;
        df d[4] = {mk(0.0f, 0.0f), mk(0.0f, 0.0f), mk(0.0f, 0.0f), mk(0.0f, 0.0f)};
        if (sav || vk || viscous) {
          wsums_n(d, 4, sr + p.os_p7, 4, 0, ci[p.oi_bitem0 + b], ci[p.oi_bitem1 + b], s, p.NI, lane);
        }
        if (lane == 0) {
          const df bending_loss = d[3] / df_mul_f(k, 4.0f);
          if (viscous) sr[p.os_viscous_dissipated + ob] = sr[p.os_viscous_dissipated + ob] + bending_loss;
          df psi = sr[p.os_psi1 + ob];
          if (vk) {
            const df h = cr[p.o_bh + b];
            const df ih2 = df_from_f(1.0f) / (h * h);
            sr[p.os_budgetA + ob] = (d[0] + cr[p.o_bs1 + b] * ih2 * d[1]) / df_mul_f(k, 2.0f) + bending_loss;
          }
          if (sav) psi = psi + df_mul_f(d[2], 0.5f);
          sr[p.os_psiA + ob] = psi;
          sr[p.os_rprevA + ob] = sr[p.os_rprev1 + ob];
        }
      }
      for (long e = tid; e < B * p.NMD; e += TPB) {
        const int s = (int)(e / p.NMD), md = (int)(e % p.NMD);
        df acc = mk(0.0f, 0.0f);
        for (int sg = ci[p.oi_md_seg + md]; sg < ci[p.oi_md_seg + md + 1]; sg++) {
          acc = acc + sr[p.os_seg_part + (long)s * p.NSEG + sg];
        }
        const int m = ci[p.oi_md_mic + md];
        coherent(device) device df* ring = sr + p.os_ring + (long)s * p.RINGTOT + ci[p.oi_mic_roff + m];
        const long slot = (gstep + ci[p.oi_md_delay + md]) & (long)ci[p.oi_mic_rmask + m];
        ring[slot] = ring[slot] + acc;
      }
      threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
      for (int sm = tid; sm < B * p.NM; sm += TPB) {
        const int s = sm / p.NM, m = sm % p.NM;
        coherent(device) device df* ring = sr + p.os_ring + (long)s * p.RINGTOT + ci[p.oi_mic_roff + m];
        const long mask = (long)ci[p.oi_mic_rmask + m];
        for (int q = ci[p.oi_pt_ptr + m]; q < ci[p.oi_pt_ptr + m + 1]; q++) {
          const df a = sr[p.os_port_du + ((long)(1 - par) * B + s) * p.NCAV + ci[p.oi_pt_cav + q]];
          const long d0 = (gstep + ci[p.oi_pt_delay + q]) & mask;
          const long d1 = (gstep + ci[p.oi_pt_delay + q] + 1L) & mask;
          ring[d0] = ring[d0] + cr[p.o_pt_lo + q] * a;
          ring[d1] = ring[d1] + cr[p.o_pt_hi + q] * a;
        }
        const long slot = gstep & mask;
        df y = ring[slot];
        if (df_ge(cr[p.o_mic_tau + m], mk(0.0f, 0.0f))) {
          const df g = df_mul_f(cr[p.o_mic_tau + m] * p.rate, 2.0f);
          coherent(device) device df* hp = sr + p.os_mic_hp + ((long)s * p.NM + m) * 2;
          const df yn = (g * (y - hp[0]) - (df_from_f(1.0f) - g) * hp[1]) / df_add_f(g, 1.0f);
          hp[0] = y;
          hp[1] = yn;
          y = yn;
        }
        out[((long)it * B + s) * p.NM + m] = y;
        ring[slot] = mk(0.0f, 0.0f);
      }
    }
    // No barrier needed here: P1 of the next step writes only arrays disjoint from P7,
    // and P1's GRID_SYNC publishes P7's psiA/rprevA/budgetA/ring updates before P4/P7 read them.
  }
}
