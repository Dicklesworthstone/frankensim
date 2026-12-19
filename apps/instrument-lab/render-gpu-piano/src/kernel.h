// The contact-free grand_piano step (plan.rs) as ONE persistent kernel, shared by Metal and CUDA.
//
// A prelude (metal.rs / cuda.rs) defines `real` (double-float pairs on hardware without fast FP64, or
// double), R(x), the address-space qualifiers PC (parameters) CG CI (read-only data) SG (state, coherent
// across blocks) OG (outputs) TGM (threadgroup memory) TH (thread), shfl, warp_sum, block_sum,
// BLOCK_SYNC (threadgroup and device memory), BLOCK_SYNC_TG (threadgroup memory only), GRID_SYNC,
// UNROLL / UNROLL_ALL, NW (warps per block), the P_* parameter slots, and KERNEL_SIGNATURE /
// KERNEL_PROLOGUE (tid, blk and the dynamic threadgroup memory `tmem`).
//
// Every block must be resident at once (the host keeps the count within the GPU's budget). Group blocks
// own one or two adjacent bridge groups (GBLK): their string velocities live in threadgroup memory for the
// whole launch and all 32*NW threads share the per-mode work. Warp w owns the block's damper pad w (at
// most NW) with one station per lane: a damper call runs in station space (emulate.rs), the lane holding
// its station's speed u = s.v and accumulated change Delta in registers, and the string velocities take
// S Delta once per step. Board blocks give each warp RPW (1 or 2) board rows. Phases are separated by
// grid barriers, 5 per step with dampers engaged and 3 without (plan.rs):
//   D_1   pads: composed half-step superposition + S Delta + sources;  rows: composed half-step board
//   D_2   pads: composed half-step superposition + next chain (or S Delta on final step);  rows: board + trace
//   Y1    groups: string loss, free motion, reaction;  rows: damped board velocity, free board motion
//   P2    groups: end state, finish ledger, contact positions;  rows: board end position
//   P3    rows: board velocity, flow, string loss, ledger;  groups: string loss (commit), station speeds, chain
// Each thread accumulates the modal and damper losses it owns; the block sums are written once.

#define NT (32 * NW)
#define MAX_MPT 3

KERNEL_SIGNATURE {
  KERNEL_PROLOGUE
  const int n = P[P_N], r = P[P_R], ng = P[P_NG], np = P[P_NP], nc = P[P_NC];
  const int steps = P[P_STEPS], damp = P[P_DAMP];
  const int lane = tid & 31, warp = tid >> 5;
  const int GB = P[P_GROUP_BLOCKS], BB = P[P_BOARD_BLOCKS], RPW = P[P_RPW];
  // P_SKIP (a timing diagnostic; results are wrong): bit 0 runs only the barriers; bits 1-4 skip the
  // superpositions, chains, board damper rows, station speeds and S Delta
  const int skip = P[P_SKIP];
  const int is_group = blk < GB && (skip & 1) == 0;
  const int is_board = blk >= GB && (skip & 1) == 0;

  CG real* QQ = C + P[P_QQ]; CG real* QV = C + P[P_QV]; CG real* VQ = C + P[P_VQ]; CG real* VV = C + P[P_VV];
  CG real* BQ = C + P[P_BQ]; CG real* BV = C + P[P_BV]; CG real* OM2 = C + P[P_OM2];
  CG real* AK = C + P[P_A]; CG real* HAM = C + P[P_HAM];
  CG real* CROSS = C + P[P_CROSS]; CG real* SLD = C + P[P_SLD]; CG real* SLB = C + P[P_SLB]; CG real* SBINV = C + P[P_SBINV];
  CG real* GM = C + P[P_GM]; CG real* R1 = C + P[P_R1]; CG real* R2 = C + P[P_R2]; CG real* R3 = C + P[P_R3];
  CG real* R4 = C + P[P_R4]; CG real* R5 = C + P[P_R5]; CG real* R6 = C + P[P_R6];
  CG real* K1 = C + P[P_K1]; CG real* K2 = C + P[P_K2]; CG real* K3 = C + P[P_K3]; CG real* K4 = C + P[P_K4];
  CG real* K5 = C + P[P_K5]; CG real* K6 = C + P[P_K6]; CG real* K7 = C + P[P_K7];
  CG real* E2 = C + P[P_E2]; CG real* E3 = C + P[P_E3]; CG real* GT = C + P[P_GT]; CG real* CLIFT = C + P[P_CLIFT];
  CG real* C00 = D + P[P_C00]; CG real* C01 = D + P[P_C01]; CG real* C11 = D + P[P_C11];
  CG real* SHAPE = D + P[P_SHAPE];
  CG real* UC0 = D + P[P_UC0]; CG real* UC1 = D + P[P_UC1]; CG real* GUC0 = D + P[P_GUC0]; CG real* GUC1 = D + P[P_GUC1];
  CG real* TM = D + P[P_TM]; CG real* GTM = D + P[P_GTM]; CG real* LAM = D + P[P_LAM];
  CG real* RHO0 = D + P[P_RHO0]; CG real* RHO1 = D + P[P_RHO1]; CG real* MU0 = D + P[P_MU0]; CG real* MU1 = D + P[P_MU1];
  CG real* PM0 = D + P[P_P0]; CG real* PM1 = D + P[P_P1];
  CG real* QM0 = D + P[P_Q0]; CG real* QM10 = D + P[P_Q10]; CG real* QM1 = D + P[P_Q1];
  CG real* VMH = D + P[P_VH]; CG real* AM0 = D + P[P_AM0]; CG real* AM1 = D + P[P_AM1];
  CI int* GSTART = I + P[P_GSTART]; CI int* GPAD = I + P[P_GPAD]; CI int* GCON = I + P[P_GCON];
  CI int* CONLIST = I + P[P_CONLIST]; CI int* CSTART = I + P[P_CSTART]; CI int* CEND = I + P[P_CEND];
  CI int* PSTART = I + P[P_PSTART]; CI int* PEND = I + P[P_PEND]; CI int* PST = I + P[P_PST]; CI int* PSH = I + P[P_PSH];
  CI int* TOFF = I + P[P_TOFF]; CI int* STPAD = I + P[P_STPAD]; CI int* MPAD = I + P[P_MPAD]; CI int* MCON = I + P[P_MCON]; CI int* GBLK = I + P[P_GBLK];
  SG real* Q = S + P[P_SQ]; SG real* V = S + P[P_SV]; SG real* FQ = S + P[P_SFQ]; SG real* FV = S + P[P_SFV];
  SG real* VBT = S + P[P_SVBT]; SG real* SRC = S + P[P_SSRC]; SG real* DD = S + P[P_SDD];
  SG real* REA = S + P[P_SREA]; SG real* REA2 = S + P[P_SREA2]; SG real* SRC2 = S + P[P_SSRC2]; SG real* DD2 = S + P[P_SDD2];
  SG real* A0 = S + P[P_SA0]; SG real* A1 = S + P[P_SA1];
  SG real* A0B = S + P[P_SA0B]; SG real* A1B = S + P[P_SA1B];
  // threadgroup memory: string velocities, station speeds/changes, 2*NT chain scratch, warp sums
  TGM real* tv = tmem;
  TGM real* tc = tv + P[P_MAXG];
  TGM real* csh = tc + P[P_MAXS];
  TGM real* gsh = csh + NT;
  TGM real* sh = gsh + NT;

  real modal = R(0.0), dloss = R(0.0);
  real tot[8];
  // group blocks: group ga (and gb = ga + 1 when `two`), modes [bs, be), the second group's from `split`
  int ga = 0, two = 0, bs = 0, be = 0, split = 0, pb = 0, pe = 0, cb = 0, ce = 0;
  if (is_group) {
    ga = GBLK[blk]; two = GBLK[blk + 1] - ga == 2;
    bs = GSTART[ga]; split = GSTART[ga + 1]; be = GSTART[ga + 1 + two];
    pb = GPAD[ga]; pe = GPAD[ga + 1 + two]; cb = GCON[ga]; ce = GCON[ga + 1 + two];
  }
  const int gb = ga + 1;
  const int ncon = is_group ? (ce - cb) : 0;
  const int reg_q = is_group && (be - bs <= MAX_MPT * NT) && (ncon <= 8);
  real q_reg[MAX_MPT], fq_reg[MAX_MPT], fv_reg[MAX_MPT];
  real b0a = R(0.0), b0b = R(0.0);
  // board blocks: this warp's rows j0 (and j1 when RPW = 2), with registers kept between phases
  const int j0 = blk >= GB ? (blk - GB) * NW + warp : r;
  const int j1 = (blk >= GB && RPW == 2) ? j0 + BB * NW : r;
  real dvb0 = R(0.0), qbo0 = R(0.0), qn0 = R(0.0), dvb1 = R(0.0), qbo1 = R(0.0), qn1 = R(0.0);
  // Multi-warp pad cooperation: split all NW warps across the block's np_blk pads (`kw = NW / np_blk`
  // warps per pad: 8 for 1-pad bass blocks, 4 for 2-pad blocks, 2 for 3-4 pad blocks, 1 for 5-8).
  // Warp `w_sub == 0` is the pad's owner (`mp_owner`) holding su, sdel, sc, sgc, lreg0, lreg1.
  const int np_blk = is_group ? (pe - pb) : 0;
  const int kw = np_blk > 0 ? (NW / np_blk) : 1;
  const int p_loc = warp / kw;
  const int w_sub = warp - p_loc * kw;
  const int mp_any = (is_group && p_loc < np_blk && ACT[pb + p_loc]) ? (pb + p_loc) : -1;
  const int mp_owner = (mp_any >= 0 && w_sub == 0) ? mp_any : -1;
  const int pst = mp_any >= 0 ? PST[mp_any] : 0, pns = mp_any >= 0 ? PST[mp_any + 1] - pst : 0;
  const int mine = (mp_any >= 0) && (lane < pns);
  const int owner_mine = (mp_owner >= 0) && (lane < pns);
  real su = R(0.0), sdel = R(0.0), sc = R(0.0), sgc = R(0.0), lreg0 = R(0.0), lreg1 = R(0.0);

// Multi-warp composed half-step chain: all `kw` warps of each active pad split the `pns` columns
// of column-major TM, GTM (if NEED_GT), and LAM, reducing via threadgroup memory when `kw > 1`.
// MUST be executed uniformly by all threads in an `is_group` block.
#define CHAIN_HALF(OUT0, OUT1, NEED_GT) if ((skip & 4) == 0) do {                                      \
    real c_ = R(0.0), gc_ = R(0.0), lu_ = R(0.0);                                                      \
    if (mp_any >= 0) {                                                                                 \
      CG real* t_ = TM + TOFF[mp_any] + lane;                                                          \
      CG real* g_ = GTM + TOFF[mp_any] + lane;                                                         \
      CG real* l_ = LAM + TOFF[mp_any] + lane;                                                         \
      for (int x_ = w_sub; x_ < pns; x_ += kw) {                                                       \
        const real ux_ = shfl(su, x_);                                                                 \
        if (mine) {                                                                                    \
          const int off_ = x_ * pns;                                                                   \
          c_ = c_ + t_[off_] * ux_;                                                                    \
          if (NEED_GT) gc_ = gc_ + g_[off_] * ux_;                                                     \
          lu_ = lu_ + l_[off_] * ux_;                                                                  \
        }                                                                                              \
      }                                                                                                \
      const real ls_w_ = warp_sum(mine ? su * lu_ : R(0.0));                                           \
      if (kw == 1) {                                                                                   \
        sc = c_; if (NEED_GT) sgc = gc_;                                                               \
        if (lane == 0) dloss = dloss + ls_w_;                                                          \
      } else {                                                                                         \
        csh[tid] = c_;                                                                                 \
        if (NEED_GT) gsh[tid] = gc_;                                                                   \
        if (lane == 0) sh[warp] = ls_w_;                                                               \
      }                                                                                                \
    }                                                                                                  \
    if (kw > 1) {                                                                                      \
      BLOCK_SYNC_TG();                                                                                 \
      if (mp_owner >= 0) {                                                                             \
        if (mine) {                                                                                    \
          for (int w_ = 1; w_ < kw; w_++) {                                                            \
            c_ = c_ + csh[(warp + w_) * 32 + lane];                                                    \
            if (NEED_GT) gc_ = gc_ + gsh[(warp + w_) * 32 + lane];                                     \
          }                                                                                            \
          sc = c_; if (NEED_GT) sgc = gc_;                                                             \
        }                                                                                              \
        if (lane == 0) {                                                                               \
          real ls_ = sh[warp];                                                                         \
          for (int w_ = 1; w_ < kw; w_++) ls_ = ls_ + sh[warp + w_];                                   \
          dloss = dloss + ls_;                                                                         \
        }                                                                                              \
      }                                                                                                \
    }                                                                                                  \
    if (mp_owner >= 0) {                                                                               \
      const real m0_ = warp_sum(mine ? MU0[pst + lane] * su : R(0.0));                                 \
      const real m1_ = warp_sum(mine ? MU1[pst + lane] * su : R(0.0));                                 \
      lreg0 = warp_sum(mine ? RHO0[pst + lane] * su : R(0.0));                                         \
      lreg1 = warp_sum(mine ? RHO1[pst + lane] * su : R(0.0));                                         \
      if (lane == 0) { (OUT0)[mp_owner] = m0_; (OUT1)[mp_owner] = m1_; }                               \
    }                                                                                                  \
  } while (0)

// Multi-warp composed half-step superposition: all `kw` warps of each active pad split the r and np
// dot products in parallel, exploiting strict lower/upper triangularity of QM0 (i < mp) / QM1 (i > mp).
// MUST be executed uniformly by all threads in an `is_group` block.
#define SUPERPOSE_HALF(XB, IN0, IN1, UPDATE_U) if ((skip & 2) == 0) do {                               \
    const int step_s_ = kw * 32;                                                                       \
    const int off_s_ = w_sub * 32 + lane;                                                              \
    const int cache_s_ = (np_blk > 0) && (r + 2 * np <= 2 * NT);                                       \
    TGM real* sxb_ = csh;                                                                              \
    TGM real* si0_ = sxb_ + r;                                                                         \
    TGM real* si1_ = si0_ + np;                                                                        \
    if (cache_s_) {                                                                                    \
      for (int i_ = tid; i_ < r; i_ += NT) sxb_[i_] = (XB)[i_];                                        \
      for (int i_ = tid; i_ < np; i_ += NT) { si0_[i_] = (IN0)[i_]; si1_[i_] = (IN1)[i_]; }            \
      BLOCK_SYNC_TG();                                                                                 \
    }                                                                                                  \
    real p0_ = R(0.0), p1_ = R(0.0);                                                                   \
    if (mp_any >= 0) {                                                                                 \
      UNROLL                                                                                           \
      for (int i_ = off_s_; i_ < r; i_ += step_s_) {                                                   \
        const real xv_ = cache_s_ ? sxb_[i_] : (XB)[i_];                                               \
        p0_ = p0_ + PM0[mp_any * r + i_] * xv_;                                                        \
        p1_ = p1_ + PM1[mp_any * r + i_] * xv_;                                                        \
      }                                                                                                \
      UNROLL                                                                                           \
      for (int i_ = off_s_; i_ < mp_any; i_ += step_s_) {                                              \
        const real a0_ = cache_s_ ? si0_[i_] : (IN0)[i_];                                              \
        p0_ = p0_ + QM0[mp_any * np + i_] * a0_;                                                       \
        p1_ = p1_ + QM10[mp_any * np + i_] * a0_;                                                      \
      }                                                                                                \
      real p1b_ = R(0.0);                                                                              \
      UNROLL                                                                                           \
      for (int i_ = mp_any + off_s_; i_ < np; i_ += step_s_) {                                         \
        const real a0_ = cache_s_ ? si0_[i_] : (IN0)[i_];                                              \
        p1_ = p1_ + QM10[mp_any * np + i_] * a0_;                                                      \
        if (i_ > mp_any) p1b_ = p1b_ + QM1[mp_any * np + i_] * (cache_s_ ? si1_[i_] : (IN1)[i_]);      \
      }                                                                                                \
      p0_ = warp_sum(p0_);                                                                             \
      p1_ = warp_sum(p1_ + p1b_);                                                                      \
      if (kw > 1 && lane == 0) { sh[warp] = p0_; sh[NW + warp] = p1_; }                                \
    }                                                                                                  \
    if (kw > 1 || cache_s_) BLOCK_SYNC_TG();                                                           \
    if (mp_owner >= 0) {                                                                               \
      real b0_ = p0_, b1_ = p1_;                                                                       \
      if (kw > 1) {                                                                                    \
        b0_ = sh[warp]; b1_ = sh[NW + warp];                                                           \
        for (int w_ = 1; w_ < kw; w_++) {                                                              \
          b0_ = b0_ + sh[warp + w_];                                                                   \
          b1_ = b1_ + sh[NW + warp + w_];                                                              \
        }                                                                                              \
      }                                                                                                \
      if (mine) {                                                                                      \
        sdel = sdel + sc + b0_ * UC0[pst + lane] + b1_ * UC1[pst + lane];                              \
        if (UPDATE_U) su = su + sgc + b0_ * GUC0[pst + lane] + b1_ * GUC1[pst + lane];                 \
      }                                                                                                \
      if (lane == 0) {                                                                                 \
        dloss = dloss + b0_ * lreg0 + b1_ * lreg1                                                      \
          + b0_ * (b0_ * C00[mp_owner] + b1_ * C01[mp_owner]) + b1_ * b1_ * C11[mp_owner];             \
      }                                                                                                \
    }                                                                                                  \
    if (kw > 1 || cache_s_) BLOCK_SYNC_TG();                                                           \
  } while (0)

// Warp-coalesced station speeds u = s.v of every engaged pad of the block: process two adjacent
// stations of the same pad per warp iteration to halve tv shared reads and double df64 ILP.
#define STATIONS() if ((skip & 16) == 0) do {                                                          \
    const int st0_ = PST[pb], tot_ = PST[pe] - st0_;                                                   \
    for (int s_ = st0_ + warp; s_ < st0_ + tot_; s_ += NW) {                                           \
      const int p_ = STPAD[s_];                                                                        \
      real u_ = R(0.0);                                                                                \
      if (ACT[p_]) {                                                                                   \
        const int ms_ = PSTART[p_], m_ = PEND[p_] - ms_;                                               \
        CG real* sv_ = SHAPE + PSH[p_] + (s_ - PST[p_]) * m_;                                          \
        real odd_ = R(0.0);                                                                            \
        int k_ = lane;                                                                                 \
        UNROLL                                                                                         \
        for (; k_ + 32 < m_; k_ += 64) {                                                               \
          u_ = u_ + sv_[k_] * tv[ms_ - bs + k_];                                                       \
          odd_ = odd_ + sv_[k_ + 32] * tv[ms_ - bs + k_ + 32];                                         \
        }                                                                                              \
        if (k_ < m_) u_ = u_ + sv_[k_] * tv[ms_ - bs + k_];                                            \
        u_ = warp_sum(u_ + odd_);                                                                      \
      }                                                                                                \
      if (lane == 0) tc[s_ - st0_] = u_;                                                               \
    }                                                                                                  \
    BLOCK_SYNC_TG();                                                                                   \
    su = mine ? tc[pst - st0_ + lane] : R(0.0);                                                        \
    sdel = R(0.0);                                                                                     \
    BLOCK_SYNC_TG();                                                                                   \
  } while (0)

// The accumulated station changes into the block's string velocities: v += S Delta.
#define APPLY() if ((skip & 16) == 0) do {                                                             \
    const int st0_ = PST[pb];                                                                          \
    if (owner_mine) tc[pst - st0_ + lane] = sdel;                                                      \
    BLOCK_SYNC_TG();                                                                                   \
    UNROLL                                                                                             \
    for (int k_ = bs + tid; k_ < be; k_ += NT) {                                                       \
      const int p_ = MPAD[k_];                                                                         \
      if (p_ >= 0 && ACT[p_]) {                                                                        \
        const int ms_ = PSTART[p_], m_ = PEND[p_] - ms_, base_ = PST[p_], ns_ = PST[p_ + 1] - base_;   \
        CG real* col_ = SHAPE + PSH[p_] + (k_ - ms_);                                                  \
        TGM real* dt_ = tc + (base_ - st0_);                                                           \
        real a0_ = R(0.0), a1_ = R(0.0), a2_ = R(0.0), a3_ = R(0.0);                                   \
        int i_ = 0;                                                                                    \
        for (; i_ + 3 < ns_; i_ += 4) {                                                                \
          a0_ = a0_ + col_[i_ * m_] * dt_[i_];                                                         \
          a1_ = a1_ + col_[(i_ + 1) * m_] * dt_[i_ + 1];                                               \
          a2_ = a2_ + col_[(i_ + 2) * m_] * dt_[i_ + 2];                                               \
          a3_ = a3_ + col_[(i_ + 3) * m_] * dt_[i_ + 3];                                               \
        }                                                                                              \
        for (; i_ < ns_; i_++) a0_ = a0_ + col_[i_ * m_] * dt_[i_];                                    \
        tv[k_ - bs] = tv[k_ - bs] + ((a0_ + a1_) + (a2_ + a3_));                                       \
      }                                                                                                \
    }                                                                                                  \
    BLOCK_SYNC_TG();                                                                                   \
  } while (0)

// Fused APPLY() + SOURCES(): each thread owns the same mode indices k_ for both, eliminating one
// threadgroup barrier and one full pass over tv.
#define APPLY_AND_SOURCES() do {                                                                       \
    const int st0_ = PST[pb];                                                                          \
    if ((skip & 16) == 0) {                                                                            \
      if (owner_mine) tc[pst - st0_ + lane] = sdel;                                                    \
      BLOCK_SYNC_TG();                                                                                 \
    }                                                                                                  \
    real sa_ = R(0.0), da_ = R(0.0), sb_ = R(0.0), db_ = R(0.0);                                       \
    UNROLL                                                                                             \
    for (int k_ = bs + tid; k_ < be; k_ += NT) {                                                       \
      real x_ = tv[k_ - bs];                                                                           \
      if ((skip & 16) == 0) {                                                                          \
        const int p_ = MPAD[k_];                                                                       \
        if (p_ >= 0 && ACT[p_]) {                                                                      \
          const int ms_ = PSTART[p_], m_ = PEND[p_] - ms_, base_ = PST[p_], ns_ = PST[p_ + 1] - base_; \
          CG real* col_ = SHAPE + PSH[p_] + (k_ - ms_);                                                \
          TGM real* dt_ = tc + (base_ - st0_);                                                         \
          real a0_ = R(0.0), a1_ = R(0.0), a2_ = R(0.0), a3_ = R(0.0);                                 \
          int i_ = 0;                                                                                  \
          for (; i_ + 3 < ns_; i_ += 4) {                                                              \
            a0_ = a0_ + col_[i_ * m_] * dt_[i_];                                                       \
            a1_ = a1_ + col_[(i_ + 1) * m_] * dt_[i_ + 1];                                             \
            a2_ = a2_ + col_[(i_ + 2) * m_] * dt_[i_ + 2];                                             \
            a3_ = a3_ + col_[(i_ + 3) * m_] * dt_[i_ + 3];                                             \
          }                                                                                            \
          for (; i_ < ns_; i_++) a0_ = a0_ + col_[i_ * m_] * dt_[i_];                                  \
          x_ = x_ + ((a0_ + a1_) + (a2_ + a3_));                                                       \
          tv[k_ - bs] = x_;                                                                            \
        }                                                                                              \
      }                                                                                                \
      const real s_ = CROSS[k_] * x_, d_ = SBINV[k_] * x_;                                             \
      if (k_ < split) { sa_ = sa_ + s_; da_ = da_ + d_; } else { sb_ = sb_ + s_; db_ = db_ + d_; }     \
    }                                                                                                  \
    tot[0] = sa_; tot[1] = da_; tot[2] = sb_; tot[3] = db_;                                            \
    block_sum(tot, 2 + 2 * two, sh, tid);                                                              \
    if (tid == 0) { SRC[ga] = tot[0]; DD[ga] = tot[1]; if (two) { SRC[gb] = tot[2]; DD[gb] = tot[3]; } } \
  } while (0)

// The string-loss sources of the block's groups' present velocities.
#define SOURCES() do {                                                                                 \
    real sa_ = R(0.0), da_ = R(0.0), sb_ = R(0.0), db_ = R(0.0);                                       \
    UNROLL                                                                                             \
    for (int k_ = bs + tid; k_ < be; k_ += NT) {                                                       \
      const real x_ = tv[k_ - bs];                                                                     \
      const real s_ = CROSS[k_] * x_, d_ = SBINV[k_] * x_;                                             \
      if (k_ < split) { sa_ = sa_ + s_; da_ = da_ + d_; } else { sb_ = sb_ + s_; db_ = db_ + d_; }      \
    }                                                                                                  \
    tot[0] = sa_; tot[1] = da_; tot[2] = sb_; tot[3] = db_;                                            \
    block_sum(tot, 2 + 2 * two, sh, tid);                                                              \
    if (tid == 0) { SRC[ga] = tot[0]; DD[ga] = tot[1]; if (two) { SRC[gb] = tot[2]; DD[gb] = tot[3]; } } \
  } while (0)

// The block's per-mode string-loss pass at bridge speeds BA (first group) and BB_ (second).
#define STRING_LOSS(BA, BB_) do {                                                                      \
    UNROLL                                                                                             \
    for (int k_ = bs + tid; k_ < be; k_ += NT) {                                                       \
      const real b_ = k_ < split ? (BA) : (BB_);                                                       \
      const real old_ = tv[k_ - bs];                                                                   \
      const real dv_ = SLD[k_] * old_ + SLB[k_] * b_;                                                  \
      const real nv_ = old_ - dv_;                                                                     \
      modal = modal + half_r(dv_) * (old_ + nv_);                                                      \
      tv[k_ - bs] = nv_;                                                                               \
    }                                                                                                  \
  } while (0)

// Add this thread's part of the block's groups' row products M[g] . X (row length LEN) to PA and PB.
#define GROUP_DOT(M, X, LEN, PA, PB) do {                                                              \
    UNROLL                                                                                             \
    for (int i_ = tid; i_ < (LEN); i_ += NT) {                                                         \
      const real x_ = (X)[i_];                                                                         \
      PA = PA + (M)[ga * (LEN) + i_] * x_;                                                             \
      if (two) PB = PB + (M)[gb * (LEN) + i_] * x_;                                                    \
    }                                                                                                  \
  } while (0)

  // prologue: the block's velocities into threadgroup memory (and Q into registers when reg_q);
  // then the first half-step chain or sources
  if (is_group) {
    if (reg_q) {
      UNROLL_ALL
      for (int idx = 0; idx < MAX_MPT; idx++) {
        const int k = bs + tid + idx * NT;
        if (k < be) { tv[k - bs] = V[k]; q_reg[idx] = Q[k]; }
      }
    } else {
      UNROLL
      for (int k = bs + tid; k < be; k += NT) tv[k - bs] = V[k];
    }
    BLOCK_SYNC_TG();
    if (damp) {
      STATIONS();
      if (w_sub == 0 && p_loc < np_blk && !ACT[pb + p_loc] && lane == 0) {
        A0[pb + p_loc] = R(0.0);
        A1[pb + p_loc] = R(0.0);
        A0B[pb + p_loc] = R(0.0);
        A1B[pb + p_loc] = R(0.0);
      }
      CHAIN_HALF(A0B, A1B, 0);
    } else {
      SOURCES();
    }
  } else if (is_board && damp && lane == 0) {
    if (j0 < r) VBT[j0] = V[n + j0];
    if (j1 < r) VBT[j1] = V[n + j1];
  }
  GRID_SYNC();

  for (int step = 0; step < steps; step++) {
    if (damp) {
      // D_1 (first damper half-step, fused dir 0 + dir 1): VBT + (A0B,A1B) -> V+n, apply + sources
      if (is_group) {
        SUPERPOSE_HALF(VBT, A0B, A1B, 0);
        APPLY_AND_SOURCES();
      } else if (is_board && (skip & 8) == 0) {
        TGM real* bxb_ = tmem;
        TGM real* ba0_ = bxb_ + r;
        TGM real* ba1_ = ba0_ + np;
        for (int i = tid; i < r; i += NT) bxb_[i] = VBT[i];
        for (int i = tid; i < np; i += NT) { ba0_[i] = A0B[i]; ba1_[i] = A1B[i]; }
        BLOCK_SYNC_TG();
        if (j0 < r) {
          real p0 = R(0.0), q0 = R(0.0), p1 = R(0.0), q1 = R(0.0);
          for (int i = lane; i < r; i += 32) {
            const real xv = bxb_[i];
            p0 = p0 + VMH[j0 * r + i] * xv;
            if (j1 < r) p1 = p1 + VMH[j1 * r + i] * xv;
          }
          for (int i = lane; i < np; i += 32) {
            const real a0 = ba0_[i], a1 = ba1_[i];
            q0 = q0 + AM0[j0 * np + i] * a0 + AM1[j0 * np + i] * a1;
            if (j1 < r) q1 = q1 + AM0[j1 * np + i] * a0 + AM1[j1 * np + i] * a1;
          }
          const real o0 = warp_sum(p0 + q0);
          if (lane == 0) V[n + j0] = o0;
          if (j1 < r) { const real o1 = warp_sum(p1 + q1); if (lane == 0) V[n + j1] = o1; }
        }
      }
      GRID_SYNC();
    }
    // Y1: string loss (b = R1 v_b + R2 src), free motion, reactions (b0 = GM q_b)
    if (is_group) {
      real pa = R(0.0), pbb = R(0.0), qa = R(0.0), qb = R(0.0);
      GROUP_DOT(R1, V + n, r, pa, pbb);
      GROUP_DOT(R2, SRC, ng, pa, pbb);
      GROUP_DOT(GM, Q + n, r, qa, qb);
      tot[0] = pa; tot[1] = qa; tot[2] = pbb; tot[3] = qb;
      block_sum(tot, 2 + 2 * two, sh, tid);
      const real ba = tot[0], bbv = tot[2];
      b0a = tot[1]; b0b = tot[3];
      real ra = R(0.0), rb = R(0.0);
      if (reg_q) {
        UNROLL_ALL
        for (int idx = 0; idx < MAX_MPT; idx++) {
          const int k = bs + tid + idx * NT;
          if (k < be) {
            const int second = k >= split;
            const real b = second ? bbv : ba;
            const real b0 = second ? b0b : b0a;
            const real old = tv[k - bs];
            const real dv = SLD[k] * old + SLB[k] * b;
            const real nv = old - dv;
            modal = modal + half_r(dv) * (old + nv);
            const real q = q_reg[idx];
            const real fq = QQ[k] * q + QV[k] * nv;
            tv[k - bs] = nv;
            fq_reg[idx] = fq;
            fv_reg[idx] = VQ[k] * q + VV[k] * nv;
            const real ak = AK[k];
            const real x = half_r(ak) * (q + fq + half_r(BQ[k] * ak) * b0);
            if (second) rb = rb + x; else ra = ra + x;
          }
        }
      } else {
        UNROLL
        for (int k = bs + tid; k < be; k += NT) {
          const int second = k >= split;
          const real b = second ? bbv : ba;
          const real b0 = second ? b0b : b0a;
          const real old = tv[k - bs];
          const real dv = SLD[k] * old + SLB[k] * b;
          const real nv = old - dv;
          modal = modal + half_r(dv) * (old + nv);
          const real q = Q[k];
          const real fq = QQ[k] * q + QV[k] * nv;
          tv[k - bs] = nv;
          FQ[k] = fq;
          FV[k] = VQ[k] * q + VV[k] * nv;
          const real ak = AK[k];
          const real x = half_r(ak) * (q + fq + half_r(BQ[k] * ak) * b0);
          if (second) rb = rb + x; else ra = ra + x;
        }
      }
      tot[0] = ra; tot[1] = rb;
      block_sum(tot, 1 + two, sh, tid);
      if (tid == 0) { REA[ga] = tot[0]; if (two) REA[gb] = tot[1]; }
    } else if (is_board) {
      TGM real* bv_ = tmem;
      TGM real* bs_ = bv_ + r;
      TGM real* bd_ = bs_ + ng;
      for (int i = tid; i < r; i += NT) bv_[i] = V[n + i];
      for (int i = tid; i < ng; i += NT) { bs_[i] = SRC[i]; bd_[i] = DD[i]; }
      BLOCK_SYNC_TG();
      real p0a = R(0.0), p0b = R(0.0), p1a = R(0.0), p1b = R(0.0);
      if (j0 < r) {
        for (int i = lane; i < r; i += 32) {
          const real vx = bv_[i];
          p0a = p0a + K1[j0 * r + i] * vx;
          if (j1 < r) p1a = p1a + K1[j1 * r + i] * vx;
        }
        for (int i = lane; i < ng; i += 32) {
          const real sx = bs_[i], dx = bd_[i];
          p0a = p0a + K2[j0 * ng + i] * sx;
          p0b = p0b + K3[j0 * ng + i] * dx;
          if (j1 < r) {
            p1a = p1a + K2[j1 * ng + i] * sx;
            p1b = p1b + K3[j1 * ng + i] * dx;
          }
        }
        dvb0 = warp_sum(p0a + p0b);
        if (lane == 0) {
          const int k = n + j0;
          const real vb = V[k], q = Q[k];
          modal = modal + half_r(vb * vb - dvb0 * dvb0);
          FQ[k] = QQ[k] * q + QV[k] * dvb0;
          FV[k] = VQ[k] * q + VV[k] * dvb0;
        }
        if (j1 < r) {
          dvb1 = warp_sum(p1a + p1b);
          if (lane == 0) {
            const int k = n + j1;
            const real vb = V[k], q = Q[k];
            modal = modal + half_r(vb * vb - dvb1 * dvb1);
            FQ[k] = QQ[k] * q + QV[k] * dvb1;
            FV[k] = VQ[k] * q + VV[k] * dvb1;
          }
        }
      }
    }
    GRID_SYNC();
    // P2: end state with the finish ledger (b1 = R3 fq_b + R4 rea), contact positions
    if (is_group) {
      real pa = R(0.0), pbb = R(0.0);
      GROUP_DOT(R3, FQ + n, r, pa, pbb);
      GROUP_DOT(R4, REA, ng, pa, pbb);
      tot[0] = pa; tot[1] = pbb;
      block_sum(tot, 1 + two, sh, tid);
      const real b1a = tot[0], b1b = tot[1];
      const real bbara = half_r(b0a + b1a), bbarb = half_r(b0b + b1b);
      real ra = R(0.0), sa = R(0.0), da = R(0.0), rb = R(0.0), sb = R(0.0), db = R(0.0);
      if (reg_q) {
        real cp[8];
        UNROLL_ALL
        for (int cl = 0; cl < 8; cl++) cp[cl] = R(0.0);
        UNROLL_ALL
        for (int idx = 0; idx < MAX_MPT; idx++) {
          const int k = bs + tid + idx * NT;
          if (k < be) {
            const int second = k >= split;
            const real ak = AK[k];
            const real f = ak * (second ? bbarb : bbara);
            const real nq = fq_reg[idx] + BQ[k] * f;
            const real nv = fv_reg[idx] + BV[k] * f;
            const real q = q_reg[idx];
            const real v = tv[k - bs];
            const real dq = nq - q, sq = q + nq;
            const real rx = ak * half_r(sq);
            modal = modal + f * dq - half_r((nv - v) * (nv + v) + OM2[k] * dq * sq);
            q_reg[idx] = nq;
            tv[k - bs] = nv;
            const int cl = MCON[k];
            if (cl >= 0) cp[cl] = cp[cl] + HAM[k] * nq;
            const real sx = CROSS[k] * nv, dx = SBINV[k] * nv;
            if (second) { rb = rb + rx; sb = sb + sx; db = db + dx; } else { ra = ra + rx; sa = sa + sx; da = da + dx; }
          }
        }
        tot[0] = ra; tot[1] = sa; tot[2] = da; tot[3] = rb; tot[4] = sb; tot[5] = db;
        const int nv_p2 = 3 + 3 * two;
        for (int i_ = 0; i_ < nv_p2; i_++) {
          const real w_ = warp_sum(tot[i_]);
          if (lane == 0) sh[i_ * NW + warp] = w_;
        }
        for (int cl_ = 0; cl_ < ncon; cl_++) {
          const real w_ = warp_sum(cp[cl_]);
          if (lane == 0) csh[cl_ * NW + warp] = w_;
        }
        BLOCK_SYNC_TG();
        if (tid == 0) {
          REA2[ga] = sum_warps(sh);
          SRC2[ga] = sum_warps(sh + NW);
          DD2[ga] = sum_warps(sh + 2 * NW);
          if (two) {
            REA2[gb] = sum_warps(sh + 3 * NW);
            SRC2[gb] = sum_warps(sh + 4 * NW);
            DD2[gb] = sum_warps(sh + 5 * NW);
          }
        }
        if (tid < ncon) {
          const int c = CONLIST[cb + tid];
          const real pos = sum_warps(csh + tid * NW) + CLIFT[c] * (CSTART[c] >= split ? b1b : b1a);
          store_out(POS, step * nc + c, pos);
        }
      } else {
        UNROLL
        for (int k = bs + tid; k < be; k += NT) {
          const int second = k >= split;
          const real ak = AK[k];
          const real f = ak * (second ? bbarb : bbara);
          const real nq = FQ[k] + BQ[k] * f;
          const real nv = FV[k] + BV[k] * f;
          const real q = Q[k];
          const real v = tv[k - bs];
          const real rx = ak * half_r(q + nq);
          modal = modal + f * (nq - q) - half_r(nv * nv - v * v + OM2[k] * (nq * nq - q * q));
          Q[k] = nq;
          tv[k - bs] = nv;
          const real sx = CROSS[k] * nv, dx = SBINV[k] * nv;
          if (second) { rb = rb + rx; sb = sb + sx; db = db + dx; } else { ra = ra + rx; sa = sa + sx; da = da + dx; }
        }
        BLOCK_SYNC();
        tot[0] = ra; tot[1] = sa; tot[2] = da; tot[3] = rb; tot[4] = sb; tot[5] = db;
        block_sum(tot, 3 + 3 * two, sh, tid);
        if (tid == 0) {
          REA2[ga] = tot[0]; SRC2[ga] = tot[1]; DD2[ga] = tot[2];
          if (two) { REA2[gb] = tot[3]; SRC2[gb] = tot[4]; DD2[gb] = tot[5]; }
        }
        for (int ci = cb + warp; ci < ce; ci += NW) {
          const int c = CONLIST[ci];
          real part = R(0.0);
          UNROLL
          for (int k = CSTART[c] + lane; k < CEND[c]; k += 32) part = part + HAM[k] * Q[k];
          const real pos = warp_sum(part) + CLIFT[c] * (CSTART[c] >= split ? b1b : b1a);
          if (lane == 0) store_out(POS, step * nc + c, pos);
        }
      }
    } else if (is_board) {
      TGM real* bfq_ = tmem;
      TGM real* br_ = bfq_ + r;
      for (int i = tid; i < r; i += NT) bfq_[i] = FQ[n + i];
      for (int i = tid; i < ng; i += NT) br_[i] = REA[i];
      BLOCK_SYNC_TG();
      real p0a = R(0.0), p0b = R(0.0), p1a = R(0.0), p1b = R(0.0);
      if (j0 < r) {
        for (int i = lane; i < r; i += 32) {
          const real fqx = bfq_[i];
          p0a = p0a + K4[j0 * r + i] * fqx;
          if (j1 < r) p1a = p1a + K4[j1 * r + i] * fqx;
        }
        for (int i = lane; i < ng; i += 32) {
          const real rx = br_[i];
          p0b = p0b + K5[j0 * ng + i] * rx;
          if (j1 < r) p1b = p1b + K5[j1 * ng + i] * rx;
        }
        qn0 = warp_sum(p0a + p0b);
        if (lane == 0) { qbo0 = Q[n + j0]; Q[n + j0] = qn0; }
        if (j1 < r) {
          qn1 = warp_sum(p1a + p1b);
          if (lane == 0) { qbo1 = Q[n + j1]; Q[n + j1] = qn1; }
        }
      }
    }
    GRID_SYNC();
    // P3: board velocity, flow, string loss and ledger; the groups' string loss (b2 = R5 fv_b + R6 rea2
    // + R2 src2) and commit; then the station speeds and first chain of the second damper call
    if (is_group) {
      real pa = R(0.0), pbb = R(0.0);
      GROUP_DOT(R5, FV + n, r, pa, pbb);
      GROUP_DOT(R6, REA2, ng, pa, pbb);
      GROUP_DOT(R2, SRC2, ng, pa, pbb);
      tot[0] = pa; tot[1] = pbb;
      block_sum(tot, 1 + two, sh, tid);
      const real b2a = tot[0], b2b = tot[1];
      STRING_LOSS(b2a, b2b);
      if (damp) { BLOCK_SYNC_TG(); STATIONS(); CHAIN_HALF(A0, A1, 1); } else SOURCES();
    } else if (is_board) {
      TGM real* bfv_ = tmem;
      TGM real* br2_ = bfv_ + r;
      TGM real* bs2_ = br2_ + ng;
      TGM real* bd2_ = bs2_ + ng;
      for (int i = tid; i < r; i += NT) bfv_[i] = FV[n + i];
      for (int i = tid; i < ng; i += NT) { br2_[i] = REA2[i]; bs2_[i] = SRC2[i]; bd2_[i] = DD2[i]; }
      BLOCK_SYNC_TG();
      if (j0 < r) {
        real fp0 = R(0.0), p0a = R(0.0), p0b = R(0.0), p0c = R(0.0);
        real fp1 = R(0.0), p1a = R(0.0), p1b = R(0.0), p1c = R(0.0);
        for (int i = lane; i < ng; i += 32) {
          const real ra = br2_[i], sx = bs2_[i], dx = bd2_[i];
          fp0 = fp0 + GT[j0 * ng + i] * ra;
          p0a = p0a + K7[j0 * ng + i] * ra;
          p0b = p0b + E2[j0 * ng + i] * sx;
          p0c = p0c + E3[j0 * ng + i] * dx;
          if (j1 < r) {
            fp1 = fp1 + GT[j1 * ng + i] * ra;
            p1a = p1a + K7[j1 * ng + i] * ra;
            p1b = p1b + E2[j1 * ng + i] * sx;
            p1c = p1c + E3[j1 * ng + i] * dx;
          }
        }
        for (int i = lane; i < r; i += 32) {
          const real fvx = bfv_[i];
          p0a = p0a + K6[j0 * r + i] * fvx;
          if (j1 < r) p1a = p1a + K6[j1 * r + i] * fvx;
        }
        const real f0 = warp_sum(fp0), fin0 = warp_sum((p0a + p0b) + p0c);
        if (lane == 0) {
          const int k = n + j0;
          const real nv = FV[k] + BV[k] * f0;
          modal = modal + f0 * (qn0 - qbo0) - half_r(nv * nv - dvb0 * dvb0 + OM2[k] * (qn0 * qn0 - qbo0 * qbo0))
            + half_r(nv * nv - fin0 * fin0);
          V[k] = fin0;
          if (!damp) store_out(TRACE, step * r + j0, fin0);
        }
        if (j1 < r) {
          const real f1 = warp_sum(fp1), fin1 = warp_sum((p1a + p1b) + p1c);
          if (lane == 0) {
            const int k = n + j1;
            const real nv = FV[k] + BV[k] * f1;
            modal = modal + f1 * (qn1 - qbo1) - half_r(nv * nv - dvb1 * dvb1 + OM2[k] * (qn1 * qn1 - qbo1 * qbo1))
              + half_r(nv * nv - fin1 * fin1);
            V[k] = fin1;
            if (!damp) store_out(TRACE, step * r + j1, fin1);
          }
        }
      }
    }
    GRID_SYNC();
    if (damp) {
      // D_2 (second damper half-step, fused dir 0 + dir 1): reads (A0, A1), chains next step into (A0B, A1B)
      if (is_group) {
        SUPERPOSE_HALF(V + n, A0, A1, step + 1 < steps);
        if (step + 1 < steps) {
          if (kw > 1) {
            const int st0_ = PST[pb];
            if (owner_mine) tc[pst - st0_ + lane] = su;
            BLOCK_SYNC_TG();
            if (mine && mp_owner < 0) su = tc[pst - st0_ + lane];
          }
          CHAIN_HALF(A0B, A1B, 0);
        } else {
          APPLY();
        }
      } else if (is_board && (skip & 8) == 0) {
        TGM real* bxb_ = tmem;
        TGM real* ba0_ = bxb_ + r;
        TGM real* ba1_ = ba0_ + np;
        for (int i = tid; i < r; i += NT) bxb_[i] = V[n + i];
        for (int i = tid; i < np; i += NT) { ba0_[i] = A0[i]; ba1_[i] = A1[i]; }
        BLOCK_SYNC_TG();
        if (j0 < r) {
          real p0 = R(0.0), q0 = R(0.0), p1 = R(0.0), q1 = R(0.0);
          for (int i = lane; i < r; i += 32) {
            const real xv = bxb_[i];
            p0 = p0 + VMH[j0 * r + i] * xv;
            if (j1 < r) p1 = p1 + VMH[j1 * r + i] * xv;
          }
          for (int i = lane; i < np; i += 32) {
            const real a0 = ba0_[i], a1 = ba1_[i];
            q0 = q0 + AM0[j0 * np + i] * a0 + AM1[j0 * np + i] * a1;
            if (j1 < r) q1 = q1 + AM0[j1 * np + i] * a0 + AM1[j1 * np + i] * a1;
          }
          const real o0 = warp_sum(p0 + q0);
          if (lane == 0) { VBT[j0] = o0; store_out(TRACE, step * r + j0, o0); }
          if (j1 < r) { const real o1 = warp_sum(p1 + q1); if (lane == 0) { VBT[j1] = o1; store_out(TRACE, step * r + j1, o1); } }
        }
      }
      GRID_SYNC();
    }
  }
  if (is_group) {
    BLOCK_SYNC_TG();
    if (reg_q) {
      UNROLL_ALL
      for (int idx = 0; idx < MAX_MPT; idx++) {
        const int k = bs + tid + idx * NT;
        if (k < be) { V[k] = tv[k - bs]; Q[k] = q_reg[idx]; }
      }
    } else {
      UNROLL
      for (int k = bs + tid; k < be; k += NT) V[k] = tv[k - bs];
    }
  } else if (is_board && damp && lane == 0) {
    if (j0 < r) V[n + j0] = VBT[j0];
    if (j1 < r) V[n + j1] = VBT[j1];
  }
  tot[0] = modal; tot[1] = dloss;
  block_sum(tot, 2, sh, tid);
  if (tid == 0) { store_out(LOSS, 2 * blk, tot[0]); store_out(LOSS, 2 * blk + 1, tot[1]); }
}
