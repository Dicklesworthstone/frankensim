//! Packed Structure-of-Arrays SIMD banks and declared-precision modal stepping
//! (`frankensim-rc-1109-root-3gc12.15.5`).
//!
//! Uses `fs_simd::ops()` behind its safe one-shot dispatch table (NEON on aarch64,
//! AVX2+FMA on x86-64, SIMD128 on wasm32+simd128, scalar twin elsewhere). All
//! coefficient banks are prepared cold and workspaces pre-allocated outside the
//! audio loop (zero per-step heap allocation).

use core::fmt;

use super::{
    ExactZohCoefficients, ModalAcousticMode, ModalAcousticState, ModalAcousticTimeBudget,
    ModalAcousticTimeError, ModalAcousticWorkspace, ModalViscousLoss, PreparedZohCoefficients, Sum,
    advance_exact_zoh_increment, check_limit, held_force_pressure_quadrature, modal_energy,
};

/// Declared arithmetic precision for exact-linear modal time stepping.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ModalStepPrecision {
    /// Full IEEE-754 binary64 state, transition, and compensated energy accounts
    /// (default; bit-identical to the scalar reference on all existing runs).
    #[default]
    F64,
    /// Single-precision (`f32`) SIMD state, transition, and `f32` energy/work
    /// sums; outputs widen to `f64` with explicit `f32` scale-aware balance
    /// allowance and full ledger defect reporting.
    F32,
    /// Mixed precision: `f32` SIMD state/transition kernel paired with `f64`
    /// compensated (`Sum`) accumulators for stored energy, work, and dissipation.
    MixedF32WithF64Accounts,
}

impl ModalStepPrecision {
    /// Canonical lowercase label for plans, receipts, and JSON reports.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F64 => "f64",
            Self::F32 => "f32",
            Self::MixedF32WithF64Accounts => "mixed",
        }
    }

    /// Machine epsilon of the state-evolution arithmetic.
    #[must_use]
    pub const fn state_epsilon(self) -> f64 {
        match self {
            Self::F64 => f64::EPSILON,
            Self::F32 | Self::MixedF32WithF64Accounts => f32::EPSILON as f64,
        }
    }
}

impl fmt::Display for ModalStepPrecision {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Cold-prepared SoA `f64` coefficient bank for damped short-step audio-rate modes.
#[derive(Debug)]
pub(super) struct SoaDampedBankF64 {
    omega_sq: Box<[f64]>,
    vel_gain: Box<[f64]>,
    disp_gain: Box<[f64]>,
    vel_dec: Box<[f64]>,
}

impl SoaDampedBankF64 {
    pub(super) fn try_build(
        modes: &[ModalAcousticMode],
        coeffs: &[PreparedZohCoefficients],
    ) -> Option<Self> {
        let n = modes.len();
        if n == 0 || coeffs.len() != n {
            return None;
        }
        let mut omega_sq = Vec::with_capacity(n);
        let mut vel_gain = Vec::with_capacity(n);
        let mut disp_gain = Vec::with_capacity(n);
        let mut vel_dec = Vec::with_capacity(n);
        for (mode, prep) in modes.iter().zip(coeffs) {
            let ExactZohCoefficients::Damped {
                velocity_gain,
                displacement_gain,
                position_decrement,
                velocity_decrement,
                ..
            } = prep.transition
            else {
                return None;
            };
            let w2 = mode.angular_frequency_rad_s * mode.angular_frequency_rad_s;
            if !w2.is_normal() || position_decrement.abs() >= 0.5 || velocity_decrement.abs() >= 0.5
            {
                return None;
            }
            omega_sq.push(w2);
            vel_gain.push(velocity_gain);
            disp_gain.push(displacement_gain);
            vel_dec.push(velocity_decrement);
        }
        Some(Self {
            omega_sq: omega_sq.into_boxed_slice(),
            vel_gain: vel_gain.into_boxed_slice(),
            disp_gain: disp_gain.into_boxed_slice(),
            vel_dec: vel_dec.into_boxed_slice(),
        })
    }
}

/// Cold-prepared SoA `f32` coefficient bank for 4/8-lane `f32` SIMD stepping.
#[derive(Debug)]
pub(super) struct SoaDampedBankF32 {
    neg_omega_sq: Box<[f32]>,
    omega_sq: Box<[f32]>,
    vel_gain: Box<[f32]>,
    disp_gain: Box<[f32]>,
    neg_vel_dec: Box<[f32]>,
    r00: Box<[f32]>,
    r01: Box<[f32]>,
    r11: Box<[f32]>,
    f_scale: Box<[f32]>,
    neg_q_scale: Box<[f32]>,
    roundoff_factor: Box<[f32]>,
}

impl SoaDampedBankF32 {
    pub(super) fn try_build(
        modes: &[ModalAcousticMode],
        coeffs: &[PreparedZohCoefficients],
        dt_s: f64,
    ) -> Option<Self> {
        let n = modes.len();
        if n == 0 || coeffs.len() != n {
            return None;
        }
        let mut neg_omega_sq = Vec::with_capacity(n);
        let mut omega_sq = Vec::with_capacity(n);
        let mut vel_gain = Vec::with_capacity(n);
        let mut disp_gain = Vec::with_capacity(n);
        let mut neg_vel_dec = Vec::with_capacity(n);
        let mut r00 = Vec::with_capacity(n);
        let mut r01 = Vec::with_capacity(n);
        let mut r11 = Vec::with_capacity(n);
        let mut f_scale = Vec::with_capacity(n);
        let mut neg_q_scale = Vec::with_capacity(n);
        let mut roundoff_factor = Vec::with_capacity(n);
        for (mode, prep) in modes.iter().zip(coeffs) {
            let ExactZohCoefficients::Damped {
                velocity_gain,
                displacement_gain,
                position_decrement,
                velocity_decrement,
                ..
            } = prep.transition
            else {
                return None;
            };
            let w = mode.angular_frequency_rad_s;
            let w2 = w * w;
            let w2_f = w2 as f32;
            if !w2.is_normal()
                || !w2_f.is_normal()
                || position_decrement.abs() >= 0.5
                || velocity_decrement.abs() >= 0.5
            {
                return None;
            }
            let (c00, c01, c11, rf) = prep.viscous_integral.coeffs();
            let angle = w * dt_s;
            let (fs, qs) = if angle > 1.0 {
                (1.0 / w, w)
            } else {
                (dt_s, w * angle)
            };
            let vals = [
                w2_f,
                velocity_gain as f32,
                displacement_gain as f32,
                velocity_decrement as f32,
                c00 as f32,
                c01 as f32,
                c11 as f32,
                fs as f32,
                qs as f32,
                rf as f32,
            ];
            if vals.iter().any(|v| !v.is_finite()) {
                return None;
            }
            neg_omega_sq.push(-w2_f);
            omega_sq.push(w2_f);
            vel_gain.push(velocity_gain as f32);
            disp_gain.push(displacement_gain as f32);
            neg_vel_dec.push(-(velocity_decrement as f32));
            r00.push(c00 as f32);
            r01.push(c01 as f32);
            r11.push(c11 as f32);
            f_scale.push(fs as f32);
            neg_q_scale.push(-(qs as f32));
            roundoff_factor.push((rf as f32).max(64.0 * f32::EPSILON));
        }
        Some(Self {
            neg_omega_sq: neg_omega_sq.into_boxed_slice(),
            omega_sq: omega_sq.into_boxed_slice(),
            vel_gain: vel_gain.into_boxed_slice(),
            disp_gain: disp_gain.into_boxed_slice(),
            neg_vel_dec: neg_vel_dec.into_boxed_slice(),
            r00: r00.into_boxed_slice(),
            r01: r01.into_boxed_slice(),
            r11: r11.into_boxed_slice(),
            f_scale: f_scale.into_boxed_slice(),
            neg_q_scale: neg_q_scale.into_boxed_slice(),
            roundoff_factor: roundoff_factor.into_boxed_slice(),
        })
    }
}

/// Pre-allocated SoA scratch buffers held inside [`ModalAcousticWorkspace`].
#[derive(Clone, Debug)]
pub(super) struct SimdModalScratch {
    q0_f64: Vec<f64>,
    v0_f64: Vec<f64>,
    restoring_f64: Vec<f64>,
    tmp_a_f64: Vec<f64>,
    tmp_b_f64: Vec<f64>,
    inc_f64: Vec<f64>,
    v1_f64: Vec<f64>,
    work_f64: Vec<f64>,
    q0_f32: Vec<f32>,
    v0_f32: Vec<f32>,
    f_f32: Vec<f32>,
    restoring_f32: Vec<f32>,
    tmp_f32: Vec<f32>,
    inc_f32: Vec<f32>,
    dv_f32: Vec<f32>,
    r_f32: Vec<f32>,
    first_f32: Vec<f32>,
    cr_f32: Vec<f32>,
}

impl SimdModalScratch {
    pub(super) fn new(count: usize) -> Self {
        Self {
            q0_f64: vec![0.0; count],
            v0_f64: vec![0.0; count],
            restoring_f64: vec![0.0; count],
            tmp_a_f64: vec![0.0; count],
            tmp_b_f64: vec![0.0; count],
            inc_f64: vec![0.0; count],
            v1_f64: vec![0.0; count],
            work_f64: vec![0.0; count],
            q0_f32: vec![0.0; count],
            v0_f32: vec![0.0; count],
            f_f32: vec![0.0; count],
            restoring_f32: vec![0.0; count],
            tmp_f32: vec![0.0; count],
            inc_f32: vec![0.0; count],
            dv_f32: vec![0.0; count],
            r_f32: vec![0.0; count],
            first_f32: vec![0.0; count],
            cr_f32: vec![0.0; count],
        }
    }
}

/// Execute the `f64` SIMD damped short-step bank via `fs_simd::ops().mul_elem`,
/// preserving exact IEEE-754 bitwise agreement with scalar unfused ZOH.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(super) fn stage_f64_simd_damped(
    modes: &[ModalAcousticMode],
    states: &[ModalAcousticState],
    forces: &[f64],
    duration_s: f64,
    bank: &SoaDampedBankF64,
    coeffs: &[PreparedZohCoefficients],
    budget: ModalAcousticTimeBudget,
    workspace: &mut ModalAcousticWorkspace,
) -> Result<(), ModalAcousticTimeError> {
    let ops = fs_simd::ops();
    let n = modes.len();
    let s = &mut workspace.simd;
    for (k, state) in states.iter().enumerate() {
        s.q0_f64[k] = state.displacement_m_sqrt_kg;
        s.v0_f64[k] = state.velocity_m_sqrt_kg_per_s;
    }
    // spring = omega_sq * q0; restoring = force - spring
    (ops.mul_elem)(&bank.omega_sq, &s.q0_f64, &mut s.tmp_a_f64);
    for ((dst, &force), &spring) in s
        .restoring_f64
        .iter_mut()
        .zip(forces.iter())
        .zip(s.tmp_a_f64.iter())
    {
        *dst = force - spring;
    }
    // inc = vel_gain * v0 + disp_gain * restoring
    (ops.mul_elem)(&bank.vel_gain, &s.v0_f64, &mut s.tmp_a_f64);
    (ops.mul_elem)(&bank.disp_gain, &s.restoring_f64, &mut s.tmp_b_f64);
    for k in 0..n {
        s.inc_f64[k] = s.tmp_a_f64[k] + s.tmp_b_f64[k];
    }
    // v1 = v0 + (vel_gain * restoring - vel_dec * v0)
    (ops.mul_elem)(&bank.vel_gain, &s.restoring_f64, &mut s.tmp_a_f64);
    (ops.mul_elem)(&bank.vel_dec, &s.v0_f64, &mut s.tmp_b_f64);
    for k in 0..n {
        s.v1_f64[k] = s.v0_f64[k] + (s.tmp_a_f64[k] - s.tmp_b_f64[k]);
    }
    // work = force * inc
    (ops.mul_elem)(forces, &s.inc_f64, &mut s.work_f64);

    let mut pressure_pa = Sum::default();
    let mut input_work = Sum::default();
    let mut energy_before_j = Sum::default();
    let mut energy_after_j = Sum::default();
    let mut viscous_dissipation_j = Sum::default();
    let mut dissipation_roundoff_tolerance_j = Sum::default();
    for k in 0..n {
        let mode = modes[k];
        let state = states[k];
        let next = ModalAcousticState {
            displacement_m_sqrt_kg: s.q0_f64[k] + s.inc_f64[k],
            velocity_m_sqrt_kg_per_s: s.v1_f64[k],
        };
        check_limit(
            "absolute modal displacement",
            next.displacement_m_sqrt_kg.abs(),
            budget.maximum_abs_displacement_m_sqrt_kg,
        )?;
        check_limit(
            "absolute modal velocity",
            next.velocity_m_sqrt_kg_per_s.abs(),
            budget.maximum_abs_velocity_m_sqrt_kg_per_s,
        )?;
        let before = modal_energy(mode, state);
        let after = modal_energy(mode, next);
        let work = s.work_f64[k];
        let (loss, loss_allowance) = coeffs[k]
            .viscous_integral
            .evaluate(mode, state, forces[k], duration_s);
        energy_before_j.add(before);
        energy_after_j.add(after);
        input_work.add(work);
        let balance_loss = work - (after - before);
        let balance_allowance =
            256.0 * f64::EPSILON * work.abs().max(before).max(after).max(f64::MIN_POSITIVE)
                + loss_allowance;
        if !(loss.is_finite() && loss_allowance.is_finite()) {
            return Err(ModalAcousticTimeError::InvalidInput {
                what: "mode-local work and viscous integrals must be finite",
            });
        }
        if balance_loss < -balance_allowance {
            return Err(ModalAcousticTimeError::NegativeDissipation {
                dissipation_j: balance_loss,
                tolerance_j: balance_allowance,
            });
        }
        if (balance_loss - loss).abs() > balance_allowance {
            return Err(ModalAcousticTimeError::InvalidInput {
                what: "independent viscous heat and held-force energy balance disagree",
            });
        }
        viscous_dissipation_j.add(loss);
        dissipation_roundoff_tolerance_j.add(loss_allowance);
        workspace.frame.modal_viscous_losses[k] = ModalViscousLoss {
            energy_j: loss,
            roundoff_tolerance_j: loss_allowance,
        };
        pressure_pa.add(mode.pressure_per_modal_velocity.re * next.velocity_m_sqrt_kg_per_s);
        pressure_pa.add(held_force_pressure_quadrature(
            mode.angular_frequency_rad_s,
            next.displacement_m_sqrt_kg,
            mode.pressure_per_modal_velocity.im,
            forces[k],
        ));
        workspace.frame.modal_energy_j[k] = after;
        workspace.candidate[k] = next;
    }
    finalize_f64_frame(
        n,
        budget,
        workspace,
        pressure_pa.value(),
        energy_before_j.value(),
        energy_after_j.value(),
        input_work.value(),
        viscous_dissipation_j.value(),
        dissipation_roundoff_tolerance_j.value(),
    )
}

#[allow(clippy::too_many_arguments)]
fn finalize_f64_frame(
    n: usize,
    budget: ModalAcousticTimeBudget,
    workspace: &mut ModalAcousticWorkspace,
    pressure_pa: f64,
    energy_before_j: f64,
    energy_after_j: f64,
    input_work_j: f64,
    viscous_dissipation_j: f64,
    mut dissipation_roundoff_tolerance_j: f64,
) -> Result<(), ModalAcousticTimeError> {
    check_limit(
        "total modal energy",
        energy_after_j,
        budget.maximum_total_energy_j,
    )?;
    check_limit(
        "absolute observer pressure",
        pressure_pa.abs(),
        budget.maximum_abs_pressure_pa,
    )?;
    if ![
        pressure_pa,
        energy_before_j,
        energy_after_j,
        input_work_j,
        viscous_dissipation_j,
        dissipation_roundoff_tolerance_j,
    ]
    .into_iter()
    .all(f64::is_finite)
    {
        return Err(ModalAcousticTimeError::InvalidInput {
            what: "sample transition produced a non-finite result",
        });
    }
    let balance_loss = input_work_j - (energy_after_j - energy_before_j);
    let scale = input_work_j
        .abs()
        .max(energy_before_j)
        .max(energy_after_j)
        .max(f64::MIN_POSITIVE);
    dissipation_roundoff_tolerance_j += (16.0 + n as f64) * f64::EPSILON * viscous_dissipation_j;
    let balance_allowance = 256.0 * f64::EPSILON * scale + dissipation_roundoff_tolerance_j;
    if (balance_loss - viscous_dissipation_j).abs() > balance_allowance {
        return Err(ModalAcousticTimeError::InvalidInput {
            what: "aggregate viscous integral and held-force energy balance disagree",
        });
    }
    workspace.frame.observer_pressure_pa = pressure_pa;
    workspace.frame.total_modal_energy_j = energy_after_j;
    workspace.frame.input_work_j = input_work_j;
    workspace.frame.viscous_dissipation_j = viscous_dissipation_j;
    workspace.frame.dissipation_roundoff_tolerance_j = dissipation_roundoff_tolerance_j;
    Ok(())
}

/// Execute packed 4/8-lane `f32` SIMD damped modal stepping (`F32` or
/// `MixedF32WithF64Accounts`) via `fs_simd::ops()`.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(super) fn stage_f32_simd_damped(
    modes: &[ModalAcousticMode],
    states: &[ModalAcousticState],
    forces: &[f64],
    bank: &SoaDampedBankF32,
    budget: ModalAcousticTimeBudget,
    f64_accounts: bool,
    workspace: &mut ModalAcousticWorkspace,
) -> Result<(), ModalAcousticTimeError> {
    let ops = fs_simd::ops();
    let n = modes.len();
    let s = &mut workspace.simd;
    for k in 0..n {
        let q = states[k].displacement_m_sqrt_kg as f32;
        let v = states[k].velocity_m_sqrt_kg_per_s as f32;
        let f = forces[k] as f32;
        if !(q.is_finite() && v.is_finite() && f.is_finite()) {
            return Err(ModalAcousticTimeError::InvalidInput {
                what: "f32 modal state or force overflowed binary32 range",
            });
        }
        s.q0_f32[k] = q;
        s.v0_f32[k] = v;
        s.f_f32[k] = f;
    }
    // restoring = (-omega^2) * q0 + force
    (ops.fma3_f32)(
        &bank.neg_omega_sq,
        &s.q0_f32,
        &s.f_f32,
        &mut s.restoring_f32,
    );
    // inc = disp_gain * restoring + vel_gain * v0
    (ops.mul_elem_f32)(&bank.vel_gain, &s.v0_f32, &mut s.tmp_f32);
    (ops.fma3_f32)(
        &bank.disp_gain,
        &s.restoring_f32,
        &s.tmp_f32,
        &mut s.inc_f32,
    );
    // dv = vel_gain * restoring + (-vel_dec) * v0
    (ops.mul_elem_f32)(&bank.neg_vel_dec, &s.v0_f32, &mut s.tmp_f32);
    (ops.fma3_f32)(&bank.vel_gain, &s.restoring_f32, &s.tmp_f32, &mut s.dv_f32);
    // Viscous Gramian in f32 SIMD: r = f_scale * f + (-q_scale) * q0
    (ops.mul_elem_f32)(&bank.neg_q_scale, &s.q0_f32, &mut s.tmp_f32);
    (ops.fma3_f32)(&bank.f_scale, &s.f_f32, &s.tmp_f32, &mut s.r_f32);
    (ops.mul_elem_f32)(&bank.r00, &s.v0_f32, &mut s.tmp_f32);
    (ops.fma3_f32)(&bank.r01, &s.r_f32, &s.tmp_f32, &mut s.first_f32);
    (ops.mul_elem_f32)(&bank.r11, &s.r_f32, &mut s.cr_f32);

    let mut pressure_pa = Sum::default();
    let mut before_sum = Sum::default();
    let mut after_sum = Sum::default();
    let mut work_sum = Sum::default();
    let mut diss_sum = Sum::default();
    let mut diss_tol_sum = Sum::default();
    let mut before_f32 = 0.0_f32;
    let mut after_f32 = 0.0_f32;
    let mut diss_f32 = 0.0_f32;
    let mut endpoint_scale = 0.0_f64;

    for k in 0..n {
        let mode = modes[k];
        let q1_f = s.q0_f32[k] + s.inc_f32[k];
        let v1_f = s.v0_f32[k] + s.dv_f32[k];
        if !(q1_f.is_finite() && v1_f.is_finite()) {
            return Err(ModalAcousticTimeError::InvalidInput {
                what: "f32 modal transition produced a non-finite state",
            });
        }
        let next = ModalAcousticState {
            displacement_m_sqrt_kg: f64::from(q1_f),
            velocity_m_sqrt_kg_per_s: f64::from(v1_f),
        };
        check_limit(
            "absolute modal displacement",
            next.displacement_m_sqrt_kg.abs(),
            budget.maximum_abs_displacement_m_sqrt_kg,
        )?;
        check_limit(
            "absolute modal velocity",
            next.velocity_m_sqrt_kg_per_s.abs(),
            budget.maximum_abs_velocity_m_sqrt_kg_per_s,
        )?;
        let f_val = f64::from(s.f_f32[k]);
        let inc_val = f64::from(s.inc_f32[k]);
        let (before, after, work) = if f64_accounts {
            (
                modal_energy(mode, states[k]),
                modal_energy(mode, next),
                f_val * inc_val,
            )
        } else {
            let e0 = 0.5_f32
                * (s.v0_f32[k] * s.v0_f32[k] + bank.omega_sq[k] * s.q0_f32[k] * s.q0_f32[k]);
            let e1 = 0.5_f32 * (v1_f * v1_f + bank.omega_sq[k] * q1_f * q1_f);
            before_f32 += e0;
            after_f32 += e1;
            (
                f64::from(e0),
                f64::from(e1),
                f64::from(s.f_f32[k] * s.inc_f32[k]),
            )
        };
        let first = s.first_f32[k];
        let cr = s.cr_f32[k];
        let heat_f = first.mul_add(first, cr * cr);
        let mag_f = (bank.r00[k] * s.v0_f32[k]).abs() + (bank.r01[k] * s.r_f32[k]).abs();
        let loss_allow_f =
            bank.roundoff_factor[k] * (mag_f * mag_f + cr * cr).max(f32::MIN_POSITIVE);
        let (loss, loss_allow) = (f64::from(heat_f), f64::from(loss_allow_f));
        if !(before.is_finite()
            && after.is_finite()
            && work.is_finite()
            && loss.is_finite()
            && loss_allow.is_finite())
        {
            return Err(ModalAcousticTimeError::InvalidInput {
                what: "f32 modal energy or dissipation became non-finite",
            });
        }
        let fq = f_val.abs()
            * (states[k].displacement_m_sqrt_kg.abs() + next.displacement_m_sqrt_kg.abs());
        endpoint_scale += fq;
        let mode_scale = work
            .abs()
            .max(before)
            .max(after)
            .max(fq)
            .max(f64::MIN_POSITIVE);
        let mode_allow = 64.0 * f64::from(f32::EPSILON) * mode_scale + loss_allow;
        let balance_loss = work - (after - before);
        if balance_loss < -mode_allow {
            return Err(ModalAcousticTimeError::NegativeDissipation {
                dissipation_j: balance_loss,
                tolerance_j: mode_allow,
            });
        }
        if (balance_loss - loss).abs() > mode_allow {
            return Err(ModalAcousticTimeError::InvalidInput {
                what: "f32 viscous heat and held-force energy balance disagree beyond f32 rounding",
            });
        }
        if f64_accounts {
            before_sum.add(before);
            after_sum.add(after);
            work_sum.add(work);
            diss_sum.add(loss);
        } else {
            diss_f32 += heat_f;
        }
        diss_tol_sum.add(loss_allow);
        workspace.frame.modal_viscous_losses[k] = ModalViscousLoss {
            energy_j: loss,
            roundoff_tolerance_j: loss_allow,
        };
        pressure_pa.add(mode.pressure_per_modal_velocity.re * next.velocity_m_sqrt_kg_per_s);
        pressure_pa.add(held_force_pressure_quadrature(
            mode.angular_frequency_rad_s,
            next.displacement_m_sqrt_kg,
            mode.pressure_per_modal_velocity.im,
            f_val,
        ));
        workspace.frame.modal_energy_j[k] = after;
        workspace.candidate[k] = next;
    }

    let (energy_before_j, energy_after_j, input_work_j, viscous_dissipation_j) = if f64_accounts {
        (
            before_sum.value(),
            after_sum.value(),
            work_sum.value(),
            diss_sum.value(),
        )
    } else {
        (
            f64::from(before_f32),
            f64::from(after_f32),
            f64::from((ops.dot_f32)(&s.f_f32, &s.inc_f32)),
            f64::from(diss_f32),
        )
    };
    let pressure_pa = pressure_pa.value();
    check_limit(
        "total modal energy",
        energy_after_j,
        budget.maximum_total_energy_j,
    )?;
    check_limit(
        "absolute observer pressure",
        pressure_pa.abs(),
        budget.maximum_abs_pressure_pa,
    )?;
    let diss_tol =
        diss_tol_sum.value() + (16.0 + n as f64) * f64::from(f32::EPSILON) * viscous_dissipation_j;
    if ![
        pressure_pa,
        energy_before_j,
        energy_after_j,
        input_work_j,
        viscous_dissipation_j,
        diss_tol,
    ]
    .into_iter()
    .all(f64::is_finite)
    {
        return Err(ModalAcousticTimeError::InvalidInput {
            what: "f32 sample transition produced a non-finite aggregate",
        });
    }
    let scale = input_work_j
        .abs()
        .max(energy_before_j)
        .max(energy_after_j)
        .max(endpoint_scale)
        .max(f64::MIN_POSITIVE);
    let agg_allow = 64.0 * (1.0 + n as f64) * f64::from(f32::EPSILON) * scale + diss_tol;
    let balance_loss = input_work_j - (energy_after_j - energy_before_j);
    if (balance_loss - viscous_dissipation_j).abs() > agg_allow {
        return Err(ModalAcousticTimeError::InvalidInput {
            what: "aggregate f32 viscous integral and energy balance disagree beyond f32 rounding",
        });
    }
    workspace.frame.observer_pressure_pa = pressure_pa;
    workspace.frame.total_modal_energy_j = energy_after_j;
    workspace.frame.input_work_j = input_work_j;
    workspace.frame.viscous_dissipation_j = viscous_dissipation_j;
    workspace.frame.dissipation_roundoff_tolerance_j = diss_tol;
    Ok(())
}

/// Scalar `f32`-quantized fallback for non-short-step, undamped, or free modes.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(super) fn stage_f32_scalar_fallback(
    modes: &[ModalAcousticMode],
    states: &[ModalAcousticState],
    forces: &[f64],
    duration_s: f64,
    coeffs: Option<&[PreparedZohCoefficients]>,
    prepare: impl Fn(usize, ModalAcousticMode) -> PreparedZohCoefficients,
    budget: ModalAcousticTimeBudget,
    f64_accounts: bool,
    workspace: &mut ModalAcousticWorkspace,
) -> Result<(), ModalAcousticTimeError> {
    let n = modes.len();
    let mut pressure_pa = Sum::default();
    let mut before_sum = Sum::default();
    let mut after_sum = Sum::default();
    let mut work_sum = Sum::default();
    let mut diss_sum = Sum::default();
    let mut diss_tol_sum = Sum::default();
    let mut before_f32 = 0.0_f32;
    let mut after_f32 = 0.0_f32;
    let mut work_f32 = 0.0_f32;
    let mut diss_f32 = 0.0_f32;
    let mut endpoint_scale = 0.0_f64;
    for k in 0..n {
        let mode = modes[k];
        let q0_f = states[k].displacement_m_sqrt_kg as f32;
        let v0_f = states[k].velocity_m_sqrt_kg_per_s as f32;
        let f_f = forces[k] as f32;
        if !(q0_f.is_finite() && v0_f.is_finite() && f_f.is_finite()) {
            return Err(ModalAcousticTimeError::InvalidInput {
                what: "f32 modal state or force overflowed binary32 range",
            });
        }
        let q_state = ModalAcousticState {
            displacement_m_sqrt_kg: f64::from(q0_f),
            velocity_m_sqrt_kg_per_s: f64::from(v0_f),
        };
        let prep = match coeffs {
            Some(c) => c[k],
            None => prepare(k, mode),
        };
        let (raw_next, raw_inc) =
            advance_exact_zoh_increment(mode, q_state, f64::from(f_f), prep.transition);
        let q1_f = raw_next.displacement_m_sqrt_kg as f32;
        let v1_f = raw_next.velocity_m_sqrt_kg_per_s as f32;
        let inc_f = raw_inc as f32;
        if !(q1_f.is_finite() && v1_f.is_finite() && inc_f.is_finite()) {
            return Err(ModalAcousticTimeError::InvalidInput {
                what: "f32 modal transition produced a non-finite state",
            });
        }
        let next = ModalAcousticState {
            displacement_m_sqrt_kg: f64::from(q1_f),
            velocity_m_sqrt_kg_per_s: f64::from(v1_f),
        };
        check_limit(
            "absolute modal displacement",
            next.displacement_m_sqrt_kg.abs(),
            budget.maximum_abs_displacement_m_sqrt_kg,
        )?;
        check_limit(
            "absolute modal velocity",
            next.velocity_m_sqrt_kg_per_s.abs(),
            budget.maximum_abs_velocity_m_sqrt_kg_per_s,
        )?;
        let (raw_loss, raw_allow) =
            prep.viscous_integral
                .evaluate(mode, q_state, f64::from(f_f), duration_s);
        let before = modal_energy(mode, states[k]);
        let after = modal_energy(mode, next);
        let work = f64::from(f_f) * f64::from(inc_f);
        let (loss, loss_allow) = if f64_accounts {
            (raw_loss, raw_allow)
        } else {
            before_f32 += before as f32;
            after_f32 += after as f32;
            work_f32 += f_f * inc_f;
            let lf = raw_loss as f32;
            diss_f32 += lf;
            (
                f64::from(lf),
                raw_allow.max(f64::from(f32::EPSILON) * raw_loss.abs()),
            )
        };
        let fq = f64::from(f_f).abs()
            * (states[k].displacement_m_sqrt_kg.abs() + next.displacement_m_sqrt_kg.abs());
        endpoint_scale += fq;
        let mode_scale = work
            .abs()
            .max(before)
            .max(after)
            .max(fq)
            .max(f64::MIN_POSITIVE);
        let mode_allow = 64.0 * f64::from(f32::EPSILON) * mode_scale + loss_allow;
        let balance_loss = work - (after - before);
        if balance_loss < -mode_allow {
            return Err(ModalAcousticTimeError::NegativeDissipation {
                dissipation_j: balance_loss,
                tolerance_j: mode_allow,
            });
        }
        if (balance_loss - loss).abs() > mode_allow {
            return Err(ModalAcousticTimeError::InvalidInput {
                what: "f32 viscous heat and held-force energy balance disagree beyond f32 rounding",
            });
        }
        if f64_accounts {
            before_sum.add(before);
            after_sum.add(after);
            work_sum.add(work);
            diss_sum.add(loss);
        }
        diss_tol_sum.add(loss_allow);
        workspace.frame.modal_viscous_losses[k] = ModalViscousLoss {
            energy_j: loss,
            roundoff_tolerance_j: loss_allow,
        };
        pressure_pa.add(mode.pressure_per_modal_velocity.re * next.velocity_m_sqrt_kg_per_s);
        pressure_pa.add(held_force_pressure_quadrature(
            mode.angular_frequency_rad_s,
            next.displacement_m_sqrt_kg,
            mode.pressure_per_modal_velocity.im,
            f64::from(f_f),
        ));
        workspace.frame.modal_energy_j[k] = after;
        workspace.candidate[k] = next;
    }
    let (energy_before_j, energy_after_j, input_work_j, viscous_dissipation_j) = if f64_accounts {
        (
            before_sum.value(),
            after_sum.value(),
            work_sum.value(),
            diss_sum.value(),
        )
    } else {
        (
            f64::from(before_f32),
            f64::from(after_f32),
            f64::from(work_f32),
            f64::from(diss_f32),
        )
    };
    let pressure_pa = pressure_pa.value();
    check_limit(
        "total modal energy",
        energy_after_j,
        budget.maximum_total_energy_j,
    )?;
    check_limit(
        "absolute observer pressure",
        pressure_pa.abs(),
        budget.maximum_abs_pressure_pa,
    )?;
    let diss_tol =
        diss_tol_sum.value() + (16.0 + n as f64) * f64::from(f32::EPSILON) * viscous_dissipation_j;
    let scale = input_work_j
        .abs()
        .max(energy_before_j)
        .max(energy_after_j)
        .max(endpoint_scale)
        .max(f64::MIN_POSITIVE);
    let agg_allow = 64.0 * (1.0 + n as f64) * f64::from(f32::EPSILON) * scale + diss_tol;
    let balance_loss = input_work_j - (energy_after_j - energy_before_j);
    if (balance_loss - viscous_dissipation_j).abs() > agg_allow {
        return Err(ModalAcousticTimeError::InvalidInput {
            what: "aggregate f32 viscous integral and energy balance disagree beyond f32 rounding",
        });
    }
    workspace.frame.observer_pressure_pa = pressure_pa;
    workspace.frame.total_modal_energy_j = energy_after_j;
    workspace.frame.input_work_j = input_work_j;
    workspace.frame.viscous_dissipation_j = viscous_dissipation_j;
    workspace.frame.dissipation_roundoff_tolerance_j = diss_tol;
    Ok(())
}
