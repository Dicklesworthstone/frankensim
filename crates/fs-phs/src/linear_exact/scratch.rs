//! Allocation-free warm-step dense affine flow and positive source-loss
//! evaluation using caller-owned scratch workspaces.
//!
//! These entry points execute the exact same scaling, Taylor/doubling
//! recurrence, double-double precision escalation, Gauss/QR positive heat
//! integral, and compensated contractions as [`super::prepared::PreparedQuadraticFlow`]
//! and [`super::PreparedSourceLoss`], reusing caller-supplied buffers instead
//! of allocating temporary matrices on every call.

use super::gramian::{
    accumulate_with_packed, dd_add, dd_div, dd_mul, dd_mul_plain, doubling_rounding_bound,
    two_prod as gram_two_prod,
};
use super::positive_heat::{
    CompensatedQrScratch, compensated_integral_root_into, qr_doubling_rounding_bound,
};
use super::{
    DenseExponentialBudget, EXACT_BALANCE_RELATIVE, MAX_LINEAR_EXPONENTIAL_BLOCK_DIM, finite,
    refuse,
};
use crate::interconnection::accumulation::Sum;
use crate::{PhsError, PreparedStepError};
use fs_math::{
    det,
    eft::{two_prod, two_sum},
};

const QR_NB: usize = 32;

fn poll(cancelled: &mut impl FnMut() -> bool) -> Result<(), PreparedStepError> {
    if cancelled() {
        Err(PreparedStepError::Cancelled)
    } else {
        Ok(())
    }
}

/// Reusable workspace for [`eval_identity_affine_flow_into`].
#[derive(Default)]
pub struct IdentityAffineFlowScratch {
    aug_generator: Vec<f64>,
    half_rows: Vec<f64>,
    a: Vec<f64>,
    transition: Vec<f64>,
    e_term: Vec<f64>,
    terms: Vec<f64>,
    orders: Vec<u32>,
    first_transition: Vec<f64>,
    newly_converged: Vec<usize>,
    we_row: Vec<f64>,
    we_column: Vec<f64>,
    group_transition: Vec<f64>,
    tmp_mat: Vec<f64>,
    packed: Vec<f64>,
    dd_transition: Vec<(f64, f64)>,
    dd_e_term: Vec<(f64, f64)>,
    dd_group_transition: Vec<(f64, f64)>,
    dd_tmp_mat: Vec<(f64, f64)>,
    dd_rows: Vec<(f64, f64)>,
    dd_terms: Vec<(f64, f64)>,
    dd_we_row: Vec<(f64, f64)>,
    dd_we_column: Vec<(f64, f64)>,
    z_aug: Vec<f64>,
}

fn product_into(out: &mut [f64], a: &[f64], b: &[f64], n: usize, packed: &mut Vec<f64>) {
    out.fill(0.0);
    accumulate_with_packed(out, a, b, n, packed);
}

fn largest_f64(a: &[f64]) -> f64 {
    a.iter().fold(0.0_f64, |norm, value| norm.max(value.abs()))
}

fn largest_dd(a: &[(f64, f64)]) -> f64 {
    a.iter().fold(0.0_f64, |norm, value| norm.max(value.0.abs()))
}

fn finite_dd(a: &[(f64, f64)]) -> bool {
    a.iter().all(|value| value.0.is_finite())
}

fn dd_product_into(out: &mut [(f64, f64)], a: &[(f64, f64)], b: &[(f64, f64)], n: usize) {
    out.fill((0.0, 0.0));
    for i in 0..n {
        for k in 0..n {
            let left = a[i * n + k];
            for j in 0..n {
                out[i * n + j] = dd_add(out[i * n + j], dd_mul(left, b[k * n + j]));
            }
        }
    }
}

fn dd_times_plain_into(out: &mut [(f64, f64)], a: &[(f64, f64)], b: &[f64], n: usize) {
    out.fill((0.0, 0.0));
    for i in 0..n {
        for k in 0..n {
            let left = a[i * n + k];
            for j in 0..n {
                out[i * n + j] = dd_add(out[i * n + j], dd_mul_plain(left, b[k * n + j]));
            }
        }
    }
}

fn row_product(out: &mut [f64], row: &[f64], matrix: &[f64], n: usize) {
    out.fill(0.0);
    for k in 0..n {
        for j in 0..n {
            out[j] += row[k] * matrix[k * n + j];
        }
    }
}

fn dd_row_times_plain(out: &mut [(f64, f64)], row: &[(f64, f64)], matrix: &[f64], n: usize) {
    out.fill((0.0, 0.0));
    for k in 0..n {
        for j in 0..n {
            out[j] = dd_add(out[j], dd_mul_plain(row[k], matrix[k * n + j]));
        }
    }
}

fn dd_row_product(out: &mut [(f64, f64)], row: &[(f64, f64)], matrix: &[(f64, f64)], n: usize) {
    out.fill((0.0, 0.0));
    for k in 0..n {
        for j in 0..n {
            out[j] = dd_add(out[j], dd_mul(row[k], matrix[k * n + j]));
        }
    }
}

fn compact_affine_integral(row: &[f64], coordinates: &[f64]) -> f64 {
    let last = coordinates.len() - 1;
    let mut result = 0.0;
    for i in 0..last {
        result += coordinates[i] * row[i] * coordinates[last];
    }
    for j in 0..coordinates.len() {
        result += coordinates[last] * row[j] * coordinates[j];
    }
    result
}

/// Prepare and evaluate the exact identity-storage (`Q = I`) linear flow and
/// linear observations `observations` (`obs_count` rows of length `n`, row-major)
/// over held inputs `held_inputs` on `[0, dt]`, writing into `out_endpoint`
/// and `out_integrals` without per-call heap allocations once `scratch` is warmed.
#[allow(clippy::too_many_arguments)]
pub fn eval_identity_affine_flow_into(
    n: usize,
    m: usize,
    generator: &[f64],
    input_map: &[f64],
    observations: &[f64],
    obs_count: usize,
    dt: f64,
    budget: DenseExponentialBudget,
    initial: &[f64],
    held_inputs: &[f64],
    scratch: &mut IdentityAffineFlowScratch,
    out_endpoint: &mut [f64],
    out_integrals: &mut [f64],
    cancelled: &mut impl FnMut() -> bool,
) -> Result<(), PreparedStepError> {
    poll(cancelled)?;
    let d = n
        .checked_add(m)
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| refuse("prepared quadratic dimension overflow"))?;
    let bytes = d
        .checked_mul(d)
        .and_then(|v| v.checked_mul(8))
        .and_then(|v| v.checked_mul(obs_count.checked_mul(2)?.checked_add(24)?))
        .ok_or_else(|| refuse("prepared quadratic byte overflow"))?;
    let work = (d as u64)
        .checked_pow(3)
        .and_then(|v| v.checked_mul(224))
        .and_then(|v| v.checked_mul(obs_count.max(1) as u64))
        .ok_or_else(|| refuse("prepared quadratic work overflow"))?;
    if d > MAX_LINEAR_EXPONENTIAL_BLOCK_DIM
        || d > budget.max_dimension
        || bytes > budget.max_dense_bytes
        || work > budget.max_multiply_terms
    {
        return Err(refuse(
            "prepared quadratic complete operator exceeds explicit dimension/byte/work budget",
        )
        .into());
    }
    if n == 0
        || obs_count == 0
        || generator.len() != n * n
        || input_map.len() != n * m
        || observations.len() != obs_count * n
        || !dt.is_finite()
        || dt <= 0.0
        || !finite(generator)
        || !finite(input_map)
        || !finite(observations)
        || initial.len() != n
        || held_inputs.len() != m
        || !finite(initial)
        || !finite(held_inputs)
        || out_endpoint.len() != n
        || out_integrals.len() != obs_count
    {
        return Err(refuse(
            "prepared quadratic requires matching exact storage/structure and finite observations/clock",
        )
        .into());
    }

    let dd_len = d * d;
    scratch.aug_generator.resize(dd_len, 0.0);
    scratch.aug_generator.fill(0.0);
    for i in 0..n {
        poll(cancelled)?;
        scratch.aug_generator[i * d..i * d + n].copy_from_slice(&generator[i * n..(i + 1) * n]);
        for p in 0..m {
            scratch.aug_generator[i * d + n + p] = input_map[i * m + p];
        }
    }

    scratch.half_rows.resize(obs_count * d, 0.0);
    scratch.half_rows.fill(0.0);
    for k in 0..obs_count {
        poll(cancelled)?;
        let obs_row = &observations[k * n..(k + 1) * n];
        let dst = &mut scratch.half_rows[k * d..k * d + n];
        for i in 0..n {
            dst[i] = 0.5 * obs_row[i];
        }
    }

    let last = d - 1;
    let mut norm = 0.0_f64;
    for i in 0..d {
        let row: f64 = (0..d)
            .map(|j| (dt * scratch.aug_generator[i * d + j]).abs())
            .sum();
        let column: f64 = (0..d)
            .map(|j| (dt * scratch.aug_generator[j * d + i]).abs())
            .sum();
        norm = norm.max(row).max(column);
    }
    if !norm.is_finite() {
        return Err(refuse("nonfinite quadratic flow operator").into());
    }
    let mut scale = 1.0_f64;
    let mut doublings = 0_u32;
    while norm * scale > 0.25 {
        if doublings == 48 {
            return Err(refuse("quadratic flow scaling exceeds 48 doublings").into());
        }
        scale *= 0.5;
        doublings += 1;
    }
    let h = dt * scale;

    scratch.a.resize(dd_len, 0.0);
    for (dst, &val) in scratch.a.iter_mut().zip(&scratch.aug_generator) {
        *dst = h * val;
    }
    scratch.orders.resize(obs_count, 0);
    scratch.orders.fill(0);
    scratch.first_transition.resize(dd_len, 0.0);
    scratch.newly_converged.clear();
    if scratch.newly_converged.capacity() < obs_count {
        scratch
            .newly_converged
            .reserve(obs_count - scratch.newly_converged.capacity());
    }

    let use_dd = doubling_rounding_bound(scale, d) > EXACT_BALANCE_RELATIVE;
    if !use_dd {
        scratch.transition.resize(dd_len, 0.0);
        scratch.transition.fill(0.0);
        for i in 0..d {
            scratch.transition[i * d + i] = 1.0;
        }
        scratch.e_term.resize(dd_len, 0.0);
        scratch.e_term.copy_from_slice(&scratch.transition);
        for val in &mut scratch.half_rows {
            *val = h * f64::midpoint(*val, *val);
        }
        scratch.terms.resize(obs_count * d, 0.0);
        scratch.terms.copy_from_slice(&scratch.half_rows);
        scratch.we_row.resize(d, 0.0);
        scratch.we_column.resize(d, 0.0);
        scratch.group_transition.resize(dd_len, 0.0);
        scratch.tmp_mat.resize(dd_len, 0.0);

        let mut completed = 0usize;
        let mut converged_all = false;
        for order in 1..=32_u32 {
            poll(cancelled)?;
            product_into(
                &mut scratch.tmp_mat,
                &scratch.e_term,
                &scratch.a,
                d,
                &mut scratch.packed,
            );
            core::mem::swap(&mut scratch.e_term, &mut scratch.tmp_mat);
            for (sum, term) in scratch.transition.iter_mut().zip(&mut scratch.e_term) {
                *term /= f64::from(order);
                *sum += *term;
            }
            if !finite(&scratch.transition) {
                return Err(refuse("quadratic flow series is unrepresentable").into());
            }
            let e_converged =
                largest_f64(&scratch.e_term) <= 0.25 * f64::EPSILON * largest_f64(&scratch.transition);
            scratch.newly_converged.clear();
            for index in 0..obs_count {
                poll(cancelled)?;
                if scratch.orders[index] != 0 {
                    continue;
                }
                let term_row = &mut scratch.terms[index * d..(index + 1) * d];
                let row = &mut scratch.half_rows[index * d..(index + 1) * d];
                row_product(&mut scratch.we_row, term_row, &scratch.a, d);
                for j in 0..d {
                    let other = if j == last { scratch.we_row[j] } else { 0.0 };
                    let value = (other + scratch.we_row[j]) / f64::from(order + 1);
                    term_row[j] = value;
                    row[j] += value;
                }
                if !finite(row) {
                    return Err(refuse("quadratic flow series is unrepresentable").into());
                }
                if e_converged && largest_f64(term_row) <= 0.25 * f64::EPSILON * largest_f64(row) {
                    scratch.orders[index] = order;
                    scratch.newly_converged.push(index);
                }
            }
            if scratch.newly_converged.is_empty() {
                continue;
            }
            scratch.group_transition.copy_from_slice(&scratch.transition);
            for _ in 0..doublings {
                poll(cancelled)?;
                for &index in &scratch.newly_converged {
                    poll(cancelled)?;
                    let row = &mut scratch.half_rows[index * d..(index + 1) * d];
                    row_product(&mut scratch.we_row, row, &scratch.group_transition, d);
                    for k in 0..last {
                        scratch.we_column[k] =
                            0.0 + row[k] * scratch.group_transition[last * d + last];
                    }
                    scratch.we_column[last] = scratch.we_row[last];
                    for i in 0..d {
                        let mut upper = 0.0;
                        let mut lower = 0.0;
                        for k in 0..d {
                            upper += scratch.group_transition[k * d + i] * scratch.we_column[k];
                            let entry = if k == last {
                                scratch.we_row[i]
                            } else if i == last {
                                scratch.we_column[k]
                            } else {
                                0.0
                            };
                            lower += scratch.group_transition[k * d + last] * entry;
                        }
                        row[i] += f64::midpoint(upper, lower);
                    }
                }
                product_into(
                    &mut scratch.tmp_mat,
                    &scratch.group_transition,
                    &scratch.group_transition,
                    d,
                    &mut scratch.packed,
                );
                core::mem::swap(&mut scratch.group_transition, &mut scratch.tmp_mat);
                if !finite(&scratch.group_transition) {
                    return Err(refuse("quadratic flow doubling is unrepresentable").into());
                }
                for &index in &scratch.newly_converged {
                    poll(cancelled)?;
                    if !finite(&scratch.half_rows[index * d..(index + 1) * d]) {
                        return Err(refuse("quadratic flow doubling is unrepresentable").into());
                    }
                }
            }
            if scratch.orders[0] == order {
                scratch
                    .first_transition
                    .copy_from_slice(&scratch.group_transition);
            }
            completed += scratch.newly_converged.len();
            if completed == obs_count {
                converged_all = true;
                break;
            }
        }
        if !converged_all {
            return Err(refuse("quadratic flow series did not converge in 32 terms").into());
        }
    } else {
        scratch.dd_transition.resize(dd_len, (0.0, 0.0));
        scratch.dd_transition.fill((0.0, 0.0));
        for i in 0..d {
            scratch.dd_transition[i * d + i] = (1.0, 0.0);
        }
        scratch.dd_e_term.resize(dd_len, (0.0, 0.0));
        scratch.dd_e_term.copy_from_slice(&scratch.dd_transition);
        scratch.dd_rows.resize(obs_count * d, (0.0, 0.0));
        for (dst, &val) in scratch.dd_rows.iter_mut().zip(&scratch.half_rows) {
            *dst = gram_two_prod(h, f64::midpoint(val, val));
        }
        scratch.dd_terms.resize(obs_count * d, (0.0, 0.0));
        scratch.dd_terms.copy_from_slice(&scratch.dd_rows);
        scratch.dd_we_row.resize(d, (0.0, 0.0));
        scratch.dd_we_column.resize(d, (0.0, 0.0));
        scratch.dd_group_transition.resize(dd_len, (0.0, 0.0));
        scratch.dd_tmp_mat.resize(dd_len, (0.0, 0.0));

        let tolerance = 0.25 * f64::EPSILON * f64::EPSILON;
        let mut completed = 0usize;
        let mut converged_all = false;
        for order in 1..=32_u32 {
            poll(cancelled)?;
            dd_times_plain_into(&mut scratch.dd_tmp_mat, &scratch.dd_e_term, &scratch.a, d);
            core::mem::swap(&mut scratch.dd_e_term, &mut scratch.dd_tmp_mat);
            for (sum, term) in scratch.dd_transition.iter_mut().zip(&mut scratch.dd_e_term) {
                *term = dd_div(*term, f64::from(order));
                *sum = dd_add(*sum, *term);
            }
            if !finite_dd(&scratch.dd_transition) {
                return Err(refuse("quadratic flow series is unrepresentable").into());
            }
            let e_converged =
                largest_dd(&scratch.dd_e_term) <= tolerance * largest_dd(&scratch.dd_transition);
            scratch.newly_converged.clear();
            for index in 0..obs_count {
                poll(cancelled)?;
                if scratch.orders[index] != 0 {
                    continue;
                }
                let term_row = &mut scratch.dd_terms[index * d..(index + 1) * d];
                let row = &mut scratch.dd_rows[index * d..(index + 1) * d];
                dd_row_times_plain(&mut scratch.dd_we_row, term_row, &scratch.a, d);
                for j in 0..d {
                    let other = if j == last {
                        scratch.dd_we_row[j]
                    } else {
                        (0.0, 0.0)
                    };
                    let value = dd_div(dd_add(other, scratch.dd_we_row[j]), f64::from(order + 1));
                    term_row[j] = value;
                    row[j] = dd_add(row[j], value);
                }
                if !finite_dd(row) {
                    return Err(refuse("quadratic flow series is unrepresentable").into());
                }
                if e_converged && largest_dd(term_row) <= tolerance * largest_dd(row) {
                    scratch.orders[index] = order;
                    scratch.newly_converged.push(index);
                }
            }
            if scratch.newly_converged.is_empty() {
                continue;
            }
            scratch
                .dd_group_transition
                .copy_from_slice(&scratch.dd_transition);
            for _ in 0..doublings {
                poll(cancelled)?;
                for &index in &scratch.newly_converged {
                    poll(cancelled)?;
                    let row = &mut scratch.dd_rows[index * d..(index + 1) * d];
                    dd_row_product(&mut scratch.dd_we_row, row, &scratch.dd_group_transition, d);
                    for k in 0..last {
                        scratch.dd_we_column[k] = dd_add(
                            (0.0, 0.0),
                            dd_mul(row[k], scratch.dd_group_transition[last * d + last]),
                        );
                    }
                    scratch.dd_we_column[last] = scratch.dd_we_row[last];
                    for i in 0..d {
                        let mut upper = (0.0, 0.0);
                        let mut lower = (0.0, 0.0);
                        for k in 0..d {
                            upper = dd_add(
                                upper,
                                dd_mul(
                                    scratch.dd_group_transition[k * d + i],
                                    scratch.dd_we_column[k],
                                ),
                            );
                            let entry = if k == last {
                                scratch.dd_we_row[i]
                            } else if i == last {
                                scratch.dd_we_column[k]
                            } else {
                                (0.0, 0.0)
                            };
                            lower = dd_add(
                                lower,
                                dd_mul(scratch.dd_group_transition[k * d + last], entry),
                            );
                        }
                        let (sh, sl) = dd_add(upper, lower);
                        row[i] = dd_add(row[i], (0.5 * sh, 0.5 * sl));
                    }
                }
                dd_product_into(
                    &mut scratch.dd_tmp_mat,
                    &scratch.dd_group_transition,
                    &scratch.dd_group_transition,
                    d,
                );
                core::mem::swap(&mut scratch.dd_group_transition, &mut scratch.dd_tmp_mat);
                if !finite_dd(&scratch.dd_group_transition) {
                    return Err(refuse("quadratic flow doubling is unrepresentable").into());
                }
                for &index in &scratch.newly_converged {
                    poll(cancelled)?;
                    if !finite_dd(&scratch.dd_rows[index * d..(index + 1) * d]) {
                        return Err(refuse("quadratic flow doubling is unrepresentable").into());
                    }
                }
            }
            if scratch.orders[0] == order {
                for (dst, src) in scratch
                    .first_transition
                    .iter_mut()
                    .zip(&scratch.dd_group_transition)
                {
                    *dst = src.0;
                }
            }
            completed += scratch.newly_converged.len();
            if completed == obs_count {
                converged_all = true;
                break;
            }
        }
        if !converged_all {
            return Err(refuse("quadratic flow series did not converge in 32 terms").into());
        }
        for (dst, src) in scratch.half_rows.iter_mut().zip(&scratch.dd_rows) {
            *dst = src.0;
        }
    }

    poll(cancelled)?;
    scratch.z_aug.resize(d, 0.0);
    scratch.z_aug[..n].copy_from_slice(initial);
    scratch.z_aug[n..n + m].copy_from_slice(held_inputs);
    scratch.z_aug[d - 1] = 1.0;
    for i in 0..n {
        out_endpoint[i] = crate::port_input_row(
            &scratch.first_transition[i * d..(i + 1) * d],
            |j| scratch.z_aug[j],
        )
        .and_then(Sum::value)
        .ok_or_else(|| refuse("prepared transition contraction is unrepresentable"))?;
    }
    for (p, out) in out_integrals.iter_mut().enumerate() {
        *out = compact_affine_integral(&scratch.half_rows[p * d..(p + 1) * d], &scratch.z_aug);
    }
    if !finite(out_endpoint) || !finite(out_integrals) {
        return Err(refuse("prepared quadratic candidate overflows").into());
    }
    Ok(())
}

/// Reusable workspace for [`eval_source_loss_into`].
#[derive(Default)]
pub struct SourceLossEvalScratch {
    source: Vec<f64>,
    generator: Vec<f64>,
    factor: Vec<f64>,
    a: Vec<f64>,
    at: Vec<f64>,
    transition: Vec<f64>,
    map: Vec<f64>,
    output: Vec<f64>,
    samples: Vec<f64>,
    stacked: Vec<f64>,
    advanced: Vec<f64>,
    root: Vec<f64>,
    qr_q: Vec<f64>,
    qr_tau: Vec<f64>,
    exp_scaled: Vec<f64>,
    exp_term: Vec<f64>,
    exp_tmp: Vec<f64>,
    packed: Vec<f64>,
    coordinates: Vec<f64>,
    dd_qr: CompensatedQrScratch,
}

fn exponential_into(
    a: &[f64],
    n: usize,
    out: &mut Vec<f64>,
    scaled: &mut Vec<f64>,
    term: &mut Vec<f64>,
    tmp: &mut Vec<f64>,
    packed: &mut Vec<f64>,
) -> Result<(), PhsError> {
    let sq = n * n;
    if n == 0 || a.len() != sq || !finite(a) {
        return Err(refuse("invalid or oversized exponential operator"));
    }
    let mut norm = 0.0_f64;
    for row in a.chunks_exact(n) {
        norm = norm.max(row.iter().map(|v| v.abs()).sum());
    }
    if !norm.is_finite() {
        return Err(refuse("nonfinite exponential operator"));
    }
    let mut scale = 1.0_f64;
    let mut squarings = 0_usize;
    while norm * scale > 0.5 {
        if squarings == 48 {
            return Err(refuse("exponential scaling exceeds 48 squarings"));
        }
        scale *= 0.5;
        squarings += 1;
    }
    scaled.resize(sq, 0.0);
    for (dst, &x) in scaled.iter_mut().zip(a) {
        *dst = x * scale;
    }
    out.resize(sq, 0.0);
    out.fill(0.0);
    for i in 0..n {
        out[i * n + i] = 1.0;
    }
    term.resize(sq, 0.0);
    term.copy_from_slice(out);
    tmp.resize(sq, 0.0);
    let mut converged = false;
    for order in 1..=32_u32 {
        product_into(tmp, term, scaled, n, packed);
        core::mem::swap(term, tmp);
        let mut largest = 0.0_f64;
        for (sum, value) in out.iter_mut().zip(term.iter_mut()) {
            *value /= f64::from(order);
            *sum += *value;
            largest = largest.max(value.abs());
        }
        if largest <= 0.25 * f64::EPSILON {
            converged = true;
            break;
        }
    }
    if !converged {
        return Err(refuse("exponential series did not converge"));
    }
    for _ in 0..squarings {
        product_into(tmp, out, out, n, packed);
        core::mem::swap(out, tmp);
    }
    if !finite(out) {
        return Err(refuse("exponential is unrepresentable"));
    }
    Ok(())
}

/// Exact in-place blocked Householder QR compression matching `positive_heat::compress`
/// (`fs_la::factor::qr` with `NB = 32`), writing `scale * R` into `out_root` (`n * n`).
fn compress_into(
    rows: &[f64],
    height: usize,
    n: usize,
    q: &mut Vec<f64>,
    tau: &mut Vec<f64>,
    out_root: &mut Vec<f64>,
) -> Result<(), PhsError> {
    let scale = rows.iter().fold(0.0_f64, |s, x| s.max(x.abs()));
    if !scale.is_finite() {
        return Err(refuse("positive heat factor is nonfinite"));
    }
    out_root.resize(n * n, 0.0);
    out_root.fill(0.0);
    if scale == 0.0 {
        return Ok(());
    }
    q.resize(height * n, 0.0);
    for (dst, &x) in q.iter_mut().zip(rows) {
        *dst = x / scale;
    }
    tau.resize(n, 0.0);
    tau.fill(0.0);
    let mut j0 = 0;
    while j0 < n {
        let nb = QR_NB.min(n - j0);
        for j in j0..j0 + nb {
            let mut norm_sq = 0.0_f64;
            for i in j..height {
                norm_sq = q[i * n + j].mul_add(q[i * n + j], norm_sq);
            }
            let alpha = q[j * n + j];
            let norm = norm_sq.sqrt();
            if norm == 0.0 {
                tau[j] = 0.0;
                continue;
            }
            let beta = if alpha >= 0.0 { -norm } else { norm };
            let v0 = alpha - beta;
            tau[j] = -v0 / beta;
            let inv_v0 = 1.0 / v0;
            for i in j + 1..height {
                q[i * n + j] *= inv_v0;
            }
            q[j * n + j] = beta;
            for c in j + 1..j0 + nb {
                let mut dot = q[j * n + c];
                for i in j + 1..height {
                    dot = q[i * n + j].mul_add(q[i * n + c], dot);
                }
                let t = tau[j] * dot;
                q[j * n + c] -= t;
                for i in j + 1..height {
                    q[i * n + c] = (-t).mul_add(q[i * n + j], q[i * n + c]);
                }
            }
        }
        for j in j0..j0 + nb {
            if tau[j] == 0.0 {
                continue;
            }
            for c in j0 + nb..n {
                let mut dot = q[j * n + c];
                for i in j + 1..height {
                    dot = q[i * n + j].mul_add(q[i * n + c], dot);
                }
                let t = tau[j] * dot;
                q[j * n + c] -= t;
                for i in j + 1..height {
                    q[i * n + c] = (-t).mul_add(q[i * n + j], q[i * n + c]);
                }
            }
        }
        j0 += nb;
    }
    for i in 0..n {
        for j in i..n {
            out_root[i * n + j] = scale * q[i * n + j];
        }
    }
    if !finite(out_root) {
        return Err(refuse("positive heat QR factor is nonfinite"));
    }
    Ok(())
}

fn compensated_dot(a: &[f64], x: &[f64], b: &[f64], u: &[f64]) -> f64 {
    let mut high = 0.0;
    let mut low = 0.0;
    for (&coefficient, &value) in a.iter().zip(x).chain(b.iter().zip(u)) {
        let (product, product_error) = two_prod(coefficient, value);
        let (next, sum_error) = two_sum(high, product);
        high = next;
        low += product_error + sum_error;
    }
    high + low
}

/// Prepare and evaluate the positive source-square integral of `||S x(t)||^2`
/// over `[0, duration]` for `x' = flow * x + input * held_inputs`, performing
/// exact Gauss/QR doubling and compensated evaluation without heap allocation
/// once `scratch` is warmed.
#[allow(clippy::too_many_arguments)]
pub fn eval_source_loss_into(
    n: usize,
    m: usize,
    flow: &[f64],
    input: &[f64],
    source_rows: &[f64],
    duration: f64,
    budget: DenseExponentialBudget,
    initial: &[f64],
    held_inputs: &[f64],
    scratch: &mut SourceLossEvalScratch,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<f64, PreparedStepError> {
    poll(cancelled)?;
    let square = n
        .checked_mul(n)
        .ok_or_else(|| refuse("source loss extent overflow"))?;
    let inputs = n
        .checked_mul(m)
        .ok_or_else(|| refuse("source loss input extent overflow"))?;
    let d = n
        .checked_mul(2)
        .ok_or_else(|| refuse("source loss doubled extent overflow"))?;
    let bytes = d
        .checked_mul(d)
        .and_then(|v| v.checked_mul(32))
        .and_then(|v| v.checked_add(square.checked_mul(3)?))
        .and_then(|v| v.checked_add(inputs))
        .and_then(|v| v.checked_add(source_rows.len()))
        .and_then(|v| v.checked_mul(8));
    let work = (d as u64)
        .checked_pow(3)
        .and_then(|v| v.checked_mul(2048))
        .and_then(|v| v.checked_add(inputs as u64));
    if n == 0
        || d > MAX_LINEAR_EXPONENTIAL_BLOCK_DIM
        || d > budget.max_dimension
        || bytes.is_none_or(|v| v > budget.max_dense_bytes)
        || work.is_none_or(|v| v > budget.max_multiply_terms)
    {
        return Err(refuse("source loss exceeds complete dimension/byte/work allowance").into());
    }
    if flow.len() != square
        || input.len() != inputs
        || source_rows.len() % n != 0
        || source_rows.len() > square
        || !finite(flow)
        || !finite(input)
        || !finite(source_rows)
        || !duration.is_finite()
        || duration <= 0.0
        || initial.len() != n
        || held_inputs.len() != m
        || !finite(initial)
        || !finite(held_inputs)
    {
        return Err(refuse(
            "source loss needs finite complete generator, ports, source rows and clock",
        )
        .into());
    }

    scratch.source.resize(square, 0.0);
    scratch.source[..source_rows.len()].copy_from_slice(source_rows);
    scratch.source[source_rows.len()..].fill(0.0);
    if scratch.source.iter().all(|&value| value == 0.0) {
        return Ok(0.0);
    }

    let mut rate = 1.0_f64;
    for i in 0..n {
        rate = rate
            .max((0..n).map(|j| flow[i * n + j].abs()).sum())
            .max((0..n).map(|j| flow[j * n + i].abs()).sum());
    }
    if !rate.is_finite() {
        return Err(refuse("positive heat coordinate rate is nonfinite").into());
    }
    let root_rate = det::sqrt(rate);
    let dd_len = d * d;
    scratch.generator.resize(dd_len, 0.0);
    scratch.generator.fill(0.0);
    scratch.factor.resize(dd_len, 0.0);
    scratch.factor.fill(0.0);
    for i in 0..n {
        scratch.factor[i * d + i] = root_rate;
        for j in 0..n {
            scratch.generator[i * d + n + j] = root_rate * scratch.source[i * n + j];
            scratch.generator[(n + i) * d + n + j] = flow[i * n + j];
        }
    }

    let mut norm = 0.0_f64;
    for i in 0..d {
        let row: f64 = (0..d)
            .map(|j| (duration * scratch.generator[i * d + j]).abs())
            .sum();
        let column: f64 = (0..d)
            .map(|j| (duration * scratch.generator[j * d + i]).abs())
            .sum();
        norm = norm.max(row).max(column);
    }
    if !norm.is_finite() {
        return Err(refuse("positive heat operator is nonfinite").into());
    }
    let mut scale = 1.0_f64;
    let mut doublings = 0_u32;
    while norm * scale > 0.25 {
        if doublings == 48 {
            return Err(refuse("positive heat scaling exceeds 48 doublings").into());
        }
        scale *= 0.5;
        doublings += 1;
    }
    let h = duration * scale;
    if qr_doubling_rounding_bound(scale, d) > EXACT_BALANCE_RELATIVE {
        compensated_integral_root_into(
            &scratch.generator,
            &scratch.factor,
            d,
            h,
            doublings,
            &mut scratch.dd_qr,
            &mut scratch.root,
            cancelled,
        )?;
    } else {
        scratch.a.resize(dd_len, 0.0);
        for (dst, &x) in scratch.a.iter_mut().zip(&scratch.generator) {
            *dst = h * x;
        }
        exponential_into(
            &scratch.a,
            d,
            &mut scratch.transition,
            &mut scratch.exp_scaled,
            &mut scratch.exp_term,
            &mut scratch.exp_tmp,
            &mut scratch.packed,
        )?;

        const NODES: [f64; 8] = [
            -0.9602898564975363,
            -0.7966664774136267,
            -0.525532409916329,
            -0.1834346424956498,
            0.1834346424956498,
            0.525532409916329,
            0.7966664774136267,
            0.9602898564975363,
        ];
        const WEIGHTS: [f64; 8] = [
            0.1012285362903763,
            0.2223810344533745,
            0.3137066458778873,
            0.362683783378362,
            0.362683783378362,
            0.3137066458778873,
            0.2223810344533745,
            0.1012285362903763,
        ];

        scratch.samples.resize(8 * dd_len, 0.0);
        scratch.at.resize(dd_len, 0.0);
        scratch.output.resize(dd_len, 0.0);
        for k in 0..8 {
            poll(cancelled)?;
            let node = 0.5 * (1.0 + NODES[k]);
            for (dst, &x) in scratch.at.iter_mut().zip(&scratch.a) {
                *dst = node * x;
            }
            exponential_into(
                &scratch.at,
                d,
                &mut scratch.map,
                &mut scratch.exp_scaled,
                &mut scratch.exp_term,
                &mut scratch.exp_tmp,
                &mut scratch.packed,
            )?;
            product_into(
                &mut scratch.output,
                &scratch.factor,
                &scratch.map,
                d,
                &mut scratch.packed,
            );
            let weight = det::sqrt(h) * det::sqrt(0.5 * WEIGHTS[k]);
            for (target, &value) in scratch.samples[k * dd_len..(k + 1) * dd_len]
                .iter_mut()
                .zip(&scratch.output)
            {
                *target = weight * value;
            }
        }
        compress_into(
            &scratch.samples,
            8 * d,
            d,
            &mut scratch.qr_q,
            &mut scratch.qr_tau,
            &mut scratch.root,
        )?;

        scratch.advanced.resize(dd_len, 0.0);
        scratch.stacked.resize(2 * dd_len, 0.0);
        for _ in 0..doublings {
            poll(cancelled)?;
            product_into(
                &mut scratch.advanced,
                &scratch.root,
                &scratch.transition,
                d,
                &mut scratch.packed,
            );
            scratch.stacked[..dd_len].copy_from_slice(&scratch.root);
            scratch.stacked[dd_len..2 * dd_len].copy_from_slice(&scratch.advanced);
            compress_into(
                &scratch.stacked,
                2 * d,
                d,
                &mut scratch.qr_q,
                &mut scratch.qr_tau,
                &mut scratch.root,
            )?;
            product_into(
                &mut scratch.output,
                &scratch.transition,
                &scratch.transition,
                d,
                &mut scratch.packed,
            );
            core::mem::swap(&mut scratch.transition, &mut scratch.output);
            if !finite(&scratch.transition) {
                return Err(refuse("positive heat transition overflows").into());
            }
        }
    }
    poll(cancelled)?;

    scratch.coordinates.resize(d, 0.0);
    for i in 0..n {
        poll(cancelled)?;
        scratch.coordinates[i] =
            compensated_dot(&scratch.source[i * n..(i + 1) * n], initial, &[], &[]) / root_rate;
        scratch.coordinates[n + i] = compensated_dot(
            &flow[i * n..(i + 1) * n],
            initial,
            &input[i * m..(i + 1) * m],
            held_inputs,
        ) / rate;
    }
    if !finite(&scratch.coordinates) {
        return Err(refuse("source loss initial output or derivative is unrepresentable").into());
    }
    let mut loss = 0.0_f64;
    for row in scratch.root.chunks_exact(d) {
        poll(cancelled)?;
        let output = row
            .iter()
            .zip(&scratch.coordinates)
            .map(|(a, x)| a * x)
            .sum::<f64>();
        loss += output * output;
    }
    if !loss.is_finite() {
        return Err(PhsError::Dimension {
            what: "source loss integral is unrepresentable",
        }
        .into());
    }
    Ok(loss)
}
