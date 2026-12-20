//! Stable low-frequency evaluation of the SAME point-area resistance Gram.
//!
//! sinc(k|x-y|) = average_S2 exp(-ik d.x) exp(+ik d.y); see DLMF
//! https://dlmf.nist.gov/10.54.E2 at n=0. Projecting nearly equal sinc
//! entries loses quadrupole and higher radiation before the modal projection.
//! Instead sum each signed Cartesian moment first and integrate products of
//! the resulting outgoing amplitudes with positive angular weights.
use super::*;
use fs_math::dd::Dd;
use fs_math::eft::two_sum;

const DEGREE: usize = 16;
const ORDERS: usize = DEGREE + 1;
const MOMENTS: usize = (DEGREE + 1) * (DEGREE + 2) / 2;
const DIRECTIONS: usize = (DEGREE / 2 + 1) * (DEGREE + 1);

fn add(sum: &mut f64, correction: &mut f64, term: f64) {
    let (next, error) = two_sum(*sum, term);
    *sum = next;
    *correction += error;
}

fn moments(surface: &PreparedSurface) -> Result<Vec<Dd>, HelmholtzError> {
    let n = surface.modes;
    let mut sum = reserved(MOMENTS * n, "Rayleigh signed source moments")?;
    sum.resize(MOMENTS * n, Dd::ZERO);
    let mut lo = surface.positions[0];
    let mut hi = lo;
    for point in &surface.positions {
        for axis in 0..2 {
            lo[axis] = lo[axis].min(point[axis]);
            hi[axis] = hi[axis].max(point[axis]);
        }
    }
    // Translate before taking powers: global coordinates must not set the
    // expansion scale. Every normalized point lies within the source diameter.
    let origin = [lo[0].midpoint(hi[0]), lo[1].midpoint(hi[1])];
    for (cell, point) in surface.positions.iter().enumerate() {
        let diameter = Dd::from_f64(surface.maximum_distance_m);
        let x = (Dd::from_f64(point[0]) - Dd::from_f64(origin[0])) / diameter;
        let y = (Dd::from_f64(point[1]) - Dd::from_f64(origin[1])) / diameter;
        let mut xp = [Dd::ONE; DEGREE + 1];
        let mut yp = xp;
        for order in 1..=DEGREE {
            xp[order] = xp[order - 1] * x;
            yp[order] = yp[order - 1] * y;
        }
        for order in 0..=DEGREE {
            for q in 0..=order {
                let offset = (order * (order + 1) / 2 + q) * n;
                let monomial = xp[order - q] * yp[q];
                for mode in 0..n {
                    sum[offset + mode] =
                        sum[offset + mode] + monomial * surface.weighted_shape[cell * n + mode];
                }
            }
        }
    }
    for value in &sum {
        if !value.hi.is_finite() || !value.lo.is_finite() {
            return Err(invalid(
                "Rayleigh source moment exceeds finite numerical range",
            ));
        }
    }
    Ok(sum)
}

struct Direction {
    x: f64,
    y: f64,
    weight: f64,
}

fn directions() -> &'static [Direction] {
    static RULE: OnceLock<Vec<Direction>> = OnceLock::new();
    RULE.get_or_init(|| {
        let (nodes, weights) = super::super::gauss_legendre(DEGREE + 1);
        let mut rule = Vec::with_capacity(DIRECTIONS);
        // Degree-16 amplitudes have degree-32 products. A 17-point polar
        // Gauss rule and 34 periodic azimuth points integrate these products
        // exactly. The planar source is even in polar cosine; Re(Fm conj Fn)
        // is also pi-periodic in azimuth. Retain one of each equal pair.
        for i in 0..=DEGREE / 2 {
            let transverse = det::sqrt(1.0 - nodes[i] * nodes[i]);
            let polar_weight = if i == DEGREE / 2 {
                0.5 * weights[i]
            } else {
                weights[i]
            };
            for j in 0..=DEGREE {
                let angle = PI * j as f64 / (DEGREE + 1) as f64;
                rule.push(Direction {
                    x: transverse * det::cos(angle),
                    y: transverse * det::sin(angle),
                    weight: polar_weight / (DEGREE + 1) as f64,
                });
            }
        }
        rule
    })
}

fn coefficients(surface: &PreparedSurface) -> Result<Vec<Dd>, HelmholtzError> {
    let moments = moments(surface)?;
    let n = surface.modes;
    let mut coefficients = reserved(
        DIRECTIONS * ORDERS * n,
        "Rayleigh directional Taylor coefficients",
    )?;
    coefficients.resize(DIRECTIONS * ORDERS * n, Dd::ZERO);
    for (index, direction) in directions().iter().enumerate() {
        let mut xp = [Dd::ONE; ORDERS];
        let mut yp = xp;
        for order in 1..ORDERS {
            xp[order] = xp[order - 1] * Dd::from_f64(direction.x) / Dd::from_f64(order as f64);
            yp[order] = yp[order - 1] * Dd::from_f64(direction.y) / Dd::from_f64(order as f64);
        }
        for order in 0..ORDERS {
            let sign = if matches!(order % 4, 0 | 3) {
                1.0
            } else {
                -1.0
            };
            let output = (index * ORDERS + order) * n;
            for q in 0..=order {
                let coefficient = Dd::from_f64(sign) * xp[order - q] * yp[q];
                let input = (order * (order + 1) / 2 + q) * n;
                for mode in 0..n {
                    coefficients[output + mode] =
                        coefficients[output + mode] + coefficient * moments[input + mode];
                }
            }
            for mode in 0..n {
                let value = &mut coefficients[output + mode];
                if !value.hi.is_finite() || !value.lo.is_finite() {
                    return Err(invalid(
                        "Rayleigh directional coefficient exceeds finite numerical range",
                    ));
                }
            }
        }
    }
    Ok(coefficients)
}

pub(super) fn matrix(
    surface: &PreparedSurface,
    k: f64,
    scale: f64,
) -> Result<Vec<f64>, HelmholtzError> {
    let cells = surface.count as u128;
    let fields = surface.modes as u128;
    // Conservatively include both geometry projections on every admission,
    // even when the cache exists. Ordinary reactance work also remains;
    // no field is dropped to fit. At the field cap the coefficient cache
    // occupies 153 * 17 * 128 double-doubles, about 5.08 MiB. Keeping the
    // low components makes cached modal superposition equivalent to combining
    // the original signed cell velocities before spatial projection.
    admit_modal_work(
        cells * fields * (cells + fields)
            + MOMENTS as u128 * cells * fields
            + DIRECTIONS as u128 * fields * (MOMENTS as u128 + ORDERS as u128 + fields),
    )?;
    let coefficients = surface
        .resistance_coefficients
        .get_or_init(|| coefficients(surface))
        .as_ref()
        .map_err(Clone::clone)?;
    let n = surface.modes;
    let mut sum = reserved(n * n, "Rayleigh angular resistance Gram")?;
    sum.resize(n * n, 0.0);
    let mut correction = reserved(n * n, "Rayleigh angular Gram corrections")?;
    correction.resize(n * n, 0.0);
    let kd = k * surface.maximum_distance_m;
    let mut powers = [1.0; ORDERS];
    for order in 1..ORDERS {
        powers[order] = powers[order - 1] * kd;
    }
    // Geometry, direction cosines and factorials are already contracted.
    // Each frequency needs 17 terms per direction/field rather than 153.
    for (index, direction) in directions().iter().enumerate() {
        let (mut re, mut im, mut cr, mut ci) = (
            [0.0; MAX_MODAL_RAYLEIGH_FIELDS],
            [0.0; MAX_MODAL_RAYLEIGH_FIELDS],
            [0.0; MAX_MODAL_RAYLEIGH_FIELDS],
            [0.0; MAX_MODAL_RAYLEIGH_FIELDS],
        );
        for (order, power) in powers.iter().enumerate() {
            let offset = (index * ORDERS + order) * n;
            for mode in 0..n {
                let term = power * coefficients[offset + mode].to_f64();
                if order % 2 == 0 {
                    add(&mut re[mode], &mut cr[mode], term);
                } else {
                    add(&mut im[mode], &mut ci[mode], term);
                }
            }
        }
        for mode in 0..n {
            re[mode] += cr[mode];
            im[mode] += ci[mode];
        }
        for row in 0..n {
            for column in row..n {
                let index = row * n + column;
                let value = (re[row] * re[column] + im[row] * im[column]) * direction.weight;
                add(&mut sum[index], &mut correction[index], value);
            }
        }
    }
    for row in 0..n {
        for column in row..n {
            let index = row * n + column;
            let value = scale * (sum[index] + correction[index]);
            if !value.is_finite() {
                return Err(invalid(
                    "Rayleigh angular resistance exceeds finite numerical range",
                ));
            }
            sum[index] = value;
            sum[column * n + row] = value;
        }
    }
    Ok(sum)
}

fn poll(cancelled: &mut impl FnMut() -> bool) -> Result<(), HelmholtzError> {
    if cancelled() {
        Err(HelmholtzError::Cancelled)
    } else {
        Ok(())
    }
}

fn squared_pair(even: [Dd; 2], odd: [Dd; 2]) -> Dd {
    // For arbitrary COMPLEX modal velocities, |F(d)|^2 alone is not
    // pi-periodic. Average the two opposite azimuths analytically:
    // (|E+iO|^2 + |E-iO|^2)/2 = |E|^2 + |O|^2.
    even[0] * even[0] + even[1] * even[1] + odd[0] * odd[0] + odd[1] * odd[1]
}

fn compact_power(
    surface: &PreparedSurface,
    kd: f64,
    velocity: &[C64],
    cancelled: &mut impl FnMut() -> bool,
) -> Result<Dd, HelmholtzError> {
    let cells = surface.count as u128;
    let fields = surface.modes as u128;
    admit_modal_work(
        MOMENTS as u128 * cells * fields + DIRECTIONS as u128 * fields * (MOMENTS + ORDERS) as u128,
    )?;
    let coefficients = surface
        .resistance_coefficients
        .get_or_init(|| coefficients(surface))
        .as_ref()
        .map_err(Clone::clone)?;
    let mut powers = [Dd::ONE; ORDERS];
    for degree in 1..ORDERS {
        powers[degree] = powers[degree - 1] * Dd::from_f64(kd);
    }
    let mut result = Dd::ZERO;
    for (index, direction) in directions().iter().enumerate() {
        poll(cancelled)?;
        let (mut even, mut odd) = ([Dd::ZERO; 2], [Dd::ZERO; 2]);
        for (degree, &power) in powers.iter().enumerate() {
            let offset = (index * ORDERS + degree) * surface.modes;
            let mut amplitude = [Dd::ZERO; 2];
            for (mode, v) in velocity.iter().enumerate() {
                let coefficient = coefficients[offset + mode];
                amplitude[0] = amplitude[0] + coefficient * Dd::from_f64(v.re);
                amplitude[1] = amplitude[1] + coefficient * Dd::from_f64(v.im);
            }
            let parity = if degree % 2 == 0 { &mut even } else { &mut odd };
            for axis in 0..2 {
                parity[axis] = parity[axis] + amplitude[axis] * power;
            }
        }
        result = result + squared_pair(even, odd) * Dd::from_f64(direction.weight);
    }
    Ok(result)
}

// An n-point polar / 2n-point azimuth rule integrates the squared
// degree-(n-1) plane-wave polynomial exactly. For real phase |t|<=kd,
// |exp(it)-P_(n-1)(it)| <= kd^n/n!, from the integral Taylor remainder.
fn angular_order(kd: f64) -> Result<(usize, f64), HelmholtzError> {
    if kd > MAX_RAYLEIGH_POWER_POLAR_ORDER as f64 {
        return Err(invalid(
            "Rayleigh outgoing power requires a higher angular order",
        ));
    }
    let mut remainder = 1.0;
    for order in 1..=MAX_RAYLEIGH_POWER_POLAR_ORDER {
        remainder *= kd / order as f64;
        if order >= ORDERS && remainder <= 1.0e-18 {
            return Ok((order, remainder));
        }
    }
    Err(invalid(
        "Rayleigh outgoing power requires a higher angular order",
    ))
}

fn resolved_power(
    surface: &PreparedSurface,
    k: f64,
    velocity: &[C64],
    order: usize,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<Dd, HelmholtzError> {
    let directions = order.div_ceil(2) * order;
    admit_modal_work(surface.count as u128 * (surface.modes as u128 + 8 * directions as u128))?;
    let mut flow = reserved(surface.count, "coherent Rayleigh cell volume velocities")?;
    let mut lo = surface.positions[0];
    let mut hi = lo;
    for (cell, point) in surface.positions.iter().enumerate() {
        if cell % 64 == 0 {
            poll(cancelled)?;
        }
        let mut value = [Dd::ZERO; 2];
        for (mode, v) in velocity.iter().enumerate() {
            let weight = surface.weighted_shape[cell * surface.modes + mode];
            value[0] = value[0] + weight * Dd::from_f64(v.re);
            value[1] = value[1] + weight * Dd::from_f64(v.im);
        }
        flow.push(value);
        for axis in 0..2 {
            lo[axis] = lo[axis].min(point[axis]);
            hi[axis] = hi[axis].max(point[axis]);
        }
    }
    let origin = [lo[0].midpoint(hi[0]), lo[1].midpoint(hi[1])];
    let (nodes, weights) = super::super::gauss_legendre(order);
    let mut result = Dd::ZERO;
    for polar in 0..order.div_ceil(2) {
        let transverse = det::sqrt(1.0 - nodes[polar] * nodes[polar]);
        let weight = if order % 2 == 1 && polar == order / 2 {
            0.5 * weights[polar]
        } else {
            weights[polar]
        } / order as f64;
        for azimuth in 0..order {
            poll(cancelled)?;
            let angle = PI * azimuth as f64 / order as f64;
            let direction = [transverse * det::cos(angle), transverse * det::sin(angle)];
            let (mut even, mut odd) = ([Dd::ZERO; 2], [Dd::ZERO; 2]);
            for (point, value) in surface.positions.iter().zip(&flow) {
                let phase = -k
                    * (direction[0] * (point[0] - origin[0])
                        + direction[1] * (point[1] - origin[1]));
                let (sine, cosine) = det::sin_cos(phase);
                for axis in 0..2 {
                    even[axis] = even[axis] + value[axis] * Dd::from_f64(cosine);
                    odd[axis] = odd[axis] + value[axis] * Dd::from_f64(sine);
                }
            }
            result = result + squared_pair(even, odd) * Dd::from_f64(weight);
        }
    }
    Ok(result)
}

pub(super) fn coherent_power(
    surface: &PreparedSurface,
    omega: f64,
    medium: Medium,
    velocity: &[C64],
    cancelled: &mut impl FnMut() -> bool,
) -> Result<CoherentRadiatedPower, HelmholtzError> {
    poll(cancelled)?;
    let ppw = surface.equivalent_disc_ppw(omega, medium)?;
    if ppw < MIN_PANELS_PER_WAVELENGTH {
        return Err(HelmholtzError::TooCoarse {
            panels_per_wavelength: ppw,
        });
    }
    if velocity.len() != surface.modes
        || velocity
            .iter()
            .any(|v| !v.re.is_finite() || !v.im.is_finite())
    {
        return Err(invalid(
            "Rayleigh outgoing power requires every finite modal velocity",
        ));
    }
    let k = omega / medium.sound_speed;
    let scale = (0.5 * medium.density * omega / (2.0 * PI)) * k;
    let kd = k * surface.maximum_distance_m;
    if !scale.is_finite() || scale <= 0.0 || !kd.is_finite() {
        return Err(invalid(
            "Rayleigh outgoing power scale exceeds finite numerical range",
        ));
    }
    let mut magnitudes = [0.0; MAX_MODAL_RAYLEIGH_FIELDS];
    for (mode, v) in velocity.iter().enumerate() {
        magnitudes[mode] = det::hypot(v.re, v.im);
    }
    let mut absolute_amplitude = Dd::ZERO;
    for cell in 0..surface.count {
        if cell % 64 == 0 {
            poll(cancelled)?;
        }
        for (mode, &magnitude) in magnitudes[..surface.modes].iter().enumerate() {
            absolute_amplitude = absolute_amplitude
                + surface.weighted_shape[cell * surface.modes + mode].abs()
                    * Dd::from_f64(magnitude);
        }
    }
    if !absolute_amplitude.to_f64().is_finite() {
        return Err(invalid(
            "Rayleigh source amplitude exceeds finite numerical range",
        ));
    }
    let (value, remainder, directions, quadrature_factor) = if surface.count == 1 {
        let mut value = [Dd::ZERO; 2];
        for (mode, v) in velocity.iter().enumerate() {
            let weight = surface.weighted_shape[mode];
            value[0] = value[0] + weight * Dd::from_f64(v.re);
            value[1] = value[1] + weight * Dd::from_f64(v.im);
        }
        (squared_pair(value, [Dd::ZERO; 2]), 0.0, 1, 1.0)
    } else if kd <= 0.5 {
        let mut remainder = 1.0;
        for order in 1..=ORDERS {
            remainder *= kd / order as f64;
        }
        (
            compact_power(surface, kd, velocity, cancelled)?,
            remainder,
            DIRECTIONS,
            1.0,
        )
    } else {
        let (order, remainder) = angular_order(kd)?;
        (
            resolved_power(surface, k, velocity, order, cancelled)?,
            remainder,
            order.div_ceil(2) * order,
            2.0,
        )
    };
    let power_w = (value * Dd::from_f64(scale)).to_f64();
    // Compact evaluation integrates the polynomial itself. Exact-exponential
    // quadrature has two remainder terms: the integral and the sampled rule.
    let angular_truncation_bound_w = (absolute_amplitude
        * absolute_amplitude
        * Dd::from_f64(remainder * (2.0 + remainder) * quadrature_factor)
        * Dd::from_f64(scale))
    .to_f64();
    if !power_w.is_finite() || power_w < 0.0 || !angular_truncation_bound_w.is_finite() {
        return Err(invalid(
            "Rayleigh outgoing power exceeds finite numerical range",
        ));
    }
    poll(cancelled)?;
    Ok(CoherentRadiatedPower {
        power_w,
        angular_truncation_bound_w,
        angular_directions: directions,
    })
}

fn diagonal_orders(kd: f64) -> Result<(usize, usize, f64), HelmholtzError> {
    let half_kd = 0.5 * kd;
    let ln_half_kd = det::ln(half_kd);
    let target = det::ln(1.0e-16);

    // Polar Gauss-Legendre order n_polar integrates J_0(r sqrt(1 - mu^2))
    // terms p < n_polar exactly; tail is bounded by sum_{p >= n_polar} (kd/2)^{2p}/(p!)^2.
    let mut ln_fac = 0.0;
    let mut polar = None;
    for p in 1..=MAX_DIAGONAL_RADIATION_ORDER {
        ln_fac += det::ln(p as f64);
        if p >= ORDERS && (p as f64) > half_kd {
            let log_term = 2.0 * (p as f64 * ln_half_kd - ln_fac);
            if log_term <= target {
                let ratio = (half_kd / (p as f64 + 1.0)).powi(2);
                let bound = det::exp(log_term) / (1.0 - ratio);
                polar = Some((p, bound));
                break;
            }
        }
    }
    let Some((n_polar, polar_bound)) = polar else {
        return Err(invalid(
            "Rayleigh diagonal radiation requires a higher polar order",
        ));
    };

    // Azimuthal periodic trapezoidal rule with n_az points on [0, pi)
    // (equivalent to 2*n_az on [0, 2*pi) by Hermitian symmetry of real sources):
    // aliasing error is bounded by 2 * sum_{q >= 1} |J_{2 q n_az}(kd)|
    // <= 2 * sum_{q >= 1} (kd/2)^{2 q n_az} / (2 q n_az)!.
    let mut ln_fac2 = 0.0;
    let mut azimuth = None;
    let ln_two = det::ln(2.0);
    for m in 1..=MAX_DIAGONAL_RADIATION_ORDER {
        ln_fac2 += det::ln((2 * m - 1) as f64) + det::ln((2 * m) as f64);
        if m >= ORDERS && (2 * m) as f64 > half_kd {
            let log_term = ln_two + (2 * m) as f64 * ln_half_kd - ln_fac2;
            if log_term <= target {
                let ratio = (half_kd / ((2 * m) as f64 + 1.0)).powi(2);
                let bound = det::exp(log_term) / (1.0 - ratio);
                azimuth = Some((m, bound));
                break;
            }
        }
    }
    let Some((n_az, az_bound)) = azimuth else {
        return Err(invalid(
            "Rayleigh diagonal radiation requires a higher azimuthal order",
        ));
    };

    Ok((n_polar, n_az, polar_bound + az_bound))
}

fn compact_diagonal_integral(
    positions_m: &[[f64; 2]],
    areas_m2: &[f64],
    mode_shape: &[f64],
    origin: [f64; 2],
    d_bound: f64,
    kd: f64,
) -> Result<Dd, HelmholtzError> {
    let mut sum = [Dd::ZERO; MOMENTS];
    let diameter = Dd::from_f64(d_bound);
    let ox = Dd::from_f64(origin[0]);
    let oy = Dd::from_f64(origin[1]);
    for ((point, &area), &shape) in positions_m.iter().zip(areas_m2).zip(mode_shape) {
        let w = Dd::from_f64(area) * Dd::from_f64(shape);
        let x = (Dd::from_f64(point[0]) - ox) / diameter;
        let y = (Dd::from_f64(point[1]) - oy) / diameter;
        let mut xp = [Dd::ONE; DEGREE + 1];
        let mut yp = [Dd::ONE; DEGREE + 1];
        for order in 1..=DEGREE {
            xp[order] = xp[order - 1] * x;
            yp[order] = yp[order - 1] * y;
        }
        for order in 0..=DEGREE {
            let base = order * (order + 1) / 2;
            for q in 0..=order {
                sum[base + q] = sum[base + q] + xp[order - q] * yp[q] * w;
            }
        }
    }
    for value in &sum {
        if !value.hi.is_finite() || !value.lo.is_finite() {
            return Err(invalid(
                "Rayleigh diagonal source moment exceeds finite numerical range",
            ));
        }
    }
    let mut powers = [Dd::ONE; ORDERS];
    for order in 1..ORDERS {
        powers[order] = powers[order - 1] * Dd::from_f64(kd);
    }
    let mut result = Dd::ZERO;
    for direction in directions() {
        let mut xp = [Dd::ONE; ORDERS];
        let mut yp = [Dd::ONE; ORDERS];
        for order in 1..ORDERS {
            xp[order] = xp[order - 1] * Dd::from_f64(direction.x) / Dd::from_f64(order as f64);
            yp[order] = yp[order - 1] * Dd::from_f64(direction.y) / Dd::from_f64(order as f64);
        }
        let (mut even, mut odd) = (Dd::ZERO, Dd::ZERO);
        for order in 0..ORDERS {
            let sign = if matches!(order % 4, 0 | 3) { 1.0 } else { -1.0 };
            let base = order * (order + 1) / 2;
            let mut coeff = Dd::ZERO;
            for q in 0..=order {
                coeff = coeff + Dd::from_f64(sign) * xp[order - q] * yp[q] * sum[base + q];
            }
            let term = coeff * powers[order];
            if order % 2 == 0 {
                even = even + term;
            } else {
                odd = odd + term;
            }
        }
        result = result + (even * even + odd * odd) * Dd::from_f64(direction.weight);
    }
    Ok(result)
}

pub(super) fn diagonal_resistance(
    positions_m: &[[f64; 2]],
    areas_m2: &[f64],
    mode_shape: &[f64],
    omega: f64,
    medium: Medium,
    sides: u8,
) -> Result<DiagonalRadiationResistance, HelmholtzError> {
    if !matches!(sides, 1 | 2) {
        return Err(invalid(
            "Rayleigh diagonal radiation requires 1 or 2 radiating half-spaces",
        ));
    }
    if !omega.is_finite()
        || omega <= 0.0
        || !medium.density.is_finite()
        || medium.density <= 0.0
        || !medium.sound_speed.is_finite()
        || medium.sound_speed <= 0.0
    {
        return Err(invalid(
            "Rayleigh frequency, density and sound speed must be positive and finite",
        ));
    }
    let count = positions_m.len();
    if count == 0 || count > MAX_DIAGONAL_RADIATION_CELLS {
        return Err(invalid("Rayleigh diagonal cell count outside 1..=65536"));
    }
    if areas_m2.len() != count || mode_shape.len() != count {
        return Err(invalid(
            "Rayleigh cells need matching position, area and mode-shape slices",
        ));
    }
    let k = omega / medium.sound_speed;
    if !k.is_finite() || k <= 0.0 {
        return Err(invalid("Rayleigh wavenumber exceeds finite numerical range"));
    }
    let mut lo = positions_m[0];
    let mut hi = lo;
    let mut max_radius_m = 0.0_f64;
    let mut abs_amplitude = 0.0_f64;
    let mut abs_corr = 0.0_f64;
    for ((point, &area), &shape) in positions_m.iter().zip(areas_m2).zip(mode_shape) {
        if point.iter().any(|v| !v.is_finite())
            || !area.is_finite()
            || area <= 0.0
            || !shape.is_finite()
        {
            return Err(invalid(
                "Rayleigh cells need finite coordinates, positive areas and finite mode shapes",
            ));
        }
        let radius = det::sqrt(area / PI);
        if !radius.is_finite() || radius <= 0.0 {
            return Err(invalid("Rayleigh cell radius exceeds finite numerical range"));
        }
        max_radius_m = max_radius_m.max(radius);
        for axis in 0..2 {
            lo[axis] = lo[axis].min(point[axis]);
            hi[axis] = hi[axis].max(point[axis]);
        }
        let w = (area * shape).abs();
        if !w.is_finite() {
            return Err(invalid("Rayleigh weighted shape exceeds finite numerical range"));
        }
        add(&mut abs_amplitude, &mut abs_corr, w);
    }
    abs_amplitude += abs_corr;
    let diameter_in_wavelengths = k * max_radius_m / PI;
    let ppw = 1.0 / diameter_in_wavelengths;
    if !ppw.is_finite() || ppw <= 0.0 {
        return Err(invalid("Rayleigh wavelength exceeds finite numerical range"));
    }
    if ppw < MIN_PANELS_PER_WAVELENGTH {
        return Err(HelmholtzError::TooCoarse {
            panels_per_wavelength: ppw,
        });
    }
    let origin = [lo[0].midpoint(hi[0]), lo[1].midpoint(hi[1])];
    let mut max_origin_dist = 0.0_f64;
    for point in positions_m {
        let d = det::hypot(point[0] - origin[0], point[1] - origin[1]);
        if !d.is_finite() {
            return Err(invalid("Rayleigh cell distance exceeds finite numerical range"));
        }
        max_origin_dist = max_origin_dist.max(d);
    }
    let d_bound = 2.0 * max_origin_dist;
    let kd = k * d_bound;
    let scale = f64::from(sides) * (medium.density * omega / (2.0 * PI)) * k;
    if !scale.is_finite() || scale <= 0.0 || !kd.is_finite() {
        return Err(invalid(
            "Rayleigh diagonal resistance scale exceeds finite numerical range",
        ));
    }

    let (integral, err_factor, n_dirs) = if count == 1 || d_bound == 0.0 {
        let mut total = Dd::ZERO;
        for (&area, &shape) in areas_m2.iter().zip(mode_shape) {
            total = total + Dd::from_f64(area) * Dd::from_f64(shape);
        }
        ((total * total).to_f64(), 0.0, 1)
    } else if kd <= 0.5 {
        let mut remainder = 1.0;
        for order in 1..=ORDERS {
            remainder *= kd / order as f64;
        }
        let val = compact_diagonal_integral(positions_m, areas_m2, mode_shape, origin, d_bound, kd)?;
        (val.to_f64(), remainder * (2.0 + remainder), DIRECTIONS)
    } else {
        let (n_polar, n_az, bound_factor) = diagonal_orders(kd)?;
        let polar_half = n_polar.div_ceil(2);
        let n_dirs = polar_half * n_az;
        admit_modal_work((count as u128) * (n_dirs as u128))?;
        let (nodes, weights) = super::super::gauss_legendre(n_polar);
        let mut dx = Vec::with_capacity(count);
        let mut dy = Vec::with_capacity(count);
        let mut w = Vec::with_capacity(count);
        for ((point, &area), &shape) in positions_m.iter().zip(areas_m2).zip(mode_shape) {
            let weight = area * shape;
            if weight != 0.0 {
                dx.push(point[0] - origin[0]);
                dy.push(point[1] - origin[1]);
                w.push(weight);
            }
        }
        let mut cos_az = Vec::with_capacity(n_az);
        let mut sin_az = Vec::with_capacity(n_az);
        for az in 0..n_az {
            let angle = PI * az as f64 / n_az as f64;
            cos_az.push(det::cos(angle));
            sin_az.push(det::sin(angle));
        }
        let mut total = 0.0_f64;
        let mut total_corr = 0.0_f64;
        for polar in 0..polar_half {
            let transverse = det::sqrt(1.0 - nodes[polar] * nodes[polar]);
            let weight = if n_polar % 2 == 1 && polar == n_polar / 2 {
                0.5 * weights[polar]
            } else {
                weights[polar]
            } / n_az as f64;
            let kt = -k * transverse;
            for az in 0..n_az {
                let kx = kt * cos_az[az];
                let ky = kt * sin_az[az];
                let (mut re, mut cr, mut im, mut ci) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
                for ((&x, &y), &wi) in dx.iter().zip(&dy).zip(&w) {
                    let (s, c) = det::sin_cos(kx * x + ky * y);
                    add(&mut re, &mut cr, wi * c);
                    add(&mut im, &mut ci, wi * s);
                }
                re += cr;
                im += ci;
                add(&mut total, &mut total_corr, (re * re + im * im) * weight);
            }
        }
        (total + total_corr, bound_factor, n_dirs)
    };

    let resistance_per_s = scale * integral;
    let loss_factor = resistance_per_s / omega;
    let angular_truncation_bound_per_s = scale * abs_amplitude * abs_amplitude * err_factor;
    if !resistance_per_s.is_finite()
        || resistance_per_s < 0.0
        || !loss_factor.is_finite()
        || !angular_truncation_bound_per_s.is_finite()
    {
        return Err(invalid(
            "Rayleigh diagonal resistance exceeds finite numerical range",
        ));
    }
    Ok(DiagonalRadiationResistance {
        resistance_per_s,
        loss_factor,
        angular_truncation_bound_per_s,
        minimum_equivalent_disc_ppw: ppw,
        angular_directions: n_dirs,
        acoustic_size_kd: kd,
    })
}
