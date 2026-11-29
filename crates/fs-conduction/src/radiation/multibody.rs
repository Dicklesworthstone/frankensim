//! Mesh-independent multi-body gray and spectral diffuse radiosity exchange.
//!
//! [`super::GrayDiffuseEnclosure`] binds surfaces to a single [`crate::ConductionMesh`]
//! and therefore refuses multi-body assemblies (e.g., an oven cavity radiating to
//! cookware, heating elements, and separate food bodies). This module exposes the
//! exact same shifted-coordinate radiosity equations, cancellation-free emission
//! differences, and pivoted LU solver directly over an admitted [`ViewFactorMatrix`],
//! supporting:
//!
//! - Dynamic per-surface emissivities in `(0, 1]` (e.g., browning, seasoning,
//!   or finish transitions across steps).
//! - Both gray-diffuse and 1..=64 contiguous [`BlackbodyBand`] spectral enclosures
//!   (such as 2-band near-IR `< 3 um` / far-IR `>= 3 um` radiative exchange).
//! - Exact $N \times N$ heat-vs-temperature Jacobians $\partial Q_i / \partial T_j$
//!   reusing the single band factorization (suitable for `Component::port_tangent`).
//! - Reference-shifted radiative entropy generation $\dot{S}_{\text{gen}} = -\sum_i Q_i / T_i$.

use fs_blake3::ContentHash;
use fs_exec::Cx;

use super::prepared::DenseRadiosityFactorization;
use super::spectral::{BlackbodyBand, MAX_SURFACE_SPECTRAL_BANDS};
use super::{
    RadiosityReport, STEFAN_BOLTZMANN_W_M2_K4, ViewFactorMatrix, balance, radiation_error,
    require_temperature, solve_radiosity_system,
};
use crate::ConductionError;

/// Result of a mesh-independent multi-body gray-diffuse radiosity solve.
#[derive(Debug, Clone, PartialEq)]
pub struct MultiBodyRadiositySolution {
    /// Complete radiosity, irradiation, flux, heat, and closure diagnostics.
    pub report: RadiosityReport,
    /// Dynamic emissivities applied during this solve, in view-factor row order.
    pub emissivities: Vec<f64>,
    /// Closed-enclosure radiative entropy generation rate `-sum_i(Q_i / T_i)` [W/K].
    /// Evaluated in reference-shifted coordinates so near-isothermal states do
    /// not suffer catastrophic cancellation.
    pub entropy_generation_rate_w_k: f64,
    /// Optional exact Jacobian `dQ_i / dT_j` [W/K] holding emissivities fixed at
    /// the current step, indexed as `[row_i][col_j]`.
    pub heat_temperature_jacobian_w_k: Option<Vec<Vec<f64>>>,
}

/// Per-band balance and radiosity diagnostics for a multi-body spectral solve.
#[derive(Debug, Clone, PartialEq)]
pub struct SpectralBandRadiosityReport {
    /// Exact vacuum-wavelength interval for this band.
    pub band: BlackbodyBand,
    /// Surface emissivities applied in this band, in view-factor row order.
    pub emissivities: Vec<f64>,
    /// Band surface radiosities `J_{b,i}` [W/m²].
    pub radiosity_w_m2: Vec<f64>,
    /// Band surface irradiations `G_{b,i} = sum_j F_ij J_{b,j}` [W/m²].
    pub irradiation_w_m2: Vec<f64>,
    /// Band net outward flux `eps_{b,i} (E_b(T_i) - G_{b,i})` [W/m²].
    pub net_outward_flux_w_m2: Vec<f64>,
    /// Band net outward heat `A_i q_{b,i}` [W].
    pub net_outward_heat_w: Vec<f64>,
    /// Band enclosure heat sum `sum_i Q_{b,i}` [W].
    pub enclosure_energy_closure_w: f64,
    /// Band absolute heat scale `sum_i |Q_{b,i}|` [W].
    pub enclosure_energy_scale_w: f64,
    /// Largest absolute linear-system residual in shifted coordinates [W/m²].
    pub linear_residual_max_w_m2: f64,
    /// Band radiative entropy generation rate `-sum_i(Q_{b,i} / T_i)` [W/K].
    pub entropy_generation_rate_w_k: f64,
}

/// Result of a mesh-independent multi-body N-band spectral radiosity solve.
#[derive(Debug, Clone, PartialEq)]
pub struct MultiBodySpectralRadiositySolution {
    /// Surface temperatures in view-factor row order [K].
    pub surface_temperatures_k: Vec<f64>,
    /// Per-band exchange reports in increasing wavelength order.
    pub bands: Vec<SpectralBandRadiosityReport>,
    /// Total contiguous wavelength window spanned by `bands`.
    pub window: BlackbodyBand,
    /// Total net outward flux summed across all bands [W/m²].
    pub net_outward_flux_w_m2: Vec<f64>,
    /// Total net outward heat summed across all bands [W].
    pub net_outward_heat_w: Vec<f64>,
    /// Sum of total enclosure heat rates across all surfaces [W].
    pub enclosure_energy_closure_w: f64,
    /// Sum of absolute surface net heat rates across all surfaces [W].
    pub enclosure_energy_scale_w: f64,
    /// Worst shifted-system linear residual across all bands [W/m²].
    pub linear_residual_max_w_m2: f64,
    /// Total radiative entropy generation rate summed across all bands [W/K].
    pub entropy_generation_rate_w_k: f64,
    /// Largest fraction of blackbody emission lying outside `window` across all
    /// surfaces (omitted spectrum diagnostic; never redistributed into bands).
    pub maximum_omitted_blackbody_fraction: f64,
    /// Content identity of the admitted view-factor matrix.
    pub view_factor_identity: ContentHash,
    /// Optional exact total Jacobian `dQ_i / dT_j` [W/K] summed across all bands,
    /// indexed as `[row_i][col_j]`.
    pub heat_temperature_jacobian_w_k: Option<Vec<Vec<f64>>>,
}

impl MultiBodySpectralRadiositySolution {
    /// Relative total enclosure energy closure.
    #[must_use]
    pub fn relative_energy_closure(&self) -> f64 {
        self.enclosure_energy_closure_w.abs() / self.enclosure_energy_scale_w
    }
}

/// Solve gray-diffuse radiosity over a mesh-independent [`ViewFactorMatrix`]
/// with caller-supplied dynamic surface emissivities.
///
/// Surfaces need not belong to a single conduction mesh. Areas are read directly
/// from `view_factors.areas_m2()`.
pub fn solve_multibody_gray_radiosity(
    cx: &Cx<'_>,
    view_factors: &ViewFactorMatrix,
    surface_temperatures_k: &[f64],
    surface_emissivities: &[f64],
) -> Result<MultiBodyRadiositySolution, ConductionError> {
    solve_multibody_gray_inner(
        cx,
        view_factors,
        surface_temperatures_k,
        surface_emissivities,
        false,
    )
}

/// Solve gray-diffuse radiosity over a mesh-independent [`ViewFactorMatrix`]
/// and return the exact $N \times N$ heat-vs-temperature Jacobian
/// $\partial Q_i / \partial T_j$ [W/K] using the same LU factorization.
pub fn solve_multibody_gray_radiosity_with_tangent(
    cx: &Cx<'_>,
    view_factors: &ViewFactorMatrix,
    surface_temperatures_k: &[f64],
    surface_emissivities: &[f64],
) -> Result<MultiBodyRadiositySolution, ConductionError> {
    solve_multibody_gray_inner(
        cx,
        view_factors,
        surface_temperatures_k,
        surface_emissivities,
        true,
    )
}

fn solve_multibody_gray_inner(
    cx: &Cx<'_>,
    view_factors: &ViewFactorMatrix,
    surface_temperatures_k: &[f64],
    surface_emissivities: &[f64],
    compute_tangent: bool,
) -> Result<MultiBodyRadiositySolution, ConductionError> {
    poll(cx, "multibody-radiosity-validate", 0)?;
    validate_temperatures_and_emissivities(
        view_factors.len(),
        surface_temperatures_k,
        surface_emissivities,
        "multibody-gray-radiosity",
    )?;

    let (report, jacobian) = if compute_tangent {
        let matrix = assemble_radiosity_matrix(cx, view_factors, surface_emissivities)?;
        let factors = DenseRadiosityFactorization::new(cx, &matrix)?;
        let report = solve_radiosity_system(
            &mut |stage, at| poll(cx, stage, at),
            surface_temperatures_k,
            |i| surface_emissivities[i],
            |i| view_factors.areas_m2[i],
            view_factors,
            false,
            Some(&factors),
        )?;
        let mut emission_derivatives = Vec::with_capacity(view_factors.len());
        for (i, &t) in surface_temperatures_k.iter().enumerate() {
            let slope = 4.0 * STEFAN_BOLTZMANN_W_M2_K4 * t * t * t;
            if !slope.is_finite() || slope <= 0.0 {
                return Err(radiation_error(
                    format!("surface-{i}"),
                    format!("blackbody emission slope {slope} is not finite and positive"),
                    "supply temperatures whose T^3 derivative stays within finite f64 range",
                ));
            }
            emission_derivatives.push(slope);
        }
        let jac = compute_heat_temperature_jacobian(
            cx,
            view_factors,
            surface_emissivities,
            &emission_derivatives,
            &factors,
        )?;
        (report, Some(jac))
    } else {
        let report = solve_radiosity_system(
            &mut |stage, at| poll(cx, stage, at),
            surface_temperatures_k,
            |i| surface_emissivities[i],
            |i| view_factors.areas_m2[i],
            view_factors,
            false,
            None,
        )?;
        (report, None)
    };

    let entropy_generation_rate_w_k = radiative_entropy_generation_rate_w_k(
        surface_temperatures_k,
        &report.net_outward_heat_w,
        report.enclosure_energy_closure_w,
    )?;

    Ok(MultiBodyRadiositySolution {
        report,
        emissivities: surface_emissivities.to_vec(),
        entropy_generation_rate_w_k,
        heat_temperature_jacobian_w_k: jacobian,
    })
}

/// Solve N-band (including 2-band near-IR / far-IR) diffuse spectral radiosity
/// over a mesh-independent [`ViewFactorMatrix`] with dynamic per-band surface
/// emissivities.
///
/// Bands must be non-empty, bounded by [`MAX_SURFACE_SPECTRAL_BANDS`] (`64`),
/// and strictly contiguous (`bands[b-1].upper_wavelength_m() == bands[b].lower_wavelength_m()`).
/// Each band uses [`BlackbodyBand::evaluate`] and cancellation-free
/// [`BlackbodyBand::difference`] in reference-shifted coordinates, solving the
/// independent band radiosity system without redistributing out-of-window tails.
pub fn solve_multibody_spectral_radiosity(
    cx: &Cx<'_>,
    view_factors: &ViewFactorMatrix,
    surface_temperatures_k: &[f64],
    bands: &[BlackbodyBand],
    band_emissivities: &[&[f64]],
    compute_tangent: bool,
) -> Result<MultiBodySpectralRadiositySolution, ConductionError> {
    poll(cx, "multibody-spectral-validate", 0)?;
    let n = view_factors.len();
    let window = validate_spectral_inputs(n, surface_temperatures_k, bands, band_emissivities)?;

    let mut maximum_omitted_blackbody_fraction = 0.0_f64;
    for &t in surface_temperatures_k {
        let win_eval = window.evaluate(t)?;
        let omitted = (win_eval.short_wave_fraction + win_eval.long_wave_fraction).clamp(0.0, 1.0);
        maximum_omitted_blackbody_fraction = maximum_omitted_blackbody_fraction.max(omitted);
    }

    let reference_temperature = surface_temperatures_k
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);

    let mut band_reports = Vec::with_capacity(bands.len());
    let mut total_flux = vec![0.0_f64; n];
    let mut total_heat = vec![0.0_f64; n];
    let mut total_closure = 0.0_f64;
    let mut total_entropy = 0.0_f64;
    let mut worst_linear_residual = 0.0_f64;
    let mut total_jacobian = compute_tangent.then(|| vec![vec![0.0_f64; n]; n]);

    for (b, (&band, &emissivities)) in bands.iter().zip(band_emissivities.iter()).enumerate() {
        poll(cx, "multibody-spectral-band", b)?;
        let (report, band_jac) = solve_spectral_band(
            cx,
            b,
            band,
            view_factors,
            surface_temperatures_k,
            reference_temperature,
            emissivities,
            compute_tangent,
        )?;
        for ((tf, &bf), (th, &bh)) in total_flux
            .iter_mut()
            .zip(&report.net_outward_flux_w_m2)
            .zip(total_heat.iter_mut().zip(&report.net_outward_heat_w))
        {
            *tf += bf;
            *th += bh;
        }
        total_closure += report.enclosure_energy_closure_w;
        total_entropy += report.entropy_generation_rate_w_k;
        worst_linear_residual = worst_linear_residual.max(report.linear_residual_max_w_m2);

        if let (Some(jac_accum), Some(band_jac)) = (&mut total_jacobian, band_jac) {
            for (acc_row, band_row) in jac_accum.iter_mut().zip(&band_jac) {
                for (acc, &val) in acc_row.iter_mut().zip(band_row) {
                    *acc += val;
                    if !acc.is_finite() {
                        return Err(radiation_error(
                            format!("spectral-band-{b}"),
                            "accumulated spectral heat-temperature Jacobian is not finite",
                            "check temperature and wavelength bounds",
                        ));
                    }
                }
            }
        }
        band_reports.push(report);
    }

    let total_heat_scale: f64 = total_heat.iter().map(|q| q.abs()).sum();
    if !total_closure.is_finite() || !total_entropy.is_finite() || !total_heat_scale.is_finite() {
        return Err(radiation_error(
            "multibody-spectral-radiosity",
            "total spectral radiosity balance is not finite",
            "check temperature and wavelength bounds",
        ));
    }

    Ok(MultiBodySpectralRadiositySolution {
        surface_temperatures_k: surface_temperatures_k.to_vec(),
        bands: band_reports,
        window,
        net_outward_flux_w_m2: total_flux,
        net_outward_heat_w: total_heat,
        enclosure_energy_closure_w: total_closure,
        enclosure_energy_scale_w: total_heat_scale.max(f64::MIN_POSITIVE),
        linear_residual_max_w_m2: worst_linear_residual,
        entropy_generation_rate_w_k: total_entropy,
        maximum_omitted_blackbody_fraction,
        view_factor_identity: view_factors.identity,
        heat_temperature_jacobian_w_k: total_jacobian,
    })
}

fn validate_spectral_inputs(
    n: usize,
    surface_temperatures_k: &[f64],
    bands: &[BlackbodyBand],
    band_emissivities: &[&[f64]],
) -> Result<BlackbodyBand, ConductionError> {
    if bands.is_empty() || bands.len() > MAX_SURFACE_SPECTRAL_BANDS {
        return Err(radiation_error(
            "multibody-spectral-radiosity",
            format!(
                "band count {} is outside 1..={MAX_SURFACE_SPECTRAL_BANDS}",
                bands.len()
            ),
            "supply between 1 and 64 contiguous spectral bands",
        ));
    }
    if band_emissivities.len() != bands.len() {
        return Err(radiation_error(
            "multibody-spectral-radiosity",
            format!(
                "{} emissivity rows supplied for {} spectral bands",
                band_emissivities.len(),
                bands.len()
            ),
            "supply one surface-emissivity slice per spectral band",
        ));
    }
    if surface_temperatures_k.len() != n {
        return Err(radiation_error(
            "multibody-spectral-radiosity",
            format!(
                "{} surface temperatures supplied for {n} surfaces",
                surface_temperatures_k.len()
            ),
            "supply temperatures in view-factor row order",
        ));
    }
    for (i, &t) in surface_temperatures_k.iter().enumerate() {
        require_temperature(
            &format!("surface-{i}"),
            "multibody spectral surface temperature",
            t,
        )?;
    }
    for (b, (band, &eps_row)) in bands.iter().zip(band_emissivities.iter()).enumerate() {
        if b > 0
            && bands[b - 1].upper_wavelength_m().to_bits() != band.lower_wavelength_m().to_bits()
        {
            return Err(radiation_error(
                format!("spectral-band-{b}"),
                format!(
                    "band {b} lower wavelength {} m does not equal band {} upper wavelength {} m",
                    band.lower_wavelength_m(),
                    b - 1,
                    bands[b - 1].upper_wavelength_m()
                ),
                "supply contiguous, non-overlapping spectral bands in increasing wavelength order",
            ));
        }
        validate_emissivities(n, eps_row, &format!("spectral-band-{b}"))?;
    }
    BlackbodyBand::new(
        bands[0].lower_wavelength_m(),
        bands[bands.len() - 1].upper_wavelength_m(),
    )
}

#[allow(clippy::too_many_arguments)]
fn solve_spectral_band(
    cx: &Cx<'_>,
    band_index: usize,
    band: BlackbodyBand,
    view_factors: &ViewFactorMatrix,
    surface_temperatures_k: &[f64],
    reference_temperature: f64,
    emissivities: &[f64],
    compute_tangent: bool,
) -> Result<(SpectralBandRadiosityReport, Option<Vec<Vec<f64>>>), ConductionError> {
    let n = view_factors.len();
    let reference_emission = band.evaluate(reference_temperature)?.power_w_m2;
    let mut emission_delta = Vec::with_capacity(n);
    let mut emission_derivatives = Vec::with_capacity(if compute_tangent { n } else { 0 });
    for (i, &t) in surface_temperatures_k.iter().enumerate() {
        emission_delta.push(band.difference(t, reference_temperature)?);
        if compute_tangent {
            let slope = band.evaluate(t)?.temperature_derivative_w_m2_k;
            if !slope.is_finite() || slope < 0.0 {
                return Err(radiation_error(
                    format!("spectral-band-{band_index}-surface-{i}"),
                    format!("spectral emission slope {slope} is not finite and nonnegative"),
                    "check wavelength band and temperature range",
                ));
            }
            emission_derivatives.push(slope);
        }
    }

    let matrix = assemble_radiosity_matrix(cx, view_factors, emissivities)?;
    let rhs: Vec<f64> = (0..n)
        .map(|i| {
            balance::shifted_load(
                emissivities[i],
                emission_delta[i],
                reference_emission,
                view_factors.row_sums[i],
            )
        })
        .collect();

    let factors = DenseRadiosityFactorization::new(cx, &matrix)?;
    let radiosity_delta = factors.solve(cx, &rhs)?;
    let radiosity_w_m2: Vec<f64> = radiosity_delta
        .iter()
        .map(|&delta| reference_emission + delta)
        .collect();

    let mut irradiation_w_m2 = Vec::with_capacity(n);
    let mut net_outward_flux_w_m2 = Vec::with_capacity(n);
    let mut net_outward_heat_w = Vec::with_capacity(n);
    let mut band_heat_sum = 0.0_f64;
    let mut band_heat_scale = 0.0_f64;
    let mut band_linear_residual_max = 0.0_f64;

    for i in 0..n {
        let mut irradiation_delta = 0.0_f64;
        let mut lhs = 0.0_f64;
        for ((&f_ij, &m_ij), &rad_delta) in view_factors.factors[i]
            .iter()
            .zip(&matrix[i])
            .zip(&radiosity_delta)
        {
            irradiation_delta = f_ij.mul_add(rad_delta, irradiation_delta);
            lhs = m_ij.mul_add(rad_delta, lhs);
        }
        let irr = reference_emission.mul_add(view_factors.row_sums[i], irradiation_delta);
        let flux = balance::outward_flux(
            emissivities[i],
            emission_delta[i],
            irradiation_delta,
            reference_emission,
            view_factors.row_sums[i],
        );
        let heat = view_factors.areas_m2[i] * flux;
        if !radiosity_w_m2[i].is_finite()
            || !irr.is_finite()
            || !flux.is_finite()
            || !heat.is_finite()
        {
            return Err(radiation_error(
                format!("spectral-band-{band_index}-surface-{i}"),
                "spectral radiosity balance is not finite",
                "check view factors, temperatures, and spectral band bounds",
            ));
        }
        irradiation_w_m2.push(irr);
        net_outward_flux_w_m2.push(flux);
        net_outward_heat_w.push(heat);
        band_heat_sum += heat;
        band_heat_scale += heat.abs();
        band_linear_residual_max = band_linear_residual_max.max((lhs - rhs[i]).abs());
    }

    let band_entropy = radiative_entropy_generation_rate_w_k(
        surface_temperatures_k,
        &net_outward_heat_w,
        band_heat_sum,
    )?;
    let band_jac = if compute_tangent {
        Some(compute_heat_temperature_jacobian(
            cx,
            view_factors,
            emissivities,
            &emission_derivatives,
            &factors,
        )?)
    } else {
        None
    };

    Ok((
        SpectralBandRadiosityReport {
            band,
            emissivities: emissivities.to_vec(),
            radiosity_w_m2,
            irradiation_w_m2,
            net_outward_flux_w_m2,
            net_outward_heat_w,
            enclosure_energy_closure_w: band_heat_sum,
            enclosure_energy_scale_w: band_heat_scale.max(f64::MIN_POSITIVE),
            linear_residual_max_w_m2: band_linear_residual_max,
            entropy_generation_rate_w_k: band_entropy,
        },
        band_jac,
    ))
}

fn validate_temperatures_and_emissivities(
    n: usize,
    temperatures_k: &[f64],
    emissivities: &[f64],
    context: &str,
) -> Result<(), ConductionError> {
    if temperatures_k.len() != n {
        return Err(radiation_error(
            context,
            format!(
                "{} surface temperatures supplied for {n} surfaces",
                temperatures_k.len()
            ),
            "supply temperatures in view-factor row order",
        ));
    }
    for (i, &t) in temperatures_k.iter().enumerate() {
        require_temperature(&format!("surface-{i}"), "surface temperature", t)?;
    }
    validate_emissivities(n, emissivities, context)
}

fn validate_emissivities(
    n: usize,
    emissivities: &[f64],
    context: &str,
) -> Result<(), ConductionError> {
    if emissivities.len() != n {
        return Err(radiation_error(
            context,
            format!(
                "{} surface emissivities supplied for {n} surfaces",
                emissivities.len()
            ),
            "supply one hemispherical emissivity in (0, 1] per surface",
        ));
    }
    for (i, &eps) in emissivities.iter().enumerate() {
        if !(eps.is_finite() && eps > 0.0 && eps <= 1.0) {
            return Err(radiation_error(
                format!("{context}-surface-{i}"),
                format!("hemispherical emissivity {eps} must be finite and lie in (0, 1]"),
                "supply a physical opaque surface emissivity in (0, 1]",
            ));
        }
    }
    Ok(())
}

fn assemble_radiosity_matrix(
    cx: &Cx<'_>,
    view_factors: &ViewFactorMatrix,
    emissivities: &[f64],
) -> Result<Vec<Vec<f64>>, ConductionError> {
    let n = view_factors.len();
    let mut matrix = vec![vec![0.0_f64; n]; n];
    for (i, (row, (&eps, vf_row))) in matrix
        .iter_mut()
        .zip(emissivities.iter().zip(&view_factors.factors))
        .enumerate()
    {
        poll(cx, "multibody-radiosity-assemble", i)?;
        let reflectivity = 1.0 - eps;
        for (j, (entry, &f_ij)) in row.iter_mut().zip(vf_row).enumerate() {
            *entry = if i == j { 1.0 } else { 0.0 } - reflectivity * f_ij;
        }
    }
    Ok(matrix)
}

fn compute_heat_temperature_jacobian(
    cx: &Cx<'_>,
    view_factors: &ViewFactorMatrix,
    emissivities: &[f64],
    emission_derivatives_w_m2_k: &[f64],
    factors: &DenseRadiosityFactorization,
) -> Result<Vec<Vec<f64>>, ConductionError> {
    let n = view_factors.len();
    let mut jac = vec![vec![0.0_f64; n]; n];
    let mut rhs = vec![0.0_f64; n];
    for (j, (&eps_j, &e_prime)) in emissivities
        .iter()
        .zip(emission_derivatives_w_m2_k)
        .enumerate()
    {
        poll(cx, "multibody-radiosity-jacobian", j)?;
        rhs.fill(0.0);
        rhs[j] = eps_j;
        let dj_deb_j = factors.solve(cx, &rhs)?;
        for (i, (jac_row, ((&area_i, &eps_i), vf_row))) in jac
            .iter_mut()
            .zip(
                view_factors
                    .areas_m2
                    .iter()
                    .zip(emissivities)
                    .zip(&view_factors.factors),
            )
            .enumerate()
        {
            let mut dg_deb_j = 0.0_f64;
            for (&f_ik, &dj_k) in vf_row.iter().zip(&dj_deb_j) {
                dg_deb_j = f_ik.mul_add(dj_k, dg_deb_j);
            }
            let kronecker = if i == j { 1.0 } else { 0.0 };
            let entry = area_i * eps_i * (kronecker - dg_deb_j) * e_prime;
            if !entry.is_finite() {
                return Err(radiation_error(
                    format!("jacobian-{i}-{j}"),
                    format!("radiosity temperature Jacobian entry {entry} is not finite"),
                    "check enclosure areas, emissivities, and temperatures",
                ));
            }
            jac_row[j] = entry;
        }
    }
    Ok(jac)
}

fn radiative_entropy_generation_rate_w_k(
    temperatures_k: &[f64],
    net_outward_heat_w: &[f64],
    enclosure_energy_closure_w: f64,
) -> Result<f64, ConductionError> {
    let t_ref = temperatures_k.iter().copied().fold(f64::INFINITY, f64::min);
    // Exact identity: -sum_i(Q_i / T_i) = sum_i(Q_i * (T_i - T_ref) / (T_i * T_ref))
    //                                     - (sum_i Q_i) / T_ref.
    // Subtracting T_ref avoids O(1/T) cancellation near thermal equilibrium.
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    for (&t, &q) in temperatures_k.iter().zip(net_outward_heat_w.iter()) {
        let term = q * ((t - t_ref) / (t * t_ref));
        let next = sum + term;
        comp += if sum.abs() >= term.abs() {
            (sum - next) + term
        } else {
            (term - next) + sum
        };
        sum = next;
    }
    let closure_term = -enclosure_energy_closure_w / t_ref;
    let next = sum + closure_term;
    comp += if sum.abs() >= closure_term.abs() {
        (sum - next) + closure_term
    } else {
        (closure_term - next) + sum
    };
    let s_gen = next + comp;
    if !s_gen.is_finite() {
        return Err(radiation_error(
            "multibody-radiosity-entropy",
            "radiative entropy generation rate is not finite",
            "check surface temperatures and heat rates",
        ));
    }
    Ok(s_gen)
}

fn poll(cx: &Cx<'_>, stage: &'static str, at: usize) -> Result<(), ConductionError> {
    cx.checkpoint()
        .map_err(|_| ConductionError::Cancelled { stage, at })
}
