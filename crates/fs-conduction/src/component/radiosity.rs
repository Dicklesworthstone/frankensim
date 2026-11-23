//! Multi-body gray and N-band spectral diffuse radiosity [`Component`] adapter
//! (`[S]`, KM4.1) wrapping [`crate::radiation::multibody`].
//!
//! Connects `N` opaque diffuse surfaces across arbitrary separate meshes via an
//! admitted [`ViewFactorMatrix`] (reciprocity `A_i F_ij = A_j F_ji`, row-sum
//! closure `sum_j F_ij = 1`, content-hash cached identity) behind `N` scalar
//! `Carrier::Heat` (`PortRole::EffortIn`) ports and an optional dynamic
//! `SignalIn` emissivity port (e.g., bread browning or bare SS304 `eps = 0.20`
//! vs seasoned cast iron `eps = 0.88` from KM0.4 cards).
//!
//! Supports both gray-diffuse exchange and 1..=64 contiguous [`BlackbodyBand`]
//! spectral IR enclosures (including the 2-band kitchen IR split: near-IR
//! `0.2..3.0 um` for quartz/calrod heat lamps, toasters, and charbroilers vs
//! far-IR `3.0..150.0 um` for oven cavities and selective glass doors), with
//! exact analytical [`PortTangent`] (`dQ_i / dT_j` and `dQ_i / deps_{b,k}`).

#![deny(unsafe_code)]
#![warn(missing_docs)]

use core::f64::consts::PI;
use core::num::NonZeroUsize;

use fs_blake3::DomainHasher;
use fs_exec::Cx;
use fs_exec::solver::snapshot_v2::StateIdentityCharterV2;
use fs_matdb::ConstitutiveModelCard;
use fs_math::det;
use fs_ports::StableId;
use fs_ports::component::{Class, Component, PortRole, PortSpec, PortTangent, Proposal, Receipt};
use fs_qty::Dims;

use super::identity_of;
use crate::ConductionError;
use crate::radiation::multibody::{
    MultiBodyRadiositySolution, MultiBodySpectralRadiositySolution,
    solve_multibody_gray_radiosity_with_tangent, solve_multibody_spectral_radiosity,
};
use crate::radiation::spectral::MAX_SURFACE_SPECTRAL_BANDS;
use crate::radiation::{
    BlackbodyBand, STEFAN_BOLTZMANN_W_M2_K4, ViewFactorEvidence, ViewFactorMatrix,
    ViewFactorTolerance,
};

/// Short-wavelength lower bound of the 2-band kitchen IR window (`0.2 um`) [m].
pub const KITCHEN_NEAR_IR_MIN_M: f64 = 0.2e-6;
/// Near-IR / far-IR split wavelength (`3.0 um`) separating quartz/calrod heaters
/// from oven-cavity walls and selective glass doors [m].
pub const KITCHEN_IR_SPLIT_M: f64 = 3.0e-6;
/// Long-wavelength upper bound of the 2-band kitchen IR window (`150.0 um`) [m].
pub const KITCHEN_FAR_IR_MAX_M: f64 = 150.0e-6;
/// KM0.4 `fs-matdb` law identifier for cookware surface-finish cards.
pub const COOKWARE_SURFACE_LAW_ID: &str = "kitchen-cookware-surface-v1";

/// Relative linear-system residual ceiling published on radiosity step receipts.
const RADIOSITY_RELATIVE_TOLERANCE: f64 = 1.0e-10;

/// Spectral discretization mode of [`EnclosureRadiosityComponent`].
#[derive(Debug, Clone, PartialEq)]
pub enum RadiosityMode {
    /// Gray-diffuse total exchange with one hemispherical emissivity per surface.
    Gray {
        /// Default emissivities in `(0, 1]` in view-factor row order.
        default_emissivities: Vec<f64>,
    },
    /// Contiguous `1..=64`-band Planck spectral diffuse exchange.
    Spectral {
        /// Contiguous vacuum-wavelength intervals in increasing wavelength order.
        bands: Vec<BlackbodyBand>,
        /// Default per-band surface emissivities indexed `[band][surface]`.
        default_band_emissivities: Vec<Vec<f64>>,
    },
}

/// Diagnostic snapshot of one direct radiosity evaluation.
#[derive(Debug, Clone, PartialEq)]
pub enum RadiosityEvaluation {
    /// Gray-diffuse multi-body solution.
    Gray(MultiBodyRadiositySolution),
    /// Multi-band spectral multi-body solution.
    Spectral(MultiBodySpectralRadiositySolution),
}

/// Exact analytical diffuse view factor `F_{12}` between two aligned, identical
/// parallel rectangles of dimensions `width_m` by `length_m` separated by normal
/// distance `separation_m` (Incropera & DeWitt / Howell Table 13.1).
///
/// # Errors
/// Refuses non-finite or non-positive geometry dimensions.
pub fn parallel_rectangles_view_factor(
    width_m: f64,
    length_m: f64,
    separation_m: f64,
) -> Result<f64, ConductionError> {
    require_pos("width_m", width_m)?;
    require_pos("length_m", length_m)?;
    require_pos("separation_m", separation_m)?;

    let x = width_m / separation_m;
    let y = length_m / separation_m;
    let x2 = x * x;
    let y2 = y * y;
    let sx = det::sqrt(1.0 + x2);
    let sy = det::sqrt(1.0 + y2);

    let log_arg = ((1.0 + x2) * (1.0 + y2)) / (1.0 + x2 + y2);
    let term_log = 0.5 * det::ln(log_arg);
    let term_x = x * sy * det::atan(x / sy) - x * det::atan(x);
    let term_y = y * sx * det::atan(y / sx) - y * det::atan(y);
    let f12 = (2.0 / (PI * x * y)) * (term_log + term_x + term_y);
    if !(f12.is_finite() && (0.0..=1.0).contains(&f12)) {
        return Err(ConductionError::NonFinite {
            field: "parallel-rectangles view factor",
            bits: f12.to_bits(),
        });
    }
    Ok(f12)
}

/// Build an admitted, strictly reciprocal 3-surface [`ViewFactorMatrix`] for an
/// overhead heat lamp (surface `0`) aligned over a food pan (surface `1`) of
/// equal footprint `width_m x length_m` at mounting height `mounting_height_m`,
/// closed by an ambient cavity/hood shell (surface `2`) of area `cavity_area_m2`.
///
/// # Errors
/// Refuses non-positive dimensions or a `cavity_area_m2` too small to close the
/// non-negative self-view factor `F_{22} >= 0`.
pub fn heat_lamp_enclosure_view_factors(
    width_m: f64,
    length_m: f64,
    mounting_height_m: f64,
    cavity_area_m2: f64,
) -> Result<ViewFactorMatrix, ConductionError> {
    let f12 = parallel_rectangles_view_factor(width_m, length_m, mounting_height_m)?;
    require_pos("cavity_area_m2", cavity_area_m2)?;
    let a_plate = width_m * length_m;
    let f_to_cav = 1.0 - f12;
    let f_cav_to_plate = (a_plate / cavity_area_m2) * f_to_cav;
    let f_cav_self = 1.0 - 2.0 * f_cav_to_plate;
    if f_cav_self < 0.0 {
        return Err(config_err(format!(
            "cavity_area_m2 ({cavity_area_m2}) must be at least {:.6} m^2 to close the 3-surface enclosure",
            2.0 * a_plate * f_to_cav
        )));
    }
    ViewFactorMatrix::admit(
        vec![a_plate, a_plate, cavity_area_m2],
        vec![
            vec![0.0, f12, f_to_cav],
            vec![f12, 0.0, f_to_cav],
            vec![f_cav_to_plate, f_cav_to_plate, f_cav_self],
        ],
        ViewFactorEvidence::Analytic {
            geometry: "aligned-parallel-rectangles-3-surface-v1".to_string(),
        },
        ViewFactorTolerance::default(),
    )
}

/// Extract hemispherical total emissivity from a KM0.4
/// `kitchen-cookware-surface-v1` [`ConstitutiveModelCard`] (`emissivity_clean`
/// when `seasoned_or_oxidized == false`, or `emissivity_seasoned_oxidized` when
/// `true`).
///
/// # Errors
/// Refuses mismatched law IDs, missing/wrongly dimensioned parameters, or
/// emissivities outside `(0, 1]`.
pub fn cookware_emissivity_from_card(
    card: &ConstitutiveModelCard,
    seasoned_or_oxidized: bool,
) -> Result<f64, ConductionError> {
    if card.law.0 != COOKWARE_SURFACE_LAW_ID {
        return Err(config_err(format!(
            "expected cookware law `{COOKWARE_SURFACE_LAW_ID}`, found `{}`",
            card.law.0
        )));
    }
    let key = if seasoned_or_oxidized {
        "emissivity_seasoned_oxidized"
    } else {
        "emissivity_clean"
    };
    let param = card.parameters.get(key).ok_or_else(|| {
        config_err(format!(
            "cookware card `{}` missing parameter `{key}`",
            card.law.0
        ))
    })?;
    if param.dims != Dims::NONE {
        return Err(ConductionError::Dimensions {
            context: format!("cookware card parameter `{key}`"),
            expected: Dims::NONE.0,
            found: param.dims.0,
        });
    }
    validate_emissivity(key, param.value)?;
    Ok(param.value)
}

/// Mesh-independent multi-body gray & N-band spectral diffuse radiosity
/// [`Component`] wrapping [`crate::radiation::multibody`].
///
/// Ports in declaration order:
/// - `surface_names[0..N]`: scalar `Carrier::Heat` ports (`PortRole::EffortIn`)
///   receiving surface temperature `T_i` [K] and returning net radiative heat
///   rate `Q_i` [W] positive **into** the radiation enclosure (i.e., leaving
///   surface `i`).
/// - Optional `emissivities` (`SignalIn`, width `N` for gray) or
///   `band_emissivities` (`SignalIn`, width `B * N`, band-major `[b * N + i]`
///   for spectral) when `dynamic_emissivities == true`.
#[derive(Debug, Clone)]
pub struct EnclosureRadiosityComponent {
    view_factors: ViewFactorMatrix,
    mode: RadiosityMode,
    dynamic_emissivities: bool,
    ports: Vec<PortSpec>,
}

impl EnclosureRadiosityComponent {
    /// Construct a gray-diffuse multi-body radiosity component over an admitted
    /// [`ViewFactorMatrix`].
    pub fn gray(
        view_factors: ViewFactorMatrix,
        surface_names: &[&str],
        default_emissivities: Vec<f64>,
        dynamic_emissivities: bool,
    ) -> Result<Self, ConductionError> {
        let n = view_factors.len();
        validate_surface_names(n, surface_names)?;
        validate_emissivity_slice("gray", n, &default_emissivities)?;
        let ports = build_ports(surface_names, dynamic_emissivities, None)?;
        Ok(Self {
            view_factors,
            mode: RadiosityMode::Gray {
                default_emissivities,
            },
            dynamic_emissivities,
            ports,
        })
    }

    /// Construct a general `1..=64`-band spectral diffuse radiosity component.
    pub fn spectral(
        view_factors: ViewFactorMatrix,
        surface_names: &[&str],
        bands: Vec<BlackbodyBand>,
        default_band_emissivities: Vec<Vec<f64>>,
        dynamic_emissivities: bool,
    ) -> Result<Self, ConductionError> {
        let n = view_factors.len();
        validate_surface_names(n, surface_names)?;
        validate_spectral_setup(n, &bands, &default_band_emissivities)?;
        let ports = build_ports(surface_names, dynamic_emissivities, Some(bands.len()))?;
        Ok(Self {
            view_factors,
            mode: RadiosityMode::Spectral {
                bands,
                default_band_emissivities,
            },
            dynamic_emissivities,
            ports,
        })
    }

    /// Construct a 2-band kitchen IR enclosure with near-IR (`0.2..3.0 um`) and
    /// far-IR (`3.0..150.0 um`) bands.
    pub fn two_band_kitchen_ir(
        view_factors: ViewFactorMatrix,
        surface_names: &[&str],
        near_ir_emissivities: Vec<f64>,
        far_ir_emissivities: Vec<f64>,
        dynamic_emissivities: bool,
    ) -> Result<Self, ConductionError> {
        let near = BlackbodyBand::new(KITCHEN_NEAR_IR_MIN_M, KITCHEN_IR_SPLIT_M)?;
        let far = BlackbodyBand::new(KITCHEN_IR_SPLIT_M, KITCHEN_FAR_IR_MAX_M)?;
        Self::spectral(
            view_factors,
            surface_names,
            vec![near, far],
            vec![near_ir_emissivities, far_ir_emissivities],
            dynamic_emissivities,
        )
    }

    /// Admitted view-factor matrix backing this enclosure.
    #[must_use]
    pub const fn view_factors(&self) -> &ViewFactorMatrix {
        &self.view_factors
    }

    /// Number of radiating enclosure surfaces `N`.
    #[must_use]
    pub fn surface_count(&self) -> usize {
        self.view_factors.len()
    }

    /// Spectral mode (`Gray` or `Spectral`).
    #[must_use]
    pub const fn mode(&self) -> &RadiosityMode {
        &self.mode
    }

    /// Whether surface/band emissivities are read dynamically from `SignalIn`.
    #[must_use]
    pub const fn has_dynamic_emissivities(&self) -> bool {
        self.dynamic_emissivities
    }

    /// Direct diagnostic solve using the exact same `multibody` path as `propose`.
    pub fn evaluate_direct(
        &self,
        cx: &Cx<'_>,
        inputs: &[f64],
        compute_tangent: bool,
    ) -> Result<RadiosityEvaluation, ConductionError> {
        self.check_input_width(inputs.len())?;
        let n = self.view_factors.len();
        let temps = &inputs[..n];
        match &self.mode {
            RadiosityMode::Gray {
                default_emissivities,
            } => {
                let eps = if self.dynamic_emissivities {
                    &inputs[n..2 * n]
                } else {
                    default_emissivities.as_slice()
                };
                let sol = solve_multibody_gray_radiosity_with_tangent(
                    cx,
                    &self.view_factors,
                    temps,
                    eps,
                )?;
                Ok(RadiosityEvaluation::Gray(sol))
            }
            RadiosityMode::Spectral {
                bands,
                default_band_emissivities,
            } => {
                let rows = spectral_emissivity_rows(
                    n,
                    bands.len(),
                    self.dynamic_emissivities,
                    inputs,
                    default_band_emissivities,
                );
                let sol = solve_multibody_spectral_radiosity(
                    cx,
                    &self.view_factors,
                    temps,
                    bands,
                    &rows,
                    compute_tangent,
                )?;
                Ok(RadiosityEvaluation::Spectral(sol))
            }
        }
    }

    fn expected_input_len(&self) -> usize {
        let n = self.view_factors.len();
        if !self.dynamic_emissivities {
            return n;
        }
        match &self.mode {
            RadiosityMode::Gray { .. } => 2 * n,
            RadiosityMode::Spectral { bands, .. } => (1 + bands.len()) * n,
        }
    }

    fn check_input_width(&self, len: usize) -> Result<(), ConductionError> {
        let expected = self.expected_input_len();
        if len == expected {
            Ok(())
        } else {
            Err(config_err(format!(
                "radiosity inputs length {len} != expected {expected}"
            )))
        }
    }

    fn check_output_width(&self, len: usize) -> Result<(), ConductionError> {
        let expected = self.view_factors.len();
        if len == expected {
            Ok(())
        } else {
            Err(config_err(format!(
                "radiosity outputs length {len} != expected {expected}"
            )))
        }
    }

    /// Assemble exact `N x input_len` port Jacobian (`dQ_i / dT_j` and, when
    /// `dynamic_emissivities` is enabled, `dQ_i / deps_{b,k}`).
    fn full_jacobian(&self, cx: &Cx<'_>, inputs: &[f64]) -> Result<Vec<Vec<f64>>, ConductionError> {
        self.check_input_width(inputs.len())?;
        let n = self.view_factors.len();
        let n_in = self.expected_input_len();
        let temps = &inputs[..n];
        let mut jac = vec![vec![0.0_f64; n_in]; n];

        match &self.mode {
            RadiosityMode::Gray {
                default_emissivities,
            } => {
                let eps = if self.dynamic_emissivities {
                    &inputs[n..2 * n]
                } else {
                    default_emissivities.as_slice()
                };
                let sol = solve_multibody_gray_radiosity_with_tangent(
                    cx,
                    &self.view_factors,
                    temps,
                    eps,
                )?;
                let jac_t = sol.heat_temperature_jacobian_w_k.ok_or_else(|| {
                    config_err("multibody gray radiosity omitted requested Jacobian".to_string())
                })?;
                for i in 0..n {
                    jac[i][..n].copy_from_slice(&jac_t[i]);
                }
                if self.dynamic_emissivities {
                    fill_emissivity_columns(
                        &self.view_factors,
                        eps,
                        &sol.report.net_outward_flux_w_m2,
                        &jac_t,
                        |k| 4.0 * STEFAN_BOLTZMANN_W_M2_K4 * temps[k] * temps[k] * temps[k],
                        n,
                        &mut jac,
                    )?;
                }
            }
            RadiosityMode::Spectral {
                bands,
                default_band_emissivities,
            } => {
                let rows = spectral_emissivity_rows(
                    n,
                    bands.len(),
                    self.dynamic_emissivities,
                    inputs,
                    default_band_emissivities,
                );
                if !self.dynamic_emissivities {
                    let sol = solve_multibody_spectral_radiosity(
                        cx,
                        &self.view_factors,
                        temps,
                        bands,
                        &rows,
                        true,
                    )?;
                    let jac_t = sol.heat_temperature_jacobian_w_k.ok_or_else(|| {
                        config_err(
                            "multibody spectral radiosity omitted requested Jacobian".to_string(),
                        )
                    })?;
                    for i in 0..n {
                        jac[i][..n].copy_from_slice(&jac_t[i]);
                    }
                } else {
                    for (b, (&band, &eps_b)) in bands.iter().zip(rows.iter()).enumerate() {
                        let sol_b = solve_multibody_spectral_radiosity(
                            cx,
                            &self.view_factors,
                            temps,
                            &[band],
                            &[eps_b],
                            true,
                        )?;
                        let jac_t = sol_b.heat_temperature_jacobian_w_k.ok_or_else(|| {
                            config_err("band spectral radiosity omitted Jacobian".to_string())
                        })?;
                        for i in 0..n {
                            for j in 0..n {
                                jac[i][j] += jac_t[i][j];
                            }
                        }
                        let mut e_primes = Vec::with_capacity(n);
                        for &t in temps {
                            e_primes.push(band.evaluate(t)?.temperature_derivative_w_m2_k);
                        }
                        fill_emissivity_columns(
                            &self.view_factors,
                            eps_b,
                            &sol_b.bands[0].net_outward_flux_w_m2,
                            &jac_t,
                            |k| e_primes[k],
                            n + b * n,
                            &mut jac,
                        )?;
                    }
                }
            }
        }
        Ok(jac)
    }
}

impl Component for EnclosureRadiosityComponent {
    type State = ();
    type Error = ConductionError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-conduction::EnclosureRadiosity",
        state_family: "enclosure-radiosity-v1",
        schema_grammar: "(): memoryless gray or N-band spectral diffuse radiosity enclosure",
        codec_grammar: "zero u64 words (stateless algebraic radiosity network)",
        codec_version: 1,
    });

    fn encode_state(&self, (): &(), _words: &mut Vec<u64>) -> bool {
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<()> {
        words.is_empty().then_some(())
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        let mut h = DomainHasher::new("fs-conduction/enclosure-radiosity/v1");
        h.update(self.view_factors.identity().as_bytes());
        h.update(&[u8::from(self.dynamic_emissivities)]);
        match &self.mode {
            RadiosityMode::Gray {
                default_emissivities,
            } => {
                h.update(&[0]);
                for &eps in default_emissivities {
                    h.update(&canonical_f64_word(eps).to_le_bytes());
                }
            }
            RadiosityMode::Spectral {
                bands,
                default_band_emissivities,
            } => {
                h.update(&[1]);
                h.update(&(bands.len() as u64).to_le_bytes());
                for (band, row) in bands.iter().zip(default_band_emissivities) {
                    h.update(&canonical_f64_word(band.lower_wavelength_m()).to_le_bytes());
                    h.update(&canonical_f64_word(band.upper_wavelength_m()).to_le_bytes());
                    for &eps in row {
                        h.update(&canonical_f64_word(eps).to_le_bytes());
                    }
                }
            }
        }
        identity_of(&h, words);
    }

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn stored_energy_j(&self, (): &()) -> Result<f64, Self::Error> {
        Ok(0.0)
    }

    fn propose(
        &self,
        (): &(),
        dt_s: f64,
        inputs: &[f64],
        (): &mut (),
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, Self::Error> {
        cx.checkpoint().map_err(|_| ConductionError::Cancelled {
            stage: "enclosure-radiosity-propose",
            at: 0,
        })?;
        require_pos("dt_s", dt_s)?;
        self.check_input_width(inputs.len())?;
        self.check_output_width(outputs.len())?;

        let n = self.view_factors.len();
        let t_min = inputs[..n].iter().copied().fold(f64::INFINITY, f64::min);
        let eval = self.evaluate_direct(cx, inputs, false)?;

        let (heats, closure_w, scale_w, s_gen_rate, lin_res_max, flux_scale) = match &eval {
            RadiosityEvaluation::Gray(sol) => {
                let flux_max = sol
                    .report
                    .radiosity_w_m2
                    .iter()
                    .copied()
                    .fold(0.0_f64, |m, v| m.max(v.abs()));
                (
                    sol.report.net_outward_heat_w.as_slice(),
                    sol.report.enclosure_energy_closure_w,
                    sol.report.enclosure_energy_scale_w,
                    sol.entropy_generation_rate_w_k,
                    sol.report.linear_residual_max_w_m2,
                    flux_max,
                )
            }
            RadiosityEvaluation::Spectral(sol) => {
                let flux_max = sol
                    .bands
                    .iter()
                    .flat_map(|b| b.radiosity_w_m2.iter().copied())
                    .fold(0.0_f64, |m, v| m.max(v.abs()));
                (
                    sol.net_outward_heat_w.as_slice(),
                    sol.enclosure_energy_closure_w,
                    sol.enclosure_energy_scale_w,
                    sol.entropy_generation_rate_w_k,
                    sol.linear_residual_max_w_m2,
                    flux_max,
                )
            }
        };

        let entropy_noise_floor = 1.0e-12 * scale_w / t_min.max(1.0);
        if s_gen_rate < -entropy_noise_floor {
            return Err(ConductionError::Radiation {
                surface: "enclosure-radiosity".to_string(),
                what: format!("negative radiative entropy generation rate {s_gen_rate:e} W/K"),
                fix: "verify view-factor reciprocity and row-sum closure".to_string(),
            });
        }
        let entropy_generated_j_per_k = dt_s * s_gen_rate.max(0.0);
        outputs.copy_from_slice(heats);

        let relative_lin_residual = lin_res_max / flux_scale.max(1.0);
        let units = (n as f64 + 16.0) * f64::EPSILON;
        let energy_tolerance_j = units * dt_s * scale_w.max(1.0);

        Ok(Proposal::Step(Receipt {
            stored_change_j: 0.0,
            dissipated_j: 0.0,
            numerical_loss_j: dt_s * closure_w,
            entropy_generated_j_per_k,
            energy_tolerance_j,
            residual: relative_lin_residual,
            tolerance: RADIOSITY_RELATIVE_TOLERANCE,
        }))
    }
}

impl PortTangent for EnclosureRadiosityComponent {
    fn jvp(
        &self,
        (): &(),
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), Self::Error> {
        require_pos("dt_s", dt_s)?;
        self.check_input_width(inputs.len())?;
        self.check_input_width(d_inputs.len())?;
        self.check_output_width(d_outputs.len())?;
        let jac = self.full_jacobian(cx, inputs)?;
        for (row, out) in jac.iter().zip(d_outputs.iter_mut()) {
            *out = row.iter().zip(d_inputs).map(|(&a, &b)| a * b).sum();
        }
        Ok(())
    }

    fn vjp(
        &self,
        (): &(),
        dt_s: f64,
        inputs: &[f64],
        bar_outputs: &[f64],
        bar_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), Self::Error> {
        require_pos("dt_s", dt_s)?;
        self.check_input_width(inputs.len())?;
        self.check_output_width(bar_outputs.len())?;
        self.check_input_width(bar_inputs.len())?;
        let jac = self.full_jacobian(cx, inputs)?;
        bar_inputs.fill(0.0);
        for (row, &bar_q) in jac.iter().zip(bar_outputs) {
            for (slot, &entry) in bar_inputs.iter_mut().zip(row) {
                *slot += entry * bar_q;
            }
        }
        Ok(())
    }
}

/// Populate `dQ_i / deps_k` columns into `jac` starting at `col_offset`.
///
/// Exact algebraic identity for any closed/admitted radiosity network:
/// `dQ_i / deps_k = (q_k / (eps_k^2 * E'_k)) * (dQ_i / dT_k)` whenever
/// `E'_k > 0`, falling back to a direct linear solve on `M` if `E'_k`
/// underflows in a far-Wien spectral tail.
fn fill_emissivity_columns(
    vf: &ViewFactorMatrix,
    eps: &[f64],
    net_flux_w_m2: &[f64],
    jac_t: &[Vec<f64>],
    e_prime_fn: impl Fn(usize) -> f64,
    col_offset: usize,
    jac: &mut [Vec<f64>],
) -> Result<(), ConductionError> {
    let n = vf.len();
    for k in 0..n {
        let ep = e_prime_fn(k);
        if ep > 1.0e-300 {
            let factor = net_flux_w_m2[k] / (eps[k] * eps[k] * ep);
            for i in 0..n {
                jac[i][col_offset + k] = jac_t[i][k] * factor;
            }
        } else {
            let col = solve_emissivity_column_direct(vf, eps, k, net_flux_w_m2[k] / eps[k])?;
            for i in 0..n {
                jac[i][col_offset + k] = col[i];
            }
        }
    }
    Ok(())
}

/// Direct pivoted-LU fallback for `dQ_i / deps_k` when `E'_k` underflows in a
/// deep Wien tail: solves `M * (dJ/deps_k) = e_k * (E_k - G_k)`.
fn solve_emissivity_column_direct(
    vf: &ViewFactorMatrix,
    eps: &[f64],
    k: usize,
    e_minus_g_k: f64,
) -> Result<Vec<f64>, ConductionError> {
    let n = vf.len();
    let factors = vf.factors();
    let areas = vf.areas_m2();
    let mut a = vec![vec![0.0_f64; n]; n];
    for i in 0..n {
        let refl = 1.0 - eps[i];
        for j in 0..n {
            a[i][j] = if i == j { 1.0 } else { 0.0 } - refl * factors[i][j];
        }
    }
    let mut rhs = vec![0.0_f64; n];
    rhs[k] = e_minus_g_k;
    let dj = solve_small_dense_linear(&mut a, &mut rhs)?;
    let mut out = vec![0.0_f64; n];
    for i in 0..n {
        let dg_i: f64 = factors[i].iter().zip(&dj).map(|(&f, &d)| f * d).sum();
        let kronecker = if i == k { e_minus_g_k } else { 0.0 };
        out[i] = areas[i] * (kronecker - eps[i] * dg_i);
    }
    Ok(out)
}

fn solve_small_dense_linear(
    a: &mut [Vec<f64>],
    b: &mut [f64],
) -> Result<Vec<f64>, ConductionError> {
    let n = b.len();
    for col in 0..n {
        let mut pivot = col;
        let mut max_val = a[col][col].abs();
        for (row, a_row) in a.iter().enumerate().skip(col + 1) {
            let v = a_row[col].abs();
            if v > max_val {
                max_val = v;
                pivot = row;
            }
        }
        if !(max_val.is_finite() && max_val > 0.0) {
            return Err(config_err(
                "singular radiosity matrix during emissivity tangent fallback".to_string(),
            ));
        }
        if pivot != col {
            a.swap(col, pivot);
            b.swap(col, pivot);
        }
        let diag = a[col][col];
        for row in (col + 1)..n {
            let factor = a[row][col] / diag;
            a[row][col] = 0.0;
            for j in (col + 1)..n {
                a[row][j] -= factor * a[col][j];
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = vec![0.0_f64; n];
    for i in (0..n).rev() {
        let mut sum = b[i];
        for j in (i + 1)..n {
            sum -= a[i][j] * x[j];
        }
        x[i] = sum / a[i][i];
    }
    Ok(x)
}

fn spectral_emissivity_rows<'a>(
    n: usize,
    band_count: usize,
    dynamic: bool,
    inputs: &'a [f64],
    defaults: &'a [Vec<f64>],
) -> Vec<&'a [f64]> {
    if dynamic {
        (0..band_count)
            .map(|b| &inputs[n + b * n..n + (b + 1) * n])
            .collect()
    } else {
        defaults.iter().map(Vec::as_slice).collect()
    }
}

fn build_ports(
    surface_names: &[&str],
    dynamic_emissivities: bool,
    spectral_band_count: Option<usize>,
) -> Result<Vec<PortSpec>, ConductionError> {
    let n = surface_names.len();
    let mut ports = Vec::with_capacity(n + usize::from(dynamic_emissivities));
    for &name in surface_names {
        let id = StableId::new(name)
            .map_err(|error| config_err(format!("surface port `{name}`: {error:?}")))?;
        let spec = PortSpec::heat(id, PortRole::EffortIn)
            .map_err(|error| config_err(format!("surface port `{name}`: {error:?}")))?;
        ports.push(spec);
    }
    if dynamic_emissivities {
        let (port_name, width) = match spectral_band_count {
            None => ("emissivities", n),
            Some(b) => ("band_emissivities", b * n),
        };
        let id = StableId::new(port_name)
            .map_err(|error| config_err(format!("signal port `{port_name}`: {error:?}")))?;
        let nz = NonZeroUsize::new(width)
            .ok_or_else(|| config_err("dynamic emissivity width must be positive".to_string()))?;
        ports.push(PortSpec::signal_in(id, nz));
    }
    Ok(ports)
}

fn validate_surface_names(n: usize, surface_names: &[&str]) -> Result<(), ConductionError> {
    if surface_names.len() != n {
        return Err(config_err(format!(
            "supplied {} surface names for {n}-surface view-factor matrix",
            surface_names.len()
        )));
    }
    for (i, &name) in surface_names.iter().enumerate() {
        if name.trim().is_empty() {
            return Err(config_err(format!("surface name at index {i} is empty")));
        }
        if surface_names[..i].contains(&name) {
            return Err(config_err(format!("duplicate surface port name `{name}`")));
        }
    }
    Ok(())
}

fn validate_spectral_setup(
    n: usize,
    bands: &[BlackbodyBand],
    band_emissivities: &[Vec<f64>],
) -> Result<(), ConductionError> {
    if bands.is_empty() || bands.len() > MAX_SURFACE_SPECTRAL_BANDS {
        return Err(config_err(format!(
            "spectral band count {} outside 1..={MAX_SURFACE_SPECTRAL_BANDS}",
            bands.len()
        )));
    }
    if band_emissivities.len() != bands.len() {
        return Err(config_err(format!(
            "supplied {} emissivity rows for {} spectral bands",
            band_emissivities.len(),
            bands.len()
        )));
    }
    for (b, (band, row)) in bands.iter().zip(band_emissivities).enumerate() {
        if b > 0
            && bands[b - 1].upper_wavelength_m().to_bits() != band.lower_wavelength_m().to_bits()
        {
            return Err(config_err(format!(
                "spectral band {b} lower wavelength {} m != prior band upper wavelength {} m",
                band.lower_wavelength_m(),
                bands[b - 1].upper_wavelength_m()
            )));
        }
        validate_emissivity_slice(&format!("spectral-band-{b}"), n, row)?;
    }
    Ok(())
}

fn validate_emissivity_slice(
    context: &str,
    n: usize,
    emissivities: &[f64],
) -> Result<(), ConductionError> {
    if emissivities.len() != n {
        return Err(config_err(format!(
            "{context}: supplied {} emissivities for {n} surfaces",
            emissivities.len()
        )));
    }
    for (i, &eps) in emissivities.iter().enumerate() {
        validate_emissivity(&format!("{context}[{i}]"), eps)?;
    }
    Ok(())
}

fn validate_emissivity(field: &str, eps: f64) -> Result<(), ConductionError> {
    if eps.is_finite() && eps > 0.0 && eps <= 1.0 {
        Ok(())
    } else {
        Err(config_err(format!(
            "emissivity `{field}` must lie in (0, 1], got {eps}"
        )))
    }
}

fn require_pos(field: &'static str, value: f64) -> Result<(), ConductionError> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(config_err(format!(
            "`{field}` must be finite and > 0, got {value}"
        )))
    }
}

fn config_err(what: String) -> ConductionError {
    ConductionError::Config {
        parameter: "enclosure radiosity",
        what,
    }
}

fn canonical_f64_word(value: f64) -> u64 {
    if value.to_bits() == (-0.0_f64).to_bits() {
        0.0_f64.to_bits()
    } else {
        value.to_bits()
    }
}
