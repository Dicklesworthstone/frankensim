//! Passive time-domain porous wall lining for [`super::CavityCoupling`].
//!
//! Composes the existing rigid-frame JCA(L) diffusive realization
//! ([`fs_material::porous::diffusive::PorousDiffusive`]) on a staggered 1-D
//! rigid-backed slab for each orthogonal wall-pressure channel of the cavity
//! basis. No porous constitutive equation is reimplemented and no parameter is
//! fitted to acoustic targets.
//!
//! Each channel couples to cavity pressure energy coordinates `y` through the
//! exact skew-symmetric port `y' = ... + gamma * u_0`, `u_0' = -gamma^T y ...`,
//! where `gamma_alpha = sqrt(lambda_alpha / L_0) * U_{.,alpha}` comes from the
//! eigendecomposition of the energy-weighted wall Gram matrix
//! `W_{jk} = sqrt(A_j A_k) integral_W psi_j psi_k dA`.
//!
//! Advancing `(y, u, q, w, z)` with exact implicit midpoint over half-step `tau`
//! eliminates every viscous and thermal Foster arm analytically into positive
//! effective resistances, then solves each `2K` skew-tridiagonal slab and the
//! `M x M` SPD cavity Schur complement without runtime allocation. By the
//! port-Hamiltonian identity `E(x_{n+1}) - E(x_n) = -tau x_mid^T R x_mid <= 0`,
//! the lining is unconditionally passive on every step and leaves DC uniform
//! compression sealed (`v_K = 0` at the rigid backing).

use super::{ImpactError, MAX_CAVITY_PRESSURE_MODES, invalid};
use fs_la::eigen::jacobi_eigh;
use fs_la::factor::{Cholesky, cholesky};
use fs_material::porous::diffusive::PorousDiffusive;
use fs_math::c64::C64;

/// Default spatial slices through a rigid-backed porous lining layer.
pub const DEFAULT_LINING_SLICES: usize = 16;
/// Upper bound on spatial slices per wall channel.
pub const MAX_LINING_SLICES: usize = 32;

/// Cold-validated porous lining description bound to one cavity pressure basis.
#[derive(Debug, Clone)]
pub struct CavityWallLining {
    diffusive: PorousDiffusive,
    thickness_m: f64,
    slices: usize,
    cavity_modes: usize,
    wall_gram: Vec<f64>,
}

impl CavityWallLining {
    /// Admit a rigid-backed porous lining over a symmetric PSD wall Gram matrix
    /// `wall_gram[j * cavity_modes + k] = integral_W psi_j(x) psi_k(x) dA`.
    pub fn new(
        diffusive: PorousDiffusive,
        thickness_m: f64,
        slices: usize,
        wall_gram: Vec<f64>,
        cavity_modes: usize,
    ) -> Result<Self, ImpactError> {
        if !(1..=MAX_CAVITY_PRESSURE_MODES).contains(&cavity_modes)
            || !(1..=MAX_LINING_SLICES).contains(&slices)
            || !thickness_m.is_finite()
            || thickness_m <= 0.0
            || wall_gram.len() != cavity_modes.saturating_mul(cavity_modes)
            || wall_gram.iter().any(|v| !v.is_finite())
        {
            return Err(invalid(
                "cavity wall lining requires positive thickness, bounded slices and finite wall Gram matrix",
            ));
        }
        let mut scale = 0.0_f64;
        for &v in &wall_gram {
            scale = scale.max(v.abs());
        }
        if scale == 0.0 {
            return Err(invalid("cavity wall lining requires positive lined wall area"));
        }
        let mut sym = vec![0.0; wall_gram.len()];
        for i in 0..cavity_modes {
            sym[i * cavity_modes + i] = wall_gram[i * cavity_modes + i];
            for j in (i + 1)..cavity_modes {
                let a = wall_gram[i * cavity_modes + j];
                let b = wall_gram[j * cavity_modes + i];
                if (a - b).abs() > 1e-12 * scale {
                    return Err(invalid("cavity wall Gram matrix must be symmetric"));
                }
                let avg = 0.5 * (a + b);
                sym[i * cavity_modes + j] = avg;
                sym[j * cavity_modes + i] = avg;
            }
        }
        let (evals, _) = jacobi_eigh(&sym, cavity_modes);
        let max_eig = evals.iter().copied().fold(0.0_f64, f64::max);
        if !max_eig.is_finite()
            || max_eig <= 0.0
            || evals.iter().any(|&e| !e.is_finite() || e < -1e-11 * max_eig)
        {
            return Err(invalid(
                "cavity wall Gram matrix must be positive semidefinite",
            ));
        }
        Ok(Self {
            diffusive,
            thickness_m,
            slices,
            cavity_modes,
            wall_gram: sym,
        })
    }

    #[must_use]
    pub const fn diffusive(&self) -> &PorousDiffusive {
        &self.diffusive
    }

    #[must_use]
    pub const fn thickness_m(&self) -> f64 {
        self.thickness_m
    }

    #[must_use]
    pub const fn slices(&self) -> usize {
        self.slices
    }

    #[must_use]
    pub const fn cavity_modes(&self) -> usize {
        self.cavity_modes
    }

    #[must_use]
    pub fn wall_gram(&self) -> &[f64] {
        &self.wall_gram
    }

    /// Exact continuous-time surface admittance `Y_slab(i omega) = v_0 / p_wall`
    /// [m/(Pa s)] in `exp(+i omega t)` convention of this staggered rigid-backed
    /// `PorousDiffusive` slab. Used to verify agreement with
    /// `1 / PorousFluidLaw::surface_impedance_rigid(thickness_m)`.
    pub fn slab_surface_admittance(&self, omega_rad_s: f64) -> Result<C64, ImpactError> {
        let (norm_z, norm_y) = self
            .diffusive
            .normalized_response(omega_rad_s)
            .map_err(|e| ImpactError::Owner(e.to_string()))?;
        let h = self.thickness_m / self.slices as f64;
        let z_cell = norm_z.scale(self.diffusive.density_infinite_kg_m3() * h);
        let y_cell = norm_y.scale(h / self.diffusive.bulk_infinite_pa());
        // Fold from the rigid backing (v_K = 0) to the cavity face (z = 0):
        // Cell k has shunt admittance y_cell to p_k; interior face k has series
        // impedance z_cell; cavity face 0 has half-cell series impedance 0.5*z_cell.
        let mut y_in = C64::ZERO;
        for slice in (0..self.slices).rev() {
            let y_node = y_cell + y_in;
            let z_series = if slice == 0 {
                z_cell.scale(0.5)
            } else {
                z_cell
            };
            let z_total = z_series + C64::ONE / y_node;
            y_in = C64::ONE / z_total;
        }
        if !y_in.re.is_finite() || !y_in.im.is_finite() || y_in.re < 0.0 {
            return Err(invalid("porous slab admittance is nonfinite or active"));
        }
        Ok(y_in)
    }
}

#[derive(Debug, Clone)]
struct ArmFactor {
    a_old: f64,
    a_in: f64,
    a_rhs: f64,
}

#[derive(Debug, Clone)]
struct ChannelState {
    u: Vec<f64>,
    q: Vec<f64>,
    w: Vec<f64>,
    z: Vec<f64>,
}

impl ChannelState {
    fn zeros(slices: usize, viscous: usize, thermal: usize) -> Self {
        Self {
            u: vec![0.0; slices],
            q: vec![0.0; slices],
            w: vec![0.0; slices * viscous],
            z: vec![0.0; slices * thermal],
        }
    }

    fn copy_from(&mut self, other: &Self) {
        self.u.copy_from_slice(&other.u);
        self.q.copy_from_slice(&other.q);
        self.w.copy_from_slice(&other.w);
        self.z.copy_from_slice(&other.z);
    }

    fn energy(&self) -> f64 {
        self.u
            .iter()
            .chain(&self.q)
            .chain(&self.w)
            .chain(&self.z)
            .map(|x| 0.5 * x * x)
            .sum()
    }
}

/// Prepared allocation-free implicit-midpoint stepper for a cavity wall lining.
#[derive(Debug)]
pub(crate) struct PreparedWallLining {
    modes: usize,
    slices: usize,
    alpha_tau: f64,
    /// `channels` vectors of length `modes`: `gamma[c * modes + j]`.
    gammas: Vec<f64>,
    channels: usize,
    viscous_arms: Vec<ArmFactor>,
    thermal_arms: Vec<ArmFactor>,
    /// Skew-tridiagonal superdiagonal entries (length `2 * slices - 1`).
    sup: Vec<f64>,
    /// Bottom-up elimination pivots (length `2 * slices`, strictly positive).
    piv: Vec<f64>,
    /// Elimination multipliers `sup[k] / piv[k + 1]` (length `2 * slices - 1`).
    ratio: Vec<f64>,
    /// Pre-factored `modes x modes` SPD Schur matrix `alpha_tau * I + (1/piv[0]) * sum gamma gamma^T`.
    schur: Cholesky,
    state: Vec<ChannelState>,
    saved: Vec<ChannelState>,
    trial: Vec<ChannelState>,
    /// Per-channel reduced RHS `b_eff[c * 2K + k]` (preallocated).
    b_eff: Vec<f64>,
    /// Cavity midpoint scratch (length `modes`).
    y_mid: Vec<f64>,
    /// Cavity trial scratch (length `modes`).
    y_trial: Vec<f64>,
    /// Slab midpoint scratch (length `2 * slices`).
    x_mid: Vec<f64>,
}

impl PreparedWallLining {
    pub(crate) fn new(
        lining: &CavityWallLining,
        root_a: &[f64],
        half_dt_s: f64,
    ) -> Result<Self, ImpactError> {
        let modes = root_a.len();
        if modes != lining.cavity_modes || !half_dt_s.is_finite() || half_dt_s <= 0.0 {
            return Err(invalid("cavity wall lining basis or time step mismatch"));
        }
        let slices = lining.slices;
        let h = lining.thickness_m / slices as f64;
        let diff = &lining.diffusive;
        let rho_inf = diff.density_infinite_kg_m3();
        let k_inf = diff.bulk_infinite_pa();
        let d_0 = diff.series_drag_per_s();
        let l_full = rho_inf * h;
        let l_0 = 0.5 * l_full;
        let c_cell = h / k_inf;
        let c_0 = (l_0 * c_cell).sqrt().recip();
        let c_int = (l_full * c_cell).sqrt().recip();
        let alpha_tau = 2.0 / half_dt_s;
        if [h, l_full, l_0, c_cell, c_0, c_int, alpha_tau]
            .iter()
            .any(|v| !v.is_finite() || *v <= 0.0)
        {
            return Err(invalid("cavity wall lining cell scales overflowed"));
        }

        // Energy-weighted wall Gram matrix W_e[j,k] = root_a[j] * root_a[k] * wall_gram[j,k].
        let mut w_e = vec![0.0; modes * modes];
        for i in 0..modes {
            for j in 0..modes {
                let value = root_a[i] * root_a[j] * lining.wall_gram[i * modes + j];
                if !value.is_finite() {
                    return Err(invalid("cavity wall lining energy weighting overflowed"));
                }
                w_e[i * modes + j] = value;
            }
        }
        let (evals, evecs) = jacobi_eigh(&w_e, modes);
        let max_eig = evals.iter().copied().fold(0.0_f64, f64::max);
        if !max_eig.is_finite() || max_eig <= 0.0 {
            return Err(invalid("cavity wall lining has zero coupled wall area"));
        }
        let threshold = 1e-14 * max_eig;
        let mut gammas = Vec::new();
        let mut channels = 0usize;
        for (col, &lambda) in evals.iter().enumerate() {
            if lambda <= threshold {
                continue;
            }
            let scale = (lambda / l_0).sqrt();
            if !scale.is_finite() || scale <= 0.0 {
                return Err(invalid("cavity wall lining channel coupling overflowed"));
            }
            for row in 0..modes {
                // jacobi_eigh stores eigenvectors as columns of a row-major n x n matrix.
                gammas.push(scale * evecs[row * modes + col]);
            }
            channels += 1;
        }
        if channels == 0 {
            return Err(invalid("cavity wall lining has no active pressure channels"));
        }

        // Exact analytical elimination of viscous and thermal Foster arms.
        let mut d_u = alpha_tau + d_0;
        let mut viscous_arms = Vec::with_capacity(diff.series_terms().len());
        for term in diff.series_terms() {
            let denom = alpha_tau + term.rate_per_s;
            let a_old = alpha_tau / denom;
            let a_in = (term.gain_per_s * term.rate_per_s).sqrt() / denom;
            let a_rhs = alpha_tau * a_in;
            d_u += term.gain_per_s * a_old;
            viscous_arms.push(ArmFactor { a_old, a_in, a_rhs });
        }
        let mut d_q = alpha_tau;
        let mut thermal_arms = Vec::with_capacity(diff.shunt_terms().len());
        for term in diff.shunt_terms() {
            let denom = alpha_tau + term.rate_per_s;
            let a_old = alpha_tau / denom;
            let a_in = (term.gain_per_s * term.rate_per_s).sqrt() / denom;
            let a_rhs = alpha_tau * a_in;
            d_q += term.gain_per_s * a_old;
            thermal_arms.push(ArmFactor { a_old, a_in, a_rhs });
        }

        let n2 = 2 * slices;
        let mut sup = vec![0.0; n2 - 1];
        for k in 0..(n2 - 1) {
            sup[k] = if k == 0 { c_0 } else { c_int };
        }
        let mut piv = vec![0.0; n2];
        let mut ratio = vec![0.0; n2 - 1];
        piv[n2 - 1] = d_q;
        for k in (0..(n2 - 1)).rev() {
            let diag = if k % 2 == 0 { d_u } else { d_q };
            let r = sup[k] / piv[k + 1];
            ratio[k] = r;
            piv[k] = diag + sup[k] * r;
            if !piv[k].is_finite() || piv[k] <= 0.0 || !r.is_finite() {
                return Err(invalid("cavity wall lining tridiagonal pivot overflowed"));
            }
        }

        // Schur complement matrix A_y = alpha_tau * I + (1 / piv[0]) * sum_c gamma_c gamma_c^T.
        let mut a_y = vec![0.0; modes * modes];
        for i in 0..modes {
            a_y[i * modes + i] = alpha_tau;
        }
        let inv_piv0 = piv[0].recip();
        for c in 0..channels {
            let g = &gammas[c * modes..(c + 1) * modes];
            for i in 0..modes {
                for j in 0..modes {
                    a_y[i * modes + j] += inv_piv0 * g[i] * g[j];
                }
            }
        }
        if a_y.iter().any(|v| !v.is_finite()) {
            return Err(invalid("cavity wall lining Schur matrix overflowed"));
        }
        let schur = cholesky(&a_y, modes)
            .map_err(|_| invalid("cavity wall lining Schur matrix is not SPD"))?;

        let viscous_n = viscous_arms.len();
        let thermal_n = thermal_arms.len();
        let state = (0..channels)
            .map(|_| ChannelState::zeros(slices, viscous_n, thermal_n))
            .collect();
        let saved = (0..channels)
            .map(|_| ChannelState::zeros(slices, viscous_n, thermal_n))
            .collect();
        let trial = (0..channels)
            .map(|_| ChannelState::zeros(slices, viscous_n, thermal_n))
            .collect();

        Ok(Self {
            modes,
            slices,
            alpha_tau,
            gammas,
            channels,
            viscous_arms,
            thermal_arms,
            sup,
            piv,
            ratio,
            schur,
            state,
            saved,
            trial,
            b_eff: vec![0.0; channels * n2],
            y_mid: vec![0.0; modes],
            y_trial: vec![0.0; modes],
            x_mid: vec![0.0; n2],
        })
    }

    pub(crate) fn energy(&self) -> f64 {
        self.state.iter().map(ChannelState::energy).sum()
    }

    pub(crate) fn trial_energy(&self) -> f64 {
        self.trial.iter().map(ChannelState::energy).sum()
    }

    pub(crate) fn checkpoint(&mut self) {
        for (dst, src) in self.saved.iter_mut().zip(&self.state) {
            dst.copy_from(src);
        }
    }

    pub(crate) fn restore(&mut self) {
        for (dst, src) in self.state.iter_mut().zip(&self.saved) {
            dst.copy_from(src);
        }
    }

    pub(crate) fn commit_trial(&mut self) {
        for (dst, src) in self.state.iter_mut().zip(&self.trial) {
            dst.copy_from(src);
        }
    }

    /// Evaluate one exact implicit-midpoint half-step into `self.trial` and `y`.
    /// Leaves `self.state` untouched until [`Self::commit_trial`] is called.
    /// Returns exact signed energy loss [J] (always `>= -tolerance`).
    pub(crate) fn step_trial(&mut self, y: &mut [f64]) -> Result<f64, ImpactError> {
        let modes = self.modes;
        let slices = self.slices;
        let n2 = 2 * slices;
        let viscous_n = self.viscous_arms.len();
        let thermal_n = self.thermal_arms.len();
        let alpha_tau = self.alpha_tau;

        let before = y.iter().map(|v| 0.5 * v * v).sum::<f64>() + self.energy();

        // Build Schur RHS for y_mid: alpha_tau * y_old + (1 / piv[0]) * sum_c b_eff[c, 0] * gamma_c.
        for j in 0..modes {
            self.y_mid[j] = alpha_tau * y[j];
        }
        let inv_piv0 = self.piv[0].recip();

        for c in 0..self.channels {
            let st = &self.state[c];
            let b = &mut self.b_eff[c * n2..(c + 1) * n2];
            for i in 0..slices {
                let mut rhs_u = alpha_tau * st.u[i];
                let w_row = &st.w[i * viscous_n..(i + 1) * viscous_n];
                for (arm, &w_old) in self.viscous_arms.iter().zip(w_row) {
                    rhs_u += arm.a_rhs * w_old;
                }
                b[2 * i] = rhs_u;

                let mut rhs_q = alpha_tau * st.q[i];
                let z_row = &st.z[i * thermal_n..(i + 1) * thermal_n];
                for (arm, &z_old) in self.thermal_arms.iter().zip(z_row) {
                    rhs_q += arm.a_rhs * z_old;
                }
                b[2 * i + 1] = rhs_q;
            }
            // Bottom-up elimination of the skew-tridiagonal slab.
            for k in (0..(n2 - 1)).rev() {
                b[k] -= self.ratio[k] * b[k + 1];
            }
            let scale = inv_piv0 * b[0];
            let g = &self.gammas[c * modes..(c + 1) * modes];
            for j in 0..modes {
                self.y_mid[j] += scale * g[j];
            }
        }

        // Exact SPD Schur solve for y_mid.
        self.schur.solve(&mut self.y_mid);

        for j in 0..modes {
            self.y_trial[j] = 2.0 * self.y_mid[j] - y[j];
        }

        // Recover each slab channel midpoint and exact end state into self.trial.
        for c in 0..self.channels {
            let st = &self.state[c];
            let tr = &mut self.trial[c];
            let b = &self.b_eff[c * n2..(c + 1) * n2];
            let g = &self.gammas[c * modes..(c + 1) * modes];
            let mut coupling = 0.0;
            for j in 0..modes {
                coupling += g[j] * self.y_mid[j];
            }
            self.x_mid[0] = (b[0] - coupling) * inv_piv0;
            for k in 0..(n2 - 1) {
                self.x_mid[k + 1] = (b[k + 1] + self.sup[k] * self.x_mid[k]) / self.piv[k + 1];
            }
            for i in 0..slices {
                let u_mid = self.x_mid[2 * i];
                let q_mid = self.x_mid[2 * i + 1];
                tr.u[i] = 2.0 * u_mid - st.u[i];
                tr.q[i] = 2.0 * q_mid - st.q[i];

                let w_old_row = &st.w[i * viscous_n..(i + 1) * viscous_n];
                let w_new_row = &mut tr.w[i * viscous_n..(i + 1) * viscous_n];
                for ((arm, &w_old), w_new) in
                    self.viscous_arms.iter().zip(w_old_row).zip(w_new_row)
                {
                    let w_mid = arm.a_old * w_old + arm.a_in * u_mid;
                    *w_new = 2.0 * w_mid - w_old;
                }

                let z_old_row = &st.z[i * thermal_n..(i + 1) * thermal_n];
                let z_new_row = &mut tr.z[i * thermal_n..(i + 1) * thermal_n];
                for ((arm, &z_old), z_new) in
                    self.thermal_arms.iter().zip(z_old_row).zip(z_new_row)
                {
                    let z_mid = arm.a_old * z_old + arm.a_in * q_mid;
                    *z_new = 2.0 * z_mid - z_old;
                }
            }
        }

        let after = self.y_trial.iter().map(|v| 0.5 * v * v).sum::<f64>() + self.trial_energy();
        let tolerance = 256.0 * f64::EPSILON * (before + after);
        if !before.is_finite() || !after.is_finite() || !tolerance.is_finite() {
            return Err(invalid("cavity wall lining energy overflow"));
        }
        if after - before > tolerance {
            return Err(ImpactError::Energy {
                residual_j: after - before,
                tolerance_j: tolerance,
            });
        }
        y.copy_from_slice(&self.y_trial);
        Ok(before - after)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::plate::impact::cavity::CavityCoupling;
    use crate::vibroacoustic::{
        AcousticMedium, RectangularWalls, rectangular_cavity_modes, rectangular_cavity_wall_gram,
    };
    use fs_material::gas::{GasSpec, GasState};
    use fs_material::porous::{PorousAmbient, PorousCard, PorousFluidLaw};
    use fs_phs::PortExchangeBudget;

    fn air20() -> GasState {
        GasState::try_new(&GasSpec::dry_air_ussa1976(), 293.15, 101_325.0).unwrap()
    }

    #[test]
    fn staggered_porous_slab_matches_exact_jcal_surface_admittance() {
        let gas = air20();
        for (card, thickness_m) in [
            (PorousCard::pinta_fleece_foam02(), 0.05),
            (PorousCard::melamine_uf_nguyen2024(), 0.04),
            (PorousCard::basotect_foam02(), 0.06),
        ] {
            let law = PorousFluidLaw::try_new(card.clone(), PorousAmbient::air().eta).unwrap();
            let band = [
                core::f64::consts::TAU * card.valid_hz.0,
                core::f64::consts::TAU * card.valid_hz.1,
            ];
            let diffusive = PorousDiffusive::new(&law, &gas, 16, band, 1e-4).unwrap();
            let lining =
                CavityWallLining::new(diffusive, thickness_m, DEFAULT_LINING_SLICES, vec![1.0], 1)
                    .unwrap();
            let mut max_rel_complex = 0.0_f64;
            let mut max_rel_real = 0.0_f64;
            for i in 0..=24 {
                let frac = i as f64 / 24.0;
                let omega = band[0] * (band[1] / band[0]).powf(frac);
                let exact_z = law
                    .effective_fluid(&gas, omega)
                    .unwrap()
                    .surface_impedance_rigid(thickness_m)
                    .unwrap();
                let exact_y = C64::ONE / exact_z;
                let slab_y = lining.slab_surface_admittance(omega).unwrap();
                let rel_c = (slab_y - exact_y).abs() / exact_y.abs();
                let rel_r = (slab_y.re - exact_y.re).abs() / exact_y.re;
                max_rel_complex = max_rel_complex.max(rel_c);
                max_rel_real = max_rel_real.max(rel_r);
            }
            assert!(
                max_rel_complex < 0.025 && max_rel_real < 0.025,
                "{}: slab admittance drifted from exact JCA(L): complex={max_rel_complex:.4}, real={max_rel_real:.4}",
                card.name
            );
        }
    }

    #[test]
    fn wall_gram_matches_midpoint_quadrature_and_is_exact_psd() {
        let (lx, ly, lz, c0, count) = (1.3, 0.85, 0.28, 343.0, 6);
        let walls = RectangularWalls::all_rigid();
        let gram = rectangular_cavity_wall_gram(lx, ly, lz, c0, count, walls).unwrap();
        assert!((gram[0] - walls.area_m2(lx, ly, lz)).abs() < 1e-12);
        let (evals, _) = jacobi_eigh(&gram, count);
        let max_e = evals.iter().copied().fold(0.0_f64, f64::max);
        assert!(evals.iter().all(|&e| e >= -1e-12 * max_e));
        // Bottom-only check: diagonal of uniform mode = lx * ly.
        let bottom = rectangular_cavity_wall_gram(
            lx,
            ly,
            lz,
            c0,
            count,
            RectangularWalls {
                bottom: true,
                ..RectangularWalls::default()
            },
        )
        .unwrap();
        assert!((bottom[0] - lx * ly).abs() < 1e-12);
    }

    #[test]
    fn lining_is_strictly_passive_conserves_energy_and_seals_dc_compression() {
        let gas = air20();
        let medium = AcousticMedium {
            rho0: gas.density,
            c0: gas.sound_speed,
        };
        let (lx, ly, lz) = (1.2, 0.8, 0.28);
        let count = 5;
        let cavity = rectangular_cavity_modes(lx, ly, lz, medium, 0.0, count, &[[0.5, 0.4]]).unwrap();
        let card = PorousCard::pinta_fleece_foam02();
        let thickness_m = 0.05;
        let law = PorousFluidLaw::try_new(card.clone(), PorousAmbient::air().eta).unwrap();
        let band = [
            core::f64::consts::TAU * card.valid_hz.0,
            core::f64::consts::TAU * card.valid_hz.1,
        ];
        let diffusive = PorousDiffusive::new(&law, &gas, 16, band, 1e-4).unwrap();
        let gram = rectangular_cavity_wall_gram(
            lx,
            ly,
            lz,
            gas.sound_speed,
            count,
            RectangularWalls::all_rigid(),
        )
        .unwrap();
        let lining =
            CavityWallLining::new(diffusive, thickness_m, DEFAULT_LINING_SLICES, gram, count)
                .unwrap();

        let root_a: Vec<f64> = cavity
            .lambdas
            .iter()
            .map(|&lam| (gas.density * gas.sound_speed * gas.sound_speed / lam).sqrt())
            .collect();
        let mut prepared = PreparedWallLining::new(&lining, &root_a, 0.5 / 48_000.0).unwrap();

        // 1. Strict passivity over 1,000 pseudorandom initial impulses.
        let mut seed = 0x5EED_CAFE_1234_5678u64;
        let mut next_u = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) * 2.0 - 1.0
        };
        let mut y = vec![0.0; count];
        let mut total_loss = 0.0;
        for step in 0..1000 {
            if step % 50 == 0 {
                for v in &mut y {
                    *v += 1e-3 * next_u();
                }
            }
            let e_before = 0.5 * y.iter().map(|v| v * v).sum::<f64>() + prepared.energy();
            let loss = prepared.step_trial(&mut y).unwrap();
            prepared.commit_trial();
            let e_after = 0.5 * y.iter().map(|v| v * v).sum::<f64>() + prepared.energy();
            let tol = 256.0 * f64::EPSILON * (e_before + e_after + 1e-30);
            assert!(loss >= -tol, "step {step}: active lining gain {loss:e}");
            assert!(
                ((e_before - e_after) - loss).abs() <= tol,
                "step {step}: energy mismatch"
            );
            total_loss += loss;
        }
        assert!(total_loss > 1e-10, "lining must dissipate energy");

        // 2. Rigid-backed DC sealing: uniform mode only, zero structural motion.
        // Initial adiabatic compression settles isothermally into cavity + open pores
        // with NO DC leak: p_eq / p_0 = V_cav / (V_cav + gamma * phi * A_lined * d).
        let cav1 = rectangular_cavity_modes(lx, ly, lz, medium, 0.0, 1, &[[0.5, 0.4]]).unwrap();
        let bottom = RectangularWalls {
            bottom: true,
            ..RectangularWalls::default()
        };
        let gram1 =
            rectangular_cavity_wall_gram(lx, ly, lz, gas.sound_speed, 1, bottom).unwrap();
        let diff1 = PorousDiffusive::new(&law, &gas, 16, band, 1e-4).unwrap();
        let lin1 = CavityWallLining::new(diff1, thickness_m, DEFAULT_LINING_SLICES, gram1, 1)
            .unwrap();
        let ra1 = [(gas.density * gas.sound_speed * gas.sound_speed / cav1.lambdas[0]).sqrt()];
        let mut prep1 = PreparedWallLining::new(&lin1, &ra1, 1.0e-3).unwrap();
        let mut y1 = [1.0];
        for _ in 0..2000 {
            let loss = prep1.step_trial(&mut y1).unwrap();
            prep1.commit_trial();
            assert!(loss >= -1e-12);
        }
        let v_cav = lx * ly * lz;
        let v_pore = card.porosity * (lx * ly) * thickness_m;
        let expected_ratio = v_cav / (v_cav + gas.gamma * v_pore);
        assert!(
            (y1[0] - expected_ratio).abs() < 1e-3,
            "DC equilibrium ratio {:.6} vs analytic isothermal {:.6}",
            y1[0],
            expected_ratio
        );

        // 3. Exchange checkpoint / restore round-trips porous state bit-for-bit.
        let overlap = vec![0.1; count];
        let zeros = vec![0.0; count];
        let coupling = CavityCoupling::new(&cavity, 1, &overlap, &zeros)
            .unwrap()
            .attach_wall_lining(lining)
            .unwrap();
        assert!(coupling.dynamic_stiffness(440.0).is_err());
        assert!(coupling.impedance(440.0).is_err());
        let mut ex = coupling
            .prepare_exchange(
                48_000,
                PortExchangeBudget {
                    max_left: 4,
                    max_right: 8,
                    max_setup_terms: 1024,
                    maximum_dt_coupling: 0.25,
                },
            )
            .unwrap();
        let mut board = [0.05];
        for _ in 0..10 {
            ex.before(&mut board).unwrap();
            ex.after(&mut board).unwrap();
        }
        assert!(ex.lining_energy() > 0.0);
        ex.checkpoint();
        let saved_board = board;
        let saved_energy = ex.energy();
        let mut b1 = board;
        let loss1 = ex.before(&mut b1).unwrap() + ex.after(&mut b1).unwrap();
        ex.restore();
        assert_eq!(ex.energy().to_bits(), saved_energy.to_bits());
        let mut b2 = saved_board;
        let loss2 = ex.before(&mut b2).unwrap() + ex.after(&mut b2).unwrap();
        assert_eq!(b1[0].to_bits(), b2[0].to_bits());
        assert_eq!(loss1.to_bits(), loss2.to_bits());
    }
}
