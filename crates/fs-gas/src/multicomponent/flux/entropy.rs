//! Entropy-conjugate inviscid fluxes for the original ideal-mixture calorics.
//!
//! With mathematical entropy eta=-S, beta=1/T and r_i=R/M_i, the entropy
//! variables in the ORIGINAL species-referenced energy chart are
//!   v_i=(h_i,ref/T-s_i)/M_i-beta*u^2/2, v_m=beta*u, v_E=-beta,
//! and the entropy potential is psi=u*sum_i(r_i*rho_i).
//! Here s_i is the molar partial-species entropy, including ideal mixing.
//!
//! For phi_i=beta*u_i,ref-s_i^0+R*ln(T), d(phi_i)/d(beta)=u_i,ref.
//! The divided ORIGINAL internal energy e_i#=Delta(phi_i)/(M_i*Delta beta)
//! therefore replaces the constant-Cv reciprocal logarithmic-temperature mean.
//! The flux uses
//!   F_i=rho_i^log*ubar,
//!   F_m=ubar*sum(F_i)+sum(r_i*rhobar_i)/betabar,
//!   F_E=sum(e_i#*F_i)+(u_left*u_right/2)*sum(F_i)+ubar*p#.
//! Product jump identities give Delta(v).F_ec=Delta(psi) in exact arithmetic.
//! The public receipt retains the actual source-interval and rounded-flux defect.
//!
//! F_es=F_ec-alpha*Delta(q)/2 uses the original endpoint acoustic speeds.
//! Convexity of -S on the admitted common-positive caloric/species domain gives
//! the semidiscrete numerical contribution alpha*Delta(v).Delta(q)/2 >= 0.
//! This is not molecular heating, a positivity timestep theorem, an entropy
//! proof for reconstruction/time integration, or a pressure-equilibrium cure
//! for moving material contacts. Actual time-step admission remains necessary.
//!
//! Calorically perfect multicomponent construction and limitations:
//! Gouasmi, Duraisamy and Murman, https://arxiv.org/abs/1904.00972,
//! Sections 2 and 3. The source-interval divided energy above is derived here
//! for the admitted temperature-dependent, piecewise caloric model.

mod boundary;
pub(in crate::multicomponent) use boundary::ExteriorEntropyEffort;

use super::{
    Cell, Error, Face, FaceFlux, MAX_COMPONENTS, MixtureGas, Primitive, physical, poll, positive,
};
use crate::multicomponent::wall::log_ratio;
use fs_math::dd::Dd;
use fs_qty::Temperature;
use fs_thermochem::UNIVERSAL_GAS_CONSTANT_J_PER_MOL_K as R;

/// Actual entropy contractions of one oriented inviscid numerical face.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EntropyFaceReport {
    /// Maximum original endpoint |u|+c [m/s]; not a nonlinear positivity bound.
    pub signal_speed: f64,
    /// Delta(psi)-Delta(v).F_ec [W/(m² K)], using the actual original-source
    /// intervals and rounded conservative flux. Signed; never clamped to zero.
    pub entropy_conservative_residual_w_m2_k: f64,
    /// alpha*Delta(v).Delta(q)/2 [W/(m² K)] for the dissipative choice;
    /// zero for the conservative choice. This is numerical entropy production,
    /// not an independent physical heat source. Floating-point sign is retained.
    pub dissipation_entropy_w_m2_k: f64,
    /// Delta(psi)-Delta(v).F_output [W/(m² K)] on the actual returned flux.
    /// Its small difference from the sum above exposes final flux rounding.
    pub entropy_production_w_m2_k: f64,
}

/// Signed entropy defect of one ordered, area-integrated Euler flux pair.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quasi1dEntropyFaceReport {
    /// Maximum original endpoint `|u|+c` [m/s].
    pub signal_speed: f64,
    /// `A_r psi_r - A_l psi_l - (v_r·F_rl - v_l·F_lr)` [W/K].
    pub entropy_conservative_residual_w_k: f64,
}

/// Conservative and primitive components admitted by a single caloric owner.
///
/// Reuse a state through every volume pair in the same residual evaluation.
#[derive(Clone, Copy)]
pub struct PreparedEntropyFluxState<'a> {
    owner: &'a MixtureGas,
    components: [f64; MAX_COMPONENTS],
    primitive: Primitive,
    inverse_temperature: Dd,
}

fn check_volume_outputs(
    m: usize,
    areas_m2: [f64; 2],
    left_flux: &[f64],
    right_flux: &[f64],
) -> Result<(), Error> {
    if left_flux.len() != m || right_flux.len() != m || !areas_m2.into_iter().all(positive) {
        return Err(Error::Invalid(
            "quasi-1D entropy face area or output dimension",
        ));
    }
    Ok(())
}

impl MixtureGas {
    /// Evaluate the source-derived entropy-conservative axial mixture flux.
    ///
    /// Output has species_count()+2 entries in the existing species mass,
    /// axial momentum and species-referenced energy order. The physical energy
    /// flux adds each original energy reference times its OWN species flux.
    /// Every active species must be positive on both traces; common absence
    /// is admitted. One-sided zeros refuse without seeding mass or selecting
    /// another flux. Successful face computation allocates no heap storage.
    ///
    /// The entropy identity is semidiscrete and subject to the signed residual
    /// in the report. No positivity, reconstruction or time-step theorem follows.
    /// This central flux alone has no shock dissipation.
    pub fn entropy_conservative_flux(
        &self,
        left: Cell<'_>,
        right: Cell<'_>,
        out: &mut [f64],
        cancelled: impl FnMut() -> bool,
    ) -> Result<EntropyFaceReport, Error> {
        self.entropy_flux::<false, false>(left, right, [1.0; 2], out, cancelled)
            .map(|(report, _)| report)
    }

    /// Evaluate the same source-conjugate flux with scalar acoustic dissipation.
    ///
    /// The subtraction alpha*(q_right-q_left)/2 uses one original |u|+c scale
    /// for ALL species, momentum and referenced energy. It introduces no second
    /// energy/heating source. The measured entropy production is numerical,
    /// with source and final-flux roundoff retained in the returned receipt.
    ///
    /// Common species support is required. The exact-arithmetic semidiscrete
    /// entropy inequality does not guarantee admissible finite-step states or
    /// constant pressure across moving contacts between different caloric laws.
    pub fn entropy_stable_flux(
        &self,
        left: Cell<'_>,
        right: Cell<'_>,
        out: &mut [f64],
        cancelled: impl FnMut() -> bool,
    ) -> Result<EntropyFaceReport, Error> {
        self.entropy_flux::<true, false>(left, right, [1.0; 2], out, cancelled)
            .map(|(report, _)| report)
    }

    /// Evaluate the two area-integrated volume fluxes for quasi-1-D Euler.
    ///
    /// Both outputs use the positive axial direction and the same species,
    /// momentum and referenced-energy order as [Self::entropy_conservative_flux].
    /// They share mass and energy transport. Momentum differs by the local
    /// area times the arithmetic pressure mean, which discretizes the
    /// momentum area source together with the flux divergence. The density
    /// and thermal energy means use the original caloric source.
    ///
    /// This is a semidiscrete volume pair for `A > 0`. Both output slices
    /// retain their previous values if admission or cancellation fails.
    pub fn quasi_1d_entropy_conservative_flux(
        &self,
        left: Cell<'_>,
        right: Cell<'_>,
        areas_m2: [f64; 2],
        left_flux: &mut [f64],
        right_flux: &mut [f64],
        cancelled: impl FnMut() -> bool,
    ) -> Result<Quasi1dEntropyFaceReport, Error> {
        let m = self.species_count() + 2;
        check_volume_outputs(m, areas_m2, left_flux, right_flux)?;
        let mut cancelled = cancelled;
        let left = self.prepare_entropy_flux_state(left, &mut cancelled)?;
        let right = self.prepare_entropy_flux_state(right, &mut cancelled)?;
        self.volume_pair(
            [&left, &right],
            areas_m2,
            left_flux,
            right_flux,
            &mut cancelled,
        )
    }

    /// Invert and pack one source state for repeated volume evaluations.
    pub fn prepare_entropy_flux_state(
        &self,
        state: Cell<'_>,
        cancelled: impl FnMut() -> bool,
    ) -> Result<PreparedEntropyFluxState<'_>, Error> {
        let primitive = self.primitive(state, cancelled)?;
        let n = self.species_count();
        let mut components = [0.0; MAX_COMPONENTS];
        components[..n].copy_from_slice(state.partial_densities);
        components[n] = state.momentum;
        components[n + 1] = state.energy;
        Ok(PreparedEntropyFluxState {
            owner: self,
            components,
            primitive,
            inverse_temperature: Dd::ONE / Dd::from_f64(primitive.temperature),
        })
    }

    /// Compute a physical diagonal with the same closure as the equal-state
    /// entropy-conservative flux, reusing its exact admitted EOS state.
    pub fn entropy_flux_diagonal(
        &self,
        state: &PreparedEntropyFluxState<'_>,
        out: &mut [f64],
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<EntropyFaceReport, Error> {
        if !core::ptr::eq(self, state.owner) {
            return Err(Error::Invalid("entropy flux state belongs to another gas"));
        }
        let q = &state.components[..self.species_count() + 2];
        self.interface_entropy_pair::<false, true, false>(
            q,
            state.primitive,
            q,
            state.primitive,
            None,
            [1.0; 2],
            out,
            &mut cancelled,
        )
        .map(|(report, _)| report)
    }

    /// Compute the original quasi-1-D volume flux with admitted endpoints.
    pub fn quasi_1d_entropy_conservative_flux_prepared(
        &self,
        states: [&PreparedEntropyFluxState<'_>; 2],
        areas_m2: [f64; 2],
        left_flux: &mut [f64],
        right_flux: &mut [f64],
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<Quasi1dEntropyFaceReport, Error> {
        if states.iter().any(|state| !core::ptr::eq(self, state.owner)) {
            return Err(Error::Invalid("entropy flux state belongs to another gas"));
        }
        check_volume_outputs(self.species_count() + 2, areas_m2, left_flux, right_flux)?;
        self.volume_pair(states, areas_m2, left_flux, right_flux, &mut cancelled)
    }

    fn volume_pair(
        &self,
        [left, right]: [&PreparedEntropyFluxState<'_>; 2],
        areas_m2: [f64; 2],
        left_flux: &mut [f64],
        right_flux: &mut [f64],
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<Quasi1dEntropyFaceReport, Error> {
        let n = self.species_count();
        let m = n + 2;
        let mut flux = [0.0; MAX_COMPONENTS];
        let (report, right_momentum) = self.interface_entropy_pair::<false, true, true>(
            &left.components[..m],
            left.primitive,
            &right.components[..m],
            right.primitive,
            Some([left.inverse_temperature, right.inverse_temperature]),
            areas_m2,
            &mut flux[..m],
            cancelled,
        )?;
        left_flux.copy_from_slice(&flux[..m]);
        flux[n] = right_momentum;
        right_flux.copy_from_slice(&flux[..m]);
        Ok(Quasi1dEntropyFaceReport {
            signal_speed: report.signal_speed,
            entropy_conservative_residual_w_k: report.entropy_conservative_residual_w_m2_k,
        })
    }

    fn entropy_flux<const DISSIPATIVE: bool, const AREA: bool>(
        &self,
        left: Cell<'_>,
        right: Cell<'_>,
        areas: [f64; 2],
        out: &mut [f64],
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<(EntropyFaceReport, f64), Error> {
        poll(&mut cancelled)?;
        let n = self.species_count();
        let m = n + 2;
        if out.len() != m {
            return Err(Error::Invalid("entropy mixture face output dimension"));
        }
        let pl = self.primitive(left, &mut cancelled)?;
        let pr = self.primitive(right, &mut cancelled)?;
        let mut ql = [0.0; MAX_COMPONENTS];
        let mut qr = [0.0; MAX_COMPONENTS];
        ql[..n].copy_from_slice(left.partial_densities);
        qr[..n].copy_from_slice(right.partial_densities);
        ql[n] = left.momentum;
        qr[n] = right.momentum;
        ql[n + 1] = left.energy;
        qr[n + 1] = right.energy;
        self.interface_entropy_pair::<DISSIPATIVE, true, AREA>(
            &ql[..m],
            pl,
            &qr[..m],
            pr,
            None,
            areas,
            out,
            &mut cancelled,
        )
    }

    /// Native first-order owner already admitted these exact source states.
    /// Skip repeated EOS inversion and diagnostic contractions on its hot path;
    /// actual time-step entropy admission remains with the original integrator.
    pub(in crate::multicomponent) fn interface_entropy(
        &self,
        left: &[f64],
        pl: Primitive,
        right: &[f64],
        pr: Primitive,
        out: &mut [f64],
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<Face, Error> {
        let (report, _) = self.interface_entropy_pair::<true, false, false>(
            left, pl, right, pr, None, [1.0; 2], out, cancelled,
        )?;
        Ok(FaceFlux {
            signal_speed: report.signal_speed,
            used_hll_fallback: false,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn interface_entropy_pair<const DISSIPATIVE: bool, const AUDIT: bool, const AREA: bool>(
        &self,
        left: &[f64],
        pl: Primitive,
        right: &[f64],
        pr: Primitive,
        inverse_temperatures: Option<[Dd; 2]>,
        areas: [f64; 2],
        out: &mut [f64],
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<(EntropyFaceReport, f64), Error> {
        poll(cancelled)?;
        let n = self.species_count();
        let m = n + 2;
        if left.len() != m || right.len() != m || out.len() != m {
            return Err(Error::Invalid("entropy mixture face dimensions"));
        }
        let speed = (pl.velocity.abs() + pl.sound_speed).max(pr.velocity.abs() + pr.sound_speed);
        if !positive(speed) || !positive(pl.temperature) || !positive(pr.temperature) {
            return Err(Error::Invalid(
                "entropy mixture face state or acoustic scale",
            ));
        }
        for k in 0..n {
            if (left[k] == 0.0) != (right[k] == 0.0) {
                return Err(Error::Invalid(
                    "entropy mixture flux requires common positive species support",
                ));
            }
        }
        let mut report = EntropyFaceReport {
            signal_speed: speed,
            ..EntropyFaceReport::default()
        };
        if left == right && pl == pr && (!AREA || areas[0] == areas[1]) {
            // The authoritative conservative state has already been rounded.
            // Preserve its exact physical flux rather than reconstructing it
            // from source intervals and introducing a uniform-flow defect.
            physical(left, pl, out, n, n + 1);
            if AREA {
                for component in &mut *out {
                    *component *= areas[0];
                }
            }
            check_flux(out)?;
            poll(cancelled)?;
            return Ok((report, out[n]));
        }

        let half = Dd::from_f64(0.5);
        let tl = Dd::from_f64(pl.temperature);
        let tr = Dd::from_f64(pr.temperature);
        let [beta_l, beta_r] = inverse_temperatures.unwrap_or_else(|| [Dd::ONE / tl, Dd::ONE / tr]);
        let beta_bar = half * beta_l + half * beta_r;
        finite(beta_bar)?;
        // Form the original temperature jump BEFORE reciprocal subtraction.
        // Divide by the larger temperature first to avoid a large intermediate.
        let delta_beta = if pl.temperature == pr.temperature {
            Dd::ZERO
        } else if pr.temperature > pl.temperature {
            -((tr - tl) / tr) / tl
        } else {
            -((tr - tl) / tl) / tr
        };
        if pl.temperature != pr.temperature && finite(delta_beta)? == 0.0 {
            return Err(Error::Invalid("unrepresentable inverse-temperature jump"));
        }
        let ul = Dd::from_f64(pl.velocity);
        let ur = Dd::from_f64(pr.velocity);
        let ubar = half * ul + half * ur;
        let delta_u = ur - ul;
        let [al, ar] = areas.map(Dd::from_f64);
        let (wl, wr) = if AREA { (al * ul, ar * ur) } else { (ul, ur) };
        let advective = if AREA { half * wl + half * wr } else { ubar };
        let kinetic_jump = if AUDIT {
            half * (beta_r * ur * ur - beta_l * ul * ul)
        } else {
            Dd::ZERO
        };
        let sampled = Temperature::new(0.5 * pl.temperature + 0.5 * pr.temperature);
        let initial = Temperature::new(pl.temperature);
        let final_t = Temperature::new(pr.temperature);
        let minimum = Temperature::new(self.domain().minimum_temperature);
        let log_t = Dd::from_f64(log_ratio(pr.temperature, pl.temperature));
        let mut entropies = [Dd::ZERO; MAX_COMPONENTS];
        let mut mass_flux = Dd::ZERO;
        let mut energy_flux = Dd::ZERO;
        let mut gas_density_mean = Dd::ZERO;
        let mut gas_density_jump = Dd::ZERO;

        for (k, model) in self.source().models().iter().enumerate() {
            poll(cancelled)?;
            if left[k] == 0.0 {
                out[k] = 0.0;
                continue;
            }
            let mass = Dd::from_f64(model.molar_mass().value());
            let r = self
                .entropy_gas_constant(k)
                .unwrap_or_else(|| Dd::from_f64(R) / mass);
            let log_density = Dd::from_f64(log_ratio(right[k], left[k]));
            let density_mean = logarithmic_mean(left[k], right[k], log_density)?;
            out[k] = finite(density_mean * advective)?;
            let actual_flux = Dd::from_f64(out[k]);
            mass_flux = mass_flux + actual_flux;
            let e_sample = Dd::from_f64(
                model
                    .molar_internal_energy_change(minimum, sampled)?
                    .value(),
            );
            let relative = if pl.temperature == pr.temperature {
                Dd::ZERO
            } else {
                Dd::from_f64(
                    model
                        .molar_internal_energy_change(sampled, final_t)?
                        .value(),
                ) / tr
                    - Dd::from_f64(
                        model
                            .molar_internal_energy_change(sampled, initial)?
                            .value(),
                    ) / tl
                    - Dd::from_f64(model.molar_entropy_change(initial, final_t)?.value())
                    + Dd::from_f64(R) * log_t
            };
            let divided_energy = if pl.temperature == pr.temperature {
                e_sample
            } else {
                e_sample + relative / delta_beta
            };
            finite(divided_energy)?;
            energy_flux = energy_flux + divided_energy * (actual_flux / mass);
            let rho_l = Dd::from_f64(left[k]);
            let rho_r = Dd::from_f64(right[k]);
            gas_density_mean = gas_density_mean + r * (half * rho_l + half * rho_r);
            if AUDIT {
                gas_density_jump = gas_density_jump + r * (rho_r - rho_l);
                // Use the actual source interval, not the inferred exact-
                // arithmetic identity divided_energy*delta_beta.
                let caloric_jump = e_sample * delta_beta + relative;
                entropies[k] = caloric_jump / mass + r * log_density - kinetic_jump;
                finite(entropies[k])?;
            }
        }
        let advective_momentum = ubar * mass_flux;
        let (right_momentum, pressure_work) = if AREA {
            // Chan et al., arXiv:2307.12089, Eq. (7). The pressure work
            // uses the cross mean of p and Au. The source calorics enter
            // through the entropy-conjugate divided energy above.
            let (pl, pr) = (Dd::from_f64(pl.pressure), Dd::from_f64(pr.pressure));
            let pressure = half * pl + half * pr;
            out[n] = finite(advective_momentum + al * pressure)?;
            (
                finite(advective_momentum + ar * pressure)?,
                (half * pl) * wr + (half * pr) * wl,
            )
        } else {
            let pressure = gas_density_mean / beta_bar;
            out[n] = finite(advective_momentum + pressure)?;
            (out[n], ubar * pressure)
        };
        // This product order avoids squaring a large admitted velocity before
        // it is multiplied by a small mass flux.
        out[n + 1] = finite(energy_flux + (half * ul) * (ur * mass_flux) + pressure_work)?;
        check_flux(out)?;

        let mut potential_jump = Dd::ZERO;
        if AUDIT {
            entropies[n] = beta_r * ur - beta_l * ul;
            entropies[n + 1] = -delta_beta;
            let transport_jump = if AREA { wr - wl } else { delta_u };
            potential_jump = advective * gas_density_jump + transport_jump * gas_density_mean;
            let mut contraction = Dd::ZERO;
            for k in 0..m {
                contraction = contraction + entropies[k] * Dd::from_f64(out[k]);
            }
            if AREA {
                contraction = contraction
                    + (beta_r * ur) * (Dd::from_f64(right_momentum) - Dd::from_f64(out[n]));
            }
            report.entropy_conservative_residual_w_m2_k = finite(potential_jump - contraction)?;
        }
        if DISSIPATIVE {
            let scale = half * Dd::from_f64(speed);
            let mut contribution = Dd::ZERO;
            for k in 0..m {
                let jump = Dd::from_f64(right[k]) - Dd::from_f64(left[k]);
                if AUDIT {
                    contribution = contribution + entropies[k] * jump;
                }
                out[k] = finite(Dd::from_f64(out[k]) - scale * jump)?;
            }
            if AUDIT {
                report.dissipation_entropy_w_m2_k = finite(scale * contribution)?;
            }
        }
        if AUDIT && AREA {
            report.entropy_production_w_m2_k = report.entropy_conservative_residual_w_m2_k;
        } else if AUDIT {
            let mut contraction = Dd::ZERO;
            for k in 0..m {
                contraction = contraction + entropies[k] * Dd::from_f64(out[k]);
            }
            report.entropy_production_w_m2_k = finite(potential_jump - contraction)?;
        }
        poll(cancelled)?;
        Ok((report, right_momentum))
    }
}

// Both arguments are strictly positive original partial densities. The original
// logarithm preserves weak jumps and is also used in the entropy contraction.
fn logarithmic_mean(left: f64, right: f64, logarithm: Dd) -> Result<Dd, Error> {
    if left == right {
        return Ok(Dd::from_f64(left));
    }
    let mean = (Dd::from_f64(right) - Dd::from_f64(left)) / logarithm;
    if !positive(finite(mean)?) {
        return Err(Error::Invalid("unrepresentable logarithmic species mean"));
    }
    Ok(mean)
}

fn finite(value: Dd) -> Result<f64, Error> {
    let result = value.to_f64();
    if value.hi.is_finite() && value.lo.is_finite() && result.is_finite() {
        Ok(result)
    } else {
        Err(Error::Invalid(
            "non-finite entropy mixture flux or contraction",
        ))
    }
}

fn check_flux(out: &[f64]) -> Result<(), Error> {
    if out.iter().all(|x| x.is_finite()) {
        Ok(())
    } else {
        Err(Error::Invalid("non-finite entropy mixture flux"))
    }
}

#[cfg(test)]
mod tests;
