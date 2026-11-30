//! Instance of `fs-thermal::diffusion::ScalarDiffusionOperator` (`DiffusionCarrier::Moisture`)
//! for [`MoistureSlab`].
//!
//! Boundary and source semantics follow `fs-thermal/CONTRACT.md`:
//! - Potential `u = M` (dry-basis moisture content, kg water / kg dry solid)
//! - Storage density `S(M) = rho_dry * M` [kg/m^3] (`StorageLaw::Linear`)
//! - Flux coefficient `K(M) = rho_dry * D(M)` [kg/(m s)] (`FluxLaw`)
//! - Outward boundary flux `(-rho_dry D grad M) . n` [kg/(m^2 s)] (note: the
//!   legacy `MoistureStepReport::boundary_water_kg` records **inward** water mass
//!   `+m_in`, equal to `-dt_s * balance.face_outward[XMin/XMax]`).

use fs_thermal::diffusion::finite_cell::{
    CartesianGrid, DiffusionSolveConfig, FiniteCellSolution, advance_backward_euler, advance_sdirk2,
};
use fs_thermal::diffusion::{
    BoundaryTerm, BoxFace, DiffusionError, FaceConductivityRule, FluxLaw, ScalarDiffusionOperator,
    StorageLaw, VolumetricSource,
};

use super::*;

fn map_diffusion_error(err: DiffusionError) -> MoistureError {
    match err {
        DiffusionError::Cancelled => MoistureError::Cancelled,
        DiffusionError::InvalidInput { .. }
        | DiffusionError::UnsupportedBoundaryForCarrier { .. }
        | DiffusionError::OutsideLawSpan { .. }
        | DiffusionError::UnanchoredSteady
        | DiffusionError::MissingStorageLaw
        | DiffusionError::LinearSolveFailed { .. }
        | DiffusionError::NonlinearNotConverged { .. } => {
            MoistureError::Invalid("shared finite-cell diffusion step refused")
        }
    }
}

fn resolve_face_boundary(
    rho_dry: f64,
    face: &ResolvedMoistureFace,
) -> BoundaryTerm {
    let Some(eq) = face.equilibrium else {
        return BoundaryTerm::zero_flux();
    };
    match face.coefficient_m_s {
        None => BoundaryTerm::Dirichlet { potential: eq },
        Some(h_s) if h_s == 0.0 => BoundaryTerm::zero_flux(),
        Some(h_s) => BoundaryTerm::Robin {
            coefficient: rho_dry * h_s,
            reference_potential: eq,
        },
    }
}

impl MoistureSlab {
    /// Construct the 1-D [`CartesianGrid`] corresponding to this slab's
    /// cell count, diffusion length and exact cross-sectional area.
    ///
    /// # Errors
    /// Returns [`MoistureError::Invalid`] if the slab geometry is inadmissible.
    pub fn diffusion_grid(&self) -> Result<CartesianGrid, MoistureError> {
        CartesianGrid::slab_1d(
            self.moisture.len(),
            self.geometry.length_m,
            self.geometry.cross_section_m2,
        )
        .map_err(map_diffusion_error)
    }

    /// Lower this moisture slab and its two boundary conditions onto the single
    /// canonical [`ScalarDiffusionOperator`] (`DiffusionCarrier::Moisture`).
    ///
    /// Preserves the slab's dry density, pinned diffusivity card (harmonic or
    /// Kirchhoff path integral), and Dirichlet / Robin / sealed face conditions.
    ///
    /// # Errors
    /// Refuses invalid boundary conditions, unsupported moisture states, or
    /// cancellation.
    pub fn to_diffusion_operator(
        &self,
        faces: &[MoistureFace; 2],
        cx: &Cx<'_>,
    ) -> Result<ScalarDiffusionOperator, MoistureError> {
        poll(cx)?;
        let temperature = self.temperature_kelvin();
        let resolved = [
            faces[0].resolve(temperature)?,
            faces[1].resolve(temperature)?,
        ];
        for eq in [resolved[0].equilibrium, resolved[1].equilibrium]
            .into_iter()
            .flatten()
        {
            if eq > self.geometry.maximum_moisture {
                return Err(MoistureError::Invalid(
                    "surface exceeds the bound-water applicability domain",
                ));
            }
            self.transport_state_at(eq)?;
        }

        let start = self.transport_states(&self.moisture, cx)?;
        let mut lo = f64::INFINITY;
        let mut hi = 0.0_f64;
        for m in self
            .moisture
            .iter()
            .copied()
            .chain([resolved[0].equilibrium, resolved[1].equilibrium].into_iter().flatten())
        {
            lo = lo.min(m);
            hi = hi.max(m);
        }
        let d_start: Vec<f64> = start
            .iter()
            .map(|s| {
                s.property(&self.diffusivity_property)
                    .expect("pinned diffusivity")
                    .value_si()
            })
            .collect();
        let d_lo = self
            .transport_state_at(lo)?
            .property(&self.diffusivity_property)
            .expect("pinned diffusivity")
            .value_si();
        let d_hi = self
            .transport_state_at(hi)?
            .property(&self.diffusivity_property)
            .expect("pinned diffusivity")
            .value_si();

        let is_constant = d_start.iter().all(|&d| d == d_lo) && d_lo == d_hi;
        let flux = if is_constant || lo == hi {
            FluxLaw::IsotropicConstant(self.dry_density_kg_m3 * d_lo)
        } else {
            // Sample the pinned source curve over the admitted maximum-principle
            // moisture envelope [lo, hi] (with a slight guard if strictly interior).
            let samples = 64usize;
            let mut knots = Vec::with_capacity(samples + 1);
            for i in 0..=samples {
                poll(cx)?;
                let frac = i as f64 / samples as f64;
                let m = frac.mul_add(hi - lo, lo);
                let d_m = self
                    .transport_state_at(m)?
                    .property(&self.diffusivity_property)
                    .expect("pinned diffusivity")
                    .value_si();
                knots.push((m, self.dry_density_kg_m3 * d_m));
            }
            let averaging = if self.kirchhoff_diffusivity.is_some() {
                FaceConductivityRule::Kirchhoff
            } else {
                FaceConductivityRule::Harmonic
            };
            FluxLaw::IsotropicTabulated { knots, averaging }
        };

        let mut box_faces = [BoundaryTerm::zero_flux(); 6];
        box_faces[BoxFace::XMin.index()] =
            resolve_face_boundary(self.dry_density_kg_m3, &resolved[0]);
        box_faces[BoxFace::XMax.index()] =
            resolve_face_boundary(self.dry_density_kg_m3, &resolved[1]);

        ScalarDiffusionOperator::moisture(
            StorageLaw::Linear {
                capacity_per_m3: self.dry_density_kg_m3,
                reference_potential: 0.0,
            },
            flux,
            VolumetricSource::Zero,
            box_faces,
        )
        .map_err(map_diffusion_error)
    }

    /// Advance one backward-Euler moisture step through the shared
    /// `fs-thermal::diffusion::finite_cell` implementation instead of the
    /// bespoke slab solver.
    ///
    /// Retains all original domain, increment, mass-conservation, and source
    /// admission checks before publishing the updated slab.
    ///
    /// # Errors
    /// Refuses invalid intervals/tolerances, domain or increment violations,
    /// mass-balance residuals exceeding `config.water_balance_tolerance_kg`,
    /// or cancellation.
    pub fn advance_shared_diffusion(
        &self,
        dt_s: f64,
        faces: &[MoistureFace; 2],
        config: MoistureStepConfig,
        cx: &Cx<'_>,
    ) -> Result<(Self, FiniteCellSolution), MoistureError> {
        self.advance_shared_inner(dt_s, faces, config, false, cx)
    }

    /// Advance one 2-stage L-stable SDIRK2 moisture step through the shared
    /// `fs-thermal::diffusion::finite_cell` implementation.
    ///
    /// # Errors
    /// Same admission and conservation refusals as [`Self::advance_shared_diffusion`].
    pub fn advance_shared_sdirk2(
        &self,
        dt_s: f64,
        faces: &[MoistureFace; 2],
        config: MoistureStepConfig,
        cx: &Cx<'_>,
    ) -> Result<(Self, FiniteCellSolution), MoistureError> {
        self.advance_shared_inner(dt_s, faces, config, true, cx)
    }

    fn advance_shared_inner(
        &self,
        dt_s: f64,
        faces: &[MoistureFace; 2],
        config: MoistureStepConfig,
        use_sdirk2: bool,
        cx: &Cx<'_>,
    ) -> Result<(Self, FiniteCellSolution), MoistureError> {
        poll(cx)?;
        let end = self.time_s + dt_s;
        if !positive(dt_s)
            || !end.is_finite()
            || end <= self.time_s
            || !positive(config.water_balance_tolerance_kg)
            || !positive(config.maximum_content_increment)
        {
            return Err(MoistureError::Invalid(
                "representable forward interval and positive admission tolerances required",
            ));
        }

        let grid = self.diffusion_grid()?;
        let op = self.to_diffusion_operator(faces, cx)?;
        let nl = self
            .kirchhoff_diffusivity
            .or(self.implicit_diffusivity);
        let solve_cfg = DiffusionSolveConfig {
            linear_tolerance: config.linear.tolerance,
            nonlinear_tolerance: nl.map_or(1e-11, |c| c.relative_tolerance),
            max_nonlinear_iterations: nl.map_or(64, |c| c.maximum_iterations),
            relaxation: nl.map_or(1.0, |c| c.relaxation),
        };

        let sol = if use_sdirk2 {
            advance_sdirk2(&grid, &op, &self.moisture, dt_s, &solve_cfg, cx)
        } else {
            advance_backward_euler(&grid, &op, &self.moisture, dt_s, &solve_cfg, cx)
        }
        .map_err(map_diffusion_error)?;

        // Enforce the slab's original physical domain, increment, source, and conservation gates.
        for (cell, (&old, &new)) in self.moisture.iter().zip(&sol.potential).enumerate() {
            if !new.is_finite() || new < 0.0 || new > self.geometry.maximum_moisture {
                return Err(MoistureError::Invalid(
                    "shared diffusion candidate leaves declared bound-water domain",
                ));
            }
            let increment = (new - old).abs();
            if increment > config.maximum_content_increment {
                return Err(MoistureError::ContentIncrement {
                    cell,
                    increment,
                    maximum: config.maximum_content_increment,
                });
            }
        }
        self.transport_states(&sol.potential, cx)?;
        if !sol.balance.residual.is_finite()
            || sol.balance.residual.abs() > config.water_balance_tolerance_kg
        {
            return Err(MoistureError::MassBalance {
                residual_kg: sol.balance.residual,
                tolerance_kg: config.water_balance_tolerance_kg,
            });
        }

        let mut next = self.clone();
        next.time_s = end;
        next.moisture = sol.potential.clone();
        Ok((next, sol))
    }
}
