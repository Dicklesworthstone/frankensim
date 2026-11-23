//! Multi-tooth box grater & commercial shredding-disc component (`[S]`, KM5.1).
//!
//! Emits monodisperse cylindrical/ribbon shreds (`L_c = r_hole / 2`, `A/V ~ 2 / r_hole`)
//! with exact Atkins (2004) tooth-cutting work partitioning and tooth-flank friction
//! heating that distinguishes chilled hard-cheese clean shredding from warm soft-cheese
//! melting/clumping.

#![deny(unsafe_code)]
#![warn(missing_docs)]

use std::f64::consts::PI;

use fs_exec::solver::snapshot_v2::StateIdentityCharterV2;
use fs_math::det;

use super::{
    CuttingEnergySplit, CuttingError, FoodCuttingParams, canonical_f64_word,
    decode_finite_f64_word, require_nonneg, require_pos,
};

const STEEL_GRATER_EFFUSIVITY: f64 = 7_949.842_765_740_716;

/// Physical geometry of a box grater face or rotary shredding disc.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GraterShredderConfig {
    /// Perforation/tooth opening radius `r_hole` [m] (`0.5 mm..6.0 mm`).
    pub hole_radius_m: f64,
    /// Number of active cutting teeth engaged in parallel (`>= 1`).
    pub active_tooth_count: u32,
    /// Half-wedge tooth bevel angle `alpha` [rad] (`0 < alpha < pi/3`).
    pub tooth_half_wedge_angle_rad: f64,
    /// Initial tooth cutting-edge radius `rho_0` [m] (`> 0`).
    pub initial_tooth_radius_m: f64,
    /// Tooth flank contact length [m] (`> 0`, typically `1..4 mm`).
    pub tooth_flank_length_m: f64,
    /// Characteristic length of emitted shred ribbons [m] (`> 0`, typically `20..60 mm`).
    pub shred_length_m: f64,
}

impl GraterShredderConfig {
    /// Validate grater/shredder physical geometry.
    pub fn validate(&self) -> Result<(), CuttingError> {
        if !(self.hole_radius_m.is_finite() && (0.0005..=0.006).contains(&self.hole_radius_m)) {
            return Err(CuttingError::InvalidInput {
                field: "hole_radius_m",
                detail: format!(
                    "grater hole radius must be in [0.0005, 0.006] m, got {}",
                    self.hole_radius_m
                ),
            });
        }
        if self.active_tooth_count == 0 {
            return Err(CuttingError::InvalidInput {
                field: "active_tooth_count",
                detail: "active_tooth_count must be >= 1".to_string(),
            });
        }
        let max_alpha = PI / 3.0;
        if !(self.tooth_half_wedge_angle_rad.is_finite()
            && self.tooth_half_wedge_angle_rad > 0.0
            && self.tooth_half_wedge_angle_rad < max_alpha)
        {
            return Err(CuttingError::InvalidInput {
                field: "tooth_half_wedge_angle_rad",
                detail: "tooth_half_wedge_angle_rad must be in (0, pi/3)".to_string(),
            });
        }
        require_pos("initial_tooth_radius_m", self.initial_tooth_radius_m)?;
        require_pos("tooth_flank_length_m", self.tooth_flank_length_m)?;
        require_pos("shred_length_m", self.shred_length_m)?;
        Ok(())
    }

    /// Monodisperse cylindrical shred characteristic diffusion length `L_c = r_hole / 2` [m].
    #[must_use]
    pub fn shred_characteristic_length_m(&self) -> f64 {
        0.5 * self.hole_radius_m
    }

    /// Specific surface-area-to-volume ratio `A/V = 2 / r_hole + 2 / L_shred` [m^-1].
    #[must_use]
    pub fn shred_surface_to_volume_inv_m(&self) -> f64 {
        2.0 / self.hole_radius_m + 2.0 / self.shred_length_m
    }
}

/// Stateful grater tooth-wear and cumulative shredding ledger.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GraterShredderState {
    /// Current tooth cutting-edge bluntness radius [m].
    pub tooth_edge_radius_m: f64,
    /// Cumulative food mass shredded [kg].
    pub cumulative_shredded_mass_kg: f64,
    /// Cumulative tooth-flank sliding distance [m].
    pub cumulative_sliding_m: f64,
    /// Cumulative mechanical shredding work [J].
    pub cumulative_work_j: f64,
    /// Total shredding batches/strokes processed.
    pub shred_events: u64,
}

impl GraterShredderState {
    /// Literal state identity charter registered against `xtask check-state-charters`.
    pub const STATE_CHARTER: StateIdentityCharterV2 = StateIdentityCharterV2 {
        owner: "fs-solid::cutting::grater::GraterShredderComponent",
        state_family: "grater-shredder-tooth-wear-v1",
        schema_grammar: "tooth_edge_radius_m:f64, cumulative_shredded_mass_kg:f64, cumulative_sliding_m:f64, cumulative_work_j:f64, shred_events:u64",
        codec_grammar: "five little-endian u64 words (four canonical IEEE-754 f64 bits + u64 counter)",
        codec_version: 1,
    };

    /// Construct fresh grater state at `initial_tooth_radius_m`.
    pub fn fresh(initial_tooth_radius_m: f64) -> Result<Self, CuttingError> {
        require_pos("initial_tooth_radius_m", initial_tooth_radius_m)?;
        Ok(Self {
            tooth_edge_radius_m: initial_tooth_radius_m,
            cumulative_shredded_mass_kg: 0.0,
            cumulative_sliding_m: 0.0,
            cumulative_work_j: 0.0,
            shred_events: 0,
        })
    }

    /// Encode canonical 5-word state into `words`.
    pub fn encode_state(&self, words: &mut Vec<u64>) {
        words.extend_from_slice(&[
            canonical_f64_word(self.tooth_edge_radius_m),
            canonical_f64_word(self.cumulative_shredded_mass_kg),
            canonical_f64_word(self.cumulative_sliding_m),
            canonical_f64_word(self.cumulative_work_j),
            self.shred_events,
        ]);
    }

    /// Decode and validate canonical 5-word state.
    pub fn decode_state(words: &[u64]) -> Result<Self, CuttingError> {
        let owner = Self::STATE_CHARTER.owner;
        if words.len() != 5 {
            return Err(CuttingError::StateDecode {
                owner,
                detail: format!("expected 5 state words, found {}", words.len()),
            });
        }
        let state = Self {
            tooth_edge_radius_m: decode_finite_f64_word(owner, "tooth_edge_radius_m", words[0])?,
            cumulative_shredded_mass_kg: decode_finite_f64_word(
                owner,
                "cumulative_shredded_mass_kg",
                words[1],
            )?,
            cumulative_sliding_m: decode_finite_f64_word(owner, "cumulative_sliding_m", words[2])?,
            cumulative_work_j: decode_finite_f64_word(owner, "cumulative_work_j", words[3])?,
            shred_events: words[4],
        };
        if state.tooth_edge_radius_m <= 0.0
            || state.cumulative_shredded_mass_kg < 0.0
            || state.cumulative_sliding_m < 0.0
            || state.cumulative_work_j < 0.0
        {
            return Err(CuttingError::StateDecode {
                owner,
                detail: "decoded invalid non-positive tooth radius or negative ledger".to_string(),
            });
        }
        Ok(state)
    }
}

/// Inputs for one grating/shredding pass.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GraterStepInput {
    /// Food mass shredded in this pass [kg] (`> 0`).
    pub mass_kg: f64,
    /// Cutting velocity across tooth face [m/s] (`> 0`).
    pub feed_velocity_m_s: f64,
    /// Optional tangential slice component across slanted teeth [m/s] (`>= 0`).
    pub tangential_velocity_m_s: f64,
    /// Initial food block temperature [K] (`> 0`).
    pub food_temp_k: f64,
}

impl GraterStepInput {
    /// Validate grating step inputs.
    pub fn validate(&self) -> Result<(), CuttingError> {
        require_pos("mass_kg", self.mass_kg)?;
        require_pos("feed_velocity_m_s", self.feed_velocity_m_s)?;
        require_nonneg("tangential_velocity_m_s", self.tangential_velocity_m_s)?;
        require_pos("food_temp_k", self.food_temp_k)?;
        Ok(())
    }
}

/// Output of one grating/shredding pass.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GraterStepOutcome {
    /// Characteristic diffusion length of emitted shreds `L_c = r_hole / 2` [m].
    pub shred_characteristic_length_m: f64,
    /// Specific surface-area-to-volume ratio `A/V` [m^-1].
    pub surface_to_volume_inv_m: f64,
    /// Approximate count of monodisperse ribbons produced.
    pub shred_count_estimate: f64,
    /// Exact Round-2 Physics #8 energy split (`W_mech = G_c * Delta_A + Q_fric + W_plast`).
    pub energy: CuttingEnergySplit,
    /// Mass-averaged bulk shred exit temperature [K].
    pub bulk_exit_temp_k: f64,
    /// Tooth-flank transient contact peak surface temperature [K].
    pub tooth_flank_peak_temp_k: f64,
    /// True when flank or bulk temperature exceeds `fat_melt_temp_k` (cheese melting/clumping).
    pub melting_clumping_predicted: bool,
}

/// `[S]` Multi-tooth box grater / rotary shredding-disc component.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GraterShredderComponent {
    /// Grater perforation & tooth geometry.
    pub config: GraterShredderConfig,
    /// Food cutting, friction, wear, and thermal properties.
    pub food: FoodCuttingParams,
}

impl GraterShredderComponent {
    /// Construct and validate a `GraterShredderComponent`.
    pub fn new(
        config: GraterShredderConfig,
        food: FoodCuttingParams,
    ) -> Result<Self, CuttingError> {
        config.validate()?;
        food.validate()?;
        Ok(Self { config, food })
    }

    /// Execute one shredding pass, conserving mass and exact Atkins energy split
    /// while updating tooth wear and predicting warm-cheese clumping.
    pub fn execute_shred(
        &self,
        state: &mut GraterShredderState,
        input: &GraterStepInput,
    ) -> Result<GraterStepOutcome, CuttingError> {
        input.validate()?;
        require_pos("state.tooth_edge_radius_m", state.tooth_edge_radius_m)?;
        require_nonneg(
            "state.cumulative_shredded_mass_kg",
            state.cumulative_shredded_mass_kg,
        )?;
        require_nonneg("state.cumulative_sliding_m", state.cumulative_sliding_m)?;
        require_nonneg("state.cumulative_work_j", state.cumulative_work_j)?;

        let rho_edge = state.tooth_edge_radius_m;
        let vol_m3 = input.mass_kg / self.food.density_kg_m3;
        let av = self.config.shred_surface_to_volume_inv_m();
        // Lateral cut surface generated by the teeth: A_cut = (2 / r_hole) * V.
        let delta_area = (2.0 / self.config.hole_radius_m) * vol_m3;
        let single_shred_vol =
            PI * self.config.hole_radius_m * self.config.hole_radius_m * self.config.shred_length_m;
        let shred_count_estimate = vol_m3 / single_shred_vol;

        let xi = input.tangential_velocity_m_s / input.feed_velocity_m_s;
        let root = det::sqrt(1.0 + xi * xi);
        let sigma_y = self.food.uniaxial_yield_pa();
        let wedge_factor = 1.0 + 2.0 * det::tan(self.config.tooth_half_wedge_angle_rad);
        let w_plast_specific = sigma_y * rho_edge * wedge_factor;
        let r_eff = self.food.fracture_toughness_gc_j_m2 + w_plast_specific;
        let m_fric = self.food.flank_friction_mu / det::tan(self.config.tooth_half_wedge_angle_rad);

        let fracture_work_j = self.food.fracture_toughness_gc_j_m2 * delta_area;
        let plastic_work_j = w_plast_specific * delta_area;
        let friction_heat_j = r_eff * m_fric * root * delta_area;

        let energy = CuttingEnergySplit::from_components(
            delta_area,
            fracture_work_j,
            friction_heat_j,
            plastic_work_j,
            self.food.taylor_quinney_beta,
            rho_edge,
            self.food.critical_tip_radius_m(),
        );

        let e_food = self.food.thermal_effusivity();
        let f_food = e_food / (e_food + STEEL_GRATER_EFFUSIVITY);
        let bulk_dt = (f_food * energy.thermal_enthalpy_deposit_j)
            / (input.mass_kg * self.food.specific_heat_j_kg_k);
        let bulk_exit_temp_k = input.food_temp_k + bulk_dt;

        // Jaeger moving-heat-source flank heating confined to thermal penetration depth delta_th.
        let v_resultant = input.feed_velocity_m_s * root;
        let contact_time_s = self.config.tooth_flank_length_m / v_resultant;
        let delta_th = det::sqrt(PI * self.food.thermal_diffusivity_m2_s() * contact_time_s)
            .min(self.config.hole_radius_m);
        let flank_heated_mass = (delta_area * delta_th * self.food.density_kg_m3)
            .min(input.mass_kg)
            .max(1e-12);
        let flank_dt = (f_food * energy.thermal_enthalpy_deposit_j)
            / (flank_heated_mass * self.food.specific_heat_j_kg_k);
        let tooth_flank_peak_temp_k = input.food_temp_k + flank_dt;

        // Distribute total shred path evenly across active teeth for Archard wear.
        let per_tooth_slide =
            (vol_m3 / (PI * self.config.hole_radius_m * self.config.hole_radius_m)) * root
                / f64::from(self.config.active_tooth_count);
        state.tooth_edge_radius_m +=
            self.food.archard_wear_coeff_inv_pa * sigma_y * per_tooth_slide;
        state.cumulative_shredded_mass_kg += input.mass_kg;
        state.cumulative_sliding_m += per_tooth_slide;
        state.cumulative_work_j += energy.total_mechanical_work_j;
        state.shred_events = state.shred_events.saturating_add(1);

        let melting_clumping_predicted = tooth_flank_peak_temp_k > self.food.fat_melt_temp_k
            || bulk_exit_temp_k > self.food.fat_melt_temp_k;

        Ok(GraterStepOutcome {
            shred_characteristic_length_m: self.config.shred_characteristic_length_m(),
            surface_to_volume_inv_m: av,
            shred_count_estimate,
            energy,
            bulk_exit_temp_k,
            tooth_flank_peak_temp_k,
            melting_clumping_predicted,
        })
    }
}
