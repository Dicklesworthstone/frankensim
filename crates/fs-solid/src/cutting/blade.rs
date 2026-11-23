//! Atkins (2004, 2006) slice-push blade cutting mechanics, Archard edge-radius
//! dulling, cellular-bruising moisture release, and high-`xi` commercial rotary
//! slicer mode (`[S]`, KM5.1).

#![deny(unsafe_code)]
#![warn(missing_docs)]

use std::f64::consts::PI;

use fs_exec::solver::snapshot_v2::StateIdentityCharterV2;
use fs_math::det;

use super::{
    CuttingEnergySplit, CuttingError, FoodCuttingParams, canonical_f64_word,
    decode_finite_f64_word, require_nonneg, require_pos,
};

/// Stainless-steel blade thermal effusivity `sqrt(k * rho * c_p)` [J / (m^2 K s^(1/2))].
/// (`k = 16 W/(m K)`, `rho = 7900 kg/m^3`, `c_p = 500 J/(kg K)` -> `7949.84`).
const STEEL_BLADE_EFFUSIVITY: f64 = 7_949.842_765_740_716;

/// Blade edge & wedge geometry specification.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BladeGeometry {
    /// Half-wedge included bevel angle `alpha` [rad] (`0 < alpha < pi/3`;
    /// a 20-deg total chef-knife bevel has `alpha = 10 deg = 0.174533 rad`).
    pub half_wedge_angle_rad: f64,
    /// Initial sharp tip radius `rho_0` [m] (`> 0`, typically `3..15 um`).
    pub initial_edge_radius_m: f64,
    /// Blade spine-to-edge chord contact length [m] (`> 0`, for contact dwell heating).
    pub blade_chord_m: f64,
    /// Cellular-bruising release efficiency fraction in `(0, 1]`.
    pub bruising_release_fraction: f64,
}

impl BladeGeometry {
    /// Validate blade geometry bounds.
    pub fn validate(&self) -> Result<(), CuttingError> {
        let max_alpha = PI / 3.0;
        if !(self.half_wedge_angle_rad.is_finite()
            && self.half_wedge_angle_rad > 0.0
            && self.half_wedge_angle_rad < max_alpha)
        {
            return Err(CuttingError::InvalidInput {
                field: "half_wedge_angle_rad",
                detail: format!(
                    "must be in (0, pi/3), got {} rad",
                    self.half_wedge_angle_rad
                ),
            });
        }
        require_pos("initial_edge_radius_m", self.initial_edge_radius_m)?;
        require_pos("blade_chord_m", self.blade_chord_m)?;
        if !(self.bruising_release_fraction.is_finite()
            && self.bruising_release_fraction > 0.0
            && self.bruising_release_fraction <= 1.0)
        {
            return Err(CuttingError::InvalidInput {
                field: "bruising_release_fraction",
                detail: format!("must be in (0, 1], got {}", self.bruising_release_fraction),
            });
        }
        Ok(())
    }

    /// Wedge plastic-zone geometry factor `1 + 2 * tan(alpha)`.
    #[must_use]
    pub fn wedge_plastic_factor(&self) -> f64 {
        1.0 + 2.0 * det::tan(self.half_wedge_angle_rad)
    }

    /// Dimensionless Atkins flank-friction factor `M = mu / tan(alpha)`.
    #[must_use]
    pub fn friction_factor_m(&self, mu: f64) -> f64 {
        mu / det::tan(self.half_wedge_angle_rad)
    }
}

/// Stateful blade dulling and cumulative cutting ledger.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BladeCuttingState {
    /// Current blade tip bluntness radius `rho` [m].
    pub edge_radius_m: f64,
    /// Cumulative projected cut advance length [m].
    pub cumulative_cut_length_m: f64,
    /// Cumulative blade sliding contact distance [m].
    pub cumulative_sliding_m: f64,
    /// Cumulative mechanical cutting work [J].
    pub cumulative_work_j: f64,
    /// Cumulative cellular-bruising free-moisture released [kg].
    pub cumulative_bruised_moisture_kg: f64,
    /// Total discrete cut strokes recorded.
    pub cut_count: u64,
}

impl BladeCuttingState {
    /// Literal state identity charter registered against `xtask check-state-charters`.
    pub const STATE_CHARTER: StateIdentityCharterV2 = StateIdentityCharterV2 {
        owner: "fs-solid::cutting::blade::BladeCuttingComponent",
        state_family: "atkins-blade-cutting-wear-v1",
        schema_grammar: "edge_radius_m:f64, cumulative_cut_length_m:f64, cumulative_sliding_m:f64, cumulative_work_j:f64, cumulative_bruised_moisture_kg:f64, cut_count:u64",
        codec_grammar: "six little-endian u64 words (five canonical IEEE-754 f64 bits + u64 counter)",
        codec_version: 1,
    };

    /// Initialize fresh blade state at `initial_edge_radius_m`.
    pub fn fresh(initial_edge_radius_m: f64) -> Result<Self, CuttingError> {
        require_pos("initial_edge_radius_m", initial_edge_radius_m)?;
        Ok(Self {
            edge_radius_m: initial_edge_radius_m,
            cumulative_cut_length_m: 0.0,
            cumulative_sliding_m: 0.0,
            cumulative_work_j: 0.0,
            cumulative_bruised_moisture_kg: 0.0,
            cut_count: 0,
        })
    }

    /// Append canonical 6-word representation into `words`.
    pub fn encode_state(&self, words: &mut Vec<u64>) {
        words.extend_from_slice(&[
            canonical_f64_word(self.edge_radius_m),
            canonical_f64_word(self.cumulative_cut_length_m),
            canonical_f64_word(self.cumulative_sliding_m),
            canonical_f64_word(self.cumulative_work_j),
            canonical_f64_word(self.cumulative_bruised_moisture_kg),
            self.cut_count,
        ]);
    }

    /// Decode and validate canonical 6-word representation.
    pub fn decode_state(words: &[u64]) -> Result<Self, CuttingError> {
        let owner = Self::STATE_CHARTER.owner;
        if words.len() != 6 {
            return Err(CuttingError::StateDecode {
                owner,
                detail: format!("expected 6 state words, found {}", words.len()),
            });
        }
        let state = Self {
            edge_radius_m: decode_finite_f64_word(owner, "edge_radius_m", words[0])?,
            cumulative_cut_length_m: decode_finite_f64_word(
                owner,
                "cumulative_cut_length_m",
                words[1],
            )?,
            cumulative_sliding_m: decode_finite_f64_word(owner, "cumulative_sliding_m", words[2])?,
            cumulative_work_j: decode_finite_f64_word(owner, "cumulative_work_j", words[3])?,
            cumulative_bruised_moisture_kg: decode_finite_f64_word(
                owner,
                "cumulative_bruised_moisture_kg",
                words[4],
            )?,
            cut_count: words[5],
        };
        if state.edge_radius_m <= 0.0
            || state.cumulative_cut_length_m < 0.0
            || state.cumulative_sliding_m < 0.0
            || state.cumulative_work_j < 0.0
            || state.cumulative_bruised_moisture_kg < 0.0
        {
            return Err(CuttingError::StateDecode {
                owner,
                detail: "decoded negative wear or non-positive edge radius".to_string(),
            });
        }
        Ok(state)
    }
}

/// Inputs for one discrete chef-knife or planar blade cut stroke.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CutStepInput {
    /// Cut width perpendicular to advance [m] (`> 0`).
    pub cut_width_m: f64,
    /// Cut advance depth in push direction [m] (`> 0`).
    pub cut_depth_m: f64,
    /// Push velocity normal to blade edge [m/s] (`> 0`).
    pub v_push_m_s: f64,
    /// Tangential slice velocity parallel to blade edge [m/s] (`>= 0`).
    pub v_slice_m_s: f64,
    /// Food bulk temperature prior to cut [K] (`> 0`).
    pub food_temp_k: f64,
    /// Piece mass [kg] (`> 0`, caps released free moisture).
    pub piece_mass_kg: f64,
}

impl CutStepInput {
    /// Validate finiteness and domain bounds of cut kinematics.
    pub fn validate(&self) -> Result<(), CuttingError> {
        require_pos("cut_width_m", self.cut_width_m)?;
        require_pos("cut_depth_m", self.cut_depth_m)?;
        require_pos("v_push_m_s", self.v_push_m_s)?;
        require_nonneg("v_slice_m_s", self.v_slice_m_s)?;
        require_pos("food_temp_k", self.food_temp_k)?;
        require_pos("piece_mass_kg", self.piece_mass_kg)?;
        Ok(())
    }

    /// Dimensionless Atkins slice-push ratio `xi = v_slice / v_push`.
    #[must_use]
    pub fn slice_push_ratio(&self) -> f64 {
        self.v_slice_m_s / self.v_push_m_s
    }
}

/// Deterministic mechanical, wear, moisture, and thermal outcome of one blade cut.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CutStepOutcome {
    /// Dimensionless Atkins slice-push ratio `xi = v_slice / v_push`.
    pub slice_push_ratio: f64,
    /// Steady push force normal to blade edge `F_push(xi)` [N].
    pub push_force_n: f64,
    /// Steady tangential slicing force `F_slice(xi)` [N].
    pub slice_force_n: f64,
    /// Resultant cutting force magnitude `sqrt(F_push^2 + F_slice^2)` [N].
    pub resultant_force_n: f64,
    /// Exact Round-2 Physics #8 energy split (`W_mech = W_frac + Q_fric + W_plast`).
    pub energy: CuttingEnergySplit,
    /// Archard edge-radius increment `Delta_rho` during this stroke [m].
    pub delta_edge_radius_m: f64,
    /// Cellular-bruising free-moisture mass released at the newly cut faces [kg].
    pub bruised_moisture_kg: f64,
    /// Estimated transient cut-face peak surface temperature `T_surf` [K].
    pub cut_surface_temp_k: f64,
    /// True when `cut_surface_temp_k > fat_melt_temp_k`.
    pub fat_smearing_predicted: bool,
}

/// Commercial rotary deli/meat slicer operating parameters (generic archetype, zero OEM names).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RotarySlicerConfig {
    /// Circular blade radius `R` [m] (`> 0`, typically `0.125..0.175 m` for 10–14 in discs).
    pub blade_radius_m: f64,
    /// Blade rotational speed [RPM] (`> 0`, typically `250..450 RPM`).
    pub blade_rpm: f64,
    /// Product carriage feed velocity `v_carriage` [m/s] (`> 0`).
    pub carriage_velocity_m_s: f64,
    /// Dial slice thickness `delta_dial` [m] in `[0.5 mm, 15 mm]`.
    pub dial_thickness_m: f64,
    /// Food log cross-section width [m] (`> 0`).
    pub product_width_m: f64,
    /// Food log cross-section height (cut depth) [m] (`> 0`).
    pub product_height_m: f64,
    /// Food temperature prior to slicing [K] (`> 0`).
    pub food_temp_k: f64,
}

impl RotarySlicerConfig {
    /// Validate commercial rotary slicer dial range `[0.5, 15] mm` and positive speeds.
    pub fn validate(&self) -> Result<(), CuttingError> {
        require_pos("blade_radius_m", self.blade_radius_m)?;
        require_pos("blade_rpm", self.blade_rpm)?;
        require_pos("carriage_velocity_m_s", self.carriage_velocity_m_s)?;
        if !(self.dial_thickness_m.is_finite() && (0.0005..=0.015).contains(&self.dial_thickness_m))
        {
            return Err(CuttingError::InvalidInput {
                field: "dial_thickness_m",
                detail: format!(
                    "rotary slicer dial thickness must be in [0.0005, 0.015] m (0.5..15 mm), got {}",
                    self.dial_thickness_m
                ),
            });
        }
        require_pos("product_width_m", self.product_width_m)?;
        require_pos("product_height_m", self.product_height_m)?;
        require_pos("food_temp_k", self.food_temp_k)?;
        Ok(())
    }

    /// Tangential rim speed `v_rim = omega * R` [m/s].
    #[must_use]
    pub fn rim_velocity_m_s(&self) -> f64 {
        let omega = 2.0 * PI * self.blade_rpm / 60.0;
        omega * self.blade_radius_m
    }
}

/// Output of one rotary-slicer pass emitting a monodisperse slab.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RotarySlicerOutcome {
    /// Underlying Atkins high-`xi` cut mechanics & energy split.
    pub cut: CutStepOutcome,
    /// Monodisperse slab thickness `delta_dial` [m].
    pub slab_thickness_m: f64,
    /// Characteristic slab diffusion length `L_c = delta_dial` [m] (half-thickness `delta_dial / 2`).
    pub characteristic_length_m: f64,
    /// Specific surface-area-to-volume ratio `A/V` of emitted slab [m^-1].
    pub surface_to_volume_inv_m: f64,
    /// Mass of the single emitted slab [kg].
    pub slab_mass_kg: f64,
    /// True when blade-flank friction heating exceeds the product fat melting temperature.
    pub fat_smearing_predicted: bool,
}

/// `[S]` Atkins (2004, 2006) chef-knife & commercial rotary-slicer cutting component.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BladeCuttingComponent {
    /// Blade geometry parameters.
    pub geometry: BladeGeometry,
    /// Food fracture, yield, friction, wear, and thermal properties.
    pub food: FoodCuttingParams,
}

impl BladeCuttingComponent {
    /// Construct and validate a `BladeCuttingComponent`.
    pub fn new(geometry: BladeGeometry, food: FoodCuttingParams) -> Result<Self, CuttingError> {
        geometry.validate()?;
        food.validate()?;
        Ok(Self { geometry, food })
    }

    /// Exact analytical Atkins (2004) push force `F_push(xi)` [N] for cut width `w` [m]
    /// at edge radius `edge_radius_m` [m] and slice-push ratio `xi >= 0`.
    #[must_use]
    pub fn analytical_push_force_n(&self, cut_width_m: f64, edge_radius_m: f64, xi: f64) -> f64 {
        let r_eff = self.effective_specific_toughness_j_m2(edge_radius_m);
        let m_fric = self.geometry.friction_factor_m(self.food.flank_friction_mu);
        let one_plus_xi2 = 1.0 + xi * xi;
        let root = det::sqrt(one_plus_xi2);
        cut_width_m * r_eff * (1.0 / one_plus_xi2 + m_fric / root)
    }

    /// Exact analytical Atkins (2004) tangential slice force `F_slice(xi)` [N].
    #[must_use]
    pub fn analytical_slice_force_n(&self, cut_width_m: f64, edge_radius_m: f64, xi: f64) -> f64 {
        let r_eff = self.effective_specific_toughness_j_m2(edge_radius_m);
        let m_fric = self.geometry.friction_factor_m(self.food.flank_friction_mu);
        let one_plus_xi2 = 1.0 + xi * xi;
        let root = det::sqrt(one_plus_xi2);
        cut_width_m * r_eff * (xi / one_plus_xi2 + m_fric * xi / root)
    }

    /// Intrinsic tip resistance `R_eff = G_c + w_plast(rho)` [J/m^2].
    #[must_use]
    pub fn effective_specific_toughness_j_m2(&self, edge_radius_m: f64) -> f64 {
        let w_plast =
            self.food.uniaxial_yield_pa() * edge_radius_m * self.geometry.wedge_plastic_factor();
        self.food.fracture_toughness_gc_j_m2 + w_plast
    }

    /// Evaluate one cut stroke and advance `state` via Archard wear and bruising accounting.
    pub fn execute_cut(
        &self,
        state: &mut BladeCuttingState,
        input: &CutStepInput,
    ) -> Result<CutStepOutcome, CuttingError> {
        input.validate()?;
        require_pos("state.edge_radius_m", state.edge_radius_m)?;
        require_nonneg(
            "state.cumulative_cut_length_m",
            state.cumulative_cut_length_m,
        )?;
        require_nonneg("state.cumulative_sliding_m", state.cumulative_sliding_m)?;
        require_nonneg("state.cumulative_work_j", state.cumulative_work_j)?;
        require_nonneg(
            "state.cumulative_bruised_moisture_kg",
            state.cumulative_bruised_moisture_kg,
        )?;

        let rho = state.edge_radius_m;
        let xi = input.slice_push_ratio();
        let one_plus_xi2 = 1.0 + xi * xi;
        let root = det::sqrt(one_plus_xi2);
        let delta_area = input.cut_width_m * input.cut_depth_m;

        let sigma_y = self.food.uniaxial_yield_pa();
        let w_plast_specific = sigma_y * rho * self.geometry.wedge_plastic_factor();
        let r_eff = self.food.fracture_toughness_gc_j_m2 + w_plast_specific;
        let m_fric = self.geometry.friction_factor_m(self.food.flank_friction_mu);

        let push_force_n = input.cut_width_m * r_eff * (1.0 / one_plus_xi2 + m_fric / root);
        let slice_force_n = input.cut_width_m * r_eff * (xi / one_plus_xi2 + m_fric * xi / root);
        let resultant_force_n =
            det::sqrt(push_force_n * push_force_n + slice_force_n * slice_force_n);

        let fracture_work_j = self.food.fracture_toughness_gc_j_m2 * delta_area;
        let plastic_work_j = w_plast_specific * delta_area;
        let friction_heat_j = r_eff * m_fric * root * delta_area;

        let energy = CuttingEnergySplit::from_components(
            delta_area,
            fracture_work_j,
            friction_heat_j,
            plastic_work_j,
            self.food.taylor_quinney_beta,
            rho,
            self.food.critical_tip_radius_m(),
        );

        let sliding_m = input.cut_depth_m * root;
        let delta_edge_radius_m = self.food.archard_wear_coeff_inv_pa * sigma_y * sliding_m;

        // Cellular bruising releases free water from the damaged surface zone of depth 2*rho.
        let bruised_vol = 2.0 * delta_area * (2.0 * rho);
        let max_water = input.piece_mass_kg * self.food.water_mass_fraction;
        let bruised_moisture_kg = (bruised_vol
            * self.food.density_kg_m3
            * self.food.water_mass_fraction
            * self.geometry.bruising_release_fraction)
            .min(max_water);

        // Jaeger moving-heat-source flash heating into the cut-face thermal penetration layer.
        let v_resultant = input.v_push_m_s * root;
        let contact_time_s = self.geometry.blade_chord_m / v_resultant;
        let delta_th = det::sqrt(PI * self.food.thermal_diffusivity_m2_s() * contact_time_s);
        let e_food = self.food.thermal_effusivity();
        let f_food = e_food / (e_food + STEEL_BLADE_EFFUSIVITY);
        let heated_mass = (2.0 * delta_area * delta_th * self.food.density_kg_m3)
            .min(input.piece_mass_kg)
            .max(1e-12);
        let dt_surf = (f_food * energy.thermal_enthalpy_deposit_j)
            / (heated_mass * self.food.specific_heat_j_kg_k);
        let cut_surface_temp_k = input.food_temp_k + dt_surf;

        state.edge_radius_m += delta_edge_radius_m;
        state.cumulative_cut_length_m += input.cut_depth_m;
        state.cumulative_sliding_m += sliding_m;
        state.cumulative_work_j += energy.total_mechanical_work_j;
        state.cumulative_bruised_moisture_kg += bruised_moisture_kg;
        state.cut_count = state.cut_count.saturating_add(1);

        Ok(CutStepOutcome {
            slice_push_ratio: xi,
            push_force_n,
            slice_force_n,
            resultant_force_n,
            energy,
            delta_edge_radius_m,
            bruised_moisture_kg,
            cut_surface_temp_k,
            fat_smearing_predicted: cut_surface_temp_k > self.food.fat_melt_temp_k,
        })
    }

    /// Execute one high-`xi` commercial rotary-slicer pass emitting a monodisperse slab.
    pub fn execute_rotary_slice(
        &self,
        state: &mut BladeCuttingState,
        cfg: &RotarySlicerConfig,
    ) -> Result<RotarySlicerOutcome, CuttingError> {
        cfg.validate()?;
        let slab_vol = cfg.dial_thickness_m * cfg.product_width_m * cfg.product_height_m;
        let slab_mass_kg = slab_vol * self.food.density_kg_m3;
        let step = CutStepInput {
            cut_width_m: cfg.product_width_m,
            cut_depth_m: cfg.product_height_m,
            v_push_m_s: cfg.carriage_velocity_m_s,
            v_slice_m_s: cfg.rim_velocity_m_s(),
            food_temp_k: cfg.food_temp_k,
            piece_mass_kg: slab_mass_kg,
        };
        let cut = self.execute_cut(state, &step)?;
        let av =
            2.0 / cfg.dial_thickness_m + 2.0 / cfg.product_width_m + 2.0 / cfg.product_height_m;
        Ok(RotarySlicerOutcome {
            fat_smearing_predicted: cut.fat_smearing_predicted,
            cut,
            slab_thickness_m: cfg.dial_thickness_m,
            characteristic_length_m: cfg.dial_thickness_m,
            surface_to_volume_inv_m: av,
            slab_mass_kg,
        })
    }
}
