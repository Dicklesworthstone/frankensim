//! Hydraulic & pneumatic networks companion for `frankensim-ext-flux-lbm-moving-4v7w`
//! (`e5.moving_boundary_lbm`): typed fluid bulk-modulus / dissolved-gas / vapor-pressure
//! cards, compliant-line Korteweg-Moens wave speed & Method-of-Characteristics (MOC)
//! water-hammer transient solver (verified against the Joukowsky closed-form G1 oracle),
//! cavitation inception & single-phase refusal receipts, gas-charged accumulators,
//! spool/check/relief/orifice/leakage valves, and coupled pump-accumulator-cylinder
//! First-Law hydraulic-mechanical-thermal accounting.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use core::f64::consts::PI;

use fs_math::det;

/// Maximum spatial pipe reaches admitted in one MOC water-hammer simulation.
pub const MAX_HYDRAULIC_REACHES: usize = 4_096;
/// Maximum time steps admitted in one MOC water-hammer simulation.
pub const MAX_HYDRAULIC_STEPS: usize = 200_000;

/// Typed refusal surface for hydraulic fluid cards, compliant lines, cavitation, and networks.
#[derive(Debug, Clone, PartialEq)]
pub enum HydraulicsError {
    /// Invalid, empty, or non-finite physical or geometric parameter.
    InvalidInput(&'static str),
    /// Declared mesh reach or time-step count exceeded its hard bound.
    LimitExceeded {
        /// Name of the bounded resource.
        what: &'static str,
        /// Caller-supplied count.
        offered: usize,
        /// Hard upper bound enforced by this module.
        limit: usize,
    },
    /// Model-card authority error (empty dataset ref or calibration/validation reuse).
    InvalidCardAuthority(&'static str),
    /// Operating pressure or temperature fell outside the fluid card's declared validity domain.
    ValidityDomainBreach {
        /// Out-of-domain axis (`"pressure_pa"` or `"temperature_k"`).
        axis: &'static str,
        /// Observed value.
        observed: f64,
        /// Declared minimum.
        min: f64,
        /// Declared maximum.
        max: f64,
    },
    /// Pressure dropped to or below vapor pressure under [`CavitationPolicy::RefuseBelowVaporPressure`].
    CavitationRefused {
        /// Local static pressure [Pa].
        pressure_pa: f64,
        /// Fluid vapor pressure `p_v` [Pa].
        vapor_pressure_pa: f64,
    },
    /// Cooperative cancellation observed before completion.
    Cancelled,
}

impl core::fmt::Display for HydraulicsError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "hydraulic network refused: {self:?}")
    }
}

impl std::error::Error for HydraulicsError {}

// ---------------------------------------------------------------------------
// 1. Typed Hydraulic Fluid Card, Aerated Bulk Modulus & Cavitation Inception
// ---------------------------------------------------------------------------

/// Authority classification carried by fluid/cavitation cards (D6).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FluidCardAuthority {
    /// Engineering estimate (default for datasheet/literature hydraulic fluid cards).
    Estimated,
    /// Validated against an independent named dataset strictly disjoint from calibration.
    ValidatedPerDataset {
        /// Calibration dataset identifier.
        calibration_dataset_ref: String,
        /// Disjoint validation dataset identifier.
        validation_dataset_ref: String,
    },
}

impl FluidCardAuthority {
    /// Validate authority invariants (forbidding empty refs or calibration reuse).
    pub fn validate(&self) -> Result<(), HydraulicsError> {
        match self {
            Self::Estimated => Ok(()),
            Self::ValidatedPerDataset {
                calibration_dataset_ref,
                validation_dataset_ref,
            } => {
                let c = calibration_dataset_ref.trim();
                let v = validation_dataset_ref.trim();
                if c.is_empty() || v.is_empty() {
                    return Err(HydraulicsError::InvalidCardAuthority(
                        "ValidatedPerDataset requires non-empty calibration and validation refs",
                    ));
                }
                if c == v {
                    return Err(HydraulicsError::InvalidCardAuthority(
                        "calibration dataset may not be reused as validation dataset",
                    ));
                }
                Ok(())
            }
        }
    }
}

/// Typed hydraulic working-fluid material card with bulk modulus, vapor pressure,
/// dissolved/entrained air compliance, dynamic viscosity, and explicit `(p, T)` validity window.
#[derive(Debug, Clone, PartialEq)]
pub struct HydraulicFluidCard {
    /// Stable fluid identifier (e.g. `"iso-vg46-mineral-oil"`, `"water-20c"`).
    pub fluid_id: String,
    /// Reference liquid mass density `rho_0` [kg/m^3] (`> 0`).
    pub density_kg_m3: f64,
    /// Pure deaerated liquid bulk modulus `K_liquid` [Pa] (`> 0`).
    pub bulk_modulus_pa: f64,
    /// Liquid saturation vapor pressure `p_v` [Pa] (`>= 0`).
    pub vapor_pressure_pa: f64,
    /// Dynamic viscosity `mu` [Pa s] (`> 0`).
    pub dynamic_viscosity_pa_s: f64,
    /// Specific heat capacity `c_p` [J/(kg K)] (`> 0`).
    pub specific_heat_j_kg_k: f64,
    /// Entrained/undissolved gas volume fraction `alpha_0 in [0, 0.2]` at reference pressure `p_ref_pa`.
    pub entrained_gas_fraction_ref: f64,
    /// Reference atmospheric pressure `p_ref` [Pa] (`> 0`) for `entrained_gas_fraction_ref`.
    pub gas_ref_pressure_pa: f64,
    /// Polytropic gas compression exponent `n_gas in [1.0, 1.67]` (1.0 isothermal, 1.4 adiabatic air).
    pub gas_polytropic_exponent: f64,
    /// Critical cavitation inception number `sigma_crit > 0`.
    pub cavitation_inception_sigma: f64,
    /// Admissible pressure domain `[p_min, p_max]` [Pa].
    pub valid_pressure_pa: [f64; 2],
    /// Admissible temperature domain `[T_min, T_max]` [K].
    pub valid_temperature_k: [f64; 2],
    /// Explicit D6 closure authority.
    pub authority: FluidCardAuthority,
}

impl HydraulicFluidCard {
    /// Standard ISO VG 46 mineral hydraulic oil at 40 C (Estimated datasheet card).
    #[must_use]
    pub fn iso_vg46_mineral_oil_estimate() -> Self {
        Self {
            fluid_id: "iso-vg46-mineral-oil-40c".into(),
            density_kg_m3: 870.0,
            bulk_modulus_pa: 1.50e9,
            vapor_pressure_pa: 2_000.0,
            dynamic_viscosity_pa_s: 0.040,
            specific_heat_j_kg_k: 1_950.0,
            entrained_gas_fraction_ref: 0.005,
            gas_ref_pressure_pa: 101_325.0,
            gas_polytropic_exponent: 1.4,
            cavitation_inception_sigma: 1.2,
            valid_pressure_pa: [1_000.0, 5.0e7],
            valid_temperature_k: [263.15, 393.15],
            authority: FluidCardAuthority::Estimated,
        }
    }

    /// Pure deaerated liquid water at 20 C for water-hammer G1 verification (Estimated card).
    #[must_use]
    pub fn deaerated_water_20c_estimate() -> Self {
        Self {
            fluid_id: "deaerated-water-20c".into(),
            density_kg_m3: 998.2,
            bulk_modulus_pa: 2.18e9,
            vapor_pressure_pa: 2_339.0,
            dynamic_viscosity_pa_s: 1.002e-3,
            specific_heat_j_kg_k: 4_182.0,
            entrained_gas_fraction_ref: 0.0,
            gas_ref_pressure_pa: 101_325.0,
            gas_polytropic_exponent: 1.4,
            cavitation_inception_sigma: 1.0,
            valid_pressure_pa: [500.0, 5.0e7],
            valid_temperature_k: [274.15, 368.15],
            authority: FluidCardAuthority::Estimated,
        }
    }

    /// Validate all fluid card parameters, domain bounds, and authority invariants.
    pub fn validate(&self) -> Result<(), HydraulicsError> {
        self.authority.validate()?;
        if self.fluid_id.trim().is_empty()
            || !self.density_kg_m3.is_finite()
            || self.density_kg_m3 <= 0.0
            || !self.bulk_modulus_pa.is_finite()
            || self.bulk_modulus_pa <= 0.0
            || !self.vapor_pressure_pa.is_finite()
            || self.vapor_pressure_pa < 0.0
            || !self.dynamic_viscosity_pa_s.is_finite()
            || self.dynamic_viscosity_pa_s <= 0.0
            || !self.specific_heat_j_kg_k.is_finite()
            || self.specific_heat_j_kg_k <= 0.0
            || !self.entrained_gas_fraction_ref.is_finite()
            || !(0.0..=0.2).contains(&self.entrained_gas_fraction_ref)
            || !self.gas_ref_pressure_pa.is_finite()
            || self.gas_ref_pressure_pa <= 0.0
            || !self.gas_polytropic_exponent.is_finite()
            || !(1.0..=1.67).contains(&self.gas_polytropic_exponent)
            || !self.cavitation_inception_sigma.is_finite()
            || self.cavitation_inception_sigma <= 0.0
            || !self.valid_pressure_pa[0].is_finite()
            || !self.valid_pressure_pa[1].is_finite()
            || self.valid_pressure_pa[0] <= 0.0
            || self.valid_pressure_pa[0] > self.valid_pressure_pa[1]
            || !self.valid_temperature_k[0].is_finite()
            || !self.valid_temperature_k[1].is_finite()
            || self.valid_temperature_k[0] <= 0.0
            || self.valid_temperature_k[0] > self.valid_temperature_k[1]
        {
            return Err(HydraulicsError::InvalidInput(
                "invalid HydraulicFluidCard parameters",
            ));
        }
        Ok(())
    }

    /// Verify `(pressure_pa, temperature_k)` lies within the declared card validity window.
    pub fn check_domain(
        &self,
        pressure_pa: f64,
        temperature_k: f64,
    ) -> Result<(), HydraulicsError> {
        self.validate()?;
        if !pressure_pa.is_finite()
            || pressure_pa < self.valid_pressure_pa[0]
            || pressure_pa > self.valid_pressure_pa[1]
        {
            return Err(HydraulicsError::ValidityDomainBreach {
                axis: "pressure_pa",
                observed: pressure_pa,
                min: self.valid_pressure_pa[0],
                max: self.valid_pressure_pa[1],
            });
        }
        if !temperature_k.is_finite()
            || temperature_k < self.valid_temperature_k[0]
            || temperature_k > self.valid_temperature_k[1]
        {
            return Err(HydraulicsError::ValidityDomainBreach {
                axis: "temperature_k",
                observed: temperature_k,
                min: self.valid_temperature_k[0],
                max: self.valid_temperature_k[1],
            });
        }
        Ok(())
    }

    /// Effective aerated-liquid tangent bulk modulus `K_eff(p)` [Pa] accounting for
    /// entrained/dissolved gas compliance (Merritt / Cho polytropic air-oil model).
    pub fn effective_bulk_modulus_pa(
        &self,
        pressure_pa: f64,
        temperature_k: f64,
    ) -> Result<f64, HydraulicsError> {
        self.check_domain(pressure_pa, temperature_k)?;
        if self.entrained_gas_fraction_ref == 0.0 {
            return Ok(self.bulk_modulus_pa);
        }
        let n = self.gas_polytropic_exponent;
        let alpha_p = self.entrained_gas_fraction_ref
            * det::pow(self.gas_ref_pressure_pa / pressure_pa, 1.0 / n);
        let r_gas = alpha_p / (1.0 - self.entrained_gas_fraction_ref + alpha_p);
        let inv_k_eff = (1.0 - r_gas) / self.bulk_modulus_pa + r_gas / (n * pressure_pa);
        Ok(1.0 / inv_k_eff)
    }

    /// Pure-fluid or aerated-fluid intrinsic acoustic speed `c = sqrt(K_eff / rho)` [m/s].
    pub fn sound_speed_m_s(
        &self,
        pressure_pa: f64,
        temperature_k: f64,
    ) -> Result<f64, HydraulicsError> {
        let k_eff = self.effective_bulk_modulus_pa(pressure_pa, temperature_k)?;
        Ok(det::sqrt(k_eff / self.density_kg_m3))
    }
}

/// Cavitation admission policy when local pressure approaches or falls below vapor pressure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CavitationPolicy {
    /// Emit an explicit [`CavitationInceptionReceipt`] classifying sub-cavitating, inception, or vapor-locked.
    AuditWithReceipt,
    /// Strictly refuse any single-phase liquid state at or below vapor pressure (`p <= p_v`).
    RefuseBelowVaporPressure,
}

/// Cavitation regime classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CavitationRegime {
    /// Safe single-phase liquid (`p > p_v` and `sigma_cav > sigma_crit`).
    SubCavitating,
    /// Cavitation inception envelope crossed (`p > p_v` but `sigma_cav <= sigma_crit`).
    Inception,
    /// Local static pressure reached or fell below saturation vapor pressure (`p <= p_v`).
    VaporLocked,
}

/// Typed cavitation inception audit receipt carrying fluid card validity & authority.
#[derive(Debug, Clone, PartialEq)]
pub struct CavitationInceptionReceipt {
    /// Local static pressure [Pa].
    pub local_pressure_pa: f64,
    /// Fluid vapor pressure `p_v` [Pa].
    pub vapor_pressure_pa: f64,
    /// Cavitation number `sigma = (p - p_v) / (0.5 * rho * u^2)`
    /// (saturated to finite `1.0e30` when `0.5 * rho * u^2 <= 1.0e-18` and `p > p_v`).
    pub cavitation_number: f64,
    /// Card critical inception cavitation number `sigma_crit`.
    pub critical_sigma: f64,
    /// Classified cavitation regime.
    pub regime: CavitationRegime,
    /// Fluid card authority carried verbatim.
    pub authority: FluidCardAuthority,
}

/// Audit local cavitation inception against a [`HydraulicFluidCard`] and [`CavitationPolicy`].
pub fn audit_cavitation_inception(
    fluid: &HydraulicFluidCard,
    local_pressure_pa: f64,
    local_velocity_m_s: f64,
    temperature_k: f64,
    policy: CavitationPolicy,
) -> Result<CavitationInceptionReceipt, HydraulicsError> {
    fluid.check_domain(local_pressure_pa, temperature_k)?;
    if !local_velocity_m_s.is_finite() {
        return Err(HydraulicsError::InvalidInput(
            "local_velocity_m_s must be finite",
        ));
    }
    if local_pressure_pa <= fluid.vapor_pressure_pa {
        if policy == CavitationPolicy::RefuseBelowVaporPressure {
            return Err(HydraulicsError::CavitationRefused {
                pressure_pa: local_pressure_pa,
                vapor_pressure_pa: fluid.vapor_pressure_pa,
            });
        }
        return Ok(CavitationInceptionReceipt {
            local_pressure_pa,
            vapor_pressure_pa: fluid.vapor_pressure_pa,
            cavitation_number: 0.0,
            critical_sigma: fluid.cavitation_inception_sigma,
            regime: CavitationRegime::VaporLocked,
            authority: fluid.authority.clone(),
        });
    }
    let q_dyn = 0.5 * fluid.density_kg_m3 * local_velocity_m_s * local_velocity_m_s;
    if !q_dyn.is_finite() {
        return Err(HydraulicsError::InvalidInput(
            "dynamic pressure overflowed finite range",
        ));
    }
    let sigma = if q_dyn > 1.0e-18 {
        (local_pressure_pa - fluid.vapor_pressure_pa) / q_dyn
    } else {
        1.0e30
    };
    let regime = if sigma <= fluid.cavitation_inception_sigma {
        CavitationRegime::Inception
    } else {
        CavitationRegime::SubCavitating
    };
    Ok(CavitationInceptionReceipt {
        local_pressure_pa,
        vapor_pressure_pa: fluid.vapor_pressure_pa,
        cavitation_number: sigma,
        critical_sigma: fluid.cavitation_inception_sigma,
        regime,
        authority: fluid.authority.clone(),
    })
}

// ---------------------------------------------------------------------------
// 2. Compliant Pipeline & Method-of-Characteristics Water-Hammer G1 Solver
// ---------------------------------------------------------------------------

/// Compliant elastic circular pipeline specification.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CompliantPipeSpec {
    /// Pipeline length `L > 0` [m].
    pub length_m: f64,
    /// Internal bore diameter `D > 0` [m].
    pub diameter_m: f64,
    /// Pipe wall thickness `e > 0` [m].
    pub wall_thickness_m: f64,
    /// Pipe wall Young's modulus `E_pipe > 0` [Pa] (`f64::INFINITY` is disallowed; use large finite rigid modulus).
    pub wall_youngs_modulus_pa: f64,
    /// Darcy-Weisbach friction factor `f_D >= 0` (`0.0` for frictionless Joukowsky oracle).
    pub darcy_friction_factor: f64,
}

impl CompliantPipeSpec {
    /// Validate pipeline geometry and stiffness.
    pub fn validate(&self) -> Result<(), HydraulicsError> {
        if !self.length_m.is_finite()
            || self.length_m <= 0.0
            || !self.diameter_m.is_finite()
            || self.diameter_m <= 0.0
            || !self.wall_thickness_m.is_finite()
            || self.wall_thickness_m <= 0.0
            || !self.wall_youngs_modulus_pa.is_finite()
            || self.wall_youngs_modulus_pa <= 0.0
            || !self.darcy_friction_factor.is_finite()
            || self.darcy_friction_factor < 0.0
        {
            return Err(HydraulicsError::InvalidInput(
                "invalid CompliantPipeSpec parameters",
            ));
        }
        Ok(())
    }

    /// Cross-sectional flow area `A = pi * D^2 / 4` [m^2].
    #[must_use]
    pub fn area_m2(&self) -> f64 {
        0.25 * PI * self.diameter_m * self.diameter_m
    }

    /// Korteweg-Moens compliant-line pressure wave speed [m/s]:
    /// `a = sqrt(K_eff / (rho * (1 + (D / e) * (K_eff / E_pipe))))`.
    pub fn wave_speed_m_s(
        &self,
        fluid: &HydraulicFluidCard,
        ref_pressure_pa: f64,
        temperature_k: f64,
    ) -> Result<f64, HydraulicsError> {
        self.validate()?;
        let k_eff = fluid.effective_bulk_modulus_pa(ref_pressure_pa, temperature_k)?;
        let wall_compliance = (self.diameter_m / self.wall_thickness_m)
            * (k_eff / self.wall_youngs_modulus_pa);
        Ok(det::sqrt(k_eff / (fluid.density_kg_m3 * (1.0 + wall_compliance))))
    }
}

/// Receipt from a 1-D Method-of-Characteristics (MOC) water-hammer transient simulation.
#[derive(Debug, Clone, PartialEq)]
pub struct WaterHammerMocReceipt {
    /// Computed Korteweg-Moens compliant-line acoustic wave speed `a` [m/s].
    pub wave_speed_m_s: f64,
    /// Exact Joukowsky rapid-closure pressure surge `Delta_p_J = rho * a * u_0` [Pa].
    pub joukowsky_surge_pa: f64,
    /// Simulated peak pressure at the downstream valve [Pa].
    pub peak_valve_pressure_pa: f64,
    /// Simulated minimum pressure at the downstream valve [Pa].
    pub min_valve_pressure_pa: f64,
    /// Simulated pressure rise above steady initial valve pressure [Pa].
    pub observed_surge_pa: f64,
    /// Relative error `|observed_surge_pa - joukowsky_surge_pa| / joukowsky_surge_pa`
    /// (meaningful on rapid frictionless closure `t_close < 2*L/a`).
    pub joukowsky_rel_err: f64,
    /// True if any pipeline node dropped to or below `p_vapor`.
    pub cavitation_detected: bool,
    /// Number of MOC time steps executed.
    pub steps_executed: usize,
    /// Time history `(t_s, p_valve_pa)` recorded at the downstream valve.
    pub valve_pressure_trace: Vec<(f64, f64)>,
}

/// Simulate a 1-D compliant-line reservoir-pipe-valve water-hammer transient via exact
/// Method of Characteristics (`dt = dx / a`, Courant number = 1.0), enforcing cavitation
/// policy and comparing rapid closure against the Joukowsky closed-form G1 oracle.
#[allow(clippy::too_many_arguments)]
pub fn simulate_water_hammer_moc(
    fluid: &HydraulicFluidCard,
    pipe: &CompliantPipeSpec,
    reservoir_pressure_pa: f64,
    temperature_k: f64,
    initial_velocity_m_s: f64,
    valve_close_time_s: f64,
    reaches: usize,
    total_time_s: f64,
    cavitation_policy: CavitationPolicy,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<WaterHammerMocReceipt, HydraulicsError> {
    if cancelled() {
        return Err(HydraulicsError::Cancelled);
    }
    fluid.check_domain(reservoir_pressure_pa, temperature_k)?;
    pipe.validate()?;
    if !initial_velocity_m_s.is_finite()
        || initial_velocity_m_s <= 0.0
        || !valve_close_time_s.is_finite()
        || valve_close_time_s < 0.0
        || !total_time_s.is_finite()
        || total_time_s <= 0.0
    {
        return Err(HydraulicsError::InvalidInput(
            "invalid water-hammer velocity, closure time, or duration",
        ));
    }
    if reaches < 2 || reaches > MAX_HYDRAULIC_REACHES {
        return Err(HydraulicsError::LimitExceeded {
            what: "water-hammer pipe reaches",
            offered: reaches,
            limit: MAX_HYDRAULIC_REACHES,
        });
    }

    let a = pipe.wave_speed_m_s(fluid, reservoir_pressure_pa, temperature_k)?;
    let rho = fluid.density_kg_m3;
    let dx = pipe.length_m / (reaches as f64);
    let dt = dx / a;
    let steps_f = (total_time_s / dt).ceil();
    if !steps_f.is_finite() {
        return Err(HydraulicsError::InvalidInput(
            "water-hammer MOC time-step count overflowed finite range",
        ));
    }
    let n_steps = steps_f as usize;
    if n_steps == 0 || n_steps > MAX_HYDRAULIC_STEPS {
        return Err(HydraulicsError::LimitExceeded {
            what: "water-hammer MOC time steps",
            offered: n_steps,
            limit: MAX_HYDRAULIC_STEPS,
        });
    }

    // Steady initial hydraulic grade line: p(x) = p_res - (f * rho * u0^2 / (2 * D)) * x
    let n_nodes = reaches + 1;
    let dp_dx_fric =
        pipe.darcy_friction_factor * rho * initial_velocity_m_s * initial_velocity_m_s
            / (2.0 * pipe.diameter_m);
    let mut p = Vec::with_capacity(n_nodes);
    let mut u = vec![initial_velocity_m_s; n_nodes];
    let mut cav_detected = false;
    for i in 0..n_nodes {
        let pi = reservoir_pressure_pa - dp_dx_fric * (i as f64) * dx;
        if !pi.is_finite() {
            return Err(HydraulicsError::InvalidInput(
                "initial hydraulic grade line overflowed finite range",
            ));
        }
        if pi <= fluid.vapor_pressure_pa {
            cav_detected = true;
            if cavitation_policy == CavitationPolicy::RefuseBelowVaporPressure {
                return Err(HydraulicsError::CavitationRefused {
                    pressure_pa: pi,
                    vapor_pressure_pa: fluid.vapor_pressure_pa,
                });
            }
        }
        p.push(pi);
    }
    let p_valve_init = p[reaches];
    let z_char = rho * a; // characteristic acoustic impedance [Pa / (m/s)]
    let fric_coeff = pipe.darcy_friction_factor * rho * dx / (2.0 * pipe.diameter_m);

    let mut p_next = vec![0.0_f64; n_nodes];
    let mut u_next = vec![0.0_f64; n_nodes];
    let mut peak_p = p_valve_init;
    let mut min_p = p_valve_init;
    let mut trace = Vec::with_capacity(n_steps + 1);
    trace.push((0.0, p_valve_init));

    for step in 1..=n_steps {
        if step % 256 == 0 && cancelled() {
            return Err(HydraulicsError::Cancelled);
        }
        let t = (step as f64) * dt;

        // Upstream reservoir node 0: p_0 = p_res, C- characteristic from node 1:
        // p_0 - z_char * u_0 = p_1 - z_char * u_1 + fric * u_1 * |u_1|
        let cm_0 = p[1] - z_char * u[1] + fric_coeff * u[1] * u[1].abs();
        p_next[0] = reservoir_pressure_pa;
        u_next[0] = (reservoir_pressure_pa - cm_0) / z_char;

        // Interior nodes 1..reaches: exact intersection of C+ (from i-1) and C- (from i+1):
        for i in 1..reaches {
            let cp = p[i - 1] + z_char * u[i - 1] - fric_coeff * u[i - 1] * u[i - 1].abs();
            let cm = p[i + 1] - z_char * u[i + 1] + fric_coeff * u[i + 1] * u[i + 1].abs();
            p_next[i] = 0.5 * (cp + cm);
            u_next[i] = (cp - cm) / (2.0 * z_char);
        }

        // Downstream closing valve node `reaches`: linear velocity ramp u_valve(t) -> 0 over t_close:
        let cp_n = p[reaches - 1] + z_char * u[reaches - 1]
            - fric_coeff * u[reaches - 1] * u[reaches - 1].abs();
        let u_valve = if valve_close_time_s == 0.0 || t >= valve_close_time_s {
            0.0
        } else {
            initial_velocity_m_s * (1.0 - t / valve_close_time_s)
        };
        u_next[reaches] = u_valve;
        p_next[reaches] = cp_n - z_char * u_valve;

        for (&pi, &ui) in p_next.iter().zip(&u_next) {
            if !pi.is_finite() || !ui.is_finite() {
                return Err(HydraulicsError::InvalidInput(
                    "water-hammer MOC state overflowed finite range",
                ));
            }
            if pi <= fluid.vapor_pressure_pa {
                cav_detected = true;
                if cavitation_policy == CavitationPolicy::RefuseBelowVaporPressure {
                    return Err(HydraulicsError::CavitationRefused {
                        pressure_pa: pi,
                        vapor_pressure_pa: fluid.vapor_pressure_pa,
                    });
                }
            }
        }
        p.copy_from_slice(&p_next);
        u.copy_from_slice(&u_next);
        peak_p = peak_p.max(p[reaches]);
        min_p = min_p.min(p[reaches]);
        trace.push((t, p[reaches]));
    }

    let joukowsky_surge_pa = rho * a * initial_velocity_m_s;
    let observed_surge_pa = peak_p - p_valve_init;
    let joukowsky_rel_err = (observed_surge_pa - joukowsky_surge_pa).abs() / joukowsky_surge_pa;

    Ok(WaterHammerMocReceipt {
        wave_speed_m_s: a,
        joukowsky_surge_pa,
        peak_valve_pressure_pa: peak_p,
        min_valve_pressure_pa: min_p,
        observed_surge_pa,
        joukowsky_rel_err,
        cavitation_detected: cav_detected,
        steps_executed: n_steps,
        valve_pressure_trace: trace,
    })
}

/// Physical boundary condition at one end of a 1-D compliant water-hammer pipe
/// (`frankensim-rc-1109-root-3gc12.29.77`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PipeEndBoundary {
    /// Open constant-pressure end (reflects pressure waves with inverted sign).
    Open {
        /// Static boundary pressure [Pa].
        pressure_pa: f64,
    },
    /// Dead-end impermeable wall (`u = 0`; reflects pressure waves with same sign).
    Closed,
    /// Constant-head reservoir / tank (reflects pressure waves with inverted sign).
    Tank {
        /// Reservoir static pressure [Pa].
        pressure_pa: f64,
    },
    /// Linearly closing valve ramping axial velocity from `initial_velocity_m_s` to `0`
    /// over `closing_time_s` (`0.0` for instantaneous slam closure).
    Valve {
        /// Valve closing duration `t_close >= 0` [s].
        closing_time_s: f64,
        /// Initial axial flow velocity through the valve [m/s] (positive left-to-right).
        initial_velocity_m_s: f64,
    },
}

/// Initial pressure and velocity profile along a 1-D compliant water-hammer pipe.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PipeInitialProfile {
    /// Steady hydraulic grade line starting from `left_pressure_pa` at `x = 0`
    /// with uniform axial velocity `velocity_m_s`.
    Steady {
        /// Upstream static pressure at `x = 0` [Pa].
        left_pressure_pa: f64,
        /// Uniform axial flow velocity [m/s].
        velocity_m_s: f64,
    },
    /// Two-state diaphragm / pulse step at `diaphragm_x_m` for reflection tests.
    Step {
        /// Step position `0 < diaphragm_x_m < length_m` [m].
        diaphragm_x_m: f64,
        /// Initial static pressure for `x <= diaphragm_x_m` [Pa].
        left_pressure_pa: f64,
        /// Initial axial velocity for `x <= diaphragm_x_m` [m/s].
        left_velocity_m_s: f64,
        /// Initial static pressure for `x > diaphragm_x_m` [Pa].
        right_pressure_pa: f64,
        /// Initial axial velocity for `x > diaphragm_x_m` [m/s].
        right_velocity_m_s: f64,
    },
}

/// Pressure time-series trace at one requested axial probe position along the pipe.
#[derive(Debug, Clone, PartialEq)]
pub struct WaterHammerProbeTrace {
    /// Requested axial position [m].
    pub requested_position_m: f64,
    /// Nearest MOC grid node axial position [m].
    pub actual_position_m: f64,
    /// MOC node index `0..=reaches`.
    pub node_index: usize,
    /// `(time_s, pressure_pa)` samples along the run.
    pub samples: Vec<(f64, f64)>,
}

/// Complete receipt for a general two-end 1-D Method-of-Characteristics pipe transient.
#[derive(Debug, Clone, PartialEq)]
pub struct WaterHammerPipeReport {
    /// Korteweg-Moens compliant-line pressure wave speed `a` [m/s].
    pub wave_speed_m_s: f64,
    /// Grid reach width `dx = L / reaches` [m].
    pub dx_m: f64,
    /// Exact Courant-1 timestep `dt = dx / a` [s].
    pub dt_s: f64,
    /// Number of MOC steps executed.
    pub steps_executed: usize,
    /// Global peak static pressure observed anywhere in the pipe [Pa].
    pub peak_pressure_pa: f64,
    /// Axial position of the global peak pressure [m].
    pub peak_pressure_position_m: f64,
    /// Timestamp of the global peak pressure [s].
    pub peak_pressure_time_s: f64,
    /// Global minimum static pressure observed anywhere in the pipe [Pa].
    pub min_pressure_pa: f64,
    /// Closed-form Joukowsky surge `rho * a * |u_0|` [Pa] for the initial velocity.
    pub joukowsky_reference_pa: f64,
    /// Whether any node dropped to or below fluid vapor pressure.
    pub cavitation_detected: bool,
    /// Initial fluid mass inside the pipe (using linear acoustic compressibility around `p_ref`) [kg].
    pub initial_mass_kg: f64,
    /// Final fluid mass inside the pipe [kg].
    pub final_mass_kg: f64,
    /// Time-integrated net mass entering through both pipe ends [kg].
    pub net_boundary_mass_in_kg: f64,
    /// Mass balance residual `final_mass - initial_mass - net_boundary_mass_in` [kg].
    pub mass_balance_residual_kg: f64,
    /// Initial acoustic-elastic plus kinetic wave energy [J].
    pub initial_energy_j: f64,
    /// Final acoustic-elastic plus kinetic wave energy [J].
    pub final_energy_j: f64,
    /// Time-integrated net acoustic boundary pressure work entering both ends [J].
    pub boundary_work_in_j: f64,
    /// Time-integrated Darcy friction dissipation [J].
    pub friction_dissipation_j: f64,
    /// Acoustic energy balance residual `final_E - initial_E - work_in + dissipation` [J].
    pub energy_balance_residual_j: f64,
    /// Recorded pressure traces at every requested probe position.
    pub probes: Vec<WaterHammerProbeTrace>,
}

/// Simulate a general two-end 1-D compliant-pipe water-hammer transient via
/// exact Courant-1 Method of Characteristics (`dt = dx / a`), supporting open,
/// closed, tank, and closing-valve boundary conditions at either end, multi-point
/// pressure probes, and explicit acoustic mass & energy balance audits
/// (`frankensim-rc-1109-root-3gc12.29.77`).
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn simulate_water_hammer_pipe_moc(
    fluid: &HydraulicFluidCard,
    pipe: &CompliantPipeSpec,
    temperature_k: f64,
    left: PipeEndBoundary,
    right: PipeEndBoundary,
    initial: PipeInitialProfile,
    reaches: usize,
    total_time_s: f64,
    probe_positions_m: &[f64],
    cavitation_policy: CavitationPolicy,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<WaterHammerPipeReport, HydraulicsError> {
    if cancelled() {
        return Err(HydraulicsError::Cancelled);
    }
    pipe.validate()?;
    if !total_time_s.is_finite() || total_time_s <= 0.0 {
        return Err(HydraulicsError::InvalidInput(
            "water-hammer total_time_s must be finite and positive",
        ));
    }
    if reaches < 2 || reaches > MAX_HYDRAULIC_REACHES {
        return Err(HydraulicsError::LimitExceeded {
            what: "water-hammer pipe reaches",
            offered: reaches,
            limit: MAX_HYDRAULIC_REACHES,
        });
    }
    let ref_pressure_pa = match initial {
        PipeInitialProfile::Steady {
            left_pressure_pa, ..
        } => left_pressure_pa,
        PipeInitialProfile::Step {
            left_pressure_pa,
            right_pressure_pa,
            ..
        } => 0.5 * (left_pressure_pa + right_pressure_pa),
    };
    fluid.check_domain(ref_pressure_pa, temperature_k)?;

    let a = pipe.wave_speed_m_s(fluid, ref_pressure_pa, temperature_k)?;
    let rho = fluid.density_kg_m3;
    let area = pipe.area_m2();
    let dx = pipe.length_m / (reaches as f64);
    let dt = dx / a;
    let n_steps = (total_time_s / dt).ceil() as usize;
    if n_steps == 0 || n_steps > MAX_HYDRAULIC_STEPS {
        return Err(HydraulicsError::LimitExceeded {
            what: "water-hammer MOC time steps",
            offered: n_steps,
            limit: MAX_HYDRAULIC_STEPS,
        });
    }

    let n_nodes = reaches + 1;
    let mut p = vec![0.0_f64; n_nodes];
    let mut u = vec![0.0_f64; n_nodes];
    let init_u_ref = match initial {
        PipeInitialProfile::Steady {
            left_pressure_pa,
            velocity_m_s,
        } => {
            if !left_pressure_pa.is_finite() || !velocity_m_s.is_finite() {
                return Err(HydraulicsError::InvalidInput(
                    "steady water-hammer initial pressure and velocity must be finite",
                ));
            }
            let dp_dx = pipe.darcy_friction_factor * rho * velocity_m_s * velocity_m_s.abs()
                / (2.0 * pipe.diameter_m);
            for i in 0..n_nodes {
                p[i] = left_pressure_pa - dp_dx * (i as f64) * dx;
                u[i] = velocity_m_s;
            }
            velocity_m_s.abs()
        }
        PipeInitialProfile::Step {
            diaphragm_x_m,
            left_pressure_pa,
            left_velocity_m_s,
            right_pressure_pa,
            right_velocity_m_s,
        } => {
            if ![
                diaphragm_x_m,
                left_pressure_pa,
                left_velocity_m_s,
                right_pressure_pa,
                right_velocity_m_s,
            ]
            .into_iter()
            .all(f64::is_finite)
                || !(0.0 < diaphragm_x_m && diaphragm_x_m < pipe.length_m)
            {
                return Err(HydraulicsError::InvalidInput(
                    "invalid step initial profile for water-hammer pipe",
                ));
            }
            for i in 0..n_nodes {
                let x = (i as f64) * dx;
                if x <= diaphragm_x_m {
                    p[i] = left_pressure_pa;
                    u[i] = left_velocity_m_s;
                } else {
                    p[i] = right_pressure_pa;
                    u[i] = right_velocity_m_s;
                }
            }
            left_velocity_m_s.abs().max(right_velocity_m_s.abs())
        }
    };

    let check_boundary = |b: PipeEndBoundary| -> Result<(), HydraulicsError> {
        match b {
            PipeEndBoundary::Open { pressure_pa } | PipeEndBoundary::Tank { pressure_pa } => {
                if !pressure_pa.is_finite() || pressure_pa <= 0.0 {
                    return Err(HydraulicsError::InvalidInput(
                        "open/tank boundary pressure must be positive and finite",
                    ));
                }
            }
            PipeEndBoundary::Closed => {}
            PipeEndBoundary::Valve {
                closing_time_s,
                initial_velocity_m_s,
            } => {
                if !closing_time_s.is_finite()
                    || closing_time_s < 0.0
                    || !initial_velocity_m_s.is_finite()
                {
                    return Err(HydraulicsError::InvalidInput(
                        "valve boundary requires finite nonnegative closing_time_s and finite velocity",
                    ));
                }
            }
        }
        Ok(())
    };
    check_boundary(left)?;
    check_boundary(right)?;

    let mut probes: Vec<WaterHammerProbeTrace> = Vec::with_capacity(probe_positions_m.len());
    for &pos in probe_positions_m {
        if !pos.is_finite() || pos < 0.0 || pos > pipe.length_m * (1.0 + 1e-12) {
            return Err(HydraulicsError::InvalidInput(
                "probe position must lie within [0, pipe.length_m]",
            ));
        }
        let idx = ((pos / dx).round() as usize).min(reaches);
        let mut samples = Vec::with_capacity(n_steps + 1);
        samples.push((0.0, p[idx]));
        probes.push(WaterHammerProbeTrace {
            requested_position_m: pos,
            actual_position_m: (idx as f64) * dx,
            node_index: idx,
            samples,
        });
    }

    let z_char = rho * a;
    let fric_coeff = pipe.darcy_friction_factor * rho * dx / (2.0 * pipe.diameter_m);
    let inv_rho_a2 = 1.0 / (rho * a * a);

    // Trapezoidal integral along nodes 0..=reaches (weight 0.5 at ends, 1.0 interior).
    let pipe_mass = |p_arr: &[f64]| -> f64 {
        let mut sum = 0.0;
        for (i, &pi) in p_arr.iter().enumerate() {
            let w = if i == 0 || i == reaches { 0.5 } else { 1.0 };
            let rho_eff = rho * (1.0 + (pi - ref_pressure_pa) * inv_rho_a2);
            sum += w * rho_eff * area * dx;
        }
        sum
    };
    let pipe_energy = |p_arr: &[f64], u_arr: &[f64]| -> f64 {
        let mut sum = 0.0;
        for i in 0..n_nodes {
            let w = if i == 0 || i == reaches { 0.5 } else { 1.0 };
            let dp = p_arr[i] - ref_pressure_pa;
            let e_density = 0.5 * rho * u_arr[i] * u_arr[i] + 0.5 * dp * dp * inv_rho_a2;
            sum += w * e_density * area * dx;
        }
        sum
    };

    let initial_mass_kg = pipe_mass(&p);
    let initial_energy_j = pipe_energy(&p, &u);
    let mut net_boundary_mass_in_kg = 0.0_f64;
    let mut boundary_work_in_j = 0.0_f64;
    let mut friction_dissipation_j = 0.0_f64;

    let mut cav_detected = false;
    let mut peak_p = f64::NEG_INFINITY;
    let mut peak_pos = 0.0_f64;
    let mut peak_t = 0.0_f64;
    let mut min_p = f64::INFINITY;
    for (i, &pi) in p.iter().enumerate() {
        if pi > peak_p {
            peak_p = pi;
            peak_pos = (i as f64) * dx;
            peak_t = 0.0;
        }
        min_p = min_p.min(pi);
        if pi <= fluid.vapor_pressure_pa {
            cav_detected = true;
            if cavitation_policy == CavitationPolicy::RefuseBelowVaporPressure {
                return Err(HydraulicsError::CavitationRefused {
                    pressure_pa: pi,
                    vapor_pressure_pa: fluid.vapor_pressure_pa,
                });
            }
        }
    }

    let mut p_next = vec![0.0_f64; n_nodes];
    let mut u_next = vec![0.0_f64; n_nodes];

    for step in 1..=n_steps {
        if step % 256 == 0 && cancelled() {
            return Err(HydraulicsError::Cancelled);
        }
        let t = (step as f64) * dt;

        // Left boundary node 0 via incoming C- characteristic from node 1.
        let cm_0 = p[1] - z_char * u[1] + fric_coeff * u[1] * u[1].abs();
        match left {
            PipeEndBoundary::Open { pressure_pa } | PipeEndBoundary::Tank { pressure_pa } => {
                p_next[0] = pressure_pa;
                u_next[0] = (pressure_pa - cm_0) / z_char;
            }
            PipeEndBoundary::Closed => {
                u_next[0] = 0.0;
                p_next[0] = cm_0;
            }
            PipeEndBoundary::Valve {
                closing_time_s,
                initial_velocity_m_s,
            } => {
                let u_v = if closing_time_s == 0.0 || t >= closing_time_s {
                    0.0
                } else {
                    initial_velocity_m_s * (1.0 - t / closing_time_s)
                };
                u_next[0] = u_v;
                p_next[0] = cm_0 + z_char * u_v;
            }
        }

        // Interior nodes 1..reaches via exact C+ / C- intersection.
        for i in 1..reaches {
            let cp = p[i - 1] + z_char * u[i - 1] - fric_coeff * u[i - 1] * u[i - 1].abs();
            let cm = p[i + 1] - z_char * u[i + 1] + fric_coeff * u[i + 1] * u[i + 1].abs();
            p_next[i] = 0.5 * (cp + cm);
            u_next[i] = (cp - cm) / (2.0 * z_char);
        }

        // Right boundary node `reaches` via incoming C+ characteristic from node `reaches - 1`.
        let cp_n = p[reaches - 1] + z_char * u[reaches - 1]
            - fric_coeff * u[reaches - 1] * u[reaches - 1].abs();
        match right {
            PipeEndBoundary::Open { pressure_pa } | PipeEndBoundary::Tank { pressure_pa } => {
                p_next[reaches] = pressure_pa;
                u_next[reaches] = (cp_n - pressure_pa) / z_char;
            }
            PipeEndBoundary::Closed => {
                u_next[reaches] = 0.0;
                p_next[reaches] = cp_n;
            }
            PipeEndBoundary::Valve {
                closing_time_s,
                initial_velocity_m_s,
            } => {
                let u_v = if closing_time_s == 0.0 || t >= closing_time_s {
                    0.0
                } else {
                    initial_velocity_m_s * (1.0 - t / closing_time_s)
                };
                u_next[reaches] = u_v;
                p_next[reaches] = cp_n - z_char * u_v;
            }
        }

        // Trapezoidal boundary mass & acoustic-energy work flux across step [t-dt, t].
        let u0_mid = 0.5 * (u[0] + u_next[0]);
        let un_mid = 0.5 * (u[reaches] + u_next[reaches]);
        net_boundary_mass_in_kg += rho * area * (u0_mid - un_mid) * dt;

        let work_left = 0.5
            * ((p[0] - ref_pressure_pa) * u[0] + (p_next[0] - ref_pressure_pa) * u_next[0]);
        let work_right = 0.5
            * ((p[reaches] - ref_pressure_pa) * u[reaches]
                + (p_next[reaches] - ref_pressure_pa) * u_next[reaches]);
        boundary_work_in_j += area * (work_left - work_right) * dt;

        if pipe.darcy_friction_factor > 0.0 {
            let mut diss_rate = 0.0;
            for i in 0..n_nodes {
                let w = if i == 0 || i == reaches { 0.5 } else { 1.0 };
                let u_mid = 0.5 * (u[i] + u_next[i]);
                diss_rate += w
                    * (pipe.darcy_friction_factor * rho * u_mid.abs() * u_mid * u_mid
                        / (2.0 * pipe.diameter_m))
                    * area
                    * dx;
            }
            friction_dissipation_j += diss_rate * dt;
        }

        for (i, (&pi, &ui)) in p_next.iter().zip(&u_next).enumerate() {
            if !pi.is_finite() || !ui.is_finite() {
                return Err(HydraulicsError::InvalidInput(
                    "water-hammer MOC state overflowed finite range",
                ));
            }
            if pi > peak_p {
                peak_p = pi;
                peak_pos = (i as f64) * dx;
                peak_t = t;
            }
            min_p = min_p.min(pi);
            if pi <= fluid.vapor_pressure_pa {
                cav_detected = true;
                if cavitation_policy == CavitationPolicy::RefuseBelowVaporPressure {
                    return Err(HydraulicsError::CavitationRefused {
                        pressure_pa: pi,
                        vapor_pressure_pa: fluid.vapor_pressure_pa,
                    });
                }
            }
        }

        p.copy_from_slice(&p_next);
        u.copy_from_slice(&u_next);
        for probe in &mut probes {
            probe.samples.push((t, p[probe.node_index]));
        }
    }

    let final_mass_kg = pipe_mass(&p);
    let final_energy_j = pipe_energy(&p, &u);
    let mass_balance_residual_kg = final_mass_kg - initial_mass_kg - net_boundary_mass_in_kg;
    let energy_balance_residual_j =
        final_energy_j - initial_energy_j - boundary_work_in_j + friction_dissipation_j;
    let joukowsky_reference_pa = rho * a * init_u_ref;

    Ok(WaterHammerPipeReport {
        wave_speed_m_s: a,
        dx_m: dx,
        dt_s: dt,
        steps_executed: n_steps,
        peak_pressure_pa: peak_p,
        peak_pressure_position_m: peak_pos,
        peak_pressure_time_s: peak_t,
        min_pressure_pa: min_p,
        joukowsky_reference_pa,
        cavitation_detected: cav_detected,
        initial_mass_kg,
        final_mass_kg,
        net_boundary_mass_in_kg,
        mass_balance_residual_kg,
        initial_energy_j,
        final_energy_j,
        boundary_work_in_j,
        friction_dissipation_j,
        energy_balance_residual_j,
        probes,
    })
}

// ---------------------------------------------------------------------------
// 3. Hydraulic Accumulator, Valves/Orifices/Leakage & Coupled Actuator Step
// ---------------------------------------------------------------------------

/// Gas-charged polytropic hydraulic accumulator (`p * V_gas^n = p_0 * V_0^n`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HydraulicAccumulator {
    /// Total gas pre-charge volume `V_0 > 0` [m^3].
    pub precharge_volume_m3: f64,
    /// Gas pre-charge pressure `p_0 > 0` [Pa].
    pub precharge_pressure_pa: f64,
    /// Polytropic gas exponent `n in [1.0, 1.67]` (1.4 adiabatic N2).
    pub polytropic_exponent: f64,
}

impl HydraulicAccumulator {
    /// Validate accumulator sizing.
    pub fn validate(&self) -> Result<(), HydraulicsError> {
        if !self.precharge_volume_m3.is_finite()
            || self.precharge_volume_m3 <= 0.0
            || !self.precharge_pressure_pa.is_finite()
            || self.precharge_pressure_pa <= 0.0
            || !self.polytropic_exponent.is_finite()
            || !(1.0..=1.67).contains(&self.polytropic_exponent)
        {
            return Err(HydraulicsError::InvalidInput(
                "invalid HydraulicAccumulator parameters",
            ));
        }
        Ok(())
    }

    /// Stored liquid volume `V_fluid(p) = V_0 * (1 - (p_0 / p)^(1/n))` [m^3] (`0` for `p <= p_0`).
    pub fn stored_fluid_volume_m3(&self, pressure_pa: f64) -> Result<f64, HydraulicsError> {
        self.validate()?;
        if !pressure_pa.is_finite() || pressure_pa <= 0.0 {
            return Err(HydraulicsError::InvalidInput("pressure_pa must be positive finite"));
        }
        if pressure_pa <= self.precharge_pressure_pa {
            return Ok(0.0);
        }
        let v_gas = self.precharge_volume_m3
            * det::pow(self.precharge_pressure_pa / pressure_pa, 1.0 / self.polytropic_exponent);
        Ok((self.precharge_volume_m3 - v_gas).max(0.0))
    }

    /// Hydraulic capacitance `C_acc(p) = dV_fluid/dp` [m^3/Pa] for `p > p_0`.
    pub fn capacitance_m3_per_pa(&self, pressure_pa: f64) -> Result<f64, HydraulicsError> {
        self.validate()?;
        if !pressure_pa.is_finite() || pressure_pa <= 0.0 {
            return Err(HydraulicsError::InvalidInput("pressure_pa must be positive finite"));
        }
        if pressure_pa <= self.precharge_pressure_pa {
            return Ok(0.0);
        }
        let v_gas = self.precharge_volume_m3
            * det::pow(self.precharge_pressure_pa / pressure_pa, 1.0 / self.polytropic_exponent);
        Ok(v_gas / (self.polytropic_exponent * pressure_pa))
    }

    /// Exact stored pneumatic compression energy `integral_{V_gas}^{V_0} p dV` [J] relative to `p_0`.
    pub fn stored_energy_j(&self, pressure_pa: f64) -> Result<f64, HydraulicsError> {
        self.validate()?;
        if !pressure_pa.is_finite() || pressure_pa <= 0.0 {
            return Err(HydraulicsError::InvalidInput("pressure_pa must be positive finite"));
        }
        if pressure_pa <= self.precharge_pressure_pa {
            return Ok(0.0);
        }
        let n = self.polytropic_exponent;
        let ln_p_ratio = det::ln(pressure_pa / self.precharge_pressure_pa);
        let ln_v_ratio = ln_p_ratio / n; // ln(V_0 / V_gas) > 0
        let x = (n - 1.0) * ln_v_ratio;
        let pv0 = self.precharge_pressure_pa * self.precharge_volume_m3;
        if x.abs() < 1.0e-4 {
            // Cancellation-free Taylor series for (exp(x) - 1) / (n - 1) = ln_v_ratio * (1 + x/2 + ...):
            let poly = 1.0 + x * (0.5 + x * (1.0 / 6.0 + x * (1.0 / 24.0 + x / 120.0)));
            Ok(pv0 * ln_v_ratio * poly)
        } else {
            let v_gas = self.precharge_volume_m3 * det::exp(-ln_v_ratio);
            Ok((pressure_pa * v_gas - pv0) / (n - 1.0))
        }
    }
}

/// Hydraulic resistive/valve component family.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum HydraulicValveKind {
    /// Sharp-edged turbulent orifice (`Q = C_d * A * sign(dp) * sqrt(2 |dp| / rho)`).
    Orifice {
        /// Effective orifice area `A >= 0` [m^2].
        area_m2: f64,
        /// Discharge coefficient `C_d in (0, 1]`.
        discharge_coeff: f64,
    },
    /// Proportional spool valve with normalized opening command `u in [0, 1]`.
    Spool {
        /// Full-open flow area `A_max > 0` [m^2].
        max_area_m2: f64,
        /// Discharge coefficient `C_d in (0, 1]`.
        discharge_coeff: f64,
        /// Spool opening command `u in [0, 1]`.
        opening_fraction: f64,
    },
    /// Unilateral check valve: zero backflow for `dp <= cracking_pressure_pa`.
    CheckValve {
        /// Full-open orifice area `A > 0` [m^2].
        area_m2: f64,
        /// Discharge coefficient `C_d in (0, 1]`.
        discharge_coeff: f64,
        /// Cracking pressure `p_crack >= 0` [Pa].
        cracking_pressure_pa: f64,
    },
    /// Pressure-relief valve opening linearly above `set_pressure_pa` across `override_band_pa`.
    PressureRelief {
        /// Relief set pressure `p_set > 0` [Pa].
        set_pressure_pa: f64,
        /// Full-open override pressure band `Delta_p_band > 0` [Pa].
        override_band_pa: f64,
        /// Full-open relief orifice area `A_max > 0` [m^2].
        max_area_m2: f64,
        /// Discharge coefficient `C_d in (0, 1]`.
        discharge_coeff: f64,
    },
    /// Concentric annular clearance laminar leakage (`Q = pi * D * h^3 / (12 * mu * L) * dp`).
    AnnularLeakage {
        /// Spool/piston diameter `D > 0` [m].
        diameter_m: f64,
        /// Radial clearance `h > 0` [m].
        radial_clearance_m: f64,
        /// Sealing land length `L > 0` [m].
        land_length_m: f64,
    },
}

/// Receipt from evaluating a hydraulic valve, orifice, or annular leakage path.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HydraulicValveReceipt {
    /// Signed volumetric flow rate `Q` [m^3/s] (`> 0` from upstream `p_in` to downstream `p_out`).
    pub volume_flow_m3_s: f64,
    /// Signed mass flow rate `mdot = rho * Q` [kg/s].
    pub mass_flow_kg_s: f64,
    /// Irreversible hydraulic throttling power dissipated to fluid heat `P_diss = (p_in - p_out) * Q >= 0` [W].
    pub throttling_dissipation_w: f64,
}

/// Evaluate volumetric flow rate and exact throttling dissipation for a hydraulic valve/orifice/leakage.
pub fn evaluate_hydraulic_valve(
    fluid: &HydraulicFluidCard,
    valve: HydraulicValveKind,
    p_in_pa: f64,
    p_out_pa: f64,
    temperature_k: f64,
) -> Result<HydraulicValveReceipt, HydraulicsError> {
    fluid.check_domain(p_in_pa, temperature_k)?;
    fluid.check_domain(p_out_pa, temperature_k)?;
    let dp = p_in_pa - p_out_pa;
    let rho = fluid.density_kg_m3;

    let q = match valve {
        HydraulicValveKind::Orifice {
            area_m2,
            discharge_coeff,
        } => {
            if !area_m2.is_finite()
                || area_m2 < 0.0
                || !discharge_coeff.is_finite()
                || discharge_coeff <= 0.0
                || discharge_coeff > 1.0
            {
                return Err(HydraulicsError::InvalidInput("invalid Orifice parameters"));
            }
            let sgn = if dp > 0.0 { 1.0 } else if dp < 0.0 { -1.0 } else { 0.0 };
            sgn * discharge_coeff * area_m2 * det::sqrt(2.0 * dp.abs() / rho)
        }
        HydraulicValveKind::Spool {
            max_area_m2,
            discharge_coeff,
            opening_fraction,
        } => {
            if !max_area_m2.is_finite()
                || max_area_m2 <= 0.0
                || !discharge_coeff.is_finite()
                || discharge_coeff <= 0.0
                || discharge_coeff > 1.0
                || !opening_fraction.is_finite()
                || !(0.0..=1.0).contains(&opening_fraction)
            {
                return Err(HydraulicsError::InvalidInput("invalid Spool valve parameters"));
            }
            let sgn = if dp > 0.0 { 1.0 } else if dp < 0.0 { -1.0 } else { 0.0 };
            sgn * discharge_coeff * (max_area_m2 * opening_fraction) * det::sqrt(2.0 * dp.abs() / rho)
        }
        HydraulicValveKind::CheckValve {
            area_m2,
            discharge_coeff,
            cracking_pressure_pa,
        } => {
            if !area_m2.is_finite()
                || area_m2 <= 0.0
                || !discharge_coeff.is_finite()
                || discharge_coeff <= 0.0
                || discharge_coeff > 1.0
                || !cracking_pressure_pa.is_finite()
                || cracking_pressure_pa < 0.0
            {
                return Err(HydraulicsError::InvalidInput("invalid CheckValve parameters"));
            }
            if dp <= cracking_pressure_pa {
                0.0
            } else {
                discharge_coeff * area_m2 * det::sqrt(2.0 * (dp - cracking_pressure_pa) / rho)
            }
        }
        HydraulicValveKind::PressureRelief {
            set_pressure_pa,
            override_band_pa,
            max_area_m2,
            discharge_coeff,
        } => {
            if !set_pressure_pa.is_finite()
                || set_pressure_pa <= 0.0
                || !override_band_pa.is_finite()
                || override_band_pa <= 0.0
                || !max_area_m2.is_finite()
                || max_area_m2 <= 0.0
                || !discharge_coeff.is_finite()
                || discharge_coeff <= 0.0
                || discharge_coeff > 1.0
            {
                return Err(HydraulicsError::InvalidInput("invalid PressureRelief parameters"));
            }
            if p_in_pa <= set_pressure_pa || dp <= 0.0 {
                0.0
            } else {
                let frac = ((p_in_pa - set_pressure_pa) / override_band_pa).clamp(0.0, 1.0);
                discharge_coeff * (max_area_m2 * frac) * det::sqrt(2.0 * dp / rho)
            }
        }
        HydraulicValveKind::AnnularLeakage {
            diameter_m,
            radial_clearance_m,
            land_length_m,
        } => {
            if !diameter_m.is_finite()
                || diameter_m <= 0.0
                || !radial_clearance_m.is_finite()
                || radial_clearance_m <= 0.0
                || !land_length_m.is_finite()
                || land_length_m <= 0.0
            {
                return Err(HydraulicsError::InvalidInput("invalid AnnularLeakage parameters"));
            }
            let h3 = radial_clearance_m * radial_clearance_m * radial_clearance_m;
            (PI * diameter_m * h3 / (12.0 * fluid.dynamic_viscosity_pa_s * land_length_m)) * dp
        }
    };

    Ok(HydraulicValveReceipt {
        volume_flow_m3_s: q,
        mass_flow_kg_s: rho * q,
        throttling_dissipation_w: (dp * q).max(0.0),
    })
}

/// Receipt from a coupled positive-displacement pump + relief valve + accumulator +
/// spool valve + hydraulic cylinder power-balance step with bulk thermal heating.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PumpCylinderStepReceipt {
    /// Hydraulic shaft power delivered into the pressurized header by the pump [W].
    pub pump_hydraulic_power_w: f64,
    /// Mechanical work rate delivered to the cylinder load `F_load * v_piston` [W].
    pub cylinder_mechanical_power_w: f64,
    /// Net accumulator gauge charging power rate `(p_header - p_tank) * Q_acc` [W].
    pub accumulator_charge_power_w: f64,
    /// Total irreversible dissipation (pump slip + relief + spool throttling) converted to heat [W].
    pub thermal_dissipation_w: f64,
    /// Bulk fluid temperature rise `dT = thermal_dissipation_w * dt / (m_fluid * c_p)` [K].
    pub bulk_temp_rise_k: f64,
    /// Piston actuation speed `v_piston = Q_cyl / A_piston` [m/s].
    pub piston_velocity_m_s: f64,
    /// Exact First-Law hydraulic power balance residual `|P_pump - P_mech - P_acc - P_diss|` [W].
    pub power_balance_residual_w: f64,
}

/// Evaluate one quasi-steady power-conserving pump -> relief -> accumulator -> spool -> cylinder
/// network step on the shared stream/storage/dissipation contract.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_pump_accumulator_cylinder_step(
    fluid: &HydraulicFluidCard,
    header_pressure_pa: f64,
    tank_pressure_pa: f64,
    temperature_k: f64,
    pump_theoretical_flow_m3_s: f64,
    pump_slip_leakage: HydraulicValveKind,
    relief_valve: HydraulicValveKind,
    spool_valve: HydraulicValveKind,
    piston_area_m2: f64,
    external_load_force_n: f64,
    fluid_thermal_mass_kg: f64,
    dt_s: f64,
) -> Result<PumpCylinderStepReceipt, HydraulicsError> {
    fluid.check_domain(header_pressure_pa, temperature_k)?;
    fluid.check_domain(tank_pressure_pa, temperature_k)?;
    if !pump_theoretical_flow_m3_s.is_finite()
        || pump_theoretical_flow_m3_s <= 0.0
        || !piston_area_m2.is_finite()
        || piston_area_m2 <= 0.0
        || !external_load_force_n.is_finite()
        || external_load_force_n < 0.0
        || !fluid_thermal_mass_kg.is_finite()
        || fluid_thermal_mass_kg <= 0.0
        || !dt_s.is_finite()
        || dt_s <= 0.0
        || header_pressure_pa <= tank_pressure_pa
    {
        return Err(HydraulicsError::InvalidInput(
            "invalid pump-accumulator-cylinder network parameters",
        ));
    }
    let p_cyl = tank_pressure_pa + external_load_force_n / piston_area_m2;
    fluid.check_domain(p_cyl, temperature_k)?;
    for p_check in [tank_pressure_pa, header_pressure_pa, p_cyl] {
        if p_check <= fluid.vapor_pressure_pa {
            return Err(HydraulicsError::CavitationRefused {
                pressure_pa: p_check,
                vapor_pressure_pa: fluid.vapor_pressure_pa,
            });
        }
    }

    let slip = evaluate_hydraulic_valve(
        fluid,
        pump_slip_leakage,
        header_pressure_pa,
        tank_pressure_pa,
        temperature_k,
    )?;
    let relief = evaluate_hydraulic_valve(
        fluid,
        relief_valve,
        header_pressure_pa,
        tank_pressure_pa,
        temperature_k,
    )?;
    let spool = evaluate_hydraulic_valve(
        fluid,
        spool_valve,
        header_pressure_pa,
        p_cyl,
        temperature_k,
    )?;

    let dp_pump = header_pressure_pa - tank_pressure_pa;
    let q_acc = pump_theoretical_flow_m3_s - slip.volume_flow_m3_s - relief.volume_flow_m3_s - spool.volume_flow_m3_s;
    let v_piston = spool.volume_flow_m3_s / piston_area_m2;

    let p_pump = dp_pump * pump_theoretical_flow_m3_s;
    let p_mech = external_load_force_n * v_piston;
    let p_acc = dp_pump * q_acc;
    let p_diss = slip.throttling_dissipation_w
        + relief.throttling_dissipation_w
        + spool.throttling_dissipation_w;
    let dt_bulk = p_diss * dt_s / (fluid_thermal_mass_kg * fluid.specific_heat_j_kg_k);
    let res = (p_pump - p_mech - p_acc - p_diss).abs();

    Ok(PumpCylinderStepReceipt {
        pump_hydraulic_power_w: p_pump,
        cylinder_mechanical_power_w: p_mech,
        accumulator_charge_power_w: p_acc,
        thermal_dissipation_w: p_diss,
        bulk_temp_rise_k: dt_bulk,
        piston_velocity_m_s: v_piston,
        power_balance_residual_w: res,
    })
}
