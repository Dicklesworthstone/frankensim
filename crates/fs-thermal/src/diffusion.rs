//! One canonical scalar diffusion operator definition for heat, moisture,
//! species and charge, plus its conservative finite-cell discretisation.
//!
//! # Governing Equation and Canonical Sign Convention
//!
//! Every carrier (heat, dry-basis moisture, molar species concentration,
//! electric charge) shares ONE conservation law:
//!
//! ```text
//!   dS(u)/dt + div(J(u, grad u)) = q(x, u)       in Omega
//!   J(u, grad u) = -K(u) grad u
//! ```
//!
//! with **OUTWARD** boundary flux convention (`n` is the unit outward normal;
//! positive flux leaves `Omega`):
//!
//! | Port / boundary term | Relation on boundary face | Units of coefficient |
//! | --- | --- | --- |
//! | `Dirichlet { potential }` | `u = u_D` | `[potential]` |
//! | `Flux { outward_flux }` | `(-K grad u) . n = q_n` | `[extensive] / (m^2 s)` |
//! | `Robin { coefficient, reference_potential }` | `(-K grad u) . n = h (u - u_ref)` | `[extensive] / (m^2 s [potential])` |
//! | `Contact { conductance, partner_potential }` | `(-K grad u) . n = G_c (u - u_partner)` | `[extensive] / (m^2 s [potential])` |
//! | `Radiation { emissivity, ambient_potential, stefan_boltzmann }` | `(-K grad u) . n = eps * sigma * (u^4 - u_amb^4)` | Heat only (`K > 0`) |
//!
//! All discretisations (finite-cell in [`finite_cell`], P1 tetrahedral FEM in
//! `fs-conduction::diffusion`, and lattice/voxel hybrid finite-volume in
//! `fs-lbm::conjugate::diffusion`) consume this exact [`ScalarDiffusionOperator`]
//! data definition and cite this contract for boundary/source sign semantics.

#![forbid(unsafe_code)]

use core::fmt;

/// SI base-unit exponents in canonical workspace order `(m, kg, s, K, A, mol)`.
pub type SiDims = [i8; 6];

/// CODATA 2018 exact Stefan-Boltzmann constant, W/(m^2 K^4).
pub const STEFAN_BOLTZMANN_W_M2_K4: f64 = 5.670_374_419e-8;

/// L-stable stiffly accurate 2-stage SDIRK parameter `gamma = 1 - 1/sqrt(2)`,
/// delegated to the single workspace definition in `fs-time`.
pub const SDIRK2_GAMMA: f64 = fs_time::SDIRK2_GAMMA;

/// SI exponents for energy `[J = m^2 kg s^-2]`.
pub const HEAT_EXTENSIVE_DIMS: SiDims = [2, 1, -2, 0, 0, 0];
/// SI exponents for thermodynamic temperature `[K]`.
pub const HEAT_POTENTIAL_DIMS: SiDims = [0, 0, 0, 1, 0, 0];

/// SI exponents for water mass `[kg]`.
pub const MOISTURE_EXTENSIVE_DIMS: SiDims = [0, 1, 0, 0, 0, 0];
/// SI exponents for dry-basis moisture content `[kg/kg = 1]`.
pub const MOISTURE_POTENTIAL_DIMS: SiDims = [0, 0, 0, 0, 0, 0];

/// SI exponents for amount of substance `[mol]`.
pub const SPECIES_EXTENSIVE_DIMS: SiDims = [0, 0, 0, 0, 0, 1];
/// SI exponents for molar concentration `[mol/m^3]`.
pub const SPECIES_POTENTIAL_DIMS: SiDims = [-3, 0, 0, 0, 0, 1];

/// SI exponents for electric charge `[C = A s]`.
pub const CHARGE_EXTENSIVE_DIMS: SiDims = [0, 0, 1, 0, 1, 0];
/// SI exponents for electric potential `[V = m^2 kg s^-3 A^-1]`.
pub const CHARGE_POTENTIAL_DIMS: SiDims = [2, 1, -3, 0, -1, 0];

/// Dimensional specification for one scalar diffusion carrier.
///
/// All derived field and operator dimensions (`storage_density`, `storage_coeff`,
/// `flux_density`, `flux_coeff`, `source_density`, `transfer_coeff`) are computed
/// directly from `(extensive_dims, potential_dims)` by exact SI exponent algebra,
/// so a carrier cannot declare mutually inconsistent units.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DiffusionUnits {
    /// Human-readable carrier name.
    pub name: &'static str,
    /// Unit symbol of the conserved extensive quantity (e.g. `"J"`, `"kg"`, `"mol"`, `"C"`).
    pub extensive_unit: &'static str,
    /// Unit symbol of the intensive scalar potential `u` (e.g. `"K"`, `"kg/kg"`, `"mol/m^3"`, `"V"`).
    pub potential_unit: &'static str,
    /// Unit symbol of volumetric storage density `S(u)` (`[extensive]/m^3`).
    pub storage_density_unit: &'static str,
    /// Unit symbol of volumetric storage capacity `dS/du` (`[extensive]/(m^3 [potential])`).
    pub storage_coeff_unit: &'static str,
    /// Unit symbol of transport conductivity/diffusivity `K` (`[extensive]/(m s [potential])`).
    pub flux_coeff_unit: &'static str,
    /// Unit symbol of surface flux density `J` (`[extensive]/(m^2 s)`).
    pub flux_density_unit: &'static str,
    /// Unit symbol of volumetric source density `q` (`[extensive]/(m^3 s)`).
    pub source_density_unit: &'static str,
    /// Unit symbol of surface transfer/contact coefficient `h`, `G_c` (`[extensive]/(m^2 s [potential])`).
    pub transfer_coeff_unit: &'static str,
    /// SI exponents `(m, kg, s, K, A, mol)` of the conserved extensive quantity.
    pub extensive_dims: SiDims,
    /// SI exponents `(m, kg, s, K, A, mol)` of the intensive scalar potential `u`.
    pub potential_dims: SiDims,
}

const fn sub_dims(a: SiDims, b: SiDims) -> SiDims {
    [
        a[0] - b[0],
        a[1] - b[1],
        a[2] - b[2],
        a[3] - b[3],
        a[4] - b[4],
        a[5] - b[5],
    ]
}

const fn add_dims(a: SiDims, b: SiDims) -> SiDims {
    [
        a[0] + b[0],
        a[1] + b[1],
        a[2] + b[2],
        a[3] + b[3],
        a[4] + b[4],
        a[5] + b[5],
    ]
}

impl DiffusionUnits {
    /// SI exponents of volumetric storage density `S(u)` (`[extensive]/m^3`).
    #[must_use]
    pub const fn storage_density_dims(self) -> SiDims {
        sub_dims(self.extensive_dims, [3, 0, 0, 0, 0, 0])
    }

    /// SI exponents of volumetric storage coefficient `dS/du` (`[extensive]/(m^3 [potential])`).
    #[must_use]
    pub const fn storage_coeff_dims(self) -> SiDims {
        sub_dims(self.storage_density_dims(), self.potential_dims)
    }

    /// SI exponents of outward surface flux density `J` (`[extensive]/(m^2 s)`).
    #[must_use]
    pub const fn flux_density_dims(self) -> SiDims {
        sub_dims(self.extensive_dims, [2, 0, 1, 0, 0, 0])
    }

    /// SI exponents of flux tensor / conductivity `K` (`[extensive]/(m s [potential])`).
    #[must_use]
    pub const fn flux_coeff_dims(self) -> SiDims {
        sub_dims(
            add_dims(self.flux_density_dims(), [1, 0, 0, 0, 0, 0]),
            self.potential_dims,
        )
    }

    /// SI exponents of volumetric source density `q` (`[extensive]/(m^3 s)`).
    #[must_use]
    pub const fn source_density_dims(self) -> SiDims {
        sub_dims(self.extensive_dims, [3, 0, 1, 0, 0, 0])
    }

    /// SI exponents of Robin / contact transfer coefficient `h`, `G_c`
    /// (`[extensive]/(m^2 s [potential])`).
    #[must_use]
    pub const fn transfer_coeff_dims(self) -> SiDims {
        sub_dims(self.flux_density_dims(), self.potential_dims)
    }

    /// Whether these dimensions match thermal energy and absolute Kelvin
    /// temperature (required for Stefan-Boltzmann surface radiation).
    #[must_use]
    pub const fn is_thermal(self) -> bool {
        self.extensive_dims[0] == HEAT_EXTENSIVE_DIMS[0]
            && self.extensive_dims[1] == HEAT_EXTENSIVE_DIMS[1]
            && self.extensive_dims[2] == HEAT_EXTENSIVE_DIMS[2]
            && self.extensive_dims[3] == HEAT_EXTENSIVE_DIMS[3]
            && self.extensive_dims[4] == HEAT_EXTENSIVE_DIMS[4]
            && self.extensive_dims[5] == HEAT_EXTENSIVE_DIMS[5]
            && self.potential_dims[0] == HEAT_POTENTIAL_DIMS[0]
            && self.potential_dims[1] == HEAT_POTENTIAL_DIMS[1]
            && self.potential_dims[2] == HEAT_POTENTIAL_DIMS[2]
            && self.potential_dims[3] == HEAT_POTENTIAL_DIMS[3]
            && self.potential_dims[4] == HEAT_POTENTIAL_DIMS[4]
            && self.potential_dims[5] == HEAT_POTENTIAL_DIMS[5]
    }
}

/// The physical carrier transported by a [`ScalarDiffusionOperator`].
///
/// Heat, moisture, species and charge share the exact same conservation
/// operator and differ only in their constitutive laws, boundary terms and SI
/// units.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiffusionCarrier {
    /// Thermal conduction: potential `T` [K], extensive energy `E` [J],
    /// flux `q''` [W/m^2], conductivity `k` [W/(m K)], storage `rho*cp` [J/(m^3 K)].
    Heat,
    /// Dry-basis moisture diffusion: potential `M` [kg water / kg dry solid],
    /// extensive water mass `m_w` [kg], flux `j_w` [kg/(m^2 s)],
    /// flux coefficient `rho_dry * D(M)` [kg/(m s)], storage `rho_dry` [kg/m^3].
    Moisture,
    /// Molar species diffusion: potential `c` [mol/m^3], extensive amount `n` [mol],
    /// flux `N` [mol/(m^2 s)], diffusivity `D_eff` [m^2/s], storage porosity `phi` [1].
    Species,
    /// Electrical charge / Ohmic conduction: potential `V` [V], extensive charge `Q` [C],
    /// current density `J` [A/m^2], conductivity `sigma` [S/m], storage `c_v` [F/m^3].
    Charge,
    /// Caller-declared carrier with explicit SI dimensions.
    Custom(DiffusionUnits),
}

impl DiffusionCarrier {
    /// Canonical SI unit specification for this carrier.
    #[must_use]
    pub const fn units(self) -> DiffusionUnits {
        match self {
            Self::Heat => DiffusionUnits {
                name: "heat",
                extensive_unit: "J",
                potential_unit: "K",
                storage_density_unit: "J/m^3",
                storage_coeff_unit: "J/(m^3*K)",
                flux_coeff_unit: "W/(m*K)",
                flux_density_unit: "W/m^2",
                source_density_unit: "W/m^3",
                transfer_coeff_unit: "W/(m^2*K)",
                extensive_dims: HEAT_EXTENSIVE_DIMS,
                potential_dims: HEAT_POTENTIAL_DIMS,
            },
            Self::Moisture => DiffusionUnits {
                name: "moisture",
                extensive_unit: "kg",
                potential_unit: "kg/kg",
                storage_density_unit: "kg/m^3",
                storage_coeff_unit: "kg/m^3",
                flux_coeff_unit: "kg/(m*s)",
                flux_density_unit: "kg/(m^2*s)",
                source_density_unit: "kg/(m^3*s)",
                transfer_coeff_unit: "kg/(m^2*s)",
                extensive_dims: MOISTURE_EXTENSIVE_DIMS,
                potential_dims: MOISTURE_POTENTIAL_DIMS,
            },
            Self::Species => DiffusionUnits {
                name: "species",
                extensive_unit: "mol",
                potential_unit: "mol/m^3",
                storage_density_unit: "mol/m^3",
                storage_coeff_unit: "1",
                flux_coeff_unit: "m^2/s",
                flux_density_unit: "mol/(m^2*s)",
                source_density_unit: "mol/(m^3*s)",
                transfer_coeff_unit: "m/s",
                extensive_dims: SPECIES_EXTENSIVE_DIMS,
                potential_dims: SPECIES_POTENTIAL_DIMS,
            },
            Self::Charge => DiffusionUnits {
                name: "charge",
                extensive_unit: "C",
                potential_unit: "V",
                storage_density_unit: "C/m^3",
                storage_coeff_unit: "F/m^3",
                flux_coeff_unit: "S/m",
                flux_density_unit: "A/m^2",
                source_density_unit: "A/m^3",
                transfer_coeff_unit: "S/m^2",
                extensive_dims: CHARGE_EXTENSIVE_DIMS,
                potential_dims: CHARGE_POTENTIAL_DIMS,
            },
            Self::Custom(u) => u,
        }
    }

    /// True if Stefan-Boltzmann `u^4` surface radiation is physically defined
    /// for this carrier.
    #[must_use]
    pub const fn allows_radiation(self) -> bool {
        self.units().is_thermal()
    }
}

/// The six exterior faces of an axis-aligned box domain, in canonical order
/// matching `fs-lbm`'s `Face3::ALL`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum BoxFace {
    /// Minimum-x face (`x = 0`, outward normal `(-1, 0, 0)`).
    XMin = 0,
    /// Maximum-x face (`x = Lx`, outward normal `(+1, 0, 0)`).
    XMax = 1,
    /// Minimum-y face (`y = 0`, outward normal `(0, -1, 0)`).
    YMin = 2,
    /// Maximum-y face (`y = Ly`, outward normal `(0, +1, 0)`).
    YMax = 3,
    /// Minimum-z face (`z = 0`, outward normal `(0, 0, -1)`).
    ZMin = 4,
    /// Maximum-z face (`z = Lz`, outward normal `(0, 0, +1)`).
    ZMax = 5,
}

impl BoxFace {
    /// All six box faces in canonical index order.
    pub const ALL: [Self; 6] = [
        Self::XMin,
        Self::XMax,
        Self::YMin,
        Self::YMax,
        Self::ZMin,
        Self::ZMax,
    ];

    /// Zero-based face index `0..6`.
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Coordinate axis index (`0 = x`, `1 = y`, `2 = z`).
    #[must_use]
    pub const fn axis(self) -> usize {
        (self as usize) / 2
    }

    /// True for `XMax`, `YMax`, `ZMax`; false for `XMin`, `YMin`, `ZMin`.
    #[must_use]
    pub const fn is_max(self) -> bool {
        (self as usize) & 1 == 1
    }

    /// Outward unit normal vector of this face.
    #[must_use]
    pub const fn outward_normal(self) -> [f64; 3] {
        match self {
            Self::XMin => [-1.0, 0.0, 0.0],
            Self::XMax => [1.0, 0.0, 0.0],
            Self::YMin => [0.0, -1.0, 0.0],
            Self::YMax => [0.0, 1.0, 0.0],
            Self::ZMin => [0.0, 0.0, -1.0],
            Self::ZMax => [0.0, 0.0, 1.0],
        }
    }

    /// Stable region name for FEM and diagnostic reporting.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::XMin => "x_min",
            Self::XMax => "x_max",
            Self::YMin => "y_min",
            Self::YMax => "y_max",
            Self::ZMin => "z_min",
            Self::ZMax => "z_max",
        }
    }
}

/// Volumetric storage law `S(u)` in `[extensive] / m^3`.
#[derive(Debug, Clone, PartialEq)]
pub enum StorageLaw {
    /// Stationary problem (`dS/dt = 0`).
    Steady,
    /// Constant volumetric storage capacity `S(u) = capacity_per_m3 * (u - reference_potential)`.
    Linear {
        /// Strictly positive volumetric storage coefficient `dS/du`.
        capacity_per_m3: f64,
        /// Potential datum where `S(reference_potential) = 0`.
        reference_potential: f64,
    },
    /// Strictly increasing piecewise-linear table `(u_i, S_i)` with no extrapolation.
    Tabulated {
        /// Ordered `(potential, storage_density)` knots (`len >= 2`).
        knots: Vec<(f64, f64)>,
    },
}

impl StorageLaw {
    /// Validate finiteness, positivity, and strict monotonicity.
    ///
    /// # Errors
    /// Returns [`DiffusionError::InvalidInput`] on non-finite or non-monotone data.
    pub fn validate(&self) -> Result<(), DiffusionError> {
        match self {
            Self::Steady => Ok(()),
            Self::Linear {
                capacity_per_m3,
                reference_potential,
            } => {
                require_positive("storage.capacity_per_m3", *capacity_per_m3)?;
                require_finite("storage.reference_potential", *reference_potential)
            }
            Self::Tabulated { knots } => {
                if knots.len() < 2 {
                    return Err(DiffusionError::InvalidInput {
                        field: "storage.knots",
                        reason: "tabulated storage requires at least two knots".into(),
                    });
                }
                for (idx, &(u, s)) in knots.iter().enumerate() {
                    require_finite("storage.knots.potential", u)?;
                    require_finite("storage.knots.value", s)?;
                    if idx > 0 {
                        let (u_prev, s_prev) = knots[idx - 1];
                        if u <= u_prev || s <= s_prev {
                            return Err(DiffusionError::InvalidInput {
                                field: "storage.knots",
                                reason: "tabulated storage requires strictly increasing potential and storage values".into(),
                            });
                        }
                    }
                }
                Ok(())
            }
        }
    }

    /// Evaluate volumetric stored density `S(u)` without extrapolating.
    ///
    /// # Errors
    /// Returns [`DiffusionError::OutsideLawSpan`] when `u` leaves a tabulated range.
    pub fn eval(&self, potential: f64) -> Result<f64, DiffusionError> {
        require_finite("potential", potential)?;
        match self {
            Self::Steady => Ok(0.0),
            Self::Linear {
                capacity_per_m3,
                reference_potential,
            } => Ok(capacity_per_m3 * (potential - reference_potential)),
            Self::Tabulated { knots } => eval_piecewise_linear("storage", knots, potential),
        }
    }

    /// Evaluate volumetric storage derivative `dS/du` without extrapolating.
    ///
    /// # Errors
    /// Returns [`DiffusionError::OutsideLawSpan`] when `u` leaves a tabulated range.
    pub fn derivative(&self, potential: f64) -> Result<f64, DiffusionError> {
        require_finite("potential", potential)?;
        match self {
            Self::Steady => Ok(0.0),
            Self::Linear {
                capacity_per_m3, ..
            } => Ok(*capacity_per_m3),
            Self::Tabulated { knots } => deriv_piecewise_linear("storage", knots, potential),
        }
    }

    /// True if the law represents a steady (zero-storage) operator.
    #[must_use]
    pub const fn is_steady(&self) -> bool {
        matches!(self, Self::Steady)
    }
}

/// Face averaging rule for state-dependent isotropic conductivity `k(u)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FaceConductivityRule {
    /// Series harmonic average of the two half-cell conductivities `k(u_a)` and `k(u_b)`.
    Harmonic,
    /// Exact Kirchhoff path integral `(1 / (u_b - u_a)) * integral_{u_a}^{u_b} k(s) ds`.
    /// Preserves flux conservation across degenerate `k(0) = 0` wetting fronts.
    Kirchhoff,
}

/// Constitutive flux law `J = -K(u) grad u`.
#[derive(Debug, Clone, PartialEq)]
pub enum FluxLaw {
    /// Uniform isotropic conductivity / flux coefficient `k >= 0`.
    IsotropicConstant(f64),
    /// Uniform full symmetric positive-definite 3x3 conductivity tensor.
    TensorConstant([[f64; 3]; 3]),
    /// State-dependent isotropic conductivity `k(u) >= 0` defined by ordered knots.
    IsotropicTabulated {
        /// Ordered `(potential, conductivity)` knots (`len >= 2`, strictly increasing `u`, `k >= 0`).
        knots: Vec<(f64, f64)>,
        /// How adjacent cell states combine into an interior or boundary face coefficient.
        averaging: FaceConductivityRule,
    },
    /// Full SPD base tensor scaled by a positive state-dependent scalar multiplier `s(u)`.
    TensorScaled {
        /// Symmetric positive-definite base 3x3 tensor.
        base: [[f64; 3]; 3],
        /// Ordered `(potential, scale)` knots (`len >= 2`, strictly increasing `u`, `scale > 0`).
        scale_knots: Vec<(f64, f64)>,
    },
}

/// Check that a 3x3 matrix is finite, exactly symmetric, and positive definite via LDL pivots.
#[must_use]
pub fn is_spd_3x3(k: [[f64; 3]; 3]) -> bool {
    if k.iter().flatten().any(|v| !v.is_finite()) {
        return false;
    }
    let scale = k[0][0].max(k[1][1]).max(k[2][2]);
    if !scale.is_finite() || scale <= 0.0 {
        return false;
    }
    for (i, row) in k.iter().enumerate() {
        for (j, &val) in row.iter().enumerate() {
            if (val - k[j][i]).abs() > 1e-12 * scale {
                return false;
            }
        }
    }
    let a = [
        [k[0][0] / scale, 0.5 * (k[0][1] + k[1][0]) / scale, 0.5 * (k[0][2] + k[2][0]) / scale],
        [0.5 * (k[0][1] + k[1][0]) / scale, k[1][1] / scale, 0.5 * (k[1][2] + k[2][1]) / scale],
        [0.5 * (k[0][2] + k[2][0]) / scale, 0.5 * (k[1][2] + k[2][1]) / scale, k[2][2] / scale],
    ];
    let d0 = a[0][0];
    if d0 <= 0.0 {
        return false;
    }
    let l10 = a[1][0] / d0;
    let l20 = a[2][0] / d0;
    let d1 = (-l10).mul_add(a[1][0], a[1][1]);
    let off = (-l20).mul_add(a[1][0], a[2][1]);
    if !d1.is_finite() || d1 <= 0.0 {
        return false;
    }
    let d2 = (-off / d1).mul_add(off, (-l20).mul_add(a[2][0], a[2][2]));
    d2.is_finite() && d2 > 0.0
}

impl FluxLaw {
    /// Validate finiteness, positivity / SPD structure, and knot ordering.
    ///
    /// # Errors
    /// Returns [`DiffusionError::InvalidInput`] for invalid coefficients or tensors.
    pub fn validate(&self) -> Result<(), DiffusionError> {
        match self {
            Self::IsotropicConstant(k) => require_non_negative("flux.isotropic_constant", *k),
            Self::TensorConstant(k) => {
                if !is_spd_3x3(*k) {
                    return Err(DiffusionError::InvalidInput {
                        field: "flux.tensor_constant",
                        reason: "flux tensor must be finite, symmetric, and positive definite".into(),
                    });
                }
                Ok(())
            }
            Self::IsotropicTabulated { knots, .. } => {
                validate_knots("flux.isotropic_tabulated", knots, false)
            }
            Self::TensorScaled { base, scale_knots } => {
                if !is_spd_3x3(*base) {
                    return Err(DiffusionError::InvalidInput {
                        field: "flux.tensor_scaled.base",
                        reason: "base flux tensor must be finite, symmetric, and positive definite".into(),
                    });
                }
                validate_knots("flux.tensor_scaled.scale_knots", scale_knots, true)
            }
        }
    }

    /// True if the flux law carries nonzero off-diagonal tensor entries.
    #[must_use]
    pub fn has_off_diagonal(&self) -> bool {
        let check = |k: [[f64; 3]; 3]| {
            k[0][1] != 0.0
                || k[0][2] != 0.0
                || k[1][0] != 0.0
                || k[1][2] != 0.0
                || k[2][0] != 0.0
                || k[2][1] != 0.0
        };
        match self {
            Self::IsotropicConstant(_) | Self::IsotropicTabulated { .. } => false,
            Self::TensorConstant(k) => check(*k),
            Self::TensorScaled { base, .. } => check(*base),
        }
    }

    /// True if the flux law depends on the scalar potential `u`.
    #[must_use]
    pub const fn is_state_dependent(&self) -> bool {
        matches!(self, Self::IsotropicTabulated { .. } | Self::TensorScaled { .. })
    }

    /// Evaluate the 3x3 flux tensor `K(u)` at `potential`.
    ///
    /// # Errors
    /// Returns [`DiffusionError::OutsideLawSpan`] outside a tabulated domain.
    pub fn eval_tensor(&self, potential: f64) -> Result<[[f64; 3]; 3], DiffusionError> {
        require_finite("potential", potential)?;
        match self {
            Self::IsotropicConstant(k) => Ok([[*k, 0.0, 0.0], [0.0, *k, 0.0], [0.0, 0.0, *k]]),
            Self::TensorConstant(k) => Ok(*k),
            Self::IsotropicTabulated { knots, .. } => {
                let k = eval_piecewise_linear("flux", knots, potential)?;
                Ok([[k, 0.0, 0.0], [0.0, k, 0.0], [0.0, 0.0, k]])
            }
            Self::TensorScaled { base, scale_knots } => {
                let s = eval_piecewise_linear("flux.scale", scale_knots, potential)?;
                Ok([
                    [base[0][0] * s, base[0][1] * s, base[0][2] * s],
                    [base[1][0] * s, base[1][1] * s, base[1][2] * s],
                    [base[2][0] * s, base[2][1] * s, base[2][2] * s],
                ])
            }
        }
    }

    /// Exact Kirchhoff mean conductivity `(1 / (u_b - u_a)) * integral_{u_a}^{u_b} k(s) ds`
    /// for isotropic laws.
    ///
    /// # Errors
    /// Returns [`DiffusionError::OutsideLawSpan`] outside tabulated bounds or
    /// [`DiffusionError::InvalidInput`] on anisotropic laws.
    pub fn kirchhoff_mean_scalar(&self, u_a: f64, u_b: f64) -> Result<f64, DiffusionError> {
        require_finite("u_a", u_a)?;
        require_finite("u_b", u_b)?;
        match self {
            Self::IsotropicConstant(k) => Ok(*k),
            Self::IsotropicTabulated { knots, .. } => kirchhoff_mean_knots("flux", knots, u_a, u_b),
            Self::TensorConstant(_) | Self::TensorScaled { .. } => Err(DiffusionError::InvalidInput {
                field: "flux",
                reason: "scalar Kirchhoff mean requires an isotropic flux law".into(),
            }),
        }
    }
}

/// Volumetric source term `q(x, u)` in `[extensive] / (m^3 s)`.
#[derive(Debug, Clone, PartialEq)]
pub enum VolumetricSource {
    /// Identically zero volumetric source.
    Zero,
    /// Spatially uniform volumetric source density.
    Uniform(f64),
    /// Linear volumetric feedback `q(u) = constant + slope * (u - reference_potential)`.
    /// Passive sink damping corresponds to `slope <= 0`.
    LinearFeedback {
        /// Base volumetric source rate at `reference_potential`.
        constant: f64,
        /// Linear feedback slope `dq/du`.
        slope: f64,
        /// Potential datum for the linear term.
        reference_potential: f64,
    },
    /// Explicit per-cell volumetric source density in canonical `(z * ny + y) * nx + x` order.
    CellValues(Vec<f64>),
}

impl VolumetricSource {
    /// Validate finiteness of source values.
    ///
    /// # Errors
    /// Returns [`DiffusionError::InvalidInput`] on non-finite values.
    pub fn validate(&self) -> Result<(), DiffusionError> {
        match self {
            Self::Zero => Ok(()),
            Self::Uniform(q) => require_finite("source.uniform", *q),
            Self::LinearFeedback {
                constant,
                slope,
                reference_potential,
            } => {
                require_finite("source.linear_feedback.constant", *constant)?;
                require_finite("source.linear_feedback.slope", *slope)?;
                require_finite("source.linear_feedback.reference_potential", *reference_potential)
            }
            Self::CellValues(vals) => {
                for &v in vals {
                    require_finite("source.cell_values", v)?;
                }
                Ok(())
            }
        }
    }
}

/// Boundary / port condition on one domain face, using the canonical
/// **OUTWARD** flux sign (`J . n = (-K grad u) . n`, positive leaving `Omega`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BoundaryTerm {
    /// Prescribed potential `u = potential` on the boundary face.
    Dirichlet {
        /// Prescribed boundary potential.
        potential: f64,
    },
    /// Prescribed **OUTWARD** extensive flux density `(-K grad u) . n = outward_flux`.
    /// Positive means extensive quantity LEAVING the domain.
    Flux {
        /// Outward flux density `[extensive]/(m^2 s)`.
        outward_flux: f64,
    },
    /// Linear convective / mass-transfer / conductance boundary:
    /// `(-K grad u) . n = coefficient * (u - reference_potential)` with `coefficient >= 0`.
    Robin {
        /// Non-negative surface transfer coefficient `[extensive]/(m^2 s [potential])`.
        coefficient: f64,
        /// External reservoir / ambient potential.
        reference_potential: f64,
    },
    /// Two-sided interface contact port with area-specific conductance `G_c = 1/R'' >= 0`:
    /// `(-K grad u) . n = conductance * (u - partner_potential)`.
    Contact {
        /// Non-negative area-specific interface conductance `[extensive]/(m^2 s [potential])`.
        conductance: f64,
        /// Partner-side interface potential.
        partner_potential: f64,
    },
    /// Gray-diffuse surface radiation to an ambient bath (`Heat` carrier only):
    /// `(-k grad T) . n = emissivity * stefan_boltzmann * (T^4 - ambient_potential^4)`.
    Radiation {
        /// Surface emissivity in `[0, 1]`.
        emissivity: f64,
        /// Ambient radiative temperature, strictly positive Kelvin.
        ambient_potential: f64,
        /// Stefan-Boltzmann constant, strictly positive (`STEFAN_BOLTZMANN_W_M2_K4`).
        stefan_boltzmann: f64,
    },
}

impl BoundaryTerm {
    /// Explicit zero-flux (adiabatic / sealed / impermeable / insulated) face.
    #[must_use]
    pub const fn zero_flux() -> Self {
        Self::Flux { outward_flux: 0.0 }
    }

    /// Helper converting an **INWARD** flux density (positive entering `Omega`,
    /// e.g. `fs-lbm`'s `ThermalFace::HeatFlux`) into the canonical outward sign.
    #[must_use]
    pub const fn inward_flux(inward_flux: f64) -> Self {
        Self::Flux {
            outward_flux: -inward_flux,
        }
    }

    /// Gray-body radiation boundary using the exact CODATA Stefan-Boltzmann constant.
    #[must_use]
    pub const fn radiation(emissivity: f64, ambient_kelvin: f64) -> Self {
        Self::Radiation {
            emissivity,
            ambient_potential: ambient_kelvin,
            stefan_boltzmann: STEFAN_BOLTZMANN_W_M2_K4,
        }
    }

    /// True if this boundary anchors the absolute steady potential (Dirichlet,
    /// strictly positive Robin/Contact, or strictly positive radiating emissivity).
    #[must_use]
    pub fn anchors_potential(self) -> bool {
        match self {
            Self::Dirichlet { .. } => true,
            Self::Flux { .. } => false,
            Self::Robin { coefficient, .. } => coefficient > 0.0,
            Self::Contact { conductance, .. } => conductance > 0.0,
            Self::Radiation { emissivity, .. } => emissivity > 0.0,
        }
    }

    /// Validate parameters against the carrier's physical admissibility rules.
    ///
    /// # Errors
    /// Returns [`DiffusionError::UnsupportedBoundaryForCarrier`] when radiation
    /// is attached to a non-thermal carrier, or [`DiffusionError::InvalidInput`]
    /// on non-finite / out-of-range parameters.
    pub fn validate(self, carrier: DiffusionCarrier) -> Result<(), DiffusionError> {
        match self {
            Self::Dirichlet { potential } => require_finite("boundary.dirichlet.potential", potential),
            Self::Flux { outward_flux } => require_finite("boundary.flux.outward_flux", outward_flux),
            Self::Robin {
                coefficient,
                reference_potential,
            } => {
                require_non_negative("boundary.robin.coefficient", coefficient)?;
                require_finite("boundary.robin.reference_potential", reference_potential)
            }
            Self::Contact {
                conductance,
                partner_potential,
            } => {
                require_non_negative("boundary.contact.conductance", conductance)?;
                require_finite("boundary.contact.partner_potential", partner_potential)
            }
            Self::Radiation {
                emissivity,
                ambient_potential,
                stefan_boltzmann,
            } => {
                if !carrier.allows_radiation() {
                    return Err(DiffusionError::UnsupportedBoundaryForCarrier {
                        carrier: carrier.units().name,
                        boundary: "Radiation",
                    });
                }
                require_finite("boundary.radiation.emissivity", emissivity)?;
                if !(0.0..=1.0).contains(&emissivity) {
                    return Err(DiffusionError::InvalidInput {
                        field: "boundary.radiation.emissivity",
                        reason: format!("emissivity must lie in [0, 1], got {emissivity}"),
                    });
                }
                require_positive("boundary.radiation.ambient_potential", ambient_potential)?;
                require_positive("boundary.radiation.stefan_boltzmann", stefan_boltzmann)
            }
        }
    }
}

/// Finite area-specific interface resistance `R'' >= 0` in series between two
/// adjacent interior cells (`area_resistance = 1 / G_c`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FaceContact {
    /// First cell linear index.
    pub cell_a: usize,
    /// Adjacent second cell linear index.
    pub cell_b: usize,
    /// Area-specific contact resistance `[m^2 s [potential] / [extensive]]` (`>= 0`).
    pub area_resistance: f64,
}

/// One canonical data description of a scalar diffusion problem.
///
/// The same [`ScalarDiffusionOperator`] value can be handed to the finite-cell
/// solver ([`finite_cell`]), the P1 tetrahedral FEM adapter (`fs-conduction::diffusion`),
/// or the lattice/voxel hybrid finite-volume adapter (`fs-lbm::conjugate::diffusion`).
#[derive(Debug, Clone, PartialEq)]
pub struct ScalarDiffusionOperator {
    /// Physical carrier and SI unit contract.
    pub carrier: DiffusionCarrier,
    /// Volumetric storage law `S(u)`.
    pub storage: StorageLaw,
    /// Constitutive flux law `J = -K(u) grad u`.
    pub flux: FluxLaw,
    /// Volumetric source density `q(x, u)`.
    pub source: VolumetricSource,
    /// Exterior boundary / port conditions on the six box faces (`BoxFace::ALL` order).
    pub faces: [BoundaryTerm; 6],
    /// Optional interior interface resistances between adjacent cells.
    pub face_contacts: Vec<FaceContact>,
}

impl ScalarDiffusionOperator {
    /// Construct a validated operator for any carrier.
    ///
    /// # Errors
    /// Propagates [`ScalarDiffusionOperator::validate`] refusals.
    pub fn new(
        carrier: DiffusionCarrier,
        storage: StorageLaw,
        flux: FluxLaw,
        source: VolumetricSource,
        faces: [BoundaryTerm; 6],
    ) -> Result<Self, DiffusionError> {
        let op = Self {
            carrier,
            storage,
            flux,
            source,
            faces,
            face_contacts: Vec::new(),
        };
        op.validate()?;
        Ok(op)
    }

    /// Construct a thermal conduction operator (`DiffusionCarrier::Heat`).
    ///
    /// # Errors
    /// Propagates [`ScalarDiffusionOperator::validate`] refusals.
    pub fn heat(
        storage: StorageLaw,
        flux: FluxLaw,
        source: VolumetricSource,
        faces: [BoundaryTerm; 6],
    ) -> Result<Self, DiffusionError> {
        Self::new(DiffusionCarrier::Heat, storage, flux, source, faces)
    }

    /// Construct a dry-basis moisture diffusion operator (`DiffusionCarrier::Moisture`).
    ///
    /// # Errors
    /// Propagates [`ScalarDiffusionOperator::validate`] refusals.
    pub fn moisture(
        storage: StorageLaw,
        flux: FluxLaw,
        source: VolumetricSource,
        faces: [BoundaryTerm; 6],
    ) -> Result<Self, DiffusionError> {
        Self::new(DiffusionCarrier::Moisture, storage, flux, source, faces)
    }

    /// Construct a molar species diffusion operator (`DiffusionCarrier::Species`).
    ///
    /// # Errors
    /// Propagates [`ScalarDiffusionOperator::validate`] refusals.
    pub fn species(
        storage: StorageLaw,
        flux: FluxLaw,
        source: VolumetricSource,
        faces: [BoundaryTerm; 6],
    ) -> Result<Self, DiffusionError> {
        Self::new(DiffusionCarrier::Species, storage, flux, source, faces)
    }

    /// Construct an electrical charge / Ohmic diffusion operator (`DiffusionCarrier::Charge`).
    ///
    /// # Errors
    /// Propagates [`ScalarDiffusionOperator::validate`] refusals.
    pub fn charge(
        storage: StorageLaw,
        flux: FluxLaw,
        source: VolumetricSource,
        faces: [BoundaryTerm; 6],
    ) -> Result<Self, DiffusionError> {
        Self::new(DiffusionCarrier::Charge, storage, flux, source, faces)
    }

    /// Attach interior face contacts and validate.
    ///
    /// # Errors
    /// Returns [`DiffusionError::InvalidInput`] for negative/non-finite resistance or self-links.
    pub fn with_face_contacts(mut self, contacts: Vec<FaceContact>) -> Result<Self, DiffusionError> {
        self.face_contacts = contacts;
        self.validate()?;
        Ok(self)
    }

    /// SI units of this operator's carrier.
    #[must_use]
    pub const fn units(&self) -> DiffusionUnits {
        self.carrier.units()
    }

    /// Validate all constitutive laws, sources, boundaries and contacts.
    ///
    /// # Errors
    /// Refuses invalid parameters or carrier-incompatible boundary laws.
    pub fn validate(&self) -> Result<(), DiffusionError> {
        self.storage.validate()?;
        self.flux.validate()?;
        self.source.validate()?;
        for face in self.faces {
            face.validate(self.carrier)?;
        }
        for c in &self.face_contacts {
            if c.cell_a == c.cell_b {
                return Err(DiffusionError::InvalidInput {
                    field: "face_contacts",
                    reason: "a face contact requires two distinct cells".into(),
                });
            }
            require_non_negative("face_contacts.area_resistance", c.area_resistance)?;
        }
        Ok(())
    }
}

/// Structured refusal from diffusion operator validation or finite-cell solves.
#[derive(Debug, Clone, PartialEq)]
pub enum DiffusionError {
    /// Non-finite, out-of-range, or structurally invalid input.
    InvalidInput {
        /// Offending field name.
        field: &'static str,
        /// Human-readable reason.
        reason: String,
    },
    /// Boundary law is physically undefined for the declared carrier (e.g., `Radiation` on `Moisture`).
    UnsupportedBoundaryForCarrier {
        /// Carrier name.
        carrier: &'static str,
        /// Boundary kind name.
        boundary: &'static str,
    },
    /// A query or iterate left the declared domain of a tabulated constitutive law.
    OutsideLawSpan {
        /// Law name (`"storage"` or `"flux"`).
        law: &'static str,
        /// Out-of-bounds potential value.
        value: f64,
        /// Lower knot bound.
        low: f64,
        /// Upper knot bound.
        high: f64,
    },
    /// A steady problem has no Dirichlet, Robin, Contact, Radiation, or passive
    /// feedback anchor to fix its absolute potential.
    UnanchoredSteady,
    /// A transient step was requested on a `StorageLaw::Steady` operator.
    MissingStorageLaw,
    /// Sparse or tridiagonal linear solve failed or broke down.
    LinearSolveFailed {
        /// Diagnostic detail.
        detail: String,
    },
    /// Nonlinear iteration did not satisfy its residual tolerance within budget.
    NonlinearNotConverged {
        /// Iterations performed.
        iterations: usize,
        /// Final relative residual.
        relative_residual: f64,
        /// Requested tolerance.
        tolerance: f64,
    },
    /// Cooperative cancellation was observed.
    Cancelled,
}

impl fmt::Display for DiffusionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput { field, reason } => {
                write!(f, "invalid diffusion input `{field}`: {reason}")
            }
            Self::UnsupportedBoundaryForCarrier { carrier, boundary } => {
                write!(
                    f,
                    "boundary `{boundary}` is not physically admissible for carrier `{carrier}`"
                )
            }
            Self::OutsideLawSpan {
                law,
                value,
                low,
                high,
            } => write!(
                f,
                "potential {value} outside tabulated {law} span [{low}, {high}]; no extrapolation"
            ),
            Self::UnanchoredSteady => write!(
                f,
                "steady diffusion requires at least one Dirichlet, positive Robin/Contact, \
                 positive Radiation, or negative source feedback anchor"
            ),
            Self::MissingStorageLaw => write!(
                f,
                "transient diffusion requires a non-Steady StorageLaw (Linear or Tabulated)"
            ),
            Self::LinearSolveFailed { detail } => {
                write!(f, "diffusion linear solve failed: {detail}")
            }
            Self::NonlinearNotConverged {
                iterations,
                relative_residual,
                tolerance,
            } => write!(
                f,
                "diffusion nonlinear solve did not converge in {iterations} iterations \
                 (residual {relative_residual:e} > {tolerance:e})"
            ),
            Self::Cancelled => write!(f, "diffusion solve cancelled"),
        }
    }
}

impl std::error::Error for DiffusionError {}

fn require_finite(field: &'static str, v: f64) -> Result<(), DiffusionError> {
    if v.is_finite() {
        Ok(())
    } else {
        Err(DiffusionError::InvalidInput {
            field,
            reason: format!("expected finite value, got {v}"),
        })
    }
}

fn require_positive(field: &'static str, v: f64) -> Result<(), DiffusionError> {
    if v.is_finite() && v > 0.0 {
        Ok(())
    } else {
        Err(DiffusionError::InvalidInput {
            field,
            reason: format!("expected finite positive value, got {v}"),
        })
    }
}

fn require_non_negative(field: &'static str, v: f64) -> Result<(), DiffusionError> {
    if v.is_finite() && v >= 0.0 {
        Ok(())
    } else {
        Err(DiffusionError::InvalidInput {
            field,
            reason: format!("expected finite non-negative value, got {v}"),
        })
    }
}

fn validate_knots(
    field: &'static str,
    knots: &[(f64, f64)],
    strictly_positive: bool,
) -> Result<(), DiffusionError> {
    if knots.len() < 2 {
        return Err(DiffusionError::InvalidInput {
            field,
            reason: "tabulated law requires at least two knots".into(),
        });
    }
    for (idx, &(u, val)) in knots.iter().enumerate() {
        require_finite(field, u)?;
        if strictly_positive {
            require_positive(field, val)?;
        } else {
            require_non_negative(field, val)?;
        }
        if idx > 0 && u <= knots[idx - 1].0 {
            return Err(DiffusionError::InvalidInput {
                field,
                reason: "tabulated knots must have strictly increasing potential values".into(),
            });
        }
    }
    Ok(())
}

fn locate_segment(law: &'static str, knots: &[(f64, f64)], u: f64) -> Result<usize, DiffusionError> {
    let low = knots[0].0;
    let high = knots[knots.len() - 1].0;
    if u < low || u > high {
        return Err(DiffusionError::OutsideLawSpan {
            law,
            value: u,
            low,
            high,
        });
    }
    let last = knots.len() - 2;
    let mut lo = 0usize;
    let mut hi = last;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if u < knots[mid + 1].0 {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    Ok(lo)
}

fn eval_piecewise_linear(
    law: &'static str,
    knots: &[(f64, f64)],
    u: f64,
) -> Result<f64, DiffusionError> {
    let seg = locate_segment(law, knots, u)?;
    let (x0, y0) = knots[seg];
    let (x1, y1) = knots[seg + 1];
    let t = (u - x0) / (x1 - x0);
    Ok(t.mul_add(y1 - y0, y0))
}

fn deriv_piecewise_linear(
    law: &'static str,
    knots: &[(f64, f64)],
    u: f64,
) -> Result<f64, DiffusionError> {
    let seg = locate_segment(law, knots, u)?;
    let (x0, y0) = knots[seg];
    let (x1, y1) = knots[seg + 1];
    Ok((y1 - y0) / (x1 - x0))
}

fn kirchhoff_mean_knots(
    law: &'static str,
    knots: &[(f64, f64)],
    u_a: f64,
    u_b: f64,
) -> Result<f64, DiffusionError> {
    if (u_b - u_a).abs() == 0.0 {
        return eval_piecewise_linear(law, knots, u_a);
    }
    let (lo_u, hi_u) = if u_a <= u_b { (u_a, u_b) } else { (u_b, u_a) };
    let seg_lo = locate_segment(law, knots, lo_u)?;
    let seg_hi = locate_segment(law, knots, hi_u)?;
    let mut integral = 0.0;
    for seg in seg_lo..=seg_hi {
        let a = if seg == seg_lo { lo_u } else { knots[seg].0 };
        let b = if seg == seg_hi { hi_u } else { knots[seg + 1].0 };
        let fa = eval_piecewise_linear(law, knots, a)?;
        let fb = eval_piecewise_linear(law, knots, b)?;
        integral += 0.5 * (fa + fb) * (b - a);
    }
    Ok(integral / (hi_u - lo_u))
}

/// Conservative finite-cell discretisation of [`ScalarDiffusionOperator`] on a
/// Cartesian (uniform or graded) control-volume grid.
///
/// - Axis-aligned and isotropic laws (including state-dependent `k(u)`,
///   Kirchhoff path integrals, interior contacts, nonlinear `T^4` radiation,
///   and 1-D moisture slabs) assemble a conservative two-point finite-volume
///   cell system solved via `fs-la::tridiagonal` (1-D) or `fs-sparse::direct`
///   (`SymbolicLdlt`, 2-D/3-D).
/// - Full rotated 3x3 SPD tensors assemble the affine-exact Cartesian hybrid
///   finite-volume face-trace Schur complement (Droniou et al. 2010), which is
///   symmetric positive definite and solves to machine precision via
///   `fs-sparse::direct` while closing the discrete cell conservation balance.
pub mod finite_cell {
    use std::collections::BTreeMap;

    use fs_exec::Cx;
    use fs_la::tridiagonal::TridiagonalWorkspace;
    use fs_solver::norm2;
    use fs_sparse::direct::{DirectOrdering, LdltOptions, SymbolicLdlt};
    use fs_sparse::{Coo, Csr};

    use super::{
        BoundaryTerm, BoxFace, DiffusionError, FaceConductivityRule, FluxLaw, SDIRK2_GAMMA,
        ScalarDiffusionOperator, StorageLaw, VolumetricSource, require_finite, require_positive,
    };

    /// Rectilinear Cartesian control-volume grid (uniform or graded per axis).
    ///
    /// Cell `(x, y, z)` has linear index `(z * ny + y) * nx + x`, matching
    /// `fs-lbm`'s `VoxelDomain`.
    #[derive(Debug, Clone, PartialEq)]
    pub struct CartesianGrid {
        widths: [Vec<f64>; 3],
        faces: [Vec<f64>; 3],
        dims: [usize; 3],
    }

    impl CartesianGrid {
        /// Build a uniform Cartesian grid on `[0, extent[0]] x [0, extent[1]] x [0, extent[2]]`.
        ///
        /// # Errors
        /// Returns [`DiffusionError::InvalidInput`] on zero counts or non-positive extents.
        pub fn uniform(dims: [usize; 3], extent: [f64; 3]) -> Result<Self, DiffusionError> {
            for (axis, (&n, &len)) in dims.iter().zip(extent.iter()).enumerate() {
                if n == 0 {
                    return Err(DiffusionError::InvalidInput {
                        field: "grid.dims",
                        reason: format!("axis {axis} must have at least one cell"),
                    });
                }
                require_positive("grid.extent", len)?;
            }
            let widths = [
                vec![extent[0] / dims[0] as f64; dims[0]],
                vec![extent[1] / dims[1] as f64; dims[1]],
                vec![extent[2] / dims[2] as f64; dims[2]],
            ];
            Self::graded(widths)
        }

        /// Build a 1-D slab along `x` with `cells` uniform slices of total
        /// `length_m` and exact cross-sectional area `cross_section_m2`.
        ///
        /// Uses `dy = cross_section_m2`, `dz = 1.0` so the face area `dy * dz`
        /// equals `cross_section_m2` without square-root roundoff.
        ///
        /// # Errors
        /// Returns [`DiffusionError::InvalidInput`] on zero cells or non-positive dimensions.
        pub fn slab_1d(
            cells: usize,
            length_m: f64,
            cross_section_m2: f64,
        ) -> Result<Self, DiffusionError> {
            if cells == 0 {
                return Err(DiffusionError::InvalidInput {
                    field: "grid.slab_1d.cells",
                    reason: "slab requires at least one cell".into(),
                });
            }
            require_positive("grid.slab_1d.length_m", length_m)?;
            require_positive("grid.slab_1d.cross_section_m2", cross_section_m2)?;
            Self::graded([
                vec![length_m / cells as f64; cells],
                vec![cross_section_m2],
                vec![1.0],
            ])
        }

        /// Build a graded Cartesian grid from explicit positive per-axis cell widths.
        ///
        /// # Errors
        /// Returns [`DiffusionError::InvalidInput`] on empty axes, non-positive widths, or overflow.
        pub fn graded(widths: [Vec<f64>; 3]) -> Result<Self, DiffusionError> {
            let dims = [widths[0].len(), widths[1].len(), widths[2].len()];
            for (axis, list) in widths.iter().enumerate() {
                if list.is_empty() {
                    return Err(DiffusionError::InvalidInput {
                        field: "grid.widths",
                        reason: format!("axis {axis} widths must be non-empty"),
                    });
                }
                for &w in list {
                    require_positive("grid.widths", w)?;
                }
            }
            dims[0]
                .checked_mul(dims[1])
                .and_then(|v| v.checked_mul(dims[2]))
                .ok_or_else(|| DiffusionError::InvalidInput {
                    field: "grid.dims",
                    reason: "cell count overflows usize".into(),
                })?;
            let faces = [
                prefix_coords(&widths[0]),
                prefix_coords(&widths[1]),
                prefix_coords(&widths[2]),
            ];
            Ok(Self {
                widths,
                faces,
                dims,
            })
        }

        /// Cell counts `[nx, ny, nz]`.
        #[must_use]
        pub const fn dims(&self) -> [usize; 3] {
            self.dims
        }

        /// Total number of control volumes.
        #[must_use]
        pub const fn cell_count(&self) -> usize {
            self.dims[0] * self.dims[1] * self.dims[2]
        }

        /// Cell widths per axis.
        #[must_use]
        pub const fn axis_widths(&self) -> &[Vec<f64>; 3] {
            &self.widths
        }

        /// Face coordinates per axis (`n + 1` entries starting at `0.0`).
        #[must_use]
        pub const fn axis_faces(&self) -> &[Vec<f64>; 3] {
            &self.faces
        }

        /// Total box dimensions `[Lx, Ly, Lz]`.
        #[must_use]
        pub fn extent(&self) -> [f64; 3] {
            [
                *self.faces[0].last().expect("non-empty faces"),
                *self.faces[1].last().expect("non-empty faces"),
                *self.faces[2].last().expect("non-empty faces"),
            ]
        }

        /// Linear index of `(x, y, z)`.
        #[inline]
        #[must_use]
        pub const fn index(&self, x: usize, y: usize, z: usize) -> usize {
            (z * self.dims[1] + y) * self.dims[0] + x
        }

        /// Grid indices `[x, y, z]` of linear cell `c`.
        #[inline]
        #[must_use]
        pub const fn coords(&self, c: usize) -> [usize; 3] {
            let nx = self.dims[0];
            let ny = self.dims[1];
            let x = c % nx;
            let rem = c / nx;
            let y = rem % ny;
            let z = rem / ny;
            [x, y, z]
        }

        /// Cell widths `[dx, dy, dz]` of cell `c`.
        #[inline]
        #[must_use]
        pub fn widths(&self, c: usize) -> [f64; 3] {
            let [x, y, z] = self.coords(c);
            [self.widths[0][x], self.widths[1][y], self.widths[2][z]]
        }

        /// Cell center coordinate `[cx, cy, cz]` of cell `c`.
        #[inline]
        #[must_use]
        pub fn center(&self, c: usize) -> [f64; 3] {
            let [x, y, z] = self.coords(c);
            [
                0.5 * (self.faces[0][x] + self.faces[0][x + 1]),
                0.5 * (self.faces[1][y] + self.faces[1][y + 1]),
                0.5 * (self.faces[2][z] + self.faces[2][z + 1]),
            ]
        }

        /// Control-volume size `dx * dy * dz` of cell `c`, m^3.
        #[inline]
        #[must_use]
        pub fn volume(&self, c: usize) -> f64 {
            let w = self.widths(c);
            w[0] * w[1] * w[2]
        }

        /// Area of cell `c`'s face normal to `axis`, m^2.
        #[inline]
        #[must_use]
        pub fn face_area(&self, c: usize, axis: usize) -> f64 {
            let w = self.widths(c);
            w[(axis + 1) % 3] * w[(axis + 2) % 3]
        }

        /// Neighbor cell index across `face`, or `None` if `face` lies on the exterior boundary.
        #[inline]
        #[must_use]
        pub fn neighbor(&self, c: usize, face: BoxFace) -> Option<usize> {
            let [x, y, z] = self.coords(c);
            match face {
                BoxFace::XMin => x.checked_sub(1).map(|nx| self.index(nx, y, z)),
                BoxFace::XMax => (x + 1 < self.dims[0]).then(|| self.index(x + 1, y, z)),
                BoxFace::YMin => y.checked_sub(1).map(|ny| self.index(x, ny, z)),
                BoxFace::YMax => (y + 1 < self.dims[1]).then(|| self.index(x, y + 1, z)),
                BoxFace::ZMin => z.checked_sub(1).map(|nz| self.index(x, y, nz)),
                BoxFace::ZMax => (z + 1 < self.dims[2]).then(|| self.index(x, y, z + 1)),
            }
        }
    }

    fn prefix_coords(widths: &[f64]) -> Vec<f64> {
        let mut coords = Vec::with_capacity(widths.len() + 1);
        coords.push(0.0);
        for &w in widths {
            let prev = *coords.last().expect("seeded with 0.0");
            coords.push(prev + w);
        }
        coords
    }

    /// Numerical controls for finite-cell steady and transient solves.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct DiffusionSolveConfig {
        /// Linear solver true Euclidean relative-residual gate.
        pub linear_tolerance: f64,
        /// Nonlinear endpoint relative-residual gate (for `k(u)`, `S(u)`, or `Radiation`).
        pub nonlinear_tolerance: f64,
        /// Maximum nonlinear Newton / Picard iterations.
        pub max_nonlinear_iterations: usize,
        /// Relaxation factor in `(0, 1]` for nonlinear Picard updates (`1.0` = full step).
        pub relaxation: f64,
    }

    impl Default for DiffusionSolveConfig {
        fn default() -> Self {
            Self {
                linear_tolerance: 1e-11,
                nonlinear_tolerance: 1e-11,
                max_nonlinear_iterations: 64,
                relaxation: 1.0,
            }
        }
    }

    impl DiffusionSolveConfig {
        fn validate(self) -> Result<(), DiffusionError> {
            require_positive("config.linear_tolerance", self.linear_tolerance)?;
            require_positive("config.nonlinear_tolerance", self.nonlinear_tolerance)?;
            if self.max_nonlinear_iterations == 0 {
                return Err(DiffusionError::InvalidInput {
                    field: "config.max_nonlinear_iterations",
                    reason: "must be at least 1".into(),
                });
            }
            if !(self.relaxation.is_finite() && self.relaxation > 0.0 && self.relaxation <= 1.0) {
                return Err(DiffusionError::InvalidInput {
                    field: "config.relaxation",
                    reason: format!("relaxation must lie in (0, 1], got {}", self.relaxation),
                });
            }
            Ok(())
        }
    }

    /// Global extensive conservation ledger for one steady solve or transient step.
    ///
    /// - Steady: `residual = source_total - boundary_outward_total` (`[extensive]/s`).
    /// - Transient (over `dt`): `residual = stored_change + dt * boundary_outward_total - dt * source_total` (`[extensive]`),
    ///   where `source_total` and `boundary_outward_total` are step-integrated rates (`[extensive]/s`).
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct ConservationBalance {
        /// Change in total stored extensive inventory over the step (`0.0` for steady).
        pub stored_change: f64,
        /// Total volumetric source rate integrated over `Omega` (`[extensive]/s`).
        pub source_total: f64,
        /// Total net **OUTWARD** boundary extensive rate across all six faces (`[extensive]/s`).
        pub boundary_outward_total: f64,
        /// Integrated **OUTWARD** boundary rate per face (`BoxFace::ALL` order, `[extensive]/s`).
        pub face_outward: [f64; 6],
        /// Signed conservation defect (`[extensive]/s` for steady, `[extensive]` for transient).
        pub residual: f64,
        /// Reference magnitude used to normalize `residual`.
        pub scale: f64,
        /// `|residual| / scale`.
        pub relative_residual: f64,
    }

    /// Solved finite-cell potential field with conservation and solver evidence.
    #[derive(Debug, Clone, PartialEq)]
    pub struct FiniteCellSolution {
        /// Cell-center potentials in canonical `(z * ny + y) * nx + x` order.
        pub potential: Vec<f64>,
        /// Global conservation ledger and per-face outward flux totals.
        pub balance: ConservationBalance,
        /// Nonlinear iterations performed (`1` for linear solves).
        pub nonlinear_iterations: usize,
        /// Worst recomputed Euclidean relative residual across linear solves.
        pub linear_relative_residual: f64,
    }

    fn poll(cx: &Cx<'_>) -> Result<(), DiffusionError> {
        cx.checkpoint().map_err(|_| DiffusionError::Cancelled)
    }

    fn contact_map(
        grid: &CartesianGrid,
        op: &ScalarDiffusionOperator,
    ) -> Result<BTreeMap<(usize, usize), f64>, DiffusionError> {
        let cells = grid.cell_count();
        let mut map = BTreeMap::new();
        for c in &op.face_contacts {
            if c.cell_a >= cells || c.cell_b >= cells {
                return Err(DiffusionError::InvalidInput {
                    field: "face_contacts",
                    reason: format!(
                        "contact ({}, {}) out of range for {cells} cells",
                        c.cell_a, c.cell_b
                    ),
                });
            }
            let a = grid.coords(c.cell_a);
            let b = grid.coords(c.cell_b);
            let manhattan = a[0].abs_diff(b[0]) + a[1].abs_diff(b[1]) + a[2].abs_diff(b[2]);
            if manhattan != 1 {
                return Err(DiffusionError::InvalidInput {
                    field: "face_contacts",
                    reason: format!(
                        "contact cells ({}, {}) are not face-adjacent on the Cartesian grid",
                        c.cell_a, c.cell_b
                    ),
                });
            }
            let key = (c.cell_a.min(c.cell_b), c.cell_a.max(c.cell_b));
            if map.insert(key, c.area_resistance).is_some() {
                return Err(DiffusionError::InvalidInput {
                    field: "face_contacts",
                    reason: format!("duplicate face contact on cell pair {key:?}"),
                });
            }
        }
        Ok(map)
    }

    fn validate_source_len(
        grid: &CartesianGrid,
        source: &VolumetricSource,
    ) -> Result<(), DiffusionError> {
        if let VolumetricSource::CellValues(vals) = source {
            if vals.len() != grid.cell_count() {
                return Err(DiffusionError::InvalidInput {
                    field: "source.cell_values",
                    reason: format!(
                        "expected {} cell values, got {}",
                        grid.cell_count(),
                        vals.len()
                    ),
                });
            }
        }
        Ok(())
    }

    fn source_terms(source: &VolumetricSource, cell: usize) -> (f64, f64) {
        // Returns (q_const, sink_coeff) where q(u) = q_const - sink_coeff * u.
        match source {
            VolumetricSource::Zero => (0.0, 0.0),
            VolumetricSource::Uniform(q) => (*q, 0.0),
            VolumetricSource::LinearFeedback {
                constant,
                slope,
                reference_potential,
            } => (constant - slope * reference_potential, -slope),
            VolumetricSource::CellValues(vals) => (vals[cell], 0.0),
        }
    }

    fn has_steady_anchor(op: &ScalarDiffusionOperator) -> bool {
        let face_anchor = op.faces.iter().any(|f| f.anchors_potential());
        let source_anchor = matches!(
            op.source,
            VolumetricSource::LinearFeedback { slope, .. } if slope < 0.0
        );
        face_anchor || source_anchor
    }

    fn initial_guess_potential(
        grid: &CartesianGrid,
        op: &ScalarDiffusionOperator,
        previous: Option<&[f64]>,
    ) -> Vec<f64> {
        if let Some(prev) = previous {
            return prev.to_vec();
        }
        let mut sum = 0.0;
        let mut count = 0usize;
        for f in op.faces {
            match f {
                BoundaryTerm::Dirichlet { potential } => {
                    sum += potential;
                    count += 1;
                }
                BoundaryTerm::Robin {
                    coefficient,
                    reference_potential,
                } if coefficient > 0.0 => {
                    sum += reference_potential;
                    count += 1;
                }
                BoundaryTerm::Contact {
                    conductance,
                    partner_potential,
                } if conductance > 0.0 => {
                    sum += partner_potential;
                    count += 1;
                }
                BoundaryTerm::Radiation {
                    emissivity,
                    ambient_potential,
                    ..
                } if emissivity > 0.0 => {
                    sum += ambient_potential;
                    count += 1;
                }
                _ => {}
            }
        }
        let seed = if count > 0 {
            sum / count as f64
        } else {
            match &op.flux {
                FluxLaw::IsotropicTabulated { knots, .. } => {
                    0.5 * (knots[0].0 + knots[knots.len() - 1].0)
                }
                FluxLaw::TensorScaled { scale_knots, .. } => {
                    0.5 * (scale_knots[0].0 + scale_knots[scale_knots.len() - 1].0)
                }
                _ => 0.0,
            }
        };
        vec![seed; grid.cell_count()]
    }

    /// Solve the stationary scalar diffusion equation `div(-K(u) grad u) = q(x, u)`
    /// on `grid`.
    ///
    /// # Errors
    /// Refuses invalid inputs, unanchored steady problems, out-of-span tabular
    /// evaluations, linear breakdown, non-convergence, or cancellation.
    pub fn solve_steady(
        grid: &CartesianGrid,
        op: &ScalarDiffusionOperator,
        config: &DiffusionSolveConfig,
        cx: &Cx<'_>,
    ) -> Result<FiniteCellSolution, DiffusionError> {
        poll(cx)?;
        op.validate()?;
        config.validate()?;
        validate_source_len(grid, &op.source)?;
        let contacts = contact_map(grid, op)?;
        if !has_steady_anchor(op) {
            return Err(DiffusionError::UnanchoredSteady);
        }
        if op.flux.has_off_diagonal() {
            solve_hybrid_tensor(grid, op, &contacts, None, config, cx)
        } else {
            solve_two_point(grid, op, &contacts, None, config, cx)
        }
    }

    /// Advance one conservative backward-Euler step over `dt_s`.
    ///
    /// Solves `V_c (S(u_new[c]) - S(u_old[c])) / dt + sum_f J_f(u_new) = V_c q_c(u_new)`.
    ///
    /// # Errors
    /// Refuses `StorageLaw::Steady`, non-positive `dt_s`, mismatched field length,
    /// invalid inputs, solver breakdown, non-convergence, or cancellation.
    pub fn advance_backward_euler(
        grid: &CartesianGrid,
        op: &ScalarDiffusionOperator,
        previous_potential: &[f64],
        dt_s: f64,
        config: &DiffusionSolveConfig,
        cx: &Cx<'_>,
    ) -> Result<FiniteCellSolution, DiffusionError> {
        poll(cx)?;
        op.validate()?;
        config.validate()?;
        validate_source_len(grid, &op.source)?;
        require_positive("dt_s", dt_s)?;
        if op.storage.is_steady() {
            return Err(DiffusionError::MissingStorageLaw);
        }
        if previous_potential.len() != grid.cell_count() {
            return Err(DiffusionError::InvalidInput {
                field: "previous_potential",
                reason: format!(
                    "expected {} cell values, got {}",
                    grid.cell_count(),
                    previous_potential.len()
                ),
            });
        }
        let mut s_old = Vec::with_capacity(grid.cell_count());
        for &u in previous_potential {
            require_finite("previous_potential", u)?;
            s_old.push(op.storage.eval(u)?);
        }
        let contacts = contact_map(grid, op)?;
        let stage = TransientStage {
            dt_s,
            previous_potential,
            target_storage_density: &s_old,
        };
        if op.flux.has_off_diagonal() {
            solve_hybrid_tensor(grid, op, &contacts, Some(&stage), config, cx)
        } else {
            solve_two_point(grid, op, &contacts, Some(&stage), config, cx)
        }
    }

    /// Advance one L-stable, stiffly accurate 2-stage SDIRK2 step over `dt_s`
    /// (`gamma = 1 - 1/sqrt(2)`).
    ///
    /// Stage fluxes are combined with weights `(1 - gamma, gamma)` so the returned
    /// [`ConservationBalance`] closes the step storage change against the integrated
    /// boundary fluxes and volumetric sources to solver precision.
    ///
    /// # Errors
    /// Same admission and solver refusals as [`advance_backward_euler`].
    pub fn advance_sdirk2(
        grid: &CartesianGrid,
        op: &ScalarDiffusionOperator,
        previous_potential: &[f64],
        dt_s: f64,
        config: &DiffusionSolveConfig,
        cx: &Cx<'_>,
    ) -> Result<FiniteCellSolution, DiffusionError> {
        poll(cx)?;
        op.validate()?;
        config.validate()?;
        validate_source_len(grid, &op.source)?;
        require_positive("dt_s", dt_s)?;
        if op.storage.is_steady() {
            return Err(DiffusionError::MissingStorageLaw);
        }
        if previous_potential.len() != grid.cell_count() {
            return Err(DiffusionError::InvalidInput {
                field: "previous_potential",
                reason: format!(
                    "expected {} cell values, got {}",
                    grid.cell_count(),
                    previous_potential.len()
                ),
            });
        }
        let cells = grid.cell_count();
        let mut s_old = Vec::with_capacity(cells);
        for &u in previous_potential {
            require_finite("previous_potential", u)?;
            s_old.push(op.storage.eval(u)?);
        }
        let contacts = contact_map(grid, op)?;
        let g = SDIRK2_GAMMA;
        let dt1 = g * dt_s;

        // Stage 1: V (S(u1) - S(u0)) / (g dt) + F(u1) = 0
        let stage1_spec = TransientStage {
            dt_s: dt1,
            previous_potential,
            target_storage_density: &s_old,
        };
        let stage1 = if op.flux.has_off_diagonal() {
            solve_hybrid_tensor(grid, op, &contacts, Some(&stage1_spec), config, cx)?
        } else {
            solve_two_point(grid, op, &contacts, Some(&stage1_spec), config, cx)?
        };

        // Stage 2: V (S(u2) - S*(u0, u1)) / (g dt) + F(u2) = 0
        // where S* = S(u0) + ((1 - g) / g) * (S(u1) - S(u0)).
        let coeff = fs_time::SDIRK2_A21 / g;
        let mut s_star = Vec::with_capacity(cells);
        for c in 0..cells {
            let s1 = op.storage.eval(stage1.potential[c])?;
            s_star.push(s_old[c] + coeff * (s1 - s_old[c]));
        }
        let stage2_spec = TransientStage {
            dt_s: dt1,
            previous_potential: &stage1.potential,
            target_storage_density: &s_star,
        };
        let stage2 = if op.flux.has_off_diagonal() {
            solve_hybrid_tensor(grid, op, &contacts, Some(&stage2_spec), config, cx)?
        } else {
            solve_two_point(grid, op, &contacts, Some(&stage2_spec), config, cx)?
        };

        let mut stored_change = 0.0;
        for c in 0..cells {
            let s2 = op.storage.eval(stage2.potential[c])?;
            stored_change += grid.volume(c) * (s2 - s_old[c]);
        }
        let mut face_outward = [0.0; 6];
        for f in 0..6 {
            face_outward[f] =
                fs_time::SDIRK2_A21 * stage1.balance.face_outward[f] + g * stage2.balance.face_outward[f];
        }
        let boundary_outward_total: f64 = face_outward.iter().sum();
        let source_total =
            fs_time::SDIRK2_A21 * stage1.balance.source_total + g * stage2.balance.source_total;
        let residual = stored_change + dt_s * boundary_outward_total - dt_s * source_total;
        let scale = stored_change
            .abs()
            .max((dt_s * source_total).abs())
            .max(face_outward.iter().map(|v| (dt_s * v).abs()).sum::<f64>())
            .max(1e-30);

        Ok(FiniteCellSolution {
            potential: stage2.potential,
            balance: ConservationBalance {
                stored_change,
                source_total,
                boundary_outward_total,
                face_outward,
                residual,
                scale,
                relative_residual: residual.abs() / scale,
            },
            nonlinear_iterations: stage1.nonlinear_iterations + stage2.nonlinear_iterations,
            linear_relative_residual: stage1
                .linear_relative_residual
                .max(stage2.linear_relative_residual),
        })
    }

    struct TransientStage<'a> {
        dt_s: f64,
        previous_potential: &'a [f64],
        target_storage_density: &'a [f64],
    }

    fn series_conductance_per_area(g1: f64, g2: f64) -> f64 {
        let lo = g1.min(g2);
        let hi = g1.max(g2);
        if lo <= 0.0 {
            0.0
        } else {
            lo / (1.0 + lo / hi)
        }
    }

    /// Solve half-cell conduction in series with gray surface radiation:
    /// `g_half * (u_s - u_c) + eps * sigma * (u_s^4 - u_amb^4) = 0`.
    /// Returns `(outward_flux_density, d_flux_du_c)`.
    fn radiation_boundary_flux(
        u_c: f64,
        g_half: f64,
        eps: f64,
        u_amb: f64,
        sigma: f64,
    ) -> Result<(f64, f64), DiffusionError> {
        if !(u_c.is_finite() && u_c > 0.0) {
            return Err(DiffusionError::InvalidInput {
                field: "radiation.cell_potential",
                reason: format!("radiating cell temperature must be positive Kelvin, got {u_c}"),
            });
        }
        if eps == 0.0 || g_half <= 0.0 {
            return Ok((0.0, 0.0));
        }
        let rad = eps * sigma;
        let lo = u_c.min(u_amb);
        let hi = u_c.max(u_amb);
        if (hi - lo) == 0.0 {
            let g_rad = 4.0 * rad * u_c * u_c * u_c;
            return Ok((0.0, series_conductance_per_area(g_half, g_rad)));
        }
        let mut a = lo;
        let mut b = hi;
        let mut u_s = 0.5 * (a + b);
        for _ in 0..64 {
            let u2 = u_s * u_s;
            let u3 = u2 * u_s;
            let u4 = u2 * u2;
            let amb2 = u_amb * u_amb;
            let amb4 = amb2 * amb2;
            let f = g_half * (u_s - u_c) + rad * (u4 - amb4);
            let df = g_half + 4.0 * rad * u3;
            if f.abs() <= 1e-14 * (g_half * hi + rad * hi * hi * hi * hi).max(1e-30) {
                break;
            }
            if f < 0.0 {
                a = u_s;
            } else {
                b = u_s;
            }
            let newton = u_s - f / df;
            u_s = if newton > a && newton < b {
                newton
            } else {
                0.5 * (a + b)
            };
        }
        let u2 = u_s * u_s;
        let amb2 = u_amb * u_amb;
        // Exact algebraic factorization avoids catastrophic cancellation near u_s == u_amb.
        let flux = rad * (u_s - u_amb) * (u_s + u_amb) * (u2 + amb2);
        let g_rad = 4.0 * rad * u2 * u_s;
        let dflux_duc = series_conductance_per_area(g_half, g_rad);
        Ok((flux, dflux_duc))
    }

    /// Solve Kirchhoff half-cell diffusion in series with finite Robin/Contact coefficient `h`:
    /// `k_mean(u_c, u_s) / half_width * (u_s - u_c) = h * (u_ref - u_s)`.
    /// Returns effective per-area conductance `g_eff` such that outward flux is `g_eff * (u_c - u_ref)`.
    fn kirchhoff_robin_conductance_per_area(
        flux: &FluxLaw,
        u_c: f64,
        half_width: f64,
        h: f64,
        u_ref: f64,
    ) -> Result<f64, DiffusionError> {
        if h <= 0.0 {
            return Ok(0.0);
        }
        let mean_full = flux.kirchhoff_mean_scalar(u_c, u_ref)?;
        if (u_ref - u_c).abs() == 0.0 || mean_full == 0.0 {
            return Ok(series_conductance_per_area(mean_full / half_width, h));
        }
        let mut lo = 0.0_f64;
        let mut hi = 1.0_f64;
        let mut frac = 0.5;
        for _ in 0..80 {
            frac = 0.5 * (lo + hi);
            let u_s = frac.mul_add(u_ref - u_c, u_c);
            let k_mean = flux.kirchhoff_mean_scalar(u_c, u_s)?;
            let g_half = k_mean / half_width;
            // Want g_half * frac = h * (1 - frac)  <=>  frac_target = h / (h + g_half)
            let residual = g_half * frac - h * (1.0 - frac);
            if residual.abs() <= 1e-14 * (g_half + h).max(1e-30) {
                break;
            }
            if residual < 0.0 {
                lo = frac;
            } else {
                hi = frac;
            }
        }
        let u_s = frac.mul_add(u_ref - u_c, u_c);
        let k_mean = flux.kirchhoff_mean_scalar(u_c, u_s)?;
        Ok(series_conductance_per_area(k_mean / half_width, h))
    }

    fn interior_face_conductance(
        flux: &FluxLaw,
        axis: usize,
        u_a: f64,
        h_a: f64,
        u_b: f64,
        h_b: f64,
        area: f64,
        area_resistance: f64,
    ) -> Result<f64, DiffusionError> {
        let bulk_r = match flux {
            FluxLaw::IsotropicConstant(k) => {
                if *k <= 0.0 {
                    return Ok(0.0);
                }
                0.5 * (h_a + h_b) / *k
            }
            FluxLaw::TensorConstant(k) => {
                let kaa = k[axis][axis];
                if kaa <= 0.0 {
                    return Ok(0.0);
                }
                0.5 * (h_a + h_b) / kaa
            }
            FluxLaw::IsotropicTabulated {
                averaging: FaceConductivityRule::Harmonic,
                ..
            } => {
                let ka = flux.eval_tensor(u_a)?[0][0];
                let kb = flux.eval_tensor(u_b)?[0][0];
                if ka <= 0.0 || kb <= 0.0 {
                    return Ok(0.0);
                }
                0.5 * h_a / ka + 0.5 * h_b / kb
            }
            FluxLaw::IsotropicTabulated {
                averaging: FaceConductivityRule::Kirchhoff,
                ..
            } => {
                let km = flux.kirchhoff_mean_scalar(u_a, u_b)?;
                if km <= 0.0 {
                    return Ok(0.0);
                }
                0.5 * (h_a + h_b) / km
            }
            FluxLaw::TensorScaled { .. } => {
                let ka = flux.eval_tensor(u_a)?[axis][axis];
                let kb = flux.eval_tensor(u_b)?[axis][axis];
                if ka <= 0.0 || kb <= 0.0 {
                    return Ok(0.0);
                }
                0.5 * h_a / ka + 0.5 * h_b / kb
            }
        };
        let total_r = bulk_r + area_resistance;
        if !total_r.is_finite() || total_r <= 0.0 {
            return Err(DiffusionError::InvalidInput {
                field: "face_conductance",
                reason: "interior face resistance overflow or underflow".into(),
            });
        }
        Ok(area / total_r)
    }

    /// Evaluate exterior face contribution `(outward_rate, d_outward_du_c)` for cell `c`.
    fn boundary_face_eval(
        flux: &FluxLaw,
        term: BoundaryTerm,
        axis: usize,
        u_c: f64,
        cell_width: f64,
        area: f64,
    ) -> Result<(f64, f64), DiffusionError> {
        let half_w = 0.5 * cell_width;
        let is_kirchhoff = matches!(
            flux,
            FluxLaw::IsotropicTabulated {
                averaging: FaceConductivityRule::Kirchhoff,
                ..
            }
        );
        match term {
            BoundaryTerm::Flux { outward_flux } => Ok((area * outward_flux, 0.0)),
            BoundaryTerm::Dirichlet { potential } => {
                let k_face = if is_kirchhoff {
                    flux.kirchhoff_mean_scalar(u_c, potential)?
                } else {
                    flux.eval_tensor(u_c)?[axis][axis]
                };
                if k_face <= 0.0 {
                    return Ok((0.0, 0.0));
                }
                let g = area * k_face / half_w;
                Ok((g * (u_c - potential), g))
            }
            BoundaryTerm::Robin {
                coefficient,
                reference_potential,
            } => {
                if coefficient <= 0.0 {
                    return Ok((0.0, 0.0));
                }
                let g_per_area = if is_kirchhoff {
                    kirchhoff_robin_conductance_per_area(
                        flux,
                        u_c,
                        half_w,
                        coefficient,
                        reference_potential,
                    )?
                } else {
                    let k = flux.eval_tensor(u_c)?[axis][axis];
                    if k <= 0.0 {
                        0.0
                    } else {
                        series_conductance_per_area(k / half_w, coefficient)
                    }
                };
                let g = area * g_per_area;
                Ok((g * (u_c - reference_potential), g))
            }
            BoundaryTerm::Contact {
                conductance,
                partner_potential,
            } => {
                if conductance <= 0.0 {
                    return Ok((0.0, 0.0));
                }
                let g_per_area = if is_kirchhoff {
                    kirchhoff_robin_conductance_per_area(
                        flux,
                        u_c,
                        half_w,
                        conductance,
                        partner_potential,
                    )?
                } else {
                    let k = flux.eval_tensor(u_c)?[axis][axis];
                    if k <= 0.0 {
                        0.0
                    } else {
                        series_conductance_per_area(k / half_w, conductance)
                    }
                };
                let g = area * g_per_area;
                Ok((g * (u_c - partner_potential), g))
            }
            BoundaryTerm::Radiation {
                emissivity,
                ambient_potential,
                stefan_boltzmann,
            } => {
                let k = flux.eval_tensor(u_c)?[axis][axis];
                let g_half = if k <= 0.0 { 0.0 } else { k / half_w };
                let (flux_density, dflux) = radiation_boundary_flux(
                    u_c,
                    g_half,
                    emissivity,
                    ambient_potential,
                    stefan_boltzmann,
                )?;
                Ok((area * flux_density, area * dflux))
            }
        }
    }

    fn solve_symmetric_linear(
        grid: &CartesianGrid,
        diag: &[f64],
        coo_entries: &[(usize, usize, f64)],
        rhs: &[f64],
        tolerance: f64,
        cx: &Cx<'_>,
    ) -> Result<(Vec<f64>, f64), DiffusionError> {
        let n = diag.len();
        if n == 0 {
            return Ok((Vec::new(), 0.0));
        }
        let rhs_norm = norm2(rhs);
        if rhs_norm == 0.0 {
            return Ok((vec![0.0; n], 0.0));
        }
        // Fast exact O(n) tridiagonal lane for 1-D slabs (ny == 1 && nz == 1).
        if grid.dims[1] == 1 && grid.dims[2] == 1 && n == grid.dims[0] {
            let mut lower = vec![0.0; n.saturating_sub(1)];
            let mut upper = vec![0.0; n.saturating_sub(1)];
            let mut is_tridiag = true;
            for &(r, c, v) in coo_entries {
                if r == c {
                    continue;
                } else if r + 1 == c {
                    upper[r] += v;
                } else if c + 1 == r {
                    lower[c] += v;
                } else {
                    is_tridiag = false;
                    break;
                }
            }
            if is_tridiag {
                let mut ws = TridiagonalWorkspace::new(n).map_err(|e| {
                    DiffusionError::LinearSolveFailed {
                        detail: e.to_string(),
                    }
                })?;
                let mut x = vec![0.0; n];
                ws.solve_into(&lower, diag, &upper, rhs, &mut x, || {
                    cx.checkpoint().is_err()
                })
                .map_err(|e| match e {
                    fs_la::tridiagonal::TridiagonalError::Cancelled => DiffusionError::Cancelled,
                    other => DiffusionError::LinearSolveFailed {
                        detail: other.to_string(),
                    },
                })?;
                let mut res = vec![0.0; n];
                for i in 0..n {
                    let mut ax = diag[i] * x[i];
                    if i > 0 {
                        ax += lower[i - 1] * x[i - 1];
                    }
                    if i + 1 < n {
                        ax += upper[i] * x[i + 1];
                    }
                    res[i] = rhs[i] - ax;
                }
                let rel = norm2(&res) / rhs_norm;
                if !rel.is_finite() || rel > tolerance.max(1e-9) {
                    return Err(DiffusionError::LinearSolveFailed {
                        detail: format!("tridiagonal relative residual {rel:e} exceeds {tolerance:e}"),
                    });
                }
                return Ok((x, rel));
            }
        }

        let mut coo = Coo::new(n, n);
        for (i, &d) in diag.iter().enumerate() {
            coo.push(i, i, d);
        }
        for &(r, c, v) in coo_entries {
            if r != c && v != 0.0 {
                coo.push(r, c, v);
            }
        }
        let csr: Csr = coo.assemble();
        poll(cx)?;
        let sym = SymbolicLdlt::analyze(&csr, DirectOrdering::Amd).map_err(|e| {
            DiffusionError::LinearSolveFailed {
                detail: e.to_string(),
            }
        })?;
        poll(cx)?;
        let factor = sym
            .factor(&csr, &LdltOptions::default())
            .map_err(|e| DiffusionError::LinearSolveFailed {
                detail: e.to_string(),
            })?;
        poll(cx)?;
        let x = factor.solve(rhs);
        let mut ax = vec![0.0; n];
        csr.spmv(&x, &mut ax);
        let res: Vec<f64> = rhs.iter().zip(&ax).map(|(b, a)| b - a).collect();
        let rel = norm2(&res) / rhs_norm;
        if !rel.is_finite() || rel > tolerance.max(1e-9) {
            return Err(DiffusionError::LinearSolveFailed {
                detail: format!("LDLT relative residual {rel:e} exceeds {tolerance:e}"),
            });
        }
        Ok((x, rel))
    }

    fn solve_two_point(
        grid: &CartesianGrid,
        op: &ScalarDiffusionOperator,
        contacts: &BTreeMap<(usize, usize), f64>,
        stage: Option<&TransientStage<'_>>,
        config: &DiffusionSolveConfig,
        cx: &Cx<'_>,
    ) -> Result<FiniteCellSolution, DiffusionError> {
        let n = grid.cell_count();
        let has_radiation = op
            .faces
            .iter()
            .any(|f| matches!(f, BoundaryTerm::Radiation { .. }));
        let has_nonlinear_storage = matches!(op.storage, StorageLaw::Tabulated { .. });
        let is_nonlinear = op.flux.is_state_dependent() || has_radiation || has_nonlinear_storage;
        let max_iters = if is_nonlinear {
            config.max_nonlinear_iterations
        } else {
            1
        };

        let mut u = initial_guess_potential(grid, op, stage.map(|s| s.previous_potential));
        let mut worst_lin_res = 0.0_f64;
        let mut performed = 0usize;

        for iter in 1..=max_iters {
            poll(cx)?;
            performed = iter;
            let mut diag = vec![0.0; n];
            let mut off: Vec<(usize, usize, f64)> = Vec::with_capacity(6 * n);
            let mut residual = vec![0.0; n];
            let mut scale_vec = vec![0.0; n];

            // Storage and volumetric sources.
            for c in 0..n {
                if c % 1024 == 0 {
                    poll(cx)?;
                }
                let vol = grid.volume(c);
                let (q_const, sink_coeff) = source_terms(&op.source, c);
                let q_rate = vol * (q_const - sink_coeff * u[c]);
                residual[c] -= q_rate;
                diag[c] += vol * sink_coeff;
                scale_vec[c] += (vol * q_const).abs() + (vol * sink_coeff * u[c]).abs();

                if let Some(st) = stage {
                    let s_now = op.storage.eval(u[c])?;
                    let ds_du = op.storage.derivative(u[c])?;
                    let rate = vol * (s_now - st.target_storage_density[c]) / st.dt_s;
                    let tang = vol * ds_du / st.dt_s;
                    residual[c] += rate;
                    diag[c] += tang;
                    scale_vec[c] += rate.abs() + (tang * (u[c] - st.previous_potential[c])).abs();
                }
            }

            // Interior faces (each unordered adjacent pair processed once).
            for c in 0..n {
                if c % 1024 == 0 {
                    poll(cx)?;
                }
                let widths_c = grid.widths(c);
                for face in [BoxFace::XMax, BoxFace::YMax, BoxFace::ZMax] {
                    if let Some(nb) = grid.neighbor(c, face) {
                        let axis = face.axis();
                        let area = grid.face_area(c, axis);
                        let key = (c.min(nb), c.max(nb));
                        let area_r = contacts.get(&key).copied().unwrap_or(0.0);
                        let g = interior_face_conductance(
                            &op.flux,
                            axis,
                            u[c],
                            widths_c[axis],
                            u[nb],
                            grid.widths(nb)[axis],
                            area,
                            area_r,
                        )?;
                        if g > 0.0 {
                            let flux = g * (u[c] - u[nb]);
                            residual[c] += flux;
                            residual[nb] -= flux;
                            diag[c] += g;
                            diag[nb] += g;
                            off.push((c, nb, -g));
                            off.push((nb, c, -g));
                            scale_vec[c] += flux.abs();
                            scale_vec[nb] += flux.abs();
                        }
                    }
                }
                // Exterior faces.
                for face in BoxFace::ALL {
                    if grid.neighbor(c, face).is_none() {
                        let axis = face.axis();
                        let area = grid.face_area(c, axis);
                        let (out_rate, d_rate) = boundary_face_eval(
                            &op.flux,
                            op.faces[face.index()],
                            axis,
                            u[c],
                            widths_c[axis],
                            area,
                        )?;
                        residual[c] += out_rate;
                        diag[c] += d_rate;
                        scale_vec[c] += out_rate.abs() + d_rate.abs();
                    }
                }
            }

            let res_norm = norm2(&residual);
            let scale_norm = norm2(&scale_vec).max(1e-30);

            // Solve J * delta = -residual.
            let neg_res: Vec<f64> = residual.iter().map(|r| -r).collect();
            let (delta, lin_rel) =
                solve_symmetric_linear(grid, &diag, &off, &neg_res, config.linear_tolerance, cx)?;
            worst_lin_res = worst_lin_res.max(lin_rel);

            // Apply damped update (backtracking if a trial leaves a tabulated span or hits non-positive T on radiation).
            let mut step = if is_nonlinear { config.relaxation } else { 1.0 };
            let mut accepted = false;
            let flux_bounds = match &op.flux {
                FluxLaw::IsotropicTabulated { knots, .. } => {
                    Some((knots[0].0, knots[knots.len() - 1].0))
                }
                FluxLaw::TensorScaled { scale_knots, .. } => {
                    Some((scale_knots[0].0, scale_knots[scale_knots.len() - 1].0))
                }
                _ => None,
            };
            let storage_bounds = match &op.storage {
                StorageLaw::Tabulated { knots } => Some((knots[0].0, knots[knots.len() - 1].0)),
                _ => None,
            };
            for _ in 0..24 {
                let mut trial = Vec::with_capacity(n);
                let mut valid = true;
                for i in 0..n {
                    let mut cand = u[i] + step * delta[i];
                    if !cand.is_finite() || (has_radiation && cand <= 0.0) {
                        valid = false;
                        break;
                    }
                    // Snap strictly machine-roundoff boundary overshoot (e.g. -1e-18 at M = 0.0
                    // on a dry Kirchhoff slab) without ever hiding genuine out-of-span excursions.
                    for bounds in [flux_bounds, storage_bounds].into_iter().flatten() {
                        let (lo, hi) = bounds;
                        let tol = 64.0 * f64::EPSILON * (hi - lo).abs().max(1.0);
                        if cand < lo && lo - cand <= tol {
                            cand = lo;
                        } else if cand > hi && cand - hi <= tol {
                            cand = hi;
                        }
                    }
                    if op.flux.eval_tensor(cand).is_err() || op.storage.eval(cand).is_err() {
                        valid = false;
                        break;
                    }
                    trial.push(cand);
                }
                if valid {
                    u = trial;
                    accepted = true;
                    break;
                }
                step *= 0.5;
            }
            if !accepted {
                return Err(DiffusionError::NonlinearNotConverged {
                    iterations: iter,
                    relative_residual: res_norm / scale_norm,
                    tolerance: config.nonlinear_tolerance,
                });
            }

            if !is_nonlinear {
                break;
            }

            // Check BOTH local cell residual AND global conservation balance
            // (with arithmetic roundoff floor so trivial zero-flux equilibria converge).
            let (post_res, post_scale, global_res, global_scale, arith_scale) =
                evaluate_two_point_residual(grid, op, contacts, stage, &u, cx)?;
            let roundoff_floor = 128.0 * f64::EPSILON * arith_scale;
            let local_ok =
                post_res <= config.nonlinear_tolerance * post_scale.max(1e-30) + roundoff_floor;
            let global_ok =
                global_res <= config.nonlinear_tolerance * global_scale.max(1e-30) + roundoff_floor;
            if local_ok && global_ok {
                break;
            }
            if iter == max_iters {
                let rel_local = post_res / post_scale.max(arith_scale).max(1e-30);
                let rel_global = global_res / global_scale.max(arith_scale).max(1e-30);
                return Err(DiffusionError::NonlinearNotConverged {
                    iterations: iter,
                    relative_residual: rel_local.max(rel_global),
                    tolerance: config.nonlinear_tolerance,
                });
            }
        }

        let balance = compute_two_point_balance(grid, op, stage, &u)?;
        Ok(FiniteCellSolution {
            potential: u,
            balance,
            nonlinear_iterations: performed,
            linear_relative_residual: worst_lin_res,
        })
    }

    fn evaluate_two_point_residual(
        grid: &CartesianGrid,
        op: &ScalarDiffusionOperator,
        contacts: &BTreeMap<(usize, usize), f64>,
        stage: Option<&TransientStage<'_>>,
        u: &[f64],
        cx: &Cx<'_>,
    ) -> Result<(f64, f64, f64, f64, f64), DiffusionError> {
        let n = grid.cell_count();
        let mut residual = vec![0.0; n];
        let mut scale = vec![0.0; n];
        let mut arith = vec![0.0; n];
        let mut stored_rate_sum = 0.0_f64;
        let mut source_rate_sum = 0.0_f64;
        let mut face_outward = [0.0_f64; 6];
        for c in 0..n {
            if c % 1024 == 0 {
                poll(cx)?;
            }
            let vol = grid.volume(c);
            let (q_const, sink_coeff) = source_terms(&op.source, c);
            let q_rate = vol * (q_const - sink_coeff * u[c]);
            residual[c] -= q_rate;
            scale[c] += q_rate.abs();
            source_rate_sum += q_rate;
            arith[c] += (vol * q_const).abs() + (vol * sink_coeff * u[c]).abs();
            if let Some(st) = stage {
                let s_now = op.storage.eval(u[c])?;
                let ds_du = op.storage.derivative(u[c])?;
                let rate = vol * (s_now - st.target_storage_density[c]) / st.dt_s;
                residual[c] += rate;
                scale[c] += rate.abs();
                stored_rate_sum += rate;
                arith[c] += rate.abs() + (vol * ds_du * u[c].abs()) / st.dt_s;
            }
            let widths_c = grid.widths(c);
            for face in [BoxFace::XMax, BoxFace::YMax, BoxFace::ZMax] {
                if let Some(nb) = grid.neighbor(c, face) {
                    let axis = face.axis();
                    let area = grid.face_area(c, axis);
                    let key = (c.min(nb), c.max(nb));
                    let area_r = contacts.get(&key).copied().unwrap_or(0.0);
                    let g = interior_face_conductance(
                        &op.flux,
                        axis,
                        u[c],
                        widths_c[axis],
                        u[nb],
                        grid.widths(nb)[axis],
                        area,
                        area_r,
                    )?;
                    let flux = g * (u[c] - u[nb]);
                    let mag = g * (u[c].abs() + u[nb].abs());
                    residual[c] += flux;
                    residual[nb] -= flux;
                    scale[c] += flux.abs();
                    scale[nb] += flux.abs();
                    arith[c] += mag;
                    arith[nb] += mag;
                }
            }
            for face in BoxFace::ALL {
                if grid.neighbor(c, face).is_none() {
                    let axis = face.axis();
                    let area = grid.face_area(c, axis);
                    let (out_rate, d_rate) = boundary_face_eval(
                        &op.flux,
                        op.faces[face.index()],
                        axis,
                        u[c],
                        widths_c[axis],
                        area,
                    )?;
                    residual[c] += out_rate;
                    scale[c] += out_rate.abs();
                    face_outward[face.index()] += out_rate;
                    arith[c] += out_rate.abs() + d_rate.abs() * u[c].abs().max(1.0);
                }
            }
        }
        let global_res = residual.iter().sum::<f64>().abs();
        let boundary_abs: f64 = face_outward.iter().map(|v| v.abs()).sum();
        let global_scale = stored_rate_sum
            .abs()
            .max(source_rate_sum.abs())
            .max(boundary_abs);
        Ok((
            norm2(&residual),
            norm2(&scale),
            global_res,
            global_scale,
            norm2(&arith),
        ))
    }

    fn compute_two_point_balance(
        grid: &CartesianGrid,
        op: &ScalarDiffusionOperator,
        stage: Option<&TransientStage<'_>>,
        u: &[f64],
    ) -> Result<ConservationBalance, DiffusionError> {
        let n = grid.cell_count();
        let mut stored_change = 0.0;
        let mut source_total = 0.0;
        let mut face_outward = [0.0; 6];

        for c in 0..n {
            let vol = grid.volume(c);
            let (q_const, sink_coeff) = source_terms(&op.source, c);
            source_total += vol * (q_const - sink_coeff * u[c]);
            if let Some(st) = stage {
                let s_now = op.storage.eval(u[c])?;
                stored_change += vol * (s_now - st.target_storage_density[c]);
            }
            let widths_c = grid.widths(c);
            for face in BoxFace::ALL {
                if grid.neighbor(c, face).is_none() {
                    let axis = face.axis();
                    let area = grid.face_area(c, axis);
                    let (out_rate, _) = boundary_face_eval(
                        &op.flux,
                        op.faces[face.index()],
                        axis,
                        u[c],
                        widths_c[axis],
                        area,
                    )?;
                    face_outward[face.index()] += out_rate;
                }
            }
        }
        let boundary_outward_total: f64 = face_outward.iter().sum();
        let (residual, scale) = if let Some(st) = stage {
            let r = stored_change + st.dt_s * boundary_outward_total - st.dt_s * source_total;
            let s = stored_change
                .abs()
                .max((st.dt_s * source_total).abs())
                .max(face_outward.iter().map(|v| (st.dt_s * v).abs()).sum::<f64>())
                .max(1e-30);
            (r, s)
        } else {
            let r = source_total - boundary_outward_total;
            let s = source_total
                .abs()
                .max(face_outward.iter().map(|v| v.abs()).sum::<f64>())
                .max(1e-30);
            (r, s)
        };
        Ok(ConservationBalance {
            stored_change,
            source_total,
            boundary_outward_total,
            face_outward,
            residual,
            scale,
            relative_residual: residual.abs() / scale,
        })
    }

    // -----------------------------------------------------------------------
    // Full-tensor Cartesian hybrid finite-volume Schur complement (Droniou 2010)
    // -----------------------------------------------------------------------

    #[derive(Clone, Copy)]
    struct HybridLocalOp {
        matrix: [[f64; 6]; 6],
        cell_link: [f64; 6],
        cell_diag: f64,
    }

    impl HybridLocalOp {
        fn new(k: [[f64; 3]; 3], widths: [f64; 3]) -> Result<Self, DiffusionError> {
            let mut matrix = [[0.0; 6]; 6];
            let mut cell_link = [0.0; 6];
            for f in 0..6 {
                let a = f / 2;
                let half = widths[(a + 1) % 3] * widths[(a + 2) % 3] * (k[a][a] / (0.5 * widths[a]));
                if !half.is_finite() || half <= 0.0 {
                    return Err(DiffusionError::InvalidInput {
                        field: "flux.tensor",
                        reason: "hybrid local tensor half-cell conductance is not positive".into(),
                    });
                }
                cell_link[f] = half;
                matrix[f][f] = half;
                for g in 0..f {
                    let b = g / 2;
                    if a == b {
                        continue;
                    }
                    let sign = if (f & 1) == (g & 1) { 1.0 } else { -1.0 };
                    let value = sign * widths[3 - a - b] * k[a][b];
                    matrix[f][g] = value;
                    matrix[g][f] = value;
                }
            }
            let cell_diag: f64 = cell_link.iter().sum();
            Ok(Self {
                matrix,
                cell_link,
                cell_diag,
            })
        }

        fn schur(&self, added_diag: f64) -> [[f64; 6]; 6] {
            let denom = self.cell_diag + added_diag;
            let mut reduced = self.matrix;
            for f in 0..6 {
                for g in 0..=f {
                    let v = self.matrix[f][g] - (self.cell_link[f] / denom) * self.cell_link[g];
                    reduced[f][g] = v;
                    reduced[g][f] = v;
                }
            }
            reduced
        }

        fn outward_fluxes(&self, u_cell: f64, face_u: [f64; 6]) -> [f64; 6] {
            let diff = face_u.map(|v| v - u_cell);
            self.matrix.map(|row| {
                -row.iter()
                    .zip(diff)
                    .fold(0.0, |sum, (a, d)| a.mul_add(d, sum))
            })
        }
    }

    fn solve_hybrid_tensor(
        grid: &CartesianGrid,
        op: &ScalarDiffusionOperator,
        contacts: &BTreeMap<(usize, usize), f64>,
        stage: Option<&TransientStage<'_>>,
        config: &DiffusionSolveConfig,
        cx: &Cx<'_>,
    ) -> Result<FiniteCellSolution, DiffusionError> {
        if op
            .faces
            .iter()
            .any(|f| matches!(f, BoundaryTerm::Radiation { .. }))
        {
            return Err(DiffusionError::InvalidInput {
                field: "boundary.radiation",
                reason: "surface radiation on rotated full-tensor hybrid FV is not yet admitted; use an axis-aligned tensor or linearized Robin".into(),
            });
        }
        let cells = grid.cell_count();
        let is_nonlinear =
            op.flux.is_state_dependent() || matches!(op.storage, StorageLaw::Tabulated { .. });
        let max_iters = if is_nonlinear {
            config.max_nonlinear_iterations
        } else {
            1
        };

        // Allocate global face trace indices: shared across perfect interior faces,
        // split with a joint conductance across finite FaceContact pairs.
        let mut face_ids = vec![[usize::MAX; 6]; cells];
        let mut next_id = 0usize;
        let mut joints: Vec<(usize, usize, f64)> = Vec::new();
        let mut known: Vec<Option<f64>> = Vec::new();

        for c in 0..cells {
            for face in BoxFace::ALL {
                let fi = face.index();
                if face_ids[c][fi] != usize::MAX {
                    continue;
                }
                if let Some(nb) = grid.neighbor(c, face) {
                    let opp = fi ^ 1;
                    let key = (c.min(nb), c.max(nb));
                    let r_contact = contacts.get(&key).copied().unwrap_or(0.0);
                    if r_contact > 0.0 {
                        let id_a = next_id;
                        next_id += 1;
                        known.push(None);
                        let id_b = next_id;
                        next_id += 1;
                        known.push(None);
                        face_ids[c][fi] = id_a;
                        face_ids[nb][opp] = id_b;
                        joints.push((id_a, id_b, grid.face_area(c, face.axis()) / r_contact));
                    } else {
                        let id = next_id;
                        next_id += 1;
                        known.push(None);
                        face_ids[c][fi] = id;
                        face_ids[nb][opp] = id;
                    }
                } else {
                    let id = next_id;
                    next_id += 1;
                    let prescribed = match op.faces[fi] {
                        BoundaryTerm::Dirichlet { potential } => Some(potential),
                        _ => None,
                    };
                    known.push(prescribed);
                    face_ids[c][fi] = id;
                }
            }
        }

        // Map free face traces to compact indices 0..n_free.
        let mut free_of = vec![usize::MAX; next_id];
        let mut n_free = 0usize;
        for id in 0..next_id {
            if known[id].is_none() {
                free_of[id] = n_free;
                n_free += 1;
            }
        }

        let mut u = initial_guess_potential(grid, op, stage.map(|s| s.previous_potential));
        let mut face_u_all = vec![0.0; next_id];
        let mut worst_lin_res = 0.0_f64;
        let mut performed = 0usize;

        for iter in 1..=max_iters {
            poll(cx)?;
            performed = iter;

            let mut locals = Vec::with_capacity(cells);
            let mut added_diag = vec![0.0; cells];
            let mut cell_rhs = vec![0.0; cells];

            for c in 0..cells {
                let k = op.flux.eval_tensor(u[c])?;
                locals.push(HybridLocalOp::new(k, grid.widths(c))?);
                let vol = grid.volume(c);
                let (q_const, sink_coeff) = source_terms(&op.source, c);
                let mut d = vol * sink_coeff;
                let mut b = vol * q_const;
                if let Some(st) = stage {
                    let s_now = op.storage.eval(u[c])?;
                    let ds_du = op.storage.derivative(u[c])?;
                    let c_dt = vol * ds_du / st.dt_s;
                    d += c_dt;
                    b += c_dt * u[c] - vol * (s_now - st.target_storage_density[c]) / st.dt_s;
                }
                added_diag[c] = d;
                cell_rhs[c] = b;
            }

            let mut coo = Coo::new(n_free, n_free);
            let mut rhs = vec![0.0; n_free];

            for c in 0..cells {
                let loc = &locals[c];
                let schur = loc.schur(added_diag[c]);
                let denom = loc.cell_diag + added_diag[c];
                let ids = face_ids[c];
                for f in 0..6 {
                    let id_f = ids[f];
                    let row = free_of[id_f];
                    if row == usize::MAX {
                        continue;
                    }
                    rhs[row] += (loc.cell_link[f] / denom) * cell_rhs[c];
                    for g in 0..6 {
                        let id_g = ids[g];
                        let val = schur[f][g];
                        if let Some(u_d) = known[id_g] {
                            rhs[row] -= val * u_d;
                        } else {
                            coo.push(row, free_of[id_g], val);
                        }
                    }
                    // Exterior boundary conditions on free boundary traces.
                    let face = BoxFace::ALL[f];
                    if grid.neighbor(c, face).is_none() {
                        let area = grid.face_area(c, face.axis());
                        match op.faces[f] {
                            BoundaryTerm::Flux { outward_flux } => {
                                rhs[row] -= area * outward_flux;
                            }
                            BoundaryTerm::Robin {
                                coefficient,
                                reference_potential,
                            } if coefficient > 0.0 => {
                                let g_b = area * coefficient;
                                coo.push(row, row, g_b);
                                rhs[row] += g_b * reference_potential;
                            }
                            BoundaryTerm::Contact {
                                conductance,
                                partner_potential,
                            } if conductance > 0.0 => {
                                let g_b = area * conductance;
                                coo.push(row, row, g_b);
                                rhs[row] += g_b * partner_potential;
                            }
                            _ => {}
                        }
                    }
                }
            }

            for &(id_a, id_b, g) in &joints {
                let ra = free_of[id_a];
                let rb = free_of[id_b];
                if ra != usize::MAX {
                    coo.push(ra, ra, g);
                }
                if rb != usize::MAX {
                    coo.push(rb, rb, g);
                }
                if ra != usize::MAX && rb != usize::MAX {
                    coo.push(ra, rb, -g);
                    coo.push(rb, ra, -g);
                }
            }

            let free_sol = if n_free > 0 {
                let csr = coo.assemble();
                let sym = SymbolicLdlt::analyze(&csr, DirectOrdering::Amd).map_err(|e| {
                    DiffusionError::LinearSolveFailed {
                        detail: e.to_string(),
                    }
                })?;
                let factor = sym.factor(&csr, &LdltOptions::default()).map_err(|e| {
                    DiffusionError::LinearSolveFailed {
                        detail: e.to_string(),
                    }
                })?;
                let sol = factor.solve(&rhs);
                let rhs_norm = norm2(&rhs);
                if rhs_norm > 0.0 {
                    let mut ax = vec![0.0; n_free];
                    csr.spmv(&sol, &mut ax);
                    let res: Vec<f64> = rhs.iter().zip(&ax).map(|(b, a)| b - a).collect();
                    let rel = norm2(&res) / rhs_norm;
                    if !rel.is_finite() || rel > config.linear_tolerance.max(1e-9) {
                        return Err(DiffusionError::LinearSolveFailed {
                            detail: format!("hybrid LDLT relative residual {rel:e}"),
                        });
                    }
                    worst_lin_res = worst_lin_res.max(rel);
                }
                sol
            } else {
                Vec::new()
            };

            for id in 0..next_id {
                face_u_all[id] = known[id].unwrap_or_else(|| free_sol[free_of[id]]);
            }

            let mut u_next = vec![0.0; cells];
            for c in 0..cells {
                let loc = &locals[c];
                let denom = loc.cell_diag + added_diag[c];
                let mut num = cell_rhs[c];
                for f in 0..6 {
                    num += loc.cell_link[f] * face_u_all[face_ids[c][f]];
                }
                u_next[c] = num / denom;
            }

            let diff_norm = norm2(
                &u_next
                    .iter()
                    .zip(&u)
                    .map(|(a, b)| a - b)
                    .collect::<Vec<_>>(),
            );
            let u_norm = norm2(&u_next).max(1.0);
            if is_nonlinear {
                for i in 0..cells {
                    u[i] += config.relaxation * (u_next[i] - u[i]);
                }
                if diff_norm <= config.nonlinear_tolerance * u_norm {
                    break;
                }
                if iter == max_iters {
                    return Err(DiffusionError::NonlinearNotConverged {
                        iterations: iter,
                        relative_residual: diff_norm / u_norm,
                        tolerance: config.nonlinear_tolerance,
                    });
                }
            } else {
                u = u_next;
                break;
            }
        }

        // Independently evaluate conservation ledger from the final cell and face potentials.
        let mut stored_change = 0.0;
        let mut source_total = 0.0;
        let mut face_outward = [0.0; 6];
        for c in 0..cells {
            let k = op.flux.eval_tensor(u[c])?;
            let loc = HybridLocalOp::new(k, grid.widths(c))?;
            let face_u = [0, 1, 2, 3, 4, 5].map(|f| face_u_all[face_ids[c][f]]);
            let outward = loc.outward_fluxes(u[c], face_u);
            let vol = grid.volume(c);
            let (q_const, sink_coeff) = source_terms(&op.source, c);
            source_total += vol * (q_const - sink_coeff * u[c]);
            if let Some(st) = stage {
                let s_now = op.storage.eval(u[c])?;
                stored_change += vol * (s_now - st.target_storage_density[c]);
            }
            for face in BoxFace::ALL {
                if grid.neighbor(c, face).is_none() {
                    face_outward[face.index()] += outward[face.index()];
                }
            }
        }
        let boundary_outward_total: f64 = face_outward.iter().sum();
        let (residual, scale) = if let Some(st) = stage {
            let r = stored_change + st.dt_s * boundary_outward_total - st.dt_s * source_total;
            let s = stored_change
                .abs()
                .max((st.dt_s * source_total).abs())
                .max(face_outward.iter().map(|v| (st.dt_s * v).abs()).sum::<f64>())
                .max(1e-30);
            (r, s)
        } else {
            let r = source_total - boundary_outward_total;
            let s = source_total
                .abs()
                .max(face_outward.iter().map(|v| v.abs()).sum::<f64>())
                .max(1e-30);
            (r, s)
        };

        Ok(FiniteCellSolution {
            potential: u,
            balance: ConservationBalance {
                stored_change,
                source_total,
                boundary_outward_total,
                face_outward,
                residual,
                scale,
                relative_residual: residual.abs() / scale,
            },
            nonlinear_iterations: performed,
            linear_relative_residual: worst_lin_res,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::finite_cell::{
        CartesianGrid, DiffusionSolveConfig, advance_backward_euler, advance_sdirk2, solve_steady,
    };
    use super::*;
    use fs_alloc::{ArenaConfig, ArenaPool};
    use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};

    fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
        let gate = CancelGate::new();
        ArenaPool::new(ArenaConfig::default()).scope(|arena| {
            f(&Cx::new(
                &gate,
                arena,
                StreamKey {
                    seed: 7,
                    kernel_id: 73,
                    tile: 0,
                    iteration: 0,
                },
                Budget::INFINITE,
                ExecMode::Deterministic,
            ))
        })
    }

    #[test]
    fn carrier_dimensions_are_exact_for_heat_moisture_species_and_charge() {
        let heat = DiffusionCarrier::Heat.units();
        assert_eq!(heat.storage_coeff_dims(), [-1, 1, -2, -1, 0, 0]);
        assert_eq!(heat.flux_coeff_dims(), [1, 1, -3, -1, 0, 0]);
        assert_eq!(heat.flux_density_dims(), [0, 1, -3, 0, 0, 0]);
        assert_eq!(heat.transfer_coeff_dims(), [0, 1, -3, -1, 0, 0]);
        assert!(DiffusionCarrier::Heat.allows_radiation());

        let moisture = DiffusionCarrier::Moisture.units();
        assert_eq!(moisture.storage_coeff_dims(), [-3, 1, 0, 0, 0, 0]);
        assert_eq!(moisture.flux_coeff_dims(), [-1, 1, -1, 0, 0, 0]);
        assert_eq!(moisture.flux_density_dims(), [-2, 1, -1, 0, 0, 0]);
        assert_eq!(moisture.transfer_coeff_dims(), [-2, 1, -1, 0, 0, 0]);
        assert!(!DiffusionCarrier::Moisture.allows_radiation());

        let species = DiffusionCarrier::Species.units();
        assert_eq!(species.storage_coeff_dims(), [0, 0, 0, 0, 0, 0]);
        assert_eq!(species.flux_coeff_dims(), [2, 0, -1, 0, 0, 0]);
        assert_eq!(species.flux_density_dims(), [-2, 0, -1, 0, 0, 1]);
        assert_eq!(species.transfer_coeff_dims(), [1, 0, -1, 0, 0, 0]);
        assert!(!DiffusionCarrier::Species.allows_radiation());

        let charge = DiffusionCarrier::Charge.units();
        assert_eq!(charge.storage_coeff_dims(), [-5, -1, 4, 0, 2, 0]);
        assert_eq!(charge.flux_coeff_dims(), [-3, -1, 3, 0, 2, 0]);
        assert_eq!(charge.flux_density_dims(), [-2, 0, 0, 0, 1, 0]);
        assert_eq!(charge.transfer_coeff_dims(), [-4, -1, 3, 0, 2, 0]);
        assert!(!DiffusionCarrier::Charge.allows_radiation());
    }

    #[test]
    fn radiation_is_refused_for_moisture_species_and_charge() {
        let mut faces = [BoundaryTerm::zero_flux(); 6];
        faces[BoxFace::XMin.index()] = BoundaryTerm::Dirichlet { potential: 350.0 };
        faces[BoxFace::XMax.index()] = BoundaryTerm::radiation(0.8, 300.0);

        assert!(
            ScalarDiffusionOperator::heat(
                StorageLaw::Steady,
                FluxLaw::IsotropicConstant(10.0),
                VolumetricSource::Zero,
                faces,
            )
            .is_ok()
        );

        for carrier in [
            DiffusionCarrier::Moisture,
            DiffusionCarrier::Species,
            DiffusionCarrier::Charge,
        ] {
            let err = ScalarDiffusionOperator::new(
                carrier,
                StorageLaw::Steady,
                FluxLaw::IsotropicConstant(1.0),
                VolumetricSource::Zero,
                faces,
            )
            .expect_err("radiation must be refused on non-thermal carrier");
            assert!(matches!(
                err,
                DiffusionError::UnsupportedBoundaryForCarrier {
                    boundary: "Radiation",
                    ..
                }
            ));
        }
    }

    #[test]
    fn all_four_carriers_solve_same_operator_with_exact_conservation() {
        with_cx(|cx| {
        let grid = CartesianGrid::slab_1d(16, 0.2, 0.05).unwrap();
        let cfg = DiffusionSolveConfig::default();

        // 1. Heat: steady with radiation on XMax, Dirichlet on XMin
        let mut heat_faces = [BoundaryTerm::zero_flux(); 6];
        heat_faces[BoxFace::XMin.index()] = BoundaryTerm::Dirichlet { potential: 600.0 };
        heat_faces[BoxFace::XMax.index()] = BoundaryTerm::radiation(0.85, 300.0);
        let heat_op = ScalarDiffusionOperator::heat(
            StorageLaw::Steady,
            FluxLaw::IsotropicConstant(15.0),
            VolumetricSource::Zero,
            heat_faces,
        )
        .unwrap();
        let heat_sol = solve_steady(&grid, &heat_op, &cfg, &cx).unwrap();
        assert!(heat_sol.balance.relative_residual < 1e-11);
        assert!(heat_sol.balance.face_outward[BoxFace::XMax.index()] > 0.0);
        assert!(
            (heat_sol.balance.face_outward[BoxFace::XMin.index()]
                + heat_sol.balance.face_outward[BoxFace::XMax.index()])
            .abs()
                < 1e-10
        );

        // 2. Moisture: transient uptake with Robin surface emission
        let mut moist_faces = [BoundaryTerm::zero_flux(); 6];
        moist_faces[BoxFace::XMin.index()] = BoundaryTerm::Robin {
            coefficient: 500.0 * 1e-6,
            reference_potential: 0.20,
        };
        moist_faces[BoxFace::XMax.index()] = BoundaryTerm::Dirichlet { potential: 0.20 };
        let moist_op = ScalarDiffusionOperator::moisture(
            StorageLaw::Linear {
                capacity_per_m3: 500.0,
                reference_potential: 0.0,
            },
            FluxLaw::IsotropicConstant(500.0 * 2e-9),
            VolumetricSource::Zero,
            moist_faces,
        )
        .unwrap();
        let u0 = vec![0.08; grid.cell_count()];
        let moist_sol = advance_backward_euler(&grid, &moist_op, &u0, 3600.0, &cfg, &cx).unwrap();
        assert!(moist_sol.balance.relative_residual < 1e-12);
        assert!(moist_sol.balance.stored_change > 0.0);
        assert!(moist_sol.balance.boundary_outward_total < 0.0);

        // 3. Species: steady diffusion with uniform source + Dirichlet/Contact
        let mut spec_faces = [BoundaryTerm::zero_flux(); 6];
        spec_faces[BoxFace::XMin.index()] = BoundaryTerm::Dirichlet { potential: 1.0 };
        spec_faces[BoxFace::XMax.index()] = BoundaryTerm::Contact {
            conductance: 2e-4,
            partner_potential: 0.2,
        };
        let spec_op = ScalarDiffusionOperator::species(
            StorageLaw::Steady,
            FluxLaw::IsotropicConstant(1e-5),
            VolumetricSource::Uniform(1e-4),
            spec_faces,
        )
        .unwrap();
        let spec_sol = solve_steady(&grid, &spec_op, &cfg, &cx).unwrap();
        assert!(spec_sol.balance.relative_residual < 1e-12);

        // 4. Charge: Ohmic conduction with inward current flux and grounded XMax
        let mut chg_faces = [BoundaryTerm::zero_flux(); 6];
        chg_faces[BoxFace::XMin.index()] = BoundaryTerm::inward_flux(1000.0); // 1000 A/m^2 IN -> -1000 outward
        chg_faces[BoxFace::XMax.index()] = BoundaryTerm::Dirichlet { potential: 0.0 };
        let chg_op = ScalarDiffusionOperator::charge(
            StorageLaw::Steady,
            FluxLaw::IsotropicConstant(200.0),
            VolumetricSource::Zero,
            chg_faces,
        )
        .unwrap();
        let chg_sol = solve_steady(&grid, &chg_op, &cfg, &cx).unwrap();
        // Exact analytical solution: V(x) = (J / sigma) * (L - x) = 5 * (0.2 - x)
        for c in 0..grid.cell_count() {
            let x = grid.center(c)[0];
            let exact = 5.0 * (0.2 - x);
            assert!((chg_sol.potential[c] - exact).abs() < 1e-12);
        }
        assert!(chg_sol.balance.relative_residual < 1e-12);
        });
    }

    #[test]
    fn finite_cell_mms_achieves_second_order_spatial_and_temporal_convergence() {
        with_cx(|cx| {
        let cfg = DiffusionSolveConfig::default();

        // Spatial MMS: u(x, y) = 1.0 + sin(pi x) * cos(pi y / 2) on [0, 1] x [0, 1] x [0, 1]
        // with k = 2.5, so -div(k grad u) = k * (pi^2 + pi^2 / 4) * sin(pi x) cos(pi y / 2).
        // BCs: XMin: u=1 (Dirichlet), XMax: u=1 (Dirichlet),
        //      YMin: du/dy=0 (zero flux), YMax: u=1 (Dirichlet),
        //      ZMin/ZMax: zero flux.
        let pi = core::f64::consts::PI;
        let k = 2.5;
        let mut errors = Vec::new();
        for n in [4usize, 8, 16] {
            let grid = CartesianGrid::uniform([n, n, 1], [1.0, 1.0, 1.0]).unwrap();
            let mut q = Vec::with_capacity(grid.cell_count());
            for c in 0..grid.cell_count() {
                let p = grid.center(c);
                let s = fs_math::det::sin(pi * p[0]) * fs_math::det::cos(0.5 * pi * p[1]);
                q.push(k * 1.25 * pi * pi * s);
            }
            let mut faces = [BoundaryTerm::zero_flux(); 6];
            faces[BoxFace::XMin.index()] = BoundaryTerm::Dirichlet { potential: 1.0 };
            faces[BoxFace::XMax.index()] = BoundaryTerm::Dirichlet { potential: 1.0 };
            faces[BoxFace::YMax.index()] = BoundaryTerm::Dirichlet { potential: 1.0 };
            let op = ScalarDiffusionOperator::heat(
                StorageLaw::Steady,
                FluxLaw::IsotropicConstant(k),
                VolumetricSource::CellValues(q),
                faces,
            )
            .unwrap();
            let sol = solve_steady(&grid, &op, &cfg, &cx).unwrap();
            assert!(sol.balance.relative_residual < 1e-11);
            let mut l2 = 0.0;
            for c in 0..grid.cell_count() {
                let p = grid.center(c);
                let exact = 1.0 + fs_math::det::sin(pi * p[0]) * fs_math::det::cos(0.5 * pi * p[1]);
                let e = sol.potential[c] - exact;
                l2 += grid.volume(c) * e * e;
            }
            errors.push(fs_math::det::sqrt(l2));
        }
        let order1 = fs_math::det::ln(errors[0] / errors[1]) / fs_math::det::ln(2.0);
        let order2 = fs_math::det::ln(errors[1] / errors[2]) / fs_math::det::ln(2.0);
        assert!(order1 > 1.9, "expected O(h^2), got order1={order1:.3}");
        assert!(order2 > 1.95, "expected O(h^2), got order2={order2:.3}");

        // Temporal convergence: 1-cell lumped decay C du/dt + h A (u - u_ref) = 0
        // Exact u(t) = u_ref + (u0 - u_ref) * exp(-lambda t).
        // With 1 cell and Robin h on XMax (half-cell k >> h L/2 -> effective g = A / (L/(2k) + 1/h)).
        let grid1 = CartesianGrid::slab_1d(1, 0.1, 1.0).unwrap();
        let cap = 100.0; // C_v = 100 -> C = 10
        let k_fast = 1e6;
        let h_surf = 5.0;
        let g_eff = 1.0 / (0.05 / k_fast + 1.0 / h_surf);
        let lambda = g_eff / (cap * 0.1);
        let mut faces1 = [BoundaryTerm::zero_flux(); 6];
        faces1[BoxFace::XMax.index()] = BoundaryTerm::Robin {
            coefficient: h_surf,
            reference_potential: 300.0,
        };
        let op1 = ScalarDiffusionOperator::heat(
            StorageLaw::Linear {
                capacity_per_m3: cap,
                reference_potential: 300.0,
            },
            FluxLaw::IsotropicConstant(k_fast),
            VolumetricSource::Zero,
            faces1,
        )
        .unwrap();
        let t_end = 1.0;
        let exact_end = 300.0 + 100.0 * fs_math::det::exp(-lambda * t_end);
        let mut be_errs = Vec::new();
        let mut sd_errs = Vec::new();
        for steps in [4usize, 8, 16] {
            let dt = t_end / steps as f64;
            let mut u_be = vec![400.0];
            let mut u_sd = vec![400.0];
            for _ in 0..steps {
                let s_be = advance_backward_euler(&grid1, &op1, &u_be, dt, &cfg, &cx).unwrap();
                assert!(s_be.balance.relative_residual < 1e-12);
                u_be = s_be.potential;
                let s_sd = advance_sdirk2(&grid1, &op1, &u_sd, dt, &cfg, &cx).unwrap();
                assert!(s_sd.balance.relative_residual < 1e-12);
                u_sd = s_sd.potential;
            }
            be_errs.push((u_be[0] - exact_end).abs());
            sd_errs.push((u_sd[0] - exact_end).abs());
        }
        let be_order = fs_math::det::ln(be_errs[1] / be_errs[2]) / fs_math::det::ln(2.0);
        let sd_order = fs_math::det::ln(sd_errs[1] / sd_errs[2]) / fs_math::det::ln(2.0);
        assert!(be_order > 0.95, "BE order {be_order:.3}");
        assert!(sd_order > 1.95, "SDIRK2 order {sd_order:.3}");
        });
    }

    #[test]
    fn finite_cell_hybrid_rotated_tensor_matches_exact_affine_solution() {
        with_cx(|cx| {
        let cfg = DiffusionSolveConfig::default();
        // Full SPD rotated conductivity tensor with strong off-diagonals.
        let k = [[5.0, 1.5, -0.7], [1.5, 4.0, 0.8], [-0.7, 0.8, 3.5]];
        // Exact linear field u(x, y, z) = 10 + 2x - 3y + 4z => grad u = (2, -3, 4),
        // J = -K grad u = -(5*2 - 1.5*3 - 0.7*4, 1.5*2 - 4*3 + 0.8*4, -0.7*2 - 0.8*3 + 3.5*4)
        //               = -(2.7, -5.8, 10.2) = (-2.7, 5.8, -10.2)
        // div J = 0 everywhere!
        // Prescribe Dirichlet on XMin (x=0 -> varies in y,z! Wait: box faces carry uniform BCs,
        // so test uniform affine u(x, y, z) = 20 + 4x with Robin/Flux on Y and Z!):
        // Wait: for u(x, y, z) = 20 + 4x, grad u = (4, 0, 0),
        // J = (-K_00 * 4, -K_10 * 4, -K_20 * 4) = (-20, -6, 2.8).
        // Outward fluxes:
        //   XMin (n = (-1,0,0)): J.n = +20   (or Dirichlet u = 20)
        //   XMax (n = (+1,0,0)): J.n = -20   (or Dirichlet u = 24)
        //   YMin (n = (0,-1,0)): J.n = +6.0
        //   YMax (n = (0,+1,0)): J.n = -6.0
        //   ZMin (n = (0,0,-1)): J.n = -2.8
        //   ZMax (n = (0,0,+1)): J.n = +2.8
        let grid = CartesianGrid::uniform([4, 3, 3], [1.0, 1.0, 1.0]).unwrap();
        let faces = [
            BoundaryTerm::Dirichlet { potential: 20.0 },
            BoundaryTerm::Dirichlet { potential: 24.0 },
            BoundaryTerm::Flux { outward_flux: 6.0 },
            BoundaryTerm::Flux { outward_flux: -6.0 },
            BoundaryTerm::Flux { outward_flux: -2.8 },
            BoundaryTerm::Flux { outward_flux: 2.8 },
        ];
        let op = ScalarDiffusionOperator::heat(
            StorageLaw::Steady,
            FluxLaw::TensorConstant(k),
            VolumetricSource::Zero,
            faces,
        )
        .unwrap();
        let sol = solve_steady(&grid, &op, &cfg, &cx).unwrap();
        assert!(sol.balance.relative_residual < 1e-12);
        for c in 0..grid.cell_count() {
            let x = grid.center(c)[0];
            let exact = 20.0 + 4.0 * x;
            assert!(
                (sol.potential[c] - exact).abs() < 1e-11,
                "cell {c} at x={x}: got {}, exact {exact}",
                sol.potential[c]
            );
        }
        assert!((sol.balance.face_outward[BoxFace::XMin.index()] - 20.0).abs() < 1e-11);
        assert!((sol.balance.face_outward[BoxFace::XMax.index()] + 20.0).abs() < 1e-11);
        });
    }

    #[test]
    fn finite_cell_face_contact_and_tabulated_storage_and_radiation_equilibrium() {
        with_cx(|cx| {
        let cfg = DiffusionSolveConfig::default();

        // 1. Series thermal contact resistance between cells 1 and 2 of a 4-cell slab:
        //    Total area resistance R_tot = L / k + R_contact.
        let grid = CartesianGrid::slab_1d(4, 0.4, 0.5).unwrap();
        let k = 10.0;
        let r_contact = 0.06;
        let mut faces = [BoundaryTerm::zero_flux(); 6];
        faces[BoxFace::XMin.index()] = BoundaryTerm::Dirichlet { potential: 400.0 };
        faces[BoxFace::XMax.index()] = BoundaryTerm::Dirichlet { potential: 300.0 };
        let op = ScalarDiffusionOperator::heat(
            StorageLaw::Steady,
            FluxLaw::IsotropicConstant(k),
            VolumetricSource::Zero,
            faces,
        )
        .unwrap()
        .with_face_contacts(vec![FaceContact {
            cell_a: 1,
            cell_b: 2,
            area_resistance: r_contact,
        }])
        .unwrap();
        let sol = solve_steady(&grid, &op, &cfg, &cx).unwrap();
        let expected_flux = 0.5 * (400.0 - 300.0) / (0.4 / k + r_contact);
        assert!(
            (sol.balance.face_outward[BoxFace::XMax.index()] - expected_flux).abs() < 1e-11
        );
        assert!(sol.balance.relative_residual < 1e-12);

        // 2. Nonlinear tabulated storage S(u) with exact mass/energy conservation.
        let mut tfaces = [BoundaryTerm::zero_flux(); 6];
        tfaces[BoxFace::XMin.index()] = BoundaryTerm::Dirichlet { potential: 350.0 };
        tfaces[BoxFace::XMax.index()] = BoundaryTerm::radiation(0.9, 300.0);
        let top = ScalarDiffusionOperator::heat(
            StorageLaw::Tabulated {
                knots: vec![(250.0, 0.0), (320.0, 1.4e5), (420.0, 3.8e5)],
            },
            FluxLaw::IsotropicTabulated {
                knots: vec![(250.0, 12.0), (420.0, 20.0)],
                averaging: FaceConductivityRule::Harmonic,
            },
            VolumetricSource::Zero,
            tfaces,
        )
        .unwrap();
        let u0 = vec![300.0; 4];
        let tsol = advance_backward_euler(&grid, &top, &u0, 10.0, &cfg, &cx).unwrap();
        assert!(tsol.balance.relative_residual < 1e-11);

        // 3. Zero-flux radiative equilibrium converges cleanly without stall.
        let mut eq_faces = [BoundaryTerm::zero_flux(); 6];
        eq_faces[BoxFace::XMin.index()] = BoundaryTerm::Dirichlet { potential: 300.0 };
        eq_faces[BoxFace::XMax.index()] = BoundaryTerm::radiation(0.8, 300.0);
        let eq_op = ScalarDiffusionOperator::heat(
            StorageLaw::Steady,
            FluxLaw::IsotropicConstant(15.0),
            VolumetricSource::Zero,
            eq_faces,
        )
        .unwrap();
        let eq_sol = solve_steady(&grid, &eq_op, &cfg, &cx).unwrap();
        for &t in &eq_sol.potential {
            assert!((t - 300.0).abs() < 1e-12);
        }
        });
    }
}
