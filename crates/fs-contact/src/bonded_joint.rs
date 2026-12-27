//! Source-bound adhesive bonded-joint shear-lag (`VolkersenSingleLapJoint`) and
//! viscoelastic DMA harmonic dissipation (`DmaHarmonicCycle`) consumers
//! (`frankensim-7sga6.5.3` / A03).
//!
//! # Physics & Data-Authority Contract
//!
//! - **Exact Volkersen single-lap shear-lag:** solves
//!   `tau''(x) - lambda^2 tau(x) = 0` over `x in [-L/2, +L/2]` with
//!   `lambda = sqrt((G_a / t_a) * (1 / (E_1 t_1) + 1 / (E_2 t_2)))` using
//!   overflow-free shifted exponentials (`exp(-2*omega)`) and cancellation-free
//!   small-`omega` series, guaranteeing exact axial force equilibrium
//!   `integral_{-L/2}^{+L/2} tau(x) dx = P / b` and exact Clapeyron elastic
//!   strain-energy conservation `0.5 * P * delta = U_1 + U_2 + U_adh`.
//! - **No inferred shear modulus without Poisson ratio:** constructing an
//!   adhesive layer from tensile modulus `E_a` alone without a measured
//!   Poisson ratio `nu_a` is refused; callers must supply either a directly
//!   measured shear modulus `G_a` (e.g. `henkel-loctite-ea9394-cured-2015`
//!   dry/wet `shear-modulus`) or an explicitly sourced `(E_a, nu_a)` pair.
//! - **Bulk adhesive properties never establish joint strength:** evaluating a
//!   lap-shear strength margin requires an explicit [`LapShearJointLimit`]
//!   carrying the measured substrate/surface-preparation and cure-schedule tags
//!   (or an ordered [`fs_matdb::InterfaceSystemCard`] via
//!   [`crate::elastomer_contact::OrderedViscoShearInterface`]). Calling
//!   [`VolkersenSingleLapJoint::refuse_bulk_strength_as_joint_limit`] or passing
//!   a mismatched substrate/cure/temperature fails closed.
//! - **Frequency- & temperature-dependent DMA harmonic damping:** resolves
//!   `(E'(f, T), E''(f, T), tan delta(f, T))` from a compiled DMA card (e.g.
//!   `silicone-rubber-strip-dma-liu2023`), checks cross-claim `E''/E'` vs
//!   `tan delta` consistency, and evaluates complex dynamic modulus `|E*|`,
//!   cyclic hysteretic energy dissipation `Delta W = pi * E'' * eps_0^2`, and
//!   volumetric self-heating power `f * Delta W`.
//! - **Deterministic & safe:** `#![forbid(unsafe_code)]`, `fs_math::det`, zero
//!   `HashMap`, zero `.unwrap()`.

#![forbid(unsafe_code)]

use core::f64::consts::PI;
use core::fmt;

use fs_blake3::ContentHash;
use fs_matdb::{MaterialCard, NormalizedPack, PropertyKey, QueryPoint, SelectionPolicy};
use fs_material::state_point::{
    MaterialPropertySelection, ScalarAdmissibility, ScalarPropertyRequirement,
    resolve_material_state_point,
};
use fs_math::det;
use fs_qty::semantic::{FrequencyConvention, QuantityKind, SemanticType, ValueForm};
use fs_qty::{Dimensionless, Dims, Pressure, QuantitySpec};

/// Exact SI dimensions for elastic/shear modulus and stress `[Pa = m^-1 kg s^-2]`.
pub const MODULUS_DIMS: Dims = Dims([-1, 1, -2, 0, 0, 0]);

/// Typed refusal surface for bonded adhesive joints and DMA harmonic dissipation.
#[derive(Debug, Clone, PartialEq)]
pub enum BondedJointError {
    /// Non-finite, non-positive, or out-of-range geometry, material, or load input.
    InvalidInput(&'static str),
    /// Compiled `fs-matdb` pack refused a property query (wrong mix ratio, cure
    /// schedule, moisture state, temperature, substrate, or missing claim).
    MatDbRefused {
        /// Source pack identifier.
        pack_id: String,
        /// Requested property name.
        property: String,
        /// Underlying refusal message from `fs-matdb`.
        reason: String,
    },
    /// Evaluated `fs-matdb` property did not match required SI dimensions.
    DimensionsMismatch {
        /// Property name.
        property: String,
        /// Expected SI dimensions.
        expected: Dims,
        /// Observed SI dimensions.
        observed: Dims,
    },
    /// Attempted to construct a shear-lag bondline from tensile modulus `E_a`
    /// without a measured Poisson ratio `nu_a` or measured shear modulus `G_a`.
    MissingShearOrPoissonModulus {
        /// Source pack identifier.
        pack_id: String,
    },
    /// Attempted to treat a bulk adhesive tensile/flexural/compressive strength
    /// as a bonded-joint lap-shear or interfacial debond strength without
    /// substrate/preparation interface data.
    BulkPropertyNotJointStrength {
        /// Source pack identifier.
        pack_id: String,
        /// Bulk property name that was rejected.
        bulk_property: String,
    },
    /// Provided lap-shear joint limit does not match the joint's declared
    /// substrate/surface preparation or cure schedule.
    SubstrateOrCureMismatch {
        /// Mismatched field (`"substrate_preparation"` or `"cure_schedule"`).
        field: &'static str,
        /// Expected joint tag.
        expected: String,
        /// Observed limit tag.
        observed: String,
    },
    /// Independent DMA `tan delta` claim disagreed with `E'' / E'` beyond tolerance.
    DmaInconsistentLossTangent {
        /// Reported `tan delta`.
        reported_tan_delta: f64,
        /// Ratio `E'' / E'`.
        ratio_loss_over_storage: f64,
    },
}

impl fmt::Display for BondedJointError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "bonded joint error: {self:?}")
    }
}

impl std::error::Error for BondedJointError {}

/// One elastic adherend strip in a single-lap bonded joint.
#[derive(Debug, Clone, PartialEq)]
pub struct AdherendStrip {
    /// Human-readable material/alloy label (e.g. `"2024-T3 bare PAA"`).
    pub label: String,
    /// Young's modulus `E` `[Pa]` (`> 0`).
    pub young_modulus_pa: f64,
    /// Strip thickness `t` `[m]` (`> 0`).
    pub thickness_m: f64,
}

impl AdherendStrip {
    /// Validate finiteness and strict positivity.
    pub fn validate(&self) -> Result<(), BondedJointError> {
        if self.label.trim().is_empty() {
            return Err(BondedJointError::InvalidInput(
                "adherend label must be non-empty",
            ));
        }
        if !self.young_modulus_pa.is_finite() || self.young_modulus_pa <= 0.0 {
            return Err(BondedJointError::InvalidInput(
                "adherend young_modulus_pa must be finite and positive",
            ));
        }
        if !self.thickness_m.is_finite() || self.thickness_m <= 0.0 {
            return Err(BondedJointError::InvalidInput(
                "adherend thickness_m must be finite and positive",
            ));
        }
        Ok(())
    }

    /// Axial compliance per unit width `1 / (E * t)` `[m / N]`.
    #[must_use]
    pub fn axial_compliance_m_per_n(&self) -> f64 {
        1.0 / (self.young_modulus_pa * self.thickness_m)
    }
}

/// Adhesive bondline elastic shear layer with explicit provenance.
#[derive(Debug, Clone, PartialEq)]
pub struct AdhesiveBondline {
    /// Human-readable adhesive grade and moisture/cure state label.
    pub label: String,
    /// Source pack identifier.
    pub source_pack_id: String,
    /// Adhesive shear modulus `G_a` `[Pa]` (`> 0`).
    pub shear_modulus_pa: f64,
    /// Uniform bondline thickness `t_a` `[m]` (`> 0`).
    pub thickness_m: f64,
    /// Usage receipt hashes from `fs-matdb`.
    pub receipt_hashes: Vec<ContentHash>,
}

impl AdhesiveBondline {
    /// Resolve a bondline directly from a pack's measured shear modulus claim
    /// (for example `henkel-loctite-ea9394-cured-2015` dry or wet `shear-modulus`).
    pub fn from_pack_shear_modulus(
        label: impl Into<String>,
        pack: &NormalizedPack,
        shear_modulus_key: &PropertyKey,
        query: &QueryPoint,
        selection: SelectionPolicy,
        thickness_m: f64,
    ) -> Result<Self, BondedJointError> {
        if !thickness_m.is_finite() || thickness_m <= 0.0 {
            return Err(BondedJointError::InvalidInput(
                "bondline thickness_m must be finite and positive",
            ));
        }
        let ans = pack
            .claims()
            .query_typed(shear_modulus_key, query, selection)
            .map_err(|err| BondedJointError::MatDbRefused {
                pack_id: pack.pack_id().to_string(),
                property: shear_modulus_key.name().to_string(),
                reason: format!("{err}"),
            })?;
        pack.claims()
            .verify_receipt(&ans.receipt)
            .map_err(|err| BondedJointError::MatDbRefused {
                pack_id: pack.pack_id().to_string(),
                property: shear_modulus_key.name().to_string(),
                reason: format!("receipt verification failed: {err}"),
            })?;
        let sample = &ans.evidence.value;
        if sample.dims != MODULUS_DIMS {
            return Err(BondedJointError::DimensionsMismatch {
                property: shear_modulus_key.name().to_string(),
                expected: MODULUS_DIMS,
                observed: sample.dims,
            });
        }
        if !sample.value.is_finite() || sample.value <= 0.0 {
            return Err(BondedJointError::InvalidInput(
                "evaluated adhesive shear modulus must be finite and positive",
            ));
        }
        Ok(Self {
            label: label.into(),
            source_pack_id: pack.pack_id().to_string(),
            shear_modulus_pa: sample.value,
            thickness_m,
            receipt_hashes: vec![ans.receipt.content_hash()],
        })
    }

    /// Construct a bondline from an isotropic adhesive's measured `(E_a, nu_a)`.
    /// Refuses `nu_a == None` rather than silently assuming a default Poisson ratio.
    pub fn from_isotropic_e_and_nu(
        label: impl Into<String>,
        source_pack_id: impl Into<String>,
        young_modulus_pa: f64,
        poisson_ratio: Option<f64>,
        thickness_m: f64,
        receipt_hashes: Vec<ContentHash>,
    ) -> Result<Self, BondedJointError> {
        let pack_id = source_pack_id.into();
        let Some(nu) = poisson_ratio else {
            return Err(BondedJointError::MissingShearOrPoissonModulus { pack_id });
        };
        if !young_modulus_pa.is_finite() || young_modulus_pa <= 0.0 {
            return Err(BondedJointError::InvalidInput(
                "young_modulus_pa must be finite and positive",
            ));
        }
        if !nu.is_finite() || nu <= -1.0 || nu >= 0.5 {
            return Err(BondedJointError::InvalidInput(
                "isotropic adhesive poisson_ratio must lie in (-1, 0.5)",
            ));
        }
        if !thickness_m.is_finite() || thickness_m <= 0.0 {
            return Err(BondedJointError::InvalidInput(
                "bondline thickness_m must be finite and positive",
            ));
        }
        let g = young_modulus_pa / (2.0 * (1.0 + nu));
        Ok(Self {
            label: label.into(),
            source_pack_id: pack_id,
            shear_modulus_pa: g,
            thickness_m,
            receipt_hashes,
        })
    }

    /// Validate finiteness and strict positivity.
    pub fn validate(&self) -> Result<(), BondedJointError> {
        if self.label.trim().is_empty() {
            return Err(BondedJointError::InvalidInput(
                "bondline label must be non-empty",
            ));
        }
        if !self.shear_modulus_pa.is_finite() || self.shear_modulus_pa <= 0.0 {
            return Err(BondedJointError::InvalidInput(
                "shear_modulus_pa must be finite and positive",
            ));
        }
        if !self.thickness_m.is_finite() || self.thickness_m <= 0.0 {
            return Err(BondedJointError::InvalidInput(
                "thickness_m must be finite and positive",
            ));
        }
        Ok(())
    }
}

/// Qualified lap-shear joint strength observation bound to explicit substrate,
/// surface preparation, cure history, and test temperature provenance.
#[derive(Debug, Clone, PartialEq)]
pub struct LapShearJointLimit {
    /// Source pack identifier.
    pub source_pack_id: String,
    /// Explicit substrate alloy and surface preparation tag (e.g. `"2024-T3 bare PAA"`).
    pub substrate_preparation: String,
    /// Explicit cure schedule tag (e.g. `"5d @ 298.15 K"`).
    pub cure_schedule: String,
    /// Test temperature `[K]`.
    pub temperature_k: f64,
    /// Reported apparent lap-shear strength `tau_lap` `[Pa]` (`> 0`).
    pub lap_shear_strength_pa: f64,
    /// Verified usage receipt hash.
    pub receipt_hash: ContentHash,
}

impl LapShearJointLimit {
    /// Resolve a qualified lap-shear strength claim from a compiled pack.
    #[allow(clippy::too_many_arguments)]
    pub fn from_pack(
        pack: &NormalizedPack,
        key: &PropertyKey,
        query: &QueryPoint,
        selection: SelectionPolicy,
        substrate_preparation: impl Into<String>,
        cure_schedule: impl Into<String>,
        temperature_k: f64,
    ) -> Result<Self, BondedJointError> {
        let substrate_preparation = substrate_preparation.into();
        let cure_schedule = cure_schedule.into();
        if substrate_preparation.trim().is_empty() || cure_schedule.trim().is_empty() {
            return Err(BondedJointError::InvalidInput(
                "substrate_preparation and cure_schedule must be non-empty",
            ));
        }
        if !temperature_k.is_finite() || temperature_k <= 0.0 {
            return Err(BondedJointError::InvalidInput(
                "temperature_k must be finite and positive",
            ));
        }
        let ans = pack
            .claims()
            .query_typed(key, query, selection)
            .map_err(|err| BondedJointError::MatDbRefused {
                pack_id: pack.pack_id().to_string(),
                property: key.name().to_string(),
                reason: format!("{err}"),
            })?;
        pack.claims()
            .verify_receipt(&ans.receipt)
            .map_err(|err| BondedJointError::MatDbRefused {
                pack_id: pack.pack_id().to_string(),
                property: key.name().to_string(),
                reason: format!("receipt verification failed: {err}"),
            })?;
        let sample = &ans.evidence.value;
        if sample.dims != MODULUS_DIMS {
            return Err(BondedJointError::DimensionsMismatch {
                property: key.name().to_string(),
                expected: MODULUS_DIMS,
                observed: sample.dims,
            });
        }
        if !sample.value.is_finite() || sample.value <= 0.0 {
            return Err(BondedJointError::InvalidInput(
                "lap_shear_strength_pa must be finite and positive",
            ));
        }
        Ok(Self {
            source_pack_id: pack.pack_id().to_string(),
            substrate_preparation,
            cure_schedule,
            temperature_k,
            lap_shear_strength_pa: sample.value,
            receipt_hash: ans.receipt.content_hash(),
        })
    }
}

/// Complete Volkersen elastic single-lap shear-lag solution and energy audit.
#[derive(Debug, Clone, PartialEq)]
pub struct VolkersenSolution {
    /// Applied tensile force `P` `[N]`.
    pub axial_load_n: f64,
    /// Characteristic shear-lag decay constant `lambda` `[m^-1]`.
    pub lambda_per_m: f64,
    /// Dimensionless half-overlap stiffness parameter `omega = lambda * L / 2`.
    pub omega: f64,
    /// Average bondline shear stress `tau_avg = P / (b * L)` `[Pa]`.
    pub tau_avg_pa: f64,
    /// Adhesive shear stress at `x = -L/2` (loaded end of adherend 1) `[Pa]`.
    pub tau_left_end_pa: f64,
    /// Adhesive shear stress at `x = +L/2` (loaded end of adherend 2) `[Pa]`.
    pub tau_right_end_pa: f64,
    /// Adhesive shear stress at overlap center `x = 0` `[Pa]`.
    pub tau_mid_pa: f64,
    /// Peak adhesive shear stress `max(tau_left, tau_right)` `[Pa]`.
    pub tau_max_pa: f64,
    /// Shear-lag stress concentration factor `K_t = tau_max / tau_avg` (`>= 1`).
    pub shear_concentration_factor: f64,
    /// Joint relative axial elongation `delta = u_2(+L/2) - u_1(-L/2)` `[m]`.
    pub relative_elongation_m: f64,
    /// External work `0.5 * P * delta` `[J]`.
    pub external_work_j: f64,
    /// Adherend 1 elastic strain energy `[J]`.
    pub adherend1_energy_j: f64,
    /// Adherend 2 elastic strain energy `[J]`.
    pub adherend2_energy_j: f64,
    /// Adhesive shear strain energy `[J]`.
    pub adhesive_energy_j: f64,
    /// Relative Clapeyron strain-energy conservation error `|W - U_tot| / W`.
    pub relative_energy_error: f64,
    /// Relative quadrature shear-equilibrium error `|int tau dx - P/b| / (P/b)`.
    pub relative_equilibrium_error: f64,
}

/// Exact analytical Volkersen single-lap bonded joint model.
#[derive(Debug, Clone, PartialEq)]
pub struct VolkersenSingleLapJoint {
    /// Upper adherend entering at `x = -L/2` (`N_1(-L/2) = P/b`, `N_1(+L/2) = 0`).
    pub adherend1: AdherendStrip,
    /// Lower adherend exiting at `x = +L/2` (`N_2(-L/2) = 0`, `N_2(+L/2) = P/b`).
    pub adherend2: AdherendStrip,
    /// Adhesive bondline shear layer.
    pub bondline: AdhesiveBondline,
    /// Overlap length `L` `[m]` (`> 0`).
    pub overlap_length_m: f64,
    /// Joint width `b` `[m]` (`> 0`).
    pub width_m: f64,
    /// Explicit substrate/surface-preparation provenance tag for joint checks.
    pub substrate_preparation: String,
    /// Explicit cure schedule tag for joint checks.
    pub cure_schedule: String,
}

/// 8-point Gauss-Legendre quadrature nodes and weights on `[-1, +1]`.
const GL8_NODES: [f64; 8] = [
    -0.960_289_856_497_536_3,
    -0.796_666_477_413_626_7,
    -0.525_532_409_916_329,
    -0.183_434_642_495_649_8,
    0.183_434_642_495_649_8,
    0.525_532_409_916_329,
    0.796_666_477_413_626_7,
    0.960_289_856_497_536_3,
];
const GL8_WEIGHTS: [f64; 8] = [
    0.101_228_536_290_376_26,
    0.222_381_034_453_374_47,
    0.313_706_645_877_887_3,
    0.362_683_783_378_362,
    0.362_683_783_378_362,
    0.313_706_645_877_887_3,
    0.222_381_034_453_374_47,
    0.101_228_536_290_376_26,
];

impl VolkersenSingleLapJoint {
    /// Construct and validate a Volkersen single-lap joint.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        adherend1: AdherendStrip,
        adherend2: AdherendStrip,
        bondline: AdhesiveBondline,
        overlap_length_m: f64,
        width_m: f64,
        substrate_preparation: impl Into<String>,
        cure_schedule: impl Into<String>,
    ) -> Result<Self, BondedJointError> {
        adherend1.validate()?;
        adherend2.validate()?;
        bondline.validate()?;
        if !overlap_length_m.is_finite() || overlap_length_m <= 0.0 {
            return Err(BondedJointError::InvalidInput(
                "overlap_length_m must be finite and positive",
            ));
        }
        if !width_m.is_finite() || width_m <= 0.0 {
            return Err(BondedJointError::InvalidInput(
                "width_m must be finite and positive",
            ));
        }
        let substrate_preparation = substrate_preparation.into();
        let cure_schedule = cure_schedule.into();
        if substrate_preparation.trim().is_empty() || cure_schedule.trim().is_empty() {
            return Err(BondedJointError::InvalidInput(
                "substrate_preparation and cure_schedule must be non-empty",
            ));
        }
        Ok(Self {
            adherend1,
            adherend2,
            bondline,
            overlap_length_m,
            width_m,
            substrate_preparation,
            cure_schedule,
        })
    }

    /// Shear-lag decay parameter `lambda = sqrt((G_a/t_a)*(1/(E1 t1) + 1/(E2 t2)))`.
    #[must_use]
    pub fn lambda_per_m(&self) -> f64 {
        let k_s = self.bondline.shear_modulus_pa / self.bondline.thickness_m;
        let psi =
            self.adherend1.axial_compliance_m_per_n() + self.adherend2.axial_compliance_m_per_n();
        det::sqrt(k_s * psi)
    }

    /// Overflow-free evaluation of `(tau(x), N_1(x), N_2(x))` at coordinate
    /// `x_m in [-L/2, +L/2]` under axial force `axial_load_n` `[N]`.
    pub fn evaluate_at(&self, axial_load_n: f64, x_m: f64) -> Result<(f64, f64, f64), BondedJointError> {
        if !axial_load_n.is_finite() || axial_load_n <= 0.0 {
            return Err(BondedJointError::InvalidInput(
                "axial_load_n must be finite and positive",
            ));
        }
        let half_l = 0.5 * self.overlap_length_m;
        if !x_m.is_finite() || x_m < -half_l - 1.0e-12 * half_l || x_m > half_l + 1.0e-12 * half_l
        {
            return Err(BondedJointError::InvalidInput(
                "x_m must lie within [-L/2, +L/2]",
            ));
        }
        let x = x_m.clamp(-half_l, half_l);
        let n_per_m = axial_load_n / self.width_m;
        let c1 = self.adherend1.axial_compliance_m_per_n();
        let c2 = self.adherend2.axial_compliance_m_per_n();
        let beta = (c2 - c1) / (c1 + c2); // in (-1, +1), 0 for symmetric adherends
        let lambda = self.lambda_per_m();
        let omega = lambda * half_l;
        let u = lambda * x; // in [-omega, +omega]

        // Compute normalized profiles:
        //   tau(x) = tau_avg * [ (omega * cosh(u) / sinh(omega)) + beta * (omega * sinh(u) / cosh(omega)) ]
        //   N_2(x) = N * [ 0.5 + 0.5 * (sinh(u) / sinh(omega)) + 0.5 * beta * ((cosh(u) - cosh(omega)) / cosh(omega)) ]
        //   N_1(x) = N - N_2(x)
        let tau_avg = n_per_m / self.overlap_length_m;
        let (sym_tau, asym_tau, sym_n2, asym_n2) = if omega < 1.0e-4 {
            let s = x / half_l; // in [-1, +1]
            let w2 = omega * omega;
            let s2 = s * s;
            let sym_t = 1.0 + w2 * (0.5 * s2 - 1.0 / 6.0);
            let asym_t = w2 * s * (1.0 + w2 * (s2 / 6.0 - 0.5));
            let sym_n = s * (1.0 + w2 * (s2 - 1.0) / 6.0);
            let asym_n = 0.5 * w2 * (s2 - 1.0);
            (sym_t, asym_t, sym_n, asym_n)
        } else {
            let em2w = det::exp(-2.0 * omega);
            let ep = det::exp(u - omega); // in (0, 1]
            let em = det::exp(-u - omega); // in (0, 1]
            let denom_s = 1.0 - em2w;
            let denom_c = 1.0 + em2w;
            let cosh_over_sinh = (ep + em) / denom_s;
            let sinh_over_cosh = (ep - em) / denom_c;
            let sinh_over_sinh = (ep - em) / denom_s;
            let cosh_minus_cosh_over_cosh = (ep + em - 1.0 - em2w) / denom_c;
            (
                omega * cosh_over_sinh,
                omega * sinh_over_cosh,
                sinh_over_sinh,
                cosh_minus_cosh_over_cosh,
            )
        };

        let tau = tau_avg * (sym_tau + beta * asym_tau);
        let n2 = n_per_m * (0.5 + 0.5 * sym_n2 + 0.5 * beta * asym_n2);
        let n1 = n_per_m - n2;
        Ok((tau, n1, n2))
    }

    /// Solve the exact single-lap shear-lag response under `axial_load_n` `[N]`,
    /// including independent composite Gauss-Legendre equilibrium and Clapeyron
    /// strain-energy audits.
    pub fn solve(&self, axial_load_n: f64) -> Result<VolkersenSolution, BondedJointError> {
        if !axial_load_n.is_finite() || axial_load_n <= 0.0 {
            return Err(BondedJointError::InvalidInput(
                "axial_load_n must be finite and positive",
            ));
        }
        let half_l = 0.5 * self.overlap_length_m;
        let n_per_m = axial_load_n / self.width_m;
        let tau_avg_pa = n_per_m / self.overlap_length_m;
        let lambda_per_m = self.lambda_per_m();
        let omega = lambda_per_m * half_l;

        let (tau_left_end_pa, _, _) = self.evaluate_at(axial_load_n, -half_l)?;
        let (tau_right_end_pa, _, _) = self.evaluate_at(axial_load_n, half_l)?;
        let (tau_mid_pa, _, _) = self.evaluate_at(axial_load_n, 0.0)?;
        let tau_max_pa = tau_left_end_pa.max(tau_right_end_pa);
        let shear_concentration_factor = tau_max_pa / tau_avg_pa;

        // Composite 8-point Gauss-Legendre quadrature (subdivided so each panel spans <= 1/lambda)
        // to audit force equilibrium, adherend & adhesive strain energies, and exact delta.
        let panels = ((omega * 4.0).ceil() as usize).clamp(8, 256);
        let dx_panel = self.overlap_length_m / (panels as f64);
        let c1 = self.adherend1.axial_compliance_m_per_n();
        let c2 = self.adherend2.axial_compliance_m_per_n();
        let inv_ks = self.bondline.thickness_m / self.bondline.shear_modulus_pa;

        let mut int_tau = 0.0;
        let mut int_n1 = 0.0;
        let mut int_n2 = 0.0;
        let mut int_n1_sq = 0.0;
        let mut int_n2_sq = 0.0;
        let mut int_tau_sq = 0.0;
        for p in 0..panels {
            let xa = -half_l + (p as f64) * dx_panel;
            let xm = xa + 0.5 * dx_panel;
            let jac = 0.5 * dx_panel;
            for (&xi, &wi) in GL8_NODES.iter().zip(GL8_WEIGHTS.iter()) {
                let x = xm + jac * xi;
                let w = jac * wi;
                let (tau, n1, n2) = self.evaluate_at(axial_load_n, x)?;
                int_tau += w * tau;
                int_n1 += w * n1;
                int_n2 += w * n2;
                int_n1_sq += w * n1 * n1;
                int_n2_sq += w * n2 * n2;
                int_tau_sq += w * tau * tau;
            }
        }

        // Exact symmetric relative elongation:
        //   delta = u_2(+L/2) - u_1(-L/2)
        //         = 0.5 * [ (t_a/G_a)*(tau(-L/2) + tau(+L/2)) + int (c1*N1 + c2*N2) dx ]
        let relative_elongation_m =
            0.5 * (inv_ks * (tau_left_end_pa + tau_right_end_pa) + c1 * int_n1 + c2 * int_n2);
        let external_work_j = 0.5 * axial_load_n * relative_elongation_m;
        let adherend1_energy_j = 0.5 * self.width_m * c1 * int_n1_sq;
        let adherend2_energy_j = 0.5 * self.width_m * c2 * int_n2_sq;
        let adhesive_energy_j = 0.5 * self.width_m * inv_ks * int_tau_sq;
        let total_strain_energy = adherend1_energy_j + adherend2_energy_j + adhesive_energy_j;
        let relative_energy_error =
            (external_work_j - total_strain_energy).abs() / external_work_j.max(1.0e-30);
        let relative_equilibrium_error = (int_tau - n_per_m).abs() / n_per_m;

        Ok(VolkersenSolution {
            axial_load_n,
            lambda_per_m,
            omega,
            tau_avg_pa,
            tau_left_end_pa,
            tau_right_end_pa,
            tau_mid_pa,
            tau_max_pa,
            shear_concentration_factor,
            relative_elongation_m,
            external_work_j,
            adherend1_energy_j,
            adherend2_energy_j,
            adhesive_energy_j,
            relative_energy_error,
            relative_equilibrium_error,
        })
    }

    /// Compare solved average and peak shear stresses against a qualified
    /// substrate- and cure-matched [`LapShearJointLimit`].
    ///
    /// Returns `(avg_utilization, peak_utilization)` where
    /// `avg_utilization = tau_avg / lap_shear_strength` (directly matching
    /// nominal ASTM D1002 apparent lap-shear strength) and
    /// `peak_utilization = tau_max / lap_shear_strength`.
    ///
    /// Refuses mismatched substrate/surface-preparation or cure-schedule tags.
    pub fn check_lap_shear_utilization(
        &self,
        solution: &VolkersenSolution,
        limit: &LapShearJointLimit,
    ) -> Result<(f64, f64), BondedJointError> {
        if limit.substrate_preparation != self.substrate_preparation {
            return Err(BondedJointError::SubstrateOrCureMismatch {
                field: "substrate_preparation",
                expected: self.substrate_preparation.clone(),
                observed: limit.substrate_preparation.clone(),
            });
        }
        if limit.cure_schedule != self.cure_schedule {
            return Err(BondedJointError::SubstrateOrCureMismatch {
                field: "cure_schedule",
                expected: self.cure_schedule.clone(),
                observed: limit.cure_schedule.clone(),
            });
        }
        Ok((
            solution.tau_avg_pa / limit.lap_shear_strength_pa,
            solution.tau_max_pa / limit.lap_shear_strength_pa,
        ))
    }

    /// Explicitly refuse substituting a bulk adhesive strength (e.g.
    /// `"tensile-strength"` or `"flexural-strength"`) as a bonded-joint
    /// strength limit without substrate-qualified interface/lap-shear evidence.
    pub fn refuse_bulk_strength_as_joint_limit(
        pack_id: impl Into<String>,
        bulk_property: impl Into<String>,
    ) -> Result<(f64, f64), BondedJointError> {
        Err(BondedJointError::BulkPropertyNotJointStrength {
            pack_id: pack_id.into(),
            bulk_property: bulk_property.into(),
        })
    }
}

/// Frequency- and temperature-resolved viscoelastic DMA harmonic state and
/// cyclic hysteretic energy dissipation report.
#[derive(Debug, Clone, PartialEq)]
pub struct DmaHarmonicCycle {
    /// Source pack identifier.
    pub source_pack_id: String,
    /// Temperature `[K]`.
    pub temperature_k: f64,
    /// Cyclic excitation frequency `f` `[Hz]`.
    pub frequency_hz: f64,
    /// Storage modulus `E'` `[Pa]`.
    pub storage_modulus_pa: f64,
    /// Loss modulus `E''` `[Pa]`.
    pub loss_modulus_pa: f64,
    /// Loss tangent `tan delta` `[1]`.
    pub loss_tangent: f64,
    /// Complex dynamic modulus magnitude `|E*| = sqrt(E'^2 + E''^2)` `[Pa]`.
    pub complex_modulus_pa: f64,
    /// Strain amplitude `eps_0` `[1]`.
    pub strain_amplitude: f64,
    /// Stress amplitude `sigma_0 = |E*| * eps_0` `[Pa]`.
    pub stress_amplitude_pa: f64,
    /// Peak elastic stored energy density `0.5 * E' * eps_0^2` `[J / m^3]`.
    pub peak_stored_energy_j_m3: f64,
    /// Hysteretic heat dissipated per unit volume per cycle `pi * E'' * eps_0^2` `[J / m^3]`.
    pub dissipation_per_cycle_j_m3: f64,
    /// Steady volumetric self-heating power `f * Delta W` `[W / m^3]`.
    pub self_heating_power_w_m3: f64,
    /// Verified usage receipt hashes for `(E', E'', tan delta)`.
    pub receipt_hashes: [ContentHash; 3],
}

impl DmaHarmonicCycle {
    /// Resolve `(dma_storage_modulus, dma_loss_modulus, dma_loss_tangent)` at
    /// `(temperature_k, frequency_hz)` from a compiled DMA `MaterialCard`
    /// (e.g. `silicone-rubber-strip-dma-liu2023`) and evaluate harmonic cycle
    /// mechanics and hysteretic self-heating under `strain_amplitude > 0`.
    pub fn resolve_and_evaluate(
        card: &MaterialCard,
        pack_id: impl Into<String>,
        temperature_k: f64,
        frequency_hz: f64,
        strain_amplitude: f64,
    ) -> Result<Self, BondedJointError> {
        let pack_id = pack_id.into();
        if !temperature_k.is_finite() || temperature_k <= 0.0 {
            return Err(BondedJointError::InvalidInput(
                "temperature_k must be finite and positive",
            ));
        }
        if !frequency_hz.is_finite() || frequency_hz <= 0.0 {
            return Err(BondedJointError::InvalidInput(
                "frequency_hz must be finite and positive",
            ));
        }
        if !strain_amplitude.is_finite() || strain_amplitude <= 0.0 {
            return Err(BondedJointError::InvalidInput(
                "strain_amplitude must be finite and positive",
            ));
        }

        let names = [
            "dma_storage_modulus",
            "dma_loss_modulus",
            "dma_loss_tangent",
        ];
        let required = [
            ScalarPropertyRequirement::try_new(
                names[0],
                Pressure::DIMS,
                ScalarAdmissibility::StrictlyPositive,
            )
            .map_err(|_| BondedJointError::InvalidInput("storage requirement"))?,
            ScalarPropertyRequirement::try_new(
                names[1],
                Pressure::DIMS,
                ScalarAdmissibility::StrictlyPositive,
            )
            .map_err(|_| BondedJointError::InvalidInput("loss requirement"))?,
            ScalarPropertyRequirement::try_new(
                names[2],
                Dimensionless::DIMS,
                ScalarAdmissibility::StrictlyPositive,
            )
            .map_err(|_| BondedJointError::InvalidInput("tan_delta requirement"))?,
        ];

        let t_spec = QuantitySpec::semantic(SemanticType::new(
            QuantityKind::AbsoluteTemperature,
            ValueForm::Static,
        ));
        let f_spec = QuantitySpec::semantic(SemanticType::new(
            QuantityKind::Frequency(FrequencyConvention::Cyclic),
            ValueForm::Static,
        ));
        let point = QueryPoint::new()
            .with_quantity("T", t_spec, temperature_k)
            .map_err(|_| BondedJointError::InvalidInput("invalid temperature query"))?
            .with_quantity("frequency", f_spec, frequency_hz)
            .map_err(|_| BondedJointError::InvalidInput("invalid frequency query"))?;

        let resolved = resolve_material_state_point(
            card,
            &point,
            &required,
            MaterialPropertySelection::SingleClaimOnly,
        )
        .map_err(|err| BondedJointError::MatDbRefused {
            pack_id: pack_id.clone(),
            property: "dma_storage/loss/tan_delta".into(),
            reason: format!("{err}"),
        })?;

        let p_e1 = resolved.property(names[0]).ok_or(BondedJointError::InvalidInput(
            "missing dma_storage_modulus after resolve",
        ))?;
        let p_e2 = resolved.property(names[1]).ok_or(BondedJointError::InvalidInput(
            "missing dma_loss_modulus after resolve",
        ))?;
        let p_td = resolved.property(names[2]).ok_or(BondedJointError::InvalidInput(
            "missing dma_loss_tangent after resolve",
        ))?;
        for (prop_name, prop) in [(names[0], p_e1), (names[1], p_e2), (names[2], p_td)] {
            card.claims()
                .verify_receipt(&prop.answer().receipt)
                .map_err(|err| BondedJointError::MatDbRefused {
                    pack_id: pack_id.clone(),
                    property: prop_name.to_string(),
                    reason: format!("receipt verification failed: {err}"),
                })?;
        }

        let e1 = p_e1.value_si();
        let e2 = p_e2.value_si();
        let td = p_td.value_si();
        let ratio = e2 / e1;
        // Allow small digitization discrepancy (~0.005 absolute) between separate
        // published E', E'', and tan(delta) plots while refusing gross inconsistency.
        if (td - ratio).abs() > 0.005 {
            return Err(BondedJointError::DmaInconsistentLossTangent {
                reported_tan_delta: td,
                ratio_loss_over_storage: ratio,
            });
        }

        let complex_modulus_pa = det::sqrt(e1 * e1 + e2 * e2);
        let stress_amplitude_pa = complex_modulus_pa * strain_amplitude;
        let eps2 = strain_amplitude * strain_amplitude;
        let peak_stored_energy_j_m3 = 0.5 * e1 * eps2;
        let dissipation_per_cycle_j_m3 = PI * e2 * eps2;
        let self_heating_power_w_m3 = frequency_hz * dissipation_per_cycle_j_m3;

        Ok(Self {
            source_pack_id: pack_id,
            temperature_k,
            frequency_hz,
            storage_modulus_pa: e1,
            loss_modulus_pa: e2,
            loss_tangent: td,
            complex_modulus_pa,
            strain_amplitude,
            stress_amplitude_pa,
            peak_stored_energy_j_m3,
            dissipation_per_cycle_j_m3,
            self_heating_power_w_m3,
            receipt_hashes: [
                p_e1.answer().receipt.content_hash(),
                p_e2.answer().receipt.content_hash(),
                p_td.answer().receipt.content_hash(),
            ],
        })
    }
}
