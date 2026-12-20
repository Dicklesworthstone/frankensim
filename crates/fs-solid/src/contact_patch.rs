//! Resolved local continuum solid escalation for finite-patch normal contact
//! and anti-double-indentation ownership composition (bead `frankensim-b8bxd.5.3`).
//!
//! When reduced analytic normal-patch laws in [`fs_contact::normal_patch`] refuse
//! due to finite substrate depth, thin-layer stiffening, large patch/curvature
//! ratios, or local yield onset, this module provides a resolved 2-D plane-strain
//! continuum FEM escalation lane backed directly by [`crate::linear::LinearProblem`]
//! and [`crate::plastic2::SmallStrainPlaneProblem`] (`J2Plasticity`).
//!
//! # Ownership and No-Claims
//! - Every resolved response is stamped as numerical-only (`physically_validated = false`):
//!   spatial refinement measures discretization sensitivity, not physical coupon validation.
//! - [`IndentationOwnershipLedger`] enforces exactly-once indentation ownership over each
//!   `(material_region_id, interval_id)`: a composition may take reduced analytic ownership,
//!   resolved continuum ownership, or an explicitly de-embedded sum verified equal to the
//!   resolved response, and refuses analytic-plus-resolved double indentation.

use core::f64::consts::PI;
use std::collections::BTreeMap;

use fs_blake3::{ContentHash, DomainHasher};
use fs_contact::normal_patch::{
    LINE_SI_UNITS, LineNormalPatchReceipt, NormalPatchEmbedTransition, NormalPatchError,
    NormalPatchPort, NormalPatchReceipt, NormalPatchRequest,
};
use fs_exec::Cx;
use fs_material::plastic::energy::EnergyTolerances;
use fs_material::plastic::reduction::{ReducedState, ReductionConfig};
use fs_material::plastic::{J2Plasticity, J2State};
use fs_material::{IsotropicElastic, SmallStrainLaw, Voigt};

use crate::SolidError;
use crate::linear::{Formulation, LinearProblem, PlaneKind};
use crate::mesh2::{Mesh2, Patch, quad_points, shapes_at};
use crate::plastic2::{PlaneAssemblyBudget, SmallStrainPlaneError, SmallStrainPlaneProblem};
use crate::plastic3::{IncrementSettings, SmallStrainLawField};

/// Versioned schema identifier for resolved solid contact-patch receipts.
pub const CONTACT_PATCH_SCHEMA_ID: &str = "org.frankensim.fs-solid.contact-patch.v1";
/// Canonical SI units string for plane-strain resolved line-contact receipts.
pub const CONTACT_PATCH_LINE_UNITS: &str = LINE_SI_UNITS;

const REQUEST_DOMAIN: &str = "org.frankensim.fs-solid.contact-patch.request.v1";
const RECEIPT_DOMAIN: &str = "org.frankensim.fs-solid.contact-patch.receipt.v1";
const LEDGER_DOMAIN: &str = "org.frankensim.fs-solid.contact-patch.ledger.v1";

/// Explicit authority label for resolved local solid calculations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResolvedPatchAuthority {
    /// Continuum numerical verification only; never confers physical validation.
    NumericalOnly,
}

/// Canonical identities binding a resolved solid patch solve to its upstream
/// material, interface, geometry, and composition ownership keys.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedPatchIdentity {
    /// Stable model identifier.
    pub model_id: String,
    /// Upstream material/geometry source identifier.
    pub source_id: String,
    /// Interface system identifier matching [`fs_contact::normal_patch`] receipts.
    pub interface_system_id: String,
    /// History lineage identifier matching [`fs_contact::normal_patch`] receipts.
    pub history_id: String,
    /// Material region key for anti-double-indentation ownership.
    pub material_region_id: String,
    /// Time/step interval key for anti-double-indentation ownership.
    pub interval_id: String,
}

impl ResolvedPatchIdentity {
    fn validate(&self) -> Result<(), ContactPatchError> {
        for (field, value) in [
            ("model_id", self.model_id.as_str()),
            ("source_id", self.source_id.as_str()),
            ("interface_system_id", self.interface_system_id.as_str()),
            ("history_id", self.history_id.as_str()),
            ("material_region_id", self.material_region_id.as_str()),
            ("interval_id", self.interval_id.as_str()),
        ] {
            if value.trim().is_empty() {
                return Err(ContactPatchError::InvalidIdentity { field });
            }
        }
        Ok(())
    }

    fn hash_into(&self, hasher: &mut DomainHasher) {
        for s in [
            self.model_id.as_str(),
            self.source_id.as_str(),
            self.interface_system_id.as_str(),
            self.history_id.as_str(),
            self.material_region_id.as_str(),
            self.interval_id.as_str(),
        ] {
            hash_str(hasher, s);
        }
    }
}

/// Symmetric normal contact pressure profile applied on `0 <= x <= patch_half_width_m`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PatchLoadProfile {
    /// Uniform downward normal pressure `p(x) = pressure_pa` for `|x| <= patch_half_width_m`.
    UniformPressure {
        /// Positive normal compressive pressure [Pa].
        pressure_pa: f64,
        /// Contact patch half-width `a` [m].
        patch_half_width_m: f64,
    },
    /// Semi-elliptic Hertzian line-contact pressure `p(x) = p_0 sqrt(1 - (x/a)^2)`.
    HertzEllipticPressure {
        /// Positive peak Hertz pressure `p_0` [Pa].
        peak_pressure_pa: f64,
        /// Contact patch half-width `a` [m].
        patch_half_width_m: f64,
    },
}

impl PatchLoadProfile {
    /// Construct a Hertz semi-elliptic load profile directly from an admitted
    /// [`NormalPatchReceipt`]. Point-contact receipts are refused because this
    /// continuum lane is 2-D plane-strain (per-unit-length `N/m`).
    pub fn from_normal_patch_receipt(
        receipt: &NormalPatchReceipt,
    ) -> Result<Self, ContactPatchError> {
        match receipt {
            NormalPatchReceipt::Line(line) => Self::from_line_receipt(line),
            NormalPatchReceipt::Point(_) => Err(ContactPatchError::SchemaIncompatible {
                reason: "point-contact receipt cannot bind directly to 2-D plane-strain line lane",
            }),
        }
    }

    /// Construct a Hertz semi-elliptic load profile from an admitted line receipt.
    pub fn from_line_receipt(line: &LineNormalPatchReceipt) -> Result<Self, ContactPatchError> {
        if line.units != CONTACT_PATCH_LINE_UNITS {
            return Err(ContactPatchError::SchemaIncompatible {
                reason: "line receipt units do not match canonical SI line-contact units",
            });
        }
        let profile = Self::HertzEllipticPressure {
            peak_pressure_pa: line.pressure.peak_pressure_pa,
            patch_half_width_m: line.patch_half_width_m,
        };
        profile.validate()?;
        Ok(profile)
    }

    /// Contact patch half-width `a` [m].
    #[must_use]
    pub const fn patch_half_width_m(self) -> f64 {
        match self {
            Self::UniformPressure {
                patch_half_width_m, ..
            }
            | Self::HertzEllipticPressure {
                patch_half_width_m, ..
            } => patch_half_width_m,
        }
    }

    /// Peak normal pressure at the centerline `x = 0` [Pa].
    #[must_use]
    pub const fn peak_pressure_pa(self) -> f64 {
        match self {
            Self::UniformPressure { pressure_pa, .. } => pressure_pa,
            Self::HertzEllipticPressure {
                peak_pressure_pa, ..
            } => peak_pressure_pa,
        }
    }

    /// Exact analytic total symmetric line load `P = 2 * integral_0^a p(x) dx` [N/m].
    #[must_use]
    pub fn exact_line_load_n_per_m(self) -> f64 {
        match self {
            Self::UniformPressure {
                pressure_pa,
                patch_half_width_m,
            } => 2.0 * pressure_pa * patch_half_width_m,
            Self::HertzEllipticPressure {
                peak_pressure_pa,
                patch_half_width_m,
            } => 0.5 * PI * peak_pressure_pa * patch_half_width_m,
        }
    }

    /// Evaluate compressive normal pressure `p(x) >= 0` [Pa] at `x >= 0`.
    #[must_use]
    pub fn pressure_at(self, x_m: f64) -> f64 {
        let a = self.patch_half_width_m();
        if x_m < 0.0 || x_m >= a {
            return 0.0;
        }
        match self {
            Self::UniformPressure { pressure_pa, .. } => pressure_pa,
            Self::HertzEllipticPressure {
                peak_pressure_pa, ..
            } => {
                let r = x_m / a;
                let radicand = (1.0 - r * r).max(0.0);
                peak_pressure_pa * radicand.sqrt()
            }
        }
    }

    fn validate(self) -> Result<(), ContactPatchError> {
        let (p, a) = (self.peak_pressure_pa(), self.patch_half_width_m());
        if !p.is_finite() || p <= 0.0 {
            return Err(ContactPatchError::InvalidInput {
                field: "peak_pressure_pa",
            });
        }
        if !a.is_finite() || a <= 0.0 {
            return Err(ContactPatchError::InvalidInput {
                field: "patch_half_width_m",
            });
        }
        Ok(())
    }

    fn hash_into(self, hasher: &mut DomainHasher) {
        match self {
            Self::UniformPressure {
                pressure_pa,
                patch_half_width_m,
            } => {
                hash_u64(hasher, 1);
                hash_f64(hasher, pressure_pa);
                hash_f64(hasher, patch_half_width_m);
            }
            Self::HertzEllipticPressure {
                peak_pressure_pa,
                patch_half_width_m,
            } => {
                hash_u64(hasher, 2);
                hash_f64(hasher, peak_pressure_pa);
                hash_f64(hasher, patch_half_width_m);
            }
        }
    }
}

/// Boundary condition at the base `y = 0` and far edge `x = half_width_m`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubstrateSupport {
    /// Clamped rigid substrate at `y = 0` (`u_x = u_y = 0`), free far edge `x = W`.
    BondedRigid,
    /// Frictionless rigid support at `y = 0` (`u_y = 0`), free far edge `x = W`.
    FrictionlessRoller,
    /// Frictionless support at `y = 0` (`u_y = 0`) and lateral confinement `u_x = 0`
    /// at `x = W` (exact 1-D uniaxial plane-strain manufactured benchmark).
    ConfinedRoller,
}

impl SubstrateSupport {
    const fn tag(self) -> u64 {
        match self {
            Self::BondedRigid => 1,
            Self::FrictionlessRoller => 2,
            Self::ConfinedRoller => 3,
        }
    }
}

/// Constitutive escalation rung for the resolved solid domain.
#[derive(Debug, Clone, PartialEq)]
pub enum ResolvedConstitutiveRung {
    /// Small-strain plane-strain linear elasticity with explicit von Mises yield monitoring.
    LinearElastic {
        /// Young's modulus `E` [Pa].
        youngs_pa: f64,
        /// Poisson's ratio `nu` in `(-1, 0.5)`.
        poisson: f64,
        /// Reference uniaxial yield strength `sigma_y` [Pa] for yield-onset monitoring.
        yield_strength_pa: f64,
        /// Element formulation (`Formulation::Standard` or `Formulation::BBar`).
        formulation: Formulation,
        /// If `true`, refuse publication whenever `peak_von_mises_pa > yield_strength_pa`.
        refuse_unmodeled_yield: bool,
    },
    /// Small-strain plane-strain J2 elastoplasticity backed by [`SmallStrainPlaneProblem`].
    J2Elastoplastic {
        /// Young's modulus `E` [Pa].
        youngs_pa: f64,
        /// Poisson's ratio `nu` in `(-1, 0.5)`.
        poisson: f64,
        /// Initial uniaxial yield stress `sigma_y` [Pa].
        yield_strength_pa: f64,
        /// Linear isotropic hardening modulus `H` [Pa] (`>= 0`).
        isotropic_hardening_pa: f64,
        /// Linear Prager kinematic hardening modulus `H_k` [Pa] (`>= 0`).
        kinematic_hardening_pa: f64,
        /// Element formulation (`Formulation::Standard` or `Formulation::BBar`).
        formulation: Formulation,
        /// Number of uniform monotonic load increments (`>= 1`).
        load_steps: usize,
        /// Small-strain domain bound for material admission.
        strain_limit: f64,
        /// Infinitesimal rotation bound [rad] in `(0, 0.05]`.
        rotation_limit_rad: f64,
    },
    /// Explicit refusal marker for capabilities not implemented by this local lane
    /// (e.g., finite-strain rate-dependent thermoviscoplasticity or surface adhesion).
    UnavailableCapability {
        /// Human-readable name of the missing physical capability.
        capability: String,
    },
}

impl ResolvedConstitutiveRung {
    fn validate(&self) -> Result<(), ContactPatchError> {
        match self {
            Self::LinearElastic {
                youngs_pa,
                poisson,
                yield_strength_pa,
                ..
            } => {
                validate_elastic_params(*youngs_pa, *poisson, *yield_strength_pa)?;
                Ok(())
            }
            Self::J2Elastoplastic {
                youngs_pa,
                poisson,
                yield_strength_pa,
                isotropic_hardening_pa,
                kinematic_hardening_pa,
                load_steps,
                strain_limit,
                rotation_limit_rad,
                ..
            } => {
                validate_elastic_params(*youngs_pa, *poisson, *yield_strength_pa)?;
                if !isotropic_hardening_pa.is_finite() || *isotropic_hardening_pa < 0.0 {
                    return Err(ContactPatchError::InvalidInput {
                        field: "isotropic_hardening_pa",
                    });
                }
                if !kinematic_hardening_pa.is_finite() || *kinematic_hardening_pa < 0.0 {
                    return Err(ContactPatchError::InvalidInput {
                        field: "kinematic_hardening_pa",
                    });
                }
                if *load_steps == 0 {
                    return Err(ContactPatchError::InvalidInput {
                        field: "load_steps",
                    });
                }
                if !strain_limit.is_finite() || *strain_limit <= 0.0 {
                    return Err(ContactPatchError::InvalidInput {
                        field: "strain_limit",
                    });
                }
                if !rotation_limit_rad.is_finite()
                    || *rotation_limit_rad <= 0.0
                    || *rotation_limit_rad > 0.05
                {
                    return Err(ContactPatchError::InvalidInput {
                        field: "rotation_limit_rad",
                    });
                }
                Ok(())
            }
            Self::UnavailableCapability { capability } => {
                Err(ContactPatchError::UnavailableCapability {
                    capability: capability.clone(),
                })
            }
        }
    }

    fn hash_into(&self, hasher: &mut DomainHasher) {
        match self {
            Self::LinearElastic {
                youngs_pa,
                poisson,
                yield_strength_pa,
                formulation,
                refuse_unmodeled_yield,
            } => {
                hash_u64(hasher, 1);
                hash_f64(hasher, *youngs_pa);
                hash_f64(hasher, *poisson);
                hash_f64(hasher, *yield_strength_pa);
                hash_u64(hasher, formulation_tag(*formulation));
                hash_u64(hasher, u64::from(*refuse_unmodeled_yield));
            }
            Self::J2Elastoplastic {
                youngs_pa,
                poisson,
                yield_strength_pa,
                isotropic_hardening_pa,
                kinematic_hardening_pa,
                formulation,
                load_steps,
                strain_limit,
                rotation_limit_rad,
            } => {
                hash_u64(hasher, 2);
                hash_f64(hasher, *youngs_pa);
                hash_f64(hasher, *poisson);
                hash_f64(hasher, *yield_strength_pa);
                hash_f64(hasher, *isotropic_hardening_pa);
                hash_f64(hasher, *kinematic_hardening_pa);
                hash_u64(hasher, formulation_tag(*formulation));
                hash_u64(hasher, *load_steps as u64);
                hash_f64(hasher, *strain_limit);
                hash_f64(hasher, *rotation_limit_rad);
            }
            Self::UnavailableCapability { capability } => {
                hash_u64(hasher, 3);
                hash_str(hasher, capability);
            }
        }
    }
}

const fn formulation_tag(formulation: Formulation) -> u64 {
    match formulation {
        Formulation::Standard => 1,
        Formulation::BBar => 2,
    }
}

fn validate_elastic_params(
    youngs_pa: f64,
    poisson: f64,
    yield_strength_pa: f64,
) -> Result<(), ContactPatchError> {
    if !youngs_pa.is_finite() || youngs_pa <= 0.0 {
        return Err(ContactPatchError::InvalidInput { field: "youngs_pa" });
    }
    if !poisson.is_finite() || poisson <= -1.0 || poisson >= 0.5 {
        return Err(ContactPatchError::InvalidInput { field: "poisson" });
    }
    if !yield_strength_pa.is_finite() || yield_strength_pa <= 0.0 {
        return Err(ContactPatchError::InvalidInput {
            field: "yield_strength_pa",
        });
    }
    Ok(())
}

/// Resolved 2-D symmetric half-domain `[0, half_width_m] x [0, depth_m]` and mesh controls.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResolvedDomain {
    /// Symmetric half-domain width `W` [m]; must satisfy `W >= patch_half_width_m`.
    pub half_width_m: f64,
    /// Layer or substrate depth `H` [m].
    pub depth_m: f64,
    /// Q1 cells across the contact patch `[0, a]`.
    pub nx_patch: usize,
    /// Q1 cells across the far field `[a, W]` (must be `0` iff `W == a`).
    pub nx_far: usize,
    /// Q1 cells through the depth `[0, H]`.
    pub ny: usize,
    /// Minimum admissible truncation ratio `W / a` (`>= 1.0`).
    pub min_width_to_patch: f64,
    /// Minimum admissible depth ratio `H / a` (`> 0.0`).
    pub min_depth_to_patch: f64,
    /// Boundary condition at the base and far edge.
    pub support: SubstrateSupport,
}

impl ResolvedDomain {
    /// Return a 2x nested spatial refinement of this domain mesh.
    pub fn refined_2x(self) -> Result<Self, ContactPatchError> {
        Ok(Self {
            nx_patch: self
                .nx_patch
                .checked_mul(2)
                .ok_or(ContactPatchError::InvalidInput { field: "nx_patch" })?,
            nx_far: self
                .nx_far
                .checked_mul(2)
                .ok_or(ContactPatchError::InvalidInput { field: "nx_far" })?,
            ny: self
                .ny
                .checked_mul(2)
                .ok_or(ContactPatchError::InvalidInput { field: "ny" })?,
            ..self
        })
    }

    fn validate(self, patch_half_width_m: f64) -> Result<(), ContactPatchError> {
        if !self.half_width_m.is_finite() || self.half_width_m <= 0.0 {
            return Err(ContactPatchError::InvalidInput {
                field: "half_width_m",
            });
        }
        if !self.depth_m.is_finite() || self.depth_m <= 0.0 {
            return Err(ContactPatchError::InvalidInput { field: "depth_m" });
        }
        if !self.min_width_to_patch.is_finite() || self.min_width_to_patch < 1.0 {
            return Err(ContactPatchError::InvalidInput {
                field: "min_width_to_patch",
            });
        }
        if !self.min_depth_to_patch.is_finite() || self.min_depth_to_patch <= 0.0 {
            return Err(ContactPatchError::InvalidInput {
                field: "min_depth_to_patch",
            });
        }
        if self.nx_patch == 0 || self.ny == 0 {
            return Err(ContactPatchError::InvalidInput {
                field: "mesh_subdivisions",
            });
        }
        let width_ratio = self.half_width_m / patch_half_width_m;
        if width_ratio + 1.0e-12 < 1.0 || width_ratio + 1.0e-12 < self.min_width_to_patch {
            return Err(ContactPatchError::DomainTruncated {
                dimension: "half_width_m",
                observed_ratio: width_ratio,
                minimum_ratio: self.min_width_to_patch,
            });
        }
        let depth_ratio = self.depth_m / patch_half_width_m;
        if depth_ratio + 1.0e-12 < self.min_depth_to_patch {
            return Err(ContactPatchError::DomainTruncated {
                dimension: "depth_m",
                observed_ratio: depth_ratio,
                minimum_ratio: self.min_depth_to_patch,
            });
        }
        let has_far_field = (self.half_width_m - patch_half_width_m).abs()
            > 1.0e-12 * self.half_width_m.max(patch_half_width_m);
        if has_far_field && self.nx_far == 0 {
            return Err(ContactPatchError::InvalidInput { field: "nx_far" });
        }
        if !has_far_field && self.nx_far != 0 {
            return Err(ContactPatchError::InvalidInput { field: "nx_far" });
        }
        Ok(())
    }

    fn total_nx(self) -> Result<usize, ContactPatchError> {
        self.nx_patch
            .checked_add(self.nx_far)
            .ok_or(ContactPatchError::InvalidInput { field: "nx_patch" })
    }

    fn hash_into(self, hasher: &mut DomainHasher) {
        hash_f64(hasher, self.half_width_m);
        hash_f64(hasher, self.depth_m);
        hash_u64(hasher, self.nx_patch as u64);
        hash_u64(hasher, self.nx_far as u64);
        hash_u64(hasher, self.ny as u64);
        hash_f64(hasher, self.min_width_to_patch);
        hash_f64(hasher, self.min_depth_to_patch);
        hash_u64(hasher, self.support.tag());
    }
}

/// Explicit memory, mesh, and load-step budgets checked prior to allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResolvedPatchBudget {
    /// Maximum mesh nodes.
    pub max_nodes: usize,
    /// Maximum Q1 elements.
    pub max_elements: usize,
    /// Maximum scalar degrees of freedom (`2 * nodes`).
    pub max_dofs: usize,
    /// Maximum plastic load steps.
    pub max_load_steps: usize,
}

impl Default for ResolvedPatchBudget {
    fn default() -> Self {
        Self {
            max_nodes: 25_000,
            max_elements: 24_000,
            max_dofs: 50_000,
            max_load_steps: 512,
        }
    }
}

impl ResolvedPatchBudget {
    fn check(
        self,
        nx: usize,
        ny: usize,
        load_steps: usize,
    ) -> Result<(usize, usize, usize), ContactPatchError> {
        if self.max_nodes == 0
            || self.max_elements == 0
            || self.max_dofs == 0
            || self.max_load_steps == 0
        {
            return Err(ContactPatchError::InvalidInput { field: "budget" });
        }
        let elements = nx
            .checked_mul(ny)
            .ok_or(ContactPatchError::BudgetExceeded {
                quantity: "elements",
                required: usize::MAX,
                maximum: self.max_elements,
            })?;
        let nodes = nx
            .checked_add(1)
            .and_then(|a| ny.checked_add(1).and_then(|b| a.checked_mul(b)))
            .ok_or(ContactPatchError::BudgetExceeded {
                quantity: "nodes",
                required: usize::MAX,
                maximum: self.max_nodes,
            })?;
        let dofs = nodes
            .checked_mul(2)
            .ok_or(ContactPatchError::BudgetExceeded {
                quantity: "dofs",
                required: usize::MAX,
                maximum: self.max_dofs,
            })?;
        if elements > self.max_elements {
            return Err(ContactPatchError::BudgetExceeded {
                quantity: "elements",
                required: elements,
                maximum: self.max_elements,
            });
        }
        if nodes > self.max_nodes {
            return Err(ContactPatchError::BudgetExceeded {
                quantity: "nodes",
                required: nodes,
                maximum: self.max_nodes,
            });
        }
        if dofs > self.max_dofs {
            return Err(ContactPatchError::BudgetExceeded {
                quantity: "dofs",
                required: dofs,
                maximum: self.max_dofs,
            });
        }
        if load_steps > self.max_load_steps {
            return Err(ContactPatchError::BudgetExceeded {
                quantity: "load_steps",
                required: load_steps,
                maximum: self.max_load_steps,
            });
        }
        Ok((nodes, elements, dofs))
    }
}

/// Complete request for one resolved local continuum solid contact-patch evaluation.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedContactPatchRequest {
    /// Canonical identity and ownership keys.
    pub identity: ResolvedPatchIdentity,
    /// Contact pressure load profile on `[0, patch_half_width_m]`.
    pub load: PatchLoadProfile,
    /// Local continuum domain and mesh discretization.
    pub domain: ResolvedDomain,
    /// Constitutive escalation rung (linear elastic or J2 elastoplastic).
    pub constitutive: ResolvedConstitutiveRung,
    /// Explicit resource caps.
    pub budget: ResolvedPatchBudget,
}

impl ResolvedContactPatchRequest {
    /// Content-addressed identity of this canonical request.
    #[must_use]
    pub fn request_id(&self) -> ContentHash {
        let mut h = DomainHasher::new(REQUEST_DOMAIN);
        hash_str(&mut h, CONTACT_PATCH_SCHEMA_ID);
        self.identity.hash_into(&mut h);
        self.load.hash_into(&mut h);
        self.domain.hash_into(&mut h);
        self.constitutive.hash_into(&mut h);
        h.finalize()
    }
}

/// Measured truncation diagnostics for the finite local solid domain.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TruncationMetrics {
    /// Domain half-width divided by patch half-width (`W / a`).
    pub width_to_patch: f64,
    /// Domain depth divided by patch half-width (`H / a`).
    pub depth_to_patch: f64,
    /// Ratio `max(|u(W, y)|) / peak_indentation_m` indicating far-edge sensitivity.
    pub far_edge_displacement_ratio: f64,
}

/// Discretization size summary recorded in each resolved receipt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MeshStats {
    /// Total mesh nodes.
    pub nodes: usize,
    /// Total Q1 elements.
    pub elements: usize,
    /// Total scalar DOFs (`2 * nodes`).
    pub dofs: usize,
}

/// Structured receipt emitted by a resolved local continuum contact-patch solve.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedContactPatchReceipt {
    /// Schema version string.
    pub schema_id: &'static str,
    /// Canonical SI units string (`N/m`, `Pa`, `m`, `J/m`).
    pub units: &'static str,
    /// Content hash of the request.
    pub request_id: ContentHash,
    /// Content hash of this receipt.
    pub receipt_id: ContentHash,
    /// Bound upstream/ownership identities.
    pub identity: ResolvedPatchIdentity,
    /// Explicit authority label (never promotes numerical refinement to physical validation).
    pub authority: ResolvedPatchAuthority,
    /// Exact analytic total symmetric line load `P = 2 * integral_0^a p(x) dx` [N/m].
    pub applied_line_load_n_per_m: f64,
    /// Discrete 2-point Gauss integrated boundary line load [N/m].
    pub discrete_applied_load_n_per_m: f64,
    /// Recovered vertical reaction on `Patch::Bottom` (full symmetric patch) [N/m].
    pub support_reaction_n_per_m: f64,
    /// Absolute difference `|support_reaction - discrete_applied_load|` [N/m].
    pub reaction_balance_error_n_per_m: f64,
    /// Peak downward surface indentation `max_{x in [0,a]} (-u_y(x, H))` [m].
    pub peak_indentation_m: f64,
    /// Work-equivalent indentation `2 * reversible_storage / applied_line_load` (elastic)
    /// or `external_work / applied_line_load` (elastoplastic) [m].
    pub work_equivalent_indentation_m: f64,
    /// External boundary work on the full symmetric patch [J/m].
    pub external_work_j_per_m: f64,
    /// Recoverable stored energy (elastic + energetic hardening) [J/m].
    pub reversible_storage_j_per_m: f64,
    /// Physical irreversible plastic dissipation [J/m] (`>= 0`).
    pub irreversible_work_j_per_m: f64,
    /// Backward-Euler numerical dissipation [J/m] (`>= 0`; `0.0` for linear elastic).
    pub numerical_dissipation_j_per_m: f64,
    /// Energy-balance residual [J/m].
    pub energy_balance_residual_j_per_m: f64,
    /// Peak quadrature-point von Mises stress [Pa].
    pub peak_von_mises_pa: f64,
    /// Ratio `peak_von_mises_pa / yield_strength_pa`.
    pub yield_ratio: f64,
    /// True if any quadrature point exceeds yield strength or accrues plastic strain.
    pub yield_onset_detected: bool,
    /// Count of quadrature points with positive plastic strain (`0` for elastic solves).
    pub yielding_quadrature_points: usize,
    /// Maximum accumulated equivalent plastic strain `alpha`.
    pub max_equivalent_plastic_strain: f64,
    /// Contact-region truncation ratios and far-edge displacement sensitivity.
    pub truncation: TruncationMetrics,
    /// Mesh size statistics.
    pub mesh_stats: MeshStats,
    /// Explicit no-claim statements carried with every receipt.
    pub no_claims: Vec<&'static str>,
}

/// Coarse-plus-fine spatial refinement comparison with discretization deltas.
#[derive(Debug, Clone, PartialEq)]
pub struct RefinedContactPatchReceipt {
    /// Coarse-mesh resolved receipt.
    pub coarse: ResolvedContactPatchReceipt,
    /// 2x nested fine-mesh resolved receipt.
    pub fine: ResolvedContactPatchReceipt,
    /// Signed change `fine.peak_indentation_m - coarse.peak_indentation_m` [m].
    pub peak_indentation_delta_m: f64,
    /// Relative change `|delta| / max(|fine|, 1e-30)`.
    pub peak_indentation_relative_delta: f64,
    /// Signed change `fine.reversible_storage_j_per_m - coarse.reversible_storage_j_per_m` [J/m].
    pub storage_delta_j_per_m: f64,
    /// Relative change in reversible storage.
    pub storage_relative_delta: f64,
    /// Absolute change in support reaction [N/m].
    pub reaction_delta_n_per_m: f64,
}

/// Reason a reduced analytic normal-patch law triggered escalation.
#[derive(Debug, Clone, PartialEq)]
pub enum EscalationTrigger {
    /// Finite half-space depth ratio exceeded declared limit.
    HalfSpaceDepth {
        /// Observed `a / depth`.
        value: f64,
        /// Declared maximum.
        limit: f64,
    },
    /// Finite layer thickness ratio exceeded declared limit.
    ThinLayer {
        /// Observed `a / layer_thickness`.
        value: f64,
        /// Declared maximum.
        limit: f64,
    },
    /// Patch-to-curvature or small-strain limit exceeded.
    PatchCurvatureOrStrain {
        /// Violated ratio name.
        ratio: &'static str,
        /// Observed ratio.
        value: f64,
        /// Declared maximum.
        limit: f64,
    },
    /// Pressure-to-yield monitor exceeded elastic Hertz limit.
    YieldOnset {
        /// Observed `p_0 / sigma_y`.
        value: f64,
        /// Declared maximum.
        limit: f64,
    },
}

/// Routing verdict when testing a reduced [`NormalPatchRequest`] for escalation.
#[derive(Debug, Clone, PartialEq)]
pub enum EscalationDecision {
    /// Reduced analytic law admitted within its applicability envelope.
    ReducedAdmitted {
        /// Admitted reduced constitutive receipt.
        receipt: NormalPatchReceipt,
    },
    /// Reduced analytic law refused on a monitor covered by the resolved local solid lane.
    EscalateToResolvedSolid {
        /// Structured trigger describing the violated reduced-law assumption.
        trigger: EscalationTrigger,
    },
    /// Reduced analytic law refused on physics not provided by this local solid lane.
    UnavailableCapability {
        /// Stable description of the unavailable capability.
        reason: String,
    },
    /// Request itself was malformed or lacked required identity.
    InvalidRequest(NormalPatchError),
}

/// Quantified overlap discrepancy between an admitted reduced line receipt and
/// a resolved continuum solid receipt on the same interface and lineage.
#[derive(Debug, Clone, PartialEq)]
pub struct OverlapDiscrepancy {
    /// Reduced receipt content hash.
    pub reduced_receipt_id: ContentHash,
    /// Resolved receipt content hash.
    pub resolved_receipt_id: ContentHash,
    /// Relative load difference `|R_resolved - P_reduced| / P_reduced`.
    pub load_relative_discrepancy: f64,
    /// Signed indentation discrepancy `resolved.peak_indentation_m - reduced.approach_m` [m].
    pub peak_indentation_discrepancy_m: f64,
    /// Relative indentation discrepancy `|delta_resolved - delta_reduced| / max(delta_reduced, 1e-30)`.
    pub peak_indentation_relative_discrepancy: f64,
    /// Signed work-equivalent indentation discrepancy [m].
    pub work_indentation_discrepancy_m: f64,
    /// Signed reversible storage discrepancy `U_resolved - U_reduced` [J/m].
    pub reversible_storage_discrepancy_j_per_m: f64,
    /// Relative reversible storage discrepancy.
    pub reversible_storage_relative_discrepancy: f64,
    /// Explicit statement that overlap agreement is numerical, never physical validation.
    pub authority: ResolvedPatchAuthority,
}

impl OverlapDiscrepancy {
    /// Compare an admitted reduced [`LineNormalPatchReceipt`] with a resolved
    /// [`ResolvedContactPatchReceipt`], enforcing identical interface and history
    /// lineage and matching per-unit-length SI units.
    pub fn compare(
        reduced: &LineNormalPatchReceipt,
        resolved: &ResolvedContactPatchReceipt,
    ) -> Result<Self, ContactPatchError> {
        if reduced.units != resolved.units || reduced.units != CONTACT_PATCH_LINE_UNITS {
            return Err(ContactPatchError::SchemaIncompatible {
                reason: "reduced and resolved receipts have incompatible units",
            });
        }
        if reduced.interface_system_id != resolved.identity.interface_system_id {
            return Err(ContactPatchError::SchemaIncompatible {
                reason: "reduced and resolved receipts refer to different interface_system_id",
            });
        }
        if reduced.history_id != resolved.identity.history_id {
            return Err(ContactPatchError::SchemaIncompatible {
                reason: "reduced and resolved receipts refer to different history_id",
            });
        }
        let load_denom = reduced.normal_line_load_n_per_m.abs().max(1.0e-30);
        let load_relative_discrepancy =
            (resolved.support_reaction_n_per_m - reduced.normal_line_load_n_per_m).abs()
                / load_denom;
        let peak_indentation_discrepancy_m = resolved.peak_indentation_m - reduced.approach_m;
        let peak_indentation_relative_discrepancy =
            peak_indentation_discrepancy_m.abs() / reduced.approach_m.abs().max(1.0e-30);
        let work_indentation_discrepancy_m =
            resolved.work_equivalent_indentation_m - reduced.approach_m;
        let reversible_storage_discrepancy_j_per_m =
            resolved.reversible_storage_j_per_m - reduced.reversible_energy_j_per_m;
        let reversible_storage_relative_discrepancy = reversible_storage_discrepancy_j_per_m.abs()
            / reduced.reversible_energy_j_per_m.abs().max(1.0e-30);
        Ok(Self {
            reduced_receipt_id: reduced.receipt_id,
            resolved_receipt_id: resolved.receipt_id,
            load_relative_discrepancy,
            peak_indentation_discrepancy_m,
            peak_indentation_relative_discrepancy,
            work_indentation_discrepancy_m,
            reversible_storage_discrepancy_j_per_m,
            reversible_storage_relative_discrepancy,
            authority: ResolvedPatchAuthority::NumericalOnly,
        })
    }
}

/// Which lane owns indentation compliance on a `(material_region_id, interval_id)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IndentationOwner {
    /// Reduced analytic normal-patch law embedded via [`fs_contact::normal_patch`].
    ReducedAnalytic,
    /// Resolved local continuum solid in `fs-solid`.
    ResolvedLocalSolid,
    /// De-embedded composition whose reduced baseline plus differential correction
    /// was verified equal to the resolved continuum response (no double counting).
    DeEmbeddedReducedPlusCorrection,
}

/// Single committed ownership record for one `(material_region_id, interval_id)`.
#[derive(Debug, Clone, PartialEq)]
pub struct IndentationOwnershipRecord {
    /// Material region identifier.
    pub material_region_id: String,
    /// Step/time interval identifier.
    pub interval_id: String,
    /// Interface system identifier.
    pub interface_system_id: String,
    /// History lineage identifier.
    pub history_id: String,
    /// Admitted single owner for this region and interval.
    pub owner: IndentationOwner,
    /// Primary owning receipt hash (embed receipt or resolved receipt).
    pub primary_receipt_id: ContentHash,
    /// Optional reduced baseline receipt hash when de-embedded.
    pub baseline_receipt_id: Option<ContentHash>,
    /// Committed total normal line load [N/m].
    pub line_load_n_per_m: f64,
    /// Committed total indentation [m] (counted exactly once).
    pub indentation_m: f64,
    /// Committed reversible energy [J/m] (counted exactly once).
    pub reversible_storage_j_per_m: f64,
    /// Committed irreversible work [J/m] (counted exactly once).
    pub irreversible_work_j_per_m: f64,
}

/// Immutable checkpoint of [`IndentationOwnershipLedger`].
#[derive(Debug, Clone, PartialEq)]
pub struct IndentationOwnershipCheckpoint {
    /// Content-addressed BLAKE3 hash of the ledger state.
    pub checkpoint_id: ContentHash,
    max_records: usize,
    records: BTreeMap<(String, String), IndentationOwnershipRecord>,
}

/// Exactly-once indentation ownership ledger preventing analytic-plus-resolved
/// double indentation over any `(material_region_id, interval_id)`.
#[derive(Debug, Clone, PartialEq)]
pub struct IndentationOwnershipLedger {
    max_records: usize,
    records: BTreeMap<(String, String), IndentationOwnershipRecord>,
}

impl IndentationOwnershipLedger {
    /// Create an empty ownership ledger with an explicit positive capacity bound.
    pub fn new(max_records: usize) -> Result<Self, ContactPatchError> {
        if max_records == 0 {
            return Err(ContactPatchError::InvalidInput {
                field: "max_records",
            });
        }
        Ok(Self {
            max_records,
            records: BTreeMap::new(),
        })
    }

    /// Number of committed `(material_region_id, interval_id)` entries.
    #[must_use]
    pub fn len(&self) -> usize {
        self.records.len()
    }

    /// True if no ownership entries have been committed.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    /// Lookup the committed record for `(material_region_id, interval_id)`.
    #[must_use]
    pub fn get(
        &self,
        material_region_id: &str,
        interval_id: &str,
    ) -> Option<&IndentationOwnershipRecord> {
        self.records
            .get(&(material_region_id.to_owned(), interval_id.to_owned()))
    }

    /// Admit reduced analytic ownership from an embedded [`NormalPatchEmbedTransition`].
    pub fn admit_reduced(
        &mut self,
        material_region_id: impl Into<String>,
        interval_id: impl Into<String>,
        transition: &NormalPatchEmbedTransition,
    ) -> Result<&IndentationOwnershipRecord, ContactPatchError> {
        let region = material_region_id.into();
        let interval = interval_id.into();
        validate_key(&region, &interval)?;
        let (line_receipt, line_port) = match (&transition.receipt, &transition.port) {
            (NormalPatchReceipt::Line(r), NormalPatchPort::Line(p)) => (r, p),
            _ => {
                return Err(ContactPatchError::SchemaIncompatible {
                    reason: "reduced line ownership requires a line NormalPatchEmbedTransition",
                });
            }
        };
        let record = IndentationOwnershipRecord {
            material_region_id: region.clone(),
            interval_id: interval.clone(),
            interface_system_id: line_receipt.interface_system_id.clone(),
            history_id: line_receipt.history_id.clone(),
            owner: IndentationOwner::ReducedAnalytic,
            primary_receipt_id: transition.embedding_id,
            baseline_receipt_id: Some(line_receipt.receipt_id),
            line_load_n_per_m: line_receipt.normal_line_load_n_per_m,
            indentation_m: line_receipt.approach_m,
            reversible_storage_j_per_m: line_receipt.reversible_energy_j_per_m,
            irreversible_work_j_per_m: line_port.irreversible_work_j_per_m,
        };
        self.insert_unique(region, interval, record)
    }

    /// Admit resolved continuum solid ownership from a [`ResolvedContactPatchReceipt`].
    pub fn admit_resolved(
        &mut self,
        resolved: &ResolvedContactPatchReceipt,
    ) -> Result<&IndentationOwnershipRecord, ContactPatchError> {
        resolved.identity.validate()?;
        let region = resolved.identity.material_region_id.clone();
        let interval = resolved.identity.interval_id.clone();
        let record = IndentationOwnershipRecord {
            material_region_id: region.clone(),
            interval_id: interval.clone(),
            interface_system_id: resolved.identity.interface_system_id.clone(),
            history_id: resolved.identity.history_id.clone(),
            owner: IndentationOwner::ResolvedLocalSolid,
            primary_receipt_id: resolved.receipt_id,
            baseline_receipt_id: None,
            line_load_n_per_m: resolved.support_reaction_n_per_m,
            indentation_m: resolved.work_equivalent_indentation_m,
            reversible_storage_j_per_m: resolved.reversible_storage_j_per_m,
            irreversible_work_j_per_m: resolved.irreversible_work_j_per_m,
        };
        self.insert_unique(region, interval, record)
    }

    /// Admit a de-embedded reduced-plus-correction composition ONLY when the
    /// caller's explicit correction closes against the resolved solid response
    /// without double counting (`reduced + correction == resolved`).
    pub fn admit_de_embedded(
        &mut self,
        transition: &NormalPatchEmbedTransition,
        resolved: &ResolvedContactPatchReceipt,
        correction_indentation_m: f64,
        correction_storage_j_per_m: f64,
        relative_tolerance: f64,
    ) -> Result<&IndentationOwnershipRecord, ContactPatchError> {
        resolved.identity.validate()?;
        if !correction_indentation_m.is_finite()
            || !correction_storage_j_per_m.is_finite()
            || !relative_tolerance.is_finite()
            || relative_tolerance <= 0.0
        {
            return Err(ContactPatchError::InvalidInput {
                field: "de_embedding_correction",
            });
        }
        let NormalPatchReceipt::Line(line_receipt) = &transition.receipt else {
            return Err(ContactPatchError::SchemaIncompatible {
                reason: "de-embedded line ownership requires a line NormalPatchEmbedTransition",
            });
        };
        // Schema compatibility check (interface_system_id, history_id, units).
        let _overlap = OverlapDiscrepancy::compare(line_receipt, resolved)?;
        let composed_indentation = line_receipt.approach_m + correction_indentation_m;
        let composed_storage = line_receipt.reversible_energy_j_per_m + correction_storage_j_per_m;
        let indent_scale = resolved.work_equivalent_indentation_m.abs().max(1.0e-30);
        let storage_scale = resolved.reversible_storage_j_per_m.abs().max(1.0e-30);
        let indent_err =
            (composed_indentation - resolved.work_equivalent_indentation_m).abs() / indent_scale;
        let storage_err =
            (composed_storage - resolved.reversible_storage_j_per_m).abs() / storage_scale;
        if indent_err > relative_tolerance || storage_err > relative_tolerance {
            return Err(ContactPatchError::DoubleIndentationViolation {
                indentation_relative_error: indent_err,
                storage_relative_error: storage_err,
                tolerance: relative_tolerance,
            });
        }
        let region = resolved.identity.material_region_id.clone();
        let interval = resolved.identity.interval_id.clone();
        let record = IndentationOwnershipRecord {
            material_region_id: region.clone(),
            interval_id: interval.clone(),
            interface_system_id: resolved.identity.interface_system_id.clone(),
            history_id: resolved.identity.history_id.clone(),
            owner: IndentationOwner::DeEmbeddedReducedPlusCorrection,
            primary_receipt_id: resolved.receipt_id,
            baseline_receipt_id: Some(line_receipt.receipt_id),
            line_load_n_per_m: resolved.support_reaction_n_per_m,
            indentation_m: composed_indentation,
            reversible_storage_j_per_m: composed_storage,
            irreversible_work_j_per_m: resolved.irreversible_work_j_per_m,
        };
        self.insert_unique(region, interval, record)
    }

    /// Create a content-addressed checkpoint of the ledger.
    #[must_use]
    pub fn checkpoint(&self) -> IndentationOwnershipCheckpoint {
        let mut h = DomainHasher::new(LEDGER_DOMAIN);
        hash_u64(&mut h, self.max_records as u64);
        hash_u64(&mut h, self.records.len() as u64);
        for ((region, interval), rec) in &self.records {
            hash_str(&mut h, region);
            hash_str(&mut h, interval);
            hash_str(&mut h, &rec.interface_system_id);
            hash_str(&mut h, &rec.history_id);
            hash_u64(
                &mut h,
                match rec.owner {
                    IndentationOwner::ReducedAnalytic => 1,
                    IndentationOwner::ResolvedLocalSolid => 2,
                    IndentationOwner::DeEmbeddedReducedPlusCorrection => 3,
                },
            );
            h.update(rec.primary_receipt_id.as_bytes());
            if let Some(base) = rec.baseline_receipt_id {
                hash_u64(&mut h, 1);
                h.update(base.as_bytes());
            } else {
                hash_u64(&mut h, 0);
            }
            hash_f64(&mut h, rec.line_load_n_per_m);
            hash_f64(&mut h, rec.indentation_m);
            hash_f64(&mut h, rec.reversible_storage_j_per_m);
            hash_f64(&mut h, rec.irreversible_work_j_per_m);
        }
        IndentationOwnershipCheckpoint {
            checkpoint_id: h.finalize(),
            max_records: self.max_records,
            records: self.records.clone(),
        }
    }

    /// Restore a ledger from an intact checkpoint, verifying its content hash.
    pub fn restore(checkpoint: &IndentationOwnershipCheckpoint) -> Result<Self, ContactPatchError> {
        let candidate = Self {
            max_records: checkpoint.max_records,
            records: checkpoint.records.clone(),
        };
        let recomputed = candidate.checkpoint();
        if recomputed.checkpoint_id != checkpoint.checkpoint_id {
            return Err(ContactPatchError::SchemaIncompatible {
                reason: "ownership ledger checkpoint hash mismatch",
            });
        }
        Ok(candidate)
    }

    fn insert_unique(
        &mut self,
        region: String,
        interval: String,
        record: IndentationOwnershipRecord,
    ) -> Result<&IndentationOwnershipRecord, ContactPatchError> {
        let key = (region.clone(), interval.clone());
        if let Some(existing) = self.records.get(&key) {
            return Err(ContactPatchError::DuplicateIndentationOwnership {
                material_region_id: region,
                interval_id: interval,
                existing_owner: existing.owner,
                attempted_owner: record.owner,
            });
        }
        if self.records.len() >= self.max_records {
            return Err(ContactPatchError::BudgetExceeded {
                quantity: "ownership_records",
                required: self.records.len() + 1,
                maximum: self.max_records,
            });
        }
        self.records.insert(key.clone(), record);
        Ok(&self.records[&key])
    }
}

fn validate_key(region: &str, interval: &str) -> Result<(), ContactPatchError> {
    if region.trim().is_empty() {
        return Err(ContactPatchError::InvalidIdentity {
            field: "material_region_id",
        });
    }
    if interval.trim().is_empty() {
        return Err(ContactPatchError::InvalidIdentity {
            field: "interval_id",
        });
    }
    Ok(())
}

/// Refusal surface for resolved local solid contact-patch operations.
#[derive(Debug, Clone, PartialEq)]
pub enum ContactPatchError {
    /// Required identity field was blank.
    InvalidIdentity {
        /// Field name.
        field: &'static str,
    },
    /// Malformed or nonfinite numerical input.
    InvalidInput {
        /// Field name.
        field: &'static str,
    },
    /// Domain width or depth truncated the contact patch below declared limits.
    DomainTruncated {
        /// Violated domain dimension.
        dimension: &'static str,
        /// Observed ratio relative to patch half-width.
        observed_ratio: f64,
        /// Declared minimum admissible ratio.
        minimum_ratio: f64,
    },
    /// Resource cap exceeded before allocation/solving.
    BudgetExceeded {
        /// Exceeded quantity name.
        quantity: &'static str,
        /// Required count.
        required: usize,
        /// Declared cap.
        maximum: usize,
    },
    /// Elastic rung detected local von Mises stress above yield strength with refusal enabled.
    YieldRequiresPlasticRung {
        /// Peak quadrature von Mises stress [Pa].
        peak_von_mises_pa: f64,
        /// Declared uniaxial yield strength [Pa].
        yield_strength_pa: f64,
    },
    /// Requested physics capability is unavailable in this local solid lane.
    UnavailableCapability {
        /// Name of unavailable capability.
        capability: String,
    },
    /// Attempted to sum or register two indentation owners on the same region and interval.
    DuplicateIndentationOwnership {
        /// Conflicting material region.
        material_region_id: String,
        /// Conflicting interval.
        interval_id: String,
        /// Previously admitted owner.
        existing_owner: IndentationOwner,
        /// Rejected second owner.
        attempted_owner: IndentationOwner,
    },
    /// De-embedded reduced-plus-correction sum did not equal the resolved response
    /// (e.g., hostile `reduced + resolved` double indentation).
    DoubleIndentationViolation {
        /// Relative indentation discrepancy against resolved response.
        indentation_relative_error: f64,
        /// Relative storage discrepancy against resolved response.
        storage_relative_error: f64,
        /// Declared tolerance.
        tolerance: f64,
    },
    /// Incompatible units, geometry kind, or lineage identities across law/embed/solid.
    SchemaIncompatible {
        /// Stable incompatibility reason.
        reason: &'static str,
    },
    /// Cooperative cancellation requested via [`Cx`].
    Cancelled,
    /// Underlying linear elastic solid solver failure.
    LinearSolve(SolidError),
    /// Underlying small-strain elastoplastic solid solver failure.
    PlasticSolve(SmallStrainPlaneError),
}

impl core::fmt::Display for ContactPatchError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidIdentity { field } => {
                write!(f, "nonblank contact-patch identity required: {field}")
            }
            Self::InvalidInput { field } => {
                write!(f, "invalid contact-patch input: {field}")
            }
            Self::DomainTruncated {
                dimension,
                observed_ratio,
                minimum_ratio,
            } => write!(
                f,
                "contact-patch domain truncated on {dimension}: ratio {observed_ratio:.4} < minimum {minimum_ratio:.4}"
            ),
            Self::BudgetExceeded {
                quantity,
                required,
                maximum,
            } => write!(
                f,
                "contact-patch budget exceeded on {quantity}: required {required} > maximum {maximum}"
            ),
            Self::YieldRequiresPlasticRung {
                peak_von_mises_pa,
                yield_strength_pa,
            } => write!(
                f,
                "elastic contact patch exceeded yield ({peak_von_mises_pa:.3e} Pa > {yield_strength_pa:.3e} Pa); escalate to J2Elastoplastic"
            ),
            Self::UnavailableCapability { capability } => {
                write!(f, "unavailable contact-patch capability: {capability}")
            }
            Self::DuplicateIndentationOwnership {
                material_region_id,
                interval_id,
                existing_owner,
                attempted_owner,
            } => write!(
                f,
                "duplicate indentation ownership refused on ({material_region_id}, {interval_id}): existing {existing_owner:?}, attempted {attempted_owner:?}"
            ),
            Self::DoubleIndentationViolation {
                indentation_relative_error,
                storage_relative_error,
                tolerance,
            } => write!(
                f,
                "de-embedded sum violates single-indentation conservation (indent_err={indentation_relative_error:.3e}, storage_err={storage_relative_error:.3e}, tol={tolerance:.3e})"
            ),
            Self::SchemaIncompatible { reason } => {
                write!(f, "incompatible contact-patch schema: {reason}")
            }
            Self::Cancelled => write!(f, "resolved contact-patch solve cancelled"),
            Self::LinearSolve(err) => write!(f, "resolved linear solid solve failed: {err}"),
            Self::PlasticSolve(err) => write!(f, "resolved plastic solid solve failed: {err}"),
        }
    }
}

impl std::error::Error for ContactPatchError {}

/// Route a reduced [`NormalPatchRequest`] to reduced admission, resolved solid
/// escalation, or explicit unavailable-capability refusal.
#[must_use]
pub fn evaluate_escalation(request: &NormalPatchRequest) -> EscalationDecision {
    match request.evaluate_displacement_controlled() {
        Ok(receipt) => EscalationDecision::ReducedAdmitted { receipt },
        Err(NormalPatchError::OutsideApplicability {
            ratio,
            value,
            limit,
        }) => match ratio {
            "patch_to_depth" => EscalationDecision::EscalateToResolvedSolid {
                trigger: EscalationTrigger::HalfSpaceDepth { value, limit },
            },
            "patch_to_layer" => EscalationDecision::EscalateToResolvedSolid {
                trigger: EscalationTrigger::ThinLayer { value, limit },
            },
            "patch_to_radius" | "strain" => EscalationDecision::EscalateToResolvedSolid {
                trigger: EscalationTrigger::PatchCurvatureOrStrain {
                    ratio,
                    value,
                    limit,
                },
            },
            "pressure_to_yield" => EscalationDecision::EscalateToResolvedSolid {
                trigger: EscalationTrigger::YieldOnset { value, limit },
            },
            other => EscalationDecision::UnavailableCapability {
                reason: format!(
                    "reduced law refused on {other}={value:.4e} (limit {limit:.4e}), outside local quasistatic isothermal solid escalation"
                ),
            },
        },
        Err(NormalPatchError::AdhesionUnsupported {
            adhesion_energy_j_per_m2,
        }) => EscalationDecision::UnavailableCapability {
            reason: format!(
                "adhesive contact (gamma={adhesion_energy_j_per_m2:.4e} J/m^2) is outside non-adhesive local solid patch escalation"
            ),
        },
        Err(NormalPatchError::UnsupportedGeometry { geometry }) => {
            EscalationDecision::UnavailableCapability {
                reason: format!(
                    "geometry {geometry:?} requires 3-D resolved solid contact beyond 2-D plane-strain patch lane"
                ),
            }
        }
        Err(err) => EscalationDecision::InvalidRequest(err),
    }
}

/// Build the nested Q1 mesh for `[0, half_width_m] x [0, depth_m]` with an exact
/// node boundary at `x = patch_half_width_m`.
fn build_patch_mesh(domain: ResolvedDomain, patch_half_width_m: f64) -> Result<Mesh2, ContactPatchError> {
    let total_nx = domain.total_nx()?;
    let nx_patch = domain.nx_patch;
    let nx_far = domain.nx_far;
    let a = patch_half_width_m;
    let w = domain.half_width_m;
    let h = domain.depth_m;
    let split = nx_patch as f64 / total_nx as f64;
    let mesh = Mesh2::mapped_quads(total_nx, domain.ny, &|s, t| {
        let x = if nx_far == 0 {
            w * s
        } else if s <= split + 1.0e-14 {
            let local = (s / split).clamp(0.0, 1.0);
            a * local
        } else {
            let local = ((s - split) / (1.0 - split)).clamp(0.0, 1.0);
            // Smooth quadratic grading preserves exact nesting under 2x refinement.
            let stretched = 0.5 * local + 0.5 * local * local;
            a + (w - a) * stretched
        };
        // Smoothly bias depth resolution toward the loaded top surface y = H
        // when the far field is present, while staying uniform for 1-D strips.
        let y = if nx_far == 0 {
            h * t
        } else {
            let u = 1.0 - t;
            h * (1.0 - (0.65 * u + 0.35 * u * u))
        };
        [x, y]
    });
    Ok(mesh)
}

/// Solve a single resolved local solid contact-patch request under cooperative
/// [`Cx`] cancellation and explicit [`ResolvedPatchBudget`] caps.
pub fn resolve_contact_patch(
    request: &ResolvedContactPatchRequest,
    cx: &Cx<'_>,
) -> Result<ResolvedContactPatchReceipt, ContactPatchError> {
    check_cancel(cx)?;
    request.identity.validate()?;
    request.load.validate()?;
    request.constitutive.validate()?;
    request.domain.validate(request.load.patch_half_width_m())?;

    let load_steps = match &request.constitutive {
        ResolvedConstitutiveRung::LinearElastic { .. } => 1,
        ResolvedConstitutiveRung::J2Elastoplastic { load_steps, .. } => *load_steps,
        ResolvedConstitutiveRung::UnavailableCapability { capability } => {
            return Err(ContactPatchError::UnavailableCapability {
                capability: capability.clone(),
            });
        }
    };
    let total_nx = request.domain.total_nx()?;
    let (nodes, elements, dofs) = request.budget.check(total_nx, request.domain.ny, load_steps)?;
    let mesh = build_patch_mesh(request.domain, request.load.patch_half_width_m())?;
    check_cancel(cx)?;

    match &request.constitutive {
        ResolvedConstitutiveRung::LinearElastic {
            youngs_pa,
            poisson,
            yield_strength_pa,
            formulation,
            refuse_unmodeled_yield,
        } => solve_linear_elastic(
            request,
            &mesh,
            MeshStats {
                nodes,
                elements,
                dofs,
            },
            *youngs_pa,
            *poisson,
            *yield_strength_pa,
            *formulation,
            *refuse_unmodeled_yield,
            cx,
        ),
        ResolvedConstitutiveRung::J2Elastoplastic {
            youngs_pa,
            poisson,
            yield_strength_pa,
            isotropic_hardening_pa,
            kinematic_hardening_pa,
            formulation,
            load_steps,
            strain_limit,
            rotation_limit_rad,
        } => solve_j2_elastoplastic(
            request,
            &mesh,
            MeshStats {
                nodes,
                elements,
                dofs,
            },
            *youngs_pa,
            *poisson,
            *yield_strength_pa,
            *isotropic_hardening_pa,
            *kinematic_hardening_pa,
            *formulation,
            *load_steps,
            *strain_limit,
            *rotation_limit_rad,
            cx,
        ),
        ResolvedConstitutiveRung::UnavailableCapability { capability } => {
            Err(ContactPatchError::UnavailableCapability {
                capability: capability.clone(),
            })
        }
    }
}

/// Solve on the requested mesh and its 2x nested spatial refinement to expose
/// discretization error sensitivity without claiming physical validation.
pub fn resolve_contact_patch_refined(
    request: &ResolvedContactPatchRequest,
    cx: &Cx<'_>,
) -> Result<RefinedContactPatchReceipt, ContactPatchError> {
    check_cancel(cx)?;
    let mut fine_request = request.clone();
    fine_request.domain = request.domain.refined_2x()?;
    // Fail fast on fine-mesh budget before paying for the coarse solve.
    let fine_steps = match &fine_request.constitutive {
        ResolvedConstitutiveRung::LinearElastic { .. } => 1,
        ResolvedConstitutiveRung::J2Elastoplastic { load_steps, .. } => *load_steps,
        ResolvedConstitutiveRung::UnavailableCapability { capability } => {
            return Err(ContactPatchError::UnavailableCapability {
                capability: capability.clone(),
            });
        }
    };
    fine_request
        .budget
        .check(fine_request.domain.total_nx()?, fine_request.domain.ny, fine_steps)?;

    let coarse = resolve_contact_patch(request, cx)?;
    let fine = resolve_contact_patch(&fine_request, cx)?;
    let peak_indentation_delta_m = fine.peak_indentation_m - coarse.peak_indentation_m;
    let peak_indentation_relative_delta =
        peak_indentation_delta_m.abs() / fine.peak_indentation_m.abs().max(1.0e-30);
    let storage_delta_j_per_m = fine.reversible_storage_j_per_m - coarse.reversible_storage_j_per_m;
    let storage_relative_delta =
        storage_delta_j_per_m.abs() / fine.reversible_storage_j_per_m.abs().max(1.0e-30);
    let reaction_delta_n_per_m =
        (fine.support_reaction_n_per_m - coarse.support_reaction_n_per_m).abs();
    Ok(RefinedContactPatchReceipt {
        coarse,
        fine,
        peak_indentation_delta_m,
        peak_indentation_relative_delta,
        storage_delta_j_per_m,
        storage_relative_delta,
        reaction_delta_n_per_m,
    })
}

#[allow(clippy::too_many_arguments)]
fn solve_linear_elastic(
    request: &ResolvedContactPatchRequest,
    mesh: &Mesh2,
    mesh_stats: MeshStats,
    youngs_pa: f64,
    poisson: f64,
    yield_strength_pa: f64,
    formulation: Formulation,
    refuse_unmodeled_yield: bool,
    cx: &Cx<'_>,
) -> Result<ResolvedContactPatchReceipt, ContactPatchError> {
    let zero_disp = |_: f64, _: f64| [0.0, 0.0];
    let load_profile = request.load;
    let top_traction = |x: f64, _y: f64| [0.0, -load_profile.pressure_at(x)];

    let mut dirichlet: Vec<(Patch, crate::linear::VecField<'_>)> = Vec::new();
    let mut symmetry: Vec<(Patch, usize)> = vec![(Patch::Left, 0)];
    match request.domain.support {
        SubstrateSupport::BondedRigid => {
            dirichlet.push((Patch::Bottom, &zero_disp));
        }
        SubstrateSupport::FrictionlessRoller => {
            symmetry.push((Patch::Bottom, 1));
        }
        SubstrateSupport::ConfinedRoller => {
            symmetry.push((Patch::Bottom, 1));
            symmetry.push((Patch::Right, 0));
        }
    }

    let problem = LinearProblem {
        mesh,
        youngs: youngs_pa,
        poisson,
        plane: PlaneKind::Strain,
        formulation,
        body_force: None,
        dirichlet,
        traction: vec![(Patch::Top, &top_traction)],
        symmetry,
    };

    let displacement = problem
        .solve_scaled(None, &|| cx.checkpoint().is_err())
        .map_err(map_solid_error)?;
    let response = problem
        .response(&displacement, cx)
        .map_err(map_solid_error)?;

    let (discrete_half_load, half_external_work) =
        integrate_top_load_and_work(mesh, load_profile, &displacement);
    let discrete_applied_load_n_per_m = 2.0 * discrete_half_load;
    let external_work_j_per_m = 2.0 * half_external_work;

    let bottom_nodes = mesh.patch_nodes(Patch::Bottom);
    let half_support_reaction_y: f64 = response
        .support_reactions_n_m
        .iter()
        .filter(|&&(dof, _)| dof % 2 == 1 && bottom_nodes.binary_search(&(dof / 2)).is_ok())
        .map(|&(_, fy)| fy)
        .sum();
    let support_reaction_n_per_m = 2.0 * half_support_reaction_y;
    let reaction_balance_error_n_per_m =
        (support_reaction_n_per_m - discrete_applied_load_n_per_m).abs();

    let reversible_storage_j_per_m = 2.0 * response.stored_energy_j_m;
    // Clapeyron's theorem for linear elasticity: 0.5 * W_ext == U_stored.
    let energy_balance_residual_j_per_m =
        (0.5 * external_work_j_per_m - reversible_storage_j_per_m).abs();

    let peak_indentation_m =
        measure_peak_patch_indentation(mesh, &displacement, load_profile.patch_half_width_m());
    let applied_line_load_n_per_m = load_profile.exact_line_load_n_per_m();
    let work_equivalent_indentation_m =
        2.0 * reversible_storage_j_per_m / discrete_applied_load_n_per_m.max(1.0e-30);

    let peak_von_mises_pa = response
        .quadrature
        .iter()
        .map(|qp| von_mises_voigt(&qp.stress_pa))
        .fold(0.0_f64, f64::max);
    let yield_ratio = peak_von_mises_pa / yield_strength_pa;
    let yield_onset_detected = peak_von_mises_pa > yield_strength_pa;
    if yield_onset_detected && refuse_unmodeled_yield {
        return Err(ContactPatchError::YieldRequiresPlasticRung {
            peak_von_mises_pa,
            yield_strength_pa,
        });
    }

    let truncation = compute_truncation_metrics(
        mesh,
        &displacement,
        request.domain,
        load_profile.patch_half_width_m(),
        peak_indentation_m,
    );

    let mut receipt = ResolvedContactPatchReceipt {
        schema_id: CONTACT_PATCH_SCHEMA_ID,
        units: CONTACT_PATCH_LINE_UNITS,
        request_id: request.request_id(),
        receipt_id: request.request_id(),
        identity: request.identity.clone(),
        authority: ResolvedPatchAuthority::NumericalOnly,
        applied_line_load_n_per_m,
        discrete_applied_load_n_per_m,
        support_reaction_n_per_m,
        reaction_balance_error_n_per_m,
        peak_indentation_m,
        work_equivalent_indentation_m,
        external_work_j_per_m,
        reversible_storage_j_per_m,
        irreversible_work_j_per_m: 0.0,
        numerical_dissipation_j_per_m: 0.0,
        energy_balance_residual_j_per_m,
        peak_von_mises_pa,
        yield_ratio,
        yield_onset_detected,
        yielding_quadrature_points: 0,
        max_equivalent_plastic_strain: 0.0,
        truncation,
        mesh_stats,
        no_claims: vec![
            "numerical continuum refinement does not confer physical validation",
            "small-strain 2-D plane-strain elasticity; adhesion, finite strain, and thermal rate effects are unmodeled",
        ],
    };
    receipt.receipt_id = hash_receipt(&receipt);
    Ok(receipt)
}

#[allow(clippy::too_many_arguments)]
fn solve_j2_elastoplastic(
    request: &ResolvedContactPatchRequest,
    mesh: &Mesh2,
    mesh_stats: MeshStats,
    youngs_pa: f64,
    poisson: f64,
    yield_strength_pa: f64,
    isotropic_hardening_pa: f64,
    kinematic_hardening_pa: f64,
    formulation: Formulation,
    load_steps: usize,
    strain_limit: f64,
    rotation_limit_rad: f64,
    cx: &Cx<'_>,
) -> Result<ResolvedContactPatchReceipt, ContactPatchError> {
    let elastic = IsotropicElastic::new(youngs_pa, poisson, strain_limit).map_err(|_| {
        ContactPatchError::InvalidInput {
            field: "j2_elastic_card",
        }
    })?;
    let j2 = J2Plasticity::new_mixed(
        elastic,
        yield_strength_pa,
        isotropic_hardening_pa,
        kinematic_hardening_pa,
    )
    .map_err(|_| ContactPatchError::InvalidInput {
        field: "j2_plasticity_card",
    })?;

    // Build consistent nodal dead loads on Patch::Top for unit reference thickness (1.0 m).
    let (nodal_forces_n, discrete_half_load) =
        assemble_top_nodal_forces(mesh, request.load);
    let prescribed_m = build_plane_supports(mesh, request.domain.support);

    let budget = PlaneAssemblyBudget {
        maximum_nodes: request.budget.max_nodes,
        maximum_elements: request.budget.max_elements,
        maximum_quadrature_points: request.budget.max_elements.saturating_mul(4),
        maximum_free_dofs: request.budget.max_dofs,
        maximum_tangent_entries: request.budget.max_elements.saturating_mul(64),
        maximum_load_steps: request.budget.max_load_steps,
        minimum_scaled_jacobian: 1.0e-12,
    };
    let reduction = ReductionConfig {
        max_iterations: 40,
        stress_tolerance_pa: 1.0e-11 * youngs_pa.max(1.0),
        strain_limit,
    };

    // Step through uniform load factors 1/N ..= 1.0 while accumulating exact
    // quadrature energetic storage, physical plastic dissipation, and backward-Euler loss.
    let quad_areas = collect_quadrature_areas(mesh);
    let mut prev_disp_flat = vec![0.0_f64; 2 * mesh.node_count()];
    let mut prev_states: Option<Vec<ReducedState<J2State>>> = None;
    let mut prev_strains: Vec<Voigt> = vec![[0.0; 6]; quad_areas.len()];
    let mut prev_j2_states: Vec<J2State> = vec![j2.initial_state(); quad_areas.len()];
    let mut cumulative_physical_dissipation_half = 0.0_f64;
    let mut cumulative_numerical_loss_half = 0.0_f64;
    let mut cumulative_external_work_half = 0.0_f64;
    let mut final_storage_half = 0.0_f64;
    let mut last_solution = None;

    let energy_tol = EnergyTolerances {
        energy_j_m3: 1.0e-6 * yield_strength_pa.max(1.0),
        yield_pa: 1.0e-6 * yield_strength_pa.max(1.0),
    };

    for step_idx in 1..=load_steps {
        check_cancel(cx)?;
        let factor = step_idx as f64 / load_steps as f64;
        let load_path = [factor];
        let problem = SmallStrainPlaneProblem {
            mesh,
            laws: SmallStrainLawField::Uniform(&j2),
            plane: PlaneKind::Strain,
            formulation,
            thickness_m: 1.0,
            reduction,
            rotation_limit_rad,
            prescribed_m: &prescribed_m,
            nodal_forces_n: &nodal_forces_n,
            load_path: &load_path,
            budget,
            settings: IncrementSettings::default(),
        };
        let sol = match &prev_states {
            None => problem.solve(cx),
            Some(states) => problem.solve_from(&prev_disp_flat, states, cx),
        }
        .map_err(map_plastic_error)?;

        // Endpoint external incremental work: sum_dof (factor * f_dof) * (u_new - u_old).
        let mut step_ext_work = 0.0;
        for &(dof, f_ref) in &nodal_forces_n {
            let u_new = sol.displacement_m[dof / 2][dof % 2];
            let du = u_new - prev_disp_flat[dof];
            step_ext_work += (factor * f_ref) * du;
        }
        cumulative_external_work_half += step_ext_work;

        let mut storage_now = 0.0;
        for (idx, (&area, qstate)) in quad_areas
            .iter()
            .zip(sol.quadrature_states.iter())
            .enumerate()
        {
            let inc = j2
                .advance_with_energy(
                    &prev_strains[idx],
                    &prev_j2_states[idx],
                    &qstate.strain,
                    energy_tol,
                )
                .map_err(|_| ContactPatchError::InvalidInput {
                    field: "j2_energy_increment",
                })?;
            storage_now += area * inc.energy.final_state.total_j_m3();
            cumulative_physical_dissipation_half += area * inc.energy.physical_dissipation_j_m3;
            cumulative_numerical_loss_half += area * inc.energy.numerical_dissipation_j_m3;
            prev_strains[idx] = qstate.strain;
            prev_j2_states[idx] = qstate.history.clone();
        }
        final_storage_half = storage_now;
        for (node, u) in sol.displacement_m.iter().enumerate() {
            prev_disp_flat[2 * node] = u[0];
            prev_disp_flat[2 * node + 1] = u[1];
        }
        prev_states = Some(sol.quadrature_states.clone());
        last_solution = Some(sol);
    }

    let sol = last_solution.ok_or(ContactPatchError::InvalidInput {
        field: "load_steps",
    })?;

    // Compute exact support reaction on Patch::Bottom from internal forces of the final equilibrium.
    let final_load_path = [1.0];
    let final_problem = SmallStrainPlaneProblem {
        mesh,
        laws: SmallStrainLawField::Uniform(&j2),
        plane: PlaneKind::Strain,
        formulation,
        thickness_m: 1.0,
        reduction,
        rotation_limit_rad,
        prescribed_m: &prescribed_m,
        nodal_forces_n: &nodal_forces_n,
        load_path: &final_load_path,
        budget,
        settings: IncrementSettings::default(),
    };
    let bottom_nodes = mesh.patch_nodes(Patch::Bottom);
    let internal_forces = final_problem
        .internal_force(&prev_disp_flat, &sol.quadrature_states, cx)
        .map_err(map_plastic_error)?;
    let half_support_reaction_y: f64 = bottom_nodes
        .iter()
        .map(|&n| internal_forces[2 * n + 1])
        .sum();
    let discrete_applied_load_n_per_m = 2.0 * discrete_half_load;
    let support_reaction_n_per_m = 2.0 * half_support_reaction_y;
    let reaction_balance_error_n_per_m =
        (support_reaction_n_per_m - discrete_applied_load_n_per_m).abs();

    let external_work_j_per_m = 2.0 * cumulative_external_work_half;
    let reversible_storage_j_per_m = 2.0 * final_storage_half;
    let irreversible_work_j_per_m = 2.0 * cumulative_physical_dissipation_half;
    let numerical_dissipation_j_per_m = 2.0 * cumulative_numerical_loss_half;
    let energy_balance_residual_j_per_m = (external_work_j_per_m
        - (reversible_storage_j_per_m
            + irreversible_work_j_per_m
            + numerical_dissipation_j_per_m))
        .abs();

    let peak_indentation_m = measure_peak_patch_indentation(
        mesh,
        &sol.displacement_m,
        request.load.patch_half_width_m(),
    );
    let applied_line_load_n_per_m = request.load.exact_line_load_n_per_m();
    let work_equivalent_indentation_m =
        external_work_j_per_m / discrete_applied_load_n_per_m.max(1.0e-30);

    let peak_von_mises_pa = sol
        .quadrature_stress_pa
        .iter()
        .map(von_mises_voigt)
        .fold(0.0_f64, f64::max);
    let yield_ratio = peak_von_mises_pa / yield_strength_pa;
    let yielding_quadrature_points = sol
        .quadrature_states
        .iter()
        .filter(|q| q.history.alpha > 0.0)
        .count();
    let max_equivalent_plastic_strain = sol
        .quadrature_states
        .iter()
        .map(|q| q.history.alpha)
        .fold(0.0_f64, f64::max);
    let yield_onset_detected =
        yielding_quadrature_points > 0 || peak_von_mises_pa > yield_strength_pa;

    let truncation = compute_truncation_metrics(
        mesh,
        &sol.displacement_m,
        request.domain,
        request.load.patch_half_width_m(),
        peak_indentation_m,
    );

    let mut receipt = ResolvedContactPatchReceipt {
        schema_id: CONTACT_PATCH_SCHEMA_ID,
        units: CONTACT_PATCH_LINE_UNITS,
        request_id: request.request_id(),
        receipt_id: request.request_id(),
        identity: request.identity.clone(),
        authority: ResolvedPatchAuthority::NumericalOnly,
        applied_line_load_n_per_m,
        discrete_applied_load_n_per_m,
        support_reaction_n_per_m,
        reaction_balance_error_n_per_m,
        peak_indentation_m,
        work_equivalent_indentation_m,
        external_work_j_per_m,
        reversible_storage_j_per_m,
        irreversible_work_j_per_m,
        numerical_dissipation_j_per_m,
        energy_balance_residual_j_per_m,
        peak_von_mises_pa,
        yield_ratio,
        yield_onset_detected,
        yielding_quadrature_points,
        max_equivalent_plastic_strain,
        truncation,
        mesh_stats,
        no_claims: vec![
            "numerical continuum refinement does not confer physical validation",
            "small-strain 2-D plane-strain J2 linear-hardening plasticity; thermal softening, rate sensitivity, and surface adhesion remain unmodeled",
        ],
    };
    receipt.receipt_id = hash_receipt(&receipt);
    Ok(receipt)
}

fn integrate_top_load_and_work(
    mesh: &Mesh2,
    load: PatchLoadProfile,
    displacement: &[[f64; 2]],
) -> (f64, f64) {
    let mut half_load = 0.0;
    let mut half_work = 0.0;
    let g = 0.5 / 3.0_f64.sqrt();
    if let Some(edges) = mesh.patch_edges(Patch::Top) {
        for &(a, b) in edges {
            let (pa, pb) = (mesh.nodes[a], mesh.nodes[b]);
            let len = (pb[0] - pa[0]).hypot(pb[1] - pa[1]);
            let w = 0.5 * len;
            for s in [0.5 - g, 0.5 + g] {
                let x = pa[0] + s * (pb[0] - pa[0]);
                let p = load.pressure_at(x);
                let uy = (1.0 - s) * displacement[a][1] + s * displacement[b][1];
                half_load += w * p;
                half_work += w * p * (-uy);
            }
        }
    }
    (half_load, half_work)
}

fn assemble_top_nodal_forces(mesh: &Mesh2, load: PatchLoadProfile) -> (Vec<(usize, f64)>, f64) {
    let mut by_dof: BTreeMap<usize, f64> = BTreeMap::new();
    let mut half_load = 0.0;
    let g = 0.5 / 3.0_f64.sqrt();
    if let Some(edges) = mesh.patch_edges(Patch::Top) {
        for &(a, b) in edges {
            let (pa, pb) = (mesh.nodes[a], mesh.nodes[b]);
            let len = (pb[0] - pa[0]).hypot(pb[1] - pa[1]);
            let w = 0.5 * len;
            for s in [0.5 - g, 0.5 + g] {
                let x = pa[0] + s * (pb[0] - pa[0]);
                let p = load.pressure_at(x);
                half_load += w * p;
                if p != 0.0 {
                    *by_dof.entry(2 * a + 1).or_insert(0.0) -= w * (1.0 - s) * p;
                    *by_dof.entry(2 * b + 1).or_insert(0.0) -= w * s * p;
                }
            }
        }
    }
    (by_dof.into_iter().collect(), half_load)
}

fn build_plane_supports(mesh: &Mesh2, support: SubstrateSupport) -> Vec<(usize, f64)> {
    let mut fixed: BTreeMap<usize, f64> = BTreeMap::new();
    for node in mesh.patch_nodes(Patch::Left) {
        fixed.insert(2 * node, 0.0);
    }
    match support {
        SubstrateSupport::BondedRigid => {
            for node in mesh.patch_nodes(Patch::Bottom) {
                fixed.insert(2 * node, 0.0);
                fixed.insert(2 * node + 1, 0.0);
            }
        }
        SubstrateSupport::FrictionlessRoller => {
            for node in mesh.patch_nodes(Patch::Bottom) {
                fixed.insert(2 * node + 1, 0.0);
            }
        }
        SubstrateSupport::ConfinedRoller => {
            for node in mesh.patch_nodes(Patch::Bottom) {
                fixed.insert(2 * node + 1, 0.0);
            }
            for node in mesh.patch_nodes(Patch::Right) {
                fixed.insert(2 * node, 0.0);
            }
        }
    }
    fixed.into_iter().collect()
}

fn collect_quadrature_areas(mesh: &Mesh2) -> Vec<f64> {
    let mut areas = Vec::with_capacity(mesh.elems.len() * 4);
    for conn in &mesh.elems {
        for (xi, eta, w) in quad_points(conn.len()) {
            let (_, _, det_j) = shapes_at(&mesh.nodes, conn, xi, eta);
            areas.push(w * det_j);
        }
    }
    areas
}

fn measure_peak_patch_indentation(
    mesh: &Mesh2,
    displacement: &[[f64; 2]],
    patch_half_width_m: f64,
) -> f64 {
    let tol = 1.0e-12 * patch_half_width_m.max(1.0);
    mesh.patch_nodes(Patch::Top)
        .into_iter()
        .filter(|&node| mesh.nodes[node][0] <= patch_half_width_m + tol)
        .map(|node| -displacement[node][1])
        .fold(0.0_f64, f64::max)
}

fn compute_truncation_metrics(
    mesh: &Mesh2,
    displacement: &[[f64; 2]],
    domain: ResolvedDomain,
    patch_half_width_m: f64,
    peak_indentation_m: f64,
) -> TruncationMetrics {
    let far_disp = mesh
        .patch_nodes(Patch::Right)
        .into_iter()
        .map(|node| displacement[node][0].hypot(displacement[node][1]))
        .fold(0.0_f64, f64::max);
    TruncationMetrics {
        width_to_patch: domain.half_width_m / patch_half_width_m,
        depth_to_patch: domain.depth_m / patch_half_width_m,
        far_edge_displacement_ratio: far_disp / peak_indentation_m.abs().max(1.0e-30),
    }
}

fn von_mises_voigt(stress: &Voigt) -> f64 {
    let sxx = stress[0];
    let syy = stress[1];
    let szz = stress[2];
    let sxy = stress[3];
    let syz = stress[4];
    let szx = stress[5];
    let d1 = sxx - syy;
    let d2 = syy - szz;
    let d3 = szz - sxx;
    (0.5 * (d1 * d1 + d2 * d2 + d3 * d3) + 3.0 * (sxy * sxy + syz * syz + szx * szx))
        .max(0.0)
        .sqrt()
}

fn hash_str(h: &mut DomainHasher, value: &str) {
    hash_u64(h, value.len() as u64);
    h.update(value.as_bytes());
}

fn hash_u64(h: &mut DomainHasher, value: u64) {
    h.update(&value.to_le_bytes());
}

fn hash_f64(h: &mut DomainHasher, value: f64) {
    let normalized = if value == 0.0 { 0.0 } else { value };
    h.update(&normalized.to_bits().to_le_bytes());
}

fn hash_receipt(receipt: &ResolvedContactPatchReceipt) -> ContentHash {
    let mut h = DomainHasher::new(RECEIPT_DOMAIN);
    hash_str(&mut h, receipt.schema_id);
    hash_str(&mut h, receipt.units);
    h.update(receipt.request_id.as_bytes());
    receipt.identity.hash_into(&mut h);
    hash_f64(&mut h, receipt.applied_line_load_n_per_m);
    hash_f64(&mut h, receipt.discrete_applied_load_n_per_m);
    hash_f64(&mut h, receipt.support_reaction_n_per_m);
    hash_f64(&mut h, receipt.peak_indentation_m);
    hash_f64(&mut h, receipt.work_equivalent_indentation_m);
    hash_f64(&mut h, receipt.external_work_j_per_m);
    hash_f64(&mut h, receipt.reversible_storage_j_per_m);
    hash_f64(&mut h, receipt.irreversible_work_j_per_m);
    hash_f64(&mut h, receipt.numerical_dissipation_j_per_m);
    hash_f64(&mut h, receipt.peak_von_mises_pa);
    hash_u64(&mut h, receipt.yielding_quadrature_points as u64);
    hash_f64(&mut h, receipt.max_equivalent_plastic_strain);
    hash_u64(&mut h, receipt.mesh_stats.nodes as u64);
    hash_u64(&mut h, receipt.mesh_stats.elements as u64);
    h.finalize()
}

fn check_cancel(cx: &Cx<'_>) -> Result<(), ContactPatchError> {
    cx.checkpoint().map_err(|_| ContactPatchError::Cancelled)
}

fn map_solid_error(err: SolidError) -> ContactPatchError {
    match err {
        SolidError::Cancelled => ContactPatchError::Cancelled,
        other => ContactPatchError::LinearSolve(other),
    }
}

fn map_plastic_error(err: SmallStrainPlaneError) -> ContactPatchError {
    match err {
        SmallStrainPlaneError::Cancelled => ContactPatchError::Cancelled,
        other => ContactPatchError::PlasticSolve(other),
    }
}
