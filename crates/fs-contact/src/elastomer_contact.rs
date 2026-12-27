//! Source-bound compliant elastomer contact and ordered rubber-interface owners
//! (`frankensim-7sga6.3.12` / P12).
//!
//! Useful elastomer seals, pads, and mounts require both a sourced bulk
//! viscoelastic compound and an explicitly bound ordered interface law — never
//! a universal rubber friction coefficient inferred from a compound name.
//!
//! This L3 module composes existing FrankenSim physics and provenance owners
//! without inventing a second database or duplicating constitutive laws:
//!
//! - [`CompliantElastomerPad`]: wraps a sourced bulk elastomer
//!   [`fs_material::visco::source::ResolvedPronyReference`] /
//!   [`fs_material::visco::source::PronyReferenceCoupon`] in a unilateral
//!   non-penetration contact solver (`gap >= 0`, `F_n >= 0`, `F_n * gap = 0`)
//!   verified through [`crate::sustained::linearize`]. Handles approach,
//!   compressive loading, hold relaxation, exact viscoelastic lift-off when
//!   internal dashpot relaxation causes compressive force to hit zero during
//!   unloading, and stress-free viscoelastic recovery after separation.
//!   Tangential friction is refused unless backed by an explicitly bound
//!   ordered [`fs_matdb::InterfaceSystemCard`].
//! - [`OrderedViscoShearInterface`]: binds an ordered temperature-shifted
//!   Prony viscoelastic shear interface card (e.g.
//!   `rouleau-2015-self-adhesive-rubber-shear-interface`), enforcing exact
//!   ordered `surface_a` -> `surface_b` texture identity, WLF temperature shift
//!   validity bounds (`log10 a_T(T) = -C1 (T - T_r) / (C2 + T - T_r)`), and
//!   exact energy-conserving shear displacement/force stepping via
//!   [`fs_material::visco::GeneralizedMaxwell`] and
//!   [`fs_material::visco::StressControlledMaxwell`].
//! - [`OrderedRestitutionImpactInterface`]: binds an ordered normal-impact
//!   restitution interface card (e.g.
//!   `sandeep-2020-glass-rubber-air-impact-interface`), enforcing exact ordered
//!   counterface identity and typed velocity/grain-diameter validity bounds,
//!   and routing directly into [`crate::impact::solve_normal_impact`].
//! - [`ElastomerContactPadComponent`] (`#[cfg(feature = "component")]`):
//!   exposes the unilateral viscoelastic elastomer contact pad as a zero-alloc
//!   frozen `fs-ports::Component` v1 using [`fs_material::visco::PronyRamp`]
//!   and exact energy-conserving Sherman--Morrison implicit midpoint free
//!   recovery.

#![forbid(unsafe_code)]

use core::fmt;

use fs_blake3::{ContentHash, DomainHasher};
use fs_matdb::{
    InterfaceSystemCard, InterpolationPolicy, MatDbError, MaterialAnswer, PropertyKey,
    PropertyValue, QueryPoint, SelectionPolicy,
};
use fs_material::state_point::{
    MaterialPropertySelection, MaterialStatePointError, ScalarAdmissibility,
    ScalarPropertyRequirement, resolve_interface_state_point,
};
use fs_material::visco::source::{
    PronyReferenceCoupon, PronyReferenceError, PronyReferenceResponse, ResolvedPronyReference,
};
use fs_material::visco::stress_control::StressControlledMaxwell;
use fs_material::visco::{GeneralizedMaxwell, PronyState, ViscoError};
use fs_math::det;
use fs_qty::{Dims, Temperature};

use crate::impact::{NormalImpactError, NormalImpactInput, NormalImpactResult, solve_normal_impact};
use crate::sustained::{ContactLawError, ContactPoint, NaturalMapScales, linearize};

/// SI dimensions of linear stiffness `[N/m] = [kg/s^2]`.
const STIFFNESS_DIMS: Dims = Dims([0, 1, -2, 0, 0, 0]);
/// SI dimensions of time `[s]`.
const TIME_DIMS: Dims = Dims([0, 0, 1, 0, 0, 0]);
/// Maximum number of Prony branches supported on a viscoelastic interface card.
pub const MAX_INTERFACE_PRONY_BRANCHES: usize = 64;
/// Canonical kinetic friction coefficient property name on ordered interface cards.
pub const KINETIC_FRICTION_PROPERTY: &str = "kinetic-friction-coefficient";
/// Canonical normal coefficient-of-restitution property name on ordered interface cards.
pub const RESTITUTION_PROPERTY: &str = "coefficient-of-restitution";

/// Typed refusals for sourced elastomer contact and ordered rubber interfaces.
#[derive(Debug)]
pub enum ElastomerContactError {
    /// Underlying `fs-matdb` claim query, domain, or receipt error.
    MatDb(MatDbError),
    /// Underlying `fs-material` interface state-point error.
    MaterialState(MaterialStatePointError),
    /// Underlying `fs-material` Prony reference resolution or stepping error.
    PronyReference(PronyReferenceError),
    /// Underlying `fs-material` viscoelastic kernel error.
    Visco(ViscoError),
    /// Underlying `fs-contact` sustained-contact complementarity error.
    SustainedLaw(ContactLawError),
    /// Underlying `fs-contact` normal-impact restitution error.
    Impact(NormalImpactError),
    /// Ordered interface `surface_a` or `surface_b` does not match the caller's
    /// declared counterface identity (including reversed `A <-> B` ordering).
    CounterfaceMismatch {
        /// Role that disagreed (`"surface_a"` or `"surface_b"`).
        role: &'static str,
        /// Expected texture frame ID.
        expected: String,
        /// Observed texture frame ID on the card.
        observed: String,
    },
    /// Interface medium / environment did not match the declared contact medium.
    MediumMismatch {
        /// Expected medium token.
        expected: String,
        /// Observed medium token on the card.
        observed: String,
    },
    /// Tangential sliding or friction was requested without an explicitly bound
    /// ordered interface friction law.
    MissingTangentialInterfaceLaw,
    /// Temperature lies outside the card's declared WLF shift domain or hits the
    /// WLF singularity `C2 + (T - T_r) <= 0`.
    TemperatureOutOfShiftDomain {
        /// Requested temperature [K].
        temperature_k: f64,
        /// Card's lower shift bound [K].
        min_k: f64,
        /// Card's upper shift bound [K].
        max_k: f64,
    },
    /// Query point velocity disagreed with the mechanical impact approach speed.
    ImpactSpeedMismatch {
        /// Velocity coordinate in the interface query [m/s].
        query_speed_m_per_s: f64,
        /// Physical approach speed supplied to impact solver [m/s].
        approach_speed_m_per_s: f64,
    },
    /// Invalid geometry, kinematics, card schema, or unrepresentable response.
    Invalid(&'static str),
}

impl fmt::Display for ElastomerContactError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MatDb(err) => write!(f, "elastomer contact matdb error: {err}"),
            Self::MaterialState(err) => write!(f, "elastomer contact interface state error: {err}"),
            Self::PronyReference(err) => write!(f, "elastomer bulk Prony error: {err}"),
            Self::Visco(err) => write!(f, "elastomer viscoelastic law error: {err}"),
            Self::SustainedLaw(err) => write!(f, "elastomer complementarity law error: {err}"),
            Self::Impact(err) => write!(f, "elastomer normal impact error: {err}"),
            Self::CounterfaceMismatch {
                role,
                expected,
                observed,
            } => write!(
                f,
                "ordered interface {role} mismatch: expected '{expected}', observed '{observed}'"
            ),
            Self::MediumMismatch { expected, observed } => write!(
                f,
                "ordered interface medium mismatch: expected '{expected}', observed '{observed}'"
            ),
            Self::MissingTangentialInterfaceLaw => write!(
                f,
                "tangential slip requested without a bound ordered interface friction law; universal rubber friction is refused"
            ),
            Self::TemperatureOutOfShiftDomain {
                temperature_k,
                min_k,
                max_k,
            } => write!(
                f,
                "temperature {temperature_k} K is outside the WLF shift validity band [{min_k}, {max_k}] K"
            ),
            Self::ImpactSpeedMismatch {
                query_speed_m_per_s,
                approach_speed_m_per_s,
            } => write!(
                f,
                "impact velocity mismatch: query has {query_speed_m_per_s} m/s vs physical approach {approach_speed_m_per_s} m/s"
            ),
            Self::Invalid(msg) => write!(f, "elastomer contact invalid input: {msg}"),
        }
    }
}

impl std::error::Error for ElastomerContactError {}

impl From<MatDbError> for ElastomerContactError {
    fn from(value: MatDbError) -> Self {
        Self::MatDb(value)
    }
}

impl From<MaterialStatePointError> for ElastomerContactError {
    fn from(value: MaterialStatePointError) -> Self {
        Self::MaterialState(value)
    }
}

impl From<PronyReferenceError> for ElastomerContactError {
    fn from(value: PronyReferenceError) -> Self {
        Self::PronyReference(value)
    }
}

impl From<ViscoError> for ElastomerContactError {
    fn from(value: ViscoError) -> Self {
        Self::Visco(value)
    }
}

impl From<ContactLawError> for ElastomerContactError {
    fn from(value: ContactLawError) -> Self {
        Self::SustainedLaw(value)
    }
}

impl From<NormalImpactError> for ElastomerContactError {
    fn from(value: NormalImpactError) -> Self {
        Self::Impact(value)
    }
}

fn require(ok: bool, msg: &'static str) -> Result<(), ElastomerContactError> {
    if ok {
        Ok(())
    } else {
        Err(ElastomerContactError::Invalid(msg))
    }
}

fn check_ordered_surfaces(
    card: &InterfaceSystemCard,
    expected_surface_a_texture: &str,
    expected_surface_b_texture: &str,
    expected_medium: &str,
) -> Result<(), ElastomerContactError> {
    require(
        !expected_surface_a_texture.is_empty() && !expected_surface_b_texture.is_empty(),
        "ordered surface texture frame ids must be nonempty",
    )?;
    if card.surface_a().texture_frame != expected_surface_a_texture {
        return Err(ElastomerContactError::CounterfaceMismatch {
            role: "surface_a",
            expected: expected_surface_a_texture.to_owned(),
            observed: card.surface_a().texture_frame.clone(),
        });
    }
    if card.surface_b().texture_frame != expected_surface_b_texture {
        return Err(ElastomerContactError::CounterfaceMismatch {
            role: "surface_b",
            expected: expected_surface_b_texture.to_owned(),
            observed: card.surface_b().texture_frame.clone(),
        });
    }
    if card.medium() != expected_medium {
        return Err(ElastomerContactError::MediumMismatch {
            expected: expected_medium.to_owned(),
            observed: card.medium().to_owned(),
        });
    }
    Ok(())
}

fn hash_f64(h: &mut DomainHasher, value: f64) {
    h.update(&value.to_bits().to_le_bytes());
}

fn hash_str(h: &mut DomainHasher, value: &str) {
    h.update(&(value.len() as u64).to_le_bytes());
    h.update(value.as_bytes());
}

// ============================================================================
// 1. Unilateral compliant elastomer pad contact (bulk P09 + optional ordered interface)
// ============================================================================

/// Explicit interface law attached to a [`CompliantElastomerPad`].
///
/// Tangential friction is never inferred from a bulk compound name.
#[derive(Clone, Debug, PartialEq)]
pub enum ElastomerContactInterfaceBinding {
    /// Normal unilateral non-penetration contact only; any nonzero tangential
    /// slip request is refused with [`ElastomerContactError::MissingTangentialInterfaceLaw`].
    FrictionlessNormal,
    /// Explicitly bound ordered Coulomb friction law resolved from an immutable
    /// [`InterfaceSystemCard`].
    OrderedCoulombInterface {
        /// Content identity of the ordered interface card.
        card_identity: ContentHash,
        /// Ordered surface A texture frame identity.
        surface_a_texture: String,
        /// Ordered surface B texture frame identity.
        surface_b_texture: String,
        /// Declared medium / environment token.
        medium: String,
        /// Source-resolved dimensionless kinetic friction coefficient `>= 0`.
        friction_coefficient: f64,
        /// Verified receipt content identity of the resolved friction claim.
        receipt_hash: ContentHash,
    },
}

impl ElastomerContactInterfaceBinding {
    /// Resolve an ordered Coulomb friction law directly from an immutable
    /// [`InterfaceSystemCard`], strictly enforcing ordered surface identities
    /// and declared medium/environment.
    pub fn resolve_ordered_coulomb(
        card: &InterfaceSystemCard,
        expected_surface_a_texture: &str,
        expected_surface_b_texture: &str,
        expected_medium: &str,
        point: &QueryPoint,
        selection: MaterialPropertySelection,
    ) -> Result<Self, ElastomerContactError> {
        check_ordered_surfaces(
            card,
            expected_surface_a_texture,
            expected_surface_b_texture,
            expected_medium,
        )?;
        let req = ScalarPropertyRequirement::try_new(
            KINETIC_FRICTION_PROPERTY,
            Dims::NONE,
            ScalarAdmissibility::NonNegative,
        )?;
        let resolved =
            resolve_interface_state_point(card, point, core::slice::from_ref(&req), selection)?;
        let prop = resolved
            .property(KINETIC_FRICTION_PROPERTY)
            .ok_or(ElastomerContactError::Invalid(
                "resolved interface state missing kinetic-friction-coefficient",
            ))?;
        let mu = prop.value_si();
        require(mu.is_finite() && mu >= 0.0, "nonnegative finite friction required")?;
        Ok(Self::OrderedCoulombInterface {
            card_identity: card.content_hash(),
            surface_a_texture: expected_surface_a_texture.to_owned(),
            surface_b_texture: expected_surface_b_texture.to_owned(),
            medium: expected_medium.to_owned(),
            friction_coefficient: mu,
            receipt_hash: prop.answer().receipt.content_hash(),
        })
    }

    /// Bound friction coefficient (`0.0` for frictionless normal contact).
    #[must_use]
    pub const fn friction_coefficient(&self) -> f64 {
        match self {
            Self::FrictionlessNormal => 0.0,
            Self::OrderedCoulombInterface {
                friction_coefficient,
                ..
            } => *friction_coefficient,
        }
    }
}

/// Complete kinematic, force, complementarity, and thermodynamic result of one
/// [`CompliantElastomerPad`] step.
#[derive(Clone, Debug, PartialEq)]
pub struct ElastomerPadStepResult {
    /// Total elapsed time at step end [s].
    pub elapsed_s: f64,
    /// Prescribed rigid platen downward displacement at step end [m].
    pub platen_displacement_m: f64,
    /// Elastomer pad top-surface downward compression displacement at step end [m].
    pub pad_compression_m: f64,
    /// Non-penetration separation gap `pad_compression_m - platen_displacement_m >= 0` [m].
    pub gap_m: f64,
    /// Compressive normal contact force `>= 0` [N].
    pub normal_force_n: f64,
    /// Tangential friction force vector `[Fx, Fy]` opposing slip [N].
    pub tangential_force_n: [f64; 2],
    /// Whether unilateral contact is active (`gap_m == 0`) at step end.
    pub contact_active: bool,
    /// Whether viscoelastic lift-off (`F_n -> 0`, gap opening) occurred during this step.
    pub lift_off_occurred: bool,
    /// Exact lift-off time [s] if separation occurred inside this step.
    pub lift_off_time_s: Option<f64>,
    /// Remaining positive pad compression [m] at the lift-off instant.
    pub lift_off_compression_m: Option<f64>,
    /// Whether re-contact occurred from a previously detached state inside this step.
    pub recontact_occurred: bool,
    /// Exact re-contact time [s] if contact resumed inside this step.
    pub recontact_time_s: Option<f64>,
    /// Bulk Helmholtz stored elastic energy at step end [J].
    pub stored_energy_j: f64,
    /// Cumulative bulk mechanical work done on the elastomer [J].
    pub bulk_work_j: f64,
    /// Cumulative bulk Prony viscous dissipation [J] (`>= 0`, non-decreasing).
    pub bulk_dissipated_energy_j: f64,
    /// Incremental bulk viscous dissipation over this step [J] (`>= 0`).
    pub incremental_bulk_dissipated_j: f64,
    /// Cumulative tangential interface frictional dissipation [J] (`>= 0`).
    pub tangential_dissipated_energy_j: f64,
    /// Incremental tangential frictional dissipation over this step [J] (`>= 0`).
    pub incremental_tangential_dissipated_j: f64,
    /// Bulk First-Law balance residual `bulk_work_j - stored_energy_j - bulk_dissipated_energy_j` [J].
    pub bulk_energy_balance_residual_j: f64,
    /// Endpoint normal complementarity residual from [`crate::sustained::linearize`] [N].
    pub normal_complementarity_residual_n: f64,
    /// Maximum tangential Coulomb complementarity residual from [`crate::sustained::linearize`] [N].
    pub tangential_complementarity_residual_n: f64,
    /// Content hash chaining bulk provenance, interface binding, and step state.
    pub step_identity: ContentHash,
}

/// Unilateral compliant elastomer pad contact owner backed by a sourced bulk
/// [`ResolvedPronyReference`] and an explicit [`ElastomerContactInterfaceBinding`].
#[derive(Clone, Debug)]
pub struct CompliantElastomerPad {
    reference: ResolvedPronyReference,
    coupon: PronyReferenceCoupon,
    binding: ElastomerContactInterfaceBinding,
    thickness_m: f64,
    area_m2: f64,
    platen_displacement_m: f64,
    pad_compression_m: f64,
    normal_force_n: f64,
    contact_active: bool,
    elapsed_s: f64,
    tangential_dissipated_j: f64,
    identity: ContentHash,
}

impl CompliantElastomerPad {
    /// Construct an initially unloaded, rest-contact elastomer pad (`u_platen = 0`,
    /// `u_pad = 0`, `gap = 0`, `F_n = 0`).
    ///
    /// To start separated above the pad, pass a negative `initial_platen_displacement_m`.
    pub fn new(
        reference: ResolvedPronyReference,
        thickness_m: f64,
        area_m2: f64,
        initial_platen_displacement_m: f64,
        binding: ElastomerContactInterfaceBinding,
    ) -> Result<Self, ElastomerContactError> {
        require(
            initial_platen_displacement_m.is_finite() && initial_platen_displacement_m <= 0.0,
            "initial platen displacement must be finite and <= 0 (non-penetrating at t=0)",
        )?;
        let coupon = reference.coupon(thickness_m, area_m2)?;
        let mut h = DomainHasher::new("org.frankensim.fs-contact.compliant-elastomer-pad.v1");
        h.update(coupon.identity().as_bytes());
        hash_f64(&mut h, initial_platen_displacement_m);
        match &binding {
            ElastomerContactInterfaceBinding::FrictionlessNormal => {
                h.update(&[0]);
            }
            ElastomerContactInterfaceBinding::OrderedCoulombInterface {
                card_identity,
                surface_a_texture,
                surface_b_texture,
                medium,
                friction_coefficient,
                receipt_hash,
            } => {
                h.update(&[1]);
                h.update(card_identity.as_bytes());
                hash_str(&mut h, surface_a_texture);
                hash_str(&mut h, surface_b_texture);
                hash_str(&mut h, medium);
                hash_f64(&mut h, *friction_coefficient);
                h.update(receipt_hash.as_bytes());
            }
        }
        Ok(Self {
            reference,
            coupon,
            binding,
            thickness_m,
            area_m2,
            platen_displacement_m: initial_platen_displacement_m,
            pad_compression_m: 0.0,
            normal_force_n: 0.0,
            contact_active: initial_platen_displacement_m == 0.0,
            elapsed_s: 0.0,
            tangential_dissipated_j: 0.0,
            identity: h.finalize(),
        })
    }

    /// Underlying resolved bulk elastomer Prony reference.
    #[must_use]
    pub const fn reference(&self) -> &ResolvedPronyReference {
        &self.reference
    }

    /// Explicit interface binding attached to this contact.
    #[must_use]
    pub const fn binding(&self) -> &ElastomerContactInterfaceBinding {
        &self.binding
    }

    /// Original pad thickness [m].
    #[must_use]
    pub const fn thickness_m(&self) -> f64 {
        self.thickness_m
    }

    /// Original contact area [m^2].
    #[must_use]
    pub const fn area_m2(&self) -> f64 {
        self.area_m2
    }

    /// Current elapsed time [s].
    #[must_use]
    pub const fn elapsed_s(&self) -> f64 {
        self.elapsed_s
    }

    /// Current separation gap `pad_compression_m - platen_displacement_m >= 0` [m].
    #[must_use]
    pub fn gap_m(&self) -> f64 {
        self.pad_compression_m - self.platen_displacement_m
    }

    /// Current compressive normal contact force [N].
    #[must_use]
    pub const fn normal_force_n(&self) -> f64 {
        self.normal_force_n
    }

    /// Current content-addressed provenance/history identity.
    #[must_use]
    pub const fn identity(&self) -> ContentHash {
        self.identity
    }

    /// Advance the rigid counterface platen linearly to `target_platen_displacement_m`
    /// over `duration_s > 0`, with optional tangential slip increment `[dx, dy]` [m].
    ///
    /// Enforces unilateral non-penetration (`gap >= 0`, `F_n >= 0`, `F_n * gap = 0`),
    /// resolving exact viscoelastic lift-off during unloading and re-contact during
    /// approach. Refuses nonzero tangential slip when bound as
    /// [`ElastomerContactInterfaceBinding::FrictionlessNormal`].
    pub fn advance_platen(
        &mut self,
        target_platen_displacement_m: f64,
        duration_s: f64,
        tangential_slip_m: [f64; 2],
    ) -> Result<ElastomerPadStepResult, ElastomerContactError> {
        require(
            target_platen_displacement_m.is_finite(),
            "finite target platen displacement required",
        )?;
        require(
            duration_s.is_finite() && duration_s > 0.0,
            "positive finite step duration required",
        )?;
        require(
            tangential_slip_m[0].is_finite() && tangential_slip_m[1].is_finite(),
            "finite tangential slip increment required",
        )?;
        let slip_norm = det::sqrt(
            tangential_slip_m[0] * tangential_slip_m[0]
                + tangential_slip_m[1] * tangential_slip_m[1],
        );
        if slip_norm > 0.0
            && matches!(self.binding, ElastomerContactInterfaceBinding::FrictionlessNormal)
        {
            return Err(ElastomerContactError::MissingTangentialInterfaceLaw);
        }

        let u0 = self.platen_displacement_m;
        let u1 = target_platen_displacement_m;
        let du = u1 - u0;
        let t0 = self.elapsed_s;
        let prev_diss = self
            .coupon
            .last_response()
            .map_or(0.0, |r| r.dissipated_energy_j);

        let mut trial_coupon = self.coupon.clone();
        let mut lift_off_occurred = false;
        let mut lift_off_time_s = None;
        let mut lift_off_compression_m = None;
        let mut recontact_occurred = false;
        let mut recontact_time_s = None;
        let end_resp: PronyReferenceResponse;
        let end_contact_active: bool;

        let initial_gap = self.pad_compression_m - u0;
        let start_detached = !self.contact_active || initial_gap > 0.0;

        if start_detached {
            // Check pure stress-free recovery over the full step.
            let mut free_trial = trial_coupon.clone();
            let free_resp = free_trial.advance_force(0.0, duration_s)?;
            if free_resp.incremental_displacement_m >= u1 {
                // Verify interior non-penetration at midpoint too.
                let mut mid_trial = trial_coupon.clone();
                let mid_resp = mid_trial.advance_force(0.0, 0.5 * duration_s)?;
                let u_mid = u0 + 0.5 * du;
                require(
                    mid_resp.incremental_displacement_m >= u_mid - 1.0e-12 * self.thickness_m,
                    "detached step penetrated at interior midpoint; subdivide step",
                )?;
                trial_coupon = free_trial;
                end_resp = free_resp;
                end_contact_active =
                    (end_resp.incremental_displacement_m - u1).abs() <= 1.0e-15 * self.thickness_m;
            } else {
                // Re-contact happens inside (0, duration_s): find unique root g(tau) = u_free(tau) - u_platen(tau) = 0.
                let mut lo = 0.0_f64;
                let mut hi = duration_s;
                for _ in 0..64 {
                    let mid = 0.5 * (lo + hi);
                    if mid == lo || mid == hi {
                        break;
                    }
                    let mut probe = trial_coupon.clone();
                    let r = probe.advance_force(0.0, mid)?;
                    let g = r.incremental_displacement_m - (u0 + du * (mid / duration_s));
                    if g >= 0.0 {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                let t_hit = lo;
                if t_hit > 0.0 {
                    let _ = trial_coupon.advance_force(0.0, t_hit)?;
                }
                let dt_contact = duration_s - t_hit;
                require(
                    dt_contact > 0.0,
                    "re-contact occurred at degenerate step boundary",
                )?;
                let target_strain = u1 / self.thickness_m;
                let resp = trial_coupon.advance_strain(target_strain, dt_contact)?;
                require(
                    resp.incremental_force_n >= -1.0e-12,
                    "re-contact produced negative normal force; subdivide step",
                )?;
                end_resp = resp;
                end_contact_active = true;
                recontact_occurred = true;
                recontact_time_s = Some(t0 + t_hit);
            }
        } else {
            // Initially in contact (gap == 0).
            let target_strain = u1 / self.thickness_m;
            // If currently unloaded (F_n == 0) and platen retracts, check immediate detachment.
            if self.normal_force_n == 0.0 && u1 < self.pad_compression_m {
                let mut free_trial = trial_coupon.clone();
                let free_resp = free_trial.advance_force(0.0, duration_s)?;
                if free_resp.incremental_displacement_m >= u1 {
                    trial_coupon = free_trial;
                    end_resp = free_resp;
                    end_contact_active = false;
                    lift_off_occurred = true;
                    lift_off_time_s = Some(t0);
                    lift_off_compression_m = Some(self.pad_compression_m);
                } else {
                    let resp = trial_coupon.advance_strain(target_strain, duration_s)?;
                    require(
                        resp.incremental_force_n >= 0.0,
                        "inconsistent force sign on unloading",
                    )?;
                    end_resp = resp;
                    end_contact_active = true;
                }
            } else {
                let mut contact_trial = trial_coupon.clone();
                let contact_resp = contact_trial.advance_strain(target_strain, duration_s);
                let stays_compressive = match &contact_resp {
                    Ok(resp) => resp.incremental_force_n >= 0.0,
                    Err(_) => false,
                };
                if stays_compressive {
                    let resp = contact_resp?;
                    trial_coupon = contact_trial;
                    end_resp = resp;
                    end_contact_active = true;
                } else {
                    // Viscoelastic lift-off occurs inside [0, duration_s): find exact root F(tau) = 0.
                    // Verify that if contact_resp failed solely because target_strain < min_limit (e.g. negative),
                    // lift-off still happens inside the admitted compression range before zero strain!
                    let mut lo = 0.0_f64;
                    let mut hi = duration_s;
                    // If u1 < 0, clamp upper search bracket to where u_platen hits 0 if F(t_zero) < 0.
                    if u1 < 0.0 && u0 > 0.0 {
                        let t_zero = duration_s * (u0 / (u0 - u1));
                        if t_zero > 0.0 && t_zero < hi {
                            let mut probe = trial_coupon.clone();
                            if let Ok(r) = probe.advance_strain(0.0, t_zero)
                                && r.incremental_force_n < 0.0
                            {
                                hi = t_zero;
                            }
                        }
                    }
                    let mut found_negative = false;
                    // Confirm upper bracket has negative force (or was the failed contact_resp).
                    if hi < duration_s {
                        found_negative = true;
                    } else if let Ok(r) = &contact_resp {
                        found_negative = r.incremental_force_n < 0.0;
                    } else {
                        // Probe at 50% down to find a valid in-domain negative-force point if needed.
                        let mut probe_t = 0.5 * hi;
                        for _ in 0..16 {
                            let u_p = u0 + du * (probe_t / duration_s);
                            let mut probe = trial_coupon.clone();
                            if let Ok(r) = probe.advance_strain(u_p / self.thickness_m, probe_t) {
                                if r.incremental_force_n < 0.0 {
                                    hi = probe_t;
                                    found_negative = true;
                                    break;
                                }
                                lo = probe_t;
                                break;
                            }
                            probe_t *= 0.5;
                        }
                    }
                    if !found_negative {
                        // Propagate the original source/limit error cleanly!
                        let _ = contact_resp?;
                    }

                    for _ in 0..64 {
                        let mid = 0.5 * (lo + hi);
                        if mid == lo || mid == hi {
                            break;
                        }
                        let u_mid = u0 + du * (mid / duration_s);
                        let mut probe = trial_coupon.clone();
                        match probe.advance_strain(u_mid / self.thickness_m, mid) {
                            Ok(r) if r.incremental_force_n >= 0.0 => lo = mid,
                            Ok(_) => hi = mid,
                            Err(_) => hi = mid,
                        }
                    }

                    let t_sep = lo;
                    let sep_compression = if t_sep > 0.0 {
                        let u_sep = u0 + du * (t_sep / duration_s);
                        let r_sep = trial_coupon.advance_strain(u_sep / self.thickness_m, t_sep)?;
                        r_sep.incremental_displacement_m
                    } else {
                        self.pad_compression_m
                    };
                    let dt_free = duration_s - t_sep;
                    require(
                        dt_free > 0.0,
                        "lift-off occurred at degenerate step boundary",
                    )?;
                    let free_resp = trial_coupon.advance_force(0.0, dt_free)?;
                    require(
                        free_resp.incremental_displacement_m >= u1 - 1.0e-12 * self.thickness_m,
                        "post-lift-off recovery violated non-penetration; subdivide step",
                    )?;
                    end_resp = free_resp;
                    end_contact_active = false;
                    lift_off_occurred = true;
                    lift_off_time_s = Some(t0 + t_sep);
                    lift_off_compression_m = Some(sep_compression);
                }
            }
        }

        let pad_compression_m = end_resp.incremental_displacement_m;
        let raw_gap = pad_compression_m - u1;
        let gap_m = if end_contact_active {
            require(
                raw_gap.abs() <= 1.0e-12 * self.thickness_m.max(1.0),
                "active contact gap deviated from zero",
            )?;
            0.0
        } else {
            require(
                raw_gap >= -1.0e-12 * self.thickness_m.max(1.0),
                "unilateral non-penetration violated",
            )?;
            raw_gap.max(0.0)
        };

        let normal_force_n = if end_contact_active {
            end_resp.incremental_force_n.max(0.0)
        } else {
            require(
                end_resp.incremental_force_n.abs() <= 1.0e-9 * self.area_m2.max(1.0)
                    * self.reference.equilibrium_modulus_pa().max(1.0),
                "detached pad carried non-negligible normal force",
            )?;
            0.0
        };

        // Tangential Coulomb friction on explicitly bound ordered interface.
        let mu = self.binding.friction_coefficient();
        let (tangential_force_n, inc_tangential_diss) = if end_contact_active && slip_norm > 0.0 {
            let f_mag = mu * normal_force_n;
            let fx = -f_mag * (tangential_slip_m[0] / slip_norm);
            let fy = -f_mag * (tangential_slip_m[1] / slip_norm);
            ([fx, fy], f_mag * slip_norm)
        } else {
            ([0.0, 0.0], 0.0)
        };

        // Audit unilateral normal + Coulomb complementarity via existing `sustained::linearize`.
        let k_scale = (self.reference.equilibrium_modulus_pa() * self.area_m2 / self.thickness_m)
            .max(1.0);
        let lin = linearize(
            ContactPoint {
                force_n: [normal_force_n, tangential_force_n[0], tangential_force_n[1]],
                gap_m,
                slip_increment_m: if end_contact_active {
                    tangential_slip_m
                } else {
                    [0.0, 0.0]
                },
                friction_coefficient: mu,
            },
            NaturalMapScales {
                normal_n_per_m: k_scale,
                tangent_n_per_m: k_scale,
            },
        )?;
        let normal_complementarity_residual_n = lin.residual_n[0].abs();
        let tangential_complementarity_residual_n =
            lin.residual_n[1].abs().max(lin.residual_n[2].abs());

        let inc_bulk_diss = end_resp.dissipated_energy_j - prev_diss;
        require(
            inc_bulk_diss >= -1.0e-15 * end_resp.dissipated_energy_j.abs().max(1.0),
            "bulk viscous dissipation decreased",
        )?;
        let inc_bulk_diss = inc_bulk_diss.max(0.0);

        let total_tangential_diss = self.tangential_dissipated_j + inc_tangential_diss;
        let elapsed_s = end_resp.elapsed_s;

        let mut h = DomainHasher::new("org.frankensim.fs-contact.elastomer-pad-step.v1");
        h.update(self.identity.as_bytes());
        h.update(end_resp.identity.as_bytes());
        hash_f64(&mut h, u1);
        hash_f64(&mut h, gap_m);
        hash_f64(&mut h, normal_force_n);
        hash_f64(&mut h, tangential_force_n[0]);
        hash_f64(&mut h, tangential_force_n[1]);
        hash_f64(&mut h, total_tangential_diss);
        let step_identity = h.finalize();

        // Commit accepted state atomically.
        self.coupon = trial_coupon;
        self.platen_displacement_m = u1;
        self.pad_compression_m = pad_compression_m;
        self.normal_force_n = normal_force_n;
        self.contact_active = end_contact_active;
        self.elapsed_s = elapsed_s;
        self.tangential_dissipated_j = total_tangential_diss;
        self.identity = step_identity;

        Ok(ElastomerPadStepResult {
            elapsed_s,
            platen_displacement_m: u1,
            pad_compression_m,
            gap_m,
            normal_force_n,
            tangential_force_n,
            contact_active: end_contact_active,
            lift_off_occurred,
            lift_off_time_s,
            lift_off_compression_m,
            recontact_occurred,
            recontact_time_s,
            stored_energy_j: end_resp.stored_energy_j,
            bulk_work_j: end_resp.model_work_j,
            bulk_dissipated_energy_j: end_resp.dissipated_energy_j,
            incremental_bulk_dissipated_j: inc_bulk_diss,
            tangential_dissipated_energy_j: total_tangential_diss,
            incremental_tangential_dissipated_j: inc_tangential_diss,
            bulk_energy_balance_residual_j: end_resp.energy_balance_residual_j,
            normal_complementarity_residual_n,
            tangential_complementarity_residual_n,
            step_identity,
        })
    }
}

// ============================================================================
// 2. Ordered temperature-shifted viscoelastic shear interface (Rouleau 2015)
// ============================================================================

/// WLF time-temperature superposition parameters resolved from an ordered
/// viscoelastic rubber interface card.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WlfShiftParameters {
    /// Dimensionless WLF constant `C1`.
    pub c1: f64,
    /// WLF temperature constant `C2` [K].
    pub c2_k: f64,
    /// Reference temperature `T_r` [K].
    pub reference_temperature_k: f64,
    /// Lower valid shift temperature [K].
    pub min_temperature_k: f64,
    /// Upper valid shift temperature [K].
    pub max_temperature_k: f64,
    /// Evaluated temperature [K].
    pub evaluated_temperature_k: f64,
    /// Evaluated `log10(a_T) = -C1 * (T - T_r) / (C2 + (T - T_r))`.
    pub log10_shift_factor: f64,
    /// Evaluated horizontal shift factor `a_T = 10^{log10(a_T)} > 0`.
    pub shift_factor_a_t: f64,
}

/// Step response of an [`OrderedViscoShearInterface`].
#[derive(Clone, Debug, PartialEq)]
pub struct ViscoShearStepResult {
    /// Total elapsed time [s].
    pub elapsed_s: f64,
    /// Shear displacement along axis `x` [m].
    pub displacement_m: f64,
    /// Shear force along axis `x` [N].
    pub force_n: f64,
    /// Reversible Helmholtz stored elastic energy [J].
    pub stored_energy_j: f64,
    /// Cumulative external mechanical work [J].
    pub work_j: f64,
    /// Cumulative viscous dissipation [J] (`>= 0`).
    pub dissipated_energy_j: f64,
    /// Incremental viscous dissipation over this step [J] (`>= 0`).
    pub incremental_dissipated_j: f64,
    /// First-Law energy residual `work_j - stored_energy_j - dissipated_energy_j` [J].
    pub energy_balance_residual_j: f64,
}

/// Ordered temperature-shifted Prony viscoelastic rubber shear interface
/// bound directly from an immutable [`InterfaceSystemCard`] (e.g.
/// `rouleau-2015-self-adhesive-rubber-shear-interface`).
#[derive(Clone, Debug)]
pub struct OrderedViscoShearInterface {
    card_identity: ContentHash,
    surface_a_texture: String,
    surface_b_texture: String,
    medium: String,
    wlf: WlfShiftParameters,
    stress_law: StressControlledMaxwell,
    state: PronyState,
    elapsed_s: f64,
    receipt_hashes: Vec<(String, ContentHash)>,
    identity: ContentHash,
}

fn build_temperature_point(
    card: &InterfaceSystemCard,
    temperature_k: f64,
) -> Result<QueryPoint, ElastomerContactError> {
    require(
        temperature_k.is_finite() && temperature_k > 0.0,
        "positive finite temperature in Kelvin required",
    )?;
    // Inspect the card's own T axis QuantitySpec so both manifest v1 (untyped)
    // and manifest v3 (typed AbsoluteTemperature) cards resolve consistently.
    let spec = card
        .claims()
        .claims_for("stiffness_eq_x")
        .first()
        .and_then(|(_, claim)| claim.validity.axis_quantities().get("T").copied());
    match spec {
        Some(qspec) => Ok(QueryPoint::new().with_quantity("T", qspec, temperature_k)?),
        None => Ok(QueryPoint::new().with("T", temperature_k)?),
    }
}

fn query_interface_scalar(
    card: &InterfaceSystemCard,
    point: &QueryPoint,
    name: &str,
    dims: Dims,
    selection: SelectionPolicy,
    receipts: &mut Vec<(String, ContentHash)>,
) -> Result<f64, ElastomerContactError> {
    let answer: MaterialAnswer =
        card.claims()
            .query_typed(&PropertyKey::new(name, dims), point, selection)?;
    card.claims().verify_receipt(&answer.receipt)?;
    let claim = card
        .claims()
        .claim(answer.receipt.selected)
        .ok_or(ElastomerContactError::Invalid(
            "selected interface scalar claim missing",
        ))?;
    require(
        matches!(claim.value, PropertyValue::Scalar { .. })
            && claim.interpolation == InterpolationPolicy::ConstantWithinValidity,
        "viscoelastic interface parameter must be a validity-wide scalar",
    )?;
    let value = answer.evidence.value.value;
    require(value.is_finite(), "nonfinite viscoelastic interface parameter")?;
    receipts.push((name.to_owned(), answer.receipt.content_hash()));
    Ok(value)
}

impl OrderedViscoShearInterface {
    /// Resolve and temperature-shift an ordered viscoelastic shear interface
    /// directly from an immutable [`InterfaceSystemCard`].
    ///
    /// Enforces exact ordered `surface_a` -> `surface_b` texture identity,
    /// medium identity, card claim validity, and WLF shift domain bounds.
    pub fn from_card(
        card: &InterfaceSystemCard,
        expected_surface_a_texture: &str,
        expected_surface_b_texture: &str,
        expected_medium: &str,
        temperature_k: f64,
        selection: SelectionPolicy,
    ) -> Result<Self, ElastomerContactError> {
        check_ordered_surfaces(
            card,
            expected_surface_a_texture,
            expected_surface_b_texture,
            expected_medium,
        )?;
        let point = build_temperature_point(card, temperature_k)?;
        let mut receipts = Vec::new();

        let k_eq = query_interface_scalar(
            card,
            &point,
            "stiffness_eq_x",
            STIFFNESS_DIMS,
            selection,
            &mut receipts,
        )?;
        require(k_eq > 0.0, "positive equilibrium shear stiffness required")?;

        let c1 = query_interface_scalar(card, &point, "wlf_c1", Dims::NONE, selection, &mut receipts)?;
        let c2_k = query_interface_scalar(
            card,
            &point,
            "wlf_c2",
            Temperature::DIMS,
            selection,
            &mut receipts,
        )?;
        let t_ref = query_interface_scalar(
            card,
            &point,
            "shift_reference_temperature",
            Temperature::DIMS,
            selection,
            &mut receipts,
        )?;
        let t_lo = query_interface_scalar(
            card,
            &point,
            "shift_lowest_temperature",
            Temperature::DIMS,
            selection,
            &mut receipts,
        )?;
        let t_hi = query_interface_scalar(
            card,
            &point,
            "shift_highest_temperature",
            Temperature::DIMS,
            selection,
            &mut receipts,
        )?;

        let denom = c2_k + (temperature_k - t_ref);
        if temperature_k < t_lo || temperature_k > t_hi || !denom.is_finite() || denom <= 0.0 {
            return Err(ElastomerContactError::TemperatureOutOfShiftDomain {
                temperature_k,
                min_k: t_lo,
                max_k: t_hi,
            });
        }
        let log10_a_t = -c1 * (temperature_k - t_ref) / denom;
        let a_t = det::exp(core::f64::consts::LN_10 * log10_a_t);
        require(
            a_t.is_finite() && a_t > 0.0,
            "unrepresentable WLF shift factor",
        )?;

        let mut terms = Vec::new();
        for idx in 0..MAX_INTERFACE_PRONY_BRANCHES {
            let k_name = format!("stiffness_{idx}_x");
            let tau_name = format!("relaxation_time_{idx}");
            let has_k = !card.claims().claims_for(&k_name).is_empty();
            let has_tau = !card.claims().claims_for(&tau_name).is_empty();
            if !has_k && !has_tau {
                break;
            }
            require(
                has_k && has_tau,
                "viscoelastic shear branch missing paired stiffness or relaxation time",
            )?;
            let k_i = query_interface_scalar(
                card,
                &point,
                &k_name,
                STIFFNESS_DIMS,
                selection,
                &mut receipts,
            )?;
            let tau_ref_i = query_interface_scalar(
                card,
                &point,
                &tau_name,
                TIME_DIMS,
                selection,
                &mut receipts,
            )?;
            let tau_shifted = tau_ref_i * a_t;
            require(
                k_i > 0.0 && tau_shifted.is_finite() && tau_shifted > 0.0,
                "positive finite shifted branch stiffness and relaxation time required",
            )?;
            terms.push((k_i, tau_shifted));
        }
        require(
            !terms.is_empty(),
            "ordered viscoelastic shear interface requires at least one Prony branch",
        )?;

        let law = GeneralizedMaxwell::new(k_eq, terms)?;
        let state = law.state();
        let stress_law = StressControlledMaxwell::new(&law)?;

        let wlf = WlfShiftParameters {
            c1,
            c2_k,
            reference_temperature_k: t_ref,
            min_temperature_k: t_lo,
            max_temperature_k: t_hi,
            evaluated_temperature_k: temperature_k,
            log10_shift_factor: log10_a_t,
            shift_factor_a_t: a_t,
        };

        let mut h = DomainHasher::new("org.frankensim.fs-contact.ordered-visco-shear.v1");
        let card_identity = card.content_hash();
        h.update(card_identity.as_bytes());
        hash_str(&mut h, expected_surface_a_texture);
        hash_str(&mut h, expected_surface_b_texture);
        hash_str(&mut h, expected_medium);
        hash_f64(&mut h, temperature_k);
        for (name, rhash) in &receipts {
            hash_str(&mut h, name);
            h.update(rhash.as_bytes());
        }

        Ok(Self {
            card_identity,
            surface_a_texture: expected_surface_a_texture.to_owned(),
            surface_b_texture: expected_surface_b_texture.to_owned(),
            medium: expected_medium.to_owned(),
            wlf,
            stress_law,
            state,
            elapsed_s: 0.0,
            receipt_hashes: receipts,
            identity: h.finalize(),
        })
    }

    /// Card content identity.
    #[must_use]
    pub const fn card_identity(&self) -> ContentHash {
        self.card_identity
    }

    /// Ordered surface texture frame identities `[surface_a, surface_b]`.
    #[must_use]
    pub fn surface_textures(&self) -> [&str; 2] {
        [&self.surface_a_texture, &self.surface_b_texture]
    }

    /// Declared medium token.
    #[must_use]
    pub fn medium(&self) -> &str {
        &self.medium
    }

    /// Resolved WLF time-temperature shift parameters at this temperature.
    #[must_use]
    pub const fn wlf(&self) -> WlfShiftParameters {
        self.wlf
    }

    /// Equilibrium shear stiffness `K_eq` [N/m].
    #[must_use]
    pub fn equilibrium_stiffness_n_per_m(&self) -> f64 {
        self.stress_law.law().e_inf
    }

    /// Instantaneous (glassy) shear stiffness `K_eq + sum K_i` [N/m].
    #[must_use]
    pub fn instantaneous_stiffness_n_per_m(&self) -> f64 {
        self.stress_law.law().e_inf
            + self
                .stress_law
                .law()
                .terms
                .iter()
                .map(|(k, _)| *k)
                .sum::<f64>()
    }

    /// Temperature-shifted Prony shear branches `(K_i [N/m], tau_i(T) [s])`.
    #[must_use]
    pub fn shifted_branches(&self) -> &[(f64, f64)] {
        &self.stress_law.law().terms
    }

    /// Complex dynamic shear stiffness `(K'(f), K''(f))` [N/m] at frequency `freq_hz`.
    pub fn dynamic_stiffness_n_per_m(&self, freq_hz: f64) -> Result<(f64, f64), ElastomerContactError> {
        require(
            freq_hz.is_finite() && freq_hz >= 0.0,
            "nonnegative finite frequency required",
        )?;
        let omega = 2.0 * core::f64::consts::PI * freq_hz;
        Ok(self.stress_law.law().modulus(omega))
    }

    /// Verified claim receipts collected during binding.
    #[must_use]
    pub fn receipt_hashes(&self) -> &[(String, ContentHash)] {
        &self.receipt_hashes
    }

    /// Complete bound provenance identity.
    #[must_use]
    pub const fn identity(&self) -> ContentHash {
        self.identity
    }

    /// Advance shear displacement linearly to `target_displacement_m` over `duration_s > 0`.
    /// Equal endpoint displacement performs shear stress relaxation.
    pub fn advance_displacement(
        &mut self,
        target_displacement_m: f64,
        duration_s: f64,
    ) -> Result<ViscoShearStepResult, ElastomerContactError> {
        require(
            target_displacement_m.is_finite(),
            "finite shear displacement required",
        )?;
        require(
            duration_s.is_finite() && duration_s > 0.0,
            "positive finite shear step duration required",
        )?;
        let mut next = self.state.clone();
        next.work = 0.0;
        next.dissipated = 0.0;
        self.stress_law
            .law()
            .step(&mut next, target_displacement_m, duration_s);
        let inc_work = next.work;
        let inc_diss = next.dissipated;
        next.work = self.state.work + inc_work;
        next.dissipated = self.state.dissipated + inc_diss;
        self.finish_step(next, inc_diss, duration_s)
    }

    /// Advance shear force linearly to `target_force_n` over `duration_s > 0`.
    /// Constant force performs shear creep; zero force performs free recovery.
    pub fn advance_force(
        &mut self,
        target_force_n: f64,
        duration_s: f64,
    ) -> Result<ViscoShearStepResult, ElastomerContactError> {
        require(target_force_n.is_finite(), "finite shear force required")?;
        require(
            duration_s.is_finite() && duration_s > 0.0,
            "positive finite shear step duration required",
        )?;
        let mut next = self.state.clone();
        let step_resp = self.stress_law.step(&mut next, target_force_n, duration_s)?;
        self.finish_step(next, step_resp.incremental_dissipated_j_m3, duration_s)
    }

    fn finish_step(
        &mut self,
        next: PronyState,
        inc_diss: f64,
        duration_s: f64,
    ) -> Result<ViscoShearStepResult, ElastomerContactError> {
        let law = self.stress_law.law();
        let mut stored = 0.5 * (law.e_inf * next.strain) * next.strain;
        for (&(k_i, _), &q_i) in law.terms.iter().zip(&next.q) {
            stored += 0.5 * (k_i * q_i) * q_i;
        }
        require(
            stored.is_finite()
                && stored >= 0.0
                && inc_diss.is_finite()
                && inc_diss >= 0.0
                && next.work.is_finite()
                && next.dissipated.is_finite()
                && next.stress.is_finite()
                && next.strain.is_finite(),
            "unrepresentable viscoelastic shear response",
        )?;
        let elapsed_s = self.elapsed_s + duration_s;
        let residual = next.work - stored - next.dissipated;
        self.state = next.clone();
        self.elapsed_s = elapsed_s;
        Ok(ViscoShearStepResult {
            elapsed_s,
            displacement_m: next.strain,
            force_n: next.stress,
            stored_energy_j: stored,
            work_j: next.work,
            dissipated_energy_j: next.dissipated,
            incremental_dissipated_j: inc_diss,
            energy_balance_residual_j: residual,
        })
    }
}

// ============================================================================
// 3. Ordered normal-impact restitution interface (Sandeep 2020 glass-on-rubber)
// ============================================================================

/// Result of solving one ordered-interface normal impact through
/// [`crate::impact::solve_normal_impact`].
#[derive(Clone, Debug, PartialEq)]
pub struct OrderedImpactResult {
    /// Interface card identity.
    pub card_identity: ContentHash,
    /// Verified restitution-claim receipt identity.
    pub restitution_receipt_hash: ContentHash,
    /// Resolved normal coefficient of restitution `e in [0, 1]`.
    pub restitution: f64,
    /// Underlying [`NormalImpactResult`] (impulse, post-impact speed, loss, velocity residual).
    pub impact: NormalImpactResult,
}

/// Ordered normal-impact restitution interface consumer bound from an immutable
/// [`InterfaceSystemCard`] (e.g. `sandeep-2020-glass-rubber-air-impact-interface`).
#[derive(Clone, Debug)]
pub struct OrderedRestitutionImpactInterface {
    card: InterfaceSystemCard,
    card_identity: ContentHash,
    surface_a_texture: String,
    surface_b_texture: String,
    medium: String,
}

impl OrderedRestitutionImpactInterface {
    /// Bind an ordered normal-impact interface card, refusing reversed or wrong
    /// counterfaces and wrong contact media.
    pub fn from_card(
        card: &InterfaceSystemCard,
        expected_surface_a_texture: &str,
        expected_surface_b_texture: &str,
        expected_medium: &str,
    ) -> Result<Self, ElastomerContactError> {
        check_ordered_surfaces(
            card,
            expected_surface_a_texture,
            expected_surface_b_texture,
            expected_medium,
        )?;
        Ok(Self {
            card: card.clone(),
            card_identity: card.content_hash(),
            surface_a_texture: expected_surface_a_texture.to_owned(),
            surface_b_texture: expected_surface_b_texture.to_owned(),
            medium: expected_medium.to_owned(),
        })
    }

    /// Card content identity.
    #[must_use]
    pub const fn card_identity(&self) -> ContentHash {
        self.card_identity
    }

    /// Ordered surface texture frame identities `[surface_a, surface_b]`.
    #[must_use]
    pub fn surface_textures(&self) -> [&str; 2] {
        [&self.surface_a_texture, &self.surface_b_texture]
    }

    /// Declared medium token.
    #[must_use]
    pub fn medium(&self) -> &str {
        &self.medium
    }

    /// Resolve `coefficient-of-restitution` at `point` and solve the frictionless
    /// normal impact via [`crate::impact::solve_normal_impact`].
    ///
    /// If `point` carries an `"impact_velocity"` coordinate, its value must match
    /// `approach_speed_m_per_s` (`|v_query - v_approach| <= 1e-12 * max(1, v_approach)`)
    /// so a caller cannot query restitution at one speed and impact at another.
    pub fn solve_impact(
        &self,
        point: &QueryPoint,
        gap_m: f64,
        activation_tolerance_m: f64,
        approach_speed_m_per_s: f64,
        inverse_effective_mass_per_kg: f64,
        selection: MaterialPropertySelection,
    ) -> Result<OrderedImpactResult, ElastomerContactError> {
        require(
            approach_speed_m_per_s.is_finite() && approach_speed_m_per_s > 0.0,
            "positive finite approach speed required",
        )?;
        if let Some(&v_q) = point.axes().get("impact_velocity") {
            let tol = 1.0e-12 * approach_speed_m_per_s.max(1.0);
            if (v_q - approach_speed_m_per_s).abs() > tol {
                return Err(ElastomerContactError::ImpactSpeedMismatch {
                    query_speed_m_per_s: v_q,
                    approach_speed_m_per_s,
                });
            }
        }
        let cor_req = ScalarPropertyRequirement::try_new(
            RESTITUTION_PROPERTY,
            Dims::NONE,
            ScalarAdmissibility::NonNegative,
        )?;
        let resolved = resolve_interface_state_point(
            &self.card,
            point,
            core::slice::from_ref(&cor_req),
            selection,
        )?;
        let prop = resolved
            .property(RESTITUTION_PROPERTY)
            .ok_or(ElastomerContactError::Invalid(
                "resolved interface state missing coefficient-of-restitution",
            ))?;
        let restitution = prop.value_si();
        require(
            restitution.is_finite() && (0.0..=1.0).contains(&restitution),
            "coefficient-of-restitution must lie in [0, 1]",
        )?;
        let impact = solve_normal_impact(NormalImpactInput {
            gap: gap_m,
            activation_tolerance: activation_tolerance_m,
            relative_normal_speed: -approach_speed_m_per_s,
            inverse_effective_mass: inverse_effective_mass_per_kg,
            restitution,
        })?;
        Ok(OrderedImpactResult {
            card_identity: self.card_identity,
            restitution_receipt_hash: prop.answer().receipt.content_hash(),
            restitution,
            impact,
        })
    }
}

// ============================================================================
// 4. Frozen fs-ports::Component v1 for unilateral elastomer contact pad
// ============================================================================

#[cfg(feature = "component")]
mod component_impl {
    use core::num::NonZeroUsize;

    use fs_exec::Cx;
    use fs_exec::solver::snapshot_v2::StateIdentityCharterV2;
    use fs_material::visco::PronyRamp;
    use fs_material::visco::source::{PronyReferenceLimits, ResolvedPronyReference};
    use fs_ports::component::{Class, Component, PortRole, PortSpec, Proposal, Receipt};
    use fs_ports::{PortKind, StableId};

    use super::{ElastomerContactError, require};

    /// Fixed stack ceiling for Prony branches in [`ElastomerContactPadComponent`].
    pub const MAX_COMPONENT_PRONY_BRANCHES: usize = 16;
    const STATE_CODEC_TAG: u64 = 0x4653_454C_4153_0001;

    /// Stack-resident Markov state of [`ElastomerContactPadComponent`] (`Copy`, zero-alloc).
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct ElastomerPadComponentState {
        /// Rigid platen downward displacement [m].
        pub platen_displacement_m: f64,
        /// Pad top-surface downward compression [m].
        pub pad_compression_m: f64,
        /// Compressive normal force at endpoint [N] (`>= 0`).
        pub normal_force_n: f64,
        /// Elapsed time [s].
        pub elapsed_s: f64,
        /// Active Prony branch count (`<= MAX_COMPONENT_PRONY_BRANCHES`).
        pub branch_count: usize,
        /// Internal Prony branch elastic strains `q_i` (zero for `i >= branch_count`).
        pub q: [f64; MAX_COMPONENT_PRONY_BRANCHES],
    }

    /// Zero-allocation frozen `fs-ports::Component` v1 wrapping a sourced bulk
    /// elastomer unilateral compliant contact pad.
    ///
    /// Ports in order:
    /// 0. `platen` (`MechanicalForceVelocity`, `FlowIn`, width 1): receives platen
    ///    downward velocity `v_platen` [m/s], exports work-conjugate normal force `F_mean` [N].
    /// 1. `base` (`MechanicalForceVelocity`, `FlowIn`, width 1): receives pad base
    ///    velocity `v_base` [m/s], exports reaction `-F_mean` [N].
    /// 2. `heat` (`Heat`, `EffortIn`, width 1): receives temperature `T` [K], exports
    ///    viscous dissipation power `-dissipated_j / dt_s` [W].
    /// 3. `gap_m` (`SignalOut`, width 1): endpoint non-penetration gap `>= 0` [m].
    /// 4. `contact_force_n` (`SignalOut`, width 1): endpoint normal force `>= 0` [N].
    #[derive(Clone, Debug)]
    pub struct ElastomerContactPadComponent {
        e_inf_pa: f64,
        branch_count: usize,
        branch_e_pa: [f64; MAX_COMPONENT_PRONY_BRANCHES],
        branch_tau_s: [f64; MAX_COMPONENT_PRONY_BRANCHES],
        min_tau_s: f64,
        thickness_m: f64,
        area_m2: f64,
        volume_m3: f64,
        limits: PronyReferenceLimits,
        ports: [PortSpec; 5],
    }

    impl ElastomerContactPadComponent {
        /// Build a zero-allocation unilateral elastomer contact [`Component`]
        /// directly from a [`ResolvedPronyReference`] and pad geometry.
        pub fn from_reference(
            reference: &ResolvedPronyReference,
            thickness_m: f64,
            area_m2: f64,
        ) -> Result<Self, ElastomerContactError> {
            require(
                thickness_m.is_finite() && thickness_m > 0.0,
                "positive finite pad thickness required",
            )?;
            require(
                area_m2.is_finite() && area_m2 > 0.0,
                "positive finite pad area required",
            )?;
            let volume_m3 = thickness_m * area_m2;
            require(
                volume_m3.is_finite() && volume_m3 > 0.0,
                "unrepresentable pad volume",
            )?;
            let branches = reference.branches();
            require(
                branches.len() <= MAX_COMPONENT_PRONY_BRANCHES,
                "Prony branch count exceeds zero-alloc component capacity (16)",
            )?;
            let mut branch_e_pa = [0.0; MAX_COMPONENT_PRONY_BRANCHES];
            let mut branch_tau_s = [1.0; MAX_COMPONENT_PRONY_BRANCHES];
            let mut min_tau_s = f64::INFINITY;
            for (idx, &(e_i, tau_i)) in branches.iter().enumerate() {
                branch_e_pa[idx] = e_i;
                branch_tau_s[idx] = tau_i;
                if tau_i < min_tau_s {
                    min_tau_s = tau_i;
                }
            }
            let port_platen = PortSpec::power(
                StableId::new("platen").map_err(|_| ElastomerContactError::Invalid("port id"))?,
                PortKind::MechanicalForceVelocity,
                PortRole::FlowIn,
                NonZeroUsize::MIN,
            )
            .map_err(|_| ElastomerContactError::Invalid("platen port spec"))?;
            let port_base = PortSpec::power(
                StableId::new("base").map_err(|_| ElastomerContactError::Invalid("port id"))?,
                PortKind::MechanicalForceVelocity,
                PortRole::FlowIn,
                NonZeroUsize::MIN,
            )
            .map_err(|_| ElastomerContactError::Invalid("base port spec"))?;
            let port_heat = PortSpec::heat(
                StableId::new("heat").map_err(|_| ElastomerContactError::Invalid("port id"))?,
                PortRole::EffortIn,
            )
            .map_err(|_| ElastomerContactError::Invalid("heat port spec"))?;
            let port_gap = PortSpec::signal_out(
                StableId::new("gap_m").map_err(|_| ElastomerContactError::Invalid("port id"))?,
                NonZeroUsize::MIN,
            );
            let port_force = PortSpec::signal_out(
                StableId::new("contact_force_n")
                    .map_err(|_| ElastomerContactError::Invalid("port id"))?,
                NonZeroUsize::MIN,
            );

            Ok(Self {
                e_inf_pa: reference.equilibrium_modulus_pa(),
                branch_count: branches.len(),
                branch_e_pa,
                branch_tau_s,
                min_tau_s,
                thickness_m,
                area_m2,
                volume_m3,
                limits: reference.request().limits.clone(),
                ports: [port_platen, port_base, port_heat, port_gap, port_force],
            })
        }

        /// Construct an initially relaxed rest state (`initial_platen_displacement_m <= 0`).
        pub fn initial_state(
            &self,
            initial_platen_displacement_m: f64,
        ) -> Result<ElastomerPadComponentState, ElastomerContactError> {
            require(
                initial_platen_displacement_m.is_finite() && initial_platen_displacement_m <= 0.0,
                "initial platen displacement must be finite and <= 0",
            )?;
            Ok(ElastomerPadComponentState {
                platen_displacement_m: initial_platen_displacement_m,
                pad_compression_m: 0.0,
                normal_force_n: 0.0,
                elapsed_s: 0.0,
                branch_count: self.branch_count,
                q: [0.0; MAX_COMPONENT_PRONY_BRANCHES],
            })
        }

        fn helmholtz_energy_j(
            &self,
            eps: f64,
            q: &[f64; MAX_COMPONENT_PRONY_BRANCHES],
        ) -> Result<f64, ElastomerContactError> {
            let mut u = 0.5 * (self.e_inf_pa * eps) * eps;
            for i in 0..self.branch_count {
                u += 0.5 * (self.branch_e_pa[i] * q[i]) * q[i];
            }
            let total = u * self.volume_m3;
            require(
                total.is_finite() && total >= 0.0,
                "unrepresentable elastomer stored energy",
            )?;
            Ok(total)
        }

        fn stress_pa(&self, eps: f64, q: &[f64; MAX_COMPONENT_PRONY_BRANCHES]) -> f64 {
            let mut s = self.e_inf_pa * eps;
            for i in 0..self.branch_count {
                s += self.branch_e_pa[i] * q[i];
            }
            s
        }

        /// Zero-alloc in-contact exact Prony linear strain ramp step.
        /// Returns `(eps_new, q_new, stress_end, work_density, diss_density)`.
        fn step_in_contact(
            &self,
            eps_old: f64,
            q_old: &[f64; MAX_COMPONENT_PRONY_BRANCHES],
            eps_new: f64,
            dt_s: f64,
        ) -> (f64, [f64; MAX_COMPONENT_PRONY_BRANCHES], f64, f64, f64) {
            let d_eps = eps_new - eps_old;
            let mut mean_stress = self.e_inf_pa * (eps_old + 0.5 * d_eps);
            let mut stress = self.e_inf_pa * eps_new;
            let mut diss = 0.0;
            let mut q_new = [0.0; MAX_COMPONENT_PRONY_BRANCHES];
            for i in 0..self.branch_count {
                let ramp = PronyRamp::new(dt_s / self.branch_tau_s[i]);
                let (qn, qm, loss) = ramp.apply(q_old[i], d_eps);
                q_new[i] = qn;
                mean_stress += self.branch_e_pa[i] * qm;
                stress += self.branch_e_pa[i] * qn;
                diss += self.branch_e_pa[i] * loss;
            }
            (eps_new, q_new, stress, mean_stress * d_eps, diss)
        }

        /// Zero-alloc Sherman--Morrison implicit-midpoint stress-free recovery step.
        ///
        /// Preserves `sigma == 0` and exact energy conservation `U_new - U_old = -D`
        /// with zero external work to machine epsilon, subdivided so every branch
        /// remains strictly non-oscillatory (`dt_sub <= tau_min`).
        fn step_free_recovery(
            &self,
            eps_old: f64,
            q_old: &[f64; MAX_COMPONENT_PRONY_BRANCHES],
            dt_s: f64,
        ) -> (f64, [f64; MAX_COMPONENT_PRONY_BRANCHES], f64) {
            if self.branch_count == 0 || dt_s == 0.0 {
                return (0.0, [0.0; MAX_COMPONENT_PRONY_BRANCHES], 0.0);
            }
            let n_sub = if self.min_tau_s.is_finite() && self.min_tau_s > 0.0 {
                let ratio = dt_s / self.min_tau_s;
                if ratio <= 1.0 {
                    1_usize
                } else {
                    (ratio.ceil() as usize).clamp(1, 512)
                }
            } else {
                1_usize
            };
            let h = dt_s / (n_sub as f64);
            let mut eps = eps_old;
            let mut q = *q_old;
            let mut diss = 0.0;
            for _ in 0..n_sub {
                let mut rhs = 0.0;
                let mut denom = self.e_inf_pa;
                for i in 0..self.branch_count {
                    let alpha = 0.5 * h / self.branch_tau_s[i];
                    let c = 1.0 / (1.0 + alpha);
                    // Enforce exact zero stress at end:
                    // E_inf*(eps + d_eps) + sum E_i * ((1 - alpha)*q_i + d_eps)*c = 0.
                    rhs -= self.branch_e_pa[i] * (1.0 - alpha) * c * q[i];
                    denom += self.branch_e_pa[i] * c;
                }
                rhs -= self.e_inf_pa * eps;
                let d_eps = rhs / denom;
                let eps_next = eps + d_eps;
                for i in 0..self.branch_count {
                    let alpha = 0.5 * h / self.branch_tau_s[i];
                    let c = 1.0 / (1.0 + alpha);
                    let q_next = ((1.0 - alpha) * q[i] + d_eps) * c;
                    let q_mid = 0.5 * (q[i] + q_next);
                    diss += (self.branch_e_pa[i] * h / self.branch_tau_s[i]) * (q_mid * q_mid);
                    q[i] = q_next;
                }
                eps = eps_next;
            }
            (eps, q, diss)
        }

        fn validate_state(
            &self,
            state: &ElastomerPadComponentState,
        ) -> Result<(), ElastomerContactError> {
            require(
                state.branch_count == self.branch_count,
                "elastomer component state branch count mismatch",
            )?;
            require(
                state.platen_displacement_m.is_finite()
                    && state.pad_compression_m.is_finite()
                    && state.normal_force_n.is_finite()
                    && state.elapsed_s.is_finite()
                    && state.elapsed_s >= 0.0
                    && state.normal_force_n >= 0.0
                    && state.q[..self.branch_count].iter().all(|v| v.is_finite()),
                "nonfinite or invalid elastomer component state",
            )?;
            Ok(())
        }
    }

    impl Component for ElastomerContactPadComponent {
        type State = ElastomerPadComponentState;
        type Error = ElastomerContactError;

        const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
            owner: "fs-contact::elastomer_contact::ElastomerContactPadComponent",
            state_family: "unilateral-prony-elastomer-pad-v1",
            schema_grammar: "platen_m f64; pad_m f64; force_n f64; elapsed_s f64; branch_count u64; q[branch_count] f64",
            codec_grammar: "u64 tag, 4 f64 bits, u64 branch_count, branch_count f64 bits",
            codec_version: 1,
        });

        fn ports(&self) -> &[PortSpec] {
            &self.ports
        }

        fn class(&self) -> Class {
            Class::NonSmooth
        }

        fn stored_energy_j(
            &self,
            state: &ElastomerPadComponentState,
        ) -> Result<f64, ElastomerContactError> {
            self.validate_state(state)?;
            self.helmholtz_energy_j(state.pad_compression_m / self.thickness_m, &state.q)
        }

        fn propose(
            &self,
            old: &ElastomerPadComponentState,
            dt_s: f64,
            inputs: &[f64],
            new: &mut ElastomerPadComponentState,
            outputs: &mut [f64],
            cx: &Cx<'_>,
        ) -> Result<Proposal, ElastomerContactError> {
            cx.checkpoint()
                .map_err(|_| ElastomerContactError::Invalid("elastomer component step cancelled"))?;
            self.validate_state(old)?;
            require(
                dt_s.is_finite() && dt_s > 0.0,
                "positive finite dt_s required",
            )?;
            let &[v_platen, v_base, temperature_k] = inputs else {
                return Err(ElastomerContactError::Invalid(
                    "elastomer component requires 3 inputs [v_platen, v_base, temperature_k]",
                ));
            };
            require(
                outputs.len() == 5,
                "elastomer component requires 5 output slots",
            )?;
            require(
                v_platen.is_finite()
                    && v_base.is_finite()
                    && temperature_k.is_finite()
                    && temperature_k > 0.0,
                "finite velocities and positive temperature required",
            )?;
            let elapsed_new = old.elapsed_s + dt_s;
            require(
                elapsed_new <= self.limits.maximum_elapsed_s,
                "step exceeds authored elastomer elapsed-time limit",
            )?;

            let v_rel = v_platen - v_base;
            let du = dt_s * v_rel;
            let u0 = old.platen_displacement_m;
            let u1 = u0 + du;
            let eps0 = old.pad_compression_m / self.thickness_m;
            let u_old = self.helmholtz_energy_j(eps0, &old.q)?;

            let gap0 = old.pad_compression_m - u0;
            let start_detached = gap0 > 0.0 || (old.normal_force_n == 0.0 && du < 0.0);

            let (eps_end, q_end, stress_end, work_density, diss_density) = if start_detached {
                let (eps_f, q_f, d_f) = self.step_free_recovery(eps0, &old.q, dt_s);
                if eps_f * self.thickness_m >= u1 {
                    (eps_f, q_f, 0.0, 0.0, d_f)
                } else {
                    // Find re-contact instant via 56-step zero-alloc bisection.
                    let mut lo = 0.0_f64;
                    let mut hi = dt_s;
                    for _ in 0..56 {
                        let mid = 0.5 * (lo + hi);
                        if mid == lo || mid == hi {
                            break;
                        }
                        let (ef, _, _) = self.step_free_recovery(eps0, &old.q, mid);
                        let g = ef * self.thickness_m - (u0 + du * (mid / dt_s));
                        if g >= 0.0 {
                            lo = mid;
                        } else {
                            hi = mid;
                        }
                    }
                    let (eps_h, q_h, d_free) = self.step_free_recovery(eps0, &old.q, lo);
                    let dt_c = dt_s - lo;
                    let eps_target = u1 / self.thickness_m;
                    let (ec, qc, sc, wc, dc) = self.step_in_contact(eps_h, &q_h, eps_target, dt_c);
                    (ec, qc, sc.max(0.0), wc, d_free + dc)
                }
            } else {
                let eps_target = u1 / self.thickness_m;
                let (ec, qc, sc, wc, dc) = self.step_in_contact(eps0, &old.q, eps_target, dt_s);
                if sc >= 0.0 {
                    (ec, qc, sc, wc, dc)
                } else {
                    // Find viscoelastic lift-off instant via 56-step zero-alloc bisection.
                    let mut lo = 0.0_f64;
                    let mut hi = dt_s;
                    for _ in 0..56 {
                        let mid = 0.5 * (lo + hi);
                        if mid == lo || mid == hi {
                            break;
                        }
                        let eps_m = (u0 + du * (mid / dt_s)) / self.thickness_m;
                        let (_, _, sm, _, _) = self.step_in_contact(eps0, &old.q, eps_m, mid);
                        if sm >= 0.0 {
                            lo = mid;
                        } else {
                            hi = mid;
                        }
                    }
                    let eps_sep = (u0 + du * (lo / dt_s)) / self.thickness_m;
                    let (es, qs, _, wc_sep, dc_sep) =
                        self.step_in_contact(eps0, &old.q, eps_sep, lo);
                    // Project tiny bisection residual stress to exact 0 before free recovery.
                    let s_res = self.stress_pa(es, &qs);
                    let es_adj = es - s_res / self.e_inf_pa;
                    let (ef, qf, d_free) = self.step_free_recovery(es_adj, &qs, dt_s - lo);
                    (ef, qf, 0.0, wc_sep, dc_sep + d_free)
                }
            };

            require(
                eps_end >= self.limits.minimum_incremental_strain - 1.0e-12
                    && eps_end <= self.limits.maximum_incremental_strain + 1.0e-12,
                "elastomer strain exceeded authored model limits",
            )?;
            let strain_rate = (eps_end - eps0).abs() / dt_s;
            require(
                strain_rate <= self.limits.maximum_absolute_strain_rate_s * (1.0 + 1.0e-9),
                "elastomer strain rate exceeded authored model limits",
            )?;

            let pad_end = eps_end * self.thickness_m;
            let gap_end = (pad_end - u1).max(0.0);
            let force_end = (stress_end * self.area_m2).max(0.0);
            let work_j = work_density * self.volume_m3;
            let dissipated_j = (diss_density * self.volume_m3).max(0.0);
            let u_new = self.helmholtz_energy_j(eps_end, &q_end)?;
            let stored_change_j = u_new - u_old;

            let f_mean = if du != 0.0 {
                work_j / du
            } else {
                force_end
            };
            let heat_power_w = dissipated_j / dt_s;
            let entropy_generated_j_per_k = dissipated_j / temperature_k;
            let port_work_j = f_mean * du;
            let numerical_loss_j = (port_work_j - dissipated_j) - stored_change_j;
            let scale = u_old.abs()
                + u_new.abs()
                + work_j.abs()
                + dissipated_j.abs()
                + (dt_s * f_mean.abs() * (v_platen.abs() + v_base.abs()))
                + 1.0e-30;
            let energy_tolerance_j = 1.0e-8 * scale + 1.0e-15;

            *new = ElastomerPadComponentState {
                platen_displacement_m: u1,
                pad_compression_m: pad_end,
                normal_force_n: force_end,
                elapsed_s: elapsed_new,
                branch_count: self.branch_count,
                q: q_end,
            };
            outputs[0] = f_mean;
            outputs[1] = -f_mean;
            outputs[2] = -heat_power_w;
            outputs[3] = gap_end;
            outputs[4] = force_end;

            Ok(Proposal::Step(Receipt {
                stored_change_j,
                dissipated_j,
                numerical_loss_j,
                entropy_generated_j_per_k,
                energy_tolerance_j,
                residual: 0.0,
                tolerance: 0.0,
            }))
        }

        fn encode_state(&self, state: &ElastomerPadComponentState, words: &mut Vec<u64>) -> bool {
            if self.validate_state(state).is_err() {
                return false;
            }
            words.push(STATE_CODEC_TAG);
            words.push(state.platen_displacement_m.to_bits());
            words.push(state.pad_compression_m.to_bits());
            words.push(state.normal_force_n.to_bits());
            words.push(state.elapsed_s.to_bits());
            words.push(state.branch_count as u64);
            for i in 0..state.branch_count {
                words.push(state.q[i].to_bits());
            }
            true
        }

        fn decode_state(&self, words: &[u64]) -> Option<ElastomerPadComponentState> {
            if words.len() < 6 || words[0] != STATE_CODEC_TAG {
                return None;
            }
            let branch_count = usize::try_from(words[5]).ok()?;
            if branch_count != self.branch_count || words.len() != 6 + branch_count {
                return None;
            }
            let mut q = [0.0; MAX_COMPONENT_PRONY_BRANCHES];
            for i in 0..branch_count {
                q[i] = f64::from_bits(words[6 + i]);
            }
            let state = ElastomerPadComponentState {
                platen_displacement_m: f64::from_bits(words[1]),
                pad_compression_m: f64::from_bits(words[2]),
                normal_force_n: f64::from_bits(words[3]),
                elapsed_s: f64::from_bits(words[4]),
                branch_count,
                q,
            };
            self.validate_state(&state).ok()?;
            Some(state)
        }
    }
}

#[cfg(feature = "component")]
pub use component_impl::{
    ElastomerContactPadComponent, ElastomerPadComponentState, MAX_COMPONENT_PRONY_BRANCHES,
};
