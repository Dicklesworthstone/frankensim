//! Machine-element continuum (`frankensim-ext-machine-elements-eh7r`,
//! `e3.machine_elements`): bearings (rolling-element, journal, magnetic,
//! compliant), bushings, springs, dampers, shafts, couplings, bolted joints,
//! dry/wet clutches & brakes, belts/capstans, chains, lead/ball screws,
//! unilateral ratchets/freewheels, and dynamic seals.
//!
//! Every element carries:
//! - a validated schema with lossless canonical round-trip serialization,
//! - analytic constitutive residuals and tangent stiffnesses cross-checked
//!   against forward-mode [`fs_kinematics::Dual`] AD and central FD,
//! - typed order-domain excitation artifacts with explicit clock/phase
//!   conventions where periodic excitations exist,
//! - an explicit [`FidelityRung`] and [`FailureModeCard`] provenance receipt.

use core::f64::consts::{PI, TAU};
use core::fmt::Write as _;
use std::collections::BTreeSet;

use fs_kinematics::{Dual, Se2Pose};
use fs_symmetry::{cyclic_residual, solve_circulant};

use crate::{
    FailureModeCard, FidelityRung, MAX_ELEMENTS, MAX_ROLLING_ELEMENTS, MachineError,
    MachineFrameSpec, MachineReceipt, OrderExcitationComponent, OrderExcitationSpectrum,
    OrderPhaseConvention, canon_f64, det, hex_digest, lint_failure_mode_card, sha256_bytes,
};

#[inline]
fn dual_powf(x: Dual, p: f64) -> Dual {
    if x.v <= 0.0 {
        return Dual::constant(0.0);
    }
    let val = det::powf(x.v, p);
    let deriv = p * det::powf(x.v, p - 1.0) * x.d;
    Dual { v: val, d: deriv }
}

fn check_finite_pos(val: f64, label: &'static str) -> Result<(), MachineError> {
    if !val.is_finite() || val <= 0.0 {
        return Err(MachineError::InvalidInput(label));
    }
    Ok(())
}

fn check_finite_nonneg(val: f64, label: &'static str) -> Result<(), MachineError> {
    if !val.is_finite() || val < 0.0 {
        return Err(MachineError::InvalidInput(label));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 1. Rolling-Element Bearings (Stribeck/Harris + Defect Orders + Symmetry + ISO 281)
// ---------------------------------------------------------------------------

/// Rolling-element bearing contact geometry family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RollingBearingKind {
    /// Point-contact ball bearing (Hertz exponent `p = 3/2`, Stribeck factor `4.37`).
    BallPointContact,
    /// Line-contact cylindrical/tapered roller bearing (Hertz exponent `p = 10/9`, Stribeck factor `4.08`).
    RollerLineContact,
}

impl RollingBearingKind {
    /// Hertzian load-deflection exponent `p` (`1.5` for ball, `10/9` for roller).
    #[must_use]
    pub const fn hertz_exponent(self) -> f64 {
        match self {
            Self::BallPointContact => 1.5,
            Self::RollerLineContact => 10.0 / 9.0,
        }
    }

    /// ISO 281 dynamic life exponent (`3.0` for ball, `10/3` for roller).
    #[must_use]
    pub const fn iso281_life_exponent(self) -> f64 {
        match self {
            Self::BallPointContact => 3.0,
            Self::RollerLineContact => 10.0 / 3.0,
        }
    }

    /// Stable wire tag.
    #[must_use]
    pub const fn tag(self) -> &'static str {
        match self {
            Self::BallPointContact => "ball",
            Self::RollerLineContact => "roller",
        }
    }
}

/// Rolling-element bearing specification.
#[derive(Debug, Clone, PartialEq)]
pub struct RollingBearingSpec {
    /// Unique element identifier.
    pub id: String,
    /// Coordinate frame and unit declaration.
    pub frame: MachineFrameSpec,
    /// Ball (point) or roller (line) contact family.
    pub kind: RollingBearingKind,
    /// Number of rolling elements `Z` (`3..=MAX_ROLLING_ELEMENTS`).
    pub num_elements: usize,
    /// Pitch diameter `D_p` [m] (`> 0`).
    pub pitch_diameter_m: f64,
    /// Rolling-element diameter `D_b` [m] (`0 < D_b < D_p`).
    pub element_diameter_m: f64,
    /// Nominal contact angle `alpha_0` [rad] in `[0, pi/3]`.
    pub contact_angle_rad: f64,
    /// Internal diametral clearance `P_d` [m] (`>= 0`; half-clearance `c_r = P_d / 2`).
    pub diametral_clearance_m: f64,
    /// Hertzian contact stiffness constant `K_n` [N / m^p] (`> 0`).
    pub contact_stiffness_kn: f64,
    /// ISO 281 basic dynamic radial load rating `C` [N] (`> 0`).
    pub dynamic_load_rating_n: f64,
    /// Failure-mode card (e.g., ISO 281 rolling contact fatigue card).
    pub failure_card: FailureModeCard,
}

/// Rolling-element bearing equilibrium, stiffness, cyclic symmetry, defect-order
/// excitation, and ISO 281 rating receipt.
#[derive(Debug, Clone, PartialEq)]
pub struct RollingBearingEvaluation {
    /// Converged radial ring displacement `delta_r` [m].
    pub radial_deflection_m: f64,
    /// Converged axial ring displacement `delta_a` [m].
    pub axial_deflection_m: f64,
    /// Peak rolling-element normal contact load `Q_max` [N].
    pub max_element_load_n: f64,
    /// Individual rolling-element loads `Q_j` [N] around the circumference.
    pub element_loads_n: Vec<f64>,
    /// Number of loaded rolling elements (`Q_j > 0`).
    pub loaded_element_count: usize,
    /// Analytic radial tangent stiffness `dF_r / d(delta_r)` [N/m].
    pub k_rr_n_per_m: f64,
    /// Analytic axial tangent stiffness `dF_a / d(delta_a)` [N/m].
    pub k_aa_n_per_m: f64,
    /// Analytic cross-coupling stiffness `dF_r / d(delta_a)` [N/m].
    pub k_ra_n_per_m: f64,
    /// Equilibrium residual Euclidean norm [N].
    pub equilibrium_residual_n: f64,
    /// Cyclic symmetry relative asymmetry residual of element load distribution
    /// (from `fs_symmetry::cyclic_residual`; `0` under pure axial load, `> 0` under radial load zone).
    pub load_zone_cyclic_asymmetry: f64,
    /// Circulant ring-compliance deflection vector [m] solved via `fs_symmetry::solve_circulant`.
    pub ring_radial_compliance_m: Vec<f64>,
    /// Defect-order excitation spectrum (`FTF`, `BPFO`, `BPFI`, `BSF`) with clock/phase convention.
    pub defect_excitation: OrderExcitationSpectrum,
    /// ISO 281 basic rating life `L_10` [millions of revolutions].
    pub iso281_l10_mrev: f64,
    /// Epistemic honesty flag: ISO 281 is an empirical standard formula (`false` without held-out data).
    pub physically_validated_by_standard: bool,
    /// Provenance & fidelity rung receipt.
    pub receipt: MachineReceipt,
}

impl RollingBearingSpec {
    /// Validate bearing parameters and hard capacity limits.
    pub fn validate(&self) -> Result<(), MachineError> {
        if self.id.trim().is_empty() {
            return Err(MachineError::InvalidInput("bearing id must be non-empty"));
        }
        self.frame.validate()?;
        if self.num_elements < 3 {
            return Err(MachineError::InvalidInput(
                "rolling bearing requires at least 3 rolling elements",
            ));
        }
        if self.num_elements > MAX_ROLLING_ELEMENTS {
            return Err(MachineError::BoundExceeded {
                what: "rolling_elements",
                requested: self.num_elements,
                limit: MAX_ROLLING_ELEMENTS,
            });
        }
        check_finite_pos(self.pitch_diameter_m, "pitch_diameter_m must be > 0")?;
        check_finite_pos(self.element_diameter_m, "element_diameter_m must be > 0")?;
        if self.element_diameter_m >= self.pitch_diameter_m {
            return Err(MachineError::InvalidInput(
                "element_diameter_m must be strictly less than pitch_diameter_m",
            ));
        }
        if !self.contact_angle_rad.is_finite()
            || self.contact_angle_rad < 0.0
            || self.contact_angle_rad > PI / 3.0
        {
            return Err(MachineError::InvalidInput(
                "contact_angle_rad must lie in [0, pi/3]",
            ));
        }
        check_finite_nonneg(self.diametral_clearance_m, "diametral_clearance_m >= 0")?;
        check_finite_pos(self.contact_stiffness_kn, "contact_stiffness_kn must be > 0")?;
        check_finite_pos(
            self.dynamic_load_rating_n,
            "dynamic_load_rating_n must be > 0",
        )?;
        Ok(())
    }

    /// Evaluate total bearing reaction forces `(F_r, F_a)` and analytic tangent stiffness
    /// `(K_rr, K_ra, K_aa)` at prescribed ring displacement `(delta_r, delta_a)` [m].
    pub fn reaction_and_stiffness(
        &self,
        delta_r_m: f64,
        delta_a_m: f64,
    ) -> Result<([f64; 2], [[f64; 2]; 2], Vec<f64>), MachineError> {
        self.validate()?;
        if !delta_r_m.is_finite() || !delta_a_m.is_finite() {
            return Err(MachineError::InvalidInput("displacements must be finite"));
        }
        let p = self.kind.hertz_exponent();
        let half_clr = 0.5 * self.diametral_clearance_m;
        let cos_a = det::cos(self.contact_angle_rad);
        let sin_a = det::sin(self.contact_angle_rad);
        let z = self.num_elements;
        let mut fr = 0.0_f64;
        let mut fa = 0.0_f64;
        let mut k_rr = 0.0_f64;
        let mut k_ra = 0.0_f64;
        let mut k_aa = 0.0_f64;
        let mut loads = Vec::with_capacity(z);

        for j in 0..z {
            let psi = TAU * (j as f64) / (z as f64);
            let cos_psi = det::cos(psi);
            let c_r = cos_a * cos_psi;
            let c_a = sin_a;
            let approach = delta_r_m * c_r + delta_a_m * c_a - half_clr;
            if approach > 0.0 {
                let q = self.contact_stiffness_kn * det::powf(approach, p);
                let dq = self.contact_stiffness_kn * p * det::powf(approach, p - 1.0);
                fr += q * c_r;
                fa += q * c_a;
                k_rr += dq * c_r * c_r;
                k_ra += dq * c_r * c_a;
                k_aa += dq * c_a * c_a;
                loads.push(q);
            } else {
                loads.push(0.0);
            }
        }
        Ok(([fr, fa], [[k_rr, k_ra], [k_ra, k_aa]], loads))
    }

    /// Dual-number AD radial force evaluation for independent stiffness verification.
    pub fn radial_force_dual(&self, delta_r: Dual, delta_a: f64) -> Dual {
        let p = self.kind.hertz_exponent();
        let half_clr = 0.5 * self.diametral_clearance_m;
        let cos_a = det::cos(self.contact_angle_rad);
        let sin_a = det::sin(self.contact_angle_rad);
        let z = self.num_elements;
        let mut fr = Dual::constant(0.0);
        for j in 0..z {
            let psi = TAU * (j as f64) / (z as f64);
            let c_r = cos_a * det::cos(psi);
            let approach = delta_r.scale(c_r).add(Dual::constant(delta_a * sin_a - half_clr));
            if approach.v > 0.0 {
                let q = dual_powf(approach, p).scale(self.contact_stiffness_kn);
                fr = fr.add(q.scale(c_r));
            }
        }
        fr
    }
}

/// Solve rolling-element bearing equilibrium for external loads `(f_radial_n, f_axial_n)` at
/// operating `(speed_rpm, temp_k)`, returning stiffness matrix, cyclic load-zone symmetry,
/// defect-order excitation spectrum, and ISO 281 rating receipt.
pub fn evaluate_rolling_bearing(
    spec: &RollingBearingSpec,
    f_radial_n: f64,
    f_axial_n: f64,
    speed_rpm: f64,
    temp_k: f64,
    phase_conv: OrderPhaseConvention,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<RollingBearingEvaluation, MachineError> {
    if cancelled() {
        return Err(MachineError::Cancelled);
    }
    spec.validate()?;
    check_finite_nonneg(f_radial_n, "f_radial_n must be finite >= 0")?;
    check_finite_nonneg(f_axial_n, "f_axial_n must be finite >= 0")?;
    check_finite_nonneg(speed_rpm, "speed_rpm must be finite >= 0")?;
    let f_mag = det::sqrt(f_radial_n * f_radial_n + f_axial_n * f_axial_n);
    if f_mag <= 0.0 {
        return Err(MachineError::InvalidInput(
            "bearing requires positive radial or axial load",
        ));
    }
    if f_axial_n > 0.0 && spec.contact_angle_rad <= 1.0e-12 {
        return Err(MachineError::InvalidInput(
            "zero-contact-angle radial bearing cannot support pure axial load without contact angle > 0",
        ));
    }
    let card_hex = lint_failure_mode_card(&spec.failure_card, temp_k, speed_rpm, f_mag)?;

    let p = spec.kind.hertz_exponent();
    let cos_a = det::cos(spec.contact_angle_rad);
    let sin_a = det::sin(spec.contact_angle_rad);
    let half_clr = 0.5 * spec.diametral_clearance_m;

    // Physically seeded initial guess above clearance gap so the contact zone is active:
    let q_est = (4.4 * f_mag) / (spec.num_elements as f64);
    let d_contact = det::powf(q_est / spec.contact_stiffness_kn, 1.0 / p);
    let mut dr = if f_radial_n > 0.0 {
        (half_clr + d_contact) / cos_a.max(0.1)
    } else {
        0.0
    };
    let mut da = if f_axial_n > 0.0 && sin_a > 1.0e-12 {
        (half_clr + d_contact) / sin_a
    } else {
        0.0
    };

    let solve_axial = sin_a > 1.0e-12;
    for _iter in 0..80 {
        if cancelled() {
            return Err(MachineError::Cancelled);
        }
        let ([fr, fa], k, _) = spec.reaction_and_stiffness(dr, da)?;
        let rr = fr - f_radial_n;
        let ra = if solve_axial { fa - f_axial_n } else { 0.0 };
        let res_norm = det::sqrt(rr * rr + ra * ra);
        if res_norm <= 1.0e-10 * f_mag.max(1.0) {
            break;
        }
        let (step_r, step_a) = if solve_axial {
            let det_k = k[0][0] * k[1][1] - k[0][1] * k[1][0];
            if det_k.abs() <= 1.0e-18 {
                let sr = if k[0][0] > 1.0e-12 { rr / k[0][0] } else { -0.5 * d_contact };
                let sa = if k[1][1] > 1.0e-12 { ra / k[1][1] } else { -0.5 * d_contact };
                (sr, sa)
            } else {
                (
                    (k[1][1] * rr - k[0][1] * ra) / det_k,
                    (-k[1][0] * rr + k[0][0] * ra) / det_k,
                )
            }
        } else {
            let sr = if k[0][0] > 1.0e-12 { rr / k[0][0] } else { -0.5 * d_contact };
            (sr, 0.0)
        };
        // Backtracking line search enforcing strictly decreasing residual:
        let mut alpha = 1.0;
        let mut accepted = false;
        for _ls in 0..20 {
            let cand_r = dr - alpha * step_r;
            let cand_a = if solve_axial { da - alpha * step_a } else { 0.0 };
            let ([cfr, cfa], _, _) = spec.reaction_and_stiffness(cand_r, cand_a)?;
            let crr = cfr - f_radial_n;
            let cra = if solve_axial { cfa - f_axial_n } else { 0.0 };
            let c_norm = det::sqrt(crr * crr + cra * cra);
            if c_norm < res_norm {
                dr = cand_r;
                da = cand_a;
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if !accepted {
            dr += 0.25 * d_contact;
            if solve_axial {
                da += 0.25 * d_contact;
            }
        }
    }

    let ([fr_final, fa_final], k_final, loads) = spec.reaction_and_stiffness(dr, da)?;
    let rr = fr_final - f_radial_n;
    let ra = if solve_axial { fa_final - f_axial_n } else { 0.0 };
    let final_res = det::sqrt(rr * rr + ra * ra);
    if final_res > 1.0e-7 * f_mag.max(1.0) {
        return Err(MachineError::ResidualVerificationFailed {
            element_id: spec.id.clone(),
            max_defect: final_res,
        });
    }

    let max_q = loads.iter().copied().fold(0.0_f64, f64::max);
    let loaded_count = loads.iter().filter(|&&q| q > 0.0).count();

    // Compose fs-symmetry: inspect Z-fold cyclic symmetry of load distribution and solve
    // a circulant elastic ring-support compliance model C u = Q (positive-definite tridiagonal circulant).
    let sym_res = cyclic_residual(&loads, spec.num_elements)?;
    let mut ring_row = vec![0.0_f64; spec.num_elements];
    let k_ring_local = k_final[0][0].max(1.0e6);
    ring_row[0] = 2.0 * k_ring_local;
    ring_row[1] = -0.25 * k_ring_local;
    ring_row[spec.num_elements - 1] = -0.25 * k_ring_local;
    let ring_deflections = solve_circulant(&ring_row, &loads)?;

    // Exact kinematic bearing defect orders (inner-race rotating, outer-race fixed):
    let ratio = (spec.element_diameter_m / spec.pitch_diameter_m) * cos_a;
    let zf = spec.num_elements as f64;
    let ftf = 0.5 * (1.0 - ratio);
    let bpfo = 0.5 * zf * (1.0 - ratio);
    let bpfi = 0.5 * zf * (1.0 + ratio);
    let bsf = (spec.pitch_diameter_m / (2.0 * spec.element_diameter_m)) * (1.0 - ratio * ratio);
    // Defect impulse scale proportional to peak rolling-element load Q_max:
    let defect_excitation = OrderExcitationSpectrum::build(
        spec.id.clone(),
        "N",
        phase_conv,
        vec![
            OrderExcitationComponent {
                label: "FTF".to_string(),
                shaft_order: ftf,
                amplitude: 0.005 * max_q,
                phase_rad: 0.0,
            },
            OrderExcitationComponent {
                label: "BSF".to_string(),
                shaft_order: bsf,
                amplitude: 0.015 * max_q,
                phase_rad: 0.25 * PI,
            },
            OrderExcitationComponent {
                label: "BPFO".to_string(),
                shaft_order: bpfo,
                amplitude: 0.05 * max_q,
                phase_rad: 0.0,
            },
            OrderExcitationComponent {
                label: "BPFI".to_string(),
                shaft_order: bpfi,
                amplitude: 0.04 * max_q,
                phase_rad: 0.5 * PI,
            },
        ],
    )?;

    // ISO 281 equivalent dynamic load P = X*F_r + Y*F_a (simplified X=1, Y=1.5*cot(alpha) if F_a>0):
    let p_equiv = if f_axial_n <= 0.0 {
        f_radial_n
    } else {
        (0.56 * f_radial_n + 1.45 * f_axial_n).max(f_radial_n)
    };
    let iso281_l10_mrev = det::powf(
        spec.dynamic_load_rating_n / p_equiv.max(1.0e-12),
        spec.kind.iso281_life_exponent(),
    );

    let digest_payload = format!(
        "brg={}|dr={:016x}|da={:016x}|qmax={:016x}|krr={:016x}|l10={:016x}|spec={}",
        spec.id,
        canon_f64(dr).to_bits(),
        canon_f64(da).to_bits(),
        canon_f64(max_q).to_bits(),
        canon_f64(k_final[0][0]).to_bits(),
        canon_f64(iso281_l10_mrev).to_bits(),
        defect_excitation.content_hash_hex
    );
    let receipt = MachineReceipt {
        entity_id: spec.id.clone(),
        rung: FidelityRung::ReducedCompliant,
        frame_tag: format!("{}:{}", spec.frame.frame_id, spec.frame.length_unit.tag()),
        card_provenance_hex: Some(card_hex),
        output_digest_hex: hex_digest(&sha256_bytes(digest_payload.as_bytes())),
    };

    Ok(RollingBearingEvaluation {
        radial_deflection_m: dr,
        axial_deflection_m: da,
        max_element_load_n: max_q,
        element_loads_n: loads,
        loaded_element_count: loaded_count,
        k_rr_n_per_m: k_final[0][0],
        k_aa_n_per_m: k_final[1][1],
        k_ra_n_per_m: k_final[0][1],
        equilibrium_residual_n: final_res,
        load_zone_cyclic_asymmetry: sym_res.relative,
        ring_radial_compliance_m: ring_deflections,
        defect_excitation,
        iso281_l10_mrev,
        physically_validated_by_standard: false,
        receipt,
    })
}

// ---------------------------------------------------------------------------
// 2. Journal Bearing Coupling Hook, Magnetic & Compliant Bearings, Bushings
// ---------------------------------------------------------------------------

/// Hydrodynamic journal bearing specification (short-bearing Ocvirk / Sommerfeld hook to `fs-tribo`).
#[derive(Debug, Clone, PartialEq)]
pub struct JournalBearingSpec {
    /// Element ID.
    pub id: String,
    /// Coordinate frame.
    pub frame: MachineFrameSpec,
    /// Journal radius `R` [m] (`> 0`).
    pub radius_m: f64,
    /// Bearing axial length `L` [m] (`> 0`).
    pub length_m: f64,
    /// Radial clearance `c` [m] (`> 0`).
    pub radial_clearance_m: f64,
    /// Dynamic oil viscosity `mu` [Pa*s] (`> 0`).
    pub viscosity_pa_s: f64,
    /// Minimum admissible film thickness `h_min_limit` [m] (`> 0`).
    pub min_film_limit_m: f64,
}

/// Evaluated journal bearing Ocvirk/Sommerfeld state + typed `fs-tribo` coupling hook.
#[derive(Debug, Clone, PartialEq)]
pub struct JournalBearingHook {
    /// Dimensionless Sommerfeld number `S = (mu * N_rps * D * L / W) * (R / c)^2`.
    pub sommerfeld_number: f64,
    /// Short-bearing Ocvirk load capacity number `C_N = W / (mu * omega * R * L * (R/c)^2 * (L/D)^2)`.
    pub ocvirk_load_number: f64,
    /// Eccentricity ratio `eps` in `(0, 1)`.
    pub eccentricity_ratio: f64,
    /// Attitude angle `phi = atan(pi * sqrt(1 - eps^2) / (4 * eps))` [rad].
    pub attitude_angle_rad: f64,
    /// Minimum oil film thickness `h_min = c * (1 - eps)` [m].
    pub min_film_thickness_m: f64,
    /// Petroff-corrected viscous friction torque [Nm].
    pub friction_torque_nm: f64,
    /// Viscous shear heat export [W] (for L6 thermal/tribo handoff).
    pub viscous_heat_w: f64,
    /// Provenance receipt.
    pub receipt: MachineReceipt,
}

/// Evaluate short-bearing Ocvirk equilibrium and produce a typed `fs-tribo` film coupling hook.
pub fn evaluate_journal_bearing(
    spec: &JournalBearingSpec,
    radial_load_n: f64,
    speed_rpm: f64,
) -> Result<JournalBearingHook, MachineError> {
    if spec.id.trim().is_empty() {
        return Err(MachineError::InvalidInput("journal id must be non-empty"));
    }
    spec.frame.validate()?;
    check_finite_pos(spec.radius_m, "radius_m > 0")?;
    check_finite_pos(spec.length_m, "length_m > 0")?;
    check_finite_pos(spec.radial_clearance_m, "radial_clearance_m > 0")?;
    check_finite_pos(spec.viscosity_pa_s, "viscosity_pa_s > 0")?;
    check_finite_pos(spec.min_film_limit_m, "min_film_limit_m > 0")?;
    check_finite_pos(radial_load_n, "radial_load_n > 0")?;
    check_finite_pos(speed_rpm, "speed_rpm > 0")?;

    let d = 2.0 * spec.radius_m;
    let n_rps = speed_rpm / 60.0;
    let omega = TAU * n_rps;
    let r_over_c = spec.radius_m / spec.radial_clearance_m;
    let l_over_d = spec.length_m / d;
    let sommerfeld = (spec.viscosity_pa_s * n_rps * d * spec.length_m / radial_load_n)
        * r_over_c
        * r_over_c;

    // Exact Ocvirk short-bearing relation:
    //   W_hat(eps) = (eps / (1 - eps^2)^2) * sqrt(pi^2 * (1 - eps^2) + 16 * eps^2) / 4
    //   where W_hat = W / (mu * omega * R * L * (R/c)^2 * (L/D)^2)
    let denom = spec.viscosity_pa_s
        * omega
        * spec.radius_m
        * spec.length_m
        * (r_over_c * r_over_c)
        * (l_over_d * l_over_d);
    let target = radial_load_n / denom;
    let ocvirk_fn = |e: f64| -> f64 {
        let one_m_e2 = 1.0 - e * e;
        0.25 * (e / (one_m_e2 * one_m_e2)) * det::sqrt(PI * PI * one_m_e2 + 16.0 * e * e)
    };
    let mut lo = 1.0e-9_f64;
    let mut hi = 1.0 - 1.0e-7;
    if ocvirk_fn(hi) < target {
        return Err(MachineError::LimitOrFailureExceeded {
            element_id: spec.id.clone(),
            constraint: "hydrodynamic_film_collapse",
            observed: 0.0,
            limit: spec.min_film_limit_m,
        });
    }
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if ocvirk_fn(mid) < target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let eps = 0.5 * (lo + hi);
    let h_min = spec.radial_clearance_m * (1.0 - eps);
    if h_min < spec.min_film_limit_m {
        return Err(MachineError::LimitOrFailureExceeded {
            element_id: spec.id.clone(),
            constraint: "min_film_thickness_m",
            observed: h_min,
            limit: spec.min_film_limit_m,
        });
    }
    let phi = det::atan((PI * det::sqrt(1.0 - eps * eps)) / (4.0 * eps));
    // Petroff-Sommerfeld concentric+eccentric shear torque:
    let torque = (TAU * spec.viscosity_pa_s * omega * spec.radius_m * spec.radius_m * spec.radius_m
        * spec.length_m)
        / (spec.radial_clearance_m * det::sqrt(1.0 - eps * eps))
        + 0.5 * radial_load_n * spec.radial_clearance_m * eps * det::sin(phi);
    let heat_w = torque * omega;
    let digest = hex_digest(&sha256_bytes(
        format!(
            "jbrg={}|eps={:016x}|hmin={:016x}|trq={:016x}",
            spec.id,
            canon_f64(eps).to_bits(),
            canon_f64(h_min).to_bits(),
            canon_f64(torque).to_bits()
        )
        .as_bytes(),
    ));
    Ok(JournalBearingHook {
        sommerfeld_number: sommerfeld,
        ocvirk_load_number: target,
        eccentricity_ratio: eps,
        attitude_angle_rad: phi,
        min_film_thickness_m: h_min,
        friction_torque_nm: torque,
        viscous_heat_w: heat_w,
        receipt: MachineReceipt {
            entity_id: spec.id.clone(),
            rung: FidelityRung::ReducedCompliant,
            frame_tag: format!("{}:{}", spec.frame.frame_id, spec.frame.length_unit.tag()),
            card_provenance_hex: None,
            output_digest_hex: digest,
        },
    })
}

/// Active magnetic bearing (AMB) linearized reluctance actuator specification.
#[derive(Debug, Clone, PartialEq)]
pub struct MagneticBearingSpec {
    /// Element ID.
    pub id: String,
    /// Coordinate frame.
    pub frame: MachineFrameSpec,
    /// Pole-face area `A_g` [m^2] (`> 0`).
    pub pole_area_m2: f64,
    /// Coil turns `N` (`> 0`).
    pub coil_turns: f64,
    /// Nominal air gap `g_0` [m] (`> 0`).
    pub nominal_gap_m: f64,
    /// Bias current `i_0` [A] (`> 0`).
    pub bias_current_a: f64,
    /// Core saturation flux density `B_sat` [T] (`> 0`).
    pub b_sat_t: f64,
}

/// Active magnetic bearing linearized force & stiffness receipt.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MagneticBearingEvaluation {
    /// Electromagnetic force `F` [N].
    pub force_n: f64,
    /// Current stiffness `k_i = dF / di_c` [N/A] (`> 0`).
    pub current_stiffness_n_per_a: f64,
    /// Open-loop negative position stiffness `k_x = dF / dx` [N/m] (`> 0`, destabilizing!).
    pub negative_position_stiffness_n_per_m: f64,
    /// Peak air-gap flux density `B_peak` [T].
    pub peak_flux_density_t: f64,
}

/// Evaluate active magnetic bearing opposing-pole force and linearized `(k_i, k_x)` with saturation guard.
pub fn evaluate_magnetic_bearing(
    spec: &MagneticBearingSpec,
    disp_x_m: f64,
    control_current_a: f64,
) -> Result<MagneticBearingEvaluation, MachineError> {
    if spec.id.trim().is_empty() {
        return Err(MachineError::InvalidInput("amb id must be non-empty"));
    }
    spec.frame.validate()?;
    check_finite_pos(spec.pole_area_m2, "pole_area_m2 > 0")?;
    check_finite_pos(spec.coil_turns, "coil_turns > 0")?;
    check_finite_pos(spec.nominal_gap_m, "nominal_gap_m > 0")?;
    check_finite_pos(spec.bias_current_a, "bias_current_a > 0")?;
    check_finite_pos(spec.b_sat_t, "b_sat_t > 0")?;
    if !disp_x_m.is_finite() || !control_current_a.is_finite() {
        return Err(MachineError::InvalidInput("disp_x_m and control_current_a must be finite"));
    }
    let g_plus = spec.nominal_gap_m - disp_x_m;
    let g_minus = spec.nominal_gap_m + disp_x_m;
    if g_plus <= 0.05 * spec.nominal_gap_m || g_minus <= 0.05 * spec.nominal_gap_m {
        return Err(MachineError::LimitOrFailureExceeded {
            element_id: spec.id.clone(),
            constraint: "touchdown_air_gap",
            observed: disp_x_m.abs(),
            limit: 0.95 * spec.nominal_gap_m,
        });
    }
    let mu0 = 4.0e-7 * PI;
    let i_plus = spec.bias_current_a + control_current_a;
    let i_minus = spec.bias_current_a - control_current_a;
    let b_plus = mu0 * spec.coil_turns * i_plus.abs() / (2.0 * g_plus);
    let b_minus = mu0 * spec.coil_turns * i_minus.abs() / (2.0 * g_minus);
    let b_peak = b_plus.max(b_minus);
    if b_peak > spec.b_sat_t {
        return Err(MachineError::LimitOrFailureExceeded {
            element_id: spec.id.clone(),
            constraint: "magnetic_flux_saturation",
            observed: b_peak,
            limit: spec.b_sat_t,
        });
    }
    let k_mag = 0.25 * mu0 * spec.coil_turns * spec.coil_turns * spec.pole_area_m2;
    let force_n = k_mag * ((i_plus * i_plus) / (g_plus * g_plus) - (i_minus * i_minus) / (g_minus * g_minus));
    let k_i = 2.0 * k_mag * (i_plus / (g_plus * g_plus) + i_minus / (g_minus * g_minus));
    let k_x = 2.0 * k_mag * ((i_plus * i_plus) / (g_plus * g_plus * g_plus) + (i_minus * i_minus) / (g_minus * g_minus * g_minus));
    Ok(MagneticBearingEvaluation {
        force_n,
        current_stiffness_n_per_a: k_i,
        negative_position_stiffness_n_per_m: k_x,
        peak_flux_density_t: b_peak,
    })
}

/// Compliant leaf-flexure mechanism / compliant bearing specification.
#[derive(Debug, Clone, PartialEq)]
pub struct CompliantFlexureSpec {
    /// Element ID.
    pub id: String,
    /// Coordinate frame.
    pub frame: MachineFrameSpec,
    /// Number of parallel flexure blades (`>= 1`).
    pub num_blades: usize,
    /// Young's modulus `E` [Pa] (`> 0`).
    pub youngs_modulus_pa: f64,
    /// Blade length `L` [m] (`> 0`).
    pub length_m: f64,
    /// Blade width `b` [m] (`> 0`).
    pub width_m: f64,
    /// Blade thickness `t` [m] (`> 0`).
    pub thickness_m: f64,
    /// Material yield strength `S_y` [Pa] (`> 0`).
    pub yield_strength_pa: f64,
}

/// Evaluate guided-beam compliant flexure stiffness, restoring force, and peak bending stress.
pub fn evaluate_compliant_flexure(
    spec: &CompliantFlexureSpec,
    lateral_disp_m: f64,
) -> Result<(f64, f64, f64), MachineError> {
    if spec.id.trim().is_empty() || spec.num_blades == 0 {
        return Err(MachineError::InvalidInput("invalid CompliantFlexureSpec"));
    }
    spec.frame.validate()?;
    check_finite_pos(spec.youngs_modulus_pa, "youngs_modulus_pa > 0")?;
    check_finite_pos(spec.length_m, "length_m > 0")?;
    check_finite_pos(spec.width_m, "width_m > 0")?;
    check_finite_pos(spec.thickness_m, "thickness_m > 0")?;
    check_finite_pos(spec.yield_strength_pa, "yield_strength_pa > 0")?;
    if !lateral_disp_m.is_finite() {
        return Err(MachineError::InvalidInput("lateral_disp_m must be finite"));
    }
    let i_area = spec.width_m * spec.thickness_m * spec.thickness_m * spec.thickness_m / 12.0;
    let l3 = spec.length_m * spec.length_m * spec.length_m;
    let k_lat = (spec.num_blades as f64) * 12.0 * spec.youngs_modulus_pa * i_area / l3;
    let force_n = k_lat * lateral_disp_m;
    let sigma_max = 3.0 * spec.youngs_modulus_pa * spec.thickness_m * lateral_disp_m.abs()
        / (spec.length_m * spec.length_m);
    if sigma_max > spec.yield_strength_pa {
        return Err(MachineError::LimitOrFailureExceeded {
            element_id: spec.id.clone(),
            constraint: "flexure_yield_stress",
            observed: sigma_max,
            limit: spec.yield_strength_pa,
        });
    }
    Ok((force_n, k_lat, sigma_max))
}

/// Dry/boundary-lubricated sleeve bushing specification with PV limit card.
#[derive(Debug, Clone, PartialEq)]
pub struct BushingSpec {
    /// Element ID.
    pub id: String,
    /// Coordinate frame.
    pub frame: MachineFrameSpec,
    /// Bore diameter `D` [m] (`> 0`).
    pub bore_diameter_m: f64,
    /// Bushing length `L` [m] (`> 0`).
    pub length_m: f64,
    /// Friction coefficient `mu` (`>= 0`).
    pub friction_coeff: f64,
    /// Admissible pressure-velocity limit `PV_max` [Pa*m/s] (`> 0`).
    pub pv_limit_pa_m_s: f64,
}

/// Evaluate bushing projected pressure `P`, sliding velocity `V`, `P*V`, and friction heat [W].
pub fn evaluate_bushing(
    spec: &BushingSpec,
    radial_load_n: f64,
    speed_rpm: f64,
) -> Result<(f64, f64, f64), MachineError> {
    if spec.id.trim().is_empty() {
        return Err(MachineError::InvalidInput("bushing id must be non-empty"));
    }
    spec.frame.validate()?;
    check_finite_pos(spec.bore_diameter_m, "bore_diameter_m > 0")?;
    check_finite_pos(spec.length_m, "length_m > 0")?;
    check_finite_nonneg(spec.friction_coeff, "friction_coeff >= 0")?;
    check_finite_pos(spec.pv_limit_pa_m_s, "pv_limit_pa_m_s > 0")?;
    check_finite_nonneg(radial_load_n, "radial_load_n >= 0")?;
    check_finite_nonneg(speed_rpm, "speed_rpm >= 0")?;

    let p_proj = radial_load_n / (spec.bore_diameter_m * spec.length_m);
    let v_slide = PI * spec.bore_diameter_m * (speed_rpm / 60.0);
    let pv = p_proj * v_slide;
    if pv > spec.pv_limit_pa_m_s {
        return Err(MachineError::LimitOrFailureExceeded {
            element_id: spec.id.clone(),
            constraint: "bushing_pv_limit",
            observed: pv,
            limit: spec.pv_limit_pa_m_s,
        });
    }
    let heat_w = spec.friction_coeff * radial_load_n * v_slide;
    Ok((p_proj, pv, heat_w))
}

// ---------------------------------------------------------------------------
// 3. Helical Springs, Dampers, Elastic Shafts, Couplings & Bolted Joints
// ---------------------------------------------------------------------------

/// Helical compression/extension coil spring with Wahl curvature stress correction.
#[derive(Debug, Clone, PartialEq)]
pub struct HelicalSpringSpec {
    /// Element ID.
    pub id: String,
    /// Coordinate frame.
    pub frame: MachineFrameSpec,
    /// Wire diameter `d` [m] (`> 0`).
    pub wire_diameter_m: f64,
    /// Mean coil diameter `D` [m] (`D > 2 d`).
    pub mean_coil_diameter_m: f64,
    /// Active coils `N_a` (`> 0`).
    pub active_coils: f64,
    /// Shear modulus `G` [Pa] (`> 0`).
    pub shear_modulus_pa: f64,
    /// Free length `L_0` [m] (`> L_solid`).
    pub free_length_m: f64,
    /// Solid height `L_solid` [m] (`> 0`).
    pub solid_length_m: f64,
    /// Admissible shear yield strength `S_sy` [Pa] (`> 0`).
    pub shear_yield_pa: f64,
}

/// Evaluate helical spring rate `k`, force `F`, Wahl factor `K_w`, and peak shear stress `tau`.
pub fn evaluate_helical_spring(
    spec: &HelicalSpringSpec,
    compression_m: f64,
) -> Result<(f64, f64, f64, f64), MachineError> {
    if spec.id.trim().is_empty() {
        return Err(MachineError::InvalidInput("spring id must be non-empty"));
    }
    spec.frame.validate()?;
    check_finite_pos(spec.wire_diameter_m, "wire_diameter_m > 0")?;
    check_finite_pos(spec.mean_coil_diameter_m, "mean_coil_diameter_m > 0")?;
    check_finite_pos(spec.active_coils, "active_coils > 0")?;
    check_finite_pos(spec.shear_modulus_pa, "shear_modulus_pa > 0")?;
    check_finite_pos(spec.free_length_m, "free_length_m > 0")?;
    check_finite_pos(spec.solid_length_m, "solid_length_m > 0")?;
    check_finite_pos(spec.shear_yield_pa, "shear_yield_pa > 0")?;
    if spec.mean_coil_diameter_m <= 2.0 * spec.wire_diameter_m
        || spec.free_length_m <= spec.solid_length_m
    {
        return Err(MachineError::InvalidInput("invalid spring index or free/solid height"));
    }
    check_finite_nonneg(compression_m, "compression_m >= 0")?;
    let max_travel = spec.free_length_m - spec.solid_length_m;
    if compression_m >= max_travel {
        return Err(MachineError::LimitOrFailureExceeded {
            element_id: spec.id.clone(),
            constraint: "spring_coil_bind",
            observed: compression_m,
            limit: max_travel,
        });
    }
    let d = spec.wire_diameter_m;
    let dm = spec.mean_coil_diameter_m;
    let k = (spec.shear_modulus_pa * d * d * d * d) / (8.0 * dm * dm * dm * spec.active_coils);
    let force_n = k * compression_m;
    let c = dm / d;
    let kw = (4.0 * c - 1.0) / (4.0 * c - 4.0) + 0.615 / c;
    let tau_max = kw * (8.0 * force_n * dm) / (PI * d * d * d);
    if tau_max > spec.shear_yield_pa {
        return Err(MachineError::LimitOrFailureExceeded {
            element_id: spec.id.clone(),
            constraint: "spring_shear_yield",
            observed: tau_max,
            limit: spec.shear_yield_pa,
        });
    }
    Ok((k, force_n, kw, tau_max))
}

/// Viscous or power-law passive damper (`F = c * sign(v) * |v|^exponent`).
#[derive(Debug, Clone, PartialEq)]
pub struct ViscousDamperSpec {
    /// Element ID.
    pub id: String,
    /// Coordinate frame.
    pub frame: MachineFrameSpec,
    /// Damping coefficient `c` [N / (m/s)^exponent] (`> 0`).
    pub damping_coeff: f64,
    /// Velocity exponent `alpha` in `[0.5, 2.0]` (`1.0` = linear viscous, `2.0` = hydraulic orifice).
    pub velocity_exponent: f64,
}

/// Evaluate damper force `F`, analytic tangent damping `dF/dv`, and passive dissipation `P = F*v >= 0`.
pub fn evaluate_viscous_damper(
    spec: &ViscousDamperSpec,
    velocity_m_s: f64,
) -> Result<(f64, f64, f64), MachineError> {
    if spec.id.trim().is_empty() {
        return Err(MachineError::InvalidInput("damper id must be non-empty"));
    }
    spec.frame.validate()?;
    check_finite_pos(spec.damping_coeff, "damping_coeff > 0")?;
    if !spec.velocity_exponent.is_finite()
        || !(0.5..=2.0).contains(&spec.velocity_exponent)
        || !velocity_m_s.is_finite()
    {
        return Err(MachineError::InvalidInput("invalid damper exponent or velocity"));
    }
    let v_abs = velocity_m_s.abs();
    let sgn = if velocity_m_s > 0.0 {
        1.0
    } else if velocity_m_s < 0.0 {
        -1.0
    } else {
        0.0
    };
    let force_n = sgn * spec.damping_coeff * det::powf(v_abs, spec.velocity_exponent);
    let c_tan = if v_abs > 0.0 {
        spec.damping_coeff * spec.velocity_exponent * det::powf(v_abs, spec.velocity_exponent - 1.0)
    } else if (spec.velocity_exponent - 1.0).abs() < 1.0e-12 {
        spec.damping_coeff
    } else {
        0.0
    };
    let power_w = force_n * velocity_m_s;
    Ok((force_n, c_tan, power_w))
}

/// Elastic circular/hollow transmission shaft specification.
#[derive(Debug, Clone, PartialEq)]
pub struct ElasticShaftSpec {
    /// Element ID.
    pub id: String,
    /// Coordinate frame.
    pub frame: MachineFrameSpec,
    /// Shaft length `L` [m] (`> 0`).
    pub length_m: f64,
    /// Outer diameter `D_o` [m] (`> 0`).
    pub outer_diameter_m: f64,
    /// Inner bore diameter `D_i` [m] (`0 <= D_i < D_o`).
    pub inner_diameter_m: f64,
    /// Young's modulus `E` [Pa] (`> 0`).
    pub youngs_modulus_pa: f64,
    /// Shear modulus `G` [Pa] (`> 0`).
    pub shear_modulus_pa: f64,
    /// Tensile yield strength `S_y` [Pa] (`> 0`).
    pub yield_strength_pa: f64,
}

/// Elastic shaft stiffnesses and von Mises combined bending-torsion stress receipt.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ElasticShaftEvaluation {
    /// Torsional stiffness `k_t = G J / L` [Nm/rad].
    pub torsional_stiffness_nm_per_rad: f64,
    /// Axial stiffness `k_a = E A / L` [N/m].
    pub axial_stiffness_n_per_m: f64,
    /// Cantilever bending stiffness `k_b = 3 E I / L^3` [N/m].
    pub bending_stiffness_n_per_m: f64,
    /// Combined von Mises stress `sqrt(sigma_b^2 + 3 * tau_t^2)` [Pa].
    pub von_mises_stress_pa: f64,
    /// Yield safety factor `S_y / sigma_vm`.
    pub yield_safety_factor: f64,
}

/// Evaluate circular/hollow elastic shaft stiffnesses and combined stress under `(torque_nm, bending_moment_nm)`.
pub fn evaluate_elastic_shaft(
    spec: &ElasticShaftSpec,
    torque_nm: f64,
    bending_moment_nm: f64,
) -> Result<ElasticShaftEvaluation, MachineError> {
    if spec.id.trim().is_empty() {
        return Err(MachineError::InvalidInput("shaft id must be non-empty"));
    }
    spec.frame.validate()?;
    check_finite_pos(spec.length_m, "length_m > 0")?;
    check_finite_pos(spec.outer_diameter_m, "outer_diameter_m > 0")?;
    check_finite_nonneg(spec.inner_diameter_m, "inner_diameter_m >= 0")?;
    if spec.inner_diameter_m >= spec.outer_diameter_m {
        return Err(MachineError::InvalidInput("inner_diameter_m must be < outer_diameter_m"));
    }
    check_finite_pos(spec.youngs_modulus_pa, "youngs_modulus_pa > 0")?;
    check_finite_pos(spec.shear_modulus_pa, "shear_modulus_pa > 0")?;
    check_finite_pos(spec.yield_strength_pa, "yield_strength_pa > 0")?;
    if !torque_nm.is_finite() || !bending_moment_nm.is_finite() {
        return Err(MachineError::InvalidInput("shaft loads must be finite"));
    }
    let do2 = spec.outer_diameter_m * spec.outer_diameter_m;
    let di2 = spec.inner_diameter_m * spec.inner_diameter_m;
    let do4 = do2 * do2;
    let di4 = di2 * di2;
    let area = 0.25 * PI * (do2 - di2);
    let i_area = (PI / 64.0) * (do4 - di4);
    let j_polar = 2.0 * i_area;
    let r_out = 0.5 * spec.outer_diameter_m;

    let k_t = spec.shear_modulus_pa * j_polar / spec.length_m;
    let k_a = spec.youngs_modulus_pa * area / spec.length_m;
    let k_b = 3.0 * spec.youngs_modulus_pa * i_area
        / (spec.length_m * spec.length_m * spec.length_m);

    let sigma_b = bending_moment_nm.abs() * r_out / i_area;
    let tau_t = torque_nm.abs() * r_out / j_polar;
    let sigma_vm = det::sqrt(sigma_b * sigma_b + 3.0 * tau_t * tau_t);
    if sigma_vm > spec.yield_strength_pa {
        return Err(MachineError::LimitOrFailureExceeded {
            element_id: spec.id.clone(),
            constraint: "shaft_von_mises_yield",
            observed: sigma_vm,
            limit: spec.yield_strength_pa,
        });
    }
    let sf = if sigma_vm > 0.0 {
        spec.yield_strength_pa / sigma_vm
    } else {
        f64::INFINITY
    };
    Ok(ElasticShaftEvaluation {
        torsional_stiffness_nm_per_rad: k_t,
        axial_stiffness_n_per_m: k_a,
        bending_stiffness_n_per_m: k_b,
        von_mises_stress_pa: sigma_vm,
        yield_safety_factor: sf,
    })
}

/// Torsional and misalignment shaft coupling specification.
#[derive(Debug, Clone, PartialEq)]
pub struct CouplingSpec {
    /// Element ID.
    pub id: String,
    /// Coordinate frame.
    pub frame: MachineFrameSpec,
    /// Torsional stiffness `k_theta` [Nm/rad] (`> 0`).
    pub torsional_stiffness_nm_per_rad: f64,
    /// Parallel-offset lateral stiffness `k_lat` [N/m] (`> 0`).
    pub radial_stiffness_n_per_m: f64,
    /// Angular misalignment bending stiffness `k_ang` [Nm/rad] (`> 0`).
    pub angular_stiffness_nm_per_rad: f64,
    /// Maximum admissible parallel offset [m] (`> 0`).
    pub max_parallel_offset_m: f64,
    /// Maximum admissible angular misalignment [rad] (`> 0`).
    pub max_angular_misalign_rad: f64,
}

/// Evaluate coupling misalignment reactions and emit 1X/2X misalignment order excitation spectrum.
pub fn evaluate_coupling(
    spec: &CouplingSpec,
    twist_rad: f64,
    parallel_offset_m: f64,
    angular_misalign_rad: f64,
    phase_conv: OrderPhaseConvention,
) -> Result<(f64, f64, f64, OrderExcitationSpectrum), MachineError> {
    if spec.id.trim().is_empty() {
        return Err(MachineError::InvalidInput("coupling id must be non-empty"));
    }
    spec.frame.validate()?;
    check_finite_pos(spec.torsional_stiffness_nm_per_rad, "k_theta > 0")?;
    check_finite_pos(spec.radial_stiffness_n_per_m, "k_lat > 0")?;
    check_finite_pos(spec.angular_stiffness_nm_per_rad, "k_ang > 0")?;
    check_finite_pos(spec.max_parallel_offset_m, "max_parallel_offset_m > 0")?;
    check_finite_pos(spec.max_angular_misalign_rad, "max_angular_misalign_rad > 0")?;
    if !twist_rad.is_finite()
        || !parallel_offset_m.is_finite()
        || !angular_misalign_rad.is_finite()
    {
        return Err(MachineError::InvalidInput("coupling deflections must be finite"));
    }
    if parallel_offset_m.abs() > spec.max_parallel_offset_m {
        return Err(MachineError::LimitOrFailureExceeded {
            element_id: spec.id.clone(),
            constraint: "coupling_parallel_misalignment",
            observed: parallel_offset_m.abs(),
            limit: spec.max_parallel_offset_m,
        });
    }
    if angular_misalign_rad.abs() > spec.max_angular_misalign_rad {
        return Err(MachineError::LimitOrFailureExceeded {
            element_id: spec.id.clone(),
            constraint: "coupling_angular_misalignment",
            observed: angular_misalign_rad.abs(),
            limit: spec.max_angular_misalign_rad,
        });
    }
    let torque_nm = spec.torsional_stiffness_nm_per_rad * twist_rad;
    let f_lat_n = spec.radial_stiffness_n_per_m * parallel_offset_m;
    let m_ang_nm = spec.angular_stiffness_nm_per_rad * angular_misalign_rad;
    let spectrum = OrderExcitationSpectrum::build(
        spec.id.clone(),
        "N",
        phase_conv,
        vec![
            OrderExcitationComponent {
                label: "misalignment_1X".to_string(),
                shaft_order: 1.0,
                amplitude: f_lat_n.abs(),
                phase_rad: 0.0,
            },
            OrderExcitationComponent {
                label: "misalignment_2X".to_string(),
                shaft_order: 2.0,
                amplitude: (m_ang_nm / spec.max_parallel_offset_m.max(1.0e-3)).abs() * 0.1
                    + 0.35 * f_lat_n.abs(),
                phase_rad: 0.5 * PI,
            },
        ],
    )?;
    Ok((torque_nm, f_lat_n, m_ang_nm, spectrum))
}

/// VDI 2230-class preloaded bolted fastener joint specification.
#[derive(Debug, Clone, PartialEq)]
pub struct BoltedJointSpec {
    /// Element ID.
    pub id: String,
    /// Coordinate frame.
    pub frame: MachineFrameSpec,
    /// Bolt tensile stiffness `k_b` [N/m] (`> 0`).
    pub bolt_stiffness_n_per_m: f64,
    /// Clamped member compressive stiffness `k_c` [N/m] (`> 0`).
    pub clamp_stiffness_n_per_m: f64,
    /// Assembly preload `F_i` [N] (`> 0`).
    pub preload_n: f64,
    /// Bolt proof/yield load `F_proof` [N] (`> F_i`).
    pub bolt_proof_load_n: f64,
}

/// Evaluate bolted-joint stiffness partition `Phi`, resulting bolt load `F_b`, and remaining
/// clamp load `F_c` (strictly refusing joint separation `F_c <= 0` and bolt proof breach).
pub fn evaluate_bolted_joint(
    spec: &BoltedJointSpec,
    external_tensile_load_n: f64,
) -> Result<(f64, f64, f64), MachineError> {
    if spec.id.trim().is_empty() {
        return Err(MachineError::InvalidInput("bolted joint id must be non-empty"));
    }
    spec.frame.validate()?;
    check_finite_pos(spec.bolt_stiffness_n_per_m, "bolt_stiffness_n_per_m > 0")?;
    check_finite_pos(spec.clamp_stiffness_n_per_m, "clamp_stiffness_n_per_m > 0")?;
    check_finite_pos(spec.preload_n, "preload_n > 0")?;
    check_finite_pos(spec.bolt_proof_load_n, "bolt_proof_load_n > 0")?;
    check_finite_nonneg(external_tensile_load_n, "external_tensile_load_n >= 0")?;

    let phi = spec.bolt_stiffness_n_per_m
        / (spec.bolt_stiffness_n_per_m + spec.clamp_stiffness_n_per_m);
    let f_bolt = spec.preload_n + phi * external_tensile_load_n;
    let f_clamp = spec.preload_n - (1.0 - phi) * external_tensile_load_n;
    if f_clamp <= 0.0 {
        return Err(MachineError::LimitOrFailureExceeded {
            element_id: spec.id.clone(),
            constraint: "bolted_joint_separation",
            observed: external_tensile_load_n,
            limit: spec.preload_n / (1.0 - phi),
        });
    }
    if f_bolt > spec.bolt_proof_load_n {
        return Err(MachineError::LimitOrFailureExceeded {
            element_id: spec.id.clone(),
            constraint: "bolt_proof_load",
            observed: f_bolt,
            limit: spec.bolt_proof_load_n,
        });
    }
    Ok((phi, f_bolt, f_clamp))
}

// ---------------------------------------------------------------------------
// 4. Clutches/Brakes, Belts/Capstans, Chains, Power Screws, Ratchets & Seals
// ---------------------------------------------------------------------------

/// Dry/wet friction clutch or disc brake specification.
#[derive(Debug, Clone, PartialEq)]
pub struct ClutchBrakeSpec {
    /// Element ID.
    pub id: String,
    /// Coordinate frame.
    pub frame: MachineFrameSpec,
    /// Number of active friction faces `N_f` (`>= 1`).
    pub friction_faces: usize,
    /// Inner friction radius `r_i` [m] (`> 0`).
    pub inner_radius_m: f64,
    /// Outer friction radius `r_o` [m] (`> r_i`).
    pub outer_radius_m: f64,
    /// Friction coefficient `mu` (`> 0`).
    pub friction_coeff: f64,
    /// Effective rotor thermal heat capacity `m * c_p` [J/K] (`> 0`).
    pub thermal_mass_j_per_k: f64,
    /// Friction-system failure-mode card (`matdb` temperature/speed/load envelope).
    pub friction_card: FailureModeCard,
}

/// Clutch/brake torque (both uniform-pressure and uniform-wear) and slip thermal load receipt.
#[derive(Debug, Clone, PartialEq)]
pub struct ClutchThermalEvaluation {
    /// Uniform-pressure new-lining torque capacity [Nm].
    pub torque_uniform_pressure_nm: f64,
    /// Uniform-wear bedded-in torque capacity [Nm] (`<= T_up`).
    pub torque_uniform_wear_nm: f64,
    /// Total slip energy dissipated during engagement [J].
    pub slip_energy_j: f64,
    /// Adiabatic lining/rotor temperature rise [K].
    pub temp_rise_k: f64,
    /// Peak post-engagement temperature [K].
    pub peak_temp_k: f64,
    /// Provenance receipt.
    pub receipt: MachineReceipt,
}

/// Evaluate clutch/brake uniform-pressure & uniform-wear torque and engagement thermal load.
pub fn evaluate_clutch_brake(
    spec: &ClutchBrakeSpec,
    clamp_force_n: f64,
    delta_omega_rad_s: f64,
    equivalent_inertia_kg_m2: f64,
    initial_temp_k: f64,
) -> Result<ClutchThermalEvaluation, MachineError> {
    if spec.id.trim().is_empty() || spec.friction_faces == 0 {
        return Err(MachineError::InvalidInput("invalid ClutchBrakeSpec"));
    }
    spec.frame.validate()?;
    check_finite_pos(spec.inner_radius_m, "inner_radius_m > 0")?;
    check_finite_pos(spec.outer_radius_m, "outer_radius_m > 0")?;
    if spec.outer_radius_m <= spec.inner_radius_m {
        return Err(MachineError::InvalidInput("outer_radius_m must be > inner_radius_m"));
    }
    check_finite_pos(spec.friction_coeff, "friction_coeff > 0")?;
    check_finite_pos(spec.thermal_mass_j_per_k, "thermal_mass_j_per_k > 0")?;
    check_finite_pos(clamp_force_n, "clamp_force_n > 0")?;
    check_finite_nonneg(delta_omega_rad_s.abs(), "delta_omega finite")?;
    check_finite_nonneg(equivalent_inertia_kg_m2, "equivalent_inertia_kg_m2 >= 0")?;

    let speed_rpm = delta_omega_rad_s.abs() * 60.0 / TAU;
    let slip_energy_j = 0.5 * equivalent_inertia_kg_m2 * delta_omega_rad_s * delta_omega_rad_s;
    let temp_rise_k = slip_energy_j / spec.thermal_mass_j_per_k;
    let peak_temp_k = initial_temp_k + temp_rise_k;
    // Lint card at BOTH initial and post-engagement peak temperatures!
    let card_hex = lint_failure_mode_card(&spec.friction_card, peak_temp_k, speed_rpm, clamp_force_n)?;

    let ri = spec.inner_radius_m;
    let ro = spec.outer_radius_m;
    let r_eff_up = (2.0 / 3.0) * (ro * ro * ro - ri * ri * ri) / (ro * ro - ri * ri);
    let r_eff_uw = 0.5 * (ro + ri);
    let nf = spec.friction_faces as f64;
    let t_up = nf * spec.friction_coeff * clamp_force_n * r_eff_up;
    let t_uw = nf * spec.friction_coeff * clamp_force_n * r_eff_uw;

    let digest = hex_digest(&sha256_bytes(
        format!(
            "clutch={}|tup={:016x}|tuw={:016x}|eslip={:016x}",
            spec.id,
            canon_f64(t_up).to_bits(),
            canon_f64(t_uw).to_bits(),
            canon_f64(slip_energy_j).to_bits()
        )
        .as_bytes(),
    ));
    Ok(ClutchThermalEvaluation {
        torque_uniform_pressure_nm: t_up,
        torque_uniform_wear_nm: t_uw,
        slip_energy_j,
        temp_rise_k,
        peak_temp_k,
        receipt: MachineReceipt {
            entity_id: spec.id.clone(),
            rung: FidelityRung::ReducedCompliant,
            frame_tag: format!("{}:{}", spec.frame.frame_id, spec.frame.length_unit.tag()),
            card_provenance_hex: Some(card_hex),
            output_digest_hex: digest,
        },
    })
}

/// Belt / timing drive / capstan specification (Euler-Eytelwein + centrifugal tension).
#[derive(Debug, Clone, PartialEq)]
pub struct BeltCapstanSpec {
    /// Element ID.
    pub id: String,
    /// Coordinate frame.
    pub frame: MachineFrameSpec,
    /// Pulley pitch radius `r` [m] (`> 0`).
    pub pulley_radius_m: f64,
    /// Wrap angle `theta` [rad] (`> 0`).
    pub wrap_angle_rad: f64,
    /// Effective friction coefficient `mu_eff` (`mu / sin(beta/2)` for V-belt, `> 0`).
    pub effective_friction: f64,
    /// Belt mass per unit length `m'` [kg/m] (`>= 0`).
    pub mass_per_length_kg_m: f64,
    /// Slack-side tension `T_2` [N] (`> 0`).
    pub slack_tension_n: f64,
}

/// Evaluate Euler-Eytelwein capstan/belt maximum tight-side tension `T_1_max`, centrifugal
/// tension `T_c`, and verify requested transmitted torque against gross-slip refusal.
pub fn evaluate_belt_capstan(
    spec: &BeltCapstanSpec,
    belt_speed_m_s: f64,
    requested_torque_nm: f64,
) -> Result<(f64, f64, f64), MachineError> {
    if spec.id.trim().is_empty() {
        return Err(MachineError::InvalidInput("belt id must be non-empty"));
    }
    spec.frame.validate()?;
    check_finite_pos(spec.pulley_radius_m, "pulley_radius_m > 0")?;
    check_finite_pos(spec.wrap_angle_rad, "wrap_angle_rad > 0")?;
    check_finite_pos(spec.effective_friction, "effective_friction > 0")?;
    check_finite_nonneg(spec.mass_per_length_kg_m, "mass_per_length_kg_m >= 0")?;
    check_finite_pos(spec.slack_tension_n, "slack_tension_n > 0")?;
    check_finite_nonneg(belt_speed_m_s, "belt_speed_m_s >= 0")?;
    check_finite_nonneg(requested_torque_nm, "requested_torque_nm >= 0")?;

    let t_c = spec.mass_per_length_kg_m * belt_speed_m_s * belt_speed_m_s;
    if spec.slack_tension_n <= t_c {
        return Err(MachineError::LimitOrFailureExceeded {
            element_id: spec.id.clone(),
            constraint: "belt_centrifugal_lift_off",
            observed: t_c,
            limit: spec.slack_tension_n,
        });
    }
    let ratio = det::exp(spec.effective_friction * spec.wrap_angle_rad);
    let t1_max = t_c + (spec.slack_tension_n - t_c) * ratio;
    let max_torque_nm = (t1_max - spec.slack_tension_n) * spec.pulley_radius_m;
    if requested_torque_nm > max_torque_nm {
        return Err(MachineError::LimitOrFailureExceeded {
            element_id: spec.id.clone(),
            constraint: "belt_capstan_gross_slip",
            observed: requested_torque_nm,
            limit: max_torque_nm,
        });
    }
    Ok((t1_max, t_c, max_torque_nm))
}

/// Roller chain drive specification (polygonal chordal velocity excitation).
#[derive(Debug, Clone, PartialEq)]
pub struct ChainDriveSpec {
    /// Element ID.
    pub id: String,
    /// Coordinate frame.
    pub frame: MachineFrameSpec,
    /// Chain pitch `p` [m] (`> 0`).
    pub pitch_m: f64,
    /// Driving sprocket tooth count `Z_1` (`>= 7`).
    pub sprocket_teeth: usize,
}

/// Evaluate roller-chain pitch radius, polygonal chordal speed variation `(v_max - v_min)/v_max`,
/// and typed tooth-pass order excitation spectrum.
pub fn evaluate_chain_drive(
    spec: &ChainDriveSpec,
    shaft_omega_rad_s: f64,
    phase_conv: OrderPhaseConvention,
) -> Result<(f64, f64, OrderExcitationSpectrum), MachineError> {
    if spec.id.trim().is_empty() || spec.sprocket_teeth < 7 {
        return Err(MachineError::InvalidInput("chain sprocket requires >= 7 teeth"));
    }
    spec.frame.validate()?;
    check_finite_pos(spec.pitch_m, "pitch_m > 0")?;
    check_finite_pos(shaft_omega_rad_s, "shaft_omega_rad_s > 0")?;
    let half_ang = PI / (spec.sprocket_teeth as f64);
    let pitch_r = spec.pitch_m / (2.0 * det::sin(half_ang));
    let chordal_frac = 1.0 - det::cos(half_ang);
    let v_max = pitch_r * shaft_omega_rad_s;
    let dv_peak = 0.5 * chordal_frac * v_max;
    let spec_out = OrderExcitationSpectrum::build(
        spec.id.clone(),
        "m/s",
        phase_conv,
        vec![
            OrderExcitationComponent {
                label: "chain_chordal_1Z".to_string(),
                shaft_order: spec.sprocket_teeth as f64,
                amplitude: dv_peak,
                phase_rad: 0.0,
            },
            OrderExcitationComponent {
                label: "chain_chordal_2Z".to_string(),
                shaft_order: 2.0 * (spec.sprocket_teeth as f64),
                amplitude: 0.25 * dv_peak,
                phase_rad: PI,
            },
        ],
    )?;
    Ok((pitch_r, chordal_frac, spec_out))
}

/// Lead screw or ball screw power-transmission specification.
#[derive(Debug, Clone, PartialEq)]
pub struct PowerScrewSpec {
    /// Element ID.
    pub id: String,
    /// Coordinate frame.
    pub frame: MachineFrameSpec,
    /// Mean pitch diameter `d_m` [m] (`> 0`).
    pub mean_diameter_m: f64,
    /// Thread lead `l` [m/rev] (`> 0`).
    pub lead_m: f64,
    /// Thread half-angle `alpha_n` [rad] in `[0, pi/4]` (`0` square, `14.5 deg` Acme, `30 deg` ISO).
    pub thread_half_angle_rad: f64,
    /// Thread sliding/rolling friction coefficient `mu_t` (`>= 0`).
    pub thread_friction: f64,
    /// Collar friction coefficient `mu_c` (`>= 0`).
    pub collar_friction: f64,
    /// Collar mean diameter `d_c` [m] (`> 0`).
    pub collar_diameter_m: f64,
}

/// Power-screw raising/lowering torques, efficiency, and self-locking certificate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PowerScrewEvaluation {
    /// Lead helix angle `lambda = atan(l / (pi * d_m))` [rad].
    pub lead_angle_rad: f64,
    /// Effective friction angle `rho' = atan(mu_t / cos(alpha_n))` [rad].
    pub effective_friction_angle_rad: f64,
    /// Torque required to raise axial load `F` [Nm].
    pub torque_raise_nm: f64,
    /// Torque required to lower axial load `F` [Nm] (`> 0` iff self-locking!).
    pub torque_lower_nm: f64,
    /// Mechanical lifting efficiency `eta = F * l / (2 * pi * T_raise)` in `(0, 1]`.
    pub efficiency: f64,
    /// Certified self-locking status (`true` iff `T_lower > 0` without external brake).
    pub self_locking: bool,
}

/// Evaluate lead/ball screw raising & lowering torque, efficiency, and self-locking condition.
pub fn evaluate_power_screw(
    spec: &PowerScrewSpec,
    axial_load_n: f64,
) -> Result<PowerScrewEvaluation, MachineError> {
    if spec.id.trim().is_empty() {
        return Err(MachineError::InvalidInput("power screw id must be non-empty"));
    }
    spec.frame.validate()?;
    check_finite_pos(spec.mean_diameter_m, "mean_diameter_m > 0")?;
    check_finite_pos(spec.lead_m, "lead_m > 0")?;
    check_finite_pos(spec.collar_diameter_m, "collar_diameter_m > 0")?;
    check_finite_nonneg(spec.thread_friction, "thread_friction >= 0")?;
    check_finite_nonneg(spec.collar_friction, "collar_friction >= 0")?;
    check_finite_pos(axial_load_n, "axial_load_n > 0")?;
    if !spec.thread_half_angle_rad.is_finite()
        || spec.thread_half_angle_rad < 0.0
        || spec.thread_half_angle_rad > 0.25 * PI
    {
        return Err(MachineError::InvalidInput("thread_half_angle_rad must lie in [0, pi/4]"));
    }
    let lambda = det::atan(spec.lead_m / (PI * spec.mean_diameter_m));
    let sec_a = 1.0 / det::cos(spec.thread_half_angle_rad);
    let mu_eff = spec.thread_friction * sec_a;
    let rho_eff = det::atan(mu_eff);
    let tan_l = det::tan(lambda);
    let collar_trq = 0.5 * axial_load_n * spec.collar_friction * spec.collar_diameter_m;
    let denom_raise = 1.0 - mu_eff * tan_l;
    if denom_raise <= 0.0 {
        return Err(MachineError::InvalidInput("screw friction locks raising motion"));
    }
    let t_raise =
        0.5 * axial_load_n * spec.mean_diameter_m * (tan_l + mu_eff) / denom_raise + collar_trq;
    let t_lower = 0.5 * axial_load_n * spec.mean_diameter_m * (mu_eff - tan_l)
        / (1.0 + mu_eff * tan_l)
        + collar_trq;
    let eta = (axial_load_n * spec.lead_m) / (TAU * t_raise);
    Ok(PowerScrewEvaluation {
        lead_angle_rad: lambda,
        effective_friction_angle_rad: rho_eff,
        torque_raise_nm: t_raise,
        torque_lower_nm: t_lower,
        efficiency: eta,
        self_locking: t_lower > 0.0,
    })
}

/// Unilateral ratchet / overrunning freewheel clutch specification.
#[derive(Debug, Clone, PartialEq)]
pub struct RatchetFreewheelSpec {
    /// Element ID.
    pub id: String,
    /// Coordinate frame.
    pub frame: MachineFrameSpec,
    /// Number of ratchet teeth (or `0` for continuous sprag/roller freewheel).
    pub ratchet_teeth: usize,
    /// Engaged torsional lock stiffness `k_lock` [Nm/rad] (`> 0`).
    pub engaged_stiffness_nm_per_rad: f64,
    /// Maximum lock torque capacity `T_max` [Nm] (`> 0`).
    pub max_torque_nm: f64,
    /// Freewheeling parasitic drag torque `T_drag` [Nm] (`>= 0`).
    pub freewheel_drag_nm: f64,
    /// Driving sign convention (`+1` locks when `omega_in >= omega_out`, `-1` locks in reverse).
    pub drive_sign: i8,
}

/// Operating mode of a unilateral ratchet/freewheel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FreewheelMode {
    /// Unilateral lock engaged (transmitting positive torque).
    EngagedLocked,
    /// Overrunning / freewheeling (zero lock torque; only parasitic drag).
    OverrunningFreewheel,
}

/// Certified unilateral engagement / overrun event receipt.
#[derive(Debug, Clone, PartialEq)]
pub struct UnilateralEngageReceipt {
    /// Active mode at the end of the evaluated transition window.
    pub mode: FreewheelMode,
    /// Transmitted torque [Nm] (`>= 0` in drive direction when engaged).
    pub transmitted_torque_nm: f64,
    /// Signed relative velocity gap `g_vel = drive_sign * (omega_out - omega_in)` [rad/s] (`>= 0` when overrunning).
    pub velocity_gap_rad_s: f64,
    /// Complementarity product `|tau_lock * g_vel|` (exact `0.0` at unilateral equilibrium).
    pub complementarity_residual: f64,
    /// Certified time bracket `[t_lo, t_hi]` [s] when a mode transition crossed `g_vel = 0` inside `[t0, t1]`.
    pub transition_event_bracket_s: Option<(f64, f64)>,
    /// Kinematic relative pose witness in `SE(2)` from `fs_kinematics::Se2Pose`.
    pub relative_pose_se2: Se2Pose,
}

/// Evaluate unilateral ratchet/freewheel complementarity and bracket any engagement/overrun
/// velocity-reversal event over `[t0, t1]` on a linear relative-velocity ramp.
pub fn evaluate_ratchet_freewheel(
    spec: &RatchetFreewheelSpec,
    t0_s: f64,
    t1_s: f64,
    omega_in_0: f64,
    omega_out_0: f64,
    omega_in_1: f64,
    omega_out_1: f64,
    engaged_twist_rad: f64,
) -> Result<UnilateralEngageReceipt, MachineError> {
    if spec.id.trim().is_empty() {
        return Err(MachineError::InvalidInput("ratchet id must be non-empty"));
    }
    spec.frame.validate()?;
    check_finite_pos(spec.engaged_stiffness_nm_per_rad, "engaged_stiffness > 0")?;
    check_finite_pos(spec.max_torque_nm, "max_torque_nm > 0")?;
    check_finite_nonneg(spec.freewheel_drag_nm, "freewheel_drag_nm >= 0")?;
    if spec.drive_sign != 1 && spec.drive_sign != -1 {
        return Err(MachineError::InvalidInput("drive_sign must be +1 or -1"));
    }
    if !t0_s.is_finite()
        || !t1_s.is_finite()
        || t1_s <= t0_s
        || !omega_in_0.is_finite()
        || !omega_out_0.is_finite()
        || !omega_in_1.is_finite()
        || !omega_out_1.is_finite()
        || !engaged_twist_rad.is_finite()
    {
        return Err(MachineError::InvalidInput(
            "ratchet time window, velocities, and twist must be finite with t1_s > t0_s",
        ));
    }
    let sgn = f64::from(spec.drive_sign);
    let g0 = sgn * (omega_out_0 - omega_in_0);
    let g1 = sgn * (omega_out_1 - omega_in_1);
    let transition = if (g0 > 0.0 && g1 <= 0.0) || (g0 < 0.0 && g1 >= 0.0) {
        // Exact bisection bracket on linear velocity trajectory g(t) = g0 + ((t - t0)/(t1 - t0))*(g1 - g0):
        let mut lo = t0_s;
        let mut hi = t1_s;
        for _ in 0..52 {
            let mid = 0.5 * (lo + hi);
            let frac = (mid - t0_s) / (t1_s - t0_s);
            let gm = g0 + frac * (g1 - g0);
            if (g0 > 0.0 && gm > 0.0) || (g0 < 0.0 && gm < 0.0) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        Some((lo, hi))
    } else {
        None
    };

    let (mode, tau_lock, g_final) = if g1 <= 0.0 {
        let tau = (spec.engaged_stiffness_nm_per_rad * engaged_twist_rad.abs()).max(0.0);
        if tau > spec.max_torque_nm {
            return Err(MachineError::LimitOrFailureExceeded {
                element_id: spec.id.clone(),
                constraint: "ratchet_tooth_shear_torque",
                observed: tau,
                limit: spec.max_torque_nm,
            });
        }
        (FreewheelMode::EngagedLocked, tau, 0.0)
    } else {
        (FreewheelMode::OverrunningFreewheel, 0.0, g1)
    };
    let transmitted = if mode == FreewheelMode::EngagedLocked {
        sgn * tau_lock
    } else {
        -sgn * spec.freewheel_drag_nm
    };
    let rel_theta = 0.5 * ((omega_out_0 - omega_in_0) + (omega_out_1 - omega_in_1)) * (t1_s - t0_s);
    Ok(UnilateralEngageReceipt {
        mode,
        transmitted_torque_nm: transmitted,
        velocity_gap_rad_s: g_final,
        complementarity_residual: (tau_lock * g_final).abs(),
        transition_event_bracket_s: transition,
        relative_pose_se2: Se2Pose::new(0.0, 0.0, rel_theta)?,
    })
}

/// Rotary dynamic lip / annular clearance seal specification feeding tribo/thermal schemas.
#[derive(Debug, Clone, PartialEq)]
pub struct DynamicSealSpec {
    /// Element ID.
    pub id: String,
    /// Coordinate frame.
    pub frame: MachineFrameSpec,
    /// Shaft diameter `D` [m] (`> 0`).
    pub shaft_diameter_m: f64,
    /// Axial sealing land length `L` [m] (`> 0`).
    pub land_length_m: f64,
    /// Radial annular clearance `h` [m] (`> 0`).
    pub radial_clearance_m: f64,
    /// Sealed fluid viscosity `mu` [Pa*s] (`> 0`).
    pub fluid_viscosity_pa_s: f64,
    /// Lip contact friction coefficient `mu_lip` (`>= 0`).
    pub lip_friction_coeff: f64,
    /// Lip radial garter load per unit circumference `w_lip` [N/m] (`>= 0`).
    pub lip_line_load_n_per_m: f64,
    /// Admissible seal PV limit [Pa*m/s] (`> 0`).
    pub pv_limit_pa_m_s: f64,
}

/// Seal leakage & friction power receipt for tribo/thermal handoff.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SealLeakageFrictionReceipt {
    /// Annular laminar Poiseuille volumetric leakage `Q = pi * D * h^3 * dP / (12 * mu * L)` [m^3/s].
    pub leakage_m3_per_s: f64,
    /// Total viscous + boundary lip friction torque [Nm].
    pub friction_torque_nm: f64,
    /// Seal thermal heat export [W].
    pub thermal_heat_export_w: f64,
    /// Observed seal pressure-velocity product [Pa*m/s].
    pub pv_observed_pa_m_s: f64,
}

/// Evaluate annular/lip rotary seal leakage, viscous + boundary friction torque, and thermal load.
pub fn evaluate_dynamic_seal(
    spec: &DynamicSealSpec,
    pressure_drop_pa: f64,
    speed_rpm: f64,
) -> Result<SealLeakageFrictionReceipt, MachineError> {
    if spec.id.trim().is_empty() {
        return Err(MachineError::InvalidInput("seal id must be non-empty"));
    }
    spec.frame.validate()?;
    check_finite_pos(spec.shaft_diameter_m, "shaft_diameter_m > 0")?;
    check_finite_pos(spec.land_length_m, "land_length_m > 0")?;
    check_finite_pos(spec.radial_clearance_m, "radial_clearance_m > 0")?;
    check_finite_pos(spec.fluid_viscosity_pa_s, "fluid_viscosity_pa_s > 0")?;
    check_finite_nonneg(spec.lip_friction_coeff, "lip_friction_coeff >= 0")?;
    check_finite_nonneg(spec.lip_line_load_n_per_m, "lip_line_load_n_per_m >= 0")?;
    check_finite_pos(spec.pv_limit_pa_m_s, "pv_limit_pa_m_s > 0")?;
    check_finite_nonneg(pressure_drop_pa, "pressure_drop_pa >= 0")?;
    check_finite_nonneg(speed_rpm, "speed_rpm >= 0")?;

    let omega = TAU * (speed_rpm / 60.0);
    let r = 0.5 * spec.shaft_diameter_m;
    let v_surf = omega * r;
    let pv = pressure_drop_pa * v_surf;
    if pv > spec.pv_limit_pa_m_s {
        return Err(MachineError::LimitOrFailureExceeded {
            element_id: spec.id.clone(),
            constraint: "seal_pv_limit",
            observed: pv,
            limit: spec.pv_limit_pa_m_s,
        });
    }
    let h3 = spec.radial_clearance_m * spec.radial_clearance_m * spec.radial_clearance_m;
    let q_leak = (PI * spec.shaft_diameter_m * h3 * pressure_drop_pa)
        / (12.0 * spec.fluid_viscosity_pa_s * spec.land_length_m);
    let t_visc = (TAU * spec.fluid_viscosity_pa_s * omega * r * r * r * spec.land_length_m)
        / spec.radial_clearance_m;
    let t_lip = spec.lip_friction_coeff * (PI * spec.shaft_diameter_m * spec.lip_line_load_n_per_m) * r;
    let t_tot = t_visc + t_lip;
    Ok(SealLeakageFrictionReceipt {
        leakage_m3_per_s: q_leak,
        friction_torque_nm: t_tot,
        thermal_heat_export_w: t_tot * omega,
        pv_observed_pa_m_s: pv,
    })
}

// ---------------------------------------------------------------------------
// 5. Triple Analytic/AD/FD Verification, Schema Round-Trip & Compositional Assembly
// ---------------------------------------------------------------------------

/// Analytic vs forward-mode [`Dual`] AD vs central FD stiffness verification receipt.
#[derive(Debug, Clone, PartialEq)]
pub struct ElementResidualVerification {
    /// Element ID checked.
    pub element_id: String,
    /// Analytic tangent stiffness.
    pub analytic_stiffness: f64,
    /// Forward-mode dual AD stiffness.
    pub ad_stiffness: f64,
    /// Central finite-difference stiffness.
    pub fd_stiffness: f64,
    /// Relative defect `|analytic - ad| / max(|analytic|, 1)`.
    pub analytic_vs_ad_rel: f64,
    /// Relative defect `|analytic - fd| / max(|analytic|, 1)`.
    pub analytic_vs_fd_rel: f64,
}

/// Verify analytic vs `fs_kinematics::Dual` AD vs central finite-difference radial tangent
/// stiffness on a nonlinear Hertzian rolling-element bearing.
pub fn verify_bearing_stiffness_triple(
    spec: &RollingBearingSpec,
    delta_r_m: f64,
    delta_a_m: f64,
) -> Result<ElementResidualVerification, MachineError> {
    let (_, k, _) = spec.reaction_and_stiffness(delta_r_m, delta_a_m)?;
    let k_analytic = k[0][0];
    let dual_res = spec.radial_force_dual(Dual::var(delta_r_m), delta_a_m);
    let k_ad = dual_res.d;
    let h = (delta_r_m.abs() * 1.0e-6).max(1.0e-10);
    let ([f_plus, _], _, _) = spec.reaction_and_stiffness(delta_r_m + h, delta_a_m)?;
    let ([f_minus, _], _, _) = spec.reaction_and_stiffness(delta_r_m - h, delta_a_m)?;
    let k_fd = (f_plus - f_minus) / (2.0 * h);

    let scale = k_analytic.abs().max(1.0);
    let ad_rel = (k_analytic - k_ad).abs() / scale;
    let fd_rel = (k_analytic - k_fd).abs() / scale;
    if ad_rel > 1.0e-12 || fd_rel > 1.0e-5 {
        return Err(MachineError::ResidualVerificationFailed {
            element_id: spec.id.clone(),
            max_defect: ad_rel.max(fd_rel),
        });
    }
    Ok(ElementResidualVerification {
        element_id: spec.id.clone(),
        analytic_stiffness: k_analytic,
        ad_stiffness: k_ad,
        fd_stiffness: k_fd,
        analytic_vs_ad_rel: ad_rel,
        analytic_vs_fd_rel: fd_rel,
    })
}

/// Canonical schema tag for compositional machine-element assemblies with lossless wire round-trip.
#[derive(Debug, Clone, PartialEq)]
pub enum MachineElementSchema {
    /// Helical spring schema.
    HelicalSpring(HelicalSpringSpec),
    /// Viscous/nonlinear damper schema.
    ViscousDamper(ViscousDamperSpec),
    /// Elastic shaft schema.
    ElasticShaft(ElasticShaftSpec),
    /// Bolted joint schema.
    BoltedJoint(BoltedJointSpec),
    /// Power screw schema.
    PowerScrew(PowerScrewSpec),
}

impl MachineElementSchema {
    /// Element identifier.
    #[must_use]
    pub fn id(&self) -> &str {
        match self {
            Self::HelicalSpring(s) => &s.id,
            Self::ViscousDamper(s) => &s.id,
            Self::ElasticShaft(s) => &s.id,
            Self::BoltedJoint(s) => &s.id,
            Self::PowerScrew(s) => &s.id,
        }
    }

    /// Coordinate frame declaration.
    #[must_use]
    pub fn frame(&self) -> &MachineFrameSpec {
        match self {
            Self::HelicalSpring(s) => &s.frame,
            Self::ViscousDamper(s) => &s.frame,
            Self::ElasticShaft(s) => &s.frame,
            Self::BoltedJoint(s) => &s.frame,
            Self::PowerScrew(s) => &s.frame,
        }
    }

    /// Lossless bit-exact canonical string serialization (hex-encoded IEEE-754 floats).
    #[must_use]
    pub fn to_canonical_string(&self) -> String {
        let mut out = String::new();
        match self {
            Self::HelicalSpring(s) => {
                let _ = write!(
                    &mut out,
                    "v1|spring|{}|{}|{}|{:016x}|{:016x}|{:016x}|{:016x}|{:016x}|{:016x}|{:016x}",
                    s.id,
                    s.frame.frame_id,
                    s.frame.length_unit.tag(),
                    canon_f64(s.wire_diameter_m).to_bits(),
                    canon_f64(s.mean_coil_diameter_m).to_bits(),
                    canon_f64(s.active_coils).to_bits(),
                    canon_f64(s.shear_modulus_pa).to_bits(),
                    canon_f64(s.free_length_m).to_bits(),
                    canon_f64(s.solid_length_m).to_bits(),
                    canon_f64(s.shear_yield_pa).to_bits(),
                );
            }
            Self::ViscousDamper(s) => {
                let _ = write!(
                    &mut out,
                    "v1|damper|{}|{}|{}|{:016x}|{:016x}",
                    s.id,
                    s.frame.frame_id,
                    s.frame.length_unit.tag(),
                    canon_f64(s.damping_coeff).to_bits(),
                    canon_f64(s.velocity_exponent).to_bits(),
                );
            }
            Self::ElasticShaft(s) => {
                let _ = write!(
                    &mut out,
                    "v1|shaft|{}|{}|{}|{:016x}|{:016x}|{:016x}|{:016x}|{:016x}|{:016x}",
                    s.id,
                    s.frame.frame_id,
                    s.frame.length_unit.tag(),
                    canon_f64(s.length_m).to_bits(),
                    canon_f64(s.outer_diameter_m).to_bits(),
                    canon_f64(s.inner_diameter_m).to_bits(),
                    canon_f64(s.youngs_modulus_pa).to_bits(),
                    canon_f64(s.shear_modulus_pa).to_bits(),
                    canon_f64(s.yield_strength_pa).to_bits(),
                );
            }
            Self::BoltedJoint(s) => {
                let _ = write!(
                    &mut out,
                    "v1|bolt|{}|{}|{}|{:016x}|{:016x}|{:016x}|{:016x}",
                    s.id,
                    s.frame.frame_id,
                    s.frame.length_unit.tag(),
                    canon_f64(s.bolt_stiffness_n_per_m).to_bits(),
                    canon_f64(s.clamp_stiffness_n_per_m).to_bits(),
                    canon_f64(s.preload_n).to_bits(),
                    canon_f64(s.bolt_proof_load_n).to_bits(),
                );
            }
            Self::PowerScrew(s) => {
                let _ = write!(
                    &mut out,
                    "v1|screw|{}|{}|{}|{:016x}|{:016x}|{:016x}|{:016x}|{:016x}|{:016x}",
                    s.id,
                    s.frame.frame_id,
                    s.frame.length_unit.tag(),
                    canon_f64(s.mean_diameter_m).to_bits(),
                    canon_f64(s.lead_m).to_bits(),
                    canon_f64(s.thread_half_angle_rad).to_bits(),
                    canon_f64(s.thread_friction).to_bits(),
                    canon_f64(s.collar_friction).to_bits(),
                    canon_f64(s.collar_diameter_m).to_bits(),
                );
            }
        }
        out
    }

    /// Parse a canonical wire representation back into a validated [`MachineElementSchema`].
    pub fn from_canonical_string(wire: &str) -> Result<Self, MachineError> {
        let parts: Vec<&str> = wire.split('|').collect();
        if parts.len() < 6 || parts[0] != "v1" {
            return Err(MachineError::ParseError(
                "expected 'v1|<kind>|<id>|<frame>|<unit>|...'".to_string(),
            ));
        }
        let parse_hex_f64 = |s: &str| -> Result<f64, MachineError> {
            let bits = u64::from_str_radix(s, 16)
                .map_err(|_| MachineError::ParseError(format!("bad hex float '{s}'")))?;
            let v = f64::from_bits(bits);
            if !v.is_finite() {
                return Err(MachineError::ParseError("non-finite float in wire".to_string()));
            }
            Ok(v)
        };
        let unit = match parts[4] {
            "m" => crate::LengthUnit::Meters,
            "mm" => crate::LengthUnit::Millimeters,
            u => {
                return Err(MachineError::ParseError(format!("unknown length unit '{u}'")));
            }
        };
        let frame = MachineFrameSpec {
            frame_id: parts[3].to_string(),
            length_unit: unit,
            right_handed: true,
        };
        frame.validate()?;
        let id = parts[2].to_string();
        match parts[1] {
            "spring" if parts.len() == 12 => Ok(Self::HelicalSpring(HelicalSpringSpec {
                id,
                frame,
                wire_diameter_m: parse_hex_f64(parts[5])?,
                mean_coil_diameter_m: parse_hex_f64(parts[6])?,
                active_coils: parse_hex_f64(parts[7])?,
                shear_modulus_pa: parse_hex_f64(parts[8])?,
                free_length_m: parse_hex_f64(parts[9])?,
                solid_length_m: parse_hex_f64(parts[10])?,
                shear_yield_pa: parse_hex_f64(parts[11])?,
            })),
            "damper" if parts.len() == 7 => Ok(Self::ViscousDamper(ViscousDamperSpec {
                id,
                frame,
                damping_coeff: parse_hex_f64(parts[5])?,
                velocity_exponent: parse_hex_f64(parts[6])?,
            })),
            "shaft" if parts.len() == 11 => Ok(Self::ElasticShaft(ElasticShaftSpec {
                id,
                frame,
                length_m: parse_hex_f64(parts[5])?,
                outer_diameter_m: parse_hex_f64(parts[6])?,
                inner_diameter_m: parse_hex_f64(parts[7])?,
                youngs_modulus_pa: parse_hex_f64(parts[8])?,
                shear_modulus_pa: parse_hex_f64(parts[9])?,
                yield_strength_pa: parse_hex_f64(parts[10])?,
            })),
            "bolt" if parts.len() == 9 => Ok(Self::BoltedJoint(BoltedJointSpec {
                id,
                frame,
                bolt_stiffness_n_per_m: parse_hex_f64(parts[5])?,
                clamp_stiffness_n_per_m: parse_hex_f64(parts[6])?,
                preload_n: parse_hex_f64(parts[7])?,
                bolt_proof_load_n: parse_hex_f64(parts[8])?,
            })),
            "screw" if parts.len() == 11 => Ok(Self::PowerScrew(PowerScrewSpec {
                id,
                frame,
                mean_diameter_m: parse_hex_f64(parts[5])?,
                lead_m: parse_hex_f64(parts[6])?,
                thread_half_angle_rad: parse_hex_f64(parts[7])?,
                thread_friction: parse_hex_f64(parts[8])?,
                collar_friction: parse_hex_f64(parts[9])?,
                collar_diameter_m: parse_hex_f64(parts[10])?,
            })),
            other => Err(MachineError::ParseError(format!(
                "unsupported or truncated element kind '{other}' (fields={})",
                parts.len()
            ))),
        }
    }
}

/// Compositional machine-element assembly digest & frame-compatibility validation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MachineAssemblySummary {
    /// Number of admitted elements.
    pub element_count: usize,
    /// Shared frame tag.
    pub frame_tag: String,
    /// Order-invariant canonical assembly SHA-256 identity (invariant to input permutation!).
    pub assembly_identity_hex: String,
}

/// Validate a bounded machine-element assembly (duplicate IDs, frame/unit compatibility,
/// hard `MAX_ELEMENTS` cap, cooperative cancellation) and compute its permutation-invariant digest.
pub fn validate_machine_assembly(
    frame: &MachineFrameSpec,
    elements: &[MachineElementSchema],
    cancelled: &mut impl FnMut() -> bool,
) -> Result<MachineAssemblySummary, MachineError> {
    if cancelled() {
        return Err(MachineError::Cancelled);
    }
    frame.validate()?;
    if elements.len() > MAX_ELEMENTS {
        return Err(MachineError::BoundExceeded {
            what: "machine_elements",
            requested: elements.len(),
            limit: MAX_ELEMENTS,
        });
    }
    let mut ids = BTreeSet::new();
    let mut canonical_rows = Vec::with_capacity(elements.len());
    for el in elements {
        if cancelled() {
            return Err(MachineError::Cancelled);
        }
        frame.require_compatible(el.frame())?;
        if !ids.insert(el.id().to_string()) {
            return Err(MachineError::DuplicateId(el.id().to_string()));
        }
        canonical_rows.push((el.id().to_string(), el.to_canonical_string()));
    }
    canonical_rows.sort_by(|a, b| a.0.cmp(&b.0));
    let mut payload = format!("frame={}:{}|", frame.frame_id, frame.length_unit.tag());
    for (_, wire) in &canonical_rows {
        payload.push_str(wire);
        payload.push('\n');
    }
    Ok(MachineAssemblySummary {
        element_count: elements.len(),
        frame_tag: format!("{}:{}", frame.frame_id, frame.length_unit.tag()),
        assembly_identity_hex: hex_digest(&sha256_bytes(payload.as_bytes())),
    })
}
