//! Frozen `fs-ports::Component` v1 lifting-surface aerodynamic owner
//! (`frankensim-rc-1109-root-3gc12.11.20.3`).
//!
//! One [`LiftingSurfaceComponent`] sits on a single rigid body and carries **all**
//! of that body's lifting surfaces (main wings, biplane stacks, canards, tails,
//! fins) behind **one shared** [`PreparedLattice`] influence matrix so multi-surface
//! interference (biplane Munk factor, wing-on-tail downwash, canard wake) emerges
//! directly from Biot–Savart induction rather than hard-coded scalar factors.
//!
//! # Port contract
//!
//! | Port | Carrier / role | Width | Receives | Returns |
//! | --- | --- | --- | --- | --- |
//! | `body_force` | Mechanical, `FlowIn` | 3 | `-v_mid` (world frame) [m/s] | `F_aero` (world frame) [N] |
//! | `body_torque` | Rotational, `FlowIn` | 3 | `-omega_mid` (body frame) [rad/s] | `tau_aero` (body frame) [N·m] |
//! | `wind` | Mechanical, `FlowIn` | 3 | `+v_wind` (world frame) [m/s] | `F_aero` (world frame) [N] |
//! | `heat` | Heat, `EffortIn` | 1 | `T_amb` [K] | `-P_diss` [W] |
//! | `control` (when `n_controls > 0`) | `SignalIn` | `n_controls` | control-surface incidence [rad] | — |
//! | `incident` (prescribed mode) | `SignalIn` | `3 * n_strips` | extra body-frame wash per strip [m/s] | — |
//! | `loads` | `SignalOut` | 4 | — | `[L, D, alpha_rad, beta_rad]` |
//! | `incident` (power mode, after `loads`) | Mechanical, `FlowIn` | `3 * n_strips` | extra body-frame wash per strip [m/s] | `-F_strip_body` [N] |
//!
//! Galilean power balance across the three mechanical ports:
//! `P_mech_in = F_world · (-v_mid) + F_world · (+v_wind) + tau_body · (-omega_mid)`
//! `          = -F_body · v_rel_body - tau_body · omega_mid`.
//! With [`LiftingSurfaceConfig::enable_incident_power_port`], the incident
//! port additionally contributes `-sum_s(F_strip_body[s] · incident[s])`.
//! Each strip force includes all its panel Kutta–Joukowski forces and profile
//! drag; pitching moments remain on `body_torque`. The new effort outputs are
//! appended after the existing fourteen outputs, preserving `loads` offsets.
//!
//! # Shadow pose
//!
//! [`LiftingSurfaceState`] advances a shadow rigid pose `(position_world, orientation)`
//! from the bonded mean `(v_mid_world, omega_mid_body)` using `fs-mbd`'s exact
//! midpoint attitude map: exact right exponential (`right_exp`) when `tau_body == 0`
//! and right Cayley (`q * normalize(1, 0.5 * dt * omega_mid)`) when `tau_body != 0`.
//! Midpoint velocity/force rotations use the smooth half-step Cayley attitude
//! `q_mid = q_old * normalize(1, 0.25 * dt * omega_mid)`.
//!
//! # Ground frame and time discretization
//!
//! [`GroundFrame::World`] fixes the declared plane in world coordinates. Its
//! image operator and chordwise circulation shares are reposed from the accepted
//! **start-of-window** shadow pose, then held fixed during that window's coupled
//! solve. This is a first-order explicit treatment of evolving ground geometry;
//! the input JVP/VJP remain exact for that discretization. [`GroundFrame::Body`]
//! preserves a plane fixed relative to the panel geometry. The straight wake
//! retains its declared body-frame direction in both modes. Ground crossings at
//! either endpoint refuse; this is not a continuous collision/contact solver.
//!
//! # Receipt & Passivity
//!
//! Stored energy is strictly `0.0`. When `P_mech_in >= 0`, all mechanical power
//! leaves on `heat` (`outputs[heat] = -P_mech_in`, `dissipated_j = P_mech_in * dt`,
//! `entropy_generated_j_per_k = dissipated_j / T_amb`, `numerical_loss_j = 0`).
//! A negative remainder within `negative_power_tolerance_w` is recorded explicitly
//! in `numerical_loss_j = P_mech_in * dt` (never silently clamped to zero); a larger
//! negative remainder is refused.
//!
//! # Exact `PortTangent` & Threading
//!
//! [`PortTangent`] implements the exact implicit-function-theorem linearization
//! (`jvp` and its exact discrete transpose `vjp`) through the half-step Cayley
//! attitude rotation, strip local kinematics, Reynolds-dependent smooth section
//! polar, nonlinear strip circulation root `R(Gamma; p) = 0`, Kutta–Joukowski
//! midpoint vortex forces, profile drag, quarter-chord pitching moment, heat flow,
//! and wind-axis `loads`. The component is `Send + Sync` with no `RefCell`.

#![deny(unsafe_code)]

use core::fmt;
use core::num::NonZeroUsize;
use std::sync::Arc;

use fs_exec::Cx;
use fs_exec::solver::snapshot_v2::StateIdentityCharterV2;
use fs_la::LuWorkspace;
use fs_math::det;
use fs_ports::component::{
    Class, Component, ContractViolation, PortRole, PortSpec, PortTangent, Proposal, Receipt,
};
use fs_ports::{PortKind, StableId};

use crate::Refusal;
use crate::images::GroundPlane;
use crate::nonlinear::StripSpec;
use crate::prepared::{GenericPanel, GenericSurface, PreparedLattice};

mod air;
mod ground;
pub use air::{AirAtPose, LatticeAir, LatticeVortex};
pub use ground::GroundFrame;
use ground::{GroundGeometry, GroundWorkspace};

const WING_STATE_TAG: u64 = 0x4653_574E_4743_4D31; // "FSWNGCM1"
const DEFAULT_NEWTON_TOL: f64 = 1.0e-12;
const DEFAULT_MAX_NEWTON_ITERS: usize = 32;
const DEFAULT_NEG_POWER_TOL_W: f64 = 1.0e-9;
/// Relaxation steps between two Newton attempts, and the most rounds of them (see `evaluate_into`).
const SETTLING_STEPS: usize = 16;
const SETTLING_ROUNDS: usize = 32;
/// Identity tag emitted only when `InducedAngle::Exact` is active.
const EXACT_INDUCED_ANGLE_TAG: u64 = 0x4558_414E_474C_0001;
/// Exact double-sided laminar Blasius (1908) flat-plate friction factor
/// `4 * f''(0)`, where `f''(0) = 0.33205733621519630` solves `f''' + (1/2) f f'' = 0`,
/// `f(0) = f'(0) = 0`, `f'(inf) = 1`. Two-sided viscous drag on planform area `A`
/// and chord `c` is `F_t = -4 * f''(0) * A * sqrt(rho * mu / c) * sqrt(|v_t|) * v_t`
/// (`C_{D,f} = 8 * f''(0) / sqrt(Re_c)`).
const BLASIUS_FOUR_FPP0: f64 = 1.328_229_344_860_785_2;
/// Identity tag emitted only when `LowSpeedClosure::SeparatedFlatPlate` is active.
const LOW_SPEED_SEPARATED_TAG: u64 = 0x4C53_4650_0001; // "LSFP\0\1"

/// Output slot index inside the width-4 `loads` `SignalOut` port: wind-axis lift [N].
pub const LOAD_LIFT_N: usize = 0;
/// Output slot index inside `loads`: wind-axis drag [N] (emergent induced + profile).
pub const LOAD_DRAG_N: usize = 1;
/// Output slot index inside `loads`: body angle of attack `atan2(v_z, v_x)` [rad].
pub const LOAD_ALPHA_RAD: usize = 2;
/// Output slot index inside `loads`: body sideslip angle `atan2(v_y, sqrt(v_x^2 + v_z^2))` [rad].
pub const LOAD_BETA_RAD: usize = 3;

/// Smooth 2-D aerodynamic section sample `(cl, cd, cm_quarter)` plus exact
/// partial derivatives wrt effective incidence `alpha_eff [rad]` and chord
/// Reynolds number `Re`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SectionSample {
    /// Section lift coefficient `c_l`.
    pub cl: f64,
    /// Section profile drag coefficient `c_d >= 0`.
    pub cd: f64,
    /// Section quarter-chord pitching moment coefficient `c_{m,c/4}`.
    pub cm: f64,
    /// Partial derivative `∂c_l / ∂α` [1/rad].
    pub dcl_dalpha: f64,
    /// Partial derivative `∂c_l / ∂Re`.
    pub dcl_dre: f64,
    /// Partial derivative `∂c_d / ∂α` [1/rad].
    pub dcd_dalpha: f64,
    /// Partial derivative `∂c_d / ∂Re`.
    pub dcd_dre: f64,
    /// Partial derivative `∂c_m / ∂α` [1/rad].
    pub dcm_dalpha: f64,
    /// Partial derivative `∂c_m / ∂Re`.
    pub dcm_dre: f64,
}

impl SectionSample {
    fn is_valid(self) -> bool {
        self.cl.is_finite()
            && self.cd.is_finite()
            && self.cd >= 0.0
            && self.cm.is_finite()
            && self.dcl_dalpha.is_finite()
            && self.dcl_dre.is_finite()
            && self.dcd_dalpha.is_finite()
            && self.dcd_dre.is_finite()
            && self.dcm_dalpha.is_finite()
            && self.dcm_dre.is_finite()
    }
}

/// Thread-safe, allocation-free 2-D section polar evaluated per spanwise strip.
pub trait SectionModel: Send + Sync {
    /// Fast allocation-free pre-check used during Newton backtracking line search so
    /// rejected out-of-domain trial steps do not allocate a formatted [`Refusal`].
    fn in_domain(&self, _strip: usize, alpha_rad: f64, reynolds: f64) -> bool {
        alpha_rad.is_finite() && reynolds.is_finite() && reynolds > 0.0
    }

    /// Lower chord Reynolds-number validity bound `re_min` for `strip`, if bounded below.
    ///
    /// Used by [`LowSpeedClosure::SeparatedFlatPlate`] to distinguish sub-domain low-speed
    /// flow (`Re < re_min`, routed to zero-circulation separated flat-plate drag) from
    /// high-Reynolds (`Re > re_max`) and high-incidence refusals (which always remain refused).
    fn re_min(&self, _strip: usize) -> Option<f64> {
        None
    }

    /// Evaluate `(cl, cd, cm)` and exact partial derivatives at `(strip, alpha_rad, reynolds)`.
    ///
    /// # Errors
    /// Return a typed [`Refusal`] if `(alpha_rad, reynolds)` is outside the section's domain.
    fn eval(&self, strip: usize, alpha_rad: f64, reynolds: f64) -> Result<SectionSample, Refusal>;

    /// Append deterministic identity words representing this section model's parameters.
    fn append_identity_words(&self, words: &mut Vec<u64>);
}

pub use fs_airfoil::polar::MeanLine;

/// What thin-airfoil theory needs to know of a section's camber line.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThinCamber {
    /// Angle of zero lift [rad].
    pub zero_lift_rad: f64,
    /// Angle at which the stream meets the leading edge smoothly [rad]. The stall is measured from it: a
    /// thin section stalls when the flow has to turn too sharply round its edge, on either side.
    pub smooth_entry_rad: f64,
    /// Pitching moment coefficient about the quarter chord.
    pub cm_quarter: f64,
}

impl ThinCamber {
    /// A parabola of depth `camber_ratio` chords: `cl = 2π(α + 2 f/c)`, `cm = -π f/c`.
    #[must_use]
    pub const fn parabolic(camber_ratio: f64) -> Self {
        Self {
            zero_lift_rad: -2.0 * camber_ratio,
            smooth_entry_rad: 0.0,
            cm_quarter: -core::f64::consts::PI * camber_ratio,
        }
    }

    /// Any camber line `fs-airfoil` knows.
    ///
    /// # Errors
    /// The camber line's own refusal.
    pub fn from_mean_line(line: MeanLine) -> Result<Self, Refusal> {
        let map_err = |e: fs_airfoil::Refusal| Refusal {
            code: e.code,
            message: e.message,
            ranked_repairs: e.ranked_repairs,
        };
        Ok(Self {
            zero_lift_rad: fs_airfoil::polar::zero_lift_angle_rad(line).map_err(map_err)?,
            smooth_entry_rad: fs_airfoil::polar::smooth_entry_angle_rad(line).map_err(map_err)?,
            cm_quarter: fs_airfoil::polar::thin_airfoil_mean_line(0.0, line, 6.0)
                .map_err(map_err)?
                .cm_quarter,
        })
    }
}

/// Exact thin-airfoil section with declared quadratic profile drag
/// `cd(alpha) = cd0 + cd_alpha2 * (alpha - alpha_cd_min)^2`, and an optional stall.
///
/// The stall is that of a thin section: as the flow turns ever more sharply round the leading edge, by
/// `x = alpha - smooth_entry`, the part `1 - exp(-(x / stall_turn)^2)` of the load goes over from thin-airfoil flow to
/// a separated plate. The plate is Rayleigh's and Kirchhoff's, `cn = cd90 (4 + pi) sin / (4 + pi |sin|)`, with its
/// centre of pressure `1/2 - 3/4 cos / (4 + pi |sin|)` chords behind the edge. They computed 0.88 broadside, with
/// still air behind the plate; `cd90 = 1.98` is the measured value, wake suction included (Hoerner 1965).
///
/// The lift so reaches a plateau and does not drop off a cliff. A lifting line needs that: where the lift of a
/// section falls faster with angle than about `2 / (chord * downwash of a unit zigzag)`, some 2 per radian for
/// strips of a chord's width, neighbouring strips can settle at angles tens of degrees apart. With a camber of 1/20
/// it holds for `stall_turn` of 8 degrees and more.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThinAirfoilSection {
    /// The camber line: `cl = 2π(α - zero_lift)`.
    pub camber: ThinCamber,
    /// Zero-lift / minimum profile drag coefficient `cd0 >= 0` (0 for pure induced-drag oracles).
    pub cd0: f64,
    /// Quadratic profile-drag coefficient `cd_alpha2 >= 0` [1/rad^2].
    pub cd_alpha2: f64,
    /// Incidence of minimum profile drag [rad].
    pub alpha_cd_min_rad: f64,
    /// Include the camber line's pitching moment about the quarter chord.
    pub include_cm: bool,
    /// Turning at the leading edge [rad], either way from [`ThinCamber::smooth_entry_rad`], at which `1 - 1/e` of the
    /// load has gone over to separated flow. `None` never stalls.
    pub stall_turn_rad: Option<f64>,
    /// Minimum/maximum admitted angle of attack magnitude [rad] (must be in `(0, pi)`).
    pub max_abs_alpha_rad: f64,
    /// Admitted chord Reynolds number range `[re_min, re_max]` (`0 < re_min <= re_max`).
    pub re_domain: (f64, f64),
}

impl ThinAirfoilSection {
    /// Pure inviscid symmetric thin-airfoil section (`cl = 2π α`, `cd = 0`, `cm = 0`)
    /// with declared validity domain.
    #[must_use]
    pub const fn inviscid_symmetric(re_min: f64, re_max: f64) -> Self {
        Self {
            camber: ThinCamber::parabolic(0.0),
            cd0: 0.0,
            cd_alpha2: 0.0,
            alpha_cd_min_rad: 0.0,
            include_cm: false,
            stall_turn_rad: None,
            max_abs_alpha_rad: 1.4,
            re_domain: (re_min, re_max),
        }
    }

    /// Validate section parameters.
    pub fn validate(&self) -> Result<(), Refusal> {
        if !self.camber.zero_lift_rad.is_finite()
            || self.camber.zero_lift_rad.abs() > 0.5
            || !self.camber.smooth_entry_rad.is_finite()
            || self.camber.smooth_entry_rad.abs() > 0.5
            || !self.camber.cm_quarter.is_finite()
            || !self.cd0.is_finite()
            || self.cd0 < 0.0
            || !self.cd_alpha2.is_finite()
            || self.cd_alpha2 < 0.0
            || !self.alpha_cd_min_rad.is_finite()
            || !self.max_abs_alpha_rad.is_finite()
            || self.max_abs_alpha_rad <= 0.0
            || self.max_abs_alpha_rad >= core::f64::consts::PI
            || !self.re_domain.0.is_finite()
            || !self.re_domain.1.is_finite()
            || self.re_domain.0 <= 0.0
            || self.re_domain.0 > self.re_domain.1
        {
            return Err(refuse(
                "section-params-invalid",
                "invalid ThinAirfoilSection parameters or validity domain".into(),
                "supply finite non-negative drag parameters and valid Re/alpha ranges",
            ));
        }
        if let Some(turn) = self.stall_turn_rad
            && !(turn.is_finite() && turn > 0.0)
        {
            return Err(refuse(
                "section-params-invalid",
                "stall_turn_rad must be positive and finite".into(),
                "supply the turning at the leading edge that separates the flow, in radians",
            ));
        }
        Ok(())
    }
}

impl SectionModel for ThinAirfoilSection {
    fn re_min(&self, _strip: usize) -> Option<f64> {
        Some(self.re_domain.0)
    }

    fn in_domain(&self, _strip: usize, alpha_rad: f64, reynolds: f64) -> bool {
        alpha_rad.is_finite()
            && alpha_rad.abs() <= self.max_abs_alpha_rad
            && reynolds.is_finite()
            && reynolds >= self.re_domain.0
            && reynolds <= self.re_domain.1
    }

    fn eval(&self, _strip: usize, alpha_rad: f64, reynolds: f64) -> Result<SectionSample, Refusal> {
        if !alpha_rad.is_finite() || alpha_rad.abs() > self.max_abs_alpha_rad {
            return Err(refuse(
                "alpha-outside-domain",
                format!(
                    "alpha {alpha_rad} rad outside [-{}, {}]",
                    self.max_abs_alpha_rad, self.max_abs_alpha_rad
                ),
                "stay within the section polar alpha domain",
            ));
        }
        if !reynolds.is_finite() || reynolds < self.re_domain.0 || reynolds > self.re_domain.1 {
            return Err(refuse(
                "reynolds-outside-domain",
                format!(
                    "Re {reynolds} outside [{}, {}]",
                    self.re_domain.0, self.re_domain.1
                ),
                "check speed, chord, density, viscosity, or card Re domain",
            ));
        }
        let two_pi = 2.0 * core::f64::consts::PI;
        let cl_att = two_pi * (alpha_rad - self.camber.zero_lift_rad);
        let dcl_att = two_pi;
        let da = alpha_rad - self.alpha_cd_min_rad;
        let cd_att = self.cd0 + self.cd_alpha2 * da * da;
        let dcd_att = 2.0 * self.cd_alpha2 * da;
        let cm_att = if self.include_cm {
            self.camber.cm_quarter
        } else {
            0.0
        };

        let Some(stall_turn) = self.stall_turn_rad else {
            return Ok(SectionSample {
                cl: cl_att,
                cd: cd_att,
                cm: cm_att,
                dcl_dalpha: dcl_att,
                dcl_dre: 0.0,
                dcd_dalpha: dcd_att,
                dcd_dre: 0.0,
                dcm_dalpha: 0.0,
                dcm_dre: 0.0,
            });
        };

        // The separated plate.
        let pi = core::f64::consts::PI;
        let (s, c) = (det::sin(alpha_rad), det::cos(alpha_rad));
        let depth = 4.0 + pi * s.abs();
        let broad = 1.98 * (4.0 + pi);
        let cn = broad * s / depth;
        let dcn = broad * 4.0 * c / (depth * depth);
        let (cl_sep, dcl_sep) = (cn * c, dcn * c - cn * s);
        let (cd_sep, dcd_sep) = (self.cd0 + cn * s, dcn * s + cn * c);
        let (cm_sep, dcm_sep) = if self.include_cm {
            let arm = 0.25 - 0.75 * c / depth;
            let darm = 0.75 * (s / depth + pi * c * c * s.signum() / (depth * depth));
            (-cn * arm, -dcn * arm - cn * darm)
        } else {
            (0.0, 0.0)
        };

        let x = (alpha_rad - self.camber.smooth_entry_rad) / stall_turn;
        let attached = det::exp(-x * x);
        let w = 1.0 - attached;
        let dw = 2.0 * x * attached / stall_turn;
        Ok(SectionSample {
            cl: attached * cl_att + w * cl_sep,
            cd: attached * cd_att + w * cd_sep,
            cm: attached * cm_att + w * cm_sep,
            dcl_dalpha: attached * dcl_att + w * dcl_sep + dw * (cl_sep - cl_att),
            dcl_dre: 0.0,
            dcd_dalpha: attached * dcd_att + w * dcd_sep + dw * (cd_sep - cd_att),
            dcd_dre: 0.0,
            dcm_dalpha: w * dcm_sep + dw * (cm_sep - cm_att),
            dcm_dre: 0.0,
        })
    }

    fn append_identity_words(&self, words: &mut Vec<u64>) {
        words.push(0x5448_494E_4149_5232); // "THINAIR2"
        words.push(canon_zero(self.camber.zero_lift_rad).to_bits());
        words.push(canon_zero(self.camber.smooth_entry_rad).to_bits());
        words.push(canon_zero(self.camber.cm_quarter).to_bits());
        words.push(canon_zero(self.cd0).to_bits());
        words.push(canon_zero(self.cd_alpha2).to_bits());
        words.push(canon_zero(self.alpha_cd_min_rad).to_bits());
        words.push(u64::from(self.include_cm));
        match self.stall_turn_rad {
            None => words.push(0),
            Some(turn) => {
                words.push(1);
                words.push(canon_zero(turn).to_bits());
            }
        }
        words.push(canon_zero(self.max_abs_alpha_rad).to_bits());
        words.push(canon_zero(self.re_domain.0).to_bits());
        words.push(canon_zero(self.re_domain.1).to_bits());
    }
}

/// Shared [`fs_airfoil::polar::SectionPolar`] adapter implementing [`SectionModel`]
/// so `LiftingSurfaceComponent<SectionPolar>` evaluates cited `fs-matdb` airfoil
/// packs directly with allocation-free domain pre-checks during Newton backtracking.
impl SectionModel for fs_airfoil::polar::SectionPolar {
    fn re_min(&self, _strip: usize) -> Option<f64> {
        Some(self.reynolds_domain().0)
    }

    fn in_domain(&self, _strip: usize, alpha_rad: f64, reynolds: f64) -> bool {
        fs_airfoil::polar::SectionPolar::in_domain(self, alpha_rad, reynolds)
    }

    fn eval(&self, _strip: usize, alpha_rad: f64, reynolds: f64) -> Result<SectionSample, Refusal> {
        let map_err = |e: fs_airfoil::Refusal| Refusal {
            code: e.code,
            message: e.message,
            ranked_repairs: e.ranked_repairs,
        };
        let (base, regime) = self
            .eval_with_regime(alpha_rad, reynolds)
            .map_err(map_err)?;

        let h_a = 1.0e-6_f64;
        let a_p_ok = fs_airfoil::polar::SectionPolar::in_domain(self, alpha_rad + h_a, reynolds);
        let a_m_ok = fs_airfoil::polar::SectionPolar::in_domain(self, alpha_rad - h_a, reynolds);
        let (mut dcl_da, dcd_da, mut dcm_da) = if a_p_ok && a_m_ok {
            let p = self.eval(alpha_rad + h_a, reynolds).map_err(map_err)?;
            let m = self.eval(alpha_rad - h_a, reynolds).map_err(map_err)?;
            let inv = 0.5 / h_a;
            (
                (p.cl - m.cl) * inv,
                (p.cd - m.cd) * inv,
                (p.cm_quarter - m.cm_quarter) * inv,
            )
        } else if a_p_ok {
            let p = self.eval(alpha_rad + h_a, reynolds).map_err(map_err)?;
            let inv = 1.0 / h_a;
            (
                (p.cl - base.cl) * inv,
                (p.cd - base.cd) * inv,
                (p.cm_quarter - base.cm_quarter) * inv,
            )
        } else if a_m_ok {
            let m = self.eval(alpha_rad - h_a, reynolds).map_err(map_err)?;
            let inv = 1.0 / h_a;
            (
                (base.cl - m.cl) * inv,
                (base.cd - m.cd) * inv,
                (base.cm_quarter - m.cm_quarter) * inv,
            )
        } else {
            (0.0, 0.0, 0.0)
        };

        let h_re = (1.0e-4 * reynolds).max(1.0e-3);
        let r_p_ok = fs_airfoil::polar::SectionPolar::in_domain(self, alpha_rad, reynolds + h_re);
        let r_m_ok = fs_airfoil::polar::SectionPolar::in_domain(self, alpha_rad, reynolds - h_re);
        let (mut dcl_dr, dcd_dr, mut dcm_dr) = if r_p_ok && r_m_ok {
            let p = self.eval(alpha_rad, reynolds + h_re).map_err(map_err)?;
            let m = self.eval(alpha_rad, reynolds - h_re).map_err(map_err)?;
            let inv = 0.5 / h_re;
            (
                (p.cl - m.cl) * inv,
                (p.cd - m.cd) * inv,
                (p.cm_quarter - m.cm_quarter) * inv,
            )
        } else if r_p_ok {
            let p = self.eval(alpha_rad, reynolds + h_re).map_err(map_err)?;
            let inv = 1.0 / h_re;
            (
                (p.cl - base.cl) * inv,
                (p.cd - base.cd) * inv,
                (p.cm_quarter - base.cm_quarter) * inv,
            )
        } else if r_m_ok {
            let m = self.eval(alpha_rad, reynolds - h_re).map_err(map_err)?;
            let inv = 1.0 / h_re;
            (
                (base.cl - m.cl) * inv,
                (base.cd - m.cd) * inv,
                (base.cm_quarter - m.cm_quarter) * inv,
            )
        } else {
            (0.0, 0.0, 0.0)
        };

        // Inside the attached regime, lift and quarter-chord moment are exact analytic
        // Glauert thin-airfoil linear functions independent of Reynolds number.
        if regime == fs_airfoil::polar::PolarRegime::Attached {
            dcl_da = 2.0 * core::f64::consts::PI;
            dcl_dr = 0.0;
            dcm_da = 0.0;
            dcm_dr = 0.0;
        }

        Ok(SectionSample {
            cl: base.cl,
            cd: base.cd,
            cm: base.cm_quarter,
            dcl_dalpha: dcl_da,
            dcl_dre: dcl_dr,
            dcd_dalpha: dcd_da,
            dcd_dre: dcd_dr,
            dcm_dalpha: dcm_da,
            dcm_dre: dcm_dr,
        })
    }

    fn append_identity_words(&self, words: &mut Vec<u64>) {
        words.push(0x504F_4C41_525F_5631_u64); // "POLAR_V1"
        let bytes = self.identity_hash();
        for chunk in bytes.as_bytes().chunks_exact(8) {
            words.push(u64::from_le_bytes(chunk.try_into().expect("8-byte chunk")));
        }
    }
}

/// One control-surface channel mapping an input deflection `delta [rad]` onto a
/// subset of spanwise strips via `(strip_index, incidence_gain)` pairs.
#[derive(Clone, Debug, PartialEq)]
pub struct ControlSurfaceMap {
    /// Human-readable control label (e.g. `"elevator"`, `"aileron"`, `"rudder"`).
    pub name: String,
    /// `(strip_index, gain)` entries added to each affected strip's effective incidence.
    pub strip_gains: Vec<(usize, f64)>,
}

/// Certified flat ground plane fixed in the **world** frame:
/// `dot(normal_world, x_world) = offset_world_m`, where `normal_world` is a unit
/// vector pointing INTO the ground (e.g. `[0, 0, 1]`, `offset_world_m = 0.0` for
/// NED `z = 0`, or `[0, 0, -1]`, `offset_world_m = 0.0` for Z-up `z = 0`).
///
/// At each midpoint evaluation `(pos_mid_world, q_mid)`, [`LiftingSurfaceComponent`]
/// pulls the plane into body coordinates and adds exact [`GroundPlane::image_horseshoe_velocity`]
/// mirror terms to the precomputed free-air operators inside its reusable workspace
/// with zero warm heap allocations.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WorldGroundPlane {
    /// Unit world-frame normal pointing INTO the ground.
    pub normal_world: [f64; 3],
    /// Plane offset `d` in `dot(normal_world, x_world) = d` [m].
    pub offset_world_m: f64,
    /// FlatnessCertificate fitted slope magnitude (admitted via [`GroundPlane::admit`]).
    pub certificate_slope: f64,
    /// FlatnessCertificate RMS residual [m] (admitted via [`GroundPlane::admit`]).
    pub certificate_rms_m: f64,
    /// Optional positive C¹ minimum panel clearance floor [m]. Set to `0.0` for
    /// strict `aircraft-below-ground` refusal whenever any panel touches the plane.
    pub clearance_floor_m: f64,
    /// Half-width [m] of the C¹ cubic smoothing band around `clearance_floor_m`
    /// (`>= 0.0`; ignored when `clearance_floor_m == 0.0`).
    pub clearance_band_m: f64,
}

impl WorldGroundPlane {
    fn admit(&self) -> Result<(), LiftingSurfaceError> {
        let probe = GroundPlane {
            normal: self.normal_world,
            offset_m: self.offset_world_m,
            certificate_slope: self.certificate_slope,
            certificate_rms_m: self.certificate_rms_m,
        };
        probe.admit()?;
        if !self.clearance_floor_m.is_finite()
            || self.clearance_floor_m < 0.0
            || !self.clearance_band_m.is_finite()
            || self.clearance_band_m < 0.0
        {
            return Err(LiftingSurfaceError::Invalid(
                "world_ground clearance_floor_m and clearance_band_m must be finite and nonnegative",
            ));
        }
        Ok(())
    }

    /// Pull the certified world ground plane into body coordinates at `(pos_mid_w, q_mid)`.
    fn body_plane(
        &self,
        pos_mid_w: [f64; 3],
        q_mid: [f64; 4],
        cg_m: [f64; 3],
        panel_pts: &[([f64; 3], [f64; 3], [f64; 3])],
    ) -> Result<GroundPlane, LiftingSurfaceError> {
        let q_unit = normalize_unit_quat_if_drifted(q_mid);
        let n_raw = quat_rotate_w2b(q_unit, self.normal_world);
        let n_mag = norm(n_raw);
        if !(n_mag > 0.0 && n_mag.is_finite()) {
            return Err(LiftingSurfaceError::NonFinite);
        }
        let n_body = scale(n_raw, 1.0 / n_mag);
        let raw_offset =
            self.offset_world_m - dot(self.normal_world, pos_mid_w) + dot(n_body, cg_m);
        let mut max_proj = f64::NEG_INFINITY;
        for &(a, b, ctrl) in panel_pts {
            max_proj = max_proj
                .max(dot(n_body, a))
                .max(dot(n_body, b))
                .max(dot(n_body, ctrl));
        }
        let raw_clearance = raw_offset - max_proj;
        if !raw_clearance.is_finite() {
            return Err(LiftingSurfaceError::NonFinite);
        }
        let eff_clearance = if self.clearance_floor_m > 0.0 {
            smooth_clearance_floor(raw_clearance, self.clearance_floor_m, self.clearance_band_m)
        } else {
            if !(raw_clearance > 0.0) {
                return Err(refuse(
                    "aircraft-below-ground",
                    format!("panel clearance {raw_clearance} m is at/below world ground plane"),
                    "contact and crash regimes require positive clearance or an explicit clearance_floor_m",
                )
                .into());
            }
            raw_clearance
        };
        Ok(GroundPlane {
            normal: n_body,
            offset_m: max_proj + eff_clearance,
            certificate_slope: self.certificate_slope,
            certificate_rms_m: self.certificate_rms_m,
        })
    }
}

/// Normalize an admitted drifted quaternion onto SO(3) while leaving exact unit
/// (and zero/non-finite fail-closed) quaternions bit-identical.
fn normalize_unit_quat_if_drifted(q: [f64; 4]) -> [f64; 4] {
    let q2 = quat_norm2(q);
    if q2 > 0.0 && q2.is_finite() && q2 != 1.0 {
        let inv_q = 1.0 / det::sqrt(q2);
        [q[0] * inv_q, q[1] * inv_q, q[2] * inv_q, q[3] * inv_q]
    } else {
        q
    }
}

/// C¹ cubic floor smoothly clamping `x` above `floor` over `[floor - band, floor + band]`.
fn smooth_clearance_floor(x: f64, floor: f64, band: f64) -> f64 {
    if band <= 0.0 || x >= floor + band {
        return x.max(floor);
    }
    if x <= floor - band {
        return floor;
    }
    let u = (x - (floor - band)) / (2.0 * band);
    // Integral of 3 u^2 - 2 u^3 is u^3 - 0.5 u^4, scaling transition slope smoothly 0 -> 1.
    floor + (2.0 * band) * (u * u * u * (1.0 - 0.5 * u))
}

/// Per-strip aerodynamic closure when relative airspeed vanishes or a strip leaves
/// the attached forward-flight lifting-line domain (`u_c <= 0` or `Re < re_min`).
///
/// Defaults to [`Self::Refuse`] so existing strict lifting-line admission rules and
/// component identity digests remain bit-identical unless opted in.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LowSpeedClosure {
    /// Strictly refuse zero global relative airspeed (`||v_rel|| == 0`), zero or
    /// reversed local chordwise flow (`u_c <= 0`), and sub-domain Reynolds numbers
    /// (`Re < re_min`).
    #[default]
    Refuse,
    /// Zero-parameter, strictly passive, globally `C^1` low-speed / reversed-flow
    /// strip closure (`Gamma_s = 0`, `M_{c/4} = 0`) for calm-wind launch, skid
    /// braking-to-rest, crossflow, and mixed propeller-slipstream states:
    ///
    /// - Global `||v_rel|| == 0` is admitted; wind-axis diagnostic `loads` project
    ///   onto `wake_dir_body` with `alpha_rad = beta_rad = 0`.
    /// - Strips with `||v_loc|| == 0` are quiescent (`Gamma_s = 0`, `F_s = 0`).
    /// - Strips with `||v_loc|| > 0` and either `u_c <= 0` or chordwise Reynolds number
    ///   `Re_c = rho * u_c * c / mu < section.re_min(s)` carry zero circulation and the
    ///   sum of two textbook zero-parameter forces:
    ///   1. **Normal separated pressure** (Rayleigh 1876 / Kirchhoff 1869 free-streamline
    ///      flat plate, `C_N(alpha) = 2 pi sin(alpha) / (4 + pi |sin(alpha)|)`):
    ///      `f_n = -pi * rho * A * v_eff^2 * u_n / (4 * v_eff + pi * |u_n|)` along `up_dir`.
    ///   2. **Double-sided laminar tangential skin friction** (Blasius 1908,
    ///      `C_{D,f} = 8 f''(0) / sqrt(Re_c)` with chord length `c` applied isotropically
    ///      to the in-plane velocity `v_t = v_loc - u_n * up_dir`):
    ///      `F_t = -4 * f''(0) * A * sqrt(rho * mu / c) * sqrt(|v_t|) * v_t`.
    /// - Strips with `u_c > 0` and `Re_c >= re_min` (which guarantees `Re(v_eff) >= re_min`)
    ///   remain on the full coupled lifting-line Newton solve (bit-identical when all strips
    ///   are lifting and `||v_rel|| > 0`). High-Reynolds (`Re > re_max`) and high-incidence
    ///   forward-flight refusals stay refused.
    ///
    /// **Non-claim:** omits the 2-D Oseen logarithmic creeping-flow drag enhancement below
    /// `Re_c ~ 1` (e.g. `< ~7 um/s` at 2 m chord in sea-level air) rather than introducing a
    /// fitted crossover threshold, and uses strip chord `c` as the characteristic length for
    /// oblique/spanwise tangential skin friction.
    SeparatedFlatPlate,
}

/// How the downwash `w` of the wake turns the flow that a strip meets.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum InducedAngle {
    /// `atan2(u_n, u_c) + w / V`: the lifting line's small-angle form, for `|w| << V`.
    #[default]
    Small,
    /// `atan2(u_n + w, u_c)`: the angle of the summed velocity. It stays within a right angle of the chord
    /// however slow a strip is next to its neighbours, as on a wing at rest partly in a propeller's wash,
    /// where `w / V` can pass any limit.
    Exact,
}

/// Construction parameters for [`LiftingSurfaceComponent`].
///
/// Air density `rho_kg_m3` and dynamic viscosity `mu_pa_s` are **always** explicit
/// caller-supplied values (never hard-coded constants).
#[derive(Clone, Debug, PartialEq)]
pub struct LiftingSurfaceConfig {
    /// Ambient air mass density `rho` [kg/m^3] (`> 0`).
    pub rho_kg_m3: f64,
    /// Ambient air dynamic viscosity `mu` [Pa·s] (`> 0`).
    pub mu_pa_s: f64,
    /// Body-frame reference center of mass `cg_m` [m] about which torques are summed.
    pub cg_m: [f64; 3],
    /// Unit body-frame straight trailing-wake direction (typically `[1.0, 0.0, 0.0]`).
    pub wake_dir_body: [f64; 3],
    /// Optional certified flat ground plane, interpreted in `ground_frame`.
    pub ground: Option<GroundPlane>,
    /// Frame in which `ground` is fixed. World geometry is sampled at the
    /// accepted start of each window, a first-order explicit time treatment.
    pub ground_frame: GroundFrame,
    /// Optional dynamic certified flat ground plane fixed in the world frame,
    /// re-posed at the step midpoint with optional C^1 clearance floor (mutually exclusive with `ground`).
    pub world_ground: Option<WorldGroundPlane>,
    /// Control-surface incidence maps (if non-empty, exposes the `control` `SignalIn` port).
    pub controls: Vec<ControlSurfaceMap>,
    /// If `true`, exposes the optional `incident` `SignalIn` port (`3 * n_strips` body-frame wash [m/s]).
    /// Superseded by `enable_incident_power_port` when both flags are set.
    pub enable_incident_port: bool,
    /// If `true`, enables `incident` as a mechanical `FlowIn` power port instead
    /// of a prescribed signal. Its body-frame effort is the negative physical
    /// force on each strip [N], conjugate to the supplied wash velocity [m/s].
    /// This flag enables the port even when `enable_incident_port` is `false`.
    pub enable_incident_power_port: bool,
    /// Low-speed / calm-wind / reversed-flow per-strip closure (defaults to [`LowSpeedClosure::Refuse`]).
    pub low_speed_closure: LowSpeedClosure,
    /// How downwash turns the flow at a strip (defaults to [`InducedAngle::Small`]).
    pub induced_angle: InducedAngle,
    /// Newton strip-circulation residual tolerance (`max_s |R_s| <= newton_tol * (1 + |Gamma_s|)`).
    pub newton_tol: f64,
    /// Maximum exact Newton iterations per `propose` / tangent solve (`1..=128`).
    pub max_newton_iters: usize,
    /// Maximum magnitude of a tiny negative mechanical-power remainder [W] routed into
    /// `Receipt::numerical_loss_j` instead of refusing (never silently clamped to zero).
    pub negative_power_tolerance_w: f64,
}

impl LiftingSurfaceConfig {
    /// Create a minimal configuration with explicitly supplied density and viscosity.
    #[must_use]
    pub fn new(rho_kg_m3: f64, mu_pa_s: f64) -> Self {
        Self {
            rho_kg_m3,
            mu_pa_s,
            cg_m: [0.0; 3],
            wake_dir_body: [1.0, 0.0, 0.0],
            ground: None,
            ground_frame: GroundFrame::Body,
            world_ground: None,
            controls: Vec::new(),
            enable_incident_port: false,
            enable_incident_power_port: false,
            low_speed_closure: LowSpeedClosure::Refuse,
            induced_angle: InducedAngle::Small,
            newton_tol: DEFAULT_NEWTON_TOL,
            max_newton_iters: DEFAULT_MAX_NEWTON_ITERS,
            negative_power_tolerance_w: DEFAULT_NEG_POWER_TOL_W,
        }
    }
}

/// Typed refusal returned by [`LiftingSurfaceComponent`].
#[derive(Clone, Debug, PartialEq)]
pub enum LiftingSurfaceError {
    /// Invalid configuration, port width, timestep, or state binding.
    Invalid(&'static str),
    /// Non-finite state, input, force, or derivative.
    NonFinite,
    /// Heat-port ambient temperature must be strictly positive and finite [K].
    TemperatureOutOfDomain(f64),
    /// Local chordwise velocity at a strip was zero or reversed.
    ReversedChordwiseFlow {
        /// Zero-based strip index.
        strip: usize,
        /// Chordwise component `u_c` [m/s].
        chordwise_mps: f64,
    },
    /// Mechanical power entering the component was negative beyond `negative_power_tolerance_w`.
    NegativeDissipation {
        /// Raw entering mechanical power [W] (`< -tolerance_w`).
        power_in_w: f64,
        /// Admitted negative-remainder tolerance [W].
        tolerance_w: f64,
    },
    /// Nonlinear strip circulation Newton solver failed to converge or hit singular Jacobian.
    NewtonFailed(&'static str),
    /// Cooperative cancellation requested through [`Cx`].
    Cancelled,
    /// Underlying `fs-wing` lattice or section refusal.
    Wing(Refusal),
    /// Port layout declaration violation from `fs-ports`.
    Port(ContractViolation),
}

impl fmt::Display for LiftingSurfaceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(msg) => write!(f, "invalid lifting-surface component input: {msg}"),
            Self::NonFinite => f.write_str("non-finite lifting-surface state, input, or load"),
            Self::TemperatureOutOfDomain(t) => {
                write!(f, "lifting-surface heat-port temperature {t} K must be > 0")
            }
            Self::ReversedChordwiseFlow {
                strip,
                chordwise_mps,
            } => write!(
                f,
                "strip {strip} has non-positive chordwise flow {chordwise_mps} m/s"
            ),
            Self::NegativeDissipation {
                power_in_w,
                tolerance_w,
            } => write!(
                f,
                "negative mechanical dissipation {power_in_w:e} W exceeds tolerance {tolerance_w:e} W"
            ),
            Self::NewtonFailed(msg) => write!(f, "lifting-surface Newton closure failed: {msg}"),
            Self::Cancelled => f.write_str("lifting-surface step cancelled"),
            Self::Wing(r) => write!(f, "fs-wing refusal [{}]: {}", r.code, r.message),
            Self::Port(p) => write!(f, "lifting-surface port violation: {p}"),
        }
    }
}

impl std::error::Error for LiftingSurfaceError {}

impl From<Refusal> for LiftingSurfaceError {
    fn from(value: Refusal) -> Self {
        Self::Wing(value)
    }
}

impl From<ContractViolation> for LiftingSurfaceError {
    fn from(value: ContractViolation) -> Self {
        Self::Port(value)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StripRegime {
    Lifting,
    Quiescent,
    SeparatedFlatPlate,
}

/// Pre-allocated transient scratch buffers carried inside [`LiftingSurfaceState`]
/// so `propose` executes with zero warm heap allocations while the component
/// remains immutable, `Send + Sync`, and free of `RefCell`.
///
/// Excluded from [`Component::STATE_CHARTER`], `PartialEq`, and checkpoint codecs.
#[derive(Debug)]
struct LiftingSurfaceWorkspace {
    n_panels: usize,
    n_strips: usize,
    lu_strip: LuWorkspace,
    strip_regime: Vec<StripRegime>,
    v_loc_s: Vec<[f64; 3]>,
    u_c: Vec<f64>,
    u_n: Vec<f64>,
    v_eff: Vec<f64>,
    speed_s: Vec<f64>,
    alpha_inc: Vec<f64>,
    delta_ctrl: Vec<f64>,
    reynolds: Vec<f64>,
    gamma_s: Vec<f64>,
    gamma_try: Vec<f64>,
    w_s: Vec<f64>,
    alpha_eff: Vec<f64>,
    /// `V * d(alpha_eff)/dw` at the last evaluated circulation: 1 for [`InducedAngle::Small`].
    turn: Vec<f64>,
    /// Circulation at the end of the last relaxation round.
    settled: Vec<f64>,
    samples: Vec<SectionSample>,
    res: Vec<f64>,
    res_try: Vec<f64>,
    neg_res: Vec<f64>,
    step: Vec<f64>,
    jac: Vec<f64>,
    gamma_p: Vec<f64>,
    v_ind_p: Vec<[f64; 3]>,
    f_strip: Vec<[f64; 3]>,
    world_ground: Option<GroundWorkspace>,
    dyn_downwash: Vec<f64>,
    dyn_midpoint_vel: Vec<[f64; 3]>,
}

const ZERO_SAMPLE: SectionSample = SectionSample {
    cl: 0.0,
    cd: 0.0,
    cm: 0.0,
    dcl_dalpha: 0.0,
    dcl_dre: 0.0,
    dcd_dalpha: 0.0,
    dcd_dre: 0.0,
    dcm_dalpha: 0.0,
    dcm_dre: 0.0,
};

impl LiftingSurfaceWorkspace {
    fn new(n_panels: usize, n_strips: usize) -> Result<Self, LiftingSurfaceError> {
        let lu_strip = LuWorkspace::new(n_strips.max(1))
            .map_err(|_| LiftingSurfaceError::Invalid("failed to size strip LU workspace"))?;
        Ok(Self {
            n_panels,
            n_strips,
            lu_strip,
            strip_regime: vec![StripRegime::Lifting; n_strips],
            v_loc_s: vec![[0.0; 3]; n_strips],
            u_c: vec![0.0; n_strips],
            u_n: vec![0.0; n_strips],
            v_eff: vec![0.0; n_strips],
            speed_s: vec![0.0; n_strips],
            alpha_inc: vec![0.0; n_strips],
            delta_ctrl: vec![0.0; n_strips],
            reynolds: vec![0.0; n_strips],
            gamma_s: vec![0.0; n_strips],
            gamma_try: vec![0.0; n_strips],
            w_s: vec![0.0; n_strips],
            alpha_eff: vec![0.0; n_strips],
            turn: vec![0.0; n_strips],
            settled: vec![0.0; n_strips],
            samples: vec![ZERO_SAMPLE; n_strips],
            res: vec![0.0; n_strips],
            res_try: vec![0.0; n_strips],
            neg_res: vec![0.0; n_strips],
            step: vec![0.0; n_strips],
            jac: vec![0.0; n_strips * n_strips],
            gamma_p: vec![0.0; n_panels],
            v_ind_p: vec![[0.0; 3]; n_panels],
            f_strip: vec![[0.0; 3]; n_strips],
            world_ground: None,
            dyn_downwash: Vec::new(),
            dyn_midpoint_vel: Vec::new(),
        })
    }

    fn ensure_size(&mut self, n_panels: usize, n_strips: usize) -> Result<(), LiftingSurfaceError> {
        if self.n_panels == n_panels && self.n_strips == n_strips {
            return Ok(());
        }
        *self = Self::new(n_panels, n_strips)?;
        Ok(())
    }

    fn ensure_dyn_ground(&mut self, n_panels: usize, n_strips: usize) {
        let ds = n_strips * n_strips;
        if self.dyn_downwash.len() != ds {
            self.dyn_downwash.resize(ds, 0.0);
        }
        let dp = n_panels * n_panels;
        if self.dyn_midpoint_vel.len() != dp {
            self.dyn_midpoint_vel.resize(dp, [0.0; 3]);
        }
    }
}

impl Clone for LiftingSurfaceWorkspace {
    fn clone(&self) -> Self {
        let mut ws =
            Self::new(self.n_panels, self.n_strips).expect("workspace size already admitted");
        if !self.dyn_downwash.is_empty() || !self.dyn_midpoint_vel.is_empty() {
            ws.ensure_dyn_ground(self.n_panels, self.n_strips);
        }
        if let Some(world_ground) = &self.world_ground {
            ws.world_ground = Some(world_ground.clone());
        }
        ws
    }
}

/// Persistent aerodynamic state: shadow rigid-body pose plus converged strip
/// circulation anchor. Transient solver scratch is ignored by equality and
/// excluded from checkpoint encoding and `STATE_CHARTER`.
#[derive(Clone, Debug)]
pub struct LiftingSurfaceState {
    /// Shadow body center-of-mass position in world frame [m].
    pub position_world: [f64; 3],
    /// Shadow body-to-world unit quaternion `[w, x, y, z]` (canonical hemisphere `w >= 0`).
    pub orientation: [f64; 4],
    /// Warm-start strip circulation anchor `Gamma_s` [m^2/s] (`len == n_strips`).
    pub gamma_anchor: Vec<f64>,
    /// Transient per-step workspace (omitted from equality, charter, and checkpoints).
    workspace: LiftingSurfaceWorkspace,
}

impl PartialEq for LiftingSurfaceState {
    fn eq(&self, other: &Self) -> bool {
        self.position_world == other.position_world
            && self.orientation == other.orientation
            && self.gamma_anchor == other.gamma_anchor
    }
}

/// Precomputed immutable geometry for one spanwise strip.
#[derive(Clone, Copy, Debug)]
struct StripGeom {
    chord_m: f64,
    area_m2: f64,
    twist_rad: f64,
    /// Front-panel bound midpoint relative to body CG [m].
    arm_m: [f64; 3],
    /// Unit forward-chord direction in body frame.
    chord_dir: [f64; 3],
    /// Unit positive-incidence normal direction (`-panel.normal`) in body frame.
    up_dir: [f64; 3],
    /// Unit directed bound-span direction `normalize(b - a)` in body frame.
    span_dir: [f64; 3],
}

/// Precomputed immutable geometry for one horseshoe panel.
#[derive(Clone, Copy, Debug)]
struct PanelGeom {
    strip: usize,
    /// Normalized chordwise share of its owning strip's total circulation (`sum == 1`).
    row_ratio: f64,
    /// Bound-vortex segment `b - a` [m].
    seg_m: [f64; 3],
    /// Bound midpoint `0.5 * (a + b) - cg_m` [m].
    arm_m: [f64; 3],
}

static NEXT_COMPONENT_ID: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(1);

/// General multi-surface lifting-surface `Component` v1 + exact `PortTangent` owner.
#[derive(Debug)]
pub struct LiftingSurfaceComponent<S: SectionModel> {
    instance_id: u64,
    ports: Vec<PortSpec>,
    n_controls: usize,
    control_input_offset: usize,
    enable_incident_port: bool,
    enable_incident_power_port: bool,
    low_speed_closure: LowSpeedClosure,
    induced_angle: InducedAngle,
    incident_input_offset: usize,
    input_mask: u64,
    geometry_digest: [u8; 32],
    rho_kg_m3: f64,
    mu_pa_s: f64,
    cg_m: [f64; 3],
    wake_dir_body: [f64; 3],
    ground: Option<GroundPlane>,
    ground_frame: GroundFrame,
    ground_geometry: Option<Arc<GroundGeometry>>,
    newton_tol: f64,
    max_newton_iters: usize,
    negative_power_tolerance_w: f64,
    /// Flat CSR mapping `strip -> (control_idx, gain)`.
    ctrl_offsets: Vec<usize>,
    ctrl_entries: Vec<(usize, f64)>,
    strips: Vec<StripGeom>,
    panels: Vec<PanelGeom>,
    /// Collapsed `n_strips x n_strips` downwash operator `W_{sk}` ([`PreparedLattice::section_wash`]).
    strip_downwash: Vec<f64>,
    /// Full `n_panels x n_panels` bound-midpoint Biot–Savart matrix (including optional static ground image).
    midpoint_vel: Vec<[f64; 3]>,
    /// Optional dynamic world-frame certified ground plane evaluated at live midpoint pose.
    world_ground: Option<WorldGroundPlane>,
    /// Cached panel `(a, b, ctrl)` coordinates for dynamic world-ground image evaluation (empty when unused).
    panel_pts: Vec<([f64; 3], [f64; 3], [f64; 3])>,
    /// Cached panel bound midpoints `0.5 * (a + b)` (empty when unused).
    panel_mids: Vec<[f64; 3]>,
    /// Cached three-quarter-chord points of the strips, where the images' wash is taken (empty when unused).
    strip_aft_points: Vec<[f64; 3]>,
    section: S,
}

impl<S: SectionModel> LiftingSurfaceComponent<S> {
    /// Construct and validate a lifting-surface component over one shared
    /// [`PreparedLattice`] encompassing all of a body's surfaces.
    ///
    /// # Errors
    /// Refuses non-positive/non-finite fluid parameters, empty strip tables,
    /// out-of-range control-surface strip indices, degenerate panel frames,
    /// or ill-conditioned influence matrices.
    pub fn new(
        surfaces: Vec<GenericSurface>,
        panels: Vec<GenericPanel>,
        strip_specs: &[StripSpec],
        section: S,
        config: LiftingSurfaceConfig,
    ) -> Result<Self, LiftingSurfaceError> {
        if !(config.rho_kg_m3.is_finite() && config.rho_kg_m3 > 0.0) {
            return Err(LiftingSurfaceError::Invalid(
                "air density rho_kg_m3 must be positive and finite",
            ));
        }
        if !(config.mu_pa_s.is_finite() && config.mu_pa_s > 0.0) {
            return Err(LiftingSurfaceError::Invalid(
                "dynamic viscosity mu_pa_s must be positive and finite",
            ));
        }
        if !config.cg_m.iter().all(|v| v.is_finite()) {
            return Err(LiftingSurfaceError::Invalid("cg_m must be finite"));
        }
        if !(config.newton_tol.is_finite() && config.newton_tol > 0.0)
            || config.max_newton_iters == 0
            || config.max_newton_iters > 128
        {
            return Err(LiftingSurfaceError::Invalid(
                "invalid newton_tol or max_newton_iters (must be 1..=128)",
            ));
        }
        if !(config.negative_power_tolerance_w.is_finite()
            && config.negative_power_tolerance_w >= 0.0)
        {
            return Err(LiftingSurfaceError::Invalid(
                "negative_power_tolerance_w must be finite and nonnegative",
            ));
        }
        if strip_specs.is_empty() {
            return Err(LiftingSurfaceError::Invalid(
                "LiftingSurfaceComponent requires at least one declared strip",
            ));
        }
        if config.ground.is_some() && config.world_ground.is_some() {
            return Err(LiftingSurfaceError::Invalid(
                "specify at most one of `ground` (body-frame) or `world_ground` (world-frame)",
            ));
        }
        if let Some(wg) = &config.world_ground {
            wg.admit()?;
        }

        if let Some(ground) = config.ground {
            ground.admit()?;
        }
        // World planes cannot be checked against body panels until a shadow
        // pose is supplied. Keep only immutable geometry for cold reconstruction.
        let ground_geometry =
            if config.ground.is_some() && config.ground_frame == GroundFrame::World {
                Some(Arc::new(GroundGeometry {
                    surfaces: surfaces.clone(),
                    panels: panels.clone(),
                    strips: strip_specs.to_vec(),
                    wake_dir_body: config.wake_dir_body,
                }))
            } else {
                None
            };
        let body_ground = if config.ground_frame == GroundFrame::Body {
            config.ground
        } else {
            None
        };
        let mut lattice = PreparedLattice::new(
            surfaces,
            panels,
            strip_specs,
            config.wake_dir_body,
            body_ground,
        )?;
        let row_ratios_slot = lattice.unit_normal_row_ratios()?;
        let n_panels = lattice.panel_count();
        let n_strips = lattice.strip_count();
        let offsets = lattice.strip_offsets();
        let sp = lattice.strip_panels();
        let chords = lattice.strip_chords_m();
        let twists = lattice.strip_twists_rad();
        let lat_panels = lattice.panels();

        let mut strips = Vec::with_capacity(n_strips);
        let mut panel_geoms = vec![
            PanelGeom {
                strip: 0,
                row_ratio: 0.0,
                seg_m: [0.0; 3],
                arm_m: [0.0; 3],
            };
            n_panels
        ];

        for s in 0..n_strips {
            let start = offsets[s];
            let end = offsets[s + 1];
            let front_idx = sp[start];
            let front = &lat_panels[front_idx];
            let seg = sub(front.b, front.a);
            let span_m = norm(seg);
            if !(span_m > 0.0 && span_m.is_finite()) {
                return Err(LiftingSurfaceError::Invalid("degenerate strip bound span"));
            }
            let span_dir = scale(seg, 1.0 / span_m);
            let up_dir = [-front.normal[0], -front.normal[1], -front.normal[2]];
            let chord_raw = cross(front.normal, span_dir);
            let chord_mag = norm(chord_raw);
            if !(chord_mag > 1.0e-12 && chord_mag.is_finite()) {
                return Err(LiftingSurfaceError::Invalid(
                    "panel normal must not be parallel to bound span",
                ));
            }
            let chord_dir = scale(chord_raw, 1.0 / chord_mag);
            let mid_front = [
                0.5 * (front.a[0] + front.b[0]),
                0.5 * (front.a[1] + front.b[1]),
                0.5 * (front.a[2] + front.b[2]),
            ];
            let arm_m = sub(mid_front, config.cg_m);
            let chord_m = chords[s];
            let area_m2 = chord_m * span_m;
            if !(area_m2 > 0.0 && area_m2.is_finite()) {
                return Err(LiftingSurfaceError::Invalid("non-finite strip area"));
            }
            strips.push(StripGeom {
                chord_m,
                area_m2,
                twist_rad: twists[s],
                arm_m,
                chord_dir,
                up_dir,
                span_dir,
            });
            for slot in start..end {
                let p_idx = sp[slot];
                let p = &lat_panels[p_idx];
                let p_mid = [
                    0.5 * (p.a[0] + p.b[0]),
                    0.5 * (p.a[1] + p.b[1]),
                    0.5 * (p.a[2] + p.b[2]),
                ];
                panel_geoms[p_idx] = PanelGeom {
                    strip: s,
                    row_ratio: row_ratios_slot[slot],
                    seg_m: sub(p.b, p.a),
                    arm_m: sub(p_mid, config.cg_m),
                };
            }
        }

        // Collapse the velocity each section meets onto its normal axis `up_dir = -normal`.
        let mut strip_downwash = vec![0.0_f64; n_strips * n_strips];
        for (s, sg) in strips.iter().enumerate() {
            for k in 0..n_strips {
                let start = offsets[k];
                let end = offsets[k + 1];
                let mut acc = 0.0_f64;
                for slot in start..end {
                    let p_idx = sp[slot];
                    let wn = dot(lattice.section_wash(s, p_idx), sg.up_dir);
                    acc += wn * row_ratios_slot[slot];
                }
                strip_downwash[s * n_strips + k] = acc;
            }
        }

        // Build per-strip CSR control map.
        let n_controls = config.controls.len();
        let mut per_strip_ctrl: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_strips];
        for (c_idx, cmap) in config.controls.iter().enumerate() {
            if cmap.name.trim().is_empty() {
                return Err(LiftingSurfaceError::Invalid(
                    "control surface name must be non-empty",
                ));
            }
            for &(s_idx, gain) in &cmap.strip_gains {
                if s_idx >= n_strips || !gain.is_finite() {
                    return Err(LiftingSurfaceError::Invalid(
                        "control surface strip index out of range or gain non-finite",
                    ));
                }
                per_strip_ctrl[s_idx].push((c_idx, gain));
            }
        }
        let mut ctrl_offsets = Vec::with_capacity(n_strips + 1);
        let mut ctrl_entries = Vec::new();
        ctrl_offsets.push(0);
        for entries in per_strip_ctrl {
            ctrl_entries.extend(entries);
            ctrl_offsets.push(ctrl_entries.len());
        }

        // Assemble frozen Component v1 ports.
        let three = NonZeroUsize::new(3).expect("3 > 0");
        let four = NonZeroUsize::new(4).expect("4 > 0");
        let mut ports = vec![
            PortSpec::power(
                sid("body_force")?,
                PortKind::MechanicalForceVelocity,
                PortRole::FlowIn,
                three,
            )?,
            PortSpec::power(
                sid("body_torque")?,
                PortKind::RotationalTorqueAngularVelocity,
                PortRole::FlowIn,
                three,
            )?,
            PortSpec::power(
                sid("wind")?,
                PortKind::MechanicalForceVelocity,
                PortRole::FlowIn,
                three,
            )?,
            PortSpec::heat(sid("heat")?, PortRole::EffortIn)?,
        ];
        // Mechanical ports 0, 1, 2 feed all outputs; heat port 3 affects entropy only.
        let mut input_mask: u64 = 0b0111;
        let control_input_offset = 10;
        let mut next_input_offset = 10;
        if let Some(cw) = NonZeroUsize::new(n_controls) {
            let port_idx = ports.len();
            ports.push(PortSpec::signal_in(sid("control")?, cw));
            input_mask |= 1u64 << port_idx;
            next_input_offset += n_controls;
        }
        let incident_input_offset = next_input_offset;
        let enable_incident_port = config.enable_incident_port || config.enable_incident_power_port;
        if enable_incident_port && !config.enable_incident_power_port {
            let iw = NonZeroUsize::new(3 * n_strips)
                .ok_or(LiftingSurfaceError::Invalid("incident port width overflow"))?;
            let port_idx = ports.len();
            ports.push(PortSpec::signal_in(sid("incident")?, iw));
            input_mask |= 1u64 << port_idx;
        }
        ports.push(PortSpec::signal_out(sid("loads")?, four));
        if config.enable_incident_power_port {
            let iw = NonZeroUsize::new(3 * n_strips)
                .ok_or(LiftingSurfaceError::Invalid("incident port width overflow"))?;
            let port_idx = ports.len();
            ports.push(PortSpec::power(
                sid("incident")?,
                PortKind::MechanicalForceVelocity,
                PortRole::FlowIn,
                iw,
            )?);
            input_mask |= 1u64 << port_idx;
        }

        let (panel_pts, panel_mids, strip_aft_points) = if config.world_ground.is_some() {
            let pts: Vec<([f64; 3], [f64; 3], [f64; 3])> =
                lat_panels.iter().map(|p| (p.a, p.b, p.ctrl)).collect();
            let mids: Vec<[f64; 3]> = lat_panels
                .iter()
                .map(|p| {
                    [
                        0.5 * (p.a[0] + p.b[0]),
                        0.5 * (p.a[1] + p.b[1]),
                        0.5 * (p.a[2] + p.b[2]),
                    ]
                })
                .collect();
            let aft: Vec<[f64; 3]> = (0..n_strips).map(|s| lattice.strip_aft_point(s)).collect();
            (pts, mids, aft)
        } else {
            (Vec::new(), Vec::new(), Vec::new())
        };

        let geometry_digest = lattice.geometry_digest();
        let wake_dir_body = lattice.wake_direction();
        let midpoint_vel = lattice.midpoint_vel().to_vec();

        Ok(Self {
            instance_id: NEXT_COMPONENT_ID.fetch_add(1, core::sync::atomic::Ordering::Relaxed),
            ports,
            n_controls,
            control_input_offset,
            enable_incident_port,
            enable_incident_power_port: config.enable_incident_power_port,
            low_speed_closure: config.low_speed_closure,
            induced_angle: config.induced_angle,
            incident_input_offset,
            input_mask,
            geometry_digest,
            rho_kg_m3: config.rho_kg_m3,
            mu_pa_s: config.mu_pa_s,
            cg_m: config.cg_m,
            wake_dir_body,
            ground: config.ground,
            ground_frame: config.ground_frame,
            ground_geometry,
            newton_tol: config.newton_tol,
            max_newton_iters: config.max_newton_iters,
            negative_power_tolerance_w: config.negative_power_tolerance_w,
            ctrl_offsets,
            ctrl_entries,
            strips,
            panels: panel_geoms,
            strip_downwash,
            midpoint_vel,
            world_ground: config.world_ground,
            panel_pts,
            panel_mids,
            strip_aft_points,
            section,
        })
    }

    /// Number of declared spanwise strips.
    #[must_use]
    pub fn strip_count(&self) -> usize {
        self.strips.len()
    }

    /// Number of horseshoe panels across all surfaces.
    #[must_use]
    pub fn panel_count(&self) -> usize {
        self.panels.len()
    }

    /// Construct a validated initial state with pre-allocated zero-alloc workspace.
    ///
    /// `orientation` is normalized to the canonical hemisphere (`w >= 0`).
    /// Pass `gamma_anchor = None` to initialize the warm-start anchor to zeros.
    pub fn initial_state(
        &self,
        position_world: [f64; 3],
        orientation: [f64; 4],
        gamma_anchor: Option<Vec<f64>>,
    ) -> Result<LiftingSurfaceState, LiftingSurfaceError> {
        if !position_world.iter().all(|v| v.is_finite()) {
            return Err(LiftingSurfaceError::NonFinite);
        }
        let q = quat_normalize_canonical(orientation)?;
        self.admit_ground_pose(position_world, q)?;
        let anchor = match gamma_anchor {
            Some(v) => {
                if v.len() != self.strips.len() {
                    return Err(LiftingSurfaceError::Invalid(
                        "gamma_anchor length does not match strip count",
                    ));
                }
                if !v.iter().all(|g| g.is_finite()) {
                    return Err(LiftingSurfaceError::NonFinite);
                }
                v
            }
            None => vec![0.0_f64; self.strips.len()],
        };
        let mut workspace = LiftingSurfaceWorkspace::new(self.panels.len(), self.strips.len())?;
        if self.world_ground.is_some() {
            workspace.ensure_dyn_ground(self.panels.len(), self.strips.len());
        }
        if let Some(geometry) = &self.ground_geometry {
            workspace.world_ground = Some(GroundWorkspace::new(Arc::clone(geometry))?);
        }
        Ok(LiftingSurfaceState {
            position_world,
            orientation: q,
            gamma_anchor: anchor,
            workspace,
        })
    }

    fn verify_state(&self, state: &LiftingSurfaceState) -> Result<(), LiftingSurfaceError> {
        if !state.position_world.iter().all(|v| v.is_finite())
            || !state.orientation.iter().all(|v| v.is_finite())
        {
            return Err(LiftingSurfaceError::NonFinite);
        }
        let n2 = quat_norm2(state.orientation);
        if !(n2.is_finite() && (n2 - 1.0).abs() <= 1.0e-6) {
            return Err(LiftingSurfaceError::Invalid(
                "shadow orientation quaternion must be unit length",
            ));
        }
        if state.gamma_anchor.len() != self.strips.len() {
            return Err(LiftingSurfaceError::Invalid(
                "gamma_anchor length does not match strip count",
            ));
        }
        if !state.gamma_anchor.iter().all(|g| g.is_finite()) {
            return Err(LiftingSurfaceError::NonFinite);
        }
        Ok(())
    }

    fn expected_input_len(&self) -> usize {
        10 + self.n_controls
            + if self.enable_incident_port {
                3 * self.strips.len()
            } else {
                0
            }
    }

    fn strip_incident(&self, inputs: &[f64], strip: usize) -> [f64; 3] {
        if self.enable_incident_port {
            let base = self.incident_input_offset + 3 * strip;
            [inputs[base], inputs[base + 1], inputs[base + 2]]
        } else {
            [0.0; 3]
        }
    }

    fn expected_output_len(&self) -> usize {
        14 + if self.enable_incident_power_port {
            3 * self.strips.len()
        } else {
            0
        }
    }

    fn ground_at_pose(&self, position: [f64; 3], orientation: [f64; 4]) -> Option<GroundPlane> {
        let ground = self.ground?;
        if self.ground_frame != GroundFrame::World {
            return None;
        }
        // `verify_state` and `decode_state` admit quaternions within `|q|^2 - 1 <= 1e-6`,
        // while `GroundPlane::admit` requires `|n|^2 - 1 <= 1e-9`. Normalize drifted poses
        // onto SO(3) while leaving exact unit quaternions bit-identical.
        let q_unit = normalize_unit_quat_if_drifted(orientation);
        let n_raw = quat_rotate_w2b(q_unit, ground.normal);
        let n2 = dot(n_raw, n_raw);
        let normal = if n2 > 0.0 && n2.is_finite() && (n2 - 1.0).abs() > 1.0e-12 {
            scale(n_raw, 1.0 / det::sqrt(n2))
        } else {
            n_raw
        };
        Some(GroundPlane {
            normal,
            // position is the world CG, whereas panel coordinates are relative
            // to the geometry origin: x_world = position + R * (x_body - cg).
            offset_m: ground.offset_m - dot(ground.normal, position) + dot(normal, self.cg_m),
            ..ground
        })
    }

    fn admit_ground_pose(
        &self,
        position: [f64; 3],
        orientation: [f64; 4],
    ) -> Result<(), LiftingSurfaceError> {
        if let (Some(geometry), Some(ground)) = (
            &self.ground_geometry,
            self.ground_at_pose(position, orientation),
        ) {
            crate::prepared::admit_ground_generic(&ground, &geometry.panels)?;
        }
        Ok(())
    }

    fn prepare_ground(
        &self,
        old: &LiftingSurfaceState,
        workspace: &mut Option<GroundWorkspace>,
        cx: &Cx<'_>,
    ) -> Result<(), LiftingSurfaceError> {
        if let (Some(geometry), Some(ground)) = (
            &self.ground_geometry,
            self.ground_at_pose(old.position_world, old.orientation),
        ) {
            if workspace
                .as_ref()
                .is_none_or(|ws| !ws.matches(self.geometry_digest))
            {
                *workspace = Some(GroundWorkspace::new(Arc::clone(geometry))?);
            }
            workspace
                .as_mut()
                .expect("ground workspace initialized above")
                .refresh(self.wake_dir_body, ground, &self.strips, cx)?;
        }
        Ok(())
    }

    /// Evaluate the primal operating point into `ws` with zero heap allocations.
    #[allow(clippy::too_many_lines)]
    fn evaluate_into(
        &self,
        old: &LiftingSurfaceState,
        dt_s: f64,
        inputs: &[f64],
        ws: &mut LiftingSurfaceWorkspace,
        cx: &Cx<'_>,
    ) -> Result<PrimalSummary, LiftingSurfaceError> {
        cx.checkpoint()
            .map_err(|_| LiftingSurfaceError::Cancelled)?;
        self.verify_state(old)?;
        if !(dt_s.is_finite() && dt_s >= 0.0) {
            return Err(LiftingSurfaceError::Invalid(
                "dt_s must be finite and nonnegative",
            ));
        }
        if inputs.len() != self.expected_input_len() {
            return Err(LiftingSurfaceError::Invalid("unexpected input length"));
        }
        if !inputs.iter().all(|v| v.is_finite()) {
            return Err(LiftingSurfaceError::NonFinite);
        }
        let t_amb = inputs[9];
        if !(t_amb.is_finite() && t_amb > 0.0) {
            return Err(LiftingSurfaceError::TemperatureOutOfDomain(t_amb));
        }
        ws.ensure_size(self.panels.len(), self.strips.len())?;
        self.prepare_ground(old, &mut ws.world_ground, cx)?;

        let v_mid_w = [-inputs[0], -inputs[1], -inputs[2]];
        let omega_b = [-inputs[3], -inputs[4], -inputs[5]];
        let v_wind_w = [inputs[6], inputs[7], inputs[8]];
        let v_rel_w = sub(v_mid_w, v_wind_w);

        // Smooth midpoint half-step Cayley attitude: q_mid = q_old * normalize(1, 0.25*dt*omega).
        let q_mid = quat_right_cayley_unflipped(old.orientation, scale(omega_b, 0.5 * dt_s))?;
        let v_rel_b = quat_rotate_w2b(q_mid, v_rel_w);
        let v_rel_mag = norm(v_rel_b);
        if !v_rel_mag.is_finite() {
            return Err(LiftingSurfaceError::NonFinite);
        }
        if v_rel_mag == 0.0 && self.low_speed_closure == LowSpeedClosure::Refuse {
            return Err(LiftingSurfaceError::Invalid(
                "relative airspeed must be strictly positive",
            ));
        }

        let n_s = self.strips.len();
        let n_p = self.panels.len();
        if let Some(wg) = self.world_ground {
            let pos_mid_w = add(old.position_world, scale(v_mid_w, 0.5 * dt_s));
            let ground = wg.body_plane(pos_mid_w, q_mid, self.cg_m, &self.panel_pts)?;
            ws.ensure_dyn_ground(n_p, n_s);
            self.fill_world_ground_operators(
                &ground,
                &mut ws.dyn_downwash,
                &mut ws.dyn_midpoint_vel,
            );
        }
        let wg_ws = ws
            .world_ground
            .as_ref()
            .filter(|_| self.ground_geometry.is_some());
        let active_downwash: &[f64] = if self.world_ground.is_some() {
            &ws.dyn_downwash
        } else {
            wg_ws.map_or(self.strip_downwash.as_slice(), |g| g.downwash.as_slice())
        };
        let active_midpoint: &[[f64; 3]] = if self.world_ground.is_some() {
            &ws.dyn_midpoint_vel
        } else {
            wg_ws.map_or(self.midpoint_vel.as_slice(), GroundWorkspace::midpoint_vel)
        };
        let inv_mu = 1.0 / self.mu_pa_s;
        let mut has_lifting_strip = false;
        for s in 0..n_s {
            let sg = &self.strips[s];
            let inc = self.strip_incident(inputs, s);
            let v_loc = add(add(v_rel_b, cross(omega_b, sg.arm_m)), inc);
            let u_c = dot(v_loc, sg.chord_dir);
            let u_n = dot(v_loc, sg.up_dir);
            match self.low_speed_closure {
                LowSpeedClosure::Refuse => {
                    if !(u_c > 0.0 && u_c.is_finite() && u_n.is_finite()) {
                        return Err(LiftingSurfaceError::ReversedChordwiseFlow {
                            strip: s,
                            chordwise_mps: u_c,
                        });
                    }
                }
                LowSpeedClosure::SeparatedFlatPlate => {
                    if !v_loc.iter().all(|v| v.is_finite()) || !u_c.is_finite() || !u_n.is_finite()
                    {
                        return Err(LiftingSurfaceError::NonFinite);
                    }
                }
            }
            let v_eff = det::sqrt(u_c * u_c + u_n * u_n);
            let speed = norm(v_loc);
            let mut dc = 0.0_f64;
            for &(c_idx, gain) in &self.ctrl_entries[self.ctrl_offsets[s]..self.ctrl_offsets[s + 1]]
            {
                dc += gain * inputs[self.control_input_offset + c_idx];
            }
            let re = self.rho_kg_m3 * v_eff * sg.chord_m * inv_mu;
            if !v_eff.is_finite() || !speed.is_finite() || !dc.is_finite() || !re.is_finite() {
                return Err(LiftingSurfaceError::NonFinite);
            }
            let regime = match self.low_speed_closure {
                LowSpeedClosure::Refuse => StripRegime::Lifting,
                LowSpeedClosure::SeparatedFlatPlate => {
                    if speed == 0.0 {
                        StripRegime::Quiescent
                    } else if u_c <= 0.0
                        || self
                            .section
                            .re_min(s)
                            .is_some_and(|rmin| self.rho_kg_m3 * u_c * sg.chord_m * inv_mu < rmin)
                    {
                        StripRegime::SeparatedFlatPlate
                    } else {
                        StripRegime::Lifting
                    }
                }
            };
            ws.strip_regime[s] = regime;
            ws.v_loc_s[s] = v_loc;
            ws.u_c[s] = u_c;
            ws.u_n[s] = u_n;
            ws.v_eff[s] = v_eff;
            ws.speed_s[s] = speed;
            ws.delta_ctrl[s] = dc;
            ws.reynolds[s] = re;
            if regime == StripRegime::Lifting {
                ws.alpha_inc[s] = det::atan2(u_n, u_c);
                ws.gamma_s[s] = old.gamma_anchor[s];
                has_lifting_strip = true;
            } else {
                ws.alpha_inc[s] = 0.0;
                ws.gamma_s[s] = 0.0;
            }
        }

        let mut f_body = [0.0_f64; 3];
        let mut tau_body = [0.0_f64; 3];
        ws.f_strip.fill([0.0; 3]);

        if has_lifting_strip {
            // Exact damped Newton solve on R_s(Gamma) = Gamma_s + 0.5 * v_eff_s * c_s * cl(alpha_eff_s, Re_s) = 0
            // for lifting strips, coupled with R_s(Gamma) = Gamma_s = 0 for non-lifting strips.
            let flow = StripFlow {
                downwash: active_downwash,
                regime: &ws.strip_regime,
                u_c: &ws.u_c,
                u_n: &ws.u_n,
                v_eff: &ws.v_eff,
                alpha_inc: &ws.alpha_inc,
                delta_ctrl: &ws.delta_ctrl,
                reynolds: &ws.reynolds,
            };
            let mut res_norm2 = self.eval_residual_and_samples(
                &flow,
                &ws.gamma_s,
                &mut ws.w_s,
                &mut ws.alpha_eff,
                &mut ws.turn,
                &mut ws.samples,
                &mut ws.res,
            )?;

            let mut converged = self.residual_converged(&ws.gamma_s, &ws.res);
            ws.settled.copy_from_slice(&ws.gamma_s);
            let mut rounds = 0_usize;
            while !converged {
                let mut stuck = "exceeded max_newton_iters without reaching newton_tol";
                for _iter in 0..self.max_newton_iters {
                    cx.checkpoint()
                        .map_err(|_| LiftingSurfaceError::Cancelled)?;
                    self.circulation_jacobian(active_downwash, &ws.samples, &ws.turn, &mut ws.jac);
                    for (neg, &r) in ws.neg_res.iter_mut().zip(&ws.res) {
                        *neg = -r;
                    }
                    if ws.lu_strip.factor(&ws.jac).is_err() {
                        stuck = "singular strip Jacobian";
                        break;
                    }
                    ws.lu_strip
                        .solve_factored_into(&ws.neg_res, &mut ws.step)
                        .map_err(|_| {
                            LiftingSurfaceError::NewtonFailed("strip LU back-substitution failed")
                        })?;

                    // Backtracking line search enforcing Euclidean residual norm decrease.
                    let mut alpha_ls = 1.0_f64;
                    let mut accepted = false;
                    for _ls in 0..16 {
                        for s in 0..n_s {
                            ws.gamma_try[s] = ws.gamma_s[s] + alpha_ls * ws.step[s];
                        }
                        if !self.trial_in_domain(&flow, &ws.gamma_try) {
                            alpha_ls *= 0.5;
                            continue;
                        }
                        if let Ok(try_norm2) = self.eval_residual_and_samples(
                            &flow,
                            &ws.gamma_try,
                            &mut ws.w_s,
                            &mut ws.alpha_eff,
                            &mut ws.turn,
                            &mut ws.samples,
                            &mut ws.res_try,
                        ) && (try_norm2 <= (1.0 - 1.0e-4 * alpha_ls) * res_norm2
                            || self.residual_converged(&ws.gamma_try, &ws.res_try))
                        {
                            ws.gamma_s.copy_from_slice(&ws.gamma_try);
                            ws.res.copy_from_slice(&ws.res_try);
                            res_norm2 = try_norm2;
                            accepted = true;
                            break;
                        }
                        alpha_ls *= 0.5;
                    }
                    if !accepted {
                        stuck = "line search failed to decrease residual";
                        break;
                    }
                    converged = self.residual_converged(&ws.gamma_s, &ws.res);
                    if converged {
                        break;
                    }
                }
                if converged {
                    break;
                }
                if rounds == SETTLING_ROUNDS {
                    return Err(LiftingSurfaceError::NewtonFailed(stuck));
                }
                rounds += 1;

                // Past stall a strip loses lift as its angle grows. The solution followed so far can then
                // cease to exist, and an iteration that only accepts a falling residual stops at a point
                // that solves nothing. So let the circulation settle as shed vorticity would let it,
                // dGamma/dtau = -R(Gamma), from the last accepted state, and try Newton again from there
                // (pseudo-transient continuation: Kelley and Keyes, SIAM J. Numer. Anal. 35, 1998). The
                // tolerance is the same. Implicit steps of the inverse row-sum norm of dR/dGamma - 1
                // follow the relaxation and cannot jump to a solution that it would leave.
                ws.gamma_s.copy_from_slice(&ws.settled);
                res_norm2 = self.eval_residual_and_samples(
                    &flow,
                    &ws.gamma_s,
                    &mut ws.w_s,
                    &mut ws.alpha_eff,
                    &mut ws.turn,
                    &mut ws.samples,
                    &mut ws.res,
                )?;
                for _step in 0..SETTLING_STEPS {
                    cx.checkpoint()
                        .map_err(|_| LiftingSurfaceError::Cancelled)?;
                    self.circulation_jacobian(active_downwash, &ws.samples, &ws.turn, &mut ws.jac);
                    let mut rate = 0.0_f64;
                    for s in 0..n_s {
                        ws.jac[s * n_s + s] -= 1.0;
                        let row = &ws.jac[s * n_s..(s + 1) * n_s];
                        rate = rate.max(row.iter().map(|v| v.abs()).sum());
                        ws.neg_res[s] = -ws.res[s];
                    }
                    for s in 0..n_s {
                        ws.jac[s * n_s + s] += 1.0 + rate;
                    }
                    if ws.lu_strip.factor(&ws.jac).is_err()
                        || ws
                            .lu_strip
                            .solve_factored_into(&ws.neg_res, &mut ws.step)
                            .is_err()
                    {
                        return Err(LiftingSurfaceError::NewtonFailed(stuck));
                    }
                    for s in 0..n_s {
                        ws.gamma_try[s] = ws.gamma_s[s] + ws.step[s];
                    }
                    if !self.trial_in_domain(&flow, &ws.gamma_try) {
                        return Err(LiftingSurfaceError::NewtonFailed(stuck));
                    }
                    ws.gamma_s.copy_from_slice(&ws.gamma_try);
                    res_norm2 = self.eval_residual_and_samples(
                        &flow,
                        &ws.gamma_s,
                        &mut ws.w_s,
                        &mut ws.alpha_eff,
                        &mut ws.turn,
                        &mut ws.samples,
                        &mut ws.res,
                    )?;
                }
                ws.settled.copy_from_slice(&ws.gamma_s);
                converged = self.residual_converged(&ws.gamma_s, &ws.res);
            }

            // Refresh w_s, alpha_eff, samples at the accepted root.
            let _ = self.eval_residual_and_samples(
                &flow,
                &ws.gamma_s,
                &mut ws.w_s,
                &mut ws.alpha_eff,
                &mut ws.turn,
                &mut ws.samples,
                &mut ws.res,
            )?;

            // Scatter strip circulation to panels and evaluate full Kutta–Joukowski forces.
            for (i, pg) in self.panels.iter().enumerate() {
                let row_ratio = wg_ws.map_or(pg.row_ratio, |g| g.panel_ratios[i]);
                ws.gamma_p[i] = ws.gamma_s[pg.strip] * row_ratio;
            }
            for (i, pg) in self.panels.iter().enumerate() {
                let mid_row = &active_midpoint[i * n_p..(i + 1) * n_p];
                let mut v_ind = [0.0_f64; 3];
                for (j, coeff) in mid_row.iter().enumerate() {
                    let gj = ws.gamma_p[j];
                    v_ind[0] += gj * coeff[0];
                    v_ind[1] += gj * coeff[1];
                    v_ind[2] += gj * coeff[2];
                }
                ws.v_ind_p[i] = v_ind;
                let inc = self.strip_incident(inputs, pg.strip);
                let v_p = add(add(v_rel_b, cross(omega_b, pg.arm_m)), inc);
                let v_tot = add(v_p, v_ind);
                let fk = scale(cross(v_tot, pg.seg_m), self.rho_kg_m3 * ws.gamma_p[i]);
                f_body = add(f_body, fk);
                tau_body = add(tau_body, cross(pg.arm_m, fk));
                ws.f_strip[pg.strip] = add(ws.f_strip[pg.strip], fk);
            }
        } else {
            ws.w_s.fill(0.0);
            ws.alpha_eff.fill(0.0);
            ws.samples.fill(ZERO_SAMPLE);
            ws.res.fill(0.0);
            ws.gamma_p.fill(0.0);
            ws.v_ind_p.fill([0.0; 3]);
        }

        // Strip profile drag + quarter-chord pitching moment (or separated flat-plate drag).
        for s in 0..n_s {
            let sg = &self.strips[s];
            match ws.strip_regime[s] {
                StripRegime::Quiescent => {}
                StripRegime::SeparatedFlatPlate => {
                    let f_sep = separated_flat_plate_force(
                        self.rho_kg_m3,
                        self.mu_pa_s,
                        sg,
                        ws.v_loc_s[s],
                        ws.u_n[s],
                        ws.v_eff[s],
                    );
                    f_body = add(f_body, f_sep);
                    tau_body = add(tau_body, cross(sg.arm_m, f_sep));
                    ws.f_strip[s] = add(ws.f_strip[s], f_sep);
                }
                StripRegime::Lifting => {
                    let samp = ws.samples[s];
                    let drag_coeff = -0.5 * self.rho_kg_m3 * sg.area_m2 * samp.cd * ws.speed_s[s];
                    let f_prof = scale(ws.v_loc_s[s], drag_coeff);
                    f_body = add(f_body, f_prof);
                    tau_body = add(tau_body, cross(sg.arm_m, f_prof));
                    ws.f_strip[s] = add(ws.f_strip[s], f_prof);
                    if samp.cm != 0.0 {
                        let m_mag = 0.5
                            * self.rho_kg_m3
                            * ws.v_eff[s]
                            * ws.v_eff[s]
                            * sg.area_m2
                            * sg.chord_m
                            * samp.cm;
                        tau_body = add(tau_body, scale(sg.span_dir, m_mag));
                        let f_spin = self.spin_force(
                            sg,
                            ws.u_c[s],
                            ws.u_n[s],
                            samp.cm * dot(omega_b, sg.span_dir),
                        );
                        f_body = add(f_body, f_spin);
                        tau_body = add(tau_body, cross(sg.arm_m, f_spin));
                        ws.f_strip[s] = add(ws.f_strip[s], f_spin);
                    }
                }
            }
        }

        let f_world = quat_rotate_b2w(q_mid, f_body);
        if !f_body.iter().all(|v| v.is_finite())
            || !tau_body.iter().all(|v| v.is_finite())
            || !f_world.iter().all(|v| v.is_finite())
        {
            return Err(LiftingSurfaceError::NonFinite);
        }

        let mut p_mech_in_w = -dot(f_body, v_rel_b) - dot(tau_body, omega_b);
        if self.enable_incident_power_port {
            for (s, &force) in ws.f_strip.iter().enumerate() {
                if !force.iter().all(|v| v.is_finite()) {
                    return Err(LiftingSurfaceError::NonFinite);
                }
                p_mech_in_w -= dot(force, self.strip_incident(inputs, s));
            }
        }
        if !p_mech_in_w.is_finite() {
            return Err(LiftingSurfaceError::NonFinite);
        }
        if p_mech_in_w < -self.negative_power_tolerance_w {
            return Err(LiftingSurfaceError::NegativeDissipation {
                power_in_w: p_mech_in_w,
                tolerance_w: self.negative_power_tolerance_w,
            });
        }

        // Wind-axis loads: [L, D, alpha_rad, beta_rad]. When global relative airspeed is
        // zero (admitted under `LowSpeedClosure::SeparatedFlatPlate`), project onto the
        // declared unit body-frame wake axis with zero aerodynamic angles.
        let (stream, alpha_rad, beta_rad) = if v_rel_mag > 0.0 {
            let s = scale(v_rel_b, 1.0 / v_rel_mag);
            let a = det::atan2(v_rel_b[2], v_rel_b[0]);
            let v_xz = det::sqrt(v_rel_b[0] * v_rel_b[0] + v_rel_b[2] * v_rel_b[2]);
            let b = det::atan2(v_rel_b[1], v_xz);
            (s, a, b)
        } else {
            (self.wake_dir_body, 0.0, 0.0)
        };
        let drag_n = -dot(f_body, stream);
        let up_raw = [
            stream[2] * stream[0],
            stream[2] * stream[1],
            stream[2] * stream[2] - 1.0,
        ];
        let up_mag = norm(up_raw);
        let lift_n = if up_mag > 1.0e-12 {
            dot(f_body, scale(up_raw, 1.0 / up_mag))
        } else {
            -f_body[2]
        };
        if !drag_n.is_finite()
            || !lift_n.is_finite()
            || !alpha_rad.is_finite()
            || !beta_rad.is_finite()
        {
            return Err(LiftingSurfaceError::NonFinite);
        }

        Ok(PrimalSummary {
            v_mid_w,
            omega_b,
            v_rel_w,
            q_mid,
            v_rel_b,
            v_rel_mag,
            f_body,
            tau_body,
            f_world,
            p_mech_in_w,
            t_amb,
            loads: [lift_n, drag_n, alpha_rad, beta_rad],
        })
    }

    /// Populate `dyn_downwash` and `dyn_midpoint_vel` with precomputed free-air
    /// matrices plus exact mirror-image horseshoe velocities across `ground`.
    fn fill_world_ground_operators(
        &self,
        ground: &GroundPlane,
        dyn_downwash: &mut [f64],
        dyn_midpoint: &mut [[f64; 3]],
    ) {
        let n_s = self.strips.len();
        let n_p = self.panels.len();
        dyn_downwash.copy_from_slice(&self.strip_downwash);
        for s in 0..n_s {
            let mid_s = self.strip_aft_points[s];
            let up = self.strips[s].up_dir;
            let row = &mut dyn_downwash[s * n_s..(s + 1) * n_s];
            for (j, pg) in self.panels.iter().enumerate() {
                let (a, b, _) = self.panel_pts[j];
                let img = ground.image_horseshoe_velocity(mid_s, a, b, self.wake_dir_body);
                row[pg.strip] += dot(img, up) * pg.row_ratio;
            }
        }
        for i in 0..n_p {
            let mid_i = self.panel_mids[i];
            let base_row = &self.midpoint_vel[i * n_p..(i + 1) * n_p];
            let out_row = &mut dyn_midpoint[i * n_p..(i + 1) * n_p];
            for j in 0..n_p {
                let (a, b, _) = self.panel_pts[j];
                let img = ground.image_horseshoe_velocity(mid_i, a, b, self.wake_dir_body);
                out_row[j] = add(base_row[j], img);
            }
        }
    }

    /// The angle at which strip `s` meets the flow under downwash `w`, and `V * d(angle)/dw`.
    fn effective_angle(&self, flow: &StripFlow<'_>, s: usize, w: f64) -> (f64, f64) {
        let twist = self.strips[s].twist_rad;
        match self.induced_angle {
            InducedAngle::Small => (
                flow.alpha_inc[s] + twist + flow.delta_ctrl[s] + w / flow.v_eff[s],
                1.0,
            ),
            InducedAngle::Exact => {
                let (u_c, u_n) = (flow.u_c[s], flow.u_n[s] + w);
                (
                    det::atan2(u_n, u_c) + twist + flow.delta_ctrl[s],
                    flow.v_eff[s] * u_c / (u_c * u_c + u_n * u_n),
                )
            }
        }
    }

    /// `dR_s/dGamma_k`, row by row.
    fn circulation_jacobian(
        &self,
        downwash: &[f64],
        samples: &[SectionSample],
        turn: &[f64],
        jac: &mut [f64],
    ) {
        let n_s = self.strips.len();
        for s in 0..n_s {
            let c_half_dcl = 0.5 * self.strips[s].chord_m * samples[s].dcl_dalpha * turn[s];
            let w_row = &downwash[s * n_s..(s + 1) * n_s];
            for (k, j) in jac[s * n_s..(s + 1) * n_s].iter_mut().enumerate() {
                *j = (if s == k { 1.0 } else { 0.0 }) + c_half_dcl * w_row[k];
            }
        }
    }

    /// The force that goes with a section's pitching moment `M` when the section turns at `spin` about its
    /// span. The moment is the first moment of the bound vorticity along the chord; the rotation carries each
    /// part of that vorticity at its own velocity, and the Kutta-Joukowski force on it sums to a force along
    /// the strip's motion with `F . v = -M * spin`. Without it a cambered section that pitches nose down
    /// gains energy from still air. `cm_spin` is `cm * spin`.
    fn spin_force(&self, sg: &StripGeom, u_c: f64, u_n: f64, cm_spin: f64) -> [f64; 3] {
        let k = -0.5 * self.rho_kg_m3 * sg.area_m2 * sg.chord_m * cm_spin;
        add(scale(sg.chord_dir, k * u_c), scale(sg.up_dir, k * u_n))
    }

    fn eval_residual_and_samples(
        &self,
        flow: &StripFlow<'_>,
        gamma_s: &[f64],
        w_s: &mut [f64],
        alpha_eff: &mut [f64],
        turn: &mut [f64],
        samples: &mut [SectionSample],
        res: &mut [f64],
    ) -> Result<f64, LiftingSurfaceError> {
        let n_s = self.strips.len();
        let mut norm2 = 0.0_f64;
        for s in 0..n_s {
            if flow.regime[s] != StripRegime::Lifting {
                w_s[s] = 0.0;
                alpha_eff[s] = 0.0;
                turn[s] = 0.0;
                samples[s] = ZERO_SAMPLE;
                let r = gamma_s[s];
                if !r.is_finite() {
                    return Err(LiftingSurfaceError::NonFinite);
                }
                res[s] = r;
                norm2 += r * r;
                continue;
            }
            let row = &flow.downwash[s * n_s..(s + 1) * n_s];
            let mut w = 0.0_f64;
            for k in 0..n_s {
                w += row[k] * gamma_s[k];
            }
            let (ae, turn_s) = self.effective_angle(flow, s, w);
            let samp = self.section.eval(s, ae, flow.reynolds[s])?;
            if !samp.is_valid() {
                return Err(LiftingSurfaceError::NonFinite);
            }
            let r = gamma_s[s] + 0.5 * flow.v_eff[s] * self.strips[s].chord_m * samp.cl;
            if !r.is_finite() {
                return Err(LiftingSurfaceError::NonFinite);
            }
            w_s[s] = w;
            alpha_eff[s] = ae;
            turn[s] = turn_s;
            samples[s] = samp;
            res[s] = r;
            norm2 += r * r;
        }
        if !norm2.is_finite() {
            return Err(LiftingSurfaceError::NonFinite);
        }
        Ok(norm2)
    }

    fn trial_in_domain(&self, flow: &StripFlow<'_>, gamma_s: &[f64]) -> bool {
        let n_s = self.strips.len();
        for s in 0..n_s {
            if !gamma_s[s].is_finite() {
                return false;
            }
            if flow.regime[s] != StripRegime::Lifting {
                continue;
            }
            let row = &flow.downwash[s * n_s..(s + 1) * n_s];
            let mut w = 0.0_f64;
            for k in 0..n_s {
                w += row[k] * gamma_s[k];
            }
            let (ae, _) = self.effective_angle(flow, s, w);
            if !self.section.in_domain(s, ae, flow.reynolds[s]) {
                return false;
            }
        }
        true
    }

    fn residual_converged(&self, gamma_s: &[f64], res: &[f64]) -> bool {
        res.iter()
            .zip(gamma_s)
            .all(|(&r, &g)| r.abs() <= self.newton_tol * (1.0 + g.abs()))
    }
}

/// What the circulation solve holds fixed: the wake's downwash operator, and at each strip its regime and
/// the flow it meets without downwash.
struct StripFlow<'a> {
    downwash: &'a [f64],
    regime: &'a [StripRegime],
    u_c: &'a [f64],
    u_n: &'a [f64],
    v_eff: &'a [f64],
    alpha_inc: &'a [f64],
    delta_ctrl: &'a [f64],
    reynolds: &'a [f64],
}

#[derive(Clone, Copy)]
struct PrimalSummary {
    v_mid_w: [f64; 3],
    omega_b: [f64; 3],
    v_rel_w: [f64; 3],
    q_mid: [f64; 4],
    v_rel_b: [f64; 3],
    v_rel_mag: f64,
    f_body: [f64; 3],
    tau_body: [f64; 3],
    f_world: [f64; 3],
    p_mech_in_w: f64,
    t_amb: f64,
    loads: [f64; 4],
}

impl<S: SectionModel> Component for LiftingSurfaceComponent<S> {
    type State = LiftingSurfaceState;
    type Error = LiftingSurfaceError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs_wing::component::LiftingSurfaceComponent",
        state_family: "lifting-surface-shadow-pose-and-circulation-v1",
        schema_grammar: "position_world: [f64; 3] [m], orientation: [f64; 4] unit quaternion [w,x,y,z] (w>=0), gamma_anchor: [f64; n_strips] [m^2/s]; transient solver workspace excluded",
        codec_grammar: "9 + n_strips u64 words: [tag, n_strips, px, py, pz, qw, qx, qy, qz, gamma_0..gamma_{n-1}]",
        codec_version: 1,
    });

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.push(WING_STATE_TAG);
        for chunk in self.geometry_digest.chunks_exact(8) {
            words.push(u64::from_le_bytes(chunk.try_into().expect("8 bytes")));
        }
        words.push(canon_zero(self.rho_kg_m3).to_bits());
        words.push(canon_zero(self.mu_pa_s).to_bits());
        for c in self.cg_m {
            words.push(canon_zero(c).to_bits());
        }
        for w in self.wake_dir_body {
            words.push(canon_zero(w).to_bits());
        }
        // The geometry digest intentionally excludes the operating plane. Its
        // image system changes the loads even with identical panels and state.
        words.push(u64::from(self.ground.is_some()));
        if let Some(ground) = self.ground {
            words.push(match self.ground_frame {
                GroundFrame::Body => 0,
                GroundFrame::World => 1,
            });
            for value in ground.normal.into_iter().chain([
                ground.offset_m,
                ground.certificate_slope,
                ground.certificate_rms_m,
            ]) {
                words.push(canon_zero(value).to_bits());
            }
        }
        words.push(canon_zero(self.newton_tol).to_bits());
        words.push(self.max_newton_iters as u64);
        words.push(canon_zero(self.negative_power_tolerance_w).to_bits());
        words.push(self.n_controls as u64);
        // Preserve identities for disabled/prescribed modes; the reciprocal
        // mode changes both the port contract and mechanical power balance.
        words.push(if self.enable_incident_power_port {
            2
        } else {
            u64::from(self.enable_incident_port)
        });
        // Equal flattened entries can act on different strips. Bind the CSR
        // partition as well as each control channel and gain.
        words.push(self.ctrl_offsets.len() as u64);
        words.extend(self.ctrl_offsets.iter().map(|&offset| offset as u64));
        words.push(self.ctrl_entries.len() as u64);
        for &(c_idx, gain) in &self.ctrl_entries {
            words.push(c_idx as u64);
            words.push(canon_zero(gain).to_bits());
        }
        words.push(u64::from(self.world_ground.is_some()));
        if let Some(wg) = self.world_ground {
            words.push(0x5747_4E44_0001_u64); // "WGND\0\1"
            for c in wg.normal_world {
                words.push(canon_zero(c).to_bits());
            }
            words.push(canon_zero(wg.offset_world_m).to_bits());
            words.push(canon_zero(wg.certificate_slope).to_bits());
            words.push(canon_zero(wg.certificate_rms_m).to_bits());
            words.push(canon_zero(wg.clearance_floor_m).to_bits());
            words.push(canon_zero(wg.clearance_band_m).to_bits());
        }
        if self.low_speed_closure == LowSpeedClosure::SeparatedFlatPlate {
            words.push(LOW_SPEED_SEPARATED_TAG);
        }
        if self.induced_angle == InducedAngle::Exact {
            words.push(EXACT_INDUCED_ANGLE_TAG);
        }
        self.section.append_identity_words(words);
    }

    fn encode_state(&self, state: &Self::State, words: &mut Vec<u64>) -> bool {
        if self.verify_state(state).is_err() {
            return false;
        }
        words.push(WING_STATE_TAG);
        words.push(state.gamma_anchor.len() as u64);
        for p in state.position_world {
            words.push(canon_zero(p).to_bits());
        }
        for q in state.orientation {
            words.push(canon_zero(q).to_bits());
        }
        for &g in &state.gamma_anchor {
            words.push(canon_zero(g).to_bits());
        }
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<Self::State> {
        if words.len() < 9 || words[0] != WING_STATE_TAG {
            return None;
        }
        let n_s = usize::try_from(words[1]).ok()?;
        if n_s != self.strips.len() || words.len() != 9 + n_s {
            return None;
        }
        let pos = [
            f64::from_bits(words[2]),
            f64::from_bits(words[3]),
            f64::from_bits(words[4]),
        ];
        let ori = [
            f64::from_bits(words[5]),
            f64::from_bits(words[6]),
            f64::from_bits(words[7]),
            f64::from_bits(words[8]),
        ];
        if !pos.iter().all(|v| v.is_finite()) || !ori.iter().all(|v| v.is_finite()) {
            return None;
        }
        let n2 = quat_norm2(ori);
        if !(n2.is_finite() && (n2 - 1.0).abs() <= 1.0e-6) {
            return None;
        }
        let mut gamma = Vec::with_capacity(n_s);
        for &w in &words[9..] {
            let g = f64::from_bits(w);
            if !g.is_finite() {
                return None;
            }
            gamma.push(g);
        }
        let mut workspace = LiftingSurfaceWorkspace::new(self.panels.len(), n_s).ok()?;
        if self.world_ground.is_some() {
            workspace.ensure_dyn_ground(self.panels.len(), n_s);
        }
        if let Some(geometry) = &self.ground_geometry {
            workspace.world_ground = Some(GroundWorkspace::new(Arc::clone(geometry)).ok()?);
        }
        Some(LiftingSurfaceState {
            position_world: pos,
            orientation: ori,
            gamma_anchor: gamma,
            workspace,
        })
    }

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn output_input_mask(&self, output_port: usize) -> u64 {
        if output_port < self.ports.len() && self.ports[output_port].output_width() > 0 {
            self.input_mask
        } else {
            0
        }
    }

    fn output_nonlinear_mask(&self, output_port: usize) -> u64 {
        self.output_input_mask(output_port)
    }

    fn admit(
        &self,
        old: &Self::State,
        new: &Self::State,
        _receipt: &Receipt,
    ) -> Result<(), Self::Error> {
        self.verify_state(old)?;
        self.verify_state(new)?;
        self.admit_ground_pose(new.position_world, new.orientation)?;
        Ok(())
    }

    fn stored_energy_j(&self, state: &Self::State) -> Result<f64, Self::Error> {
        self.verify_state(state)?;
        Ok(0.0)
    }

    fn propose(
        &self,
        old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        new: &mut Self::State,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, Self::Error> {
        if outputs.len() != self.expected_output_len() {
            return Err(LiftingSurfaceError::Invalid("unexpected output length"));
        }
        let summary = self.evaluate_into(old, dt_s, inputs, &mut new.workspace, cx)?;

        // Advance shadow rigid pose using fs-mbd's exact attitude selection:
        // right_exp when torque_body == 0, right_cayley otherwise.
        let pos_next = add(old.position_world, scale(summary.v_mid_w, dt_s));
        if !pos_next.iter().all(|v| v.is_finite()) {
            return Err(LiftingSurfaceError::NonFinite);
        }
        let rot_vec = scale(summary.omega_b, dt_s);
        let ori_next = if summary.tau_body == [0.0, 0.0, 0.0] {
            quat_right_exp(old.orientation, rot_vec)?
        } else {
            quat_right_cayley_canonical(old.orientation, rot_vec)?
        };
        self.admit_ground_pose(pos_next, ori_next)?;

        let (heat_out_w, dissipated_j, numerical_loss_j, entropy_j_k) =
            if summary.p_mech_in_w >= 0.0 {
                let d_j = summary.p_mech_in_w * dt_s;
                let s_j_k = d_j / summary.t_amb;
                if !d_j.is_finite() || !s_j_k.is_finite() {
                    return Err(LiftingSurfaceError::NonFinite);
                }
                (-summary.p_mech_in_w, d_j, 0.0, s_j_k)
            } else {
                // Honest un-clamped accounting: tiny negative remainder within tolerance
                // goes explicitly into `numerical_loss_j`.
                let loss_j = summary.p_mech_in_w * dt_s;
                if !loss_j.is_finite() {
                    return Err(LiftingSurfaceError::NonFinite);
                }
                (0.0, 0.0, loss_j, 0.0)
            };

        // Roundoff allowance on the rotated port-power dot products.
        let mut p_scale = (norm(summary.f_world)
            * (norm(summary.v_mid_w) + norm([inputs[6], inputs[7], inputs[8]])))
            + (norm(summary.tau_body) * norm(summary.omega_b))
            + summary.p_mech_in_w.abs();
        if self.enable_incident_power_port {
            for (s, &force) in new.workspace.f_strip.iter().enumerate() {
                p_scale += norm(force) * norm(self.strip_incident(inputs, s));
            }
        }
        let energy_tolerance_j = 64.0 * f64::EPSILON * p_scale * dt_s + f64::MIN_POSITIVE;
        if !energy_tolerance_j.is_finite() {
            return Err(LiftingSurfaceError::NonFinite);
        }

        cx.checkpoint()
            .map_err(|_| LiftingSurfaceError::Cancelled)?;

        new.position_world = pos_next;
        new.orientation = ori_next;
        if new.gamma_anchor.len() != self.strips.len() {
            new.gamma_anchor.resize(self.strips.len(), 0.0);
        }
        new.gamma_anchor.copy_from_slice(&new.workspace.gamma_s);

        // Outputs: body_force[0..3], body_torque[3..6], wind[6..9], heat[9], loads[10..14],
        // followed by optional incident efforts[14..].
        outputs[0..3].copy_from_slice(&summary.f_world);
        outputs[3..6].copy_from_slice(&summary.tau_body);
        outputs[6..9].copy_from_slice(&summary.f_world);
        outputs[9] = canon_zero(heat_out_w);
        outputs[10..14].copy_from_slice(&summary.loads);
        if self.enable_incident_power_port {
            for (effort, &force) in outputs[14..]
                .chunks_exact_mut(3)
                .zip(&new.workspace.f_strip)
            {
                effort.copy_from_slice(&scale(force, -1.0));
            }
        }
        Ok(Proposal::Step(Receipt {
            stored_change_j: 0.0,
            dissipated_j,
            numerical_loss_j,
            entropy_generated_j_per_k: entropy_j_k,
            energy_tolerance_j,
            residual: 0.0,
            tolerance: 0.0,
        }))
    }
}

#[derive(Default)]
struct JvpScratch {
    ws: Option<LiftingSurfaceWorkspace>,
    cached_valid: bool,
    cached_instance_id: u64,
    cached_pos: [u64; 3],
    cached_quat: [u64; 4],
    cached_dt: u64,
    cached_gamma: Vec<u64>,
    cached_inputs: Vec<u64>,
    cached_summary: Option<PrimalSummary>,
    dv_loc_s: Vec<[f64; 3]>,
    dv_eff: Vec<f64>,
    dspeed_s: Vec<f64>,
    da_eff_fixed: Vec<f64>,
    dre: Vec<f64>,
    rhs_ift: Vec<f64>,
    dgamma_s: Vec<f64>,
    dgamma_p: Vec<f64>,
    df_strip: Vec<[f64; 3]>,
}

impl JvpScratch {
    fn ensure_size(
        &mut self,
        n_p: usize,
        n_s: usize,
        n_in: usize,
    ) -> Result<(), LiftingSurfaceError> {
        match &mut self.ws {
            Some(ws) => ws.ensure_size(n_p, n_s)?,
            slot => *slot = Some(LiftingSurfaceWorkspace::new(n_p, n_s)?),
        }
        if self.dv_loc_s.len() != n_s {
            self.dv_loc_s.resize(n_s, [0.0; 3]);
            self.dv_eff.resize(n_s, 0.0);
            self.dspeed_s.resize(n_s, 0.0);
            self.da_eff_fixed.resize(n_s, 0.0);
            self.dre.resize(n_s, 0.0);
            self.rhs_ift.resize(n_s, 0.0);
            self.dgamma_s.resize(n_s, 0.0);
            self.df_strip.resize(n_s, [0.0; 3]);
            self.cached_valid = false;
        }
        if self.dgamma_p.len() != n_p {
            self.dgamma_p.resize(n_p, 0.0);
            self.cached_valid = false;
        }
        if self.cached_gamma.len() != n_s {
            self.cached_gamma.resize(n_s, 0);
            self.cached_valid = false;
        }
        if self.cached_inputs.len() != n_in {
            self.cached_inputs.resize(n_in, 0);
            self.cached_valid = false;
        }
        Ok(())
    }

    #[inline]
    fn matches_key(
        &self,
        instance_id: u64,
        old: &LiftingSurfaceState,
        dt_s: f64,
        inputs: &[f64],
    ) -> bool {
        if !self.cached_valid
            || self.cached_instance_id != instance_id
            || self.cached_dt != dt_s.to_bits()
        {
            return false;
        }
        for k in 0..3 {
            if self.cached_pos[k] != old.position_world[k].to_bits() {
                return false;
            }
        }
        for k in 0..4 {
            if self.cached_quat[k] != old.orientation[k].to_bits() {
                return false;
            }
        }
        if old.gamma_anchor.len() != self.cached_gamma.len()
            || inputs.len() != self.cached_inputs.len()
        {
            return false;
        }
        for (&a, &b) in old.gamma_anchor.iter().zip(&self.cached_gamma) {
            if a.to_bits() != b {
                return false;
            }
        }
        for (&a, &b) in inputs.iter().zip(&self.cached_inputs) {
            if a.to_bits() != b {
                return false;
            }
        }
        true
    }

    #[inline]
    fn store_key(
        &mut self,
        instance_id: u64,
        old: &LiftingSurfaceState,
        dt_s: f64,
        inputs: &[f64],
        summary: PrimalSummary,
    ) {
        self.cached_instance_id = instance_id;
        self.cached_pos = [
            old.position_world[0].to_bits(),
            old.position_world[1].to_bits(),
            old.position_world[2].to_bits(),
        ];
        self.cached_quat = [
            old.orientation[0].to_bits(),
            old.orientation[1].to_bits(),
            old.orientation[2].to_bits(),
            old.orientation[3].to_bits(),
        ];
        self.cached_dt = dt_s.to_bits();
        for (dst, &src) in self.cached_gamma.iter_mut().zip(&old.gamma_anchor) {
            *dst = src.to_bits();
        }
        for (dst, &src) in self.cached_inputs.iter_mut().zip(inputs) {
            *dst = src.to_bits();
        }
        self.cached_summary = Some(summary);
        self.cached_valid = true;
    }
}

/// Separate adjoint scratch avoids invalidating the JVP's cached primal and LU.
#[derive(Default)]
struct VjpScratch {
    ws: Option<LiftingSurfaceWorkspace>,
    bar_f_strip: Vec<[f64; 3]>,
    bar_v_loc_s: Vec<[f64; 3]>,
    bar_v_eff: Vec<f64>,
    bar_a_eff_fixed: Vec<f64>,
    bar_re: Vec<f64>,
    bar_gamma_s: Vec<f64>,
    bar_dw_s: Vec<f64>,
    bar_v_tot_p: Vec<[f64; 3]>,
    bar_gamma_p: Vec<f64>,
    jac_t: Vec<f64>,
    lambda: Vec<f64>,
}

impl VjpScratch {
    fn ensure_size(&mut self, n_p: usize, n_s: usize) -> Result<(), LiftingSurfaceError> {
        match &mut self.ws {
            Some(ws) => ws.ensure_size(n_p, n_s)?,
            slot => *slot = Some(LiftingSurfaceWorkspace::new(n_p, n_s)?),
        }
        if self.bar_v_loc_s.len() != n_s {
            self.bar_f_strip.resize(n_s, [0.0; 3]);
            self.bar_v_loc_s.resize(n_s, [0.0; 3]);
            self.bar_v_eff.resize(n_s, 0.0);
            self.bar_a_eff_fixed.resize(n_s, 0.0);
            self.bar_re.resize(n_s, 0.0);
            self.bar_gamma_s.resize(n_s, 0.0);
            self.bar_dw_s.resize(n_s, 0.0);
            self.jac_t.resize(n_s * n_s, 0.0);
            self.lambda.resize(n_s, 0.0);
        }
        if self.bar_gamma_p.len() != n_p {
            self.bar_gamma_p.resize(n_p, 0.0);
            self.bar_v_tot_p.resize(n_p, [0.0; 3]);
        }
        Ok(())
    }
}

std::thread_local! {
    static JVP_SCRATCH: core::cell::RefCell<JvpScratch> =
        core::cell::RefCell::new(JvpScratch::default());
    static VJP_SCRATCH: core::cell::RefCell<VjpScratch> =
        core::cell::RefCell::new(VjpScratch::default());
}

impl<S: SectionModel> LiftingSurfaceComponent<S> {
    /// Centered-difference ground-plane pair `(gp, gm)` for pose-velocity input axis `0..6`.
    /// Returns `None` if the axis does not move the body-frame plane (e.g., horizontal
    /// translation over flat horizontal ground), skipping image-operator loops completely.
    fn world_ground_axis_pair(
        &self,
        wg: WorldGroundPlane,
        old: &LiftingSurfaceState,
        v_mid_w: [f64; 3],
        omega_b: [f64; 3],
        q_mid: [f64; 4],
        dt_s: f64,
        axis: usize,
        eps: f64,
    ) -> Result<Option<(GroundPlane, GroundPlane)>, LiftingSurfaceError> {
        let base_pos = add(old.position_world, scale(v_mid_w, 0.5 * dt_s));
        let (gp, gm) = if axis < 3 {
            if wg.normal_world[axis] == 0.0 {
                return Ok(None);
            }
            let mut dv = [0.0_f64; 3];
            dv[axis] = -eps; // v_mid_w = -inputs[0..3]
            let pos_p = add(base_pos, scale(dv, 0.5 * dt_s));
            let pos_m = sub(base_pos, scale(dv, 0.5 * dt_s));
            (
                wg.body_plane(pos_p, q_mid, self.cg_m, &self.panel_pts)?,
                wg.body_plane(pos_m, q_mid, self.cg_m, &self.panel_pts)?,
            )
        } else {
            let mut dom = [0.0_f64; 3];
            dom[axis - 3] = -eps; // omega_b = -inputs[3..6]
            let q_p =
                quat_right_cayley_unflipped(old.orientation, scale(add(omega_b, dom), 0.5 * dt_s))?;
            let q_m =
                quat_right_cayley_unflipped(old.orientation, scale(sub(omega_b, dom), 0.5 * dt_s))?;
            (
                wg.body_plane(base_pos, q_p, self.cg_m, &self.panel_pts)?,
                wg.body_plane(base_pos, q_m, self.cg_m, &self.panel_pts)?,
            )
        };
        if gp.normal == gm.normal && gp.offset_m == gm.offset_m {
            return Ok(None);
        }
        Ok(Some((gp, gm)))
    }

    #[allow(clippy::too_many_lines)]
    fn jvp_into(
        &self,
        old: &LiftingSurfaceState,
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        scratch: &mut JvpScratch,
        cx: &Cx<'_>,
    ) -> Result<(), LiftingSurfaceError> {
        let n_s = self.strips.len();
        let n_p = self.panels.len();
        scratch.ensure_size(n_p, n_s, inputs.len())?;
        let summary = if scratch.matches_key(self.instance_id, old, dt_s, inputs) {
            cx.checkpoint()
                .map_err(|_| LiftingSurfaceError::Cancelled)?;
            scratch
                .cached_summary
                .expect("cached summary set when valid")
        } else {
            scratch.cached_valid = false;
            let ws = scratch.ws.as_mut().expect("workspace sized above");
            let summary = self.evaluate_into(old, dt_s, inputs, ws, cx)?;
            let wg_ws = ws
                .world_ground
                .as_ref()
                .filter(|_| self.ground_geometry.is_some());
            let active_downwash: &[f64] = if self.world_ground.is_some() {
                &ws.dyn_downwash
            } else {
                wg_ws.map_or(self.strip_downwash.as_slice(), |g| g.downwash.as_slice())
            };
            self.circulation_jacobian(active_downwash, &ws.samples, &ws.turn, &mut ws.jac);
            ws.lu_strip
                .factor(&ws.jac)
                .map_err(|_| LiftingSurfaceError::NewtonFailed("singular IFT Jacobian in jvp"))?;
            scratch.store_key(self.instance_id, old, dt_s, inputs, summary);
            summary
        };
        let ws = scratch.ws.as_mut().expect("workspace sized above");

        // 1. Input tangent -> (dv_rel_w, domega_b, dq_mid, dv_rel_b).
        let dv_mid_w = [-d_inputs[0], -d_inputs[1], -d_inputs[2]];
        let domega_b = [-d_inputs[3], -d_inputs[4], -d_inputs[5]];
        let dv_wind_w = [d_inputs[6], d_inputs[7], d_inputs[8]];
        let dv_rel_w = sub(dv_mid_w, dv_wind_w);

        let h = scale(summary.omega_b, 0.25 * dt_s);
        let dh = scale(domega_b, 0.25 * dt_s);
        let dq_mid = quat_right_cayley_jvp(old.orientation, h, dh);
        let dv_rel_b = quat_rotate_w2b_jvp(summary.q_mid, dq_mid, summary.v_rel_w, dv_rel_w);

        // 2. Strip kinematics & partial residual tangent dR/dp · d_inputs at fixed Gamma.
        let dv_loc_s = &mut scratch.dv_loc_s[..n_s];
        let dv_eff = &mut scratch.dv_eff[..n_s];
        let dspeed_s = &mut scratch.dspeed_s[..n_s];
        let da_eff_fixed = &mut scratch.da_eff_fixed[..n_s];
        let dre = &mut scratch.dre[..n_s];
        let rhs_ift = &mut scratch.rhs_ift[..n_s];
        let dgamma_s = &mut scratch.dgamma_s[..n_s];
        let dgamma_p = &mut scratch.dgamma_p[..n_p];
        let df_strip = &mut scratch.df_strip[..n_s];
        df_strip.fill([0.0; 3]);
        let inv_mu = 1.0 / self.mu_pa_s;

        let wg_ws = ws
            .world_ground
            .as_ref()
            .filter(|_| self.ground_geometry.is_some());
        let active_downwash: &[f64] = if self.world_ground.is_some() {
            &ws.dyn_downwash
        } else {
            wg_ws.map_or(self.strip_downwash.as_slice(), |g| g.downwash.as_slice())
        };
        let active_midpoint: &[[f64; 3]] = if self.world_ground.is_some() {
            &ws.dyn_midpoint_vel
        } else {
            wg_ws.map_or(self.midpoint_vel.as_slice(), GroundWorkspace::midpoint_vel)
        };
        const GROUND_FD_EPS: f64 = 1.0e-6;
        let mut ground_axes: [Option<(GroundPlane, GroundPlane, f64)>; 6] = [None; 6];
        let mut has_ground_diff = false;
        if let Some(wg) = self.world_ground
            && dt_s > 0.0
        {
            let inv_2e = 0.5 / GROUND_FD_EPS;
            for axis in 0..6 {
                let da = d_inputs[axis];
                if da != 0.0
                    && let Some((gp, gm)) = self.world_ground_axis_pair(
                        wg,
                        old,
                        summary.v_mid_w,
                        summary.omega_b,
                        summary.q_mid,
                        dt_s,
                        axis,
                        GROUND_FD_EPS,
                    )?
                {
                    ground_axes[axis] = Some((gp, gm, da * inv_2e));
                    has_ground_diff = true;
                }
            }
        }

        for s in 0..n_s {
            let sg = &self.strips[s];
            let dinc = self.strip_incident(d_inputs, s);
            let dv_loc = add(add(dv_rel_b, cross(domega_b, sg.arm_m)), dinc);
            dv_loc_s[s] = dv_loc;
            if ws.strip_regime[s] != StripRegime::Lifting {
                dv_eff[s] = 0.0;
                dspeed_s[s] = 0.0;
                da_eff_fixed[s] = 0.0;
                dre[s] = 0.0;
                rhs_ift[s] = 0.0;
                continue;
            }
            let du_c = dot(dv_loc, sg.chord_dir);
            let du_n = dot(dv_loc, sg.up_dir);
            let ve = ws.v_eff[s];
            let ve2 = ve * ve;
            let dve = (ws.u_c[s] * du_c + ws.u_n[s] * du_n) / ve;
            let da_inc = (ws.u_c[s] * du_n - ws.u_n[s] * du_c) / ve2;
            let mut ddc = 0.0_f64;
            for &(c_idx, gain) in &self.ctrl_entries[self.ctrl_offsets[s]..self.ctrl_offsets[s + 1]]
            {
                ddc += gain * d_inputs[self.control_input_offset + c_idx];
            }
            let dw_g = if has_ground_diff {
                let mid_s = self.strip_aft_points[s];
                let mut total = 0.0_f64;
                for (gp, gm, weight) in ground_axes.iter().flatten() {
                    let mut acc = 0.0_f64;
                    for j in 0..n_p {
                        let (a, b, _) = self.panel_pts[j];
                        let vp = gp.image_horseshoe_velocity(mid_s, a, b, self.wake_dir_body);
                        let vm = gm.image_horseshoe_velocity(mid_s, a, b, self.wake_dir_body);
                        acc += ws.gamma_p[j] * dot(sub(vp, vm), sg.up_dir);
                    }
                    total += acc * *weight;
                }
                total
            } else {
                0.0
            };
            let da_fixed = match self.induced_angle {
                InducedAngle::Small => da_inc + ddc + (dw_g * ve - ws.w_s[s] * dve) / ve2,
                InducedAngle::Exact => {
                    let (u_c, u_n) = (ws.u_c[s], ws.u_n[s] + ws.w_s[s]);
                    ddc + (u_c * (du_n + dw_g) - u_n * du_c) / (u_c * u_c + u_n * u_n)
                }
            };
            let dre_s = self.rho_kg_m3 * sg.chord_m * inv_mu * dve;
            let samp = ws.samples[s];
            let dr_fixed = 0.5
                * sg.chord_m
                * (samp.cl * dve + ve * (samp.dcl_dalpha * da_fixed + samp.dcl_dre * dre_s));

            dv_eff[s] = dve;
            dspeed_s[s] = dot(ws.v_loc_s[s], dv_loc) / ws.speed_s[s];
            da_eff_fixed[s] = da_fixed;
            dre[s] = dre_s;
            rhs_ift[s] = -dr_fixed;
        }

        // 3. Exact IFT back-substitution using the factored base Jacobian in `ws.lu_strip`.
        ws.lu_strip
            .solve_factored_into(rhs_ift, dgamma_s)
            .map_err(|_| {
                LiftingSurfaceError::NewtonFailed("IFT back-substitution failed in jvp")
            })?;

        // 4. Differentiate panel circulation, Kutta–Joukowski forces, profile drag, moments.
        for (i, pg) in self.panels.iter().enumerate() {
            let row_ratio = wg_ws.map_or(pg.row_ratio, |g| g.panel_ratios[i]);
            dgamma_p[i] = dgamma_s[pg.strip] * row_ratio;
        }
        let mut df_body = [0.0_f64; 3];
        let mut dtau_body = [0.0_f64; 3];
        for (i, pg) in self.panels.iter().enumerate() {
            let mid_row = &active_midpoint[i * n_p..(i + 1) * n_p];
            let mut dv_ind = [0.0_f64; 3];
            for (j, coeff) in mid_row.iter().enumerate() {
                let dgj = dgamma_p[j];
                dv_ind[0] += dgj * coeff[0];
                dv_ind[1] += dgj * coeff[1];
                dv_ind[2] += dgj * coeff[2];
            }
            if has_ground_diff {
                let mid_i = self.panel_mids[i];
                for (gp, gm, weight) in ground_axes.iter().flatten() {
                    let mut dg_v = [0.0_f64; 3];
                    for j in 0..n_p {
                        let (a, b, _) = self.panel_pts[j];
                        let vp = gp.image_horseshoe_velocity(mid_i, a, b, self.wake_dir_body);
                        let vm = gm.image_horseshoe_velocity(mid_i, a, b, self.wake_dir_body);
                        let gj = ws.gamma_p[j];
                        dg_v[0] += gj * (vp[0] - vm[0]);
                        dg_v[1] += gj * (vp[1] - vm[1]);
                        dg_v[2] += gj * (vp[2] - vm[2]);
                    }
                    dv_ind = add(dv_ind, scale(dg_v, *weight));
                }
            }
            let inc = self.strip_incident(inputs, pg.strip);
            let dinc = self.strip_incident(d_inputs, pg.strip);
            let v_p = add(add(summary.v_rel_b, cross(summary.omega_b, pg.arm_m)), inc);
            let dv_p = add(add(dv_rel_b, cross(domega_b, pg.arm_m)), dinc);
            let v_tot = add(v_p, ws.v_ind_p[i]);
            let dv_tot = add(dv_p, dv_ind);
            let dfk = add(
                scale(cross(v_tot, pg.seg_m), self.rho_kg_m3 * dgamma_p[i]),
                scale(cross(dv_tot, pg.seg_m), self.rho_kg_m3 * ws.gamma_p[i]),
            );
            df_body = add(df_body, dfk);
            dtau_body = add(dtau_body, cross(pg.arm_m, dfk));
            df_strip[pg.strip] = add(df_strip[pg.strip], dfk);
        }

        for s in 0..n_s {
            let sg = &self.strips[s];
            match ws.strip_regime[s] {
                StripRegime::Quiescent => {}
                StripRegime::SeparatedFlatPlate => {
                    let df_sep = separated_flat_plate_jvp(
                        self.rho_kg_m3,
                        self.mu_pa_s,
                        sg,
                        ws.v_loc_s[s],
                        ws.u_c[s],
                        ws.u_n[s],
                        ws.v_eff[s],
                        dv_loc_s[s],
                    );
                    df_body = add(df_body, df_sep);
                    dtau_body = add(dtau_body, cross(sg.arm_m, df_sep));
                    df_strip[s] = add(df_strip[s], df_sep);
                }
                StripRegime::Lifting => {
                    let w_row = &active_downwash[s * n_s..(s + 1) * n_s];
                    let mut dw = 0.0_f64;
                    for k in 0..n_s {
                        dw += w_row[k] * dgamma_s[k];
                    }
                    let da_eff = da_eff_fixed[s] + ws.turn[s] * dw / ws.v_eff[s];
                    let samp = ws.samples[s];
                    let dcd = samp.dcd_dalpha * da_eff + samp.dcd_dre * dre[s];
                    let c_area = -0.5 * self.rho_kg_m3 * sg.area_m2;
                    let df_prof = add(
                        scale(
                            ws.v_loc_s[s],
                            c_area * (dcd * ws.speed_s[s] + samp.cd * dspeed_s[s]),
                        ),
                        scale(dv_loc_s[s], c_area * samp.cd * ws.speed_s[s]),
                    );
                    df_body = add(df_body, df_prof);
                    dtau_body = add(dtau_body, cross(sg.arm_m, df_prof));
                    df_strip[s] = add(df_strip[s], df_prof);

                    let dcm = samp.dcm_dalpha * da_eff + samp.dcm_dre * dre[s];
                    if samp.cm != 0.0 || dcm != 0.0 {
                        let ve = ws.v_eff[s];
                        let dm = 0.5
                            * self.rho_kg_m3
                            * sg.area_m2
                            * sg.chord_m
                            * (2.0 * ve * dv_eff[s] * samp.cm + ve * ve * dcm);
                        dtau_body = add(dtau_body, scale(sg.span_dir, dm));
                        let spin = dot(summary.omega_b, sg.span_dir);
                        let dspin = dot(domega_b, sg.span_dir);
                        let df_spin = add(
                            self.spin_force(sg, ws.u_c[s], ws.u_n[s], dcm * spin + samp.cm * dspin),
                            self.spin_force(
                                sg,
                                dot(dv_loc_s[s], sg.chord_dir),
                                dot(dv_loc_s[s], sg.up_dir),
                                samp.cm * spin,
                            ),
                        );
                        df_body = add(df_body, df_spin);
                        dtau_body = add(dtau_body, cross(sg.arm_m, df_spin));
                        df_strip[s] = add(df_strip[s], df_spin);
                    }
                }
            }
        }

        // 5. World force, heat power, and wind-axis loads tangents.
        let df_world = quat_rotate_b2w_jvp(summary.q_mid, dq_mid, summary.f_body, df_body);
        let mut dp_mech_in = -dot(df_body, summary.v_rel_b)
            - dot(summary.f_body, dv_rel_b)
            - dot(dtau_body, summary.omega_b)
            - dot(summary.tau_body, domega_b);
        if self.enable_incident_power_port {
            for s in 0..n_s {
                dp_mech_in -= dot(df_strip[s], self.strip_incident(inputs, s))
                    + dot(ws.f_strip[s], self.strip_incident(d_inputs, s));
            }
        }
        let dheat = if summary.p_mech_in_w > 0.0 {
            -dp_mech_in
        } else {
            0.0
        };

        let (dlift, ddrag, dalpha, dbeta) = if summary.v_rel_mag > 0.0 {
            let inv_v = 1.0 / summary.v_rel_mag;
            let stream = scale(summary.v_rel_b, inv_v);
            let dv_mag = dot(stream, dv_rel_b);
            let dstream = scale(sub(dv_rel_b, scale(stream, dv_mag)), inv_v);
            let ddrag = -dot(df_body, stream) - dot(summary.f_body, dstream);

            let up_raw = [
                stream[2] * stream[0],
                stream[2] * stream[1],
                stream[2] * stream[2] - 1.0,
            ];
            let up_mag = norm(up_raw);
            let dlift = if up_mag > 1.0e-12 {
                let dup_raw = [
                    dstream[2] * stream[0] + stream[2] * dstream[0],
                    dstream[2] * stream[1] + stream[2] * dstream[1],
                    2.0 * stream[2] * dstream[2],
                ];
                let inv_um = 1.0 / up_mag;
                let up_hat = scale(up_raw, inv_um);
                let dup_hat = scale(sub(dup_raw, scale(up_hat, dot(up_hat, dup_raw))), inv_um);
                dot(df_body, up_hat) + dot(summary.f_body, dup_hat)
            } else {
                -df_body[2]
            };

            let vx = summary.v_rel_b[0];
            let vy = summary.v_rel_b[1];
            let vz = summary.v_rel_b[2];
            let v_xz2 = vx * vx + vz * vz;
            // Pure lateral crosswind (`vx == 0, vz == 0`) sits at the spherical-coordinate
            // polar singularity `beta = +-pi/2`; zero the angle tangents to avoid `0/0` NaN.
            let (dalpha, dbeta) = if v_xz2 > 0.0 && (1.0 / v_xz2).is_finite() {
                let v_xz = det::sqrt(v_xz2);
                let da = (vx * dv_rel_b[2] - vz * dv_rel_b[0]) / v_xz2;
                let dv_xz = (vx * dv_rel_b[0] + vz * dv_rel_b[2]) / v_xz;
                let db = (v_xz * dv_rel_b[1] - vy * dv_xz) / (v_xz2 + vy * vy);
                (da, db)
            } else {
                (0.0, 0.0)
            };
            (dlift, ddrag, dalpha, dbeta)
        } else {
            let stream = self.wake_dir_body;
            let ddrag = -dot(df_body, stream);
            let up_raw = [
                stream[2] * stream[0],
                stream[2] * stream[1],
                stream[2] * stream[2] - 1.0,
            ];
            let up_mag = norm(up_raw);
            let dlift = if up_mag > 1.0e-12 {
                dot(df_body, scale(up_raw, 1.0 / up_mag))
            } else {
                -df_body[2]
            };
            (dlift, ddrag, 0.0, 0.0)
        };

        d_outputs[0..3].copy_from_slice(&df_world);
        d_outputs[3..6].copy_from_slice(&dtau_body);
        d_outputs[6..9].copy_from_slice(&df_world);
        d_outputs[9] = dheat;
        d_outputs[10] = dlift;
        d_outputs[11] = ddrag;
        d_outputs[12] = dalpha;
        d_outputs[13] = dbeta;
        if self.enable_incident_power_port {
            for (effort, &force) in d_outputs[14..].chunks_exact_mut(3).zip(df_strip.iter()) {
                effort.copy_from_slice(&scale(force, -1.0));
            }
        }
        if !d_outputs.iter().all(|v| v.is_finite()) {
            return Err(LiftingSurfaceError::NonFinite);
        }
        Ok(())
    }
}

impl<S: SectionModel> PortTangent for LiftingSurfaceComponent<S> {
    fn jvp(
        &self,
        old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), Self::Error> {
        if d_inputs.len() != self.expected_input_len()
            || d_outputs.len() != self.expected_output_len()
        {
            return Err(LiftingSurfaceError::Invalid(
                "unexpected tangent vector length",
            ));
        }
        if !d_inputs.iter().all(|v| v.is_finite()) {
            return Err(LiftingSurfaceError::NonFinite);
        }
        // Pure thread-local workspace reuse keeps warm kernel Jacobian columns allocation-free.
        JVP_SCRATCH.with(|cell| {
            if let Ok(mut guard) = cell.try_borrow_mut() {
                self.jvp_into(old, dt_s, inputs, d_inputs, d_outputs, &mut guard, cx)
            } else {
                let mut fallback = JvpScratch::default();
                self.jvp_into(old, dt_s, inputs, d_inputs, d_outputs, &mut fallback, cx)
            }
        })
    }

    fn vjp(
        &self,
        old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        bar_outputs: &[f64],
        bar_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), Self::Error> {
        if bar_outputs.len() != self.expected_output_len()
            || bar_inputs.len() != self.expected_input_len()
        {
            return Err(LiftingSurfaceError::Invalid(
                "unexpected adjoint vector length",
            ));
        }
        if !bar_outputs.iter().all(|v| v.is_finite()) {
            return Err(LiftingSurfaceError::NonFinite);
        }
        VJP_SCRATCH.with(|cell| {
            if let Ok(mut guard) = cell.try_borrow_mut() {
                self.vjp_into(old, dt_s, inputs, bar_outputs, bar_inputs, &mut guard, cx)
            } else {
                let mut fallback = VjpScratch::default();
                self.vjp_into(
                    old,
                    dt_s,
                    inputs,
                    bar_outputs,
                    bar_inputs,
                    &mut fallback,
                    cx,
                )
            }
        })
    }
}

impl<S: SectionModel> LiftingSurfaceComponent<S> {
    #[allow(clippy::too_many_lines)]
    fn vjp_into(
        &self,
        old: &LiftingSurfaceState,
        dt_s: f64,
        inputs: &[f64],
        bar_outputs: &[f64],
        bar_inputs: &mut [f64],
        scratch: &mut VjpScratch,
        cx: &Cx<'_>,
    ) -> Result<(), LiftingSurfaceError> {
        bar_inputs.fill(0.0);
        let n_s = self.strips.len();
        let n_p = self.panels.len();
        scratch.ensure_size(n_p, n_s)?;
        let ws = scratch.ws.as_mut().expect("adjoint workspace sized above");
        let summary = self.evaluate_into(old, dt_s, inputs, ws, cx)?;

        // 5^T: adjoints of world force, heat, and wind-axis loads.
        let bar_f_world = [
            bar_outputs[0] + bar_outputs[6],
            bar_outputs[1] + bar_outputs[7],
            bar_outputs[2] + bar_outputs[8],
        ];
        let mut bar_tau_body = [bar_outputs[3], bar_outputs[4], bar_outputs[5]];
        let bar_heat = bar_outputs[9];
        let bar_lift = bar_outputs[10];
        let bar_drag = bar_outputs[11];
        let bar_alpha = bar_outputs[12];
        let bar_beta = bar_outputs[13];

        let (mut bar_q_mid, mut bar_f_body) =
            quat_rotate_b2w_vjp(summary.q_mid, summary.f_body, bar_f_world);
        let mut bar_v_rel_b = [0.0_f64; 3];
        let mut bar_omega_b = [0.0_f64; 3];

        if summary.p_mech_in_w > 0.0 {
            let bar_p_in = -bar_heat;
            bar_f_body = add(bar_f_body, scale(summary.v_rel_b, -bar_p_in));
            bar_v_rel_b = add(bar_v_rel_b, scale(summary.f_body, -bar_p_in));
            bar_tau_body = add(bar_tau_body, scale(summary.omega_b, -bar_p_in));
            bar_omega_b = add(bar_omega_b, scale(summary.tau_body, -bar_p_in));
        }
        let bar_f_strip = &mut scratch.bar_f_strip[..n_s];
        bar_f_strip.fill([0.0; 3]);
        if self.enable_incident_power_port {
            let heat_weight = if summary.p_mech_in_w > 0.0 {
                bar_heat
            } else {
                0.0
            };
            for s in 0..n_s {
                let out_base = 14 + 3 * s;
                let in_base = self.incident_input_offset + 3 * s;
                let incident = self.strip_incident(inputs, s);
                for k in 0..3 {
                    bar_f_strip[s][k] = -bar_outputs[out_base + k] + heat_weight * incident[k];
                    bar_inputs[in_base + k] += heat_weight * ws.f_strip[s][k];
                }
            }
        }

        // Adjoint of alpha, beta, lift, and drag wrt (f_body, stream -> v_rel_b).
        if summary.v_rel_mag > 0.0 {
            let vx = summary.v_rel_b[0];
            let vy = summary.v_rel_b[1];
            let vz = summary.v_rel_b[2];
            let v_xz2 = vx * vx + vz * vz;
            if v_xz2 > 0.0 && (1.0 / v_xz2).is_finite() {
                let v_xz = det::sqrt(v_xz2);
                let v2 = v_xz2 + vy * vy;
                bar_v_rel_b[0] += bar_alpha * (-vz / v_xz2);
                bar_v_rel_b[2] += bar_alpha * (vx / v_xz2);
                bar_v_rel_b[1] += bar_beta * (v_xz / v2);
                let bar_v_xz = bar_beta * (-vy / v2);
                bar_v_rel_b[0] += bar_v_xz * (vx / v_xz);
                bar_v_rel_b[2] += bar_v_xz * (vz / v_xz);
            }

            let inv_v = 1.0 / summary.v_rel_mag;
            let stream = scale(summary.v_rel_b, inv_v);
            bar_f_body = add(bar_f_body, scale(stream, -bar_drag));
            let mut bar_stream = scale(summary.f_body, -bar_drag);

            let up_raw = [
                stream[2] * stream[0],
                stream[2] * stream[1],
                stream[2] * stream[2] - 1.0,
            ];
            let up_mag = norm(up_raw);
            if up_mag > 1.0e-12 {
                let inv_um = 1.0 / up_mag;
                let up_hat = scale(up_raw, inv_um);
                bar_f_body = add(bar_f_body, scale(up_hat, bar_lift));
                let bar_up_hat = scale(summary.f_body, bar_lift);
                let bar_up_raw = scale(
                    sub(bar_up_hat, scale(up_hat, dot(up_hat, bar_up_hat))),
                    inv_um,
                );
                bar_stream[0] += bar_up_raw[0] * stream[2];
                bar_stream[1] += bar_up_raw[1] * stream[2];
                bar_stream[2] += bar_up_raw[0] * stream[0]
                    + bar_up_raw[1] * stream[1]
                    + 2.0 * bar_up_raw[2] * stream[2];
            } else {
                bar_f_body[2] -= bar_lift;
            }
            bar_v_rel_b = add(
                bar_v_rel_b,
                scale(
                    sub(bar_stream, scale(stream, dot(stream, bar_stream))),
                    inv_v,
                ),
            );
        } else {
            let stream = self.wake_dir_body;
            bar_f_body = add(bar_f_body, scale(stream, -bar_drag));
            let up_raw = [
                stream[2] * stream[0],
                stream[2] * stream[1],
                stream[2] * stream[2] - 1.0,
            ];
            let up_mag = norm(up_raw);
            if up_mag > 1.0e-12 {
                bar_f_body = add(bar_f_body, scale(scale(up_raw, 1.0 / up_mag), bar_lift));
            } else {
                bar_f_body[2] -= bar_lift;
            }
        }

        let wg_ws = ws
            .world_ground
            .as_ref()
            .filter(|_| self.ground_geometry.is_some());
        let active_downwash: &[f64] = if self.world_ground.is_some() {
            &ws.dyn_downwash
        } else {
            wg_ws.map_or(self.strip_downwash.as_slice(), |g| g.downwash.as_slice())
        };
        let active_midpoint: &[[f64; 3]] = if self.world_ground.is_some() {
            &ws.dyn_midpoint_vel
        } else {
            wg_ws.map_or(self.midpoint_vel.as_slice(), GroundWorkspace::midpoint_vel)
        };

        // 4^T: strip profile drag + quarter-chord moments.
        let bar_v_loc_s = &mut scratch.bar_v_loc_s[..n_s];
        let bar_v_eff = &mut scratch.bar_v_eff[..n_s];
        let bar_a_eff_fixed = &mut scratch.bar_a_eff_fixed[..n_s];
        let bar_re = &mut scratch.bar_re[..n_s];
        let bar_gamma_s = &mut scratch.bar_gamma_s[..n_s];
        bar_v_loc_s.fill([0.0; 3]);
        bar_v_eff.fill(0.0);
        bar_a_eff_fixed.fill(0.0);
        bar_re.fill(0.0);
        bar_gamma_s.fill(0.0);
        let bar_dw_s = if self.world_ground.is_some() {
            &mut scratch.bar_dw_s[..n_s]
        } else {
            &mut scratch.bar_dw_s[..0]
        };
        let bar_v_tot_p = if self.world_ground.is_some() {
            &mut scratch.bar_v_tot_p[..n_p]
        } else {
            &mut scratch.bar_v_tot_p[..0]
        };

        for s in 0..n_s {
            let sg = &self.strips[s];
            match ws.strip_regime[s] {
                StripRegime::Quiescent => {}
                StripRegime::SeparatedFlatPlate => {
                    let bar_f_sep = add(
                        add(bar_f_body, bar_f_strip[s]),
                        cross(bar_tau_body, sg.arm_m),
                    );
                    let b_vloc = separated_flat_plate_vjp(
                        self.rho_kg_m3,
                        self.mu_pa_s,
                        sg,
                        ws.v_loc_s[s],
                        ws.u_c[s],
                        ws.u_n[s],
                        ws.v_eff[s],
                        bar_f_sep,
                    );
                    bar_v_loc_s[s] = add(bar_v_loc_s[s], b_vloc);
                }
                StripRegime::Lifting => {
                    let samp = ws.samples[s];
                    let bar_f_prof = add(
                        add(bar_f_body, bar_f_strip[s]),
                        cross(bar_tau_body, sg.arm_m),
                    );
                    let c_area = -0.5 * self.rho_kg_m3 * sg.area_m2;
                    let f_dot_v = dot(bar_f_prof, ws.v_loc_s[s]);
                    let bar_cd = f_dot_v * c_area * ws.speed_s[s];
                    let bar_speed = f_dot_v * c_area * samp.cd;
                    bar_v_loc_s[s] = add(
                        bar_v_loc_s[s],
                        add(
                            scale(bar_f_prof, c_area * samp.cd * ws.speed_s[s]),
                            scale(ws.v_loc_s[s], bar_speed / ws.speed_s[s]),
                        ),
                    );

                    let bar_m_mag = dot(bar_tau_body, sg.span_dir);
                    let m_scale = 0.5 * self.rho_kg_m3 * sg.area_m2 * sg.chord_m;
                    let ve = ws.v_eff[s];
                    // The spin force is linear in the strip's velocity, in cm and in the rate of turn.
                    let spin = dot(summary.omega_b, sg.span_dir);
                    let along = dot(bar_f_prof, self.spin_force(sg, ws.u_c[s], ws.u_n[s], 1.0));
                    let bar_cm = bar_m_mag * m_scale * ve * ve + along * spin;
                    bar_v_eff[s] += bar_m_mag * m_scale * 2.0 * ve * samp.cm;
                    bar_omega_b = add(bar_omega_b, scale(sg.span_dir, along * samp.cm));
                    bar_v_loc_s[s] = add(
                        bar_v_loc_s[s],
                        self.spin_force(
                            sg,
                            dot(bar_f_prof, sg.chord_dir),
                            dot(bar_f_prof, sg.up_dir),
                            samp.cm * spin,
                        ),
                    );

                    let bar_ae = bar_cd * samp.dcd_dalpha + bar_cm * samp.dcm_dalpha;
                    bar_re[s] += bar_cd * samp.dcd_dre + bar_cm * samp.dcm_dre;
                    bar_a_eff_fixed[s] += bar_ae;
                    let bar_w = bar_ae * ws.turn[s] / ve;
                    let w_row = &active_downwash[s * n_s..(s + 1) * n_s];
                    for k in 0..n_s {
                        bar_gamma_s[k] += bar_w * w_row[k];
                    }
                }
            }
        }

        // 4^T (cont.): panel Kutta–Joukowski forces.
        let bar_gamma_p = &mut scratch.bar_gamma_p[..n_p];
        bar_gamma_p.fill(0.0);
        for (i, pg) in self.panels.iter().enumerate() {
            let bar_fk = add(
                add(bar_f_body, bar_f_strip[pg.strip]),
                cross(bar_tau_body, pg.arm_m),
            );
            let inc = self.strip_incident(inputs, pg.strip);
            let v_p = add(add(summary.v_rel_b, cross(summary.omega_b, pg.arm_m)), inc);
            let v_tot = add(v_p, ws.v_ind_p[i]);
            bar_gamma_p[i] += self.rho_kg_m3 * dot(bar_fk, cross(v_tot, pg.seg_m));
            // bar_fk · (dv_tot x seg) = dv_tot · (seg x bar_fk)
            let bar_v_tot = scale(cross(pg.seg_m, bar_fk), self.rho_kg_m3 * ws.gamma_p[i]);
            if !bar_v_tot_p.is_empty() {
                bar_v_tot_p[i] = bar_v_tot;
            }
            bar_v_rel_b = add(bar_v_rel_b, bar_v_tot);
            // bar_v_tot · (domega x arm) = domega · (arm x bar_v_tot)
            bar_omega_b = add(bar_omega_b, cross(pg.arm_m, bar_v_tot));
            if self.enable_incident_port {
                let base = self.incident_input_offset + 3 * pg.strip;
                bar_inputs[base] += bar_v_tot[0];
                bar_inputs[base + 1] += bar_v_tot[1];
                bar_inputs[base + 2] += bar_v_tot[2];
            }
            let mid_row = &active_midpoint[i * n_p..(i + 1) * n_p];
            for (j, coeff) in mid_row.iter().enumerate() {
                bar_gamma_p[j] += dot(bar_v_tot, *coeff);
            }
        }
        for (i, pg) in self.panels.iter().enumerate() {
            let row_ratio = wg_ws.map_or(pg.row_ratio, |g| g.panel_ratios[i]);
            bar_gamma_s[pg.strip] += bar_gamma_p[i] * row_ratio;
        }

        // 3^T: adjoint IFT solve J^T * lambda = bar_gamma_s.
        let jac_t = &mut scratch.jac_t[..n_s * n_s];
        for s in 0..n_s {
            let c_half_dcl = 0.5 * self.strips[s].chord_m * ws.samples[s].dcl_dalpha * ws.turn[s];
            let w_row = &active_downwash[s * n_s..(s + 1) * n_s];
            for k in 0..n_s {
                jac_t[k * n_s + s] = (if s == k { 1.0 } else { 0.0 }) + c_half_dcl * w_row[k];
            }
        }
        ws.lu_strip
            .factor(jac_t)
            .map_err(|_| LiftingSurfaceError::NewtonFailed("singular IFT transpose Jacobian"))?;
        let lambda = &mut scratch.lambda[..n_s];
        ws.lu_strip
            .solve_factored_into(bar_gamma_s, lambda)
            .map_err(|_| LiftingSurfaceError::NewtonFailed("IFT transpose solve failed"))?;

        // 2^T: pull back (-dR/dp)^T * lambda and strip kinematics.
        let inv_mu = 1.0 / self.mu_pa_s;
        for s in 0..n_s {
            let sg = &self.strips[s];
            let b_vloc = if ws.strip_regime[s] == StripRegime::Lifting {
                let samp = ws.samples[s];
                let ve = ws.v_eff[s];
                let ve2 = ve * ve;
                let bar_r_fixed = -lambda[s];
                let half_c = 0.5 * sg.chord_m;
                let b_ae = bar_a_eff_fixed[s] + bar_r_fixed * half_c * ve * samp.dcl_dalpha;
                if !bar_dw_s.is_empty() {
                    bar_dw_s[s] = b_ae * ws.turn[s] / ve;
                }
                let b_re = bar_re[s] + bar_r_fixed * half_c * ve * samp.dcl_dre;
                // d(alpha_eff) = a_v * d(v_eff) + a_c * d(u_c) + a_n * d(u_n) at fixed downwash.
                let (a_v, a_c, a_n) = match self.induced_angle {
                    InducedAngle::Small => (-ws.w_s[s] / ve2, -ws.u_n[s] / ve2, ws.u_c[s] / ve2),
                    InducedAngle::Exact => {
                        let (u_c, u_n) = (ws.u_c[s], ws.u_n[s] + ws.w_s[s]);
                        let v2 = u_c * u_c + u_n * u_n;
                        (0.0, -u_n / v2, u_c / v2)
                    }
                };
                let b_ve = bar_v_eff[s]
                    + bar_r_fixed * half_c * samp.cl
                    + b_re * (self.rho_kg_m3 * sg.chord_m * inv_mu)
                    + b_ae * a_v;

                for &(c_idx, gain) in
                    &self.ctrl_entries[self.ctrl_offsets[s]..self.ctrl_offsets[s + 1]]
                {
                    bar_inputs[self.control_input_offset + c_idx] += b_ae * gain;
                }
                let b_uc = b_ve * (ws.u_c[s] / ve) + b_ae * a_c;
                let b_un = b_ve * (ws.u_n[s] / ve) + b_ae * a_n;
                add(
                    bar_v_loc_s[s],
                    add(scale(sg.chord_dir, b_uc), scale(sg.up_dir, b_un)),
                )
            } else {
                if !bar_dw_s.is_empty() {
                    bar_dw_s[s] = 0.0;
                }
                bar_v_loc_s[s]
            };
            bar_v_rel_b = add(bar_v_rel_b, b_vloc);
            bar_omega_b = add(bar_omega_b, cross(sg.arm_m, b_vloc));
            if self.enable_incident_port {
                let base = self.incident_input_offset + 3 * s;
                bar_inputs[base] += b_vloc[0];
                bar_inputs[base + 1] += b_vloc[1];
                bar_inputs[base + 2] += b_vloc[2];
            }
        }

        // 1^T: rotate_w2b, half-step Cayley attitude, and port sign maps.
        let (bar_q_w2b, bar_v_rel_w) =
            quat_rotate_w2b_vjp(summary.q_mid, summary.v_rel_w, bar_v_rel_b);
        for k in 0..4 {
            bar_q_mid[k] += bar_q_w2b[k];
        }
        let h = scale(summary.omega_b, 0.25 * dt_s);
        let bar_h = quat_right_cayley_vjp(old.orientation, h, bar_q_mid);
        bar_omega_b = add(bar_omega_b, scale(bar_h, 0.25 * dt_s));

        // v_mid_w = -in[0..3], omega_b = -in[3..6], v_wind_w = +in[6..9], v_rel_w = v_mid_w - v_wind_w
        bar_inputs[0] -= bar_v_rel_w[0];
        bar_inputs[1] -= bar_v_rel_w[1];
        bar_inputs[2] -= bar_v_rel_w[2];
        bar_inputs[3] -= bar_omega_b[0];
        bar_inputs[4] -= bar_omega_b[1];
        bar_inputs[5] -= bar_omega_b[2];
        bar_inputs[6] -= bar_v_rel_w[0];
        bar_inputs[7] -= bar_v_rel_w[1];
        bar_inputs[8] -= bar_v_rel_w[2];
        // Pull back ground-image plane dependence on the 6 pose-velocity inputs (0..6).
        if let Some(wg) = self.world_ground
            && dt_s > 0.0
        {
            const GROUND_FD_EPS: f64 = 1.0e-6;
            let inv_2e = 0.5 / GROUND_FD_EPS;
            for axis in 0..6 {
                let Some((gp, gm)) = self.world_ground_axis_pair(
                    wg,
                    old,
                    summary.v_mid_w,
                    summary.omega_b,
                    summary.q_mid,
                    dt_s,
                    axis,
                    GROUND_FD_EPS,
                )?
                else {
                    continue;
                };
                let mut acc = 0.0_f64;
                for s in 0..n_s {
                    let bw = bar_dw_s[s];
                    if bw == 0.0 {
                        continue;
                    }
                    let mid_s = self.strip_aft_points[s];
                    let up = self.strips[s].up_dir;
                    let mut dw = 0.0_f64;
                    for j in 0..n_p {
                        let (a, b, _) = self.panel_pts[j];
                        let vp = gp.image_horseshoe_velocity(mid_s, a, b, self.wake_dir_body);
                        let vm = gm.image_horseshoe_velocity(mid_s, a, b, self.wake_dir_body);
                        dw += ws.gamma_p[j] * dot(sub(vp, vm), up);
                    }
                    acc += bw * dw;
                }
                for i in 0..n_p {
                    let bv = bar_v_tot_p[i];
                    if bv == [0.0; 3] {
                        continue;
                    }
                    let mid_i = self.panel_mids[i];
                    let mut dv_i = [0.0_f64; 3];
                    for j in 0..n_p {
                        let (a, b, _) = self.panel_pts[j];
                        let vp = gp.image_horseshoe_velocity(mid_i, a, b, self.wake_dir_body);
                        let vm = gm.image_horseshoe_velocity(mid_i, a, b, self.wake_dir_body);
                        let gj = ws.gamma_p[j];
                        dv_i[0] += gj * (vp[0] - vm[0]);
                        dv_i[1] += gj * (vp[1] - vm[1]);
                        dv_i[2] += gj * (vp[2] - vm[2]);
                    }
                    acc += dot(bv, dv_i);
                }
                bar_inputs[axis] += acc * inv_2e;
            }
        }

        // bar_inputs[9] (heat T_amb) stays 0.0.
        if !bar_inputs.iter().all(|v| v.is_finite()) {
            return Err(LiftingSurfaceError::NonFinite);
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Zero-parameter separated flat-plate closure (Rayleigh-Kirchhoff + Blasius)
// ---------------------------------------------------------------------------

/// Statement-split sum of Rayleigh (1876) / Kirchhoff (1869) normal separated
/// flat-plate pressure drag and Blasius (1908) double-sided laminar tangential
/// skin friction. Strictly passive (`-dot(F, v_loc) >= 0`) and globally `C^1`.
fn separated_flat_plate_force(
    rho: f64,
    mu: f64,
    sg: &StripGeom,
    v_loc: [f64; 3],
    u_n: f64,
    v_eff: f64,
) -> [f64; 3] {
    let f_n = if v_eff > 0.0 {
        let pi = core::f64::consts::PI;
        let t4 = 4.0 * v_eff;
        let tp = pi * u_n.abs();
        let denom = t4 + tp;
        let ratio = v_eff / denom;
        let k_n = (pi * rho) * sg.area_m2;
        let ru = ratio * u_n;
        let v_ru = v_eff * ru;
        -(k_n * v_ru)
    } else {
        0.0
    };
    let v_t = sub(v_loc, scale(sg.up_dir, u_n));
    let vt = norm(v_t);
    let f_t = if vt > 0.0 {
        let k_t = (BLASIUS_FOUR_FPP0 * sg.area_m2) * det::sqrt((rho * mu) / sg.chord_m);
        let coeff = -(k_t * det::sqrt(vt));
        scale(v_t, coeff)
    } else {
        [0.0; 3]
    };
    add(scale(sg.up_dir, f_n), f_t)
}

/// Cancellation-free exact partials `(df_n/du_c, df_n/du_n)` of the
/// Rayleigh–Kirchhoff normal force (`f_n = -pi * rho * A * v_eff^2 * u_n / (4*v_eff + pi*|u_n|)`).
fn rayleigh_kirchhoff_partials(
    rho: f64,
    area_m2: f64,
    u_c: f64,
    u_n: f64,
    v_eff: f64,
) -> (f64, f64) {
    let inv_ve = 1.0 / v_eff;
    if !(v_eff > 0.0 && inv_ve.is_finite()) {
        return (0.0, 0.0);
    }
    let pi = core::f64::consts::PI;
    let r_c = u_c * inv_ve;
    let r_n = u_n * inv_ve;
    let r_abs_n = u_n.abs() * inv_ve;
    let pi_ran = pi * r_abs_n;
    let d_hat = 4.0 + pi_ran;
    let inv_d = 1.0 / d_hat;
    let inv_d2 = inv_d * inv_d;
    let k_n = (pi * rho) * area_m2;
    let k_v = -(k_n * v_eff) * inv_d2;
    let two_pi_ran = 2.0 * pi_ran;
    let num_c = 4.0 + two_pi_ran;
    let rn_rc = r_n * r_c;
    let dfn_duc = (k_v * rn_rc) * num_c;
    let rn2 = r_n * r_n;
    let t_rn2 = num_c * rn2;
    let num_n = 4.0 + t_rn2;
    let dfn_dun = k_v * num_n;
    (dfn_duc, dfn_dun)
}

/// Exact directional derivative of `g(w) = -k_t * ||w||^(1/2) * w` at `w = v_t`
/// (symmetric in `dw`).
fn blasius_dg_apply(
    rho: f64,
    mu: f64,
    sg: &StripGeom,
    v_loc: [f64; 3],
    u_n: f64,
    dw: [f64; 3],
) -> [f64; 3] {
    let v_t = sub(v_loc, scale(sg.up_dir, u_n));
    let vt = norm(v_t);
    let inv_vt = 1.0 / vt;
    if !(vt > 0.0 && inv_vt.is_finite()) {
        return [0.0; 3];
    }
    let t_hat = scale(v_t, inv_vt);
    let k_t = (BLASIUS_FOUR_FPP0 * sg.area_m2) * det::sqrt((rho * mu) / sg.chord_m);
    let coeff = -(k_t * det::sqrt(vt));
    let t_dot = dot(t_hat, dw);
    scale(add(dw, scale(t_hat, 0.5 * t_dot)), coeff)
}

#[allow(clippy::too_many_arguments)]
fn separated_flat_plate_jvp(
    rho: f64,
    mu: f64,
    sg: &StripGeom,
    v_loc: [f64; 3],
    u_c: f64,
    u_n: f64,
    v_eff: f64,
    dv_loc: [f64; 3],
) -> [f64; 3] {
    let du_c = dot(dv_loc, sg.chord_dir);
    let du_n = dot(dv_loc, sg.up_dir);
    let (dfn_duc, dfn_dun) = rayleigh_kirchhoff_partials(rho, sg.area_m2, u_c, u_n, v_eff);
    let p_c = dfn_duc * du_c;
    let p_n = dfn_dun * du_n;
    let df_n = p_c + p_n;
    let dv_t = sub(dv_loc, scale(sg.up_dir, du_n));
    let df_t = blasius_dg_apply(rho, mu, sg, v_loc, u_n, dv_t);
    add(scale(sg.up_dir, df_n), df_t)
}

#[allow(clippy::too_many_arguments)]
fn separated_flat_plate_vjp(
    rho: f64,
    mu: f64,
    sg: &StripGeom,
    v_loc: [f64; 3],
    u_c: f64,
    u_n: f64,
    v_eff: f64,
    bar_f: [f64; 3],
) -> [f64; 3] {
    let bar_fn = dot(bar_f, sg.up_dir);
    let (dfn_duc, dfn_dun) = rayleigh_kirchhoff_partials(rho, sg.area_m2, u_c, u_n, v_eff);
    let bar_uc = bar_fn * dfn_duc;
    let bar_un = bar_fn * dfn_dun;
    let bar_vt = blasius_dg_apply(rho, mu, sg, v_loc, u_n, bar_f);
    let bar_v_from_t = sub(bar_vt, scale(sg.up_dir, dot(bar_vt, sg.up_dir)));
    add(
        bar_v_from_t,
        add(scale(sg.chord_dir, bar_uc), scale(sg.up_dir, bar_un)),
    )
}

// ---------------------------------------------------------------------------
// Deterministic vector & fs-mbd-identical quaternion attitude helpers
// ---------------------------------------------------------------------------

fn refuse(code: &'static str, message: String, repair: &str) -> Refusal {
    Refusal {
        code,
        message,
        ranked_repairs: vec![repair.into()],
    }
}

fn sid(name: &'static str) -> Result<StableId, LiftingSurfaceError> {
    StableId::new(name).map_err(|_| LiftingSurfaceError::Invalid("invalid static port identifier"))
}

fn canon_zero(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

fn add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn scale(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    let p0 = a[0] * b[0];
    let p1 = a[1] * b[1];
    let p2 = a[2] * b[2];
    (p0 + p1) + p2
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    let x1 = a[1] * b[2];
    let x2 = a[2] * b[1];
    let y1 = a[2] * b[0];
    let y2 = a[0] * b[2];
    let z1 = a[0] * b[1];
    let z2 = a[1] * b[0];
    [x1 - x2, y1 - y2, z1 - z2]
}

fn norm(a: [f64; 3]) -> f64 {
    det::sqrt(dot(a, a))
}

fn quat_norm2(q: [f64; 4]) -> f64 {
    q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]
}

fn quat_mul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

/// Canonical unit quaternion matching `fs_mbd::UnitQuaternion::new` (`w >= 0`).
pub fn quat_normalize_canonical(q: [f64; 4]) -> Result<[f64; 4], LiftingSurfaceError> {
    if !q.iter().all(|v| v.is_finite()) {
        return Err(LiftingSurfaceError::NonFinite);
    }
    let m = q[0].abs().max(q[1].abs()).max(q[2].abs()).max(q[3].abs());
    if !(m > 0.0 && m.is_finite()) {
        return Err(LiftingSurfaceError::Invalid("zero quaternion"));
    }
    let s = [q[0] / m, q[1] / m, q[2] / m, q[3] / m];
    let n = m * det::sqrt(quat_norm2(s));
    let mut u = [q[0] / n, q[1] / n, q[2] / n, q[3] / n];
    if u[0] < 0.0
        || (u[0] == 0.0
            && (u[1] < 0.0 || (u[1] == 0.0 && (u[2] < 0.0 || (u[2] == 0.0 && u[3] < 0.0)))))
    {
        u = [-u[0], -u[1], -u[2], -u[3]];
    }
    Ok([
        canon_zero(u[0]),
        canon_zero(u[1]),
        canon_zero(u[2]),
        canon_zero(u[3]),
    ])
}

/// Exact right exponential map matching `fs_mbd::UnitQuaternion::right_exp`.
pub fn quat_right_exp(
    q: [f64; 4],
    rot_vec_body: [f64; 3],
) -> Result<[f64; 4], LiftingSurfaceError> {
    if !rot_vec_body.iter().all(|v| v.is_finite()) {
        return Err(LiftingSurfaceError::NonFinite);
    }
    let half = scale(rot_vec_body, 0.5);
    let theta = norm(half);
    let (cosine, sinc) = if theta < 1.0e-6 {
        let t2 = theta * theta;
        (
            1.0 - 0.5 * t2 + t2 * t2 / 24.0,
            1.0 - t2 / 6.0 + t2 * t2 / 120.0,
        )
    } else {
        (theta.cos(), theta.sin() / theta)
    };
    let step = [cosine, sinc * half[0], sinc * half[1], sinc * half[2]];
    quat_normalize_canonical(quat_mul(q, step))
}

/// Exact right Cayley map matching `fs_mbd::RigidBodyIntegrator::step_cayley`.
pub fn quat_right_cayley_canonical(
    q: [f64; 4],
    rot_vec_body: [f64; 3],
) -> Result<[f64; 4], LiftingSurfaceError> {
    if !rot_vec_body.iter().all(|v| v.is_finite()) {
        return Err(LiftingSurfaceError::NonFinite);
    }
    let half = scale(rot_vec_body, 0.5);
    let inc = quat_normalize_canonical([1.0, half[0], half[1], half[2]])?;
    quat_normalize_canonical(quat_mul(q, inc))
}

/// Smooth unflipped Cayley step used at the midpoint (same SO(3) rotation, no sign branch).
fn quat_right_cayley_unflipped(
    q: [f64; 4],
    rot_vec_body: [f64; 3],
) -> Result<[f64; 4], LiftingSurfaceError> {
    let h = scale(rot_vec_body, 0.5);
    let inv_n = 1.0 / det::sqrt(1.0 + dot(h, h));
    if !inv_n.is_finite() {
        return Err(LiftingSurfaceError::NonFinite);
    }
    let inc = [inv_n, h[0] * inv_n, h[1] * inv_n, h[2] * inv_n];
    Ok(quat_mul(q, inc))
}

fn quat_right_cayley_jvp(q: [f64; 4], h: [f64; 3], dh: [f64; 3]) -> [f64; 4] {
    let n2 = 1.0 + dot(h, h);
    let inv_n = 1.0 / det::sqrt(n2);
    let inv_n3 = inv_n / n2;
    let h_dot_dh = dot(h, dh);
    let dinc = [
        -inv_n3 * h_dot_dh,
        inv_n * dh[0] - inv_n3 * h_dot_dh * h[0],
        inv_n * dh[1] - inv_n3 * h_dot_dh * h[1],
        inv_n * dh[2] - inv_n3 * h_dot_dh * h[2],
    ];
    quat_mul(q, dinc)
}

fn quat_right_cayley_vjp(q: [f64; 4], h: [f64; 3], bar_q_mid: [f64; 4]) -> [f64; 3] {
    // q_mid = q * inc => bar_inc = q* * bar_q_mid (exact orthogonal adjoint for unit q).
    let q_conj = [q[0], -q[1], -q[2], -q[3]];
    let bar_inc = quat_mul(q_conj, bar_q_mid);
    let n2 = 1.0 + dot(h, h);
    let inv_n = 1.0 / det::sqrt(n2);
    let inv_n3 = inv_n / n2;
    let p_dot_b = bar_inc[0] + h[0] * bar_inc[1] + h[1] * bar_inc[2] + h[2] * bar_inc[3];
    [
        inv_n * bar_inc[1] - inv_n3 * p_dot_b * h[0],
        inv_n * bar_inc[2] - inv_n3 * p_dot_b * h[1],
        inv_n * bar_inc[3] - inv_n3 * p_dot_b * h[2],
    ]
}

/// Rotate a vector from body frame to world frame using unit quaternion `q = [w, x, y, z]`.
#[must_use]
pub fn quat_rotate_b2w(q: [f64; 4], u: [f64; 3]) -> [f64; 3] {
    let qv = [q[1], q[2], q[3]];
    let t = scale(cross(qv, u), 2.0);
    add(add(u, scale(t, q[0])), cross(qv, t))
}

/// Rotate a vector from world frame to body frame using unit quaternion `q = [w, x, y, z]`.
#[must_use]
pub fn quat_rotate_w2b(q: [f64; 4], u: [f64; 3]) -> [f64; 3] {
    quat_rotate_b2w([q[0], -q[1], -q[2], -q[3]], u)
}

fn quat_rotate_b2w_jvp(q: [f64; 4], dq: [f64; 4], u: [f64; 3], du: [f64; 3]) -> [f64; 3] {
    let qv = [q[1], q[2], q[3]];
    let dqv = [dq[1], dq[2], dq[3]];
    let t = scale(cross(qv, u), 2.0);
    let dt = scale(add(cross(dqv, u), cross(qv, du)), 2.0);
    add(
        add(du, add(scale(t, dq[0]), scale(dt, q[0]))),
        add(cross(dqv, t), cross(qv, dt)),
    )
}

fn quat_rotate_w2b_jvp(q: [f64; 4], dq: [f64; 4], u: [f64; 3], du: [f64; 3]) -> [f64; 3] {
    quat_rotate_b2w_jvp(
        [q[0], -q[1], -q[2], -q[3]],
        [dq[0], -dq[1], -dq[2], -dq[3]],
        u,
        du,
    )
}

fn quat_rotate_b2w_vjp(q: [f64; 4], u: [f64; 3], bar_out: [f64; 3]) -> ([f64; 4], [f64; 3]) {
    let qv = [q[1], q[2], q[3]];
    let t = scale(cross(qv, u), 2.0);
    let bar_w = dot(bar_out, t);
    let bar_t = add(scale(bar_out, q[0]), cross(bar_out, qv));
    let bar_qv = add(cross(t, bar_out), scale(cross(u, bar_t), 2.0));
    let bar_u = add(bar_out, scale(cross(bar_t, qv), 2.0));
    ([bar_w, bar_qv[0], bar_qv[1], bar_qv[2]], bar_u)
}

fn quat_rotate_w2b_vjp(q: [f64; 4], u: [f64; 3], bar_out: [f64; 3]) -> ([f64; 4], [f64; 3]) {
    let (bq_conj, bar_u) = quat_rotate_b2w_vjp([q[0], -q[1], -q[2], -q[3]], u, bar_out);
    ([bq_conj[0], -bq_conj[1], -bq_conj[2], -bq_conj[3]], bar_u)
}
