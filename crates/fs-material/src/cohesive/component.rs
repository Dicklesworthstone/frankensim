//! Cohesive-zone interface behind the frozen `fs-ports::Component` v1 contract
//! (bead `frankensim-rc-1109-root-3gc12.9.3`).
//!
//! Wraps [`BilinearCohesive`] (`docs/COHESIVE_INTERFACES.md`) as a two-sided
//! mechanical interface (`a`, `b`) coupled to a thermal port (`heat`) and a
//! diagnostic damage/failure signal port (`damage`).
//!
//! # Thermodynamics & exact work conjugacy
//!
//! Over one step `dt_s` with relative opening increment
//! `delta = dt_s * (flow_a - flow_b)` (positive `delta[0]` opens the bond in
//! tension; negative `delta[0]` compresses it), the leaf owner
//! [`BilinearCohesive::trial`] analytically integrates the straight-segment
//! work `W`, elastic stored-energy change `dU_el`, and irreversible fracture
//! dissipation `dG >= 0` per unit original area.
//!
//! An explicitly declared `heat_fraction` `beta in [0, 1]` partitions newly
//! released fracture dissipation `A * dG` into thermal heat exported through
//! `heat` (`Q_out = beta * A * dG`, generating entropy `Q_out / T >= 0`) and
//! nonthermal newly created fracture-surface energy `(1 - beta) * A * dG`
//! retained in the interface's energy account. Prior damage, elastic
//! unloading/reloading, and compression produce zero heat and zero entropy.
//!
//! Mechanical port efforts use the exact work-conjugate path mean so
//! `W_mech_in - Q_out == dU_stored + A * defect` to floating-point precision
//! even across the initiation and complete-failure kinks.
//!
//! Refusals reuse [`CohesiveError`] directly (adding zero error types to
//! `fs-material`). Warm accepted steps allocate zero heap bytes.

#![deny(unsafe_code)]

use core::num::NonZeroUsize;

use fs_exec::Cx;
use fs_exec::solver::snapshot_v2::StateIdentityCharterV2;
use fs_ports::component::{Class, Component, LoadLine, PortRole, PortSpec, Proposal, Receipt};
use fs_ports::{PortKind, StableId};

use super::{BilinearCohesive, CohesiveError, dot};

/// Codec magic/version tag for [`CohesiveZoneState`].
const STATE_CODEC_TAG: u64 = 0x4653_434F_485A_0001;

/// Accepted Markov state of a [`CohesiveZone`] interface (`Copy`, zero-alloc).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CohesiveZoneState {
    /// Local interface jump `[normal_opening, shear_1, shear_2]` [m].
    pub jump_m: [f64; 3],
    /// Irreversible peak effective opening history [m], capped at `failure`.
    pub maximum_m: f64,
    /// Cumulative fracture dissipation per original area [J/m^2].
    pub dissipated_j_m2: f64,
    /// Cumulative nonthermal fracture-surface energy `(1 - beta) * A * G` [J].
    pub nonthermal_energy_j: f64,
}

impl CohesiveZoneState {
    /// Initially bonded, stress-free state at zero jump and zero damage.
    #[must_use]
    pub const fn bonded() -> Self {
        Self {
            jump_m: [0.0; 3],
            maximum_m: 0.0,
            dissipated_j_m2: 0.0,
            nonthermal_energy_j: 0.0,
        }
    }
}

/// Bilinear cohesive-zone [`Component`] (1-D normal or 3-D `[normal, shear1, shear2]`)
/// with irreversible damage state and explicit fracture-energy heat routing.
#[derive(Debug, Clone)]
pub struct CohesiveZone {
    law: BilinearCohesive,
    area_m2: f64,
    heat_fraction: f64,
    energy_tolerance_j_m2: f64,
    axes: usize,
    ports: [PortSpec; 4],
}

impl CohesiveZone {
    /// Construct a 1-D normal-opening cohesive interface (`axes = 1`, ports
    /// `a`, `b` width 1, `heat` width 1, `damage` signal `[damage, failed]` width 2).
    ///
    /// # Errors
    /// Refuses mixed-mode or viscous laws, nonpositive/nonfinite area or energy
    /// tolerance, or `heat_fraction` outside `[0, 1]`.
    pub fn normal(
        law: BilinearCohesive,
        area_m2: f64,
        heat_fraction: f64,
        energy_tolerance_j_m2: f64,
    ) -> Result<Self, CohesiveError> {
        Self::build(law, area_m2, heat_fraction, energy_tolerance_j_m2, 1)
    }

    /// Construct a 3-D local-frame cohesive interface (`axes = 3`: `[normal,
    /// shear_1, shear_2]`, ports `a`, `b` width 3, `heat` width 1, `damage`
    /// signal `[damage, failed]` width 2).
    ///
    /// # Errors
    /// Refuses mixed-mode or viscous laws, nonpositive/nonfinite area or energy
    /// tolerance, or `heat_fraction` outside `[0, 1]`.
    pub fn spatial(
        law: BilinearCohesive,
        area_m2: f64,
        heat_fraction: f64,
        energy_tolerance_j_m2: f64,
    ) -> Result<Self, CohesiveError> {
        Self::build(law, area_m2, heat_fraction, energy_tolerance_j_m2, 3)
    }

    fn build(
        law: BilinearCohesive,
        area_m2: f64,
        heat_fraction: f64,
        energy_tolerance_j_m2: f64,
        axes: usize,
    ) -> Result<Self, CohesiveError> {
        if !law.is_isotropic_rate_independent() {
            return Err(CohesiveError::Invalid(
                "CohesiveZone currently supports isotropic rate-independent BilinearCohesive laws",
            ));
        }
        if !area_m2.is_finite() || area_m2 <= 0.0 {
            return Err(CohesiveError::Invalid("cohesive area_m2 must be positive finite"));
        }
        if !heat_fraction.is_finite() || !(0.0..=1.0).contains(&heat_fraction) {
            return Err(CohesiveError::Invalid("cohesive heat_fraction must lie in [0, 1]"));
        }
        if !energy_tolerance_j_m2.is_finite() || energy_tolerance_j_m2 <= 0.0 {
            return Err(CohesiveError::Invalid(
                "cohesive energy_tolerance_j_m2 must be positive finite",
            ));
        }
        let width = NonZeroUsize::new(axes)
            .ok_or(CohesiveError::Invalid("cohesive axes must be 1 or 3"))?;
        let mk_id = |name: &'static str| {
            StableId::new(name).map_err(|_| CohesiveError::Invalid("invalid cohesive port id"))
        };
        let port_a = PortSpec::power(
            mk_id("a")?,
            PortKind::MechanicalForceVelocity,
            PortRole::FlowIn,
            width,
        )
        .map_err(|_| CohesiveError::Invalid("invalid mechanical port a"))?;
        let port_b = PortSpec::power(
            mk_id("b")?,
            PortKind::MechanicalForceVelocity,
            PortRole::FlowIn,
            width,
        )
        .map_err(|_| CohesiveError::Invalid("invalid mechanical port b"))?;
        let port_heat = PortSpec::heat(mk_id("heat")?, PortRole::EffortIn)
            .map_err(|_| CohesiveError::Invalid("invalid cohesive heat port"))?;
        let port_damage = PortSpec::signal_out(
            mk_id("damage")?,
            NonZeroUsize::new(2).expect("damage width 2"),
        );
        Ok(Self {
            law,
            area_m2,
            heat_fraction,
            energy_tolerance_j_m2,
            axes,
            ports: [port_a, port_b, port_heat, port_damage],
        })
    }

    /// Underlying bilinear cohesive constitutive law.
    #[must_use]
    pub const fn law(&self) -> &BilinearCohesive {
        &self.law
    }

    /// Original bonded patch area [m^2].
    #[must_use]
    pub const fn area_m2(&self) -> f64 {
        self.area_m2
    }

    /// Fraction `beta in [0, 1]` of newly released fracture dissipation exported as heat.
    #[must_use]
    pub const fn heat_fraction(&self) -> f64 {
        self.heat_fraction
    }

    /// Active mechanical axes per side (`1` for normal-only, `3` for `[normal, shear1, shear2]`).
    #[must_use]
    pub const fn axes(&self) -> usize {
        self.axes
    }

    /// Initially bonded zero-jump state.
    #[must_use]
    pub const fn bonded_state(&self) -> CohesiveZoneState {
        CohesiveZoneState::bonded()
    }

    /// Damage variable `d in [0, 1]` at `state`.
    pub fn damage_at(&self, state: &CohesiveZoneState) -> Result<f64, CohesiveError> {
        let point = self.law.point_at(state.jump_m, state.maximum_m, state.dissipated_j_m2)?;
        Ok(point.damage())
    }

    /// Instantaneous traction `[normal, shear_1, shear_2]` [Pa] at `state`.
    pub fn traction_pa(&self, state: &CohesiveZoneState) -> Result<[f64; 3], CohesiveError> {
        let point = self.law.point_at(state.jump_m, state.maximum_m, state.dissipated_j_m2)?;
        Ok(point.traction_pa())
    }

    fn holds(&self, state: &CohesiveZoneState) -> bool {
        if !state.nonthermal_energy_j.is_finite() || state.nonthermal_energy_j < 0.0 {
            return false;
        }
        if self.axes == 1 && (state.jump_m[1] != 0.0 || state.jump_m[2] != 0.0) {
            return false;
        }
        self.law
            .point_at(state.jump_m, state.maximum_m, state.dissipated_j_m2)
            .is_ok()
    }
}

impl Component for CohesiveZone {
    type State = CohesiveZoneState;
    type Error = CohesiveError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-material::cohesive::component::CohesiveZone",
        state_family: "cohesive-zone-bilinear-v1",
        schema_grammar: "jump_m [f64; 3] [m]; maximum_m f64 [m]; dissipated_j_m2 f64 [J/m^2]; nonthermal_energy_j f64 [J]",
        codec_grammar: "seven u64 words: codec tag, jump_m[0..3], maximum_m, dissipated_j_m2, nonthermal_energy_j",
        codec_version: 1,
    });

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::NonSmooth
    }

    fn stored_energy_j(&self, state: &CohesiveZoneState) -> Result<f64, CohesiveError> {
        if !state.nonthermal_energy_j.is_finite() || state.nonthermal_energy_j < 0.0 {
            return Err(CohesiveError::Invalid("nonthermal surface energy must be nonnegative finite"));
        }
        if self.axes == 1 && (state.jump_m[1] != 0.0 || state.jump_m[2] != 0.0) {
            return Err(CohesiveError::Invalid("1-D CohesiveZone requires zero shear jump"));
        }
        let point = self
            .law
            .point_at(state.jump_m, state.maximum_m, state.dissipated_j_m2)?;
        let energy = self.area_m2 * point.stored_energy_j_m2() + state.nonthermal_energy_j;
        if !energy.is_finite() {
            return Err(CohesiveError::Invalid("cohesive stored energy overflowed"));
        }
        Ok(energy)
    }

    fn propose(
        &self,
        old: &CohesiveZoneState,
        dt_s: f64,
        inputs: &[f64],
        new: &mut CohesiveZoneState,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, CohesiveError> {
        cx.checkpoint()
            .map_err(|_| CohesiveError::Invalid("cohesive zone cancelled"))?;
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return Err(CohesiveError::Invalid("cohesive step dt_s must be positive finite"));
        }
        let n = self.axes;
        if inputs.len() != 2 * n + 1 || outputs.len() != 2 * n + 3 {
            return Err(CohesiveError::Invalid("cohesive port slice length mismatch"));
        }
        if !inputs.iter().all(|v| v.is_finite()) {
            return Err(CohesiveError::Invalid("cohesive inputs must be finite"));
        }
        let temperature_k = inputs[2 * n];
        if !(temperature_k.is_finite() && temperature_k > 0.0) {
            return Err(CohesiveError::Invalid(
                "cohesive heat-port temperature must be positive finite Kelvin",
            ));
        }
        if !old.nonthermal_energy_j.is_finite() || old.nonthermal_energy_j < 0.0 {
            return Err(CohesiveError::Invalid("nonthermal surface energy must be nonnegative finite"));
        }
        if n == 1 && (old.jump_m[1] != 0.0 || old.jump_m[2] != 0.0) {
            return Err(CohesiveError::Invalid("1-D CohesiveZone requires zero shear jump"));
        }

        let point = self
            .law
            .point_at(old.jump_m, old.maximum_m, old.dissipated_j_m2)?;
        let mut delta = [0.0_f64; 3];
        let mut next_jump = old.jump_m;
        for k in 0..n {
            delta[k] = dt_s * (inputs[k] - inputs[n + k]);
            next_jump[k] = old.jump_m[k] + delta[k];
            if !delta[k].is_finite() || !next_jump[k].is_finite() {
                return Err(CohesiveError::Invalid("cohesive jump increment overflowed"));
            }
        }

        let trial = point.trial(next_jump, self.energy_tolerance_j_m2)?;
        let t_old = point.traction_pa();
        let t_new = trial.traction_pa;
        let t_mean = if n == 1 {
            let t0 = if delta[0] != 0.0 {
                trial.energy.work / delta[0]
            } else {
                t_old[0]
            };
            [t0, 0.0, 0.0]
        } else {
            let t_mid = [
                0.5 * (t_old[0] + t_new[0]),
                0.5 * (t_old[1] + t_new[1]),
                0.5 * (t_old[2] + t_new[2]),
            ];
            let d2 = dot(delta, delta);
            if d2 > 0.0 {
                let corr = (trial.energy.work - dot(t_mid, delta)) / d2;
                [
                    t_mid[0] + corr * delta[0],
                    t_mid[1] + corr * delta[1],
                    t_mid[2] + corr * delta[2],
                ]
            } else {
                t_mid
            }
        };

        let mut work_port_j = 0.0_f64;
        let mut mech_scale_j = 0.0_f64;
        for k in 0..n {
            let force = self.area_m2 * t_mean[k];
            if !force.is_finite() {
                return Err(CohesiveError::Invalid("cohesive mean force overflowed"));
            }
            outputs[k] = force;
            outputs[n + k] = -force;
            work_port_j += force * delta[k];
            mech_scale_j += dt_s * force.abs() * (inputs[k].abs() + inputs[n + k].abs());
        }

        let total_fracture_j = self.area_m2 * trial.energy.dissipated;
        let heat_j = self.heat_fraction * total_fracture_j;
        let nonthermal_delta_j = (1.0 - self.heat_fraction) * total_fracture_j;
        let heat_power_w = heat_j / dt_s;
        if !heat_power_w.is_finite() || !nonthermal_delta_j.is_finite() {
            return Err(CohesiveError::Invalid("cohesive fracture heat overflowed"));
        }
        outputs[2 * n] = -heat_power_w;
        outputs[2 * n + 1] = trial.point.damage();
        outputs[2 * n + 2] = if trial.point.failed() { 1.0 } else { 0.0 };

        let stored_old_j = self.area_m2 * point.stored_energy_j_m2() + old.nonthermal_energy_j;
        let stored_change_j = self.area_m2 * trial.energy.stored_change + nonthermal_delta_j;
        let stored_new_j =
            self.area_m2 * trial.point.stored_energy_j_m2() + old.nonthermal_energy_j + nonthermal_delta_j;
        let port_energy_in_j = work_port_j - heat_j;
        let numerical_loss_j = port_energy_in_j - stored_change_j;
        let entropy_generated_j_per_k = heat_j / temperature_k;
        if ![
            stored_old_j,
            stored_change_j,
            stored_new_j,
            numerical_loss_j,
            entropy_generated_j_per_k,
        ]
        .iter()
        .all(|v| v.is_finite())
        {
            return Err(CohesiveError::Invalid("cohesive energy account overflowed"));
        }

        let scale = mech_scale_j
            + stored_old_j.abs()
            + stored_new_j.abs()
            + total_fracture_j.abs()
            + 1.0e-30;
        let energy_tolerance_j = 128.0 * f64::EPSILON * scale
            + self.area_m2 * self.energy_tolerance_j_m2
            + f64::MIN_POSITIVE;

        *new = CohesiveZoneState {
            jump_m: trial.point.jump_m(),
            maximum_m: trial.point.maximum,
            dissipated_j_m2: trial.point.dissipated_j_m2(),
            nonthermal_energy_j: old.nonthermal_energy_j + nonthermal_delta_j,
        };
        Ok(Proposal::Step(Receipt {
            stored_change_j,
            dissipated_j: heat_j,
            numerical_loss_j,
            entropy_generated_j_per_k,
            energy_tolerance_j,
            residual: 0.0,
            tolerance: 0.0,
        }))
    }

    fn encode_state(&self, state: &CohesiveZoneState, words: &mut Vec<u64>) -> bool {
        if !self.holds(state) {
            return false;
        }
        words.extend([
            STATE_CODEC_TAG,
            state.jump_m[0].to_bits(),
            state.jump_m[1].to_bits(),
            state.jump_m[2].to_bits(),
            state.maximum_m.to_bits(),
            state.dissipated_j_m2.to_bits(),
            state.nonthermal_energy_j.to_bits(),
        ]);
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<CohesiveZoneState> {
        let &[tag, j0, j1, j2, max_m, diss, nonth] = words else {
            return None;
        };
        if tag != STATE_CODEC_TAG {
            return None;
        }
        let state = CohesiveZoneState {
            jump_m: [f64::from_bits(j0), f64::from_bits(j1), f64::from_bits(j2)],
            maximum_m: f64::from_bits(max_m),
            dissipated_j_m2: f64::from_bits(diss),
            nonthermal_energy_j: f64::from_bits(nonth),
        };
        self.holds(&state).then_some(state)
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.push(STATE_CODEC_TAG);
        words.push(self.axes as u64);
        words.extend(
            [
                self.law.stiffness_pa_m(),
                self.law.strength_pa(),
                self.law.fracture_energy_j_m2(),
                self.law.compression_stiffness_pa_m(),
                self.law.maximum_separation_m(),
                self.area_m2,
                self.heat_fraction,
                self.energy_tolerance_j_m2,
            ]
            .map(f64::to_bits),
        );
    }
}

impl LoadLine for CohesiveZone {
    fn line_ports(&self) -> &[usize] {
        &[0, 1]
    }

    fn reads_mean_flows_only(&self) -> bool {
        true
    }

    fn propose_on_line(
        &self,
        old: &CohesiveZoneState,
        dt_s: f64,
        inputs: &[f64],
        compliance: &[f64],
        new: &mut CohesiveZoneState,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, CohesiveError> {
        cx.checkpoint()
            .map_err(|_| CohesiveError::Invalid("cohesive zone cancelled"))?;
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return Err(CohesiveError::Invalid("cohesive step dt_s must be positive finite"));
        }
        let n = self.axes;
        if inputs.len() != 2 * n + 1 || outputs.len() != 2 * n + 3 {
            return Err(CohesiveError::Invalid("cohesive port slice length mismatch"));
        }
        let line_w = 2 * n;
        if compliance.len() != line_w * line_w {
            return Err(CohesiveError::Invalid("cohesive compliance matrix shape mismatch"));
        }
        if !inputs.iter().all(|v| v.is_finite()) || !compliance.iter().all(|v| v.is_finite()) {
            return Err(CohesiveError::Invalid("cohesive inputs or compliance must be finite"));
        }

        // Fast exact path for prescribed ends (zero relative compliance).
        let mut nonzero_compliance = false;
        for i in 0..n {
            for j in 0..n {
                let s_ij = (compliance[i * line_w + j] - compliance[i * line_w + (n + j)])
                    - (compliance[(n + i) * line_w + j] - compliance[(n + i) * line_w + (n + j)]);
                if s_ij != 0.0 {
                    nonzero_compliance = true;
                }
            }
        }
        if !nonzero_compliance {
            return self.propose(old, dt_s, inputs, new, outputs, cx);
        }
        if n != 1 {
            return Err(CohesiveError::Invalid(
                "3-D CohesiveZone LoadLine with nonzero compliance is not implemented; use 1-D or prescribed ends",
            ));
        }

        let &[flow_a, flow_b, temperature_k] = inputs else {
            return Err(CohesiveError::Invalid("cohesive 1-D inputs mismatch"));
        };
        if !(temperature_k.is_finite() && temperature_k > 0.0) {
            return Err(CohesiveError::Invalid(
                "cohesive heat-port temperature must be positive finite Kelvin",
            ));
        }
        let &[c_aa, c_ab, c_ba, c_bb] = compliance else {
            return Err(CohesiveError::Invalid("cohesive 1-D compliance mismatch"));
        };
        let s_rel = (c_aa - c_ab) - (c_ba - c_bb);
        if !s_rel.is_finite() || s_rel < 0.0 {
            return Err(CohesiveError::Invalid(
                "cohesive relative compliance must be nonnegative finite",
            ));
        }
        let slope = dt_s * s_rel;
        if !slope.is_finite() {
            return Err(CohesiveError::Invalid("cohesive load-line slope overflowed"));
        }
        if slope == 0.0 {
            return self.propose(old, dt_s, inputs, new, outputs, cx);
        }

        let point = self
            .law
            .point_at(old.jump_m, old.maximum_m, old.dissipated_j_m2)?;
        let x0 = old.jump_m[0];
        let free = x0 + dt_s * (flow_a - flow_b);
        if !free.is_finite() {
            return Err(CohesiveError::Invalid("cohesive free opening overflowed"));
        }
        // After accepted failure, positive separation has zero traction for any
        // finite gap (not bounded by `maximum_separation_m`).
        if point.failed() && x0 >= 0.0 && free >= 0.0 {
            return self.propose(old, dt_s, inputs, new, outputs, cx);
        }
        let max_sep = self.law.maximum_separation_m();
        let hi_limit = if point.failed() {
            free.max(max_sep)
        } else {
            max_sep
        };
        let f_peak = self.area_m2 * self.law.strength_pa();

        let eval_f = |x: f64| -> Result<f64, CohesiveError> {
            let trial = point.trial([x, 0.0, 0.0], self.energy_tolerance_j_m2)?;
            let d = x - x0;
            let t_mean = if d != 0.0 {
                trial.energy.work / d
            } else {
                point.traction_pa()[0]
            };
            let force = self.area_m2 * t_mean;
            if !force.is_finite() {
                return Err(CohesiveError::Invalid("cohesive load-line force overflowed"));
            }
            Ok(force)
        };
        let eval_g = |x: f64| -> Result<(f64, f64), CohesiveError> {
            let f = eval_f(x)?;
            let g = (x - free) + slope * f;
            if !g.is_finite() {
                return Err(CohesiveError::Invalid("cohesive load-line residual overflowed"));
            }
            Ok((g, f))
        };

        // Bracket g(x) = (x - free) + slope * F_mean(x) = 0 inside [-max_sep, hi_limit].
        let f_tol = 1.0e-13 * (slope * f_peak).max(max_sep).max(1.0e-15);
        let mut lo = (free - slope * f_peak).clamp(-max_sep, hi_limit);
        let mut hi = free.clamp(-max_sep, hi_limit);
        if lo > hi {
            core::mem::swap(&mut lo, &mut hi);
        }
        let (mut g_lo, mut f_lo) = eval_g(lo)?;
        let (mut g_hi, mut f_hi) = eval_g(hi)?;

        if g_lo > 0.0 {
            lo = -max_sep;
            let (gl, fl) = eval_g(lo)?;
            g_lo = gl;
            f_lo = fl;
        }
        if g_hi < 0.0 {
            hi = hi_limit;
            let (gh, fh) = eval_g(hi)?;
            g_hi = gh;
            f_hi = fh;
        }

        let (x_star, f_star) = if g_lo.abs() <= f_tol {
            (lo, f_lo)
        } else if g_hi.abs() <= f_tol {
            (hi, f_hi)
        } else if g_lo <= 0.0 && g_hi >= 0.0 {
            let mut a = lo;
            let mut b = hi;
            let mut best_x = 0.5 * (a + b);
            let mut best_f = 0.0;
            for _ in 0..96 {
                cx.checkpoint()
                    .map_err(|_| CohesiveError::Invalid("cohesive zone cancelled"))?;
                let mid = 0.5 * (a + b);
                let (gm, fm) = eval_g(mid)?;
                best_x = mid;
                best_f = fm;
                if gm.abs() <= f_tol
                    || (b - a) <= 4.0 * f64::EPSILON * a.abs().max(b.abs()).max(1.0e-18)
                {
                    break;
                }
                if gm <= 0.0 {
                    a = mid;
                } else {
                    b = mid;
                }
            }
            (best_x, best_f)
        } else {
            return Err(CohesiveError::Invalid(
                "cohesive load-line root lies outside admissible separation range [-max_sep, max_sep]",
            ));
        };

        let _ = x_star;
        let flow_a_s = flow_a - (c_aa - c_ab) * f_star;
        let flow_b_s = flow_b - (c_ba - c_bb) * f_star;
        let settled = [flow_a_s, flow_b_s, temperature_k];
        let Proposal::Step(mut receipt) = self.propose(old, dt_s, &settled, new, outputs, cx)?
        else {
            return Err(CohesiveError::Invalid("cohesive load-line propose did not step"));
        };

        // Reconcile numerical loss and tolerance against the exact settled line flow
        // that the kernel computes from the returned effort `outputs[0]`.
        let f_out = outputs[0];
        let flow_a_k = flow_a - (c_aa - c_ab) * f_out;
        let flow_b_k = flow_b - (c_ba - c_bb) * f_out;
        let work_k = dt_s * (f_out * flow_a_k - f_out * flow_b_k);
        let heat_j = receipt.dissipated_j;
        receipt.numerical_loss_j = (work_k - heat_j) - receipt.stored_change_j;
        let line_scale = dt_s
            * f_out.abs()
            * (flow_a.abs()
                + flow_b.abs()
                + f_out.abs() * (c_aa.abs() + c_ab.abs() + c_ba.abs() + c_bb.abs()));
        receipt.energy_tolerance_j += 128.0 * f64::EPSILON * line_scale;
        Ok(Proposal::Step(receipt))
    }
}
